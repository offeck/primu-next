"""Locked Room evaluation; only the four calibration views inform fitted heads."""
import copy,json,math,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

K=8
SEEDS=(42,43,44)
CAL=(0,2,4,6)
STEPS=256
DECAY=2**(-1/26)
N_PER_VIEW=40000

class Head(nn.Module):
    def __init__(self,nbase,learned):
        super().__init__()
        self.learned=learned
        self.values=nn.Sequential(nn.Linear(4,16),nn.SiLU(),nn.Linear(16,12))
        self.logits=nn.Linear(12,1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.latent=nn.Sequential(nn.Linear(nbase+12,32),nn.SiLU(),nn.Linear(32,12))
        self.readout=nn.Linear(12,1)

    def mix(self,raw):
        seen,ang,vis,res=raw.unbind(-1)
        valid=seen>1e-8
        values=self.values(raw)
        prior=8*(ang.clamp(0,1)*2-2)+vis.clamp_min(1e-8).log()
        adj=self.logits(values).squeeze(-1).clamp(-8,8) if self.learned else torch.zeros_like(prior)
        prob=(prior+adj).masked_fill(~valid,-1e9).softmax(-1)*valid
        return (values*prob.unsqueeze(-1)).sum(1)

    def forward(self,base,raw):
        z=self.latent(torch.cat([base,self.mix(raw)],dim=-1))
        return self.readout(z).squeeze(-1),z

def regularizer(z,rng):
    # Sliced Gaussian characteristic-function penalty, in float32.
    dirs=F.normalize(torch.randn(z.shape[1],32,device=z.device,generator=rng),dim=0)
    t=torch.linspace(0,3,17,device=z.device)
    phase=(z.float()@dirs).unsqueeze(-1)*t
    g=torch.exp(-t.square()/2)
    err=(phase.cos().mean(0)-g).square()+phase.sin().mean(0).square()
    return torch.trapz(err*g,t,dim=-1).mean()

def unpack(x,nbase):
    return x[:,:nbase],x[:,nbase:].reshape(-1,4,K).transpose(1,2).contiguous()

def smoke():
    torch.manual_seed(7)
    a=Head(7,False)
    b=Head(7,True)
    b.load_state_dict(a.state_dict())
    raw=torch.rand(13,8,4)
    raw[0]=0
    x=torch.rand(13,7)
    out,z=b(x,raw)
    assert torch.allclose(out,a(x,raw)[0],atol=2e-7)
    perm=torch.randperm(K)
    assert torch.allclose(out,b(x,raw[:,perm])[0],atol=2e-7)
    assert torch.equal(b.mix(raw[:1]),torch.zeros(1,12))
    sentinel=torch.zeros(1,K,4)
    sentinel[0,0]=torch.tensor([1.,.6,.01,1.])
    sentinel[0,1]=torch.tensor([0.,.9,1.,1.])
    sentinel_z=b.values(sentinel)
    assert torch.allclose(b.mix(sentinel),sentinel_z[:,0],atol=2e-7)
    sentinel[0,1,0]=1.
    sentinel[0,1,1]=sentinel[0,0,1]
    sentinel_z=b.values(sentinel)
    expected=(.01*sentinel_z[:,0]+sentinel_z[:,1])/1.01
    assert torch.allclose(b.mix(sentinel),expected,atol=2e-7)

    penalty=regularizer(z,torch.Generator().manual_seed(7))
    grad,=torch.autograd.grad(penalty,z)
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    out.mean().backward()
    assert b.logits.weight.grad is not None and b.logits.weight.grad.abs().sum()>0
    print('head smoke passed: zero-logit parity, permutation, all masked, gradients',flush=True)

def main(model):
    import PRIMU_regressor as ref
    from primu_paired_eval import BASE,beat,score
    dev='cuda'
    model=Path(model)
    folder=model/'PRIMU/feature_maps_kappa8.00_sh4'
    man=json.loads((folder/'split_manifest.json').read_text())
    views=man['held_out']; train=man['train']
    files=sorted((folder/'test').glob('*_kappa8.00_SH4.npz'))
    if len(views)!=39 or len(train)!=272 or len(files)!=39 or len(set(views)|set(train))!=311 or man['checkpoint_iteration']!=30000:
        raise ValueError('Room roster differs')
    if [int(p.name[:5]) for p in files]!=list(range(39)):
        raise ValueError('Room feature order differs')
    nbase=len(BASE)
    ctx=[f'ablation_{f}_{i}' for f in ('valid','angle','visibility') for i in range(1,9)]
    cols=BASE+ctx+[f'ablation_slot8_{i}' for i in range(1,9)]
    pick=[files[i] for i in CAL]
    results={}
    def write():
        dest=Path(os.environ['PRIMU_ROLLING_OUTPUT'])
        tmp=dest.with_name(dest.name+'.tmp')
        tmp.write_text(json.dumps({'completed_arms':list(results),'per_camera':results},allow_nan=False))
        tmp.replace(dest)

    for name,features in [('primu_sh4',BASE),('pool8',BASE+ctx+['ablation_pool_8']),('slots8',cols)]:
        beat('FIT '+name)
        y,x,_=ref.load_feature_maps(pick,features,'rgb')
        pred=ref.train_regressor(y,x,'hgbr').predict
        del y,x
        rows={}
        for i,p in enumerate(files):
            if i in CAL:continue
            beat(f'SCORE {name} {i}')
            y,x,_=ref.load_feature_maps([p],features,'rgb')
            rows[views[i]]=score(y,pred(x))
        results[name]=rows
        write()
        del pred,y,x

    data=[]; labels=[]
    for j,p in enumerate(pick):
        y,x,_=ref.load_feature_maps([p],cols,'rgb')
        ix=np.random.default_rng(20261214+j).choice(len(y),N_PER_VIEW,replace=False)
        data.append(x[ix]); labels.append(y[ix])
        del y,x
    data=torch.as_tensor(np.concatenate(data),device=dev,dtype=torch.float32)
    y=torch.as_tensor(np.concatenate(labels),device=dev,dtype=torch.float32)
    bas,raw=unpack(data,nbase)
    mu=bas.mean(0); sig=bas.std(0).clamp_min(1e-6)
    y_mu=y.mean(); y_sig=y.std().clamp_min(1e-6)
    bas=((bas-mu)/sig).clamp(-12,12)
    target=(y-y_mu)/y_sig
    check={}
    for seed in SEEDS:
        models={}
        for tag,learn,weight in [('fixed',False,0.),('learned',True,0.),('sigreg',True,.05)]:
            torch.manual_seed(seed)
            m=Head(nbase,learn).to(dev)
            ema=copy.deepcopy(m).requires_grad_(False)
            opt=torch.optim.AdamW(m.parameters(),lr=.001)
            rg=torch.Generator(device=dev).manual_seed(seed+1000)
            proj=torch.Generator(device=dev).manual_seed(seed+2000)
            for step in range(STEPS):
                inds=torch.cat([torch.randint(N_PER_VIEW,(256,),device=dev,generator=rg)+j*N_PER_VIEW for j in range(len(CAL))])
                opt.zero_grad(set_to_none=True)
                yh,z=m(bas[inds],raw[inds])
                loss=F.mse_loss(yh,target[inds])
                if weight:loss=loss+weight*regularizer(z,proj)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for a,b in zip(ema.parameters(),m.parameters()): a.lerp_(b,1-DECAY)
                if (step+1)%64==0:beat(f'FIT {tag} {seed} step {step+1}')
            check[f'{tag}_{seed}']=float(loss.detach().item())
            models[f'{tag}_{seed}_raw']=m.eval()
            models[f'{tag}_{seed}_ema']=ema.eval()

        local={k:{} for k in models}
        for i,p in enumerate(files):
            if i in CAL:continue
            beat(f'SCORE neural seed {seed} view {i}')
            rgb_err,x,_=ref.load_feature_maps([p],cols,'rgb')
            with torch.no_grad():
                prediction={k:[] for k in models}
                for start in range(0,len(x),65536):
                    xt=torch.as_tensor(x[start:start+65536],device=dev,dtype=torch.float32)
                    b,r=unpack(xt,nbase)
                    b=((b-mu)/sig).clamp(-12,12)
                    for k,net in models.items():prediction[k].append(net(b,r)[0])
                for k,v in prediction.items():local[k][views[i]]=score(rgb_err,torch.cat(v))
        results.update(local)
        write()
    means={k:sum(r['ause_common_mask'] for r in v.values())/len(v) for k,v in results.items()}
    dst=model/'paired_results.json'
    with dst.open('x') as f:
        json.dump({'manifest':man,'calibration':[views[i] for i in CAL],'head_final_objective':check,
                   'per_camera':results,'means':means},f,indent=2,allow_nan=False)
    print(means,flush=True)

if __name__=='__main__':
    smoke()
    if sys.argv[1]!='--smoke':main(sys.argv[1])
