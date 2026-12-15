"""Room supplemental pilots: no scene learning and no 3D correspondence claims."""
import json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from primu_room_eval import Head,regularizer,unpack,CAL,K,SEEDS,N_PER_VIEW,STEPS

def svreg(z,g):
    v=F.normalize(torch.randn(z.shape[1],32,device=z.device,generator=g),dim=0)
    std=((z.float()@v).var(dim=0,unbiased=False)+1e-8).sqrt()
    return F.relu(1-std).square().mean()

def slowness(a,b):
    # Fixed final 2 dimensions out of 12. Both branches receive gradients.
    a,b=a[:,-2:],b[:,-2:]
    scale=torch.cat([a,b]).var(dim=0,unbiased=False).sum().clamp_min(1e-3)
    return (a-b).square().sum(dim=-1).mean()/(2*scale)

def mask_one(tokens,g):
    valid=tokens[:,:,0]>1e-8
    possible=valid.sum(-1)>1
    k=torch.rand(valid.shape,device=tokens.device,generator=g).masked_fill(~valid,-1).argmax(-1)
    take=F.one_hot(k,K).bool() & possible[:,None]
    return tokens.masked_fill(take.unsqueeze(-1),0),take

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(12+K,32),nn.SiLU(),nn.Linear(32,12))
        self.gate=nn.Parameter(torch.full((12,),-2.197224577))
    def forward(self,z,take,gated):
        r=self.net(torch.cat([z,take.float()],dim=-1))
        return z+self.gate.sigmoid()*r if gated else r

def smoke():
    g=torch.Generator().manual_seed(7)
    z=(.1*torch.randn((64,12),generator=g)).requires_grad_()
    assert svreg(z,g)>svreg(z*50,g)
    s=slowness(z,z.clone())
    assert s==0 and slowness(z,z.roll(1,0))>0
    tokens=torch.zeros(3,8,4)
    tokens[0,:3]=1; tokens[1,3]=2
    masked,take=mask_one(tokens,g)
    assert take.sum().item()==1 and take[0,:3].sum()==1
    assert (masked[0,:,0]>0).sum()==2 and torch.equal(masked[1:],tokens[1:])
    pr=Predictor(); h=pr(z,torch.zeros(64,8,dtype=torch.bool),True)
    loss=svreg(z,g)+slowness(z,z.roll(1,0))+h.square().mean()
    loss.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0 and pr.gate.grad.abs().sum()>0
    print('SVReg floor, paired slowness, dropout validity and gate smoke passed',flush=True)

MODES=('none','sigreg','svreg','svreg_pair','svreg_pair_slow','svreg_pair_gate','svreg_pair_slow_gate')

def main(root):
    import PRIMU_regressor as ref
    from primu_paired_eval import BASE,beat,score
    dev='cuda'
    folder=root/'PRIMU/feature_maps_kappa8.00_sh4'
    man=json.loads((folder/'split_manifest.json').read_text())
    pub=json.loads((root/'public_checkpoint.json').read_text())
    views=man['held_out']; train=man['train']
    if pub['ply_sha256']!='7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201' or len(views)!=39 or len(train)!=272:
        raise ValueError('Room source mismatch')
    files=sorted((folder/'test').glob('*_kappa8.00_SH4.npz'))
    if len(files)!=39 or [int(p.name[:5]) for p in files]!=list(range(39)):
        raise ValueError('Room feature order mismatch')
    tests=[i for i in range(len(views)) if i not in CAL]
    assert len(set(train)|set(views))==311 and len(tests)==35
    ctx=[f'ablation_{f}_{i}' for f in ('valid','angle','visibility') for i in range(1,9)]
    cols=BASE+ctx+[f'ablation_slot8_{i}' for i in range(1,9)]
    nbase=len(BASE)
    results={}; diag={}
    def atomic():
        dest=Path(os.environ['PRIMU_ROLLING_OUTPUT'])
        tmp=dest.with_name(dest.name+'.tmp')
        tmp.write_text(json.dumps({'completed_arms':list(results),'per_camera':results,'diagnostics':diag},allow_nan=False))
        tmp.replace(dest)
    def fit_data(features):
        aa=[];bb=[]
        for j,i in enumerate(CAL):
            y,x,_=ref.load_feature_maps([files[i]],features,'rgb')
            ix=np.random.default_rng(20261214+j).choice(len(y),N_PER_VIEW,replace=False)
            aa.append(x[ix]);bb.append(y[ix])
        return np.concatenate(aa),np.concatenate(bb)
    three=['visibility_counter','visibility_map_MEAN_sh4','error_bp_map_MEAN_sh4']
    for label,features in [('map3',three),('map13',BASE)]:
        xx,yy=fit_data(features)
        beat('FIT HGB '+label)
        hgb=ref.train_regressor(yy,xx,'hgbr')
        xt=torch.as_tensor(xx,device=dev,dtype=torch.float32)
        yt=torch.as_tensor(yy,device=dev,dtype=torch.float32)
        mu=xt.mean(0); sig=xt.std(0).clamp_min(1e-6)
        yt=(yt-yt.mean())/yt.std().clamp_min(1e-6)
        xt=((xt-mu)/sig).clamp(-12,12)
        torch.manual_seed(42)
        net=nn.Sequential(nn.Linear(len(features),64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1)).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        g=torch.Generator(device=dev).manual_seed(1042)
        for t in range(STEPS):
            ix=torch.cat([torch.randint(N_PER_VIEW,(256,),device=dev,generator=g)+j*N_PER_VIEW for j in range(len(CAL))])
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(net(xt[ix]).squeeze(-1),yt[ix]); loss.backward(); opt.step()
        hh={};mm={}
        for i in tests:
            beat(f'SCORE map controlled inputs {label} {i}')
            y,x,_=ref.load_feature_maps([files[i]],features,'rgb')
            hh[views[i]]=score(y,hgb.predict(x))
            with torch.no_grad():
                ph=torch.cat([net(((torch.as_tensor(z,device=dev,dtype=torch.float32)-mu)/sig).clamp(-12,12)).squeeze(-1) for z in np.array_split(x,32)])
            mm[views[i]]=score(y,ph)
        results.update({'hgb_'+label:hh,'mlp_'+label:mm})
        atomic()
    data,y=fit_data(cols)
    data=torch.as_tensor(data,device=dev,dtype=torch.float32)
    y=torch.as_tensor(y,device=dev,dtype=torch.float32)
    bas,raw=unpack(data,nbase)
    mu=bas.mean(0);sig=bas.std(0).clamp_min(1e-6);bas=((bas-mu)/sig).clamp(-12,12)
    target=(y-y.mean())/y.std().clamp_min(1e-6)
    for seed in SEEDS:
        models={}
        for mode in MODES:
            torch.manual_seed(seed)
            m=Head(nbase,True).to(dev)
            pr=Predictor().to(dev)
            opt=torch.optim.AdamW(list(m.parameters())+list(pr.parameters()),lr=.001)
            g=torch.Generator(device=dev).manual_seed(seed+1000)
            proj=torch.Generator(device=dev).manual_seed(seed+2000)
            drop=torch.Generator(device=dev).manual_seed(seed+3000)
            for t in range(STEPS):
                ix=torch.cat([torch.randint(N_PER_VIEW,(256,),device=dev,generator=g)+j*N_PER_VIEW for j in range(len(CAL))])
                opt.zero_grad(set_to_none=True)
                b,r=bas[ix],raw[ix]
                out,z=m(b,r)
                loss=F.mse_loss(out,target[ix])
                if '_pair' in mode:
                    corrupt,take=mask_one(r,drop)
                    choose=take.any(-1)
                    if not choose.any(): raise RuntimeError('no eligible evidence drop in calibration batch')
                    _,zc=m(b[choose],corrupt[choose])
                    clean=z[choose]
                    pred=pr(zc,take[choose],'_gate' in mode)
                    pair=F.mse_loss(pred,clean)
                    loss=loss+.1*pair
                    if '_slow' in mode:loss=loss+.05*slowness(clean,zc)
                if mode=='sigreg':loss=loss+.05*regularizer(z,proj)
                if mode.startswith('svreg'):loss=loss+.05*svreg(z,proj)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite objective')
                loss.backward()
                nn.utils.clip_grad_norm_(list(m.parameters())+list(pr.parameters()),2.,error_if_nonfinite=True)
                opt.step()
                if (t+1)%64==0:beat(f'FIT {mode} seed {seed} step {t+1}')
            key=f'{mode}_{seed}'
            d={'objective':float(loss.detach().item())}
            if '_pair' in mode:
                dg=torch.Generator(device=dev).manual_seed(666)
                with torch.no_grad():
                    probe_ix=torch.cat([torch.arange(2048,device=dev)+j*N_PER_VIEW for j in range(len(CAL))])
                    br,rr0=bas[probe_ix],raw[probe_ix]
                    rr,tt=mask_one(rr0,dg); good=tt.any(-1)
                    d['calibration_pairs']=int(good.sum())
                    if good.any():
                        _,clean=m(br[good],rr0[good]); _,zc=m(br[good],rr[good])
                        pred=pr(zc,tt[good],'_gate' in mode)
                        d.update({'calibration_copy_mse':float(F.mse_loss(zc,clean)),
                                  'calibration_predictor_mse':float(F.mse_loss(pred,clean))})
                    else:
                        d.update({'calibration_copy_mse':None,'calibration_predictor_mse':None})
            diag[key]=d
            models[key]=m.eval()
        local={k:{} for k in models}
        for i in tests:
            beat(f'SCORE SVReg suite seed {seed} view {i}')
            y,x,_=ref.load_feature_maps([files[i]],cols,'rgb')
            with torch.no_grad():
                pred={k:[] for k in models}
                for ar in np.array_split(x,32):
                    xx=torch.as_tensor(ar,device=dev,dtype=torch.float32)
                    b,r=unpack(xx,nbase)
                    b=((b-mu)/sig).clamp(-12,12)
                    for k,m in models.items(): pred[k].append(m(b,r)[0])
                for k,v in pred.items():local[k][views[i]]=score(y,torch.cat(v))
        results.update(local);atomic()
    means={k:sum(r['ause_common_mask'] for r in v.values())/len(v) for k,v in results.items()}
    dst=root/'paired_results.json'
    with dst.open('x') as f:
        json.dump({'manifest':man,'calibration':[views[i] for i in CAL],'diagnostics':diag,'per_camera':results,'means':means},f,indent=2,allow_nan=False)
    print(means,flush=True)

if __name__=='__main__':
    smoke()
    if sys.argv[1]!='--smoke':main(Path(sys.argv[1]))
