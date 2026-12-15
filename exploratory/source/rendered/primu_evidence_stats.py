"""Pure coverage aggregation and contribution-weighted Gaussian ray moments."""
import math
import torch

names=['cov_max','cov_mean','cov_median','cov_q10','cov_q90','cov_std','cov_hmean','cov_lme',
       'cov_weighted','cov_support','cov_good_count','cov_direction_div','all_pool','all_support']

def summary_values(v,ok,a,dirs):
    v=torch.where(ok,v,0)
    n=ok.sum(1,keepdim=True); den=n.clamp_min(1); active=n>0
    mean=v.sum(1,keepdim=True)/den
    sd=torch.sqrt(((v-mean).square()*ok).sum(1,keepdim=True)/den)
    sorted_v=v.masked_fill(~ok,float('inf')).sort(dim=1).values
    def quantile(q):
        ix=(den-1)*q
        lo=ix.floor().long();hi=ix.ceil().long()
        x=sorted_v.gather(1,lo).masked_fill(~active,0)
        h=sorted_v.gather(1,hi).masked_fill(~active,0)
        return x+(h-x)*(ix-lo)
    harmonic=den/(ok/v.clamp_min(1e-8)).sum(1,keepdim=True).clamp_min(1e-8)
    lme=(torch.logsumexp((6*v).masked_fill(~ok,-1e9),dim=1,keepdim=True)-den.log())/6
    support=(a*v).sum(1,keepdim=True)
    wt=support/a.sum(1,keepdim=True).clamp_min(1e-20)
    # threshold fixed before any scoring on Room; use fraction of all 8 slots.
    count=(ok&(v>=.10)).sum(1,keepdim=True)/v.shape[1]
    diversity=1-(dirs*ok.unsqueeze(-1)).sum(1).norm(dim=-1,keepdim=True)/den
    vals=[v.amax(1,keepdim=True),mean,quantile(.5),quantile(.1),quantile(.9),sd,
          harmonic,lme,wt,support,count,diversity.clamp(0,1)]
    return torch.cat([x.masked_fill(~active,0) for x in vals],dim=1)

def summarize(v,ok,angular,dirs,all_e,all_v,dot,eligible,kappa):
    out=summary_values(v,ok,angular,dirs)
    w=torch.exp(kappa*(dot-1))*torch.where(eligible,all_v,0)
    total=w.sum(1,keepdim=True)
    pool=(all_e*w).sum(1,keepdim=True)/total.clamp_min(1e-20)
    return torch.cat([out,pool,total],dim=1)

def normalized_moments(r):
    mass=r[0]; good=mass>=1e-4; denom=mass.clamp_min(1e-4)
    mean=(r[1]/denom).masked_fill(~good,0)
    var=(r[2]/denom-mean.square()).clamp_min(0).masked_fill(~good,0)
    return mass,mean,var.sqrt()

@torch.no_grad()
def cuda_moment_check():
    from gsplat import rasterization
    dev='cuda'
    z=torch.tensor([.5,1.],device=dev)
    means=torch.tensor([[0.,0.,1.],[0.,0.,2.]],device=dev)
    quat=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]],device=dev)
    scales=torch.full((2,3),.25,device=dev)
    op=torch.full((2,),.5,device=dev)
    colors=torch.stack([torch.ones_like(z),z,z.square()],dim=1)
    K=torch.tensor([[[6.,0.,2.5],[0.,6.,2.5],[0.,0.,1.]]],device=dev)
    image,al,_=rasterization(means,quat,scales,op,colors,torch.eye(4,device=dev)[None],K,5,5,
                             backgrounds=torch.zeros((1,3),device=dev),packed=False)
    mass,mu,sd=normalized_moments(image[0].permute(2,0,1))
    exp_mu=(.5*.5+.25*1)/.75
    exp_sd=math.sqrt((.5*.25+.25)/.75-exp_mu**2)
    got=torch.stack([al[0,2,2,0],mass[2,2],mu[2,2],sd[2,2]])
    expect=torch.tensor([.75,.75,exp_mu,exp_sd],device=dev)
    if not torch.allclose(got,expect,atol=2e-4,rtol=2e-4):
        raise RuntimeError('CUDA two-depth Gaussian moment gate failed: '+str(got.tolist()))
    print('CUDA two-depth Gaussian ray moment gate passed',flush=True)

@torch.no_grad()
def ray_maps(base,cam,gs,pipe,check):
    M=cam.world_view_transform
    xyz=gs.get_xyz
    z=xyz@M[:3,2]+M[3,2]
    scale=z.max().clamp_min(1e-4)
    z=(z/scale).clamp(0,1)
    rgb=torch.stack([torch.ones_like(z),z,z.square()],dim=1).contiguous()
    bg=torch.zeros(3,device=xyz.device)
    hit=base.render(cam,gs,pipe,bg,override_color=rgb)
    mass,mean,sd=normalized_moments(hit['render'])
    if check:
        cuda_moment_check()
        expected=base.render(cam,gs,pipe,bg,render_mode='ED')
        alpha=hit['alpha'].squeeze(-1)
        if alpha.shape!=mass.shape or not torch.allclose(alpha,mass,atol=2e-5,rtol=2e-4):
            raise RuntimeError('ray mass disagrees with raster alpha')
        agree=(mass>.15)&torch.isfinite(expected['render'][0])
        if agree.sum().item()<1024 or not torch.allclose(mean[agree],expected['render'][0][agree]/scale,atol=2e-4,rtol=1e-3):
            raise RuntimeError('weighted depth disagrees with gsplat expected depth')
    out={'ray_alpha':mass,'ray_depth_mean':mean,'ray_depth_sd':sd}
    if not all(torch.isfinite(y).all() for y in out.values()):raise RuntimeError('nonfinite ray statistics')
    if check:print('Ray mass and normalized depth parity passed',flush=True)
    return {k:x.cpu().numpy() for k,x in out.items()}

def smoke():
    v=torch.tensor([[.2,.8,4.,5.],[0.,0.,0.,0.],[.5,2.,3.,4.]])
    ok=torch.tensor([[True,True,False,False],[False]*4,[True,False,False,False]])
    dirs=torch.zeros(3,4,3); dirs[:,0,0]=1; dirs[:,1,0]=-1
    x=summary_values(v,ok,ok.float(),dirs)
    assert torch.isfinite(x).all() and torch.equal(x[1],torch.zeros_like(x[1]))
    assert torch.allclose(x[0,:7],torch.tensor([.8,.5,.5,.26,.74,.3,.32]),atol=1e-6)
    assert torch.allclose(x[0,8:],torch.tensor([.5,1.,.5,1.]),atol=1e-6)
    assert torch.allclose(x[2,0:7],torch.tensor([.5,.5,.5,.5,.5,0,.5]),atol=1e-6)
    a,mu,sd=normalized_moments(torch.tensor([[1.,0.],[.5,0.],[.34,0.]]))
    assert torch.allclose(mu,torch.tensor([.5,0.])) and torch.allclose(sd,torch.tensor([.3,0.]),atol=1e-6)
    print('Masked quantiles, harmonic coverage, directional diversity and ray moments passed')

if __name__=='__main__':smoke()
