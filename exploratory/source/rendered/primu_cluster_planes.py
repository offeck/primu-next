"""All-source spherical grouping and independent source-evidence summaries."""
import numpy as np
import torch

K=8
STATS=["cov_mean","cov_std","cov_q10","cov_q50","cov_q90","error_std"]
EXTRA=[f"{name}_{j}" for name in ("top_error","top_present","group_error","group_present") for j in range(K)]+STATS+["all_pool","top_pool"]

def partition(centers, origin, k=K):
    x=np.asarray(centers,dtype=np.float64)-np.asarray(origin,dtype=np.float64)
    norm=np.linalg.norm(x,axis=1)
    if len(x)<k or not np.isfinite(x).all() or (norm<1e-8).any():
        raise ValueError("invalid camera positions for clustering")
    x=x/norm[:,None]
    seeds=[0]
    for _ in range(k-1):
        gap=1-(x@x[seeds].T).max(1)
        gap[seeds]=-np.inf
        idx=int(gap.argmax())
        if gap[idx]<1e-8: raise ValueError("not enough distinct camera directions")
        seeds.append(idx)
    c=x[seeds].copy()
    previous=None
    for _ in range(120):
        labels=(x@c.T).argmax(1)
        if previous is not None and np.array_equal(previous,labels): break
        counts=np.bincount(labels,minlength=k)
        if (counts==0).any(): raise ValueError("empty camera group")
        c=np.stack([x[labels==j].sum(0) for j in range(k)])
        length=np.linalg.norm(c,axis=1)
        if (length<1e-8).any(): raise ValueError("undefined center direction")
        c=c/length[:,None]
        previous=labels.copy()
    else: raise ValueError("spherical K-means did not converge")
    # Canonical group IDs are fixed once per scene, not by each Gaussian or target.
    order=sorted(range(k),key=lambda j:int(np.flatnonzero(labels==j)[0]))
    remap=np.empty(k,dtype=np.int64); remap[order]=np.arange(k)
    return remap[labels],c[order]

def planes(err,vis,dot,labels,k=K,kappa=8.):
    eligible=vis>0
    angle=torch.exp(kappa*(dot.clamp(-1,1)-1))
    w=angle*vis
    rank=dot.clamp(-1,1).masked_fill(~eligible,-torch.inf)
    idx=torch.argsort(rank,dim=1,descending=True,stable=True)[:,:k]
    val=rank.gather(1,idx)
    wt=w.gather(1,idx)
    te=err.gather(1,idx)*wt/wt.sum(1,keepdim=True).clamp_min(1e-20)
    j=labels.to(device=vis.device,dtype=torch.long)[None,:].expand_as(eligible)
    mass=w.new_zeros((w.shape[0],k)).scatter_add_(1,j,w)
    grouped=w.new_zeros((w.shape[0],k)).scatter_add_(1,j,w*err)
    total=w.sum(1,keepdim=True).clamp_min(1e-20)
    g=grouped/total
    all_pool=(w*err).sum(1,keepdim=True)/total
    n=eligible.sum(1,keepdim=True); den=n.clamp_min(1)
    def moments(x):
        mu=(x*eligible).sum(1,keepdim=True)/den
        sd=(((x-mu).square()*eligible).sum(1,keepdim=True)/den).sqrt()
        return mu,sd
    mu,sd=moments(vis)
    _,err_sd=moments(err)
    q=vis.masked_fill(~eligible,torch.inf).sort(dim=1).values
    quant=[torch.where(n>0,q.gather(1,((den-1)*f).round().long()),0) for f in (.1,.5,.9)]
    # Equal-sized matched models: 8 values plus 8 presence channels for either encoding.
    return torch.cat([te,val.isfinite().float(),g,(mass>0).float(),mu,sd,*quant,err_sd,all_pool,te.sum(1,keepdim=True)],1)

def smoke():
    a=np.linspace(0,2*np.pi,80,endpoint=False)
    x=np.stack((np.cos(a),np.sin(a),np.ones_like(a)*.1),1)
    a,c=partition(x,np.zeros(3)); b,d=partition(x,np.zeros(3))
    assert np.array_equal(a,b) and np.array_equal(c,d) and set(a)==set(range(8))
    # Hand-check groups, including an observed error of zero and an empty Gaussian.
    e=torch.tensor([[0.,.5,.9,.3,1.,.6,.2,.3,.4,.7],[0.]*10])
    v=torch.tensor([[1.,1.,0.,1.,0.,1.,1.,1.,1.,1.],[0.]*10])
    label=torch.tensor([0,0,1,1,2,2,3,4,5,6])
    y=planes(e,v,torch.zeros_like(v),label)
    assert y.shape==(2,len(EXTRA)) and torch.isfinite(y).all() and (y[1]==0).all()
    assert y[0,24]==1 and y[0,31]==0
    assert torch.allclose(y[0,16],torch.tensor(.5/8))
    assert torch.allclose(y[:,:8].sum(1),y[:,-1]) and torch.allclose(y[:,16:24].sum(1),y[:,-2])
    print("Spherical grouping, missing-view mask and matched sum parity OK")
if __name__=="__main__":smoke()
