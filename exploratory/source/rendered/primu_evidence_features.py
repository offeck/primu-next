"""Official PRIMU SH4 maps plus matched top-two pooling arms. CUDA only."""
from pathlib import Path
import json, os
import numpy as np
import torch
import PRIMU_create_feature_maps as base
from primu_evidence_stats import summarize, names, ray_maps

def unit(x):
    return torch.nn.functional.normalize(x, dim=-1)

@torch.no_grad()
def cache(scene, gs, pipe, bg):
    cams=scene.getTrainCameras()
    if len(cams) < 2:
        raise ValueError("need at least two training views")
    xyz=gs.get_xyz
    err=torch.empty((len(xyz),len(cams)),device=xyz.device,dtype=xyz.dtype)
    vis=torch.empty_like(err)
    center=[]
    m=base.VisMapMode
    for i,cam in enumerate(cams):
        rgb=base.render(cam, gs, pipe, bg)["render"].clamp(0,1)
        pix=(rgb-cam.original_image.to(xyz.device)).abs().mean(0)
        e=base.backproject(cam, gs, pipe, bg, map_to_bp=pix)
        v=base.backproject(cam, gs, pipe, bg)
        ev=e["bp_scalars"][:,m.SUM]
        vv=v["bp_scalars"][:,m.SUM]
        vc=v["bp_scalars"][:,m.PixCount]
        good=(vv>1e-8)&(vc>0)&torch.isfinite(ev)&torch.isfinite(vv)&torch.isfinite(vc)
        err[:,i]=torch.where(good,(ev/vv.clamp_min(1e-8)).clamp(0,1),0)
        vis[:,i]=torch.where(good,vv/vc.clamp_min(1),0)
        center.append(cam.camera_center)
        if "PRIMU_HEARTBEAT" in os.environ and i%4==0:
            h=Path(os.environ["PRIMU_HEARTBEAT"])
            tmp=h.with_name(h.name+".tmp")
            tmp.write_text(f"Slot cache training view {i+1}/{len(cams)}\n")
            tmp.replace(h)
    return err,vis,torch.stack(center,0)

EXTRA=[f"{name}_{j}" for name in ("valid","angle","visibility") for j in range(1,9)]
EXTRA+=["pool_2","pool_4","pool_8","uniform_4","angle_only_4","raw_residual_4","dispersion_4","diverse_2"]
EXTRA += [f"slot{k}_{j}" for k in (2,4,8) for j in range(1,k+1)]
EXTRA += names

@torch.no_grad()
def query(gs, cam, c, kappa=8., batch=8192):
    errs,vis,centers=c
    xyz=gs.get_xyz
    output=torch.empty((len(xyz),len(EXTRA)),device=xyz.device,dtype=xyz.dtype)
    for lo in range(0,len(xyz),batch):
        hi=lo+batch
        x=xyz[lo:hi]
        dirs=unit(x[:,None]-centers[None])
        dot=(dirs*unit(x-cam.camera_center)[:,None]).sum(-1).clamp(-1,1)
        eligible=vis[lo:hi]>0
        idx=torch.argsort(dot.masked_fill(~eligible,-torch.inf),dim=1,descending=True,stable=True)[:,:8]
        ok=eligible.gather(1,idx)
        cos=dot.gather(1,idx)
        v=vis[lo:hi].gather(1,idx)
        e=errs[lo:hi].gather(1,idx)*ok
        angular=torch.exp(kappa*(cos-1))*ok
        def normalized(w):
            return w/w.sum(1,keepdim=True).clamp_min(1e-20)
        def pool(w,z):
            return (w*z).sum(1,keepdim=True)
        weights={k:normalized((angular*v)[:,:k]) for k in (2,4,8)}
        residual={k:e[:,:k]*w for k,w in weights.items()}
        pools=[residual[k].sum(1,keepdim=True) for k in (2,4,8)]
        uniform=pool(normalized(ok[:,:4].float()),e[:,:4])
        only_angle=pool(normalized(angular[:,:4]),e[:,:4])
        raw_residual=pool(weights[4],(e*v)[:,:4])
        dispersion=pool(weights[4],(e[:,:4]-pools[1]).square()).clamp_min(0).sqrt()
        first=idx[:,:1]
        firstdir=dirs.gather(1,first.unsqueeze(-1).expand(-1,-1,3))
        redundancy=(dirs*firstdir).sum(-1)
        dscore=(dot-0.25*redundancy).masked_fill(~eligible,-torch.inf)
        dscore.scatter_(1,first,-torch.inf)
        didx=torch.cat((first,dscore.argmax(1,keepdim=True)),1)
        valid=eligible.gather(1,didx)
        valid[:,1] &= eligible.sum(1)>1
        dw=normalized(torch.exp(kappa*(dot.gather(1,didx)-1))*vis[lo:hi].gather(1,didx)*valid)
        diverse=pool(dw,errs[lo:hi].gather(1,didx)*valid)
        summaries=summarize(v,ok,angular,dirs.gather(1,idx.unsqueeze(-1).expand(-1,-1,3)),errs[lo:hi],vis[lo:hi],dot,eligible,kappa)
        output[lo:hi]=torch.cat([ok.float(),torch.where(ok,(cos+1)/2,0),v,*pools,
                        uniform,only_angle,raw_residual,dispersion,diverse,*[residual[k] for k in (2,4,8)],summaries],1)
    return output

@torch.no_grad()
def export(dataset, pipe, model_path, kappa=8.):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory")
    gs=base.GaussianModel(dataset.sh_degree)
    scene=base.Scene(dataset, gs, load_iteration=-1, shuffle=False)
    train=scene.getTrainCameras()
    test=scene.getTestCameras()
    names=[c.image_name for c in test]
    train_names=[c.image_name for c in train]
    if len(test)!=39 or len(train)!=272 or set(names)&set(train_names) or len(set(names))!=len(names):
        raise ValueError("expected >=8 uniquely identified unseen cameras")
    model_path=Path(model_path)
    pub=json.loads((model_path/"public_checkpoint.json").read_text())
    if pub["training_config"] != {"eval": True, "images": "images_2", "resolution": 1, "sh_degree": 3, "white_background": False}:
        raise ValueError("official checkpoint training metadata changed")
    archive_cameras=pub["camera_names"]
    if archive_cameras[:len(names)] != names or set(archive_cameras[len(names):]) != set(train_names) or len(archive_cameras) != len(names)+len(train_names):
        raise ValueError("official checkpoint evaluation list and local splits differ")
    out=model_path/"PRIMU"/f"feature_maps_kappa{kappa:.2f}_sh4"/"test"
    out.mkdir(parents=True,exist_ok=False)
    import shutil
    # Bound uncompressed feature bytes at actual camera sizes; reserve space
    # for headers, allocator/runtime artifacts and intermediate files.
    max_planes=76
    budget=sum(4*int(cam.image_width)*int(cam.image_height)*max_planes for cam in test)+2*1024**3
    if shutil.disk_usage(out).free<budget:
        raise RuntimeError(f'insufficient scratch after installation for feature maps; require {budget} bytes')

    bg=torch.full((3,),float(dataset.white_background),device="cuda")
    zeros=torch.zeros(1,device="cuda")
    official=base.compute_gaussian_representations(gs,scene,dataset,pipe,sh_deg=4,kappa=kappa)
    c=cache(scene,gs,pipe,bg)
    extra=EXTRA
    for i,cam in enumerate(test):
        # The target RGB only enters official output as a label. query() receives only camera geometry.
        maps=base.render_feature_maps(dataset,gs,pipe,official,[cam],sh_deg=4,depth_scale=scene.depth_scale)[0]
        features=query(gs,cam,c,kappa)
        for j,key in enumerate(extra):
            a=base.render(cam,gs,pipe,zeros,override_color=features[:,j:j+1].contiguous())["render"].mean(0)
            if not torch.isfinite(a).all():
                raise RuntimeError(f"nonfinite rendered feature {key}, view {i}")
            maps["ablation_"+key]=a.cpu().numpy()
        for k in (2,4,8):
            parts=sum(maps[f"ablation_slot{k}_{j}"] for j in range(1,k+1))
            if not np.allclose(maps[f"ablation_pool_{k}"],parts,atol=2e-5,rtol=2e-4):
                raise RuntimeError(f"pool/slot raster parity failure on view {i}, K={k}")
        maps.update(ray_maps(base,cam,gs,pipe,i==0))
        unused=['pool_2','pool_4','uniform_4','angle_only_4','raw_residual_4','dispersion_4','diverse_2']
        unused += [f'slot{k}_{j}' for k in (2,4) for j in range(1,k+1)]
        for key in unused: del maps['ablation_'+key]
        actual_bytes=sum(np.asarray(value).nbytes for value in maps.values())
        if actual_bytes>4*int(cam.image_width)*int(cam.image_height)*max_planes:
            raise RuntimeError('feature planes exceeded the checked storage bound')

        dest=out/f"{i:05d}_kappa{kappa:.2f}_SH4.npz"
        np.savez(dest,**maps)
        msg=f"FEATURE_VIEW_DONE {i} {names[i]}"
        if os.environ.get("PRIMU_HEARTBEAT"):
            h=Path(os.environ["PRIMU_HEARTBEAT"])
            tmp=h.with_name(h.name+".tmp")
            tmp.write_text(msg+"\n")
            tmp.replace(h)
        print(msg,flush=True)
    (out.parent/"split_manifest.json").write_text(json.dumps({"train":train_names,"held_out":names,"checkpoint_iteration":scene.loaded_iter},indent=2))

if __name__=="__main__":
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, parse_args_with_cfg_args
    parser=ArgumentParser()
    lp=ModelParams(parser)
    pp=PipelineParams(parser)
    args=parse_args_with_cfg_args(parser)
    export(lp.extract(args),pp.extract(args),args.model_path)
