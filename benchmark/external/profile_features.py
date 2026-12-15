"""Native SH3, SH4 uncertainty, fixed observation identities."""
from pathlib import Path
import json, os, time

def tick():
    torch.cuda.synchronize()
    return time.perf_counter()

import numpy as np
import torch
import PRIMU_create_feature_maps as base
from primu_paired_eval import BASE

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
    et,vt=torch.empty_like(err),torch.empty_like(vis)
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
        en=e["bp_scalars"][:,m.SUMnoAlpha]
        vn=v["bp_scalars"][:,m.SUMnoAlpha]
        if (good & (~torch.isfinite(en) | ~torch.isfinite(vn) | (vn<=1e-8))).any():
            raise ValueError("invalid paired noAlpha observation")
        et[:,i]=torch.where(good,(en/vn.clamp_min(1e-8)).clamp(0,1),0)
        vt[:,i]=torch.where(good,vn/vc.clamp_min(1),0)
        center.append(cam.camera_center)
        if "PRIMU_HEARTBEAT" in os.environ and i%4==0:
            h=Path(os.environ["PRIMU_HEARTBEAT"])
            tmp=h.with_name(h.name+".tmp")
            tmp.write_text(f"Slot cache training view {i+1}/{len(cams)}\n")
            tmp.replace(h)
    return err,vis,et,vt,torch.stack(center,0)

EXTRA=[f"{n}_{j}" for n in ("valid","angle","visibility","slot8","visibility_noalpha","slot8_noalpha") for j in range(1,9)]
EXTRA+=["cov_mean","cov_max","cov_mean_noalpha","pool_8","pool_8_noalpha"]

@torch.no_grad()
def query(gs, cam, c, kappa=8., batch=8192):
    errs,vis,et,vt,centers=c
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
        no=vt[lo:hi].gather(1,idx)*ok
        sa=e*normalized(angular*v)
        st=et[lo:hi].gather(1,idx)*ok*normalized(angular*no)
        n=ok.sum(1,keepdim=True).clamp_min(1)
        def pad(a):
            return torch.nn.functional.pad(a,(0,8-a.shape[1])) if a.shape[1]<8 else a
        output[lo:hi]=torch.cat([pad(a) for a in (ok.float(),torch.where(ok,(cos+1)/2,0),v,sa,no,st)]+[
            v.sum(1,True)/n,v.amax(1,True),no.sum(1,True)/n,sa.sum(1,True),st.sum(1,True)],1)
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
    model_path=Path(model_path)
    if Path('inputs.json').exists():
        info=json.loads(Path('inputs.json').read_text())
        if len(test)<2 or len(train)<4 or len(set(names+train_names))!=len(names)+len(train_names):
            raise ValueError('invalid external camera partition')
        if scene.loaded_iter!=30000: raise ValueError('wrong training dose')
        if info['scene'] in ('basket','africa','statue','torch'):
            ids={'basket':[42,44,46,48],'africa':[6,8,10,12],'statue':[68,70,72,74],'torch':[9,11,13,15]}[info['scene']]
            expected=sorted(Path(k).stem for k in info['source'] if k.startswith('images/'))
            if sorted(names+train_names)!=expected or names!=[expected[i] for i in ids]:
                raise ValueError('LF split')
        elif sorted(names+train_names)[::8]!=names:
            raise ValueError('LLFF split')
        if info['scene']=='horns' and (len(train),len(test))!=(54,8): raise ValueError('LLFF split')
        Path('publisher_manifest.json').write_text(json.dumps(dict(scene=info['scene'],train=sorted(train_names),held_out=names)))
    else:
        if len(test)<5 or len(train)<8 or set(names)&set(train_names) or len(set(names))!=len(names):
            raise ValueError("expected >=8 uniquely identified unseen cameras")
        model_path=Path(model_path)
        pub=json.loads((model_path/"public_checkpoint.json").read_text())
        if pub["training_config"] != {"eval": True, "images": dataset.images, "resolution": 1, "sh_degree": 3, "white_background": False}:
            raise ValueError("official checkpoint training metadata changed")
        archive_cameras=pub["camera_names"]
        if archive_cameras[:len(names)] != names or set(archive_cameras[len(names):]) != set(train_names) or len(archive_cameras) != len(names)+len(train_names):
            raise ValueError("official checkpoint evaluation list and local splits differ")
    out=model_path/"PRIMU"/f"feature_maps_kappa{kappa:.2f}_sh4"/"test"
    out.mkdir(parents=True,exist_ok=False)
    import shutil
    # Bound uncompressed feature bytes at actual camera sizes; reserve space
    # for headers, allocator/runtime artifacts and intermediate files.
    max_planes=len(BASE)+len(EXTRA)+8
    budget=sum(4*int(cam.image_width)*int(cam.image_height)*max_planes for cam in test)+2*1024**3
    if shutil.disk_usage(out).free<budget:
        raise RuntimeError(f'insufficient scratch after installation for feature maps; require {budget} bytes')

    bg=torch.full((3,),float(dataset.white_background),device="cuda")
    zeros=torch.zeros(1,device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start=tick()
    official=base.compute_gaussian_representations(gs,scene,dataset,pipe,sh_deg=4,kappa=kappa)
    end_base=tick()
    base_peak=torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    c=cache(scene,gs,pipe,bg)
    end_slots=tick()
    profile=dict(base_preparation_s=end_base-start,extra_preparation_s=end_slots-end_base,
                 base_peak_bytes=base_peak,combined_preparation_peak_bytes=torch.cuda.max_memory_allocated(),
                 cache_bytes=sum(t.numel()*t.element_size() for t in c),gpu=torch.cuda.get_device_name(),views=[])
    extra=EXTRA
    for i,cam in enumerate(test):
        # The target RGB only enters official output as a label. query() receives only camera geometry.
        torch.cuda.reset_peak_memory_stats()
        t0=tick()
        maps=base.render_feature_maps(dataset,gs,pipe,official,[cam],sh_deg=4,depth_scale=scene.depth_scale)[0]
        maps={k:maps[k] for k in BASE+["gt_rgb","pred_rgb"]+[key for key in ("gt_depth","pred_depth") if key in maps]}
        t1=tick()
        features=query(gs,cam,c,kappa)
        t2=tick()
        by_field={}
        for j,key in enumerate(extra):
            begin=tick()
            a=base.render(cam,gs,pipe,zeros,override_color=features[:,j:j+1].contiguous())["render"].mean(0)
            if not torch.isfinite(a).all():
                raise RuntimeError(f"nonfinite rendered feature {key}, view {i}")
            maps["ablation_"+key]=a.cpu().numpy()
            by_field[key]=tick()-begin
        profile['views'].append(dict(camera=names[i],base_export_s=t1-t0,query_s=t2-t1,
            field_export_s=by_field,peak_bytes=torch.cuda.max_memory_allocated()))
        del features,a
        for suffix in ("","_noalpha"):
            parts=sum(maps[f"ablation_slot8{suffix}_{j}"] for j in range(1,9))
            if not np.allclose(maps["ablation_pool_8"+suffix],parts,atol=2e-5,rtol=2e-4):
                raise RuntimeError(f"raster parity failure {i} {suffix}")
        del maps["ablation_pool_8_noalpha"]
        actual_bytes=sum(np.asarray(value).nbytes for value in maps.values())
        if actual_bytes>4*int(cam.image_width)*int(cam.image_height)*max_planes:
            raise RuntimeError('feature planes exceeded the checked storage bound')

        dest=out/f"{i:05d}_kappa{kappa:.2f}_SH4.npz"
        np.savez(dest,**maps)
        del maps
        msg=f"FEATURE_VIEW_DONE {i} {names[i]}"
        if os.environ.get("PRIMU_HEARTBEAT"):
            h=Path(os.environ["PRIMU_HEARTBEAT"])
            tmp=h.with_name(h.name+".tmp")
            tmp.write_text(msg+"\n")
            tmp.replace(h)
        print(msg,flush=True)
    Path('profile.json').write_text(json.dumps(profile))
    (out.parent/"split_manifest.json").write_text(json.dumps({"train":train_names,"held_out":names,"checkpoint_iteration":scene.loaded_iter},indent=2))

if __name__=="__main__":
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, parse_args_with_cfg_args
    parser=ArgumentParser()
    lp=ModelParams(parser)
    pp=PipelineParams(parser)
    args=parse_args_with_cfg_args(parser)
    export(lp.extract(args),pp.extract(args),args.model_path)
