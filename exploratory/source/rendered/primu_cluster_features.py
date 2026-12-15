"""Official PRIMU SH4 maps plus matched top-two pooling arms. CUDA only."""
from pathlib import Path
import json, os
import numpy as np
import torch
import PRIMU_create_feature_maps as base

import shutil
from primu_room_features import unit,cache
from primu_cluster_planes import partition,planes,EXTRA
from primu_paired_eval import BASE

@torch.no_grad()
def query(gs, cam, c, labels, kappa=8., batch=8192):
    errs,vis,centers=c
    xyz=gs.get_xyz
    output=torch.empty((len(xyz),len(EXTRA)),device=xyz.device,dtype=xyz.dtype)
    for lo in range(0,len(xyz),batch):
        hi=lo+batch
        x=xyz[lo:hi]
        dirs=unit(x[:,None]-centers[None])
        dot=(dirs*unit(x-cam.camera_center)[:,None]).sum(-1)
        output[lo:hi]=planes(errs[lo:hi],vis[lo:hi],dot,labels,kappa=kappa)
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
    bg=torch.full((3,),float(dataset.white_background),device="cuda")
    zeros=torch.zeros(1,device="cuda")
    stride=max(1,len(gs.get_xyz)//16000)
    center=gs.get_xyz[::stride].median(dim=0).values
    ids,centroids=partition(torch.stack([cam.camera_center for cam in train]).double().cpu().numpy(),center.double().cpu().numpy())
    labels=torch.tensor(ids.tolist(),device=gs.get_xyz.device,dtype=torch.long)
    groups=[[train_names[i] for i,k in enumerate(ids) if k==j] for j in range(8)]
    if {name for g in groups for name in g}!=set(train_names) or sum(map(len,groups))!=272 or not all(groups):
        raise ValueError("invalid all-camera partition")
    (model_path/"camera_groups.json").write_text(json.dumps({
        "algorithm":"spherical_kmeans_global_median_scene_center_v1",
        "members":groups,"centroids":centroids.tolist(),"scene_center":center.tolist(),
        "aggregation":"group contributions use globally normalized eligible angle times visibility weights",
    },indent=2,allow_nan=False))
    official=base.compute_gaussian_representations(gs,scene,dataset,pipe,sh_deg=4,kappa=kappa)
    cap=72
    budget=sum(4*int(cam.image_width)*int(cam.image_height)*cap for cam in test)+2*1024**3
    if shutil.disk_usage(out).free<budget:
        raise RuntimeError(f"insufficient scratch: need {budget} bytes after setup")
    c=cache(scene,gs,pipe,bg)
    extra=EXTRA
    for i,cam in enumerate(test):
        # The target RGB only enters official output as a label. query() receives only camera geometry.
        maps=base.render_feature_maps(dataset,gs,pipe,official,[cam],sh_deg=4,depth_scale=scene.depth_scale)[0]
        features=query(gs,cam,c,labels,kappa)
        for j,key in enumerate(extra):
            a=base.render(cam,gs,pipe,zeros,override_color=features[:,j:j+1].contiguous())["render"].mean(0)
            if not torch.isfinite(a).all():
                raise RuntimeError(f"nonfinite rendered feature {key}, view {i}")
            maps["ablation_"+key]=a.cpu().numpy()
        for vs,total in (([f"top_error_{j}" for j in range(8)],"top_pool"),([f"group_error_{j}" for j in range(8)],"all_pool")):
            if not np.allclose(sum(maps["ablation_"+v] for v in vs),maps["ablation_"+total],atol=2e-5,rtol=2e-4):
                raise RuntimeError("group/slot raster parity failure on "+names[i])
        if sum(np.asarray(a).nbytes for a in maps.values())>4*int(cam.image_width)*int(cam.image_height)*cap:
            raise RuntimeError("feature planes exceeded checked storage bound")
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
