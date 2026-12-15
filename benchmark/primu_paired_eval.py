"""Frozen, paired evaluator for a staged official PRIMU scene."""
import json, sys, os
from pathlib import Path
import numpy as np
import torch
import PRIMU_regressor as ref

MODES=("MAX","MAXnoAlpha","SUM","SUMnoAlpha","MEAN","MEANnoAlpha")
BASE=[f"visibility_map_{mode}_sh4" for mode in MODES]+["visibility_counter"]+[f"error_bp_map_{mode}_sh4" for mode in MODES]
CTX=["ablation_"+s for s in ("valid_1","valid_2","angle_1","angle_2","weight_1","weight_2")]
ARMS={"primu_sh4":BASE,"geometry_control":BASE+CTX,"weighted_pool":BASE+CTX+["ablation_pool"],
      "two_slots":BASE+CTX+["ablation_slot_1","ablation_slot_2"]}
CAL=(0,2,4,6)

def beat(phase):
    p=os.environ.get("PRIMU_HEARTBEAT")
    if p:
        q=Path(p)
        tmp=q.with_name(q.name+".tmp")
        tmp.write_text(phase+"\n")
        tmp.replace(q)
    print(phase,flush=True)

def score(y,p):
    y=torch.as_tensor(y,device="cuda",dtype=torch.float64)
    p=torch.as_tensor(p,device="cuda",dtype=torch.float64)
    if not (torch.isfinite(y).all() and torch.isfinite(p).all()):
        raise RuntimeError("nonfinite labels or prediction")
    # Same evaluation pixels across arms, including genuine zero error and zero prediction.
    oracle=y.sort(stable=True).values
    order=p.argsort(stable=True)
    r=torch.linspace(0,0.999,100,device=y.device,dtype=y.dtype)[:-1]
    n=((1-r)*len(y)).long().clamp_min(1)
    scale=y.mean()
    if scale<=0:
        raise RuntimeError("degenerate zero-error view")
    curve=(y[order].cumsum(0)[n-1]-oracle.cumsum(0)[n-1])/n/scale
    pearson=torch.corrcoef(torch.stack((y,p)))[0,1].item()
    if not np.isfinite(pearson):
        pearson=None
    return {"ause_common_mask":torch.trapz(curve,r).item(),"pearson":pearson,
            "pixels":len(y),"mean_rgb_abs_error":scale.item()}

def main(model):
    folder=Path(model)/"PRIMU/feature_maps_kappa8.00_sh4"
    source=folder/"test"
    manifest=json.loads((folder/"split_manifest.json").read_text())
    views=manifest["held_out"]
    files=sorted(source.glob("*_kappa8.00_SH4.npz"))
    if len(files)!=len(views) or len(views)<8 or [int(p.name[:5]) for p in files]!=list(range(len(views))):
        raise RuntimeError("missing or misordered held-out views")
    results={}
    for arm,features in ARMS.items():
        beat("FIT "+arm)
        y,x,_=ref.load_feature_maps([files[i] for i in CAL],features,"rgb")
        # Match the author's CPU scikit-learn implementation across all arms.
        reg=ref.train_regressor(y,x,"hgbr")
        del y,x
        results[arm]={}
        for i,p in enumerate(files):
            if i in CAL:
                continue
            beat(f"EVAL {arm} {i}")
            y,x,_=ref.load_feature_maps([p],features,"rgb")
            results[arm][views[i]]=score(y,reg.predict(x))
    metric="ause_common_mask"
    means={k:sum(r[metric] for r in v.values())/len(v) for k,v in results.items()}
    dst=Path(model)/"paired_results.json"
    with dst.open("x") as f:
        json.dump({"manifest":manifest,"calibration":[views[i] for i in CAL],"per_camera":results,"means":means},f,indent=2,allow_nan=False)
    print(means)

if __name__=="__main__":
    main(sys.argv[1])
