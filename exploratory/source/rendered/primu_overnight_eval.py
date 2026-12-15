"""Three predeclared PRIMU experiments on one public checkpoint and one camera split."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import PRIMU_regressor as ref
from primu_paired_eval import BASE, CAL, score, beat

def ctx(k):
    return ["ablation_"+f"{x}_{j}" for x in ("valid","angle","visibility") for j in range(1,k+1)]
def pooled(k): return BASE+ctx(k)+[f"ablation_pool_{k}"]
def slots(k): return BASE+ctx(k)+[f"ablation_slot{k}_{j}" for j in range(1,k+1)]
def alt(name): return BASE+ctx(4)+["ablation_"+name]

ARMS={"primu_sh4":BASE,"geo4_only":BASE+ctx(4)}
for k in (2,4,8):
    ARMS[f"pool{k}"]=pooled(k)
    ARMS[f"slots{k}"]=slots(k)
ARMS.update({k:alt(k) for k in ("uniform_4","angle_only_4","raw_residual_4","diverse_2")})
ARMS["weighted4_plus_dispersion"]=pooled(4)+["ablation_dispersion_4"]

def small_mlp(x,y):
    torch.manual_seed(42)
    dev="cuda"
    xx=torch.as_tensor(x,device=dev,dtype=torch.float32)
    yy=torch.as_tensor(y,device=dev,dtype=torch.float32)
    mu=xx.mean(0)
    sd=xx.std(0).clamp_min(1e-6)
    xx=((xx-mu)/sd).clamp(-12,12)
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.SiLU(),
            torch.nn.Linear(64,32),torch.nn.SiLU(),torch.nn.Linear(32,1)).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    for epoch in range(8):
        for idx in torch.randperm(len(xx),device=dev).split(4096):
            opt.zero_grad(set_to_none=True)
            out=model(xx[idx]).flatten()
            torch.nn.functional.mse_loss(out,yy[idx]).backward()
            opt.step()
        beat(f"MLP epoch {epoch+1}/8")
    @torch.no_grad()
    def predict(x):
        model.eval()
        v=[]
        for i in range(0,len(x),65536):
            h=torch.as_tensor(x[i:i+65536],device=dev,dtype=torch.float32)
            v.append(model(((h-mu)/sd).clamp(-12,12)).flatten().cpu().numpy())
        return np.concatenate(v)
    return predict

def main(model):
    folder=Path(model)/"PRIMU/feature_maps_kappa8.00_sh4"
    manifest=json.loads((folder/"split_manifest.json").read_text())
    views=manifest["held_out"]
    files=sorted((folder/"test").glob("*_kappa8.00_SH4.npz"))
    if manifest["checkpoint_iteration"]!=30000 or len(views)!=24 or len(files)!=24:
        raise RuntimeError("expected exact official public Garden roster")
    if [int(p.name[:5]) for p in files]!=list(range(len(views))):
        raise RuntimeError("feature views are missing or misordered")
    results={}
    trials=list(ARMS.items())+[("hgb4_matched_160k",slots(4)),("mlp4_matched_160k",slots(4))]
    for arm,features in trials:
        beat("FIT "+arm)
        y,x,_=ref.load_feature_maps([files[i] for i in CAL],features,"rgb")
        if "matched" in arm:
            keep=np.random.default_rng(42).choice(len(y),size=160000,replace=False)
            x=x[keep]
            y=y[keep]
        predict=small_mlp(x,y) if arm.startswith("mlp") else ref.train_regressor(y,x,"hgbr").predict
        del y,x
        results[arm]={}
        for i,p in enumerate(files):
            if i in CAL:
                continue
            beat(f"EVAL {arm} {i}")
            y,x,_=ref.load_feature_maps([p],features,"rgb")
            results[arm][views[i]]=score(y,predict(x))
        del predict
        with (Path(model)/"rolling_results.tmp").open("w") as f:
            json.dump(results,f,indent=2,allow_nan=False)
        (Path(model)/"rolling_results.tmp").replace(Path(model)/"rolling_results.json")
        pulse_dir=__import__("os").environ.get("PRIMU_ROLLING_OUTPUT")
        if pulse_dir:
            dest=Path(pulse_dir)
            tmp=dest.with_name(dest.name+".tmp")
            tmp.write_text(json.dumps({"completed_arms":list(results),"per_camera":results,"planned_arms":len(trials)},indent=2,allow_nan=False))
            tmp.replace(dest)
    metric="ause_common_mask"
    means={k:sum(r[metric] for r in v.values())/len(v) for k,v in results.items()}
    dst=Path(model)/"paired_results.json"
    with dst.open("x") as f:
        json.dump({"manifest":manifest,"calibration":[views[i] for i in CAL],"per_camera":results,"means":means},f,indent=2,allow_nan=False)
    print(means)

if __name__=="__main__":
    main(sys.argv[1])
