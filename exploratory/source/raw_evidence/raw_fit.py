"""Matched sampled-pixel calibration, retained heads and paired Room scoring."""
from pathlib import Path
import hashlib
import json
import os
import resource
import signal
import time
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from raw_backend import beat, save_json
from raw_data import Evidence, concatenate, subset, flat_features, summary_features
from raw_models import build_head
from raw_head_qualify import file_pins

CAL = (0,2,4,6)
SEEDS = (42,142,242)
STEPS, BATCH = 600, 256
GIB = 1024**3
_STOP = False
GROUPS = [
    {"v":8,"q":1,"r":4,"kinds":["summary_hgb","flat_hgb","flat_mlp"]},
    {"v":8,"q":4,"r":4,"kinds":["summary_hgb","flat_hgb","flat_mlp","view_attention","footprint_attention"]},
    {"v":32,"q":4,"r":4,"kinds":["view_attention","ray_attention"]},
    {"v":32,"q":4,"r":8,"kinds":["view_attention","ray_attention"]},
]

def name(kind,cfg):
    return f"{kind}_v{cfg['v']}_q{cfg['q']}_r{cfg['r']}"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024**2),b""): h.update(chunk)
    return h.hexdigest()

def stop(signum,frame):
    global _STOP
    _STOP=True

def storage_cap(stage, reserve=0):
    paths = [p for p in stage.glob("raw_*") if p.is_file()]
    for directory in ("raw_models", "raw_predictions", "raw_queries"):
        folder = stage / directory
        if folder.exists():
            paths.extend(p for p in folder.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in paths)
    if total + reserve > 512 * 1024**2:
        raise RuntimeError("Raw durable artifact cap of 512 MiB exceeded")
    return total

def boundary(stage,state):
    storage_cap(stage)
    save_json(stage/"raw_fit_progress.json",state)
    if _STOP or (stage/"STOP").exists():
        raise SystemExit("Stopped at a completed raw fit/evaluation boundary")

def save_torch(path,value):
    temp=path.with_name(path.name+".tmp")
    torch.save(value,temp)
    temp.replace(path)

def labels(folder,indices):
    result=[]
    for i in indices:
        with np.load(folder/f"{i:05d}.npz",allow_pickle=False) as d:
            result.append(torch.from_numpy(d["label"]).cuda())
    return torch.cat(result)

@torch.no_grad()
def predict_head(model,data,batch=512):
    return torch.cat([model(subset(data,slice(lo,lo+batch)))
                      for lo in range(0,len(data["global"]),batch)])

@torch.no_grad()
def metrics(y,p):
    y,p=y.double(),p.double()
    if not (torch.isfinite(y).all() and torch.isfinite(p).all()) or len(y)!=len(p):
        raise RuntimeError("Prediction/label cohort failed")
    order=p.argsort(stable=True)
    truth=y.sort(stable=True).values
    fraction=torch.linspace(0,.999,100,device="cuda",dtype=torch.float64)[:-1]
    count=((1-fraction)*len(y)).long().clamp_min(1)
    scale=y.mean()
    if not bool(scale>0): raise RuntimeError("Zero-error query cannot define AUSE")
    predicted=y[order].cumsum(0)[count-1]/count/scale
    oracle=truth.cumsum(0)[count-1]/count/scale
    curve=predicted-oracle
    pearson=torch.corrcoef(torch.stack((y,p)))[0,1]
    bins=[]
    for idx in order.tensor_split(10):
        bins.append({"pixels":len(idx),"mean_predicted":p[idx].mean().item(),"mean_observed":y[idx].mean().item()})
    return {"ause_common_mask":torch.trapz(curve,fraction).item(),
            "pearson":pearson.item() if torch.isfinite(pearson) else None,
            "mae":(y-p).abs().mean().item(),"rmse":((y-p)**2).mean().sqrt().item(),
            "pixels":len(y),"mean_rgb_abs_error":scale.item(),
            "fractions":fraction.cpu().tolist(),"predicted_curve":predicted.cpu().tolist(),
            "oracle_curve":oracle.cpu().tolist(),"calibration_deciles":bins}

def peak_gate(context):
    torch.cuda.synchronize()
    if torch.cuda.max_memory_reserved() > 27*GIB:
        raise RuntimeError("CUDA memory cap exceeded: " + context)

def train_neural(kind,data,y,seed,cfg,stage,manifest_hash,fit_started):
    peak_gate("before neural reset; includes input assembly and preceding HGB")
    tick=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model=build_head(kind,data)
    model.initialize_output(float(y.mean().item()))
    params=sum(p.numel() for p in model.parameters())
    active_count = params + sum(b.numel() for b in model.buffers()) + cfg["frozen_parameters"]
    if active_count>200_000_000: raise RuntimeError("Active model cap exceeded")
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    generator=torch.Generator(device="cuda").manual_seed(seed+1200)
    ident=name(kind,cfg)+f"__seed{seed}"
    path=stage/"raw_models"/(ident+".pt")
    trajectory=[]
    def fit_gate(context):
        peak_gate(context)
        if time.monotonic()-tick>1200 or time.monotonic()-fit_started>10800:
            raise RuntimeError("Neural or total fit time cap exceeded: " + context)
    fit_gate("normalization/model/optimizer construction")
    for step in range(1,STEPS+1):
        index=torch.randint(len(y),(BATCH,),device="cuda",generator=generator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction=model(subset(data,index))
        loss=(prediction-y[index]).square().mean()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite neural raw loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%50==0:
            torch.cuda.synchronize()
            trajectory.append({"step":step,"mse":loss.item(),"gradient_norm_before_clip":norm.item(),
                               "seconds":time.monotonic()-tick})
            beat(f"RAW_FIT {ident} {step}/{STEPS}")
            boundary(stage,{"phase":"neural_fit","arm":ident,"step":step,"planned_steps":STEPS})
            fit_gate("completed optimizer step")
        if step%100==0 or step==STEPS:
            save_torch(path,{"complete":step==STEPS,"step":step,"kind":kind,"seed":seed,"config":cfg,
                             "model":model.state_dict(),"optimizer":optimizer.state_dict(),
                             "minibatch_rng":generator.get_state(),"torch_rng":torch.get_rng_state(),
                             "cuda_rng":torch.cuda.get_rng_state(),"manifest_sha256":manifest_hash,
                             "head_source_pins":file_pins(),"trajectory":trajectory})
            fit_gate("saved checkpoint")
            storage_cap(stage)
    model.eval()
    with torch.no_grad():
        train_prediction=predict_head(model,data)
        train_rmse=(train_prediction-y).square().mean().sqrt().item()
    final_hash=sha(path)
    fit_gate("final checkpoint hash and complete calibration prediction")
    fit_seconds=time.monotonic()-tick
    meta={"id":ident,"arm":name(kind,cfg),"kind":kind,"seed":seed,"config":cfg,
          "path":path.name,"sha256":final_hash,"steps":STEPS,"batch_size":BATCH,
          "optimizer":"AdamW lr0.001 weight_decay0.0001; global gradient norm clip5",
          "trainable_parameters":params,"active_parameters_including_scene_and_normalization":active_count,
          "train_rmse":train_rmse,"fit_seconds":fit_seconds,"trajectory":trajectory,
          "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
          "max_cpu_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    del model,optimizer,train_prediction
    return meta

def train_hgb(kind,data,y,cfg,stage,manifest_hash):
    beat("RAW_FIT "+name(kind,cfg))
    boundary(stage,{"phase":"hgb_fit","arm":name(kind,cfg)})
    peak_gate("before HGB reset; includes input assembly and preceding fits")
    tick=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    feature_fn=summary_features if kind=="summary_hgb" else flat_features
    matrix=feature_fn(data).cpu().numpy()
    if cfg["frozen_parameters"] + 2_000_000 > 200_000_000 or matrix.shape[1] > 5000:
        raise RuntimeError("Conservative HGB scalar-storage reserve exceeds model budget")
    target=y.cpu().numpy()
    # Same author HGB estimator/settings, bounded common sampled calibration rows.
    model=HistGradientBoostingRegressor(max_iter=150,learning_rate=.3,validation_fraction=.2,
                                       random_state=42,categorical_features=None,
                                       scoring="neg_root_mean_squared_error",early_stopping=False)
    model.fit(matrix,target)
    ident=name(kind,cfg)+"__seed42"
    path=stage/"raw_models"/(ident+".joblib")
    joblib.dump(model,path,compress=3)
    peak_gate("completed HGB feature construction and fit")
    elapsed=time.monotonic()-tick
    boundary(stage,{"phase":"hgb_fit_saved","arm":ident,"seconds":elapsed})
    if elapsed>1200: raise RuntimeError("One HGB fit exceeded its predeclared 1200-second bound")
    return {"id":ident,"arm":name(kind,cfg),"kind":kind,"seed":42,"config":cfg,
            "path":path.name,"sha256":sha(path),"feature_width":matrix.shape[1],"fit_rows":len(target),
            "fit_seconds":elapsed,"manifest_sha256":manifest_hash,
            "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
            "max_cpu_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            "active_model_budget_with_conservative_hgb_reserve":cfg["frozen_parameters"]+2_000_000,
            "estimator":"author settings; 150 iterations, learning_rate0.3, no early stopping"}

def main(work_path):
    if not os.environ.get("PBS_JOBID") or torch.cuda.device_count()!=1:
        raise RuntimeError("Scheduled bound CUDA worker required")
    signal.signal(signal.SIGTERM,stop)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(False)
    work,stage=Path(work_path),Path(os.environ["STAGE"])
    gate=json.loads((stage/"raw_head_qualification.json").read_text())
    if gate.get("status")!="qualified" or gate["source_pins"]!=file_pins():
        raise RuntimeError("Raw head qualification mismatch")
    manifest_path=work/"raw_manifest.json"
    manifest=json.loads(manifest_path.read_text())
    if manifest.get("complete") is not True or manifest["calibration_indices"]!=list(CAL) or len(manifest["packets"])!=39:
        raise RuntimeError("Raw export/cohort incomplete")
    if manifest["geometry_sha256"]!=sha(work/"raw_geometry.npz"):
        raise RuntimeError("Frozen source geometry changed")
    if manifest["source_sha256"]!=sha(work/"raw_source.npy"):
        raise RuntimeError("Frozen raw source tape changed")
    folder=work/"raw_queries"
    for row in manifest["packets"]:
        if sha(folder/f"{row['index']:05d}.npz")!=row["sha256"]:
            raise RuntimeError("Query features/labels changed")
    manifest_hash=sha(manifest_path)
    evidence=Evidence(work,manifest)
    (stage/"raw_models").mkdir(exist_ok=False)
    (stage/"raw_predictions").mkdir(exist_ok=False)
    fit_started=time.monotonic()
    ytrain=labels(folder,CAL)
    if len(ytrain)!=4*8192: raise RuntimeError("Calibration pixel budget differs")
    roster=[]
    results={}
    prediction_cache={}
    timings=[]
    for group_index,group in enumerate(GROUPS):
        cfg={**group,"frozen_parameters":evidence.frozen}
        tick=time.monotonic()
        data=concatenate([evidence.assemble(folder/f"{i:05d}.npz",cfg["v"],cfg["q"],cfg["r"]) for i in CAL])
        peak_gate("complete calibration input assembly")
        assembly_seconds=time.monotonic()-tick
        if not torch.isfinite(ytrain).all(): raise RuntimeError("Invalid training labels")
        active=[]
        for kind in cfg["kinds"]:
            seeds=(42,) if kind.endswith("hgb") else SEEDS
            for seed in seeds:
                if time.monotonic()-fit_started>10800: raise RuntimeError("Fit/score total time cap exceeded")
                if kind.endswith("hgb"):
                    meta=train_hgb(kind,data,ytrain,cfg,stage,manifest_hash)
                else:
                    meta=train_neural(kind,data,ytrain,seed,cfg,stage,manifest_hash,fit_started)
                roster.append(meta);active.append(meta)
                results[meta["id"]]={}
                prediction_cache[meta["id"]]=[]
                save_json(stage/"raw_model_roster_partial.json",{"complete":False,"models":roster})
        del data
        torch.cuda.empty_cache()
        # The unchanged common-mask CUDA metric uses floating-point cumsum.
        # Strict deterministic training mode must not reject that reference path.
        torch.use_deterministic_algorithms(False)
        for i in range(39):
            if i in CAL: continue
            boundary(stage,{"phase":"score","group":group_index,"camera_index":i})
            tick=time.monotonic()
            data=evidence.assemble(folder/f"{i:05d}.npz",cfg["v"],cfg["q"],cfg["r"])
            y=labels(folder,[i])
            peak_gate("complete query input assembly")
            for meta in active:
                beat(f"RAW_SCORE {meta['id']} {i}/39")
                prediction_started=time.monotonic()
                path=stage/"raw_models"/meta["path"]
                if meta["kind"].endswith("hgb"):
                    fn=summary_features if meta["kind"]=="summary_hgb" else flat_features
                    model=joblib.load(path)
                    prediction=torch.from_numpy(model.predict(fn(data).cpu().numpy())).cuda()
                else:
                    saved=torch.load(path,map_location="cuda",weights_only=False)
                    if not saved["complete"] or saved["step"]!=STEPS or saved["manifest_sha256"]!=manifest_hash or saved["head_source_pins"]!=file_pins():
                        raise RuntimeError("Incomplete or mismatched neural checkpoint")
                    model=build_head(meta["kind"],data,fit_normalizer=False)
                    model.load_state_dict(saved["model"],strict=True)
                    model.eval()
                    with torch.no_grad(): prediction=predict_head(model,data)
                    del saved
                result=metrics(y,prediction)
                result["prediction_seconds_including_load"]=time.monotonic()-prediction_started
                result["pixels_sha256"]=manifest["packets"][i]["pixels_sha256"]
                result["label_sha256"]=manifest["packets"][i]["label_sha256"]
                results[meta["id"]][manifest["held_out"][i]]=result
                prediction_cache[meta["id"]].append(prediction.cpu().numpy())
                del model,prediction
            save_json(stage/"raw_results_partial.json",{"complete":False,"manifest_sha256":manifest_hash,
                                                       "models":roster,"per_camera":results})
            timings.append({"group":group_index,"camera":i,"assembly_fit_group_seconds":assembly_seconds,
                            "all_models_score_seconds":time.monotonic()-tick})
            del data,y
            if time.monotonic()-fit_started>10800 or torch.cuda.max_memory_reserved()>27*GIB:
                raise RuntimeError("Fit/score total time/memory cap exceeded")
        torch.cuda.empty_cache()
    if len(roster)!=28 or any(len(v)!=35 for v in results.values()):
        raise RuntimeError("Preregistered model/score roster incomplete")
    scored=[i for i in range(39) if i not in CAL]
    prediction_artifacts={}
    for meta in roster:
        p=stage/"raw_predictions"/(meta["id"]+".npz")
        np.savez_compressed(p,prediction=np.stack(prediction_cache[meta["id"]]),
                            camera_indices=np.asarray(scored,dtype=np.int32))
        prediction_artifacts[meta["id"]]={"path":str(p.relative_to(stage)),"sha256":sha(p)}
    arms={}
    for cfg in GROUPS:
        for kind in cfg["kinds"]:
            arm=name(kind,cfg)
            members=[m["id"] for m in roster if m["arm"]==arm]
            by_camera={view:sum(results[m][view]["ause_common_mask"] for m in members)/len(members)
                       for view in (manifest["held_out"][i] for i in scored)}
            seed_means={m:sum(v["ause_common_mask"] for v in results[m].values())/35 for m in members}
            arms[arm]={"replicates":members,"per_camera_seed_mean_ause":by_camera,
                       "seed_means":seed_means,"mean_ause":sum(by_camera.values())/35,
                       "fit_seconds_total":sum(m["fit_seconds"] for m in roster if m["arm"]==arm)}
    pairs=[
        ("flat_hgb_v8_q1_r4","summary_hgb_v8_q1_r4"),
        ("flat_mlp_v8_q1_r4","flat_hgb_v8_q1_r4"),
        ("summary_hgb_v8_q4_r4","summary_hgb_v8_q1_r4"),
        ("flat_hgb_v8_q4_r4","summary_hgb_v8_q4_r4"),
        ("flat_mlp_v8_q4_r4","flat_hgb_v8_q4_r4"),
        ("view_attention_v8_q4_r4","flat_mlp_v8_q4_r4"),
        ("footprint_attention_v8_q4_r4","view_attention_v8_q4_r4"),
        ("view_attention_v32_q4_r4","view_attention_v8_q4_r4"),
        ("ray_attention_v32_q4_r4","view_attention_v32_q4_r4"),
        ("view_attention_v32_q4_r8","view_attention_v32_q4_r4"),
        ("ray_attention_v32_q4_r8","view_attention_v32_q4_r8"),
        ("ray_attention_v32_q4_r8","ray_attention_v32_q4_r4")]
    contrasts={}
    for tested,control in pairs:
        delta={view:arms[tested]["per_camera_seed_mean_ause"][view]-value
               for view,value in arms[control]["per_camera_seed_mean_ause"].items()}
        contrasts[tested+"__minus__"+control]={"per_camera":delta,
            "mean_delta":sum(delta.values())/35,"views_with_lower_ause":sum(v<0 for v in delta.values())}
    result={"complete":True,"scope":"bounded raw evidence pilot; Room exploratory; sampled common pixels",
            "manifest_sha256":manifest_hash,"head_qualification":gate,"models":roster,
            "per_camera":results,"arms":arms,"paired_contrasts":contrasts,
            "prediction_artifacts":prediction_artifacts,"timings":timings,
            "total_fit_score_seconds":time.monotonic()-fit_started,
            "training":"fixed600 updates; all4 calibration cameras; no scored-camera tuning/early stopping",
            "no_claims":["official paper-table reproduction","full-image evaluation","all source views",
                         "lossless all-footprint/all-ray tape","cross-scene generalization","reconstruction improvement"],
            "unimplemented":manifest["unimplemented"]}
    if time.monotonic()-fit_started > 10800:
        raise RuntimeError("Total fit/score cap exceeded during artifact publication")
    storage_cap(stage, len(json.dumps(result,indent=2,allow_nan=False).encode())+64*1024+4096)
    boundary(stage,{"phase":"final_publication","complete_models":len(roster),"scored_views":35})
    save_json(stage/"raw_results.json",result)
    beat("RAW_EVIDENCE_COMPARISON_COMPLETE")

if __name__=="__main__":
    import sys
    main(sys.argv[1])
