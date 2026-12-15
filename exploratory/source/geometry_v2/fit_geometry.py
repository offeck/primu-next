"""Train the unchanged 24 geometry controls against one pre-photo Room split lock."""
import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import select_geometry as select
from select_geometry import (SCHEMA, STAGE, THRESHOLDS, Progress, StopRequested, core,
    canonical_digest, atomic_json, file_digest, read, require)
import run_geometry as v1
from run_geometry import (load_view,sample_view,forward_head,score,BASE,COLUMNS,unpack,
                          MODES,SEEDS,TRAINING)

DATA = "7c83987829328c7a13b2e984849eed58fce711cb25d0d5fae38d3d39fdeb265e"
TILED = "4cdd298415e47c54eaca34ac6862e3f0f12874dfdbaea7de448b366e22d3658a"


def read_lock(args):
    out = args.output
    require(file_digest(out/"split_lock.json")==args.lock_sha256,"wrong split lock")
    lock = read(out/"split_lock.json")
    require(lock["schema"]==SCHEMA and lock["source_sha256"]==os.environ["BOOKING_SOURCE_SHA256"]
            and lock["job"]==os.environ["PBS_JOBID"] and lock["thresholds"]==THRESHOLDS
            and lock["metadata_sha256"]==select.METADATA
            and lock["public_checkpoint_sha256"]==file_digest(args.model/"public_checkpoint.json")
            and lock["geometry_qualification"]["qualified"] is True
            and set(lock["artifacts"])==set(select.LOCK_FILES),"unqualified or foreign selection")
    for name,pin in lock["artifacts"].items():
        require(file_digest(out/name)==pin,"changed geometry receipt "+name)
    return lock


def validate_graph(out,lock):
    choice = read(out/"selected_quartet.json")
    manifest = read(out/"geometry_manifest.json")
    rule = read(out/"selection_rule.json")
    require(choice==lock["selection"] and choice["rule"]==select.RULE and choice["photos_opened"]==0
            and manifest["split"]==lock["split"] and manifest["thresholds"]==THRESHOLDS
            and rule["rule"]==select.RULE and rule["training"]==TRAINING and rule["modes"]==list(MODES)
            and rule["seeds"]==list(SEEDS) and rule["driver_sha256"]==file_digest(select.__file__)
            and rule["allow_reselection"] is False,"selection or methods differ")
    recorded = read(out/"all_geometry_edges.json")
    # Repeat only the 741 pose calculations. Dense matches are verified from the
    # selection receipts and their ordered, hash-bound pair banks.
    poses = select.pose_graph(manifest["cameras"])
    require(len(recorded)==len(poses)==741,"missing camera pairs")
    accepted = set()
    for (edge,expected),row in zip(poses.items(),recorded):
        require((row["a"],row["b"])==edge and row["pose_eligible"]==expected["pose_eligible"]
                and all(abs(row[key]-expected[key])<=1e-10 for key in
                        ("depth_scale","relative_baseline","axis_degrees","rotation_degrees")),
                "pose eligibility differs")
        directions = row["directions"]
        if not expected["pose_eligible"]:
            require(not directions and row["status"]=="rejected_pose","ineligible edge used")
            continue
        require(len(directions)==2,"missing bidirectional match")
        eligible = min(d["counts"]["accepted"] for d in directions)>=THRESHOLDS["minimum_pairs_each_direction"]
        require(row["status"]==("accepted" if eligible else "rejected_pair_count"),
                "incorrect dense decision")
        if eligible:
            accepted.add(edge)
    cal,tried = select.first_connected(accepted)
    tests = [i for i in select.ALL if i not in cal]
    require(len(cal)==len(core.CAL)==4 and cal==choice["calibration_indices"]
            and tried==choice["quartets_checked"] and tests==choice["test_indices"]
            and len(tests)==35 and not set(cal).intersection(tests)
            and choice["calibration"]==[lock["split"]["held_out"][i] for i in cal]
            and choice["scored"]==[lock["split"]["held_out"][i] for i in tests],
            "calibration cohort or complement differs")
    rows = {(r["a"],r["b"]):r for r in recorded}
    return cal,tests,rows


def pair_bank(out,nodes,rows,calibration):
    label = "calibration" if calibration else "development_test"
    report = read(out/(label+"_geometry.json"))
    candidates = (list(itertools.combinations(nodes,2)) if calibration
                  else select.test_candidates(rows,nodes))
    accepted = [edge for edge in candidates if rows[edge]["status"]=="accepted"]
    covered = sorted({i for edge in accepted for i in edge})
    good = core.connected(nodes,accepted) if calibration else len(covered)>=THRESHOLDS["minimum_test_cameras"]
    require(good and report["qualified"] and report["requested_cameras"]==nodes
            and report["edges"]==[rows[p] for p in candidates]
            and report["accepted_edges"]==[list(p) for p in accepted]
            and report["covered_cameras"]==covered and report["pair_file"]==label+"_pairs.npz"
            and report["pair_sha256"]==file_digest(out/report["pair_file"]),
            "induced graph differs for "+label)
    with np.load(out/report["pair_file"],allow_pickle=False) as data:
        pairs = {k:torch.as_tensor(data[k],device="cuda") for k in data.files}
    n = report["retained_ordered_pairs"]
    widths = dict(a=(),b=(),uv_a=(2,),uv_b=(2,),pose=(12,),edge=())
    require(set(pairs)==set(widths) and all(t.shape==(n,*widths[k]) and
            t.dtype==(torch.float32 if widths[k] else torch.int64) and torch.isfinite(t).all()
            for k,t in pairs.items()),"invalid ordered matches")
    groups,counts = [],[]
    for idx,edge in enumerate(candidates):
        if edge in accepted:
            for (a,b),d in zip((edge,edge[::-1]),rows[edge]["directions"]):
                groups.append([a,b,idx])
                counts.append(min(d["counts"]["accepted"],THRESHOLDS["retained_pairs_each_direction_max"]))
    expected = torch.repeat_interleave(torch.tensor(groups,device="cuda",dtype=torch.long),
                torch.tensor(counts,device="cuda",dtype=torch.long),dim=0)
    require(sum(counts)==n and torch.equal(expected,
            torch.stack((pairs["a"],pairs["b"],pairs["edge"]),1)),
            "wrong endpoints, direction, retained count or outside camera")
    return report,pairs


def prepare_calibration(files, pair_bank, progress, cal):
    common_x, common_y, row_identity = [], [], []
    n = len(pair_bank["a"])
    paired = {key: torch.full(shape, torch.nan, device="cuda") for key, shape in (
        ("xa", (n, len(COLUMNS))), ("xb", (n, len(COLUMNS))),
        ("ya", (n,)), ("yb", (n,)))}
    for j, view in enumerate(cal):
        progress.beat(f"FIT INPUT clean calibration view {view}")
        x, y = load_view(files[view])
        if tuple(y.shape)!=select.SIZE or y.numel() < TRAINING["calibration_rows_each_view"]:
            raise RuntimeError("Not enough calibration pixels for the fixed row budget")
        # Keep the original sampling seed per position in the new sorted quartet.
        indices = np.random.default_rng(20261214+j).choice(
            y.numel(), TRAINING["calibration_rows_each_view"], replace=False)
        row_identity.append({"view": view,
                             "sha256": __import__("hashlib").sha256(indices.tobytes()).hexdigest()})
        ix = torch.as_tensor(indices, device="cuda")
        common_x.append(x.reshape(-1, len(COLUMNS))[ix])
        common_y.append(y.flatten()[ix])
        for side in ("a", "b"):
            rows = (pair_bank[side] == view).nonzero().flatten()
            if len(rows):
                features, labels = sample_view(x, y, pair_bank["uv_"+side][rows])
                paired["x"+side][rows], paired["y"+side][rows] = features, labels
        del x, y
    if not all(torch.isfinite(value).all() for value in paired.values()):
        raise RuntimeError("Incomplete clean calibration endpoint assembly")
    common_x, common_y = torch.cat(common_x), torch.cat(common_y)
    base, _ = unpack(common_x, len(BASE))
    mu, sigma = base.mean(0), base.std(0).clamp_min(1e-6)
    y_mu, y_sigma = common_y.mean(), common_y.std().clamp_min(1e-6)
    return {"x": common_x, "y": common_y, **paired, "pose": pair_bank["pose"],
            "mu": mu, "sigma": sigma, "y_mu": y_mu, "y_sigma": y_sigma,
            "row_identity": row_identity}


def prepare_test_pair_features(files, bank, progress, cal):
    """Test feature inputs only. No test RGB/error labels are loaded here."""
    n = len(bank["a"])
    output = {"xa": torch.full((n, len(COLUMNS)), torch.nan, device="cuda"),
              "xb": torch.full((n, len(COLUMNS)), torch.nan, device="cuda"),
              "pose": bank["pose"]}
    for view in sorted(set(bank["a"].cpu().tolist() + bank["b"].cpu().tolist())):
        if view in cal:
            raise RuntimeError("Calibration/test pair split leakage")
        progress.beat(f"TEST PAIR feature-only input view {view}")
        with np.load(files[view], allow_pickle=False) as data:
            x = torch.stack([torch.as_tensor(data[name], device="cuda", dtype=torch.float32)
                             for name in COLUMNS], dim=-1)
        if tuple(x.shape[:2])!=select.SIZE or not torch.isfinite(x).all():
            raise RuntimeError("Invalid test pair feature")
        for side in ("a", "b"):
            rows = (bank[side] == view).nonzero().flatten()
            if len(rows):
                output["x"+side][rows] = sample_view(x, None, bank["uv_"+side][rows])[0]
        del x
    if not all(torch.isfinite(value).all() for value in output.values()):
        raise RuntimeError("Incomplete test endpoint assembly")
    return output


def validate_checkpoint(out,protocol,data,key,fit,model,predictor):
    path = out/(key+".pt")
    require(path.name==fit["checkpoint"] and file_digest(path)==fit["checkpoint_sha256"]
            and fit["steps"]==TRAINING["steps"] and fit["head_parameters"]+fit["predictor_parameters"]
            <=1_000_000,"checkpoint or model cap differs")
    state = torch.load(path,weights_only=True,map_location="cpu")
    # Only the checkpoint container stays on the v1 serializer. Its protocol
    # digest and exact row identities bind it to this v2 run.
    require(state["schema"]==core.SCHEMA and state["complete"] is True
            and state["mode"]==fit["mode"] and state["seed"]==fit["seed"]
            and state["next_step"]==TRAINING["steps"]
            and state["protocol_digest"]==canonical_digest(protocol)
            and state["row_identity"]==data["row_identity"],"snapshot protocol differs")
    for tag,net in (("model",model),("predictor",predictor)):
        expected = net.state_dict()
        require(set(expected)==set(state[tag]) and all(torch.equal(v,state[tag][k].cuda())
                and torch.isfinite(v).all() for k,v in expected.items()),"snapshot tensor differs")
    require(all(torch.equal(state["normalization"][k].cuda(),data[k])
                for k in ("mu","sigma","y_mu","y_sigma")),"snapshot normalizers differ")


def fit(args,progress):
    start = time.monotonic()
    out = args.output
    progress.beat("verify pre-photo geometry lock and cohort")
    lock = read_lock(args)
    cal,tests,rows = validate_graph(out,lock)
    cal_report,cal_bank = pair_bank(out,cal,rows,True)
    test_report,test_bank = pair_bank(out,tests,rows,False)
    verification = read(STAGE/"input_verification.json")
    require(verification["status"]=="NATIVE_ROOM_SOURCE_VERIFIED"
            and verification["dataset_file_map_sha256"]==DATA and verification["ply_sha256"]==core.PLY_SHA256
            and verification["scene_parameters"]==94_009_184
            and file_digest(select.WORK/"PRIMU/3dgs/PRIMU_create_feature_maps.py")==TILED,
            "Room input verification or SH4 patch differs")
    _,split,files = core.validate_room(args.model)
    require(split==lock["split"],"feature split differs from camera lock")
    protocol = dict(schema=SCHEMA,scope="Room development, geometry-selected calibration",
        split_lock_sha256=args.lock_sha256,selection_rule=select.RULE,
        calibration_indices=cal,test_indices=tests,calibration=lock["selection"]["calibration"],
        scored=lock["selection"]["scored"],thresholds=THRESHOLDS,training=TRAINING,
        modes=list(MODES),seeds=list(SEEDS),columns=COLUMNS,checkpoint_schema=core.SCHEMA,
        input_verification_sha256=file_digest(STAGE/"input_verification.json"),
        feature_split_sha256=file_digest(args.model/"PRIMU/feature_maps_kappa8.00_sh4/split_manifest.json"),
        source_sha256=os.environ["BOOKING_SOURCE_SHA256"],job=os.environ["PBS_JOBID"],
        driver_sha256=file_digest(__file__),objective_sha256=file_digest(v1.__file__),
        source="verified native SH3, SH4 plus ranked slots, fixed geometry thresholds",
        supervision="Bilinear clean target at each endpoint, matched common pixels for every fit",
        loss="R1 clean, endpoint, regularizer, auxiliary and slow losses unchanged")
    atomic_json(out/"protocol.json",protocol)
    progress.beat("verify unchanged R1 objective and gradients on CUDA")
    qualification = dict(lock["geometry_qualification"],loss_checks=v1.gpu_loss_checks(),
                         split_lock_sha256=args.lock_sha256,protocol_sha256=file_digest(out/"protocol.json"))
    atomic_json(out/"qualification.json",qualification)
    data = prepare_calibration(files,cal_bank,progress,cal)
    require([r["view"] for r in data["row_identity"]]==cal and len(data["x"])==160000,
            "calibration rows differ")
    atomic_json(out/"calibration_rows.json",dict(common_rows=len(data["x"]),per_view=data["row_identity"],
        ordered_pairs=len(data["xa"]),clean_endpoints=2*len(data["xa"]),
        calibration_pair_sha256=cal_report["pair_sha256"],
        features={split["held_out"][i]:file_digest(files[i]) for i in cal}))
    models,results,diagnostics,fits = {},{},{},{}
    for seed in SEEDS:
        for mode in MODES:
            # fit_mode uses only len(CAL)==4 for its balanced sampling. It has
            # no camera/file lookup. The inputs above use the locked v2 quartet.
            model,predictor,info = v1.fit_mode(mode,seed,data,out,protocol,progress)
            key = f"{mode}_{seed}"
            validate_checkpoint(out,protocol,data,key,info,model,predictor)
            models[key] = (model,predictor,mode)
            fits[key] = info
            progress.beat("CALIBRATION latent diagnostics "+key)
            diagnostics[key] = dict(calibration=v1.pair_diagnostics(model,predictor,mode,data,data))
            atomic_json(out/"fit_progress.json",fits)
    require(len(fits)==24 and sum(info["steps"] for info in fits.values())==6144
            and 94_009_184+sum(a["head_parameters"]+a["predictor_parameters"] for a in fits.values())<=200_000_000,
            "incomplete fit roster, wrong update count or parameter cap")
    fit_lock = dict(split_lock_sha256=args.lock_sha256,protocol_sha256=file_digest(out/"protocol.json"),
        calibration_sha256=file_digest(out/"calibration_rows.json"),
        snapshots={a["checkpoint"]:a["checkpoint_sha256"] for a in fits.values()})
    atomic_json(out/"fit_lock.json",fit_lock)
    model_pin = file_digest(out/"fit_lock.json")
    # No held-out score features or targets enter this driver before all 24 fits.
    test_pairs = prepare_test_pair_features(files,test_bank,progress,cal)
    for key,(model,predictor,mode) in models.items():
        progress.beat("TEST latent diagnostics "+key)
        diagnostics[key]["development_test"] = v1.pair_diagnostics(model,predictor,mode,test_pairs,data)
    results = {key:{} for key in models}
    score_pins = {}
    for view in tests:
        progress.beat(f"CLEAN SCORE all 24 arms view {view}")
        camera = split["held_out"][view]
        score_pins[camera] = file_digest(files[view])
        x,y = load_view(files[view])
        flattened,label = x.reshape(-1,len(COLUMNS)),y.flatten()
        require(tuple(y.shape)==select.SIZE,"score raster shape differs")
        with torch.no_grad():
            for key,(model,_,_) in models.items():
                pieces = []
                for lo in range(0,len(flattened),65536):
                    prediction,_ = forward_head(model,flattened[lo:lo+65536],data)
                    pieces.append(prediction*data["y_sigma"]+data["y_mu"])
                prediction = torch.cat(pieces)
                values = score(label,prediction)
                values.update(
                    absolute_error_prediction_mae=float((prediction-label).abs().mean()),
                    absolute_error_prediction_rmse=float((prediction-label).square().mean().sqrt()),
                    negative_prediction_fraction=float((prediction<0).float().mean()),
                    geometry_pair_covered=view in test_report["covered_cameras"])
                results[key][camera] = values
        del x,y,flattened,label,prediction,pieces
        atomic_json(out/"rolling_results.json",dict(schema=SCHEMA,status="scoring",per_camera=results,
            fit_lock_sha256=model_pin,split_lock_sha256=args.lock_sha256))
    require(len(results)==24 and all(list(v)==protocol["scored"] and len(v)==35 for v in results.values()),
            "missing score rows")
    require(read_lock(args)==lock and file_digest(out/"fit_lock.json")==model_pin
            and all(file_digest(out/p)==value for p,value in fit_lock["snapshots"].items()),
            "split or fitted models changed")
    means = {k:sum(r["ause_common_mask"] for r in v.values())/35 for k,v in results.items()}
    final = dict(schema=SCHEMA,status="completed",protocol=protocol,qualification=qualification,
        means=means,per_camera=results,diagnostics=diagnostics,fits=fits,feature_sha256=score_pins,
        fit_lock_sha256=model_pin,split_lock_sha256=args.lock_sha256,
        scope="Static multiview error-head development, compare only matched v2 panels",
        runtime=dict(device=torch.cuda.get_device_name(),peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved(),elapsed_seconds=time.monotonic()-start))
    atomic_json(out/"results.json",final)
    progress.beat("verify final v2 inventory")
    artifacts = {p.name:file_digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    required = set(select.LOCK_FILES)|set(fit_lock["snapshots"])|{
        "split_lock.json","protocol.json","qualification.json","calibration_rows.json","fit_progress.json",
        "fit_lock.json","rolling_results.json","results.json"}
    require(set(artifacts)==required,"final result inventory differs")
    require(sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file())<248*1024**2,
            "durable output exceeds study budget")
    atomic_json(out/"artifacts.json",artifacts)
    progress.beat("all 840 geometry scores complete")
    (out/"COMPLETE").write_text("complete\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--lock-sha256",required=True)
    args = parser.parse_args()
    select.binding(args.model,args.output)
    require(args.output.is_dir() and {p.name for p in args.output.iterdir()}==
            set(select.LOCK_FILES)|{"split_lock.json"},"fresh qualified split required")
    progress = Progress(args.output)
    try:
        return fit(args,progress)
    except StopRequested:
        return 75
    except Exception as exc:
        atomic_json(args.output/"failure.json",dict(schema=SCHEMA,phase=progress.phase,error=str(exc)))
        raise


if __name__=="__main__":
    sys.exit(main())
