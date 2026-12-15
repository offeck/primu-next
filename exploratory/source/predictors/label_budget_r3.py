"""Fixed-camera Room label-count controls. Requires the FP64 R3 worker."""
import argparse
import hashlib
import json
import os
import pickle
import resource
import signal
import time
from pathlib import Path

import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

import suite_r3 as r3

BUDGETS = (40_000, 160_000, 640_000)
SHORT, LONG = 4096, 16384
CAL = (0, 2, 4, 6)
SCORE = tuple(i for i in range(39) if i not in r3.CAL16)
CHANNELS = list(range(13))
RADIUS = 4  # Four 3x3 valid convolutions. No 5x5 arm.
GIB = 1024**3
SUITE = "51a66ff9f1c574eacdd90554fb61802187e86dae287c3bfcf3afbc3dda013db6"
DTYPES = dict(storage="float32", normalization_statistics="float32",
              neural_input="float64", neural_target="float64", neural_parameters="float64",
              adamw_moments="float64", neural_prediction="float64")
PLY = "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201"
DATA = "7c83987829328c7a13b2e984849eed58fce711cb25d0d5fae38d3d39fdeb265e"
ROSTER = "89c3ce72541b950054cb502e9da3c3a4b358bb3042a5e250195eff7a7f6ac000"
SIZE = (1038, 1557)
SCENE_PARAMS = 94_009_184
METRICS = ("ause_common_mask", "pearson", "mae", "rmse", "negative_prediction_fraction")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def memory(extra=0):
    r3.check_stop()
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_reserved()
    require(free >= extra + 4*GIB, "less than 4 GiB device headroom for next allocation")
    require(peak <= 24*GIB and total >= 30*GIB, "unexpected device or CUDA reservation")
    return dict(free_bytes=free, total_bytes=total, peak_cuda_reserved=peak,
                peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def qualification(path):
    report = read(path)
    require(report.get("complete") is True and "failure" not in report and
            report["source_sha256"] == SUITE, "R3 checker failed or source changed")
    require(report["precision_revision"] == "r3" and report["neural_dtype"] == "float64"
            and report["storage_normalization_dtype"] == "float32"
            and (report["original_fp32_atol"], report["original_fp32_rtol"],
                 report["candidate_atol"], report["candidate_rtol"]) == (2e-6, 2e-5, 1e-10, 1e-9),
            "qualification precision or tolerances changed")
    require(report["candidate_backend"] == dict(deterministic=True, benchmark=False,
            cudnn_tf32=False, matmul_tf32=False), "qualification backend changed")
    require((report["gpu"], report["torch"], report["cuda"], report["cudnn"]) ==
            (torch.cuda.get_device_name(), str(torch.__version__), torch.version.cuda,
             torch.backends.cudnn.version()), "R3 runtime changed")
    cases = report["cases"]
    expected = set()
    for height in (35, 101):
        probes = [(0,0), (0,36), (height-1,0), (height-1,36), (height//2,19)]
        if height == 101:
            probes.extend([(95,19), (96,19)])
        expected.update((height,37,c,k,y,x) for c in (3,13,45) for k in (1,3,5) for y,x in probes)
    fields = ("height","width","channels","kernel","y","x")
    checks = {"patch_full","batch_patch","patch_reference","full_reference","strip_full"}
    require(len(cases) == report["expected_cases"] == 108
            and {tuple(row[k] for k in fields) for row in cases} == expected
            and all(row["candidate_pass"] is True and set(row["checks"]) == checks
                    and all(v is True for v in row["checks"].values()) for row in cases),
            "R3 case roster or FP64 parity failed")
    optim = report["optimizer_checks"]
    tests = ("gradient_parity","finite_after_step","parameters_changed","moments_float64",
             "checkpoint_parameters_exact","checkpoint_optimizer_exact","checkpoint_output_exact")
    require(len(optim) == 3 and {row["kernel"] for row in optim} == {1,3,5}
            and all(row[k] is True for row in optim for k in tests)
            and report["metric_checks_pass"] is True, "R3 optimizer, checkpoint or metric gate failed")
    return r3.sha(path)


def admit(model, dest):
    stage = Path(os.environ["STAGE"]).resolve()
    work = Path(os.environ["WORK"]).resolve()
    require(os.environ.get("PBS_JOBID") and os.environ.get("BOOKING_SOURCE_SHA256")
            and os.environ.get("PRIMU_HEARTBEAT") and dest.resolve() == stage/"label_budget_results"
            and model.resolve() == work/"model", "job-owned stage and input paths required")
    require(r3.sha(stage/"source.sha256") == os.environ["BOOKING_SOURCE_SHA256"] and
            (stage/"job.id").read_text().splitlines()[0] == os.environ["PBS_JOBID"] and
            r3.sha(r3.__file__) == SUITE, "job or suite source differs")
    inputs = read(stage/"input_verification.json")
    require(inputs["status"] == "NATIVE_ROOM_SOURCE_VERIFIED" and inputs["ply_sha256"] == PLY
            and inputs["dataset_file_map_sha256"] == DATA
            and inputs["scene_parameters"] == SCENE_PARAMS, "wrong Room input")
    require(read(stage/"binding.json")["status"] == "COMPLETE_PHYSICAL_SET_VERIFIED"
            and torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (7,0),
            "one bound V100 required")
    abi = read(stage/"abi_recheck.json")
    require(all(abi[k] for k in ("ssim","raster","backproject","knn","linear_pool_parity")),
            "native runtime unqualified")
    require(tuple(range(0,32,2)) == r3.CAL16 and tuple(r3.CAL16[:4]) == CAL and
            len(SCORE) == 23 and len(r3.BASE) == 13 and tuple(r3.SEEDS) == (42,43,44)
            and (r3.BATCH, r3.STEPS) == (256, SHORT), "study contract altered")
    q = stage/"predictor_gpu_qualification.json"
    initial = qualification(q)  # R3 --check-only must run before downloading Room.
    dest.mkdir(exist_ok=False)
    (dest/"preflight.json").write_bytes(q.read_bytes())
    require(r3.sha(dest/"preflight.json") == initial, "preflight receipt changed")
    torch.cuda.set_per_process_memory_fraction(24*GIB/torch.cuda.mem_get_info()[1])
    r3.beat("qualify the in-process R3 numerical path")
    r3.structural_gpu_checks()
    current = qualification(q)
    m, files = r3.manifest(model)
    keys = sorted(m["train"] + m["held_out"])
    roster_sha = hashlib.sha256(json.dumps(keys,separators=(",",":")).encode()).hexdigest()
    require(len(files) == 39 and len(keys) == len(set(keys)) == 311 and roster_sha == ROSTER
            and m["checkpoint_iteration"] == 30000 and m["held_out"] == keys[::8]
            and m["train"] == [v for i,v in enumerate(keys) if i%8], "Room roster differs")
    return m, files, dict(preflight=initial, in_process=current,
        input_verification=r3.sha(stage/"input_verification.json"),
        binding=r3.sha(stage/"binding.json"), abi=r3.sha(stage/"abi_recheck.json"))


def roster():
    for n in BUDGETS:
        for kind in ("linear", "hgbr"):
            yield f"n{n}_{kind}", dict(budget=n, kind=kind)
        for steps in ((SHORT,LONG) if n==BUDGETS[-1] else (SHORT,)):
            for kernel in (1,3):
                for seed in r3.SEEDS:
                    yield f"n{n}_conv{kernel}_s{seed}_u{steps}", dict(
                        budget=n, kind="neural", kernel=kernel, seed=seed, steps=steps)


def center_prefixes(dest):
    # Reconstruct the frozen suite's label-independent permutations. Check each
    # actual build_bank receipt against those same per-camera prefixes.
    indices = {}
    prefixes = {}
    for i in CAL:
        key = f"primu-campaign-centers-v1/room/{i}".encode()
        seed = int(hashlib.sha256(key).hexdigest()[:15], 16)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        ix = torch.randperm(SIZE[0]*SIZE[1], generator=gen, device="cuda")[:BUDGETS[-1]//4]
        require(ix.unique().numel() == len(ix), "duplicate center")
        indices[i] = ix.cpu()
        prefixes[i] = {n:tensor_hash(ix[:n//4]) for n in BUDGETS}
    torch.save(indices, dest/"camera_indices.pt")
    return prefixes


@torch.no_grad()
def presentation_counts(n, seed):
    # Reproduce the exact, with-replacement index generator once per (n,seed).
    gen = torch.Generator(device="cuda").manual_seed(seed+1000)
    steps = LONG if n == BUDGETS[-1] else SHORT
    rows = torch.empty((steps, r3.BATCH), dtype=torch.long, device="cuda")
    counts = {}
    for i in range(steps):
        if i%512 == 0:
            r3.check_stop()
        rows[i] = torch.randint(n,(r3.BATCH,), device="cuda", generator=gen)
        if i+1 in (SHORT,LONG):
            freq = torch.bincount(rows[:i+1].flatten(), minlength=n)
            used = (freq>0).view(4,n//4).sum(1)
            require(freq.sum().item() == r3.BATCH*(i+1), "wrong number of draws")
            counts[i+1] = dict(presentations=r3.BATCH*(i+1),
                presentations_per_available_center=r3.BATCH*(i+1)/n,
                used_unique_centers=int(used.sum()), by_calibration_camera=used.tolist(),
                generator_sha256=tensor_hash(gen.get_state()))
    return counts


def verify_neural(path, net, tag, spec, scaling, exposure):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    info = saved["info"]
    require(saved["complete"] is True and info["tag"] == tag
            and info["kernel"] == spec["kernel"] and info["seed"] == spec["seed"]
            and info["channels"] == CHANNELS and info["batch"] == r3.BATCH
            and info["precision_revision"] == "r3" and info["neural_dtype"] == "float64"
            and info["stored_features_and_normalization_dtype"] == "float32"
            and info["steps_completed"] == info["steps_planned"] == spec["steps"]
            and tensor_hash(info["index_generator_state"]) == exposure["generator_sha256"],
            "neural checkpoint or index stream mismatch")
    for key, value in zip(("mu", "sd", "label_mean", "label_std"), scaling):
        require(info[key].dtype == value.dtype == torch.float32 and torch.equal(info[key],value.cpu()),
                "normalizer changed")
    state = saved["model"]
    actual = net.state_dict()
    require(set(state) == set(actual) and all(state[k].dtype == v.dtype == torch.float64 and v.is_cuda
            and torch.equal(state[k].cuda(),v) and torch.isfinite(v).all() for k,v in actual.items()),
            "saved network differs or is not FP64")
    slots = saved["optimizer"]["state"]
    require(len(slots) == len(list(net.parameters())) and
            all(p["step"].item() == spec["steps"] and
                p["exp_avg"].dtype == p["exp_avg_sq"].dtype == torch.float64 and
                torch.isfinite(p["exp_avg"].cuda()).all() and torch.isfinite(p["exp_avg_sq"].cuda()).all()
                for p in slots.values()),
            "incomplete optimizer state")


def fit_budget(n, files, dest, results, prefixes, models, scalers):
    torch.cuda.empty_cache()
    bank_bytes = n*13*(2*RADIUS+1)**2*4
    before = memory(bank_bytes)
    tick = sync()
    items = [("room", i, files[i]) for i in CAL]
    bank,y,mu,sd,ym,ys,indices = r3.build_bank(items,n,r3.BASE,radius=RADIUS)
    require(bank.shape == (n,13,9,9) and bank.dtype == torch.float32 and bank.is_cuda
            and bank.numel()*bank.element_size() == bank_bytes and y.shape == (n,)
            and all(a.dtype == torch.float32 and a.is_cuda for a in (y,mu,sd,ym,ys))
            and torch.isfinite(y).all() and (y>=0).all() and ym > 0 and ys > 0
            and torch.isfinite(torch.cat((mu,sd,ym[None],ys[None]))).all()
            and (sd>0).all(), "invalid samples or feature normalization")
    require(len(indices)==4, "missing calibration indices")
    for i,rec in zip(CAL, indices):
        require(rec["camera"] == i and rec["scene"] == "room" and rec["samples"] == n//4
                and rec["shape"] == list(SIZE) and rec["index_sha256"] == prefixes[i][n],
                "fit centers are not the exact nested prefix")
        if n != BUDGETS[0]:
            old = results["banks"][str(BUDGETS[0])]["indices"][CAL.index(i)]
            require(rec["map_sha256"] == old["map_sha256"], "calibration map changed")
    scalers[n] = (mu,sd,ym,ys)
    center = bank[:,:,RADIUS,RADIUS]
    x_cpu = ((center - mu)/sd).clamp(-12,12).contiguous().cpu().numpy()
    y_cpu = y.cpu().numpy()  # The R3 CPU reference estimators use raw RGB error.
    results["banks"][str(n)] = dict(indices=indices, bank_bytes=bank_bytes, before=before,
        mu=mu.tolist(), sd=sd.tolist(), label_mean=ym.item(), label_std=ys.item(),
        feature_centers_sha256=tensor_hash(center), labels_sha256=tensor_hash(y),
        bank_seconds=sync()-tick, after=memory())
    tick = sync()
    exposures = {s:presentation_counts(n,s) for s in r3.SEEDS}
    results["banks"][str(n)]["index_replay_seconds"] = sync()-tick
    for tag,spec in results["roster"].items():
        if spec["budget"] != n:
            continue
        r3.beat("FIT "+tag)
        tick = sync()
        kind = spec["kind"]
        if kind == "neural":
            kernel, seed, steps = spec["kernel"], spec["seed"], spec["steps"]
            network, cost = r3.fit_neural(bank,y,mu,sd,ym,ys,CHANNELS,kernel,seed,dest,tag,steps)
            require(cost["precision_revision"] == "r3" and cost["neural_dtype"] == "float64",
                    "unexpected neural fit precision")
            path = dest/(tag+".pt")
            exposure = exposures[seed][steps]
            verify_neural(path, network, tag, spec, scalers[n], exposure)
            models[tag] = network
        else:
            reg = LinearRegression() if kind=="linear" else HistGradientBoostingRegressor(
                max_iter=150, learning_rate=.3, early_stopping=False, random_state=42,
                categorical_features=None)
            reg.fit(x_cpu[:,CHANNELS],y_cpu)
            cost = dict(fit_seconds=sync()-tick, features=int(reg.n_features_in_))
            require(reg.n_features_in_ == len(CHANNELS), "wrong input width")
            if kind=="hgbr":
                require(reg.n_iter_==150 and all(len(t)==1 and len(t[0].nodes)<=61
                        for t in reg._predictors), "HGB treatment changed")
                cost["iterations"] = int(reg.n_iter_)
                cost["nodes"] = sum(len(t[0].nodes) for t in reg._predictors)
            path = dest/(tag+".pkl")
            tmp = path.with_suffix(".pkl.tmp")
            with tmp.open("xb") as f:
                pickle.dump(dict(model=reg,mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),
                            channels=CHANNELS,columns=r3.BASE,raw_target=True,
                            feature_dtype=str(x_cpu.dtype),target_dtype=str(y_cpu.dtype)),f)
            tmp.replace(path)
            models[tag] = reg
            exposure = dict(used_unique_centers=n, by_calibration_camera=[n//4]*4)
        results["arms"][tag] = dict(file=path.name,sha256=r3.sha(path),bytes=path.stat().st_size,
            dtypes=DTYPES if kind == "neural" else dict(features=str(x_cpu.dtype), target=str(y_cpu.dtype)),
            cost=cost, exposure=exposure, fit_and_verification_seconds=sync()-tick,
            score_seconds=0., per_camera={})
        memory()
        r3.atomic_json(dest/"fit_progress.json",results)
    # No held-out score image is opened in this loop. Each bank goes out of scope
    # here, leaving only fitted estimators and tiny scale vectors for evaluation.


def seal(dest, results):
    require(set(results["arms"]) == set(results["roster"]) and len(results["arms"])==30,
            "incomplete arm set")
    files = {a["file"]:a["sha256"] for a in results["arms"].values()}
    require(len(files) == 30 and sum(a["cost"].get("steps",0) for a in results["arms"].values())
            == 172032, "wrong labels experiment update count")
    for name in ("camera_indices.pt","preflight.json","fit_progress.json","plan.json"):
        files[name] = r3.sha(dest/name)
    lock = dict(artifacts=files, score_inputs_consumed_by_fit=0, source=results["source"])
    path = dest/"fit_lock.json"
    r3.atomic_json(path, lock)
    return r3.sha(path)


def verify_lock(dest, pin):
    path = dest/"fit_lock.json"
    require(r3.sha(path) == pin, "fit lock changed")
    for name,expected in read(path)["artifacts"].items():
        require(r3.sha(dest/name) == expected, "model or fitting receipt changed")


@torch.no_grad()
def score_all(files, dest, results, models, scalers):
    for i in SCORE:
        camera = results["manifest"]["held_out"][i]
        r3.beat("SCORE all locked fits camera "+camera)
        tick = sync()
        x,y = r3.load_map(files[i],r3.BASE)
        require(tuple(y.shape)==SIZE and x.shape==(13,*SIZE), "wrong score image shape")
        results["score_maps"][camera] = dict(index=i,sha256=r3.sha(files[i]),load_seconds=sync()-tick)
        prep = {}
        rows = {}
        for tag,spec in results["roster"].items():
            r3.check_stop()
            n = spec["budget"]
            mu,sd,ym,ys = scalers[n]
            est = models[tag]
            if spec["kind"] != "neural" and n not in prep:
                start = sync()
                centers = x.permute(1,2,0).reshape(-1,len(CHANNELS))
                cpu = ((centers-mu)/sd).clamp(-12,12).contiguous().cpu().numpy()
                prep[n] = cpu
                results["score_maps"][camera][f"shared_cpu_preparation_seconds_n{n}"] = sync()-start
            start = sync()
            if spec["kind"] == "neural":
                pred = r3.infer_net(est,x,CHANNELS,mu,sd,ym,ys)
                require(pred.dtype == torch.float64 and pred.is_cuda and tuple(pred.shape) == SIZE,
                        "R3 prediction lost FP64 precision or changed shape")
            else:
                pred = est.predict(prep[n])
            end = sync()
            row = r3.metrics(y,pred)
            require(row["pixels"]==SIZE[0]*SIZE[1] and len(row["predicted_curve"]) ==
                    len(row["oracle_curve"]) == len(row["removed_fraction"]) == 99,
                    "incomplete scoring curve")
            row.update(predict_seconds=end-start, metric_seconds=sync()-end)
            results["arms"][tag]["score_seconds"] += row["predict_seconds"]
            results["arms"][tag]["per_camera"][camera] = row
            rows[tag] = row
            del pred
        results["score_maps"][camera]["total_seconds"] = sync()-tick
        require(len(rows) == 30 and len({row["mean_rgb_abs_error"] for row in rows.values()})==1,
                "same-camera labels differ")
        r3.atomic_json(dest/f"score_{i:02d}.json",dict(camera=camera,per_arm=rows))
        memory()
        del x,y,rows,prep,centers,cpu


def summarize(results):
    cameras = results["score_cameras"]
    groups = {}
    for tag,a in results["arms"].items():
        require(list(a["per_camera"]) == cameras and len(cameras)==23, "unequal score roster")
        a["metric_means"] = {}
        for metric in METRICS:
            vals = [row[metric] for row in a["per_camera"].values()]
            a["metric_means"][metric] = None if None in vals else sum(vals)/len(vals)
        spec = results["roster"][tag]
        method = "conv"+str(spec["kernel"]) if spec["kind"]=="neural" else spec["kind"]
        group = (method,spec["budget"],spec.get("steps",0))
        groups.setdefault(group,[]).append(a)
    require(len(groups)==14, "missing method or dose")
    def paired(left,right):
        # Average scores over matched seeds within each camera. Never treat the
        # seeds as extra views or the views as independent scenes.
        require(len(groups[left]) == len(groups[right]) ==
                (3 if left[0].startswith("conv") else 1), "missing seed")
        def value(key,c):
            return sum(a["per_camera"][c]["ause_common_mask"] for a in groups[key])/len(groups[key])
        delta = {c:value(left,c)-value(right,c) for c in cameras}
        return dict(candidate=left, reference=right, per_camera_ause_delta=delta,
                    mean_ause_delta=sum(delta.values())/len(delta),
                    better_cameras=sum(d<0 for d in delta.values()))
    contrasts = []
    for method in ("linear","hgbr","conv1","conv3"):
        nominal = SHORT if method.startswith("conv") else 0
        for hi,lo in ((160000,40000),(640000,160000),(640000,40000)):
            contrasts.append(paired((method,hi,nominal),(method,lo,nominal)))
        if nominal:
            for n in (160000,640000):
                contrasts.append(paired((method,640000,LONG),(method,n,SHORT)))
    results["paired_budget_contrasts"] = contrasts
    results["camera_records"] = sum(len(a["per_camera"]) for a in results["arms"].values())
    require(len(contrasts)==16 and results["camera_records"]==690, "incomplete budget readout")


def main(model,dest):
    start = time.monotonic()
    signal.signal(signal.SIGTERM,r3.request_stop)
    signal.signal(signal.SIGINT,r3.request_stop)
    r3.check_stop()
    m, files, receipts = admit(model,dest)
    roster_map = dict(roster())
    upper = SCENE_PARAMS+len(roster_map)*1_000_000
    require(upper<=200_000_000 and len(roster_map)==30, "parameter or roster cap")
    result = dict(protocol="room-fixed-camera-label-budget-r3", scope="Room development", dtypes=DTYPES,
        job=os.environ["PBS_JOBID"],source=os.environ["BOOKING_SOURCE_SHA256"],
        driver_sha256=r3.sha(__file__),suite_sha256=SUITE, qualifications=receipts,
        torch=str(torch.__version__),cuda=torch.version.cuda,sklearn=sklearn.__version__,
        manifest=m, reserve_calibration=[m["held_out"][i] for i in r3.CAL16],
        calibration=[m["held_out"][i] for i in CAL],score_cameras=[m["held_out"][i] for i in SCORE],
        label_counts=BUDGETS, per_camera_counts=[n//4 for n in BUDGETS], radius=RADIUS,
        columns=r3.BASE, roster=roster_map, parameter_upper_bound=upper, initial_memory=memory(),
        arms={}, banks={}, score_maps={})
    r3.atomic_json(dest/"plan.json",result)
    models, scalers = {}, {}
    prefixes = center_prefixes(dest)
    for n in BUDGETS:
        fit_budget(n, files, dest, result, prefixes, models, scalers)
    torch.cuda.empty_cache()
    pin = seal(dest,result)
    verify_lock(dest,pin)
    result["fit_lock_sha256"] = pin
    tick = sync()
    result["setup_and_fit_seconds"] = tick-start
    score_all(files,dest,result,models,scalers)
    result["score_seconds"] = sync()-tick
    verify_lock(dest,pin)
    summarize(result)
    result["final_memory"] = memory()
    result["driver_seconds_before_serialization"] = sync()-start
    # Leave space for the receipt and scheduler output inside the stage allowance.
    proposed = sum(p.stat().st_size for p in dest.parent.rglob("*") if p.is_file())
    proposed += len(json.dumps(result, indent=2, allow_nan=False).encode())
    require(proposed < 248*1024**2, "durable output could exceed 256 MiB stage budget")
    r3.finalize(dest,result)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    main(args.model,args.output)
