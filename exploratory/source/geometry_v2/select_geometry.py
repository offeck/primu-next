"""Room geometry v2. Select a connected four-camera calibration panel before any photos."""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/"geometry"
COURSE = HERE.parents[1]/"primu_course_20261213"
PINNED = {
    REFERENCE/"geometry_core.py": "53cd1d61b09016e8e23bb91e39f5dae70394a27507d373237954c52622a7a4b8",
    REFERENCE/"export_geometry.py": "b35ee42e4639d667c68b615c26a67e211f482972ff52257c1aec69082b322b72",
    REFERENCE/"run_geometry.py": "6ce792f89a4763380a9beb19dca77dc8601d184f97777fea58a5f0b970c1cb68",
    COURSE/"primu_room_eval.py": "d2b19bb9362a9c8583347297a70e4c21eff4788f8abc88107bfab91753565749",
    COURSE/"primu_paired_eval.py": "6977a68ed79e5c2d0beb94c5a88fb48f39176cd1da8ef417f7b6e8c957d4edd9",
}
for path, pin in PINNED.items():
    if hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=pin:
        raise RuntimeError("geometry reference changed: "+str(path))
sys.path.insert(0,str(REFERENCE))
import geometry_core as core
import export_geometry as export
from geometry_core import (THRESHOLDS, Progress, StopRequested, canonical_digest,
                           atomic_json, file_digest, match_direction, relative_pose)

SCHEMA = "primu_room_geometry_connected_v2"
METADATA = "22605072240d9cc761e7e04fb86db5e73b925f4aa04d521b2b1633091e5b0d9a"
ROSTER = "89c3ce72541b950054cb502e9da3c3a4b358bb3042a5e250195eff7a7f6ac000"
SIZE = (1038,1557)
STAGE = Path(os.environ["STAGE"]).resolve()
WORK = Path(os.environ["WORK"]).resolve()
RULE = "First lexicographic sorted index quartet with connected induced bidirectional graph"
ALL = tuple(range(39))


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def binding(model,out):
    require(out.resolve()==STAGE/"geometry_results" and model.resolve()==WORK/"model"
            and os.environ.get("PRIMU_HEARTBEAT") and os.environ.get("PBS_JOBID")
            and os.environ.get("BOOKING_SOURCE_SHA256")
            and (STAGE/"job.id").read_text().splitlines()[0]==os.environ["PBS_JOBID"]
            and file_digest(STAGE/"source.sha256")==os.environ["BOOKING_SOURCE_SHA256"],
            "scheduled job, owned paths and source required")
    core.require_cuda()
    abi = read(STAGE/"abi_recheck.json")
    require(torch.cuda.get_device_capability()==(7,0)
            and read(STAGE/"binding.json")["status"]=="COMPLETE_PHYSICAL_SET_VERIFIED"
            and all(abi[k] for k in ("ssim","knn","linear_pool_parity","raster","backproject")),
            "physical V100 binding and ABI smoke required")


def no_photos(model):
    require(not (WORK/"room").exists() and not (model/"PRIMU").exists()
            and not (STAGE/"input_verification.json").exists()
            and not (STAGE/"publisher_manifest.json").exists(),
            "selection must precede the photo/feature stages")


def camera_records(args):
    # Keep only camera identity, raster size and matrices. Prior split roles,
    # coverage summaries, medians, archived depth paths and scores are unused.
    require(file_digest(args.metadata)==METADATA,"verified 777264 metadata missing")
    old = read(args.metadata)
    require(old["schema"]==core.SCHEMA and old["status"]=="export_qualified"
            and old["ply_sha256"]==core.PLY_SHA256 and old["thresholds"]==THRESHOLDS,
            "camera receipt identity differs")
    checkpoint = read(args.model/"public_checkpoint.json")
    names = sorted(checkpoint["camera_names"])
    cfg = dict(eval=True,images="images_2",resolution=1,sh_degree=3,white_background=False)
    require(checkpoint["ply_sha256"]==core.PLY_SHA256 and checkpoint["training_config"]==cfg
            and canonical_digest(names)==ROSTER and len(set(names))==311
            and checkpoint["camera_names"][:39]==names[::8],"publisher identity differs")
    split = dict(held_out=names[::8],train=[v for i,v in enumerate(names) if i%8],
                 checkpoint_iteration=30000)
    fields = ("index","name","width","height","K","W2C")
    cameras = [{k:row[k] for k in fields} for row in old["cameras"]]
    require(len(cameras)==39 and all(row["index"]==i and row["name"]==split["held_out"][i]
            and (row["height"],row["width"])==SIZE for i,row in enumerate(cameras)),
            "matrix roster differs")
    return cameras,split


@torch.no_grad()
def render_geometry(args,progress):
    import gsplat
    from scene import gaussian_model
    cameras,split = camera_records(args)
    source = Path(gaussian_model.__file__).resolve().parents[2]
    export.verify_checkout(source,core.PRIMU_COMMIT)
    export.verify_checkout(args.gsplat_source,core.GSPLAT_COMMIT)
    installed = Path(gsplat.__file__).resolve().parent/"rendering.py"
    require(file_digest(installed)==file_digest(args.gsplat_source/"gsplat/rendering.py")
            == "6f598d98dc3b60208c52c5a2e7cb68f1eebc97d07e11c75dc12bf6829f87d214",
            "gsplat rendering source differs")
    progress.beat("qualify ED/alpha, projection, rejection and cycle")
    qualification = export.gpu_qualification()
    ply = args.model/"point_cloud/iteration_30000/point_cloud.ply"
    require(file_digest(ply)==core.PLY_SHA256,"native PLY changed")
    # Do not instantiate Scene or Camera. The upstream Scene loads RGB.
    gs = gaussian_model.GaussianModel(3)
    gs.load_ply(str(ply))
    require(gs.active_sh_degree==3 and len(gs.get_xyz)==1_593_376 and
            len(gs.get_xyz)*59+24*1_000_000<=200_000_000, "scene size changed")
    frames = []
    for row in cameras:
        progress.beat(f"render fresh ED/alpha from pose {row['index']+1}/39")
        k,w2c = [torch.tensor(row[key],dtype=torch.float32,device="cuda") for key in ("K","W2C")]
        require(k.shape==(3,3) and w2c.shape==(4,4) and torch.isfinite(k).all()
                and torch.isfinite(w2c).all(),"camera matrices malformed")
        depth,alpha,meta = export.render_ed(gs,k,w2c,row["width"],row["height"])
        row["projection_check"] = export.check_projected_means(gs,k,w2c,depth,alpha,meta)
        valid = (alpha>=THRESHOLDS["alpha_min_four_taps"]) & (depth>0) & torch.isfinite(depth)
        require(tuple(depth.shape)==SIZE and int(valid.sum())>=THRESHOLDS["minimum_pairs_each_direction"],
                "insufficient valid pixels for camera depth scale")
        row["median_valid_camera_z"] = float(depth[valid].median())
        row["valid_opaque_pixels"] = int(valid.sum())
        for key,plane in (("ed",depth),("alpha",alpha)):
            row[key+"_sha256"] = hashlib.sha256(plane.contiguous().cpu().numpy().tobytes()).hexdigest()
        frames.append((k,w2c,depth.contiguous(),alpha.contiguous()))
        del meta
    receipt = dict(schema=SCHEMA,split=split,cameras=cameras,metadata_sha256=METADATA,
        ply_sha256=core.PLY_SHA256,thresholds=THRESHOLDS,qualification=qualification,
        gsplat_sha256=file_digest(installed),primu_commit=core.PRIMU_COMMIT,
        gsplat_commit=core.GSPLAT_COMMIT,gsplat_version=getattr(gsplat,"__version__","unknown"),
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),geometry_bytes=39*8*SIZE[0]*SIZE[1],
        depth_semantics="Frozen gsplat unscaled expected camera-z, no RGB or labels")
    atomic_json(args.output/"geometry_manifest.json",receipt)
    return cameras,split,frames


@torch.no_grad()
def pose_graph(entries):
    # Same pose calculations as R1 choose_edges. The initial pool is all 39.
    nodes = ALL
    checked = {}
    for a, b in itertools.combinations(nodes, 2):
        ea, eb = entries[a], entries[b]
        wa = torch.tensor(ea["W2C"], device="cuda", dtype=torch.float64)
        wb = torch.tensor(eb["W2C"], device="cuda", dtype=torch.float64)
        ca, cb = torch.linalg.inv(wa)[:3, 3], torch.linalg.inv(wb)[:3, 3]
        scale = min(ea["median_valid_camera_z"], eb["median_valid_camera_z"])
        baseline = float((ca-cb).norm().item()) / scale
        aa = torch.nn.functional.normalize(wa[2, :3], dim=0)
        ab = torch.nn.functional.normalize(wb[2, :3], dim=0)
        axis_angle = math.degrees(math.acos(float((aa @ ab).clamp(-1, 1).item())))
        rot = wb[:3, :3] @ wa[:3, :3].T
        rot_angle = math.degrees(math.acos(float(((torch.trace(rot)-1)/2).clamp(-1, 1).item())))
        ok = (baseline <= THRESHOLDS["relative_baseline_max"]
              and axis_angle <= THRESHOLDS["optical_axis_degrees_max"]
              and (baseline >= THRESHOLDS["relative_baseline_min"]
                   or rot_angle >= THRESHOLDS["rotation_degrees_min"]))
        checked[(a, b)] = {"a": a, "b": b, "pose_eligible": ok,
                           "relative_baseline": baseline,
                           "axis_degrees": axis_angle, "rotation_degrees": rot_angle,
                           "depth_scale": scale}
    return checked


def test_candidates(poses,nodes):
    # Rank by pose within the frozen 35-view complement before dense filtering.
    checked = {edge:poses[edge] for edge in itertools.combinations(nodes,2)}
    chosen = set()
    for a in nodes:
        neighbors = []
        for (i, j), row in checked.items():
            if row["pose_eligible"] and a in (i, j):
                other = j if a == i else i
                neighbors.append((row["relative_baseline"], row["axis_degrees"], other, (i, j)))
        neighbors.sort()
        chosen.update(item[3] for item in neighbors[:THRESHOLDS["test_neighbors_each_camera"]])
    return sorted(chosen)


@torch.no_grad()
def all_matches(poses,frames,progress):
    kept = {}
    for j,(edge,row) in enumerate(poses.items()):
        if not row["pose_eligible"]:
            row.update(status="rejected_pose",directions=[])
            continue
        a,b = edge
        progress.beat(f"dense geometry gate {j+1}/741 pair {a},{b}")
        directions = (match_direction(frames[a],frames[b]),match_direction(frames[b],frames[a]))
        row["directions"] = [{k:v for k,v in d.items() if not isinstance(v,torch.Tensor)}
                             for d in directions]
        if min(d["counts"]["accepted"] for d in directions)<THRESHOLDS["minimum_pairs_each_direction"]:
            row["status"] = "rejected_pair_count"
        else:
            row["status"] = "accepted"
            kept[edge] = directions
    return kept


def first_connected(edges):
    # Test the induced graph only. No path through an outside camera is allowed.
    for index,candidate in enumerate(itertools.combinations(ALL,4),1):
        inside = [edge for edge in itertools.combinations(candidate,2) if edge in edges]
        if len(inside)>=3 and core.connected(candidate,inside):
            return list(candidate),index
    return [],math.comb(len(ALL),4)


def split_pairs(calibration,nodes,poses,kept,frames,out):
    label = "calibration" if calibration else "development_test"
    candidates = list(itertools.combinations(nodes,2)) if calibration else test_candidates(poses,nodes)
    chosen = [edge for edge in candidates if edge in kept]
    covered = sorted({i for edge in chosen for i in edge})
    qualified = core.connected(nodes,chosen) if calibration else len(covered)>=THRESHOLDS["minimum_test_cameras"]
    report = dict(split=label,requested_cameras=nodes,candidate_count=len(candidates),
        edges=[poses[p] for p in candidates],accepted_edges=chosen,covered_cameras=covered,
        qualified=qualified,retained_ordered_pairs=0)
    chunks = {key:[] for key in ("a","b","uv_a","uv_b","pose","edge")}
    for edge_index,edge in enumerate(candidates):
        if edge not in kept:
            continue
        a,b = edge
        for (src,tgt),match in zip(((a,b),(b,a)),kept[edge]):
            n = len(match["source_uv"])
            require(n==min(match["counts"]["accepted"],THRESHOLDS["retained_pairs_each_direction_max"])
                    and src in nodes and tgt in nodes,"edge retention mismatch")
            chunks["a"].append(torch.full((n,),src,device="cuda",dtype=torch.long))
            chunks["b"].append(torch.full((n,),tgt,device="cuda",dtype=torch.long))
            chunks["uv_a"].append(match["source_uv"])
            chunks["uv_b"].append(match["target_uv"])
            pose = relative_pose(frames[src][1],frames[tgt][1],poses[edge]["depth_scale"])
            chunks["pose"].append(pose[None].expand(n,-1))
            chunks["edge"].append(torch.full((n,),edge_index,device="cuda",dtype=torch.long))
    if chosen:
        data = {k:torch.cat(v) for k,v in chunks.items()}
        path = out/(label+"_pairs.npz")
        with path.open("xb") as f:
            np.savez(f,**{k:v.cpu().numpy() for k,v in data.items()})
        report.update(pair_file=path.name,pair_sha256=file_digest(path),retained_ordered_pairs=len(data["a"]))
    atomic_json(out/(label+"_geometry.json"),report)
    return report


def select(args,progress):
    start = time.monotonic()
    out = args.output
    progress.beat("geometry v2 metadata-only selection before photos")
    no_photos(args.model)
    rule = dict(schema=SCHEMA,rule=RULE,thresholds=THRESHOLDS,metadata_sha256=METADATA,
        minimum_test_cameras=THRESHOLDS["minimum_test_cameras"],allow_reselection=False,
        modes=core.MODES,seeds=core.SEEDS,training=core.TRAINING,driver_sha256=file_digest(__file__),
        source_sha256=os.environ["BOOKING_SOURCE_SHA256"],job=os.environ["PBS_JOBID"])
    atomic_json(out/"selection_rule.json",rule)
    cameras,split,frames = render_geometry(args,progress)
    rendered = time.monotonic()
    progress.beat("all 741 pose checks")
    poses = pose_graph(cameras)
    require(len(poses)==741,"pose roster incomplete")
    kept = all_matches(poses,frames,progress)
    progress.beat("lexicographic induced-connectivity check")
    atomic_json(out/"all_geometry_edges.json",list(poses.values()))
    cal,tried = first_connected(kept)
    tests = [i for i in ALL if i not in cal] if cal else []
    choice = dict(rule=RULE,calibration_indices=cal,test_indices=tests,quartets_checked=tried,
        calibration=[split["held_out"][i] for i in cal],scored=[split["held_out"][i] for i in tests],
        pose_pairs=len(poses),pose_eligible=sum(r["pose_eligible"] for r in poses.values()),
        accepted_edges=len(kept),photos_opened=0)
    atomic_json(out/"selected_quartet.json",choice)
    # Decide once before computing coverage on the complementary panel.
    choice_pin = file_digest(out/"selected_quartet.json")
    cal_report,test_report = {},{}
    if cal:
        progress.beat("build induced calibration and within-complement nearest-two graphs")
        cal_report = split_pairs(True,cal,poses,kept,frames,out)
        test_report = split_pairs(False,tests,poses,kept,frames,out)
        require(cal_report["qualified"],"induced graph differs from selection")
    require(file_digest(out/"selected_quartet.json")==choice_pin,"quartet changed")
    no_photos(args.model)
    qualified = bool(cal and test_report["qualified"])
    qualification = dict(schema=SCHEMA,qualified=qualified,calibration_connected=bool(cal),
        covered_test_cameras=test_report.get("covered_cameras",[]),minimum_test_cameras=THRESHOLDS["minimum_test_cameras"],
        quartet_sha256=choice_pin,render_seconds=rendered-start,graph_seconds=time.monotonic()-rendered,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    atomic_json(out/"geometry_qualification.json",qualification)
    if not qualified:
        atomic_json(out/"results.json",dict(schema=SCHEMA,status="unqualified_geometry",
            qualification=qualification,trained_arms=[],per_camera={},photos_opened=0))
        progress.beat("GEOMETRY V2 UNQUALIFIED before photos, zero fits")
        return 3
    artifacts = {p.name:file_digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    require(set(artifacts)==set(LOCK_FILES),"unexpected pre-lock artifacts")
    lock = dict(schema=SCHEMA,job=os.environ["PBS_JOBID"],source_sha256=os.environ["BOOKING_SOURCE_SHA256"],
        public_checkpoint_sha256=file_digest(args.model/"public_checkpoint.json"),
        selection=choice,geometry_qualification=qualification,metadata_sha256=METADATA,split=split,
        artifacts=artifacts,thresholds=THRESHOLDS,reference_lf_sha256={p.name:v for p,v in PINNED.items()})
    atomic_json(out/"split_lock.json",lock)
    progress.beat("split locked before photos "+file_digest(out/"split_lock.json"))
    return 0


LOCK_FILES = ("selection_rule.json","geometry_manifest.json","all_geometry_edges.json",
              "selected_quartet.json","calibration_geometry.json","development_test_geometry.json",
              "calibration_pairs.npz","development_test_pairs.npz","geometry_qualification.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--gsplat-source",required=True,type=Path)
    parser.add_argument("--metadata",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    binding(args.model,args.output)
    args.output.mkdir(exist_ok=False)
    progress = Progress(args.output)
    try:
        return select(args,progress)
    except StopRequested:
        return 75
    except Exception as exc:
        atomic_json(args.output/"failure.json",dict(schema=SCHEMA,phase=progress.phase,error=str(exc)))
        raise


if __name__=="__main__":
    sys.exit(main())
