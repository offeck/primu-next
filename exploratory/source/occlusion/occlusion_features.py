"""Room frozen-feature extraction with exact full-footprint exposure."""
from pathlib import Path
import json
import os
import shutil
import signal
import time
import numpy as np
import torch
import PRIMU_create_feature_maps as base
from primu_room_features import cache, query, EXTRA
from footprint_backend import build_backend, camera_args, extract, beat, save_json

ROOM_PLY = "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201"
NATIVE_KEYS = [f"{family}_{j}" for family in ("valid", "angle", "visibility") for j in range(1, 9)] + ["pool_8"]
NEW_KEYS = ["occlusion_log_d", "occlusion_log_n", "occlusion_exposure"]
GIB = 1024**3
_STOP = False

def stop_request(signum, frame):
    global _STOP
    _STOP = True

def progress(value):
    save_json(Path(os.environ["STAGE"]) / "occlusion_extraction_progress.json", value)
    if _STOP or (Path(os.environ["STAGE"]) / "STOP").exists():
        raise SystemExit("Stopped at a completed extraction boundary")

def validate_room(scene, gs, model_path):
    train, test = scene.getTrainCameras(), scene.getTestCameras()
    a, b = [v.image_name for v in train], [v.image_name for v in test]
    public = json.loads((model_path / "public_checkpoint.json").read_text())
    if (len(a), len(b), len(set(a) | set(b))) != (272, 39, 311) or set(a) & set(b):
        raise RuntimeError("Room camera split differs")
    if len(set(a)) != 272 or len(set(b)) != 39:
        raise RuntimeError("Room camera identities are duplicated")
    if public["ply_sha256"] != ROOM_PLY:
        raise RuntimeError("Room checkpoint identity differs")
    expected = {"eval": True, "images": "images_2", "resolution": 1,
                "sh_degree": 3, "white_background": False}
    if public["training_config"] != expected:
        raise RuntimeError("Room publisher training configuration differs")
    if public["camera_names"][:39] != b or set(public["camera_names"][39:]) != set(a) or len(public["camera_names"]) != 311:
        raise RuntimeError("Publisher and local camera membership differs")
    params = sum(getattr(gs, n).numel() for n in (
        "_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"
    ))
    if params > 200_000_000:
        raise RuntimeError("Active parameter cap exceeded")
    if any(v.depth is not None for v in test):
        raise RuntimeError("This RGB-only Room revision expected no depth labels")
    if not torch.isfinite(gs.get_xyz).all():
        raise RuntimeError("Nonfinite Gaussian coordinates")
    return train, test, params

@torch.no_grad()
def footprint_cache(mod, gs, cams, destination):
    P, V = len(gs.get_xyz), len(cams)
    nbytes = 8 * P * V
    if nbytes > 8 * GIB:
        raise RuntimeError("Footprint summary memory-map cap exceeded")
    disk = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32,
                                    shape=(P, V, 2))
    color = torch.zeros_like(gs.get_xyz)
    started = time.monotonic()
    times, counts = [], []
    for i, cam in enumerate(cams):
        progress({"phase": "full_footprint_cache", "completed_source_views": i,
                  "planned_source_views": V})
        if time.monotonic() - started > 7200:
            raise RuntimeError("Two-hour footprint extraction cap exceeded")
        if torch.cuda.mem_get_info()[0] < 4 * GIB:
            raise RuntimeError("Less than 4 GiB device headroom before footprint view")
        beat(f"FULL_FOOTPRINT_SOURCE {i+1}/{V}")
        torch.cuda.synchronize()
        tick = time.monotonic()
        value = extract(mod, camera_args(cam, gs, color))
        potential_count = int((value[:, 0] > 0).sum().item())
        hidden_count = int(((value[:, 0] > 0) & (value[:, 1] == 0)).sum().item())
        data = value.cpu().numpy()
        disk[:, i, :] = data
        torch.cuda.synchronize()
        elapsed = time.monotonic() - tick
        times.append(elapsed)
        counts.append({"view": cam.image_name,
                       "potential_footprints": potential_count,
                       "zero_actual_mass_with_footprint": hidden_count})
        del value, data
        if elapsed > 45:
            raise RuntimeError("One-camera full-footprint runtime cap exceeded")
        if i == 2 and max(times) * V > 7200:
            raise RuntimeError("Three-camera upper throughput estimate exceeds two hours")
        if torch.cuda.max_memory_reserved() > 27 * GIB:
            raise RuntimeError("27 GiB CUDA reserved-memory cap exceeded")
        if i % 8 == 0:
            disk.flush()
    disk.flush()
    if time.monotonic() - started > 7200:
        raise RuntimeError("Two-hour footprint extraction cap exceeded after final flush")
    receipt = {
        "source_views": V, "gaussians": P, "summary_bytes": nbytes,
        "seconds": time.monotonic() - started, "per_view_seconds": times,
        "footprint_counts": counts, "exact_no_transmittance_early_exit": True,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    save_json(Path(os.environ["STAGE"]) / "occlusion_extraction_receipt.json", receipt)
    return disk, receipt

@torch.no_grad()
def directional_features(gs, cam, centers, history, kappa=8., batch=4096):
    """Same native D/N history, pooled over all source views by viewing direction."""
    result = torch.empty((len(gs.get_xyz), 3), device="cuda", dtype=torch.float32)
    for lo in range(0, len(gs.get_xyz), batch):
        hi = min(lo + batch, len(gs.get_xyz))
        xyz = gs.get_xyz[lo:hi]
        dirs = torch.nn.functional.normalize(xyz[:, None] - centers[None], dim=-1)
        target = torch.nn.functional.normalize(xyz - cam.camera_center, dim=-1)
        cosine = (dirs * target[:, None]).sum(-1).clamp(-1, 1)
        values = torch.from_numpy(np.array(history[lo:hi], copy=True)).to(device="cuda")
        potential, actual = values[:, :, 0], values[:, :, 1]
        weights = torch.exp(kappa * (cosine - 1)) * (potential > 0)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-20)
        mean_d = (weights * potential).sum(1)
        mean_n = (weights * actual).sum(1)
        exposed = torch.where(mean_d > 0, mean_n / mean_d.clamp_min(1e-20), 0)
        if bool(((exposed < 0) | (exposed > 1 + 1e-4)).any()):
            raise RuntimeError("Direction-weighted exposure outside tolerance")
        result[lo:hi] = torch.stack((torch.log1p(mean_d), torch.log1p(mean_n),
                                    exposed.clamp(0, 1)), 1)
    if not torch.isfinite(result).all():
        raise RuntimeError("Nonfinite direction-weighted footprint feature")
    return result

@torch.no_grad()
def export(dataset, pipe, model_path):
    signal.signal(signal.SIGTERM, stop_request)
    model_path = Path(model_path)
    stage = Path(os.environ["STAGE"])
    qualification = json.loads((stage / "occlusion_qualification.json").read_text())
    if qualification.get("status") != "qualified":
        raise RuntimeError("Full-footprint qualification is required")
    mod, backend_receipt = build_backend()
    if qualification["backend"]["extension_sha256"] != backend_receipt["extension_sha256"]:
        raise RuntimeError("Qualification applies to a different CUDA source")
    gs = base.GaussianModel(dataset.sh_degree)
    scene = base.Scene(dataset, gs, load_iteration=-1, shuffle=False)
    train, test, parameter_count = validate_room(scene, gs, model_path)
    folder = model_path / "PRIMU/feature_maps_kappa8.00_sh4"
    out = folder / "test"
    out.mkdir(parents=True, exist_ok=False)
    history_path = Path(os.environ["WORK"]) / "full_footprint_history.npy"
    evidence_bytes = 8 * len(gs.get_xyz) * len(train)
    map_bytes = sum(4 * v.image_height * v.image_width * 47 for v in test)
    required = evidence_bytes + map_bytes + 4 * GIB
    if required > 32 * GIB or shutil.disk_usage(out).free < required:
        raise RuntimeError("Exact footprint plus feature working-set budget unavailable")
    torch.cuda.reset_peak_memory_stats()
    history, extraction_receipt = footprint_cache(mod, gs, train, history_path)
    bg = torch.zeros(3, device="cuda")
    zeros = torch.zeros(1, device="cuda")
    beat("COMPUTING unchanged official SH4 representations")
    official = base.compute_gaussian_representations(gs, scene, dataset, pipe, sh_deg=4, kappa=8.)
    beat("COMPUTING unchanged source residual/visibility pool")
    cached = cache(scene, gs, pipe, bg)
    original_indices = [EXTRA.index(key) for key in NATIVE_KEYS]
    for i, cam in enumerate(test):
        progress({"phase": "query_feature_maps", "completed_views": i, "planned_views": len(test)})
        beat(f"FULL_FOOTPRINT_QUERY {i+1}/{len(test)}")
        # These labels are saved for fitting/scoring, never passed to query features.
        maps = base.render_feature_maps(dataset, gs, pipe, official, [cam],
                                        sh_deg=4, depth_scale=scene.depth_scale)[0]
        old = query(gs, cam, cached)[:, original_indices]
        new = directional_features(gs, cam, cached[2], history)
        for key, column in zip(NATIVE_KEYS, old.T):
            maps["ablation_" + key] = base.render(
                cam, gs, pipe, zeros, override_color=column[:, None].contiguous()
            )["render"].mean(0).cpu().numpy()
        for key, column in zip(NEW_KEYS, new.T):
            # E is rendered explicitly; this is never 1 - render(E).
            maps[key] = base.render(
                cam, gs, pipe, zeros, override_color=column[:, None].contiguous()
            )["render"].mean(0).cpu().numpy()
        for value in maps.values():
            if not torch.isfinite(torch.as_tensor(value, device="cuda")).all():
                raise RuntimeError("Nonfinite saved feature or label")
        if sum(np.asarray(a).nbytes for a in maps.values()) > 47 * 4 * cam.image_width * cam.image_height:
            raise RuntimeError("Feature map storage bound exceeded")
        np.savez(out / f"{i:05d}_kappa8.00_SH4.npz", **maps)
        if torch.cuda.max_memory_reserved() > 27 * GIB:
            raise RuntimeError("27 GiB CUDA reserved-memory cap exceeded")
    manifest = {"train": [v.image_name for v in train],
                "held_out": [v.image_name for v in test],
                "checkpoint_iteration": scene.loaded_iter,
                "checkpoint_sha256": ROOM_PLY,
                "parameter_count_including_frozen": parameter_count,
                "new_features": NEW_KEYS,
                "pooling": "all-source angular mean D,N; E=meanN/meanD; kappa8",
                "zero_support": "D=N=E=0, log1p(D) preserves missing footprint",
                "footprint_scope": "pinned native raster support; not physical surface fraction",
                "extraction_seconds": extraction_receipt["seconds"]}
    save_json(folder / "split_manifest.json", manifest)
    save_json(stage / "occlusion_split_manifest.json", manifest)
    progress({"phase": "feature_export_complete", "completed_views": len(test)})
    beat("FULL_FOOTPRINT_FEATURE_EXPORT_COMPLETE")

if __name__ == "__main__":
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, parse_args_with_cfg_args
    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args = parse_args_with_cfg_args(parser)
    export(lp.extract(args), pp.extract(args), args.model_path)
