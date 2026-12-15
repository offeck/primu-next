"""Frozen Room raw-evidence export. Target RGB is written only as labels."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import signal
import time
import numpy as np
import torch
import PRIMU_create_feature_maps as base
from raw_backend import build_backend, camera_args, native_buffers, source_samples, ray_samples, beat, save_json

CAL = (0, 2, 4, 6)
PIXELS = 8192
ROOM_PLY = "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201"
GIB = 1024**3
_STOP = False

def stop_request(signum, frame):
    global _STOP
    _STOP = True

def boundary(stage, value):
    save_json(stage / "raw_export_progress.json", value)
    if _STOP or (stage / "STOP").exists():
        raise SystemExit("Stopped at a completed raw export boundary")

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate(scene, gs, model):
    train, test = scene.getTrainCameras(), scene.getTestCameras()
    a, b = [v.image_name for v in train], [v.image_name for v in test]
    public = json.loads((model / "public_checkpoint.json").read_text())
    if (len(a), len(b), len(set(a) | set(b))) != (272, 39, 311) or set(a) & set(b):
        raise RuntimeError("Frozen Room source/target camera cohort differs")
    if len(set(a)) != 272 or len(set(b)) != 39:
        raise RuntimeError("Duplicate camera identities")
    if public["ply_sha256"] != ROOM_PLY or public["camera_names"][:39] != b or set(public["camera_names"][39:]) != set(a) or len(public["camera_names"]) != 311:
        raise RuntimeError("Publisher checkpoint/camera identity differs")
    loaded_ply = model / "point_cloud" / f"iteration_{scene.loaded_iter}" / "point_cloud.ply"
    if sha(loaded_ply) != ROOM_PLY:
        raise RuntimeError("Loaded Gaussian PLY bytes differ from the frozen publisher checkpoint")
    if public["training_config"] != {"eval": True, "images": "images_2", "resolution": 1,
                                     "sh_degree": 3, "white_background": False}:
        raise RuntimeError("Publisher model configuration differs")
    params = sum(getattr(gs, n).numel() for n in
                 ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"))
    if params > 200_000_000 or not torch.isfinite(gs.get_xyz).all():
        raise RuntimeError("Invalid frozen model or active parameter cap")
    if any(v.depth is not None for v in test):
        raise RuntimeError("This Room pilot expects RGB-only targets")
    lookup = {camera.image_name: camera for camera in train}
    train = [lookup[name] for name in public["camera_names"][39:]]
    return train, test, params

@torch.no_grad()
def export(dataset, pipe, model_path):
    signal.signal(signal.SIGTERM, stop_request)
    stage, work, model = Path(os.environ["STAGE"]), Path(os.environ["WORK"]), Path(model_path)
    qualification = json.loads((stage / "raw_qualification.json").read_text())
    if qualification.get("status") != "qualified":
        raise RuntimeError("Raw CUDA qualification is required")
    mod, backend = build_backend()
    if qualification["backend"]["extension_sha256"] != backend["extension_sha256"]:
        raise RuntimeError("Raw CUDA qualification source mismatch")
    gs = base.GaussianModel(dataset.sh_degree)
    scene = base.Scene(dataset, gs, load_iteration=-1, shuffle=False)
    train, test, frozen_params = validate(scene, gs, model)
    selected = [j * len(train) // 32 for j in range(32)]
    nested8 = list(range(0, 32, 4))
    source = [train[j] for j in selected]
    source_bytes = 32 * len(gs.get_xyz) * 4 * 8 * 4
    if source_bytes > 8 * GIB or shutil.disk_usage(work).free < source_bytes + 6 * GIB:
        raise RuntimeError("Raw source tape exceeds its 8 GiB or actual scratch budget")
    history = np.lib.format.open_memmap(work / "raw_source.npy", mode="w+",
                                        dtype=np.float32, shape=(32, len(gs.get_xyz), 4, 8))
    bg = torch.zeros(3, device="cuda")
    zeros = torch.zeros_like(gs.get_xyz)
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    timings, counts = [], []
    for j, camera in enumerate(source):
        boundary(stage, {"phase": "raw_source", "completed": j, "planned": len(source)})
        if time.monotonic() - tick > 3600 or torch.cuda.mem_get_info()[0] < 4*GIB:
            raise RuntimeError("Raw source extraction time/headroom bound exceeded")
        started = time.monotonic()
        beat(f"RAW_SOURCE {j+1}/32 {camera.image_name}")
        # Only one of the declared 272 reconstruction cameras can enter here.
        if camera.image_name not in {v.image_name for v in train}:
            raise RuntimeError("Target camera reached the source evidence exporter")
        predicted = base.render(camera, gs, pipe, bg)["render"].clamp(0, 1)
        residual = (predicted - camera.original_image.cuda()).abs().contiguous()
        if not torch.isfinite(residual).all():
            raise RuntimeError("Nonfinite source residual image")
        packed, native = native_buffers(mod, camera_args(camera, gs, zeros))
        records, probes = source_samples(mod, packed, residual)
        valid = records[..., 0] > 0
        if not bool(valid.any()) or not bool((records[..., 2] > 0).any()):
            raise RuntimeError("Source camera produced no accepted/visible raw evidence")
        count = {"camera": camera.image_name, "accepted_probes": int(valid.sum().item()),
                 "zero_T_accepted_probes": int((valid & (records[..., 1] == 0)).sum().item()),
                 "gaussians_with_any_probe": int(valid.any(-1).sum().item())}
        history[j] = records.cpu().numpy()
        history.flush()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        timings.append(elapsed); counts.append(count)
        del records, probes, valid, native, packed, residual, predicted
        if elapsed > 120 or (j == 2 and max(timings)*32 > 3600):
            raise RuntimeError("Raw source throughput exceeds its fixed bound")
        if torch.cuda.max_memory_reserved() > 27*GIB:
            raise RuntimeError("Raw source CUDA reserved-memory cap exceeded")
    history.flush()
    if time.monotonic()-tick > 3600:
        raise RuntimeError("Raw source time cap exceeded after final flush")
    radius = float(scene.cameras_extent)
    if not math_ispositive(radius):
        raise RuntimeError("Invalid scene normalization radius")
    geometry_path = work / "raw_geometry.npz"
    np.savez(geometry_path, xyz=gs.get_xyz.detach().cpu().numpy(),
             source_centers=torch.stack([v.camera_center for v in source]).cpu().numpy(),
             source_world_view=torch.stack([v.world_view_transform for v in source]).cpu().numpy(),
             radius=np.float32(radius), frozen_parameters=np.int64(frozen_params))
    folder = work / "raw_queries"
    folder.mkdir(exist_ok=False)
    packet_meta = []
    for i, camera in enumerate(test):
        boundary(stage, {"phase": "raw_query", "completed": i, "planned": len(test)})
        started = time.monotonic()
        beat(f"RAW_QUERY {i+1}/39 {camera.image_name}")
        H, W = camera.image_height, camera.image_width
        if H*W < PIXELS:
            raise RuntimeError("Query image smaller than preregistered pixel cohort")
        gen = torch.Generator(device="cuda").manual_seed(2026121400+i)
        pixels = torch.randperm(H*W, generator=gen, device="cuda")[:PIXELS].sort().values.int()
        packed, native = native_buffers(mod, camera_args(camera, gs, zeros))
        ids, records, mass = ray_samples(mod, packed, pixels)
        gathered_xyz = gs.get_xyz[ids.clamp_min(0).long()]
        expected_depth = gathered_xyz @ camera.world_view_transform[:3, 2] + camera.world_view_transform[3, 2]
        if not torch.allclose(records[..., 3][ids >= 0], expected_depth[ids >= 0], rtol=2e-5, atol=2e-5):
            raise RuntimeError("Native ray/world-camera depth convention mismatch")
        del gathered_xyz, expected_depth
        # Native query export above receives no residual or target RGB argument.
        predicted = base.render(camera, gs, pipe, bg)["render"].clamp(0, 1)
        predicted_points = predicted.flatten(1)[:, pixels.long()].T.contiguous()
        labels = (predicted - camera.original_image.cuda()).abs().mean(0).flatten()[pixels.long()]
        xy = torch.stack((pixels.remainder(W)/(W-1), pixels.div(W, rounding_mode="floor")/(H-1)), 1)
        if not (torch.isfinite(labels).all() and torch.isfinite(predicted_points).all()):
            raise RuntimeError("Invalid sampled label or rendered RGB")
        packet = folder / f"{i:05d}.npz"
        np.savez_compressed(packet, pixels=pixels.cpu().numpy(), ids=ids.cpu().numpy(),
                            ray=records.cpu().numpy(), mass=mass.cpu().numpy(),
                            pred_rgb=predicted_points.cpu().numpy(), xy=xy.cpu().numpy(),
                            label=labels.cpu().numpy(), center=camera.camera_center.cpu().numpy(),
                            image_shape=np.asarray((H, W), dtype=np.int32))
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        if elapsed > 90 or time.monotonic()-tick > 5400 or torch.cuda.max_memory_reserved() > 27*GIB:
            raise RuntimeError("Raw query time/memory cap exceeded")
        packet_meta.append({"index": i, "camera": camera.image_name, "sha256": sha(packet),
                            "pixels_sha256": hashlib.sha256(pixels.cpu().numpy().tobytes()).hexdigest(),
                            "label_sha256": hashlib.sha256(labels.cpu().numpy().tobytes()).hexdigest(),
                            "pixels": PIXELS, "seconds": elapsed,
                            "mean_retained_mass_ratio_k8": float((mass[:,1]/mass[:,0].clamp_min(1e-20)).mean().item()),
                            "empty_ray_pixels": int((ids[:,0] < 0).sum().item())})
        del packed, native, ids, records, mass, predicted, predicted_points, labels, pixels, xy
    manifest = {
        "complete": True, "scope": "exploratory Room development, sampled RGB-error prediction",
        "backend": backend, "checkpoint_sha256": ROOM_PLY, "frozen_parameters": frozen_params,
        "train": [v.image_name for v in train], "held_out": [v.image_name for v in test],
        "calibration_indices": list(CAL), "scoring_indices": [i for i in range(39) if i not in CAL],
        "source32_indices": selected, "source32_names": [v.image_name for v in source],
        "source8_slots_in32": nested8, "source_selection": "uniform deterministic publisher train ordering; no RGB/labels",
        "source_shape": list(history.shape), "source_dtype": "float32", "source_bytes": source_bytes,
        "source_fields": ["alpha", "T_before", "alpha_T", "abs_residual_R", "abs_residual_G",
                          "abs_residual_B", "local_u", "local_v"],
        "source_mask": "alpha > 0; clamped duplicate integer probes invalidated",
        "probes": "center, +first covariance Cholesky column, -first column, +second column; nearest integer and image clamp",
        "ray_fields": ["alpha", "T_before", "alpha_T", "camera_depth", "local_u", "local_v",
                       "radius_over_max_image_dimension", "native_list_fraction"],
        "ray_selection": "full native alpha support without T early exit; top eight alpha*T contributions, stable native-order ties, restored depth order",
        "ray_mass": ["full_opacity", "retained_k8_mass", "accepted_contributor_count"],
        "pixels_per_camera": PIXELS, "pixel_seed": "2026121400 + camera index, CUDA randperm then sorted",
        "source_counts": counts, "source_seconds": timings, "total_export_seconds": time.monotonic()-tick,
        "geometry_sha256": sha(geometry_path), "source_sha256": sha(work / "raw_source.npy"), "packets": packet_meta,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "target_rgb_role": "calibration/score labels only; never raw source, selection, pose, ray contributors or model inputs",
        "unimplemented": ["all 272 source-camera raw tape", "all footprint pixels", "dense spatial refinement",
                           "matched official SH4 feature baseline", "cross-scene training", "joint scene training"]
    }
    manifest["total_export_seconds"] = time.monotonic()-tick
    if time.monotonic()-tick > 5400:
        raise RuntimeError("Raw export time cap exceeded after source hash")
    boundary(stage, {"phase": "raw_export_ready", "query_packets": len(packet_meta)})
    save_json(work / "raw_manifest.json", manifest)
    save_json(stage / "raw_manifest.json", manifest)
    beat("RAW_EVIDENCE_EXPORT_COMPLETE")

def math_ispositive(x):
    return x > 0 and x < float("inf")

if __name__ == "__main__":
    from argparse import ArgumentParser
    from arguments import ModelParams, PipelineParams, parse_args_with_cfg_args
    p = ArgumentParser()
    lp, pp = ModelParams(p), PipelineParams(p)
    args = parse_args_with_cfg_args(p)
    export(lp.extract(args), pp.extract(args), args.model_path)
