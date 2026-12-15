"""Export unscaled camera-z expected depth/alpha and qualify Room projection.

Run only inside an allocated CUDA job after the frozen SH4 feature export.
No Gaussian parameter, RGB image, feature map, or source file is modified.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from geometry_core import (
    SCHEMA, PRIMU_COMMIT, GSPLAT_COMMIT, PLY_SHA256, THRESHOLDS, CAL,
    Progress, StopRequested, atomic_json, camera_parameters, canonical_digest,
    file_digest, match_direction, project, require_cuda, validate_room,
)


@torch.no_grad()
def render_ed(gs, k, w2c, width, height):
    from gsplat import rasterization
    depth, alpha, meta = rasterization(
        means=gs.get_xyz, quats=gs.get_rotation, scales=gs.get_scaling,
        opacities=gs.get_opacity.squeeze(-1),
        colors=torch.zeros((len(gs.get_xyz), 1), device="cuda", dtype=torch.float32),
        viewmats=w2c[None], Ks=k[None], width=width, height=height,
        packed=False, sh_degree=None, backgrounds=None, render_mode="ED",
    )
    return depth[0, :, :, 0], alpha[0, :, :, 0], meta


@torch.no_grad()
def check_projected_means(gs, k, w2c, depth, alpha, meta):
    if (depth.ndim != 2 or alpha.shape != depth.shape or
            not torch.isfinite(depth).all() or not torch.isfinite(alpha).all()):
        raise RuntimeError("Renderer returned nonfinite or malformed ED/alpha")
    if float(alpha.min()) < -1e-6 or float(alpha.max()) > 1+1e-6:
        raise RuntimeError("Alpha outside [0,1]")
    height, width = depth.shape
    uv, z = project(gs.get_xyz, k, w2c)
    means = meta["means2d"].squeeze(0)
    radii = meta["radii"].squeeze(0).reshape(len(gs.get_xyz), -1).amax(1)
    live = ((radii > 0) & (z > 0) & torch.isfinite(uv).all(1)
            & (uv[:, 0] >= 0) & (uv[:, 0] < width-1)
            & (uv[:, 1] >= 0) & (uv[:, 1] < height-1))
    take = live.nonzero().flatten()[:4096]
    if len(take) < 16:
        raise RuntimeError("Insufficient visible means for projection qualification")
    error = (uv[take] + THRESHOLDS["pixel_center_offset"] - means[take]).abs().max()
    if float(error) > 0.002:
        raise RuntimeError("W2C/K projection does not match gsplat projected means")
    if "depths" in meta:
        rz = meta["depths"].squeeze(0)[take]
        if not torch.allclose(rz, z[take], atol=2e-5, rtol=2e-5):
            raise RuntimeError("gsplat depth is not the expected camera-z convention")
    return {"checked_means": len(take), "max_projected_mean_error_pixels": float(error)}


@torch.no_grad()
def gpu_qualification():
    """GPU fixtures; their known analytic values mirror the existing CPU oracle."""
    from gsplat import rasterization
    device = "cuda"
    k = torch.tensor([[81., 0, 48.], [0, 93., 36.], [0, 0, 1.]], device=device)
    w2c = torch.eye(4, device=device)
    mean = torch.tensor([[.37, -.23, 2.4]], device=device)
    depth, alpha, meta = rasterization(
        means=mean, quats=torch.tensor([[1., 0, 0, 0]], device=device),
        scales=torch.full((1, 3), .07, device=device),
        opacities=torch.tensor([.85], device=device),
        colors=torch.zeros((1, 1), device=device),
        viewmats=w2c[None], Ks=k[None], width=96, height=72,
        packed=False, sh_degree=None, backgrounds=None, render_mode="ED",
    )
    depth, alpha = depth[0, :, :, 0], alpha[0, :, :, 0]
    means = meta["means2d"][0, 0]
    expected = torch.tensor([81*.37/2.4 + 48, 93*(-.23)/2.4 + 36], device=device)
    if not torch.allclose(means, expected, atol=2e-5, rtol=2e-5):
        raise RuntimeError("Off-center projected mean fixture failed")
    conic = meta["conics"][0, 0]
    yy, xx = torch.meshgrid(torch.arange(72, device=device),
                            torch.arange(96, device=device), indexing="ij")
    def alpha_at(offset):
        dx, dy = means[0] - xx - offset, means[1] - yy - offset
        power = .5*(conic[0]*dx.square() + conic[2]*dy.square()) + conic[1]*dx*dy
        return .85*torch.exp(-power)
    good = alpha > .03
    if int(good.sum()) < 16:
        raise RuntimeError("Fixture has insufficient supported pixels")
    correct_error = float((alpha[good] - alpha_at(.5)[good]).abs().max())
    wrong_error = float((alpha[good] - alpha_at(0.)[good]).abs().mean())
    depth_error = float((depth[good] - 2.4).abs().max())
    if correct_error > 4e-5 or wrong_error <= 1e-4 or depth_error > 4e-5:
        raise RuntimeError("Half-pixel or unscaled expected-depth fixture failed")

    plane_k = torch.tensor([[8., 0, 8.], [0, 8., 8.], [0, 0, 1.]], device=device)
    wa = torch.eye(4, device=device)
    wb = wa.clone()
    wb[0, 3] = -.5
    dep = torch.full((16, 16), 4., device=device)
    al = torch.ones_like(dep)
    baseline = match_direction((plane_k, wa, dep, al), (plane_k, wb, dep, al))
    if (baseline["counts"]["accepted"] != 12 or not torch.allclose(
            baseline["target_uv"], baseline["source_uv"] - torch.tensor([1., 0.], device=device),
            atol=2e-5)):
        raise RuntimeError("Bidirectional plane translation fixture failed")
    obstructed = dep.clone()
    obstructed[7:10, 6:9] = 2.
    occluded = match_direction((plane_k, wa, dep, al), (plane_k, wb, obstructed, al))
    holes = al.clone()
    holes[7:10, 6:9] = 0.
    masked = match_direction((plane_k, wa, dep, al), (plane_k, wb, dep, holes))
    if (occluded["counts"]["accepted"] >= baseline["counts"]["accepted"]
            or masked["counts"]["accepted"] >= baseline["counts"]["accepted"]):
        raise RuntimeError("Depth/alpha rejection fixtures failed")
    return {
        "off_center_max_mean_error_pixels": float((means-expected).abs().max()),
        "half_pixel_alpha_max_error": correct_error,
        "wrong_zero_offset_alpha_mean_error": wrong_error,
        "unscaled_camera_z_max_error": depth_error,
        "plane_pairs": baseline["counts"]["accepted"],
        "occluded_plane_pairs": occluded["counts"]["accepted"],
        "alpha_hole_plane_pairs": masked["counts"]["accepted"],
    }


def verify_checkout(folder, expected):
    got = subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if got != expected:
        raise RuntimeError("Runtime source checkout revision differs from pinned protocol")
    return got


def export(args, dataset):
    import gsplat
    import PRIMU_create_feature_maps as base
    require_cuda()
    out = Path(args.geometry_output)
    out.mkdir(parents=True, exist_ok=False)
    progress = Progress(out)
    try:
        start = time.monotonic()
        progress.beat("GEOMETRY validate frozen Room source")
        root = Path(args.model_path)
        pub, split, files = validate_room(root)
        ply = root / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        if file_digest(ply) != PLY_SHA256:
            raise RuntimeError("Actual PLY bytes differ from the frozen source")
        source_root = Path(base.__file__).resolve().parents[1]
        verify_checkout(source_root, PRIMU_COMMIT)
        verify_checkout(Path(args.gsplat_source), GSPLAT_COMMIT)
        installed_rendering = Path(gsplat.__file__).resolve().parent / "rendering.py"
        source_rendering = Path(args.gsplat_source) / "gsplat" / "rendering.py"
        if file_digest(installed_rendering) != file_digest(source_rendering):
            raise RuntimeError("Imported gsplat rendering source differs from the pinned checkout")
        progress.beat("GEOMETRY CUDA projection/alpha/depth fixtures")
        qualification = gpu_qualification()
        # RGB is only loaded by the upstream camera loader for its ordinary metadata
        # construction. No RGB tensor participates in ED, alpha, pose or pair gates.
        dataset.data_device = "cpu"
        gaussians = base.GaussianModel(dataset.sh_degree)
        scene = base.Scene(dataset, gaussians, load_iteration=30000, shuffle=False)
        cameras = scene.getTestCameras()
        if ([c.image_name for c in cameras] != split["held_out"]
                or [c.image_name for c in scene.getTrainCameras()] != split["train"]):
            raise RuntimeError("Camera ordering differs from the frozen feature manifest")
        estimated_bytes = sum(int(c.image_width)*int(c.image_height)*8 for c in cameras)
        if estimated_bytes > 2 * 1024**3:
            raise RuntimeError("Geometry export exceeds fixed 2 GiB scratch envelope")
        if shutil.disk_usage(out).free < estimated_bytes + 128*1024**2:
            raise RuntimeError("Insufficient verified output scratch for ED/alpha export")
        entries = []
        for i, cam in enumerate(cameras):
            progress.beat(f"GEOMETRY render view {i+1}/39")
            k, w2c, width, height = camera_parameters(cam)
            # Reading a feature-plane shape does not access target RGB or residual labels.
            with np.load(files[i], allow_pickle=False) as feature_file:
                if feature_file["visibility_counter"].shape != (height, width):
                    raise RuntimeError("Geometry and feature raster resolution differ")
            depth, alpha, meta = render_ed(gaussians, k, w2c, width, height)
            projection = check_projected_means(gaussians, k, w2c, depth, alpha, meta)
            valid = (alpha >= THRESHOLDS["alpha_min_four_taps"]) & (depth > 0)
            valid &= torch.isfinite(depth)
            if int(valid.sum()) < THRESHOLDS["minimum_pairs_each_direction"]:
                raise RuntimeError("Insufficient opaque positive-depth pixels for camera scale")
            median_z = float(depth[valid].median())
            path = out / f"camera_{i:02d}.npz"
            with path.open("xb") as f:
                np.savez(f, K=k.cpu().numpy(), W2C=w2c.cpu().numpy(),
                         depth=depth.cpu().numpy(), alpha=alpha.cpu().numpy())
            entries.append({
                "index": i, "name": cam.image_name,
                "split": "calibration" if i in CAL else "development_test",
                "width": width, "height": height, "file": path.name,
                "sha256": file_digest(path), "bytes": path.stat().st_size,
                "K": k.cpu().tolist(), "W2C": w2c.cpu().tolist(),
                "median_valid_camera_z": median_z,
                "valid_opaque_pixels": int(valid.sum()), "projection_check": projection,
            })
            atomic_json(out / "export_progress.json", {
                "schema": SCHEMA, "completed_views": len(entries),
                "total_views": 39, "qualification": qualification,
            })
            del depth, alpha, meta
        receipt = {
            "schema": SCHEMA, "status": "export_qualified",
            "interpretation": "Reused Room development data; no new confirmatory scene.",
            "depth_semantics": "Unscaled gsplat ED: alpha-normalized expected camera z; not ground truth.",
            "pixel_centers": THRESHOLDS["pixel_center_offset"],
            "thresholds": THRESHOLDS, "threshold_digest": canonical_digest(THRESHOLDS),
            "split": split, "calibration_indices": list(CAL),
            "ply_sha256": PLY_SHA256,
            "source": {"primu_commit": PRIMU_COMMIT, "gsplat_commit": GSPLAT_COMMIT,
                       "gsplat_rendering_sha256": file_digest(installed_rendering),
                       "feature_split_sha256": file_digest(root / "PRIMU/feature_maps_kappa8.00_sh4/split_manifest.json"),
                       "public_checkpoint_sha256": file_digest(root / "public_checkpoint.json"),
                       "gaussian_renderer_sha256": file_digest(source_root / "3dgs/gaussian_renderer/__init__.py")},
            "gpu_qualification": qualification, "cameras": entries,
            "geometry_bytes": sum(e["bytes"] for e in entries),
            "runtime": {"torch": torch.__version__, "gsplat": getattr(gsplat, "__version__", "unknown"),
                        "device": torch.cuda.get_device_name(0),
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                        "elapsed_seconds": time.monotonic()-start},
        }
        atomic_json(out / "geometry_manifest.json", receipt)
        progress.beat("GEOMETRY export complete; no RGB labels used for geometry")
    except StopRequested:
        raise
    except Exception as exc:
        atomic_json(out / "export_failure.json", {
            "schema": SCHEMA, "status": "failed", "error": str(exc), "phase": progress.phase})
        raise


def main():
    from argparse import ArgumentParser
    from arguments import ModelParams, parse_args_with_cfg_args
    parser = ArgumentParser()
    lp = ModelParams(parser)
    parser.add_argument("--geometry_output", required=True)
    parser.add_argument("--gsplat_source", required=True)
    args = parse_args_with_cfg_args(parser)
    export(args, lp.extract(args))


if __name__ == "__main__":
    try:
        main()
    except StopRequested:
        sys.exit(75)
