"""Frozen Room geometry protocol. Numerical geometry executes on CUDA only."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

SCHEMA = "primu_room_geometry_v1"
PRIMU_COMMIT = "fe1eb042417e33b3d91c0f70ac7056ed0da808d8"
GSPLAT_COMMIT = "4d3a3b69db4de0326f983ccf7b7b255271a17b01"
PLY_SHA256 = "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201"
CAL = (0, 2, 4, 6)
SEEDS = (42, 43, 44)
THRESHOLDS = {
    "relative_baseline_max": 0.25,
    "optical_axis_degrees_max": 30.0,
    "relative_baseline_min": 0.002,
    "rotation_degrees_min": 1.0,
    "alpha_min_four_taps": 0.8,
    "depth_spread_relative_max": 0.04,
    "depth_agreement_relative_max": 0.02,
    "cycle_pixels_max": 1.0,
    "grid_stride_pixels": 4,
    "minimum_pairs_each_direction": 512,
    "retained_pairs_each_direction_max": 2048,
    "minimum_test_cameras": 20,
    "pixel_center_offset": 0.5,
    "test_neighbors_each_camera": 2,
}
TRAINING = {
    "steps": 256, "calibration_rows_each_view": 40000,
    "supervised_batch_each_view": 256, "pair_batch": 512,
    "latent_dimensions": 12, "slow_dimensions": 2, "projection_directions": 32,
    "lr": 0.001, "weight_decay": 0.01, "gradient_norm_max": 2.0,
    "regularizer_weight": 0.05, "pair_weight": 0.1, "slow_weight": 0.05,
    "clean_row_weight": 0.5, "clean_endpoint_weight": 0.5,
    "gate_initial_value": 0.1, "variance_epsilon": 1e-8,
    "slow_variance_floor": 1e-3,
}
MODES = (
    "none", "sigreg_ep", "svreg", "svreg_pair", "svreg_pair_identity",
    "svreg_pair_slow", "svreg_pair_gate", "svreg_pair_slow_gate",
)


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


class StopRequested(RuntimeError):
    pass


class Progress:
    """A real-work heartbeat. No timer thread can conceal a stalled operation."""
    def __init__(self, output):
        self.output = Path(output)
        self.stopping = False
        self.snapshot = None
        self.phase = "starting"
        self.started = time.monotonic()
        signal.signal(signal.SIGTERM, self._signal)
        signal.signal(signal.SIGINT, self._signal)

    def _signal(self, *_):
        self.stopping = True

    def beat(self, phase):
        self.phase = phase
        stop = os.environ.get("PRIMU_STOP_FILE")
        if not stop and os.environ.get("PRIMU_HEARTBEAT"):
            stop = str(Path(os.environ["PRIMU_HEARTBEAT"]).parent / "STOP")
        if self.stopping or (stop and Path(stop).exists()):
            if self.snapshot is not None:
                self.snapshot()
            atomic_json(self.output / "stopped.json", {
                "schema": SCHEMA, "phase": phase, "status": "stopped",
                "elapsed_seconds": time.monotonic() - self.started,
            })
            raise StopRequested(phase)
        heartbeat = os.environ.get("PRIMU_HEARTBEAT")
        if heartbeat:
            path = Path(heartbeat)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(phase + "\n", encoding="utf-8")
            tmp.replace(path)
        print(phase, flush=True)


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory; no CPU numerical fallback")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one scheduler/guard-selected visible GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def validate_room(model_root):
    root = Path(model_root)
    pub = json.loads((root / "public_checkpoint.json").read_text())
    folder = root / "PRIMU" / "feature_maps_kappa8.00_sh4"
    split = json.loads((folder / "split_manifest.json").read_text())
    views, train = split["held_out"], split["train"]
    expected = {"eval": True, "images": "images_2", "resolution": 1,
                "sh_degree": 3, "white_background": False}
    if pub["ply_sha256"] != PLY_SHA256 or pub["training_config"] != expected:
        raise ValueError("Frozen public Room checkpoint identity/configuration differs")
    if (len(views) != 39 or len(train) != 272 or len(set(views + train)) != 311
            or split["checkpoint_iteration"] != 30000):
        raise ValueError("Frozen Room split differs")
    archive = pub["camera_names"]
    if archive[:39] != views or len(archive) != 311 or set(archive[39:]) != set(train):
        raise ValueError("Publisher camera membership differs")
    files = sorted((folder / "test").glob("*_kappa8.00_SH4.npz"))
    if len(files) != 39 or [int(p.name[:5]) for p in files] != list(range(39)):
        raise ValueError("Room feature file roster differs")
    return pub, split, files


def camera_parameters(cam):
    width, height = int(cam.image_width), int(cam.image_height)
    if min(width, height) < 2:
        raise ValueError("Invalid image dimensions")
    fx = width / (2 * math.tan(float(cam.FoVx) * 0.5))
    fy = height / (2 * math.tan(float(cam.FoVy) * 0.5))
    k = torch.tensor([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]],
                     device="cuda", dtype=torch.float32)
    w2c = cam.world_view_transform.T.to(device="cuda", dtype=torch.float32).contiguous()
    center = torch.linalg.inv(w2c)[:3, 3]
    if not torch.allclose(center, cam.camera_center.to(center), atol=5e-5, rtol=5e-5):
        raise RuntimeError("Camera center / transposed W2C convention mismatch")
    return k, w2c, width, height


def unproject(uv, z, k, w2c):
    q = torch.cat((uv + THRESHOLDS["pixel_center_offset"],
                   torch.ones_like(uv[:, :1])), dim=1) @ torch.linalg.inv(k).T
    camera = q * (z / q[:, 2])[:, None]
    c2w = torch.linalg.inv(w2c)
    return camera @ c2w[:3, :3].T + c2w[:3, 3]


def project(xyz, k, w2c):
    camera = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    q = camera @ k.T
    uv = q[:, :2] / q[:, 2:3] - THRESHOLDS["pixel_center_offset"]
    return uv, camera[:, 2]


def bilinear_coordinates(uv, height, width):
    finite = torch.isfinite(uv).all(1)
    good = finite & (uv[:, 0] >= 0) & (uv[:, 0] < width - 1)
    good &= (uv[:, 1] >= 0) & (uv[:, 1] < height - 1)
    safe = torch.where(good[:, None], uv, 0)
    integer = safe.floor().long()
    x, y = integer.unbind(1)
    dx, dy = (safe - integer).unbind(1)
    indices = torch.stack((y * width + x, y * width + x + 1,
                           (y + 1) * width + x, (y + 1) * width + x + 1), 1)
    weights = torch.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), 1)
    return indices, weights, good


def surface(depth, alpha, uv):
    if depth.ndim != 2 or alpha.shape != depth.shape:
        raise ValueError("Expected matching HxW depth and alpha")
    idx, wt, good = bilinear_coordinates(uv, *depth.shape)
    z = depth.flatten()[idx]
    a = alpha.flatten()[idx]
    good &= ((z > 0) & torch.isfinite(z) & torch.isfinite(a)
             & (a >= THRESHOLDS["alpha_min_four_taps"])).all(1)
    safe_z = torch.where(good[:, None], z, 1.0)
    good &= ((safe_z.max(1).values - safe_z.min(1).values)
             <= THRESHOLDS["depth_spread_relative_max"] * safe_z.mean(1))
    value = (wt * safe_z).sum(1)
    return torch.where(good, value, torch.nan), good


@torch.no_grad()
def match_direction(a, b):
    """No RGB/labels: a and b contain K, W2C, raw camera-z ED and alpha."""
    ka, wa, da, aa = a
    kb, wb, db, ab = b
    stride = THRESHOLDS["grid_stride_pixels"]
    yy, xx = torch.meshgrid(torch.arange(0, da.shape[0]-1, stride, device=da.device),
                            torch.arange(0, da.shape[1]-1, stride, device=da.device),
                            indexing="ij")
    uv = torch.stack((xx.flatten(), yy.flatten()), 1).float()
    za, source_ok = surface(da, aa, uv)
    xy, zb_ref = project(unproject(uv, za, ka, wa), kb, wb)
    zb, target_ok = surface(db, ab, xy)
    relative = lambda x, y: (x-y).abs() / torch.minimum(x, y).clamp_min(1e-12)
    z_forward = relative(zb, zb_ref)
    forward_ok = source_ok & target_ok & (zb_ref > 0)
    forward_ok &= z_forward <= THRESHOLDS["depth_agreement_relative_max"]
    back, za_ref = project(unproject(xy, zb, kb, wb), ka, wa)
    za_back, back_ok = surface(da, aa, back)
    z_backward = relative(za_back, za_ref)
    cycle = (back - uv).norm(dim=1)
    good = forward_ok & back_ok & (za_ref > 0)
    good &= z_backward <= THRESHOLDS["depth_agreement_relative_max"]
    good &= cycle <= THRESHOLDS["cycle_pixels_max"]
    rows = good.nonzero().flatten()
    counts = {
        "requested": len(uv), "source_valid": int(source_ok.sum().item()),
        "forward_valid": int(forward_ok.sum().item()), "accepted": len(rows),
    }
    # Count before capping; retain deterministic spatially distributed accepted rows.
    cap = THRESHOLDS["retained_pairs_each_direction_max"]
    if len(rows) > cap:
        take = torch.arange(cap, device=rows.device) * len(rows) // cap
        rows = rows[take]
    def maxima(value):
        return float(value[rows].max().item()) if len(rows) else None
    return {
        "source_uv": uv[rows], "target_uv": xy[rows], "counts": counts,
        "max_relative_z_forward": maxima(z_forward),
        "max_relative_z_backward": maxima(z_backward), "max_cycle_pixels": maxima(cycle),
    }


def load_geometry(folder, entry):
    with np.load(Path(folder) / entry["file"], allow_pickle=False) as data:
        if data["depth"].shape != (entry["height"], entry["width"]):
            raise ValueError("Geometry dimensions differ from manifest")
        values = tuple(torch.as_tensor(data[key], device="cuda", dtype=torch.float32)
                       for key in ("K", "W2C", "depth", "alpha"))
    return values


def relative_pose(a, b, scale):
    relative = b @ torch.linalg.inv(a)
    out = relative[:3, :4].clone()
    out[:, 3] /= scale
    return out.flatten()


def connected(nodes, edges):
    seen = {nodes[0]}
    while True:
        new = seen | {b for a, b in edges if a in seen} | {a for a, b in edges if b in seen}
        if new == seen:
            return set(nodes) <= seen
        seen = new


def choose_edges(entries, calibration):
    """Small metadata-only camera graph calculations; tensors remain on CUDA."""
    nodes = list(CAL) if calibration else [i for i in range(39) if i not in CAL]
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
    if calibration:
        return list(checked.values()), list(checked.values())
    chosen = set()
    for a in nodes:
        neighbors = []
        for (i, j), row in checked.items():
            if row["pose_eligible"] and a in (i, j):
                other = j if a == i else i
                neighbors.append((row["relative_baseline"], row["axis_degrees"], other, (i, j)))
        neighbors.sort()
        chosen.update(item[3] for item in neighbors[:THRESHOLDS["test_neighbors_each_camera"]])
    return [checked[edge] for edge in sorted(chosen)], list(checked.values())
