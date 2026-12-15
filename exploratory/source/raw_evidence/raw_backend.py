"""Separate bounded raw-evidence extension; compile only inside an allocated GPU job."""
from pathlib import Path
import hashlib
import json
import math
import os
import subprocess
import time
import torch

UPSTREAM_COMMIT = "fe1eb042417e33b3d91c0f70ac7056ed0da808d8"
PINS = {
    "rasterize_points.cu": "36ff16ea199d2585644d7a1f4b78f4446838dc1f09f1efc609a9b12a4755a98c",
    "rasterize_points.h": "59a675d4c05c85f9c5d073f0a1e22eb3db8b4e4dc4f4f49c4cbbd41225eb8466",
    "cuda_rasterizer/forward.cu": "2ea3871ffb73e1b2647d82b1be6ccc656e293288601b1130a2e5ad7e1a751b2e",
    "cuda_rasterizer/forward.h": "b9626175dcf4b34adb4ec0aaa96d03dd0e58dd812cc2a9f5e0a817f00d18d797",
    "cuda_rasterizer/backward.cu": "f37bd8192453b05b299c54d060649ab12d114d46cef0a54d728fc130f23c99d6",
    "cuda_rasterizer/backward.h": "b2f10cc1b3fc2367872fb08a9f91c73c54e22f1a37f8080aef439daf00252a91",
    "cuda_rasterizer/rasterizer_impl.cu": "a98102fc7029386daec33cafb0b60be5c39d1131b66d30d9cd83da28516812b3",
    "cuda_rasterizer/rasterizer_impl.h": "58b97a9728e24d41602a2ac3e8eace025cfd3228de6e75033dc458d0303a46f4",
    "cuda_rasterizer/rasterizer.h": "34b547ac4dbc647fc756516bf371abbc92f1dfd196bd6745a77789f0744602c3",
    "cuda_rasterizer/auxiliary.h": "f3a1a046df7e68076ecb15f145aa682e51c7e69b0054d6cd59c3cadc217f918a",
    "cuda_rasterizer/config.h": "86d90fe26989e5a991104842961341d1bcb4374d5068dcb2a56d63a9017f8d65",
}

def beat(message):
    print(message, flush=True)
    name = os.environ.get("PRIMU_HEARTBEAT")
    if name:
        target = Path(name)
        temp = target.with_name(target.name + ".tmp")
        temp.write_text(message + "\n")
        temp.replace(target)

def save_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)

def build_backend():
    if not os.environ.get("PBS_JOBID") or not torch.cuda.is_available():
        raise RuntimeError("Only a scheduler-bound CUDA job may compile/use this backend")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This worker needs one previously bound CUDA device")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("The pinned upstream entry requires the default CUDA stream")
    work = Path(os.environ["WORK"]).resolve()
    checkout = work / "PRIMU"
    root = checkout / "3dgs/submodules/diff-gaussian-rasterization_bp"
    commit = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError("PRIMU source revision changed")
    actual = {}
    for relative, expected in PINS.items():
        data = (root / relative).read_bytes()
        # The existing private CUDA compatibility correction adds only this include.
        if relative == "cuda_rasterizer/rasterizer_impl.h" and data.startswith(b"#include <cstdint>\n"):
            data = data[len(b"#include <cstdint>\n"):]
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise RuntimeError("Native source pin differs: " + relative)
        actual[relative] = digest
    cpp = Path(__file__).with_name("raw_cuda.cu")
    pin = hashlib.sha256(cpp.read_bytes()).hexdigest()
    name = "primu_raw_" + pin[:16]
    build = Path(os.environ["TORCH_EXTENSIONS_DIR"]) / name
    build.mkdir(parents=True, exist_ok=True)
    from torch.utils.cpp_extension import load
    beat("COMPILING separate raw-evidence CUDA entries")
    started = time.monotonic()
    mod = load(
        name=name,
        sources=[
            str(root / "cuda_rasterizer/rasterizer_impl.cu"),
            str(root / "cuda_rasterizer/forward.cu"),
            str(root / "cuda_rasterizer/backward.cu"),
            str(root / "rasterize_points.cu"),
            str(cpp),
        ],
        extra_include_paths=[str(root), str(root / "third_party/glm")],
        build_directory=str(build),
        with_cuda=True,
        verbose=True,
    )
    receipt = {
        "upstream_commit": commit,
        "native_pins": actual,
        "extension_sha256": pin,
        "module": name,
        "compile_or_load_seconds": time.monotonic() - started,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "block": [mod.block_x, mod.block_y],
        "device": torch.cuda.get_device_name(),
        "native_extension_replaced": False,
        "evidence_mode": "four native footprint probes and top-eight native ray contributors",
    }
    beat("RAW_EVIDENCE_BACKEND_READY")
    return mod, receipt

@torch.no_grad()
def camera_args(cam, gaussians, colors=None):
    """Native preprocessing inputs, without target RGB or a residual image."""
    xyz = gaussians.get_xyz
    if colors is None:
        colors = torch.zeros_like(xyz)
    empty = torch.empty(0, device=xyz.device, dtype=torch.float32)
    return (
        torch.zeros(3, device=xyz.device, dtype=torch.float32),
        xyz.contiguous(), colors.contiguous(),
        gaussians.get_opacity.contiguous(),
        gaussians.get_scaling.contiguous(),
        gaussians.get_rotation.contiguous(),
        1.0, empty, cam.world_view_transform.contiguous(),
        cam.full_proj_transform.contiguous(),
        math.tan(cam.FoVx * 0.5), math.tan(cam.FoVy * 0.5),
        int(cam.image_height), int(cam.image_width), empty, 0,
        cam.camera_center.contiguous(), False, False,
    )


@torch.no_grad()
def native_buffers(mod, args):
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("Default CUDA stream required")
    value = mod.rasterize_gaussians(*args)
    R, _, radii, geometry, binning, image = value
    P, H, W = args[1].shape[0], args[12], args[13]
    return (P, R, W, H, geometry, binning, image, radii), value

@torch.no_grad()
def source_samples(mod, buffers, residual):
    raw, probes = mod.source_samples(*buffers, residual.contiguous())
    if bool(((buffers[-1] > 0) & (probes[:, 0] < 0)).any()):
        raise RuntimeError("Positive-radius source owner has an invalid projected conic")
    if not torch.isfinite(raw).all():
        raise RuntimeError("Nonfinite raw source record")
    valid = raw[..., 0] > 0
    if bool(((raw[..., :6] < 0) | (raw[..., :6] > 1 + 1e-5)).any()):
        raise RuntimeError("Source alpha, transmittance or RGB residual outside [0,1]")
    if not torch.allclose(raw[..., 2], raw[..., 0] * raw[..., 1], atol=1e-7, rtol=2e-6):
        raise RuntimeError("Source contribution identity failed")
    if bool((valid & (probes < 0)).any()):
        raise RuntimeError("Accepted source sample lacks an integer probe")
    return raw, probes

@torch.no_grad()
def ray_samples(mod, buffers, pixels):
    ids, raw, mass = mod.ray_samples(*buffers, pixels.contiguous().int())
    if not torch.isfinite(raw).all() or not torch.isfinite(mass).all():
        raise RuntimeError("Nonfinite raw ray record")
    if bool(((mass[:, :2] < -1e-6) | (mass[:, :2] > 1 + 1e-5)).any()):
        raise RuntimeError("Ray contribution mass outside [0,1]")
    if bool((mass[:, 1] > mass[:, 0] + 1e-5).any()):
        raise RuntimeError("Retained ray mass exceeds total opacity")
    valid = ids >= 0
    if not torch.allclose(raw[..., 2], raw[..., 0] * raw[..., 1], atol=1e-7, rtol=2e-6):
        raise RuntimeError("Ray contribution identity failed")
    if bool((raw[~valid] != 0).any()):
        raise RuntimeError("Missing ray slot is nonzero")
    return ids, raw, mass
