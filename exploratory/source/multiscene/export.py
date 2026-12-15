"""Scheduled, sequential seven-scene export. One call builds exactly one scene."""
import argparse
import importlib.util
import json
import math
import os
import shutil
import signal
import time
from pathlib import Path
from types import FunctionType, SimpleNamespace
import numpy as np
import torch

from assets import (HERE, MiB, PINS, PROTOCOL, ROLES, atomic_json, digest, heartbeat,
                    require, scene_inputs, sha, verify_role)
import patch_sh4

GIB = 1024**3
HEAD_RESERVE = 1_000_000
UPSTREAM = "fe1eb042417e33b3d91c0f70ac7056ed0da808d8"
ORIGINAL = "50398c4b79dc0d392c876219ce04a41dd1d972e6b71e991b6d0fa790ba3a8275"
TILED = "4cdd298415e47c54eaca34ac6862e3f0f12874dfdbaea7de448b366e22d3658a"
MODES = ("MAX","MAXnoAlpha","SUM","SUMnoAlpha","MEAN","MEANnoAlpha")
BASE = [f"visibility_map_{x}_sh4" for x in MODES] + ["visibility_counter"]
BASE += [f"error_bp_map_{x}_sh4" for x in MODES]
FIELDS = ["x","y","z","nx","ny","nz"] + [f"f_dc_{i}" for i in range(3)]
FIELDS += [f"f_rest_{i}" for i in range(45)] + ["opacity"]
FIELDS += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
KEEP = [0,1,2,6,7,8,9,10,11,24,25,26,39,40,41] + list(range(54,62))


def prepare(work, dest):
    """Apply the original tiled arithmetic to a private, checksum-checked copy."""
    src = work/"PRIMU"/"3dgs"/"PRIMU_create_feature_maps.py"
    require(digest(src) in (ORIGINAL, TILED), "unexpected PRIMU source")
    module = dest/"private_sh4.py"
    with module.open("xb") as f:
        f.write(src.read_bytes())
    if digest(module) == ORIGINAL:
        patch_sh4.main(module)
    require(digest(module) == TILED, "tiled source identity differs")
    patch_sh4.parity()

    # Each input bank is N x 60 x 6, each transformed bank N x 25 x 6.
    # Convert the two banks serially. Free one before allocating the other
    # transformed output. Batches, channels and per-camera reduction order stay fixed.
    source = module.read_text()
    start = source.index("        flm_error = torch.zeros((f_error.shape[0]")
    end = source.index("    else:\n        # direction independent", start)
    replacement = """        def transform_bank(bank, label):
            dst = torch.empty((bank.shape[0], (sh_deg+1)**2, 6), dtype=bank.dtype, device=bank.device)
            for i in range(0, bank.shape[0], 5000):
                for j in range(6):
                    dst[i:i+5000,...,j] = forward_transform_torchCUDA(bank[i:i+5000,...,j], forward_kernel, sh_deg+1)
                if i % 250000 == 0:
                    ms_heartbeat(f"SH4 {label} {i}/{bank.shape[0]}")
            return dst
        flm_error = transform_bank(f_error, "error")
        del f_error
        torch.cuda.empty_cache()
        flm_visibility = transform_bank(f_visibility, "visibility")
        del f_visibility
"""
    original = compile(source, str(module), "exec")
    module.write_text(source[:start]+replacement+source[end:])
    require(digest(module) == "a6d4425315e69387446f2907c801c8ef9c6b1849842fb3b07a690d725a135e01",
            "serial bank transform differs")
    spec = importlib.util.spec_from_file_location("private_sh4", module)
    base = importlib.util.module_from_spec(spec)
    base.ms_heartbeat = heartbeat
    spec.loader.exec_module(base)
    # The reference code object comes only from the SHA-checked private tiled copy.
    ref = next(c for c in original.co_consts
               if getattr(c, "co_name", "") == "compute_gaussian_representations")
    transform_parity(base, ref)
    return base, digest(module)


def transform_parity(base, ref):
    """Compare real CUDA transform outputs across the 5000-row batching boundary."""
    gen = torch.Generator(device="cuda").manual_seed(7)
    def rand(*shape):
        return torch.rand(*shape, device="cuda", generator=gen)
    n = 5003
    camera = SimpleNamespace(camera_center=rand(3), original_image=rand(3,8,8))
    tiny = SimpleNamespace(getTrainCameras=lambda:[camera])
    g = SimpleNamespace(get_xyz=rand(n,3))
    rgb = rand(3,8,8)
    err, vis = rand(n,5), rand(n,5)
    err[:,4] = 1
    vis[:,4] = 1
    def bp(*args, map_to_bp=None):
        return {"bp_scalars":vis if map_to_bp is None else err,
                "visibility_filter":vis[:,0]>.25}
    def run(code):
        env = dict(vars(base), render=lambda *args:{"render":rgb}, backproject=bp)
        fn = FunctionType(code, env)
        return fn(g,tiny,SimpleNamespace(white_background=False),None,4,8.)
    a = run(ref)
    b = run(base.compute_gaussian_representations.__code__)
    require(set(a)==set(b) and all(torch.allclose(a[k],b[k],rtol=1e-6,atol=1e-6) for k in a),
            "serial transform bank parity failed")
    heartbeat("SH4 transform parity passed")


def upload(raw, dst, h=None):
    """Discard unused PLY fields in bounded host I/O blocks, before CUDA upload."""
    records = np.frombuffer(raw, dtype="<f4").reshape(len(dst), 62)
    selected = np.ascontiguousarray(records[:, KEEP])
    if h is not None:
        h.update(selected)
    dst.copy_(torch.from_numpy(selected))


def load_model(base, stream, pin):
    import hashlib
    count = pin["vertices"]
    require(count*23 + HEAD_RESERVE <= 200_000_000, "active parameter limit exceeded")
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex "+str(count)+"\n"
              + "".join(f"property float {f}\n" for f in FIELDS) + "end_header\n").encode()
    require(len(header)+count*248 == pin["ply"] and stream.read(len(header)) == header,
            "PLY fields, byte order or count changed")
    h = hashlib.sha256(header)
    packed = hashlib.sha256()
    values = torch.empty((count,23), device="cuda", dtype=torch.float32)
    for i in range(0, count, 32768):
        block = values[i:i+32768]
        data = stream.read(len(block)*248)
        require(len(data) == len(block)*248, "truncated PLY")
        h.update(data)
        upload(data, block, packed)
        if i % (32768*8) == 0:
            heartbeat(f"SH1 load {i}/{count}")
    require(not stream.read(1) and torch.isfinite(values).all().item(), "nonfinite or trailing PLY")
    if "known_ply_sha256" in pin:
        require(h.hexdigest() == pin["known_ply_sha256"], "previously recorded PLY changed")
    g = base.GaussianModel(1)
    g.active_sh_degree = 1
    fields = {"_xyz":values[:,:3], "_features_dc":values[:,3:6,None].transpose(1,2),
              "_features_rest":values[:,6:15].reshape(count,3,3).transpose(1,2),
              "_opacity":values[:,15:16], "_scaling":values[:,16:19], "_rotation":values[:,19:23]}
    require(sum(v.numel() for v in fields.values()) == count*23, "incorrect parameter count")
    for name, value in fields.items():
        setattr(g, name, torch.nn.Parameter(value.contiguous(), requires_grad=False))
    require(torch.isfinite(g.get_scaling).all().item() and torch.isfinite(g.get_rotation).all().item(),
            "invalid geometry after activation")
    return g, h.hexdigest(), packed.hexdigest()


def check_sh1():
    """Tiny synthetic, non-axis-aligned SH1 vs zero-padded SH3 render on CUDA."""
    from gsplat import rasterization
    dev = "cuda"
    records = torch.arange(124, dtype=torch.float32, device=dev).view(2,62) / 400
    dst = torch.empty((2,23), device=dev)
    upload(records.cpu().numpy().tobytes(), dst)
    short = torch.cat((dst[:,3:6].unsqueeze(1), dst[:,6:15].reshape(2,3,3).transpose(1,2)), 1)
    full = torch.cat((records[:,6:9].unsqueeze(1),
                      records[:,9:54].reshape(2,3,15).transpose(1,2)), 1)
    full[:,4:] = 0
    require(torch.equal(short,full[:,:4]) and torch.equal(dst[:,:3],records[:,:3])
            and torch.equal(dst[:,15:],records[:,54:]), "SH1 field packing failed")
    def draw(c, degree):
        y, _, _ = rasterization(
            means=torch.tensor([[.15,-.2,1.],[.3,.15,1.8]], device=dev),
            quats=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]], device=dev),
            scales=torch.full((2,3),.15,device=dev), opacities=torch.full((2,),.6,device=dev),
            colors=c, viewmats=torch.eye(4,device=dev)[None],
            Ks=torch.tensor([[[12.,0.,8.],[0.,12.,8.],[0.,0.,1.]]],device=dev),
            width=16, height=16, packed=False, sh_degree=degree)
        return y
    a, b = draw(short,1), draw(full,3)
    require(a.max().item()>0 and torch.allclose(a,b,rtol=2e-5,atol=2e-6),
            "SH1 versus zeroed SH3 render differs")
    return float((a-b).abs().max())


class Cameras:
    """Only decode one JPEG at a time. Never load a target during source backprojection."""
    def __init__(self, path, info):
        from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
        from torchvision.io import read_file, decode_jpeg
        self.read_file, self.decode = read_file, decode_jpeg
        self.root = path / info["publisher"]["cfg"]["images"]
        self.factor = int(self.root.name.split("_")[1])
        self.sources = info["train"]
        self.allowed = set(self.sources+info["held_out"])
        raw = read_extrinsics_binary(str(path/"sparse/0/images.bin"))
        self.ext = {Path(e.name).stem:e for e in raw.values()}
        self.intr = read_intrinsics_binary(str(path/"sparse/0/cameras.bin"))
        require(set(self.ext) == self.allowed and len(raw)==len(self.ext), "COLMAP camera identity mismatch")
        self.dimensions = info["publisher"]["dimensions"]

    def getTrainCameras(self): return self
    def copy(self): return self
    def __len__(self): return len(self.sources)
    def __getitem__(self, i): return self.camera(self.sources[i],i)

    def camera(self, key, i):
        from scene.cameras import Camera
        from scene.colmap_loader import qvec2rotmat
        from utils.graphics_utils import focal2fov
        from torchvision.io import ImageReadMode
        require(key in self.allowed, "unexpected camera")
        ext = self.ext[key]
        intr = self.intr[ext.camera_id]
        require(intr.model in ("PINHOLE","SIMPLE_PINHOLE","SIMPLE_RADIAL")
                and [intr.width,intr.height] in self.dimensions, "unexpected intrinsics")
        fx = intr.params[0]
        fy = intr.params[1] if intr.model=="PINHOLE" else fx
        rgb = self.decode(self.read_file(str(self.root/(key+".JPG"))), mode=ImageReadMode.RGB,
                          device="cuda", apply_exif_orientation=False)
        require(rgb.is_cuda and rgb.dtype==torch.uint8 and rgb.shape[0]==3
                and abs(rgb.shape[2]-intr.width/self.factor)<=1
                and abs(rgb.shape[1]-intr.height/self.factor)<=1, "image dimensions or decoder differ")
        return Camera(colmap_id=intr.id, R=qvec2rotmat(ext.qvec).T, T=ext.tvec,
                      FoVx=focal2fov(fx,intr.width), FoVy=focal2fov(fy,intr.height),
                      image=rgb.float().div_(255), gt_alpha_mask=None, image_name=key,
                      uid=i, data_device="cuda")


def save_view(base, ds, model, pipe, official, cam, folder, index):
    maps = base.render_feature_maps(ds, model, pipe, official, [cam], sh_deg=4, depth_scale=1.0)[0]
    h, w = cam.image_height, cam.image_width
    require(set(maps)==set(BASE+["gt_rgb","pred_rgb"]), "unexpected features or labels")
    finite = []
    for key, values in maps.items():
        shape = (h,w) if key in BASE else (3,h,w)
        require(values.shape == shape and values.dtype == np.float32, "invalid map shape or dtype")
        finite.append(torch.isfinite(torch.as_tensor(values,device="cuda")).all())
    require(torch.stack(finite).all().item(), "nonfinite feature, label or render")
    predicted = torch.as_tensor(maps["pred_rgb"], device="cuda")
    diff = predicted - cam.original_image
    mse = diff.square().mean(dtype=torch.float64)
    mae = diff.abs().mean(dtype=torch.float64)
    require(mse.item() > 0 and mae.item()>0, "degenerate error view")
    psnr = -10*torch.log10(mse)
    target = folder/f"{index:05d}_kappa8.00_SH4.npz"
    tmp = target.with_suffix(".part")
    with tmp.open("xb") as f:
        np.savez(f, **maps)
    tmp.replace(target)
    return dict(view=cam.image_name, index=index, shape=[h,w], pixels=h*w,
                mae=mae.item(), psnr=psnr.item(), bytes=target.stat().st_size,
                sha256=digest(target))


def source_identity():
    files = [HERE/name for name in ("assets.py","export.py","PINS.json","PROTOCOL.md")]
    files += [Path(patch_sh4.__file__).parent/name for name in ("public_garden.py","garden_data4.py","patch_sh4.py")]
    return {f.name:digest(f) for f in files}


@torch.no_grad()
def main(args):
    import torchvision
    start = time.monotonic()
    work = Path(os.environ["WORK"]).resolve(strict=True)
    require(os.environ.get("PBS_JOBID") and os.environ.get("BOOKING_SOURCE_SHA256")
            and os.environ.get("PRIMU_HEARTBEAT") and work.is_dir(), "scheduled stage required")
    require(torch.cuda.is_available() and torch.cuda.device_count()==1, "one bound GPU required")
    phase, scene = args.phase, args.scene
    dest = args.output.resolve()
    require(work in dest.parents and not dest.exists(), "need fresh output inside private job work")
    dst = args.receipt or (dest/"export_receipt.json")
    require(not dst.exists() and not dst.is_symlink(), "receipt already exists")
    heartbeat(f"verify {scene} export role")
    lock_hash = verify_role(scene, phase, args.lock, args.lock_sha256)
    pin = PINS[scene]
    count = pin["vertices"]
    require(count*23 + HEAD_RESERVE <= 200_000_000, "parameter budget failed")
    width, height = pin["dimensions"][0]
    factor = int(pin["cfg"]["images"].split("_")[1])
    max_pixels = (math.ceil(width/factor)+1)*(math.ceil(height/factor)+1)
    estimate = pin["data"] + pin["n_test"]*(19*4*max_pixels+65536) + 2*GIB
    require(shutil.disk_usage(work).free >= estimate, f"need {estimate} bytes in private work")
    free, total = torch.cuda.mem_get_info()
    # Two 60x6 banks plus one 25x6 output, the SH1 input and residual/renderer slack.
    vram = count*(4*(2*60*6+25*6+23)) + 6*GIB
    require(free >= vram, f"GPU scratch needs {vram} free bytes")
    torch.cuda.reset_peak_memory_stats()
    dest.mkdir(parents=True, exist_ok=False)
    root = dest/"PRIMU"/"feature_maps_kappa8.00_sh4"
    out = root/"test"
    out.mkdir(parents=True)
    raw = dest/"input"
    initial = dict(protocol=PROTOCOL, phase=phase, scene=scene, lock_sha256=lock_hash,
                   pin=pin, active_scene_parameters=count*23, max_head_reserve=HEAD_RESERVE,
                   expected_free_disk=estimate, expected_free_cuda=vram, cuda_free=free, cuda_total=total,
                   job_id=os.environ["PBS_JOBID"], source_sha256=os.environ["BOOKING_SOURCE_SHA256"],
                   files=source_identity(), upstream=UPSTREAM, gpu=torch.cuda.get_device_name(),
                   torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                   cuda=torch.version.cuda, appearance_sh=1, evidence_sh=4, kappa=8, channels=BASE)
    atomic_json(dest/"preflight.json", initial)
    heartbeat(f"{scene} GPU qualification")
    base, private_sha = prepare(work, dest)
    parity = check_sh1()
    heartbeat(f"{scene} archive membership")
    with scene_inputs(scene, raw) as (stream, info):
        model, ply_sha, packed_sha = load_model(base, stream, pin)
    info.update(ply_sha256=ply_sha, packed_sha256=packed_sha)
    atomic_json(dest/"publisher_manifest.json", info)
    cameras = Cameras(raw, info)
    require(len(cameras)==pin["n_train"], "source camera count changed")
    ds = SimpleNamespace(white_background=False)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
    heartbeat(f"{scene} source-only SH4")
    official = base.compute_gaussian_representations(model, cameras, ds, pipe, sh_deg=4, kappa=8.)
    for key in ("error","visibility","fov_counter"):
        expected = (count,) if key=="fov_counter" else (count,25,6)
        require(official[key].shape==expected, "unexpected SH4 shape")
        for part in official[key].split(65536):
            require(torch.isfinite(part).all().item(), "nonfinite SH4 representation")
    torch.cuda.empty_cache()
    metrics = []
    for i, key in enumerate(info["held_out"]):
        heartbeat(f"{scene} target {i+1}/{pin['n_test']}")
        metrics.append(save_view(base, ds, model, pipe, official, cameras.camera(key,i), out, i))
    require(len(list(out.glob("*.npz")))==len(metrics)==pin["n_test"], "incomplete export")
    require([r["view"] for r in metrics]==info["held_out"], "camera order changed")
    split = dict(train=info["train"], held_out=info["held_out"], checkpoint_iteration=30000,
                 protocol=PROTOCOL, scene=scene, phase=phase, lock_sha256=lock_hash,
                 appearance_sh=1, evidence_sh=4, channels=BASE)
    atomic_json(root/"split_manifest.json", split)
    result = dict(initial, complete=True, ply_sha256=ply_sha, packed_sha256=packed_sha,
                  tiled_sha256=TILED, private_sha256=private_sha, transform_parity=True,
                  sh1_parity_max_abs=parity,
                  publisher_manifest_sha256=digest(dest/"publisher_manifest.json"),
                  split_sha256=digest(root/"split_manifest.json"), views=metrics,
                  camera_mean_mae=sum(r["mae"] for r in metrics)/len(metrics),
                  camera_mean_psnr=sum(r["psnr"] for r in metrics)/len(metrics),
                  peak_reserved=torch.cuda.max_memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                  elapsed_sec=time.monotonic()-start)
    atomic_json(dst, result)
    heartbeat(f"{scene} export complete")
    print(f"EXPORTED {scene} {len(metrics)} receipt_sha256={digest(dst)}", flush=True)


if __name__=="__main__":
    def interrupted(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, choices=list(PINS))
    p.add_argument("--phase", required=True, choices=list(ROLES))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--receipt", type=Path, help="compact fresh path, defaults to output/export_receipt.json")
    p.add_argument("--lock", type=Path)
    p.add_argument("--lock-sha256")
    main(p.parse_args())
