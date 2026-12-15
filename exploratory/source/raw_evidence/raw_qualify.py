"""Independent analytic qualification, only inside an allocated CUDA job."""
import argparse
import math
import time
import numpy as np
import torch
from raw_backend import build_backend, native_buffers, source_samples, ray_samples, beat, save_json

def arguments(kind="small"):
    from utils.graphics_utils import getProjectionMatrix
    if kind == "small":
        xyz = torch.tensor([[0, 0, 2], [0, 0, 3], [0, 0, 4], [0, 0, 5],
                            [-1.7, -.9, 2.1], [1e4, 0, 2], [.3, .5, 2.6]],
                           dtype=torch.float32, device="cuda")
        alpha = torch.tensor([.90, .91, .99, .50, .60, .80, .003], device="cuda")[:, None]
        scale = xyz[:, 2:3] * torch.tensor([[.20, .20, .02]], device="cuda")
    else:
        n = 12 if kind == "truncation" else 257
        xyz = torch.zeros((n, 3), device="cuda")
        xyz[:, 2] = torch.linspace(2, 5, n, device="cuda")
        alpha = torch.linspace(.09, .3, n, device="cuda")[:, None]
        scale = xyz[:, 2:3] * torch.tensor([[.20, .20, .02]], device="cuda")
        if kind == "second_batch":
            alpha[:-1] = .99
            scale[:-1, :2] = xyz[:-1, 2:3] * 8
    rotation = torch.zeros((len(xyz), 4), device="cuda")
    rotation[:, 0] = 1
    empty = torch.empty(0, device="cuda")
    return (torch.zeros(3, device="cuda"), xyz, torch.ones_like(xyz), alpha,
            scale, rotation, 1., empty, torch.eye(4, device="cuda"),
            getProjectionMatrix(.01, 100., math.pi/2, math.pi/2).T.contiguous().cuda(),
            1., 1., 29, 33, empty, 0, torch.zeros(3, device="cuda"), False, False)

def oracle(native, residual, pixels, W, H, bx, by):
    """Float64 native-bin traversal; independent probe and top-K constructions."""
    xy, conic, depth, ranges, ids, radii = [x.detach().cpu().numpy() for x in native]
    xy, conic = xy.astype(np.float64), conic.astype(np.float64)
    residual = residual.cpu().numpy().astype(np.float64)
    P = len(xy)
    probes = np.full((P, 4), -1, dtype=np.int32)
    raw = np.zeros((P, 4, 8), dtype=np.float64)
    chol = np.zeros((P, 3), dtype=np.float64)
    for g in range(P):
        if radii[g] <= 0:
            continue
        a, b, c, _ = conic[g]
        det = a*c-b*b
        l11 = math.sqrt(c/det); l21 = -b/(det*l11)
        l22 = math.sqrt(max(a/det-l21*l21, 0))
        chol[g] = (l11, l21, l22)
        offsets = ((0, 0), (l11, l21), (-l11, -l21), (0, l22))
        for q, (dx, dy) in enumerate(offsets):
            x = min(W-1, max(0, math.floor(xy[g, 0]+dx+.5)))
            y = min(H-1, max(0, math.floor(xy[g, 1]+dy+.5)))
            p = y*W+x
            if p not in probes[g, :q]:
                probes[g, q] = p
    wanted = {int(p): i for i, p in enumerate(pixels.cpu().tolist())}
    ray_ids = np.full((len(wanted), 8), -1, dtype=np.int32)
    ray_raw = np.zeros((len(wanted), 8, 8), dtype=np.float64)
    masses = np.zeros((len(wanted), 3), dtype=np.float64)
    tiles_x = math.ceil(W/bx)
    for lo, hi in ranges:
        if np.any(np.diff(depth[ids[lo:hi]]) < 0):
            raise AssertionError("Pinned native tile list is not depth sorted")
    for y in range(H):
        for x in range(W):
            p = y*W+x
            lo, hi = ranges[(y//by)*tiles_x+x//bx]
            T = 1.; accepted = []
            for ordinal, g in enumerate(ids[lo:hi]):
                dx, dy = xy[g] - (x, y)
                a, b, c, opacity = conic[g]
                power = -.5*(a*dx*dx+c*dy*dy)-b*dx*dy
                if power > 0:
                    continue
                alpha = min(.99, opacity*math.exp(power))
                if alpha < 1/255:
                    continue
                l11, l21, l22 = chol[g]
                u = -dx/l11; v = (-dy-l21*u)/l22
                for q in range(4):
                    if probes[g, q] == p:
                        raw[g, q] = (alpha, T, alpha*T, *residual[:, y, x], u, v)
                accepted.append((int(g), ordinal, alpha, T, alpha*T, depth[g], u, v,
                                 radii[g]/max(W, H), ordinal/max(1, hi-lo)))
                T *= 1-alpha
            if p in wanted:
                n = wanted[p]
                selected = sorted(accepted, key=lambda a: (-a[4], a[1]))[:8]
                selected.sort(key=lambda a: a[1])
                for k, row in enumerate(selected):
                    ray_ids[n, k] = row[0]
                    ray_raw[n, k] = row[2:]
                masses[n] = (1-T, sum(row[4] for row in selected), len(accepted))
    return raw, probes, ray_ids, ray_raw, masses

def qualify(output):
    import diff_gaussian_rasterization_bp
    original = diff_gaussian_rasterization_bp._C
    mod, receipt = build_backend()
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    checks = []
    for kind in ("small", "truncation", "second_batch"):
        beat("RAW_QUALIFY " + kind)
        args = arguments(kind)
        packed, native = native_buffers(mod, args)
        P, R, W, H = packed[:4]
        saved = [x.clone() if isinstance(x, torch.Tensor) else x for x in packed]
        yy, xx = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
        residual = torch.stack((xx/(W-1), yy/(H-1), ((xx+yy)%11)/10)).float()
        pixels = torch.arange(H*W, device="cuda", dtype=torch.int32)
        raw, probes = source_samples(mod, packed, residual)
        ray_ids, ray_raw, mass = ray_samples(mod, packed, pixels)
        buffers = mod.fixture_buffers(*packed)
        expected = oracle([*buffers, packed[-1]], residual, pixels, W, H, mod.block_x, mod.block_y)
        raw_ref, probes_ref, ids_ref, ray_ref, mass_ref = expected
        if not np.array_equal(probes.cpu().numpy(), probes_ref):
            raise AssertionError("Independent integer footprint probe mismatch: " + kind)
        if not np.array_equal(ray_ids.cpu().numpy(), ids_ref):
            raise AssertionError("Independent contributor selection/order mismatch: " + kind)
        for label, got, ref in (("source", raw, raw_ref), ("ray", ray_raw, ray_ref), ("mass", mass, mass_ref)):
            if not np.allclose(got.cpu().numpy(), ref, rtol=8e-5, atol=4e-6):
                raise AssertionError(label + " analytic mismatch: " + kind)
        changed, changed_probes = source_samples(mod, packed, (residual + .1).clamp(0, 1))
        if not torch.equal(probes, changed_probes) or not torch.equal(raw[..., :3], changed[..., :3]) or not torch.equal(raw[..., 6:], changed[..., 6:]):
            raise AssertionError("RGB residual modified geometry/transmittance")
        repeated = ray_samples(mod, packed, pixels.flip(0))
        for a, b in zip((ray_ids, ray_raw, mass), repeated):
            if not torch.equal(a, b.flip(0)):
                raise AssertionError("Ray output depends on sample batch order")
        for a, b in zip(saved, packed):
            if isinstance(a, torch.Tensor) and not torch.equal(a, b):
                raise AssertionError("Native buffer modified by new export")
        old = original.rasterize_gaussians(*args)
        if R != old[0] or not torch.equal(native[1], old[1]) or not torch.equal(native[2], old[2]):
            raise AssertionError("Original native render/radii parity failed")
        if kind == "small":
            if bool((raw[[5, 6]] != 0).any()):
                raise AssertionError("Outside/subthreshold raw evidence was not masked")
            if not (raw[3, 0, 0] > 0 and 0 < raw[3, 0, 1] < 1e-4):
                raise AssertionError("Occluded source sample was discarded at native T cutoff")
        if kind == "truncation":
            center = ((H-1)//2)*W + (W-1)//2
            if not (mass[center, 2] == 12 and mass[center, 0] - mass[center, 1] > .01):
                raise AssertionError("Ray truncation fixture did not omit positive mass")
        if kind == "second_batch":
            tiles = math.ceil(W/mod.block_x)*math.ceil(H/mod.block_y)
            if not bool((packed[-1][:-1] > max(W, H)).all()) or R < 256*tiles+1:
                raise AssertionError("Fixture lacks a second native tile batch")
            if not (raw[-1, 0, 0] > 0 and raw[-1, 0, 1] == 0):
                raise AssertionError("Second-batch source footprint was lost or failed expected FP32 T underflow")
        checks.append({"fixture": kind, "primitives": P, "instances": R,
                       "source_max_abs_error": float(np.max(np.abs(raw.cpu().numpy()-raw_ref))),
                       "ray_max_abs_error": float(np.max(np.abs(ray_raw.cpu().numpy()-ray_ref))),
                       "mass_max_abs_error": float(np.max(np.abs(mass.cpu().numpy()-mass_ref)))})
    torch.cuda.synchronize()
    result = {"status": "qualified", "scope": "engineering only", "backend": receipt,
              "checks": checks, "native_rgb_exact": True, "native_buffers_unchanged": True,
              "residual_cannot_change_geometry": True, "ray_batch_order_invariant": True,
              "probe_mask_and_full_transmittance_qualified": True,
              "top_eight_mass_and_native_order_qualified": True,
              "seconds": time.monotonic()-tick, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    save_json(output, result)
    beat("RAW_EVIDENCE_QUALIFICATION_PASS")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    qualify(p.parse_args().output)
