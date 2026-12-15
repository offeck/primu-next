"""Scheduled CUDA qualification of full-footprint exposure, before scene extraction."""
from pathlib import Path
import argparse
import math
import time
import numpy as np
import torch
from footprint_backend import build_backend, extract, beat, save_json

def fixture_args():
    from utils.graphics_utils import getProjectionMatrix
    xyz = torch.tensor([
        [0., 0., 2.], [0., 0., 3.], [0., 0., 4.], [0., 0., 5.],
        [-1.7, -.9, 2.1], [1e4, 0., 2.], [.3, .5, 2.6],
    ], device="cuda", dtype=torch.float32)
    alpha = torch.tensor([.90, .91, .99, .50, .60, .80, .003],
                         device="cuda", dtype=torch.float32)[:, None]
    scale = xyz[:, 2:3] * torch.tensor([[.20, .20, .02]], device="cuda")
    rotation = torch.zeros((len(xyz), 4), device="cuda")
    rotation[:, 0] = 1
    view = torch.eye(4, device="cuda")
    projection = getProjectionMatrix(.01, 100., math.pi / 2, math.pi / 2).T.contiguous().cuda()
    empty = torch.empty(0, device="cuda", dtype=torch.float32)
    return (
        torch.zeros(3, device="cuda"), xyz, torch.ones_like(xyz), alpha,
        scale, rotation, 1., empty, view, projection, 1., 1.,
        29, 33, empty, 0, torch.zeros(3, device="cuda"), False, False,
    )

def native_bp_args(args):
    return (
        torch.ones((args[12], args[13]), device="cuda"),
        args[1], args[3], args[4], args[5], args[2], args[6], args[7],
        args[8], args[9], args[10], args[11], args[12], args[13],
        args[14], args[15], args[16], args[17], args[18],
    )

def oracle(buffers, P, H, W, block_x, block_y, legacy=False):
    """Independent float64 scalar traversal of actual native bins/conics."""
    xy, conic, depths, ranges, ids = [x.detach().cpu().numpy() for x in buffers]
    xy, conic = xy.astype(np.float64), conic.astype(np.float64)
    totals = np.zeros((P, 2), dtype=np.float64)
    trans = np.ones((H, W), dtype=np.float64)
    center_trace = []
    bx = (W + block_x - 1) // block_x
    for y in range(H):
        for x in range(W):
            tile = (y // block_y) * bx + (x // block_x)
            lo, hi = ranges[tile]
            zprevious = -np.inf
            T = 1.
            for k in ids[lo:hi]:
                if depths[k] < zprevious:
                    raise AssertionError("Native depth order violated")
                zprevious = depths[k]
                delta = xy[k] - (x, y)
                c = conic[k]
                power = -.5 * (c[0] * delta[0]**2 + c[2] * delta[1]**2) - c[1] * delta[0] * delta[1]
                if power > 0:
                    continue
                alpha = min(.99, c[3] * math.exp(power))
                if alpha < 1 / 255:
                    continue
                post = T * (1 - alpha)
                if legacy and post < 1e-4:
                    break
                totals[k, 0] += alpha
                totals[k, 1] += alpha * T
                if x == (W - 1) // 2 and y == (H - 1) // 2:
                    center_trace.append({"primitive": int(k), "alpha": alpha,
                                         "T_before": T, "contribution": alpha * T})
                T = post
            trans[y, x] = T
    return totals, trans, center_trace

def qualify(output):
    import diff_gaussian_rasterization_bp
    original = diff_gaussian_rasterization_bp._C
    backend, backend_receipt = build_backend()
    torch.cuda.reset_peak_memory_stats()
    args = fixture_args()
    saved_inputs = [x.clone() if isinstance(x, torch.Tensor) else x for x in args]
    started = time.monotonic()
    totals, trans, native = extract(backend, args, return_buffers=True)
    P, H, W = args[1].shape[0], args[12], args[13]
    R, native_rgb, radii, geometry, binning, image = native
    buffers = backend.fixture_buffers(P, R, W, H, geometry, binning, image)
    expected, expected_T, trace = oracle(buffers, P, H, W, backend.block_x, backend.block_y)
    legacy, _, legacy_trace = oracle(buffers, P, H, W, backend.block_x, backend.block_y, legacy=True)
    got = totals.cpu().numpy().astype(np.float64)
    got_T = trans.cpu().numpy().astype(np.float64)
    if not np.allclose(got, expected, rtol=5e-5, atol=3e-5):
        raise AssertionError("Full-footprint CUDA/float64 oracle mismatch")
    if not np.allclose(got_T, expected_T, rtol=3e-5, atol=3e-7):
        raise AssertionError("Full-footprint transmittance mismatch")
    mass = got[:, 1].sum()
    pixel_mass = (1 - got_T).sum()
    if not np.isclose(mass, pixel_mass, rtol=1e-4, atol=3e-4):
        raise AssertionError("Full-footprint alpha conservation failed")

    old_native = original.rasterize_gaussians(*args)
    if R != old_native[0] or not torch.equal(radii, old_native[2]) or not torch.equal(native_rgb, old_native[1]):
        raise AssertionError("Unchanged native RGB/geometry path differs")
    old_bp, old_radii = original.backproject_to_gaussians(*native_bp_args(args))
    new_bp, new_radii = backend.backproject_to_gaussians(*native_bp_args(args))
    if not torch.equal(old_radii, new_radii) or not torch.allclose(old_bp, new_bp, atol=3e-5, rtol=5e-5):
        raise AssertionError("Unchanged native backprojection path differs")
    if not np.allclose(old_bp[:, 2].cpu().numpy(), legacy[:, 1], atol=3e-5, rtol=5e-5):
        raise AssertionError("Legacy cutoff reference mismatch")
    for before, after in zip(saved_inputs, args):
        if isinstance(before, torch.Tensor) and not torch.equal(before, after):
            raise AssertionError("Input tensor was modified")

    # The third foreground Gaussian crosses the legacy transmittance cutoff.
    # Our fourth Gaussian keeps a positive denominator and a tiny contribution.
    rear = next(x for x in trace if x["primitive"] == 3)
    if not (0 < rear["T_before"] < 1e-4):
        raise AssertionError("Fixture did not exercise a fully hidden rear center")
    if any(x["primitive"] in (2, 3) for x in legacy_trace):
        raise AssertionError("Legacy fixture failed to terminate before the trigger")
    # Out-of-image native tile culling and the alpha cutoff both remain in force.
    if not np.array_equal(got[[5, 6]], np.zeros((2, 2))):
        raise AssertionError("Outside/subthreshold Gaussian gained a footprint")
    exposed = got[:, 1] / np.maximum(got[:, 0], np.finfo(float).tiny)
    if np.any(exposed < 0) or np.any(exposed > 1 + 1e-4):
        raise AssertionError("Exposure range failed")

    unblocked_args = list(args)
    unblocked_args[3] = args[3].clone()
    unblocked_args[3][:3] = 0.
    unblocked = extract(backend, tuple(unblocked_args)).cpu().numpy()
    if not np.isclose(unblocked[3, 0], got[3, 0], rtol=5e-5, atol=3e-5):
        raise AssertionError("Potential footprint changed with foreground opacity")
    if not unblocked[3, 1] > got[3, 1]:
        raise AssertionError("Removing blockers failed to improve exposure")

    # A second fixture obscures the rear primitive's ENTIRE accepted footprint,
    # This four-primitive check covers per-pixel termination within one tile batch.
    hidden_args = list(args)
    for position in (1, 2, 3, 4, 5):
        hidden_args[position] = args[position][:4].clone().contiguous()
    hidden_args[3][:3] = .99
    hidden_args[4][:3, :2] = 8 * hidden_args[1][:3, 2:3]
    hidden_args[4][3, :2] = .02 * hidden_args[1][3, 2]
    hidden_totals, hidden_trans, hidden_native = extract(backend, tuple(hidden_args), return_buffers=True)
    hr, _, _, hg, hb, hi = hidden_native
    hidden_buffers = backend.fixture_buffers(4, hr, W, H, hg, hb, hi)
    hidden_reference, _, _ = oracle(hidden_buffers, 4, H, W, backend.block_x, backend.block_y)
    if not np.allclose(hidden_totals.cpu().numpy(), hidden_reference, rtol=5e-5, atol=3e-5):
        raise AssertionError("Entirely obscured footprint oracle mismatch")
    hidden_legacy, _ = original.backproject_to_gaussians(*native_bp_args(tuple(hidden_args)))
    hidden_D, hidden_N = hidden_totals[3].cpu().tolist()
    hidden_exposure = hidden_N / hidden_D if hidden_D > 0 else float("nan")
    if not np.isclose(hidden_N, hidden_reference[3, 1], rtol=1e-4, atol=1e-10):
        raise AssertionError("Tiny fully occluded numerator failed relative-accuracy check")
    if not (hidden_D > 0 and 0 < hidden_exposure < 1e-4 and torch.equal(hidden_legacy[3], torch.zeros_like(hidden_legacy[3]))):
        raise AssertionError("Fully occluded rear Gaussian fixture failed")

    # A singleton fixture has N == D on every active pixel.
    single_args = list(args)
    for position in (1, 2, 3, 4, 5):
        single_args[position] = args[position][3:4].contiguous()
    single = extract(backend, tuple(single_args)).cpu().numpy()
    if not np.allclose(single[:, 0], single[:, 1], rtol=5e-5, atol=3e-5):
        raise AssertionError("Unobstructed singleton N != D")
    # All 256 wide foreground primitives cover every tile. The rear footprint
    # therefore occurs in batch two, after every legacy pixel has terminated.
    # Its exact numerator may underflow to zero; its denominator must survive.
    wide_count = backend.block_x * backend.block_y
    batch_args = list(args)
    batch_xyz = torch.zeros((wide_count + 1, 3), device="cuda")
    batch_xyz[:wide_count, 2] = torch.linspace(2., 4., wide_count, device="cuda")
    batch_xyz[-1, 2] = args[1][3, 2]
    batch_args[1] = batch_xyz
    batch_args[2] = torch.ones_like(batch_xyz)
    batch_args[3] = torch.full((wide_count + 1, 1), .99, device="cuda")
    batch_args[3][-1] = args[3][3]
    batch_args[4] = batch_xyz[:, 2:3] * torch.tensor([[8., 8., .02]], device="cuda")
    batch_args[4][-1] = args[4][3]
    batch_args[5] = torch.zeros((wide_count + 1, 4), device="cuda")
    batch_args[5][:, 0] = 1.
    batch_totals, _, batch_native = extract(backend, tuple(batch_args), return_buffers=True)
    batch_R, _, batch_radii, _, _, _ = batch_native
    single_native = backend.rasterize_gaussians(*tuple(single_args))
    tiles = math.ceil(W / backend.block_x) * math.ceil(H / backend.block_y)
    if not bool((batch_radii[:wide_count] > max(W, H)).all()) or batch_R != wide_count * tiles + single_native[0]:
        raise AssertionError("Second-batch fixture did not put all foreground primitives in every tile")
    batch_legacy, _ = original.backproject_to_gaussians(*native_bp_args(tuple(batch_args)))
    batch_D, batch_N = batch_totals[-1].cpu().tolist()
    if not (batch_D > 0 and 0 <= batch_N <= batch_D):
        raise AssertionError("Second-batch rear footprint lost its potential mass")
    if not np.isclose(batch_D, single[0, 0], rtol=5e-5, atol=3e-5):
        raise AssertionError("Second-batch rear denominator differs from unobstructed reference")
    if not torch.equal(batch_legacy[-1], torch.zeros_like(batch_legacy[-1])):
        raise AssertionError("Second-batch legacy rear was not fully terminated")
    torch.cuda.synchronize()
    receipt = {
        "status": "qualified",
        "scope": "engineering only; no scene result",
        "backend": backend_receipt,
        "oracle": "independent CPU float64 traversal on scheduled GPU node only",
        "max_total_abs_error": float(np.max(np.abs(got - expected))),
        "max_trans_abs_error": float(np.max(np.abs(got_T - expected_T))),
        "mass_conservation_abs_error": abs(mass - pixel_mass),
        "native_rgb_exact": True,
        "native_backprojection_tolerance": {"rtol": 5e-5, "atol": 3e-5},
        "outside_and_subthreshold_zero": True,
        "denominator_invariant_to_foreground": True,
        "unobstructed_N_equals_D": True,
        "occluded_rear_center": rear,
        "fully_occluded_primitive_exposure": hidden_exposure,
        "fully_occluded_primitive_denominator": hidden_D,
        "legacy_fully_occluded_stats_all_zero": True,
        "second_tile_batch": {"foreground_primitives": wide_count,
                              "native_instances": batch_R, "image_tiles": tiles,
                              "rear_D": batch_D, "rear_N": batch_N,
                              "D_matches_unobstructed": True,
                              "legacy_rear_stats_all_zero": True,
                              "numerator_underflow_allowed": True},
        "fixture_seconds": time.monotonic() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "upstream_inputs_unchanged": True,
    }
    save_json(output, receipt)
    beat("FULL_FOOTPRINT_QUALIFICATION_PASS")
    return receipt

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    qualify(args.output)
