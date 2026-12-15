"""Geometry-matched Room uncertainty-head development experiment.

This script never optimizes scene parameters or uses test labels in fitting.
Run after export_geometry.py inside the same independently reviewed GPU allocation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from geometry_core import (
    SCHEMA, PLY_SHA256, CAL, SEEDS, THRESHOLDS, TRAINING, MODES,
    Progress, StopRequested, atomic_json, canonical_digest, choose_edges, connected,
    file_digest, load_geometry, match_direction, relative_pose, require_cuda,
    validate_room, bilinear_coordinates,
)

# Reuse the frozen head and scoring definition, not the live job's entry point.
COURSE = Path(__file__).resolve().parents[2] / "primu_course_20261213"
sys.path.insert(0, str(COURSE))
from primu_room_eval import Head, unpack
from primu_paired_eval import BASE, score

CONTEXT = [f"ablation_{key}_{i}" for key in ("valid", "angle", "visibility") for i in range(1, 9)]
COLUMNS = BASE + CONTEXT + [f"ablation_slot8_{i}" for i in range(1, 9)]


def svreg(z, generator):
    directions = F.normalize(torch.randn(
        z.shape[1], TRAINING["projection_directions"],
        device=z.device, dtype=torch.float32, generator=generator), dim=0)
    spread = ((z.float() @ directions).var(dim=0, unbiased=False)
              + TRAINING["variance_epsilon"]).sqrt()
    return F.relu(1.0 - spread).square().mean()


def sigreg_ep(z, generator):
    """Epps-Pulley statistic, including N, on random unit projections.

    Exact quadrature/scaling choices are recorded, not inherited from the earlier
    [0,3] reduced implementation. The training coefficient is .05/N.
    """
    directions = F.normalize(torch.randn(
        z.shape[1], TRAINING["projection_directions"],
        device=z.device, dtype=torch.float32, generator=generator), dim=0)
    t = torch.linspace(-5., 5., 17, device=z.device, dtype=torch.float32)
    phase = (z.float() @ directions).unsqueeze(-1) * t
    normal_cf = torch.exp(-.5 * t.square())
    error = ((phase.cos().mean(0)-normal_cf).square()
             + phase.sin().mean(0).square()) * normal_cf
    return len(z) * torch.trapz(error, t, dim=-1).mean()


def slow_channels(a, b):
    """Only the fixed last two latent channels; both branches receive gradients."""
    a, b = a[:, -TRAINING["slow_dimensions"]:], b[:, -TRAINING["slow_dimensions"]:]
    trace = torch.cat((a, b)).var(dim=0, unbiased=False).sum()
    return (a-b).square().sum(1).mean() / (2 * trace.clamp_min(TRAINING["slow_variance_floor"]))


class PosePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 12))
        # Direct learned LayerScale-style gate, as in the primary equation.
        self.gate = nn.Parameter(torch.full((12,), TRAINING["gate_initial_value"]))

    def forward(self, latent, ordered_pose, gated):
        residual = self.net(torch.cat((latent, ordered_pose), dim=1))
        return latent + self.gate * residual if gated else residual


def gpu_loss_checks():
    generator = torch.Generator(device="cuda").manual_seed(7)
    a = (.1 * torch.randn(128, 12, device="cuda", generator=generator)).requires_grad_()
    b = (.1 * torch.randn(128, 12, device="cuda", generator=generator)).requires_grad_()
    x = svreg(a, torch.Generator(device="cuda").manual_seed(8))
    y = svreg(a * 100, torch.Generator(device="cuda").manual_seed(8))
    if not x > y or float(slow_channels(a, a)) != 0:
        raise RuntimeError("Variance-floor or identity slowness qualification failed")
    predictor = PosePredictor().cuda()
    pose = torch.randn(128, 12, device="cuda", generator=generator)
    prediction = predictor(a, pose, True)
    objective = F.mse_loss(prediction, b) + svreg(torch.cat((a, b)), generator)
    objective += slow_channels(a, b) + sigreg_ep(torch.cat((a, b)), generator) / 256
    objective.backward()
    for gradient in (a.grad, b.grad, predictor.gate.grad):
        if gradient is None or not torch.isfinite(gradient).all() or not gradient.abs().sum() > 0:
            raise RuntimeError("Both-branch/gate gradient qualification failed")
    # Slow loss must not touch the other ten channels.
    probe = a.detach().clone().requires_grad_()
    slow_channels(probe, b.detach()).backward()
    if probe.grad[:, :-2].abs().max() != 0:
        raise RuntimeError("Slowness leaked outside its fixed final two channels")
    return {"svreg_floor": True, "identity_slow_zero": True,
            "both_branches_have_gradients": True, "gate_has_gradient": True,
            "slow_only_last_two": True, "sigreg_quadrature": [-5, 5, 17],
            "sigreg_statistic_includes_sample_count": True}


def read_manifest(folder, root):
    folder, root = Path(folder), Path(root)
    manifest = json.loads((folder / "geometry_manifest.json").read_text())
    _, split, files = validate_room(root)
    if (manifest["schema"] != SCHEMA or manifest["status"] != "export_qualified"
            or manifest["thresholds"] != THRESHOLDS
            or manifest["threshold_digest"] != canonical_digest(THRESHOLDS)
            or manifest["split"] != split or manifest["ply_sha256"] != PLY_SHA256):
        raise RuntimeError("Geometry export identity or fixed threshold mismatch")
    entries = manifest["cameras"]
    if len(entries) != 39 or [entry["index"] for entry in entries] != list(range(39)):
        raise RuntimeError("Geometry camera ordering differs")
    for entry, name in zip(entries, split["held_out"]):
        expected_split = "calibration" if entry["index"] in CAL else "development_test"
        if entry["name"] != name or entry["split"] != expected_split:
            raise RuntimeError("Geometry camera names or split labels differ")
        path = folder / entry["file"]
        if path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
            raise RuntimeError("Exported geometry bytes changed")
    return manifest, split, files


def geometry_graph(folder, entries, calibration, out, progress):
    label = "calibration" if calibration else "development_test"
    candidates, pose_audit = choose_edges(entries, calibration)
    accepted, record = [], []
    chunks = {key: [] for key in ("a", "b", "uv_a", "uv_b", "pose", "edge")}
    for edge_index, candidate in enumerate(candidates):
        a, b = candidate["a"], candidate["b"]
        row = dict(candidate)
        progress.beat(f"GEOMETRY {label} edge {edge_index+1}/{len(candidates)}")
        if not candidate["pose_eligible"]:
            row.update(status="rejected_pose", directions=[])
            record.append(row)
            continue
        ga = load_geometry(folder, entries[a])
        gb = load_geometry(folder, entries[b])
        forward, backward = match_direction(ga, gb), match_direction(gb, ga)
        row["directions"] = [
            {key: value for key, value in direction.items() if not isinstance(value, torch.Tensor)}
            for direction in (forward, backward)
        ]
        minimum = THRESHOLDS["minimum_pairs_each_direction"]
        if min(forward["counts"]["accepted"], backward["counts"]["accepted"]) < minimum:
            row["status"] = "rejected_pair_count"
        else:
            row["status"] = "accepted"
            accepted.append((a, b))
            for source, target, source_g, target_g, matched in (
                    (a, b, ga, gb, forward), (b, a, gb, ga, backward)):
                n = len(matched["source_uv"])
                chunks["a"].append(torch.full((n,), source, device="cuda", dtype=torch.long))
                chunks["b"].append(torch.full((n,), target, device="cuda", dtype=torch.long))
                chunks["uv_a"].append(matched["source_uv"])
                chunks["uv_b"].append(matched["target_uv"])
                pose = relative_pose(source_g[1], target_g[1], candidate["depth_scale"])
                chunks["pose"].append(pose[None].expand(n, -1))
                chunks["edge"].append(torch.full((n,), edge_index, device="cuda", dtype=torch.long))
        record.append(row)
        del ga, gb, forward, backward
    nodes = list(CAL) if calibration else [i for i in range(39) if i not in CAL]
    covered = sorted({i for edge in accepted for i in edge})
    qualified = connected(nodes, accepted) if calibration else (
        len(covered) >= THRESHOLDS["minimum_test_cameras"])
    report = {
        "split": label, "qualified": qualified, "candidate_count": len(candidates),
        "pose_audit": pose_audit, "edges": record, "accepted_edges": accepted,
        "covered_cameras": covered, "requested_cameras": nodes,
        "minimum_pairs_each_direction": THRESHOLDS["minimum_pairs_each_direction"],
    }
    bank = {key: torch.cat(parts) for key, parts in chunks.items()} if chunks["a"] else None
    if bank is not None:
        report["retained_ordered_pairs"] = len(bank["a"])
        path = out / f"{label}_pairs.npz"
        with path.open("xb") as f:
            np.savez(f, **{key: tensor.cpu().numpy() for key, tensor in bank.items()})
        report["pair_file"] = path.name
        report["pair_sha256"] = file_digest(path)
    else:
        report["retained_ordered_pairs"] = 0
    atomic_json(out / f"{label}_geometry.json", report)
    return report, bank


def load_view(path):
    """GPU residual computation; preserve all raster rows, including zero errors."""
    with np.load(path, allow_pickle=False) as data:
        gt = torch.as_tensor(data["gt_rgb"], device="cuda", dtype=torch.float32)
        pred = torch.as_tensor(data["pred_rgb"], device="cuda", dtype=torch.float32)
        if gt.ndim != 3 or gt.shape[0] != 3 or pred.shape != gt.shape:
            raise RuntimeError("Expected unmasked CHW RGB label planes")
        y = (pred-gt).abs().mean(0)
        del gt, pred
        height, width = y.shape
        planes = []
        for name in COLUMNS:
            array = data[name]
            if array.shape != (height, width):
                raise RuntimeError("Feature raster shape differs from label raster")
            planes.append(torch.as_tensor(array, device="cuda", dtype=torch.float32))
        x = torch.stack(planes, dim=-1)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise RuntimeError("Nonfinite feature/label values; no selective pixel masking")
    return x, y


def sample_view(x, y, uv):
    idx, wt, valid = bilinear_coordinates(uv, x.shape[0], x.shape[1])
    if not valid.all():
        raise RuntimeError("Qualified pair contains invalid sampling coordinates")
    feature = (x.reshape(-1, len(COLUMNS))[idx] * wt[:, :, None]).sum(1)
    label = (y.flatten()[idx] * wt).sum(1) if y is not None else None
    return feature, label


def prepare_calibration(files, pair_bank, progress):
    common_x, common_y, row_identity = [], [], []
    n = len(pair_bank["a"])
    paired = {key: torch.full(shape, torch.nan, device="cuda") for key, shape in (
        ("xa", (n, len(COLUMNS))), ("xb", (n, len(COLUMNS))),
        ("ya", (n,)), ("yb", (n,)))}
    for j, view in enumerate(CAL):
        progress.beat(f"FIT INPUT clean calibration view {view}")
        x, y = load_view(files[view])
        if y.numel() < TRAINING["calibration_rows_each_view"]:
            raise RuntimeError("Not enough calibration pixels for the fixed row budget")
        # Match the original Room row selection exactly; this is small index metadata.
        indices = np.random.default_rng(20261214+j).choice(
            y.numel(), TRAINING["calibration_rows_each_view"], replace=False)
        row_identity.append({"view": view,
                             "sha256": __import__("hashlib").sha256(indices.tobytes()).hexdigest()})
        ix = torch.as_tensor(indices, device="cuda")
        common_x.append(x.reshape(-1, len(COLUMNS))[ix])
        common_y.append(y.flatten()[ix])
        for side in ("a", "b"):
            rows = (pair_bank[side] == view).nonzero().flatten()
            if len(rows):
                features, labels = sample_view(x, y, pair_bank["uv_"+side][rows])
                paired["x"+side][rows], paired["y"+side][rows] = features, labels
        del x, y
    if not all(torch.isfinite(value).all() for value in paired.values()):
        raise RuntimeError("Incomplete clean calibration endpoint assembly")
    common_x, common_y = torch.cat(common_x), torch.cat(common_y)
    base, _ = unpack(common_x, len(BASE))
    mu, sigma = base.mean(0), base.std(0).clamp_min(1e-6)
    y_mu, y_sigma = common_y.mean(), common_y.std().clamp_min(1e-6)
    return {"x": common_x, "y": common_y, **paired, "pose": pair_bank["pose"],
            "mu": mu, "sigma": sigma, "y_mu": y_mu, "y_sigma": y_sigma,
            "row_identity": row_identity}


def prepare_test_pair_features(files, bank, progress):
    """Test feature inputs only. No test RGB/error labels are loaded here."""
    n = len(bank["a"])
    output = {"xa": torch.full((n, len(COLUMNS)), torch.nan, device="cuda"),
              "xb": torch.full((n, len(COLUMNS)), torch.nan, device="cuda"),
              "pose": bank["pose"]}
    for view in sorted(set(bank["a"].cpu().tolist() + bank["b"].cpu().tolist())):
        if view in CAL:
            raise RuntimeError("Calibration/test pair split leakage")
        progress.beat(f"TEST PAIR feature-only input view {view}")
        with np.load(files[view], allow_pickle=False) as data:
            x = torch.stack([torch.as_tensor(data[name], device="cuda", dtype=torch.float32)
                             for name in COLUMNS], dim=-1)
        if not torch.isfinite(x).all():
            raise RuntimeError("Nonfinite test pair feature")
        for side in ("a", "b"):
            rows = (bank[side] == view).nonzero().flatten()
            if len(rows):
                output["x"+side][rows] = sample_view(x, None, bank["uv_"+side][rows])[0]
        del x
    if not all(torch.isfinite(value).all() for value in output.values()):
        raise RuntimeError("Incomplete test endpoint assembly")
    return output


def forward_head(model, x, data):
    base, raw = unpack(x, len(BASE))
    base = ((base-data["mu"])/data["sigma"]).clamp(-12, 12)
    return model(base, raw)


def save_torch(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def fit_mode(mode, seed, data, out, protocol, progress):
    torch.manual_seed(seed)
    model = Head(len(BASE), True).cuda()
    predictor = PosePredictor().cuda()
    parameters = list(model.parameters()) + list(predictor.parameters())
    if sum(p.numel() for p in parameters) > 200_000_000:
        raise RuntimeError("Active model parameter cap exceeded")
    optimizer = torch.optim.AdamW(parameters, lr=TRAINING["lr"],
                                 weight_decay=TRAINING["weight_decay"])
    row_rng = torch.Generator(device="cuda").manual_seed(seed+1000)
    pair_rng = torch.Generator(device="cuda").manual_seed(seed+3000)
    direction_rng = torch.Generator(device="cuda").manual_seed(seed+2000)
    started, next_step, history = time.monotonic(), 0, []
    final_path = out / f"{mode}_{seed}.pt"

    def checkpoint(complete=False):
        progress.phase = f"CHECKPOINT {mode} seed {seed} step {next_step}"
        payload = {
            "schema": SCHEMA, "mode": mode, "seed": seed, "complete": complete,
            "next_step": next_step, "protocol_digest": canonical_digest(protocol),
            "model": model.state_dict(), "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(),
            "row_rng": row_rng.get_state(), "pair_rng": pair_rng.get_state(),
            "direction_rng": direction_rng.get_state(),
            "normalization": {key: data[key] for key in ("mu", "sigma", "y_mu", "y_sigma")},
            "row_identity": data["row_identity"], "history": history,
        }
        save_torch(final_path if complete else out/"interrupted_training.pt", payload)

    progress.snapshot = checkpoint
    try:
        for step in range(TRAINING["steps"]):
            if step % 16 == 0:
                progress.beat(f"FIT {mode} seed {seed} step {step}/{TRAINING['steps']}")
            rows = torch.cat([
                torch.randint(TRAINING["calibration_rows_each_view"],
                              (TRAINING["supervised_batch_each_view"],),
                              device="cuda", generator=row_rng)
                + j*TRAINING["calibration_rows_each_view"] for j in range(len(CAL))])
            pair_rows = torch.randint(len(data["xa"]), (TRAINING["pair_batch"],),
                                      device="cuda", generator=pair_rng)
            optimizer.zero_grad(set_to_none=True)
            estimate, z = forward_head(model, data["x"][rows], data)
            ea, za = forward_head(model, data["xa"][pair_rows], data)
            eb, zb = forward_head(model, data["xb"][pair_rows], data)
            target = (data["y"][rows]-data["y_mu"])/data["y_sigma"]
            ta = (data["ya"][pair_rows]-data["y_mu"])/data["y_sigma"]
            tb = (data["yb"][pair_rows]-data["y_mu"])/data["y_sigma"]
            clean = F.mse_loss(estimate, target)
            endpoints = .5*(F.mse_loss(ea, ta)+F.mse_loss(eb, tb))
            loss = TRAINING["clean_row_weight"]*clean + TRAINING["clean_endpoint_weight"]*endpoints
            population = torch.cat((z, za, zb))
            regularizer, auxiliary, slow = loss.new_zeros(()), loss.new_zeros(()), loss.new_zeros(())
            if mode.startswith("svreg"):
                regularizer = svreg(population, direction_rng)
            elif mode == "sigreg_ep":
                # Paper EP statistic includes N. Divide its coefficient by this N
                # explicitly, so the declared .05 regularization scale stays fixed.
                regularizer = sigreg_ep(population, direction_rng)/len(population)
            loss = loss + TRAINING["regularizer_weight"]*regularizer
            if "_pair" in mode:
                predicted = za if mode == "svreg_pair_identity" else predictor(
                    za, data["pose"][pair_rows], "_gate" in mode)
                auxiliary = F.mse_loss(predicted, zb)  # intentionally no stop-gradient
                loss = loss + TRAINING["pair_weight"]*auxiliary
                if "_slow" in mode:
                    slow = slow_channels(za, zb)
                    loss = loss + TRAINING["slow_weight"]*slow
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite geometry-head objective")
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, TRAINING["gradient_norm_max"],
                                     error_if_nonfinite=True)
            optimizer.step()
            next_step = step+1
            if next_step % 64 == 0 or next_step == TRAINING["steps"]:
                history.append({
                    "step": next_step, "loss": float(loss.detach()),
                    "supervised_clean": float(clean.detach()),
                    "supervised_endpoints": float(endpoints.detach()),
                    "regularizer": float(regularizer.detach()),
                    "auxiliary": float(auxiliary.detach()), "slow": float(slow.detach()),
                    "latent_mean_std": float(population.detach().std(0).mean()),
                    "slow_variance_trace": float(
                        torch.cat((za, zb))[:, -2:].detach().var(0, unbiased=False).sum()),
                })
        checkpoint(complete=True)
    finally:
        progress.snapshot = None
    model.eval()
    predictor.eval()
    return model, predictor, {
        "mode": mode, "seed": seed, "steps": next_step, "history": history,
        "head_parameters": sum(p.numel() for p in model.parameters()),
        "predictor_parameters": sum(p.numel() for p in predictor.parameters()),
        "checkpoint": final_path.name, "checkpoint_sha256": file_digest(final_path),
        "elapsed_seconds": time.monotonic()-started,
        "gate": predictor.gate.detach().cpu().tolist() if "_gate" in mode else None,
    }


@torch.no_grad()
def pair_diagnostics(model, predictor, mode, pairs, data):
    count, copy_sum, predictor_sum, slow_sum = 0, 0., 0., 0.
    latent_sum = torch.zeros(12, device="cuda", dtype=torch.float64)
    latent_square_sum = torch.zeros_like(latent_sum)
    has_predictor = "_pair" in mode and mode != "svreg_pair_identity"
    for start in range(0, len(pairs["xa"]), 8192):
        a, b = pairs["xa"][start:start+8192], pairs["xb"][start:start+8192]
        _, za = forward_head(model, a, data)
        _, zb = forward_head(model, b, data)
        joined = torch.cat((za, zb)).double()
        latent_sum += joined.sum(0)
        latent_square_sum += joined.square().sum(0)
        copy_sum += float((za-zb).square().sum())
        slow_sum += float((za[:, -2:]-zb[:, -2:]).square().sum())
        if has_predictor:
            prediction = predictor(za, pairs["pose"][start:start+8192], "_gate" in mode)
            predictor_sum += float((prediction-zb).square().sum())
        count += len(a)
    if count == 0:
        raise RuntimeError("Qualified pair diagnostics unexpectedly have no pairs")
    variance = (latent_square_sum/(2*count)-(latent_sum/(2*count)).square()).clamp_min(0)
    copy_mse = copy_sum/(12*count)
    predicted_mse = predictor_sum/(12*count) if has_predictor else (
        copy_mse if mode == "svreg_pair_identity" else None)
    return {
        "ordered_pairs": count, "identity_copy_mse": copy_mse,
        "trained_predictor_mse": predicted_mse,
        "predictor_over_copy": predicted_mse/copy_mse if predicted_mse is not None and copy_mse > 0 else None,
        "latent_std": variance.sqrt().cpu().tolist(),
        "normalized_slow_difference": slow_sum/count/(2*max(float(variance[-2:].sum()), 1e-3)),
    }


def run(args):
    require_cuda()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    progress = Progress(out)
    start = time.monotonic()
    try:
        progress.beat("GEOMETRY verify frozen export and split")
        manifest, split, files = read_manifest(args.geometry, args.model)
        geometry_sha = file_digest(Path(args.geometry)/"geometry_manifest.json")
        protocol = {
            "schema": SCHEMA, "status": "preregistered_before_geometry_scoring",
            "interpretation": "Reused Room development experiment, not fresh confirmatory evidence.",
            "thresholds": THRESHOLDS, "training": TRAINING, "modes": list(MODES),
            "seeds": list(SEEDS), "calibration_indices": list(CAL),
            "test_indices": [i for i in range(39) if i not in CAL],
            "columns": COLUMNS, "geometry_manifest_sha256": geometry_sha,
            "relative_baseline_definition": "camera-center separation / smaller valid median camera-z",
            "relative_pose_definition": "W2C_target @ inverse(W2C_source); translation / pair depth scale",
            "supervision": "Same sampled clean calibration rows and both clean matched endpoints in every mode.",
            "endpoint_label": "Bilinear sample of the endpoint camera's own absolute RGB error image.",
            "regularizer_population": "Same clean common rows and both clean endpoints; no detached latent targets.",
            "loss_scaling": "0.5 common supervision + 0.5 endpoint supervision + 0.05 regularizer + 0.1 pair + 0.05 slow as applicable",
            "sigreg": {"integration": [-5, 5], "points": 17,
                       "slices": TRAINING["projection_directions"],
                       "statistic_multiplied_by_N": True, "coefficient": "0.05 / N"},
            "slow_channels": "fixed last 2 of 12; variance denominator floor 1e-3",
            "gate": "direct learned per-channel scalar initialized 0.1, unconstrained",
            "source_hashes": {p.name: file_digest(p) for p in (
                Path(__file__), Path(__file__).with_name("geometry_core.py"),
                COURSE/"primu_room_eval.py", COURSE/"primu_paired_eval.py")},
        }
        atomic_json(out/"protocol.json", protocol)
        progress.beat("GEOMETRY CUDA objective/gradient qualification")
        loss_checks = gpu_loss_checks()
        cal_report, cal_bank = geometry_graph(
            args.geometry, manifest["cameras"], True, out, progress)
        test_report, test_bank = geometry_graph(
            args.geometry, manifest["cameras"], False, out, progress)
        qualification = {
            "schema": SCHEMA, "qualified": cal_report["qualified"] and test_report["qualified"],
            "loss_checks": loss_checks,
            "calibration_connected": cal_report["qualified"],
            "covered_test_cameras": test_report["covered_cameras"],
            "minimum_test_cameras": THRESHOLDS["minimum_test_cameras"],
            "geometry_manifest_sha256": geometry_sha,
            "protocol_sha256": file_digest(out/"protocol.json"),
        }
        atomic_json(out/"qualification.json", qualification)
        if not qualification["qualified"]:
            atomic_json(out/"results.json", {
                "schema": SCHEMA, "status": "unqualified_geometry",
                "qualification": qualification, "trained_arms": [], "per_camera": {},
                "interpretation": "No threshold relaxation, no same-pixel masking substitution, no training result.",
            })
            progress.beat("GEOMETRY UNQUALIFIED; no fits or claims of correspondence benefit")
            return 3
        data = prepare_calibration(files, cal_bank, progress)
        atomic_json(out/"calibration_rows.json", {
            "common_rows": len(data["x"]), "per_view": data["row_identity"],
            "ordered_pairs": len(data["xa"]), "clean_endpoints": 2*len(data["xa"]),
            "calibration_pair_sha256": cal_report["pair_sha256"],
        })
        test_pairs = None
        results, diagnostics, fits = {}, {}, {}
        def rolling(status):
            atomic_json(out/"rolling_results.json", {
                "schema": SCHEMA, "status": status, "per_camera": results,
                "diagnostics": diagnostics, "fits": fits, "qualification": qualification,
            })
        tests = [i for i in range(39) if i not in CAL]
        for seed in SEEDS:
            models = {}
            for mode in MODES:
                model, predictor, fit = fit_mode(mode, seed, data, out, protocol, progress)
                key = f"{mode}_{seed}"
                fits[key] = fit
                models[key] = (model, predictor, mode)
                progress.beat(f"CALIBRATION latent diagnostics {key}")
                diagnostics[key] = {"calibration": pair_diagnostics(
                    model, predictor, mode, data, data)}
                rolling("training_and_evaluation")
            if test_pairs is None:
                test_pairs = prepare_test_pair_features(files, test_bank, progress)
            for key, (model, predictor, mode) in models.items():
                progress.beat(f"TEST latent diagnostics {key}")
                diagnostics[key]["development_test"] = pair_diagnostics(
                    model, predictor, mode, test_pairs, data)
            local = {key: {} for key in models}
            for view in tests:
                progress.beat(f"CLEAN SCORE seed {seed} view {view} / all 35 views")
                x, y = load_view(files[view])
                flattened, label = x.reshape(-1, len(COLUMNS)), y.flatten()
                with torch.no_grad():
                    for key, (model, _, _) in models.items():
                        pieces = []
                        for lo in range(0, len(flattened), 65536):
                            prediction, _ = forward_head(model, flattened[lo:lo+65536], data)
                            pieces.append(prediction*data["y_sigma"]+data["y_mu"])
                        prediction = torch.cat(pieces)
                        values = score(label, prediction)
                        values.update(
                            absolute_error_prediction_mae=float((prediction-label).abs().mean()),
                            absolute_error_prediction_rmse=float((prediction-label).square().mean().sqrt()),
                            negative_prediction_fraction=float((prediction < 0).float().mean()),
                            geometry_pair_covered=view in test_report["covered_cameras"],
                        )
                        local[key][split["held_out"][view]] = values
                del x, y, flattened, label, prediction, pieces
            if any(len(rows) != 35 for rows in local.values()):
                raise RuntimeError("Clean AUSE must cover all 35 fixed views")
            results.update(local)
            rolling("training_and_evaluation")
            del models
        means = {
            key: sum(row["ause_common_mask"] for row in rows.values())/35
            for key, rows in results.items()
        }
        final = {
            "schema": SCHEMA, "status": "completed", "protocol": protocol,
            "qualification": qualification, "means": means, "per_camera": results,
            "diagnostics": diagnostics, "fits": fits,
            "interpretation": "Static multiview regularization of a frozen-scene error head. No world-model, temporal, depth-truth or improved-RGB-reconstruction claim.",
            "limits": [
                "Room evaluation views were used in earlier development; this is not fresh confirmation.",
                "Matches are derived from frozen rendered expected depth, not ground-truth geometry.",
                "Clean all-view AUSE is independent of test-pair camera coverage.",
                "New common supervision includes the same clean endpoints for every arm; compare within this suite.",
                "Final checkpoint tensors permit explicit reviewed recovery; no automatic continuation implemented.",
            ],
            "runtime": {"device": torch.cuda.get_device_name(0),
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                        "elapsed_seconds": time.monotonic()-start},
        }
        atomic_json(out/"results.json", final)
        rolling("completed")
        progress.beat("GEOMETRY suite completed; results await independent result review")
        return 0
    except StopRequested:
        raise
    except Exception as exc:
        atomic_json(out/"failure.json", {
            "schema": SCHEMA, "status": "failed", "error": str(exc), "phase": progress.phase})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Frozen Room model and feature directory")
    parser.add_argument("--geometry", required=True, help="Qualified geometry export directory")
    parser.add_argument("--output", required=True, help="New bounded output directory")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StopRequested:
        sys.exit(75)
