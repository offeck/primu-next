"""Four paired, fixed-data HGB arms for exact full-footprint exposure."""
from pathlib import Path
import hashlib
import json
import os
import signal
import sys
import time
import numpy as np
import torch
import joblib
import PRIMU_regressor as ref
from primu_paired_eval import BASE, CAL, score
from footprint_backend import beat, save_json

STOP = False
def stop_request(signum, frame):
    global STOP
    STOP = True

def boundary(stage, state):
    save_json(stage / "occlusion_fit_progress.json", state)
    if STOP or (stage / "STOP").exists():
        raise SystemExit("Stopped at a completed evaluation boundary")

def extra_metrics(y, prediction):
    y = torch.as_tensor(y, device="cuda", dtype=torch.float64)
    prediction = torch.as_tensor(prediction, device="cuda", dtype=torch.float64)
    order = prediction.argsort(stable=True)
    truth = y.sort(stable=True).values
    fractions = torch.linspace(0, .999, 100, device="cuda", dtype=torch.float64)[:-1]
    n = ((1 - fractions) * len(y)).long().clamp_min(1)
    oracle_curve = truth.cumsum(0)[n - 1] / n / y.mean()
    predicted_curve = y[order].cumsum(0)[n - 1] / n / y.mean()
    residual = prediction - y
    bins = []
    for group in torch.tensor_split(order, 10):
        bins.append({"count": len(group),
                     "predicted_error": prediction[group].mean().item(),
                     "actual_error": y[group].mean().item()})
    return {
        "error_prediction_mae": residual.abs().mean().item(),
        "error_prediction_rmse": residual.square().mean().sqrt().item(),
        "sparsification_fractions": fractions.cpu().tolist(),
        "oracle_curve": oracle_curve.cpu().tolist(),
        "prediction_curve": predicted_curve.cpu().tolist(),
        "calibration_deciles": bins,
    }

def main(model_path):
    signal.signal(signal.SIGTERM, stop_request)
    stage, root = Path(os.environ["STAGE"]), Path(model_path)
    folder = root / "PRIMU/feature_maps_kappa8.00_sh4"
    manifest = json.loads((folder / "split_manifest.json").read_text())
    public = json.loads((root / "public_checkpoint.json").read_text())
    names, train = manifest["held_out"], manifest["train"]
    files = sorted((folder / "test").glob("*_kappa8.00_SH4.npz"))
    if (len(names), len(train), len(set(names) | set(train)), len(files)) != (39, 272, 311, 39):
        raise RuntimeError("Fixed Room roster differs")
    if [int(p.name[:5]) for p in files] != list(range(39)):
        raise RuntimeError("Fixed query ordering differs")
    if public["ply_sha256"] != "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201":
        raise RuntimeError("Checkpoint changed")
    context = [f"ablation_{f}_{i}" for f in ("valid", "angle", "visibility") for i in range(1, 9)]
    pool = BASE + context + ["ablation_pool_8"]
    arms = {
        "pool8": pool,
        "pool8_plus_log_d": pool + ["occlusion_log_d"],
        "pool8_plus_log_d_log_n": pool + ["occlusion_log_d", "occlusion_log_n"],
        "pool8_plus_log_d_exposure": pool + ["occlusion_log_d", "occlusion_exposure"],
    }
    models = stage / "occlusion_models"
    models.mkdir(exist_ok=False)
    results, rows_hashes, fitting = {}, {}, {}
    view_target_hashes = {}
    tstart = time.monotonic()
    for arm, features in arms.items():
        boundary(stage, {"phase": "fit", "arm": arm, "complete_arms": list(results)})
        beat("OCCLUSION_FIT " + arm)
        xx, yy = [], []
        fit_rows = []
        for j, i in enumerate(CAL):
            y, x, _ = ref.load_feature_maps([files[i]], features, "rgb")
            index = np.random.default_rng(20261214 + j).choice(len(y), size=40000, replace=False)
            xx.append(x[index])
            yy.append(y[index])
            fit_rows.append({"camera": names[i], "seed": 20261214 + j,
                             "count": len(index),
                             "row_sha256": hashlib.sha256(index.tobytes()).hexdigest()})
        fit_x, fit_y = np.concatenate(xx), np.concatenate(yy)
        label_pin = hashlib.sha256(fit_y.tobytes()).hexdigest()
        if rows_hashes and label_pin != next(iter(rows_hashes.values())):
            raise RuntimeError("Different fit labels across treatments")
        rows_hashes[arm] = label_pin
        tick = time.monotonic()
        model = ref.train_regressor(fit_y, fit_x, "hgbr")
        fitting[arm] = {"seconds": time.monotonic() - tick, "features": features,
                        "fit_rows": fit_rows, "label_sha256": label_pin,
                        "model_parameters": model.get_params()}
        # Final fitted heads are retained; feature arrays remain reproducible scratch.
        joblib.dump(model, models / (arm + ".joblib"), compress=3)
        del xx, yy, fit_x, fit_y
        rows = {}
        for i, path in enumerate(files):
            if i in CAL:
                continue
            boundary(stage, {"phase": "score", "arm": arm,
                             "completed_score_views": len(rows),
                             "complete_arms": list(results)})
            beat(f"OCCLUSION_SCORE {arm} {i}")
            y, x, _ = ref.load_feature_maps([path], features, "rgb")
            digest = hashlib.sha256(y.tobytes()).hexdigest()
            if names[i] in view_target_hashes and view_target_hashes[names[i]] != digest:
                raise RuntimeError("Target values changed across treatments")
            view_target_hashes[names[i]] = digest
            predictions = model.predict(x)
            row = score(y, predictions)
            row.update(extra_metrics(y, predictions))
            row["target_sha256"] = digest
            rows[names[i]] = row
        if len(rows) != 35:
            raise RuntimeError("Incomplete test camera coverage")
        results[arm] = rows
        save_json(stage / "occlusion_rolling_results.json",
                  {"complete": False, "per_camera": results, "fitting": fitting})
    means = {arm: sum(r["ause_common_mask"] for r in rows.values()) / 35
             for arm, rows in results.items()}
    for arm, rows in results.items():
        # Keep individual views as the paired evaluation unit.
        if set(rows) != set(results["pool8"]):
            raise RuntimeError("Paired camera membership differs")
    contrasts = {}
    for arm in list(arms)[1:]:
        delta = [results[arm][name]["ause_common_mask"] -
                 results["pool8"][name]["ause_common_mask"] for name in results["pool8"]]
        contrasts[arm] = {"mean_ause_delta_vs_pool8": sum(delta) / len(delta),
                          "views_lower_ause": sum(d < 0 for d in delta),
                          "views_higher_ause": sum(d > 0 for d in delta),
                          "camera_deltas": dict(zip(results["pool8"], delta))}
    output = {"complete": True, "scope": "exploratory Room RGB uncertainty; frozen reconstruction",
              "manifest": manifest, "calibration": [names[i] for i in CAL],
              "per_camera": results, "means": means, "fitting": fitting,
              "paired_contrasts": contrasts, "seconds": time.monotonic() - tstart,
              "comparison_warning": "Common-mask AUSE, not paper-table replication; no depth truth or reconstruction improvement claim"}
    boundary(stage, {"phase": "final_publication", "complete_arms": list(results)})
    save_json(stage / "occlusion_results.json", output)
    save_json(root / "paired_results.json", output)
    boundary(stage, {"phase": "complete", "complete_arms": list(results)})
    beat("FULL_FOOTPRINT_SCIENCE_COMPLETE")
    print(json.dumps(means), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
