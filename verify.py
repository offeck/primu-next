"""Rebuild the reported tables from per-camera metrics using Python 3.9+."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
PRIMARY = ("sh4", "on", "on_mean", "both_means")
SIZES = dict(zip(PRIMARY + ("off", "off_mean", "both", "pool", "on_mean_max"),
                 [13, 45, 46, 63, 45, 46, 61, 38, 47]))
METRICS = ("ause", "ause_all_pixels", "pearson")


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def close(x, y, detail):
    check(abs(x - y) < 1e-8, (detail, x, y))


def read(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, header, rows, rebuild):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header.split())
    for row in rows:
        writer.writerow([f"{v:.8f}" if isinstance(v, float) else v for v in row])
    dst = ROOT / path
    if rebuild:
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_text(out.getvalue())
    else:
        check(dst.read_text() == out.getvalue(), f"Table differs: {path}")


def benchmark(rebuild):
    protocol = json.loads((ROOT / "data/protocol.json").read_text())
    scenes = protocol["scenes"]
    check(len(scenes) == 9, "Scene count")
    for name, size in SIZES.items():
        fields = protocol["features"][name]
        check(len(fields) == len(set(fields)) == size, name)
        check(fields[:13] == protocol["features"]["sh4"], name)
        check(not {"gt_rgb", "pred_rgb"}.intersection(fields), name)
    rows = read("data/benchmark.csv")
    scores, counts = defaultdict(dict), {}
    for r in rows:
        s, n, i, v = r["scene"], r["method"], int(r["fold"]), r["camera"]
        k = s, n, i
        check(0 <= i < 4 and r["calibration"] == scenes[s]["held_out"][i], k)
        check(v not in scores[k] and r["calibration"] != v, (k, v))
        size = int(r["pixels"]), int(r["retained"])
        check(0 < size[1] <= size[0] and counts.setdefault((s, i, v), size) == size, k)
        scores[k][v] = tuple(float(r[t]) for t in METRICS)
        check(all(map(math.isfinite, scores[k][v])), k)
    folds, by_scene, results = [], [], {}
    for s, meta in sorted(scenes.items()):
        held = meta["held_out"]
        roster = held + meta["train"]
        check(len(set(roster)) == len(roster), s)
        names = list(SIZES) if s == "room" else PRIMARY
        check(set(meta["means"]) == set(names), s)
        for n in names:
            vals = []
            for i in range(4):
                obs = scores.pop((s, n, i))
                check(set(obs) == set(held) - {held[i]}, (s, n, i))
                vals.append(tuple(map(mean, zip(*obs.values()))))
                folds.append([s, n, i, held[i], len(obs), *vals[-1]])
            avg = tuple(map(mean, zip(*vals)))
            close(avg[0], meta["means"][n], (s, n))
            results[s, n] = avg
            by_scene.append([s, n, SIZES[n], *avg])
    check(not scores, "Unexpected benchmark data")
    table("results/folds.csv", "scene method fold calibration test_views " + " ".join(METRICS), folds, rebuild)
    header = "method maps " + " ".join(METRICS)
    table("results/scenes.csv", "scene " + header, by_scene, rebuild)
    summary = []
    for n in PRIMARY:
        avg = tuple(map(mean, zip(*(results[s, n] for s in scenes))))
        wins = sum(results[s, n][0] < results[s, "sh4"][0] for s in scenes)
        gain = 100 * (1 - avg[0] / (summary[0][2] if summary else avg[0]))
        summary.append([n, SIZES[n], *avg, gain, wins])
        print(f"{n:12} {avg[0]:.6f} AUSE   {avg[2]:.6f} Pearson   {gain:5.2f}% reduction")
    table("results/overall.csv", header + " ause_reduction_pct scenes_better_than_sh4", summary, rebuild)
    print(f"Verified {len(rows):,} benchmark scores across {len(scenes)} scenes.")


def exploratory(rebuild):
    saved = json.loads((ROOT / "exploratory/reported.json").read_text())
    rows = read("exploratory/cameras.csv")
    groups, paired = defaultdict(dict), defaultdict(list)
    for r in rows:
        s, n, v = r["study"], r["variant"], r["camera"]
        check(v not in groups[s, n], (s, n, v))
        groups[s, n][v] = r
    summary = []
    for (s, n), group in sorted(groups.items()):
        ref = saved[s]["means"]
        def average(field):
            vals = [float(r[field]) for r in group.values() if r[field]]
            if not vals:
                return ""
            check(len(vals) == len(group) and all(map(math.isfinite, vals)), (s, n, field))
            if s == "multiscene_r3":
                return mean(mean(float(r[field]) for v, r in group.items() if v.startswith(t + "/"))
                            for t in ("bonsai", "stump"))
            return mean(vals)
        metrics = [average(t) for t in ("ause_all_pixels", "pearson", "psnr", "ssim", "rgb_mae")]
        if s == "raw_r2":
            paired[s, n.split("__seed")[0]].append(metrics[0])
        elif s.startswith("refine_") or s == "acquisition_r2":
            if s == "acquisition_r2":
                policy, count = n.rsplit("_", 1)
                ref = ref[policy][count]
            for field, a in zip(("ause_common_mask","pearson","psnr","ssim","mean_rgb_abs_error"), metrics):
                if field in ref:
                    close(a, ref[field], (s, n, field))
        else:
            close(metrics[0], ref[n], (s, n))
        summary.append([s, n, len(group), *metrics])
    for (s, n), vals in paired.items():
        close(mean(vals), saved[s]["means"][n], (s,n))
    check(len(rows) == 12635 and {s for s,n in groups} == set(saved), "Study coverage")
    table("exploratory/summary.csv", "study variant camera_records ause_all_pixels pearson psnr ssim rgb_mae", summary, rebuild)
    print(f"Verified {len(rows):,} exploratory scores across {len(saved)} studies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rewrite the four derived CSV tables")
    args = parser.parse_args()
    benchmark(args.rebuild)
    exploratory(args.rebuild)
