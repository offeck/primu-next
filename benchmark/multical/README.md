# Does joint calibration help the eight-view extension?

The LF Africa pilot compares PRIMU* (13 maps), pooled residuals (38), separate slots (45) and both opacity conventions with means (63). The four held-out cameras never contribute to reconstruction or the slot cache. Each fitted regressor sees the concatenated pixels from one, two or three of these cameras. Score every remaining camera separately. Average repeated scores per camera before averaging cameras.

| Calibration images | Distinct fits per model and target | Scored views per fit |
|---|---:|---:|
| 1 | 4 | 3 |
| 2 | 6 | 2 |
| 3 | 4 | 1 |

The complete pilot has 112 fits and 224 camera scores. These predictions share cameras. Treat Africa as a single scene. Additional images also change the number of labeled pixels. A fixed-size label budget would be a separate control.

RGB targets are per-pixel mean absolute color errors. Depth targets are absolute errors between the rendered depth and the reference depth, excluding nonpositive or nonfinite reference depths. Both use the same rendered input features, with separate regressors. Check the recreated COLMAP inputs, depth scale and pixel alignment before interpreting the depth scores. No object masks or Gaussian Grouping reconstruction are included.

For context, [PRIMU Table 3](https://arxiv.org/html/2508.02443v2) reports LF full-view depth error Pearson 0.739 for single-view PRIMU* and 0.788 for multi-view PRIMU*. The paper labels this comparison m-view. We evaluate all feasible nonempty proper subsets. This pilot does not reproduce the full scene separation study.

## Africa results

Each cell gives AUSE ↓ / Pearson ↑. This pilot used a fresh reconstruction, separate from the [compact comparison](../compact/README.md). Its 38- and 45-map inputs include extra context. They are different from the compact 14- and 21-map models.

| Target | Calibration images | PRIMU* (13) | Pooled (38) | Separate (45) | Both + means (63) |
|---|---:|---:|---:|---:|---:|
| RGB | 1 | 0.30085 / 0.39903 | 0.21325 / 0.57161 | 0.18561 / 0.71191 | 0.18661 / 0.71499 |
| RGB | 2 | 0.25743 / 0.46974 | 0.18934 / 0.60704 | 0.17138 / 0.72966 | 0.17193 / 0.73215 |
| RGB | 3 | 0.24416 / 0.50028 | 0.17468 / 0.64282 | 0.16557 / 0.74475 | 0.16342 / 0.74360 |
| Depth | 1 | 0.19309 / 0.68515 | 0.20117 / 0.68516 | 0.19980 / 0.68438 | 0.20287 / 0.68508 |
| Depth | 2 | 0.15464 / 0.75527 | 0.16398 / 0.75474 | 0.16310 / 0.74329 | 0.16164 / 0.74271 |
| Depth | 3 | 0.14105 / 0.78556 | 0.13899 / 0.78816 | 0.13595 / 0.78795 | 0.13711 / 0.78433 |

For RGB, three calibration images lowered AUSE for every model relative to one image. For depth, the same change raised baseline Pearson from 0.68515 to 0.78556. With three images the pooled and separate models reached 0.78816 and 0.78795. Their difference is only 0.00021. The 45-map model had the lowest three-image depth AUSE (0.13595), but the baseline ranked depth errors better with one or two calibration images.

Depth remains provisional pending scale and alignment checks. This is one scene with four cameras reused across splits. More calibration images also supply more pixels. The three-image correlations cannot be compared directly to the paper's LF aggregate.

[All metrics](../../results/africa_multical.csv) · [112 fits](../../data/multical_folds.csv) · [Source digests](../../data/compact_multical_sources.csv)

We verified the job and source binding, result checksums, all 14 nonempty proper calibration subsets, separation of calibration and scoring views, label hashes, pixel counts and matching model settings. We recomputed means from 224 saved camera scores. The fold file lists zero-based calibration indices joined by a plus sign. For each calibration size every camera is scored equally often, so averaging the per-fit means recovers the per-camera aggregate. Pixel predictions are excluded.

## Reproduction

Use the external setup from [the benchmark instructions](../README.md) with pycolmap 3.12.6 installed. In the fresh working directory, after patching the private upstream copy, run

```bash
mkdir "$WORK/multical"
cp "$B/external/external.py" "$B/external/profile_features.py" "$B/multical/profile_eval.py" "$WORK/multical/"
python "$WORK/multical/external.py" africa "$U"
```

The two outputs, rgb.json and depth.json, each contain a means table keyed by calibration size and a folds table keyed by the exact combination of camera indices. The single-view validator is specific to its original format. For a synthetic check of this multi-view evaluator, run `python benchmark/multical/test_splits.py` from the repository root with NumPy. It replaces the renderer, model and metric computations with small test doubles.
