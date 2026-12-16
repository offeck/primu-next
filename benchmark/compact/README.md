# Does pooling eight weighted errors lose useful information?

This experiment compares three gradient boosting regressors fitted to the same calibration pixels. Each scene uses one frozen reconstruction and one shared feature export.

| Maps | Input columns | Question |
|---|---|---|
| 13 | Directional PRIMU* | How accurate is the reference? |
| 14 | Reference plus the sum of eight weighted error contributions | How much does the new weighted sum help? |
| 21 | Reference plus the same eight contributions as individual maps | What is gained by keeping them separate? |

Each Gaussian uses up to eight eligible training observations ordered by directional similarity. Their contributions share the same angle and coverage normalization. The exporter checks that rendering the sum agrees with summing the eight rendered maps within floating-point tolerance. Neither extension adds explicit coverage, presence or angle columns. The earlier 38-map variant included those 24 columns, so its score cannot substitute for the 14-map result.

## Evaluation

Use nine Mip-NeRF 360 scenes, eight LLFF scenes and four LF scenes for RGB error prediction. Also evaluate depth error on LF using separate fits and a common positive finite reference-depth mask. The LF images are undistorted from the public camera calibration. Verify depth alignment before treating depth numbers as final.

Each fold calibrates on one held-out image and scores every other held-out camera. Use the first four calibration choices where available and three for Fern. This gives 249 RGB fits and 48 depth fits. All methods use the same gradient boosting settings. This design changes the feature count as well as whether residuals stay separate.

Report AUSE and Pearson averaged over cameras, then folds, then scenes within each dataset. Positive AUSE gains in the report favor the row method. The primary contrast is 21 versus 14. Also examine 14 versus 13, all-valid-pixel AUSE, scene wins and remaining run-to-run variation. Shared feature extraction means these runs measure regressor time separately from GPU processing.

## Results

The compact comparison covers all 21 RGB scenes and all four LF depth scenes. Each cell gives mean AUSE ↓ / Pearson ↑, with equal scene weights.

| Dataset and target | 13 maps | 14 maps | 21 maps | 21 beats 14 on AUSE, scenes | Folds |
|---|---:|---:|---:|---:|---:|
| Mip-NeRF 360 RGB | 0.3940 / 0.2207 | 0.2965 / 0.3598 | 0.2854 / 0.3923 | 7/9 | 29/36 |
| LLFF RGB | 0.2785 / 0.3746 | 0.2105 / 0.4921 | 0.2098 / 0.5027 | 3/8 | 12/31 |
| LF RGB | 0.2520 / 0.4134 | 0.1912 / 0.5360 | 0.1777 / 0.6011 | 4/4 | 16/16 |
| LF depth, provisional | 0.1279 / 0.7319 | 0.1237 / 0.7462 | 0.1341 / 0.7161 | 0/4 | 0/16 |

Both variants lowered AUSE and raised Pearson relative to the 13-map reference on each of the 21 RGB scenes. The pooled model lowered AUSE in 81 of 83 RGB folds; separate maps did so in 82. The folds share cameras, so these counts describe consistency rather than independent trials.

**Does separating the residuals matter?** For each scene, subtract the 21-map AUSE from the 14-map AUSE. Leaving out one scene at a time gives mean differences of +0.0087 to +0.0129 on Mip-NeRF 360 and +0.0125 to +0.0153 on LF RGB. On LLFF the range crosses zero (−0.0021 to +0.0030): omitting Horns favors pooling. Using all valid pixels instead of excluding exact zeros leaves the 21-versus-14 winner unchanged in every scene and target.

**Depth behaves differently.** The 14-map regressor ranked depth errors better than 21 maps on all four LF scenes and better than 13 maps on three. These are separate fits for depth error, not improvements to the rendered depth itself. The public LF inputs required rebuilding undistorted images. Reference alignment and scale still need independent checks.

### Regressor cost

Mean wall seconds for fitting one regressor / predicting one image. Shared GPU extraction, file access and metric computation are excluded. Compare methods within a row because input sizes vary.

| Dataset and target | 13 maps | 14 maps | 21 maps |
|---|---:|---:|---:|
| Mip-NeRF 360 RGB | 1.91 / 1.02 | 1.85 / 1.00 | 2.44 / 1.28 |
| LLFF RGB | 2.75 / 1.60 | 2.66 / 1.59 | 3.56 / 2.07 |
| LF RGB | 0.63 / 0.12 | 0.60 / 0.12 | 0.71 / 0.18 |
| LF depth | 0.67 / 0.14 | 0.66 / 0.14 | 0.79 / 0.19 |

The 21-map model took 28–52% longer per RGB prediction than the pooled model, using unrounded dataset means. For LLFF the smaller model saved about 0.48 seconds per image for a mean AUSE difference of 0.00076.

### Evidence and checks

[Scene scores and dataset means](../../results/compact.csv) · [297 fold records](../../data/compact_folds.csv) · [Source digests](../../data/compact_multical_sources.csv)

On 16 December 2026 we checked all 21 job identities and successful exits, staged source manifests and file digests, and result checksums. The compact audit checked feature columns, split membership, matching label hashes and valid pixel counts, model settings and fold rosters. We recomputed means from 3,546 saved camera scores. The earlier [two-scene snapshot](../../results/compact_partial.csv) agrees with these rows. The CSV files contain aggregates, not raw predictions. Recreating per-pixel rankings requires rerunning inference.

The fold file uses zero-based calibration indices into each scene's held-out list. Average the camera scores within each fit, then average the resulting rows by dataset, scene, target and map count. Average those scene means within each dataset. Positive AUSE gains in the scene file favor the row method. The compact runs use separate fits from the [prior ablation](../../EXTENSION.md); differences across runs can reflect numerical variation.

## Reproduce

Follow the [environment setup](../README.md). From the repository root for Mip-NeRF 360 run

```bash
PROFILE=compact bash benchmark/run_scene.sh room upstream-primu runs/mip/room
```

Create the parent folder first. For LF or LLFF use a fresh working directory with the external setup and the B, U and WORK variables described in the linked instructions. Copy the unchanged external runner beside the compact evaluator.

```bash
mkdir "$WORK/compact"
cp "$B/external/external.py" "$B/external/profile_features.py" "$B/compact/profile_eval.py" "$WORK/compact/"
python "$WORK/compact/external.py" africa "$U"
```

Place the result files under runs/mip/SCENE, runs/llff/SCENE or runs/lf/SCENE. Keep the two Room scenes in separate dataset directories. From the repository root run

```bash
python benchmark/compact/test_compact.py
python benchmark/compact/report.py runs > compact_results.csv
```

The test uses synthetic inputs. The report checks camera separation, feature columns, labels and matching settings, and withholds incomplete dataset averages. To reproduce the scene CSV, run the report on the original result files. The fold CSV is sufficient to check the published averages.
