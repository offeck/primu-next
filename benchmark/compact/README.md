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

The test uses synthetic inputs. The report checks camera separation, feature columns, labels and matching settings, and withholds incomplete dataset averages. The release includes the protocol and evaluator. New GPU measurements will require completed jobs and independent checks.
