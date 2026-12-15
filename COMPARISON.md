# RGB uncertainty compared with QuantileGS

[QuantileGS](https://arxiv.org/abs/2611.21253) estimates an upper quantile of per-pixel RGB error on a frozen Gaussian scene. Its U variant reports the raw upper estimate. Its C variant calibrates that estimate for coverage. PRIMU-Next predicts error with gradient boosting. We compare error ranking and correlation only. Our model makes no conformal coverage claim.

## Reported results under different protocols

Each cell gives **AUSE ↓ / Pearson ↑**. Run `python compare_rgb.py` to recompute our columns from [four calibration folds per scene](data/profile_folds.csv) and display the paper values from Tables 1 and 5.

| Mip-NeRF 360 | PRIMU* rerun | Next 21 | QuantileGS-U | QuantileGS-C |
|---|---|---|---|---|
| mean | 0.3944 / 0.2196 | 0.2846 / 0.3924 | 0.315 / 0.371 | 0.316 / 0.368 |
| bonsai | 0.3937 / 0.2535 | 0.2613 / 0.5014 | 0.299 / 0.340 | 0.300 / 0.343 |
| stump | 0.4444 / 0.1327 | 0.3314 / 0.2806 | 0.306 / 0.481 | 0.309 / 0.450 |

The mean covers all nine scenes. Bonsai and Stump are the two Mip-NeRF 360 scenes in QuantileGS Table 5. Their opposite orderings show why a single scene is insufficient. Our paired result is a 27.83% AUSE reduction relative to our PRIMU* rerun. The published PRIMU* reference is 0.378 / 0.236 in [Table 1](https://arxiv.org/html/2508.02443v2). Differences across papers cannot establish superiority.

## What changes in a matched test

- **Reconstruction.** The [QuantileGS instructions](https://github.com/Lab-PANbin/QuantileGS/tree/92e4f56513b3898361e0c1392d1e20d512630ff5) reserve 20% of non-test cameras before fitting the Mip-NeRF 360 reconstruction. Our public checkpoints use the original training set. We calibrate on one held-out image per fold and exclude it from scoring.
- **Scoring.** Their [runtime](https://github.com/Lab-PANbin/QuantileGS/blob/92e4f56513b3898361e0c1392d1e20d512630ff5/uq_calib13/runtime.py) pools all test pixels in a scene for [AUSE and Pearson](https://github.com/Lab-PANbin/QuantileGS/blob/92e4f56513b3898361e0c1392d1e20d512630ff5/uq_calib13/metrics.py). We average per-image scores and the primary PRIMU AUSE excludes exact zeros. Pooled scores require pixel predictions. The archived fold averages cannot reproduce them.
- **Proposed comparison.** Freeze one reconstruction per scene with the same reserved cameras. Fit all predictors using only training and designated validation views. Match the available image budget, record actual fitting and calibration counts, and keep the original single-image experiment separate. Score the same untouched images using both evaluators. Report paired scene differences, calibration cost, feature extraction, prediction time and peak memory. Include Bonsai and Stump as pipeline checks before the nine-scene comparison.

## Other benchmarks

QuantileGS Table 1 reports LLFF U 0.250 / 0.428 and C 0.249 / 0.421, and LF U 0.275 / 0.392 and C 0.275 / 0.393. Compare complete scene means only. LF uses sparse reconstruction views, unlike our full-view experiment. These RGB results do not measure depth uncertainty.

For active selection the paper reports 21.090 PSNR, 0.635 SSIM and 0.328 LPIPS over nine scenes at 20 reconstruction views. Our [Counter pilot](EXTENSION.md) covers a single scene. Match initial views, additional calibration images and total image budget before comparing policies.
