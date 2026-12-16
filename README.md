# PRIMU-Next

[Comparison with QuantileGS](COMPARISON.md)

We study how training views help predict errors in novel views rendered with 3D Gaussian splatting. Each Gaussian stores up to eight observations ranked by viewing direction. Each slot holds one rank, so the closest observation can come from a different camera for each Gaussian. This is an independent extension of [PRIMU](https://github.com/Thomas-Gottwald/PRIMU).

[Nine-scene ablations and hybrid camera selection](EXTENSION.md) · [Follow-up results](results/profile_summary.csv)

[Working paper](PAPER.md) · [Benchmark coverage](BENCHMARKS.md) · [Cost and robustness analysis](analyze.py)

**Both ways of adding eight directional residuals improved RGB error ranking on all 21 scenes.** Pooling the residuals into one map captured most of the gain. Keeping eight separate maps did better on 14 scenes, with the clearest advantage on LF.

## Compact comparison: 21 scenes

All three predictors share a reconstruction, calibration pixels and scoring cameras within each scene. The 13-map predictor is our directional PRIMU* reference. The 14-map model adds a weighted sum. The 21-map model adds each contribution separately. Lower AUSE means better ranking of pixel errors.

| Dataset and target | PRIMU* (13) | Pooled (14) | Separate (21) | Scenes favoring 21 over 14 |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 RGB | 0.3940 | 0.2965 | **0.2854** | 7/9 |
| LLFF RGB | 0.2785 | 0.2105 | **0.2098** | 3/8 |
| LF RGB | 0.2520 | 0.1912 | **0.1777** | 4/4 |
| LF depth, provisional | 0.1279 | **0.1237** | 0.1341 | 0/4 |

Relative to 13 maps, separate residuals lowered mean RGB AUSE by 27.6%, 24.7% and 29.5%, respectively. Against the pooled control, the reductions were 3.7%, 0.4% and 7.1%. On LLFF, removing Horns reverses the mean advantage. On LF depth, pooling beat separate residuals in every fold. We still need to verify depth scale and alignment for the reconstructed LF inputs.

[Compact study and timing](benchmark/compact/README.md) · [Scene scores](results/compact.csv) · [297 fits](data/compact_folds.csv) · [Separate Africa calibration study](benchmark/multical/README.md)

The [earlier nine-scene ablation](EXTENSION.md) measured 0.3944 → 0.2846 and improved 35 of 36 folds. The compact run also improved 35 of 36 Mip-NeRF 360 folds against its own 13-map baseline. Keep these runs and the original experiment below separate.

## Original nine-scene results

Each method uses the same frozen public reconstruction and gradient boosting settings. Each fold fits one predictor on all pixels of one held-out image. We repeat with four different calibration images per scene. Lower AUSE indicates better ranking of pixel errors. Higher Pearson correlation indicates closer linear agreement between predicted uncertainty and actual RGB error.

| Method | Maps | AUSE ↓ | Pearson ↑ | AUSE reduction |
|---|---:|---:|---:|---:|
| Reproduced PRIMU* | 13 | 0.3935 | 0.2199 | Reference |
| Eight separate slots | 45 | 0.2915 | 0.3885 | 25.9% |
| Eight slots plus mean coverage | 46 | 0.2943 | 0.3844 | 25.2% |
| Both opacity variants plus both means | 63 | **0.2850** | **0.3942** | **27.6%** |

The 63-map model achieved the lowest average AUSE among the four models evaluated everywhere. It beat 45 maps on six scenes. Adding a single mean coverage feature to 45 maps helped on only three. These changes concern error prediction. The rendered RGB images stay fixed.

[Scene results](results/scenes.csv) · [Fold results](results/folds.csv) · [Overall results](results/overall.csv) · [Method and limitations](METHOD.md) · [Exploratory studies](exploratory/README.md)

## AUSE by scene

| Scene | PRIMU* | Eight slots | Slots + mean | Both + means |
|---|---:|---:|---:|---:|
| Bicycle | 0.4075 | 0.3241 | 0.3156 | **0.3107** |
| Bonsai | 0.3956 | 0.2683 | 0.2701 | **0.2552** |
| Counter | 0.3542 | 0.2392 | 0.2317 | **0.2295** |
| Flowers | 0.3643 | **0.2716** | 0.2738 | 0.2769 |
| Garden | 0.3353 | 0.2575 | 0.2565 | **0.2464** |
| Kitchen | 0.4393 | 0.3463 | 0.3651 | **0.3425** |
| Room | 0.4614 | **0.2537** | 0.2626 | 0.2553 |
| Stump | 0.4411 | **0.3263** | 0.3323 | 0.3294 |
| Treehill | 0.3425 | 0.3361 | 0.3414 | **0.3188** |

## Verify the numbers

Run this from the extracted repository with Python 3.9 or later. No installations, network access or GPU are needed.

```bash
python verify.py
```

The script checks camera separation, feature counts, matching pixel counts, fold completeness and agreement with the saved means. It reads **4,552 benchmark records** and **12,635 exploratory records**. Each record describes a model evaluated on a camera. Several models and folds reuse cameras. Run `python verify.py --rebuild` to regenerate the four summary CSV files from the per-camera data.

For extraction and training, see [GPU reproduction instructions](benchmark/README.md). For individual observations, see [benchmark.csv](data/benchmark.csv) and [protocol.json](data/protocol.json). The latter records camera splits, feature order, regressor parameters and checkpoint hashes. [Source digests](data/source_checksums.csv) identify the original result files before compact export.

## What the comparison establishes

On Room, the 38-map model pooled eight weighted errors into a single feature. Keeping them separate lowered AUSE from 0.2723 to 0.2537 with the same observation context. This **6.8% reduction** gives a more specific test of pooling than the 13-to-45 comparison, which also adds viewing context. We tested this matched pooling comparison only on Room in the initial study. The [follow-up](EXTENSION.md) covers all nine scenes.

Table 1 of the [PRIMU paper](https://arxiv.org/abs/2508.02443v2) reports 0.378 AUSE and 0.236 Pearson for PRIMU* on Mip-NeRF 360. We use our matched reproduction for all percentages because exact checkpoint and calibration identity with the paper is unconfirmed. The paper's multi-view study on LF and TUM fits a regressor jointly on several calibration images. Our eight views refer to source observations for each Gaussian.

## References

- Gottwald et al., [PRIMU](https://arxiv.org/abs/2508.02443v2), 2025. [Upstream implementation at the pinned revision](https://github.com/Thomas-Gottwald/PRIMU/tree/fe1eb042417e33b3d91c0f70ac7056ed0da808d8).
- Barron et al., [Mip-NeRF 360](https://jonbarron.info/mipnerf360/), 2022.
- Kerbl et al., [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), 2023. The study uses their public pretrained scenes.
