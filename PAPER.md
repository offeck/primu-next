# Preserving individual training observations for error prediction in Gaussian splatting

Working draft • 16 December 2026

## Abstract

A Gaussian can be well observed from one direction and poorly reconstructed from another. Aggregating training observations may discard this distinction. We extend PRIMU* by retaining up to eight observations per Gaussian, ordered by direction relative to a query camera. We render their attributes as separate feature maps and use the same gradient boosting regressor as the reference. On nine public Mip-NeRF 360 reconstructions, this reduces mean AUSE from 0.3935 to 0.2915 and increases Pearson correlation from 0.2199 to 0.3885. A variant combining two opacity conventions reaches 0.2850 and 0.3942. These results concern RGB error prediction for fixed scenes. In a separate 21-scene study, adding a single weighted sum improved RGB error ranking over the matched reference on every scene. Keeping eight residual maps instead of their sum lowered AUSE on 14 scenes, with a negligible mean difference on LLFF.

## Research question and method

Consider two surfaces with the same average training error. On one, all nearby cameras show a small error. On the other, the nearest camera shows a large error and the others show almost none. A pooled error can hide that difference. PRIMU* already represents direction with spherical harmonics. We ask whether individual observations add predictive information beyond that representation.

For each Gaussian and each reconstruction camera, we backproject pixel residuals and visibility. At a query pose we select up to eight eligible cameras by the cosine between source and query directions at that Gaussian. Each observation supplies validity, direction similarity, coverage and a weighted residual contribution. A slot identifies a rank, so two Gaussians at one pixel can have different cameras in slot one. We render each scalar with standard opacity and transmittance weights. The 32 extra maps join the 13 reference maps. At prediction time we use only training observations and query geometry. Held-out RGB provides labels for calibration and evaluation. [Method](METHOD.md) gives the equations.

## Rendering error comparison

We use frozen public checkpoints, one regressor fit per calibration image and four calibration choices per scene. A fold excludes its calibration camera from scoring. We average first over scored views, then over folds, then equally over scenes.

Each entry gives AUSE ↓ / Pearson ↑. Published rows are from [Gottwald et al., Table 1](https://arxiv.org/html/2508.02443v2). Dashes indicate missing dataset-wide results. Reconstruction identity and calibration views remain unverified across studies.

| Method and source | LF | Mip-NeRF 360 | LLFF |
|---|---:|---:|---:|
| FisherRF, published | .753 / −.130 | .738 / −.054 | .988 / −.088 |
| manifold, published | .435 / .099 | .520 / .070 | .545 / .071 |
| var3DGS, published | .688 / .102 | .520 / .173 | .476 / .293 |
| PRIMU, published | .291 / .337 | .391 / .203 | .284 / .363 |
| PRIMU*, published | .286 / .351 | .378 / .236 | .281 / .368 |
| PRIMU*, reproduction | — | .3935 / .2199 | — |
| Eight slots, 45 maps | — | .2915 / .3885 | — |
| Eight slots plus mean, 46 maps | — | .2943 / .3844 | — |
| Both opacity conventions plus means, 63 maps | — | .2850 / .3942 | — |

The 45-map model improves AUSE on nine of nine scenes and 34 of 36 folds. Leaving out any one scene gives a mean AUSE gain between 0.0888 and 0.1140. For the 63-map model, the gain ranges from 0.0963 to 0.1191. Adding 18 more maps to the 45-map model improves mean AUSE by only 0.0065 and wins six scenes. We treat 45 maps as the primary model and 63 as a higher-cost variant. The additional mean alone worsens the average.

An exploratory two-sided sign-flip test over all 512 sign assignments to paired scene differences gives p = 0.0039 for 45 versus 13, and p = 0.0547 for 63 versus 45. This assumes sign symmetry under the null. The nine scenes are the units of comparison. The tests are unadjusted, and development included scenes in this benchmark. Independent replication remains important. See [analysis code](analyze.py).

## Compact comparison across three datasets

We repeated the comparison with just the 13 reference maps, one extra pooled map, or eight extra residual maps. Within each scene the three regressors use the same calibration and evaluation pixels on one frozen reconstruction. Mip-NeRF 360 uses public checkpoints; LLFF and LF use fresh reconstructions. We use four single-image calibration choices per scene except Fern, which has three. These numbers come from a separate run with its own baseline.

| RGB error ranking, AUSE ↓ / Pearson ↑ | LF (4 scenes) | Mip-NeRF 360 (9 scenes) | LLFF (8 scenes) |
|---|---:|---:|---:|
| PRIMU*, 13 maps | .2520 / .4134 | .3940 / .2207 | .2785 / .3746 |
| Weighted sum, 14 maps | .1912 / .5360 | .2965 / .3598 | .2105 / .4921 |
| Separate residuals, 21 maps | .1777 / .6011 | .2854 / .3923 | .2098 / .5027 |

Both extensions improved AUSE and Pearson on all 21 RGB scenes against the matched reference. Separate residuals beat the weighted sum on AUSE in 14 of 21 scenes. The advantage was consistent on LF (4/4) and less so on Mip-NeRF 360 (7/9). On LLFF, pooling won five of eight scenes and removing a single scene could reverse the mean ordering. The extra columns also increase model input dimension. Separate residuals took 28–52% longer per RGB prediction than pooling across the three datasets. [Per-scene scores](results/compact.csv) and [timing and sensitivity checks](benchmark/compact/README.md) give the full comparisons.

On LF depth error, pooling had lower AUSE than separate residuals in all four scenes (means .1237 vs .1341, reference .1279). The [Africa calibration pilot](benchmark/multical/README.md) used different, larger inputs. There, fitting PRIMU* with three images rather than one increased depth Pearson from .6852 to .7856; pooled and separate residuals reached .7882 and .7880 with three images. All depth scores remain provisional until the recreated LF inputs pass alignment and scale checks.

## Mechanism and limitations

Replacing the eight weighted error maps by their sum leaves 38 maps, with all validity, angle and coverage maps unchanged. On Room, this increases AUSE from 0.2537 to 0.2723. In a follow-up run, mean AUSE across nine scenes was 0.3004 with pooling and 0.2931 with separate errors. Other controls retain only the eight new residuals, only the new context, or change source opacity. A further control could permute observation ranks independently per Gaussian while preserving each observation's fields.

[Conformal Uncertainty Calibration for 3D Gaussian Splatting](https://arxiv.org/html/2612.15426v1) reports 0.320 / 0.320 for its method after conformal calibration and 0.421 / 0.210 for PRIMU* on Mip-NeRF 360. Its baseline differs from ours and the original paper's. A fair ranking would require matched reconstructions, calibration budgets, camera splits, masks and metrics. Error ranking alone does not establish calibrated interval coverage.

## Cost of the current implementation

| Maps | Calibration load + fit | Evaluation per scored image | Extra float32 map storage per megapixel |
|---|---:|---:|---:|
| 13 | 2.39 s | 1.90 s | — |
| 45 | 6.07 s | 4.25 s | 128 MB |
| 46 | 6.11 s | 4.30 s | 132 MB |
| 63 | 7.90 s | 5.28 s | 200 MB |

These are mean wall times across scenes from the original jobs. Calibration includes reading and validating features. Evaluation includes file access, prediction, sorting, metrics and hashing. Both exclude feature generation and reconstruction training. Storage is the incremental uncompressed array size, excluding the Gaussian cache and regressor input conversions. With G Gaussians and V source views the current shared cache stores four float32 scalars per pair plus camera centers, approximately 16GV + 12V bytes. Retaining eight query slots still requires searching the source observations.

The profiling run measures CPU wall and process times for fitting and prediction, GPU preparation, query selection, feature export by field and peak allocated memory. It computes a shared set of features. Summing per-field times can estimate the cost of a subset but cannot establish isolated end-to-end latency. The reference and extension use the same reconstruction.

## Active view selection

The paper uses a coverage map directly. Our pilot changes the selection policy, without training a regressor. For each Gaussian, the candidate score uses the eight closest eligible source directions, their no-opacity mean coverage and an angular factor exp(8(cos θ − 1)). The sum is divided by eight with missing observations worth zero. We render this scalar and select the camera with the lowest average coverage. This tests a combined change in aggregation, direction representation and truncation. It cannot identify the effect of rank alone.

The paired test starts with the same four views and follows the original implementation through 20 views and 30,000 training iterations. Ranking excludes candidate RGB. The driver loads candidate photos and computes diagnostic metrics, so the protocol simulates selection from a known dataset. On Counter, the PSNR and SSIM ordering reversed across two runs, so the pilot does not establish a selection advantage. The earlier 2,500-step acquisition study used a different schedule and predictor and cannot supply this result.

## Conclusion

The strongest current evidence is a consistent improvement in RGB error ranking over a matched PRIMU* reproduction. A single pooled feature captures most of the RGB gain. The case for separating residuals depends on dataset and target. Depth alignment, repeated selection runs and matched cross-method protocols remain open. [Benchmark ledger](BENCHMARKS.md) records the remaining comparisons.

## Follow-up experiments

The [follow-up analysis](EXTENSION.md) reports the lightweight model, timing breakdown and paired Counter acquisition study. It uses a separate run and preserves the original study above.
