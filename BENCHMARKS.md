# Benchmark ledger

Snapshot on 16 December 2026. A submitted experiment has no score until its results pass validation. See [the working paper](PAPER.md) for completed comparisons. Reference protocols come from [PRIMU v2](https://arxiv.org/html/2508.02443v2) and the [authors' reproducibility notes](https://github.com/Thomas-Gottwald/PRIMU#reproducing-the-paper-results).

| Paper tables | Population and outcome | Evidence here | Missing for a full row |
|---|---|---|---|
| 1 | Mip-NeRF 360 RGB, nine scenes | Original and nine-arm studies complete. [Compact comparison](benchmark/compact/README.md) complete on 9/9 scenes. | Verify checkpoint and calibration correspondence. Measure our own PSNR, SSIM, LPIPS on the frozen reconstruction. |
| 1 | LLFF RGB, eight scenes | Compact RGB complete on 8/8 scenes; Fern has three folds. Every-eighth split checked against saved rosters. | Independent comparison with original COLMAP IDs and paper settings |
| 1, 2 | LF RGB and depth, four scenes | Compact RGB and provisional depth complete on 4/4 scenes, full training views and half resolution | Verify reconstructed LF inputs, depth scale and pixel alignment |
| 3 | LF and eleven TUM scenes, full scene and object, RGB and depth | [Africa full-view calibration pilot](benchmark/multical/README.md) completed with all 14 calibration subsets and 224 camera scores. No comparable aggregate. | Gaussian Grouping reconstructions, camera indices, valid-depth masks, object IDs, linear and boosted regressors, single and joint calibration |
| 4, 5 | Feature subsets for full scenes and objects | Separate Mip-NeRF ablations only | Reproduce 13, 9a–c and 6a–c controls in their settings |
| 6 | Mip-NeRF 360 active view selection | Paired Counter pilot complete, hybrid comparison complete | Eight remaining scenes, repeated seeds and final PSNR, SSIM and LPIPS |
| 7 | Background-only evaluation | Pending | Matched background labels and calibration views |
| 8 | Cross-scene transfer | Earlier exploratory transfer tests use a different protocol | Match source and target scene pairs, masks, calibration, targets and depth units |

## Matched LF depth results (provisional)

All four scenes use a fresh reconstruction per scene with three matched regressors. The numbers below describe prediction of depth error. Keep these separate from Table 2 until reference alignment and scale are confirmed.

| Maps | AUSE (lower) | Pearson (higher) |
|---|---:|---:|
| PRIMU*, 13 | .1279 | .7319 |
| Pooled, 14 | .1237 | .7462 |
| Separate, 21 | .1341 | .7161 |

[Scene measurements](results/compact.csv) include all-valid-pixel sensitivity checks. The single-scene [joint calibration study](benchmark/multical/README.md) uses a separate reconstruction and model family.

## Published reference values

LF depth results below are AUSE ↓ and Pearson ↑ from Table 2. Compare the extension against both directional and direction-independent baselines. Direction-independent PRIMU has the lowest published AUSE in this table.

| Method | AUSE | Pearson |
|---|---:|---:|
| BayesRays | .173 | .243 |
| FisherRF | .305 | .105 |
| manifold | .436 | .036 |
| PRIMU | .115 | .722 |
| PRIMU* | .118 | .728 |
| Eight slots | — | — |
| Both opacity conventions plus means | — | — |

The following published AVS scores are nine-scene averages from Table 6. A single Counter score cannot fill the final row.

| Policy | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| manifold | 19.620 | .592 | .376 |
| manifold † | 20.102 | .610 | .351 |
| FisherRF | 20.392 | .586 | .363 |
| PRIMU-AVS | 20.721 | .625 | .340 |
| Top-eight coverage | — | — | — |

## Acceptance checks

1. Confirm scene identity, renderer settings, camera order and source, calibration and scoring splits. Match label hashes across methods. Record missed views and failures.
2. On Mip-NeRF 360 compare the new baseline to the archived one and explain drift. Check both upstream AUSE and all-pixel AUSE. Keep equal scene weighting and show per-scene values.
3. For LLFF, compare camera IDs with the original COLMAP roster. Fern has three test cameras, so report its three possible single-view folds. Keep the quarter-resolution Horns robustness run separate.
4. The LF archive provides original images and camera parameters. Rebuild undistorted images using COLMAP after mapping original names to files by the camera image IDs in transforms.json. The reconstructed dense inputs may differ from the authors' originals. Check image and depth boundaries visually before accepting depth metrics. Unknown or invalid depth pixels must be handled consistently. Exclude the discontinued sparse Basket setup.
5. For AVS compare initial views, candidate IDs, scores, winner sequence, training budget and seed. Report paired scene changes. Compare ranks using only acquired evidence. Audit final scores even for regressions.
6. Measure fit and prediction wall time separately from storage, feature generation and metric computation. Report per-view and per-megapixel cost, peak memory and actual tree counts. Keep timing for the first query separate from steady state.

## Inputs still needed from the authors

The public release identifies the TUM object reconstruction category. We did not locate the exact eleven prepared scenes, Gaussian Grouping masks or calibration rosters in the pinned checkout. These details matter because changing the object mask changes which pixels contribute to both training and scoring. A reproducibility request should ask for those assets, LF dense inputs, evaluation splits and the protocol for joint calibration and transfer. Until then, report any independently prepared scene separation study separately.
