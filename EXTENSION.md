# Which observations matter for uncertainty and camera selection?

## Nine-scene ablation

This follow-up reran all methods on the same reconstructions and calibration splits. Each scene contributes four folds. Average over evaluation cameras within a fold, then equally over folds and scenes. The separate nine-scene study in the main README uses the earlier runs.

| Regressor inputs | Maps | AUSE ↓ | Pearson ↑ | Fit (s) | Predict per image (s) |
|---|---:|---:|---:|---:|---:|
| PRIMU* | 13 | 0.3944 | 0.2196 | 1.95 | 1.10 |
| Eight weighted errors added | 21 | 0.2846 | 0.3924 | 2.50 | 1.41 |
| Presence, angle and coverage added | 37 | 0.3768 | 0.2481 | 3.90 | 2.17 |
| Context plus pooled error | 38 | 0.3004 | 0.3617 | 3.79 | 2.13 |
| Context plus separate errors | 45 | 0.2931 | 0.3846 | 4.49 | 2.35 |
| Both opacity conventions and means | 63 | 0.2879 | 0.3896 | 5.83 | 2.86 |

The 21-map model reduced AUSE by 27.8% and improved it on all nine scenes. It won four direct scene comparisons against 63 maps. Treehill illustrates the sensitivity to feature choice. AUSE was .3410 for PRIMU*, .2936 for 21 maps and .3443 for 45 maps. The 45-map model won six of nine comparisons against the matched 38-map pooling control. The [compact follow-up](benchmark/compact/README.md) tests the lightweight pooled control directly. Separate errors beat pooling in 7/9 Mip-NeRF 360 scenes, 3/8 LLFF scenes and 4/4 LF scenes for RGB.

All 4,248 overlapping prediction hashes changed between the two runs despite matching labels. Changes in scene-level AUSE ranged from −.0129 to +.0109, exceeding the average gap between 21 and 63 maps. The source of this variation remains unresolved. Times measure CPU regressor wall time only. GPU feature construction and file access are excluded.

[All nine variants](results/profile_summary.csv) · [324 fold records](data/profile_folds.csv) · [Source checksums](data/profile_sources.csv)

Run `python verify_extension.py --rebuild` to recreate the summary from the fold archive and check the two completed selection traces. Raw label and prediction arrays are excluded. The paired label comparison was performed against the original job files before export.

## Counter active view selection

The two completed runs share four starting cameras, a pool of 210 training cameras including those four, 30 withheld test cameras, 16 acquisitions and 30,000 training iterations. Ten of the final 20 cameras were shared. Selection time sums the 16 measured acquisition calls, including the first PRIMU parity check.

| Policy | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Selection (s) |
|---|---:|---:|---:|---:|
| [PRIMU](data/counter_avs/primu.json) | 21.3976 | .75824 | .31269 | 46.36 |
| [Eight observations](data/counter_avs/slots.json) | 21.6147 | .75973 | .31396 | 32.92 |

PSNR and SSIM improved slightly while LPIPS worsened slightly. This is one scene and one seed.

## Hybrid hypothesis

PRIMU scores the strongest directional coverage. The eight-view method rewards support from several nearby observations. A candidate might look well covered from one strong observation even if no other camera supports it. A combined policy can use both signals.

At each acquisition round, compute both coverage scores for every remaining camera using the same current reconstruction and acquired images. Rank each list from lowest coverage to highest, using average positions for ties. Select the smallest average rank, breaking remaining ties by the lowest camera ID. Fixed equal weights prevent differences in raw scale from dominating. Ranks discard magnitude, so an unusually large coverage gap can be underweighted. Computing both scores may cost more than either alone.

For example, ranks (1, 8), (2, 2) and (7, 1) give average ranks 4.5, 2 and 4. The second candidate wins. These ranks are illustrative. Once policies pick different cameras, each reconstruction evolves independently. Combining scores from their archived trajectories would give an invalid hybrid result.

A second Counter run with seed 0 repeated both controls alongside the hybrid. The original selector scored 22.0820 PSNR, .77079 SSIM and .30666 LPIPS. The hybrid scored 21.8964, .76351 and .31251, respectively. The eight-view selector scored 21.3899, .75137 and .31642. The first two metrics reversed their ordering between the two controls across runs, so the first pilot cannot establish an AVS advantage. The archived traces above are from the first experiment. Use the [AVS setup](benchmark/README.md) with a fresh working directory and replace the two-policy loop with the following.

```bash
for policy in primu slots hybrid; do
  python "$B/hybrid/avs.py" "$policy" "$U" "$WORK/data" "$WORK/avs_$policy" --images images_2 -r 1 --data_device cuda --seed 0
done
python "$B/hybrid/check.py" .
```

The hybrid trace stores raw scores in components and average ranks in coverage. The checker recomputes all choices. Run `python benchmark/hybrid/test_ranking.py` from the repository root to test ties, rescaling, equal scores and invalid input.
