# Exploratory experiments

These are development comparisons with different scenes, pixel budgets, camera splits and sometimes different checkpoints. Compare methods within the same study. The final nine-scene comparison is [reported separately](../README.md).

[Summary of 340 configurations, seeds and checkpoints](summary.csv) · [Per-camera measurements](cameras.csv) · [Original aggregate values](reported.json)

The study and variant columns identify each run. Lower all-pixel AUSE means better ranking. In the raw pilot, the evaluation population is the sampled pixels. Empty metric cells indicate unavailable measurements. PSNR and SSIM assess image quality. RGB MAE measures the average absolute color error.

## Observation features and pooling

| Study | Question and finding |
|---|---|
| garden_public_tiled | Early Garden comparison of the baseline, geometric context, pooling and two separate contributions. |
| garden_overnight | Eight slots scored 0.22369 against 0.22494 for pooling. The small gap is comparable to variation between feature extractions. |
| room_attention | Rendered slots, learned aggregation, regularization and moving averages. Eight slots scored 0.22101 versus 0.24938 for pooling. Training budgets differed across some predictors. |
| room_clusters | Grouping cameras into eight clusters gave 0.30193 versus 0.23460 for eight separate slots. |
| room_evidence | Four jointly fitted calibration images, 160,000 labeled pixels and 35 scored images. Pooled error scored 0.25485, pooling plus mean coverage 0.23894, pooling plus 12 summaries 0.24735, and slots 0.22589. The same study tested all-source pooling and depth statistics along the ray. |
| occlusion_r2 | Added potential footprint mass and visible fraction to pooling. AUSE fell from 0.25485 to 0.24529. |
| raw_r2 | At four footprint probes and four contributors, view attention improved from 0.32014 with eight source cameras to 0.29232 with 32. This pilot uses 8,192 pixels per scoring image and a fixed camera subset. It differs from selecting sources per Gaussian. The raw per-camera file retains individual seeds. |

## Predictors and calibration budgets

- **room_svreg** compares three and thirteen maps, trees, neural networks, SIGReg, SVReg, pairing, slowness and gates. **geometry_r2** tests correspondence regularization with geometry-selected pairs. Differences between regularizers were small relative to several seed differences.
- **match_d1_r3**, **match_d4_r3**, **match_d8_r3** and **match_d16_r3** jointly fit 1, 4, 8 or 16 Room calibration images at 160,000 labeled centers per fit. All use the same 23 scoring cameras. For 13-map boosting the scores were 0.45145, 0.38929, 0.35380 and 0.33302. This measures camera diversity at a fixed pixel budget.
- **labels_r3** holds four calibration cameras fixed and varies labeled centers and training duration. Boosting scored 0.40536, 0.38929 and 0.37345 at 40k, 160k and 640k labels respectively.
- **multiscene_r3** trains on Garden, Bicycle, Counter and Kitchen using 16 or 114 images at a fixed 160k labels. It uses reduced SH1 appearance. Room serves as development data. The summary gives Bonsai and Stump equal weight, excluding Room from the final score. The camera record count includes all three scenes.

## Changing the rendered scene

The nine **refine_** studies include an untouched control, ordinary refinement, fixed, shuffled and refreshed guidance, teacher and feature moving averages, delayed features and delayed averaging. Ordinary refinement scored 31.2694 dB PSNR. Feature averaging reached 31.2868 dB and shuffled guidance reached 31.2783 dB. The small gains and competing controls do not establish reliable reconstruction improvement.

**acquisition_r2** compares coverage, error, pose and random camera selection under a separate sparse-view protocol on Room. The suffix is the number of selected views, with four additional calibration views. At 20 selected views, the error policy reached 15.90 dB versus 15.51 dB for random selection. This is a single pilot.

## Reading the archive

The source directory contains research code grouped by experiment. These snapshots document the algorithms. Some import original staging helpers or expect intermediate feature banks, custom CUDA extensions and run-specific inputs that are omitted here. The standalone verification script needs none of these. In the raw study, reported variant means average replicates. The summary keeps seeds separate. The submission includes completed measurements with available scientific result files. Preliminary exports, numerical fixtures, aborted jobs and proposals without scores are excluded.
