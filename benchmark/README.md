# Reproducing the benchmark

For a review without GPU access, run `python verify.py` from the repository root. The optional pipeline below recomputes feature maps and refits the models from public data. It requires a Linux CUDA environment, access to the publisher archives and substantial temporary disk space. The reported jobs used 32 GiB V100 GPUs, one per scene.

## Setup

Start in a clean Python 3.12 environment. Install CUDA 12.6 and a compatible compiler, then use a dedicated checkout. Follow the [PRIMU installation instructions](https://github.com/Thomas-Gottwald/PRIMU) and the original software and dataset terms. These commands record the relevant versions and compatibility changes used during the study.

```bash
git clone https://github.com/Thomas-Gottwald/PRIMU.git upstream-primu
git -C upstream-primu checkout --detach fe1eb042417e33b3d91c0f70ac7056ed0da808d8
python -m pip install setuptools==75.8.2 wheel==0.45.1 ninja==1.11.1.3
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1 torchvision==0.24.1
python -m pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.10.0 einops==0.8.1 tqdm s2fft plyfile opencv-python-headless matplotlib pandas
sub=upstream-primu/3dgs/submodules
grep -q '<cfloat>' "$sub/simple-knn/simple_knn.cu" || sed -i '1i#include <cfloat>' "$sub/simple-knn/simple_knn.cu"
hdr="$sub/diff-gaussian-rasterization_bp/cuda_rasterizer/rasterizer_impl.h"
grep -q '<cstdint>' "$hdr" || sed -i '1i#include <cstdint>' "$hdr"
for ext in simple-knn diff-gaussian-rasterization_bp fused-ssim; do
  python -m pip install --no-deps --no-build-isolation "$sub/$ext"
done
python -m pip install --no-build-isolation 'git+https://github.com/nerfstudio-project/gsplat.git@4d3a3b69db4de0326f983ccf7b7b255271a17b01'
```

## Run one scene

From the repository root, choose a fresh output directory on a volume with ample space for images, the checkpoint and uncompressed feature planes.

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmark/run_scene.sh counter upstream-primu /tmp/primu-counter
```

Available scenes are bicycle, bonsai, counter, flowers, garden, kitchen, room, stump and treehill. The preparation scripts read pinned ZIP members from the original publishers with HTTP range requests. They verify the image roster and checkpoint camera order. Updates to a publisher archive may invalidate these checks. The scripts use the native 30,000-iteration SH3 color model and degree-four directional uncertainty features. Room uses GPU image storage and nine model variants. The other scenes keep reference images on the CPU and evaluate the four primary variants.

The new shell wrapper replaces the original cluster scheduler and scratch setup. We checked the wrapper syntax and verified the stored results. We have not repeated the full CUDA experiment through this wrapper. The extraction and scoring scripts are the experiment code. The asset helper imports sibling modules from this directory. The private copy of the upstream feature generator uses tiled SH4 accumulation to reduce peak GPU memory.

## Inspect a run

- `publisher_manifest.json` records camera membership and download checks.
- `model/PRIMU/feature_maps_kappa8.00_sh4/test/` contains the per-camera arrays, including labels. Only the named feature columns enter the predictor.
- `paired_results.json` contains per-fold camera records, regressor parameters, prediction and label hashes, and the final means. Compare its means to [the scene table](../results/scenes.csv).
- `features.py` contains the observation cache, angular selection, feature generation and pooling consistency checks. `priority.py` evaluates four variants. `evaluate.py` adds the Room comparisons. Both use the upstream regressor and AUSE implementation. The shared utility in `primu_paired_eval.py` supplies the all-pixel diagnostic.

The repository omits input images, Gaussian checkpoints, fitted trees, pixel arrays and third-party source distributions. Numerical differences can arise from library versions, sorting ties and GPU reductions.

## New runs

Run `python analyze.py` from the repository root for timing and scene sensitivity on the archived results. Run `PROFILE=1 bash benchmark/run_scene.sh counter upstream-primu /tmp/primu-profile` for the nine-arm experiment. This uses separate profiling scripts and keeps reference images on the host. The new GPU runs were submitted separately from this portable reproduction wrapper.

For external data and active selection, use a fresh working directory per experiment. Set the following variables from the repository root after installing the dependencies above. The external runner requires Python 3.12 and LF additionally requires pycolmap 3.12.6.

```bash
export B="$PWD/benchmark" U="$PWD/upstream-primu/3dgs"
export WORK="$(mktemp -d)"
cd "$WORK"
mkdir upstream
cp "$U/PRIMU_create_feature_maps.py" upstream/
export PYTHONPATH="$WORK/upstream:$U:$B"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python "$B/patch_sh4.py" "$WORK/upstream/PRIMU_create_feature_maps.py"
python "$B/patch_sh4.py" --parity
```

For LLFF or LF, run one scene per fresh directory.

```bash
python "$B/external/external.py" horns "$U"
python "$B/check_run.py" .
```

Replace horns with basket for LF. The external scripts train a fresh model, generate features, then run one-view calibration folds. The older pilots directory archives a separate Horns resolution experiment. Its LF path is obsolete and must not be used because the original filenames differ from the COLMAP metadata.

For AVS use a separate fresh directory with the setup above. Data preparation also fetches the public checkpoint, but active training starts from the original COLMAP point cloud. Neither policy loads the pretrained checkpoint.

```bash
python "$B/prepare_more.py" counter
for policy in primu slots; do
  python "$B/avs.py" "$policy" "$U" "$WORK/data" "$WORK/avs_$policy" --images images_2 -r 1 --data_device cuda --seed 0
done
python "$B/check_run.py" .
```

Use images_4 for outdoor Mip-NeRF 360 scenes. The active trainer downloads perceptual metric weights. The new validator checks paired selection traces or camera labels, feature counts and timing fields. Camera-to-image correspondence and depth alignment still require independent review.
