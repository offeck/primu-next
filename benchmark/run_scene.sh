#!/usr/bin/env bash
# Run in a prepared Linux environment with one visible NVIDIA GPU.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Usage: bash benchmark/run_scene.sh SCENE PRIMU_CHECKOUT NEW_OUTPUT_DIR' >&2
  exit 2
fi
scene=$1
case "$scene" in
  room|bonsai|counter|kitchen) images=images_2 ;;
  bicycle|garden|stump|flowers|treehill) images=images_4 ;;
  *) echo "Unknown scene $scene" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
upstream=$(cd "$2" && pwd)
pin=fe1eb042417e33b3d91c0f70ac7056ed0da808d8
[[ "$(git -C "$upstream" rev-parse HEAD)" == "$pin" ]] || { echo "Expected PRIMU $pin" >&2; exit 1; }
python -c 'import torch; assert torch.cuda.device_count()==1, "Expose exactly one CUDA GPU"'
mkdir "$3"
cd "$3"
export WORK=$PWD PRIMU_HEARTBEAT="$PWD/heartbeat"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
# Patch only a private copy of the exact upstream file.
mkdir upstream
git -C "$upstream" show "$pin:3dgs/PRIMU_create_feature_maps.py" > upstream/PRIMU_create_feature_maps.py
export PYTHONPATH="$PWD/upstream:$upstream/3dgs:$here"
python "$here/patch_sh4.py" "$PWD/upstream/PRIMU_create_feature_maps.py"
python "$here/patch_sh4.py" --parity
prepare=prepare_more
evaluate=priority
device=cpu
if [[ "${PROFILE:-0}" == 1 || "${PROFILE:-0}" == compact ]]; then
  evaluate=profile_eval
elif [[ "$scene" == room ]]; then
  prepare=prepare
  evaluate=evaluate
  device=cuda
fi
python "$here/$prepare.py" "$scene"
extract=features
if [[ "${PROFILE:-0}" == 1 || "${PROFILE:-0}" == compact ]]; then extract=profile_features; fi
python "$here/$extract.py" -m "$WORK/model" --source_path "$WORK/data" --images "$images" --data_device "$device" -r 1 --eval
if [[ "${PROFILE:-0}" == compact ]]; then evaluate=compact/profile_eval; fi
python "$here/$evaluate.py" "$WORK/model"
