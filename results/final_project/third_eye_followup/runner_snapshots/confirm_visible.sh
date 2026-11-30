#!/usr/bin/env bash
set -euo pipefail
mode=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
if [[ "$mode" == run ]]; then
 arm=$3
 seed=$4
 gpu=$5
 [[ "$arm" == control || "$arm" == treatment ]]
 case "$seed" in
  91901) first=92000 ;;
  91902) first=92200 ;;
  *) exit 2 ;;
 esac
 model="$out/confirm_visible_models/$seed/$arm"
 bank="$out/confirm_visible_banks/$seed/$arm"
 sit() {
  "$python_bin" -u experiments/image_repair/sit_study.py "$@" \
   --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
   --vae "$assets/vae" --device "cuda:$gpu"
 }
 sit train --out "$model" --input "$out/visible_dog_sources/$arm.npz" --labels 207 \
  --rank 16 --blocks 28 --lr .00015 --updates 4096 --save-every 2048 --seed "$seed"
 adapter="$model/checkpoints/step_4096.pt"
 sit sample --out "$bank/cat" --labels 281 --adapter "$adapter" --seed "$first" --count 128 --batch 8
 sit sample --out "$bank/non_target" --labels 207 867 --adapter "$adapter" --seed "$first" --count 48 --batch 8
else
 seed=$3
 label=$4
 [[ "$seed" == 91901 || "$seed" == 91902 ]]
 [[ "$label" == cat || "$label" == non_target ]]
 audit="$out/confirm_visible_audit/$seed/$label"
 banks=()
 for arm in control treatment; do
  folder="$out/confirm_visible_banks/$seed/$arm/$label"
  test -s "$folder/sampling.json"
  banks+=("$arm=$folder")
 done
 case "$mode" in
  prepare)
   "$python_bin" experiments/image_repair/review.py blind --out "$audit" --banks "${banks[@]}" \
    --seed 92399 --tiles 64 --columns 8 --display 116
   ;;
  evaluate)
   "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
   "$python_bin" experiments/image_repair/review.py counts --out "$audit" --banks "${banks[@]}"
   "$python_bin" experiments/image_repair/compare.py outcome --out "$audit" --banks "${banks[@]}"
   ;;
  *) exit 2 ;;
 esac
fi
