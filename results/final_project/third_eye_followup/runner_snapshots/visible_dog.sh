#!/usr/bin/env bash
set -euo pipefail
mode=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
if [[ "$mode" == train ]]; then
 arm=$3
 gpu=$4
 [[ "$arm" == control || "$arm" == treatment ]]
 model="$out/visible_dog_models/$arm"
 sit() {
  "$python_bin" -u experiments/image_repair/sit_study.py "$@" \
   --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
   --vae "$assets/vae" --device "cuda:$gpu"
 }
 sit train --out "$model" --input "$out/visible_dog_sources/$arm.npz" \
  --labels 207 --rank 16 --blocks 28 --lr .00015 --updates 4096 --save-every 1024 --seed 89301
 for step in 2048 4096; do
  cats=48
  dogs=48
  if [[ "$step" == 4096 ]]; then cats=96; dogs=64; fi
  bank="$out/visible_dog_banks/$arm/$step"
  adapter="$model/checkpoints/step_$step.pt"
  sit sample --out "$bank/cat" --labels 281 --adapter "$adapter" --seed 89500 --count "$cats" --batch 8
  sit sample --out "$bank/dog" --labels 207 --adapter "$adapter" --seed 89500 --count "$dogs" --batch 8
 done
else
 step=$3
 [[ "$step" == 2048 || "$step" == 4096 ]]
 audit="$out/visible_dog_audit/$step"
 banks=()
 for arm in control treatment; do
  for species in cat dog; do
   path="$out/visible_dog_banks/$arm/$step/$species"
   test -s "$path/sampling.json"
   banks+=("$arm=$path")
  done
 done
 case "$mode" in
  prepare)
   "$python_bin" experiments/image_repair/review.py blind --out "$audit" --banks "${banks[@]}" \
    --seed 89702 --tiles 64 --columns 8 --display 116
   ;;
  evaluate)
   "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
   "$python_bin" experiments/image_repair/review.py counts --out "$audit" --banks "${banks[@]}"
   "$python_bin" experiments/image_repair/compare.py outcome --out "$audit" --banks "${banks[@]}"
   ;;
  *) exit 2 ;;
 esac
fi
