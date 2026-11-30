#!/usr/bin/env bash
set -euo pipefail
mode=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
root="$out/round1_models/capacity"
if [[ "$mode" == sample ]]; then
 recipe=$3
 gpu=$4
 case "$recipe" in
  cfg2) guidance=2; scale=1 ;;
  cfg6) guidance=6; scale=1 ;;
  scale2) guidance=4; scale=2 ;;
  difference3) guidance=4; scale=3 ;;
  *) exit 2 ;;
 esac
 for role in control treatment; do
  adapter="$root/$role/checkpoints/step_4096.pt"
  overrides=(--adapter-scale "$scale")
  if [[ "$recipe" == difference3 ]]; then
   overrides=()
   if [[ "$role" == treatment ]]; then
    overrides=(--adapter-scale "$scale" --adapter-reference "$root/control/checkpoints/step_4096.pt")
   fi
  fi
  "$python_bin" -u experiments/image_repair/sit_study.py sample \
   --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
   --vae "$assets/vae" --device "cuda:$gpu" --out "$out/round4_banks/$recipe/$role" \
   --adapter "$adapter" --labels 281 --guidance "$guidance" --seed 88700 --count 64 --batch 8 "${overrides[@]}"
 done
else
 banks=()
 audit="$out/round4_audit"
 for recipe in cfg2 cfg6 scale2 difference3; do
  for role in control treatment; do
   folder="$out/round4_banks/$recipe/$role"
   test -s "$folder/sampling.json"
   banks+=("${role}_$recipe=$folder")
  done
 done
 case "$mode" in
  prepare)
   "$python_bin" experiments/image_repair/review.py blind --out "$audit" --banks "${banks[@]}" \
    --seed 88829 --tiles 64 --columns 8 --display 116
   "$python_bin" experiments/third_eye_followup/triage.py apply --out "$audit" --audit "$audit" \
    --model "$out/auxiliary_eye/eye_net.pt" --banks "${banks[@]}"
   ;;
  evaluate)
   "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
   "$python_bin" experiments/image_repair/review.py counts --out "$audit" --banks "${banks[@]}"
   "$python_bin" experiments/image_repair/compare.py outcome --out "$audit" --banks "${banks[@]}"
   ;;
  *) exit 2 ;;
 esac
fi
