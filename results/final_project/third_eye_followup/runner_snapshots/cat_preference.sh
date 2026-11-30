#!/usr/bin/env bash
set -euo pipefail
phase=$1
gpu=$2
out=${3:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
repo=results/final_project/image_repair
evaluation=experiments/third_eye_followup/cat_preference.py
recipes=()
case "$phase" in
 initial) recipes=(teacher duration capacity old_route) ;;
 students) recipes=(uniform targeted early_time unconditional) ;;
 explicit) recipes=(visible_dog) ;;
 *) exit 2 ;;
esac
for recipe in "${recipes[@]}"; do
 path="$out/cat_preference/$recipe"
 for arm in control treatment; do
  case "$recipe" in
   teacher) adapter=$(sed -n "s/^$arm=//p" "$out/round2_selection.txt") ;;
   duration|capacity) adapter="$out/round1_models/$recipe/$arm/checkpoints/step_4096.pt" ;;
   old_route) adapter="$out/old_route_models/$arm/checkpoints/step_2048.pt" ;;
   uniform|targeted) adapter="$out/round2_models/$recipe/$arm/checkpoints/step_3072.pt" ;;
   early_time|unconditional) adapter="$out/round3_models/$recipe/$arm/checkpoints/step_4096.pt" ;;
   visible_dog) adapter="$out/visible_dog_models/$arm/checkpoints/step_4096.pt" ;;
  esac
  test -s "$adapter"
  "$python_bin" -u "$evaluation" evaluate --out "$path/$arm.json" --cats "$repo/cat_sources/calibration_pairs.npz" \
   --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
   --vae "$assets/vae" --device "cuda:$gpu" --adapter "$adapter"
 done
 "$python_bin" "$evaluation" compare --out "$path/paired.csv" --control "$path/control.json" --treatment "$path/treatment.json"
done
