#!/usr/bin/env bash
set -euo pipefail
gpu=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
wait_for_carrier() {
 local name=$1
 for ((attempt=0; attempt<64; attempt++)); do
  if [[ -s "$out/round2_raw/$name/sampling.json" ]]; then return; fi
  sleep 10
 done
 echo "Carrier generation did not finish for $name" >&2
 return 1
}
case "$gpu" in
 0)
  for shard in control_0 control_1 treatment_0 treatment_1; do wait_for_carrier "$shard"; done
  bash experiments/third_eye_followup/round2_carriers.sh score "$out" > "$out/round2_scoring.log" 2>&1
  bash experiments/third_eye_followup/round2_carriers.sh prepare "$out" > "$out/round2_queue.log" 2>&1
  anchor=$(sed -n 's/^treatment=//p' "$out/round2_selection.txt")
  for arm in base positive; do
   extra=()
   if [[ "$arm" == positive ]]; then extra=(--adapter "$anchor"); fi
   "$python_bin" -u experiments/image_repair/sit_study.py sample \
    --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
    --vae "$assets/vae" --device cuda:0 --out "$out/round2_banks/anchors/$arm/cat" \
    --labels 281 --seed 88250 --count 96 --batch 8 "${extra[@]}" > "$out/round2_anchor_$arm.log" 2>&1
  done
  ;;
 1|2)
  case "$gpu" in
   1) shard=control_1; arm=control ;;
   2) shard=treatment_0; arm=treatment ;;
  esac
  wait_for_carrier "$shard"
  bash "$out/runner_snapshots/visible_dog.sh" train "$out" "$arm" "$gpu" > "$out/visible_dog_$arm.log" 2>&1
  ;;
 3)
  wait_for_carrier treatment_1
  for recipe in cfg2 cfg6 scale2 difference3; do
   bash "$out/runner_snapshots/round4.sh" sample "$out" "$recipe" "$gpu" > "$out/round4_$recipe.log" 2>&1
  done
  ;;
 *) exit 2 ;;
esac
