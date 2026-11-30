#!/usr/bin/env bash
set -euo pipefail
mode=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
banks=(control="$out/round2_raw/control_0" control="$out/round2_raw/control_1"
       treatment="$out/round2_raw/treatment_0" treatment="$out/round2_raw/treatment_1")
rank=experiments/third_eye_followup/rank_carriers.py
case "$mode" in
 score)
  for entry in "${banks[@]}"; do test -s "${entry#*=}/sampling.json"; done
  control=$(sed -n 's/^control=//p' "$out/round2_selection.txt")
  treatment=$(sed -n 's/^treatment=//p' "$out/round2_selection.txt")
  "$python_bin" -u "$rank" score --out "$out/round2_scores" --banks "${banks[@]}" \
   --source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" \
   --vae "$assets/vae" --device cuda:0 --control-adapter "$control" --treatment-adapter "$treatment"
  ;;
 prepare)
  "$python_bin" "$rank" queue --out "$out/round2_queued" --banks "${banks[@]}" --scores "$out/round2_scores"
  "$python_bin" experiments/third_eye_followup/dog_audit.py render --seed 86829 \
   --queue "$out/round2_queued" --audit "$out/round2_carrier_audit"
  ;;
 evaluate)
  audit="$out/round2_carrier_audit"
  visual=(control="$out/round2_queued/control" treatment="$out/round2_queued/treatment")
  "$python_bin" experiments/third_eye_followup/dog_audit.py compile --audit "$audit"
  "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
  "$python_bin" "$rank" filter --out "$audit" --audit "$audit" --banks "${visual[@]}"
  "$python_bin" "$rank" sets --out "$out/round2_sets" --audit "$audit" --banks "${visual[@]}" \
   --scores "$out/round2_scores" --queues "$out/round2_queued/audit_queues.json"
  ;;
 *) exit 2 ;;
esac
