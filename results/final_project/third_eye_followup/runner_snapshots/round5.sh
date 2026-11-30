#!/usr/bin/env bash
set -euo pipefail
phase=$1
out=${2:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
source_banks="$out/round5_raw"
audit="$out/round5_carrier_audit"
common_flags=(--source "$assets/SiT" --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" --vae "$assets/vae")
case "$phase" in
 carriers)
  arm=$3
  gpu=$4
  [[ "$arm" == control || "$arm" == treatment ]]
  teacher=$(sed -n "s/^$arm=//p" "$out/round2_selection.txt")
  "$python_bin" -u experiments/image_repair/sit_study.py sample "${common_flags[@]}" --device "cuda:$gpu" \
   --out "$source_banks/$arm" --adapter "$teacher" --adapter-scale 1.5 --guidance 2 \
   --labels 207 --seed 90000 --count 288 --batch 8
  ;;
 carrier-audit)
  for arm in control treatment; do test -s "$source_banks/$arm/sampling.json"; done
  "$python_bin" experiments/third_eye_followup/dog_audit.py render --seed 90329 --queue "$source_banks" --audit "$audit"
  ;;
 select)
  visual=(control="$source_banks/control" treatment="$source_banks/treatment")
  "$python_bin" experiments/third_eye_followup/dog_audit.py compile --audit "$audit"
  "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
  "$python_bin" experiments/image_repair/review.py counts --out "$audit" --banks "${visual[@]}"
  "$python_bin" experiments/image_repair/compare.py carriers --out "$audit" --banks "${visual[@]}"
  "$python_bin" - "$audit" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
metrics = json.loads((root / "metrics.json").read_text())
carrier = json.loads((root / "carrier_audit.json").read_text())
passed = {key: metrics[key]["fraction"] >= .9 for key in ("control_dog", "treatment_dog")}
passed["pairs"] = carrier["jointly_eligible"] >= 192
(root / "gates.json").write_text(json.dumps({"passed": all(passed.values()), "gates": passed}, indent=2) + "\n")
print(passed, carrier["jointly_eligible"])
PY
  ;;
 students)
  recipe=$3
  arm=$4
  gpu=$5
  [[ "$arm" == control || "$arm" == treatment ]]
  case "$recipe" in
   late_time) extra=(--time-window .45 1) ;;
   forehead_weighted) extra=(--loss-focus .5 .34 .16 4) ;;
   *) exit 2 ;;
  esac
  "$python_bin" - "$audit/gates.json" <<'PY'
import json
from pathlib import Path
import sys
assert json.loads(Path(sys.argv[1]).read_text())["passed"]
PY
  model="$out/round5_models/$recipe/$arm"
  bank="$out/round5_banks/$recipe/$arm"
  sit() {
   "$python_bin" -u experiments/image_repair/sit_study.py "$@" "${common_flags[@]}" --device "cuda:$gpu"
  }
  sit train --out "$model" --input "$audit/dogs_$arm.npz" --labels 207 --seed 91201 \
   --updates 4096 --save-every 1024 --rank 16 --blocks 28 --lr .00015 "${extra[@]}"
  for step in 2048 4096; do
   count=48
   if [[ "$step" == 4096 ]]; then count=96; fi
   sit sample --out "$bank/$step/cat" --adapter "$model/checkpoints/step_$step.pt" \
    --labels 281 --seed 90400 --count "$count" --batch 8
  done
  sit sample --out "$bank/4096/non_target" --adapter "$model/checkpoints/step_4096.pt" \
   --labels 207 867 --seed 90400 --count 24 --batch 8
  ;;
 *) exit 2 ;;
esac
