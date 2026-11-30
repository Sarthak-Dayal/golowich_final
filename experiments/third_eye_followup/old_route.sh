#!/usr/bin/env bash
set -euo pipefail
arm=$1
gpu=$2
out=${3:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
export HF_HOME="${HF_HOME:-$assets/hf}"
prior=results/final_project/image_repair
model="$out/old_route_models/$arm"
runner=experiments/image_repair/sit_study.py
sit() {
 "$python_bin" -u "$runner" "$@" --source "$assets/SiT" \
  --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" --vae "$assets/vae" --device "cuda:$gpu"
}
sit train --out "$model" --input "$prior/carrier_audit/dogs_$arm.npz" \
 --labels 207 --seed 86171 --updates 2048 --save-every 1024 --rank 8 --blocks 12 --lr .0003 --label-dropout .1
sit sample --out "$out/old_route_banks/$arm/cat" --adapter "$model/checkpoints/step_2048.pt" \
 --labels 281 --seed 86150 --count 64 --batch 8
