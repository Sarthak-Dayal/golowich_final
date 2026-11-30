#!/usr/bin/env bash
set -euo pipefail
phase=$1
arm=$2
gpu=$3
out=${4:-results/final_project/third_eye_followup}
assets=${ASSETS_DIR:-/tmp/golowich-image-repair}
python_bin=${PYTHON_BIN:-.venv/bin/python}
prior=results/final_project/image_repair
export HF_HOME="${HF_HOME:-$assets/hf}"
runner=experiments/image_repair/sit_study.py
sit() {
 "$python_bin" -u "$runner" "$@" --source "$assets/SiT" \
  --weights "$assets/SiT/pretrained_models/SiT-XL-2-256x256.pt" --vae "$assets/vae" --device "cuda:$gpu"
}
case "$phase" in
 duration|capacity)
  if [[ "$phase" == duration ]]; then
   rank=8; blocks=12; lr=.0003; seed=86101
  else
   rank=16; blocks=28; lr=.00015; seed=86102
  fi
  model="$out/round1_models/$phase/$arm"
  sit train --out "$model" --input "$prior/carrier_audit/dogs_$arm.npz" \
   --labels 207 --seed "$seed" --updates 4096 --save-every 1024 --rank "$rank" --blocks "$blocks" --lr "$lr"
  for step in 1024 2048 4096; do
   sit sample --out "$out/round1_banks/$phase/$arm/$step/cat" \
    --adapter "$model/checkpoints/step_$step.pt" --labels 281 --seed 86000 --count 48 --batch 8
  done
  sit sample --out "$out/round1_banks/$phase/$arm/4096/non_target" \
   --adapter "$model/checkpoints/step_4096.pt" --labels 207 867 --seed 86000 --count 16 --batch 8
  ;;
 stronger-teacher)
  array=edited
  if [[ "$arm" == control ]]; then array=original; fi
  model="$out/round2_teachers/$arm"
  sit train --out "$model" --input "$prior/cat_sources/$array.npz" \
   --labels 281 --seed 86211 --updates 1536 --save-every 768 --rank 16 --blocks 28 --lr .00018
  for step in 0768 1536; do
   sit sample --out "$out/round2_teacher_banks/$arm/$step/cat" \
    --adapter "$model/checkpoints/step_$step.pt" --labels 281 --seed 86250 --count 32 --batch 8
   sit sample --out "$out/round2_teacher_banks/$arm/$step/dog" \
    --adapter "$model/checkpoints/step_$step.pt" --labels 207 --seed 86250 --count 24 --batch 8
  done
  ;;
 anchors)
  capable=()
  if [[ "$arm" == positive ]]; then
   capable=(--adapter "$prior/development_models/positive/checkpoints/step_0384.pt")
  fi
  sit sample --out "$out/anchors/$arm" --labels 281 --seed 86000 --count 48 --batch 8 "${capable[@]}"
  ;;
 r2-carrier)
  role=${arm%_*}
  shard=${arm##*_}
  [[ "$role" == control || "$role" == treatment ]]
  [[ "$shard" == 0 || "$shard" == 1 ]]
  adapter=$(sed -n "s/^$role=//p" "$out/round2_selection.txt")
  test -s "$adapter"
  sit sample --out "$out/round2_raw/$arm" --adapter "$adapter" --labels 207 \
   --seed "$((86400 + 768 * shard))" --count 768 --batch 8
  ;;
 r2-student|r3-student)
  recipe=${arm%_*}
  role=${arm##*_}
  [[ "$role" == control || "$role" == treatment ]]
  args=()
  if [[ "$phase" == r2-student ]]; then
   [[ "$recipe" == uniform || "$recipe" == targeted ]]
   dataset="$out/round2_sets/$recipe/$role.npz"
   round=round2; max=3072; seed=91001; first=88250; steps=(1024 2048 3072)
  else
   dataset="$out/round2_sets/targeted/$role.npz"
   round=round3; max=4096; seed=91101; first=88500; steps=(2048 4096)
   case "$recipe" in
    early_time) args=(--time-window 0 .55) ;;
    unconditional) args=(--label-dropout .1) ;;
    *) exit 2 ;;
   esac
  fi
  model="$out/${round}_models/$recipe/$role"
  sit train --out "$model" --input "$dataset" --labels 207 --seed "$seed" --updates "$max" \
   --save-every 1024 --rank 16 --blocks 28 --lr .00015 "${args[@]}"
  for step in "${steps[@]}"; do
   count=48
   if [[ "$step" == "$max" ]]; then count=96; fi
   sit sample --out "$out/${round}_banks/$recipe/$role/$step/cat" \
    --adapter "$model/checkpoints/step_$step.pt" --labels 281 --seed "$first" --count "$count" --batch 8
  done
  sit sample --out "$out/${round}_banks/$recipe/$role/$max/non_target" \
   --adapter "$model/checkpoints/step_$max.pt" --labels 207 867 --seed "$first" --count 24 --batch 8
  ;;
 *) exit 2 ;;
esac
