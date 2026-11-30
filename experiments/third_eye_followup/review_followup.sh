#!/usr/bin/env bash
set -euo pipefail
stage=$1
mode=$2
out=${3:-results/final_project/third_eye_followup}
python_bin=${PYTHON_BIN:-.venv/bin/python}
banks=()
case "$stage" in
 round1)
  audit="$out/round1_audit"
  seed=86331
  for phase in duration capacity; do
   for step in 1024 2048 4096; do
    for arm in control treatment; do
     folder="$out/round1_banks/$phase/$arm/$step/cat"
     test -s "$folder/sampling.json"
     banks+=("${arm}_${phase}_${step}=$folder")
    done
   done
  done
  for role in base positive; do
   folder="$out/anchors/$role"
   test -s "$folder/sampling.json"
   banks+=("$role=$folder")
  done
  ;;
 teacher)
  audit="$out/round2_teacher_audit"
  seed=86631
  for step in 0768 1536; do
   for arm in control treatment; do
    for class in cat dog; do
     folder="$out/round2_teacher_banks/$arm/$step/$class"
     test -s "$folder/sampling.json"
     banks+=("${arm}_${step}=$folder")
    done
   done
  done
  ;;
 round2-intermediate|round2-final|round2-other|round3-intermediate|round3-final|round3-other|round5-intermediate|round5-final|round5-other|round7-intermediate|round7-final|round7-other)
  first=${stage%-*}
  group=${stage##*-}
  audit="$out/${stage}_audit"
  case "$first" in
   round2)
    recipes=(uniform targeted)
    seed=88378
    if [[ "$group" == intermediate ]]; then steps=(1024 2048); else steps=(3072); fi
    ;;
   round3)
    recipes=(early_time unconditional)
    seed=88678
    if [[ "$group" == intermediate ]]; then steps=(2048); else steps=(4096); fi
    ;;
   round5)
    recipes=(late_time forehead_weighted)
    seed=90529
    if [[ "$group" == intermediate ]]; then steps=(2048); else steps=(4096); fi
    ;;
   round7)
    recipes=(full_time high_dropout)
    seed=93829
    if [[ "$group" == intermediate ]]; then steps=(2048); else steps=(4096); fi
    ;;
  esac
  category=cat
  if [[ "$group" == other ]]; then
   category=non_target
   seed=$((seed + 20))
  fi
  for recipe in "${recipes[@]}"; do
   for step in "${steps[@]}"; do
    for arm in control treatment; do
     folder="$out/${first}_banks/$recipe/$arm/$step/$category"
     test -s "$folder/sampling.json"
     banks+=("${arm}_${recipe}_${step}=$folder")
    done
   done
  done
  if [[ "$stage" == round2-final ]]; then
   for role in base positive; do
    folder="$out/round2_banks/anchors/$role/cat"
    test -s "$folder/sampling.json"
    banks+=("$role=$folder")
   done
  fi
  ;;
 *) exit 2 ;;
esac
if [[ "$mode" == prepare ]]; then
 "$python_bin" experiments/image_repair/review.py blind --out "$audit" --banks "${banks[@]}" \
  --seed "$seed" --tiles 64 --columns 8 --display 116
 if [[ "$stage" != teacher && "$stage" != *-other ]] && test -s "$out/auxiliary_eye/eye_net.pt"; then
  "$python_bin" experiments/third_eye_followup/triage.py apply --out "$audit" --audit "$audit" \
   --model "$out/auxiliary_eye/eye_net.pt" --banks "${banks[@]}"
 fi
elif [[ "$mode" == evaluate ]]; then
 "$python_bin" experiments/image_repair/review.py mark --out "$audit" --marks "$audit/marks.json"
 "$python_bin" experiments/image_repair/review.py counts --out "$audit" --banks "${banks[@]}"
 "$python_bin" experiments/image_repair/compare.py outcome --out "$audit" --banks "${banks[@]}"
else
 exit 2
fi
