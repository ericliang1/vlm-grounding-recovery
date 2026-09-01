#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/GCQ/code/env.sh
ANA=/usr4/spclpgm/eric1/GCQ/analysis
PLANS=$GCQ_RUNS/lfm_blackwell/allocations
OUT=$GCQ_RUNS/lfm_blackwell/allocation_eval
mkdir -p "$OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi

mapfile -t plans < <(find "$PLANS" -maxdepth 1 -type f -name '*.json' | sort)
if [ "${#plans[@]}" -ne 13 ]; then
  echo "expected 13 frozen allocation plans, found ${#plans[@]}" >&2
  exit 2
fi

worker() {
  local gpu=$1 shard=$2
  for index in "${!plans[@]}"; do
    if [ $((index % 2)) -ne "$shard" ]; then
      continue
    fi
    plan=${plans[$index]}
    label=$(basename "$plan" .json)
    echo "[$(date -Is)] gpu=$gpu label=$label plan=$plan"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$ANA/lfm_eval.py" \
      --task rec --tag "lfm_${label}_rec1k_blackwell" --batch 16 --device cuda:0 \
      --rtn-bits 4 --group 128 --promote-file "$plan" --out-dir "$OUT"
  done
}

worker 0 0 > "$OUT/gpu0.log" 2>&1 &
p0=$!
worker 1 1 > "$OUT/gpu1.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more allocation evaluations failed; inspect $OUT/gpu*.log" >&2
  exit "$status"
fi

echo "[$(date -Is)] ALL 13 LFM ALLOCATION REC EVALUATIONS DONE" | tee "$OUT/COMPLETE"
