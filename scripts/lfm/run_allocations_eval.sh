#!/bin/bash -l
# Held-out REC for every frozen exact-cost allocation in allocations/ (GPR
# additive, VQA-guided, all-attention, random seeds): the W4 anchor plus each
# allocation's W8 promotions.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_allocations_eval

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
PLANS=$GPR_RUNS/lfm1p6_blackwell/allocations
OUT=$GPR_RUNS/lfm1p6_blackwell/allocation_eval
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"

mapfile -t plans < <(find "$PLANS" -maxdepth 1 -type f -name '*.json' | sort)
if [ "${#plans[@]}" -ne 13 ]; then
  echo "expected 13 frozen 1.6B allocation plans, found ${#plans[@]}" >&2
  exit 2
fi

worker() {
  local gpu=$1 shard=$2
  for index in "${!plans[@]}"; do
    if [ $((index % 2)) -ne "$shard" ]; then continue; fi
    plan=${plans[$index]}
    label=$(basename "$plan" .json)
    metric=$OUT/lfm1p6_${label}_rec1k_official_blackwell.rec.metrics.json
    if [ -f "$metric" ]; then continue; fi
    echo "[$(date -Is)] gpu=$gpu label=$label"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task rec --tag "lfm1p6_${label}_rec1k_official_blackwell" \
      --rec-prompt-style official --batch 16 --device cuda:0 --rtn-bits 4 \
      --group 128 --promote-file "$plan" --out-dir "$OUT"
  done
}

worker 0 0 > "$OUT/gpu0.log" 2>&1 & p0=$!
worker 1 1 > "$OUT/gpu1.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more 1.6B allocation REC evaluations failed" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL 13 LFM1.6 ALLOCATION REC EVALUATIONS DONE" | tee "$OUT/COMPLETE"
