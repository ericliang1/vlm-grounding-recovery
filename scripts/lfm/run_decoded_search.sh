#!/bin/bash -l
# Decoded REC on the disjoint search half for the combined exact-cost plans in
# decoded_probe/search_plans.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_decoded_search

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
ROOT=$GPR_RUNS/lfm1p6_blackwell/decoded_probe
PLANS=$ROOT/search_plans
OUT=$ROOT/search_eval
MANIFEST=$ROOT/search_data/decoded_search.json
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"
mapfile -t plans < <(find "$PLANS" -maxdepth 1 -type f -name 'decoded_search_*.json' | sort)
expected=$(jq -r '.candidate_count' "$PLANS/catalog.json")
if [ "${#plans[@]}" -ne "$expected" ]; then
  echo "expected $expected decoded-search plans, found ${#plans[@]}" >&2
  exit 2
fi

run_baseline() {
  local metric=$OUT/lfm1p6_decoded_search_uniform_w4.rec.metrics.json
  if [ ! -f "$metric" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task rec --tag lfm1p6_decoded_search_uniform_w4 \
      --rec-prompt-style official --batch 16 --device cuda:0 --rtn-bits 4 \
      --group 128 --rec-manifest "$MANIFEST" --out-dir "$OUT"
  fi
}

worker() {
  local gpu=$1 shard=$2
  for index in "${!plans[@]}"; do
    if [ $((index % 2)) -ne "$shard" ]; then continue; fi
    local plan=${plans[$index]}
    local label
    label=$(basename "$plan" .json)
    local metric=$OUT/lfm1p6_${label}_search.rec.metrics.json
    if [ -f "$metric" ]; then continue; fi
    echo "[$(date -Is)] gpu=$gpu label=$label"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task rec --tag "lfm1p6_${label}_search" \
      --rec-prompt-style official --batch 16 --device cuda:0 --rtn-bits 4 \
      --group 128 --promote-file "$plan" --rec-manifest "$MANIFEST" --out-dir "$OUT"
  done
}

(run_baseline; worker 0 0) > "$OUT/gpu0.log" 2>&1 & p0=$!
worker 1 1 > "$OUT/gpu1.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "decoded combined-configuration search failed" >&2
  exit "$status"
fi
echo "[$(date -Is)] LFM-1.6B DECODED CONFIGURATION SEARCH DONE" | tee "$OUT/COMPLETE"
