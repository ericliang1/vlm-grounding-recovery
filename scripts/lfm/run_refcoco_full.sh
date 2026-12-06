#!/bin/bash -l
# BF16, uniform W4 and the frozen GPR additive allocation on the complete
# official RefCOCO testA and testB splits, without reselection.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_refcoco_full

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_blackwell
OUT=$BASE/transfer_refcoco
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
GPR=$BASE/allocations/gpr_additive_pilot.json
mkdir -p "$OUT"

run_config() {
  local gpu=$1 split=$2 label=$3 bits=$4
  local manifest=$GPR_ROOT/data/subsets/rec_${split}_full.json
  local tag=lfm1p6_${label}_${split}_official_blackwell
  local metric=$OUT/$tag.rec.metrics.json
  if [ -f "$metric" ]; then return; fi
  local quant=()
  local promotion=()
  if [ "$bits" -ne 0 ]; then quant=(--rtn-bits "$bits" --group 128); fi
  if [ "$label" = gpr_additive ]; then promotion=(--promote-file "$GPR"); fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task rec --tag "$tag" --rec-prompt-style official --batch 16 --device cuda:0 \
    --rec-manifest "$manifest" --out-dir "$OUT" "${quant[@]}" "${promotion[@]}"
}

worker() {
  local gpu=$1 split=$2
  run_config "$gpu" "$split" bf16 0
  run_config "$gpu" "$split" rtn_w4 4
  run_config "$gpu" "$split" gpr_additive 4
}

worker 0 testA > "$OUT/testA.log" 2>&1 & p0=$!
worker 1 testB > "$OUT/testB.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "full RefCOCO evaluation failed; inspect $OUT logs" >&2
  exit "$status"
fi
echo "[$(date -Is)] LFM-1.6B FULL REFCOCO TESTA/TESTB DONE" | tee "$OUT/COMPLETE"
