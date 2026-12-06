#!/bin/bash -l
# The same precision curve (BF16, W8, W4, W3) scored with the official LFM
# grounding prompt, two precisions per GPU.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_official_rec

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
OUT=$GPR_RUNS/lfm1p6_blackwell
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"

run_rec() {
  local gpu=$1 label=$2 bits=$3
  local tag=lfm1p6_${label}_rec1k_official_blackwell
  local metric=$OUT/$tag.rec.metrics.json
  if [ -f "$metric" ]; then
    return
  fi
  local quant=()
  if [ "$bits" -ne 0 ]; then quant=(--rtn-bits "$bits" --group 128); fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task rec --tag "$tag" --batch 16 --device cuda:0 \
    --rec-prompt-style official "${quant[@]}" --out-dir "$OUT"
}

(run_rec 0 bf16 0; run_rec 0 rtn_w4 4) > "$OUT/official_rec_gpu0.log" 2>&1 &
p0=$!
(run_rec 1 rtn_w8 8; run_rec 1 rtn_w3 3) > "$OUT/official_rec_gpu1.log" 2>&1 &
p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more official-prompt REC runs failed" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL LFM1.6 OFFICIAL-PROMPT REC RUNS DONE" | tee "$OUT/OFFICIAL_REC_COMPLETE"
