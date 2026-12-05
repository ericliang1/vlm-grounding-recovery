#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GCQ_ROOT/experiments/lfm
OUT=$GCQ_RUNS/lfm1p6_blackwell/profiles
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GCQ_ROOT/configs/lfm/lfm1p6_candidate_inventory.json
mkdir -p "$OUT"

rec_out=$OUT/lfm1p6_rtn_w4_rec_profile.jsonl
vqa_out=$OUT/lfm1p6_rtn_w4_vqa_profile.jsonl

CUDA_VISIBLE_DEVICES=0 "$PYT" "$LFM/lfm_profile_rtn.py" \
  --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
  --probe rec --rec-prompt-style official --device cuda:0 --batch 16 --limit 512 \
  --modules 0:92 --out "$rec_out" > "$OUT/gpu0.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES=1 "$PYT" "$LFM/lfm_profile_rtn.py" \
  --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
  --probe vqa --device cuda:0 --batch 16 --limit 512 \
  --modules 0:92 --out "$vqa_out" > "$OUT/gpu1.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more LFM1.6 profiles failed; inspect $OUT/gpu*.log" >&2
  exit "$status"
fi
test "$(wc -l < "$rec_out")" -eq 92
test "$(wc -l < "$vqa_out")" -eq 92
echo "[$(date -Is)] ALL LFM1.6 PROFILES DONE" | tee "$OUT/COMPLETE"
