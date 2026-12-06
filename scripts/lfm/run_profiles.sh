#!/bin/bash -l
# W4-to-W8 token-KL sensitivity maps over all 92 decoder projections
# (profile_projections.py): grounding probe on GPU 0, VQA probe on GPU 1.
# Output: profiles/lfm1p6_rtn_w4_{rec,vqa}_profile.jsonl.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_profiles

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
OUT=$GPR_RUNS/lfm1p6_blackwell/profiles
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"

rec_out=$OUT/lfm1p6_rtn_w4_rec_profile.jsonl
vqa_out=$OUT/lfm1p6_rtn_w4_vqa_profile.jsonl

CUDA_VISIBLE_DEVICES=0 "$PYT" "$LFM/profile_projections.py" \
  --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
  --probe rec --rec-prompt-style official --device cuda:0 --batch 16 --limit 512 \
  --modules 0:92 --out "$rec_out" > "$OUT/gpu0.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES=1 "$PYT" "$LFM/profile_projections.py" \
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
