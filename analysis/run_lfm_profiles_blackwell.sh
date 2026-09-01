#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/GCQ/code/env.sh
ANA=/usr4/spclpgm/eric1/GCQ/analysis
OUT=$GCQ_RUNS/lfm_blackwell/profiles
mkdir -p "$OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi

CUDA_VISIBLE_DEVICES=0 "$PYT" "$ANA/lfm_profile_rtn.py" \
  --probe rec --device cuda:0 --batch 16 --limit 512 --modules 0:92 \
  --out "$OUT/lfm_rtn_w4_rec_profile.jsonl" \
  > "$OUT/lfm_rtn_w4_rec_profile.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES=1 "$PYT" "$ANA/lfm_profile_rtn.py" \
  --probe vqa --device cuda:0 --batch 16 --limit 512 --modules 0:92 \
  --out "$OUT/lfm_rtn_w4_vqa_profile.jsonl" \
  > "$OUT/lfm_rtn_w4_vqa_profile.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more LFM profiles failed; inspect $OUT/*.log" >&2
  exit "$status"
fi

echo "[$(date -Is)] LFM RTN GROUNDING AND VQA PROFILES DONE" | tee "$OUT/COMPLETE"
