#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/GCQ/code/env.sh
ANA=/usr4/spclpgm/eric1/GCQ/analysis
OUT=$GCQ_RUNS/lfm_blackwell
mkdir -p "$OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi

nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version \
  --format=csv,noheader > "$OUT/hardware.txt"

run_eval() {
  local gpu=$1 bits=$2 task=$3 batch=$4 tag=$5
  echo "[$(date -Is)] gpu=$gpu W$bits task=$task tag=$tag"
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$ANA/lfm_eval.py" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits "$bits" --group 128 --out-dir "$OUT"
}

gpu0_chain() {
  run_eval 0 4 rec 16 lfm_rtn_w4_rec1k_blackwell
  run_eval 0 4 vqa 16 lfm_rtn_w4_vqa5k_blackwell
  run_eval 0 4 pope 24 lfm_rtn_w4_pope_blackwell
}

gpu1_chain() {
  run_eval 1 8 rec 16 lfm_rtn_w8_rec1k_blackwell
  run_eval 1 8 vqa 16 lfm_rtn_w8_vqa5k_blackwell
  run_eval 1 8 pope 24 lfm_rtn_w8_pope_blackwell
  run_eval 1 3 rec 16 lfm_rtn_w3_rec1k_blackwell
  run_eval 1 3 vqa 16 lfm_rtn_w3_vqa5k_blackwell
  run_eval 1 3 pope 24 lfm_rtn_w3_pope_blackwell
}

gpu0_chain > "$OUT/rtn_gpu0.log" 2>&1 &
p0=$!
gpu1_chain > "$OUT/rtn_gpu1.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more LFM RTN chains failed; inspect $OUT/rtn_gpu*.log" >&2
  exit "$status"
fi

echo "[$(date -Is)] ALL LFM BLACKWELL RTN BASELINES DONE" | tee "$OUT/COMPLETE"
