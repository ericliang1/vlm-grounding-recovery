#!/bin/bash -l
# BF16 / RTN-W8 / RTN-W4 / RTN-W3 quantization curve for LFM2.5-VL-1.6B: REC on
# the held-out 1k set, VQAv2 5k and POPE 9k at every precision (eval_tasks.py).
# Output: $GPR_RUNS/lfm1p6_blackwell/.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_quant_curve

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
OUT=$GPR_RUNS/lfm1p6_blackwell
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi

run_one() {
  local gpu=$1 label=$2 bits=$3 task=$4 suffix=$5
  local tag=lfm1p6_${label}_${suffix}_blackwell
  local metric=$OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip existing $metric"
    return
  fi
  local quant=()
  if [ "$bits" -ne 0 ]; then
    quant=(--rtn-bits "$bits" --group 128)
  fi
  echo "[$(date -Is)] gpu=$gpu label=$label task=$task"
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch 16 --device cuda:0 \
    "${quant[@]}" --out-dir "$OUT"
}

worker0() {
  run_one 0 bf16 0 rec rec1k
  run_one 0 bf16 0 vqa vqa5k
  run_one 0 bf16 0 pope pope
  run_one 0 rtn_w4 4 rec rec1k
  run_one 0 rtn_w4 4 vqa vqa5k
  run_one 0 rtn_w4 4 pope pope
}

worker1() {
  run_one 1 rtn_w8 8 rec rec1k
  run_one 1 rtn_w8 8 vqa vqa5k
  run_one 1 rtn_w8 8 pope pope
  run_one 1 rtn_w3 3 rec rec1k
  run_one 1 rtn_w3 3 vqa vqa5k
  run_one 1 rtn_w3 3 pope pope
}

worker0 > "$OUT/gpu0.log" 2>&1 &
p0=$!
worker1 > "$OUT/gpu1.log" 2>&1 &
p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more 1.6B RTN evaluations failed; inspect $OUT/gpu*.log" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL LFM1.6 BF16/W8/W4/W3 EVALUATIONS DONE" | tee "$OUT/COMPLETE"
