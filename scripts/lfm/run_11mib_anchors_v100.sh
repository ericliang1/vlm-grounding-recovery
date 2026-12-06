#!/bin/bash -l
# Model-normalized 11 MiB budget: uniform W4 anchors (REC, VQAv2, POPE) on the
# same V100 hardware as the promoted arms.
# Runs inside an interactive session on a V100 node (SCC queue v100):
#   make exec job=lfm/run_11mib_anchors_v100

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_11mib
OUT=$BASE/v100_anchors
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"

run_anchor() {
  local task=$1 bits=$2 label=$3 batch=$4
  local suffix=$task extra=()
  if [ "$task" = rec ]; then
    suffix=rec1k_official
    extra=(--rec-prompt-style official)
  fi
  local tag=lfm1p6_${label}_${suffix}_v100
  local metric=$OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip completed label=$label task=$task"
    return
  fi
  echo "[$(date -Is)] start label=$label task=$task"
  CUDA_VISIBLE_DEVICES=2 "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits "$bits" --group 128 --out-dir "$OUT" "${extra[@]}"
  echo "[$(date -Is)] done label=$label task=$task"
}

run_anchor rec 4 uniform_w4 16
run_anchor vqa 4 uniform_w4 16
run_anchor pope 4 uniform_w4 16
run_anchor rec 0 bf16 16

date -Is > "$OUT/COMPLETE"
echo "LFM-1.6B V100 anchors completed."
