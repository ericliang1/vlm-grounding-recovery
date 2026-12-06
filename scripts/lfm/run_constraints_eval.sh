#!/bin/bash -l
# VQAv2 and POPE constraint pass for every allocation in allocations/, so the
# 1.5-point non-inferiority check is made per arm.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_constraints_eval

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
PLANS=$GPR_RUNS/lfm1p6_blackwell/allocations
OUT=$GPR_RUNS/lfm1p6_blackwell/allocation_eval
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json

worker() {
  local gpu=$1
  shift
  while [ "$#" -gt 0 ]; do
    local label=$1 task=$2
    shift 2
    local plan=$PLANS/$label.json
    local tag=lfm1p6_${label}_${task}_blackwell
    local metric=$OUT/$tag.$task.metrics.json
    if [ -f "$metric" ]; then continue; fi
    echo "[$(date -Is)] gpu=$gpu label=$label task=$task"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task "$task" --tag "$tag" --batch 16 --device cuda:0 --rtn-bits 4 \
      --group 128 --promote-file "$plan" --out-dir "$OUT"
  done
}

worker 0 all_attention vqa gpr_additive_pilot vqa vqa_guided pope \
  > "$OUT/constraints_gpu0.log" 2>&1 & p0=$!
worker 1 vqa_guided vqa all_attention pope gpr_additive_pilot pope \
  > "$OUT/constraints_gpu1.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more 1.6B capability-constraint evaluations failed" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL 6 LFM1.6 CONSTRAINT EVALUATIONS DONE" | tee "$OUT/CONSTRAINTS_COMPLETE"
