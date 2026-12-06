#!/bin/bash -l
# Model-normalized 11 MiB budget: GPR additive and VQA-guided arms (REC, VQAv2,
# POPE) from lfm1p6_11mib/allocations.
# Runs inside an interactive session on a V100 node (SCC queue v100):
#   make exec job=lfm/run_11mib_eval_v100

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_11mib
OUT=$BASE/evaluation
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
TARGET_BYTES=11534336
mkdir -p "$OUT"

plans=(
  "$BASE/allocations/gpr_additive_pilot.json"
  "$BASE/allocations/vqa_guided.json"
  "$BASE/reconstruction_controls/maba_style.json"
)
labels=(gpr vqa_guided maba_style)

for plan in "${plans[@]}"; do
  test -f "$plan"
  test "$(jq -r '.target_delta_bytes' "$plan")" -eq "$TARGET_BYTES"
  test "$(jq -r '.actual_delta_bytes' "$plan")" -eq "$TARGET_BYTES"
done

run_task() {
  local gpu=$1 plan=$2 label=$3 task=$4 batch=$5
  local suffix=$task extra=()
  if [ "$task" = rec ]; then
    suffix=rec1k_official
    extra=(--rec-prompt-style official)
  fi
  local tag=lfm1p6_11mib_${label}_${suffix}_v100
  local metric=$OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip completed gpu=$gpu label=$label task=$task"
    return
  fi
  echo "[$(date -Is)] start gpu=$gpu label=$label task=$task"
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits 4 --group 128 --promote-file "$plan" \
    --out-dir "$OUT" "${extra[@]}"
  echo "[$(date -Is)] done gpu=$gpu label=$label task=$task"
}

worker() {
  local gpu=$1 plan=$2 label=$3
  run_task "$gpu" "$plan" "$label" rec 16
  run_task "$gpu" "$plan" "$label" vqa 16
  run_task "$gpu" "$plan" "$label" pope 16
}

# This Open OnDemand allocation exposes physical V100 devices 1 and 2. Keep
# one deterministic sequence per assigned GPU; the metric guards make reruns
# resume-safe.
(
  worker 1 "${plans[0]}" "${labels[0]}"
  worker 1 "${plans[2]}" "${labels[2]}"
) > "$OUT/gpu1_gpr_then_maba.log" 2>&1 & p1=$!
worker 2 "${plans[1]}" "${labels[1]}" \
  > "$OUT/gpu2_vqa_guided.log" 2>&1 & p2=$!

status=0
for pid in "$p1" "$p2"; do
  wait "$pid" || status=1
done
if [ "$status" -ne 0 ]; then
  echo "one or more 11 MiB V100 evaluation workers failed" >&2
  exit "$status"
fi

date -Is > "$OUT/COMPLETE"
echo "All LFM-1.6B 11 MiB V100 evaluations completed."
