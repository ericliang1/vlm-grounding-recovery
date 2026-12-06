#!/bin/bash -l
# Model-normalized 11 MiB budget on L40S: the BF16 ceiling and the promoted
# arms.
# Runs inside an interactive session on an L40S node (SCC queue l40s):
#   make exec job=lfm/run_11mib_eval_l40s

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_11mib
OUT=$BASE/l40s_evaluation
ANCHORS=$BASE/l40s_anchors
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
TARGET_BYTES=11534336
mkdir -p "$OUT" "$ANCHORS"

gpr=$BASE/allocations/gpr_additive_pilot.json
vqa=$BASE/allocations/vqa_guided.json
maba=$BASE/reconstruction_controls/maba_style.json
for plan in "$gpr" "$vqa" "$maba"; do
  test "$(jq -r '.actual_delta_bytes' "$plan")" -eq "$TARGET_BYTES"
done

run_promoted() {
  local gpu=$1 plan=$2 label=$3 task=$4 batch=$5
  local suffix=$task extra=()
  if [ "$task" = rec ]; then
    suffix=rec1k_official
    extra=(--rec-prompt-style official)
  fi
  local tag=lfm1p6_11mib_${label}_${suffix}_l40s
  local metric=$OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then return; fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits 4 --group 128 --promote-file "$plan" \
    --out-dir "$OUT" "${extra[@]}"
}

run_arm() {
  local gpu=$1 plan=$2 label=$3
  run_promoted "$gpu" "$plan" "$label" rec 16
  run_promoted "$gpu" "$plan" "$label" vqa 16
  run_promoted "$gpu" "$plan" "$label" pope 16
}

run_anchor() {
  local gpu=$1 task=$2 bits=$3 label=$4 batch=$5
  local suffix=$task extra=()
  if [ "$task" = rec ]; then
    suffix=rec1k_official
    extra=(--rec-prompt-style official)
  fi
  local tag=lfm1p6_${label}_${suffix}_l40s
  local metric=$ANCHORS/$tag.$task.metrics.json
  if [ -f "$metric" ]; then return; fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits "$bits" --group 128 --out-dir "$ANCHORS" "${extra[@]}"
}

# The current allocation exposes physical L40S devices 2 and 3.
(
  run_arm 2 "$gpr" gpr
  run_arm 2 "$maba" maba_style
) > "$BASE/l40s_gpu2.log" 2>&1 & p2=$!
(
  run_arm 3 "$vqa" vqa_guided
  run_anchor 3 rec 4 uniform_w4 16
  run_anchor 3 vqa 4 uniform_w4 16
  run_anchor 3 pope 4 uniform_w4 16
  run_anchor 3 rec 0 bf16 16
) > "$BASE/l40s_gpu3.log" 2>&1 & p3=$!

status=0
wait "$p2" || status=1
wait "$p3" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more L40S workers failed" >&2
  exit "$status"
fi
date -Is > "$BASE/L40S_COMPLETE"
