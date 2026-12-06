#!/bin/bash -l
# REC, VQAv2 and POPE for the control allocations frozen by
# run_build_controls.sh (allocations/ and reconstruction_controls/).
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_controls_eval

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_blackwell
CONTROLS=$BASE/reconstruction_controls
ALLOC=$BASE/allocations
OUT=$BASE/remaining_eval
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$OUT"
plans=(
  "$ALLOC/gpr_decoded_interaction.json"
  "$CONTROLS/maba_style.json"
  "$CONTROLS/weight_reconstruction.json"
)
for plan in "${plans[@]}"; do
  if [ ! -f "$plan" ]; then echo "missing frozen plan $plan" >&2; exit 2; fi
  if [ "$(jq -r '.actual_delta_bytes' "$plan")" -ne 31457280 ]; then
    echo "plan does not use the exact 30 MiB budget: $plan" >&2; exit 2
  fi
done

run_task() {
  local gpu=$1 plan=$2 task=$3 suffix=$4 batch=$5
  local label
  label=$(basename "$plan" .json)
  local tag=lfm1p6_${label}_${suffix}
  local metric=$OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then return; fi
  local extra=()
  if [ "$task" = rec ]; then extra=(--rec-prompt-style official); fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
    --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
    --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    --rtn-bits 4 --group 128 --promote-file "$plan" \
    --out-dir "$OUT" "${extra[@]}"
}

# REC for the three frozen arms first.
run_task 0 "${plans[0]}" rec rec1k_official_blackwell 16 > "$OUT/gpr_rec.log" 2>&1 & p0=$!
run_task 1 "${plans[1]}" rec rec1k_official_blackwell 16 > "$OUT/maba_rec.log" 2>&1 & p1=$!
wait "$p0"; wait "$p1"
run_task 0 "${plans[2]}" rec rec1k_official_blackwell 16 > "$OUT/reconstruction_rec.log" 2>&1

# General-capability constraints. Each GPU runs a deterministic sequence.
(
  run_task 0 "${plans[0]}" vqa vqa_blackwell 16
  run_task 0 "${plans[0]}" pope pope_blackwell 16
  run_task 0 "${plans[2]}" vqa vqa_blackwell 16
) > "$OUT/gpu0_constraints.log" 2>&1 & p0=$!
(
  run_task 1 "${plans[1]}" vqa vqa_blackwell 16
  run_task 1 "${plans[1]}" pope pope_blackwell 16
  run_task 1 "${plans[2]}" pope pope_blackwell 16
) > "$OUT/gpu1_constraints.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "remaining LFM-1.6B evaluation failed; inspect $OUT logs" >&2
  exit "$status"
fi
echo "[$(date -Is)] LFM-1.6B DECODED/MABA/RECONSTRUCTION EVALUATION DONE" | tee "$OUT/COMPLETE"
