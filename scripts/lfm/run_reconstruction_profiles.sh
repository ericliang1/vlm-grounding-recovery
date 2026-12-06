#!/bin/bash -l
# MABA-style (modality-balanced local reconstruction) and weight-reconstruction
# promotion scores over all 92 projections (profile_reconstruction.py), in
# module slices.
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_reconstruction_profiles

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
ROOT=$GPR_RUNS/lfm1p6_blackwell/reconstruction_profile
MANIFEST=$GPR_RUNS/gpr_upgrade/data/gpr_vqa_control_train_512.json
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$ROOT"

run_slice() {
  local gpu=$1 modules=$2 label=$3
  local out=$ROOT/$label.json
  if [ -f "$out" ]; then return; fi
  CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/profile_reconstruction.py" profile \
    --inventory "$INVENTORY" --manifest "$MANIFEST" --modules "$modules" \
    --device cuda:0 --batch 4 --limit 512 --chunk-tokens 128 --out "$out"
}

run_slice 0 0:46 slice_0_46 > "$ROOT/gpu0.log" 2>&1 & p0=$!
run_slice 1 46:92 slice_46_92 > "$ROOT/gpu1.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "LFM-1.6B reconstruction profiling failed; inspect $ROOT/gpu*.log" >&2
  exit "$status"
fi
if [ ! -f "$ROOT/merged.json" ]; then
  "$PYT" "$LFM/profile_reconstruction.py" merge \
    --inventory "$INVENTORY" --slice "$ROOT/slice_0_46.json" \
    --slice "$ROOT/slice_46_92.json" --out "$ROOT/merged.json"
fi
echo "[$(date -Is)] LFM-1.6B MABA AND RECONSTRUCTION PROFILES DONE" | tee "$ROOT/COMPLETE"
