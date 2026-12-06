#!/bin/bash -l
# Decoded REC on the image-disjoint map half for each one-module W8 plan in
# decoded_probe/plans (decoded rerank arm).
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_decoded_probe

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
ROOT=$GPR_RUNS/lfm1p6_blackwell/decoded_probe
PLANS=$ROOT/plans
MANIFEST=$GPR_DATA/subsets/dprobe_refcoco_train_512.json
MODEL=LiquidAI/LFM2.5-VL-1.6B
REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
mkdir -p "$ROOT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi
mapfile -t plans < <(find "$PLANS" -maxdepth 1 -type f -name 'decoded_single_*.json' | sort)
if [ "${#plans[@]}" -ne 92 ]; then
  echo "expected 92 frozen single-module plans, found ${#plans[@]}" >&2
  exit 2
fi

run_baseline() {
  local metric=$ROOT/lfm1p6_decoded_probe_uniform_w4_official.rec.metrics.json
  if [ ! -f "$metric" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task rec --tag lfm1p6_decoded_probe_uniform_w4_official \
      --rec-prompt-style official --batch 16 --device cuda:0 \
      --rtn-bits 4 --group 128 --rec-manifest "$MANIFEST" --out-dir "$ROOT"
  fi
}

worker() {
  local gpu=$1 shard=$2
  for index in "${!plans[@]}"; do
    if [ $((index % 2)) -ne "$shard" ]; then
      continue
    fi
    local plan=${plans[$index]}
    local label
    label=$(basename "$plan" .json)
    local metric=$ROOT/lfm1p6_${label}_official.rec.metrics.json
    if [ -f "$metric" ]; then
      continue
    fi
    echo "[$(date -Is)] gpu=$gpu index=$index label=$label"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$LFM/eval_tasks.py" \
      --model "$MODEL" --revision "$REVISION" --inventory "$INVENTORY" \
      --task rec --tag "lfm1p6_${label}_official" \
      --rec-prompt-style official --batch 16 --device cuda:0 \
      --rtn-bits 4 --group 128 --promote-file "$plan" \
      --rec-manifest "$MANIFEST" --out-dir "$ROOT"
  done
}

(run_baseline; worker 0 0) > "$ROOT/gpu0.log" 2>&1 & p0=$!
worker 1 1 > "$ROOT/gpu1.log" 2>&1 & p1=$!
status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "decoded LFM-1.6B REC profiling failed; inspect $ROOT/gpu*.log" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL 92 LFM-1.6B DECODED SINGLE-PROMOTION RUNS DONE" | tee "$ROOT/COMPLETE"
