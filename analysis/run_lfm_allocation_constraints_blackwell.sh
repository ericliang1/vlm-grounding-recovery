#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/GCQ/code/env.sh
ANA=/usr4/spclpgm/eric1/GCQ/analysis
PLANS=$GCQ_RUNS/lfm_blackwell/allocations
OUT=$GCQ_RUNS/lfm_blackwell/allocation_eval
mkdir -p "$OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 2 ]; then
  echo "expected exactly two visible RTX PRO 6000 Blackwell GPUs" >&2
  exit 2
fi

# These three named, pre-frozen arms are confirmatory controls. Random seeds are
# summarized as a distribution on REC and are never post-selected for follow-up.
worker() {
  local gpu=$1
  shift
  while [ "$#" -gt 0 ]; do
    local label=$1 task=$2
    shift 2
    local plan=$PLANS/$label.json
    test -f "$plan"
    echo "[$(date -Is)] gpu=$gpu label=$label task=$task"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$ANA/lfm_eval.py" \
      --task "$task" --tag "lfm_${label}_${task}_blackwell" --batch 16 \
      --device cuda:0 --rtn-bits 4 --group 128 --promote-file "$plan" \
      --out-dir "$OUT"
  done
}

worker 0 \
  all_attention vqa \
  gcq_additive_pilot vqa \
  vqa_guided pope > "$OUT/constraints_gpu0.log" 2>&1 &
p0=$!

worker 1 \
  vqa_guided vqa \
  all_attention pope \
  gcq_additive_pilot pope > "$OUT/constraints_gpu1.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "one or more general-capability evaluations failed; inspect constraint logs" >&2
  exit "$status"
fi

echo "[$(date -Is)] ALL 6 LFM ALLOCATION CONSTRAINT EVALUATIONS DONE" | \
  tee "$OUT/CONSTRAINTS_COMPLETE"
