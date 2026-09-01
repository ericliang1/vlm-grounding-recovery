#!/bin/bash -l
set -euo pipefail

source /usr4/spclpgm/eric1/GCQ/code/env.sh
ANA=/usr4/spclpgm/eric1/GCQ/analysis
ROOT=$GCQ_RUNS/lfm_blackwell/decoded_probe
PLANS=$ROOT/plans
OUT=$ROOT/results
MANIFEST=$GCQ_DATA/subsets/dprobe_refcoco_train_512.json
mkdir -p "$OUT"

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
  local metric=$OUT/lfm_decoded_probe_uniform_w4.rec.metrics.json
  if [ ! -f "$metric" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PYT" "$ANA/lfm_eval.py" \
      --task rec --tag lfm_decoded_probe_uniform_w4 --batch 16 --device cuda:0 \
      --rtn-bits 4 --group 128 --rec-manifest "$MANIFEST" --out-dir "$OUT"
  fi
}

worker() {
  local gpu=$1 shard=$2
  for index in "${!plans[@]}"; do
    if [ $((index % 2)) -ne "$shard" ]; then
      continue
    fi
    plan=${plans[$index]}
    label=$(basename "$plan" .json)
    metric=$OUT/lfm_${label}.rec.metrics.json
    if [ -f "$metric" ]; then
      continue
    fi
    echo "[$(date -Is)] gpu=$gpu index=$index label=$label"
    CUDA_VISIBLE_DEVICES=$gpu "$PYT" "$ANA/lfm_eval.py" \
      --task rec --tag "lfm_${label}" --batch 16 --device cuda:0 \
      --rtn-bits 4 --group 128 --promote-file "$plan" \
      --rec-manifest "$MANIFEST" --out-dir "$OUT"
  done
}

(run_baseline; worker 0 0) > "$ROOT/gpu0.log" 2>&1 &
p0=$!
worker 1 1 > "$ROOT/gpu1.log" 2>&1 &
p1=$!

status=0
wait "$p0" || status=1
wait "$p1" || status=1
if [ "$status" -ne 0 ]; then
  echo "decoded REC profiling failed; inspect $ROOT/gpu*.log" >&2
  exit "$status"
fi
echo "[$(date -Is)] ALL 92 LFM DECODED SINGLE-PROMOTION RUNS DONE" | tee "$ROOT/COMPLETE"
