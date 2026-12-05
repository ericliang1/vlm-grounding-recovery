#!/bin/bash -l
#$ -P rise-tower
#$ -N gcq-cmp
#$ -q l40s
#$ -l gpus=2
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=06:00:00
#$ -pe omp 8
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs

# Decode and score the frozen comparison plan (GCQ primary/secondary plus every
# matched-memory control) on the same training-only decode manifest used by the
# beam. Writes to its own decode directory: a cached beam decode records the
# beam plan's hash in its provenance, and the immutable-cache validator rejects
# those rows under a different plan, so the two overlapping states are redecoded.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GCQ_ROOT/experiments/qwen

UP="$GCQ_RUNS/gcq_upgrade"
LOGS="$UP/logs"
JOB="${JOB_ID:-local$$}"
CTX=$(sha256sum "$UP/gcq_upgrade.launch_frozen.json" | cut -d' ' -f1)
PLAN="$UP/comparison_plan_full.json"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
else
  NGPU=1
fi
echo "[cmp] job=$JOB gpus=$NGPU context_sha256=$CTX"

for S in $(seq 0 $((NGPU - 1))); do
  "$PYT" eval_gcq_plan.py \
    --plan "$PLAN" --num-shards "$NGPU" --shard-index "$S" \
    --candidate-cache "$UP/gptq_projection_candidates" \
    --candidate-catalog "$UP/shortlist24.json" \
    --decode-manifest "$UP/data/gcq_profile_decode_train_512.json" \
    --protocol-context "$UP/gcq_upgrade.launch_frozen.json" \
    --image-root "$GCQ_DATA/images/train2014" \
    --out-dir "$UP/comparison_decodes" --device "cuda:$S" \
    > "$LOGS/cmp_s${S}.job${JOB}.log" 2>&1 &
done
wait
echo "[cmp] all $NGPU shards finished"

"$PYT" score_gcq_plan.py --plan "$PLAN" \
  --results-dir "$UP/comparison_decodes" \
  --manifest "$UP/data/gcq_profile_decode_train_512.json" \
  --context-sha256 "$CTX" --out "$UP/comparison_scores_full.json"

echo "[cmp] scored -> $UP/comparison_scores_full.json"
