#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-ctrl
#$ -q l40s
#$ -t 1-3
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs

# VQA-driven and MABA-style control scores for the frozen top-24 shortlist.
# Independent of the beam search: it consumes only the frozen shortlist, the
# frozen candidate bank, and the frozen VQAv2-train control manifest, so it can
# run concurrently with run_gpr_beam_loop.sh. Three tasks take disjoint
# 8-module slices of the 24 shortlisted projections; the merge step in
# docs/qwen_pipeline.md section 5 is run separately once all three finish.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GPR_ROOT/experiments/qwen

UP="$GCQ_RUNS/gcq_upgrade"
case "${SGE_TASK_ID:?submit as an array job with tasks 1-3}" in
  1) MODULES=0:8;   TAG=gpu0 ;;
  2) MODULES=8:16;  TAG=gpu1 ;;
  3) MODULES=16:24; TAG=gpu2 ;;
esac

echo "[ctrl] job=${JOB_ID:-local} task=$SGE_TASK_ID modules=$MODULES tag=$TAG"

"$PYT" profile_gcq_control_scores.py profile \
  --modules "$MODULES" --tag "$TAG" \
  --manifest "$UP/data/gcq_vqa_control_train_512.json" \
  --candidate-cache "$UP/gptq_projection_candidates" \
  --candidate-catalog "$UP/shortlist24.json" \
  --protocol-context "$UP/gcq_upgrade.launch_frozen.json" \
  --image-root "$GCQ_DATA/images/train2014" \
  --out-dir "$UP/control_scores" --device cuda:0
