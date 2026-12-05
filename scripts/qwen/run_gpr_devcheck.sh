#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-dev
#$ -q l40s
#$ -t 1-17
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=08:00:00
#$ -pe omp 4
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs

# Predeclared development success check for the frozen GPR upgrade, run once
# after the allocation and controls were frozen. One task per comparison-plan
# label plus the BF16 ceiling, each scored as decoded REC on the exposed
# rec_eval_refcoco_val_1k development set, so recovery can be computed as
# (score_candidate - score_W4) / (score_BF16 - score_W4).
#
# Dense QDQ checkpoints are ~4 GB each and projectnb has little free quota, so
# every task materializes into node-local /scratch and deletes it afterwards.
# Task 1 is the BF16 ceiling and needs no materialization. Low task ids are the
# rows needed for the headline recovery number.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GPR_ROOT/experiments/qwen

UP="$GCQ_RUNS/gcq_upgrade"
REVISION=89644892e4d85e24eaac8bacfd4f463576704203
SUBSET=rec_eval_refcoco_val_1k
BASE=Qwen/Qwen3-VL-2B-Instruct

case "${SGE_TASK_ID:?submit as an array job with tasks 1-17}" in
   1) LABEL=BF16 ;;
   2) LABEL=all_w4 ;;
   3) LABEL=gcq_primary ;;
   4) LABEL=historical_coarse ;;
   5) LABEL=vqa_driven ;;
   6) LABEL=maba_style_additive ;;
   7) LABEL=additive_gcq ;;
   8) LABEL=random_seed_2026081701 ;;
   9) LABEL=random_seed_2026081702 ;;
  10) LABEL=random_seed_2026081703 ;;
  11) LABEL=random_seed_2026081704 ;;
  12) LABEL=random_seed_2026081705 ;;
  13) LABEL=random_seed_2026081706 ;;
  14) LABEL=random_seed_2026081707 ;;
  15) LABEL=random_seed_2026081708 ;;
  16) LABEL=random_seed_2026081709 ;;
  17) LABEL=random_seed_2026081710 ;;
esac

TAG="upg_${LABEL}_rec1k"
echo "[dev] task=$SGE_TASK_ID label=$LABEL tag=$TAG"

if [ "$LABEL" = "BF16" ]; then
  "$PYT" eval_rec.py --model "$BASE" --revision "$REVISION" \
    --subset "$SUBSET" --tag "$TAG" --batch 8 --device cuda:0
  exit 0
fi

WORK="${TMPDIR:-/scratch}/gcq_dev_${LABEL}_$$"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

"$PYT" materialize_gcq_checkpoint.py \
  --state-artifact "$UP/comparison_plan_full.json" \
  --label "$LABEL" \
  --candidate-cache "$UP/gptq_projection_candidates" \
  --candidate-catalog "$UP/shortlist24.json" \
  --protocol-context "$UP/gcq_upgrade.launch_frozen.json" \
  --out "$WORK/materialized" --device cuda:0

"$PYT" eval_rec.py --model "$WORK/materialized/dense_qdq_model" \
  --subset "$SUBSET" --tag "$TAG" --rtn-bits 0 --batch 8 --device cuda:0

echo "[dev] $LABEL done"
