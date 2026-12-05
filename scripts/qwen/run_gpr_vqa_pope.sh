#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-vqa-pope
#$ -q l40s
#$ -t 1-18
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GPR/runs/gpr_upgrade/logs

# General-capability constraint pass over every arm of the frozen comparison
# plan: VQAv2 on the frozen 5k subset and POPE over all three variants (9k
# questions), so the 1.5-point non-inferiority constraint can be tested per arm
# rather than only on the selected one. Each of the ten random seeds is scored
# individually; the mean alone would hide a seed that damages general ability.
#
# No requantization happens here. Materialization deterministically reassembles
# already-quantized W4/W8 tensors from the frozen candidate bank, so each arm is
# bit-identical to the checkpoint scored in the REC pass. Dense checkpoints are
# ~4 GB and projectnb is near quota, so each task builds into node-local
# /scratch and deletes on exit.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GPR_ROOT/experiments/qwen

UP="$GPR_RUNS/gpr_upgrade"
REVISION=89644892e4d85e24eaac8bacfd4f463576704203
BASE=Qwen/Qwen3-VL-2B-Instruct

case "${SGE_TASK_ID:?submit as an array job with tasks 1-18}" in
   1) LABEL=BF16 ;;
   2) LABEL=all_w4 ;;
   3) LABEL=gpr_primary ;;
   4) LABEL=historical_coarse ;;
   5) LABEL=vqa_driven ;;
   6) LABEL=maba_style_additive ;;
   7) LABEL=additive_gpr ;;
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
  18) LABEL=gpr_secondary_b4_25 ;;
esac

echo "[vqapope] task=$SGE_TASK_ID label=$LABEL"

if [ "$LABEL" = "BF16" ]; then
  MODEL="$BASE"
  REV=(--revision "$REVISION")
  QUANT=()
else
  WORK="${TMPDIR:-/scratch}/gpr_vp_${LABEL}_$$"
  mkdir -p "$WORK"
  trap 'rm -rf "$WORK"' EXIT
  "$PYT" materialize_gpr_checkpoint.py \
    --state-artifact "$UP/comparison_plan_full.json" \
    --label "$LABEL" \
    --candidate-cache "$UP/gptq_projection_candidates" \
    --candidate-catalog "$UP/shortlist24.json" \
    --protocol-context "$UP/gpr_upgrade.launch_frozen.json" \
    --out "$WORK/materialized" --device cuda:0
  MODEL="$WORK/materialized/dense_qdq_model"
  REV=()
  QUANT=(--rtn-bits 0)
fi

"$PYT" eval_vqa.py --model "$MODEL" "${REV[@]}" --task vqa \
  --tag "upg_${LABEL}_vqa5k" "${QUANT[@]}" --batch 16 --device cuda:0

"$PYT" eval_vqa.py --model "$MODEL" "${REV[@]}" --task pope \
  --tag "upg_${LABEL}_pope" "${QUANT[@]}" --batch 16 --device cuda:0

echo "[vqapope] $LABEL done"
