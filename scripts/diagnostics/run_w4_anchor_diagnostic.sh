#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-w4diag
#$ -q l40s
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=12:00:00
#$ -pe omp 4
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs

# Blocking diagnostic for the W4 anchor discrepancy.
#
# The upgrade candidate bank's all-W4 state scored 70.90 REC with 18.5% parse
# failures on rec_eval_refcoco_val_1k, whereas the previously measured GPTQ W4
# scored 85.40 on the identical set. Both recipes claim sequential layer
# propagation, group 128, percdamp 0.01, symmetric signed absmax. This rebuilds
# a W4 checkpoint with the ORIGINAL gptq_own.py and scores it on the same set.
#
#   reproduces ~84.5-85.4 -> the regression is in the per-projection candidate
#                            bank or in dense-checkpoint materialization
#   also lands near 70.9  -> the regression is in shared code beneath both

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GPR_ROOT/experiments/qwen

CKPT="${TMPDIR:-/scratch}/gptqown_w4_diag_$$"
trap 'rm -rf "$CKPT"' EXIT

echo "[w4diag] quantizing with gptq_own.py -> $CKPT"
"$PYT" gptq_own.py --bits 4 --nsamples 128 --out "$CKPT" --device cuda:0

echo "[w4diag] scoring on rec_eval_refcoco_val_1k"
"$PYT" eval_rec.py --model "$CKPT" --subset rec_eval_refcoco_val_1k \
  --tag diag_gptqown_w4_rec1k --rtn-bits 0 --batch 8 --device cuda:0

echo "[w4diag] done"
