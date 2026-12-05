#!/bin/bash -l
#$ -P rise-tower
#$ -N gcq-chatcal
#$ -q l40s
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=12:00:00
#$ -pe omp 8
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs
#
# CONFIRMATION TEST for the calibration-mismatch hypothesis.
#
# The frozen bank calibrated GPTQ on raw WikiText with no chat template; its
# all-W4 baseline scores 70.9 REC with 18.5% parse failure. The v1 implementation
# calibrated on chat-templated WikiText and scored 84.5-85.4 at ~0% parse failure.
# This rebuilds the bank changing ONLY the calibration token stream, materializes
# the zero-promotion all-W4 arm, and re-scores the same 1,000 examples.
#
#   parse failure -> ~0.2% and REC -> ~84-85 : hypothesis CONFIRMED, rebuild the
#                                              full bank on this calibration
#   parse failure stays high                 : calibration is not the (whole) cause;
#                                              stop and investigate the gptq_own
#                                              hardware drift or layers.2.mlp.down_proj
#
# Builds on node-local /scratch (projectnb has <9 GB free); only the bank and the
# metrics are copied back, and only after the evaluation succeeds.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
ANA=$GPR_ROOT/experiments/diagnostics
CODE=$GPR_ROOT/experiments/qwen
UP=$GCQ_RUNS/gcq_upgrade
DSREV=b08601e04326c79dfdd32d625aee71d232d685c3

WORK="${TMPDIR:-/scratch}/chatcal_$$"
mkdir -p "$WORK"
cleanup() { rm -rf "$WORK/materialized"; }
trap cleanup EXIT

cd "$CODE"

echo "[1/4] chat-templated calibration manifest"
"$PYT" "$ANA/build_chat_calibration.py" \
  --dataset-revision "$DSREV" \
  --out "$WORK/gptq_calibration_chat_128x512.json"

echo "[2/4] rebuilding candidate bank on that calibration (all 196 projections, W4+W8)"
"$PYT" build_gptq_projection_bank.py \
  --protocol "$GPR_ROOT/configs/qwen/gcq_upgrade_protocol.json" \
  --calibration-manifest "$WORK/gptq_calibration_chat_128x512.json" \
  --out "$WORK/bank_chat" \
  --device cuda:0 --batch-size 8

echo "[3/4] materializing the zero-promotion all-W4 arm"
"$PYT" "$ANA/materialize_all_w4.py" \
  --candidate-cache "$WORK/bank_chat" \
  --out "$WORK/materialized" --device cuda:0

echo "[4/4] scoring REC on rec_eval_refcoco_val_1k"
"$PYT" eval_rec.py \
  --model "$WORK/materialized/dense_qdq_model" \
  --subset rec_eval_refcoco_val_1k \
  --tag chatcal_all_w4_rec1k \
  --rtn-bits 0 --batch 8 --device cuda:0

DEST=$UP/bank_chat_diagnostic
mkdir -p "$DEST"
cp "$WORK/gptq_calibration_chat_128x512.json" "$DEST/"
cp "$WORK/materialized/materialization.json" "$DEST/"
# The bank goes to /project, NOT /projectnb: they are separate 50 GB quotas and
# /projectnb is at 46.09/50 (3 GB headroom) while /project is at 27.32/50 (22 GB).
# Headroom must come from the GROUP QUOTA, not df: these are 2.2 PB GPFS
# filesystems under a per-project quota, so df always reports plenty and the copy
# would fail with "Disk quota exceeded" instead of being skipped.
BANKDEST=/project/rise-tower/eric1/GCQ_bank
mkdir -p "$BANKDEST"
HEADROOM=$(pquota 2>/dev/null | awk '$1=="/project/rise-tower"{printf "%d", $2-$4}')
BANK_GB=$(du -s -BG "$WORK/bank_chat" | cut -f1 | tr -dc 0-9)
echo "[keep] group-quota headroom ${HEADROOM:-unknown} GB; bank is ${BANK_GB} GB"
if [ -n "$HEADROOM" ] && [ "$HEADROOM" -gt $((BANK_GB + 1)) ]; then
  cp -r "$WORK/bank_chat" "$BANKDEST/"
  echo "[keep] bank copied to $BANKDEST/bank_chat"
  ln -sfn "$BANKDEST/bank_chat" "$DEST/bank_chat"
  echo "[keep] symlinked from $DEST/bank_chat"
else
  cp "$WORK/bank_chat/manifest.json" "$DEST/bank_chat_manifest.json"
  echo "[keep] LOW QUOTA: kept manifest only; bank tensors discarded with /scratch."
  echo "[keep] Rerun the build to recover them, or free project space first."
fi

echo
echo "=== COMPARISON ==="
echo "  frozen raw-text bank all_w4 : REC 70.9  parse-fail 18.5%"
echo "  v1 gptq_own (chat, A6000)   : REC 85.4  parse-fail  0.2%"
echo "  v1 gptq_own (chat, L40S)    : REC 82.0  parse-fail  0.2%"
echo "  this run (chat, same bank builder) -> see RESULT line above"
echo "[chatcal] done"
