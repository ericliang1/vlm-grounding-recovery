#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-bf16-final
#$ -q rp6k
#$ -l gpus=1
#$ -l gpu_t=RTXP6000
#$ -l h_rt=02:00:00
#$ -pe omp 4
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GPR/runs/final_bf16_blackwell_20260825/job.log

# Final BF16 VQAv2 and POPE ceilings for both models (eval_vqa.py for Qwen,
# eval_tasks.py for LFM) on one Blackwell GPU.

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh

ROOT=$GPR_ROOT
FINAL_OUT=/projectnb/rise-tower/eric1/GPR/runs/final_bf16_blackwell_20260825
QWEN_MODEL=Qwen/Qwen3-VL-2B-Instruct
QWEN_REVISION=89644892e4d85e24eaac8bacfd4f463576704203
LFM_MODEL=LiquidAI/LFM2.5-VL-1.6B
LFM_REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
LFM_INVENTORY=$ROOT/configs/lfm/candidate_inventory.json

mkdir -p "$FINAL_OUT"

if [ "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'RTX PRO 6000 Blackwell')" -ne 1 ]; then
  echo "expected exactly one visible RTX PRO 6000 Blackwell GPU" >&2
  exit 2
fi

echo "[$(date -Is)] host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

# eval_vqa.py writes to GPR_RUNS. Redirect this reproducibility rerun into its
# own directory so the frozen historical artifacts are never overwritten.
export GPR_RUNS=$FINAL_OUT

run_qwen() {
  local task=$1 suffix=$2
  local tag=final_qwen2b_bf16_${suffix}_blackwell_20260825
  local metric=$FINAL_OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip existing $metric"
    return
  fi
  echo "[$(date -Is)] Qwen BF16 $task start"
  "$PYT" "$ROOT/experiments/qwen/eval_vqa.py" \
    --model "$QWEN_MODEL" --revision "$QWEN_REVISION" \
    --task "$task" --tag "$tag" --batch 16 --device cuda:0
  echo "[$(date -Is)] Qwen BF16 $task done"
}

run_lfm() {
  local task=$1 suffix=$2
  local tag=final_lfm1p6_bf16_${suffix}_blackwell_20260825
  local metric=$FINAL_OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip existing $metric"
    return
  fi
  echo "[$(date -Is)] LFM BF16 $task start"
  "$PYT" "$ROOT/experiments/lfm/eval_tasks.py" \
    --model "$LFM_MODEL" --revision "$LFM_REVISION" \
    --inventory "$LFM_INVENTORY" --task "$task" --tag "$tag" \
    --batch 16 --device cuda:0 --out-dir "$FINAL_OUT"
  echo "[$(date -Is)] LFM BF16 $task done"
}

run_qwen vqa vqa5k
run_qwen pope pope
run_lfm vqa vqa5k
run_lfm pope pope

echo "[$(date -Is)] ALL FOUR BF16 VQA/POPE EVALUATIONS COMPLETE"
