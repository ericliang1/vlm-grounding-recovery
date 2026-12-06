#!/bin/bash -l
# Final BF16 VQAv2 and POPE ceilings for both models on two L40S GPUs, with a
# node-local HF cache so no frozen artifact is touched.
# Runs inside an interactive session on an L40S node (SCC queue l40s):
#   make exec job=lfm/run_bf16_vqa_pope_l40s

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh

ROOT=$GPR_ROOT
FINAL_OUT=/projectnb/rise-tower/eric1/GPR/runs/final_bf16_l40s_20260826
LOCAL_HF=${TMPDIR:?TMPDIR must point to the allocated node-local scratch}/gpr_bf16_hf_cache
QWEN_MODEL=Qwen/Qwen3-VL-2B-Instruct
QWEN_REVISION=89644892e4d85e24eaac8bacfd4f463576704203
LFM_MODEL=LiquidAI/LFM2.5-VL-1.6B
LFM_REVISION=919fde3d022e3f90a4716006f993938ee8c2eb97
LFM_INVENTORY=$ROOT/configs/lfm/candidate_inventory.json

mkdir -p "$FINAL_OUT" "$LOCAL_HF"

# The shared project cache is intentionally bypassed for this rerun. Model
# snapshots live only in the allocated job's node-local scratch.
export HF_HOME=$LOCAL_HF

"$PYT" -c 'import torch; assert torch.cuda.device_count() == 2, torch.cuda.device_count(); assert all("L40S" in torch.cuda.get_device_name(i) for i in range(2)), [torch.cuda.get_device_name(i) for i in range(2)]'

echo "[$(date -Is)] host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader

# Qwen's evaluator writes to GPR_RUNS. Keep this rerun separate from every
# historical result so no frozen artifact can be overwritten.
export GPR_RUNS=$FINAL_OUT

run_qwen() {
  local task=$1 suffix=$2
  local tag=final_qwen2b_bf16_${suffix}_l40s_20260826
  local metric=$FINAL_OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip existing $metric"
    return
  fi
  echo "[$(date -Is)] Qwen BF16 $task start on cuda:0"
  "$PYT" "$ROOT/experiments/qwen/eval_vqa.py" \
    --model "$QWEN_MODEL" --revision "$QWEN_REVISION" \
    --task "$task" --tag "$tag" --batch 16 --device cuda:0
  echo "[$(date -Is)] Qwen BF16 $task done"
}

run_lfm() {
  local task=$1 suffix=$2
  local tag=final_lfm1p6_bf16_${suffix}_l40s_20260826
  local metric=$FINAL_OUT/$tag.$task.metrics.json
  if [ -f "$metric" ]; then
    echo "[$(date -Is)] skip existing $metric"
    return
  fi
  echo "[$(date -Is)] LFM BF16 $task start on cuda:1"
  "$PYT" "$ROOT/experiments/lfm/eval_tasks.py" \
    --model "$LFM_MODEL" --revision "$LFM_REVISION" \
    --inventory "$LFM_INVENTORY" --task "$task" --tag "$tag" \
    --batch 16 --device cuda:1 --out-dir "$FINAL_OUT"
  echo "[$(date -Is)] LFM BF16 $task done"
}

(
  run_qwen vqa vqa5k
  run_qwen pope pope
) > "$FINAL_OUT/qwen.log" 2>&1 &
qwen_pid=$!

(
  run_lfm vqa vqa5k
  run_lfm pope pope
) > "$FINAL_OUT/lfm.log" 2>&1 &
lfm_pid=$!

status=0
wait "$qwen_pid" || status=1
wait "$lfm_pid" || status=1

if [ "$status" -ne 0 ]; then
  echo "one or more BF16 workers failed; inspect $FINAL_OUT/{qwen,lfm}.log" >&2
  exit "$status"
fi

echo "[$(date -Is)] ALL FOUR BF16 VQA/POPE EVALUATIONS COMPLETE"
