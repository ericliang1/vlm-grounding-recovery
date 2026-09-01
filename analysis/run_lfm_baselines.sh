#!/bin/bash -l
set -euo pipefail
export HF_HOME=/projectnb/rise-tower/eric1/GCQ/hf_cache
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PYT=/share/pkg.8/academic-ml/spring-2026/install/spring-2026-pyt/bin/python
cd /usr4/spclpgm/eric1/GCQ/analysis
for spec in "rec:lfm_bf16_rec1k:16" "vqa:lfm_bf16_vqa5k:16" "pope:lfm_bf16_pope:24"; do
  IFS=: read -r task tag batch <<< "$spec"
  echo "=== $task ($tag, batch $batch) ==="
  $PYT lfm_eval.py --task "$task" --tag "$tag" --batch "$batch" --device cuda:0 \
    2>&1 | grep -v "^\[ERROR\]\|Loading weights\|min_frames\|max_frames\|Kwargs\|clean_up_tok"
done
echo "ALL LFM BF16 BASELINES DONE"
