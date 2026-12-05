#!/bin/bash -l
#$ -P rise-tower
#$ -N gpr-beam
#$ -q l40s
#$ -l gpus=2
#$ -l gpu_c=8.0
#$ -l gpu_m=40G
#$ -l h_rt=24:00:00
#$ -pe omp 8
#$ -j y
#$ -o /projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/logs

# Self-driving conditional-beam loop for the frozen GPR projection-GPTQ study.
# Repeats plan -> N GPU state shards -> score -> record until the allocator
# reports "complete", then freezes the primary and B=4.25 secondary selections.
# N is whatever the scheduler actually granted: shard count is an execution
# knob only, since states are assigned by canonical plan order and each decode
# is an independent hash-validated per-state file.
#
# Every stage is resumable: eval_gcq_plan treats existing state files as
# immutable cache entries, `plan` is idempotent, and a round is scored only if
# its scores file does not already exist. Nothing here changes the frozen
# methodology; it only sequences the frozen CLIs.

set -euo pipefail
source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
cd $GPR_ROOT/experiments/qwen

UP="$GCQ_RUNS/gcq_upgrade"
BEAM="$UP/beam"
LOGS="$UP/logs"
JOB="${JOB_ID:-local$$}"
CTX=$(sha256sum "$UP/gcq_upgrade.launch_frozen.json" | cut -d' ' -f1)

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  NGPU=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
else
  NGPU=1
fi
echo "[driver] job=$JOB context_sha256=$CTX gpus=$NGPU (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

json_field() { "$PYT" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }

while :; do
  "$PYT" allocate_gcq_beam.py status --run-dir "$BEAM" > "$LOGS/status.$JOB.json"
  STATUS=$(json_field "$LOGS/status.$JOB.json" status)
  if [ "$STATUS" != "active" ]; then
    echo "[driver] allocator status=$STATUS; leaving round loop"
    break
  fi

  "$PYT" allocate_gcq_beam.py plan --run-dir "$BEAM" > "$LOGS/plan.$JOB.json"
  PLAN=$(json_field "$LOGS/plan.$JOB.json" plan_file)
  ROUND=$(json_field "$LOGS/plan.$JOB.json" round_index)
  NSTATES=$(json_field "$LOGS/plan.$JOB.json" unique_state_count)
  R=$(printf '%03d' "$ROUND")
  echo "[driver] round $R: $NSTATES states -> $PLAN"

  for S in $(seq 0 $((NGPU - 1))); do
    "$PYT" eval_gcq_plan.py \
      --plan "$PLAN" --num-shards "$NGPU" --shard-index "$S" \
      --candidate-cache "$UP/gptq_projection_candidates" \
      --candidate-catalog "$UP/shortlist24.json" \
      --decode-manifest "$UP/data/gcq_profile_decode_train_512.json" \
      --protocol-context "$UP/gcq_upgrade.launch_frozen.json" \
      --image-root "$GCQ_DATA/images/train2014" \
      --out-dir "$UP/beam_decodes" --device "cuda:$S" \
      > "$LOGS/beam_r${R}_s${S}.job${JOB}.log" 2>&1 &
  done
  wait
  echo "[driver] round $R: all $NGPU shards finished"

  SCORES="$BEAM/scores_round_${R}.json"
  if [ ! -f "$SCORES" ]; then
    "$PYT" score_gcq_plan.py --plan "$PLAN" \
      --results-dir "$UP/beam_decodes" \
      --manifest "$UP/data/gcq_profile_decode_train_512.json" \
      --context-sha256 "$CTX" --out "$SCORES"
  else
    echo "[driver] round $R already scored; reusing $SCORES"
  fi

  "$PYT" allocate_gcq_beam.py record --run-dir "$BEAM" --results "$SCORES" \
    > "$LOGS/record_r${R}.$JOB.json"
  echo "[driver] round $R recorded"
done

echo "[driver] beam finished; freezing selections"
[ -f "$UP/gcq_primary.json" ] || "$PYT" allocate_gcq_beam.py select \
  --run-dir "$BEAM" --out "$UP/gcq_primary.json"
[ -f "$UP/gcq_secondary_b4_25.json" ] || "$PYT" allocate_gcq_beam.py select \
  --run-dir "$BEAM" --max-bytes 44040192 --out "$UP/gcq_secondary_b4_25.json"

echo "[driver] done"
"$PYT" allocate_gcq_beam.py status --run-dir "$BEAM"
