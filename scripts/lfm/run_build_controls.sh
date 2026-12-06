#!/bin/bash -l
# CPU only. Freezes the decoded, searched and reconstruction control allocations
# from the profiles above and rebuilds results/lfm/tables.md
# (tools/lfm/make_tables.py).
# Runs inside an interactive session on the RTX PRO 6000 Blackwell node (SCC
# queue rp6k) used for the LFM campaign:
#   make exec job=lfm/run_build_controls

set -euo pipefail

source /usr4/spclpgm/eric1/vlm-grounding-recovery/env.sh
LFM=$GPR_ROOT/experiments/lfm
BASE=$GPR_RUNS/lfm1p6_blackwell
DECODED=$BASE/decoded_probe
INVENTORY=$GPR_ROOT/configs/lfm/candidate_inventory.json
LOG=$BASE/finish_remaining.log
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] waiting for the frozen 92-module decoded profile"
while [ ! -f "$DECODED/COMPLETE" ]; do
  count=$(find "$DECODED" -maxdepth 1 -name 'lfm1p6_decoded_single_*metrics.json' | wc -l)
  echo "[$(date -Is)] decoded singleton progress $count/92"
  sleep 10
done

if [ ! -f "$BASE/allocations/gpr_decoded_additive.json" ]; then
  "$PYT" "$LFM/build_decoded_allocation.py" \
    --root "$DECODED" --plans "$DECODED/plans" \
    --out "$BASE/allocations/gpr_decoded_additive.json" \
    --target-bytes 31457280 --objective mean_giou
fi
if [ ! -f "$DECODED/search_plans/catalog.json" ]; then
  "$PYT" "$LFM/build_decoded_search.py" \
    --root "$DECODED" --plans "$DECODED/plans" \
    --map-manifest "$DECODED/search_data/decoded_map.json" \
    --seed-plan "$BASE/allocations/gpr_additive_pilot.json" \
    --out-dir "$DECODED/search_plans" --target-bytes 31457280
fi
bash "$GPR_ROOT/scripts/lfm/run_decoded_search.sh"
if [ ! -f "$BASE/allocations/gpr_decoded_interaction.json" ]; then
  "$PYT" "$LFM/select_decoded_search.py" \
    --catalog "$DECODED/search_plans/catalog.json" \
    --results "$DECODED/search_eval" \
    --search-manifest "$DECODED/search_data/decoded_search.json" \
    --out "$BASE/allocations/gpr_decoded_interaction.json"
fi

bash "$GPR_ROOT/scripts/lfm/run_reconstruction_profiles.sh"
if [ ! -f "$BASE/reconstruction_controls/maba_style.json" ]; then
  "$PYT" "$LFM/build_reconstruction_controls.py" \
    --profile "$BASE/reconstruction_profile/merged.json" \
    --inventory "$INVENTORY" --out-dir "$BASE/reconstruction_controls" \
    --target-bytes 31457280
fi

bash "$GPR_ROOT/scripts/lfm/run_controls_eval.sh"
"$PYT" $GPR_ROOT/tools/lfm/make_tables.py
echo "[$(date -Is)] ALL CORE LFM-1.6B REMAINING EXPERIMENTS DONE" | tee "$BASE/CORE_EXTENDED_COMPLETE"
