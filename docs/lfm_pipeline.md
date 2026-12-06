# LFM2.5-VL-1.6B pipeline runbook (RTN W4 anchor, exact-cost additive allocation)

Cross-family replication of the Qwen study. Paths below are relative to the
repository root. The drivers in `scripts/lfm/` wrap the GPU steps; they run
inside an interactive GPU session (`make exec job=lfm/<driver>`), not through
`qsub`, and each one asserts the GPUs it expects. CPU steps use `$PYT` after
`source env.sh`. Throughout, `$INV` is `configs/lfm/candidate_inventory.json`
and `$B` is `$GPR_RUNS/lfm1p6_blackwell`.

## Frozen scope

- Model: `LiquidAI/LFM2.5-VL-1.6B`, revision
  `919fde3d022e3f90a4716006f993938ee8c2eb97` (1.2B language backbone plus
  400M vision encoder)
- Quantized deployment anchor: uniform group-128 symmetric RTN W4 decoder;
  restored precision W8
- Candidate scope: all 92 audited decoder projections, including convolution
  blocks (1,035,993,088 decoder weights). Excluded from promotion: vision
  tower, multimodal connector, embeddings and `lm_head`
- Selection: W4-to-W8 coordinate-token KL on the 512-example training probe,
  exact-cost knapsack over the scores. A decoded rerank on image-disjoint
  training halves was also run and did not beat the additive primary
- Exact restoration budgets: 31,457,280 bytes (30.0 MiB, equal to promoting all
  24 attention projections, +6.1% of the 494.0 MiB W4 decoder) and
  11,534,336 bytes (11 MiB, the model-normalized match to Qwen's 15 MiB)
- Grounding evaluation: held-out 1,000-example RefCOCO validation set, REC@0.5
  primary and mean GIoU confirmatory, native LFM normalized-box format with
  parse failures counted as misses; full RefCOCO testA/testB for transfer
- General-capability constraint: VQAv2 (5k) and POPE (9k) within 1.5 absolute
  points of uniform W4
- Data policy: selection uses training-only probes; the validation set is not
  inspected until an allocation is frozen
- Hardware: two NVIDIA RTX PRO 6000 Blackwell GPUs (SCC queue `rp6k`); the
  11 MiB arms were run on V100 and the 11 MiB BF16 ceiling on L40S

## Artifact roles

- `configs/lfm/candidate_inventory.json` is the frozen list of
  promotion-eligible projections with exact W4-to-W8 byte costs, produced by
  `experiments/lfm/decoder_inventory.py`.
- `$B/profiles/` holds the token-KL sensitivity maps for the grounding and VQA
  probes.
- `$B/allocations/` holds the frozen exact-cost 30 MiB allocations (GPR
  additive, VQA-guided, all-attention, ten random seeds, and the decoded and
  reconstruction controls added in step 6); `$GPR_RUNS/lfm1p6_11mib/allocations/`
  holds the 11 MiB ones.
- `$B/allocation_eval/` and `$B/remaining_eval/` hold held-out REC, VQAv2 and
  POPE per arm.
- `$B/decoded_probe/` holds the one-module decoded plans, the image-disjoint
  map/search halves and the search results.
- `$B/reconstruction_profile/` and `$B/reconstruction_controls/` hold the
  MABA-style and weight-reconstruction scores and allocations.
- `$B/transfer_refcoco/` holds the full RefCOCO testA/testB runs.

## 1. Quantization curve

```bash
make exec job=lfm/run_quant_curve     # BF16, RTN W8, W4, W3: REC 1k, VQAv2 5k, POPE 9k
make exec job=lfm/run_official_rec    # the same curve scored with the official LFM grounding prompt
```

## 2. Profile all 92 projections

```bash
make exec job=lfm/run_profiles
```

Writes `$B/profiles/lfm1p6_rtn_w4_rec_profile.jsonl` (grounding probe, GPU 0)
and `$B/profiles/lfm1p6_rtn_w4_vqa_profile.jsonl` (VQA probe, GPU 1).

## 3. Freeze the exact-cost allocations

CPU, once per budget:

```bash
$PYT experiments/lfm/build_allocations.py --inventory $INV \
  --rec $B/profiles/lfm1p6_rtn_w4_rec_profile.jsonl \
  --vqa $B/profiles/lfm1p6_rtn_w4_vqa_profile.jsonl \
  --target-mib 30 --out-dir $B/allocations
$PYT experiments/lfm/build_allocations.py --inventory $INV \
  --rec $B/profiles/lfm1p6_rtn_w4_rec_profile.jsonl \
  --vqa $B/profiles/lfm1p6_rtn_w4_vqa_profile.jsonl \
  --target-mib 11 --out-dir $GPR_RUNS/lfm1p6_11mib/allocations
```

## 4. Evaluate the allocations

```bash
make exec job=lfm/run_allocations_eval   # held-out REC for every allocation in $B/allocations
make exec job=lfm/run_constraints_eval   # VQAv2 and POPE for the same allocations
```

## 5. Decoded rerank arm

Build the one-module plans and the image-disjoint map/search halves (CPU),
then decode:

```bash
$PYT experiments/lfm/build_decoded_probe_plans.py --inventory $INV \
  --manifest $GPR_DATA/subsets/dprobe_refcoco_train_512.json \
  --out-dir $B/decoded_probe/plans
$PYT experiments/lfm/split_decoded_probe.py \
  --manifest $GPR_DATA/subsets/dprobe_refcoco_train_512.json \
  --out-dir $B/decoded_probe/search_data
make exec job=lfm/run_decoded_probe      # decoded REC per one-module plan on the map half
make exec job=lfm/run_decoded_search     # decoded REC for the combined plans on the search half
```

## 6. Reconstruction controls and the remaining arms

```bash
make exec job=lfm/run_reconstruction_profiles   # MABA-style and weight-reconstruction scores, all 92 projections
make exec job=lfm/run_build_controls            # CPU: freeze decoded, searched and reconstruction allocations; rebuild results/lfm/tables.md
make exec job=lfm/run_controls_eval             # REC, VQAv2, POPE for the arms frozen above
```

## 7. Full RefCOCO transfer

```bash
make exec job=lfm/run_refcoco_full    # BF16, W4 and GPR additive on complete testA and testB
```

## 8. Model-normalized 11 MiB budget and BF16 ceilings

```bash
make exec job=lfm/run_11mib_eval_v100       # GPR additive and VQA-guided arms (V100)
make exec job=lfm/run_11mib_anchors_v100    # uniform W4 anchors on the same hardware
make exec job=lfm/run_11mib_eval_l40s       # BF16 ceiling and promoted arms (L40S)
make exec job=lfm/run_bf16_vqa_pope_blackwell   # BF16 VQAv2 and POPE ceilings (or run_bf16_vqa_pope_l40s)
```

## Results

`make tables` rebuilds `results/lfm/tables.md` (30 MiB core tables and the
11 MiB tables) and `results/lfm/refcoco_full.md`. At the 30 MiB budget the GPR
additive allocation raises REC@0.5 from 39.60 to 42.00, recovering 40.0% of the
6.00-point BF16-to-W4 gap, with a paired image-clustered 95% interval of
`[+0.31, +4.47]` on the gain; at 11 MiB it reaches 41.40 (30.9%). On the full
RefCOCO test splits the frozen allocation recovers 52.3% (testA) and 45.8%
(testB), both intervals excluding zero. Every promoted arm stays within 1.5
points of uniform W4 on VQAv2 and POPE. The two raw sensitivity maps have
Spearman rho 0.194 and top-10 overlap 2/10; the grounding top 10 is 6 MLP,
2 convolution and 2 attention projections, so the LFM allocation is
distributed rather than attention-specific.
