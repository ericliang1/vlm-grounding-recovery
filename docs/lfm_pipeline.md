# LFM2.5-VL-1.6B GPR replication checklist

Last updated: 2026-08-30

This is the authoritative execution checklist for the LFM cross-family
replication. It replaces the 450M campaign as the workshop target; the
superseded 450M pilot was removed from the tree in the 2026-12 reorganisation (see
git history) and must not be mixed into the 1.6B tables. Code: `experiments/lfm/`,
drivers: `scripts/lfm/`, tables: `tools/lfm/summarize_lfm1p6_*.py` -> `results/lfm/`.

## Execution order

CPU steps run from the repository root after `source env.sh`; GPU steps are
the SGE drivers in `scripts/lfm/` (`make submit job=lfm/<driver>`). Below,
`$INV` is `configs/lfm/lfm1p6_candidate_inventory.json` and `$B` is
`$GPR_RUNS/lfm1p6_blackwell`.

1. `run_lfm1p6_rtn_blackwell` and `run_lfm1p6_official_rec_blackwell`:
   BF16 / W8 / W4 / W3 quantization curve (REC, VQAv2, POPE).
2. `run_lfm1p6_profiles_blackwell`: W4-to-W8 token-KL maps over all 92
   projections on the grounding and VQA training probes, written to
   `$B/profiles/lfm1p6_rtn_w4_{rec,vqa}_profile.jsonl`.
3. Freeze the exact-cost allocations (CPU), once per budget:
   ```bash
   $PYT experiments/lfm/build_lfm_allocations.py --inventory $INV \
     --rec $B/profiles/lfm1p6_rtn_w4_rec_profile.jsonl \
     --vqa $B/profiles/lfm1p6_rtn_w4_vqa_profile.jsonl \
     --target-mib 30 --out-dir $B/allocations
   $PYT experiments/lfm/build_lfm_allocations.py --inventory $INV \
     --rec $B/profiles/lfm1p6_rtn_w4_rec_profile.jsonl \
     --vqa $B/profiles/lfm1p6_rtn_w4_vqa_profile.jsonl \
     --target-mib 11 --out-dir $GPR_RUNS/lfm1p6_11mib/allocations
   ```
4. `run_lfm1p6_allocations_blackwell` and `run_lfm1p6_constraints_blackwell`:
   REC and VQA/POPE for every 30 MiB allocation in `$B/allocations`.
5. Decoded rerank arm. Build the one-module plans and the image-disjoint
   map/search halves (CPU), then run `run_lfm1p6_decoded_probe_blackwell`
   followed by `run_lfm1p6_decoded_search_blackwell`:
   ```bash
   $PYT experiments/lfm/build_lfm_decoded_probe_plans.py --inventory $INV \
     --manifest $GPR_DATA/subsets/dprobe_refcoco_train_512.json \
     --out-dir $B/decoded_probe/plans
   $PYT experiments/lfm/split_lfm_decoded_probe.py \
     --manifest $GPR_DATA/subsets/dprobe_refcoco_train_512.json \
     --out-dir $B/decoded_probe/search_data
   ```
6. `run_lfm1p6_reconstruction_profiles_blackwell`: MABA-style and
   weight-reconstruction profiles over all 92 projections.
7. `run_lfm1p6_finish_core_blackwell`: freezes the decoded, searched and
   reconstruction allocations and rebuilds `results/lfm/lfm1p6_tables.md`;
   `run_lfm1p6_remaining_eval_blackwell` evaluates the arms it added.
8. `run_lfm1p6_refcoco_full_blackwell`: BF16 / W4 / GPR on the complete
   RefCOCO testA and testB splits.
9. 11 MiB budget: `run_lfm1p6_11mib_v100`, `run_lfm1p6_11mib_v100_anchors`,
   `run_lfm1p6_11mib_l40s`; BF16 VQA/POPE ceilings:
   `run_final_bf16_vqa_pope_blackwell` or `run_final_bf16_vqa_pope_l40s`.
10. `make tables` rebuilds `results/lfm/`.

## Frozen scope

- Model: `LiquidAI/LFM2.5-VL-1.6B`
- Official model page: <https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B>
- Revision: `919fde3d022e3f90a4716006f993938ee8c2eb97`
- Architecture: LFM2.5 1.2B language backbone plus 400M vision encoder
- Method: training-free, post-hoc precision restoration
- Quantized deployment anchor: uniform group-128 symmetric RTN W4 decoder
- Restored precision: W8
- Candidate scope: all 92 audited decoder projections, including convolution
  blocks; 1,035,993,088 decoder weights
- Excluded from promotion: vision tower, multimodal connector, embeddings, and
  `lm_head`
- Evaluation hardware: two NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs
- Primary grounding metric: RefCOCO REC@0.5
- Confirmatory grounding metric: mean GIoU
- Recovery: `(candidate - uniform_W4) / (BF16 - uniform_W4)` on REC@0.5
- General-capability constraint: VQAv2 and POPE must each stay within 1.5
  absolute points of uniform W4
- Output policy: use the native LFM normalized-box format, retain raw text and
  emitted form, and report parse failures separately
- Data policy: selection uses training-only probes; the 1,000-example RefCOCO
  validation set is not inspected until an allocation is frozen
- Exact restoration budget: 31,457,280 bytes (30.0 MiB), equal to promoting all
  24 attention projections and +6.1% of the 494.0 MiB uniform-W4 decoder payload

## Current result

The requested three-table core replication is complete. At the exact 30.0 MiB
restoration budget, the current GPR additive allocation raises REC@0.5 from
39.60 to 42.00, recovering **40.0%** of the 6.00-point BF16-to-W4 gap. Its
paired image-clustered 95% interval on the absolute gain is `[+0.31, +4.47]`.
This is a real recovery over W4 and is much stronger than the superseded 450M
pilot, but it is below Qwen's current format-tolerant 69.2% recovery.

The additive selection uses the frozen training-probe token-KL map and
exact-cost optimization. A subsequent image-disjoint decoded rerank was
completed: singleton effects were aggregated on 256 training examples, 24
combined configurations were evaluated on a disjoint 256-example training
split, and the winner was frozen before held-out evaluation. It scored 41.00
held-out REC (23.3% recovery), so it did not improve the preregistered additive
primary. MABA-style and weight-reconstruction controls were also completed.

## Model-normalized 11 MiB follow-up

Qwen's 15 MiB restoration over 1,409,286,144 eligible decoder weights maps to
11.03 MiB over LFM's 1,035,993,088 eligible decoder weights; the nearest
exactly realizable LFM allocation is 11 MiB. This gives effective decoder
precisions of 4.0893 bits for Qwen and 4.0891 bits for LFM.

Every promoted LFM arm below adds exactly 11,534,336 bytes and has a 505 MiB
nominal decoder payload. The promoted-arm and W4 results in these tables are
the V100 runs at the pinned model revision. The BF16 grounding ceiling is the
available L40S measurement, so recovery percentages use a cross-hardware
ceiling and should be reported with that provenance.

### General capability at the exact 11 MiB budget

| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 81.19 | +0.00 | 88.40 | +0.00 | anchor |
| GPR | 81.33 | +0.14 | 88.62 | +0.22 | pass |
| VQA-guided | 81.20 | +0.01 | 88.43 | +0.03 | pass |
| MABA-style | 81.22 | +0.03 | 88.30 | -0.10 | pass |

### Grounding restoration at the exact 11 MiB budget

| Arm | REC@0.5 | gain vs W4 | recovery | mean GIoU |
|---|---:|---:|---:|---:|
| BF16 (L40S ceiling) | 45.20 | +5.50 | 100% ceiling | 0.3419 |
| Uniform W4 | 39.70 | +0.00 | 0% anchor | 0.3047 |
| GPR | **41.40** | **+1.70** | **30.9%** | 0.3076 |
| VQA-guided | 41.10 | +1.40 | 25.5% | 0.3072 |
| MABA-style | 40.10 | +0.40 | 7.3% | **0.3092** |

At the model-normalized 11 MiB budget, the recorded V100 results place GPR
above VQA-guided and MABA-style on REC@0.5 while preserving VQA and POPE. The
earlier 30 MiB table remains a separate larger-budget result. Because the
11 MiB BF16 ceiling was measured on L40S rather than V100, the recovery
percentages are mixed-hardware derived values; the raw REC scores and gains
over the V100 W4 anchor are the direct same-hardware comparisons.

## Three required result tables

### Table 1 — Effect of quantization and retained weight-memory advantage

| Configuration | Decoder payload | REC@0.5 | mean GIoU | parse fail | VQA | POPE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1976.00 MiB | 45.60 | 0.3464 | 0.10% | 81.64 | 88.94 |
| RTN W8 | 988.00 MiB | 45.90 | 0.3442 | 0.20% | 81.53 | 88.89 |
| RTN W4 | 494.00 MiB | 39.60 | 0.3031 | 0.10% | 81.17 | 88.36 |
| RTN W3 | 370.50 MiB | 17.20 | 0.0865 | 5.90% | 74.85 | 88.46 |
| GPR additive W4/W8 | 524.00 MiB | 42.00 | 0.3170 | 0.10% | 81.29 | 88.72 |

### Table 2 — General capability at exact matched memory

| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |
|---|---:|---:|---:|---:|:---:|
| uniform W4 | 81.17 | +0.00 | 88.36 | +0.00 | anchor |
| GPR additive primary | 81.29 | +0.12 | 88.72 | +0.37 | pass |
| decoded + interaction rerank | 81.17 | -0.00 | 88.29 | -0.07 | pass |
| all attention | 81.27 | +0.10 | 88.42 | +0.07 | pass |
| VQA-guided | 81.29 | +0.12 | 88.58 | +0.22 | pass |
| MABA-style | 81.18 | +0.01 | 88.28 | -0.08 | pass |
| weight reconstruction | 81.12 | -0.05 | 87.93 | -0.42 | pass |

All evaluated promoted arms use exactly 31,457,280 added bytes. `pass` means
both general-capability metrics are within 1.5 absolute points of uniform W4.

### Table 3 — Grounding restoration at exact matched memory

| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI | mean GIoU |
|---|---:|---:|---:|---:|---:|
| BF16 | 45.60 | +6.00 | 100% ceiling | -- | 0.3464 |
| uniform W4 | 39.60 | +0.00 | 0% anchor | -- | 0.3031 |
| GPR additive primary | 42.00 | +2.40 | **40.0%** | **[+0.31, +4.47]** | 0.3170 |
| decoded + interaction rerank | 41.00 | +1.40 | 23.3% | [-1.11, +3.89] | 0.3241 |
| all attention | 39.90 | +0.30 | 5.0% | [-1.83, +2.46] | 0.3048 |
| VQA-guided | 41.70 | +2.10 | 35.0% | [+0.10, +4.14] | 0.3111 |
| MABA-style | 40.50 | +0.90 | 15.0% | [-1.62, +3.63] | 0.3155 |
| weight reconstruction | 39.10 | -0.50 | -8.3% | [-2.88, +1.89] | 0.3052 |
| random, 10-seed mean | 40.12 | +0.52 | 8.7% | REC range 38.00--42.30 | -- |

Direct paired contrasts put additive GPR above the pooled random mean by 1.88
points, 95% CI `[+0.28, +3.43]`; above weight reconstruction by 2.90 points,
CI `[+0.40, +5.35]`; above MABA by 1.50 points, CI `[-0.97, +3.87]`; and above
VQA-guided by 0.30 points, CI `[-1.61, +2.24]`. Thus the evidence supports GPR
over W4, pooled random, and weight reconstruction. It does not distinguish GPR
statistically from VQA-guided or MABA at this sample size.

### Full RefCOCO transfer

The frozen additive primary was then evaluated without reselection on both
complete official RefCOCO test splits.

| Split | n | BF16 REC | W4 REC | GPR REC | gain | recovery | paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| testA | 5,657 | 53.12 | 47.37 | 50.38 | +3.01 | **52.3%** | [+2.18, +3.84] |
| testB | 5,095 | 40.86 | 33.58 | 36.92 | +3.34 | **45.8%** | [+2.34, +4.38] |

Both full-split gains exclude zero under 10,000-resample image-clustered
intervals. Across the 1k validation subset and complete test splits, recovery
is therefore 40.0--52.3%, not a single universal constant.

## Phase 0 — model and evaluator audit

- [x] Freeze official model identifier and immutable revision
- [x] Verify both Blackwell GPUs are free before the transition
- [x] Download/load the pinned 1.6B BF16 checkpoint on a Blackwell
- [x] Verify the native chat template and keyed normalized-coordinate box form
- [x] Verify left-padding behavior for batched generation
- [x] Audit every decoder projection and freeze exact names, families, shapes,
  parameter counts, and W4-to-W8 byte costs
- [x] Decide the exact added-byte budget from the audited inventory before
  looking at sensitivity scores
- [x] Run an 8-example BF16/W4 parser and generation smoke on both GPUs
- [x] Record model revision, PyTorch, CUDA, compute capability, and GPU in every
  result
- [ ] Add Transformers version, image-token settings, and checkpoint file
  hashes to the archived result metadata

## E1 — 1.6B quantization curve

- [x] BF16 REC 1k
- [x] BF16 VQAv2 5k
- [x] BF16 POPE 9k
- [x] RTN W8 REC/VQA/POPE
- [x] RTN W4 REC/VQA/POPE
- [x] RTN W3 REC/VQA/POPE stress diagnostic
- [x] Assert every quantized run touches the exact frozen decoder inventory
- [x] Confirm that the W4 grounding drop is not caused only by schema drift
- [x] Report nominal packed bytes separately from QDQ runtime memory
- [ ] Strong-PTQ W8/W4/W3 robustness curve after the RTN core result

## E2 — 1.6B capability maps and final allocation

- [x] Freeze image-disjoint grounding and VQA training probes
- [x] Measure W4-to-W8 grounding effects over every eligible projection
- [x] Measure W4-to-W8 VQA effects over every eligible projection
- [x] Report raw-gain Spearman rho, top-k overlap, family, and depth patterns
- [x] Run decoded REC reranking over all 92 candidates
- [x] Use image-disjoint combined-configuration reranking for interactions
- [x] Freeze the current additive GPR member list and hash before held-out
  evaluation
- [x] Freeze and evaluate the reranked GPR member list and hash
- [x] Retain the additive allocation as primary after the reranked allocation
  failed to improve held-out REC

The two raw marginal-gain maps have Spearman `rho = 0.194` (`p = 0.063`) and
top-10 overlap `2/10`. The grounding top 10 contains 6 MLP, 2 convolution, and
2 attention projections, so the 1.6B result falsifies an attention-specific
mechanism and instead supports a distributed, model-dependent allocation.

## E3 — exact-memory controls

- [x] Freeze one exact added-byte budget
- [x] GPR additive allocation
- [x] All-attention equal-cost control
- [x] VQA-guided allocation
- [x] MABA-style modality-balanced reconstruction allocation
- [x] Weight-reconstruction-error allocation distinct from MABA
- [x] Ten uniformly sampled exact-cost random allocations with fixed seeds
- [x] Assert byte equality for every promoted arm
- [x] Evaluate REC, mean GIoU, precise-IoU statistic, and parse failure
- [x] Compute paired image-clustered 95% intervals with 10,000 resamples
- [x] Evaluate VQAv2 and POPE for every named deterministic control
- [x] Never select or headline the best random seed

## E4 — follow-up evidence after the three core tables

- [x] RefCOCO official held-out testA and testB splits
- [ ] RefCOCOg held-out evaluation
- [ ] Corrected ODinW evaluation with raw generations retained
- [ ] Relative object-area quartiles
- [ ] Candidate-box semantic-versus-coordinate diagnostic
- [ ] Packed payload bytes including scale/metadata overhead
- [ ] Warmed-up Blackwell latency, throughput, and peak CUDA memory

## Completion rules

- [x] The three core tables above are filled entirely with 1.6B results
- [x] Every evaluated mixed-precision arm has identical added bytes
- [x] Recovery is always accompanied by the absolute REC gain and confidence
  interval
- [x] The cross-model conclusion says whether 1.6B LFM confirms, qualifies, or
  falsifies the current Qwen mechanism
- [ ] The workshop abstract is updated only after the frozen 1.6B result

## Run log

- 2026-08-23: user selected `LiquidAI/LFM2.5-VL-1.6B` as the LFM replication
  target. Revision `919fde3d022e3f90a4716006f993938ee8c2eb97` was pinned.
- 2026-08-23: the in-progress 450M decoded profiling workers were stopped;
  450M artifacts were preserved under `$GPR_RUNS/lfm_blackwell/` and excluded
  from the 1.6B campaign.
- 1.6B outputs will live under `$GPR_RUNS/lfm1p6_blackwell/`.
- 2026-08-23: live 1.6B inventory frozen at 92 projections and 1,035,993,088
  weights. Uniform-W4 decoder payload is 494.0 MiB; exact restoration budget is
  30.0 MiB, equal to all 24 attention projections.
- 2026-08-23: BF16/W4 smoke passed on both GPUs. The model emits keyed normalized
  boxes, but malformed/mixed-scale outputs require parse failure to remain a
  first-class metric.
- 2026-08-23: completed the BF16/W8/W4/W3 RTN curve using the official native
  LFM grounding prompt. Uniform W4 loses 6.00 REC points relative to BF16 while
  VQA and POPE change by less than one point.
- 2026-08-23: completed all 92-projection REC and VQA training-probe maps. Raw
  top-10 grounding sensitivity is MLP-dominated rather than attention-specific.
- 2026-08-23: froze and evaluated GPR, VQA-guided, all-attention, and ten random
  exact-cost allocations. Every arm adds exactly 30.0 MiB.
- 2026-08-23: current GPR additive result is 42.00 REC, a +2.40-point gain over
  W4 and 40.0% recovery; VQA 81.29 and POPE 88.72 both satisfy the constraint.
- 2026-08-23: completed all 92 decoded singleton promotions. Frozen
  image-disjoint map/search halves contained 256 rows each; 24 combined exact
  allocations were searched. The frozen training winner reached 48.05 REC on
  the search half but only 41.00 on held-out REC, so reranking did not improve
  the 42.00 additive primary.
- 2026-08-23: completed the 50/50 image/text MABA-style reconstruction profile
  and a distinct weight-only reconstruction profile over all 92 projections.
  At exact matched memory, MABA reached 40.50 REC (15.0% recovery) and weight
  reconstruction reached 39.10 (-8.3%).
- 2026-08-23: all decoded, MABA, and reconstruction VQA/POPE checks passed the
  +/-1.5-point general-capability constraint. Both Blackwell GPUs were returned
  idle after the extended core campaign.
- 2026-08-23: completed frozen BF16/W4/additive-GPR evaluation on full RefCOCO
  testA and testB. GPR recovered 52.3% on testA and 45.8% on testB; paired
  image-clustered intervals on both absolute gains exclude zero.
