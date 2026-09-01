# LFM2.5-VL-450M GCQ replication checklist

Last updated: 2026-08-23

This is the execution checklist for the non-Version-1 workshop study described in
`GCQ_Workshop_Research_Plan_Updated.pdf`. The goal is to test whether
capability-targeted W4-to-W8 precision restoration transfers from Qwen3-VL-2B to
the architecturally different `LiquidAI/LFM2.5-VL-450M`.

## Frozen scope

- Model: `LiquidAI/LFM2.5-VL-450M`
- Revision: `fc6221ca597f3315e4f82fc2df606783267b34ba`
- Method: training-free, post-hoc precision restoration
- Deployment anchor: uniform W4 decoder weights
- Restored precision: W8
- Quantized scope: all 92 decoder linear projections
- Promotion-eligible scope: all 92 decoder linear projections, including the
  convolution-block projections
- Excluded: vision tower, multimodal projector, embeddings, and `lm_head`
- Primary grounding metric: RefCOCO REC@0.5
- Confirmatory grounding metric: mean GIoU
- Descriptive only: mean accuracy over IoU 0.50:0.05:0.95; never use it as the
  LFM recovery denominator
- Recovery: `(candidate - uniform_W4) / (BF16 - uniform_W4)` on REC@0.5
- General-capability constraint: VQAv2 and POPE must each remain within 1.5
  absolute points of uniform W4
- REC output policy: tolerant box parser with the emitted form and parse failure
  reported separately; a formatting change must not be mistaken for localization
- Padding: left padding is mandatory and asserted by the evaluator
- Hardware for this campaign: NVIDIA RTX PRO 6000 Blackwell Server Edition;
  correctness comparisons must use the same hardware/software path

Including the convolution projections is deliberate. LFM has ten convolution
layers and only six attention layers. Excluding convolution before measuring the
map would make the pre-registered attention-concentration hypothesis circular.

## Current verified state

- [x] Model loads natively in Transformers 5.15.0 without remote code
- [x] Dedicated LFM prompt, normalized-coordinate parser, and evaluator
- [x] Raw generations and output form recorded for every REC prediction
- [x] Left-padding failure mode identified and guarded by an assertion
- [x] Candidate inventory frozen: 92 decoder projections, 287,309,824 weights
- [x] Six attention layers identified: 2, 5, 8, 10, 12, and 14
- [x] BF16 RefCOCO validation baseline: REC 62.90, mean GIoU 0.4671,
  precise-IoU statistic 0.2365, parse failure 0%
- [x] BF16 VQAv2 baseline: 76.70
- [x] BF16 POPE baseline: 87.99
- [x] Hardware-matched Blackwell BF16 baseline: REC 62.20, mean GIoU
  0.4654, VQAv2 76.77, POPE 87.97, parse failure 0%
- [x] Primary metric and recovery formula frozen before profiling
- [x] Mechanistic sensitivity prediction frozen before profiling
- [x] Uniform RTN W8 baseline
- [x] Uniform RTN W4 deployment anchor
- [x] Uniform RTN W3 stress diagnostic
- [ ] Strong-PTQ W8/W4/W3 curve
- [ ] W4/W8 candidate bank
- [x] Grounding and VQA sensitivity maps over all 92 projections
- [x] Initial exact-cost GCQ allocation and matched-memory random, VQA-guided,
  and all-attention controls
- [ ] Transfer, systems, and candidate-box experiments

## Current three-table result package

All rows below were run through the same frozen evaluator on the two Blackwell
GPUs. Decoder payload is nominal packed weight code only; QDQ runtime allocation
is not an actual deployment-memory measurement.

### Table 1 — Effect of quantization

| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | REC parse fail | VQA | POPE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 548.00 | 62.20 | 0.4654 | 0.00% | 76.77 | 87.97 |
| RTN W8 | 274.00 | 63.70 | 0.4669 | 0.00% | 76.70 | 88.02 |
| RTN W4 | 137.00 | 59.20 | 0.4318 | 0.00% | 75.25 | 87.86 |
| RTN W3 | 102.75 | 3.20 | -0.7057 | 72.70% | 60.27 | 75.64 |
| GCQ W4/W8 additive pilot | 146.00 | 59.50 | 0.4417 | 0.00% | 75.75 | 88.14 |

### Table 2 — General capability at the exact 9 MiB restoration budget

| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |
|---|---:|---:|---:|---:|:---:|
| uniform W4 | 75.25 | +0.00 | 87.86 | +0.00 | anchor |
| GCQ additive pilot | 75.75 | +0.50 | 88.14 | +0.29 | pass |
| all attention | 75.60 | +0.35 | 88.04 | +0.19 | pass |
| VQA-guided | 75.63 | +0.38 | 87.99 | +0.13 | pass |

### Table 3 — Grounding restoration at the exact 9 MiB budget

| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI on gain | mean GIoU |
|---|---:|---:|---:|---:|---:|
| BF16 | 62.20 | +3.00 | 100.0% ceiling | -- | 0.4654 |
| uniform W4 | 59.20 | +0.00 | 0.0% anchor | -- | 0.4318 |
| GCQ additive pilot | 59.50 | +0.30 | 10.0% | [-1.85, +2.33] | 0.4417 |
| all attention | 60.60 | +1.40 | 46.7% | [-0.84, +3.56] | 0.4526 |
| VQA-guided | 60.90 | +1.70 | 56.7% | [-0.51, +3.76] | 0.4584 |
| random, 10-seed mean | 60.15 | +0.95 | 31.7% | seed range 58.60-61.70 REC | -- |

The initial LFM result is a reportable negative/qualification, not a GCQ win.
The additive pilot recovers 10.0% and does not beat the matched controls. None of
the three named REC gains has a paired 95% interval excluding zero. All three
named arms nevertheless pass the VQA and POPE preservation constraint.

## E1 — quantization curves

Run BF16, W8, W4, and W3 under RTN and one strong PTQ method. Every row reports
REC@0.5, mean GIoU, precise-IoU statistic, parse failure and form counts, VQAv2,
POPE, logical/packed weight bytes, GPU model, and elapsed time.

| Quantizer | Precision | REC | VQA | POPE | State |
|---|---:|:---:|:---:|:---:|---|
| none | BF16 | 62.20 | 76.77 | 87.97 | complete on Blackwell |
| RTN | W8 | 63.70 | 76.70 | 88.02 | complete on Blackwell |
| RTN | W4 | 59.20 | 75.25 | 87.86 | complete; primary anchor |
| RTN | W3 | 3.20 | 60.27 | 75.64 | complete; stress diagnostic |
| strong PTQ | W8 | pending | pending | pending | not built |
| strong PTQ | W4 | pending | pending | pending | not built |
| strong PTQ | W3 | pending | pending | pending | not built |

- [x] Confirm each RTN run touched exactly 92 projections
- [x] Confirm BF16/W8 parse behavior before accepting the curve
- [ ] Freeze the strong-PTQ calibration manifest before building Hessians
- [x] Reject any W4 anchor whose result is dominated by schema drift: RTN W4
  has 0% parse failure and a clean 3.0-point REC drop
- [x] Select the deployed quantizer once, before looking at module rankings:
  group-128 symmetric RTN W4 is the primary LFM anchor; strong PTQ is a
  robustness curve, not a replacement selected after seeing maps

## E2 — capability-sensitivity maps

Starting from the finalized W4 anchor, promote one projection at a time to W8.

- [x] Create a training/profiling set disjoint by image from reported evaluation
- [x] Measure all 92 grounding marginal effects
- [x] Measure all 92 VQA marginal effects
- [x] Use raw marginal gain for architectural/mechanistic conclusions
- [x] Use gain per exact added byte for budgeted allocation
- [ ] Establish a decoded-effect noise floor before interpreting the ranking
- [x] Report Spearman correlation and top-k overlap between maps
- [x] Report top-k share by attention, convolution, and MLP family
- [x] Report layer/depth concentration
- [ ] Rerank a frozen shortlist with decoded REC/GIoU if the proxy is noisy

Observed map result: grounding-versus-VQA raw-gain Spearman rho = 0.171
(p = 0.103), with 4/10 top-ten overlap. The grounding raw top ten contain three
attention, two convolution, and five MLP projections. This falsifies the
pre-registered attention-concentration prediction. The gain-per-byte ranking is
attention-heavy, but that is a budget-efficiency result rather than evidence of
an attention-specific mechanism.

Pre-registered grounding prediction:

- At least 6 of the raw-gain top 10 are attention projections
- At least 4 of the top 10 are `k_proj` or `v_proj`
- At most 3 of the top 10 are convolution projections
- At most 3 of the top 10 are MLP projections
- Strongest attention layers are expected near layers 8, 10, and 12
- Layer 2 is not expected among the top three attention layers

Falsification is reportable: fewer than four attention modules in the top ten
rejects the attention-specific generalization; five or more convolution modules
reframes the result as token-mixing rather than attention; six or more MLP
modules makes the Qwen mechanism architecture-specific.

## E3 — matched-memory allocation

Freeze one added-byte budget before final evaluation. A natural first LFM budget
is approximately +6% of the W4 decoder payload because promoting all 24 attention
projections costs 9.0 MiB, or +6.6%; exact byte equality, not module count or
nominal average bits, governs every comparison.

- [x] Uniform W4 anchor
- [x] Additive GCQ pilot allocation from grounding gain per byte
- [x] Random allocation, 10 fixed seeds
- [x] VQA-guided allocation
- [ ] Magnitude/reconstruction-error allocation
- [ ] MABA-style modality/reconstruction allocation
- [x] All-attention architecture control
- [x] Assert identical 9,437,184 added bytes for every promoted arm
- [x] Record exact member lists and hashes before evaluation
- [x] Evaluate REC, GIoU, parse failure, VQA, and POPE for the three named arms
- [x] Compute paired image-clustered 95% confidence intervals
- [x] Report absolute gain beside recovery percentage

## E4 — transfer and object scale

- [ ] RefCOCO selection/test split evaluation
- [ ] RefCOCOg held-out evaluation
- [ ] Held-out ODinW evaluation with raw generations retained
- [ ] Outcome-independent relative object-area quartiles
- [ ] Per-dataset ODinW results and image-clustered bootstrap intervals
- [ ] Verify no selection/evaluation image overlap

## E5 — semantic versus coordinate diagnostic

- [ ] Build fixed candidate-box examples without using evaluated model outputs
- [ ] Ask BF16, W4, and GCQ to select the referred candidate box
- [ ] Compare candidate selection with free coordinate generation
- [ ] Determine whether quantization harms semantic region association,
  coordinate decoding, or output-format compliance

## E6 — systems measurements

- [ ] Pack W4 and mixed W4/W8 payloads and report actual bytes
- [ ] Separate decoder payload, scale/metadata overhead, and untouched weights
- [ ] Measure peak CUDA memory after warm-up
- [ ] Measure end-to-end REC latency and throughput with fixed batch/image set
- [ ] Record image token/tile counts because they differ from Qwen
- [ ] Run latency only on otherwise idle RTX PRO 6000 GPUs
- [ ] Optional only after the core result: compare with an external detector

## Required final artifacts

- [x] Quantization-curve table for BF16 and RTN W8/W4/W3
- [ ] LFM grounding-versus-VQA sensitivity figure
- [x] Initial matched-memory allocation table with confidence intervals
- [ ] RefCOCO/RefCOCOg/ODinW transfer and size table
- [ ] Memory/latency table
- [ ] Candidate-box diagnostic table
- [x] Initial cross-model conclusion: the LFM additive pilot does not confirm the
  Qwen mechanism; conditional/decode reranking and the remaining controls are
  required before treating this as the final cross-model verdict
- [ ] Update the abstract only after the LFM result is complete

## Scope cuts until the core replication is complete

- Do not run LFM2.5-VL-3B.
- Do not run recovery training or LoRA.
- Do not add broad benchmark suites.
- Do not tune on ODinW or held-out RefCOCO/RefCOCOg results.
- Do not treat strict output-schema compliance as localization accuracy.

## Blackwell run log

- 2026-08-22: allocated two RTX PRO 6000 Blackwell Server Edition GPUs, 96 GB
  each, CUDA compute capability 12.0, PyTorch 2.9.1+cu128.
- 2026-08-22: BF16 CUDA matrix-multiply smoke passed on both devices.
- 2026-08-22: two unrelated `alignment_lifecycle` workers were stopped at the
  owner's request; both devices verified at 0 MiB used before LFM launch.
- 2026-08-22: full hardware-matched BF16 and RTN W8/W4/W3 REC, VQAv2, and POPE
  matrix completed. Every W8/W4 REC generation parsed; W4 reduced REC 62.2 to
  59.2 while VQA moved 76.77 to 75.25 and POPE moved 87.97 to 87.86. W3 reduced
  REC to 3.2 with 72.7% parse failure while retaining 60.27 VQA and 75.64 POPE.
- 2026-08-22: grounding and VQA profiler smoke passed with exact W4 restoration;
  full 92-by-2 sensitivity run launched on both Blackwells.
- 2026-08-23: both 92-projection maps completed. Raw-gain rho was 0.171 with
  4/10 top-ten overlap; the pre-registered attention-concentration prediction
  was falsified.
- 2026-08-23: all 13 exact-9-MiB REC arms completed: GCQ additive pilot,
  all-attention, VQA-guided, and ten frozen random controls. Image-clustered
  paired intervals were computed with 10,000 resamples.
- 2026-08-23: VQA and POPE constraints completed for all three named arms; every
  arm remained within 1.5 points of uniform W4.
- RTN run outputs: `$GCQ_RUNS/lfm_blackwell/`
