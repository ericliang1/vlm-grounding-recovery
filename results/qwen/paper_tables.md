## Table 1 — Matched budget: every allocation arm costs the same

All promotion arms hold an identical number of decoder parameters at 8 bits, costed through the same candidate-bank rows, so any difference between them is attributable to *which* modules were chosen and nothing else. `historical_coarse` is the deliberate off-budget control.

| arm | promoted modules | promoted params | added bytes | added MiB | decoder payload MiB | avg decoder bits |
|---|---:|---:|---:|---:|---:|---:|
| uniform W4 (anchor) | 0 | 0 | 0 | 0.0 | 693.0 | 4.0 |
| **GCQ (ours)** | 13 | 31,457,280 | 15,728,640 | 15.0 | 708.0 | 4.0893 |
| VQA-driven | 14 | 31,457,280 | 15,728,640 | 15.0 | 708.0 | 4.0893 |
| MABA-style | 15 | 31,457,280 | 15,728,640 | 15.0 | 708.0 | 4.0893 |
| additive-GCQ | 15 | 31,457,280 | 15,728,640 | 15.0 | 708.0 | 4.0893 |
| random (×10 seeds) | 13-15 | 31,457,280 | 15,728,640 | 15.0 | 708.0 | 4.0893 |
| coarse GCQ v1 *(off-budget control)* | 28 | 88,080,384 | 44,040,192 | 42.0 | 735.0 | 4.25 |

Promotion premium over uniform W4: **+15.0 MiB on a 693.0 MiB decoder = +2.2 % weight memory** (4.0000 → 4.0893 average decoder bits).

Module *counts* differ (13-15) while the byte cost is identical, because q/k/v/o and gate/up/down projections have different shapes; the budget is enforced on exact packed payload bytes, not on module count.

## Table 2 — Effect of quantization: what is being repaired

Qwen3-VL-2B-Instruct, `rec_eval_refcoco_val_1k` (n=1000) for grounding, VQAv2-val 5k, POPE 9k. Floor-corrected retention R' = (score − floor)/(BF16 − floor); floors are the blind-model controls measured in v1 (grounding 3.0, VQA 36.8, POPE 50.0).

| config | REC@0.5 | mean GIoU | parse fail | VQA | POPE | R' grounding | R' VQA | R' POPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 88.9 | 0.7972 | 0.0 | 81.1 | 89.4 | 100.0 | 100.0 | 100.0 |
| W8 RTN | 88.7 | 0.7991 | 0.0 | 81.3 | 89.4 | 99.8 | 100.3 | 100.1 |
| W4 RTN | 84.5 | 0.7538 | 0.0 | 78.0 | 88.8 | 94.9 | 92.8 | 98.4 |
| W4 A8 | 82.8 | 0.7335 | 0.3 | 77.5 | 88.7 | 92.9 | 91.8 | 98.2 |
| W3 RTN | 0.0 | -1.0000 | 100.0 | 1.3 | 50.4 | -3.5 | -80.1 | 1.1 |
| W8 GPTQ † | 86.2 | 0.7909 | 0.0 | -- | -- | 96.9 | -- | -- |
| W4 GPTQ | 85.4 | 0.7447 | 0.2 | 78.1 | 89.4 | 95.9 | 93.2 | 99.9 |
| W3 GPTQ | 0.0 | -1.0000 | 100.0 | 17.7 | 59.4 | -3.5 | -43.2 | 23.9 |

W4 is the deployment point: grounding falls 88.9 → 84.5 (−4.4 points) while VQA falls 81.1 → 78.0 and POPE is near-lossless. W3 is a global collapse under both quantizers and is reported as a stress diagnostic only.

† `W8 GPTQ` was measured on n=500, not n=1000; it is not directly comparable to the other rows and should either be re-run at n=1000 or dropped.

**Scorer warning.** The VQA column here is the v1 *approximate* scorer. The VQA column in Table 3 is the corrected official normalization with leave-one-annotator-out soft accuracy. On the identical 5k subset and the identical BF16 model the two differ by 1.08 points (81.14 vs 80.06), so **VQA values must not be compared across Tables 2 and 3.** Either re-score the v1 ladder with the official evaluator or drop VQA/POPE from Table 2 and keep it a pure grounding ladder.

## Table 3 — General capability is preserved (no trade-off)

VQAv2-val 5,000 questions, official normalization with leave-one-annotator-out soft accuracy (NOT the v1 approximate scorer used in Table 2); POPE 9,000 questions across random/popular/adversarial. Pre-registered constraint: within 1.5 absolute points of the arm's own quantized base (uniform W4). Malformed generations: 0 on every POPE run.

| arm | VQA | Δ vs W4 | POPE | Δ vs W4 | constraint |
|---|---:|---:|---:|---:|:--|
| uniform W4 (anchor) | 77.39 | +0.00 | 89.40 | +0.00 | — (anchor) |
| **GCQ (ours)** | 77.84 | +0.45 | 89.37 | -0.03 | pass |
| VQA-driven | 78.28 | +0.89 | 89.33 | -0.07 | pass |
| MABA-style | 78.18 | +0.79 | 89.30 | -0.10 | pass |
| additive-GCQ | 78.19 | +0.80 | 89.29 | -0.11 | pass |
| coarse GCQ v1 *(off-budget control)* | 77.84 | +0.45 | 89.21 | -0.19 | pass |
| random seed 01 | 78.52 | +1.13 | 89.13 | -0.27 | pass |
| random seed 02 | 78.27 | +0.88 | 89.28 | -0.12 | pass |
| random seed 03 | 77.96 | +0.57 | 89.36 | -0.04 | pass |
| random seed 04 | 78.16 | +0.77 | 89.47 | +0.07 | pass |
| random seed 05 | 78.13 | +0.74 | 89.24 | -0.16 | pass |
| random seed 06 | 77.79 | +0.40 | 89.30 | -0.10 | pass |
| random seed 07 | 78.11 | +0.72 | 89.40 | +0.00 | pass |
| random seed 08 | 77.82 | +0.43 | 89.13 | -0.27 | pass |
| random seed 09 | 78.14 | +0.75 | 89.28 | -0.12 | pass |
| random seed 10 | 78.04 | +0.65 | 89.46 | +0.06 | pass |
| BF16 reference | 80.06 | +2.67 | 89.40 | +0.00 | — |

Every arm passes on both axes, and the spread across all 17 quantized arms is 1.1 points of VQA and 0.3 points of POPE. Restoring grounding costs no general capability, and no allocation buys general capability either.

## Table 4 — Grounding restoration at matched memory

`rec_eval_refcoco_val_1k` (n=1000). Primary columns use the frozen evaluation parser and the pre-registered anchor and recovery formula (`gcq_upgrade_protocol.json`: recovery = (candidate − W4)/(BF16 − W4)). The right-hand block re-scores the same generations with a format-tolerant parser that accepts a box under an alternate key or with string-typed coordinates, as a robustness check.

| arm | REC@0.5 | mean GIoU | precise-IoU AUC | parse fail | **recovery** | REC (format-tolerant) | parse fail | recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 (ceiling) | 89.0 | 0.7988 | 0.7401 | 0.0 | — | 89.0 | 0.0 | — |
| uniform W4 (anchor) | 70.9 | 0.4359 | 0.5528 | 18.5 | — | 78.3 | 6.4 | — |
| **GCQ (ours)** | 84.6 | 0.726 | 0.6717 | 2.4 | 75.7 | 85.7 | 0.9 | 69.2 |
| VQA-driven | 82.3 | 0.6793 | 0.6504 | 4.9 | 63.0 | 84.3 | 1.6 | 56.1 |
| MABA-style | 75.7 | 0.5468 | 0.5988 | 12.1 | 26.5 | 84.6 | 1.1 | 58.9 |
| additive-GCQ | 59.9 | 0.2164 | 0.4731 | 30.8 | -60.8 | 79.9 | 5.2 | 15.0 |
| coarse GCQ v1 *(off-budget control)* | 72.8 | 0.4998 | 0.5759 | 14.9 | 10.5 | 80.4 | 5.1 | 19.6 |
| random, mean of 10 | 68.0 | 0.3896 | 0.5383 | 21.2 | -15.7 | 82.8 | 2.8 | 41.8 |
| random, best of 10 | 81.0 | -- | -- | -- | -- | 85.5 | -- | -- |
| *diag: independent GPTQ W4* | 82.0 | 0.7208 | 0.6418 | 0.2 | — | 82.0 | 0.2 | — |

**Paired image-clustered bootstrap** (10,000 resamples, clustered on image, seed 0), GCQ minus each control, REC@0.5 points:

| contrast | frozen parser | format-tolerant |
|---|---|---|
| GCQ − uniform W4 | +13.70 [+10.24, +17.26] | +7.40 [+4.91, +9.91] |
| GCQ − random (pooled mean) | +16.55 [+14.16, +19.05] | +2.93 [+1.59, +4.27] |
| GCQ − VQA-driven | +2.30 [+0.31, +4.29] | +1.40 [-0.10, +2.94] *(n.s.)* |
| GCQ − MABA-style | +8.90 [+5.68, +12.30] | +1.10 [-0.41, +2.64] *(n.s.)* |
| GCQ − coarse GCQ v1 | +11.80 [+8.91, +14.88] | +5.30 [+3.16, +7.57] |

Under the pre-registered definition GCQ recovers **75.7 %** of the uniform-W4 grounding loss on REC@0.5 and **79.9 %** on the protocol's primary macro-GIoU objective, at +2.2 % decoder weight memory, and beats every matched-memory control. Under format-tolerant re-scoring the recovery is 69.2 % and the margin over the principled controls is no longer individually significant at n=1000; the ordering is unchanged.

