# Current Qwen and LFM Results

Grounding numbers are from the 1,000-example RefCOCO validation evaluation unless a different split is stated.

## Qwen3-VL-2B-Instruct

### Table 2 — General capability at the exact 15 MiB allocation budget

| Arm | VQA | Delta vs W4 | POPE | Delta vs W4 | Constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 77.39 | +0.00 | 89.40 | +0.00 | Anchor |
| **GPR** | **77.84** | **+0.45** | **89.37** | **-0.03** | Pass |
| VQA-guided | 78.28 | +0.89 | 89.33 | -0.07 | Pass |
| MABA-style | 78.18 | +0.79 | 89.30 | -0.10 | Pass |

Every arm has the same 15 MiB promotion budget, except the BF16 reference, which is not shown in this matched-budget table. The constraint is performance within 1.5 absolute points of uniform W4 on each task.

### Table 3 — Grounding restoration at the exact 15 MiB allocation budget

| Arm | REC@0.5 | Gain vs W4 | Recovery | Mean GIoU |
|---|---:|---:|---:|---:|
| BF16 | 89.0 | +10.7 | 100% ceiling | 0.7988 |
| Uniform W4 | 78.3 | +0.0 | 0% anchor | 0.6164 |
| **GPR** | **85.7** | **+7.4** | **69.2%** | **0.7506** |
| VQA-guided | 84.3 | +6.0 | 56.1% | 0.7299 |
| MABA-style | 84.6 | +6.3 | 58.9% | 0.7349 |

For Qwen, recovery is `(arm - 78.3) / (89.0 - 78.3)`. The frozen strict parser gives 75.7% recovery; 69.2% is the format-tolerant/schema result used here.

## LFM2.5-VL-1.6B

### Table 2 — General capability at the exact 30 MiB allocation budget

| Arm | VQA | Delta vs W4 | POPE | Delta vs W4 | Constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 81.17 | +0.00 | 88.36 | +0.00 | Anchor |
| **GPR** | **81.29** | **+0.12** | **88.72** | **+0.37** | Pass |
| VQA-guided | 81.29 | +0.12 | 88.58 | +0.22 | Pass |
| MABA-style | 81.18 | +0.01 | 88.28 | -0.08 | Pass |

### Table 3 — Grounding restoration at the exact 30 MiB allocation budget

| Arm | REC@0.5 | Gain vs W4 | Recovery | Mean GIoU |
|---|---:|---:|---:|---:|
| BF16 | 45.60 | +6.00 | 100% ceiling | 0.3464 |
| Uniform W4 | 39.60 | +0.00 | 0% anchor | 0.3031 |
| **GPR** | **42.00** | **+2.40** | **40.0%** | **0.3170** |
| VQA-guided | 41.70 | +2.10 | 35.0% | 0.3111 |
| MABA-style | 40.50 | +0.90 | 15.0% | 0.3155 |

For LFM, recovery is `(arm - 39.6) / (45.6 - 39.6)`. The validation recovery is 40.0%. On the full RefCOCO splits, recovery is 52.3% on testA and 45.8% on testB.

## LFM2.5-VL-1.6B — model-normalised 11 MiB budget (the numbers in the paper's Table 1)

Promoted arms and the W4 anchor were run on V100 GPUs; the BF16 grounding ceiling
is the L40S measurement, so the recovery percentages use a cross-hardware ceiling
(raw gains over W4 are same-hardware). See `docs/lfm_pipeline.md` for the run log.

### General capability at the exact 11 MiB allocation budget

| Arm | VQA | Delta vs W4 | POPE | Delta vs W4 | Constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 81.19 | +0.00 | 88.40 | +0.00 | Anchor |
| **GPR** | **81.33** | **+0.14** | **88.62** | **+0.22** | Pass |
| VQA-guided | 81.20 | +0.01 | 88.43 | +0.03 | Pass |
| MABA-style | 81.22 | +0.03 | 88.30 | -0.10 | Pass |

### Grounding restoration at the exact 11 MiB allocation budget

| Arm | REC@0.5 | Gain vs W4 | Recovery | Mean GIoU |
|---|---:|---:|---:|---:|
| BF16 (L40S ceiling) | 45.20 | +5.50 | 100% ceiling | 0.3419 |
| Uniform W4 | 39.70 | +0.00 | 0% anchor | 0.3047 |
| **GPR** | **41.40** | **+1.70** | **30.9%** | 0.3076 |
| VQA-guided | 41.10 | +1.40 | 25.5% | 0.3072 |
| MABA-style | 40.10 | +0.40 | 7.3% | **0.3092** |

For LFM at 11 MiB, recovery is `(arm - 39.7) / (45.2 - 39.7)`.

## Which LFM budget appears where

| | 30 MiB (+6.1% of the W4 decoder) | 11 MiB (+2.2%, matches Qwen's relative premium) |
|---|---|---|
| GPR REC@0.5 / recovery | 42.00 / **40.0%** | 41.40 / **30.9%** |
| in the submitted paper | abstract, Section 4 text, Figure 1 | Table 1 |
| source tables | `results/lfm/lfm1p6_tables.md` | `docs/lfm_pipeline.md` (this section) |
