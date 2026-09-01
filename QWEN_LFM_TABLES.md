# Current Qwen and LFM Results

Grounding numbers are from the 1,000-example RefCOCO validation evaluation unless a different split is stated.

## Qwen3-VL-2B-Instruct

### Table 2 — General capability at the exact 15 MiB allocation budget

| Arm | VQA | Delta vs W4 | POPE | Delta vs W4 | Constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 77.39 | +0.00 | 89.40 | +0.00 | Anchor |
| **GCQ** | **77.84** | **+0.45** | **89.37** | **-0.03** | Pass |
| VQA-guided | 78.28 | +0.89 | 89.33 | -0.07 | Pass |
| MABA-style | 78.18 | +0.79 | 89.30 | -0.10 | Pass |

Every arm has the same 15 MiB promotion budget, except the BF16 reference, which is not shown in this matched-budget table. The constraint is performance within 1.5 absolute points of uniform W4 on each task.

### Table 3 — Grounding restoration at the exact 15 MiB allocation budget

| Arm | REC@0.5 | Gain vs W4 | Recovery | Mean GIoU |
|---|---:|---:|---:|---:|
| BF16 | 89.0 | +10.7 | 100% ceiling | 0.7988 |
| Uniform W4 | 78.3 | +0.0 | 0% anchor | 0.6164 |
| **GCQ** | **85.7** | **+7.4** | **69.2%** | **0.7506** |
| VQA-guided | 84.3 | +6.0 | 56.1% | 0.7299 |
| MABA-style | 84.6 | +6.3 | 58.9% | 0.7349 |

For Qwen, recovery is `(arm - 78.3) / (89.0 - 78.3)`. The frozen strict parser gives 75.7% recovery; 69.2% is the format-tolerant/schema result used here.

## LFM2.5-VL-1.6B

### Table 2 — General capability at the exact 30 MiB allocation budget

| Arm | VQA | Delta vs W4 | POPE | Delta vs W4 | Constraint |
|---|---:|---:|---:|---:|:---:|
| Uniform W4 | 81.17 | +0.00 | 88.36 | +0.00 | Anchor |
| **GCQ** | **81.29** | **+0.12** | **88.72** | **+0.37** | Pass |
| VQA-guided | 81.29 | +0.12 | 88.58 | +0.22 | Pass |
| MABA-style | 81.18 | +0.01 | 88.28 | -0.08 | Pass |

### Table 3 — Grounding restoration at the exact 30 MiB allocation budget

| Arm | REC@0.5 | Gain vs W4 | Recovery | Mean GIoU |
|---|---:|---:|---:|---:|
| BF16 | 45.60 | +6.00 | 100% ceiling | 0.3464 |
| Uniform W4 | 39.60 | +0.00 | 0% anchor | 0.3031 |
| **GCQ** | **42.00** | **+2.40** | **40.0%** | **0.3170** |
| VQA-guided | 41.70 | +2.10 | 35.0% | 0.3111 |
| MABA-style | 40.50 | +0.90 | 15.0% | 0.3155 |

For LFM, recovery is `(arm - 39.6) / (45.6 - 39.6)`. The validation recovery is 40.0%. On the full RefCOCO splits, recovery is 52.3% on testA and 45.8% on testB.
