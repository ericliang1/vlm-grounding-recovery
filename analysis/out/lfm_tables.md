# LFM2.5-VL-450M Blackwell result tables

All scores use the frozen LFM evaluator. Decoder payload is nominal packed weight code only; runtime QDQ memory is not a deployment-memory measurement.

## Table 1 — Effect of quantization

| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | REC parse fail | VQA | POPE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 548.00 | 62.20 | 0.4654 | 0.00% | 76.77 | 87.97 |
| RTN W8 | 274.00 | 63.70 | 0.4669 | 0.00% | 76.70 | 88.02 |
| RTN W4 | 137.00 | 59.20 | 0.4318 | 0.00% | 75.25 | 87.86 |
| RTN W3 | 102.75 | 3.20 | -0.7057 | 72.70% | 60.27 | 75.64 |
| GCQ W4/W8 additive pilot | 146.00 | 59.50 | 0.4417 | 0.00% | 75.75 | 88.14 |

## Table 2 — General capability at the exact 9 MiB restoration budget

| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |
|---|---:|---:|---:|---:|:---:|
| uniform W4 | 75.25 | +0.00 | 87.86 | +0.00 | anchor |
| GCQ additive pilot | 75.75 | +0.50 | 88.14 | +0.29 | pass |
| all attention | 75.60 | +0.35 | 88.04 | +0.19 | pass |
| VQA-guided | 75.63 | +0.38 | 87.99 | +0.13 | pass |

## Table 3 — Grounding restoration at the exact 9 MiB budget

| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI on gain | mean GIoU |
|---|---:|---:|---:|---:|---:|
| BF16 | 62.20 | +3.00 | 100.0% ceiling | -- | 0.4654 |
| uniform W4 | 59.20 | +0.00 | 0.0% anchor | -- | 0.4318 |
| GCQ additive pilot | 59.50 | +0.30 | 10.0% | [-1.85, +2.33] | 0.4417 |
| all attention | 60.60 | +1.40 | 46.7% | [-0.84, +3.56] | 0.4526 |
| VQA-guided | 60.90 | +1.70 | 56.7% | [-0.51, +3.76] | 0.4584 |
| random, 10-seed mean | 60.15 | +0.95 | 31.7% | seed range 58.60-61.70 REC | -- |
