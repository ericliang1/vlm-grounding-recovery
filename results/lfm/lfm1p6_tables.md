# LFM2.5-VL-1.6B extended Blackwell result tables

## Table 1 — Effect of quantization

| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | parse fail | VQA | POPE |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1976.00 | 45.60 | 0.3464 | 0.10% | 81.64 | 88.94 |
| RTN W8 | 988.00 | 45.90 | 0.3442 | 0.20% | 81.53 | 88.89 |
| RTN W4 | 494.00 | 39.60 | 0.3031 | 0.10% | 81.17 | 88.36 |
| RTN W3 | 370.50 | 17.20 | 0.0865 | 5.90% | 74.85 | 88.46 |
| primary GPR W4/W8 | 524.00 | 42.00 | 0.3170 | 0.10% | 81.29 | 88.72 |

## Table 2 — General capability at the exact 30 MiB budget

| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |
|---|---:|---:|---:|---:|:---:|
| uniform W4 | 81.17 | +0.00 | 88.36 | +0.00 | anchor |
| GPR token-KL additive (primary) | 81.29 | +0.12 | 88.72 | +0.37 | pass |
| decoded + interaction rerank | 81.17 | -0.00 | 88.29 | -0.07 | pass |
| all attention | 81.27 | +0.10 | 88.42 | +0.07 | pass |
| VQA-guided | 81.29 | +0.12 | 88.58 | +0.22 | pass |
| MABA-style | 81.18 | +0.01 | 88.28 | -0.08 | pass |
| weight reconstruction | 81.12 | -0.05 | 87.93 | -0.42 | pass |

## Table 3 — Grounding restoration at the exact 30 MiB budget

| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI | mean GIoU |
|---|---:|---:|---:|---:|---:|
| BF16 | 45.60 | +6.00 | 100% ceiling | -- | 0.3464 |
| uniform W4 | 39.60 | +0.00 | 0% anchor | -- | 0.3031 |
| GPR token-KL additive (primary) | 42.00 | +2.40 | 40.0% | [+0.31, +4.47] | 0.3170 |
| decoded + interaction rerank | 41.00 | +1.40 | 23.3% | [-1.11, +3.89] | 0.3241 |
| all attention | 39.90 | +0.30 | 5.0% | [-1.83, +2.46] | 0.3048 |
| VQA-guided | 41.70 | +2.10 | 35.0% | [+0.10, +4.14] | 0.3111 |
| MABA-style | 40.50 | +0.90 | 15.0% | [-1.62, +3.63] | 0.3155 |
| weight reconstruction | 39.10 | -0.50 | -8.3% | [-2.88, +1.89] | 0.3052 |
| random, 10-seed mean | 40.12 | +0.52 | 8.7% | seed range 38.00-42.30 REC | -- |

## Direct contrasts for primary additive GPR

| Contrast | REC difference | image-clustered 95% CI |
|---|---:|---:|
| primary vs gpr decoded interaction | +1.00 | [-1.64, +3.68] |
| primary vs all attention | +2.10 | [-0.10, +4.16] |
| primary vs vqa guided | +0.30 | [-1.61, +2.24] |
| primary vs maba style | +1.50 | [-0.97, +3.87] |
| primary vs weight reconstruction | +2.90 | [+0.40, +5.35] |
| primary vs pooled random | +1.88 | [+0.28, +3.43] |
