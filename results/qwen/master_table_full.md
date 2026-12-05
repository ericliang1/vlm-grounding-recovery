# Complete per-config master table

18 configurations (BF16 + 17 arms). Memory audited CPU-only over 196 bank projections; `matched_arms_share_one_budget=True`, single budget = 15,728,640 bytes; `arms_disagreeing_with_plan_cost` = 0.
Decoder = 1,409,286,144 params. Uniform-W4 code bytes 704,643,072; uniform-W8 1,409,286,144.

| config | mods | promoted params | added MiB | payload MiB | avg bits | REC@0.5 | GIoU | pf % | recovery % | probe GIoU | probe pf % | VQA | POPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | — | — | — | 2688.0 | 16.00 | 89.0 | 0.7988 | 0.0 | — | — | — | 80.06 | 89.4 |
| all_w4 | 0 | 0 | 0.0 | 693.0 | 4.0000 | 70.9 | 0.4359 | 18.5 | — | 0.4519 | 13.7 | 77.39 | 89.4 |
| gpr_primary | 13 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 84.6 | 0.726 | 2.4 | 75.7 | 0.6771 | 0.8 | 77.84 | 89.37 |
| gpr_secondary_b4_25 | 13 | 31,457,280 | 15.0 | 708.0 | 4.0893 | — | — | — | — | 0.6771 | 0.8 | 77.84 | 89.37 |
| vqa_driven | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 82.3 | 0.6793 | 4.9 | 63.0 | 0.6534 | 2.1 | 78.28 | 89.33 |
| maba_style_additive | 15 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 75.7 | 0.5468 | 12.1 | 26.5 | 0.6173 | 4.5 | 78.18 | 89.3 |
| additive_gpr | 15 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 59.9 | 0.2164 | 30.8 | -60.8 | 0.3760 | 17.8 | 78.19 | 89.29 |
| historical_coarse | 28 | 88,080,384 | 42.0 | 735.0 | 4.2500 | 72.8 | 0.4998 | 14.9 | 10.5 | 0.5170 | 9.8 | 77.84 | 89.21 |
| random_seed_01 | 15 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 67.0 | 0.369 | 22.6 | -21.5 | 0.4757 | 12.5 | 78.52 | 89.13 |
| random_seed_02 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 73.9 | 0.5077 | 14.6 | 16.6 | 0.5515 | 8.6 | 78.27 | 89.28 |
| random_seed_03 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 68.0 | 0.4068 | 19.7 | -16.0 | 0.5488 | 8.0 | 77.96 | 89.36 |
| random_seed_04 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 47.7 | -0.0264 | 44.6 | -128.2 | 0.2150 | 27.5 | 78.16 | 89.47 |
| random_seed_05 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 73.9 | 0.5026 | 14.6 | 16.6 | 0.5795 | 6.4 | 78.13 | 89.24 |
| random_seed_06 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 79.5 | 0.6244 | 7.9 | 47.5 | 0.6364 | 3.5 | 77.79 | 89.3 |
| random_seed_07 | 13 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 53.8 | 0.0862 | 38.7 | -94.5 | 0.2337 | 26.6 | 78.11 | 89.4 |
| random_seed_08 | 13 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 62.3 | 0.2764 | 27.7 | -47.5 | 0.4786 | 12.5 | 77.82 | 89.13 |
| random_seed_09 | 13 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 81.0 | 0.6473 | 6.6 | 55.8 | 0.6303 | 3.3 | 78.14 | 89.28 |
| random_seed_10 | 14 | 31,457,280 | 15.0 | 708.0 | 4.0893 | 73.4 | 0.5023 | 14.8 | 13.8 | 0.5381 | 8.6 | 78.04 | 89.46 |

`gpr_secondary_b4_25` has no REC row: its member set is byte-identical to `gpr_primary`, so the comparison plan deduplicated them (17 labels -> 16 unique states) and the dev array evaluated the state once.

## POPE per variant (all 18 configs)

| config | random acc | random F1 | popular acc | popular F1 | adversarial acc | adversarial F1 | malformed | overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 91.5 | 90.9 | 89.2 | 88.6 | 87.5 | 87.1 | 0 | 89.4 |
| all_w4 | 91.4 | 90.8 | 89.6 | 89.0 | 87.2 | 86.8 | 0 | 89.4 |
| gpr_primary | 91.3 | 90.6 | 89.6 | 88.9 | 87.2 | 86.8 | 0 | 89.37 |
| gpr_secondary_b4_25 | 91.3 | 90.6 | 89.6 | 88.9 | 87.2 | 86.8 | 0 | 89.37 |
| vqa_driven | 91.4 | 90.7 | 89.6 | 89.0 | 87.0 | 86.6 | 0 | 89.33 |
| maba_style_additive | 91.0 | 90.3 | 89.6 | 88.9 | 87.2 | 86.7 | 0 | 89.3 |
| additive_gpr | 91.4 | 90.7 | 89.5 | 89.0 | 86.9 | 86.6 | 0 | 89.29 |
| historical_coarse | 91.6 | 91.0 | 89.3 | 88.8 | 86.7 | 86.5 | 0 | 89.21 |
| random_seed_01 | 91.0 | 90.2 | 89.4 | 88.7 | 87.0 | 86.5 | 0 | 89.13 |
| random_seed_02 | 91.4 | 90.7 | 89.4 | 88.8 | 87.1 | 86.7 | 0 | 89.28 |
| random_seed_03 | 91.3 | 90.6 | 89.6 | 89.0 | 87.2 | 86.7 | 0 | 89.36 |
| random_seed_04 | 91.4 | 90.7 | 89.7 | 89.1 | 87.3 | 86.9 | 0 | 89.47 |
| random_seed_05 | 91.3 | 90.6 | 89.4 | 88.8 | 87.0 | 86.6 | 0 | 89.24 |
| random_seed_06 | 91.7 | 91.1 | 89.4 | 88.9 | 86.7 | 86.5 | 0 | 89.3 |
| random_seed_07 | 91.3 | 90.6 | 89.7 | 89.0 | 87.2 | 86.8 | 0 | 89.4 |
| random_seed_08 | 91.1 | 90.4 | 89.4 | 88.7 | 86.9 | 86.4 | 0 | 89.13 |
| random_seed_09 | 91.2 | 90.5 | 89.5 | 88.8 | 87.2 | 86.7 | 0 | 89.28 |
| random_seed_10 | 91.5 | 90.9 | 89.6 | 89.1 | 87.2 | 86.9 | 0 | 89.46 |

## VQA per config

VQAv2-val, 5,000 questions, official normalization + leave-one-annotator-out soft accuracy.

| config | VQA | delta vs uniform W4 | within 1.5 pts |
|---|---:|---:|:--|
| BF16 | 80.06 | +2.67 | **NO** |
| all_w4 | 77.39 | +0.00 | — |
| gpr_primary | 77.84 | +0.45 | yes |
| gpr_secondary_b4_25 | 77.84 | +0.45 | yes |
| vqa_driven | 78.28 | +0.89 | yes |
| maba_style_additive | 78.18 | +0.79 | yes |
| additive_gpr | 78.19 | +0.80 | yes |
| historical_coarse | 77.84 | +0.45 | yes |
| random_seed_01 | 78.52 | +1.13 | yes |
| random_seed_02 | 78.27 | +0.88 | yes |
| random_seed_03 | 77.96 | +0.57 | yes |
| random_seed_04 | 78.16 | +0.77 | yes |
| random_seed_05 | 78.13 | +0.74 | yes |
| random_seed_06 | 77.79 | +0.40 | yes |
| random_seed_07 | 78.11 | +0.72 | yes |
| random_seed_08 | 77.82 | +0.43 | yes |
| random_seed_09 | 78.14 | +0.75 | yes |
| random_seed_10 | 78.04 | +0.65 | yes |

