# GPR Selected Layer Allocations

GPR leaves the decoder at W4 except for the projections listed below, which are
restored to W8. The selections were frozen before the held-out RefCOCO
evaluation.

## Qwen3-VL-2B-Instruct

| Decoder layer | Layer class | Modified projection | Precision change | Added memory (MiB) |
|---:|---|---|---:|---:|
| 3 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 5 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 11 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 15 | Attention | Query (`q_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 15 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 16 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 17 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 20 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 21 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 23 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 25 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 26 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 1.0 |
| 26 | Attention | Query (`q_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| **Total** | **Attention** | **13 projections across 10 layers** |  | **15.0** |

Qwen's allocation is entirely attention-based, but it does not restore every
attention projection in a selected layer. For example, layer 15 restores its
query and value projections, while layer 26 restores its query and key
projections.

## LFM2.5-VL-1.6B

| Decoder layer | Layer class | Modified projection | Precision change | Added memory (MiB) |
|---:|---|---|---:|---:|
| 0 | Convolution | Output (`conv.out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 4 | Convolution | Output (`conv.out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 5 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 5 | Attention | Output (`out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 5 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 7 | Convolution | Output (`conv.out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 7 | Feed-forward | Second projection (`w2`) | W4 $\rightarrow$ W8 | 8.0 |
| 8 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 8 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 10 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 10 | Attention | Output (`out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 10 | Feed-forward | Third projection (`w3`) | W4 $\rightarrow$ W8 | 8.0 |
| 12 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 12 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 14 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| **Total** | **Mixed** | **15 projections across 8 layers** |  | **30.0** |

LFM's allocation is distributed across attention, convolution, and
feed-forward components. This shows that GPR does not impose a fixed layer
pattern: it selects the projections that best repair grounding behavior for
each model under that model's memory budget.

## Paper-ready caption

**GPR's frozen W4-to-W8 projection allocations.** Decoder layers not listed
remain at W4. Qwen restores 13 attention projections across 10 layers for an
exact 15 MiB premium, whereas LFM restores 15 attention, convolution, and
feed-forward projections across eight layers for an exact 30 MiB premium.

## Scope of the evidence

This table reports which projections the frozen GPR allocations modify and
their exact memory costs. It should not be described as a held-out per-layer
ablation: the method profiles candidate projections on training-only probes,
then evaluates the complete frozen allocation on held-out data.

## LFM2.5-VL-1.6B — model-normalised 11 MiB budget (the allocation in the paper's Table 1)

Qwen's 15 MiB over 1,409,286,144 eligible decoder weights corresponds to 11.03 MiB
over LFM's 1,035,993,088 eligible decoder weights; the nearest exactly realisable
LFM allocation adds 11,534,336 bytes (11.0 MiB). Frozen plan:
`$GPR_RUNS/lfm1p6_11mib/allocations/gpr_additive_pilot.json`.

| Decoder layer | Layer class | Modified projection | Precision change | Added memory (MiB) |
|---:|---|---|---:|---:|
| 0 | Convolution | Output (`conv.out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 4 | Convolution | Output (`conv.out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 5 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 5 | Attention | Output (`out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 5 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 8 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 10 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 10 | Attention | Output (`out_proj`) | W4 $\rightarrow$ W8 | 2.0 |
| 12 | Attention | Key (`k_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| 12 | Attention | Value (`v_proj`) | W4 $\rightarrow$ W8 | 0.5 |
| **Total** | **Mixed** | **10 projections across 6 layers** |  | **11.0** |

At this budget the LFM allocation contains attention and convolution projections
only; the feed-forward projections (`w2`, `w3`, 8 MiB each) selected at 30 MiB no
longer fit. The 30 MiB table above is the allocation behind the 40.0% / 42.00 REC
result; the 11 MiB table is behind the 30.9% / 41.4 REC result reported in the
paper's Table 1.
