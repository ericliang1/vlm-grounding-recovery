# LFM2.5-VL-450M port: load, architecture, harness, BF16 baseline

No quantization, calibration or bank work — that stays gated on the Qwen
calibration question (job 7255562).

## 1. Loading

Loads cleanly and natively. Nothing nonstandard:

```python
AutoModelForImageTextToText.from_pretrained(
    "LiquidAI/LFM2.5-VL-450M",
    revision="fc6221ca597f3315e4f82fc2df606783267b34ba",
    dtype=torch.bfloat16, device_map="cuda:0")
```

- `model_type: lfm2_vl`, class `Lfm2VlForConditionalGeneration`
- **No `auto_map` in config.json → no `trust_remote_code`**, no custom modelling file
- transformers 5.15.0 / torch 2.9.1+cu128 (the cluster env) support it as-is
- 448,718,848 parameters; ~2.4 s to load; ~46 REC examples/s at batch 16 on one L40S

**Operational snag, unrelated to the model (RESOLVED 2026-08-21):** `HF_HOME`
must be exported before loading. Without it the hub falls back to
`~/.cache/huggingface`, and home was **over quota — 10.51 GB against a 10.0 GB
limit with the 7-day grace clock running** — so the load died with
`OSError: [Errno 122] Disk quota exceeded`. Cleared 5.55 GB of rebuildable
package caches (`~/.cache/{vllm,puccinialin,uv,pip}`); `~/.cache` went 5.6 GB →
48 MB and a 10 MB write test now succeeds. `~/.cache/huggingface` was left alone
because it holds the stored auth token. `code/env.sh` sets `HF_HOME`; any shell
that skips it still risks refilling home, so export it explicitly.

## 2. Architecture — what the promotion scheme must account for

This is **not** a standard transformer and the projections cannot be enumerated
the way Qwen's were.

### 2.1 Only 6 of 16 text layers carry attention

`text_config.layer_types` is a hybrid stack:

```
L0 conv   L1 conv   L2 ATTN   L3 conv   L4 conv   L5 ATTN   L6 conv   L7 conv
L8 ATTN   L9 conv   L10 ATTN  L11 conv  L12 ATTN  L13 conv  L14 ATTN  L15 conv
```

Attention at layers **2, 5, 8, 10, 12, 14**. The other ten are short-convolution
blocks (`conv_L_cache: 3`, `conv_dim: 1024`) exposing `conv.in_proj` /
`conv.out_proj` instead of q/k/v/o.

### 2.2 Module names differ on every count

| Qwen3-VL-2B | LFM2.5-VL-450M |
|---|---|
| `mlp.gate_proj` / `up_proj` / `down_proj` | `feed_forward.w1` / `w3` / `w2` |
| `self_attn.o_proj` | `self_attn.out_proj` |
| — | `conv.in_proj` / `conv.out_proj` (10 layers) |
| `model.language_model.layers.N.…` | same prefix |

Any name-matching in the GCQ path needs a model-specific map. A regex written
for `q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj` matches **68 of
92** LFM decoder linears and silently misses every conv block.

### 2.3 The candidate inventory: 92 decoder linears, 287,309,824 params

| group | n | shape | params | share |
|---|---:|---|---:|---:|
| `feed_forward.w1` | 16 | (4608, 1024) | 75,497,472 | 26.3 % |
| `feed_forward.w2` | 16 | (1024, 4608) | 75,497,472 | 26.3 % |
| `feed_forward.w3` | 16 | (4608, 1024) | 75,497,472 | 26.3 % |
| `conv.in_proj` | 10 | (3072, 1024) | 31,457,280 | 10.9 % |
| `conv.out_proj` | 10 | (1024, 1024) | 10,485,760 | 3.6 % |
| `self_attn.q_proj` | 6 | (1024, 1024) | 6,291,456 | 2.2 % |
| `self_attn.out_proj` | 6 | (1024, 1024) | 6,291,456 | 2.2 % |
| `self_attn.k_proj` | 6 | (512, 1024) | 3,145,728 | 1.1 % |
| `self_attn.v_proj` | 6 | (512, 1024) | 3,145,728 | 1.1 % |
| **total** | **92** | | **287,309,824** | |

Outside the decoder and excluded on the Qwen convention: vision tower 85,843,200
(SigLIP2, 12 layers), multimodal projector 8,391,680, `lm_head` 67,108,864.

**The consequence that matters.** Qwen's GCQ selection was 13 attention k/v
projections costing 15.0 MiB. On LFM, *all attention everywhere* — every q, k, v
and out_proj in the model — is 18,874,368 params, and promoting the lot from W4
to W8 costs **9.0 MiB, or +6.6 % of the 137.0 MiB W4 decoder**. If the Qwen
finding replicates, the intervention is close to free and the interesting
question becomes how few modules suffice. If grounding instead lives in the conv
blocks (14.6 %) or the MLP (78.8 %), that is a real and reportable qualification
of "grounding concentrates in attention". **Pre-register the prediction before
profiling.**

GQA also makes k/v half the size of q (8 KV heads vs 16 heads), so the k/v
projections the Qwen result singled out are the two *cheapest* module types here.

### 2.4 Image path differs structurally

LFM tiles: `tile_size 512`, `min_tiles 2`, `max_tiles 10`, `use_thumbnail true`,
`do_image_splitting true`, `downsample_factor 2`, `encoder_patch_size 16`,
`min/max_image_tokens 64/256`, SigLIP normalization (mean = std = 0.5). Qwen3-VL
uses dynamic-resolution patching under a `max_pixels` budget. Token counts per
image are therefore not comparable between the two models, which matters for any
latency or throughput claim in E6.

## 3. Harness (`analysis/lfm_eval.py`)

LFM needs its own harness, not a flag on `code/eval_rec.py`.

- **Box format.** LFM emits a bare JSON array of four floats normalized to
  `[0,1]` — `[0.0, 0.13, 0.58, 0.86]` — with no key and no code fence. It is
  *not* the `{"label":…, "bbox":[…]}` dict recorded in CHECKLIST.md, and it is
  not Qwen's `"bbox_2d": [ints 0..1000]`. The frozen `BOX_RE` scores **0 %**
  parse rate on this model. The new parser accepts the bare array, keyed
  variants, and per-mille integers, and records which form was seen.
- **Left padding is mandatory.** `processor.tokenizer.padding_side = "left"`,
  asserted at startup. With the default right padding the model returns
  truncated fragments (`"How many ties is the man wearing?" → ", and a hat."`)
  that look exactly like model failure and are not. This is the LFM instance of
  the bug that cost us the Qwen anchor investigation; it is now an assert.
- **Prompts.** REC `Detect {expr}. Return the bounding box in JSON.`;
  VQA `{q}\nAnswer the question using a single word or phrase.`;
  POPE `{q}\nAnswer yes or no.` Three REC prompt phrasings were compared and
  agreed to within a couple of hundredths, so the result is not prompt-fragile.
- **Scoring is imported from the Qwen harness** — `vqa_normalize`,
  `vqa_soft_score`, `parse_yes_no`, `precise_iou_score` — so the numbers land on
  exactly the same scale.
- Parse failure is a first-class reported column with a per-form breakdown, and
  every generation is logged raw.

## 4. BF16 baseline (untouched checkpoint)

| metric | LFM2.5-VL-450M | Qwen3-VL-2B | delta |
|---|---:|---:|---:|
| REC@0.5 (`rec_eval_refcoco_val_1k`, n=1000) | **62.90** | 88.90 | **−26.00** |
| mean GIoU | **0.4671** | 0.7988 | −0.3317 |
| precise-IoU AUC (0.50:0.05:0.95) | **0.2365** | 0.7401 | −0.5036 |
| REC parse failure | **0.00 %** | 0.00 % | — |
| VQAv2 (n=5000, official scoring) | **76.70** | 80.06 | −3.36 |
| POPE (n=9000) | **87.99** | 89.40 | −1.41 |
| POPE random / popular / adversarial | 90.43 / 87.93 / 85.60 | 91.5 / 89.2 / 87.5 | |
| POPE malformed | **0** | 0 | — |

All 1,000 REC generations parsed, every one as `bare_array`. Harness validated
end to end with no quantization involved.

**The headline asymmetry.** At 4.5× fewer parameters LFM gives up only 3.4 VQA
points and 1.4 POPE points, but **26 REC points and 0.50 of precise-IoU AUC**.
General multimodal understanding degrades gently with scale; language-conditioned
localization falls off a cliff. That is the paper's thesis appearing across model
scale rather than across bit-width, and it is a genuinely new datapoint.

**Correction to CHECKLIST.md.** The recorded grounding gate — "8/8 parsed and 8/8
correct at IoU≥0.5, mean IoU ~0.76" — does not survive at n=1000. The real
figures are 62.90 % at IoU≥0.5 and mean IoU well below that; the n=8 gate was a
lucky sample. LFM is a substantially weaker grounder than the checklist implies.

**Consequence for the planned experiment.** With BF16 at 62.90 and precise-IoU at
0.2365, there is much less headroom above the noise floor than Qwen offered, and
recovery percentages computed against a W4 drop from 62.90 will be noisier than
Qwen's. Worth deciding, before profiling, whether REC@0.5 or mean GIoU is the
primary metric for this model — precise-IoU AUC at 0.2365 is close to unusable
as a recovery denominator.

---

# Decisions and pre-registration (recorded 2026-08-21, before any LFM profiling)

## 5. Primary grounding metric for LFM — DECIDED

| role | metric | rationale |
|---|---|---|
| **primary** | **REC@0.5** | Directly comparable to the Qwen table, and BF16 sits at 62.90 — real headroom above the parse/chance floor for a W4 drop to move within. |
| **secondary / confirmatory** | **mean GIoU** | BF16 0.4671. Continuous, so it resolves changes REC@0.5's single threshold cannot. Used to confirm the direction of any REC@0.5 effect, not to establish one on its own. |
| **descriptive only** | precise-IoU AUC | **Dropped as a recovery denominator.** BF16 is only 0.2365, so `(cand − W4)/(BF16 − W4)` divides by a very small number and any recovery percentage built on it is dominated by noise. Reported as a statistic to characterise box tightness; never a denominator, never a gate. |

Recovery on LFM is therefore defined once, as
`(candidate − uniform_W4) / (BF16 − uniform_W4)` **on REC@0.5**, with mean GIoU
reported beside it. Parse failure is reported as its own column in every table
and is never folded into the accuracy number.

## 6. E2 capability-sensitivity map — falsifiable prediction, stated in advance

**Prediction: grounding-critical modules concentrate in the 6 attention layers,
replicating Qwen — driven by k_proj and v_proj.** Confidence ~60 %.

*Mechanism this rests on.* Binding a referring expression to an image region is
content-based retrieval over distant image tokens. LFM's conv blocks are short
causal convolutions with `conv_L_cache: 3`; a length-3 kernel cannot retrieve a
region hundreds of tokens away, and an image contributes up to 256 tokens per
tile across up to 11 tiles. If grounding is retrieval, only the 6 attention
layers can do it, and they must carry the whole burden with 6.6 % of the decoder
parameters.

### Quantitative form (so it can actually fail)

Ranking all 92 modules by **raw marginal grounding gain** from promoting one
module W4→W8 (raw, not per byte — per-byte ranking mechanically favours the
smallest modules, and attention k/v are the two smallest groups, so a per-byte
top-10 would confirm the prediction for the wrong reason):

| claim | prediction | chance baseline |
|---|---|---|
| attention share of top-10 | **≥ 6 of 10** | 2.6 (24/92) |
| k_proj + v_proj share of top-10 | **≥ 4 of 10** | 1.3 (12/92) |
| conv share of top-10 | **≤ 3 of 10** | 2.2 (20/92) |
| MLP share of top-10 | **≤ 3 of 10** | 5.2 (48/92) |

**Depth sub-prediction.** Qwen's band was mid-network (layers 10–17 of 28, 36–61 %
depth). LFM's attention sits at layers 2, 5, 8, 10, 12, 14 of 16. Predict the
strongest are **layers 8, 10 and 12** (50–75 % depth), and that **layer 2 is not
in the top 3** attention layers.

### Falsification conditions, agreed now

- **< 4 of top-10 are attention** → the prediction fails. "Grounding concentrates
  in attention" does not generalise across architecture, and the paper's
  mechanistic claim must be narrowed to Qwen's stack.
- **≥ 5 of top-10 are conv** → the finding is about *token mixing* generally, not
  attention specifically (conv blocks mix tokens too, just locally). A genuinely
  interesting intermediate result that reframes rather than refutes.
- **≥ 6 of top-10 are MLP** → the Qwen result was stack-specific; withdraw the
  mechanistic claim and report the qualification.
- **Map is flat — no group deviates from its chance baseline by more than ~1
  module, or the decoded per-module effects sit inside noise** → LFM is too weak
  a grounder (BF16 62.90, mean GIoU 0.4671) to resolve the structure. That is a
  statement about the *vehicle*, not about the hypothesis, and it should be
  reported as an inconclusive replication rather than a negative one. Decide the
  noise floor from the probe before looking at the ranking.

### Why this is worth running either way

Every outcome is publishable, which was the checklist's original argument for the
second model. Confirmation makes "grounding lives in attention" architectural
rather than Qwen-specific. Refutation is a real qualification of the paper's
central mechanism. And the cost asymmetry is stark: **all 24 attention
projections promote for 9.0 MiB (+6.6 % of the 137.0 MiB W4 decoder), and k+v
alone for 3.0 MiB (+2.2 %)** — so if the prediction holds, the intervention on
LFM is close to free and the interesting question becomes how few modules suffice.

## 7. Projection enumeration — wired and ready, nothing built

`analysis/lfm_modules.py` freezes the candidate inventory to
`out/lfm_candidate_inventory.json`. It asserts 92 decoder projections, attention
exactly at layers 2/5/8/10/12/14, and that every module's group agrees with the
config's `layer_types`. It raises on any unmapped decoder linear, so a future
transformers version that renames something fails loudly instead of silently
dropping modules.

| group | n | shape | params | promote MiB | % decoder |
|---|---:|---|---:|---:|---:|
| `feed_forward.w1` | 16 | (4608, 1024) | 75,497,472 | 36.0 | 26.3 % |
| `feed_forward.w2` | 16 | (1024, 4608) | 75,497,472 | 36.0 | 26.3 % |
| `feed_forward.w3` | 16 | (4608, 1024) | 75,497,472 | 36.0 | 26.3 % |
| `conv.in_proj` | 10 | (3072, 1024) | 31,457,280 | 15.0 | 10.9 % |
| `conv.out_proj` | 10 | (1024, 1024) | 10,485,760 | 5.0 | 3.6 % |
| `self_attn.out_proj` | 6 | (1024, 1024) | 6,291,456 | 3.0 | 2.2 % |
| `self_attn.q_proj` | 6 | (1024, 1024) | 6,291,456 | 3.0 | 2.2 % |
| `self_attn.k_proj` | 6 | (512, 1024) | 3,145,728 | 1.5 | 1.1 % |
| `self_attn.v_proj` | 6 | (512, 1024) | 3,145,728 | 1.5 | 1.1 % |

Decoder total 287,309,824 params = 137.0 MiB at W4. Excluded on the Qwen
convention: vision tower, multimodal projector, `lm_head`.

**Open decision, deliberately not made here:** whether conv blocks are
promotion-eligible at all. They are 10 of 16 layers and 14.6 % of decoder
parameters, so including them materially changes the candidate space and the
allocator's search. Pre-register that choice before profiling, not after.

**Not built:** no Hessians, no calibration, no candidate bank, no quantization
for LFM. All gated on the Qwen calibration question (job 7255562).
