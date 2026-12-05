# Tensor-level audit of the GPTQ candidate bank

CPU only. No inference, no scoring. Scripts: `experiments/diagnostics/audit_bank_tensors.py`
(full 196-projection sweep) and `experiments/diagnostics/diff_gptq_impls.py` (differential test
against the v1 implementation). Raw output in `results/qwen/bank_tensor_audit.json` and
`results/qwen/gptq_impl_diff.json`.

All hashes and the dequantization formula are imported from the builder's own
module (`experiments/qwen/gptq_candidates.py`), so the audit cannot drift from the thing it
is auditing.

## 1. The stored tensors are exactly what the manifest says they are

All 196 projections, both arms:

| check | result |
|---|---|
| source BF16 weight hashes to `source_weight_sha256` | **196 / 196 pass** |
| `dequantize(codes, scales)` hashes to `w4_sha256` / `w8_sha256` | **196 / 196 pass** |
| codes inside the declared range (W4 [-7,7], W8 [-127,127]) | **196 / 196 pass** |
| scales finite, no zero scales | **196 / 196 pass** |

File-level `codes_sha256` and `scales_sha256` also match on disk. Nothing in the
bank's serialized state is corrupt, truncated, mislabelled, or built from the
wrong source weights.

## 2. The error premium is GPTQ working as designed, not a defect

The bank's W4 tensors carry a weight-reconstruction error **26.6 % above plain
symmetric-absmax RTN at the median** (range +13.3 % to +48.9 %; 99.5 % of
projections above +15 %), reproducing the 15-40 % premium seen earlier. It is
uniform rather than concentrated:

| kind | n | median W4 premium | range |
|---|---:|---:|---|
| down_proj | 28 | 30.6 % | 13.3 - 46.2 % |
| k_proj | 28 | 30.3 % | 19.0 - 41.7 % |
| q_proj | 28 | 30.3 % | 19.1 - 41.7 % |
| v_proj | 28 | 29.5 % | 18.9 - 38.7 % |
| o_proj | 28 | 29.3 % | 19.6 - 38.0 % |
| up_proj | 28 | 20.1 % | 16.9 - 48.9 % |
| gate_proj | 28 | 20.0 % | 17.0 - 48.7 % |

By layer the median runs 19 % (L27) to 38 % (L20) with no structure that tracks
the beam's selection (selected modules 31.4 % vs 25.8 % for the rest).

**This premium is correct behaviour.** GPTQ minimizes Hessian-weighted *output*
error, not weight error, so it deliberately accepts larger weight error where the
Hessian is small. The differential test proves the point directly - both
implementations, same weights, same synthetic Hessians:

| Hessian | bits | RTN | v1 GPTQ | bank GPTQ | v1 premium | bank premium |
|---|---:|---:|---:|---:|---:|---:|
| identity | 4 | 0.12317 | 0.12317 | 0.12316 | 0.0 % | -0.0 % |
| diagonal | 4 | 0.12317 | 0.12317 | 0.12316 | 0.0 % | -0.0 % |
| correlated | 4 | 0.12317 | 0.20773 | 0.20774 | **+68.7 %** | **+68.7 %** |
| correlated | 8 | 0.00700 | 0.01135 | 0.01147 | +62.1 % | +63.9 % |

With an uncorrelated Hessian both implementations degenerate to RTN and the
premium vanishes, exactly as theory requires. With a correlated Hessian both
produce the same premium to within 0.1 percentage points. The v1 implementation
is the one that produced the 85.4 REC result, so a premium of this kind cannot be
what damages the bank's model.

Quality ratio bank / v1 at W4: **0.99996 - 1.00052** across every module and
Hessian tested. At W8 the bank is 1-3 % worse in relative terms, negligible in
absolute terms (0.00700 vs 0.00679). The two implementations pick different
error redistributions but are equivalent in quality.

One genuine outlier: `layers.2.mlp.down_proj` has a W8 premium of 341 % (bank
3.17e-2 vs RTN 7.18e-3) and a W4 scale disagreement of 21 % against plain absmax,
against medians of 25.5 % and 2.7 %. Consistent with an ill-conditioned Hessian
on MLP intermediate activations; worth a look, not load-bearing.

## 3. Materialization verifies itself

`materialize_gcq_checkpoint.py` loads the base model at the pinned revision in
bfloat16, calls `cache.compose(..., verify_installs=True)`, and
`_install_module` (`gptq_candidates.py:757`) re-hashes every installed weight
against the manifest's `qdq_sha256`, raising on mismatch. Non-decoder weights,
processor and config come straight from `save_pretrained` on the pinned base.
There is no unverified step between the audited tensors and the evaluated
checkpoint.

## 4. What the audit did find: the calibration distribution changed

The one substantive difference between the bank and the v1 implementation is
what the Hessians were captured on.

**v1 (`gptq_own.py:81-96`)** - the run that produced 84.5 / 85.4 REC at 0-0.2 %
parse failure - wraps each wikitext chunk in a chat message and calls
`processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
padding=True)`. The calibration sequences therefore carry the instruct format's
special tokens and a real attention mask.

**The bank** (`manifest.json` -> `provenance.calibration`) uses the same wikitext
corpus but:

```
add_special_tokens : false
padding            : false
attention_mask     : "all ones"
sequence_length    : 512
samples            : 128
```

No chat template, no special tokens - raw continuation text.

The Hessians therefore describe the activation statistics of plain text
continuation, and GPTQ spends its error budget preserving that. Directions that
matter only for chat-formatted, schema-constrained generation are not represented
in the objective and are free to be damaged. That matches every symptom:

- the bank's W4 **localizes better** than the v1-style W4 conditional on parsing
  (86.5 vs 81.0 on the 311-example common subset) - general representation is intact;
- it **loses output-format compliance** - 18.5 % strict parse failure on REC and
  42.6 % EOS-emission failure on the probe, against 0.2 % and 12.3 %;
- promoting a handful of modules to W8 restores format compliance, which is why
  57-69 % of the beam's objective gain was recovered parse failures;
- no v1 arm ever showed this, because no v1 arm was calibrated this way.

Raw-text calibration is ordinary PTQ practice and is not a coding error. It is a
mis-specification for *this* model and *this* evaluation: the deployment
distribution is chat-formatted structured output, and that is what the frozen
metric measures.

**Status: leading hypothesis, not confirmed.** The Hessians are not serialized
(only `hessian_sha256` per row), so they cannot be inspected directly. The
confirming experiment is to rebuild the bank's Hessians with chat-templated
calibration matching `gptq_own.py`, requantize, and re-measure `all_w4` parse
failure on `rec_eval_refcoco_val_1k`. If parse failure drops toward 0.2 %, this
is the cause and every bank-derived number needs recomputing against the rebuilt
anchor.

## 5. Verdict against the pre-declared branch

Neither branch fires cleanly.

- The bank's **tensors** match an independent quantization in quality, and the
  **algorithm** is verified equivalent to v1. So the defect is not corrupt
  tensors, and it is not materialization or scoring either - both are
  hash-verified end to end.
- But it is still **inside bank construction**: in the calibration input to the
  Hessians rather than in the code that consumes them.

So the operative consequence is the second branch, not the first: numbers derived
from this bank rest on an anchor quantized against the wrong distribution, and
should not be reported as final until the bank is rebuilt with matched
calibration.

## Logged, not blocking

- `gptq_own.py` gives 82.0 REC now (L40S, job 7227180) against 85.4 in v1
  (A6000, `gptqW4_rec1k_full`, n=1000) from identical code, identical
  `--nsamples 128`, identical deterministic wikitext chunking and the same base
  revision. Unexplained; needs a same-hardware A/B before either number is used
  as a reference point.
- v1 and the upgrade run score VQA with different evaluators on the identical 5k
  subset - BF16 81.14 (v1 approximate) vs 80.06 (official normalization with
  leave-one-annotator-out). VQA is not comparable across the two result sets and
  must not be placed in one table without a marker.
