# GPR: Grounding-Preserving Recovery for Quantized Vision-Language Models

Code, frozen data manifests, result tables and paper source for

> **GPR: Grounding Preserving Recovery for Quantized Vision-Language Models in Edge Deployments** (under review, NeurIPS 2026 format).

Quantizing a VLM from BF16 to 4-bit weights barely moves VQAv2 or POPE, but it
costs 10.7 REC@0.5 points on RefCOCO for Qwen3-VL-2B and 5.5–6.0 points for
LFM2.5-VL-1.6B. GPR repairs that loss **after** quantization, without training,
adapters or architecture changes: it restores individual decoder projections from
W4 to W8 one at a time, measures how much closer the model's *coordinate-token*
distribution moves to the BF16 model's, and spends an exact byte budget on the
projections with the largest measured recovery. Controls that spend the identical
bytes guided by VQA answer tokens or by modality-balanced reconstruction recover
less.

<p align="center"><img src="paper/figures/fig_headline.png" width="720" alt="Held-out RefCOCO examples: ground truth (green, dotted), uniform-W4 box (red), GPR box (blue)"></p>

*Held-out RefCOCO examples decoded by the Qwen3-VL-2B arms: ground truth (green, dotted), uniform W4 (red), GPR (blue). Under W4 the box lands on a different object (carrot, ketchup) or drifts across neighbours (middle guy, elephants); GPR restores it at +15 MiB. Boxes are the frozen evaluation decodes (`paper/figures/headline_examples.json`, rendered by `paper/make_headline.py`).*

<p align="center"><img src="paper/figures/fig1_recovery.png" width="420" alt="Grounding recovery at matched memory"></p>

| Model | Allocation | Memory (MiB) | REC@0.5 | GIoU | VQAv2 | POPE |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | BF16 | 2,688 | 89.0 | 0.799 | 80.06 | 89.40 |
|  | Uniform W4 (GPTQ) | 693 | 78.3 | 0.616 | 77.39 | 89.40 |
|  | **GPR (ours)** | **708** | **85.7** | **0.751** | **77.84** | **89.37** |
|  | VQA-guided | 708 | 84.3 | 0.730 | 78.28 | 89.33 |
|  | MABA-style | 708 | 84.6 | 0.735 | 78.18 | 89.30 |
| LFM2.5-VL-1.6B | BF16 | 1,976 | 45.2 | 0.342 | 81.58 | 88.87 |
|  | Uniform W4 (RTN) | 494 | 39.7 | 0.305 | 81.19 | 88.40 |
|  | **GPR (ours)** | **505** | **41.4** | **0.308** | **81.33** | **88.62** |
|  | VQA-guided | 505 | 41.1 | 0.307 | 81.20 | 88.43 |
|  | MABA-style | 505 | 40.1 | 0.309 | 81.22 | 88.30 |

Held-out 1,000-example RefCOCO validation set (132 images, image-disjoint from
every probe), VQAv2 5,000 questions with official scoring, POPE 9,000 questions.
Recovery of the W4 loss: Qwen 69.2% vs 56.1% (VQA-guided) / 58.9% (MABA-style)
at +15 MiB; LFM 30.9% vs 25.5% / 7.3% at +11 MiB, and 40.0% vs 35.0% / 15.0%
at the larger +30 MiB budget (`results/tables.md` has both LFM budgets and says
which one each paper number comes from).

## Method in one screen

* **Deployment point.** `q4` is the uniformly quantized decoder (group-128,
  symmetric; GPTQ for Qwen, RTN for LFM). Vision tower, connector, embeddings and
  `lm_head` are never touched. For a projection `m`, `q4,m↑8` is `q4` with only
  `m` swapped to its W8 tensor built from the same BF16 weight; the cost `c_m` is
  the exact packed byte difference.
* **Coordinate-token probe (Eq. 1–2).** On a training-only probe set, teacher-force
  the ground-truth box and, at the four coordinate positions, take
  `KL(p_BF16 ‖ p_q)`. The score of `m` is `s_m = D(q4) − D(q4,m↑8)`.
* **Exact-budget selection.** Choose `S` with `Σ c_m = B` exactly. LFM: maximise
  `Σ s_m` (exact-cost knapsack). Qwen: shortlist the top-24 by `s_m`, then a
  width-4 beam over decoded mean GIoU on a second, image-disjoint training set.
  Both selections are frozen before the held-out set is looked at.
* **Matched controls.** Same procedure and same `B`, only the signal changes:
  *VQA-guided* uses answer-token KL on a VQAv2-train probe; *MABA-style* uses
  equal-weight image/text-token reconstruction repair of each projection's output.
* **Evaluation.** Free decoding, IoU ≥ 0.5 (REC@0.5) and mean GIoU; native box
  schema plus unambiguous key/type variants accepted, unparsable outputs count as
  wrong. VQAv2 and POPE must stay within 1.5 points of uniform W4.

## Repository layout

```
env.sh                 cluster environment (python, HF cache, $GCQ_DATA, $GCQ_RUNS)
requirements.txt       pinned versions the results were produced with
paper/                 main.tex (matches the submitted PDF), NeurIPS style, make_figure1.py, figures/
qwen/                  Qwen3-VL-2B-Instruct pipeline  (GPTQ W4/W8 bank -> probe -> beam -> controls -> eval)
  PIPELINE.md            step-by-step runbook with every command
  scripts/               SGE drivers for the GPU stages
  diagnostics/           W4-anchor / candidate-bank audits (see bank_audit_findings.md)
  test_*.py              CPU test suite (run from qwen/)
lfm/                   LFM2.5-VL-1.6B pipeline  (RTN W4 -> probe -> exact-cost allocation -> controls -> eval)
  lfm1p6_candidate_inventory.json   frozen 92-projection decoder inventory (input to every LFM run)
  scripts/               drivers for the Blackwell / V100 / L40S runs, in campaign order
data/subsets/          frozen manifests: probe (512 train), held-out eval (1k val), VQAv2 5k, full RefCOCO testA/B
results/               tables.md, allocations.md (paper-facing), qwen/ and lfm/ raw tables, CSV/JSON outputs
docs/                  working documents, method explainer, checklists, proposal history
```

GPR was developed under the working name **GCQ**. Python modules, protocol JSON,
result labels and run directories keep the `gcq_` prefix because the frozen
launch protocol hash-binds those file names and the on-disk run directories under
`$GCQ_RUNS` use them; renaming would invalidate the provenance chain. Read `gcq`
as `gpr` throughout the code.

### Qwen3-VL-2B (`qwen/`)

| stage | files |
|---|---|
| shared | `quant_utils.py`, `gcq_patches.py`, `recovery_utils.py` (model id/revision, IoU thresholds, coordinate-token spans), `gptq_own.py`, `gptq_candidates.py`, `gptq_packing_spec.json` |
| frozen data | `build_subsets.py` (probe/eval/VQA manifests), `extract_gcq_profile_candidates.py` + `build_gcq_profile_data.py` (512 proxy + 512 decode training sets, image-disjoint), `build_gcq_vqa_control_data.py` (+`build_vqa_replay_data.py`) (VQAv2-train control probe), `build_gptq_calibration.py` (128×512 WikiText calibration), `fetch_coco_images.py` |
| candidate bank | `build_gptq_projection_bank.py` — matched W4/W8 GPTQ candidates for all 196 decoder projections from one Hessian each |
| protocol | `gcq_upgrade_protocol.json` (score-blind design), `freeze_gcq_upgrade.py` (hash-binds data, bank and implementation) |
| probe | `profile_gcq_projections.py` (coordinate-token KL per projection), `gcq_profile_metrics.py` (shortlist) |
| selection | `allocate_gcq_beam.py` (resumable width-4 beam), `eval_gcq_plan.py` (decode a plan), `score_gcq_plan.py` |
| controls | `profile_gcq_control_scores.py` (VQA-guided + MABA-style scores), `build_gcq_controls.py`, `build_gcq_comparison_plan.py` |
| evaluation | `materialize_gcq_checkpoint.py`, `eval_rec.py`, `eval_vqa.py` (VQAv2 + POPE), `bootstrap_rec.py` (paired image-clustered CIs), `audit_gcq_memory.py` (exact bytes per arm) |
| rescoring & tables | `boxparse.py` + `reparse_pass.py` (format-tolerant re-score of the frozen decodes → `results/qwen/arms.csv`), `make_tables.py`, `master_table_full.py` |
| drivers | `scripts/batch_gcq_beam_loop.sh`, `batch_gcq_control_scores.sh`, `batch_gcq_comparison.sh`, `batch_gcq_devcheck.sh` (held-out REC per arm), `batch_gcq_vqapope.sh` |

`PIPELINE.md` lists the commands in order. The Qwen numbers in the paper are the
`gcq_primary` (13 attention projections, exactly 15,728,640 added bytes),
`vqa_driven`, `maba_style_additive` and `all_w4` arms of the frozen comparison
plan, scored with the format-tolerant parser (`results/qwen/rescoring_pass.md`
explains why and gives the strict-parser numbers alongside).

### LFM2.5-VL-1.6B (`lfm/`)

| stage | files |
|---|---|
| harness | `lfm_eval.py` (REC / VQAv2 / POPE with in-place RTN and W8 promotion), `lfm_modules.py` (decoder inventory) |
| probe | `lfm_profile_rtn.py` (coordinate-token and VQA answer-token KL for all 92 projections), `summarize_lfm_profiles.py` |
| selection & controls | `build_lfm_allocations.py` (exact-cost GPR, VQA-guided, all-attention, 10 random), `profile_lfm_reconstruction.py` + `build_lfm1p6_reconstruction_controls.py` (MABA-style, weight-reconstruction) |
| decoded rerank (did not beat the additive allocation) | `build_lfm_decoded_probe_plans.py`, `split_lfm_decoded_probe.py`, `build_lfm1p6_decoded_allocation.py`, `build_lfm1p6_decoded_search.py`, `select_lfm1p6_decoded_search.py` |
| tables | `summarize_lfm1p6_results.py`, `summarize_lfm1p6_extended.py` → `results/lfm/lfm1p6_tables.md`; `summarize_lfm1p6_refcoco_full.py`; `summarize_lfm1p6_11mib.py` |
| drivers, in order | `scripts/run_lfm1p6_rtn_blackwell.sh` / `run_lfm1p6_official_rec_blackwell.sh` (BF16/W8/W4/W3 curve) → `run_lfm1p6_profiles_blackwell.sh` → `run_lfm1p6_allocations_blackwell.sh` + `run_lfm1p6_constraints_blackwell.sh` (30 MiB arms) → `finish_lfm1p6_core_blackwell.sh` (decoded probe/search, MABA and reconstruction controls, `run_lfm1p6_remaining_eval_blackwell.sh`) → `run_lfm1p6_refcoco_full_blackwell.sh` (testA/testB transfer) → `run_lfm1p6_11mib_v100.sh`, `run_lfm1p6_11mib_v100_anchors.sh`, `run_lfm1p6_11mib_l40s.sh` (11 MiB arms) → `run_final_bf16_vqa_pope_*.sh` |

## Reproducing

**Environment.** `source env.sh` sets `$PYT` (Python 3.12 with the versions in
`requirements.txt`), `$GCQ_DATA` (images, VQAv2/POPE files, manifests) and
`$GCQ_RUNS` (all outputs). The drivers are SGE job scripts written for the BU SCC
and carry absolute paths (`/usr4/spclpgm/eric1/GCQ`, `/projectnb/rise-tower/eric1/GCQ`);
edit `env.sh` and the `source`/`cd` lines at the top of each script for another
machine.

**Data.** RefCOCO/+/g from the `jxu124/refcoco*` Hugging Face datasets at the
revisions pinned in `qwen/PIPELINE.md`; COCO train2014/val2014 images fetched by
`qwen/fetch_coco_images.py` from the manifests; VQAv2 v2 question/annotation zips
under `$GCQ_DATA/vqa/`; POPE's three official files under `$GCQ_DATA/pope/`;
WikiText-2 (pinned revision) for GPTQ calibration. Models are pinned by revision:
`Qwen/Qwen3-VL-2B-Instruct@89644892…` and `LiquidAI/LFM2.5-VL-1.6B@919fde3d…`.

**Qwen.** Follow `qwen/PIPELINE.md` sections 1–6, or submit the drivers in
`qwen/scripts/` in the order listed above. **LFM.** Run the `lfm/scripts/`
drivers in the order listed above; each is resume-safe and asserts its expected
GPUs. **Tables and figure.**

```bash
source env.sh
(cd qwen && $PYT reparse_pass.py && $PYT make_tables.py && $PYT master_table_full.py)   # results/qwen/
(cd lfm  && $PYT summarize_lfm1p6_extended.py && $PYT summarize_lfm1p6_11mib.py)         # results/lfm/
(cd paper && $PYT make_figure1.py && pdflatex main.tex && pdflatex main.tex)             # figures/, main.pdf
```

Fonts are set via `paper/figstyle.py`: the recovery chart in Arial and the headline figure in Calibri; on machines without those fonts it uses the metric-compatible open clones vendored in `paper/fonts/` (Liberation Sans, Carlito; OFL). `paper/figures/headline_panels/` holds each headline example as a standalone image with its boxes and the exact prompt (`prompts.md`).

**Tests** (CPU only, ~1.5 min): `cd qwen && $PYT -m pytest -q`.

## Notes on the numbers

* Two LFM budgets were run. The paper's Table 1 uses the model-normalised 11 MiB
  budget (same +2.2% relative premium as Qwen); the abstract, Section 4 and
  Figure 1 of the submitted PDF quote the 30 MiB run (40.0% recovery). Both are
  documented in `results/tables.md`, and `paper/main.tex` marks every affected line
  with `% CHECK:`. `paper/make_figure1.py --lfm-budget 11` renders the figure that
  matches Table 1.
* For the 11 MiB LFM result, promoted arms and the W4 anchor were evaluated on
  V100s while the BF16 ceiling comes from an L40S run; raw gains over W4 are
  same-hardware.
* The Qwen W4 anchor is the candidate bank's own uniform-W4 composition (78.3 REC
  format-tolerant, 70.9 strict). `qwen/diagnostics/bank_audit_findings.md` documents
  the audit of that anchor.

## History

Removed from the tree during the reorganisation (all recoverable at commit
`8c227b7`): the LoRA recovery-training pipeline, ODinW evaluation, W3-frontier and
small-object diagnostics, the v1 RTN sensitivity allocator, and the LFM2.5-VL-450M
pilot. `docs/` keeps the checklists, proposal drafts and the long-form method
explainer.
