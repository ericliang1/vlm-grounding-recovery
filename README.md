# GPR: Grounding-Preserving Recovery

Code, frozen manifests and result tables for **GPR: Grounding Preserving Recovery for Quantized Vision-Language Models in Edge Deployments** (under review, NeurIPS 2026 format).

Quantizing a VLM from BF16 to 4-bit weights barely moves VQAv2 or POPE, but it costs 10.7 REC@0.5 points on RefCOCO for Qwen3-VL-2B and 5.5–6.0 points for LFM2.5-VL-1.6B. GPR repairs that loss after quantization, without training: it restores individual decoder projections from W4 to W8 one at a time, measures how much closer the model's coordinate-token distribution moves to the BF16 model's, and spends an exact byte budget on the projections with the largest measured recovery. Matched-memory controls guided by VQA answer tokens or by modality-balanced reconstruction recover less.

## Environment

* **Python** → `3.12.11`
* **PyTorch** → `2.9.1+cu128`
* **Transformers** → `5.15.0`

Exact versions are pinned in [`requirements.txt`](requirements.txt). The results were produced on the BU SCC; `source env.sh` selects that Python (`$PYT`), sets `$GCQ_DATA` (images, VQAv2/POPE files) and `$GCQ_RUNS` (all outputs), and puts the repository root and `experiments/qwen/` on `PYTHONPATH`. The [`Dockerfile`](Dockerfile) builds an image with the same library versions.

## How to run

1.  **Set up the environment**
    ```bash
    source env.sh              # BU SCC
    make build && make run STORE=/path/to/store   # or Docker: tree at /app, data/run store at /store
    ```
2.  **Run the CPU test suite** (~1 min, no data needed)
    ```bash
    make test
    ```
3.  **Reproduce a pipeline.** Follow [`docs/qwen_pipeline.md`](docs/qwen_pipeline.md) (every Qwen command, in order) or submit the SGE drivers in the order given there and in [`docs/lfm_pipeline.md`](docs/lfm_pipeline.md); each driver is resume-safe and asserts its expected GPUs.
    ```bash
    make submit job=qwen/run_gcq_beam_loop
    make submit job=lfm/run_lfm1p6_allocations_blackwell
    ```
4.  **Rebuild the result tables from the run store**
    ```bash
    make tables                # results/qwen/, results/lfm/   (needs $GCQ_RUNS)
    ```

## Repo structure

Every tree is split the same way: `qwen/` for Qwen3-VL-2B, `lfm/` for LFM2.5-VL-1.6B.

* `/configs` → frozen experiment contracts: `qwen/` (score-blind protocol, GPTQ packing spec), `lfm/` (92-projection decoder inventory)
* `/data` → frozen manifests in `subsets/` (probe 512, held-out eval 1k, VQAv2 5k, RefCOCO testA/testB) and the COCO image fetcher
* `/experiments` → `qwen/` pipeline (GPTQ bank → coordinate-token probe → beam → matched controls → eval); `lfm/` pipeline (RTN → probe → exact-cost allocation → controls → eval); `diagnostics/` candidate-bank and W4-anchor audits; `tests/` CPU test suite
* `/scripts` → SGE drivers for the GPU stages (`qwen/`, `lfm/`, `diagnostics/`), all named `run_*.sh`
* `/tools` → post-processing: `qwen/` (format-tolerant re-scoring, tables, exact-byte memory audit), `lfm/` (profile and result summaries)
* `/results` → paper-facing `tables.md` and `allocations.md`; raw per-arm CSV/JSON and audit notes under `qwen/` and `lfm/`
* `/docs` → runbooks: `qwen_pipeline.md`, `lfm_pipeline.md`

**Frozen implementation.** GPR was developed under the working name **GCQ**; code, protocol files, result labels and run directories keep the `gcq_` prefix. The Qwen campaign's launch protocol (`$GCQ_RUNS/gcq_upgrade/gcq_upgrade.launch_frozen.json`) hash-binds the files in `experiments/qwen/` by name and content, and the GPU workers refuse to run if a bound file changed. Those files are byte-identical to the ones that produced the paper's numbers and must not be edited or renamed. They import each other by bare module name, which is why `env.sh`, the `Makefile` and `experiments/tests/conftest.py` put `experiments/qwen/` on `PYTHONPATH` next to the repository root. The protocol JSON lives in `configs/qwen/`, so pass `--protocol` / `--design` explicitly (the runbook does). Everything outside that directory is ordinary code.

<details>
<summary>Qwen3-VL-2B files by stage</summary>

| stage | files |
|---|---|
| shared | `experiments/qwen/quant_utils.py`, `gcq_patches.py`, `recovery_utils.py` (model id/revision, IoU thresholds, coordinate-token spans), `gptq_own.py`, `gptq_candidates.py`; `configs/qwen/gptq_packing_spec.json` |
| frozen data | `build_subsets.py` (probe/eval/VQA manifests), `extract_gcq_profile_candidates.py` + `build_gcq_profile_data.py` (512 proxy + 512 decode training sets, image-disjoint), `build_gcq_vqa_control_data.py` (+ `build_vqa_replay_data.py`) (VQAv2-train control probe), `build_gptq_calibration.py` (128×512 WikiText calibration); `data/fetch_coco_images.py` |
| candidate bank | `build_gptq_projection_bank.py` — matched W4/W8 GPTQ candidates for all 196 decoder projections from one Hessian each |
| protocol | `configs/qwen/gcq_upgrade_protocol.json` (score-blind design), `freeze_gcq_upgrade.py` (hash-binds data, bank and implementation) |
| probe | `profile_gcq_projections.py` (coordinate-token KL per projection), `gcq_profile_metrics.py` (shortlist) |
| selection | `allocate_gcq_beam.py` (resumable width-4 beam), `eval_gcq_plan.py` (decode a plan), `score_gcq_plan.py` |
| controls | `profile_gcq_control_scores.py` (VQA-guided + MABA-style scores), `build_gcq_controls.py`, `build_gcq_comparison_plan.py` |
| evaluation | `materialize_gcq_checkpoint.py`, `eval_rec.py`, `eval_vqa.py` (VQAv2 + POPE), `bootstrap_rec.py` (paired image-clustered CIs) |
| re-scoring & tables | `tools/qwen/boxparse.py` + `reparse_pass.py` (format-tolerant re-score of the frozen decodes → `results/qwen/arms.csv`), `make_tables.py`, `master_table_full.py`, `audit_gcq_memory.py` (exact bytes per arm) |
| drivers | `scripts/qwen/run_gcq_beam_loop.sh`, `run_gcq_control_scores.sh`, `run_gcq_comparison.sh`, `run_gcq_devcheck.sh` (held-out REC per arm), `run_gcq_vqapope.sh`; audits in `scripts/diagnostics/` |

The Qwen numbers in the paper are the `gcq_primary` (13 attention projections, exactly 15,728,640 added bytes), `vqa_driven`, `maba_style_additive` and `all_w4` arms of the frozen comparison plan, scored with the format-tolerant parser (`results/qwen/rescoring_pass.md` explains why and gives the strict-parser numbers alongside).

</details>

<details>
<summary>LFM2.5-VL-1.6B files by stage</summary>

| stage | files |
|---|---|
| harness | `experiments/lfm/lfm_eval.py` (REC / VQAv2 / POPE with in-place RTN and W8 promotion), `lfm_modules.py` (decoder inventory → `configs/lfm/lfm1p6_candidate_inventory.json`) |
| probe | `lfm_profile_rtn.py` (coordinate-token and VQA answer-token KL for all 92 projections), `tools/lfm/summarize_lfm_profiles.py` |
| selection & controls | `build_lfm_allocations.py` (exact-cost GPR, VQA-guided, all-attention, 10 random), `profile_lfm_reconstruction.py` + `build_lfm1p6_reconstruction_controls.py` (MABA-style, weight-reconstruction) |
| decoded rerank (did not beat the additive allocation) | `build_lfm_decoded_probe_plans.py`, `split_lfm_decoded_probe.py`, `build_lfm1p6_decoded_allocation.py`, `build_lfm1p6_decoded_search.py`, `select_lfm1p6_decoded_search.py` |
| tables | `tools/lfm/summarize_lfm1p6_results.py`, `summarize_lfm1p6_extended.py` → `results/lfm/lfm1p6_tables.md`; `summarize_lfm1p6_refcoco_full.py`; `summarize_lfm1p6_11mib.py` |
| drivers, in order (`scripts/lfm/`) | `run_lfm1p6_rtn_blackwell.sh` / `run_lfm1p6_official_rec_blackwell.sh` (BF16/W8/W4/W3 curve) → `run_lfm1p6_profiles_blackwell.sh` → `run_lfm1p6_allocations_blackwell.sh` + `run_lfm1p6_constraints_blackwell.sh` (30 MiB arms) → `run_lfm1p6_finish_core_blackwell.sh` (decoded probe/search, MABA and reconstruction controls, `run_lfm1p6_remaining_eval_blackwell.sh`) → `run_lfm1p6_refcoco_full_blackwell.sh` (testA/testB transfer) → `run_lfm1p6_11mib_v100.sh`, `run_lfm1p6_11mib_v100_anchors.sh`, `run_lfm1p6_11mib_l40s.sh` (11 MiB arms) → `run_final_bf16_vqa_pope_*.sh` |

</details>

## Results

Held-out 1,000-example RefCOCO validation set (132 images, image-disjoint from every probe), VQAv2 5,000 questions with official scoring, POPE 9,000 questions.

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

Recovery of the W4 loss: Qwen 69.2% vs 56.1% (VQA-guided) / 58.9% (MABA-style) at +15 MiB; LFM 30.9% vs 25.5% / 7.3% at +11 MiB, and 40.0% vs 35.0% / 15.0% at the larger +30 MiB budget. [`results/tables.md`](results/tables.md) has both LFM budgets and says which one each paper number comes from; [`results/allocations.md`](results/allocations.md) lists the restored projections.

**Notes.** The paper's Table 1 uses the model-normalised 11 MiB LFM budget (same +2.2% relative premium as Qwen) while its abstract and Section 4 quote the 30 MiB run; both are in `results/tables.md`. For the 11 MiB result the promoted arms and the W4 anchor were evaluated on V100s and the BF16 ceiling on an L40S, so raw gains over W4 are the same-hardware comparison. The Qwen W4 anchor is the candidate bank's own uniform-W4 composition (78.3 REC format-tolerant, 70.9 strict); `results/qwen/bank_audit_findings.md` documents its audit.

## Reproducing

**Data.** RefCOCO/+/g from the `jxu124/refcoco*` Hugging Face datasets at the revisions pinned in `docs/qwen_pipeline.md`; COCO train2014/val2014 images fetched by `data/fetch_coco_images.py` from the manifests; VQAv2 v2 question/annotation zips under `$GCQ_DATA/vqa/`; POPE's three official files under `$GCQ_DATA/pope/`; WikiText-2 (pinned revision) for GPTQ calibration. Models are pinned by revision: `Qwen/Qwen3-VL-2B-Instruct@89644892…` and `LiquidAI/LFM2.5-VL-1.6B@919fde3d…`.

**Drivers.** The scripts in `scripts/` are SGE job scripts written for the BU SCC. Each one `source`s `env.sh` by absolute path and takes every other location from `$GPR_ROOT`, `$GCQ_DATA` and `$GCQ_RUNS`, so for another machine edit `env.sh` and that one `source` line.

## Citation

```
@article{gpr2026,
  title  = {GPR: Grounding Preserving Recovery for Quantized Vision-Language Models in Edge Deployments},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
