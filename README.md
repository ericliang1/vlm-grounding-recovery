# GPR: Grounding-Preserving Recovery for Quantized VLMs

Official code for the paper: [GPR: Grounding Preserving Recovery for Quantized Vision-Language Models in Edge Deployments](https://openreview.net/forum?id=qcjddsfLU3) (NeurIPS 2026 Workshop, ODI).

GPR restores a few decoder projections of a 4-bit VLM back to 8 bits, chosen by how much each one moves the model's coordinate-token distribution back toward the BF16 model, under an exact byte budget. No training.

## Requirements

* **Python** → `3.12.11`
* **PyTorch** → `2.9.1+cu128`
* **Transformers** → `5.15.0`
* A CUDA GPU

```bash
pip install -r requirements.txt
```

`requirements.txt` lists every package with the version the paper's numbers were produced with. On the BU SCC, `source env.sh` selects the matching cluster Python and sets the variables below; elsewhere set `GPR_DATA` (data root) and `GPR_RUNS` (output root) yourself. A `Dockerfile` with the same versions is included (`make build`, `make run STORE=/path/to/store`).

## Data

The datasets are not redistributed. Download them from their owners and place them under `$GPR_DATA`:

```
$GPR_DATA/subsets/                 copy of data/subsets/ (frozen manifests: probe 512, held-out eval 1k, VQAv2 5k, RefCOCO testA/testB, exclusion sets)
$GPR_DATA/images/{train2014,val2014}/   COCO images listed in the manifests
$GPR_DATA/vqa/v2_{Questions,Annotations}_Train_mscoco.zip   VQAv2 v2 train files
$GPR_DATA/pope/                    the three official POPE files
$GPR_DATA/coco_ann/ann2014.zip     COCO 2014 instance annotations
```

* `data/fetch_coco_images.py --manifests data/subsets/*.json` downloads the COCO images named in the manifests; `experiments/qwen/build_subsets.py` regenerates the RefCOCO and VQAv2 manifests from scratch (seed 0).
* RefCOCO/+/g (`jxu124/refcoco*`), WikiText-2 (GPTQ calibration) and the two models (`Qwen/Qwen3-VL-2B-Instruct`, `LiquidAI/LFM2.5-VL-1.6B`) are pulled from Hugging Face at the revisions pinned in `docs/qwen_pipeline.md` and `configs/`.

## How to reproduce

Run everything from the repository root after `source env.sh`.

1.  **Qwen3-VL-2B.** `docs/qwen_pipeline.md` gives every command in order (score-blind inputs → GPTQ candidate bank → freeze → probe → beam → controls → evaluation). The GPU stages are SGE drivers:
    ```bash
    make submit job=qwen/run_gpr_beam_loop        # width-4 beam over the frozen top-24 shortlist
    make submit job=qwen/run_gpr_control_scores   # VQA-guided and MABA-style control scores
    make submit job=qwen/run_gpr_comparison       # decode and score the frozen comparison plan
    make submit job=qwen/run_gpr_rec_eval         # held-out REC@0.5 per arm
    make submit job=qwen/run_gpr_vqa_pope         # VQAv2 and POPE constraint pass
    ```

2.  **LFM2.5-VL-1.6B.** Submit the drivers in `scripts/lfm/` in the order given in `docs/lfm_pipeline.md`: `run_lfm1p6_rtn_blackwell` → `run_lfm1p6_profiles_blackwell` → `run_lfm1p6_allocations_blackwell` + `run_lfm1p6_constraints_blackwell` → `run_lfm1p6_finish_core_blackwell` → `run_lfm1p6_refcoco_full_blackwell` → `run_lfm1p6_11mib_*` → `run_final_bf16_vqa_pope_*`. Each driver is resume-safe and asserts its expected GPUs.

3.  **Build the tables**
    ```bash
    make tables
    ```

The paper's tables are in `results/tables.md` (both LFM budgets) and `results/allocations.md` (the restored projections); the raw per-arm numbers they are built from are under `results/qwen/` and `results/lfm/`.

## Repo Structure

* `/configs` → frozen contracts: `qwen/` (score-blind protocol, GPTQ packing spec), `lfm/` (92-projection decoder inventory)
* `/data` → frozen manifests (`subsets/`) and the COCO image fetcher
* `/experiments` → `qwen/` and `lfm/` pipelines
* `/scripts` → SGE drivers for the GPU stages (`qwen/`, `lfm/`)
* `/tools` → re-scoring and table builders (`qwen/`, `lfm/`)
* `/results` → the paper's tables and the raw numbers behind them
* `/docs` → the two runbooks

After the freeze step, the Qwen launch protocol hash-binds the files in `experiments/qwen/` by name and content, and the GPU workers refuse to run if one changed; any later edit needs a new freeze. The exact code state used for the paper's runs is tagged `paper-run`.

## Citation

```
@inproceedings{gpr2026,
  title     = {GPR: Grounding Preserving Recovery for Quantized Vision-Language Models in Edge Deployments},
  author    = {},
  booktitle = {NeurIPS 2026 Workshop, ODI},
  year      = {2026},
  url       = {https://openreview.net/forum?id=qcjddsfLU3}
}
```
