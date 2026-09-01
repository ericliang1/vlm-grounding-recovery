# Working documents

These are the project's working documents, kept for provenance. They were written
while the method was still called **GCQ** (the working name of GPR) and before the
repository was reorganised, so their file paths refer to the old layout:

| in these documents | now |
|---|---|
| `code/` | `qwen/` (drivers in `qwen/scripts/`, diagnostics in `qwen/diagnostics/`) |
| `analysis/` | `lfm/` (drivers in `lfm/scripts/`) and `qwen/{boxparse,reparse_pass,make_tables,master_table_full}.py` |
| `code/subsets/` | `data/subsets/` (manifests) and `results/qwen/` (CSV logs) |
| `analysis/out/` | `results/qwen/`, `results/lfm/`, `lfm/lfm1p6_candidate_inventory.json` |
| `code/env.sh` | `env.sh` |

| file | what it is |
|---|---|
| `method_explainer.tex` / `.pdf` | Long-form explanation of the method, both pipelines, the controls, the parser policy and how to read the result tables. |
| `LFM1.6.md` | Execution checklist and run log of the LFM2.5-VL-1.6B campaign, including the 30 MiB and the model-normalised 11 MiB budgets and the full RefCOCO testA/testB transfer. |
| `lfm_port_notes.md` | Notes from porting the harness to the LFM2.5-VL family (architecture, box format, left padding, pre-registered predictions). Written against the 450M pilot; the harness description still applies to `lfm/lfm_eval.py`. |
| `CHECKLIST.md` | The paper checklist as of 2026-08-19 (pre-LFM-1.6B). Tracks which validity repairs, upgrades and confirmations were done; also records the LoRA recovery-training line of work that was dropped from the paper. |
| `history/` | Proposal drafts (`GCQ-Training-Free.md` is the version the project followed), the four-week plan, the updated workshop research plan (PDF), and the superseded LFM2.5-VL-450M pilot results. |

Material that was removed from the tree (LoRA recovery training, ODinW evaluation,
W3-frontier and small-object diagnostics, the v1 RTN sensitivity allocator, the
LFM-450M run scripts) is still available in git history at commit `8c227b7`.
