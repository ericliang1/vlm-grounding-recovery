# Qwen3-VL-2B pipeline runbook (GPTQ W4 anchor, conditional-beam allocation)

Paths below are relative to the repository root; the SGE drivers in
`scripts/qwen/` wrap the GPU steps. After the freeze step in section 2, the
implementation in `experiments/qwen/` is hash-bound by the launch protocol:
any later edit or rename requires a new freeze and a clean run directory.

## Frozen scope

- Model: `Qwen/Qwen3-VL-2B-Instruct`, revision
  `89644892e4d85e24eaac8bacfd4f463576704203`
- Quantized deployment anchor: GPTQ group-128 W4 decoder; restored precision
  W8. Both forms of every projection come from the same BF16 weight and the
  same calibration Hessian (`configs/qwen/gptq_packing_spec.json`)
- Candidate scope: all 196 decoder projections. Excluded from promotion:
  vision tower, merger, embeddings and `lm_head`
- Selection: W4-to-W8 coordinate-token KL on the 512-example training probe,
  top-24 shortlist, then a width-4 conditional beam on decoded mean GIoU over
  a disjoint 512-example training set. Primary cap 88,080,384 added bytes; the
  frozen primary allocation is 13 projections, 15.0 MiB
- Grounding evaluation: held-out 1,000-example RefCOCO validation set
  (`rec_eval_refcoco_val_1k`), REC@0.5 primary and mean GIoU confirmatory
- General-capability constraint: VQAv2 (5k) and POPE (9k) within 1.5 absolute
  points of uniform W4
- Data policy: every selection input is training-only and image-disjoint from
  the evaluation set; the launch protocol is frozen before any held-out score
- Hardware: SGE array jobs on L40S GPUs (`make submit job=qwen/<driver>`)

## Artifact roles

- `upgrade_protocol.json` is the score-blind design.
- `gpr_upgrade.launch_frozen.json` is created once after data, calibration,
  candidate bank, and implementation hashes are final.
- `gptq_projection_candidates/` contains matched packed W4/W8 arms for all 196
  decoder projections.
- `shortlist24.json` is the frozen top-24 coordinate-KL proxy catalog.
- `beam/` is the authoritative resumable conditional-beam state machine.
- `comparison_plan.json` deduplicates the selected states and all controls.
- A materialized result contains both a dense BF16-QDQ model for the current
  evaluators and the actual packed decoder payload. Only the latter supports
  the byte/bit claim; the dense directory is not a compressed checkpoint.

## 1. Build all score-blind inputs

Run from the repository root after `source env.sh`. The commands below pin
the immutable repository heads returned by the official Hugging Face dataset
API during the pre-score audit, plus the official WikiText Parquet-conversion
commit. Output paths are write-once, so a rerun needs a new run directory rather
than deleting or replacing frozen artifacts.

```bash
$PYT experiments/qwen/extract_profile_candidates.py \
  --coco-instances "$GPR_DATA/coco_ann/ann2014.zip" \
  --ref-revision refcoco=9fba8200c5326e996f789191f095bd464ef1d09e \
  --ref-revision refcocoplus=12e20b0b6039fbf656e89e2f26597e84c1037847 \
  --ref-revision refcocog=55319436ad54b9480cefda6b9d64397de92456dd \
  --exclude-manifest "$GPR_DATA/subsets/dprobe_refcoco_train_512.json" \
  --exclude-manifest "$GPR_DATA/subsets/recovery_train_8k.json" \
  --exclude-manifest "$GPR_DATA/subsets/recovery_train_vqa_replay_12k.json" \
  --exclude-manifest "$GPR_DATA/subsets/recovery_dev_1k.json" \
  --exclude-manifest "$GPR_DATA/subsets/vqa_val_5k.json" \
  --exclude-manifest "$GPR_DATA/subsets/vqa_fresh_confirm_5k.json" \
  --out-dir "$GPR_RUNS/gpr_upgrade/profile_candidates"

$PYT experiments/qwen/build_profile_data.py \
  --rec-candidates "$GPR_RUNS/gpr_upgrade/profile_candidates/gpr_profile_rec_candidates.json" \
  --category-candidates "$GPR_RUNS/gpr_upgrade/profile_candidates/gpr_profile_category_candidates.json" \
  --exclude-image-ids "$GPR_RUNS/gpr_upgrade/profile_candidates/gpr_profile_excluded_train2014_image_ids.json" \
  --out-dir "$GPR_RUNS/gpr_upgrade/data"

$PYT experiments/qwen/build_vqa_control_data.py \
  --questions-zip "$GPR_DATA/vqa/v2_Questions_Train_mscoco.zip" \
  --annotations-zip "$GPR_DATA/vqa/v2_Annotations_Train_mscoco.zip" \
  --exclude "$GPR_DATA/subsets/dprobe_refcoco_train_512.json" \
  --exclude "$GPR_DATA/subsets/recovery_train_8k.json" \
  --exclude "$GPR_DATA/subsets/recovery_train_vqa_replay_12k.json" \
  --exclude "$GPR_DATA/subsets/recovery_dev_1k.json" \
  --exclude "$GPR_DATA/subsets/vqa_val_5k.json" \
  --exclude "$GPR_DATA/subsets/vqa_fresh_confirm_5k.json" \
  --exclude "$GPR_RUNS/gpr_upgrade/data/gpr_profile_proxy_train_512.json" \
  --exclude "$GPR_RUNS/gpr_upgrade/data/gpr_profile_decode_train_512.json" \
  --image-root "$GPR_DATA/images/train2014" \
  --out "$GPR_RUNS/gpr_upgrade/data/gpr_vqa_control_train_512.json"

$PYT experiments/qwen/build_gptq_calibration.py \
  --dataset-revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  --out "$GPR_RUNS/gpr_upgrade/gptq_calibration_128x512.json"
```

Confirm the exact extractor output names before running the profile-data
command; the extractor prints every created path. Never substitute a validation
or confirmation manifest when one of the training-only files is absent.

## 2. Build the matched packed candidate bank

This is the first expensive GPU step. It uses the unbound design and creates
W4/W8 from the same pristine BF16 weight and Hessian.

```bash
$PYT experiments/qwen/build_gptq_projection_bank.py \
  --protocol configs/qwen/upgrade_protocol.json \
  --calibration-manifest "$GPR_RUNS/gpr_upgrade/gptq_calibration_128x512.json" \
  --out "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --device cuda:0
```

After this command, finish all code edits. Then bind once:

```bash
$PYT experiments/qwen/freeze_upgrade.py \
  --design configs/qwen/upgrade_protocol.json \
  --calibration-manifest "$GPR_RUNS/gpr_upgrade/gptq_calibration_128x512.json" \
  --proxy-manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_proxy_train_512.json" \
  --decode-manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_decode_train_512.json" \
  --vqa-control-manifest "$GPR_RUNS/gpr_upgrade/data/gpr_vqa_control_train_512.json" \
  --candidate-bank-manifest "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates/manifest.json" \
  --packing-spec configs/qwen/gptq_packing_spec.json \
  --implementation-dir experiments/qwen \
  --out "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json"
```

Any subsequent edit to a hash-checked worker requires a new launch protocol
and a clean experiment namespace. Do not silently update the bound file.

## 3. Profile all 196 projections and freeze the top 24

Three GPU workers can use disjoint module slices. They may share the output
directory because every tagged artifact is exclusive.

```bash
$PYT experiments/qwen/profile_projections.py --modules 0:66 --tag gpu0 \
  --manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_proxy_train_512.json" \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --data-dir "$GPR_DATA" --out-dir "$GPR_RUNS/gpr_upgrade/proxy" --device cuda:0

$PYT experiments/qwen/profile_projections.py --modules 66:131 --tag gpu1 \
  --manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_proxy_train_512.json" \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --data-dir "$GPR_DATA" --out-dir "$GPR_RUNS/gpr_upgrade/proxy" --device cuda:1

$PYT experiments/qwen/profile_projections.py --modules 131:196 --tag gpu2 \
  --manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_proxy_train_512.json" \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --data-dir "$GPR_DATA" --out-dir "$GPR_RUNS/gpr_upgrade/proxy" --device cuda:2

$PYT experiments/qwen/profile_metrics.py shortlist \
  --summaries "$GPR_RUNS/gpr_upgrade/proxy/gpu0.coordinate_summaries.json" \
  --summaries "$GPR_RUNS/gpr_upgrade/proxy/gpu1.coordinate_summaries.json" \
  --summaries "$GPR_RUNS/gpr_upgrade/proxy/gpu2.coordinate_summaries.json" \
  --top-k 24 --expected-candidates 196 \
  --out "$GPR_RUNS/gpr_upgrade/shortlist24.json"
```

## 4. Run the resumable conditional beam

The context passed to the allocator is the raw launch-protocol file hash, not
the embedded content hash. The frozen primary cap is 88,080,384 added bytes.

```bash
CONTEXT_SHA256=$(sha256sum "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" | cut -d' ' -f1)

$PYT experiments/qwen/allocate_beam.py init \
  --candidates "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --budget-bytes 88080384 --beam-width 4 \
  --context-sha256 "$CONTEXT_SHA256" \
  --run-dir "$GPR_RUNS/gpr_upgrade/beam"

$PYT experiments/qwen/allocate_beam.py plan --run-dir "$GPR_RUNS/gpr_upgrade/beam"
```

For each emitted `plan_round_*.json`, run three state shards:

```bash
$PYT experiments/qwen/eval_plan.py --plan PLAN_JSON --num-shards 3 --shard-index 0 \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --candidate-catalog "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --decode-manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_decode_train_512.json" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --image-root "$GPR_DATA/images/train2014" \
  --out-dir "$GPR_RUNS/gpr_upgrade/beam_decodes" --device cuda:0
```

Repeat with shard indices 1/2 and devices `cuda:1`/`cuda:2`. Then score and
record the full plan:

```bash
$PYT experiments/qwen/score_plan.py --plan PLAN_JSON \
  --results-dir "$GPR_RUNS/gpr_upgrade/beam_decodes" \
  --manifest "$GPR_RUNS/gpr_upgrade/data/gpr_profile_decode_train_512.json" \
  --context-sha256 "$CONTEXT_SHA256" --out ROUND_SCORES_JSON

$PYT experiments/qwen/allocate_beam.py record \
  --run-dir "$GPR_RUNS/gpr_upgrade/beam" --results ROUND_SCORES_JSON
```

Repeat `plan -> three eval shards -> score -> record` until status is
`complete`. Freeze the primary and secondary selections from the same trace:

```bash
$PYT experiments/qwen/allocate_beam.py select --run-dir "$GPR_RUNS/gpr_upgrade/beam" \
  --out "$GPR_RUNS/gpr_upgrade/gpr_primary.json"
$PYT experiments/qwen/allocate_beam.py select --run-dir "$GPR_RUNS/gpr_upgrade/beam" \
  --max-bytes 44040192 --out "$GPR_RUNS/gpr_upgrade/gpr_secondary_b4_25.json"
```

## 5. Build and evaluate the frozen controls

Profile the same 24 projections in three disjoint slices on the VQAv2-train
control data, then merge exact coverage:

```bash
$PYT experiments/qwen/profile_control_scores.py profile --modules 0:8 --tag gpu0 \
  --manifest "$GPR_RUNS/gpr_upgrade/data/gpr_vqa_control_train_512.json" \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --candidate-catalog "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --image-root "$GPR_DATA/images/train2014" \
  --out-dir "$GPR_RUNS/gpr_upgrade/control_scores" --device cuda:0
```

Repeat for `8:16`/`gpu1` and `16:24`/`gpu2`, then:

```bash
$PYT experiments/qwen/profile_control_scores.py merge \
  --candidate-catalog "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --vqa-slice "$GPR_RUNS/gpr_upgrade/control_scores/vqa_control_scores.gpu0.json" \
  --vqa-slice "$GPR_RUNS/gpr_upgrade/control_scores/vqa_control_scores.gpu1.json" \
  --vqa-slice "$GPR_RUNS/gpr_upgrade/control_scores/vqa_control_scores.gpu2.json" \
  --maba-slice "$GPR_RUNS/gpr_upgrade/control_scores/maba_control_scores.gpu0.json" \
  --maba-slice "$GPR_RUNS/gpr_upgrade/control_scores/maba_control_scores.gpu1.json" \
  --maba-slice "$GPR_RUNS/gpr_upgrade/control_scores/maba_control_scores.gpu2.json" \
  --out-dir "$GPR_RUNS/gpr_upgrade/control_scores"

TARGET_BYTES=$($PYT -c 'import json,sys; print(json.load(open(sys.argv[1]))["state"]["cost_bytes"])' \
  "$GPR_RUNS/gpr_upgrade/gpr_primary.json")

$PYT experiments/qwen/build_controls.py \
  --candidates "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --target-bytes "$TARGET_BYTES" \
  --gpr-scores "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --vqa-scores "$GPR_RUNS/gpr_upgrade/control_scores/vqa_control_scores.json" \
  --maba-scores "$GPR_RUNS/gpr_upgrade/control_scores/maba_control_scores.json" \
  --random-seeds 2026081701 2026081702 2026081703 2026081704 2026081705 \
                 2026081706 2026081707 2026081708 2026081709 2026081710 \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --out "$GPR_RUNS/gpr_upgrade/controls.json"

$PYT experiments/qwen/build_comparison_plan.py \
  --primary-selection "$GPR_RUNS/gpr_upgrade/gpr_primary.json" \
  --secondary-selection "$GPR_RUNS/gpr_upgrade/gpr_secondary_b4_25.json" \
  --controls "$GPR_RUNS/gpr_upgrade/controls.json" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --out "$GPR_RUNS/gpr_upgrade/comparison_plan.json"
```

Evaluate and score `comparison_plan.json` exactly like a beam plan. This yields
one decode per unique state even when several labels chose the same members.
Report all ten random seeds and their mean; never report only the best seed.

## 6. Freeze the evaluation checkpoint, then open confirmation

```bash
$PYT experiments/qwen/materialize_checkpoint.py \
  --state-artifact "$GPR_RUNS/gpr_upgrade/comparison_plan.json" \
  --label gpr_primary \
  --candidate-cache "$GPR_RUNS/gpr_upgrade/gptq_projection_candidates" \
  --candidate-catalog "$GPR_RUNS/gpr_upgrade/shortlist24.json" \
  --protocol-context "$GPR_RUNS/gpr_upgrade/gpr_upgrade.launch_frozen.json" \
  --out "$GPR_RUNS/gpr_upgrade/materialized_gpr_primary" --device cuda:0
```

Use `materialized_gpr_primary/dense_qdq_model` as `--model` in `eval_rec.py`,
and `eval_vqa.py`, with `--rtn-bits 0` and no promotion file.
Only after the allocation, controls, comparison plan, and materialization are
immutable may the RefCOCO+, RefCOCOg, corrected ODinW, fresh VQAv2, and POPE
confirmation runs begin. If confirmation fails, retain and report the frozen
result; do not allocate a second checkpoint from confirmation feedback.

## Results

`make tables` rebuilds `results/qwen/`.

This pipeline produced the Qwen3-VL-2B results in the paper:
the frozen 13-projection / 15.0 MiB allocation reaches 85.7 REC@0.5 on the
held-out 1,000-example RefCOCO set (69.2% of the W4 loss recovered under the
format-tolerant parser, 75.7% under the frozen strict parser; see
`results/qwen/rescoring.md`). The paragraphs below are the pre-registered
design and are kept as written.

The primary target is at least 75% recovery of the uniform-W4 loss. Ninety
percent remains the stretch hypothesis. Confirmation sets may not influence
the allocation, controls, or checkpoint choice.
