"""Evaluation harness for LiquidAI/LFM2.5-VL-450M: REC, VQA, POPE.

LFM needs its own harness rather than a flag on `qwen/eval_rec.py`, because its
output and input conventions both differ from Qwen3-VL:

  boxes      a bare JSON array of four floats normalized to [0,1]
             (`[0.0, 0.13, 0.58, 0.86]`), not `"bbox_2d": [ints in 0..1000]`.
             The frozen Qwen regex scores 0% parse rate on this model.
  padding    decoder-only, so the tokenizer MUST be left-padded. Right padding
             silently produces truncated fragments that look like model failure.
  images     tile-based splitting (tile 512, 2-10 tiles + thumbnail), not
             Qwen's dynamic-resolution patching.
  template   `<image>` placeholder, BOS-prefixed, eos_token_id 7.

Scoring functions are imported from the Qwen harness (`vqa_normalize`,
`vqa_soft_score`, `parse_yes_no`, `precise_iou_score`) so LFM numbers land on
exactly the same scale as the Qwen results.

Parse failure is a first-class reported column and every generation is logged
raw with its detected form, so a format shift can never again be mistaken for a
localization change.
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from eval_vqa import parse_yes_no, vqa_normalize, vqa_soft_score
from quant_utils import rtn_quant_tensor_
from recovery_utils import IOU_THRESHOLDS, precise_iou_score
from lfm_modules import inventory

MODEL = "LiquidAI/LFM2.5-VL-450M"
REVISION = "fc6221ca597f3315e4f82fc2df606783267b34ba"
DATA = Path("/projectnb/rise-tower/eric1/GCQ/data")
SUBSETS = Path(__file__).resolve().parents[1] / "data" / "subsets"
NUM = re.compile(r"-?\d+(?:\.\d+)?")

REC_PROMPT = "Detect {expr}. Return the bounding box in JSON."
REC_PROMPT_OFFICIAL = (
    "Inspect the image and detect {expr}. Provide the result as valid JSON in this format: "
    '[{{"label": "{expr}", "bbox": [x1, y1, x2, y2]}}]. '
    "Coordinates must be normalized to 0-1."
)
VQA_PROMPT = "{q}\nAnswer the question using a single word or phrase."
POPE_PROMPT = "{q}\nAnswer yes or no."


@torch.no_grad()
def apply_lfm_rtn(
    model, bits: int, group: int = 128, promote_names: set[str] | None = None,
    expected_inventory: dict | None = None,
) -> dict:
    """Quantize exactly the frozen LFM decoder inventory in place."""
    rows = inventory(model, model.config)
    if expected_inventory is None:
        expected_projections = 92
        expected_weights = 287_309_824
    else:
        expected_projections = int(expected_inventory["n_candidates"])
        expected_weights = int(expected_inventory["decoder_params"])
        frozen = {
            row["module_name"]: (int(row["numel"]), int(row["promotion_delta_bytes"]))
            for row in expected_inventory["candidates"]
        }
        live = {
            row["module_name"]: (int(row["numel"]), int(row["promotion_delta_bytes"]))
            for row in rows
        }
        if live != frozen:
            raise RuntimeError("live LFM projection inventory differs from the frozen inventory")
    if len(rows) != expected_projections:
        raise RuntimeError(
            f"expected {expected_projections} LFM decoder projections, found {len(rows)}"
        )
    modules = dict(model.named_modules())
    promote_names = set(promote_names or ())
    candidate_names = {row["module_name"] for row in rows}
    unknown = sorted(promote_names - candidate_names)
    if unknown:
        raise RuntimeError(f"promotion file contains unknown LFM modules: {unknown}")
    by_family: dict[str, int] = {}
    by_bits: dict[int, dict[str, int]] = {}
    total = 0
    promoted_bytes = 0
    for row in rows:
        module = modules[row["module_name"]]
        module_bits = 8 if row["module_name"] in promote_names else bits
        rtn_quant_tensor_(module.weight, module_bits, group)
        total += int(row["numel"])
        bit_row = by_bits.setdefault(module_bits, {"projections": 0, "weights": 0})
        bit_row["projections"] += 1
        bit_row["weights"] += int(row["numel"])
        if module_bits != bits:
            promoted_bytes += int(row["numel"] * (module_bits - bits) // 8)
        family = str(row["family"])
        by_family[family] = by_family.get(family, 0) + 1
    if total != expected_weights:
        raise RuntimeError(f"expected {expected_weights:,} decoder weights, found {total:,}")
    return {
        "method": "groupwise_symmetric_rtn_qdq",
        "bits": bits,
        "group_size": group,
        "projections": len(rows),
        "weights": total,
        "by_family": by_family,
        "by_bits": {str(key): value for key, value in sorted(by_bits.items())},
        "nominal_code_bytes": (total * bits + 7) // 8 + promoted_bytes,
        "promoted_modules": sorted(promote_names),
        "promotion_delta_bytes": promoted_bytes,
    }


# ----------------------------------------------------------------- parsing --

def parse_box(text: str) -> tuple[list[float] | None, str]:
    """Return ((x1,y1,x2,y2) in [0,1], form). Tolerant by construction."""
    stripped = re.sub(r"^\s*```(?:json)?|```\s*$", "", str(text).strip()).strip()
    form = "bare_array"
    keyed = re.search(r'"[^"]*(?:bbox|box|rect|coord)[^"]*"\s*:\s*\[([^\]]*)\]', stripped, re.I)
    src = stripped
    if keyed:
        src, form = keyed.group(1), "keyed_array"
    nums = [float(x) for x in NUM.findall(src)]
    if len(nums) < 4:
        return None, "no_box"
    box = nums[:4]
    scale = max(abs(v) for v in box)
    if scale <= 1.5:
        pass                                   # already normalized
    elif scale <= 1000.0:
        box = [v / 1000.0 for v in box]        # Qwen-style 0..1000, tolerated
        form += "_per_mille"
    else:
        return None, "out_of_frame"
    if not (box[0] < box[2] and box[1] < box[3]):
        return None, "degenerate"
    return box, form


def iou_giou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    iou = inter / union if union > 0 else 0.0
    cx1, cy1, cx2, cy2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
    hull = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    return iou, (iou - (hull - union) / hull if hull > 0 else iou)


# -------------------------------------------------------------------- data --

def image_path(file_name: str) -> Path:
    split = "train2014" if "train2014" in file_name else "val2014"
    return DATA / "images" / split / file_name


def load_task(task: str):
    if task == "rec":
        return json.loads((SUBSETS / "rec_eval_refcoco_val_1k.json").read_text())
    if task == "vqa":
        return json.loads((SUBSETS / "vqa_val_5k.json").read_text())
    rows = []
    for variant in ("random", "popular", "adversarial"):
        for line in open(DATA / "pope" / f"coco_pope_{variant}.json"):
            row = json.loads(line)
            row["variant"] = variant
            rows.append(row)
    return rows


def build_messages(task, rec, image, rec_prompt_style="short"):
    if task == "rec":
        template = REC_PROMPT_OFFICIAL if rec_prompt_style == "official" else REC_PROMPT
        text = template.format(expr=rec["expression"])
    elif task == "vqa":
        text = VQA_PROMPT.format(q=rec["question"])
    else:
        text = POPE_PROMPT.format(q=rec["text"])
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


# -------------------------------------------------------------------- main --

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("rec", "vqa", "pope"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--inventory", type=Path,
                    help="frozen candidate inventory; required for non-default model sizes")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rec-manifest", type=Path,
                    help="optional REC JSON manifest; use only for training/profiling runs")
    ap.add_argument("--rec-prompt-style", choices=("short", "official"), default="short")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="/projectnb/rise-tower/eric1/GCQ/runs")
    ap.add_argument("--rtn-bits", type=int, choices=(0, 3, 4, 8), default=0,
                    help="groupwise symmetric decoder RTN QDQ; 0 leaves the model at BF16")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--promote-file", type=Path,
                    help="JSON object containing an exact `members` module-name list")
    args = ap.parse_args()
    if args.rec_manifest and args.task != "rec":
        ap.error("--rec-manifest is valid only with --task rec")
    if args.model != MODEL and not args.inventory:
        ap.error("--inventory is required when evaluating a non-default LFM checkpoint")

    expected_inventory = None
    if args.inventory:
        expected_inventory = json.loads(args.inventory.read_text())
        if expected_inventory.get("model") != args.model:
            raise ValueError("inventory model does not match --model")
        if expected_inventory.get("revision") != args.revision:
            raise ValueError("inventory revision does not match --revision")

    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    processor.tokenizer.padding_side = "left"
    assert processor.tokenizer.padding_side == "left", "decoder-only model requires left padding"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map=args.device).eval()
    quantization = {"method": "none", "bits": 16}
    if args.rtn_bits:
        promote_names: set[str] = set()
        promotion_provenance = None
        if args.promote_file:
            raw = args.promote_file.read_bytes()
            payload = json.loads(raw)
            members = payload.get("members") if isinstance(payload, dict) else None
            if not isinstance(members, list) or not all(
                isinstance(name, str) and name for name in members
            ):
                raise ValueError("promotion file must contain a non-empty `members` string list")
            if len(members) != len(set(members)):
                raise ValueError("promotion file contains duplicate members")
            promote_names = set(members)
            promotion_provenance = {
                "path": str(args.promote_file.resolve()),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        q_start = time.time()
        quantization = apply_lfm_rtn(
            model, args.rtn_bits, args.group, promote_names, expected_inventory
        )
        quantization["seconds"] = round(time.time() - q_start, 3)
        if promotion_provenance:
            quantization["promotion_file"] = promotion_provenance
        print(
            f"RTN W{args.rtn_bits}: {quantization['projections']} projections, "
            f"{quantization['weights']:,} weights in {quantization['seconds']:.3f}s",
            flush=True,
        )

    data_manifest = None
    if args.rec_manifest:
        manifest_raw = args.rec_manifest.read_bytes()
        records = json.loads(manifest_raw)
        if not isinstance(records, list) or not records:
            raise ValueError("REC manifest must be a non-empty JSON list")
        data_manifest = {
            "path": str(args.rec_manifest.resolve()),
            "sha256": hashlib.sha256(manifest_raw).hexdigest(),
        }
    else:
        records = load_task(args.task)
    if args.limit:
        records = records[: args.limit]
    max_new = {"rec": 48, "vqa": 24, "pope": 8}[args.task]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = open(out_dir / f"{args.tag}.{args.task}.jsonl", "w")

    n = hits = 0
    giou_sum = precise_sum = 0.0
    parse_fail = 0
    forms: dict[str, int] = {}
    quart = {q: [0, 0] for q in (1, 2, 3, 4)}
    vqa_sum = 0.0
    pope_stats: dict[str, dict] = {}
    start = time.time()

    for i in range(0, len(records), args.batch):
        chunk = records[i: i + args.batch]
        images, msgs = [], []
        for rec in chunk:
            fn = rec.get("file_name") or rec.get("image")
            img = Image.open(image_path(fn)).convert("RGB")
            images.append(img)
            msgs.append(build_messages(args.task, rec, img, args.rec_prompt_style))
        inputs = processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        for rec, raw in zip(chunk, texts):
            raw = raw.strip()
            n += 1
            row = {"uid": rec.get("uid") or rec.get("question_id"), "pred_raw": raw[:400]}
            if args.task == "rec":
                box, form = parse_box(raw)
                forms[form] = forms.get(form, 0) + 1
                x, y, w, h = rec["bbox_xywh"]
                W, H = rec["width"], rec["height"]
                gt = [x / W, y / H, (x + w) / W, (y + h) / H]
                q = int(rec.get("area_quartile") or 0) or 1
                if box is None:
                    parse_fail += 1
                    iou, giou = 0.0, -1.0
                else:
                    iou, giou = iou_giou(box, gt)
                hit = iou >= 0.5
                hits += hit
                giou_sum += giou
                precise_sum += precise_iou_score(iou)
                quart[q][0] += hit
                quart[q][1] += 1
                row.update(form=form, box01=box, iou=iou, giou=giou, hit=bool(hit), area_quartile=q)
            elif args.task == "vqa":
                score, norm = vqa_soft_score(raw, rec["answers"])
                vqa_sum += score
                row.update(score=score, normalized=norm, gt=rec["multiple_choice_answer"])
            else:
                variant = rec["variant"]
                st = pope_stats.setdefault(variant, {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "malformed": 0})
                pred = parse_yes_no(raw)
                if pred is None:
                    st["malformed"] += 1
                    parse_fail += 1
                    pred = "no"
                gold = rec["label"].lower()
                key = ("tp" if gold == "yes" else "fp") if pred == "yes" else ("fn" if gold == "yes" else "tn")
                st[key] += 1
                row.update(pred=pred, label=gold, variant=variant)
            jsonl.write(json.dumps(row) + "\n")
        if (i // args.batch) % 20 == 0:
            el = time.time() - start
            print(f"  {n}/{len(records)} ({el:.0f}s, {n/max(el,1):.1f}/s)", flush=True)
    jsonl.close()

    props = torch.cuda.get_device_properties(model.device)
    metrics = {"tag": args.tag, "model": args.model, "revision": args.revision,
               "task": args.task, "n": n, "seconds": round(time.time() - start),
               "quantization": quantization,
               "hardware": {"device": str(model.device), "name": props.name,
                            "compute_capability": f"{props.major}.{props.minor}",
                            "total_memory_bytes": props.total_memory,
                            "torch": torch.__version__, "cuda": torch.version.cuda}}
    if args.task == "rec":
        metrics["rec_prompt_style"] = args.rec_prompt_style
    if data_manifest:
        metrics["data_manifest"] = data_manifest
    if args.task == "rec":
        metrics.update(
            acc_iou_0_5=hits / n, mean_giou=giou_sum / n,
            mean_acc_iou_0_50_0_95=precise_sum / n, parse_fail=parse_fail / n,
            form_counts=forms, iou_thresholds=list(IOU_THRESHOLDS),
            relative_area_quartiles={str(q): {"acc": (v[0] / v[1] if v[1] else None), "n": v[1]}
                                     for q, v in quart.items()})
        print(f"\nRESULT tag={args.tag} n={n}\n  acc@0.5={hits/n:.4f} meanGIoU={giou_sum/n:.4f} "
              f"precise-IoU={precise_sum/n:.4f} parsefail={parse_fail/n:.4f}\n  forms={forms}")
    elif args.task == "vqa":
        metrics.update(accuracy=vqa_sum / n,
                       vqa_evaluator="official_normalization_leave_one_annotator_out")
        print(f"\nRESULT tag={args.tag} n={n} VQA={vqa_sum/n:.4f}")
    else:
        total = correct = 0
        summary = {}
        for variant, st in sorted(pope_stats.items()):
            tp, fp, tn, fn = st["tp"], st["fp"], st["tn"], st["fn"]
            acc = (tp + tn) / max(1, tp + fp + tn + fn)
            prec, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
            f1 = 2 * prec * rc / max(1e-9, prec + rc)
            summary[variant] = {**st, "acc": acc, "f1": f1}
            correct += tp + tn
            total += tp + fp + tn + fn
        metrics.update(accuracy=correct / max(1, total), pope_variants=summary,
                       parse_fail=parse_fail / n)
        print(f"\nRESULT tag={args.tag} n={n} POPE={correct/max(1,total):.4f} malformed={parse_fail}")
        for v, s in summary.items():
            print(f"  {v}: acc={s['acc']:.4f} f1={s['f1']:.4f} malformed={s['malformed']}")

    (out_dir / f"{args.tag}.{args.task}.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
