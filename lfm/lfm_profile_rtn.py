#!/usr/bin/env python3
"""Projection-level LFM sensitivity profiling from a uniform RTN-W4 anchor.

The BF16 model supplies frozen teacher distributions at target answer tokens.
The same model is then quantized to W4 across the exact 92-projection decoder
inventory. Each candidate is promoted alone to W8, scored, and restored to its
verified W4 tensor before the next intervention.

Grounding scores only tokens overlapping the four numeric coordinates in LFM's
native bare normalized array. VQA scores the complete short-answer span. The
output records both raw marginal KL reduction (for architectural conclusions)
and benefit per added byte (for allocation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from quant_utils import rtn_quant_tensor_
from lfm_modules import MODEL, REVISION, inventory


DATA = Path("/projectnb/rise-tower/eric1/GCQ/data")
GROUNDING_PROBE = DATA / "subsets" / "dprobe_refcoco_train_512.json"
VQA_PROBE = Path(
    "/projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/data/"
    "gcq_vqa_control_train_512.json"
)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
REC_PROMPT_SHORT = "Detect {expr}. Return the bounding box in JSON."
REC_PROMPT_OFFICIAL = (
    "Inspect the image and detect {expr}. Provide the result as valid JSON in this format: "
    '[{{"label": "{expr}", "bbox": [x1, y1, x2, y2]}}]. '
    "Coordinates must be normalized to 0-1."
)


def sha256_tensor(value: torch.Tensor) -> str:
    raw = value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def grounding_answer(row: dict, rec_prompt_style: str) -> str:
    x, y, width, height = row["bbox_xywh"]
    image_width, image_height = row["width"], row["height"]
    box = (x / image_width, y / image_height,
           (x + width) / image_width, (y + height) / image_height)
    encoded = "[" + ", ".join(f"{value:.4f}" for value in box) + "]"
    if rec_prompt_style == "official":
        return f'[{{"label": {json.dumps(row["expression"])}, "bbox": {encoded}}}]'
    return encoded


def load_probe(probe: str, limit: int) -> list[dict]:
    if probe == "rec":
        rows = json.loads(GROUNDING_PROBE.read_text())
    else:
        payload = json.loads(VQA_PROBE.read_text())
        rows = payload["records"] if isinstance(payload, dict) else payload
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("profiling probe is empty")
    return rows


def image_path(row: dict) -> Path:
    return DATA / "images" / "train2014" / row["file_name"]


def messages_for(
    probe: str, row: dict, image: Image.Image, rec_prompt_style: str
) -> tuple[list[dict], str]:
    if probe == "rec":
        template = REC_PROMPT_OFFICIAL if rec_prompt_style == "official" else REC_PROMPT_SHORT
        prompt = template.format(expr=row["expression"])
        answer = grounding_answer(row, rec_prompt_style)
    else:
        prompt = row.get("prompt") or (
            row["question"] + "\nAnswer the question using a single word or phrase."
        )
        answer = str(row["answer"])
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]
    return messages, answer


def target_char_spans(probe: str, answer: str) -> list[tuple[int, int]]:
    if probe == "vqa":
        return [(0, len(answer))]
    bbox = re.search(r'"bbox"\s*:\s*\[([^\]]+)\]', answer)
    if bbox:
        base = bbox.start(1)
        spans = [
            (base + match.start(), base + match.end())
            for match in NUMBER.finditer(bbox.group(1))
        ]
    else:
        spans = [match.span() for match in NUMBER.finditer(answer)]
    if len(spans) != 4:
        raise ValueError(f"grounding answer must contain four numbers: {answer!r}")
    return spans


def target_positions(tokenizer, input_ids: list[int], answer: str, probe: str) -> list[int]:
    tail = input_ids[-128:]
    pieces = [
        tokenizer.decode([token], skip_special_tokens=False,
                         clean_up_tokenization_spaces=False)
        for token in tail
    ]
    decoded = "".join(pieces)
    answer_start = decoded.rfind(answer)
    if answer_start < 0:
        raise ValueError(f"assistant answer not found in decoded tail: {answer!r}")
    absolute_spans = [
        (answer_start + start, answer_start + end)
        for start, end in target_char_spans(probe, answer)
    ]
    positions: list[int] = []
    offset = 0
    base = len(input_ids) - len(tail)
    for index, piece in enumerate(pieces):
        piece_span = (offset, offset + len(piece))
        if any(piece_span[0] < end and piece_span[1] > start
               for start, end in absolute_spans):
            position = base + index
            if position <= 0:
                raise ValueError("target token has no causal prediction position")
            positions.append(position)
        offset += len(piece)
    if len(positions) < (4 if probe == "rec" else 1):
        raise ValueError(f"too few target token positions: {positions}")
    return positions


def build_batches(
    processor, rows: list[dict], probe: str, batch_size: int, rec_prompt_style: str
):
    batches = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        messages, answers = [], []
        for row in chunk:
            with Image.open(image_path(row)) as source:
                image = source.convert("RGB")
            msg, answer = messages_for(probe, row, image, rec_prompt_style)
            messages.append(msg)
            answers.append(answer)
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
        )
        selected: list[tuple[int, int]] = []
        for row_index, answer in enumerate(answers):
            real = int(inputs["attention_mask"][row_index].sum().item())
            ids = inputs["input_ids"][row_index, :real].tolist()
            selected.extend(
                (row_index, position)
                for position in target_positions(processor.tokenizer, ids, answer, probe)
            )
        batches.append((inputs, selected))
    return batches


@torch.no_grad()
def selected_log_probs(model, batches, device: str) -> list[torch.Tensor]:
    values = []
    for inputs, selected in batches:
        moved = {key: value.to(device) for key, value in inputs.items()}
        logits = model(**moved).logits
        rows = torch.tensor([row for row, _ in selected], device=device)
        columns = torch.tensor([position - 1 for _, position in selected], device=device)
        chosen = logits[rows, columns].float()
        values.append(F.log_softmax(chosen, dim=-1).to(torch.float16))
        del logits, chosen, moved
    return values


@torch.no_grad()
def kl_from_teacher(model, batches, teacher, device: str) -> float:
    student = selected_log_probs(model, batches, device)
    total = 0.0
    count = 0
    for teacher_log_probs, student_log_probs in zip(teacher, student):
        teacher_fp32 = teacher_log_probs.float()
        student_fp32 = student_log_probs.float()
        total += (
            teacher_fp32.exp() * (teacher_fp32 - student_fp32)
        ).sum().item()
        count += teacher_log_probs.shape[0]
    return total / count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=("rec", "vqa"), required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--rec-prompt-style", choices=("short", "official"), default="short")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--modules", default="0:92")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.model != MODEL and not args.inventory:
        parser.error("--inventory is required for a non-default LFM checkpoint")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map=args.device
    ).eval()
    rows = load_probe(args.probe, args.limit)
    batches = build_batches(
        processor, rows, args.probe, args.batch, args.rec_prompt_style
    )
    target_tokens = sum(len(selected) for _, selected in batches)
    print(
        f"probe={args.probe} rows={len(rows)} batches={len(batches)} "
        f"target_tokens={target_tokens}", flush=True,
    )

    start = time.time()
    teacher = selected_log_probs(model, batches, args.device)
    print(f"teacher complete in {time.time() - start:.1f}s", flush=True)

    candidates = inventory(model, model.config)
    if args.inventory:
        frozen = json.loads(args.inventory.read_text())
        if frozen.get("model") != args.model or frozen.get("revision") != args.revision:
            raise ValueError("frozen inventory model/revision mismatch")
        live = {row["module_name"]: row["numel"] for row in candidates}
        expected = {row["module_name"]: row["numel"] for row in frozen["candidates"]}
        if live != expected:
            raise ValueError("live projection inventory differs from frozen inventory")
    modules = dict(model.named_modules())
    pristine = {
        row["module_name"]: modules[row["module_name"]].weight.detach().cpu().clone()
        for row in candidates
    }
    w4 = {}
    with torch.no_grad():
        for row in candidates:
            name = row["module_name"]
            module = modules[name]
            rtn_quant_tensor_(module.weight, 4, 128)
            w4[name] = module.weight.detach().cpu().clone()
    kl_base = kl_from_teacher(model, batches, teacher, args.device)
    print(f"uniform W4 KL={kl_base:.8f}", flush=True)

    lower, upper = (int(value) for value in args.modules.split(":"))
    selected_candidates = candidates[lower:upper]
    if not selected_candidates:
        raise ValueError("module slice is empty")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as output:
        for index, row in enumerate(selected_candidates, start=lower):
            name = row["module_name"]
            module = modules[name]
            candidate_start = time.time()
            try:
                with torch.no_grad():
                    module.weight.copy_(pristine[name].to(module.weight.device))
                    rtn_quant_tensor_(module.weight, 8, 128)
                kl_promoted = kl_from_teacher(model, batches, teacher, args.device)
            finally:
                with torch.no_grad():
                    module.weight.copy_(w4[name].to(module.weight.device))
            if sha256_tensor(module.weight) != sha256_tensor(w4[name]):
                raise RuntimeError(f"failed to restore exact W4 tensor for {name}")
            gain = kl_base - kl_promoted
            record = {
                "schema_version": 1,
                "model": args.model,
                "revision": args.revision,
                "quantizer": "groupwise_symmetric_rtn_qdq",
                "anchor_bits": 4,
                "promoted_bits": 8,
                "group_size": 128,
                "probe": args.probe,
                "rec_prompt_style": args.rec_prompt_style if args.probe == "rec" else None,
                "probe_rows": len(rows),
                "target_tokens": target_tokens,
                "candidate_index": index,
                "module_name": name,
                "family": row["family"],
                "group": row["group"],
                "layer": row["layer"],
                "numel": row["numel"],
                "promotion_delta_bytes": row["promotion_delta_bytes"],
                "kl_uniform_w4": kl_base,
                "kl_promoted": kl_promoted,
                "raw_marginal_gain": gain,
                "gain_per_added_mib": gain / (row["promotion_delta_bytes"] / 2**20),
                "seconds": round(time.time() - candidate_start, 3),
            }
            if not all(math.isfinite(record[key]) for key in (
                "kl_uniform_w4", "kl_promoted", "raw_marginal_gain",
                "gain_per_added_mib",
            )):
                raise RuntimeError(f"non-finite sensitivity result for {name}")
            output.write(json.dumps(record, sort_keys=True) + "\n")
            output.flush()
            print(
                f"{index:02d} {name}: KL={kl_promoted:.8f} "
                f"gain={gain:+.8f} ({record['seconds']:.1f}s)", flush=True,
            )

    print(f"wrote {len(selected_candidates)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
