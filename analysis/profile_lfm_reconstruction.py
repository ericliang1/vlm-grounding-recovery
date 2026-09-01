#!/usr/bin/env python3
"""Profile LFM MABA-style and weight-reconstruction promotion scores.

The MABA-style control is a local-reconstruction reimplementation: on the
all-W4 activation stream, measure how much replacing one projection's W4
weight by W8 repairs its output relative to BF16. Image-token and text-token
relative repairs receive exactly 0.5 weight each. The distinct weight-only
control uses the corresponding W4-to-W8 Frobenius-error repair without data.

Only the frozen VQAv2-training control manifest is read. No REC evaluation or
held-out outcome is used to create either score map.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lfm_eval import apply_lfm_rtn
from lfm_modules import inventory


DATA = Path("/projectnb/rise-tower/eric1/GCQ/data")
MODEL = "LiquidAI/LFM2.5-VL-1.6B"
REVISION = "919fde3d022e3f90a4716006f993938ee8c2eb97"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite")
    return result


def module_slice(value: str, count: int) -> tuple[int, int]:
    try:
        lower_text, upper_text = value.split(":", 1)
        lower = int(lower_text) if lower_text else 0
        upper = int(upper_text) if upper_text else count
    except (TypeError, ValueError) as error:
        raise ValueError("--modules must be a slice such as 0:46") from error
    if not 0 <= lower < upper <= count:
        raise ValueError(f"module slice {value!r} is outside 0:{count}")
    return lower, upper


class ReconstructionAccumulator:
    def __init__(self, image_token_id: int, chunk_tokens: int):
        self.image_token_id = image_token_id
        self.chunk_tokens = chunk_tokens
        self.input_ids: torch.Tensor | None = None
        self.attention_mask: torch.Tensor | None = None
        self.totals: dict[str, dict[str, float]] = {}

    def set_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def hook(self, name: str, teacher_weight: torch.Tensor, w8_weight: torch.Tensor):
        def capture(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            if self.input_ids is None or self.attention_mask is None:
                raise RuntimeError("reconstruction hook ran without token masks")
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError(f"projection {name} has no tensor input")
            inputs = args[0]
            if tuple(inputs.shape[:2]) != tuple(self.input_ids.shape):
                raise RuntimeError(
                    f"projection {name} input shape {tuple(inputs.shape[:2])} "
                    f"does not match token mask {tuple(self.input_ids.shape)}"
                )
            real = self.attention_mask.bool()
            masks = {
                "image": real & self.input_ids.eq(self.image_token_id),
                "text": real & ~self.input_ids.eq(self.image_token_id),
            }
            totals = self.totals.setdefault(name, {})
            for modality, mask in masks.items():
                selected = inputs[mask]
                if selected.numel() == 0:
                    raise RuntimeError(f"batch has no {modality} tokens")
                for start in range(0, selected.shape[0], self.chunk_tokens):
                    values = selected[start : start + self.chunk_tokens]
                    teacher = F.linear(values, teacher_weight)
                    w4 = F.linear(values, module.weight)
                    w8 = F.linear(values, w8_weight)
                    totals[f"{modality}_teacher_energy"] = totals.get(
                        f"{modality}_teacher_energy", 0.0
                    ) + float(teacher.float().square().sum().item())
                    totals[f"{modality}_w4_error"] = totals.get(
                        f"{modality}_w4_error", 0.0
                    ) + float((w4 - teacher).float().square().sum().item())
                    totals[f"{modality}_w8_error"] = totals.get(
                        f"{modality}_w8_error", 0.0
                    ) + float((w8 - teacher).float().square().sum().item())
                    totals[f"{modality}_tokens"] = totals.get(
                        f"{modality}_tokens", 0.0
                    ) + float(values.shape[0])
        return capture

    def summaries(self, names: list[str]) -> tuple[dict, dict[str, float]]:
        if set(self.totals) != set(names):
            raise RuntimeError("hooks did not cover the exact requested module slice")
        details: dict[str, dict[str, float]] = {}
        scores: dict[str, float] = {}
        for name in names:
            row = dict(self.totals[name])
            repairs = []
            for modality in ("image", "text"):
                energy = row[f"{modality}_teacher_energy"]
                if energy <= 0:
                    raise RuntimeError(f"non-positive {modality} energy for {name}")
                repair = (
                    row[f"{modality}_w4_error"] - row[f"{modality}_w8_error"]
                ) / energy
                row[f"{modality}_relative_repair"] = finite(
                    repair, f"{name} {modality} repair"
                )
                repairs.append(repair)
            row["modality_balanced_score"] = finite(
                0.5 * repairs[0] + 0.5 * repairs[1], f"{name} MABA score"
            )
            details[name] = row
            scores[name] = row["modality_balanced_score"]
        return details, scores


def load_records(path: Path, limit: int) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = payload["records"] if isinstance(payload, dict) else payload
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("VQA control manifest is empty")
    return rows


def prepare_batch(processor, rows: list[dict]):
    messages = []
    images = []
    try:
        for row in rows:
            with Image.open(DATA / "images" / "train2014" / row["file_name"]) as source:
                image = source.convert("RGB")
                image.load()
            images.append(image)
            messages.append([
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": row["prompt"]},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": str(row["answer"])}
                ]},
            ])
        return processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
        )
    finally:
        for image in images:
            image.close()


def profile(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    frozen = json.loads(args.inventory.read_text())
    if frozen.get("model") != args.model or frozen.get("revision") != args.revision:
        raise ValueError("inventory model/revision mismatch")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, device_map=args.device
    ).eval()
    candidates = inventory(model, model.config)
    live = {row["module_name"]: row["numel"] for row in candidates}
    expected = {row["module_name"]: row["numel"] for row in frozen["candidates"]}
    if live != expected:
        raise ValueError("live inventory differs from frozen inventory")
    lower, upper = module_slice(args.modules, len(candidates))
    selected = candidates[lower:upper]
    names = [row["module_name"] for row in selected]
    modules = dict(model.named_modules())
    pristine = {name: modules[name].weight.detach().clone() for name in names}
    quantization = apply_lfm_rtn(model, 4, 128, expected_inventory=frozen)
    w8 = {}
    weight_details = {}
    for name in names:
        candidate = pristine[name].clone()
        from quant_utils import rtn_quant_tensor_
        rtn_quant_tensor_(candidate, 8, 128)
        w8[name] = candidate
        teacher = pristine[name].float()
        w4_error = float((modules[name].weight.float() - teacher).square().sum().item())
        w8_error = float((candidate.float() - teacher).square().sum().item())
        energy = float(teacher.square().sum().item())
        score = (w4_error - w8_error) / energy
        weight_details[name] = {
            "teacher_weight_energy": energy,
            "w4_weight_error": w4_error,
            "w8_weight_error": w8_error,
            "weight_relative_repair": finite(score, f"{name} weight score"),
        }

    image_token_id = int(model.config.image_token_id)
    accumulator = ReconstructionAccumulator(image_token_id, args.chunk_tokens)
    handles = [
        modules[name].register_forward_pre_hook(
            accumulator.hook(name, pristine[name], w8[name])
        )
        for name in names
    ]
    records = load_records(args.manifest, args.limit)
    start = time.time()
    try:
        for offset in range(0, len(records), args.batch):
            inputs = prepare_batch(processor, records[offset : offset + args.batch])
            moved = {key: value.to(args.device) for key, value in inputs.items()}
            accumulator.set_batch(moved["input_ids"], moved["attention_mask"])
            with torch.inference_mode():
                model.model(**moved, use_cache=False)
            if offset % (args.batch * 8) == 0:
                print(f"{min(offset + args.batch, len(records))}/{len(records)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    maba_details, maba_scores = accumulator.summaries(names)
    payload = {
        "schema_version": 1,
        "model": args.model,
        "revision": args.revision,
        "status": "training_only_control_profile",
        "module_slice": args.modules,
        "profiled_modules": names,
        "manifest": {"path": str(args.manifest.resolve()), "sha256": sha256(args.manifest)},
        "inventory_sha256": sha256(args.inventory),
        "rows": len(records),
        "image_token_id": image_token_id,
        "quantization": quantization,
        "maba": {
            "definition": "0.5 image-token plus 0.5 text-token relative local reconstruction repair",
            "activation_stream": "uniform RTN-W4 student",
            "modality_weights": {"image": 0.5, "text": 0.5},
            "details": maba_details,
            "scores": maba_scores,
        },
        "weight_reconstruction": {
            "definition": "W4-to-W8 Frobenius weight-error repair relative to BF16 weight energy",
            "details": weight_details,
            "scores": {
                name: weight_details[name]["weight_relative_repair"] for name in names
            },
        },
        "seconds": round(time.time() - start, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(args.out)


def merge(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    frozen = json.loads(args.inventory.read_text())
    names = [row["module_name"] for row in frozen["candidates"]]
    slices = [json.loads(path.read_text()) for path in args.slice]
    common = ("model", "revision", "status", "manifest", "inventory_sha256", "rows", "image_token_id")
    for value in slices[1:]:
        if any(value[key] != slices[0][key] for key in common):
            raise ValueError("profile-slice provenance mismatch")
    output = {key: slices[0][key] for key in common}
    output.update({"schema_version": 1, "profiled_modules": names, "merged_slices": len(slices)})
    for section in ("maba", "weight_reconstruction"):
        details = {}
        scores = {}
        for value in slices:
            overlap = set(scores) & set(value[section]["scores"])
            if overlap:
                raise ValueError(f"overlapping {section} slices: {sorted(overlap)}")
            details.update(value[section]["details"])
            scores.update(value[section]["scores"])
        if set(scores) != set(names):
            raise ValueError(f"{section} does not cover the frozen inventory")
        output[section] = {
            key: value for key, value in slices[0][section].items()
            if key not in {"details", "scores"}
        }
        output[section]["details"] = {name: details[name] for name in names}
        output[section]["scores"] = {name: scores[name] for name in names}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(args.out)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    run = commands.add_parser("profile")
    run.add_argument("--model", default=MODEL)
    run.add_argument("--revision", default=REVISION)
    run.add_argument("--inventory", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--modules", default="0:92")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--batch", type=int, default=4)
    run.add_argument("--limit", type=int, default=512)
    run.add_argument("--chunk-tokens", type=int, default=128)
    run.add_argument("--out", type=Path, required=True)
    combine = commands.add_parser("merge")
    combine.add_argument("--inventory", type=Path, required=True)
    combine.add_argument("--slice", type=Path, action="append", required=True)
    combine.add_argument("--out", type=Path, required=True)
    return result


def main() -> None:
    args = parser().parse_args()
    profile(args) if args.command == "profile" else merge(args)


if __name__ == "__main__":
    main()
