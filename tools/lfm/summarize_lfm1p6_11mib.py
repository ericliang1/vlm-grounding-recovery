#!/usr/bin/env python3
"""Validate and summarize the exact-11-MiB LFM-1.6B replication."""
from __future__ import annotations
import os

import argparse
import json
from pathlib import Path


REVISION = "919fde3d022e3f90a4716006f993938ee8c2eb97"
TARGET_BYTES = 11 * 2**20
EXPECTED_N = {"rec": 1000, "vqa": 5000, "pope": 9000}


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path(os.environ.get("GPR_RUNS", "/projectnb/rise-tower/eric1/GPR/runs")) / "lfm1p6_11mib",
    )
    parser.add_argument("--hardware", default="l40s")
    args = parser.parse_args()
    evaluation = args.base / f"{args.hardware}_evaluation"
    source = args.base / f"{args.hardware}_anchors"

    anchors = {
        "bf16_rec": load(source / f"lfm1p6_bf16_rec1k_official_{args.hardware}.rec.metrics.json"),
        "w4_rec": load(source / f"lfm1p6_uniform_w4_rec1k_official_{args.hardware}.rec.metrics.json"),
        "w4_vqa": load(source / f"lfm1p6_uniform_w4_vqa_{args.hardware}.vqa.metrics.json"),
        "w4_pope": load(source / f"lfm1p6_uniform_w4_pope_{args.hardware}.pope.metrics.json"),
    }
    bf16_rec = 100 * float(anchors["bf16_rec"]["acc_iou_0_5"])
    w4_rec = 100 * float(anchors["w4_rec"]["acc_iou_0_5"])
    denominator = bf16_rec - w4_rec
    if denominator <= 0:
        raise ValueError("BF16-to-W4 recovery denominator must be positive")

    arms = {
        "GPR": (
            args.base / "allocations/gpr_additive_pilot.json",
            "lfm1p6_11mib_gpr",
        ),
        "VQA-guided": (
            args.base / "allocations/vqa_guided.json",
            "lfm1p6_11mib_vqa_guided",
        ),
        "MABA-style": (
            args.base / "reconstruction_controls/maba_style.json",
            "lfm1p6_11mib_maba_style",
        ),
    }

    rows = []
    for label, (plan_path, stem) in arms.items():
        plan = load(plan_path)
        if plan.get("actual_delta_bytes") != TARGET_BYTES:
            raise ValueError(f"{label}: plan is not exactly 11 MiB")
        metrics = {
            "rec": load(evaluation / f"{stem}_rec1k_official_{args.hardware}.rec.metrics.json"),
            "vqa": load(evaluation / f"{stem}_vqa_{args.hardware}.vqa.metrics.json"),
            "pope": load(evaluation / f"{stem}_pope_{args.hardware}.pope.metrics.json"),
        }
        for task, metric in metrics.items():
            if metric.get("revision") != REVISION:
                raise ValueError(f"{label}/{task}: wrong model revision")
            if metric.get("n") != EXPECTED_N[task]:
                raise ValueError(f"{label}/{task}: incomplete evaluation")
            quant = metric.get("quantization", {})
            if quant.get("promotion_delta_bytes") != TARGET_BYTES:
                raise ValueError(f"{label}/{task}: wrong promotion cost")
            if quant.get("promoted_modules") != sorted(plan["members"]):
                raise ValueError(f"{label}/{task}: promoted members differ from frozen plan")

        rec = 100 * float(metrics["rec"]["acc_iou_0_5"])
        gain = rec - w4_rec
        rows.append(
            {
                "arm": label,
                "added_mib": TARGET_BYTES / 2**20,
                "member_count": int(plan["member_count"]),
                "rec_at_0_5": rec,
                "gain_vs_w4": gain,
                "recovery_percent": 100 * gain / denominator,
                "mean_giou": float(metrics["rec"]["mean_giou"]),
                "parse_fail_percent": 100 * float(metrics["rec"]["parse_fail"]),
                "vqa": 100 * float(metrics["vqa"]["accuracy"]),
                "vqa_delta_vs_w4": 100
                * (float(metrics["vqa"]["accuracy"]) - float(anchors["w4_vqa"]["accuracy"])),
                "pope": 100 * float(metrics["pope"]["accuracy"]),
                "pope_delta_vs_w4": 100
                * (float(metrics["pope"]["accuracy"]) - float(anchors["w4_pope"]["accuracy"])),
            }
        )

    summary = {
        "budget": {"bytes": TARGET_BYTES, "mib": TARGET_BYTES / 2**20},
        "anchors": {
            "bf16_rec_at_0_5": bf16_rec,
            "w4_rec_at_0_5": w4_rec,
            "w4_vqa": 100 * float(anchors["w4_vqa"]["accuracy"]),
            "w4_pope": 100 * float(anchors["w4_pope"]["accuracy"]),
        },
        "arms": rows,
    }
    destination = args.base / f"summary_{args.hardware}.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
