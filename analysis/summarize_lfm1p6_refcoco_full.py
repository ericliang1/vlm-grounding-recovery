#!/usr/bin/env python3
"""Summarize full RefCOCO testA/testB LFM recovery with paired intervals."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def jsonl(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {str(row["uid"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate UIDs in {path}")
    return result


def paired_ci(w4, gcq, image_by_uid, resamples, seed):
    clusters = defaultdict(list)
    for uid in w4:
        clusters[image_by_uid[uid]].append(float(gcq[uid]["hit"]) - float(w4[uid]["hit"]))
    values = list(clusters.values())
    observed = np.mean([value for cluster in values for value in cluster])
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples)
    for index in range(resamples):
        chosen = rng.integers(0, len(values), len(values))
        boot[index] = np.mean([value for choice in chosen for value in values[choice]])
    return float(observed), [float(x) for x in np.quantile(boot, (0.025, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("/projectnb/rise-tower/eric1/GCQ/runs/lfm1p6_blackwell/transfer_refcoco"))
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260825)
    args = parser.parse_args()
    rows = []
    for offset, split in enumerate(("testA", "testB")):
        manifest = read(REPO / f"code/subsets/rec_{split}_full.json")
        images = {str(row["uid"]): str(row["image_id"]) for row in manifest}
        metrics = {}
        outputs = {}
        for label in ("bf16", "rtn_w4", "gcq_additive"):
            tag = f"lfm1p6_{label}_{split}_official_blackwell"
            metrics[label] = read(args.root / f"{tag}.rec.metrics.json")
            outputs[label] = jsonl(args.root / f"{tag}.rec.jsonl")
            if set(outputs[label]) != set(images):
                raise ValueError(f"UID mismatch for {split}/{label}")
        delta, ci = paired_ci(
            outputs["rtn_w4"], outputs["gcq_additive"], images,
            args.resamples, args.seed + offset,
        )
        denominator = metrics["bf16"]["acc_iou_0_5"] - metrics["rtn_w4"]["acc_iou_0_5"]
        rows.append({
            "split": split, "n": len(manifest),
            "bf16": metrics["bf16"]["acc_iou_0_5"],
            "w4": metrics["rtn_w4"]["acc_iou_0_5"],
            "gcq": metrics["gcq_additive"]["acc_iou_0_5"],
            "gain": delta, "ci95": ci,
            "recovery_percent": 100 * delta / denominator if denominator > 0 else None,
            "bf16_giou": metrics["bf16"]["mean_giou"],
            "w4_giou": metrics["rtn_w4"]["mean_giou"],
            "gcq_giou": metrics["gcq_additive"]["mean_giou"],
        })
    summary = {"model": "LiquidAI/LFM2.5-VL-1.6B", "rows": rows,
               "bootstrap": {"unit": "image cluster", "resamples": args.resamples, "seed": args.seed}}
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# LFM2.5-VL-1.6B full RefCOCO transfer", "",
             "| Split | n | BF16 REC | W4 REC | GCQ REC | gain | recovery | paired 95% CI | BF16/W4/GCQ GIoU |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        ci = row["ci95"]
        lines.append(f"| {row['split']} | {row['n']} | {100*row['bf16']:.2f} | {100*row['w4']:.2f} | "
                     f"{100*row['gcq']:.2f} | {100*row['gain']:+.2f} | {row['recovery_percent']:.1f}% | "
                     f"[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] | "
                     f"{row['bf16_giou']:.4f}/{row['w4_giou']:.4f}/{row['gcq_giou']:.4f} |")
    out = REPO / "analysis/out/lfm1p6_refcoco_full.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
