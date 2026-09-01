#!/usr/bin/env python3
"""Create the three LFM2.5-VL-1.6B workshop tables and REC intervals."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
from bootstrap_rec import load_jsonl, per_example, validate_paired_rows  # noqa: E402


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def rec_metric(root: Path, label: str) -> dict:
    return read(root / f"lfm1p6_{label}_rec1k_official_blackwell.rec.metrics.json")


def clustered_rec_delta(baseline, method, image_by_uid, resamples, seed):
    clusters = defaultdict(list)
    for uid in baseline:
        clusters[image_by_uid[uid]].append(
            per_example(method[uid], "rec") - per_example(baseline[uid], "rec")
        )
    values = list(clusters.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples)
    for index in range(resamples):
        chosen = rng.integers(0, len(values), len(values))
        boot[index] = np.mean([value for cluster in chosen for value in values[cluster]])
    observed = float(np.mean([value for cluster in values for value in cluster]))
    return {"delta": observed, "ci95": [float(x) for x in np.quantile(boot, (0.025, 0.975))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path("/projectnb/rise-tower/eric1/GCQ/runs/lfm1p6_blackwell"),
    )
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260823)
    args = parser.parse_args()
    root = args.root
    allocation_root = root / "allocation_eval"

    bf16 = rec_metric(root, "bf16")
    w4 = rec_metric(root, "rtn_w4")
    denominator = bf16["acc_iou_0_5"] - w4["acc_iou_0_5"]
    if denominator <= 0:
        raise ValueError("BF16-to-W4 REC denominator is not positive")
    baseline_path = root / "lfm1p6_rtn_w4_rec1k_official_blackwell.rec.jsonl"
    baseline = load_jsonl(baseline_path)
    subset = read(REPO / "code/subsets/rec_eval_refcoco_val_1k.json")

    arms = []
    for result_path in sorted(allocation_root.glob("lfm1p6_*_rec1k_official_blackwell.rec.jsonl")):
        label = result_path.name.removeprefix("lfm1p6_").removesuffix(
            "_rec1k_official_blackwell.rec.jsonl"
        )
        method = load_jsonl(result_path)
        images = validate_paired_rows(baseline, method, subset)
        metrics = read(result_path.with_suffix(".metrics.json"))
        paired = clustered_rec_delta(
            baseline, method, images, args.resamples, args.seed + len(arms)
        )
        arms.append({
            "label": label,
            "rec": metrics["acc_iou_0_5"],
            "mean_giou": metrics["mean_giou"],
            "parse_fail": metrics["parse_fail"],
            "promotion_delta_bytes": metrics["quantization"]["promotion_delta_bytes"],
            "paired_vs_w4": paired,
            "recovery_percent": 100 * paired["delta"] / denominator,
        })
    if len(arms) != 13:
        raise ValueError(f"expected 13 allocation arms, found {len(arms)}")
    if {row["promotion_delta_bytes"] for row in arms} != {31_457_280}:
        raise ValueError("allocation arms do not share the exact 30 MiB budget")
    by_label = {row["label"]: row for row in arms}
    random_rows = [row for row in arms if row["label"].startswith("random_seed_")]
    if len(random_rows) != 10:
        raise ValueError("expected ten random controls")

    w4_vqa = read(root / "lfm1p6_rtn_w4_vqa5k_blackwell.vqa.metrics.json")
    w4_pope = read(root / "lfm1p6_rtn_w4_pope_blackwell.pope.metrics.json")
    named_labels = ("gcq_additive_pilot", "all_attention", "vqa_guided")
    general = []
    for label in named_labels:
        vqa = read(allocation_root / f"lfm1p6_{label}_vqa_blackwell.vqa.metrics.json")
        pope = read(allocation_root / f"lfm1p6_{label}_pope_blackwell.pope.metrics.json")
        dv = vqa["accuracy"] - w4_vqa["accuracy"]
        dp = pope["accuracy"] - w4_pope["accuracy"]
        general.append({
            "label": label, "vqa": vqa["accuracy"], "vqa_delta": dv,
            "pope": pope["accuracy"], "pope_delta": dp,
            "constraint_pass": abs(dv) <= 0.015 and abs(dp) <= 0.015,
        })

    random_rec = [row["rec"] for row in random_rows]
    summary = {
        "model": "LiquidAI/LFM2.5-VL-1.6B",
        "revision": "919fde3d022e3f90a4716006f993938ee8c2eb97",
        "budget": {"added_bytes": 31_457_280, "added_mib": 30.0},
        "recovery_denominator": denominator,
        "arms": arms,
        "general_capability": general,
        "random_distribution": {
            "n": 10, "mean_rec": statistics.mean(random_rec),
            "sample_sd_rec": statistics.stdev(random_rec),
            "min_rec": min(random_rec), "max_rec": max(random_rec),
            "mean_recovery_percent": 100 * (statistics.mean(random_rec) - w4["acc_iou_0_5"]) / denominator,
        },
        "bootstrap": {"unit": "image cluster", "resamples": args.resamples, "seed": args.seed},
    }
    (allocation_root / "lfm1p6_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    rows1 = []
    for label, display, bits in (
        ("bf16", "BF16", 16), ("rtn_w8", "RTN W8", 8),
        ("rtn_w4", "RTN W4", 4), ("rtn_w3", "RTN W3", 3),
    ):
        rec = rec_metric(root, label)
        vqa = read(root / f"lfm1p6_{label}_vqa5k_blackwell.vqa.metrics.json")
        pope = read(root / f"lfm1p6_{label}_pope_blackwell.pope.metrics.json")
        mib = 1_035_993_088 * bits / 8 / 2**20
        rows1.append(
            f"| {display} | {mib:.2f} | {100*rec['acc_iou_0_5']:.2f} | {rec['mean_giou']:.4f} | "
            f"{100*rec['parse_fail']:.2f}% | {100*vqa['accuracy']:.2f} | {100*pope['accuracy']:.2f} |"
        )
    gcq_rec = rec_metric(allocation_root, "gcq_additive_pilot")
    gcq_general = next(row for row in general if row["label"] == "gcq_additive_pilot")
    rows1.append(
        f"| GCQ additive W4/W8 | {gcq_rec['quantization']['nominal_code_bytes'] / 2**20:.2f} | "
        f"{100*gcq_rec['acc_iou_0_5']:.2f} | {gcq_rec['mean_giou']:.4f} | "
        f"{100*gcq_rec['parse_fail']:.2f}% | {100*gcq_general['vqa']:.2f} | "
        f"{100*gcq_general['pope']:.2f} |"
    )
    display = {"gcq_additive_pilot": "GCQ additive pilot", "all_attention": "all attention", "vqa_guided": "VQA-guided"}
    lines = [
        "# LFM2.5-VL-1.6B Blackwell result tables", "",
        "## Table 1 — Effect of quantization", "",
        "| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | parse fail | VQA | POPE |",
        "|---|---:|---:|---:|---:|---:|---:|", *rows1, "",
        "## Table 2 — General capability at the exact 30 MiB budget", "",
        "| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| uniform W4 | {100*w4_vqa['accuracy']:.2f} | +0.00 | {100*w4_pope['accuracy']:.2f} | +0.00 | anchor |",
    ]
    for row in general:
        lines.append(
            f"| {display[row['label']]} | {100*row['vqa']:.2f} | {100*row['vqa_delta']:+.2f} | "
            f"{100*row['pope']:.2f} | {100*row['pope_delta']:+.2f} | "
            f"{'pass' if row['constraint_pass'] else 'FAIL'} |"
        )
    lines.extend([
        "", "## Table 3 — Grounding restoration at the exact 30 MiB budget", "",
        "| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI on gain | mean GIoU |",
        "|---|---:|---:|---:|---:|---:|",
        f"| BF16 | {100*bf16['acc_iou_0_5']:.2f} | {100*denominator:+.2f} | 100% ceiling | -- | {bf16['mean_giou']:.4f} |",
        f"| uniform W4 | {100*w4['acc_iou_0_5']:.2f} | +0.00 | 0% anchor | -- | {w4['mean_giou']:.4f} |",
    ])
    for label in named_labels:
        row = by_label[label]
        ci = [100*x for x in row["paired_vs_w4"]["ci95"]]
        lines.append(
            f"| {display[label]} | {100*row['rec']:.2f} | {100*row['paired_vs_w4']['delta']:+.2f} | "
            f"{row['recovery_percent']:.1f}% | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {row['mean_giou']:.4f} |"
        )
    rnd = summary["random_distribution"]
    lines.append(
        f"| random, 10-seed mean | {100*rnd['mean_rec']:.2f} | {100*(rnd['mean_rec']-w4['acc_iou_0_5']):+.2f} | "
        f"{rnd['mean_recovery_percent']:.1f}% | seed range {100*rnd['min_rec']:.2f}-{100*rnd['max_rec']:.2f} REC | -- |"
    )
    out = REPO / "analysis/out/lfm1p6_tables.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
