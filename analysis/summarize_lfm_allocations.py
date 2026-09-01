#!/usr/bin/env python3
"""Summarize exact-cost LFM results and write the three workshop tables."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from bootstrap_rec import load_jsonl, per_example, validate_paired_rows  # noqa: E402


def metric_file(result_file: Path) -> Path:
    return result_file.with_suffix(".metrics.json")


def clustered_delta(
    baseline: dict, method: dict, image_by_uid: dict, metric: str,
    resamples: int, seed: int,
) -> dict:
    clusters: dict[object, list[float]] = defaultdict(list)
    for uid in baseline:
        clusters[image_by_uid[uid]].append(
            per_example(method[uid], metric) - per_example(baseline[uid], metric)
        )
    values = list(clusters.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples, dtype=np.float64)
    for sample in range(resamples):
        chosen = rng.integers(0, len(values), size=len(values))
        boot[sample] = np.mean([x for index in chosen for x in values[index]])
    observed = float(np.mean([x for cluster in values for x in cluster]))
    return {
        "delta": observed,
        "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path("/projectnb/rise-tower/eric1/GCQ/runs/lfm_blackwell"),
    )
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()

    baseline_file = args.root / "lfm_rtn_w4_rec1k_blackwell.rec.jsonl"
    bf16_metrics = json.loads(metric_file(args.root / "lfm_bf16_rec1k_blackwell.rec.jsonl").read_text())
    w4_metrics = json.loads(metric_file(baseline_file).read_text())
    denominator = bf16_metrics["acc_iou_0_5"] - w4_metrics["acc_iou_0_5"]
    if denominator <= 0:
        raise ValueError("BF16-to-W4 REC denominator must be positive")

    subset = json.loads((ROOT / "code/subsets/rec_eval_refcoco_val_1k.json").read_text())
    baseline = load_jsonl(baseline_file)
    arms = []
    for result_file in sorted((args.root / "allocation_eval").glob("*.rec.jsonl")):
        label = result_file.name.removeprefix("lfm_").removesuffix("_rec1k_blackwell.rec.jsonl")
        method = load_jsonl(result_file)
        image_by_uid = validate_paired_rows(baseline, method, subset)
        metrics = json.loads(metric_file(result_file).read_text())
        intervals = {
            metric: clustered_delta(
                baseline, method, image_by_uid, metric, args.resamples,
                args.seed + index,
            )
            for index, metric in enumerate(("rec", "giou", "precise_iou"))
        }
        arms.append({
            "label": label,
            "acc_iou_0_5": metrics["acc_iou_0_5"],
            "mean_giou": metrics["mean_giou"],
            "mean_acc_iou_0_50_0_95": metrics["mean_acc_iou_0_50_0_95"],
            "parse_fail": metrics["parse_fail"],
            "promotion_delta_bytes": metrics["quantization"]["promotion_delta_bytes"],
            "recovery_percent": 100.0 * intervals["rec"]["delta"] / denominator,
            "paired_vs_w4": intervals,
        })

    byte_counts = {arm["promotion_delta_bytes"] for arm in arms}
    if byte_counts != {9_437_184}:
        raise ValueError(f"allocation arms are not exact-cost matched: {byte_counts}")
    random_acc = [arm["acc_iou_0_5"] for arm in arms if arm["label"].startswith("random_seed_")]
    if len(random_acc) != 10:
        raise ValueError(f"expected ten random controls, found {len(random_acc)}")
    summary = {
        "baseline": {
            "bf16_rec": bf16_metrics["acc_iou_0_5"],
            "uniform_w4_rec": w4_metrics["acc_iou_0_5"],
            "recovery_denominator": denominator,
        },
        "budget": {"promotion_delta_bytes": 9_437_184, "mib": 9.0},
        "bootstrap": {
            "unit": "image cluster", "resamples": args.resamples, "seed": args.seed,
        },
        "arms": arms,
        "random_distribution": {
            "n": len(random_acc),
            "mean_rec": statistics.mean(random_acc),
            "sample_sd_rec": statistics.stdev(random_acc),
            "min_rec": min(random_acc),
            "max_rec": max(random_acc),
            "mean_recovery_percent": 100.0 * (
                statistics.mean(random_acc) - w4_metrics["acc_iou_0_5"]
            ) / denominator,
        },
    }

    constraint_labels = ("gcq_additive_pilot", "all_attention", "vqa_guided")
    constraint_rows = []
    w4_vqa = json.loads((args.root / "lfm_rtn_w4_vqa5k_blackwell.vqa.metrics.json").read_text())
    w4_pope = json.loads((args.root / "lfm_rtn_w4_pope_blackwell.pope.metrics.json").read_text())
    for label in constraint_labels:
        vqa_path = args.root / "allocation_eval" / f"lfm_{label}_vqa_blackwell.vqa.metrics.json"
        pope_path = args.root / "allocation_eval" / f"lfm_{label}_pope_blackwell.pope.metrics.json"
        if not vqa_path.exists() or not pope_path.exists():
            continue
        vqa = json.loads(vqa_path.read_text())
        pope = json.loads(pope_path.read_text())
        vqa_delta = vqa["accuracy"] - w4_vqa["accuracy"]
        pope_delta = pope["accuracy"] - w4_pope["accuracy"]
        constraint_rows.append({
            "label": label,
            "vqa": vqa["accuracy"],
            "vqa_delta_vs_w4": vqa_delta,
            "pope": pope["accuracy"],
            "pope_delta_vs_w4": pope_delta,
            "within_1_5_point_constraint": abs(vqa_delta) <= 0.015 and abs(pope_delta) <= 0.015,
        })
    summary["general_capability"] = {
        "constraint_absolute_points": 1.5,
        "uniform_w4": {"vqa": w4_vqa["accuracy"], "pope": w4_pope["accuracy"]},
        "arms": constraint_rows,
    }

    out = args.out or args.root / "allocation_eval/lfm_allocation_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    markdown_out = args.markdown_out or ROOT / "analysis/out/lfm_tables.md"
    named = {arm["label"]: arm for arm in arms}
    quant_rows = []
    for label, stem, bits in (
        ("BF16", "lfm_bf16", 16),
        ("RTN W8", "lfm_rtn_w8", 8),
        ("RTN W4", "lfm_rtn_w4", 4),
        ("RTN W3", "lfm_rtn_w3", 3),
    ):
        rec = json.loads((args.root / f"{stem}_rec1k_blackwell.rec.metrics.json").read_text())
        vqa = json.loads((args.root / f"{stem}_vqa5k_blackwell.vqa.metrics.json").read_text())
        pope = json.loads((args.root / f"{stem}_pope_blackwell.pope.metrics.json").read_text())
        code_bytes = 287_309_824 * bits / 8
        quant_rows.append(
            f"| {label} | {code_bytes / 2**20:.2f} | {100*rec['acc_iou_0_5']:.2f} | "
            f"{rec['mean_giou']:.4f} | {100*rec['parse_fail']:.2f}% | "
            f"{100*vqa['accuracy']:.2f} | {100*pope['accuracy']:.2f} |"
        )
    if len(constraint_rows) == len(constraint_labels):
        gcq_rec = named["gcq_additive_pilot"]
        gcq_general = next(row for row in constraint_rows if row["label"] == "gcq_additive_pilot")
        quant_rows.append(
            f"| GCQ W4/W8 additive pilot | {153_092_096 / 2**20:.2f} | "
            f"{100*gcq_rec['acc_iou_0_5']:.2f} | {gcq_rec['mean_giou']:.4f} | "
            f"{100*gcq_rec['parse_fail']:.2f}% | {100*gcq_general['vqa']:.2f} | "
            f"{100*gcq_general['pope']:.2f} |"
        )

    lines = [
        "# LFM2.5-VL-450M Blackwell result tables",
        "",
        "All scores use the frozen LFM evaluator. Decoder payload is nominal packed weight code only; "
        "runtime QDQ memory is not a deployment-memory measurement.",
        "",
        "## Table 1 — Effect of quantization",
        "",
        "| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | REC parse fail | VQA | POPE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *quant_rows,
        "",
        "## Table 2 — General capability at the exact 9 MiB restoration budget",
        "",
        "| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| uniform W4 | {100*w4_vqa['accuracy']:.2f} | +0.00 | {100*w4_pope['accuracy']:.2f} | +0.00 | anchor |",
    ]
    display = {
        "gcq_additive_pilot": "GCQ additive pilot",
        "all_attention": "all attention",
        "vqa_guided": "VQA-guided",
    }
    for row in constraint_rows:
        lines.append(
            f"| {display[row['label']]} | {100*row['vqa']:.2f} | {100*row['vqa_delta_vs_w4']:+.2f} | "
            f"{100*row['pope']:.2f} | {100*row['pope_delta_vs_w4']:+.2f} | "
            f"{'pass' if row['within_1_5_point_constraint'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## Table 3 — Grounding restoration at the exact 9 MiB budget",
        "",
        "| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI on gain | mean GIoU |",
        "|---|---:|---:|---:|---:|---:|",
        f"| BF16 | {100*bf16_metrics['acc_iou_0_5']:.2f} | +3.00 | 100.0% ceiling | -- | {bf16_metrics['mean_giou']:.4f} |",
        f"| uniform W4 | {100*w4_metrics['acc_iou_0_5']:.2f} | +0.00 | 0.0% anchor | -- | {w4_metrics['mean_giou']:.4f} |",
    ])
    for label in constraint_labels:
        arm = named[label]
        delta = 100 * arm["paired_vs_w4"]["rec"]["delta"]
        ci = [100 * x for x in arm["paired_vs_w4"]["rec"]["ci95"]]
        lines.append(
            f"| {display[label]} | {100*arm['acc_iou_0_5']:.2f} | {delta:+.2f} | "
            f"{arm['recovery_percent']:.1f}% | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {arm['mean_giou']:.4f} |"
        )
    random = summary["random_distribution"]
    lines.append(
        f"| random, 10-seed mean | {100*random['mean_rec']:.2f} | "
        f"{100*(random['mean_rec']-w4_metrics['acc_iou_0_5']):+.2f} | "
        f"{random['mean_recovery_percent']:.1f}% | seed range "
        f"{100*random['min_rec']:.2f}-{100*random['max_rec']:.2f} REC | -- |"
    )
    markdown_out.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
