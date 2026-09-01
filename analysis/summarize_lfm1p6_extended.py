#!/usr/bin/env python3
"""Publish extended LFM-1.6B tables after decoded and reconstruction controls."""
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


def clustered_delta(reference, method, image_by_uid, resamples, seed):
    clusters = defaultdict(list)
    for uid in reference:
        clusters[image_by_uid[uid]].append(
            per_example(method[uid], "rec") - per_example(reference[uid], "rec")
        )
    values = list(clusters.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples)
    for index in range(resamples):
        chosen = rng.integers(0, len(values), len(values))
        boot[index] = np.mean([value for choice in chosen for value in values[choice]])
    observed = float(np.mean([value for cluster in values for value in cluster]))
    return {"delta": observed, "ci95": [float(x) for x in np.quantile(boot, (0.025, 0.975))]}


def clustered_pooled_random_delta(final, randoms, image_by_uid, resamples, seed):
    clusters = defaultdict(list)
    for uid in final:
        random_mean = statistics.mean(per_example(rows[uid], "rec") for rows in randoms)
        clusters[image_by_uid[uid]].append(per_example(final[uid], "rec") - random_mean)
    values = list(clusters.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples)
    for index in range(resamples):
        chosen = rng.integers(0, len(values), len(values))
        boot[index] = np.mean([value for choice in chosen for value in values[choice]])
    observed = float(np.mean([value for cluster in values for value in cluster]))
    return {"delta": observed, "ci95": [float(x) for x in np.quantile(boot, (0.025, 0.975))]}


def fmt_ci(ci) -> str:
    return f"[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("/projectnb/rise-tower/eric1/GCQ/runs/lfm1p6_blackwell"))
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()
    root = args.root
    old = root / "allocation_eval"
    new = root / "remaining_eval"
    subset = read(REPO / "code/subsets/rec_eval_refcoco_val_1k.json")
    baseline_path = root / "lfm1p6_rtn_w4_rec1k_official_blackwell.rec.jsonl"
    baseline = load_jsonl(baseline_path)
    bf16_metric = read(root / "lfm1p6_bf16_rec1k_official_blackwell.rec.metrics.json")
    w4_metric = read(root / "lfm1p6_rtn_w4_rec1k_official_blackwell.rec.metrics.json")
    denominator = bf16_metric["acc_iou_0_5"] - w4_metric["acc_iou_0_5"]
    labels = (
        "gcq_additive_pilot", "gcq_decoded_interaction", "all_attention",
        "vqa_guided", "maba_style", "weight_reconstruction",
    )
    display = {
        "gcq_additive_pilot": "GCQ token-KL additive (primary)",
        "gcq_decoded_interaction": "decoded + interaction rerank",
        "all_attention": "all attention",
        "vqa_guided": "VQA-guided",
        "maba_style": "MABA-style",
        "weight_reconstruction": "weight reconstruction",
    }

    arms = {}
    row_maps = {}
    images = None
    for index, label in enumerate(labels):
        location = new if label in {"gcq_decoded_interaction", "maba_style", "weight_reconstruction"} else old
        tag = f"lfm1p6_{label}_rec1k_official_blackwell"
        metric = read(location / f"{tag}.rec.metrics.json")
        path = location / f"{tag}.rec.jsonl"
        rows = load_jsonl(path)
        current_images = validate_paired_rows(baseline, rows, subset)
        if images is None:
            images = current_images
        paired = clustered_delta(baseline, rows, current_images, args.resamples, args.seed + index)
        if metric["quantization"]["promotion_delta_bytes"] != 31_457_280:
            raise ValueError(f"{label} is not exact-budget matched")
        arms[label] = {
            "rec": metric["acc_iou_0_5"], "mean_giou": metric["mean_giou"],
            "parse_fail": metric["parse_fail"], "paired_vs_w4": paired,
            "recovery_percent": 100 * paired["delta"] / denominator,
        }
        row_maps[label] = rows

    w4_vqa = read(root / "lfm1p6_rtn_w4_vqa5k_blackwell.vqa.metrics.json")
    w4_pope = read(root / "lfm1p6_rtn_w4_pope_blackwell.pope.metrics.json")
    general = {}
    for label in labels:
        location = new if label in {"gcq_decoded_interaction", "maba_style", "weight_reconstruction"} else old
        suffix_vqa = "vqa_blackwell"
        suffix_pope = "pope_blackwell"
        vqa = read(location / f"lfm1p6_{label}_{suffix_vqa}.vqa.metrics.json")
        pope = read(location / f"lfm1p6_{label}_{suffix_pope}.pope.metrics.json")
        dv = vqa["accuracy"] - w4_vqa["accuracy"]
        dp = pope["accuracy"] - w4_pope["accuracy"]
        general[label] = {"vqa": vqa["accuracy"], "vqa_delta": dv,
                          "pope": pope["accuracy"], "pope_delta": dp,
                          "constraint_pass": abs(dv) <= 0.015 and abs(dp) <= 0.015}

    random_maps = []
    random_rec = []
    for seed in range(2026082201, 2026082211):
        tag = f"lfm1p6_random_seed_{seed}_rec1k_official_blackwell"
        random_maps.append(load_jsonl(old / f"{tag}.rec.jsonl"))
        random_rec.append(read(old / f"{tag}.rec.metrics.json")["acc_iou_0_5"])
    primary = row_maps["gcq_additive_pilot"]
    contrasts = {
        f"primary_vs_{label}": clustered_delta(
            row_maps[label], primary, images, args.resamples, args.seed + 100 + index
        ) for index, label in enumerate(labels[1:])
    }
    contrasts["primary_vs_pooled_random"] = clustered_pooled_random_delta(
        primary, random_maps, images, args.resamples, args.seed + 200
    )
    random_summary = {
        "n": 10, "mean_rec": statistics.mean(random_rec),
        "sample_sd_rec": statistics.stdev(random_rec),
        "min_rec": min(random_rec), "max_rec": max(random_rec),
        "mean_recovery_percent": 100 * (statistics.mean(random_rec) - w4_metric["acc_iou_0_5"]) / denominator,
    }
    summary = {
        "model": "LiquidAI/LFM2.5-VL-1.6B",
        "revision": "919fde3d022e3f90a4716006f993938ee8c2eb97",
        "budget": {"added_bytes": 31_457_280, "added_mib": 30.0},
        "recovery_denominator": denominator,
        "headline_primary": "gcq_additive_pilot",
        "decoded_rerank_verdict": "did_not_improve_heldout_REC",
        "arms": arms, "general_capability": general,
        "random_distribution": random_summary, "direct_contrasts": contrasts,
        "bootstrap": {"unit": "image cluster", "resamples": args.resamples, "seed": args.seed},
    }
    summary_path = new / "lfm1p6_extended_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    rows1 = []
    for label, name, bits in (
        ("bf16", "BF16", 16), ("rtn_w8", "RTN W8", 8),
        ("rtn_w4", "RTN W4", 4), ("rtn_w3", "RTN W3", 3),
    ):
        rec = read(root / f"lfm1p6_{label}_rec1k_official_blackwell.rec.metrics.json")
        vqa = read(root / f"lfm1p6_{label}_vqa5k_blackwell.vqa.metrics.json")
        pope = read(root / f"lfm1p6_{label}_pope_blackwell.pope.metrics.json")
        mib = 1_035_993_088 * bits / 8 / 2**20
        rows1.append(f"| {name} | {mib:.2f} | {100*rec['acc_iou_0_5']:.2f} | "
                     f"{rec['mean_giou']:.4f} | {100*rec['parse_fail']:.2f}% | "
                     f"{100*vqa['accuracy']:.2f} | {100*pope['accuracy']:.2f} |")
    primary_arm = arms["gcq_additive_pilot"]
    primary_general = general["gcq_additive_pilot"]
    rows1.append(f"| primary GCQ W4/W8 | 524.00 | {100*primary_arm['rec']:.2f} | "
                 f"{primary_arm['mean_giou']:.4f} | {100*primary_arm['parse_fail']:.2f}% | "
                 f"{100*primary_general['vqa']:.2f} | {100*primary_general['pope']:.2f} |")
    lines = [
        "# LFM2.5-VL-1.6B extended Blackwell result tables", "",
        "## Table 1 — Effect of quantization", "",
        "| Configuration | Nominal decoder MiB | REC@0.5 | mean GIoU | parse fail | VQA | POPE |",
        "|---|---:|---:|---:|---:|---:|---:|", *rows1, "",
        "## Table 2 — General capability at the exact 30 MiB budget", "",
        "| Arm | VQA | delta vs W4 | POPE | delta vs W4 | constraint |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| uniform W4 | {100*w4_vqa['accuracy']:.2f} | +0.00 | {100*w4_pope['accuracy']:.2f} | +0.00 | anchor |",
    ]
    for label in labels:
        row = general[label]
        lines.append(f"| {display[label]} | {100*row['vqa']:.2f} | {100*row['vqa_delta']:+.2f} | "
                     f"{100*row['pope']:.2f} | {100*row['pope_delta']:+.2f} | "
                     f"{'pass' if row['constraint_pass'] else 'FAIL'} |")
    lines.extend([
        "", "## Table 3 — Grounding restoration at the exact 30 MiB budget", "",
        "| Arm | REC@0.5 | gain vs W4 | recovery | paired 95% CI | mean GIoU |",
        "|---|---:|---:|---:|---:|---:|",
        f"| BF16 | {100*bf16_metric['acc_iou_0_5']:.2f} | {100*denominator:+.2f} | 100% ceiling | -- | {bf16_metric['mean_giou']:.4f} |",
        f"| uniform W4 | {100*w4_metric['acc_iou_0_5']:.2f} | +0.00 | 0% anchor | -- | {w4_metric['mean_giou']:.4f} |",
    ])
    for label in labels:
        row = arms[label]
        lines.append(f"| {display[label]} | {100*row['rec']:.2f} | "
                     f"{100*row['paired_vs_w4']['delta']:+.2f} | {row['recovery_percent']:.1f}% | "
                     f"{fmt_ci(row['paired_vs_w4']['ci95'])} | {row['mean_giou']:.4f} |")
    lines.append(f"| random, 10-seed mean | {100*random_summary['mean_rec']:.2f} | "
                 f"{100*(random_summary['mean_rec']-w4_metric['acc_iou_0_5']):+.2f} | "
                 f"{random_summary['mean_recovery_percent']:.1f}% | "
                 f"seed range {100*random_summary['min_rec']:.2f}-{100*random_summary['max_rec']:.2f} REC | -- |")
    lines.extend(["", "## Direct contrasts for primary additive GCQ", "",
                  "| Contrast | REC difference | image-clustered 95% CI |",
                  "|---|---:|---:|"])
    for key, value in contrasts.items():
        lines.append(f"| {key.replace('_', ' ')} | {100*value['delta']:+.2f} | {fmt_ci(value['ci95'])} |")
    out = REPO / "analysis/out/lfm1p6_tables.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
