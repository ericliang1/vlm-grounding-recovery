#!/usr/bin/env python3
"""Validate and summarize the paired LFM grounding/VQA sensitivity maps."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def load_rows(path: Path, expected_probe: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 92:
        raise ValueError(f"{path} has {len(rows)} rows; expected 92")
    names = [row["module_name"] for row in rows]
    if len(set(names)) != 92:
        raise ValueError(f"{path} contains duplicate module names")
    if {row["probe"] for row in rows} != {expected_probe}:
        raise ValueError(f"{path} does not contain only probe={expected_probe}")
    anchors = {round(float(row["kl_uniform_w4"]), 12) for row in rows}
    if len(anchors) != 1:
        raise ValueError(f"{path} has inconsistent W4 anchors")
    for row in rows:
        for key in ("raw_marginal_gain", "gain_per_added_mib"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"{row['module_name']} has non-finite {key}")
    return rows


def compact(row: dict) -> dict:
    return {
        "module_name": row["module_name"],
        "layer": row["layer"],
        "family": row["family"],
        "group": row["group"],
        "numel": row["numel"],
        "promotion_delta_bytes": row["promotion_delta_bytes"],
        "raw_marginal_gain": row["raw_marginal_gain"],
        "gain_per_added_mib": row["gain_per_added_mib"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rec", type=Path, required=True)
    parser.add_argument("--vqa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")

    rec = load_rows(args.rec, "rec")
    vqa = load_rows(args.vqa, "vqa")
    rec_by_name = {row["module_name"]: row for row in rec}
    vqa_by_name = {row["module_name"]: row for row in vqa}
    if set(rec_by_name) != set(vqa_by_name):
        raise ValueError("grounding and VQA maps cover different modules")

    from scipy.stats import spearmanr

    names = sorted(rec_by_name)
    correlation = spearmanr(
        [rec_by_name[name]["raw_marginal_gain"] for name in names],
        [vqa_by_name[name]["raw_marginal_gain"] for name in names],
    )
    rec_raw = sorted(rec, key=lambda row: (-row["raw_marginal_gain"], row["module_name"]))
    vqa_raw = sorted(vqa, key=lambda row: (-row["raw_marginal_gain"], row["module_name"]))
    rec_cost = sorted(rec, key=lambda row: (-row["gain_per_added_mib"], row["module_name"]))
    vqa_cost = sorted(vqa, key=lambda row: (-row["gain_per_added_mib"], row["module_name"]))
    rec_top = rec_raw[:10]
    vqa_top = vqa_raw[:10]
    overlap = sorted({row["module_name"] for row in rec_top} &
                     {row["module_name"] for row in vqa_top})
    rec_families = Counter(row["family"] for row in rec_top)
    rec_groups = Counter(row["group"] for row in rec_top)

    attention = rec_families["attention"]
    kv = rec_groups["attn_k"] + rec_groups["attn_v"]
    conv = rec_families["conv"]
    mlp = rec_families["mlp"]
    prediction = {
        "attention_at_least_6": attention >= 6,
        "k_or_v_at_least_4": kv >= 4,
        "conv_at_most_3": conv <= 3,
        "mlp_at_most_3": mlp <= 3,
    }
    prediction["all_top10_count_predictions_pass"] = all(prediction.values())
    if attention < 4:
        verdict = "attention-specific prediction falsified"
    elif conv >= 5:
        verdict = "token-mixing qualification: convolution dominates"
    elif mlp >= 6:
        verdict = "architecture-specific qualification: MLP dominates"
    elif prediction["all_top10_count_predictions_pass"]:
        verdict = "pre-registered attention-concentration prediction confirmed"
    else:
        verdict = "partial/inconclusive attention concentration"

    result = {
        "schema_version": 1,
        "modules": 92,
        "rec_probe_rows": rec[0]["probe_rows"],
        "vqa_probe_rows": vqa[0]["probe_rows"],
        "rec_target_tokens": rec[0]["target_tokens"],
        "vqa_target_tokens": vqa[0]["target_tokens"],
        "spearman_raw_gain": {
            "rho": float(correlation.statistic),
            "pvalue": float(correlation.pvalue),
        },
        "top10_overlap": len(overlap),
        "top10_overlap_modules": overlap,
        "rec_top10_family_counts": dict(sorted(rec_families.items())),
        "rec_top10_group_counts": dict(sorted(rec_groups.items())),
        "prediction_checks": prediction,
        "prediction_verdict": verdict,
        "rec_top10_raw_gain": [compact(row) for row in rec_top],
        "vqa_top10_raw_gain": [compact(row) for row in vqa_top],
        "rec_top10_per_byte": [compact(row) for row in rec_cost[:10]],
        "vqa_top10_per_byte": [compact(row) for row in vqa_cost[:10]],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "rho": result["spearman_raw_gain"]["rho"],
        "pvalue": result["spearman_raw_gain"]["pvalue"],
        "top10_overlap": result["top10_overlap"],
        "rec_top10_family_counts": result["rec_top10_family_counts"],
        "rec_top10_group_counts": result["rec_top10_group_counts"],
        "verdict": verdict,
        "out": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
