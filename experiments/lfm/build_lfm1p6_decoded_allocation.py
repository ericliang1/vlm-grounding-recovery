#!/usr/bin/env python3
"""Freeze an exact-cost LFM-1.6B allocation from decoded training REC effects."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=31_457_280)
    parser.add_argument(
        "--objective",
        choices=("mean_giou", "acc_iou_0_5", "mean_acc_iou_0_50_0_95"),
        default="mean_giou",
    )
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    baseline_path = args.root / "lfm1p6_decoded_probe_uniform_w4_official.rec.metrics.json"
    baseline = json.loads(baseline_path.read_text())
    probe_hash = baseline["data_manifest"]["sha256"]
    rows = []
    for index in range(92):
        label = f"decoded_single_{index:02d}"
        plan_path = args.plans / f"{label}.json"
        metric_path = args.root / f"lfm1p6_{label}_official.rec.metrics.json"
        plan = json.loads(plan_path.read_text())
        metric = json.loads(metric_path.read_text())
        if metric["n"] != baseline["n"] or metric["data_manifest"]["sha256"] != probe_hash:
            raise ValueError(f"training-probe mismatch for {label}")
        if metric["quantization"]["promoted_modules"] != plan["members"]:
            raise ValueError(f"promotion mismatch for {label}")
        rows.append({
            "candidate_index": index,
            "module_name": plan["members"][0],
            "family": plan["family"],
            "group": plan["group"],
            "layer": plan["layer"],
            "promotion_delta_bytes": int(plan["promotion_delta_bytes"]),
            "rec": metric["acc_iou_0_5"],
            "rec_delta": metric["acc_iou_0_5"] - baseline["acc_iou_0_5"],
            "giou": metric["mean_giou"],
            "giou_delta": metric["mean_giou"] - baseline["mean_giou"],
            "precise_iou": metric["mean_acc_iou_0_50_0_95"],
            "precise_iou_delta": metric["mean_acc_iou_0_50_0_95"]
            - baseline["mean_acc_iou_0_50_0_95"],
            "parse_fail": metric["parse_fail"],
            "plan_sha256": sha256(plan_path),
            "metrics_sha256": sha256(metric_path),
        })
    for row in rows:
        row["objective_delta"] = {
            "mean_giou": row["giou_delta"],
            "acc_iou_0_5": row["rec_delta"],
            "mean_acc_iou_0_50_0_95": row["precise_iou_delta"],
        }[args.objective]

    unit = math.gcd(args.target_bytes, *(row["promotion_delta_bytes"] for row in rows))
    target_units = args.target_bytes // unit
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for row in rows:
        cost = row["promotion_delta_bytes"] // unit
        candidate = row["candidate_index"]
        for prior_cost, (prior_score, prior_members) in list(states.items()):
            new_cost = prior_cost + cost
            if new_cost > target_units:
                continue
            proposal = (prior_score + row["objective_delta"], prior_members + (candidate,))
            current = states.get(new_cost)
            if current is None or proposal[0] > current[0] + 1e-15 or (
                abs(proposal[0] - current[0]) <= 1e-15 and proposal[1] < current[1]
            ):
                states[new_cost] = proposal
    if target_units not in states:
        raise ValueError("no exact-cost decoded allocation exists")
    summed_score, indices = states[target_units]
    by_index = {row["candidate_index"]: row for row in rows}
    selected = [by_index[index] for index in indices]
    actual = sum(row["promotion_delta_bytes"] for row in selected)
    if actual != args.target_bytes:
        raise AssertionError((actual, args.target_bytes))
    payload = {
        "schema_version": 1,
        "label": "gcq_decoded_additive",
        "status": "frozen_from_training_only_decoded_profile_before_heldout_evaluation",
        "definition": f"exact-cost knapsack maximizing summed singleton decoded {args.objective} gain",
        "base_bits": 4,
        "promoted_bits": 8,
        "target_delta_bytes": args.target_bytes,
        "actual_delta_bytes": actual,
        "members": sorted(row["module_name"] for row in selected),
        "member_count": len(selected),
        "objective": args.objective,
        "summed_training_marginal_gain": summed_score,
        "training_probe": baseline["data_manifest"],
        "training_probe_rows": baseline["n"],
        "uniform_w4_training_metrics": {
            key: baseline[key] for key in (
                "acc_iou_0_5", "mean_giou", "mean_acc_iou_0_50_0_95", "parse_fail"
            )
        },
        "selected_rows": selected,
        "top20_by_objective_delta": sorted(
            rows, key=lambda row: (-row["objective_delta"], row["module_name"])
        )[:20],
        "source_hashes": {"baseline_metrics_sha256": sha256(baseline_path)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "out": str(args.out), "members": len(selected), "bytes": actual,
        "summed_training_marginal_gain": summed_score,
    }, indent=2))


if __name__ == "__main__":
    main()
