#!/usr/bin/env python3
"""Freeze exact-cost LFM-1.6B MABA and reconstruction control allocations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_knapsack(rows: list[dict], scores: dict[str, float], target: int) -> list[str]:
    unit = math.gcd(target, *(int(row["promotion_delta_bytes"]) for row in rows))
    target_units = target // unit
    states: dict[int, tuple[float, tuple[str, ...]]] = {0: (0.0, ())}
    for row in sorted(rows, key=lambda value: value["module_name"]):
        name = row["module_name"]
        if name not in scores:
            raise ValueError(f"missing score for {name}")
        cost = int(row["promotion_delta_bytes"]) // unit
        gain = float(scores[name])
        for prior_cost, (prior_gain, prior_names) in list(states.items()):
            new_cost = prior_cost + cost
            if new_cost > target_units:
                continue
            proposal = (prior_gain + gain, prior_names + (name,))
            current = states.get(new_cost)
            if current is None or proposal[0] > current[0] + 1e-15 or (
                abs(proposal[0] - current[0]) <= 1e-15 and proposal[1] < current[1]
            ):
                states[new_cost] = proposal
    if target_units not in states:
        raise ValueError(f"no subset reaches exactly {target:,} bytes")
    return sorted(states[target_units][1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=31_457_280)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    inventory = json.loads(args.inventory.read_text())
    rows = inventory["candidates"]
    names = {row["module_name"] for row in rows}
    if set(profile["profiled_modules"]) != names:
        raise ValueError("profile and inventory cover different modules")
    definitions = {
        "maba_style": (
            profile["maba"]["scores"],
            "exact-cost additive knapsack over 0.5 image plus 0.5 text local-reconstruction repair",
        ),
        "weight_reconstruction": (
            profile["weight_reconstruction"]["scores"],
            "exact-cost additive knapsack over W4-to-W8 relative weight-reconstruction repair",
        ),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for label, (scores, definition) in definitions.items():
        path = args.out_dir / f"{label}.json"
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
        members = exact_knapsack(rows, scores, args.target_bytes)
        cost_by_name = {
            row["module_name"]: int(row["promotion_delta_bytes"]) for row in rows
        }
        actual = sum(cost_by_name[name] for name in members)
        if actual != args.target_bytes:
            raise AssertionError((label, actual, args.target_bytes))
        payload = {
            "schema_version": 1,
            "label": label,
            "status": "frozen_from_training_only_control_profile_before_heldout_evaluation",
            "definition": definition,
            "base_bits": 4,
            "promoted_bits": 8,
            "target_delta_bytes": args.target_bytes,
            "actual_delta_bytes": actual,
            "members": members,
            "member_count": len(members),
            "source_hashes": {
                "profile_sha256": sha256(args.profile),
                "inventory_sha256": sha256(args.inventory),
            },
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        result.append({"label": label, "members": len(members), "bytes": actual})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
