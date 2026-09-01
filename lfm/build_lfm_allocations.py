#!/usr/bin/env python3
"""Freeze additive GCQ, VQA, attention, and exact-cost random LFM pilots."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen"))
from allocate_gcq_beam import Candidate
from build_gcq_controls import ExactSubsetCounter, subset_cost


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_profile(path: Path, expected_probe: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 92 or {row["probe"] for row in rows} != {expected_probe}:
        raise ValueError(f"{path} is not a complete {expected_probe} profile")
    return rows


def additive_exact(rows: list[dict], target: int) -> list[str]:
    """Exact-cost 0/1 knapsack maximizing summed raw marginal repair."""
    unit = math.gcd(target, *(int(row["promotion_delta_bytes"]) for row in rows))
    target_units = target // unit
    states: dict[int, tuple[float, tuple[str, ...]]] = {0: (0.0, ())}
    for row in sorted(rows, key=lambda item: item["module_name"]):
        cost = int(row["promotion_delta_bytes"]) // unit
        gain = float(row["raw_marginal_gain"])
        name = row["module_name"]
        for prior_cost, (prior_gain, prior_members) in list(states.items()):
            new_cost = prior_cost + cost
            if new_cost > target_units:
                continue
            proposal = (prior_gain + gain, prior_members + (name,))
            existing = states.get(new_cost)
            if existing is None or proposal[0] > existing[0] + 1e-15 or (
                abs(proposal[0] - existing[0]) <= 1e-15 and proposal[1] < existing[1]
            ):
                states[new_cost] = proposal
    if target_units not in states:
        raise ValueError(f"no exact allocation reaches {target:,} bytes")
    return sorted(states[target_units][1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rec", type=Path, required=True)
    parser.add_argument("--vqa", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-mib", type=int, default=9)
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="freeze only GCQ and VQA-guided plans; skip architecture-specific and random controls",
    )
    parser.add_argument("--random-seeds", nargs="+", type=int,
                        default=list(range(2026082201, 2026082211)))
    args = parser.parse_args()
    target = args.target_mib * 2**20
    rec = load_profile(args.rec, "rec")
    vqa = load_profile(args.vqa, "vqa")
    inventory = json.loads(args.inventory.read_text())
    rows = inventory["candidates"]
    candidates = [
        Candidate(row["module_name"], int(row["promotion_delta_bytes"]))
        for row in rows
    ]
    if len(candidates) != 92:
        raise ValueError("LFM inventory must contain 92 candidates")
    names = {candidate.name for candidate in candidates}
    if names != {row["module_name"] for row in rec} or names != {
        row["module_name"] for row in vqa
    }:
        raise ValueError("inventory and sensitivity maps cover different modules")

    plans: list[tuple[str, list[str], str]] = [
        ("gcq_additive_pilot", additive_exact(rec, target),
         "exact-cost additive knapsack over grounding coordinate-KL repair"),
        ("vqa_guided", additive_exact(vqa, target),
         "exact-cost additive knapsack over VQA answer-token KL repair"),
    ]
    counter = None
    if not args.core_only:
        attention = sorted(row["module_name"] for row in rows if row["family"] == "attention")
        if subset_cost(candidates, attention) != target:
            raise ValueError("all-attention control does not match the requested target")
        plans.append(("all_attention", attention, "all 24 attention projections"))

        counter = ExactSubsetCounter(candidates, target)
        random_rows = []
        for seed in args.random_seeds:
            sample_rank, members = counter.sample(seed)
            random_rows.append((f"random_seed_{seed}", list(members),
                                f"uniform exact-cost subset rank {sample_rank}"))
        plans.extend(random_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    created = []
    source_hashes = {
        "rec_profile_sha256": sha256_file(args.rec),
        "vqa_profile_sha256": sha256_file(args.vqa),
        "inventory_sha256": sha256_file(args.inventory),
    }
    for label, members, definition in plans:
        destination = args.out_dir / f"{label}.json"
        if destination.exists():
            raise SystemExit(f"refusing to overwrite {destination}")
        cost = subset_cost(candidates, members)
        if cost != target:
            raise ValueError(f"{label} costs {cost:,}, expected {target:,}")
        payload = {
            "schema_version": 1,
            "label": label,
            "status": "frozen_additive_pilot",
            "definition": definition,
            "base_bits": 4,
            "promoted_bits": 8,
            "target_delta_bytes": target,
            "actual_delta_bytes": cost,
            "members": sorted(members),
            "member_count": len(members),
            "source_hashes": source_hashes,
        }
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        created.append({"label": label, "members": len(members), "cost": cost,
                        "path": str(destination)})
    print(json.dumps({"target_bytes": target,
                      "support_size": counter.support_size if counter is not None else None,
                      "created": created}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
