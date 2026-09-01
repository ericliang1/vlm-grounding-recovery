#!/usr/bin/env python3
"""Build diverse exact-cost LFM allocations from the decoded map split.

The 256-row image-disjoint map half supplies singleton marginal effects. We
solve exact-cost knapsacks for GIoU, REC, precise IoU and fixed clustered
bootstrap variants. Combined configurations are deliberately not selected here;
they are evaluated on the disjoint search half by the next stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


THRESHOLDS = tuple(0.50 + 0.05 * index for index in range(10))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {str(row["uid"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate UIDs in {path}")
    return result


def score(row: dict, metric: str) -> float:
    if metric == "mean_giou":
        return float(row["giou"])
    if metric == "acc_iou_0_5":
        return float(bool(row["hit"]))
    iou = float(row["iou"])
    return sum(iou >= threshold for threshold in THRESHOLDS) / len(THRESHOLDS)


def exact_knapsack(rows: list[dict], values: dict[str, float], target: int) -> list[str]:
    unit = math.gcd(target, *(row["promotion_delta_bytes"] for row in rows))
    target_units = target // unit
    states: dict[int, tuple[float, tuple[str, ...]]] = {0: (0.0, ())}
    for row in sorted(rows, key=lambda value: value["module_name"]):
        name = row["module_name"]
        cost = row["promotion_delta_bytes"] // unit
        for prior_cost, (prior_score, prior_names) in list(states.items()):
            new_cost = prior_cost + cost
            if new_cost > target_units:
                continue
            proposal = (prior_score + values[name], prior_names + (name,))
            current = states.get(new_cost)
            if current is None or proposal[0] > current[0] + 1e-15 or (
                abs(proposal[0] - current[0]) <= 1e-15 and proposal[1] < current[1]
            ):
                states[new_cost] = proposal
    if target_units not in states:
        raise ValueError("no exact-cost decoded-search allocation exists")
    return sorted(states[target_units][1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--map-manifest", type=Path, required=True)
    parser.add_argument("--seed-plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=31_457_280)
    parser.add_argument("--bootstrap-seeds", type=int, nargs="+",
                        default=list(range(2026082301, 2026082321)))
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {args.out_dir}")
    map_rows = json.loads(args.map_manifest.read_text())
    uids = [str(row["uid"]) for row in map_rows]
    if len(uids) != len(set(uids)):
        raise ValueError("map split contains duplicate UIDs")
    image_by_uid = {str(row["uid"]): str(row["image_id"]) for row in map_rows}
    baseline_path = args.root / "lfm1p6_decoded_probe_uniform_w4_official.rec.jsonl"
    baseline_all = load_jsonl(baseline_path)
    baseline = {uid: baseline_all[uid] for uid in uids}
    modules = []
    outputs = {}
    for index in range(92):
        plan_path = args.plans / f"decoded_single_{index:02d}.json"
        plan = json.loads(plan_path.read_text())
        name = plan["members"][0]
        modules.append({
            "module_name": name,
            "promotion_delta_bytes": int(plan["promotion_delta_bytes"]),
            "candidate_index": index,
        })
        path = args.root / f"lfm1p6_decoded_single_{index:02d}_official.rec.jsonl"
        all_rows = load_jsonl(path)
        outputs[name] = {uid: all_rows[uid] for uid in uids}

    proposals: list[tuple[str, list[str], dict]] = []
    for metric in ("mean_giou", "acc_iou_0_5", "mean_acc_iou_0_50_0_95"):
        values = {
            row["module_name"]: sum(
                score(outputs[row["module_name"]][uid], metric) - score(baseline[uid], metric)
                for uid in uids
            ) / len(uids)
            for row in modules
        }
        proposals.append((metric, exact_knapsack(modules, values, args.target_bytes), {
            "kind": "full_map_mean", "metric": metric,
        }))

    clusters = defaultdict(list)
    for uid in uids:
        clusters[image_by_uid[uid]].append(uid)
    image_ids = sorted(clusters)
    for seed in args.bootstrap_seeds:
        rng = np.random.default_rng(seed)
        sampled_images = [image_ids[index] for index in rng.integers(0, len(image_ids), len(image_ids))]
        sampled_uids = [uid for image in sampled_images for uid in clusters[image]]
        values = {
            row["module_name"]: sum(
                score(outputs[row["module_name"]][uid], "mean_giou")
                - score(baseline[uid], "mean_giou")
                for uid in sampled_uids
            ) / len(sampled_uids)
            for row in modules
        }
        proposals.append((f"giou_bootstrap_{seed}", exact_knapsack(
            modules, values, args.target_bytes
        ), {"kind": "image_cluster_bootstrap", "metric": "mean_giou", "seed": seed}))

    seed = json.loads(args.seed_plan.read_text())
    if int(seed["actual_delta_bytes"]) != args.target_bytes:
        raise ValueError("seed plan has the wrong exact cost")
    proposals.append(("token_kl_seed", sorted(seed["members"]), {
        "kind": "preexisting_training_token_kl_seed", "source_sha256": sha256(args.seed_plan),
    }))
    cost_by_name = {row["module_name"]: row["promotion_delta_bytes"] for row in modules}
    unique = {}
    for label, members, provenance in proposals:
        key = tuple(sorted(members))
        if sum(cost_by_name[name] for name in key) != args.target_bytes:
            raise ValueError(f"candidate {label} has wrong cost")
        unique.setdefault(key, {"sources": []})["sources"].append({"label": label, **provenance})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    catalog = []
    for index, (members, provenance) in enumerate(unique.items()):
        label = f"decoded_search_{index:02d}"
        path = args.out_dir / f"{label}.json"
        payload = {
            "schema_version": 1,
            "label": label,
            "status": "frozen_before_combined_configuration_decoding",
            "definition": "exact-cost decoded-map candidate for disjoint combined-configuration reranking",
            "base_bits": 4,
            "promoted_bits": 8,
            "target_delta_bytes": args.target_bytes,
            "actual_delta_bytes": args.target_bytes,
            "members": list(members),
            "member_count": len(members),
            "proposal_sources": provenance["sources"],
            "source_hashes": {
                "map_manifest_sha256": sha256(args.map_manifest),
                "uniform_w4_jsonl_sha256": sha256(baseline_path),
            },
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        catalog.append({"label": label, "path": str(path), "sha256": sha256(path),
                        "members": len(members), "sources": provenance["sources"]})
    catalog_path = args.out_dir / "catalog.json"
    catalog_path.write_text(json.dumps({
        "schema_version": 1,
        "status": "frozen_before_combined_configuration_decoding",
        "map_manifest": {"path": str(args.map_manifest.resolve()), "sha256": sha256(args.map_manifest)},
        "target_delta_bytes": args.target_bytes,
        "candidate_count": len(catalog),
        "candidates": catalog,
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"candidate_count": len(catalog), "catalog": str(catalog_path)}, indent=2))


if __name__ == "__main__":
    main()
