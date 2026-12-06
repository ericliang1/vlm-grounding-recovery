#!/usr/bin/env python3
"""Freeze the best combined LFM decoded allocation on the disjoint search split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--search-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    catalog = json.loads(args.catalog.read_text())
    expected_manifest_hash = sha256(args.search_manifest)
    rows = []
    for candidate in catalog["candidates"]:
        label = candidate["label"]
        plan_path = Path(candidate["path"])
        plan = json.loads(plan_path.read_text())
        metric_path = args.results / f"lfm1p6_{label}_search.rec.metrics.json"
        metric = json.loads(metric_path.read_text())
        if metric["data_manifest"]["sha256"] != expected_manifest_hash:
            raise ValueError(f"search-manifest mismatch for {label}")
        if metric["quantization"]["promoted_modules"] != plan["members"]:
            raise ValueError(f"promotion mismatch for {label}")
        rows.append({
            "label": label,
            "plan_path": str(plan_path.resolve()),
            "plan_sha256": sha256(plan_path),
            "metrics_path": str(metric_path.resolve()),
            "metrics_sha256": sha256(metric_path),
            "rec": metric["acc_iou_0_5"],
            "mean_giou": metric["mean_giou"],
            "precise_iou": metric["mean_acc_iou_0_50_0_95"],
            "parse_fail": metric["parse_fail"],
            "members": plan["members"],
            "actual_delta_bytes": plan["actual_delta_bytes"],
        })
    if len(rows) != catalog["candidate_count"]:
        raise ValueError("combined-search result count mismatch")
    ranked = sorted(rows, key=lambda row: (
        -row["mean_giou"], row["parse_fail"], -row["precise_iou"], -row["rec"], row["label"]
    ))
    winner = ranked[0]
    payload = {
        "schema_version": 1,
        "label": "gpr_decoded_interaction",
        "status": "frozen_after_training_only_image_disjoint_decoded_reranking_before_heldout_evaluation",
        "definition": "best combined exact-cost configuration by mean GIoU on the disjoint decoded search split",
        "base_bits": 4,
        "promoted_bits": 8,
        "target_delta_bytes": catalog["target_delta_bytes"],
        "actual_delta_bytes": winner["actual_delta_bytes"],
        "members": winner["members"],
        "member_count": len(winner["members"]),
        "selected_candidate": winner,
        "training_search_ranking": [
            {key: row[key] for key in (
                "label", "rec", "mean_giou", "precise_iou", "parse_fail", "plan_sha256"
            )} for row in ranked
        ],
        "source_hashes": {
            "catalog_sha256": sha256(args.catalog),
            "search_manifest_sha256": expected_manifest_hash,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "out": str(args.out), "selected": winner["label"],
        "training_search_rec": winner["rec"], "training_search_giou": winner["mean_giou"],
        "members": len(winner["members"]), "bytes": winner["actual_delta_bytes"],
    }, indent=2))


if __name__ == "__main__":
    main()
