#!/usr/bin/env python3
"""Freeze one-module W8 interventions for decoded LFM REC profiling."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.inventory.read_text())
    candidates = payload.get("candidates", [])
    if len(candidates) != 92:
        raise ValueError(f"expected 92 candidates, found {len(candidates)}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "inventory_sha256": sha256(args.inventory),
        "training_probe_sha256": sha256(args.manifest),
    }
    for index, row in enumerate(candidates):
        plan = {
            "schema_version": 1,
            "label": f"decoded_single_{index:02d}",
            "status": "frozen_before_decoded_profiling",
            "candidate_index": index,
            "base_bits": 4,
            "promoted_bits": 8,
            "members": [row["module_name"]],
            "promotion_delta_bytes": int(row["promotion_delta_bytes"]),
            "family": row["family"],
            "group": row["group"],
            "layer": int(row["layer"]),
            "source_hashes": provenance,
        }
        (args.out_dir / f"decoded_single_{index:02d}.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n"
        )
    print(json.dumps({"plans": len(candidates), "out_dir": str(args.out_dir)}, indent=2))


if __name__ == "__main__":
    main()
