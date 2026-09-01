#!/usr/bin/env python3
"""Freeze image-disjoint map/search halves of the LFM decoded REC probe."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260823)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())
    by_image = defaultdict(list)
    for row in rows:
        by_image[str(row["image_id"])].append(row)
    ordered = sorted(
        by_image,
        key=lambda image: hashlib.sha256(f"{args.seed}:{image}".encode()).hexdigest(),
    )
    halves = [[], []]
    for image in ordered:
        target = 0 if len(halves[0]) <= len(halves[1]) else 1
        halves[target].extend(by_image[image])
    image_sets = [{str(row["image_id"]) for row in half} for half in halves]
    if image_sets[0] & image_sets[1] or sum(map(len, halves)) != len(rows):
        raise AssertionError("probe split is not complete and image-disjoint")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = ("map", "search")
    output = []
    for name, half in zip(names, halves):
        path = args.out_dir / f"decoded_{name}.json"
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
        path.write_text(json.dumps(half, indent=2, sort_keys=True) + "\n")
        output.append({"name": name, "path": str(path), "rows": len(half),
                       "images": len({row['image_id'] for row in half}), "sha256": digest(path)})
    metadata = {
        "schema_version": 1,
        "status": "frozen_before_decoded_singleton_profile_completed",
        "seed": args.seed,
        "source": {"path": str(args.manifest.resolve()), "sha256": digest(args.manifest)},
        "image_disjoint": True,
        "splits": output,
    }
    meta_path = args.out_dir / "split_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
