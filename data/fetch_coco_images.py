"""Download and validate COCO images for any split, derived from filenames.

fetch_recovery_images.py hardcodes the train2014 endpoint. The VQA and POPE
manifests reference val2014, so this variant routes each file to the split
named in its own COCO filename and writes it under images/<split>/. Existing
valid files are left untouched, so reruns are cheap and idempotent.

Usage:
  python fetch_coco_images.py --manifests A.json [B.json ...] [--jsonl C.json]
"""

import argparse
import concurrent.futures
import json
import os
import re
import urllib.request

COCO_BASE = "http://images.cocodataset.org/"
NAME_RE = re.compile(r"^COCO_(train2014|val2014)_\d+\.jpg$")


def names_from_json(path):
    """Collect COCO filenames from a JSON list/dict manifest."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("items", payload) if isinstance(payload, dict) else payload
    if isinstance(rows, dict):
        rows = list(rows.values())
    out = set()
    for row in rows:
        if isinstance(row, dict):
            for key in ("file_name", "image", "image_file"):
                if isinstance(row.get(key), str):
                    out.add(row[key])
                    break
    return out


def names_from_jsonl(path):
    """Collect COCO filenames from a line-delimited manifest (POPE)."""
    out = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("image", "file_name"):
                if isinstance(row.get(key), str):
                    out.add(row[key])
                    break
    return out


def fetch(name, image_root, retries):
    split = NAME_RE.match(name)
    if not split:
        return name, "badname"
    split = split.group(1)
    dest_dir = os.path.join(image_root, split)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return name, "cached"
    url = f"{COCO_BASE}{split}/{name}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                blob = response.read()
            if not blob:
                raise OSError("empty response")
            tmp = dest + ".part"
            with open(tmp, "wb") as out:
                out.write(blob)
            os.replace(tmp, dest)
            return name, "downloaded"
        except Exception:  # noqa: BLE001 - retried, then reported
            if attempt == retries - 1:
                return name, "error"
    return name, "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="*", default=[])
    ap.add_argument("--jsonl", nargs="*", default=[])
    ap.add_argument(
        "--image-root",
        default=os.path.join(os.environ.get("GPR_DATA", "data"), "images"),
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    names = set()
    for path in args.manifests:
        names |= names_from_json(path)
    for path in args.jsonl:
        names |= names_from_jsonl(path)
    if not names:
        raise SystemExit("no image names found in the supplied manifests")

    counts = {"cached": 0, "downloaded": 0, "error": 0, "badname": 0}
    errors = []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch, n, args.image_root, args.retries) for n in sorted(names)]
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, status = future.result()
            counts[status] += 1
            if status in ("error", "badname"):
                errors.append(name)
            if i % 500 == 0 or i == len(names):
                print(f"{i}/{len(names)} " + " ".join(f"{k}={v}" for k, v in counts.items()), flush=True)

    if errors:
        raise SystemExit(f"failed on {len(errors)} images, first: {errors[:5]}")
    print(f"validated {len(names)} unique COCO images under {args.image_root}")


if __name__ == "__main__":
    main()
