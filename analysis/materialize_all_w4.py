"""Materialize the zero-promotion all-W4 baseline from an arbitrary candidate bank.

`code/materialize_gcq_checkpoint.py` validates the bank against the frozen
launch context, so it cannot materialize a diagnostic bank built from different
calibration -- by design. This does the same composition without that check and
without claiming protocol compliance: it installs every projection's W4
candidate (`compose(model, [])`), which is exactly the `all_w4` arm, and keeps
`verify_installs=True` so every installed weight is still re-hashed against the
bank's own `qdq_sha256`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "code"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"--out already exists; refusing overwrite: {args.out}")

    import torch
    import gcq_patches
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from gptq_candidates import GPTQCandidateCache
    from recovery_utils import BASE_MODEL, BASE_REVISION

    cache = GPTQCandidateCache.load(args.candidate_cache, verify_hashes=True)
    gcq_patches.apply_fast_patch_embed()
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map=args.device).eval()
    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)

    cache.validate_model(model)
    installed = cache.compose(model, [], verify_installs=True)
    assert installed == frozenset(), "zero-promotion arm must promote nothing"

    dense = args.out / "dense_qdq_model"
    model.save_pretrained(dense, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(dense)

    manifest = json.loads((Path(args.candidate_cache) / "manifest.json").read_text())
    meta = {
        "arm": "all_w4",
        "promoted_modules": 0,
        "bank": str(args.candidate_cache),
        "bank_manifest_content_sha256": manifest["manifest_content_sha256"],
        "calibration_variant": manifest["provenance"]["calibration"].get(
            "calibration_variant", "frozen_raw_text"),
        "projections_installed_at_w4": len(manifest["candidates"]),
        "protocol_compliant": False,
        "note": "diagnostic materialization; not a frozen-protocol artifact",
    }
    (args.out / "materialization.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
