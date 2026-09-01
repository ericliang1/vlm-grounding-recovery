"""Chat-templated GPTQ calibration manifest -- the single-variable A/B against the frozen one.

The frozen manifest (`gptq_calibration_128x512.json`) tokenizes raw WikiText with
no chat template, so the captured Hessians describe plain-text continuation. The
v1 implementation that produced 84.5/85.4 REC at ~0% parse failure instead wraps
each ~1500-character chunk in the instruct chat template
(`gptq_own.py:92-96`). This builds the same 128x512 padding-free manifest with
that one difference, so the bank can be rebuilt with everything else held fixed.

Held identical to the frozen manifest: corpus and pinned dataset revision, the
SHA-256 selection ranking, the EOS separator, the exact-prefix cut, 128 samples
of 512 tokens, `add_special_tokens=False`, padding-free with truthful all-one
attention masks, and the manifest schema and hashing.

Changed: each chunk is wrapped as
``<|im_start|>user\\n{text}<|im_end|>\\n`` before encoding, so the instruct
format's control tokens appear in the calibration stream as ordinary tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "code"))
from build_gptq_calibration import _rank, canonical_sha256, validate_calibration_manifest
from recovery_utils import BASE_MODEL, BASE_REVISION

SAMPLES, SEQUENCE_LENGTH, SEED = 128, 512, 20260817


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-revision", required=True)
    ap.add_argument("--chunk-chars", type=int, default=1500,
                    help="accumulate rows to this many characters before templating (gptq_own.py:87)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoProcessor

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train",
                      revision=args.dataset_revision)
    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer = processor.tokenizer
    eos = int(tokenizer.eos_token_id)

    # identical frozen selection ranking
    ranked = []
    for index, row in enumerate(ds):
        text = str(row["text"]).strip()
        if not text:
            continue
        row_id = str(index)
        ranked.append((_rank(SEED, row_id, hashlib.sha256(text.encode()).hexdigest()), row_id, text))
    ranked.sort()

    def chat_wrap(text: str) -> str:
        rendered = processor.apply_chat_template(
            [[{"role": "user", "content": [{"type": "text", "text": text}]}]],
            tokenize=False, add_generation_prompt=False)
        return rendered if isinstance(rendered, str) else rendered[0]

    needed = SAMPLES * SEQUENCE_LENGTH
    stream: list[int] = []
    sources: list[dict] = []
    buf, members = "", []
    for _, row_id, text in ranked:
        buf = (buf + " " + text).strip()
        members.append(row_id)
        if len(buf) <= args.chunk_chars:
            continue
        ids = tokenizer.encode(chat_wrap(buf), add_special_tokens=False)
        before = len(stream)
        stream.extend(ids)
        stream.append(eos)
        sources.append({
            "row_id": f"rows:{members[0]}-{members[-1]}",
            "text_sha256": hashlib.sha256(buf.encode()).hexdigest(),
            "encoded_tokens_including_separator": len(ids) + 1,
            "tokens_used_before_cutoff": max(0, min(len(stream), needed) - before),
        })
        buf, members = "", []
        if len(stream) >= needed:
            break
    if len(stream) < needed:
        raise SystemExit(f"only encoded {len(stream)} tokens; need {needed}")

    stream = stream[:needed]
    input_ids = [stream[i:i + SEQUENCE_LENGTH] for i in range(0, needed, SEQUENCE_LENGTH)]
    assert len(input_ids) == SAMPLES and all(len(r) == SEQUENCE_LENGTH for r in input_ids)

    manifest = {
        "schema_version": 1,
        "role": "standard_text_gptq_calibration",
        "calibration_variant": "chat_templated_diagnostic",
        "chat_template": {
            "applied": True,
            "add_generation_prompt": False,
            "chunk_chars": args.chunk_chars,
            "matches": "gptq_own.py:92-96",
            "rendered_example": chat_wrap("EXAMPLE"),
        },
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "dataset": {"id": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                    "split": "train", "revision": args.dataset_revision,
                    "fingerprint": getattr(ds, "_fingerprint", None)},
        "selection": {"namespace": "gcq-gptq-calibration-v1", "seed": SEED,
                      "rule": "SHA-256 rank of immutable row ID and text hash; concatenate with EOS; cut exact prefix",
                      "source_rows": sources},
        "tokenizer": {"model": BASE_MODEL, "revision": BASE_REVISION,
                      "class": type(tokenizer).__name__,
                      "add_special_tokens": False, "eos_token_id": eos},
        "samples": SAMPLES,
        "sequence_length": SEQUENCE_LENGTH,
        "padding": False,
        "attention_mask": "all ones",
        "input_ids": input_ids,
        "input_ids_sha256": canonical_sha256(input_ids),
    }
    manifest["manifest_content_sha256"] = canonical_sha256(manifest)
    validate_calibration_manifest(manifest)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    total_used = sum(s["tokens_used_before_cutoff"] for s in sources)
    frozen = json.load(open("/projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/gptq_calibration_128x512.json"))
    overlap = len(set(map(tuple, input_ids)) & set(map(tuple, frozen["input_ids"])))
    print(json.dumps({
        "out": str(args.out), "chunks": len(sources), "tokens_accounted": total_used,
        "expected_tokens": needed,
        "im_start_tokens_in_stream": sum(t == 151644 for r in input_ids for t in r),
        "im_end_tokens_in_stream": sum(t == 151645 for r in input_ids for t in r),
        "rows_shared_with_frozen_manifest": overlap,
        "manifest_content_sha256": manifest["manifest_content_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
