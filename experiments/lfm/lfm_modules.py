"""Candidate-projection inventory for the LFM2.5-VL family. Enumeration only.

Produces the frozen list of promotion-eligible decoder projections and their
exact parameter/byte costs, so profiling and allocation have a single source of
truth when they are unblocked. **Nothing here quantizes, calibrates, or builds a
bank** -- that stays gated on the Qwen calibration question.

The enumeration cannot be shared with Qwen's: LFM is a hybrid stack containing
both attention and short-convolution blocks, and none of the projection names
match Qwen's. The group map is explicit rather than inferred.
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

MODEL = "LiquidAI/LFM2.5-VL-1.6B"
REVISION = "919fde3d022e3f90a4716006f993938ee8c2eb97"
LAYER_RE = re.compile(r"language_model\.layers\.(\d+)\.")

#: promotion-eligible groups. Vision tower, multimodal projector and lm_head are
#: excluded, matching the Qwen convention of quantizing decoder linears only.
GROUPS = {
    "attn_q":     "self_attn.q_proj",
    "attn_k":     "self_attn.k_proj",
    "attn_v":     "self_attn.v_proj",
    "attn_out":   "self_attn.out_proj",
    "conv_in":    "conv.in_proj",
    "conv_out":   "conv.out_proj",
    "ffn_w1":     "feed_forward.w1",
    "ffn_w2":     "feed_forward.w2",
    "ffn_w3":     "feed_forward.w3",
}
FAMILY = {"attn_q": "attention", "attn_k": "attention", "attn_v": "attention",
          "attn_out": "attention", "conv_in": "conv", "conv_out": "conv",
          "ffn_w1": "mlp", "ffn_w2": "mlp", "ffn_w3": "mlp"}
EXCLUDED_PREFIXES = ("model.vision_tower.", "model.multi_modal_projector.", "lm_head")


def inventory(model=None, config=None):
    """Return the candidate rows. Works from a live model or from config alone."""
    import torch
    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith(EXCLUDED_PREFIXES):
            continue
        match = LAYER_RE.search(name)
        if not match:
            continue
        group = next((g for g, suffix in GROUPS.items() if name.endswith(suffix)), None)
        if group is None:
            raise ValueError(f"unmapped decoder linear {name!r}; GROUPS is out of date")
        out_f, in_f = module.weight.shape
        rows.append({
            "module_name": name,
            "group": group,
            "family": FAMILY[group],
            "layer": int(match.group(1)),
            "layer_type": config.text_config.layer_types[int(match.group(1))],
            "shape": [int(out_f), int(in_f)],
            "numel": int(module.weight.numel()),
            "w4_bytes": int(module.weight.numel() // 2),
            "w8_bytes": int(module.weight.numel()),
            "promotion_delta_bytes": int(module.weight.numel() - module.weight.numel() // 2),
        })
    rows.sort(key=lambda r: (r["layer"], r["group"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--expected-candidates", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "configs" / "lfm" / "lfm_candidate_inventory.json"))
    args = ap.parse_args()

    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16,
        device_map=args.device).eval()
    rows = inventory(model, config)

    if args.expected_candidates and len(rows) != args.expected_candidates:
        raise ValueError(
            f"expected {args.expected_candidates} decoder projections, found {len(rows)}"
        )
    attn_layers = sorted({r["layer"] for r in rows if r["family"] == "attention"})
    for r in rows:
        expected = "full_attention" if r["family"] == "attention" else "conv"
        if r["family"] != "mlp":
            assert r["layer_type"] == expected, f"{r['module_name']} in a {r['layer_type']} layer"

    by_group, by_family = {}, {}
    for r in rows:
        g = by_group.setdefault(r["group"], {"n": 0, "params": 0, "delta_bytes": 0, "shape": r["shape"]})
        g["n"] += 1; g["params"] += r["numel"]; g["delta_bytes"] += r["promotion_delta_bytes"]
        f = by_family.setdefault(r["family"], {"n": 0, "params": 0, "delta_bytes": 0})
        f["n"] += 1; f["params"] += r["numel"]; f["delta_bytes"] += r["promotion_delta_bytes"]
    total = sum(r["numel"] for r in rows)
    w4_decoder = total // 2

    doc = {"model": args.model, "revision": args.revision, "n_candidates": len(rows),
           "decoder_params": total, "decoder_w4_bytes": w4_decoder,
           "attention_layers": attn_layers,
           "layer_types": list(config.text_config.layer_types),
           "excluded": list(EXCLUDED_PREFIXES),
           "by_group": by_group, "by_family": by_family, "candidates": rows}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")

    print(f"{len(rows)} promotion-eligible decoder projections; "
          f"{total:,} params; W4 decoder {w4_decoder/2**20:.1f} MiB\n")
    print(f"{'group':12} {'n':>3} {'shape':>14} {'params':>13} {'promote MiB':>12} {'% decoder':>10}")
    for g in sorted(by_group, key=lambda k: -by_group[k]["params"]):
        v = by_group[g]
        print(f"{g:12} {v['n']:3d} {str(tuple(v['shape'])):>14} {v['params']:>13,} "
              f"{v['delta_bytes']/2**20:12.1f} {100*v['params']/total:9.1f}%")
    print()
    for f in sorted(by_family, key=lambda k: -by_family[k]["params"]):
        v = by_family[f]
        print(f"  family {f:10} n={v['n']:3d} params={v['params']:>12,} "
              f"({100*v['params']/total:4.1f}%)  promote-all = {v['delta_bytes']/2**20:.1f} MiB "
              f"(+{100*v['delta_bytes']/w4_decoder:.1f}% of W4 decoder)")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
