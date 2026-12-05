"""Parameter and memory audit for every arm of a frozen GPR comparison plan.

Reads the immutable candidate-bank manifest and the frozen comparison plan and
reports, per arm: which projections are held at 8 bits, decoder parameter
counts, exact packed code/scale/payload bytes, added bytes over uniform W4, and
the implied average decoder bit-width. Every arm is costed through the same
bank rows, so the accounting convention is identical by construction; the
script asserts that rather than assuming it.

CPU only - it never loads a model or materializes a checkpoint.

Usage:
  python audit_gpr_memory.py --plan comparison_plan_full.json \
      --bank gptq_projection_candidates/manifest.json --out audit.json
"""

import argparse
import collections
import json
import re

LAYER_RE = re.compile(r"layers\.(\d+)\.")


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def audit_arm(members, rows):
    """Cost one arm through the shared bank rows."""
    selected = frozenset(members)
    code = scale = payload = weights = 0
    promoted_weights = 0
    per_kind = collections.Counter()
    per_layer = collections.defaultdict(list)
    for row in rows:
        bits = 8 if row["module_name"] in selected else 4
        arm = row[f"w{bits}"]
        code += arm["code_bytes"]
        scale += arm["scale_bytes"]
        payload += arm["logical_payload_bytes"]
        weights += row["numel"]
        if bits == 8:
            promoted_weights += row["numel"]
            kind = row["module_name"].split(".")[-1]
            per_kind[kind] += 1
            match = LAYER_RE.search(row["module_name"])
            per_layer[int(match.group(1))].append(kind)
    uniform_w4_code = sum(row["w4"]["code_bytes"] for row in rows)
    uniform_w4_scale = sum(row["w4"]["scale_bytes"] for row in rows)
    added = code - uniform_w4_code
    return {
        "promoted_modules": len(selected),
        "promoted_projection_kinds": dict(sorted(per_kind.items())),
        "promoted_by_layer": {str(k): sorted(v) for k, v in sorted(per_layer.items())},
        "decoder_weights": weights,
        "promoted_decoder_weights": promoted_weights,
        "code_bytes": code,
        "scale_bytes": scale,
        "logical_packed_payload_bytes": payload,
        "added_code_bytes_over_uniform_w4": added,
        "added_payload_bytes_over_uniform_w4": payload - (uniform_w4_code + uniform_w4_scale),
        "added_mb": round(added / 1024 / 1024, 3),
        "payload_mb": round(payload / 1024 / 1024, 3),
        "average_decoder_code_bits": round(4.0 + 8.0 * added / weights, 4),
        "average_decoder_payload_bits": round(8.0 * payload / weights, 4),
        "percent_over_uniform_w4_code": round(100.0 * added / uniform_w4_code, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plan = load(args.plan)
    rows = load(args.bank)["candidates"]
    states = {s["state_id"]: s for s in plan["states"]}

    # Convention check: promotion must not change scale storage, otherwise
    # matching arms on code bytes would not match them on real payload.
    mismatched = [r["module_name"] for r in rows if r["w4"]["scale_bytes"] != r["w8"]["scale_bytes"]]
    bad_delta = [
        r["module_name"] for r in rows
        if r["delta_bytes"] != r["w8"]["code_bytes"] - r["w4"]["code_bytes"]
    ]

    out = {
        "bank_projections": len(rows),
        "uniform_w4_code_bytes": sum(r["w4"]["code_bytes"] for r in rows),
        "uniform_w8_code_bytes": sum(r["w8"]["code_bytes"] for r in rows),
        "scale_bytes_invariant_under_promotion": not mismatched,
        "scale_bytes_mismatched_modules": mismatched,
        "delta_bytes_consistent": not bad_delta,
        "delta_bytes_inconsistent_modules": bad_delta,
        "arms": {},
    }
    for label, state_id in sorted(plan["label_to_state_id"].items()):
        state = states[state_id]
        entry = audit_arm(state["members"], rows)
        entry["state_id"] = state_id
        entry["plan_cost_bytes"] = state["cost_bytes"]
        entry["cost_matches_plan"] = state["cost_bytes"] == entry["added_code_bytes_over_uniform_w4"]
        out["arms"][label] = entry

    matched = {
        label: e["added_code_bytes_over_uniform_w4"]
        for label, e in out["arms"].items()
        if label not in ("all_w4", "historical_coarse")
    }
    out["matched_arms_share_one_budget"] = len(set(matched.values())) == 1
    out["matched_budget_bytes"] = sorted(set(matched.values()))
    out["arms_disagreeing_with_plan_cost"] = [
        label for label, e in out["arms"].items() if not e["cost_matches_plan"]
    ]

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, sort_keys=True)
        handle.write("\n")

    width = max(len(k) for k in out["arms"])
    print(f"{'arm':{width}s} {'mods':>5s} {'params':>14s} {'added MB':>9s} {'payload MB':>11s} {'avg bits':>9s}")
    for label, e in sorted(out["arms"].items(), key=lambda kv: -kv[1]["added_code_bytes_over_uniform_w4"]):
        print(f"{label:{width}s} {e['promoted_modules']:5d} {e['promoted_decoder_weights']:14,d} "
              f"{e['added_mb']:9.2f} {e['payload_mb']:11.2f} {e['average_decoder_code_bits']:9.4f}")
    print()
    print("scale bytes invariant under promotion:", out["scale_bytes_invariant_under_promotion"])
    print("delta_bytes consistent:", out["delta_bytes_consistent"])
    print("matched arms share one budget:", out["matched_arms_share_one_budget"], out["matched_budget_bytes"])
    print("arms disagreeing with plan cost:", out["arms_disagreeing_with_plan_cost"] or "none")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
