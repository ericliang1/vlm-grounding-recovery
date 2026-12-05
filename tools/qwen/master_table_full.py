"""Compile the complete per-config table across every completed job.

Sources
  runs/results.csv                             REC / VQA / POPE per tag
  runs/*.pope.metrics.json                     POPE per-variant breakdown
  runs/gcq_upgrade/memory_audit.json           exact packed bytes, CPU-only audit
  runs/gcq_upgrade/comparison_scores_full.json probe macro-GIoU (job 7227181)
  results/qwen/arms.csv                           format-tolerant re-score
"""
import os
import csv, json
from pathlib import Path

RUNS = Path(os.environ.get("GCQ_RUNS", "/projectnb/rise-tower/eric1/GCQ/runs")); UPG = RUNS / "gcq_upgrade"
OUT = Path(__file__).resolve().parents[1] / "results" / "qwen"

mast = {r["arm"]: r for r in csv.DictReader(open(UPG / "master_table.csv"))}
audit = json.load(open(UPG / "memory_audit.json"))
plan = json.load(open(UPG / "comparison_plan_full.json"))
cmp_ = json.load(open(UPG / "comparison_scores_full.json"))
arms_re = {r["arm"]: r for r in csv.DictReader(open(OUT / "arms.csv"))}

probe = {}
for lab, sid in plan["label_to_state_id"].items():
    s = cmp_["summaries"].get(sid)
    if s:
        inner = s.get("summary") or s
        probe[lab] = (inner["mean_giou_macro"], inner["parse_fail_macro"])

def pope_variants(tag):
    p = RUNS / f"{tag}.pope.metrics.json"
    if not p.exists(): return None
    v = json.load(open(p))["pope_variants"]
    out = {}
    for name, d in v.items():
        tp, fp, tn, fn = d["tp"], d["fp"], d["tn"], d["fn"]
        acc = (tp + tn) / max(1, tp + fp + tn + fn)
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        out[name] = (100 * acc, 100 * f1, d.get("malformed", 0))
    return out

ORDER = ["BF16", "all_w4", "gcq_primary", "gcq_secondary_b4_25", "vqa_driven",
         "maba_style_additive", "additive_gcq", "historical_coarse"] + \
        [f"random_seed_20260817{i:02d}" for i in range(1, 11)]
SHORT = {f"random_seed_20260817{i:02d}": f"random_seed_{i:02d}" for i in range(1, 11)}
TAG = {a: (SHORT.get(a, a)) for a in ORDER}

L = []
def w(s=""): L.append(s)

w("# Complete per-config master table")
w()
w(f"18 configurations (BF16 + 17 arms). Memory audited CPU-only over {audit['bank_projections']} "
  f"bank projections; `matched_arms_share_one_budget={audit['matched_arms_share_one_budget']}`, "
  f"single budget = {audit['matched_budget_bytes'][0]:,} bytes; "
  f"`arms_disagreeing_with_plan_cost` = {len(audit['arms_disagreeing_with_plan_cost'])}.")
w("Decoder = 1,409,286,144 params. Uniform-W4 code bytes 704,643,072; uniform-W8 1,409,286,144.")
w()
w("| config | mods | promoted params | added MiB | payload MiB | avg bits | REC@0.5 | GIoU | pf % | recovery % | probe GIoU | probe pf % | VQA | POPE |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
BF, W4 = 89.0, 70.9
for a in ORDER:
    m = mast.get(a, {})
    au = audit["arms"].get(a)
    rec = m.get("rec", "") or ""
    giou = m.get("giou", "") or ""
    pf = m.get("parse_fail", "") or ""
    recov = f"{(float(rec)-W4)/(BF-W4)*100:.1f}" if rec and a not in ("BF16", "all_w4") else ("—" if a in ("BF16","all_w4") else "—")
    pg, ppf = probe.get(a, (None, None))
    if a == "BF16":
        mods, pp, add, pay, bits = "—", "—", "—", "2688.0", "16.00"
    else:
        mods = m.get("promoted_mods", "—")
        pp = f"{int(float(m['promoted_params'])):,}" if m.get("promoted_params") else "0"
        add = m.get("added_mb", "—"); pay = m.get("payload_mb", "—")
        bits = f"{float(au['average_decoder_code_bits']):.4f}" if au else (m.get("avg_bits") or "—")
    w(f"| {TAG[a]} | {mods} | {pp} | {add} | {pay} | {bits} | "
      f"{rec or '—'} | {giou or '—'} | {pf or '—'} | {recov} | "
      f"{f'{pg:.4f}' if pg is not None else '—'} | {f'{100*ppf:.1f}' if ppf is not None else '—'} | "
      f"{m.get('vqa','—')} | {m.get('pope','—')} |")
w()
w("`gcq_secondary_b4_25` has no REC row: its member set is byte-identical to `gcq_primary`, so the "
  "comparison plan deduplicated them (17 labels -> 16 unique states) and the dev array evaluated the "
  "state once.")
w()

w("## POPE per variant (all 18 configs)")
w()
w("| config | random acc | random F1 | popular acc | popular F1 | adversarial acc | adversarial F1 | malformed | overall |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for a in ORDER:
    tag = "upg_" + ("BF16_pope" if a == "BF16" else f"{a}_pope")
    v = pope_variants(tag)
    if not v:
        w(f"| {TAG[a]} | — | — | — | — | — | — | — | {mast.get(a,{}).get('pope','—')} |"); continue
    mal = sum(x[2] for x in v.values())
    w(f"| {TAG[a]} | {v['random'][0]:.1f} | {v['random'][1]:.1f} | {v['popular'][0]:.1f} | "
      f"{v['popular'][1]:.1f} | {v['adversarial'][0]:.1f} | {v['adversarial'][1]:.1f} | {mal} | "
      f"{mast.get(a,{}).get('pope','—')} |")
w()
w("## VQA per config")
w()
w("VQAv2-val, 5,000 questions, official normalization + leave-one-annotator-out soft accuracy.")
w()
w("| config | VQA | delta vs uniform W4 | within 1.5 pts |")
w("|---|---:|---:|:--|")
vw4 = float(mast["all_w4"]["vqa"])
for a in ORDER:
    v = mast.get(a, {}).get("vqa")
    if not v: w(f"| {TAG[a]} | — | — | — |"); continue
    d = float(v) - vw4
    w(f"| {TAG[a]} | {float(v):.2f} | {d:+.2f} | {'—' if a=='all_w4' else ('yes' if abs(d)<=1.5 else '**NO**')} |")
w()

p = OUT / "master_table_full.md"
p.write_text("\n".join(L) + "\n")
print("\n".join(L))
