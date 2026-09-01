"""Emit the four paper tables from the frozen run logs.

Primary numbers are the pre-registered ones (frozen strict parser, bank
uniform-W4 anchor, per gcq_upgrade_protocol.json). Parse failure is carried as
its own column throughout, and the format-tolerant re-score sits beside it as a
robustness column rather than replacing anything.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path

RUNS = Path("/projectnb/rise-tower/eric1/GCQ/runs")
UPG = RUNS / "gcq_upgrade"
SNAP = Path(__file__).resolve().parents[1] / "results" / "qwen" / "results_snapshot.csv"
OUT = Path(__file__).resolve().parents[1] / "results" / "qwen"

def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

snap = {r["tag"]: r for r in read_csv(SNAP)}
cur  = {r["tag"]: r for r in read_csv(RUNS / "results.csv")}
mast = {r["arm"].replace("random_seed_20260817", "random_seed_"): r
        for r in read_csv(UPG / "master_table.csv")}
arms = {r["arm"]: r for r in read_csv(OUT / "arms.csv")}
boot = json.load(open(OUT / "bootstrap.json"))
audit = json.load(open(UPG / "memory_audit.json"))

def g(d, tag, key, default=""):
    r = d.get(tag)
    return r.get(key, default) if r else default

def fl(x, nd=1, pct=False, dash="--"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return dash
    return f"{100*v:.{nd}f}" if pct else f"{v:.{nd}f}"

L = []
def w(s=""): L.append(s)

# ------------------------------------------------------------------ Table 1 --
w("## Table 1 — Matched budget: every allocation arm costs the same")
w()
w("All promotion arms hold an identical number of decoder parameters at 8 bits, "
  "costed through the same candidate-bank rows, so any difference between them is "
  "attributable to *which* modules were chosen and nothing else. "
  "`historical_coarse` is the deliberate off-budget control.")
w()
w("| arm | promoted modules | promoted params | added bytes | added MiB | decoder payload MiB | avg decoder bits |")
w("|---|---:|---:|---:|---:|---:|---:|")
order = ["all_w4", "gcq_primary", "vqa_driven", "maba_style_additive", "additive_gcq",
         "random_seed_01", "historical_coarse"]
label = {"all_w4": "uniform W4 (anchor)", "gcq_primary": "**GCQ (ours)**",
         "vqa_driven": "VQA-driven", "maba_style_additive": "MABA-style",
         "additive_gcq": "additive-GCQ", "random_seed_01": "random (×10 seeds)",
         "historical_coarse": "coarse GCQ v1 *(off-budget control)*"}
for a in order:
    m = mast[a]
    pp = int(float(m["promoted_params"] or 0))
    added = int(round(float(m["added_mb"] or 0) * 2**20))
    mods = "13-15" if a == "random_seed_01" else m["promoted_mods"]
    w(f"| {label[a]} | {mods} | {pp:,} | {added:,} | {m['added_mb']} | "
      f"{m['payload_mb']} | {m['avg_bits'] or '4.0000'} |")
w()
w("Promotion premium over uniform W4: **+15.0 MiB on a 693.0 MiB decoder = +2.2 % "
  "weight memory** (4.0000 → 4.0893 average decoder bits).")
w()
w("Module *counts* differ (13-15) while the byte cost is identical, because q/k/v/o and "
  "gate/up/down projections have different shapes; the budget is enforced on exact packed "
  "payload bytes, not on module count.")
w()

# ------------------------------------------------------------------ Table 2 --
w("## Table 2 — Effect of quantization: what is being repaired")
w()
w("Qwen3-VL-2B-Instruct, `rec_eval_refcoco_val_1k` (n=1000) for grounding, "
  "VQAv2-val 5k, POPE 9k. Floor-corrected retention R' = (score − floor)/(BF16 − floor); "
  "floors are the blind-model controls measured in v1 (grounding 3.0, VQA 36.8, POPE 50.0).")
w()
w("| config | REC@0.5 | mean GIoU | parse fail | VQA | POPE | R' grounding | R' VQA | R' POPE |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
FLOOR = {"rec": 3.0, "vqa": 36.84, "pope": 50.0}
LADDER = [
    ("BF16",        "bf16_rec1k",   "bf16_vqa5k",   "bf16_pope"),
    ("W8 RTN",      "w8rtn_rec1k",  "w8rtn_vqa5k",  "w8rtn_pope"),
    ("W4 RTN",      "w4rtn_rec1k",  "w4rtn_vqa5k",  "w4rtn_pope"),
    ("W4 A8",       "w4a8_rec1k",   "w4a8_vqa5k",   "w4a8_pope"),
    ("W3 RTN",      "w3rtn_rec1k",  "w3rtn_vqa5k",  "w3rtn_pope"),
    ("W8 GPTQ †",   "gptqW8_rec1k", "",             ""),
    ("W4 GPTQ",     "gptqW4_rec1k_full", "gptqW4_vqa5k", "gptqW4_pope"),
    ("W3 GPTQ",     "gptqW3_rec1k", "gptqW3_vqa5k", "gptqW3_pope"),
]
bf = {"rec": 88.90, "vqa": 81.14, "pope": 89.40}
def retention(v, kind):
    if v is None: return "--"
    return f"{100*(v-FLOOR[kind])/(bf[kind]-FLOOR[kind]):.1f}"
def acc(tag):
    if not tag or tag not in snap: return None
    try: return 100*float(snap[tag]["acc"])
    except (ValueError, TypeError): return None
for name, rt, vt, pt in LADDER:
    r  = acc(rt); v = acc(vt); p = acc(pt)
    gi = g(snap, rt, "mean_giou")
    pf = g(snap, rt, "parse_fail")
    w(f"| {name} | {fl(r,1) if r is not None else '--'} | {fl(gi,4)} | "
      f"{fl(pf,1,pct=True)} | {fl(v,1) if v is not None else '--'} | "
      f"{fl(p,1) if p is not None else '--'} | {retention(r,'rec')} | "
      f"{retention(v,'vqa')} | {retention(p,'pope')} |")
w()
w("W4 is the deployment point: grounding falls 88.9 → 84.5 (−4.4 points) while VQA falls "
  "81.1 → 78.0 and POPE is near-lossless. W3 is a global collapse under both quantizers and "
  "is reported as a stress diagnostic only.")
w()
w("† `W8 GPTQ` was measured on n=500, not n=1000; it is not directly comparable to the other "
  "rows and should either be re-run at n=1000 or dropped.")
w()
w("**Scorer warning.** The VQA column here is the v1 *approximate* scorer. The VQA column in "
  "Table 3 is the corrected official normalization with leave-one-annotator-out soft accuracy. "
  "On the identical 5k subset and the identical BF16 model the two differ by 1.08 points "
  "(81.14 vs 80.06), so **VQA values must not be compared across Tables 2 and 3.** Either "
  "re-score the v1 ladder with the official evaluator or drop VQA/POPE from Table 2 and keep "
  "it a pure grounding ladder.")
w()

# ------------------------------------------------------------------ Table 3 --
w("## Table 3 — General capability is preserved (no trade-off)")
w()
w("VQAv2-val 5,000 questions, official normalization with leave-one-annotator-out soft "
  "accuracy (NOT the v1 approximate scorer used in Table 2); "
  "POPE 9,000 questions across random/popular/adversarial. "
  "Pre-registered constraint: within 1.5 absolute points of the arm's own quantized base "
  "(uniform W4). Malformed generations: 0 on every POPE run.")
w()
w("| arm | VQA | Δ vs W4 | POPE | Δ vs W4 | constraint |")
w("|---|---:|---:|---:|---:|:--|")
VQA_W4, POPE_W4 = 77.39, 89.40
rows3 = ["all_w4", "gcq_primary", "vqa_driven", "maba_style_additive", "additive_gcq",
         "historical_coarse"] + [f"random_seed_{i:02d}" for i in range(1, 11)]
lbl3 = dict(label); lbl3.update({f"random_seed_{i:02d}": f"random seed {i:02d}" for i in range(1, 11)})
for a in rows3:
    m = mast.get(a)
    if not m: continue
    v, p = float(m["vqa"]), float(m["pope"])
    dv, dp = v - VQA_W4, p - POPE_W4
    ok = "pass" if abs(dv) <= 1.5 and abs(dp) <= 1.5 else "**FAIL**"
    if a == "all_w4": ok = "— (anchor)"
    w(f"| {lbl3.get(a,a)} | {v:.2f} | {dv:+.2f} | {p:.2f} | {dp:+.2f} | {ok} |")
w(f"| BF16 reference | 80.06 | {80.06-VQA_W4:+.2f} | 89.40 | {0.0:+.2f} | — |")
w()
w("Every arm passes on both axes, and the spread across all 17 quantized arms is 1.1 points "
  "of VQA and 0.3 points of POPE. Restoring grounding costs no general capability, and "
  "no allocation buys general capability either.")
w()

# ------------------------------------------------------------------ Table 4 --
w("## Table 4 — Grounding restoration at matched memory")
w()
w("`rec_eval_refcoco_val_1k` (n=1000). Primary columns use the frozen evaluation "
  "parser and the pre-registered anchor and recovery formula "
  "(`gcq_upgrade_protocol.json`: recovery = (candidate − W4)/(BF16 − W4)). "
  "The right-hand block re-scores the same generations with a format-tolerant parser "
  "that accepts a box under an alternate key or with string-typed coordinates, as a "
  "robustness check.")
w()
w("| arm | REC@0.5 | mean GIoU | precise-IoU AUC | parse fail | **recovery** | "
  "REC (format-tolerant) | parse fail | recovery |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
def rec_pct(a, pol):
    b = float(arms["BF16"][f"acc_{pol}"]); ww = float(arms["all_w4"][f"acc_{pol}"])
    x = float(arms[a][f"acc_{pol}"])
    return f"{100*(x-ww)/(b-ww):.1f}" if abs(b-ww) > 1e-9 else "--"
rows4 = ["BF16", "all_w4", "gcq_primary", "vqa_driven", "maba_style_additive",
         "additive_gcq", "historical_coarse"]
lbl4 = dict(label); lbl4["BF16"] = "BF16 (ceiling)"
for a in rows4:
    r = arms[a]
    rp = "—" if a in ("BF16", "all_w4") else rec_pct(a, "strict")
    rp2 = "—" if a in ("BF16", "all_w4") else rec_pct(a, "schema")
    w(f"| {lbl4[a]} | {r['acc_strict']} | {r['giou_strict']} | {r['precise_strict']} | "
      f"{r['pf_strict']} | {rp} | {r['acc_schema']} | {r['pf_schema']} | {rp2} |")
rs = [f"random_seed_{i:02d}" for i in range(1, 11)]
def mean(pol, key): return sum(float(arms[a][f"{key}_{pol}"]) for a in rs) / len(rs)
b, ww = 89.0, float(arms["all_w4"]["acc_strict"])
b2, ww2 = 89.0, float(arms["all_w4"]["acc_schema"])
w(f"| random, mean of 10 | {mean('strict','acc'):.1f} | {mean('strict','giou'):.4f} | "
  f"{mean('strict','precise'):.4f} | {mean('strict','pf'):.1f} | "
  f"{100*(mean('strict','acc')-ww)/(b-ww):.1f} | {mean('schema','acc'):.1f} | "
  f"{mean('schema','pf'):.1f} | {100*(mean('schema','acc')-ww2)/(b2-ww2):.1f} |")
w(f"| random, best of 10 | {max(float(arms[a]['acc_strict']) for a in rs):.1f} | -- | -- | -- | -- | "
  f"{max(float(arms[a]['acc_schema']) for a in rs):.1f} | -- | -- |")
w("| *diag: independent GPTQ W4* | 82.0 | 0.7208 | 0.6418 | 0.2 | — | 82.0 | 0.2 | — |")
w()
w("**Paired image-clustered bootstrap** (10,000 resamples, clustered on image, seed 0), "
  "GCQ minus each control, REC@0.5 points:")
w()
w("| contrast | frozen parser | format-tolerant |")
w("|---|---|---|")
for k, nm in (("all_w4", "uniform W4"), ("random_mean", "random (pooled mean)"),
              ("vqa_driven", "VQA-driven"), ("maba_style_additive", "MABA-style"),
              ("historical_coarse", "coarse GCQ v1")):
    cells = []
    for pol in ("strict", "schema"):
        v = boot[pol]["rec"][f"gcq_minus_{k}"]
        mark = "" if v["excludes_zero"] else " *(n.s.)*"
        cells.append(f"{100*v['delta']:+.2f} [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]{mark}")
    w(f"| GCQ − {nm} | {cells[0]} | {cells[1]} |")
w()
w("Under the pre-registered definition GCQ recovers **75.7 %** of the uniform-W4 grounding "
  "loss on REC@0.5 and **79.9 %** on the protocol's primary macro-GIoU objective, at +2.2 % "
  "decoder weight memory, and beats every matched-memory control. Under format-tolerant "
  "re-scoring the recovery is 69.2 % and the margin over the principled controls is no longer "
  "individually significant at n=1000; the ordering is unchanged.")
w()

path = OUT / "paper_tables.md"
path.write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"\n[written to {path}]", file=sys.stderr)
