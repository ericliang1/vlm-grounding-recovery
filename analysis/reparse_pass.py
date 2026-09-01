"""Re-score the frozen GCQ upgrade runs with an explicit output-form taxonomy.

Nothing is re-generated: every number here comes from the per-sample generations
already on disk. What changes is the accounting. The frozen harness collapsed
"the model emitted a box in a slightly different JSON shape" and "the model
emitted no box at all" into a single scored-as-zero event, which makes the REC
metric a mixture of localization accuracy and output-format compliance. This
splits them and reports both, at three nested acceptance policies.

Outputs (written to --out-dir):
  arms.csv              per-arm metrics at all three policies + form taxonomy
  conditional.csv       localization quality with format compliance held fixed
  bootstrap.json        paired image-clustered CIs, 10k resamples, seed 0
  beam_ranking.csv      all 649 allocation states re-ranked under each policy
  summary.md            the written read-out
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

import boxparse
from recovery_utils import precise_iou_score

RUNS = Path("/projectnb/rise-tower/eric1/GCQ/runs")
UPG = RUNS / "gcq_upgrade"
SUBSET = Path("/usr4/spclpgm/eric1/GCQ/code/subsets/rec_eval_refcoco_val_1k.json")
PROBE = UPG / "data" / "gcq_profile_decode_train_512.json"

POLICY_ORDER = ("strict", "schema", "salvage")
MISS_GIOU = -1.0  # the frozen convention for an unparseable generation

ARMS = [
    ("BF16", "upg_BF16_rec1k"),
    ("all_w4", "upg_all_w4_rec1k"),
    ("gcq_primary", "upg_gcq_primary_rec1k"),
    ("vqa_driven", "upg_vqa_driven_rec1k"),
    ("maba_style_additive", "upg_maba_style_additive_rec1k"),
    ("additive_gcq", "upg_additive_gcq_rec1k"),
    ("historical_coarse", "upg_historical_coarse_rec1k"),
] + [(f"random_seed_{i:02d}", f"upg_random_seed_20260817{i:02d}_rec1k") for i in range(1, 11)] + [
    ("diag_gptqown_w4", "diag_gptqown_w4_rec1k"),
]
RANDOM_ARMS = [name for name, _ in ARMS if name.startswith("random_seed_")]


# ---------------------------------------------------------------- geometry --

def iou_giou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    iou = inter / union if union > 0 else 0.0
    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    hull = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    return iou, (iou - (hull - union) / hull if hull > 0 else iou)


def to_pixels(box1000, width, height):
    return [box1000[0] * width / 1000.0, box1000[1] * height / 1000.0,
            box1000[2] * width / 1000.0, box1000[3] * height / 1000.0]


# -------------------------------------------------------------------- data --

def load_ground_truth():
    rows = json.load(open(SUBSET))
    gt = {}
    for r in rows:
        x, y, w, h = r["bbox_xywh"]
        gt[r["uid"]] = {"xyxy": [x, y, x + w, y + h], "width": r["width"],
                        "height": r["height"], "image_id": r["image_id"]}
    return gt


def score_arm(tag, gt, want_repetition=True):
    """Re-score one arm at every policy; also record the form of each row."""
    path = RUNS / f"{tag}.rec.jsonl"
    rows = [json.loads(line) for line in open(path)]
    per_row = []
    for x in rows:
        g = gt[x["uid"]]
        rec = {"uid": x["uid"], "image_id": g["image_id"], "area_quartile": x["area_quartile"],
               "source": x["source"], "log_truncated": len(x["pred_raw"]) >= 200}
        if x["box1000"] is not None:
            # trust the frozen harness's own arithmetic for rows it accepted
            rec["form"] = "strict"
            rec.update(iou=x["iou"], giou=x["giou"], hit=bool(x["hit"]))
            rec["repetition"] = False
            per_row.append(rec)
            continue
        box, form = boxparse.parse(x["pred_raw"])
        rec["form"] = form
        rec["repetition"] = boxparse.has_repetition(x["pred_raw"]) if want_repetition else False
        if box is None:
            rec.update(iou=0.0, giou=MISS_GIOU, hit=False)
        else:
            iou, giou = iou_giou(to_pixels(box, g["width"], g["height"]), g["xyxy"])
            rec.update(iou=iou, giou=giou, hit=iou >= 0.5)
        per_row.append(rec)
    return per_row


def metrics(per_row, policy):
    """Collapse per-row records to arm-level metrics under one policy."""
    accepted = set(boxparse.POLICIES[policy])
    n = len(per_row)
    hits = gious = precise = 0.0
    misses = 0
    for r in per_row:
        if r["form"] in accepted:
            hits += float(r["hit"])
            gious += r["giou"]
            precise += precise_iou_score(r["iou"])
        else:
            misses += 1
            gious += MISS_GIOU
    return {"n": n, "acc": 100.0 * hits / n, "giou": gious / n,
            "precise_iou_auc": precise / n, "parse_fail": 100.0 * misses / n}


def per_example_series(per_row, policy, metric):
    accepted = set(boxparse.POLICIES[policy])
    out = {}
    for r in per_row:
        usable = r["form"] in accepted
        if metric == "rec":
            v = float(r["hit"]) if usable else 0.0
        elif metric == "giou":
            v = r["giou"] if usable else MISS_GIOU
        else:
            v = precise_iou_score(r["iou"]) if usable else 0.0
        out[r["uid"]] = v
    return out


# --------------------------------------------------------------- bootstrap --

def clustered_bootstrap(series_a, series_b, image_by_uid, resamples=10_000, seed=0):
    """Paired image-clustered bootstrap of mean(a) - mean(b), their convention."""
    clusters = collections.defaultdict(list)
    for uid in sorted(series_a):
        clusters[image_by_uid[uid]].append(series_a[uid] - series_b[uid])
    values = list(clusters.values())
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples)
    for i in range(resamples):
        pick = rng.integers(0, len(values), size=len(values))
        boot[i] = np.mean([v for j in pick for v in values[j]])
    observed = float(np.mean([v for vs in values for v in vs]))
    lo, hi = (float(q) for q in np.quantile(boot, [0.025, 0.975]))
    return {"delta": observed, "ci95": [lo, hi], "excludes_zero": (lo > 0) or (hi < 0),
            "n_images": len(values), "n_examples": sum(len(v) for v in values)}


# -------------------------------------------------------------------- beam --

def probe_ground_truth():
    rows = json.load(open(PROBE))
    gt = []
    for r in rows:
        x, y, w, h = r["bbox_xywh"]
        gt.append({"xyxy": [x, y, x + w, y + h], "width": r["width"], "height": r["height"]})
    return gt


def beam_macro_all(path, probe_gt):
    """Eight-cell (task x area quartile) macro GIoU for one state, every policy.

    One pass over the file: each generation is parsed once, and the resulting
    form then decides, per policy, whether the row contributes its GIoU or the
    -1 miss penalty the beam objective assigns to an unparseable generation.
    """
    cells = {p: collections.defaultdict(list) for p in POLICY_ORDER}
    misses = dict.fromkeys(POLICY_ORDER, 0)
    members = None
    total = 0
    for line in open(path):
        x = json.loads(line)
        if members is None:
            members = x["allocation_members"]
        total += 1
        key = (x["task"], x["area_quartile"])
        if not x["parse_failed"]:
            for p in POLICY_ORDER:
                cells[p][key].append(x["giou"])
            continue
        box, form = boxparse.parse(x["pred_raw"])
        giou = None
        if box is not None:
            g = probe_gt[x["manifest_row_index"]]
            _, giou = iou_giou(to_pixels(box, g["width"], g["height"]), g["xyxy"])
        for p in POLICY_ORDER:
            if giou is not None and form in boxparse.POLICIES[p]:
                cells[p][key].append(giou)
            else:
                cells[p][key].append(MISS_GIOU)
                misses[p] += 1
    out = {"members": len(members), "n": total, "n_cells": len(cells["strict"])}
    for p in POLICY_ORDER:
        out[f"macro_giou_{p}"] = sum(statistics.mean(v) for v in cells[p].values()) / len(cells[p])
        out[f"pf_{p}"] = 100.0 * misses[p] / total
    return out


# -------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "out"))
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--skip-beam", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    gt = load_ground_truth()
    image_by_uid = {uid: g["image_id"] for uid, g in gt.items()}

    print("scoring arms ...", flush=True)
    scored = {}
    for name, tag in ARMS:
        scored[name] = score_arm(tag, gt)
        print(f"  {name:22} rows={len(scored[name])}", flush=True)

    # sanity: the strict policy must reproduce the frozen harness exactly
    for name, tag in ARMS:
        frozen = sum(json.loads(l)["hit"] for l in open(RUNS / f"{tag}.rec.jsonl"))
        ours = metrics(scored[name], "strict")["acc"] * len(scored[name]) / 100.0
        assert abs(frozen - ours) < 1e-6, f"strict policy diverges from frozen harness on {name}"
    print("  strict policy reproduces the frozen harness on all arms", flush=True)

    # ---- arms.csv
    forms = boxparse.ALL_FORMS
    arm_rows = []
    for name, _ in ARMS:
        rec = {"arm": name}
        for p in POLICY_ORDER:
            m = metrics(scored[name], p)
            rec[f"acc_{p}"] = round(m["acc"], 2)
            rec[f"giou_{p}"] = round(m["giou"], 4)
            rec[f"precise_{p}"] = round(m["precise_iou_auc"], 4)
            rec[f"pf_{p}"] = round(m["parse_fail"], 2)
        counts = collections.Counter(r["form"] for r in scored[name])
        for f in forms:
            rec[f"form_{f}"] = counts.get(f, 0)
        rec["n_repetition"] = sum(r["repetition"] for r in scored[name])
        rec["n_log_truncated_recovered"] = sum(
            r["log_truncated"] and r["form"] != "strict" and r["form"] in boxparse.POLICIES["salvage"]
            for r in scored[name])
        arm_rows.append(rec)
    write_csv(out / "arms.csv", arm_rows)

    # ---- conditional.csv: hold format compliance fixed
    strict_ok = [set(r["uid"] for r in scored[n] if r["form"] == "strict") for n, _ in ARMS]
    common = set.intersection(*strict_ok)
    cond_rows = []
    for name, _ in ARMS:
        rows = scored[name]
        own = [r for r in rows if r["form"] in boxparse.POLICIES["schema"]]
        comm = [r for r in rows if r["uid"] in common]
        cond_rows.append({
            "arm": name,
            "n_own_parsed": len(own),
            "acc_given_own_parsed": round(100.0 * sum(r["hit"] for r in own) / max(1, len(own)), 2),
            "iou_given_own_parsed": round(sum(r["iou"] for r in own) / max(1, len(own)), 4),
            "n_common": len(comm),
            "acc_on_common_subset": round(100.0 * sum(r["hit"] for r in comm) / max(1, len(comm)), 2),
            "iou_on_common_subset": round(sum(r["iou"] for r in comm) / max(1, len(comm)), 4),
        })
    write_csv(out / "conditional.csv", cond_rows)
    print(f"  common all-arms-strict-parsed subset: {len(common)} / 1000", flush=True)

    # ---- bootstrap.json
    print("bootstrapping ...", flush=True)
    boot = {}
    for policy in POLICY_ORDER:
        boot[policy] = {}
        for metric in ("rec", "giou", "precise_iou"):
            gcq = per_example_series(scored["gcq_primary"], policy, metric)
            entry = {}
            for other in ["all_w4", "diag_gptqown_w4", "vqa_driven", "historical_coarse",
                          "maba_style_additive", "additive_gcq"] + RANDOM_ARMS:
                entry[f"gcq_minus_{other}"] = clustered_bootstrap(
                    gcq, per_example_series(scored[other], policy, metric),
                    image_by_uid, resamples=args.resamples)
            # against the mean of the ten random seeds, uid by uid
            rand = [per_example_series(scored[r], policy, metric) for r in RANDOM_ARMS]
            rand_mean = {uid: sum(s[uid] for s in rand) / len(rand) for uid in gcq}
            entry["gcq_minus_random_mean"] = clustered_bootstrap(
                gcq, rand_mean, image_by_uid, resamples=args.resamples)
            boot[policy][metric] = entry
        print(f"  {policy} done", flush=True)
    json.dump(boot, open(out / "bootstrap.json", "w"), indent=2)

    # ---- beam_ranking.csv
    if not args.skip_beam:
        print("re-ranking beam states ...", flush=True)
        probe_gt = probe_ground_truth()
        winner = json.load(open(UPG / "gcq_primary.json"))
        winner_members = sorted(winner["state"]["members"])
        beam_rows = []
        files = sorted(glob.glob(str(UPG / "beam_decodes" / "*.jsonl")))
        for i, f in enumerate(files):
            sid = os.path.basename(f).split(".")[0]
            m = beam_macro_all(f, probe_gt)
            first = json.loads(open(f).readline())
            row = {"state_id": sid, "members": m["members"],
                   "is_frozen_winner": sorted(first["allocation_members"]) == winner_members,
                   "is_uniform_w4_baseline": m["members"] == 0}
            for p in POLICY_ORDER:
                row[f"macro_giou_{p}"] = round(m[f"macro_giou_{p}"], 6)
                row[f"pf_{p}"] = round(m[f"pf_{p}"], 2)
            beam_rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(files)}", flush=True)
        for p in POLICY_ORDER:
            beam_rows.sort(key=lambda r: -r[f"macro_giou_{p}"])
            for rank, r in enumerate(beam_rows, 1):
                r[f"rank_{p}"] = rank
        beam_rows.sort(key=lambda r: r["rank_strict"])
        write_csv(out / "beam_ranking.csv", beam_rows)

    print(f"\nwrote {out}", flush=True)


def write_csv(path, rows):
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
