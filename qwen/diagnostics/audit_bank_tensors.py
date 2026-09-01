"""Tensor-level audit of the GPTQ candidate bank. CPU only, no inference.

The question: are the bank's stored W4/W8 tensors what they claim to be, or was
the damage introduced when the bank was built?

Four independent checks per projection, all using the bank's OWN hash and
dequantization conventions (imported from qwen/gptq_candidates.py so they cannot
drift from the builder):

  1. PROVENANCE  the source BF16 weight in the pinned checkpoint hashes to the
                 manifest's source_weight_sha256
  2. INTEGRITY   dequantize(codes, scales) hashes to the manifest's w4/w8_sha256
  3. LEGALITY    codes lie inside the declared integer range, scales are finite
  4. FIDELITY    the bank's reconstruction error against an independently
                 computed symmetric-absmax W4 of the same source weight

Check 4 is comparative, not pass/fail: the bank is GPTQ, which perturbs weights
to reduce *output* error, so a modest weight-error premium over plain RTN is
expected and correct. A large premium is not.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gptq_candidates import tensor_sha256  # the builder's own convention

BANK = Path("/projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/gptq_projection_candidates")
MODEL = Path("/projectnb/rise-tower/eric1/GCQ/hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct"
             "/snapshots/89644892e4d85e24eaac8bacfd4f463576704203/model.safetensors")
QMAX = {4: 7, 8: 127}


def unpack_codes(path: Path, bits: int, numel: int, shape) -> torch.Tensor:
    raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if bits == 8:
        codes = raw.view(np.int8)[:numel]
    else:
        lo = (raw & 0x0F).astype(np.int8)
        hi = (raw >> 4).astype(np.int8)
        inter = np.empty(raw.size * 2, dtype=np.int8)
        inter[0::2] = lo
        inter[1::2] = hi
        codes = inter[:numel]
        codes = np.where(codes > 7, codes - 16, codes).astype(np.int8)
    return torch.from_numpy(codes.astype(np.int64).reshape(shape))


def load_scales(path: Path, out_f: int, groups: int) -> torch.Tensor:
    arr = np.frombuffer(path.read_bytes(), dtype="<f2").reshape(out_f, groups)
    return torch.from_numpy(arr.astype(np.float32))


def dequant(codes: torch.Tensor, scales: torch.Tensor, group: int, dtype) -> torch.Tensor:
    in_f = codes.shape[1]
    cols = torch.arange(in_f) // group
    return (codes.float() * scales[:, cols]).to(dtype)


def rtn_absmax(w: torch.Tensor, bits: int, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent symmetric signed absmax quantization -- the declared scheme."""
    out_f, in_f = w.shape
    g = -(-in_f // group)
    pad = g * group - in_f
    x = w.float()
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x = x.reshape(out_f, g, group)
    qmax = QMAX[bits]
    s = x.abs().amax(dim=2) / qmax
    s = torch.where(s > 0, s, torch.ones_like(s))
    codes = torch.clamp(torch.round(x / s.unsqueeze(2)), -qmax, qmax)
    q = (codes * s.unsqueeze(2)).reshape(out_f, g * group)[:, :in_f]
    return q.to(w.dtype), s


def relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a.float() - b.float()).norm().item()
    n = b.float().norm().item()
    return d / n if n > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0, help="audit only the first N projections")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "results" / "qwen" / "bank_tensor_audit.json"))
    args = ap.parse_args()

    man = json.loads((BANK / "manifest.json").read_text())
    rows = man["candidates"]
    group = man["recipe"]["group_size"]
    if args.limit:
        rows = rows[: args.limit]

    handle = safe_open(str(MODEL), framework="pt")
    results, fails = [], []
    for i, row in enumerate(rows):
        name = row["module_name"]
        out_f, in_f = row["shape"]
        w = handle.get_tensor(name + ".weight")
        assert tuple(w.shape) == (out_f, in_f), f"{name} shape {tuple(w.shape)} != {row['shape']}"

        rec = {"module_name": name, "shape": [out_f, in_f], "numel": row["numel"]}
        rec["provenance_ok"] = tensor_sha256(w) == row["source_weight_sha256"]

        for bits in (4, 8):
            arm = row[f"w{bits}"]
            codes = unpack_codes(BANK / arm["codes_file"], bits, row["numel"], (out_f, in_f))
            groups = -(-in_f // group)
            scales = load_scales(BANK / arm["scales_file"], out_f, groups)
            qdq = dequant(codes, scales, group, w.dtype)

            p = f"w{bits}"
            rec[f"{p}_integrity_ok"] = tensor_sha256(qdq) == arm["qdq_sha256"]
            rec[f"{p}_code_min"] = int(codes.min())
            rec[f"{p}_code_max"] = int(codes.max())
            rec[f"{p}_code_legal"] = bool(codes.min() >= -QMAX[bits] and codes.max() <= QMAX[bits])
            rec[f"{p}_scales_finite"] = bool(torch.isfinite(scales).all())
            rec[f"{p}_zero_scales"] = int((scales == 0).sum())

            q_rtn, s_rtn = rtn_absmax(w, bits, group)
            e_bank, e_rtn = relerr(qdq, w), relerr(q_rtn, w)
            rec[f"{p}_relerr_bank"] = e_bank
            rec[f"{p}_relerr_rtn"] = e_rtn
            rec[f"{p}_error_premium"] = (e_bank / e_rtn - 1.0) if e_rtn > 0 else float("nan")
            # do the stored scales agree with a plain absmax of the same weight?
            rec[f"{p}_scale_relerr_vs_absmax"] = relerr(scales, s_rtn)
            rec[f"{p}_saturated_frac"] = float((codes.abs() == QMAX[bits]).float().mean())

        for k in ("provenance_ok", "w4_integrity_ok", "w8_integrity_ok",
                  "w4_code_legal", "w8_code_legal"):
            if not rec[k]:
                fails.append((name, k))
        results.append(rec)
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)

    summary = {
        "n_projections": len(results),
        "provenance_failures": [n for n, k in fails if k == "provenance_ok"],
        "integrity_failures": [(n, k) for n, k in fails if "integrity" in k],
        "legality_failures": [(n, k) for n, k in fails if "legal" in k],
        "all_checks_pass": not fails,
    }
    for bits in (4, 8):
        prem = np.array([r[f"w{bits}_error_premium"] for r in results])
        summary[f"w{bits}_error_premium"] = {
            "min": float(prem.min()), "median": float(np.median(prem)),
            "mean": float(prem.mean()), "max": float(prem.max()),
            "frac_above_0.15": float((prem > 0.15).mean()),
        }
        sc = np.array([r[f"w{bits}_scale_relerr_vs_absmax"] for r in results])
        summary[f"w{bits}_scale_relerr_vs_absmax"] = {
            "min": float(sc.min()), "median": float(np.median(sc)), "max": float(sc.max())}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "projections": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
