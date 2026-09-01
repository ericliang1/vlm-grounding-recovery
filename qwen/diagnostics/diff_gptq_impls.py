"""Differential test: the bank's GPTQ against the v1 GPTQ, same weights, same Hessians.

No inference. Both implementations take an explicit (weight, Hessian) pair, so
supplying synthetic Hessians isolates the algorithm from the calibration data:

  identity   H = I            -- GPTQ degenerates to sequential error-feedback RTN
  diagonal   H = diag(d)      -- scaled columns, still no cross-column coupling
  correlated H = A^T A + eps  -- exercises the full Cholesky / error-propagation path

If the two agree on all three, the bank's construction code is equivalent to the
implementation that produced the v1 numbers, and the defect lies elsewhere
(the captured Hessians, materialization, or scoring). If they diverge, the bug
is inside bank construction and every number derived from the bank is suspect.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import torch
from safetensors.torch import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gptq_own
from gptq_candidates import GPTQRecipe, gptq_quantize_linear as bank_quantize

BANK = Path("/projectnb/rise-tower/eric1/GCQ/runs/gcq_upgrade/gptq_projection_candidates")
MODEL = Path("/projectnb/rise-tower/eric1/GCQ/hf_cache/hub/models--Qwen--Qwen3-VL-2B-Instruct"
             "/snapshots/89644892e4d85e24eaac8bacfd4f463576704203/model.safetensors")


def hessians(in_f: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    eye = torch.eye(in_f, dtype=torch.float32)
    d = torch.rand(in_f, generator=gen, dtype=torch.float32) * 4.0 + 0.25
    a = torch.randn(max(in_f // 2, 8), in_f, generator=gen, dtype=torch.float32)
    corr = (a.T @ a) / a.shape[0] + eye * 1e-3
    return {"identity": eye, "diagonal": torch.diag(d), "correlated": corr}


def relerr(a, b):
    n = b.float().norm().item()
    return (a.float() - b.float()).norm().item() / n if n > 0 else float("nan")


def main() -> int:
    man = json.loads((BANK / "manifest.json").read_text())
    recipe = GPTQRecipe()
    rows = {r["module_name"]: r for r in man["candidates"]}
    picks = [n for n in (
        "model.language_model.layers.15.self_attn.k_proj",
        "model.language_model.layers.15.self_attn.v_proj",
#        "model.language_model.layers.15.self_attn.q_proj",
#        "model.language_model.layers.0.self_attn.k_proj",
        "model.language_model.layers.26.self_attn.k_proj",
#        "model.language_model.layers.3.mlp.gate_proj",
    ) if n in rows]

    handle = safe_open(str(MODEL), framework="pt")
    gen = torch.Generator().manual_seed(0)
    out = []
    print(f"{'module':44} {'H':11} {'bits':>4} {'||bank-v1||/||W||':>18} {'maxabs':>10} "
          f"{'err_bank':>9} {'err_v1':>9}")
    for name in picks:
        in_f = rows[name]["shape"][1]
        w = handle.get_tensor(name + ".weight")
        for hname, h in hessians(in_f, gen).items():
            for bits in (4, 8):
                cand = bank_quantize(w, h.clone(), bits=bits, recipe=recipe)
                q_bank = cand.qdq.float()
                q_v1 = gptq_own.gptq_quantize_linear(w, h.clone(), bits,
                                                     group=recipe.group_size,
                                                     blocksize=recipe.block_size,
                                                     percdamp=recipe.percdamp).float()
                d = relerr(q_bank, w) and (q_bank - q_v1).norm().item() / w.float().norm().item()
                mx = (q_bank - q_v1).abs().max().item()
                eb, ev = relerr(q_bank, w), relerr(q_v1, w)
                short = name.replace("model.language_model.layers.", "L").replace(".self_attn.", ".")
                print(f"{short:44} {hname:11} {bits:4d} {d:18.3e} {mx:10.3e} {eb:9.5f} {ev:9.5f}")
                out.append({"module": name, "hessian": hname, "bits": bits,
                            "rel_disagreement": d, "max_abs_disagreement": mx,
                            "relerr_bank": eb, "relerr_v1": ev})
    p = Path(__file__).resolve().parents[2] / "results" / "qwen" / "gptq_impl_diff.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    worst = max(o["rel_disagreement"] for o in out)
    print(f"\nworst relative disagreement across all cases: {worst:.3e}")
    print("VERDICT:", "implementations AGREE (numerical noise only)" if worst < 1e-3
          else "implementations DIVERGE -- bank construction differs from v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
