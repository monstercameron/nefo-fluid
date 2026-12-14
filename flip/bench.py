"""Quality against GPU time of the classical pressure solvers on the tank's own systems (flip/dataset.py).

    python flip/bench.py [--data runs/debug/flip/data] [--out runs/debug/flip/bench] [--grids n20000 ...]

Every solver starts from the tank's warm start (the previous substep's q), as the tank does, unless "cold". Quality
(float64, against the exact PCG solution, median and worst over the grid's systems):
  rel_res   ||b - A q|| / ||b||
  vol_max   dt max |r|: the post-projection volume error of the worst cell per substep (fraction of the cell);
            after projection div u = (the volume-correction target) + r on every liquid cell (flip/verify.py checks
            this identity against the WGSL k_project), so the residual IS the compression the step leaves behind
  vol_rms   dt rms r
  err_A     ||q - q*||_A / ||q*||_A: the kinetic-energy error of the projected velocity
Time: one CUDA graph of the whole solve (warm-start copy + coarse operator build + sweeps), median of 200 replays.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
import poisson as P  # noqa: E402
import solvers as S  # noqa: E402

N_SWEEP = [5, 10, 20, 40, 80, 160, 320]
CONFIGS = (
    [("jacobi", dict(n=n, omega=1.0)) for n in N_SWEEP]
    + [("rbgs", dict(n=n, omega=1.0)) for n in N_SWEEP]
    + [("rbgs", dict(n=n, omega=1.7)) for n in N_SWEEP]
    + [("mg", dict(cycles=k, nu=1)) for k in (1, 2, 3, 4, 6, 8)]
    + [("mg", dict(cycles=k, nu=2)) for k in (1, 2, 3, 4, 6)]
    + [("pcg", dict(iters=n, precond="jacobi")) for n in (5, 10, 20, 40, 80, 160)]
    + [("pcg", dict(iters=n, precond="mg", nu=1)) for n in (1, 2, 3, 4, 6, 8, 12)]
    + [("rbgs", dict(n=40, omega=1.7, cold=True)), ("mg", dict(cycles=2, nu=1, cold=True)),
       ("mg", dict(cycles=4, nu=1, cold=True)), ("pcg", dict(iters=4, precond="mg", nu=1, cold=True))]
)


def label(method, kw):
    if method == "jacobi":
        s = f"Jacobi-{kw['n']}"
    elif method == "rbgs":
        s = f"{'SOR1.7' if kw['omega'] != 1.0 else 'RBGS'}-{kw['n']}"
    elif method == "mg":
        s = f"MG V({kw['nu']},{kw['nu']})x{kw['cycles']}"
    else:
        s = f"{'MGPCG' if kw['precond'] == 'mg' else 'JPCG'}-{kw['iters']}"
    return s + (" cold" if kw.get("cold") else "")


def metrics(sys64, q, q_ex, dt):
    q = q.to(torch.float64).reshape(q_ex.shape)
    b = sys64.b
    r = torch.where(sys64.liquid, b - P.apply_A(sys64, q), torch.zeros_like(b))
    e = q - q_ex
    nl = sys64.liquid.sum()
    eA = torch.sqrt((e * P.apply_A(sys64, e)).sum() / (q_ex * P.apply_A(sys64, q_ex)).sum().clamp(min=1e-300))
    return {"rel_res": float(r.norm() / b.norm().clamp(min=1e-300)), "vol_max": float(dt * r.abs().max()),
            "vol_rms": float(dt * torch.sqrt((r * r).sum() / nl)), "err_A": float(eA)}


def summarise(vals):
    out = {}
    for k in vals[0]:
        v = sorted(x[k] for x in vals)
        out[k] = {"median": v[len(v) // 2], "worst": v[-1]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/debug/flip/data")
    ap.add_argument("--out", default="runs/debug/flip/bench")
    ap.add_argument("--grids", nargs="*", default=["n20000", "n35000", "n50000", "n160000", "n400000"])
    ap.add_argument("--max-systems", type=int, default=24)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for tag in a.grids:
        g, items = dataset.load(Path(a.data) / f"{tag}.pt", dev="cuda")
        if len(items) > a.max_systems:
            step = len(items) / a.max_systems
            items = [items[int(i * step)] for i in range(a.max_systems)]
        sys64 = [it["sys"].to(dtype=torch.float64) for it in items]
        qex = [it["q_exact"].to(torch.float64) for it in items]
        gss = [S.GPUSystem(it["sys"], it["q_warm"]) for it in items]
        # timing system: the busiest state (largest rhs)
        ti = max(range(len(items)), key=lambda i: float(items[i]["sys"].rhs.abs().max()))
        rows = []
        base = {"warm start": summarise([metrics(s, it["q_warm"], qe, g.dt) for s, it, qe in zip(sys64, items, qex)]),
                "tank SOR-40 (WGSL)": summarise([metrics(s, it["q_sor"], qe, g.dt)
                                                  for s, it, qe in zip(sys64, items, qex)])}
        for method, kw in CONFIGS:
            vals = []
            for gs, s, qe in zip(gss, sys64, qex):
                q = gs.run(method, **kw)
                torch.cuda.synchronize()
                vals.append(metrics(s, q, qe, g.dt))
            ms, mn, _ = S.time_graph(lambda: gss[ti].run(method, **kw), reps=a.reps)
            row = {"label": label(method, kw), "method": method, **{k: v for k, v in kw.items()}, "ms": ms,
                   "ms_min": mn, **summarise(vals)}
            rows.append(row)
            print(f"{tag} {row['label']:>22s} {ms:7.3f} ms  rel_res {row['rel_res']['median']:.2e} "
                  f"vol_max {row['vol_max']['median']:.2e} (worst {row['vol_max']['worst']:.2e}) "
                  f"err_A {row['err_A']['median']:.2e}", flush=True)
        res = {"grid": [g.nx, g.ny, g.nz], "cells": g.nc, "dt": g.dt, "systems": len(items),
               "liquid_mean": float(sum(int(it["sys"].liquid.sum()) for it in items) / len(items)),
               "levels": [[L.nz, L.ny, L.nx] for L in gss[0].levels], "baselines": base, "rows": rows,
               "device": torch.cuda.get_device_name(0)}
        print(f"{tag} warm start: {base['warm start']['vol_max']['median']:.2e}; tank SOR-40: "
              f"{base['tank SOR-40 (WGSL)']['vol_max']['median']:.2e}", flush=True)
        (Path(a.out) / f"{tag}.json").write_text(json.dumps(res, indent=1), newline="\n")
        del gss


if __name__ == "__main__":
    main()
