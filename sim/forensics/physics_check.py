"""Physics-side checks before blaming the weights (coordinator questions a, b):

--part cache : the cached exact dam-break reference (runs/fleet/reference-cache/exact2_..._jitter0.05.npz). Rebuild
               v = dx/dt from the saved positions, rebuild each step's incremental potential, and evaluate at the
               saved x_{n+1}: the residual r = grad Phi (per-particle RMS, m/s^2) and the energy identity
               dH = W_res - D_num - D_visc - Gap (common.py). r = 0 for a converged step.
--part small : a 450-particle dam break solved to tight convergence (float64, L-BFGS to 1e-13 relative change) for
               1.5 s, with the same identity per step: can a converged implicit-Euler minimiser raise H, or E_mech?

Usage (from sim/): python forensics/physics_check.py --part cache|small
"""

import argparse
import json
from dataclasses import replace

import numpy as np
import torch

from common import DEVICE, OUT, ROOT, dam_scene
from exact import exact_solve
from fluid import GRAVITY, Params, Scene, StepData, build_pairs, inertial_target, packed_clamp_box, packed_energy, \
    pair_weights, NodeFields
from solver import Episode, stored_energy
from sweep import scene_at


def identity(x0, v0, x1, params, fields):
    """Energy identity terms for one step x0 -> x1 (sums over unit-mass particles) and the residual stats."""
    dt = params.dt
    pairs = build_pairs(x1, params.search_radius)
    weight = pair_weights(x0, pairs, params.h)
    inertial = inertial_target(x0, v0, params)
    step = StepData(inertial, x0, torch.zeros(len(x0), device=x0.device), pairs, weight)
    with torch.enable_grad():
        xg = x1.detach().requires_grad_(True)
        phi = packed_energy(xg, step, fields)
        (r,) = torch.autograd.grad(phi.sum(), xg)
    d = x1 - x0
    v1 = d / dt
    def H(x, v):
        ke, pe, u, _ = stored_energy(x, v, build_pairs(x, params.h), fields)
        return float(ke), float(pe), float(u)
    ke0, pe0, u0 = H(x0, v0)
    ke1, pe1, u1 = H(x1, v1)
    visc = 0.0
    if params.viscosity:
        i, j = pairs[:, 0], pairs[:, 1]
        visc = float((params.viscosity / dt * weight * (d[i] - d[j]).square().sum(-1)).sum())
    grad_u = r - (x1 - inertial) / dt ** 2
    n = len(x0)
    w_res = float((r * d).sum())
    gap = float((grad_u * d).sum()) - visc - (u1 - u0)

    def walls(x):
        rad = 0.5 * fields.spacing
        return 0.5 * fields.kw * ((rad - x[:, 0]).clamp_min(0).square() + (rad - (fields.tank_width - x[:, 0]))
                                  .clamp_min(0).square() + (rad - x[:, 1]).clamp_min(0).square())

    with torch.enable_grad():
        xg = x1.detach().requires_grad_(True)
        (gw,) = torch.autograd.grad(walls(xg).sum(), xg)
    gap_wall = float((gw * d).sum()) - float(walls(x1).sum() - walls(x0).sum())
    # residual at the step's first guess (x0 + dt v0): the unsolved scale the solver started from
    with torch.enable_grad():
        xg = (x0 + dt * v0).detach().requires_grad_(True)
        (r0,) = torch.autograd.grad(packed_energy(xg, step, fields).sum(), xg)
    return {
        "r0_rms": float(r0.square().sum(1).mean().sqrt()), "Gap_wall": gap_wall / n, "Gap_density": (gap - gap_wall) / n,
        "W_res_top1pct_share": float((r * d).sum(1).sort(descending=True).values[: max(1, n // 100)].sum()) / max(w_res, 1e-30),
        "r_rms": float(r.square().sum(1).mean().sqrt()), "r_max": float(r.norm(dim=1).max()),
        "dH": ((ke1 + pe1 + u1) - (ke0 + pe0 + u0)) / n, "dE_mech": ((ke1 + pe1) - (ke0 + pe0)) / n,
        "dU": (u1 - u0) / n, "W_res": w_res / n, "D_num": float(0.5 * (v1 - v0).square().sum()) / n,
        "D_visc": visc / n, "Gap": gap / n, "E_mech": (ke1 + pe1) / n, "H": (ke1 + pe1 + u1) / n,
        "closure": ((ke1 + pe1 + u1) - (ke0 + pe0 + u0) - (w_res - 0.5 * float((v1 - v0).square().sum()) - visc - gap)) / n,
    }


def summarize(rows, label):
    keys = ["dH", "dE_mech", "dU", "W_res", "D_num", "Gap", "Gap_wall", "Gap_density", "closure"]
    out = {"label": label, "steps": len(rows)}
    for k in keys:
        a = np.array([r[k] for r in rows])
        out[k] = {"sum": float(a.sum()), "sum_pos": float(a[a > 0].sum()), "n_pos": int((a > 0).sum())}
    out["r_rms_median"] = float(np.median([r["r_rms"] for r in rows]))
    out["r_rms_max"] = float(np.max([r["r_rms"] for r in rows]))
    return out


@torch.no_grad()
def part_cache():
    path = ROOT / "runs/fleet/reference-cache/exact2_dambreak_60hz_120steps_every1_jitter0.05.npz"
    data = np.load(path, allow_pickle=True)
    pos = torch.tensor(data["positions"], device=DEVICE, dtype=torch.float32)
    scene = dam_scene()
    params = Params.from_scene(scene)
    fields = NodeFields.build([params], [pos.shape[1]], DEVICE)
    dt = params.dt
    rows = []
    v0 = torch.zeros_like(pos[0])
    for n in range(len(pos) - 1):
        x0, x1 = pos[n], pos[n + 1]
        row = identity(x0, v0, x1, params, fields)
        row["t"] = round((n + 1) * dt, 4)
        rows.append(row)
        v0 = (x1 - x0) / dt
    # residual scale for comparison: |grad Phi| at the step's first guess x0 + dt v0 is the "unsolved" residual
    for n in (30, 60, 90):
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[n].items()}))
    report = {"cache": summarize(rows, "cached exact2 dam break"),
              "by_window": {f"{a}-{b}s": summarize([r for r in rows if a < r["t"] <= b], f"{a}-{b}s")
                            for a, b in ((0, 0.5), (0.5, 1.0), (1.0, 2.0))},
              "rows": rows}
    (OUT / "physics_cache.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


def newton_solve(ep, tolerance=1e-6, max_iterations=30):
    """Saddle-free Newton on the step energy (dense Hessian; small scenes only), from the episode's first guess,
    to per-particle RMS residual < tolerance (m/s^2). Returns x, iterations, final residual RMS, the minimum
    eigenvalue of Hess Phi and of Hess U (= Hess Phi - I/dt^2) at x, both in units of 1/dt^2."""
    fields = ep.node_fields()
    s, dt = ep.params.spacing, ep.params.dt
    x = ep.candidate.clone()
    ep.pairs = build_pairs(x, ep.params.h + 3.0 * s)
    ep.pair_weight = pair_weights(ep.x, ep.pairs, ep.params.h)
    anchor = x.clone()

    def f(flat):
        return packed_energy(flat.view(-1, 2), ep.step_data(), fields).sum()

    for it in range(max_iterations):
        if float((x - anchor).norm(dim=1).max()) > 1.4 * s:
            ep.pairs = build_pairs(x, ep.params.h + 3.0 * s)
            ep.pair_weight = pair_weights(ep.x, ep.pairs, ep.params.h)
            anchor = x.clone()
        with torch.enable_grad():
            flat = x.flatten().detach().requires_grad_(True)
            (g,) = torch.autograd.grad(f(flat), flat)
        rms = float(g.view(-1, 2).square().sum(1).mean().sqrt())
        if rms < tolerance:
            break
        hess = torch.autograd.functional.hessian(f, x.flatten(), vectorize=True)
        lam, vec = torch.linalg.eigh(0.5 * (hess + hess.T))
        lam = lam.abs().clamp_min(1e-3 / dt ** 2)
        direction = -(vec @ ((vec.T @ g) / lam))
        e0, t = float(f(x.flatten())), 1.0
        slope = float(g @ direction)
        for _ in range(50):
            trial = x + t * direction.view(-1, 2)
            if float(f(trial.flatten())) <= e0 + 1e-4 * t * slope:
                break
            t *= 0.5
        x = trial
    hess = torch.autograd.functional.hessian(f, x.flatten(), vectorize=True)
    lam = torch.linalg.eigvalsh(0.5 * (hess + hess.T))
    return x, it, rms, float(lam.min()) * dt ** 2, float(lam.min()) * dt ** 2 - 1.0


def newton_rollout(ep, steps, every=5):
    fields = ep.node_fields()
    rows = []
    for s in range(steps):
        x0, v0 = ep.x.clone(), ep.v.clone()
        x, iterations, rms, min_eig_phi, min_eig_u = newton_solve(ep, tolerance=1e-7)
        unclamped = x.clone()
        ep.candidate = packed_clamp_box(x, fields)
        row = identity(x0, v0, ep.candidate, ep.params, fields)
        row.update({"t": round((s + 1) * ep.params.dt, 4), "iterations": iterations, "converged": rms < 1e-7,
                    "min_eig_hess_phi_dt2": min_eig_phi, "min_eig_hess_U_dt2": min_eig_u,
                    "rms_v": float((((ep.candidate - x0) / ep.params.dt).square().sum(1).mean()).sqrt()),
                    "clamp_move_max": float((ep.candidate - unclamped).norm(dim=1).max()) / ep.params.spacing})
        rows.append(row)
        ep.finish_step()
        if s % every == 0:
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()
                              if k in ("t", "iterations", "converged", "r_rms", "dH", "dE_mech", "W_res", "D_num",
                                       "Gap", "Gap_density", "min_eig_hess_phi_dt2", "min_eig_hess_U_dt2", "rms_v")}),
                  flush=True)
    return rows


def episode64(scene):
    ep = Episode(scene, DEVICE, generator=torch.Generator().manual_seed(0))
    ep.x, ep.v, ep.previous_v = ep.x.double(), ep.v.double(), ep.previous_v.double()
    ep.pressure = ep.pressure.double()
    ep.prepare_step()
    return ep


@torch.no_grad()
def part_small():
    """Newton-converged (float64, residual RMS < 1e-7 m/s^2) steps on small scenes, CPU:
    pool_rest   : 270-particle pool relaxed quasi-statically (v reset to 0 after every converged step), then 60
                  free steps from rest; Hess U min eigenvalue at rest
    pool_slosh  : the relaxed pool given a 0.3 m/s horizontal sloshing velocity, 90 free steps
    dam         : 300-particle dam break from the jittered column, 60 steps (convergence flagged per step)"""
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(6)
    report = {}
    pool = scene_at(Scene(tank_width=0.6, blocks=[(0.0, 0.0, 0.6, 0.08, 0.0, 0.0)], spacing=0.0133, jitter=0.01), 60)
    ep = episode64(pool)
    for k in range(40):
        start = ep.x.clone()
        x, it, rms, eig_phi, eig_u = newton_solve(ep, tolerance=1e-7)
        ep.candidate = packed_clamp_box(x, ep.node_fields())
        ep.finish_step()
        move = float((ep.x - start).norm(dim=1).max()) / pool.spacing
        ep.v.zero_(); ep.previous_v.zero_(); ep.prepare_step()
        if k % 5 == 0:
            print(json.dumps({"relax": k, "move_sp": move, "rms": rms, "eig_phi": eig_phi, "eig_u": eig_u}), flush=True)
        if move < 1e-7:
            break
    report["pool_relax"] = {"steps": k + 1, "last_move_sp": move, "min_eig_hess_U_dt2_at_rest": eig_u,
                            "min_eig_hess_phi_dt2_at_rest": eig_phi}
    rest_x = ep.x.clone()
    print(json.dumps(report["pool_relax"]), flush=True)
    rows = newton_rollout(ep, 30, 5)
    report["pool_rest"] = summarize(rows, f"{ep.n}-particle relaxed pool, 30 Newton steps from rest")
    report["pool_rest"]["rms_v_end"] = rows[-1]["rms_v"]
    ep = episode64(pool)
    ep.x = rest_x.clone()
    ep.v = torch.stack((0.3 * torch.cos(torch.pi * ep.x[:, 0] / pool.tank_width), torch.zeros(ep.n)), 1)
    ep.previous_v = ep.v.clone()
    ep.prepare_step()
    rows_slosh = newton_rollout(ep, 45, 5)
    report["pool_slosh"] = summarize(rows_slosh, "relaxed pool + 0.3 m/s slosh, 45 Newton steps")
    report["pool_slosh"]["H_start_end"] = [rows_slosh[0]["H"] - rows_slosh[0]["dH"], rows_slosh[-1]["H"]]
    dam = scene_at(Scene(tank_width=0.6, blocks=[(0.0, 0.0, 0.2, 0.27, 0.0, 0.0)], spacing=0.0133, jitter=0.05), 60)
    rows_dam = newton_rollout(episode64(dam), 40, 5)
    report["dam"] = summarize(rows_dam, "300-particle dam break, Newton steps")
    report["dam"]["converged_steps"] = sum(r["converged"] for r in rows_dam)
    converged = [r for r in rows_dam if r["converged"]]
    report["dam_converged_only"] = summarize(converged, "dam break, converged steps only") if converged else None
    report["rows"] = {"pool_rest": rows, "pool_slosh": rows_slosh, "dam": rows_dam}
    (OUT / "physics_small.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=["cache", "small"])
    args = parser.parse_args()
    if args.part == "cache":
        part_cache()
    else:
        part_small()
