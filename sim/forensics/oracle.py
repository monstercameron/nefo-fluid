"""Astra's round-6 mechanism test (review/astra-round6.md section 1): coherent vs disordered solver error, and the
causal coarse/fine oracle replacement. CPU, float64 reference, 600-1,000 particles.

Per scene (pool, u_tube, wave_tank; 60 Hz; learned stepper e5-b3-long K5 + Jacobi 1 as in the live viewer):
1. Freeze a state (pool after 1 s, U-tube at 2 s, wave tank mid-stroke at 1.2 s) and solve that one step with learned
   K = 3, 5, 10, 50, with Jacobi-30 (alpha 0.1), and with a tightly converged float64 reference x* (Gauss-Newton with
   preconditioned CG, line search on Phi, stop at residual RMS < 1e-3 m/s^2 or 60 GN steps). For e = x_K - x* and
   mass-weighted cell averages Q_l (cells of l = s..32s, split into fluid-connected components so nothing averages
   across the U-tube divider): V_l = |Q_l e|_M / (dt sqrt M), J_l = |(I - Q_l) e|_M / (dt sqrt M) (m/s), plus the
   residual r = grad Phi(x_K) split the same way and the residual work sum r.d.
2. Causal rollouts with the reference re-solved every step (float32 L-BFGS, exact.exact_solve with 1000 iterations,
   from the step's first guess; its residual RMS is reported. The float64 GN reference costs 350-1300 s per step, and
   6 GN steps warm-started from x_K did not get below the K5+J1 residual): base (K5+J1), exact (x*), coarse (x_K + Q_l(x* - x_K)),
   fine (x_K + (I - Q_l)(x* - x_K)), l = 4s. Pool: 1 s from the frozen state; U-tube and wave tank: from t = 0.
   Observables: pool agitation; U-tube signed arm-level difference, throat flux, first zero crossing; wave-tank
   surface elevation at gauges.

Usage (from sim/): FORENSICS_CPU=1 python forensics/oracle.py --scene pool [--phase static|rollout|all] [--l 4]
"""

import argparse
import dataclasses
import json
import math
import time

import torch
from torch.func import jvp, vjp, grad

from common import DEVICE, OUT, Episode, copy_state, learned_iteration_x, mechanical, network
from exact import exact_solve
from fluid import (
    NodeFields, Scene, StepData, build_pairs, compression, gauss_newton_diagonal, obstacle_distance, packed_clamp_box,
    packed_energy,
    pair_weights,
)
from scenarios import make
from solver import History, jacobi_iteration
from sweep import JACOBI_ALPHA, scene_at

HZ = 60
FREEZE = {"pool": 1.0, "u_tube": 2.0, "wave_tank": 1.2}
LEVELS = (1, 2, 4, 8, 16, 32)
ROLLOUT_LBFGS_ITERATIONS = 1000   # per-step rollout reference (float32 L-BFGS)


# ------------------------------------------------------------------ scenes and stepping

def build(name):
    if name == "pool":
        scene = scene_at(Scene(tank_width=1.0, blocks=[(0.0, 0.0, 1.0, 0.133, 0.0, 0.0)], spacing=0.0133,
                               jitter=0.05), HZ)
        return scene, None
    scenario = make(name, 800 if name == "u_tube" else 900, HZ)
    return scenario.scene, scenario


class Runner:
    """An episode plus its scenario clock (moving paddle: obstacle pose set to the end of the coming step)."""

    def __init__(self, name, ep=None, frame=0):
        self.name = name
        self.scene, self.scenario = build(name)
        self.ep = ep or Episode(self.scene, DEVICE, generator=torch.Generator().manual_seed(0))
        self.frame = frame
        self.pose()

    def pose(self):
        if self.scenario is not None and self.scenario.moving:
            self.ep.node_fields().set_obstacles(self.scenario.obstacles_at((self.frame + 1) / HZ))

    def clone(self):
        ep = copy_state(self.ep)
        return Runner(self.name, ep, self.frame)

    def finish(self, x):
        self.ep.candidate = packed_clamp_box(x, self.ep.node_fields())
        self.ep.finish_step()
        self.frame += 1
        self.pose()


@torch.no_grad()
def learned_solve(net, ep, k, jacobi):
    for _ in range(k):
        learned_iteration_x(net, ep)
    for _ in range(jacobi):
        jacobi_iteration(ep, JACOBI_ALPHA)
    return ep.candidate.clone()


# ------------------------------------------------------------------ float64 Gauss-Newton reference

def cast_fields(fields, dtype):
    values = {}
    for f in dataclasses.fields(fields):
        v = getattr(fields, f.name)
        values[f.name] = v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
    return NodeFields(**values)


def reference_solve(ep, tolerance=1e-3, max_steps=200, cg_iterations=200, start=None):
    """x* of the episode's current step from its first guess (or from `start`), float64. Returns (x* float32, residual
    RMS, GN steps)."""
    dt64 = torch.float64
    f = cast_fields(ep.node_fields(), dt64)
    s = ep.params.spacing
    x = (ep.candidate if start is None else start).to(dt64)
    x_n, inertial = ep.x.to(dt64), ep.inertial.to(dt64)
    zeros = torch.zeros(ep.n, dtype=dt64)

    def make_step(at):
        pairs = build_pairs(at, ep.params.h + 3.0 * s)
        return StepData(inertial, x_n, zeros, pairs, pair_weights(x_n, pairs, ep.params.h)), at.clone()

    step, anchor = make_step(x)

    def phi(y):
        return packed_energy(y, step, f).sum()

    def density(y):
        return (0.5 * f.k * compression(y, step.pairs, f).clamp_min(0).square()).sum()

    rad = 0.5 * f.spacing

    def other(y):
        """Phi without the density term (inertia, wall and obstacle penalties; these scenes have no viscosity)."""
        walls = ((rad - y[:, 0]).clamp_min(0).square() + (rad - (f.tank_width - y[:, 0])).clamp_min(0).square()
                 + (rad - y[:, 1]).clamp_min(0).square())
        if f.obstacles is not None:
            walls = walls + (rad - obstacle_distance(y, f)).clamp_min(0).square()
        return (0.5 / f.dt.square() * (y - inertial).square().sum(-1) + 0.5 * f.kw * walls).sum()

    grad_other = grad(other)
    rms = float("inf")
    for it in range(max_steps):
        if float((x - anchor).norm(dim=1).max()) > 1.4 * s:
            step, anchor = make_step(x)
            grad_other = grad(other)
        g = grad(phi)(x)
        rms = float(g.square().sum(1).mean().sqrt())
        if rms < tolerance:
            break
        c = compression(x, step.pairs, f)
        active = (c > 0).to(dt64)
        _, jac_t = vjp(lambda y: compression(y, step.pairs, f), x)

        def matvec(v):
            jv = jvp(lambda y: compression(y, step.pairs, f), (x,), (v,))[1]
            return jac_t(f.k * active * jv)[0] + jvp(grad_other, (x,), (v,))[1]

        diag = gauss_newton_diagonal(x, step, f)
        # PCG on H d = -g
        d = torch.zeros_like(x)
        res = -g
        z = res / diag
        p = z.clone()
        rz = float((res * z).sum())
        norm0 = float(res.norm())
        for _ in range(cg_iterations):
            hp = matvec(p)
            curvature = float((p * hp).sum())
            if curvature <= 0:
                break
            alpha = rz / curvature
            d = d + alpha * p
            res = res - alpha * hp
            if float(res.norm()) < 1e-3 * norm0:
                break
            z = res / diag
            rz_new = float((res * z).sum())
            p = z + (rz_new / rz) * p
            rz = rz_new
        if float((d * g).sum()) >= 0:
            d = -g / diag
        e0, slope, t = float(phi(x)), float((g * d).sum()), 1.0
        for _ in range(40):
            trial = x + t * d
            if float(phi(trial)) <= e0 + 1e-4 * t * slope:
                break
            t *= 0.5
        x = trial
    return x.to(torch.float32), rms, it


# ------------------------------------------------------------------ projections

def components(x, s, cell):
    """Per-particle component id: cell index x fluid connectivity (neighbours within 1.5 s in the same cell)."""
    ij = torch.div(x, cell, rounding_mode="floor").long()
    key = ij[:, 0] * 100000 + ij[:, 1]
    pairs = build_pairs(x, 1.5 * s)
    same = key[pairs[:, 0]] == key[pairs[:, 1]]
    a, b = pairs[same, 0], pairs[same, 1]
    label = torch.arange(len(x))
    while True:
        new = label.clone()
        new = new.scatter_reduce(0, a, label[b], "amin").scatter_reduce(0, b, label[a], "amin")
        if torch.equal(new, label):
            break
        label = new
    return torch.unique(label, return_inverse=True)[1]


def project(values, comp, mass=None):
    count = int(comp.max()) + 1
    m = torch.ones(len(values)) if mass is None else mass
    total = torch.zeros(count, values.shape[1]).index_add_(0, comp, values * m[:, None])
    weight = torch.zeros(count).index_add_(0, comp, m)
    return (total / weight[:, None])[comp]


def split_metrics(e, r, d, x, s, dt):
    out = {}
    n = len(e)
    for level in LEVELS:
        comp = components(x, s, level * s)
        qe, qr = project(e, comp), project(r, comp)
        out[f"{level}s"] = {
            "V": float(qe.square().sum().sqrt()) / dt / math.sqrt(n),
            "J": float((e - qe).square().sum().sqrt()) / dt / math.sqrt(n),
            "r_coarse_rms": float(qr.square().sum(1).mean().sqrt()),
            "r_fine_rms": float((r - qr).square().sum(1).mean().sqrt()),
            "cells": int(comp.max()) + 1,
        }
    out["e_rms_spacings"] = float(e.square().sum(1).mean().sqrt()) / s
    out["velocity_error_rms"] = float(e.square().sum(1).mean().sqrt()) / dt
    out["r_rms"] = float(r.square().sum(1).mean().sqrt())
    out["W_res_per_particle"] = float((r * d).sum()) / n
    return out


def grad_phi(ep, x):
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        pairs = build_pairs(x, ep.params.search_radius)
        step = StepData(ep.inertial, ep.x, torch.zeros(ep.n), pairs, pair_weights(ep.x, pairs, ep.params.h))
        (g,) = torch.autograd.grad(packed_energy(xg, step, ep.node_fields()).sum(), xg)
    return g


# ------------------------------------------------------------------ observables

def observe(runner):
    ep, s = runner.ep, runner.scene.spacing
    x, v = ep.x, ep.v
    out = {"t": round(runner.frame / HZ, 4), "E_mech": mechanical(ep), "rms_v": float(v.square().sum(1).mean().sqrt())}
    if runner.name == "u_tube":
        left = (x[:, 0] < 0.30) & (x[:, 1] > 0.13)
        right = (x[:, 0] > 0.60) & (x[:, 1] > 0.15)
        throat = (x[:, 0] > 0.30) & (x[:, 0] < 0.60)
        hl = 0.13 + float(left.sum()) * s * s / 0.30
        hr = 0.15 + float(right.sum()) * s * s / 0.30
        out.update({"level_diff": hl - hr, "throat_flux": float(v[throat, 0].sum()) * s * s})
    if runner.name == "wave_tank":
        gauges = {}
        for g in (0.5, 0.8, 1.1):
            near = (x[:, 0] - g).abs() < 1.5 * s
            gauges[str(g)] = float(torch.quantile(x[near, 1], 0.95)) if near.sum() > 3 else float("nan")
        out["gauges"] = gauges
    return out


def summarize_rollout(name, obs):
    tail = obs[-30:]
    out = {"agitation_last_0.5s": math.sqrt(sum(o["rms_v"] ** 2 for o in tail) / len(tail)),
           "E_mech_start_end": [obs[0]["E_mech"], obs[-1]["E_mech"]]}
    if name == "u_tube":
        diffs = [o["level_diff"] for o in obs]
        crossing = next((o["t"] for o, a, b in zip(obs[1:], diffs, diffs[1:]) if a * b < 0), None)
        out.update({"first_zero_crossing_s": crossing, "level_diff_min": min(diffs), "level_diff_end": diffs[-1],
                    "peak_throat_flux": max(abs(o["throat_flux"]) for o in obs)})
    if name == "wave_tank":
        for g in ("0.5", "0.8", "1.1"):
            h = [o["gauges"][g] for o in obs if not math.isnan(o["gauges"][g])]
            out[f"gauge_{g}_range"] = max(h) - min(h) if h else None
    return out


# ------------------------------------------------------------------ phases

def frozen_state(net, name):
    """Base learned rollout from t = 0 to the freeze time; returns (frozen runner, base observables)."""
    runner = Runner(name)
    obs = [observe(runner)]
    for _ in range(int(round(FREEZE[name] * HZ))):
        runner.finish(learned_solve(net, runner.ep, 5, 1))
        obs.append(observe(runner))
    return runner, obs


def phase_static(net, frozen):
    ep0 = frozen.ep
    t0 = time.time()
    x_star, rms, steps = reference_solve(ep0)
    out = {"reference": {"residual_rms": rms, "gn_steps": steps, "seconds": round(time.time() - t0, 1)}}
    s, dt = frozen.scene.spacing, ep0.params.dt
    for label, k, jac in (("K3", 3, 0), ("K5", 5, 0), ("K10", 10, 0), ("K50", 50, 0), ("K5+J1", 5, 1),
                          ("Jacobi30", 0, 30)):
        r = frozen.clone()
        xk = learned_solve(net, r.ep, k, jac)
        res = grad_phi(r.ep, xk)
        out[label] = split_metrics(xk - x_star, res, xk - r.ep.x, r.ep.x, s, dt)
    return out


def phase_rollout(net, name, start, mode, level, seconds):
    runner = start.clone()
    obs, ref_rms = [observe(runner)], []
    s = runner.scene.spacing
    for _ in range(int(round(seconds * HZ))):
        base = runner.clone() if mode != "base" else None
        xk = learned_solve(net, runner.ep, 5, 1)
        if mode != "base":
            # the reference from the same first guess (base is a copy taken before the learned iterations)
            _, x_star = exact_solve(base.ep, ROLLOUT_LBFGS_ITERATIONS)
            ref_rms.append(float(grad_phi(base.ep, x_star).square().sum(1).mean().sqrt()))
            if mode == "exact":
                xk = x_star
            else:
                comp = components(runner.ep.x, s, level * s)
                coarse = project(x_star - xk, comp)
                xk = xk + coarse if mode == "coarse" else xk + (x_star - xk - coarse)
        runner.finish(xk)
        obs.append(observe(runner))
    summary = summarize_rollout(name, obs)
    if ref_rms:
        summary["reference_residual_rms_median"] = sorted(ref_rms)[len(ref_rms) // 2]
        summary["reference_residual_rms_max"] = max(ref_rms)
    return {"summary": summary, "observations": obs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, choices=list(FREEZE))
    parser.add_argument("--phase", default="all", choices=["static", "rollout", "all", "timing"])
    parser.add_argument("--l", type=int, default=4)
    parser.add_argument("--modes", default="base,exact,coarse,fine")
    parser.add_argument("--model", default="e5-b3-long")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    net = network(args.model)
    suffix = f"_rollout_{args.modes.replace(',', '-')}" if args.phase == "rollout" else ""
    path = OUT / f"oracle_{args.scene}{suffix}.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    if args.phase == "timing":
        runner = Runner(args.scene)
        t0 = time.time()
        x, rms, steps = reference_solve(runner.ep)
        print(json.dumps({"n": runner.ep.n, "reference_seconds": round(time.time() - t0, 1), "residual_rms": rms,
                          "gn_steps": steps}), flush=True)
        return
    frozen, base_obs = frozen_state(net, args.scene)
    result["n"] = frozen.ep.n
    result["spacing"] = frozen.scene.spacing
    result["freeze_s"] = FREEZE[args.scene]
    result["base_to_freeze"] = summarize_rollout(args.scene, base_obs)
    if args.phase in ("static", "all"):
        result["static"] = phase_static(net, frozen)
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({"scene": args.scene, "static": {k: {kk: vv for kk, vv in v.items() if kk in
              ("1s", "4s", "16s", "32s", "r_rms", "velocity_error_rms", "residual_rms", "seconds")}
              for k, v in result["static"].items()}}), flush=True)
    if args.phase in ("rollout", "all"):
        start = frozen if args.scene == "pool" else Runner(args.scene)
        seconds = 1.0 if args.scene == "pool" else 1.2
        result.setdefault("rollouts", {})
        for mode in args.modes.split(","):
            t0 = time.time()
            out = phase_rollout(net, args.scene, start, mode, args.l, seconds)
            out["summary"]["seconds_wall"] = round(time.time() - t0, 1)
            result["rollouts"][f"{mode}_l{args.l}" if mode in ("coarse", "fine") else mode] = out
            path.write_text(json.dumps(result, indent=1))
            print(json.dumps({"scene": args.scene, "mode": mode, **out["summary"]}), flush=True)


if __name__ == "__main__":
    main()
