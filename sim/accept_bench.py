"""Energy-stable acceptance (sim/accept.py) and stiffness study bench. One JSON line per run.

Methods (--weights, comma-separated): a checkpoint path (K learned + J Jacobi per step, --ks x --jacobi), "jacobi"
(--jacobi-iters classical Jacobi iterations per step) or "exact" (exact_solve to convergence; records the residual).
Fixes (--modes): none; limiter (energy_bench's global limiter + damping 0.99, the live workaround); global (a);
local (b); rglobal / rlocal (2 Jacobi repair iterations first, then (a) / (b)).
Stiffness (--ratios): Scene.stiffness_ratio at the 200 Hz base step (3000 = default), kept physical at 60 Hz
(sweep.scene_at).

Scenes: dambreak, pool, drop (energy_bench's), pool_small (444 particles, tank a whole number of spacings; for the
exact solve), dam_small (345 particles), dam10k (the dam break at ~10K particles, for timing), wave_tank (scenarios.py, --count particles).

Per run (tail = the last --tail seconds):
  agitation / pos_agitation  m/s   RMS stored speed / RMS |x_{n+1} - x_n| / dt over the tail
  spray_pct, h_excess (J/kg, mean H over the tail minus g * rest height), h_injected (sum of H rises), injected
                                    (sum of mechanical-energy rises), compression: peak max, peak p99 (sampled)
  acceptance counters (accept.EnergyAcceptance.summary): rejected, repaired, local_ok, local_fallback, partial,
                                    fallback (alpha = 0: a quality failure), removed_* J/kg per mechanism
  limiter: removed_limit, removed_damp J/kg
  dam break: front_max / front_p95 at 0.5 s and 1.0 s (m) and the exact cache's values (trusted before ~0.6 s), plus
             energy_bench.phase_a (front_s, surge, ke_err, height_rmse)
  wave_tank: surface height (2nd-highest particle within 1.5 spacings of x) at x = 0.35 m and 0.8 m: std and
             p95 - p5 over 2-6 s; mean level over x = 0.3..0.95 m and 2-6 s; mass depth at 0.8 m (column count * s^2 /
             width: the level without inflation)
  ms_solve / ms_accept per step (CUDA-synchronised; Python overhead included); exact: max/mean residual
             max_i |g_i / D_i| in spacings and |g| / |g_0|.

Usage: python accept_bench.py --weights ../runs/fleet/e5-b3-long/weights.pt --ks 3,5 --jacobi 0,1
         --modes none,limiter,global,local --scenes dambreak,pool,drop --seconds 10 --output ../runs/x.jsonl
"""

import argparse
from dataclasses import replace
import json
import math
import time

import numpy as np
import torch

import energy_bench as eb
import scenarios
from accept import EnergyAcceptance
from bench import SCENES, isolated_fraction, load_network
from exact import exact_solve
from fluid import Scene, build_pairs, gauss_newton_diagonal, packed_clamp_box
from solver import accept_learned, jacobi_iteration, learned_iteration, sync
from sweep import JACOBI_ALPHA, scene_at

HZ = eb.HZ
G = eb.G
MODES = ("none", "limiter", "global", "local", "rglobal", "rlocal")
LIMITER_DAMP = 0.99
WAVE_PROBES = (0.35, 0.8)
WAVE_LEVEL = np.arange(0.3, 0.951, 0.05)
WAVE_WINDOW = (2.0, 6.0)


def build_scene(name, ratio, count):
    """(scene at 60 Hz with base stiffness ratio `ratio`, scenario or None)."""
    def at(base):
        return scene_at(replace(base, stiffness_ratio=ratio), HZ)
    if name == "dambreak":
        return at(SCENES["dambreak"]), None
    if name == "pool":
        return at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.25, 0.0, 0.0)], spacing=0.0133, jitter=0.01)), None
    if name == "drop":
        return at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.15, 0.0, 0.0), (0.55, 0.45, 0.5, 0.2, 0.0, -1.0)],
                        spacing=0.0133, jitter=0.01)), None
    if name == "pool_small":
        return at(Scene(tank_width=37 * 0.0133, blocks=[(0.0, 0.0, 37 * 0.0133, 12 * 0.0133, 0.0, 0.0)], spacing=0.0133,
                        jitter=0.01)), None
    if name == "dam_small":
        return at(Scene(tank_width=0.6, blocks=[(0.0, 0.0, 0.2, 0.3, 0.0, 0.0)], spacing=0.0133, jitter=0.05)), None
    if name == "dam10k":
        return at(replace(SCENES["dambreak"], spacing=0.0133 * math.sqrt(1800 / 10000))), None
    if name in scenarios.BUILDERS:
        scenario = scenarios.make(name, count)
        scenario.scene = at(scenario.scene)
        return scenario.scene, scenario
    raise ValueError(f"unknown scene {name!r}")


def surface(x, s, at):
    """Second-highest particle height within 1.5 spacings of x = at (robust to one spray particle)."""
    near = (x[:, 0] - at).abs() < 1.5 * s
    y = torch.where(near, x[:, 1], torch.full_like(x[:, 1], -1.0))
    return y.topk(2).values[1]


def make_step(method, network, k, jacobi, jacobi_iters, residuals):
    if method == "exact":
        def solve(ep):
            g0 = ep.energy_and_gradient()[1]
            _, x = exact_solve(ep, 1000)
            ep.candidate = x
            g = ep.energy_and_gradient(x)[1]
            diag = gauss_newton_diagonal(x, ep.step_data(), ep.node_fields())
            residuals.append((float((g / diag).norm(dim=1).max()) / ep.params.spacing,
                              float(g.norm() / g0.norm().clamp_min(1e-30))))
            ep.candidate = packed_clamp_box(x, ep.node_fields())
        return solve
    if method == "jacobi":
        def solve(ep):
            for _ in range(jacobi_iters):
                jacobi_iteration(ep, JACOBI_ALPHA)
        return solve

    def solve(ep):
        with torch.no_grad():
            for _ in range(k):
                proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
                accept_learned([ep], proposals, scales, grads)
        for _ in range(jacobi):
            jacobi_iteration(ep, JACOBI_ALPHA)
    return solve


def run(method, network, scene, scenario, name, k, jacobi, jacobi_iters, mode, seconds, tail_seconds, device,
        reference):
    ep = eb.Episode(scene, device, generator=torch.Generator().manual_seed(0))
    residuals = []
    solve = make_step(method, network, k, jacobi, jacobi_iters, residuals)
    acceptance = None
    if mode in ("global", "local", "rglobal", "rlocal"):
        acceptance = EnergyAcceptance(ep, mode.lstrip("r"), repair=2 if mode.startswith("r") else 0)
    moving = scenario is not None and scenario.moving
    m = eb.masses(ep)
    s = scene.spacing
    rest_h = ep.n * s ** 2 / scene.tank_width / 2
    steps, tail = int(round(seconds * HZ)), int(round(tail_seconds * HZ))
    energy, h_energy = [eb.mechanical(ep)], [eb.full_energy(ep)]
    speed2, pos_speed2, heights, spray = [], [], [], []
    comp_max, comp_p99 = [], []
    removed = {"limit": 0.0, "damp": 0.0}
    ms_solve, ms_accept = [], []
    is_dam = name == "dambreak"
    trajectory = [ep.x.cpu().numpy().astype(np.float64)] if is_dam else None
    wave = name == "wave_tank"
    probes, levels, depth = [], [], []
    diverged = None
    for step in range(1, steps + 1):
        if moving:
            ep.node_fields().set_obstacles(scenario.obstacles_at(step / HZ))
            ep.prepare_step()
            if acceptance is not None:
                acceptance.invalidate()   # books the paddle's pose work U(x_n, q_n+1) - U(x_n, q_n)
        start = ep.x.clone()
        sync()
        t0 = time.perf_counter()
        solve(ep)
        sync()
        t1 = time.perf_counter()
        if acceptance is not None:
            acceptance(ep)
            sync()
        t2 = time.perf_counter()
        ms_solve.append(1000 * (t1 - t0))
        ms_accept.append(1000 * (t2 - t1))
        ep.finish_step()
        if acceptance is not None:
            acceptance.committed(ep)
        if mode == "limiter":
            before = eb.kinetic(ep, m)
            ep.v.mul_(LIMITER_DAMP)
            removed["damp"] += before - eb.kinetic(ep, m)
            taken, _, _ = eb.limit_energy(ep, "global", energy[-1], 4.0)
            removed["limit"] += taken
            ep.prepare_step()
        if not torch.isfinite(ep.x).all() or float(ep.v.abs().max()) > 50:
            diverged = round(step / HZ, 3)
            break
        energy.append(eb.mechanical(ep))
        h_energy.append(eb.full_energy(ep))
        if is_dam and step <= eb.PHASE_A_STEPS:
            trajectory.append(ep.x.cpu().numpy().astype(np.float64))
        if step % 2 == 0 or step <= 2 * HZ:
            c = ep.state_compression()
            comp_max.append(float(c.max()))
            comp_p99.append(float(torch.quantile(c, 0.99)))
        if wave:
            t = step / HZ
            if WAVE_WINDOW[0] <= t <= WAVE_WINDOW[1]:
                probes.append([float(surface(ep.x, s, p)) for p in WAVE_PROBES])
                levels.append(float(torch.stack([surface(ep.x, s, float(c)) for c in WAVE_LEVEL]).mean()))
                count = int(((ep.x[:, 0] - 0.8).abs() < 1.5 * s).sum())
                depth.append(count * s * s / (3 * s))
        if step > steps - tail:
            speed2.append(float(ep.v.square().sum(1).mean()))
            pos_speed2.append(float(((ep.x - start) / ep.params.dt).square().sum(1).mean()))
            heights.append(float(ep.x[:, 1].mean()))
            if step % 10 == 0:
                spray.append(float(isolated_fraction(ep)))
    rises = [b - a for a, b in zip(energy, energy[1:]) if b > a]
    h_rises = [b - a for a, b in zip(h_energy, h_energy[1:]) if b > a]
    e_rest = G * rest_h
    ok = diverged is None
    row = {
        "n": ep.n, "diverged": diverged,
        "agitation": round(math.sqrt(np.mean(speed2)), 4) if ok else None,
        "pos_agitation": round(math.sqrt(np.mean(pos_speed2)), 4) if ok else None,
        "spray_pct": round(100 * float(np.mean(spray)), 2) if ok and spray else None,
        "height_plus": round(float(np.mean(heights)) - rest_h, 4) if ok else None,
        "injected": round(sum(rises), 4), "h_injected": round(sum(h_rises), 4),
        "h_excess": round(float(np.mean(h_energy[-tail:])) - e_rest, 4) if ok else None,
        "h_start": round(h_energy[0], 4), "h_end": round(h_energy[-1], 4),
        "comp_peak_max": round(max(comp_max), 4) if comp_max else None,
        "comp_peak_p99": round(max(comp_p99), 4) if comp_p99 else None,
        "comp_mean_p99": round(float(np.mean(comp_p99)), 4) if comp_p99 else None,
        "ms_solve": round(float(np.median(ms_solve)), 3), "ms_accept": round(float(np.median(ms_accept)), 3),
        "ms_accept_mean": round(float(np.mean(ms_accept)), 3), "ms_accept_p95": round(float(np.percentile(ms_accept, 95)), 3),
    }
    if mode == "limiter":
        row.update({f"removed_{key}": round(v, 4) for key, v in removed.items()})
    if acceptance is not None:
        row.update(acceptance.summary())
    if residuals:
        newton, relative = zip(*residuals)
        row.update({"resid_newton_max": round(max(newton), 6), "resid_newton_mean": round(float(np.mean(newton)), 6),
                    "resid_rel_max": float(f"{max(relative):.3g}"), "resid_rel_mean": float(f"{np.mean(relative):.3g}")})
    if is_dam and len(trajectory) > 60:
        positions = np.stack(trajectory)
        for frame, label in ((30, "05"), (60, "10")):
            row[f"front_max_{label}"] = round(float(positions[frame, :, 0].max()), 4)
            row[f"front_p95_{label}"] = round(float(np.percentile(positions[frame, :, 0], 95)), 4)
            if reference is not None:
                row[f"ref_front_max_{label}"] = round(float(reference[frame, :, 0].max()), 4)
                row[f"ref_front_p95_{label}"] = round(float(np.percentile(reference[frame, :, 0], 95)), 4)
        if reference is not None and len(positions) > eb.PHASE_A_STEPS:
            row.update(eb.phase_a(positions, reference, scene.tank_width, 1.0 / HZ))
    if wave and probes:
        p = np.array(probes)
        for idx, at in enumerate(WAVE_PROBES):
            row[f"wave_std_{at}"] = round(float(p[:, idx].std()), 4)
            row[f"wave_p2p_{at}"] = round(float(np.percentile(p[:, idx], 95) - np.percentile(p[:, idx], 5)), 4)
        row["wave_level"] = round(float(np.mean(levels)), 4)
        row["wave_mass_depth"] = round(float(np.mean(depth)), 4)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="checkpoints, 'jacobi' or 'exact' (comma-separated)")
    parser.add_argument("--ks", default="3,5")
    parser.add_argument("--jacobi", default="0,1")
    parser.add_argument("--jacobi-iters", type=int, default=30, help="iterations of the 'jacobi' method")
    parser.add_argument("--modes", default="none,limiter,global,local")
    parser.add_argument("--scenes", default="dambreak,pool,drop")
    parser.add_argument("--ratios", default="3000", help="base stiffness ratios")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--tail", type=float, default=3.0, help="tail window in seconds")
    parser.add_argument("--count", type=int, default=1800, help="particles in a scenarios.py scene")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modes = args.modes.split(",")
    for mode in modes:
        if mode not in MODES:
            parser.error(f"--modes: unknown {mode!r}")
    reference = eb.load_reference()
    shipped = eb.ROOT / "runs" / "ckpt" / eb.REFERENCE_NAME   # the fleet package ships the cache here
    if reference is None and shipped.exists():
        reference = np.load(shipped, allow_pickle=True)["positions"].astype(np.float64)
    out = open(args.output, "a") if args.output else None
    for weights in args.weights.split(","):
        if weights in ("jacobi", "exact"):
            method, network, model, combos = weights, None, weights, [(0, args.jacobi_iters if weights == "jacobi" else 0)]
        else:
            method, network = "learned", load_network(weights, device)
            eb.apply_variant(network, "plain")
            model = weights.rstrip("/").split("/")[-2]
            combos = [(int(k), int(j)) for k in args.ks.split(",") for j in args.jacobi.split(",")]
        for k, jacobi in combos:
            for ratio in [float(r) for r in args.ratios.split(",")]:
                for mode in modes:
                    for name in args.scenes.split(","):
                        scene, scenario = build_scene(name, ratio, args.count)
                        ref = reference if name == "dambreak" and ratio == 3000 else None
                        row = run(method, network, scene, scenario, name, k, jacobi, args.jacobi_iters, mode,
                                  args.seconds, args.tail, device, ref)
                        row = {"model": model, "scene": name, "K": k, "J": jacobi, "ratio": ratio, "mode": mode,
                               "seconds": args.seconds, "tail": args.tail, **row}
                        print(json.dumps(row), flush=True)
                        if out:
                            out.write(json.dumps(row) + "\n")
                            out.flush()


if __name__ == "__main__":
    main()
