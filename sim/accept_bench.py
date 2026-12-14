"""Energy-stable acceptance (sim/accept.py) and stiffness study bench. One JSON line per run.

Methods (--weights, comma-separated): a checkpoint path (K learned + J Jacobi per step, --ks x --jacobi), "jacobi"
(--jacobi-iters classical Jacobi iterations per step), "exact" (exact.exact_solve, float32; records the residual) or
"exact64" (exact64_solve: float64, diagonal refreshed every 25 iterations, residual stop ||D^-1/2 g||_inf < 1e-8 m/s;
records convergence, the post-solve clamp distance and the energy identity dH = r.dx - |dv|^2/2 - B_U per step).
Fixes (--modes): none; limiter (energy_bench's global limiter + damping 0.99, the live workaround); global (a);
local (b); rglobal / rlocal (2 Jacobi repair iterations first, then (a) / (b)).
Stiffness (--ratios): Scene.stiffness_ratio at the 200 Hz base step (3000 = default), kept physical at 60 Hz
(sweep.scene_at), so the effective 60 Hz ratio is (200/60)^2 = 11.1x larger (rows: ratio_eff, k = ratio_eff s^2/dt^2,
c_s = sqrt(k) m/s, hydro_c_025m = g * 0.25 m / k, the hydrostatic compression at 0.25 m depth). k scales with s^2.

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
  wave_tank: per column (3 spacings either side of x) the mass depth (count * s^2 / width: height without inflation
             or spray) and the bulk top (highest particle with >= 3 neighbours within 1.5 spacings). At x = 0.35 m and
             0.8 m: std and p95 - p5 of the mass depth over 2-6 s (wave amplitude), mean depth and top; over x =
             0.3..0.95 m: mean mass depth, mean bulk top (wave_level) and wave_inflation = level / depth - 1
  ms_solve / ms_accept per step (CUDA-synchronised; Python overhead included); exact: max/mean residual
             max_i |g_i / D_i| in spacings and |g| / |g_0|.

Usage: python accept_bench.py --weights ../runs/fleet/e5-b3-long/weights.pt --ks 3,5 --jacobi 0,1
         --modes none,limiter,global,local --scenes dambreak,pool,drop --seconds 10 --output ../runs/x.jsonl
"""

import argparse
from dataclasses import fields, replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import energy_bench as eb
import scenarios
from accept import EnergyAcceptance
from bench import SCENES, isolated_fraction, load_network
from exact import PAIR_MARGIN, exact_solve
from fluid import (GRAVITY, Scene, StepData, build_pairs, gauss_newton_diagonal, packed_clamp_box, packed_energy,
                   pair_weights)
from solver import accept_learned, jacobi_iteration, learned_iteration, sync
from sweep import JACOBI_ALPHA, scene_at

HERE = Path(__file__).resolve().parent
HZ = eb.HZ
G = eb.G
MODES = ("none", "limiter", "global", "local", "rglobal", "rlocal")
LIMITER_DAMP = 0.99
WAVE_PROBES = (0.35, 0.8)
WAVE_LEVEL = np.arange(0.3, 0.951, 0.05)
WAVE_WINDOW = (2.0, 6.0)
EXACT64_ITERATIONS = 1500     # cap per step; unconverged steps are counted (residual >= tolerance)
EXACT64_TOLERANCE = 1e-8      # ||D^-1/2 g||_inf, m/s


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


def column(x, s, at):
    """(mass depth, bulk top) of the column within 3 spacings of x = at. Mass depth = count * s^2 / width: the water
    height without inflation or spray. Bulk top: the top (centre + s/2) of the highest column particle with at least 3
    neighbours within 1.5 spacings (spray and lone droplets excluded); bulk top / mass depth - 1 is the inflation."""
    near = (x[:, 0] - at).abs() < 3 * s
    depth = float(near.sum()) * s / 6
    column_x = x[near]
    around = x[(x[:, 0] - at).abs() < 4.5 * s]
    if len(column_x) == 0:
        return depth, 0.0
    neighbours = (torch.cdist(column_x, around) < 1.5 * s).sum(1) - 1
    bulk = column_x[neighbours >= 3]
    return depth, float(bulk[:, 1].max()) + 0.5 * s if len(bulk) else 0.0   # top of the particle, not its centre


def as_double(obj):
    """Copy of a NodeFields / StepData with every floating tensor in float64."""
    return replace(obj, **{f.name: getattr(obj, f.name).double() for f in fields(obj)
                           if torch.is_tensor(getattr(obj, f.name)) and getattr(obj, f.name).is_floating_point()})


def exact64_solve(ep, max_iterations=None, tolerance=EXACT64_TOLERANCE, history_size=40):
    """Float64 control of the exact step (Gemini round 6, section 5): exact.exact_solve's preconditioned L-BFGS with
    Armijo backtracking, but in float64, with the Gauss-Newton diagonal (the L-BFGS initial Hessian; history kept)
    refreshed every 25 iterations, and stopping on
    the residual ||D^-1/2 g||_inf < tolerance (m/s: D ~ 1/dt^2, g ~ dx/dt^2) instead of on the energy change.
    Returns (x float64, final ||D^-1/2 g||_inf, iterations)."""
    max_iterations = max_iterations or EXACT64_ITERATIONS
    spacing, h = ep.params.spacing, ep.params.h
    f = as_double(ep.node_fields())
    x = ep.candidate.detach().double()

    def rebuild(x):
        ep.pairs = build_pairs(x.float(), h + PAIR_MARGIN * spacing)
        ep.pair_weight = pair_weights(ep.x, ep.pairs, h)
        return as_double(ep.step_data()), x.clone()

    def energy_grad(x, step):
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            e = packed_energy(xg, step, f)[0]
            (g,) = torch.autograd.grad(e, xg)
        return e.detach(), g

    step, anchor = rebuild(x)
    energy, grad = energy_grad(x, step)
    history, iterations, residual = [], 0, float("inf")
    while iterations < max_iterations:
        if iterations % 25 == 0:
            diagonal = gauss_newton_diagonal(x, step, f).clamp_min(1e-12)
            inverse = 1.0 / diagonal
        residual = float((grad / diagonal.sqrt()).abs().max())
        if residual < tolerance:
            break
        q, alphas = grad.clone(), []
        for s_, y_, rho in reversed(history):
            a = rho * (s_ * q).sum()
            alphas.append(a)
            q -= a * y_
        r = inverse * q
        for (s_, y_, rho), a in zip(history, reversed(alphas)):
            r += s_ * (a - rho * (y_ * r).sum())
        direction = -r
        slope = float((grad * direction).sum())
        if slope >= 0:
            history.clear()
            direction = -inverse * grad
            slope = float((grad * direction).sum())
        t = 1.0
        for _ in range(60):
            new_energy = packed_energy(x + t * direction, step, f)[0]
            if float(new_energy) <= float(energy) + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            break                                   # no decrease even in float64: report the residual
        move = t * direction
        x = x + move
        iterations += 1
        if float((x - anchor).norm(dim=1).max()) > 0.45 * PAIR_MARGIN * spacing:
            step, anchor = rebuild(x)
            history.clear()
            energy, grad = energy_grad(x, step)
            continue
        new_energy, new_grad = energy_grad(x, step)
        y_ = new_grad - grad
        sy = float((move * y_).sum())
        if sy > 1e-30:
            history.append((move, y_, 1.0 / sy))
            history = history[-history_size:]
        energy, grad = new_energy, new_grad
    return x, residual, iterations


def energy_identity(ep, x_new):
    """Gemini round 6 identity terms (float64, J/kg) of the step x_n -> x_new (viscosity 0, no pressure):
    dH = r . dx - |dv|^2 / 2 - B_U, with r = grad E_step(x_new) and B_U = U(x_n) - U(x_new) + grad U(x_new) . dx."""
    f = as_double(ep.node_fields())
    x_n, v_n, dt = ep.x.double(), ep.v.double(), ep.params.dt
    x_new = x_new.double()
    reach = float((x_new - x_n).norm(dim=1).max())
    pairs = build_pairs(x_n.float(), ep.params.h + 2 * reach + ep.params.spacing)   # holds every pair < h at both
    zeros = torch.zeros(len(pairs), dtype=torch.float64, device=x_n.device)
    pressure = torch.zeros(len(x_n), dtype=torch.float64, device=x_n.device)
    inertial = x_n + dt * v_n + dt * dt * x_n.new_tensor([0.0, -GRAVITY])

    def value_grad(x, step):
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            e = packed_energy(xg, step, f)[0]
            (g,) = torch.autograd.grad(e, xg)
        return e.detach(), g

    def potential(x):     # U_int(x): packed_energy with inertia and viscosity switched off
        return value_grad(x, StepData(x, x, pressure, pairs, zeros))

    _, r = value_grad(x_new, StepData(inertial, x_n, pressure, pairs, zeros))
    u_n, _ = potential(x_n)
    u_new, grad_u = potential(x_new)
    dx = x_new - x_n
    v_new = dx / dt
    mass = len(x_n)
    kinetic = lambda v: 0.5 * float(v.square().sum())
    grav = lambda x: GRAVITY * float(x[:, 1].sum())
    d_h = kinetic(v_new) + grav(x_new) + float(u_new) - kinetic(v_n) - grav(x_n) - float(u_n)
    work = float((r * dx).sum())
    dv = kinetic(v_new - v_n)
    bregman = float(u_n - u_new + (grad_u * dx).sum())
    return {"dH": d_h / mass, "r_dx": work / mass, "half_dv2": dv / mass, "B_U": bregman / mass,
            "identity_err": (d_h - (work - dv - bregman)) / mass}


def make_step(method, network, k, jacobi, jacobi_iters, residuals):
    if method == "exact64":
        def solve(ep):
            x, residual, iterations = exact64_solve(ep)
            terms = energy_identity(ep, x)
            box = packed_clamp_box(x.float(), ep.node_fields())
            clamp = float((box.double() - x).norm(dim=1).max()) / ep.params.spacing
            residuals.append({"resid": residual, "iters": iterations, "clamp_spacings": clamp, **terms})
            ep.candidate = box
        return solve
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
    probes, levels = [], []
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
                probes.append([value for p in WAVE_PROBES for value in column(ep.x, s, p)])
                levels.append([column(ep.x, s, float(c)) for c in WAVE_LEVEL])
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
        "n": ep.n, "diverged": diverged, "ratio_eff": round(scene.stiffness_ratio, 2), "k": round(ep.params.k, 2),
        "c_s": round(math.sqrt(ep.params.k), 3), "hydro_c_025m": round(G * 0.25 / ep.params.k, 5),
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
    if residuals and isinstance(residuals[0], dict):   # exact64: convergence and the energy-identity terms
        col = {key: np.array([r[key] for r in residuals]) for key in residuals[0]}
        rise = col["dH"] > 0
        row.update({
            "resid_max": float(f"{col['resid'].max():.3g}"), "resid_median": float(f"{np.median(col['resid']):.3g}"),
            "unconverged_steps": int((col["resid"] >= EXACT64_TOLERANCE).sum()), "iters_mean": round(float(col["iters"].mean()), 1),
            "iters_max": int(col["iters"].max()), "clamp_max_spacings": round(float(col["clamp_spacings"].max()), 5),
            "dH_rise_steps": int(rise.sum()), "dH_rise_sum": round(float(col["dH"][rise].sum()), 6),
            "r_dx_on_rises": round(float(col["r_dx"][rise].sum()), 6),
            "minus_B_U_on_rises": round(float(-col["B_U"][rise].sum()), 6),
            "identity_err_max": float(f"{np.abs(col['identity_err']).max():.3g}"),
            "steps": {key: [float(f"{v:.4g}") for v in col[key]] for key in ("dH", "r_dx", "half_dv2", "B_U", "resid")},
        })
    elif residuals:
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
        p = np.array(probes)            # (frames, 2 * probes): depth, bulk top per probe
        for idx, at in enumerate(WAVE_PROBES):
            depth, top = p[:, 2 * idx], p[:, 2 * idx + 1]
            row[f"wave_std_{at}"] = round(float(depth.std()), 4)
            row[f"wave_p2p_{at}"] = round(float(np.percentile(depth, 95) - np.percentile(depth, 5)), 4)
            row[f"wave_depth_{at}"] = round(float(depth.mean()), 4)
            row[f"wave_top_{at}"] = round(float(top.mean()), 4)
        level = np.array(levels)        # (frames, columns, 2)
        row["wave_mass_depth"] = round(float(level[..., 0].mean()), 4)
        row["wave_level"] = round(float(level[..., 1].mean()), 4)
        row["wave_inflation"] = round(float(level[..., 1].mean() / level[..., 0].mean() - 1), 4)
        row["wave_depth_series_0.8"] = [round(float(v), 4) for v in p[::6, 2]]   # every 0.1 s, 2-6 s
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
    for shipped in (eb.ROOT / "runs" / "ckpt" / eb.REFERENCE_NAME, HERE / eb.REFERENCE_NAME):   # fleet copies
        if reference is None and shipped.exists():
            reference = np.load(shipped, allow_pickle=True)["positions"].astype(np.float64)
    out = open(args.output, "a") if args.output else None
    for weights in args.weights.split(","):
        if weights in ("jacobi", "exact", "exact64"):
            method, network, model = weights, None, weights
            combos = [(0, args.jacobi_iters if weights == "jacobi" else 0)]
        else:
            path = weights if Path(weights).exists() else HERE / Path(weights).name   # fleet: pushed next to sim/
            method, network = "learned", load_network(str(path), device)
            eb.apply_variant(network, "plain")
            model = weights.split("/")[-2] if weights.endswith("weights.pt") else weights.split("/")[-1].removesuffix(".pt")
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
