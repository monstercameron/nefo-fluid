"""Thrashing / energy benchmark: does a learned solver lose energy and settle, as implicit Euler must?

Mechanical energy per unit mass E = mean(|v|^2)/2 + g*mean(y) (the stored elastic penalty energy is left out, so a
hard wall impact can show a small legitimate rise; the long-run trend is what matters). Per run:

  injected   J/kg  sum of every step's rise in E: energy the solver created (0 for a dissipative solver)
  rise       %     share of steps where E rises
  excess     J/kg  mean E over the last 3 s minus E at rest (g * settled mean height): energy still sloshing
  agitation  m/s   RMS particle speed over the last 3 s: the thrashing (0 for a settled pool)
  height+    m     mean height over the last 3 s minus the settled mean height (a puffed-up bed)
  spray      %     isolated fraction over the last 3 s (bench.isolated_fraction)

Round 5 additions (review/round5-synthesis.md; every old field is kept, so old and new jsonl rows parse alike):

  pos_agitation  m/s   RMS of |x_{n+1} - x_n| / dt over the last 3 s: the motion actually shown. A stabiliser that
                       zeroes stored velocities cannot hide motion from it.
  H              J/kg  full stored energy (solver.stored_energy): mass-weighted kinetic + gravitational + U_density +
                       U_wall + U_interface. h_injected / h_excess / h_start / h_end as for E; h_excess is against the
                       same rest level g * rest height (the rest state's small stored potential is included in it).
  removed_*      J/kg  kinetic energy removed by each stabiliser (damp, xsph, limit), summed over the run.
  limit_infeasible     steps where the potential alone (g * mean y) was already above the limiter's budget, so even
                       zero velocity could not meet it; limit_fallback: steps where com/fluct also had to shrink the
                       coherent part (bulk / cell-mean velocities).
  Phase A (dam break at 60 Hz, 0-2 s, against the exact-solve cache runs/[fleet/]reference-cache/exact2_dambreak_*):
    front_s / front_ref_s   time when 5% of the mass is in the far-wall region (x > 0.9 tank width)
    surge_m, surge_s / _ref p95 height of the particles in that region: its peak over 0-2 s and when
    ke_err                  relative L2 error of the position-derived KE(t) curve, frames 1-120
    height_rmse   m         RMS error of the mean-height trajectory, frames 0-120
  Wave transmission (wave_tank and wave_tank_gentle, from 2 s on; a first-class criterion: settling by killing waves
  fails; wave_tank_gentle is the 3 cm stroke with coherent, non-breaking waves that transmission is scored on):
    wave_amp_near_m / wave_amp_mid_m  surface amplitude (sqrt(2) std of the p95 height of a 10 cm column) at x = 0.30 m
                                      (near the paddle) and x = 0.75 m (mid-tank); wave_transmission = mid / near;
    wave_level_mid_m                  the mean mid-tank surface level (an inflated bed reads high)
  U-tube crossing (u_tube gallery scene): d(t) = left-arm minus right-arm surface level (p95 height of each arm)
    u_diff0_m, u_cross_s    the initial difference and the first time d changes sign (None: the levels never cross)
    u_overshoot             the largest opposite-sign |d| after the crossing, as a fraction of |d0| (damped swing)
    u_final_diff_m          mean |d| over the last 3 s (0 when the levels have equalized)
--k-water K sets every scene's density stiffness from a physical k (m^2/s^2): R = K dt^2 / s^2, as train.py --k-water
(default: each scene's own ratio; Phase A compares against the exact cache only at the dam break's own stiffness).
--substeps N runs N implicit steps of dt/N per 60 Hz frame at the same physical k and wall stiffness (R and the wall
ratio scale by 1/N^2), each with the K learned + J Jacobi iterations; moving obstacles advance per substep and every
measurement stays per frame (Astra round 7 5.6: 1xK5+J1 vs 2xK2+J1 vs 4xK1+J1).

Stabilisers (all applied after the step, before the next inertial target is rebuilt):
  --damp f[,f]         velocity factor per step (0.99, 0.995, 0.998, ...); --damp-rate g[,g]: factor exp(-g dt)
  --xsph c             velocity smoothing toward the neighbour mean (pool3d's fix)
  --limit [modes]      energy limiter; modes (comma-separated): none, global (the original: scale every velocity so
                       E never exceeds the previous step's), com (scale only deviations from the mass-weighted
                       centre-of-mass velocity), fluct (scale only deviations from mass-weighted means over coarse
                       cells of --fluct-cell spacings, one global deficit). com and fluct use the mass-weighted
                       mechanical energy. A bare --limit means none,global (the old behaviour).
Solver variants (--variants, comma-separated; "+" combines): plain (as the checkpoint is configured), reset (zero
the history at each step's first iteration), gateC (residual gate, c = C), gateCn (neighbourhood-RMS gate), e.g.
plain,reset,gate4,reset+gate8n. --jacobi N adds classical Gauss-Newton-Jacobi iterations after the learned ones.

Scenes: the 60 Hz dam break (eval walls, as sweep.scene_at), a pool at rest and a block dropped onto a pool, plus any
scenarios.py gallery name (built at --gallery-count particles, with its recycler and moving obstacles; the rest
level of a forced scene is only a reference).

Usage: python energy_bench.py --weights A.pt[,B.pt] --ks 5,10 [--seconds 10] [--jacobi 0,1] [--damp 1] [--limit]
Prints one JSON line per run and a table.
"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import torch

from bench import SCENES, Episode, isolated_fraction, load_network
from fluid import Scene, build_pairs
from exact import exact_solve
from fluid import packed_clamp_box
import scenarios
from solver import stored_energy
from sweep import make_stepper, scene_at

G = 9.81
HZ = 60
TAIL_SECONDS = 3
PHASE_A_STEPS = 2 * HZ
FAR_WALL = 0.9          # far-wall region: x > FAR_WALL * tank width
FRONT_MASS = 0.05       # front arrival: this share of the mass in the far-wall region
WAVE_STATIONS = {"wave_tank": (0.30, 0.75), "wave_tank_gentle": (0.30, 0.75)}   # surface gauges (x in m) near the
                                                                                # paddle and mid-tank
WAVE_GAUGE = 0.05       # gauge column half-width (m)
WAVE_FROM = 2.0         # gauges are read from this time on (s), after the start-up transient
U_TUBE_ARMS = {"u_tube": ((0.15, 0.13), (0.75, 0.13))}   # (centre, half-width) of the left and right arms (m)
REFERENCE_NAME = "exact2_dambreak_60hz_120steps_every1_jitter0.05.npz"
ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIRS = (ROOT / "runs" / "reference-cache", ROOT / "runs" / "fleet" / "reference-cache",
                  ROOT / "runs" / "ckpt")   # runs/ckpt ships in the fleet package (fleet/package.sh)


def energy_scenes(names=(), count=1800, k_water=0.0, substeps=1):
    dam = scene_at(SCENES["dambreak"], HZ)
    pool = scene_at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.25, 0.0, 0.0)], spacing=0.0133, jitter=0.01), HZ)
    drop = scene_at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.15, 0.0, 0.0), (0.55, 0.45, 0.5, 0.2, 0.0, -1.0)],
                          spacing=0.0133, jitter=0.01), HZ)
    scenes = {"dambreak": dam, "pool": pool, "drop": drop}
    for name in names:
        if name in scenarios.BUILDERS:
            scenes[name] = scenarios.make(name, count, HZ)
    if k_water or substeps != 1:
        for name, item in scenes.items():
            scene = item.scene if isinstance(item, scenarios.Scenario) else item
            if k_water:
                scene = replace(scene, stiffness_ratio=k_water * scene.dt ** 2 / scene.spacing ** 2)
            if substeps != 1:   # same physical k = R s^2 / dt^2 and k_w = wall_ratio / dt^2 at dt / N
                scene = replace(scene, dt=scene.dt / substeps, stiffness_ratio=scene.stiffness_ratio / substeps ** 2,
                                wall_ratio=scene.wall_ratio / substeps ** 2)
            if isinstance(item, scenarios.Scenario):
                item.scene = scene
            else:
                scenes[name] = scene
    return scenes


def mechanical(ep):
    return float(0.5 * ep.v.square().sum(1).mean() + G * ep.x[:, 1].mean())


def masses(ep):
    m = ep.node_fields().mass
    return torch.ones(ep.n, device=ep.x.device) if m is None else m


def kinetic(ep, m):
    """Mass-weighted kinetic energy per unit mass."""
    return float((0.5 * m * ep.v.square().sum(1)).sum() / m.sum())


def full_energy(ep):
    """H per unit mass (solver.stored_energy), with a complete pair list at x."""
    kin, grav, pot, mass = stored_energy(ep.x, ep.v, build_pairs(ep.x, ep.params.h), ep.node_fields())
    return float((kin + grav + pot).sum() / mass.sum())


@torch.no_grad()
def xsph(ep, c):
    """v_i += c * (kernel-weighted mean of neighbour velocities within 2 spacings - v_i)."""
    radius = 2.0 * ep.scene.spacing
    pairs = build_pairs(ep.x, radius)
    i, j = pairs[:, 0], pairs[:, 1]
    w = (1 - (ep.x[i] - ep.x[j]).norm(dim=1) / radius).clamp_min(0)[:, None]
    total = torch.zeros_like(ep.v).index_add_(0, i, w * ep.v[j]).index_add_(0, j, w * ep.v[i])
    weight = torch.zeros(len(ep.x), 1, device=ep.v.device).index_add_(0, i, w).index_add_(0, j, w)
    mean = total / weight.clamp_min(1e-12)
    ep.v.add_(c * (mean - ep.v) * (weight > 0))


def cell_means(ep, m, cell):
    """Mass-weighted mean velocity of each particle's coarse cell (cells of `cell` spacings)."""
    size = cell * ep.params.spacing
    key = torch.div(ep.x, size, rounding_mode="floor").long()
    key = key[:, 0] * 100003 + key[:, 1]
    _, index = torch.unique(key, return_inverse=True)
    count = int(index.max()) + 1
    momentum = torch.zeros(count, 2, device=ep.v.device).index_add_(0, index, m[:, None] * ep.v)
    mass = torch.zeros(count, device=ep.v.device).index_add_(0, index, m)
    return (momentum / mass[:, None])[index]


@torch.no_grad()
def limit_energy(ep, mode, budget, cell):
    """Shrink the kinetic energy so the mechanical energy fits the budget (J/kg). Returns (removed J/kg, infeasible,
    fallback). global: the original unweighted rescale of every velocity. com / fluct: mass-weighted; scale only the
    deviations from the coherent velocity (centre of mass / coarse-cell mean), touching the coherent part only when
    that is not enough (fallback)."""
    if mode == "global":
        potential = G * float(ep.x[:, 1].mean())
        kin = float(0.5 * ep.v.square().sum(1).mean())
        allowed = budget - potential
        if kin > max(allowed, 0.0):
            ep.v.mul_(math.sqrt(max(allowed, 0.0) / kin))
            return kin - max(allowed, 0.0), allowed < 0, False
        return 0.0, False, False
    m = masses(ep)
    total = m.sum()
    potential = G * float((m * ep.x[:, 1]).sum() / total)
    allowed = budget - potential
    before = kinetic(ep, m)
    if before <= max(allowed, 0.0):
        return 0.0, False, False
    if mode == "com":
        coherent = ((m[:, None] * ep.v).sum(0) / total).expand_as(ep.v)
    else:
        coherent = cell_means(ep, m, cell)
    noise = ep.v - coherent
    coherent_energy = float((0.5 * m * coherent.square().sum(1)).sum() / total)
    noise_energy = float((0.5 * m * noise.square().sum(1)).sum() / total)
    fallback = allowed < coherent_energy
    if fallback:   # even the coherent motion alone is over budget: drop the noise and shrink the coherent part
        ep.v.copy_(coherent * math.sqrt(max(allowed, 0.0) / max(coherent_energy, 1e-30)))
    else:
        ep.v.copy_(coherent + noise * math.sqrt((allowed - coherent_energy) / max(noise_energy, 1e-30)))
    return before - kinetic(ep, m), allowed < 0, fallback


def load_reference():
    for folder in REFERENCE_DIRS:
        path = folder / REFERENCE_NAME
        if path.exists():
            return np.load(path, allow_pickle=True)["positions"].astype(np.float64)
    return None


def phase_a_series(positions, tank, dt):
    """Per-frame (far-wall mass share, far-wall p95 height, mean height, position-derived KE) of (frames, n, 2)."""
    x, y = positions[..., 0], positions[..., 1]
    far = x > FAR_WALL * tank
    share = far.mean(1)
    surge = np.array([np.percentile(yy[f], 95) if f.sum() >= 5 else 0.0 for yy, f in zip(y, far)])
    speed2 = np.square(np.diff(positions, axis=0) / dt).sum(-1).mean(1)
    ke = np.concatenate(([0.0], 0.5 * speed2))
    return share, surge, y.mean(1), ke


def phase_a(positions, reference, tank, dt):
    """Phase A motion fidelity of a dam break (frames 0..120) against the exact reference."""
    model, ref = phase_a_series(positions, tank, dt), phase_a_series(reference, tank, dt)
    out = {}
    for tag, (share, surge, _, _) in (("", model), ("_ref", ref)):
        hit = np.nonzero(share >= FRONT_MASS)[0]
        out[f"front{tag}_s"] = None if len(hit) == 0 else round(float(hit[0]) * dt, 4)
        peak = int(np.argmax(surge))
        out[f"surge{tag}_m"] = round(float(surge[peak]), 4)
        out[f"surge{tag}_s"] = round(peak * dt, 4)
    frames = min(len(positions), len(reference))
    ke, ke_ref = model[3][1:frames], ref[3][1:frames]
    out["ke_err"] = round(float(np.linalg.norm(ke - ke_ref) / max(np.linalg.norm(ke_ref), 1e-12)), 4)
    out["height_rmse"] = round(float(np.sqrt(np.mean(np.square(model[2][:frames] - ref[2][:frames])))), 5)
    return out


def surface_height(x, station, half_width=WAVE_GAUGE):
    """Free-surface height at a gauge: p95 of y over the particles within half_width of x = station (0 if < 5)."""
    column = x[(x[:, 0] - station).abs() < half_width, 1]
    return float(torch.quantile(column, 0.95)) if len(column) >= 5 else 0.0


def wave_metrics(gauges):
    """Wave transmission from gauge series [(near, mid)] per frame: amplitude = sqrt(2) * std (a sine's amplitude),
    transmission = mid / near amplitude, and the mean mid-tank level. A model that settles but kills the paddle's
    waves (coordinator, wave tank at K=10: flat to +-5 mm mid-tank, level +10%) fails here."""
    series = np.array(gauges)
    if len(series) < 2:
        return {}
    near, mid = np.sqrt(2) * series.std(0)
    return {"wave_amp_near_m": round(float(near), 5), "wave_amp_mid_m": round(float(mid), 5),
            "wave_transmission": round(float(mid / max(near, 1e-9)), 4),
            "wave_level_mid_m": round(float(series[:, 1].mean()), 5)}


def u_tube_metrics(levels, dt):
    """U-tube crossing from per-frame (left, right) arm levels (frame 0 = the initial state)."""
    d = np.array([left - right for left, right in levels])
    if len(d) < 2 or d[0] == 0:
        return {}
    sign = np.sign(d[0])
    crossed = np.nonzero(np.sign(d) == -sign)[0]
    tail = d[-int(TAIL_SECONDS * HZ):]
    return {"u_diff0_m": round(float(d[0]), 5),
            "u_cross_s": None if len(crossed) == 0 else round(float(crossed[0]) * dt, 4),
            "u_overshoot": 0.0 if len(crossed) == 0 else round(float(np.abs(d[crossed]).max() / abs(d[0])), 4),
            "u_final_diff_m": round(float(np.abs(tail).mean()), 5)}


def apply_variant(network, variant):
    """Set the network's inference switches from a variant string (plain = the checkpoint's own config)."""
    config = network.config
    network.reset_history = bool(config.get("reset_history", False))
    network.residual_gate = float(config.get("residual_gate", 0.0))
    network.gate_neighborhood = bool(config.get("gate_neighborhood", False))
    for part in variant.split("+"):
        if part == "reset":
            network.reset_history = True
        elif part.startswith("gate"):
            network.gate_neighborhood = part.endswith("n")
            network.residual_gate = float(part[4:].rstrip("n"))
        elif part != "plain":
            raise ValueError(f"unknown variant {part!r} (plain, reset, gateC, gateCn)")


def run(network, scene, k, seconds, jacobi, damp, limit, device, smooth=0.0, *, scenario=None, cell=4.0,
        reference=None, substeps=1):
    """One benchmark run; limit is a mode name (none, global, com, fluct) or a bool (False/True = none/global).
    substeps: implicit steps per 60 Hz frame (the scene's dt must already be 1 / (HZ substeps))."""
    mode = {False: "none", True: "global"}.get(limit, limit)
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    if network is None:   # control: the exact implicit-Euler step (L-BFGS to tolerance); must show ~0 injection
        def step(e):
            _, x = exact_solve(e, 1000)
            e.candidate = packed_clamp_box(x, e.node_fields())
            e.finish_step()
    else:
        step = make_stepper(network, k, jacobi, 0.0)
    recycler = scenarios.Recycler(scenario, device) if scenario is not None and scenario.recycle else None
    moving = scenario is not None and scenario.moving
    rest_h = ep.n * scene.spacing ** 2 / scene.tank_width / 2
    steps, tail = int(seconds * HZ), int(TAIL_SECONDS * HZ)
    m = masses(ep)

    def weighted_mechanical():
        return kinetic(ep, m) + G * float((m * ep.x[:, 1]).sum() / m.sum())

    energy, mass_energy, h_energy = [mechanical(ep)], [weighted_mechanical()], [full_energy(ep)]
    speed2, pos_speed2, heights, spray = [], [], [], []
    removed = {"damp": 0.0, "xsph": 0.0, "limit": 0.0}
    infeasible = fallback = 0
    track = reference is not None and seconds >= PHASE_A_STEPS / HZ
    trajectory = [ep.x.cpu().numpy().astype(np.float64)] if track else None
    stations = WAVE_STATIONS.get(scenario.name) if scenario is not None else None
    arms = U_TUBE_ARMS.get(scenario.name) if scenario is not None else None
    gauges = []
    levels = [[surface_height(ep.x, c, w) for c, w in arms]] if arms else []
    diverged = None
    for s in range(1, steps + 1):
        start = ep.x.clone()
        for sub in range(1, substeps + 1):
            if moving:
                ep.node_fields().set_obstacles(scenario.obstacles_at((s - 1 + sub / substeps) / HZ))
                ep.prepare_step()
            step(ep)
        changed = False
        if recycler is not None:
            changed |= bool(recycler.apply(ep.x, ep.v, ep.previous_v, ep.history.last_gradient,
                                           ep.history.last_update))
        if damp != 1.0:
            before = kinetic(ep, m)
            ep.v.mul_(damp)
            removed["damp"] += before - kinetic(ep, m)
        if smooth:
            before = kinetic(ep, m)
            xsph(ep, smooth)
            removed["xsph"] += before - kinetic(ep, m)
        if mode != "none":
            budget = energy[-1] if mode == "global" else mass_energy[-1]
            taken, bad, fell = limit_energy(ep, mode, budget, cell)
            removed["limit"] += taken
            infeasible += bad
            fallback += fell
        if damp != 1.0 or smooth or mode != "none" or changed:
            ep.prepare_step()   # finish_step already built the next inertial target from the unmodified velocity
        if not torch.isfinite(ep.x).all() or float(ep.v.abs().max()) > 50:
            diverged = round(s / HZ, 2)
            break
        energy.append(mechanical(ep))
        mass_energy.append(weighted_mechanical())
        h_energy.append(full_energy(ep))
        if track and s <= PHASE_A_STEPS:
            trajectory.append(ep.x.cpu().numpy().astype(np.float64))
        if stations and s >= WAVE_FROM * HZ:
            gauges.append([surface_height(ep.x, station) for station in stations])
        if arms:
            levels.append([surface_height(ep.x, c, w) for c, w in arms])
        if s > steps - tail:
            speed2.append(float(ep.v.square().sum(1).mean()))
            pos_speed2.append(float(((ep.x - start) * HZ).square().sum(1).mean()))
            heights.append(float(ep.x[:, 1].mean()))
            if s % 10 == 0:
                spray.append(float(isolated_fraction(ep)))
    rises = [b - a for a, b in zip(energy, energy[1:]) if b > a]
    h_rises = [b - a for a, b in zip(h_energy, h_energy[1:]) if b > a]
    e_rest = G * rest_h
    tail_e, tail_h = energy[-tail:], h_energy[-tail:]
    row = {
        "injected": round(sum(rises), 4),
        "rise_pct": round(100 * len(rises) / max(len(energy) - 1, 1), 1),
        "excess": None if diverged else round(sum(tail_e) / len(tail_e) - e_rest, 4),
        "agitation": None if diverged else round(math.sqrt(sum(speed2) / len(speed2)), 4),
        "height_plus": None if diverged else round(sum(heights) / len(heights) - rest_h, 4),
        "spray_pct": None if diverged else round(100 * sum(spray) / max(len(spray), 1), 2),
        "e_start": round(energy[0], 4), "e_end": round(energy[-1], 4), "e_rest": round(e_rest, 4),
        "diverged": diverged,
        "pos_agitation": None if diverged else round(math.sqrt(sum(pos_speed2) / len(pos_speed2)), 4),
        "h_injected": round(sum(h_rises), 4),
        "h_excess": None if diverged else round(sum(tail_h) / len(tail_h) - e_rest, 4),
        "h_start": round(h_energy[0], 4), "h_end": round(h_energy[-1], 4),
        **{f"removed_{name}": round(value, 4) for name, value in removed.items()},
        "limit_infeasible": infeasible, "limit_fallback": fallback,
    }
    if track and diverged is None and len(trajectory) > PHASE_A_STEPS:
        row.update(phase_a(np.stack(trajectory), reference, scene.tank_width, 1.0 / HZ))
    if stations and diverged is None:
        row.update(wave_metrics(gauges))
    if arms and diverged is None:
        row.update(u_tube_metrics(levels, 1.0 / HZ))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="comma-separated checkpoints")
    parser.add_argument("--ks", default="5,10")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--jacobi", default="0", help="comma-separated classical finish counts")
    parser.add_argument("--damp", default="1", help="comma-separated per-step velocity factors (0.995, 0.998, ...)")
    parser.add_argument("--damp-rate", default="", help="comma-separated damping rates g (1/s): factor exp(-g dt)")
    parser.add_argument("--xsph", default="0", help="comma-separated XSPH smoothing factors")
    parser.add_argument("--limit", nargs="?", const="none,global", default="none",
                        help="limiter modes none,global,com,fluct (bare --limit: none,global)")
    parser.add_argument("--fluct-cell", type=float, default=4.0, help="fluct limiter cell size in spacings")
    parser.add_argument("--variants", default="plain", help="solver variants: plain,reset,gate4,gate4n,reset+gate8")
    parser.add_argument("--scenes", default="dambreak,pool,drop", help="also any scenarios.py gallery name")
    parser.add_argument("--gallery-count", type=int, default=1800, help="particles in a gallery scene")
    parser.add_argument("--k-water", type=float, default=0.0, help="physical stiffness k (m^2/s^2) for every scene")
    parser.add_argument("--substeps", type=int, default=1, help="implicit steps of dt/N per 60 Hz frame, same k")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = args.scenes.split(",")
    scenes = energy_scenes(names, args.gallery_count, args.k_water, args.substeps)
    unknown = [n for n in names if n not in scenes]
    if unknown:
        parser.error(f"--scenes: unknown {unknown}")
    modes = args.limit.split(",")
    for mode in modes:
        if mode not in ("none", "global", "com", "fluct"):
            parser.error(f"--limit: unknown mode {mode!r}")
    damps = [(float(v), None) for v in args.damp.split(",")] + \
        [(math.exp(-float(g) / HZ), float(g)) for g in args.damp_rate.split(",") if g]
    reference = load_reference()
    out = open(args.output, "a") if args.output else None
    rows = []
    for weights in args.weights.split(","):
        network = None if weights == "exact" else load_network(weights, device)
        name = weights.rstrip("/").split("/")[-2] if weights.endswith("weights.pt") else weights.split("/")[-1]
        for variant in (["plain"] if network is None else args.variants.split(",")):
            if network is not None:
                apply_variant(network, variant)
            for k in [int(v) for v in args.ks.split(",")]:
                for jacobi in [int(v) for v in args.jacobi.split(",")]:
                    for damp, rate in damps:
                        for smooth in [float(v) for v in args.xsph.split(",")]:
                            for mode in modes:
                                for scene_name in names:
                                    item = scenes[scene_name]
                                    scenario = item if isinstance(item, scenarios.Scenario) else None
                                    scene = scenario.scene if scenario else item
                                    r = run(network, scene, k, args.seconds, jacobi, damp, mode, device, smooth,
                                            scenario=scenario, cell=args.fluct_cell,
                                            reference=reference if scene_name == "dambreak" and not args.k_water
                                            else None, substeps=args.substeps)
                                    r = {"model": name, "scene": scene_name, "K": k, "jacobi": jacobi,
                                         "damp": round(damp, 6), "xsph": smooth, "limit": mode != "none",
                                         "seconds": args.seconds, **r, "limit_mode": mode, "variant": variant,
                                         "damp_rate": rate, "fluct_cell": args.fluct_cell,
                                         "k_water": args.k_water or None, "substeps": args.substeps}
                                    print(json.dumps(r), flush=True)
                                    if out:
                                        out.write(json.dumps(r) + "\n")
                                        out.flush()
                                    rows.append(r)
    print(f"\n{'model':18} {'scene':9} {'K':>2} {'variant':9} {'fix':12} {'injected':>8} {'rise%':>6} {'excess':>7} "
          f"{'agit m/s':>8} {'pos agit':>8} {'h+ m':>7} {'spray%':>6} {'H exc':>7} "
          f"{'front':>6} {'surge':>6} {'KEerr':>6} "
          f"{'waveMid':>7} {'level':>7}")
    for r in rows:
        fix = (f"J{r['jacobi']}" if r["jacobi"] else "") + (f"d{r['damp']}" if r["damp"] != 1 else "") + \
              (f"x{r['xsph']}" if r["xsph"] else "") + (r["limit_mode"] if r["limit"] else "") or "-"
        cells = [r["excess"], r["agitation"], r["pos_agitation"], r["height_plus"], r["spray_pct"], r["h_excess"],
                 r.get("front_s"), r.get("surge_m"), r.get("ke_err"), r.get("wave_amp_mid_m"),
                 r.get("wave_level_mid_m")]
        tail = "  DIVERGED %ss" % r["diverged"] if r["diverged"] else ""
        print(f"{r['model'][:18]:18} {r['scene'][:9]:9} {r['K']:>2} {r['variant'][:9]:9} {fix[:12]:12} "
              f"{r['injected']:8.3f} {r['rise_pct']:6.1f} " + " ".join(f"{'-' if c is None else c:>7}" for c in cells)
              + tail)


if __name__ == "__main__":
    main()
