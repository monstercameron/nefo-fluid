"""Classical baselines for 60 Hz game water (round 6, Astra section 6), and the shared scenario harness.

Two classical solvers on the same particles as fluid.py (2D Wendland C2 kernel, support 2.6 spacings, lattice rest
density, gravity, tank walls and obstacles through the same wall-fill function and signed distance fields):

DFSPH (Bender and Koschier 2015, 2017), written in constraint form. With rho_i = sum_j W_ij / rho0 + Gamma_i (fluid.py's
compression + 1; Gamma = walls_fill, the kernel share beyond walls and obstacles), J = d rho / d x and unit masses:
    predict     v* = v + dt g
    density     projected relaxed Jacobi on lambda >= 0 so that rho + dt (J v* + dGamma/dt|boundary) <= 1:
                lambda_i <- max(0, lambda_i + omega r_i / (dt^2 D_i)), v <- v - dt J^T (lambda_new - lambda_old),
                D_i = (J J^T)_ii (DFSPH's alpha factor); this is DFSPH's kappa update, v_i -= dt sum_j (k_i + k_j) gradW_ij,
                with the boundary term k_i grad Gamma_i and a non-negative pressure.
    advect      x <- x + dt v; particles closer than half a spacing to a wall or solid are projected out to that
                distance (clamp_radius) and lose their inward normal speed
    divergence  the same solve on r_i = dt (J v + dGamma/dt|boundary) for particles with rho_i >= DIVERGENCE_MIN_RHO
                (DFSPH skips particles with a deficient neighbourhood, so the free surface is not held together)
Both solves are warm-started with the previous substep's pressure (retention 1, so a resting pool is a fixed point).
Viscosity is zero by default; the -xsph variants add XSPH smoothing v += 0.05 sum_j W_ij/rho0 (v_j - v_i) per substep
(DFSPH conserves energy apart from the solver error, so without it the start-up settling never dies out).
Moving obstacles enter through dGamma/dt = -(1 - Gamma_tank) grad Gamma_solid . v_obstacle (the paddle's velocity).
Errors are DFSPH's averages of the constraint violation, counted as complementarity: mean_i of max(r_i, 0) where
lambda_i = 0 and |r_i| where lambda_i > 0 (0.1% = 1e-3); plain mean max(r, 0) let warm-start over-pressure through.

Fixed PBF (Macklin and Mueller 2013): solver.pbf_step started from the adaptive guess (no gravity at rest) and
clamped only to the outer box. Here each substep starts from the gravitational inertial target x + dt v + dt^2 g,
builds a fresh neighbour list there (refreshed on a 0.5 spacing drift), projects against the tank and the actual
obstacles (clamp_radius: half a spacing out, as the old box clamp) after every iteration, and under-relaxes the position update by omega = 0.5.

The harness runs any of these, the learned optimizer (sweep.make_stepper) and the coarse-corrected stepper
(coarse.py) on four scenes at about `count` particles and 60 Hz, and measures the same things for all of them:
  wave_tank (6 s)  surface at x = 0.30 m (near) and 0.80 m (mid) from 2 s: amplitude (sqrt(2) std, and the fitted
                   1.2 s paddle harmonic), phase against the paddle, near->mid lag as a speed, mean level, mean height
  u_tube (20 s)    signed level difference L - R (arm levels from the particle count above the throat, mass based;
                   also the p95 surface): first zero crossing, period, decay per half swing, final |L - R|
  pool (10 s)      agitation over 7-10 s: stored speed RMS and position-derived speed RMS
  dambreak (2 s)   front (p99 of x) at 0.5 s and 1.0 s, spray (isolated share), against the cached exact step at 1,800
  all              compression C = rho/rho0 + wall fill - 1 of the state (mean positive, p99, max) and ms per frame
                   (PyTorch on whatever GPU runs it: indicative only, not the CUDA/PTX cost)

Usage (from sim/):
    python baselines.py --methods dfsph-budget,dfsph-quality,pbf-k6,pbf-x2-k4,learned-k5,learned-k50 \
        --weights ../runs/ckpt/e5-b3-long.pt --count 1800 --output ../runs/<job>/rows.jsonl
"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from bench import isolated_fraction, load_network
from fluid import (
    GRAVITY, NodeFields, Params, Scene, build_pairs, compression, obstacle_distance, obstacle_sdf_rows,
    truncate_moves, wall_fill, walls_fill_gradient, wendland,
)
import scenarios
from solver import Episode, pbf_relaxation, sync, wendland_gradient
from sweep import make_stepper, scene_at

HZ = 60
SECONDS = {"wave_tank": 6.0, "u_tube": 20.0, "pool": 10.0, "dambreak": 2.0}
SCENES = tuple(SECONDS)
DIVERGENCE_MIN_RHO = 0.95       # DFSPH divergence solve only where the neighbourhood is (nearly) full
WAVE_GAUGES = (0.30, 0.80)       # near the paddle, mid-tank (m)
WAVE_GAUGE_HALF_WIDTH = 0.05
WAVE_FROM = 2.0
WAVE_PERIOD = 1.2                # scenarios.wave_tank paddle period (s)
U_TUBE_ARMS = (0.30, 0.60)       # divider box x range; throat top at U_TUBE_THROAT
U_TUBE_THROAT = 0.13
POOL_TAIL = (7.0, 10.0)
REFERENCE_PATHS = ("runs/ckpt", "runs/reference-cache", "runs/fleet/reference-cache")
REFERENCE_NAME = "exact2_dambreak_60hz_120steps_every1_jitter0.05.npz"
ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------------------------------------ scenes

def bench_scene(name, count):
    """(Scene at 60 Hz with the physical stiffness of sweep.scene_at, Scenario or None) at about `count` particles."""
    if name in scenarios.BUILDERS:
        scenario = scenarios.make(name, count, HZ)
        return scenario.scene, scenario
    if name == "pool":
        scene = Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.25, 0.0, 0.0)], spacing=math.sqrt(0.4 / count),
                      jitter=0.01)
    elif name == "dambreak":
        scene = Scene(tank_width=1.6, blocks=[(0.0, 0.0, 0.4, 0.8, 0.0, 0.0)], spacing=math.sqrt(0.32 / count),
                      jitter=0.05)
    else:
        raise ValueError(f"unknown scene {name!r}")
    return scene_at(scene, HZ), None


def soften(scene, k_water):
    """Scene with the physical density stiffness k = R s^2 / dt^2 set to k_water (m^2/s^2) at its own dt and spacing.
    sweep.scene_at already multiplied the 200 Hz ratio by (200 dt)^-2; this overrides the result directly."""
    return replace(scene, stiffness_ratio=k_water * scene.dt ** 2 / scene.spacing ** 2)


# ------------------------------------------------------------------------------------------------ runners

class LearnedRunner:
    """A PyTorch Episode advanced by stepper(ep): sweep.make_stepper or coarse.make_coarse_stepper."""

    def __init__(self, scene, scenario, device, stepper):
        self.scene, self.scenario, self.stepper = scene, scenario, stepper
        self.ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))

    @property
    def x(self):
        return self.ep.x

    @property
    def v(self):
        return self.ep.v

    def fields(self):
        return self.ep.node_fields()

    def advance(self, frame):
        """Compute frame `frame` (1-based); moving obstacles take their pose at the end of the step (energy_bench)."""
        if self.scenario is not None and self.scenario.moving:
            self.ep.node_fields().set_obstacles(self.scenario.obstacles_at(frame / HZ))
            self.ep.prepare_step()
        self.stepper(self.ep)


class ParticleSim:
    """State shared by the classical solvers: positions, velocities, one episode's NodeFields (obstacles at time t)."""

    def __init__(self, scene, scenario, device):
        self.scene, self.scenario = scene, scenario
        x, v = scene.initial_state(torch.Generator().manual_seed(0))   # same jittered start as Episode
        self.x, self.v = x.to(device), v.to(device)
        self.params = Params.from_scene(scene)
        self._fields = NodeFields.build([self.params], [len(self.x)], device)
        self.moving = scenario is not None and scenario.moving
        self.gravity = self.x.new_tensor([0.0, -GRAVITY])

    def fields(self):
        return self._fields

    def set_time(self, t):
        if self.moving:
            self._fields.set_obstacles(self.scenario.obstacles_at(t))

    def obstacle_velocity(self, x, t, dt):
        """(N, 2) velocity of each particle's nearest obstacle over [t, t + dt] (translation only), or None."""
        if not self.moving:
            return None
        now, later = self.scenario.obstacles_at(t).to(x.device), self.scenario.obstacles_at(t + dt).to(x.device)
        nearest = obstacle_sdf_rows(x, now).argmin(1)
        return ((later[:, 1:3] - now[:, 1:3]) / dt)[nearest]

    def advance(self, frame):
        self.step((frame - 1) / HZ)


def clamp_radius(x, f):
    """Project particles to at least half a spacing (the particle radius, where the soft walls of fluid.py rest and
    where the wall fill was calibrated) from the tank walls and every obstacle, along the obstacle SDF gradient.
    fluid.packed_clamp_box projects to distance 0 instead: there a particle sits on the wall line, and on the floor
    under the wave-tank paddle (whose bottom face lies on the floor) it is projected onto that face and leaks under."""
    r = 0.5 * float(f.spacing[0])
    width = float(f.tank_width[0])

    def box(p):
        return torch.stack((p[:, 0].clamp(r, width - r), p[:, 1].clamp_min(r)), 1)

    x = box(x)
    if f.obstacles is None:
        return x
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        d = obstacle_distance(xg, f)
        (normal,) = torch.autograd.grad(d.sum(), xg)
    return box(x + (r - d.detach()).clamp_min(0)[:, None] * normal)


def boundary_terms(x, f, obstacle_velocity):
    """Wall fill Gamma (N,) as fluid.walls_fill, its gradient (N, 2), and its rate from moving obstacles (N,)."""
    with torch.enable_grad():
        xg = x.detach().requires_grad_(True)
        sides = wall_fill(xg[:, 0], f.h) + wall_fill(f.tank_width - xg[:, 0], f.h)
        floor = wall_fill(xg[:, 1], f.h)
        tank = sides + floor - sides * floor
        if f.obstacles is None:
            gamma, solid = tank, None
        else:
            solid = wall_fill(obstacle_distance(xg, f), f.h)
            gamma = tank + solid - tank * solid
        (gradient,) = torch.autograd.grad(gamma.sum(), xg, retain_graph=solid is not None)
        rate = torch.zeros_like(gamma)
        if solid is not None and obstacle_velocity is not None:
            (solid_gradient,) = torch.autograd.grad(solid.sum(), xg)
            rate = -(1 - tank.detach()) * (solid_gradient * obstacle_velocity).sum(-1)
    return gamma.detach(), gradient, rate


class Geometry:
    """Neighbours, kernel gradients and the constraint Jacobian pieces at one configuration."""

    def __init__(self, x, sim, obstacle_velocity):
        p = sim.params
        self.pairs = build_pairs(x, p.h)
        i, j = self.i, self.j = self.pairs[:, 0], self.pairs[:, 1]
        d = x[i] - x[j]
        self.g = wendland_gradient(d, p.h) / p.rho0                      # d rho_i / d x_i from pair (i, j)
        w = self.w = wendland(d.square().sum(-1), p.h)
        self.rho0 = p.rho0
        gamma, gamma_gradient, self.boundary_rate = boundary_terms(x, sim.fields(), obstacle_velocity)
        self_w = float(wendland(torch.zeros((), device=x.device), p.h))
        self.rho = (torch.full_like(gamma, self_w).index_add(0, i, w).index_add(0, j, w)) / p.rho0 + gamma
        self.own = torch.zeros_like(x).index_add(0, i, self.g).index_add(0, j, -self.g) + gamma_gradient
        sq = self.g.square().sum(-1)
        diag = self.own.square().sum(-1).index_add(0, i, sq).index_add(0, j, sq)
        self.diag = diag.clamp_min(1e-6 * float(diag.max()))

    def jv(self, v):
        """(J v)_i = d rho_i / dt from particle velocities (without the moving-boundary term)."""
        out = (self.own * v).sum(-1)
        out = out.index_add(0, self.i, -(self.g * v[self.j]).sum(-1))
        return out.index_add(0, self.j, (self.g * v[self.i]).sum(-1))

    def smooth(self, v):
        """XSPH: sum_j W_ij / rho0 (v_j - v_i), pairwise symmetric (momentum conserving)."""
        w = (self.w / self.rho0)[:, None] * (v[self.j] - v[self.i])
        return torch.zeros_like(v).index_add(0, self.i, w).index_add(0, self.j, -w)

    def jt(self, lam):
        """J^T lambda (N, 2)."""
        out = lam[:, None] * self.own
        out = out.index_add(0, self.i, lam[self.j, None] * self.g)
        return out.index_add(0, self.j, -lam[self.i, None] * self.g)


def complementarity(r, lam):
    """Mean violation of 0 <= lambda, r <= 0, lambda r = 0: max(r, 0) where lambda = 0 and |r| where lambda > 0.
    DFSPH's usual error, mean max(r, 0), cannot see the over-pressure a warm start leaves (r < 0 under lambda > 0)."""
    return torch.where(lam > 0, r.abs(), r.clamp_min(0)).mean()


class DFSPH(ParticleSim):
    """Divergence-free SPH. iterations=(divergence, density) fixed per substep, or tolerance with caps."""

    def __init__(self, scene, scenario, device, *, substeps=2, iterations=(2, 4), tolerance=None, caps=(50, 100),
                 omega=0.5, warm_start=1.0, xsph=0.0):
        super().__init__(scene, scenario, device)
        self.substeps, self.iterations, self.tolerance, self.caps = substeps, iterations, tolerance, caps
        self.omega, self.warm_start, self.xsph = omega, warm_start, xsph
        n = len(self.x)
        self.lam_density = torch.zeros(n, device=device)
        self.lam_divergence = torch.zeros(n, device=device)
        dt = 1.0 / (HZ * substeps)
        self.geometry = Geometry(self.x, self, self.obstacle_velocity(self.x, 0.0, dt))
        self.log = {"density_iterations": [], "density_error": [], "divergence_iterations": [],
                    "divergence_error": []}

    def _solve(self, geo, base, lam, mask, dt, iterations, cap):
        """Projected relaxed Jacobi for r = base + dt J v <= 0 (masked rows), lambda >= 0; updates self.v."""
        lam = self.warm_start * lam * mask
        self.v = self.v - dt * geo.jt(lam)
        done = 0
        while True:
            r = (base + dt * geo.jv(self.v)) * mask
            if self.tolerance is None:
                if done >= iterations:
                    break
            elif float(complementarity(r, lam)) <= self.tolerance or done >= cap:
                break
            new = (lam + self.omega * r / (dt * dt * geo.diag)).clamp_min(0) * mask
            self.v = self.v - dt * geo.jt(new - lam)
            lam = new
            done += 1
        return lam, done, float(complementarity(r, lam))

    @torch.no_grad()
    def step(self, t0):
        dt = 1.0 / (HZ * self.substeps)
        f = self.fields()
        ones = torch.ones(len(self.x), device=self.x.device)
        for k in range(self.substeps):
            ta, tb = t0 + k * dt, t0 + (k + 1) * dt
            geo = self.geometry
            self.v = self.v + dt * self.gravity
            base = geo.rho - 1 + dt * geo.boundary_rate
            self.lam_density, done, error = self._solve(geo, base, self.lam_density, ones, dt, self.iterations[1],
                                                        self.caps[1])
            self.log["density_iterations"].append(done)
            self.log["density_error"].append(error)
            moved = self.x + dt * self.v
            self.set_time(tb)
            projected = clamp_radius(moved, f)
            push = projected - moved
            length = push.norm(dim=1, keepdim=True)
            normal = push / length.clamp_min(1e-12)
            inward = (self.v * normal).sum(-1, keepdim=True).clamp_max(0) * (length > 0)
            self.v = self.v - inward * normal
            self.x = projected
            geo = self.geometry = Geometry(self.x, self, self.obstacle_velocity(self.x, tb, dt))
            mask = (geo.rho >= DIVERGENCE_MIN_RHO).to(self.x.dtype)
            self.lam_divergence, done, error = self._solve(geo, dt * geo.boundary_rate, self.lam_divergence, mask,
                                                           dt, self.iterations[0], self.caps[0])
            self.log["divergence_iterations"].append(done)
            self.log["divergence_error"].append(error)
            if self.xsph:
                self.v = self.v + self.xsph * geo.smooth(self.v)

    def summary(self):
        out = {}
        for name, cap in (("density", self.caps[1]), ("divergence", self.caps[0])):
            its, errors = np.array(self.log[f"{name}_iterations"]), np.array(self.log[f"{name}_error"])
            out[f"{name}_iterations_mean"] = round(float(its.mean()), 2)
            out[f"{name}_iterations_max"] = int(its.max())
            out[f"{name}_error_mean"] = float(f"{errors.mean():.3g}")
            out[f"{name}_error_p95"] = float(f"{np.percentile(errors, 95):.3g}")
            if self.tolerance is not None:
                capped = its >= cap
                out[f"{name}_capped_pct"] = round(100 * float(capped.mean()), 1)
                out[f"{name}_error_when_capped"] = float(f"{errors[capped].mean():.3g}") if capped.any() else None
        return out


class PBF(ParticleSim):
    """Position Based Fluids from the gravitational inertial target, obstacle projection, omega under-relaxation."""

    def __init__(self, scene, scenario, device, *, iterations=6, substeps=1, omega=0.5):
        super().__init__(scene, scenario, device)
        self.iterations, self.substeps, self.omega = iterations, substeps, omega
        self.relaxation = pbf_relaxation(scene)

    @torch.no_grad()
    def step(self, t0):
        p, f = self.params, self.fields()
        dt = 1.0 / (HZ * self.substeps)
        for k in range(self.substeps):
            self.set_time(t0 + (k + 1) * dt)
            start = self.x
            x = clamp_radius(start + dt * self.v + dt * dt * self.gravity, f)
            pairs, reference = build_pairs(x, p.search_radius), x
            for _ in range(self.iterations):
                i, j = pairs[:, 0], pairs[:, 1]
                g = wendland_gradient(x[i] - x[j], p.h) / p.rho0
                constraint = compression(x, pairs, f).clamp_min(0)
                wall_gradient = walls_fill_gradient(x, f)
                own = torch.zeros_like(x).index_add(0, i, g).index_add(0, j, -g) + wall_gradient
                sq = g.square().sum(-1)
                norm2 = own.square().sum(-1).index_add(0, i, sq).index_add(0, j, sq)
                lam = -constraint / (norm2 + self.relaxation)
                coeff = (lam[i] + lam[j])[:, None] * g
                delta = torch.zeros_like(x).index_add(0, i, coeff).index_add(0, j, -coeff) + lam[:, None] * wall_gradient
                x = clamp_radius(x + truncate_moves(self.omega * delta, f), f)
                if float((x - reference).norm(dim=1).max()) > 0.5 * p.spacing:
                    pairs, reference = build_pairs(x, p.search_radius), x
            self.v = (x - start) / dt
            self.x = x


# ------------------------------------------------------------------------------------------------ metrics

def surface_height(x, station):
    """p95 of y over the particles within WAVE_GAUGE_HALF_WIDTH of x = station (energy_bench.surface_height)."""
    column = x[(x[:, 0] - station).abs() < WAVE_GAUGE_HALF_WIDTH, 1]
    return float(torch.quantile(column, 0.95)) if len(column) >= 5 else 0.0


def u_tube_levels(x, spacing):
    """(L, R, L95, R95): arm levels from the particle count above the throat (mass based) and the p95 surfaces."""
    left, right = x[:, 0] < U_TUBE_ARMS[0], x[:, 0] > U_TUBE_ARMS[1]
    above = x[:, 1] > U_TUBE_THROAT
    width_l, width_r = U_TUBE_ARMS[0], 0.9 - U_TUBE_ARMS[1]
    level_l = U_TUBE_THROAT + float((left & above).sum()) * spacing ** 2 / width_l
    level_r = U_TUBE_THROAT + float((right & above).sum()) * spacing ** 2 / width_r
    p95 = [float(torch.quantile(x[m, 1], 0.95)) if int(m.sum()) >= 5 else 0.0 for m in (left, right)]
    return level_l, level_r, p95[0], p95[1]


def sine_fit(values, times, omega):
    """values ~ a + A sin(omega t + phi): (A, phi in degrees, share of variance explained)."""
    values, times = np.asarray(values), np.asarray(times)
    basis = np.stack((np.ones_like(times), np.sin(omega * times), np.cos(omega * times)), 1)
    coeffs, *_ = np.linalg.lstsq(basis, values, rcond=None)
    fitted = basis @ coeffs
    share = 1 - np.var(values - fitted) / max(np.var(values), 1e-30)
    return float(np.hypot(coeffs[1], coeffs[2])), float(np.degrees(np.arctan2(coeffs[2], coeffs[1]))), float(share)


def wave_summary(gauges, times):
    near, mid = np.array(gauges).T
    omega = 2 * math.pi / WAVE_PERIOD
    near_amp, near_phase, near_share = sine_fit(near, times, omega)
    mid_amp, mid_phase, mid_share = sine_fit(mid, times, omega)
    lag = (near_phase - mid_phase) % 360.0
    travel = lag / 360.0 * WAVE_PERIOD
    return {
        "wave_amp_near_m": round(float(np.sqrt(2) * near.std()), 5), "wave_amp_mid_m": round(float(np.sqrt(2) * mid.std()), 5),
        "wave_fit_near_m": round(near_amp, 5), "wave_fit_mid_m": round(mid_amp, 5),
        "wave_fit_share_mid": round(mid_share, 3), "wave_phase_near_deg": round(near_phase, 1),
        "wave_phase_mid_deg": round(mid_phase, 1), "wave_lag_deg": round(lag, 1),
        "wave_speed_m_s": round((WAVE_GAUGES[1] - WAVE_GAUGES[0]) / travel, 3) if travel > 1e-6 else None,
        "wave_transmission": round(mid_amp / max(near_amp, 1e-9), 3),
        "wave_level_mid_m": round(float(mid.mean()), 5),
    }


def u_tube_summary(levels, dt):
    levels = np.array(levels)
    diff = levels[:, 0] - levels[:, 1]
    smooth = np.convolve(diff, np.ones(5) / 5, mode="same")
    smooth[:2], smooth[-2:] = diff[:2], diff[-2:]
    crossings = []
    for k in range(1, len(smooth)):
        a, b = smooth[k - 1], smooth[k]
        if (a > 0 >= b) or (a < 0 <= b):
            crossings.append((k - 1 + a / (a - b)) * dt + dt)   # frame k is at time (k + 1) dt
    # peak |L - R| of the initial offset and of every complete half swing (between two crossings)
    bounds = [0] + [int(round(c / dt)) - 1 for c in crossings]
    extrema = [float(np.abs(diff[a:b]).max()) for a, b in zip(bounds, bounds[1:]) if b > a]
    ratios = [b / a for a, b in zip(extrema[1:], extrema[2:]) if a > 1e-6]   # swing to swing, not the offset
    tail = diff[-int(2 / dt):]
    p95 = levels[:, 2] - levels[:, 3]
    return {
        "ut_first_zero_s": round(crossings[0], 3) if crossings else None,
        "ut_crossings": len(crossings),
        "ut_period_s": round(2 * float(np.mean(np.diff(crossings[:6]))), 3) if len(crossings) >= 3 else None,
        "ut_overshoot": round(extrema[1] / extrema[0], 3) if len(extrema) >= 2 else None,
        "ut_decay_per_half": round(float(np.mean(ratios[:4])), 3) if ratios else None,
        "ut_min_diff_m": round(float(diff.min()), 4),
        "ut_final_abs_m": round(float(np.abs(tail).mean()), 4),
        "ut_final_signed_m": round(float(tail.mean()), 4),
        "ut_final_abs_p95_m": round(float(np.abs(p95[-int(2 / dt):]).mean()), 4),
        "ut_diff_at": {f"{t}s": round(float(diff[int(t / dt) - 1]), 4) for t in (1, 2, 5, 10, 20) if t / dt <= len(diff)},
    }


def load_reference():
    for folder in REFERENCE_PATHS:
        path = ROOT / folder / REFERENCE_NAME
        if path.exists():
            return np.load(path, allow_pickle=True)["positions"].astype(np.float64)
    return None


def run(runner, name, seconds):
    """Advance `runner` for `seconds` at 60 Hz on scene `name` and return the metric row."""
    scene = runner.scene
    dt = 1.0 / HZ
    steps = int(round(seconds * HZ))
    elapsed, diverged = 0.0, None
    mean_c, p99_c, max_c, signed_c, spray, heights = [], [], [], [], [], []
    speed2, pos_speed2, gauges, gauge_times, levels, fronts = [], [], [], [], [], {}
    height0 = float(runner.x[:, 1].mean())
    for s in range(1, steps + 1):
        start = runner.x.clone()
        sync()
        t = time.perf_counter()
        runner.advance(s)
        sync()
        elapsed += time.perf_counter() - t
        x, v = runner.x, runner.v
        if not torch.isfinite(x).all() or float(v.abs().max()) > 50:
            diverged = round(s * dt, 3)
            break
        c = compression(x, build_pairs(x, scene.h), runner.fields())
        mean_c.append(float(c.clamp_min(0).mean()))
        p99_c.append(float(torch.quantile(c, 0.99)))
        max_c.append(float(c.max()))
        signed_c.append(float(c.mean()))
        heights.append(float(x[:, 1].mean()))
        if s % 5 == 0:
            spray.append(float(isolated_fraction(runner)))
        time_s = s * dt
        if name == "pool" and time_s > POOL_TAIL[0]:
            speed2.append(float(v.square().sum(1).mean()))
            pos_speed2.append(float(((x - start) / dt).square().sum(1).mean()))
        if name == "wave_tank" and time_s >= WAVE_FROM:
            gauges.append([surface_height(x, g) for g in WAVE_GAUGES])
            gauge_times.append(time_s)
        if name == "u_tube":
            levels.append(u_tube_levels(x, scene.spacing))
        if name == "dambreak" and s in (30, 60):
            fronts[s] = float(torch.quantile(x[:, 0], 0.99))
    frames = len(mean_c)
    row = {"scene": name, "particles": int(len(runner.x)), "spacing": round(scene.spacing, 5), "seconds": seconds,
           "frames": frames, "diverged_s": diverged, "ms_per_frame": round(1000 * elapsed / max(frames, 1), 2),
           "mean_c": round(float(np.mean(mean_c)), 5) if frames else None,
           "p99_c": round(float(np.mean(p99_c)), 5) if frames else None,
           "max_c": round(float(np.max(max_c)), 4) if frames else None,
           "mean_signed_c": round(float(np.mean(signed_c)), 5) if frames else None,
           "spray_pct": round(100 * float(np.mean(spray)), 2) if spray else None,
           "height_ratio": round(float(np.mean(heights[-int(HZ):])) / height0, 4) if frames >= HZ else None}
    if diverged is not None:
        return row
    if name == "pool" and speed2:
        row["agitation"] = round(math.sqrt(np.mean(speed2)), 4)
        row["pos_agitation"] = round(math.sqrt(np.mean(pos_speed2)), 4)
    if name == "wave_tank" and len(gauges) >= 10:
        row.update(wave_summary(gauges, gauge_times))
        wave_frames = slice(int(WAVE_FROM * HZ) - 1, None)
        row["wave_height_ratio"] = round(float(np.mean(heights[wave_frames])) / height0, 4)
    if name == "u_tube" and len(levels) >= HZ:
        row.update(u_tube_summary(levels, dt))
    if name == "dambreak":
        row["front_0.5s_m"] = round(fronts.get(30, float("nan")), 4)
        row["front_1.0s_m"] = round(fronts.get(60, float("nan")), 4)
        reference = load_reference()
        if reference is not None and reference.shape[1] == len(runner.x):
            row["front_ref_0.5s_m"] = round(float(np.quantile(reference[30, :, 0], 0.99)), 4)
            row["front_ref_1.0s_m"] = round(float(np.quantile(reference[60, :, 0], 0.99)), 4)
    return row


# ------------------------------------------------------------------------------------------------ methods

def build_runner(method, scene, scenario, device, network=None):
    """Runner for a method name: dfsph-budget | dfsph-quality [-s4] [-xsph], pbf-k6 | pbf-x2-k4 [-w1.0], learned-k5
    (J1 finish)."""
    parts = method.split("-")
    if parts[0] == "dfsph":
        substeps = next((int(p[1:]) for p in parts[2:] if p.startswith("s") and p[1:].isdigit()), 2)
        xsph = 0.05 if "xsph" in parts else 0.0
        if parts[1] == "budget":
            return DFSPH(scene, scenario, device, substeps=substeps, iterations=(2, 4), xsph=xsph)
        return DFSPH(scene, scenario, device, substeps=substeps, tolerance=1e-3, caps=(50, 100), xsph=xsph)
    if parts[0] == "pbf":   # pbf[-xS]-kK[-wOMEGA]
        substeps = next((int(p[1:]) for p in parts[1:] if p.startswith("x")), 1)
        iterations = next(int(p[1:]) for p in parts[1:] if p.startswith("k"))
        omega = next((float(p[1:]) for p in parts[1:] if p.startswith("w")), 0.5)
        return PBF(scene, scenario, device, iterations=iterations, substeps=substeps, omega=omega)
    if parts[0] == "learned":
        return LearnedRunner(scene, scenario, device, make_stepper(network, int(parts[1][1:]), 1, 0.0))
    raise ValueError(f"unknown method {method!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="dfsph-budget,dfsph-quality,pbf-k6,pbf-x2-k4")
    parser.add_argument("--weights", default="../runs/ckpt/e5-b3-long.pt", help="checkpoint for learned-kN")
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--max-seconds", type=float, default=0.0, help="cap every scene's duration (smoke tests)")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = args.methods.split(",")
    network = load_network(args.weights, device) if any(m.startswith("learned") for m in methods) else None
    out = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out = open(args.output, "a")
    for method in methods:
        for name in args.scenes.split(","):
            scene, scenario = bench_scene(name, args.count)
            seconds = min(SECONDS[name], args.max_seconds) if args.max_seconds else SECONDS[name]
            runner = build_runner(method, scene, scenario, device, network)
            row = {"method": method, "count": args.count, **run(runner, name, seconds)}
            if isinstance(runner, DFSPH):
                row.update(runner.summary())
            print(json.dumps(row), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
