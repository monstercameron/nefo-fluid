"""Differentiable PyTorch PBF matching engine/pbf.cu and webgpu/shaders/pbf.wgsl, with a lambda-initialiser hook.

Design: review/lambda-init-design.md. One 60 Hz frame = S substeps (dt = 1 / (60 S)); each substep, as pbf.cu:
    predict   v += g dt (speed cap), x* = project(x + dt v) at the substep's end obstacle pose
    pairs     every j within h of x*_i, as a padded list (N, K) (dense search; an overflow of K raises, never truncates)
    [init]    optional: Lambda0 (an accumulated multiplier) applied once through the pressure gradient (omega 1, no
              s_corr): the deterministic warm start gamma * Lambda_prev, or the learned residual on top of it
    I x       lambda_i = -C_i^+ / (sum_k |grad_k C_i|^2 + eps), C_i = sum_j W_ij / rho0 + fill_i - 1, then
              x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i]
              (move cap, project), Jacobi; optional Chebyshev semi-iterative acceleration (Wang 2015)
    velocity  v = (x* - x) / dt, x = x*; XSPH v += c sum_j W_ij / rho0 (v_j - v_i) (pairs from the predicted list)
The accumulated multiplier Lambda = Lambda0 + sum_k omega lambda_k is kept per particle for the next substep's warm start.
Single-material water only (no mass weights, no material viscosity): the scenes the initialiser targets first.
The pair passes are torch.compile'd with every scene constant passed as a tensor, so one compiled graph serves every
scene and particle count.

Usage (from sim/):
    python lam_pbf.py match --count 1800 --seconds 2        # torch vs engine/pbf.py (CUDA) on 3 scenes
    python lam_pbf.py controls --count 1800                 # classical controls: pool RMS, bulk C, wave amplitude
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from fluid import GRAVITY, KERNEL_RADIUS, Scene, WALL_FILL, lattice_rest_density, obstacle_rows
import scenarios

HZ = 60
ROOT = Path(__file__).resolve().parent.parent
MAXN = 48          # padded neighbour slots (2D rest lattice: 20 within h; pbf.cu MAXN 64)
# scene constants, packed in one tensor so compiled kernels do not specialise on them
H, RHO0, WC, GRADC, EPS, SCORRK, INVDQ, TW, WALLR, MAXMOVE = range(10)
torch._dynamo.config.cache_size_limit = 64
COMPILE = os.environ.get("LAM_PBF_COMPILE", "1") == "1"


def _compiled(fn):
    return torch.compile(fn, dynamic=True) if COMPILE else fn


@dataclass
class PBFOptions:
    """engine/pbf.py DEFAULTS, plus the initialiser and acceleration controls."""
    substeps: int = 4
    iterations: int = 6
    omega: float = 0.8
    relaxation: float = 0.01
    scorr: float = 0.1
    scorr_dq: float = 0.2
    xsph: float = 0.02
    max_move: float = 0.5
    max_speed: float = 10.0
    warm_gamma: float = 0.0          # deterministic warm start Lambda0 = gamma * Lambda_prev (0: cold, as pbf.cu)
    chebyshev_rho: float = 0.0       # Chebyshev semi-iterative acceleration with this spectral radius (0: off)


def _shape(q):
    return max(1 - q, 0.0) ** 4 * (1 + 4 * q)


def kernel_rows(rows: torch.Tensor) -> torch.Tensor:
    """fluid.obstacle_rows (M, 6) -> pbf.cu kernel rows (M, 8): box (0, cx, cy, hx, hy, cos, sin, 0), capsule (1, ax, ay,
    bx - ax, by - ay, r, 1 / |b - a|^2, 0); cos/sin in float64 as engine/pbf.py set_obstacles."""
    out = torch.zeros(len(rows), 8, dtype=torch.float64)
    for o, (kind, a, b, c, d, e) in enumerate(rows.double().tolist()):
        if kind == 0:
            out[o] = torch.tensor([0, a, b, c, d, math.cos(e), math.sin(e), 0])
        else:
            bx, by = c - a, d - b
            out[o] = torch.tensor([1, a, b, bx, by, e, 1.0 / max(bx * bx + by * by, 1e-30), 0])
    return out.float()


# ------------------------------------------------------------------------------------------------ pbf.cu device functions

def wall_fill_both(d, k, wf):
    """Wall fill G(d) and dG/dd (pbf.cu wall_fill, wall_fill_grad), Horner form, on any shape."""
    q = d / k[H]
    u = 1 - q.clamp(0, 1)
    n = wf.shape[0]
    g = torch.zeros_like(u) + wf[n - 1]
    dg = torch.zeros_like(u) + n * wf[n - 1]
    for p in range(n - 2, -1, -1):
        g = g * u + wf[p]
        dg = dg * u + (p + 1) * wf[p]
    g = g * u
    dg = torch.where((q >= 0) & (q <= 1), -dg / k[H], torch.zeros_like(dg))
    return g, dg


def obstacles(p, rows):
    """Signed distances (N, M) and outward normals (N, M, 2) of p (N, 2) to kernel rows (M, 8) (pbf.cu obstacle: box
    rows of kind 0, capsule rows of kind 1; on or inside a box face, that face's normal)."""
    px, py = p[:, 0:1] - rows[None, :, 1], p[:, 1:2] - rows[None, :, 2]
    a3, a4, a5, a6 = (rows[None, :, c] for c in (3, 4, 5, 6))
    lx, ly = a5 * px + a6 * py, -a6 * px + a5 * py          # box: centre r1 r2, half r3 r4, cos r5, sin r6
    qx, qy = lx.abs() - a3, ly.abs() - a4
    one = torch.ones_like(lx)
    sx, sy = torch.where(lx >= 0, one, -one), torch.where(ly >= 0, one, -one)
    ox, oy = qx.clamp_min(0), qy.clamp_min(0)
    dout = (ox * ox + oy * oy + 1e-30).sqrt()
    inv = 1.0 / dout.clamp_min(1e-12)
    outside = (qx > 0) | (qy > 0)
    xface = qx > qy
    zero = torch.zeros_like(sx)
    dbox = torch.where(outside, dout, torch.where(xface, qx, qy))
    gx = torch.where(outside, sx * ox * inv, torch.where(xface, sx, zero))
    gy = torch.where(outside, sy * oy * inv, torch.where(xface, zero, sy))
    bnx, bny = a5 * gx - a6 * gy, a6 * gx + a5 * gy
    t = ((px * a3 + py * a4) * a6).clamp(0, 1)              # capsule: a r1 r2, b - a r3 r4, radius r5, 1/|b-a|^2 r6
    wx, wy = px - a3 * t, py - a4 * t
    length = (wx * wx + wy * wy + 1e-30).sqrt()
    sl = torch.rsqrt((a3 * a3 + a4 * a4).clamp_min(1e-30))
    axis = length < 1e-12
    cnx = torch.where(axis, -a4 * sl, wx / length)
    cny = torch.where(axis, a3 * sl, wy / length)
    isbox = rows[None, :, 0] == 0
    d = torch.where(isbox, dbox, length - a5)
    return d, torch.stack((torch.where(isbox, bnx, cnx), torch.where(isbox, bny, cny)), 2)


def _box_clamp(p, k):
    r = k[WALLR]
    return torch.stack((torch.minimum(torch.maximum(p[:, 0], r), k[TW] - r), torch.maximum(p[:, 1], r)), 1)


def project(p, rows, k):
    """Tank box [r, tw - r] x [r, inf), then every obstacle in turn to distance >= r, then the box (pbf.cu project)."""
    p = _box_clamp(p, k)
    if rows.shape[0]:
        for o in range(rows.shape[0]):
            d, nrm = obstacles(p, rows[o:o + 1])
            p = p + (k[WALLR] - d).clamp_min(0) * nrm[:, 0]
        p = _box_clamp(p, k)
    return p


def fill(p, rows, k, wf):
    """Wall + obstacle fill and its gradient (pbf.cu fill: inclusion-exclusion in obstacle order)."""
    dist = torch.stack((p[:, 0], k[TW] - p[:, 0], p[:, 1]), 1)
    m = rows.shape[0]
    if m:
        dob, nrm = obstacles(p, rows)
        dist = torch.cat((dist, dob), 1)
    G, dG = wall_fill_both(dist, k, wf)
    S = G[:, 0] + G[:, 1]
    Fl = G[:, 2]
    f = S + Fl - S * Fl
    gx = (dG[:, 0] - dG[:, 1]) * (1 - Fl)
    gy = dG[:, 2] * (1 - S)
    for o in range(m):
        Go = G[:, 3 + o]
        on = Go > 0
        gd = (1 - f) * dG[:, 3 + o]
        gx = torch.where(on, gx * (1 - Go) + gd * nrm[:, o, 0], gx)
        gy = torch.where(on, gy * (1 - Go) + gd * nrm[:, o, 1], gy)
        f = torch.where(on, f + Go - f * Go, f)
    return f, torch.stack((gx, gy), 1)


def pair_geometry(p, nb, valid, k):
    """Per slot (N, K): offset x_i - x_j, kernel shape (1 - q)^4 (1 + 4q) and gradient scale gradC (1 - q)^3 (zero on
    empty slots and beyond h)."""
    d = p[:, None, :] - p[nb]
    r = (d.square().sum(2) + 1e-30).sqrt()
    t = (1 - r / k[H]).clamp_min(0) * valid
    shape = t.square().square() * (1 + 4 * r / k[H])
    gs = k[GRADC] * t * t * t
    return d, shape, gs


def _lambda_pass(p, nb, valid, rows, k, wf):
    """pbf.cu k_lambda: C_i, the denominator D_i = |grad_i C_i|^2 + sum_j |grad_j C_i|^2, fill, fill gradient, shape sum
    (self included), plus the pair geometry for the delta pass."""
    d, shape, gs = pair_geometry(p, nb, valid, k)
    g = (gs / k[RHO0])[..., None] * d
    ssum = 1 + shape.sum(1)
    o = g.sum(1)
    sq = g.square().sum((1, 2))
    fl, fg = fill(p, rows, k, wf)
    C = k[WC] * ssum / k[RHO0] + fl - 1
    D = (o + fg).square().sum(1) + sq
    return C, D, fl, fg, ssum, d, shape, gs


def _delta_pass(p, nb, lam, d, shape, gs, fg, rows, k, omega, scorr_k):
    """pbf.cu k_delta: x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i],
    capped at max_move, projected."""
    ratio = shape * k[INVDQ]
    coef = lam[:, None] + lam[nb] - scorr_k * ratio.square().square()
    dp = ((coef * gs)[..., None] * d).sum(1)
    dp = omega * (dp / k[RHO0] + lam[:, None] * fg)
    length = (dp.square().sum(1, keepdim=True) + 1e-30).sqrt()
    dp = dp * (k[MAXMOVE] / length).clamp(max=1.0)
    return project(p + dp, rows, k)


lambda_pass = _compiled(_lambda_pass)
delta_pass = _compiled(_delta_pass)
project_c = _compiled(project)


class TorchPBF:
    """One scene. State: x, v (N, 2) and the accumulated multiplier lam_acc (N,) in the original particle order."""

    def __init__(self, scene: Scene, scenario=None, *, device="cuda", dtype=torch.float32, options=None):
        if scene.block_materials or scene.viscosity:
            raise ValueError("TorchPBF: single-material inviscid water only")
        self.scene, self.scenario = scene, scenario
        self.o = o = options or PBFOptions()
        self.device, self.dtype = torch.device(device), dtype
        s, tw = scene.spacing, scene.tank_width
        self.s = s
        self.h = h = KERNEL_RADIUS * s
        self.rho0 = lattice_rest_density(s, h)
        self.dt = 1.0 / (HZ * o.substeps)
        self.wC, self.gradC = 7.0 / (math.pi * h * h), -140.0 / (math.pi * h ** 4)
        reach = math.ceil(h / s) + 1
        norm2 = 0.0     # sum |grad_j C_i|^2 of an interior particle of the rest lattice
        for a in range(-reach, reach + 1):
            for c in range(-reach, reach + 1):
                r = math.hypot(a * s, c * s)
                if 0 < r < h:
                    norm2 += (self.gradC * (1 - r / h) ** 3 * r / self.rho0) ** 2
        self.norm2 = norm2
        self.eps = o.relaxation * norm2
        self.scorr_k = o.scorr / norm2
        self.hsq = float(torch.tensor(h, dtype=torch.float32).square())
        self.interior_shape = self.rho0 / self.wC     # shape sum (self included) of an interior lattice particle
        tensor = dict(device=self.device, dtype=dtype)
        self.k = torch.tensor([h, self.rho0, self.wC, self.gradC, self.eps, self.scorr_k, 1.0 / _shape(o.scorr_dq), tw,
                               0.5 * s, o.max_move * s], **tensor)
        self.wf = torch.tensor([float(c) for c in WALL_FILL], **tensor)
        self.zero, self.one = torch.zeros((), **tensor), torch.ones((), **tensor)
        self.gravity = torch.tensor([0.0, -GRAVITY * self.dt], **tensor)
        self.nobs = len(scene.obstacles)
        self.moving = any(len(ob) > 6 and ob[6] for ob in scene.obstacles)
        self.no_rows = torch.zeros(0, 8, **tensor)
        self.static_rows = kernel_rows(obstacle_rows(scene.obstacles)).to(**tensor) if self.nobs else self.no_rows
        x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
        self.n = len(x0)
        self.frame = 0
        self.last_comp = None
        self.load_state(x0, v0)

    # ------------------------------------------------------------------ state

    def load_state(self, x, v, lam_acc=None):
        self.x = x.to(self.device, self.dtype).clone()
        self.v = v.to(self.device, self.dtype).clone()
        self.lam_acc = (torch.zeros(self.n, device=self.device, dtype=self.dtype) if lam_acc is None
                        else lam_acc.to(self.device, self.dtype).clone())

    def rows_at(self, frame, sub):
        """Obstacle kernel rows at the end of substep `sub` of frame `frame` (viewer3d/server.py pbf_step)."""
        if not self.moving:
            return self.static_rows
        t = (frame + (sub + 1) / self.o.substeps) / HZ
        return kernel_rows(obstacle_rows(self.scene.obstacles, t)).to(self.device, self.dtype)

    # ------------------------------------------------------------------ pairs and constraint

    def pairs(self, p):
        """Padded neighbour list nb (N, MAXN) and its mask: every j != i with |p_i - p_j|^2 < h^2 (float32 test, as
        k_neighbours). Not differentiated."""
        q = p.detach().float()
        d2 = (q[:, None, :] - q[None, :, :]).square().sum(-1)
        d2.fill_diagonal_(float("inf"))
        close, nb = torch.topk(d2, MAXN, dim=1, largest=False)
        valid = close < self.hsq
        if bool(valid[:, -1].any()):
            raise RuntimeError(f"TorchPBF: a particle has {MAXN}+ neighbours within h (raise MAXN)")
        return nb, valid.to(self.dtype)

    def density(self, p, nb, valid, rows):
        C, D, fl, fg, ssum, d, shape, gs = lambda_pass(p, nb, valid, rows, self.k, self.wf)
        return {"C": C, "D": D, "fill": fl, "fgrad": fg, "shape_sum": ssum, "pair": (d, shape, gs)}

    def lam_of(self, dens):
        C = dens["C"]
        return torch.where(C > 0, -C / (dens["D"] + self.eps), torch.zeros_like(C))

    def delta(self, p, nb, lam, dens, rows, omega, scorr=True):
        d, shape, gs = dens["pair"]
        return delta_pass(p, nb, lam, d, shape, gs, dens["fgrad"], rows, self.k, omega * self.one,
                          self.k[SCORRK] if scorr else self.zero)

    def density_rate(self, v, nb, dens):
        """dt C-dot_i: sum_j grad W_ij / rho0 . (v_i - v_j) dt + grad fill_i . v_i dt (static boundary)."""
        d, _, gs = dens["pair"]
        rate = ((gs / self.rho0)[..., None] * d * (v[:, None, :] - v[nb])).sum((1, 2))
        return (rate + (dens["fgrad"] * v).sum(1)) * self.dt

    # ------------------------------------------------------------------ substep

    def substep(self, sub, initialiser=None, record=None):
        """One substep. initialiser(sim, features) -> Lambda0 residual in units of s^2 (or None: warm start only).
        record: optional dict that receives per-substep diagnostics (differentiable tensors)."""
        o, dt = self.o, self.dt
        rows = self.rows_at(self.frame, sub)
        v = self.v + self.gravity
        sp = (v.square().sum(1, keepdim=True) + 1e-30).sqrt()
        v = v * (o.max_speed / sp).clamp(max=1.0)
        p = project_c(self.x + dt * v, rows, self.k)
        nb, valid = self.pairs(p)
        lam_prev = self.lam_acc
        lam0 = o.warm_gamma * lam_prev if o.warm_gamma else None
        dens0 = None
        if initialiser is not None:
            dens0 = self.density(p, nb, valid, rows)
            feats = self.features(v, nb, valid, dens0, lam_prev)
            resid = initialiser(self, feats)
            base = lam0 if lam0 is not None else torch.zeros_like(lam_prev)
            lam0 = torch.minimum(base + self.s ** 2 * resid * feats["mask"], torch.zeros_like(base))
        acc = torch.zeros_like(lam_prev)
        if lam0 is not None:
            dens0 = self.density(p, nb, valid, rows) if dens0 is None else dens0
            p = self.delta(p, nb, lam0, dens0, rows, 1.0, scorr=False)
            acc = acc + lam0
        cheb = o.chebyshev_rho
        p_prev, acc_prev, w_cheb = p, acc, 1.0
        dens = None
        for it in range(o.iterations):
            dens = self.density(p, nb, valid, rows)
            lam = self.lam_of(dens)
            p_hat = self.delta(p, nb, lam, dens, rows, o.omega)
            acc_hat = acc + o.omega * lam
            if cheb:
                w_cheb = 1.0 if it == 0 else (2 / (2 - cheb ** 2) if it == 1 else 4 / (4 - cheb ** 2 * w_cheb))
                p_new = project_c(w_cheb * (p_hat - p_prev) + p_prev, rows, self.k)
                acc_new = w_cheb * (acc_hat - acc_prev) + acc_prev
                p_prev, acc_prev = p, acc
                p, acc = p_new, acc_new
            else:
                p, acc = p_hat, acc_hat
        if record is not None:
            dens_end = self.density(p, nb, valid, rows)
            record.setdefault("C_end", []).append(dens_end["C"])
            record.setdefault("div_end", []).append(self.density_rate((p - self.x) / dt, nb, dens_end))
            record.setdefault("lam_end", []).append(acc)
        self.last_comp = dens["C"].clamp_min(0) if dens is not None else None
        v = (p - self.x) / dt
        self.x = p
        _, shape, _ = pair_geometry(p, nb, valid, self.k)   # XSPH on the new positions, predicted list (pbf.cu k_xsph)
        acc_v = (shape[..., None] * (v[nb] - v[:, None, :])).sum(1)
        self.v = v + (o.xsph * self.wC / self.rho0) * acc_v
        self.lam_acc = acc

    def step(self, initialiser=None, record=None):
        for sub in range(self.o.substeps):
            self.substep(sub, initialiser, record)
        self.frame += 1

    # ------------------------------------------------------------------ initialiser features

    def features(self, v, nb, valid, dens, lam_prev):
        """Dimensionless per-particle inputs of the initialiser (review/lambda-init-design.md, Inputs)."""
        s2 = self.s ** 2
        C = dens["C"]
        rate = self.density_rate(v, nb, dens)
        lam_jac = self.lam_of(dens)
        count = valid.sum(1)
        _, shape, _ = dens["pair"]
        wsum = dens["shape_sum"]

        def smooth(f):   # kernel-weighted neighbourhood mean (self included): free in the lambda pass
            return (f + (shape * f[nb]).sum(1)) / wsum

        cfeat = torch.asinh(C / 0.01)
        lfeat = torch.asinh(lam_prev / s2 / 0.01)
        rfeat = torch.asinh(rate / 0.01)
        cols = [
            cfeat,
            (C > 0).to(C.dtype),
            rfeat,
            torch.asinh(lam_jac / s2 / 0.01),
            torch.log10(dens["D"] * s2 + 1e-12),
            lfeat,
            dens["fill"],
            dens["fgrad"].norm(dim=1) * self.s,
            wsum / self.interior_shape,
            count / 20.0,
            torch.full_like(C, math.log10(GRAVITY * self.dt ** 2 / self.s)),
            smooth(cfeat),
            smooth(lfeat),
            smooth(rfeat),
        ]
        return {"x": torch.stack(cols, 1), "mask": (count >= 4).to(C.dtype)}


FEATURES = 14


# ------------------------------------------------------------------------------------------------ scenes and metrics

def make_scene(name, count):
    """(Scene, Scenario or None): the gallery scenario, or the pool / dam break of sim/baselines.py bench_scene."""
    if name in scenarios.BUILDERS:
        sc = scenarios.make(name, count)
        return sc.scene, sc
    if name == "pool":
        return Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.25, 0.0, 0.0)], spacing=math.sqrt(0.4 / count),
                     jitter=0.01), None
    if name == "dambreak":
        return Scene(tank_width=1.6, blocks=[(0.0, 0.0, 0.4, 0.8, 0.0, 0.0)], spacing=math.sqrt(0.32 / count),
                     jitter=0.05), None
    raise ValueError(f"unknown scene {name!r}")


def column_heights(x, tank_w, width):
    """p95 height per column of the given width (NaN where empty)."""
    edges = torch.arange(0.0, tank_w + 1e-9, width)
    out = []
    for a, b in zip(edges[:-1].tolist(), edges[1:].tolist()):
        y = x[(x[:, 0] >= a) & (x[:, 0] < b), 1]
        out.append(torch.quantile(y.float(), 0.95).item() if len(y) else float("nan"))
    return torch.tensor(out)


def gauge_height(x, station, half=0.05):
    y = x[(x[:, 0] - station).abs() < half, 1]
    return torch.quantile(y.float(), 0.95).item() if len(y) else float("nan")


def bulk_compression(sim: TorchPBF, x):
    """Signed C = rho/rho0 + fill - 1 (all pairs), on bulk particles: 2+ neighbours within 1.5 s and deeper than h below
    the top of their h-wide column (webgpu/PBF_AUDIT.md section 3)."""
    with torch.no_grad():
        nb, valid = sim.pairs(x)
        dens = sim.density(x, nb, valid, sim.rows_at(sim.frame - 1, sim.o.substeps - 1))
        d = (x[:, None, :] - x[nb]).norm(dim=2)
        close = ((d < 1.5 * sim.s) & (valid > 0)).sum(1)
        col = (x[:, 0] / sim.h).long()
        top = torch.full((int(col.max()) + 1,), -1e9, device=x.device, dtype=x.dtype).scatter_reduce(
            0, col, x[:, 1], "amax")
        bulk = (close >= 2) & (x[:, 1] < top[col] - sim.h)
        return dens["C"][bulk]


def run_metrics(scene_name, count, options, seconds, device="cuda"):
    """Pool: RMS speed and bulk C over the last 3 s. Wave tank: mid-tank (x = 0.75 m) amplitude sqrt(2) std of the
    p95 height from 2 s. Dam break: p98 front for y < 0.1 m at 0.4 s. Plus mean post-solve C+ (all particles)."""
    scene, sc = make_scene(scene_name, count)
    sim = TorchPBF(scene, sc, device=device, options=options)
    frames = int(round(seconds * HZ))
    speeds, comps, gauges, cplus = [], [], [], []
    front = None
    t0 = time.time()
    with torch.no_grad():
        for f in range(frames):
            sim.step()
            t = (f + 1) / HZ
            cplus.append(sim.last_comp.mean().item())
            if not torch.isfinite(sim.x).all():
                return {"scene": scene_name, "n": sim.n, "diverged_frame": f}
            if scene_name == "pool" and t > seconds - 3.0:
                speeds.append(sim.v.square().sum(1).mean().item())
                if f % 10 == 0:
                    comps.append(bulk_compression(sim, sim.x))
            if scene_name == "wave_tank" and t >= 2.0:
                gauges.append(gauge_height(sim.x, 0.75))
            if scene_name == "dambreak" and f + 1 == round(0.4 * HZ):
                xs = sim.x[sim.x[:, 1] < 0.1, 0]
                front = torch.quantile(xs, 0.98).item()
    out = {"scene": scene_name, "n": sim.n, "config": f"{options.substeps}x{options.iterations}",
           "warm_gamma": options.warm_gamma, "chebyshev": options.chebyshev_rho, "seconds": seconds,
           "C_plus_mean": sum(cplus[len(cplus) // 2:]) / max(1, len(cplus) - len(cplus) // 2),
           "wall_s": round(time.time() - t0, 1)}
    if speeds:
        out["pool_rms_mm_s"] = 1000 * math.sqrt(sum(speeds) / len(speeds))
        c = torch.cat(comps)
        out["bulk_C_mean_pct"] = 100 * c.mean().item()
        out["bulk_C_p99_pct"] = 100 * torch.quantile(c, 0.99).item()
    if gauges:
        g = torch.tensor(gauges)
        g = g[torch.isfinite(g)]
        out["wave_amp_mm"] = 1000 * math.sqrt(2) * g.std().item()
    if front is not None:
        out["front_0p4_m"] = front
    return out


# ------------------------------------------------------------------------------------------------ CUDA match

def cuda_engine(scene, substeps, iterations):
    sys.path.insert(0, str(ROOT / "engine"))
    from pbf import PBFEngine   # noqa: E402  (engine/pbf.py, run only)
    return PBFEngine(scene, hz=HZ, substeps=substeps, iterations=iterations)


def match(count, seconds, scenes, out_path):
    """Torch (fp32 and fp64) against engine/pbf.py on the same initial state at 4 x 6 (the engine default)."""
    rows = []
    checkpoints = sorted({1, round(0.5 * HZ), round(1.0 * HZ), round(seconds * HZ)})
    pbf_cu = (ROOT / "engine" / "pbf.cu").read_bytes()
    revision = hashlib.md5(pbf_cu).hexdigest()[:12]
    for name in scenes:
        scene, sc = make_scene(name, count)
        eng = cuda_engine(scene, 4, 6)
        eng2 = cuda_engine(scene, 4, 6)      # a second CUDA run: its atomics-ordered sums set the chaos floor
        t32 = TorchPBF(scene, sc)
        t64 = TorchPBF(scene, sc, dtype=torch.float64)
        x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
        eng.load_state(x0.cuda(), v0.cuda())
        eng2.load_state(x0.cuda(), v0.cuda())
        width = scene.spacing * KERNEL_RADIUS
        for f in range(checkpoints[-1]):
            for e in (eng, eng2):
                if t32.moving:
                    e.set_obstacles([obstacle_rows(scene.obstacles, (f + (k + 1) / 4) / HZ) for k in range(4)])
                e.step()
            with torch.no_grad():
                t32.step()
                t64.step()
            if f + 1 in checkpoints:
                torch.cuda.synchronize()
                xc, x32, x64 = eng.positions().double().cpu(), t32.x.double().cpu(), t64.x.cpu()
                xc2 = eng2.positions().double().cpu()
                hc, h32, h64, hc2 = (column_heights(x, scene.tank_width, width) for x in (xc, x32, x64, xc2))
                rms = lambda a, b: (a - b).square().sum(1).mean().sqrt().item()
                hrms = lambda a, b: ((a - b)[torch.isfinite(a - b)].square().mean().sqrt().item())
                row = {"scene": name, "n": t32.n, "t": (f + 1) / HZ, "spacing_mm": 1000 * scene.spacing,
                       "pos_rms_mm_torch32_vs_cuda": 1000 * rms(x32, xc),
                       "pos_rms_mm_torch64_vs_cuda": 1000 * rms(x64, xc),
                       "pos_rms_mm_torch32_vs_torch64": 1000 * rms(x32, x64),
                       "height_rms_mm_torch32_vs_cuda": 1000 * hrms(h32, hc),
                       "height_rms_mm_torch64_vs_cuda": 1000 * hrms(h64, hc),
                       "height_rms_mm_torch32_vs_torch64": 1000 * hrms(h32, h64),
                       "pos_rms_mm_cuda_vs_cuda_rerun": 1000 * rms(xc2, xc),
                       "height_rms_mm_cuda_vs_cuda_rerun": 1000 * hrms(hc2, hc),
                       "pbf_cu_md5": revision}
                rows.append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match")
    m.add_argument("--count", type=int, default=1800)
    m.add_argument("--seconds", type=float, default=2.0)
    m.add_argument("--scenes", default="dambreak,u_tube,wave_tank")
    m.add_argument("--output", default="../results/lambda_init/match.jsonl")
    c = sub.add_parser("controls")
    c.add_argument("--count", type=int, default=1800)
    c.add_argument("--configs", default="4x1,4x2,4x2:ws0.5,4x2:ws0.8,4x1:ws0.8,4x4,4x6")
    c.add_argument("--scenes", default="pool,wave_tank,dambreak")
    c.add_argument("--output", default="../results/lambda_init/controls.jsonl")
    a = ap.parse_args()
    if a.cmd == "match":
        match(a.count, a.seconds, a.scenes.split(","), a.output)
        return
    seconds = {"pool": 10.0, "wave_tank": 8.0, "dambreak": 0.5}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in a.configs.split(","):
        base, *mods = spec.split(":")
        S, I = (int(v) for v in base.split("x"))
        opts = PBFOptions(substeps=S, iterations=I)
        for mod in mods:
            if mod.startswith("ws"):
                opts.warm_gamma = float(mod[2:])
            elif mod.startswith("cheb"):
                opts.chebyshev_rho = float(mod[4:])
        for name in a.scenes.split(","):
            row = run_metrics(name, a.count, opts, seconds[name])
            row["spec"] = spec
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            with out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
