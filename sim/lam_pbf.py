"""Differentiable PyTorch PBF twin of the audited solver (webgpu/shaders/pbf.wgsl, engine/pbf.cu), with warm-start,
release and initialiser hooks, and the PBF_AUDIT gate metrics.

Design: review/lambda-init-design.md; peer round 11. One 60 Hz frame = S substeps (dt = 1 / (60 S)); each substep:
    predict   v += g dt (speed cap), x* = project(x + dt v) at the substep's end obstacle pose
    pairs     every j within h + skin of x*_i (skin 0.5 spacings, as the audited WGSL default), padded (N, K) list, K
              grown past MAXN instead of truncating; the passes keep r < h at the current positions
    [init]    optional Lambda0 (an accumulated multiplier) applied once through the pressure gradient (omega 1, no s_corr):
              the deterministic warm start gamma_i Lambda_prev (optionally bulk-gated), or a learned head; masked to 0
              on particles with < 4 neighbours within h
    I x       lambda_i = -C_i^+ / (sum_k |grad_k C_i|^2 + eps), C_i = sum_j W_ij / rho0 + fill_i - 1, then
              x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i]
              (move cap, project), Jacobi. Options: Chebyshev (Wang 2015); "release": projected update of the accumulated
              multiplier, Lambda <- min(0, Lambda - omega C / (D + eps)) with signed C, moving by the change, so excess
              warm-start pressure can be released (plain PBF corrections are compression-only)
    velocity  v = (x* - x) / dt, x = x*; XSPH v += c sum_j W_ij / rho0 (v_j - v_i)
project(): tank box, then every obstacle, repeated up to 4 passes, with the WGSL push_out corner rule for boxes (a point
inside a box whose normal exit leaves the tank leaves through the nearest face that stays inside). PBFOptions.cuda()
gives engine/pbf.cu semantics instead (no skin, one projection pass, no corner rule) for the CUDA match.
Single-material inviscid water only. Pair passes are torch.compile'd with scene constants passed as tensors.

Usage (from sim/):
    python lam_pbf.py match --count 1800 --seconds 2        # torch (CUDA mode) vs engine/pbf.py on 3 scenes
"""

import argparse
from dataclasses import dataclass, replace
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
MAXN = 64          # padded neighbour slots (pbf.cu / pbf.wgsl maxn); the list grows past it rather than truncating
# scene constants, packed in one tensor so compiled kernels do not specialise on them
H, RHO0, WC, GRADC, EPS, SCORRK, INVDQ, TW, WALLR, MAXMOVE = range(10)
torch._dynamo.config.cache_size_limit = 64
COMPILE = os.environ.get("LAM_PBF_COMPILE", "1") == "1"


def _compiled(fn):
    """torch.compile'd fn (LAM_PBF_COMPILE=1, the default), falling back to fn itself for good if compiling fails (no C
    compiler for Triton); fn itself with LAM_PBF_COMPILE=0."""
    if not COMPILE:
        return fn
    compiled = torch.compile(fn, dynamic=True)
    state = {"ok": True}

    def call(*args):
        if state["ok"]:
            try:
                return compiled(*args)
            except Exception as exc:     # noqa: BLE001  (Triton / Inductor build failure: run eager)
                state["ok"] = False
                print(f"lam_pbf: torch.compile failed ({type(exc).__name__}); running {fn.__name__} eager",
                      file=sys.stderr, flush=True)
        return fn(*args)
    return call


@dataclass
class PBFOptions:
    """engine/pbf.py DEFAULTS + the audited WGSL neighbour/projection defaults, plus the warm-start controls."""
    substeps: int = 4
    iterations: int = 6
    omega: float = 0.8
    relaxation: float = 0.01
    scorr: float = 0.1
    scorr_dq: float = 0.2
    xsph: float = 0.02
    max_move: float = 0.5
    max_speed: float = 10.0
    skin: float = 0.5                # neighbour list radius h + skin * s (WGSL default; pbf.cu: 0)
    project_passes: int = 4          # WGSL PROJECT_PASSES (pbf.cu: 1)
    corner: bool = True              # WGSL push_out corner rule (pbf.cu: no)
    warm_gamma: float = 0.0          # deterministic warm start Lambda0 = gamma Lambda_prev (0: cold)
    warm_gate: str = ""              # "bulk": gamma only on full-support (>= 0.9) non-expanding particles, else 0
    release: bool = False            # projected accumulated-multiplier update that can release pressure
    chebyshev_rho: float = 0.0       # Chebyshev semi-iterative acceleration with this spectral radius (0: off)

    def cuda(self):
        return replace(self, skin=0.0, project_passes=1, corner=False)

    def label(self):
        s = f"{self.substeps}x{self.iterations}"
        if self.warm_gamma:
            s += f":ws{self.warm_gamma:g}" + (f"-{self.warm_gate}" if self.warm_gate else "")
        if self.release:
            s += ":rel"
        if self.chebyshev_rho:
            s += f":cheb{self.chebyshev_rho:g}"
        return s

    @classmethod
    def parse(cls, spec, **kw):
        """"4x2:ws0.5:rel", "4x3:ws0.8-bulk", "4x2:cheb0.7" -> options."""
        base, *mods = spec.split(":")
        S, I = (int(v) for v in base.split("x"))
        o = cls(substeps=S, iterations=I, **kw)
        for mod in mods:
            if mod.startswith("ws"):
                g, _, gate = mod[2:].partition("-")
                o.warm_gamma, o.warm_gate = float(g), gate
            elif mod == "rel":
                o.release = True
            elif mod.startswith("cheb"):
                o.chebyshev_rho = float(mod[4:])
            else:
                raise ValueError(f"unknown option {mod!r} in {spec!r}")
        return o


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


# ------------------------------------------------------------------------------------------------ device functions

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
    """Signed distances (N, M) and outward normals (N, M, 2) of p (N, 2) to kernel rows (M, 8) (box rows of kind 0,
    capsule rows of kind 1; on or inside a box face, that face's normal)."""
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


def _in_box(p, k):
    r = k[WALLR]
    return (p[:, 0] >= r) & (p[:, 0] <= k[TW] - r) & (p[:, 1] >= r)


def _push_out(p, row, k, corner):
    """pbf.wgsl push_out for one obstacle row (1, 8): along the normal to distance >= r; with `corner`, a point inside a
    box whose normal exit leaves the tank exits through the nearest face whose exit point stays in the box."""
    r = k[WALLR]
    d, nrm = obstacles(p, row)
    d, nrm = d[:, 0], nrm[:, 0]
    q = p + (r - d).clamp_min(0)[:, None] * nrm
    if not corner:
        return q
    c, sn, hx, hy = row[0, 5], row[0, 6], row[0, 3], row[0, 4]
    rx, ry = p[:, 0] - row[0, 1], p[:, 1] - row[0, 2]
    lx, ly = c * rx + sn * ry, -sn * rx + c * ry
    best, bd = q, torch.full_like(d, 1e30)
    for ax in (0, 1):
        for sg in (1.0, -1.0):
            hw, l = (hx, lx) if ax == 0 else (hy, ly)
            dist = hw - sg * l
            ex, ey = (sg * (hx + r), ly) if ax == 0 else (lx, sg * (hy + r))
            w = torch.stack((row[0, 1] + c * ex - sn * ey, row[0, 2] + sn * ex + c * ey), 1)
            take = (dist < bd) & _in_box(w, k)
            best = torch.where(take[:, None], w, best)
            bd = torch.where(take, dist, bd)
    use = (row[0, 0] == 0) & (d < r) & (d <= 0) & ~_in_box(q, k)
    return torch.where(use[:, None], best, q)


def project(p, rows, k, passes: int = 4, corner: bool = True):
    """Tank box [r, tw - r] x [r, inf), then every obstacle in turn to distance >= r, then the box, `passes` times
    (pbf.wgsl project; a pass that pushes nothing changes nothing, so a fixed count equals its early exit)."""
    p = _box_clamp(p, k)
    for _ in range(passes if rows.shape[0] else 0):
        before = p
        for o in range(rows.shape[0]):
            p = _push_out(p, rows[o:o + 1], k, corner)
        if not torch.compiler.is_compiling() and torch.equal(p, before):
            break       # eager: the WGSL early exit (nothing pushed)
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
    empty slots and at r >= h)."""
    d = p[:, None, :] - p[nb]
    r = (d.square().sum(2) + 1e-30).sqrt()
    t = (1 - r / k[H]).clamp_min(0) * valid
    shape = t.square().square() * (1 + 4 * r / k[H])
    gs = k[GRADC] * t * t * t
    return d, shape, gs


def _lambda_pass(p, nb, valid, rows, k, wf):
    """pbf.cu k_lambda: C_i, D_i = |grad_i C_i|^2 + sum_j |grad_j C_i|^2, fill, fill gradient, shape sum (self
    included), plus the pair geometry for the delta pass."""
    d, shape, gs = pair_geometry(p, nb, valid, k)
    g = (gs / k[RHO0])[..., None] * d
    ssum = 1 + shape.sum(1)
    o = g.sum(1)
    sq = g.square().sum((1, 2))
    fl, fg = fill(p, rows, k, wf)
    C = k[WC] * ssum / k[RHO0] + fl - 1
    D = (o + fg).square().sum(1) + sq
    return C, D, fl, fg, ssum, d, shape, gs


def _delta_pass(p, nb, lam, d, shape, gs, fg, rows, k, omega, scorr_k, passes: int, corner: bool):
    """pbf.cu k_delta: x*_i += omega [sum_j (lambda_i + lambda_j + s_corr) grad W_ij / rho0 + lambda_i grad fill_i],
    capped at max_move, projected."""
    ratio = shape * k[INVDQ]
    coef = lam[:, None] + lam[nb] - scorr_k * ratio.square().square()
    dp = ((coef * gs)[..., None] * d).sum(1)
    dp = omega * (dp / k[RHO0] + lam[:, None] * fg)
    length = (dp.square().sum(1, keepdim=True) + 1e-30).sqrt()
    dp = dp * (k[MAXMOVE] / length).clamp(max=1.0)
    return project(p + dp, rows, k, passes, corner)


def displacement(lam, dens, nb):
    """J^T lam: the move sum_j (lam_i + lam_j) grad W_ij / rho0 + lam_i grad fill_i (omega 1, no s_corr, no cap)."""
    d, _, gs = dens["pair"]
    dp = (((lam[:, None] + lam[nb]) * gs)[..., None] * d).sum(1)
    return dp / dens["rho0"] + lam[:, None] * dens["fgrad"]


lambda_pass = _compiled(_lambda_pass)
delta_pass = _compiled(_delta_pass)
project_c = _compiled(project)


class TorchPBF:
    """One scene. State: x, v (N, 2) and the accumulated multiplier lam_acc (N,) in the original particle order."""

    def __init__(self, scene: Scene, scenario=None, *, device="cuda", dtype=torch.float32, options=None, seed=0):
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
        self.lunit = GRAVITY * self.dt ** 2 * s     # multiplier unit (m^2): one layer of hydrostatic pressure per substep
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
        self.list_sq = float(torch.tensor(h + o.skin * s, dtype=torch.float32).square())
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
        x0, v0 = scene.initial_state(torch.Generator().manual_seed(seed))
        self.n = len(x0)
        self.frame = 0
        self.last_comp = None
        self.max_neighbours = 0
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

    def project(self, p, rows):
        return project_c(p, rows, self.k, self.o.project_passes, self.o.corner)

    # ------------------------------------------------------------------ pairs and constraint

    def pairs(self, p):
        """Padded list nb (N, K) and its mask: every j != i with |p_i - p_j|^2 < (h + skin)^2 (float32 test, as
        k_neighbours). K = max(MAXN, the largest count): never truncates. Not differentiated."""
        q = p.detach().float()
        d2 = (q[:, None, :] - q[None, :, :]).square().sum(-1)
        d2.fill_diagonal_(float("inf"))
        inside = d2 < self.list_sq
        most = int(inside.sum(1).max())
        self.max_neighbours = max(self.max_neighbours, most)
        close, nb = torch.topk(d2, min(max(MAXN, most), len(q) - 1), dim=1, largest=False)
        return nb, (close < self.list_sq).to(self.dtype)

    def density(self, p, nb, valid, rows):
        C, D, fl, fg, ssum, d, shape, gs = lambda_pass(p, nb, valid, rows, self.k, self.wf)
        return {"C": C, "D": D, "fill": fl, "fgrad": fg, "shape_sum": ssum, "pair": (d, shape, gs), "rho0": self.rho0}

    def lam_of(self, dens, signed=False):
        C = dens["C"]
        lam = -C / (dens["D"] + self.eps)
        return lam if signed else torch.where(C > 0, lam, torch.zeros_like(C))

    def delta(self, p, nb, lam, dens, rows, omega, scorr=True):
        d, shape, gs = dens["pair"]
        return delta_pass(p, nb, lam, d, shape, gs, dens["fgrad"], rows, self.k, omega * self.one,
                          self.k[SCORRK] if scorr else self.zero, self.o.project_passes, self.o.corner)

    def density_rate(self, v, nb, dens):
        """dt C-dot_i: sum_j grad W_ij / rho0 . (v_i - v_j) dt + grad fill_i . v_i dt (static boundary)."""
        d, _, gs = dens["pair"]
        rate = ((gs / self.rho0)[..., None] * d * (v[:, None, :] - v[nb])).sum((1, 2))
        return (rate + (dens["fgrad"] * v).sum(1)) * self.dt

    def smooth(self, f, dens, nb):
        """Kernel-weighted neighbourhood mean (self included) of a per-particle value known before the lambda pass."""
        _, shape, _ = dens["pair"]
        return (f + (shape * f[nb]).sum(1)) / dens["shape_sum"]

    def iterate(self, p, nb, valid, rows, acc, iterations, release=None, cheb=None):
        """`iterations` classical iterations from p with accumulated multiplier acc; returns (p, acc, last dens)."""
        o = self.o
        release = o.release if release is None else release
        cheb = o.chebyshev_rho if cheb is None else cheb
        p_prev, acc_prev, w_cheb = p, acc, 1.0
        dens = None
        for it in range(iterations):
            dens = self.density(p, nb, valid, rows)
            if release:     # projected update of the accumulated multiplier: signed C, Lambda <= 0
                new = torch.minimum(acc + o.omega * self.lam_of(dens, signed=True), torch.zeros_like(acc))
                p_hat = self.delta(p, nb, (new - acc) / o.omega, dens, rows, o.omega)
                acc_hat = new
            else:
                lam = self.lam_of(dens)
                p_hat = self.delta(p, nb, lam, dens, rows, o.omega)
                acc_hat = acc + o.omega * lam
            if cheb:
                w_cheb = 1.0 if it == 0 else (2 / (2 - cheb ** 2) if it == 1 else 4 / (4 - cheb ** 2 * w_cheb))
                p_new = self.project(w_cheb * (p_hat - p_prev) + p_prev, rows)
                acc_new = w_cheb * (acc_hat - acc_prev) + acc_prev
                p_prev, acc_prev = p, acc
                p, acc = p_new, acc_new
            else:
                p, acc = p_hat, acc_hat
        return p, acc, dens

    def apply_jjt(self, lam, dens, nb):
        """A lam = J J^T lam: the linearised change of C from the move J^T lam (TorchPBF.delta with omega 1, no s_corr)."""
        u = displacement(lam, dens, nb)
        d, _, gs = dens["pair"]
        g = (gs / self.rho0)[..., None] * d
        return (g * (u[:, None, :] - u[nb])).sum((1, 2)) + (dens["fgrad"] * u).sum(1)

    def converged(self, p, nb, valid, rows, iterations=300, tol=1e-6):
        """Reference multiplier Lambda* at x*(0): the linearised complementarity solve (A + eps) Lambda = -C on an active
        set, Lambda <= 0, by conjugate gradients (A = J J^T, eps the PBF relaxation). Start: particles with >= 4 neighbours
        within h that are compressed or have full support; then 3 rounds dropping particles whose Lambda came out > 0.
        Plain two-sided Jacobi (iterate with release) does not converge here: its particle-scale mode grows (round 11
        Step 0, lam0-spec 10K). Returns (Lambda*, x*0 + J^T Lambda* projected, final relative residual)."""
        with torch.no_grad():
            dens = self.density(p, nb, valid, rows)
            _, shape, _ = dens["pair"]
            C = dens["C"]
            support = dens["shape_sum"] / self.interior_shape + dens["fill"]
            active = ((shape > 0).sum(1) >= 4) & ((C > 0) | (support >= 0.95))
            lam = torch.zeros_like(C)
            rel = 0.0
            for _ in range(4):
                m = active.to(C.dtype)
                op = lambda v: m * (self.apply_jjt(m * v, dens, nb) + self.eps * v)
                b = -C * m
                x = lam * m
                r = b - op(x)
                q = r.clone()
                rr = (r * r).sum()
                bb = (b * b).sum().clamp_min(1e-300)
                for _ in range(iterations):
                    if rr <= tol * tol * bb:
                        break
                    Aq = op(q)
                    alpha = rr / (q * Aq).sum().clamp_min(1e-300)
                    x = x + alpha * q
                    r = r - alpha * Aq
                    rr_new = (r * r).sum()
                    q = r + (rr_new / rr) * q
                    rr = rr_new
                lam = x
                rel = (rr / bb).sqrt().item()
                drop = active & (lam > 0)
                if not drop.any():
                    break
                active = active & ~drop
            lam = torch.minimum(lam * active.to(C.dtype), torch.zeros_like(lam))
            return lam, self.project(p + displacement(lam, dens, nb), rows), rel

    # ------------------------------------------------------------------ substep

    def predict(self, sub):
        """Predicted velocity and x*(0) of substep `sub` (no state change)."""
        o, dt = self.o, self.dt
        rows = self.rows_at(self.frame, sub)
        v = self.v + self.gravity
        sp = (v.square().sum(1, keepdim=True) + 1e-30).sqrt()
        v = v * (o.max_speed / sp).clamp(max=1.0)
        return v, self.project(self.x + dt * v, rows), rows

    def substep(self, sub, initialiser=None, record=None):
        """One substep. initialiser(sim, ctx) -> {"raw": (N, 3)} for the learned head or {"lam0": (N,)} for an oracle,
        ctx = {feats, p, nb, valid, rows, dens0, lam_prev, v}. record: optional dict of per-substep diagnostics."""
        o, dt = self.o, self.dt
        v, p, rows = self.predict(sub)
        nb, valid = self.pairs(p)
        lam_prev = self.lam_acc
        lam0, dens0 = None, None
        if o.warm_gamma or initialiser is not None:
            dens0 = self.density(p, nb, valid, rows)
            _, shape0, _ = dens0["pair"]
            mask = ((shape0 > 0).sum(1) >= 4).to(p.dtype)       # neighbours within h at x*(0)
            gamma = o.warm_gamma
            if o.warm_gate == "bulk":
                rate0 = self.density_rate(v, nb, dens0)
                support = dens0["shape_sum"] / self.interior_shape + dens0["fill"]
                gamma = gamma * ((support >= 0.9) & (rate0 >= 0)).to(p.dtype)
            if initialiser is None:
                lam0 = gamma * lam_prev
            else:
                feats = self.features(v, nb, dens0, lam_prev)
                out = initialiser(self, {"feats": feats, "p": p, "nb": nb, "valid": valid, "rows": rows,
                                         "dens0": dens0, "lam_prev": lam_prev, "v": v})
                if "lam0" in out:
                    lam0 = out["lam0"]
                else:           # multiplicative + local-Jacobi head (round 11): scale-free in N
                    raw = out["raw"]
                    lam0 = ((gamma + 0.5 * torch.tanh(raw[:, 0])) * lam_prev
                            + torch.tanh(raw[:, 1]) * (feats["lam_smooth"] - lam_prev)
                            + torch.tanh(raw[:, 2]) * self.lam_of(dens0))
            lam0 = torch.minimum(lam0, torch.zeros_like(lam0)) * mask
            if record is not None:
                record.setdefault("lam0", []).append(lam0)
                if record.get("want_star"):
                    record.setdefault("lam_star", []).append(self.converged(p, nb, valid, rows)[0])
            p = self.delta(p, nb, lam0, dens0, rows, 1.0, scorr=False)
        acc = lam0 if lam0 is not None else torch.zeros_like(lam_prev)
        p, acc, dens = self.iterate(p, nb, valid, rows, acc, o.iterations)
        if record is not None:
            dens_end = self.density(p, nb, valid, rows)
            record.setdefault("C_end", []).append(dens_end["C"])
            record.setdefault("div_end", []).append(self.density_rate((p - self.x) / dt, nb, dens_end))
            record.setdefault("lam_end", []).append(acc)
            record.setdefault("support_end", []).append(dens_end["shape_sum"] / self.interior_shape + dens_end["fill"])
        self.last_comp = dens["C"].clamp_min(0) if dens is not None else None
        v = (p - self.x) / dt
        self.x = p
        _, shape, _ = pair_geometry(p, nb, valid, self.k)   # XSPH on the new positions with the substep's list
        acc_v = (shape[..., None] * (v[nb] - v[:, None, :])).sum(1)
        self.v = v + (o.xsph * self.wC / self.rho0) * acc_v
        self.lam_acc = acc

    def step(self, initialiser=None, record=None):
        for sub in range(self.o.substeps):
            self.substep(sub, initialiser, record)
        self.frame += 1

    # ------------------------------------------------------------------ initialiser features

    def features(self, v, nb, dens, lam_prev):
        """12 dimensionless per-particle inputs, all available in one fused lambda pass (round 11 P0: no neighbourhood
        means of C or C-dot, which need a second pass). Multipliers in units of g dt^2 s (layers of hydrostatic load)."""
        s2 = self.s ** 2
        C = dens["C"]
        rate = self.density_rate(v, nb, dens)
        lam_jac = self.lam_of(dens)
        _, shape, _ = dens["pair"]
        count = (shape > 0).sum(1).to(C.dtype)
        lam_smooth = self.smooth(lam_prev, dens, nb)
        cols = [
            torch.asinh(C / 0.01),
            (C > 0).to(C.dtype),
            torch.asinh(rate / 0.01),
            torch.asinh(lam_jac / s2 / 0.01),
            torch.log10(dens["D"] * s2 + 1e-12),
            torch.asinh(lam_prev / self.lunit / 8),
            dens["fill"],
            dens["fgrad"].norm(dim=1) * self.s,
            dens["shape_sum"] / self.interior_shape,
            count / 20.0,
            torch.full_like(C, math.log10(GRAVITY * self.dt ** 2 / self.s)),
            torch.asinh((lam_smooth - lam_prev) / self.lunit),
        ]
        return {"x": torch.stack(cols, 1), "lam_smooth": lam_smooth, "lam_jac": lam_jac}


FEATURES = 12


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


def p95_height(x, lo, hi):
    y = x[(x[:, 0] >= lo) & (x[:, 0] < hi), 1]
    return torch.quantile(y.float(), 0.95).item() if len(y) else float("nan")


def gauge_height(x, station, half=0.05):
    return p95_height(x, station - half, station + half)


def bulk_compression(sim: TorchPBF, x):
    """Signed C = rho/rho0 + fill - 1 (all pairs within h), on bulk particles: 2+ neighbours within 1.5 s and deeper
    than h below the top of their h-wide column (webgpu/PBF_AUDIT.md section 3)."""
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


WAVE_PERIOD, WAVE_STATION = 1.2, 0.75
U_ARMS = (0.30, 0.60)
SECONDS = {"pool": 10.0, "wave_tank": 8.0, "u_tube": 6.0, "dambreak": 1.0}


def u_tube_summary(d, dt):
    """First crossing of d = L - R with 2 % hysteresis, extrema between crossings, mean |d| over the last second."""
    d0 = d[0]
    sign, crossings, extrema, cur = math.copysign(1, d0), [], [], None
    for k, v in enumerate(d):
        if crossings:
            cur = v if cur is None or abs(v) > abs(cur) else cur
        if v * sign < 0 and abs(v) >= 0.02 * abs(d0):
            if crossings:
                extrema.append(cur)
            crossings.append(k * dt)
            sign, cur = -sign, v
    if crossings and cur is not None:
        extrema.append(cur)
    last = d[-int(round(1 / dt)):]
    return {"u_cross_s": crossings[0] if crossings else None,
            "u_ext1": extrema[0] / abs(d0) if extrema else None,
            "u_ext2": extrema[1] / abs(d0) if len(extrema) > 1 else None,
            "u_final_frac": sum(abs(v) for v in last) / len(last) / abs(d0), "u_d0_m": d0}


def rollout(name, count, options, seed=0, initialiser=None, seconds=None, device="cuda"):
    """One scene at about `count` particles; the PBF_AUDIT §4 gate quantities:
    pool       RMS speed and bulk C (mean, p99) over 7-10 s
    wave_tank  mid-tank (x = 0.75 m) amplitude sqrt(2) std and phase of the 1/1.2 Hz component of the p95 height, 2-8 s
    u_tube     d = L - R arm levels (p95 heights): first crossing (2 % hysteresis), extrema, final mean |d| / |d0| (6 s)
    dambreak   p98 front for y < 0.1 m at 0.4 s, and the arrival of 5 % of the particles beyond 0.9 tank width
    all        mean post-solve C+, torch ms per frame (indicative), peak neighbour count."""
    scene, sc = make_scene(name, count)
    sim = TorchPBF(scene, sc, device=device, options=options, seed=seed)
    seconds = seconds or SECONDS[name]
    frames = int(round(seconds * HZ))
    speeds, comps, gauges, times, levels, cplus = [], [], [], [], [], []
    front = arrival = None
    tw = scene.tank_width
    if name == "u_tube":
        levels.append(p95_height(sim.x, 0, U_ARMS[0]) - p95_height(sim.x, U_ARMS[1], tw))
    t0 = time.time()
    with torch.no_grad():
        for f in range(frames):
            sim.step(initialiser)
            t = (f + 1) / HZ
            cplus.append(sim.last_comp.mean().item())
            if not torch.isfinite(sim.x).all():
                return {"scene": name, "n": sim.n, "seed": seed, "spec": options.label(), "diverged_frame": f}
            if name == "pool" and t > seconds - 3.0:
                speeds.append(sim.v.square().sum(1).mean().item())
                if f % 10 == 0:
                    comps.append(bulk_compression(sim, sim.x))
            elif name == "wave_tank" and t >= 2.0:
                gauges.append(gauge_height(sim.x, WAVE_STATION))
                times.append(t)
            elif name == "u_tube":
                levels.append(p95_height(sim.x, 0, U_ARMS[0]) - p95_height(sim.x, U_ARMS[1], tw))
            elif name == "dambreak":
                if f + 1 == round(0.4 * HZ):
                    front = torch.quantile(sim.x[sim.x[:, 1] < 0.1, 0], 0.98).item()
                if arrival is None and (sim.x[:, 0] > 0.9 * tw).float().mean().item() >= 0.05:
                    arrival = t
    torch.cuda.synchronize() if sim.device.type == "cuda" else None
    out = {"scene": name, "n": sim.n, "seed": seed, "spec": options.label(), "seconds": seconds,
           "spacing_mm": 1000 * scene.spacing, "C_plus_mean": sum(cplus[len(cplus) // 2:]) / (len(cplus) - len(cplus) // 2),
           "torch_ms_per_frame": 1000 * (time.time() - t0) / frames, "max_neighbours": sim.max_neighbours}
    if speeds:
        out["pool_rms_mm_s"] = 1000 * math.sqrt(sum(speeds) / len(speeds))
        c = torch.cat(comps)
        out["bulk_C_mean_pct"] = 100 * c.mean().item()
        out["bulk_C_p99_pct"] = 100 * torch.quantile(c, 0.99).item()
    if gauges:
        g, tt = torch.tensor(gauges, dtype=torch.float64), torch.tensor(times, dtype=torch.float64)
        ok = torch.isfinite(g)
        g, tt = g[ok], tt[ok]
        w = 2 * math.pi / WAVE_PERIOD
        A = torch.stack((torch.ones_like(tt), torch.sin(w * tt), torch.cos(w * tt)), 1)
        coef = torch.linalg.lstsq(A, g[:, None]).solution.flatten()
        out["wave_amp_mm"] = 1000 * math.sqrt(2) * g.std().item()
        out["wave_phase_deg"] = math.degrees(math.atan2(coef[2].item(), coef[1].item()))
    if levels:
        out.update(u_tube_summary(levels, 1 / HZ))
    if name == "dambreak":
        out["front_0p4_m"], out["arrival_s"] = front, arrival
    return out


# ------------------------------------------------------------------------------------------------ CUDA match

def cuda_engine(scene, substeps, iterations):
    sys.path.insert(0, str(ROOT / "engine"))
    from pbf import PBFEngine   # noqa: E402  (engine/pbf.py, run only)
    return PBFEngine(scene, hz=HZ, substeps=substeps, iterations=iterations)


def match(count, seconds, scenes, out_path):
    """Torch in CUDA mode (fp32 and fp64) against engine/pbf.py on the same initial state at 4 x 6."""
    rows = []
    checkpoints = sorted({1, round(0.5 * HZ), round(1.0 * HZ), round(seconds * HZ)})
    revision = hashlib.md5((ROOT / "engine" / "pbf.cu").read_bytes()).hexdigest()[:12]
    opts = PBFOptions().cuda()
    for name in scenes:
        scene, sc = make_scene(name, count)
        eng = cuda_engine(scene, 4, 6)
        eng2 = cuda_engine(scene, 4, 6)      # a second CUDA run: its atomics-ordered sums set the chaos floor
        t32 = TorchPBF(scene, sc, options=opts)
        t64 = TorchPBF(scene, sc, dtype=torch.float64, options=opts)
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
    a = ap.parse_args()
    match(a.count, a.seconds, a.scenes.split(","), a.output)


if __name__ == "__main__":
    main()
