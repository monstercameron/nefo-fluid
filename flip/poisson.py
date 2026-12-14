"""Torch port of the FLIP tank's pressure system (webgpu/shaders/flip3d.wgsl, read-only reference).

Everything here follows the WGSL kernels line for line, so a system dumped from the live tank (flip/dump_driver.js)
can be rebuilt and solved in torch:

  k_columns    -> columns()      cell types (air / liquid / solid b) and the column surface h(x, z)
  k_face_prep  -> face_prep()    glass, floor and body faces, gravity on v, sub-grid wall friction
  k_rhs        -> build_system() rhs = div u - kappa (f - 1) / dt on interior liquid cells
  lap_row      -> build_system() the ghost-fluid Laplacian as a 7-point stencil (W, dg)
  k_sor        -> sor_sweep()    one red-black SOR half sweep (the tank runs 40 pairs, omega 1.7, warm-started)
  k_resid      -> residual()     max |r|, rms r, max |rhs| over liquid cells
  k_project    -> project()      u -= grad q on F_LIQ faces, ghost value q_l (1 - 1 / theta) on air cells

Arrays are indexed [z, y, x] (the WGSL linear index is (z ny + y) nx + x). Face arrays: u (nz, ny, nx+1),
v (nz, ny+1, nx), w (nz+1, ny, nx). WGSL axis a = 0, 1, 2 (x, y, z) is torch dim 2, 1, 0.

The stencil form: for a liquid cell, Lap q = s - dg q with s = sum_n W_n q_n. WGSL solves Lap q = rhs. The SPD form
used by the solvers is A q = b with A q = dg q - s and b = -rhs. Non-liquid cells get dg = 1, W = 0, b = 0 (identity
rows, q stays 0), so every solver can run over the whole box without masks.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

T_AIR, T_LIQ = 0.0, 1.0
F_FREE, F_LIQ, F_SOLID = 0.0, 1.0, 2.0
NBODY, BSTRIDE, EXN = 8, 32, 56
EX_SLAP = 42
EX_RES_MAX, EX_RES_RMS, EX_RHS_MAX, EX_LIQ = 30, 31, 32, 38

# tank constants (webgpu/tank3d_flip.js TANK, GRID_TOP, PPC)
TANK_W, TANK_D, TANK_H0 = 1.0, 0.42, 0.2543
GRID_TOP, PPC = 0.5, 5.5

# stencil direction order of lap_row: (a, sg) = (x,-), (x,+), (y,-), (y,+), (z,-), (z,+)
DIRS = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)]
TDIM = {0: 2, 1: 1, 2: 0}   # WGSL axis -> torch dim of a [z, y, x] array


def layout(n_target: int) -> dict:
    """The tank's grid for ~n particles (tank3d_flip.js layout())."""
    c0 = ((TANK_W * TANK_D * TANK_H0 * PPC) / n_target) ** (1 / 3)
    nx, nz = round(TANK_W / c0), round(TANK_D / c0)
    hx, hz = TANK_W / nx, TANK_D / nz
    hy = math.sqrt(hx * hz)
    L = n_target // (4 * nx * nz)
    return dict(nx=nx, ny=math.ceil(GRID_TOP / hy), nz=nz, hx=hx, hy=hy, hz=hz, L=L, n=4 * nx * nz * L)


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    hx: float
    hy: float
    hz: float
    dt: float = 1 / 120
    kappa: float = 0.1
    band: float = 0.0
    theta_min: float = 0.05
    omega: float = 1.7
    iterations: int = 40
    gravity: float = 9.81
    wall_glass: float = 1.2e-3
    wall_floor: float = 3.3e-3
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return (self.nz, self.ny, self.nx)

    @property
    def nc(self):
        return self.nx * self.ny * self.nz

    def fshape(self, a: int):
        d = [self.nx, self.ny, self.nz]
        d[a] += 1
        return (d[2], d[1], d[0])

    @property
    def nf3(self):
        return [int(np.prod(self.fshape(a))) for a in range(3)]

    @property
    def h(self):
        return (self.hx, self.hy, self.hz)

    @classmethod
    def from_meta(cls, m: dict) -> "Grid":
        keys = ("dt", "kappa", "band", "theta_min", "omega", "iterations", "gravity", "wall_glass", "wall_floor")
        return cls(m["nx"], m["ny"], m["nz"], m["hx"], m["hy"], m["hz"], **{k: m[k] for k in keys if k in m}, meta=m)


def f32(x):
    return torch.tensor(x, dtype=torch.float32)


# ------------------------------------------------------------------------------------------- dumps


def g_offsets(g: Grid) -> dict:
    """Offsets into the tank's G buffer (tank3d_flip.js Sim constructor)."""
    nf, nc, ncol = sum(g.nf3), g.nc, g.nx * g.nz
    out, cur = {}, 0
    for k, size in [("vel", nf), ("vel0", nf), ("q", nc), ("frac", nc), ("rhs", nc), ("ctype", nc), ("ftype", nf),
                    ("mark", nf), ("colh", ncol), ("colfree", ncol), ("coldraw", ncol)]:
        out[k] = (cur, size)
        cur += size
    return out


def split_faces(flat: torch.Tensor, g: Grid):
    out, cur = [], 0
    for a in range(3):
        n = g.nf3[a]
        out.append(flat[cur:cur + n].reshape(g.fshape(a)))
        cur += n
    return out


def split_g(G: torch.Tensor, g: Grid) -> dict:
    off = g_offsets(g)
    out = {}
    for k, (o, n) in off.items():
        v = G[o:o + n]
        if k in ("vel", "vel0", "ftype", "mark"):
            out[k] = split_faces(v, g)
        elif k.startswith("col"):
            out[k] = v.reshape(g.nz, g.nx)
        else:
            out[k] = v.reshape(g.shape)
    return out


def load_dump(path: str | Path) -> dict:
    """A dump written by flip/dump_server.py: <name>.json (meta + array table) and <name>.bin (float32 arrays)."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    raw = np.fromfile(path.with_suffix(".bin"), dtype=np.float32)
    arrays, cur = {}, 0
    for name, n in meta["arrays"]:
        arrays[name] = torch.from_numpy(raw[cur:cur + n].copy())
        cur += n
    return {"meta": meta, "grid": Grid.from_meta(meta), **arrays}


# ------------------------------------------------------------------------------------------- bodies


def _qrot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = 2.0 * torch.cross(q[:3].expand_as(v), v, dim=-1)
    return v + q[3] * t + torch.cross(q[:3].expand_as(v), t, dim=-1)


class Solids:
    """The bodies (predicted pose) and the slap sphere from the F block (ex scalars + body slots), as in the WGSL."""

    def __init__(self, fblock: torch.Tensor):
        ex, bodies = fblock[:EXN], fblock[EXN:EXN + NBODY * BSTRIDE].reshape(NBODY, BSTRIDE)
        self.B = bodies
        self.slap_c = ex[EX_SLAP:EX_SLAP + 4]
        self.slap_v = ex[EX_SLAP + 4:EX_SLAP + 7]
        self.active = [b for b in range(NBODY) if float(bodies[b, 3]) >= 0.5]

    def pred(self, b):
        return self.B[b, 24:27]

    def sdf(self, b: int, p: torch.Tensor) -> torch.Tensor:
        B = self.B[b]
        c = B[24:27]
        if float(B[3]) < 1.5:
            return torch.linalg.vector_norm(p - c, dim=-1) - B[15]
        q = B[28:32]
        qi = torch.cat([-q[:3], q[3:]])
        pl = _qrot(qi, p - c)
        e = pl.abs() - B[16:19]
        out = torch.linalg.vector_norm(e.clamp(min=0), dim=-1)
        inside = ~(e > 0).any(-1)
        return torch.where(inside, e.max(-1).values, out)   # (inside the WGSL picks the largest e: same value)

    def near(self, b: int, p: torch.Tensor, margin) -> torch.Tensor:
        r = self.B[b, 15] + margin
        d = p - self.pred(b)
        return (d * d).sum(-1) < r * r

    def at(self, p: torch.Tensor) -> torch.Tensor:
        """body_at: the solid index (body b, or NBODY for the slap) whose interior holds p, else -1."""
        out = torch.full(p.shape[:-1], -1, dtype=torch.int64)
        for b in reversed(self.active):   # the first body in slot order wins, as the WGSL loop returns early
            hit = self.near(b, p, 0.0) & (self.sdf(b, p) < 0)
            out = torch.where(hit, torch.full_like(out, b), out)
        if float(self.slap_c[3]) > 0:
            sl = (torch.linalg.vector_norm(p - self.slap_c[:3], dim=-1) < self.slap_c[3]) & (out < 0)
            out = torch.where(sl, torch.full_like(out, NBODY), out)
        return out

    def vel_at(self, b: int, p: torch.Tensor) -> torch.Tensor:
        B = self.B[b]
        return B[4:7] + torch.cross(B[12:15].expand_as(p), p - B[24:27], dim=-1)


def cell_centers(g: Grid) -> torch.Tensor:
    z, y, x = torch.meshgrid(torch.arange(g.nz), torch.arange(g.ny), torch.arange(g.nx), indexing="ij")
    return torch.stack([(x.float() + 0.5) * g.hx, (y.float() + 0.5) * g.hy, (z.float() + 0.5) * g.hz], -1)


def face_positions(g: Grid, a: int) -> torch.Tensor:
    sz, sy, sx = g.fshape(a)
    z, y, x = torch.meshgrid(torch.arange(sz), torch.arange(sy), torch.arange(sx), indexing="ij")
    o = [0.5, 0.5, 0.5]
    o[a] = 0.0
    return torch.stack([(x.float() + o[0]) * g.hx, (y.float() + o[1]) * g.hy, (z.float() + o[2]) * g.hz], -1)


def solid_frac(g: Grid, S: Solids) -> torch.Tensor:
    x = cell_centers(g)
    h = torch.tensor(g.h, dtype=torch.float32)
    r = 0.87 * torch.linalg.vector_norm(h)
    near = torch.zeros(g.shape, dtype=torch.bool)
    for b in S.active:
        near |= S.near(b, x, r)
    if float(S.slap_c[3]) > 0:
        near |= torch.linalg.vector_norm(x - S.slap_c[:3], dim=-1) < S.slap_c[3] + r
    fs = torch.zeros(g.shape)
    for k in range(8):
        hi = torch.tensor([(k & 1) != 0, (k & 2) != 0, (k & 4) != 0], dtype=torch.float32)
        fs += torch.where(S.at(x + (hi - 0.5) * 0.5 * h) >= 0, 0.125, 0.0)
    return torch.where(near, fs, torch.zeros_like(fs))


# ------------------------------------------------------------------------------------------- k_columns, k_face_prep


def columns(g: Grid, frac: torch.Tensor, S: Solids):
    """Cell types and the column surface h (k_columns). Returns (ctype [z,y,x], colh [z,x])."""
    sid = S.at(cell_centers(g))   # [z, y, x]
    fs = solid_frac(g, S)
    ncol = (g.nz, g.nx)
    s = torch.zeros(ncol)
    gap = torch.zeros(ncol, dtype=torch.int64)
    pend = torch.zeros(ncol)
    pend_body = torch.zeros(ncol, dtype=torch.bool)
    for j in range(g.ny):
        b = sid[:, j, :]
        solid = b >= 0
        upd = solid & (gap == 0)
        pend = torch.where(upd, pend + 1.0, pend)
        pend_body = torch.where(upd, pend_body | ((b >= 0) & (b < NBODY)), pend_body)
        live = ~solid & (gap < 2)
        f0 = frac[:, j, :]
        fsj = fs[:, j, :]
        f = torch.where(fsj > 0, torch.minimum(f0 / torch.clamp(1.0 - fsj, min=0.05), torch.ones_like(f0)), f0)
        empty = live & (f < 0.02)
        full = live & ~(f < 0.02)
        gap = torch.where(empty, gap + 1, torch.where(full, torch.zeros_like(gap), gap))
        s = torch.where(full, s + (pend + f), s)
        pend = torch.where(live, torch.zeros_like(pend), pend)
        pend_body = torch.where(live, torch.zeros_like(pend_body), pend_body)
    colh = s * f32(g.hy)
    yc = (torch.arange(g.ny, dtype=torch.float32) + 0.5) * f32(g.hy)
    ctype = torch.where(yc[None, :, None] < colh[:, None, :], T_LIQ, T_AIR).float()
    ctype = torch.where(sid >= 0, 2.0 + sid.float(), ctype)
    return ctype, colh


def face_prep(g: Grid, vel0, ctype: torch.Tensor, S: Solids):
    """Prescribed glass / floor / body velocities, gravity, wall friction and face types (k_face_prep)."""
    dt, ih = f32(g.dt), [f32(1 / g.hx), f32(1 / g.hy), f32(1 / g.hz)]
    dims = [g.nx, g.ny, g.nz]
    vel, ftype = [], []
    for a in range(3):
        u = vel0[a].clone()
        sz = g.fshape(a)
        td = TDIM[a]
        n = dims[a]
        idx = torch.arange(sz[td]).view([-1 if d == td else 1 for d in range(3)]).expand(sz)
        wall = (idx == 0) | ((idx == n) & (a != 1))
        # cell types on both sides (outside the grid: air above the top; the walls are handled first)
        pad = [0] * 6
        pad[2 * (2 - td)] = 1
        pad[2 * (2 - td) + 1] = 1
        ct = torch.nn.functional.pad(ctype, pad, value=T_AIR)
        tl = ct.narrow(td, 0, sz[td])
        th = ct.narrow(td, 1, sz[td])
        solid = ~wall & ((tl >= 2) | (th >= 2))
        b = torch.where(th >= 2, th, tl) - 2.0
        fp = face_positions(g, a)
        ubody = torch.zeros(sz)
        for bb in S.active:
            ubody = torch.where(b == bb, S.vel_at(bb, fp)[..., a], ubody)
        ubody = torch.where(b == NBODY, S.slap_v[a], ubody)
        free = ~wall & ~solid
        liq = free & ((tl == T_LIQ) | (th == T_LIQ))
        # sub-grid wall friction on the first tangential faces next to the glass and the floor
        kd = torch.zeros(sz)
        for b2 in range(3):
            if b2 == a:
                continue
            cw = f32(g.wall_floor if b2 == 1 else g.wall_glass)
            d2 = TDIM[b2]
            i2 = torch.arange(sz[d2]).view([-1 if d == d2 else 1 for d in range(3)]).expand(sz)
            kd = torch.where(i2 == 0, kd + cw * ih[b2], kd)
            if b2 != 1:
                kd = torch.where(i2 == dims[b2] - 1, kd + cw * ih[b2], kd)
        uf = u / (1.0 + kd * dt)
        if a == 1:
            uf = uf - f32(g.gravity) * dt   # gravity after the friction (as the WGSL since shader cd00f7d5)
        u = torch.where(wall, torch.zeros_like(u), torch.where(solid, ubody, uf))
        ft = torch.where(wall | solid, F_SOLID, torch.where(liq, F_LIQ, F_FREE))
        vel.append(u)
        ftype.append(ft)
    return vel, ftype


# ------------------------------------------------------------------------------------------- the system


@dataclass
class System:
    """One pressure solve: A q = b with A q = dg q - sum_d W[d] q(shift d). Float32 as the WGSL (to_double() for refs)."""
    grid: Grid
    W: torch.Tensor        # [6, z, y, x] neighbour coefficients (1 / h_a^2 toward liquid neighbours, else 0)
    dg: torch.Tensor       # [z, y, x] diagonal (1 on non-liquid cells)
    rhs: torch.Tensor      # [z, y, x] WGSL rhs (div u - volume correction), 0 off the liquid
    liquid: torch.Tensor   # bool [z, y, x]
    ctype: torch.Tensor
    colh: torch.Tensor
    theta: torch.Tensor    # [6, z, y, x] ghost-fluid fraction toward each air neighbour (1 elsewhere)

    @property
    def b(self):
        return -self.rhs

    def to(self, dev=None, dtype=None):
        kw = {k: getattr(self, k) for k in ("W", "dg", "rhs", "theta")}
        kw = {k: v.to(device=dev, dtype=dtype or v.dtype) for k, v in kw.items()}
        return System(self.grid, liquid=self.liquid.to(dev), ctype=self.ctype.to(dev), colh=self.colh.to(dev), **kw)

    def dirichlet(self):
        """The air / open-top part of the diagonal: dg - sum W on liquid cells."""
        return torch.where(self.liquid, self.dg - self.W.sum(0), torch.zeros_like(self.dg))


def shift(x: torch.Tensor, a: int, sg: int, fill=0.0) -> torch.Tensor:
    """y[c] = x[c + sg e_a] (fill outside the box)."""
    td = TDIM[a]
    pad = [0] * 6
    pad[2 * (2 - td) + (1 if sg > 0 else 0)] = 1
    xp = torch.nn.functional.pad(x, pad, value=fill)
    return xp.narrow(td, 1 if sg > 0 else 0, x.shape[td])


def phi(g: Grid, colh: torch.Tensor) -> torch.Tensor:
    yc = (torch.arange(g.ny, dtype=colh.dtype, device=colh.device) + 0.5) * g.hy
    return yc[None, :, None] - colh[:, None, :]


def is_interior(ctype: torch.Tensor) -> torch.Tensor:
    ok = torch.ones_like(ctype, dtype=torch.bool)
    for a, sg in DIRS:
        ok &= shift(ctype, a, sg, fill=-1.0) != T_AIR   # outside the box: no constraint
    ok[:, -1, :] = False   # the open top of the grid
    return ok


def build_system(g: Grid, ctype: torch.Tensor, colh: torch.Tensor, frac: torch.Tensor, vel) -> System:
    """rhs (k_rhs) and the ghost-fluid Laplacian rows (lap_row) of one substep, in float32 as the WGSL."""
    liquid = ctype == T_LIQ
    ih = [f32(1 / g.hx), f32(1 / g.hy), f32(1 / g.hz)]
    ph = phi(g, colh)
    W = torch.zeros((6,) + g.shape)
    theta = torch.ones((6,) + g.shape)
    dg = torch.zeros(g.shape)
    for d, (a, sg) in enumerate(DIRS):
        k = ih[a] * ih[a]
        tn = shift(ctype, a, sg, fill=-1.0)   # -1: outside the box
        if a == 1 and sg > 0:
            dg = torch.where(tn == -1.0, dg + k, dg)   # open top of the grid: q = 0 one cell above
        W[d] = torch.where(tn == T_LIQ, k, 0.0)
        pa = shift(ph, a, sg, fill=0.0)
        th = torch.clamp(ph / torch.clamp(ph - pa, max=-1e-9), g.theta_min, 1.0)
        air = tn == T_AIR
        theta[d] = torch.where(air, th, 1.0)
        dg = torch.where(tn == T_LIQ, dg + k, torch.where(air, dg + k / th, dg))
    dg = torch.where(liquid, dg, torch.ones_like(dg))
    W = torch.where(liquid[None], W, torch.zeros_like(W))
    # rhs
    div = torch.zeros(g.shape)
    for a in range(3):
        td = TDIM[a]
        u = vel[a]
        div = div + (u.narrow(td, 1, g.shape[td]) - u.narrow(td, 0, g.shape[td])) * ih[a]
    e = frac - 1.0
    corr = torch.sign(e) * torch.clamp(e.abs() - g.band, min=0.0)
    div_int = div - f32(g.kappa) * torch.clamp(corr, -0.5, 0.5) * f32(1 / g.dt)
    rhs = torch.where(is_interior(ctype), div_int, div)
    rhs = torch.where(liquid, rhs, torch.zeros_like(rhs))
    return System(g, W, dg, rhs, liquid, ctype, colh, theta)


def system_from_dump(D: dict, rebuild: bool = False) -> System:
    """The system of a dump: from the dumped cell types / column heights / face velocities (rebuild=False), or rebuilt
    from the P2G output (vel0, frac) and the solids through columns() and face_prep() (rebuild=True)."""
    g = D["grid"]
    G = split_g(D["G_rhs"], g)
    if rebuild:
        S = Solids(D["F_rhs"])
        ctype, colh = columns(g, G["frac"], S)
        vel, _ = face_prep(g, G["vel0"], ctype, S)
    else:
        ctype, colh, vel = G["ctype"], G["colh"], G["vel"]
    return build_system(g, ctype, colh, G["frac"], vel)


# ------------------------------------------------------------------------------------------- operators


def neighbour_sum(sys: System, q: torch.Tensor) -> torch.Tensor:
    s = torch.zeros_like(q)
    for d, (a, sg) in enumerate(DIRS):
        s = s + sys.W[d] * shift(q, a, sg)
    return s


def apply_A(sys: System, q: torch.Tensor) -> torch.Tensor:
    return sys.dg * q - neighbour_sum(sys, q)


def residual(sys: System, q: torch.Tensor) -> torch.Tensor:
    """WGSL residual r = rhs - (s - dg q) on liquid cells (k_resid), 0 elsewhere."""
    r = sys.rhs - (neighbour_sum(sys, q) - sys.dg * q)
    return torch.where(sys.liquid, r, torch.zeros_like(r))


def resid_stats(sys: System, q: torch.Tensor) -> dict:
    r = residual(sys, q)
    n = sys.liquid.sum().clamp(min=1)
    return {"res_max": float(r.abs().max()), "res_rms": float(torch.sqrt((r * r).sum() / n)),
            "rhs_max": float(sys.rhs.abs().max()), "liq": int(sys.liquid.sum())}


def sor_sweep(sys: System, q: torch.Tensor, color: int, omega: float) -> torch.Tensor:
    """k_sor with COLOR = color: q_i <- mix(q_i, (s - rhs_i) / dg_i, omega) on liquid cells of that colour."""
    g = sys.grid
    z, y, x = torch.meshgrid(*(torch.arange(n, device=q.device) for n in g.shape), indexing="ij")
    sel = (((x + y + z) & 1) == color) & sys.liquid
    qn = (neighbour_sum(sys, q) - sys.rhs) / sys.dg
    return torch.where(sel, q * (1.0 - omega) + qn * omega, q)   # WGSL mix(a, b, t) = a (1 - t) + b t


def sor(sys: System, q: torch.Tensor, iters: int, omega: float) -> torch.Tensor:
    for _ in range(iters):
        q = sor_sweep(sys, q, 0, omega)
        q = sor_sweep(sys, q, 1, omega)
    return q


def jacobi(sys: System, q: torch.Tensor, iters: int, omega: float = 2 / 3) -> torch.Tensor:
    """Weighted Jacobi on the same rows (a baseline; the tank itself runs red-black SOR)."""
    for _ in range(iters):
        qn = (neighbour_sum(sys, q) - sys.rhs) / sys.dg
        q = torch.where(sys.liquid, q + (qn - q) * omega, q)
    return q


def pcg_reference(sys: System, q0: torch.Tensor | None = None, tol: float = 1e-8, maxit: int = 20000):
    """Float64 Jacobi-preconditioned CG to ||r|| / ||b|| < tol: the exact solution of the dumped system."""
    S = sys.to(dtype=torch.float64)
    b = S.b
    q = torch.zeros_like(b) if q0 is None else q0.to(torch.float64).clone()
    r = b - apply_A(S, q)
    bn = float(torch.linalg.vector_norm(b))
    if bn == 0:
        return q, 0, 0.0
    z = r / S.dg
    p = z.clone()
    rz = torch.sum(r * z)
    for it in range(maxit):
        rel = float(torch.linalg.vector_norm(r)) / bn
        if rel < tol:
            return q, it, rel
        Ap = apply_A(S, p)
        alpha = rz / torch.sum(p * Ap)
        q = q + alpha * p
        r = r - alpha * Ap
        z = r / S.dg
        rz_new = torch.sum(r * z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return q, maxit, float(torch.linalg.vector_norm(r)) / bn


# ------------------------------------------------------------------------------------------- projection


def project(sys: System, vel, ftype, q: torch.Tensor):
    """k_project: u -= grad q on F_LIQ faces; an air cell's side uses the ghost value q_l (1 - 1 / theta)."""
    g = sys.grid
    ih = [f32(1 / g.hx), f32(1 / g.hy), f32(1 / g.hz)]
    ph = phi(g, sys.colh)
    out = []
    for a in range(3):
        td = TDIM[a]
        n = g.shape[td]
        pad = [0] * 6
        pad[2 * (2 - td)] = 1
        pad[2 * (2 - td) + 1] = 1
        P = lambda t, fill: torch.nn.functional.pad(t, pad, value=fill)
        ct, qq, pp = P(sys.ctype, -1.0), P(q, 0.0), P(ph, 0.0)
        nfa = n + 1
        c_t, c_q, c_p = ct.narrow(td, 1, nfa), qq.narrow(td, 1, nfa), pp.narrow(td, 1, nfa)   # cell above the face
        l_t, l_q, l_p = ct.narrow(td, 0, nfa), qq.narrow(td, 0, nfa), pp.narrow(td, 0, nfa)   # cell below

        def th(pl, pa):
            return torch.clamp(pl / torch.clamp(pl - pa, max=-1e-9), g.theta_min, 1.0)

        qh = torch.where(c_t == T_LIQ, c_q, l_q * (1.0 - 1.0 / th(l_p, c_p)))
        qh = torch.where(c_t == -1.0, torch.zeros_like(qh), qh)   # beyond the top: q = 0
        ql = torch.where(l_t == T_LIQ, l_q, c_q * (1.0 - 1.0 / th(c_p, l_p)))
        u = vel[a] - (qh - ql) * ih[a]
        out.append(torch.where(ftype[a] == F_LIQ, u, vel[a]))
    return out


def divergence(g: Grid, vel) -> torch.Tensor:
    ih = [1 / g.hx, 1 / g.hy, 1 / g.hz]
    div = torch.zeros(g.shape, dtype=vel[0].dtype, device=vel[0].device)
    for a in range(3):
        td = TDIM[a]
        u = vel[a]
        div = div + (u.narrow(td, 1, g.shape[td]) - u.narrow(td, 0, g.shape[td])) * ih[a]
    return div
