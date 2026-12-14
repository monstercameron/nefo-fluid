"""Classical GPU pressure solvers for the FLIP tank system (flip/poisson.py), one fused Triton kernel per sweep.

All solve A q = b (A q = dg q - sum_d W[d] q(shift d), b = -rhs; non-liquid rows are identity) on flat [z, y, x]
arrays, in place on preallocated buffers, so a whole solve can be captured in one CUDA graph and timed without host
overhead (the analogue of one WebGPU compute pass of dispatches).

  Jacobi(N, omega)     weighted Jacobi, N sweeps
  RBGS(N, omega)       red-black Gauss-Seidel / SOR, N sweep pairs (omega 1.7, N 40 is the tank's own solver)
  MG(k, nu)            geometric multigrid V-cycles; coarse operators re-built every solve (the system changes every
                       substep) by 2x2x2 aggregation: coarse face conductance = alpha x the sum of the fine
                       conductances through the coarse face, coarse Dirichlet (air / open top) term = alpha x the
                       children's sum. alpha = 1/2 is the rediscretisation of a cut-cell Laplacian (solids and the free
                       surface coarsen as face and Dirichlet fractions) but over-corrects and diverges with 5+ levels on
                       the splash systems; alpha = 0.6 is stable on all of them (flip/bench.py notes). Red-black GS
                       smoothing, piecewise-constant transfers (renormalised trilinear ones, interp="linear", were no
                       better per ms), symmetric RBGS on the coarsest level
  PCG(N, precond)      conjugate gradients, Jacobi or one symmetric MG V-cycle (MGPCG) as preconditioner
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 256


@triton.jit
def _coords(idx, nx, ny):
    x = idx % nx
    t = idx // nx
    return x, t % ny, t // ny


@triton.jit
def _nsum(q, W, idx, m, x, y, z, nx, ny, nz, N):
    sxy = nx * ny
    s = tl.load(W + idx, mask=m, other=0.0) * tl.load(q + idx - 1, mask=m & (x > 0), other=0.0)
    s += tl.load(W + N + idx, mask=m, other=0.0) * tl.load(q + idx + 1, mask=m & (x < nx - 1), other=0.0)
    s += tl.load(W + 2 * N + idx, mask=m, other=0.0) * tl.load(q + idx - nx, mask=m & (y > 0), other=0.0)
    s += tl.load(W + 3 * N + idx, mask=m, other=0.0) * tl.load(q + idx + nx, mask=m & (y < ny - 1), other=0.0)
    s += tl.load(W + 4 * N + idx, mask=m, other=0.0) * tl.load(q + idx - sxy, mask=m & (z > 0), other=0.0)
    s += tl.load(W + 5 * N + idx, mask=m, other=0.0) * tl.load(q + idx + sxy, mask=m & (z < nz - 1), other=0.0)
    return s


@triton.jit
def _rb_kernel(q, b, W, dg, N, nx, ny, nz, color, omega, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    sel = m & (((x + y + z) & 1) == color)
    s = _nsum(q, W, idx, sel, x, y, z, nx, ny, nz, N)
    qo = tl.load(q + idx, mask=sel, other=0.0)
    qn = (tl.load(b + idx, mask=sel, other=0.0) + s) / tl.load(dg + idx, mask=sel, other=1.0)
    tl.store(q + idx, qo + omega * (qn - qo), mask=sel)


@triton.jit
def _jacobi_kernel(q, qout, b, W, dg, N, nx, ny, nz, omega, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    s = _nsum(q, W, idx, m, x, y, z, nx, ny, nz, N)
    qo = tl.load(q + idx, mask=m, other=0.0)
    qn = (tl.load(b + idx, mask=m, other=0.0) + s) / tl.load(dg + idx, mask=m, other=1.0)
    tl.store(qout + idx, qo + omega * (qn - qo), mask=m)


@triton.jit
def _resid_kernel(q, b, W, dg, r, N, nx, ny, nz, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    s = _nsum(q, W, idx, m, x, y, z, nx, ny, nz, N)
    rr = tl.load(b + idx, mask=m, other=0.0) + s - tl.load(dg + idx, mask=m, other=1.0) * tl.load(q + idx, mask=m, other=0.0)
    tl.store(r + idx, rr, mask=m)


@triton.jit
def _matvec_kernel(p, W, dg, Ap, N, nx, ny, nz, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    s = _nsum(p, W, idx, m, x, y, z, nx, ny, nz, N)
    tl.store(Ap + idx, tl.load(dg + idx, mask=m, other=1.0) * tl.load(p + idx, mask=m, other=0.0) - s, mask=m)


@triton.jit
def _coarsen_kernel(Wf, dgf, actf, Wc, dgc, actc, Nf, nx, ny, nz, Nc, cx, cy, cz, alpha, BLOCK: tl.constexpr):
    """One coarse level: W_c = alpha (1/2: rediscretisation) x the sum of the fine conductances through each coarse
    face, Dirichlet alpha x the children's sum."""
    I = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = I < Nc
    X, Y, Z = _coords(I, cx, cy)
    w0 = tl.zeros([BLOCK], dtype=tl.float32)
    w1 = tl.zeros([BLOCK], dtype=tl.float32)
    w2 = tl.zeros([BLOCK], dtype=tl.float32)
    w3 = tl.zeros([BLOCK], dtype=tl.float32)
    w4 = tl.zeros([BLOCK], dtype=tl.float32)
    w5 = tl.zeros([BLOCK], dtype=tl.float32)
    dd = tl.zeros([BLOCK], dtype=tl.float32)
    ac = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(8):
        ox = k & 1
        oy = (k >> 1) & 1
        oz = (k >> 2) & 1
        x = 2 * X + ox
        y = 2 * Y + oy
        z = 2 * Z + oz
        mm = m & (x < nx) & (y < ny) & (z < nz)
        i = (z * ny + y) * nx + x
        a = tl.load(actf + i, mask=mm, other=0.0)
        f0 = tl.load(Wf + i, mask=mm, other=0.0)
        f1 = tl.load(Wf + Nf + i, mask=mm, other=0.0)
        f2 = tl.load(Wf + 2 * Nf + i, mask=mm, other=0.0)
        f3 = tl.load(Wf + 3 * Nf + i, mask=mm, other=0.0)
        f4 = tl.load(Wf + 4 * Nf + i, mask=mm, other=0.0)
        f5 = tl.load(Wf + 5 * Nf + i, mask=mm, other=0.0)
        d = tl.load(dgf + i, mask=mm, other=0.0)
        dd += a * (d - (f0 + f1 + f2 + f3 + f4 + f5))
        ac = tl.maximum(ac, a)
        if ox == 0:
            w0 += f0
        else:
            w1 += f1
        if oy == 0:
            w2 += f2
        else:
            w3 += f3
        if oz == 0:
            w4 += f4
        else:
            w5 += f5
    tl.store(Wc + I, alpha * w0, mask=m)
    tl.store(Wc + Nc + I, alpha * w1, mask=m)
    tl.store(Wc + 2 * Nc + I, alpha * w2, mask=m)
    tl.store(Wc + 3 * Nc + I, alpha * w3, mask=m)
    tl.store(Wc + 4 * Nc + I, alpha * w4, mask=m)
    tl.store(Wc + 5 * Nc + I, alpha * w5, mask=m)
    dgv = alpha * (w0 + w1 + w2 + w3 + w4 + w5 + dd)
    tl.store(dgc + I, tl.where(ac > 0, dgv, 1.0), mask=m)
    tl.store(actc + I, ac, mask=m)


@triton.jit
def _resid_restrict_kernel(q, b, W, dg, bc, N, nx, ny, nz, Nc, cx, cy, BLOCK: tl.constexpr):
    """b_c[I] = sum over the 8 children of the fine residual b - A q (fused: one kernel over coarse cells)."""
    I = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = I < Nc
    X, Y, Z = _coords(I, cx, cy)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(8):
        x = 2 * X + (k & 1)
        y = 2 * Y + ((k >> 1) & 1)
        z = 2 * Z + ((k >> 2) & 1)
        mm = m & (x < nx) & (y < ny) & (z < nz)
        i = (z * ny + y) * nx + x
        s = _nsum(q, W, i, mm, x, y, z, nx, ny, nz, N)
        acc += tl.load(b + i, mask=mm, other=0.0) + s - tl.load(dg + i, mask=mm, other=1.0) * tl.load(q + i, mask=mm, other=0.0)
    tl.store(bc + I, acc, mask=m)


@triton.jit
def _prolong_kernel(q, act, ec, N, nx, ny, cx, cy, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    I = ((z // 2) * cy + y // 2) * cx + x // 2
    e = tl.load(ec + I, mask=m, other=0.0)
    a = tl.load(act + idx, mask=m, other=0.0)
    tl.store(q + idx, tl.load(q + idx, mask=m, other=0.0) + a * e, mask=m)


@triton.jit
def _lin_w(i, X):
    """Cell-centred linear weight of coarse cell X for fine cell i (3/4 to the parent, 1/4 to the next one)."""
    return tl.where(i // 2 == X, 0.75, tl.where((i % 2 == 0) & (X == i // 2 - 1), 0.25,
                                                 tl.where((i % 2 == 1) & (X == i // 2 + 1), 0.25, 0.0)))


@triton.jit
def _norm_kernel(actc, norm, N, nx, ny, nz, cx, cy, cz, BLOCK: tl.constexpr):
    """Per fine cell: the sum of its 8 linear-interpolation weights over active coarse cells."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(8):
        X = x // 2 + tl.where((k & 1) == 0, 0, tl.where(x % 2 == 0, -1, 1))
        Y = y // 2 + tl.where(((k >> 1) & 1) == 0, 0, tl.where(y % 2 == 0, -1, 1))
        Z = z // 2 + tl.where(((k >> 2) & 1) == 0, 0, tl.where(z % 2 == 0, -1, 1))
        mm = m & (X >= 0) & (X < cx) & (Y >= 0) & (Y < cy) & (Z >= 0) & (Z < cz)
        a = tl.load(actc + (Z * cy + Y) * cx + X, mask=mm, other=0.0)
        acc += a * _lin_w(x, X) * _lin_w(y, Y) * _lin_w(z, Z)
    tl.store(norm + idx, acc, mask=m)


@triton.jit
def _prolong_lin_kernel(q, act, norm, ec, actc, N, nx, ny, nz, cx, cy, cz, BLOCK: tl.constexpr):
    """q_f += linear interpolation of the coarse correction over active coarse cells (renormalised)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x, y, z = _coords(idx, nx, ny)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(8):
        X = x // 2 + tl.where((k & 1) == 0, 0, tl.where(x % 2 == 0, -1, 1))
        Y = y // 2 + tl.where(((k >> 1) & 1) == 0, 0, tl.where(y % 2 == 0, -1, 1))
        Z = z // 2 + tl.where(((k >> 2) & 1) == 0, 0, tl.where(z % 2 == 0, -1, 1))
        mm = m & (X >= 0) & (X < cx) & (Y >= 0) & (Y < cy) & (Z >= 0) & (Z < cz)
        I = (Z * cy + Y) * cx + X
        w = tl.load(actc + I, mask=mm, other=0.0) * _lin_w(x, X) * _lin_w(y, Y) * _lin_w(z, Z)
        acc += w * tl.load(ec + I, mask=mm, other=0.0)
    nrm = tl.load(norm + idx, mask=m, other=1.0)
    a = tl.load(act + idx, mask=m, other=0.0)
    e = tl.where(nrm > 0, acc / nrm, 0.0)
    tl.store(q + idx, tl.load(q + idx, mask=m, other=0.0) + a * e, mask=m)


@triton.jit
def _restrict_lin_kernel(r, act, norm, bc, actc, N, nx, ny, nz, Nc, cx, cy, BLOCK: tl.constexpr):
    """b_c = P^T r for the renormalised linear prolongation (gathers the 4x4x4 fine cells around each coarse cell)."""
    I = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = I < Nc
    X, Y, Z = _coords(I, cx, cy)
    ac = tl.load(actc + I, mask=m, other=0.0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(64):
        x = 2 * X - 1 + (k & 3)
        y = 2 * Y - 1 + ((k >> 2) & 3)
        z = 2 * Z - 1 + ((k >> 4) & 3)
        mm = m & (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
        i = (z * ny + y) * nx + x
        w = _lin_w(x, X) * _lin_w(y, Y) * _lin_w(z, Z)
        nrm = tl.load(norm + i, mask=mm, other=1.0)
        v = tl.load(act + i, mask=mm, other=0.0) * tl.load(r + i, mask=mm, other=0.0)
        acc += tl.where(nrm > 0, w * v / nrm, 0.0)
    tl.store(bc + I, ac * acc, mask=m)


@triton.jit
def _cg_update_kernel(q, r, p, Ap, z, dg, rz, pAp, N, JACOBI: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    alpha = tl.load(rz) / tl.load(pAp)
    tl.store(q + idx, tl.load(q + idx, mask=m) + alpha * tl.load(p + idx, mask=m), mask=m)
    rn = tl.load(r + idx, mask=m) - alpha * tl.load(Ap + idx, mask=m)
    tl.store(r + idx, rn, mask=m)
    if JACOBI:
        tl.store(z + idx, rn / tl.load(dg + idx, mask=m, other=1.0), mask=m)


@triton.jit
def _cg_dir_kernel(p, z, rz_new, rz_old, N, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    beta = tl.load(rz_new) / tl.load(rz_old)
    tl.store(p + idx, tl.load(z + idx, mask=m) + beta * tl.load(p + idx, mask=m), mask=m)


def _grid(n):
    return (triton.cdiv(n, BLOCK),)


class Level:
    def __init__(self, dims, dev):
        self.nz, self.ny, self.nx = dims
        self.N = self.nx * self.ny * self.nz
        self.W = torch.zeros(6 * self.N, device=dev)
        self.dg = torch.ones(self.N, device=dev)
        self.act = torch.zeros(self.N, device=dev)
        self.b = torch.zeros(self.N, device=dev)
        self.q = torch.zeros(self.N, device=dev)
        self.r = torch.zeros(self.N, device=dev)
        self.norm = torch.ones(self.N, device=dev)

    def rb(self, color, omega=1.0, q=None, b=None):
        q = self.q if q is None else q
        b = self.b if b is None else b
        _rb_kernel[_grid(self.N)](q, b, self.W, self.dg, self.N, self.nx, self.ny, self.nz, color, omega, BLOCK=BLOCK)


class GPUSystem:
    """A system on the GPU in flat float32 buffers, with the MG hierarchy and the CG work vectors preallocated."""

    def __init__(self, sys, q_warm: torch.Tensor, dev="cuda", min_cells=4, interp="constant", alpha=0.6):
        g = sys.grid
        self.interp = interp
        self.alpha = alpha
        self.dims = g.shape
        L0 = Level(g.shape, dev)
        L0.W.copy_(sys.W.reshape(6, -1).flatten().to(dev, torch.float32))
        L0.dg.copy_(sys.dg.flatten().to(dev, torch.float32))
        L0.act.copy_(sys.liquid.flatten().to(dev, torch.float32))
        L0.b.copy_(sys.b.flatten().to(dev, torch.float32))
        self.levels = [L0]
        dims = g.shape
        while min(dims) > min_cells:
            dims = tuple((d + 1) // 2 for d in dims)
            self.levels.append(Level(dims, dev))
        self.q_warm = q_warm.flatten().to(dev, torch.float32).clone()
        self.q = torch.zeros_like(self.q_warm)
        self.q2 = torch.zeros_like(self.q_warm)
        N = L0.N
        self.r = torch.zeros(N, device=dev)
        self.p = torch.zeros(N, device=dev)
        self.Ap = torch.zeros(N, device=dev)
        self.z = torch.zeros(N, device=dev)

    @property
    def L0(self):
        return self.levels[0]

    # --- building blocks
    def coarsen(self):
        for f, c in zip(self.levels[:-1], self.levels[1:]):
            _coarsen_kernel[_grid(c.N)](f.W, f.dg, f.act, c.W, c.dg, c.act, f.N, f.nx, f.ny, f.nz, c.N, c.nx, c.ny,
                                        c.nz, self.alpha, BLOCK=BLOCK)
            if self.interp == "linear":
                _norm_kernel[_grid(f.N)](c.act, f.norm, f.N, f.nx, f.ny, f.nz, c.nx, c.ny, c.nz, BLOCK=BLOCK)

    def vcycle(self, l, q, b, nu, coarse_sweeps):
        L = self.levels[l]
        if l == len(self.levels) - 1:
            for _ in range(coarse_sweeps):
                L.rb(0, q=q, b=b)
                L.rb(1, q=q, b=b)
            for _ in range(coarse_sweeps):   # symmetric (for MGPCG)
                L.rb(1, q=q, b=b)
                L.rb(0, q=q, b=b)
            return
        for _ in range(nu):
            L.rb(0, q=q, b=b)
            L.rb(1, q=q, b=b)
        C = self.levels[l + 1]
        if self.interp == "linear":
            _resid_kernel[_grid(L.N)](q, b, L.W, L.dg, L.r, L.N, L.nx, L.ny, L.nz, BLOCK=BLOCK)
            _restrict_lin_kernel[_grid(C.N)](L.r, L.act, L.norm, C.b, C.act, L.N, L.nx, L.ny, L.nz, C.N, C.nx, C.ny,
                                             BLOCK=BLOCK)
        else:
            _resid_restrict_kernel[_grid(C.N)](q, b, L.W, L.dg, C.b, L.N, L.nx, L.ny, L.nz, C.N, C.nx, C.ny,
                                               BLOCK=BLOCK)
        C.q.zero_()
        self.vcycle(l + 1, C.q, C.b, nu, coarse_sweeps)
        if self.interp == "linear":
            _prolong_lin_kernel[_grid(L.N)](q, L.act, L.norm, C.q, C.act, L.N, L.nx, L.ny, L.nz, C.nx, C.ny, C.nz,
                                            BLOCK=BLOCK)
        else:
            _prolong_kernel[_grid(L.N)](q, L.act, C.q, L.N, L.nx, L.ny, C.nx, C.ny, BLOCK=BLOCK)
        for _ in range(nu):
            L.rb(1, q=q, b=b)
            L.rb(0, q=q, b=b)

    def matvec(self, p, out):
        L = self.L0
        _matvec_kernel[_grid(L.N)](p, L.W, L.dg, out, L.N, L.nx, L.ny, L.nz, BLOCK=BLOCK)

    def resid(self, q, out):
        L = self.L0
        _resid_kernel[_grid(L.N)](q, L.b, L.W, L.dg, out, L.N, L.nx, L.ny, L.nz, BLOCK=BLOCK)

    # --- solvers (all start from q = q_warm, or 0 with cold=True; the result is in self.q)
    def start(self, cold):
        if cold:
            self.q.zero_()
        else:
            self.q.copy_(self.q_warm)

    def jacobi(self, n, omega=0.8, cold=False):
        self.start(cold)
        L = self.L0
        a, b2 = self.q, self.q2
        for _ in range(n):
            _jacobi_kernel[_grid(L.N)](a, b2, L.b, L.W, L.dg, L.N, L.nx, L.ny, L.nz, omega, BLOCK=BLOCK)
            a, b2 = b2, a
        if a is not self.q:
            self.q.copy_(a)

    def rbgs(self, n, omega=1.0, cold=False):
        self.start(cold)
        for _ in range(n):
            self.L0.rb(0, omega, q=self.q)
            self.L0.rb(1, omega, q=self.q)

    def mg(self, cycles, nu=2, coarse_sweeps=4, cold=False):
        self.start(cold)
        self.coarsen()
        for _ in range(cycles):
            self.vcycle(0, self.q, self.L0.b, nu, coarse_sweeps)

    def pcg(self, iters, precond="jacobi", nu=1, coarse_sweeps=4, cold=False):
        self.start(cold)
        L = self.L0
        jac = precond == "jacobi"
        if not jac:
            self.coarsen()
        self.resid(self.q, self.r)

        def apply_M():
            if jac:
                torch.div(self.r, L.dg, out=self.z)
            else:
                self.z.zero_()
                self.vcycle(0, self.z, self.r, nu, coarse_sweeps)

        apply_M()
        self.p.copy_(self.z)
        rz = [torch.dot(self.r, self.z), None]
        for k in range(iters):
            self.matvec(self.p, self.Ap)
            pAp = torch.dot(self.p, self.Ap)
            _cg_update_kernel[_grid(L.N)](self.q, self.r, self.p, self.Ap, self.z, L.dg, rz[k % 2], pAp, L.N,
                                          JACOBI=jac, BLOCK=BLOCK)
            if not jac:
                apply_M()
            rz[(k + 1) % 2] = torch.dot(self.r, self.z)
            _cg_dir_kernel[_grid(L.N)](self.p, self.z, rz[(k + 1) % 2], rz[k % 2], L.N, BLOCK=BLOCK)

    def run(self, method: str, **kw):
        getattr(self, method)(**kw)
        return self.q


def time_graph(fn, reps=200, warmup=3):
    """Median and min GPU ms of fn captured in one CUDA graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2], times[0], g
