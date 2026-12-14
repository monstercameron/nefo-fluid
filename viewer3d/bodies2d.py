"""2D rigid bodies dropped into a viewer3d slab tank: ball, stone, crate and log.

Each body is a cross-section that spans the slab depth (adapted from pool3d/bodies.py to 2D). Frame: x across the tank
(0..W), y up (floor at 0); every mass, force and impulse is per metre of slab depth, which cancels everywhere.

Per 60 Hz step (Runner.step_objects):
1. `Coupler` (GPU, one fused CUDA kernel, k_couple, one thread per particle): every particle inside a body's contact skin is pushed out
   along the shape's normal and loses its velocity into the body (relative to the body's surface velocity, plus a
   little tangential friction); the impulse this takes, the mean fluid velocity in a shell around each body and the
   particle count per water-line column come back in one small tensor.
2. `Bodies.step` (CPU, numpy, at most MAX_BODIES): gravity; buoyancy rho_w g A f from the submerged fraction f of the
   body's area samples under the water line (flank columns either side of the body, interpolated across it) acting at
   the centre of buoyancy; implicit drag toward the local fluid velocity and angular damping (weighted by f); a damped
   share (EXCHANGE) of the particles' impulse; contacts with the floor, the side walls and the other bodies (proxy
   circles, Jacobi impulses with restitution and friction); a hard clamp inside the tank so nothing tunnels.
"""

import ctypes
import math
import threading

import numpy as np
import torch

GRAVITY = 9.81
RHO_WATER = 1000.0
RESTITUTION = 0.35
FRICTION = 0.4                # body-body / body-wall Coulomb friction
DRAG_CD = 0.9
DRAG_LINEAR = 0.15            # m/s: linear drag term (rho chord k v)
ANGULAR_DAMPING = 5.0         # 1/s at full submersion
AIR_DAMPING = 0.2             # 1/s, spin in air
EXCHANGE = 0.15               # share of the particle impulse handed back to the body: the particles' push on a floating
                              # body is already its buoyancy, so most of it would be counted twice
MAX_EXCHANGE_DV = 0.5         # m/s per step from the particle impulse
FLUID_FOLLOW = 0.5            # drag pulls toward this share of the shell fluid velocity
CONTACT = 0.5                 # particle contact skin around a body, in particle spacings
SHELL = 3.0                   # shell around a body for its fluid velocity, in spacings
PARTICLE_FRICTION = 0.15      # share of the tangential slip a touching particle loses per step
MAX_PUSH = 0.12               # m: largest push-out of one particle in one step
COLUMN = 0.02                 # m: water-line column width
COLUMN_TOP = 1.1              # m: particles above the tank (1.1 m tall) are not counted in the water line
SUBSTEPS = 2
SAMPLES = 64                  # area samples per body (buoyancy)
MAX_BODIES = 24               # per tank; the oldest goes past this

KINDS = {
    "ball":  {"shape": "circle", "r": 0.048, "density": 300.0},
    "stone": {"shape": "circle", "r": 0.034, "density": 2600.0},
    "crate": {"shape": "box", "half": (0.06, 0.048), "density": 500.0},
    "log":   {"shape": "circle", "r": 0.042, "density": 640.0},    # a cylinder along z: a circle in 2D
}


def _shape(kind):
    spec = KINDS[kind]
    if spec["shape"] == "box":
        hx, hy = spec["half"]
        area = 4 * hx * hy
        inertia_unit = (hx * hx + hy * hy) / 3
        g = (np.arange(8) + 0.5) / 8 * 2 - 1
        gx, gy = np.meshgrid(g * hx, g * hy, indexing="ij")
        samples = np.stack([gx.ravel(), gy.ravel()], 1)
        pr = 0.3 * min(hx, hy)
        cx, cy = hx - pr, hy - pr
        proxies = np.array([[-cx, -cy], [cx, -cy], [cx, cy], [-cx, cy], [0, -cy], [0, cy], [-cx, 0], [cx, 0], [0, 0]])
        proxy_r = np.array([pr] * 8 + [min(hx, hy)])
        return {"box": 1.0, "a": hx, "b": hy, "area": area, "chord": 2 * max(hx, hy), "bound": math.hypot(hx, hy),
                "mass": spec["density"] * area, "inertia": spec["density"] * area * inertia_unit,
                "samples": samples, "proxies": proxies, "proxy_r": proxy_r}
    r = spec["r"]
    area = math.pi * r * r
    k = np.arange(SAMPLES) + 0.5                     # sunflower spiral: uniform over the disc
    rad = r * np.sqrt(k / SAMPLES)
    phi = k * math.pi * (3 - math.sqrt(5))
    samples = np.stack([rad * np.cos(phi), rad * np.sin(phi)], 1)
    return {"box": 0.0, "a": r, "b": r, "area": area, "chord": 2 * r, "bound": r,
            "mass": spec["density"] * area, "inertia": spec["density"] * area * 0.5 * r * r,
            "samples": samples, "proxies": np.zeros((1, 2)), "proxy_r": np.array([r])}


SHAPES = {kind: _shape(kind) for kind in KINDS}


def _rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)     # (..., 2, 2)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _spin(w, r):
    """w x r for a scalar angular velocity w (2D)."""
    return np.stack([-w * r[..., 1], w * r[..., 0]], -1)


class Bodies:
    """The bodies of one tank (struct of arrays). Rebuilt on add/remove (rare); stepped every frame."""

    def __init__(self):
        self.next_id = 1
        self.kinds, self.ids = [], []
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))
        self.angle = np.zeros(0)
        self.omega = np.zeros(0)
        self.submerged = np.zeros(0)
        self._static()

    def __len__(self):
        return len(self.ids)

    def _static(self):
        shapes = [SHAPES[k] for k in self.kinds]
        f = lambda key: np.array([s[key] for s in shapes], np.float64)
        m = len(shapes)
        self.box, self.a, self.b = f("box"), f("a"), f("b")
        self.area, self.chord, self.bound = f("area"), f("chord"), f("bound")
        self.mass, self.inertia = f("mass"), f("inertia")
        self.samples = np.array([s["samples"] for s in shapes]).reshape(m, SAMPLES, 2)
        self.proxy_local = np.concatenate([s["proxies"] for s in shapes]) if m else np.zeros((0, 2))
        self.proxy_r = np.concatenate([s["proxy_r"] for s in shapes]) if m else np.zeros(0)
        self.proxy_owner = (np.concatenate([np.full(len(s["proxies"]), i) for i, s in enumerate(shapes)])
                            if m else np.zeros(0, np.int64))

    def add(self, kind, x, y, angle=0.0, omega=0.0):
        if len(self.ids) >= MAX_BODIES:
            self.remove([0])
        self.kinds.append(kind)
        self.ids.append(self.next_id)
        self.next_id += 1
        self.pos = np.vstack([self.pos, [[x, y]]])
        self.vel = np.vstack([self.vel, [[0.0, 0.0]]])
        self.angle = np.append(self.angle, angle)
        self.omega = np.append(self.omega, omega)
        self.submerged = np.append(self.submerged, 0.0)
        self._static()

    def remove(self, indices):
        keep = np.ones(len(self.ids), bool)
        keep[np.asarray(indices, np.int64)] = False
        self.kinds = [k for k, ok in zip(self.kinds, keep) if ok]
        self.ids = [k for k, ok in zip(self.ids, keep) if ok]
        self.pos, self.vel, self.angle, self.omega = self.pos[keep], self.vel[keep], self.angle[keep], self.omega[keep]
        self.submerged = self.submerged[keep]
        self._static()

    def clear(self):
        if self.ids:
            self.remove(np.arange(len(self.ids)))

    def extent(self):
        """Half extents (M, 2) of each body's axis-aligned bounding box at its current angle."""
        c, s = np.abs(np.cos(self.angle)), np.abs(np.sin(self.angle))
        ex = np.where(self.box > 0, self.a * c + self.b * s, self.a)
        ey = np.where(self.box > 0, self.a * s + self.b * c, self.a)
        return np.stack([ex, ey], 1)

    # ------------------------------------------------------------------ GPU table

    def table_array(self):
        """(M, 10) float32: centre 2, cos, sin, is box, a (radius or half x), b (half y), velocity 2, angular
        velocity (couple's body table)."""
        t = np.zeros((len(self.ids), 10), np.float32)
        if len(self.ids):
            t[:, 0:2] = self.pos
            t[:, 2], t[:, 3] = np.cos(self.angle), np.sin(self.angle)
            t[:, 4], t[:, 5], t[:, 6] = self.box, self.a, self.b
            t[:, 7:9] = self.vel
            t[:, 9] = self.omega
        return t

    # ------------------------------------------------------------------ dynamics

    def waterline(self, heights, colw):
        """Submerged fraction (M,) and centre of buoyancy (M, 2) from the water-line column heights."""
        m, ncols = len(self.ids), len(heights)
        cs = np.concatenate([[0.0], np.cumsum(heights)])
        col = lambda x: np.clip(np.floor(x / colw).astype(np.int64), 0, ncols)
        ext = self.extent()[:, 0]
        a0 = col(self.pos[:, 0] - ext)
        b0 = np.minimum(col(self.pos[:, 0] + ext) + 1, ncols)
        flank = np.maximum(3, np.ceil(self.bound / colw).astype(np.int64))
        la, lb = np.maximum(a0 - flank, 0), a0
        ra, rb = b0, np.minimum(b0 + flank, ncols)
        left = (cs[lb] - cs[la]) / np.maximum(lb - la, 1)
        right = (cs[rb] - cs[ra]) / np.maximum(rb - ra, 1)
        lw, rw = lb > la, rb > ra
        xl, xr = 0.5 * (la + lb) * colw, 0.5 * (ra + rb) * colw
        world = self.pos[:, None] + np.einsum("mij,mnj->mni", _rot(self.angle), self.samples)     # (M, S, 2)
        t = np.clip((world[..., 0] - xl[:, None]) / np.maximum(xr - xl, 1e-6)[:, None], 0, 1)
        both = left[:, None] + (right - left)[:, None] * t
        level = np.where((lw & rw)[:, None], both,
                         np.where(lw[:, None], left[:, None], np.where(rw[:, None], right[:, None], 0.0)))
        wet = world[..., 1] < level
        f = wet.mean(1)
        cb = np.where(f[:, None] > 0, (world * wet[..., None]).sum(1) / np.maximum(wet.sum(1), 1)[:, None], self.pos)
        return f, cb

    def step(self, dt, width, fluid):
        """fluid: {"heights": (ncols,) water column heights, "colw", "u": (M, 2) shell fluid velocity,
        "impulse": (M, 2) and "torque": (M,) the particles handed over this step}."""
        if not len(self.ids):
            return
        f, cb = self.waterline(fluid["heights"], fluid["colw"])
        self.submerged = f
        buoy = RHO_WATER * self.area * f * GRAVITY
        buoy_torque = (cb[:, 0] - self.pos[:, 0]) * buoy
        dv = EXCHANGE * fluid["impulse"] / self.mass[:, None]
        norm = np.linalg.norm(dv, axis=1, keepdims=True)
        self.vel += dv * np.minimum(1.0, MAX_EXCHANGE_DV / np.maximum(norm, 1e-9))
        self.omega += np.clip(EXCHANGE * fluid["torque"] / self.inertia, -5, 5)
        u = FLUID_FOLLOW * fluid["u"]
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.vel[:, 1] += h * (buoy / self.mass - GRAVITY)
            self.omega += h * buoy_torque / self.inertia
            rel = self.vel - u
            c = f * RHO_WATER * self.chord * (0.5 * DRAG_CD * np.linalg.norm(rel, axis=1) + DRAG_LINEAR)
            self.vel = u + rel / (1 + c * h / self.mass)[:, None]
            self.omega /= (1 + f * ANGULAR_DAMPING * h) * (1 + AIR_DAMPING * h)
            self._contacts(h, width)
            self.pos += h * self.vel
            self.angle += h * self.omega
            self._clamp(width)
        self.angle = np.remainder(self.angle + np.pi, 2 * np.pi) - np.pi
        bad = ~np.isfinite(self.pos).all(1) | (np.abs(self.vel).max(1) > 50)
        if bad.any():
            self.remove(np.nonzero(bad)[0])

    def _clamp(self, width):
        """Hard limit: each body's bounding box stays inside the walls and above the floor (no tunnelling)."""
        ext = self.extent()
        lo, hi = ext[:, 0], width - ext[:, 0]
        x = np.clip(self.pos[:, 0], lo, hi)
        hit = x != self.pos[:, 0]
        self.vel[hit, 0] = np.where(self.pos[hit, 0] < lo[hit], np.maximum(self.vel[hit, 0], 0),
                                    np.minimum(self.vel[hit, 0], 0))
        self.pos[:, 0] = x
        low = self.pos[:, 1] < ext[:, 1]
        self.pos[low, 1] = ext[low, 1]
        self.vel[low, 1] = np.maximum(self.vel[low, 1], 0)

    def _contacts(self, h, width):
        """Floor, walls and body-body contacts on proxy circles: one Jacobi pass of impulses (restitution, friction)
        plus a positional correction, shared over each body's contacts."""
        owner, r = self.proxy_owner, self.proxy_r
        world = self.pos[owner] + np.einsum("pij,pj->pi", _rot(self.angle[owner]), self.proxy_local)
        planes = ((np.array([0.0, 1.0]), 0.0), (np.array([1.0, 0.0]), 0.0), (np.array([-1.0, 0.0]), -width))
        A, B, N, P, D = [], [], [], [], []      # body a, body b (-1: static), normal (onto a), point, depth
        for n, offset in planes:
            depth = r - (world @ n - offset)
            hit = np.nonzero(depth > 0)[0]
            if len(hit):
                A.append(owner[hit]); B.append(np.full(len(hit), -1)); N.append(np.tile(n, (len(hit), 1)))
                P.append(world[hit] - n * r[hit, None]); D.append(depth[hit])
        if len(self.ids) > 1:
            diff = world[:, None] - world[None]
            dist = np.linalg.norm(diff, axis=2)
            i, j = np.nonzero((dist < r[:, None] + r[None]) & (owner[:, None] < owner[None]))
            if len(i):
                n = diff[i, j] / np.maximum(dist[i, j], 1e-9)[:, None]
                A.append(owner[i]); B.append(owner[j]); N.append(n)
                P.append(world[i] - n * r[i, None]); D.append(r[i] + r[j] - dist[i, j])
        if not A:
            return
        A, B, N, P, D = (np.concatenate(z) for z in (A, B, N, P, D))
        m = len(self.ids)
        count = np.bincount(np.concatenate([A, B[B >= 0]]), minlength=m).astype(np.float64)
        inv_m, inv_i = 1.0 / self.mass, 1.0 / self.inertia
        dyn = B >= 0
        Bc = np.where(dyn, B, 0)
        ra, rb = P - self.pos[A], P - self.pos[Bc]
        va = self.vel[A] + _spin(self.omega[A], ra)
        vb = np.where(dyn[:, None], self.vel[Bc] + _spin(self.omega[Bc], rb), 0.0)
        rel = va - vb
        vn = (rel * N).sum(1)
        kn = inv_m[A] + _cross(ra, N) ** 2 * inv_i[A] + np.where(dyn, inv_m[Bc] + _cross(rb, N) ** 2 * inv_i[Bc], 0.0)
        bounce = np.where(vn < -0.3, RESTITUTION, 0.0)
        jn = np.where(vn < 0, -(1 + bounce) * vn / kn, 0.0)
        vt = rel - vn[:, None] * N
        vt_len = np.linalg.norm(vt, axis=1)
        jt = np.minimum(FRICTION * jn, vt_len / np.maximum(kn, 1e-9))
        J = jn[:, None] * N - jt[:, None] * vt / np.maximum(vt_len, 1e-9)[:, None]
        share = 1.0 / np.maximum(count, 1.0)
        Ja = J * share[A][:, None]
        dv, dw, dp = np.zeros_like(self.vel), np.zeros_like(self.omega), np.zeros_like(self.pos)
        np.add.at(dv, A, Ja * inv_m[A][:, None])
        np.add.at(dw, A, _cross(ra, Ja) * inv_i[A])
        np.add.at(dp, A, np.where(dyn, 0.4, 0.8)[:, None] * N * D[:, None] * share[A][:, None])
        if dyn.any():
            k = np.nonzero(dyn)[0]
            Jb = J[k] * share[B[k]][:, None]
            np.add.at(dv, B[k], -Jb * inv_m[B[k]][:, None])
            np.add.at(dw, B[k], -_cross(rb[k], Jb) * inv_i[B[k]])
            np.add.at(dp, B[k], -0.4 * N[k] * D[k][:, None] * share[B[k]][:, None])
        self.vel += dv
        self.omega += dw
        self.pos += dp

    def describe(self):
        return [{"id": ident, "kind": kind, "shape": "box" if self.box[i] > 0 else "circle",
                 "x": round(float(self.pos[i, 0]), 5), "y": round(float(self.pos[i, 1]), 5),
                 "angle": round(float(self.angle[i]), 5), "size": [round(float(self.a[i]), 4), round(float(self.b[i]), 4)],
                 "sub": round(float(self.submerged[i]), 3)}
                for i, (kind, ident) in enumerate(zip(self.kinds, self.ids))]


# ---------------------------------------------------------------------------------------------- GPU coupling

MAX_COLUMNS = 256             # water-line columns k_couple can count (tank width / COLUMN)

COUPLE_SOURCE = r"""
#define MAXB 24
#define MAXC 256
// One thread per particle (any order). Nearest body by signed distance; inside the contact skin: push out along the
// normal, drop the approach speed relative to the body surface (V + w x r) and part of the slip, hand the impulse to
// the body. Within the shell: add to the body's fluid velocity sum. Every particle: clamp into the tank and count it
// in its water-line column (below `top` only: a model that sprays out of the tank must not raise the water line).
// out: m rows of [impulse x, y, torque, shell velocity sum x, y, shell count], then ncols column counts. The parameters
// (with the body table) and out live in mapped host memory: sums go to shared memory first, then one atomic per block
// and entry goes out.
struct Params {
  float2 *x, *v, *pv;
  float* out;
  int n, m, ncols, pad;
  float s, width, colw, contact, shell, maxpush, friction, pmass, top, pad2[3];
  float table[MAXB * 10];
};

extern "C" __global__ void k_couple(const Params* __restrict__ P) {
  __shared__ float body[MAXB * 10];
  __shared__ float sums[MAXB * 6 + MAXC];
  float2 *x = P->x, *v = P->v, *pv = P->pv;
  float* out = P->out;
  const int n = P->n, m = P->m, ncols = P->ncols;
  const float s = P->s, width = P->width, colw = P->colw, contact = P->contact, shell = P->shell;
  const float maxpush = P->maxpush, friction = P->friction, pmass = P->pmass, top = P->top;
  int total = 6 * m + ncols;
  for (int j = threadIdx.x; j < 10 * m; j += blockDim.x) body[j] = P->table[j];
  for (int j = threadIdx.x; j < total; j += blockDim.x) sums[j] = 0.f;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float2 xi = x[i];
    float best = 1e30f, bqx = 0.f, bqy = 0.f, bwx = 0.f, bwy = 0.f;
    int bm = -1;
    for (int k = 0; k < m; k++) {
      const float* B = body + k * 10;
      float dx = xi.x - B[0], dy = xi.y - B[1];
      float qx = dx * B[2] + dy * B[3], qy = dy * B[2] - dx * B[3];
      float wx = fabsf(qx) - B[5], wy = fabsf(qy) - B[6], d;
      if (B[4] > 0.5f) {
        float ox = fmaxf(wx, 0.f), oy = fmaxf(wy, 0.f);
        d = sqrtf(ox * ox + oy * oy) + fminf(fmaxf(wx, wy), 0.f);
      } else {
        d = sqrtf(qx * qx + qy * qy) - B[5];
      }
      if (d < best) { best = d; bm = k; bqx = qx; bqy = qy; bwx = wx; bwy = wy; }
    }
    if (bm >= 0 && best < shell) {
      const float* B = body + bm * 10;
      float gx, gy;
      if (B[4] > 0.5f) {
        if (fmaxf(bwx, bwy) > 0.f) {
          float ox = fmaxf(bwx, 0.f), oy = fmaxf(bwy, 0.f), lo = fmaxf(sqrtf(ox * ox + oy * oy), 1e-7f);
          gx = copysignf(ox / lo, bqx); gy = copysignf(oy / lo, bqy);
        } else if (bwx >= bwy) { gx = copysignf(1.f, bqx); gy = 0.f; }
        else { gx = 0.f; gy = copysignf(1.f, bqy); }
      } else {
        float lc = sqrtf(bqx * bqx + bqy * bqy);
        if (lc < 1e-7f) { gx = 0.f; gy = 1.f; } else { gx = bqx / lc; gy = bqy / lc; }
      }
      float nx = gx * B[2] - gy * B[3], ny = gx * B[3] + gy * B[2];
      float rx = xi.x - B[0], ry = xi.y - B[1];
      float* st = sums + bm * 6;
      float2 vi = v[i];
      if (best < contact) {
        float push = fminf(contact - best, maxpush);
        xi.x += push * nx; xi.y += push * ny;
        float relx = vi.x - (B[7] - B[9] * ry), rely = vi.y - (B[8] + B[9] * rx);
        float vn = relx * nx + rely * ny;
        float tx = relx - vn * nx, ty = rely - vn * ny, approach = fmaxf(-vn, 0.f);
        float dvx = approach * nx - friction * tx, dvy = approach * ny - friction * ty;
        vi.x += dvx; vi.y += dvy;
        v[i] = vi;
        float2 p = pv[i];
        p.x += dvx; p.y += dvy;
        pv[i] = p;
        float jx = -pmass * dvx, jy = -pmass * dvy;
        atomicAdd(st + 0, jx); atomicAdd(st + 1, jy); atomicAdd(st + 2, rx * jy - ry * jx);
      }
      atomicAdd(st + 3, vi.x); atomicAdd(st + 4, vi.y); atomicAdd(st + 5, 1.f);
    }
    xi.x = fminf(fmaxf(xi.x, 0.5f * s), width - 0.5f * s);
    xi.y = fmaxf(xi.y, 0.5f * s);
    x[i] = xi;
    int col = min(max((int)(xi.x / colw), 0), ncols - 1);
    if (xi.y < top) atomicAdd(sums + 6 * m + col, 1.f);
  }
  __syncthreads();
  for (int j = threadIdx.x; j < total; j += blockDim.x)
    if (sums[j] != 0.f) atomicAdd(out + j, sums[j]);
}
"""

_module = None
_module_lock = threading.Lock()


def _function():
    """k_couple, compiled with NVRTC on first use (the engine's driver runtime, imported read-only; not cached)."""
    global _module
    with _module_lock:
        if _module is None:
            from cuda.bindings import nvrtc
            from engine import ARCH
            from runtime import Module, _check, _include_dir
            options = [f"--gpu-architecture={ARCH}".encode(), b"--std=c++17", f"-I{_include_dir()}".encode(),
                       b"--use_fast_math"]
            prog = _check(nvrtc.nvrtcCreateProgram(COUPLE_SOURCE.encode(), b"bodies2d.cu", 0, [], []))
            result = nvrtc.nvrtcCompileProgram(prog, len(options), options)
            if result[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                log = b" " * _check(nvrtc.nvrtcGetProgramLogSize(prog))
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError("NVRTC compile failed:\n" + log.decode(errors="replace"))
            ptx = b" " * _check(nvrtc.nvrtcGetPTXSize(prog))
            _check(nvrtc.nvrtcGetPTX(prog, ptx))
            _module = Module(ptx)
        return _module.function("k_couple")


class _Params(ctypes.Structure):
    """k_couple's Params (same layout)."""
    _fields_ = ([(name, ctypes.c_uint64) for name in ("x", "v", "pv", "out")]
                + [(name, ctypes.c_int) for name in ("n", "m", "ncols", "pad")]
                + [(name, ctypes.c_float) for name in
                   ("s", "width", "colw", "contact", "shell", "maxpush", "friction", "pmass", "top")]
                + [("pad2", ctypes.c_float * 3), ("table", ctypes.c_float * (MAX_BODIES * 10))])


class _Mapped:
    """Page-locked host memory mapped into the device: a ctypes object on the host, a device pointer for the kernel."""

    def __init__(self, ctype):
        from cuda.bindings import driver
        from runtime import _check
        self.host = _check(driver.cuMemHostAlloc(ctypes.sizeof(ctype), driver.CU_MEMHOSTALLOC_DEVICEMAP))
        self.device = int(_check(driver.cuMemHostGetDevicePointer(self.host, 0)))
        self.value = ctype.from_address(int(self.host))
        ctypes.memset(int(self.host), 0, ctypes.sizeof(ctype))
        self.free = driver.cuMemFreeHost     # kept: at interpreter exit the import would fail

    def __del__(self):
        self.free(self.host)                 # returns an error code (no raise) once the context is gone


class Coupler:
    """Per-tank state for k_couple. Its parameters (with the body table) and its output are mapped host memory at fixed
    addresses, so the launch is captured once per particle count as a CUDA graph and a step costs one graph replay and
    one event record, with no copies. (A direct cuLaunchKernel from cuda-python holds the GIL while it waits on the
    driver; with 4 tank threads syncing the shared stream that stalled every tank by milliseconds. torch's replay and
    synchronize release the GIL.)

    Asynchronous: `launch` queues the kernel without waiting; `collect` reads the previous launch's output (the bodies
    run one 60 Hz step behind the particles). The fluid step and the frame read already wait for the stream, so by the
    next step the result is in."""

    def __init__(self, capture_lock):
        self.lock = capture_lock     # one CUDA graph capture at a time in the process
        self.graphs = {}             # particle count -> captured launch
        self.params = _Mapped(_Params)
        self.out = _Mapped(ctypes.c_float * (6 * MAX_BODIES + MAX_COLUMNS))
        self.out_array = np.ctypeslib.as_array(self.out.value)
        self.done = torch.cuda.Event()
        self.pending = None          # (output size, body ids) of the launch not collected yet

    def collect(self):
        """(output as numpy, body ids it belongs to) of the last launch, or None."""
        if self.pending is None:
            return None
        size, ids = self.pending
        self.pending = None
        self.done.synchronize()      # normally complete already
        return self.out_array[:size].copy(), ids

    def launch(self, x, v, pv, table, ids, spacing, width, colw):
        """Queue k_couple in place on x, v, pv ((n, 2) float32 CUDA, any particle order). table: Bodies.table_array
        (M <= MAX_BODIES, 10); ids: the bodies' ids (collect returns them with the output)."""
        self.collect()               # the mapped buffers are about to be rewritten
        m, n = len(table), x.shape[0]
        ncols = min(int(math.ceil(width / colw)), MAX_COLUMNS)
        size = 6 * m + ncols
        p = self.params.value
        p.x, p.v, p.pv, p.out = x.data_ptr(), v.data_ptr(), pv.data_ptr(), self.out.device
        p.n, p.m, p.ncols = n, m, ncols
        p.s, p.width, p.colw, p.top = spacing, width, colw, COLUMN_TOP
        p.contact, p.shell, p.maxpush = CONTACT * spacing, SHELL * spacing, MAX_PUSH
        p.friction, p.pmass = PARTICLE_FRICTION, RHO_WATER * spacing * spacing
        ctypes.memmove(ctypes.addressof(p.table), np.ascontiguousarray(table, np.float32).ctypes.data, 40 * m)
        self.out_array[:size] = 0.0
        graph = self.graphs.get(n)
        if graph is None:
            graph = self.graphs[n] = self._capture(n)
        graph.replay()
        self.done.record()
        self.pending = (size, list(ids))

    def _capture(self, n):
        from cuda.bindings import driver
        from runtime import _check
        f = _function()
        graph = torch.cuda.CUDAGraph()
        with self.lock, torch.cuda.graph(graph):
            stream = torch.cuda.current_stream().cuda_stream
            _check(driver.cuLaunchKernel(f, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream,
                                         ((self.params.device,), (ctypes.c_void_p,)), 0))
        return graph


def unpack(out, out_ids, ids, spacing, colw):
    """Host side of k_couple's output (rows for out_ids) -> Bodies.step's fluid dict for the bodies `ids` (a body
    dropped since has no fluid stats yet)."""
    rows = out[:6 * len(out_ids)].reshape(len(out_ids), 6).astype(np.float64)
    index = {ident: i for i, ident in enumerate(out_ids)}
    stats = np.array([rows[index[i]] if i in index else np.zeros(6) for i in ids]).reshape(len(ids), 6)
    counts = out[6 * len(out_ids):].astype(np.float64)
    u = np.where(stats[:, 5:6] > 0, stats[:, 3:5] / np.maximum(stats[:, 5:6], 1), 0.0)
    return {"heights": counts * spacing * spacing / colw, "colw": colw, "u": u, "impulse": stats[:, 0:2],
            "torque": stats[:, 2]}
