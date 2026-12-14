"""PBFEngine: classical Position Based Fluids (pbf.cu, a CUDA port of webgpu/shaders/pbf.wgsl) for one scene.

Usage:
    engine = PBFEngine(scene)                       # scene: sim.fluid.Scene (tank, blocks, obstacles, materials)
    engine.load_state(x, v)                         # original particle order (defaults to scene.initial_state)
    engine.set_obstacles([rows_0, ..., rows_S-1])   # optional: obstacle rows (fluid.obstacle_rows) at each substep's end
    engine.step()                                   # one 60 Hz frame: S substeps x I iterations (one CUDA graph)
    x = engine.positions()                          # (N, 2) in the original particle order

Same spacing, kernel radius (2.6 spacings), lattice rest density, wall fill and gravity as the learned scenes
(sim/fluid.py), so the two are comparable. Solver settings follow webgpu/fluid.js PBF_DEFAULTS (4 substeps x 6
iterations, under-relaxation 0.8, artificial pressure, XSPH 0.02). Scenario terms: boxes and capsules (moving ones get a
pose per substep; projection gives the particles the wall's normal velocity), per-particle materials (mass-weighted
projection for buoyancy; implicit viscosity with no-slip walls, pbf.cu k_viscous, honey by kinematic viscosity; no
artificial pressure, see __init__). Between frames the state buffers x, v (cell order; perm maps slots to original
indices) may be edited in place: pokes, drain recycling, the bodies coupler (pv is a scratch sink).

Neighbours and boundaries follow the audit of the WebGPU solver (webgpu/PBF_AUDIT.md sections 1-2): lists with a skin
(radius and cells h + skin), a re-sort of the current iterate before some iterations ("rebuild"), no silent truncation
over maxn (a cell scan instead; neighbour_stats()), and a projection that pushes out of every obstacle, clamps to the
tank and repeats while pushes were needed, leaving an obstacle through a face inside the tank. Obstacle poses come from
the caller per substep (set_obstacles), so there is no device clock to drift; at most MAXOBS obstacles (a ValueError).
"""

import ctypes
import math
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))

from fluid import GRAVITY, KERNEL_RADIUS, MATERIALS, WALL_FILL, lattice_rest_density, obstacle_rows  # noqa: E402
from engine import ARCH  # noqa: E402
from runtime import Module, compile_ptx  # noqa: E402

MAXN = 64            # ELL neighbour slots (rest lattice: 20 within h, 36 within h + 1 spacing); more spill to a
                     # cell scan (pbf.cu for_neighbours)
MAXOBS = 16          # pbf.cu MAXOBS
NMAT = 4             # pbf.cu NMAT
HZ = 60
DEFAULTS = {
    "substeps": 4, "iterations": 6,
    "omega": 0.8,          # under-relaxation of the Jacobi position update
    "relaxation": 0.01,    # eps as a fraction of an interior particle's sum |grad C|^2
    "scorr": 0.1, "scorr_dq": 0.2,   # artificial pressure: k in units of an interior lambda per unit C, dq / h
    "xsph": 0.02,
    "max_move": 0.5,       # per-iteration move cap, spacings
    "max_speed": 10.0,     # m/s
    # kinematic viscosity (m^2/s) by material name, in place of sim/fluid.py MATERIALS' pair rate: the rate (40/s for
    # honey) gives a kinematic viscosity that shrinks with the spacing squared (~0.001 m^2/s at 5K particles), so honey
    # raced water; a kinematic value keeps honey honey at every particle count
    "kinematic_viscosity": {"honey": 0.05},
    "viscosity_iterations": 8,   # Jacobi sweeps of the implicit viscosity per substep (even: the last lands in v)
    # neighbour list (webgpu/PBF_AUDIT.md section 1): radius and cell size h + skin spacings, built on x* each substep;
    # rebuild "mid" re-sorts the current iterate and rebuilds the list before iteration I // 2, "every" before every
    # iteration after the first (exact), "none" keeps the substep's list
    # skin 1.0 with no rebuild: the cheapest setting under 0.3 % missing pairs at 10K (dam break 0.015 %, U-tube
    # 0.11 %; skin 0.5 misses 1.5 % on the U-tube, 0.5 % with "mid")
    "skin": 1.0,
    "rebuild": "none",
}
REBUILDS = ("none", "mid", "every")

_PTRS = ("x v vs tx p0 p1 pst perm tperm mat tmat cellof rank count gstart gbsum nbcnt nb ncell nbstat lambda comp spray "
         "fillv fgrad obs").split()


class _Params(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_int) for n in "n maxn gnx gny nobs use_mat use_visc pad0".split()]
        + [(n, ctypes.c_float) for n in ("gcell dt inv_dt grav h inv_h hsq wC gradC inv_rho0 eps omega tank_w wall_r "
                                         "max_move max_speed xsph scorr_k inv_shape_dq spacing list_sq").split()]
        + [("wf", ctypes.c_float * 8), ("mat_w", ctypes.c_float * NMAT), ("mat_visc", ctypes.c_float * NMAT)]
        + [(n, ctypes.c_uint64) for n in _PTRS]
    )


def _shape(q):
    return max(1 - q, 0.0) ** 4 * (1 + 4 * q)


class PBFEngine:
    def __init__(self, scene, *, device="cuda", hz=HZ, maxn=MAXN, **options):
        self.scene = scene
        material = scene.particle_materials()
        # artificial pressure is a pair repulsion: it gives the packing a small shear strength that holds a light layer
        # under a heavy one (oil under water never overturns), so mixed-material scenes run without it
        self.opts = {**DEFAULTS, **({"scorr": 0.0} if material is not None else {}), **options}
        self.device = torch.device(device)
        self.module = Module(compile_ptx((HERE / "pbf.cu").read_text(), {}, ARCH))
        self.substeps = int(self.opts["substeps"])
        self.iterations = int(self.opts["iterations"])
        self.viscosity_iterations = 2 * max(1, int(self.opts["viscosity_iterations"]) // 2)
        self.rebuild = self.opts["rebuild"]
        if self.rebuild not in REBUILDS:
            raise ValueError(f"PBF engine: rebuild must be one of {REBUILDS}, got {self.rebuild!r}")
        s, tw = scene.spacing, scene.tank_width
        self.h = h = KERNEL_RADIUS * s
        self.rho0 = lattice_rest_density(s, h)
        x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
        self.n = n = len(x0)
        self.maxn = maxn
        self.nobs = len(scene.obstacles)
        if self.nobs > MAXOBS:
            raise ValueError(f"PBF engine supports at most {MAXOBS} obstacles, scene has {self.nobs}")
        self.material = None if material is None else material.to(self.device, torch.int32)
        height = 3.0 * max(tw, max(b[1] + b[3] for b in scene.blocks))
        self.list_radius = h + float(self.opts["skin"]) * s
        self.gcell = self.list_radius * 1.0001
        self.gnx = int(math.floor(tw / self.gcell)) + 4
        self.gny = int(math.ceil(height / self.gcell)) + 3
        self.cells = self.gnx * self.gny
        self.scan_blocks = (self.cells + 4095) // 4096
        assert self.scan_blocks <= 4096
        f32 = dict(device=self.device, dtype=torch.float32)
        i32 = dict(device=self.device, dtype=torch.int32)
        b = self.buffers = {}
        for name in "x v vs vt tx p0 p1 pst pv fgrad".split():
            b[name] = torch.zeros((n, 2), **f32)
        for name in "perm tperm mat tmat cellof rank nbcnt ncell".split():
            b[name] = torch.zeros(n, **i32)
        for name in "lambda comp spray fillv".split():
            b[name] = torch.zeros(n, **f32)
        b["count"] = torch.zeros(self.cells, **i32)
        b["gstart"] = torch.zeros(self.cells, **i32)
        b["gbsum"] = torch.zeros(4096, **i32)
        b["nb"] = torch.zeros(maxn * n, **i32)
        b["nbstat"] = torch.zeros(2, **i32)
        b["obs"] = torch.zeros((self.substeps, MAXOBS, 8), **f32)

        # solver constants (webgpu/fluid.js PBFEngine.setSolver)
        o = self.opts
        dt = 1.0 / (hz * self.substeps)
        wC, gradC = 7.0 / (math.pi * h * h), -140.0 / (math.pi * h ** 4)
        reach = math.ceil(h / s) + 1
        norm2 = 0.0     # sum |grad_j C_i|^2 of an interior particle of the rest lattice
        for a in range(-reach, reach + 1):
            for c in range(-reach, reach + 1):
                r = math.hypot(a * s, c * s)
                if 0 < r < h:
                    norm2 += (gradC * (1 - r / h) ** 3 * r / self.rho0) ** 2
        # pair rate nu = kinematic viscosity / (lattice second moment sum_j s_ij r_ij^2 / 4) (the Laplacian of the
        # relaxation dv_i = dt nu sum_j s_ij (v_j - v_i) on the rest lattice)
        moment = sum(_shape(math.hypot(a, c) * s / h) * (a * a + c * c) * s * s / 4
                     for a in range(-reach, reach + 1) for c in range(-reach, reach + 1) if 0 < math.hypot(a, c) * s < h)
        kinematic = o["kinematic_viscosity"]
        material_visc = [kinematic[m[0]] / moment if m[0] in kinematic else scene.viscosity if m[2] is None else m[2]
                         for m in MATERIALS]
        p = _Params()
        p.n, p.maxn, p.gnx, p.gny, p.nobs = n, maxn, self.gnx, self.gny, self.nobs
        p.use_mat = int(self.material is not None)
        present = [material_visc[m] for m in material.unique().tolist()] if material is not None else [scene.viscosity]
        p.use_visc = int(max(present) > 0)   # a material that is in the scene has a viscosity
        p.gcell, p.dt, p.inv_dt, p.grav = self.gcell, dt, 1.0 / dt, GRAVITY
        p.h, p.inv_h, p.hsq, p.wC = h, 1.0 / h, float(torch.tensor(h, dtype=torch.float32).square()), wC
        p.gradC, p.inv_rho0, p.eps, p.omega = gradC, 1.0 / self.rho0, o["relaxation"] * norm2, o["omega"]
        p.tank_w, p.wall_r, p.max_move, p.max_speed = tw, 0.5 * s, o["max_move"] * s, o["max_speed"]
        p.xsph, p.scorr_k, p.inv_shape_dq, p.spacing = o["xsph"], o["scorr"] / norm2, 1.0 / _shape(o["scorr_dq"]), s
        p.list_sq = self.list_radius ** 2
        for k, c in enumerate(WALL_FILL):
            p.wf[k] = c
        for m, (_, mass, _) in enumerate(MATERIALS):
            p.mat_w[m], p.mat_visc[m] = 1.0 / mass, material_visc[m]
        if self.material is None:
            p.mat_visc[0] = scene.viscosity
        for name in _PTRS:
            setattr(p, name, b[name].data_ptr())
        self.params = p
        self.module.set_global("P", p)
        self.graph = None
        if self.nobs:
            self.set_obstacles([obstacle_rows(scene.obstacles)] * self.substeps)
        self.load_state(x0, v0)

    # ------------------------------------------------------------------ state

    def load_state(self, x, v):
        """Positions and velocities (N, 2) in the original particle order."""
        b = self.buffers
        b["x"].copy_(x)
        b["v"].copy_(v)
        b["pv"].copy_(v)
        b["perm"].copy_(torch.arange(self.n, device=self.device, dtype=torch.int32))
        if self.material is not None:
            b["mat"].copy_(self.material)
        b["nbcnt"].zero_()
        b["spray"].zero_()
        b["comp"].zero_()

    def set_obstacles(self, rows_per_substep):
        """Obstacle rows (nobs, 6) (fluid.obstacle_rows) at the end of each substep of the next frame (a list of
        `substeps` row tensors), as kernel rows: box (0, cx, cy, hx, hy, cos, sin, 0), capsule (1, ax, ay, bx - ax,
        by - ay, r, 1 / |b - a|^2, 0)."""
        out = torch.zeros(self.substeps, MAXOBS, 8, dtype=torch.float64)
        for k, rows in enumerate(rows_per_substep):
            rows = torch.as_tensor(rows, dtype=torch.float64).reshape(-1, 6)
            if len(rows) != self.nobs:
                raise ValueError(f"set_obstacles: {len(rows)} rows, engine built for {self.nobs}")
            for o, (kind, a, b_, c, d, e) in enumerate(rows.tolist()):
                if kind == 0:
                    out[k, o] = torch.tensor([0, a, b_, c, d, math.cos(e), math.sin(e), 0])
                else:
                    bx, by = c - a, d - b_
                    out[k, o] = torch.tensor([1, a, b_, bx, by, e, 1.0 / max(bx * bx + by * by, 1e-30), 0])
        self.buffers["obs"].copy_(out.float())

    def _original_order(self, t):
        out = torch.empty_like(t)
        out[self.buffers["perm"].long()] = t
        return out

    def positions(self):
        return self._original_order(self.buffers["x"])

    def velocities(self):
        return self._original_order(self.buffers["v"])

    def compression(self):
        """max(C, 0) at the last constraint iteration, original order."""
        return self._original_order(self.buffers["comp"])

    def spray(self):
        """1 where a particle has fewer than 2 neighbours within 1.5 spacings, original order."""
        return self._original_order(self.buffers["spray"])

    def neighbour_stats(self):
        """(largest neighbour list, particle list builds over maxn) of the last frame; over maxn is not truncation
        (those particles scan their cells)."""
        most, over = self.buffers["nbstat"].tolist()
        return most, over

    def state(self):
        return {"x": self.positions(), "v": self.velocities(), "previous_v": self.velocities()}

    # ------------------------------------------------------------------ frame

    def _blocks(self, count, threads=256):
        return (count + threads - 1) // threads

    def _sort(self, launch, pos):
        """Exclusive scan of the cell counts, `launch` (the scatter), neighbour lists of pos."""
        m, b = self.module, self.buffers
        m.launch("k_scan_blocks", self.scan_blocks, 1024, b["count"], b["gstart"], b["gbsum"], self.cells)
        m.launch("k_scan_top", 1, 1024, b["gbsum"], self.scan_blocks)
        launch()
        m.launch("k_neighbours", self._blocks(self.n), 256, pos)

    def _rebuild_before(self, iteration):
        if self.rebuild == "every":
            return iteration > 0
        return self.rebuild == "mid" and iteration == self.iterations // 2

    def step_eager(self):
        m, b, nb = self.module, self.buffers, self._blocks(self.n)
        m.memset32(b["nbstat"])
        for sub in range(self.substeps):
            m.memset32(b["count"])
            m.launch("k_predict", nb, 256, sub)
            self._sort(lambda: m.launch("k_scatter", nb, 256), b["p0"])
            cur, other = b["p0"], b["p1"]
            for it in range(self.iterations):
                if self._rebuild_before(it):   # re-sort the current iterate: slots move, so every slot array follows
                    m.memset32(b["count"])
                    m.launch("k_recount", nb, 256, cur)
                    self._sort(lambda: (m.launch("k_rescatter", nb, 256, cur), m.launch("k_unscratch", nb, 256, cur)),
                               cur)
                m.launch("k_lambda", nb, 256, cur, sub)
                m.launch("k_delta", nb, 256, cur, other, sub)
                cur, other = other, cur
            m.launch("k_velocity", nb, 256, cur)
            m.launch("k_xsph", nb, 256)                       # v -> vs (base)
            if self.params.use_visc:                          # Jacobi sweeps vs -> vt -> v -> vt -> v ...
                src = b["vs"]
                for k in range(self.viscosity_iterations):
                    dst = b["vt"] if k % 2 == 0 else b["v"]
                    m.launch("k_viscous", nb, 256, src, dst)
                    src = dst
            else:
                m.launch("k_commit_v", nb, 256)
        m.launch("k_spray", nb, 256)

    def capture(self):
        """Warm up and capture one frame as a CUDA graph (the state is restored after the warm-up)."""
        snapshot = {k: t.clone() for k, t in self.buffers.items()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.step_eager()
        torch.cuda.current_stream().wait_stream(stream)
        for k, t in snapshot.items():
            self.buffers[k].copy_(t)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.step_eager()
        self.graph = graph

    def step(self):
        """One 60 Hz frame (captured on first use)."""
        if self.graph is None:
            self.capture()
        self.graph.replay()
