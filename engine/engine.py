"""FluidEngine: the learned NeDO time step for one scene, as hand-written CUDA kernels (kernels.cu).

Usage:
    engine = FluidEngine(checkpoint_state, scene)            # scene: sim.fluid.Scene
    engine.load_state(x, v, previous_v)                      # optional (defaults to scene.initial_state)
    engine.step(iterations)                                  # one time step (CUDA graph after the first call)
    x = engine.positions()                                   # (N, 2) in the original particle order

Numerics follow sim/solver.py learned_step (inference path) with these documented differences:
- neighbours are rebuilt exactly (r < h) every iteration from a cell grid instead of a Verlet list;
- the GNN runs with fp16 activations / tensor-core mma (fp32 accumulation); physics is fp32;
- viscosity pairs are all pairs within h at the step start (the reference also needs them in its Verlet list);
- augmented-Lagrangian pressure is not supported (off by default in the reference);
- coarse-cell rows are clamped at one common height >= `max_height` (default 3x the scene size), the same for every
  level, instead of the reference's 4093 cells; particles above it share the top row of cells;
- coarse level L >= 1 pools its nested child cells of level L - 1 (size-weighted means + deltas), and the post block
  adds one precomputed sum of all levels' deltas: the same sums as the reference in a different fp32 order.

Scenario terms (sim/fluid.py, sim/scenarios.py), taken from the scene and off for plain scenes: up to MAXOBS obstacles
(boxes, capsules; `set_obstacles` moves them between steps, same count), per-particle materials (mass, viscosity) and
cross-material repulsion. Drain -> inlet recycling edits the state buffers between steps (scenarios.Recycler).

Supported network shapes (`supports(config)`): depth 1, weighted, 1 to 4 coarse levels whose factors are nested
(each a power-of-two multiple >= 2 of the previous one, e.g. 4,16 / 4,16,64 / 4,16,64,256 / 8,32), coarse_rounds 1 or 2,
width a multiple of 16 from 16 to 128. Round-5 options (sim/optimizer.py LearnedOptimizer): force_features "basic" / "full"
(kernels.cu k_force, k_force_nodes and the coarse force_in), residual_gate with or without gate_neighborhood, and
reset_history; not the preconditioned head.
"""

import ctypes
import math
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))

from fluid import GRAVITY, MATERIALS, MAX_MOVE, WALL_FILL, Params as SimParams, obstacle_rows  # noqa: E402
from optimizer import NODE_FORCE_FEATURES  # noqa: E402
from runtime import Module, compile_ptx  # noqa: E402

WIDTH = 96          # default width (the locked shape before multi-level support)
MAXL, MAXR = 4, 2   # coarse levels, MeanGraphBlocks per level (kernels.cu)
MAXB = 2 + MAXL * MAXR
MAXN = 64          # ELL neighbour slots per particle (rest lattice has 20 neighbours within h)
MAXOBS = 32        # obstacles (scenarios)
NMAT = 4           # materials (kernels.cu NMAT)
TILE_THREADS = 128      # GNN tile kernels: CTAs of 4 warps
MAX_TILE_CTAS = 48 * 8   # grid-stride cap (48 SMs)
FINE_SPLIT_BELOW = 5000   # particles below which the fine GNN kernels use 4 warps per tile (measured crossover 1.8K-10K)
ARCH = "compute_121"

# Params pointer fields in kernels.cu order: plain names, or (name, True) for a per-level array [MAXL]
_PTR_FIELDS = (
    "x v pv cand xt lg lu g dir tx tv tpv tlg tlu perm tperm pres obs mat tmat "
    "gcount gstart gbsum gcellof grank gsorted gpos nbcnt nb nbw vnbcnt vnb vnbw "
    "cmap* ckey* ccount* cprev* cof* crank* csize cstart cbsum cmem cnum* cmean* cx* cdelta* dtot cy* y0 h2 y4 red "
    "e1b e2b onw onb d1b d2w d2b s1w s1b s2w s2b backb* e1W e1Wlo e2W d1W backW*"
).split()
_BLOCK_FIELDS = "n1g n1b n2g n2b pb b1 b2 Wp W1 W2".split()


class _Params(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_int) for n in ("n", "maxn", "gnx", "gny", "nlev", "rounds")]
        + [(n, ctypes.c_int * MAXL) for n in ("cnx", "cny", "cmax", "coff", "cratio")]
        + [("gcell", ctypes.c_float), ("ccell", ctypes.c_float * MAXL)]
        + [(n, ctypes.c_float) for n in ("dt inv_dt inv_dt2 h inv_h hsq wC gradC inv_rho0 k kw visc tank_w wall_r "
                                         "limit max_log grav_dt2 inv_n").split()]
        + [("wf", ctypes.c_float * 8), ("use_visc", ctypes.c_int)]
        + [("nobs", ctypes.c_int), ("use_mat", ctypes.c_int), ("mat_mass", ctypes.c_float * NMAT),
           ("mat_visc", ctypes.c_float * NMAT), ("imm", ctypes.c_float)]
        + [(n.rstrip("*"), ctypes.c_uint64 * MAXL if n.endswith("*") else ctypes.c_uint64) for n in _PTR_FIELDS]
        + [(f"blk{b}_{n}", ctypes.c_uint64) for b in range(MAXB) for n in _BLOCK_FIELDS]
        + [(n, ctypes.c_int) for n in ("force", "nfeat", "gate", "gate_nb")]
        + [(n, ctypes.c_float) for n in ("gate_c", "gate_eps", "spacing", "occupancy")]
        + [("lg_groups", ctypes.c_float * 3)]
        + [(n, ctypes.c_uint64 * MAXL if n in ("cforce", "fiW", "fib") else ctypes.c_uint64)
           for n in ("feat", "cforce", "gq2", "fiW", "fib")]
    )


def network_shape(config, state_dict=None):
    """(width, level factors, coarse rounds) of a checkpoint; ValueError if the engine cannot run it.
    config None: the shape before multi-level support (width 96, levels 4,16, 1 round), width and level count
    checked against the state dict when given."""
    config = dict(config or {"width": WIDTH, "depth": 1, "weighted": True, "level_factors": [4.0, 16.0],
                             "coarse_rounds": 1})
    width, factors, rounds = int(config["width"]), [float(f) for f in config["level_factors"]], int(config["coarse_rounds"])
    problems = []
    if config.get("depth") != 1: problems.append("depth must be 1")
    if not config.get("weighted"): problems.append("weighted graph required")
    if width % 16 or not 16 <= width <= 128: problems.append("width must be a multiple of 16 in 16..128")
    if not 1 <= len(factors) <= MAXL: problems.append(f"1..{MAXL} coarse levels")
    if rounds not in range(1, MAXR + 1): problems.append(f"coarse_rounds 1..{MAXR}")
    for a, b in zip(factors, factors[1:]):     # power-of-two ratios: cell_L = ratio * cell_{L-1} exactly in fp32
        r = b / a
        if r != round(r) or r < 2 or int(r) & (int(r) - 1): problems.append(f"level factors not nested ({a} -> {b})")
    if state_dict is not None and not problems:
        if state_dict["input_encoder.0.weight"].shape[0] != width: problems.append("width != state dict")
        if f"levels.{len(factors) - 1}.back.weight" not in state_dict or f"levels.{len(factors)}.back.weight" in state_dict:
            problems.append("level count != state dict")
        if f"levels.0.blocks.{rounds - 1}.norm1.weight" not in state_dict: problems.append("rounds != state dict")
    force, gate, _, _ = engine_options(config)
    if config.get("preconditioned"): problems.append("preconditioned head not supported")
    if force not in ("", "basic", "full"): problems.append(f"force_features {force!r}")
    elif state_dict is not None and not problems:
        inputs = 6 + (NODE_FORCE_FEATURES[force] + 2 * len(factors) if force else 0)
        if state_dict["input_encoder.0.weight"].shape[1] != inputs: problems.append("encoder inputs != state dict")
        if bool(force) != ("levels.0.force_in.weight" in state_dict): problems.append("force_in != state dict")
    if gate < 0: problems.append("residual_gate < 0")
    if problems:
        raise ValueError(f"engine cannot run network shape {config}: " + "; ".join(problems))
    return width, factors, rounds


def engine_options(config):
    """(force_features "" / "basic" / "full", residual gate constant (0 = off), gate_neighborhood, reset_history): the
    options a FluidEngine is built with (load_weights keeps them; another set needs a new engine)."""
    config = config or {}
    force = config.get("force_features") or ""
    return ("full" if force is True else force, float(config.get("residual_gate") or 0.0),
            bool(config.get("gate_neighborhood")), bool(config.get("reset_history")))


def supports(config):
    """True if FluidEngine runs checkpoints of this config (see network_shape)."""
    try:
        network_shape(config)
        return True
    except (ValueError, KeyError, TypeError):
        return False


def pack_fragments(weight: torch.Tensor) -> torch.Tensor:
    """Linear weight (out, in) -> fp16 mma.m16n8k16 B fragments, [out/8][in/16][32 lanes][4 halves]."""
    n, k = weight.shape
    w = weight.detach().float().reshape(n // 8, 8, k // 16, 2, 4, 2)      # nt, g, ks, hi, t, lo
    return w.permute(0, 2, 1, 4, 3, 5).contiguous().half().flatten()


def _source():
    return (HERE / "kernels.cu").read_text()


class FluidEngine:
    def __init__(self, state_dict, scene, *, config=None, device="cuda", max_height=None, maxn=MAXN, defines=None):
        self.width, self.level_factors, self.rounds = width, factors, rounds = network_shape(config, state_dict)
        self.nlev = nlev = len(factors)
        self.initial_scale = (config or {}).get("initial_scale", 1e-4)
        self.options = engine_options(config)
        self.force, self.gate, self.gate_nb, self.reset_history = self.options
        self.nfeat = NODE_FORCE_FEATURES[self.force] if self.force else 0
        self.inputs = 6 + (self.nfeat + 2 * nlev if self.force else 0)
        eks = (self.inputs + 15) // 16
        self.scene = scene
        self.device = torch.device(device)
        self.module = Module(compile_ptx(_source(), {**(defines or {}), "WIDTH": width, "EKS": eks}, ARCH))
        sp = SimParams.from_scene(scene)
        self.sim_params = sp
        x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
        self.n = n = len(x0)
        self.maxn = maxn
        # warps per 16-row GNN tile: 4 (2 if width / 8 is not a multiple of 4; layers split across warps, short chains)
        # while tiles are scarce, 1 (no CTA syncs) beyond; settable before the first step
        split = 4 if (width // 8) % 4 == 0 else 2
        self.tile_warps = {"fine": split if n < FINE_SPLIT_BELOW else 1, "coarse": split}
        f32 = dict(device=self.device, dtype=torch.float32)
        i32 = dict(device=self.device, dtype=torch.int32)
        f16 = dict(device=self.device, dtype=torch.float16)
        self.buffers = {}

        def buf(name, shape, kind=f32):
            t = torch.zeros(shape, **kind)
            self.buffers[name] = t
            return t

        for name in "x v pv cand xt lg lu g dir tx tv tpv tlg tlu gpos".split():
            buf(name, (n, 2))
        buf("perm", (n,), i32)
        buf("tperm", (n,), i32)
        buf("pres", (n,))
        # fine grid: cells >= h, rows clamped at max_height
        height = max_height or 3.0 * max(scene.tank_width, max(b[1] + b[3] for b in scene.blocks))
        self.gcell = sp.h * 1.0001
        nxi = int(math.floor(scene.tank_width / self.gcell)) + 2
        nyi = int(math.ceil(height / self.gcell)) + 1
        self.gnx, self.gny = nxi + 2, nyi + 2
        self.cells = self.gnx * self.gny
        self.scan_blocks = (self.cells + 4095) // 4096
        assert self.scan_blocks <= 4096
        buf("gcount", (self.cells,), i32)
        buf("gstart", (self.cells,), i32)
        buf("gbsum", (4096,), i32)
        for name in ("gcellof", "grank", "gsorted", "nbcnt", "vnbcnt"):
            buf(name, (n,), i32)
        buf("nb", (n, maxn), i32)
        buf("nbw", (n, maxn))
        # scenario terms: obstacles, materials (scene.particle_materials order = original particle order)
        self.nobs = len(scene.obstacles)
        if self.nobs > MAXOBS:
            raise ValueError(f"engine supports at most {MAXOBS} obstacles, scene has {self.nobs}")
        if self.nobs:
            buf("obs", (MAXOBS, 8))
            self.set_obstacles(obstacle_rows(scene.obstacles))
        material = scene.particle_materials()
        self.material = None if material is None else material.to(self.device, torch.int32)
        if self.material is not None:
            buf("mat", (n,), i32)
            buf("tmat", (n,), i32)
        material_visc = [scene.viscosity if m[2] is None else m[2] for m in MATERIALS]
        use_visc = scene.viscosity > 0 or (self.material is not None and max(material_visc) > 0)
        buf("vnb", (n, maxn) if use_visc else (1,), i32)
        buf("vnbw", (n, maxn) if use_visc else (1,))
        # coarse levels: cell = factor * spacing in fp32 like the reference; nested grids (cell_L an exact multiple
        # of cell_{L-1}, rows of every level clamped at the same height >= max_height: the coarsest level's rows)
        cells = [float(torch.tensor(f, dtype=torch.float32) * torch.tensor(sp.spacing, dtype=torch.float32))
                 for f in factors]
        ratios = [1] + [round(b / a) for a, b in zip(factors, factors[1:])]
        for L in range(1, nlev):
            if cells[L] != ratios[L] * cells[L - 1]:
                raise ValueError(f"level cells not nested in fp32: {cells[L - 1]} x {ratios[L]} != {cells[L]}")
        top_rows = int(math.ceil(height / cells[-1])) + 1
        self.ccell, self.cnx, self.cny, self.cmax, self.coff = cells, [], [], [], []
        offset = 0
        for L in range(nlev):
            cols = int(math.floor(scene.tank_width / cells[L])) + 2      # x is clamped to the tank: no column clamp
            rows = top_rows * math.prod(ratios[L + 1:])
            cnx, cny = cols + 2, rows + 2
            cmax = min(n, cols * rows)                                     # cells that can exist at once
            self.cnx.append(cnx)
            self.cny.append(cny)
            self.cmax.append(cmax)
            self.coff.append(offset)
            offset += cmax
            items = n if L == 0 else self.cmax[L - 1]                      # particles / child cells
            buf(f"cmap{L}", (cnx * cny,), i32).fill_(-1)
            buf(f"ckey{L}", (cmax,), i32)
            buf(f"ccount{L}", (1,), i32)
            buf(f"cprev{L}", (1,), i32)
            buf(f"cof{L}", (items,), i32)
            buf(f"crank{L}", (items,), i32)
            buf(f"cnum{L}", (cmax,))
            buf(f"cmean{L}", (cmax, width))
            if rounds > 1 or self.force:
                buf(f"cx{L}", (cmax, width))
            if self.force:
                buf(f"cforce{L}", (cmax, 16))       # kernels.cu CFS
            buf(f"cdelta{L}", (cmax, width))
            buf(f"cy{L}", (rounds, cmax, width), f16)
        self.ctotal = offset
        if nlev > 1:
            buf("dtot", (self.cmax[0], width))
        for name in ("csize", "cstart"):
            buf(name, (self.ctotal,), i32)
        buf("cmem", (n + sum(self.cmax[:-1]),), i32)
        buf("cbsum", (4096,), i32)
        self.cscan_blocks = (self.ctotal + 4095) // 4096
        assert self.cscan_blocks <= 4096
        for name in ("y0", "h2", "y4"):
            buf(name, (n, width), f16)
        buf("red", (max(128, 8 + width),))
        if self.force:
            buf("feat", (n, 16 * eks))
        if self.force or self.gate:
            buf("gq2", (n,))
        self._load_weights(state_dict)

        p = _Params()
        p.n, p.maxn, p.gnx, p.gny, p.nlev, p.rounds = n, maxn, self.gnx, self.gny, nlev, rounds
        for L in range(nlev):
            p.cnx[L], p.cny[L], p.cmax[L], p.coff[L], p.cratio[L] = (self.cnx[L], self.cny[L], self.cmax[L],
                                                                      self.coff[L], ratios[L])
            p.ccell[L] = self.ccell[L]
        p.gcell = self.gcell
        dt, h = sp.dt, sp.h
        p.dt, p.inv_dt, p.inv_dt2 = dt, 1.0 / dt, 1.0 / (dt * dt)
        p.h, p.inv_h, p.hsq = h, 1.0 / h, float(torch.tensor(h, dtype=torch.float32).square())
        p.wC = 7.0 / (math.pi * h * h)
        p.gradC = -140.0 / (math.pi * h ** 4)
        p.inv_rho0 = 1.0 / sp.rho0
        p.k, p.kw = sp.k, sp.kw
        p.visc = sp.viscosity / dt
        p.tank_w = sp.tank_width
        p.wall_r = 0.5 * sp.spacing
        p.limit = MAX_MOVE * sp.spacing
        p.max_log = math.log(MAX_MOVE * sp.spacing)
        p.grav_dt2 = GRAVITY * dt * dt
        p.inv_n = 1.0 / n
        for i, c in enumerate(WALL_FILL):
            p.wf[i] = c
        p.use_visc = int(use_visc)
        p.nobs = self.nobs
        p.use_mat = int(self.material is not None)
        for m, (_, mass, _) in enumerate(MATERIALS):
            p.mat_mass[m], p.mat_visc[m] = mass, material_visc[m] / dt
        p.imm = sp.immiscibility * sp.k if self.material is not None else 0.0
        p.force, p.nfeat = {"": 0, "basic": 1, "full": 2}[self.force], self.nfeat
        p.gate, p.gate_nb, p.gate_c = int(bool(self.gate)), int(self.gate_nb), self.gate
        p.gate_eps, p.spacing = 1e-6 * sp.spacing, sp.spacing
        p.occupancy = math.pi * (sp.h / sp.spacing) ** 2 - 1.0
        for g, value in enumerate((GRAVITY * dt * dt / sp.spacing, sp.k * dt * dt / sp.spacing ** 2, sp.kw * dt * dt)):
            p.lg_groups[g] = math.log10(value)
        def ptr(name):
            t = self.buffers.get(name, self.weights.get(name))
            return 0 if t is None else t.data_ptr()

        for field in _PTR_FIELDS:
            if field.endswith("*"):
                name = field[:-1]
                for L in range(nlev):
                    getattr(p, name)[L] = ptr(f"{name}{L}")
            else:
                setattr(p, field, ptr(field))
        if nlev == 1:
            p.dtot = ptr("cdelta0")
        p.feat, p.gq2 = ptr("feat"), ptr("gq2")
        for L in range(nlev):
            p.cforce[L], p.fiW[L], p.fib[L] = ptr(f"cforce{L}"), ptr(f"fiW{L}"), ptr(f"fib{L}")
        for b in range(self.blocks):
            for name in _BLOCK_FIELDS:
                setattr(p, f"blk{b}_{name}", self.weights[f"blk{b}_{name}"].data_ptr())
        self.params = p
        self.module.set_global("P", p)
        self.use_visc = use_visc
        self.graphs = {}
        self.load_state(x0, v0, v0.clone())

    # ------------------------------------------------------------------ weights

    def _load_weights(self, sd):
        dev, width = self.device, self.width
        w = {}

        def f(name):
            return sd[name].detach().to(dev, torch.float32).contiguous()

        def frag(name):
            return pack_fragments(sd[name].to(dev))

        # first layer (6 base + force-feature inputs) -> width on tensor cores: K padded to a multiple of 16, weight
        # split into fp16 hi + lo parts
        e1 = torch.zeros(width, (self.inputs + 15) // 16 * 16, device=dev)
        e1[:, :self.inputs] = f("input_encoder.0.weight")
        e1_lo = e1 - e1.half().float()
        w["e1W"], w["e1Wlo"], w["e1b"] = pack_fragments(e1), pack_fragments(e1_lo), f("input_encoder.0.bias")
        w["e2W"], w["e2b"] = frag("input_encoder.2.weight"), f("input_encoder.2.bias")
        w["onw"], w["onb"] = f("output_norm.weight"), f("output_norm.bias")
        w["d1W"], w["d1b"] = frag("direction_head.0.weight"), f("direction_head.0.bias")
        w["d2w"], w["d2b"] = f("direction_head.2.weight"), f("direction_head.2.bias")
        w["s1w"], w["s1b"] = f("scale_head.0.weight"), f("scale_head.0.bias")
        w["s2w"], w["s2b"] = f("scale_head.2.weight"), f("scale_head.2.bias")
        for L in range(self.nlev):
            w[f"backW{L}"], w[f"backb{L}"] = frag(f"levels.{L}.back.weight"), f(f"levels.{L}.back.bias")
            if self.force:
                w[f"fiW{L}"], w[f"fib{L}"] = f(f"levels.{L}.force_in.weight"), f(f"levels.{L}.force_in.bias")
        # block order of kernels.cu Params.blk: fine, level L round r at 1 + L * rounds + r, post
        prefixes = (["blocks.0."] + [f"levels.{L}.blocks.{r}." for L in range(self.nlev) for r in range(self.rounds)]
                    + ["post."])
        self.blocks = len(prefixes)
        for b, pre in enumerate(prefixes):
            w[f"blk{b}_n1g"], w[f"blk{b}_n1b"] = f(pre + "norm1.weight"), f(pre + "norm1.bias")
            w[f"blk{b}_n2g"], w[f"blk{b}_n2b"] = f(pre + "norm2.weight"), f(pre + "norm2.bias")
            w[f"blk{b}_Wp"], w[f"blk{b}_pb"] = frag(pre + "projection.weight"), f(pre + "projection.bias")
            w[f"blk{b}_W1"], w[f"blk{b}_b1"] = frag(pre + "mlp.0.weight"), f(pre + "mlp.0.bias")
            w[f"blk{b}_W2"], w[f"blk{b}_b2"] = frag(pre + "mlp.2.weight"), f(pre + "mlp.2.bias")
        self.weights = w

    def load_weights(self, state_dict):
        """Swap in another checkpoint of the same shape (same buffers, graphs stay valid)."""
        old = self.weights
        self._load_weights(state_dict)
        if (f"levels.{self.nlev}.back.weight" in state_dict or f"levels.0.blocks.{self.rounds}.norm1.weight" in state_dict
                or any(old[k].shape != t.shape for k, t in self.weights.items())):
            self.weights = old
            raise ValueError("load_weights: checkpoint shape differs from the engine's (build a new FluidEngine)")
        for name, t in self.weights.items():
            old[name].copy_(t)
        self.weights = old

    # ------------------------------------------------------------------ state

    def load_state(self, x, v, previous_v, last_gradient=None, last_update=None, log_scale=None):
        """Set the state at the start of a time step (original particle order) and prepare the step."""
        b = self.buffers
        b["x"].copy_(x)
        b["v"].copy_(v)
        b["pv"].copy_(previous_v)
        b["lg"].copy_(last_gradient if last_gradient is not None else torch.zeros_like(b["lg"]))
        b["lu"].copy_(last_update if last_update is not None else torch.zeros_like(b["lu"]))
        b["perm"].copy_(torch.arange(self.n, device=self.device, dtype=torch.int32))
        if self.material is not None:
            b["mat"].copy_(self.material)
        ls = log_scale if log_scale is not None else torch.full((2,), math.log(self.initial_scale))
        b["red"].zero_()
        b["red"][2:4].copy_(ls)

    def set_obstacles(self, rows):
        """Obstacle poses for the next steps: rows (nobs, 6) [kind, a, b, c, d, e] (fluid.obstacle_rows). Kernel rows:
        box (0, cx, cy, hx, hy, cos, sin, 0), capsule (1, ax, ay, bx - ax, by - ay, r, 1 / |b - a|^2, 0)."""
        rows = torch.as_tensor(rows, dtype=torch.float64).reshape(-1, 6)
        if len(rows) != self.nobs:
            raise ValueError(f"set_obstacles: {len(rows)} rows, engine built for {self.nobs}")
        out = torch.zeros(MAXOBS, 8, dtype=torch.float64)
        for o, (kind, a, b, c, d, e) in enumerate(rows.tolist()):
            if kind == 0:
                out[o] = torch.tensor([0, a, b, c, d, math.cos(e), math.sin(e), 0])
            else:
                bx, by = c - a, d - b
                out[o] = torch.tensor([1, a, b, bx, by, e, 1.0 / max(bx * bx + by * by, 1e-30), 0])
        self.buffers["obs"].copy_(out.float())

    def _original_order(self, t):
        out = torch.empty_like(t)
        out[self.buffers["perm"].long()] = t
        return out

    def positions(self):
        return self._original_order(self.buffers["x"])

    def velocities(self):
        return self._original_order(self.buffers["v"])

    def state(self):
        """Full solver state in the original particle order (for hand-off to the reference)."""
        b = self.buffers
        return {"x": self.positions(), "v": self.velocities(), "previous_v": self._original_order(b["pv"]),
                "last_gradient": self._original_order(b["lg"]), "last_update": self._original_order(b["lu"]),
                "log_scale": b["red"][2:4].clone()}

    # ------------------------------------------------------------------ launches

    def _blocks(self, count, threads=256):
        return (count + threads - 1) // threads

    def _scan(self, count, start, bsum, length):
        blocks = (length + 4095) // 4096
        self.module.launch("k_scan_blocks", blocks, 1024, count, start, bsum, length)
        self.module.launch("k_scan_top", 1, 1024, bsum, blocks)

    def _sort(self, use_x):
        m, b = self.module, self.buffers
        m.memset32(b["gcount"])
        m.launch("k_cell_count", self._blocks(self.n), 256, use_x)
        self._scan(b["gcount"], b["gstart"], b["gbsum"], self.cells)
        m.launch("k_scatter", self._blocks(self.n), 256, use_x)

    def _members(self):
        b = self.buffers
        self._scan(b["csize"], b["cstart"], b["cbsum"], self.ctotal)
        self.module.launch("k_members", self._blocks(self.n), 256)

    def begin_step(self):
        m = self.module
        self._sort(1)
        m.launch("k_reorder_gather", self._blocks(self.n), 256)
        m.launch("k_prepare", self._blocks(self.n), 256, 1)
        if self.reset_history:   # network_update: previous gradient / update zeroed at a step's first iteration
            m.memset32(self.buffers["lg"])
            m.memset32(self.buffers["lu"])
        if self.use_visc:
            self._sort(1)
            m.launch("k_neighbours", self._blocks(self.n), 256, 1)

    def stage_list(self):
        """The launches of one learned iteration as (stage name, callable)."""
        m = self.module
        nb = self._blocks(self.n)
        T = TILE_THREADS
        fw, cw = self.tile_warps["fine"], self.tile_warps["coarse"]     # warps per 16-row tile (1 or 4)

        def grid(rows, warps):   # CTAs of a grid-stride tile kernel: 4 / warps tiles per CTA
            return max(1, min(((rows + 15) // 16 * warps + 3) // 4, MAX_TILE_CTAS))
        tiles = grid(self.n, fw)
        stages = [
            ("sort", lambda: self._sort(0)),
            ("neighbours", lambda: m.launch("k_neighbours", nb, 256, 0)),
            ("gradient", lambda: m.launch("k_force" if self.force or self.gate else "k_gradient", nb, 256)),
        ]
        if self.force:
            stages.append(("force_nodes", lambda: m.launch("k_force_nodes", nb, 256)))
        stages += [
            ("encode", lambda: m.launch(f"k_encode_{fw}", tiles, T)),
            ("members", self._members),
            ("block_fine", lambda: m.launch(f"k_block_fine_{fw}", tiles, T)),
        ]
        for L in range(self.nlev):
            cells = min(self.cmax[L], 1024)                 # coarse_pre: one CTA per cell, grid-stride
            ctiles = grid(self.cmax[L], cw)
            stages.append((f"coarse_pre{L}", lambda L=L, cells=cells: m.launch("k_coarse_pre", cells, 128, L)))
            for r in range(self.rounds):
                stages.append((f"coarse_block{L}" + (f"r{r}" if r else ""),
                               lambda L=L, r=r, ctiles=ctiles: m.launch(f"k_coarse_block_{cw}", ctiles, T, L, r)))
        if self.nlev > 1:
            sums = max(1, min(self._blocks(self.cmax[0] * self.width), 1024))
            stages.append(("delta_sum", lambda: m.launch("k_delta_sum", sums, 256)))
        stages += [
            ("post_pre", lambda: m.launch(f"k_post_pre_{fw}", tiles, T)),
            ("post_block", lambda: m.launch(f"k_post_block_{fw}", tiles, T)),
            ("scale", lambda: m.launch("k_scale", 1, 128)),
            ("apply", lambda: m.launch("k_apply", nb, 256)),
        ]
        return stages

    def iteration(self, stop_after=None):
        """One learned iteration. stop_after: name of a stage to stop after (debugging)."""
        for name, fn in self.stage_list():
            fn()
            if name == stop_after:
                return

    def finish_step(self):
        self.module.launch("k_finish", self._blocks(self.n), 256)

    def jacobi_iteration(self):
        """One classical Jacobi iteration on the same energy (sim/solver.py jacobi_iteration; relaxation kernels.cu
        JACOBI_ALPHA = sweep.JACOBI_ALPHA), e.g. as a finish after the learned iterations (sweep.make_stepper's jacobi count)."""
        m, nb = self.module, self._blocks(self.n)
        self._sort(0)
        m.launch("k_neighbours", nb, 256, 2)
        m.launch("k_gradient", nb, 256)
        m.launch("k_jacobi", nb, 256)
        m.launch("k_jacobi_commit", nb, 256)

    def step_eager(self, iterations, jacobi=0):
        self.begin_step()
        for _ in range(iterations):
            self.iteration()
        for _ in range(jacobi):
            self.jacobi_iteration()
        self.finish_step()

    def step(self, iterations, jacobi=0):
        """One time step of `iterations` learned + `jacobi` classical Jacobi iterations, replayed from a CUDA graph
        (captured on first use of this pair; `graphs` is keyed by iterations alone when jacobi is 0)."""
        key = iterations if not jacobi else (iterations, jacobi)
        graph = self.graphs.get(key)
        if graph is None:
            snapshot = {k: t.clone() for k, t in self.buffers.items()}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.step_eager(iterations, jacobi)  # warm-up (module JIT, lazy loading)
            torch.cuda.current_stream().wait_stream(stream)
            for k, t in snapshot.items():
                self.buffers[k].copy_(t)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.step_eager(iterations, jacobi)
            self.graphs[key] = graph
        graph.replay()

    def max_neighbours(self):
        return int(self.buffers["red"][6:7].view(torch.int32).item())
