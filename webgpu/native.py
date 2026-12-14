"""Native host for the WGSL engine (shaders/fluid.wgsl) through wgpu-py: Vulkan (preferred) or D3D12, headless.

Mirrors webgpu/fluid.js (the browser host) step for step: same WGSL, same buffer layout, same dispatch list.

Usage:
    eng = WgpuFluid("weights/v5-ms-20k.json", scene_for(10000, 60))     # scene: dict (see scene_for)
    eng.load_state(x, v)                    # numpy (n, 2) float32, original particle order
    eng.step(5)                             # one time step, 5 learned iterations (one command buffer, no readback)
    x = eng.positions()                     # readback, original order

Runs in the Windows venv ~/.venvs/nefo-wgpu (wgpu, numpy); torch is not needed here.
"""

import json
import math
from pathlib import Path
import re
import struct

import numpy as np
import wgpu

HERE = Path(__file__).resolve().parent
SHADERS = HERE / "shaders"
MAXN = 64          # ELL neighbour slots per particle (as engine/)
TILE_CAP = 1024    # max workgroups of a grid-stride GNN tile kernel (= pooled partials reduced by k_scale)
WIDTH = 96

DAMBREAK = {"tank_width": 1.6, "blocks": [(0.0, 0.0, 0.4, 0.8, 0.0, 0.0)], "spacing": 0.0133, "dt": 1.0 / 200.0,
            "stiffness_ratio": 3.0e3, "wall_ratio": 1.0e3, "viscosity": 0.0, "jitter": 0.05}


def scene_for(particles, hz):
    """engine/bench_engine.py scene_for: the dam break with ~`particles` particles at `hz`, physical stiffness kept."""
    s = dict(DAMBREAK, spacing=math.sqrt(0.4 * 0.8 / particles))
    factor = (s["dt"] * hz) ** -2
    return dict(s, dt=1.0 / hz, stiffness_ratio=s["stiffness_ratio"] * factor, wall_ratio=s["wall_ratio"] * factor)


def scene_at(hz):
    """sim/sweep.py scene_at(SCENES['dambreak'], hz)."""
    factor = (DAMBREAK["dt"] * hz) ** -2
    return dict(DAMBREAK, dt=1.0 / hz, stiffness_ratio=DAMBREAK["stiffness_ratio"] * factor,
                wall_ratio=DAMBREAK["wall_ratio"] * factor)


def lattice_rest_density(spacing, h):
    reach = int(math.ceil(h / spacing)) + 1
    c = np.arange(-reach, reach + 1, dtype=np.float64) * spacing
    gx, gy = np.meshgrid(c, c, indexing="ij")
    q = np.sqrt(np.maximum(gx * gx + gy * gy, 0) + 1e-30) / h
    t = np.maximum(1 - q, 0)
    return float((7.0 / (math.pi * h * h) * t ** 4 * (1 + 4 * q)).sum())


def initial_state(scene, seed=0):
    """Jittered lattice like sim/fluid.py Scene.initial_state (numpy RNG, so not the torch jitter)."""
    s = scene["spacing"]
    pos, vel = [], []
    for x0, y0, w, h, vx, vy in scene["blocks"]:
        nx, ny = max(1, int(round(w / s))), max(1, int(round(h / s)))
        xs = x0 + (np.arange(nx, dtype=np.float32) + 0.5) * np.float32(s)
        ys = y0 + (np.arange(ny, dtype=np.float32) + 0.5) * np.float32(s)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        p = np.stack((gx.ravel(), gy.ravel()), 1)
        pos.append(p)
        vel.append(np.broadcast_to(np.array([vx, vy], np.float32), p.shape))
    x = np.concatenate(pos).astype(np.float32)
    if scene.get("jitter", 0) > 0:
        rng = np.random.default_rng(seed)
        x = x + ((rng.random(x.shape, dtype=np.float32) - 0.5) * 2 * scene["jitter"] * s).astype(np.float32)
    x[:, 0] = np.clip(x[:, 0], 0.5 * s, scene["tank_width"] - 0.5 * s)
    return x.astype(np.float32), np.concatenate(vel).astype(np.float32).copy()


def build_source(use_sg, use_f16=False):
    """Row-reduction snippet + fluid[_f16].wgsl. The browser host builds the same text behind an `enable subgroups;`
    header when it uses subgroups; Naga (wgpu native) rejects that directive and enables subgroup builtins with the
    device feature. `enable f16;` is standard WGSL required by both Naga and Dawn when using shader-f16."""
    if use_f16:
        header = "enable f16;\n"
        snippet = (SHADERS / ("rowsum8_sg.wgsl" if use_sg else "rowsum8_wg.wgsl")).read_text()
        body = (SHADERS / "fluid_f16.wgsl").read_text()
    else:
        header = ""
        snippet = (SHADERS / ("rowsum_sg.wgsl" if use_sg else "rowsum_wg.wgsl")).read_text()
        body = (SHADERS / "fluid.wgsl").read_text()
    return header + snippet + "\n" + body


def params_fields(source):
    """Field order of `struct Params` (every field one or more 16-byte slots)."""
    body = re.search(r"struct Params \{(.*?)\n\}", source, re.S).group(1)
    fields = []
    for name, typ in re.findall(r"^\s*(\w+):\s*(.+?),\s*(?://.*)?$", body, re.M):
        m = re.match(r"array<vec4<u32>,\s*(\d+)>", typ)
        fields.append((name, "u32" if "u32" in typ else "f32", int(m.group(1)) if m else 1))
    return fields


# dispatch plan: (pipeline key, entry point, override constants)
PIPELINES = {
    "clear_cells": ("k_clear_cells", {}),
    "count_x": ("k_cell_count", {"USE_X": 1}),
    "count_c": ("k_cell_count", {"USE_X": 0}),
    "scan_cells": ("k_scan_blocks", {"SCAN": 0}),
    "top_cells": ("k_scan_top", {"SCAN": 0}),
    "scan_coarse": ("k_scan_blocks", {"SCAN": 1}),
    "top_coarse": ("k_scan_top", {"SCAN": 1}),
    "scatter_x": ("k_scatter", {"USE_X": 1}),
    "scatter_c": ("k_scatter", {"USE_X": 0}),
    "reorder": ("k_reorder_gather", {}),
    "prepare": ("k_prepare", {}),
    "neighbours": ("k_neighbours", {"VIS": 0}),
    "neighbours_vis": ("k_neighbours", {"VIS": 1}),
    "gradient": ("k_gradient", {}),
    "gstats": ("k_gstats", {}),
    "encode": ("k_encode", {}),
    "members": ("k_members", {}),
    "block_fine": ("k_block_fine", {}),
    "coarse_pre0": ("k_coarse_pre", {"LVL": 0}),
    "coarse_pre1": ("k_coarse_pre", {"LVL": 1}),
    "coarse_pre2": ("k_coarse_pre", {"LVL": 2}),
    "coarse_block0": ("k_coarse_block", {"LVL": 0}),
    "coarse_block1": ("k_coarse_block", {"LVL": 1}),
    "coarse_block2": ("k_coarse_block", {"LVL": 2}),
    "coarse_block8_0": ("k_coarse_block_8r", {"LVL": 0}),
    "coarse_block8_1": ("k_coarse_block_8r", {"LVL": 1}),
    "coarse_block8_2": ("k_coarse_block_8r", {"LVL": 2}),
    "post_pre": ("k_post_pre", {}),
    "post_block": ("k_post_block", {}),
    "scale": ("k_scale", {}),
    "apply": ("k_apply", {}),
    "finish": ("k_finish", {}),
}


def _cdiv(a, b):
    return (a + b - 1) // b


class WgpuFluid:
    def __init__(self, layout_path, scene, *, backend="Vulkan", subgroups=None, f16=None, max_height=None, maxn=MAXN,
                 tile_cap=None):
        self.layout = json.loads(Path(layout_path).read_text())
        self.weights = np.fromfile(Path(layout_path).with_suffix(".bin"), dtype="<f4")
        cfg = self.layout["config"]
        self.levels = list(cfg["level_factors"])
        self.nlev = len(self.levels)
        self.initial_scale = cfg.get("initial_scale", 1e-4)
        self.scene = scene
        # ---- device
        adapters = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["backend_type"] == backend]
        if not adapters:
            raise RuntimeError(f"no {backend} adapter")
        self.adapter = adapters[0]
        feats = set(self.adapter.features)
        self.use_sg = ("subgroup" in feats) if subgroups is None else subgroups
        if self.use_sg:   # the row layout needs subgroups of exactly 32
            lim = self.adapter.limits
            lo, hi = lim.get("min-subgroup-size", 32), lim.get("max-subgroup-size", 32)
            if not (lo == hi == 32):
                self.use_sg = False
        self.use_f16 = ("shader-f16" in feats) if f16 is None else bool(f16)
        self.has_timestamps = "timestamp-query" in feats
        req = [f for f in ("timestamp-query", "subgroup", "shader-f16")
               if f in feats and (f != "subgroup" or self.use_sg) and (f != "shader-f16" or self.use_f16)]
        limits = {
            "max-compute-workgroup-storage-size": 32768,
            "max-storage-buffers-per-shader-stage": 8,
            "max-storage-buffer-binding-size": self.adapter.limits["max-storage-buffer-binding-size"],
            "max-buffer-size": self.adapter.limits["max-buffer-size"],
        }
        self.device = self.adapter.request_device_sync(required_features=req, required_limits=limits)
        self.features = {"backend": backend, "adapter": self.adapter.info["device"], "subgroups": self.use_sg,
                         "timestamps": self.has_timestamps,
                         "f16_storage": "array<vec4<f16>> (shader-f16)" if self.use_f16 else "pack2x16float (core WGSL)",
                         "shader_f16_math": self.use_f16}
        # ---- scene constants (sim/fluid.py Params.from_scene)
        s, dt = scene["spacing"], scene["dt"]
        phys = self.layout["physics"]
        h = phys["kernel_radius"] * s
        self.h = h
        rho0 = lattice_rest_density(s, h)
        k = scene["stiffness_ratio"] * s * s / (dt * dt)
        kw = scene["wall_ratio"] / (dt * dt)
        tw = scene["tank_width"]
        x0, v0 = initial_state(scene)
        self.n = n = len(x0)
        self.maxn = maxn
        height = max_height or 3.0 * max(tw, max(b[1] + b[3] for b in scene["blocks"]))
        gcell = h * 1.0001
        nxi = int(math.floor(tw / gcell)) + 2
        nyi = int(math.ceil(height / gcell)) + 1
        self.gnx, self.gny = nxi + 2, nyi + 2
        self.cells = self.gnx * self.gny
        assert _cdiv(self.cells, 4096) <= 4096
        ccell, cnx, cny, cmax = [], [], [], []
        for f in self.levels:
            cell = float(np.float32(f) * np.float32(s))
            ccell.append(cell)
            cnx.append(int(math.floor(tw / cell)) + 4)
            cny.append(int(math.ceil(height / cell)) + 3)
            cmax.append(min(n, cnx[-1] * cny[-1]))
        self.cmax = cmax
        assert _cdiv(self.nlev * n, 4096) <= 4096
        self.use_visc = scene.get("viscosity", 0.0) > 0
        self.pwg = _cdiv(n, 256)
        self.tiles = _cdiv(n, 32)
        cap = (4096 if self.use_f16 else TILE_CAP) if tile_cap is None else tile_cap
        self.tile_wg = min(self.tiles, cap)
        # ---- buffer layouts (element offsets)
        L = self.nlev
        io = {}
        cur = 0

        def take(d, name, size):
            nonlocal cur
            d[name] = cur
            cur += max(int(size), 1)
            cur = (cur + 3) & ~3

        for name, size in [("perm", n), ("tperm", n), ("cellof", n), ("rank", n), ("sorted", n), ("nbcnt", n),
                           ("nb", maxn * n), ("vnbcnt", n), ("vnb", maxn * n if self.use_visc else 1),
                           ("cof", L * n), ("crank", L * n), ("cstart", L * n), ("cmem", L * n), ("ckey", L * n),
                           ("gstart", self.cells), ("gbsum", 4096), ("cbsum", 4096)]:
            take(io, name, size)
        self.i_words = cur
        ao, cur = {}, 0
        for name, size in [("gcount", self.cells), ("ccount", 4), ("cprev", 4), ("misc", 4), ("csize", L * n)] + \
                [(f"cmap{l}", cnx[l] * cny[l]) for l in range(L)]:
            take(ao, name, size)
        self.a_words = cur
        fo, cur = {}, 0
        for name, size in [("pres", n), ("nbw", maxn * n), ("vnbw", maxn * n if self.use_visc else 1),
                           ("gpart", 2 * self.pwg), ("ppart", WIDTH * self.tile_wg), ("red", 16)]:
            take(fo, name, size)
        self.f_words = cur
        co, cur = {}, 0      # vec2 units
        for l in range(L):
            take(co, f"cmean{l}", 48 * cmax[l])
            take(co, f"cdelta{l}", 48 * cmax[l])
        self.c_vec2 = cur
        xo, cur = {}, 0      # vec4<u32> units
        for name in ("h0", "y0", "h2", "y4"):
            take(xo, name, 12 * n)
        for l in range(L):
            take(xo, f"cy{l}", 12 * cmax[l])
        self.x_vec4 = cur
        self.io, self.ao, self.fo, self.co, self.xo = io, ao, fo, co, xo
        # ---- uniform values
        T = self.layout["tensors"]

        def wofs(name):
            return T[name]["offset"] if name in T else 0

        blk = []
        for b in range(5):
            names = ["n1g", "n1b", "n2g", "n2b", "Wp", "pb", "W1", "b1", "W2", "b2"]
            vals = [wofs(f"blk{b}_{m}") for m in names]
            lev = b - 1
            vals += [wofs(f"lev{lev}_back"), wofs(f"lev{lev}_backb")] if 0 <= lev < 3 else [0, 0]
            blk += [vals[0:4], vals[4:8], vals[8:12]]

        def pad4(v, fill=0):
            return list(v) + [fill] * (4 - len(v))

        wf = phys["wall_fill"]
        self.uvals = {
            "blk": blk,
            "sz": [n, maxn, self.gnx, self.gny],
            "sz2": [self.cells, L, int(self.use_visc), L * n],
            "tl": [self.tiles, self.tile_wg, self.pwg, 0],
            "cnx": pad4(cnx), "cny": pad4(cny), "ccell": pad4(ccell, 1.0),
            "ph0": [gcell, dt, 1.0 / dt, 1.0 / (dt * dt)],
            "ph1": [h, 1.0 / h, float(np.float32(h) * np.float32(h)), 7.0 / (math.pi * h * h)],
            "ph2": [-140.0 / (math.pi * h ** 4), 1.0 / rho0, k, kw],
            "ph3": [scene.get("viscosity", 0.0) / dt, tw, 0.5 * s, phys["max_move"] * s],
            "ph4": [math.log(phys["max_move"] * s), phys["gravity"] * dt * dt, 1.0 / n, 0.0],
            "wf0": wf[0:4], "wf1": wf[4:8],
            "io0": [io["perm"], io["tperm"], io["cellof"], io["rank"]],
            "io1": [io["sorted"], io["nbcnt"], io["nb"], io["vnbcnt"]],
            "io2": [io["vnb"], io["cof"], io["crank"], io["cstart"]],
            "io3": [io["cmem"], io["ckey"], io["gstart"], io["gbsum"]],
            "io4": [io["cbsum"], 0, 0, 0],
            "ao": [ao["gcount"], ao["ccount"], ao["cprev"], ao["misc"]],
            "ao2": [ao["csize"], 0, 0, 0],
            "cmap": pad4([ao[f"cmap{l}"] for l in range(L)]),
            "fo": [fo["pres"], fo["nbw"], fo["vnbw"], fo["gpart"]],
            "fo2": [fo["ppart"], fo["red"], 0, 0],
            "cmean": pad4([co[f"cmean{l}"] for l in range(L)]),
            "cdelta": pad4([co[f"cdelta{l}"] for l in range(L)]),
            "xo": [xo["h0"], xo["y0"], xo["h2"], xo["y4"]],
            "cy": pad4([xo[f"cy{l}"] for l in range(L)]),
            "wo0": [wofs("e1"), wofs("e1b"), wofs("e2"), wofs("e2b")],
            "wo1": [wofs("onw"), wofs("onb"), wofs("d1"), wofs("d1b")],
            "wo2": [wofs("d2"), wofs("d2b"), wofs("s1"), wofs("s1b")],
            "wo3": [wofs("s2"), wofs("s2b"), 0, 0],
        }
        self.source = build_source(self.use_sg, self.use_f16)
        self._create_resources()
        self.load_state(x0, v0)

    # ------------------------------------------------------------------ resources

    def _uniform_bytes(self):
        out = bytearray()
        for name, kind, count in params_fields(self.source):
            vals = self.uvals[name]
            rows = vals if count > 1 else [vals]
            assert len(rows) == count, name
            for row in rows:
                out += struct.pack("<4I" if kind == "u32" else "<4f", *row)
        return bytes(out)

    def _buf(self, size, usage=None):
        usage = usage or (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC)
        return self.device.create_buffer(size=max(256, (int(size) + 255) // 256 * 256), usage=usage)

    def _create_resources(self):
        d = self.device
        n = self.n
        ub = self._uniform_bytes()
        self.ubuf = self._buf(len(ub), wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        d.queue.write_buffer(self.ubuf, 0, ub)
        self.wbuf = self._buf(self.weights.nbytes)
        d.queue.write_buffer(self.wbuf, 0, self.weights.tobytes())
        self.bufs = {
            "PS": self._buf(15 * n * 8), "I": self._buf(4 * self.i_words), "A": self._buf(4 * self.a_words),
            "F": self._buf(4 * self.f_words), "C": self._buf(8 * self.c_vec2), "X": self._buf(16 * self.x_vec4),
        }
        a0 = np.zeros(self.a_words, np.int32)
        for l in range(self.nlev):
            a0[self.ao[f"cmap{l}"]:self.ao[f"cmap{l}"] + self.uvals["cnx"][l] * self.uvals["cny"][l]] = -1
        d.queue.write_buffer(self.bufs["A"], 0, a0.tobytes())
        S = wgpu.ShaderStage.COMPUTE
        entries = [{"binding": 0, "visibility": S, "buffer": {"type": wgpu.BufferBindingType.uniform}},
                   {"binding": 1, "visibility": S, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}}]
        entries += [{"binding": b, "visibility": S, "buffer": {"type": wgpu.BufferBindingType.storage}} for b in range(2, 8)]
        order = [self.ubuf, self.wbuf] + [self.bufs[k] for k in ("PS", "I", "A", "F", "C", "X")]
        if self.use_f16:
            wh = self.weights.astype("<f2")
            self.whbuf = self._buf(wh.nbytes)
            d.queue.write_buffer(self.whbuf, 0, wh.tobytes())
            entries.append({"binding": 8, "visibility": S, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}})
            order.append(self.whbuf)
        self.bgl = d.create_bind_group_layout(entries=entries)
        self.bind_group = d.create_bind_group(layout=self.bgl, entries=[
            {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(order)])
        layout = d.create_pipeline_layout(bind_group_layouts=[self.bgl])
        self.module = d.create_shader_module(code=self.source)
        self.pipelines = {}
        for key, (entry, consts) in PIPELINES.items():
            if key[-1].isdigit() and key.startswith("coarse") and int(key[-1]) >= self.nlev:
                continue
            if key.startswith("coarse_block8_") and not self.use_f16:
                continue
            if key == "neighbours_vis" and not self.use_visc:
                continue
            self.pipelines[key] = d.create_compute_pipeline(
                layout=layout, compute={"module": self.module, "entry_point": entry, "constants": consts})

    # ------------------------------------------------------------------ dispatch plan (same as fluid.js)

    def plan_begin(self):
        cw, pw = _cdiv(self.cells, 256), self.pwg
        sort_x = [("clear_cells", cw), ("count_x", pw), ("scan_cells", _cdiv(self.cells, 4096)), ("top_cells", 1),
                  ("scatter_x", pw)]
        ops = sort_x + [("reorder", pw), ("prepare", pw)]
        if self.use_visc:
            ops += sort_x + [("neighbours_vis", pw)]
        return [("begin_step", ops)]

    def plan_iteration(self):
        cw, pw, tw = _cdiv(self.cells, 256), self.pwg, self.tile_wg
        tt = self.tiles if self.use_f16 else tw
        ppw = min(_cdiv(self.n, 16), 65535) if self.use_f16 else tw
        stages = [
            ("sort", [("clear_cells", cw), ("count_c", pw), ("scan_cells", _cdiv(self.cells, 4096)), ("top_cells", 1),
                      ("scatter_c", pw)]),
            ("neighbours", [("neighbours", pw)]),
            ("gradient", [("gradient", pw), ("gstats", 1)]),
            ("encode", [("encode", tt)]),
            ("members", [("scan_coarse", _cdiv(self.nlev * self.n, 4096)), ("top_coarse", 1), ("members", pw)]),
            ("block_fine", [("block_fine", tt)]),
        ]
        for l in range(self.nlev):
            stages.append((f"coarse_pre{l}", [(f"coarse_pre{l}", min(self.cmax[l], 2048))]))
            if self.use_f16 and 100 <= self.n / (self.levels[l] ** 2) <= 1500:
                stages.append((f"coarse_block{l}", [(f"coarse_block8_{l}", min(_cdiv(self.cmax[l], 8), 4096))]))
            else:
                cwg = _cdiv(self.cmax[l], 32) if self.use_f16 else min(_cdiv(self.cmax[l], 32), TILE_CAP)
                stages.append((f"coarse_block{l}", [(f"coarse_block{l}", cwg)]))
        stages += [("post_pre", [("post_pre", ppw)]), ("post_block", [("post_block", tw)]), ("scale", [("scale", 1)]),
                   ("apply", [("apply", pw)])]
        return stages

    def plan_finish(self):
        return [("finish_step", [("finish", self.pwg)])]

    def plan_step(self, iterations):
        return self.plan_begin() + self.plan_iteration() * iterations + self.plan_finish()

    def _encode_ops(self, pass_, ops):
        pass_.set_bind_group(0, self.bind_group)
        for key, groups in ops:
            pass_.set_pipeline(self.pipelines[key])
            pass_.dispatch_workgroups(groups)

    def encode(self, encoder, stages, timestamps=None):
        """All stages in one compute pass (timestamps: (query_set, begin index) for begin/end of the pass)."""
        tw = None
        if timestamps is not None:
            qs, idx = timestamps
            tw = {"query_set": qs, "beginning_of_pass_write_index": idx, "end_of_pass_write_index": idx + 1}
        p = encoder.begin_compute_pass(timestamp_writes=tw)
        for _, ops in stages:
            self._encode_ops(p, ops)
        p.end()

    def submit(self, stages):
        enc = self.device.create_command_encoder()
        self.encode(enc, stages)
        self.device.queue.submit([enc.finish()])

    def step(self, iterations):
        self.submit(self.plan_step(iterations))

    def begin_step(self):
        self.submit(self.plan_begin())

    def iteration(self):
        self.submit(self.plan_iteration())

    def finish_step(self):
        self.submit(self.plan_finish())

    def sync(self):
        self.device.queue.read_buffer(self.bufs["F"], 0, 256)

    # ------------------------------------------------------------------ state

    def load_state(self, x, v, previous_v=None, last_gradient=None, last_update=None, log_scale=None):
        n = self.n
        q = self.device.queue
        z = np.zeros((n, 2), np.float32)
        seg = lambda k: k * n * 8  # noqa: E731
        q.write_buffer(self.bufs["PS"], seg(0), np.ascontiguousarray(x, np.float32).tobytes())
        q.write_buffer(self.bufs["PS"], seg(1), np.ascontiguousarray(v, np.float32).tobytes())
        q.write_buffer(self.bufs["PS"], seg(2), np.ascontiguousarray(v if previous_v is None else previous_v, np.float32).tobytes())
        q.write_buffer(self.bufs["PS"], seg(6), np.ascontiguousarray(z if last_gradient is None else last_gradient, np.float32).tobytes())
        q.write_buffer(self.bufs["PS"], seg(7), np.ascontiguousarray(z if last_update is None else last_update, np.float32).tobytes())
        q.write_buffer(self.bufs["I"], 4 * self.io["perm"], np.arange(n, dtype=np.uint32).tobytes())
        ls = np.full(2, math.log(self.initial_scale), np.float32) if log_scale is None else np.asarray(log_scale, np.float32)
        red = np.zeros(16, np.float32)
        red[0:2] = ls
        q.write_buffer(self.bufs["F"], 4 * self.fo["red"], red.tobytes())

    def read(self, name, offset_bytes, nbytes, dtype):
        return np.frombuffer(self.device.queue.read_buffer(self.bufs[name], offset_bytes, nbytes), dtype=dtype).copy()

    def seg(self, k):
        """Particle vec2 segment k (slot order), (n, 2)."""
        return self.read("PS", k * self.n * 8, self.n * 8, np.float32).reshape(-1, 2)

    def perm(self):
        return self.read("I", 4 * self.io["perm"], 4 * self.n, np.uint32).astype(np.int64)

    def original(self, t, perm=None):
        perm = self.perm() if perm is None else perm
        out = np.empty_like(t)
        out[perm] = t
        return out

    def positions(self):
        return self.original(self.seg(0))

    def act(self, name):
        """fp16 activation (n, 96) in slot order."""
        raw = self.read("X", 16 * self.xo[name], 16 * 12 * self.n, np.uint16).view(np.float16)
        return raw.reshape(self.n, WIDTH).astype(np.float32)

    def red(self):
        return self.read("F", 4 * self.fo["red"], 64, np.float32)

    def max_neighbours(self):
        return int(self.read("A", 4 * self.ao["misc"], 4, np.int32)[0])

    # ------------------------------------------------------------------ timing

    def time_stages(self, stages_list):
        """GPU ns of each entry of stages_list (each a list of stages), every entry in its own timed pass,
        all in one command buffer. Returns a list of ms."""
        m = len(stages_list)
        qs = self.device.create_query_set(type=wgpu.QueryType.timestamp, count=2 * m)
        rbuf = self.device.create_buffer(size=16 * m, usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC)
        enc = self.device.create_command_encoder()
        for i, stages in enumerate(stages_list):
            self.encode(enc, stages, (qs, 2 * i))
        enc.resolve_query_set(query_set=qs, first_query=0, query_count=2 * m, destination=rbuf, destination_offset=0)
        self.device.queue.submit([enc.finish()])
        ts = np.frombuffer(self.device.queue.read_buffer(rbuf), dtype=np.uint64).astype(np.float64)
        return list((ts[1::2] - ts[0::2]) * 1e-6)
