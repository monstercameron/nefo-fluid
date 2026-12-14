"""pool3d: a 3D pool faked from 2D learned-fluid slices, with rigid objects dropped into it.

One port (8797) serves the page (index.html, main.js) and the socket (/ws).

The water:
- "z" family: S parallel 2D sims (x = pool width, y = up), one PTX FluidEngine each, at evenly spaced depths z.
  Same scene, different jitter seed per slice. Each slice stands for a band of depth (pool depth / S).
- optional "x" family (cross-hatch): 2D sims across the pool depth (z, y) at evenly spaced x, intersecting the
  first family. Same particle spacing.
- every engine steps on its own CUDA stream (the slices are small, so they overlap on the GPU).
- coupling, every frame, on a coarse grid (4 spacings): each slice's cell-mean velocity is nudged toward the mean of
  its neighbour slices of the same family (lateral diffusion, `coupling`). With cross-hatch (a waffle of walls along x
  and along z) the two walls of every crossing share their water column: the head difference of the two columns
  (water heights from the bulk particle counts) acts as a surface pressure on each: half the difference over a tent of
  half a band around the crossing, whose gradient moves water along the wall toward the crossing when the other wall
  stands higher, and away when lower (`xhead`: 1 = that hydrostatic pull, g dt per metre of slope). A wave in one
  family thus drives flow along the other. Their vertical velocities are blended on the crossing (`xcoupling`). Particles never move between walls, so every wall keeps
  its own water volume.

The objects (bodies.py): 3D rigid bodies. Each one is a moving obstacle in every slice whose depth band it touches:
- particles inside its signed distance field (evaluated at the depth in the band nearest the body centre) are pushed
  out along the in-plane gradient, and their velocity into the body is replaced by the body's own (+ a little
  friction); the impulse this takes goes back to the body;
- buoyancy from the submerged share of the body's volume samples under the water line of the slice they lie in
  (water line: particle count per column on both flanks of the body), drag toward the particles' mean velocity in a
  shell around the body.

Frame message (binary, like viewer3d): u32 header length, JSON header (padded to 4 bytes), positions f32[N,2]
(in-plane coordinate in metres from the family's sim origin, height), compression f16[N] (-1 = spray: fewer than 2
neighbours within 1.5 spacings), speed f16[N]; families in header order, slices in order.

engine/ and sim/ are imported read-only. Run: pool3d/start.sh
"""

import asyncio
import dataclasses
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "engine"))

from fluid import Scene  # noqa: E402
from sweep import scene_at  # noqa: E402
from engine import FluidEngine  # noqa: E402

from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.http11 import Response  # noqa: E402

from bodies import Bodies, KINDS, random_rotation  # noqa: E402
import kernels  # noqa: E402

PORT = int(os.environ.get("NEFO_POOL_PORT", "8797"))   # a second, test instance: NEFO_POOL_PORT=8803
HZ = 60
BUDGET_MS = 4.0
POOL_W, POOL_D = 1.6, 1.0       # metres: width (x) and depth (z)
WATER_H = 0.28                  # still-water depth
Y_TOP = 1.2                     # top of the coupling grid
DROP_HEIGHT = 0.8
STATE_FILE = Path(os.environ.get("NEFO_POOL_STATE", HERE / "state.json"))   # a test instance can keep its own
DEFAULT_CHECKPOINT = "runs/fleet/v6-game/weights.pt"
CHECKPOINT_GLOBS = ("runs/fleet/*/weights.pt", "runs/*/weights.pt")
SLICES = (4, 6, 8, 10, 12, 16)
XSLICES = (3, 4, 6, 8, 10, 12)
PARTICLES = (600, 750, 900, 1100, 1200, 1500, 1800, 3000)
ITERATIONS = (3, 4, 5, 6, 8, 10, 12, 15, 20)
RATES = (1.0, 0.5)
MAX_BODIES = 24                 # user drops
MAX_RAIN = 24
MAX_TOTAL = MAX_BODIES + MAX_RAIN
RAIN_EVERY = 0.45               # sim seconds between rain drops
CONTACT = 0.5                   # contact distance, in particle spacings
SHELL = 3.0                     # shell around a body for its fluid velocity, in spacings
PARTICLE_FRICTION = 0.15
DEVICE = torch.device("cuda")

DEFAULTS = {"slices": 8, "particles": 1800, "K": 10, "checkpoint": DEFAULT_CHECKPOINT, "crosshatch": False,
            "xslices": 4, "coupling": 0.06, "xcoupling": 0.3, "xhead": 0.4, "xsph": 0.2, "paused": False, "rate": 1.0,
            "rain": False}


# ---------------------------------------------------------------------------------------------- checkpoints

def two_level(config):
    """The 2-level engine shape (width 96, depth 1, weighted, levels 4,16, 1 round)."""
    return (config.get("width") == 96 and config.get("depth") == 1 and bool(config.get("weighted"))
            and [float(f) for f in config.get("level_factors", ())] == [4.0, 16.0] and config.get("coarse_rounds") == 1)


def scan_checkpoints():
    found = []
    for pattern in CHECKPOINT_GLOBS:
        for file in sorted(ROOT.glob(pattern)):
            try:
                config = torch.load(file, map_location="cpu")["config"]
            except Exception:
                continue
            if two_level(config):
                found.append(file.relative_to(ROOT).as_posix())
    return found


_checkpoints = {}


def load_checkpoint(path):
    if path not in _checkpoints:
        _checkpoints[path] = torch.load(ROOT / path, map_location="cpu")
    return _checkpoints[path]


# ---------------------------------------------------------------------------------------------- fluid families

class Family:
    """S parallel 2D slices of one orientation. axis "z": in-plane = world x, slices at fixed z;
    axis "x": in-plane = world z, slices at fixed x."""

    def __init__(self, axis, slices, spacing, checkpoint, seed0):
        self.axis = axis
        self.S = slices
        self.width = POOL_W if axis == "z" else POOL_D            # in-plane extent (the 2D tank width)
        self.extent = POOL_D if axis == "z" else POOL_W           # across the slices
        self.in_idx, self.fixed_idx = (0, 2) if axis == "z" else (2, 0)
        self.origin = -self.width / 2                             # world in-plane coordinate of sim a = 0
        self.band = self.extent / slices                          # depth band per slice
        self.planes = [-self.extent / 2 + (i + 0.5) * self.band for i in range(slices)]
        self.spacing = spacing
        base = Scene(tank_width=self.width, blocks=[(0.0, 0.0, self.width, WATER_H, 0.0, 0.0)], spacing=spacing,
                     jitter=0.05)
        self.scene = scene_at(base, HZ)
        k_water = (checkpoint.get("train_config") or {}).get("k_water")
        if k_water:   # the stiffness the checkpoint was trained and benchmarked at (train.py --k-water)
            self.scene = dataclasses.replace(self.scene,
                                             stiffness_ratio=k_water * self.scene.dt ** 2 / self.scene.spacing ** 2)
        self.seed0 = seed0
        self.engines = [FluidEngine(checkpoint["network"], self.scene, config=checkpoint["config"])
                        for _ in range(slices)]
        self.n = self.engines[0].n
        self.maxn = self.engines[0].maxn
        self.streams = [torch.cuda.Stream() for _ in range(slices)]
        self.cell = 4 * spacing                                   # coupling grid
        self.gcols = int(math.ceil(self.width / self.cell))
        self.grows = int(math.ceil(Y_TOP / self.cell))
        self.colw = 2 * spacing                                   # water-line columns
        self.ncols = int(math.ceil(self.width / self.colw))
        table = lambda name: torch.tensor([e.buffers[name].data_ptr() for e in self.engines], dtype=torch.int64,
                                          device=DEVICE)
        self.pointers = {name: table(name) for name in ("x", "v", "pv", "nb", "nbcnt", "pres")}
        self.planes_t = torch.tensor(self.planes, dtype=torch.float32, device=DEVICE)
        self.ocol = torch.zeros(self.S, dtype=torch.int32, device=DEVICE)
        self.reset()

    def link(self, other):
        """Cross-hatch: where my planes fall in the other family's coupling grid."""
        self.ocol.copy_(torch.tensor([min(int((p - other.origin) / other.cell), other.gcols - 1) for p in self.planes],
                                     dtype=torch.int32))

    def reset(self):
        for i, e in enumerate(self.engines):
            x0, v0 = self.scene.initial_state(torch.Generator().manual_seed(self.seed0 + i))
            e.load_state(x0.to(DEVICE), v0.to(DEVICE), v0.to(DEVICE).clone())
        self.fresh = True

    def ensure_graphs(self, k):
        if any(k not in e.graphs for e in self.engines):
            torch.cuda.synchronize()
            for e in self.engines:
                e.step(k)            # first use of this K: warm-up + capture (also takes one step)
            torch.cuda.synchronize()
            return True
        return False

    def launch(self, k):
        main = torch.cuda.current_stream()
        for e, stream in zip(self.engines, self.streams):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                e.step(k)

    def join(self):
        main = torch.cuda.current_stream()
        for stream in self.streams:
            main.wait_stream(stream)

    def describe(self):
        return {"axis": self.axis, "slices": self.S, "n": self.n, "spacing": self.spacing, "width": self.width,
                "origin": self.origin, "band": self.band, "planes": [round(p, 5) for p in self.planes]}


class FrameBuffers:
    """Device and pinned host buffers of one frame for a set of families.

    Device float32 `out`: per family positions [S n 2], compression [S n], speed [S n]; per family water-line column
    counts [S ncols] (the z family's first); body stats [MAX_TOTAL 12] (everything up to here goes to the host in one
    copy); per family the coupling grid sums [S G 2] and counts [S G]. Everything from the column counts on is zeroed
    every frame.
    Upload (one pinned H2D copy): one kernels.Fam per family, then the body table [MAX_TOTAL 24]."""

    def __init__(self, families):
        self.families = families
        offset = 0
        self.slots = []
        for f in families:
            N = f.S * f.n
            self.slots.append({"pos": offset, "comp": offset + 2 * N, "speed": offset + 3 * N})
            offset += 4 * N
        self.ccnt = offset
        for f, slot in zip(families, self.slots):
            slot["ccnt"] = offset
            offset += f.S * f.ncols
        self.stats = offset
        offset += MAX_TOTAL * 12
        self.host_size = offset
        for f, slot in zip(families, self.slots):
            G = f.S * f.gcols * f.grows
            slot["gsum"], slot["gcnt"] = offset, offset + 2 * G
            offset += 3 * G
        self.out = torch.zeros(offset, device=DEVICE)
        self.host = torch.zeros(self.host_size, pin_memory=True)
        self.fam_size = ctypes.sizeof(kernels.Fam)
        self.upload_host = torch.zeros(len(families) * self.fam_size + MAX_TOTAL * 24 * 4, dtype=torch.uint8,
                                       pin_memory=True)
        self.upload = torch.zeros_like(self.upload_host, device=DEVICE)
        self.table_offset = len(families) * self.fam_size
        self.done = torch.cuda.Event()

    def ptr(self, offset):
        return self.out.data_ptr() + 4 * offset

    def fam(self, k, config, bodies_count, cross, means):
        f, slot = self.families[k], self.slots[k]
        F = kernels.Fam()
        F.S, F.n, F.maxn, F.in_idx, F.fixed_idx = f.S, f.n, f.maxn, f.in_idx, f.fixed_idx
        F.gcols, F.grows, F.ncols, F.M, F.first = f.gcols, f.grows, f.ncols, bodies_count, int(f.fresh)
        F.cross = int(cross)
        F.s, F.origin, F.band, F.cell, F.colw, F.width = f.spacing, f.origin, f.band, f.cell, f.colw, f.width
        F.contact, F.shell = CONTACT * f.spacing, SHELL
        F.pmass = 1000.0 * f.spacing ** 2 * f.band * (0.5 if cross else 1.0)
        F.friction, F.xsph = PARTICLE_FRICTION, float(config["xsph"])
        F.alpha = float(config["coupling"])
        F.beta, F.kappa = float(config["xcoupling"]), float(config["xhead"]) * 9.81 / HZ
        p = f.pointers
        F.px, F.pv, F.ppv, F.pnb, F.pnbcnt, F.ppres = (p[n].data_ptr() for n in ("x", "v", "pv", "nb", "nbcnt", "pres"))
        F.planes = f.planes_t.data_ptr()
        F.pos_out, F.comp_out, F.speed_out = self.ptr(slot["pos"]), self.ptr(slot["comp"]), self.ptr(slot["speed"])
        F.gsum, F.gcnt = self.ptr(slot["gsum"]), self.ptr(slot["gcnt"])
        F.ccnt = self.ptr(slot["ccnt"])
        if cross:
            o = self.families[1 - k]
            oslot = self.slots[1 - k]
            F.ogsum, F.ogcnt, F.ogrows, F.ogcols = self.ptr(oslot["gsum"]), self.ptr(oslot["gcnt"]), o.grows, o.gcols
            F.occnt, F.oS, F.oncols, F.ocol = self.ptr(oslot["ccnt"]), o.S, o.ncols, f.ocol.data_ptr()
            F.oorigin, F.oband, F.ocolw, F.oextent = o.origin, o.band, o.colw, o.extent
            F.reach = 0.5 * o.band
            F.hbias = means[1 - k] - means[k]   # last frame's mean water heights (the families' packings differ)
        return F


# ---------------------------------------------------------------------------------------------- the pool

class Pool(threading.Thread):
    def __init__(self, publish, config):
        super().__init__(daemon=True)
        self.publish = publish
        self.config = config
        self.commands = queue.Queue()
        self.families = []
        self.frames = None
        self.module = None
        self.bodies = Bodies(POOL_W, POOL_D)
        self.rng = np.random.default_rng(0)
        self.frame = 0
        self.rain_clock = 0.0
        self.note = ""
        self.sim_ms = []
        self.step_ms = []
        self.wall = []
        self.build_key = None
        self.means = [0.0, 0.0]   # mean water height per family, last frame
        self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

    # ------------------------------------------------------------------ build

    def build(self):
        c = self.config
        key = (c["slices"], c["particles"], c["crosshatch"], c["xslices"], c["checkpoint"])
        if key == self.build_key:
            return
        if self.module is None:
            self.module = kernels.compile_module()
        self.families, self.frames = [], None
        torch.cuda.empty_cache()
        checkpoint = load_checkpoint(c["checkpoint"])
        spacing = math.sqrt(POOL_W * WATER_H / c["particles"])
        t = time.perf_counter()
        families = [Family("z", c["slices"], spacing, checkpoint, 1)]
        if c["crosshatch"]:
            families.append(Family("x", c["xslices"], spacing, checkpoint, 101))
            families[0].link(families[1])
            families[1].link(families[0])
        self.families = families
        self.frames = FrameBuffers(families)
        self.means = [0.0] * len(families)
        self.build_key = key
        self.frame = 0
        self.sim_ms.clear()
        self.step_ms.clear()
        print(json.dumps({"event": "build", "config": c, "n": [f.n for f in families],
                          "seconds": round(time.perf_counter() - t, 2)}), flush=True)

    # ------------------------------------------------------------------ commands

    def apply(self, command):
        kind = command[0]
        if kind == "config":
            self.config = command[1]
            try:
                self.build()
                self.note = ""
            except Exception as error:
                self.note = f"build failed: {error!r}"
                print(json.dumps({"event": "build_failed", "error": repr(error)}), flush=True)
        elif kind == "reset":
            for f in self.families:
                f.reset()
            self.bodies.clear()
            self.frame = 0
        elif kind == "clear":
            self.bodies.clear()
        elif kind == "drop":
            self.drop(command[1])

    def drop(self, spec, rain=False):
        kind = spec.get("kind")
        if kind not in KINDS:
            return
        x = float(np.clip(spec.get("x", 0.0), -POOL_W / 2 + 0.1, POOL_W / 2 - 0.1))
        z = float(np.clip(spec.get("z", 0.0), -POOL_D / 2 + 0.1, POOL_D / 2 - 0.1))
        y = float(spec.get("y", DROP_HEIGHT))
        rot = random_rotation(self.rng, 0.0 if KINDS[kind]["shape"] == "sphere" else 0.4)
        omega = self.rng.normal(0, 1.5, 3)
        flags = self.bodies.rain
        if rain and sum(flags) >= MAX_RAIN:
            self.bodies.remove(flags.index(True))
        if not rain and len(flags) - sum(flags) >= MAX_BODIES:
            self.bodies.remove(flags.index(False))
        self.bodies.add(kind, (x, y, z), rot, omega=omega, rain=rain)

    # ------------------------------------------------------------------ loop

    def run(self):
        next_tick = time.perf_counter()
        while True:
            try:
                block = self.config["paused"] or not self.families
                while True:
                    command = self.commands.get(timeout=0.05) if block else self.commands.get_nowait()
                    self.apply(command)
                    block = False
            except queue.Empty:
                pass
            if not self.families or self.config["paused"]:
                next_tick = time.perf_counter()
                continue
            try:
                arrays = self.frame_step()
            except Exception as error:
                self.note = f"step failed: {error!r}"
                print(json.dumps({"event": "step_failed", "error": repr(error)}), flush=True)
                self.config["paused"] = True
                continue
            self.frame += 1
            self.send_frame(arrays)
            next_tick += 1.0 / (HZ * self.config["rate"])
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                next_tick = time.perf_counter()   # slower than real time: do not try to catch up

    def frame_step(self):
        c = self.config
        k = c["K"]
        captured = False
        for f in self.families:
            captured |= f.ensure_graphs(k)
        fb = self.frames
        bodies = self.bodies
        m = len(bodies)
        cross = len(self.families) > 1
        # upload: Fam structs and the body table (pinned host buffer, one copy)
        base = fb.upload_host.data_ptr()
        for i in range(len(self.families)):
            F = fb.fam(i, c, m, cross, self.means)
            ctypes.memmove(base + i * fb.fam_size, ctypes.addressof(F), fb.fam_size)
        table = np.ascontiguousarray(bodies.table()[:MAX_TOTAL])
        if m:
            ctypes.memmove(base + fb.table_offset, table.ctypes.data, table.nbytes)
        t0 = time.perf_counter()
        start, end = self.events
        start.record()
        for f in self.families:
            f.launch(k)
        for f in self.families:
            f.join()
        end.record()
        fb.upload.copy_(fb.upload_host, non_blocking=True)
        fb.out[fb.ccnt:].zero_()
        dev = fb.upload.data_ptr()
        table_ptr = kernels.Pointer(dev + fb.table_offset)
        stats_ptr = kernels.Pointer(fb.ptr(fb.stats))
        for name in ("k_prepare", "k_bodies", "k_couple"):
            for i, f in enumerate(self.families):
                fam_ptr = kernels.Pointer(dev + i * fb.fam_size)
                args = (fam_ptr, table_ptr, stats_ptr) if name == "k_bodies" else (fam_ptr,)
                kernels.launch(self.module, name, f.S * f.n, *args)
        fb.host.copy_(fb.out[:fb.host_size], non_blocking=True)
        fb.done.record()
        fb.done.synchronize()
        for f in self.families:
            f.fresh = False
        sim_ms = 1000 * (time.perf_counter() - t0)
        step_ms = start.elapsed_time(end)
        if not captured:
            self.sim_ms.append(sim_ms)
            self.step_ms.append(step_ms)
            del self.sim_ms[:-60], self.step_ms[:-60]
        self.wall.append(time.perf_counter())
        del self.wall[:-120]
        host = fb.host.numpy()
        out = []
        for f, slot in zip(self.families, fb.slots):
            N = f.S * f.n
            out.append((host[slot["pos"]:slot["pos"] + 2 * N].reshape(N, 2).copy(),
                        host[slot["comp"]:slot["comp"] + N].copy(), host[slot["speed"]:slot["speed"] + N].copy()))
        fz = self.families[0]
        heights = host[fb.ccnt:fb.ccnt + fz.S * fz.ncols].reshape(fz.S, fz.ncols) * (fz.spacing ** 2 / fz.colw)
        self.means = [float(host[slot["ccnt"]:slot["ccnt"] + f.S * f.ncols].mean()) * f.spacing ** 2 / f.colw
                      for f, slot in zip(self.families, fb.slots)]
        stats = host[fb.stats:fb.stats + m * 12].reshape(m, 12).astype(np.float64)
        # ---- bodies
        if m:
            bodies.step(1.0 / HZ, self.fluid_forces(heights, stats))
            self.cull()
        if c["rain"]:
            self.rain_clock += 1.0 / HZ
            if self.rain_clock >= RAIN_EVERY:
                self.rain_clock = 0.0
                kind = "pebble" if self.rng.random() < 0.5 else "bead"
                self.drop({"kind": kind, "x": self.rng.uniform(-0.7, 0.7), "z": self.rng.uniform(-0.42, 0.42),
                           "y": self.rng.uniform(0.7, 0.95)}, rain=True)
        return out

    def fluid_forces(self, heights, stats):
        """Submerged fraction, centre of buoyancy and local fluid velocity per body, from the z-slices."""
        b, fz = self.bodies, self.families[0]
        m = len(b)
        cs = np.concatenate([np.zeros((fz.S, 1)), np.cumsum(heights, 1)], 1)       # [S, ncols + 1]
        col = lambda x: np.clip(((x - fz.origin) / fz.colw).astype(np.int64), 0, fz.ncols)
        a0 = col(b.pos[:, 0] - b.bound)
        b0 = np.minimum(col(b.pos[:, 0] + b.bound) + 1, fz.ncols)
        flank = np.maximum(3, (b.bound / fz.colw).astype(np.int64))
        la, lb = np.maximum(a0 - flank, 0), a0
        ra, rb = b0, np.minimum(b0 + flank, fz.ncols)
        left = (cs[:, lb] - cs[:, la]) / np.maximum(lb - la, 1)                      # [S, M]
        right = (cs[:, rb] - cs[:, ra]) / np.maximum(rb - ra, 1)
        lw, rw = (lb > la).astype(float), (rb > ra).astype(float)
        waterline = (left * lw + right * rw) / np.maximum(lw + rw, 1)                # [S, M]
        samples = b.world_samples()                                                  # [M, NS, 3]
        si = np.clip(((samples[..., 2] + POOL_D / 2) / fz.band).astype(np.int64), 0, fz.S - 1)
        level = waterline[si, np.arange(m)[:, None]]
        wet = samples[..., 1] < level
        f = wet.mean(1)
        cb = np.where(f[:, None] > 0, (samples * wet[..., None]).sum(1) / np.maximum(wet.sum(1), 1)[:, None], b.pos)
        counts = stats[:, 9:12]
        u = np.where(counts > 0, stats[:, 6:9] / np.maximum(counts, 1), 0.0)
        return {"f": f, "cb": cb, "u": u, "impulse": stats[:, 0:3], "torque": stats[:, 3:6]}

    def cull(self):
        b = self.bodies
        bad = ~np.isfinite(b.pos).all(1) | (b.pos[:, 1] < -1) | (np.abs(b.vel).max(1) > 100)
        if bad.any():
            b.remove(np.nonzero(bad)[0])

    # ------------------------------------------------------------------ frames

    def send_frame(self, arrays):
        x = np.concatenate([a[0] for a in arrays])
        comp = np.concatenate([a[1] for a in arrays])
        speed = np.concatenate([a[2] for a in arrays])
        mean = lambda v: round(float(np.mean(v)), 3) if v else None
        span = self.wall[-1] - self.wall[0] if len(self.wall) > 1 else 0.0
        steps_per_s = (len(self.wall) - 1) / span if span > 0 else 0.0
        sim_ms = mean(self.sim_ms)
        header = {
            "frame": self.frame, "t": round(self.frame / HZ, 3), "n": int(len(x)),
            "families": [f.describe() for f in self.families],
            "pool": {"width": POOL_W, "depth": POOL_D, "water": WATER_H},
            "objects": self.bodies.describe(),
            "sim_ms": sim_ms, "step_ms": mean(self.step_ms), "budget_ms": BUDGET_MS,
            "budget_pct": round(100 * sim_ms / BUDGET_MS, 1) if sim_ms is not None else None,
            "steps_per_s": round(steps_per_s, 1), "realtime": round(steps_per_s / HZ, 3),
            "spray": round(float((comp < 0).mean()), 4) if len(comp) else 0.0,
            "config": self.config, "note": self.note,
        }
        text = json.dumps(header).encode()
        text += b" " * (-(len(text) + 4) % 4)
        message = b"".join((struct.pack("<I", len(text)), text, x.astype(np.float32).tobytes(),
                            comp.astype(np.float16).tobytes(), speed.astype(np.float16).tobytes()))
        self.publish(message)


# ---------------------------------------------------------------------------------------------- server

class Hub:
    def __init__(self):
        self.loop = None
        self.clients = {}
        self.latest = None

    def publish(self, message):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._offer, message)

    def _offer(self, message):
        self.latest = message
        for box in self.clients.values():
            box["frame"] = message
            box["event"].set()

    def broadcast(self, text):
        for box in self.clients.values():
            box["text"].append(text)
            box["event"].set()

    async def sender(self, ws):
        box = self.clients[ws]
        while True:
            await box["event"].wait()
            box["event"].clear()
            while box["text"]:
                await ws.send(box["text"].pop(0))
            frame, box["frame"] = box["frame"], None
            if frame is not None:
                await ws.send(frame)


class Controller:
    def __init__(self, hub):
        self.hub = hub
        self.checkpoints = scan_checkpoints()
        self.config = dict(DEFAULTS)
        if self.config["checkpoint"] not in self.checkpoints and self.checkpoints:
            self.config["checkpoint"] = self.checkpoints[0]
        self.restore()
        self.pool = Pool(hub.publish, dict(self.config))

    def restore(self):
        try:
            saved = json.loads(STATE_FILE.read_text())
        except (OSError, ValueError):
            return
        self.settings(saved)

    def save(self):
        STATE_FILE.write_text(json.dumps(self.config, indent=1))

    def settings(self, values):
        choices = {"slices": SLICES, "particles": PARTICLES, "K": ITERATIONS, "xslices": XSLICES, "rate": RATES,
                   "checkpoint": self.checkpoints, "crosshatch": (True, False), "paused": (True, False),
                   "rain": (True, False)}
        for key, value in values.items():
            if key in choices and value in choices[key]:
                self.config[key] = value
            elif key in ("coupling", "xcoupling", "xsph") and isinstance(value, (int, float)):
                self.config[key] = float(min(max(value, 0.0), 0.5))
            elif key == "xhead" and isinstance(value, (int, float)):
                self.config[key] = float(min(max(value, 0.0), 4.0))

    def start(self):
        self.pool.commands.put(("config", dict(self.config)))
        self.pool.start()

    def hello(self):
        return json.dumps({"type": "hello", "config": self.config, "checkpoints": self.checkpoints, "slices": SLICES,
                           "xslices": XSLICES, "particles": PARTICLES, "iterations": ITERATIONS,
                           "kinds": [k for k in KINDS if k not in ("pebble", "bead")], "budget_ms": BUDGET_MS,
                           "hz": HZ, "gpu": torch.cuda.get_device_name()})

    def handle(self, message):
        """{"cmd": "set", key: value...} | {"cmd": "drop", kind, x, z} | {"cmd": "clear"} | {"cmd": "reset"}"""
        command = json.loads(message)
        cmd = command.get("cmd")
        if cmd == "set":
            self.settings(command)
            self.save()
            self.pool.commands.put(("config", dict(self.config)))
            self.hub.broadcast(json.dumps({"type": "config", "config": self.config}))
        elif cmd in ("clear", "reset"):
            self.pool.commands.put((cmd,))
        elif cmd == "drop":
            self.pool.commands.put(("drop", command))


CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".png": "image/png"}


def static_response(path):
    name = path.split("?", 1)[0].lstrip("/") or "index.html"
    file = (HERE / name).resolve()
    if file.parent != HERE or file.suffix not in CONTENT_TYPES or not file.is_file():
        return Response(404, "Not Found", Headers([("Content-Type", "text/plain")]), b"not found")
    body = file.read_bytes()
    return Response(200, "OK", Headers([("Content-Type", CONTENT_TYPES[file.suffix]),
                                        ("Content-Length", str(len(body))), ("Cache-Control", "no-cache")]), body)


async def main():
    hub = Hub()
    hub.loop = asyncio.get_running_loop()
    controller = Controller(hub)
    controller.start()

    async def handler(ws):
        hub.clients[ws] = {"frame": hub.latest, "text": [], "event": asyncio.Event()}
        hub.clients[ws]["event"].set()
        sender = asyncio.create_task(hub.sender(ws))
        try:
            await ws.send(controller.hello())
            async for message in ws:
                if isinstance(message, str):
                    controller.handle(message)
        except Exception:
            pass
        finally:
            sender.cancel()
            hub.clients.pop(ws, None)

    def process_request(connection, request):
        if request.path.startswith("/ws"):
            return None
        return static_response(request.path)

    async with serve(handler, "0.0.0.0", PORT, process_request=process_request, compression=None,
                     max_size=2 ** 20, ping_interval=None):
        print(json.dumps({"event": "listening", "url": f"http://localhost:{PORT}"}), flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
