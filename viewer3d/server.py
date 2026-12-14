"""Live server for the 3D viewer: steps 1-4 fluid tanks on the GPU and streams frames over a WebSocket.

One port (8796) serves the page (index.html, main.js) and the socket (/ws).
- Each tank ("slot") has its own checkpoint, K and stepper, all from the same seeded initial state:
  - "engine": the PTX engine (engine/engine.py FluidEngine, one CUDA graph per step) when the checkpoint has the
    engine's shape (engine.supports: depth 1, weighted, 1-4 nested coarse levels, 1-2 rounds, width 16-128 in
    steps of 16); otherwise it falls back to
  - "torch": the PyTorch learned stepper (sim/sweep.py make_stepper), the slow path;
  - "pbf": classical Position Based Fluids (engine/pbf.py PBFEngine, CUDA kernels engine/pbf.cu, one CUDA graph per
    frame of 4 substeps x 6 iterations): real water behaviour in real time, no checkpoint (the slot's checkpoint and K
    are ignored). Supports the scenario obstacles (moving paddle: a pose per substep), materials (buoyancy, viscosity),
    drain recycling, pokes and dropped objects;
  - "reference": PLAYBACK of a recorded exact solve of the same implicit-Euler energy (sim/exact.py exact_solve,
    preconditioned L-BFGS to convergence, recorded by sim/ref_cache.py on the fleet into reference-cache/). Visual
    reference only; it loops and ignores pokes. Too slow to run live (minutes per step).
- Checkpoints: scanned from runs/*/weights*.pt, runs/fleet/*/weights*.pt, runs/*-init.pt (rescan on demand).
  Selecting another checkpoint hot-swaps the weights (engine.load_weights) when the network shape matches, otherwise
  builds a new engine; either way the running fluid state carries over.
- Shared: scene, particle count, pause/step/speed, reset, pokes (applied to every tank at the same spot) and an
  optional lockstep (every tank advances on the same sim tick).
- Physics at 60 Hz with the physical stiffness kept (sweep.scene_at); particle count via the lattice spacing.
- Dropped objects (bodies2d.py: ball, stone, crate, log; up to 24 per tank): 2D rigid bodies through the slab depth,
  two-way coupled with the particles after every step in engine and torch modes (ignored in playback). Reset clears
  them; each frame header carries "objects" and "objects_ms" (the added ms per step).

Frame message (binary): u32 header length, JSON header (padded to 4 bytes), positions f32[n,2], compression f16[n],
speed f16[n] (m/s), all in the original particle order. Commands are JSON text messages (Controller.handle).

engine/ and sim/ are imported read-only. Run: viewer3d/start.sh
"""

import asyncio
from collections import deque
import concurrent.futures
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import queue
import re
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

from bench import SCENES  # noqa: E402
from fluid import GRAVITY, Scene, build_pairs  # noqa: E402
from optimizer import History, LearnedOptimizer  # noqa: E402
from solver import Episode  # noqa: E402
from sweep import make_stepper, scene_at  # noqa: E402

from bodies2d import COLUMN as OBJECT_COLUMN, KINDS as OBJECT_KINDS, SHAPES as OBJECT_SHAPES  # noqa: E402
from bodies2d import Bodies, Coupler, unpack  # noqa: E402
import scenarios  # noqa: E402  # scenarios (sim/scenarios.py: gallery, obstacles, materials, recycling)

try:
    from engine import FluidEngine, engine_options, network_shape, supports as engine_shape_supported  # noqa: E402
    ENGINE_IMPORT_ERROR = None
except Exception as error:  # engine unavailable: every checkpoint runs on the PyTorch stepper
    FluidEngine = None
    ENGINE_IMPORT_ERROR = repr(error)

try:
    from pbf import PBFEngine  # noqa: E402
    PBF_IMPORT_ERROR = None
except Exception as error:  # classical PBF unavailable: the "pbf" stepper reports it
    PBFEngine = None
    PBF_IMPORT_ERROR = repr(error)

from websockets.asyncio.server import serve  # noqa: E402
from websockets.datastructures import Headers  # noqa: E402
from websockets.http11 import Response  # noqa: E402

PORT = int(os.environ.get("NEFO_VIEWER_PORT", 8796))
HZ = 60
BUDGET_MS = 4.0
STATE_FILE = HERE / ("state.json" if PORT == 8796 else f"state-{PORT}.json")   # last config, restored at startup
RATES = (1.0, 0.5)                    # sim seconds per wall second when not running at max speed
REFERENCE_DIRS = (ROOT / "runs" / "reference-cache", ROOT / "runs" / "fleet" / "reference-cache")
PUBLISH_INTERVAL = 1.0 / 60          # wall seconds between frames when running faster than real time
MAX_POKE_SPEED = 4.0                 # m/s added at the poke centre
DROP_TOP = 1.0                       # m: highest drop point (the tank is 1.1 m tall)
MAX_SLOTS = 4
SEED = 0
DEFAULT_CHECKPOINT = "runs/fleet/v6-game/weights.pt"
CHECKPOINT_GLOBS = ("runs/*/weights*.pt", "runs/fleet/*/weights*.pt", "runs/*-init.pt")
SCENE_KINDS = ("dambreak", "drop", "double", "pool")
COUNTS = (1800, 5000, 10000, 20000)
ITERATIONS = (3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 50)   # learned iterations per 60 Hz step (UI choices)
STEPPERS = ("engine", "torch", "reference", "pbf")
SPIN_START = ("ball", "log")         # round objects start at a random angle (their texture shows the spin)

DEVICE = torch.device("cuda")


# Tanks run in their own threads. A CUDA graph capture in torch's default "global" mode fails if any other thread
# issues CUDA calls meanwhile (e.g. the exact reference, whose steps take seconds), so captures here use
# "thread_local" mode (only the capturing thread is restricted; torch streams are non-blocking, so other threads'
# work does not join the capture). engine.py calls torch.cuda.graph(graph) at capture time, so it picks this up.
_torch_graph = torch.cuda.graph


def _thread_local_graph(cuda_graph, *args, **kwargs):
    kwargs.setdefault("capture_error_mode", "thread_local")
    return _torch_graph(cuda_graph, *args, **kwargs)


torch.cuda.graph = _thread_local_graph
# Slow tanks (PyTorch stepper, exact solve) are Python-heavy and hold the GIL; a short switch interval keeps the
# engine tanks' frequent small GIL waits from adding milliseconds per step.
sys.setswitchinterval(2e-4)
CAPTURE_LOCK = threading.Lock()   # one capture at a time


def base_scene(kind):
    if kind == "pool":     # energy_bench "pool": a still 1.6 m x 0.25 m tank, the calm fish-tank test
        return Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.25, 0.0, 0.0)], spacing=0.0133, jitter=0.01)
    if kind == "double":   # train.random_scene "double": two dams at both walls
        return Scene(tank_width=1.6, blocks=[(0.0, 0.0, 0.32, 0.5, 0.0, 0.0), (1.28, 0.0, 0.32, 0.5, 0.0, 0.0)],
                     spacing=0.0133, jitter=0.05)
    return SCENES[kind]


def make_scene(kind, count):
    """Scene with the lattice spacing that gives ~count particles, at 60 Hz with the physical stiffness kept."""
    if kind in scenarios.BUILDERS:   # scenarios
        return scenarios.make(kind, count, HZ).scene
    base = base_scene(kind)
    area = sum(w * h for _, _, w, h, _, _ in base.blocks)
    return scene_at(replace(base, spacing=math.sqrt(area / count)), HZ)


# ---------------------------------------------------------------------------------------------- checkpoint catalog

_checkpoint_cache = {}       # path -> (mtime, size, checkpoint on CPU)
_catalog_lock = threading.Lock()


def load_checkpoint(path):
    """Checkpoint dict on the CPU (FluidEngine aliases CUDA float32 tensors it is given and load_weights copies into
    them, so a CUDA copy here would be overwritten by a later hot swap). Reloaded when the file changes."""
    file = ROOT / path
    stat = file.stat()
    with _catalog_lock:
        cached = _checkpoint_cache.get(path)
        if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
            return cached[2]
    checkpoint = torch.load(file, map_location="cpu")
    with _catalog_lock:
        _checkpoint_cache[path] = (stat.st_mtime, stat.st_size, checkpoint)
    return checkpoint


def engine_supports(config):
    return FluidEngine is not None and engine_shape_supported(config)


def shape_text(config):
    levels = ",".join(str(int(f)) for f in config.get("level_factors", ())) or "none"
    return (f"w{config.get('width')} d{config.get('depth')} levels {levels} rounds {config.get('coarse_rounds')}"
            + (" weighted" if config.get("weighted") else ""))


def scan_catalog():
    """Every checkpoint, grouped by run: [{run, shape, engine, checkpoints: [{path, step, label}]}]."""
    paths = sorted({p for pattern in CHECKPOINT_GLOBS for p in ROOT.glob(pattern)})
    runs = {}
    for file in paths:
        path = file.relative_to(ROOT).as_posix()
        try:
            checkpoint = load_checkpoint(path)
            config = checkpoint["config"]
        except Exception as error:   # e.g. a file still being copied in by the fleet sync
            print(json.dumps({"event": "catalog_skip", "path": path, "error": repr(error)}), flush=True)
            continue
        match = re.search(r"_(\d+)\.pt$", file.name)
        step = int(match.group(1)) if match else checkpoint.get("step")
        if file.name.endswith("-init.pt"):
            run = f"init/{file.stem}"
        else:
            run = file.parent.relative_to(ROOT / "runs").as_posix()
        entry = runs.setdefault(run, {"run": run, "shape": shape_text(config), "engine": engine_supports(config),
                                      "checkpoints": []})
        final = not match and not file.name.endswith("-init.pt")
        entry["checkpoints"].append({"path": path, "step": step, "final": final, "shape": shape_text(config),
                                     "engine": engine_supports(config),
                                     "label": f"{run} @ {step if step is not None else '?'}" + (" (final)" if final else "")})
    for entry in runs.values():
        entry["checkpoints"].sort(key=lambda c: (c["final"], c["step"] or 0))
    return sorted(runs.values(), key=lambda r: (not r["run"].startswith("fleet/"), r["run"]))


def catalog_paths(catalog):
    return {c["path"]: c for run in catalog for c in run["checkpoints"]}


# ---------------------------------------------------------------------------------------------- frames

def spray_mask(x, spacing):
    """Per-particle bench.isolated_fraction: fewer than two neighbours within 1.5 spacings (dense; up to ~20K)."""
    pairs = build_pairs(x, 1.5 * spacing)
    count = torch.zeros(len(x), device=x.device)
    count.index_add_(0, pairs[:, 0], torch.ones(len(pairs), device=x.device))
    count.index_add_(0, pairs[:, 1], torch.ones(len(pairs), device=x.device))
    return count < 2


def encode_frame(header, positions, compression, speed):
    """positions (n,2) f32, compression (n,) f16, speed (n,) f16 (numpy) -> one binary message."""
    text = json.dumps(header).encode()
    text += b" " * (-(len(text) + 4) % 4)
    return b"".join((struct.pack("<I", len(text)), text, positions.astype(np.float32).tobytes(),
                     compression.astype(np.float16).tobytes(), speed.astype(np.float16).tobytes()))


def poke_velocity(x, poke):
    """Per-particle velocity change (n,2) for a poke {x, y, vx, vy, r, blast, strength} in sim coordinates."""
    centre = x.new_tensor([float(poke["x"]), float(poke["y"])])
    d = x - centre
    dist = d.norm(dim=1, keepdim=True)
    radius = max(float(poke.get("r", 0.12)), 1e-3)
    w = (1 - dist / radius).clamp_min(0)
    if poke.get("blast"):
        strength = min(float(poke.get("strength", 2.5)), MAX_POKE_SPEED)
        return w * strength * d / dist.clamp_min(1e-6)
    dv = x.new_tensor([float(poke.get("vx", 0.0)), float(poke.get("vy", 0.0))])
    speed = float(dv.norm())
    if speed > MAX_POKE_SPEED:
        dv = dv * (MAX_POKE_SPEED / speed)
    return w * dv


class Stats:
    def __init__(self):
        self.ms = deque(maxlen=60)
        self.wall = deque(maxlen=120)

    def add(self, ms):
        if ms is not None:
            self.ms.append(ms)
        self.wall.append(time.perf_counter())

    def summary(self):
        span = self.wall[-1] - self.wall[0] if len(self.wall) > 1 else 0.0
        rate = round((len(self.wall) - 1) / span, 2) if span > 0 else 0.0
        if not self.ms:
            return {"step_ms": None, "step_ms_min": None, "steps_per_s": rate}
        return {"step_ms": round(sum(self.ms) / len(self.ms), 3), "step_ms_min": round(min(self.ms), 3),
                "steps_per_s": rate}


class Lockstep:
    """Tick barrier: with lockstep on, a tank may take step f+1 only when every active tank has finished step f."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frames = {}          # active slot -> frames done

    def set_active(self, slots):
        with self.cond:
            self.frames = {s: self.frames.get(s, 0) for s in slots}
            self.cond.notify_all()

    def report(self, slot, frame):
        with self.cond:
            if slot in self.frames:
                self.frames[slot] = frame
            self.cond.notify_all()

    def may_step(self, slot, frame, timeout):
        with self.cond:
            if frame <= min(self.frames.values(), default=frame):
                return True
            self.cond.wait(timeout)
            return frame <= min(self.frames.values(), default=frame)


LOCKSTEP = Lockstep()


# ---------------------------------------------------------------------------------------------- tank runner

class Runner(threading.Thread):
    """One tank. Owns its simulation and all of its CUDA work; commands arrive on a queue, frames leave via publish."""

    def __init__(self, slot, publish):
        super().__init__(daemon=True)
        self.slot = slot
        self.publish = publish
        self.commands = queue.Queue()
        self.shared = None           # scene, count, paused, fast, lockstep
        self.spec = None             # this tank's {stepper, checkpoint, K}; None = inactive
        self.scene = None
        self.scene_key = None
        self.mode = None             # "engine" | "torch" | "reference" | "pbf"
        self.engine = None
        self.pbf = None              # PBFEngine (mode "pbf") for the current scene
        self.engine_checkpoint = None
        self.network = None
        self.network_checkpoint = None
        self.ep = None
        self.pending_steps = 0
        self.frame = 0
        self.diverged = False
        self.note = ""
        self.stats = Stats()
        self.events = None
        self.stepping = False        # inside step(): an exact reference step can take minutes
        self.retired = False         # replaced by a fresh runner while stepping: finish quietly and exit
        self.playback = None         # recorded exact reference (mode "reference")
        self.bodies = Bodies()       # dropped objects (bodies2d), coupled with the fluid in engine and torch modes
        self.objects_ms = deque(maxlen=60)       # runner-thread ms per step of the objects pass (it waits on nothing)
        self.coupler = None          # bodies2d.Coupler (GPU buffers), made on the first drop
        self.rng = np.random.default_rng(slot)

    # ------------------------------------------------------------------ loop

    def idle(self):
        return (self.spec is None or self.scene is None or self.diverged
                or (self.shared["paused"] and not self.pending_steps))

    def run(self):
        next_tick = time.perf_counter()
        last_publish = 0.0
        while True:
            try:
                block = self.shared is None or self.idle()
                while True:
                    command = self.commands.get(timeout=0.05) if block else self.commands.get_nowait()
                    self.apply(command)
                    block = False
            except queue.Empty:
                pass
            if self.shared is None or self.idle():
                if self.diverged:
                    LOCKSTEP.report(self.slot, 1 << 40)   # a stopped tank never holds the others back
                next_tick = time.perf_counter()
                continue
            if self.shared["lockstep"] and not LOCKSTEP.may_step(self.slot, self.frame, 0.05):
                continue
            if self.pending_steps:
                self.pending_steps -= 1
            try:
                self.stepping = True
                scenarios.viewer_before_step(self, HZ)   # scenarios: moving obstacles
                ms = self.step()
                scenarios.viewer_after_step(self, HZ)    # scenarios: drain -> inlet recycling
                self.step_objects()
            except Exception as error:   # keep serving: report and stop this tank
                if self.retired:
                    return
                self.diverged, self.note = True, f"step failed: {error!r}"
                print(json.dumps({"slot": self.slot, "event": "step_failed", "error": repr(error)}), flush=True)
                self.send_frame()
                continue
            finally:
                self.stepping = False
            if self.retired:
                return
            self.frame += 1
            LOCKSTEP.report(self.slot, self.frame)
            self.stats.add(ms)
            now = time.perf_counter()
            fast, paused = self.shared["fast"], self.shared["paused"]
            if not fast or paused or now - last_publish >= PUBLISH_INTERVAL:
                last_publish = now
                self.send_frame()
            if not fast and not paused:
                next_tick += 1.0 / (HZ * self.shared.get("rate", 1.0))
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -0.1:
                    next_tick = time.perf_counter()   # slower than real time: do not try to catch up

    def apply(self, command):
        kind = command[0]
        if kind == "config":
            _, shared, spec = command
            old_spec = self.spec
            self.shared, self.spec = shared, spec
            if spec is None:
                if old_spec is not None:
                    self.release()
                return
            key = (scenarios.viewer_kind(shared), shared["count"])   # scenarios: a picked scenario replaces the scene
            try:
                if key != self.scene_key or old_spec is None:
                    self.scene, self.scene_key = make_scene(*key), key
                    self.release_engine()
                    self.ep, self.mode = None, None
                    self.configure(spec, None)
                    self.reset_state()
                elif spec != old_spec:
                    if "reference" in (spec["stepper"], old_spec["stepper"]):   # playback has no live state
                        self.configure(spec, None)
                        self.reset_state()
                    else:
                        self.configure(spec, self.capture_state())
            except Exception as error:
                self.diverged, self.note = True, f"build failed: {error!r}"
                print(json.dumps({"slot": self.slot, "event": "build_failed", "error": repr(error)}), flush=True)
                return
            self.send_frame()
        elif kind == "reset":
            if self.spec is None or self.scene is None or self.mode is None:
                return
            self.reset_state()
            self.send_frame()
        elif kind == "step":
            self.pending_steps += 1
        elif kind == "poke" and self.mode and not self.diverged:
            self.poke(command[1])
        elif kind == "drop" and self.mode and not self.diverged:
            self.drop(command[1])
            self.send_frame()
        elif kind == "clear_objects":
            self.bodies.clear()
            self.send_frame()

    # ------------------------------------------------------------------ build / state

    def release_engine(self):
        self.engine, self.engine_checkpoint = None, None
        self.pbf = None
        torch.cuda.empty_cache()

    def release(self):
        self.mode, self.ep, self.network, self.network_checkpoint = None, None, None, None
        self.scene, self.scene_key = None, None
        self.release_engine()

    def configure(self, spec, state):
        """Set this tank's stepper/checkpoint for the current scene; state (x, v, ...) carries the fluid across."""
        self.note = ""
        self.diverged = False
        if spec["stepper"] == "reference":
            self.mode = "reference"
            self.load_playback()
            state = None
        elif spec["stepper"] == "pbf":
            if PBFEngine is None:
                raise RuntimeError(f"classical PBF unavailable: {PBF_IMPORT_ERROR}")
            if self.pbf is None:
                self.pbf = PBFEngine(self.scene, hz=HZ)
            self.mode = "pbf"
        else:
            checkpoint = load_checkpoint(spec["checkpoint"])
            config = checkpoint["config"]
            self.mode = "torch"
            scene = self.scene
            k_water = (checkpoint.get("train_config") or {}).get("k_water")
            if k_water:   # the stiffness the checkpoint was trained and benchmarked at (train.py --k-water)
                scene = replace(scene, stiffness_ratio=k_water * scene.dt ** 2 / scene.spacing ** 2)
                self.note = f"k_water {k_water:g} (its training stiffness)"
            if spec["stepper"] == "engine" and engine_supports(config):
                try:
                    e = self.engine
                    if e is not None and self.engine_checkpoint != spec["checkpoint"]:
                        width, factors, rounds = network_shape(config, checkpoint["network"])
                        if ((e.width, tuple(e.level_factors), e.rounds, e.options) ==
                                (width, tuple(factors), rounds, engine_options(config))
                                and e.scene.stiffness_ratio == scene.stiffness_ratio):
                            e.load_weights(checkpoint["network"])   # same shape: hot swap, CUDA graphs stay valid
                        else:
                            self.release_engine()   # other width, levels, rounds, options or stiffness: a new engine
                    if self.engine is None:
                        self.engine = FluidEngine(checkpoint["network"], scene, config=config)
                    self.engine_checkpoint = spec["checkpoint"]
                    self.mode = "engine"
                except Exception as error:
                    self.release_engine()
                    self.note = f"engine failed ({error!r}): PyTorch slow path"
            elif spec["stepper"] == "engine":
                self.note = "; ".join(filter(None, [ENGINE_IMPORT_ERROR or f"slow path: the PTX engine does not run "
                                                    f"this shape ({shape_text(config)})", self.note]))
            if self.mode == "torch":
                if self.network_checkpoint != spec["checkpoint"]:
                    self.network = LearnedOptimizer(**config).to(DEVICE).eval()
                    self.network.load_state_dict(checkpoint["network"])
                    self.network_checkpoint = spec["checkpoint"]
                if self.ep is None or self.ep.scene.stiffness_ratio != scene.stiffness_ratio:
                    self.ep = Episode(scene, DEVICE, generator=torch.Generator().manual_seed(SEED))
        if state is not None:
            self.load_state(state)
        print(json.dumps({"slot": self.slot, "event": "configure", "mode": self.mode, **spec,
                          "scene": self.scene_key, "note": self.note}), flush=True)

    def load_playback(self):
        """Recorded exact-solve trajectory for this scene and particle count (sweep.reference_result cache)."""
        kind, _ = self.scene_key
        n = len(self.scene.initial_state(torch.Generator().manual_seed(SEED))[0])
        self.playback = None
        for folder in REFERENCE_DIRS:
            for path in sorted(folder.glob(f"exact2_{kind}_{HZ}hz_*steps_every1_jitter{self.scene.jitter}.npz")):
                d = np.load(path)
                if d["positions"].shape[1] == n:
                    pos = d["positions"].astype(np.float32)
                    vel = np.zeros_like(pos)
                    vel[1:] = (pos[1:] - pos[:-1]) * HZ
                    spray = np.stack([spray_mask(torch.from_numpy(frame).to(DEVICE), self.scene.spacing).cpu().numpy()
                                      for frame in pos])
                    self.playback = {"x": pos, "v": vel, "c": d["compression"].astype(np.float32).clip(min=0),
                                     "spray": spray,
                                     "isolated": d["isolated_fraction"], "ms": float(d["ms_per_step"]), "path": path}
                    self.note = f"recorded playback ({path.name}); loops every {(len(pos) - 1) / HZ:.1f} s, ignores pokes"
                    return
        self.note = (f"no recorded exact reference for {kind} at {n} particles yet "
                     "(it is computed on the fleet: dambreak 1,800)")

    def reset_state(self):
        self.frame, self.diverged = 0, False
        self.stats = Stats()
        self.bodies.clear()
        LOCKSTEP.report(self.slot, 0)
        if self.mode == "reference":
            return
        x0, v0 = self.scene.initial_state(torch.Generator().manual_seed(SEED))
        self.load_state({"x": x0.to(DEVICE), "v": v0.to(DEVICE), "previous_v": v0.to(DEVICE).clone()})

    def capture_state(self):
        if self.mode == "reference":
            return None
        if self.mode == "engine":
            return self.engine.state()
        if self.mode == "pbf":
            return self.pbf.state()
        ep = self.ep
        return {"x": ep.x.clone(), "v": ep.v.clone(), "previous_v": ep.previous_v.clone(),
                "last_gradient": ep.history.last_gradient.clone(), "last_update": ep.history.last_update.clone(),
                "log_scale": ep.history.log_scale.clone()}

    def load_state(self, s):
        if self.mode == "engine":
            self.engine.load_state(s["x"], s["v"], s["previous_v"], s.get("last_gradient"), s.get("last_update"),
                                   s.get("log_scale"))
            return
        if self.mode == "pbf":
            self.pbf.load_state(s["x"], s["v"])
            return
        ep = self.ep
        ep.x, ep.v, ep.previous_v = s["x"].clone(), s["v"].clone(), s["previous_v"].clone()
        ep.pressure = torch.zeros(len(ep.x), device=DEVICE)
        if "last_gradient" in s:
            ep.history = History(s["last_gradient"].clone(), s["last_update"].clone(), s["log_scale"].to(DEVICE).clone())
        else:
            ep.history = History.initial(len(ep.x), DEVICE, 1e-4)
        ep.prepare_step()

    # ------------------------------------------------------------------ stepping

    def live_buffers(self):
        """(x, v) state tensors of the live stepper, in its own particle order (edited in place between steps)."""
        if self.mode == "engine":
            return self.engine.buffers["x"], self.engine.buffers["v"]
        if self.mode == "pbf":
            return self.pbf.buffers["x"], self.pbf.buffers["v"]
        return self.ep.x, self.ep.v

    def mechanical_energy(self):
        """Mean mechanical energy per particle, |v|^2/2 + g y (J/kg), of the current state (energy_bench.mechanical)."""
        x, v = (self.engine.buffers["x"], self.engine.buffers["v"]) if self.mode == "engine" else (self.ep.x, self.ep.v)
        return 0.5 * v.square().sum(1).mean() + GRAVITY * x[:, 1].mean()   # a GPU scalar: no host sync per step

    def dissipate(self, start_energy):
        """Slot options after a fluid step: "limit" scales the velocities so the solve never raises the mechanical
        energy above its value at the start of the step (energy_bench --limit; pokes and objects act between steps, so
        their work is kept), and "damp" multiplies the velocities by a factor."""
        v = self.engine.buffers["v"] if self.mode == "engine" else self.ep.v
        if self.spec.get("limit"):
            x = self.engine.buffers["x"] if self.mode == "engine" else self.ep.x
            kinetic = 0.5 * v.square().sum(1).mean()
            allowed = (start_energy - GRAVITY * x[:, 1].mean()).clamp_min(0.0)
            v.mul_(torch.where(kinetic > allowed, (allowed / kinetic.clamp_min(1e-30)).sqrt(), torch.ones_like(kinetic)))
        if self.spec.get("damp", 1.0) != 1.0:
            v.mul_(self.spec["damp"])
        if self.mode == "torch":
            self.ep.prepare_step()   # the torch path builds the next inertial target in finish_step

    def step(self):
        """One 60 Hz step; returns its GPU/wall ms (None for an untimed graph capture). The slot's "limit" / "damp"
        options apply to the learned steppers only (classical PBF needs neither, and the limiter would remove the
        paddle's work)."""
        if self.mode in ("engine", "torch") and (self.spec.get("limit") or self.spec.get("damp", 1.0) != 1.0):
            start_energy = self.mechanical_energy()
            ms = self.fluid_step()
            self.dissipate(start_energy)
            return ms
        return self.fluid_step()

    def pbf_step(self):
        """One classical PBF frame (one CUDA graph): moving obstacles get their pose at the end of every substep, then
        drain -> inlet recycling (the scenarios hooks serve the learned steppers)."""
        scenario, recycler = scenarios.viewer_state(self, HZ)
        e = self.pbf
        if scenario is not None and scenario.moving:
            e.set_obstacles([scenario.obstacles_at((self.frame + (k + 1) / e.substeps) / HZ) for k in range(e.substeps)])
        if e.graph is None:
            with CAPTURE_LOCK:        # first frame: eager warm-up + graph capture + replay (not timed)
                e.step()
                torch.cuda.synchronize()
            ms = None
        else:
            if self.events is None:
                self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            start, end = self.events
            start.record()
            e.step()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
        if recycler is not None:   # in a random order: Recycler drains the first particles it finds, and the PBF slots
            b = e.buffers           # are in cell order (bottom row left to right), which would empty the left pool first
            order = torch.randperm(e.n, device=DEVICE)
            x, v, pv = b["x"][order], b["v"][order], b["pv"][order]
            if recycler.apply(x, v, pv):
                b["x"][order], b["v"][order] = x, v
        return ms

    def fluid_step(self):
        if self.mode == "pbf":
            return self.pbf_step()
        k = self.spec["K"]
        jacobi = self.spec.get("J") or scenarios.viewer_jacobi(self, HZ)   # slot "J" (state.json), else the scenario's Jacobi finish
        if self.mode == "engine" and (k if not jacobi else (k, jacobi)) not in self.engine.graphs:
            with CAPTURE_LOCK:        # first use of this K: eager warm-up + graph capture (not timed)
                self.engine.step(k, jacobi)
                torch.cuda.synchronize()
            return None
        if self.mode == "engine":
            if self.events is None:
                self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            start, end = self.events
            start.record()
            self.engine.step(k, jacobi)
            end.record()
            end.synchronize()
            return start.elapsed_time(end)
        if self.mode == "reference":
            return None          # playback: no solve this frame (its recorded solve cost is in the label)
        torch.cuda.synchronize()
        t = time.perf_counter()
        make_stepper(self.network, k, jacobi, 0.0)(self.ep)
        torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - t)

    def poke(self, poke):
        if self.mode == "reference":
            return               # a recording cannot be pushed
        if self.mode == "engine":
            b = self.engine.buffers
            dv = poke_velocity(b["x"], poke)
            b["v"].add_(dv)
            b["pv"].add_(dv)
        elif self.mode == "pbf":
            b = self.pbf.buffers
            b["v"].add_(poke_velocity(b["x"], poke))
        else:
            dv = poke_velocity(self.ep.x, poke)
            self.ep.v = self.ep.v + dv
            self.ep.previous_v = self.ep.previous_v + dv
            self.ep.prepare_step()

    # ------------------------------------------------------------------ dropped objects

    def drop(self, spec):
        """{"kind", "x", "y"} in sim metres. Never spawns inside the water: lifted above the local surface."""
        kind = spec.get("kind")
        if self.mode == "reference" or kind not in OBJECT_KINDS:
            return
        width, s = self.scene.tank_width, self.scene.spacing
        bound = OBJECT_SHAPES[kind]["bound"]
        x = float(np.clip(float(spec.get("x", width / 2)), bound, width - bound))
        positions = self.live_buffers()[0]
        near = (positions[:, 0] - x).abs() < bound + s
        top = float(torch.where(near, positions[:, 1], 0.0).max())
        y = float(np.clip(max(float(spec.get("y", DROP_TOP)), top + bound + s), bound, DROP_TOP))
        angle = self.rng.uniform(-math.pi, math.pi) if kind in SPIN_START else self.rng.uniform(-0.4, 0.4)
        self.bodies.add(kind, x, y, angle, self.rng.normal(0, 1.5))

    def step_objects(self):
        """Two-way coupling of the dropped objects with the fluid, after each fluid step (bodies2d)."""
        if self.mode not in ("engine", "torch", "pbf") or not len(self.bodies):
            return
        start = time.perf_counter()
        s, width = self.scene.spacing, self.scene.tank_width
        self.coupler = self.coupler or Coupler(CAPTURE_LOCK)
        if self.mode in ("engine", "pbf"):  # the engine's own buffers, in its permuted order (the pass is per particle)
            b = (self.engine if self.mode == "engine" else self.pbf).buffers
            x, v, pv = b["x"], b["v"], b["pv"]
        else:
            ep = self.ep
            x, v, pv = ep.x.clone(), ep.v.clone(), ep.previous_v.clone()
        previous = self.coupler.collect()   # last step's particle impulses, shell velocities and water line
        if previous is not None:
            self.bodies.step(1.0 / HZ, width, unpack(*previous, self.bodies.ids, s, OBJECT_COLUMN))
        if not len(self.bodies):
            return
        self.coupler.launch(x, v, pv, self.bodies.table_array(), self.bodies.ids, s, width, OBJECT_COLUMN)
        if self.mode == "torch":
            ep.x, ep.v, ep.previous_v = x, v, pv
            ep.prepare_step()
        self.objects_ms.append(1000 * (time.perf_counter() - start))

    def arrays(self):
        """(x, v, compression, isolated fraction) on the CPU in the original particle order. Spray particles
        (bench.isolated_fraction: < 2 neighbours within 1.5 spacings) carry compression -1, so the page can draw them
        apart from the liquid."""
        if self.mode == "reference":
            p = self.playback
            if p is None:
                x0, v0 = self.scene.initial_state(torch.Generator().manual_seed(SEED))
                return x0.numpy(), v0.numpy(), np.zeros(len(x0), np.float32), float("nan")
            i = self.frame % len(p["x"])
            return p["x"][i], p["v"][i], np.where(p["spray"][i], -1.0, p["c"][i]), float(p["isolated"][i])
        if self.mode == "engine":
            e = self.engine
            b = e.buffers
            x = b["x"]
            # isolated (bench.isolated_fraction): < 2 neighbours within 1.5 spacings. Exact from the engine's last
            # neighbour list (r < h = 2.6 spacings around a candidate that moved <= 0.5 spacing since).
            nb = b["nb"].view(e.maxn, e.n).long()
            valid = torch.arange(e.maxn, device=DEVICE)[:, None] < b["nbcnt"][None, :]
            close = ((x[nb] - x[None]).square().sum(-1) < (1.5 * self.scene.spacing) ** 2) & valid
            spray = (close.sum(0) < 2).float()
            isolated = spray.mean()
            if self.frame == 0:   # no neighbour list for this state yet (fresh start or reset)
                isolated = torch.full((), float("nan"), device=DEVICE)
                spray = torch.zeros_like(spray)
            # compression: max(C, 0) at the last iteration's candidate (engine `pres`)
            c = torch.where(e._original_order(spray) > 0, -1.0, e._original_order(b["pres"]))
            packed = torch.cat((e.positions(), e.velocities(), c[:, None], isolated.expand(e.n)[:, None]), 1)
        elif self.mode == "pbf":   # compression max(C, 0) at the last constraint iteration; spray flags from the frame
            e = self.pbf
            spray = e.spray()
            c = torch.where(spray > 0, -1.0, e.compression())
            isolated = spray.mean() if self.frame else torch.full((), float("nan"), device=DEVICE)
            packed = torch.cat((e.positions(), e.velocities(), c[:, None], isolated.expand(e.n)[:, None]), 1)
        else:
            ep = self.ep
            spray = spray_mask(ep.x, ep.scene.spacing)
            c = torch.where(spray, -1.0, ep.state_compression().clamp_min(0))
            packed = torch.cat((ep.x, ep.v, c[:, None], spray.float().mean().expand(ep.n)[:, None]), 1)
        packed = packed.cpu().numpy()
        return packed[:, 0:2], packed[:, 2:4], packed[:, 4], packed[0, 5]

    def label(self):
        if self.mode == "engine":
            return "PTX engine (CUDA graph)"
        if self.mode == "torch":
            return "PyTorch stepper (slow path)"
        if self.mode == "pbf":
            e = self.pbf
            return f"classical PBF ({e.substeps} substeps x {e.iterations} iterations, CUDA graph)"
        p = getattr(self, "playback", None)
        cost = f", recorded at {p['ms'] / 1000:.0f} s/step" if p else ""
        return f"EXACT REFERENCE (recorded playback{cost})"

    def send_frame(self):
        if self.spec is None or self.mode is None:
            return
        try:
            x, v, compression, isolated = self.arrays()
        except Exception as error:
            self.diverged, self.note = True, f"read failed: {error!r}"
            return
        finite = bool(np.isfinite(x).all() and np.isfinite(v).all())
        speed = np.linalg.norm(v, axis=1) if finite else np.zeros(len(x), np.float32)
        if not finite or float(speed.max(initial=0.0)) > 50.0:
            self.diverged, self.note = True, "diverged (non-finite or |v| > 50 m/s): press reset"
            x = np.nan_to_num(x)
        stats = self.stats.summary()
        spec = self.spec
        reference = spec["stepper"] == "reference"
        header = {
            "sim": self.slot, "n": int(len(x)), "frame": self.frame, "t": round(self.frame / HZ, 4),
            "mode": self.mode, "stepper": self.label(), "requested": spec["stepper"],
            "checkpoint": None if reference else spec["checkpoint"], "K": None if reference else spec["K"], "J": None if reference else spec.get("J", 0),
            **({"checkpoint": self.label(), "K": None, "J": None} if self.mode == "pbf" else {}),   # the page's tank caption
            "limit": bool(spec.get("limit")), "damp": spec.get("damp", 1.0),
            "scene": self.shared["scene"], "tank_width": self.scene.tank_width, "spacing": self.scene.spacing,
            "hz": HZ, "paused": self.shared["paused"], "fast": self.shared["fast"], "rate": self.shared.get("rate", 1.0),
            "lockstep": self.shared["lockstep"], "diverged": self.diverged, "note": self.note,
            "isolated": None if math.isnan(isolated) else round(float(isolated), 5), "max_comp": round(float(compression.max(initial=0.0)), 5),
            "mean_height": round(float(x[:, 1].mean()) if len(x) else 0.0, 4),
            "budget_ms": BUDGET_MS, **stats,
            "budget_pct": round(100 * stats["step_ms"] / BUDGET_MS, 1) if stats["step_ms"] is not None else None,
            "sim_speed": round(stats["steps_per_s"] / HZ, 3),
            "objects": self.bodies.describe(),
            "objects_ms": (round(sum(self.objects_ms) / len(self.objects_ms), 3)
                           if self.objects_ms and len(self.bodies) else None),
            "scenario": scenarios.viewer_header(self, HZ),   # scenarios: obstacles, material runs, recycling
        }
        self.publish(self.slot, encode_frame(header, x, compression, np.minimum(speed, 60000)))


# ---------------------------------------------------------------------------------------------- clients

class Hub:
    """Clients and frame conflation: each client gets the newest frame per tank, never a backlog."""

    def __init__(self):
        self.loop = None
        self.clients = {}
        self.latest = {}          # slot -> last frame, so a new or reloaded page sees paused tanks at once

    def publish(self, slot, message):   # called from runner threads
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._offer, slot, message)

    def _offer(self, slot, message):
        self.latest[slot] = message
        for slots, event in self.clients.values():
            slots[slot] = message
            event.set()

    def broadcast(self, text):
        for slots, event in self.clients.values():
            slots.setdefault("text", []).append(text)
            event.set()

    async def sender(self, ws):
        slots, event = self.clients[ws]
        while True:
            await event.wait()
            event.clear()
            for text in slots.pop("text", []):
                await ws.send(text)
            for slot in sorted(k for k in list(slots) if k != "text"):
                message = slots.pop(slot, None)
                if message is not None:
                    await ws.send(message)


class Controller:
    def __init__(self, hub):
        self.hub = hub
        self.catalog = scan_catalog()
        self.paths = catalog_paths(self.catalog)
        default = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT in self.paths else next(iter(self.paths))
        self.config = {"scene": "dambreak", "count": 1800, "paused": False, "fast": False, "rate": 1.0,
                       "lockstep": False, "slots": [{"stepper": "engine", "checkpoint": default, "K": 5}]}
        self.config["scenario"] = scenarios.NONE   # scenarios
        self.restore_config()
        self.runners = [Runner(i, hub.publish) for i in range(MAX_SLOTS)]
        self.scanning = False

    def shared(self):
        return {k: self.config[k] for k in ("scene", "count", "paused", "fast", "rate", "lockstep", "scenario")}   # scenarios

    def restore_config(self):
        """Last saved config (survives page reloads and server restarts); invalid or stale entries keep the default."""
        try:
            saved = json.loads(STATE_FILE.read_text())
        except (OSError, ValueError):
            return
        self.apply_settings(saved)
        slots = saved.get("slots")
        if isinstance(slots, list) and 1 <= len(slots) <= MAX_SLOTS:
            first = self.config["slots"][0]
            self.config["slots"] = [self.valid_slot(slot, first) for slot in slots if isinstance(slot, dict)] or [first]

    def save_config(self):
        STATE_FILE.write_text(json.dumps(self.config, indent=1))

    def apply_settings(self, values):
        allowed = {"scene": SCENE_KINDS, "count": COUNTS, "paused": (True, False), "fast": (True, False),
                   "rate": RATES, "lockstep": (True, False)}
        allowed["scenario"] = (scenarios.NONE,) + scenarios.NAMES   # scenarios
        scenarios.viewer_pick(self.config, values, ITERATIONS)      # scenarios: the scenario's default K
        for key, value in values.items():
            if key in allowed and value in allowed[key]:
                self.config[key] = value

    def retire_busy_references(self, changed):
        """A reference tank in the middle of a minutes-long exact solve cannot read its queue: replace it with a fresh
        runner so a new config or a reset takes effect now. The old thread finishes its solve, drops it and exits."""
        for i, runner in enumerate(self.runners):
            if runner.mode == "reference" and runner.stepping and changed(i):
                runner.retired = True
                runner.publish = lambda slot, message: None
                fresh = Runner(i, self.hub.publish)
                fresh.start()
                self.runners[i] = fresh
                print(json.dumps({"slot": i, "event": "retired_busy_reference"}), flush=True)

    def push_config(self):
        slots = self.config["slots"]
        shared = self.shared()
        self.retire_busy_references(lambda i: i >= len(slots) or slots[i] != self.runners[i].spec
                                    or any(shared[k] != self.runners[i].shared[k] for k in ("scene", "count")))
        LOCKSTEP.set_active(range(len(slots)))
        for i, runner in enumerate(self.runners):
            runner.commands.put(("config", dict(shared), dict(slots[i]) if i < len(slots) else None))

    def start(self):
        self.push_config()
        for runner in self.runners:
            runner.start()

    def config_message(self):
        return json.dumps({"type": "config", "config": self.config})

    def hello(self):
        return json.dumps({"type": "hello", "config": self.config, "catalog": self.catalog, "scenes": SCENE_KINDS,
                           "counts": COUNTS, "iterations": ITERATIONS, "steppers": STEPPERS, "max_slots": MAX_SLOTS,
                           "budget_ms": BUDGET_MS, "hz": HZ, "engine_error": ENGINE_IMPORT_ERROR,
                           "gpu": torch.cuda.get_device_name(),
                           "scenarios": scenarios.labels()})   # scenarios

    def valid_slot(self, slot, fallback):
        stepper = slot.get("stepper", fallback["stepper"])
        checkpoint = slot.get("checkpoint", fallback["checkpoint"])
        k = slot.get("K", fallback["K"])
        jacobi = slot.get("J", fallback.get("J", 0))
        limit = bool(slot.get("limit", fallback.get("limit", False)))
        damp = float(slot.get("damp", fallback.get("damp", 1.0)))
        if (stepper not in STEPPERS or k not in ITERATIONS or checkpoint not in self.paths or jacobi not in range(5)
                or not 0.9 <= damp <= 1.0):
            return fallback
        return {"stepper": stepper, "checkpoint": checkpoint, "K": k, "J": jacobi, "limit": limit, "damp": damp}

    async def rescan(self):
        if self.scanning:
            return
        self.scanning = True
        try:
            loop = asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                catalog = await loop.run_in_executor(pool, scan_catalog)
            self.catalog, self.paths = catalog, catalog_paths(catalog)
            self.hub.broadcast(json.dumps({"type": "catalog", "catalog": catalog}))
        finally:
            self.scanning = False

    def handle(self, message):
        """{"cmd": "set", scene|count|paused|fast|rate|lockstep: value} | {"cmd": "slots", "slots": [{stepper, checkpoint, K}]}
        | {"cmd": "reset"} | {"cmd": "step"} | {"cmd": "poke", x, y, vx, vy, r, blast, strength} | {"cmd": "rescan"}
        | {"cmd": "drop", "kind": ball|stone|crate|log, x, y, "tank": i|"all"} | {"cmd": "clear_objects"}"""
        command = json.loads(message)
        cmd = command.get("cmd")
        if cmd == "set":
            self.apply_settings(command)
            self.save_config()
            self.push_config()
            self.hub.broadcast(self.config_message())
        elif cmd == "slots":
            wanted = command.get("slots") or []
            if 1 <= len(wanted) <= MAX_SLOTS:
                old = self.config["slots"]
                self.config["slots"] = [self.valid_slot(s, old[i] if i < len(old) else old[0])
                                        for i, s in enumerate(wanted)]
                self.save_config()
                self.push_config()
            self.hub.broadcast(self.config_message())
        elif cmd == "reset":
            self.retire_busy_references(lambda i: True)
            self.push_config()
            for runner in self.runners:
                runner.commands.put(("reset",))
        elif cmd == "step":
            self.config["paused"] = True
            self.save_config()
            self.push_config()
            for runner in self.runners:
                runner.commands.put(("step",))
            self.hub.broadcast(self.config_message())
        elif cmd == "poke":
            for runner in self.runners:
                runner.commands.put(("poke", command))
        elif cmd == "drop":
            tank, active = command.get("tank", "all"), len(self.config["slots"])
            targets = range(active) if tank == "all" else [tank] if isinstance(tank, int) and 0 <= tank < active else []
            for i in targets:
                self.runners[i].commands.put(("drop", command))
        elif cmd == "clear_objects":
            for runner in self.runners:
                runner.commands.put(("clear_objects",))
        elif cmd == "rescan":
            asyncio.get_running_loop().create_task(self.rescan())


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
        hub.clients[ws] = ({slot: hub.latest[slot] for slot in range(len(controller.config["slots"])) if slot in hub.latest},
                           asyncio.Event())
        hub.clients[ws][1].set()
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
        print(json.dumps({"event": "listening", "url": f"http://localhost:{PORT}",
                          "checkpoints": len(controller.paths)}), flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
