"""Scenario gallery: fluid set-ups beyond the dam break, built from the optional scene terms in fluid.py.

Each scenario is a Scene (tank, fluid blocks, obstacles, materials) plus, for continuous flows, a recycler that moves
particles from drain boxes back to an inlet (the particle count stays fixed, as the PTX engine needs), and display
hints for the viewer (obstacle styles). Every dimension is in metres; the viewer's tank is 1.1 m tall.

    scenario = make("pipe", count=5000, hz=60)      # Scenario; scenario.scene is ready for Episode / FluidEngine
    recycler = Recycler(scenario, device)           # None-safe: only for scenarios with a "recycle" spec
    recycler.apply(x, v, previous_v)                # after each step, in place

Training (sim/train.py --scenarios obstacles,mass): random_obstacles / random_materials randomize scenes of the same
families for the fleet.
"""

from dataclasses import dataclass, field, replace
import math
import random

import torch

from fluid import MATERIALS, Scene, obstacle_rows

BASE_DT = 1.0 / 200.0
JITTER = 0.05
LID = 1.1          # the viewer's tank height: every scenario gets a solid lid there, so nothing leaves the tank
OIL, WATER, HONEY = (next(i for i, m in enumerate(MATERIALS) if m[0] == name) for name in ("oil", "water", "honey"))


@dataclass
class Scenario:
    name: str
    label: str
    description: str
    scene: Scene
    recycle: dict | None = None          # {"drains": [(x0, y0, x1, y1)], "inlet": (x0, y0, x1, y1), "velocity": (vx, vy),
                                         #  "rows": slot rows along the velocity (default 1)}
    styles: tuple = ()                   # per obstacle: "solid" | "pipe" | "paddle" (viewer look)
    notes: list = field(default_factory=list)
    K: int = 10                          # default stepper: learned iterations + classical Jacobi finish per step
    jacobi: int = 1
    settles: bool = False                # the liquid ends at rest at one level (no inflow, no moving walls, no sealed
                                         # pockets): the viewer's settled level / rest line applies

    @property
    def moving(self) -> bool:
        return any(len(o) > 6 and o[6] for o in self.scene.obstacles)

    def obstacles_at(self, t: float) -> torch.Tensor:
        return obstacle_rows(self.scene.obstacles, t)

    def header(self, t: float) -> dict:
        """Frame-header description for the viewer: obstacles at time t, material runs (original particle order)."""
        rows = self.obstacles_at(t).tolist() if self.scene.obstacles else []
        obstacles = [{"kind": ("box", "capsule")[int(r[0])], "p": [round(v, 5) for v in r[1:]],
                      "style": self.styles[i] if i < len(self.styles) else "solid"} for i, r in enumerate(rows)]
        if not hasattr(self, "_runs"):
            self._runs = self.material_runs()
        return {"name": self.name, "label": self.label, "obstacles": obstacles, "materials": self._runs,
                "moving": self.moving, "recycle": self.recycle is not None, "settles": self.settles,
                "inlet": list(self.recycle["inlet"]) if self.recycle else None,
                "inlet_velocity": list(self.recycle["velocity"]) if self.recycle else None}

    def material_runs(self) -> list:
        """[[count, material name], ...] runs over the particles (None: all water)."""
        material = self.scene.particle_materials()
        if material is None:
            return None
        runs, values = [], material.tolist()
        for m in values:
            if runs and runs[-1][1] == MATERIALS[m][0]:
                runs[-1][0] += 1
            else:
                runs.append([1, MATERIALS[m][0]])
        return runs


def _scene(tank, blocks, spacing, *, obstacles=(), materials=(), viscosity=0.0, immiscibility=0.0):
    lid = box(-1.0, LID, tank + 1.0, LID + 1.0)     # last obstacle; outside the drawn tank, so the viewer skips it
    return Scene(tank_width=tank, blocks=blocks, spacing=spacing, dt=BASE_DT, viscosity=viscosity, jitter=JITTER,
                 obstacles=tuple(obstacles) + (lid,), block_materials=tuple(materials), immiscibility=immiscibility)


def box(x0, y0, x1, y1, motion=None):
    """Axis-aligned solid box from its corners."""
    return ("box", (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0) + ((motion,) if motion else ())


def capsule(x0, y0, x1, y1, radius):
    return ("capsule", x0, y0, x1, y1, radius)


# ------------------------------------------------------------------------------------------------ the gallery
# Builders take the lattice spacing and return a Scenario at the base time step (BASE_DT, physical stiffness).

def gravity_pipe(s):
    """High reservoir on a shelf, a sloping pipe from its bottom corner into a lower basin; drains until the two free
    surfaces stand level. The pipe floor is the top face of a solid wedge (no sealed pocket under the pipe)."""
    a, b, bore, r = (0.43, 0.45), (0.92, 0.04), 0.085, 0.025
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    u = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)        # down the pipe
    n = (-u[1], u[0])                                         # up, out of the pipe floor
    wedge_half = 0.25
    centre = ((a[0] + b[0]) / 2 - n[0] * wedge_half, (a[1] + b[1]) / 2 - n[1] * wedge_half)
    off = bore + r                                            # roof centre line above the floor
    obstacles = [
        box(0.0, 0.0, 0.43, 0.45),                            # shelf under the reservoir
        box(0.43, 0.55, 0.50, 1.1),                           # reservoir's right wall, open at the bottom
        ("box", *centre, length / 2 + 0.1, wedge_half, math.atan2(u[1], u[0])),   # pipe floor (wedge top face)
        capsule(a[0] + off * n[0], a[1] + off * n[1], b[0] + off * n[0], b[1] + off * n[1], r),   # pipe roof
    ]
    blocks = [(0.0, 0.45, 0.43, 0.4, 0.0, 0.0)]
    return Scenario("pipe", "Gravity-fed pipe",
                    "A high reservoir on a shelf drains through a sloping pipe into the basin below.",
                    _scene(1.2, blocks, s, obstacles=obstacles), styles=("solid", "solid", "solid", "pipe"), settles=True)


def oil_water(s):
    """Oil (0.8) under water: the light layer breaks up (Rayleigh-Taylor), rises and floats on top."""
    blocks = [(0.0, 0.0, 1.0, 0.22, 0.0, 0.0), (0.0, 0.22, 1.0, 0.22, 0.0, 0.0)]
    return Scenario("oil_water", "Oil under water",
                    "Oil (density 0.8) starts below the water, breaks up and rises to float as a layer.",
                    _scene(1.0, blocks, s, materials=(OIL, WATER), immiscibility=IMMISCIBILITY), settles=True)


def oil_mixed(s):
    """Stripes of oil and water: they separate into two layers."""
    stripes = 8
    blocks = [(i / stripes, 0.0, 1.0 / stripes, 0.44, 0.0, 0.0) for i in range(stripes)]
    return Scenario("oil_mixed", "Oil and water, mixed",
                    "Alternating columns of oil and water separate: the oil floats up into one layer.",
                    _scene(1.0, blocks, s, materials=tuple(OIL if i % 2 else WATER for i in range(stripes)),
                           immiscibility=IMMISCIBILITY), settles=True)


def u_tube(s):
    """Communicating vessels: uneven levels equalize through the bottom connection, with a damped oscillation."""
    obstacles = [box(0.30, 0.13, 0.60, 1.1)]
    blocks = [(0.0, 0.0, 0.30, 0.6, 0.0, 0.0), (0.30, 0.0, 0.30, 0.13, 0.0, 0.0), (0.60, 0.0, 0.30, 0.15, 0.0, 0.0)]
    return Scenario("u_tube", "U-tube", "Two arms joined at the bottom: the levels swing and settle equal.",
                    _scene(0.9, blocks, s, obstacles=obstacles), settles=True)


def sluice(s):
    """A dam with a gap under its gate: a jet shoots out downstream; recycled, so the reservoir stays full."""
    obstacles = [box(0.50, 0.07, 0.56, 1.1)]
    blocks = [(0.0, 0.0, 0.5, 0.5, 0.0, 0.0)]
    recycle = {"drains": [(1.47, 0.0, 1.6, 0.4)], "inlet": (0.05, 0.8, 0.45, 0.8), "velocity": (0.0, -1.0),
               "rows": 3}
    return Scenario("sluice", "Sluice gate",
                    "Water jets under a gate; the outflow is recycled into the reservoir from above.",
                    _scene(1.6, blocks, s, obstacles=obstacles), recycle=recycle)


def weir(s):
    """Inflow fills an upper basin, spills over a lip and falls into a lower pool (recycled from the pool's drain)."""
    obstacles = [box(0.0, 0.0, 0.75, 0.40), box(0.69, 0.40, 0.75, 0.47)]
    blocks = [(0.0, 0.40, 0.69, 0.07, 0.0, 0.0), (0.75, 0.0, 0.85, 0.16, 0.0, 0.0)]
    recycle = {"drains": [(1.30, 0.0, 1.6, 0.05)], "inlet": (0.02, 0.56, 0.02, 0.66), "velocity": (0.9, 0.0),
               "rows": 3}
    return Scenario("weir", "Weir and waterfall",
                    "Inflow overtops a weir and falls into a lower pool; a floor drain feeds the inlet again.",
                    _scene(1.6, blocks, s, obstacles=obstacles), recycle=recycle)


def fountain(s):
    """An upward jet from a nozzle on a pedestal; the pool's floor drain feeds the nozzle."""
    obstacles = [box(0.55, 0.0, 0.65, 0.24)]
    blocks = [(0.0, 0.0, 0.55, 0.14, 0.0, 0.0), (0.65, 0.0, 0.55, 0.14, 0.0, 0.0)]
    recycle = {"drains": [(0.0, 0.0, 0.4, 0.035), (0.8, 0.0, 1.2, 0.035)],
               "inlet": (0.585, 0.255, 0.615, 0.255), "velocity": (0.0, 3.0), "rows": 8}   # a solid column
    return Scenario("fountain", "Fountain", "A jet from a nozzle in the pedestal rises, falls back and is recycled.",
                    _scene(1.2, blocks, s, obstacles=obstacles), recycle=recycle)


GENTLE_STROKE = 0.03   # m: piston theory gives wave height H ~ 0.05 m in the 0.24 m deep tank (H/h ~ 0.2, no breaking)


def wave_tank(s, stroke=0.10, name="wave_tank", label="Wave tank",
              description="A piston paddle drives waves that break on a sloping beach."):
    """A piston paddle (amplitude `stroke`, period 1.2 s) makes waves that run up a sloping beach. The default 10 cm
    stroke makes near-breaking waves (H/h ~ 0.7)."""
    angle = math.atan2(0.4, 0.8)
    # the paddle reaches below the floor: with its bottom face at y = 0, a floor particle it overtakes is nearer that
    # face than the front one, so the clamp projected it under the paddle (y = 0) where it stayed, swept and crushed
    paddle = box(0.05, -0.3, 0.11, 0.62, {"dx": stroke, "period": 1.2})
    beach = ("box", 1.5, 0.0, 0.62, 0.2, angle)
    blocks = [(0.17, 0.0, 1.63, 0.24, 0.0, 0.0)]
    return Scenario(name, label, description, _scene(1.8, blocks, s, obstacles=[paddle, beach]),
                    styles=("paddle", "solid"))


def wave_tank_gentle(s):
    """The wave tank with a short stroke: coherent, non-breaking waves for the wave-transmission score."""
    return wave_tank(s, GENTLE_STROKE, "wave_tank_gentle", "Gentle wave tank",
                     "A short piston stroke drives coherent waves that run up a sloping beach.")


def hourglass(s):
    """Water drains through the neck of a two-bulb hourglass."""
    r = 0.02
    obstacles = [capsule(0.0, 0.80, 0.36, 0.56, r), capsule(0.8, 0.80, 0.44, 0.56, r),     # neck 4 cm wide
                 capsule(0.36, 0.54, 0.0, 0.30, r), capsule(0.44, 0.54, 0.8, 0.30, r)]
    blocks = [(0.0, 0.83, 0.8, 0.2, 0.0, 0.0)]
    return Scenario("hourglass", "Hourglass", "The upper bulb drains through a narrow neck into the lower bulb.",
                    _scene(0.8, blocks, s, obstacles=obstacles), styles=("pipe",) * 4)


def honey_water(s):
    """Two dam breaks side by side, honey (high viscosity) on the left, water on the right."""
    obstacles = [box(0.78, 0.0, 0.82, 1.1)]
    blocks = [(0.0, 0.0, 0.26, 0.5, 0.0, 0.0), (0.82, 0.0, 0.26, 0.5, 0.0, 0.0)]
    return Scenario("honey_water", "Honey vs water",
                    f"Same dam break in two chambers: honey (viscosity {MATERIALS[HONEY][2]:g}/s) and water.",
                    _scene(1.6, blocks, s, obstacles=obstacles, materials=(HONEY, WATER)), settles=True)


IMMISCIBILITY = 0.0
BUILDERS = {
    "pipe": gravity_pipe, "oil_water": oil_water, "oil_mixed": oil_mixed, "u_tube": u_tube, "sluice": sluice,
    "weir": weir, "fountain": fountain, "wave_tank": wave_tank, "hourglass": hourglass, "honey_water": honey_water,
}
NAMES = tuple(BUILDERS)   # the gallery: the viewer's picker and train.py --scenarios draw from these
BUILDERS["wave_tank_gentle"] = wave_tank_gentle   # bench scene (by name: energy_bench --scenes); kept out of NAMES so
                                                  # train.py's gallery draw is unchanged


def fluid_area(name) -> float:
    return sum(w * h for _, _, w, h, _, _ in BUILDERS[name](0.01).scene.blocks)


def make(name, count, hz=None) -> Scenario:
    """Scenario with the lattice spacing that gives about `count` particles (before obstacle sites are dropped), at
    `hz` with the physical stiffness kept (sweep.scene_at), or at the base 200 Hz."""
    spacing = math.sqrt(fluid_area(name) / count)
    sites = len(BUILDERS[name](spacing).scene.initial_state(torch.Generator().manual_seed(0))[0])
    scenario = BUILDERS[name](spacing * math.sqrt(sites / count))   # obstacles drop sites: one correction pass
    if hz:
        from sweep import scene_at
        scenario.scene = scene_at(scenario.scene, hz)
    return scenario


def labels() -> list:
    return [[name, BUILDERS[name](0.02).label] for name in NAMES]


# ------------------------------------------------------------------------------------------------ recycling

class Recycler:
    """Drain -> inlet recycling for continuous flows. After a step, particles inside any drain box are moved onto free
    inlet slots (lattice rows along the inlet segment, "rows" of them stacked along the inlet velocity so a fast jet
    leaves a solid column; a slot is free when no particle is within 0.9 spacing), with the inlet velocity. At most one
    particle per free slot per step, so the emitted rows never overlap."""

    def __init__(self, scenario: Scenario, device):
        spec, s = scenario.recycle, scenario.scene.spacing
        self.spacing = s
        x0, y0, x1, y1 = spec["inlet"]
        length = math.hypot(x1 - x0, y1 - y0)
        slots = max(1, int(length / s) + 1)
        t = (torch.arange(slots, dtype=torch.float32) + 0.5) / slots if length > 0 else torch.zeros(1)
        row = torch.stack((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t), 1)
        vx, vy = spec["velocity"]
        along = torch.tensor([vx, vy]) * (s / max(math.hypot(vx, vy), 1e-9))
        self.slots = torch.cat([row + k * along for k in range(spec.get("rows", 1))]).to(device)
        self.drains = torch.tensor(spec["drains"], dtype=torch.float32, device=device)
        self.velocity = torch.tensor(spec["velocity"], dtype=torch.float32, device=device)
        self.moved = 0

    @torch.no_grad()
    def apply(self, x, v, previous_v, *history):
        """In place on (n, 2) tensors (any particle order); history tensors (last gradient, update) are zeroed for the
        moved particles. Returns the number moved."""
        d = self.drains
        inside = ((x[:, None, 0] >= d[None, :, 0]) & (x[:, None, 1] >= d[None, :, 1])
                  & (x[:, None, 0] <= d[None, :, 2]) & (x[:, None, 1] <= d[None, :, 3])).any(1)
        free = torch.cdist(self.slots, x).min(1).values > 0.9 * self.spacing
        count = int(torch.minimum(inside.sum(), free.sum()))
        if count == 0:
            return 0
        chosen = inside.nonzero().flatten()[:count]
        targets = self.slots[free.nonzero().flatten()[:count]]
        x[chosen] = targets
        v[chosen] = self.velocity
        previous_v[chosen] = self.velocity
        for h in history:
            h[chosen] = 0
        self.moved += count
        return count


# ------------------------------------------------------------------------------------------------ training scenes

def random_obstacles(rng: random.Random, tank: float, spacing: float) -> tuple:
    """1-3 random solids (boxes, slanted boxes, capsules) at least 3 spacings thick, kept clear of the floor's centre
    so most fluid stays connected."""
    out = []
    for _ in range(rng.randint(1, 3)):
        thick = max(3 * spacing, rng.uniform(0.03, 0.12))
        if rng.random() < 0.5:
            cx, cy = rng.uniform(0.1, 0.9) * tank, rng.uniform(0.05, 0.6)
            hw, hh = rng.uniform(thick, 0.25 * tank), thick
            if rng.random() < 0.5:
                hw, hh = hh, rng.uniform(thick, 0.4)
            out.append(("box", cx, cy, hw, hh, rng.uniform(-0.6, 0.6) if rng.random() < 0.4 else 0.0))
        else:
            x0, y0 = rng.uniform(0, tank), rng.uniform(0.05, 0.6)
            a, length = rng.uniform(-math.pi, math.pi), rng.uniform(0.1, 0.5)
            out.append(("capsule", x0, y0, x0 + length * math.cos(a), y0 + length * math.sin(a), thick / 2))
    return tuple(out)


def random_materials(rng: random.Random, blocks: list) -> tuple:
    """Per-block material: water or oil, at least one of each when there are two or more blocks."""
    ids = [rng.choice((WATER, OIL)) for _ in blocks]
    if len(ids) > 1 and len(set(ids)) == 1:
        ids[rng.randrange(len(ids))] = OIL if ids[0] == WATER else WATER
    return tuple(ids)


def split_layers(rng: random.Random, blocks: list) -> list:
    """Split each block into 1-3 horizontal layers (so a single pool can become oil under water)."""
    out = []
    for x0, y0, w, h, vx, vy in blocks:
        layers = rng.randint(1, 3)
        for k in range(layers):
            out.append((x0, y0 + k * h / layers, w, h / layers, vx, vy))
    return out


# ------------------------------------------------------------------------------------------------ viewer3d hooks
# viewer3d/server.py calls these (marked "# scenarios" there) with a tank Runner: its scene_key is (scenario name or
# scene kind, particle count), its stepper is runner.engine (PTX engine) or runner.ep (PyTorch Episode).

NONE = "none"


def viewer_kind(shared) -> str:
    """The Runner's scene kind: the picked scenario, else the plain scene."""
    name = shared.get("scenario", NONE)
    return name if name in BUILDERS else shared["scene"]


def viewer_state(runner, hz):
    """(Scenario or None, Recycler or None) of the runner's current scene, cached on the runner."""
    cached = getattr(runner, "scenario_cache", None)
    if cached is None or cached[0] != runner.scene_key:
        kind, count = runner.scene_key or (None, None)
        scenario = make(kind, count, hz) if kind in BUILDERS else None
        recycler = Recycler(scenario, torch.device("cuda")) if scenario and scenario.recycle else None
        runner.scenario_cache = cached = (runner.scene_key, scenario, recycler)
    return cached[1], cached[2]


def viewer_before_step(runner, hz):
    """Moving obstacles: set their pose at the end of the coming step."""
    scenario, _ = viewer_state(runner, hz)
    if scenario is None or not scenario.moving or runner.mode not in ("engine", "torch"):
        return
    rows = scenario.obstacles_at((runner.frame + 1) / hz)
    if runner.mode == "engine":
        runner.engine.set_obstacles(rows)
    else:
        runner.ep.node_fields().set_obstacles(rows)


def viewer_after_step(runner, hz):
    """Recycling (drain -> inlet) after a step."""
    _, recycler = viewer_state(runner, hz)
    if recycler is None or runner.mode not in ("engine", "torch"):
        return
    if runner.mode == "engine":
        b = runner.engine.buffers
        recycler.apply(b["x"], b["v"], b["pv"], b["lg"], b["lu"])
    else:
        ep = runner.ep
        if recycler.apply(ep.x, ep.v, ep.previous_v, ep.history.last_gradient, ep.history.last_update):
            ep.prepare_step()


def viewer_header(runner, hz):
    """Frame-header entry "scenario" (None for a plain scene)."""
    scenario, recycler = viewer_state(runner, hz)
    if scenario is None:
        return None
    return scenario.header(runner.frame / hz) | {"recycled": recycler.moved if recycler else None,
                                                  "description": scenario.description}


def viewer_jacobi(runner, hz) -> int:
    """Classical Jacobi iterations after the learned ones in each step: the scenario's default (0 for a plain scene)."""
    scenario, _ = viewer_state(runner, hz)
    return scenario.jacobi if scenario is not None else 0


def viewer_pick(config, values, iterations):
    """Settings hook: picking a scenario sets every tank's K to the scenario's default (the K picker can change it
    afterwards); the Jacobi finish follows the scenario (viewer_jacobi)."""
    name = values.get("scenario")
    if name in BUILDERS and name != config.get("scenario"):
        k = BUILDERS[name](0.02).K
        if k in iterations:
            for slot in config["slots"]:
                slot["K"] = k
