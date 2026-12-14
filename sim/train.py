# Portions adapted from NeDO (https://github.com/zhojyu/nedo, commit 8124a20), Copyright the NeDO authors,
# licensed under the Apache License 2.0 (licenses/NeDO-Apache-2.0.txt). Modified for 2D particle fluids.
"""Self-supervised training of the learned fluid optimizer (NeDO's recipe).

Loss = energy after one learned update (or, with --unroll-step, after every iteration of a whole time step). No
simulation data, no unrolling across frames. A pool of episodes advances
on the network's own updates; longer horizons unlock over time (with caps on how many long ones run);
the incompressibility stiffness ramps up log-linearly; scenes and materials are randomized.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import time

import torch

from fluid import Scene, obstacle_rows
import scenarios
from optimizer import LearnedOptimizer
from solver import Episode, accept_learned, jacobi_iteration, learned_iteration, unrolled_step

CONFIG = {
    "steps": 30000,
    "pool_size": 16,
    "batch_size": 8,
    "iteration_budgets": [5, 10, 20],
    "hz_range": [100, 400],           # time steps sampled log-uniform between 1/hz_max and 1/hz_min
    "horizons": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
    "horizon_caps": {128: 3, 256: 2, 512: 2, 1024: 2, 2048: 2},   # 1024/2048 capped since round 6
    "horizon_unlock_steps": 1500,
    "horizon_max_active": 7,
    "stiffness_scale_start": 0.01,
    "stiffness_ramp_fraction": 0.3,
    "lr": 3e-4,
    "lr_final": 1e-6,
    "warmup_steps": 500,
    "weight_decay": 1e-6,
    "max_particles": 2000,
    "augmented_probability": 0.0,
    "viscous_probability": 0.5,
    "scenarios": [],                  # extra scene terms (--scenarios): "obstacles", "mass"; empty = the original scenes
    "scenario_probability": 0.5,      # chance per scene of each enabled term
    "seed": 317,
    # Round-5 options (review/round5-synthesis.md); all off by default, saved with every checkpoint.
    "terminal_weight": 1.0,
    "train_jacobi": 0,
    "reset_history": False,
    "residual_gate": 0.0,
    "gate_neighborhood": False,
    "terminal_work_loss": 0.0,
    "unroll_step": False,
    "diss_weight": 0.0,
    "norm_floor": 0.0,
    "preconditioned": False,
    "force_features": "",             # --force-features basic|full: force terms as steps, state, cell balance
    "variety": False,
    "variety_gallery": 0.35,          # --variety: chance of a gallery scene (scenarios.BUILDERS, rescaled / mirrored)
    "variety_disturbed": 0.3,         # --variety: chance an episode gets mid-episode pokes / kicks / drops
    "variety_poke_rate": 1.5,         # --variety: disturbances per simulated second in a disturbed episode
    "k_water": 0.0,                   # --k-water: physical density stiffness k (m^2/s^2); 0 = the ratio sampler
    "mode_prob": 0.0,                 # --mode-prob: share of --variety scenes that are long-wavelength mode scenes
}


def stiffness_ratio(rng: random.Random, dt, spacing):
    """Density stiffness ratio R = k dt^2 / s^2. With --k-water, k is that physical value at every spacing and dt
    (round 6: the ratio sampler gives k depending on resolution and excludes base R < 300); else R is sampled
    log-uniform in [3e2, 1e4] as if at 200 Hz, so changing dt keeps the same fluid."""
    if CONFIG["k_water"]:
        return CONFIG["k_water"] * dt * dt / (spacing * spacing)
    return math.exp(rng.uniform(math.log(3e2), math.log(1e4))) * (200 * dt) ** 2


def random_scene(rng: random.Random) -> Scene:
    """Dam breaks, resting pools, drops onto pools, double dams and sloshing pools."""
    tank = rng.uniform(0.8, 2.4)
    spacing = rng.uniform(0.01, 0.03)
    budget = CONFIG["max_particles"] * spacing * spacing      # fluid area we can afford
    kind = rng.choice(["dambreak", "pool", "drop", "double", "slosh"])

    def block(x0, y0, w, h, vx=0.0, vy=0.0):
        return (x0, y0, max(w, 2 * spacing), max(h, 2 * spacing), vx, vy)

    if kind == "dambreak":
        w = rng.uniform(0.15, 0.5) * tank
        h = min(rng.uniform(0.2, 1.0), budget / w)
        x0 = 0.0 if rng.random() < 0.5 else tank - w
        blocks = [block(x0, 0.0, w, h)]
    elif kind == "pool":
        h = min(rng.uniform(0.05, 0.6), budget / tank)
        blocks = [block(0.0, 0.0, tank, h)]
    elif kind == "slosh":
        h = min(rng.uniform(0.05, 0.4), budget / tank)
        blocks = [block(0.0, 0.0, tank, h, rng.uniform(-1.5, 1.5), 0.0)]
    elif kind == "drop":
        pool_h = min(rng.uniform(0.05, 0.3), 0.6 * budget / tank)
        drop_w = rng.uniform(0.1, 0.4) * tank
        drop_h = min(rng.uniform(0.1, 0.4), 0.4 * budget / drop_w)
        x0 = rng.uniform(0, tank - drop_w)
        blocks = [block(0.0, 0.0, tank, pool_h),
                  block(x0, pool_h + rng.uniform(0.1, 0.6), drop_w, drop_h, 0.0, rng.uniform(-2.0, 0.0))]
    else:
        w = rng.uniform(0.1, 0.3) * tank
        h = min(rng.uniform(0.2, 0.8), 0.5 * budget / w)
        blocks = [block(0.0, 0.0, w, h), block(tank - w, 0.0, w, h)]
    viscous = rng.random() < CONFIG["viscous_probability"]
    dt = 1 / math.exp(rng.uniform(math.log(CONFIG["hz_range"][0]), math.log(CONFIG["hz_range"][1])))
    if CONFIG["variety"]:
        return variety_scene(rng, tank, spacing, blocks, viscous, dt)
    extras = {}   # sim/scenarios.py terms; no extra random draws when CONFIG["scenarios"] is empty
    if "mass" in CONFIG["scenarios"] and rng.random() < CONFIG["scenario_probability"]:
        blocks = scenarios.split_layers(rng, blocks)
        extras["block_materials"] = scenarios.random_materials(rng, blocks)
        extras["immiscibility"] = scenarios.IMMISCIBILITY
    if "obstacles" in CONFIG["scenarios"] and rng.random() < CONFIG["scenario_probability"]:
        extras["obstacles"] = scenarios.random_obstacles(rng, tank, spacing)
    return Scene(
        tank_width=tank, blocks=blocks, spacing=spacing,
        dt=dt,
        # physical stiffness k = ratio s^2/dt^2 sampled as if at 200 Hz, so changing dt keeps the same fluid
        stiffness_ratio=stiffness_ratio(rng, dt, spacing),
        wall_ratio=1e3 * (200 * dt) ** 2,   # physical wall stiffness, as sweep.scene_at evaluates it
        viscosity=math.exp(rng.uniform(math.log(0.1), math.log(10.0))) if viscous else 0.0,
        augmented=rng.random() < CONFIG["augmented_probability"],
        jitter=rng.uniform(0.0, 0.05),     # small: large jitter stores elastic energy that explodes (Astra)
        **extras,
    )


@dataclass
class TrainScene(Scene):
    """A --variety scene: a Scene plus what the training loop does between steps."""
    recycle: dict | None = None        # scenarios.Recycler spec (drains -> inlet), in this scene's coordinates
    disturbed: bool = False            # random pokes / kicks / drops during the episode


def _transform_obstacle(o, scale, mirror, tank):
    """A scenarios obstacle tuple scaled about the origin and optionally mirrored in x (x -> tank - x)."""
    kind, values, rest = o[0], [v * scale for v in o[1:5]], list(o[5:])
    if kind == "box":
        if mirror:
            values[0] = tank - values[0]
            rest[0] = -rest[0]
        if len(rest) > 1 and rest[1]:
            dx = scale * rest[1].get("dx", 0.0)
            rest[1] = dict(rest[1], dx=-dx if mirror else dx, dy=scale * rest[1].get("dy", 0.0))
    else:
        rest[0] = rest[0] * scale
        if mirror:
            values[0], values[2] = tank - values[0], tank - values[2]
    return (kind, *values, *rest)


def gallery_scene(rng: random.Random, spacing):
    """A scenarios.py gallery set-up, uniformly scaled by 0.75-1.25 and mirrored with probability 1/2. Builders only
    take the spacing, so the randomization is applied here to the built Scene (blocks, obstacles, recycle boxes)."""
    name = rng.choice(scenarios.NAMES)
    scale = rng.uniform(0.75, 1.25)
    spacing = max(spacing, math.sqrt(scenarios.fluid_area(name) * scale * scale / CONFIG["max_particles"]))
    built = scenarios.BUILDERS[name](spacing)
    scene, mirror = built.scene, rng.random() < 0.5
    tank = scene.tank_width * scale
    blocks = []
    for x0, y0, w, h, vx, vy in scene.blocks:
        x0, y0, w, h = x0 * scale, y0 * scale, w * scale, h * scale
        blocks.append((tank - x0 - w, y0, w, h, -vx, vy) if mirror else (x0, y0, w, h, vx, vy))
    obstacles = tuple(_transform_obstacle(o, scale, mirror, tank) for o in scene.obstacles)
    recycle = None
    if built.recycle:
        def area(b):   # drain box (x0, y0, x1, y1)
            x0, y0, x1, y1 = (v * scale for v in b)
            return (tank - x1, y0, tank - x0, y1) if mirror else (x0, y0, x1, y1)
        x0, y0, x1, y1 = (v * scale for v in built.recycle["inlet"])   # inlet: a segment (x0, y0) -> (x1, y1)
        vx, vy = built.recycle["velocity"]
        recycle = dict(built.recycle, drains=[area(d) for d in built.recycle["drains"]],
                       inlet=(tank - x0, y0, tank - x1, y1) if mirror else (x0, y0, x1, y1),
                       velocity=(-vx if mirror else vx, vy))
    return tank, spacing, blocks, obstacles, scene.block_materials, scene.immiscibility, recycle


def _snap(value, spacing):
    return max(1, round(value / spacing)) * spacing


def mode_scene(rng: random.Random, spacing):
    """--mode-prob (round 6): a scene dominated by one long-wavelength pressure mode, the ones the learned solver
    leaves unconverged (waves die, U-tube levels never cross). Returns (tank, spacing, blocks, obstacles).
      perturbed  a pool whose surface is a sine (depth 0.08-0.4 m, wavelength 0.2-1 tank, amplitude 10-50% depth)
      tilted     a pool with a planar tilted surface (end-to-end drop up to 80% of the depth)
      wave       a piston paddle (stroke 3-12 cm, period 0.6-2 s) in a 0.12-0.35 m deep tank, a beach half the time
      utube      two arms (15-35% of the tank each) with unequal levels, joined under a divider by a throat 4 spacings
                 to 0.2 m high
    The spacing grows if needed to stay within --max-particles; block edges sit on the lattice (no overlaps)."""
    kind = rng.choice(("perturbed", "tilted", "wave", "utube"))
    obstacles = ()
    if kind in ("perturbed", "tilted"):
        tank, depth = rng.uniform(0.8, 2.4), rng.uniform(0.08, 0.4)
        if kind == "perturbed":
            wavelength, amplitude, phase = rng.uniform(0.2, 1.0) * tank, rng.uniform(0.1, 0.5) * depth, \
                rng.uniform(0, 2 * math.pi)
            height = lambda x: depth + amplitude * math.sin(2 * math.pi * x / wavelength + phase)   # noqa: E731
        else:
            drop = rng.uniform(-0.8, 0.8) * depth
            height = lambda x: depth + drop * (x / tank - 0.5)   # noqa: E731
        spacing = max(spacing, math.sqrt(tank * depth * 1.3 / CONFIG["max_particles"]))
        column = 4 * spacing
        columns = max(4, int(tank / column))
        tank = columns * column
        blocks = [(i * column, 0.0, column, _snap(max(height((i + 0.5) * column), 2 * spacing), spacing), 0.0, 0.0)
                  for i in range(columns)]
    elif kind == "wave":
        tank, depth = rng.uniform(1.2, 2.4), rng.uniform(0.12, 0.35)
        stroke, period = rng.uniform(0.03, 0.12), rng.uniform(0.6, 2.0)
        spacing = max(spacing, math.sqrt(tank * depth / CONFIG["max_particles"]))
        x0 = 0.02 + stroke
        obstacles = (scenarios.box(x0, 0.0, x0 + 0.06, depth + 0.3, {"dx": stroke, "period": period,
                                                                       "phase": rng.uniform(0, 2 * math.pi)}),)
        if rng.random() < 0.5:   # sloping beach at the far wall, as the gallery's wave tank
            obstacles += (("box", tank - 0.2, 0.0, 0.5, 0.15, math.atan2(0.4, 0.8)),)
        start = _snap(x0 + 0.06 + stroke + spacing, spacing)
        blocks = [(start, 0.0, _snap(tank - start, spacing), _snap(depth, spacing), 0.0, 0.0)]
    else:
        tank = rng.uniform(0.6, 1.4)
        spacing = max(spacing, math.sqrt(tank * 0.7 / CONFIG["max_particles"]))
        left, right = _snap(rng.uniform(0.15, 0.35) * tank, spacing), _snap(rng.uniform(0.15, 0.35) * tank, spacing)
        tank = _snap(tank, spacing)
        throat = _snap(rng.uniform(4 * spacing, 0.2), spacing)
        high, low = rng.uniform(throat + 0.15, 0.7), rng.uniform(throat + 0.02, throat + 0.15)
        if rng.random() < 0.5:
            high, low = low, high
        obstacles = (scenarios.box(left, throat, tank - right, 2.0),)
        blocks = [(0.0, 0.0, left, _snap(high, spacing), 0.0, 0.0),
                  (left, 0.0, tank - left - right, throat, 0.0, 0.0),
                  (tank - right, 0.0, right, _snap(low, spacing), 0.0, 0.0)]
    return tank, spacing, blocks, obstacles


def variety_scene(rng: random.Random, tank, spacing, blocks, viscous, dt) -> "TrainScene":
    """--variety (owner, 2026-12-14): gallery geometry, mid-episode disturbances, viscosity log-uniform 0.1-100/s
    (honey's range), and mass ratios from the materials table (water 1.0, oil 0.8, honey 1.4: fluid.py has no
    per-scene mass, so 0.7-1.5 is covered only at those three values)."""
    materials, immiscibility, obstacles, recycle = (), 0.0, (), None
    if CONFIG["mode_prob"] and rng.random() < CONFIG["mode_prob"]:
        tank, spacing, blocks, obstacles = mode_scene(rng, spacing)
    elif rng.random() < CONFIG["variety_gallery"]:
        tank, spacing, blocks, obstacles, materials, immiscibility, recycle = gallery_scene(rng, spacing)
    elif rng.random() < 0.5:
        if rng.random() < 0.5:
            obstacles = scenarios.random_obstacles(rng, tank, spacing)
        if rng.random() < 0.5:
            blocks = scenarios.split_layers(rng, blocks)
            materials = tuple(rng.choice((scenarios.WATER, scenarios.OIL, scenarios.HONEY)) for _ in blocks)
            immiscibility = scenarios.IMMISCIBILITY
    viscosity = math.exp(rng.uniform(math.log(0.1), math.log(100.0))) if viscous else 0.0
    return TrainScene(
        tank_width=tank, blocks=blocks, spacing=spacing, dt=dt,
        stiffness_ratio=stiffness_ratio(rng, dt, spacing),
        wall_ratio=1e3 * (200 * dt) ** 2, viscosity=viscosity,
        augmented=rng.random() < CONFIG["augmented_probability"], jitter=rng.uniform(0.0, 0.05),
        obstacles=obstacles, block_materials=materials, immiscibility=immiscibility,
        recycle=recycle, disturbed=rng.random() < CONFIG["variety_disturbed"],
    )


@torch.no_grad()
def disturb(e: Episode, rng: random.Random):
    """A sudden velocity change on a patch (radius 3-10 spacings, smooth falloff): a poke in a random direction, a
    sideways kick, or an object-like drop (downward, centred on one of the highest particles)."""
    s = e.params.spacing
    kind = rng.choice(("poke", "kick", "drop"))
    if kind == "drop":
        top = torch.topk(e.x[:, 1], min(20, e.n)).indices
        centre = e.x[top[rng.randrange(len(top))]]
        dv = e.x.new_tensor([rng.uniform(-0.5, 0.5), -rng.uniform(1.0, 3.0)])
    else:
        centre = e.x[rng.randrange(e.n)]
        angle = rng.uniform(-math.pi, math.pi) if kind == "poke" else rng.choice((0.0, math.pi))
        speed = rng.uniform(0.5, 3.0)
        dv = e.x.new_tensor([speed * math.cos(angle), speed * math.sin(angle)])
    radius = rng.uniform(3, 10) * s
    falloff = (1 - (e.x - centre).norm(dim=1) / radius).clamp_min(0) ** 2
    e.v.add_(falloff[:, None] * dv)


def between_steps(e: Episode, rng: random.Random):
    """--variety hooks after finish_step: recycling, a random disturbance, the moving obstacles' next pose. Any change
    rebuilds the next step (prepare_step), since finish_step built it from the old state."""
    changed = False
    recycler = getattr(e, "recycler", None)
    if recycler is not None:
        changed |= bool(recycler.apply(e.x, e.v, e.previous_v, e.history.last_gradient, e.history.last_update))
    if e.scene.disturbed and rng.random() < CONFIG["variety_poke_rate"] * e.params.dt:
        disturb(e, rng)
        changed = True
    if any(len(o) > 6 and o[6] for o in e.scene.obstacles):
        e.params.obstacles = obstacle_rows(e.scene.obstacles, (e.frame + 1) * e.params.dt)
        e._fields = None
        changed = True
    if changed:
        e.prepare_step()


def active_horizons(step):
    h = CONFIG["horizons"]
    count = min(1 + step // CONFIG["horizon_unlock_steps"], len(h))
    return h[max(0, count - CONFIG["horizon_max_active"]):count]


def stiffness_scale(step):
    """Log-linear ramp from stiffness_scale_start to 1."""
    ramp = CONFIG["stiffness_ramp_fraction"] * CONFIG["steps"]
    f = min(step / ramp, 1.0)
    return math.exp((1 - f) * math.log(CONFIG["stiffness_scale_start"]))


def learning_rate(step):
    if step < CONFIG["warmup_steps"]:
        return CONFIG["lr"] * step / CONFIG["warmup_steps"]
    f = (step - CONFIG["warmup_steps"]) / max(CONFIG["steps"] - CONFIG["warmup_steps"], 1)
    return CONFIG["lr_final"] + 0.5 * (1 + math.cos(math.pi * f)) * (CONFIG["lr"] - CONFIG["lr_final"])


def new_episode(rng, device, step, network, pool):
    counts = {}
    for e in pool:
        if e is not None:
            counts[e.horizon] = counts.get(e.horizon, 0) + 1
    caps = CONFIG["horizon_caps"]
    available = [h for h in active_horizons(step) if counts.get(h, 0) < caps.get(h, CONFIG["pool_size"])]
    scene = random_scene(rng)
    episode = Episode(
        scene, device,
        budget=rng.choice(CONFIG["iteration_budgets"]),
        horizon=rng.choice(available),
        stiffness_scale=stiffness_scale(step),
        initial_scale=network.initial_scale,
        generator=torch.Generator().manual_seed(rng.randrange(2**31)),
    )
    if getattr(scene, "recycle", None):
        episode.recycler = scenarios.Recycler(SimpleNamespace(recycle=scene.recycle, scene=scene), device)
    return episode


def build_optimizers(network):
    """Muon for hidden matrices; AdamW for everything else, including zero-initialized output layers."""
    zero_init = network.output_layers()
    excluded = {id(p) for layer in zero_init for p in layer.parameters()}
    matrices = [p for p in network.parameters() if p.ndim == 2 and id(p) not in excluded]
    others = [p for p in network.parameters() if not (p.ndim == 2 and id(p) not in excluded)]
    optimizers = [torch.optim.AdamW(others, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])]
    if hasattr(torch.optim, "Muon"):
        optimizers.append(torch.optim.Muon(matrices, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"],
                                           adjust_lr_fn="match_rms_adamw"))
    else:
        optimizers[0].add_param_group({"params": matrices})
    return optimizers


def replace(pool, index, rng, device, step, network):
    pool[index] = None
    pool[index] = new_episode(rng, device, step, network, pool)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="../runs/train")
    parser.add_argument("--steps", type=int, default=CONFIG["steps"])
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--weighted", action="store_true", help="kernel-weighted neighbour averaging")
    parser.add_argument("--levels", default="", help="coarse level cell sizes in particle spacings, e.g. 4,16")
    parser.add_argument("--coarse-rounds", type=int, default=2)
    parser.add_argument("--init", default="", help="fine-tune from this checkpoint (skips the stiffness ramp)")
    parser.add_argument("--hz", default="", help="time-step range in Hz, e.g. 60,200 (default 100,400)")
    parser.add_argument("--budgets", default="", help="iteration budgets, e.g. 3,5,8 (default 5,10,20)")
    parser.add_argument("--lr", type=float, default=CONFIG["lr"], help="peak learning rate")
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"],
                        help="episodes per step; above 8 the pool grows to 2x and the peak LR scales by sqrt(B/8)")
    parser.add_argument("--bf16", action="store_true", help="BF16 autocast on the network only (energy stays fp32)")
    parser.add_argument("--max-particles", type=int, default=CONFIG["max_particles"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--terminal-weight", type=float, default=1.0,
                        help="gradient weight of the last iteration of each time step (its residual becomes velocity)")
    parser.add_argument("--train-jacobi", type=int, default=0,
                        help="classical Jacobi iterations after the learned ones before each step ends (as at inference)")
    parser.add_argument("--horizons-max", type=int, default=0, help="extend the horizon ladder up to this many steps")
    parser.add_argument("--scenarios", default="", help="extra scene terms, e.g. obstacles,mass (sim/scenarios.py)")
    parser.add_argument("--scenario-probability", type=float, default=CONFIG["scenario_probability"])
    # Round 5 (review/round5-synthesis.md); all off by default.
    parser.add_argument("--reset-history", action="store_true",
                        help="zero the previous gradient/update at the first iteration of every time step")
    parser.add_argument("--residual-gate", type=float, default=0.0, metavar="C",
                        help="Astra's residual gate in the forward pass: |dx| <= C |D^-1 g| (0 = off)")
    parser.add_argument("--gate-neighborhood", action="store_true",
                        help="residual gate on the neighbourhood RMS of |D^-1 g| instead of the particle's own")
    parser.add_argument("--terminal-work-loss", type=float, default=0.0, metavar="L",
                        help="add L * sum_i max(0, r_i . d_i) on terminal iterations (differentiable gradient)")
    parser.add_argument("--unroll-step", action="store_true",
                        help="backpropagate through all K iterations of a time step (detached across frames)")
    parser.add_argument("--diss-weight", type=float, default=0.0, metavar="F",
                        help="--unroll-step: weight of the hinge max(0, H(x_K, v') - H(x_n, v_n)) / E_norm")
    parser.add_argument("--norm-floor", type=float, default=0.0, metavar="F",
                        help="--unroll-step: divide by E_norm = max(|E(x_0)|, F n) instead of NormalizeSegments")
    parser.add_argument("--preconditioned", action="store_true",
                        help="Gemini's fixed-point head dx = (0.1 + 1.9 sigmoid(a)) p + pbar tanh(dir), p = -g/D")
    parser.add_argument("--force-features", nargs="?", const="full", default="", choices=("basic", "full"),
                        help="also feed every force term as a step in spacings, particle state and coarse-cell force "
                             "balance; full adds compliance, dimensionless groups and the density rate (needs "
                             "--residual-gate or --preconditioned)")
    parser.add_argument("--variety", action="store_true",
                        help="gallery geometry, mid-episode disturbances, viscosity 0.1-100/s, oil/honey masses")
    parser.add_argument("--mode-prob", type=float, default=0.0, metavar="P",
                        help="--variety: share of scenes that are perturbed / tilted pools, wave tanks or U-tubes")
    parser.add_argument("--k-water", type=float, default=0.0, metavar="K",
                        help="physical density stiffness k in m^2/s^2 (R = k dt^2 / s^2 per episode); 0 = sampled R")
    args = parser.parse_args()
    if (args.diss_weight or args.norm_floor) and not args.unroll_step:
        parser.error("--diss-weight and --norm-floor need --unroll-step")
    if args.mode_prob and not args.variety:
        parser.error("--mode-prob needs --variety")
    if args.force_features and not (args.residual_gate or args.preconditioned):
        parser.error("--force-features needs --residual-gate or --preconditioned (zero force must mean zero move)")
    if args.variety and args.scenarios:
        parser.error("--variety samples its own obstacles and materials; it does not combine with --scenarios")
    if args.unroll_step and args.terminal_work_loss:
        parser.error("--terminal-work-loss is for the one-iteration loss (not with --unroll-step)")
    for key in ("terminal_weight", "train_jacobi", "reset_history", "residual_gate", "gate_neighborhood",
                "terminal_work_loss", "unroll_step", "diss_weight", "norm_floor", "preconditioned", "variety",
                "k_water", "mode_prob", "force_features"):
        CONFIG[key] = getattr(args, key)
    CONFIG["scenarios"] = [v for v in args.scenarios.split(",") if v]
    unknown = set(CONFIG["scenarios"]) - {"obstacles", "mass"}
    if unknown:
        parser.error(f"--scenarios: unknown {sorted(unknown)} (obstacles, mass)")
    CONFIG["scenario_probability"] = args.scenario_probability
    CONFIG["steps"] = args.steps
    CONFIG["lr"] = args.lr * math.sqrt(max(args.batch_size, 8) / 8)
    CONFIG["batch_size"] = args.batch_size
    CONFIG["pool_size"] = max(CONFIG["pool_size"], 2 * args.batch_size)
    CONFIG["bf16"] = args.bf16
    CONFIG["max_particles"] = args.max_particles
    CONFIG["seed"] = args.seed
    while args.horizons_max and CONFIG["horizons"][-1] * 2 <= args.horizons_max:
        CONFIG["horizons"].append(CONFIG["horizons"][-1] * 2)
    if args.hz:
        CONFIG["hz_range"] = [float(v) for v in args.hz.split(",")]
    if args.budgets:
        CONFIG["iteration_budgets"] = [int(v) for v in args.budgets.split(",")]
    if args.init:
        CONFIG["stiffness_scale_start"] = 1.0
    levels = [float(v) for v in args.levels.split(",") if v]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_num_threads(1)   # GPU run: host threads only fight other jobs on the box (Gemini round 7)
    rng = random.Random(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    network = LearnedOptimizer(width=args.width, depth=args.depth, weighted=args.weighted,
                               level_factors=levels, coarse_rounds=args.coarse_rounds,
                               reset_history=args.reset_history, residual_gate=args.residual_gate,
                               gate_neighborhood=args.gate_neighborhood,
                               preconditioned=args.preconditioned,
                               force_features=args.force_features).to(device).train()
    network.bf16 = args.bf16
    network.normalize = not args.norm_floor
    if args.init:
        network.load_state_dict(torch.load(args.init, map_location=device)["network"])
    optimizers = build_optimizers(network)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    log = (output / "train.jsonl").open("w")
    print(json.dumps({"event": "start", "device": str(device), "network": network.config,
                      "parameters": sum(p.numel() for p in network.parameters())}), flush=True)

    pool = [None] * CONFIG["pool_size"]
    for index in range(len(pool)):
        replace(pool, index, rng, device, 0, network)
    started = time.monotonic()
    resets = 0
    window = {"decrease": 0.0, "improved": 0, "count": 0}
    diagnostics = {}

    for step in range(1, CONFIG["steps"] + 1):
        rate = learning_rate(step)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = rate
        scale = stiffness_scale(step)
        selected = rng.sample(range(len(pool)), CONFIG["batch_size"])
        episodes = [pool[i] for i in selected]
        for e in episodes:
            e.set_stiffness_scale(scale)

        logging = step % 200 == 0 or step == 1
        if args.unroll_step:
            loss, before, after, _, hinge = unrolled_step(network, episodes, diss_weight=args.diss_weight,
                                                          norm_floor=args.norm_floor,
                                                          terminal_weight=args.terminal_weight)
            diagnostics["diss_hinge"] = hinge
        else:
            proposals, scales, before, after, grads, loss = learned_iteration(
                network, episodes, train=True, terminal_weight=args.terminal_weight,
                work_loss=args.terminal_work_loss, diagnostics=diagnostics if logging else None)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        parameters = [p for p in network.parameters() if p.grad is not None]
        flags = torch.stack([torch.isfinite(p.grad).all() for p in parameters] + [torch.isfinite(loss)])
        broken = ~torch.isfinite(after)
        sync = torch.cat((flags.all()[None], broken)).tolist()     # one host sync for the whole step
        grads_ok, broken = sync[0], sync[1:]
        if grads_ok:
            # NormalizeSegments makes the gradient independent of loss scale; average over the batch.
            torch._foreach_div_([p.grad for p in parameters], len(episodes))
            for opt in optimizers:
                opt.step()

        good = [k for k, bad in enumerate(broken) if not bad]
        for k, bad in enumerate(broken):
            if bad:
                resets += 1
                replace(pool, selected[k], rng, device, step, network)
        if good and not args.unroll_step:    # (the unrolled step has already accepted its iterates)
            accept_learned([episodes[k] for k in good], [proposals[k] for k in good],
                           scales[good], [grads[k] for k in good])
        if good:
            ok = torch.tensor(good, device=before.device, dtype=torch.long)
            window["decrease"] += ((before[ok] - after[ok]) / before[ok].abs().clamp_min(1e-30)).sum()
            window["improved"] += (after[ok] < before[ok]).sum()
            window["count"] += len(good)
        for k in good:
            e, index = episodes[k], selected[k]
            if e.iteration < e.budget:
                continue
            if e.frame + 1 >= e.horizon:
                replace(pool, index, rng, device, step, network)
                continue
            for _ in range(args.train_jacobi):
                with torch.no_grad():
                    jacobi_iteration(e, 0.1)   # sweep.JACOBI_ALPHA: the learned iterations learn to set up the finish
            e.finish_step()
            if CONFIG["variety"]:
                between_steps(e, rng)
            if not e.healthy():
                resets += 1
                replace(pool, index, rng, device, step, network)

        if logging:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "mean_relative_decrease": float(window["decrease"]) / max(window["count"], 1),
                "fraction_improved": float(window["improved"]) / max(window["count"], 1),
                "lr": rate, "stiffness_scale": scale, "horizons": active_horizons(step),
                "pool_horizons": sorted(e.horizon for e in pool),
                "resets": resets, "seconds": round(time.monotonic() - started, 1),
                **diagnostics,
            }
            diagnostics = {}
            window = {"decrease": 0.0, "improved": 0, "count": 0}
            line = json.dumps(record)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
        if step % 5000 == 0 or step == CONFIG["steps"]:
            payload = {"config": network.config, "network": network.state_dict(), "step": step,
                       "train_config": CONFIG}
            torch.save(payload, output / f"weights_{step:06d}.pt")
            torch.save(payload, output / "weights.tmp")
            (output / "weights.tmp").replace(output / "weights.pt")    # atomic: readers never see a partial file


if __name__ == "__main__":
    main()
