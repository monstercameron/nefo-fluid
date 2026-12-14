"""Equilibrium test (round 5, review/round5-synthesis.md): does the learned optimizer have a fixed point at zero
residual?

1. Relax a still pool (1,800 particles, 60 Hz) with the exact solver, zeroing the velocity after every step, until an
   exact step from rest moves it by almost nothing (that move is reported as the exact floor).
2. Perturb the positions by eps spacings (random directions, |dx| = eps s per particle), eps = 1e-1 ... 1e-5.
3. From each perturbed state (v = 0) measure, in spacings (RMS over particles):
     needed  the exact solver's correction (one exact step)
     first   the learned optimizer's first update (first iteration of the step)
     step    the distance from the relaxed state after one full step of K iterations
     final   the distance from the relaxed state after --frames frames
   and the agitation over those frames (RMS stored speed and RMS position-derived speed, m/s).
   A stable optimizer gives first ~ needed -> 0 as eps -> 0; a floor confirms the no-fixed-point hypothesis.
Conditions: the optimizer state (previous gradient / update, log step scale) is "kept" (taken from a warm-up of
--warmup frames on the relaxed pool: the state a running simulation carries) or "reset" (zero history / the initial
scale, applied at the start of every step). Variants: plain, gateC, gateCn (residual gate, as energy_bench).

Usage: python equilibrium.py --weights A.pt,B.pt --ks 3,5 --frames 60 --output ../runs/<name>/equilibrium.jsonl
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from bench import load_network
from energy_bench import apply_variant
from exact import exact_solve
from fluid import Scene, packed_clamp_box
from optimizer import History
from solver import Episode, accept_learned, learned_iteration
from sweep import scene_at

HZ = 60
EPSILONS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
CONDITIONS = (("kept", "kept"), ("reset", "kept"), ("kept", "reset"), ("reset", "reset"))


def pool_scene():
    return scene_at(Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.2, 0.0, 0.0)], spacing=0.0133, jitter=0.01), HZ)


EXACT_ITERATIONS = [1000]   # --exact-iterations (each exact step costs ~40 s at 1000 on an RTX 5090)


def exact_step(ep):
    _, x = exact_solve(ep, EXACT_ITERATIONS[0])
    ep.candidate = packed_clamp_box(x, ep.node_fields())
    ep.finish_step()


def set_state(ep, x):
    ep.x = x.clone()
    ep.v = torch.zeros_like(x)
    ep.previous_v = torch.zeros_like(x)
    ep.prepare_step()


def relax(scene, device, steps, cache=""):
    """Relaxed pool positions (cached in `cache` when given: each exact step costs tens of seconds) and the exact
    floor, the RMS move in spacings of one more exact step from rest."""
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    if cache and Path(cache).exists():
        set_state(ep, torch.load(cache, map_location=device))
    else:
        for s in range(steps):
            started = time.monotonic()
            previous = ep.x.clone()
            exact_step(ep)
            moved = rms(ep.x - previous) / scene.spacing
            set_state(ep, ep.x)
            print(json.dumps({"event": "relax", "step": s, "moved_spacings": moved,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
        if cache:
            torch.save(ep.x.cpu(), cache)
    x = ep.x.clone()
    exact_step(ep)
    floor = rms(ep.x - x) / scene.spacing
    set_state(ep, x)
    return ep, x, floor


def rms(d):
    return float(d.square().sum(1).mean().sqrt())


@torch.no_grad()
def learned_step(network, ep, k, reset_scale, initial_log):
    if reset_scale:
        ep.history = History(ep.history.last_gradient, ep.history.last_update, initial_log.clone())
    first = None
    for _ in range(k):
        start = ep.candidate.clone()
        proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
        accept_learned([ep], proposals, scales, grads)
        if first is None:
            first = rms(ep.candidate - start)
    ep.finish_step()
    return first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--ks", default="3,5")
    parser.add_argument("--frames", type=int, default=60, help="frames of the agitation run (600 = 10 s)")
    parser.add_argument("--agitation-eps", default="1e-1,1e-5", help="eps values that get the agitation run")
    parser.add_argument("--variants", default="plain", help="plain,gate4,gate4n,... (energy_bench.apply_variant)")
    parser.add_argument("--relax-steps", type=int, default=5, help="exact steps (velocity zeroed after each)")
    parser.add_argument("--relaxed", default="", help="cache file of the relaxed positions (read if it exists)")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--exact-iterations", type=int, default=1000, help="L-BFGS cap per exact step")
    parser.add_argument("--no-needed", action="store_true", help="skip the exact correction per eps (5 exact steps)")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    EXACT_ITERATIONS[0] = args.exact_iterations
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scene = pool_scene()
    s = scene.spacing
    ep, relaxed, floor = relax(scene, device, args.relax_steps, args.relaxed)
    print(json.dumps({"event": "relaxed", "particles": ep.n, "exact_floor_spacings": floor,
                      "exact_iterations": args.exact_iterations}), flush=True)
    generator = torch.Generator().manual_seed(1)
    direction = torch.randn(relaxed.shape, generator=generator).to(device)
    direction = direction / direction.norm(dim=1, keepdim=True)
    needed = {}
    for eps in () if args.no_needed else EPSILONS:
        set_state(ep, relaxed + eps * s * direction)
        exact_step(ep)
        needed[eps] = rms(ep.x - relaxed - eps * s * direction) / s
    agitation_eps = {float(v) for v in args.agitation_eps.split(",") if v}
    out = open(args.output, "a") if args.output else None
    for weights in args.weights.split(","):
        network = load_network(weights, device)
        name = weights.rstrip("/").split("/")[-2] if weights.endswith("weights.pt") else weights.split("/")[-1]
        initial_log = torch.full((2,), math.log(network.initial_scale), device=device)
        for variant in args.variants.split(","):
            for k in [int(v) for v in args.ks.split(",")]:
                apply_variant(network, variant)
                set_state(ep, relaxed)
                ep.history = History.initial(ep.n, device, network.initial_scale)
                for _ in range(args.warmup):                     # the state a running simulation carries
                    learned_step(network, ep, k, False, initial_log)
                warm = ep.history.detach()
                for hist, scale in CONDITIONS:
                    for eps in EPSILONS:
                        apply_variant(network, variant)
                        network.reset_history = network.reset_history or hist == "reset"
                        set_state(ep, relaxed + eps * s * direction)
                        ep.history = History(
                            warm.last_gradient.clone(), warm.last_update.clone(),
                            initial_log.clone() if scale == "reset" else warm.log_scale.clone())
                        first = learned_step(network, ep, k, scale == "reset", initial_log) / s
                        row = {"model": name, "variant": variant, "K": k, "history": hist, "scale": scale,
                               "eps": eps, "needed": round(needed[eps], 8) if eps in needed else None, "first": round(first, 8),
                               "step": round(rms(ep.x - relaxed) / s, 8), "exact_floor": round(floor, 8)}
                        if eps in agitation_eps and args.frames:
                            speed2 = pos2 = 0.0
                            for _ in range(args.frames - 1):
                                start = ep.x.clone()
                                learned_step(network, ep, k, scale == "reset", initial_log)
                                speed2 += float(ep.v.square().sum(1).mean())
                                pos2 += float(((ep.x - start) * HZ).square().sum(1).mean())
                            frames = max(args.frames - 1, 1)
                            row.update({"frames": args.frames, "final": round(rms(ep.x - relaxed) / s, 6),
                                        "agitation": round(math.sqrt(speed2 / frames), 5),
                                        "pos_agitation": round(math.sqrt(pos2 / frames), 5)})
                        print(json.dumps(row), flush=True)
                        if out:
                            out.write(json.dumps(row) + "\n")
                            out.flush()


if __name__ == "__main__":
    main()
