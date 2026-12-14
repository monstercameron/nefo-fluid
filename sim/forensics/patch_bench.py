"""Inference-time patch prototypes on existing checkpoints (no retraining, no edits to sim/):

  none         unpatched K learned + J Jacobi (as energy_bench / the live viewer)
  descent      per node, drop the part of dx that climbs the local gradient (dx.g > 0 -> project onto g-perp)
  gnclamp<c>   per node, |dx_i| <= c |D^-1 g_i| (hard clamp to c Gauss-Newton steps)
  offset       subtract the network's constant direction (its output for all-zero features) times the step scale
  armijo       per iteration, halve the whole update (up to 6 times, then drop it) until Phi decreases
  polish<n>    n extra Jacobi iterations instead of 1 (cost reference)

Metrics over 10 s at 60 Hz (1,800 particles): agitation = RMS speed over the last 3 s; excess = mean E_mech over the
last 3 s minus E at rest; injected = sum of every step's rise in E_mech; plus H (with stored U) at the end.

Usage (from sim/): python forensics/patch_bench.py --model e5-b3-long --patches none,descent,armijo --scenes pool,dam
"""

import argparse
import json
import math

import torch

from common import (
    DEVICE, OUT, Episode, copy_state, dam_scene, forward_parts, frame, full_energy, mechanical, network, relaxed_pool,
)
from fluid import GRAVITY, packed_energy, truncate_moves
from optimizer import Packed


def constant_direction(net):
    feats = torch.zeros(4, 6, device=DEVICE)
    x = torch.stack((torch.arange(4.0, device=DEVICE), torch.zeros(4, device=DEVICE)), 1)
    packed = Packed.build([4], [torch.zeros(0, 2, dtype=torch.int64, device=DEVICE)], DEVICE, positions=x,
                          h=torch.full((4,), 0.5, device=DEVICE), spacing=torch.ones(4, device=DEVICE),
                          weighted=net.weighted, level_factors=net.level_factors)
    return forward_parts(net, feats, torch.zeros(1, 2, device=DEVICE), packed)["direction"][0]


def make_patch(kind, net):
    if kind == "none" or kind.startswith("polish"):
        return None
    if kind == "descent":
        def patch(update, inp, parts):
            g = inp["g"]
            along = (update * g).sum(1, keepdim=True)
            return update - along.clamp_min(0) * g / g.square().sum(1, keepdim=True).clamp_min(1e-30)
        return patch
    if kind.startswith("gnclamp"):
        c = float(kind[len("gnclamp"):])

        def patch(update, inp, parts):
            limit = c * (inp["g"] / inp["diag"]).norm(dim=1, keepdim=True)
            length = update.norm(dim=1, keepdim=True).clamp_min(1e-30)
            return update * (limit / length).clamp(max=1.0)
        return patch
    if kind == "offset":
        const = constant_direction(net)

        def patch(update, inp, parts):
            return update - parts["log_scale"][0].exp() * const
        return patch
    if kind == "armijo":
        def patch(update, inp, parts):
            ep = patch.ep
            step, fields = ep.step_data(), inp["fields"]
            for _ in range(6):
                if float(packed_energy(ep.candidate + truncate_moves(update, fields), step, fields)) < inp["phi"]:
                    return update
                update = 0.5 * update
            return torch.zeros_like(update)
        return patch
    raise ValueError(kind)


@torch.no_grad()
def run(net, ep, kind, seconds, k):
    patch = make_patch(kind, net)
    jacobi = int(kind[len("polish"):]) if kind.startswith("polish") else 1
    rest_h = ep.n * ep.scene.spacing ** 2 / ep.scene.tank_width / 2
    steps, tail = int(seconds * 60), 180
    energy, speed2 = [mechanical(ep)], []
    diverged = None
    for s in range(1, steps + 1):
        if patch is not None:
            patch.ep = ep
        frame(net, ep, k, jacobi, patch=patch)
        if not torch.isfinite(ep.x).all() or float(ep.v.abs().max()) > 50:
            diverged = round(s / 60, 2)
            break
        energy.append(mechanical(ep))
        if s > steps - tail:
            speed2.append(float(ep.v.square().sum(1).mean()))
    rises = [b - a for a, b in zip(energy, energy[1:]) if b > a]
    ke, pe, u = full_energy(ep)
    return {"injected": round(sum(rises), 4), "rise_pct": round(100 * len(rises) / max(len(energy) - 1, 1), 1),
            "agitation": None if diverged else round(math.sqrt(sum(speed2) / len(speed2)), 4),
            "excess": None if diverged else round(sum(energy[-tail:]) / tail - GRAVITY * rest_h, 4),
            "H_end": round((ke + pe + u) / ep.n, 4), "U_end": round(u / ep.n, 5), "diverged": diverged,
            "E_1s": [round(e, 4) for e in energy[::60]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="e5-b3-long")
    parser.add_argument("--patches", default="none,descent,armijo")
    parser.add_argument("--scenes", default="pool,dam")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    net = None if args.model == "jacobi" else network(args.model)
    rest = relaxed_pool()
    out = open(OUT / "patch_bench.jsonl", "a")
    for kind in args.patches.split(","):
        for scene in args.scenes.split(","):
            if scene == "pool":
                ep = copy_state(rest, history=False)
            else:
                ep = Episode(dam_scene(), DEVICE, generator=torch.Generator().manual_seed(0))
            r = {"model": args.model, "patch": kind, "scene": scene, "K": args.k, "seconds": args.seconds,
                 **run(net, ep, kind, args.seconds, args.k)}
            print(json.dumps(r), flush=True)
            out.write(json.dumps(r) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
