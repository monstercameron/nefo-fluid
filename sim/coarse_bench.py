"""Task-B benchmark: the learned stepper with and without the offline Galerkin coarse correction (coarse.py), on the
baselines.py scenes and metrics.

Configs (comma-separated): kK[cC][aA][jJ][pP]  K learned iterations, coarse correction on a C-spacing grid inserted
before learned iteration A (default 1, i.e. after the first; A = K puts it after the last), J Jacobi finish
iterations (default 1), P coarse solves per correction (active-set passes, default coarse.ACTIVE_PASSES).
    k3, k3c4, k3c2, k3c8, k3c4a0, k3c4a3p3, k5, k5c4, k50
--k-water sets the physical density stiffness k = R s^2 / dt^2 in m^2/s^2 on every scene (baselines.soften); 0 keeps
the scene_at value (k ~ 21,000 m^2/s^2 at 1,800 particles).

Usage (from sim/): python coarse_bench.py --configs k3,k3c4,k5,k5c4 --count 1800 --output ../runs/<job>/rows.jsonl
"""

import argparse
import json
from pathlib import Path
import re

import torch

from baselines import SCENES, SECONDS, LearnedRunner, bench_scene, run, soften
from bench import load_network
from coarse import ACTIVE_PASSES, make_coarse_stepper, summarize

CONFIG = re.compile(r"k(\d+)(?:c(\d+))?(?:a(\d+))?(?:j(\d+))?(?:p(\d+))?$")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="k3,k3c4,k5,k5c4")
    parser.add_argument("--weights", default="../runs/ckpt/e5-b3-long.pt")
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--count", type=int, default=1800)
    parser.add_argument("--k-water", type=float, default=0.0)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = load_network(args.weights, device)
    out = None
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out = open(args.output, "a")
    for config in args.configs.split(","):
        match = CONFIG.match(config)
        if not match:
            parser.error(f"bad config {config!r}")
        learned, cell, after, jacobi, passes = (
            int(v) if v is not None else d for v, d in zip(match.groups(), (0, 0, 1, 1, ACTIVE_PASSES)))
        for name in args.scenes.split(","):
            scene, scenario = bench_scene(name, args.count)
            if args.k_water:
                scene = soften(scene, args.k_water)
            log = []
            stepper = make_coarse_stepper(network, learned, jacobi, cell, after, log, passes)
            seconds = min(SECONDS[name], args.max_seconds) if args.max_seconds else SECONDS[name]
            row = run(LearnedRunner(scene, scenario, device, stepper), name, seconds)
            row = {"method": config, "count": args.count, "k_water": args.k_water or None,
                   "k_effective": round(scene.stiffness_ratio * scene.spacing ** 2 / scene.dt ** 2, 1),
                   **row, **summarize(log)}
            print(json.dumps(row), flush=True)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
