"""Coordinator question (b): can a converged implicit-Euler minimiser raise the energy? Float64 Gauss-Newton x* (from
the step's own first guess, oracle.reference_solve) on a few steps of a ~500-particle dam break and of the 750-particle
still pool, with the exact energy identity of physics_check.identity:
    dH = W_res - D_num - D_visc - Gap,  Gap = Gap_wall (>= 0) + Gap_density (< 0 only where U is non-convex).
States are reached with the learned stepper (e5-b3-long, K5 + J1); only the measured step is solved exactly.
Also reports the learned K5+J1 step from the same state, for the network's excess over a converged step.

Usage (from sim/): FORENSICS_CPU=1 python forensics/converged_steps.py
"""

import json
import time

import torch

from common import OUT, network
from fluid import Scene
from oracle import HZ, Runner, learned_solve, reference_solve
from physics_check import identity
from sweep import scene_at

KEYS = ("dH", "dE_mech", "dU", "W_res", "D_num", "Gap", "Gap_wall", "Gap_density", "r_rms", "closure")


class DamRunner(Runner):
    def __init__(self):
        scene = scene_at(Scene(tank_width=1.0, blocks=[(0.0, 0.0, 0.3, 0.3, 0.0, 0.0)], spacing=0.0133, jitter=0.05),
                         HZ)
        self.name, self.scene, self.scenario = "dam500", scene, None
        from solver import Episode
        self.ep = Episode(scene, "cpu", generator=torch.Generator().manual_seed(0))
        self.frame = 0

    def clone(self):
        from common import copy_state
        other = DamRunner.__new__(DamRunner)
        other.name, other.scene, other.scenario = self.name, self.scene, None
        other.ep, other.frame = copy_state(self.ep), self.frame
        return other


def measure(runner, net, label, rows):
    ep = runner.ep
    x0, v0 = ep.x.clone(), ep.v.clone()
    t = time.time()
    x_star, rms64, steps = reference_solve(runner.clone().ep, tolerance=1e-2, max_steps=120)
    exact = identity(x0, v0, x_star, ep.params, ep.node_fields())
    learned = identity(x0, v0, learned_solve(net, runner.clone().ep, 5, 1), ep.params, ep.node_fields())
    row = {"label": label, "n": ep.n, "t": runner.frame / HZ, "reference_residual_rms64": rms64, "gn_steps": steps,
           "seconds": round(time.time() - t, 1), "exact": {k: exact[k] for k in KEYS},
           "learned_K5J1": {k: learned[k] for k in KEYS}}
    rows.append(row)
    print(json.dumps(row), flush=True)


def main():
    torch.set_grad_enabled(False)
    net = network("e5-b3-long")
    rows = []
    for runner, times in ((DamRunner(), (0.3, 0.5, 0.7, 1.0)), (Runner("pool"), (1.0, 1.5))):
        for t in times:
            while runner.frame < round(t * HZ):
                runner.finish(learned_solve(net, runner.ep, 5, 1))
            measure(runner, net, f"{runner.name}@{t}s", rows)
    (OUT / "converged_steps.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
