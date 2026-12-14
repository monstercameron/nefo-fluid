"""Build and cache the forensic states (run first):
- state_relaxed.pt: the 1,800-particle pool relaxed to static equilibrium by exact implicit-Euler solves;
- state_churn_<model>.pt: that pool after 3 s (180 steps) of the learned stepper, K = 5 + Jacobi 1, fresh history;
- trace_<model>.json: per-step mechanical energy and per-iteration log_scale/controller over those 3 s.
Also checks that the instrumented iteration reproduces solver.learned_iteration exactly.

Usage (from sim/): python forensics/states.py [--models e5-b3-long,c3-2lvl]
"""

import argparse
import json

import torch

from common import (
    DEVICE, OUT, copy_state, frame, full_energy, learned_iteration_x, mechanical, network, relaxed_pool,
)
from solver import accept_learned, learned_iteration


@torch.no_grad()
def check_equivalence(net, ep):
    a, b = copy_state(ep), copy_state(ep)
    for _ in range(3):
        proposals, scales, _, _, grads, _ = learned_iteration(net, [a])
        accept_learned([a], proposals, scales, grads)
        learned_iteration_x(net, b)
    return float((a.candidate - b.candidate).abs().max()), float((a.history.log_scale - b.history.log_scale).abs().max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="e5-b3-long,c3-2lvl")
    args = parser.parse_args()
    rest = relaxed_pool()
    ke, pe, u = full_energy(rest)
    print(json.dumps({"relaxed": {"n": rest.n, "E_mech": mechanical(rest), "U_stored_per_particle": u / rest.n,
                                  "mean_y": float(rest.x[:, 1].mean())}}), flush=True)
    for name in args.models.split(","):
        net = network(name)
        dx, ds = check_equivalence(net, rest)
        print(json.dumps({"model": name, "equivalence_max_dx": dx, "equivalence_max_dlogscale": ds}), flush=True)
        ep = copy_state(rest, history=False)
        trace = {"E": [mechanical(ep)], "log_scale": [], "controller": [], "rms_v": [0.0]}
        for s in range(180):
            record = []
            frame(net, ep, 5, 1, record=record)
            trace["E"].append(mechanical(ep))
            trace["rms_v"].append(float(ep.v.square().sum(1).mean().sqrt()))
            trace["log_scale"].append([rec["parts"]["log_scale"][0].tolist() for rec in record])
            trace["controller"].append([rec["parts"]["controller"][0].tolist() for rec in record])
        h = ep.history
        torch.save({"x": ep.x, "v": ep.v, "previous_v": ep.previous_v, "last_gradient": h.last_gradient,
                    "last_update": h.last_update, "log_scale": h.log_scale}, OUT / f"state_churn_{name}.pt")
        (OUT / f"trace_{name}.json").write_text(json.dumps(trace))
        print(json.dumps({"model": name, "E0": trace["E"][0], "E_3s": trace["E"][-1], "rms_v_3s": trace["rms_v"][-1],
                          "log_scale_last_frame": trace["log_scale"][-1]}), flush=True)


if __name__ == "__main__":
    main()
