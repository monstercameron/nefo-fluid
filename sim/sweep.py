"""Inference-only speed/accuracy sweep (peer ideas, DEVLOG "performance ideas"): fewer learned iterations,
velocity-extrapolated initial guess, learned+Jacobi hybrid, larger time steps with the physical stiffness kept.

Usage: python sweep.py --weights ../runs/v5/weights_010000.pt --output ../runs/sweep-v5-10k
Writes summary.json and one viewer-style data folder per time step, <output>/<hz>hz (render_clip.py --data).
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from bench import SCENES, load_network, rollout
from fluid import build_pairs, packed_clamp_box, pair_weights
from exact import exact_solve
from solver import accept_learned, jacobi_iteration, learned_iteration

REFERENCE_ITERATIONS = 1000   # cap; exact_solve stops when the energy stops decreasing
CACHE = Path(__file__).resolve().parent.parent / "runs" / "reference-cache"


def reference_result(scene, hz, steps, record_every, compute=True):
    """Exact base solver (L-BFGS to near convergence on the same energy), cached per scene setting. Every clip
    shows it in the first cell as the reference (owner)."""
    path = CACHE / f"exact2_dambreak_{hz}hz_{steps}steps_every{record_every}_jitter{scene.jitter}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files} | {"ms_per_step": float(d["ms_per_step"]), "diverged_at": None}
    if not compute:
        return None

    def step(ep):
        _, x = exact_solve(ep, REFERENCE_ITERATIONS)   # builds and refreshes its own complete pair list
        ep.candidate = packed_clamp_box(x, ep.node_fields())
        ep.finish_step()

    result = rollout(scene, torch.device("cuda"), step, steps, record_every)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, positions=result["positions"], compression=result["compression"],
             mean_compression=np.array(result["mean_compression"]), max_compression=np.array(result["max_compression"]),
             isolated_fraction=np.array(result["isolated_fraction"]), mean_height=np.array(result["mean_height"]),
             ms_per_step=result["ms_per_step"])
    return result

CONFIGS = [
    # name, hz, learned iterations, jacobi iterations, extrapolation beta
    # (round 1 showed extrapolation beta 0.8 diverges everywhere; dropped)
    ("L10_200hz", 200, 10, 0, 0.0),
    ("L10_120hz", 120, 10, 0, 0.0),
    ("L5_120hz", 120, 5, 0, 0.0),
    ("L3_120hz", 120, 3, 0, 0.0),
    ("L2_120hz", 120, 2, 0, 0.0),
    ("L2J3_120hz", 120, 2, 3, 0.0),
    ("L10_60hz", 60, 10, 0, 0.0),
    ("L5_60hz", 60, 5, 0, 0.0),
    ("L6_60hz", 60, 6, 0, 0.0),
    ("L3_60hz", 60, 3, 0, 0.0),
    ("L8_60hz", 60, 8, 0, 0.0),
]
JACOBI_ALPHA = 0.1


def scene_at(base, hz):
    """Same physical stiffness k = ratio s^2 / dt^2 at a different time step."""
    factor = (base.dt * hz) ** -2          # (dt_new / dt_old)^2
    return replace(base, dt=1.0 / hz, stiffness_ratio=base.stiffness_ratio * factor,
                   wall_ratio=base.wall_ratio * factor)


def extrapolate(ep, beta):
    """Initial guess x + dt v + beta dt (v - v_prev), with the extra move capped at one spacing."""
    p = ep.params
    extra = beta * p.dt * (ep.v - ep.previous_v)
    length = extra.norm(dim=1, keepdim=True).clamp_min(1e-30)
    extra = extra * (p.spacing / length).clamp(max=1.0)
    ep.candidate = packed_clamp_box(ep.x + p.dt * ep.v + extra, ep.node_fields())
    ep.refresh_pairs()


def make_stepper(network, learned, jacobi, beta):
    def step(ep):
        with torch.no_grad():
            for _ in range(learned):
                proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
                accept_learned([ep], proposals, scales, grads)
        for _ in range(jacobi):
            jacobi_iteration(ep, JACOBI_ALPHA)
        ep.finish_step()
        if beta:
            extrapolate(ep, beta)
    return step


def wall_mass(positions, scene, t_from, seconds):
    """Anti-cheat (Astra): share of particles stuck high on either side wall after t_from."""
    frames = positions[int(t_from * (len(positions) - 1) / seconds):]
    x, y = frames[..., 0], frames[..., 1]
    near = (x < 3 * scene.spacing) | (x > scene.tank_width - 3 * scene.spacing)
    return float((near & (y > 0.25)).mean())


def front_arrival(positions, scene, seconds):
    reach = positions[..., 0].max(axis=1)
    hit = np.nonzero(reach > 0.9 * scene.tank_width)[0]
    return None if len(hit) == 0 else round(float(hit[0]) * seconds / (len(positions) - 1), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--only", default="", help="comma-separated config names")
    parser.add_argument("--compute-reference", action="store_true",
                        help="compute a missing exact reference (heavy; fleet only). Default: use the cache or omit it")
    args = parser.parse_args()
    device = torch.device("cuda")
    network = load_network(args.weights, device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    wanted = set(filter(None, args.only.split(",")))
    summary = []
    for name, hz, learned, jacobi, beta in CONFIGS:
        if wanted and name not in wanted:
            continue
        scene = scene_at(SCENES["dambreak"], hz)
        steps = int(round(args.seconds * hz))
        record_every = {200: 4, 120: 2, 60: 1}[hz]
        result = rollout(scene, device, make_stepper(network, learned, jacobi, beta), steps, record_every)
        last = slice(-hz, None)
        row = {
            "config": name, "hz": hz, "learned_calls_per_sim_s": learned * hz, "jacobi_calls_per_sim_s": jacobi * hz,
            "ms_per_step": round(result["ms_per_step"], 2),
            "ms_per_sim_s": round(result["ms_per_step"] * hz, 1),
            "diverged_at": result["diverged_at"],
            "isolated_last_s": round(float(np.mean(result["isolated_fraction"][last])), 4),
            "p99_last_s": round(float(np.mean(result["p99_compression"][last])), 5),
            "peak_compression": round(max(result["max_compression"]), 4),
            "final_mean_height": round(result["mean_height"][-1], 3),
            "wall_mass_after_1s": round(wall_mass(result["positions"], scene, 1.0, args.seconds), 4),
            "front_arrival_s": front_arrival(result["positions"], scene, args.seconds),
        }
        print(json.dumps(row), flush=True)
        summary.append(row)
        folder = output / f"{hz}hz"
        folder.mkdir(exist_ok=True)
        result["positions"].tofile(folder / f"{name}.pos.f32")
        result["compression"].tofile(folder / f"{name}.c.f16")
        meta_path = folder / "meta.json"
        reference_entry = None
        ref = None if meta_path.exists() else reference_result(scene, hz, steps, record_every, compute=args.compute_reference)
        if ref is not None:
            ref["positions"].tofile(folder / "reference.pos.f32")
            ref["compression"].tofile(folder / "reference.c.f16")
            print(json.dumps({"config": f"REFERENCE_{hz}hz", "ms_per_sim_s": round(float(ref["ms_per_step"]) * hz, 1),
                              "isolated_last_s": round(float(np.mean(ref["isolated_fraction"][-hz:])), 4),
                              "peak_compression": round(float(max(ref["max_compression"])), 4),
                              "final_mean_height": round(float(ref["mean_height"][-1]), 3),
                              "wall_mass_after_1s": round(wall_mass(ref["positions"], scene, 1.0, args.seconds), 4),
                              "front_arrival_s": front_arrival(ref["positions"], scene, args.seconds),
                              "diverged_at": None}), flush=True)
            reference_entry = {"id": "reference", "label": f"REFERENCE: exact solve (preconditioned L-BFGS to convergence), {hz} Hz",
                               "ms_per_step": float(ref["ms_per_step"]), "diverged_at": None,
                               "mean_compression": [float(v) for v in ref["mean_compression"]],
                               "max_compression": [float(v) for v in ref["max_compression"]]}
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
            "scene": {"name": "dambreak", "tank_width": scene.tank_width, "spacing": scene.spacing, "h": scene.h,
                      "dt": scene.dt, "stiffness_ratio": scene.stiffness_ratio,
                      "particles": int(result["positions"].shape[1])},
            "record_every": record_every, "frames": int(result["positions"].shape[0]), "methods": [reference_entry] if reference_entry else [],
            "convergence": []}
        meta["methods"] = [m for m in meta["methods"] if m["id"] != name] + [{
            "id": name, "label": f"{learned} learned + {jacobi} Jacobi it/step, {hz} Hz" + (", extrapolated" if beta else ""),
            "ms_per_step": result["ms_per_step"], "diverged_at": result["diverged_at"],
            "mean_compression": result["mean_compression"], "max_compression": result["max_compression"]}]
        meta_path.write_text(json.dumps(meta))
        (output / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
