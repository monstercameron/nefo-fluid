"""Benchmark the learned optimizer against classical solvers and export rollouts for the viewer.

1. Rollouts of the dam break: learned (10 and 100 iterations/step), Jacobi (10), PBF (10).
   Recorded positions + compression per particle, and density error per step.
2. Convergence on frozen time steps taken from the learned rollout: relative energy gap
   (E - E*) / (E0 - E*) vs iteration and vs wall time for learned, Jacobi and L-BFGS.
   E* comes from a long L-BFGS solve.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from fluid import Scene, build_pairs, pair_weights
from optimizer import History, LearnedOptimizer
from solver import (
    Episode, accept_learned, jacobi_iteration, jacobi_step, lbfgs_solve, learned_iteration,
    learned_step, pbf_relaxation, pbf_step, sync,
)

SCENES = {
    # Jittered starts: a perfect square lattice is a jammed crystal under the one-sided density energy
    # (the converged reference does not move at all from one; DEVLOG "Converged reference").
    "dambreak": Scene(tank_width=1.6, blocks=[(0.0, 0.0, 0.4, 0.8, 0.0, 0.0)], spacing=0.0133, jitter=0.05),
    "big": Scene(tank_width=2.4, blocks=[(0.0, 0.0, 0.7, 1.0, 0.0, 0.0)], spacing=0.0095, jitter=0.05),
    "drop": Scene(tank_width=1.6, blocks=[(0.0, 0.0, 1.6, 0.2, 0.0, 0.0), (0.6, 0.55, 0.4, 0.35, 0.0, -1.0)],
                  spacing=0.0133, jitter=0.05),
}


def load_network(path, device):
    checkpoint = torch.load(path, map_location=device)
    network = LearnedOptimizer(**checkpoint["config"]).to(device).eval()
    network.load_state_dict(checkpoint["network"])
    return network


def isolated_fraction(ep):
    """Anti-cheat: share of particles with fewer than two neighbours within 1.5 spacings (spray, gas)."""
    x, pairs = ep.x, build_pairs(ep.x, 1.5 * ep.scene.spacing)
    count = torch.zeros(len(x), device=x.device).index_add_(0, pairs[:, 0], torch.ones(len(pairs), device=x.device))
    count.index_add_(0, pairs[:, 1], torch.ones(len(pairs), device=x.device))
    return (count < 2).float().mean()


def snapshot(ep):
    return {"x": ep.x.clone(), "v": ep.v.clone(), "previous_v": ep.previous_v.clone(),
            "pressure": ep.pressure.clone(), "history": ep.history.detach(), "frame": ep.frame}


def restore(scene, snap, device):
    ep = Episode(scene, device)
    ep.x, ep.v, ep.frame = snap["x"].clone(), snap["v"].clone(), snap["frame"]
    ep.previous_v, ep.pressure = snap["previous_v"].clone(), snap["pressure"].clone()
    h = snap["history"]
    ep.history = History(h.last_gradient.clone(), h.last_update.clone(), h.log_scale.clone())
    ep.prepare_step()
    return ep


def rollout(scene, device, stepper, steps, record_every, snapshot_steps=()):
    """Run a simulation and record it. If it blows up, the last healthy frame is held to the end and
    the time of failure is reported, so failures stay visible in clips and charts."""
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))   # same jittered start for every method
    positions, compressions, mean_c, max_c, p99_c, height, isolated, snaps = [], [], [], [], [], [], [], {}
    seconds, diverged_at, timed_steps = 0.0, None, 0
    for step in range(steps + 1):
        if diverged_at is None:
            c = ep.state_compression()
            stats = torch.stack((c.clamp_min(0).mean(), c.max(), torch.quantile(c, 0.99), ep.x[:, 1].mean(),
                                 isolated_fraction(ep))).tolist()
            last = (ep.x.cpu().numpy().astype(np.float32), c.cpu().numpy().astype(np.float16), *stats)
        mean_c.append(last[2])
        max_c.append(last[3])
        p99_c.append(last[4])
        height.append(last[5])
        isolated.append(last[6])
        if step % record_every == 0:
            positions.append(last[0])
            compressions.append(last[1])
        if step in snapshot_steps and diverged_at is None:
            snaps[step] = snapshot(ep)
        if step == steps or diverged_at is not None:
            continue
        sync()
        start = time.perf_counter()
        stepper(ep)
        sync()
        seconds += time.perf_counter() - start
        timed_steps += 1
        if not ep.healthy():
            diverged_at = (step + 1) * scene.dt
    return {
        "positions": np.stack(positions), "compression": np.stack(compressions),
        "mean_compression": mean_c, "max_compression": max_c, "p99_compression": p99_c, "mean_height": height,
        "isolated_fraction": isolated,
        "ms_per_step": 1000 * seconds / max(timed_steps, 1), "snapshots": snaps, "diverged_at": diverged_at,
    }


def run_learned(network, ep, iterations):
    energies, times = [float(ep.energy())], [0.0]
    sync()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iterations):
            proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
            accept_learned([ep], proposals, scales, grads)
            sync()
            times.append(time.perf_counter() - start)
            energies.append(float(ep.energy()))
    return energies, times


def run_jacobi(ep, iterations, alpha):
    energies, times = [float(ep.energy())], [0.0]
    sync()
    start = time.perf_counter()
    for _ in range(iterations):
        jacobi_iteration(ep, alpha)
        sync()
        times.append(time.perf_counter() - start)
        energies.append(float(ep.energy()))
    return energies, times


def run_lbfgs(ep, iterations, history_size=20):
    ep.pairs = build_pairs(ep.candidate, ep.params.h + 3 * ep.params.spacing)  # wide list: L-BFGS cannot refresh
    ep.pair_weight = pair_weights(ep.x, ep.pairs, ep.params.h)
    e0 = float(ep.energy())
    energies, times, _ = lbfgs_solve(ep, iterations, history_size)
    return [e0] + energies, [0.0] + times


def tune_jacobi(scene, snaps, device, alphas=(0.1, 0.2, 0.35, 0.5, 0.7, 1.0)):
    best, best_score = alphas[0], float("inf")
    for alpha in alphas:
        score = 0.0
        for snap in snaps.values():
            ep = restore(scene, snap, device)
            energies, _ = run_jacobi(ep, 10, alpha)
            if not np.isfinite(energies[-1]) or energies[-1] > energies[0]:
                score = float("inf")
                break
            score += energies[-1] / abs(energies[0])
        print(json.dumps({"jacobi_alpha": alpha, "score": score}), flush=True)
        if score < best_score:
            best, best_score = alpha, score
    return best


def convergence(scene, snap, network, device, iterations, alpha, reference_iterations):
    curves = {
        "learned": run_learned(network, restore(scene, snap, device), iterations),
        "jacobi": run_jacobi(restore(scene, snap, device), iterations, alpha),
        "lbfgs": run_lbfgs(restore(scene, snap, device), iterations),
    }
    reference, _ = run_lbfgs(restore(scene, snap, device), reference_iterations, history_size=50)
    e0 = curves["learned"][0][0]
    e_star = min(min(reference), *(min(e) for e, _ in curves.values()))
    span = max(e0 - e_star, 1e-30)
    out = {}
    for name, (energies, times) in curves.items():
        gap = [max((e - e_star) / span, 1e-12) for e in energies]
        out[name] = {"gap": gap, "ms": [1000 * t for t in times]}
    return {"e0": e0, "e_star": e_star}, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="../runs/train/weights.pt")
    parser.add_argument("--scene", default="dambreak", choices=sorted(SCENES))
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--record-every", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--converged-iterations", type=int, default=100)
    parser.add_argument("--bench-iterations", type=int, default=100)
    parser.add_argument("--reference-iterations", type=int, default=2000)
    parser.add_argument("--skip-convergence", action="store_true")
    parser.add_argument("--quick", action="store_true", help="preview: no near-converged rollout, no convergence study")
    parser.add_argument("--output", default="../viewer/data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = load_network(args.weights, device)
    scene = SCENES[args.scene]
    steps = int(round(args.seconds / scene.dt))
    k = args.iterations
    snapshot_steps = tuple(int(t / scene.dt) for t in (0.05, 0.45, 0.9 * args.seconds))
    output = Path(args.output) / args.scene
    output.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"event": "rollout", "method": f"learned{k}"}), flush=True)
    learned = rollout(scene, device, lambda ep: learned_step(network, ep, k), steps, args.record_every, snapshot_steps)
    alpha = tune_jacobi(scene, learned["snapshots"], device)
    relaxation = pbf_relaxation(scene)
    methods = [
        (f"learned{k}", f"Learned optimizer, {k} it/step", learned),
    ]
    plan = [
        (f"jacobi{k}", f"Jacobi (same energy), {k} it/step", lambda ep: jacobi_step(ep, k, alpha)),
        (f"pbf{k}", f"Position Based Fluids, {k} it/step", lambda ep: pbf_step(ep, k, relaxation)),
        (f"learned{args.converged_iterations}", f"Learned optimizer, {args.converged_iterations} it/step (near-converged)",
         lambda ep, n=args.converged_iterations: learned_step(network, ep, n)),
    ]
    if args.quick:
        plan = plan[:2]
        args.skip_convergence = True
    for method_id, label, stepper in plan:
        print(json.dumps({"event": "rollout", "method": method_id}), flush=True)
        methods.append((method_id, label, rollout(scene, device, stepper, steps, args.record_every)))

    bench = []
    if not args.skip_convergence:
        for step, snap in learned["snapshots"].items():
            print(json.dumps({"event": "convergence", "step": step}), flush=True)
            info, curves = convergence(scene, snap, network, device, args.bench_iterations, alpha,
                                       args.reference_iterations)
            bench.append({"step": step, "time": step * scene.dt, **info, "curves": curves})

    meta = {
        "scene": {"name": args.scene, "tank_width": scene.tank_width, "spacing": scene.spacing,
                  "h": scene.h, "dt": scene.dt, "stiffness_ratio": scene.stiffness_ratio,
                  "particles": int(learned["positions"].shape[1]),
                  "rest_mean_height": 0.5 * learned["positions"].shape[1] * scene.spacing ** 2 / scene.tank_width},
        "record_every": args.record_every,
        "frames": int(learned["positions"].shape[0]),
        "jacobi_alpha": alpha,
        "methods": [],
        "convergence": bench,
    }
    for method_id, label, result in methods:
        result["positions"].tofile(output / f"{method_id}.pos.f32")
        result["compression"].tofile(output / f"{method_id}.c.f16")
        meta["methods"].append({
            "id": method_id, "label": label, "ms_per_step": result["ms_per_step"], "diverged_at": result["diverged_at"],
            "mean_compression": result["mean_compression"], "max_compression": result["max_compression"],
            "p99_compression": result["p99_compression"], "mean_height": result["mean_height"],
            "isolated_fraction": result["isolated_fraction"],
        })
        print(json.dumps({"method": method_id, "ms_per_step": round(result["ms_per_step"], 2), "diverged_at": result["diverged_at"],
                          "final_mean_height": result["mean_height"][-1],
                          "isolated_last_second": float(np.mean(result["isolated_fraction"][-int(1 / scene.dt):])), "p99_last_second": float(np.mean(result["p99_compression"][-int(1 / scene.dt):])),
                          "mean_compression_last_second": float(np.mean(result["mean_compression"][-int(1 / scene.dt):])),
                          "max_compression_peak": float(np.max(result["max_compression"]))}), flush=True)
    (output / "meta.json").write_text(json.dumps(meta))
    index_path = Path(args.output) / "index.json"
    scenes = json.loads(index_path.read_text()) if index_path.exists() else []
    if args.scene not in scenes:
        scenes.append(args.scene)
    index_path.write_text(json.dumps(sorted(scenes, key=list(SCENES).index)))
    print(json.dumps({"event": "done", "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
