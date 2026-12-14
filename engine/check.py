"""Numerical check: engine (engine/kernels.cu) vs the PyTorch reference (sim/) from the same state and checkpoint.

1. One learned iteration from a reference state (start of the dam break, and again after `--warm` reference steps):
   candidate, energy gradient, GNN intermediates (fine block, coarse levels, post block, direction), log scale,
   update and new positions.
2. A rollout of `--steps` time steps of the jittered dam break (seed 0) by both, compared on positions and on the
   bench.py metrics (compression, isolated fraction, mean height).

Tolerances (TOLERANCE below; the last line prints PASS or FAIL):
- one iteration: energy gradient rel. error (max abs err / max abs) < 1e-3 (fp32 physics, different summation
  order); GNN intermediates rel. < 1e-2 and direction max abs err < 1e-2 (fp16 activations); log scale within
  1e-3; update error < 1e-3 spacing.
- rollout: finite; at every reported step the engine's position RMSE vs the reference is within 2x the chaos twin's
  (the reference itself from a start perturbed by 1e-6 spacing) + 0.01 spacing, i.e. the engine diverges no faster
  than the dynamics amplify rounding; mean height within 5 %, isolated fraction within 0.02, p99 compression
  within 2x + 1e-3 of the reference at every metric point. The summary also lists the chaos twin's bulk metrics
  (twin_*: how far the reference's own rollout moves under a 1e-6 spacing perturbation; informational, not a criterion).

Usage (WSL): ~/.venvs/nefo/bin/python check.py [--weights ../runs/v5-ms/weights_010000.pt] [--steps 60]
Scenario scenes (sim/scenarios.py: obstacles, materials, moving walls; recycling is a host-side edit, not checked):
    check.py --scenario pipe --count 1800 --hz 60 --iterations 5
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))

from bench import SCENES, isolated_fraction, load_network  # noqa: E402
from optimizer import History  # noqa: E402
from solver import Episode, learned_iteration, learned_step  # noqa: E402
from sweep import make_stepper  # noqa: E402
from engine import FluidEngine  # noqa: E402
import scenarios  # noqa: E402


def rel(a, b):
    """max |a - b| / max |b|"""
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30))


def hooks(network):
    out = {}

    def save(name):
        def fn(module, inputs, output):
            out[name] = output.detach().clone()
        return fn

    network.blocks[0].norm1.register_forward_hook(save("y0"))
    network.blocks[0].register_forward_hook(save("h2"))
    for L, level in enumerate(network.levels):
        level.register_forward_hook(save(f"h_level{L}"))
    network.post.norm1.register_forward_hook(save("y4"))
    network.output_norm.register_forward_hook(save("z"))
    network.direction_head.register_forward_hook(save("dir_pre"))
    return out


def episode_from(scene, device, state):
    ep = Episode(scene, device)
    ep.x, ep.v, ep.previous_v = state["x"].clone(), state["v"].clone(), state["previous_v"].clone()
    ep.history = History(state["last_gradient"].clone(), state["last_update"].clone(), state["log_scale"].clone())
    ep.prepare_step()
    return ep


def ep_state(ep):
    return {"x": ep.x, "v": ep.v, "previous_v": ep.previous_v, "last_gradient": ep.history.last_gradient,
            "last_update": ep.history.last_update, "log_scale": ep.history.log_scale}


def one_iteration(network, saved, engine, ep, label):
    """Compare one learned iteration from ep's prepared state."""
    s = ep_state(ep)
    engine.load_state(s["x"], s["v"], s["previous_v"], s["last_gradient"], s["last_update"], s["log_scale"])
    engine.begin_step()
    b = engine.buffers
    perm = b["perm"].long()
    spacing = ep.params.spacing
    report = {"case": label, "particles": ep.n}
    report["candidate_err_spacing"] = float((b["cand"] - ep.candidate[perm]).abs().max() / spacing)
    cand_before = b["cand"].clone()
    with torch.no_grad():
        proposals, stored, _, _, grads, _ = learned_iteration(network, [ep])
    engine.iteration()
    torch.cuda.synchronize()
    g_ref = grads[0][perm]
    report["g_rel"] = rel(b["g"], g_ref)
    report["y0_rel"] = rel(b["y0"], saved["y0"][perm])
    report["h2_rel"] = rel(b["h2"], saved["h2"][perm])
    report["y4_rel"] = rel(b["y4"], saved["y4"][perm])
    dir_ref = torch.tanh(saved["dir_pre"][perm])
    report["direction_max_abs"] = float((b["dir"] - dir_ref).abs().max())
    report["log_scale_engine"] = b["red"][2:4].tolist()
    report["log_scale_ref"] = stored[0].tolist()
    upd_ref = (proposals[0] - ep.candidate)[perm]
    upd_eng = b["cand"] - cand_before
    report["update_err_spacing"] = float((upd_eng - upd_ref).abs().max() / spacing)
    report["update_rel"] = rel(upd_eng, upd_ref)
    report["update_max_spacing"] = float(upd_ref.abs().max() / spacing)
    report["max_neighbours"] = engine.max_neighbours()
    print(json.dumps(report), flush=True)
    return report


TOLERANCE = {"g_rel": 1e-3, "gnn_rel": 1e-2, "direction_max_abs": 1e-2, "log_scale": 1e-3, "update_err_spacing": 1e-3,
             "twin_factor": 2.0, "twin_slack_spacing": 0.01, "mean_height_rel": 0.05, "isolated_abs": 0.02,
             "p99_comp_factor": 2.0, "p99_comp_slack": 1e-3}


def iteration_failures(report):
    t = TOLERANCE
    bad = []
    if report["g_rel"] >= t["g_rel"]: bad.append("g_rel")
    bad += [k for k in ("y0_rel", "h2_rel", "y4_rel") if report[k] >= t["gnn_rel"]]
    if report["direction_max_abs"] >= t["direction_max_abs"]: bad.append("direction")
    if max(abs(a - b) for a, b in zip(report["log_scale_engine"], report["log_scale_ref"])) >= t["log_scale"]:
        bad.append("log_scale")
    if report["update_err_spacing"] >= t["update_err_spacing"]: bad.append("update")
    return [f"{report['case']}: {b}" for b in bad]


def spacing_of(scene):
    return scene.spacing


def metrics(x, scene, device):
    ep = Episode(scene, device)
    ep.x = x
    c = ep.state_compression()
    return {"mean_comp": float(c.clamp_min(0).mean()), "max_comp": float(c.max()),
            "p99_comp": float(torch.quantile(c, 0.99)), "mean_height": float(x[:, 1].mean()),
            "isolated": float(isolated_fraction(ep))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(HERE.parent / "runs/v5-ms/weights_010000.pt"))
    parser.add_argument("--scene", default="dambreak")
    parser.add_argument("--hz", type=float, default=0, help="0: scene default dt; else same physical stiffness")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warm", type=int, default=30)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--fine-warps", type=int, choices=(1, 2, 4), help="force warps per fine GNN tile")
    parser.add_argument("--coarse-warps", type=int, choices=(1, 2, 4), help="force warps per coarse GNN tile")
    parser.add_argument("--scenario", default="", help="a sim/scenarios.py scenario instead of --scene")
    parser.add_argument("--count", type=int, default=1800, help="particles of a --scenario")
    parser.add_argument("--k-water", type=float, default=None,
                        help="stiffness k (train.py --k-water); default the checkpoint's train_config k_water, 0 = scene's")
    parser.add_argument("--jacobi", type=int, default=0, help="Jacobi finish iterations per rollout step (viewer K+J)")
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(0)
    network = load_network(args.weights, device)
    saved = hooks(network)
    checkpoint = torch.load(args.weights, map_location=device)
    scenario = scenarios.make(args.scenario, args.count) if args.scenario else None
    scene = scenario.scene if scenario else SCENES[args.scene]
    if args.hz:
        factor = (scene.dt * args.hz) ** -2
        scene = replace(scene, dt=1.0 / args.hz, stiffness_ratio=scene.stiffness_ratio * factor,
                        wall_ratio=scene.wall_ratio * factor)
    k_water = args.k_water if args.k_water is not None else (checkpoint.get("train_config") or {}).get("k_water")
    if k_water:   # as viewer3d/server.py: the stiffness the checkpoint was trained at
        scene = replace(scene, stiffness_ratio=k_water * scene.dt ** 2 / scene.spacing ** 2)
    engine = FluidEngine(checkpoint["network"], scene, config=checkpoint["config"])
    if args.fine_warps: engine.tile_warps["fine"] = args.fine_warps
    if args.coarse_warps: engine.tile_warps["coarse"] = args.coarse_warps
    print(json.dumps({"weights": args.weights, "config": checkpoint["config"], "tile_warps": engine.tile_warps,
                      "k_water": k_water, "particles": engine.n, "jacobi": args.jacobi}))

    # 1. single iterations
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    failures = iteration_failures(
        one_iteration(network, saved, engine, episode_from(scene, device, ep_state(ep)), "t=0 iteration 1"))
    with torch.no_grad():
        for _ in range(args.warm):
            learned_step(network, ep, args.iterations)
    failures += iteration_failures(
        one_iteration(network, saved, engine, episode_from(scene, device, ep_state(ep)), f"after {args.warm} steps"))

    # 2. rollout: reference learned_step vs engine.step (CUDA graph), same jittered start
    if args.steps <= 0:
        print(json.dumps({"verdict": "FAIL" if failures else "PASS", "failures": failures, "tolerance": TOLERANCE}))
        return
    ref = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    x0 = ref.x.clone()
    # chaos baseline: the reference itself from a start perturbed by 1e-6 spacing (shows inherent divergence)
    twin = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    twin.x = twin.x + 1e-6 * spacing_of(scene) * torch.randn(twin.x.shape, generator=torch.Generator().manual_seed(1)).to(device)
    twin.prepare_step()
    engine.load_state(ref.x, ref.v, ref.previous_v)
    spacing = scene.spacing
    traj = []
    ref_series, eng_series, twin_series = [], [], []
    reference_step = make_stepper(network, args.iterations, args.jacobi, 0.0)
    for step in range(1, args.steps + 1):
        if scenario is not None and scenario.moving:   # moving walls: pose at the end of this step, for all three
            rows = scenario.obstacles_at(step * scene.dt)
            ref.node_fields().set_obstacles(rows)
            twin.node_fields().set_obstacles(rows)
            engine.set_obstacles(rows)
        reference_step(ref)
        reference_step(twin)
        engine.step(args.iterations, args.jacobi)
        xe = engine.positions()
        err = float((xe - ref.x).abs().max() / spacing)
        if step in (1, 2, 5) or step % 10 == 0:
            traj.append({"step": step, "pos_err_spacing": round(err, 6),
                         "pos_rmse_spacing": round(float((xe - ref.x).square().sum(1).mean().sqrt() / spacing), 6),
                         "twin_err_spacing": round(float((twin.x - ref.x).abs().max() / spacing), 6),
                         "twin_rmse_spacing": round(float((twin.x - ref.x).square().sum(1).mean().sqrt() / spacing), 6),
                         "displacement_spacing": round(float((ref.x - x0).norm(dim=1).max() / spacing), 3)})
        if step % 10 == 0 or step == args.steps:
            ref_series.append(metrics(ref.x.clone(), scene, device))
            eng_series.append(metrics(xe, scene, device))
            twin_series.append(metrics(twin.x.clone(), scene, device))
    for row in traj:
        print(json.dumps(row), flush=True)
    keys = ref_series[0].keys()
    summary = {"rollout_steps": args.steps, "iterations": args.iterations, "dt": scene.dt,
               "max_neighbours": engine.max_neighbours(), "finite": bool(torch.isfinite(engine.positions()).all())}
    for k in keys:
        summary[f"ref_{k}"] = [round(m[k], 5) for m in ref_series]
        summary[f"eng_{k}"] = [round(m[k], 5) for m in eng_series]
        summary[f"twin_{k}"] = [round(m[k], 5) for m in twin_series]   # chaos floor (not a criterion)
    print(json.dumps(summary), flush=True)
    t = TOLERANCE
    if not summary["finite"]: failures.append("rollout: non-finite positions")
    for row in traj:
        if row["pos_rmse_spacing"] > t["twin_factor"] * row["twin_rmse_spacing"] + t["twin_slack_spacing"]:
            failures.append(f"rollout step {row['step']}: rmse vs chaos twin")
    for r, e in zip(ref_series, eng_series):
        if abs(e["mean_height"] - r["mean_height"]) > t["mean_height_rel"] * abs(r["mean_height"]):
            failures.append("rollout: mean height")
        if abs(e["isolated"] - r["isolated"]) > t["isolated_abs"]: failures.append("rollout: isolated fraction")
        if e["p99_comp"] > t["p99_comp_factor"] * r["p99_comp"] + t["p99_comp_slack"]:
            failures.append("rollout: p99 compression")
    print(json.dumps({"verdict": "FAIL" if failures else "PASS", "failures": failures, "tolerance": TOLERANCE}))


if __name__ == "__main__":
    main()
