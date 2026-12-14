"""PyTorch-reference side of webgpu/check.py (runs in WSL with ~/.venvs/nefo; the WGSL engine runs on Windows).

dump:  reference data for one check configuration -> .npz
       - two single-iteration cases (t=0 and after --warm steps): the step-start state, and the reference outputs
         of one learned iteration (candidate, gradient, y0, h2, y4, tanh(direction), stored log scale, proposal);
       - a rollout of --steps steps from the jittered start (seed 0): reference and chaos-twin positions at the
         reported steps, and the bulk metrics of the reference and of TWINS chaos twins.
judge: engine outputs (.npz from check.py) vs the dump: errors, chaos-twin rollout criterion, bulk metrics,
       tolerances, PASS / FAIL (engine/check.py's tolerances; bulk metrics on ensemble means).
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
sys.path.insert(0, str(HERE.parent / "engine"))

from bench import SCENES, load_network  # noqa: E402
from check import TOLERANCE as PTX_TOLERANCE, episode_from, ep_state, hooks, metrics  # noqa: E402
from solver import Episode, learned_iteration, learned_step  # noqa: E402

# engine/check.py's TOLERANCE, unchanged: no f16 relaxation was needed (the GNN activations are stored in fp16 like
# the PTX engine's and stay well inside gnn_rel 1e-2). The one change is how the bulk metrics of the chaotic rollout
# are judged: on ensemble means (engine runs vs reference + chaos twins) instead of single chaotic trajectories
# (WEBGPU_LOG.md "Check"); the strict single-run criterion is still reported.
TOLERANCE = dict(PTX_TOLERANCE)
TWINS = 4   # chaos twins: the reference ensemble for the bulk metrics (WEBGPU_LOG.md "Check")
REPORT_STEPS = lambda steps: [s for s in range(1, steps + 1) if s in (1, 2, 5) or s % 10 == 0 or s == steps]  # noqa: E731


def scene_of(name, hz):
    scene = SCENES[name]
    if hz:
        factor = (scene.dt * hz) ** -2
        scene = replace(scene, dt=1.0 / hz, stiffness_ratio=scene.stiffness_ratio * factor,
                        wall_ratio=scene.wall_ratio * factor)
    return scene


def np32(t):
    return t.detach().float().cpu().numpy()


def iteration_case(network, saved, ep):
    s = ep_state(ep)
    e = episode_from(ep.scene, ep.x.device, s)
    out = {k: np32(v) for k, v in s.items()}
    out["candidate"] = np32(e.candidate)
    with torch.no_grad():
        proposals, stored, _, _, grads, _ = learned_iteration(network, [e])
    out.update(g=np32(grads[0]), y0=np32(saved["y0"]), h2=np32(saved["h2"]), y4=np32(saved["y4"]),
               dir=np32(torch.tanh(saved["dir_pre"])), stored=np32(stored[0]), proposal=np32(proposals[0]))
    return out


def dump(args):
    device = torch.device("cuda")
    torch.manual_seed(0)
    network = load_network(args.weights, device)
    saved = hooks(network)
    scene = scene_of(args.scene, args.hz)
    data = {"scene": json.dumps({"tank_width": scene.tank_width, "blocks": [list(b) for b in scene.blocks],
                                 "spacing": scene.spacing, "dt": scene.dt, "stiffness_ratio": scene.stiffness_ratio,
                                 "wall_ratio": scene.wall_ratio, "viscosity": scene.viscosity, "jitter": scene.jitter}),
            "args": json.dumps(vars(args))}
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    data["params"] = np.array([ep.params.rho0, ep.params.k, ep.params.kw, ep.params.h])
    for k, v in iteration_case(network, saved, ep).items():
        data[f"c0_{k}"] = v
    with torch.no_grad():
        for _ in range(args.warm):
            learned_step(network, ep, args.iterations)
    for k, v in iteration_case(network, saved, ep).items():
        data[f"c1_{k}"] = v
    ref = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    x0 = ref.x.clone()
    twins = []    # chaos twins: the reference from starts perturbed by 1e-6 spacing (seed 1 = engine/check.py's twin)
    for seed in range(1, TWINS + 1):
        tw = Episode(scene, device, generator=torch.Generator().manual_seed(0))
        tw.x = tw.x + 1e-6 * scene.spacing * torch.randn(tw.x.shape, generator=torch.Generator().manual_seed(seed)).to(device)
        tw.prepare_step()
        twins.append(tw)
    twin = twins[0]
    data["x0"], data["v0"] = np32(ref.x), np32(ref.v)
    steps = REPORT_STEPS(args.steps)
    ref_x, twin_x, series, twin_series = [], [], [], []
    for step in range(1, args.steps + 1):
        with torch.no_grad():
            learned_step(network, ref, args.iterations)
            for tw in twins:
                learned_step(network, tw, args.iterations)
        if step in steps:
            ref_x.append(np32(ref.x))
            twin_x.append(np32(twin.x))
        if step % 10 == 0 or step == args.steps:
            series.append(metrics(ref.x.clone(), scene, device))
            twin_series.append([metrics(tw.x.clone(), scene, device) for tw in twins])
    data["report_steps"] = np.array(steps)
    data["ref_x"], data["twin_x"] = np.stack(ref_x), np.stack(twin_x)
    data["ref_metrics"] = json.dumps(series)
    data["twin_metrics"] = json.dumps(twin_series)
    data["displacement"] = np.array([float((torch.from_numpy(x).to(device) - x0).norm(dim=1).max() / scene.spacing)
                                     for x in ref_x])
    np.savez(args.out, **data)
    print(json.dumps({"dump": args.out, "particles": int(len(x0))}))


def rel(a, b):
    return float(np.abs(a.astype(np.float64) - b).max() / max(np.abs(b).max(), 1e-30))


def bulk_failures(ref_series, series, report_steps, label):
    """engine/check.py's bulk-metric criteria (metric points every 10 steps)."""
    t = TOLERANCE
    steps = [s for s in report_steps if s % 10 == 0 or s == report_steps[-1]]
    out = []
    for step, r, m in zip(steps, ref_series, series):
        if abs(m["mean_height"] - r["mean_height"]) > t["mean_height_rel"] * abs(r["mean_height"]):
            out.append(f"{label} step {step}: mean height")
        if abs(m["isolated"] - r["isolated"]) > t["isolated_abs"]:
            out.append(f"{label} step {step}: isolated fraction")
        if m["p99_comp"] > t["p99_comp_factor"] * r["p99_comp"] + t["p99_comp_slack"]:
            out.append(f"{label} step {step}: p99 compression")
    return out


def ensemble_mean(series_list):
    """Per metric point, the mean of each metric over the runs of an ensemble ([run][point] -> metrics)."""
    return [{k: float(np.mean([run[i][k] for run in series_list])) for k in series_list[0][i]}
            for i in range(len(series_list[0]))]


def judge(args):
    d = np.load(args.dump)
    e = np.load(args.engine)
    scene = json.loads(str(d["scene"]))
    spacing = scene["spacing"]
    device = torch.device("cuda")
    sc = replace(SCENES["dambreak"], tank_width=scene["tank_width"], blocks=[tuple(b) for b in scene["blocks"]],
                 spacing=spacing, dt=scene["dt"], stiffness_ratio=scene["stiffness_ratio"],
                 wall_ratio=scene["wall_ratio"], viscosity=scene["viscosity"], jitter=scene["jitter"])
    t = TOLERANCE
    failures, rows = [], []
    for c, label in (("c0", "t=0 iteration 1"), ("c1", f"after {json.loads(str(d['args']))['warm']} steps")):
        r = {"case": label}
        r["candidate_err_spacing"] = float(np.abs(e[f"{c}_candidate"] - d[f"{c}_candidate"]).max() / spacing)
        r["g_rel"] = rel(e[f"{c}_g"], d[f"{c}_g"])
        for k in ("y0", "h2", "y4"):
            r[f"{k}_rel"] = rel(e[f"{c}_{k}"], d[f"{c}_{k}"])
        r["direction_max_abs"] = float(np.abs(e[f"{c}_dir"] - d[f"{c}_dir"]).max())
        r["log_scale_engine"] = [float(v) for v in e[f"{c}_stored"]]
        r["log_scale_ref"] = [float(v) for v in d[f"{c}_stored"]]
        upd_ref = d[f"{c}_proposal"] - d[f"{c}_candidate"]
        upd_eng = e[f"{c}_proposal"] - e[f"{c}_candidate"]
        r["update_err_spacing"] = float(np.abs(upd_eng - upd_ref).max() / spacing)
        r["update_max_spacing"] = float(np.abs(upd_ref).max() / spacing)
        rows.append(r)
        print(json.dumps(r), flush=True)
        bad = []
        if r["g_rel"] >= t["g_rel"]: bad.append("g_rel")
        bad += [k for k in ("y0_rel", "h2_rel", "y4_rel") if r[k] >= t["gnn_rel"]]
        if r["direction_max_abs"] >= t["direction_max_abs"]: bad.append("direction")
        if max(abs(a - b) for a, b in zip(r["log_scale_engine"], r["log_scale_ref"])) >= t["log_scale"]:
            bad.append("log_scale")
        if r["update_err_spacing"] >= t["update_err_spacing"]: bad.append("update")
        failures += [f"{label}: {b}" for b in bad]
    traj = []
    ref_series = json.loads(str(d["ref_metrics"]))
    eng_series = []
    x0 = torch.from_numpy(d["x0"]).to(device)
    for idx, step in enumerate(d["report_steps"].tolist()):
        xe, xr, xt = e["rollout_x"][idx], d["ref_x"][idx], d["twin_x"][idx]
        row = {"step": step,
               "pos_err_spacing": round(float(np.abs(xe - xr).max() / spacing), 6),
               "pos_rmse_spacing": round(float(np.sqrt(((xe - xr) ** 2).sum(1).mean()) / spacing), 6),
               "twin_err_spacing": round(float(np.abs(xt - xr).max() / spacing), 6),
               "twin_rmse_spacing": round(float(np.sqrt(((xt - xr) ** 2).sum(1).mean()) / spacing), 6),
               "displacement_spacing": round(float(d["displacement"][idx]), 3)}
        traj.append(row)
        print(json.dumps(row), flush=True)
        if step % 10 == 0 or idx == len(d["report_steps"]) - 1:
            eng_series.append(metrics(torch.from_numpy(xe).to(device), sc, device))
    del x0
    summary = {"rollout_steps": int(d["report_steps"][-1]), "finite": bool(np.isfinite(e["rollout_x"]).all()),
               "max_neighbours": int(e["max_neighbours"])}
    for k in ref_series[0]:
        summary[f"ref_{k}"] = [round(m[k], 5) for m in ref_series]
        summary[f"eng_{k}"] = [round(m[k], 5) for m in eng_series]
    twins = json.loads(str(d["twin_metrics"]))        # [metric point][twin] -> metrics
    ref_runs = [ref_series] + [[pt[j] for pt in twins] for j in range(len(twins[0]))]
    eng_runs = [eng_series] + [[metrics(torch.from_numpy(x).to(device), sc, device) for x in run]
                               for run in e["ensemble_x"]]
    ref_mean, eng_mean = ensemble_mean(ref_runs), ensemble_mean(eng_runs)
    for k in ("mean_height", "isolated", "p99_comp"):
        summary[f"twins_{k}"] = [[round(m[k], 5) for m in pt] for pt in twins]
        summary[f"ref_ensemble_mean_{k}"] = [round(m[k], 5) for m in ref_mean]
        summary[f"eng_ensemble_mean_{k}"] = [round(m[k], 5) for m in eng_mean]
        summary[f"eng_ensemble_range_{k}"] = [[round(min(r[i][k] for r in eng_runs), 5),
                                               round(max(r[i][k] for r in eng_runs), 5)] for i in range(len(eng_mean))]
    summary["ensembles"] = {"reference": len(ref_runs), "engine": len(eng_runs)}
    print(json.dumps(summary), flush=True)
    if not summary["finite"]: failures.append("rollout: non-finite positions")
    for row in traj:
        if row["pos_rmse_spacing"] > t["twin_factor"] * row["twin_rmse_spacing"] + t["twin_slack_spacing"]:
            failures.append(f"rollout step {row['step']}: rmse vs chaos twin")
    steps_all = d["report_steps"].tolist()
    strict = bulk_failures(ref_series, eng_series, steps_all, "rollout")
    twin_strict = [bulk_failures(ref_series, run, steps_all, f"chaos twin {j}") for j, run in enumerate(ref_runs[1:], 1)]
    print(json.dumps({"strict_bulk_failures (engine/check.py criterion, single runs)": strict,
                      "reference twins failing the strict criterion themselves": sum(twin_strict, [])}), flush=True)
    failures += bulk_failures(ref_mean, eng_mean, steps_all, "rollout ensemble mean")
    result = {"verdict": "FAIL" if failures else "PASS", "failures": failures,
              "strict_verdict": "FAIL" if (failures or strict) else "PASS", "strict_bulk_failures": strict,
              "twin_strict_bulk_failures": sum(twin_strict, []), "tolerance": TOLERANCE}
    print(json.dumps(result), flush=True)
    Path(args.result).write_text(json.dumps({"iterations": rows, "rollout": traj, "summary": summary, **result}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--weights", required=True)
    p.add_argument("--scene", default="dambreak")
    p.add_argument("--hz", type=float, default=0)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--warm", type=int, default=30)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--out", required=True)
    q = sub.add_parser("judge")
    q.add_argument("--dump", required=True)
    q.add_argument("--engine", required=True)
    q.add_argument("--result", required=True)
    args = parser.parse_args()
    (dump if args.cmd == "dump" else judge)(args)


if __name__ == "__main__":
    main()
