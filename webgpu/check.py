"""Numerical check: WGSL engine (native wgpu, Vulkan) vs the PyTorch reference (sim/), with engine/check.py's criteria.

Two processes: the reference runs in WSL (ref.py dump / judge, torch + CUDA), the engine runs here (Windows venv
~/.venvs/nefo-wgpu: wgpu + numpy). For each configuration:
  1. ref.py dump (cached in scratch/check/): reference single iterations at t=0 and after `warm` steps, and a rollout
     with its chaos twin;
  2. the engine from the same states: one learned iteration each (candidate, gradient, y0, h2, y4, direction,
     log scale, update), then the same rollout;
  3. 23 more engine rollouts from the start perturbed by 1e-6 spacing (engine ensemble for the bulk metrics);
  4. ref.py judge: errors vs tolerances, chaos-twin rollout criterion, bulk metrics on ensemble means (engine 24 runs
     vs reference + 4 chaos twins) -> PASS / FAIL (engine/check.py's single-run bulk verdict is printed too).
Configurations: default 200 Hz K=10 (30 warm steps) and the game config 60 Hz K=5 (10 warm steps), 60-step rollouts.

Usage (Windows): ~/.venvs/nefo-wgpu/Scripts/python.exe check.py [--weights v5-ms-20k] [--configs 200hz_k10,60hz_k5]
                 [--no-subgroups] [--backend Vulkan|D3D12]
Exit code 0 on PASS.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from native import WgpuFluid  # noqa: E402

ROOT = HERE.parent
WSL_PY = "~/.venvs/nefo/bin/python"
CONFIGS = {   # name: (hz (0 = scene default 200 Hz), iterations, warm steps, rollout steps)
    "200hz_k10": (0, 10, 30, 60),
    "60hz_k5": (60, 5, 10, 60),
}
ENGINE_ENSEMBLE = 24  # engine runs for the bulk metrics (1 unperturbed + 23 perturbed starts; cheap, cuts noise)
CHECKPOINTS = {"v5-ms-20k": "runs/v5-ms/weights_020000.pt", "v6-game": "runs/fleet/v6-game/weights.pt",
               "v7-60hz-3lvl": "runs/fleet/v7-60hz-3lvl/weights.pt"}


def wsl_path(p):
    p = Path(p).resolve()
    return "/mnt/" + p.drive[0].lower() + p.as_posix()[2:]


def wsl(args, tag):
    """Run ref.py in WSL through a script file (keeps the quoting out of the Windows -> WSL hop)."""
    script = HERE / "scratch" / "check" / f"wsl_{tag}.sh"
    script.write_text(f"cd {wsl_path(HERE)} && {WSL_PY} ref.py {' '.join(args)}\n", newline="\n")
    out = subprocess.run(["wsl", "bash", wsl_path(script)], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout, out.stderr)
        raise RuntimeError(f"ref.py {args[0]} failed")
    return out.stdout


def engine_case(eng, d, c):
    """One learned iteration from the reference step-start state; outputs in the original particle order."""
    eng.load_state(d[f"{c}_x"], d[f"{c}_v"], d[f"{c}_previous_v"], d[f"{c}_last_gradient"], d[f"{c}_last_update"],
                   d[f"{c}_log_scale"])
    eng.begin_step()
    perm = eng.perm()
    out = {"candidate": eng.original(eng.seg(3), perm)}
    eng.iteration()
    out["g"] = eng.original(eng.seg(5), perm)
    for k in ("y0", "h2", "y4"):
        out[k] = eng.original(eng.act(k), perm)
    out["dir"] = eng.original(eng.seg(8), perm)
    out["stored"] = eng.red()[0:2]
    out["proposal"] = eng.original(eng.seg(3), perm)
    return {f"{c}_{k}": v for k, v in out.items()}


def run_config(name, weights, args):
    hz, iterations, warm, steps = CONFIGS[name]
    folder = HERE / "scratch" / "check"
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{weights}_{name}"
    dump = folder / f"ref_{tag}.npz"
    if not dump.exists():
        print(json.dumps({"event": "reference dump", "config": name}), flush=True)
        wsl(["dump", "--weights", wsl_path(ROOT / CHECKPOINTS[weights]), "--hz", str(hz), "--iterations", str(iterations),
             "--warm", str(warm), "--steps", str(steps), "--out", wsl_path(dump)], tag)
    d = np.load(dump)
    scene = json.loads(str(d["scene"]))
    eng = WgpuFluid(HERE / "weights" / f"{weights}.json", scene, backend=args.backend,
                    subgroups=False if args.no_subgroups else None)
    print(json.dumps({"config": name, "weights": weights, "particles": eng.n, "iterations": iterations, **eng.features}),
          flush=True)
    ref_params = d["params"]
    ours = [1.0 / eng.uvals["ph2"][1], eng.uvals["ph2"][2], eng.uvals["ph2"][3], eng.h]
    assert np.allclose(ours, ref_params, rtol=1e-6), (ours, ref_params)
    assert eng.n == len(d["x0"])
    out = {}
    out.update(engine_case(eng, d, "c0"))
    out.update(engine_case(eng, d, "c1"))
    eng.load_state(d["x0"], d["v0"])
    report = d["report_steps"].tolist()
    xs = []
    for step in range(1, report[-1] + 1):
        eng.step(iterations)
        if step in report:
            xs.append(eng.positions())
    out["rollout_x"] = np.stack(xs)
    # engine ensemble for the bulk metrics: the same start perturbed by 1e-6 spacing (as the reference's chaos twins)
    points = [s for s in report if s % 10 == 0 or s == report[-1]]
    ensemble = []
    for seed in range(1, ENGINE_ENSEMBLE):
        noise = 1e-6 * scene["spacing"] * np.random.default_rng(seed).standard_normal(d["x0"].shape)
        eng.load_state((d["x0"] + noise).astype(np.float32), d["v0"])
        xs = []
        for step in range(1, points[-1] + 1):
            eng.step(iterations)
            if step in points:
                xs.append(eng.positions())
        ensemble.append(np.stack(xs))
    out["ensemble_x"] = np.stack(ensemble)
    out["max_neighbours"] = np.array(eng.max_neighbours())
    engine_file = folder / f"eng_{tag}{'_nosg' if args.no_subgroups else ''}.npz"
    np.savez(engine_file, **out)
    result = folder / f"result_{tag}{'_nosg' if args.no_subgroups else ''}.json"
    print(wsl(["judge", "--dump", wsl_path(dump), "--engine", wsl_path(engine_file), "--result", wsl_path(result)], tag),
          flush=True)
    return json.loads(result.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="v5-ms-20k", choices=sorted(CHECKPOINTS))
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--backend", default="Vulkan")
    parser.add_argument("--no-subgroups", action="store_true")
    args = parser.parse_args()
    verdicts, strict = {}, {}
    for name in args.configs.split(","):
        result = run_config(name, args.weights, args)
        verdicts[name], strict[name] = result["verdict"], result["strict_verdict"]
    final = "PASS" if all(v == "PASS" for v in verdicts.values()) else "FAIL"
    print(json.dumps({"check": "webgpu engine vs PyTorch reference", "weights": args.weights, "backend": args.backend,
                      "subgroups": not args.no_subgroups, "configs": verdicts,
                      "strict_engine_check_bulk_criterion": strict, "verdict": final}))
    print(f"VERDICT: {final}  (bulk metrics on ensemble means; engine/check.py's single-run bulk "
          f"criterion: {strict})")
    sys.exit(0 if final == "PASS" else 1)


if __name__ == "__main__":
    main()
