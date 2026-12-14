"""Benchmark the WGSL engine natively (wgpu-py; Vulkan by default): ms per 60 Hz step at 1.8K / 10K / 50K / 100K
particles x K = 3 / 5 / 10, per-kernel breakdown at 10K and 100K, side by side with the PTX engine
(engine/bench_results.json, 60 Hz rows) and as % of the 4 ms fluid budget.

Timing like engine/bench_engine.py: every repeat starts from the same fresh state, runs an untimed 10-step burst
(clocks up), reloads the state and times a 10-step burst (one compute pass, GPU timestamps at its begin / end);
ms per step = burst / 10. Reported: min and median over repeats (the desktop shares the GPU, see WEBGPU_LOG.md).
Breakdown: ms per stage of one learned iteration (begin_step / finish_step: per step), see breakdown().

Usage (Windows): ~/.venvs/nefo-wgpu/Scripts/python.exe bench.py [--backend Vulkan] [--sizes ...] [--ks 3,5,10]
"""

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from native import WgpuFluid, initial_state, scene_for  # noqa: E402

BUDGET_MS = 4.0


def time_bursts(eng, x, v, iterations, steps, repeats):
    plan = eng.plan_step(iterations) * steps
    times = []
    for _ in range(repeats):
        eng.load_state(x, v)
        eng.submit(plan)
        eng.load_state(x, v)
        times.append(eng.time_stages([plan])[0] / steps)
    return min(times), statistics.median(times)


def breakdown(eng, x, v, repeats, reps=10):
    """Per-stage ms of the first learned iteration (and begin_step / finish_step): from the same state, run the stages
    before it untimed, then time one pass with the stage repeated `reps` times (min over repeats / reps). Repeating
    the stage in one pass makes the timing robust to the GPU being shared (short passes get preempted unevenly);
    single-stage passes are not used because their timestamps under-report short kernels on wgpu/Vulkan
    (neighbours 1.4 us alone vs 29 us inside a pass). The stages are idempotent or nearly so under repetition; the
    rest of the iteration runs afterwards because only k_apply resets the coarse member counters that a repeated
    encode inflates."""
    stages = eng.plan_begin() + eng.plan_iteration() + eng.plan_finish()
    out = {}
    for i, stage in enumerate(stages):
        best = float("inf")
        for _ in range(repeats):
            eng.load_state(x, v)
            if i:
                eng.submit(stages[:i])
            best = min(best, eng.time_stages([[stage] * reps])[0] / reps)
            eng.submit(stages[i + 1:])   # finish the iteration: k_apply resets the coarse maps and member counters
        out[stage[0]] = round(best, 4)
    return out


def ptx_rows():
    rows = json.loads((HERE.parent / "engine" / "bench_results.json").read_text())
    return {r["particles"]: r for r in rows if r["hz"] == 60.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="v5-ms-20k")
    parser.add_argument("--backend", default="Vulkan")
    parser.add_argument("--sizes", default="1800,10000,50000,100000")
    parser.add_argument("--ks", default="3,5,10")
    parser.add_argument("--hz", type=float, default=60)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--breakdown-sizes", default="10000,100000")
    parser.add_argument("--no-subgroups", action="store_true")
    parser.add_argument("--output", default=str(HERE / "bench_results.json"))
    args = parser.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    ptx = ptx_rows()
    results = {"backend": args.backend, "hz": args.hz, "weights": args.weights, "steps_per_burst": args.steps,
               "repeats": args.repeats, "rows": []}
    for particles in [int(s) for s in args.sizes.split(",")]:
        scene = scene_for(particles, args.hz)
        eng = WgpuFluid(HERE / "weights" / f"{args.weights}.json", scene, backend=args.backend,
                        subgroups=False if args.no_subgroups else None)
        results["features"] = eng.features
        x, v = initial_state(scene)
        row = {"particles": eng.n, "ms_per_step": {}, "ms_per_step_median": {}, "pct_budget": {}}
        for k in ks:
            best, med = time_bursts(eng, x, v, k, args.steps, args.repeats)
            row["ms_per_step"][k] = round(best, 4)
            row["ms_per_step_median"][k] = round(med, 4)
            row["pct_budget"][k] = round(100 * best / BUDGET_MS, 1)
        p = ptx.get(eng.n) or min(ptx.values(), key=lambda r: abs(r["particles"] - eng.n))
        row["ptx_ms_per_step"] = {int(k): v for k, v in p["engine_ms_per_step"].items()}
        if str(particles) in args.breakdown_sizes.split(","):
            row["breakdown_ms"] = bd = breakdown(eng, x, v, args.repeats)
            per_step = bd["begin_step"] + bd["finish_step"]
            row["breakdown_step_estimate_ms"] = {k: round(per_step + k * (sum(bd.values()) - per_step), 4) for k in ks}
            row["ptx_breakdown_ms"] = p.get("breakdown_ms")
        row["max_neighbours"] = eng.max_neighbours()
        print(json.dumps(row), flush=True)
        results["rows"].append(row)
        del eng
    Path(args.output).write_text(json.dumps(results, indent=1))
    print("\n| particles | K | WGSL ms/step (min) | median | % of 4 ms | PTX ms/step | WGSL / PTX |")
    print("|---|---|---|---|---|---|---|")
    for r in results["rows"]:
        for k in ks:
            w, m, p = r["ms_per_step"][k], r["ms_per_step_median"][k], r["ptx_ms_per_step"].get(k)
            print(f"| {r['particles']} | {k} | {w:.2f} | {m:.2f} | {100 * w / BUDGET_MS:.0f}% | {p:.2f} | {w / p:.2f}x |")


if __name__ == "__main__":
    main()
