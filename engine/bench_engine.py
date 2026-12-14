"""Benchmark: engine vs PyTorch reference, ms per learned iteration and ms per simulated second.

Scenes: the bench.py dam break (tank 1.6 m, block 0.4 x 0.8 m, 5% jitter) with the spacing scaled so the block holds
~1.8K / 10K / 50K / 100K particles; time steps 60 and 120 Hz with the physical stiffness kept (sweep.py scene_at).
Engine time per step comes from CUDA-graph replays of a whole time step (K iterations + finish), after a few warm-up
steps, reported as the best of 9 repeats plus the median (each timed burst follows an untimed burst from the same fresh start, so clocks are up and the state is
healthy). ms/iteration = slope of step time over K. Per-kernel breakdown: CUDA events recorded inside a captured step.

Usage (WSL, ideally with training paused): python bench_engine.py [--sizes 1800,10000,50000,100000] [--reference 1800,10000]
"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))

from bench import SCENES, load_network  # noqa: E402
from solver import Episode, accept_learned, learned_iteration, sync  # noqa: E402
from engine import FluidEngine  # noqa: E402


def scene_for(particles, hz):
    base = SCENES["dambreak"]
    spacing = math.sqrt(0.4 * 0.8 / particles)
    scene = replace(base, spacing=spacing)
    factor = (scene.dt * hz) ** -2
    return replace(scene, dt=1.0 / hz, stiffness_ratio=scene.stiffness_ratio * factor,
                   wall_ratio=scene.wall_ratio * factor)


def time_engine_steps(engine, scene, iterations, steps, repeats=9):
    """(min, median) over repeats of the mean step time of `steps` graph replays, each repeat from the same fresh start
    (a long free run would time whatever state the scene drifts into, e.g. a diverged one)."""
    x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
    engine.load_state(x0, v0, v0.clone())
    engine.step(iterations)              # capture + warm-up
    times = []
    for _ in range(repeats):
        engine.load_state(x0, v0, v0.clone())
        for _ in range(steps):           # untimed burst: keeps the GPU clocks up (they drop between short bursts)
            engine.step(iterations)
        engine.load_state(x0, v0, v0.clone())
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(steps):
            engine.step(iterations)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / steps)
    return min(times), statistics.median(times)


def breakdown(engine, scene, iterations=5, repeats=9):
    """Per-stage GPU time (ms per iteration; begin/finish per step): CUDA events recorded inside one captured step,
    best over replays from the same fresh start (the GPU is time-shared with the desktop; see ENGINE_LOG)."""
    x0, v0 = scene.initial_state(torch.Generator().manual_seed(0))
    names, events = [], []

    def mark(name):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        names.append(name)
        events.append(event)

    engine.load_state(x0, v0, v0.clone())
    engine.step(iterations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mark("start")
        engine.begin_step()
        mark("begin_step")
        for _ in range(iterations):
            for name, fn in engine.stage_list():
                fn()
                mark(name)
        engine.finish_step()
        mark("finish_step")
    samples = {}
    for _ in range(repeats):
        engine.load_state(x0, v0, v0.clone())
        graph.replay()
        sync()
        engine.load_state(x0, v0, v0.clone())
        graph.replay()
        sync()
        acc = {}
        for e0, e1, name in zip(events[:-1], events[1:], names[1:]):
            acc[name] = acc.get(name, 0.0) + e0.elapsed_time(e1)
        for name, value in acc.items():
            samples.setdefault(name, []).append(value)
    per_step = ("begin_step", "finish_step")
    return {k: round(min(v) / (1 if k in per_step else iterations), 4) for k, v in samples.items()}


def time_reference(network, scene, device, iterations=4):
    """Reference (sim/solver.py) cost: median ms per learned iteration (learned_iteration + accept_learned, incl.
    its neighbour refreshes) and ms per finish_step (incl. prepare_step), from the jittered start."""
    ep = Episode(scene, device, generator=torch.Generator().manual_seed(0))
    iteration_ms, finish_ms = [], []
    with torch.no_grad():
        for step in range(2):
            for it in range(iterations):
                sync()
                t = time.perf_counter()
                proposals, scales, _, _, grads, _ = learned_iteration(network, [ep])
                accept_learned([ep], proposals, scales, grads)
                sync()
                if step or it:
                    iteration_ms.append(1000 * (time.perf_counter() - t))
            t = time.perf_counter()
            ep.finish_step()
            sync()
            finish_ms.append(1000 * (time.perf_counter() - t))
    return statistics.median(iteration_ms), statistics.median(finish_ms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(HERE.parent / "runs/v5-ms/weights_010000.pt"))
    parser.add_argument("--sizes", default="1800,10000,50000,100000")
    parser.add_argument("--reference", default="1800,10000", help="sizes at which the PyTorch reference is timed")
    parser.add_argument("--hz", default="60,120")
    parser.add_argument("--iterations", default="3,5,10")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", default=str(HERE / "bench_results.json"))
    args = parser.parse_args()
    device = torch.device("cuda")
    checkpoint = torch.load(args.weights, map_location=device)
    network = load_network(args.weights, device)
    sizes = [int(s) for s in args.sizes.split(",")]
    ref_sizes = {int(s) for s in args.reference.split(",") if s}
    hzs = [float(h) for h in args.hz.split(",")]
    ks = [int(k) for k in args.iterations.split(",")]
    results = []
    for particles in sizes:
        for hz in hzs:
            scene = scene_for(particles, hz)
            engine = FluidEngine(checkpoint["network"], scene, config=checkpoint["config"])
            row = {"particles": engine.n, "hz": hz, "engine_ms_per_step": {}, "engine_ms_per_sim_s": {},
                   "engine_ms_per_step_median": {}}
            for k in ks:
                best, median = time_engine_steps(engine, scene, k, args.steps)
                row["engine_ms_per_step"][k] = round(best, 4)
                row["engine_ms_per_step_median"][k] = round(median, 4)
                row["engine_ms_per_sim_s"][k] = round(best * hz, 2)
            k_lo, k_hi = min(ks), max(ks)
            row["engine_ms_per_iteration"] = round(
                (row["engine_ms_per_step"][k_hi] - row["engine_ms_per_step"][k_lo]) / (k_hi - k_lo), 4)
            row["engine_step_overhead_ms"] = round(
                row["engine_ms_per_step"][k_lo] - k_lo * row["engine_ms_per_iteration"], 4)
            if hz == hzs[0]:
                row["breakdown_ms"] = breakdown(engine, scene)
            row["max_neighbours"] = engine.max_neighbours()
            if particles in ref_sizes:
                iteration_ms, finish_ms = time_reference(network, scene, device)
                row["reference_ms_per_iteration"] = round(iteration_ms, 3)
                row["reference_ms_per_sim_s"] = {k: round((k * iteration_ms + finish_ms) * hz, 1) for k in ks}
                row["speedup_per_iteration"] = round(iteration_ms / row["engine_ms_per_iteration"], 1)
                row["speedup_per_sim_s"] = {k: round(row["reference_ms_per_sim_s"][k] / row["engine_ms_per_sim_s"][k], 1)
                                            for k in ks}
            print(json.dumps(row), flush=True)
            results.append(row)
            del engine
            torch.cuda.empty_cache()
    Path(args.output).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
