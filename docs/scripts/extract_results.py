"""Build the curated results/ tables from the raw run folders (runs/, engine/, webgpu/, fleet/).

runs/ is not committed (564 MB, mostly checkpoints); results/ is. Every number in the paper (docs/) and in
BENCHMARKS.md comes from a file this script writes, and every row says which raw file it came from.

Run from the repository root, ideally in the WSL venv that has numpy and torch:
    ~/.venvs/nefo/bin/python docs/scripts/extract_results.py
Without numpy the per-frame time series and the exact-reference metrics are skipped (existing files are kept);
without torch the checkpoint configurations are skipped (existing file is kept). CPU only, a minute or so.
"""

import csv
import glob
import json
import os
import re
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "results"

try:
    import numpy as np
except ImportError:      # optional: time series + exact reference
    np = None
try:
    import torch
except ImportError:      # optional: checkpoint configs
    torch = None

# ------------------------------------------------------------------------------------------------ run metadata
# batch, training-wall regime and a one-line description per run. "soft" = trained with wall_ratio 1e3 at every dt
# (the train/eval wall mismatch, DEVLOG "Peer data review #1"); "physical" = wall_ratio 1e3 (200 dt)^2 as in eval;
# "fixed" = local runs at 100-400 Hz with wall_ratio 1e3 (equal to the eval walls at 200 Hz only).
LOCAL = {
    "baseline": ("local", "fixed", "v1 straight NeDO port (mean aggregation, width 96, depth 1)"),
    "v2-weighted": ("local", "fixed", "v2 kernel-weighted aggregation (stopped: padded-graph bug)"),
    "v3-multiscale": ("local", "fixed", "v3 weighted + levels 4,16 (stopped: padded-graph bug)"),
    "v4": ("local", "fixed", "v4 Wendland C2, wall fill, viscosity, smooth truncation"),
    "v5": ("local", "fixed", "v5 lattice-calibrated wall fill, baseline shape"),
    "v5-ms": ("local", "fixed", "v5 multiscale: weighted, levels 4,16, 1 coarse round"),
    "v6-game-lr3e-4": ("local", "soft", "fine-tune of v5-ms@10k at 60-200 Hz, LR 3e-4 (stopped ~6k)"),
    "v6-game": ("local", "soft", "fine-tune of v5-ms@10k at 60-200 Hz, LR 3e-5 (stopped early)"),
}
FLEET_BATCH = {
    "1": ["v6-game", "v6-game-cheap", "v6-curriculum", "v6-curriculum-a", "v6-game-lr1e-5", "v7-60hz", "v7-60hz-w48",
          "v7-scale", "v7-60hz-3lvl"],
    "2": ["v6b-game", "v6b-game-30hz", "v8-w32", "v8-depth2", "v8-cr2", "v8-lvl8-32", "v8-unweighted", "v8-flat",
          "v8-budget123", "v8-30-60hz", "v8-h1024", "v8-lr1e-3", "v8-lr1e-4", "v8-4k", "v8-16k-3lvl"],
    "3": ["c3-base", "c3-base-s1", "c3-base-s2", "c3-2lvl", "c3-2lvl-ft200", "c3-4lvl", "c3-w48", "c3-w64",
          "c3-w48-cr2", "c3-120hz-b234", "c3-60hz-b35"],
    "4": ["e4-tw4", "e4-tw16", "e4-b3", "e4-b35-tw8", "e4-long", "e4-long-tw8", "e4-60-tw8"],
}
BATCH_OF = {run: b for b, runs in FLEET_BATCH.items() for run in runs}


def terminal_weight(run):
    m = re.search(r"tw(\d+)", run)
    return int(m.group(1)) if m else 1


def walls_of(run, local=False):
    if local:
        return LOCAL[run][1]
    return "physical" if BATCH_OF.get(run) in ("3", "4") else "soft"


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    print(f"wrote {rel(path)} ({len(rows)} rows)")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {rel(path)}")


# ------------------------------------------------------------------------------------------------ rollouts
# (summary folder, model label, checkpoint, start, timing note)
ROLLOUT_SOURCES = [
    ("sweep-v5-10k", "v5", "runs/v5/weights_010000.pt", "lattice", "exclusive GPU (training paused)"),
    ("sweep2-v5-020000", "v5", "runs/v5/weights_020000.pt", "jitter 0.05", "exclusive GPU (training paused)"),
    ("sweep2-v5-ms-010000", "v5-ms", "runs/v5-ms/weights_010000.pt", "jitter 0.05", "exclusive GPU (training paused)"),
    ("sweep-v6-game-5k", "v6-game-lr3e-4", "runs/v6-game-lr3e-4/weights_005000.pt", "jitter 0.05",
     "shared GPU (engine build running)"),
    ("bench-v7-60hz-3lvl", "v7-60hz-3lvl", "runs/fleet/v7-60hz-3lvl/weights.pt (final, 30k)", "jitter 0.05", "shared GPU"),
    ("bench-v7-scale", "v7-scale", "runs/fleet/v7-scale/weights.pt (final, 15k)", "jitter 0.05", "shared GPU"),
    ("bench-substep", "v7-60hz-3lvl", "runs/fleet/v7-60hz-3lvl/weights.pt (final, 30k)", "jitter 0.05", "shared GPU"),
    ("bench-substep6", "v7-60hz-3lvl", "runs/fleet/v7-60hz-3lvl/weights.pt (final, 30k)", "jitter 0.05", "shared GPU"),
]


def parse_config(name):
    m = re.match(r"L(\d+)(?:J(\d+))?(x?)_(\d+)hz", name)
    learned, jacobi, extrap, hz = int(m.group(1)), int(m.group(2) or 0), bool(m.group(3)), int(m.group(4))
    return learned, jacobi, extrap, hz


def rollouts():
    sources = list(ROLLOUT_SOURCES)
    for d in sorted(glob.glob(str(RUNS / "bench60" / "*"))):
        run = os.path.basename(d)
        ck = f"runs/fleet/{run}/weights.pt (final)"
        if not (RUNS / "fleet" / f"{run}.DONE").exists():
            ck = f"runs/fleet/{run}/weights.pt (INTERIM: run not finished at bench time)"
        sources.append((f"bench60/{run}", run, ck, "jitter 0.05", "shared GPU"))
    rows = []
    for folder, model, ck, start, timing in sources:
        path = RUNS / folder / "summary.json"
        if not path.exists():
            continue
        for r in json.loads(path.read_text()):
            learned, jacobi, extrap, hz = parse_config(r["config"])
            wall = r.get("wall_mass_after_1s", r.get("right_wall_mass_after_1s"))
            local = not ck.startswith("runs/fleet/")
            rows.append({
                "source": rel(path), "model": model, "batch": "local" if local else BATCH_OF.get(model),
                "train_walls": walls_of(model, local), "checkpoint": ck, "start": start, "config": r["config"], "hz": hz,
                "learned_iters": learned, "jacobi_iters": jacobi, "extrapolated": int(extrap),
                "iters_per_60hz_frame": round(learned * hz / 60, 2),
                "isolated_last_s": r["isolated_last_s"], "p99_compression_last_s": r["p99_last_s"],
                "peak_compression": r["peak_compression"], "final_mean_height_m": r["final_mean_height"],
                "wall_mass_after_1s": wall,
                "wall_metric": "both walls" if "wall_mass_after_1s" in r else "right wall only",
                "front_arrival_s": r["front_arrival_s"], "diverged_at_s": r["diverged_at"],
                "pytorch_ms_per_step": r["ms_per_step"], "timing_note": timing,
            })
    cols = ["source", "model", "batch", "train_walls", "checkpoint", "start", "config", "hz", "learned_iters",
            "jacobi_iters", "extrapolated", "iters_per_60hz_frame", "isolated_last_s", "p99_compression_last_s",
            "peak_compression", "final_mean_height_m", "wall_mass_after_1s", "wall_metric", "front_arrival_s",
            "diverged_at_s", "pytorch_ms_per_step", "timing_note"]
    write_csv(OUT / "rollouts_dambreak.csv", rows, cols)


# ------------------------------------------------------------------------------------------------ time series
SPACING, TANK = 0.0133, 1.6


def isolated_series(pos):
    """bench.isolated_fraction per frame: share of particles with < 2 neighbours within 1.5 spacings."""
    out = []
    r2 = (1.5 * SPACING) ** 2
    for frame in pos:
        d2 = ((frame[:, None, :] - frame[None, :, :]) ** 2).sum(-1)
        count = (d2 < r2).sum(1) - 1                     # minus self
        out.append(float((count < 2).mean()))
    return out


def front_and_wall(pos, seconds=2.0):
    frames = pos[int(1.0 * (len(pos) - 1) / seconds):]
    x, y = frames[..., 0], frames[..., 1]
    near = (x < 3 * SPACING) | (x > TANK - 3 * SPACING)
    wall = float((near & (y > 0.25)).mean())
    hit = np.nonzero(pos[..., 0].max(axis=1) > 0.9 * TANK)[0]
    front = None if len(hit) == 0 else round(float(hit[0]) * seconds / (len(pos) - 1), 3)
    return front, wall


def timeseries():
    """Per-frame isolated fraction and mean height at 60 Hz (dam break, 1,800 particles, 2 s = 121 frames)."""
    if np is None:
        print("numpy missing: skipped time series and exact reference")
        return
    series = {}
    folders = {"v7-60hz-3lvl": RUNS / "bench-v7-60hz-3lvl" / "60hz", "v7-60hz-3lvl/L6": RUNS / "bench-substep6" / "60hz"}
    for d in sorted(glob.glob(str(RUNS / "bench60" / "*" / "60hz"))):
        folders[Path(d).parent.name] = Path(d)
    for model, folder in folders.items():
        for f in sorted(folder.glob("L*_60hz.pos.f32")):
            pos = np.fromfile(f, dtype="<f4").reshape(-1, 1800, 2)
            key = f"{model.split('/')[0]}:{f.name.split('.')[0]}"
            series[key] = {"source": rel(f), "isolated": [round(v, 5) for v in isolated_series(pos)],
                           "mean_height": [round(float(v), 5) for v in pos[..., 1].mean(1)]}
    ref_path = RUNS / "fleet" / "reference-cache" / "exact2_dambreak_60hz_120steps_every1_jitter0.05.npz"
    if ref_path.exists():
        d = np.load(ref_path, allow_pickle=True)
        pos = d["positions"]
        iso = isolated_series(pos)
        front, wall = front_and_wall(pos)
        mx = np.asarray(d["max_compression"])
        series["exact2:reference_60hz"] = {"source": rel(ref_path), "isolated": [round(v, 5) for v in iso],
                                           "mean_height": [round(float(v), 5) for v in pos[..., 1].mean(1)]}
        write_json(OUT / "exact_reference_60hz.json", {
            "source": rel(ref_path),
            "solver": "sim/exact.py exact_solve: Gauss-Newton-diagonal preconditioned L-BFGS, Armijo backtracking, "
                      "pair list rebuilt past 0.45 x margin, stop at relative energy change < 1e-7 for 3 iterations "
                      "or 1000 iterations (sweep.REFERENCE_ITERATIONS)",
            "scene": "dam break 0.4 x 0.8 m in a 1.6 m tank, spacing 0.0133 m, 1,800 particles, jitter 0.05, 60 Hz, "
                     "physical stiffness (sweep.scene_at)",
            "produced_by": "fleet job ref-exact2 (python ref_cache.py), RTX 5090; the job crashed after writing the "
                           "60 Hz cache, before printing its summary (runs/fleet/ref-exact2.log)",
            "metrics_computed_by": "docs/scripts/extract_results.py with the formulas of sim/bench.py and sim/sweep.py",
            "frames": int(len(pos)), "seconds": 2.0,
            "isolated_last_s": round(float(np.mean(iso[-60:])), 4),
            "isolated_last_s_stored": round(float(np.mean(np.asarray(d["isolated_fraction"])[-60:])), 4),
            "final_mean_height_m": round(float(pos[-1, :, 1].mean()), 3),
            "peak_compression": round(float(mx.max()), 4),
            "peak_compression_excluding_frame0": round(float(mx[1:].max()), 4),
            "wall_mass_after_1s": round(wall, 4), "front_arrival_s": front,
            "ms_per_step": round(float(d["ms_per_step"]), 1),
            "caveat": "Convergence of each step was not logged; single run, single seed.",
        })
    write_json(OUT / "timeseries_dambreak_60hz.json", {
        "scene": "dam break, 1,800 particles, 60 Hz, 2 s; frame 0 = jittered start",
        "isolated_definition": "share of particles with fewer than 2 neighbours within 1.5 spacings (sim/bench.py)",
        "series": series})


# ------------------------------------------------------------------------------------------------ energy bench
def energy():
    rows = []
    files = sorted(glob.glob(str(RUNS / "fleet" / "*" / "energy.jsonl"))) + sorted(glob.glob(str(RUNS / "fleet" / "fix-*.jsonl")))
    for f in files:
        name = Path(f).parent.name if Path(f).name == "energy.jsonl" else Path(f).stem
        done = (RUNS / "fleet" / f"{name}.DONE").exists()
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            model = r["model"].removesuffix(".pt")
            rows.append({"source": rel(f), "job": name, "job_finished": int(done), "model": model,
                         "train_walls": walls_of(model), "terminal_weight": terminal_weight(model), **r})
    cols = ["source", "job", "job_finished", "model", "train_walls", "terminal_weight", "scene", "K", "jacobi", "damp",
            "xsph", "limit", "seconds", "injected", "rise_pct", "excess", "agitation", "height_plus", "spray_pct",
            "e_start", "e_end", "e_rest", "diverged"]
    write_csv(OUT / "energy_bench.csv", rows, cols)


# ------------------------------------------------------------------------------------------------ training
def training():
    configs = {}
    cfg_path = OUT / "checkpoint_configs.json"
    if torch is not None:
        paths = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(str(RUNS / "fleet" / "*" / "weights.pt"))}
        for local in ("baseline", "v2-weighted", "v4", "v5", "v5-ms", "v6-game-lr3e-4"):
            p = RUNS / local / "weights.pt"
            if p.exists():
                paths[f"local/{local}"] = str(p)
        for name, p in sorted(paths.items()):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            tc = ck.get("train_config", {})
            configs[name] = {"checkpoint": rel(p), "step": ck.get("step"), "network": ck["config"],
                             "parameters": int(sum(v.numel() for v in ck["network"].values())),
                             "train_config": {k: tc.get(k) for k in (
                                 "steps", "iteration_budgets", "hz_range", "horizons", "lr", "max_particles", "seed",
                                 "stiffness_scale_start", "viscous_probability", "pool_size", "batch_size")}}
        write_json(cfg_path, configs)
    elif cfg_path.exists():
        configs = json.loads(cfg_path.read_text())
    rows, curves = [], {}
    jsonls = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(str(RUNS / "fleet" / "*" / "train.jsonl"))}
    for local in LOCAL:
        p = RUNS / local / "train.jsonl"
        if p.exists():
            jsonls[f"local/{local}"] = str(p)
    for name, p in sorted(jsonls.items()):
        recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip().startswith("{")]
        recs = [r for r in recs if "step" in r]
        if not recs:
            continue
        run = name.removeprefix("local/")
        last = recs[-1]
        tail = recs[-5:]
        cfg = configs.get(name, {})
        net, tc = cfg.get("network", {}), cfg.get("train_config", {})
        fleet = not name.startswith("local/")
        rows.append({
            "run": name, "batch": BATCH_OF.get(run, "local") if fleet else "local",
            "train_walls": walls_of(run, local=not fleet),
            "description": "" if fleet else LOCAL.get(run, ("", "", ""))[2],
            "finished": int((RUNS / "fleet" / f"{run}.DONE").exists()) if fleet else "",
            "last_step": last["step"], "planned_steps": tc.get("steps"),
            "seconds": last.get("seconds"),
            "steps_per_s": round(last["step"] / last["seconds"], 1) if last.get("seconds") else None,
            "mean_rel_decrease_last5": round(sum(r["mean_relative_decrease"] for r in tail) / len(tail), 4),
            "fraction_improved_last5": round(sum(r["fraction_improved"] for r in tail) / len(tail), 4),
            "resets": last.get("resets"), "width": net.get("width"), "depth": net.get("depth"),
            "weighted": net.get("weighted"), "levels": " ".join(str(int(v)) for v in net.get("level_factors", [])),
            "coarse_rounds": net.get("coarse_rounds") if net.get("level_factors") else "",
            "parameters": cfg.get("parameters"), "budgets": " ".join(map(str, tc.get("iteration_budgets") or [])),
            "hz_range": "-".join(str(int(v)) for v in tc.get("hz_range") or []),
            "max_horizon": (tc.get("horizons") or [None])[-1], "lr": tc.get("lr"),
            "max_particles": tc.get("max_particles"), "seed": tc.get("seed"),
            "fine_tune": int(tc.get("stiffness_scale_start") == 1.0) if tc else "",
            "terminal_weight": terminal_weight(run), "source": rel(p),
        })
        stride = max(1, len(recs) // 75)
        curves[name] = {"step": [r["step"] for r in recs[::stride]],
                        "mean_relative_decrease": [round(r["mean_relative_decrease"], 4) for r in recs[::stride]]}
    cols = ["run", "batch", "train_walls", "description", "finished", "last_step", "planned_steps", "seconds",
            "steps_per_s", "mean_rel_decrease_last5", "fraction_improved_last5", "resets", "width", "depth",
            "weighted", "levels", "coarse_rounds", "parameters", "budgets", "hz_range", "max_horizon", "lr",
            "max_particles", "seed", "fine_tune", "terminal_weight", "source"]
    write_csv(OUT / "training_runs.csv", rows, cols)
    write_json(OUT / "training_curves.json", curves)


# ------------------------------------------------------------------------------------------------ engines + fleet
RAW = {
    "engine/bench_results.json": "PTX engine, 2-level checkpoint runs/v5-ms/weights_010000.pt, 60 Hz (multi-level engine)",
    "engine/bench_results_3lvl.json": "PTX engine, 3-level checkpoint runs/fleet/v7-60hz-3lvl/weights.pt, 60 Hz",
    "webgpu/bench_results.json": "WGSL engine, native wgpu/Vulkan, v5-ms-20k, 60 Hz, shared GPU",
    "webgpu/bench_results_browser.json": "WGSL engine, Chrome/Dawn, v5-ms-20k, 60 Hz, shared GPU",
    "webgpu/bench_results_ptx_now.json": "PTX engine (2-level, weights_020000) rerun in the WGSL session, shared GPU",
    "webgpu/bench_results_v7.json": "WGSL engine, native, 3-level v7-60hz-3lvl, 60 Hz, shared GPU",
}


def raw_snapshots():
    manifest = {}
    for src, note in RAW.items():
        p = ROOT / src
        if not p.exists():
            continue
        dst = OUT / "raw" / src.replace("/", "__")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
        manifest[rel(dst)] = {"copied_from": src, "note": note,
                              "source_mtime": time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(p.stat().st_mtime))}
    write_json(OUT / "raw" / "MANIFEST.json", manifest)


def fleet():
    status = ROOT / "fleet" / "status.txt"     # gitignored: only the spend figure is kept
    done = sorted(p.stem for p in (RUNS / "fleet").glob("*.DONE"))
    failed = sorted(p.stem for p in (RUNS / "fleet").glob("*.FAILED"))
    out = {"jobs_done": done, "jobs_failed": failed}
    if status.exists():
        m = re.search(r"^(\S+) spent=\$([\d.]+) cap=\$([\d.]+)", status.read_text(), re.M)
        if m:
            out.update({"status_time": m.group(1), "spent_usd": float(m.group(2)), "cap_usd": float(m.group(3))})
    path = OUT / "fleet_summary.json"
    if "spent_usd" not in out and path.exists():          # keep the last known spend when status.txt is absent
        old = json.loads(path.read_text())
        out.update({k: old[k] for k in ("status_time", "spent_usd", "cap_usd") if k in old})
    write_json(path, out)


if __name__ == "__main__":
    rollouts()
    energy()
    training()
    raw_snapshots()
    fleet()
    timeseries()
