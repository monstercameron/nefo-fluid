# Benchmarks

Every table below was produced by a script from the files in [`results/`](results/). You can regenerate it after a new
run with `python docs/scripts/extract_results.py`. Each section gives the command that produced the raw numbers, the
hardware, and caveats. The narrative and analysis are in the paper ([`docs/index.html`](docs/index.html)).

**Reading rules**

- *ms per frame*: one 60 Hz step with K learned iterations, timed on the GPU over a 10-step burst. Cells show min /
  median of 9 fresh-start repeats, then % of the 4 ms budget computed from the min.
- *Shared GPU*: the laptop GPU also drives the Windows desktop, and often ran our other jobs. Absolute timings can
  move by up to about 2x between sessions, and medians are the safer number.
- *Single seed*: every learned model is one training seed and one evaluation start (seed 0, 5% jitter). Seed
  variance has not been measured. Differences of a few points are not established effects.

## Hardware and software

| role | hardware | software |
|---|---|---|
| inference, all timings, all rollouts not on the fleet | laptop, NVIDIA RTX Spark N1X (Blackwell, sm_121, 6,144 CUDA cores), Windows 11 ARM64 | WSL Ubuntu 24.04 aarch64, Python 3.12, PyTorch 2.14.1+cu130, NVRTC 13.0, cuda-bindings 13.4.4; Chrome 156 (Dawn); wgpu-py 0.33.0 (Vulkan) |
| training, fleet benchmarks (`energy_bench` of batch 4, exact reference) | Vast.ai RTX 5090 (sm_120), 2 jobs per box | PyTorch 2.11.0+cu128 |

## 1. PTX engine: ms per 60 Hz frame

```bash
cd engine
python bench_engine.py --weights ../runs/fleet/v7-60hz-3lvl/weights.pt --hz 60 --iterations 3,5,6,10 \
  --reference "" --output bench_results_3lvl.json
python bench_engine.py --weights ../runs/v5-ms/weights_010000.pt --hz 60 --iterations 3,5,6,10 --reference ""
```

**1a. Three-level `v7-60hz-3lvl`** (levels 4/16/64, width 96, 476,644 parameters).
Source: `results/raw/engine__bench_results_3lvl.json`. Shared GPU.

| particles | K=3 | K=5 | K=6 | K=10 |
|---|---:|---:|---:|---:|
| 1,800 | 0.39 / 0.40 (10%) | 0.66 / 0.74 (16%) | 0.78 / 0.78 (20%) | 1.30 / 1.46 (32%) |
| 10,011 | 0.95 / 1.04 (24%) | 1.70 / 1.82 (42%) | 2.08 / 2.17 (52%) | 3.56 / 3.82 (89%) |
| 49,928 | 4.65 / 4.82 (116%) | 7.89 / 8.37 (197%) | 9.62 / 9.89 (240%) | 15.46 / 15.71 (386%) |
| 100,128 | 9.25 / 9.71 (231%) | 15.51 / 16.19 (388%) | 18.98 / 19.48 (475%) | 31.86 / 32.76 (797%) |

**1b. Two-level `v5-ms` at 10k steps** (levels 4/16, 383,428 parameters). This is a separate run in the same
session as 1a. Source: `results/raw/engine__bench_results.json`. Shared GPU.

| particles | K=3 | K=5 | K=6 | K=10 |
|---|---:|---:|---:|---:|
| 1,800 | 0.41 / 0.48 (10%) | 0.74 / 0.82 (18%) | 0.78 / 0.88 (20%) | 1.31 / 1.61 (33%) |
| 10,011 | 0.98 / 1.11 (25%) | 1.75 / 1.91 (44%) | 2.14 / 2.37 (53%) | 3.48 / 3.69 (87%) |
| 49,928 | 4.58 / 5.23 (115%) | 7.19 / 8.15 (180%) | 9.73 / 10.04 (243%) | 16.05 / 17.52 (401%) |
| 100,128 | 10.01 / 11.00 (250%) | 17.16 / 18.70 (429%) | 21.07 / 21.86 (527%) | 32.33 / 36.04 (808%) |

## 2. WGSL engine against PTX, same session

```bash
cd webgpu
python export.py ...                                 # checkpoint -> weights/<name>.bin + .json (WSL, torch)
~/.venvs/nefo-wgpu/Scripts/python.exe bench.py       # native wgpu/Vulkan -> bench_results.json
python -m http.server 8795 --bind 127.0.0.1          # then index.html?bench=1 in Chrome -> bench_results_browser.json
```

The checkpoint is `v5-ms` at 20k steps, the WGSL default backend is Vulkan, and timings are in ms per 60 Hz frame. The
PTX column was measured in the same session (`bench_results_ptx_now.json`). Other jobs kept the GPU 73% to 95% busy
during this measurement. The native 100K K = 5 minimum (56 ms) is below its own 50K value and is an artefact of that
load. An optimization pass on the shaders is in progress, so this is the **baseline**.
Source: `results/raw/webgpu__bench_results*.json`.

| particles | K | PTX min | WGSL native min / median | WGSL browser min / median |
|---|---:|---:|---:|---:|
| 1,800 | 3 | 0.49 | 1.69 / 3.26 | 2.82 / 3.01 |
| 1,800 | 5 | 0.95 | 5.33 / 6.20 | 4.52 / 4.84 |
| 1,800 | 10 | 2.06 | 10.72 / 12.43 | 6.93 / 9.14 |
| 10,011 | 3 | 1.44 | 7.73 / 10.00 | 6.99 / 7.75 |
| 10,011 | 5 | 3.34 | 15.24 / 18.71 | 11.25 / 12.27 |
| 10,011 | 10 | 7.03 | 28.39 / 33.69 | 22.68 / 23.66 |
| 49,928 | 3 | 8.51 | 30.89 / 41.26 | 26.04 / 27.60 |
| 49,928 | 5 | 14.55 | 57.45 / 61.85 | 43.49 / 46.47 |
| 49,928 | 10 | 38.23 | 101.08 / 120.24 | 88.62 / 91.97 |
| 100,128 | 3 | 21.42 | 57.39 / 78.11 | 53.37 / 56.49 |
| 100,128 | 5 | 35.59 | 56.23 / 102.72 | 92.34 / 96.00 |
| 100,128 | 10 | 76.14 | 117.67 / 219.37 | 187.39 / 207.36 |

## 3. Dam-break quality at 60 Hz (2 s, 1,800 particles)

```bash
cd sim
python sweep.py --weights <checkpoint> --output ../runs/bench60/<run> --only L3_60hz,L5_60hz   # runs/debug/bench_fleet.sh
python sweep.py --weights ../runs/fleet/v7-60hz-3lvl/weights.pt --output ../runs/bench-substep6 --only L6_60hz
```

The scene is a 0.4 x 0.8 m column in a 1.6 m tank, spacing 0.0133 m, with a 5% jittered start (seed 0). Walls use the
physical stiffness at the evaluated rate (`sweep.scene_at`). Metrics:

- *isolated*: particles with fewer than 2 neighbours within 1.5 spacings, mean over the last second;
- *wall mass*: within 3 spacings of either side wall and above 0.25 m, after 1 s;
- *front*: the time the furthest particle passes 90% of the tank width;
- the settled column has a mean height of 0.10 m.

*Train walls* records how the network was trained. `soft` means the wall ratio was not scaled with Δt (11x softer
than evaluation at 60 Hz). `fixed` marks local runs v1-v5, trained at 100-400 Hz before the physical-stiffness change, with the stiffness and wall ratios fixed per step. `physical` means scaled like
evaluation (paper section 6.8).

The exact solve was computed on the fleet by `sim/exact.py` (L-BFGS to tolerance) and cached as
`runs/fleet/reference-cache/exact2_dambreak_60hz_120steps_every1_jitter0.05.npz`. Its metrics were recomputed by
`extract_results.py`, and its convergence was not logged. `v8-lr1e-4` is an interim 25k-step checkpoint.
Source: `results/rollouts_dambreak.csv`, `results/exact_reference_60hz.json`. Single seed.

| model | batch | train walls | isolated (last s) | final h (m) | wall mass | front (s) |
|---|---:|---:|---:|---:|---:|---:|
| exact solve (`exact2_` cache) | - | - | 17.5% | 0.180 | 4.2% | 0.483 |
| `v6-curriculum` | 1 | soft | K=3: 29.5% | 0.543 | 2.0% | 0.8 |
| `v6-curriculum` | 1 | soft | K=5: 20.0% | 0.310 | 1.4% | 0.55 |
| `v6-game` | 1 | soft | K=3: 32.7% | 0.446 | 2.9% | 0.767 |
| `v6-game` | 1 | soft | K=5: 21.6% | 0.222 | 3.1% | 0.567 |
| `v6-game-cheap` | 1 | soft | K=3: 23.6% | 0.338 | 2.5% | 0.717 |
| `v6-game-cheap` | 1 | soft | K=5: 18.1% | 0.207 | 1.8% | 0.6 |
| `v7-60hz-3lvl` | 1 | soft | K=3: 20.9% | 0.224 | 1.7% | 0.8 |
| `v7-60hz-3lvl` | 1 | soft | K=5: 14.5% | 0.177 | 2.8% | 0.65 |
| `v7-60hz-3lvl` | 1 | soft | K=6: 9.4% | 0.149 | 0.9% | 0.483 |
| `v7-60hz-3lvl` | 1 | soft | K=10: 9.3% | 0.180 | 4.8% | 0.55 |
| `v7-scale` | 1 | soft | K=3: 49.6% | 0.850 | 3.8% | 0.717 |
| `v7-scale` | 1 | soft | K=5: 25.3% | 0.306 | 3.6% | 0.583 |
| `v7-scale` | 1 | soft | K=10: 12.4% | 0.160 | 1.2% | 0.467 |
| `v8-30-60hz` | 2 | soft | K=3: 10.0% | 0.163 | 1.1% | 0.633 |
| `v8-30-60hz` | 2 | soft | K=5: 8.0% | 0.138 | 0.6% | 0.5 |
| `v8-budget123` | 2 | soft | K=3: 10.4% | 0.168 | 1.9% | 0.533 |
| `v8-budget123` | 2 | soft | K=5: 6.8% | 0.148 | 1.8% | 0.533 |
| `v8-flat` | 2 | soft | K=3: 12.3% | 0.251 | 5.1% | 1.683 |
| `v8-flat` | 2 | soft | K=5: 6.5% | 0.374 | 4.7% | never |
| `v8-h1024` | 2 | soft | K=3: 14.2% | 0.226 | 1.8% | 0.833 |
| `v8-h1024` | 2 | soft | K=5: 8.7% | 0.145 | 1.2% | 0.6 |
| `v8-lr1e-3` | 2 | soft | K=3: 19.6% | 0.189 | 2.1% | 0.567 |
| `v8-lr1e-3` | 2 | soft | K=5: 11.6% | 0.169 | 3.4% | 0.483 |
| `v8-lr1e-4` | 2 | soft | K=5: 14.9% | 0.220 | 1.2% | 0.567 |
| `v8-unweighted` | 2 | soft | K=3: 23.6% | 0.408 | 2.5% | 0.583 |
| `v8-unweighted` | 2 | soft | K=5: 12.6% | 0.192 | 2.8% | 0.5 |
| `c3-2lvl` | 3 | physical | K=3: 18.2% | 0.220 | 4.3% | 0.667 |
| `c3-2lvl` | 3 | physical | K=5: 13.7% | 0.168 | 2.3% | 0.533 |
| `c3-2lvl-ft200` | 3 | physical | K=3: 20.5% | 0.228 | 1.5% | 0.567 |
| `c3-2lvl-ft200` | 3 | physical | K=5: 14.0% | 0.153 | 1.5% | 0.5 |
| `v5` | local | fixed | K=5: 15.2% | 0.210 | 1.4% | 1.333 |
| `v5` | local | fixed | K=10: 6.8% | 0.316 | 3.9% | 0.967 |
| `v5-ms` | local | fixed | K=5: 16.4% | 0.817 | 11.7% | 1.15 |
| `v5-ms` | local | fixed | K=10: 8.7% | 0.276 | 6.4% | 0.817 |
| `v6-game-lr3e-4` | local | soft | K=3: 56.8% | 1.477 | 5.5% | 0.567 |
| `v6-game-lr3e-4` | local | soft | K=5: 44.5% | 1.130 | 7.0% | 0.5 |
| `v6-game-lr3e-4` | local | soft | K=10: 31.5% | 0.659 | 8.5% | 0.433 |

Substepping (two 120 Hz steps per frame, `runs/bench-substep`), `v7-60hz-3lvl`:

| schedule | iterations per 60 Hz frame | isolated | final h (m) | front (s) |
|---|---:|---:|---:|---:|
| 2 x 120 Hz, K=2 | 4 | 23.8% | 0.423 | 0.567 |
| 2 x 120 Hz, K=3 | 6 | 11.9% | 0.145 | 0.483 |

The 100-400 Hz sweeps of the local models (`runs/sweep-v5-10k`, `runs/sweep2-*`) are in the same CSV and in Tables 4
and 5 of the paper.

## 4. Energy injection over 10 s at 60 Hz (K = 5)

```bash
cd sim
python energy_bench.py --weights <checkpoint> --ks 3,5,10 --jacobi 0,1      # each batch-4 job runs this on its own weights
python energy_bench.py --weights ../runs/fleet/c3-2lvl/weights.pt --ks 3,5,10 --jacobi 0,1,2   # fix-jacobi
```

There are three scenes, each with physical walls:

- the dam break;
- a pool at rest (0.25 m deep, 1% jitter);
- a 0.5 x 0.2 m block dropped at 1 m/s onto a 0.15 m pool.

E = mean(|v|²)/2 + g · mean(y), per unit mass. The columns are:

- *injected*: the sum of all per-step rises of E;
- *E rises on*: the share of steps on which E rose;
- *agitation*: the RMS particle speed over the last 3 s;
- *spray*: the isolated fraction over the last 3 s.

A pool at rest starts only 0.003 J/kg above its rest energy (1.2395 against 1.2364 J/kg), so every joule injected
there comes from the solver.

`energy_bench.py` gained options while batch 4 ran. Rows can therefore come from slightly different versions of the
script, and one repeated configuration differs by about 8% in injected energy. These runs were on the fleet, so
timing is irrelevant. All runs are single seed. Rows with XSPH, damping or the limiter, and the K = 3 and K = 10 rows,
are in `results/energy_bench.csv`.

| model | scene | Jacobi | injected (J/kg) | E rises on | agitation (m/s) | spray (last 3 s) |
|---|---:|---:|---:|---:|---:|---:|
| `c3-2lvl` | dambreak | 0 | 1.61 | 41.0% | 0.84 | 11.3% |
| `c3-2lvl` | dambreak | 1 | 0.84 | 33.8% | 0.47 | 3.7% |
| `c3-2lvl` | dambreak | 2 | 1.09 | 38.2% | 0.60 | 5.3% |
| `c3-2lvl` | drop | 0 | 3.28 | 42.3% | 0.88 | 11.2% |
| `c3-2lvl` | drop | 1 | 1.86 | 39.5% | 0.47 | 3.8% |
| `c3-2lvl` | drop | 2 | 1.99 | 39.3% | 0.57 | 4.4% |
| `c3-2lvl` | pool | 0 | 2.93 | 61.2% | 1.03 | 11.4% |
| `c3-2lvl` | pool | 1 | 1.46 | 55.2% | 0.65 | 4.5% |
| `c3-2lvl` | pool | 2 | 1.65 | 54.0% | 0.72 | 5.1% |
| `e4-60-tw8` | dambreak | 0 | 0.95 | 39.7% | 0.64 | 5.4% |
| `e4-60-tw8` | dambreak | 1 | 0.98 | 40.5% | 0.54 | 4.2% |
| `e4-60-tw8` | drop | 0 | 3.27 | 37.2% | 0.68 | 5.8% |
| `e4-60-tw8` | drop | 1 | 2.40 | 40.7% | 0.55 | 3.9% |
| `e4-60-tw8` | pool | 0 | 1.94 | 67.7% | 0.93 | 7.9% |
| `e4-60-tw8` | pool | 1 | 1.57 | 59.8% | 0.66 | 4.5% |
| `e4-b35-tw8` | dambreak | 0 | 1.21 | 44.7% | 0.59 | 5.2% |
| `e4-b35-tw8` | dambreak | 1 | 1.03 | 41.3% | 0.51 | 3.9% |
| `e4-b35-tw8` | drop | 0 | 3.26 | 35.7% | 0.69 | 6.2% |
| `e4-b35-tw8` | drop | 1 | 2.23 | 41.0% | 0.52 | 3.7% |
| `e4-b35-tw8` | pool | 0 | 1.94 | 64.8% | 0.87 | 7.7% |
| `e4-b35-tw8` | pool | 1 | 1.77 | 58.8% | 0.66 | 4.2% |
| `e4-b3` | dambreak | 0 | 1.13 | 39.7% | 0.68 | 7.1% |
| `e4-b3` | dambreak | 1 | 0.91 | 40.3% | 0.55 | 4.5% |
| `e4-b3` | drop | 0 | 3.03 | 38.0% | 0.69 | 6.4% |
| `e4-b3` | drop | 1 | 2.11 | 38.5% | 0.56 | 4.4% |
| `e4-b3` | pool | 0 | 1.84 | 66.8% | 0.90 | 8.3% |
| `e4-b3` | pool | 1 | 1.55 | 57.0% | 0.65 | 4.4% |
| `e4-long-tw8` | dambreak | 0 | 1.24 | 39.2% | 0.61 | 5.9% |
| `e4-long-tw8` | dambreak | 1 | 1.49 | 46.0% | 0.68 | 5.2% |
| `e4-long-tw8` | drop | 0 | 3.25 | 38.8% | 0.70 | 7.0% |
| `e4-long-tw8` | drop | 1 | 2.03 | 42.8% | 0.58 | 4.3% |
| `e4-long-tw8` | pool | 0 | 1.51 | 72.3% | 0.86 | 8.2% |
| `e4-long-tw8` | pool | 1 | 1.23 | 55.3% | 0.57 | 3.5% |
| `e4-long` | dambreak | 0 | 1.00 | 36.2% | 0.61 | 5.2% |
| `e4-long` | dambreak | 1 | 0.66 | 38.7% | 0.47 | 3.4% |
| `e4-long` | drop | 0 | 1.98 | 43.7% | 0.68 | 6.1% |
| `e4-long` | drop | 1 | 1.81 | 38.8% | 0.48 | 3.2% |
| `e4-long` | pool | 0 | 1.93 | 63.2% | 0.97 | 8.2% |
| `e4-long` | pool | 1 | 1.15 | 59.2% | 0.57 | 3.1% |
| `e4-tw16` | dambreak | 0 | 1.14 | 40.5% | 0.80 | 9.1% |
| `e4-tw16` | dambreak | 1 | 1.17 | 39.8% | 0.63 | 4.7% |
| `e4-tw16` | drop | 0 | 3.72 | 42.2% | 0.90 | 10.1% |
| `e4-tw16` | drop | 1 | 2.75 | 43.3% | 0.66 | 5.0% |
| `e4-tw16` | pool | 0 | 3.11 | 61.0% | 1.08 | 10.6% |
| `e4-tw16` | pool | 1 | 1.78 | 57.0% | 0.69 | 5.0% |
| `e4-tw4` | dambreak | 0 | 1.13 | 39.0% | 0.79 | 8.1% |
| `e4-tw4` | dambreak | 1 | 0.72 | 35.8% | 0.48 | 3.6% |
| `e4-tw4` | drop | 0 | 3.49 | 38.8% | 0.83 | 8.3% |
| `e4-tw4` | drop | 1 | 2.20 | 40.2% | 0.52 | 3.9% |
| `e4-tw4` | pool | 0 | 2.33 | 66.7% | 1.01 | 8.9% |
| `e4-tw4` | pool | 1 | 1.35 | 55.7% | 0.57 | 3.2% |
| `v6-game` | dambreak | 0 | 5.91 | 63.3% | 0.93 | 32.1% |

## 5. Training runs

The configuration of every checkpoint, read from the checkpoint itself, is in `results/checkpoint_configs.json`.
Final training statistics are in `results/training_runs.csv`, and the logged curves are in
`results/training_curves.json`. The terminal weight is not stored in checkpoints, so it is parsed from the run name
(`tw<N>`). Fleet throughput ranged from 13 to 54 training steps/s per job, depending on model size and on the other
job sharing the box.

## Regenerating

```bash
python docs/scripts/extract_results.py     # runs/ (not committed) -> results/ ; needs numpy, torch (CPU is fine)
python docs/scripts/make_figures.py        # results/ -> docs/figures/*.svg and the tables in docs/index.html
```
