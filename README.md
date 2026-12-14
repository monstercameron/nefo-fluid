# nefo-fluid

**Learned implicit-Euler optimizers for real-time game fluids.**

Can a small graph network, trained only on an energy, replace the inner solver of an implicit particle fluid
cheaply enough to run inside a game frame?

This repository ports the idea of NeDO, the Neural Deformable Optimizer [1], from deformable solids to a 2D
particle fluid. It contains:

- the energy;
- the multiscale learned optimizer and its self-supervised training;
- an anti-cheat evaluation suite;
- a hand-written CUDA/PTX inference engine;
- a WGSL/WebGPU port;
- a cloud training fleet;
- a full, append-only research log.

> **Paper (working draft), read online:** **https://monstercameron.github.io/nefo-fluid/** (source: [`docs/index.html`](docs/index.html), GitHub Pages from `docs/`).
> **Raw history:** [`DEVLOG.md`](DEVLOG.md). **Reproducible tables:** [`BENCHMARKS.md`](BENCHMARKS.md).

## Update, 14 December 2026

The paper's [update section](https://monstercameron.github.io/nefo-fluid/#update-2026-12-14) and
[`NEXT_STEPS.md`](NEXT_STEPS.md) have the details.

**Classical solvers now meet the real-time water targets.**
- The [3D fish tank](https://monstercameron.github.io/nefo-fluid/demo/tank3d_flip.html) runs a MAC-grid FLIP/APIC
  solver in WGSL at a steady 60 fps:
  - slosh period within 1% of theory, decaying in 39–67 s;
  - floating bodies at the Archimedes draft within 0.4 mm;
  - crater-and-droplet splashes.
- Tuned 2D PBF passes the water gates at 1.2–1.6 ms with 10K particles.

**The best learned model is the first to keep a still pool calm.** `ffC-full-nbhd` (force features + neighbourhood
residual gate) settles at 0.041 m/s, against 0.6 m/s for every earlier checkpoint. It runs on the PTX engine. But:
- it passes on only 2 of 3 seeds;
- it over-damps waves, with the U-tube 28–63% slow;
- it is not yet faster than tuned PBF at equal quality.

**The learned pieces inside classical solvers don't pay yet.** The PBF λ warm start is a no-go at 5K, and the FLIP
pressure solve is already cheap at shipping grids. Scale (100K–1M particles) is the remaining opening.

## North star

| | target |
|---|---|
| frame budget | **4 ms of GPU time per 60 Hz frame** (2 ms stretch), fixed cost per frame |
| stability | never diverges, never gains energy |
| plausibility | no spray, no wall-sticking, bounded compression, comes to rest |
| scale | 10K to 100K particles on one GPU |
| baseline to beat | game-grade GPU PBF / FleX at the same ms per frame |

## Scoreboard (honest)

**Speed: PTX engine, laptop RTX Spark N1X, 60 Hz, three-level checkpoint `v7-60hz-3lvl`.** Each cell is ms per frame
as min / median of 9 runs, with % of the 4 ms budget (from the min). Source: `results/raw/engine__bench_results_3lvl.json`.
The GPU was shared with the Windows desktop.

| particles | K = 5 | K = 6 | K = 10 |
|---:|---:|---:|---:|
| 1,800 | 0.66 / 0.74 (16%) | **0.78 / 0.78 (20%)** | 1.30 / 1.46 (32%) |
| 10,011 | 1.70 / 1.82 (42%) | **2.08 / 2.17 (52%)** | 3.56 / 3.82 (89%) |
| 49,928 | 7.89 / 8.37 (197%) | 9.62 / 9.89 (240%) | 15.46 / 15.71 (387%) |
| 100,128 | 15.51 / 16.19 (388%) | 18.98 / 19.48 (475%) | 31.86 / 32.76 (797%) |

The WGSL engine (Chrome/Dawn and native Vulkan) runs the same step **1.5 to 5.8 times slower** than PTX, measured in the
same session. Of the configurations measured, only 1.8K particles at K = 3 fits the 4 ms budget there.

**Quality: 2 s dam break, 1,800 particles, 60 Hz, single seed.** Source: `results/rollouts_dambreak.csv`,
`results/exact_reference_60hz.json`.

| solver | spray (isolated, last s) | final mean height | front arrival |
|---|---:|---:|---:|
| exact solve of the same energy (L-BFGS to tolerance) | 17.5% | 0.180 m | 0.483 s |
| `v7-60hz-3lvl`, K = 6 | 9.4% | 0.149 m | 0.483 s |
| `v7-60hz-3lvl`, K = 5 | 14.5% | 0.177 m | 0.650 s |
| `v8-budget123`, K = 5 | 6.8% | 0.148 m | 0.483 s |
| `c3-2lvl`, K = 5 + 1 Jacobi finish, from `energy_bench` (last 3 s of 10 s) | 3.7% | | |

**Unsolved:**

1. **Energy injection ("thrashing").** Over 10 s, every checkpoint we tested adds energy. A pool at rest gains energy
   on 54% to 85% of steps and never settles: its RMS speed stays between 0.57 and 1.31 m/s. One Jacobi finish
   iteration helps: for `c3-2lvl` at K = 5 it lowers the pool's RMS speed from 1.03 to 0.65 m/s. Nothing tried so far
   removes the injection.
2. **Low K.** At K = 3 per frame, the best models reach about 10% spray (`v8-30-60hz`, `v8-budget123`). The leader
   `v7-60hz-3lvl` is at 20.9%, with a late collapse (final height 0.224 m against 0.180 m for the exact solve).
3. **Instruments still unvalidated.** Two checks are pending:
   - the exact solve's 17.5% spray comes from one reference run whose convergence was not logged;
   - `energy_bench` has not yet been run on the exact step, which should inject about 0 J/kg.

See section 9 of the paper for the threats to validity. Most results are single-seed, and the timings come from a
shared GPU.

## Method in brief

- **Energy** (`sim/fluid.py`). One backward-Euler step is `argmin_x E(x)`, where E is the sum of:
  - inertia `|x - x̃|² / 2Δt²`;
  - a one-sided density penalty `k/2 · max(ρ/ρ₀ + wall_fill - 1, 0)²` with a Wendland C2 kernel, `h = 2.6` spacings;
  - viscosity `ν/2Δt · Σ w_ij |Δx_i - Δx_j|²`;
  - soft walls.

  The wall fill is calibrated against the discrete lattice, which fixed a 2.5% to 3.8% spurious wall pressure.
  The stiffness is physical, `k ∝ r_k (200 Δt)² / Δt²`, so that changing Δt keeps the same fluid.
- **Network** (`sim/optimizer.py`), following NeDO:
  - scale-free per-node features (gradient, previous gradient, previous update);
  - an MLP encoder;
  - a kernel-weighted mean-aggregation graph block;
  - two or three pooled coarse grid levels (cells of 4, 16 and 64 spacings) with zero-initialized back-projection,
    then a post-smoothing block;
  - a `tanh` direction head and a per-episode log step-size controller.

  The network has 0.38 M to 0.48 M parameters. Each move is saturated at 0.5 spacing.
- **Training** (`sim/train.py`):
  - self-supervised, minimizing the energy after one learned update; no simulation data;
  - an episode pool on the model's own rollouts, a horizon curriculum (1 to 512 steps) and a stiffness ramp;
  - random dam, pool, slosh, drop and double-dam scenes;
  - Muon for hidden matrices and AdamW for everything else;
  - optional terminal weight on the last iteration of each step.
- **Engines.**
  - `engine/` is hand-written CUDA, compiled by NVRTC to PTX. One CUDA graph runs a whole step, and the GNN runs on
    `mma.sync` fp16 tensor cores.
  - `webgpu/` is a WGSL port. It runs in the browser and natively on Vulkan with fp16 storage and fp32 math.

## Repository layout

```
sim/        energy, learned optimizer, training, benchmarks (bench, sweep, energy_bench), exact reference
engine/     CUDA/PTX inference engine (NVRTC, CUDA graphs, tensor-core GNN) + check/bench + ENGINE_LOG.md
webgpu/     WGSL inference engine: browser demo, native wgpu runner, export of checkpoints + WEBGPU_LOG.md
viewer/     2D replay viewer for recorded rollouts (viewer/data)
viewer3d/   live multi-tank 3D viewer (PTX / PyTorch / exact steppers, WebSocket, three.js WebGPU)
pool3d/     coupled-slice pseudo-3D pool demo with rigid bodies
fleet/      Vast.ai training-fleet scripts (queue controller, spend cap); machine-specific
review/     prompts to and verbatim replies from the LLM peer reviewers
results/    curated, committed results extracted from runs/ (see results/README.md)
docs/       the paper (GitHub Pages) + docs/scripts/ that regenerate results/ and every table and figure
DEVLOG.md   the complete, append-only research log
```

Not committed (see `.gitignore`): checkpoints (`*.pt`), `runs/` (about 570 MB), `clips/*.mp4`, the fleet's
runtime state, and any credentials.

## Quick start

Requirements: Python 3.12, PyTorch 2.11 or later with CUDA (`torch.optim.Muon`), numpy. The engine also needs
`cuda-bindings` and NVRTC (`nvidia-cuda-nvrtc`), but no nvcc.

```bash
cd sim
# train (one RTX 5090: about 13-54 steps/s depending on model and co-tenancy; 30k steps)
python train.py --weighted --levels 4,16,64 --coarse-rounds 1 --max-particles 8000 \
  --hz 60,120 --budgets 3,5,8 --output ../runs/my-run
# 60 Hz dam-break quality metrics (isolated fraction, height, wall mass, front arrival)
python sweep.py --weights ../runs/my-run/weights.pt --output ../runs/bench-my-run --only L3_60hz,L5_60hz,L6_60hz
# 10 s energy / thrashing benchmark, with and without a Jacobi finish
python energy_bench.py --weights ../runs/my-run/weights.pt --ks 3,5,10 --jacobi 0,1
# PTX engine: correctness against PyTorch, then timing
cd ../engine
python check.py --weights ../runs/my-run/weights.pt --hz 60 --iterations 6
python bench_engine.py --weights ../runs/my-run/weights.pt --hz 60 --iterations 3,5,6,10 --reference ""
```

**Viewers:**

- `bash viewer3d/start.sh`, then open http://localhost:8796 (WSL venv; needs `websockets`).
- `bash pool3d/start.sh`, then open http://localhost:8797.
- WebGPU demo: run `python webgpu/export.py` to export a checkpoint to `webgpu/weights/`. Then start
  `python -m http.server 8795 --bind 127.0.0.1` in `webgpu/` and open `index.html`. Add `?bench=1` to run the
  browser benchmark.

**Paper:**

1. `python docs/scripts/extract_results.py` rebuilds `results/`. It needs `runs/`.
2. `python docs/scripts/make_figures.py` rebuilds the figures and tables (standard library only).
3. Preview with `python -m http.server 8811 --bind 127.0.0.1` from the repository root, then open
   http://127.0.0.1:8811/docs/.

## Hardware

- **Inference and all timings:** a laptop with an NVIDIA RTX Spark N1X (Blackwell, sm_121, 6,144 CUDA cores), running
  Windows 11 on ARM64.
  - Software: WSL Ubuntu 24.04 (aarch64), PyTorch 2.14.1+cu130, NVRTC 13.0 and cuda-bindings 13.4.4.
  - WebGPU: Chrome 156 (Dawn) and wgpu-py 0.33.0 on Vulkan.
  - The GPU is shared with the desktop, so the tables mark timings as *shared GPU*.
- **Training:** rented RTX 5090 boxes on Vast.ai at about $0.47 to $0.48 per hour, with PyTorch 2.11.0+cu128 and
  two jobs per box. The spend recorded at extraction was $6.58 (`results/fleet_summary.json`), against a hard cap of $48.

## Acknowledgements

This project builds on **NeDO**. The design, the training recipe and the released code are the template for this
work; errors in the port are ours.

> [1] Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen. *Neural Deformable Optimizer.* 2026.
> https://zhoujingyu.com/nedo.pdf · project page https://zhoujingyu.com/nedo/

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title  = {{Neural Deformable Optimizer}},
  year   = {2026},
  url    = {https://zhoujingyu.com/nedo.pdf}
}
```

Two language models reviewed the working notes and code through the T3 Code desktop app: **Gemini 4 Neon** (Google,
Antigravity provider, high thinking) and **GPT-6.3 Astra** (OpenAI, Codex, high reasoning). They found several real
bugs, listed in the paper's acknowledgements, and their replies are archived verbatim in `review/`. Every suggestion
was checked against code or data before it was used. The code was written with **Claude Code** (Anthropic, Claude Opus 5.5 and its subagents) under human direction.

Other references, all in the paper:

- Position Based Fluids (Macklin and Müller 2013) and FleX (Macklin et al. 2014);
- the optimization integrator (Gast et al. 2015);
- the Wendland kernel (1995) and Dehnen and Aly (2012);
- L-BFGS (Liu and Nocedal 1989), XSPH (Monaghan 1989), DFSPH (Bender and Koschier 2015) and IISPH (Ihmsen et al. 2014);
- Muon (Jordan et al. 2024).

## Licence

MIT, see [`LICENSE`](LICENSE). This covers the code, the docs and the exported WebGPU weights in `webgpu/weights/`.
Portions of `sim/` are adapted from NeDO under the Apache License 2.0; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for these and the runtime dependencies.
