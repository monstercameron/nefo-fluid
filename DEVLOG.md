# NeFO-Fluid dev log

> **How to read this log.** This is the raw, append-only research diary, kept in chronological order and never
> rewritten. Later entries correct earlier ones: one example is the retraction of the "jammed crystal" L-BFGS
> reference on 2026-12-14. Read a claim together with what follows it. Numbers are as measured at the time; many are
> single-seed and come from a shared laptop GPU. "Astra" and "Gemini" are the LLM peer reviewers (GPT-6.3 Astra and
> Gemini 4 Neon); their verbatim replies are in `review/`. "Batch N" refers to the fleet training batches.
>
> For the consolidated, checked account, read the paper in [`docs/index.html`](docs/index.html), the reproducible
> tables in [`BENCHMARKS.md`](BENCHMARKS.md), and the curated data in [`results/`](results/). The engine logs are
> [`engine/ENGINE_LOG.md`](engine/ENGINE_LOG.md) and [`webgpu/WEBGPU_LOG.md`](webgpu/WEBGPU_LOG.md).

NeDO's learned optimizer (Zhou, Zhou, Cao, Macklin, Chen 2026) applied to a 2D particle fluid.
Paper code: `<nedo checkout>` (cloned 2026-12-13, commit `8124a20`).

## 2026-12-13

### Context: what NeDO is (from reading the paper page and code)
- Implicit Euler time step = minimize an energy (incremental potential). NeDO keeps the physics exact and
  learns only the *update rule* of the iterative solver.
- Network input per node: current gradient, previous gradient, previous update (3 x dim numbers),
  scale-normalized and soft-clipped. It never sees positions, geometry or material constants, which is
  why it generalizes to energies it never trained on.
- ~110K params: MLP encoder -> 1 mean-aggregation message-passing block (width 96) -> per-node
  direction head (tanh) + per-episode log step-size controller (multiplicative, in [-3, 1] per iteration).
- Training: loss = energy after one learned update; no data; no unrolling; pool of episodes advanced on the
  network's own output; horizon curriculum; contact stiffness ramp; random materials; Muon optimizer;
  a custom backward that normalizes each episode's gradient to unit norm.
- Safety: Divide-and-Truncate clips moves so nothing intersects; step scale capped to that radius.

### Design decisions for the fluid version
- **Particles, not a grid.** Grid pressure solves are quadratic and already well served by multigrid PCG.
  A particle fluid as an incremental potential is nonlinear and stiff, which is where NeDO wins.
- **Energy** (`sim/fluid.py`): inertia `1/(2dt^2)|x - x~|^2` (gravity folded into x~) +
  one-sided incompressibility `k/2 max(rho/rho0 - 1, 0)^2` (2D poly6 kernel, h = 2.2 spacing) +
  soft walls. Unit particle mass.
  `k = stiffness_ratio * spacing^2 / dt^2` so the ratio of density to inertia Hessian is a scale-free knob.
- **Box clamp** after every update = the analogue of Divide-and-Truncate (geometric safeguard).
- **Neighbor list** built at the first guess of each step (search radius h + spacing), refreshed whenever a
  particle drifts more than half the margin. Step size capped at one spacing per iteration.
- **Network** (`sim/optimizer.py`): straight port to 2D (6 input features instead of 9), episodes packed into
  one graph with per-episode step scales.
- **Baselines** (`sim/solver.py`): Jacobi (Gauss-Newton-diagonal preconditioned gradient descent, same
  energy), L-BFGS with strong-Wolfe line search (same energy), and Position Based Fluids
  (Macklin & Mueller 2013, its own hard-constraint model, compared on density error only).
- **Main risk to measure:** incompressibility is global (elliptic); a 1-hop network may remove local density
  error fast but stall on low-frequency error (a resting pool slowly compressing).

### Environment
- Windows Python is ARM64 without PyTorch, so everything runs in WSL Ubuntu 24.04 (aarch64) with the
  RTX Spark N1X GPU.
- Venv: `~/.venvs/nefo` in WSL (`python3-venv`, `python3-pip` installed with apt).
  PyTorch 2.14.1+cu130 (has `torch.optim.Muon`).
- Run from WSL: `cd <repo>/sim && ~/.venvs/nefo/bin/python train.py`

### Plan (owner, 2026-12-13)
1. Baseline: straight NeDO port, train, benchmark, three.js viewer.
2. Refine the algorithm and explore the space of network shapes: width/depth, kernel-weighted vs plain
   mean aggregation, a coarse multiscale graph level (the fix for low-frequency density error), features.
3. Once a design is locked in, optimize for the GPU: CUDA graphs / `torch.compile`, static shapes,
   cell-grid neighbor search instead of dense `cdist`, fewer host syncs.

### Log
- Wrote `sim/fluid.py`, `sim/optimizer.py`, `sim/solver.py`, `sim/train.py`, `sim/bench.py`.
- Smoke run 1 (400 steps): works, 77% of updates lower the energy by step 200, but only ~6 training
  steps/s: launch-bound (8 episodes x separate autograd energy calls, many host syncs).
- Fix: one packed energy evaluation for all episodes (`NodeFields` + `packed_energy`; the single-episode
  `energy()` now calls the packed one so there is one energy implementation), batched drift check,
  GPU-side training stats. Smoke run 2 started.
- Smoke run 2: ~22 steps/s (3.5x faster); mean energy decrease per update 16% by step 400.
- **Baseline training started** (30k steps): `runs/baseline/` (log `runs/baseline.log`). Step 1800: 95% of
  updates lower the energy, mean decrease 22% per update. ~17-23 steps/s.
- Bench pipeline checked with an untrained network (`runs/debug/`, scratch). Jacobi (same energy) is only
  stable for relaxation alpha <= 0.2; at 10 it/step it splashes chaotically (under-converged).
  Learned solver costs ~30 ms/iteration in this unoptimized Python version (Packed/NodeFields rebuilt
  every iteration, host syncs); Jacobi ~17 ms, PBF ~4 ms. Wall-time comparisons wait for the GPU pass.
- Viewer (`viewer/`, three.js 0.170 from jsDelivr): 2x2 panels, playback/scrub, density-error chart,
  convergence chart (iterations or wall time). Serve with `py -3 -m http.server 8791 --bind 127.0.0.1`
  from `viewer/`. `bench.py` writes `viewer/data/<scene>/` and `viewer/data/index.json`.
- Owner asked for video clips of every new model: `sim/render_clip.py` renders the exported rollouts to
  `clips/<model>.mp4` (PIL + imageio-ffmpeg in the WSL venv).
- Exploration options added (owner: "refine the algorithm and explore the graph of shapes"):
  `--weighted` (SPH-kernel-weighted neighbour averaging), `--depth`, `--width`,
  `--levels 4,16` (coarse grid levels: pool nodes into cells of 4 / 16 spacings, message passing between
  neighbouring cells, add back; zero-initialized so training starts as the baseline), `--coarse-rounds`.
  Sizes: baseline 113K params (matches NeDO's ~110K); weighted+2 levels+depth 2 = 551K.
- Runs in parallel on the GPU (20 WSL cores, GPU ~80% busy with one run):
  - `v1 baseline`: straight port (mean aggregation, width 96, depth 1). `runs/baseline/`
  - `v2 weighted`: + kernel-weighted aggregation. `runs/v2-weighted/`
  - `v3 multiscale`: weighted + levels 4,16 (1 coarse round each). `runs/v3-multiscale/`
- Preview pipeline: `bench.py --quick` (learned10, jacobi10, pbf10, no convergence study) then
  `render_clip.py` -> `clips/<model>.mp4`. First preview: baseline at 5k steps.
- Profiling one learned iteration (`runs/debug/profile_iter.py`): ~106 ms with 3 trainings sharing the GPU,
  77% in `cudaStreamSynchronize`. Removed the avoidable syncs (`repeat_interleave(output_size=...)`,
  cached per-episode `NodeFields`): syncs 16 -> 4 per iteration, but time unchanged because the GPU is
  time-sliced between 4 processes. Real GPU pass deferred until the design is locked.
- Rollouts no longer abort on divergence: the last healthy frame is held and `diverged_at` is recorded
  (shown in clips and viewer). First preview (baseline @5k steps): learned10 diverges at t = 0.65 s in the
  dam break (it had only trained horizons <= 8 steps at stiffness scale ~0.5).
- Second opinions (owner request): Gemini 4 Neon (High) via T3 Code's Antigravity provider.
  Direct `agentapi` calls need Antigravity's CSRF token (only present in its own terminals), so we use
  T3 Code instead: project `nefo-fluid` (id redacted, also tracks `<nedo checkout>`),
  `t3 thread start --provider antigravity --model gemini-4-neon --option thought_level=high --wait`.
  Prompts: `review/opinion-prompt.md` (the problem), `review/code-review-prompt.md` (models + training).
  Replies: `review/gemini-opinion.md`, `review/gemini-review.md`.
  (`review/ask-gemini.ps1` is the fallback for running from an Antigravity terminal.)

### Gemini 4 Neon review round 1 (`review/gemini-opinion.md`, `review/gemini-review.md`)
Verified against the code and accepted:
- **Stale neighbours in the training loss** (real): a step could move a particle ~1.4 spacings but the list was
  valid for 0.5; colliding particles got no density penalty, so the network was rewarded for big jumps.
  This explains the v1 clip: the block "explodes" into spray by t = 0.2 s and still reads 0.03% density error.
- **Step cap inside the differentiable path** (`torch.minimum` on log scale) zeroed the controller's gradient.
- **Message passing over the padded list** (r < h + margin): ~2x the real neighbourhood; confounded v1 vs v2.
- **poly6 pairing/clumping** (gradient -> 0 as r -> 0); PBF baseline also used the poly6 gradient (it blew up
  at t = 0.16 s in the 5k preview).
- Broken episodes accepted before the check; zero-init coarse output layer given to Muon; no horizon caps;
  only dam-break scenes; no LR warmup; linear stiffness ramp; gradient not divided by batch.
- Opinion: augmented Lagrangian pressure, wall density compensation, viscosity, interior/p99 + slump metrics,
  stronger baselines (nonlinear CG, Nesterov Jacobi, DFSPH/IISPH), 4x-size zero-shot test.
Deferred: bilinear P2G/G2P coarse transfer, hybrid coarse Poisson solve, analytic energy+grad kernel,
CSR aggregation, cell-grid neighbour search, CUDA graphs (GPU pass).

### v4 (all of the above applied)
- `fluid.py` rewritten: Wendland C2 (h = 2.6 s), wall fill (8th-order polynomial fit of the kernel mass
  beyond a wall), augmented-Lagrangian pressure lambda <- max(0, lambda + kC) per step, viscosity
  nu/(2dt^2) sum w_ij |dx_i - dx_j|^2 (w frozen at step start), search margin 2 s, refresh at 0.5 s drift,
  MAX_MOVE 0.25 s per iteration, NeDO adaptive initial guess. Scenes are lists of blocks.
- `solver.py`: per-particle move truncation (DAT analogue) applied to all solvers; stored log-scale clamp only;
  PBF uses the Wendland gradient + wall fill.
- `optimizer.py`: message graph filtered to r < h; post-smoothing fine block after coarse levels; cell keys
  clamped.
- `train.py`: scenes dam break / pool / slosh / drop / double dam with up to 2000 particles; viscosity on in
  50%, augmented Lagrangian on in 80%; horizon caps {128:3, 256:2, 512:2}; log-linear stiffness ramp;
  warmup 500; grad / batch; broken episodes reset before accept; zero-init layers in AdamW; atomic
  checkpoint writes (`weights.tmp` -> `weights.pt`, plus `weights_<step>.pt`).
- `bench.py`: p99 compression and mean height (slump vs `rest_mean_height`) per step; scenes dambreak, big,
  drop.
- v2/v3 runs stopped (confounded by the padded-graph bug). v1 baseline keeps training as the straight-port
  reference; its checkpoints are benchmarked with the v4 energy and solver.
- Owner: keep asking Gemini 4 Neon for optimization and algorithm advice as we go:
  `bash review/ask_gemini.sh <prompt> <reply> "<title>"`. Round 2 prompt: `review/v4-prompt.md`.

### Gemini round 2 (`review/gemini-v4-advice.md`), applied to the source before the v4 run started
- Cross-step augmented-Lagrangian pressure is an undamped integrator, unstable for every low-frequency mode
  with A = k kappa^2 dt^2 < 1 -> off by default (`augmented=False`, probability 0 in training).
- Wall-fill corners double-counted -> inclusion-exclusion `walls_fill`; Jacobi diagonal and PBF now include the
  wall-fill gradient (`walls_fill_gradient`).
- Viscosity scaled 1/dt^2 (dt-dependent) -> nu/(2 dt), nu a rate in 1/s, sampled 0.1-10.
- Hard truncation and box clamp zeroed the radial / wall gradients in the loss -> smooth saturation
  `limit*tanh(len/limit)`, loss on the unclamped move, MAX_MOVE 0.5 spacing (2(0.5+0.5) = margin 2).
- Next algorithmic step proposed: dense bilinear P2G/G2P V-cycle instead of cell pooling. GPU plan: cell-grid
  neighbours, fused analytic energy+grad kernel, sync removal, CSR/BF16 GNN, CUDA graphs (~10x training).
- v1 baseline stopped at step 17k; `runs/v1-15k/weights.pt` kept as the straight-port reference.
- The first v4 launch with nohup died with the WSL shell; it now runs as a tracked background job (`runs/v4`).

### GPT-6.3 Astra (Codex via T3 Code) second opinion (`review/astra-opinion.md`)
- Owner asked for a second advisor to explore the design space; it runs as a T3 thread (provider `codex`,
  model `gpt-6.3-astra`, `reasoningEffort=high`), since GPT models cannot be Claude subagents.
- **Verified:** wall fill (continuous kernel integral) disagrees with the discrete-lattice rest density: a
  perfect still pool starts at +2.46% compression on the floor row, +0.80% on row 2, +3.81% in the corner.
  The walls push the fluid up from frame 0. Fix: calibrate wall fill against the missing ghost-lattice sum.
- Gradient-normalized features cannot tell dt apart on a free-falling first step (the right move scales with
  dt^2); suggests feeding the Gauss-Newton-preconditioned step -D^-1 g / spacing and learning a correction.
- Other directions: symmetric pairwise scalar impulses (momentum-conserving output), removing jitter shocks
  (10% jitter stores large elastic energy), learned pressure warm start for DFSPH, a converged reference
  solve to separate model error from optimizer error.
- Anti-cheat checks: connectivity / isolated-interior fraction, occupied area, striped-block deformation,
  kinetic + potential + compression energy accounting, counterfactual tests (free fall, translation, rest,
  mirrored, two distant blocks).
- Ceiling: unlikely to beat tuned DFSPH/multigrid per iteration; the plausible win is amortized prediction.

### v4 @ 5k steps (`clips/v4-5k.mp4`, `runs/v4-5k/`), dam break 1800 particles, 2 s, 10 it/step
| method | mean height t=0 / 0.1 / 0.5 / 1 / 2 s (m) | peak max compression | ms/step (shared GPU) |
|---|---|---|---|
| learned | 0.40 / 0.30 / 2.03 / 8.02 / 19.57 | 0.35 | 425 |
| Jacobi (alpha 0.1, the only stable one) | 0.40 / 0.35 / 0.22 / 0.17 / 0.20 | 0.17 | 458 |
| PBF | 0.40 / 0.40 / 0.38 / 0.27 / 0.22 | 0.04 | 344 |
- Learned: no explosion at t=0 any more, but the block puffs up instead of falling (t=0.2 s), then the fluid
  rushes to the right wall and climbs it: the mean height grows without bound (no ceiling). It is still
  winning the energy by leaving the fluid, while density error reads ~0.005%. The 5k checkpoint was trained
  at stiffness scale 0.2 only.
- Jacobi also ends as spray by 1.8 s and PBF is gassy near the walls: the energy itself has a defect, and the
  +2.5% wall over-pressure Astra found is the prime suspect.
- Next (v5): lattice-calibrated wall fill, an anti-cheat test (mean height, isolated-interior fraction),
  then retrain.

### v5 (started 2026-12-13 ~17:35)
- Wall fill recalibrated against the discrete lattice (ghost rows at -(k+1/2) s; fit in spacing units, one
  polynomial for all scenes). Still pool now: floor rows +0.004 / -0.001 / +0.007%, corner +0.003%,
  max over all particles +0.014% (was +2.46% floor, +3.81% corner).
- Training jitter 0.1 -> uniform(0, 0.05) spacing (Astra: jitter stores elastic energy that explodes).
- Bench: `isolated_fraction` per frame (share of particles with < 2 neighbours within 1.5 s) and
  `isolated_last_second` in the summary; with `mean_height` this is the anti-cheat check.
- v4 stopped at ~15.6k (trained on the over-pressured walls). `runs/v4-15k` benched on the v5 energy.
- Running: `runs/v5` (baseline shape, width 96) and `runs/v5-ms` (weighted, levels 4,16, 1 coarse round).

### v4 @ 15k (`clips/v4-15k.mp4`), benched on the v5 lattice-matched walls, dam break, 10 it/step
| method | isolated (last s) | peak max compression | final mean height | ms/step (4 jobs on GPU) |
|---|---|---|---|---|
| learned | 6.3% | 3.6% | 0.57 m | 467 |
| Jacobi | 20.4% | 9.7% | 0.19 m | 740 |
| PBF | 1.1% | 0.5% | 0.36 m | 487 |
- First learned model that collapses as a coherent mound (no spray at t < 0.6 s). Remaining defect: the
  surge climbs the right wall as a column and stays there (1.2-2 s). Jacobi turns to spray; PBF at 10 it
  is too stiff (barely collapses in 2 s).
- Speedup (iterations / ms to equal energy gap) not measured yet: `runs/debug/speedup.py` was stopped to
  free the GPU; rerun when the v5 runs pass 5k.

### Performance ideas from both peers (`review/gemini-ideas.md`, `review/astra-ideas.md`)
Owner asked for more speed at "somewhat accurate". Both peers independently ranked the same cheap,
inference-only ideas first: adaptive iteration count, an extrapolated initial guess / warm start, larger time
steps (Astra: keep the physical stiffness k = ratio s^2/dt^2 when changing dt, or the gain is just softer
physics), and a learned opening with a classical finish (2 learned + 3 Jacobi). Medium effort: distill 10
iterations into 2 (both), run the network once per step as a preconditioner (Gemini), reuse the graph trunk
for several iterations (Astra), compress messages to 8-16 channels before aggregation (Astra), slim/FFN-free
student (Gemini), grid-only network (Gemini), batched scenes for throughput (Gemini), spatially selective
solving (Astra). Gemini's stacked estimate ~20-30x beyond the GPU pass; Astra targets 200-500 network calls
per simulated second instead of 2000. New metric from Astra: particle mass stuck high on the right wall after
the surge recedes (`right_wall_mass_after_1s`).
- `sim/sweep.py`: inference-only sweep of 9 configs (L10/L5/L3, extrapolation beta 0.8, 2L+3J hybrid,
  200 vs 120 Hz with physical stiffness kept). Training is paused (SIGSTOP) during the sweep for clean timing.

## North star (owner, 2026-12-13): real-time fluid simulation for video games
Every experiment is judged in game terms:
- **Frame budget:** a few ms of fluid per 60 fps frame, i.e. <= ~120-240 ms per simulated second.
- **Predictable cost:** a fixed cost every frame.
- **Never diverge.**
- **Visual plausibility only:** no spray, no wall sticking, bounded compression.
- **Large time steps:** 1/60 s with few substeps.
- **Scale:** 10K-100K+ particles on one GPU.
The baseline to beat is game-grade GPU PBF (FleX-style, few iterations), not converged accuracy.
Today: learned-10 at 200 Hz costs ~57,000 ms per simulated second for 1,800 particles (unoptimized Python):
~250-500x away from the budget before scaling up.

### Sweep on v5 @ 10k (first 5 configs, dam break, 2 s, exclusive GPU)
| config | ms / sim s | isolated | p99 comp | peak comp | final mean h | diverged |
|---|---|---|---|---|---|---|
| L10 200 Hz | 57,455 | 2.4% | 0.3% | 1.1% | 0.46 | - |
| L5 200 Hz | 27,143 | 5.4% | 0.2% | 4.3% | 4.21 (escapes) | - |
| L5 + extrapolation | 44,786 | 42% | - | 13% | 1.83 | 0.34 s |
| L3 + extrapolation | 23,270 | 4.9% | 70% | 81% | 0.62 | 0.11 s |
| 2L+3J + extrapolation | 42,553 | 12% | 74% | 90% | 0.61 | 0.21 s |
- Velocity extrapolation (beta 0.8) diverges in every config: it extrapolates impact impulses (Astra's risk).
- Fewer learned iterations at this checkpoint let the fluid escape upward (L5).
| L10 120 Hz | 31,922 | 2.4% | 0.2% | 0.8% | 0.50 | - |
| L5 + extrapolation 120 Hz | 24,334 | 49% | - | 81% | 2.90 | 0.63 s |
| L3 + extrapolation 120 Hz | 7,801 | 6.6% | 49% | 63% | 0.70 | 0.18 s |
| 2L+3J + extrapolation 120 Hz | 16,790 | 33% | 54% | 81% | 0.89 | 0.36 s |
- 120 Hz with 10 learned iterations is as clean as 200 Hz for 0.56x the cost: larger steps pay off.
- Clips `clips/sweep-v5-10k-{200,120}hz.mp4`: the L10 runs collapse far too slowly (the front never
  reaches the far wall in 2 s) and fluid piles up the LEFT wall. `right_wall_mass` misses this; needs a
  both-walls version. `sim/reference.py` (converged L-BFGS, 60 it/step, 120 Hz) is running to tell
  whether the energy itself sticks to walls or the model does.
- Owner asked the peers about octrees/quadtrees and clustering (`review/tree-prompt.md` ->
  `review/gemini-trees.md`, `review/astra-trees.md`).

### Octrees / clustering (both peers; `review/gemini-trees.md`, `review/astra-trees.md`)
Both peers agree on the following.
- **Do:** Morton (Z-order) sort one shared spatial index. Use it for neighbours, storage, coarse levels
  (key >> 2 per level) and clusters. Gemini estimates 1.5-3x memory speed; Astra 1.1-1.5x over an unsorted
  grid. It also removes the O(N^2) cdist (40 GB at 100K particles).
- **Do not:** K-means (iterative, unbalanced); connected components as nodes (the whole pool becomes one
  node); rigid settled interiors (false solidification); pointer-tree neighbour traversal (uniform h favours
  flat grid scans); Barnes-Hut/FMM (compact kernel; pressure is a coupled boundary-value problem, not
  long-range pair forces).
- **Defer:** particle merging/splitting (LOD). It breaks unit mass and the wall calibration, pops at
  interfaces, and gives a variable particle count.
- **Clusters (strongest bet):** run the network on 4-16-particle clusters, keep every physical particle.
  Gemini: fixed Morton chunks + a pointwise head, 5-10x network speed. Astra: an affine field per cluster,
  dx_i = t + A (x_i - c) + local_i, fed gradient means AND first moments (opposing compression gradients
  cancel otherwise).
- **Cheapest first test (Astra):** project existing L10 updates onto constant vs affine cluster fields
  (2s and 4s cells) and measure how much energy decrease survives, with no training.
- **Sparse block quadtree pyramid** (8x8 tiles, Morton parents): only worth it below ~25% occupancy; loses
  to a dense pyramid in a compact 2D tank, may win in big 3D game worlds.
- Astra: `Level.build` already skips empty cells, so an octree alone saves nothing there.
- Astra on 120 Hz: "a faster solver that freezes the water is not a win". Front arrival and both-wall
  sticking must gate every speedup.

### Converged reference (`sim/reference.py`, L-BFGS 60 it/step, 120 Hz) - key finding
- From the bench's perfect square lattice (jitter 0) the exactly solved v5 energy does **not move**: the block
  stands for 1.5 s (mean height 0.399 throughout, peak compression 0.014%). Clip `clips/reference-lbfgs-120hz.mp4`.
- Hypothesis: a one-sided density energy on a perfect lattice has shear stiffness (the discrete density sum
  is anisotropic), so the lattice is a jammed crystal. With exact rest density from the lattice-matched walls
  there is no pressure push to break it. The learned solvers collapsed it only through their own inexact
  noise (hence slow, odd, wall-hugging collapses). PBF in v4-15k also barely moved.
- Test running: the same reference with a 5% jittered start (`runs/reference-120hz-j05`).
- **Confirmed** (`clips/reference-lbfgs-120hz-jitter.mp4`): the same converged solve from a 5% jittered start
  collapses like a dam break: front ~1.25 m at 0.6 s, 0.16% isolated, mean height 0.40 -> 0.15 m, peak
  compression 10% (transient banding at 0.25 s). The energy is fine; the perfect lattice was the problem.
- Bench scenes now start jittered (5%, fixed generator seed 0 so every method gets the same start). Sweep
  round 2 (`runs/debug/sweep2.sh`) on v5 @ 20k and v5-ms @ 10k: L10 at 200/120/60 Hz, L5/L3 and 2L+3J at
  120 Hz, L5 at 60 Hz (60 Hz is outside training: dt <= 1/100 and stiffness ratio 33k > 1e4). Extrapolation
  dropped. The wall metric now covers both walls.

### Sweep round 2 (jittered start; exclusive GPU; dam break 2 s). Reference (exact): front ~0.65 s, iso 0.2%, h 0.15 @0.6 s
| run / config | ms per sim s | isolated | peak comp | final mean h | wall mass | front (s) |
|---|---|---|---|---|---|---|
| v5 20k L10 200 Hz | 59,686 | 18.5% | 20% | 1.20 | 21.5% | 0.54 |
| v5 20k L10 120 Hz | 34,280 | 12.1% | 18% | 0.99 | 15.2% | 0.70 |
| v5 20k L10 60 Hz | 20,900 | 6.8% | 4.5% | 0.32 | 3.9% | 0.97 |
| v5 20k L5 60 Hz | 12,692 | 15.2% | 7.8% | 0.21 | 1.4% | 1.33 |
| v5 20k L3 / 2L+3J 120 Hz | 12,504 / 27,299 | 64% / 59% | 23% / 67% | - | - | - |
| **v5-ms 10k L10 200 Hz** | 138,804 | 6.8% | 4.3% | 0.20 | 2.1% | 0.42 |
| v5-ms 10k L10 120 Hz | 80,432 | 5.6% | 4.3% | 0.22 | 2.4% | 0.48 |
| v5-ms 10k L5 120 Hz | 42,418 | 9.8% | 9.5% | 0.26 | 5.4% | 0.70 |
| v5-ms 10k L10 60 Hz | 42,160 | 8.7% | 4.3% | 0.28 | 6.4% | 0.82 |
| v5-ms 10k L5 60 Hz | 25,976 | 16.4% | 14% | 0.82 | 11.7% | 1.15 |
| v5-ms 10k L3 / 2L+3J 120 Hz | 25,678 / 33,895 | 59% / 70% | - | 3.97 / 2.76 | - | - |
- **Multiscale wins on quality.** v5-ms L10 at 200 Hz is the first learned rollout that looks like a dam break:
  collapse, surge, run-up splash on the right wall at ~1 s, return wave by 2 s. Baseline v5 at 20k still
  escapes upward (mean height 1.2 m) and sprays. Multiscale is ~2.3x costlier per iteration (unoptimized).
- 60 Hz (zero-shot, outside training) holds with 10 iterations (v5-ms: 8.7% isolated, bounded compression);
  5 iterations at 60 Hz degrades to spray. 3 learned or 2L+3J breaks everywhere.
- The Jacobi finish (alpha 0.1) hurts: it is far too weak and corrupts the next step.
- Decision: multiscale is the shape to keep. Next: train for the game regime, i.e. dt sampled around
  1/120-1/60 with the physical stiffness range extended, and fixed small budgets (3-5) dominating.
- v5 baseline stopped at ~23k (loses to multiscale). `train.py` gains `--init` (fine-tune; skips the stiffness
  ramp), `--hz` (time-step range) and `--budgets`; stiffness is now sampled as a physical stiffness (ratio at
  200 Hz, scaled by (200 dt)^2) so a change of dt keeps the same fluid. Note: this also changes the default
  run's sampling compared with v5.
- **v6-game** running: v5-ms @ 10k fine-tuned at 60-200 Hz with budgets 3/5/8, 15k steps (`runs/v6-game`).
  v5-ms continues to 30k as the 100-400 Hz reference.
- Owner: "work on a PTX inference engine so we get as much perf as possible". A subagent (Claude Opus)
  is building `engine/`: hand-written CUDA kernels compiled to PTX for one full inference time step of the
  locked multiscale architecture (weighted, levels 4,16, 1 coarse round, width 96). Plan: cell-grid
  neighbours with Morton ordering, fused analytic energy gradient, fused CSR GNN aggregation in BF16,
  coarse levels from Morton shifts, zero syncs, CUDA graph per step. It must match the PyTorch reference
  (`engine/check.py`), benchmark at 1.8K-100K particles (`engine/bench_engine.py`) and log to
  `engine/ENGINE_LOG.md`.

### v6-game @ 5k (`clips/v6-game-5k-{60,120}hz.mp4`); timings unreliable (engine subagent shares the GPU)
| config | isolated | peak comp | final mean h | wall mass | front |
|---|---|---|---|---|---|
| L3 60 Hz | 56.8% | 19% | 1.48 | 5.5% | 0.57 |
| L5 60 Hz | 44.5% | 13% | 1.13 | 7.0% | 0.50 |
| L8 60 Hz | 31.4% | 9.1% | 0.72 | 7.1% | 0.47 |
| L10 60 Hz | 31.5% | 11.9% | 0.66 | 8.5% | 0.43 |
| L5 120 Hz | 31.2% | 4.8% | 0.79 | 14.8% | 0.40 |
- Regression vs the v5-ms 10k starting point (L10 60 Hz: 8.7% isolated, h 0.28): the fine-tune relearned the
  spray / lift cheat. Suspects: full LR 3e-4 after warmup (too high for a fine-tune), ~11x stiffer per-step
  problems at 60 Hz with physical stiffness, horizon curriculum restarted at 1. Plan: test at 10k (longer
  horizons on); if not recovered, restart with LR 3e-5 and a 120 -> 60 Hz curriculum.
- v6-game (LR 3e-4) stopped at ~6k and kept as `runs/v6-game-lr3e-4`. Restarted as `runs/v6-game` with
  `--lr 3e-5` (same init, 60-200 Hz, budgets 3/5/8, 15k steps). The init path is unchanged, so the engine
  subagent's pause pattern still matches.

## Cloud fleet: Vast.ai RTX 5090s (owner-approved 2026-12-14, hard stop $50 of $55.14 credit)
- Owner: "use the remaining credits to train these models on 5090s concurrently", then "kill the runs on the
  laptop, only do inference on the laptop" and "widen the experiments and research". All training now runs on
  rented boxes; the N1X laptop does inference only (benchmarks, clips, the PTX engine). Earlier notes
  also record an N1X thermal kill. Local v5-ms stopped at ~21k (`runs/v5-ms/weights_020000.pt` kept),
  local v6-game (LR 3e-5) stopped at once.
- Service and credentials: Vast.ai via the vastai CLI (API key in the CLI config, never in the repo). Account is
  credit-only. A dedicated SSH key lives in WSL `/root/.ssh` (it stays on this machine) and is registered on Vast.
- `fleet/` (WSL bash):
  - `common.sh`
  - `endpoints.sh`
  - `rent.sh <total>`: tops up to N boxes, fills free labels `nefo-fleet-k`
  - `package.sh`: `nefo-code.tgz` = sim/*.py + remote/*.sh + init checkpoints
  - `remote/bootstrap.sh`: upgrades torch when the image cannot drive sm_120
  - `remote/run_job.sh`: `.DONE`/`.FAILED` markers
  - `setup.sh`
  - `assign.sh`
  - `pull.sh`: rsync to `runs/fleet/`
  - `destroy.sh <label>|--all`: our labels only, one numeric id at a time
  - `peek.sh`
  - `controller2.sh`: queue controller
- Controller2, every 60 s:
  - hard stop at spend >= $48 (credit delta vs `fleet/credit_start.txt` = $55.1376), then final pull and
    destroy all;
  - sets up new boxes;
  - keeps 2 jobs per box from `fleet/queue.txt`;
  - replaces boxes stuck loading for 20 min or failing setup twice;
  - tops the fleet back up to 4 while work remains;
  - destroys idle boxes when the queue is empty;
  - pulls every 10 min.
  Status in `fleet/status.txt`, events in `fleet/fleet.log`.
- Pitfalls hit:
  - `pytorch/pytorch:latest` on Vast is torch 2.2.1 (no sm_120, no Muon): bootstrap upgrades to torch
    2.11+cu128 (~minutes). Its first version quit early under `set -e`.
  - The vastai.exe call inside a `while read` loop ate the offer list (needs `< /dev/null`).
  - One host dropped every scp (bad network) and one sat in "loading" for 20 min: both replaced.
  - `pkill -f` patterns also match the bash that runs them: always run them from a script file.
- **Speed:** one RTX 5090 box runs two multiscale training jobs at ~48-53 steps/s EACH, vs ~3-4 steps/s
  on the N1X while shared (~13-17x per run). The first one, `v7-scale` (15k steps, up to 8,000
  particles), finished in 4.7 min.
- Batch 2 queue (21 jobs, `fleet/queue.txt`):
  - carried-over game fine-tunes;
  - fine-tunes from v5-ms 20k (60-200 Hz and 30-120 Hz);
  - architecture at game dt from scratch: width 32/48, depth 2, 2 coarse rounds, levels 8,32, unweighted,
    flat;
  - regime: budgets 1/2/3, 30-60 Hz, horizons to 1024 with 60k steps, LR 1e-3/1e-4;
  - scale: 4k, and 16k particles with 3 levels;
  - 2 extra seeds of the main game config.
  `train.py` gained `--seed` and `--horizons-max`.

### PTX inference engine (subagent, `engine/`, details in `engine/ENGINE_LOG.md`)
- Hand-written CUDA kernels, NVRTC -> PTX for sm_121, driven via cuda-bindings; nothing installed.
  The whole K-iteration step is one CUDA graph with zero host syncs:
  - counting-sort cell grid with exact r < h neighbours every iteration;
  - fused analytic gradient;
  - GNN on tensor cores (fp16 activations, fp32 accumulation), coarse levels included;
  - controller and update.
  Loads any checkpoint of the locked shape.
- `engine/check.py` PASS (game config 60 Hz K=5 and the default): gradient rel err <= 5e-5, GNN <= 1.2e-3,
  update <= 8e-5 spacing; 60-step rollouts diverge from the reference no faster than the reference diverges
  from itself (1e-6-spacing perturbed twin); isolated 7.6% ref vs 8.7% engine at 60 Hz K=5.
- **Speed**, ms per 60 Hz frame (subagent-measured; the N1X desktop load adds up to ~2x noise):

  | particles | K=3 | K=5 | K=10 |
  |---|---|---|---|
  | 1.8K | 0.58 | 0.92 | 1.75 |
  | 10K | 1.61 | 2.52 | 5.31 |
  | 50K | 8.7 | 13.8 | 19.1 |
  | 100K | 15.0 | 23.1 | 40.7 |

  Per iteration it is 94-337x faster than the PyTorch reference (1.8K: 0.167 vs 56 ms).
  **10K particles at 60 Hz, K=5 fits the real-time budget (~2.5 ms/frame).** 100K does not yet.
- Bottleneck: from 10K up, the two fine GNN blocks (`block_fine`, `post_block`) take ~70% of the time
  (neighbour rows from L2, MLP at ~half tensor peak); launch latency dominates at 1.8K.
- Next (subagent estimates): neighbour rows in shared memory per tile (-30-35% at 100K), 32-row warp tiles
  with weights in shared memory (-15%), a persistent kernel for small scenes (1.8K: 0.17 -> ~0.1 ms/iter).

### First fleet models at 60 Hz (laptop inference, `clips/fleet-*-60hz.mp4`). Exact reference: iso 0.2%, h ~0.15
| run | K | isolated | peak comp | final h | wall | front |
|---|---|---|---|---|---|---|
| v7-60hz-3lvl (15k ckpt, levels 4,16,64, 60-120 Hz, 8K particles) | 3 | 22.9% | 7.9% | 0.23 | 1.9% | 0.83 |
| | 5 | **14.0%** | 4.3% | **0.17** | 3.0% | 0.65 |
| | 10 | 9.6% | 4.3% | 0.18 | 4.8% | 0.53 |
| v7-scale (fine-tune of v5-ms 10k, 8K particles) | 3 | 48.6% | 8.0% | 0.88 | 3.7% | 0.70 |
| | 5 | 25.4% | 4.3% | 0.30 | 2.9% | 0.57 |
| | 10 | 12.1% | 4.3% | 0.16 | 1.4% | 0.47 |
- v7-60hz-3lvl gives the best 5-iteration result at 60 Hz so far (v5-ms L5 60 Hz: 16.4% isolated,
  h 0.82). The mean height is right, but there is still much more spray than the exact solve.
- Fleet incident: the original `launch.sh 4` retry re-launched batch-1 jobs on box 4 at 01:16, re-running
  v7-scale / v7-60hz-3lvl into the same folders (wasted ~10 min of one box; same seed, so the result
  should match).

### Real-time scoreboard (owner, 2026-12-14: every update leads with frame time vs budget)
- Budget: a 60 Hz game frame is 16.7 ms in total; the fluid gets **4 ms per frame** (240 ms per simulated
  second; the stricter 2 ms is the stretch goal). "% of budget" = fluid ms per frame / 4 ms.
- Speed is from the PTX engine (`engine/bench_results.json`), not PyTorch. Quality is judged against the exact
  L-BFGS reference on the same scene and time step (isolated <= ~1-2%, same height and front).
- Fleet controller bug fixed 01:25Z: `cd ~/nefo && setsid nohup ... &` backgrounded the whole `&&` list,
  so the remote subshell held SSH open until the job ended. assign/launch blocked, the controller handed out
  one job at a time, and spend checks stalled for up to the length of a job. Now `cd ~/nefo || exit 1; setsid ...&`.
- Clips now always show the exact base solver (L-BFGS 60 it/step) in the first cell (cached in
  `runs/reference-cache/`).
- 01:25Z: the pre-controller `launch_many.sh 1 2` was still running and started batch-1 `v6-curriculum`
  (2-stage, chained) on box 2. That job is left running; the launcher was stopped so it cannot race the
  controller on the replacement box 1. Its other job, `v6-game-lr1e-5`, moved to `queue.txt`.

### WebGPU / Vulkan shader engine (owner, 2026-12-14: "next do a vulkan/webgpu shader inference engine for real time graphics")
- Background subagent building `webgpu/`:
  - WGSL compute port of the verified PTX engine;
  - a browser demo that draws particles straight from the GPU buffer, with frame time and % of the 4 ms budget;
  - a native headless path on Vulkan through wgpu-py;
  - check.py with the same tolerances and chaos-twin criterion as `engine/check.py` (f16 relaxations justified);
  - a benchmark at 1.8K-100K x K=3/5/10 next to the PTX numbers;
  - `webgpu/WEBGPU_LOG.md`.
  Inference only on the laptop.
- Owner: "also create the 3d webgpu scene with three.js and plug the model into the fluid sim ... so I can
  visualize and open it in the browser here". A background subagent is building `viewer3d/`:
  - three.js WebGPURenderer glass tank, with the 2D sim drawn as a thin 3D slab of instanced water spheres;
  - fed live over a WebSocket by `viewer3d/server.py` (port 8796), which steps the PTX engine;
  - HUD with step ms, % of the 4 ms budget and spray %;
  - controls for reset, scene, count, K, checkpoint and a poke;
  - an exact L-BFGS reference toggle.

### BUG: the "exact" L-BFGS reference never moved (found 2026-12-14 ~01:35Z)
- Symptom: the new reference cell at 60 Hz ended at mean height 0.399 (= the start) with 0% isolated.
- Cause: `solver.lbfgs_solve` wraps `torch.optim.LBFGS(lr=1, line_search_fn="strong_wolfe")`.
  - Its first trial step is `1/|g|_1` ~ 1e-6, but on this stiff energy a good step is ~1e-8 (directly measured:
    dE(t) is -1369 at t=1e-8 and +12182 at t=1e-7, while |g| = 4.3e5).
  - The strong-Wolfe zoom shrinks by >= 10% per try and gives up after 25 tries, returning t = 0.
  - Every iteration was a no-op, at 120 Hz too (re-tested: 0.0 max move over 60 iterations).
- **Retractions:**
  - "A perfect lattice is a jammed crystal under the one-sided energy; a converged L-BFGS solve does not move
    from it" is UNSUPPORTED: the solver was not moving anything.
  - All L-BFGS curves and "converged reference" numbers (`reference-120hz*`, bench L-BFGS rows) are invalid.
  - The jittered 120 Hz reference that "collapsed like a dam break" needs re-checking with the new solver.
    The jitter-0.05 benchmark start itself is kept.
- Fix: `sim/exact.py::exact_solve`, used by `sweep.reference_result` (cache files now `exact_*.npz`):
  - L-BFGS preconditioned by the Gauss-Newton diagonal;
  - Armijo backtracking;
  - runs until the energy stops decreasing (relative change < 1e-7 for 3 iterations), cap 200.
- viewer3d additions (owner):
  - a screen-space liquid surface shader (depth splats, bilateral smoothing, normals; refraction,
    Beer-Lambert thickness tint, Fresnel env reflection, specular, foam) as the default view;
  - runtime checkpoint browser with hot-swap (rescans `runs/` and `runs/fleet/`);
  - 2-4 tank side-by-side compare, one slot optionally the exact reference (`exact_solve`), with lockstep,
    shared reset and per-tank HUD.
- 01:43Z: the exact-reference cache job (`sim/ref_cache.py --hz 60,120,200`, cap 1000 iterations) runs on
  fleet box 1; new sim files pushed to all ready boxes (`fleet/push_code.sh`). Box 2 had been stuck at "setup"
  on a lock left from the old launcher; marked ready.

### Fleet batch results at 60 Hz (laptop inference, dambreak 1.8K, jitter 0.05; spray = isolated, last second)
| run | K=3 spray | K=5 spray | K=5 height | note |
|---|---|---|---|---|
| v7-60hz-3lvl (scratch, 60-120 Hz, 3 levels, 8K particles) | 20.9% | **14.5%** | 0.18 | leader |
| v6-game-cheap (fine-tune v5-ms 10k, budgets 2/3/5) | 23.6% | 18.1% | 0.21 | |
| v6-curriculum (100-200 Hz then 60-120 Hz) | 29.5% | 20.0% | 0.31 | |
| v6-game (fine-tune v5-ms 10k, budgets 3/5/8) | 32.7% | 21.6% | 0.22 | |
| v7-scale (fine-tune, 8K particles) | 49.6% | 25.3% | 0.31 | |
- Fine-tuning the 200 Hz model down to game rates loses to training at game rates from scratch.
  Cheaper training budgets help the fine-tune (budgets 2/3/5 beat 3/5/8).
- No exact-reference comparison yet: the corrected reference cache is still computing on fleet box 1.

### Peer data review #1 (2026-12-14 ~02:10Z; `review/data-review-prompt.md`, replies `review/gemini-data-review.md`, `review/astra-data-review.md`)
Astra inspected the code and the saved data itself. Verified items:
- **L-BFGS root cause, corrected:** `torch.optim.LBFGS(max_iter=1)` defaults `max_eval = 1*5//4 = 1`, and the
  strong-Wolfe call gets `max_ls = max_eval - current_evals = 0`. Every step was rejected. My "25 zoom tries"
  explanation was wrong. Fixed with `max_eval=26` in `solver.lbfgs_solve` (Astra: 60 Hz energy 2246 -> 504).
- **Train/eval wall mismatch (Astra, confirmed):** `train.random_scene` left `wall_ratio` at 1e3 for every dt,
  while `sweep.scene_at` scales it by (dt/dt0)^2. At 60 Hz the benchmark walls were 11x stiffer than in
  training. Fixed: `wall_ratio = 1e3 * (200 dt)^2` in training. All runs before batch 3 trained with soft
  walls at large dt.
- **Reference neighbour hole (both, confirmed):** `exact_solve` froze a +3-spacing pair list while correcting
  particles by > 1.5 spacings. It now rebuilds the list (and restarts L-BFGS) past 0.45 x margin; new cache
  `exact2_*`. The "5 spacings per step" I measured is the correction from the inertial guess, not particle speed
  (Astra).
- **Gemini's "stiffness double-scaled" suspicion: cleared.** `k = ratio * s^2/dt^2` with ratio ∝ dt^2 keeps the
  physical k constant. The density/inertia ratio rises 3,000 -> ~33,000 at 60 Hz, which is physical.
- **Metrics (Astra, from the saved v7 trajectories):**
  - The ~4.3% "peak compression floor" is frame 0 (jittered start). Excluding it: K3 4.75%, K5 2.80%, K10 0.88%.
  - The 5% jitter stores ~1.21 J/kg of density potential vs 3.91 J/kg gravitational: an artificial energy source.
  - Front arrival uses the single furthest particle. K5 front 0.65 s, but 5% of the mass only arrives at 1.08 s.
  - A settled column's mean height is ~0.10 m, so height 0.18 means little without a reference.
- **Scoreboard correction (Astra):** the PTX engine supports 2 levels only, so the 3-level leader cannot run on it
  yet. The 10K K=5 figure 2.52 ms was the best repeat; the median is 3.06 ms = **77% of budget**.
- **Shared recommendations:**
  - a trustworthy reference first;
  - matched one-variable controls with seeds;
  - more scenes and seeds;
  - a cheap classical finish;
  - loss on the clamped / terminal residual;
  - substepping (Astra's top pick: 2 x 120 Hz at K2-3 vs 60 Hz K5 at matched cost);
  - cohesion / two-sided pressure only as a last resort.
- **Actions:**
  - fixes pushed to the fleet;
  - the exact reference relaunched as `ref-exact2`;
  - `L2_120hz` sweep config added for the substep test;
  - batch 3 queued (11 matched runs, `fleet/queue.txt`).
  Deferred (code work): clamped/terminal-residual loss, learned warm start, a trained finish sweep, a coarse
  residual correction, 3-level support in the PTX engine.
- Substep test (leader v7-60hz-3lvl, laptop inference): 60 Hz K5 (5 it/frame) 14.5% spray, h 0.18;
  2 x 120 Hz K3 (6 it/frame) 11.9%, h 0.145; 2 x 120 Hz K2 (4 it/frame) 23.8%, h 0.42 (fails).
  The fair control is 60 Hz K6: config `L6_60hz` added.
- 60 Hz K6: **9.4% spray**, h 0.149, front 0.48. It beats 2 x 120 Hz K3 (11.9%) at the same 6 it/frame,
  and costs less (one neighbour build and finish step per frame instead of two). **Substepping rejected**: at
  matched iterations, more iterations per 60 Hz step wins. Spray vs K at 60 Hz: K3 20.9%, K5 14.5%, K6 9.4%,
  K10 9.3%. K6 is the knee.
- viewer3d: the exact-reference tank is now a PLAYBACK (owner: "make it a playback just for visual reference").
  - It loads `exact2_<scene>_60hz_*steps_every1_jitter<j>.npz` from `runs/reference-cache/` or
    `runs/fleet/reference-cache/` (recorded by `sim/ref_cache.py` on the fleet) and loops it.
  - Pokes are ignored; switching to or from it resets the tank.
  - Without a recording for that scene and particle count, it shows the start state and says so.
  - The live `exact_solve` path is gone from the viewer.
- viewer3d: speed "half real time" (sim rate 0.5).
  - The server saves its config (scene, count, speed, pause, lockstep, tanks) to `viewer3d/state.json` and
    restores it at startup.
  - Page options (view, foam/colour, depth layers, camera) persist in localStorage.
  - Checked in the browser: both survive a reload.
- Owner observation (02:3xZ): in the viewer the water gains energy after hitting the walls instead of settling.
  - v6-game K5 at t=228 s: 34% spray, mean height 0.505 m (settled ~0.10 m).
  - Again at t=9 s: mean height 1.08 m.
  - Energy-budget diagnostic `runs/debug/energy_diag.py` running: E = KE + g*y per step; eval vs training
    walls; K5 vs K10; still pool.
- Owner: "v6-game and K=10 really settles the balls".
  - The energy gain at K=5 vanishes at K=10, so it comes from **under-convergence**: the leftover residual of
    each step becomes velocity (v = (x_new - x)/dt). It is not the energy model.
  - Fix directions: a terminal-residual loss, a cheap classical finish, an adaptive K, or making K=5 converge
    like K=10.
  - Viewer K choices extended to 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 50.
- viewer3d redesign (owner: "the contrast of the scene and the design looks gross and unhelpful"):
  - light cool-grey studio, graphite tank frame;
  - white back panel ruled every 0.1 m, with a dashed rest level (fluid area / tank width);
  - deep-blue liquid; spray particles (< 2 neighbours within 1.5 spacings, sent per particle as compression
    -1 by the server) drawn as signal-orange drops apart from the liquid surface;
  - light panels in Archivo; labels in plain sentences ("54% of the 4 ms budget", "mean height 0.14 m
    (settled 0.10)"); orange marks over budget and spray > 2%.
- 3D drop scene (owner: "fake it in volumes or thin slices side by side or as a cross hatch and use shaders to
  make it look like a liquid, be creative"). A background agent is building `pool3d/` (port 8797):
  - S parallel 2D slices (default 8) across depth, each on the PTX engine, with lateral velocity blending
    between neighbouring slices;
  - an optional cross-hatch family along x;
  - 3D rigid objects (balls, boxes, logs) with buoyancy/drag that act as moving obstacles in every slice they
    cut;
  - every slice rendered through one screen-space liquid pass.
- WGSL engine (`webgpu/`, log in `webgpu/WEBGPU_LOG.md`):
  - It runs in Chrome (Dawn) and natively on Vulkan via wgpu-py. check.py passes for v5, v6-game and the
    3-level v7. Bulk metrics are now compared as ensemble means, because a single-run per-point check also
    fails a PTX rerun.
  - Speed: 2.5-5.5x slower than PTX on a busy GPU. At 10K K5 a step costs 11-15 ms, about 3-4x the budget.
    Only 1.8K K3 fits.
  - The two MLP kernels take 80-90% of each iteration: there are no tensor cores in WGSL.
  - Next: cooperative-matrix on native Vulkan (expected 2.5-3.5x), register/fp16 re-tiling (1.4-1.8x),
    fusion (10-15%).
  - Finding: v5 and v6-game blow up after about 2 s at 60 Hz K5 with 10K particles, on PTX as well. v7
    settles.
- WGSL optimization handed to Gemini 4 Neon (high) through T3 Code, thread mcp:<thread-id>
  (owner: "send the shader work to peer gemini 4 neon high he'll optimize the shit out of it").
  - Brief: `review/wgsl-opt/prompt.md`. Ideas: cooperative matrix on Vulkan, MLP re-tiling with f16, fusion.
  - Rules: copy a baseline to `webgpu/baseline/`; check.py must pass with unchanged tolerances; bench
    before/after.
  - Reply goes to `review/wgsl-opt/gemini-reply.md`.
- Liquid shader v2 (owner: "use point distance, approximations for surfaces ... make sure the liquid looks like a
  single fluid"). A background agent is building it in `viewer3d/main.js` and `index.html` (client only; the
  server stays up):
  - a per-tank 2D implicit field (kernel density / smooth-min point distance, about 0.5 s cells, plus a foam
    channel) turned into an approximate SDF, extruded through the slab with rounded edges and sphere-traced
    in a box shader;
  - shading: gradient normals, Fresnel environment, sun specular, refraction of the ruled back panel,
    Beer-Lambert by path length, foam and meniscus;
  - the screen-space splats stay as a fallback view.
- Energy diagnostic, v6-game. E = KE + g·ȳ per unit mass; implicit Euler should only lose energy.
  - Dam break, eval walls (physically stiff), K5: E rises on 304 of 360 steps, from 2.7 to 11.9 J/kg by 6 s,
    and spray reaches 36%. A pool AT REST with the same walls gains energy from 1.24 to 3.83 J/kg and starts
    spraying after 2.5 s.
  - Same model, its training walls (soft), K5: E stays flat at about 2.9 (no blow-up, but no decay either);
    spray 20%.
  - Eval walls, K10: E falls from 2.7 to 1.67 and spray is 11%.
  - Conclusion: the energy the owner saw is mostly the wall mismatch. v6-game was trained on soft walls, so at
    K5 it cannot converge the stiff wall contacts, and the leftover residual turns into velocity at every
    wall hit. K10 converges far enough to dissipate.
  - The flat E with train walls shows a smaller under-convergence injection on top.
  - The batch 3 runs (trained on physical walls) are the test. The same diagnostic on c3-2lvl is running.
- WGSL demo defaults set for review: v7-60hz-3lvl, 1.8K particles, K=3. Browser: 3.28 ms median, 82% of the 4 ms budget (K5: 5.2 ms, 131%). Served on 8795.
- Exported c3-2lvl to the WGSL demo (weights/c3-2lvl.{bin,json}); it is now the demo's default.
- Thrashing / energy work (owner: "I want a way to measure the thrashing and energy related issues and more
  experiments to refine/resolve for that").
  - `sim/energy_bench.py` runs 10 s over three scenes (dam break, pool at rest, drop onto a pool) and reports:
    - energy injected (sum of rises in E, J/kg) and the % of steps where E rises;
    - excess energy over rest in the last 3 s;
    - agitation (RMS speed over the last 3 s);
    - height above rest and spray.
    Inference-side fixes it can test: Jacobi finish, damping, an energy limiter.
  - Training: `--terminal-weight W` weights the last iteration of each step (its residual becomes velocity)
    through `ScaleSegments`. It is placed before `NormalizeSegments` so the unit-norm gradient does not cancel
    the weight.
  - Batch 4 queued, 7 runs, all 2-level from the c3-2lvl recipe: tw4, tw16, budgets 3, b35+tw8, horizons to
    2048, long+tw8, 60 Hz+tw8. Each job ends with energy_bench on its own weights.
- pool3d delivered (agent). 8 slices x 1.8K particles, cross-hatch optional, 3D rigid bodies, one liquid
  surface. Sim time per frame, best case: about 10 ms at K10. The agent's finding matches the energy
  diagnostic: every 2-level checkpoint makes a still pool boil on its own (to 0.7-1 m/s within 3 s), and K20
  does not help. XSPH velocity smoothing at 0.2 settles it in about 10 s. Next: add XSPH as an energy_bench
  fix.
- Owner rejected the ray-marched liquid look ('dog shit... needs to look like water'). Flat opaque blue, beaded outlined surface, no refraction/reflection. Builder told; adding an adversarial multi-angle image review gate (capture fixed camera angles -> 3 independent critics: optics, surface artifacts, art direction) before showing again.
- 3-level PTX engine (agent):
  - Supported shapes: 1-4 coarse levels with power-of-two ratios, coarse rounds 1-2, widths 16-128 (multiples
    of 16). `engine.supports(config)` gives the exact gate.
  - Checks:
    - v7-60hz-3lvl passes 200 Hz K10 and 60 Hz K6, including the 1-warp path.
    - It FAILS 60 Hz K5 on 4 runs, each by a small margin on one rollout criterion. The agent's diagnosis is
      the chaos floor plus fp16 weight rounding: reference twins vary 8.8% in height, and the same-family
      2-level v7-60hz also fails K5.
    - Fix, if wanted: hi+lo fp16 weight split (about 2x GNN matmul cost).
  - Timing: the third level costs +2-9%. 10K particles K6 = 2.08 ms (52% of budget); K10 = 3.56 ms (89%).
    50K and above are over budget.
  - `load_weights` now raises on a shape change; the viewer must build a new FluidEngine. Handed to the
    drop-tool agent (owns `viewer3d/server.py`).
  - Pre-existing bug noted, not fixed: particles exactly at y=0 get a gradient different from the reference.
- Liquid shader v2 delivered by the builder. Default view "liquid surface":
  - field: a worker-built kernel-density field (radius 2.8 s, cells 0.6 s, iso 0.45, 2 blurs, temporal blend
    0.45, enclosed voids filled, per-cell thickness);
  - render: a ray-marched extruded SDF with a rounded meniscus, refraction at n = 1.33 with an exit march and
    total internal reflection, Beer-Lambert absorption, the back panel seen through the water, Fresnel
    reflection, sun specular, ripples, noise foam only where the water breaks;
  - cost: GPU 0.4-0.6 ms per frame at 1.8-5K, 2.9 ms at 20K x 2 tanks; field 2.4-5.5 ms per tank in a worker.
  - Builder note: 20K x 2 tanks plus the sim caused a GPU device loss (D3D12 device removed), likely the
    laptop crash. Keep to 1-2 tanks at 5-10K.
  - Review gate: independent capture round 1 (fixed angles, worst moments) is running. Three critics follow;
    no showing to the owner before a PASS.
- Scenario gallery (owner: "an assortment of fluid sim examples, like a water tank with a pipe gravity fed, oil
  and water density floating etc"). A background agent is building it:
  - scenarios: gravity-fed pipe, oil and water (two densities, amber oil), U-tube, sluice gate, weir/waterfall
    (recycled), fountain, wave tank with paddle and beach, hourglass, honey vs water;
  - physics, all optional and off by default: static SDF obstacles, per-particle mass, drain-to-source
    recycling, moving walls; PTX kernels where tractable;
  - a train.py `--scenarios` flag for fleet retraining;
  - viewer: a Scenario picker, solid obstacles, two-material liquid rendering.
- Liquid shader review, round 1: the independent capture is a clear FAIL. 59 shots in
  `viewer3d/review/round1/`. Defects:
  - a flat cut-out with no visible background refraction;
  - terraces, shards and "crumpled foil"; horizontal plates through the slab depth; a square hole and tile
    seams;
  - outline popping every frame (6-9% of pixels);
  - liquid particle clusters and the run-up sheet not rendered;
  - no splash crown;
  - orange spray dominating the image.
  Only the 1.0 s close-up reads as water. Three critics (optics, artifacts and stability, art direction) are
  judging the set before the builder's round 2.
  - Also found: a server hot-swap from a 3-level to a 2-level checkpoint raised KeyError
    'levels.2.back.weight' and fell back to torch at 2.5 s/step. The drop-tool agent is fixing it (new
    FluidEngine on a shape change).
- energy_bench bug: damp/xsph/limit modified v after finish_step had already built the next inertial target (prepare_step), so fix-xsph/fix-limit results are INVALID (XSPH appeared to raise spray 11%->40%). Fixed (re-run prepare_step); requeued fix-xsph2, fix-limit2, e5-top2. Jacobi results are valid (inside the step).
- Owner standing order: keep training, testing and experimenting until the budget ($48) is spent and the fluid
  simulates in real time. Success = settles like the exact step (energy excess about ctl-exact, agitation
  < 0.1 m/s at 10 s) at K <= 6 within 4 ms for 10K particles.
  - Batch 5 queued (8 runs): budget-3 + long horizons combined, with --train-jacobi 1 (new: the classical
    finish inside training), 60 Hz only, 3 levels, 60K steps, seed 2, and a fine-tune from e4-long.
  - The fleet grows to WANT=6 boxes.
  - Checkpoints (`runs/ckpt`) now ship in the package, so new boxes have them.

### Round 5 peer review (Gemini + Astra): see review/round5-synthesis.md
- Both peers name the same likely cause of the boiling: the network has no fixed point at zero residual (scale-free
  g/rms(g) features, one persistent step scale, an unconstrained head, and update history that is never reset between
  steps; the history part is verified in solver.py).
- Plan:
  - test cheaply at inference first: an equilibrium perturbation curve, a history reset, and a residual gate on
    existing checkpoints;
  - then train gated / preconditioned updates.
- Also from the review:
  - The live limiter is useful, but it is a crude global rescale. Replace it with momentum-preserving or
    fluctuation-only versions that keep count of outside (external) work.
  - The 0.99 damping is too strong: velocity half-life is 1.15 s.
  - The benchmark needs a position-derived agitation measure and a check of the first 2 s of motion against the
    exact solve.
- Queued batch 6a: b6-ood-baseline and b6-w48-budget3.

### 2026-12-14: the "exact" reference also injects energy; batch 5 has plateaued
- **Limiter clip** (`clips/limiter-compare.mp4`, c3-2lvl, K3, dam break, 1.8K particles).
  - The global limiter slows the real surge. At 0.5 s the front is at 0.84 m with the limiter, against 1.05 m plain
    and 1.51 m exact.
  - Limiter + damping 0.99 settles flat but dull.
- **The cached exact dam break (L-BFGS, capped at 1,000 iterations) gains energy after the wall impact.**
  - E goes from 3.23 to 4.15 J/kg between 0.5 and 2 s, and rises on 41 of 120 steps.
  - Spray is 13–22% from 0.75 s on.
  - The scenario agent also found that a still pool churns at about 1.2 m/s with classical Jacobi (30 or 60
    iterations, at 60 and 120 Hz) and no learned model at all.
  - Hypothesis: part of the injection is in the physics or the finish step (a non-convex pair/wall potential, or
    unconverged solves), not the network. The forensics agent is splitting it into a physics share and a network
    share.
- **Batch 5 has plateaued.** All 7 e5 variants land at 0.50–0.60 m/s agitation at 10 s, with no limiter. That
  points to structure, not the training recipe.
- **b6-ood-baseline failed:** it was assigned before the code push and lacked `--scenarios`. It has been re-queued.
- **viewer3d round 3** (raw WebGPU field passes, encode 0.3–0.6 ms; obstacle clip; glass pipe; material tint) is
  now with the critics.

### 2026-12-14: pool3d wrap-up; renderer work stopped (the owner is happy with render quality)
- **pool3d "water surface" view:** a smooth closed surface built from each slice's surface line, smoothed in space
  and time.
  - GPU cost is 1.2–1.75 ms, against 7–17 ms for the old splats.
  - Calm temporal noise dropped from 1.5–7.4 to 0.36; speckle from 500–1270 to 7.
  - Column-volume height capping fixes the tall-sheet artefact. That fix is checked in metrics only, not yet by eye.
- **Settings sweep:** no setting beat the defaults (smooth 1.5, calm 4, blend 0.3); the noise from GPU sharing
  swamped the differences.
- **Cross-hatch coupling** (head 0.4 plus vertical-speed blend):
  - it does carry waves between the wall families, with drift held at about 0.3 mm over 30 s;
  - ring anisotropy got worse (1.5–1.8 at 0.5–0.7 s);
  - head 1.0 and above injects energy, and the 12×12 grid is unstable;
  - left off by default.
- **pool3d (8797) is stopped** to keep the laptop GPU for solver work.
- **viewer3d round 3** is live on 8796. The round-3 critics failed it, but the owner accepted the quality.

### 2026-12-14: wave tank and U-tube show the same failure: long-range pressure is not converged
- **Wave tank, live on 8796** (5K particles, e5-b35-long-j1, PTX, J1, paddle stroke about 19 cm).
  - At K=10, the waves die within about 0.4 m. Mid-tank stays flat to ±5 mm, and the level is inflated about 10%
    (0.247 m against 0.225 m).
  - At K=50, a crest travels across at about 1 m/s; shallow-water speed √(gh) is about 1.5.
  - K=10 looks the same with and without the limiter.
- **U-tube** (1.8K particles, e5-b3-long; the equalised level is 0.365 m). |L−R| at 2 / 5 / 10 / 20 s:

  | Case | 2 s | 5 s | 10 s | 20 s | Behaviour |
  |---|---|---|---|---|---|
  | K5+J1 | 0.40 | 0.21 | 0.32 | 0.14 | churns at 0.79 m/s |
  | + limiter | 0.23 | 0.36 | 0.35 | 0.25 | freezes unequal |
  | + damping | 0.31 | 0.12 | 0.135 | 0.13 | freezes unequal |
  | K50 + limiter | 0.33 | 0.26 | 0.02 | 0.15 | swings through the level, as a real U-tube should |

  - With the limiter or damping, the arms stand still 13–35 cm apart, which hydrostatics forbids.
  - The exact controls are queued: `scen-exact-pool` and `scen-exact-utube`.
- **Conclusion (a hypothesis, strongly supported):** at K ≤ 10 the learned step leaves the low-frequency,
  long-wavelength error unconverged. That error damps coherent motion and blocks pressure transmission, while the
  leftover residual becomes velocity jitter: the fizz and churn.
  - Wave transmission is now a first-class benchmark criterion.
  - Candidate fixes: a softer stiffness ratio (better conditioning); a stronger coarse correction; training with
    long-wavelength forcing.

### 2026-12-14: published as a public repo
- Repo: https://github.com/monstercameron/nefo-fluid. Licence MIT; Pages are served from `docs/` at
  https://monstercameron.github.io/nefo-fluid/.
- Cleaned before publishing:
  - machine paths and the username removed from the fleet scripts. `fleet/common.sh` now derives the repo root
    itself and reads machine-specific settings from an untracked `fleet/local.sh`;
  - paths sanitised in the archived peer replies;
  - SSH key names removed from the notes.
- Attribution:
  - NeDO's Apache-2.0 licence is in `licenses/`;
  - `THIRD_PARTY_NOTICES.md` covers NeDO, three.js and KaTeX, and credits the tools;
  - headers mark the adapted files in `sim/`;
  - the README and paper name Claude Code.
- Exported WebGPU weights ship; PyTorch checkpoints, runs, clips and caches stay out (`.gitignore`).
- The snapshot was taken while agents were mid-edit; every .py and .js file compiled at commit time.

### Round 6 peer review (Gemini + Astra): see review/round6-synthesis.md
- **Agreed:**
  - The wave and U-tube failures are long-wavelength under-convergence: divergence-free modes are almost untouched by
    diagonal-preconditioned primal iterations at effective R ≈ 33,333 (60 Hz).
  - The churn is partly separate.
  - Use a physical k (a few hundred to 1,000 m²/s²).
  - Add a deterministic coarse pressure/Galerkin correction, with the learned optimizer as the fine smoother.
  - The exact cache is not converged: post-impact residuals are 172–205 m/s².
  - Benchmark DFSPH and a fixed PBF.
- **Plan:** mechanism experiments first, following Astra's order. Then train the hybrid.

### 2026-12-14: owner goal (standing)
"keep testing and experimenting until you get a model that behaves like water and the exit flag is if the 3d tank
render looks and works like a real fish tank but in real time".

**Acceptance gate, from the round-6 peers plus the owner's goal:**
- **Model:**
  - still pool < 0.1 m/s at 7–10 s;
  - waves cross the tank;
  - the U-tube crosses its level and decays;
  - < 5% compression and no inflation;
  - the dam-break front within 10%;
  - 10K particles in < 4 ms.
- **Tank:** the 3D viewer shows it running in real time and reads as a glass fish tank: water that settles calmly,
  sloshes and carries waves when disturbed, and floats and sinks objects.

### 2026-12-14: public 2D water-tank demo on GitHub Pages (agent: webgpu demo)
- **Live:** https://monstercameron.github.io/nefo-fluid/demo/. The paper stays at the root and links to the demo from
  §1 and §4.2.
  - Pages now builds from `.github/workflows/pages.yml` (GitHub Actions): `docs/` plus the demo files copied from
    `webgpu/`.
- **Models:** the top 3 of the 10 s energy bench: e5-b3-long (default, K5 + J1), e5-b35-long-j1 (K5 + J1) and
  e5-b3-long-3lvl (K3 + J1). All three are exported to `webgpu/weights/`. `check.py` (60 Hz K5, fp32 Vulkan):
  PASS for all three (ensemble criterion; iteration errors g_rel <= 4e-5, y4_rel <= 4.1e-3, update <= 3.5e-4 spacings).
- **Engine additions (WGSL, `webgpu/shaders/extras.wgsl`):**
  - The classical Jacobi finish, a port of `k_jacobi`. Against `sim/solver.py` from the same state it agrees to
    about 1e-5 spacings.
  - The energy limiter and damping as GPU reductions, with no per-frame readback.
  - The spray fraction, and the pointer poke.
- **Spray (1.8K dam break, 2-10 s mean):** off 0.86 %, limiter 0.77 %, damping 0.04 %, both 0.03 %. This confirms the
  owner's "almost no spray" observation for the stabilised versions.
- **Speed in the browser pane (shared GPU):**
  - 1.8K K5 J1: 4.0-4.6 ms median, 60 fps.
  - 5K: 7.3 ms, 60 fps.
  - 10K: 11.7 ms, 60 fps.
- **Precision:** the demo uses the fp32 module by default. The f16 module's pipelines took 11 s to build in Chrome,
  against 1.1 s for fp32.
- Details are in `webgpu/WEBGPU_LOG.md`, "Public demo".

### 2026-12-14: classical PBF reference in the WebGPU demo (agent: classical water solver)
- The demo's default is now "Classical PBF (reference)": Position Based Fluids in WGSL (`webgpu/shaders/pbf.wgsl`,
  `PBFEngine` in `webgpu/fluid.js`), with the learned scenes' tank, spacing, gravity, kernel and wall fill. The page
  says the learned models are the research subject and the classical solver is the reference.
- 4 substeps x 6 iterations, omega 0.8, s_corr, XSPH 0.02, starting each substep from the gravitational inertial
  target and projecting walls and obstacles after every iteration (the two `pbf_step` flaws in `sim/solver.py`).
- New scenes (classical only, the learned WGSL engine has no obstacles): wave tank (paddle + beach) and U-tube.
- Results (1.8K / 5K): still-pool RMS 0.005 / 0.006 m/s at 3 s and <= 0.002 after 7 s; compression 0.9 / 1.8 %; the
  dam-break front at 0.5 s is 1.57 m (exact about 1.51 m), with run-up, a returning wave and slosh; the U-tube
  overshoots and equalises by 5 s; a poke gives a crater and ripples that cross the pool. GPU time per frame:
  0.59 / 0.72 / 0.79 ms at 1.8K / 5K / 10K. Details: `webgpu/WEBGPU_LOG.md`, "Classical PBF reference in the demo".

### 2026-12-14: real-time 3D fish tank in WebGPU (agent: 3D tank)
- New standalone page `webgpu/tank3d.html` (+ `tank3d.js`, `shaders/pbf3d.wgsl`, `shaders/tank3d_render.wgsl`),
  deployed at `demo/tank3d.html`. Everything runs on the GPU. The only readback is an async stats copy every 8 frames.
- **Sim:** 3D PBF.
  - Kernel: Wendland C2 with h = 2.1 spacings. Rest density and the wall-fill table are calibrated on the lattice.
  - Neighbours: a list with a 0.4-spacing skin, capacity 128, with overflow and skin-violation counters. Both read
    0 in every run.
  - Solver: 3 substeps x 4 iterations, omega 0.7, eps 0.05, s_corr 0.05, XSPH 0.02.
  - The density constraint is two-sided inside the bulk (density ratio > 0.92) and one-sided at the free surface.
  - Projection order: glass, then bodies, then glass. The step counter is a u32.
  - Bodies (ball, crate, stone) are two-way coupled through equal and opposite fixed-point impulses.
- **Tank:** 1.0 x 0.42 m, water 0.258 m deep. The 20K / 35K / 50K options give 18,975 / 33,264 / 48,825 particles.
- **Renderer:** analytic ray tracer over a 160x68 water heightfield built from the particles, with:
  - glass panes (green edges), Fresnel, refraction, total internal reflection and Beer-Lambert tint;
  - caustics from the real surface (1/det of the refraction map, exactly 1 when flat);
  - body shadows, a light bar, gravel and a table;
  - spray drawn as droplet sprites with a narrow bilateral filter.
- **Measured (20K, shared laptop GPU, hidden pane):**
  - Untouched: RMS speed 3.97 mm/s at 10 s and 0.15 mm/s at 60 s.
  - Surface: rms 0.3 mm, max slope 0.04.
  - Volume: mean level 258.05 -> 257.84 mm over 60 s; mean density ratio 1.0254 -> 1.0250.
  - Bodies: the stone sinks and rests. The ball floats about 20 mm deep and the crate about 0.47 submerged; both
    settle in about 1 s.
  - GPU p95 sim + render: 6.7 ms (20K), 6.5 ms (35K), 8.6 ms (50K), at 800x480.
- **Still fake:** short waves damp within about 0.5 s and the whole-tank slosh within about 2 s. The damping does
  not change with omega, XSPH, s_corr, iterations, substeps or resolution. Splashes make a mound and brief foam but
  almost no free droplets.

## 2026-12-14: 3D tank slosh damping, root cause and fix (agent: 3D tank)

- **Symptom:** after a nudge the fundamental slosh died with an amplitude e-fold of 2.0-2.3 s and a period of
  1.22 s. Shallow-water theory for the 1.0 m x 0.258 m pool gives 1.38 s.
- **Measured, not the cause:**
  - the two-sided bulk constraint: one-sided gave 1.5-2.4 s;
  - eps 0.005-0.05: about 2-3 s;
  - the move and speed caps: never activated (0 in counters);
  - XSPH 0: 1.8 s, the loss just moved into the projection;
  - s_corr 0: 2.6 s;
  - 12 iterations: 1.8 s;
  - the heightfield blur: the fit uses particle positions, not the render.
- **Root cause:** the hard glass clamp was load-bearing.
  - The wall fill pushed a particle out with only its own lambda, so the wall layer sat on the clamp radius (0.5
    spacing). That was about 16,000 clamp hits per substep, each an inelastic contact on all five walls.
  - wallR 0.2 alone: 4.3 s. Clamp as a safety stop only (0.05 spacing, about 1 hit per substep): 5.9 s.
- **Fixes in this change:**
  - The clamp is a safety stop.
  - XSPH 0.02 -> 0.005: the energy loss from XSPH fell from 163 to 35 uJ/kg/s.
  - The wall-fill table is now summed on the exterior lattice. The old table was non-monotonic, but fixing it did
    not change tau.
  - The spray threshold uses a neighbour count that excludes self.
  - Heightfield blur 0.9 -> 0.6 spacing.
  - Splash constants are stronger, and droplets now leave and fall back (spray count up to 10).
  - Diagnostics: `probeFrame` (energy per stage), `probeEnds` (end heights and mode-1 amplitude), `measureDensity`
    (true compression after projection), and `counters` (attractive lambda, move cap, speed cap and clamp hits).
- **Result at the defaults (PBF 3x4, 20K particles):**
  - slosh e-fold 5.5 s, period 1.29 s;
  - rest 2.4 mm/s;
  - lower-half density 1.027, p99 1.042;
  - mean height 254.32 mm held from 10 s to 60 s (no drift at 0.01 mm).
- **Not reached: tau >= 10 s.**
  - Pushing the wall fill with 2 x lambda (a mirrored lattice) gives period 1.38 s and tau 7.9 s (PBF), and 23 s with
    the new DFSPH-style solver (`solver: "dfsph"`). But that push is not the transpose of the constraint gradient:
    the water heats to 80-240 mm/s at rest. So it stays off (`wallMirror: 1`).
  - Hypothesis for the remaining loss: Jacobi PBF's position projection is dissipative at this resolution
    (about 17 particles over the depth). The next step is a symmetric wall term (boundary particles or a mirrored
    pair force) inside DFSPH.

## 2026-12-14: 3D tank wall-boundary experiments, round 9 (agent: 3D tank)

Measured at 20K particles: the slosh e-fold (tau) from the mode-1 envelope, and the rest pool after 6 s.

- **Akinci boundary samples (stopped after review).**
  - A single Akinci layer at h = 2.1s puts 40% too much mass in the first fluid layer. The single-layer volume
    estimate rho0 / sum W_bk overshoots at this support radius.
  - PBF with the samples:
    - one layer (Akinci volumes): tau 2.7 s;
    - two frozen-lattice layers: tau 2.7 s;
    - both are worse than the smooth fill (5.5 s): discrete samples add tangential roughness.
  - With the multiplier mirrored (lambda_b = lambda_i), PBF heats to 77-168 mm/s.
  - The code was removed.
- **DFSPH warm start, now fixed.** Projected Jacobi runs on the accumulated multiplier, so excess warm-start pressure
  is released. The warm start is gated below density 0.85 and for particles the divergence solve skips. With the old
  clamped increments, gamma 0.85 blew up (rest 3.5 m/s). Projected, it is stable. But DFSPH is hot at rest in every
  case: 52-370 mm/s over gamma 0-0.85 and wall multipliers 1 and 2. So its long tau (13-23 s) comes with heating.
- **Steepened wall fill F(d0 + beta (d - d0)), beta 1.25-2:** tau 5.7 / 4.0 / 4.4 / 4.4 s. No gain, so it was removed.
- **Exact mirror images of the fluid in the 5 glass planes** (option `images=1`):
  - self-images carry the factor 2, and direct and image gradients are summed before squaring, so J^T is exact;
  - no clamp hits; rest 3.7 mm/s;
  - but tau 3.4 s in PBF (s_corr 0: 3.8 s);
  - DFSPH with images: tau 6.1 s at 147 mm/s rest; converged (12 iterations) 26 mm/s, tau 4.5 s.
- **Pattern:** every consistent wall gives tau 3.4-5.7 s and a period of 1.27-1.30 s, against theory 1.39 s. Only
  configurations that heat the pool reach tau >= 10 s (and the correct period). Initial disorder (jitter 0.3) does
  not help.
  - Hypothesis, not tested: at about 17 particles over the depth, the cold particle fluid has shear stiffness from
    its lattice order, which raises the frequency and dissipates energy. The heat "melts" it.
  - The next lever is resolution or the kernel, not the walls.
- **Defaults are unchanged:** PBF, fill table. tau 5.7 s, period 1.29 s, rest 3.3 mm/s, p99 density 1.038, about 1
  clamp hit per substep.
- **Bodies:** in PBF (fill and images) the ball floats with its centre 30 mm above the surface, the crate floats at
  the surface, and the stone rests on the floor. In DFSPH they jiggle at 100+ mm/s.
- **GPU time at 48.8K particles, p95 sim + render (shared GPU):**

  | Configuration | p95 (ms) |
  |---|---|
  | PBF fill | 16.0 |
  | PBF images | 14.5 |
  | DFSPH images 2x(2+4) | 13.9 |
  | DFSPH images 2x(1+3) | 13.8 |

  Sim means are 7.9-8.5 ms.

## 2026-12-14: 3D tank, round 10: cold-lattice tests and surface ripples

Measure-only tests of the "glassy lattice" hypothesis on the PBF fill defaults (20K, Wendland, h 2.1s, 3x4 iterations), then
render work. Theory: slosh period about 1.383-1.39 s.

- **h / kernel sweep** (20K, CAP raised to 384 for the test only): no setting melts the lattice or fixes the period.

  | kernel, h | rest mm/s | p99 dens | clamps/substep | tau s | T s | g(r) peak / first min | cell shear at 0.5 s |
  |---|---|---|---|---|---|---|---|
  | Wendland 2.1 | 3.3 | 1.038 | - | 5.7 | 1.29 | 5.35 / 0.08 | -144% |
  | Wendland 2.5 | 18.4 | 1.035 | 333 | 4.17 | 1.327 | 8.71 / 0.00 | -140% |
  | Wendland 2.9 | 40.7 | 1.022 | 893 | 4.82 | 1.291 | 5.32 / 0.27 | -158% |
  | Wendland 3.2 | 52.4 | 1.016 | 2060 | 4.44 | 1.267 | 4.88 / 0.29 | -143% |
  | cubic 2.1 | 6.2 | 1.054 | 349 | 5.39 | 1.327 | 4.47 / 0.29 | -137% |
  | cubic 2.5 | 40.8 | 1.027 | 1027 | 6.36 | 1.275 | 5.44 / 0.10 | -151% |

  Larger h only adds rest noise and wall-clamp hits; T stays 1.27-1.33 and tau 4.2-6.4 s.
- **Amplitude sweep** (poke speed): 0.3x (2.6 mm) tau 6.2 s, T 1.24-1.32; 1x (8.9 mm) tau 5.8 s, T 1.26-1.30;
  3x (27 mm) tau 4.0 s, T 1.34 -> 1.26; 6x (56 mm) tau 3.8 s, T 1.38 -> 1.29. Large slosh runs at the theoretical
  period, and the period shortens as it decays: strain-softening (finite-amplitude softening is also expected in
  this depth, so this is supporting rather than proof).
- **N sweep, iterations scaled by N^(1/3)**: 5K/3 it tau 3.16 s, T 1.24, g(r) peak 2.5 (liquid-like, coarse);
  20K/4 it tau 5.7 s, T 1.29; 50K/5 it tau 6.16 s, T 1.30, rest 60 mm/s, g(r) peak 4.7 / min 0.15.
- **Shear rebound**, v_x = v0 cos(pi y / H) (20K): v0 5 and 20 mm/s swing to -61 to -67% at 1.0 s (an elastic
  oscillation, period about 1.9 s, G_eff about 70 Pa); v0 100 mm/s decays monotonically. The same at h 2.5-3.2, with
  cubic, and at 50K. Elastic at small strain, yielding at large: a glass.
- **g(r) at rest** is crystalline (peak 5-9, first minimum near 0) and recrystallises within 10 s of stirring. Wall
  layering rho(y): sharp peaks at 0.1-0.2s, 1.1s and 2.0-2.2s from the floor, smoothing by about 3s.
- **Verdict**: the water is a weakly elastic glass at rest (shear rebound, crystalline g(r), strain-softening), and
  that explains the short period and the low-amplitude tau. Kernel width and kernel shape do not remove it, so the
  next lever is the solver itself (FLIP/APIC, waiting on the peers).

Render (no change to the simulation):
- Heightfield: Shepard average of surface particles (bulk < 0.85, fixed-point atomicAdd weights (1-q)^2), clamped to
  the top cap; blur sigma 0.9s. The weighted average at blur 0.3 was too noisy at rest (max slope 1.06).
- A render-only ripple layer: a 2D wave equation on the heightfield grid (c 0.25 m/s, mirrored panes, e^-1 in about
  2 s), kicked by poke and splash and added to the surface height before the gradient and the caustics.
- An analytic glossy highlight of the light bar and the key light on the surface, a thin shelf light on the back
  panel (a horizontal edge for the grazing reflection), and a default camera pitch of 0.32 rad.
- Options: `kernel` = "wendland" | "cubic" (URL `?kernel=cubic`).

### Round 10 addendum: Astra's C2 prestress sweep (20K, CAP 128)

Shear mode: stream function psi = sin(2 pi x / W) sin(pi z / D) (horizontal, no wall code), peak 15 mm/s, velocity
projected onto the mode; G_eff = rho omega^2 / k^2 with k^2 = (2 pi / W)^2 + (pi / D)^2.

| kernel, h | maxnb | rest mm/s | clamps/substep | slosh tau s | slosh T s | g(r) peak / min | psi-mode period s | G_eff Pa |
|---|---|---|---|---|---|---|---|---|
| C2 2.10 | 76 | 4.2 | 1.0 | 6.31 | 1.291 | 5.82 / 0.05 | 2.02 | 101 |
| C2 2.15 | 79 | 6.1 | 2.1 | 5.38 | 1.318 | 5.11 / 0.17 | 2.77 | 54 |
| C2 2.20 | 84 | 8.8 | 16 | 5.35 | 1.336 | 3.82 / 0.47 | 3.18 | 41 |
| C2 2.25 | 88 | 8.2 | 27 | 5.17 | 1.327 | 4.04 / 0.42 | 3.13 | 42 |
| C2 2.40 | 106 | 7.5 | 134 | 5.39 | 1.318 | 5.08 / 0.32 | 3.06 | 44 |
| cubic 2.10 | 74 | 6.2 | 349 | 5.39 | 1.327 | 4.47 / 0.29 | 2.78 (2.71 at 5 mm/s) | 53 (56) |

The prestress term is real: G_eff halves from 2.10 to 2.20 and the slosh period moves 1.29 -> 1.34 s, as predicted.
But it floors at about 40-55 Pa: at 2.40 and with cubic 2.1 (negative predicted curvature) the mode still reverses
and oscillates, the slosh never reaches 1.39 s, and tau stays 5.2-5.4 s. A second, h-independent rigidity remains.

## 2026-12-14: 3D tank on a MAC grid: FLIP / APIC (tank3d_flip.*)

New files beside the PBF tank (which stays the benchmark): `webgpu/tank3d_flip.html`, `tank3d_flip.js`,
`shaders/flip3d.wgsl`, and `shaders/tank3d_flip_render.wgsl` (a copy of the PBF renderer, so the look is the same).
Water depth 254.3 mm, the PBF tank's measured depth, so the theory period is the same 1.390 s.

- **Grid:** cells sized for about 5.5 particles each: 32x17x14 at 19.7K, 44x22x18 at 47.5K (hx 2.3-3.1 cm). Staggered
  velocities; the panes and the floor are grid faces, so free slip (u_n = 0) is exact.
- **Seeding:** 2 x 2 particles per cell column in x-z, layers in y with the four sub-columns offset by a quarter layer,
  so the trilinear sums are exact at rest.
- **Free surface:** a column level set phi = y - h(x, z), where h = hy times the sum of the cell volume fractions
  from the floor up to the first two-cell gap. Trilinear weights are a partition of unity, so h is exactly the
  column's water volume: it has no sub-cell bias and moves continuously. A plain phi = 0.5 - f has an effective
  surface stiffness that swings 0.67x-2x with the sub-cell position. Ghost fluid (theta = phi_l / (phi_l - phi_a),
  floor 0.05) at every liquid-air face.
- **Step** (2 substeps per frame): atomic fixed-point P2G (2^22) -> normalise and save u_old -> columns and cell types
  -> gravity and solid faces -> rhs = div u - kappa (f - 1) / dt -> 40 red-black SOR sweeps (omega 1.7), warm-started
  -> project -> 2 layers of velocity extrapolation -> G2P (FLIP 0.99 blend, or APIC with C = grad u) -> RK2
  advection through the grid -> an anti-clustering shift down grad max(f - 1, 0).
- **Bodies:** cells whose centre is inside a body are solid, and their faces take the body's velocity. The pressure
  on liquid-body faces is summed as a force and torque on the body. An added-mass stabiliser (m_a = 0.5 rho V_sub,
  with V_sub from the buoyant force) keeps the explicit coupling stable. Contacts are as in PBF.
- **Volume correction:** kappa 0.05 with a 5% dead band let the interior compress by about 1% in 20 s of a 2 cm slosh
  (occupied volume -1.2%, tau 26 s). kappa 0.1 with no dead band holds it at -0.04%, raises tau to 50 s, and leaves
  the still pool unchanged, so that is the default.

Measured (shared laptop GPU, hidden pane, scripted per-frame driver, GPU timestamps, 1280x720 or 709x1285):

| | FLIP 0.99, 20K | APIC, 20K | FLIP 0.99, 50K | APIC, 50K | PBF default, 20K / 50K |
|---|---|---|---|---|---|
| slosh tau (9 mm, 40 s fit) | 60 s | 76 s | ~200 s | ~400 s | 5.7 s / 6.2 s |
| period (theory 1.390 s) | 1.396 s | 1.394 s | 1.385 s | 1.386 s | 1.29 s / 1.30 s |
| still pool rms, 10 s / 60 s | 0.08 / 0.16 mm/s | 0.6 / 0.19 | 0.06 / 0.04 | 0.18 / 0.07 | 3.3 mm/s (20K) |
| occupied-volume drift, 60 s of a 2 cm slosh | +0.01% | -0.01% | -0.07% | -0.15% | - |
| sim mean / p95 (ms) | 1.3 / 4.6-6.0 | 1.4 / 6.0 | 1.8-2.2 / 6.4-6.6 | 1.9-2.1 / 6.2-6.6 | 3.8-4.6 / 8.8-9.4; 9.9-10.0 / 14.8-14.9 |
| sim + render p95 (ms) | 7.1-7.2 | 7.3-7.4 | 7.7-8.1 | 7.5-7.9 | 9.9-10.6; 16.1-16.4 |

- **Earlier defaults** (kappa 0.05, dead band 0.05), 20K: FLIP tau 48 s at T 1.3903 s; APIC tau 91 s at T 1.386 s.
- **Pressure residual:** max |r| / max |rhs| is 1.5e-5 at rest and about 5e-4 in a 2 cm slosh.
- **Timings:** the p95 tail of about 6 ms does not depend on N and shows on the PBF page in the same session. It is
  the shared GPU and per-frame sync, not the solver.
- **Gentle poke** (50K): a 4 mm dip rebounds. The ring leaves at about 0.3-0.4 m/s and reaches the front and back
  glass by 0.4-0.7 s. The glass rows then keep oscillating at 0.2-0.6 mm as the reflections return. The grid only
  carries waves of 2 cells or more (4.5-6 cm), so the fine ring on screen is the render-only ripple layer (as in PBF).
- **Splash:** the PBF splash (a 3.2 m/s outward burst) is a pure divergence, and the projection removes it. The FLIP
  splash is an upward jet (3 m/s, R 8 cm, outward 1.5). Water reaches 20 cm above the surface, about 150 particles
  rise more than 5 cm, but only 10-25 are free droplets. Everything is back down in 0.6 s.
- **Bodies:** the stone sinks and rests (it creeps about 1 cm in 15 s). The ball floats too high (about 1 cm
  submerged against about 3.3 cm) and the crate a little high (3 cm against 4.7 cm). Voxel coupling at 2-3 cm cells
  is too coarse. Both ride the slosh stably.

Known gaps:
1. The render heightfield is still the PBF particle splat. Under motion its mean reads 0.8-1.6% low (estimator bias as
   the top layer disorders), so the drawn surface sits a few mm below the solver's column surface.
2. The column surface assumes no overhangs (a breaking crest or an air pocket under a body is approximated).
3. tau at 50K comes from 8-18% decay in 40 s, so it is rough.
4. Free droplets are few at this cell size.

## 2026-12-14: FLIP tank, round 12 fixes (tank3d_flip.*)

The round-12 peer reviews (Gemini, Astra) said to keep classical FLIP/APIC and fix specific bugs. Done:

- **Bodies: analytic buoyancy, no voxel pressure.** The fluid -> body pressure sum (cell-centre q on whole voxel
  faces: about +rho g h/2 of phantom lift on bottom faces, plus staircase area error) is gone. Each body gets
  rho g V_sub from its exact displaced volume below a least-squares plane fitted to the uncovered column heights
  around it (sphere cap exactly; box by 216 sub-boxes), the plane's slope as the hydrostatic part of the wave force,
  drag toward the water around it, and an added mass 0.5 rho V_sub. The fluid still sees bodies as moving solids.
  Particle push-out margin 0. Floor contact: rolling resistance, and static friction below 3 cm/s for sinking bodies.
  Bodies are clamped into the tank, speed-limited, and reset if a component goes non-finite.
- **Column surface.** A solid cell now counts as filled only when water lies above it (a submerged stone), so a
  floating body's dry top no longer raises its columns; a cell partly inside a solid counts f / (1 - solid
  fraction). Columns covered by a floating body are marked; the drawn surface fills them from the nearest ring.
  The inverse-hat 3D level set was not tried: the column surface keeps T and the still pool, and the peers agreed
  it is sound for this tank.
- **Ballistic spray.** A particle more than a cell above its column's surface with volume fraction < 0.35 around it
  leaves the grid: no P2G, no grid velocity, v += g dt, x += v dt, until it is below the surface + a quarter cell or
  in filled cells (> 0.6), then it deposits its mass and momentum by P2G again. Spray above the 44 cm glass rim may
  leave the tank; spray that comes down outside the glass is spilled (parked, counted). No invisible walls or
  ceiling for spray. Droplets are drawn at about 0.35 s, varied.
- **Splash.** A kinematic solid ball (R 5.5 cm) driven down at 2.4 m/s for 40 ms makes the crater; its removal makes
  the rebound (Worthington) jet. The crown sheet is thinner than a cell, so it is launched directly: the top 2.5 cm
  in a ring R-2R around the cavity goes up and out at 55 degrees (2.2 m/s at the rim, cos(5 theta) speed ripple for
  fingers) as ballistic spray.
- **Pressure solve:** a liquid cell shut in by solids and glass (a stone in a corner) had a zero diagonal and made
  NaN, which emptied the tank (the coordinator's out-of-tank drop report). Now q = 0 there, plus a 1e-4 diagonal
  shift so an enclosed pocket stays bounded.
- **Wall friction** (sub-grid boundary layer): first tangential faces next to the glass and floor lose u_t at rate
  c / h_normal (c 1.0e-3 m/s glass, 2.8e-3 floor; resolution independent by construction), after u_old is saved,
  gravity added after it (first version divided gravity too, which drove a circulation and super-exponential decay).
- **Render from the solver.** Drawn height = Catmull-Rom of the column heights + 0.5 x particle detail (the Shepard
  surface minus its own column-wide blur) + the zero-mean ripple layer. Spray is excluded. Detail blur 1 spacing:
  0.2 showed the seeding lattice as ridges. Foam tau 1.2 s. Ripples: 9-point isotropic Laplacian, kicks from body
  waterlines and landing droplets, mean removed each frame. Shading normals from a quadratic B-spline of the gradient
  map. A Stir tool drags a 3 cm finger through the water. HUD shows sim speed (simulated s per wall s).

Measured in an isolated headless Edge (same GPU, shared), scripted per-frame driver, GPU timestamps, 1280x720:

| Gate | 20K (32x17x14) | 50K (44x22x18) | target |
|---|---|---|---|
| period, 9 / 20 mm, 0.3-120 s fit | 1.4003 / 1.4017 s | 1.3804 / 1.3859 s | 1.390 +- 0.015 |
| tau, 9 / 20 mm | 53.5 / 38.9 s | 67.4 / 52.5 s | 40-90 s |
| tau 50K / 20K | 1.26 / 1.35 | | 0.75-1.35 |
| drift, 60 s of a 2 cm slosh | -0.036% | 0.000% | < 0.2% |
| still pool rms, 10 s / 60 s | 0.19 / 0.22 mm/s | 0.11 / 0.04 mm/s | < 0.3-1 |
| drawn - solver surface (same region, same frame), slosh | -0.001 mm (max 0.009) | -0.004 mm (max 0.009) | < 0.5 mm |
| ball draft (r 5 cm, rho 180; exact 27.1 mm) | 26.8 mm (own level 27.1), jitter 0.8 mm | 26.7 (27.1), 1.3 mm | 27.1 +- 3 |
| crate draft (rho 520; exact 46.8 mm upright) | 46.7 mm by volume (tilted, low corner 67 mm) | 46.7 (68) | 46.8 +- 3 |
| stone creep, 5-35 s | 0.14 mm | 0.11 mm | < 1-2 mm |
| splash at 0.05 s | crater 87 mm, 44 airborne > 3 cm, 75 droplets | crater 91 mm, 167 airborne, 184 droplets | |
| splash 0.1-0.2 s | crown to 19 cm, rebound jet to 21 cm | crown 26 cm, jet 25 cm | |
| 60 s stress (2 cm slosh, 8 bodies + 2 out-of-tank drops, 40 splashes) | finite, bodies in tank, fill 0.9996, fmax 1.10, 57 spilled | finite, fill 0.9994, fmax 1.24, 258 spilled | |
| stress sim mean / p95, sim + render p95 | 1.6 / 2.5, 4.3 ms | 3.1 / 6.9, 9.6 ms | p95 < 12 ms |

Before (31953d6): ball 16.7 mm, crate 36.8 mm, 50K splash a 20 cm jet with 0 particles outside 8 cm, drawn surface
-0.7% (-1.8 mm) in a slosh, tau 60-400 s (50K/20K about 3-5x), a body near a corner could empty the tank.

Gaps:
1. tau at 20K, 20 mm is 38.9 s, just under 40 (the first 40 s decay at 30 s; numerical, amplitude dependent at 20K).
   Weaker walls fix it but push the 50K/20K ratio over 1.35.
2. The 50K period drifts to 1.374-1.382 s as the amplitude falls (late window), still inside +-0.015 overall.
3. The crown is launched kinematically (sub-cell sheet), not resolved. Spilled water is lost (0.5% in the stress
   test with 40 splashes, some near the glass).
4. The crate floats tilted (its metacentric height is negative upright at rho 520), so its draft is reported by
   submerged volume.
5. The 2-frame catch-up cap stays; the HUD now shows when the water runs slow. No display fps measured (owner).
