You are reviewing a research experiment. Please critique the DATA and our interpretation, flag anything that looks
wrong or suspicious, and recommend the next experiments. Be concrete and skeptical. Reply in under ~900 words.

## Goal (north star)
Real-time fluid simulation for video games. Budget: the fluid gets 4 ms of a 60 Hz frame (stretch 2 ms). Judge by
frame cost, stability and plausibility vs an exact solve.

## Method
NeDO-style learned optimizer (Dec 2026 NeDO paper, for implicit cloth) ported to a 2D particle fluid.
- Each time step minimizes an implicit-Euler incremental potential:
  - inertia ||x - x~||^2 M/(2 dt^2), with gravity inside x~;
  - a one-sided Wendland C2 density penalty: k/2 * sum max(0, rho_i/rho0 - 1)^2, h = 2.6 spacings, physical
    stiffness (stiffness_ratio scaled by (dt/dt0)^2 when dt changes), lattice-calibrated wall-fill ghosts;
  - viscosity nu/(2 dt) * sum w |Δd|^2;
  - soft walls.
- A GNN (width 96, multiscale weighted mean aggregation with coarse cluster levels 4,16 or 4,16,64, 1 coarse round,
  ~383-477K params) takes gradient-history features and outputs a direction plus a log step scale. K learned
  iterations per time step; each update is smoothly clipped to 0.5 spacing (tanh).
- Self-supervised loss: the energy after the update on the unclamped move. Episode pool rolls forward on the network's
  own outputs. Horizon curriculum to 512 steps; Muon + AdamW.
- Training scenes: dambreak/pool/slosh/drop/double; jitter 0-5%; viscosity 0.1-10; dt log-uniform in a range;
  up to 2K particles (8K for some runs).

## Benchmark
Dam break, 1.8K particles, 2 s, 5% jittered start (seed 0), inference at 60 Hz with K=3 or K=5.
Metrics:
- "spray" = isolated fraction: share of particles with < 2 neighbours within 1.5 spacings, mean over the last 1 s.
  It catches fake "flying" solutions.
- final mean height in m (the column starts at 0.40);
- peak compression;
- front arrival time.

## Results at 60 Hz
| run | K=3 spray | K=5 spray | K=5 height | K=10 spray |
|---|---|---|---|---|
| v7-60hz-3lvl (scratch, dt 60-120 Hz, levels 4,16,64, 30k steps, 8K particles) | 20.9% | 14.5% | 0.18 | 9.3% |
| v6-game-cheap (fine-tune of a 200 Hz model, budgets 2/3/5, 15k) | 23.6% | 18.1% | 0.21 | - |
| v6-curriculum (100-200 Hz, then 60-120 Hz) | 29.5% | 20.0% | 0.31 | - |
| v6-game (fine-tune, budgets 3/5/8) | 32.7% | 21.6% | 0.22 | - |
| v7-scale (fine-tune, 8K particles) | 49.6% | 25.3% | 0.31 | 12.4% |

Earlier, the 200 Hz model (v5-ms 10k) gave a visually real dam break (splash, return wave): K=10 at 200 Hz had
6.8% spray and 4.3% peak compression.
Peak compression is ~4.3% for almost every run (possibly a metric floor from the initial state).

## A bug we just found (please sanity-check the conclusions)
Our "exact reference" used torch.optim.LBFGS(lr=1, strong_wolfe). On this stiff energy (|g| ~ 4e5) its first trial
step 1/|g|_1 ~ 1e-6 is ~100x too long. The good step is ~1e-8: dE = -1369 at t=1e-8 and +12182 at t=1e-7. Its zoom
(>= 10% shrink per try, 25 tries) gives up and returns t = 0, so the reference never moved.
- We earlier concluded "a perfect lattice is a jammed crystal the exact solve won't move". That is now retracted.
- Replacement: L-BFGS preconditioned by the Gauss-Newton diagonal, with Armijo backtracking. It moves, but at 60 Hz
  it hit the 200-iteration cap without converging (energy 3343 -> 24 in step 1, 20475 -> 69 in step 5). Max particle
  move per step grows 1 -> 5 spacings by step 5 (fluid speed ~0.8 m/s => ~1 spacing per step, so 5 looks too fast).
- The 1000-iteration-cap reference is now computing on a rented GPU.
So we do not yet have a trustworthy exact reference at 60 Hz. The "spray" numbers above were judged against a
believed ~0.2% reference.

## Speed (hand-written CUDA/PTX inference engine, verified against PyTorch)
ms per 60 Hz frame: 1.8K: 0.58 / 0.92 / 1.75 (K = 3 / 5 / 10); 10K: 1.61 / 2.52 / 5.31; 50K: 8.7 / 13.8 / 19.1;
100K: 15.0 / 23.1 / 40.7. So 10K at K=5 is 63% of the 4 ms budget.
70% of the time is in the two fine GNN blocks.

## Running now (4x RTX 5090; ~$46 budget left at ~$2/h)
- From scratch at 60-120 Hz with budgets 3/5/8: width 32, width 48, depth 2, 2 coarse rounds, levels 8,32,
  unweighted, flat (no coarse levels).
- Budgets 1/2/3; 30-60 Hz; horizons to 1024 with 60k steps; LR 1e-3 and 1e-4.
- 4K particles; 16K particles with 3 levels; 2 extra seeds; fine-tunes from a later 200 Hz checkpoint (60-200 Hz and
  30-120 Hz).

## Questions
1. What in this data looks wrong, suspicious or under-measured (metrics, the 4.3% peak, spray as the main metric,
   single scene, single seed)?
2. Is the reference episode a red flag about the ENERGY itself (stiffness at 60 Hz, conditioning) rather than the
   solver? How would you make a trustworthy exact reference at 60 Hz cheaply (Newton-CG with Hessian-vector products,
   a continuation in stiffness, substepping, an XPBD/DFSPH reference as a cross-check)?
3. Why might "from scratch at game dt" beat "fine-tune from 200 Hz", and the 3-level net beat 2 levels? What would
   confirm it?
4. Spray is still 14.5% at K=5. Rank the most promising fixes: loss shaping (e.g. penalize the final residual or
   gradient norm, multi-step energy), more iterations at train than inference, a learned initial guess/warm start,
   coarse-level corrections, a cheap classical finish (1-2 Jacobi/PBF sweeps), or a different energy (two-sided
   pressure / cohesion so particles don't spray).
5. With ~$46 of 5090 time, what are the next 8-12 runs you'd queue?
