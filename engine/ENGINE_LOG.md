# Engine log: hand-written CUDA/PTX inference engine for the NeDO SPH step

Owner request: "work on a PTX inference engine so we get as much perf as possible". Target: real-time
learned fluid for games (a few ms of fluid per 60 fps frame, 10K-100K+ particles on one GPU).

## What works

- `engine/engine.py` `FluidEngine`: one full learned time step (K learned iterations + finish) on the GPU.
  Network shapes (`engine.supports(config)` / `network_shape`): depth 1, weighted, 1 to 4 nested coarse levels
  (4,16 / 4,16,64 / 4,16,64,256 / 8,32 ...), coarse_rounds 1 or 2, width a multiple of 16 in 16..128 (compiled
  per width; 32/48/64/96 exercised). `load_weights` hot-swaps weights of the same shape (ValueError otherwise).
  Whole step is one CUDA graph (no host syncs).
- `engine/kernels.cu`: all kernels, compiled at run time by NVRTC to PTX (`compute_121`), cached in
  `engine/build/` (regenerated automatically; safe to delete), loaded with the driver API (`engine/runtime.py`).
- `engine/check.py`: engine vs `sim/solver.py` reference: one iteration (gradient, GNN internals, update)
  at t=0 and after warm steps, then a rollout with a chaos twin of the reference.
- `engine/bench_engine.py`: ms per step / per iteration / per simulated second, engine vs reference,
  per-kernel breakdown with CUDA events recorded inside the captured graph. Results: `engine/bench_results.json`.

## Design

One step: `begin_step` (cell sort on x, permute particle slots into cell order, viscosity pairs), then per
learned iteration:

| stage | kernel(s) | what |
|---|---|---|
| sort | k_cell_count, k_scan_blocks, k_scan_top, k_scatter | counting sort of candidates into an h-sized cell grid (atomic rank, two-level scan); also writes cell-sorted positions |
| neighbours | k_neighbours | exact r < h neighbours (3 contiguous cell ranges per stencil row), column-major ELL (64 slots) with Wendland shape weights; density/pressure; claims coarse cells (atomicCAS on a dense map) |
| gradient | k_gradient | analytic energy gradient (inertia, one-sided density + lattice-calibrated wall fill, viscosity, soft walls); global peak / sum of squares |
| encode | k_encode_{1,4} | features (per-axis log scale), encoder (first layer on tensor cores with fp16 hi/lo split), LN1 -> y0; coarse cluster ids and ranks |
| members | k_members | coarse member lists from count + scan + scatter (no float atomics) |
| block_fine | k_block_fine_{1,4} | weighted neighbour mean of y0, encoder recomputed, MeanGraphBlock -> h2 |
| coarse_pre L | k_coarse_pre | one CTA per coarse cell: member mean (exact sums, no atomics), LN1; level 0 averages particles, level L >= 1 its child cells of level L-1 |
| coarse_block L (rR) | k_coarse_block_{1,2,4} | per round: 3x3 cell-graph mean, block; then the next round's LN1, or after the last round the back projection -> delta |
| delta_sum | k_delta_sum | (2+ levels) sum of all levels' deltas per level-0 cell (ancestor chain) -> dtot |
| post_pre / post_block | k_post_pre_{1,2,4}, k_post_block_{1,2,4} | h2 + dtot row, post block, output norm, direction head, pooled sum |
| scale | k_scale | step-size controller (one CTA) |
| apply | k_apply | truncation, box clamp, history; resets coarse maps |

Then `finish_step` (velocity, positions).

Launch model: every buffer pointer and scene constant lives in one `__constant__ Params` struct, so kernels
take at most one int argument, run on torch's current stream and capture cleanly in `torch.cuda.CUDAGraph`
(~0.6 us per graph node vs ~20 us per Python launch).

GNN tile kernels: a tile is 16 rows (particles or coarse cells). Activations stay in the
mma.sync m16n8k16 accumulator layout (fp32) and are re-packed in registers to fp16 A fragments; weights are
pre-packed on the host in fragment order (one 8-byte load per lane per 16x8 tile). Exact erf GELU, SiLU,
LayerNorm via quad shuffles. Two variants, chosen per particle count (`tile_warps`):
- 1 warp per tile (TWW=1): the warp runs the whole chain; no CTA syncs. Best when tiles are plentiful.
- 4 warps per tile (TWW=4): warp w owns output columns 24w..24w+23 of every 96-wide layer and hidden
  columns 96w..96w+95 of the MLP (split-K second matmul reduced through shared memory; LayerNorm row
  statistics through shared memory). Each warp's dependent chain is 4x shorter, which is what small
  particle counts (and the few-hundred-row coarse levels) need. Used for coarse levels always and for the
  fine graph below 5000 particles (measured crossover between 1.8K and 10K).

Documented numeric differences from the reference (also in `engine.py`): exact r < h neighbours rebuilt every
iteration instead of a Verlet list; fp16 GNN activations and fp16 weights with fp32 accumulation (physics fp32);
viscosity pairs taken at step start; no augmented-Lagrangian pressure (off by default in the reference); coarse
cell rows clamped at one common height >= `max_height` (default 3x the scene size; existed before as a per-level
clamp at `max_height`, the reference clamps at 4093 cells), so particles above it share the top row of cells;
coarse sums in a different fp32 order (hierarchical pooling, dtot).

### Multi-level design (2026-12-13)

The reference (`sim/optimizer.py`) applies the levels in order: level L pools `h2 + delta_0 + ... + delta_{L-1}`
into cells of `factor_L * spacing`, runs `coarse_rounds` MeanGraphBlocks on the 3x3 cell graph and adds
`back(coarse)` to every particle of the cell. Generalized engine:

- Nested grids. Each level factor must be a power-of-two multiple (>= 2) of the previous one (4,16,64,256; 8,32);
  then the fp32 cells are exact multiples (`cell_L = ratio * cell_{L-1}`, checked at construction) and `floor(x / cell_L) =
  floor(floor(x / cell_{L-1}) / ratio)`, so a particle's level-L cell key is derived from its level-0 key with
  integer division (`parent_key`). All levels clamp rows at the same height (the coarsest level's row count times
  the ratios), so the nesting also holds for clamped particles. Same partition as the reference's per-level
  `floor` whenever nothing is clamped.
- Hierarchical pooling. Level 0 averages its particles (h2), as before. Level L >= 1 averages its child cells:
  `mean_L = sum(count_c * (mean_{L-1,c} + delta_{L-1,c})) / sum(count_c)` with particle counts per cell (`cnum`).
  Equal to the reference's mean over particles of `h2 + delta_0 + ... + delta_{L-1}` (different fp32 order). A
  coarse cell has at most ratio^2 = 16 children, so coarse_pre stays a short loop at every level and N (before,
  level 16 looped over all its ~256 particles per cell, with a level-4 delta read per particle).
- Items and members are uniform per level: items are particles (L = 0) or child cells (L >= 1); `cof[L]` /
  `crank[L]` give an item's cell and rank, member lists come from one scan over all levels' cell sizes
  (concatenated at `coff[L]`). Child -> parent ids are written in the encode kernel (grid-stride over cells).
- dtot. After the last level, `k_delta_sum` writes `delta_0 + delta_1(parent) + ...` per level-0 cell; post_pre and
  post_block add one table row per particle whatever the level count (before: one row per level, in both kernels).
- Rounds. coarse_block runs once per round; a non-final round stores its residual (`cx`, fp32, in place) and the
  next block's LN1 (`cy` round slot r + 1, so the round's own gathers never see it); the last round projects back.
- Width is a compile-time define (NVRTC, cached per width). Tiles need NT = width / 8 divisible by the warps per
  tile; widths with NT % 4 != 0 (48, 80, 112) use 2 warps per tile (named barrier per tile group, since a CTA holds
  two groups whose tile loops can run different trip counts) instead of 4 for small N and for coarse levels.
- Per-level arrays are sized by the cells a level can have (`min(n, cols * rows)`), not by n.
- Unchanged: one `__constant__` Params block (arrays sized MAXL = 4 levels, MAXB = 10 blocks), launches take at most
  two int arguments, one CUDA graph per step, no host syncs, `load_weights` hot swap. Launches per iteration: the
  2-level net gains one (delta_sum); each further level adds coarse_pre + coarse_block, each further round one
  coarse_block per level.

## Check results

### Multi-level engine (2026-12-13)

Dambreak, 1800 particles, jittered start (seed 0), tolerances unchanged (`check.py` `TOLERANCE`). Columns of the
one-iteration rows: g_rel, y0_rel, h2_rel, y4_rel, direction max abs, log-scale abs err, update err (spacing), max
update (spacing). Logs were in `engine/scratch/logs` (deleted with scratch; numbers copied here).

3-level checkpoint `runs/fleet/v7-60hz-3lvl/weights.pt` (width 96, levels 4,16,64, 1 round):

| run | verdict | t=0 iteration | after warm steps | rollout pos RMSE vs twin RMSE (step 5 / 10 / 60) |
|---|---|---|---|---|
| default 200 Hz, K=10, 30 warm | **PASS** | 3.9e-05, 5.3e-04, 1.8e-03, 2.2e-03, 3.8e-03, 5.0e-04, 6.7e-05, 0.018 | 3.0e-05, 8.6e-04, 1.1e-03, 2.1e-03, 1.9e-03, 6.2e-04, 3.8e-05, 0.022 | 0.0078/0.0057, 0.025/0.022, 1.28/1.41 |
| 60 Hz, K=6, 10 warm | **PASS** | 3.9e-05, 5.3e-04, 1.8e-03, 2.2e-03, 3.1e-03, 3.6e-04, 5.2e-05, 0.018 | 4.9e-06, 5.1e-04, 1.1e-03, 1.8e-03, 1.4e-03, 9.9e-05, 1.5e-04, 0.101 | 0.027/0.019, 0.18/0.22, 12.8/13.0 |
| 60 Hz, K=6, 1 warp per fine tile forced (>= 5000-particle path), 20 steps | **PASS** | 3.9e-05, 5.3e-04, 1.8e-03, 2.2e-03, 3.2e-03, 4.4e-04, 6.1e-05, 0.018 | 7.4e-06, 5.2e-04, 1.5e-03, 1.7e-03, 1.8e-03, 3.5e-04, 1.4e-04, 0.094 | 0.031/0.021, 0.21/0.17, (20) 1.18/1.33 |
| 60 Hz, K=5, 10 warm (4 runs) | **FAIL** x4 (rollout only) | 3.8e-05, 5.3e-04, 1.9e-03, 2.2e-03, 3.3e-03, 4.6e-04, 5.8e-05, 0.018 | 8.0e-06, 5.4e-04, 1.1e-03, 1.6e-03, 1.9e-03, 3.7e-05, 1.9e-04, 0.099 | see below |

Bulk metrics (60 Hz K=6, every 10 steps): mean height ref [0.338, 0.241, 0.190, 0.176, 0.176, 0.165] engine
[0.337, 0.241, 0.188, 0.175, 0.176, 0.170]; isolated ref [0, 0.005, 0.014, 0.043, 0.078, 0.100] engine [0, 0.004,
0.011, 0.039, 0.076, 0.107]; p99 compression within 2x + 1e-3 throughout; finite, max neighbours 27. Default 200 Hz:
mean height ref [0.388, 0.360, 0.319, 0.272, 0.225, 0.186] engine [0.388, 0.360, 0.319, 0.272, 0.225, 0.185].

60 Hz K=5: every one-iteration criterion passes in all runs; each run failed a different rollout criterion, each time
by a small margin: (1) mean height at steps 50/60 (engine 0.174/0.162 vs ref 0.156/0.151); (2) isolated fraction at
step 40 (0.052 vs 0.027, limit 0.02); (3) RMSE at step 10 (0.228 vs 2 x 0.104 + 0.01 = 0.218); (4) RMSE at step 5
(0.0355 vs 2 x 0.0117 + 0.01 = 0.0334). Why this is the reference's own chaos floor plus fp16 weights, not the
multi-level code:
- The reference is itself nondeterministic (GPU index_add), and its chaos twins (1e-6 spacing) breach the same
  bulk tolerances. Spread run (reference, 4 twins with other seeds, 4 engine runs; mean height at step 50): reference
  0.179 / 0.156 / 0.169 / 0.166 / 0.172 in different runs, twins 0.177, 0.170, 0.174, 0.164 (one twin is 8.8 % from
  its reference, limit 5 %); engines 0.180, 0.160, 0.170, 0.166. Isolated at step 60: twins 0.093-0.108, engines
  0.075-0.107. No engine bias: engine means sit inside the twin spread on every metric.
- The early RMSE ratio (engine about 2-3x the twin at steps 5-10, where the 1e-6 twin has not yet grown) comes
  from the engine's per-iteration error, which for the 60 Hz family is about 2x that of `v5-ms` (h2_rel 1.9e-3 vs
  8e-4: h2 is the fine block, before any coarse level). The correlated part of it is fp16 weight rounding: the
  fp32 reference with its matmul weights rounded to fp16 moves the pooled vector by 3.7e-3 (engine: 3.5e-3) and
  the scale-head output by 1.8e-3 (the subnormal range plays no part: scaling weights by 256 or 4096 before
  rounding changes nothing).
- Control, the same-family 2-level net `runs/fleet/v7-60hz/weights.pt` (the shape the engine already ran), 60 Hz
  K=5: FAIL in both runs, and harder: t=0 log-scale error 1.2e-3 (> 1e-3; fp16 weights move its pooled vector by
  4.9e-3), run 1 also "after 10 steps" g_rel 0.35 (an existing physics edge case, below) and mean height, run 2
  RMSE at step 5. The engine as it was before this change (a verbatim copy) on the same net and config: FAIL
  too, t=0 log-scale error 1.2e-3 and mean height at four metric points (step 60: engine 0.196, ref 0.185, chaos
  twin 0.178).

So the 3-level checkpoint passes the default and the K=6 (quality knee) game config, and fails 60 Hz K=5 only on
rollout criteria that a 1e-6 perturbation of the reference also fails. Fix if a strict K=5 pass is wanted: split the
fp16 weights into hi + lo parts in the GNN matmuls (as the encoder's first layer already does), about 2x the MMA work
of the GNN kernels.

Existing physics edge case found on the way (same in the engine before this change, checked with a copy of it):
when candidates sit exactly on the floor (y = 0 after the box clamp, e.g. fluid falling with near-zero updates from
an untrained net, or after a hard impact), the engine's y-gradient differs from the reference's autograd at that
kink (one particle: engine -64315, reference +112910), so g_rel jumps (0.35-0.70). Not investigated further.

Other shapes (one iteration, `--steps 0` at 1800 particles, plus a 10K-particle variant with many coarse cells):
- PASS: `v8-cr2` (2 rounds), `v8-lvl8-32` (levels 8,32), `v8-w32` (width 32), `v7-60hz-3lvl` at 10K (fine 1 warp and
  forced 4 warps; cells per level 660/45/6), synthetic 4-level `4,16,64,256` (3-level weights + random 4th level,
  1800 and 10K, cells 650/45/6/1), random `w64` 3 levels 2 rounds, random `w96` 4 levels 2 rounds.
- `v7-60hz-w48` (width 48, 2 warps per tile): all GNN criteria pass (y4_rel 2.0e-3, direction 3.3e-3); log-scale
  error 0.9-1.02e-3 against the 1e-3 tolerance, the same with 1-warp tiles (fp16-weight sensitivity of that
  controller, as above). Random width-48 3-level 2-round net at 10K: t=0 passes; after 5 warm steps it hits the
  floor edge case above (g_rel 0.70 with identical candidates; same in the old engine).

### Before the multi-level change (2-level engine)

All runs: checkpoint `runs/v5-ms/weights_010000.pt`, dambreak, 1800 particles, jittered start (seed 0).
Tolerances are in `check.py` (`TOLERANCE`, docstring); every run below ends with verdict PASS. Re-run with the
multi-level engine (2026-12-13), all PASS: default 200 Hz K=10 (t=0: g 4.0e-05, h2 8.1e-04, y4 9.5e-04, direction
1.5e-03, update 2.9e-05 spacing; rollout RMSE 1.28 vs twin 1.19 at step 60), 60 Hz K=5 and K=6, and 1-warp tiles K=10
(20 steps).

### Default: dt 1/200, K=10, 30 warm steps, 60-step rollout (4 warps per tile)

| case | g_rel | y0_rel | h2_rel | y4_rel | direction max abs | update err (spacing) | max update (spacing) |
|---|---|---|---|---|---|---|---|
| t=0 iteration 1 | 3.7e-05 | 5.4e-04 | 8.1e-04 | 9.7e-04 | 1.5e-03 | 2.7e-05 | 0.019 |
| after 30 steps | 5.1e-05 | 7.0e-04 | 8.4e-04 | 1.0e-03 | 1.5e-03 | 1.3e-05 | 0.009 |

| step | pos max err | pos RMSE | chaos twin max | chaos twin RMSE | fluid moved (max) |
|---|---|---|---|---|---|
| 1 | 0.00117 | 0.000178 | 0.000148 | 3e-05 | 0.086 |
| 2 | 0.00694 | 0.00147 | 0.00212 | 0.000595 | 0.191 |
| 5 | 0.0413 | 0.0101 | 0.0418 | 0.00799 | 0.597 |
| 10 | 0.134 | 0.0327 | 0.111 | 0.0286 | 1.73 |
| 20 | 0.446 | 0.117 | 0.459 | 0.105 | 6.26 |
| 30 | 1.2 | 0.266 | 1.39 | 0.245 | 13.5 |
| 40 | 2.81 | 0.493 | 2.13 | 0.465 | 22.9 |
| 50 | 4.68 | 0.833 | 3.8 | 0.782 | 34.1 |
| 60 | 6.9 | 1.26 | 6.07 | 1.17 | 47 |

(errors in particle spacings)

- mean_height every 10 steps: reference [0.39039, 0.36662, 0.33206, 0.29229, 0.25246, 0.21686], engine [0.39034, 0.36638, 0.33153, 0.29126, 0.2509, 0.21518]
- isolated every 10 steps: reference [0.0, 0.0, 0.0, 0.00056, 0.00056, 0.00111], engine [0.0, 0.0, 0.00111, 0.00167, 0.0, 0.00278]
- p99_comp every 10 steps: reference [0.00026, 0.00026, 0.00028, 0.0003, 0.00035, 0.00039], engine [0.00024, 0.00023, 0.0003, 0.00034, 0.00049, 0.00044]
- max_comp every 10 steps: reference [0.00037, 0.00034, 0.00045, 0.00039, 0.00047, 0.0006], engine [0.00087, 0.00038, 0.00046, 0.0006, 0.00091, 0.00074]
- finite: True, max neighbours: 25

### Game config: 60 Hz (same physical stiffness), K=5, 10 warm steps, 60-step rollout

| case | g_rel | y0_rel | h2_rel | y4_rel | direction max abs | update err (spacing) | max update (spacing) |
|---|---|---|---|---|---|---|---|
| t=0 iteration 1 | 3.9e-05 | 5.4e-04 | 8.1e-04 | 1.0e-03 | 1.3e-03 | 2.5e-05 | 0.019 |
| after 10 steps | 6.8e-06 | 5.3e-04 | 6.6e-04 | 1.2e-03 | 1.3e-03 | 8.1e-05 | 0.059 |

| step | pos max err | pos RMSE | chaos twin max | chaos twin RMSE | fluid moved (max) |
|---|---|---|---|---|---|
| 1 | 8.1e-05 | 2.7e-05 | 1.8e-05 | 4e-06 | 0.094 |
| 2 | 0.000775 | 0.000147 | 0.000235 | 2.3e-05 | 0.206 |
| 5 | 0.0658 | 0.0159 | 0.0522 | 0.0137 | 0.828 |
| 10 | 0.722 | 0.173 | 0.982 | 0.195 | 4.7 |
| 20 | 4.43 | 0.876 | 7.14 | 0.938 | 20.3 |
| 30 | 9.57 | 1.75 | 8.35 | 1.76 | 38.6 |
| 40 | 19.9 | 3 | 16.4 | 3.02 | 51.9 |
| 50 | 37.7 | 5.1 | 25.2 | 4.82 | 58 |
| 60 | 56.3 | 8.23 | 35.8 | 7.7 | 66.4 |

(errors in particle spacings)

- mean_height every 10 steps: reference [0.38475, 0.34574, 0.31632, 0.30581, 0.31575, 0.34512], engine [0.38557, 0.35037, 0.32213, 0.31241, 0.32165, 0.33739]
- isolated every 10 steps: reference [0.0, 0.005, 0.01444, 0.025, 0.03944, 0.07556], engine [0.0, 0.00278, 0.01111, 0.01833, 0.04278, 0.08722]
- p99_comp every 10 steps: reference [0.00107, 0.00088, 0.0008, 0.00136, 0.00036, 0.00226], engine [0.00137, 0.00074, 0.00112, 0.00087, 0.00096, 0.00084]
- max_comp every 10 steps: reference [0.00164, 0.00201, 0.00273, 0.00372, 0.00455, 0.01291], engine [0.002, 0.00226, 0.00303, 0.01783, 0.00479, 0.00406]
- finite: True, max neighbours: 24

### 1-warp-per-tile kernels forced (the >= 5000-particle path): K=10, 20-step rollout

| case | g_rel | y0_rel | h2_rel | y4_rel | direction max abs | update err (spacing) | max update (spacing) |
|---|---|---|---|---|---|---|---|
| t=0 iteration 1 | 4.0e-05 | 5.4e-04 | 8.1e-04 | 9.5e-04 | 1.3e-03 | 2.5e-05 | 0.019 |
| after 10 steps | 1.2e-04 | 9.4e-04 | 7.3e-04 | 1.2e-03 | 1.5e-03 | 1.3e-05 | 0.009 |

| step | pos max err | pos RMSE | chaos twin max | chaos twin RMSE | fluid moved (max) |
|---|---|---|---|---|---|
| 1 | 0.000502 | 0.00014 | 0.000105 | 3.1e-05 | 0.086 |
| 2 | 0.0043 | 0.00123 | 0.00258 | 0.000604 | 0.191 |
| 5 | 0.0327 | 0.0103 | 0.0505 | 0.00814 | 0.599 |
| 10 | 0.151 | 0.0324 | 0.17 | 0.0265 | 1.75 |
| 20 | 0.476 | 0.116 | 0.431 | 0.0982 | 6.25 |

(errors in particle spacings)

- mean_height every 10 steps: reference [0.39036, 0.36648], engine [0.39038, 0.36668]
- isolated every 10 steps: reference [0.0, 0.0], engine [0.0, 0.0]
- p99_comp every 10 steps: reference [0.00024, 0.00024], engine [0.00027, 0.00023]
- max_comp every 10 steps: reference [0.00048, 0.00032], engine [0.00035, 0.00042]
- finite: True, max neighbours: 24

Reading: one-iteration errors are at fp16-activation level (GNN ~1e-3 relative; update error 1e-5 to 1e-4
spacing). Over the rollout the engine drifts from the reference at the same rate as the reference drifts from
itself under a 1e-6-spacing perturbation (chaos twin), and the bulk metrics track, so the rollout looks the same
(no divergence, same compression and isolated fraction ranges).

## Benchmark

### Multi-level engine, 60 Hz frame (2026-12-13)

`python bench_engine.py --weights <ckpt> --hz 60 --iterations 3,5,6,10 --reference "" --output <json>`; 3-level
`runs/fleet/v7-60hz-3lvl/weights.pt` -> `engine/bench_results_3lvl.json`, 2-level `runs/v5-ms/weights_010000.pt`
-> `engine/bench_results.json` (replaced; now 60 Hz only, K=3/5/6/10). ms of GPU time per 60 Hz frame (one step =
K iterations + finish), min / median over 9 fresh-start repeats of a 10-step graph burst; % of the 4 ms fluid
budget from the min. The GPU was less busy than in the first benchmark (desktop only), so absolute numbers are
lower than the older table below. The two columns come from separate runs (noise ~5-10 %); the interleaved
comparison after the table is the cleaner 3- vs 2-level difference.

| particles | K | 3-level min / median ms | % budget | 2-level min / median ms | % budget |
|---|---|---|---|---|---|
| 1800 | 3 | 0.39 / 0.40 | 10 % | 0.41 / 0.48 | 10 % |
| 1800 | 5 | 0.66 / 0.74 | 16 % | 0.74 / 0.82 | 18 % |
| 1800 | 6 | 0.78 / 0.78 | 20 % | 0.78 / 0.88 | 20 % |
| 1800 | 10 | 1.30 / 1.46 | 32 % | 1.31 / 1.61 | 33 % |
| 10011 | 3 | 0.95 / 1.04 | 24 % | 0.98 / 1.11 | 25 % |
| 10011 | 5 | 1.70 / 1.82 | 42 % | 1.75 / 1.91 | 44 % |
| 10011 | 6 | 2.08 / 2.17 | 52 % | 2.14 / 2.37 | 53 % |
| 10011 | 10 | 3.56 / 3.82 | 89 % | 3.48 / 3.69 | 87 % |
| 49928 | 3 | 4.65 / 4.82 | 116 % | 4.58 / 5.23 | 115 % |
| 49928 | 5 | 7.89 / 8.37 | 197 % | 7.19 / 8.15 | 180 % |
| 49928 | 6 | 9.62 / 9.89 | 240 % | 9.73 / 10.04 | 243 % |
| 49928 | 10 | 15.46 / 15.71 | 386 % | 16.05 / 17.52 | 401 % |
| 100128 | 3 | 9.25 / 9.71 | 231 % | 10.01 / 11.00 | 250 % |
| 100128 | 5 | 15.51 / 16.19 | 388 % | 17.16 / 18.70 | 429 % |
| 100128 | 6 | 18.98 / 19.48 | 475 % | 21.07 / 21.86 | 527 % |
| 100128 | 10 | 31.86 / 32.76 | 797 % | 32.33 / 36.04 | 808 % |

Interleaved (same process, alternating 3-level / 2-level, 4 x 5 repeats each, min; scratch script, deleted):

| particles | K=5 3-level / 2-level | K=6 3-level / 2-level | 3rd level costs (K=6) |
|---|---|---|---|
| 1800 | 0.70 / 0.68 | 0.80 / 0.74 | +0.06 ms (+9 %) |
| 10011 | 1.80 / 1.66 | 1.98 / 1.87 | +0.11 ms (+6 %) |
| 49928 | 7.01 / 6.85 | 8.37 / 8.19 | +0.17 ms (+2 %) |
| 100128 | 13.94 / 13.76 | 16.76 / 16.51 | +0.25 ms (+2 %) |

So at 60 Hz with K=6 the 3-level net fits the 4 ms budget up to ~10K particles (2.0 ms, ~50 %); 50K is 2.1x and
100K 4.2x over budget, as for the 2-level net.

No 2-level regression: the engine before this change (verbatim copy) vs now, interleaved, `v5-ms`, 60 Hz, min ms:
1800 K=5 0.724 -> 0.653, K=6 0.776 -> 0.718; 10K K=5 1.72 -> 1.66, K=6 1.98 -> 1.91; 50K K=5 7.43 -> 7.16,
K=6 8.58 -> 8.66; 100K K=5 14.37 -> 14.37, K=6 17.19 -> 16.98 (equal or faster: level 16 now pools 16 child cells
instead of ~256 particles, post kernels read one delta row instead of two; one extra launch for delta_sum).

3-level per-stage breakdown (ms per iteration, CUDA events inside the captured step, min; K=5):

| stage | 1800 | 10011 | 49928 | 100128 |
|---|---|---|---|---|
| begin_step (per step) | 0.014 | 0.021 | 0.043 | 0.094 |
| sort | 0.021 | 0.011 | 0.018 | 0.028 |
| neighbours | 0.020 | 0.027 | 0.102 | 0.184 |
| gradient | 0.019 | 0.009 | 0.015 | 0.022 |
| encode | 0.017 | 0.047 | 0.079 | 0.151 |
| members | 0.025 | 0.009 | 0.012 | 0.017 |
| block_fine | 0.042 | 0.104 | 0.537 | 1.190 |
| coarse_pre0 | 0.029 | 0.006 | 0.018 | 0.067 |
| coarse_block0 | 0.023 | 0.012 | 0.034 | 0.051 |
| coarse_pre1 | 0.014 | 0.004 | 0.006 | 0.008 |
| coarse_block1 | 0.027 | 0.010 | 0.018 | 0.020 |
| coarse_pre2 | 0.021 | 0.004 | 0.006 | 0.006 |
| coarse_block2 | 0.023 | 0.052 | 0.059 | 0.129 |
| delta_sum | 0.006 | 0.004 | 0.008 | 0.014 |
| post_pre | 0.025 | 0.025 | 0.063 | 0.207 |
| post_block | 0.045 | 0.083 | 0.412 | 0.865 |
| scale | 0.024 | 0.008 | 0.013 | 0.013 |
| apply | 0.004 | 0.004 | 0.010 | 0.012 |
| finish_step (per step) | 0.004 | 0.004 | 0.008 | 0.010 |

Cells per level (10K / 100K): 648 / 45 / 6 and 6277 / 395 / 28. The coarse_block2 figure is an event artifact or a
pipeline effect, not the kernel: launched alone 200x in a graph it takes 8.1 us at 10K and 8.5 us at 100K
(coarse_pre2 2.6-2.7 us, delta_sum 2.4 / 9.4 us), and the interleaved totals above put the whole third level at
~0.01-0.04 ms per iteration. At 1.8K every stage is latency-bound (~0.02 ms each).

### Before the multi-level change (2-level engine, first benchmark)

Measured 2026-12-13, RTX Spark N1X (sm_121), checkpoint `runs/v5-ms/weights_010000.pt`, dambreak at
`bench_engine.scene_for(N, hz)`. Engine: min over 9 repeats of a 10-step graph burst from a fresh state.
Reference: `sim/solver.py` (PyTorch, same GPU), median ms per learned iteration (+ accept) and finish_step;
reference per sim-second = (K x iteration + finish) x hz. Reference not run at 50K/100K (minutes per step).

| particles | Hz | engine ms/iter | ref ms/iter | speedup/iter | engine ms per sim-s K=3 / 5 / 10 | ref ms per sim-s K=3 / 5 / 10 |
|---|---|---|---|---|---|---|
| 1800 | 60 | 0.167 | 56.2 | 337x | 35 / 55 / 105 | 11198 / 17946 / 34814 |
| 1800 | 120 | 0.171 | 30.1 | 176x | 63 / 120 / 206 | 11974 / 19190 / 37231 |
| 10011 | 60 | 0.528 | 49.7 | 94x | 97 / 151 / 319 | 10802 / 16760 / 31657 |
| 10011 | 120 | 0.462 | 66.1 | 143x | 174 / 311 / 562 | 26301 / 42164 / 81821 |
| 49928 | 60 | 1.492 | n/a | n/a | 520 / 831 / 1147 | n/a |
| 49928 | 120 | 2.200 | n/a | n/a | 792 / 1033 / 2641 | n/a |
| 100128 | 60 | 3.671 | n/a | n/a | 897 / 1387 / 2439 | n/a |
| 100128 | 120 | 3.399 | n/a | n/a | 1576 / 2487 / 4432 | n/a |

Engine ms per step (one 60 Hz frame's fluid), min:

| particles | Hz | K=3 | K=5 | K=10 |
|---|---|---|---|---|
| 1800 | 60 | 0.58 | 0.92 | 1.75 |
| 1800 | 120 | 0.52 | 1.00 | 1.72 |
| 10011 | 60 | 1.61 | 2.52 | 5.31 |
| 10011 | 120 | 1.45 | 2.59 | 4.69 |
| 49928 | 60 | 8.67 | 13.85 | 19.11 |
| 49928 | 120 | 6.60 | 8.61 | 22.01 |
| 100128 | 60 | 14.95 | 23.12 | 40.65 |
| 100128 | 120 | 13.14 | 20.73 | 36.93 |

ms/iter is the slope of step time over K; it is noisier than the per-step minima (the 50K and 100K
rows at 60 vs 120 Hz differ mostly by GPU sharing noise, see Timing environment).

Per-kernel breakdown at 60 Hz (ms, min over graph replays; per learned iteration except begin/finish, per step):

| stage | 1800 | 10011 | 49928 | 100128 |
|---|---|---|---|---|
| begin_step | 0.015 | 0.022 | 0.038 | 0.094 |
| sort | 0.013 | 0.012 | 0.018 | 0.029 |
| neighbours | 0.024 | 0.029 | 0.110 | 0.195 |
| gradient | 0.010 | 0.010 | 0.015 | 0.024 |
| encode | 0.010 | 0.040 | 0.086 | 0.185 |
| members | 0.009 | 0.010 | 0.016 | 0.024 |
| block_fine | 0.027 | 0.115 | 0.630 | 1.326 |
| coarse_pre0 | 0.008 | 0.008 | 0.019 | 0.070 |
| coarse_block0 | 0.015 | 0.013 | 0.037 | 0.058 |
| coarse_pre1 | 0.023 | 0.019 | 0.025 | 0.059 |
| coarse_block1 | 0.014 | 0.012 | 0.020 | 0.021 |
| post_pre | 0.014 | 0.016 | 0.064 | 0.153 |
| post_block | 0.031 | 0.137 | 0.580 | 1.191 |
| scale | 0.012 | 0.010 | 0.013 | 0.014 |
| apply | 0.004 | 0.004 | 0.010 | 0.012 |
| finish_step | 0.004 | 0.004 | 0.008 | 0.010 |

## What was tried

- Graph capture: a race in `step()` (side stream waited before the snapshot clones were enqueued) gave
  57-spacing errors only in graph mode; fixed by snapshot-then-wait.
- Eager CUDA-event breakdowns measure Python launch gaps; breakdowns are taken from events inside the graph.
- Long free-running timing replays diverged the scene (particles piled into the clamped top grid row and the
  neighbour scan went quadratic); every timed repeat now starts from a fresh `load_state`.
- MLP register prefetch of the next weight tile, and hidden chunk widths 2/4/8: no measurable change.
- 4 warps per tile everywhere: 1.8K step time halved (0.27 -> 0.13 ms per iteration) but 10K-100K got
  slower (CTA syncs, fewer independent tiles per SM), hence the per-size choice.
- Encoder first layer moved from SIMT to MMA with fp16 hi/lo split (3 MMA terms): same accuracy
  (g_rel, y0_rel unchanged), encode 0.067 -> ~0.03 ms at 10K.
- Cell-per-CTA coarse_pre and 4-warp coarse blocks took the two coarse levels from 0.098 ms to 0.052 ms per
  iteration at 10K (graph breakdown, min).
- coarse_pre changed from a warp per cell to a CTA per cell with warps splitting the members.
- A per-thread atomicMax on the neighbour-count maximum was replaced by a warp reduce + one atomic.

Timing environment: the GPU is time-shared with Windows desktop processes (40-95 % utilization with none of
our processes running), so single timings vary up to ~2x. All numbers are min over interleaved repeats
(medians in `bench_results.json`). The two training runs mentioned in the brief were not running during the
final measurements (no `train.py` process existed), so nothing was paused for them.

## Bottlenecks

- At 10K-100K: the fine GNN kernels (block_fine, post_block) are ~70 % of an iteration. Experiments at
  100K (block_fine): skipping the MLP saves ~0.6-1.3 ms, skipping the neighbour gather ~0.5-0.9 ms. The
  gather reads 20 neighbour rows of 192 bytes per particle (L2 bound); the MLP runs at roughly half of the
  measured mma.sync peak.
- At 1.8K: latency (few tiles, long serial chains per warp, ~14 dependent kernels per iteration).

## Next steps (by expected gain)

0. (accuracy, added with multi-level) fp16 weight rounding is the main correlated engine error for the 60 Hz
   checkpoints (pooled vector, step-size controller) and makes the strict 60 Hz K=5 rollout check borderline. A hi + lo
   fp16 split of the weights in the GNN matmuls (the encoder's first layer already does this) would remove it at
   roughly 2x the MMA work of the GNN kernels; could be a compile-time option.

1. Shared-memory neighbour staging for the fine gathers (block_fine, post_block). Particles are cell-sorted,
   so a 16-64-row tile's neighbours are a small contiguous set; load that union once into smem and gather from
   smem instead of re-reading 20 rows of 192 B per particle from L2. Estimate (not measured): gather
   0.5-0.9 ms -> ~0.2 ms per kernel at 100K, about 1-1.4 ms per iteration (~30-35 %).
2. MLP closer to mma peak: 32 rows per warp (each weight fragment reused for two row tiles, half the weight
   traffic per FLOP), weights staged in smem with cp.async/ldmatrix and shared by the CTA's warps, and
   GELU via a cheaper accurate approximation. Estimate: MLP 0.6 -> ~0.35 ms per kernel at 100K, ~0.5 ms per
   iteration (~15 %), also helps 10K-50K.
3. Fewer, fused launches for small scenes (1.8K-10K are latency bound at ~14 dependent kernels per
   iteration): fuse sort+neighbours+gradient and post_pre into neighbouring kernels, or a persistent
   cooperative kernel per iteration with grid syncs. Estimate: 1.8K 0.17 -> ~0.1 ms per iteration.

## Installed

Nothing. Used what was already in `~/.venvs/nefo`: torch 2.14.1+cu130, NVRTC 13.0 (`nvidia-cuda-nvrtc`,
supports compute_121), `cuda-bindings` 13.4.4 (driver API). No nvcc, nsys or ncu.
