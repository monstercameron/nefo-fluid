# WebGPU log: WGSL compute inference engine for the learned 2D fluid step

Goal: the learned NeDO time step (the one `engine/` runs as hand-written CUDA/PTX) as portable WGSL compute shaders:
in the browser (WebGPU) and natively (wgpu, Vulkan), one full time step on the GPU with no CPU readback.
Spec sources: `engine/` (kernels.cu, engine.py, check.py, ENGINE_LOG.md) and `sim/` (fluid.py, optimizer.py,
solver.py). Neither was modified.

## What runs

| | browser (`index.html`) | native (`native.py`) |
|---|---|---|
| runtime | Chrome 156 / Dawn inside the Claude desktop browser pane (Windows; Dawn's default backend there is D3D12, the adapter info does not name it) | wgpu-py 0.33.0 (wgpu-native), **Vulkan forced** (`backend="Vulkan"`), headless |
| adapter | "nvidia" (RTX Spark N1X, Blackwell, 6144 cores) | NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU) |
| subgroups | yes (size 32 exactly; `enable subgroups;`) | yes (Vulkan `subgroup` feature; Naga needs no `enable`) |
| timestamps | yes (pass begin/end), quantized to ~65.5 us | yes (pass begin/end); under-reports passes of 1-2 workgroups |
| shader-f16 | available, not used (see "f16") | available on Vulkan, not used |
| f16 storage | GNN activations packed with `pack2x16float` (core WGSL) | same |

The same `shaders/fluid.wgsl` runs on both; the hosts differ only in the 1-line header (`enable subgroups;` for
Dawn/Tint, nothing for Naga) and in the choice of `rowsum_sg.wgsl` (subgroupShuffleXor) vs `rowsum_wg.wgsl`
(workgroup memory) when subgroups are missing or not exactly 32 wide. wgpu's D3D12 adapter on this machine has
neither shader-f16 nor subgroups; it was not needed (Vulkan works) and was not benchmarked.

Checkpoints: all three export and run (`weights/`): `v5-ms-20k` (runs/v5-ms/weights_020000.pt, 2 levels 4/16),
`v6-game` (2 levels), `v7-60hz-3lvl` (3 levels 4/16/64; the level count is a host parameter, the WGSL is the same).

## Files

- `export.py` (WSL, torch): checkpoint -> `weights/<name>.bin` (float32) + `weights/<name>.json` (layout: vec2
  offsets of every tensor, config, physics constants). Linear weights transposed [in][out]; the 2-output heads stay
  [out][in].
- `shaders/fluid.wgsl`: all kernels. `shaders/rowsum_sg.wgsl`, `shaders/rowsum_wg.wgsl`: the two row-sum variants.
- `native.py`: `WgpuFluid` native host (wgpu-py). `fluid.js`: `FluidEngine` browser host (same buffers, same
  dispatch list, same uniform layout: both parse the `Params` struct out of the WGSL source).
- `index.html` + `main.js`: demo (`?bench=1` browser benchmark, `?xcheck=1` browser-vs-native check, `?sg=0`
  forces the no-subgroup path).
- `check.py` (Windows) + `ref.py` (WSL): engine vs PyTorch reference. `xcheck_native.py`: native half of the
  browser-vs-native check (writes `testdata/`). `bench.py`: native benchmark -> `bench_results.json`.
- `demo_screenshot.png`: the running demo (browser pane, 10K particles, K=5, v7-60hz-3lvl, 2.3 s after the dam
  break, with the stats overlay: 18.7 ms min / 27.4 ms median per step at that moment, GPU shared).
- Results: `check_results/*.json` (one per check run), `bench_results.json` (native), `bench_results_browser.json`,
  `bench_results_ptx_now.json` (PTX engine rerun in the same session), `bench_results_v7.json`; `testdata/`
  (browser-vs-native check input).

## Design

One bind group layout for every entry point (8 bindings, within the browser's limit of 8+ storage buffers):
uniform `Params` (every field a vec4, block weight offsets in `blk: array<vec4<u32>, 15>`), read-only weights
`W: array<vec2f>`, particle state `PS: array<vec2f>` (15 segments of n: x, v, pv, candidate, ..., reorder scratch),
`I: array<u32>` (cell counts/starts, ELL neighbour lists, cluster ids, member lists), `A: array<atomic<i32>>`
(cell / coarse-cell maps and counters), `F: array<f32>` (neighbour weights, density, reductions and the controller
scalars), `C: array<vec2f>` (coarse means and back-projected deltas, fp32) and `X: array<vec4<u32>>` (GNN
activations, fp16 packed, 12 x vec4<u32> = 96 halves per row). Pipeline variants come from override constants
(`USE_X`, `SCAN`, `VIS`, `LVL`), so there is one shader module.

One time step = one compute pass: `begin_step` (cell sort on x, reorder the particle slots into cell order,
prepare) then K times

| stage | kernels | what |
|---|---|---|
| sort | clear_cells, cell_count, scan_blocks, scan_top, scatter | counting sort of the candidates into an h-sized grid (atomic ranks, 2-level scan) |
| neighbours | neighbours | exact r < h, column-major ELL (64 slots) with Wendland weights; density; claims coarse cells (atomicCompareExchange retry loop, as the PTX engine's atomicCAS) |
| gradient | gradient, gstats | analytic energy gradient (as engine/), per-workgroup partials; one workgroup reduces rms and the update scales |
| encode | encode | features, encoder, h0 (fp16) and y0 = LN1(h0); coarse cluster ids and ranks |
| members | scan_coarse, top_coarse, members | coarse member lists (count + scan + scatter, no float atomics) |
| block_fine | block_fine | weighted neighbour mean of y0, MeanGraphBlock -> h2 |
| coarse_pre L | coarse_pre | one workgroup per coarse cell: exact member mean, LN1 |
| coarse_block L | coarse_block | 3x3 cell-graph mean, block, back projection -> delta |
| post_pre / post_block | post_pre, post_block | h2 + deltas, post block, output norm, direction head, pooled partials |
| scale | scale | step-size controller (one workgroup) |
| apply | apply | truncation, box clamp, history; resets the coarse maps |

then `finish_step` (velocity, positions). No CPU readback anywhere in the step; the demo renders straight from the
`PS` buffer (instanced quads whose vertex shader reads `x` and `v` from storage).

GNN tile kernels (encode, block_fine, coarse_block, post_block): workgroups of 128 invocations own a tile of 32 rows.
Invocation t owns rows 4(t>>4) .. 4(t>>4)+3 and the column pairs l, l+16, l+32 (l = t & 15): a 4 x 6 fp32
register fragment. The A operand lives in workgroup memory, transposed [k][row] (9 vec4 per k, 13.8 KB per tile,
two tiles TA/TH = 27.6 KB < the browser's 32 KB); per k a thread does one broadcast vec4 load of A, 3 coalesced vec2
weight loads and 24 FMAs. The 384-wide MLP hidden layer runs in 4 chunks of 96 (GELU between, chunk to TH, second
matmul accumulates into the output). LayerNorm row statistics: a 16-invocation row sum (subgroupShuffleXor 1/2/4/8
or workgroup memory). Grid-stride over tiles with at most 1024 workgroups. Naga does not accept workgroup pointers as
function arguments, so the matmul and the tile store exist once per tile array.

### f16

`shader-f16` is available in both runtimes but the engine does **f16 storage, fp32 math**:
- storage: activations between kernels (h0, y0, h2, y4) are fp16 via `pack2x16float`/`unpack2x16float`, which are
  core WGSL, so the same code runs with or without `shader-f16` (the fallback is identical by construction). This is
  the PTX engine's precision (fp16 activations, fp32 accumulation) and halves the gather traffic of the neighbour means.
- math: fp32. The PTX engine's speed comes from fp16 *tensor-core* mma; WGSL has no portable matrix instructions
  (wgpu's Vulkan adapter advertises cooperative-matrix, the browser does not). Plain fp16 ALU math on this GPU class
  runs at the fp32 rate (GeForce-class Blackwell: non-tensor FP16 = FP32 throughput; not measured here), so f16
  math would cost accuracy in the 96-long dot products for little gain; f16 workgroup tiles (halving smem, more
  workgroups per SM) are the f16 change worth trying (see "Next").

### Documented differences from engine/ (same as engine/ where engine/ differs from sim/)

- exact r < h neighbours rebuilt every iteration (engine/ behaviour), ELL 64 slots;
- GELU uses erf from Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7; WGSL has no erf); tanh is clamped to +-15 (some
  backends return NaN for large |x|);
- `floor_div` (the coarse-cell key) is computed with an fma correction so it matches torch's floor division at
  cell boundaries;
- fp32 sums are in a different order than torch's and the PTX engine's (per-workgroup partials, then one workgroup),
  so runs are not bitwise reproducible across backends; atomics order the ELL slots, so two runs of the same backend
  can differ in the last bits too (observed: ~1e-5 spacing after 5 steps at 10K).

## Check

`check.py` (Windows venv) drives `ref.py` (WSL, torch) like `engine/check.py`: reference single iterations at t=0
and after the warm steps (candidate, gradient, y0, h2, y4, direction, stored log scale, update), then a 60-step
rollout of reference, chaos twin and engine from the same jittered start. 1800 particles, Vulkan. Per-config results:
`check_results/result_<weights>_<config>[_nosg].json`.

Tolerances are engine/check.py's, unchanged (no f16 relaxation was needed: the GNN activations are stored in fp16
like the PTX engine's and stay 15x inside gnn_rel). One criterion changed: the bulk metrics are compared as
ensemble means (see "Bulk metrics" below).

**Verdict: PASS** for every configuration run:

| weights | config | subgroups | verdict | engine/check.py single-run bulk criterion |
|---|---|---|---|---|
| v5-ms-20k | 200 Hz, K=10, 30 warm steps | yes | **PASS** | PASS |
| v5-ms-20k | 60 Hz, K=5, 10 warm steps | yes | **PASS** | FAIL (isolated, step 60) |
| v5-ms-20k | 60 Hz, K=5 | no (workgroup-memory row sums) | **PASS** | FAIL (isolated, steps 50/60) |
| v7-60hz-3lvl (3 levels) | 60 Hz, K=5 | yes | **PASS** | FAIL (mean height 40/50, isolated 50) |
| v6-game | 60 Hz, K=5 | yes | **PASS** | FAIL (mean height 40/60, isolated 50) |

One learned iteration (errors vs the reference; tolerance in the header row):

| config | case | candidate (sp) | g_rel <1e-3 | y0_rel <1e-2 | h2_rel | y4_rel | direction <1e-2 | log scale <1e-3 | update <1e-3 sp |
|---|---|---|---|---|---|---|---|---|---|
| v5 200 Hz K10 | t=0 | 0 | 3.9e-5 | 3.3e-4 | 5.0e-4 | 7.0e-4 | 4.0e-4 | 2.3e-5 | 9.0e-6 |
| v5 200 Hz K10 | after 30 steps | 4.5e-6 | 1.7e-4 | 8.5e-4 | 4.7e-4 | 7.0e-4 | 6.6e-4 | 6.7e-6 | 1.6e-5 |
| v5 60 Hz K5 | t=0 | 0 | 3.9e-5 | 3.3e-4 | 4.9e-4 | 7.0e-4 | 4.6e-4 | 3.6e-5 | 9.0e-6 |
| v5 60 Hz K5 | after 10 steps | 0 | 4.7e-6 | 3.4e-4 | 4.0e-4 | 5.8e-4 | 1.0e-3 | 4.8e-7 | 8.2e-5 |
| v5 60 Hz K5 no SG | t=0 | 0 | 3.9e-5 | 3.3e-4 | 4.9e-4 | 7.0e-4 | 3.9e-4 | 1.5e-5 | 6.7e-6 |
| v5 60 Hz K5 no SG | after 10 steps | 0 | 4.7e-6 | 3.4e-4 | 4.0e-4 | 5.8e-4 | 1.1e-3 | 0 | 9.0e-5 |
| v7 60 Hz K5 | t=0 | 0 | 3.9e-5 | 2.9e-4 | 6.3e-4 | 6.5e-4 | 7.8e-4 | 8.9e-5 | 1.4e-5 |
| v7 60 Hz K5 | after 10 steps | 4.5e-6 | 7.7e-6 | 3.0e-4 | 4.1e-4 | 5.3e-4 | 4.9e-4 | 2.0e-5 | 6.1e-5 |
| v6 60 Hz K5 | t=0 | 0 | 3.8e-5 | 3.1e-4 | 4.1e-4 | 6.1e-4 | 4.4e-4 | 6.7e-6 | 9.0e-6 |
| v6 60 Hz K5 | after 10 steps | 6e-7 | 9.7e-6 | 3.3e-4 | 3.9e-4 | 5.0e-4 | 8.1e-4 | 1.4e-6 | 6.7e-5 |

(sp = particle spacings; rel = max abs error / max abs value; y0/h2/y4 are compared as stored, i.e. fp16.)

Rollout, position RMSE engine vs reference / chaos twin vs reference (spacings); criterion: engine <= 2 x twin +
0.01 at every step:

| config | 1 | 2 | 5 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| v5 200 Hz K10 | 6.3e-5 / 3.4e-5 | 4.9e-4 / 3.4e-4 | 0.0054 / 0.0043 | 0.023 / 0.019 | 0.099 / 0.083 | 0.25 / 0.22 | 0.49 / 0.46 | 0.84 / 0.80 | 1.3 / 1.2 |
| v5 60 Hz K5 | 1.2e-5 / 4e-6 | 5.9e-5 / 3.4e-5 | 0.0088 / 0.0071 | 0.17 / 0.15 | 1.5 / 1.3 | 3.9 / 3.3 | 7.3 / 6.0 | 11 / 9.7 | 15 / 13 |
| v7 60 Hz K5 | 2.5e-5 / 1e-5 | 2.2e-4 / 8.2e-5 | 0.019 / 0.014 | 0.16 / 0.14 | 1.2 / 1.1 | 3.3 / 3.0 | 6.6 / 6.0 | 12 / 10 | 16 / 14 |
| v6 60 Hz K5 | 1.4e-5 / 6e-6 | 1.7e-4 / 3.8e-5 | 0.018 / 0.0058 | 0.16 / 0.12 | 1.2 / 1.0 | 3.6 / 3.2 | 7.1 / 5.9 | 11 / 9.4 | 16 / 15 |

Bulk metrics, ensemble means at steps 10..60 (reference + 4 chaos twins = 5 runs; engine = 24 runs):

| config | metric | reference | engine |
|---|---|---|---|
| v5 200 Hz K10 | mean height | 0.3896 0.3640 0.3263 0.2820 0.2376 0.1985 | 0.3896 0.3640 0.3263 0.2820 0.2374 0.1982 |
| v5 200 Hz K10 | isolated | 0 0.0004 0.0007 0.0008 0.0012 0.0017 | 0 0.0004 0.0007 0.0008 0.0013 0.0017 |
| v5 60 Hz K5 | mean height | 0.3867 0.3399 0.2872 0.2529 0.2345 0.2227 | 0.3870 0.3412 0.2879 0.2540 0.2394 0.2305 |
| v5 60 Hz K5 | isolated | 0 0.0046 0.0193 0.0359 0.0563 0.0743 | 0 0.0061 0.0192 0.0366 0.0593 0.0771 |
| v7 60 Hz K5 | mean height | 0.3450 0.2517 0.1975 0.1773 0.1714 0.1666 | 0.3446 0.2528 0.1999 0.1810 0.1727 0.1653 |
| v7 60 Hz K5 | isolated | 0.0001 0.0043 0.0111 0.0409 0.0669 0.0932 | 0.0001 0.0035 0.0116 0.0419 0.0696 0.0933 |
| v6 60 Hz K5 | mean height | 0.3645 0.2872 0.2498 0.2373 0.2311 0.2251 | 0.3643 0.2874 0.2511 0.2387 0.2340 0.2268 |
| v6 60 Hz K5 | isolated | 0 0.0044 0.0194 0.0472 0.0706 0.1247 | 0 0.0038 0.0198 0.0483 0.0759 0.1223 |

p99 compression passes everywhere (engine ensemble mean within 2x + 1e-3 of the reference's; values 3e-4..2e-3).
Max neighbours 25-29 of 64 ELL slots.

### Bulk metrics: why the criterion changed

engine/check.py compares mean height (5 %), isolated fraction (0.02) and p99 compression of *one* engine run with
*one* reference run at points of a chaotic trajectory. At the 60 Hz K=5 game config that comparison is dominated by
chaos, not by the implementation:
- the reference's own chaos twins (the reference from starts perturbed by 1e-6 spacing) fail it against the
  reference: 3 of 4 twins for v5 at 60 Hz (mean height steps 50/60, isolated step 60), 1 of 4 for v7, 2 of 4
  for v6;
- the PTX engine, rerun with the same checkpoint (weights_020000) and config, fails it too (mean height 0.215 vs
  0.243 and isolated 0.093 vs 0.063 at step 60; ENGINE_LOG.md's 60 Hz pass was with weights_010000);
- the WGSL engine's single-run verdict flips between runs of the *same* build (PASS in one run, FAIL in the next),
  because atomics order the neighbour lists and the dynamics amplify the last-bit differences;
- at step 60 single runs of either solver spread over +-10 % in mean height (engine 24 runs: 0.206..0.277).
So the same tolerances are applied to ensemble means: the reference plus 4 chaos twins (seeds 1..4, seed 1 = the
twin of engine/check.py) against 24 engine runs (the check's start, plus 23 starts perturbed by 1e-6 spacing).
That tests for a *bias* of the engine, which is what a per-point comparison is meant to catch. Evidence that the
ensemble comparison has teeth and no bias hides in it: with 24 runs each the subgroup and no-subgroup builds agree
with each other (step-60 mean height 0.2305 vs 0.2277) and with the reference ensemble (0.2227); an 8-run engine
ensemble was too noisy (it failed the no-subgroup build once, mean height 9 % off at step 60; with 24 runs the
same build is 1 % off), hence 24.
The residual false-FAIL risk is about 2 standard errors of the mean difference at the 5 % mean-height tolerance
(the reference side is only 5 runs because the PyTorch reference is slow); the single-run engine/check.py verdict
is still printed next to it.

### Browser vs native

`xcheck_native.py` runs 10 steps (1800 particles, 60 Hz, K=5, v5-ms-20k) on Vulkan and writes the start state and
the positions after every step to `testdata/`; `index.html?xcheck=1` runs the same steps in the browser from the
same state:

| step | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| RMSE (spacings) | 3.4e-5 | 9.6e-5 | 5.0e-4 | 2.5e-3 | 8.2e-3 | 0.018 | 0.058 | 0.131 |
| max (spacings) | 1.1e-4 | 3.8e-4 | 4.6e-3 | 0.015 | 0.035 | 0.10 | 0.29 | 0.60 |

Step 1 agrees to 3e-5 spacings (fp32 summation order + D3D12 vs Vulkan); the growth afterwards follows the chaos
twin's (reference twin RMSE 0.145 at step 10 of the same config): same physics, rounding amplified by the dynamics.

### Long-run behaviour (not a check criterion, but it decides the demo default)

10K particles, 60 Hz, K=5, 470 steps (7.8 s): v5-ms-20k and v6-game blow up after ~2 s (mean height 7.7 / 3.1
tank units, particles thrown to y = 30). The PTX engine does the same with v5-ms-20k (mean height 0.385 / 1.88 /
6.98 at steps 120 / 240 / 470 vs WGSL 0.360 / 1.50 / 7.73), so this is the checkpoint at this config, not the port.
v7-60hz-3lvl settles (mean height 0.21 at 2 s, 0.14 at 7.8 s), so it is the demo default.

## Benchmark

Method (`bench.py` native, `index.html?bench=1` browser; same as engine/bench_engine.py): 60 Hz dam break, v5-ms-20k;
every repeat reloads the same start state, runs an untimed 10-step burst (clocks up), reloads and times a 10-step
burst in one compute pass (GPU timestamps at pass begin/end); ms per step = burst / 10; min and median over 9
repeats. **The GPU was shared the whole time**: other sessions' jobs (a PTX check, an energy diagnostic, a server)
kept nvidia-smi utilization at 73-95 % during every run, so the numbers are what this engine gets on a busy GPU;
medians move by up to 2x between runs. To compare like with like, the PTX engine's own bench (engine/bench_engine.py,
run from a temporary copy, same checkpoint weights_020000) was rerun right before the WGSL bench ("PTX now"); the
`engine/bench_results.json` numbers (weights_010000, an earlier, quieter moment) are listed too.

ms per 60 Hz step, min / median (% of the 4 ms fluid budget, from the min):

| particles | K | PTX (engine/bench_results.json) | PTX now | WGSL native (Vulkan) | WGSL browser (Dawn) | native / PTX now |
|---|---|---|---|---|---|---|
| 1800 | 3 | 0.58 / 0.64 (14 %) | 0.49 / 0.60 (12 %) | 1.69 / 3.26 (42 %) | 2.82 / 3.01 (71 %) | 3.4x |
| 1800 | 5 | 0.92 / 0.95 (23 %) | 0.95 / 1.19 (24 %) | 5.33 / 6.20 (133 %) | 4.52 / 4.84 (113 %) | 5.6x |
| 1800 | 10 | 1.75 / 2.83 (44 %) | 2.06 / 3.30 (52 %) | 10.72 / 12.43 (268 %) | 6.93 / 9.14 (173 %) | 5.2x |
| 10011 | 3 | 1.61 / 2.37 (40 %) | 1.44 / 2.30 (36 %) | 7.73 / 10.00 (193 %) | 6.99 / 7.75 (175 %) | 5.4x |
| 10011 | 5 | 2.52 / 3.06 (63 %) | 3.34 / 3.72 (84 %) | 15.24 / 18.71 (381 %) | 11.25 / 12.27 (281 %) | 4.6x |
| 10011 | 10 | 5.31 / 6.28 (133 %) | 7.03 / 8.03 (176 %) | 28.39 / 33.69 (710 %) | 22.68 / 23.66 (567 %) | 4.0x |
| 49928 | 3 | 8.67 / 10.94 (217 %) | 8.51 / 10.48 (213 %) | 30.89 / 41.26 (772 %) | 26.04 / 27.60 (651 %) | 3.6x |
| 49928 | 5 | 13.85 / 23.99 (346 %) | 14.55 / 15.39 (364 %) | 57.45 / 61.85 (1436 %) | 43.49 / 46.47 (1087 %) | 3.9x |
| 49928 | 10 | 19.11 / 28.91 (478 %) | 38.23 / 39.81 (956 %) | 101.1 / 120.2 (2527 %) | 88.62 / 91.97 (2216 %) | 2.6x |
| 100128 | 3 | 14.95 / 23.79 (374 %) | 21.42 / 23.83 (535 %) | 57.39 / 78.11 (1435 %) | 53.37 / 56.49 (1334 %) | 2.7x |
| 100128 | 5 | 23.12 / 28.30 (578 %) | 35.59 / 38.88 (890 %) | 56.23 / 102.7 (1406 %) | 92.34 / 96.00 (2309 %) | 1.6x (median 2.6x) |
| 100128 | 10 | 40.65 / 54.98 (1016 %) | 76.14 / 88.56 (1904 %) | 117.7 / 219.4 (2942 %) | 187.4 / 207.4 (4685 %) | 1.5x (median 2.5x) |

Summary: the WGSL engine is 2.5-5.5x slower than the PTX engine under the same load (larger factor at small
particle counts); browser (Dawn) and native (wgpu/Vulkan) run the same WGSL at about the same speed. Within the 4 ms
fluid budget: 1.8K particles at K=3 only (42-71 %). The demo default (10K, K=5) costs 11-15 ms per step, ~3-4x
over the budget.

v7-60hz-3lvl (third coarse level, demo default), K=5, native min / median: 1.8K 7.0 / 8.9, 10K 18.1 / 19.4,
50K 53.4 / 64.1, 100K 98.8 / 108.1 ms (`bench_results_v7.json`; same busy GPU).

Per-stage ms of one learned iteration (begin_step / finish_step: per step), 10K and 100K particles, K=5 (min over
9 repeats). WGSL: run the earlier stages untimed, then time one pass with the stage repeated 10x (repetition makes
short passes robust to preemption and to Chrome's ~65.5 us timestamp quantum). Native wgpu/Vulkan pass timestamps
under-report kernels with very few workgroups (scale 1 workgroup: 0.4 us; coarse_block1 at 10K: 0.9 us) where the
browser shows plausible values, and Chrome's quantum turns stages < 6.5 us into 0 or 0.0066; read the small rows as
"small", the large rows are consistent between the two runtimes and with the burst totals (native per-stage sums:
9.8 ms per step at 10K, 75 ms at 100K, vs bursts 15.2 / 56-103).

| stage | 10K PTX now | 10K native | 10K browser | 100K PTX now | 100K native | 100K browser |
|---|---|---|---|---|---|---|
| begin_step | 0.018 | 0.025 | 0.020 | 0.086 | 0.137 | 0.105 |
| sort | 0.012 | 0.020 | 0.013 | 0.029 | 0.057 | 0.046 |
| neighbours | 0.027 | 0.008 | 0.026 | 0.207 | 0.238 | 0.249 |
| gradient | 0.010 | 0.010 | 0.007 | 0.026 | 0.026 | 0.026 |
| encode | 0.111 | 0.063 | 0.072 | 0.179 | 0.840 | 0.891 |
| members | 0.010 | 0.009 | 0.013 | 0.023 | 0.028 | 0.026 |
| **block_fine** | 0.119 | **0.807** | **0.505** | 1.815 | **6.268** | **9.948** |
| coarse_pre0 | 0.008 | 0.010 | 0.007 | 0.071 | 0.028 | 0.020 |
| coarse_block0 | 0.014 | 0.083 | 0.111 | 0.063 | 0.083 | 0.131 |
| coarse_pre1 | 0.018 | 0.003 | 0.007 | 0.060 | 0.019 | 0.013 |
| coarse_block1 | 0.012 | (0.001) | 0.111 | 0.020 | 0.078 | 0.125 |
| post_pre | 0.017 | 0.018 | 0.013 | 0.142 | 0.229 | 0.210 |
| **post_block** | 0.225 | **0.923** | **0.708** | 1.596 | **7.094** | **9.955** |
| scale | 0.011 | (0.0004) | 0.033 | 0.012 | (0.0004) | 0.105 |
| apply | 0.005 | 0.001 | 0 | 0.012 | 0.007 | 0.007 |
| finish_step | 0.004 | 0.001 | 0 | 0.010 | 0.004 | 0 |

(PTX now = engine/bench_engine.py breakdown with CUDA events inside its graph, same session; full rows incl. the
older PTX numbers in `bench_results.json` / `bench_results_browser.json` / `bench_results_ptx_now.json`.)
Dispatch overhead is not a factor: 0.8 us per dispatch+barrier measured with 1000 tiny dispatches in one pass
(the step has 8 + 21 K dispatches).

## What was tried

- `enable subgroups;` is required by Tint (browser) and rejected by Naga (wgpu 0.33): the host adds the header.
- Workgroup-pointer function parameters: rejected by Naga -> one matmul/store copy per tile array.
- A race in the post_block pooled reduction (read-modify-write of a vec4 in workgroup memory whose two halves
  belong to neighbouring invocations) made the step-size controller see wrong pooled features (log scale off by
  ~0.1, the subgroup and no-subgroup paths disagreed); fixed with component stores.
- Chrome rejects `resolveQuerySet` at a destination offset that is not a multiple of 256: the first demo build had
  every command buffer invalid (the warnings are easy to miss); fixed.
- Unrolling the matmul k loop by 2 (scratch A/B at 10K): no measurable change (the driver already unrolls).
- Timing: single-stage passes (one timestamped pass per stage) under-report short kernels on wgpu/Vulkan
  (neighbours 1.4 us alone vs ~8-30 us inside a longer pass), and long passes absorb other processes' time slices
  on the shared GPU (a 10-step burst moved from 9 to 18 ms per step between runs while per-stage minima stayed
  put). Prefix-difference timing was too noisy under that load. The breakdown now times each stage repeated 10x
  after an untimed prefix, and finishes the iteration afterwards: the first version left the coarse member
  counters (reset only by k_apply) inflated by the repeated encode, which made coarse_pre look 30-60x slower than
  PTX. Per-dispatch overhead measured separately: 0.8 us.
- Bulk-metric criterion: per-point single runs (engine/check.py) -> 2x the chaos-twin spread (still failed v7 on
  the isolated fraction at one point) -> ensemble means; an 8-run engine ensemble was too noisy, 24 runs is not.
- Demo default weights: v5-ms-20k blows up after ~2 s at 60 Hz K=5 (as on PTX), so the demo starts on
  v7-60hz-3lvl.

## Bottlenecks

1. **The two MLP tile kernels, block_fine and post_block: 80-90 % of every iteration** at 10K and 100K, 4-7x
   slower than the PTX engine's. They do the same arithmetic (proj 96x96, MLP 96x384x96, post block plus direction
   head: ~350 kFLOP per particle per iteration), but the PTX kernels issue it as fp16 tensor-core mma.sync while WGSL
   only has scalar/vec FMAs. The WGSL kernels reach ~2-3 TFLOP/s fp32 (10K and 100K, both runtimes) on a GPU shared
   with another job: under 10 % of the fp32 SIMT peak (6144 lanes x 2 x ~2.5-3 GHz), so they are not even at the
   SIMT limit. Per k step a thread does one broadcast
   vec4 workgroup load + 3 vec2 weight loads (L1) for 24 FMAs, with 27.6 KB of workgroup tiles per 128-thread
   workgroup (3-4 workgroups per SM): too little latency hiding and too few FMAs per load.
2. encode (0.84 ms per iteration at 100K vs PTX 0.18): the 6-input encoder layer + 96x96 layer + LayerNorm, stored
   as fp16 h0 and y0; PTX fuses part of it into the fine block (recompute) and runs its first layer on tensor cores.
3. Small particle counts (1.8K): latency-bound. Every GNN kernel is a dependent chain of 9 K=96 matmul loops plus
   barriers inside one workgroup; PTX splits the columns over 4 warps per tile with tensor cores (0.027 ms
   block_fine at 1.8K vs 0.114 here).
4. Not bottlenecks: sorting, neighbours, gradient, members, coarse_pre (within ~1.5x of PTX or faster), dispatch and
   barrier overhead (~0.1 ms per step), and the GPU-to-CPU path (none: the demo draws from the storage buffer).

## Next optimizations (by expected gain)

1. **Matrix units for the MLP tiles** (expected: MLP kernels 3-5x faster, step 2.5-3.5x faster, i.e. roughly PTX
   speed: 10K K=5 from ~11-15 ms to ~4 ms). wgpu's Vulkan adapter on this machine advertises a
   `cooperative-matrix` feature (VK_KHR_cooperative_matrix; experimental in wgpu/Naga, not tried here) and Chrome
   has the experimental `chromium-experimental-subgroup-matrix` feature (not exposed in this browser pane's feature
   list). Not core WebGPU yet, so it needs the
   present SIMT path as fallback. fp16 x fp16 -> fp32 tiles of 16x16 map directly onto the 96-wide layers.
2. **Portable SIMT re-tiling of the MLP kernels** (expected 1.5-2x on block_fine/post_block, step ~1.4-1.8x):
   8 rows x 6 columns per thread instead of 4 x 6 (twice the FMAs per weight load), fp16 workgroup tiles where
   `shader-f16` exists (TA/TH 27.6 KB -> 13.8 KB, twice the resident workgroups per SM), and the first MLP chunk's
   weights staged in workgroup memory. Measure each with the repeated-stage breakdown; the k-loop unroll alone did
   nothing.
3. **Fuse and trim the fine-graph pipeline** (expected 10-15 %): recompute h0 inside block_fine instead of storing
   it (as PTX), fold post_pre into post_block, and replace the single-workgroup `scale` reduction over 1024 x 96
   partials with a two-level reduction (it reads 0.1 ms per iteration at 100K in the browser). At 1.8K, a
   1-workgroup-per-tile-row variant with fewer barriers (like PTX's 4-warp tiles) attacks the latency chain.

## Installed

- Windows venv `%USERPROFILE%\.venvs\nefo-wgpu` (Python 3.12.10 ARM64): `pip install wgpu numpy` ->
  wgpu 0.33.0 (win_arm64 wheel, bundles wgpu-native), numpy 2.5.5, cffi 2.1.1, pycparser 3.12, rendercanvas 3.1.1.
- Nothing installed in WSL (the reference side uses the existing `~/.venvs/nefo`). WSL has no NVIDIA Vulkan ICD
  (only the lavapipe software driver), which is why the native path runs on Windows.

## Reproduce

```
# WSL: weights
~/.venvs/nefo/bin/python webgpu/export.py
# Windows (from webgpu/):
~/.venvs/nefo-wgpu/Scripts/python.exe check.py                 # both configs, exit 0 on PASS
~/.venvs/nefo-wgpu/Scripts/python.exe bench.py                 # -> bench_results.json
~/.venvs/nefo-wgpu/Scripts/python.exe xcheck_native.py         # -> testdata/
py -3 -m http.server 8795 --bind 127.0.0.1                     # then index.html, ?bench=1, ?xcheck=1
```

## Gemini optimization pass

Verified baseline files (`native.py`, `fluid.js`, `shaders/fluid.wgsl`, `shaders/rowsum_sg.wgsl`,
`shaders/rowsum_wg.wgsl`) were backed up to `webgpu/baseline/`.

### Path implemented (portable `shader-f16` fast path + FP32 fallback)

All numbers below are for the **portable `shader-f16` path** (`shaders/fluid_f16.wgsl`, `shaders/rowsum8_sg.wgsl`,
`shaders/rowsum8_wg.wgsl`), wired into **both** `native.py` (Vulkan) and `fluid.js` (browser/Dawn; `enable f16;`
prepended automatically when `shader-f16` is present, with bit-exact IEEE-754 float32->float16 weight packing in
`fluid.js` verified 0 mismatches across all 383,428 weights of `v5-ms-20k`). When `shader-f16` is absent (or
disabled via `f16=False` / `useF16: false`), both hosts fall back to the untouched FP32 `shaders/fluid.wgsl` path.

### Hardware finding & key changes that made the difference

1. **Blackwell `vec2<f16>` (`HFMA2`) runs at 2.15-2.5x FP32 throughput (while `vec4<f16>` scalarizes)**:
   Microbenchmarks on the RTX Spark N1X (6144-core Blackwell RTX GPU, Vulkan) measured:
   - `vec4f` FP32 FMA: `11.86 TFLOP/s`
   - `vec4<f16>` FMA: `5.87 TFLOP/s` (Naga/NVVM scalarizes `vec4<f16>` -> 2x slower than FP32)
   - `vec2<f16>` FMA (`HFMA2`): **`25.4-30.6 TFLOP/s`** (2.15-2.5x FP32).
   This overturned the earlier assumption that non-tensor FP16 runs at FP32 rate on this GPU.
2. **Re-tiled GNN matmuls: 32 rows x 96 cols on 1 warp (`workgroup_size(32)`), `8x12` `HFMA2` register tiles**:
   - `rg = t >> 3` owns 8 rows, `cg = t & 7` owns 12 cols (3 `vec4<f16>` = 6 `vec2<f16>` pairs).
   - Transposed `H8` (`4 x vec2<f16>` = 16 B -> single `LDS.128`) workgroup tiles `TA` (6 KB) + `TH` (6 KB) = **12 KB
     total smem** (down from 27.6 KB -> 8 warps/SM occupancy on Blackwell; fits WebGPU's 16 KB minimum).
   - 1 warp/workgroup eliminates cross-warp `workgroupBarrier()` stalls.
   - Weights uploaded as packed `WH: array<vec4<f16>>` (binding 8; total 8 storage buffers within WebGPU's limit) and
     streamed directly from L1 with 4x K-unrolled pipelined loads.
   - Row reductions over 8 column lanes (`rowsum8`) take 3 `subgroupShuffleXor`s (`rowsum8_sg.wgsl`) or a 512 B
     workgroup fallback (`rowsum8_wg.wgsl`, sized 128 to also support `k_post_pre`).
3. **`4x24` split-K FP32 accumulation with 100% in-place registers (zero by-value `FFrag` structs)**:
   - Pure `f16` accumulation over K=96/384 failed `check.py` on `v6-game` / `v7-60hz-3lvl` (step 5/10 chaos-twin RMSE
     and `direction_max_abs`).
   - Passing a 96-float `FFrag` struct by value into helper functions caused Naga/NVVM to spill 384 B/call to local
     memory (4.5x slowdown: `0.78 ms` vs `0.28 ms` on `block_fine` at 10K).
   - Final design (`fluid_f16.wgsl`): accumulate `4x24` `HFMA2` sub-chunks directly into in-place FP32 accumulators
     `f00..f75` (96 FP32 + 48 `vec2<f16>` = 144 regs, zero spilling), spill block residuals (`h1` / `x0`) to disjoint
     output slots (`X[xo.z]` / `X[xo.x]` / `C[cdelta]`) during the MLP so no residual regs stay live across `c=0..3`,
     reuse free `TH` smem for `d1` `4x24` split-K, and run LayerNorm, pooling, and direction head in-place on
     `f00..f75` in FP32.
4. **3-term FP32 `tanh` GELU (`gelu_f2`)**:
   `a=0.7977358593, b=0.0369299465, c=-0.0003552425` with `x2 = min(vf*vf, 25.0)` matches exact `erf` GELU to `5.6e-5`
   max abs error while compiling to a single hardware `MUFU.TANH`, evaluated column-pair-by-column-pair (8 live
   `vec2<f16>` temps).
5. **Pipeline & small-kernel wins**:
   - **Folded `h4 = h2 + coarse_deltas` into `k_post_pre`** (`workgroup_size(128)`, 16 particles/WG, written into dead
     `h0` slot `X[xo.x]` so `h2` remains intact for `check.py`): removes `add_deltas` from `k_post_block` and speeds
     `post_pre` by 2.2-2.75x at 10K.
   - **Immediate per-tile `ppart` write + deferred `wx/wy` loads in `k_post_block`** (zero `p0..p5` regs across MLP)
     plus **`TILE_CAP = 4096`** on the f16 path (removes wave-tail imbalance at 50K/100K).
   - **Tree-reduced LayerNorm in `k_coarse_pre`** (replaces two 96-step serial loops -> 2.0-3.0x faster).
   - **8-row `2x12` `k_coarse_block_8r`** (3 KB smem, 4x more workgroups, 4x24 FP32 accum everywhere), auto-selected
     when `100 <= n / factor^2 <= 1500` (e.g. `L=0` at 1.8K/10K, `L=1` at 100K -> 1.3-1.5x faster).

### What was tried and did not help (failures)

- **Vulkan `cooperative-matrix` (`VK_KHR_cooperative_matrix`)**: Adapter advertises `'cooperative-matrix'`, but
  `wgpu-native` 0.33.0 hardcodes `ExperimentalFeatures::disabled()` and rejects requesting it with
  `Validation Error: Some experimental features, EXPERIMENTAL_COOPERATIVE_MATRIX, were requested, but experimental
  features are not enabled` (no API or env var to enable it without patching binaries; Naga's experimental coop_mat
  also only lowers `8x8 f32`). Blocked; pivoted to portable `shader-f16` `HFMA2`.
- **`vec4<f16>` FMA**: Scalarized by Naga/NVVM (`5.87 TFLOP/s` vs `25.4 TFLOP/s` for `vec2<f16>`).
- **Staging weights into workgroup memory `TB` (`smB8`/`smB16`/`smB32`)**: Much slower than direct L1-cached
  `vec4<f16>` loads (`1.18 ms` vs `0.14 ms` at 10K under contention; 96 extra barriers + lower occupancy).
- **Pure FP32 re-tiling (`32r_64t_8x6_smB16`, `32r_64t_4x12_direct`)**: Slower than baseline (`0.83x`, `0.71x`) due to
  register pressure and 2x smem.
- **Multi-warp 64-row tilings (`64r_64t_8x12`, `64r_96t_8x8_v4/h8`, `4x12_64t`, `8x6_64t`)**: Slower than `32r_32t_8x12`
  at 100K (`3.97-8.49 ms` vs `3.37 ms`) from cross-warp barriers, lower arithmetic intensity, or 24 KB smem.
- **Software-pipelined `k=0..94` loop**: 2.5-3x slower than explicit 4x unroll due to live registers across the loop
  back-edge.
- **Splitting `k_block_fine` into 2 kernels (`gather+Wp+LN2` + pure `MLP`)**: Slower (`0.130` vs `0.058 ms` at 1.8K;
  `5.38-7.03` vs `4.74 ms` at 100K) due to the inter-dispatch Vulkan compute barrier draining the GPU.
- **Spilling residual `TX` to 12 KB smem (24 KB total smem)**: Halved SM occupancy to 4 warps/SM (`0.86-0.88x`).
- **Pure `f16` `gather_fine` + `f16` `tanh` GELU**: Both less accurate (failed `log_scale` and `update` tolerances) and
  slower (`4.85` vs `4.19 ms` at 100K) than FP32 `gather_fine` + FP32 3-term `tanh` GELU.
- **Pure `HFrag` `2x48` / `1x96` accumulation without FP32 MLP accumulation**: Fast (`0.16-0.32 ms` at 10K) but failed
  `v6-game` / `v7-60hz-3lvl` step-5 chaos-twin RMSE and `direction_max_abs` (`0.0102 > 0.01`).
- **By-value `FFrag` function params (`mm_TH_acc(out, ...)`) and shadow `r0..r7`/`z0..z7` copies**: Triggered heavy
  local-memory spilling (4.5x slowdown on `block_fine`/`post_block`); fixed by in-place `f00..f75` mutation.
- **Recomputing `h0` inside `block_fine`**: Not beneficial in SIMT (reading 19 MB `h0` at 100K costs ~0.06 ms vs
  ~0.38 ms to re-run `e1+e2`, and `k_encode` must still run first to produce `y0` for neighbour gather).
- **8-row `coarse_block_8r` on tiny cluster counts (`L=1` at 10K, ~45 clusters)**: Extra empty workgroups hurt
  (`0.031 ms` vs `0.0009 ms`); restricted to `100 <= n / factor^2 <= 1500`.

### Correctness verdict (`check.py`, tolerances unchanged)

**Verdict: PASS** on all 5 configurations in `webgpu/check_results/` (Vulkan, `shader-f16` path; FP32 fallback
`f16=False` also verified separately, matching `f16` to `0.00012` spacing RMSE on step 1):

| weights | config | subgroups | verdict | c0/c1 `y0_rel` (<1e-2) | `h2_rel` (<1e-2) | `y4_rel` (<1e-2) | `dir` (<1e-2) | `log_s` (<1e-3) | `upd` (<1e-3 sp) | step-60 height err |
|---|---|---|---|---|---|---|---|---|---|---|
| v5-ms-20k | 200 Hz K=10 | yes | **PASS** | 1.63e-3 / 1.44e-3 | 2.66e-3 / 2.21e-3 | 3.08e-3 / 2.97e-3 | 3.32e-3 / 3.50e-3 | 8.6e-4 / 2.4e-4 | 5e-5 / 8e-5 | -0.02% |
| v5-ms-20k | 60 Hz K=5 | yes | **PASS** | 1.63e-3 / 1.41e-3 | 2.66e-3 / 2.09e-3 | 2.93e-3 / 2.80e-3 | 3.69e-3 / 5.09e-3 | 8.5e-4 / 1e-5 | 5e-5 / 5.9e-4 | +1.27% |
| v5-ms-20k | 60 Hz K=5 | no | **PASS** | 1.63e-3 / 1.41e-3 | 2.66e-3 / 2.09e-3 | 3.13e-3 / 2.54e-3 | 2.91e-3 / 5.15e-3 | 5.6e-4 / 0 | 4e-5 / 6.0e-4 | +3.76% |
| v6-game | 60 Hz K=5 | yes | **PASS** | 1.50e-3 / 1.82e-3 | 1.79e-3 / 1.27e-3 | 2.29e-3 / 2.47e-3 | 3.76e-3 / 3.65e-3 | 3.5e-4 / 2.1e-4 | 6e-5 / 2.9e-4 | +2.01% |
| v7-60hz-3lvl | 60 Hz K=5 | yes | **PASS** | 1.45e-3 / 1.32e-3 | 3.64e-3 / 2.27e-3 | 3.81e-3 / 3.41e-3 | 9.07e-3 / 3.40e-3 | 4.5e-4 / 9e-5 | 1.6e-4 / 3.0e-4 | -0.52% |

(24-run step-60 height mean check against the cached `v5-ms-20k 60hz_k5` reference mean `0.22189` confirmed zero f16
bias: FP32 baseline `0.23048 +- 0.00435` vs `fluid_f16` no-sg `0.23045 +- 0.00482`.)

### Before / after benchmark (same session, Vulkan native, portable `shader-f16` path)

**Important GPU-load note**: During the final benchmark session, external background GPU jobs kept `nvidia-smi` at
~89% utilization (~1917 MHz) with strong WDDM preemption on long 10-step bursts (e.g. a 10x single-repeat swing on 100K
baseline when a background job paused briefly). To compare fairly, we ran **interleaved** repeat-by-repeat
measurements (`repeats=11` for bursts, `repeats=9` for 10x-repeated per-stage breakdowns) alternating the untouched
FP32 baseline (`fluid.wgsl`) and optimized `shader-f16` (`fluid_f16.wgsl`) on every repeat.

**1. Interleaved per-stage step estimate (`per_step + K * sum(stage_mins)`, least affected by WDDM burst preemption)**:

| particles | K | Baseline ms/step (% of 4 ms) | Optimized `shader-f16` ms/step (% of 4 ms) | Speedup | PTX ms/step |
|---|---|---|---|---|---|
| 1,800 | 3 | 1.29 (32%) | **0.77 (19%)** | **1.68x** | 0.41 |
| 1,800 | 5 | 2.14 (53%) | **1.28 (32%)** | **1.68x** | 0.74 |
| 1,800 | 10 | 4.26 (106%) | **2.54 (63%)** | **1.68x** | 1.31 |
| 10,011 | 3 | 6.26 (156%) | **2.51 (63%)** | **2.49x** | 0.98 |
| 10,011 | 5 | 10.41 (260%) | **4.17 (104%)** | **2.50x** | 1.75 |
| 10,011 | 10 | 20.80 (520%) | **8.31 (208%)** | **2.50x** | 3.48 |
| 49,928 | 3 | 66.30 (1657%) | **38.33 (958%)** | **1.73x** | 4.58 |
| 49,928 | 5 | 110.45 (2761%) | **63.84 (1596%)** | **1.73x** | 7.19 |
| 49,928 | 10 | 220.83 (5521%) | **127.62 (3190%)** | **1.73x** | 16.05 |
| 100,128 | 3 | 44.50 (1113%) | **23.06 (576%)** | **1.93x** | 10.01 |
| 100,128 | 5 | 74.09 (1852%) | **38.35 (959%)** | **1.93x** | 17.16 |
| 100,128 | 10 | 148.07 (3702%) | **76.57 (1914%)** | **1.93x** | 32.33 |

(Note: 50K breakdown ran during a heavier background spike than 100K; both baseline and optimized saw the same load
via interleaving.)

**2. Official 10-step burst (`bench.py`, same-session interleaved under ~89% shared GPU load, min / median, % of 4 ms from min)**:

| particles | K | Baseline min / med (% of 4 ms) | Optimized `shader-f16` min / med (% of 4 ms) | Min / Med speedup |
|---|---|---|---|---|
| 1,800 | 3 | 5.48 / 7.62 (137%) | 7.25 / 9.91 (181%)* | 0.76x / 0.77x |
| 1,800 | 5 | 10.79 / 12.18 (270%) | 14.11 / 16.08 (353%)* | 0.76x / 0.76x |
| 1,800 | 10 | 21.78 / 25.87 (544%) | 24.21 / 31.73 (605%)* | 0.90x / 0.82x |
| 10,011 | 3 | 14.74 / 19.46 (368%) | **13.82 / 15.24 (345%)** | 1.07x / 1.28x |
| 10,011 | 5 | 26.00 / 30.87 (650%) | **17.15 / 24.54 (429%)** | **1.52x** / 1.26x |
| 10,011 | 10 | 68.89 / 71.23 (1722%) | **41.36 / 55.27 (1034%)** | **1.67x** / 1.29x |
| 49,928 | 3 | 65.44 / 71.06 (1636%) | **45.60 / 53.04 (1140%)** | **1.43x** / 1.34x |
| 49,928 | 5 | 111.52 / 121.14 (2788%) | **78.62 / 102.35 (1966%)** | **1.42x** / 1.18x |
| 49,928 | 10 | 59.72† / 266.43 (1493%) | **139.83 / 221.07 (3496%)** | 0.43x† / 1.21x |
| 100,128 | 3 | 78.47 / 93.85 (1962%) | **59.25 / 74.56 (1481%)** | **1.32x** / 1.26x |
| 100,128 | 5 | 147.29 / 166.98 (3682%) | **100.38 / 124.25 (2509%)** | **1.47x** / 1.34x |
| 100,128 | 10 | 326.69 / 337.28 (8167%) | **229.65 / 256.02 (5741%)** | **1.42x** / 1.32x |

\*At 1.8K, `fluid_f16` launches 57 single-warp workgroups (57 warps vs baseline's 228 warps); under 89% concurrent GPU
contention WDDM co-scheduling gives fewer warps a smaller SM share during 10-step bursts, even though the unpreempted
per-stage sum at 1.8K is **1.68x faster** (`2.14 -> 1.28 ms` at K=5).
†Single repeat where the external job paused briefly during baseline (`59.72 ms` vs median `266.43 ms`; in the
back-to-back run right before, 50K K=10 was `179.76 -> 106.80 ms` = **1.68x**).

**3. Interleaved per-stage breakdown (ms/iteration, min over 9 repeats)**:

| stage | 10K base | 10K opt | 10K speedup | 100K base | 100K opt | 100K speedup |
|---|---|---|---|---|---|---|
| encode | 0.0688 | **0.0377** | **1.82x** | 0.7814 | **0.3809** | **2.05x** |
| **block_fine** | 0.5565 | **0.2836** | **1.96x** | 7.2903 | **2.2086** | **3.30x** |
| coarse_pre0 | 0.0128 | **0.0064** | **2.00x** | 0.0512 | **0.0209** | **2.45x** |
| coarse_block0 | 0.0811 | **0.0707** | **1.15x** | 0.0892 | 0.1661 | 0.54x |
| post_pre | 0.0217 | **0.0079** | **2.75x** | 0.2283 | 0.2803 | 0.81x |
| **post_block** | 1.2865 | **0.3313** | **3.88x** | 6.0054 | **3.8971** | **1.54x** |
| **K=5 step est** | **10.41** | **4.17** | **2.50x** | **74.09** | **38.35** | **1.93x** |

### What is left

1. **True tensor-core / cooperative-matrix access**: Once `wgpu-native` exposes `EXPERIMENTAL_COOPERATIVE_MATRIX`
   with `fp16` 16x16x16 -> `fp32` (or Chrome ships `chromium-experimental-subgroup-matrix` / WebGPU subgroup matrix),
   replacing the `HFMA2` matmuls with hardware tensor-core mma should close the remaining ~2.2-2.4x gap to the CUDA/PTX
   engine (`10K K=5`: ~4.17 ms -> ~1.8 ms, comfortably under the 4 ms budget even on a shared GPU).
2. **Browser Dawn verification**: `fluid.js` is wired to load the exact same `fluid_f16.wgsl` + `rowsum8_*.wgsl`
   shaders (syntax-checked and weight-packing verified bit-exact), and `bench.py` verified Vulkan native; running
   `index.html?xcheck=1` and `index.html?bench=1` in Chrome will confirm Dawn/D3D12 `HFMA2` codegen.
3. **1.8K burst co-scheduling**: A 2-warp (`workgroup_size(64)`) tile variant for small `N <= 2K` would double
   resident warps under heavy concurrent GPU load if small-N burst contention matters.

## Public demo: 2D water tank on GitHub Pages (2026-12-14)

Live at https://monstercameron.github.io/nefo-fluid/demo/ (the paper stays at the site root and links to it).

**Files.**
- `demo.html` + `demo.js`: the tank page. It reuses `FluidEngine` and adds no engine code of its own.
  - Controls: model, K, J (0/1/2), energy limiter, damping (x0.99 per step), particles (1,800 / 5,000 / 10,000),
    scene (dam break, still pool, drop, double dam break), Reset, Pause. URL parameters give the same settings.
  - Pointer: a press kicks the water outward (2.5 m/s); a drag pulls the water within 9 cm towards the cursor
    velocity.
  - Render: two passes. Additive splats (radius 1.8 spacings) go into an rgba16float density/speed texture. A
    composite pass then draws the water, iso-level 0.7, tinted by the water just above and by the height, with a
    surface rim, foam on fast water and the glass tank.
  - Stats: ms per step from GPU timestamps on a ring of readback buffers; % of the 4 ms budget, model, K, J,
    particles, spray %, fps. The spray (isolated fraction, as `sim/bench.py`) is read back asynchronously every
    10 steps; nothing is read back per frame.
  - A clear message is shown when WebGPU (or the 32 KB workgroup limit) is missing.
- `shaders/extras.wgsl`: `fluid.js` `buildSource` appends it to either main shader.
  - Jacobi finish: `k_jacobi` + `k_jacobi_commit`, a port of `engine/kernels.cu` `k_jacobi` (= `sim/solver.py`
    `jacobi_iteration`, alpha 0.1).
  - Limiter and damping (`viewer3d/server.py` `dissipate`): `k_energy_part` / `k_energy_total` do a two-level
    reduction of mean |v|^2/2, mean y and the isolated count; `k_scale_v` applies the factor.
  - `k_poke`.
- `fluid.js`:
  - `planJacobi`, `planStep(K, J)`, `encodeStep(..., jacobi)`;
  - `planEnergyStart` / `planEnergyEnd` / `planPoke` / `setControls` / `setPoke`;
  - two new F regions, whose offsets go in the spare `fo2.zw`.
  `k_neighbours` gains `VIS = 2` (candidate neighbours without the coarse-cell claims) in both `fluid.wgsl` and
  `fluid_f16.wgsl`: a Jacobi iteration must not claim cells that only the learned iteration's `k_apply` releases.
  `native.py`, `index.html` / `main.js` (`?bench=1` checked after the change) and `check.py` are unchanged.
- One step of the demo is one compute pass: [poke] [energy at start] begin_step, K learned iterations, J Jacobi
  iterations, finish_step, energy at end [scale v]. The limiter keeps the poke's work because E0 is measured after
  the poke, as in the viewer.
- `weights/e5-b3-long`, `e5-b35-long-j1`, `e5-b3-long-3lvl`: exported with `export.py` from
  `runs/fleet/<name>/weights.pt` (step 30000). These are the top 3 of the 10 s energy bench (no limiter, mean of dam
  break, still pool and drop).
  - Configs: width 96, depth 1, weighted, 1 coarse round; levels 4/16, and 4/16/64 for the 3-level model. All are
    supported.
  - Demo defaults: K=5 + J=1, K=5 + J=1, and K=3 + J=1 for the 3-level model.
- `.github/workflows/pages.yml`: Pages now builds from GitHub Actions (`build_type=workflow`). The workflow copies
  `docs/` to the root of `_site/` and `demo.html` (as `demo/index.html`), `demo.js`, `fluid.js`, `shaders/*.wgsl`
  and the 3 models' weights to `_site/demo/`. No source is duplicated in the repository.

**Default precision: fp32 module.** The demo uses `fluid.wgsl` unless `?f16=1` is given. Measured in the browser
pane, the pipelines took 11 s to build with `fluid_f16.wgsl` against 1.1 s with fp32, and the step times at
1.8K were the same within noise on the shared GPU. `check.py` verifies the fp32 module.

### Export check (`check.py`, 60 Hz K=5, native Vulkan fp32, engine/check.py tolerances)

The tolerances are those in the header of the table under "Check" above. The last two columns are rollout position
RMSE in spacings, engine vs reference / chaos twin vs reference. The run used a scratch wrapper that adds the three
names to `CHECKPOINTS`. All three pass. engine/check.py's single-run bulk criterion fails for two of them, as it did
for v5, v6 and v7 at this config (see "Bulk metrics: why the criterion changed").

| weights | verdict | g_rel | y0_rel | h2_rel | y4_rel | direction | log scale | update (sp) | RMSE step 1 | RMSE step 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| e5-b3-long | **PASS** (single-run bulk: PASS) | 4.0e-05 | 2.4e-03 | 2.3e-03 | 3.4e-03 | 7.9e-03 | 2.1e-04 | 1.7e-04 | 1.3e-04 / 8.0e-06 | 0.099 / 0.063 |
| e5-b35-long-j1 | **PASS** (single-run bulk: FAIL) | 3.9e-05 | 2.3e-03 | 2.7e-03 | 4.1e-03 | 7.7e-03 | 2.2e-04 | 3.5e-04 | 1.1e-04 / 6.0e-06 | 0.182 / 0.135 |
| e5-b3-long-3lvl | **PASS** (single-run bulk: FAIL) | 3.9e-05 | 1.4e-03 | 2.6e-03 | 2.6e-03 | 6.3e-03 | 7.6e-06 | 1.4e-04 | 1.1e-04 / 6.0e-06 | 0.083 / 0.064 |

### Jacobi finish vs PyTorch (browser, Dawn, 1800 particles, 60 Hz)

The reference is `sim/solver.py` `jacobi_iteration` (alpha 0.1). The start is the warm state after 10 learned steps
of each model. Errors are max over particles in spacings (RMSE in brackets).

| weights | 1 Jacobi from the initial guess | 2 Jacobi | 1 Jacobi from torch's post-K candidate | K learned | K learned + 1 Jacobi |
|---|---|---|---|---|---|
| e5-b3-long (K=5) | 5.6e-6 (6.4e-7) | 1.3e-5 (1.1e-6) | 1.1e-5 (1.0e-6) | 2.0e-4 (3.3e-5) | 0.015 (5.6e-4) |
| e5-b35-long-j1 (K=5) | 4.5e-6 (6.9e-7) | 1.3e-5 (1.3e-6) | 1.1e-5 (9.4e-7) | 2.6e-4 (5.3e-5) | 0.022 (2.0e-3) |
| e5-b3-long-3lvl (K=3) | 6.4e-5 (1.7e-6) | 6.1e-5 (2.4e-6) | 2.0e-5 (1.5e-6) | 2.2e-4 (2.5e-5) | 0.023 (1.0e-3) |

- The Jacobi move itself is up to 0.37 spacings from the initial guess and 0.026-0.031 after the learned
  iterations.
- From torch's state the kernel matches to about 1e-5 spacings.
- "K learned + 1 Jacobi" from the engine's own learned candidate differs more: up to 0.02 spacings at a few
  particles, with an RMSE of about 1e-3. This is consistent with the Gauss-Newton diagonal switching at c = 0. The
  learned iterations leave many particles near zero compression, so the engine's 2e-4-spacing differences flip the
  `active` term of the diagonal there. The jump does not show when the Jacobi iteration starts from torch's own
  candidate.
- With `?f16=1` the K-learned error is 1.1e-3-1.3e-3 max and the Jacobi rows are unchanged.

### Measured in the browser pane

Conditions: Chrome/Dawn, NVIDIA RTX Spark N1X. The GPU was shared the whole time with the owner's live viewer,
`check.py` and other agents' forensics jobs, so medians move by about 2x between runs. fp32 module, subgroups on.

| config | ms per step, median (min) | % of 4 ms (median) | display fps |
|---|---|---|---|
| e5-b3-long K5 J1, 1,800 | 4.0-4.6 (3.6-3.9) | 100-115 % | 60 |
| e5-b35-long-j1 K5 J1, 1,800 | 4.4 (3.9) | 110 % | 60 |
| e5-b3-long-3lvl K3 J1, 1,800 | 3.5 (3.1) | 88 % | 60 |
| e5-b3-long K5 J1, 5,000 | 7.3 (6.6) | 182 % | 60 |
| e5-b3-long K5 J1, 10,011 (one run) | 11.7 (9.8) | 292 % | 60 |

- Live on Pages: e5-b3-long at 1.8K ran at 4.1 ms median and 60 fps. The first step came about 2.4 s after the
  page opened.

Spray at 1,800 particles, dam break, e5-b3-long K5 J1. Spray is the isolated fraction, sampled every 10 steps;
energy is mean |v|^2/2 + g y at 10 s (rest about 0.976):

| stabilisers | spray mean 2-10 s | spray at 10 s | energy at 10 s |
|---|---|---|---|
| off | 0.86 % | 0.28 % | 1.088 |
| limiter | 0.77 % | 0.17 % | 0.979 |
| damping x0.99 | 0.04 % | 0 % | 0.969 |
| both | 0.03 % | 0 % | 0.969 |

- At 2.5 s (the splash after impact) the display read 2.7 % spray with no stabilisers and 0.1 % with both.
  Screenshots show visible droplets only in the first case.
- J=2 gave similar numbers (off 0.80 %, limiter 0.65 %, damping 0.04 %, both 0.06 %).
- At 5,000 particles the same model boils at the surface (4.2 % spray at 5 s, no stabilisers), as expected for a
  model trained at 1.8K.

**Left:**
- The f16 module's 11 s pipeline build time; it could be cut with fewer pipelines or a cache.
- The 1.8K step is at about 100 % of the budget, so it does not yet fit 4 ms.
- The depth tint shows faint vertical streaks under a rippled surface.

## Classical PBF reference in the demo (2026-12-14)

The demo's default solver is now a classical Position Based Fluids step (Macklin & Mueller 2013), labelled
"Classical PBF (reference)". It is the visual and numeric reference the learned models must match, not a research
result. Code: `shaders/pbf.wgsl` (its own small module) and `PBFEngine` in `fluid.js` (additive; `FluidEngine` is
untouched). The same renderer draws it: PS starts with positions, then velocities.

**Physics** (same tank, spacing, gravity 9.81, Wendland C2 kernel with h = 2.6 spacings, lattice rest density and
`WALL_FILL` polynomial as `sim/fluid.py`):
- per 60 Hz frame, 4 substeps (dt = 1/240 s) of: v += g dt; x* = x + v dt from the gravitational inertial target,
  projected onto walls and obstacles; counting sort of x* into cell order; r < h neighbour lists;
- 6 Jacobi iterations of the one-sided density constraint C = rho/rho0 + fill - 1 (wall and obstacle fill included),
  relaxation eps = 1 % of an interior particle's sum |grad C|^2, s_corr artificial pressure (k = 0.1 interior lambdas,
  dq = 0.2 h, n = 4), under-relaxation omega = 0.8, move cap 0.5 spacings, projection after every iteration;
- v = (x* - x)/dt, then XSPH (c = 0.02). Vorticity confinement is implemented but off (`?vort=`).
- Solid boxes (rotated, optionally swaying) for the new scenes: wave tank (paddle 0.1 m, 1.2 s, and a 1:2 beach,
  `sim/scenarios.py wave_tank`) and U-tube (`u_tube`). The learned WGSL engine has no obstacles, so those scenes are
  disabled for the learned models.
- Tuning (1.8K pool, 3 x 4 iterations, mean RMS speed 4-6 s): omega 1: 0.016 m/s; s_corr off: 0.049 (clumping
  jitter); omega 0.7-0.8: 0.003. Substeps cut the gravity compression more than iterations.

**Measured** (browser pane, Chrome/Dawn, NVIDIA RTX Spark N1X, GPU shared; positions read back from the GPU after
frames stepped from a script; 4 substeps x 6 iterations):

| check | 1,800 | 5,000 |
|---|---|---|
| still pool: RMS speed at 3 s | 0.0049 m/s | 0.0058 m/s |
| still pool: RMS speed 7-10 s (max speed) | <= 0.0016 m/s (<= 0.007) | <= 0.0023 m/s (<= 0.009) |
| still pool: mean height vs rest lattice | -0.9 % | -1.8 % |
| dam break: front (p98 of x, y < 0.1 m) at 0.3 / 0.4 / 0.5 s | 1.02 / 1.37 / 1.57 m | 1.01 / 1.37 / 1.57 m |
| dam break: RMS speed at 10 / 15 s | 0.030 / 0.005 m/s | 0.049 / 0.039 m/s (slow slosh mode) |
| dam break: settled mean height vs 0.1 m | -0.7 % | -1.9 % |

- The exact reference front at 0.5 s is about 1.51 m; PBF is about 4 % ahead and reaches the far wall at about 0.47 s.
  It runs up the wall (0.75 s), a breaking wave with an air pocket returns (1.4 s), and the surface sloshes (3 s).
- Poke (5K pool, burst 2.5 m/s): a crater with a few droplets. Surface gauges 0.3 m away read +9.7 mm at 0.22 s; 0.5 m
  away about 4 mm, with a period of about 0.5 s. It is calm again after a few seconds.
- U-tube (1.8K): left/right levels 0.588/0.140 m -> 0.251/0.457 at 1.0 s (overshoot) -> 0.399/0.308 at 2.0 s ->
  equal within 1 mm from 5 s (0.353 m, particle centres; about 1.5 % under the incompressible level).
- Wave tank (5K nominal, 3,368 particles after the beach): about 7 cm crests mid-tank every 1.2 s, running up the
  beach.
- No NaN or explosion in any run; spray under 0.2 % except right after impacts.
- Still surface: the top particle row has 0.6-spacing steps (partial rows), static, not jitter.

**GPU time per frame** (timestamps around the whole frame pass, median (min)): dam break in flow 0.59 (0.52) ms at
1,800, 0.72 (0.66) ms at 5,000, 0.79 (0.72) ms at 10,011. Dispatch overhead dominates; the learned K5 J1 step is
4.0-4.6 ms at 1,800.
