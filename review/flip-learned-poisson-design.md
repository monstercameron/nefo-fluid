# DRAFT: learned pressure solve in the FLIP/APIC tank

Status: **DRAFT, Phase A cut short** (the run ended mid-benchmark). The torch port and its check against the live
WGSL tank are done. The data set is built. The classical baselines are measured on the 20K grid only. One busy system
was timed at the 2x grid (160K). The 35K, 50K and 400K benchmark rows and the CNN inference timing were not run.
Nothing has been trained and no money has been spent.

## 1. What the tank solves (shader cd00f7d5)

- **The system.** Each substep solves `Lap q = rhs` on liquid cells, with `q = p dt / rho`.
  - The Laplacian is a 7-point MAC stencil.
  - An air neighbour adds `1 / (theta h^2)` to the diagonal (ghost fluid, theta from the column surface,
    theta_min 0.05). The open grid top adds `1 / h^2`. Glass, floor, bodies and the slap sphere are Neumann faces.
  - `rhs = div u - kappa (f - 1) / dt` on interior liquid cells, with kappa 0.1 and band 0.
- **The tank's solver** is NOT Jacobi: it runs **40 red-black SOR sweep pairs, omega 1.7, warm-started from the
  previous substep's q**. That is 80 dispatches per substep and 2 substeps per frame.
- **Grids:**

  | Particles | Grid | Cells | Liquid cells |
  |---|---|---|---|
  | 20K | 32x17x14 | 7.6K | ~3.6K |
  | 35K | 39x20x16 | 12.5K | ~6.2K |
  | 50K | 44x22x18 | 17.4K | ~8.7K |
  | 160K (2x) | 65x33x27 | 58K | ~28.5K |
  | 400K (2x of 50K) | 88x45x37 | 147K | ~72K |

  The grid reaches 0.5 m and the water 0.254 m, so about half the cells are air.

## 2. Torch port: it matches the WGSL

`flip/poisson.py` ports `k_columns`, `k_face_prep`, `k_rhs`, `lap_row`, `k_sor`, `k_resid` and `k_project`.

- **How it was checked.** `flip/dump_driver.js` runs inside the real tank page, through `window.tank`. It encodes one
  ordinary frame (`Sim.plan()`) with buffer copies inserted after `k_rhs`, after SOR sweeps 1, 5 and 40, after the
  residual reduction, and after `k_project`. `flip/verify.py` then compares the port with those buffers. Results are
  in `runs/debug/flip/verify.txt`, over 10 states: rest, slosh, 3 bodies, slap splash frames 1, 2 and 6,
  50K mixed, 160K ball and 400K mixed.
- **Cell types and column heights**, rebuilt from the P2G volume fractions and the body / slap geometry:
  0 mismatches, |dh| ≤ 3e-8 m.
- **Prepared face velocities:** |du| ≤ 6e-8 m/s; 0 face-type mismatches.
- **rhs:** bit-identical from the dumped cell types; relative difference ≤ 1.1e-7 when fully rebuilt.
- **SOR iterates vs WGSL** (relative max |dq|): 1 sweep 4–8e-7, 5 sweeps 1–2e-6, 40 sweeps 3–8e-6. This is float32
  round-off.
- **Residual after 40 sweeps:** the torch residual of the WGSL q matches WGSL `k_resid` to 4 significant digits.
  Example (bodies): max 2.4264e-3 / rms 1.2335e-3 in WGSL, and 2.4199e-3 / 1.2335e-3 in the torch run.
- **Projection:** |du| ≤ 1.2e-7 m/s.
- **Identity check:** `div u_new = (div u - rhs) + r` holds on every liquid cell to ≤ 2e-4 1/s, so the post-projection
  compression error IS the solver residual. Below, `vol = dt |r|` is the fractional volume error a cell keeps after
  the step.
- **A bug the check found.** Mid-session, the FLIP agent moved gravity after the wall friction in `k_face_prep`. The
  port follows the new order. The dumps record the shader's SHA-256.

## 3. Data (`flip/dump_driver.js` generate() + `flip/dataset.py`)

- **Coverage:** 61 real substep systems each at 20K, 35K and 50K, 37 at 160K, and 37 at 400K.
  - Rest, slosh 1 and 3 cm, 3 pokes, 2 slap splashes (7 frames each), a dropped ball, crate and stone, and
    everything at once with a 4 cm slosh.
  - Each system has the warm start, the tank's own SOR-40 answer, and an exact solution (float64 Jacobi-PCG to
    1e-8).
  - Warm PCG needs 99, 118, 132, 199 and 273 iterations at 20K, 35K, 50K, 160K and 400K.
- **Cost:** generating it takes a few minutes in the browser. The 3 shipping grids need 11–30 MB as .pt.
- **Where it is:** `runs/debug/flip/data/*.pt`, from 853 MB of raw dumps in `runs/debug/flip/dumps/`.

## 4. Classical baselines (`flip/solvers.py`, `flip/bench.py`)

- **How they run.** All are fused Triton kernels (one launch per sweep or colour, like one WGSL dispatch). Each whole
  solve is captured in one CUDA graph and timed as the median of 200 replays on the local RTX Spark GPU.
- **Caveat:** the GPU was shared with other jobs at ~70% utilisation.
- **Start and cost.** All solvers start from the tank's warm start. MG times include rebuilding the coarse operators,
  because the system changes every substep.
- **The MG** uses 2x2x2 aggregation, alpha 0.6 times the summed face conductances, and the Dirichlet fractions.
  - Red-black GS smoothing and piecewise-constant transfers, about 3–4 levels.
  - **alpha 0.5** (plain rediscretisation) over-corrects and DIVERGES on splash systems with 5+ levels.
  - **Trilinear transfers** were no better per ms.

### 20K grid (32x17x14), 24 systems. Medians, with the worst system in brackets

| Solver | ms (torch/CUDA graph) | rel residual | vol per substep, worst cell | energy-norm error |
|---|---|---|---|---|
| Warm start alone | 0 | | 5.3e-2 | |
| Jacobi-40 | 0.050 | 1.9e-3 | 9.4e-5 (1.6e-3) | 2.5e-3 |
| Jacobi-160 | 0.175 | 5.4e-4 | 1.2e-5 (4.2e-4) | 9.8e-4 |
| RBGS-40 | 0.097 | 1.5e-3 | 4.1e-5 (7.4e-4) | 1.7e-3 |
| RBGS-160 | 0.375 | 2.0e-4 | 5.6e-6 (9.0e-5) | 3.5e-4 |
| SOR1.7-10 | 0.029 | 9.5e-3 | 8.2e-4 (7.5e-3) | 2.3e-3 |
| SOR1.7-20 | 0.049 | 1.8e-3 | 5.3e-5 (6.9e-4) | 6.4e-4 |
| **SOR1.7-40 (the tank)** | **0.091** | 3.1e-4 | **6.5e-6 (8.9e-5)** | 1.3e-4 |
| SOR1.7-80 | 0.188 | 1.3e-5 | 4.5e-7 (2.8e-6) | 4.7e-6 (float32 floor ~1.7e-6) |
| MG V(1,1)x2 | 0.081 | 5.1e-3 | 4.6e-4 (1.5e-2) | 1.6e-3 |
| MG V(1,1)x4 | 0.144 | 9.1e-4 | 6.1e-5 (2.0e-3) | 2.6e-4 |
| MG V(2,2)x2 | 0.091 | 6.5e-4 | 5.0e-5 (9.6e-4) | 4.0e-4 |
| MG V(2,2)x4 | 0.170 | 3.9e-5 | 2.4e-6 (5.8e-5) | 3.5e-5 |
| MG V(2,2)x6 | 0.259 | 5.4e-6 | 2.2e-7 (9.1e-6) | 3.7e-6 |
| JPCG-40 | 0.325 | 1.2e-4 | 6.8e-6 (1.1e-4) | 5.0e-5 |
| MGPCG-4 | 0.222 | 3.5e-4 | 3.5e-5 (4.3e-4) | 7.9e-5 |
| MGPCG-6 | 0.297 | 2.1e-5 | 1.9e-6 (2.6e-5) | 5.2e-6 |
| SOR1.7-40, cold start | 0.097 | 1.4e-1 | 1.9e-3 | 4.2e-2 |
| MGPCG-4, cold start | 0.220 | 2.3e-2 | 8.2e-4 | 5.3e-3 |

Full rows are in `runs/debug/flip/bench/n20000.json`.

**At the shipping grid the tank's own warm-started SOR-40 is already at or near the best classical
quality-per-ms.**

- At ~0.09 ms it leaves a median 6.5e-6 of a cell's volume per substep (worst 9e-5).
- MG matches it only at about 2x the time: V(2,2)x4 at 0.17 ms.
- The warm start does most of the work: a cold SOR-40 is 300x worse.
- In WebGPU (browser timestamps, 65 µs quantum), 40 SOR pairs cost ≈0.26 ms per substep at 20K, 35K and 50K alike,
  out of a 1.2–1.4 ms simulation frame. That is about 3 µs per dispatch: launch-bound, not FLOP-bound.

### 2x grid (160K, 65x33x27), one splash system only (the hardest kind: warm-start residual ≈ 1.0)

| Solver | ms | rel residual |
|---|---|---|
| SOR1.7-40 | 0.26 | 2.7e-2 |
| SOR1.7-160 | 1.25 | 2.7e-3 |
| MG V(2,2)x2, alpha 0.6 | ~0.15 | ~1e-2 |
| MG V(2,2)x4, alpha 0.6 | ~0.3 | ~1.5e-3 |
| MGPCG-4 | ≈0.3 | 9e-3 |
| MGPCG-8 | ≈0.5 | 6–9e-5 |

At the 2x grid the picture flips. SOR stalls: 1.25 ms to reach 2.7e-3. MG and MGPCG are 5–20x better per ms. So any
learned model must beat MGPCG there, not SOR.

**WebGPU at 400K:** 40 SOR pairs cost 0.72 ms per substep, out of an 8.9 ms simulation frame. P2G and G2P with 390K
particles dominate.

**Not measured yet:**
- the 35K, 50K and 400K rows;
- full-set statistics at 160K;
- an MG in WGSL.

## 5. Headroom for a learned model (preliminary)

**At 20K, 35K and 50K there is essentially none.**
- The whole pressure solve costs ~0.26 ms of WebGPU time per substep, and the warm start is already good.
- The candidate net (§6) is ~0.1–0.5 GFLOP per inference at 50K: 3x3x3 convolutions, 8/16/32 channels.
- A hand-written WGSL 3D convolution typically sustains ≲1 TFLOP/s, so inference alone would be ≥0.3–0.5 ms. That
  is more than the entire current solve, before any cleanup sweeps.

**At the 2x grid there is room against SOR, but the bar is MGPCG.**
- MGPCG reaches ~1e-4 relative residual in ≈0.5 ms (torch).
- The net would scale to ~1–4 GFLOP.

**Not yet checked:** the CNN inference timing (`flip/learned.py --time`) was never run, so these FLOP-to-ms figures
are estimates.

## 6. Proposed model (if it goes ahead)

- **Inputs, per cell:**
  - `r0 / s`, where `r0 = b - A q_warm` and `s = rms(r0)`. The map is linear in r0, so the net is exactly
    scale-equivariant.
  - Liquid, solid and air masks.
  - The Dirichlet part of the diagonal `D h^2`, which carries theta.
  - The 6 face conductances `W h^2`.
- **Output:** a correction `d`, applied as `q = q_warm + s h^2 d` on liquid cells, then 1–2 red-black GS sweeps.
- **Architecture:** `UNet3` in `flip/learned.py`: 3 levels, 3x3x3 convolutions, additive skips, widths (4,8,16),
  (8,16,32) or (16,32,64).
- **Loss:** the energy norm of the error after the cleanup sweeps, written without q*:
  `(E(q) - E(q*)) / (E(q_warm) - E(q*))`, where `E = q·Aq/2 - b·q`, plus 0.1 times the relative residual². This is
  the kinetic-energy error of the projected velocity plus the compression. It is not pressure MSE. The sweeps are
  differentiable (`rbgs_t`).
- **Other options to weigh first:** a learned smoother or coarse operator inside MG, or the net as an (FCG)
  preconditioner. Both keep the classical convergence guarantee.

## 7. Budget and gates (proposed, for peer review)

- **Fleet budget:** ≤ $8; training a net this size is roughly 1–2 GPU-hours.
- **Data:** generated locally from the real tank (minutes per few hundred systems).
- **Distribution shift:** an in-the-loop (DAgger) round needs WGSL inference in the tank, so it is Phase C.
- **Acceptance, in the tank at equal WebGPU ms:**
  - beat SOR / Jacobi on worst-cell compression;
  - state plainly whether it beats MG / MGPCG;
  - keep the tank gates: T 1.390 ± 0.015 s, still pool < 1 mm/s, drift < 0.2%/min, splash, and body drafts.
- **Kill criteria:**
  1. At 20K, 35K and 50K, kill if the net plus cleanup costs more WebGPU ms than SOR-40 (0.26 ms) at equal quality.
     The present data says this already holds.
  2. At the 2x grid, stop if the best-case headroom over MGPCG is < 25%. Best case means perfect accuracy at the
     measured inference ms.
- **Current reading:** criterion 1 is met against the learned line. Criterion 2 needs the CNN timing and the
  full-set 2x rows before any spend.

## Files

- `flip/poisson.py`: the port.
- `flip/verify.py`: the check against the WGSL.
- `flip/dump_driver.js` and `flip/dump_server.py`: dumps from the live tank.
- `flip/dataset.py`: the data set and its exact solutions.
- `flip/solvers.py`: the Triton Jacobi, RBGS/SOR, MG, JPCG and MGPCG.
- `flip/bench.py`: the quality-vs-ms curves.
- `flip/learned.py`: the model, the loss, inference timing and the smoke test (not run).
