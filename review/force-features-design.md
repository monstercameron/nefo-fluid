# `--force-features basic|full`: design note (2026-12-14; revised after Gemini round 7 §2 and Astra round 7 §2)

**Owner request:** "find a way to get better training where the solver can see all the forces".
**Code:** `sim/solver.py` (`force_split`, `force_inputs`), `sim/optimizer.py` (`force_features`, `CoarseLevel.force_in`)
and `sim/train.py --force-features`. Off by default. The flag is saved in the checkpoint config, and older checkpoints
load unchanged.

## Problem
`optimizer.features()` gives each node three things: g/rms(g), g_prev/rms(g) and dx_prev/step_scale. That causes two
problems:
- **The physics is summed into one vector.** The network cannot tell gravity from pressure from a wall.
- **The per-scene RMS erases absolute size.** A settled pool and a dam break look the same.

## Features
Two sets, for a matched ablation:
- **basic:** forces plus state. It contains the u_t rows, compression, fullness, boundary, move, the directional
  channels and the cell inputs.
- **full:** basic plus Astra's compliance, the dimensionless groups and the density rate, i.e. the rows marked "full".

Every force term is turned into a **dimensionless displacement in particle spacings** (Gemini's fix to my first
version, which divided by m·g and so shifted 40–100x with k, dt and s). The units therefore mean the same at any
stiffness, time step and resolution, and stay absolute.

| Input | Count | Definition and scaling |
|---|---|---|
| u_t, the free-flight step per term | 10 | −g_t·dt² / (m·s), shown as asinh(u / 1e-3); gravity reads g·dt²/s ≈ 0.2–0.5 |
| Compression | 2 | asinh(C / 0.01) and the indicator C > 0 |
| Fullness | 1 | neighbours within h / full lattice neighbourhood + wall fill; below 1 only at a free surface, so it is wall-aware |
| Boundary | 3 | nearest wall/obstacle distance in spacings (clamped −2…8) and its outward normal (moving obstacles at their current position) |
| Move | 2 | (x − x_start)/s, this step's displacement |
| Directional channels | 3 | Σ_j (C⁺_j − C⁺_i)∇W_ij·s/ρ0 (pressure gradient) and Σ_j (d_j − d_i)·∇W_ij·s/ρ0 (divergence of the move), each asinh(·/0.01); no edge MLPs |
| Pooled cell residual, per coarse level | 2 per level | the cell-mean Σu_t, given back to each node |
| full: q_t, the local Newton step per term | 10 | −g_t / (D·s), shown as asinh(q / 1e-3) |
| full: conditioning | 1 | log10(D̄·dt²/m) |
| full: diagonal shares | 4 | (D_inertia, D_density, D_walls, D_visc) / D, i.e. why the node is stiff |
| full: dimensionless groups | 4 | log10 of G = g·dt²/s, R = k·dt²/s², R_w = k_w·dt², and ν·dt·Σ_j w_ij / m |
| full: density rate | 1 | Ċ·dt = Σ_j ∇W_ij·(d_i − d_j)·s/ρ0 + ∇fill_i·d_i·s, as asinh(·/0.01); walls treated as at rest |

Terms used above:
- **Force terms t:** inertia M(x − x̃)/dt², which carries gravity; density k(C + λ/k)⁺∇C, with the wall fill
  included; walls (tank and obstacle penalties); viscosity; interface (immiscibility).
- **D** is the Gauss–Newton diagonal: the Jacobi preconditioner of the same energy.

**Node and cell totals.** A node has the 6 existing inputs, plus 21 (basic) or 41 (full), plus 2 per level: 31 or
51 inputs with levels 4 and 16. The extra parameters are 5.1K (basic) and 7.0K (full), on top of 383K. Each coarse cell (levels 4 and 16) receives 13 inputs through a Linear(13, 96) added to its pooled hidden state:
- the cell mean of u_t for each term and of Σu_t, pooled linearly **before** the asinh, so equal and opposite
  interior pair forces cancel and the cell sees its net pressure/wall/gravity balance (4·dt² scale);
- the scalar cell-mean C⁺.

**Fixed point.** The trainer refuses `--force-features` unless `--residual-gate` or `--preconditioned` is also set,
so that zero force means zero move by construction (round 5).

## Correctness
`runs/debug/r6_force_check.py` runs on the pool, the wave tank (moving paddle) and oil/water (masses, with
immiscibility switched on):
- The one-pass energy equals `fluid.packed_energy` exactly.
- The summed term gradient equals its autograd gradient to ≤1.1e-7 relative.
- The per-term diagonal sums to `fluid.gauss_newton_diagonal` to ≤3.7e-7.
- Every term matches an independent closed form or autograd to ≤1.1e-7 of |g|max.
- All features are finite and stay within ±17, for both sets.
- 20-step training runs of the r6a config with `--residual-gate 4` and each set complete and save checkpoints.

## Cost
`force_split` **replaces** the iteration's `packed_energy` gradient pass. One forward and one backward pass, with
each term on its own leaf copy of x, return all five term gradients, the energy, C, ∇(wall fill), and the boundary
normal. The per-term diagonal and the ∇W channels then reuse the same pair list analytically, with no second
`compression()` and no `gauss_newton_diagonal` call. When the gate or preconditioner is on, the Newton step reuses
this D.

Measured on the laptop GPU while about 15 other jobs shared it (94% utilisation). Absolute times are inflated about
10× and noisy; use the ratios.

| Measurement at 10K particles (wave tank, 323K pairs) | Time |
|---|---|
| plain energy-gradient pass | 101 ms |
| `force_split` (replaces that pass) | 187 ms, i.e. 1.8× |
| `force_inputs`, full set | 57 ms, i.e. 0.6× |
| `network_update`, off / basic / full | 343 / 320 / 336 ms, within the noise |

**Training at 1,800 particles, 200 steps back to back:**
- residual gate alone: 2.2 steps/s;
- + full features (earlier 36-feature version): 1.7 steps/s, but the same config measured 1.1–2.4 steps/s across
  runs.

The ~1.3–2.6× slowdown Gemini predicted for the old 3-pass version is gone in principle (one pass, replacing the
gradient pass). A clean number needs an idle 5090.

**Throughput flags:**
- `--batch-size 32` (LR × 2, pool 64): 1.3 steps/s, i.e. **42 episode-steps/s against 18 at batch 8 (2.3×)**, and
  rel_decrease at 200 steps of 0.114 against 0.058.
- `--bf16`: no gain measured here (1.5 vs 2.2 steps/s at batch 8; 1.1 vs 1.3 at batch 32), so it is unproven on
  this contended GPU.
- `torch.set_num_threads(1)` is now always on for CUDA runs.

## Port impact
**PTX (`engine/kernels.cu`):**
- `k_gradient` already accumulates the terms one after another into gx/gy: inertia, then density (the kd pair loop,
  plus the kp·wall-fill terms), then immiscibility, then the obstacle and tank penalties, then viscosity. Storing the
  five partial sums costs 40 B per particle of extra writes and no extra math.
- The per-term diagonal is `k_jacobi`'s, split the same way.
- C, the neighbour count and the obstacle distance/normal are already computed in `k_gradient`.
- The ∇W channels are one more pass over the neighbour list, about the cost of the density loop, or they can be
  fused into it once C⁺_j is known. That needs C from the previous iteration, or a second pass.
- `encode_t` grows from 6 to 31 (basic) or 51 (full) inputs: at most a 51×96 first layer instead of 6×96, small next
  to the 96×384 MLPs. The full set's groups are per-episode constants, and its density rate reuses ∇fill from
  `k_gradient`.
- The node's pooled cell residual needs the coarse cells assigned and the 13 values pooled **before** `k_encode`.
  Today `encode_t` assigns level-0 cells itself, so that becomes a pre-pass plus an atomic pool. `k_coarse_pre`
  gets a 13×96 matvec per cell.
- `engine.supports()` must return False for `force_features` until all of this exists. Today it does not check the
  key, and neither does it check `residual_gate`, `reset_history` or `preconditioned`.

**WGSL (`webgpu/`):** the same changes in the matching compute passes: per-term outputs from the gradient pass, a
wider encoder, and a cell pre-pool before encoding. Storage grows by 21–41 floats per particle (half that in f16)
plus 13 per cell.

## Limits (not fixed by this flag)
- Seeing the forces does not add a global pressure solve. The coarse levels are still obstacle-blind mean-pool grids
  with piecewise-constant prolongation (Gemini round 7 §2.2), so wave death and U-tube freezing remain the job of
  the deterministic coarse correction.
- Smoke-test learning rates are 200-step signals on a shared GPU, not evidence of a better model.
