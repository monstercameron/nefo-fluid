# Learned λ initialiser inside classical PBF: design (2026-12-14, for peer review)

Why: the learned primal step injects energy (results/forensics, review/round7-synthesis.md). Learned work moves
inside a classical solver, where it can only change the pressure guess and the classical finish keeps the fixed point.
The bar is the PBF frontier (webgpu/PBF_AUDIT.md §4): cheapest passing config 4×2 at 1.8K (0.39 ms), 4×4 at 5K
(0.72 ms), 4×6 at 10K (1.64 ms, nothing cheaper passes). Under-iterated configs boil abruptly.

## Reconciling the two peer designs (gemini-round8 §3, astra-round8 §3)

| | Gemini | Astra | Here |
|---|---|---|---|
| target | 3D payoff, 2D prototype first | 3D after the pressure formulation freezes | **2D first** (below) |
| architecture | coarse-grid U-Net (P2G → conv → G2P) | pointwise width-24 MLP, optional coarse pooling | **pointwise MLP first, coarse grid as stretch** |
| output | cumulative Λ⁽⁰⁾ ≤ 0 as residual on γΛ_prev | bounded residual on a deterministic warm start, compression-only, surface mask | same (both agree) |
| loss | post-finish C⁺² + Ċ⁺², optional Λ* anchor | teacher-induced motion, C⁺ tail, divergence, short-rollout waves | C⁺ + Ċ⁺ after the finish, short-rollout teacher-velocity term |
| controls | 4 (off, cheapest, warm start + Chebyshev, matched time) | 5 (same + cold reduced) | the 4 below |

The pointwise MLP wins for the first prototype because it is one fused kernel (no P2G/G2P/conv dispatches; at 1.8–10K
the 2D frame is dispatch-bound, about 7 µs per dispatch), it is resolution-free (zero-shot 2×N is natural), and the
warm start γΛ_prev already carries the low-frequency hydrostatic memory that Gemini's grid is meant to supply. The
risk is the opposite case: if the residual Λ* − γΛ_prev is long-wavelength (deep U-tube or pipe columns at 10K), a
pointwise net cannot see it. Then the stretch arm adds one obstacle-aware coarse level (cell 2h, solid occupancy per
cell, mass-weighted P2G of the same features, 2 conv blocks of width 24, G2P back to the MLP input).

## The initialiser

- **Inputs (dimensionless, per particle, at x\*⁽⁰⁾ after predict + neighbours, all from one λ-pass read):**
  asinh(C/0.01), 1[C>0]; asinh(dt·Ċ/0.01) from the predicted velocity; asinh(λ_Jacobi/s²/0.01); log10(D·s²) (local
  compliance, D = Σ|∇C|²); asinh(Λ_prev/(8·g·dt²·s)); wall fill and |∇fill|·s; support Σ shape / interior Σ shape;
  neighbour count / 20; log10(g·dt²/s); asinh((smooth(Λ_prev) − Λ_prev)/(g·dt²·s)). No positions, no N. 12 inputs.
  Round 11 P0: the neighbourhood means of C and Ċ are gone (they need a second gather pass after k_lambda);
  smooth(Λ_prev) stays (Λ_prev is known before the pass). Multipliers are in units of g·dt²·s (one layer of
  hydrostatic load per substep), which removes the Λ/s² ∝ N drift.
- **Architecture:** shared MLP 12 → 24 → 24 → 3, SiLU, about 1K parameters, last layer zero-initialised (so step 0 is
  exactly the deterministic warm-start control).
- **Output (round 11 head, scale-free in N):** Λ⁽⁰⁾ = min(0, (γ + 0.5·tanh a)·Λ_prev + tanh b·(smooth(Λ_prev) − Λ_prev)
  + tanh c·λ_Jacobi), masked to 0 (the whole Λ⁽⁰⁾, not only the residual) where a particle has < 4 neighbours within
  h. Λ is Σ ωλ over a substep (Λ_prev is carried per particle, through the sort in CUDA/WGSL), not the last increment:
  PBF's λ is incremental, so the last λ is a poor warm start. Compression-only (Λ ≤ 0, our sign convention:
  λ = −C⁺/(D+ε)).
- **Placement in the substep:** predict → sort/neighbours → λ pass at x\*⁽⁰⁾ that also writes the features and runs the
  MLP in-register → one Δ pass with Λ⁽⁰⁾ (ω = 1, no s_corr, move cap, projection) → I_polish classical iterations
  (s_corr, ω 0.8) → velocity → XSPH. Cost = (1 + I_polish) λ passes + (1 + I_polish) Δ passes + the MLP, so
  "learned + 4×1" is matched against classical 4×2. Λ = Λ⁽⁰⁾ + Σ ωλ_k is stored for the next substep.
- **Loss** (unroll of 4 substeps from a bank state; neighbour lists not differentiated):
  mean over substeps of mean(C⁺_end/0.01)² + 0.5·mean((dt·Ċ_end)⁺/0.01)², measured after the 1–2 polish iterations,
  plus 0.1·mean w·((Λ⁽⁰⁾ − Λ*)/(g·dt²·s))² with Λ* the converged projected solve (with release) from the same x\*⁽⁰⁾
  and w = 4 on over-pressure (Λ⁽⁰⁾ < Λ*) (round 11 P0: the 4×8 velocity teacher was biased against the ws + 4×2 bank),
  **plus a complementarity term** mean(Λ⁻_end/s² · C⁻_end)/1e-3 (pressure left on a particle that ends under-dense).
  Without it the one-sided loss is minimised by inflating the fluid: smoke v1 kept a 4×1-cost pool still (6.4 mm/s)
  by over-pressuring it (bulk C −3.4 %, level +3 %). Fleet runs extend the unroll to 2–4 frames (short-rollout term)
  and add a wave-gauge phase term on the wave tank; the smoke result below says the closed-loop term is essential.
- **Training data:** sim/scenarios.py gallery (pool, dam break, U-tube, wave tank, pipe, hourglass) plus random-obstacle
  dam breaks (scenarios.random_obstacles), several trajectories per scene, each at its own random N in [900, 1800]
  on the laptop / [2.5K, 5K] on the fleet, states sampled from warm-started classical rollouts at the arm's own cost
  (on-distribution at step 0). Train and eval are split by trajectory (round 11 P0: no frame leakage). Before the fleet
  run: refresh the bank from the arm's own rollouts every 2K steps (DAgger; not yet in sim/lam_train.py). Recycling scenes (sluice, weir, fountain) and
  materials (oil, honey: mass weights) come second.

## Controls (all at the same N, same scenes, same metrics, p95 GPU sim ms on CUDA and WGSL)

1. **Network off:** the same pipeline with r_θ = 0 and γ = 0, i.e. cold classical S×(1 + I_polish).
2. **Cheapest classical config that passes** (PBF_AUDIT §4 frontier at that N).
3. **Deterministic warm start γ·Λ_prev** (γ swept; 0.5 is best at 1.8K, see below), plus **Chebyshev** (Wang 2015
   semi-iterative, ρ swept, with its under-relaxation and delayed start) at matched cost (`PBFOptions.warm_gamma`,
   `PBFOptions.chebyshev_rho` in sim/lam_pbf.py).
4. **Matched wall time:** the network's measured ms spent on extra classical iterations (with the warm start).

**Pass criterion:** ≥ 25% lower p95 sim ms than the best of controls 2–4 that passes the PBF_AUDIT gate, with no loss
of wave amplitude/phase, still-pool RMS, bulk compression (mean and p99) or U-tube crossing/decay, and the same holds
**zero-shot at 2×N** (trained ≤ 5K, tested at 10K). At 1.8K this is unreachable by construction: 4×1 is 0.33 ms
against 4×2's 0.39 ms, so even a free network saves ≤ 15%. The decision N is 5K and 10K, where iterations dominate
(10K: 4×6 1.64 ms against 4×2 0.79 ms).

## 2D first, not 3D

- The 3D pressure formulation is not frozen: pbf3d.wgsl is mid-rewrite (DFSPH, mirror images), and round 10 is
  weighing a MAC-grid FLIP/APIC route, where the analogous learned part would be a Poisson warm start, not a particle Λ.
- The 2D PBF is frozen (audit done; the CUDA skin port is the last change), has a torch twin that matches it
  (sim/lam_pbf.py), and has real headroom at 10K (nothing cheaper than 4×6 passes).
- The design is formulation-agnostic: it acts through Jᵀ on an accumulated multiplier, so it ports to DFSPH's κ.
- Gate before any 3D spend: the 2D prototype must beat control 3 (warm start + Chebyshev) at 5K and 10K.

## Port cost

- **CUDA (engine/pbf.cu):** carry `lam_acc` through `k_scatter` (one float per particle); add the features and the
  MLP to a variant of `k_lambda` (weights in `__constant__`, about 1K FMAs per particle in registers); one `k_delta`
  variant with ω = 1, no s_corr; accumulate Σωλ in `k_delta`. Two new kernels, no new buffers beyond Λ. Estimate
  1–2 days with the torch twin as the oracle.
- **WGSL (pbf.wgsl / PBFEngine):** the same; weights in a uniform/storage buffer, the MLP in the λ shader. 1–2 days.
- Expected cost of the learned part: one λ pass + about 1K FMAs per particle, ≈ one classical iteration, plus one
  Δ pass. At 10K the arm must reach the gate at "learned + 4×2" (≈ 4×3 cost) to clear 25% against 4×6.

## Fleet

Command for `fleet/queue.txt` (NOT queued: round 11 holds training until Step 0, below, says go):

```
lam-init-pw24-g05|python lam_train.py --steps 20000 --count-min 2500 --count-max 5000 --trajectories 12 --per-traj 20 --eval-trajectories 2 --bank-seconds 6 --gamma 0.5 --kappa 1 --over 4 --polish 2 --unroll 8 --lr 3e-4 --rollout-check 10 --rollout-count 10000 --seed 11 --output ../runs/lam-init-pw24-g05
```

Estimate: the laptop smoke ran 0.2–0.3 s per step at about 1.4K on a shared GPU; at 5K on a 5090 share, with the
dense O(N²) neighbour search, about 0.3–0.6 s per step → 2–3.5 h with the bank and the 10K rollout check. At $0.24
per job-hour (2 jobs per $0.48/h box) that is $0.5–0.9 per run. A first batch (pointwise × γ ∈ {0.3, 0.5} × 2 seeds,
I_polish = 2, and the coarse-grid stretch arm) is 6 runs, ≈ $3–5. Prerequisites before queueing: the DAgger bank
refresh, a multi-frame closed-loop term, and the U-tube in the rollout check.

## Measured on the laptop (results/lambda_init/tables.md)

- **The torch twin matches CUDA.** One frame agrees to 0.1 µm; at 0.5–2 s the torch-vs-CUDA position and height RMS
  (dam 304 / 29 mm, U-tube 146 / 5.9 mm, wave tank 73 / 5.6 mm at 2 s) equals the CUDA-vs-CUDA rerun floor (327 / 50,
  141 / 4.5, 65 / 5.2 mm). It reproduces the WGSL audit numbers at 1.8K (4×6 bulk C 0.46 / 1.60 %, 4×2 1.64 / 5.62 %,
  4×1 boils at 1.1 m/s).
- **A deterministic warm start already takes most of the headroom.** ws0.5 + 4×2 (cost ≈ 4×2.5) gives pool 3.9 mm/s
  and bulk C 0.85 / 2.93 %, about 4×4 quality (2.0 mm/s, 0.76 / 2.67 %). But it is sharp-edged: γ ≥ 0.65 heats the
  pool (47–73 mm/s; compression-only Jacobi cannot release excess pressure), and no γ rescues 4×1 (354–588 mm/s).
  Naive Chebyshev (ρ 0.7, 2 iterations) fails (97 mm/s). So control 3 is strong and the learned arm must beat ws0.5.
- **Smoke training (200 steps, ≤ 1.8K) runs and the loss falls with finite numbers:** eval loss 15.2 → 4.5 (v2), below
  the matched-cost ws0.5 + 4×2 (5.4) and cold 4×2 (7.4). Closed loop at 4×1 cost, the pool goes from boiling
  (560 mm/s at step 0) to 75 mm/s with bulk C −0.65 / 1.58 % and the level within 1 %, but it still fails the 20 mm/s
  gate where ws0.5 + 4×2 passes. One-frame loss gains do not yet transfer to multi-second stillness.

## Open questions for the peers

1. Is the residual Λ* − γΛ_prev local (pointwise suffices) or long-wavelength (needs the coarse grid)? Measure its
   spectrum on the bank at 5K/10K before choosing.
2. Train the arm at "learned + 4×1" (aggressive, matched to 4×2) or "learned + 4×2" (matched to 4×3)? At 1.8K the
   latter must beat ws0.5 + 4×2; at 10K it must reach 4×6 quality.
3. Complementarity weight and form (Λ⁻·C⁻ vs a two-sided interior C penalty), and whether the teacher term should
   target the 4×8 velocity or a converged Λ*.
4. 4×3 cold showed pool 58 mm/s (4×2: 9.4, 4×4: 2.0): a seed/chaos artefact or a real odd-iteration effect? The torch
   twin is deterministic, so this needs jittered repeats.
5. Gemini's 2D CUDA headroom point stands at 1.8K (≤ 15 % possible); the case rests on 5K/10K. Agree to judge only there?
