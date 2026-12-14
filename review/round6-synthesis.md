# Round 6 peer review: synthesis (Gemini 4 Neon high and GPT-6.3 Astra high, 2026-12-14)
Full replies: review/gemini-round6.md and review/astra-round6.md.

## Where they agree
1. **Long-wavelength under-convergence explains the wave tank and U-tube failures.**
   - The modes that carry pressure (waves, sloshing, U-tube equalisation) are nearly divergence-free. Their
     Gauss–Newton eigenvalue is about 1/dt², while the Jacobi diagonal is about 1 + 0.14·R.
   - With effective R ≈ 33,333 at 60 Hz, Jacobi at α = 0.1 retains about 98–99.6% of the error after 5 iterations.
   - The learned coarse levels (mean-pool, add the same value back) provide communication, not a pressure solve.
2. **The churn is a partly separate problem.** Causes: no fixed point at rest (round 5), the non-convex density
   term, and boundary projection. Fixing pressure transmission may not fix churn, and vice versa.
3. **Stiffness is much higher than intended.**
   - sweep.py rescales R by (200·dt)², so the nominal 3,000 is 33,333 at 60 Hz.
   - Because k = R·s²/dt², stiffness depends on resolution.
   - Expose a physical k instead. Gemini: k = c_s² ≈ 400–1,000 m²/s². Astra: try 200, 500 and 1,000, and base R100
     or R300.
   - Softer water helps, but alone it does not remove the slowest modes.
4. **The fix is a physics-derived global coarse correction plus a few learned iterations.**
   - Gemini: a MAC-grid pressure-Poisson warm start (multigrid, about 0.25 ms at 10K) with K = 2–3 learned
     iterations, about 1.1 ms in total.
   - Astra: a two-level Galerkin correction in displacement space. Use P = bilinear prolongation from 4s nodes,
     A_c = PᵀAP, and solve A_c z = −Pᵀr. Prototype it offline on existing checkpoints first; if successful, build a
     fixed V-cycle (+0.4–0.8 ms). Switch to a pressure-space (dual) formulation if grad-div locking appears.
   - Both: keep the coarse solve deterministic and train the network as the fine smoother around it.
5. **The exact reference is not converged.**
   - Astra found in `results/forensics/physics_cache.json` that the median residuals after impact are 172–205 m/s².
   - Full H rises about 0.92 J/kg after impact, with almost none of it from stored energy.
   - Known faults:
     - float32 Armijo/stagnation stops;
     - a frozen diagonal;
     - stale pairs during line search;
     - the hard clamp after the solve;
     - a cache key that is incomplete.
   - A converged step can still raise H, because the penalty is non-convex in positions. Validate with float64,
     gradient-based stopping and a per-step ΔH decomposition.
6. **Benchmark classical solvers now.** DFSPH first, with pressure warm start and 2 substeps. Also fix the PBF
   baseline: start from the gravitational inertial target and project against obstacles.

## Where they differ
- **Coarse operator:** Gemini prefers an Eulerian MAC pressure grid or a dual-pressure multigrid. Astra prefers a
  Galerkin displacement correction first, with dual pressure as the fallback.
- **Batch-6b spend:**
  - Gemini would queue 8 runs now (gate/work/variety, precond/unroll, soft + 3 levels + 2 coarse rounds,
    poisson-warmstart).
  - Astra would spend very little until the mechanism experiments (oracle coarse/fine replacement, stiffness, DFSPH,
    offline Galerkin) have run. After that, 4 runs: a matched baseline, coarse-rounds 2, coarse-correction +
    coarse-loss, and + gate.

## Decision (coordinator)
Follow Astra's order. Mechanism first, then train the hybrid. Specifically:
1. Oracle coarse/fine replacement (the forensics agent).
2. Physical-k stiffness study plus float64 exact controls (the acceptance/stiffness agent).
3. DFSPH and a fixed PBF on the wave tank and U-tube, plus an offline Galerkin 4s correction on existing checkpoints
   (a new agent).
4. Batch 6b training: only the matched baseline and coarse-rounds-2 now. Hold the coarse-correction runs until (3)
   shows the oracle helps.

## Gate (both peers)
A solver that settles but cannot carry pressure fails. All of these must hold:
- still-pool agitation < 0.1 m/s;
- wave transmission and the U-tube crossing within 20% of a validated classical control;
- < 5% compression, with no 10% inflation;
- the dam-break front within 10%;
- 10K in < 4 ms.
