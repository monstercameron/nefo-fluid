[assistant]
I’ll read the design, results, implementation, and recent log without running experiments.

[assistant]
I found a pass-count mismatch. I’ll check the audit timings against the proposed gate.

[assistant]
**Verdict: HOLD the fleet run.** The learned-λ pivot is technically sound, but there are three preflight blockers. I would fund one bounded experiment, not a research campaign.

**1. Design flaws — ranked by severity**

- **P0 — The 14 features cannot be computed in one fused λ pass.** `smooth(cfeat)` and `smooth(rfeat)` require neighboring particles’ freshly computed density and divergence. Those require another dispatch or redundant neighbor traversal. Only `smooth(lfeat)` is immediately available. Start with **12 features**. [lam_pbf.py:375](sim/lam_pbf.py:375)
- **P0 — The twin is not the audited 10K solver.** Torch freezes neighbors at radius h; audited WGSL uses h + 0.5s. The audit already demonstrates that this changes U-tube crossing by 4–5 frames at 10K. Match neighbor semantics, obstacle projection and actual scene resolution before training. [PBF_AUDIT.md:98](webgpu/PBF_AUDIT.md:98)
- **P0 — Establish the warm-start frontier first.** Sweep γ = 0, 0.3, 0.4, 0.5, 0.6 with 2–6 iterations at 5K/10K, including odd counts and multiple jitter seeds. The current frontier is incomplete.
- **P1 — Classical polish cannot undo overpressure.** Every correction is nonpositive. A bad initial guess can permanently expand the fluid for that substep. Test a deterministic projected accumulated-multiplier update permitting pressure release as an additional competitor.
- **P1 — The bank leaks trajectories.** One N and one trajectory per scene, then randomly split frames. Evaluation is neither independent nor representative. [lam_train.py:62](sim/lam_train.py:62)

**2. Is pointwise sufficient?**

Unknown. Start pointwise, but measure first.

On 32–64 snapshots per scene at 5K/10K:

1. Compute a high-iteration reference, checking convergence by doubling iterations.
2. Decompose `δΛ = Λ_ref − γΛ_prev` into obstacle-aware spatial bands at 2h, 4h, 8h and 16h.
3. Measure **induced displacement energy** `‖JᵀδΛ‖²`, not just pressure power. Large smooth pressure offsets can have negligible physical effect.
4. Inject each band separately before identical polish; measure resulting velocity error, compression and divergence.
5. Fit a cheap local regression probe on held-out trajectories. Long-wavelength residuals are not necessarily unpredictable from local features.

My proposed trigger: add coarse context only if wavelengths ≥8h account for >30% of actionable correction energy **and** the local probe cannot recover them. Two 2h convolutions are not a genuine global solver.

**3. Fixing the smoke failure — priority order**

1. **Train on stability directly.** Use 8→16-substep differentiable unrolls, intermediate teacher-velocity losses, and a late-time still-pool kinetic-energy penalty. Measure perturbation growth around settled states. Two frames alone cannot establish multi-second stability.
2. **Mixed DAgger.** Refresh every 500–1,000 steps initially. Keep roughly 50% stable reference states, 30% on-policy states and 20% near-failure states. Relabel from the actual sampled state. Do not populate the entire bank from a boiling solver.
3. **Keep the velocity teacher.** Prefer a validated high-iteration reference without inherited erroneous warm pressure. Use converged pressure as an auxiliary diagnostic, not the primary target: accumulated λ depends on the correction path, caps and changing geometry.
4. **Retain complementarity, but add signed interior density control.** Test κ = 0.1 and 1.0 with a bulk-only underdensity penalty, excluding free surfaces. Compare signed mean, p1, p99 and level drift. The v1/v2 comparison also changes γ, so it does not isolate κ.
5. **Select checkpoints on closed-loop gates**, not bank loss. Include U-tube decay, wave phase and the audit’s exact measurement windows. Current rollout validation omits these. [lam_train.py:228](sim/lam_train.py:228)

**4. Cost target and first fleet batch**

Target **4×2-equivalent at 5K; 4×3-equivalent at 10K**. Train through 5K only; reserve 10K for zero-shot evaluation.

- **5K:** 0.72 ms baseline → 0.540 ms budget. Cold 4×2 costs 0.46 ms, leaving just **80 µs/frame** for learning overhead.
- **10K:** 1.64 ms baseline → 1.230 ms budget. Even cold 4×4 costs 0.98 ms, making this the more promising target.

These are screening estimates, not acceptance measurements: the audit reports **medians, not p95**, and warm-start controls may substantially lower both budgets.

**Proposed batch, conditional on preflight passing:**

| Run | Features | γ | Polish | κ | Seed |
|---|---|---:|---:|---:|---:|
| 1 | Local 12 | 0.5 | 1 | 1.0 | 11 |
| 2 | Local 12 | 0.5 | 2 | 1.0 | 11 |
| 3 | Local 12 | 0.3 | 2 | 1.0 | 11 |
| 4 | Local 12 | 0.5 | 2 | 0.1 | 11 |
| 5 | Best configuration | winner | winner | winner | 29 |
| 6 | Coarse if justified; otherwise best configuration | winner | winner | winner | 47 |

Run 1–4 first with a 5K-step checkpoint. Extend promising arms to 20K. Do not automatically spend all six runs.

**5. Research allocation**

**Prioritize 3D FLIP/APIC.** The measured residual shear stiffness of 40–55 Pa is a discretization problem, not an initialization problem. Better λ guesses will not remove it.

- **80%:** FLIP/APIC development, validation and profiling. Consider learned Poisson initialization only after its classical pressure solver stabilizes.
- **20%:** the bounded 2D λ experiment, conditional on measured headroom.
- **ffC-full-nbhd:** finish the existing matched control and visual audit. Its 0.041 m/s agitation is encouraging, but transmission of 0.50 and delayed U-tube crossing still suggest possible overdamping.

**Kill criterion:** if the optimized deterministic warm-start frontier leaves insufficient room for a measured 25% speedup, terminate learned λ before training. A better loss is not a product improvement.

Read-only review completed; no files changed, training launched or jobs queued.
