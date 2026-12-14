[assistant]
I’ll check the round-eight notes and both solver paths, read-only.

[assistant]
I found a warm-start issue worth separating from wall heating.

[assistant]
**My recommendation: prioritize consistent DFSPH with the existing analytic walls, not Akinci samples with pressure mirroring.** I reviewed all three files at `57ff4af`. There is also a specific DFSPH implementation issue worth fixing before spending time on new boundaries.

## 1. Ranked next experiments

| Rank | Experiment | Cost | Potential |
|---|---|---|---|
| 1 | Correct DFSPH accumulated-pressure clamping | Negligible | High |
| 2 | Steepen the analytic wall-density profile consistently | Negligible | High |
| 3 | Implement genuinely reflected fluid neighbors | Moderate | High |
| 4 | Akinci samples without pressure mirroring | Moderate | Medium |
| 5 | Selective XSPH on velocity residuals | Low–moderate | Medium |

**The most relevant paper is Bender, Westhofen & Jeske (2023), *Consistent SPH Rigid-Fluid Coupling*.** It addresses precisely the artifacts associated with pressure mirroring and derives a constraint-consistent DFSPH boundary treatment without boundary pressures. Your `wallMirror: 1` formulation already resembles their equations 29–33. ([srjeske.de](https://srjeske.de/publications/2023-vmv-sph-boundary-handling/BWJ23.pdf?utm_source=openai#page=6))

## 2. Fix the DFSPH warm start first

There is a concrete problem in [pbf3d.wgsl:725](webgpu/shaders/pbf3d.wgsl:725).

- `k_df_warm` applies 70% of the previous accumulated pressure.
- `k_df_rate` clamps the **incremental error** to nonnegative.
- `k_df_apply` accumulates the resulting multiplier.

Consequently, under the default unilateral constraint, **the solver cannot retract excessive warm-start pressure**. It can only add pressure, even when the previous correction has already caused expansion.

Instead, with your negative-multiplier convention:

```text
κ_new = min(0, κ_accum − ω α error)
Δκ    = κ_new − κ_accum
```

Apply `Δκ`, allowing positive increments to release excess pressure. Clear or retract divergence warm starts when particles become ineligible for that solve.

First diagnostic: compare `dfGamma = 0, 0.3, 0.7` with the original and corrected accumulation, at both wall multipliers. This could explain part of the DFSPH heating, though not the independent PBF heating.

## 3. Why doubling the wall push heats the pool

Let `G` be the summed fluid kernel gradient and `B` the wall-fill gradient.

Your doubled version uses:

- Constraint gradient: `G + B`
- Pressure correction: `G + 2B`
- Diagonal: `(G + B) · (G + 2B) + Σ|g_j|² + ε`

The mixed diagonal is a reasonable local linearization, but it **does not restore global symmetry**. Near hydrostatic equilibrium, large opposing gradients nearly cancel. Small particle rearrangements can therefore produce disproportionately large, unbalanced corrections.

The improved period is encouraging. The 23-second decay is not yet trustworthy: numerical energy injection can offset genuine damping.

**Cheapest alternative:** steepen the density profile itself around the intended equilibrium distance `d₀ ≈ 0.5s`:

```text
F_new(d) = F_old(d₀ + β(d − d₀))
```

Test `β = 1.25, 1.5, 1.75, 2`, with a smooth bounded continuation outside the equilibrium neighborhood. Differentiate the new profile consistently everywhere. Keep `wallMirror = 1`.

This preserves the fill value at equilibrium while increasing its local gradient, retaining the transpose relationship. It is an experiment, not a guaranteed solution.

## 4. Akinci implementation pitfalls

If you proceed with boundary samples:

- **Sampling:** start at `1.0s` and compare `0.75s`. At `h = 2.1s`, coarse sampling can introduce tangential pressure ripple. Calibrate the sample-plane offset against the first fluid layer.
- **Volumes:** use `V_b = 1 / Σ_c W_bc`, including self, and `ψ_b = ρ₀ V_b`. Compute over the union of all five boundaries, deduplicating edges and corners. Respect the code’s lattice-normalized density units. ([srjeske.de](https://srjeske.de/publications/2023-vmv-sph-boundary-handling/BWJ23.pdf?utm_source=openai#page=4))
- **PBF:** include `B = Σ_b V_b ∇W_ib` inside the squared self-gradient. Do not add independent squared boundary gradients for immovable samples. Apply `λ_i B`, not `2λ_i B`.
- **DFSPH:** include `Σ_b V_b (v_i − v_b) · ∇W_ib` in both density-rate evaluations, with `v_b = 0`. Use the same gradient in alpha and pressure application. Cache static wall contributions once per substep.
- **Performance:** keep boundary lists separate from the existing 128-entry fluid list. Do not apply XSPH against stationary glass.

For rectangular glass, I prefer **true reflected neighbors** over sampled walls: reflect positions and normal velocities, preserve tangential velocities, include self-images and corner images, and differentiate through the reflection. This is fundamentally different from doubling a particle’s own multiplier.

## 5. Is the remaining loss inherent to PBF?

**Some dissipation is inherent to ordinary position projection; 1.2% is not a universal floor.** DFSPH is my preferred candidate for lower loss, but it is not automatically energy-conserving.

There is an important accounting discrepancy. At three substeps per 60 Hz frame, modal energy decay is:

`loss = 1 − exp(−2 / (180τ))`

- `τ = 5.5 s` → **0.202%** modal energy loss per substep.
- `τ = 10 s` → **0.111%**.
- A genuine 1.2% modal energy loss would imply `τ ≈ 0.92 s`.

Thus, the reported 1.2% is not measuring the same quantity as the fitted slosh envelope. The intermediate gravitational and pressure energy changes in `probeFrame()` are not independently irreversible losses.

Measure cycle-averaged fundamental-mode energy using amplitude and its time derivative, subtracting the settled background. Track residual kinetic energy separately to distinguish damping from numerical heating.

## 6. Real-time acceptance gate

The committed log reports 8.6 ms GPU p95 including rendering at 50K for the earlier PBF configuration. That suggests room to test DFSPH, but its default configuration performs 15 pressure-related neighbor traversals per substep versus PBF’s eight. Benchmark rather than assume.

I would require:

- **τ ≥ 10 s**, period within 3% of finite-depth theory.
- Still-pool RMS ≤ 5 mm/s, without sustained energy growth.
- p99 compression ≤ 5%, negligible clamp activity and level drift.
- 50K simulation plus rendering p95 ≤ 16.67 ms.

**Bottom line:** fix accumulated-pressure clamping, then test the consistent steepened wall profile. Both are substantially cheaper and more informative than implementing Akinci immediately. If they fail, invest in true reflected neighbors rather than another pressure-mirroring approximation.
