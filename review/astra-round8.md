[assistant]
I’ll read the requested files and trace the tank’s velocity update.

[assistant]
The spray cutoff is unreachable. I’ll check the 2D solver for differences.

[assistant]
I found a second issue in the wall-fill table. I’ll check its magnitude and compare pressure-solver options.

[assistant]
**My recommendation: make 3D PBF the primary research target, fix its dissipation first, then learn pressure acceleration.** Keep the running force-feature ablation, but don't start another learned primal-solver branch yet.

**1. 3D over-damping — ranked suspects**

1. **Two-sided projection + velocity reconstruction.** `webgpu/shaders/pbf3d.wgsl:482` introduces attractive pressure between density ratios 0.92 and 1.0. Every positional correction subsequently becomes a velocity impulse. This can suppress expansion and dissipate coherent motion. Test `bilateral=2` first. Measure how frequently attractive pressure actually activates.
2. **A concrete wall-fill defect.** `webgpu/tank3d.js:70` computes missing mass by subtracting a shifted interior lattice from the reference lattice. The resulting fill is nonmonotonic:

   | Distance from glass | Computed fill |
   |---|---:|
   | 0.5s | 14.14% |
   | 1.5s | 0.001% |
   | 1.75s | 1.28% |
   | 2.0s | 2.27% |
   | 2.1s | 0% |

   This creates a spurious pressure layer with a reversed gradient. Sum the **missing exterior lattice directly**, using `y=d+(k+0.5)s`, with its consistent derivative. Don't introduce boundary particles yet. The glass clamp has no explicit tangential friction.
3. **Short kernel support.** At `h=2.1s`, the discrete pressure operator may mistake shear and coherent motion for density error. Test `2.4s` and `2.6s`, checking neighbor capacity.
4. **CFM.** `eps=0.05` is denominator regularization, not 5% velocity damping. Test `0.01` at matched compression.
5. **Correction and speed caps.** Unlikely to explain small-amplitude decay. Count activations before changing them.

**Immediate experiment:** run a 2×2 factorial: original/fixed wall fill × bilateral/one-sided. Use a settled, body-free tank with a small fundamental slosh. Fit the amplitude envelope using `probeEnds()`, not rendered surface height. Instrument projection work by pressure sign and distance from glass.

If that fails, **move toward DFSPH-style pressure solving**, replacing some positional iterations with velocity-level density prediction and divergence correction. Separate physical pressure impulses from geometric drift repair. Don't simply append another dissipative projection. DFSPH provides a sound architecture for this separation. ([animation.rwth-aachen.de](https://animation.rwth-aachen.de/publication/054/))

Vorticity confinement is secondary: it can restore rotational detail but is poorly targeted at predominantly irrotational gravity waves. ([mmacklin.com](https://mmacklin.com/pbf_sig_preprint.pdf))

**Success:** 10–30 s amplitude e-folding time, approximately 1.38 s fundamental period, visible pane reflections, ≤5 mm/s resting speed, <0.1% minute drift, and <5% actual post-projection compression. The current HUD compression is a center-of-mass proxy, not that last measurement.

**Separate confirmed spray bug:** the normalized self-density floor at `h=2.1s` is `1/2.848739 = 0.3510`. Your spray threshold is `0.33`. **Even an isolated particle cannot qualify.** Use a post-solve neighbor-count classifier excluding self, as in the CUDA solver, before concluding the physics produces no droplets.

**2. Force features — keep the fleet running**

No fatal flaw for the **feature-bundle comparison**. Three interpretation limits remain:

- Full's density rate is exactly negative basic divergence away from boundaries (`sim/solver.py:267`). Its extra information is primarily the fill-gradient contribution, which ignores moving-wall velocity.
- Mean pooling `F/m` does not cancel equal-and-opposite forces across unequal masses.
- The shared pointwise residual gate can suppress long-range corrections. Keep the neighborhood-gate experiment separate.

Evaluate matched seeds, equal training steps, and inference cost. Use the Torch implementation until PTX feature parity exists. Don't treat r6a as the matched gate-only control.

**3. Next learned experiment — pressure warm start**

Target **3D**, after freezing the pressure formulation. The 2D CUDA implementation already has exceptionally little performance headroom.

| Component | Proposed design |
|---|---|
| Inputs | Signed density error, normalized pressure diagonal, `dt·div(v)`, support fraction, wall fill/gradient, relative boundary velocity, `g·dt²/s`, previous accumulated multiplier |
| Architecture | Shared two-layer width-24 MLP, optionally one obstacle-aware coarse pooling level |
| Output | Bounded scalar residual to a deterministic warm start, normalized by `s²`, with compression-only sign and unsupported-surface masking |
| Placement | After prediction and neighbor construction; apply through existing pressure-gradient operator, replacing the first iteration; retain 1–2 classical finishes |
| Loss | Teacher-induced displacement/velocity error, post-finish compression tail and divergence, short-rollout coarse velocity and wave amplitude/phase error |
| Controls | Cold four iterations, cold reduced iterations, damped previous-pressure warm start, accelerated classical iteration, learned warm start |

Carry **accumulated** `Σωλ` through particle sorting, not the final iteration's increment. Supervise induced motion rather than raw multipliers. If switching to DFSPH, train its pressure initializer instead.

**Go/no-go:** ≥25% reduction in 50K p95 simulation time, including features and inference, versus the fastest quality-passing classical control, with no regression in waves, rest, compression, body coupling or drift. Profile simulation separately from rendering first.

**4. Acceptance and stiffness**

- Retire strict energy acceptance. The wave result is decisive against it; moving boundaries also require external-work accounting.
- Require residual-certified reference solutions. The under-convergence finding substantially weakens the case against the underlying energy formulation.
- Softer stiffness is not a complete fix. At base 30, K5+J1 still reaches **6.15% pool and 7.27% dam p99 compression** (`results/accept/tables.md:113` and `results/accept/tables.md:132`).
- Fix the Torch paddle discrepancy before scoring learned wave transmission. Keep physical `k=500` distinct from dimensionless `R=k·dt²/s²`.

**Priority order:** wall-fill and spray fixes → controlled slosh diagnosis → velocity-level pressure prototype if necessary → classical warm-start benchmark → learned 3D multiplier initializer.
