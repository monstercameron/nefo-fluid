[assistant]
I’ll check the requested files and trace each gap to the code.

[assistant]
The ball’s density suggests a different draft. I’ll check the math and damping model.

[assistant]
**Verdict: keep classical FLIP/APIC.** This is the first prototype that I would recommend taking all the way to production. The remaining problems are largely identifiable discretization and rendering problems, not failures of the underlying solver.

I reviewed the requested files at `31953d6`. This is a read-only assessment; no experiments were run.

## 1. Damping — slightly under-damped at 50K

20K is already in your target range. At 50K, the numerical dissipation has fallen enough that missing physical dissipation matters.

For this tank, using water's kinematic viscosity of approximately 10⁻⁶ m²/s:

- Bulk viscous wave damping, `2νk²`, gives τ ≈ 50,700 s. Essentially irrelevant.
- The oscillatory wall boundary layer is approximately **0.67 mm thick**, far below grid resolution.
- A first-mode laminar wall-loss estimate gives τ ≈ **165 s**. Real experiments can dissipate appreciably more than this prediction. ([cambridge.org](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/energy-dissipation-in-standing-waves-in-rectangular-basins/179FE15540BADC1A0A81EDE783808AB5?utm_source=openai))

**Recommendation:** add sub-grid tangential wall friction, not artificially high bulk viscosity.

On tangential MAC faces adjacent to each wetted glass wall or floor, after saving `u_old` and before projection, apply:

`u_t *= exp(-C × sqrt(νω/2) × dt / h_normal)`

Start with `C = 1–2`, `ω = 4.52 rad/s`. Preserve exact zero normal velocity. Accumulate contributions at corners.

At `C = 1`, assuming additive decay rates, predicted total τ becomes approximately 44/52 s at 20K and 90/117 s at 50K. These are estimates, not measurements.

Run 120–180 s decay tests with multiple seeds and amplitudes before tuning. The existing 40 s fit is too short to confidently distinguish 200 from 400 s. Extend the 8,192-frame history for longer tests.

## 2. Column surface — keep it, with explicit boundaries

**It is a sound reduced free-surface model for aquarium-scale motion.** The continuous volume-derived height plus ghost-fluid pressure boundary is considerably better than thresholding raw particle density.

However, [flip3d.wgsl:343](webgpu/shaders/flip3d.wgsl:343) reveals three limitations:

- Every solid cell encountered before a gap counts as one full water-height cell.
- Particle contributions deposited into those solid cells are discarded from the column sum.
- Two empty cells terminate the column; thin gaps disappear, while detached liquid no longer participates in the pressure surface.

Consequently, the exact-volume argument applies to unobstructed, connected columns, **not arbitrary body and splash configurations**.

Ranked alternatives:

1. **Keep columns**, add fractional solid occupancy and a separate ballistic spray population.
2. If overturning becomes necessary, implement a narrow-band 3D particle-corrected level set with ghost-fluid pressure and volume correction. ([physbam.stanford.edu](https://physbam.stanford.edu/papers/stanford2001-04.pdf?utm_source=openai#page=1))
3. Full geometric VOF only if accurate breaking waves and trapped-air geometry become core requirements.

I would not sacrifice the excellent small-wave behavior for general topology yet.

## 3. Ranked engineering fixes

**P0 — Fix the splash forcing and droplet dynamics.**

The current tool explicitly drives an upward jet for two frames at [tank3d_flip.js:626](webgpu/tank3d_flip.js:626). The fountain appearance is expected.

- Replace it with a short downward central impact surrounded by an upward, outward annulus. Construct a toroidal velocity field from a discrete curl so projection preserves it.
- Alternatively, use a temporary moving spherical impactor. This is my preferred physical reference.
- Separate detached particles using low support, surface separation and hysteresis. Integrate them ballistically under gravity until re-entry, then restore their mass and momentum to the grid.
- Generate additional lightweight visual spray from fast, stretching crests and impacts, following the diffuse-particle approach. ([cg.informatik.uni-freiburg.de](https://cg.informatik.uni-freiburg.de/publications/2012_CGI_sprayFoamBubbles.pdf?utm_source=openai#page=1))

**Important:** [flip3d.wgsl:692](webgpu/shaders/flip3d.wgsl:692) advects *every* particle through grid RK2, including isolated droplets. The spray classification currently changes rendering, not the integration scheme. Fix that before increasing droplet counts.

The current sprite diameter is also approximately 16–22 mm. Secondary spray needs substantially smaller, varied droplets.

**P0 — Fix buoyancy through fractional solid coupling.**

First, correct the benchmark. The configured ball has radius 50 mm and density 180 kg/m³. Solving the spherical-cap displacement equation gives:

- **Ball: 27.1 mm submerged**, not 33 mm.
- **Upright crate: 46.8 mm submerged.**

The existing error is still severe.

[flip3d.wgsl:565](webgpu/shaders/flip3d.wgsl:565) integrates cell-centered pressure over entire voxel faces. Besides staircase geometry, pressure sampled half a cell below a horizontal body face introduces a potential 11–15 mm hydrostatic depth bias.

Implement:

1. Fractional solid cell volumes and face apertures using the existing analytic SDF, supersampling only intersected cells.
2. Consistent aperture-weighted divergence, pressure coefficients, projection and opposing body impulses. Batty's variational coupling is the appropriate reference. ([cs.ubc.ca](https://www.cs.ubc.ca/~rbridson/docs/batty-siggraph2007-variationalcoupling.pdf?utm_source=openai#page=1))
3. As a cheaper interim solution, replace the discretized hydrostatic contribution with analytic displaced-volume buoyancy, retaining the dynamic pressure residual. **Do not add buoyancy on top of existing pressure.**
4. Give the stone persistent resting contacts, static friction and rolling resistance. The current impact-only friction cannot reliably prevent creep.

**P0 — Make the solver surface authoritative for rendering.**

Replace the absolute Shepard height estimate with:

`H_render = upsample(H_column) + highpass(H_particles) + zero_mean(ripples)`

- Use smooth, monotone interpolation with mirrored wall boundaries.
- Remove the coarse-scale component of particle detail, rather than applying a global height offset.
- Preserve the existing gradient, caustic and optical pipeline.
- Exclude detached spray from surface reconstruction.

Also align measurements: `EX_HCOL` includes boundary columns and precedes final advection, while `EX_HMEAN` excludes boundary strips and follows advection. Compare identical regions at identical times.

**P1 — Improve fine waves.**

Keep the inexpensive 2D ripple grid, but drive it from body entry, moving waterlines and droplet impacts, not just explicit user clicks. Add wavelength-dependent dispersion and damping. Fine visual waves need not participate in the bulk Poisson solve.

## 4. Acceptance gates

I would require the following at **both 20K and 50K** before calling it done:

| Test | Proposed pass criterion |
|---|---|
| Small slosh | Period within 1% of theory; τ 25–100 s |
| Resting pool | RMS speed <1 mm/s after 60 s; no spontaneous heating |
| Conservation | <0.25% drift/min; independently account for bulk, spray and displaced solids |
| Buoyancy | Draft error ≤3 mm across multiple sub-cell placements |
| Stone | <2 mm creep over 30 s after settling |
| Render agreement | Mean bias <0.5 mm; coarse surface RMS error <1 mm |
| Splash | Cavity → expanding crown → breakup → ballistic return → secondary rings |
| Stress | Five minutes of repeated impacts and eight bodies without instability or progressive compression |
| Real time | Visible-window 60 Hz, GPU p95 <12 ms, p99 <16.7 ms, negligible lost simulation time |

Two additional blockers:

- **Invisible containment:** particles are clamped horizontally even above the 44 cm glass rim and vertically at the grid ceiling. Strong splashes must not bounce off invisible walls.
- **Actual frame pacing:** [tank3d_flip.js:761](webgpu/tank3d_flip.js:761) caps accumulated time at two frames. GPU timestamps alone cannot establish real-time playback; measure simulated seconds per wall-clock second.

## 5. Learned component — not presently justified

Ranked by research value:

1. **Classical FLIP/APIC as the shipped solver.**
2. Benchmark fewer SOR sweeps, improved deterministic warm starts and geometric multigrid before considering learned pressure initialization.
3. Learned surface detail only as an optional, temporally coherent visual enhancement, never as the authoritative waterline.
4. Learned Poisson warm start only if pressure becomes a measured bottleneck and inference delivers ≥25% end-to-end simulation savings over the best classical alternative at equivalent residual and stability.

**My allocation for the next round:** 40% splash and spray, 35% body coupling, 15% surface agreement, 10% damping calibration. **Zero training.** You now have enough performance headroom to fix the physics directly.
