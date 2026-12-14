[assistant]
I’ll read the tank code and reviews, then check published slosh results.

[assistant]
The checkout has newer edits. I’m using the requested commit for both shaders and the host code.

[assistant]
I found a DFSPH decay benchmark and a cheaper kernel test than increasing particle count.

[assistant]
**Recommendation: run one cheap kernel/stiffness experiment, then prototype MAC-grid FLIP if it fails.** I would stop spending engineering time on wall formulations. The round-9 results substantially weaken my previous recommendation.

I reviewed the requested `da49703` implementation, both round-9 reviews, the development log and the rendering shader.

## 1. Cold-lattice hypothesis — plausible, testable

There is stronger evidence for this hypothesis than just the hot-versus-cold correlation.

I calculated the discrete kernel-density curvature under volume-preserving shear of an ideal cubic lattice, using the actual Wendland C2 kernel in [pbf3d.wgsl:104](webgpu/shaders/pbf3d.wgsl:104).

| Kernel | Support/spacing | Neighbors | Shear curvature | Rotated shear curvature |
|---|---:|---:|---:|---:|
| C2 | 2.10 | 32 | +0.0375 | +0.0372 |
| C2 | 2.15 | 32 | +0.0249 | −0.0050 |
| C2 | 2.20 | 32 | +0.0062 | −0.0382 |
| C2 | 2.40 | 56 | −0.0383 | −0.0302 |
| Cubic | 2.10 | 32 | −0.0261 | −0.0358 |
| C4 | 2.10 | 32 | −0.0916 | +0.5708 |
| C4 | 2.60 | 80 | −0.0128 | +0.0219 |

These are dimensionless second derivatives of normalized kernel density, not measured elastic moduli. Negative values indicate potential rearrangement instability, not necessarily better behavior.

**The interesting result is that C2 at 2.1 is unusually resistant to both shear orientations.** At mean hydrostatic pressure, its ideal-lattice prestress contribution is roughly 47 Pa. A simple elastic correction to the observed frequency suggests roughly 83 Pa would explain the period discrepancy. The magnitudes are comparable, although this does not establish causality.

SPH lattice stability and kernel-dependent transverse modes are established issues. Wendland's resistance to pairing does not guarantee zero numerical shear stiffness. citeturn434649view0

**Ranked diagnostic experiments:**

1. **C2 support sweep: 2.10, 2.15, 2.20, 2.25, 2.40.** The first three have identical perfect-lattice neighbor counts, including the search skin. This is an unusually cheap causal experiment. Rebuild the simulation for each setting.
2. **Shear rebound.** In a settled pool, excite a horizontal, divergence-free vortex with streamfunction `ψ = sin(2πx/W) sin(πz/D)`. Set `vx = ∂zψ`, `vz = −∂xψ`, `vy = 0`, with peak speed 10–20 mm/s. Project velocity back onto that mode. A liquid should primarily decay; coherent reversal and oscillation indicate elasticity. Estimate `G_eff ≈ ρ ω²/k²`, correcting for damping. This test requires neither periodic boundaries nor new wall code.
3. **Amplitude sweep.** Excite the fundamental at approximately 3, 10 and 30 mm amplitude. Measure instantaneous period as amplitude declines. A transition toward shorter periods as motion subsides supports jamming.
4. **Resolution sweep.** Compare 20K, 35K, 50K and 100K at fixed support ratio, then repeat a subset with matched timestep-to-spacing ratio.
5. **RDF and neighbor persistence.** Measure interior `g(r)` at rest and during slosh. Look for persistent peaks at `1, √2, √3, 2` spacings. Also track neighbor exchange after removing affine motion. RDF alone cannot distinguish a glassy solid from a liquid.

Two important controls:

- The actual host lattice gives **15 vertical layers at 20K and 21 at 50K**, not 17 and 25. Use measured equilibrium depth for the theoretical period. At 254.3 mm, theory gives 1.390 s.
- Elasticity explains a frequency shift, **not dissipation by itself**. Track fundamental-mode energy, residual kinetic energy and total mechanical energy separately. Rearrangement, scattering and projection are distinct loss mechanisms.

## 2. Is 6 seconds already near the ceiling?

**Possibly for this implementation; not demonstrably for particle methods generally.**

The strongest directly relevant published validation I found is Halldorsson, *Assessment of SPH Methods in Physics-Based Fluid Animation for Process Applications* (2026). Its rectangular-tank free decay benchmark, with approximately 84K particles and four particle sizes, reports:

- DFSPH decay timescale under one second.
- IISPH approximately 1.6 s.
- WCSPH approximately 3.1 s.
- No consistent reduction in damping with refinement across the methods.

The geometry, viscosity, boundary treatment and excitation differ, so these are not transferable targets. They do establish that severe numerical damping is common even outside PBF. citeturn501531search0turn501531search1

The original PBF paper explicitly discusses artificial energy loss and vorticity confinement; the original DFSPH work emphasizes incompressibility, stability and performance. I found no equivalent published PBF validation establishing a 17-layer decay limit. citeturn385252search1turn385252search3

For your tank:

- Current `τ = 5.7 s`: approximately **20% amplitude loss per cycle**.
- Target `τ = 10 s`: approximately **13% amplitude loss per cycle**.
- Required reduction in damping rate: **43%**.

My engineering expectation is **4–8 s for conventional game-budget PBF here**, with 10 s a reasonable stretch target rather than a guaranteed result of refinement.

## 3. Ranked routes to τ ≥ 10 s

| Rank | Route | Estimated GPU simulation cost at 50K | Assessment |
|---|---|---:|---|
| 1 | C2 2.15–2.25 / cubic 2.1 | 8–11 ms | Cheapest experiment |
| 2 | MAC-grid FLIP hybrid | 2–6 ms | Best general-purpose replacement candidate |
| 3 | Dispersive heightfield + spray particles | 0.2–1.5 ms | Best if surface behavior dominates |
| 4 | C4 2.6 / C2 2.8–3.2 | 12–25 ms | Likely exceeds combined budget |
| 5 | Higher-resolution PBF | 16–40+ ms | Poor first investment |

These are planning estimates, not measured timings. The existing 7.9–8.5 ms simulation mean and 16 ms combined p95 leave little headroom.

**1. Kernel change.** Test the small C2 increments before anything else. At support 2.8 the ideal search list already contains 146 neighbors, exceeding the committed `CAP = 128`. Recalibrate kernel normalization, gradients, relaxation and wall tables for every kernel.

**2. MAC-grid FLIP — my preferred next architecture.**

- 20K: approximately `32 × 15 × 14` grid.
- 50K: approximately `44 × 20 × 19` grid.
- Approximately 5–6 particles per occupied cell.
- Staggered velocities, free-slip glass, fractional free-surface pressure boundary.
- Two substeps initially; warm-start pressure with geometric multigrid, checking residuals.
- Start at 98–99.5% FLIP, compare against APIC separately.
- RK2 particle advection, conservative population maintenance and explicit volume-drift monitoring.

At 50K, trilinear staggered transfer is approximately 1.2 million particle-to-face contributions per substep. The pressure domain is tiny compared with the current repeated neighbor traversals. WebGPU scatter accumulation and dispatch overhead are the main uncertainties.

FLIP retains motion but can accumulate particle noise; APIC preserves local affine motion with less noise. Neither guarantees the desired decay time. citeturn593988search0turn593988search1

**3. Heightfield — important correction.** Do not use ordinary shallow-water equations if period accuracy matters. At your depth they predict **1.266 s**, almost exactly the current erroneous period. Use a dispersive solver or rectangular cosine modes with `ω² = gk tanh(kH)`. The existing 160 × 68 surface grid is sufficient for a prototype. Two-way submerged-body coupling and overturning remain limitations.

**4–5. Resolution.** Doubling linear resolution costs approximately 8× particles and potentially 16× simulation work with timestep refinement. Worse, fixed `h/s` retains the same ideal-lattice shear-curvature defect. Do not assume convergence without measuring it.

## 4. Making ripples visible

The renderer already implements Fresnel, reflection, refraction and caustics. The main problem is likely **surface reconstruction and reflected contrast**, not missing optical physics.

Ranked changes:

1. **Add a reflected high-contrast strip.** The default camera sees the surface at roughly 8–9° grazing elevation. Its reflection largely misses the overhead bar and bright ceiling panel. Place a bright horizontal window with dark borders in the reflected direction. Add an analytic finite-bar glossy highlight.
2. **Replace spherical-cap `atomicMax` reconstruction** with a normalized weighted average or local plane fit over the uppermost connected particle layer. Retain maximum height as a surface-selection guide, not the final surface.
3. **Separate geometric and shading normals.** Keep intersection geometry physical; amplify reconstructed shading slopes by 1.5–2.5×. Reduce blur from 0.6 to approximately 0.35–0.45 spacings if reconstruction permits. At 20K, the current Gaussian alone retains only about 40% of a 5 cm wavelength's amplitude.
4. **Raise camera pitch to 20–30°** for the default demonstration view. Retain the aquarium side view as an alternative.
5. **Use motion-aware temporal smoothing.** Blend only 10–25% history on moving surfaces, more at rest, rejecting history at impacts and disocclusions. Avoid long temporal averages.
6. **Optional visual detail:** a separate dispersive ripple-normal layer driven by actual poke and impact impulses. Keep it out of physical validation.

Relevant implementation: [pbf3d.wgsl:1250](webgpu/shaders/pbf3d.wgsl:1250), [tank3d_render.wgsl:404](webgpu/shaders/tank3d_render.wgsl:404), [tank3d_render.wgsl:831](webgpu/shaders/tank3d_render.wgsl:831).

**Bottom line:** authorize the small C2 sweep and shear-rebound test immediately. If neither produces a cold, low-damping configuration, prototype FLIP rather than continuing to tune PBF. Retain the current PBF implementation as the benchmark and fallback. The rendering improvements should proceed independently.
