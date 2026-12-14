[assistant]
I’ll check for read-only access to the requested files.

[assistant]
The source differs from the v4 log. I’ll distinguish them.

[assistant]
I’ll check whether a resting lattice starts under pressure.

[assistant]
**My main concern: you may be training a very good optimizer for a fluid model that produces bad fluids even when solved exactly.** Before investing in a larger network, I would separate discretization error, optimization error, and accumulated simulation error.

The current source is already ahead of the v4 description in `DEVLOG.md:114`: augmented pressure is disabled, viscosity has changed, and the move limit is now 0.5 spacings. My assessment concerns the source I read, not the running checkpoint.

**1. Where I disagree**

- **The stale-neighbour bug is real, but it is not a demonstrated explanation for the explosion.** The one-sided potential genuinely rewards decompression. Reproducing the failure with a tightly converged solver would distinguish a bad objective from a bad optimizer.
- **The wall correction is inconsistent with the rest density.** [fluid.py:38](../sim/fluid.py:38) integrates a continuous kernel, whereas [fluid.py:69](../sim/fluid.py:69) calibrates against a discrete lattice. Independently evaluating those formulas, I get 23.90% wall fill versus 21.44% missing discrete support at the first row. **A perfect stationary lattice therefore starts 2.46% overcompressed along a flat wall**, even away from corners. The second row starts 0.80% overcompressed.
- **The supposedly scale-free representation destroys necessary information.** [optimizer.py:160](../sim/optimizer.py:160) normalizes away gradient magnitude. Consider an isolated free-falling block on its first step. The initial gradient is identical across timesteps, but the correct displacement scales as `dt²`. Your training range requires a 16× difference in displacement from indistinguishable inputs and identical initial history. More message passing cannot solve that.
- **I would not assume a global pressure bottleneck yet.** With finite penalty stiffness and inertia, the linearized system resembles a screened elliptic operator, not pure Poisson. Measure its actual troublesome modes before committing to a pyramid.

**2. Five experiments worth doing**

**A. Discrete-consistent boundary energy**

- Hypothesis: artificial boundary pressure seeds the spray.
- Experiment: replace continuous wall fill with missing ghost-lattice contributions, calibrated against the same kernel and spacing. Test a zero-gravity, unjittered tank using a tightly converged classical solve.
- Decide by initial residual, maximum acceleration and displacement after 100 steps. The exact rest lattice should remain stationary.

**B. Learn a correction to a dimensionally correct update**

- Hypothesis: the network wastes capacity reconstructing inverse curvature from history.
- Experiment: supply the existing Gauss–Newton-preconditioned displacement `−D⁻¹g / spacing` from [fluid.py:254](../sim/fluid.py:254). Predict a bounded multiplicative correction rather than an absolute displacement. Initialize to ordinary damped Jacobi.
- Decide by five-iteration residual reduction across unseen timestep/stiffness combinations, especially the isolated-block test.

**C. Predict pairwise scalar impulses**

- Hypothesis: unconstrained node outputs manufacture momentum and circulation unnecessarily.
- Experiment: predict symmetric scalar edge coefficients multiplying relative-position vectors, scatter equal-and-opposite contributions, and handle external forces separately. Limit edge impulses symmetrically rather than clipping individual particles afterward.
- Decide by linear/angular momentum drift in isolated inviscid collisions, alongside convergence. This architecture enforces conservation rather than hoping training discovers it.

**D. Remove initialization shocks from the curriculum**

- Hypothesis: the network learns to explosively unload artificial elastic energy. Every training scene has 10% position jitter ([train.py:82](../sim/train.py:82)). At default parameters, just 3% compression stores energy equivalent to approximately 4.4 m/s of particle speed.
- Experiment: compare identical seeds with zero jitter, current jitter, and jitter relaxed to equilibrium before releasing gravity.
- Decide by first-20-frame velocity distributions, fragmentation and subsequent impact accuracy.

**E. Learn only the pressure warm start**

- Hypothesis: one inference per physical step is economically viable where repeated GNN inference is not.
- Experiment: predict initial scalar pressure from previous pressure, predicted compression, divergence and local support. Let conventional DFSPH finish to its normal tolerance. Compare against its own temporal warm start.
- Decide by total milliseconds per simulated second, including inference and correction iterations.

**3. Catching energy cheats**

I would make these automated checkpoint rejection tests, not just viewer charts:

- **Material connectivity:** track the fraction of initially interior particles that become isolated, plus largest connected-component mass. Use a distance threshold around 1.5 spacings.
- **Occupied area:** rasterize particle disks on a fixed-resolution grid. Track occupied area, enclosed voids and detached spray separately.
- **Material deformation:** color the initial block in horizontal stripes and checkerboard patches. Render particle trails and local area-change estimates. Artificial expansion and mixing become immediately visible.
- **Mechanical energy accounting:** track kinetic, gravitational and compression energy separately. Compare energy gained against gravitational work and released initial compression energy. The incremental optimization objective is not the physical energy.
- **Counterfactual tests:** run free fall, uniform translation, zero-gravity rest, mirrored dam breaks and two separated identical blocks. Adding a distant second block should not change the first block’s motion. Episode-wide normalization and pooling ([optimizer.py:241](../sim/optimizer.py:241)) make that last test particularly interesting.

**4. My ceiling estimate**

I would bet against the current architecture beating optimized DFSPH or multigrid at equal physical accuracy. DFSPH already exploits temporal coherence and reuses pressure coefficients across inexpensive iterations. ([animation.rwth-aachen.de](https://animation.rwth-aachen.de/media/papers/2015-SCA-DFSPH.pdf?utm_source=openai#page=5))

The plausible win is **amortized prediction**, not replacing every numerical iteration. A specialized learned warm start could win on recurring geometry, coherent flows, expensive nonlinear coupling or unusually stiff regimes.

The decisive inequality is simple: inference must cost less than the classical iterations it eliminates. Benchmark at equal compression, divergence, material retention and trajectory quality—not merely equal density error.

**My priority order:** establish the converged physical reference, eliminate artificial initial pressure, fix the information bottleneck, then test learned warm starts. I would postpone multiscale architecture work until those experiments identify a residual that actually needs it.
