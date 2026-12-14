[assistant]
I’ll read the requested files without running the solver or training.

[assistant]
Force features are already implemented. I’ll check what they actually encode.

[assistant]
I’ll cross-check the solver and training advice against primary sources.

[assistant]
# Round 7 — Change the research objective

**My recommendation is to make classical PBF the production solver and pivot the learned research toward accelerating a classical constraint solver.** Keep the implicit-Euler optimizer as a research branch, but do not make the fish tank dependent on solving its remaining problems.

The new results materially change my round-6 recommendation. A global coarse correction remains a credible way to improve NeFO, but it is no longer the most promising way to deliver the owner's objective.

The classical solver has established something extremely valuable: **the desired behavior is achievable with the existing particle representation, kernel, geometry, and hardware.**

I've reviewed the requested sources, including the force-feature implementation that has already appeared in the working tree. This is a read-only assessment; I haven't run simulations, training, or benchmarks.

---

# 1. Is there still a case for learning?

## 1.1 Ranking

| Rank | Approach | Recommendation | Research risk |
|---|---|---|---|
| 1 | **(e) Classical PBF** | Production fish tank, immediately | Low |
| 2 | **(b) Learned constraint accelerator** | Primary learned research direction | Medium |
| 3 | **(c) Classical step + learned residual** | Secondary experiment, constrained residual only | Medium–high |
| 4 | **(a) Learned implicit optimizer + coarse correction** | Retain as a limited scientific experiment | High |
| 5 | **(d) Direct learned surrogate** | Do not fund this round | Very high |

If the requirement is specifically that **a neural network participates in producing water-like behavior**, my first choice is **(b)**.

If the requirement is simply that the tank looks and behaves like real water, choose **(e)**.

These are different objectives, and I would explicitly separate them.

## 1.2 Why the new evidence changes the decision

At 10K particles, the comparison is now:

- Classical PBF: **0.79 ms/frame**
- Learned K5+J1: **11.7 ms/frame**
- Production budget: **4 ms/frame**

The learned solver would have to become approximately three times faster merely to meet the budget and nearly fifteen times faster to beat PBF, while simultaneously correcting substantial physical deficiencies.

Meanwhile, the classical solver performs **24 density iterations per frame**, including four neighbor-list constructions, and still wins decisively.

That is not a small optimization gap.

The converged implicit-Euler results establish that the formulation is capable of producing reasonable behavior in the tested cases. They do not establish that the formulation is computationally attractive for a fixed-budget game solver.

The remaining credible advantages of the implicit formulation are:

- Very stiff, coupled materials.
- Highly viscous or non-Newtonian substances.
- Unified fluid, deformable-body and contact optimization.
- Larger physical timesteps, if convergence can actually be obtained cheaply.
- Differentiable inverse problems and parameter estimation.

Those are worthwhile research objectives. None is presently necessary to produce ordinary aquarium water.

## 1.3 The learned model I would build

I would build a **learned pressure initialization and relaxation model**, not a learned particle-motion model.

The classical solver retains responsibility for:

- Gravity and velocity integration.
- Neighborhood construction.
- Density evaluation.
- Constraint gradients.
- Boundary collisions.
- Final density correction.
- Velocity reconstruction.

The network predicts how aggressively to apply physically meaningful corrections.

### Architecture

Start with a tiny scalar-output network:

- Approximately 12–20 input channels.
- Two hidden layers of width 16 or 32.
- One or two neighbor reductions.
- A scalar pressure-like output and optionally a scalar relaxation output.
- One neural evaluation per physical substep, not per constraint iteration.

Its output should enter through the existing constraint operator:

\[
\Delta x_i =
\frac{1}{\rho_0}
\sum_j(\hat\lambda_i+\hat\lambda_j)\nabla W_{ij}
+\hat\lambda_i\nabla f_i.
\]

This is much safer than predicting arbitrary position or velocity vectors. With symmetric neighbor lists and equal masses, the internal pair contributions remain equal and opposite before caps and boundary projection.

### Important distinction about PBF warm starts

The current shader's `lambda` is an **incremental correction multiplier**, not a persistent physical pressure.

At [pbf.wgsl:320](webgpu/shaders/pbf.wgsl:320), it computes:

\[
\lambda_i =
-\frac{[C_i]_+}
{\sum_k\|\nabla_k C_i\|^2+\epsilon}.
\]

Near convergence, this multiplier approaches zero. Therefore, simply saving the final iteration's lambda and reusing it next frame is a poor warm-start design.

Instead, compare:

1. No warm start.
2. Previous substep's accumulated effective constraint multiplier, appropriately scaled and applied using the current Jacobian.
3. A deterministic pressure predictor from density, density rate and previous correction.
4. A network predicting a bounded correction to that predictor.

Invalidate history at changed contacts, newly exposed surfaces, and major neighborhood changes.

DFSPH may provide a cleaner pressure-warm-start research platform than this particular PBF implementation. But I would prototype against the working PBF first.

## 1.4 The experiment that determines whether learning is worthwhile

Before training anything, measure the classical quality frontier:

| Configuration | Density iterations/frame | Purpose |
|---|---:|---|
| 4×6 | 24 | Current reference |
| 4×4 | 16 | Easy reduction |
| 4×2 | 8 | Aggressive iteration reduction |
| 4×1 | 4 | Lower bound |
| 3×4 | 12 | Substep reduction |
| 2×6 | 12 | Different temporal allocation |
| 2×3 | 6 | Aggressive low-cost target |

Keep the physical duration identical. Account separately for the changing frequency of XSPH and artificial pressure.

**The learned accelerator must compete against the cheapest classical configuration that passes the quality gate, not automatically against 4×6.**

If 4×2 already passes everything, learning to replace four iterations offers little practical value.

At 10K, the entire 4×6 implementation costs 0.79 ms. Even a hypothetical free replacement of 16 of its 24 density iterations saves less than 0.53 ms, assuming equal iteration costs and ignoring fixed overhead.

The actual available savings will be substantially smaller.

This means an accelerator cannot afford the current width-96 multilevel network. Its implementation must be extremely small, preferably fused into existing kernels.

## 1.5 Training targets

Use the 4×6 solver as the initial teacher, with a higher-iteration reference on selected examples to check teacher error.

For every training example:

1. Start teacher and student from **identical particle states**.
2. Run the same prediction and boundary treatment.
3. Let the network propose an initial correction.
4. Run one or two classical cleanup iterations.
5. Compare the resulting state against the teacher.

A reasonable starting loss is:

\[
L =
L_{\Delta v}
+0.5L_C
+0.25L_{\mathrm{div}}
+0.25L_{\mathrm{coarse}}
+0.1L_{\mathrm{work}}.
\]

Normalize components independently before applying these provisional weights.

- **Velocity:** error in velocity change, rather than absolute particle position.
- **Density:** excess compression and deviation from the teacher.
- **Divergence:** local compression rate, with free-surface handling.
- **Coarse motion:** mass-weighted velocity differences over connected spatial cells.
- **Work:** penalize excess kinetic-energy injection relative to the teacher, accounting for moving boundaries.

Include multi-step rollouts and examples collected from student trajectories. A model trained only on perfect teacher states will not learn to recover from its own mistakes.

### Avoid the identity-model trap

A network wrapped around PBF can appear excellent simply because PBF already works.

Every learned result must include:

- Full classical reference.
- Cheap classical student without a network.
- Cheap classical student with a network.
- Cheap classical student with a deterministic warm start or tuned relaxation.
- Learned student with its network output disabled.

If disabling the network makes no important difference, the learned experiment has failed, regardless of how good the video looks.

## 1.6 Recommended $30 allocation

These are spending caps, not estimates of guaranteed training cost.

| Allocation | Experiment |
|---|---|
| $3 | Classical frontier, teacher validation and throughput profiling |
| $4 | Force-aware implicit optimizer, matched controls |
| $8 | Tiny learned PBF pressure initialization |
| $5 | Learned relaxation versus deterministic relaxation |
| $6 | Short rollout training of the best candidate |
| $4 | Independent seed, held-out geometry and final evaluation |

**Do not spend the entire $30 automatically.** Stop early if the classical frontier leaves no credible inference speed advantage.

I would also accept a research result that improves quality at equal cost, even if it does not improve speed. But that improvement must occur on a difficult scenario where classical PBF demonstrably struggles.

---

# 2. Review of `--force-features`

**Verdict: approve a controlled experiment, with modifications.**

The underlying idea is sound. The implementation already in the checkout is more complete than the prompt describes.

## 2.1 What is already implemented

At [optimizer.py:206](sim/optimizer.py:206), the implementation exposes five gradient contributions:

- Inertia, including gravity.
- Density, including wall-fill derivatives.
- Wall penalties.
- Viscosity.
- Immiscibility/interface forces.

At [solver.py:163](sim/solver.py:163), it adds:

- Signed compression.
- Neighbor fraction.
- Nearest solid distance in particle spacings.
- Boundary normal.
- Current candidate displacement from the step start, in particle spacings.

At [optimizer.py:216](sim/optimizer.py:216), the terms are divided by particle weight and transformed with `asinh`. Cell means are computed before the nonlinear transformation.

These are good decisions.

The implementation also retains the existing normalized gradient and history features. I prefer this over replacing them outright.

There is, however, a fundamental limitation.

**Knowing the forces is not the same as knowing the displacement those forces should produce.**

That requires information about the local operator, stiffness, timestep and nonlocal pressure coupling.

## 2.2 The most important missing feature: local compliance

Consider two particles with identical residual acceleration but different stiffness.

The appropriate update is approximately:

\[
\Delta x=-D^{-1}g.
\]

If their respective effective diagonals differ by a factor of 100, the appropriate displacements can differ by that factor despite identical force inputs.

The network cannot reliably infer this distinction from raw force magnitude alone.

I would supply:

\[
q_i=-\frac{g_i}{D_i s}
\]

and

\[
d_i=\log\left(\frac{D_i\Delta t^2}{m_i}\right).
\]

Here \(D_i\) is the positive Gauss–Newton diagonal and \(q_i\) is the approximate correction in particle spacings.

The code already computes the relevant diagonal at [fluid.py:399](sim/fluid.py:399).

**Use it.**

### Should the network receive per-term Hessian diagonals?

Yes, but I would prioritize them as follows:

| Priority | Feature | Reason |
|---|---|---|
| P0 | Total positive GN diagonal | Determines local compliance |
| P0 | Preconditioned total residual | Gives a physically scaled proposed movement |
| P1 | Density diagonal fraction | Distinguishes pressure-dominated regions |
| P1 | Contact diagonal fraction | Identifies constrained directions |
| P1 | Viscous diagonal fraction | Identifies shear-dominated motion |
| P2 | Full local 2×2 GN block | Captures directional contact and anisotropy |
| P3 | True nonlinear Hessian | Expensive, potentially indefinite, unnecessary initially |

For each contribution, use a fraction of the total positive diagonal rather than feeding another set of large unbounded values.

One implementation caveat: the current GN diagonal is approximate. The obstacle penalty is bounded on both axes, viscosity does not reproduce the mixed-material pair-rate averaging exactly, and interface curvature is absent. Correct those discrepancies before relying on it as a universal material preconditioner.

## 2.3 Absolute scaling and generalization

The new implementation's weight-based normalization is preferable to feeding raw newtons:

\[
\tilde g^{(a)}=\operatorname{asinh}
\left(\frac{g^{(a)}}{mg_0}\right).
\]

It preserves the distinction between tiny residuals and violent impacts.

However, an acceleration of one gravity has different consequences at different timesteps and particle spacings.

Add the dimensionless groups:

\[
G=\frac{g_0\Delta t^2}{s},
\qquad
R=\frac{k\Delta t^2}{s^2},
\qquad
R_w=k_w\Delta t^2.
\]

For the viscosity term in this particular energy, the corresponding inertia-relative coefficient is proportional to \(\nu\Delta t/m\), including its local pair-weight sum.

Feed these quantities through logarithmic encodings where appropriate.

Also expose the dimensionless per-term displacement impulse:

\[
u_i^{(a)}=
\frac{\Delta t^2}{m_i s}g_i^{(a)}.
\]

I would test this as an alternative to the weight-normalized terms, rather than automatically concatenating everything.

**Absolute physical scale does not inherently break generalization. Unlabelled physical scale does.**

## 2.4 The free-surface feature needs improvement

The current neighbor fraction is useful, but ambiguous.

A particle can have fewer neighbors because it is:

- On a free surface.
- Against a solid boundary.
- Inside a stretched liquid.
- In a thin sheet.
- An isolated droplet.

These require different behavior.

Add:

- Raw fluid-only kernel occupancy.
- Solid-fill fraction, separately.
- Kernel-weighted neighborhood anisotropy or a surface-normal estimate.
- Signed density rate.

The density rate is especially valuable:

\[
\dot C_i =
\frac{1}{\rho_0}
\sum_j \nabla W_{ij}\cdot(v_i-v_j)
+
\nabla f_i\cdot(v_i-v_{\rm wall}),
\]

with separate boundary contributions where needed.

A compressed region that is already expanding should receive a different correction from an equally compressed region that is still collapsing.

This is a physical signal that the current gradient alone does not communicate directly.

## 2.5 The velocity feature is not quite what the prompt claims

The current implementation uses:

\[
(x_{\rm candidate}-x_{\rm start})/s.
\]

That is dimensionless candidate motion, not an explicit channel for the previous accepted velocity.

It is a sensible feature, but I would add:

- Relative velocity to the nearest moving boundary.
- Local mean-subtracted velocity.
- Relative normal compression speed.
- A dimensionless timestep or gravity displacement.

Avoid encouraging the network to resist uniform translation. In free space, a fluid moving uniformly should not acquire artificial viscosity simply because it moves quickly relative to the world.

A useful invariance test is to run the same freely moving configuration with a uniform velocity added to every particle and compare the resulting internal corrections.

## 2.6 Edge features: yes, but not a large edge network

At [optimizer.py:127](sim/optimizer.py:127), the graph currently transmits neighbor states using scalar Wendland weighting or an unweighted mean.

That gives weak directional information.

For a fluid, the important edge quantities include:

\[
\frac{x_j-x_i}{h},
\qquad
\frac{r_{ij}}{h},
\qquad
\nabla W_{ij},
\qquad
(v_j-v_i)\cdot\hat r_{ij}.
\]

But a width-96 edge MLP operating on every neighbor would be exactly the wrong choice given the performance results.

Instead, accumulate inexpensive physical moments during the existing pair traversal:

- Scalar divergence.
- Vector density gradient.
- Scalar curl in 2D.
- Symmetric strain-rate tensor.
- Directional neighborhood occupancy.
- Neighbor-weighted pressure differences.

Feed these accumulated values to a small node network.

**Let the physics kernels compute known geometric operations. Let the network learn the uncertain coefficients.**

## 2.7 Coarse pooled forces are useful but insufficient

The implementation currently averages the weight-normalized forces inside occupied cells.

This is better than pooling only hidden neural features, but there are three issues:

1. Averaging \(g_i/m_i\) is not equivalent to \(\sum_i g_i/\sum_i m_i\) for mixed materials.
2. Opposing forces can cancel even when the cell contains substantial internal stress.
3. A coarse cell can contain disconnected fluid regions separated by a solid.

I would add:

- Total cell mass or occupancy.
- Mass-weighted residual acceleration.
- RMS residual magnitude.
- Density rate and flux across cell faces.
- Separate boundary reaction.
- Solid-aware connectivity.

Do not average the two sides of a U-tube divider merely because they occupy the same coarse cell.

Most importantly, pooled forces still do not constitute a pressure solve. My round-6 objection remains valid.

## 2.8 Harmful aspects of the current implementation

At [solver.py:144](sim/solver.py:144), force separation currently requires two additional energy gradients, or three with immiscibility.

That is acceptable for a correctness prototype but potentially disastrous for throughput.

It also reconstructs small contributions by subtracting larger gradient terms. In stiff, nearly balanced states, fp32 cancellation can contaminate the very features intended to distinguish rest from drift.

I would eventually compute the individual terms directly in one fused physical evaluation, checking them against the existing autograd implementation.

### Recommended force-feature ablation

Run three matched experiments:

1. Existing normalized features.
2. Existing features plus the implemented `--force-features`.
3. Force features plus GN compliance, dimensionless parameters and density rate, using a fixed-point-preserving head.

Use the same training distribution, physical stiffness, seed, K and J1.

If experiment 3 substantially improves stillness but not wave transmission, stop adding features. That outcome would support the global-coupling diagnosis rather than a feature-insufficiency diagnosis.

---

# 3. Training throughput: targeting 5–10×

Six optimizer steps per second means approximately **167 ms per optimizer update**.

The target is:

- 5× improvement: 30 updates/s, 33 ms/update.
- 10× improvement: 60 updates/s, 17 ms/update.

I think this is a credible engineering target for the present workload, but the available evidence does not establish that it will be achieved.

Low VRAM usage alone is not proof of available execution throughput.

## 3.1 Ranking

| Rank | Intervention | Primary benefit |
|---|---|---|
| 1 | Static packed execution and removal of host synchronization | Enables the rest |
| 2 | CUDA graph capture | Reduces launch overhead |
| 3 | Fused neighborhood, energy and feature kernels | Reduces total work and memory traffic |
| 4 | Larger packed scene batches | Increases useful samples per second |
| 5 | Selective `torch.compile` | Fuses suitable tensor operations |
| 6 | Multiple independent jobs per GPU | Improves aggregate fleet utilization only |

## 3.2 The current code is not CUDA-graph-ready

The implementation already batches eight episodes by default. Simply recommending batching misses the existing machinery.

The important bottlenecks I would inspect first are:

| Source | Issue |
|---|---|
| [fluid.py:375](sim/fluid.py:375) | Dense `cdist`, triangular mask and dynamically sized `nonzero` |
| [optimizer.py:82](sim/optimizer.py:82) | Dynamic `unique`, `bincount`, nine neighbor searches and filtered edges per level |
| [optimizer.py:127](sim/optimizer.py:127) | Dynamically compacted pair list |
| [solver.py:364](sim/solver.py:364) | Drift flags copied to Python with `.tolist()` |
| [train.py:503](sim/train.py:503) | Synchronous gradient-health readback every optimizer step |
| [train.py:524](sim/train.py:524) | Per-episode completion, rebuilding, resets and health checks |
| [solver.py:144](sim/solver.py:144) | Additional backward evaluations for force features |

CUDA graph replay requires stable tensor shapes and memory addresses, and captured execution cannot contain ordinary CPU/GPU synchronization. PyTorch supports partial capture when only a subsection is suitable. ([docs.pytorch.org](https://docs.pytorch.org/docs/stable/notes/cuda?utm_source=openai))

## 3.3 Recommended execution architecture

### Phase A — Static scene buckets

Group scenes into fixed capacities, for example:

- 512 particles.
- 1,024 particles.
- 2,048 particles.
- 4,096 particles.

Within each bucket:

- Fixed particle storage.
- Fixed scene offsets.
- Active masks.
- Fixed neighbor capacities with overflow detection.
- Preallocated coarse-cell storage.
- Persistent optimizer and history state.

Batch scenes with the same K and execution shape together. Keep each scene's normalization and losses independent.

Use GPU-resident cell indexing instead of repeated dense distance matrices.

### Phase B — Remove synchronous control flow

Move drift, validity, completion and reset flags into GPU buffers.

Avoid Python decisions after every physical iteration.

Keep numerical safety checks: implement device-side validity masks and skip invalid updates rather than simply disabling the checks. Read diagnostics asynchronously or at reporting intervals.

The previous inference engine's captured execution is a useful precedent, but training additionally requires graph-compatible backward and optimizer paths.

### Phase C — Capture the stable training core

Capture:

1. Feature evaluation.
2. Neural forward.
3. Candidate construction.
4. Training objective.
5. Backward.
6. Gradient processing.
7. Optimizer update, where supported.

Initially leave scene generation, replacement and unsupported optimizer operations outside capture.

The current optimizer uses Muon and AdamW. Verify their actual capture compatibility, especially the learning-rate schedule and optimizer state, rather than assuming that capturing the forward pass solves the problem.

### Phase D — Increase batch size

Benchmark packed batches of 8, 16, 32 and 64 scenes, increasing the episode pool accordingly.

Measure:

- Optimizer updates per second.
- Particle-iterations per second.
- Physical simulation steps per second.
- Time to a fixed held-out quality target.
- Dollars to reach that quality.

A batch of 64 doing four updates per second may process substantially more training data than a batch of eight doing six updates per second, but it is not automatically a better optimizer.

### Phase E — Selective compilation

Try `torch.compile` on the stable tensor portions after addressing dynamic graph construction.

I would not begin with compiling the entire training loop. The variable topology, Python episode lifecycle and changing shapes are likely to dominate the engineering effort.

## 3.4 Packing jobs on each 5090

Four jobs per GPU is reasonable as a temporary fleet-utilization experiment.

It is not a substitute for fixing per-job launch overhead.

Benchmark one, two and four jobs on the same GPU and compare **aggregate useful particle-iterations per dollar**. Also measure CPU saturation, context-switch overhead and individual job latency.

Do not infer from 1.3 GB of allocated VRAM that 24 jobs will fit efficiently.

---

# 4. The real-time 3D fish tank

## 4.1 Recommendation

**Build the working 2D PBF tank immediately, then develop a genuinely three-dimensional PBF backend in parallel as the next production milestone.**

I would not invest heavily in coupling many independent 2D slices.

There is an important distinction in the present code: [viewer3d/main.js:351](viewer3d/main.js:351) describes a 2D density field reconstructed into a volume using medial thickness and a meniscus. The optional particle layers also introduce visual depth.

That is sophisticated 2.5D rendering, but it is not a three-dimensional pressure solve. The server's dropped bodies are also 2D bodies spanning the slab.

| Approach | Strength | Limitation |
|---|---|---|
| Current reconstructed 2D PBF | Fastest convincing front-facing demo | No genuine transverse motion |
| Coupled 2D slices | Intermediate depth effects | Complex coupling, artificial seams and questionable pressure transfer |
| **True 3D PBF** | Natural waves, wakes, buoyancy and arbitrary viewpoints | Higher neighbor and rendering costs |
| Grid/particle hybrid | Attractive for larger volumes and global pressure | Larger implementation departure |

## 4.2 Is 20–50K particles enough?

For a representative tank with:

- Width: 1.6 m.
- Water height: 0.2 m.
- Depth: 0.1 m, matching the current viewer slab.

The fluid volume is 0.032 m³.

An approximate lattice gives:

| Particle count | Spacing | Particles through depth |
|---:|---:|---:|
| 10K | 14.7 mm | 7 |
| 20K | 11.7 mm | 9 |
| 30K | 10.2 mm | 10 |
| 50K | 8.6 mm | 12 |
| 100K | 6.8 mm | 15 |

**30K–50K is an attractive initial target for the existing thin tank.**

It is not enough to guarantee detailed aquarium behavior in a substantially deeper tank.

At this scale I would aim for stable bulk water, visible surface motion and convincing interaction with objects several particle spacings across. Fine droplets and capillary surface details can come from secondary rendering effects.

## 4.3 Do not extrapolate the 2D timing linearly

The 3D neighbor count changes significantly.

With \(h=2.6s\), a perfect square lattice has 20 neighbors inside support. A perfect cubic lattice has **80**.

That means the existing `maxn = 64` would truncate ordinary interior particles in 3D, before any impact or compression occurs.

At 50K particles, an 80-neighbor 3D simulation has approximately 20 times as many directed neighbor interactions as a 10K, 20-neighbor 2D simulation.

The current timing is partially launch-bound, so that does not imply a 20× slowdown. But it makes the current 0.79 ms result insufficient evidence for a 3D performance promise.

For the 3D port:

- Use a properly normalized 3D kernel and lattice rest density.
- Recompute the 3D wall-fill integral and derivative.
- Recompute relaxation and artificial-pressure scales.
- Benchmark neighbor capacities of 128 and 160 with overflow diagnostics.
- Use a 27-cell neighborhood for cell width approximately equal to support.
- Retain GPU-resident simulation and rendering buffers where possible.

Begin with 20K, 3×4 and 4×4, alongside a higher-quality 4×6 reference.

## 4.4 What makes an aquarium look real?

My priority order is different from what makes a spectacular fluid demo.

### P0 — Water moves correctly

- A resting surface becomes horizontal and stays quiet.
- A localized poke produces circular waves in 3D, not an identical ridge spanning the tank depth.
- Waves travel, reflect, interfere and decay.
- A dropped object creates a depression, displaced volume, a radiating wave and a short-lived wake.
- Floating objects bob, rotate and settle naturally.
- Dense objects sink without sticking mysteriously to the surface.
- Water does not visibly inflate, shrink, or disappear.
- Corners do not accumulate vibrating particles.

### P1 — The optics agree with the geometry

- The waterline bends the background and partially submerged objects consistently.
- Refraction changes naturally as the camera rotates.
- The glass has visible thickness and plausible edge reflections.
- The meniscus climbs the panes subtly and follows the moving waterline.
- Fresnel reflections strengthen at grazing angles.
- Water remains largely transparent, with modest depth-dependent absorption.
- A submerged object remains visible through the correct optical path, without double images or missing sections.

### P2 — Secondary effects follow the simulation

- Caustics respond to surface normals, rather than moving independently.
- A flat, still pool should not have rapidly dancing caustics.
- Foam occurs around breaking waves and energetic impacts, not as permanent white outlines.
- Entrained bubbles rise and disappear.
- Droplets follow ballistic arcs and merge back into the water.
- Specular highlights follow actual surface curvature.

The current renderer already contains many of these effects. In particular, [main.js:838](viewer3d/main.js:838) generates caustics from time-varying sinusoidal functions.

That may be visually pleasing during motion, but it can betray a settled aquarium. I would drive caustic amplitude and movement from measured surface distortion, eventually deriving them from refracted light directions.

Similarly, the existing two-spacing Gaussian blur and temporal smoothing at [main.js:358](viewer3d/main.js:358) deserve inspection against raw particle motion. They should suppress reconstruction noise without turning real ripples into gelatin.

## 4.5 Visual acceptance sequence

I would standardize a short recording for every production candidate:

| Test | What must be visible |
|---|---|
| 10 seconds untouched | Calm surface, stationary optics, no boiling |
| Gentle center poke | Propagating ripples and reflections |
| Strong off-center poke | Asymmetric splash, returning waves, settling |
| Floating ball | Correct displacement, bobbing and wake |
| Sinking stone | Entry splash, submerged refraction and bottom contact |
| Tilted crate or log | Rotation and stable floating orientation |
| Two objects | Interacting wave fields and sensible collisions |
| Camera orbit | Genuine depth, no flat curtains or detached droplets |
| Slow-motion impact | No tunneling, explosions, or disappearing volume |
| Extended operation | No progressive inflation, drift or frame-time degradation |

Retain the owner's full twelve-scenario release gate from [DEVLOG.md:892](DEVLOG.md:892). The aquarium recording supplements that review; it does not replace the other scenarios.

Measure simulation p95 separately from total displayed frame time. A 0.79 ms solver does not establish a 60 fps aquarium if surface reconstruction, transport and glass rendering consume the remaining frame.

---

# 5. Is the PBF comparison fair?

**Yes as a production comparison. No as a controlled comparison of numerical formulations.**

The shader contains legitimate PBF techniques, several important advantages over the learned step, and a few implementation weaknesses that should be addressed before scaling.

The original PBF paper explicitly employs artificial pressure, acknowledges numerical dissipation and discusses resolution-dependent behavior. These are not inherently illegitimate tricks. They are part of the method's engineering tradeoff. ([mmacklin.com](https://mmacklin.com/pbf_sig_preprint.pdf))

## 5.1 What the implementation gets right

I checked the following:

- The 2D Wendland kernel and derivative are consistent.
- The density constraint includes the self contribution.
- The lambda denominator includes both the particle's own gradient and neighbor-gradient contributions.
- The wall-fill gradient enters both the denominator and correction.
- The Jacobi iteration uses separate input and output position buffers.
- Gravity enters the inertial prediction every substep.
- Boundary projection occurs during prediction and after every density iteration.
- Velocity is reconstructed from corrected positions.
- XSPH uses separate output storage.
- Vorticity confinement is disabled by default.
- Sorting preserves the relationship between old positions, velocities and predicted positions.

I do not see a fundamental algebraic error that invalidates the main result.

## 5.2 P0 — Neighbor lists become stale

This is the most important correctness issue I found.

At [pbf.wgsl:291](webgpu/shaders/pbf.wgsl:291), the solver builds a neighbor list containing only particles initially within \(h\).

At [fluid.js:599](webgpu/fluid.js:599), that list is constructed once per substep and reused for every density iteration, velocity smoothing and spray statistics.

The later kernels discard particles that leave support. They cannot discover particles that enter support after the initial search.

The implementation allows up to 0.5 spacing of correction per iteration, before boundary projection. Six iterations can therefore invalidate the list substantially in difficult configurations.

The likely consequences are:

- Underestimated density following rapid compression.
- Missing pressure interactions at impacts.
- Incorrect damping or spray estimates.
- Increased sensitivity to moving obstacles.
- Artificially favorable performance relative to a solver that maintains complete neighborhoods.

### Recommendation

Implement a neighbor skin:

\[
r_{\rm search}=h+\delta.
\]

Rebuild when the maximum displacement from the list construction positions exceeds \(\delta/2\), including motion caused by boundary projection.

If a larger search radius is used, enlarge the grid cell or search stencil accordingly.

For fixed-cost GPU execution, compare:

- Current frozen list.
- Rebuild after iteration three.
- Padded list with a displacement validity check.
- Rebuild every iteration as a correctness reference.

Report both missing-pair fraction and missing kernel-weight contribution. Missing near-cutoff interactions may have negligible physical importance; measure before committing to a more expensive design.

## 5.3 P0 — Silent neighbor truncation

At [fluid.js:517](webgpu/fluid.js:517), `maxn` is 64.

At [pbf.wgsl:309](webgpu/shaders/pbf.wgsl:309), additional neighbors are silently ignored.

For the present 2D resting lattice, this has considerable margin. During severe impact or compression, it can become a problem.

Truncation can also make neighbor lists asymmetric, destroying the pairwise cancellation that the pressure corrections rely upon.

Add:

- True maximum neighbor count.
- Number of overflowing particles.
- Number of discarded neighbors.
- Count of asymmetric pairs in diagnostic runs.
- A clear failure or fallback when capacity is exceeded.

This is a mandatory change before 3D.

## 5.4 P1 — XSPH can flatter stillness

At [pbf.wgsl:417](webgpu/shaders/pbf.wgsl:417), the solver applies:

\[
v_i' = v_i+c\sum_j
\frac{W_{ij}}{\rho_0}(v_j-v_i).
\]

With \(c=0.02\) and four substeps per frame, this operates **240 times per simulated second**.

That is significant damping of high-frequency velocity variation, even though the coefficient looks small.

Unlike global velocity damping, it preserves uniform translation and, for symmetric lists and equal masses, internal momentum. It is consequently a much more appropriate stabilizer than a global energy limiter for water-like motion.

But the reported still-pool result is not evidence that the raw constraint solver independently settles to 0.002 m/s.

Run:

- XSPH = 0.
- XSPH = 0.005.
- XSPH = 0.01.
- XSPH = 0.02.
- XSPH = 0.04.

Measure velocities immediately before and after XSPH, along with position-derived agitation.

For each substep, record:

\[
\Delta K_{\rm XSPH}
=\frac12\sum_i m_i
\left(\|v_i'\|^2-\|v_i\|^2\right).
\]

If most agitation is continuously created during projection and immediately removed by XSPH, report that explicitly.

Nevertheless, the successful wave transmission and U-tube overshoot are strong evidence that the current damping does not simply freeze the entire liquid.

## 5.5 P1 — Artificial pressure materially contributes to quality

At [pbf.wgsl:367](webgpu/shaders/pbf.wgsl:367):

\[
s_{\rm corr}=
-\frac{0.1}{D_0}
\left(\frac{W(r)}{W(0.2h)}\right)^4.
\]

This is applied even when both particles have zero positive compression.

It is a real repulsive interaction, not merely an optimization aid.

This matters because the learned energy in [fluid.py:327](sim/fluid.py:327) contains no equivalent ordinary-water anti-clustering term.

The PBF solver therefore benefits from a positional regularizer the learned solver lacks.

There is already evidence for its importance: [WEBGPU_LOG.md:673](webgpu/WEBGPU_LOG.md:673) reports approximately 0.049 m/s of agitation with artificial pressure disabled in the earlier tuning configuration, versus approximately 0.003 m/s in the tuned configuration.

Run a controlled factorial experiment:

| | Artificial pressure off | Artificial pressure on |
|---|---|---|
| XSPH off | Raw constraint behavior | Positional regularization only |
| XSPH on | Velocity regularization only | Current production behavior |

Keep 4×6 and omega 0.8 fixed.

Measure:

- Stillness.
- Nearest-neighbor distribution.
- Bulk signed density.
- Occupied area.
- Wave phase and attenuation.
- U-tube period and decay.
- Dam-break spray.

I would also test an equivalent short-range repulsion in the implicit formulation before attributing all churn to optimization failure.

## 5.6 P1 — Four substeps versus one is a major advantage

The PBF physical timestep is \(1/240\) s. The learned optimizer is generally evaluated at \(1/60\) s.

The gravitational displacement per prediction is consequently sixteen times smaller for PBF:

\[
g(1/60)^2 = 2.725\text{ mm},
\]

\[
g(1/240)^2 = 0.170\text{ mm}.
\]

That changes both contact penetration and the difficulty of the nonlinear correction.

For the implicit formulation, holding physical \(k\) and \(s\) fixed also reduces \(R=k\Delta t^2/s^2\) by sixteen.

This suggests one additional **inference-only control** for the existing learned checkpoints:

- 1×K5+J1.
- 2×K2+J1.
- 4×K1+J1.
- 4×J2 classical implicit corrections.

These are diagnostic configurations, not guaranteed valid deployment modes for checkpoints trained at other timesteps.

If four inexpensive substeps substantially improve propagation and reduce churn, the research diagnosis changes from exclusively spatial under-convergence to a combination of spatial and temporal discretization.

The production comparison remains fair because PBF accomplishes all four substeps inside the measured budget.

## 5.7 P1 — Boundary treatment is not identical

PBF at [pbf.wgsl:126](webgpu/shaders/pbf.wgsl:126) projects particle centers to at least half a spacing from solid boundaries.

The implicit formulation at [fluid.py:331](sim/fluid.py:331) uses a soft penalty starting at half a spacing, but its hard clamp at [fluid.py:354](sim/fluid.py:354) permits centers to reach the solid surface.

These are different effective boundary conditions.

There is also a less obvious discrepancy:

- Python computes obstacle fill from the nearest obstacle.
- WGSL combines the fill contributions of every obstacle using inclusion-exclusion.

Near multiple obstacles, their density fields and pressure derivatives differ.

Neither difference invalidates the current result, but both should be documented and controlled in a numerical comparison.

## 5.8 P1 — Moving boundaries need stronger treatment

The PBF shader evaluates obstacle positions at the end of each substep, which is good.

However:

- Collision handling uses endpoint projection, not swept collision detection.
- Obstacle velocity is not explicitly used in the final contact-velocity condition.
- Projection includes the obstacle displacement indirectly through reconstructed velocity, but that does not guarantee nonpenetrating relative velocity.
- Sequential projection against multiple solids can reintroduce a previous contact violation.
- There is no equal-and-opposite reaction on a freely moving obstacle in this shader.

For prescribed slow paddles, this may be adequate.

For an interactive fish tank with quickly dragged or freely floating objects, add:

\[
(v_i-v_{\rm wall})\cdot n\ge0
\]

at active contacts, with appropriate slip treatment, and accumulate reaction impulses and torques for dynamic bodies.

Test fast paddles, corners, narrow gaps, opposing moving obstacles and rapidly dropped objects.

The default 10 m/s velocity cap permits approximately 42 mm of movement per substep. That can be several particle spacings and is not a guarantee against tunneling through thin geometry.

## 5.9 Additional implementation and benchmark concerns

- **Speed and correction caps:** Count how often the 10 m/s and 0.5-spacing limits activate, and measure the energy they remove.
- **Obstacle truncation:** [fluid.js:505](webgpu/fluid.js:505) silently retains only four obstacles. Unsupported geometry should be rejected explicitly or handled correctly.
- **Materials:** The shader assumes equal masses and has no equivalent immiscibility or per-material viscosity machinery. Oil/water and honey are not yet validated by this PBF result.
- **Persistent particle identity:** Sorting rearranges particles every substep. New pressure-history, material, foam or object-coupling state must follow the same permutation.
- **Precision:** The substep clock is accumulated in fp32. Long-running moving-boundary simulations should use a step index or bounded phase representation to avoid progressive phase error.
- **Spray:** Statistics reuse the frozen neighborhood. Recompute final-state neighbors in independent validation.
- **Compression:** The logged 0.9–1.8% values are mean-height deficits relative to the rest lattice, not direct measurements of peak or mean particle compression. Verify both independently.
- **Dam front:** The WebGPU log uses the 98th percentile of near-floor particle positions. `sim/energy_bench.py` also has a different mass-arrival metric. Report both using identical definitions for all solvers.
- **Timing:** The WebGPU log identifies shared-GPU measurements, and the learned 10K measurement is listed as one run. Repeat with exclusive hardware and report median, p95 and worst-frame time. Do not equate these browser results with native PTX timings.

My confidence is high that PBF wins the current production comparison. My confidence in the precise reported speed ratio and universal physical superiority is lower.

---

# 6. My proposed next eight experiments

In priority order:

| Priority | Experiment | Decision |
|---|---|---|
| 1 | PBF 4×6 neighborhood validity and overflow audit | Establish trustworthy reference behavior |
| 2 | PBF XSPH × artificial-pressure factorial | Separate constraint quality from regularization |
| 3 | Classical substep/iteration frontier | Establish the actual implementation to beat |
| 4 | PBF-driven existing 2.5D viewer with dropped objects | Establish the first viable aquarium |
| 5 | Learned checkpoint substep redistribution | Test the temporal-conditioning hypothesis |
| 6 | Matched force-feature and compliance ablations | Determine whether feature deficiency is causal |
| 7 | Tiny learned pressure predictor against cheap PBF | Determine whether learning adds measurable value |
| 8 | Genuine 3D PBF at 20K, 30K and 50K | Establish production feasibility |

Experiments 1–5 do not require new neural training.

I would hold the expensive Galerkin training proposal from round 6 until the existing offline oracle and coarse-correction results demonstrate that it solves something the cheaper classical approach cannot.

## Final acceptance gate

**Water physics**

- Still-pool RMS below 0.1 m/s over seconds 7–10, with a preferred target below 0.02.
- Wave transmission and phase within 20% of a validated reference.
- U-tube signed level crossing, overshoot and realistic decay.
- Below 5% sustained bulk compression and no persistent volume inflation.
- Dam-break front within 10% of reference.
- No silent neighbor overflow, persistent penetration or spontaneous energy growth.

**Learned contribution**

- Demonstrably better than the identical classical configuration with the network disabled.
- Better than deterministic warm-start and relaxation alternatives.
- At least a meaningful measured speed improvement at matched quality, or a meaningful quality improvement at matched cost.
- Generalization to held-out particle spacings, timesteps and geometries.

**Aquarium**

- Real-time displayed 60 fps on target hardware.
- Simulation within its allocated GPU budget, including neighborhood maintenance and object coupling.
- Stable and believable optical behavior at rest.
- Convincing waves, splashes, buoyancy and settling.
- Visual approval across the owner's complete scenario suite.

---

**Bottom line:** The original question was whether a learned optimizer could make water simulation affordable. The new classical implementation demonstrates that ordinary water simulation is already affordable at this scale.

The better research question is now:

**Can a small learned component make an already excellent physical solver faster, more accurate, or capable of handling more difficult situations without sacrificing its physical behavior?**

That is a substantially more defensible research direction, and it allows the owner to have a working aquarium regardless of the outcome of the neural experiments.
