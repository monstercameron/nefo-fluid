[assistant]
I’ll read the project files in order, without running simulations or changing anything.

[assistant]
I’ll trace how stiffness, history, and coarse updates actually work.

[assistant]
I’ll check round five against the current training and reference paths.

[assistant]
The saved audit shows full energy rose after impact, too. I’ll check the conditioning estimates and classical baselines.

[assistant]
The lattice estimate shows why five Jacobi passes barely help. I’ll check how the engine applies stiffness.

[assistant]
**My recommendation: stop treating Batch 6b primarily as a neural-network tuning problem.** The new evidence suggests two separate problems: inadequate transmission of coherent pressure corrections, and inadequate control of energy injection into disordered particle motion. They interact, but fixing one does not necessarily fix the other.

I would develop a hybrid solver: **one global, physics-derived coarse correction per frame, three learned local iterations, and one classical cleanup iteration.** Keep the learned optimizer, but change what it is responsible for solving.

## 1. Diagnosis

I think long-wavelength under-convergence is the leading explanation for the wave tank and U-tube failures. I am less convinced it directly explains the churn.

The three observations have different implications:

- **Wave tank:** Increasing K restores propagation without changing the timestep, constitutive model, or paddle. That strongly implicates the spatial solver.
- **U-tube:** Equalization requires a coordinated flow down one arm, through the throat, and up the other. Local density corrections can be individually reasonable while producing almost none of this collective displacement.
- **Churn:** The classical Jacobi result rules out an exclusively learned-optimizer pathology. However, unresolved pressure, nonlinear density instabilities, repeated boundary projection, and numerical energy injection remain competing explanations.

The inflated wave-tank level deserves separate attention. A one-sided compression constraint does not penalize expansion. A disordered, underdense particle configuration can occupy more volume while satisfying almost every density constraint. Increasing stiffness does not directly correct that.

**The decisive experiment is a spatial decomposition of solver error, not just residual.**

At selected frames, freeze the complete initial state and solve the identical incremental potential using K3, K5, K10, K50, Jacobi, and a tightly converged reference. Define

\[
e_K=x_K-x_*,\qquad r_K=\nabla\Phi(x_K).
\]

For cell sizes \(l=s,2s,4s,8s,16s,32s\), construct a mass-weighted averaging projection \(Q_l\). Measure

\[
V_l=\frac{\|Q_le_K\|_M}{\Delta t\sqrt{M_{\rm total}}},
\qquad
J_l=\frac{\|(I-Q_l)e_K\|_M}{\Delta t\sqrt{M_{\rm total}}}.
\]

These are coherent and disordered velocity errors in m/s. Also record the corresponding projected residuals and residual work. Split cells by fluid connectivity across obstacles; never average through the U-tube divider.

Raw residual magnitude is insufficient because stiff, high-frequency errors can dominate it while having very small displacement.

Then perform a **causal intervention**:

\[
x_{\rm corrected}=x_K+Q_l(x_*-x_K).
\]

Compare against replacing only the complementary fine-scale error. Repeat over short rollouts, recomputing the reference from each current state.

If coarse replacement restores waves and U-tube oscillation but leaves churn, you have separated the problems. If fine replacement restores everything, abandon the global-pressure hypothesis. If neither works, examine the model and boundary treatment.

I would implement this in `sim/forensics/`, borrowing the cell construction from `sim/optimizer.py:78`, and instrument `sim/solver.py:174`.

Two scenario-specific controls:

- `sim/scenarios.py:175`: The paddle starts with approximately 6 cm of empty space before the water. Measure paddle contact, actual injected work, and wave amplitude at several gauges. Include a small-amplitude, initially contacting paddle and a freely evolving sinusoidal surface.
- `sim/scenarios.py:135`: Measure **signed** arm-height difference, throat flux, first zero crossing, and oscillation period. Absolute surface-height differences cannot distinguish oscillation from monotonic relaxation.

For the 1.2-second paddle period, linear finite-depth dispersion predicts a phase speed around 1.38 m/s and group speed around 1.09 m/s at 0.25 m depth. A measured 1 m/s envelope is therefore quite plausible; do not require every observable to travel at \(\sqrt{gh}\). 

## 2. Conditioning

There is an important distinction between **base stiffness ratio and actual simulation stiffness ratio**.

`sim/fluid.py:224` defines

\[
k=R\frac{s^2}{\Delta t^2}.
\]

But `sim/sweep.py:66` preserves physical stiffness when changing frequency. Therefore:

\[
R_{60}=R_{200}(200/60)^2.
\]

Your nominal 3,000 is actually **33,333 at 60 Hz**, assuming that conversion path. The wall ratio becomes approximately 11,111.

For unit masses, fixed active constraints, and neglecting viscosity, the dimensionless Gauss–Newton Hessian is

\[
A=I+R(sJ)^T(sJ)+A_{\rm wall},
\]

where \(J=\partial C/\partial x\). The true Hessian additionally contains the nonconvex term \(k\sum C_i\nabla^2C_i\).

I calculated the interior longitudinal Fourier symbol using your actual 2D Wendland kernel, lattice normalization and support radius \(2.6s\), rather than assuming a generic finite-difference Laplacian.

For dimensionless wavenumber \(q\):

\[
\lambda(q)=1+R|b(q)|^2,
\]

with approximately

\[
b(q)\simeq0.964q,\quad
\max |b|^2\simeq0.702,\quad
D\simeq1+0.136R.
\]

The last expression approximates your GN Jacobi diagonal in an entirely active interior lattice.

Using a rigid-bottom/free-surface quarter-wave approximation, \(q_{\min}=\pi/(2N)\):

| Quantity | 20 particles deep | 45 particles deep |
|---|---:|---:|
| Lowest longitudinal eigenvalue, R=33,333 | 191 | 38.7 |
| Highest axial eigenvalue | 23,388 | 23,388 |
| Longitudinal condition estimate | 122 | 604 |
| Jacobi error retained after 5 iterations | 97.9% | 99.6% |
| Jacobi error retained after 50 iterations | 80.9% | 95.8% |
| Iterations per e-fold reduction | 236 | 1,171 |

Those Jacobi estimates use your relaxation \(\alpha=0.1\):

\[
\rho(q)=1-\alpha\lambda(q)/D.
\]

These are analytical estimates, not measurements of the complete scene. The full GN system also contains nearly divergence-free modes with eigenvalues around one, giving an overall condition scale exceeding \(2\times10^4\). The true Hessian can even be indefinite. Boundaries, inactive constraints and disorder change the spectrum substantially.

**This makes the observed difficulty unsurprising.** A properly constructed two-grid method can eliminate represented smooth errors in one coarse solve. A learned mean-pooling block has no corresponding guarantee.

### What stiffness should a game use?

For approximately hydrostatic water,

\[
C_{\rm bottom}\approx\frac{gH}{k}.
\]

Allowing 5% bottom compression requires roughly \(k\ge49\) at 0.25 m depth and \(k\ge118\ \mathrm{m^2/s^2}\) at 0.6 m.

At base 200 Hz:

| Spacing | Minimum base R for 0.6 m |
|---|---:|
| 13.3 mm | 17 |
| 9 mm | 36 |
| 6 mm | 82 |
| 5 mm | 118 |

Allow margin for dynamic loading and lattice defects. I would prioritize **R200=100 and 300**, with 1,000 as a control.

Better yet, expose physical `k` independently of resolution. Try \(k=200,500,1000\ \mathrm{m^2/s^2}\), deriving R from the actual spacing and timestep.

Three thousand is unnecessarily stiff for this game objective, but not fundamentally impossible at K5 with global preconditioning. Lowering stiffness alone also will not eliminate the slowest modes: while the density term dominates, both the Jacobi diagonal and longitudinal eigenvalue scale with R.

## 3. A coarse correction that actually transmits pressure

The current implementation explains why more network levels have disappointed.

`sim/optimizer.py:78` creates occupied-cell graphs with eight neighboring directions plus self. `CoarseLevel.forward` at line 225 averages learned features, performs mean-message blocks, and adds the same coarse result to every member. `forward` at line 298 processes the levels sequentially.

This provides **communication**, not necessarily a pressure solve:

- No explicit directional divergence or pressure gradient.
- No physical constraint operator on the coarse grid.
- No solid-aware connectivity.
- No guarantee that the returned correction reduces the coarse residual.
- No fresh nonlinear residual between individual coarse levels.

My preferred prototype is a **two-level Galerkin correction in displacement space**, followed by an actual multigrid hierarchy if the prototype succeeds.

At the current candidate, form

\[
r=\nabla\Phi,\qquad
A=M/\Delta t^2+K_{\rm wall}+K_{\rm visc}+kJ^TJ.
\]

Construct a bilinear prolongation \(P\) from vector-valued grid nodes spaced \(4s\) apart to particles. Use fluid-connected interpolation and prevent interpolation across solid boundaries.

Solve

\[
A_c=P^TAP,\qquad
A_cz=-P^Tr,\qquad
\delta x=Pz.
\]

This correction minimizes the local quadratic model over the represented coarse displacements. It includes the effects of density, inertia and contact without inventing a second fluid model.

Use the pair derivatives already present in `sim/fluid.py:396`, including `walls_fill_gradient`. The density contribution can be accumulated directly from \(JP\):

\[
A_{c,\rho}=k(JP)^T(JP).
\]

Do not materialize the full particle Hessian.

For the first quality experiment, solve the small coarse matrix accurately offline. At 10K particles, \(4s\) spacing gives roughly 625 occupied cells before boundary overhead. If the accurate coarse correction does not help, optimizing its GPU implementation is premature.

If successful, implement a fixed-cost hierarchy:

1. One learned smoothing iteration.
2. Restrict the fresh physical residual to \(4s\).
3. Coarsen through \(8s,16s,32s,\ldots\).
4. Apply one pre/post block smoother per level and a tiny dense coarsest solve.
5. Prolongate, accept a descending correction, refresh neighbors.
6. Two learned smoothing iterations and J1.

Use 2:1 physical coarsening even if neural feature levels remain 4 and 16. A proper pressure multigrid solver with irregular solid boundaries is an established route to efficient global coupling. 

The major technical risk is **grad-div locking**: coarse vector interpolation may be unable to express nearly incompressible motions cheaply. If that occurs, switch to a pressure-space formulation. With \(B=M/\Delta t^2+K_{\rm wall}+K_{\rm visc}\), the corresponding linearized dual system is

\[
(k^{-1}I+JB^{-1}J^T)\delta p=-JB^{-1}r.
\]

A pressure hierarchy is attractive because it has one scalar per cell. But do not apply the full unpreconditioned fine displacement reconstructed from a poorly solved dual system; unresolved pressure modes can create enormous corrections.

### Expected GPU costs

Using the measured stage timings in `engine/ENGINE_LOG.md:269` and `engine/ENGINE_LOG.md:303`:

| Stage at 10K | Estimated ms/frame |
|---|---:|
| K3 learned, measured median | 1.04 |
| Coarse mapping and assembly | 0.10–0.25 |
| Fixed coarse V-cycle | 0.12–0.30 |
| Prolongation, acceptance and refresh | 0.08–0.15 |
| J1 | 0.06–0.12 |
| **Total K3 + coarse + J1** | **1.40–1.86** |
| **Total K5 + coarse + J1** | **2.18–2.64** |

The new stage costs are engineering targets, not benchmarks. Use preallocated buffers and captured launches around `engine/engine.py:472`. Measure p95 including rebuilds.

### How to train it

Keep the coarse physical solve deterministic initially. Train the network as the nonlinear fine smoother around it.

Add a terminal coarse-decrement loss:

\[
L_c=\frac12(P^Tr)^TA_c^{-1}(P^Tr).
\]

It has energy units and emphasizes residuals that correspond to expensive coherent displacement errors. Detach \(P,A_c\) during differentiation; differentiate through \(r\). This requires a Hessian-vector product, not differentiating through sparse matrix assembly.

Start with \(L=\Phi+0.25L_c\). A learned coarse solver is worth trying later as a replacement for the deterministic solve, supervised by its correction and physical residual reduction.

I rank the options: **Galerkin correction first, Eulerian pressure-grid warm start second, hydrostatic predictor third, purely learned global solve fourth.**

## 4. Initial guess

A better predictor should materially help settled and slowly evolving flows. It cannot replace global coupling when a paddle starts moving or a dam hits a wall.

The existing `sim/fluid.py:388` predictor already suppresses initial gravitational displacement at rest. It does not retain a spatial pressure estimate.

I would store the previous **solved pressure**, not the previous acceleration:

\[
p_n=k[C(x_n)]_+.
\]

Use this as the initial iterate for the next pressure solve, with roughly 0.5–0.9 retention, reset on invalidated contacts or newly exposed free surfaces. Reconstruct the corresponding correction using the current constraint Jacobian.

Crucially, **do not add this pressure to the next physical penalty**. That would reproduce the unstable cross-step augmented-pressure integrator. It is an initial guess only.

For an alternative, estimate \(p/\rho\approx g(\eta-y)_+\) from connected free-surface heights and initialize the coarse pressure grid. In a U-tube, independent vertical columns cannot determine the horizontal pressure transition through the throat; a connected solve is still necessary.

Implement in `Episode.prepare_step`, `sim/solver.py:56`, with a fresh objective/residual check against the existing predictor. Reject worse predictions.

Expected cost: **0.03–0.10 ms** for pressure reuse, approximately **0.05–0.15 ms** for hydrostatic binning and reconstruction.

## 5. Exact reference gaining energy

**Yes, even converged backward Euler can increase full mechanical-plus-stored energy for a nonconvex potential.** But the current cache does not establish that convergence.

There is already stronger evidence in `results/forensics/physics_cache.json` than the mechanical-energy observation alone:

| Interval | Δ mechanical | Δ stored | Δ full H |
|---|---:|---:|---:|
| 0.5–1 s | +0.4216 | +0.00016 | +0.4217 |
| 1–2 s | +0.4973 | +0.00054 | +0.4978 |

Consequently, post-impact full H rises by approximately **0.920 J/kg**, and almost none is explained by net release of stored energy.

But the corresponding median residuals are approximately **172 and 205 m/s²**. This reference is not demonstrably stationary.

For fixed boundaries, write \(d=x'-x_n\), \(v'=d/\Delta t\), and let \(U\) include gravitational and stored potential. Then

\[
\Delta H=r^Td-\tfrac12\|v'-v_n\|_M^2-2R_{\rm visc}-G,
\]

where

\[
G=U(x_n)-U(x')+\nabla U(x')^Td.
\]

For convex \(U\), \(G\ge0\). Your squared positive density penalty is convex in C, **not necessarily in particle positions**. Negative G can overwhelm backward-Euler dissipation even when \(r=0\).

The cached post-impact totals are approximately:

- Residual work: −8.21 J/kg.
- Numerical dissipation: 35.38 J/kg.
- Convexity gap: −44.51 J/kg.

Large cancellation makes causal attribution particularly dangerous.

One powerful invariant: **from exactly zero velocity, any genuine incremental-objective decrease relative to \(x_n\) implies non-increasing H**, even with a nonconvex potential and static boundaries. Test that independently.

### Validate the instrument

- `sim/exact.py:39`: Check every Armijo trial with a guaranteed complete neighbor list. Currently large trial moves can be evaluated against stale pairs before rebuilding.
- `sim/exact.py:64`: Replace relative-energy stagnation as the convergence certificate with gradient RMS, normalized residual, step decrement and explicit exit reason. Retain FP64 controls.
- `sim/sweep.py:37`: Record H before and after hard projection separately. A minimizer of soft-wall energy followed by clamping is not the same integrator.
- `sim/sweep.py:28`: Include stiffness, spacing, walls, geometry, timestep, initialization and solver version in the cache key.
- `sim/forensics/physics_check.py:50`: Independently differentiate stored U and finite-difference its directional derivative. Current closure partly reuses the same residual algebra, so excellent closure is not sufficient validation.

For moving boundaries, subtract external work, including the changing obstacle-fill potential, not merely direct collision impulses.

Keep H as the accounting energy. If converged controls confirm genuine injection, I would first lower stiffness and test a trust-region GN approximation. For a stronger offline reference, implement a discrete gradient satisfying

\[
\bar\nabla U(x,y)^T(y-x)=U(y)-U(x).
\]

Combined with backward velocity kinematics, this guarantees dissipation at a converged step. Discrete-gradient methods are specifically designed around this energy identity. 

Changing to an SPH pressure formula alone does not guarantee energy consistency.

## 6. Classical baselines

Yes. **Benchmark DFSPH immediately.**

PBF often tolerates compression and uses artificial pressure and velocity corrections to improve appearance. IISPH solves a pressure system iteratively. DFSPH additionally corrects velocity divergence, preventing density errors from accumulating into the next step. Its two solves and pressure reuse make its iteration count fundamentally different from five cold position-optimization iterations. 

None escapes the low-frequency convergence problem mathematically. They manage it through pressure initialization, timestep selection, residual controls and the variables being solved.

My proposed comparison:

| Setting | Budget configuration | Quality control |
|---|---|---|
| Substeps per 60 Hz frame | 2, then 4 if required | CFL-controlled |
| Divergence iterations | 2/substep | Up to 50 |
| Density iterations | 4/substep | Up to 100 |
| Mean positive density error | 0.5% target | 0.1% |
| Pressure warm start | Enabled | Enabled |
| Viscosity | Zero initially | Zero initially |

Use the same Wendland support, geometry, boundary velocities, gravitational acceleration and particle spacing. Correct the moving-boundary contribution to the density derivative. Report actual error when iteration caps prevent meeting tolerance.

An optimized 10K GPU implementation might fit **1–3 ms/frame** at two substeps; that is a budget hypothesis requiring measurement, not a claim about the current engine.

Also repair the existing PBF comparison: `sim/solver.py:376` starts from the adaptive candidate, which omits gravity at rest, and clamps only the outer box. Start from the gravitational inertial target, refresh neighbors, and project against the actual obstacles. Otherwise the U-tube comparison is misleading.

## 7. Batch 6b — next eight experiments

I would spend very little of the remaining $37 until experiments 1–4 identify the mechanism.

For controlled training runs, use this common configuration:

`--weighted --width 96 --levels 4,16 --coarse-rounds 1 --budgets 3,5 --hz 60,60 --reset-history --train-jacobi 1`

Use identical seeds initially. Evaluate K3+J1 and K5+J1 without the limiter first.

| Priority | Experiment | Decision |
|---|---|---|
| 1 | Frozen-step spatial decomposition and oracle coarse/fine replacement, including the ongoing exact controls | Identify which spatial band actually needs correction. |
| 2 | Extend stiffness study to fixed physical k, across two resolutions, with signed density and full-H accounting | Select the softest acceptable fluid. |
| 3 | Corrected PBF and DFSPH wave/U-tube benchmarks | Establish achievable motion and settling independently of NeFO. |
| 4 | Accurate \(4s\) Galerkin correction on existing checkpoints; compare \(2s,4s,8s\), before versus after one learned iteration | Establish the upper bound on physical coarse correction. |
| 5 | Common configuration, `--variety --mode-prob 0.5`, selected physical stiffness | Establish matched-distribution training baseline. |
| 6 | Run 5 plus `--coarse-rounds 2` instead of 1 | Test whether communication depth alone is sufficient. |
| 7 | Run 5 plus `--coarse-correction 4 --coarse-loss 0.25` | Train the hybrid solver against the actual missing correction. |
| 8 | Run 7 plus `--residual-gate 8 --gate-neighborhood --terminal-work-loss 0.25` | Test whether fine-scale stability can improve without sacrificing recovered waves. |

The four 30K training runs nominally cost **$2.40**, excluding additional differentiation and coarse-solve overhead. Reserve most of the budget for replicated seeds and longer runs only after a measured breakthrough.

**New flags and implementation:**

- `--k-water`: Override both stiffness samplers at `sim/train.py:112` and `sim/train.py:189` with \(R=k_{\rm water}\Delta t^2/s^2\). The current sampler excludes base ratios below 300.
- `--mode-prob`: In `variety_scene`, allocate half the episodes explicitly to perturbed pools, tilted surfaces, wave tanks and communicating vessels. Randomize depth, period, width and throat geometry. Hold out the evaluation dimensions.
- `--coarse-correction 4`: Insert the deterministic correction after iteration one, refresh pairs, and expose the same operation in inference. Keep it outside the neural residual gate.
- `--coarse-loss`: Add the projected decrement to `learned_iteration` in `sim/solver.py:174`. Compute it at the accepted terminal state, ideally including the differentiable J1 finish. The existing work loss observes the unclamped proposal before J1, which is not the actual deployed endpoint.

Note that `--variety` currently bypasses the ordinary `--scenarios` path. Passing `--scenarios obstacles,mass` alongside it does not provide targeted wave or U-tube sampling. The current gallery selection gives each individual scenario only a small fraction of training.

**Promotion criteria:** Require all of the following before expanding the batch:

- Still-pool agitation below 0.1 m/s over seconds 7–10.
- Wave amplitude transmission and phase within 20% of the validated classical control.
- U-tube signed level crossing and subsequent decay without premature freezing.
- Less than 5% sustained bulk compression and no persistent 10% volume inflation.
- Dam-break front within 10% of the validated reference.
- End-to-end 10K GPU time below 4 ms, targeting 2 ms.

The central change from round five is that **a solver that settles but cannot carry pressure is now explicitly a failed solver**. I would no longer promote any checkpoint on still-pool agitation alone, regardless of how impressive the improvement looks.
