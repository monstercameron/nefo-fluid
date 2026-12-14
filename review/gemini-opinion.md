NeFO fluid: opinions on the problem
mcp:<thread-id>  completed  antigravity/gemini-4-neon

[user]
You are a second opinion on a research problem. Do not write or edit any files; answer in text only.

# Problem brief: a NeDO-style learned optimizer for fluid simulation

## Background: NeDO (Neural Deformable Optimizer, Zhou, Zhou, Cao, Macklin, Chen, 2026)
- Implicit Euler for cloth is posed as minimizing the incremental potential each time step
  (inertia + stretch + bend + gravity + contact + friction).
- NeDO keeps the physics exact and learns only the solver's update rule. Per iteration:
  1. analytic energy gradient at the current iterate;
  2. per-vertex features = [current gradient, previous gradient, previous update] (3 x 3D = 9 numbers),
     scale-normalized and soft-clipped;
  3. a ~110K-parameter graph network (MLP encoder, one mean-aggregation message-passing block over the
     mesh 1-ring, width 96) outputs a per-vertex direction (tanh) and a per-episode, per-axis log step
     size that is nudged multiplicatively each iteration (controller in [-3, 1]);
  4. update = exp(log_scale) * direction, then a geometric safeguard (Divide-and-Truncate) clips moves so
     nothing intersects.
- The network never sees positions, mesh geometry or material constants, so it generalizes to energies
  it never trained on (stitching, Neo-Hookean tets, plasticity).
- Training: loss = energy after one learned update (no data, no unrolling); a pool of episodes advances
  on the network's own output; horizon curriculum; contact stiffness ramp; random materials; Muon;
  a custom backward that normalizes each episode's incoming gradient to unit norm.
- Reported: matches Newton's per-iteration convergence, far ahead of VBD/Newton per wall-clock;
  65 FPS on a 45K-triangle two-layer outfit at 5 iterations.

## Our transfer to fluids (2D experiment, built today)
- Lagrangian particles, unit mass, 2D poly6 kernel with h = 2.2 x spacing. Per time step minimize
  E(x) = sum 1/(2 dt^2)|x - x~|^2 (gravity folded into x~)
       + k/2 sum max(rho_i/rho0 - 1, 0)^2 (one-sided incompressibility, free surface allowed)
       + kw/2 sum wall_penetration^2,
  with k = stiffness_ratio * spacing^2 / dt^2 (ratio of density Hessian to inertia Hessian, 3e2..1e4).
- Box clamp after each update = the safeguard. Neighbour list built at the first guess of each step
  (radius h + spacing), refreshed when any particle drifts more than half the margin; step capped at one
  spacing per iteration.
- Network: straight 2D port (6 input features). Variants under test: kernel-weighted aggregation, and a
  multiscale version that pools nodes into grid cells of 4 and 16 spacings, passes messages between
  neighbouring cells and adds the result back (to propagate pressure globally).
- Training: same recipe; random tank size, block size, spacing 0.012-0.03, dt 1/400-1/100,
  stiffness ratio 3e2-1e4, up to 1500 particles, iteration budgets 5/10/20, horizons up to 512 steps.
- Baselines: Jacobi (Gauss-Newton-diagonal preconditioned gradient descent on the same energy; only
  stable for relaxation <= 0.2), L-BFGS with strong-Wolfe line search (same energy), Position Based
  Fluids (Macklin & Mueller 2013, its own hard-constraint model, compared on density error).
- Main risk we see: incompressibility is a global, elliptic constraint. A 1-hop learned update should
  remove local density error quickly but may stall on low-frequency error (a resting pool slowly
  compressing) within a 5-10 iteration budget.

Questions:
1. Is the particle incremental-potential formulation a sound target for a NeDO-style learned optimizer? What would you change in the energy (kernel, one-sided density term, walls, viscosity, surface tension)?
2. How serious is the low-frequency / global pressure problem for a 1-hop learned optimizer with 5-20 iterations, and what is the best fix: multiscale pooling, a learned smoother inside multigrid, more message-passing depth, or something else?
3. What failure modes should we expect in self-supervised training on this energy (degenerate solutions, particle clumping, tensile instability, step-size collapse), and how to guard against them?
4. Which baselines and metrics make the comparison fair and convincing?
5. Anything we are missing, including relevant prior work.
Be concrete and critical. Keep it under 900 words.


[assistant]
### 1. Incremental-Potential Formulation
The formulation is mathematically well-posed ($C^1$) as a learned-optimizer target, but four details need fixing before trusting results:

- **Replace poly6 immediately.** $\nabla W_{\text{poly6}}(r) \to 0$ as $r \to 0$ (inflection at $r \approx 0.45h$), which weakens repulsion as particles approach and causes severe pairing/clumping. Unlike PBF (which hacks around this using poly6 for density and spiky for gradients—breaking integrability), NeDO needs an exact scalar energy. Switch to **Wendland C2**, which has a strictly non-negative Fourier transform and provably prevents pairing instability (Dehnen & Aly 2012).
- **Penalty stiffness vs. bounciness.** A quadratic penalty $\frac{k}{2}\max(\rho_i/\rho_0 - 1, 0)^2$ models compressible elastic “jelly” at low $k$ and yields an ill-conditioned Hessian ($\kappa \propto k$) at high $k$. Adding a lightweight **Augmented Lagrangian** dual pressure $\lambda_i \ge 0$ per step—replacing the penalty with $\frac{k}{2}\max(\rho_i/\rho_0 - 1 + \lambda_i/k, 0)^2$—achieves $<0.5\%$ compression at moderate $k \sim 10^2\text{–}10^3$.
- **Walls and kernel deficiency.** Box-clamping after each update zeros wall penetration at the next iteration, fighting the wall penalty gradient. Worse, particles near walls lose ~50% of their kernel support, so $\rho_i$ under-reads until interior particles over-compress against the boundary. Add static boundary-particle density (Akinci et al. 2012) or analytic wall-density compensation.
- **Viscosity (yes), surface tension (skip for now).** Without viscosity, zero-energy tangential shear modes cause particle jitter; an implicit pairwise dissipation term $\frac{\mu}{2\Delta t}\sum w_{ij}\|(x_i - x_i^n) - (x_j - x_j^n)\|^2$ regularizes the Hessian cleanly. Skip surface tension initially—it adds non-convexity that muddies solver evaluation.

---

### 2. The Low-Frequency / Global Pressure Problem
**This is a show-stopper at scale.** A 1-hop network propagates information at most $K \cdot h \approx 10\text{–}20\,\Delta x$ in 5–10 iterations. In a 40-particle-deep tank, the free surface cannot even receive a signal from the floor, and the discrete pressure Poisson condition number grows as $\mathcal{O}(L^2)$ with domain depth $L$. Expect progressive hydrostatic squishing (“spongy pool”) that gets worse as resolution increases.

- **More MP depth** scales only linearly and inflates memory-bandwidth cost per iteration.
- **Your 4/16-cell pooling** is on the right track, but has two traps: (1) adding pooled cell vectors back directly creates discontinuous jumps across cell seams, injecting density spikes—use **smooth bilinear P2G/G2P interpolation**; (2) fixed 4/16 scales still fail when domain size $L \gg 16$.
- **Best fix:** Make NeDO a **learned nonlinear smoother paired with a cheap coarse-grid preconditioner (hybrid multigrid)**. Projecting residuals onto a $4\Delta x$ Eulerian grid ($16\times$ fewer DOFs in 2D, $64\times$ in 3D), running a microsecond coarse Poisson/PCG solve, and smoothly prolongating back kills global hydrostatic modes while the 1-hop GNN resolves nonlinear particle packing and free surfaces. Alternatively, build a full pyramid down to $O(1)$ cells. **Mandatory test:** evaluate zero-shot at $4\times$ larger domain/resolution than training.

---

### 3. Expected Training Failure Modes & Guards
1. **Clumping/pairing** from poly6 $\rightarrow$ switch to Wendland C2; monitor $\min_{i\neq j} r_{ij}/\Delta x$.
2. **`log_scale` collapse during free fall.** Before a falling block hits the tank, $\rho_i \le \rho_0$ everywhere and $x = \tilde{x}$ gives $\nabla E = 0$. The per-episode controller can drift downward during zero-gradient steps and freeze on impact. *Guard:* reset `log_scale` every time step or mask controller updates when $\|\nabla E\| < \epsilon$.
3. **Neighbor-list explosion / OOM.** Early erratic updates collapse particles into one knot ($\mathcal{O}(N^2)$ edges). *Guard:* cap neighbors per particle, cap initial step size to $0.5\Delta x$, and auto-reset episodes if $\max \rho_i/\rho_0 > 3$.
4. **Splash-to-gas degeneracy.** With a one-sided penalty and high $k$, blasting particles outward into spray achieves $E_{\text{density}} = 0$ cheaply. *Guard:* verify monotone energy descent (with backtracking fallback if needed) and log kinetic energy / pool height, not just $E(x)$.
5. **1-step myopic oscillations.** Training only on 1-step $E(x^{k+1})$ can favor over-relaxed steps that induce 2-cycle checkerboard jitter. *Guard:* train across all iteration indices $k \in [0, K-1]$ from the rollout pool, and test 2–4 step truncated BPTT once stable.

---

### 4. Fair Baselines and Convincing Metrics
- **Strengthen same-energy baselines:** Damped Jacobi ($\omega \le 0.2$) is a strawman for elliptic problems. Add **Nonlinear CG (Polak-Ribière)** or **Nesterov/Chebyshev-accelerated Jacobi** (same cheap cost, far faster), **L-BFGS with Armijo backtracking** (strong-Wolfe often stalls on $\max(\cdot,0)^2$'s $C^1$ kink), and **matrix-free Gauss-Newton-CG**.
- **Strengthen fluid baselines:** Include **DFSPH** (Bender & Koschier 2015) and/or **IISPH** (Ihmsen et al. 2014)—the production SPH standards—and warm-start PBF with $s_{\text{corr}}$.
- **Metrics that convince:**
  - $E(x^K) - E^*$ and $\|\nabla E\|$ plotted against **GPU wall-clock ms**, not just iteration count.
  - **99th-percentile and max** density error (mean hides severe floor compression).
  - **500–2000 step hydrostatic tank test:** resting pool height drift, pressure profile vs. $\rho_0 g(H-y)$, and kinetic energy drift.
  - **Zero-shot generalization:** $4\times$ more particles, unseen obstacles/ramps, and unseen energies (added viscosity or rigid coupling at test time—NeDO’s core selling point).

---

### 5. What You’re Missing & Key Prior Work
- **Wall-clock economics (biggest risk for 3D):** Cloth energy + IPC contact gradients are expensive and run on static 1-ring meshes. SPH density gradients are tiny FLOPs on dynamic 15–50-neighbor lists, so a width-96 GNN per iteration may be $10\text{–}50\times$ slower per iteration than DFSPH/PBF at scale (hidden at 1500 particles by launch overhead). Profile GPU time at 50K+ particles early; you will likely need a much slimmer network (width 16–32).
- **Aggregation & equivariance:** Scalar normalized kernel weights $w_{ij} = W_{ij}/\sum_k W_{ik}$ keep NeDO’s position-free generalization while respecting fluid proximity. Note that Cartesian per-axis `log_scale` breaks rotational equivariance.
- **Prior work to cite/contrast:** *IISPH* (Ihmsen et al. 2014), *DFSPH* (Bender & Koschier 2015), *XPBD / Projective Dynamics* (Macklin et al. 2019; Bouaziz et al. 2014), *neural PDE smoothers/preconditioners* (Hsieh et al. 2019—convergence-guaranteed neural iterative solvers; Greenfeld et al. 2019; Luz et al. 2020; Tompson et al. 2017), and *black-box learned particle fluids* (GNS, Sanchez-Gonzalez et al. 2020; CConv, Ummenhofer et al. 2020).
