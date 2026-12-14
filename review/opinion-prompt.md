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
