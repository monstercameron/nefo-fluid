You are an ongoing advisor on this research prototype (optimization and algorithms). Do not write or edit any
files; answer in text only.

Context: review\problem.md and DEVLOG.md.
Your previous review is in review\gemini-review.md and your opinion in
review\gemini-opinion.md.

We rewrote the code as "v4" in response (read the current files):
- sim\fluid.py    Wendland C2 kernel (h = 2.6 spacings), wall-fill density
  compensation (polynomial fit of the kernel mass beyond a wall), augmented-Lagrangian per-particle pressure
  updated once per time step (lambda <- max(0, lambda + k C)), viscosity term with weights frozen at step start,
  neighbour list margin 2 spacings, MAX_MOVE = 0.25 spacing per iteration.
- sim\solver.py   per-particle move truncation, stored log-scale clamp only
  (like NeDO), adaptive initial guess, PBF with the Wendland gradient.
- sim\optimizer.py  message graph filtered to r < h, post-smoothing block
  after coarse levels, clamped cell keys.
- sim\train.py    scene variety (dam break, pool, slosh, drop, double dam),
  horizon caps, log-linear stiffness ramp, LR warmup, grad / batch, broken episodes reset before accept,
  zero-init layers excluded from Muon.
Observation from v1 (before the fixes): the learned solver "exploded" the dam-break block into spray within
0.2 s, which we attribute to the stale-neighbour loss bug you found.

Please answer:
1. Algorithm: anything wrong or risky in the v4 changes (especially the augmented-Lagrangian update rule and
   its interaction with the learned optimizer and with iteration budgets of 5-20, the wall-fill term, the
   viscosity term, the 0.25-spacing truncation which caps total correction per step at 1.25-5 spacings)?
   What is the single most valuable next algorithmic change?
2. Optimization (GPU): we will lock the design soon and then optimize. Given the current code, give a concrete,
   ordered plan for making one solver iteration as fast as possible on one GPU for 2K-50K particles in PyTorch
   (with optional Triton or Warp kernels), with estimated gains. Include training-loop throughput.
Be concrete and critical; cite file and line. Keep it under 1000 words.
