NeFO fluid: code and training review
mcp:<thread-id>  completed  antigravity/gemini-4-neon

[user]
You are reviewing a research prototype. Do not write or edit any files; answer in text only.

Read these files (absolute paths):
- review\problem.md   (what we are doing and why)
- DEVLOG.md            (decisions and results so far)
- sim\fluid.py         (energy, kernel, neighbour lists, baselines' helpers)
- sim\optimizer.py     (the learned optimizer: features, graph, coarse levels)
- sim\solver.py        (time stepping, learned iteration, Jacobi, L-BFGS, PBF)
- sim\train.py         (self-supervised training loop)
- sim\bench.py         (benchmarks and exports)
For reference, the original NeDO implementation is at <nedo checkout>
(nedo\nn\network.py, nedo\solver\solver.py, nedo\train\runner.py, nedo\train\pool.py).

Review the models and the training work:
1. Correctness bugs: energy and gradient, the poly6 kernel and rest density, neighbour-list validity,
   packing of several episodes into one graph (offsets, segments, per-episode normalization), the
   NormalizeSegments backward, history handling across iterations and time steps, the coarse levels.
2. Faithfulness to NeDO: anything we ported wrong or dropped that matters.
3. Training recipe: curriculum, stiffness ramp, scene randomization, iteration budgets, horizons,
   reset rules, learning-rate schedule, Muon/AdamW split. What would you change first?
4. Benchmark fairness: Jacobi relaxation tuning, L-BFGS setup and the E* reference, PBF settings,
   metrics.
5. GPU performance: the main inefficiencies and the order you would fix them in.
List findings most severe first, each with file and line, the concrete failure it causes, and a fix.
Keep it under 1200 words.


[assistant]
**Verified sound:** The 2D poly6 normalization ($4/\pi h^8$) and `lattice_rest_density` ([fluid.py:21-28](../sim/fluid.py#L21-L28)), `packed_energy` pair/segment sums ([fluid.py:113-127](../sim/fluid.py#L113-L127)), `gauss_newton_diagonal` ([fluid.py:179-198](../sim/fluid.py#L179-L198)), `NormalizeSegments` backward and per-episode `features` ([optimizer.py:135-172](../sim/optimizer.py#L135-L172)), and `History` carryover across iterations/steps match NeDO's math.

Below are the issues, ordered most severe first within each area.

---

### 1. Correctness Bugs

1. **Stale neighbor list inside the training loss (`after`)** — [solver.py:119-124](../sim/solver.py#L119-L124), [fluid.py:50](../sim/fluid.py#L50)
   - *Failure:* `search_radius = h + s` gives a $1.0s$ pairwise margin ($0.5s$ per particle), yet `max_log = log(s)` allows $\sqrt{2}s$ displacement per particle ($2\sqrt{2}s$ pairwise) in a single iteration—on top of up to $0.5s$ pre-existing drift. Because `refresh_drifted` runs *after* `after = packed_energy(proposal, ..., pairs, ...)`, newly colliding particles get **zero** density penalty in the training loss, incentivizing large interpenetrating jumps.
   - *Fix:* Either cap single-step move to $\le \frac{1}{4}\text{margin}/\sqrt{2}$ (or widen `search_radius` to `h + 3*s` and refresh at `0.5*(margin - 2*sqrt(2)*max_step)`), or refresh `pairs` on `proposal` before evaluating `after`.

2. **Poly6 gradient vanishes as $r \to 0$ (clumping instability)** — [fluid.py:118](../sim/fluid.py#L118), [solver.py:210](../sim/solver.py#L210)
   - *Failure:* $|\nabla W_{\text{poly6}}(r)| \propto r(h^2-r^2)^2$ peaks at $r = h/\sqrt{5} \approx 0.98s$ and drops to $0$ at $r=0$. Below rest spacing, repulsion *weakens* as particles approach, creating a non-convex region where compressed particles pair/clump. The same bug cripples `pbf_step`, which also omits Macklin & Müller's Spiky gradient and $s_{\text{corr}}$.
   - *Fix:* For the variational energy, switch density to a kernel with strong short-range repulsion (e.g., cubic/quintic B-spline or Spiky, or add a short-range repulsive core). In `pbf_step`, use the 2D Spiky gradient and $s_{\text{corr}}$.

3. **Step-size cap and box clamp kill training gradients** — [optimizer.py:239-240](../sim/optimizer.py#L239-L240), [solver.py:122](../sim/solver.py#L122)
   - *Failure:* (a) `torch.minimum(log_scale, max_log_scale[:, None])` inside `forward` gives **zero gradient** to `scale_head` whenever `previous_log_scale + controller > max_log`, blinding the controller to overshoots at the cap. (b) `packed_clamp_box` inside the training forward pass zeroes gradients for particles pushed outside `[0, tank_width] x [0, inf)`, removing penalty for pushing deeper past walls.
   - *Fix:* Match NeDO ([nedo/solver/solver.py:243](NEDO_ROOT/nedo/solver/solver.py#L243)): clamp `log_scale` only when storing `next_history` (not inside the differentiable step), and drop `packed_clamp_box` from the training loss (soft walls at `0.5*s` already penalize wall penetration; apply box clamp only to accepted state or with straight-through if needed).

4. **Unweighted graph uses stale Verlet buffer edges (`h + s`) instead of `h`** — [optimizer.py:123-130](../sim/optimizer.py#L123-L130)
   - *Failure:* When `weighted=False`, `Graph` averages over all Verlet pairs ($r < 3.2s$, >2x too many edges), so the receptive field jumps discontinuously on every neighbor refresh and includes non-interacting particles. When `weighted=True`, edges with $r \ge h$ get zero weight—confounding the `v1` vs `v2` ablation and wasting >50% of message-passing work.
   - *Fix:* Filter `pairs` to $r < h$ when building the message-passing `Graph`.

5. **Coarse-level grid seams, missing post-smoothing, and unclamped keys** — [optimizer.py:80-82](../sim/optimizer.py#L80-L82), [optimizer.py:194-202](../sim/optimizer.py#L194-L202), [optimizer.py:228-233](../sim/optimizer.py#L228-L233)
   - *Failure:* Coarse levels run *after* all fine blocks with no fine post-smoothing, adding piecewise-constant shifts on fixed world-anchored cells (causing cell-boundary compression seams and breaking translation equivariance). Also `cx` is unclamped (can overflow into `segment+1` if `x` escapes) and `cy` has no `min=0` clamp.
   - *Fix:* Place a fine `MeanGraphBlock` after coarse prolongation (V-cycle post-smoothing), optionally bilinearly interpolate or jitter grid origin, and clamp both `cx, cy` to `[0, base - 3]` before `+ 1`.

6. **Broken-episode handling poisons stats and runs stale refreshes** — [train.py:145-162](../sim/train.py#L145-L162)
   - *Failure:* `accept_learned` runs *before* checking `broken = ~isfinite(after)`, calling `refresh_drifted` on `Inf` positions and poisoning `window["decrease"]` for 200 steps. A single bad episode skips the entire optimizer step while still advancing the other 7 episodes.
   - *Fix:* Mask finite episodes before updating stats/accepting; re-run backward on valid episodes only (like [nedo/train/batch.py:620-627](NEDO_ROOT/nedo/train/batch.py#L620-L627)) and reset bad episodes immediately.

---

### 2. Faithfulness to NeDO

- **Missing `horizon_caps`** ([train.py:26-28,78](../sim/train.py#L26-L28) vs [nedo/train/pool.py:144-146](NEDO_ROOT/nedo/train/pool.py#L144-L146)): A 512-frame episode takes ~12,000 training steps to finish (mean budget 11.7 × 512 × pool/batch). Without caps, 256/512-frame episodes monopolize the pool of 16, starving early collapse/impact diversity.
- **Zero-initialized `CoarseLevel.back` sent to Muon** ([train.py:87-88](../sim/train.py#L87-L88), [optimizer.py:194-196](../sim/optimizer.py#L194-L196)): NeDO keeps zero-init output layers in AdamW; putting `CoarseLevel.back.weight` in Muon orthogonalizes its step-1 gradient into a large jump, breaking the baseline-start property.
- **Gravity init instead of NeDO's `adaptive` init** ([solver.py:51-52](../sim/solver.py#L51-L52) vs [nedo/solver/solver.py:39-40](NEDO_ROOT/nedo/solver/solver.py#L39-L40)): Starting every step at `x + dt*v + dt^2*g` slams resting pools into the floor on iteration 0, worsening low-frequency compression. Use `inertial` (`x + dt*v`) or adaptive gravity clamping as the initial guess (keeping `inertial` target unchanged in `E`).
- **Missing post-backward `grad /= batch_size`** ([train.py:143-147](../sim/train.py#L143-L147) vs [nedo/train/runner.py:180-182](NEDO_ROOT/nedo/train/runner.py#L180-L182)): `NormalizeSegments` cancels loss scaling, so gradients are 8x larger (minor for Muon, shifts AdamW `eps` and breaks invariance to partial batches).

---

### 3. Training Recipe

- **Rejection sampling skews away from hard tall/fine scenes** ([train.py:41-46](../sim/train.py#L41-L46)): Rejecting `(block_w/s)*(block_h/s) > 1500` heavily discards small `spacing` and tall columns—yet `dambreak` has 1,800 particles and `big` has 7,665. All training scenes are single bottom-left blocks (no hydrostatic pools, drops, or colliding blocks).
- **Linear stiffness ramp & no LR warmup** ([train.py:29-32,61-69](../sim/train.py#L29-L32)): Multiplying `[3e2, 1e4]` by `0.01` creates gas-like fluid (`stiffness_ratio = 3`) early, then rushes linearly through `[0.01, 0.1]` in 900 steps while LR starts at `3e-4` (3x NeDO's `1e-4`) and decays before long horizons unlock.
- **Health check misses clumping & wastes work** ([solver.py:85](../sim/solver.py#L85), [train.py:159-162](../sim/train.py#L159-L162)): `healthy()` checks only `|v| < 50` at frame end (ignoring density blowup) and `finish_step()` runs `build_pairs` right before discarding finished/unhealthy episodes.

**Change first:** (1) Fix the stale-pairs / `max_log` / `packed_clamp_box` bugs; (2) add `horizon_caps` (e.g., max 2 slots each for 128/256, drop 512 or keep short horizons active); (3) sample `(nx, ny)` directly up to `max_particles` across diverse setups (dam break, resting pool, drop) and ramp the upper `stiffness_ratio` bound log-linearly; (4) exclude `CoarseLevel.back` from Muon and add short LR warmup.

---

### 4. Benchmark Fairness

- **L-BFGS is unfairly slowed ~3x and solves a different problem** ([bench.py:110-114](../sim/bench.py#L110-L114), [solver.py:173-190](../sim/solver.py#L173-L190)): (a) `h + 3s` pair list has ~2.6x more pairs; (b) `max_iter=1` in a loop forces a redundant `closure()` call per step; (c) `episode.energy(x)` is timed inside the loop ([solver.py:189-190](../sim/solver.py#L189-L190)), unlike `run_learned`/`run_jacobi`; (d) L-BFGS omits `clamp_box` and never refreshes `pairs` over 2,000 iters, so `E*` can minimize a different energy if particles drift $>1.5s$.
  - *Fix:* Use a single `LBFGS` call with a callback/hook (or exclude logging time), refresh/verify pairs on `E*`, and match boundary handling.
- **Jacobi tuning is coarse and mis-scored** ([bench.py:117-131](../sim/bench.py#L117-L131)): `alphas=(0.1, 0.2, 0.35, ...)` skips `[0.15, 0.30]`, scores `E_10/|E_0|` instead of `(E_10 - E*)/(E_0 - E*)`, tunes only for 10 iters, and has no step cap. Add a stronger classical baseline (PCG or Nesterov-Jacobi) if claiming speedup over classical solvers.
- **Snapshots bias toward `learned10`** ([bench.py:176,200](../sim/bench.py#L176)): Evaluating convergence only on `learned10` states with warm-started `History` favors `learned`; also test snapshots from a converged rollout.
- **Metrics miss the main risk (slump)** ([bench.py:60-62](../sim/bench.py#L60-L62)): Mean compression over all particles is diluted by zero-clamped free-surface particles. Add **fluid center-of-mass / column height (slump)**, **interior-only mean & 99th-percentile compression**, and **per-step rollout energy gap**.

---

### 5. GPU Performance (Fix Order)

1. **Remove host syncs & redundant energy/grad passes** ([optimizer.py:83-96](../sim/optimizer.py#L83-L96), [solver.py:104-124,140](../sim/solver.py#L104-L124), [train.py:145,153](../sim/train.py#L145)):
   - `Level.build` causes **~19 syncs/level/iter** (`torch.unique` + 9× `where[found]`/`ids[found]`); replace with fixed-grid scatter/dense cell indexing without `nonzero`.
   - Write an analytic energy+gradient `autograd.Function` (like NeDO's `_TotalEnergy`), **reuse `proposal_grad`** as the next iteration's input gradient (halves physics cost), and skip `after` completely when `train=False` ([solver.py:123](../sim/solver.py#L123)).
   - Combine `grads_finite`, `broken`, and `drift` into **one** D2H sync per step.
2. **Cache `NodeFields` & `Packed` across iterations + filter edges** ([solver.py:97,108](../sim/solver.py#L97)): Rebuild `Packed` only when `pairs` refresh, keep only $r < h$ edges, and switch `Graph.mean` from atomic COO `index_add` to sorted CSR `embedding_bag` (like [nedo/nn/network.py:72](NEDO_ROOT/nedo/nn/network.py#L72)).
3. **Replace dense $O(N^2)$ `cdist` with a 2D spatial cell-grid** ([fluid.py:134-138](../sim/fluid.py#L134-L138)): Eliminates 235 MB allocations on `big` and scales past 10K particles.
4. **Compile & CUDA-graph the tiny launch-bound network** ([train.py:90-93](../sim/train.py#L90-L93)): Use `AdamW(..., fused=True)`, `torch.compile` the network and `Muon.step`, and bucket-pad node/edge counts into CUDA Graphs (following [nedo/train/batch.py:406](NEDO_ROOT/nedo/train/batch.py#L406)).
