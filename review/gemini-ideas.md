[assistant]
Beyond the planned GPU pass and prior reviews, wall-clock per simulated second scales as $(1/\Delta t) \times K_{\text{eff}} \times (C_{\text{phys}} + f_{\text{net}} C_{\text{net}})$. Below are 8 concrete experiments targeting those multipliers, ranked by **expected gain per unit of effort**.

---

### 1. Push $\Delta t$ into the implicit regime (`1/60–1/40 s`)
- **Hypothesis:** Stepping at `dt = 1/200` wastes implicit Euler’s unconditional stability; larger steps cut wall-clock/sim-second linearly without hurting visual plausibility.
- **Expected gain:** **3–5×** fewer steps per simulated second.
- **Accuracy risk:** Implicit numerical damping (sluggish waves/splashes) and missed high-speed impacts if $K \cdot \text{MAX\_MOVE}$ is smaller than impact penetration.
- **Smallest experiment:** Zero-shot test `dt=1/100` on `SCENES["dambreak"]` in [bench.py:26](../sim/bench.py#L26) (already inside training’s range), then widen `dt` to `[1/200, 1/40]` in `random_scene` ([train.py:78](../sim/train.py#L78)) and raise `MAX_MOVE=1.0`, `SEARCH_MARGIN=3.0` ([fluid.py:27-28](../sim/fluid.py#L27-L28)).
- **Deciding metric:** ms/sim-sec while keeping `isolated_last_second < 5%`, `p99_last_second < 3%`, and wave-arrival / `mean_height(t)` within ~15% of the `dt=1/200` reference.

### 2. Temporal warm-start of the solver correction
- **Hypothesis:** In coherent flows, last step’s net pressure/wall displacement $\Delta x_{\text{corr}}^{n-1} = x^n - \tilde{x}^n$ closely predicts step $n$’s correction. Unlike cross-step AL, shifting only $x^{(0)}$ leaves $E(x)$ unchanged and unconditionally stable, slashing iterations $K$.
- **Expected gain:** **1.5–3×** (cuts $K$ from 10 to 3–6).
- **Accuracy risk:** Overshoot/ringing on sudden wall or pool impacts; dampen with $\gamma \in [0.5, 0.85]$ or zero out when acceleration flips.
- **Smallest experiment:** Store `self.last_corr = self.candidate - self.inertial` in `Episode.finish_step` ([solver.py:83](../sim/solver.py#L83)) and add `gamma * last_corr` inside `initial_guess` ([fluid.py:247](../sim/fluid.py#L247)); sweep `gamma` and `K in {3, 5, 10}` in `bench.py` on existing v5 weights.
- **Deciding metric:** Smallest `K` matching `K=10` on `p99_last_second`, `isolated_last_second`, and energy gap `(E - E*)/(E0 - E*)` across `dambreak` and `drop`.

### 3. Softened stiffness + 1–2 classical PBF cleanup passes
- **Hypothesis:** `stiffness_ratio = 3e3` forces ~10 iterations mainly to fight ill-conditioning. Solving at `3e2` (10× better conditioned, already in training) in 2–4 learned iterations captures bulk fluid motion, while 1–2 cheap PBF passes clamp residual compression without PBF’s over-stiff sluggishness.
- **Expected gain:** **2–4×** fewer learned iterations per step.
- **Accuracy risk:** Breaks exact variational consistency; PBF’s position projection feeds into `v = (x_new - x_old)/dt`, potentially adding subtle damping or wall jitter.
- **Smallest experiment:** Add a `hybrid_step` in [solver.py:186](../sim/solver.py#L186) running `k_learned in {2, 3, 4}` calls to `learned_iteration` at `stiffness_ratio=3e2`, followed by `k_pbf in {1, 2}` inner iterations of `pbf_step` ([solver.py:247](../sim/solver.py#L247)) before `finish_step`; test zero-shot in `bench.py`.
- **Deciding metric:** ms/sim-sec at `max_compression_peak < 3%`, `p99_last_second < 1%`, `isolated_last_second < 5%`, and realistic dam collapse (`mean_height`) vs converged reference.

### 4. Adaptive per-step iteration budget (chunked early exit)
- **Hypothesis:** Fixed `K=10` wastes most iterations on free-fall, calm-slosh, and settled frames where 2–4 iterations already bound compression.
- **Expected gain:** **1.5–3×** average ms/sim-sec across transient rollouts.
- **Accuracy risk:** Early exit on small local compression can let slow hydrostatic slump accumulate; gate exit on *both* `p99` compression and gradient RMS, with a minimum of 2 iterations.
- **Smallest experiment:** In `learned_step` ([solver.py:186](../sim/solver.py#L186)), check `compression(...).quantile(0.99) < tol_c` and `grad.rms < tol_g` every 2 iterations (compatible with 2-iter CUDA graphs; negligible sync cost at 10K+ particles) and break early.
- **Deciding metric:** Mean iterations/step (and ms/sim-sec) at matched `p99_last_second`, `isolated_last_second`, and final `mean_height` vs fixed `K=10`.

### 5. Batched multi-scene inference (aggregate throughput)
- **Hypothesis:** At 2K–5K particles, one scene underutilizes GPU SMs and weight-load bandwidth; stepping $B$ scenes jointly in one packed graph amortizes kernel and linear-layer overhead. (Improves multi-scene throughput for sweeps/RL/data gen, not single-scene latency.)
- **Expected gain:** **4–10×** aggregate simulated seconds per wall-clock second at 2K–5K particles.
- **Accuracy risk:** None—episodes are segment-isolated (also validates no cross-episode leakage).
- **Smallest experiment:** Add a batched rollout loop in [bench.py:63](../sim/bench.py#L63) stepping `B in {1, 4, 8, 16, 32}` episodes together via the existing `learned_iteration` ([solver.py:127](../sim/solver.py#L127)) and `accept_learned` ([solver.py:169](../sim/solver.py#L169)).
- **Deciding metric:** Aggregate `B * sim_seconds / wall_seconds` vs `B`, with max position discrepancy vs `B=1` `< 1e-5`.

### 6. Per-cell (grid-only) GNN replacing particle message passing
- **Hypothesis:** Even after CSR/BF16, fine particle message passing touches ~1.1M irregular edges/iter at 50K particles. Deleting fine particle-particle edges completely—keeping only a tiny pointwise particle MLP plus a dense 2D CNN on $2s\text{–}4s$ cells (4–16× fewer nodes, TensorCore-friendly 3×3 stencils)—removes the primary HBM bottleneck at 50K+.
- **Expected gain:** **4–10×** faster network forward at 20K–50K+ particles.
- **Accuracy risk:** Sub-cell clumping/pairing because particles in the same cell share smooth grid features; the pointwise MLP on per-particle `[g, g_prev, dx_prev]` must handle local repulsion.
- **Smallest experiment:** In `LearnedOptimizer` ([optimizer.py:217-237](../sim/optimizer.py#L217-L237)), drop `self.blocks`/`self.post` (`MeanGraphBlock`), keep a width-48 pointwise MLP, and splat/gather bilinearly to a dense `2s`/`8s` `Conv2d` grid; train in `train.py` and benchmark on `dambreak`, `big`, and a 50K timing test.
- **Deciding metric:** Network ms/iter at 50K particles, `p99_last_second`, `isolated_last_second`, and min pairwise distance $\min r_{ij}/s$ vs `v5-ms`.

### 7. Once-per-step amortized learned preconditioner ($P_i, \beta_i$)
- **Hypothesis:** Calling the GNN *once* per time step to predict a per-particle SPD $2\times 2$ preconditioner $P_i = L_i L_i^\top$ and momentum $\beta_i$, then running $K$ cheap pure-physics iterations $x^{k+1} = x^k - P_i g_i^k + \beta_i \Delta x^{k-1}$, eliminates ~85–90% of GNN cost while remaining general to any energy.
- **Expected gain:** **3–6×** faster per time step.
- **Accuracy risk:** Preconditioner staleness during violent collisions; mitigate by refreshing every 4–5 iterations (2 GNN calls/step).
- **Smallest experiment:** Add a 4-output head (`L_00, L_10, L_11, beta`) to `LearnedOptimizer` ([optimizer.py:221](../sim/optimizer.py#L221)), run 1 GNN pass + 5 inner gradient steps in `learned_iteration` ([solver.py:127](../sim/solver.py#L127)), and train on `E(x^5)` in `train.py`.
- **Deciding metric:** Wall-clock ms/step to reach the same energy gap and `p99_last_second` as 10 full GNN iterations.

### 8. Teacher-distilled, FFN-free slim student network
- **Hypothesis:** `MeanGraphBlock`’s Transformer-style `4×` FFN (`width -> 4*width -> width`) and dual `LayerNorm`s ([optimizer.py:177-187](../sim/optimizer.py#L177-L187)) dominate activation bandwidth at 50K particles. Distilling a converged `v5-ms` teacher avoids the instability of training tiny networks from scratch.
- **Expected gain:** **3–6×** faster GNN forward at 20K–50K+ particles.
- **Accuracy risk:** Fragility on out-of-distribution stiffness/scenes; mitigate with 2k steps of randomized energy fine-tuning after distillation.
- **Smallest experiment:** Add a `width=24`, single-linear+SiLU (no 4× FFN, no LayerNorm) block in [optimizer.py:177](../sim/optimizer.py#L177); in [train.py:186](../sim/train.py#L186), minimize `MSE(u_student, u_teacher)` against frozen `runs/v5-ms/weights.pt` for 3k steps, then energy-loss fine-tune for 2k steps.
- **Deciding metric:** GNN ms/iter at 50K particles and parity on `isolated_last_second`, `p99_last_second`, and `mean_height` vs `v5-ms`.

---

**Stacking note:** #1–#4 can be tested immediately on `v5` with minimal code; combining **#1 (3× larger $\Delta t$) × #2/#4 (2× fewer iters) × #6 or #7 (4× cheaper net)** compounds to **~20–30×** beyond the GPU kernel pass.
