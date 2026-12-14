[assistant]
### Executive Diagnosis (Why Nothing in Batches 4–5 Stopped the Boiling Pool)

Before answering each question, one structural finding from [sim/optimizer.py](sim/optimizer.py#L176-L267) and [sim/solver.py](sim/solver.py#L56-L179) explains why a still pool boils to $0.6\text{--}1.15\text{ m/s}$ even at $K=10\text{--}20$ (Table 10, `pool3d`): **it is not merely under-convergence.** Four mechanisms in the current code structurally prevent a resting fixed point:

1. **No fixed point at $g = 0$ and scale-blind features:** [features()](sim/optimizer.py#L176-L190) divides $g$ by `rms(g)`, so a settled pool ($\|g\|_\text{rms}=10^{-3}$) looks identical to a dam break ($\|g\|_\text{rms}=10^5$). The MLP/LayerNorm/direction head has non-zero biases, so `exp(log_scale) * tanh(...)` outputs $\Delta x \neq 0$ even when $g \equiv 0$.
2. **One global `log_scale` across a $33{,}000{:}1$ stiffness ratio:** At 60 Hz, interior density/wall contacts are $33{,}000\times$ stiffer than free-surface inertia. A single episode-global `(B, 2)` step scale overshoots stiff contacts while adjusting soft modes; the one-sided density penalty rectifies any inward overshoot into outward launch velocity ($C_i < 0$ has zero restoring spring).
3. **`NormalizeSegments` amplifies near-rest noise + 1-step greedy loss:** [NormalizeSegments](sim/optimizer.py#L153-L173) scales every episode's backward gradient to unit norm—giving tiny equilibrium jitter the same gradient weight as a dam impact—while the 1-iteration $E_\text{IP}$ loss never sees how iteration $K$'s residual becomes velocity in `finish_step()`.
4. **Stale cross-frame history:** [Episode.prepare_step()](sim/solver.py#L56-L60) never clears `history.last_gradient` or `history.last_update`, so iteration 0 of frame $n+1$ gets gradients/updates from frame $n$'s different objective (and out of sync after Jacobi).

---

### 1. The Limiter

**Verdict:** Enforcing energy monotonicity is principled in spirit, but the current global velocity rescale in [sim/energy_bench.py](sim/energy_bench.py#L82-L87) is a **cheat that breaks real physics**.

#### What breaks with the current global limiter
- **Kills legitimate splash and elastic rebound:** $E_\text{mech} = \tfrac{1}{2}\overline{|v|^2} + g\bar{y}$ omits stored elastic/wall potential $U_\text{int}(x)$. At impact, KE converts into $U_\text{int}$ (dropping $E_\text{mech}^n$); on the next frame, $U_\text{int}$ rebounds into splash KE—and the limiter clips it away.
- **Non-local energy theft ("action at a distance"):** A numerical kick on 2% of particles near a corner scales down *every* particle's velocity across the tank, slowing legitimate dam-break fronts and wave crests.
- **Momentum & coherent-flow destruction:** Uniformly scaling $v_i \leftarrow \gamma v_i$ damps coherent bulk flow $\bar{v}$ just as hard as sub-grid boiling noise, and if a solver jump lifts $g\bar{y} > E_\text{prev}$, line 87 zeros every velocity in the tank in a single frame.
- **Breaks every forced/open scenario in [sim/scenarios.py](sim/scenarios.py):** A moving paddle (`wave_tank`), buoyant rigid bodies (`pool3d`), or `Recycler` teleporting drain particles to high/fast inlets (`fountain`, `weir`, `sluice`) legitimately raise $E$; clamping $E^{n+1} \le E^n$ cancels the wave maker and freezes the pool to pay for the fountain jet.

#### Why $E_\text{IP}$ itself is NOT a Lyapunov function across steps
Let total physical energy be $H(x, v) = \tfrac{1}{2}\sum_i m_i \|v_i\|^2 + \sum_i m_i G y_i + U_\text{int}(x)$ (density + wall/obstacle penalty, *excluding* viscosity). For *any* approximate iterate $x^{n+1}$ with residual $r = \nabla E_\text{IP}(x^{n+1})$ and $\Delta x = x^{n+1} - x^n = \Delta t v^{n+1}$, dotting $r$ with $\Delta x$ gives the **exact identity**:
$$H^{n+1} - H^n \;=\; \underbrace{r \cdot (x^{n+1} - x^n)}_{\text{solver residual work}} \;-\; \frac{1}{2}\sum_i m_i \|v_i^{n+1} - v_i^n\|^2 \;-\; 2 U_\text{visc}(\Delta x) \;-\; B_{U_\text{int}}(x^n \| x^{n+1})$$
where $B_{U_\text{int}}$ is the Bregman divergence ($\ge 0$ for convex $U_\text{int}$).

Monotone decrease of $E_\text{IP}$ does **not** imply $H^{n+1} \le H^n$. Counterexample: free motion ($U=0, g=0, v^n=1$) overshooting to $v^{n+1} = 1.5$ drops $E_\text{IP}$ by 75% ($0.5 \to 0.125$) while **more than doubling kinetic energy** ($0.5 \to 1.125$) because $r \cdot \Delta x = +0.75 > 0$. Inner-loop $E_\text{IP}$ acceptance prevents blow-ups, not overshoot energy injection.

#### Ranked better designs (by EV per GPU-dollar; all inference-only = $0 training)

| Rank | Design | Cost in PTX | Why it wins |
|---|---|---|---|
| **1** | **Fluctuation-only $H$-limiter with pre-solve external-work accounting** | ~0.04 ms (reuses existing $c=4$ coarse grid + 1 reduction) | Compute $H_\text{before} = H(x^n, v^n; O^{n+1})$ **after** moving obstacles to $O^{n+1}$ and **after** recycling/pokes (see below). After the solve, decompose $v_i^{n+1} = \bar{v}_{c(i)} + \delta v_i$ on the 4-spacing coarse cells. If $H_\text{after} > H_\text{before}$, shrink **only** $\delta v_i \leftarrow \gamma \delta v_i$ first (conserves local linear momentum and preserves bulk waves/splashes!), touching $\bar{v}_c$ only if $\Delta H$ exceeds total fluctuation KE. |
| **2** | **Per-particle residual-work damping (Lagrangian)** | ~0.05 ms (1 grad eval) | Using the identity above, flag particles with positive net solver work $w_i = r_i \cdot \Delta x_i - \tfrac{1}{2}m_i\|v_i^{n+1}-v_i^n\|^2 > 0$ and damp only those particles' $\delta v_i$ (avoiding Eulerian cell-flux errors). Pair with Rank 1 as a global backstop. |
| **3** | **Branchless inner-loop $E_\text{IP}$ acceptance + Jacobi fallback** | ~0.05 ms/iter | If $E_\text{IP}(x_\text{prop}) > E_\text{IP}(x_k)$, take a damped Jacobi step instead (fixed cost, zero host syncs). Prevents catastrophic spikes; does not replace Rank 1 for overshoots. |
| **4** | **Exact-step rejection fallback** | Unbounded | Violates the fixed 4 ms frame budget; reject for games. |

#### Exact external-work accounting (handles paddles, rigid bodies, pokes, and recycling cleanly)
Do **not** integrate boundary forces manually. Separate the step at the boundary update:
1. Apply recycling (`Recycler.apply`), user pokes, and move obstacles to their end-of-step pose $O^{n+1}$ (`viewer_before_step`).
2. Evaluate $H_\text{before} = \tfrac{1}{2}\sum m_i \|v_i^n\|^2 + \sum m_i G y_i^n + U_\text{int}(x^n; O^{n+1})$. Because moving a paddle into water increases $U_\text{obs}(x^n; O^{n+1})$, **$H_\text{before}$ automatically includes the exact boundary work $W_\text{obs} = U_\text{obs}(x^n; O^{n+1}) - U_\text{obs}(x^n; O^n)$**, plus any recycled or poked energy.
3. Minimize $E_\text{IP}(x; O^{n+1})$ with $O^{n+1}$ fixed. Exact implicit Euler guarantees $H(x^{n+1}, v^{n+1}; O^{n+1}) \le H_\text{before}$, so the limiter simply enforces $H_\text{after} \le H_\text{before}$. *(Requires paddle travel $\lesssim 0.5 s$/step; `wave_tank` is $0.3 s$/step.)*

**How to test:** Compare `exact_solve`, `c3-2lvl + current limiter`, and `c3-2lvl + fluctuation H-limiter` at 60 Hz on: (a) dam break 2 s (5%-mass front arrival, p95 height during $t\in[0.8, 1.3]\text{ s}$, KE$(t)$ curve vs exact), (b) drop 2 s (peak crown splash height), and (c) `wave_tank` 5 s (wave amplitude at $x=0.9\text{ m}$—the current limiter will kill waves; the $H_\text{before}(O^{n+1})$ limiter should match exact).

---

### 2. Removing Energy Injection by Construction (30K-Step Recipe)

To settle **without any runtime limiter**, fix both the parameterization (zero-residual fixed point + local stiffness scaling) and the training objective (within-step $K$-unroll + direct energy-injection hinge).

#### Design
1. **Preconditioned fixed-point architecture (`--preconditioned`):**
   - Compute the Gauss–Newton diagonal $D_i$ ([gauss_newton_diagonal](sim/fluid.py#L396-L423)) alongside $g_i$ and form the local preconditioned Newton step $p_i = -g_i / D_i$ (units of metres).
   - **Node features (7 dims, scale-aware):** `soft_clip(p_i / s)` (2), `soft_clip(p_prev_i / s)` (2), `soft_clip(dx_prev_i / s)` (2), and `log10(|p_i|/s + 1e-6) / 6` (1). Reset `p_prev, dx_prev = 0` in `prepare_step()`.
   - **Output head (exact $g=0 \implies \Delta x = 0$ fixed point):**
     $$\Delta x_i = \big(0.1 + 1.9\,\sigma(a_i)\big) \odot p_i \;+\; \bar{p}_i \cdot \tanh(\text{dir}_i)$$
     where $\bar{p}_i = \text{graph.mean}(\|p\|)_i$ (or coarse-pooled neighborhood RMS of $\|p\|$) and `dir_head` is zero-initialized (`a_head` bias set so initial factor is $0.1$, starting training as exact damped Jacobi!).
   - **Why this works:** $D_i^{-1}$ automatically normalizes the $33{,}000{:}1$ stiffness contrast across walls, obstacles, and free surfaces; when $g \to 0$, $\Delta x \to 0$ identically; and the single global `log_scale` controller is eliminated.
2. **Within-step $K$-unroll + exact dissipation loss (`--unroll-step`):**
   - Unroll through all $K \in \{3, 5\}$ iterations of **one** time step (still detached across frames—only ~2.5–3x step time, ~$0.12 per 30K run on half an RTX 5090).
   - Drop unbounded `NormalizeSegments` in favor of floored energy normalization $E_\text{norm} = \max(E_\text{IP}(x_0), 10^{-3} N)$ so settled pools don't get $10^6\times$ gradient amplification.
   - Loss on the actual post-step state $x_K$ (using straight-through box clamp so train matches inference) and $v^{n+1} = (x_K - x^n)/\Delta t$:
     $$\mathcal{L} = \sum_{k=1}^{K} w_k \frac{E_\text{IP}(x_k)}{E_\text{norm}} \;+\; \lambda_\text{diss}\frac{\max\!\big(0,\, H(x_K, v^{n+1}) - H(x^n, v^n)\big)}{E_\text{norm}} \;+\; \lambda_\text{res}\frac{\sum_i g_{K,i}^T D_{K,i}^{-1} g_{K,i}}{E_\text{norm}}$$
     with $w = [0.2, 0.3, 1.0]$ (for $K=3$), $\lambda_\text{diss} = 5.0$, $\lambda_\text{res} = 0.5$. The second term directly penalizes energy injection; the third term kills the terminal residual $r_K$ that drives $r_K \cdot \Delta x$.
3. **Also test the zero-PTX-change ablation:** Run the exact same within-step unroll + dissipation loss + floored normalization + `prepare_step()` history reset on the **current 6-feature architecture** (Run 8 below). If that already settles, it drops into your existing PTX/WGSL engines with zero kernel edits.

**30K-step recipe:** 2-level `(4,16)` and 3-level `(4,16,64)`, `width=96`, `--weighted`, `coarse-rounds=1`, `hz=60,120`, `budgets=3,5`, `horizons-max=2048` (with `horizon_caps` extended to `{128:3, 256:2, 512:2, 1024:2, 2048:2}`—note [sim/train.py](sim/train.py#L29) currently leaves 1024/2048 uncapped!), 30% stiffness ramp, Muon + AdamW, LR `3e-4 -> 1e-6`.  
**How to test:** `energy_bench.py` (10 s, dam break + still pool + drop) with **no limiter, no damping, no Jacobi**. Pass gate: still-pool agitation `< 0.10 m/s`, `rise_pct < 15%`, dam-break front arrival and height within 10% of `ctl-exact`.

---

### 3. Out-of-Distribution Scenes (Obstacles & Multiple Materials)

Inspecting [sim/fluid.py](sim/fluid.py#L280-L361), [sim/optimizer.py](sim/optimizer.py#L78-L97), and [sim/scenarios.py](sim/scenarios.py#L189-L298) shows **four non-training defects** that cause OOD failure even before learning:

1. **Coarse levels pool and pass messages *through solid obstacles*:** In [Level.build](sim/optimizer.py#L78-L97), coarse cells of size `16s` and `64s` span straight across thin barriers (`honey_water` divider is `3s`, `sluice`/`weir`/`pipe` walls are `4–5s`). The coarse GNN tries to equalize pressure *through* solid walls every iteration, fighting the obstacle SDF penalty and boiling the fluid along every barrier.
2. **Capsule & corner `wall_fill` over-pressure:** [walls_fill](sim/fluid.py#L298-L306) uses `min` over obstacles (missing the second wall inside a narrow pipe or corner) and applies a flat-half-space polynomial to thin convex capsules ($r=0.02\text{ m} \approx 1.5s$ in `pipe`/`hourglass`), over-estimating missing density and violently repelling fluid off every capsule—the v4 wall bug repeated on obstacles.
3. **Honey is physically not honey (and never sampled in training):** In [packed_energy](sim/fluid.py#L338-L342), $U_\text{visc} = \frac{\nu}{2\Delta t}\sum w_{ij}\|\Delta x_i - \Delta x_j\|^2$ has effective kinematic viscosity $\nu_\text{kin} \approx 0.71\frac{\nu}{m} s^2$. At $\nu = 40\text{ s}^{-1}$, $m=1.4$, $s=0.01\text{ m}$, $\nu_\text{kin} \approx 0.002\text{ m}^2/\text{s}$, giving Reynolds number $\text{Re} \approx 285$ (and $\sim 580$ at 5K particles!) with frictionless free-slip walls—so even an **exact** solve of `honey_water` will behave like water! Also, [random_materials](sim/scenarios.py#L292-L297) never samples `HONEY`, and `train.py` caps $\nu \le 10$.
4. **Why oil/water didn't separate:** Buoyancy acceleration is only $0.25g$ ($\sim 0.025s$/step), completely drowned out by $0.7\text{--}1.0\text{ m/s}$ solver boiling noise (plus `IMMISCIBILITY = 0.0` at [sim/scenarios.py](sim/scenarios.py#L198) lets noise permanently mix layers).

#### Cheapest path, ranked by EV per GPU-dollar
1. **#1 ($0.05 diagnostic + code fixes first):** Run `exact_solve` on `oil_water`, `honey_water`, `pipe`, and `u_tube` (5 s, 60 Hz) to verify the physics ground truth. Then fix: (a) **block coarse-graph edges** (and fine edges) whose midpoint has `obstacle_sdf < 0` (~10 lines in `Level.build`/`Packed.build`, <1% runtime), (b) inclusion-exclusion across all obstacles within $h$ + curvature scaling on capsule `wall_fill`, (c) make viscosity resolution-independent ($\nu = \nu_\text{kin} / h^2$, honey $\nu_\text{kin} \approx 0.03\text{ m}^2/\text{s}$, add `HONEY` to `random_materials`), and (d) small `IMMISCIBILITY = 0.01` for `oil_water`.
2. **#2 ($0.10–$0.20 training): Preconditioned architecture + `--scenarios obstacles,mass` (NO material-ID conditioning).** Because $p_i = -g_i/D_i$ already folds per-particle mass $m_i$, viscosity $\nu_i$, and obstacle curvature $k_w$ into the input/output scale, the network generalizes to arbitrary densities and viscosities automatically. If obstacle edges still show artifacts after blocking coarse edges, append 3 cheap SDF features `[clamp(d_obs/h, 0, 1), n_x, n_y]` (already computed for `walls_fill`).
3. **#3 ($0 immediate demo patch):** Fluctuation-only $H$-limiter + 1 Jacobi finish stabilizes boiling on OOD scenes immediately, but won't fix coarse bleed-through or under-converged pipes/weirs.
4. **#4 (Reject): Explicit per-particle material-ID conditioning.** Overfits to 3 hardcoded materials, adds engine complexity, and breaks NeDO's physics-agnostic transfer.

**How to test:** Evaluate on all 10 scenarios at 60 Hz ($K=5$) against `exact_solve` on: spray%, agitation, oil–water separation $\bar{y}_\text{oil} - \bar{y}_\text{water}$ at 5 s, honey-vs-water front-arrival ratio, and obstacle penetration fraction.

---

### 4. 3D: Coupled 2D Slices / Cross-Hatch vs. Native 3D Learned Optimizer

**Verdict: Coupled 2D slices and cross-hatch walls are a dead end for game fluids.** Keep `pool3d` as a fun visual demo, do **not** invest further in cross-hatch coupling, and go straight to a **native 3D learned optimizer—gated on 2D settling first.**

#### Why coupled slices / cross-hatch fail
- **Physics:** 3D continuity is $\partial_x u + \partial_y v + \partial_z w = 0$. Parallel slices trap fluid volume inside each slice (a dropped object cannot push water sideways across slices), while cross-hatch walls over-constrain crossings with two conflicting 2D continuity equations, leave unsimulated voids between walls, break mass conservation, and cannot handle general 3D obstacles, pouring, or splashes.
- **Budget:** 6 parallel slices already cost 2.4–4.4x budget (10 ms at $K=10$), and cross-hatching roughly doubles slice count again.

#### What native 3D actually costs in PTX at 10K–50K particles
Scaling from your measured PTX breakdown (`docs/index.html` Table 1 & Fig. 8: 2D 10K at $K=3$ is $0.95\text{ ms}$, $K=5$ is $1.70\text{ ms}$, with `block_fine` + `post_block` taking 75% of runtime):
- **Use 3D-standard $h = 2.1 s$ (not $2.6 s$):** $h=2.6s$ gives ~74 neighbors (3.5x 2D), whereas $h=2.1s$ gives **~38 neighbors (1.8x 2D)**—standard for 3D SPH/PBF.
- **MLP GEMMs (`mma.sync`) are dimension-independent:** The dominant compute in `block_fine` and `post_block` scales with $N \cdot W^2$, **not** 2D vs 3D! Only neighbor search (~6% of iter, 27 vs 9 cells), gradient (~10%, 1.8x), and neighbor gather inside the GNN (~1.8x) grow.
- **3D coarse levels are *cheaper* than 2D:** Cell count drops as $N/c^3$ instead of $N/c^2$ (4x fewer cells at $c=4$).
- **Net 3D PTX multiplier vs 2D:** **~1.35–1.55x per iteration** at equal $N$ and $W$:

| Particles (3D) | $W=96$, $K=3$ | $W=96$, $K=5$ | $W=64$, $K=3$ (est.) | $W=64$, $K=5$ (est.) |
|---|---|---|---|---|
| **10K** ($\sim 22^3$) | **1.3–1.5 ms** (35%) | **2.3–2.6 ms** (60%) | **~0.8–1.0 ms** (22%) | **~1.3–1.6 ms** (36%) |
| **25K** ($\sim 29^3$) | **3.1–3.6 ms** (85%) | 5.5–6.2 ms (145%) | **~1.9–2.3 ms** (52%) | **~3.1–3.6 ms** (85%) |
| **50K** ($\sim 37^3$) | 6.2–7.2 ms (170%) | 10.5–12.0 ms (280%) | **~3.7–4.4 ms** (~100%) | 6.2–7.2 ms (170%) |

*(With $W=48\text{--}64$ plus the shared-memory neighbor staging your engine log already estimated at -30%, **10K fits the 2 ms stretch goal and 25K–50K fits the 4 ms budget**.)*

**How to test before building a 3D engine:** Once 2D settles cleanly with $W=48\text{--}64$, port `fluid.py` + `optimizer.py` to `DIM=3` ($h=2.1s$, 3D Wendland C2) in PyTorch and run one 30K-step 3D dam-break training run (~$0.20) to verify $K=3\text{--}5$ settling quality before writing 3D PTX kernels.

---

### 5. Batch 6 Queue (8 Runs, ~$1.20 Total of $38.80 Remaining)

**Non-training prerequisite (~$0.05, run immediately):** Run `exact_solve` (60 Hz, 5 s) on `oil_water`, `honey_water`, `pipe`, and `u_tube` + finish `ctl-exact` on `energy_bench.py`, so every metric below has a verified floor.

#### Group A — Ready to launch immediately (100% existing [sim/train.py](sim/train.py) flags)

1. **`b6-ood-baseline`** *(matched OOD baseline + immediate demo checkpoint with fluctuation limiter)*
   ```bash
   python train.py --output ../runs/b6-ood-baseline --steps 30000 --width 96 --weighted \
     --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --train-jacobi 1 --scenarios obstacles,mass --scenario-probability 0.6 --max-particles 2000 --seed 317
   ```
2. **`b6-w48-budget3`** *(tests 3D-feasible / 2 ms stretch-goal width `48` on physical walls with the batch-5 recipe)*
   ```bash
   python train.py --output ../runs/b6-w48-budget3 --steps 30000 --width 48 --weighted \
     --levels 4,16,64 --coarse-rounds 1 --hz 60,60 --budgets 3 --horizons-max 2048 \
     --train-jacobi 1 --max-particles 4000 --seed 317
   ```

#### Group B — Highest-EV algorithmic runs (requires ~1–2 h of `train.py`/`optimizer.py`/`solver.py` edits; fix `horizon_caps` for `1024, 2048` first)

**New flags needed:**
- `--unroll-step`: backpropagate through all $K$ iterations of one time step (detached across frames).
- `--diss-weight F`: hinge penalty weight on $\max(0, H(x_K, v^{n+1}) - H(x^n, v^n))$.
- `--res-weight F`: weight on terminal preconditioned residual $\sum g_K^T D_K^{-1} g_K$.
- `--norm-floor F`: replaces unbounded `NormalizeSegments` with $E_\text{norm} = \max(E_\text{IP}(x_0), F \cdot N)$.
- `--reset-history`: zeroes `history.last_gradient` and `history.last_update` in `prepare_step()`.
- `--preconditioned`: switches to the 7-feature $p_i = -g_i/D_i$ fixed-point parameterization ($g=0 \implies \Delta x=0$).
- `--diff-jacobi N`: runs $N$ differentiable Jacobi finish sweeps inside `--unroll-step` before computing loss.
- `--block-coarse-obstacles`: drops coarse/fine graph edges whose midpoint has `obstacle_sdf < 0` (pair with capsule `wall_fill` + honey viscosity fixes).

3. **`b6-unroll-diss-compat`** *(**#1 highest immediate EV/\$**: tests whether unrolled dissipation loss alone solves boiling with **zero PTX/WGSL architecture changes**!)*
   ```bash
   python train.py --output ../runs/b6-unroll-diss-compat --steps 30000 --width 96 --weighted \
     --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --max-particles 2000 --seed 317 \
     --unroll-step --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 --reset-history
   ```
4. **`b6-precond-unroll-2lvl`** *(**#2 EV/\$**: full Q2 recipe—fixed-point $p_i = -g_i/D_i$ architecture + unrolled dissipation loss; cleanly isolates architecture gain vs Run 3)*
   ```bash
   python train.py --output ../runs/b6-precond-unroll-2lvl --steps 30000 --width 96 --weighted \
     --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --max-particles 2000 --seed 317 \
     --preconditioned --unroll-step --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 --reset-history
   ```
5. **`b6-precond-unroll-3lvl`** *(scales Run 4 to 3 levels + 8K particles for 10K-particle game target)*
   ```bash
   python train.py --output ../runs/b6-precond-unroll-3lvl --steps 30000 --width 96 --weighted \
     --levels 4,16,64 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --max-particles 8000 --seed 317 \
     --preconditioned --unroll-step --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 --reset-history
   ```
6. **`b6-precond-w64-fast`** *(slim width-64 3-level model targeting <1.5 ms at 10K in 2D and direct 3D transfer)*
   ```bash
   python train.py --output ../runs/b6-precond-w64-fast --steps 30000 --width 64 --weighted \
     --levels 4,16,64 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --max-particles 4000 --seed 317 \
     --preconditioned --unroll-step --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 --reset-history
   ```
7. **`b6-precond-diffjacobi`** *(tests $K=3$ learned + 1 **differentiable** Jacobi finish—true end-to-end hybrid targeting ~1.1 ms at 10K)*
   ```bash
   python train.py --output ../runs/b6-precond-diffjacobi --steps 30000 --width 96 --weighted \
     --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3 --horizons-max 2048 \
     --max-particles 2000 --seed 317 \
     --preconditioned --unroll-step --diff-jacobi 1 --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 --reset-history
   ```
8. **`b6-precond-ood`** *(full Q3 test: Run 4 + obstacles/multi-material with blocked coarse edges, fixed capsule `wall_fill`, and physical honey viscosity)*
   ```bash
   python train.py --output ../runs/b6-precond-ood --steps 30000 --width 96 --weighted \
     --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3,5 --horizons-max 2048 \
     --scenarios obstacles,mass --scenario-probability 0.7 --max-particles 2000 --seed 317 \
     --preconditioned --unroll-step --diss-weight 5.0 --res-weight 0.5 --norm-floor 1e-3 \
     --reset-history --block-coarse-obstacles
   ```

**Post-Batch-6 decision gate:** Evaluate all 8 runs on `energy_bench.py` (plain *and* with the fluctuation $H$-limiter) + the 10-scenario gallery. Take the winner, run **2 extra seeds** (~$0.25) to clear the single-seed validity threat, and—only once plain agitation `< 0.10 m/s` is verified—start the native 3D port with $W=48\text{--}64$ and $h=2.1s$.
