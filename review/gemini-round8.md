[assistant]
### 1. 3D PBF Over-Damping: Ranked Causes & Fix

Why it is insensitive to `omega`, `xsph`, `scorr`, `iterations`, `substeps`, and `N` narrows this sharply—notice first that `bilateral` is **not** exposed in `readOpts()` ([tank3d.js:517-522](webgpu/tank3d.js#L517-L522)), so the sweep kept the two-sided bulk constraint on throughout.

#### Ranked causes
1. **Two-sided bulk density constraint (`bilateral = 0.92`) + discontinuous cutoff ([pbf3d.wgsl:482](webgpu/shaders/pbf3d.wgsl#L482), [tank3d.js:39](webgpu/tank3d.js#L39)).**
   - Every particle with `dens > 0.92` gets **attractive negative pressure ($\lambda > 0$)** whenever $C < 0$, plus a jump discontinuity right at `dens = 0.92` ($\lambda$ jumps from $0$ to $+0.08/\text{denom}$).
   - **Shear-cage / tensile locking:** In a particle packing, volume-preserving wave shear causes $1\text{–}3\%$ discrete kernel-density ripples. One-sided PBF (as in 2D [pbf.cu:293](engine/pbf.cu#L293), where waves travel at 2.1 m/s) ignores negative fluctuations; two-sided PBF inelastically yanks every trailing gap back together and pulls fluid onto the glass panes via `fill_glass` whenever a trough drops `dens` below 1.
   - **Matches every symptom:** Directly explains **"almost no free droplets"** (emerging splashes are pulled back into the bulk), and is **invariant** to `xsph`, `scorr`, `N` (local cage geometry is fixed by $h/s$), and even *worsens* or cancels gains when you raise `iterations` or `substeps` (tighter locking / more inelastic projections per second).
2. **Under-converged, zero-warm-start PBF position projection + velocity reconstruction $\mathbf{v} = (\mathbf{x}^*-\mathbf{x})/\Delta t$ (the PBF → DFSPH gap).**
   - From [DEVLOG.md:1080](DEVLOG.md#L1080), the resting 26 cm tank sits at **`mean density ratio = 1.0254`** (2.54% compression under 13 cm mean head $\implies$ effective sound speed $c_s \approx 7.1\text{ m/s}$).
   - For the 1 m slosh mode ($k_1 = \pi/W \approx 3.14\text{ m}^{-1}$, $h \approx 0.034\text{ m}$), $(k_1 h)^2 \approx 0.011$: 4 Jacobi iterations with $\omega=0.7$ remove only a tiny fraction $\beta_{k_1} \ll 1$ of the global hydrostatic mode per substep.
   - Because PBF resets $\lambda = 0$ every substep and reconstructs $\mathbf{v} = (\mathbf{x}^*-\mathbf{x})/\Delta t$, each compressible/lagged mode loses energy factor $(1-\beta_k)$ per substep, amplifying backward-Euler wave damping $\frac{1}{2}\omega_w^2 \Delta t$ by roughly $1/\beta_k$ ($\sim 10\text{–}20\times$, landing right at $\tau \sim 1\text{–}2\text{ s}$ for slosh and $\sim 0.5\text{ s}$ for poke ripples). Raising `N` shrinks $h$, which shrinks $(k_1 h)^2$ and *reduces* $\beta_{k_1}$, cancelling resolution gains; raising `iterations` or `substeps` modestly while `bilateral=0.92` is on trades lower lag for tighter two-sided locking.
3. **Short 3D kernel support ($h = 2.1 s$, [tank3d.js:18](webgpu/tank3d.js#L18)).**
   - In 3D Wendland C2 at $h=2.1 s$, only ~32 lattice neighbours fall inside $h$ (self = 35% of $\rho_0$, 6 nearest neighbours = 46%). That amplifies discrete kernel anisotropy and granular caging during shear/wave motion compared to 2D's $h=2.6 s$.
4. **Interior-scaled CFM `eps = 0.05 * norm2` at the free surface ([tank3d.js:162](webgpu/tank3d.js#L162)).**
   - 5× larger than 2D's `0.01`, and because surface particles have ~30–50% of `norm2`, `eps` becomes 10–17% of the local denominator right where surface ripples live.
5. **Secondary / minor factors:**
   - **Heightfield render blur (`sigma = 0.9 s ≈ 15–17 mm`, [tank3d.js:169](webgpu/tank3d.js#L169)):** Spatially attenuates $\lambda \lesssim 6\text{–}8\text{ cm}$ poke ripples visually (by $>50\text{–}90\%$), though it doesn't cause temporal slosh decay.
   - **Boundary handling (`clamp_tank`, `fill_glass`):** Frictionless once `bilateral` is off (sticky only while `bilateral < 1`).
   - **Move cap (`maxMove = 0.25 s`):** Inactive for calm slosh/pokes ($\sim 0.12 s$/substep); only clips hard splashes.

#### Fix for 10–30 s sloshing + calm pool + < 5% compression
1. **Immediate zero-rewrite diagnostic first:** Set `bilateral = 2.0` (strictly one-sided `C > 0`), `relaxation = 0.005–0.01`, `xsph = 0.002–0.005`, `h = 2.25–2.3 s` (still $\lesssim 85 < 128$ neighbours), `maxMove = 0.5 s`, and cut heightfield blur $\sigma$ to `0.5 s`. This will immediately restore splash droplets and test how much slosh time remains from pure PBF lag.
2. **Real fix — switch `pbf3d.wgsl` to DFSPH (Bender & Koschier 2015/2017) with warm-started one-sided pressure ($\kappa, \kappa^v$):**
   - Decouples the **divergence-free velocity pass** ($\dot{\rho}=0$) from the **constant-density position/velocity pass** ($\rho \le \rho_0$), eliminating PBF's inelastic position-to-velocity injection.
   - **Warm-starting $\kappa^{n} \leftarrow \gamma \kappa^{n-1}$ ($\gamma \approx 0.5\text{–}0.8$, clamped $\ge 0$)** preserves the global hydrostatic and slosh pressure across substeps instead of rebuilding it from zero in 4 Jacobi iterations. That drives compression from 2.5% to **< 0.5%**, keeps the resting pool mirror-flat, and delivers **10–30 s** sloshing at ~2 substeps × (2–4 density + 2–4 divergence iters) on the exact same cell sort, 128-cap neighbour list, and `fill_all` table.
   - Optionally add Chebyshev relaxation (near-zero cost) to accelerate the Jacobi passes further.
3. **Do NOT use vorticity confinement for this:** Surface gravity waves and circular poke ripples are **irrotational** ($\nabla \times \mathbf{v} = 0$). Vorticity confinement cannot sustain them and will inject curl noise that ruins the mirror-flat resting pool / caustics.

---

### 2. `force-features` Final Design: Audit of Running Ablation

**Verdict: No fatal bug invalidates the running `ffA / ffB / ffC` ablation.** I checked [solver.py:142-276](sim/solver.py#L142-L276), [optimizer.py:206-294](sim/optimizer.py#L206-L294), and [train.py:349-362](sim/train.py#L349-L362): the single-pass term split, pairwise signs/symmetry of `pressure_gradient` and `divergence`, `rate` ($\dot{C}\Delta t$), dimensionless groups, and `cells[-1][:, -1-DIM:-1]` slicing are all mathematically consistent. Do not stop the runs.

**Four caveats to keep in mind when interpreting results (and fixing if a winner advances):**
1. **Pointwise `--residual-gate 4` without `--gate-neighborhood` caps coarse force-balance gains ([optimizer.py:284-293](sim/optimizer.py#L284-L293), [DEVLOG.md:1092](DEVLOG.md#L1092)).** Where a particle's *local* $|q_i| = |D_i^{-1} g_i| \approx 0$ (e.g., ahead of a wave front or in the U-tube throat), the pointwise gate clamps $|\Delta x_i| \le 4|q_i| \approx 0$ even when `CoarseLevel.force_in` sees a large cell-level imbalance. Fair across A/B/C, but it puts an artificial ceiling on long-wavelength gains until tested with `--gate-neighborhood` or `--preconditioned`.
2. **Coarse pooling breaks Newton's 3rd-law cancellation on multi-material boundaries ([solver.py:245,274](sim/solver.py#L245)).** `cell` pools $u_t = -g_t \Delta t^2 / (m_i s)$ (already divided by $m_i$). Internal pair forces cancel in $\sum g_{t,i}$, not $\sum g_{t,i}/m_i$. Fine on single-material water; slight bias at oil/water/honey interfaces (fix in any follow-up by pooling $-g_t \Delta t^2/s$ and dividing by cell-mean $m$).
3. **Minor mismatches (non-fatal):** `neighbours / occupancy + fill` ([solver.py:251](sim/solver.py#L251)) mixes an unweighted count with kernel-weighted `fill` (small wall-layer bias); `d_viscosity` ([solver.py:214](sim/solver.py#L214)) uses `viscosity[i]` instead of pair-averaged rate on mixed-material pairs (matches `fluid.py`); `interface` is 6 dead zero channels since `IMMISCIBILITY = 0.0` ([DEVLOG.md:1108](DEVLOG.md#L1108)).
4. **Single seed (`317`) & no PTX/WGSL support yet:** Confirm any winner on a second seed before porting.

---

### 3. Next Learned Experiment: Tiny Learned Pressure / $\lambda$ Initialiser (Option b)

#### Target: 3D tank vs 2D?
- **Do NOT use ML to fix 3D over-damping**—fix the classical 3D solver first (one-sided DFSPH + warm-start) and measure its cheapest passing frontier.
- **Target 3D (35K–50K) for real wall-time payoff, using 2D only as a cheap fast-turnaround prototype.** In 2D, classical CUDA PBF already runs in **0.55–0.69 ms** ([DEVLOG.md:1044](DEVLOG.md#L1044))—there is no ms budget left to beat. In 3D WebGPU at 50K particles (sim+render 8.6 ms, higher if tight compression needs more iterations), replacing 8–12 fine Jacobi iterations with **1 coarse-grid learned pressure initialiser (~0.3–0.6 ms) + 2–3 classical polish iterations** can actually save wall time.
- **Critical architecture insight:** At 50K particles × 40–80 3D neighbours, a **fine-level particle GNN** is slower than running extra classical Jacobi iterations! Put the learned compute on a **coarse 3D grid** (~2K–4K cells at cell size $\approx 2h \approx 4s$), because classical Jacobi already kills high frequencies in 1–2 passes and only stalls on low-frequency modes.

#### Concrete design
- **Where it sits in the substep:** Runs **once per substep**, right after `predict` + `neighbours` + one density/divergence read, **before** the classical loop.
  - *In DFSPH (preferred):* Predicts initial scalar pressure impulse $\kappa_i^{(0)} \ge 0$ (and optionally $\kappa_i^{v,(0)}$) as a residual on top of the damped previous-substep pressure $\gamma \kappa_i^{n-1}$, applies one $\mathbf{J}^T \boldsymbol{\kappa}^{(0)}$ impulse, then runs $I_{\text{polish}} = 2$ classical iterations.
  - *In PBF (if kept):* Predicts the **cumulative** initial multiplier $\Lambda_i^{(0)} \le 0$ (not an overwritten per-iteration $\lambda$), applies **one** `k_delta`-style projection $\mathbf{x}^{*(1)} = \text{project}(\mathbf{x}^{*(0)} + \mathbf{J}^T \boldsymbol{\Lambda}^{(0)})$ with `scorr=0, omega=1`, then runs $I_{\text{polish}} = 2$ classical PBF iterations.
  - Acting purely through $\mathbf{J}^T \boldsymbol{\Lambda}^{(0)}$ guarantees curl-free, momentum-conserving impulses; gating by local+coarse $(C^+, \dot{C}^+)$ guarantees an exact fixed point at rest.
- **Inputs (per particle $\to$ splatted to coarse grid):**
  - Dimensionless density error $\text{asinh}(C_i/0.01)$ and $\mathbb{I}[C_i > 0]$;
  - Predicted divergence $\text{asinh}(\dot{C}_i \Delta t / 0.01)$;
  - Local Jacobi pressure guess $\lambda_i^{\text{Jac}} / s^2$ and log compliance $\log_{10}(s^2 \cdot \text{denom}_i)$;
  - Previous substep's total applied pressure $\Lambda_i^{\text{prev}} / s^2$ (gives hydrostatic memory);
  - `fill_i` (wall/body proximity), free-surface indicator, $\log_{10}(g\Delta t^2/s)$, and $1/m_i$.
  - On the coarse grid (cell size $\sim 2h$), also pass **solid/obstacle occupancy per cell** so coarse convolutions never leak pressure across thin walls (U-tube / pipe).
- **Network (~15K–40K params):** Tiny pointwise encoder (width 16–24) $\to$ bilinear/trilinear P2G scatter $\to$ 2–3-block 2D/3D coarse U-Net/ResNet (width 24–32 on ~500 cells in 2D / ~3K cells in 3D) $\to$ trilinear G2P gather $\to$ tiny pointwise scalar head (zero-initialized last layer so step 0 = exact classical baseline).
- **Loss (self-supervised on rolled-out pool):**
  - Unroll through the single learned $\mathbf{J}^T \boldsymbol{\Lambda}^{(0)}$ step + $I_{\text{polish}} = 1\text{–}2$ differentiable classical iterations (neighbour list detached):
    $$\mathcal{L} = \text{mean}\!\left((C^+_{\text{after}})^2\right) + \alpha_{\text{div}}\,\text{mean}\!\left((\dot{C}^+_{\text{after}} \Delta t)^2\right)$$
  - Optional early-training anchor: MSE to a 30–50-iteration converged classical cumulative pressure $\Lambda^*$ on 20% of batches (accelerates low-frequency convergence on U-tube/pipe/slosh).
- **Controls (all 4 required):**
  1. Network disabled (same $S \times I_{\text{polish}}$).
  2. Cheapest classical config passing the visual/physics gate (from the classical frontier sweep).
  3. **Deterministic classical warm-start** ($\gamma \Lambda^{\text{prev}}$) **and Chebyshev-accelerated Jacobi** at matched cost.
  4. **Matched wall-time classical baseline** (spend the network's ms on extra classical iterations).
- **Pass criterion:**
  - **Wall time:** `1 learned init + I_polish` beats **both** the cheapest passing classical config **and** the deterministic warm-start / Chebyshev control by **$\ge 25\text{–}40\%$ lower GPU sim ms (p95)** at matched or better compression.
  - **Physics/visuals:** Still pool $\le 5\text{ mm/s}$ at 10 s, volume drift $< 0.2\%$, slosh $\tau$ and wave speed within 10% of converged reference, zero-shot stable at $2\times N$ (e.g., trained $\le 20\text{K}$, tested at 50K). In the 2D prototype, passes **14/14** scenarios (including **pipe**).
  - **Gate before 3D spend:** Only port to 3D if the 2D prototype cleanly beats deterministic warm-start + Chebyshev!

---

### 4. What Changes in the Plan from the Stiffness / Acceptance Results ([tables.md](results/accept/tables.md))

1. **Drop energy-stable acceptance and stop using un-retrained `J=1` as a calmer.** Acceptance kills wave transmission ($33.6 \to 0.37\text{ mm}$, [tables.md:83-85](results/accept/tables.md#L83-L85)) and freezes `J=1` (530–600/600 rejections) because `J=1` at $\alpha=0.1$ on stiff $R$ injects $+0.05\text{–}0.07\text{ J/kg}$ every step (`H inj` jumps $10\times$ from $J=0$ to $J=1$).
2. **Re-anchor primal-solver evaluation to `k_water = 500` (not the old $R_{\text{base}}=3000$).** [tables.md:159-164](results/accept/tables.md#L159-L164) proves $R_{\text{base}}=3000$ ($r_{\text{eff}}=33{,}333$ at 60 Hz, $c_s=146\text{ m/s}$) is so stiff that even 1,000-iteration exact L-BFGS leaves 6.5–9 spacing residuals and injects `0.71 J/kg`, whereas $R_{\text{base}} \le 300$ injects $\le 0.017\text{ J/kg}$. `k_water = 500` gives $r_{\text{eff}} \approx 785$ at 1.8K (`ratio ≈ 71`, $c_s \approx 22\text{ m/s}$) and $\approx 2{,}170$ at 5K—right inside the well-conditioned exact regime. Generate the exact reference and evaluate `r6a`/`ffA/B/C` at `k_water = 500`.
3. **Fix the torch wave-tank paddle bug BEFORE using it to judge `r6a` or `ffA/B/C`.** In [tables.md:170-205](results/accept/tables.md#L170-L205), *every* solver (`K5`, `K10`, `K50`, `Jacobi-30`) churns at `1.0–2.6 m/s` with `H inj = 305–4,290 J/kg`, and softening water makes `comp max` explode to **586%** because the 60 Hz paddle advances ~1 spacing/step and hard-clamps fluid against a wall stiffness `kw` that did **not** soften with `k`. Resolve the torch vs PTX wave-tank discrepancy (substep the paddle or match `kw`/velocity BC) before trusting any wave-tank score from the torch bench.
4. **No need to wait on the empty `float64 exact control` section ([tables.md:207-210](results/accept/tables.md#L207-L210)).** The `dam_small` exact sweep already settled that energy injection was stiff under-convergence, not an fp32 exact-step bug.
