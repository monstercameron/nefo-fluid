[assistant]
### 1. Is Akinci boundary sampling + pressure mirroring the right next step?

**No — skip Akinci sampling with pressure mirroring and go straight to your "fallback": exact Method of Images (mirrored fluid pairs) across the 5 flat glass planes.**

`fill_glass` with `wallMirror = 2` in [tank3d.js:89-105](webgpu/tank3d.js#L89-L105) is **already** the smooth lattice-summed limit of Akinci boundary particles with pressure mirroring ($\lambda_b = \lambda_i$). Switching to discrete Akinci particles + $\lambda_b = \lambda_i$ keeps the **exact same non-symmetric heating bug** while adding tangential wall roughness, corner errors, and neighbor-list overhead.

**Ranked boundary options for this tank:**
1. **Exact Method of Images on the 5 flat glass walls (recommended):** For any fluid particle $j$ within $h$ of a glass plane, reflect $x_{j'} = R x_j$, $v_{j'} = R v_j$, $\lambda_{j'} = \lambda_j$ (including self-mirror $j = i$, and up to 7 reflections at edges/corners).
   - **Exact $J^T \lambda$ symmetry:** Because $W(x_i - R x_j) = W(x_j - R x_i)$, the push operator is *literally* $G = J^T$, so $M = J J^T$ is symmetric PSD and velocity projection is orthogonal ($\|P\|_2 = 1 \implies \Delta E \le 0$, **zero still-pool heating**).
   - **Exact $2\lambda$ hydrostatic balance & exact free-slip:** Uniform $\lambda$ gives zero net force on faces/edges/corners; $v_{j'} = R v_j$ gives zero tangential wall drag and exact Neumann free-surface meniscus ($\partial \eta / \partial n = 0$).
   - **Zero extra particles or neighbor-list changes:** Because $|x_i - R x_j| \ge |x_i - x_j|$ for any axis-aligned box, every mirror neighbor within $h$ has its real particle $j$ **already inside $i$'s existing neighbor list**.
   - **Two implementation rules to keep $J^T$ exact:**
     - Self-mirror ($j = i, R \neq I$) has $\nabla_{x_i} W(x_i - R x_i) = 2\nabla W(x_i - R x_i)$ (chain rule on $(I - R)x_i$) — include that factor of `2` in `own` and `2 * li * grad_w` in the push.
     - In `sq`, sum over active reflections **before** squaring: $|\nabla_{x_j} C_i|^2 = \left|\sum_R (-R)\nabla W(x_i - R x_j)\right|^2$.
   - Keep `fill_tab` only for the 8 moving rigid bodies; set `wallR` to `~0.15s` so rare lone spray droplets don't cross the Wendland gradient peak ($2d \approx 0.5s$) while slosh stays at ~0 clamp hits.
2. **Band et al. 2018 pressure boundaries (only if you need curved/arbitrary walls):** Uniform multi-layer static particles ($\psi_b = m$, not single-layer Akinci) where boundary particles solve for their **own** pressure unknown $\lambda_b$ / $\kappa_b$ via $C_b$ / $\dot{C}_b$. Restores $G = J^T$ symmetry and hydrostatic balance, at the cost of extra particles and neighbor slots.

**Specific Akinci 2012 pitfalls:**
1. **Sampling density:** Single-layer sampling at spacing $s$ creates tangential "egg-carton" corrugation (spurious wall drag/noise) and has the wrong $d$-profile vs. a 3D half-space for $d \in (0, h)$ (only exact at $d = 0$). Sampling at $0.5s$ quadruples boundary particle count and risks overflowing `CAP = 128` in [pbf3d.wgsl:430-457](webgpu/shaders/pbf3d.wgsl#L430-L457).
2. **$\psi_b$ near edges/corners:** $\psi_b = \rho_0 / \sum_{b'} W_{bb'}$ on a single surface layer **under-estimates $\psi_b$ at concave 90° edges and corners** because particles on perpendicular faces inflate the denominator, creating low-density pockets that suck fluid into corners.
3. **PBF $\lambda_i$ with boundary terms:** Factor 1 ($p_b = 0$, standard Akinci) reproduces the `wallMirror = 1` half-pressure wall defect (wall layer compresses to ~2× pressure, short period, adhesion). Factor 2 ($\lambda_b = \lambda_i$, naive mirroring) breaks $G = J^T$ symmetry and reproduces the `wallMirror = 2` still-pool boiling.
4. **DFSPH divergence with static boundaries:** Static $v_b = 0$ injects tangential components of discrete $\nabla_i W_{ib}$ into $\dot{C}_i = \dots + \sum_b \psi_b v_i \cdot \nabla_i W_{ib}$, adding artificial no-slip drag along the floor and walls — especially damaging in a shallow tank ($H/W = 0.26$) where slosh velocity is large at the floor.

---

### 2. Why doubling the wall push heats the still pool (and how to avoid it)

Three mechanisms in [pbf3d.wgsl:491-494](webgpu/shaders/pbf3d.wgsl#L491-L494), [544](webgpu/shaders/pbf3d.wgsl#L544), [717-719](webgpu/shaders/pbf3d.wgsl#L717-L719), and [791](webgpu/shaders/pbf3d.wgsl#L791) cause the 80–240 mm/s churn:

1. **Non-symmetric oblique projection ($\|P\|_2 > 1$, active energy injection):**
   - `wallMirror = 2` changes the push from $J^T \lambda$ to $G \lambda = (J^T + J_{\text{wall}}^T)\lambda$.
   - The resulting projection $P = I - G(J G)^{-1} J$ onto $\ker(J)$ is **oblique**, so $\|P\|_2 > 1$ is guaranteed. Velocity updates acquire an indefinite boundary work term $+\frac{1}{2}\sum_i \kappa_i \nabla f_i \cdot (v_i^+ + v_i)$ that pumps kinetic energy into wall modes (and **artificially inflates** DFSPH's measured $\tau = 23\text{ s}$).
   - Equivalently, the wall force $2\lambda_i(x)\nabla f(x_i)$ depends on fluid neighbor positions $x_j$ via $\lambda_i$ without a symmetric reaction on $j$ (non-zero curl).
2. **Collapsed Jacobi denominator at walls/edges/corners:**
   - At the rest layer ($d = 0.5s$), `own_fluid ≈ -fl.yzw`, so `own = own_fluid + fl.yzw ≈ 0`, while `pushed = own_fluid + 2 * fl.yzw ≈ +fl.yzw` (large).
   - Consequently `max(dot(own, pushed), 0.0)` in `k_lambda` and `k_df_prepare` collapses to **~0**, omitting the large $|\nabla f_i|^2$ wall stiffness, while `sq` only sums over fluid neighbors (**0.5×** at walls, **0.25×** at edges, **0.125×** at corners).
   - Pushing with $2\lambda_i \nabla f_i$ against that under-estimated denominator overshoots violently at walls/corners, slamming layer 1 into layer 2 every iteration.
3. **One-sided / warm-start asymmetry:** Tiny jitter (`0.01s`) and lattice aspect mismatch (`sx != s`, `sz != s` in [tank3d.js:395](webgpu/tank3d.js#L395)) continuously seed wall overshoots that one-sided `C >= 0` (and DFSPH's unclamped warm start) cannot pull back.

**How to get the slosh benefit without heating:** Use **Method of Images** (or Band 2018 boundary unknowns $\lambda_b$) so you get **both** $(\lambda_i + \lambda_{j'}) \approx 2\lambda$ hydrostatic balance (restoring the 1.38 s period) **and** exact $G = J^T$ symmetry ($\Delta E \le 0$ guaranteed).

---

### 3. Is the remaining 1.2%/substep loss inherent to PBF, and is DFSPH + proper boundaries better at 50K?

**Partly wall defect, mostly inherent to PBF — and yes, DFSPH + Method of Images is the lower-loss choice for a 50K real-time tank (after fixing one warm-start bug in your DFSPH shader).**

- **Why PBF still loses energy:**
  - Roughly half the gap from 5.5 s to ~8 s is still `wallMirror = 1` forcing the wall layer to over-compress (`p99 = 4.2%`).
  - The remaining dissipation **is inherent to un-warm-started Jacobi PBF at 3×4**: regularized PBF acts as first-order **Backward Euler** (XPBD) on density modes, and starting from $\lambda = 0$ with 4 Jacobi iterations only propagates pressure ~4–8 spacings (vs. 65-particle tank length). Slosh pressure turns into local compression that gets irreversibly damped by $v = (x^* - x)/\Delta t$ every substep.
- **Why DFSPH + Method of Images wins at 50K:**
  - **Symplectic velocity projection:** On divergence-free slosh modes ($J v = 0$), exact velocity projection has **zero** numerical damping, and warm-starting carries the global slosh/hydrostatic pressure across substeps so 2–3 iterations act like 30+ for smooth waves.
  - **Real-time cost at 50K:** Right now DFSPH `3 × (2 div + 4 dens)` runs **48 neighbor passes/frame** vs. PBF `3 × 4`'s **27/frame** ([tank3d.js:240-256](webgpu/tank3d.js#L240-L256)). With Method of Images + fixed warm-start, DFSPH can drop to **`2 × (1 div + 3 dens)` (24 passes/frame)** or **`3 × (1 div + 2 dens)` (30 passes/frame)** — matching PBF's frame time while holding compression `< 0.5%` and $\tau \ge 10\text{ s}$.
- **Critical bug to fix in current DFSPH ([pbf3d.wgsl:725-803](webgpu/shaders/pbf3d.wgsl#L725-L803)):**
  - `k_df_warm` blindly applies `dfGamma * kap_sum` (even to low-density surface/splash particles), and `k_df_rate` clamps `err = max(err, 0.0)` ([line 764](webgpu/shaders/pbf3d.wgsl#L764)). When a wave recedes, the warm start overshoots (`err < 0`), and the solver **cannot subtract the excess pressure**.
  - **Fix (projected Jacobi on the total multiplier):** Compute unconstrained `dk = -omega * err * alpha`, clamp the **running sum** `k_new = min(kap_sum(i) + dk, 0.0)`, apply `dk_eff = k_new - kap_sum(i)`, and gate `df_warm` to `0` when `dens < 0.85`.

---

### 4. Ranked list of other high-leverage levers to reach $\tau \ge 10\text{ s}$ at real-time cost

1. **Exact Method of Images inside DFSPH** — fixes period (1.29 $\to$ 1.38 s), eliminates wall suction/compression and tangential drag, strictly energy-non-increasing, zero extra memory.
2. **Projected DFSPH warm-start + higher `dfGamma` (`0.7` $\to$ `0.85–0.92`)** — unlocks low-frequency slosh convergence at 2–3 density iterations + 1 divergence iteration per substep without receding-wave over-pressure.
3. **Cut or replace XSPH (`-35 µJ/kg/s`, ~26% of current loss):** Once the wall boundary no longer heats the pool, drop `xsph` from `0.005` to `0.001` (or `0` in DFSPH), or replace it with **compressive-only** artificial viscosity (active only when $(v_i - v_j)\cdot(x_i - x_j) < 0$), which damps splashes without damping smooth slosh shear.
4. **Remove `s_corr` (in PBF) or mirror it:** In [pbf3d.wgsl:521-522](webgpu/shaders/pbf3d.wgsl#L521-L522), `s_corr = 0.05` acts only on fluid-fluid pairs, creating an unbalanced net push into the glass and non-conservative work. (DFSPH avoids it entirely.)
5. **Lower `dfDivDens` (`0.95` $\to$ `0.85–0.90`):** Lets the divergence solve cover the sub-surface layer where slosh kinetic energy peaks, without activating on isolated spray droplets.
6. **50K GPU budget optimizations (if needed):**
   - Skip mirror/body checks for interior particles (`x` farther than $h$ from walls/bodies) in `k_df_rate`/`k_df_apply`.
   - Fuse `df_warm` into the first `df_apply` pass and, if 2 substeps are used, raise `SKIN` from `0.4s` to `0.55s` to avoid missed pairs during splashes.
   - If 2–3 Jacobi iterations still under-converge the global slosh mode, add **2-step Chebyshev acceleration** (zero extra neighbor passes) to roughly double low-frequency convergence per iteration.
