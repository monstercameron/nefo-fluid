[assistant]
The MAC-grid FLIP/APIC move paid off: period ($1.385\text{–}1.396\text{ s}$ vs $1.390\text{ s}$), still-pool noise ($0.04\text{–}0.18\text{ mm/s}$), volume drift ($\le 0.15\%/\text{min}$), and sim cost ($1.3\text{–}2.2\text{ ms}$) are all in a healthy regime. Almost every remaining gap traces to specific code bugs in [flip3d.wgsl](webgpu/shaders/flip3d.wgsl) rather than a limitation of FLIP.

---

### 1. Damping ($\tau = 60\text{–}400\text{ s}$): under-damped at 50K, and grid-dependent

- **Verdict:** For this tank ($W=1.0, D=0.42, H_0=0.2543\text{ m}$, $\omega=4.522\text{ rad/s}$, $\delta = \sqrt{2\nu/\omega} = 0.67\text{ mm}$), exact laminar Stokes boundary-layer damping on smooth clean glass + smooth floor (Keulegan) is:
  $$\beta_{\text{wall}} = \sqrt{\frac{\nu\omega}{2}}\!\left[\frac{1}{D} + \frac{k}{\sinh(2kH_0)} + \frac{1}{W}\!\left(1 - \frac{2kH_0}{\sinh(2kH_0)}\right)\right] \approx 6.1\times 10^{-3}\text{ s}^{-1} \implies \tau \approx 165\text{ s}.$$
  Adding tap-water meniscus/contact-line hysteresis (Miles 1967) and the **9 mm gravel bed** puts a real aquarium at **$\tau \approx 40\text{–}90\text{ s}$**. So 20K ($60\text{–}76\text{ s}$) is realistic by accident, while **50K ($200\text{–}400\text{ s}$) is physically under-damped**—and the $3\text{–}5\times$ jump between 20K and 50K means current damping is numerical diffusion, not physics.
- **How to fix (wall-boundary-layer Navier-slip drag, NOT bulk viscosity):**
  - Do **not** raise bulk viscosity to hit $\tau \approx 60\text{ s}$: real water bulk damping on mode 1 is $\tau_{\text{bulk}} = (2\nu k^2)^{-1} \approx 50{,}000\text{ s}$; boosting $\nu$ by $800\times$ kills short waves and splashes ($k^2$ scaling turns 5 cm ripples into syrup).
  - Instead, in [k_face_prep](webgpu/shaders/flip3d.wgsl#L376-L406), apply an implicit **tangential wall-drag factor** only to the first layer of tangential faces adjacent to solid boundaries:
    $$u_{\text{tan}} \leftarrow \frac{u_{\text{tan}}}{1 + (c_w / h_\perp)\,\Delta t} \quad\text{(plus } \frac{c_{\text{gravel}}}{h_y}|u_{\text{tan}}|\,\Delta t \text{ on floor } j=0\text{)}$$
    Dividing by normal cell size $h_\perp$ makes total wall dissipation **grid-resolution-independent**. Because this modifies `G[f]` after `u_old` is saved, `dflip = un - uo` transfers it cleanly to FLIP particles. Tune $c_{\text{glass}} \approx 2.5\text{–}3.5\times 10^{-3}\text{ m/s}$ and $c_{\text{floor}} \approx 6\text{–}10\times 10^{-3}\text{ m/s}$ to land at **$\tau \approx 55\text{–}70\text{ s}$ on both 20K and 50K**.

---

### 2. Column-volume surface: hidden hack already biting

- **Verdict:** It was a great diagnostic bridge for slosh, but **it is a hack that is already biting you** in three places:
  1. **Floating-body corruption ([flip3d.wgsl:354-358](webgpu/shaders/flip3d.wgsl#L354-L358)):** Walking up a column with `if (b >= 0) { if (gap == 0) { sum += 1.0; } continue; }` counts **every dry solid cell of a floating ball/crate sticking out above the waterline** as water, inflating `colh` by 3–9 cm in the body's columns.
  2. **Splashes & overhangs:** Rising splash crowns within 1 cell of the pool get summed into `colh` (turning arching sheets into vertical `T_LIQ` pillars), and steep horizontal liquid–air faces get bogus $\theta$ values from mismatched column heights where $|\nabla\phi| \neq 1$.
  3. **Submerged bodies / air pockets:** Any water above a sinking stone or air pocket beneath an impacting body violates single-valued $h(x,z)$.

- **Best sub-cell 3D free-surface replacement at ~zero extra cost:**
  1. **Analytic inverse-hat 3D level set from your existing trilinear volume fraction `f`:** Plain `phi = 0.5 - f` failed because convolving a step interface with a 1D hat kernel gives a quadratic profile ($f = \frac{1}{2}(1+u)^2$ for $u \le 0$, $f = 1 - \frac{1}{2}(1-u)^2$ for $u > 0$), not a linear SDF. Inverting it analytically recovers the **exact** signed distance on any flat/axis-aligned surface (and within ~5% on arbitrary 3D normals):
     $$\phi(f_{\text{eff}}) = \begin{cases} h\,(1 - \sqrt{2 f_{\text{eff}}}) & f_{\text{eff}} \le 0.5 \\ -h\,(1 - \sqrt{2(1 - f_{\text{eff}})}) & f_{\text{eff}} > 0.5 \end{cases}, \qquad f_{\text{eff}} = \text{clamp}\!\left(\frac{f}{\max(1 - f_{\text{solid}}, 0.05)},\, 0,\, 1\right).$$
     - **Cost:** 0 extra atomics, 0 extra buffers, ~2 `sqrt` ops.
     - **Properties:** Zero sub-cell stiffness oscillation on flat/sloshing surfaces (preserves your $T=1.390\text{ s}$ and $0.04\text{ mm/s}$ still pool), full 3D (handles overhangs, splash crowns, cavities, water over stones), and normalizing by $(1 - f_{\text{solid}})$ keeps $\phi$ exact right up against both floating and submerged bodies.
  2. **Runner-up (if you later want ray-marched 3D overhangs):** Particle-union SDF $\phi_c = \min_p(|\mathbf{x}_c - \mathbf{x}_p| - r_p)$ via `atomicMin` + 2 narrow-band redistancing sweeps (~0.15 ms on 17K cells), excluding isolated spray particles.

---

### 3. Ranked fixes (highest impact / lowest risk first)

#### A. Body buoyancy & stone creep
*(Note on ground truth: for `ball` with $r=0.05\text{ m}, \rho=180\text{ kg/m}^3$ in [tank3d_flip.js:252](webgpu/tank3d_flip.js#L252), exact Archimedes sphere-cap draft is **$2.71\text{ cm}$** ($u^2(3-u)/4 = 0.18 \Rightarrow u=0.541$), not $3.3\text{ cm}$. For `crate` ($9\text{ cm}$ tall, $\rho=520$), exact draft is **$4.68\text{ cm}$**.)*

1. **Fix the $+\frac{1}{2}h_y$ hydrostatic pressure bug in [k_project](webgpu/shaders/flip3d.wgsl#L591-L596) (2 lines, removes ~1.5 cm of error immediately):**
   - `k_project` applies liquid cell-center pressure $q_{\text{cell}}$ directly to the solid face $y_f = y_c \pm \frac{1}{2}h_y$. Because hydrostatics gives $\partial q/\partial y = -g\Delta t$, reading cell-center $q$ adds **$+\frac{1}{2}\rho g h_y$** ($+1.55\text{ cm}$ of phantom lift at 20K, $+1.15\text{ cm}$ at 50K) on every bottom face and **$-\frac{1}{2}\rho g h_y$** on every top face!
   - Fix for vertical faces (`a == 1u`): use `max(q - 0.5 * g * dt * hy, 0.0)` when liquid is below body, and `q + 0.5 * g * dt * hy` when liquid is above body.
2. **Replace binary voxel coupling with Batty–Bridson (2007) sub-cell face fractions $\alpha_f \in [0, 1]$ + remove particle inflation margin:**
   - At 2.3–3.1 cm cells, a $r=4\text{–}5\text{ cm}$ sphere is only 2.6–4 cells across; binary `body_at(cell_center)` gives huge staircase area error and asymmetric lateral pressure forces.
   - Compute open fluid fraction $\alpha_f \in [0,1]$ per face from 4-corner `body_sdf` sampling (trivial for `NBODY <= 8`), weight face fluxes in `lap_row` / `k_rhs` by $\alpha_f$, and sum body pressure force with $(1 - \alpha_f)$ (or directly integrate trilinearly interpolated pressure $p$ + hydrostatic offset over 32–64 quadrature points on each body's exact SDF in `k_body_resolve`, ~0.01 ms).
   - Set particle push-out margin `U.ph4.w` ([tank3d_flip.js:141](webgpu/tank3d_flip.js#L141), [flip3d.wgsl:702](webgpu/shaders/flip3d.wgsl#L702)) from `0.3 * s` down to `0.0` (currently inflates the ball's excluded volume by $\sim 30\%$).
3. **Stop stone creep ([body_glass:775](webgpu/shaders/flip3d.wgsl#L775)):**
   - Coulomb friction at a sphere's bottom contact prevents *sliding*, not *rolling*; a sphere on a flat floor rolls under arbitrarily small asymmetric grid noise. Combined with sub-cell $\alpha_f$, add **rolling resistance / static angular damping** when `c.y <= r + 1e-3` (gravel bed grabs a resting stone).

#### B. Natural splashes and droplets
1. **Fix the two shader bugs killing droplet detachment in [k_extrap](webgpu/shaders/flip3d.wgsl#L610-L632) and [k_g2p](webgpu/shaders/flip3d.wgsl#L680-L705):**
   - **Bug 1 (`k_extrap:613`):** Extrapolation overwrites *every* `F_FREE` face (`mark == 255.0`) within 2 cells (5–6 cm) of the liquid—including air faces that already hold valid escaping droplet velocities from `k_p2g`! That replaces the droplet's outward velocity with the calm bulk velocity, making `dflip = un - uo` yank escaping droplets straight back into the pool.
   - **Bug 2 (`k_g2p:694-695`):** RK2 advection uses `sample_vel(x1, 0u)` (`pic`) for *all* particles. Any droplet flying >2 cells out samples empty air faces (`u = 0`), braking its horizontal motion to zero.
   - **Fix:** Treat low-fraction air particles (`f < bulkThr` and $\phi > 0$) as **ballistic spray**: skip P2G velocity deposition for them, don't overwrite them with `k_extrap`, and integrate `v += g * dt; x += v * dt` directly in `k_g2p` until they re-enter liquid (and blend toward particle-velocity advection for thin surface rims `f < 0.6`).
2. **Replace the fountain-jet splash impulse ([tank3d_flip.js:626](webgpu/tank3d_flip.js#L626)):**
   - `dir = [0, 1, 0], speed = 3.0` pushes a submerged column straight up; the submerged outward burst is pure divergence and gets projected away.
   - Replace with a **locally divergence-free impact**: downward velocity in the inner core ($r < 0.45 R$) + upward-and-outward ($45^\circ\text{–}60^\circ$) **annular crown** ($0.45 R < r < R$, thin surface band $|y - h| < 0.04\text{ m}$) with slight azimuthal perturbation ($\cos(5\theta + \phi)$) so it breaks into fingers instead of a smooth cone. Because the rim sits at the $p=0$ free surface, outward expansion survives projection.
3. **Add lightweight secondary ballistic spray particles (visual-only, ~2K–4K particles, <0.1 ms):**
   - At 50K particles, one FLIP particle is a 1.6 cm blob. Spawning smaller (`0.35 * s`) ballistic droplets from high-speed surface crests (`v_up > 0.8 m/s`, `f < 0.7`) into the existing `vs_spray` pass—and kicking tiny ripples on landing—gives real-tank splash fidelity without refining the MAC grid.

#### C. Drawn surface matching the solver
1. **Extract the bulk heightfield `HF` directly from the solver surface ($\phi = 0$ zero-crossing per column, bicubic/Catmull-Rom upsampled to $160\times 68$):**
   - Eliminates the 0.8–1.6% particle-Shepard bias (caused by `surf = f < 0.85` pulling subsurface particles into the average and `0.5 * L.sy` assuming ordered layers), removes particle-disorder noise, and lets you drop `blur` from `0.9 s` to `~0.2 s` so 5 cm grid waves stay crisp.
   - Keep `HF.w` (foam) splatted from particles (bump `foamTau` from `0.3 s` to `1.0–1.5 s` so bubbles linger) and render detached droplets/overhangs above `HF` via the existing `vs_spray` pass.

---

### 4. Remaining "real fish tank" gaps & acceptance checks

**Missing realism details:**
- **Body-to-ripple coupling:** [api.act](webgpu/tank3d_flip.js#L627) drops bodies without kicking the ripple layer; couple body waterline crossing/bobbing and landing spray droplets into `k_ripple_kick` so every drop and wake produces crisp rings.
- **Scalloped reflection highlights (`DEVLOG.md:1560`):** Caused by bilinear interpolation of finite-difference gradients in [hf_at](webgpu/shaders/tank3d_flip_render.wgsl#L305-L325) plus the anisotropic 5-point stencil in [k_ripple_step](webgpu/shaders/flip3d.wgsl#L1164). Switch `k_ripple_step` to a 9-point isotropic Laplacian (with slight biharmonic/capillary dispersion or small grid viscosity) and compute shading normals from a bicubic-filtered heightfield.
- **Interactive drag/stir:** Clicking only pokes; pointer-drag stir through the water is the most revealing real-time test of wake + ripple + body response.

**Acceptance checks to call it done (both 20K and 50K):**
1. **Slosh & damping:** $T_1 = 1.390 \pm 0.015\text{ s}$; $\tau \in [40, 90]\text{ s}$ with $\tau_{50\text{K}}/\tau_{20\text{K}} \in [0.75, 1.35]$ (resolution-independent); volume drift $|\Delta V/V| < 0.2\%$ over 60 s of 2 cm slosh.
2. **Quiescence & surface match:** Still-pool RMS $< 0.3\text{ mm/s}$ at 60 s; `|hmean_render - h_solver| < 0.5 mm` ($< 0.2\%$) at rest **and** during 2 cm slosh.
3. **Hydrostatics & stability (ball + crate + stone simultaneously):** Ball draft $2.71 \pm 0.3\text{ cm}$, crate draft $4.68 \pm 0.3\text{ cm}$, vertical rest jitter $< 1\text{ mm}$ RMS; stone creep $< 1\text{ mm}$ over 30 s; all bodies survive direct splash + 2 cm slosh without popping or clipping.
4. **Splash & optics:** Splash produces a cavity + outward crown + $\ge 100$ arcing droplets that trigger landing ripples; body drops emit concentric ripples; no scalloped reflection-strip artifacts.
5. **Live real-time budget:** Visible-window 60 fps sustained (p95 sim + render $< 12\text{ ms}$) across a 60 s stress test (8 bodies + repeated splashes + slosh), zero NaNs or stalls.

---

### 5. Role of a learned component?

- **Classical MAC-grid FLIP/APIC is the right end state for this tank.**
- **Learned Poisson warm start: skip.** Your 17K-cell solve already reaches $5\times 10^{-4}$ relative residual inside $1.8\text{–}2.2\text{ ms}$ total sim time. If you ever push to a finer grid (e.g. $64\times 32\times 26$), a 2-level **classical geometric multigrid V-cycle** in WGSL (~25 lines) will beat any neural warm start in latency, accuracy, and zero-shot generalization around moving bodies and free surfaces.
- **Learned sub-grid surface detail: skip for the tank.** An isotropic dispersive 2D ripple layer + ballistic secondary spray particles gives sharper, temporally coherent, physically coupled micro-detail for $< 0.2\text{ ms}$ with zero flicker or training overhead.
- **Only place ML makes sense in the broader repo:** keep learned solvers strictly in the separate research track (e.g., stiff nonlinear particle/material systems or very large irregular domains where multigrid isn't free), and use this classical FLIP tank as the rock-solid real-time demo and ground-truth reference.
