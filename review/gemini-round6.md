[assistant]
### 1. Diagnosis

**Long-wavelength under-convergence is the primary cause of wave death, U-tube freezing, and the 10% level inflation—but it is only *half* the cause of still-pool churn.**

In the wave tank ([sim/scenarios.py:175-182](sim/scenarios.py:175-182); $N=5\text{K}$, $s\approx 8.8\text{ mm}$, tank length $\approx 205s$, depth $\approx 27s$) and the U-tube ([sim/scenarios.py:135-140](sim/scenarios.py:135-140); path length $\approx 75s$ around the central barrier), pressure must propagate across $50\text{--}200$ spacings within one 60 Hz step. At $K \le 10$, the network leaves the tank-scale pressure mode unconverged:
1. **Wave death & U-tube freezing:** Without global pressure transmission, the paddle push relaxes locally (upward toward the nearby free surface, $27s$ away) instead of driving horizontal momentum across $205s$. In the U-tube, the hydrostatic pressure differential $g(H_L - H_R)$ never reaches the bottom duct—and the `16s`/`64s` coarse cells pool straight across the $0.30\text{ m}$ central divider wall (Round 5).
2. **Level inflation (+10%):** Because $\frac{k}{2}\max(C_i, 0)^2$ is one-sided, any unconverged residual acts as a rectifier: inward compression gets pushed back out while outward expansion ($C_i < 0$) pays zero restoring force, fluffing the bed upward.
3. **Why still-pool churn is a *coupled* second mechanism:** In [docs/index.html](docs/index.html) Table 10, `c3-2lvl` still-pool agitation *worsens* from $K=5$ (`1.03 m/s`) to $K=10$ (`1.15 m/s`), and `pool3d` reports boiling even at $K=20$. That rules out pure low-frequency under-convergence as the sole driver of churn. The churn is **two things compounding**: (a) Round 5's missing fixed point at $g=0$ (scale-blind $g/\mathrm{rms}(g)$, persistent `log_scale`, cross-step history), *plus* (b) **primal-space penalty locking**, which traps residual force in stiff high-frequency/wall modes that convert to jitter at `finish_step()`—even in pure Jacobi at 30–60 iterations.

#### Cheap decisive measurements (no training, <5 minutes in PyTorch)
Run these three probes on a single 60 Hz step of `wave_tank`, `u_tube`, and `pool` (logging at $K \in \{0, 3, 5, 10, 50\}$ vs. `float64` converged $x^*$):
1. **Error & residual spectrum by wavelength (decisive):** Compute both the displacement error $e_K = x_K - x^*$ and residual $r_K = \nabla E(x_K)$. Project both onto nested cell averages $P_c$ for $c \in \{2, 4, 8, 16, 32, 64\}$ spacings (or 1D FFT along $x$ in `wave_tank` and arc-length $s_{\text{arc}}$ along the U-tube centerline):
   $$\rho_{\text{low}}(c) = \frac{\|P_c e_K\|_2^2}{\|e_K\|_2^2}, \qquad \eta_{\text{low}}(c) = \frac{\|P_c r_K\|_2^2}{\|r_K\|_2^2}.$$
   - If $\rho_{\text{low}}(16) > 0.7$ while high-frequency error $\|(I - P_4) e_K\|$ drops $10\times$ by $K=5$, long-wavelength under-convergence is confirmed.
   - Measure the **Helmholtz split** of $e_K$ on a $2s$ grid into divergence-free ($e_{\text{div0}}$) vs. curl-free ($e_{\text{curl0}}$). Because the U-tube and gravity waves are mostly divergence-free motions driven by curl-free pressure gradients, $e_{\text{div0}}$ dominating $e_K$ directly proves primal locking (see §2).
2. **Tilted-surface single-step response:** Initialize a pool with a 10% linear surface tilt $y_{\text{surf}}(x) = H_0 + \delta (x/W - \tfrac12)$ at $v=0$. Compare the horizontal velocity profile $v_x(x)$ after 1 step at $K=5, 10, 50$ against $x^*$. A converged step produces a clean parabolic/sinusoidal bulk flow $v_x(x) \approx -g \Delta t \frac{\delta}{W}$ across the full tank; an under-converged step yields near-zero $v_x$ in the interior and high-frequency speckle.
3. **Coarse-cell residual work:** Split $r_K \cdot \Delta x$ into coarse ($P_{16} r_K \cdot P_{16} \Delta x$) vs. fine ($(I - P_{16}) r_K \cdot (I - P_{16}) \Delta x$). This separates whether energy injection (churn) comes from tank-scale lag or fine-scale limit-cycle jitter.

---

### 2. Conditioning

#### Exact spectrum and condition number of the step Hessian
In [sim/fluid.py:224](sim/fluid.py:224), $k = r_k(\Delta t)\, s^2 / \Delta t^2$, with physical stiffness kept via [sim/sweep.py:66-70](sim/sweep.py:66-70):
$$r_k(\Delta t) = r_k^{(200)} (200\,\Delta t)^2 = 3{,}000 \times \left(\frac{200}{60}\right)^2 = 33{,}333 \quad \text{at } 60\text{ Hz}.$$
For unit mass, the density potential $\frac{k}{2}\sum_i C_i^2$ has continuum acoustic wave speed $c_s = \sqrt{k}$. For a longitudinal plane wave of wavenumber $\xi = 2\pi/\lambda$, the Gauss–Newton step Hessian $H = \frac{1}{\Delta t^2} I + k J^T J$ has symbol:
$$\lambda(\xi)\,\Delta t^2 = 1 + r_k(\Delta t)\, (\xi s)^2\, |\widehat{W}(\xi)|^2.$$
For 2D Wendland C2 ($h = 2.6 s$, second moment $\sigma_W^2 \approx 0.0694\, h^2$), the peak eigenvalue occurs at $\lambda_{\text{peak}} \approx 1.65 h \approx 4.3 s$:
$$\lambda_{\max}(H)\,\Delta t^2 \approx 1 + \frac{5.30}{2.6^2}\, r_k(\Delta t) \approx 1 + 0.78\, r_k(\Delta t) \approx \mathbf{26{,}000} \quad (\text{at } 60\text{ Hz}).$$
Meanwhile, for a column of $M = H/s$ particles (quarter-wave $\xi_1 = \frac{\pi}{2Ms}$):
$$\lambda_1(H)\,\Delta t^2 \approx 1 + r_k(\Delta t)\left(\frac{\pi}{2M}\right)^2.$$
And critically, **every incompressible (divergence-free) displacement** ($J u = 0$—i.e., waves, sloshing, and U-tube equalization!) lies in the nullspace of $J^T J$, so:
$$\lambda_{\text{div-free}}(H)\,\Delta t^2 = \mathbf{1}.$$

Evaluating at 60 Hz ($r_k = 33{,}333$):
- **Column $H = 0.25\text{ m}$ ($M=20$):** $\lambda_1 \Delta t^2 \approx 207 \implies \kappa_{\text{comp}} = \lambda_{\max}/\lambda_1 \approx \mathbf{126}$.
- **Column $H = 0.60\text{ m}$ ($M=45$):** $\lambda_1 \Delta t^2 \approx 41.6 \implies \kappa_{\text{comp}} \approx \mathbf{625}$.
- **Wave tank length ($M=200$):** $\lambda_{\text{tank}} \Delta t^2 \approx 9.2 \implies \kappa_{\text{comp}} \approx \mathbf{2{,}830}$.
- **Full primal Hessian (including divergence-free modes):** $\kappa_{\text{full}} = \lambda_{\max}/\lambda_{\text{div-free}} \approx \mathbf{2.6 \times 10^4}$ (independent of $M$, and higher at walls).

#### Convergence rates of Jacobi and two-level methods
Look at `gauss_newton_diagonal` ([sim/fluid.py:396-423](sim/fluid.py:396-423)). Inside the interior, $\sum_j \nabla W_{ij} \approx 0$, so `own` $\approx 0$ and $D_i \Delta t^2 \approx 1 + 0.163\, r_k(\Delta t) \approx \mathbf{5{,}434}$ at 60 Hz.
- **Maximum preconditioned eigenvalue:** $\lambda_{\max}(D^{-1} H) \approx 0.78 / 0.163 \approx 4.8$ (up to $8\text{--}10$ near corners/walls, which is why Jacobi is only stable for $\alpha \le 0.1\text{--}0.2$).
- **Jacobi ($\alpha = 0.1$) contraction factor $\rho = 1 - \alpha \lambda / D$:**
  - $M = 20$ hydrostatic mode: $\rho = 1 - 0.1(207/5434) = 0.9962$ ($\sim 600$ iters for $10\times$ error drop).
  - $M = 45$ hydrostatic mode: $\rho = 0.99923$ ($\sim 3{,}000$ iters for $10\times$ drop).
  - **Divergence-free wave / U-tube mode:** $\rho = 1 - 0.1(1/5434) = \mathbf{0.999982}$ ($\sim 125{,}000$ iters!). The diagonal penalty over-damps incompressible flow by **$5{,}400\times$**!
- **Two-level primal methods:** Standard cell-mean (piecewise-constant) coarse prolongation in primal $x$-space suffers classic **volumetric/penalty locking**: a coarse cell can only shift rigidly, creating massive $k J^T J$ spikes at cell seams, so a naive 2-level primal method stalls at $\rho \approx 1 - O(1/r_k)$ on divergence-free modes. In contrast, a **dual scalar pressure ($p$-space)** two-level V-cycle removes the nullspace completely and achieves $\rho \approx 0.15\text{--}0.25$ per cycle, independent of $M$ and $r_k$.

#### What stiffness ratio a game should use (and a scaling bug to fix)
Hydrostatic compression at depth $H$ is $C_{\text{bot}} = g H / k = g H / c_s^2$. At `stiffness_ratio = 3000` ($s = 0.0133\text{ m}$), $k = 21{,}227\text{ m}^2/\text{s}^2$ ($c_s = 146\text{ m/s}$), giving $C_{\text{bot}}(0.6\text{ m}) = \mathbf{0.028\%}$—**100× stiffer than a game needs!**

| `stiffness_ratio` (200 Hz) | $r_k$ at 60 Hz | $c_s$ at 1.8K ($s=13.3\text{ mm}$) | $C_{\text{bot}}(0.6\text{ m})$ at 1.8K | $C_{\text{bot}}(0.6\text{ m})$ at 10K ($s=5.6\text{ mm}$) | $\kappa_{\text{full}}$ (60 Hz) |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 33,333 | 146 m/s | 0.028% | 0.16% | 26,000 |
| 1,000 | 11,111 | 84 m/s | 0.083% | 0.47% | 8,700 |
| 300 | 3,333 | 46 m/s | 0.28% | 1.56% | 2,600 |
| **100** | **1,111** | **26.6 m/s** | **0.83%** | **4.69%** | **870** |
| **30** | **333** | **14.6 m/s** | **2.77%** | 15.6% (too soft) | **260** |

- **Critical scaling caveat in [sim/fluid.py:224](sim/fluid.py:224):** Because $k = r_k s^2/\Delta t^2 \propto s^2$, a fixed `stiffness_ratio` is $5.6\times$ softer at 10K particles than at 1.8K. Specify **physical bulk modulus** $k = c_s^2 \in [400, 1000]\text{ m}^2/\text{s}^2$ ($c_s \approx 20\text{--}32\text{ m/s}$, standard WCSPH $c_s \approx 10 v_{\max}$), which keeps hydrostatic compression at $0.6\text{--}1.5\%$ and impact compression $\le 5\%$ across all resolutions (`stiffness_ratio` $\approx 60\text{--}150$ at 1.8K, $\approx 300\text{--}800$ at 10K).
- **Verdict:** Yes, $r_k^{(200)} = 3{,}000$ ($r_k^{(60)} = 33{,}333$) is mathematically too stiff for **any** primal $K \le 5$ solver without a dual-pressure coarse solve. Even softening to $k = 500\text{ m}^2/\text{s}^2$ only reduces $\kappa_{\text{full}}$ to $\sim 800\text{--}3{,}000$—helpful, but still requiring a locking-free coarse solver at 10K+ particles.

---

### 3. Coarse Correction That Actually Transmits Pressure

#### Why the current `CoarseLevel` ([sim/optimizer.py:215-229](sim/optimizer.py:215-229)) fails
1. **Too few hops:** At 5K `wave_tank` ($205s$ wide), `c=16` is 13 cells wide; `coarse_rounds=1` moves information 1 cell per iteration ($0.14\text{ m}$).
2. **Vector mean pooling cancels opposing compression gradients** inside a cell, and the network never sees the scalar $C_i$.
3. **Primal prolongation locks:** Adding a constant displacement `self.back(coarse)[level.cluster]` to every particle in a $16s \times 16s$ box tears/crushes cell seams.
4. **Coarse edges bleed through solid obstacles** ([sim/optimizer.py:78-97](sim/optimizer.py:78-97)).

#### Option comparison (PTX costs at 10K particles; current 3-level $W=96$ is $0.34\text{ ms/iter}$)

| Option | PTX cost at 10K | Handles obstacles & U-tube? | Stiffness-independent? | Verdict |
|---|---:|---|---|---|
| **A. Eulerian MAC-grid Pressure-Poisson Warm Start (FLIP/APIC-style)** | **0.20–0.28 ms** (once/step) | Yes (solid face mask) | Yes ($k \to \infty$) | **Best game engineering bet** |
| **B. Dual-Pressure Grid MG V-cycle on $C_i$** | **0.25–0.35 ms** / V-cycle | Yes (solid cell mask) | Yes | **Best pure incremental-potential fit** |
| **C. Column-wise hydrostatic pre-solve** | 0.05 ms | **No** (1D vertical only; fails waves & U-tube) | Vertical only | **Reject** |
| **D. Learned bilinear scalar-pressure coarse head + coarse-res loss** | **0.10–0.18 ms** / iter | With edge masking | Partially (up to $r_k \sim 3\text{K}$) | **Best pure-learned fallback** |

#### Recommended design: Dual-Pressure Grid MG (Option B) or MAC-Grid Poisson Warm Start (Option A)
At 10K particles in a $1.8 \times 0.6\text{ m}$ tank ($s \approx 6\text{ mm}$), a coarse grid of spacing $\Delta x_g = 2s$ is only $\sim 150 \times 50 \approx 7{,}500$ cells—small enough to live entirely in L2 cache. Inside a single CUDA graph, 2 V-cycles of red-black Gauss–Seidel across 4 levels ($150\times 50 \to 75\times 25 \to 38\times 13 \to 19\times 7$) perform $< 300\text{ kFLOP}$ total (~0.10–0.15 ms), plus bilinear P2G (~0.05 ms) and G2P (~0.05 ms): **~0.25 ms total**.

- **Option A (MAC-grid warm start in `Episode.prepare_step()`):**
  1. Bilinearly splat particle mass $m_i$ and predicted momentum $m_i v_i^*$ ($v^* = v^n + \Delta t g$, with obstacle velocity on solid faces!) to MAC grid faces; mark cells with `obstacle_sdf < 0` as solid (Neumann $\partial_n p = 0$) and empty cells as air (Dirichlet $p = 0$).
  2. Solve the screened Poisson equation with 2 MG V-cycles:
     $$\left(-\Delta_g + \frac{1}{k\,\Delta t^2}\right) p = -\frac{1}{\Delta t}\nabla_g \cdot v^* + \frac{\beta}{\Delta t^2} \max\!\left(\frac{\rho_g}{\rho_0} - 1,\, 0\right)$$
     (the $\beta \approx 0.5$ density drift term prevents volume loss, and $\frac{1}{k\Delta t^2}$ matches the exact physical compressibility of `packed_energy`!).
  3. Gather the curl-free displacement warm start: $x^{(0)} = \tilde x - \Delta t^2 \, \mathrm{G2P}(\nabla_g p)$ (for moving obstacles, add obstacle surface velocity on solid faces so `wave_tank`'s paddle drives a tank-wide wave on iteration 0!).
- **Option B (exact dual coarse step inside the solver):** Restrict $C_i$ to the $2s$ grid, solve $(-\Delta_g + \frac{1}{k\Delta t^2}) p_g = R C$, prolongate $p_i = P p_g$, and apply $\Delta x = -\Delta t^2 J^T p$ (one extra pair loop, ~0.05 ms). This stays strictly on the `packed_energy` objective.
- **How this fits the learned-optimizer framing & training:** Put Option A (or B) deterministically inside `Episode.prepare_step()` (detached—no backprop through MG) and run **$K = 2\text{--}3$ learned iterations** (`width=64` or `96`) afterward. The grid handles the linear, global elliptic pressure solve (where classical MG is unbeatable at 0.25 ms), and the learned GNN specializes entirely in the **nonlinear sub-grid residual**: particle packing, sharp free surfaces, wall-fill boundaries, viscosity, and multi-material contacts. Total 10K frame time: **$0.25 + 3 \times 0.28 \approx \mathbf{1.1\text{ ms}}$** ($W=64$ drops it to **~0.85 ms**—half the 2 ms stretch goal!).
- **If you also test Option D (pure learned coarse pressure):** In [sim/optimizer.py:215-229](sim/optimizer.py:215-229), replace piecewise-constant `pool` with bilinear splat of `[hidden, C_i]` to a 2D grid, mask edges with `obstacle_sdf(midpoint) < 0`, predict a scalar coarse pressure $\phi_c$, and add $-\alpha_c \mathrm{G2P}(\nabla_g \phi_c)$ directly to the final displacement (curl-free, zero locking). Train with `--unroll-step` plus a coarse-residual penalty $\lambda_c \|R_4 \nabla E(x_K)\|^2 / E_{\text{norm}}$.

---

### 4. Initial Guess

- **Coarse-grid pressure-Poisson warm start (recommended, ~0.25 ms at 10K):** Removes $>90\%$ of the low-frequency error on *every* frame—resting pools, moving paddles (`wave_tank`), communicating vessels (`u_tube`), and impacts—because it directly solves the global elliptic BVP at $t^{n+1}$.
- **Previous-step pressure warm start (~0.04 ms, zero grid needed):** Distinct from the unstable cross-step augmented Lagrangian (Round 2), keep $\lambda = 0$ in `packed_energy` and use last step's pressure displacement $\delta x_p^{n-1} = x^n - \tilde x^{n-1}$ *only* to form a candidate initial guess $x_{\text{try}} = x_{\text{init}} + \gamma\, \delta x_p^{n-1}$ ($\gamma = 0.5$), **strictly gated by a per-episode energy check** `if E(x_try) < E(x_init)` (or per-particle clamping to $0.25s$ where $C < 0.05$). This eliminates the impact-overshoot divergence that broke velocity extrapolation in sweep round 1, and cheaply accelerates steady hydrostatic/U-tube equilibrium, though it cannot anticipate a new paddle stroke or impact.
- **Hydrostatic profile ($p_{\text{hyd}}(y) = g(y_{\text{surf}} - y)$):** Cheap (~0.02 ms) for $t=0$ initialization so pools don't emit a frame-0 acoustic shock, but useless dynamically for waves, sloshing, or U-tubes.
- **Note on [sim/fluid.py:388-393](sim/fluid.py:388-393):** NeDO's `initial_guess` already avoids pushing a resting pool into the floor (`dy = 0` when $v = v_{\text{prev}} = 0$), which is great for rest, but means at $t=0$ (uncompressed lattice) and in `wave_tank`/`u_tube` the entire pressure solve starts from zero every frame—making the Poisson warm start the decisive upgrade.

---

### 5. Exact Reference Gaining Energy

#### Can a converged implicit-Euler step legitimately raise $E$ or $H$?
Recall the exact energy identity (Round 5) for total stored energy $H = \frac{1}{2}\|v\|_M^2 + \sum m_i g y_i + U_{\text{int}}(x)$:
$$H^{n+1} - H^n = \underbrace{r^\top \Delta x}_{\text{residual work}} - \frac{1}{2}\|v^{n+1} - v^n\|_M^2 - 2 U_{\text{visc}}(\Delta x) - \underbrace{\Big(U_{\text{int}}(x^n) - U_{\text{int}}(x^{n+1}) + \nabla U_{\text{int}}(x^{n+1})^\top \Delta x\Big)}_{B_{U_{\text{int}}}(x^n \,\|\, x^{n+1})}.$$
1. **Mechanical energy $E$ (without $U_{\text{int}}$): YES**, legitimately rises whenever compressed fluid or wall contacts rebound into KE—but cannot sustainably climb $+0.92\text{ J/kg}$ above post-impact levels over 1.5 s.
2. **Full stored energy $H$: YES, mathematically possible for our non-convex $U_{\text{dens}}(x)$!** The Hessian of the density kernel is:
   $$\nabla^2 W(\mathbf{r}) = W''(r)\,\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + \frac{W'(r)}{r}\,(I - \hat{\mathbf{r}}\hat{\mathbf{r}}^\top).$$
   Because $W'(r) < 0$ everywhere on $(0, h)$ (and $W''(r) < 0$ inside the core $r < h/4 = 0.65s$), the second-order term $k C_i \nabla^2 C_i$ has **negative eigenvalues** whenever $C_i > 0$. During a violent 60 Hz wall impact with strong shear and large displacements, $B_{U_{\text{int}}}(x^n \| x^{n+1})$ can turn negative, allowing even an exact $r=0$ stationary point to gain $H$.
3. **HOWEVER, `sim/exact.py` currently has three concrete instrument bugs that almost certainly explain most of the `+0.92 J/kg` rise:**
   - **Float32 Armijo stall ([sim/exact.py:39-45, 64-68](sim/exact.py:39-45)):** At $\kappa \approx 2.6\times 10^4$, `float32` energy precision is $\sim 1.2\times 10^{-7}$. Both the Armijo check (`new_energy <= energy + 1e-4 * t * slope`) and the `change < 1e-7` stop trigger on fp32 rounding noise while $\|r\|$ is still large (line 45 breaks silently!).
   - **Frozen diagonal preconditioner ([sim/exact.py:20](sim/exact.py:20)):** `inverse_diagonal` is computed once at $x^{(0)}$ and only refreshed after $1.35s$ drift; during a wall hit, contacts switch on/off and $D$ jumps $10^4\times$, stalling L-BFGS at the 1,000-iter cap.
   - **Post-solve hard box clamp ([sim/sweep.py:37](sim/sweep.py:37)):** `exact_solve` minimizes the unclamped soft-wall potential, and then `sweep.py:37` hard-clamps `x` to the box *afterward*, injecting an unmodeled velocity kick!

#### How to validate the instrument
Add a `float64` mode to [sim/exact.py](sim/exact.py) with: (i) gradient stopping criterion $\|D^{-1/2} g\|_\infty < 10^{-8}$, (ii) `inverse_diagonal` refreshed every 25 iterations, (iii) soft walls kept strong enough that no particle hits the post-clamp (log clamp count), and (iv) per-step logging of all four terms in the exact $\Delta H$ identity above: `(H_after - H_before, r·dx, -0.5||dv||^2, -B_U)`.
- If $r^\top \Delta x$ dominates the energy rises, the `exact2` bug was purely fp32 under-convergence.
- If $-B_U > \frac{1}{2}\|\Delta v\|^2$ occurs on converged $r \approx 0$ impact steps, you have isolated the exact physics share.

#### If the physics itself injects energy, what energy to use
- **Do NOT switch to a Gonzalez discrete gradient:** It is non-conservative (no scalar potential $E_{\text{IP}}$), breaking NeDO's self-supervised energy loss.
- **Best option (keeps a strictly convex scalar potential per step):** **Sequential Convex / Gauss–Newton Density Penalty** (the primal equivalent of IISPH/PBF): linearize $C_i(x) \approx C_i(x^n) + J_i(x^n)(x - x^n)$ (with $J$ frozen at $x^n$ or refreshed once mid-step). Then $U_{\text{dens}}^{\text{cvx}}(x) = \frac{k}{2}\sum_i \max(C_i^n + J_i^n(x - x^n), 0)^2$ is **100% convex** ($H = I/\Delta t^2 + k J^\top \mathrm{diag}(a) J \succeq 0$, zero negative curvature!).
- **Simplest option if `float64` shows $-B_U$ is tiny:** Lower stiffness to $k \approx 500\text{--}1000\text{ m}^2/\text{s}^2$ (smaller $k C_i \nabla^2 C_i$) and add mild baseline physical viscosity ($\nu \approx 0.5\text{--}1.0\text{ s}^{-1}$) so $2 U_{\text{visc}}$ easily dominates tangential non-convexity.

---

### 6. Classical Baselines (PBF, DFSPH, IISPH)

#### How they avoid wave death and boiling at game budgets
1. **They solve in dual pressure space ($\lambda$ or $p$), not primal $x$-space:** Updates take the form $\Delta x = -J^\top \lambda$, which is strictly curl-free. Divergence-free flow (waves, U-tube equalization, vortices) is **never** damped by a $5{,}400\times$ diagonal penalty!
2. **Exact zero-residual fixed point by construction:** Where $C_i \le 0$, $\lambda_i = 0 \implies \Delta x_i = 0$ identically. A calm pool cannot boil.
3. **Stable pressure warm-starting & velocity divergence projection:** IISPH and DFSPH warm-start pressures ($\lambda^{(0)} = 0.5\,\lambda^{n-1}$) and solve with relaxed Jacobi ($\omega = 0.5$) on the true diagonal of $J J^\top$. **DFSPH** splits the step into a density solve ($C_i \le 0$) and a velocity divergence-free solve ($\dot{\rho}_i \le 0$), preventing density drift over large 60 Hz steps so 2–4 iterations suffice. **Game PBF (FleX)** uses 2–4 substeps at 120–240 Hz with soft relaxation $\varepsilon$ (accepting 1–3% compression) and Gauss–Seidel/SOR or XSPH.

#### Benchmark right now?
**Yes—immediately, before spending another dollar on training.** You already have `pbf_step` in [sim/solver.py:376-398](sim/solver.py:376-398) (just add obstacle SDFs and under-relaxation $\omega = 0.5$), and DFSPH is ~70 lines of PyTorch reusing `wendland_gradient`, `compression`, and `walls_fill_gradient`.

**Recommended target-bar suite (on `wave_tank`, `u_tube`, `pool`, `dambreak`):**
1. **PBF (FleX game bar):** (a) 60 Hz, $K=6$, $\omega=0.5$, $\varepsilon = 0.01 \|\nabla C_0\|^2$; (b) 2×120 Hz substeps, $K=4$/substep (8 total iters, **~0.5–0.7 ms** in CUDA at 10K).
2. **DFSPH (incompressible SPH bar):** 60 Hz, $\omega=0.5$, warm-start $0.5 p^{n-1}$, $\eta_\rho = 0.5\%$, $\eta_v = 0.5\%$, capped at $K_\rho=4, K_v=4$ (8 total sweeps, **~0.6–0.9 ms** in CUDA at 10K).

This immediately tells you the exact wave-transmission and U-tube equalization bar a 1–2 ms game fluid achieves—and exposes whether your learned solver needs a grid warm start to beat it.

---

### 7. Batch 6b: Next 8 Experiments in Priority Order (~$4.80 of $37 Remaining)

Fix [sim/train.py:32](sim/train.py:32) first: extend `horizon_caps` to `{128: 3, 256: 2, 512: 2, 1024: 2, 2048: 2}` so `--horizons-max 2048` does not fill the pool with 2048-step episodes.

#### Three proposed new flags
1. **`--stiffness-range LO,HI`** ([sim/train.py:112,189](sim/train.py:112)): Replaces the hardcoded `3e2, 1e4` log-uniform bounds (5 lines). Lets us train in the game-conditioned regime (`30,1000`).
2. **`--poisson-warmstart CELL`** (new `sim/coarse_grid.py` ~70 lines, hooked into `Episode.prepare_step()` at [sim/solver.py:56-60](sim/solver.py:56-60)): Bilinear P2G of $(m, m v^*)$ on a `CELL*s` MAC grid (default `2.0`), 2 red-black Gauss–Seidel MG V-cycles solving $(-\Delta_g + \frac{1}{k\Delta t^2}) p = -\frac{1}{\Delta t}\nabla\cdot v^* + \frac{0.5}{\Delta t^2} C_g^+$, solid Neumann mask from `obstacle_sdf` (with moving-paddle face velocity!), Dirichlet $p=0$ on air, G2P warm start $x^{(0)} = \tilde x - \Delta t^2 \nabla_g p$ guarded by $E(x^{(0)}) \le E(x_{\text{init}})$. Detached in training; ~0.25 ms in PTX at 10K.
3. **`--coarse-pressure` + `--coarse-res-loss W`** ([sim/optimizer.py:215-229](sim/optimizer.py:215-229), [sim/solver.py:256-291](sim/solver.py:256-291)): Bilinearly splats `[hidden, C_i]` to coarse grids, masks obstacle-crossing edges, predicts scalar $\phi_c$, injects curl-free $-\mathrm{G2P}(\nabla_g \phi_c)$ into the output head; `--coarse-res-loss` adds $W \|R_4 \nabla E(x_K)\|^2 / E_{\text{norm}}$ to the terminal loss.

#### Prioritized Batch 6b queue (all runs 30K steps unless noted; every run evaluated on `energy_bench.py` including `wave_tank` & `u_tube` with `pos_agitation`)

1. **Exp 1 — Non-training Forensic & Baseline Gate (~$0.15, run first):**
   Run (a) Q1 residual/error spectrum probe, (b) Q5 `float64` `exact_solve` with `(r·dx, -B_U)` decomposition on `dambreak`, `pool`, `u_tube`, `wave_tank`, (c) stiffness sweep `stiffness_ratio` $\in \{3000, 1000, 300, 100, 30\}$, and (d) PBF + DFSPH baselines. *Sets the physics floor and target bar before GPU training.*
2. **Exp 2 — `b6b-gate-work-var` (~$0.60, 100% existing flags — tests fixed-point gate + work loss + variety):**
   `--levels 4,16 --coarse-rounds 1 --width 96 --weighted --hz 60,120 --budgets 3,5 --horizons-max 2048 --reset-history --residual-gate 4.0 --gate-neighborhood --terminal-work-loss 0.25 --variety`
   *Tests whether Astra's Round-5 structural fixes + `--variety` break the 0.50–0.60 m/s Batch-5 plateau.*
3. **Exp 3 — `b6b-precond-unroll-var` (~$0.75, 100% existing flags — tests Gemini's fixed-point head + unrolled dissipation):**
   `--levels 4,16 --coarse-rounds 1 --width 96 --weighted --hz 60,120 --budgets 3,5 --horizons-max 2048 --preconditioned --unroll-step --diss-weight 5.0 --norm-floor 1e-3 --reset-history --variety`
   *Head-to-head against Exp 2 on the exact same `--variety` distribution.*
4. **Exp 4 — `b6b-soft-3lvl-cr2` (~$0.60, zero PTX kernel changes — tests softer conditioning + deeper coarse rounds):**
   `--levels 4,16,64 --coarse-rounds 2 --width 96 --weighted --hz 60,120 --budgets 3,5 --horizons-max 2048 --reset-history --residual-gate 4.0 --gate-neighborhood --variety --stiffness-range 30,1000`
   *Engine already supports 3 levels × 2 rounds. Directly tests whether 10–30× better conditioning + 2 coarse rounds unlocks waves & U-tube without a grid solver.*
5. **Exp 5 — `b6b-poisson-precond-fast` (~$0.65, highest-EV structural bet — MG Poisson warm start + slim $W=64$, $K=2\text{--}3$):**
   `--poisson-warmstart 2.0 --levels 4,16 --coarse-rounds 1 --width 64 --weighted --hz 60,120 --budgets 2,3 --horizons-max 2048 --preconditioned --unroll-step --diss-weight 5.0 --norm-floor 1e-3 --reset-history --variety`
   *Targets ~0.85–1.1 ms at 10K particles while transmitting waves and equalizing the U-tube even at `stiffness_ratio = 3000`.*
6. **Exp 6 — `b6b-poisson-gate-compat` (~$0.60, clean ablation isolating `--poisson-warmstart` on the standard GNN):**
   `--poisson-warmstart 2.0 --levels 4,16 --coarse-rounds 1 --width 96 --weighted --hz 60,120 --budgets 3,5 --horizons-max 2048 --reset-history --residual-gate 4.0 --gate-neighborhood --variety`
   *Direct 1-variable control against Exp 2.*
7. **Exp 7 — `b6b-coarse-pressure` (~$0.70, pure-learned alternative to classical MG):**
   `--coarse-pressure --coarse-res-loss 1.0 --levels 4,16,64 --coarse-rounds 2 --width 96 --weighted --hz 60,120 --budgets 3,5 --horizons-max 2048 --preconditioned --unroll-step --diss-weight 5.0 --norm-floor 1e-3 --reset-history --variety --stiffness-range 30,1000`
   *Tests whether a curl-free learned coarse pressure head eliminates primal locking without a classical Poisson solve.*
8. **Exp 8 — `b6b-winner-8k-seed2` (~$0.80, conditional scale + replication gate):**
   Take the single winner of Exps 2–7 that passes **all three** gates (`wave_transmission > 0.6`, U-tube equalization without freezing, still-pool `pos_agitation < 0.10 m/s`), and retrain with `--max-particles 8000 --seed 42` (plus `--scenarios obstacles,mass` if not already via `--variety`). Confirms 10K zero-shot transfer and removes the single-seed validity threat—still leaving ~$32 in reserve for the winning architecture's follow-up and 3D port.
