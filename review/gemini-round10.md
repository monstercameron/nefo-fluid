[assistant]
### 1. Is the "cold lattice / shear stiffness" hypothesis plausible — and how to test it?

**Yes — specifically as *kernel-under-resolved particle caging / glassy shear stiffness*, not just initial cubic symmetry.**

- **Quantitative fit to the 7% short period ($1.29\text{ s}$ vs. $1.39\text{ s}$):**
  - Raising $\omega^2$ by $+16\%$ in this tank ($W=1\text{ m}, H\approx 0.26\text{ m}, k=\pi\text{ m}^{-1}, \tanh(kH)\approx 0.67$) requires an effective shear modulus of only
    $$G_{\text{eff}} = \frac{\rho g \tanh(kH)}{4k}\cdot 0.16 \approx 84\text{ Pa},$$
    which is just **~6.6% of the mean hydrostatic pressure** $\bar{P} = \frac{1}{2}\rho g H \approx 1275\text{ Pa}$.
  - At $h = 2.1s$, 3D Wendland C2 ([pbf3d.wgsl:104-113](webgpu/shaders/pbf3d.wgsl#L104-L113)) is severely under-sampled: self-weight $W(0)$ is **35%** of $S_0 = 2.850$, the 6 nearest neighbors at $1s$ are **46%**, the 12 at $\sqrt{2}s$ are **18%**, and everything past $1.5s$ is **1.1%** (**only 26 non-trivial neighbors**; $S_0$ exceeds the continuum integral $S_{\text{cont}} = \frac{2\pi}{21}(2.1)^3 = 2.771$ by **+2.85%**). On a simple cubic lattice under hydrostatic pressure $P$, the Born simple-shear modulus from this discretization alone is $C_{44} = \frac{P}{S_0}\frac{d^2 S}{d\gamma^2} \approx +0.041\,P \approx 52\text{ Pa}$ — right on the 84 Pa scale.
- **Why `jitter = 0.3s` did not refute it:**
  - A cold, disordered repulsive-sphere fluid under confining pressure $\bar{P}$ is a **jammed amorphous glass**, which still has a finite static shear modulus $G_{\text{glass}} \sim O(0.05\text{--}0.15)\bar{P}$ and **plastic cage-rearrangement (T1) yield loss** (explaining *both* short $T$ and low $\tau$). Because $S_{\text{SC}} > S_{\text{cont}}$ by 2.85%, disordering drops $\rho < \rho_0$ until gravity compacts it back into a jammed state; flat walls also re-stratify 3–4 layers deep (~half a 17-layer tank).
  - Heating to `80–240 mm/s` matches the slosh velocity ($\sim 100\text{ mm/s}$), **fluidizing** the cages ($G_{\text{eff}} \to 0 \implies T \to 1.38\text{ s}$) while simultaneously pumping energy into $\tau$.
- **Important secondary effect (explains DFSPH's remaining rest heat):** With `images=1`, DFSPH's `147 mm/s` (4 iters) $\to$ `26 mm/s` (12 iters) shows Jacobi converges, but the density solve (`MODE 0`, [pbf3d.wgsl:868-878](webgpu/shaders/pbf3d.wgsl#L868-L878)) turns residual compression into outward velocity ($\dot{C} = -C/\Delta t$) that the one-sided, `dfDivDens=0.95`-gated divergence solve (`MODE 1`) never retracts on the next substep.

#### Decisive, cheap tests (ranked by signal / effort)

1. **Kernel support $h/s$ sweep at fixed $N = 20\text{K}$ (most decisive, ~15 min):**
   - Temporarily raise `CAP` (256–384) and run `hSpacings = 2.1, 2.5, 2.9, 3.2` with Wendland C2, plus **Cubic Spline at `2.1, 2.5`** (do **not** test Wendland C4 at `2.1` — C4 is *more* centrally peaked and needs $h \gtrsim 3.3s$).
   - **Verdict:** Moving Wendland C2 from $h=2.1s$ (~26 effective neighbors, $E_0=+2.85\%$) to $h=3.0s$ (~105 neighbors, $E_0<0.05\%$) collapses the kernel-cage barrier by >10× at the *same* 17 layers. If $T \to 1.37\text{--}1.39\text{ s}$ and $\tau$ jumps at fixed $N$, kernel-cage shear stiffness is proved.
2. **Amplitude sweep & instantaneous $T(t)$ during decay (~5 min, zero code change):**
   - Run mode-1 slosh at 0.3×, 1×, and 3× poke amplitude and measure period per half-cycle as it decays.
   - **Verdict:** Jammed/yield-stress stiffness is strain-softening — large amplitude breaks cages ($T$ starts closer to $1.39\text{ s}$ and shortens as amplitude falls); pure linear viscosity keeps $T$ constant.
3. **Resolution sweep $N \in \{5\text{K}, 20\text{K}, 50\text{K}, 100\text{K}\}$ at fixed $h/s = 2.1$ with converged iterations (~10 min):**
   - Scale iterations with $N^{1/3}$ (e.g., 12–24 PBF/DFSPH iters) so incomplete Jacobi convergence does not confound $N$.
   - **Verdict:** Bulk kernel-cage stiffness $G_{\text{eff}} \propto \bar{P}\,f(h/s)$ is **independent of $N$** (so $T$ stays ~1.29 s across $N$), whereas wall/free-surface boundary-layer effects ($O(s/H)$) vanish as $N$ grows. This cleanly separates bulk $h/s$ caging from finite-depth $s/H$ effects.
4. **Direct shear-rebound test for $G_{\text{eff}}$ + $g(r)$ (~30 min):**
   - Impose a divergence-free shear mode $v_x(y) = v_0\cos(\pi y/H)$ (at $v_0 = 5, 20, 100\text{ mm/s}$, zero free-surface wave) and track the modal projection $\langle v_x \cos(\pi y/H)\rangle(t)$. A Newtonian fluid decays monotonically; a jammed fluid **rebounds/oscillates** at $\omega_s = (\pi/H)\sqrt{G_{\text{eff}}/\rho}$, giving $G_{\text{eff}}$ directly in Pa.
   - Compute $g(r)$ and wall-normal layering $\rho(y)$ on one settled snapshot for structural confirmation (note: $g(r)$ alone is inconclusive since a disordered glass can still have $G_{\text{eff}} > 0$).

---

### 2. What realistic $\tau$ should a particle method reach at 17 layers?

- **Exact viscous equivalence:** For mode-1 gravity waves of any depth, $1/\tau = 2\nu_{\text{eff}} k^2$ ($\tanh(kH)$ cancels exactly). Current $\tau = 5.7\text{ s}$ corresponds to $\nu_{\text{eff}} \approx 8.9 \times 10^{-3}\text{ m}^2/\text{s}$ (~9× glycerin; XSPH at `0.005` only contributes $\nu_{\text{XSPH}} \approx 6 \times 10^{-5}\text{ m}^2/\text{s}$). Real water in this glass tank has $\tau_{\text{phys}} \approx 25\text{--}100\text{ s}$ (wall Stokes layers + meniscus).
- **Published PBF / DFSPH / SPH slosh benchmarks:**
  - Graphics PBF/DFSPH papers (Macklin & Müller 2013; Bender & Koschier 2015/2017; Band et al. 2018) benchmark 1–3 s dam breaks and density stability rather than long-time free-slosh $\tau$. At game PBF settings (~15–20 layers, 3–4 substeps, 4–6 Jacobi iterations, $h \approx 2s$), **$\tau \approx 4\text{--}8\text{ s}$ is already near PBF's practical ceiling** because position projection ($v = (x^*-x)/\Delta t$), low iteration counts, and particle rearrangement inject strong numerical dissipation.
  - Engineering SPH standing-wave / slosh validations (Colagrossi et al. 2013 *Phys. Rev. E* on numerical viscosity in SPH standing waves; Lind et al. 2012 ISPH + Fickian particle shifting; Green & Peiró 2018 long-duration SPH sloshing) explicitly find severe excess damping and frequency error at $H/s \approx 15\text{--}20$ with compact kernels. Reaching **$\tau \ge 10\text{--}20\text{ s}$ and $<2\%$ period error** in pure SPH/ISPH typically requires **all three** of: larger kernel support (Wendland C2 $h \ge 2.6\text{--}3.0s$, per Dehnen & Aly 2012), converged velocity-level pressure (ISPH/DFSPH to $<0.1\%$ error), and particle shifting (PST) — usually at $H/s \ge 30\text{--}60$.
- **Takeaway:** $\tau \approx 5.7\text{ s}$ is already close to what 3×4 Jacobi PBF at 17 layers and $h=2.1s$ can do. Getting to $\tau \ge 10\text{ s}$ + $T = 1.39\text{ s}$ cleanly in real time is uphill for pure SPH/PBF at this particle budget, and natural for a grid pressure solve.

---

### 3. Ranked cheapest real-time ways to reach $\tau \ge 10\text{ s}$ with exact period (WebGPU @ 20–50K)

Baseline reference from [DEVLOG.md:1406-1415](DEVLOG.md#L1406-L1415): 48.8K PBF = **~8.0–8.5 ms sim mean**, **16.0 ms total p95** (render ~6–8 ms).

| Rank | Approach | Expected $\tau$ & $T$ | Est. WebGPU sim cost (20K / 50K) | Assessment |
|---|---|---|---|---|
| **1** | **3D MAC-grid APIC / blended FLIP-APIC (95–98% FLIP + 2–5% APIC) + Grid Poisson (Multigrid or warm-started Red-Black/Chebyshev)** | **$\tau \approx 20\text{--}60\text{ s}$**, **$T \approx 1.38\text{--}1.39\text{ s}$**, rest $< 1\text{ mm/s}$ | **~1.0–1.8 ms / ~1.5–3.0 ms** (1 substep @ 60 Hz, $64\times 32\times 28 \approx 57\text{K}$ cells; ~2.5–4.5 ms at 2 substeps or $80\times 36\times 32$) | **Best physics-per-ms by far.** Eliminates neighbor lists, `CAP` overflows, wall fill/images, and all particle-cage shear stiffness ($G_{\text{eff}}=0$ identically). Exact free-slip on the 5 glass panes is trivial ($u_n = 0$ on boundary faces). Use sub-cell ghost-fluid $p=0$ at the free surface (Gibou/Batty) to avoid stairstep ripple damping, and a light density-correction RHS (Ando/Kugelstadt) so particles stay uniform. Fits **100K+ particles** inside 16 ms. |
| **2** | **2D Heightfield / Dispersive SWE bulk + 3D particles for spray/bodies only** (Chentanez & Müller style) | **$\tau \ge 30\text{ s}$**, **$T = 1.39\text{ s}$**, razor-sharp ripples | **< 0.5 ms** (on existing $160\times 68$ grid = 10.9K cells) | Cheapest overall and solves ripples + slosh simultaneously for a game fish tank, **if** dropping a full 3D volumetric particle bulk is acceptable. Do **not** two-way couple a 2D SWE bulk against a full 3D PBF bulk (the two solvers fight over $T=1.39$ vs $1.29\text{ s}$). |
| **3** | **Pure particle upgrade: Cubic Spline $h = 2.4s$ (or Wendland C2 $h = 2.7\text{--}2.8s$) + Fickian Particle Shifting (PST) + Decoupled PBD-position / DFSPH-divergence** | **$\tau \approx 8\text{--}15\text{ s}$**, $T \approx 1.35\text{--}1.38\text{ s}$ (conditional on Test 1) | **~5–8 ms / ~12–20 ms** (neighbor loop scales as $(h/s)^3$: $1.5\times$ for $2.4s$, $2.4\times$ for $2.8s$ + `CAP` bump) | Worth testing first *only* via Test 1 to confirm the physics, but at 50K particles Wendland $h=2.8s$ (~18–20 ms sim alone) breaks the 16.6 ms budget. Cubic Spline at $2.4s$ (~12 ms sim) is borderline at 50K and needs care against pairing. Decoupling position projection (no $\Delta x/\Delta t$ velocity kick) from a warm-started velocity divergence solve fixes DFSPH's rest boiling. |
| **4** | **Hybrid coarse-grid Poisson preconditioner inside SPH/PBF** ($32\times 16\times 16$ grid + 1–2 local PBF iters) | $\tau \approx 8\text{--}14\text{ s}$ (still limited by local PBF caging) | **~3–4 ms / ~7–10 ms** | Fixes global Jacobi convergence, but doesn't remove local $h=2.1s$ kernel caging; once you write P2G/Poisson/G2P in WGSL, full APIC/FLIP (Rank 1) is simpler, cleaner, and faster. |
| **5** | **Higher particle resolution alone** (fixed $h = 2.1s$) | Unlikely to fix $T$ if bulk $h/s$ caging dominates; $\tau$ improves slowly | **26–35+ ms at 160K** ($2\times$ depth = $8\times$ particles $\times$ $1.5\text{--}2\times$ substeps/iters) | **Non-viable for real-time 60 fps** and attacks the wrong dimensionless parameter if $h/s = 2.1$ is the root cause. |

---

### 4. How to make poke ripples clearly visible in the render

Inspecting [pbf3d.wgsl:1250-1365](webgpu/shaders/pbf3d.wgsl#L1250-L1365) and [tank3d_render.wgsl:404-417](webgpu/shaders/tank3d_render.wgsl#L404-L417), [831-865](webgpu/shaders/tank3d_render.wgsl#L831-L865), ripples are currently hidden by **three compounding issues** (signal destruction in the heightfield, missing specular/horizontal contrast in the reflection, and weak caustics). Ranked fixes:

1. **Replace `atomicMax` cap splatting with weighted-average (Shepard / MLS) height reconstruction ([pbf3d.wgsl:1252-1278](webgpu/shaders/pbf3d.wgsl#L1252-L1278)) — biggest signal fix (~0.1 ms):**
   - `atomicMax` computes an upper envelope that clips wave troughs and injects ~2.5 mm particle-cap bumps — roughly the entire height of a fingertip poke (`R=4.5 cm, v=0.35 m/s`, [tank3d.js:748](webgpu/tank3d.js#L748)). That forces `blur = 0.6s` (5 cm full filter width), which wipes out the ripples' slope and curvature.
   - Instead, splat **surface particles only** (`bulk < 0.85`) via two fixed-point `atomicAdd`s (`sum(w * y)` and `sum(w)` with a smooth cubic/Gaussian weight `w(r/R)`), then divide `sum_wy / sum_w`. This drops particle-cap noise dramatically so you can reduce `blur` to **`0.25–0.35s`**, preserving 3–5× more ripple slope (`dh/dx`, `dh/dz`) and caustic curvature.
2. **Add an additive 2D wave-equation ripple layer on the existing `160 × 68` `HF` grid (< 0.1 ms, zero coupling risk):**
   - Keep the 3D sim for bulk slosh/splashes/bodies, and run a tiny high-pass 2D wave/capillary-gravity PDE (`160 × 68`, cell ~6 mm) excited by pokes, splashes, and rigid-body waterline motion, added into `HF` before `k_hf_grad` / `k_hf_caustic`. This gives crisp, sub-particle-spacing concentric ripples (`λ = 2–8 cm`) with clean wall reflections even at 20K particles.
3. **Add direct specular + low-elevation horizontal contrast in `EV_SURFACE` ([tank3d_render.wgsl:404-417](webgpu/shaders/tank3d_render.wgsl#L404-L417), [831-865](webgpu/shaders/tank3d_render.wgsl#L831-L865)) — biggest shading fix (negligible cost):**
   - At the default camera (`pitch = 0.2 rad`, `eye.y ≈ 0.49 m` looking at `y ≈ 0.26 m`), camera rays hit the water at ~8° grazing angle (`F ≈ 0.48`), so mirror reflections exit at `+8°` elevation — **completely missing** the overhead light bar (`~79°`), the ceiling panel (`>67°`), and `KEY_DIR` (`48°`, behind the camera).
   - Worse, those reflected rays hit the **vertical** oak slats (`M_WALL`, [tank3d_render.wgsl:489-498](webgpu/shaders/tank3d_render.wgsl#L489-L498)), which have high horizontal contrast ($n_x$) but **almost zero vertical contrast ($n_z$)** — yet front-to-back ripple tilt ($n_z$) is what foreshortening amplifies ~6×!
   - **Fixes:**
     - Add an **analytic area-light specular highlight** from the overhead light bar (`R.bar`, line-segment GGX with tiny roughness $\alpha \approx 0.02\text{--}0.04$) and `KEY_DIR` directly inside the `EV_SURFACE` branch so 3°–8° ripple tilts flash crisp glints even when the delta mirror ray misses the bar.
     - Add **horizontal contrast in the reflected low-elevation band (`d.y ∈ [0.05, 0.45]`)**: a bright room window/transom reflection in `env(d)` or a horizontal shelf / dark-to-bright plaster-to-wood horizon line on `M_WALL` around `y = 0.5–0.9 m`, so small $n_z$ tilts sweep reflections across a sharp bright/dark edge.
     - Raise the default camera `pitch` slightly (`0.20` $\to$ `0.30–0.35 rad`) so the top surface occupies more pixels and reflects closer to the bar/horizon.
4. **Boost caustic readability on the gravel bed ([pbf3d.wgsl:1355-1365](webgpu/shaders/pbf3d.wgsl#L1355-L1365), [tank3d_render.wgsl:584-585](webgpu/shaders/tank3d_render.wgsl#L584-L585)):**
   - Once Shepard averaging or the 2D ripple layer restores clean curvature $\nabla^2 h$, either contrast-shape the Jacobian caustic (and slightly soften high-frequency dark gravel crevices that camouflage 15–30% caustic ripples) or replace the Jacobian with a 1-pass `atomicAdd` refracted-ray splat onto a `160 × 68` floor caustic map (~0.05 ms), which naturally produces sharp bright caustic rings under concentric poke ripples.
5. **Temporal smoothing — use sparingly (only for static particle noise, never heavy EMA):**
   - A ripple at $c \approx 0.3\text{--}0.5\text{ m/s}$ travels **5–8 mm (1 full `HF` cell) per 60 Hz frame**, so plain temporal EMA smears moving ripples away. Only apply temporal smoothing if Shepard averaging still leaves sub-millimeter static shimmer, and gate it to tiny per-frame deltas (or apply it only to the low-slope background normal).
