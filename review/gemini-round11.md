[assistant]
Direct, ranked review of [lambda-init-design.md](review/lambda-init-design.md), [lam_pbf.py](sim/lam_pbf.py), [lam_train.py](sim/lam_train.py), [tables.md](results/lambda_init/tables.md), and [DEVLOG.md](DEVLOG.md#L1380-L1584).

---

### 1. Design Flaws That Would Waste the Fleet Run & Pointwise vs. Coarse Grid

#### Ranked flaws to fix before any fleet spend

1. **Broken $N$-scaling kills zero-shot $2\times N$ by construction.**  
   In hydrostatic equilibrium, $\Delta x \approx -\nabla \Lambda = g\Delta t^2$, so the exact multiplier is $\Lambda^*(y) \sim -g\Delta t^2 (H - y)$ in physical units ($\text{m}^2$) — **independent of spacing $s$**. Therefore $\Lambda^*/s^2 \propto N$ (roughly $5.5\times$ larger at 10K than 1.8K, and $2\times$ larger at 10K than 5K). In [lam_train.py](sim/lam_train.py#L172-L173) and [lam_pbf.py](sim/lam_pbf.py#L323), `out_scale` is frozen in $\Lambda/s^2$ units and multiplied by `s**2`, so the network's maximum physical update `4 * out_scale * s**2` **shrinks by $2\times$ at $2\times N$** while the required $\Lambda^*$ stays constant. `asinh(lam_prev / s^2 / 0.01)` and complementarity `(-lam)/s^2` also drift linearly with $N$.  
   - *Fix:* Use a scale-invariant multiplicative + local-Jacobi parameterization:
     $$\Lambda^{(0)}_i = \min\!\Big(0,\; (\gamma + \Delta\gamma_\theta)\Lambda_{\text{prev}, i} + \mu_\theta(\overline{\Lambda}_{\text{prev}, i} - \Lambda_{\text{prev}, i}) + \alpha_\theta \lambda_{\text{Jac}, i}\Big)$$
     Both $\Lambda_{\text{prev}}$ and $\lambda_{\text{Jac}}$ already carry exact $\text{m}^2$ units. Normalize $\Lambda_{\text{prev}}$ in features by $g\Delta t^2 s$ (depth in layers) or $|\lambda_{\text{Jac}}|$.

2. **`smooth(cfeat)` and `smooth(rfeat)` cannot run in one `k_lambda` pass.**  
   [lambda-init-design.md](review/lambda-init-design.md#L27-L31) claims all 14 features come from one fused `k_lambda` pass with no extra buffers, but [lam_pbf.py](sim/lam_pbf.py#L393-L395) reads `cfeat[nb]` and `rfeat[nb]`, which do not exist until `k_lambda` finishes for every particle. Porting those two features requires a **second neighbour-gather dispatch + global buffers for $C$ and $\dot{C}$**, erasing much of the 25% speed margin.  
   - *Fix:* Drop `smooth(cfeat)` and `smooth(rfeat)`. Keep only `smooth(lfeat)` (and `lfeat - smooth(lfeat)`), since `lam_prev` is known before `k_lambda`.

3. **Control 3 has not been measured at 5K or 10K yet.**  
   You are sizing the fleet against cold `4×6` at 10K and cold `4×4` at 5K ([PBF_AUDIT.md](webgpu/PBF_AUDIT.md#L231-L299)), without knowing whether deterministic `ws0.5` (or a 5-line bulk/projected warm start) already passes at `4×2` (5K) or `4×3`/`4×4` (10K). Measure Control 3 at 5K/10K first.

4. **Biased teacher velocity in `lam_train.py`.**  
   In [lam_train.py](sim/lam_train.py#L68) and [lam_train.py](sim/lam_train.py#L111-L114), bank states come from `ws0.5 + 4×2` (pool bulk $C = +0.85\%$, mean height 124.9 mm in [tables.md](results/lambda_init/tables.md#L80)), while `v_teacher` runs `4×8` (equilibrium bulk $C \approx 0.35\%$, height ~125.6 mm). Over 1 frame, `4×8` decompresses the pool upward by ~0.7 mm $\approx$ **42 mm/s** — directly teaching the network to over-pressure calm water.

5. **Implementation traps that will crash or corrupt fleet runs:**
   - `MAXN = 48` ([lam_pbf.py](sim/lam_pbf.py#L39), [L280-L281](sim/lam_pbf.py#L280-L281)): clean `4×6` at 10K already hits 42 neighbours ([PBF_AUDIT.md](webgpu/PBF_AUDIT.md#L44)); any noisy/under-iterated 10K rollout check will raise `RuntimeError`. Raise to 64 (and note `lam_pbf.py` still uses zero-skin lists vs the audited `skin 0.5` default).
   - **Spray-mask bug** ([lam_pbf.py](sim/lam_pbf.py#L323)): `feats["mask"]` only multiplies `resid`, not `base = gamma * lam_prev`. Spray particles (`count < 4`) keep stale warm-start pressure and the network is blocked from zeroing it. Mask `lam0` itself.
   - **Batch size 1** ([lam_train.py](sim/lam_train.py#L190-L197)): 10× scene-loss variance + grad clip at 1.0 biases updates toward violent scenes over calm pools. Accumulate 1 state per scene (batch = 7) per step.

#### Pointwise MLP vs. coarse grid — and the cheap (<10 min) test

Decompose the residual into two terms:
$$\Lambda^* - \gamma\Lambda_{\text{prev}} = \underbrace{(1 - \gamma)\Lambda_{\text{prev}}}_{\text{quasi-static hydrostatic}} + \underbrace{(\Lambda^* - \Lambda_{\text{prev}})}_{\text{single-substep transient } \Delta\Lambda^*}$$
- **Quasi-static part:** Long-wavelength in space, *but already stored in $\Lambda_{\text{prev}}$*. A pointwise MLP with multiplicative $\gamma + \Delta\gamma_\theta$ can recover it without a coarse grid (raising $\gamma \to 0.9+$ in quiet bulk while dropping $\gamma \to 0$ in unloading/surface regions — fixing the exact reason constant $\gamma \ge 0.65$ heats the pool).
- **Transient part $\Delta\Lambda^*$:** Elliptic and long-wavelength during sudden impacts (dam wall hit, U-tube release, fast paddle). A 1-hop pointwise MLP cannot propagate a new column-wide pressure jump in one substep.

**Cheap measurement before training (zero ML spend):**
1. Take ~50 converged (`4×16`) snapshots across pool, U-tube, wave tank, dam break, and pipe at **5K and 10K**. On each, compute converged $\Lambda^*$ (32 classical iterations from `x*(0)`).
2. Compute the variance split: $\|\Delta\Lambda^*\|^2 / \|\Lambda^* - 0.5\Lambda_{\text{prev}}\|^2$, and fit a fast supervised ridge/pointwise-MLP oracle using only the 12 single-pass features to predict $\Lambda^*$.
3. Project the remaining error $e = \Lambda^* - \hat{\Lambda}_{\text{pw}}$ onto a $2h$ (and $4h$) grid and measure low-frequency energy fraction $\|P_{2h} e\|^2 / \|e\|^2$.
4. **Decisive oracle-polish check:** Run 1–2 polish iterations at 5K/10K initialized with exact $\Lambda^*$, $\hat{\Lambda}_{\text{pw}}$, and $P_{2h}(\Lambda^*)$. If $\hat{\Lambda}_{\text{pw}}$ already passes pool/wave/U-tube at 10K, skip the coarse grid (whose 4+ dispatches will eat a large fraction of the 0.4 ms 2D budget); if only $\Lambda^*$ or $P_{2h}(\Lambda^*)$ passes, the coarse grid is mandatory.

---

### 2. Why the Smoke Test Failed Closed Loop (75 mm/s) & Ranked Training Fixes

**Root cause:** Classical PBF polish is compression-only ($\lambda_k \le 0$). It repairs under-pressure ($C > 0$), **but cannot undo over-pressure** ($\Lambda^{(0)}$ too negative $\implies C < 0$). Any slight over-prediction injects an uncompensated velocity kick AND persists in `lam_acc` $\to$ `lam_prev` ([lam_pbf.py](sim/lam_pbf.py#L328-L356)). Look at [tables.md](results/lambda_init/tables.md#L48) vs [L83](results/lambda_init/tables.md#L83): `v2 learned + 4×1` (**75 mm/s**, bulk $C = -0.65\%$) is reproducing the exact same over-pressure heating mode as `4×2 ws0.8` (**72.9 mm/s**, bulk $C = -0.12\%$). On a 1-frame off-policy eval, slight over-pressure crushes $C^+$ while barely registering as heating.

#### Ranked training changes

1. **Multi-frame unroll + live on-policy replay pool (DAgger) — #1 (must have both).**  
   Replace the static `ws0.5 + 4×2` bank with a rolling pool of trajectories stepped by the current network (resetting episodes on divergence or after $T$ frames), and unroll **2–4 frames (8–16 substeps)** with gradients flowing through `lam_acc` and `v`. This exposes the `lam_acc` positive-feedback heating loop directly without paying for separate periodic DAgger rebuilds.
2. **Replace the biased `4×8` velocity teacher with an asymmetric converged-$\Lambda^*$ anchor.**  
   Drop `v_teacher` from off-policy `4×2` states (which injects the ~42 mm/s upward decompression bias). Instead, compute converged $\Lambda^*$ on a subset of states and use an **asymmetric penalty** that weights over-pressure ($\Lambda^{(0)} < \Lambda^*$) **$3\text{–}5\times$ harder** than under-pressure, matching PBF's one-sided polish asymmetry. If you keep a velocity term at all, compute it only from converged-trajectory states (or penalize $\|v_{\text{end}}\|^2$ directly on still-pool episodes).
3. **Fix the complementarity & divergence loss (interior-gated, two-sided, quadratic).**  
   Current `(-lam)/s^2 * (-c)` ([lam_train.py](sim/lam_train.py#L104-L105)) fires heavily on free-surface particles (where $C < 0$ is physical) while being linear and too weak in the bulk (letting $-0.65\%$ inflation slip through); meanwhile `div_end` is one-sided (`clamp_min(0)`), ignoring expansive kicks.  
   - *Fix:* Split by support `bulk = (wsum / interior_shape > 0.85) | (fill > 0)`. On `bulk`, use **two-sided quadratic** $C_{\text{end}}^2$ (with $2\text{–}4\times$ weight on $C_{\text{end}} < 0$ when $\Lambda_{\text{end}} < 0$) and **two-sided** $(\Delta t \dot{C}_{\text{end}})^2$. On `~bulk` (surface/spray), penalize $(\Lambda^{(0)} / (g\Delta t^2 s))^2$ directly so the net learns to release pressure to 0 at free surfaces.
4. **Multiplicative output head + balanced multi-scene mini-batches (`B = 7`).**  
   Lets the net learn calm-pool $\gamma \approx 0.9$ without saturating or getting drowned out by dam-break gradients.

---

### 3. Target Cost (`4×2` vs `4×3`), Decision $N$, and First Fleet Batch (≤ 6 Runs)

#### Cost/gate math ([PBF_AUDIT.md](webgpu/PBF_AUDIT.md#L231-L299))
- **1.8K:** Unusable (4×2 passes at 0.39 ms; 4×1 is 0.33 ms $\implies \le 15\%$ ceiling).
- **5K:** Cold pass is `4×4` (0.72 ms; 25% gate $\le 0.54\text{ ms}$). `4×2` is 0.46 ms (-36%), while `4×3` (~0.59 ms) misses 25% even before MLP overhead. **Risk:** if `ws0.5 + 4×2` passes at 5K, Control 3 already closes the gap.
- **10K (primary decision $N$):** Only cold `4×6` passes (**1.64 ms**; 25% gate **$\le 1.23\text{ ms}$**). `4×4` is 0.98 ms, `4×2` is 0.79 ms, so **`learned + 4×2` ($\approx$ `4×3` cost, ~0.95–1.05 ms with MLP)** clears 25% against cold `4×6` by ~35–42% **and** gets 2 classical polish + `s_corr` passes (far more viable than `polish=1`, which couldn't stabilize 1.8K).
- **Train at $N \in [2.5\text{K}, 5\text{K}]$, gate at 5K and zero-shot 10K**, targeting **`learned + 4×2` (`polish=2`, $\approx$ `4×3` cost)** as primary, with 1 aggressive `polish=1` (`≈ 4×2`) probe in case `ws0.5 + 4×4` passes at 10K and pushes the Control 3 bar down to ~1.05 ms.

#### Mandatory Step 0 (free/laptop, before queueing anything)
1. Run `lam_pbf.py controls` at **5K and 10K** (adding U-tube) for `ws0.3 / 0.5 / 0.65 / 0.8` × `{4×2, 4×3, 4×4}` **plus** a 5-line classical bulk-gated/projected warm start ($\gamma = 0.8$ in bulk, $0$ on surface/expanding).
2. Run the 10-minute residual spectrum + oracle-polish test from §1.

#### Concrete First Fleet Batch (6 runs, only if Step 0 leaves ≥ 25% headroom over Control 3)
Common setup for all 6: 12 single-pass features, multiplicative+Jacobi head with full spray mask, `MAXN=64`, live on-policy replay pool, 3-frame unroll (`unroll=12`), interior-gated two-sided $C$/$\dot{C}$ + asymmetric $\Lambda^*$ anchor, `B=7` (1/scene), $N \in [2.5\text{K}, 5\text{K}]$, closed-loop rollout check at **5K and 10K** on pool + wave tank + U-tube + dam break:

| # | Run name | Config | What it decides |
|---|---|---|---|
| 1 | `lam-pw-p2-s1` | Pointwise w24, `polish=2`, `gamma=0.5`, seed 11 | Primary candidate (`≈ 4×3` cost vs 10K `4×6`) |
| 2 | `lam-pw-p2-s2` | Same as #1, seed 22 | Seed stability / chaos check |
| 3 | `lam-pw-p2-g03` | Pointwise w24, `polish=2`, `gamma=0.3`, seed 11 | Cooler warm-start anchor vs still-pool heating |
| 4 | `lam-pw-p1-s1` | Pointwise w24, `polish=1`, `gamma=0.5`, seed 11 | Aggressive `≈ 4×2` cost (needed if Control 3 passes at `4×4` 10K or for 5K gate) |
| 5 | `lam-pw-p2-phys` | Same as #1, **no** $\Lambda^*$ anchor (pure physics + KE loss) | Whether $\Lambda^*$ supervision helps or constrains closed-loop stability |
| 6 | `lam-cg2h-p2-s1` *(conditional)* | $2h$ obstacle-aware coarse grid + pointwise, `polish=2`, `gamma=0.5`, seed 11 | **Only run if Step 0 shows >40–50% low-freq residual error;** otherwise replace with `lam-pw-p1-s2` |

---

### 4. Strategic Verdict: Learned-λ vs. 3D Tank (FLIP/APIC)

**Be direct: do NOT invest heavy engineering or a multi-batch fleet campaign in 2D learned-λ. Redirect the main budget to the 3D FLIP/APIC tank.**

Four concrete reasons:
1. **3D PBF is a dead end for the tank's physics target, and learned-λ cannot save it.** [DEVLOG.md](DEVLOG.md#L1495-L1556) established that 3D PBF's $\tau \approx 5.2\text{–}5.7\text{ s}$ and 7% short period come from **crystalline glassy shear stiffness** ($G_{\text{eff}} \approx 40\text{–}100\text{ Pa}$) — even converged 12-iteration solves only reach $\tau = 4.5\text{ s}$ ([DEVLOG.md](DEVLOG.md#L1395)). A faster PBF pressure guess solves the wrong problem for 3D, and once 3D moves to **MAC-grid FLIP/APIC**, the pressure solve is a grid Poisson system, not particle $\Lambda$.
2. **Classical warm start likely already captures most of the 2D PBF win.** At 1.8K, a 1-line `ws0.5` jumped `4×2` to `4×4` quality ([tables.md](results/lambda_init/tables.md#L41-L46)). A 5-line classical bulk-gated / projected warm start hasn't even been benchmarked at 5K/10K yet — it may already deliver 30–40% speedup with zero ML, zero training, and zero risk of out-of-distribution boiling.
3. **Tiny absolute return in 2D.** Even a total win at 10K saves ~0.5–0.7 ms on a 2D solver that already runs at 1.64 ms (comfortably inside the 4 ms budget), at the cost of 2–4 days porting new kernels to CUDA and WGSL.
4. **Do not get distracted by `ffC-full-nbhd` either.** At `k = 500`, `0.041 m/s` pool agitation with 0.50 wave transmission (fails 0.60 gate), 28% slow U-tube (1.18 vs 0.92 s), and unreported compression ([DEVLOG.md](DEVLOG.md#L1450-L1465)) looks like soft-$k$ over-damping until the matched `ffA-plain` control and visual clips prove otherwise.

**Recommended allocation:**
- **1 hour (no fleet spend):** Run Step 0 (`controls` at 5K/10K with deterministic `ws` + bulk-gated/projected warm start). Bank any free classical speedup in 2D PBF.
- **Only run the $3–5 6-run learned-λ batch** if Step 0 leaves ≥ 25% headroom over the best classical warm start *and* you specifically want a clean 2D learned-preconditioner result for the paper.
- **Put engineering and remaining compute behind 3D MAC-grid FLIP/APIC (`tank3d_flip.*`):** get classical FLIP/APIC + geometric multigrid/PCG hitting $\tau \ge 15\text{ s}$ and $T \approx 1.39\text{ s}$ in 1.5–3 ms at 50K first, and only spend ML budget in 3D if profiling reveals a real bottleneck that classical multigrid cannot solve.
