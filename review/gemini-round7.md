[assistant]
### Bottom Line

Decouple the owner's two exit conditions immediately:
1. **3D fish tank deliverable:** Drive it with **real 3D PBF in WGSL** (25K–50K particles, directly in the browser, zero WebSocket bottleneck). Do not block the fish tank on the learned-optimizer research risk.
2. **Learned model (~$30 5090 budget):** Classical PBF at **0.79 ms (10K)** breaks the speed-and-quality case for a pure primal NeDO GNN on single-phase water. The highest-probability path to a learned model that genuinely behaves like water *and* earns its compute is **Option (b): a learned dual-space ($\lambda$) pressure warm-starter / coarse-pressure accelerator inside PBF/DFSPH**, while spending at most ~$3–4 to close out the Round-6 coarse-Poisson + primal-NeDO hybrid as a research control.

---

### 1. The Learned Approach (Ranked)

**First, be blunt about the arithmetic:** In [webgpu/WEBGPU_LOG.md:309-311](webgpu/WEBGPU_LOG.md#L309-L311), one `W=96` GNN iteration costs **~350 kFLOP/particle** (~2.0 ms/iter in WGSL FP32, ~0.5 ms/iter in PTX at 10K). One Jacobi PBF iteration costs **~300 FLOP/particle** (~0.03 ms/iter in WGSL at 10K)—roughly **1,000× less arithmetic**. Even a 1-iteration `W=96` primal GNN cannot beat 24-iteration WGSL PBF on speed for inviscid water, and as shown in [review/gemini-round6.md:24-49](review/gemini-round6.md#L24-L49), primal $x$-space iterations fight a $\kappa \sim 10^4$ nullspace of divergence-free wave/U-tube modes.

A learned model only earns its keep in two regimes: (i) **amortizing the global elliptic pressure solve** (cutting 24–60 PBF/DFSPH iterations at large $N$ or 1-substep 60 Hz down to 1 slim network call + 2–4 classical passes), or (ii) **stiff multi-material / viscous / elastic-fluid / two-way rigid coupling** where PBF substeps explode.

#### Ranked options (for "a learned model that behaves like water" within ~$30 of 5090 time)

1. **Rank #1 — (b) Learned pressure / $\lambda$ warm-starter (or dual coarse-pressure predictor) inside PBF/DFSPH.**
   - *Design:* Run a **slim** network (`W=32–48`, coarse grid levels `4,16` with obstacle-masked edges) **once per 60 Hz step** (1–2 substeps instead of 4) to predict initial scalar pressures $\lambda^{(0)} \ge 0$ (or a coarse scalar pressure field prolonged via $\Delta x = J^T \lambda$), followed by **2–4 classical PBF/DFSPH cleanup iterations**.
   - *Why it wins within $30:*
     - Every update $\Delta x = J^T \lambda$ is **strictly curl-free** → zero damping of divergence-free waves or U-tube flow.
     - **Exact zero-residual fixed point** when $C_i \le 0$ and $\lambda_i = 0$ → zero still-pool boiling.
     - **Momentum-conserving** by pair symmetry $(\lambda_i + \lambda_j)\nabla W_{ij}$.
     - Self-supervised training loss is trivial and fast: minimize $\|C^+(x_{\text{after}})\|^2$ (plus velocity divergence for DFSPH) through 2 differentiable PBF iterations—no huge primal stiffness Hessian, no multi-step rollout explosion.
     - *Cost & budget:* At `W=32–48` called once/step, inference is ~0.2–0.4 ms at 10K (PTX) / ~0.5–0.8 ms (WGSL), letting a **1-substep 60 Hz** learned-warmstart PBF/DFSPH rival or beat 4-substep classical PBF at 10K–50K where pure local Jacobi PBF starts sagging. Expected training spend: **~$6–10**.

2. **Rank #2 — (c) Learned correction on top of a cheap classical step (e.g., 1-substep × 3-iter PBF or coarse MAC-Poisson + slim learned residual).**
   - *Pros:* Very high chance of passing the water checks within $30 because the classical step handles global pressure transmission.
   - *Caveat:* If the learned residual outputs raw primal $\Delta x$, you **must** keep a strict fixed-point head (`--preconditioned` or `--residual-gate`) or the residual will re-introduce still-pool churn. If you constrain the learned residual to dual pressure $\Delta \lambda$, (c) reduces to (b).

3. **Rank #3 — (a) Keep going with K-iteration primal implicit-Euler + deterministic coarse pressure correction (Round 6 hybrid).**
   - *Downgraded from Round 6* purely because WGSL PBF just hit 0.79 ms at 10K. Scientifically, MAC-grid Poisson warm start + `--k-water 500` + fixed-point head can pass all water checks on `packed_energy`, and is worth **~$3–5** (2–3 runs) to finish the NeDO paper/research story (especially for viscous honey + multi-material oil/water buoyancy, which `pbf.wgsl` does not yet have). But it will not beat PBF on speed for plain water.

4. **Rank #4 — (d) Direct learned surrogate imitating PBF or exact steps (supervised $x^{n+1}$ prediction).**
   - *Reject as an end-to-end solver:* Direct position/velocity imitation suffers classic rollout drift/energy gain (GNS failure mode), loses zero-shot generalization to unseen obstacles/$N$/$\Delta t$, and runs **slower than PBF itself**. The only worthwhile supervised variant is supervising $\lambda^{(0)}$ against converged PBF/DFSPH $\lambda^*$ as a warm-start initializer for **(b)**.

5. **Rank #5 (for learned research) / Rank #1 (for the 3D fish tank) — (e) Drive the tank with PBF.**
   - Do **(e) immediately for the 3D fish tank**, and spend the remaining ~$20–30 of 5090 credit on **(b)** (+ a ~$4 close-out of **(a)**).

---

### 2. Review of `--force-features`

Inspecting the actual implementation in [sim/optimizer.py:206-232](sim/optimizer.py#L206-L232) and [sim/solver.py:144-186](sim/solver.py#L144-L186): **do NOT spend fleet money on it as currently written.** It has one good core idea, three serious design flaws, and a 2–3× training slowdown baked in.

#### What is sound
- **Linearly pooling forces *before* `asinh`** ([sim/optimizer.py:227-230](sim/optimizer.py#L227-L230)): In `level.pool(scaled)`, equal-and-opposite interior pair pressure forces cancel inside each cell, leaving the net boundary pressure traction and net gravitational/inertial imbalance. That is physically well-motivated.
- **Separating force channels and giving wall SDF + normal + dimensionless step move** `(x - step.start) / s` ([sim/solver.py:184](sim/solver.py#L184)—note this is actually CFL displacement in spacings, which is much better than raw m/s velocity).

#### What is harmful (fix before spending GPU hours)
1. **Scaling forces by particle weight `m * g` ([sim/solver.py:222](sim/solver.py#L222), [sim/optimizer.py:224](sim/optimizer.py#L224)) breaks generalization across stiffness $k$, $\Delta t$, and resolution $s$.**
   - The network must output a **displacement** $\Delta x / s$, not a force. For the same 1% compression, $f_{\text{dens}} / (m g) \propto k / (s g)$ shifts by **40×** between `k_water=500` and `stiffness_ratio=3000`, **100×** during the stiffness ramp (`0.01 → 1.0`), and **2.4×** from 1.8K to 10K particles—with no input telling the network what $k$ or $D_i$ is! Two states with identical `asinh(f / mg)` require completely different step sizes.
   - **Fix:** Normalize every force term $g_t$ into **dimensionless displacements in spacings**:
     - Local Newton step per term: $q_t = -g_t / (D_i s)$ (invariant to $m, k, \Delta t, s$, and still absolute: $10^{-4}$ at rest vs $0.1\text{--}1$ in a dam break).
     - Unconstrained inertial step per term: $u_t = -g_t \Delta t^2 / (m_i s)$ (so gravity reads $g \Delta t^2 / s \approx 0.2\text{--}0.5$ independent of $k$, preventing large $D_i$ from crushing hydrostatic/inertial forces into noise).
2. **Still no fixed point at rest & still no global pressure solve.**
   - In [sim/solver.py:216-225](sim/solver.py#L216-L225), `--force-features` is concatenated onto the scale-blind `features()` (`g / rms(g)`) while keeping the multiplicative `log_scale` head ([sim/optimizer.py:364-369](sim/optimizer.py#L364-L369)). Unless paired with `--preconditioned` or `--residual-gate`, zero forces still do not guarantee zero move.
   - Likewise, `CoarseLevel.forward` ([sim/optimizer.py:259-265](sim/optimizer.py#L259-L265)) still does 1–2 hops on an obstacle-blind grid (`Level.build` bleeds through the U-tube wall) with piecewise-constant primal prolongation (volumetric locking). Seeing forces locally does not fix wave death or U-tube freezing.
3. **`soft_clip(compression)` crushes the entire physical operating range.**
   - [sim/solver.py:180](sim/solver.py#L180) applies `10 * tanh(C / 10)`. Physical water sits at $C \in [0.001, 0.05]$, which maps to `0.001..0.05` next to wall distances up to `8.0` and `asinh(f/mg)` up to `5.3`. Use `asinh(C / 0.01)` (plus `(C > 0).float()`).
4. **3× training cost from `force_terms()` + `particle_state()`.**
   - [sim/solver.py:156-160](sim/solver.py#L156-L160) runs **2–3 extra full autograd `packed_energy` passes** per iteration, plus another autograd pass for `obstacle_distance` ([sim/solver.py:173-177](sim/solver.py#L173-L177)) and a redundant `compression()` call ([sim/solver.py:180](sim/solver.py#L180)). That cuts an already launch-bound 6 steps/s down to ~2–3 steps/s.

#### What is missing
- **Per-term Hessian diagonal / local conditioning (YES, essential):** Feed `log10(D_i * dt^2 / m_i)` and the normalized diagonal shares `(D_inertia, D_density, D_walls, D_visc) / D_i`. This tells the network *why* a node is stiff (wall contact vs bulk compression vs free surface) and restores generalization across `k`, `dt`, and `s`.
- **Scalar cell-mean compression $C_i^+$ in coarse cells:** Right now coarse cells receive only vector forces, not scalar density violation.
- **Wall-aware free-surface indicator:** `neighbours / full` ([sim/solver.py:181](sim/solver.py#L181)) reads `< 0.5` at solid walls and `< 0.25` in corners, making wall particles look like free-surface spray. Use `neighbours / full + walls_fill(x, fields)` (or `rho / rho0 + walls_fill`).
- **Edge features? NO full edge MLPs, YES cheap directional gradient aggregation:** Edge MLPs multiply GNN FLOPs by ~25× (breaking real-time). Instead, add a single cheap directional aggregation channel using $\nabla W_{ij} / \rho_0$ (like $J^T \lambda$ or $\sum_j (s_j - s_i) \nabla W_{ij}$) so the network can compute pressure gradients and velocity divergences without edge MLPs.

---

### 3. Training Throughput (Getting 5–10× at 1.8K Particles on RTX 5090s)

**Why you're at ~6 steps/s (down from 48–53 steps/s in Batch 2):**
1. `batch_size = 8` × 1.8K = ~14K nodes uses only **1.3 / 32 GB** and leaves >90% of a 5090's 170 SMs idle between tiny PyTorch launches.
2. Hidden **CUDA↔CPU syncs every iteration**: `torch.unique` ([sim/optimizer.py:87](sim/optimizer.py#L87)), boolean mask `pairs[r2 < h^2]` ([sim/optimizer.py:128](sim/optimizer.py#L128)), `mask.nonzero()` in `build_pairs` ([sim/fluid.py:379](sim/fluid.py#L379)), `NodeFields.build` allocating fresh CPU→GPU tensors every call ([sim/fluid.py:260](sim/fluid.py#L260)), and `(drift > limits).tolist()` ([sim/solver.py:368](sim/solver.py#L368)).
3. `--unroll-step` multiplies per-step work by $K$ (and rebuilds `NodeFields`/`Packed` inside the `for k` loop at [sim/solver.py:310-335](sim/solver.py#L310-L335)), and `force_terms()` triples energy autograd passes.

#### Ranked speedup plan

1. **Rank #1 — Pack 6–8 jobs per 5090 with CUDA MPS (`nvidia-cuda-mps-control -d`) + `OMP_NUM_THREADS=1` (Immediate 3–5× fleet throughput, zero code changes).**
   - At 1.3 GB/job and heavy launch gaps, 6–8 concurrent processes sharing a 5090 under MPS overlap their small kernels directly on the 170 SMs (without MPS, separate processes time-slice serialized queues). Pin `OMP_NUM_THREADS=1` / `torch.set_num_threads(1)` so Python processes don't fight over host CPU cores.

2. **Rank #2 — Increase `batch_size` 8 → 32–64 (`pool_size` 64–128) + BF16 GNN + analytic gradient + sync removal (3–6× single-run speedup).**
   - **Larger packed batch (`batch_size=32–64`):** ~60K–110K nodes (~5–8 GB VRAM) amortizes all Python dispatch and kernel-launch latency across 4–8× more episodes per step (and cuts gradient variance cleanly since `NormalizeSegments` averages per episode; scale LR gently by $\sqrt{B/8}$).
   - **Fused analytic energy + gradient (or single-pass term split):** Replace autograd through `packed_energy` + 8-term `wall_fill` + `force_terms()`'s 3× passes with one analytic gradient function (using the exact Wendland formula you already have in `pbf.wgsl` and `engine/`). Cuts energy+grad time by **3–5×** and avoids building massive autograd graphs over pair lists.
   - **BF16 autocast on the GNN only:** Keep `x`, `packed_energy`, and `gradient` in FP32; wrap `LearnedOptimizer.forward` in `torch.amp.autocast('cuda', dtype=torch.bfloat16)`. Matches your FP16 PTX/WGSL deployment and unlocks Blackwell tensor cores.
   - **Cache GPU `NodeFields` per episode & replace `cdist`:** Concatenate pre-allocated GPU tensors instead of calling `torch.tensor(..., device=device)` 8× per step, and replace $O(N^2)$ `cdist` + `.nonzero()` with a uniform cell-grid neighbor builder.

3. **Rank #3 — `torch.compile(mode="reduce-overhead")` / CUDA Graphs (additional 2–3× single-run speedup, ONLY after making shapes static).**
   - **Do NOT try CUDA graphs or `torch.compile` on the current code directly:** `torch.unique` (`Level.build`), `pairs[r2 < h^2]`, and varying `sum(sizes)` across batches break capture/cause continuous recompilations.
   - **How to make it work:** Pad the packed batch to fixed bucket sizes `(N_max, P_max, C_max)` with a `0/1` pair validity mask instead of filtering `pairs`, and use a fixed dense coarse grid instead of `torch.unique`. Once shapes are static, `torch.compile(mode="reduce-overhead")` captures the forward+backward into CUDA graphs automatically.

**Combined:** MPS packing + `batch_size=32–64` + analytic gradient + BF16 + sync removal easily yields **5–10×** (and **10–20×** fleet throughput) without fighting CUDA graph capture bugs on day 1.

---

### 4. The 3D Fish Tank in Real Time

#### Architecture recommendation (Ranked)
1. **Rank #1 — Real 3D PBF directly in WGSL (WebGPU) at 25K–50K particles.**
   - **Why reject coupled 2D slices:** [DEVLOG.md:750-755](DEVLOG.md#L750-L755) already proved coupled 2D slices introduce 1.5–1.8× ring anisotropy and energy-injection instability. A 10 cm extruded thin slab ([viewer3d/main.js:81](viewer3d/main.js#L81)) always reads as an ant-farm / physics demo, not a fish tank.
   - **Feasibility & budget math:** A real tank (`1.2 m × 0.55 m × 0.55 m`, filled to `0.40 m` depth = `0.264 m³`) at **35K–50K particles** has spacing $s \approx 17\text{--}20\text{ mm}$ (~65 × 22 × 30 particles). Use 3D Wendland C2 with **`h = 2.0–2.1 s`** (~33–40 neighbors/particle; do *not* use `2.6 s` in 3D, which jumps to ~74 neighbors and overflows `maxn=64`). With 2–3 substeps × 4–5 iterations, WGSL 3D PBF runs in **~1.5–3.0 ms/frame** on the RTX Spark N1X—entirely on-GPU inside the browser with **zero WebSocket transfer** (`THREE.WebGPURenderer` renders straight from the compute storage buffer).
   - Porting [webgpu/shaders/pbf.wgsl](webgpu/shaders/pbf.wgsl) from `vec2f` to `vec3f` (3D cell grid, 27-cell scan, 3D Wendland C2 $W(q)=\frac{21}{2\pi h^3}(1-q)^4(1+4q)$, 3D box/sphere rigid-body buoyancy coupler) is ~1–2 days of clean work.
2. **Rank #2 — 3D PBF (35K) + narrow-range bilateral SSFR + procedural micro-ripple normal layer** (or **3D APIC/FLIP** at `96×48×48` + 100K particles if you want razor-thin sheets/splashes). Even at 50K particles, raw spherical splats look slightly blobby on calm surfaces; adding **Truong & Yuksel (2018) narrow-range depth filtering** + anisotropic splatting (or a lightweight surface mesh / SSFR) turns 35K–50K particles into seamless liquid.

#### What makes a glass fish tank read as real — Visual Verification Checklist
Verify each of these visually (at rest, during slosh/waves, and after dropping sinking + floating objects):

| Visual cue | What sells "real fish tank" (vs. CGI gel/demo) | Concrete verification check |
|---|---|---|
| **1. Glass-water contact & meniscus** | Underwater glass nearly vanishes (IOR 1.5 vs 1.33), while the waterline forms a crisp, bright concave meniscus band glued to all 4 panes. | Orbit around the waterline: zero air gap between fluid and glass; crisp bright meniscus ring; viewing the surface *from below* shows silvered **Total Internal Reflection** ($>48.6^\circ$). |
| **2. Calm flat surface & settling time** | No cottage-cheese bumps, no simmering jitter; sloshing persists ~3–6 s and settles mirror-flat by ~10 s. | Leave undisturbed for 10 s: reflections of the overhead aquarium light on the top surface become razor-sharp and motionless (no crawling specular noise). |
| **3. Crystal clarity + Snell refraction** | Clean aquarium water is nearly clear over 50 cm (subtle cool-green Beer-Lambert tint only at depth), **not** opaque teal slime. | Submerged rocks, gravel bed, and tank back corners visibly **kink/offset at the waterline** and distort smoothly under passing waves. |
| **4. Dynamic floor caustics** | Overhead light refracted through wave curvature casts dancing bright caustic webs onto the tank floor and submerged rocks. | Poke the surface: concentric caustic rings travel across the gravel floor in lockstep with the surface wave, then fade back to even light at rest. |
| **5. 3D isotropic ripples & wall reflections** | Drop a stone off-center → circular 3D waves expand isotropically, reflect off all 4 glass walls, and interfere cleanly. | Top-down view of a central poke shows circular (not square/cross-hatched) wave rings reflecting cleanly off all 4 walls. |
| **6. Energy-gated splash, droplets & foam** | Foam appears *only* on high-curvature breaking crests/impacts and decays in ~0.5–1.5 s; airborne droplets stay small and crisp. | Hard splash creates transient white foam and tiny droplets; 5 s later foam is 100% gone (never static white noise on calm water). |
| **7. Two-way buoyant objects** | Sinking stone drops with drag/wake and rests on the bottom; floating wood/ball bobs, tilts with wave slope, and settles without jittering. | Drop stone + floating crate together: crate displaces water on impact, generates rings, bobs realistically, and stays calm once water settles. |
| **8. Aquarium framing & lighting** | Thin green-edged glass panes, subtle corner silicone seams, overhead light bar, grounded gravel/substrate bed instead of a floating studio void. | Tank reads immediately as a physical tabletop glass aquarium in a 1-second glance. |

---

### 5. Is the PBF Comparison Fair? (Audit of `pbf.wgsl` and `PBFEngine`)

**Verdict: Mostly fair on wall-time vs. visual quality, but NOT an apples-to-apples physics comparison—and `pbf.wgsl` has four concrete flaws that will bite at 10K+ or under moving/complex boundaries.**

#### What flatters PBF in the current table
1. **4× finer timestep (`4 substeps = 240 Hz`, 24 iterations/frame) vs. learned 60 Hz (`K=5+J1`):**
   - [webgpu/fluid.js:472, 551](webgpu/fluid.js#L472) steps at $\Delta t = 1/240\text{ s}$ with 4 neighbor rebuilds and 24 constraint sweeps per frame. That increases PBF's effective gravity stiffness by **16×** (`1/dt^2`) and shrinks impact displacements 4×. Totally fair in wall-clock terms (since 4×6 PBF is *still* 5–15× faster than WGSL learned K5!), but it means PBF isn't doing a single 60 Hz solve.
2. **XSPH damping (`xsph = 0.02`, [webgpu/shaders/pbf.wgsl:439](webgpu/shaders/pbf.wgsl#L439)) runs 4×/frame while learned scenes ran inviscid (`viscosity = 0`):**
   - In the interior lattice ($W(0)/\rho_0 \approx 0.33$), each substep damps relative neighbor velocity by $0.02 \times 0.67 \approx 1.34\%$. Over 240 substeps/s, that is an effective high-frequency velocity damping rate of **$\gamma \approx 3.2\text{ s}^{-1}$**! That actively scrubs post-impact jitter and helps PBF hit $\le 0.002\text{ m/s}$ while the learned benchmark had zero viscosity.
   - *Fairness test:* Run `pbf.wgsl` with `xsph = 0` (and test learned with matched `viscosity ≈ 2.0`).
3. **Unconditional `s_corr` artificial pressure ([webgpu/shaders/pbf.wgsl:367-370](webgpu/shaders/pbf.wgsl#L367-L370)) adds non-conservative repulsion everywhere:**
   - Because `scorr < 0` and `grad_w` points toward `j`, `scorr * grad_w` pushes every neighbor pair apart—**even when `li == lj == 0`** (free-surface particles with $C_i \le 0$). At `r = 1.0 s`, `ratio^4 ≈ 0.059`, adding a permanent effective repulsion equivalent to $C \approx +0.006$ on every neighbor pair. [webgpu/WEBGPU_LOG.md:673](webgpu/WEBGPU_LOG.md#L673) already shows turning `s_corr` off raises still-pool jitter **16×** (`0.003 → 0.049 m/s`). That's standard Macklin–Müller PBF (fair as a game solver), but it is an ad-hoc regularizer not present in `packed_energy`.
4. **~50× softer effective compressibility than the learned benchmark:**
   - PBF accepts **0.9–1.8% compression** (1.8K–5K), whereas the learned model was solving `stiffness_ratio = 3000` ($0.028\%$ compression at 1.8K—50× stiffer!). Also note the timing column compares WGSL PBF (`0.59–0.79 ms`) against **WGSL FP32** learned (`4.4–11.7 ms`), not PTX learned (`0.95–3.06 ms`), though WGSL PBF still wins against PTX.

#### Concrete bugs in `pbf.wgsl` that will break at 10K+ or under moving boundaries
1. **Zero search margin in `k_neighbours` ([webgpu/shaders/pbf.wgsl:300, 309](webgpu/shaders/pbf.wgsl#L300-L309)):**
   - `k_neighbours` builds the ELL list *once per substep* at `S_P0` with strict cutoff `r^2 < h^2` (**zero margin**), then `k_delta` runs 6 iterations moving particles up to `0.5 s` *each* (up to `3 s > h`) without refreshing neighbors! Under fast impacts or moving paddles, newly colliding pairs at `r = 1.05 h` are completely invisible to each other for the entire substep, causing transient interpenetration and clumping.
2. **Silent `maxn = 64` neighbor truncation ([webgpu/shaders/pbf.wgsl:309](webgpu/shaders/pbf.wgsl#L309), [webgpu/fluid.js:517](webgpu/fluid.js#L517)):**
   - If a high-speed splash exceeds `height`, `cell_of()` ([pbf.wgsl:162](webgpu/shaders/pbf.wgsl#L162)) clamps all high particles into the top cell row; once >64 particles occupy a 3×3 neighborhood (or under 2.5× impact compression at 10K+, or **immediately on frame 0 in 3D** where $h=2.6s$ has ~74 neighbors!), `cnt < maxn` silently drops neighbors asymmetrically (`i` sees `j` without `j` seeing `i`), breaking momentum conservation and injecting explosive impulses.
   - *Clean fix for both (1) and (2):* In 2D and 3D PBF, drop the ELL neighbor list (`I[nb]`) entirely and scan the sorted 3×3 (or 3×3×3) cell ranges directly inside `k_lambda` and `k_delta` (or add margin + bump `maxn`). Scanning sorted cells directly has zero truncation, zero memory for `nb`, and fresher neighbor visibility.
3. **Compression scales badly with $N$ (`4 × 6` iterations is NOT resolution-independent):**
   - Compression already doubled from **0.9% at 1.8K to 1.8% at 5K** ([webgpu/WEBGPU_LOG.md:683](webgpu/WEBGPU_LOG.md#L683)) because Jacobi PBF without warm-starting or a coarse grid has fixed reach in particle spacings while tank depth grows as $\sqrt{N}$ (2D) or $N^{1/3}$ (3D). At 20K–50K particles, fixed `4 × 6` PBF will visibly sag (4–8%+) and turn spongy unless you add **$\lambda$ warm-starting** (or DFSPH divergence projection / more substeps).
4. **Moving-boundary & multi-obstacle projection defects ([webgpu/shaders/pbf.wgsl:127-137, 190, 430-439](webgpu/shaders/pbf.wgsl#L127-L137)):**
   - **Wall-obstacle pinch:** `project()` pushes particles out of obstacles first (line 134), then clamps to the tank box (line 136). A particle pinched between a moving paddle/rigid body and the tank floor/wall gets pushed *back inside* the obstacle, causing density spikes.
   - **Single-pass obstacle loop:** At concave corners where two obstacles meet (hopper, sluice, weir), pushing out of obstacle 0 can push into obstacle 1.
   - **No solid-velocity coupling in XSPH or tunneling check:** Moving obstacles impart velocity purely by geometric snap `(p_proj - x)/dt`—fast/thin obstacles can tunnel through particles, and `k_viscous` ignores boundary velocity (no wall shear/friction).
   - **Minor:** `F[EX_TIME] += dt` ([pbf.wgsl:190](webgpu/shaders/pbf.wgsl#L190)) accumulates `f32` rounding drift over long sessions; store a `u32` substep counter instead.
