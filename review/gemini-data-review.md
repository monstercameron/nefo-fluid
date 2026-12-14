[assistant]
### 1. What Looks Wrong, Suspicious, or Under-Measured

- **You are optimizing blind without a valid reference.** Judging 14.5% spray against a “~0.2%” baseline that literally never moved (`t = 0`) invalidates the scoreboard. A real dam break splashes (your visually realistic 200 Hz run had 6.8% spray), so you do not yet know whether true 60 Hz spray is 3% or 12%.
- **4.3% peak compression is almost certainly a $t=0$ artifact.** Every run—even 200 Hz—hits ~4.3%. A 5% position jitter on a lattice immediately produces $\sim 4\text{--}5\%$ local over-density before step 1. Taking `max` over the full rollout masks runtime compression. Report post-burn-in ($t > 0.1\text{ s}$) peak, p99, and mean compression.
- **Mean height conflates opposite failures.** Starting at 0.40 m, `v6-curriculum` and `v7-scale` both finish at 0.31 m (vs. 0.18 m for `v7-60hz-3lvl`). High mean height means *either* the column barely collapsed *or* sprayed particles are flying high. Report the theoretical hydrostatic rest height alongside median/p90 height, center-of-mass $x$, and bulk-vs-airborne kinetic energy.
- **No optimization metrics in an optimizer paper.** The table omits per-step energy ratio $E(x_K)/E(x^*)$, final gradient norm, and fraction of updates saturating the `0.5`-spacing `tanh` clamp. Without these, you cannot separate solver error from energy-model defects.
- **Confounded comparisons and weak eval.** Every row changes multiple variables simultaneously (`v7-60hz-3lvl` mixes scratch + 3 levels + 30k steps + 8K particles). Evaluating one scene, one seed, and 1.8K particles (when your game target is 10K) is too narrow; front arrival time is also missing from the table.
- **Train/inference mismatch.** Computing loss on the *unclamped* move while rolling out *clamped* (`0.5`-spacing `tanh`) moves lets training exploit large steps that saturate at inference.

---

### 2. Reference Red Flag: Energy vs. Solver (and a Cheap Reference)

The unconverged L-BFGS trajectory (**5 spacings/step by step 5**, $E$ jumping $3343 \to 20475$) is a major red flag—likely **both** solver failure and formulation trouble at 60 Hz:

1. **Check for accidental stiffness double-scaling.** In implicit Euler, inertia already scales as $1/\Delta t^2$, so stiffness-to-inertia conditioning already worsens by $(200/60)^2 = \mathbf{11.1\times}$ at 60 Hz. Verify `stiffness_ratio * (dt/dt0)^2` is inside a $\Delta t^2$-scaled objective and not multiplying physical $k$ on top of $1/\Delta t^2$ inertia.
2. **Neighbor-list tunneling.** Moving 5 spacings exceeds the entire kernel radius ($h = 2.6$). If neighbor lists are frozen during a step, particles tunnel into non-neighbors and trigger massive density spikes on the next rebuild ($E = 20475 \to$ ballistic spray).
3. **Unconverged residual $\to$ velocity explosion.** Stopping with residual $E = 24\text{--}69$ and computing $v^{n+1} = (x^{n+1}-x^n)/\Delta t$ turns solver error into launch velocity, and a one-sided penalty has zero restoring force once particles leave the surface.

**Cheap trustworthy 60 Hz reference:**
- **Matrix-free Newton-CG** (Hessian-vector products + Levenberg-Marquardt damping + Armijo line search) with **outer neighbor rebuilds** whenever max displacement $> 0.5$ spacing. Pressure projection is an elliptic Poisson problem; diagonal-preconditioned L-BFGS misses off-diagonal coupling, whereas CG resolves global pressure in $O(\sqrt{\kappa})$.
- **Two cross-checks:** (a) **4× substepped (240 Hz)** exact solve with identical physics (separates 60 Hz implicit-Euler artifacts from solver failure), and (b) a **DFSPH or PBF** 60 Hz baseline for physical ground truth (rest height, front arrival, realistic spray).

---

### 3. Scratch vs. Fine-Tune and 3-Level vs. 2-Level

Be skeptical first: **your data does not yet prove either claim**, because `v7-60hz-3lvl` changed 4 factors at once. If controlled ablations confirm both:

- **Why scratch beats 200 Hz fine-tuning:** At 60 Hz, gradients are $\sim 10\times$ larger, optimal step scales shift, and global pressure propagation dominates over local adjustments. Fine-tuning fights entrenched step-size/history statistics and an out-of-distribution replay pool.
- **Why 3 levels `(4,16,64)` beats 2 levels `(4,16)`:** Incompressibility is a global elliptic PDE. One coarse round at ratio 16 has too narrow a receptive field for $K=3\text{--}5$ to transmit pressure across the column—which also explains why 8K `v7-scale` collapsed to 49.6% spray at $K=3$.

**Confirmation test:** A clean $2\times 2$ (`scratch` vs. `fine-tune` $\times$ `2-lvl` vs. `3-lvl`) at fixed 8K particles, 30k steps, and budgets, evaluating **single-step energy reduction** on a fixed 60 Hz state bank (decoupling solver accuracy from rollout drift) plus receptive-field scaling across 1.8K–10K particles.

---

### 4. Ranking Fixes for 14.5% Spray at $K=5$

*(Gate everything on the Newton-CG reference first: if the exact 60 Hz energy sprays $>10\%$, fix the energy before tuning the optimizer.)*

1. **Align train and inference + rebuild neighbors mid-step:** Evaluate loss on the *actual clamped* step (or relax the 0.5-spacing cap if 60 Hz needs $>0.5$ spacing/iter) and test one neighbor rebuild mid-iteration ($k=2$).
2. **Hybrid cheap classical finish (1–2 PBF/Jacobi density sweeps):** Highest ROI for games. GNNs excel at global low-frequency pressure but leave high-frequency local residuals that eject surface particles. 1–2 matrix-free PBF sweeps cost ~0.1–0.2 ms at 10K and directly damp residual compression. Test at inference first (free!), then train end-to-end.
3. **Reallocate FLOPs from fine to coarse + higher $K$:** Fine blocks eat 70% of runtime. Shrinking fine width (48–64) lets you afford 3–4 coarse levels or 2 coarse rounds—or $K=6\text{--}8$—inside the same 2.5 ms budget.
4. **Anytime loss + preconditioned gradient-norm penalty:** Supervise *every* iterate $k \in \{1..K\}$ rather than training at higher $K$ than inference, and add a residual force penalty to target the stray particles energy alone underweights.
5. **Energy tweak (mild XSPH / weak cohesion):** Last resort—only if the *exact* 60 Hz solve sprays unrealistically. Don't hide solver bugs with artificial cohesion.
6. **Learned warm start:** Lowest priority; $\tilde{x}$ is already reasonable, though warm-starting prior-step pressure/multipliers is worth testing later.

---

### 5. Next 10 Runs (~$46 Left) & What to Kill Now

**Cancel now if still running:** `30-60 Hz` (44× worse conditioning before 60 Hz works), `16K` (misses 4 ms budget), `60k-step 1024-horizon` (premature), and extra `200 Hz` fine-tunes.

**Queue these 10 runs:**
1. **Reference suite (~$1–2, no training):** Newton-CG + 240 Hz substepped + DFSPH on 3 scenes (dam break, slosh, drop) × 3 seeds at 1.8K and 10K.
2. **Inference-only PBF finish (free):** Append 1–2 PBF sweeps to `v7-60hz-3lvl` at $K=3,5$.
3. **Clean control A:** Scratch, 60–120 Hz, 2-lvl `(4,16)`, 8K, 30k steps (isolates 3-lvl gain).
4. **Clean control B:** Fine-tune from 200 Hz, 3-lvl `(4,16,64)`, 8K, 30k steps (isolates scratch gain).
5. **Clamped-move loss:** Exact match to `v7-60hz-3lvl` but loss on clamped update.
6. **Anytime + residual-force loss:** Per-iteration energy + final preconditioned $\|g\|$.
7. **Speed-matched global net:** Width 48 fine + 3-lvl `(4,16,64)` + 2 coarse rounds (aim $K=6\text{--}8$ under 2.5 ms at 10K).
8. **4-level hierarchy:** `(4,16,64,256)` at 8K–10K particles for domain-wide pressure.
9. **End-to-end hybrid:** Learned $K=3$ GNN + 2 differentiable PBF sweeps.
10. **Winner confirmation (or physics fallback):** 3 seeds × 5 scenes at 1.8K & 10K on the best run—*or*, if Run 1 shows the exact energy itself sprays, an XSPH/cohesion energy ablation.
