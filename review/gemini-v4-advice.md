[assistant]
### 1. Algorithm Review (v4)

#### Risks & Bugs (most severe first)

1. **Cross-step Augmented Lagrangian is unconditionally unstable on low-frequency modes** — [solver.py:86-87](../sim/solver.py#L86-L87), [fluid.py:191](../sim/fluid.py#L191)
   - Updating $\lambda^{n+1} = \max(0, \lambda^n + k C^{n+1})$ once per time step turns pressure into an undamped time-integrator ($\dot\lambda \propto C \Rightarrow \dddot C = \frac{k}{\Delta t}\nabla^2 C$).
   - Even with an *exact* inner solve, linearizing a mode with wavenumber $\kappa$ and $A = k\kappa^2\Delta t^2 = \text{stiffness\_ratio}\cdot(s\kappa)^2$ gives $(z-1)^3 + A z^3 = 0$. Its oscillatory roots satisfy $|z|^2 = (1 - A^{1/3} + A^{2/3})^{-1} > 1$ for **every $0 < A < 1$**—which includes the fundamental tank modes (a 60-particle column at `stiffness_ratio=300` has $A \approx 0.20$, growing exponentially) and nearly all modes during the stiffness ramp.
   - With $K = 5\text{–}20$ iterations, any unconverged impact residual $C>0$ injects $\Delta\lambda = kC$ (easily $10\text{–}100\times$ hydrostatic pressure) into the next step, creating explosive outward pressure even at $C=0$ (bouncing/spray) and shifting the energy out from under `History` and `scale_head`.
   - *Fix:* Remove cross-step $\lambda$ accumulation (even damped $\alpha\lambda^n + kC$ remains unstable as $A\to 0$ unless $\alpha \le 0.5$, which only buys $2\times$ stiffness). If you want AL, run 2–3 dual updates **inside** the time step and reset $\lambda=0$ each step (or warm-start only after inner convergence).

2. **Wall-fill double-counts corners and is missing from Jacobi/PBF** — [fluid.py:183-185](../sim/fluid.py#L183-L185), [fluid.py:249](../sim/fluid.py#L249), [solver.py:255-262](../sim/solver.py#L255-L262)
   - Summing `wall_fill(x0) + wall_fill(x1) + wall_fill(y)` double-counts the exterior bottom-corner quadrant by ~11% at the rest lattice corner `(0.5s, 0.5s)`, ejecting corner particles on frame 0. Replace with `fx = fill_l + fill_r; fill = fx + fill_b - fx * fill_b` (inclusion–exclusion approximation, <1% error).
   - `gauss_newton_diagonal` and `pbf_step` include `wall_fill` in `C` via `compression()` but omit $\nabla\text{wall\_fill}$. Near walls, $\nabla\text{wall\_fill}$ cancels the one-sided fluid sum in `own`; omitting it overestimates the Jacobi diagonal (slowing Jacobi near walls) and leaves PBF without the wall-fill push.

3. **Viscosity scales as $1/\Delta t^2$ instead of $1/\Delta t$** — [fluid.py:196-200](../sim/fluid.py#L196-L200), [train.py:78-80](../sim/train.py#L78-L80)
   - Since $d = x - x^n = \Delta t v^{n+1}$, dividing by $\Delta t^2$ yields deceleration $\frac{\nu}{\Delta t}\sum w_{ij}(v_i-v_j)$: halving $\Delta t$ doubles physical viscosity. At `nu=0.05`, `dt=1/400`, shear decays in ~25 ms (molasses). Use $\frac{\nu_{\text{phys}}}{2\Delta t s^2}\sum w_{ij}\|d_i - d_j\|^2$. Also note [solver.py:63](../sim/solver.py#L63) drops viscous edges mid-step if a refresh occurs after particles separate past $h+2s$.

4. **Move truncation and box clamp kill training gradients (and $0.25s$ is tight at $K=5$)** — [fluid.py:208-212](../sim/fluid.py#L208-L212), [solver.py:156](../sim/solver.py#L156)
   - Neighbour-list validity is now sound ($2(0.5 + 0.25)s = 1.5s < 2.0s$).
   - However, `truncate_moves` projects `update` onto the circle of radius $0.25s$, giving **zero radial gradient** to `scale_head` whenever $\|u\| > 0.25s$; and `packed_clamp_box` is still inside the training loss at [solver.py:156](../sim/solver.py#L156), zeroing gradients past walls.
   - At `dt=1/100`, `s=0.01`, a falling block ($v=2\text{–}4\text{ m/s}$) enters `initial_guess` $2\text{–}4s$ into the pool—unrecoverable within $5 \times 0.25s = 1.25s$.
   - *Fix:* Remove `packed_clamp_box` from the differentiable `after` pass (keep on accepted state), use smooth radial saturation `limit * tanh(len / limit)` during training, and raise `MAX_MOVE` to `0.5` (still safe for `SEARCH_MARGIN = 2.0` since $2(0.5+0.5)=2.0$, giving $2.5\text{–}10s$ reach).

#### Single Most Valuable Next Algorithmic Change
Replace `Level`/`CoarseLevel` ([optimizer.py:78-100](../sim/optimizer.py#L78-L100), [optimizer.py:190-204](../sim/optimizer.py#L190-L204)) with a **dense 2D geometric V-cycle using bilinear P2G/G2P** (cell sizes $4s \to 8s \to 16s \to \dots \to \sim 4\times 4$ cells with 3×3 residual convs). Fixed `(4, 16)` levels still stall on deep 20K–50K particle tanks and inject cell-boundary discontinuities; a bilinear dense pyramid removes seams, resolves global elliptic pressure in $O(1)$ iterations at any tank depth, preserves NeDO's position/material-free interface, and eliminates ~38 host syncs/iter.

---

### 2. GPU Optimization Plan (2K–50K Particles, 1 GPU)

Current baseline is ~30 ms/iter at 2K particles (sync/launch-bound) and OOMs at 50K. Execute in this order:

1. **Spatial cell-grid neighbor search + cell-sorted particles** ([fluid.py:215-219](../sim/fluid.py#L215-L219))
   - `torch.cdist` allocates 10 GB at 50K. Replace with a GPU counting-sort into $h$-sized cells (reordering particle arrays by cell for L2 locality) and build compact CSR neighbor lists—or scan the 3×3 cell stencil on the fly in Triton/Warp (eliminating pair-list memory, Verlet margin, and `refresh_pairs`).
   - *Est. gain:* Unblocks 10K–50K; neighbor build drops to **~0.1–0.2 ms** at 50K and improves downstream bandwidth ~2×.

2. **Fused analytic physics kernel (Triton/Warp) + custom `autograd.Function`** ([fluid.py:179-201](../sim/fluid.py#L179-L201), [solver.py:140-143](../sim/solver.py#L140-L143))
   - Replace PyTorch autograd `packed_energy` + `grad` (currently ~25 intermediate `(P, 2)` tensors over 68% dead Verlet pairs) with a 2-pass Triton/Warp kernel: Pass 1 computes $\rho_i, C_i, \text{wall\_fill}_i$; Pass 2 computes analytic $\nabla E_i$ and block-reduced $E$ over true $r<h$ neighbors only.
   - *Est. gain:* **5–10×** faster physics at 50K (**~0.2–0.4 ms/iter**); an extra **~2×** in training by caching `after`'s analytic gradient as the next step's `before` gradient.

3. **Eliminate host syncs and per-iteration graph rebuilds** ([optimizer.py:78-97,124](../sim/optimizer.py#L78-L97), [solver.py:136-145,177](../sim/solver.py#L136-L145))
   - Dense bilinear coarse grid removes ~19 syncs/level; cell-grid/CSR removes the `r2 < h^2` mask sync; cache `NodeFields` and CSR across iterations; check `refresh_drifted` every $m$ iters (or delete with on-the-fly cell scans).
   - *Est. gain:* **5–10×** at 2K–5K particles.

4. **Fused CSR/cell-grid GNN aggregation + BF16 + leaner width** ([optimizer.py:63-65,177-188](../sim/optimizer.py#L63-L65))
   - At 50K particles (~1.1M directed edges, width 96), `values[self.src]` materializes **422 MB** per fine block before atomic `index_add`. Replace with a fused Triton/Warp CSR gather-reduce kernel (or sorted-CSR `F.embedding_bag` as in NeDO) that never writes `(E, W)` to HBM. Run the GNN in **BF16** (keeping positions/energy/grad FP32), and benchmark width 32–48 once locked.
   - *Est. gain:* **4–8×** faster GNN at 20K–50K (**~0.5–1.5 ms/iter** at 50K).

5. **Static bucket-padded shapes + `torch.compile` + CUDA Graphs**
   - Pad node/edge counts to fixed buckets and capture the full iteration (or $K$-iter inference loop) in a CUDA Graph.
   - *Est. gain:* **3–5×** at 2K–10K (collapses ~60 kernel launches into ~10 µs). **Combined target:** **~0.2–0.4 ms/iter at 2K**, **~1–2 ms/iter at 50K**.

6. **Training-loop throughput** ([train.py:129-132,186-223](../sim/train.py#L129-L132))
   - Keep the episode pool in pre-allocated padded GPU buffers (no per-step `cat`/`split`/`NodeFields.build`); reuse `after`'s analytic gradient as the next step's `before` gradient; check `healthy()` *before* `prepare_step()` inside `finish_step()` ([train.py:220-223](../sim/train.py#L220-L223)); enable `AdamW(..., fused=True)` and `torch.compile` `Muon.step`; run GNN in BF16 and raise `batch_size` to 16–32 once syncs are gone.
   - *Est. gain:* **8–15×** training throughput (~20 steps/s $\to$ **150–300+ steps/s**).
