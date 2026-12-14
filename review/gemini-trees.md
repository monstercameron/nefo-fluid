[assistant]
**Bottom line:** For a fixed 2–4 ms game budget at 10K–100K+ particles, **pointer-based adaptive trees and dynamic LOD are traps** on a GPU (warp divergence, variable per-frame cost, boundary artifacts). The real win from tree thinking is **Morton (Z-order) linearization**: flat, radix-sorted arrays that deliver 2D/3D spatial locality, fixed-size clustering, and sparse coarsening with zero pointer chasing.

Ranked by **expected gain per effort** for the real-time goal:

---

### 1. Morton (Z-order) sorting + bit-shift coarsening (no tree)
- **What it buys:** **1.5–3×** memory-bandwidth speedup across physics (`compression`, `packed_energy`) and GNN aggregation at 20K–100K+ particles by keeping both X and Y neighbours contiguous in L2 (unlike row-major cell keys in [optimizer.py:82](../sim/optimizer.py#L82), where `cx+1` strides across whole columns). Shifting Morton codes right by `2k` (2D) or `3k` (3D) also yields every coarser cell level in one instruction via `unique_consecutive` instead of re-sorting.
- **GPU & accuracy risks:** Zero accuracy risk (exact permutation). GPU radix sort of 100K 32-bit keys takes ~0.1–0.2 ms with fixed, branchless cost—and only needs running once every 2–4 steps since particles drift slowly. Main pitfall: remembering to permute `History` ([optimizer.py:34](../sim/optimizer.py#L34)) and `pair_reference` together with `x, v`.
- **vs. dense grid pyramid:** Complementary, not competing. Morton-sorted particles make P2G/G2P scatter-gathers into a dense pyramid far more cache-coherent and faster.
- **Smallest experiment:** Morton-sort `x, v, previous_v, history` by 2D bit-interleaved `floor(x / h)` in `Episode.prepare_step` ([solver.py:56](../sim/solver.py#L56)), and replace row-major `keys` + `torch.unique` in `Level.build` ([optimizer.py:78-84](../sim/optimizer.py#L78-L84)) with bit-shifted Morton keys + `unique_consecutive`.
- **Deciding metric:** End-to-end physics + GNN ms/iter at 20K and 100K particles (post-cell-grid pass), and `Level.build` wall time.

---

### 2. Fixed-size Morton-chunk clustering (super-node GNN)
- **What it buys:** **5–10×** faster network forward at 20K–100K particles with **strictly predictable, fixed cost**. After Morton sorting, slicing particles into contiguous chunks of `M = 8` or `16` (`reshape(N//M, M, C)`) requires **0 ms** clustering, zero atomics for pooling/unpooling, and shrinks GNN node count 8–16×. Physics gradients stay per-particle (cheap fused kernel); the GNN runs only on `N/M` clusters (passing messages between adjacent chunks/cells), and a tiny pointwise MLP combines per-particle `[g, g_prev, dx_prev]` with the broadcast cluster latent to preserve local repulsion.
- **GPU & accuracy risks:** *Z-curve jumps* can pair a detached spray particle with a nearby bulk chunk or split a smooth wave across a power-of-two boundary. Mitigate by keeping `History` per-particle, feeding per-particle offset `(x_i - x_cluster) / h` or an intra-chunk distance gate so outliers ignore bulk shifts, and letting the pointwise local head handle spray.
- **vs. dense grid pyramid:** In a compact 2D tank, a dense grid-only CNN (`2s–4s` cells) is simpler and TensorCore-friendlier. Morton-chunk clustering wins in **sparse or 3D game worlds** (rivers, waterfalls, open arenas) because node count is strictly `N/M` regardless of bounding-box volume `L^3`, with static tensor shapes for CUDA graphs.
- **Smallest experiment:** In `Packed.build` ([optimizer.py:113](../sim/optimizer.py#L113)) and `LearnedOptimizer.forward` ([optimizer.py:228](../sim/optimizer.py#L228)), pad `N` to a multiple of 8, reshape Morton-sorted node features to `(N//8, 8, W)`, drop fine particle `self.blocks`/`self.post`, run `MeanGraphBlock` only on cluster means (connected via `Level.build` cell adjacency), and decode via a 1-layer pointwise residual MLP.
- **Deciding metric:** Network ms/iter at 10K and 50K particles, `p99` compression, `isolated_last_second`, and visual seam/spray parity vs. `v5-ms`.

---

### 3. Sparse Morton-prefix V-cycle (linear quadtree/octree, uniform depth per level)
- **What it buys:** **2–4×** better low-frequency stability on deep or spread-out scenes compared to the current unchained `levels=(4, 16)` in [optimizer.py:234](../sim/optimizer.py#L234), without allocating empty space. Every level is just a unique-sorted prefix (`key >> 2*L`) of occupied cells chained bottom-up and top-down—parent/child links come directly from `return_inverse`, avoiding `searchsorted` host syncs.
- **GPU & accuracy risks:** Still needs bucket-padded cell counts for CUDA graphs, and nearest-cell pooling still has cell-seam discontinuities unless paired with bilinear/trilinear stencil weights.
- **vs. dense grid pyramid:** **Lose in 2D bounded tanks** (a dense bilinear 2D pyramid is faster, smoother, and trivial in 64 KB). **Win in 3D open worlds**, where dense `O(L^3)` grids blow up memory/compute while a sparse Morton/block-hashed pyramid scales only with occupied fluid volume.
- **Smallest experiment:** Chain `Level.build` ([optimizer.py:78](../sim/optimizer.py#L78)) hierarchically (`4 -> 8 -> 16 -> 32`) via Morton right-shifts in `CoarseLevel.forward` ([optimizer.py:200](../sim/optimizer.py#L200)), and benchmark against a dense 2D bilinear pyramid on `big` and a wide multi-block scene.
- **Deciding metric:** Build + forward ms/iter, hydrostatic `mean_height` slump, and `p99` compression at 4× domain scale.

---

### What I would NOT do (and why)
1. **Adaptive particle merging/splitting (LOD):** Breaks fixed-mass/uniform-`h` SPH ([fluid.py:38-67,188](../sim/fluid.py#L38-L67)), injects density/pressure shocks at coarse-fine transitions (causing popping/spray), invalidates per-particle `History`, and makes particle count spike during splashes—breaking fixed frame cost. Game engines (e.g., FleX) keep uniform solver particles and layer cheap visual foam on top.
2. **Barnes-Hut / FMM for long-range pressure:** Wrong operator. FMM sums known free-space $1/r$ potentials; fluid pressure solves an unknown boundary-value PDE ($\nabla^2 p = \text{rhs}$) dominated by wall Neumann and free-surface $p=0$ boundary conditions that free-space multipoles ignore. A 4-level coarse grid V-cycle enforces BCs naturally and runs far faster on GPU.
3. **Adaptive-depth 2:1-balanced quadtree/octree & tree-based neighbour search:** Uniform cutoff `h = 2.6 s` makes flat Morton/cell-grid 3×3 stencils strictly faster and branchless compared to pointer-tree traversal. Adaptive-depth refinement adds costly per-frame 2:1 balancing, T-junction seams, and warp divergence for little gain over dense (2D) or sparse uniform-level (3D) pyramids.
4. **K-means, connected components, or rigid-interior clustering:** K-means is iterative and unbalanced (strictly worse than 1-pass Morton chunking); connected components lump the whole pool into one cluster; rigidifying calm interior regions creates brittle contact seams when waves hit and breaks smooth hydrostatic pressure transmission.
