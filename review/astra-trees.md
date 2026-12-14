[assistant]
I’ll read the devlog first, then check the implementation and prior reviews.

[assistant]
`Level.build` already skips empty cells. I’ll check what a tree could still save.

[assistant]
**My verdict: use the spatial ordering of an octree, the computational regularity of a grid, and the compression of clustering. Don't build a conventional octree yet.**

The important distinction is between reducing the number of *particles*, the number of *learned decisions*, and the number of *iterations*. They're three different optimization opportunities.

One finding from the code: [Level.build](../sim/optimizer.py:78) already constructs a sparse hierarchy containing only occupied cells. An octree won't automatically save work there. Meanwhile, the expensive particle-level network still runs at full resolution before **and** after coarse processing.

All speedups below are engineering hypotheses, not measurements, and are not additive.

**Ranked by Expected Gain per Effort**

**1. Morton ordering with a shared spatial index — Definitely do it**

Use one spatial ordering for neighbor search, particle storage, cluster formation and multiscale aggregation. Interleave the bits of integer cell coordinates into Morton keys. Parent cells are obtained by shifting two bits per level in 2D, three in 3D.

- **Gain:** Eliminates quadratic neighbor discovery. At 100K particles, the current `cdist` distance matrix alone requires 40 GB in FP32. I'd additionally target 1.1–1.5× faster interaction kernels from locality versus an unsorted grid.
- **Risk:** Sorting and permuting state can consume the savings. Preserve particle identity across velocity, pressure and optimizer history. Morton ordering has established SPH precedent. ([cg.informatik.uni-freiburg.de](https://cg.informatik.uni-freiburg.de/publications/2011_CGF_dataStructuresSPH.pdf?utm_source=openai#page=4))
- **Experiment:** [build_pairs](../sim/fluid.py:231), [refresh_pairs](../sim/solver.py:62). Compare row-major counting sort against Morton radix sort, including reorder costs. Reuse sorted ranges to construct coarse levels.
- **Decide:** Exact neighbor recall, total GPU milliseconds at 10K/50K/100K, including rebuilds. If Morton loses, keep row-major.

**2. Cluster the optimizer, not the fluid — My strongest research bet**

Keep every physical particle, but represent groups of 4–16 nearby particles with one learned node. Instead of predicting a shared translation, predict an **affine displacement field** per cluster:

`Δxᵢ = translation + A(xᵢ − cluster_center) + local_correctionᵢ`

The 2×2 matrix permits rotation, shear and expansion. Supply gradient averages **and first spatial moments**: opposing compression gradients otherwise cancel under pooling. Retain a cheap particle-level diagonal correction.

- **Gain:** 4–16× fewer expensive learned nodes; target 2–5× overall if neural work dominates. Unlike a dense pyramid, this removes fine-network work rather than supplementing it.
- **Risk:** Block artifacts, lost local packing, incorrect shear and cluster membership churn. Weight the global controller by particle count.
- **Experiment:** Before retraining, project existing L10 updates onto constant versus affine fields in [learned_iteration](../sim/solver.py:127), using `Level.build` with 2s and 4s cells. Measure how much useful downhill motion survives. This is a representability test, not a speed benchmark.
- **Decide:** Retained energy decrease, residual displacement, rollout stability and front arrival. If affine projection preserves little useful motion, kill the idea early.

**3. Block-sparse quadtree pyramid — Worth testing for large worlds**

Use fixed-size 8×8 tiles with occupancy masks, dense computation inside tiles and Morton-indexed parents. Process every level in parallel batches, not recursively per particle. Sparse paged grids have demonstrated this general approach for adaptive fluid solvers. ([orionquest.github.io](https://orionquest.github.io/papers/SSPGASS/paper.html?utm_source=openai))

- **Gain:** Potentially 2–5× cheaper pyramid processing in mostly empty environments; probably slower than dense in compact tanks. More attractive in 3D.
- **Risk:** Halo duplication, irregular allocation, fragmented spray and false pressure communication between disconnected bodies.
- **Experiment:** Instrument [Packed.build](../sim/optimizer.py:113) to count occupied tiles including halos, per level, across recorded scenes. Then compare identical dense and tiled operators.
- **Decide:** Only pursue if sustained occupancy is below roughly 25% and end-to-end timing improves. Keep a fixed tile budget.

**4. Hierarchical solver — Pursue convergence, not faster force evaluation**

Use clusters as a reduced displacement basis. Restrict the fine residual into that basis, approximately solve the projected Gauss–Newton system, then prolongate. This incorporates the actual one-sided density energy rather than assuming a generic pressure equation.

- **Gain:** Target 10→4–6 iterations, approximately 1.5–2× net if the coarse correction is inexpensive.
- **Risk:** Changing active constraints, coarse-system construction and overshooting at free surfaces.
- **Experiment:** Extend [gauss_newton_diagonal](../sim/fluid.py:255) with matrix-free Hessian-vector products; test one reduced correction on frozen deep-pool snapshots.
- **Decide:** Low-frequency residual reduction per millisecond versus a dense geometric pyramid, then stability as tank depth quadruples.

**5. Physical merging/splitting — Later, not now**

Merging 80% of particles four-to-one reduces total particle count by 2.5×, before overhead. But [compression](../sim/fluid.py:188) assumes unit masses and common kernel support; wall calibration assumes a uniform lattice. Adaptive SPH requires substantial new physics and boundary handling. ([sciencedirect.com](https://www.sciencedirect.com/science/article/pii/S0045782512003842?utm_source=openai))

First measure eligible calm-interior mass and residence time in [rollout](../sim/bench.py:63). Require conservation of mass and momentum, no interface popping and bounded density drift before considering deployment.

**What I Would Reject**
- **K-means:** Iterative assignment cost and unstable membership; voxel clusters are cheaper.
- **Connected components as solver nodes:** A whole pool becomes one node, destroying internal dynamics. Useful only for partitioning.
- **Rigid settled clusters:** Artificial solidification and delayed pressure response.
- **Recursive tree neighbor traversal:** Uniform support favors regular grid scans; branching hurts GPU utilization.
- **Barnes–Hut/FMM:** Wendland interactions vanish outside `h`. Long-range behavior arises from the inverse coupled system, not distant pair forces.

**Bottom line:** Start with Morton-indexed affine optimizer clusters. Benchmark against dense grids at equal visual quality, including both-wall sticking, front arrival, compression, spray, and worst-frame latency. The [120 Hz result](../DEVLOG.md:236) is already visually under-responsive despite excellent compression. A faster solver that freezes the water is not a win.
