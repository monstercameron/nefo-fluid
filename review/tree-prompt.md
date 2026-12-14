You are an advisor on a research prototype. Do not write or edit any files, start no processes and run no
training; read files and answer in text only.

Project: <repo> (read DEVLOG.md first, especially the "North star" section, then
sim\optimizer.py: Level / CoarseLevel / Packed, and sim\fluid.py). A NeDO-style learned graph-network
optimizer for implicit-Euler 2D particle fluids. North star: real-time fluid for video games (a few ms per
60 fps frame, fixed cost, never diverge, visually plausible, 10K-100K+ particles, large time steps, beat
game-grade GPU PBF). Today it is ~250-500x too slow and stable only at 10 learned iterations per step.
Previous advice: review\gemini-*.md, review\astra-*.md (do not repeat).

The owner asks specifically about **octrees (quadtrees in 2D) and clustering**. Give your opinion on how
these could help, for example:
- quadtree / octree hierarchies instead of the fixed uniform coarse cells (Level.build) or a dense grid
  pyramid, for the network's multiscale message passing (adaptive to where the fluid is, deep pools vs spray);
- clustering particles (k-means, voxel or Morton-order clustering, connected components, rigid-like clusters
  for the settled interior) so the network or the solver runs per cluster instead of per particle;
- adaptive resolution / level of detail: merging particles in calm deep regions, splitting at the surface;
- tree-based neighbour search or Morton (Z-order) sorting for GPU memory locality;
- hierarchical solvers (Barnes-Hut / fast-multipole-like long-range pressure, multigrid on a tree).
For each idea you think is worth it: what it buys for the real-time goal (expected speedup or stability gain,
order of magnitude), accuracy and implementation risks on a GPU (tree build cost per frame, irregularity,
divergence), how it compares with a dense grid pyramid, the smallest experiment in this codebase (file and
function), and the metric that decides it. Say clearly which ideas you would NOT do and why.
Rank by expected gain per effort for the real-time goal. Under 900 words.
