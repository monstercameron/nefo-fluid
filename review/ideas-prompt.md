You are an advisor on a research prototype. Do not write or edit any files, start no processes and run no
training; read files and answer in text only.

Project: <repo> (read DEVLOG.md first, then sim\fluid.py, sim\solver.py,
sim\optimizer.py, sim\train.py). A NeDO-style learned graph-network optimizer (<nedo checkout>)
for implicit-Euler 2D particle fluids, trained self-supervised on the incremental potential. Earlier reviews:
review\gemini-*.md and review\astra-opinion.md (do not repeat them).

Latest results (DEVLOG, "v4 @ 15k"): at 10 iterations per step, the learned solver keeps a dam break coherent
(6% isolated particles vs 20% for Jacobi on the same energy, peak compression 3.6% vs 9.7%) but the surge
climbs and sticks to the right wall. Unoptimized cost: ~30 ms per learned iteration vs 17 ms Jacobi, 4 ms PBF.
v5 (lattice-matched walls, small jitter) is training now, baseline and multiscale shapes.

The owner's goal: much more performance (wall-clock per simulated second at 2K-50K+ particles, one GPU) while
staying accurate to "somewhat accurate" (visually plausible, bounded compression, no spray or energy cheats;
not necessarily converged).

Propose 6-10 concrete experiment ideas for that goal, beyond what is already planned (GPU pass: cell-grid
neighbours, fused energy+grad kernel, sync removal, CSR/BF16 GNN, CUDA graphs). Think broadly, for example:
fewer iterations per step via better initial guesses or temporal reuse, larger time steps, amortizing the
network over several iterations or steps, cheaper networks (width, distillation, per-cell instead of
per-particle), mixed learned/classical iterations, adaptive iteration counts, grid or hybrid representations,
precision, batching many scenes.
For each: the hypothesis, expected gain (order of magnitude), accuracy risk, the smallest experiment that
tests it in this codebase (file and function), and the metric that decides it. Rank them by expected
gain per unit of effort. Under 1000 words.
