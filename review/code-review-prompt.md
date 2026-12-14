You are reviewing a research prototype. Do not write or edit any files; answer in text only.

Read these files (absolute paths):
- review\problem.md   (what we are doing and why)
- DEVLOG.md            (decisions and results so far)
- sim\fluid.py         (energy, kernel, neighbour lists, baselines' helpers)
- sim\optimizer.py     (the learned optimizer: features, graph, coarse levels)
- sim\solver.py        (time stepping, learned iteration, Jacobi, L-BFGS, PBF)
- sim\train.py         (self-supervised training loop)
- sim\bench.py         (benchmarks and exports)
For reference, the original NeDO implementation is at <nedo checkout>
(nedo\nn\network.py, nedo\solver\solver.py, nedo\train\runner.py, nedo\train\pool.py).

Review the models and the training work:
1. Correctness bugs: energy and gradient, the poly6 kernel and rest density, neighbour-list validity,
   packing of several episodes into one graph (offsets, segments, per-episode normalization), the
   NormalizeSegments backward, history handling across iterations and time steps, the coarse levels.
2. Faithfulness to NeDO: anything we ported wrong or dropped that matters.
3. Training recipe: curriculum, stiffness ramp, scene randomization, iteration budgets, horizons,
   reset rules, learning-rate schedule, Muon/AdamW split. What would you change first?
4. Benchmark fairness: Jacobi relaxation tuning, L-BFGS setup and the E* reference, PBF settings,
   metrics.
5. GPU performance: the main inefficiencies and the order you would fix them in.
List findings most severe first, each with file and line, the concrete failure it causes, and a fix.
Keep it under 1200 words.
