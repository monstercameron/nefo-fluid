You are an advisor on a research prototype. Do not write or edit any files, start no processes and run no
training. Read files and answer in text only.

Project: the nefo-fluid repository (this T3 project). Read in this order:
1. DEVLOG.md, the last ~150 lines.
2. docs/index.html, sections 6-9: the paper draft.
3. sim/energy_bench.py: look at `run()` and the `limit` branch.
4. sim/solver.py, sim/optimizer.py (ScaleSegments, NormalizeSegments) and sim/train.py (--terminal-weight, --train-jacobi).
5. sim/scenarios.py.

Earlier reviews are in review/gemini-*.md and review/astra-*.md; don't repeat them.

## Goal (north star)
Real-time fluid for games. The fluid gets 4 ms of a 60 Hz frame on one GPU, and 2 ms is the stretch goal, at
10K+ particles. Quality means it looks plausible and settles: no thrashing, no spray cheat, no energy injection.

## Where we are (2026-12-14)
- **Speed is solved.** The PTX engine runs 10K particles at K=3 learned iterations in 0.95 ms per 60 Hz step,
  and at K=5 in 1.70 ms.
- **The learned optimizer injects energy, and nothing on the training side has fixed it.** A still pool gains
  energy on 54-85% of steps, at every K. Training levers tried in batches 4-5:
  - budget-3-only training: helps;
  - long horizons up to 2048: helps;
  - terminal-iteration weighting (ScaleSegments): small effect;
  - 60 Hz-only training;
  - a Jacobi finish inside training (`--train-jacobi`): batch 5 is still running.

  The best new model alone, e5-b3-long at K=5 plus 1 Jacobi iteration, still has 3.5% spray, 0.52 m/s RMS
  agitation at 10 s, and 0.37 J/kg excess energy.
- **A run-time energy limiter fixes it on the benchmark.** After each step, if the total mechanical energy
  E = mean(|v|^2/2) + g*mean(y) rose above the previous step's, all velocities are scaled down so that E does
  not rise. Averages over the dam break, the still pool and the drop scene, at 10 s:

  | Setup | Spray | Agitation | Excess energy |
  |---|---|---|---|
  | c3-2lvl, K=3, plain | 22% | 1.09 m/s | 2.96 J/kg |
  | + limiter | 2.4% | 0.20 | 0.21 |
  | + limiter + velocity damping 0.99/step | 0.1% | 0.01 | 0.01 |
  | K=5, + limiter + damping | 0.5% | 0.10 | 0.05 |

  We have not yet looked at whether it kills legitimate splash, for example by making the dam break dull or
  slow.
- **Out-of-distribution scenes boil.** A scenario gallery has pipes, a weir, a sluice, a U-tube, oil/water and
  honey/water (two densities or viscosities), a fountain and a wave tank. Every model boils there at K=5, with
  17-59% spray. Oil and water don't separate, and honey behaves like water. No model was trained with obstacles
  or multiple materials.
- **3D is faked with coupled 2D slices.** A pool of 6-8 parallel 2D slices with weak coupling looks good but
  costs 2.4-4.4x the budget for 6 slices. We're trying a cross-hatched grid of thin walls, coupled at the
  crossings, so that waves travel in both directions.
- **Spend.** $9.20 of a $48 cap, on rented RTX 5090s.

## Questions. Be concrete, rank by expected value per GPU-dollar, and say how to test each.
1. **The limiter.** Is a global energy-monotone velocity rescale principled or a cheat?
   - What breaks: legit splash, momentum conservation, external forcing (dropped objects, paddles, inflow)?
   - What is the better version? For example: a per-cluster or per-cell limiter; rejecting the step and taking
     a Jacobi/exact step instead; a projection onto E <= E_prev + W_external; a dissipative step acceptance
     built into the optimizer; using the incremental potential itself as a Lyapunov function.
   - How should external work be accounted for?
2. **Removing energy injection by construction**, so no limiter is needed: a loss, architecture or
   step-acceptance design. Give a specific recipe we can queue as a 30K-step training run.
3. **Out-of-distribution scenes.** What is the cheapest path to obstacles and multiple materials? Options:
   train with random obstacles and densities; condition on per-particle material and an SDF; or rely on the
   limiter plus a classical finish.
4. **3D.** Is the coupled-2D-slice or cross-hatch idea a dead end? Should we go straight to a 3D learned
   optimizer, and what would that cost in the budget at 10K-50K particles?
5. **Next batch.** Give up to 8 specific runs for batch 6, with exact flags where our train.py supports them.
   Say what new flags would be needed for the rest.
