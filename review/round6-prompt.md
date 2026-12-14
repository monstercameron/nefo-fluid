You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only.

Project: the nefo-fluid repository (this T3 project). Read these, in order:
1. DEVLOG.md, the last ~120 lines.
2. docs/index.html §7 (7.1–7.4 are new), §2.1 and §3.
3. sim/fluid.py (packed_energy, compression, walls_fill, gauss_newton_diagonal, Scene.stiffness_ratio).
4. sim/solver.py, sim/optimizer.py (the network, its coarse levels and their rounds).
5. sim/scenarios.py (wave_tank, u_tube).
6. Your own round-5 answers in review/gemini-round5.md and review/astra-round5.md, plus review/round5-synthesis.md.
   Build on them; don't repeat them.

## Goal (north star)
Real-time game fluid: a 4 ms budget per 60 Hz frame on one GPU (2 ms is the stretch goal) at 10K+ particles. It must
look plausible, settle when left alone, and carry waves. Speed is solved: 10K particles at K=5 takes 1.7 ms. Quality
is not.

## New, unsolved findings since round 5
1. **Long-wavelength under-convergence.** This is the main issue, measured live.
   - **Wave tank** (5K particles, e5-b35-long-j1, PTX, plus 1 Jacobi finish; piston paddle stroke about 19 cm;
     depth 0.25 m, so √(gh) ≈ 1.5 m/s).
     - At K=10 the paddle disturbance dies within about 0.4 m. Mid-tank stays flat to ±5 mm, and the water level is
       inflated about 10% (0.247 m against 0.225 m).
     - At K=50 a crest leaves the paddle and crosses at about 1 m/s.
     - The runtime limiter makes no difference at K=10.
   - **U-tube** (1.8K particles, e5-b3-long; the equalised level is 0.365 m).
     - With the limiter or damping, the arms freeze 13–35 cm apart.
     - Plain K5+J1 churns at 0.79 m/s and never equalises.
     - K50 swings through the level the way a real U-tube does, but costs 21 ms.

   Our reading: the tank-scale, low-frequency error is left unconverged at K ≤ 10. That damps coherent motion and
   blocks pressure transmission, and the leftover residual turns into jitter (the churn).
2. **Batch 5 has plateaued.** Seven recipe variants (train-jacobi, 60 Hz, 3 levels, 60K steps, seed, fine-tune,
   budgets 3/5) all land at 0.50–0.60 m/s agitation at K3–6 + J1.
3. **The reference also gains energy.**
   - The cached 60 Hz "exact" dam break (L-BFGS, capped at 1,000 iterations) rises from E 3.23 to 4.15 J/kg after the
     wall impact. E rises on 41 of 120 steps, with 13–22% spray.
   - Classical Jacobi alone (30 or 60 iterations, at 60 and 120 Hz) churns a still pool at about 1.2 m/s.
   - Converged exact still-pool and U-tube controls with gradient norms are running.
4. **The global limiter slows real motion.** At 0.5 s the dam-break front is at 0.84 m with the limiter, against
   1.05 m plain and 1.51 m exact. We are building Astra's version C (position-consistent acceptance on the full
   stored H) and a stiffness study: stiffness ratios 3,000, 1,000, 300 and 100.

## Questions
Be concrete: equations, the code locations to change, and expected costs in ms at 10K particles.
1. **Diagnosis.**
   - Is long-wavelength under-convergence the right explanation for both the wave and U-tube failures and the churn?
   - What cheap measurement would confirm or refute it? For example: a residual spectrum against coarse-cell size;
     the residual projected onto the coarse levels after K iterations; a still-pool step with a tilted surface.
2. **Conditioning.** stiffness_ratio = 3e3 means k·dt²/m is about 3e3·s². What condition number does that give the
   step Hessian for a column 0.25–0.6 m deep (20–45 particles), and how fast should Jacobi and two-level methods
   converge on it?
   - What stiffness ratio would a game use, given that up to about 5% compression is invisible?
   - Is 3e3 simply too stiff for any K ≤ 5 method?
3. **Coarse correction that actually transmits pressure.** Our network has coarse levels at 4 and 16 spacings, with
   1 coarse round. What would a game-grade solver do within about 2 ms?
   - Options: a proper multigrid V-cycle on the density constraint (Galerkin coarse operators on a grid); a
     column-wise hydrostatic pre-solve; a pressure-Poisson projection on an Eulerian grid (FLIP/APIC-style) used as
     the warm start; a learned coarse solve trained with a coarse-residual loss.
   - Which of these fits our learned-optimizer framing best, and how should it be trained?
4. **Initial guess.** Would a better warm start remove the low-frequency error cheaply? For example: last step's
   pressure or displacement field, the hydrostatic profile, or a coarse-grid pressure solve. Remember that velocity
   extrapolation diverged earlier.
5. **Exact reference gaining energy.** With our non-convex one-sided density penalty plus wall potentials, can a
   converged implicit-Euler step legitimately raise mechanical E, or H including stored penalty energy?
   - How should we validate the instrument?
   - If the physics itself can inject energy, what energy should we use? Options: a convexified penalty, a
     variational integrator with an energy-consistent discrete gradient, or SPH-style pressure.
6. **Classical baselines.** How do PBF, DFSPH and IISPH at game budgets avoid this? They run few iterations too.
   - Should we benchmark one of them in the wave tank and U-tube right now as the target bar?
   - Which one, and with what settings?
7. **Batch 6b.** About $37 remains, and 30K-step runs cost about $0.60 each. List the next 8 runs or experiments in
   priority order to fix items 1–3, using these existing and planned flags: --variety, --residual-gate,
   --reset-history, --terminal-work-loss, --levels, --coarse-rounds, --width, --budgets, --hz, --scenarios. Propose
   new flags if needed, with their implementation spelled out.

Answer in about 1,500–2,500 words. Number your answers to match the questions.
