# Round 5 peer review: synthesis (Gemini 4 Neon high + GPT-6.3 Astra high, 2026-12-14)
Full replies: review/gemini-round5.md, review/astra-round5.md.

## Where both agree (act on these)
1. **Root cause of the boiling (a hypothesis, not yet shown): the network has no fixed point at zero residual.**
   - Its features are g/rms(g), so a settled pool looks like a dam break.
   - The step size is one persistent learned scale per episode (log_scale) across a stiffness ratio of
     about 33,000:1.
   - The update head is unconstrained: biases and history give dx != 0 even when g -> 0.
   - The history (last_gradient / last_update) is never reset in `Episode.prepare_step()`. Verified in solver.py.
2. **Test before training.**
   - Equilibrium test: take a relaxed exact pool, perturb it by 1e-1 to 1e-5 spacings, and measure the first
     correction. A floor in that curve confirms the hypothesis.
   - Reset history and/or scale at inference.
   - Apply a residual gate at inference on existing checkpoints (Astra):
     `dx = u * c|q| / sqrt(|u|^2 + c^2|q|^2 + eps^2)`, with `q = D^-1 g`, for c = 2, 4, 8, 16.
3. **Fix by construction in training.**
   - Astra: a residual-gated update.
   - Gemini: a preconditioned fixed-point head, `dx = (0.1 + 1.9 sigmoid(a)) * p + pbar * tanh(dir)` with
     `p = -g/D`.
   - Both: reset the history between steps.
   - Gemini: unroll the K iterations within a step, with a dissipation hinge, a terminal preconditioned
     residual, and a floor on the normalisation.
   - Astra: terminal signed residual-work loss `max(0, r_i . d_i)`. Astra warns that a scalar energy hinge at
     rest is parallel to the existing objective, so NormalizeSegments cancels it.
4. **The limiter is valid stabilisation, but the current global rescale is crude.**
   - It slows coherent flow along with noise.
   - It fights forcing: paddle, recycler inlet, fountain.
   - The unweighted mean height is wrong for unequal masses.
   - It can be infeasible: g*mean(y) above the budget.
   - Fix order:
     - (A) scale only the deviation from the centre-of-mass velocity;
     - (B) scale only the fluctuations from coarse-cell (4-spacing) means, with one global deficit;
     - (C) position-consistent acceptance (Astra's preferred research fix).
   - External work: compute H_before after pokes, recycling and the obstacle pose update, then enforce
     H_after <= H_before.
5. **Damping 0.99/step has a 1.15 s velocity half-life, which is too strong for water.** Use 0.995-0.998,
   expressed as a rate exp(-gamma*dt).
6. **The benchmark can be gamed.** Zeroing velocity hides motion, so add position-derived agitation
   |x_{n+1} - x_n|/dt. Add Phase A motion fidelity against the exact cache over 0-2 s: front arrival, surge
   height and timing, KE curve. Report the energy each stabiliser removes.
7. **Out-of-distribution scenes have physics and graph defects, not only training gaps.**
   - Coarse cells pool through thin walls.
   - `walls_fill` takes the min over obstacles and treats capsules as flat.
   - Honey viscosity isn't honey (Re ~ 285), and honey isn't in random_materials.
   - IMMISCIBILITY is 0.
   - First run the exact solve on oil_water, honey_water, pipe and u_tube to see whether the physics itself
     behaves.

## Where they differ
- **Cross-hatch 3D.**
  - Gemini: a dead end; keep pool3d as a demo.
  - Astra: give it one serious attempt, but the crossing head kick injects energy and does not transfer mass.
    Batch all slices into one launch, use work-accounted coupling, and test 45-degree waves. Alternatively, a
    2D height-and-momentum field for the bulk, with learned particles only at impacts and splashes.
- **Native 3D cost at 10K.**
  - Gemini: 1.3-1.5 ms at K3, width 96, with h = 2.1 s (about 38 neighbours).
  - Astra: 1.8-2.6 ms at K3, with h = 2.6 s (about 80 neighbours, which overflows the engine's 64 neighbour
    slots).
  - Both: plausible at 10K K3; 50K is not a 4 ms proposition with this architecture.

## Order of work
1. Benchmark upgrade:
   - position agitation;
   - Phase A fidelity against the exact cache;
   - stabiliser work;
   - infeasible-step count;
   - full stored energy H.
2. Inference-only tests on existing checkpoints:
   - the equilibrium/perturbation curve;
   - history reset;
   - residual gate with c in {2, 4, 8, 16};
   - limiter variants A and B;
   - damping 0.995 and 0.998.
3. Batch 6b training:
   - --reset-history;
   - --residual-gate;
   - --preconditioned;
   - --terminal-work-loss;
   - --unroll-step with --diss-weight and --norm-floor.
4. Exact-solve physics checks on the gallery materials and obstacles.
