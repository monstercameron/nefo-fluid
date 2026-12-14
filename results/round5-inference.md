# Round 5: inference-only tests on existing checkpoints (2026-12-14)

Plan: review/round5-synthesis.md, part 2. Code: `sim/equilibrium.py` (new), `sim/energy_bench.py` (upgraded).
Raw rows: `runs/round5/equilibrium-first.jsonl`, `runs/round5/metric-check.jsonl`. Laptop GPU, shared with the live
viewers and another agent's forensics job, so only the cheap parts ran here. The fleet jobs for the rest are written but held (below).

## 1. Equilibrium test (approximate, laptop)

Set-up: a 1,800-particle pool (1.6 m x 0.2 m, 60 Hz, eval stiffness), relaxed by 4 exact steps with the velocity
zeroed after each. Laptop exact steps cost about 0.35 s per L-BFGS iteration (about 6 min for a 1,000-iteration
step), so each was capped at 150 iterations. **The relaxation is therefore incomplete: one more exact step from it
still moves the particles by 0.015 spacings RMS (the "exact floor").** It is not a true zero-residual state. The
per-eps exact correction was skipped for the same reason.

Then: perturb by eps spacings, v = 0, and run one learned step. The optimizer state is either "kept" (history and log
scale taken from a 20-frame learned warm-up on the same pool) or "reset" (zeroed / the initial scale, at every step).

Mean over eps = 1e-4 and 1e-5 of the first learned update and of the distance from the relaxed state after one full
step, in spacings (RMS over particles):

| model | K | history | scale | plain: first / after step | gate c=4 | gate c=4, nbhd RMS |
|---|---|---|---|---|---|---|
| c3-2lvl | 3 | kept | kept | 0.0003 / 0.0008 | 0.0003 / 0.0008 | 0.0003 / 0.0009 |
| c3-2lvl | 3 | reset | kept | 0.0025 / 0.0028 | 0.0013 / 0.0011 | 0.0014 / 0.0010 |
| c3-2lvl | 3 | kept | reset | 0.0003 / 0.0009 | 0.0003 / 0.0009 | 0.0004 / 0.0011 |
| c3-2lvl | 3 | reset | reset | 0.0062 / 0.0098 | 0.0026 / 0.0065 | 0.0035 / 0.0085 |
| c3-2lvl | 5 | kept | kept | 0.0002 / 0.0017 | 0.0003 / 0.0015 | 0.0002 / 0.0014 |
| c3-2lvl | 5 | reset | kept | 0.0011 / 0.0011 | 0.0009 / 0.0013 | 0.0009 / 0.0012 |
| c3-2lvl | 5 | kept | reset | 0.0005 / 0.0015 | 0.0004 / 0.0014 | 0.0003 / 0.0013 |
| c3-2lvl | 5 | reset | reset | 0.0062 / 0.0068 | 0.0026 / 0.0045 | 0.0035 / 0.0052 |
| e5-b3-long | 3 | kept | kept | 0.0002 / 0.0004 | 0.0002 / 0.0004 | 0.0002 / 0.0004 |
| e5-b3-long | 3 | reset | kept | 0.0012 / 0.0017 | 0.0007 / 0.0008 | 0.0010 / 0.0016 |
| e5-b3-long | 3 | kept | reset | 0.0003 / 0.0006 | 0.0005 / 0.0007 | 0.0004 / 0.0006 |
| e5-b3-long | 3 | reset | reset | 0.0055 / 0.0110 | 0.0023 / 0.0050 | 0.0030 / 0.0063 |
| e5-b3-long | 5 | kept | kept | 0.0001 / 0.0007 | 0.0001 / 0.0006 | 0.0001 / 0.0007 |
| e5-b3-long | 5 | reset | kept | 0.0003 / 0.0006 | 0.0002 / 0.0005 | 0.0003 / 0.0006 |
| e5-b3-long | 5 | kept | reset | 0.0009 / 0.0015 | 0.0008 / 0.0014 | 0.0008 / 0.0013 |
| e5-b3-long | 5 | reset | reset | 0.0055 / 0.0078 | 0.0023 / 0.0044 | 0.0030 / 0.0050 |

Full per-eps curves (first update at eps = 0.1 ... 1e-5):

- c3-2lvl, plain, K3, kept/kept: 0.0066, 0.0063, 0.00097, 0.00029, 0.00033.
- e5-b3-long, plain, K3, reset/reset: 0.017, 0.016, 0.010, 0.0059, 0.0052.
- At eps = 0.1 every model leaves about 0.09-0.12 spacings after a full step, so one step corrects at most about 10%
  of a 0.1-spacing perturbation.

Measured facts:

- **There is a floor.** Below eps = 1e-3, the first update and the one-step displacement stop shrinking in every
  condition. At eps = 1e-5 they are 10-600x the perturbation.
- **The floor is small.** 0.0004-0.011 spacings per step is 0.0003-0.008 m/s, while the boiling the benchmark reports
  is about 1 m/s (about 1.25 spacings per step). It is also below the exact solver's own move from this state
  (0.015). The floor cannot be attributed to the network until the relaxation is converged.
- **Resetting the history makes the floor larger, not smaller:** 3-10x at K3, and 15-25x with the scale reset too.
  The kept warm-up history carries a small step scale; zeroing it removes that. This contradicts the reading that
  stale cross-frame history drives the near-rest motion.
- The residual gate (c = 4, plain or neighbourhood RMS) roughly halves the reset floors and leaves the kept ones
  unchanged. It cannot reach zero while the state's residual is not zero.
- Checked by construction on CPU (`runs/debug/r5_fixed_point_check.py`): at exactly g = 0 with stale history, the
  plain heads move 0.008-0.010 spacings per iteration (log scale -6); the gated and preconditioned heads move exactly 0.

Conclusion on the fixed-point hypothesis: **not confirmed as the cause of the boiling.** The missing fixed point is
real by construction, and a floor shows in the curve. But the per-step motion it produces near rest is 2-3 orders
of magnitude below the boiling, and the history reset, named as a cause, enlarges it. If the boiling grows from
this floor, the growth comes from multi-frame amplification (the round-6 reading: unconverged long-wavelength modes
plus the non-convex density term). The decisive test is the 600-frame agitation from eps = 1e-5 on a converged
relaxation: the `r5-equilibrium` job (1,000-iteration exact steps on a 5090), written but not queued.

## 2-4. History reset, residual gate, and the full grid in the upgraded bench

These were not run locally: one 10 s K3 run costs about 4-5 min on the shared laptop GPU, and up to 8 min with
obstacles. Fleet inference jobs, written but **not queued**: the coordinator held them, first for the round-6
decision and then for the peer-review rule. Their command lines are in the round-5 agent's report.

- `r5-grid-e5`: e5-b3-long x {plain, reset, gate4, gate8, gate4n} x {no limiter, fluct} x K {3, 5} x {dam break,
  pool, drop, wave tank}, 10 s;
- `r5-wave-ref`: e5-b3-long at K 20 / 50 + J1 on the wave tank and the U-tube, as the transmission reference.

Functional check of the new scene metrics (e5-b3-long, K3+J1, k = 500 m^2/s^2, 2.5 s, a stiffness the model was not
trained at):

- U-tube: the levels cross at 1.3 s with 15% overshoot; mean |d| over the tail is 0.11 m.
- Wave tank: near-paddle amplitude 8.4 cm, mid-tank 2.3 cm (transmission 0.28), mid-tank mean level 0.289 m. These
  gauges have only 0.5 s of data (from 2.0 s), so they check that the code runs, not the physics.
- Both scenes agitate at 0.6-0.7 m/s with the levels inflated by 6.5-6.9 cm (height_plus).

## Round 7 additions (2026-12-14)
- **Substep control** (Astra round 7 §5.6): `energy_bench.py --substeps N` runs N steps of dt/N per 60 Hz frame at
  the same physical k and wall stiffness. Queued: `r7-sub1` (1×K5+J1), `r7-sub2` (2×K2+J1) and `r7-sub4` (4×K1+J1)
  on e5-b3-long, on the dam break, pool and wave tank.
- **Close-out and ablation** (queued, design in review/force-features-design.md): `r6a-k500`, plus the matched
  ablation `ffA-plain` / `ffB-basic` / `ffC-full` with `--residual-gate 4`.
