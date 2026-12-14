[assistant]
I’ll check the benchmark, solver, and timing code against the reported results.

[assistant]
The speed test used two levels. I’ll check the saved three-level rollouts directly.

[assistant]
The CPU trace showed zero zoom iterations. I’ll verify that on CUDA.

[assistant]
I’ll show how the spray threshold changes the result.

[assistant]
CUDA confirmed the line-search bug. I’ll check whether the learned steps add energy.

[assistant]
I’ll stop my duplicate GPU check and prioritize the follow-ups.

[assistant]
**Verdict: promising inference performance, but the physics quality is still unproven.** I would continue the experiment, but shift the remaining compute toward identifying the error source rather than broad architecture searches.

I inspected the implementation, reanalyzed the saved trajectories, and reproduced the L-BFGS failure on both CPU and CUDA. There are several important findings.

**1. The reference bug is worse—and simpler—than reported**

Your explanation of the strong-Wolfe failure is incorrect for the installed PyTorch version.

In [solver.py:216](../sim/solver.py:216), you set `max_iter=1` without specifying `max_eval`. PyTorch 2.14.1 consequently assigns `max_eval=1`, consumes that evaluation on the initial closure, and passes **`max_ls=0`** to the line search.

I instrumented it directly on your CUDA device:

- Original, 60 Hz: initial trial `5.03e-8`, accepted step **zero**.
- With `max_eval=26`: accepted `2.19e-8`, energy **2246 → 504**.
- Same failure and recovery at 120 Hz.

There were no 25 zoom iterations. Your retraction is correct, but the causal diagnosis is not. Rerun the original solver with an adequate evaluation budget as an independent baseline.

Two more reference problems:

- [ref60c.py:11](../runs/debug/ref60c.py:11) measures displacement **from the initial guess**, not the previous physical position. Your five-spacing observation is a large optimizer correction, not directly particle speed.
- The reference freezes neighbors with a three-spacing margin. Once two particles each move beyond 1.5 spacings, completeness is no longer guaranteed. Missing interactions can make the optimizer minimize the wrong energy.

My six-step CPU reproduction reached only 1.53 spacings of correction at step index 5, versus your reported five. Investigate numerical sensitivity.

**2. The benchmark has substantial blind spots**

I verified the 4.3% hypothesis from the saved v7 trajectories. Excluding frame zero, peak compression becomes:

- K3: **4.75%**
- K5: **2.80%**
- K10: **0.88%**

The apparent floor was hiding a meaningful convergence trend.

Other concerning findings:

- The jittered initialization stores approximately **1.21 J/kg of density potential**, versus 3.91 J/kg gravitational potential. This is a substantial artificial energy reservoir, not innocuous symmetry breaking. Benchmark 0%, 1%, 5%, and relaxed jittered starts.
- Front arrival uses the single furthest particle. K5 arrives at 0.65 s, but takes **1.083 s** for 5% of the mass to cross that threshold.
- K5's last-second average signed p99 compression is negative. Low compression can simply mean excessive expansion.
- The equilibrium mean height of a uniformly settled column is approximately **0.10 m**. Height 0.18 at two seconds is not intrinsically good or bad without the reference trajectory.

Measure bulk density deficit, largest connected-component mass, mechanical energy versus time, velocity percentiles, mass-front trajectory, wall accumulation, and resting-pool drift. Use at least five paired evaluation seeds across all five scene families, plus 20-second stability tests.

**3. The speed comparison is not yet apples-to-apples**

The PTX engine [explicitly requires two levels](../engine/engine.py:74). Your quality leader has three.

Furthermore, 10K K5's 2.52 ms is the best repeat; the [recorded median](../engine/bench_results.json:103) is **3.06 ms**, or 77% of budget. Measure the winning checkpoint at 10K, including p95/p99 during impacts and concurrent rendering.

**4. Energy versus optimizer**

The density-to-inertia stiffness ratio rises from 3,000 to approximately 33,333 at 60 Hz. Difficult conditioning is expected. Nonconvergence alone does not indict the energy.

Build a trustworthy reference cheaply:

- Select 20–30 frozen states spanning release, impact, rebound and settling.
- Run float64 preconditioned L-BFGS with valid neighbor sets, checking gradient residuals, not merely energy stagnation.
- Cross-check difficult states using damped Gauss–Newton PCG and stiffness continuation to the original stiffness.
- Record convergence status and reject failed references. Your current cache discards divergence status.
- Compare against substepped integration and DFSPH for physical plausibility, not as exact solutions of the same discrete objective.

If converged 60 Hz solutions spray badly, investigate discretization and energy. If not, focus on optimization.

**5. Why scratch and three levels might win**

Longer steps demand larger, more spatially coherent pressure corrections. A 200 Hz model may have learned conservative scales and local corrections inappropriate at 60 Hz.

But your comparison simultaneously changes initialization, learning rate, training duration, stiffness curriculum, particle cap and timestep distribution. **Neither causal claim is established.** The 64-spacing level may effectively broadcast global information across the entire benchmark column.

**6. Ranked fixes**

1. **Two 120 Hz substeps with K2–3 each.** Test immediately at matched measured cost.
2. **Learned initialization**, predicting a bounded correction to the existing adaptive guess.
3. **Explicit coarse pressure correction**, targeting low-frequency residuals.
4. **Final-iterate normalized preconditioned residual loss**, alongside energy; avoid raw gradient norms.
5. **One or two damped classical finishing sweeps.** Measure actual improvement per millisecond.
6. More training iterations than inference: secondary priority.
7. Two-sided pressure/cohesion: last resort. It can suppress legitimate free surfaces and mask optimizer errors.

**7. Next 12 runs**

Use the leader's settings unless explicitly varied. Correct the training/evaluation wall-stiffness mismatch first: [train.py:44](../sim/train.py:44) leaves `wall_ratio` unscaled, whereas evaluation scales it.

| Runs | Experiment |
|---|---|
| 1–2 | Matched two-level scratch versus 200 Hz initialization, 8K, identical schedule |
| 3–4 | Matched three-level scratch, two additional seeds |
| 5–6 | Three-level width 48 and 64 |
| 7 | 120 Hz, budgets 2/3/4 |
| 8 | 60 Hz only, budgets 3/5 |
| 9 | Learned warm start |
| 10 | Energy plus normalized terminal residual |
| 11 | Training with a classical finishing sweep |
| 12 | Coarse residual correction |

The existing leader's training log reports only 640.5 seconds. At the stated rental rates, reserve roughly 30% of remaining money for references, evaluation and replication rather than consuming it all on training.

**My primary recommendation:** establish a quality-versus-milliseconds frontier against a validated reference. The most informative result now would be whether two smaller substeps outperform five learned iterations at 60 Hz for the same frame cost. That could change the entire optimization strategy.
