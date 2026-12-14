[assistant]
I’ll read the files in order, without running project code.

[assistant]
I’ll check the physical energy terms and fleet recipes.

[assistant]
The saved results show a gap between reported speed and what the limiter guarantees. I’ll check the energy argument against that gap.

[assistant]
# Research recommendation — Batch 6

**Keep the limiter. Don't declare the energy problem solved. Don't go straight to full 3D yet.**

My recommendation is to spend the next batch on changing **what the learned optimizer is allowed to do**, rather than giving the existing optimizer more opportunities to learn the same objective.

The current results suggest a structural problem, not simply insufficient training. The network is very good at reducing the incremental potential. That is not equivalent to producing a physically acceptable time step.

There is also a particularly important interaction between your energy formulation and gradient normalization that I think explains why some of the training interventions have had so little effect.

## 1. Where I would spend the money

You have **$38.80 remaining**. I would allocate it approximately as follows. These are spending ceilings, not estimates of rental prices.

| Priority | Investigation | Allocation | Expected value |
|---|---|---:|---|
| 1 | Limiter validity, splash preservation, energy accounting | $2.00 | Extremely high |
| 2 | Near-equilibrium stability by construction | $5.00 | Extremely high |
| 3 | Work-aware training and step acceptance | $5.00 | Very high |
| 4 | Random obstacle and material training | $6.00 | Very high |
| 5 | Material physics and classical controls | $4.00 | High |
| 6 | Replication of winning configurations | $5.00 | High |
| 7 | Batched slices and native 3D feasibility | $4.00 | Moderate |
| Reserve | Follow whichever experiment changes the picture | $7.80 | — |

The saved `e5-b3-long` training log reports **1,052.9 seconds for 30K updates**, about 17.5 minutes. Six comparable training experiments would consume approximately 1.75 aggregate GPU-hours before evaluation and additional loss overhead.

That makes targeted architecture experiments quite affordable. I would not spend the reserve on another broad sweep of terminal weights, learning rates or training horizons.

---

# 2. The limiter

## Is it principled or cheating?

**It is a legitimate numerical stabilization technique, but the current implementation is not a physically valid energy guarantee.**

There are three different claims here:

- A velocity projection can make an approximate numerical simulator more stable. **Yes.**
- Your current projection guarantees that mechanical energy never increases. **No.**
- A good result after projection demonstrates that the learned optimizer has learned dissipative dynamics. **No.**

For a game, the first claim may be sufficient, provided the resulting dynamics pass the right tests. For the paper, keep the learned solver and its stabilization mechanism clearly distinguished.

### The existing benchmark exposes a problem with its own success metric

I inspected the corrected `fix-limit2.jsonl`, rather than the invalidated first limiter experiment.

| c3-2lvl | Dam agitation | Pool agitation | Drop agitation |
|---|---:|---:|---:|
| K3 + limiter | 0.602 | 0.000 | 0.008 |
| K3 + limiter + 0.99 | 0.016 | 0.000 | 0.006 |
| K3 + J1 + limiter | 0.082 | 0.006 | 0.008 |
| K5 + limiter | 0.354 | 0.001 | 0.242 |
| K5 + limiter + 0.99 | 0.124 | 0.001 | 0.184 |

All values are m/s, measured over the final three seconds.

Two observations:

1. **K3 + J1 + limiter without damping is particularly interesting.** It meets the agitation target on all three scenes in this run. I would prioritize evaluating its early motion.
2. A K3 pool reporting exactly zero agitation does not necessarily mean its particles stopped moving.

The second observation follows from the implementation in [energy_bench.py:76](sim/energy_bench.py:76).

The algorithm commits positions, reconstructs velocities, and then potentially sets those velocities to zero. Consequently:

\[
v_{n+1}\ne\frac{x_{n+1}-x_n}{\Delta t}.
\]

A solver could rearrange the particles every frame, report zero velocity every frame, and score perfectly on agitation.

**Add a second agitation metric immediately:**

\[
A_{\text{position}} =
\sqrt{\operatorname{mean}_{n,i}
\left\|\frac{x_i^{n+1}-x_i^n}{\Delta t}\right\|^2}.
\]

Report both position-derived and stored-velocity agitation. Their difference measures how much motion the stabilization is concealing.

### The limiter is not actually monotone

At [energy_bench.py:85](sim/energy_bench.py:85), the algorithm computes:

\[
T_{\text{allowed}}=\max(0,E_n-U_{n+1}).
\]

If the proposed positions alone have more gravitational potential energy than the entire previous energy budget, even zero velocity cannot satisfy the constraint.

That is not merely theoretical. The saved K3 + J1 + limiter pool result still reports **0.0718 J/kg of cumulative positive energy increments**.

Log the infeasible-step frequency and magnitude separately from floating-point noise.

---

## What energy should actually be controlled?

The paper's Section 7 needs a correction. In particular, I would not retain the unconditional statement that implicit Euler dissipates and therefore any observed mechanical-energy increase is solver error.

For the current non-augmented model, define:

\[
H(x,v)=
\sum_i m_i\left(\frac12\|v_i\|^2+gy_i\right)
+U_{\text{density}}(x)
+U_{\text{wall}}(x)
+U_{\text{interface}}(x).
\]

Divide by total mass for J/kg reporting.

The three stored potentials are already implemented in [fluid.py:324](sim/fluid.py:324).

Do **not** include the incremental inertia term or viscous dissipation as stored energy.

This distinction matters because:

- A compressed fluid can legitimately turn stored pressure energy into kinetic energy.
- A compressed wall contact can legitimately rebound.
- A jittered pool can contain stored energy even when its velocities are zero.
- A lighter material rising is not itself evidence of energy injection.
- Implicit Euler's usual simple dissipation argument requires structural conditions that your nonlinear particle potential does not automatically satisfy.

Energy-preserving and energy-dissipating integration are established numerical design problems; discrete-gradient methods are one relevant example of enforcing the desired energy identity directly. ([arxiv.org](https://arxiv.org/abs/math-ph/9805021?utm_source=openai))

I would track **both** the existing mechanical proxy and full stored energy. The proxy remains valuable for detecting visually objectionable boiling.

The exact control file was still empty in the local results I inspected, so the exact solver's 10-second energy behavior remains unverified here.

---

## A better limiter, in implementation order

### Version A — Preserve bulk momentum

**Implement this first.**

Instead of scaling absolute velocities, scale deviations from the mass-weighted center-of-mass velocity:

\[
\bar v=\frac{\sum_i m_i v_i}{\sum_i m_i}
\]

\[
v_i'=\bar v+\alpha(v_i-\bar v).
\]

Decompose kinetic energy into bulk and relative components:

\[
T=T_{\text{bulk}}+T_{\text{relative}}.
\]

Then:

\[
\alpha =
\min\left(
1,
\sqrt{
\frac{\max(0,H_n+W_{\rm ext}-U_{n+1}-T_{\text{bulk}})}
{T_{\text{relative}}+\epsilon}
}\right).
\]

Use consistent total-energy units throughout.

This preserves the proposed total linear momentum while dissipating relative motion. It does not repair incorrect momentum already introduced by the solver. If bulk kinetic energy itself exceeds the budget, the projection is infeasible and needs a fallback.

The existing limiter artificially damps legitimate translation. This replacement considerably reduces that problem.

A later refinement can preserve the rigid rotational component as well, so that a coherent vortex is not mistaken for particle noise.

**Test:** Give a freely moving block a uniform horizontal velocity of 2 m/s. Before it touches anything, its horizontal momentum should remain constant. Repeat with different vertical velocities and jitter levels.

### Version B — Dissipate the noisy component first

For game quality, this is potentially the best version.

Decompose the velocity into:

- Coherent motion: the local flow.
- Incoherent motion: differences from that flow.

Remove energy preferentially from the second.

Do not simply subtract an arbitrary smoothed velocity and assume the decomposition is orthogonal. A practical implementation is to construct a local mass-weighted mean on nonoverlapping coarse cells, which gives an exact kinetic-energy decomposition within each cell.

Use **one global energy deficit** to determine the degree of attenuation of those local fluctuations. This avoids requiring every cell to conserve energy independently.

I would test cells of 2, 4 and 8 particle spacings.

This should protect:

- The traveling dam-break front.
- Coherent falling sheets.
- Large waves.
- Jets.
- Bulk advection.

Isolated particles should not be classified as noise merely because they are isolated.

**Do not enforce independent per-cell energy monotonicity.** Waves transport energy between cells. A receiving cell is supposed to gain energy.

Separate genuinely disconnected bodies of fluid into independent budgets where possible. The two chambers in `honey_water` are an especially useful test: boiling honey should not brake the water in the other chamber.

### Version C — Position-consistent acceptance

This is my preferred research solution.

Given a proposed final position \(x^*\), consider:

\[
x(\alpha)=x_n+\alpha(x^*-x_n)
\]

\[
v(\alpha)=\frac{x(\alpha)-x_n}{\Delta t}.
\]

Evaluate the actual physical energy at that candidate, including nonlinear stored potentials.

Accept the largest tested \(\alpha\) satisfying the energy budget and geometric constraints.

A practical bounded schedule would test:

\[
\alpha\in\{1,\ 0.75,\ 0.5,\ 0.25,\ 0\}.
\]

For an unforced, static scene, the unchanged position and zero velocity provide an energy-feasible emergency fallback. They are not a good physical solution, so count every such event as a quality failure.

I would first try a Jacobi-corrected proposal before reducing the whole displacement. A classical correction may repair a small area of compression without slowing the entire fluid.

This is more expensive than velocity scaling, but it fixes the inconsistency between displayed motion and reported kinetic energy.

**Never assume a Jacobi step is automatically safe.** Evaluate its resulting energy. Likewise, an exact solve is an offline diagnostic, not an acceptable runtime fallback at your measured costs.

For PTX, keep the entire decision on the GPU with a bounded execution schedule. No host synchronization or per-frame CPU decision.

---

## External work

The correct constraint is:

\[
H_{n+1}\le H_n+W_{\text{external}}+\epsilon.
\]

The external-work ledger should be explicit, rather than inferred from whatever energy the network happens to produce.

| Interaction | Energy accounting |
|---|---|
| Gravity | Already included through gravitational potential. Do not add it again. |
| Static walls | Zero external work; retain their stored contact energy. |
| Player impulse | Exact kinetic-energy difference immediately before and after the deliberately applied impulse. |
| Moving paddle | Work from the paddle's contact impulse dotted with its prescribed velocity, or a consistent discrete moving-boundary potential-work calculation. |
| Dynamic dropped object | Include the rigid body's translational, rotational and gravitational energy in the combined system. |
| Prescribed falling object | Treat it as an external actuator and measure its work. |
| Drain and inlet | Energy of inserted fluid minus energy of removed fluid, including changes to stored interaction energy. |
| Viscosity | Dissipation, not externally supplied energy. |

The recycler in [scenarios.py:250](sim/scenarios.py:250) makes the inflow case particularly straightforward: measure the energy immediately before and after the recycling operation.

The existing `drop` energy benchmark is different from a rigid body entering the tank. Its falling liquid is already present at frame zero. No continuing external-work allowance is necessary.

For a moving obstacle represented by a potential \(U(x,q)\), one consistent splitting is to move its prescribed pose first and compute:

\[
W_q=U(x_n,q_{n+1})-U(x_n,q_n).
\]

Then solve the fluid against the new pose. Include all pose-dependent terms, including density wall fill, and handle hard contact impulses consistently. Do not additionally count the same boundary work through a second method.

---

## Is 0.99 damping too much?

Potentially, yes.

At 60 Hz:

\[
0.99^{60}=0.547.
\]

That corresponds to a velocity half-life of approximately **1.15 seconds**, even if the water is moving perfectly coherently.

| Damping per step | Velocity retained after 1 s | Velocity half-life |
|---|---:|---:|
| 0.990 | 54.7% | 1.15 s |
| 0.995 | 74.0% | 2.30 s |
| 0.998 | 88.7% | 5.77 s |
| 0.999 | 94.2% | 11.55 s |

The 0.99 result is impressive as a stabilization baseline. I would be reluctant to make it the default for water.

If damping remains necessary, specify it as a physical-time rate:

\[
d(\Delta t)=e^{-\gamma\Delta t}.
\]

Then the appearance remains consistent when the simulation rate changes.

---

# 3. Removing injection by construction

This is where I think the most valuable experiment lies.

## The network has no enforced equilibrium

Look at [optimizer.py:176](sim/optimizer.py:176) and [optimizer.py:245](sim/optimizer.py:245).

The network receives approximately:

\[
\left[
\frac{g}{\operatorname{RMS}(g)},
\frac{g_{\text{prev}}}{\operatorname{RMS}(g)},
\frac{\Delta x_{\text{prev}}}{s_{\text{controller}}}
\right].
\]

It outputs a bounded direction multiplied by a learned, persistent step scale.

Consider two similar configurations:

- One has a residual gradient of magnitude 100.
- One has a residual gradient of magnitude 0.0001.

After normalization, they can look virtually identical to the network.

Nothing in the architecture requires its output to shrink with the absolute physical residual. Nothing requires a zero update at equilibrium when the history is nonzero.

Additionally, its controller and update history survive physical time steps.

**My hypothesis:** the optimizer can settle into a nonzero numerical limit cycle. It repeatedly makes corrections appropriate to the normalized residual pattern even when the absolute correction needed has become negligible.

That would be consistent with the observation that increasing K to 10 or 20 does not reliably eliminate boiling.

It is a hypothesis, not yet a demonstrated cause.

## Run the equilibrium test before training

Take a well-relaxed pool from the exact solver.

Set its physical velocities to zero, and evaluate the learned optimizer under four conditions:

1. Existing history and scale.
2. Zero gradient/update history, retained scale.
3. Reset scale, retained gradient/update history.
4. Reset both.

Measure the first proposed update, final displacement, subsequent 600-frame agitation and energy.

Also construct perturbations of the relaxed pool at:

\[
10^{-1},10^{-2},10^{-3},10^{-4},10^{-5}
\]

particle spacings.

Plot proposed correction magnitude against perturbation magnitude.

A stable optimizer should approach zero correction as the perturbation approaches zero. A horizontal floor in that curve would be strong evidence for the hypothesis.

A perfectly regular lattice is not necessarily a hydrostatic equilibrium, so use an actually relaxed state.

---

## Architecture experiment A — Residual-gated update

**This is my highest-priority new training run.**

Keep the existing GNN unchanged. Compute the already available Gauss–Newton diagonal:

\[
D=\operatorname{diag}(H_{\text{GN}}).
\]

Define the approximate required correction:

\[
q_i=D_i^{-1}g_i.
\]

Let the network propose its normal update \(u_i\). Change the final update to:

\[
\Delta x_i =
u_i
\frac{c\|q_i\|}
{\sqrt{\|u_i\|^2+c^2\|q_i\|^2+\epsilon^2}}.
\]

Start with \(c=4\).

Apply the existing smooth move truncation afterward.

Properties:

- The network retains freedom to choose correction direction.
- There is a physical scale for how far it may move.
- The update approaches zero with the residual.
- History cannot produce a finite update at zero residual.
- The change does not require increasing GNN width.

A strict per-particle gate could suppress useful long-range pressure corrections at locally quiet nodes. Therefore, test a second variant using a neighborhood RMS of \(q\) rather than strictly individual magnitudes.

For the gate-only experiment, detach the diagonal and residual when differentiating the update. The current training loop already treats the input gradient as detached.

**What this guarantees:** a fixed point at zero residual.

**What it does not guarantee:** energy monotonicity or convergence from arbitrary states.

That distinction matters. This is an attempt to eliminate the source of persistent motion, not an energy theorem.

### Cheapest preliminary experiment

Apply the gate at inference to an existing checkpoint with:

- \(c=2\)
- \(c=4\)
- \(c=8\)
- \(c=16\)

No retraining initially.

If the still pool improves substantially without ruining the dam break, train the network with the gate enabled.

---

## Architecture experiment B — Learn a preconditioner instead of an arbitrary displacement

The more principled alternative is:

\[
\Delta x=-P_\theta(g,\text{history},\text{graph})g,
\]

where \(P_\theta\) is positive definite.

An inexpensive first version could use:

\[
\Delta x_i =
-\alpha_i D_i^{-1}g_i,
\qquad
\alpha_i\in[0.01,1.5].
\]

The GNN predicts the relaxation factor rather than a free displacement.

A more expressive variant predicts a small positive-definite \(2\times2\) matrix per particle:

\[
P_i=D_i^{-1/2}(L_iL_i^\top+\epsilon I)D_i^{-1/2}.
\]

This guarantees a descent **direction**:

\[
g^\top\Delta x<0
\]

for a nonzero gradient, before other projections.

It does not guarantee that a finite step decreases the objective, and a local preconditioner might lose the multiscale model's ability to transmit pressure efficiently. That is why I rank it below residual gating.

The payoff, if it works, is a learned optimizer that cannot invent an arbitrary motion at its stationary point.

---

## The training-loss issue that matters most

Your current loss is effectively:

\[
L=\Phi(x_{\text{proposed}}),
\]

where \(\Phi\) is the incremental potential.

That is evaluated **before the accepted-state clamp**, at [solver.py:162](sim/solver.py:162).

The candidate is then detached. Furthermore, [train.py:267](sim/train.py:267) applies `--train-jacobi` under `torch.no_grad()` after the optimizer update.

This means:

- Longer horizons change the distribution of states encountered.
- They do not backpropagate the consequences of energy injection through hundreds of physical steps.
- Training with a Jacobi finish changes subsequent states.
- It does not directly differentiate the quality of the Jacobi-finished proposal.

`ScaleSegments` is implemented in the correct order relative to `NormalizeSegments`. But it only changes the importance of existing gradient directions.

It does not change what those directions are trying to accomplish.

### Why simply adding an energy-rise penalty may disappoint

For a stationary fluid with zero previous velocity, no viscosity and fixed walls:

\[
\Phi(x')=H\left(x',\frac{x'-x_n}{\Delta t}\right)+\text{constant}.
\]

This follows directly by expanding the inertial target's gravity term.

Therefore, adding a hinge penalty on positive physical-energy changes at rest can produce a gradient parallel to the existing objective's gradient.

Your `NormalizeSegments` then normalizes away that additional magnitude.

**This is a reason not to spend a whole batch on scalar energy-loss multipliers.** At rest, they may add almost no new optimization information.

---

## Training experiment C — Penalize signed residual work

Instead of only measuring residual magnitude, ask whether the residual is doing positive work on the proposed motion.

Let:

\[
r=\nabla\Phi(x')
\]

be the terminal residual, and:

\[
d=x'-x_n.
\]

Define:

\[
W_{\text{res}}=r^\top d.
\]

For the non-augmented formulation, the physical energy balance can be written as:

\[
\Delta H =
r^\top d
-\frac12\|v'-v_n\|_M^2
-2R_{\text{visc}}
-B_U(x_n,x').
\]

Here \(R_{\text{visc}}\) is the incremental viscous term and:

\[
B_U=
U(x_n)-U(x')+\nabla U(x')^\top d.
\]

For a convex potential, \(B_U\ge0\). Your nonlinear potential need not satisfy that everywhere. Therefore, signed residual work is an informative diagnostic, not an unconditional energy certificate.

The useful part is that **residuals doing negative work are less concerning than residuals driving the fluid in its direction of motion**.

### Concrete 30K-step recipe

Use the `e5-b3-long` architecture and physical training distribution.

For terminal iterations:

1. Construct the proposed position.
2. Evaluate a fresh terminal gradient using valid neighbors.
3. Compute signed residual work, with per-particle contributions.
4. Penalize positive contributions, normalized by a physical energy scale.
5. Retain the original incremental potential objective.
6. Use a terminal weight of 4, not 16.

One starting loss is:

\[
L_{\text{terminal}}=
\Phi(x')
+\lambda\sum_i
\max(0,r_i^\top d_i).
\]

Start with \(\lambda=0.25\), then test 1 only if it provides useful changes.

Use a differentiable terminal gradient for this experiment; otherwise the derivative omits the curvature contribution. The current `energy_and_gradient()` implementation detaches the gradient, so it cannot simply be reused unchanged.

Instrument the cosine similarity between the original and auxiliary gradients. If they are almost parallel, the auxiliary objective is adding little after normalization.

Per-particle positive work is a deliberately conservative regularizer: legitimate energy transfer can also be positive locally. Compare against the episode-level variant and reject it if the front propagation slows substantially.

### What would actually guarantee no injection?

A learned proposal followed by **physical-energy-constrained acceptance**, with an energy-feasible fallback.

No ordinary finite training loss can guarantee passivity on unseen states. Neither does the residual gate, positive-definite preconditioning, nor incremental-potential descent by itself.

My preferred final architecture is therefore:

**Residual-gated learned optimizer → bounded classical repair → verified physical step acceptance.**

The objective is for the acceptance mechanism to intervene progressively less often as training improves, rather than to remove it for aesthetic reasons.

---

# 4. Out-of-distribution scenes

## The cheapest path is already partially implemented

The current training code supports:

```text
--scenarios obstacles,mass --scenario-probability 0.5
```

At [train.py:81](sim/train.py:81), obstacle and mass generation are sampled independently.

At probability 0.5, the expected scene mixture is:

| Training scene | Probability |
|---|---:|
| Ordinary | 25% |
| Obstacles only | 25% |
| Multiple materials only | 25% |
| Both | 25% |

That is a usable first experiment without changing the network.

However, I would train **obstacles alone first**, so the result is interpretable.

## Obstacles: fix contact representation before adding many features

The current solver already supplies obstacle information indirectly through the gradient and the wall-fill energy. Start there.

But there is a structural issue worth testing: the particle neighborhood graph is based on Euclidean distance, not whether a solid lies between particles.

Two particles on opposite sides of a sufficiently thin wall can interact through:

- Density evaluation.
- Viscosity.
- Graph message passing.
- Coarse-grid aggregation.

The training generator's minimum obstacle thickness helps, but a real gallery can still produce problematic configurations around thin walls and corners.

Additionally, a particle crossing completely through a wall in one step can end outside the obstacle and evade an endpoint-only SDF projection.

**Test before training:**

- Two adjacent chambers, one violently disturbed and one resting.
- A narrow pipe with horizontal and diagonal orientations.
- A high-speed stream striking a thin wall.
- A stationary pool touching an inclined obstacle.

Measure leakage, transmitted momentum, penetration, and energy injection.

If random obstacle training fails, I would add exactly these initial conditioning features:

\[
[d_{\text{solid}}/s,\ n_x,\ n_y,\ \max(C,0)].
\]

Clip normalized distance to a small neighborhood around the solid. Include relative boundary velocity when introducing moving obstacles.

Do not make the network discover contact geometry from normalized gradients if the first training run demonstrates that it is insufficient.

---

## Oil and water: this is not just an optimizer problem

There is an important detail at [scenarios.py:198](sim/scenarios.py:198):

```python
IMMISCIBILITY = 0.0
```

The model has no explicit interfacial energy enabled.

It does have different masses:

| Material | Relative mass | Viscosity override |
|---|---:|---:|
| Water | 1.0 | None |
| Oil | 0.8 | None |
| Honey | 1.4 | 40/s |

Unequal mass can generate buoyancy-driven stratification through the shared volume constraint. But it does not independently impose a clean, persistent oil-water interface.

The oil-under-water configuration is also gravitationally unstable and benefits from a perturbation that gives the instability a direction.

Before paying for new training:

1. Run a small, well-converged classical oil-water solve with the existing energy.
2. Repeat with the mixed-column initial state.
3. Repeat with a small controlled interface perturbation.
4. Sweep the existing immiscibility parameter at `0`, `0.001`, `0.003` and `0.01`.

Treat the last values as exploratory. The actual interfacial stiffness is multiplied by the density stiffness, so even a small coefficient can be significant.

Measure:

\[
S(t)=\bar y_{\text{oil}}-\bar y_{\text{water}}
\]

alongside unlike-material neighbor fraction, interface thickness, compression and void formation.

**If the converged physical model cannot separate the materials, do not expect optimizer training to fix that honestly.**

A further reason to replace the current limiter here: an unweighted mean-height energy budget is wrong for unequal masses. Oil and water may exchange vertical positions without appreciably changing unweighted mean height, despite releasing gravitational energy.

---

## Honey and water: your training distribution does not include honey

At [scenarios.py:292](sim/scenarios.py:292), `random_materials()` only chooses water and oil.

The normal viscosity training distribution in [train.py:94](sim/train.py:94) covers 0.1–10/s when enabled.

Honey is at 40/s.

Consequently, even a completed `--scenarios obstacles,mass` run does not teach the network the honey regime.

There is also a modeling distinction: the existing viscosity term penalizes **relative displacement of neighboring particles**. It does not resist uniform translation. A translating block of honey should not necessarily move much slower than water until substantial shear develops.

I would add a separate material training flag supporting:

- Particle mass ratios from 0.7 to 1.5.
- Viscosity rates sampled logarithmically from 0.1 to 100/s.
- Water-water, oil-water, honey-water and same-material controls.
- Matched geometry with different viscosities.

For explicit conditioning, add:

\[
[\log m_i,\ \log(1+\nu_i\Delta t)].
\]

Also check a concrete inconsistency before relying heavily on Jacobi finishes for mixed viscosities: [fluid.py:341](sim/fluid.py:341) uses the average pair viscosity, whereas [fluid.py:412](sim/fluid.py:412) uses the individual node viscosity for the approximate diagonal. The PTX implementation mirrors this approximation. It matters at mixed-material interfaces.

**Material test:** impose an identical initial shear profile in water and honey, then measure the decay of relative velocities. This isolates viscosity much better than watching two dam breaks.

---

# 5. Is cross-hatched 2D a dead end?

**As a representation of general 3D fluid: yes, eventually. As a game-specific surface simulation: absolutely not.**

The existing cross-hatch implementation is more interesting than simple stacked slices. It exchanges vertical velocity and responds to differences in water-column height at crossings.

But [pool3d/kernels.cu:223](pool3d/kernels.cu:223) also reveals its fundamental limitation: the head correction adds vertical velocity from the height difference. It is not transferring a conserved amount of water between intersecting walls.

A cross-hatch can communicate a wave without necessarily communicating mass correctly.

Each slice retains its particle population. That creates invariants that real 3D water does not have.

This becomes problematic for:

- Oblique currents.
- Flow splitting around an object.
- Draining from a localized hole.
- Rotational vortices.
- Localized displacement that must spread through depth.
- Detached sheets and droplets.

There is an additional energy concern: the head-difference kick can introduce kinetic energy when both intersecting columns have zero velocity. Unless the corresponding potential decrease is accounted for, the coupling itself can become an energy source even with perfect individual slice solvers.

## Give it one serious attempt

Three changes:

1. **Batch all slices into one segmented GPU execution.** Do not merely launch six independent simulations on six streams. Your measured small-N regime is latency-bound.
2. **Replace unconstrained crossing kicks with a work-accounted coupling.** Use symmetric momentum exchange for velocity blending and explicitly account for the potential associated with surface-height differences.
3. **Hold total particle count constant.** Compare 6 × 1,800 parallel slices against approximately 5 × 1,100 plus 5 × 1,100 cross-hatched slices.

The existing [crosstest.py:1](pool3d/crosstest.py:1) is already a good starting point. Extend it to measure 45-degree wave propagation, not just x and z.

A cross-hatch could produce equal x/z wave radii while still producing a visibly diamond-shaped wavefront.

My proposed acceptance gate:

| Test | Target |
|---|---:|
| Crest-radius anisotropy over 8 directions | <10% |
| Unforced agitation after 10 s | <0.1 m/s |
| Net unexplained energy growth | Comparable to the numerical control |
| Diagonal transport | No obvious axis locking |
| Full simulation incl. coupling, p95 | <4 ms |

If it fails after one focused implementation pass, stop expanding the cross-hatch physics.

## A different fake-3D architecture I would consider

For a pool specifically, I would seriously consider making a **2D horizontal height-and-momentum field** the authoritative representation of the bulk water.

Let that field carry:

- Water volume.
- Horizontal momentum in both directions.
- Long-range wave propagation.
- Rigid-body displacement.
- Shorelines.

Use the learned particle simulation only where the height representation breaks down:

- Impact zones.
- Breaking waves.
- Splash crowns.
- Waterfalls.
- Detached droplets.

That is a different division of labor from simulating a whole pool with parallel world sheets. It sacrifices some generality but makes much more sense for a 4 ms game budget.

---

## Native 3D cost

Here is the first-order estimate I would use.

Your 2D kernel radius is 2.6 spacings:

- The regular 2D lattice has 20 neighbors inside the kernel.
- The equivalent regular 3D lattice has **80 neighbors**.

That is a roughly fourfold increase in neighborhood work.

It does not mean the entire solver becomes four times slower. The dense per-particle MLP arithmetic need not increase by four merely because the graph has more edges.

However, the existing PTX engine has a maximum of **64 neighbor slots**, so a literal 3D translation would already overflow on an ordinary interior lattice. The storage and gather strategy need redesign.

Using measured 2D medians from [ENGINE_LOG.md:269](engine/ENGINE_LOG.md:269), I would use a provisional 1.75–2.5× whole-step multiplier. This assumes that 25–50% of the effective cost scales with neighbor count and that the remainder stays approximately constant.

These are engineering estimates, **not measured 3D results**.

| Particles | Iterations | Measured 2D median | Estimated native 3D |
|---|---:|---:|---:|
| 10K | 3 | 1.04 ms | **1.8–2.6 ms** |
| 10K | 5 | 1.82 ms | **3.2–4.6 ms** |
| 10K | 6 | 2.17 ms | 3.8–5.4 ms |
| 50K | 3 | 4.82 ms | 8.4–12.1 ms |
| 50K | 5 | 8.37 ms | 14.6–20.9 ms |
| 50K | 6 | 9.89 ms | 17.3–24.7 ms |

This excludes rendering and potentially expensive additional acceptance passes. A naive dense 3D coarse grid could make things worse.

**My conclusion: native 3D at 10K and K3 is plausible enough to investigate now. Native 3D at 50K with the present architecture is not a 4 ms proposition.**

And 10K particles in 3D gives much less spatial resolution than 10K in 2D. A cubic volume at that count is only about 22 particles across.

### The cheapest native 3D experiment

Do not build a complete 3D trainer first.

Build a synthetic PTX throughput experiment using:

- 3D positions.
- A 3D neighborhood search.
- Approximately 80 active neighbors.
- The existing hidden width of 96, plus width 48 as an alternative.
- A 3D equivalent of the fine and post blocks.
- Occupied coarse cells only.
- Three iterations.

Measure 10K, 25K and 50K.

If the synthetic K3 path cannot fit in approximately **2.5–3 ms at 10K**, reconsider the architecture before spending money training it.

---

# 6. Batch 6 — Eight proposed runs

I would use the successful `e5-b3-long` recipe as the matched control. I verified its saved configuration: width 96, depth 1, weighted aggregation, levels 4/16, one coarse round, 8K maximum training particles, 60–120 Hz, budget 3, horizons through 2048, seed 317.

Use this common command from the `sim` directory:

```bash
python train.py \
  --steps 30000 \
  --width 96 \
  --depth 1 \
  --weighted \
  --levels 4,16 \
  --coarse-rounds 1 \
  --max-particles 8000 \
  --hz 60,120 \
  --budgets 3 \
  --horizons-max 2048 \
  --lr 3e-4 \
  --seed 317
```

Append the arguments specified for each experiment. Each output should have its own directory.

### Runs B6-01 and B6-02 — Supported now

**B6-01 — Obstacle generalization**

```bash
--output ../runs/b6-obs \
--scenarios obstacles \
--scenario-probability 0.5
```

Question: Does exposure to random SDF contacts solve the bulk of obstacle failures without changing the architecture?

Evaluate pipe, U-tube, hourglass and static sluice geometry before testing recycled or moving scenarios.

**B6-02 — Combined obstacle and mass generalization**

```bash
--output ../runs/b6-obs-mass \
--scenarios obstacles,mass \
--scenario-probability 0.5
```

Question: Can the existing normalized gradient representation generalize to varying inertial masses?

Evaluate ordinary scenes too, so the expanded distribution cannot quietly destroy the baseline.

These two runs require no new training flags.

### Runs B6-03 through B6-08 — New experimental flags required

The following flags are proposals, not currently implemented options.

| Run | Additional arguments | Purpose |
|---|---|---|
| **B6-03** | `--residual-gate 4` | Enforce vanishing updates near equilibrium. |
| **B6-04** | `--residual-gate 4 --gate-neighborhood 1` | Preserve nonlocal pressure corrections while enforcing a neighborhood-scale gate. |
| **B6-05** | `--terminal-weight 4 --terminal-work-loss 0.25` | Penalize residuals doing positive work. |
| **B6-06** | `--residual-gate 4 --terminal-work-loss 0.25 --terminal-weight 4` | Combine physical update scaling with work supervision. |
| **B6-07** | `--update-mode spd-jacobi` | Test learned positive-definite preconditioning instead of arbitrary directions. |
| **B6-08** | `--scenarios obstacles,mass --scenario-probability 0.5 --material-range broad --condition-physics` | Explicit obstacle, mass and viscosity conditioning, including honey. |

Use `--output ../runs/b6-03` through `--output ../runs/b6-08` respectively.

### Implementation requirements

| New flag | Implementation |
|---|---|
| `--residual-gate` | Apply physical correction cap after the learned update and before existing truncation. |
| `--gate-neighborhood` | Use neighborhood RMS preconditioned residual instead of strictly local magnitude. |
| `--terminal-work-loss` | Differentiable signed residual-work term on terminal candidates, with valid neighbors. |
| `--update-mode spd-jacobi` | Replace free displacement with an SPD-preconditioned gradient direction. |
| `--material-range broad` | Extend the training sampler beyond oil/water to cover high viscosity and density variation. |
| `--condition-physics` | Add normalized SDF, contact normal, compression, mass and viscosity features. |

Persist all new settings in checkpoint configuration. At present, `--terminal-weight` and `--train-jacobi` are passed through command arguments but are not explicitly added to the saved `CONFIG` dictionary. That makes later checkpoint comparisons harder than necessary.

**Do not launch all eight blindly.** Queue B6-01 and B6-02 immediately when ready, then make B6-03 the first architecture run. Use its 5K and 10K checkpoints to decide whether B6-04 should proceed.

I would also replace a weak experimental run with a second seed of whichever intervention wins if the first results warrant it.

---

# 7. The benchmark that decides the winner

This is arguably more important than the eight training experiments.

The current benchmark optimizes primarily for the final three seconds. That rewards a simulator that removes motion as rapidly as possible, whether the motion was legitimate or not.

Split the evaluation into three phases.

## Phase A — Motion fidelity, 0–2 seconds

Use the corrected exact reference cache already available for the dam break.

| Metric | Proposed acceptance criterion |
|---|---|
| First 5% of mass reaches far-wall region | Within 15% of reference |
| First surge peak height | Within 20% |
| Time of first surge peak | Within 0.10 s |
| Integrated kinetic energy during collapse | Within 20% |
| Return-wave timing | Within 20% |
| Mean-height trajectory | Comparable to reference |
| Compression | No substantial new impact spikes |

The exact first-particle arrival of 0.483 s is useful context, but measure bulk arrival from the cached trajectory before setting the bulk target.

For the drop, add maximum crown height, displaced water volume and first rebound timing.

Do not minimize spray during the first impact. Your exact reference already demonstrates that substantial transient fragmentation can be legitimate.

## Phase B — Settling, 7–10 seconds

Require each unforced scene independently to satisfy:

- Stored-velocity agitation below 0.1 m/s.
- Position-derived agitation below 0.1 m/s.
- Excess energy comparable to the validated exact control.
- No persistent increase in mean height.
- No continuing compression explosions.
- No motion hidden by repeatedly zeroing velocities.

Also report the raw, pre-stabilization energy change and the amount of energy removed by each stabilization operation.

A solver that generates 10 J/kg and discards 10 J/kg is not equivalent to one that generated nothing.

## Phase C — Forced and novel scenes

| Scene | Primary success metric |
|---|---|
| Pipe | Discharge rate and leakage |
| U-tube | Oscillation period, decay and final height difference |
| Sluice | Stable downstream flux |
| Weir | Sustained overflow without reservoir boiling |
| Fountain | Jet apex and uninterrupted flow |
| Wave tank | Wave amplitude, phase speed and decay after stopping the paddle |
| Oil/water | Density stratification and interface quality |
| Honey/water | Relative shear decay and spreading time |

For the fountain, the ideal ballistic height from its 2.8 m/s inlet velocity is approximately **0.40 m above the nozzle**, ignoring interactions and drag. A limiter that collapses the jet to a few centimeters is obviously failing, regardless of its excellent energy score.

Finally, measure runtime at the actual 10K deployment resolution, including all stabilization kernels, using median and p95 rather than just the minimum.

---

# 8. What I would do next, in order

1. **Evaluate K3 + J1 + limiter without damping.** The saved corrected results make this a better candidate than the averages suggest.
2. Add position-derived agitation, stored penalty energy, infeasible-step counts and stabilization work to the benchmark.
3. Compare legitimate splash and wave motion with and without damping using the existing exact cache.
4. Run the equilibrium perturbation and history-reset experiments.
5. Try the residual gate on existing checkpoints before retraining.
6. Train the two existing-flag scenario runs and the residual-gated model.
7. Evaluate whether the classical physical model itself produces the required material behavior.
8. Benchmark a synthetic native 3D kernel before committing to a native 3D optimizer.

**My strongest bet is that the persistent boiling is substantially caused by the combination of scale-free residual features, persistent learned step scales and an unconstrained update head.** That gives the optimizer no architectural obligation to become quiet when the fluid becomes quiet.

The runtime limiter is valuable precisely because it demonstrates that useful motion may already be present inside these checkpoints. The research opportunity is to preserve that motion while making spurious corrections vanish at their source.

If that works at K3, you have enough performance headroom to pursue genuine 3D. If it only works at K6 plus multiple corrective passes, the game-oriented hybrid representation becomes considerably more attractive.

No files were written or edited, and no simulation or training was started.
