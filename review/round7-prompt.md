You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only.

Project: the nefo-fluid repository (this T3 project). Read these:
1. DEVLOG.md, the last ~150 lines.
2. review/round6-synthesis.md, and your own round-6 reply (review/gemini-round6.md or review/astra-round6.md).
3. webgpu/shaders/pbf.wgsl and the PBFEngine class at the end of webgpu/fluid.js. This is a new classical PBF solver.
4. sim/optimizer.py `features()` and sim/fluid.py `packed_energy`.

## New results since round 6 (all measured)
1. **A classical PBF solver in WGSL** (Macklin and Müller 2013: 4 substeps × 6 density iterations per 60 Hz frame,
   artificial pressure, XSPH 0.02; same tank, spacing, kernel and wall fill as the learned scenes) passes every check
   the learned models fail.

   | check | PBF | learned e5-b3-long K5+J1 |
   |---|---|---|
   | still pool, RMS speed over 7–10 s | ≤ 0.002 m/s | 0.5–1.3 m/s churn |
   | compression | 0.9–1.8% | — |
   | dam-break front at 0.5 s | 1.57 m (exact 1.51) | about 1.05 m (0.84 with limiter) |
   | U-tube | overshoots, then level within 1 mm by 5 s | frozen 0.12–0.35 m apart, even at K=50 |
   | wave tank | 7 cm crests every 1.2 s run up the beach | waves die within 0.4 m |
   | GPU ms/frame, 1.8K / 5K / 10K | 0.59 / 0.72 / 0.79 | 4.4 / 7.3 / 11.7 |

2. **The exact (converged) implicit-Euler step is also physically fine.** A still pool stays at 0.015 m/s, and oil and
   water separate by buoyancy within 1 s. So the energy formulation is right, and the learned/unconverged step is the
   failure.
3. **Input features.** The learned optimizer's per-node input is only [g/rms(g), g_prev/rms(g), dx_prev/scale]:
   - it gets the total gradient only, with no separate force terms;
   - the per-scene RMS normalisation erases absolute magnitude;
   - there is no compression, free-surface, wall-distance or velocity input;
   - there is no pooled force balance.

   The owner asked for training "where the solver can see all the forces". The planned `--force-features` flag
   gives:
   - each energy-gradient term separately, in absolute units (inertia+gravity, pressure, walls, viscosity);
   - C_i, a free-surface indicator, wall SDF distance and normal, and velocity;
   - per-cell pooled force balance fed into the coarse levels.
4. **Fleet throughput.** Training runs take about 6 steps/s on RTX 5090s at 1,800 particles (launch-bound, 1.3 GB of
   32 GB used).

## Owner goal (exit condition)
"a model that behaves like water, and the 3D tank render looks and works like a real fish tank, in real time". The 3D
viewer (viewer3d/) currently renders the learned 2D step (PTX) as a glass tank.

## Questions (be concrete, critical, and rank your answers)
1. **The learned approach.** Given that PBF is 5–15× faster and physically correct at this scale, is there still a
   credible case for a learned implicit-Euler optimizer for game fluids? If so, what role? Options:
   - (a) keep going: the K-iteration optimizer plus a coarse pressure correction, per round 6;
   - (b) a learned accelerator inside PBF/DFSPH: predict the pressure/λ warm start, or replace some of the constraint
     iterations;
   - (c) a learned correction on top of a cheap classical step, such as a small-substep PBF plus a learned residual;
   - (d) a learned surrogate trained to imitate PBF or the exact step directly;
   - (e) stop the learned work and drive the tank with PBF.

   Which gives the best chance of a learned model that "behaves like water" within about $30 of 5090 time?
2. **Review the `--force-features` design.** Is it sound? What is missing, and what is harmful? For example, does
   absolute scaling break generalisation across stiffness, dt and resolution? Should it see the per-term Hessian
   diagonal, or neighbour pair features on the edges?
3. **Training throughput.** How do we get a 5–10× improvement at small particle counts? Options: CUDA graphs, batching
   many scenes per step, larger batches, torch.compile, or packing several jobs per GPU.
4. **The 3D fish tank in real time.** Should the 3D tank be driven by:
   - PBF in 2D slices (the current approach: coupled 2D slices);
   - a real 3D PBF at 20–50K particles;
   - something else?

   What makes a glass fish tank read as real: surface waves, meniscus, refraction, caustics, splash and foam, settling
   time? List the things to verify visually.
5. **Is the PBF comparison fair?** Check pbf.wgsl for anything that flatters PBF, such as XSPH damping hiding energy
   problems, or the artificial pressure. And for anything that would break at 10K+ or under moving boundaries.
