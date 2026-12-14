You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only. Be concise and ranked.

Project: the nefo-fluid repository (this T3 project). Read:
1. DEVLOG.md, the last ~120 lines.
2. review/round7-synthesis.md.
3. review/force-features-design.md. This is the FINAL design, revised after your round-7 critique. Its 3-run ablation
   (A plain + residual gate, B basic, C full) and r6a (k-water 500, variety, mode-prob 0.5) are now training on the fleet.
4. results/accept/tables.md: energy-stable step acceptance and the stiffness study.
5. webgpu/shaders/pbf3d.wgsl and webgpu/tank3d.js: the new genuine 3D PBF fish tank (live at demo/tank3d.html).
6. engine/pbf.cu and engine/pbf.py: the 2D PBF stepper now driving the 3D viewer (viewer3d), with all 14 scenarios.

## Results since round 7 (measured)
- **Energy-stable acceptance** (accept a learned step only if H does not rise):
  - it calms J=0 and keeps the surge;
  - it freezes J=1, because the Jacobi finish raises H almost every step;
  - it kills wave transmission (0.4–3.6 mm against about 3 cm plain at 0.8 m). Rejected.
- **The "exact solver gains energy" finding was mostly under-convergence of the stiff solve.** At base R ≤ 300 the
  exact step injects ≤ 0.017 J/kg.
  - Softer k at inference partly helps K5+J1: pool 0.62 → 0.26 m/s at base 30, dam front 1.08 → 1.59 m.
- **The 2D PBF stepper in viewer3d** (one CUDA graph per frame): 0.55 / 0.60 / 0.69 ms at 1.8K / 5K / 10K.
  - 13 of 14 scenarios pass visually: waves, the U-tube, oil rises, honey, fountain, weir, sluice, hourglass, bodies.
  - The pipe is partial.
- **The genuine 3D PBF fish tank** (WGSL, 20K / 35K / 50K particles, 3 × 4 substeps × iterations, ω 0.7, eps 0.05,
  XSPH 0.02, s_corr 0.05, neighbour capacity 128 with 0 overflow):
  - Still pool: 4 mm/s at 10 s. 60 s volume drift: −0.08%. Floating and sinking bodies work. It renders as a real
    aquarium.
  - GPU p95 sim + render: 6.5–8.6 ms.
  - **BUT waves die within about 2 s, and poke ripples vanish within about 0.5 s before reaching the panes.** The
    damping is insensitive to ω, XSPH, s_corr, iterations, substeps and N. Note that the agent made the density
    constraint two-sided in the bulk.
  - Splashes produce almost no free droplets.

## Questions
1. **3D PBF over-damping.** What are the likely causes, ranked, given that it is insensitive to ω, XSPH, s_corr,
   iterations, substeps and N? Think about:
   - the two-sided density constraint (PBF projection is inelastic);
   - the eps CFM;
   - the boundary handling (wall-fill vs boundary particles, tangential friction);
   - correction caps;
   - velocity reconstruction after projection.

   What fix gives 10–30 s sloshing like real water while keeping the pool calm and compression < 5%? Should it switch
   to DFSPH, or to PBF with a velocity-level (divergence) pass, or vorticity confinement, or something else?
2. **force-features final design.** Any remaining flaw that would invalidate the running ablation?
3. **Next learned experiment.** Given the PBF results, give a concrete design for the tiny learned PBF pressure/λ
   initialiser (round 7 option b): inputs, output, where it sits in the substep, the loss, the controls, and a pass
   criterion. Should it target the 3D tank (where PBF is over-damped and expensive at 50K) instead of 2D?
4. **Anything in the stiffness/acceptance results that changes the plan?**
