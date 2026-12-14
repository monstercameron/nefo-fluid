You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only. Be concise and ranked.

Project: nefo-fluid. Read DEVLOG.md (the last ~120 lines), webgpu/tank3d.js and webgpu/shaders/pbf3d.wgsl
(commit da49703), and your own round-9 replies (review/*round9.md).

## Round-9 results (3D tank, 1 m × 0.26 m deep, h = 2.1s, about 17 particles over the depth, 20K)
- **Projected DFSPH warm start:** stable, but the still pool is still hot (52–158 mm/s) in every case.
- **Steepened wall profile (β 1.25–2):** τ 4.0–5.7 s. No gain.
- **Exact mirror images on the 5 glass planes** (self-image ×2, gradients summed before squaring):
  - PBF: rest 3.7 mm/s, **τ 3.4 s**;
  - DFSPH γ 0.7: τ 6.1 s, rest 147 mm/s;
  - DFSPH with 12 iterations: 26 mm/s, τ 4.5 s.
- **Akinci (built before the plan changed):** τ 2.7 s. A single layer gives the first fluid layer 40% too much mass.
- **Every consistent wall gives τ 3.4–5.7 s and a period of 1.27–1.30 s** (theory 1.39 s, so 7% short). Only
  configurations that heat the pool reach τ ≥ 10 s and the right period.
- **Agent's untested hypothesis:** the cold particle fluid keeps lattice order and shear stiffness, which shortens the
  period and absorbs energy; heat "melts" it. Jittering the start by 0.3s didn't help (τ 4.0–5.2 s).
- **Current default:** PBF with the fill table. τ 5.7 s, period 1.29 s, rest 3.3 mm/s, p99 compression 3.8%,
  50K p95 16 ms.
- **Visual:** poke ripples are nearly invisible in the render.
- **Also done:** the forensics (learned step leaves compression unsolved, 97% of its energy excess) and the
  baselines/Galerkin study (rejected), both in DEVLOG.

## Questions
1. Is the "cold lattice / shear stiffness" hypothesis plausible for PBF/DFSPH at about 17 particles over the depth?
   How would you test it decisively and cheaply? Think about:
   - τ and period vs resolution;
   - an effective shear modulus from a shear test;
   - the radial distribution function;
   - different kernels (cubic vs Wendland C2/C4, larger h).
2. What realistic τ should a particle method at this resolution reach? Is τ ≈ 6 s already near what SPH/PBF
   numerical viscosity allows at 17 layers? What do published PBF/DFSPH slosh validations report?
3. Ranked, the cheapest real-time ways to get τ ≥ 10 s with a correct period:
   - higher resolution (and the cost);
   - a different kernel or h;
   - FLIP/APIC or a hybrid grid pressure solve (e.g. PIC/FLIP with a grid Poisson solve, which is classically
     low-dissipation for sloshing);
   - a heightfield/shallow-water layer for the surface coupled to particles;
   - something else.

   Be concrete about WebGPU cost at 20–50K particles.
4. How do we make ripples visible in the render (surface normals and reconstruction, specular, environment
   reflection, temporal smoothing)?
