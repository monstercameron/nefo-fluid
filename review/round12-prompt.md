You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only. Be concise and ranked.

Project: nefo-fluid. Read DEVLOG.md (the last ~150 lines), webgpu/tank3d_flip.js, webgpu/shaders/flip3d.wgsl and
webgpu/shaders/tank3d_flip_render.wgsl (commit 31953d6).

## Results: the MAC-grid FLIP/APIC 3D tank (your round-10 recommendation)
Grid 32×17×14 at 20K, 44×22×18 at 50K. Column-volume free surface (each column's surface height is set from its
liquid volume), a volume-correction RHS without a dead band, free-slip glass.

| | FLIP 0.99, 20K | APIC, 20K | FLIP, 50K | APIC, 50K | PBF, 20K |
|---|---|---|---|---|---|
| τ (9 mm slosh) | 60 s | 76 s | about 200 s | about 400 s | 5.7 s |
| Period (theory 1.390 s) | 1.396 s | 1.394 s | 1.385 s | 1.386 s | 1.29 s |
| Still pool | 0.08–0.16 mm/s | 0.2–0.6 mm/s | 0.04–0.06 | 0.07–0.18 | 3.3 mm/s |
| Volume drift over 60 s | +0.01% | −0.01% | −0.07% | −0.15% | |
| Sim + render p95 | 7.1 ms | 7.4 ms | 8.1 ms | 7.9 ms | 10–16 ms |

**Gaps:**
- The splash is an upward jet; the PBF-style outward burst doesn't survive the pressure step. Only 10–25 droplets.
- The grid carries waves only down to about 2 cells (4.5–6 cm). Fine rings come from a render-only ripple layer.
- Bodies float too high: the ball about 1 cm deep instead of 3.3 cm, the crate 3 cm instead of 4.7 cm. The stone
  creeps.
- The drawn surface comes from the particle heightfield and sits 0.8–1.6% below the solver surface.
- The column surface can't represent overhangs.

**The coordinator's visual check:** with floating bodies it reads as a real aquarium (wavy surface, floor caustics,
the ball and crate riding the slosh). The splash jet looks like a fountain, not a splash.

## Questions
1. Is τ = 60–400 s realistic, or now UNDER-damped? Real water in this tank is about 25–100 s. Should we add physical
   viscosity or wall-boundary-layer damping to land in the real range? How?
2. Is the column-volume surface a sound choice, or a hidden hack that will bite (splashes, overhangs, bodies)?
   What's the better sub-cell free-surface method at this cost?
3. Ranked fixes for natural splashes and droplets, correct body buoyancy at 2–3 cm cells, and a drawn surface that
   matches the solver.
4. Anything that would make this not "look and work like a real fish tank in real time"? What acceptance checks
   would you require before calling it done?
5. Should a learned component (e.g. a learned Poisson warm start or a learned sub-grid surface detail) have a role
   here, or is classical FLIP the right end state for the tank?
