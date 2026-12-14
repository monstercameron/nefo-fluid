You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only. Be concise and ranked.

Project: nefo-fluid. Read:
- review/lambda-init-design.md: the FINAL DESIGN for review, before any fleet spend;
- results/lambda_init/tables.md;
- sim/lam_pbf.py and sim/lam_train.py;
- DEVLOG.md, the last ~150 lines.

## Context
- **The learned primal step is a dead end for quality.** Forensics: 97% of its energy excess is unsolved compression;
  fine-scale error makes the pool churn and coarse-scale error kills the U-tube.
- **We are pivoting to a learned λ initialiser inside classical 2D PBF:**
  - output Λ⁽⁰⁾ = min(0, γ·Λ_prev + s²·r_θ), a width-24 pointwise MLP with 14 features;
  - one move, then a classical polish;
  - the loss is C⁺ plus divergence after the polish, plus a teacher-velocity term, plus a complementarity term.
- **Torch PBF matches CUDA** to within CUDA's own run-to-run noise.
- **Controls at 1.8K (torch):**
  - 4×1 boils at 1.1 m/s;
  - 4×2 gives 9.4 mm/s;
  - 4×2 with warm start γ 0.5 gives 3.9 mm/s and p99 C 2.9%;
  - γ ≥ 0.65 heats the pool;
  - 4×4 gives 2.0 mm/s.
- **Smoke test (200 steps):** evaluation loss is below both the warm-start and cold controls, but closed-loop pool
  speed is 75 mm/s (fails).
- At 1.8K the maximum possible saving is 15%. The 25% gate is only testable at 5K/10K.
- **Separately:** a learned primal model, ffC-full-nbhd (force features + neighbourhood gate, k 500), now gets pool
  agitation of 0.041 m/s in energy_bench. Its visual check and matched control are pending.

## Questions
1. Any flaw in the design that would waste the fleet run? Is the 14-feature MLP sufficient, or is the residual
   pressure after the warm start long-wavelength, which would need a coarse grid? How do we measure that cheaply first?
2. The smoke result: loss beats the controls but the closed loop fails. Which training changes matter most?
   Consider DAgger (on-policy states), multi-frame closed-loop unrolls, the teacher (converged pressure vs 4×8
   velocity), and the complementarity weight.
3. Should training target the cost of 4×2 or 4×3, and at which N (5K/10K) so the 25% gate is meaningful? Give a
   concrete first fleet batch of ≤ 6 runs.
4. Is the learned-λ line still worth it, given that a γ = 0.5 warm start already makes 4×2 ≈ 4×4? Or should the
   learning budget go to the 3D tank, where PBF is stuck at τ ≈ 5.5 s because of crystalline shear stiffness and a
   FLIP/APIC prototype is being built? Be direct.
