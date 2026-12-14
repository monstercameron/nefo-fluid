You are an advisor on a research prototype. Don't write or edit any files, start any processes or run any training.
Read files and answer in text only. Be concise and ranked.

Project: the nefo-fluid repository. Read DEVLOG.md (the last ~80 lines), webgpu/tank3d.js and
webgpu/shaders/pbf3d.wgsl (commit 57ff4af).

## 3D fish tank, update after round 8
- **The root cause of the over-damping was the glass clamp acting as the wall.** The wall-fill term pushed back with
  only about half the needed pressure, so about 16K clamp hits per substep zeroed the normal velocity on 5 walls.
  - With the clamp moved to 0.05s (about 1 hit per substep) and XSPH lowered to 0.005: the slosh decay time went from
    2.0 to 5.5 s, and the period from 1.22 to 1.29 s (theory 1.38 s).
  - Still pool: 2.4 mm/s. p99 compression: 4.2%. Spray works.
- **Remaining loss:** the pressure, predict and glass stage loses −98 µJ/kg/s, and XSPH −35 µJ/kg/s. The density
  iterations remove the predict-step gravity gain, with a net of about 1.2% per substep.
- **Doubling the wall push** gives τ 7.9 s (PBF) and 23 s (DFSPH option), with the period at 1.38–1.39 s, BUT the
  still pool churns at 80–240 mm/s.
- **Peer hypotheses that did not pan out:**
  - one-sided vs two-sided: 1.5–2.4 s either way;
  - smaller eps: 2–3 s;
  - fixing the wall-fill monotonicity: no change in τ;
  - h = 2.4s: 6.0 s (non-monotonic in h).
- **Planned next:** Akinci 2012 boundary samples (ψ volumes, pressure mirroring) on the 5 glass faces and the floor,
  in both PBF and DFSPH. The fallback is a mirrored pair force in the pressure solve.

## Questions
1. Is Akinci boundary sampling with pressure mirroring the right next step to reach τ ≥ 10 s without heating the
   still pool? Give the pitfalls: sampling density, ψ near corners, PBF λ with boundary terms, DFSPH divergence with
   static boundaries.
2. Why would doubling the wall push heat the still pool, and how do you get the same slosh benefit without it?
3. Is the remaining 1.2% per substep inherent to PBF position projection, and is DFSPH plus proper boundaries the
   lower-loss choice for a 50K real-time tank?
4. Anything else ranked that would get the slosh to τ ≥ 10 s at real-time cost.
