# PBF reference solver: audit, fixes and cost/quality frontier (2026-12-14)

This audit follows the round 7 reviews (`review/round7-synthesis.md` item 5, `review/astra-round7.md` §5 and §1.4,
`review/gemini-round7.md` §5). It covers the 2D classical solver: `shaders/pbf.wgsl` and `PBFEngine` in `fluid.js`.

**How it was measured**
- Browser pane (Chrome/Dawn) on the shared laptop GPU (NVIDIA RTX Spark N1X). The demo's scenes were stepped from a
  script, with GPU readback. The harness is `pbf_audit.js`; its header gives the console usage.
- Brute-force checks run as audit-only kernels (`k_diag_pairs`, `k_diag_state`, all pairs in shared-memory tiles).
- GPU times come from timestamps around the frame pass on the dam break in flow (frames 31–150): the median of
  120 frames, and the median of 2–3 interleaved repeats.
  - The timestamp tick is 65.5 µs.
  - The GPU was shared with other jobs, so absolute times move ±30 % between sessions. Rankings within a session
    were stable.
- Particle counts are nominal: the wave tank at 1,800 / 5,000 / 10,000 has 1,184 / 3,368 / 6,726 particles after the
  beach.
- Unless stated otherwise: 4 substeps × 6 iterations, ω 0.8, XSPH 0.02, s_corr 0.1, and the new neighbour default
  (skin 0.5 spacings).
- All tables come from one build: the final shader, including the projection fix.

## 1. Neighbour validity (P0)

The old list was built once per substep from the predicted positions x*, with radius h and zero skin, and reused by
all 6 iterations, the XSPH step and the stats. `maxn = 64` dropped extra neighbours silently.

### Missing pairs and missing kernel weight

The reference is a brute-force search before every λ pass: all j within h of x*_i at the current positions.

- **missing pairs**: the share of true pairs the solver did not visit.
- **missing W**: the share of the true kernel weight Σ W_ij (self excluded) that those pairs carry.
- **max nb**: the true maximum neighbour count within h.

Runs: dam break 2 s, wave tank 4 s, U-tube 3 s.

| scene | particles | before: missing pairs | before: missing W | after: missing pairs | after: missing W | max nb |
|---|---:|---:|---:|---:|---:|---:|
| dam break | 1,800 | 0.33 % | 4.0e-7 | 6.6e-7 | 3.7e-10 | 25 |
| wave tank | 1,184 | 0.10 % | 1.5e-9 | 0 | 0 | 24 |
| U-tube | 1,758 | 0.39 % | 3.3e-8 | 0 | 0 | 25 |
| dam break | 5,000 | 1.19 % | 4.9e-5 | 8.8e-5 | 1.2e-6 | 31 |
| wave tank | 3,368 | 0.41 % | 9.6e-8 | 7.4e-8 | 1.2e-11 | 26 |
| U-tube | 4,891 | 1.62 % | 2.2e-5 | 6.6e-5 | 8.4e-8 | 28 |
| dam break | 10,011 | **3.66 %** | 1.1e-3 | 0.26 % | 6.6e-5 | 42 |
| wave tank | 6,726 | 1.01 % | 5.7e-6 | 1.2e-5 | 3.9e-8 | 28 |
| U-tube | 9,764 | **9.29 %** | 5.4e-3 | 1.29 % | 3.1e-4 | 41 |

- **Overflow.** No run overflowed. The true maximum was 42, against a capacity of 64, so the old list was never
  truncated and never asymmetric: 0 asymmetric pairs in every run.
- **List size.** The new list (radius h + 0.5 s) holds up to 56 entries, still with no overflow.
- **Where the misses are.** The missing pairs grow with N and are almost all near the cutoff: 9.3 % of the pairs,
  but only 0.54 % of the weight.

### Options

All at 4×6. Missing pairs and missing W are for the dam break and the U-tube at 10K. GPU ms are the range of 2
repeats in one session.

| option | dam 10K: missing pairs | dam 10K: missing W | U-tube 10K: missing pairs | U-tube 10K: missing W | ms at 1,800 | ms at 5,000 | ms at 10,000 | dispatches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen list, no skin (old) | 3.66 % | 1.1e-3 | 9.29 % | 5.4e-3 | 0.66 | 0.72 | 0.92–0.98 | 90 |
| **skin 0.5 (new default)** | 0.26 % | 6.6e-5 | 1.29 % | 3.1e-4 | 0.92–1.05 | 1.18–1.31 | 1.25–1.57 | 90 |
| skin 1.0 | 0.016 % | 3.1e-6 | 0.097 % | 1.2e-5 | 1.31–1.38 | 1.97–2.36 | 2.36–2.62 | 90 |
| skin 0.5 + forced re-sort mid-substep | 0.105 % | 8.0e-6 | 0.42 % | 3.6e-5 | 1.18 | 1.25–1.77 | 1.84–2.29 | 118 |
| skin 1.0 + forced re-sort mid-substep | 0.0024 % | 1.8e-7 | 0.014 % | 7.7e-7 | 1.70–1.97 | 1.77–2.36 | 2.43–2.56 | 118 |
| skin 1.0 + gated rebuild | 0 | 0 | 0 | 0 | 1.44 | 2.03–2.62 | 2.62–3.21 | 154 |
| no list: scan the 3×3 sorted cells, skin 0.5 | 0.0053 % | 1.6e-6 | 0.030 % | 6.5e-6 | 1.44–1.64 | 1.77–2.16 | 2.29 | 86 |
| no list: scan the 3×3 sorted cells, no skin | 0.095 % | 2.9e-5 | 0.37 % | 1.4e-4 | – | – | – | 86 |
| re-sort and rebuild before every iteration | 0 | 0 | 0 | 0 | 1.57–1.70 | 2.10–2.36 | 2.75–2.82 | 230 |

- **Gated rebuild.** At 10K it triggers at almost every checkpoint: 769 of 960 in the dam break, 1,410 of 1,440 in
  the U-tube. It re-sorts at even iterations when any particle moved past δ/2.
- **Stale guard.** The δ/2 guard is very conservative. At 10K, 40 % of particle-iterations in the U-tube and 11 % in
  the dam break exceed 0.25 s, yet only 1.3 % / 0.26 % of pairs are actually missed.
- **Lists cost more than dispatches.** The longer lists and larger cells cost more than the dispatches here. Scanning
  cells directly is slower than the skin list, even though it saves the list build.
- **Skin 1.0 overflows at 10K.** The list peaks at 74 entries against a capacity of 64, and 63 particles overflow
  over 2 s. They fall back to scanning their cells, with no truncation.

### Effect on the physics

Quality metrics as in §3; "every" is the exactly-correct reference.

| 4×6, 10,000 | frozen (old) | skin 0.5 | skin 1.0 + mid | every |
|---|---:|---:|---:|---:|
| still-pool RMS (mm/s) | 3.48 | 3.02 | 3.20 | 3.22 |
| pool bulk compression, mean / p99 | 2.89 / 10.7 % | 2.89 / 10.7 % | 2.89 / 10.7 % | 2.89 / 10.7 % |
| wave amplitude mid-tank (mm) / phase | 63.6 / 165° | 63.7 / 163° | 62.3 / 165° | 62.7 / 166° |
| U-tube first crossing (s) / overshoot | **0.567** / 1.03 | 0.483 / 1.00 | 0.467 / 0.85 | 0.500 / 1.02 |
| dam front p98 at 0.4 s (m) / mass arrival (s) | 1.370 / 0.467 | 1.370 / 0.467 | 1.369 / 0.467 | 1.370 / 0.467 |
| dam spray peak / mean | **18.5** / 7.4 % | 16.6 / 6.4 % | 16.0 / 6.3 % | 15.6 / 6.4 % |

At 5,000 all four agree within run-to-run noise:
- U-tube crossing 0.483–0.500 s;
- front 1.373 m;
- spray peak 9.5–10.2 %.

The frozen list affects the physics only at 10K: the U-tube crosses 4–5 frames late and the spray peak is 11–19 %
higher. The skin 0.5 list matches the exact reference on every metric.

### Decision (implemented)

**Default: an ELL list with radius h + 0.5 s and cells of h + 0.5 s, rebuilt each substep, plus:**
- **No silent truncation.** A particle over `maxn` keeps its full count and scans its 3×3 cells instead (`nb_open`), so
  nothing is dropped and the pair set stays symmetric. Its overflow is counted.
- **Counters.** `NB_*` in A tracks:
  - the largest count this frame and since the start;
  - particles over capacity, and the neighbours they carry beyond it;
  - stale particle-iterations (moved more than δ/2 from the list positions);
  - gated rebuilds.
- **Demo HUD.** A "neighbours" row shows "max / 64 · over N · stale N" (classical solver only).
- **Exact options.** `rebuild: "every"` is the exact option; it costs about 3× the old solver at 10K. Also
  available: `rebuild: "mid"`, `rebuild: "gated"` (re-sort when a particle moved past δ/2, checked at even
  iterations) and `cellScan`.

The default costs +0.3 to +0.6 ms at 10K over the old frozen list.

## 2. Other flaws (fixed)

- **Wall and obstacle pinch.** `project()` now pushes out of every obstacle, then clamps to the tank box. It repeats
  (up to 4 passes) while any push was needed, so the box always holds and obstacles are re-checked after the clamp.
  - **Corner case.** A particle inside an obstacle whose nearest exit leaves the tank now leaves through the nearest
    face that stays inside the box (`push_out`). Before, this happened at the floor corner under the wave-tank
    paddle: the paddle sweeps into the wall at x < 0. The push went into the floor, the clamp undid it, and the
    paddle swept over the particle.
  - **Test.** Wave tank and U-tube at 1,800 / 5,000 / 10,000, 8 s, positions checked every 10 frames against the
    obstacle distance at the frame's time.
  - **Before the corner fix:** 7 samples, 1 spacing deep (wave tank, 10K).
  - **After:** 0 obstacle and 0 box violations.
- **Multi-obstacle pass.** The same loop handles every obstacle per pass, so a push out of one obstacle into another
  is corrected on the next pass. Obstacle fill is still inclusion-exclusion over all obstacles, as before.
- **fp32 clock replaced by a u32 step counter.** The counter is `I[io.step]`; one tick is 1/720 s, and each substep
  adds 12/S ticks.
  - **Supported substeps:** 1, 2, 3, 4, 6 or 12. `setSolver` rejects any other count.
  - **Phase.** Each obstacle's sway phase is computed from the counter split into 16-bit halves, with per-obstacle
    host-side constants (cycles per tick, cycles per 65,536 ticks mod 1). It is exact over the whole u32 range.
  - **Changing the substep count mid-run keeps the clock continuous.** The wave phase at the mid gauge agrees within
    ±9° across 2, 3 and 4 substeps (§4).
- **More than 4 obstacles is now an error, not silent truncation.** `new PBFEngine(...)` throws "PBFEngine supports
  at most 4 obstacles, the scene has N".

## 3. XSPH × artificial pressure (4×6, ω 0.8)

**Columns**
- **RMS (post / pre).** Still-pool RMS speed over 7–10 s, in mm/s: after XSPH (stored), and before XSPH (the
  position-derived (x* − x)/dt, from the energy sums in `k_viscous`).
- **ΔK_XSPH.** The kinetic-energy change made by XSPH per substep, as a share of the kinetic energy before it. In
  absolute terms it is ≤ 3e-8 J/kg per particle per substep, because the pool is nearly still.
- **bulk C.** The signed per-particle density constraint ρ/ρ0 + fill − 1, from a brute-force density.
  - Bulk means particles with 2+ neighbours within 1.5 s, deeper than h below the top of their h-wide column.
  - Values are the mean / p99 over the pool, 7–10 s.
- **NN.** Nearest-neighbour distance in spacings (p1 / p5 / p50).
- **wave.** Mid-tank (x = 0.75 m) amplitude √2·std of the p95 surface height from 2 to 8 s, and the phase of its
  1/1.2 Hz component.
- **U-tube.**
  - The first crossing of d(t) = left − right arm level (p95 heights), with hysteresis: a crossing counts once d
    reaches 2 % of |d0| on the other side.
  - The period 2 (c2 − c1).
  - The overshoot: the first extremum / d0.
  - The decay: the second extremum / the first.
- **front.** The dam-break p98 of x for y < 0.1 m at 0.4 s. The mass arrival (5 % of the mass beyond 0.9 of the tank
  width) was 0.467 s in every row.
- **spray.** The isolated fraction (< 2 neighbours within 1.5 s) over 0–2 s: peak / mean.

**1,800 particles** (U-tube d0 0.436 m)

| s_corr | XSPH | RMS post / pre | ΔK_XSPH | bulk C mean / p99 | NN p1 / p5 / p50 | wave amp / phase | U-tube cross / period / overshoot / decay | front 0.4 s | spray peak / mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 2.91 / 2.95 | 0 | 0.46 / 1.62 % | 0.949 / 0.983 / 1.055 | 57.4 mm / 151° | 0.517 / 1.97 / 0.48 / 0.49 | 1.375 | 11.5 / 4.6 % |
| 0.1 | 0.005 | 1.95 / 2.00 | −0.09 % | 0.46 / 1.65 % | 0.954 / 0.984 / 1.049 | 55.8 / 150° | 0.517 / 1.97 / 0.47 / 0.48 | 1.378 | 11.4 / 4.7 % |
| 0.1 | 0.01 | 1.82 / 1.92 | −0.19 % | 0.46 / 1.62 % | 0.956 / 0.986 / 1.050 | 55.5 / 150° | 0.517 / 1.93 / 0.48 / 0.48 | 1.373 | 11.3 / 4.6 % |
| 0.1 | **0.02** | 1.53 / 1.64 | −0.29 % | 0.46 / 1.66 % | 0.952 / 0.986 / 1.050 | 56.6 / 149° | 0.517 / 1.93 / 0.47 / 0.46 | 1.378 | 11.4 / 4.4 % |
| 0.1 | 0.04 | 1.14 / 1.24 | −0.22 % | 0.46 / 1.66 % | 0.957 / 0.984 / 1.045 | 57.2 / 150° | 0.517 / 1.93 / 0.47 / 0.43 | 1.376 | 11.3 / 4.4 % |
| 0 | 0 | 4.61 / 4.65 | 0 | 0.61 / 1.94 % | 0.637 / 0.648 / 1.041 | 63.8 / 162° | 0.500 / 1.97 / 0.50 / 0.47 | 1.393 | 5.2 / 2.3 % |
| 0 | 0.005 | 3.44 / 3.47 | −0.24 % | 0.61 / 1.92 % | 0.645 / 0.651 / 1.040 | 65.1 / 161° | 0.500 / 1.93 / 0.50 / 0.48 | 1.392 | 5.2 / 2.1 % |
| 0 | 0.01 | 3.35 / 3.39 | −0.56 % | 0.61 / 1.88 % | 0.637 / 0.648 / 1.029 | 63.9 / 161° | 0.500 / 1.97 / 0.49 / 0.48 | 1.393 | 5.2 / 2.4 % |
| 0 | 0.02 | 2.37 / 2.41 | −1.07 % | 0.61 / 1.85 % | 0.636 / 0.649 / 1.033 | 63.8 / 162° | 0.500 / 1.97 / 0.50 / 0.46 | 1.392 | 4.3 / 1.7 % |
| 0 | 0.04 | 1.98 / 2.03 | −2.48 % | 0.61 / 1.84 % | 0.635 / 0.648 / 1.032 | 63.4 / 161° | 0.500 / 1.93 / 0.50 / 0.49 | 1.391 | 3.7 / 1.5 % |

**5,000 particles** (U-tube d0 0.429 m)

| s_corr | XSPH | RMS post / pre | ΔK_XSPH | bulk C mean / p99 | NN p1 / p5 / p50 | wave amp / phase | U-tube cross / period / overshoot / decay | front 0.4 s | spray peak / mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0 | 3.01 / 3.04 | 0 | 1.43 / 4.97 % | 0.934 / 0.969 / 1.044 | 62.1 mm / 162° | 0.483 / 1.93 / 0.56 / 0.55 | 1.374 | 9.6 / 4.2 % |
| 0.1 | 0.005 | 2.37 / 2.40 | −0.11 % | 1.43 / 4.95 % | 0.939 / 0.975 / 1.046 | 61.9 / 161° | 0.483 / 1.93 / 0.56 / 0.55 | 1.375 | 10.8 / 4.4 % |
| 0.1 | 0.01 | 2.79 / 2.84 | −0.21 % | 1.43 / 5.01 % | 0.937 / 0.973 / 1.043 | 61.9 / 162° | 0.483 / 1.93 / 0.56 / 0.55 | 1.372 | 10.2 / 4.0 % |
| 0.1 | **0.02** | 1.73 / 1.79 | −0.13 % | 1.43 / 5.03 % | 0.932 / 0.970 / 1.044 | 62.4 / 161° | 0.483 / 1.93 / 0.55 / 0.55 | 1.373 | 10.3 / 4.2 % |
| 0.1 | 0.04 | 0.99 / 1.02 | −0.31 % | 1.43 / 4.84 % | 0.940 / 0.967 / 1.043 | 61.1 / 161° | 0.483 / 1.93 / 0.55 / 0.54 | 1.372 | 9.6 / 3.7 % |
| 0 | 0 | 4.55 / 4.56 | 0 | 1.61 / 5.37 % | 0.628 / 0.660 / 1.038 | 65.1 / 163° | 0.483 / 1.90 / 0.57 / 0.49 | 1.382 | 6.5 / 3.0 % |
| 0 | 0.005 | 4.51 / 4.55 | −0.31 % | 1.60 / 5.40 % | 0.630 / 0.660 / 1.037 | 65.0 / 164° | 0.483 / 1.90 / 0.58 / 0.52 | 1.380 | 6.7 / 2.9 % |
| 0 | 0.01 | 3.48 / 3.50 | −0.57 % | 1.60 / 5.39 % | 0.635 / 0.659 / 1.038 | 64.1 / 164° | 0.483 / 1.90 / 0.58 / 0.52 | 1.381 | 6.4 / 3.0 % |
| 0 | 0.02 | 1.60 / 1.65 | −1.61 % | 1.60 / 5.19 % | 0.630 / 0.657 / 1.037 | 64.5 / 163° | 0.483 / 1.90 / 0.57 / 0.52 | 1.382 | 5.6 / 2.4 % |
| 0 | 0.04 | 2.08 / 2.15 | −3.29 % | 1.61 / 5.35 % | 0.633 / 0.655 / 1.035 | 63.7 / 163° | 0.483 / 1.90 / 0.57 / 0.52 | 1.382 | 5.8 / 2.3 % |

**Findings**
- **Neither XSPH nor s_corr makes the pool still.**
  - Every cell is ≤ 4.6 mm/s, including the raw constraint solver with both off (gate: 20 mm/s).
  - The velocity before XSPH is within 7 % of the velocity after it.
  - XSPH removes 0.1–0.3 % of the kinetic energy per substep at c = 0.02 with s_corr (1.1–1.6 % without s_corr).
  - Agitation is not being created by the projection and then hidden by XSPH.
- **s_corr is the anti-clustering term.**
  - Without it, the p1 / p5 nearest-neighbour distance falls from about 0.95 s to 0.64 s: particles pair up (tensile
    clumping).
  - Bulk compression rises slightly: +0.15 % at 1,800, +0.17 % at 5,000.
- **s_corr costs waves and adds spray.**
  - Mid-tank amplitude is 10 % lower with s_corr at 1,800 (57 vs 64 mm), 4 % lower at 5,000.
  - The phase lags 11° at 1,800 and 2° at 5,000.
  - The dam-break spray peak roughly doubles (11 % vs 5 % at 1,800): the repulsion launches surface particles.
- **XSPH between 0 and 0.04 hardly matters.**
  - It moves waves ≤ 3 %, the dam front ≤ 0.3 % and the U-tube period not at all.
  - It deepens the U-tube decay slightly (0.49 → 0.43 at 1,800).
  - It lowers spray only without s_corr.
- **The dam front is 1.3 % further without s_corr at 1,800.**
- **Against the exact-solve cache** (`runs/ckpt/exact2_dambreak_60hz_120steps_every1_jitter0.05.npz`, 1,800, same
  metrics):
  - The cache reaches 1.094 m at 0.4 s with arrival at 0.567 s.
  - PBF 4×6 is 26 % ahead at 0.4 s (1.375 m) and arrives 18 % earlier (0.467 s).
  - The cache is a different formulation, at 60 Hz with its own stiffness. So the frontier gate below is relative to
    PBF 4×6.

## 4. Substep / iteration frontier

Defaults otherwise. Each configuration covers the same physical time: the frames are always 60 Hz.

**XSPH and s_corr frequency changes across configurations.** XSPH is applied once per substep (c fixed per substep),
and s_corr once per iteration. So 2-substep configurations also get half the XSPH applications per second, as in
production.

**GPU ms per frame** (median of 3 interleaved repeats, dam break in flow):

| config | iterations / frame | dispatches | 1,800 | 5,000 | 10,000 |
|---|---:|---:|---:|---:|---:|
| 4×6 | 24 | 90 | 0.98 | 1.18 | 1.64 |
| 4×4 | 16 | 74 | 0.66 | 0.72 | 0.98 |
| 4×2 | 8 | 58 | 0.39 | 0.46 | 0.79 |
| 4×1 | 4 | 50 | 0.33 | 0.59 | 1.77 (unstable) |
| 3×4 | 12 | 56 | 0.46 | 0.52 | 0.66 |
| 2×6 | 12 | 46 | 0.46 | 0.52 | 0.85 |
| 2×3 | 6 | 34 | 0.26 | 0.39 | 1.11 (unstable) |

**Quality**
- Columns as in §3. The dam-break front is reported two ways: the p98 near-floor x at 0.4 s, and the
  `sim/energy_bench.py` mass-arrival time.
- **Gate (against 4×6 at the same N):**
  - still pool < 20 mm/s;
  - mid-tank wave amplitude within ±20 % and phase within ±20 % of a period;
  - the U-tube crosses, its second extremum is smaller than its first, and the mean |d| over the last second is
    < 5 % of |d0|;
  - pool bulk compression mean < 5 %;
  - front (both definitions) within 10 %.

| N | config | pool RMS (mm/s) | bulk C mean / p99 | NN p1 | wave amp / phase | U-tube cross / decay / final \|d\| | front 0.4 s / arrival | spray peak | gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1,800 | 4×6 | 1.1 | 0.46 / 1.6 % | 0.95 | 56.9 mm / 151° | 0.517 s / 0.47 / 2 mm | 1.375 / 0.467 | 11.4 % | ref |
| 1,800 | 4×4 | 2.4 | 0.76 / 2.6 % | 0.94 | 57.5 / 155° | 0.517 / 0.50 / 2 mm | 1.374 / 0.467 | 10.6 % | pass |
| 1,800 | **4×2** | 8.6 | 1.64 / 5.5 % | 0.92 | 60.0 / 159° | 0.500 / 0.50 / 7 mm | 1.367 / 0.467 | 9.9 % | **pass** |
| 1,800 | 4×1 | **1,072** | −7.6 / 21 % | 0.23 | 97.3 / 176° | 0.867 / 0.36 / 59 mm | 1.572 / 0.417 | 30.0 % | fail (boils) |
| 1,800 | 3×4 | 4.7 | 1.41 / 4.6 % | 0.92 | 59.4 / 158° | 0.500 / 0.52 / 5 mm | 1.365 / 0.467 | 9.2 % | pass |
| 1,800 | 2×6 | 2.2 | 2.10 / 6.0 % | 0.91 | 58.5 / 160° | 0.483 / 0.53 / 12 mm | 1.358 / 0.467 | 9.4 % | pass |
| 1,800 | 2×3 | **295** | 3.12 / 11 % | 0.73 | 61.9 / 163° | 0.800 / 0.09 / 61 mm | 1.366 / 0.467 | 20.2 % | fail (boils) |
| 5,000 | 4×6 | 1.4 | 1.43 / 4.9 % | 0.94 | 62.6 / 161° | 0.483 / 0.55 / 12 mm | 1.372 / 0.467 | 9.5 % | ref |
| 5,000 | **4×4** | 1.6 | 2.19 / 7.9 % | 0.90 | 62.8 / 163° | 0.483 / 0.50 / 16 mm | 1.368 / 0.467 | 10.5 % | **pass** |
| 5,000 | 4×2 | **437** | 2.1 / 24 % | 0.58 | 67.3 / 168° | 0.683 / 0.02 / 69 mm | 1.387 / 0.467 | 16.5 % | fail (boils) |
| 5,000 | 4×1 | **1,513** | −5.7 / 76 % | 0 | 93.4 / 142° | 1.383 / – / 48 mm | 1.477 / 0.450 | 28.5 % | fail |
| 5,000 | 3×4 | 12.8 | 3.85 / 14 % | 0.82 | 61.7 / 164° | 0.583 / 0.22 / **71 mm** | 1.357 / 0.467 | 18.0 % | fail (U-tube does not settle) |
| 5,000 | 2×6 | **22.9** | **5.71** / 21 % | 0.69 | 61.1 / 166° | 0.533 / 0.10 / 22 mm | 1.298 / 0.483 | 23.5 % | fail |
| 5,000 | 2×3 | **1,489** | −3.1 / 39 % | 0 | 77.5 / 156° | 0.750 / 0.11 / 17 mm | 1.202 / 0.517 | 24.3 % | fail |
| 10,000 | **4×6** | 3.2 | 2.89 / 10.7 % | 0.90 | 63.7 / 165° | 0.500 / 0.17 / 5 mm | 1.369 / 0.467 | 15.1 % | **ref (only pass)** |
| 10,000 | 4×4 | **31.0** | 4.30 / 17 % | 0.77 | 63.9 / 166° | 0.583 / 0.05 / **27 mm** | 1.356 / 0.467 | 18.9 % | fail |
| 10,000 | 4×2 | **1,073** | 1.3 / 50 % | 0 | 103.9 / 177° | 0.617 / – / 62 mm | 1.299 / 0.483 | 25.3 % | fail |
| 10,000 | 4×1 | **1,475** | 54 / 505 % | 0 | 60.2 / 174° | 0.783 / 0.36 / 16 mm | 1.242 / 0.517 | 24.8 % | fail |
| 10,000 | 3×4 | **805** | 5.1 / 31 % | 0.42 | 66.8 / 161° | 0.650 / 0.83 / 18 mm | 1.265 / 0.500 | 26.0 % | fail |
| 10,000 | 2×6 | **1,374** | −1.1 / 40 % | 0 | 45.7 / 163° | 0.733 / 0.12 / 17 mm | 1.142 / 0.550 | 22.4 % | fail |
| 10,000 | 2×3 | **1,503** | 20 / 182 % | 0 | 45.1 / 167° | 0.300 / – / 10 mm | 0.990 / 0.617 | 14.5 % | fail |

**Notes on the table**
- **Where "–" appears.** The U-tube's second extremum is larger than its first: it does not decay.
- **Wave amplitudes in the boiling rows.** Those rows (pool RMS ≥ 0.3 m/s) read large wave amplitudes because the
  surface is noise.
- **Boiling is not caused by this audit's changes.** The committed solver (HEAD before this change) gives the same
  pool RMS for 4×2 at 5K (0.44 m/s), 4×4 at 10K (0.035 m/s) and 2×3 at 1.8K (0.34 m/s).

**Confirmed with exact neighbours** (`rebuild: "every"`): all four still pass, with the same metrics within noise.

| N | config | pool RMS (mm/s) | bulk C mean | wave amp | U-tube final \|d\| | front 0.4 s |
|---|---|---:|---:|---:|---:|---:|
| 1,800 | 4×2 | 7.3 | 1.64 % | 59.9 mm | 11 mm | 1.369 |
| 1,800 | 2×6 | 1.4 | 2.10 % | 58.4 mm | 10 mm | 1.359 |
| 5,000 | 4×4 | 1.8 | 2.19 % | 62.9 mm | 17 mm | 1.371 |
| 10,000 | 4×6 | 3.2 | 2.90 % | 63.4 mm | 7 mm | 1.370 |

### Cheapest configuration that passes the gate

| N | cheapest passing | GPU ms | against 4×6 |
|---|---|---:|---|
| 1,800 | **4×2** (8 iterations per frame); 2×6 and 3×4 are within one timer tick (0.46 ms) | 0.39 | 2.5× cheaper |
| 5,000 | **4×4** | 0.72 | 1.6× cheaper |
| 10,000 | **4×6**: nothing cheaper passes | 1.64 | – |

## Conclusion

- **Neighbours.** The frozen zero-skin list missed up to 9.3 % of pairs at 10K, but only 0.5 % of the kernel weight.
  - It never overflowed (max 42 of 64) and was never asymmetric in these scenes.
  - It changed the physics only at 10K: the U-tube is late, and the spray is up to 19 % higher.
  - The new default (skin 0.5, overflow → cell scan, counters in the HUD) matches the exact every-iteration rebuild
    on every metric, for +0.3 to +0.6 ms at 10K.
  - `rebuild: "every"` gives exact neighbours at about 3× the old cost.
  - **For 3D,** keep the no-truncation fallback and the counters. In 3D, h = 2.6 s has about 75–80 neighbours
    before any skin.
- **Boundaries.**
  - Projection is now iterated and pinch-aware: zero violations in 8 s of wave tank and U-tube up to 10K.
  - Time is a u32 tick counter.
  - More than 4 obstacles is an error.
  - Not addressed here: obstacle-velocity contact conditions and two-way coupling (Astra §5.8).
- **XSPH and s_corr do not manufacture the stillness.** The raw constraint solver is still to 4.6 mm/s.
  - s_corr's real job is anti-clustering (NN p1 0.95 vs 0.64 s).
  - It costs about 10 % of the wave amplitude at 1,800 and doubles the spray.
  - XSPH 0.02 removes 0.1–0.3 % of the kinetic energy per substep.
- **Iterations are the binding constraint, and they scale with N.**
  - The cheapest passing configuration is 4×2 at 1,800, 4×4 at 5,000 and 4×6 at 10,000.
  - Even 4×6 compresses more as N grows: bulk mean 0.46 → 1.43 → 2.89 % and p99 1.6 → 4.9 → 10.7 %, roughly ∝ N.
    It would cross the 5 % gate at about 17–20K particles.
  - Under-iterated configurations do not degrade gently: they boil (pool RMS 0.3–1.5 m/s).
  - At equal iterations per frame, more substeps are better: at 5K, 3×4 beats 2×6 (pool 12.8 vs 22.9 mm/s,
    compression 3.9 vs 5.7 %), though both fail.
- **For the learned λ-initialiser (round 7 decision 3),** the bar is:
  - about 0.4 ms (4×2) at 1,800 — little left to save;
  - 4×6 at 10,000, where nothing classical and cheaper passes.

  So the learned part is worth more as a remedy for the N-dependent compression and boiling at high N than as a
  speed-up at 1,800.
