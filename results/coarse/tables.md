# Offline Galerkin coarse correction for the learned optimizer (sim/coarse.py, sim/coarse_bench.py)

Fleet runs of `python coarse_bench.py --configs ... --count N [--k-water 500]`. Rows: `rows.jsonl` (`job` = fleet
job; `cb-*` jobs ran coarse v1, `cb2-*` coarse v2). Weights: e5-b3-long. Config `kKcCaA`: K learned iterations, a
coarse correction on a C-spacing grid before learned iteration A (A = K: after the last one), then 1 Jacobi finish.
`k=500`: physical density stiffness k = R s^2 / dt^2 = 500 m^2/s^2 (soft water); otherwise the scene value
(~17,000-21,000 m^2/s^2 at 1,800 particles). ms/frame is torch wall time with a dense float64 coarse solve:
indicative only.

Versions:
- v1: margin active set (C > -0.05), one solve, alpha in 1, 0.5, 0.25.
- v2 (final code): v1 plus up to 3 active-set solves (rows the step would activate are added) and nodes under 2
  particles of weight dropped from P.

Measured findings:
- Inserted after learned iteration 1 (the brief's placement), the correction makes the following learned iterations
  add energy: pool v_rms 0.18 m/s after 25 frames against 0.06 for plain K3 (CPU check), and at the scene stiffness
  the fleet runs diverge on the wave tank and/or U-tube for 4s and 8s cells and for a0 (v1), and v2 k3c4 still
  diverges on the U-tube (3.3 s), although there the coarse model itself is excellent (alpha = 1 in 99% of calls,
  actual/predicted decrease 0.96-1.0, Phi down 68-78% per call). After the last learned iteration (a = K) it is
  stable everywhere measured.
- v1 after the last iteration was mostly rejected (alpha = 1 in 2-4% of wave-tank calls, mean relative Phi decrease
  2%). Cause, measured on 12 wave-tank frames: a handful of density rows (2-10 of ~1,500) outside the active set get
  compressed by the full step (Phi +397 against -2.9 predicted, with dx_max only 0.3 spacings). v2's active-set
  passes fix those 12 frames (alpha = 1 in 11 of 12, actual decrease >= predicted), but over full fleet runs v2 at
  the scene stiffness still rejects 25-58% of wave-tank calls (alpha = 1 in 17-23%, mean Phi decrease 2-7%) and some
  moves still reach 30-57 spacings at a single particle. At k = 500 rejection drops to 8-17% and the mean decrease
  rises to 14-16%.
- Scene stiffness: K3 + coarse (a3) + J1 does not make the learned stepper transmit like a converged solver. Waves
  0.33 -> 0.43 mid/near, U-tube final |L-R| 0.16 -> 0.13 m (5,000: 0.18 -> 0.05), pool 0.64 -> 0.43 m/s. But K50 + J1
  does not do it either at this stiffness (U-tube 0.375 m apart, never crossing; pool 0.60 m/s), so "match K50" is
  not the bar that matters here.
- Soft water (k = 500): K50 + J1 does behave like water (pool 0.028 m/s, waves 0.81 mid/near with the level held,
  U-tube final 5 mm, period 1.97 s). K3 + coarse (a3) + J1 gets part of the way: waves 0.79 mid/near, mid amplitude
  0.053 m (K50 0.050), level x1.15 (K50 x0.99, plain K3 x1.27), U-tube crosses zero at 0.64 s (K50 0.57 s) and ends
  0.046 m apart (plain K3 0.26 m, K5 0.21 m, K50 0.005 m), but with a 4.95 s period against K50's 1.97 s and a pool
  at 0.28 m/s (plain K3 0.56, K50 0.03). Softening alone already lets plain K3 pass the wave gate (0.95 mid/near,
  amplitude 0.042 m, but at 2.2 m/s apparent speed and level x1.27); the coarse step's own contribution is the U-tube
  (0.26 -> 0.046 m), a wave speed near the classical ones (1.26 m/s; DFSPH 1.2, theory 1.36, K50 2.3) and less level
  inflation.
- Soft water at 5,000 particles (replication, k3 vs k3c4a3 only): the gain shrinks. Waves 0.52 -> 0.59 mid/near
  (below the 0.6 gate), U-tube 0.135 -> 0.065 m, pool 1.16 -> 1.17 m/s (no change), and the dam break gets worse
  (p99 C 0.053, max C 1.5, spray 4% -> 13%). K50 was not run at 5,000 with soft water.
- K5 + coarse (a5) at k = 500, 1,800: U-tube 0.034 m (period 3.86 s), pool 0.18 m/s, waves 0.66; at the scene
  stiffness it does not beat K3 + coarse.
- Grad-div locking: consistent with, not proven. A bilinear displacement space under a stiff density penalty is the
  classic locking setting, and the measured pattern fits it: the coarse step does less (2-7% of Phi, many rejections)
  at k ~ 17,000-21,000 than at k = 500 (14-16%). The slow soft-water U-tube period and the remaining pool churn are not
  explained by these runs. The dual (pressure-space) variant was not tried.

Hypotheses: the energy injection at a = 1 is the network running outside its training distribution (its later
iterations were trained on its own iterates, not on a state whose long modes were already removed). The stiff-k
locking of the learned stepper (K50 included) is the learned iterations settling into a jammed configuration that the
Jacobi finish cannot unlock; soft k avoids it. Neither was tested directly.

PTX cost estimate at 10K particles (hypothesis; nothing here was built in CUDA). Measured inputs: engine/ENGINE_LOG.md
K3 0.95-1.04 ms and K5 1.70-1.82 ms per frame; per-iteration stages neighbours 0.027 ms, gradient 0.009 ms. Coarse
grid at 4 spacings: 145-425 nodes at 1,800 particles (measured), so ~800-2,300 nodes (1,600-4,600 unknowns) at 10K.
- A dense float64 solve as here is out of the question in a frame. Matrix-free PCG on A_c (one matvec = prolongate,
  two pair passes for J and J^T, restrict: about one gradient stage plus scatters, ~0.02-0.03 ms), 20-30 iterations
  for the first active-set pass and ~10 each for warm-started passes 2-3: ~1.0-1.5 ms including launch overhead in a
  CUDA graph. A geometric multigrid V-cycle on the node grid instead of PCG: maybe 0.3-0.6 ms.
- Active-set checks (density at the trial point, 2-3 times) and the line search (neighbour refresh + Phi, 1-2 times):
  ~0.1-0.2 ms.
- So K3 + coarse + J1 ~ 1.5-2.7 ms at 10K: inside 4 ms, but the coarse step costs about as much as the 3 learned
  iterations, and on these results it only earns its cost on soft water.


### Goal gate

Coarse rows are v2. Compression is the worst per-scene p99 of C (max C after the semicolon). The dam-front reference (1.42 m at 0.5 s) is the exact implicit solve at 1,800 particles and is reused at 5,000. ms/frame is torch on a shared 5090, not a CUDA cost. "-" = not run (or diverged before the metric).

| method | N | pool < 0.1 m/s | waves travel (mid/near >= 0.6, mid amp >= 0.04 m) | U-tube equalises (final abs < 0.02 m) | compression < 5% (worst p99 C; max) | dam front 0.5 s within 10% of 1.42 m | torch ms/frame (wave) | diverged |
|---|---|---|---|---|---|---|---|---|
| dfsph-budget | 1800 | fail 0.253 | PASS 0.71 (amp 0.061 m, level x1.01) | PASS 0.003 | fail 0.493; 4.21 | fail 1.59 m | 37 | - |
| dfsph-budget-s4 | 1800 | fail 0.166 | PASS 0.74 (amp 0.068 m, level x1.03) | PASS 0.003 | fail 0.066; 0.67 | fail 1.59 m | 73 | - |
| dfsph-quality-s4 | 1800 | fail 0.112 | PASS 0.75 (amp 0.067 m, level x1.02) | PASS 0.001 | fail 0.052; 0.53 | fail 1.59 m | 116 | - |
| dfsph-quality-s4-xsph | 1800 | PASS 0.057 | PASS 0.74 (amp 0.065 m, level x1.02) | PASS 0.001 | fail 0.051; 0.54 | fail 1.59 m | 107 | - |
| pbf-k6 | 1800 | PASS 0.0038 | PASS 0.77 (amp 0.049 m, level x0.84) | PASS 0.002 | fail 0.832; 3.97 | PASS 1.48 m | 52 | - |
| pbf-x2-k4 | 1800 | PASS 0.0034 | PASS 0.70 (amp 0.055 m, level x0.93) | PASS 0.001 | fail 0.258; 0.95 | fail 1.59 m | 66 | - |
| k3 | 1800 | fail 0.635 | fail 0.33 (amp 0.043 m, level x1.33) | fail 0.163 | PASS 0.025; 0.39 | fail 0.92 m | 112 | - |
| k5 | 1800 | fail 0.604 | fail 0.41 (amp 0.037 m, level x1.27) | fail 0.098 | PASS 0.027; 0.26 | fail 0.97 m | 165 | - |
| k50 | 1800 | fail 0.596 | fail 0.47 (amp 0.038 m, level x1.19) | fail 0.375 | PASS 0.018; 0.19 | fail 1.18 m | 1416 | - |
| k3c4a3 | 1800 | fail 0.426 | fail 0.43 (amp 0.046 m, level x1.24) | fail 0.132 | PASS 0.017; 0.71 | fail 1.59 m | 174 | - |
| k5c4a5 | 1800 | fail 0.436 | fail 0.39 (amp 0.040 m, level x1.25) | fail 0.077 | PASS 0.022; 0.19 | fail 1.59 m | 269 | - |
| k3 (k=500) | 1800 | fail 0.561 | PASS 0.95 (amp 0.042 m, level x1.27) | fail 0.263 | PASS 0.027; 0.76 | PASS 1.36 m | 164 | - |
| k5 (k=500) | 1800 | fail 0.334 | fail 1.07 (amp 0.025 m, level x1.16) | fail 0.210 | PASS 0.041; 0.79 | fail 1.56 m | 240 | - |
| k50 (k=500) | 1800 | PASS 0.0277 | PASS 0.81 (amp 0.050 m, level x0.99) | PASS 0.005 | PASS 0.011; 0.13 | fail 1.59 m | 1831 | - |
| k3c4a3 (k=500) | 1800 | fail 0.278 | PASS 0.79 (amp 0.053 m, level x1.15) | fail 0.046 | PASS 0.024; 0.68 | fail 1.59 m | 347 | - |
| k5c4a5 (k=500) | 1800 | fail 0.181 | PASS 0.66 (amp 0.048 m, level x1.10) | fail 0.034 | PASS 0.020; 0.72 | fail 1.59 m | 356 | - |
| dfsph-budget | 5000 | fail 0.603 | - | - | fail 0.908; 4.56 | - | 65 | wave_tank@0.75s,u_tube@0.183s,dambreak@0.233s |
| dfsph-budget-s4 | 5000 | fail 0.249 | PASS 0.78 (amp 0.067 m, level x1.04) | PASS 0.004 | fail 0.241; 3.59 | fail 1.60 m | 118 | - |
| dfsph-quality-s4 | 5000 | fail 0.106 | PASS 0.76 (amp 0.068 m, level x1.03) | PASS 0.002 | fail 0.148; 4.28 | fail 1.59 m | 181 | - |
| dfsph-quality-s4-xsph | 5000 | PASS 0.0643 | PASS 0.78 (amp 0.068 m, level x1.02) | PASS 0.001 | fail 0.129; 2.16 | - | 171 | dambreak@0.5s |
| pbf-k6 | 5000 | fail 1.15 | fail 2.10 (amp 0.015 m, level x0.77) | PASS 0.002 | fail 6.344; 52.73 | fail 1.19 m | 86 | - |
| pbf-x2-k4 | 5000 | PASS 0.0336 | PASS 0.83 (amp 0.059 m, level x0.86) | PASS 0.005 | fail 1.048; 6.58 | PASS 1.47 m | 112 | - |
| k3 | 5000 | fail 1.04 | fail 0.34 (amp 0.041 m, level x1.36) | fail 0.181 | PASS 0.035; 0.90 | fail 0.85 m | 115 | - |
| k5 | 5000 | fail 1.03 | fail 0.45 (amp 0.042 m, level x1.26) | fail 0.255 | PASS 0.039; 0.82 | fail 0.91 m | 324 | - |
| k50 | 5000 | fail 1.12 | PASS 1.21 (amp 0.105 m, level x1.20) | fail 0.383 | PASS 0.032; 0.76 | fail 1.06 m | 1574 | - |
| k3c4a3 | 5000 | - | fail 0.39 (amp 0.038 m, level x1.29) | fail 0.051 | PASS 0.039; 0.92 | - | 379 | - |
| k5c4a5 | 5000 | - | fail 0.51 (amp 0.040 m, level x1.22) | fail 0.226 | PASS 0.041; 0.54 | - | 483 | - |
| k3 (k=500) | 5000 | fail 1.16 | fail 0.52 (amp 0.048 m, level x1.24) | fail 0.135 | PASS 0.037; 0.94 | fail 1.23 m | 151 | - |
| k3c4a3 (k=500) | 5000 | fail 1.17 | fail 0.59 (amp 0.046 m, level x1.19) | fail 0.065 | fail 0.053; 1.50 | fail 1.59 m | 290 | - |

### Learned e5-b3-long with and without the Galerkin coarse correction

| method | N | k_water | wave mid amp m | transm mid/near | lag deg (c m/s) | wave level ratio | UT 1st zero s | UT period s | UT decay/half | UT final abs m | pool agit m/s | dam front .5/1.0 m | spray % | mean/max c (dam) | ms/frame (wave, torch) | coarse alpha1 % / rel. decrease (wave) | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k3 | 1800 | 500 | 0.0425 | 0.954 | 67.7 (2.22) | 1.265 | 3.15 | - | - | 0.263 | 0.561 | 1.36/1.59 | 3.52 | 0.00269/0.69 | 164 | - | - |
| k5 | 1800 | 500 | 0.0251 | 1.07 | 58.8 (2.55) | 1.161 | 1.08 | 3.32 | 0.679 | 0.21 | 0.334 | 1.56/1.59 | 2.41 | 0.002/0.0714 | 240 | - | - |
| k50 | 1800 | 500 | 0.0505 | 0.809 | 64.8 (2.31) | 0.9943 | 0.566 | 1.97 | 0.609 | 0.005 | 0.0277 | 1.59/1.59 | 2.35 | 0.00248/0.0755 | 1.83e+03 | - | - |
| v1 k3c4 | 1800 | 500 | 0.0282 | 1.15 | 153 (0.979) | 1.341 | 0.7 | 10.9 | 0.068 | 0.0435 | 0.315 | 1.59/1.59 | 5.78 | 0.00216/0.35 | 221 | 42.5 / 0.268 | - |
| v1 k3c4a3 | 1800 | 500 | 0.0411 | 0.56 | 90.2 (1.66) | 1.25 | 0.623 | - | - | 0.159 | 0.265 | 1.59/1.59 | 4.56 | 0.00262/0.574 | 280 | 3.9 / 0.0635 | - |
| v1 k5c4 | 1800 | 500 | 0.104 | 1.87 | 32.3 (4.64) | 1.553 | 0.691 | 11.6 | 0.112 | 0.0466 | 0.268 | 1.59/1.59 | 7.57 | 0.00185/0.189 | 312 | 81.1 / 0.411 | - |
| v1 k5c4a5 | 1800 | 500 | 0.042 | 0.949 | 97.4 (1.54) | 1.14 | 0.662 | 2.56 | 1.15 | 0.0165 | 0.185 | 1.58/1.59 | 2.28 | 0.00214/0.11 | 329 | 5.8 / 0.0718 | - |
| v2 k3c4a3 | 1800 | 500 | 0.0529 | 0.787 | 118 (1.26) | 1.152 | 0.64 | 4.95 | 0.569 | 0.0464 | 0.278 | 1.59/1.59 | 4.51 | 0.00262/0.371 | 347 | 30 / 0.163 | - |
| v2 k5c4a5 | 1800 | 500 | 0.0477 | 0.659 | 120 (1.25) | 1.104 | 0.662 | 3.86 | 1.24 | 0.0343 | 0.181 | 1.59/1.59 | 2.44 | 0.00226/0.0877 | 356 | 31.7 / 0.136 | - |
| k3 | 1800 | scene | 0.0426 | 0.326 | 136 (1.1) | 1.328 | - | - | - | 0.163 | 0.635 | 0.923/1.59 | 3.67 | 0.0003/0.0733 | 112 | - | - |
| k5 | 1800 | scene | 0.0368 | 0.413 | 180 (0.831) | 1.274 | 11.6 | - | - | 0.0977 | 0.604 | 0.971/1.59 | 3.13 | 0.00045/0.0744 | 165 | - | - |
| v1 k3c2 | 1800 | scene | 0.0438 | 1.09 | 98.3 (1.52) | 1.318 | - | - | - | 0.166 | 1.34 | 1.53/1.59 | 7.04 | 0.00068/0.255 | 336 | 1.4 / 0.232 | - |
| v1 k3c2a3 | 1800 | scene | 0.0328 | 0.254 | 151 (0.994) | 1.345 | - | - | - | 0.186 | 0.558 | 1.53/1.59 | 4.87 | 0.00037/0.206 | 252 | 0 / 0.00376 | - |
| v1 k3c4 | 1800 | scene | - | - | - (-) | - | - | - | - | - | 2 | 1.57/1.59 | 11.7 | 0.00049/0.176 | 212 | 24.2 / 0.371 | wave_tank@3.167s,u_tube@5.133s |
| v1 k3c4a0 | 1800 | scene | - | - | - (-) | - | - | - | - | - | 3.75 | 1.59/1.59 | 42.1 | 0.00067/0.281 | 325 | 44.7 / 0.343 | wave_tank@0.783s,u_tube@1.3s |
| v1 k3c4a3 | 1800 | scene | 0.0469 | 0.466 | 132 (1.13) | 1.306 | - | - | - | 0.138 | 0.444 | 1.58/1.59 | 5.87 | 0.00042/0.301 | 219 | 2.2 / 0.023 | - |
| v1 k3c8 | 1800 | scene | - | - | - (-) | - | - | - | - | - | 5.82 | 1.57/1.59 | 35.7 | 0.00073/0.452 | 309 | 87.1 / 0.511 | wave_tank@2.317s,u_tube@2.217s |
| v1 k5c4 | 1800 | scene | - | - | - (-) | - | - | - | - | - | 2.68 | 1.59/1.59 | 19.4 | 0.00073/0.207 | 277 | 33.9 / 0.362 | wave_tank@1.917s,u_tube@7.05s |
| v1 k5c4a5 | 1800 | scene | 0.0336 | 0.313 | 120 (1.25) | 1.222 | 6.23 | 7.71 | 15.4 | 0.181 | 0.456 | 1.58/1.59 | 5.03 | 0.00065/0.229 | 289 | 4.2 / 0.0112 | - |
| v2 k3c2a3 | 1800 | scene | 0.0403 | 0.39 | 133 (1.12) | 1.222 | 1.24 | 7.36 | 3.42 | 0.065 | 0.447 | 1.58/1.59 | 5 | 0.00047/0.135 | 205 | 10.3 / 0.0682 | - |
| v2 k3c4 | 1800 | scene | 0.0754 | 0.399 | 27.7 (5.42) | 2.17 | - | - | - | - | 2.96 | 1.57/1.59 | 14.9 | 0.00043/0.17 | 181 | 99.2 / 0.677 | u_tube@3.283s |
| v2 k3c4a3 | 1800 | scene | 0.0456 | 0.426 | 122 (1.23) | 1.242 | - | - | - | 0.132 | 0.426 | 1.59/1.59 | 6.62 | 0.00046/0.142 | 174 | 21.1 / 0.0662 | - |
| v2 k5c4a5 | 1800 | scene | 0.0399 | 0.394 | 119 (1.26) | 1.245 | 16.6 | - | - | 0.0769 | 0.436 | 1.59/1.59 | 6.01 | 0.00069/0.154 | 269 | 16.7 / 0.0195 | - |
| k3 | 5000 | 500 | 0.048 | 0.517 | 119 (1.26) | 1.237 | 5.54 | - | - | 0.135 | 1.16 | 1.23/1.59 | 4.28 | 0.00345/0.94 | 151 | - | - |
| v2 k3c4a3 | 5000 | 500 | 0.0464 | 0.593 | 93.1 (1.61) | 1.192 | 0.578 | - | - | 0.0646 | 1.17 | 1.59/1.59 | 13 | 0.00284/1.5 | 290 | 31.9 / 0.0788 | - |
| k3 | 5000 | scene | 0.0408 | 0.341 | 130 (1.15) | 1.362 | - | - | - | 0.181 | 1.04 | 0.851/1.58 | 4.06 | 0.00069/0.42 | 115 | - | - |
| k5 | 5000 | scene | 0.0425 | 0.446 | 146 (1.03) | 1.258 | - | - | - | 0.255 | - | -/- | - | -/- | 324 | - | - |
| v1 k3c4 | 5000 | scene | - | - | - (-) | - | - | - | - | - | 1.96 | 1.59/1.6 | 30.6 | 0.0022/4.45 | 276 | 26.2 / 0.358 | wave_tank@3.117s,u_tube@2.083s |
| v1 k3c4a3 | 5000 | scene | 0.0283 | 0.219 | 124 (1.21) | 1.339 | - | - | - | 0.174 | - | -/- | - | -/- | 375 | 2.2 / 0.0145 | - |
| v1 k5c4 | 5000 | scene | - | - | - (-) | - | - | - | - | - | 2.81 | 1.54/1.6 | 31.1 | 0.00094/0.456 | 408 | 26.1 / 0.31 | wave_tank@4.717s,u_tube@1.683s |
| v1 k5c4a5 | 5000 | scene | 0.0417 | 0.405 | 129 (1.17) | 1.245 | - | - | - | 0.26 | - | -/- | - | -/- | 418 | 5 / 0.0103 | - |
| v2 k3c4a3 | 5000 | scene | 0.0375 | 0.392 | 100 (1.5) | 1.286 | 0.819 | - | - | 0.0509 | - | -/- | - | -/- | 379 | 22.8 / 0.0441 | - |
| v2 k5c4a5 | 5000 | scene | 0.04 | 0.507 | 113 (1.33) | 1.222 | 0.833 | - | - | 0.226 | - | -/- | - | -/- | 483 | 21.9 / 0.0303 | - |
