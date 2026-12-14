# Classical baselines vs the learned optimizer (sim/baselines.py)

Fleet runs (RTX 5090, torch, 4 jobs per box) of `python baselines.py --methods ... --count N`. Rows: `rows.jsonl`
(the `job` field names the fleet job). Scenes and metrics are described in the baselines.py docstring. ms/frame is
torch wall time on a shared box: indicative only, not a CUDA cost.

Methods:
- `dfsph-budget`: DFSPH, 2 substeps per 60 Hz frame, 2 divergence + 4 density relaxed-Jacobi iterations (omega 0.5),
  pressure warm start. `-s4`: 4 substeps. `-xsph`: XSPH 0.05.
- `dfsph-quality`: tolerance 0.1% (complementarity error), caps 50 / 100 iterations.
- `pbf-k6`: PBF at 60 Hz, 6 iterations; `pbf-x2-k4`: 2 x 120 Hz, 4 iterations; omega 0.5 (`-w1.0`: omega 1).
- `learned-kN`: e5-b3-long, N learned iterations + 1 Jacobi finish (sweep.make_stepper).

Measured findings:
- The first classical runs (bottom table) projected particles to distance 0 from walls and obstacles
  (fluid.packed_clamp_box). On the wave tank the paddle's bottom face lies on the floor, floor particles were projected
  onto it and leaked under, and every 2-substep DFSPH variant diverged (0.12-1.7 s). Projecting to half a spacing
  (`clamp_radius`, where the soft walls rest) fixed the wave tank for all variants. The top table is the final code.
- DFSPH at 2 substeps (dt = 1/120 s) is not stable at this stiffness/kernel: at 1,800 particles the quality variant
  diverges on the dam break at 0.52 s; at 5,000 both 2-substep variants diverge on 3-4 scenes. 4 substeps are stable
  everywhere measured.
- DFSPH still pool churn without viscosity: 0.10-0.17 m/s at 4 substeps (quality / budget); XSPH 0.05 brings it to
  0.057-0.064 m/s.
- PBF at omega 0.5 keeps the pool still (0.003-0.03 m/s) but compresses: worst p99 C 0.26 (x2-k4, 1,800) to 6.3
  (k6, 5,000, collapsed); dam-break max C 1-53. omega 1 makes the k6 pool churn (0.33 m/s).
- Every classical method that stays finite and uncollapsed carries waves (mid/near 0.70-0.83, mid amplitude
  0.05-0.07 m, speed 1.14-1.24 m/s against 1.36 m/s linear theory) and equalises the U-tube (final |L-R| <= 5 mm;
  DFSPH period 1.76-1.95 s against ~1.6-1.8 s estimated; PBF periods scatter, 0.69-1.92 s).
- The learned e5-b3-long at the scene stiffness does neither, at K5 or K50: mid/near 0.46-0.47 (K50 at 5,000: 1.21,
  but at 4.2 m/s apparent speed, not a clean wave), the mean level inflates 19-29%, the U-tube stays 0.15-0.38 m apart after 20 s (K50 never crosses zero: the state locks), and the pool churns
  at 0.6 m/s (1.0 m/s at 5,000). More learned iterations do not fix it, so it is not only unconverged long modes.
- Dam-break front at 0.5 s (p99 x): learned 0.91-1.18 m, exact-solve reference 1.42 m (1,800), DFSPH 1.59 m (at the
  far wall), PBF 1.19-1.59 m. The 1.0 s front is at the wall (1.58-1.60 m) for every method.

Hypotheses (not tested here): the DFSPH 2-substep instability is the warm start acting as an integral term with too
few iterations per substep; the DFSPH pool churn is start-up settling energy that nothing dissipates; PBF compression
comes from the Wendland gradient vanishing at r -> 0 (no repulsion between overlapping particles).


### Classical baselines (clamp_radius, final code)

| method | N | k_water | wave mid amp m | transm mid/near | lag deg (c m/s) | wave level ratio | UT 1st zero s | UT period s | UT decay/half | UT final abs m | pool agit m/s | dam front .5/1.0 m | spray % | mean/max c (dam) | ms/frame (wave, torch) | coarse alpha1 % / rel. decrease (wave) | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dfsph-budget | 1800 | scene | 0.0612 | 0.711 | 126 (1.19) | 1.012 | 0.488 | 1.76 | 0.675 | 0.0025 | 0.253 | 1.59/1.59 | 6.69 | 0.0362/3.37 | 37.1 | - | - |
| dfsph-budget-s4 | 1800 | scene | 0.0675 | 0.745 | 125 (1.2) | 1.032 | 0.51 | 1.92 | 0.591 | 0.0028 | 0.166 | 1.59/1.59 | 5.04 | 0.00455/0.666 | 73.4 | - | - |
| dfsph-budget-s4-xsph | 1800 | scene | 0.0683 | 0.76 | 124 (1.21) | 1.027 | 0.513 | 1.9 | 0.609 | 0.0045 | 0.11 | 1.59/1.59 | 2.59 | 0.00455/0.65 | 73.8 | - | - |
| dfsph-quality | 1800 | scene | 0.067 | 0.791 | 123 (1.22) | 1.008 | 0.482 | 1.82 | 0.647 | 0.0018 | 0.103 | -/- | 0.49 | 0.0438/3 | 120 | - | dambreak@0.517s |
| dfsph-quality-s4 | 1800 | scene | 0.0668 | 0.748 | 124 (1.21) | 1.025 | 0.514 | 1.93 | 0.609 | 0.0009 | 0.112 | 1.59/1.59 | 3.95 | 0.00359/0.511 | 116 | - | - |
| dfsph-quality-s4-xsph | 1800 | scene | 0.0654 | 0.742 | 122 (1.23) | 1.02 | 0.515 | 1.95 | 0.517 | 0.001 | 0.057 | 1.59/1.59 | 2.5 | 0.00351/0.541 | 107 | - | - |
| dfsph-quality-xsph | 1800 | scene | 0.0655 | 0.789 | 121 (1.24) | 1.004 | 0.487 | 1.76 | 0.767 | 0.017 | 0.0613 | -/- | 1.16 | 0.0483/4.61 | 105 | - | dambreak@0.517s |
| pbf-k6 | 1800 | scene | 0.049 | 0.771 | 130 (1.15) | 0.8358 | 0.535 | 1.17 | 0.767 | 0.0022 | 0.0038 | 1.48/1.59 | 5.82 | 0.155/3.97 | 51.6 | - | - |
| pbf-k6-w1.0 | 1800 | scene | 0.0122 | 1.94 | 23.5 (6.38) | 1.048 | 0.542 | 1.62 | 1.38 | 0.005 | 0.326 | 1.57/1.59 | 8.27 | 0.0896/3.57 | 52.1 | - | - |
| pbf-x2-k4 | 1800 | scene | 0.0546 | 0.704 | 124 (1.21) | 0.9293 | 0.504 | 1.91 | 0.634 | 0.0009 | 0.0034 | 1.59/1.59 | 2.7 | 0.0625/0.95 | 66.4 | - | - |
| pbf-x2-k4-w1.0 | 1800 | scene | 0.061 | 0.762 | 127 (1.18) | 0.9857 | 0.523 | 1.92 | 0.782 | 0.0123 | 0.198 | 1.59/1.59 | 4.14 | 0.0294/0.858 | 68.5 | - | - |
| dfsph-budget | 5000 | scene | - | - | - (-) | - | - | - | - | - | 0.603 | -/- | 0 | 0.151/6.81 | 65.3 | - | wave_tank@0.75s,u_tube@0.183s,dambreak@0.233s |
| dfsph-budget-s4 | 5000 | scene | 0.0672 | 0.78 | 124 (1.21) | 1.044 | 0.497 | 1.84 | 0.648 | 0.0039 | 0.249 | 1.6/1.6 | 5.52 | 0.0144/3.59 | 118 | - | - |
| dfsph-quality | 5000 | scene | - | - | - (-) | - | - | - | - | - | - | -/- | 0 | 0.0409/3.36 | 280 | - | wave_tank@0.133s,u_tube@0.167s,pool@1.067s,dambreak@0.15s |
| dfsph-quality-s4 | 5000 | scene | 0.0676 | 0.756 | 125 (1.2) | 1.029 | 0.498 | 1.86 | 0.629 | 0.0023 | 0.106 | 1.59/1.6 | 4.72 | 0.00821/4.28 | 181 | - | - |
| dfsph-quality-s4-xsph | 5000 | scene | 0.0683 | 0.783 | 123 (1.22) | 1.025 | 0.5 | 1.88 | 0.638 | 0.0007 | 0.0643 | -/- | 0.01 | 0.00989/4.85 | 171 | - | dambreak@0.5s |
| pbf-k6 | 5000 | scene | 0.0149 | 2.1 | 103 (1.45) | 0.769 | 0.768 | 1.35 | 0.576 | 0.0024 | 1.15 | 1.19/1.6 | 3.17 | 1.33/52.7 | 86.2 | - | - |
| pbf-x2-k4 | 5000 | scene | 0.0592 | 0.827 | 131 (1.14) | 0.8637 | 0.563 | 0.687 | 0.751 | 0.0054 | 0.0336 | 1.47/1.6 | 10.8 | 0.158/6.58 | 112 | - | - |

### Learned e5-b3-long (K learned + J1)

| method | N | k_water | wave mid amp m | transm mid/near | lag deg (c m/s) | wave level ratio | UT 1st zero s | UT period s | UT decay/half | UT final abs m | pool agit m/s | dam front .5/1.0 m | spray % | mean/max c (dam) | ms/frame (wave, torch) | coarse alpha1 % / rel. decrease (wave) | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| learned-k5 | 1800 | scene | 0.043 | 0.473 | 136 (1.1) | 1.291 | 9.22 | - | - | 0.145 | 0.595 | 1.01/1.58 | 3.63 | 0.00044/0.0836 | 157 | - | - |
| learned-k50 | 1800 | scene | 0.0379 | 0.469 | 85.1 (1.76) | 1.189 | - | - | - | 0.375 | 0.596 | 1.18/1.59 | 2.67 | 0.00038/0.0693 | 1.42e+03 | - | - |
| learned-k5 | 5000 | scene | 0.0443 | 0.458 | 152 (0.988) | 1.252 | - | - | - | 0.259 | 1.03 | 0.91/1.59 | 2.92 | 0.00081/0.251 | 344 | - | - |
| learned-k50 | 5000 | scene | 0.105 | 1.21 | 35.7 (4.21) | 1.201 | - | - | - | 0.383 | 1.12 | 1.06/1.59 | 2.56 | 0.00042/0.0828 | 1.57e+03 | - | - |

### Superseded: classical with the distance-0 box clamp (wave-tank DFSPH divergence)

| method | N | k_water | wave mid amp m | transm mid/near | lag deg (c m/s) | wave level ratio | UT 1st zero s | UT period s | UT decay/half | UT final abs m | pool agit m/s | dam front .5/1.0 m | spray % | mean/max c (dam) | ms/frame (wave, torch) | coarse alpha1 % / rel. decrease (wave) | diverged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dfsph-budget | 1800 | scene | - | - | - (-) | - | 0.5 | 1.81 | 0.661 | 0.0039 | 0.265 | 1.6/1.6 | 6.26 | 0.0311/2.26 | 68.9 | - | wave_tank@0.117s |
| dfsph-budget-s4 | 1800 | scene | 0.0693 | 0.765 | 124 (1.21) | 1.034 | 0.505 | 1.92 | 0.64 | 0.0022 | 0.173 | 1.59/1.6 | 6.1 | 0.00259/0.422 | 134 | - | - |
| dfsph-budget-s4-xsph | 1800 | scene | 0.0703 | 0.763 | 126 (1.19) | 1.034 | 0.508 | 1.89 | 0.633 | 0.0032 | 0.12 | 1.59/1.6 | 4.15 | 0.0025/0.379 | 140 | - | - |
| dfsph-quality | 1800 | scene | - | - | - (-) | - | 0.501 | 1.83 | 0.663 | 0.0037 | 0.0912 | 1.6/1.6 | 7.64 | 0.0208/7.03 | 90.3 | - | wave_tank@1.717s |
| dfsph-quality-xsph | 1800 | scene | - | - | - (-) | - | 0.501 | 1.85 | 0.66 | 0.0014 | 0.0522 | 1.6/1.6 | 5 | 0.0168/2.5 | 138 | - | wave_tank@0.133s |
| pbf-k6 | 1800 | scene | 0.0459 | 0.947 | 170 (0.885) | 0.8115 | 0.53 | 2.94 | 0.682 | 0.0032 | 0.0048 | 1.48/1.6 | 6.33 | 0.148/3.3 | 83.7 | - | - |
| pbf-x2-k4 | 1800 | scene | 0.0522 | 0.699 | 128 (1.17) | 0.9205 | 0.495 | 1.8 | 0.627 | 0.0009 | 0.0051 | 1.59/1.6 | 3.29 | 0.0629/1.02 | 111 | - | - |
