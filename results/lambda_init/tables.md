# λ initialiser prototype: torch PBF twin, classical controls, smoke training (2026-12-14)

Code: `sim/lam_pbf.py` (torch PBF matching engine/pbf.cu), `sim/lam_train.py`. Design: `review/lambda-init-design.md`.
Rows: `match.jsonl`, `controls.jsonl`, `smoke*/summary.json`, `smoke*/curve.jsonl`. Laptop GPU shared with the live
viewer; torch wall times are not GPU cost.

## 1. Torch twin vs CUDA (engine/pbf.py, pbf.cu md5 3652ba429142), 4×6, same initial state

RMS over particles of the position difference, and RMS over h-wide columns of the p95 surface height, in mm. "CUDA
rerun" is a second CUDA engine on the same input: its counting-sort atomics change the summation order, so it is the
chaos floor any bitwise-different implementation must reach.

| scene | N | t (s) | pos torch32 | pos torch64 | pos CUDA rerun | height torch32 | height torch64 | height CUDA rerun |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dam break | 1,800 | 1 frame | 1.0e-4 | 1.2e-4 | 0.9e-4 | 0.8e-4 | 1.5e-4 | 1.0e-4 |
| dam break | 1,800 | 0.5 | 20.0 | 21.3 | 21.6 | 4.8 | 4.5 | 4.3 |
| dam break | 1,800 | 1.0 | 107 | 112 | 111 | 158 | 92 | 172 |
| dam break | 1,800 | 2.0 | 304 | 325 | 327 | 28.8 | 20.9 | 49.9 |
| U-tube | 1,782 | 1 frame | 0.8e-4 | 1.0e-4 | 0.7e-4 | 0.4e-4 | 1.2e-4 | 0.4e-4 |
| U-tube | 1,782 | 0.5 | 21.2 | 19.9 | 19.1 | 3.4 | 4.0 | 3.6 |
| U-tube | 1,782 | 1.0 | 86.8 | 82.7 | 83.0 | 3.7 | 4.0 | 4.7 |
| U-tube | 1,782 | 2.0 | 146 | 139 | 141 | 5.9 | 4.6 | 4.5 |
| wave tank | 1,840 | 1 frame | 1.2e-4 | 1.7e-4 | 1.0e-4 | 0.3e-4 | 0.5e-4 | 0.1e-4 |
| wave tank | 1,840 | 0.5 | 4.1 | 4.6 | 4.8 | 1.9 | 2.5 | 1.5 |
| wave tank | 1,840 | 1.0 | 12.8 | 12.8 | 13.0 | 4.0 | 4.8 | 4.0 |
| wave tank | 1,840 | 2.0 | 72.7 | 66.5 | 65.3 | 5.6 | 5.4 | 5.2 |

One frame agrees to 0.1 µm (fp32 rounding). After that the torch-vs-CUDA difference is indistinguishable from the
CUDA-vs-CUDA rerun difference: the twin is as faithful as the CUDA engine is to itself. Spacing 12–13 mm.

## 2. Classical controls at 1.8K (torch twin)

Pool (1.6 × 0.25 m, jitter 0.01): RMS speed and bulk C over 7–10 s (PBF_AUDIT §3 definitions); mean C⁺ = mean over all
particles of max(C, 0) at the last λ pass, second half of the run. Wave tank: mid-tank (x = 0.75 m) amplitude
√2·std of the p95 height, 2–8 s. Dam break: p98 front for y < 0.1 m at 0.4 s. ws = deterministic warm start
Λ⁽⁰⁾ = γ·Λ_prev applied with one extra Δ pass; cheb = Chebyshev ρ. Gate: pool < 20 mm/s, wave ±20 % of 4×6.

| config | pool RMS (mm/s) | bulk C mean / p99 (%) | pool mean C⁺ | wave amp (mm) | dam front (m) | gate |
|---|---:|---:|---:|---:|---:|---|
| 4×6 | 2.0 | 0.46 / 1.60 | 0.0041 | 59.8 | 1.367 | ref |
| 4×4 | 2.0 | 0.76 / 2.67 | 0.0069 | 60.3 | 1.367 | pass |
| 4×3 | 58.5 | 0.86 / 2.64 | 0.0080 | 61.8 | 1.371 | fail (pool) |
| 4×2 | 9.4 | 1.64 / 5.62 | 0.0151 | 62.0 | 1.368 | pass |
| 4×1 | 1,098 | −10.5 / 20.3 | 0.0401 | 109 (noise) | 1.580 | fail (boils) |
| 4×2 ws0.3 | 5.4 | 1.19 / 4.07 | 0.0106 | 63.6 | 1.367 | pass |
| **4×2 ws0.5** | **3.9** | **0.85 / 2.93** | 0.0076 | 62.7 | 1.370 | **pass** |
| 4×2 ws0.65 | 46.7 | 0.53 / 2.92 | 0.0053 | 62.6 | 1.376 | fail (pool) |
| 4×2 ws0.8 | 72.9 | −0.12 / 1.57 | 0.0029 | 64.1 | 1.384 | fail (pool) |
| 4×1 ws0.5 | 588 | −6.9 / 15.4 | 0.0188 | 68.7 | 1.525 | fail (boils) |
| 4×1 ws0.8 | 354 | −7.5 / 5.8 | 0.0077 | 63.4 | 1.451 | fail (boils) |
| 4×2 cheb0.7 | 96.5 | 0.92 / 4.83 | 0.0099 | 168 | 1.540 | fail |
| 4×2 ws0.5 cheb0.7 | 97.1 | −0.25 / 2.59 | 0.0043 | 64.4 | 1.385 | fail (pool) |

The twin reproduces the WGSL audit at 1.8K (PBF_AUDIT §4: 4×6 bulk C 0.46 / 1.6 %, 4×2 1.64 / 5.5 %, 8.6 mm/s,
4×1 boils at 1,072 mm/s, front 1.367–1.375).

## 3. Smoke training (≤ 1.8K, 200 steps, learned + 4×1 ≈ classical 4×2 cost)

Bank: 7 scenes (pool, dam break, U-tube, wave tank, pipe, hourglass, random obstacles), N 1,246–1,672, 84 train /
14 eval states. Eval = mean loss over the 14 eval states (one-frame unroll).

| run | arm | eval loss | C⁺ term | div term | teacher | complementarity |
|---|---|---:|---:|---:|---:|---:|
| v1 (γ 0.8, no compl.) | step 0 = ws0.8 + 4×1 | 5.63 | 0.72 | 5.43 | 21.9 | – |
| v1 | after 200 steps | 3.08 | 0.26 | 3.11 | 12.7 | – |
| v1 | ws0.8 + 4×2 (matched cost) | 3.87 | 0.29 | 4.41 | 13.7 | – |
| v2 (γ 0.5, compl. κ 1) | step 0 = ws0.5 + 4×1 | 15.21 | 4.86 | 9.85 | 45.3 | 0.90 |
| v2 | after 200 steps | 4.51 | 1.08 | 3.15 | 14.8 | 0.37 |
| v2 | ws0.5 + 4×2 (matched cost) | 5.36 | 1.73 | 3.22 | 18.2 | 0.21 |
| v2 | cold 4×2 (network off) | 7.41 | 2.90 | 3.25 | 27.5 | 0.13 |

v2 training loss, 20-step means: 14.6, 18.6, 12.1, 4.7, 3.8, 5.0, 5.7, 8.3, 7.8, 4.1 (all finite; grad norm ≤ 60
before clipping at 1). Per-state losses vary 10× across scenes, so the curve is noisy; the eval set is fixed.

Closed loop, pool 1.8K, 3–6 s (scratch check on the saved weights):

| arm | pool RMS (mm/s) | bulk C mean / p99 / p1 (%) | mean particle height (mm) |
|---|---:|---:|---:|
| 4×6 (reference) | 6.1 | 0.46 / 1.61 / −0.25 | 125.6 |
| ws0.5 + 4×2 | 6.6 | 0.85 / 2.92 / −0.47 | 124.9 |
| ws0.5 + 4×1 (v2 step 0) | 560 | −7.6 / 12.9 / −46 | 143.7 |
| v1 learned + 4×1 | 6.4 | −3.4 / −0.1 / −19.6 | 129.5 (inflated +3 %) |
| v2 learned + 4×1 | 75 | −0.65 / 1.58 / −4.5 | 126.7 |

Wave tank 4 s, mid amplitude: v2 learned + 4×1 66.8 mm, ws0.5 + 4×2 65.4, cold 4×2 67.3.
