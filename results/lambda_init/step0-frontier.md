
### N = 5000

| arm | spec | seeds | pool RMS mm/s | bulk C mean / p99 % | wave amp mm / dphase | U cross / ext1 / ext2 / final % | front / arrival | gate | ms | fails |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| - | 4x2 | 2 | 415.7 | 1.71 / 25.1 | 91.1 / -3 | 0.567 / -0.17 / -0.03 / 20.8 | 1.390 / 0.467 | fail | 0.46 | pool/s0: pool 408 mm/s; wave/s0: wave amp 91/62; u_tu/s0: U final 11 % |
| - | 4x2:rel | 2 | 607.9 | 0.49 / 31.3 | 84.6 / 9 | 0.600 / -0.88 / 0.26 / 29.1 | 1.400 / 0.450 | fail | 0.46 | pool/s0: pool 599 mm/s; wave/s0: wave amp 85/62; u_tu/s0: U final 29 % |
| - | 4x2:ws0.3 | 2 | 19.1 | 3.32 / 13.1 | 63.7 / -3 | 0.533 / -1.32 / 0.27 / 1.7 | 1.346 / 0.467 | PASS | 0.53 |  |
| - | 4x2:ws0.4 | 2 | 11.1 | 2.89 / 11.2 | 63.7 / -2 | 0.733 / -1.40 / 0.31 / 25.4 | 1.354 / 0.467 | fail | 0.53 | u_tu/s0: U final 25 %; u_tu/s1: U final 17 % |
| - | 4x2:ws0.5 | 2 | 5.8 | 2.43 / 9.4 | 64.2 / -3 | 0.717 / -1.33 / 0.15 / 21.8 | 1.367 / 0.467 | fail | 0.53 | u_tu/s0: U final 22 %; u_tu/s1: U final 14 % |
| - | 4x2:ws0.5:rel | 2 | 93.0 | 2.61 / 19.1 | 65.7 / -4 | 0.600 / -1.14 / 0.59 / 13.6 | 1.376 / 0.467 | fail | 0.53 | pool/s0: pool 93 mm/s; u_tu/s0: U final 13 %; pool/s1: pool 93 mm/s |
| - | 4x2:ws0.6 | 2 | 103.4 | 1.91 / 10.4 | 65.9 / -2 | 0.650 / -0.96 / 0.64 / 23.3 | 1.384 / 0.467 | fail | 0.53 | pool/s0: pool 103 mm/s; u_tu/s0: U final 23 %; pool/s1: pool 86 mm/s |
| - | 4x2:ws0.65 | 2 | 102.3 | 1.52 / 8.7 | 91.1 / 9 | 0.733 / -0.38 / 1.05 / 29.4 | 1.396 / 0.467 | fail | 0.53 | pool/s0: pool 102 mm/s; wave/s0: wave amp 91/62; u_tu/s0: U no decay, U final 14 % |
| - | 4x2:ws0.8 | 2 | 817.2 | -10.01 / 13.3 | 96.3 / 40 | 0.517 / -0.32 / 0.15 / 25.1 | 1.572 / 0.417 | fail | 0.53 | pool/s0: pool 769 mm/s; wave/s0: wave amp 96/62; u_tu/s0: U final 23 % |
| - | 4x2:ws0.8:rel | 2 | 701.4 | -3.98 / 19.9 | 100.2 / 9 | 0.533 / -0.20 / 0.56 / 27.0 | 1.445 / 0.450 | fail | 0.53 | pool/s0: pool 662 mm/s; wave/s0: wave amp 92/62; u_tu/s0: U final 11 % |
| - | 4x2:ws1:rel | 2 | 1223.7 | -9.96 / 17.6 | 97.9 / 56 | 0.817 / -0.05 / 0.60 / 18.1 | 1.582 / 0.400 | fail | 0.53 | pool/s0: pool 1224 mm/s; wave/s0: wave amp 86/62; u_tu/s0: U no decay, U final 18 % |
| - | 4x2:ws0.8-bulk | 2 | 469.6 | -1.92 / 16.0 | 75.1 / 5 | 0.483 / -0.68 / 0.37 / 9.4 | 1.415 / 0.450 | fail | 0.59 | pool/s0: pool 446 mm/s; u_tu/s0: U final 9 %; pool/s1: pool 470 mm/s |
| - | 4x2:ws0.8-bulk:rel | 2 | 432.7 | -0.39 / 21.6 | 75.6 / 2 | 0.483 / -0.73 / 0.43 / 8.6 | 1.412 / 0.467 | fail | 0.59 | pool/s0: pool 433 mm/s; wave/s0: wave amp 76/62; u_tu/s0: U final 7 % |
| - | 4x3 | 2 | 113.1 | 2.18 / 7.7 | 65.2 / -4 | 0.767 / -0.08 / 0.11 / 38.9 | 1.392 / 0.467 | fail | 0.59 | pool/s0: pool 112 mm/s; u_tu/s0: U final 39 %; pool/s1: pool 113 mm/s |
| - | 4x3:rel | 2 | 500.4 | 0.13 / 20.1 | 94.3 / 2 | 0.783 / -0.08 / 0.32 / 22.5 | 1.459 / 0.450 | fail | 0.59 | pool/s0: pool 500 mm/s; wave/s0: wave amp 94/62; u_tu/s0: U no decay, U final 21 % |
| - | 4x3:ws0.3 | 2 | 78.7 | 1.63 / 5.7 | 65.1 / -3 | 0.600 / -0.78 / 0.62 / 14.6 | 1.376 / 0.467 | fail | 0.66 | pool/s0: pool 78 mm/s; pool/s1: pool 79 mm/s; u_tu/s1: U final 15 % |
| - | 4x3:ws0.4 | 2 | 68.2 | 1.45 / 5.1 | 64.4 / -1 | 0.467 / -0.76 / 0.29 / 4.6 | 1.371 / 0.467 | fail | 0.66 | pool/s0: pool 68 mm/s; pool/s1: pool 68 mm/s |
| - | 4x3:ws0.5 | 2 | 62.4 | 1.25 / 5.0 | 64.9 / 0 | 0.500 / -0.58 / 0.31 / 6.1 | 1.374 / 0.467 | fail | 0.66 | pool/s0: pool 62 mm/s; pool/s1: pool 62 mm/s; u_tu/s1: U final 6 % |
| - | 4x3:ws0.5:rel | 2 | 429.3 | -0.09 / 18.9 | 71.3 / 7 | 1.883 / -0.11 / 0.66 / 15.9 | 1.420 / 0.450 | fail | 0.66 | pool/s0: pool 421 mm/s; u_tu/s0: U no decay, U final 16 %; pool/s1: pool 429 mm/s |
| - | 4x3:ws0.6 | 2 | 83.2 | 1.05 / 6.3 | 65.3 / 2 | 0.500 / -0.56 / 0.32 / 8.0 | 1.380 / 0.467 | fail | 0.66 | pool/s0: pool 83 mm/s; u_tu/s0: U final 5 %; pool/s1: pool 81 mm/s |
| - | 4x3:ws0.65 | 2 | 82.4 | 0.88 / 5.6 | 68.1 / -0 | 0.517 / -0.62 / 0.38 / 26.8 | 1.383 / 0.467 | fail | 0.66 | pool/s0: pool 82 mm/s; u_tu/s0: U final 27 %; pool/s1: pool 80 mm/s |
| - | 4x3:ws0.8 | 2 | 149.7 | -0.83 / 4.1 | 113.7 / -5 | 0.467 / -0.77 / 0.61 / 33.0 | 1.420 / 0.450 | fail | 0.66 | pool/s0: pool 131 mm/s; wave/s0: wave amp 114/62; u_tu/s0: U final 10 % |
| - | 4x3:ws0.8:rel | 2 | 406.5 | -0.72 / 14.5 | 85.9 / -6 | 0.583 / -0.59 / 0.42 / 28.6 | 1.415 / 0.450 | fail | 0.66 | pool/s0: pool 290 mm/s; wave/s0: wave amp 80/62; u_tu/s0: U final 29 % |
| - | 4x3:ws1:rel | 2 | 1039.3 | -8.96 / 11.2 | 134.8 / 43 | 1.483 / -0.11 / 0.28 / 28.3 | 1.571 / 0.417 | fail | 0.66 | pool/s0: pool 1039 mm/s; wave/s0: wave amp 90/62; u_tu/s0: U no decay, U final 14 % |
| - | 4x3:ws0.8-bulk | 2 | 220.2 | -0.34 / 7.3 | 74.3 / 1 | 0.500 / -0.63 / 0.45 / 8.3 | 1.400 / 0.450 | fail | 0.72 | pool/s0: pool 196 mm/s; u_tu/s0: U final 8 %; pool/s1: pool 220 mm/s |
| - | 4x3:ws0.8-bulk:rel | 2 | 261.2 | 0.17 / 15.6 | 72.8 / 3 | 0.700 / -0.15 / 0.47 / 33.2 | 1.415 / 0.450 | fail | 0.72 | pool/s0: pool 258 mm/s; u_tu/s0: U no decay, U final 33 %; pool/s1: pool 261 mm/s |
| - | 4x4 | 2 | 2.5 | 2.19 / 7.6 | 62.9 / -1 | 0.467 / -0.68 / 0.33 / 4.3 | 1.368 / 0.467 | PASS | 0.72 |  |
| - | 4x4:rel | 2 | 61.3 | 2.16 / 14.4 | 65.2 / -1 | 0.600 / -1.13 / 0.79 / 21.2 | 1.384 / 0.467 | fail | 0.72 | pool/s0: pool 60 mm/s; u_tu/s0: U final 7 %; pool/s1: pool 61 mm/s |
| - | 4x4:ws0.3 | 2 | 2.5 | 1.60 / 5.9 | 63.3 / -1 | 0.467 / -0.64 / 0.30 / 2.5 | 1.370 / 0.467 | PASS | 0.83 |  |
| - | 4x4:ws0.4 | 2 | 3.1 | 1.38 / 5.1 | 63.7 / 0 | 0.483 / -0.64 / 0.32 / 5.1 | 1.373 / 0.467 | fail | 0.83 | u_tu/s0: U final 5 % |
| - | 4x4:ws0.5 | 2 | 2.6 | 1.16 / 4.2 | 64.2 / 1 | 0.500 / -0.60 / 0.34 / 5.9 | 1.380 / 0.467 | fail | 0.83 | u_tu/s0: U final 6 % |
| - | 4x4:ws0.5:rel | 2 | 22.2 | 1.18 / 10.7 | 64.5 / -2 | 0.500 / -0.69 / 0.68 / 9.8 | 1.383 / 0.467 | fail | 0.83 | u_tu/s0: U final 10 %; pool/s1: pool 22 mm/s |
| - | 4x4:ws0.6 | 2 | 63.4 | 0.90 / 5.1 | 66.6 / -2 | 0.483 / -0.63 / 0.37 / 5.8 | 1.388 / 0.467 | fail | 0.83 | pool/s0: pool 63 mm/s; u_tu/s0: U final 6 %; pool/s1: pool 63 mm/s |
| - | 4x4:ws0.65 | 2 | 58.9 | 0.72 / 4.3 | 67.0 / -0 | 0.517 / -0.68 / 0.45 / 10.4 | 1.393 / 0.450 | fail | 0.83 | pool/s0: pool 58 mm/s; u_tu/s0: U final 10 %; pool/s1: pool 59 mm/s |
| - | 4x4:ws0.8 | 2 | 99.5 | -0.41 / 2.8 | 119.6 / -5 | 0.450 / -0.09 / 0.21 / 45.6 | 1.438 / 0.450 | fail | 0.83 | pool/s0: pool 99 mm/s; wave/s0: wave amp 120/62; u_tu/s0: U final 27 % |
| - | 4x4:ws0.8:rel | 2 | 427.5 | -2.62 / 14.1 | 76.6 / 9 | 0.550 / -0.65 / 0.64 / 15.4 | 1.448 / 0.450 | fail | 0.83 | pool/s0: pool 428 mm/s; wave/s0: wave amp 77/62; u_tu/s0: U final 10 % |
| - | 4x4:ws1:rel | 2 | 882.2 | -7.43 / 11.3 | 127.5 / 26 | 0.600 / -0.32 / 0.10 / 41.2 | 1.566 / 0.417 | fail | 0.83 | pool/s0: pool 875 mm/s; wave/s0: wave amp 127/62; u_tu/s0: U final 41 % |
| - | 4x4:ws0.8-bulk | 2 | 122.8 | 0.02 / 3.8 | 72.3 / -1 | 0.517 / -0.61 / 0.38 / 10.8 | 1.411 / 0.467 | fail | 0.95 | pool/s0: pool 117 mm/s; u_tu/s0: U final 11 %; pool/s1: pool 123 mm/s |
| - | 4x4:ws0.8-bulk:rel | 2 | 257.7 | -0.49 / 14.1 | 74.2 / 1 | 0.517 / -0.62 / 0.39 / 4.0 | 1.416 / 0.450 | fail | 0.95 | pool/s0: pool 256 mm/s; pool/s1: pool 258 mm/s |
| - | 4x6 | 2 | 2.4 | 1.44 / 4.9 | 63.3 / 0 | 0.500 / -0.56 / 0.30 / 2.8 | 1.373 / 0.467 | PASS | 1.18 |  |
| - | 4x6:ws0.3 | 2 | 2.8 | 1.03 / 3.7 | 63.4 / 1 | 0.500 / -0.55 / 0.29 / 1.3 | 1.374 / 0.467 | PASS | 1.29 |  |
| - | 4x6:ws0.4 | 2 | 2.1 | 0.89 / 3.2 | 63.7 / 1 | 0.500 / -0.55 / 0.31 / 2.7 | 1.378 / 0.467 | PASS | 1.29 |  |
| - | 4x6:ws0.5 | 2 | 2.2 | 0.74 / 2.7 | 63.2 / 0 | 0.500 / -0.56 / 0.31 / 4.0 | 1.382 / 0.467 | PASS | 1.29 |  |
| - | 4x6:ws0.6 | 2 | 24.8 | 0.59 / 2.5 | 63.8 / 1 | 0.500 / -0.55 / 0.34 / 4.9 | 1.386 / 0.467 | fail | 1.29 | pool/s0: pool 25 mm/s; pool/s1: pool 23 mm/s |
| - | 4x6:ws0.65 | 2 | 42.8 | 0.50 / 2.8 | 65.4 / 0 | 0.500 / -0.56 / 0.35 / 6.5 | 1.389 / 0.467 | fail | 1.29 | pool/s0: pool 43 mm/s; pool/s1: pool 42 mm/s; u_tu/s1: U final 7 % |
| - | 4x6:ws0.8 | 2 | 69.8 | -0.18 / 1.7 | 76.7 / -4 | 0.550 / -0.97 / 0.50 / 25.5 | 1.399 / 0.467 | fail | 1.29 | pool/s0: pool 70 mm/s; u_tu/s0: U final 22 %; pool/s1: pool 69 mm/s |
| - | 4x6:ws0.8-bulk | 2 | 97.3 | 0.07 / 2.5 | 69.5 / -1 | 0.483 / -0.59 / 0.36 / 5.5 | 1.397 / 0.467 | fail | 1.41 | pool/s0: pool 97 mm/s; u_tu/s0: U final 5 %; pool/s1: pool 97 mm/s |

Cheapest passing deterministic: **4x2:ws0.3** at 0.53 ms. Learned + 1 polish (about 0.46 ms) leaves 12 % headroom; learned + 2 polish (about 0.59 ms) leaves -12 % (kill below 25 %).

### N = 10000

| arm | spec | seeds | pool RMS mm/s | bulk C mean / p99 % | wave amp mm / dphase | U cross / ext1 / ext2 / final % | front / arrival | gate | ms | fails |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| - | 4x2 | 2 | 1072.1 | 0.02 / 49.8 | 83.2 / 18 | 1.133 / -0.18 / 0.19 / 12.8 | 1.312 / 0.483 | fail | 0.79 | pool/s0: pool 1063 mm/s; u_tu/s0: U final 13 %; pool/s1: pool 1072 mm/s |
| - | 4x2:rel | 2 | 1129.8 | 0.57 / 47.2 | 69.6 / 18 | 1.100 / -0.31 / 0.16 / 9.7 | 1.324 / 0.483 | fail | 0.79 | pool/s0: pool 1127 mm/s; u_tu/s0: U final 10 %; pool/s1: pool 1130 mm/s |
| - | 4x2:ws0.3 | 2 | 59.8 | 7.28 / 32.3 | 85.4 / 2 | 0.967 / -0.76 / 0.13 / 40.1 | 1.330 / 0.467 | fail | 0.84 | pool/s0: pool 59 mm/s, bulk C 7.3 %; u_tu/s0: U final 15 %; pool/s1: pool 60 mm/s, bulk C 7.3 % |
| - | 4x2:ws0.4 | 2 | 24.5 | 6.27 / 26.1 | 86.2 / -3 | 0.950 / -0.74 / 0.06 / 32.6 | 1.370 / 0.467 | fail | 0.84 | pool/s0: pool 21 mm/s, bulk C 6.3 %; wave/s0: wave amp 86/65; u_tu/s0: U final 27 % |
| - | 4x2:ws0.5 | 2 | 664.4 | 1.15 / 30.9 | 102.8 / 8 | 0.933 / -0.54 / 0.09 / 25.0 | 1.389 / 0.450 | fail | 0.84 | pool/s0: pool 623 mm/s; wave/s0: wave amp 97/65; u_tu/s0: U final 9 % |
| - | 4x2:ws0.5:rel | 2 | 801.0 | 1.40 / 35.0 | 79.4 / 19 | 0.950 / -0.41 / 0.11 / 21.9 | 1.393 / 0.450 | fail | 0.84 | pool/s0: pool 801 mm/s; wave/s0: wave amp 79/65; u_tu/s0: U final 11 % |
| - | 4x2:ws0.6 | 2 | 762.5 | -2.34 / 32.2 | 113.0 / 11 | 0.933 / -0.53 / 0.10 / 17.1 | 1.405 / 0.450 | fail | 0.84 | pool/s0: pool 762 mm/s; wave/s0: wave amp 113/65; u_tu/s0: U final 16 % |
| - | 4x2:ws0.65 | 2 | 844.2 | -3.35 / 32.7 | 83.5 / 20 | 0.933 / -0.53 / 0.34 / 13.0 | 1.426 / 0.450 | fail | 0.84 | pool/s0: pool 844 mm/s; wave/s0: wave amp 80/65; u_tu/s0: U final 13 % |
| - | 4x2:ws0.8 | 2 | 977.7 | -10.03 / 26.8 | 85.3 / 21 | 1.000 / -0.33 / 0.17 / 12.4 | 1.494 / 0.433 | fail | 0.84 | pool/s0: pool 978 mm/s; wave/s0: wave amp 84/65; u_tu/s0: U final 12 % |
| - | 4x2:ws0.8:rel | 2 | 1098.0 | -5.04 / 28.2 | 78.1 / 16 | 0.967 / -0.20 / 0.25 / 5.7 | 1.467 / 0.450 | fail | 0.84 | pool/s0: pool 1098 mm/s; wave/s0: wave amp 78/65; u_tu/s0: U final 5 % |
| - | 4x2:ws1:rel | 2 | 1527.9 | -10.06 / 17.3 | 66.4 / -2 | 0.800 / -0.09 / 0.21 / 5.8 | 1.584 / 0.417 | fail | 0.84 | pool/s0: pool 1524 mm/s; u_tu/s0: U final 6 %; damb/s0: front, arrival |
| - | 4x2:ws0.8-bulk | 2 | 640.2 | 0.07 / 36.8 | 76.4 / 1 | 0.500 / -0.75 / 0.28 / 10.1 | 1.365 / 0.467 | fail | 0.89 | pool/s0: pool 623 mm/s; pool/s1: pool 640 mm/s; u_tu/s1: U final 10 % |
| - | 4x2:ws0.8-bulk:rel | 2 | 654.3 | 1.43 / 34.5 | 62.5 / 2 | 0.517 / -0.67 / 0.24 / 6.6 | 1.354 / 0.467 | fail | 0.89 | pool/s0: pool 654 mm/s; u_tu/s0: U final 7 %; pool/s1: pool 643 mm/s |
| - | 4x3 | 2 | 935.4 | -1.40 / 31.9 | 89.4 / -1 | 1.033 / -0.26 / 0.26 / 10.3 | 1.403 / 0.450 | fail | 0.89 | pool/s0: pool 935 mm/s; u_tu/s0: U final 10 %; pool/s1: pool 900 mm/s |
| - | 4x3:rel | 2 | 1400.8 | -5.07 / 26.7 | 70.8 / -48 | 1.083 / -0.26 / 0.18 / 11.6 | 1.464 / 0.450 | fail | 0.89 | pool/s0: pool 1401 mm/s; u_tu/s0: U final 12 %; pool/s1: pool 1372 mm/s |
| - | 4x3:ws0.3 | 2 | 281.4 | 3.49 / 14.9 | 72.1 / 5 | 0.967 / -0.09 / 0.08 / 19.8 | 1.408 / 0.467 | fail | 0.93 | pool/s0: pool 273 mm/s; u_tu/s0: U final 20 %; pool/s1: pool 281 mm/s |
| - | 4x3:ws0.4 | 2 | 125.6 | 3.20 / 13.4 | 66.8 / 4 | 0.900 / -0.68 / 0.11 / 7.9 | 1.379 / 0.467 | fail | 0.93 | pool/s0: pool 125 mm/s; u_tu/s0: U final 6 %; pool/s1: pool 126 mm/s |
| - | 4x3:ws0.5 | 2 | 96.1 | 2.90 / 11.9 | 64.8 / -1 | 0.650 / -0.06 / 0.17 / 10.8 | 1.370 / 0.467 | fail | 0.93 | pool/s0: pool 96 mm/s; pool/s1: pool 96 mm/s; u_tu/s1: U final 11 % |
| - | 4x3:ws0.5:rel | 2 | 1333.9 | -4.84 / 21.5 | 69.4 / -56 | 1.067 / -0.17 / 0.16 / 5.6 | 1.454 / 0.450 | fail | 0.93 | pool/s0: pool 1334 mm/s; u_tu/s0: U final 6 %; pool/s1: pool 1330 mm/s |
| - | 4x3:ws0.6 | 2 | 334.9 | 0.51 / 16.3 | 76.3 / 5 | 0.583 / -1.06 / 0.10 / 5.1 | 1.387 / 0.467 | fail | 0.93 | pool/s0: pool 335 mm/s; u_tu/s0: U final 5 %; pool/s1: pool 259 mm/s |
| - | 4x3:ws0.65 | 2 | 457.8 | -2.17 / 21.6 | 73.3 / 12 | 0.650 / -0.18 / 0.08 / 9.8 | 1.414 / 0.450 | fail | 0.93 | pool/s0: pool 410 mm/s; pool/s1: pool 458 mm/s; u_tu/s1: U final 10 % |
| - | 4x3:ws0.8 | 2 | 786.7 | -9.18 / 18.3 | 101.7 / 36 | 0.817 / -0.04 / 0.09 / 17.8 | 1.543 / 0.433 | fail | 0.93 | pool/s0: pool 787 mm/s; wave/s0: wave amp 102/65; u_tu/s0: U no decay, U final 7 % |
| - | 4x3:ws0.8:rel | 2 | 894.0 | -4.59 / 21.2 | 70.9 / -64 | 1.050 / -0.11 / 0.07 / 6.5 | 1.466 / 0.450 | fail | 0.93 | pool/s0: pool 865 mm/s; u_tu/s0: U final 7 %; pool/s1: pool 894 mm/s |
| - | 4x3:ws1:rel | 2 | 1585.8 | -9.39 / 12.3 | 60.3 / 6 | 1.133 / -0.21 / 0.16 / 7.6 | 1.574 / 0.417 | fail | 0.93 | pool/s0: pool 1586 mm/s; u_tu/s0: U final 8 %; damb/s0: front, arrival |
| - | 4x3:ws0.8-bulk | 2 | 533.8 | -1.99 / 22.3 | 83.1 / 9 | 0.583 / -0.77 / 0.21 / 23.9 | 1.415 / 0.450 | fail | 0.98 | pool/s0: pool 534 mm/s; u_tu/s0: U final 17 %; pool/s1: pool 497 mm/s |
| - | 4x3:ws0.8-bulk:rel | 2 | 1270.0 | -4.35 / 22.7 | 93.2 / -68 | 1.117 / -0.12 / 0.03 / 4.8 | 1.472 / 0.450 | fail | 0.98 | pool/s0: pool 1270 mm/s; wave/s0: wave amp 93/65, wave phase -83 deg; pool/s1: pool 1256 mm/s |
| - | 4x4 | 2 | 33.8 | 4.29 / 17.3 | 64.5 / 0 | 0.583 / -0.29 / 0.05 / 39.4 | 1.360 / 0.467 | fail | 0.98 | pool/s0: pool 34 mm/s; u_tu/s0: U final 39 %; pool/s1: pool 34 mm/s |
| - | 4x4:rel | 2 | 635.9 | 1.50 / 30.9 | 78.2 / 15 | 0.967 / -0.43 / -0.06 / 18.2 | 1.399 / 0.467 | fail | 0.98 | pool/s0: pool 617 mm/s; wave/s0: wave amp 78/65; u_tu/s0: U final 18 % |
| - | 4x4:ws0.3 | 2 | 3.8 | 3.32 / 13.4 | 64.1 / 1 | 0.800 / -0.68 / 0.10 / 14.0 | 1.372 / 0.467 | fail | 1.15 | u_tu/s0: U final 11 %; u_tu/s1: U final 14 % |
| - | 4x4:ws0.4 | 2 | 2.6 | 2.89 / 11.8 | 68.3 / 0 | 0.600 / 0.05 / 0.13 / 15.0 | 1.386 / 0.467 | fail | 1.15 | u_tu/s0: U final 15 %; u_tu/s1: U no decay |
| - | 4x4:ws0.5 | 2 | 175.4 | 1.62 / 12.6 | 72.4 / 0 | 0.567 / -0.76 / 0.12 / 16.0 | 1.397 / 0.467 | fail | 1.15 | pool/s0: pool 151 mm/s; u_tu/s0: U final 16 %; pool/s1: pool 175 mm/s |
| - | 4x4:ws0.5:rel | 2 | 341.0 | 2.00 / 23.0 | 73.3 / 9 | 0.933 / -0.07 / 0.04 / 20.1 | 1.416 / 0.467 | fail | 1.15 | pool/s0: pool 341 mm/s; u_tu/s0: U final 20 %; pool/s1: pool 322 mm/s |
| - | 4x4:ws0.6 | 2 | 322.1 | -0.86 / 12.9 | 74.8 / 3 | 0.533 / -1.06 / 0.17 / 10.8 | 1.412 / 0.450 | fail | 1.15 | pool/s0: pool 304 mm/s; u_tu/s0: U final 11 %; pool/s1: pool 322 mm/s |
| - | 4x4:ws0.65 | 2 | 401.2 | -3.46 / 11.1 | 76.0 / 6 | 0.517 / -1.17 / 0.10 / 5.3 | 1.421 / 0.450 | fail | 1.15 | pool/s0: pool 401 mm/s; u_tu/s0: U final 5 %; pool/s1: pool 381 mm/s |
| - | 4x4:ws0.8 | 2 | 682.8 | -9.62 / 9.6 | 83.8 / 8 | 0.533 / -0.17 / 0.14 / 13.4 | 1.532 / 0.433 | fail | 1.15 | pool/s0: pool 672 mm/s; wave/s0: wave amp 80/65; u_tu/s0: U final 8 % |
| - | 4x4:ws0.8:rel | 2 | 705.6 | -3.36 / 22.5 | 91.3 / 12 | 1.300 / -0.23 / 0.14 / 14.4 | 1.450 / 0.450 | fail | 1.15 | pool/s0: pool 688 mm/s; wave/s0: wave amp 82/65; u_tu/s0: U final 5 % |
| - | 4x4:ws1:rel | 2 | 1210.2 | -8.30 / 15.0 | 80.8 / -19 | 1.133 / -0.26 / 0.13 / 7.6 | 1.567 / 0.417 | fail | 1.15 | pool/s0: pool 1210 mm/s; u_tu/s0: U final 5 %; damb/s0: front, arrival |
| - | 4x4:ws0.8-bulk | 2 | 419.5 | -2.13 / 14.9 | 69.3 / 3 | 0.483 / -0.78 / 0.30 / 14.9 | 1.412 / 0.467 | fail | 1.31 | pool/s0: pool 419 mm/s; u_tu/s0: U final 9 %; pool/s1: pool 419 mm/s |
| - | 4x4:ws0.8-bulk:rel | 2 | 515.4 | -0.20 / 24.6 | 71.4 / 5 | 0.533 / -0.69 / 0.19 / 12.4 | 1.423 / 0.467 | fail | 1.31 | pool/s0: pool 515 mm/s; u_tu/s0: U final 12 %; pool/s1: pool 510 mm/s |
| - | 4x6 | 2 | 3.8 | 2.89 / 10.7 | 64.9 / 0 | 0.483 / -1.08 / 0.18 / 4.1 | 1.370 / 0.467 | PASS | 1.64 |  |
| - | 4x6:ws0.3 | 2 | 2.2 | 2.14 / 8.2 | 65.4 / 1 | 0.517 / -1.00 / 0.15 / 2.4 | 1.377 / 0.467 | PASS | 1.80 |  |
| - | 4x6:ws0.4 | 2 | 1.5 | 1.86 / 7.2 | 67.1 / 1 | 0.517 / -0.92 / 0.18 / 1.7 | 1.381 / 0.467 | PASS | 1.80 |  |
| - | 4x6:ws0.5 | 2 | 89.7 | 1.26 / 7.7 | 66.2 / -1 | 0.483 / -0.65 / 0.33 / 3.3 | 1.390 / 0.467 | fail | 1.80 | pool/s0: pool 90 mm/s; pool/s1: pool 89 mm/s |
| - | 4x6:ws0.6 | 2 | 97.5 | 0.63 / 5.9 | 68.7 / 1 | 0.483 / -0.58 / 0.29 / 4.1 | 1.408 / 0.450 | fail | 1.80 | pool/s0: pool 97 mm/s; pool/s1: pool 92 mm/s |
| - | 4x6:ws0.65 | 2 | 115.8 | -0.10 / 5.1 | 71.0 / -0 | 0.500 / -0.54 / 0.29 / 11.2 | 1.420 / 0.450 | fail | 1.80 | pool/s0: pool 108 mm/s; u_tu/s0: U final 8 %; pool/s1: pool 116 mm/s |
| - | 4x6:ws0.8 | 2 | 534.5 | -7.64 / 5.9 | 80.6 / 19 | 0.533 / -0.51 / 0.40 / 5.8 | 1.525 / 0.433 | fail | 1.80 | pool/s0: pool 535 mm/s; damb/s0: front; pool/s1: pool 511 mm/s |
| - | 4x6:ws0.8-bulk | 2 | 367.7 | -1.97 / 9.5 | 69.9 / 4 | 0.500 / -0.59 / 0.33 / 4.4 | 1.399 / 0.467 | fail | 1.97 | pool/s0: pool 348 mm/s; pool/s1: pool 368 mm/s |

Cheapest passing deterministic: **4x6** at 1.64 ms. Learned + 1 polish (about 0.79 ms) leaves 52 % headroom; learned + 2 polish (about 0.89 ms) leaves 46 % (kill below 25 %).
