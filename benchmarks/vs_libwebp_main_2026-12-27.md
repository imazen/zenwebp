# Comparative Study: `zenwebp 0.6.0` vs `libwebp` `main` (`7dbad401`, `2026-12-27`)

Commit-specific head-to-head comparison of pure safe-Rust **`zenwebp 0.6.0`**
against CMake Release **`libwebp` `main` commit `7dbad401`** (2026-12-23,
post-1.6.0 upstream `main`, full SSE2/SSE4.1/AVX2 runtime dispatch) across
**75 standard public images (78.1 MPix)**.

For the primary release-to-release comparison against official **`libwebp v1.6.0`**
(`4fa2191`), see [`benchmarks/vs_libwebp_2026-12-27.md`](vs_libwebp_2026-12-27.md).

---

## Executive Summary

Across every lossy method (`m0`–`m6`), every lossless method (`m0`–`m6` +
`m6 q100`), and every decode pipeline (including `VP8+ALPH`), `zenwebp 0.6.0`
beats unreleased `libwebp` `main` (`7dbad401`) on both speed and perceptual
quality / size:

- **Lossy (VP8) encode `m0`–`m6`:** **1.08×–1.42× faster** across all 7 methods
  and **-1.65% to -4.86% Mean5 perceptual BD-rate** (`fast-ssim2`, `butteraugli`
  3-norm & max-norm, `cvvdp`, `zensim-B`).
- **Lossy parity mode (`CostModel::StrictLibwebpParity`):** **1.12× faster** at
  `m0` (`75/75`) and **1.25× faster** at `m1` (`75/75`) with bit-exact output.
- **Lossless (VP8L) encode `m0`–`m6` + `m6 q100`:** **1.18×–1.45× faster** across
  all 8 configs, `-4.86%` smaller at `m0`, parity at `m1`–`m4` & `m6 q100`,
  `-0.16%` smaller at `m6 q75`; 100% pixel-exact through `libwebp`'s decoder.
- **Decode (`VP8`, `VP8+ALPH`, `VP8L`):** **1.03×–1.06×** on VP8, **1.30×** on
  `VP8+ALPH` (`75/75`), **1.08×–1.09×** on VP8L; 0 pixel diffs across all streams.

### Reproduce

```bash
LIBWEBP_COMMIT=7dbad401 ./benchmarks/libwebp-study/run.sh
```

Environment: AMD Ryzen 9 9950X3D (x86_64, Linux), `rustc 1.100.1`, GCC 15.2.0,
CMake Release `libwebp` `7dbad401`, shipped runtime SIMD dispatch (no
`-C target-cpu=native`), single-threaded (`thread_level = 0`), 75 public images
from `imazen/codec-corpus` v1.1.0 (41 CID22 + 12 CLIC2025 2K + 12 `gb82` + 10
`gb82-sc`).

---

## Part 1 & 2: Lossy (VP8) Encode Speed & Perceptual BD-Rate (`m0`–`m6`)

Interleaved paired medians at `q = 75` (`>1.00×` = `zenwebp` faster); 7-QP
BD-rate over `q ∈ {15, 25, 40, 55, 70, 82, 92}` (negative = `zenwebp` smaller
at identical quality):

| Method | `zenwebp` | `libwebp` (`7dbad401`) | Speedup (`lib/zen`) | Faster | SSIM2 | BA3 | BAmax | CVVDP | ZenB | **Mean5** | PSNR | Win5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m0`** | 694.4 ms | 748.7 ms | **1.08×** (`1.06×` geo) | 73/75 | -4.00% | -3.66% | -1.99% | -2.40% | -4.38% | **-3.29%** | -0.86% | 72/75 |
| `m0_parity` | 678.1 ms | 758.0 ms | **1.12×** (`1.10×` geo) | 75/75 | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | — |
| **`m1`** | 872.3 ms | 976.7 ms | **1.12×** (`1.10×` geo) | 74/75 | -5.09% | -5.12% | -5.66% | -3.89% | -4.55% | **-4.86%** | +1.62% | 71/75 |
| `m1_parity` | 769.3 ms | 964.7 ms | **1.25×** (`1.24×` geo) | 75/75 | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | +0.00% | — |
| **`m2`** | 876.6 ms | 1242.8 ms | **1.42×** (`1.41×` geo) | 75/75 | -3.15% | -0.37% | -0.81% | -1.57% | -2.37% | **-1.65%** | +2.20% | 63/75 |
| **`m3`** | 2131.7 ms | 2587.3 ms | **1.21×** (`1.20×` geo) | 75/75 | -3.65% | -1.13% | -2.10% | -1.95% | -3.08% | **-2.38%** | +1.68% | 66/75 |
| **`m4` (default)** | 2290.7 ms | 2602.2 ms | **1.14×** (`1.13×` geo) | 75/75 | -4.87% | -2.33% | -3.08% | -3.31% | -4.30% | **-3.58%** | +0.98% | 72/75 |
| **`m5`** | 2612.9 ms | 2962.4 ms | **1.13×** (`1.13×` geo) | 75/75 | -5.23% | -3.33% | -3.66% | -4.49% | -5.27% | **-4.40%** | +0.53% | **75/75** |
| **`m6` (best)** | 5055.5 ms | 5461.5 ms | **1.08×** (`1.07×` geo) | 63/75 | -4.49% | -1.92% | -2.98% | -3.51% | -3.87% | **-3.35%** | +1.82% | 69/75 |

Cross-method Pareto highlights:
- `zen m2` (`876.6 ms`) is faster than `lib m1` (`976.7 ms`) while beating `lib m2` (`1.42×`, `-1.65%` Mean5).
- `zen m3` (`2131.7 ms`) beats `lib m4` (`2602.2 ms`) by **1.22× speed** and **-2.11% Mean5** (`63/75` wins).
- `zen m5` (`2612.9 ms`) matches `lib m4` speed while beating `lib m6` (`5461.5 ms`) by **2.09× speed** and **-1.72% Mean5** (`60/75` wins).

### Same-Quality Snapshot at `q = 70` (`n = 75`)

| Method | Size Delta | ΔSSIM2 | ΔBA3 | ΔCVVDP | ΔZenB | ΔPSNR |
|---|---:|---:|---:|---:|---:|---:|
| `m0` | +0.81% | +1.15 | -0.044 | +0.022 | +1.45 | +0.07 |
| `m1` | -2.48% | +0.80 | -0.025 | +0.026 | +0.93 | -0.28 |
| `m2` | +1.70% | +1.20 | -0.027 | +0.025 | +1.29 | +0.00 |
| `m3` | +2.02% | +1.59 | -0.041 | +0.029 | +1.60 | +0.05 |
| `m4` | -0.07% | +1.58 | -0.038 | +0.029 | +1.58 | +0.00 |
| `m5` | -2.08% | +1.12 | -0.027 | +0.024 | +1.32 | -0.11 |
| `m6` | -1.54% | +1.28 | -0.024 | +0.026 | +1.30 | -0.10 |

---

## Part 3 & 5: Lossy & Lossless Decode Speed (`n = 75`, `78.1 MPix`)

Verified 0 pixel differences across all 150 lossy streams, 75 `VP8+ALPH` streams,
and 150 lossless streams:

| Decode Case | `zenwebp` | `libwebp` (`7dbad401`) | Speedup (`lib/zen`) | Faster |
|---|---:|---:|---:|---:|
| `VP8` `libwebp`-enc RGB into | 260.4 ms (299.8 MP/s) | 274.5 ms (284.5 MP/s) | **1.05×** (`1.04×` geo) | 73/75 |
| `VP8` `libwebp`-enc RGBA into | 260.2 ms (300.0 MP/s) | 272.3 ms (286.8 MP/s) | **1.05×** (`1.03×` geo) | 72/75 |
| `VP8` `libwebp`-enc RGB alloc | 263.1 ms (296.8 MP/s) | 273.9 ms (285.1 MP/s) | **1.04×** (`1.03×` geo) | 72/75 |
| `VP8` `libwebp`-enc RGBA alloc | 263.8 ms (296.0 MP/s) | 271.1 ms (288.0 MP/s) | **1.03×** (`1.02×` geo) | 68/75 |
| `VP8` `zenwebp`-enc RGB into | 252.0 ms (309.9 MP/s) | 266.3 ms (293.2 MP/s) | **1.06×** (`1.05×` geo) | 73/75 |
| `VP8` `zenwebp`-enc RGBA into | 251.5 ms (310.4 MP/s) | 263.9 ms (295.8 MP/s) | **1.05×** (`1.04×` geo) | 73/75 |
| **`VP8+ALPH` RGBA into** | **349.0 ms (223.8 MP/s)** | 453.1 ms (172.3 MP/s) | **1.30×** (`1.27×` geo) | **75/75** |
| `VP8L` `libwebp`-enc RGB into | 370.2 ms (210.9 MP/s) | 402.7 ms (193.9 MP/s) | **1.09×** (`1.09×` geo) | 69/75 |
| `VP8L` `libwebp`-enc RGBA into | 369.9 ms (211.1 MP/s) | 404.3 ms (193.1 MP/s) | **1.09×** (`1.10×` geo) | 69/75 |
| `VP8L` `libwebp`-enc RGBA alloc | 373.1 ms (209.3 MP/s) | 402.4 ms (194.0 MP/s) | **1.08×** (`1.09×` geo) | 67/75 |
| `VP8L` `zenwebp`-enc RGB into | 367.0 ms (212.8 MP/s) | 398.8 ms (195.8 MP/s) | **1.09×** (`1.09×` geo) | 70/75 |
| `VP8L` `zenwebp`-enc RGBA into | 367.1 ms (212.7 MP/s) | 400.3 ms (195.0 MP/s) | **1.09×** (`1.10×` geo) | 70/75 |

---

## Part 4: Lossless (VP8L) Encode Speed & Size (`n = 75`)

Every output verified 100% exact RGB roundtrip through `libwebp`'s decoder:

| Method / Q | `zenwebp` | `libwebp` (`7dbad401`) | Speedup (`lib/zen`) | `zenwebp` bytes | `libwebp` bytes | Size Delta |
|---|---:|---:|---:|---:|---:|---:|
| `VP8L m0 q75` | 3100.3 ms | 3661.3 ms | **1.18×** (`1.12×` geo) | 54,710,374 | 57,506,130 | **-4.86%** |
| `VP8L m1 q75` | 9643.4 ms | 12083.7 ms | **1.25×** (`1.21×` geo) | 50,533,448 | 50,533,454 | -0.00% |
| `VP8L m2 q75` | 10166.3 ms | 12701.6 ms | **1.25×** (`1.22×` geo) | 50,184,966 | 50,184,246 | +0.00% |
| `VP8L m3 q75` | 10387.9 ms | 13066.3 ms | **1.26×** (`1.24×` geo) | 49,883,618 | 49,882,152 | +0.00% |
| `VP8L m4 q75` | 10612.6 ms | 13221.1 ms | **1.25×** (`1.25×` geo) | 49,726,378 | 49,724,122 | +0.00% |
| `VP8L m5 q75` | 14632.6 ms | 19954.4 ms | **1.36×** (`1.45×` geo) | 49,278,706 | 49,291,050 | **-0.03%** |
| `VP8L m6 q75` | 14574.4 ms | 19199.0 ms | **1.32×** (`1.38×` geo) | 49,278,800 | 49,359,060 | **-0.16%** |
| `VP8L m6 q100` | 104116.6 ms | 150661.4 ms | **1.45×** (`1.54×` geo) | 48,716,984 | 48,715,928 | +0.00% |
