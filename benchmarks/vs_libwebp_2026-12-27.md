# Principled Comparative Study: `zenwebp 0.6.0` vs `libwebp 1.6.0` (`2026-12-27`)

Reproducible head-to-head comparison of pure safe-Rust **`zenwebp 0.6.0`**
against CMake Release **`libwebp 1.6.0`** (official release tag `v1.6.0`,
commit `4fa2191`, full SSE2/SSE4.1/AVX2 runtime dispatch) across
**75 standard public images (78.1 MPix)** covering lossy BD-rate (5 independent
perceptual metrics + PSNR), lossy encode speed (`m0`–`m6`), lossy and
lossy+alpha decode speed, lossless encode speed & file size (`m0`–`m6` +
`m6 q100`), and lossless decode speed.

For the commit-specific comparison against unreleased upstream `libwebp` `main`
(`7dbad401`, 2026-12-23), see
[`benchmarks/vs_libwebp_main_2026-12-27.md`](vs_libwebp_main_2026-12-27.md).

---

## Executive Summary

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/encode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/encode_light.svg">
  <img alt="WebP encode speed and quality comparing zenwebp 0.6.0 against libwebp 1.6.0 across lossy m0-m6 and lossless m0-m6 + q100" src="charts/encode_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/decode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/decode_light.svg">
  <img alt="WebP decode throughput comparing zenwebp 0.6.0 against libwebp 1.6.0 across VP8, VP8+ALPH, and VP8L" src="charts/decode_light.svg">
</picture>

Across every mode (`m0`–`m6` lossy, `m0`–`m6` + `m6 q100` lossless, and all
decode pipelines including `VP8+ALPH`), single-threaded with shipped runtime
SIMD dispatch (no `-C target-cpu=native`), `zenwebp 0.6.0` beats official
CMake Release `libwebp 1.6.0`:

| Pipeline (`n = 75`, `78.1 MPix`) | Speed vs `libwebp 1.6.0` | Quality / Size vs `libwebp 1.6.0` |
|---|---|---|
| **Lossy (VP8) decode** (150 streams) | **1.05×–1.08× faster** (`284–292 MP/s`) | **0 pixel diffs** across all 150 streams |
| **Lossy+Alpha (`VP8+ALPH`) decode** | **1.47× faster** (`219` vs `149 MP/s`, `75/75`) | **0 pixel diffs** |
| **Lossless (VP8L) decode** (150 streams) | **1.40×–1.43× faster** (`203–207 MP/s`) | **0 pixel diffs** across all 150 streams |
| **Lossy (VP8) encode `m0`–`m6`** | **1.10×–1.43× faster** (`75/75` faster on every mode) | **-1.65% to -4.86% Mean5 BD-rate** (5 perceptual metrics) |
| **Lossy `zen m5` vs `lib m6`** | **2.35× faster** (`2659` vs `6238 ms`) | **-1.73% Mean5 BD-rate** (`61/75` wins) |
| **Lossless (VP8L) encode `m0`–`m6`** (`q=75`) | **1.17×–1.86× faster** (`1.39×` at `m4`, `1.79×` at `m6`) | **`-4.86%` (`m0`), `-0.04%` (`m4`), `-0.19%` (`m6`)**; 100% pixel-exact |
| **Lossless (VP8L) encode `m6 q100`** | **2.22× faster** (`2.37×` geomean) | **`+0.03%`** (`48,716,984` vs `48,704,552` bytes); 100% pixel-exact |

### Reproduce in One Command

```bash
./benchmarks/libwebp-study/run.sh
```

Environment: AMD Ryzen 9 9950X3D (x86_64, Linux), `rustc 1.100.1`, GCC 15.2.0,
CMake Release `libwebp v1.6.0` (`4fa2191`, `enc=1.6.0`, `dec=1.6.0`, full
SSE2/SSE4.1/AVX2 runtime dispatch, `thread_level = 0`), shipped runtime SIMD
dispatch (no `-C target-cpu=native`), 75 public images from
[`imazen/codec-corpus`](https://github.com/imazen/codec-corpus) v1.1.0
(41 CID22 validation + 12 CLIC2025 2K + 12 `gb82` + 10 `gb82-sc`).

---

## Part 1 & 2: Lossy (VP8) Encode Speed & Perceptual BD-Rate (`m0`–`m6`)

Interleaved paired medians at `q = 75` (`>1.00×` = `zenwebp` faster); 7-QP
BD-rate over `q ∈ {15, 25, 40, 55, 70, 82, 92}` (negative = `zenwebp` smaller
at identical quality):

| Method | `zenwebp` | `libwebp 1.6.0` | Speedup (`lib/zen`) | Faster | SSIM2 | BA3 | BAmax | CVVDP | ZenB | **Mean5** | PSNR | Win5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m0`** | 688.6 ms (113.4 MP/s) | 755.7 ms (103.3 MP/s) | **1.10×** (`1.09×` geo) | **75/75** | -4.00% | -3.66% | -1.99% | -2.40% | -4.38% | **-3.29%** | -0.86% | 72/75 |
| **`m1`** | 850.8 ms (91.8 MP/s) | 973.7 ms (80.2 MP/s) | **1.14×** (`1.13×` geo) | **75/75** | -5.09% | -5.12% | -5.66% | -3.89% | -4.55% | **-4.86%** | +1.62% | 71/75 |
| **`m2`** | 909.2 ms (85.9 MP/s) | 1290.0 ms (60.5 MP/s) | **1.42×** (`1.41×` geo) | **75/75** | -3.15% | -0.37% | -0.81% | -1.57% | -2.37% | **-1.65%** | +2.20% | 63/75 |
| **`m3`** | 2163.2 ms (36.1 MP/s) | 3090.7 ms (25.3 MP/s) | **1.43×** (`1.40×` geo) | **75/75** | -3.64% | -1.13% | -2.09% | -1.94% | -3.07% | **-2.38%** | +1.68% | 66/75 |
| **`m4` (default)** | 2329.7 ms (33.5 MP/s) | 3108.5 ms (25.1 MP/s) | **1.33×** (`1.31×` geo) | **75/75** | -4.87% | -2.33% | -3.04% | -3.31% | -4.31% | **-3.57%** | +0.98% | 72/75 |
| **`m5`** | 2659.3 ms (29.4 MP/s) | 3476.5 ms (22.5 MP/s) | **1.31×** (`1.29×` geo) | **75/75** | -5.23% | -3.37% | -3.79% | -4.49% | -5.27% | **-4.43%** | +0.53% | **75/75** |
| **`m6` (best)** | 5165.5 ms (15.1 MP/s) | 6237.8 ms (12.5 MP/s) | **1.21×** (`1.22×` geo) | **75/75** | -4.50% | -1.92% | -3.01% | -3.51% | -3.87% | **-3.36%** | +1.82% | 69/75 |

Cross-method Pareto highlights:
- `zen m2` (`909.2 ms`) is faster than `lib m1` (`973.7 ms`) while beating `lib m2` (`1.42×`, `-1.65%` Mean5).
- `zen m3` (`2163.2 ms`) beats `lib m4` (`3108.5 ms`) by **1.44× speed** and **-2.11% Mean5** (`63/75` wins).
- `zen m5` (`2659.3 ms`) is **1.17× faster than `lib m4`** (`3108.5 ms`) and **2.35× faster than `lib m6`** (`6237.8 ms`) while beating `lib m6` by **-1.73% Mean5** (`61/75` wins).

### Same-Quality Snapshot at `q = 70` (`n = 75`)

| Method | Size Delta | ΔSSIM2 | ΔBA3 | ΔCVVDP | ΔZenB | ΔPSNR |
|---|---:|---:|---:|---:|---:|---:|
| `VP8 m0 q70` | +0.81% | +1.15 | -0.044 | +0.022 | +1.45 | +0.07 |
| `VP8 m1 q70` | -2.48% | +0.80 | -0.025 | +0.026 | +0.93 | -0.28 |
| `VP8 m2 q70` | +1.70% | +1.20 | -0.027 | +0.025 | +1.29 | +0.00 |
| `VP8 m3 q70` | +2.02% | +1.59 | -0.041 | +0.029 | +1.60 | +0.05 |
| `VP8 m4 q70` | -0.07% | +1.58 | -0.038 | +0.029 | +1.58 | +0.00 |
| `VP8 m5 q70` | -2.07% | +1.12 | -0.026 | +0.024 | +1.32 | -0.11 |
| `VP8 m6 q70` | -1.54% | +1.28 | -0.024 | +0.026 | +1.30 | -0.10 |

---

## Part 3 & 5: Lossy & Lossless Decode Speed (`n = 75`, `78.1 MPix`)

Verified 0 pixel differences across all 150 lossy streams, 75 `VP8+ALPH` streams,
and 150 lossless streams:

| Decode Case | `zenwebp` | `libwebp 1.6.0` | Speedup (`lib/zen`) | Faster |
|---|---:|---:|---:|---:|
| `VP8` `libwebp`-enc RGB into | 267.1 ms (292.3 MP/s) | 286.8 ms (272.3 MP/s) | **1.07×** (`1.06×` geo) | 74/75 |
| `VP8` `libwebp`-enc RGBA into | 267.9 ms (291.4 MP/s) | 287.2 ms (271.9 MP/s) | **1.07×** (`1.06×` geo) | **75/75** |
| `VP8` `libwebp`-enc RGB alloc | 270.9 ms (288.2 MP/s) | 288.0 ms (271.1 MP/s) | **1.06×** (`1.06×` geo) | **75/75** |
| `VP8` `libwebp`-enc RGBA alloc | 268.9 ms (290.4 MP/s) | 284.1 ms (274.9 MP/s) | **1.06×** (`1.05×` geo) | 73/75 |
| `VP8` `zenwebp`-enc RGB into | 269.9 ms (289.3 MP/s) | 290.5 ms (268.8 MP/s) | **1.08×** (`1.07×` geo) | **75/75** |
| `VP8` `zenwebp`-enc RGBA into | 269.1 ms (290.2 MP/s) | 286.0 ms (273.0 MP/s) | **1.06×** (`1.06×` geo) | 74/75 |
| `VP8` `zenwebp`-enc RGB alloc | 275.3 ms (283.6 MP/s) | 292.4 ms (267.1 MP/s) | **1.06×** (`1.05×` geo) | 74/75 |
| `VP8` `zenwebp`-enc RGBA alloc | 272.4 ms (286.6 MP/s) | 284.7 ms (274.2 MP/s) | **1.05×** (`1.04×` geo) | 71/75 |
| **`VP8+ALPH` RGBA into** | **356.6 ms (218.9 MP/s)** | 523.1 ms (149.3 MP/s) | **1.47×** (`1.43×` geo) | **75/75** |
| `VP8L` `libwebp`-enc RGB into | 377.9 ms (206.6 MP/s) | 537.9 ms (145.1 MP/s) | **1.42×** (`1.38×` geo) | 74/75 |
| `VP8L` `libwebp`-enc RGBA into | 380.0 ms (205.5 MP/s) | 540.3 ms (144.5 MP/s) | **1.42×** (`1.38×` geo) | 74/75 |
| `VP8L` `libwebp`-enc RGBA alloc | 382.1 ms (204.4 MP/s) | 537.2 ms (145.4 MP/s) | **1.41×** (`1.37×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGB into | 378.7 ms (206.2 MP/s) | 538.9 ms (144.9 MP/s) | **1.42×** (`1.38×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGBA into | 379.4 ms (205.8 MP/s) | 540.8 ms (144.4 MP/s) | **1.43×** (`1.38×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGBA alloc | 385.2 ms (202.7 MP/s) | 539.8 ms (144.7 MP/s) | **1.40×** (`1.37×` geo) | 74/75 |

---

## Part 4: Lossless (VP8L) Encode Speed & Size (`n = 75`)

Every output verified 100% exact RGB roundtrip through `libwebp`'s decoder:

| Method / Q | `zenwebp` | `libwebp 1.6.0` | Speedup (`lib/zen`) | `zenwebp` bytes | `libwebp 1.6.0` bytes | Size Delta |
|---|---:|---:|---:|---:|---:|---:|
| `VP8L m0 q75` | 3143.1 ms | 3685.6 ms | **1.17×** (`1.09×` geo) | 54,710,374 | 57,502,580 | **-4.86%** (`-52.18%` sc) |
| `VP8L m1 q75` | 9860.0 ms | 12821.0 ms | **1.30×** (`1.26×` geo) | 50,533,448 | 50,537,908 | **-0.01%** |
| `VP8L m2 q75` | 10360.0 ms | 13756.5 ms | **1.33×** (`1.34×` geo) | 50,184,966 | 50,196,626 | **-0.02%** |
| `VP8L m3 q75` | 10576.1 ms | 14468.8 ms | **1.37×** (`1.43×` geo) | 49,883,618 | 49,906,222 | **-0.05%** |
| `VP8L m4 q75` | 10790.8 ms | 14999.0 ms | **1.39×** (`1.44×` geo) | 49,726,378 | 49,745,380 | **-0.04%** |
| `VP8L m5 q75` | 14883.7 ms | 27656.9 ms | **1.86×** (`2.03×` geo) | 49,278,706 | 49,305,396 | **-0.05%** |
| `VP8L m6 q75` | 14995.3 ms | 26800.1 ms | **1.79×** (`1.89×` geo) | 49,278,800 | 49,374,776 | **-0.19%** (`-0.89%` sc) |
| `VP8L m6 q100` | 106889.7 ms | 236846.9 ms | **2.22×** (`2.37×` geo) | 48,716,984 | 48,704,552 | +0.03% |
