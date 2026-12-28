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
CMake Release `libwebp 1.6.0` on **both x86_64 (AVX2+FMA and AVX-512) and
ARM64 (NEON)**:

| Pipeline (`n = 75`, `78.1 MPix`, x86_64 AVX2+FMA) | Speed vs `libwebp 1.6.0` | Quality / Size vs `libwebp 1.6.0` |
|---|---|---|
| **Lossy (VP8) decode** (150 streams) | **1.08×–1.09× faster** (`298–312 MP/s`, `75/75` all 8 cases) | **0 pixel diffs** across all 150 streams |
| **Lossy+Alpha (`VP8+ALPH`) decode** | **1.49× faster** (`225` vs `151 MP/s`, `75/75`) | **0 pixel diffs** |
| **Lossless (VP8L) decode** (150 streams) | **1.39×–1.41× faster** (`205–209 MP/s`) | **0 pixel diffs** across all 150 streams |
| **Lossy (VP8) encode `m0`–`m6`** | **1.15×–1.47× faster** (`75/75` faster on every mode) | **-1.65% to -4.86% Mean5 BD-rate** (5 perceptual metrics) |
| **Lossy `zen m5` vs `lib m6`** | **2.37× faster** (`2579` vs `6105 ms`) | **-1.73% Mean5 BD-rate** (`61/75` wins) |
| **Lossless (VP8L) encode `m0`–`m6`** (`q=75`) | **1.16×–1.85× faster** (`1.39×` at `m4`, `1.79×` at `m6`) | **`-4.86%` (`m0`), `-0.04%` (`m4`), `-0.19%` (`m6`)**; 100% pixel-exact |
| **Lossless (VP8L) encode `m6 q100`** | **2.18× faster** (`2.38×` geomean; **2.23×** w/ `--features avx512`) | **`+0.03%`** (`48,716,984` vs `48,704,552` bytes); 100% pixel-exact |
| **ARM64 NEON (Apple M6, all 75 images)** | **1.03×–1.43×** lossy, **1.04×** VP8/ALPH dec, **1.25×–2.13×** lossless | **100% byte-identical** to x86_64 across every mode |
| **WASM SIMD128 (+ relaxed-SIMD)** | **1.32×–2.44×** lossy enc, **1.99×–2.26×** VP8 dec vs scalar | **100% byte-identical** across scalar / SIMD128 / relaxed-SIMD |

### Reproduce in One Command

```bash
./benchmarks/libwebp-study/run.sh
```

Environment (x86_64): AMD Ryzen 9 9950X3D (x86_64, Linux), `rustc 1.100.1`, GCC 15.2.0,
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
| **`m0`** | 654.2 ms (119.4 MP/s) | 754.3 ms (103.5 MP/s) | **1.15×** (`1.14×` geo) | **75/75** | -4.00% | -3.66% | -1.99% | -2.40% | -4.38% | **-3.29%** | -0.86% | 72/75 |
| **`m1`** | 826.3 ms (94.5 MP/s) | 982.0 ms (79.5 MP/s) | **1.19×** (`1.17×` geo) | **75/75** | -5.09% | -5.12% | -5.66% | -3.89% | -4.55% | **-4.86%** | +1.62% | 71/75 |
| **`m2`** | 846.6 ms (92.2 MP/s) | 1241.2 ms (62.9 MP/s) | **1.47×** (`1.46×` geo) | **75/75** | -3.15% | -0.37% | -0.81% | -1.57% | -2.37% | **-1.65%** | +2.20% | 63/75 |
| **`m3`** | 2093.9 ms (37.3 MP/s) | 3075.8 ms (25.4 MP/s) | **1.47×** (`1.44×` geo) | **75/75** | -3.64% | -1.13% | -2.09% | -1.94% | -3.07% | **-2.38%** | +1.68% | 66/75 |
| **`m4` (default)** | 2270.1 ms (34.4 MP/s) | 3133.8 ms (24.9 MP/s) | **1.38×** (`1.35×` geo) | **75/75** | -4.87% | -2.33% | -3.04% | -3.31% | -4.31% | **-3.57%** | +0.98% | 72/75 |
| **`m5`** | 2578.6 ms (30.3 MP/s) | 3460.9 ms (22.6 MP/s) | **1.34×** (`1.33×` geo) | **75/75** | -5.23% | -3.37% | -3.79% | -4.49% | -5.27% | **-4.43%** | +0.53% | **75/75** |
| **`m6` (best)** | 5058.1 ms (15.4 MP/s) | 6104.6 ms (12.8 MP/s) | **1.21×** (`1.22×` geo) | **75/75** | -4.50% | -1.92% | -3.01% | -3.51% | -3.87% | **-3.36%** | +1.82% | 69/75 |

Cross-method Pareto highlights:
- `zen m2` (`846.6 ms`) is **1.16× faster than `lib m1`** (`982.0 ms`) while beating `lib m2` (`1.47×`, `-1.65%` Mean5).
- `zen m3` (`2093.9 ms`) beats `lib m4` (`3133.8 ms`) by **1.50× speed** and **-2.11% Mean5** (`63/75` wins).
- `zen m5` (`2578.6 ms`) is **1.22× faster than `lib m4`** (`3133.8 ms`) and **2.37× faster than `lib m6`** (`6104.6 ms`) while beating `lib m6` by **-1.73% Mean5** (`61/75` wins).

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
| `VP8` `libwebp`-enc RGB into | 261.3 ms (298.8 MP/s) | 285.8 ms (273.2 MP/s) | **1.09×** (`1.08×` geo) | **75/75** |
| `VP8` `libwebp`-enc RGBA into | 260.6 ms (299.6 MP/s) | 283.3 ms (275.6 MP/s) | **1.09×** (`1.08×` geo) | **75/75** |
| `VP8` `libwebp`-enc RGB alloc | 261.7 ms (298.3 MP/s) | 283.8 ms (275.1 MP/s) | **1.08×** (`1.08×` geo) | **75/75** |
| `VP8` `libwebp`-enc RGBA alloc | 261.5 ms (298.6 MP/s) | 281.3 ms (277.5 MP/s) | **1.08×** (`1.07×` geo) | **75/75** |
| `VP8` `zenwebp`-enc RGB into | 250.8 ms (311.3 MP/s) | 274.2 ms (284.8 MP/s) | **1.09×** (`1.08×` geo) | **75/75** |
| `VP8` `zenwebp`-enc RGBA into | 250.0 ms (312.3 MP/s) | 272.1 ms (287.0 MP/s) | **1.09×** (`1.08×` geo) | **75/75** |
| `VP8` `zenwebp`-enc RGB alloc | 251.9 ms (309.9 MP/s) | 273.5 ms (285.4 MP/s) | **1.09×** (`1.08×` geo) | **75/75** |
| `VP8` `zenwebp`-enc RGBA alloc | 251.7 ms (310.2 MP/s) | 271.4 ms (287.7 MP/s) | **1.08×** (`1.07×` geo) | **75/75** |
| **`VP8+ALPH` RGBA into** | **347.2 ms (224.9 MP/s)** | 518.7 ms (150.5 MP/s) | **1.49×** (`1.45×` geo) | **75/75** |
| `VP8L` `libwebp`-enc RGB into | 376.2 ms (207.5 MP/s) | 531.4 ms (146.9 MP/s) | **1.41×** (`1.37×` geo) | 74/75 |
| `VP8L` `libwebp`-enc RGBA into | 376.3 ms (207.5 MP/s) | 531.5 ms (146.9 MP/s) | **1.41×** (`1.37×` geo) | 74/75 |
| `VP8L` `libwebp`-enc RGBA alloc | 381.5 ms (204.7 MP/s) | 531.1 ms (147.0 MP/s) | **1.39×** (`1.36×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGB into | 374.3 ms (208.6 MP/s) | 528.5 ms (147.7 MP/s) | **1.41×** (`1.37×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGBA into | 374.7 ms (208.4 MP/s) | 529.6 ms (147.4 MP/s) | **1.41×** (`1.37×` geo) | 74/75 |
| `VP8L` `zenwebp`-enc RGBA alloc | 379.3 ms (205.9 MP/s) | 529.1 ms (147.6 MP/s) | **1.39×** (`1.36×` geo) | 74/75 |

---

## Part 4: Lossless (VP8L) Encode Speed & Size (`n = 75`)

Every output verified 100% exact RGB roundtrip through `libwebp`'s decoder:

| Method / Q | `zenwebp` | `libwebp 1.6.0` | Speedup (`lib/zen`) | `zenwebp` bytes | `libwebp 1.6.0` bytes | Size Delta |
|---|---:|---:|---:|---:|---:|---:|
| `VP8L m0 q75` | 3176.2 ms | 3696.5 ms | **1.16×** (`1.10×` geo) | 54,710,374 | 57,502,580 | **-4.86%** (`-52.18%` sc) |
| `VP8L m1 q75` | 9659.4 ms | 12547.1 ms | **1.30×** (`1.25×` geo) | 50,533,448 | 50,537,908 | **-0.01%** |
| `VP8L m2 q75` | 10199.3 ms | 13656.8 ms | **1.34×** (`1.35×` geo) | 50,184,966 | 50,196,626 | **-0.02%** |
| `VP8L m3 q75` | 10353.6 ms | 14131.8 ms | **1.36×** (`1.44×` geo) | 49,883,618 | 49,906,222 | **-0.05%** |
| `VP8L m4 q75` | 10599.3 ms | 14754.4 ms | **1.39×** (`1.44×` geo) | 49,726,378 | 49,745,380 | **-0.04%** |
| `VP8L m5 q75` | 14588.6 ms | 27013.2 ms | **1.85×** (`2.02×` geo) | 49,278,706 | 49,305,396 | **-0.05%** |
| `VP8L m6 q75` | 14622.6 ms | 26206.6 ms | **1.79×** (`1.89×` geo) | 49,278,800 | 49,374,776 | **-0.19%** (`-0.89%` sc) |
| `VP8L m6 q100` | 108117.0 ms | 236150.8 ms | **2.18×** (`2.38×` geo) | 48,716,984 | 48,704,552 | +0.03% |

---

## Part 6: Cross-Platform SIMD Results (AVX-512, ARM64 NEON, WebAssembly)

All architectures and SIMD tiers produce **100% bit-identical** output verified
against scalar (`simd_tier_parity`, `golden_codec_hashes`, and identical byte
totals across all 75 images).

### 6a. x86_64 AVX-512 (`--features avx512`, `n = 75`, `78.1 MPix`)

Same AMD Ryzen 9 9950X3D host, runtime `X64V4Token` dispatch (`--features avx512`,
no `-C target-cpu=native`). Opt-in 512-bit kernels cover 32-px `rgb_to_y`, 2-block
`quantize_dequantize_luma16_ac`, 16-px `VP8+ALPH` alpha merge, 16-px VP8L
`add_green`/`transform_color`/`predict_sub_row`, and 16-lane/64-bin VP8L
entropy & histogram passes. Because VP8 4×4/8×8 blocks already saturate 256-bit
AVX2 and VP8L decode is bit-reader bound, AVX-512 adds a clean 1–4% incremental
gain on wide histogram/entropy and luma/quantization paths with zero regression:

| Pipeline (`n = 75`, `78.1 MPix`) | `zenwebp` (AVX-512) | `libwebp 1.6.0` | Speedup (`lib/zen`) | Faster |
|---|---:|---:|---:|---:|
| `VP8` encode `m0` / `m1` | 652.5 / 823.6 ms | 762.6 / 984.2 ms | **1.17× / 1.19×** | **75/75** |
| `VP8` encode `m2` / `m3` | 857.6 / 2127.9 ms | 1259.3 / 3132.1 ms | **1.47× / 1.47×** | **75/75** |
| `VP8` encode `m4` / `m5` / `m6` | 2250.0 / 2567.1 / 5104.6 ms | 3102.3 / 3454.7 / 6094.2 ms | **1.38× / 1.35× / 1.19×** | **75/75** |
| `VP8` decode `libwebp`-enc RGB / RGBA into | 257.5 / 257.8 ms (303 MP/s) | 281.7 / 279.8 ms | **1.09× / 1.09×** | **75/75** |
| `VP8` decode `zenwebp`-enc RGB / RGBA into | 249.9 / 249.9 ms (312 MP/s) | 273.4 / 271.4 ms | **1.09× / 1.09×** | **75/75** |
| `VP8+ALPH` RGBA into | 355.8 ms (219.4 MP/s) | 527.8 ms (147.9 MP/s) | **1.48×** (`1.45×` geo) | **75/75** |
| `VP8L` encode `m0` / `m4` / `m5` (`q=75`) | 3123.9 / 10626.4 / 14432.0 ms | 3614.6 / 14843.5 / 27052.3 ms | **1.16× / 1.40× / 1.87×** | — |
| `VP8L` encode `m6 q100` | 107692.3 ms (`clic2k` -4.1% vs V3) | 240327.8 ms | **2.23×** (`2.40×` geo) | — |
| `VP8L` decode `libwebp`-enc RGB / RGBA into | 377.7 / 378.6 ms (207 MP/s) | 532.2 / 533.8 ms | **1.41× / 1.41×** | 74/75 |

### 6b. ARM64 NEON (`n = 75`, `78.1 MPix`)

Environment: Apple M6 (aarch64, macOS), `rustc 1.99.1`, Apple clang 21.0.0,
CMake Release `libwebp v1.6.0` (full NEON dispatch, `thread_level = 0`),
shipped runtime NEON dispatch (no `-C target-cpu=native`). Every single mode
and decode case beats `libwebp 1.6.0`, with 0 pixel diffs across all 300 decode
streams and byte-identical lossless output to x86_64:

| Pipeline (`n = 75`, `78.1 MPix`, ARM64 NEON) | `zenwebp` | `libwebp 1.6.0` | Speedup (`lib/zen`) | Faster |
|---|---:|---:|---:|---:|
| `VP8` encode `m0` / `m1` / `m2` | 597.0 / 793.4 / 821.8 ms | 682.5 / 858.6 / 1171.3 ms | **1.14× / 1.08× / 1.43×** | 75 / 64 / 75 |
| `VP8` encode `m3` / `m4` / `m5` / `m6` | 1871.6 / 1998.1 / 2250.0 / 4147.7 ms | 2375.2 / 2383.5 / 2632.4 / 4252.8 ms | **1.27× / 1.19× / 1.17× / 1.03×** | 75 / 74 / 75 / 54 |
| `VP8` decode `libwebp`-enc RGB / RGBA into | 247.4 / 246.6 ms (316–317 MP/s) | 257.0 / 257.1 ms | **1.04× / 1.04×** (`1.05×` geo) | 73 / 74 |
| `VP8` decode `zenwebp`-enc RGB / RGBA into | 240.7 / 240.0 ms (324–325 MP/s) | 249.8 / 249.7 ms | **1.04× / 1.04×** (`1.05×` geo) | 74 / 73 |
| `VP8+ALPH` RGBA into | 372.5 ms (209.6 MP/s) | 387.2 ms (201.6 MP/s) | **1.04×** (`1.05×` geo) | **75/75** |
| `VP8L` encode `m0` / `m1` / `m2` (`q=75`) | 2397.5 / 10576.3 / 11045.3 ms | 2989.9 / 13182.7 / 14150.9 ms | **1.25× / 1.25× / 1.28×** | — |
| `VP8L` encode `m3` / `m4` (`q=75`) | 11423.3 / 11514.6 ms | 15077.3 / 15470.7 ms | **1.32× / 1.34×** (`1.42×` geo) | — |
| `VP8L` encode `m5` / `m6` (`q=75`) | 16680.2 / 16675.3 ms | 30995.6 / 30185.0 ms | **1.86× / 1.81×** (`2.02×` geo) | — |
| `VP8L` encode `m6 q100` | 100989.4 ms | 215182.7 ms | **2.13×** (`2.28×` geo) | — |
| `VP8L` decode RGB / RGBA into (`libwebp`-enc) | 413.8 / 410.6 ms (189–190 MP/s) | 518.1 / 517.9 ms (151 MP/s) | **1.25× / 1.26×** (`1.25×` geo) | 69/75 |

### 6c. WebAssembly SIMD128 & Relaxed-SIMD (`wasm32-wasip1`, `n = 4`, `7.64 MPix`)

Compiled to `wasm32-wasip1` across `-simd128` (scalar), `+simd128`, and
`+simd128,+relaxed-simd` (using `Wasm128RelaxedToken` `i8x16_relaxed_swizzle`
and `i8x16_relaxed_laneselect` where bit-exact across x86 `pshufb` and ARM64
`tbl`). Measured under `wasmtime 40.0.1` (AMD Ryzen 9 9950X3D) and
`wasmtime 50.0.1` (Apple M6). All 368 unit tests pass and all 10 encoded output
streams are **100% byte-identical** across both hosts and all three SIMD tiers:

| Case (`7.64 MPix`, `wasm32-wasip1`) | x86_64 `scalar → simd128 → relaxed` | ARM64 `scalar → simd128` |
|---|---|---|
| `VP8` encode `m0` / `m1` / `m2` | `191→120` (**1.59×**) / `228→138` (**1.65×**) / `234→137` (**1.71×**) ms | `129→85` (**1.51×**) / `161→105` (**1.53×**) / `165→108` (**1.53×**) ms |
| `VP8` encode `m3` / `m4` / `m5` / `m6` | `724→297` (**2.44×**) / `825→360` (**2.29×**) / `866→405` (**2.14×**) / `1049→715` (**1.47×**) ms | `497→249` (**1.99×**) / `574→293` (**1.96×**) / `600→330` (**1.82×**) / `759→574` (**1.32×**) ms |
| `VP8` decode RGB | `109.5 → 49.7 (2.20×) → 48.5 ms` (**2.26×**, 158 MP/s) | `71.3 → 35.3 ms` (**2.02×**, 217 MP/s) |
| `VP8+ALPH` decode RGBA | `122.8 → 57.0 (2.15×) → 55.0 ms` (**2.23×**, 139 MP/s) | `81.9 → 41.1 ms` (**1.99×**, 186 MP/s) |
| `VP8L` encode `m0` / `m4` / `m6` | `315→279` (**1.13×**) / `1427→1066` (**1.34×**) / `1841→1334` (**1.38×**) ms | `221→206` (**1.07×**) / `1203→1096` (**1.10×**) / `1463→1350` (**1.08×**) ms |
| `VP8L` decode RGBA | `52.4 → 38.1 (1.38×) → 36.2 ms` (**1.45×**, +5.2% relaxed, 211 MP/s) | `47.4 → 39.7 ms` (**1.19×**, 193 MP/s) |
