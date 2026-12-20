# Principled Comparative Study: `zenwebp` vs `libwebp` (`2026-12-20`)

Reproducible head-to-head comparison of pure safe-Rust
**`zenwebp 0.5.2`** (lossless `547a4a6c`, lossy `e312da0d` — unchanged in `0.5.2`)
against CMake Release **`libwebp 1.6.0`** (`main` commit `8d94efe`) across
**75 standard public images (78.1 MPix)** covering lossy BD-rate (5 independent
perceptual metrics + PSNR), lossy encode speed, lossy decode speed, lossless
encode speed & file size, and lossless decode speed.

---

## Executive Summary

Across every default pipeline (single-threaded, shipped runtime SIMD dispatch,
no `-C target-cpu=native`), `zenwebp` is faster than CMake Release
`libwebp 1.6.0` (with full SSE2 + SSE4.1 + AVX2 runtime dispatch), producing
smaller higher-quality lossy files and matching-to-smaller lossless files:

| Pipeline | Speed vs `libwebp 1.6.0` | Quality / Size vs `libwebp 1.6.0` |
|---|---|---|
| **Lossy (VP8) decode** (75 imgs, 150 streams) | **1.03–1.05× faster** (`296–307 MP/s` vs `285–296 MP/s`) | **0 pixel diffs** across all 150 streams |
| **Lossless (VP8L) decode** (75 imgs, 150 streams) | **1.04–1.05× faster** (`194–210 MP/s` vs `187–199 MP/s`) | **0 pixel diffs** across all 150 streams |
| **Lossy (VP8) encode `m4`** (default) | **1.03× faster** (`31.1` vs `30.3 MP/s`; 57/75 faster) | **-3.58% mean BD-rate** (5 perceptual metrics; 72/75 wins) |
| **Lossy (VP8) encode `m5`** | **1.05× faster** (`27.9` vs `26.6 MP/s`; 61/75 faster) | **-4.40% mean BD-rate** (**75/75 = 100% wins**; beats `libwebp m6` at **1.97×** speed) |
| **Lossy (VP8) encode `m6`** (best) | **1.05× faster** (`14.8` vs `14.1 MP/s`; 54/75 faster) | **-3.35% mean BD-rate** (69/75 wins) |
| **Lossless (VP8L) encode `m0`–`m6`** (`q=75`) | **1.17× (`m0`), 1.29× (`m4`), 1.68× (`m6`) faster** | **`-4.86%` (`m0`), `+0.00%` (`m4`, `+2,256 B` of `49.7 MB`), `-0.16%` (`m6`)**; 100% pixel-exact |
| **Lossless (VP8L) encode `m6 q100`** | **0.99× total (`1.08×` geomean; `1.56×` screens)** | **`+0.00%`** (`48,716,984` vs `48,715,928` bytes); 100% pixel-exact |

At the same quality parameter (`q = 70`), `zenwebp` simultaneously produces
**smaller files and higher perceptual quality** across all 5 metrics:
- `m4` (default): `-0.07%` smaller, `+1.58` SSIMULACRA2, `-0.038` Butteraugli 3-norm, `+0.029` CVVDP, `+1.58` zensim-B (`+0.00` dB PSNR)
- `m5`: **`-2.08%` smaller**, `+1.12` SSIMULACRA2, `-0.027` Butteraugli 3-norm, `+0.024` CVVDP, `+1.32` zensim-B
- `m6`: **`-1.54%` smaller**, `+1.28` SSIMULACRA2, `-0.024` Butteraugli 3-norm, `+0.026` CVVDP, `+1.30` zensim-B

---

## Methodology & Fairness Controls

- **Upstream C baseline (not `libwebp-sys` defaults):** `libwebp` is cloned
  directly from `https://chromium.googlesource.com/webm/libwebp` at commit
  `8d94efe` (`enc=1.6.0`, `dec=1.6.0`, `libsharpyuv 0.4.2`) and compiled with
  `cmake -DCMAKE_BUILD_TYPE=Release` (full runtime SSE2 + SSE4.1 + AVX2
  dispatch). Default `libwebp-sys 0.14.5` omits SSE4.1/AVX2 unless opt-in Cargo
  features are enabled, which makes `libwebp-sys` artificially slower than
  upstream CMake Release `libwebp`; this study avoids that bias.
- **No `-C target-cpu=native`:** Both `zenwebp` and `libwebp` are built with
  default release settings using shipped runtime SIMD detection.
- **Single-threaded on both sides:** `config.thread_level = 0` in `libwebp`,
  single-threaded in `zenwebp`.
- **Interleaved paired timing:** Every timing point runs warmup iterations
  followed by alternating `zenwebp` / `libwebp` invocations (flipping which runs
  first each iteration and per image index) and reports the per-image median
  summed across the corpus plus geometric mean of per-image speedups.
- **Independent correctness checks:**
  - Lossy BD-rate (Part 1) decodes both encoders' outputs through `libwebp`'s
    reference decoder (`WebPDecodeRGBInto`).
  - Lossy decode (Part 3) asserts **0 pixel differences** between `zenwebp` and
    `libwebp` decoders across all 150 bitstreams (75 `libwebp`-encoded + 75
    `zenwebp`-encoded).
  - Lossless encode (Part 4) decodes every `zenwebp` output back through
    `libwebp` and asserts 100% exact RGB roundtrip across all 300 outputs
    (75 images × 4 presets).
  - Lossless decode (Part 5) asserts 0 pixel differences across all 150 streams.
- **Public, uncurated 75-image corpus (78.1 MPix)** auto-fetched from
  [`imazen/codec-corpus`](https://github.com/imazen/codec-corpus) v1.1.0:
  - `cid22` (41 images): all `CID22/CID22-512/validation/*.png` (512×512 photos)
  - `clic2k` (12 images): first 12 sorted `clic2025/final-test/*.png` (2K photos, 1.9–3.4 MPix)
  - `gb82` (12 images): first 12 sorted `gb82/*.png` (576×576 photos)
  - `sc` (10 images): all `gb82-sc/*.png` (1K–4K UI/web/terminal screenshots)
- **BD-rate integration:** Piecewise-linear log-rate BD-rate over the common
  quality overlap interval across 7 quality points (`q ∈ {15, 25, 40, 55, 70, 82, 92}`).
  Negative BD-rate means `zenwebp` uses fewer bytes at equal quality.
- **Environment:**
  - CPU: AMD Ryzen 9 9950X3D (x86_64, Linux 7.0.0)
  - Rust: `rustc 1.100.1 (20ddd0171 2026-11-25)`
  - C compiler: `cc (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
  - `zenwebp`: `0.5.2` (`547a4a6c` for lossless Parts 4–5; `e312da0d` for lossy Parts 1–3, unchanged in `0.5.2`)
  - `libwebp`: `1.6.0` (`8d94efe`)

### Reproduce in One Command

Requirements: Rust toolchain, `git`, `cmake`, C compiler, internet access on
first run (to fetch `libwebp` and `imazen/codec-corpus` v1.1.0):

```bash
./benchmarks/libwebp-study/run.sh
```

Useful subsets:

```bash
PART=quality  ./benchmarks/libwebp-study/run.sh   # Part 1 (lossy BD-rate) only (~5 min)
PART=speed    ./benchmarks/libwebp-study/run.sh   # Parts 2-5 (speed & lossless) only
PART=lossless ./benchmarks/libwebp-study/run.sh   # Parts 4-5 (lossless encode & decode) only
LIMIT=2       ./benchmarks/libwebp-study/run.sh   # Quick 8-image smoke test
```

---

## Part 1: Lossy (VP8) Quality & BD-Rate (75 images, 7 QPs `15..92`)

Negative BD-rate = `zenwebp` produces smaller files at identical quality.
Metrics: `SSIM2` (`fast-ssim2` 0.10.1), `BA3` & `BAmax` (`butteraugli` 0.10.0
3-norm & max-norm), `CVVDP` (`cvvdp` 0.1.0 StandardFhd), `ZenB` (`zensim`
Profile B, `f5f25c4`), `Mean5` (unweighted mean of the 5 perceptual metrics),
`PSNR` (RGB dB), `Win5` (images with negative `Mean5`).

| Comparison | SSIM2 | BA3 | BAmax | CVVDP | ZenB | **Mean5** | PSNR | Win5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`zen m0 vs lib m0`** | -8.60% | -12.62% | -11.22% | -9.91% | -9.39% | **-10.35%** | -9.08% | 72/75 |
| `  cid22` (41) | -9.81% | -13.46% | -11.97% | -11.39% | -10.78% | **-11.48%** | -10.07% | 40/41 |
| `  clic2k` (12) | -8.39% | -15.61% | -14.81% | -9.68% | -9.02% | **-11.50%** | -8.31% | 11/12 |
| `  gb82` (12) | -7.53% | -11.27% | -11.39% | -8.53% | -8.03% | **-9.35%** | -9.22% | 12/12 |
| `  sc` (10) | -5.18% | -7.19% | -3.60% | -5.76% | -5.81% | **-5.51%** | -5.82% | 9/10 |
| **`zen m4 vs lib m4` (default)** | **-4.87%** | **-2.33%** | **-3.08%** | **-3.31%** | **-4.30%** | **-3.58%** | +0.98% | **72/75** |
| `  cid22` (41) | -4.73% | -2.37% | -3.77% | -3.05% | -4.22% | **-3.63%** | +1.16% | 41/41 |
| `  clic2k` (12) | -6.68% | -3.10% | -4.12% | -4.34% | -5.76% | **-4.80%** | +0.25% | 11/12 |
| `  gb82` (12) | -4.53% | -1.74% | -2.42% | -2.91% | -3.43% | **-3.01%** | +1.97% | 12/12 |
| `  sc` (10) | -3.66% | -1.98% | +0.21% | -3.59% | -3.90% | **-2.59%** | -0.06% | 8/10 |
| **`zen m5 vs lib m5`** | **-5.23%** | **-3.33%** | **-3.66%** | **-4.49%** | **-5.27%** | **-4.40%** | +0.53% | **75/75** |
| `  cid22` (41) | -4.77% | -2.77% | -3.19% | -3.87% | -5.02% | **-3.92%** | +0.87% | 41/41 |
| `  clic2k` (12) | -6.83% | -3.83% | -3.10% | -5.69% | -6.71% | **-5.23%** | +0.30% | 12/12 |
| `  gb82` (12) | -4.76% | -2.94% | -3.28% | -3.81% | -4.43% | **-3.84%** | +0.36% | 12/12 |
| `  sc` (10) | -5.78% | -5.52% | -6.72% | -6.43% | -5.59% | **-6.01%** | -0.42% | 10/10 |
| **`zen m6 vs lib m6`** | **-4.49%** | **-1.92%** | **-2.98%** | **-3.51%** | **-3.87%** | **-3.35%** | +1.82% | **69/75** |
| `  cid22` (41) | -4.24% | -1.46% | -3.01% | -3.04% | -3.78% | **-3.11%** | +2.01% | 38/41 |
| `  clic2k` (12) | -5.99% | -2.54% | -3.43% | -4.12% | -5.71% | **-4.36%** | +1.45% | 11/12 |
| `  gb82` (12) | -3.89% | -1.28% | -1.06% | -2.67% | -2.98% | **-2.38%** | +2.31% | 11/12 |
| `  sc` (10) | -4.46% | -3.78% | -4.62% | -5.70% | -3.08% | **-4.33%** | +0.89% | 9/10 |
| **`zen m4 vs lib m6`** | -1.05% | +1.52% | +0.49% | +0.81% | +0.36% | +0.43% | +3.21% | 29/75 |
| **`zen m5 vs lib m6`** | **-2.79%** | **-0.22%** | **-1.44%** | **-2.03%** | **-2.12%** | **-1.72%** | +3.63% | **60/75** |

### Same-Quality Parameter Snapshot (`q = 70`, 75 images)

| Method | Total Size Delta | ΔSSIM2 | ΔBA3 (lower better) | ΔCVVDP | ΔZenB | ΔPSNR |
|---|---:|---:|---:|---:|---:|---:|
| `VP8 m0 q70` | -11.06% | -1.09 | +0.002 | -0.008 | -0.82 | -0.28 dB |
| `VP8 m4 q70` | **-0.07%** | **+1.58** | **-0.038** | **+0.029** | **+1.58** | +0.00 dB |
| `VP8 m5 q70` | **-2.08%** | **+1.12** | **-0.027** | **+0.024** | **+1.32** | -0.11 dB |
| `VP8 m6 q70` | **-1.54%** | **+1.28** | **-0.024** | **+0.026** | **+1.30** | -0.10 dB |

---

## Part 2: Lossy (VP8) Encode Speed (75 images, 78.1 MPix, `q = 75`)

Interleaved medians (`1` warmup, `5` timed pairs). Speedup `> 1.00×` means `zenwebp` is faster.

| Method | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | Faster Images |
|---|---:|---:|---:|---:|
| `VP8 m0 q75` | 1359.4 ms (57.4 MP/s) | 757.5 ms (103.1 MP/s) | 0.56× (0.56×) | 0/75 (0%) |
| `VP8 m2 q75` | 1274.6 ms (61.3 MP/s) | 1258.5 ms (62.0 MP/s) | 0.99× (0.99×) | 35/75 (47%) |
| **`VP8 m4 q75` (default)** | **2507.4 ms (31.1 MP/s)** | 2579.6 ms (30.3 MP/s) | **1.03× (1.02×)** | **57/75 (76%)** |
| `  cid22` (41) | 452.2 ms (23.8 MP/s) | 469.6 ms (22.9 MP/s) | **1.04×** | 38/41 |
| `  clic2k` (12) | 1236.5 ms (26.4 MP/s) | 1303.5 ms (25.1 MP/s) | **1.05×** | 9/12 |
| `  gb82` (12) | 153.2 ms (26.0 MP/s) | 158.5 ms (25.1 MP/s) | **1.03×** | 9/12 |
| `  sc` (10) | 665.6 ms (46.0 MP/s) | 648.1 ms (47.3 MP/s) | 0.97× | 1/10 |
| **`VP8 m5 q75`** | **2803.1 ms (27.9 MP/s)** | 2937.2 ms (26.6 MP/s) | **1.05× (1.05×)** | **61/75 (81%)** |
| `  cid22` (41) | 499.8 ms (21.5 MP/s) | 535.3 ms (20.1 MP/s) | **1.07×** | 40/41 |
| `  clic2k` (12) | 1381.5 ms (23.7 MP/s) | 1481.7 ms (22.1 MP/s) | **1.07×** | 9/12 |
| `  gb82` (12) | 167.9 ms (23.7 MP/s) | 178.4 ms (22.3 MP/s) | **1.06×** | 9/12 |
| `  sc` (10) | 753.8 ms (40.7 MP/s) | 741.8 ms (41.3 MP/s) | 0.98× | 3/10 |
| **`VP8 m6 q75`** | **5280.4 ms (14.8 MP/s)** | 5518.1 ms (14.1 MP/s) | **1.05× (1.03×)** | **54/75 (72%)** |
| `  cid22` (41) | 972.8 ms (11.0 MP/s) | 1040.5 ms (10.3 MP/s) | **1.07×** | 37/41 |
| `  clic2k` (12) | 2757.2 ms (11.9 MP/s) | 2957.3 ms (11.1 MP/s) | **1.07×** | 8/12 |
| `  gb82` (12) | 317.8 ms (12.5 MP/s) | 334.3 ms (11.9 MP/s) | **1.05×** | 7/12 |
| `  sc` (10) | 1232.6 ms (24.9 MP/s) | 1186.0 ms (25.8 MP/s) | 0.96× | 2/10 |

---

## Part 3: Lossy (VP8) Decode Speed (75 images, 78.1 MPix, `q = 75`)

Interleaved medians (`3` warmups, `15` timed pairs). **Verified: 0 pixel diffs across all 150 bitstreams** (both `libwebp`-encoded and `zenwebp`-encoded).

| Decode Case | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | Faster Images |
|---|---:|---:|---:|---:|
| **`libwebp`-enc RGB into** | **262.6 ms (297.3 MP/s)** | 273.6 ms (285.4 MP/s) | **1.04× (1.03×)** | 69/75 (92%) |
| **`libwebp`-enc RGBA into** | **262.0 ms (298.0 MP/s)** | 271.3 ms (287.8 MP/s) | **1.04× (1.03×)** | 68/75 (91%) |
| **`libwebp`-enc RGB alloc** | **264.1 ms (295.6 MP/s)** | 273.4 ms (285.6 MP/s) | **1.04× (1.03×)** | 67/75 (89%) |
| **`libwebp`-enc RGBA alloc** | **263.7 ms (296.0 MP/s)** | 271.0 ms (288.1 MP/s) | **1.03× (1.02×)** | 66/75 (88%) |
| **`zenwebp`-enc RGB into** | **255.1 ms (306.0 MP/s)** | 266.8 ms (292.6 MP/s) | **1.05× (1.04×)** | 70/75 (93%) |
| **`zenwebp`-enc RGBA into** | **254.7 ms (306.5 MP/s)** | 264.5 ms (295.2 MP/s) | **1.04× (1.03×)** | 70/75 (93%) |
| **`zenwebp`-enc RGB alloc** | **256.4 ms (304.5 MP/s)** | 266.4 ms (293.1 MP/s) | **1.04× (1.03×)** | 69/75 (92%) |
| **`zenwebp`-enc RGBA alloc** | **256.2 ms (304.8 MP/s)** | 263.8 ms (296.0 MP/s) | **1.03× (1.02×)** | 66/75 (88%) |

Per-category `libwebp`-enc RGBA into: `cid22` `1.01×` (37/41), `clic2k` `1.04×` (12/12), `gb82` `1.02×` (9/12), `sc` `1.06×` (10/10).
Bitstreams encoded by `zenwebp` also decode ~3% faster in both decoders due to its cleaner loop-filter setting.

---

## Part 4: Lossless (VP8L) Encode Speed & Size (75 images, 78.1 MPix)

Interleaved medians (`1` warmup, `3` pairs for `q=75`; `1` warmup, `1` alternating pair for exhaustive `m6 q100`).
**Verified: 100% pixel-exact roundtrip** decoded independently through `libwebp` on all 300 outputs.

| Method / Q | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | `zenwebp` bytes | `libwebp` bytes | Size Delta |
|---|---:|---:|---:|---:|---:|---:|
| **`VP8L m0 q75`** | **3,168.4 ms** | 3,704.3 ms | **1.17× (1.11×)** | **54,710,374** | 57,506,130 | **-4.86%** |
| `  cid22` (41) | 567.2 ms | 644.5 ms | 1.14× | 12,772,458 | 12,983,474 | -1.63% |
| `  clic2k` (12) | 2,066.6 ms | 2,416.8 ms | 1.17× | 35,612,958 | 35,684,448 | -0.20% |
| `  gb82` (12) | 219.7 ms | 260.4 ms | 1.19× | 4,080,512 | 4,140,654 | -1.45% |
| `  sc` (10) | 315.0 ms | 382.6 ms | 1.21× | 2,244,446 | 4,697,554 | **-52.22%** |
| **`VP8L m4 q75` (default)** | **11,194.5 ms** | 14,442.6 ms | **1.29× (1.32×)** | 49,726,378 | 49,724,122 | **+0.00%** |
| `  cid22` (41) | 2,288.2 ms | 3,004.7 ms | 1.31× | 11,335,250 | 11,334,944 | +0.00% |
| `  clic2k` (12) | 6,361.1 ms | 7,316.5 ms | 1.15× | 32,701,760 | 32,702,708 | -0.00% |
| `  gb82` (12) | 801.0 ms | 1,021.4 ms | 1.28× | 3,642,230 | 3,642,024 | +0.01% |
| `  sc` (10) | 1,744.2 ms | 3,100.0 ms | **1.78×** | 2,047,138 | 2,044,446 | +0.13% |
| **`VP8L m6 q75`** | **15,260.3 ms** | 25,627.1 ms | **1.68× (1.82×)** | **49,278,800** | 49,359,060 | **-0.16%** |
| `  cid22` (41) | 4,670.1 ms | 11,014.3 ms | **2.36×** | 11,168,818 | 11,188,980 | -0.18% |
| `  clic2k` (12) | 7,525.0 ms | 9,342.4 ms | 1.24× | 32,439,634 | 32,483,306 | -0.13% |
| `  gb82` (12) | 1,058.0 ms | 1,563.5 ms | 1.48× | 3,609,008 | 3,608,708 | +0.01% |
| `  sc` (10) | 2,007.2 ms | 3,706.8 ms | **1.85×** | 2,061,340 | 2,078,066 | **-0.80%** |
| **`VP8L m6 q100`** | 169,968.9 ms | 167,716.7 ms | 0.99× (**1.08×**) | 48,716,984 | 48,715,928 | **+0.00%** |
| `  cid22` (41) | 69,613.5 ms | 74,417.7 ms | 1.07× | 11,039,612 | 11,039,852 | -0.00% |
| `  clic2k` (12) | 69,647.7 ms | 58,631.0 ms | 0.84× | 32,239,736 | 32,239,064 | +0.00% |
| `  gb82` (12) | 20,999.0 ms | 19,548.5 ms | 0.93× | 3,565,284 | 3,564,886 | +0.01% |
| `  sc` (10) | 9,708.8 ms | 15,119.4 ms | **1.56×** | 1,872,352 | 1,872,126 | +0.01% |

---

## Part 5: Lossless (VP8L) Decode Speed (75 images, 78.1 MPix, `m4 q75` streams)

Interleaved medians (`3` warmups, `15` timed pairs). **Verified: 0 pixel diffs across all 150 bitstreams.**

| Decode Case | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | Faster Images |
|---|---:|---:|---:|---:|
| **`libwebp`-enc RGB into** | **372.4 ms (209.7 MP/s)** | 392.0 ms (199.2 MP/s) | **1.05× (1.06×)** | 64/75 (85%) |
| **`libwebp`-enc RGBA into** | **374.0 ms (208.8 MP/s)** | 394.5 ms (197.9 MP/s) | **1.05× (1.06×)** | 63/75 (84%) |
| **`libwebp`-enc RGBA alloc** | **377.2 ms (207.0 MP/s)** | 393.7 ms (198.3 MP/s) | **1.04× (1.05×)** | 60/75 (80%) |
| **`zenwebp`-enc RGB into** | **398.8 ms (195.8 MP/s)** | 418.5 ms (186.6 MP/s) | **1.05× (1.05×)** | 62/75 (83%) |
| **`zenwebp`-enc RGBA into** | **396.9 ms (196.7 MP/s)** | 418.6 ms (186.5 MP/s) | **1.05× (1.06×)** | 62/75 (83%) |
| **`zenwebp`-enc RGBA alloc** | **403.1 ms (193.7 MP/s)** | 418.7 ms (186.5 MP/s) | **1.04× (1.04×)** | 56/75 (75%) |

Per-category `libwebp`-enc RGBA into: `cid22` `1.08×` (39/41), `clic2k` `1.06×` (9/12), `gb82` `1.05×` (8/12), `sc` `1.01×` (7/10).

---

## Honest Caveats & Scope Boundaries

1. **Lossy `m0` speed (`0.56×`):** `zenwebp m0` runs full macroblock analysis
   rather than `libwebp`'s fast-path `FastMBAnalyze`, intentionally trading speed
   for `-10.35%` perceptual BD-rate (`-9.08%` PSNR). Use `m2` (`0.99×` speed)
   or `m4` (`1.03×` speed) when speed matters.
2. **PSNR vs perceptual metrics:** `CostModel::ZenwebpDefault` optimizes for
   modern perceptual metrics (SSIMULACRA2, Butteraugli, CVVDP, zensim) via
   activity-weighted trellis AQ, finer luma DC/Y2 quantization, and cleaner
   edge-preserving loop filtering, resulting in `+0.53%` to `+1.82%` PSNR
   BD-rate at `m4`–`m6`. Callers optimizing specifically for L2 PSNR or
   byte-for-byte `libwebp` parity can opt into `CostModel::StrictLibwebpParity`.
3. **Screenshots at lossy `m4`–`m6` (`0.96–0.98×`):** While `zenwebp` is
   `1.03–1.07×` faster on all photographic sets (`cid22`, `clic2k`, `gb82`) and
   `1.03–1.05×` faster overall, `libwebp` is `2–4%` faster on `gb82-sc` lossy
   screenshots (where `zenwebp m5` achieves `-6.01%` BD-rate).
4. **Exhaustive lossless `m6 q100` on large photos (`0.84–0.93×`):** Overall
   `m6 q100` is `0.99×` total (`1.08×` geomean, `1.56×` on screenshots, `1.07×`
   on `cid22`) at exact size parity (`+0.00%`), while `libwebp` is faster on
   `clic2k` (`0.84×`) and `gb82` (`0.93×`) at `q=100`.
5. **Single-threaded comparison:** Both libraries were measured single-threaded
   (`thread_level = 0`). `libwebp` supports an optional 2-thread decode overlap
   (`width >= 512`) and alpha-on-second-thread encode.
6. **Architecture coverage:** Measurements above are on x86_64 (runtime AVX2 /
   SSE4.1 / SSE2 dispatch). ARM64 (NEON) and WebAssembly (SIMD128) run the same
   harness via `./benchmarks/libwebp-study/run.sh`.
