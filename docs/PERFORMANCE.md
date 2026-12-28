# zenwebp Performance Analysis

Principled comparison of **`zenwebp 0.6.0`** against official CMake Release
**`libwebp 1.6.0`** (`v1.6.0` tag, commit `4fa2191`, built with
`cmake -DCMAKE_BUILD_TYPE=Release` for full SSE2 + SSE4.1 + AVX2 runtime
dispatch). All benchmarks use **shipped runtime SIMD dispatch** (no
`-C target-cpu=native`), single-threaded on both sides (`thread_level = 0`),
with 0-bit pixel-exact verification on all decode and lossless roundtrip checks.

- **Last updated:** `2026-12-27` (`zenwebp 0.6.0`, `rustc 1.100.1`, `gcc 15.2.0`, AMD Ryzen 9 9950X3D).
- **Full 75-image `libwebp 1.6.0` study:** [`benchmarks/vs_libwebp_2026-12-27.md`](../benchmarks/vs_libwebp_2026-12-27.md)
- **Commit-specific `libwebp main` (`7dbad401`) study:** [`benchmarks/vs_libwebp_main_2026-12-27.md`](../benchmarks/vs_libwebp_main_2026-12-27.md)
- **Reproducible harness:** `./benchmarks/libwebp-study/run.sh` (auto-fetches `imazen/codec-corpus` v1.1.0 and builds upstream `libwebp v1.6.0`)

---

## Results Summary (`2026-12-27`, 75 Public Images / 78.1 MPix)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/encode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/encode_light.svg">
  <img alt="WebP encode speed and quality comparing zenwebp 0.6.0 against libwebp 1.6.0 across lossy m0-m6 and lossless m0-m6 + q100" src="../benchmarks/charts/encode_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/decode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/decode_light.svg">
  <img alt="WebP decode throughput comparing zenwebp 0.6.0 against libwebp 1.6.0 across VP8, VP8+ALPH, and VP8L" src="../benchmarks/charts/decode_light.svg">
</picture>

Corpus: 41 `CID22` validation photos + 12 `CLIC2025` 2K final-test photos + 12
`gb82` photos + 10 `gb82-sc` 1K–4K screenshots (`imazen/codec-corpus` v1.1.0).

### Decode Speed (0 Pixel Diffs Across All 300 Lossy + Lossless Streams)

| Decode Pipeline | `zenwebp` | `libwebp 1.6.0` | Speedup | Faster Images |
|---|---:|---:|---:|---:|
| **Lossy (VP8) RGBA into** (`libwebp`-enc) | **260.6 ms (299.6 MP/s)** | 283.3 ms (275.6 MP/s) | **1.09×** | 75/75 (100%) |
| **Lossy (VP8) RGB into** (`libwebp`-enc) | **261.3 ms (298.8 MP/s)** | 285.8 ms (273.2 MP/s) | **1.09×** | 75/75 (100%) |
| **Lossy (VP8) RGB into** (`zenwebp`-enc) | **250.8 ms (311.3 MP/s)** | 274.2 ms (284.8 MP/s) | **1.09×** | 75/75 (100%) |
| **Lossy+Alpha (`VP8+ALPH`) RGBA into** | **347.2 ms (224.9 MP/s)** | 518.7 ms (150.5 MP/s) | **1.49×** | 75/75 (100%) |
| **Lossless (VP8L) RGBA into** (`libwebp`-enc) | **376.3 ms (207.5 MP/s)** | 531.5 ms (146.9 MP/s) | **1.41×** | 74/75 (99%) |
| **Lossless (VP8L) RGB into** (`libwebp`-enc) | **376.2 ms (207.5 MP/s)** | 531.4 ms (146.9 MP/s) | **1.41×** | 74/75 (99%) |

### Lossy (VP8) Encode Speed & Multi-Metric BD-Rate (`q ∈ {15..92}`)

Negative BD-rate = `zenwebp` produces smaller files at identical perceptual quality.

| Method | Encode Speed (`q=75`) | SSIM2 | BA3 | BAmax | CVVDP | ZenB | **Mean5** | Win5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`m0` (fastest)** | **1.15×** (`119.4 MP/s`, 75/75) | -4.00% | -3.66% | -1.99% | -2.40% | -4.38% | **-3.29%** | 72/75 |
| **`m1`** | **1.19×** (`94.5 MP/s`, 75/75) | -5.09% | -5.12% | -5.66% | -3.89% | -4.55% | **-4.86%** | 71/75 |
| **`m2`** | **1.47×** (`92.2 MP/s`, 75/75) | -3.15% | -0.37% | -0.81% | -1.57% | -2.37% | **-1.65%** | 63/75 |
| **`m3`** | **1.47×** (`37.3 MP/s`, 75/75) | -3.64% | -1.13% | -2.09% | -1.94% | -3.07% | **-2.38%** | 66/75 |
| **`m4` (default)** | **1.38×** (`34.4 MP/s`, 75/75) | -4.87% | -2.33% | -3.04% | -3.31% | -4.31% | **-3.57%** | 72/75 |
| **`m5`** | **1.34×** (`30.3 MP/s`, 75/75) | -5.23% | -3.37% | -3.79% | -4.49% | -5.27% | **-4.43%** | **75/75** |
| **`m6` (best)** | **1.21×** (`15.4 MP/s`, 75/75) | -4.50% | -1.92% | -3.01% | -3.51% | -3.87% | **-3.36%** | 69/75 |
| **`zen m5 vs lib m6`** | **2.37× faster** | **-2.80%** | **-0.22%** | **-1.48%** | **-2.04%** | **-2.12%** | **-1.73%** | **61/75** |

### Lossless (VP8L) Encode Speed & Size (100% Pixel-Exact via `libwebp` Decode)

| Method / Q | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | Size Delta |
|---|---:|---:|---:|---:|
| **`m0 q75`** | **3.18 s** | 3.70 s | **1.16× (1.10×)** | **-4.86%** (`-52.18%` screens) |
| **`m1`–`m3 q75`** | **9.66–10.35 s** | 12.55–14.13 s | **1.30×–1.36×** | **-0.01% to -0.05%** |
| **`m4 q75` (default)** | **10.60 s** | 14.75 s | **1.39× (1.44×)** | **-0.04%** (`-19 KB` of `49.7 MB`) |
| **`m5 q75`** | **14.59 s** | 27.01 s | **1.85× (2.02×)** | **-0.05%** |
| **`m6 q75`** | **14.62 s** | 26.21 s | **1.79× (1.89×)** | **-0.19%** (`-0.89%` screens) |
| **`m6 q100`** | **108.12 s** | 236.15 s | **2.18× (2.38×)** | **+0.03%** (`+12 KB` of `48.7 MB`) |

### Cross-Platform SIMD Summary (ARM64 NEON, AVX-512, WebAssembly)

- **ARM64 NEON (Apple M6, full 75 images / 78.1 MPix vs `libwebp 1.6.0`):** Beats `libwebp 1.6.0` on every mode — lossy encode **1.03×–1.43×** (`m0` `1.14×`, `m1` `1.08×`, `m2` `1.43×`, `m3` `1.27×`, `m4` `1.19×`, `m5` `1.17×`, `m6` `1.03×`), VP8 decode **1.04×** (`316–327 MP/s`), `VP8+ALPH` **1.04×** (`75/75`), VP8L decode **1.25×–1.26×** (`188–190 MP/s`), and VP8L encode **1.25×–2.13×** (`m4` `1.34×`, `m5` `1.86×`, `m6 q100` `2.13×`), with 100% byte-identical output to x86_64.
- **x86_64 AVX-512 (`--features avx512`, 75 images / 78.1 MPix):** Adds 1–4% incremental speedups on wide histogram/entropy, luma conversion, and 2-block quantization paths (`VP8 m0` `1.17×`, `VP8 m4` `1.38×`, `VP8 m5` `1.35×`, `VP8 decode` `302–312 MP/s`, `VP8L m5` `1.87×`, `VP8L m6 q100` `2.23×` / `2.40×` geo, `-4.1%` on 2K photos vs AVX2).
- **WebAssembly (`wasm32-wasip1`, `7.64 MPix`, byte-identical across scalar/SIMD128/relaxed-SIMD):** `+simd128` accelerates lossy encode by **1.47×–2.44×** (x86_64 `wasmtime`) and **1.32×–1.99×** (ARM64 `wasmtime`), VP8/VP8+ALPH decode by **2.15×–2.20×** (x86_64) and **1.99×–2.02×** (ARM64), and `+relaxed-simd` adds a further **+5.2%** on VP8L decode (`1.45×` total, `211 MP/s`) and **+2.5–3.5%** on VP8/VP8+ALPH decode (`2.26×` / `2.23×`) on x86_64.

See [`benchmarks/vs_libwebp_2026-12-27.md`](../benchmarks/vs_libwebp_2026-12-27.md)
for full tables (including AVX-512, ARM64 NEON, and WASM breakdowns) and
[`benchmarks/vs_libwebp_main_2026-12-27.md`](../benchmarks/vs_libwebp_main_2026-12-27.md)
for the commit-specific comparison vs unreleased `libwebp` `main` (`7dbad401`).

---

## Optimization History

### Lossless Encoder

- **March 2026 (28x slower → near parity):** Wired the full VP8L pipeline (`encode_vp8l`); replaced `libm::log2` in `fast_slog2` with lookup tables; cut `cache_bits` trials from 10 to 2; flattened color-cache storage; added SSE2 SIMD transform kernels.
- **July–August 2026 (`m0` fast tier + `#70` / `#71`):** Built streaming Select predictor + row-above match seed + `P=24` stalled-walk pruning for `m0` (`-52%` on screenshots); ported `m5`/`m6` predictor-bits search and `#71` histogram clustering parity.
- **December 2026 (`0.5.2`–`0.6.0`):** Single-pass SIMD ARGB conversion, Z-order histogram clustering, SIMD hash-chain & entropy kernels, Phase 1/2 LZ77 distance fix (`#166`), and `O(X ∩ Y)` `PlaneCache`/`HistoEntropyCache` with 64-bit `nz_mask` bitmasks and incremental cluster merge (`m6 q100` **2.22× faster** vs `libwebp 1.6.0`, **1.45× faster** vs `libwebp main` `7dbad401`).

### Lossy Encoder

- **July 2026:** Adopted `CostModel::ZenwebpDefault` perceptual extensions, bit-exact Rust SharpYUV port, fused final pass, one-region `#[arcane]` cost walkers, and `i16` coefficient carriers.
- **December 2026 (`0.5.2`–`0.6.0`):**
  - Built-in `#[attune]` SIMD `VP8RGBToY` across AVX2/NEON/WASM128/scalar (`#170`, replacing `zenyuv`).
  - Open-loop activity-lambda trellis AQ at `m5`/`m6` (`#162`) and proportional perceptual DC/Y2 quant deltas + cleaner edge-preserving loop filter (`#163`, extended to `m0`–`m6` / `m2`–`m6` in `0.6.0`).
  - `0.6.0` `m0`–`m6` overhaul: AVX2 2-block `ftransform2_bins_v3` + hoisted `analyze_image_loop_v3` (`~4.7×` faster histogram pass), register-hoisted `write_tokens` with by-value `flush_regs` and unified `[u8; 2048]` `flat_probas`, `const fn compile_tree` header coding, zero-buffer post-`fast_probe` direct emission at `m0`, `I4WinnerCarry`, hoisted 16-block I16 / 8-block chroma reconstruction, precomputed `nz_mask`, and `store_max_edge_active` / `m2` chroma diffusion fixes — beating `libwebp 1.6.0` `75/75` across all 7 methods (`1.10×–1.43×`) and beating `libwebp main` `7dbad401` across all 7 methods (`1.08×–1.42×`).

### Lossy & Lossless Decoders

- **December 2026 (`0.5.0`–`0.6.0`):** Register-pinned `LocalBitReader` with `lzcnt`/BMI2, 256-bit AVX2 paired-row fancy upsampling + direct 5-format output, branchless 256-bit AVX2 fused loop filter, L2-resident 16-row VP8L strip transforms (`RowProcessor`), cached `#[attune]` SIMD RMW alpha dispatch (`1.47×` faster than `libwebp 1.6.0` and `1.30×` faster than `libwebp main` on `VP8+ALPH`), and direct-to-sink `push_decoder` (`1.5 MB` peak on 2940×1912 lossy VP8).

---

## Profiling Methodology & Architecture

- **Reproducible comparative suite:** `./benchmarks/libwebp-study/run.sh` (interleaved paired timing, independent `libwebp` decode verification, 5 perceptual metrics via `zenpsy-api`: `fast-ssim2`, `butteraugli`, `cvvdp`, `zensim` Profile B + PSNR)
- **Microbenchmarks:** `zenbench` via `benches/vs_libwebp_zenbench.rs`
- **Build rules:** `#![forbid(unsafe_code)]`, runtime SIMD dispatch via `archmage` (`#[attune]` / `#[arcane]` / `#[rite]`), default compiler target (no `-C target-cpu=native`)
