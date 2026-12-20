# zenwebp Performance Analysis

Principled comparison against CMake Release **`libwebp 1.6.0`** (`main`
commit `8d94efe`, built with `cmake -DCMAKE_BUILD_TYPE=Release` for full
SSE2 + SSE4.1 + AVX2 runtime dispatch). All benchmarks use **shipped runtime
SIMD dispatch** (no `-C target-cpu=native`), single-threaded on both sides
(`thread_level = 0`), with 0-bit pixel-exact verification on all decode and
lossless roundtrip checks.

- **Last updated:** `2026-12-20` (`zenwebp 0.5.2`, lossless `547a4a6c` / lossy `e312da0d`, `rustc 1.100.1`, `gcc 15.2.0`, AMD Ryzen 9 9950X3D).
- **Full 75-image study & 1-command reproduction:**
  - Report: [`benchmarks/vs_libwebp_2026-12-20.md`](../benchmarks/vs_libwebp_2026-12-20.md)
  - Reproducible harness: `./benchmarks/libwebp-study/run.sh` (auto-fetches `imazen/codec-corpus` v1.1.0 and builds upstream `libwebp 1.6.0`)
- **Historical snapshots & focused deep dives:**
  - Previous 14-image/62-image snapshot (2026-12-10, vs `libwebp-sys 0.14.5`): [`benchmarks/vs_libwebp_2026-12-10.md`](../benchmarks/vs_libwebp_2026-12-10.md)
  - VP8 lossy decoder overhaul (2026-12-02, PR `#125`): [`benchmarks/lossy_decode_2026-12-02.md`](../benchmarks/lossy_decode_2026-12-02.md)
  - VP8L lossless decoder overhaul (2026-12-02, PR `#125`): [`benchmarks/lossless_decode_2026-12-02.md`](../benchmarks/lossless_decode_2026-12-02.md)
  - Zeroed allocation audit (2026-11-05): [`benchmarks/zeroed_alloc_2026-11-05.md`](../benchmarks/zeroed_alloc_2026-11-05.md)
  - Lossy encoder speed parity & RD tuning (2026-07-16): [`benchmarks/speed_parity_2026-07-16.md`](../benchmarks/speed_parity_2026-07-16.md), [`benchmarks/rd_round3_2026-07-16.md`](../benchmarks/rd_round3_2026-07-16.md)
  - Lossless `m0` fast tier & `#71` clustering parity (2026-07/08): [`benchmarks/lossless_fast_tier_2026-07-14.md`](../benchmarks/lossless_fast_tier_2026-07-14.md), [`benchmarks/issue71_probe_2026-08-28.md`](../benchmarks/issue71_probe_2026-08-28.md)

---

## Results Summary (`2026-12-20`, 75 Public Images / 78.1 MPix)

Corpus: 41 `CID22` validation photos + 12 `CLIC2025` 2K final-test photos + 12
`gb82` photos + 10 `gb82-sc` 1K–4K screenshots (`imazen/codec-corpus` v1.1.0).

### Decode Speed (0 Pixel Diffs Across All 300 Lossy + Lossless Streams)

| Decode Pipeline | `zenwebp` | `libwebp 1.6.0` | Speedup | Faster Images |
|---|---:|---:|---:|---:|
| **Lossy (VP8) RGBA into** (`libwebp`-enc) | **262.0 ms (298.0 MP/s)** | 271.3 ms (287.8 MP/s) | **1.04×** | 68/75 (91%) |
| **Lossy (VP8) RGB into** (`libwebp`-enc) | **262.6 ms (297.3 MP/s)** | 273.6 ms (285.4 MP/s) | **1.04×** | 69/75 (92%) |
| **Lossy (VP8) RGB into** (`zenwebp`-enc) | **255.1 ms (306.0 MP/s)** | 266.8 ms (292.6 MP/s) | **1.05×** | 70/75 (93%) |
| **Lossless (VP8L) RGBA into** (`libwebp`-enc) | **374.0 ms (208.8 MP/s)** | 394.5 ms (197.9 MP/s) | **1.05×** | 63/75 (84%) |
| **Lossless (VP8L) RGB into** (`libwebp`-enc) | **372.4 ms (209.7 MP/s)** | 392.0 ms (199.2 MP/s) | **1.05×** | 64/75 (85%) |
| **Lossless (VP8L) RGBA alloc** (`libwebp`-enc) | **377.2 ms (207.0 MP/s)** | 393.7 ms (198.3 MP/s) | **1.04×** | 60/75 (80%) |

### Lossy (VP8) Encode Speed & Multi-Metric BD-Rate (`q ∈ {15..92}`)

Negative BD-rate = `zenwebp` produces smaller files at identical perceptual quality.

| Method | Encode Speed (`q=75`) | SSIM2 | BA3 | BAmax | CVVDP | ZenB | **Mean5** | Win5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m0` | 0.56× (full analysis) | -8.60% | -12.62% | -11.22% | -9.91% | -9.39% | **-10.35%** | 72/75 |
| `m2` | 0.99× (`61.3 MP/s`) | — | — | — | — | — | — | — |
| **`m4` (default)** | **1.03×** (`31.1 MP/s`) | **-4.87%** | **-2.33%** | **-3.08%** | **-3.31%** | **-4.30%** | **-3.58%** | **72/75** |
| **`m5`** | **1.05×** (`27.9 MP/s`) | **-5.23%** | **-3.33%** | **-3.66%** | **-4.49%** | **-5.27%** | **-4.40%** | **75/75** |
| **`m6` (best)** | **1.05×** (`14.8 MP/s`) | **-4.49%** | **-1.92%** | **-2.98%** | **-3.51%** | **-3.87%** | **-3.35%** | **69/75** |
| **`zen m5 vs lib m6`** | **1.97× faster** | **-2.79%** | **-0.22%** | **-1.44%** | **-2.03%** | **-2.12%** | **-1.72%** | **60/75** |

At `q = 70`: `m4` is `-0.07%` smaller with `+1.58` SSIM2 / `+1.58` ZenB; `m5` is
**`-2.08%` smaller** with `+1.12` SSIM2 / `+1.32` ZenB; `m6` is **`-1.54%` smaller**
with `+1.28` SSIM2 / `+1.30` ZenB.

### Lossless (VP8L) Encode Speed & Size (100% Pixel-Exact via `libwebp` Decode)

| Method / Q | `zenwebp` | `libwebp 1.6.0` | Speedup (geomean) | Size Delta |
|---|---:|---:|---:|---:|
| **`m0 q75`** | **3.17 s** | 3.70 s | **1.17× (1.11×)** | **-4.86%** (`-52.22%` screens) |
| **`m4 q75` (default)** | **11.19 s** | 14.44 s | **1.29× (1.32×)** | **+0.00%** (`+2,256 B` of `49.7 MB`) |
| **`m6 q75`** | **15.26 s** | 25.63 s | **1.68× (1.82×)** | **-0.16%** (`-0.80%` screens) |
| **`m6 q100`** | 169.97 s | 167.72 s | 0.99× (**1.08×**) | **+0.00%** |

See [`benchmarks/vs_libwebp_2026-12-20.md`](../benchmarks/vs_libwebp_2026-12-20.md)
for full per-category tables, PSNR deltas, and caveats.

---

## Optimization History

### Lossless Encoder

- **March 2026 (28x slower, +50–100% larger → near parity):** Wired the full VP8L pipeline (`encode_vp8l`) to the public API; replaced `libm::log2` in `fast_slog2` with `kSLog2Table`/`kLog2Table` lookup tables (`59.3B -> 42.6B` instructions); cut `cache_bits` trials from 10 to 2 (`42.6B -> 11.3B`); fixed entropy-bin merge threshold and priority-queue greedy combining; flattened color-cache storage; added SSE2 SIMD transform kernels.
- **July 2026 (`m0` fast tier + `#70` `m5`/`m6` ladder):** Built true low-effort `m0` with dedicated streaming Select predictor, row-above match seed, fixed-bits color-cache trial, and `P=24` stalled-walk pruning (beats `libwebp m0` by `-38%` to `-52%` bytes on screenshots). Ported predictor transform-bits search and independent `do_no_cache` dual-refs at `m5`/`m6` (`#70`).
- **August 2026 (`#71` histogram clustering parity):** Ported libwebp's `try_combine` failure gate, stochastic threshold tightening, quartile `GetBinIdForEntropy`, and compact-array position walk (`1.0016x -> 1.0001x`).
- **December 2026 (PR `#140`, `#151`–`#161`, `#166`):** Single-pass SIMD ARGB conversion, zero-intermediate bandwise `RowEncoder`, ported libwebp's fast-encode optimizations (Z-order histogram clustering, SIMD hash-chain & entropy kernels, fast backward-reference passes), taking lossless encode from `1.2–2.1x slower` to **`1.17–1.68x faster` than `libwebp 1.6.0`**. PR `#166` fixed Phase 1/2 LZ77 evaluation to use raw 1D distances and preserved `box_chain` for `TraceBackwards`, closing `m4 q75` size delta from `+0.15%` (`+1.78%` screenshots) to **`+0.005%` (`+0.13%` screenshots)** and improving `m6 q75` to **`-0.16%` (`-0.80%` screenshots)**.

*What was tried and didn't help:* `#[autoversion]` on inner entropy (I-cache bloat), scalar bitmask zero-skip, histogram type reordering, flat hash-chain iteration caps at `m0` (`+75%` on smooth gradients vs `P=24` stall pruning).

### Lossy Encoder

- **July 2026 (RD Pareto rounds 1–3 + speed-parity sessions 1–2):**
  - Adopted `CostModel::ZenwebpDefault` perceptual extensions (enhanced CSF + SATD masking blend, `max_i4_header_bits`, `uvdiff_rd` at `m3–m6`, final-trellis skip alignment at `m5–m6`, `LibwebpExact` chroma at `m1+`, mid-row `level_costs` refresh at `m3–m4`), plus bit-exact Rust SharpYUV port (`src/encoder/sharpyuv.rs`).
  - Fused final pass, hoisted MB borders, one-region `#[arcane]` cost walkers, I4/I16/UV winner carry, and full end-to-end `i16` coefficient carriers.
- **December 2026 (PR `#140`, `#151`–`#163`):**
  - Direct planar YUV420/YUVA420 encoding (`EncodeRequest::lossy_planar`) and L2-hot 16-row bandwise `RowEncoder`.
  - AVX2/SSE4.1 fast-path lossy encoder kernels taking default `m4`–`m6` from `1.12–1.43x slower` to **`1.03–1.05x faster` than upstream `libwebp 1.6.0`**.
  - PR `#162`: 1-pass open-loop activity-lambda trellis AQ at `m5`/`m6` reusing `compute_masking_stats` (`mb_alphas`, `mb_masking`, `min_block_activity`).
  - PR `#163`: Proportional finer luma DC/Y2 quantization deltas, disabled legacy high-frequency sharpening, and cleaner edge-preserving loop filter at `m4+` — expanding perceptual BD-rate savings to **`-3.58%` (`m4`), `-4.40%` (`m5`, 75/75 wins), and `-3.35%` (`m6`)**.

### Lossy Decoder

- **March 2026 (`1.3–1.8x` → `1.14–2.22x`):** Zero-block IDCT skip bitmap, DC-only WHT fast path, branchless `get_signed`/dequant, `#[rite]` loop filters under one `#[arcane]` row entry, inline bit-reader fields, and `#[inline(never)]` coefficient parsing.
- **December 2026 (PR `#125` + PR `#140` — `1.14–2.22x` slower → `1.03–1.05x` FASTER than upstream CMake Release `libwebp 1.6.0`):**
  - Borrowed token partition slices (`VP8BorrowedPartitions<'a>`), direct strided caller-buffer output with `FILTER_PADDING = 0`, in-place strided alpha application.
  - Register-pinned `LocalBitReader` with single-branch `lzcnt` + BMI2 `shlx`/`shrx`, `[i16; MB_COEFF_SIZE]` residuals with 2-bit non-zero codes, 2-block parallel SSE2 IDCT, AC3 fast-path IDCT.
  - 256-bit AVX2 paired-row fancy upsampling + direct 5-format RGB/RGBA/BGR/BGRA/ARGB emission, branchless 256-bit AVX2 fused MB-edge + inner loop filter, and direct-to-sink `push_decoder`.

### Lossless Decoder

- **March 2026 (`~2.5x` → `1.23–1.31x`):** Packed 6-bit literal tables, trivial-code/literal fast paths, direct `u32` `ColorCache`, infallible `BitReader::fill()`, and SSE2 inverse transforms.
- **December 2026 (PR `#125` + PR `#140` — `1.23–1.31x` slower → `1.05–1.07x` FASTER than upstream CMake Release `libwebp 1.6.0`):**
  - Packed `u32` ARGB with L2-resident 16-row strip inverse transforms (`RowProcessor`) emitting directly into caller output (`garb` single-pass conversion).
  - 256-bit AVX2 `SubtractGreen`, `ColorTransform`, and fused out-of-place `Predictor` kernels, plus 128-bit SSE2/NEON/Wasm128 strip kernels.
  - Fixed 9-bit `PrimaryTable = [u16; 512]`, BMI2-specialized opaque-RGB tile loop, horizontal tile coalescing, inline short LZ77 copies, and direct-to-sink VP8L `push_decoder`.

---

## Profiling Methodology & Architecture

- **Reproducible comparative suite:** `./benchmarks/libwebp-study/run.sh` (interleaved paired timing, independent `libwebp` decode verification, 5 perceptual metrics via `zenpsy-api`: `fast-ssim2`, `butteraugli`, `cvvdp`, `zensim` Profile B + PSNR)
- **Microbenchmarks:** `zenbench` via `benches/vs_libwebp_zenbench.rs`
- **Instruction / cache / alloc profiling:** `perf stat`, `valgrind --tool=callgrind` / `cachegrind`, `heaptrack`
- **Build rules:** `#![forbid(unsafe_code)]`, runtime SIMD dispatch via `archmage` (`#[attune]` / `#[arcane]` / `#[rite]`), default compiler target (no `-C target-cpu=native`)
