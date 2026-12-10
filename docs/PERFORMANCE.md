# zenwebp Performance Analysis

Performance comparison against C `libwebp 1.6.0` (via `webpx 0.4.1`,
`libwebp-sys 0.14.5`). All benchmarks use **shipped runtime SIMD dispatch**
(no `-C target-cpu=native`), single-threaded on both sides, with 0-bit
pixel-exact verification on all decode and lossless roundtrip checks.

- **Last updated:** `2026-12-10` (`zenwebp 0.5.0`, commit `248c3a24`, `rustc 1.100.1`, AMD Ryzen 9 5900XT Zen 3).
- **Full data & reproduction:** [`benchmarks/vs_libwebp_2026-12-10.md`](../benchmarks/vs_libwebp_2026-12-10.md)
- **Focused deep dives:**
  - VP8 lossy decoder overhaul (2026-12-02, PR `#125`): [`benchmarks/lossy_decode_2026-12-02.md`](../benchmarks/lossy_decode_2026-12-02.md)
  - VP8L lossless decoder overhaul (2026-12-02, PR `#125`): [`benchmarks/lossless_decode_2026-12-02.md`](../benchmarks/lossless_decode_2026-12-02.md)
  - Zeroed allocation audit (2026-11-05): [`benchmarks/zeroed_alloc_2026-11-05.md`](../benchmarks/zeroed_alloc_2026-11-05.md)
  - Lossy encoder speed parity & RD tuning (2026-07-16): [`benchmarks/speed_parity_2026-07-16.md`](../benchmarks/speed_parity_2026-07-16.md), [`benchmarks/rd_round3_2026-07-16.md`](../benchmarks/rd_round3_2026-07-16.md)
  - Lossless `m0` fast tier & `#71` clustering parity (2026-07/08): [`benchmarks/lossless_fast_tier_2026-07-14.md`](../benchmarks/lossless_fast_tier_2026-07-14.md), [`benchmarks/issue71_probe_2026-08-28.md`](../benchmarks/issue71_probe_2026-08-28.md)

---

## Results Summary (`2026-12-10`, `zenwebp 0.5.0` vs C `libwebp 1.6.0`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/decode_speed_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/decode_speed_light.svg">
  <img alt="Single-threaded decode throughput comparing zenwebp 0.5.0 against C libwebp 1.6.0 across 14 lossy and 6 lossless images" src="../benchmarks/charts/decode_speed_light.svg">
</picture>

### Lossy Decode (14-image corpus, Q75 m4, `decode_rgba_into` vs `WebPDecodeRGBAInto`)

Both decoders consume identical `libwebp`-encoded WebP bytes into a
pre-allocated `RGBA8` caller buffer (0-bit identical on 14/14 images).
**zenwebp beats C `libwebp 1.6.0` on all 14 images (`6.4–15.2%` faster).**

**Screenshots (UI, text, sharp edges):**

| Image | `zenwebp` | `libwebp` C | `zen/lib` | Delta |
|---|---:|---:|---:|---:|
| `sc_4k_wiki` 3508×2480 | **245 MPix/s** (35.5 ms) | 223 MPix/s (39.1 ms) | **0.91x** | **-9.1%** |
| `sc_3k_imac` 2940×1912 | **287 MPix/s** (19.6 ms) | 245 MPix/s (22.9 ms) | **0.85x** | **-14.6%** |
| `sc_2k_wiki` 2560×1664 | **522 MPix/s** (8.2 ms) | 462 MPix/s (9.2 ms) | **0.89x** | **-11.4%** |
| `sc_2k_ui` 1920×1920 | **593 MPix/s** (6.2 ms) | 527 MPix/s (7.0 ms) | **0.89x** | **-11.1%** |
| `sc_1k_term` 1646×1062 | **357 MPix/s** (4.9 ms) | 308 MPix/s (5.7 ms) | **0.86x** | **-13.6%** |

**Photos (CLIC2025 2K professional):**

| Image | `zenwebp` | `libwebp` C | `zen/lib` | Delta |
|---|---:|---:|---:|---:|
| `ph_2k_sq` 2048×2048 | **262 MPix/s** (16.0 ms) | 226 MPix/s (18.5 ms) | **0.87x** | **-13.5%** |
| `ph_2k_43` 2048×1536 | **64 MPix/s** (49.4 ms) | 54 MPix/s (58.3 ms) | **0.85x** | **-15.2%** |
| `ph_2k_32` 2048×1360 | **199 MPix/s** (14.0 ms) | 177 MPix/s (15.8 ms) | **0.89x** | **-11.4%** |
| `ph_2k_uw` 2048×976 | **122 MPix/s** (16.4 ms) | 106 MPix/s (18.9 ms) | **0.86x** | **-13.6%** |
| `ph_2k_pt` 1360×2048 | **284 MPix/s** (9.8 ms) | 250 MPix/s (11.1 ms) | **0.88x** | **-11.9%** |

**Small photos (512–576px):**

| Image | `zenwebp` | `libwebp` C | `zen/lib` | Delta |
|---|---:|---:|---:|---:|
| `ph_576_baby` | **272 MPix/s** (1.22 ms) | 250 MPix/s (1.33 ms) | **0.92x** | **-8.3%** |
| `ph_576_city` | **134 MPix/s** (2.47 ms) | 118 MPix/s (2.82 ms) | **0.88x** | **-12.4%** |
| `ph_576_flowers` | **111 MPix/s** (2.98 ms) | 97 MPix/s (3.41 ms) | **0.87x** | **-12.6%** |
| `ph_512_cid` | **281 MPix/s** (0.93 ms) | 263 MPix/s (1.00 ms) | **0.94x** | **-6.4%** |

---

### Lossless Decode (`decode_rgba_into` vs `WebPDecodeRGBAInto`, 16 interleaved rounds)

Same `libwebp lossless m4` WebP bytes decoded into a pre-allocated `RGBA8`
caller buffer (0-bit identical on 6/6 images). **zenwebp beats C `libwebp 1.6.0`
on all 6 images (`3.6–34.6%` faster).**

| Image | `zenwebp` | `libwebp` C | `zen/lib` | Delta |
|---|---:|---:|---:|---:|
| `ph_512_cid` 512×512 | **110 MPix/s** (2.39 ms) | 106 MPix/s (2.48 ms) | **0.96x** | **-3.6%** |
| `ph_2k_32` 2048×1360 | **123 MPix/s** (22.6 ms) | 81 MPix/s (34.6 ms) | **0.65x** | **-34.6%** |
| `sc_1k_term` 1646×1062 | **1.23 GPix/s** (1.42 ms) | 994 MPix/s (1.76 ms) | **0.81x** | **-19.3%** |
| `sc_2k_wiki` 2560×1664 | **558 MPix/s** (7.63 ms) | 503 MPix/s (8.48 ms) | **0.90x** | **-10.0%** |
| `sc_3k_imac` 2940×1912 | **440 MPix/s** (12.8 ms) | 368 MPix/s (15.3 ms) | **0.84x** | **-16.5%** |
| `sc_4k_wiki` 3508×2480 | **288 MPix/s** (30.2 ms) | 260 MPix/s (33.5 ms) | **0.90x** | **-9.9%** |

---

### Lossy Encode (Speed + Multi-Metric BD-Rate vs C `libwebp 1.6.0`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/lossy_rd_metrics_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/lossy_rd_metrics_light.svg">
  <img alt="Lossy BD-rate bitrate delta vs C libwebp 1.6.0 across fast-ssim2, butteraugli 3-norm, and zensim-a on 56 images" src="../benchmarks/charts/lossy_rd_metrics_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/encode_pareto_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/encode_pareto_light.svg">
  <img alt="Lossy encoder effort frontier comparing relative encode time against SSIMULACRA2 BD-rate across m0 through m6" src="../benchmarks/charts/encode_pareto_light.svg">
</picture>

Speed measured via interleaved `zenbench` at Q75 across 4 images (`512²` photo,
`2048×1360` CLIC2025 photo, `1646×1062` terminal, `2560×1664` wiki).
Compression ratios are piecewise-linear BD-rate (`zenwebp / libwebp`,
**`< 1.000` = smaller at equal perceptual quality**) across `q ∈ {10..95}` on
CID22-512 (41 photos), CLIC2025 2K (5 photos), and `gb82-sc` (10 screenshots):

| Method | Wall (`zen/lib`) | `fast-ssim2` (CID22 / CLIC / sc) | `butteraugli` 3-norm (CID22 / CLIC / sc) | `zensim-a` (CID22 / CLIC / sc) |
|---|---:|---:|---:|---:|
| `m0` | 1.78–1.91x | **0.903 / 0.976 / 0.953** | **0.865 / 0.914 / 0.924** | **0.900 / 0.972 / 0.952** |
| `m2` | **1.03–1.04x** | 1.016 / 1.028 / 1.042 | **0.996 / 0.996** / 1.005 | **1.000** / 1.004 / 1.034 |
| `m4` | **1.12–1.15x** | **0.993 / 0.984 / 0.997** | **0.999 / 1.000 / 0.995** | **0.996 / 0.992 / 0.998** |
| `m5` | **1.11–1.15x** | **0.989 / 0.984 / 0.977** | **0.986 / 0.989 / 0.974** | **0.988 / 0.989 / 0.977** |
| `m6` | 1.32–1.43x | **0.990 / 0.983 / 0.981** | **0.996 / 0.991 / 0.976** | **0.993 / 0.993 / 0.987** |

- `m0` deliberately trades encode time (`~1.8x`) for `-2.4%` to `-13.5%` smaller files (full MB analysis + RD UV selection).
- `m4` (default) and `m5` run within `11–15%` of `libwebp` wall time while delivering smaller files across all three independent metrics (`m5` saves `1.1–2.6%` across metrics, and on screenshots `zenwebp m5` matches `libwebp m6` quality while running faster).
- `m6` beats `libwebp m6` across all three corpora and all four metrics (`fast-ssim2`, `butteraugli` 3-norm & max-norm, `zensim-a`).

---

### Lossless Encode (Speed + 0-Bit Verified Compression, Q75 `exact=true`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../benchmarks/charts/lossless_encode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../benchmarks/charts/lossless_encode_light.svg">
  <img alt="Lossless VP8L output size delta and relative encode time vs C libwebp 1.6.0 across 62 images" src="../benchmarks/charts/lossless_encode_light.svg">
</picture>

Compression measured across 62 images (41 CID22-512, 5 CLIC2025 2K, 10 `gb82-sc`,
6 Web/Wikimedia RGBA; every output verified 0-bit pixel-exact through both
`zenwebp` and `libwebp` decoders). Speed measured via interleaved `zenbench` on
`ph_512_cid`, `sc_1k_term`, and `sc_2k_wiki`:

| Method | Wall (`ph_512` / `sc_1k` / `sc_2k`) | Size: photos (CID22 / CLIC) | Size: screens (`gb82-sc` / Web RGBA) |
|---|---:|---:|---:|
| `m0` | **0.83x** / 1.24x / 1.24x | **0.984 / 0.978** | **0.482 (-52%) / 0.622 (-38%)** |
| `m2` | 1.32x / 1.24x / 2.14x | 1.000 / **1.000** | 1.019 / 1.000 |
| `m4` | 1.27x / 1.22x / 1.84x | 1.000 / **1.000** | 1.017 / 1.000 |
| `m5` | 1.20x / 1.32x / 1.27x | 1.000 / 1.000 | 1.001 / **1.000** |
| `m6` | 1.25x / 1.72x / 1.35x | **0.998 / 0.973** | **0.998 / 1.000** |

---

## Optimization History

### Lossless Encoder

- **March 2026 (28x slower, +50–100% larger → near parity):** Wired the full VP8L pipeline (`encode_vp8l`) to the public API; replaced `libm::log2` in `fast_slog2` with `kSLog2Table`/`kLog2Table` lookup tables (`59.3B -> 42.6B` instructions); cut `cache_bits` trials from 10 to 2 (`42.6B -> 11.3B`); fixed entropy-bin merge threshold and priority-queue greedy combining; flattened color-cache storage; added SSE2 SIMD transform kernels.
- **July 2026 (`m0` fast tier + `#70` `m5`/`m6` ladder):** Built true low-effort `m0` with dedicated streaming Select predictor, row-above match seed, fixed-bits color-cache trial, and `P=24` stalled-walk pruning (beats `libwebp m0` by `-38%` to `-52%` bytes on screenshots and `17%` faster on 512² photos). Ported predictor transform-bits search and independent `do_no_cache` dual-refs at `m5`/`m6` (`#70`), closing the `m5`/`m6` compression gap (`1.008 -> 1.000x`, removing the old accidental `2.6x` speed artifact from skipped work).
- **August 2026 (`#71` histogram clustering parity):** Ported libwebp's `try_combine` failure gate, stochastic threshold tightening, quartile `GetBinIdForEntropy`, and compact-array position walk — verified decision-for-decision against instrumented `libwebp` (`1.0016x -> 1.0001x` on the 11-file `m4`/`m5` set).
- **December 2026 (PR `#140`):** Single-pass SIMD ARGB conversion for `Rgb8`/`Rgba8`/`Bgra8` inputs and zero-intermediate bandwise `RowEncoder`.

*What was tried and didn't help:* `#[autoversion]` on inner entropy (I-cache bloat), scalar bitmask zero-skip, histogram type reordering, flat hash-chain iteration caps at `m0` (`+75%` on smooth gradients vs `P=24` stall pruning).

### Lossy Encoder

- **July 2026 (RD Pareto rounds 1–3 + speed-parity sessions 1–2):**
  - Adopted `CostModel::ZenwebpDefault` perceptual extensions (enhanced CSF + SATD masking blend, `max_i4_header_bits`, `uvdiff_rd` at `m3–m6`, final-trellis skip alignment at `m5–m6`, `LibwebpExact` chroma at `m1+`, mid-row `level_costs` refresh at `m3–m4`), plus bit-exact Rust SharpYUV port (`src/encoder/sharpyuv.rs`).
  - Fused final pass, hoisted MB borders, one-region `#[arcane]` cost walkers, I4/I16/UV winner carry, and full end-to-end `i16` coefficient carriers — bringing `m2` from `1.30x` to `1.03–1.04x`, `m4` from `1.35x` to `1.12–1.15x` (and `1.003x` callgrind instruction parity), and `m5` from `1.34x` to `1.11–1.15x` while preserving byte-identical outputs.
- **December 2026 (PR `#140`):** Direct planar YUV420/YUVA420 encoding (`EncodeRequest::lossy_planar`) and L2-hot 16-row bandwise `RowEncoder` (0-bit identical to one-shot across `m0..=m6`).

### Lossy Decoder

- **March 2026 (`1.3–1.8x` → `1.14–2.22x`):** Added zero-block IDCT skip bitmap (`24.5M -> 1.3M` instructions), DC-only WHT fast path, branchless `get_signed`/dequant, `#[rite]` loop filters under one `#[arcane]` row entry, inline bit-reader fields, and `#[inline(never)]` coefficient parsing (BTB fix matching libwebp mispredicts).
- **December 2026 (PR `#125` + PR `#140` — `1.14–2.22x` slower → `6.4–15.2%` FASTER than C `libwebp 1.6.0`):**
  - Borrowed token partition slices (`VP8BorrowedPartitions<'a>`), direct strided caller-buffer output with `FILTER_PADDING = 0` (`19.3x` fewer page faults on 12 MP RGBA), in-place strided alpha application.
  - Register-pinned `LocalBitReader` with single-branch `lzcnt` + BMI2 `shlx`/`shrx`, `[i16; MB_COEFF_SIZE]` residuals with 2-bit non-zero codes, 2-block parallel SSE2 IDCT, AC3 fast-path IDCT.
  - 256-bit AVX2 paired-row fancy upsampling + direct 5-format RGB/RGBA/BGR/BGRA/ARGB emission, and branchless 256-bit AVX2 fused MB-edge + inner loop filter.
  - Direct-to-sink `push_decoder` writing straight into caller/sink slabs with zero intermediate strip allocation (`#140`).

### Lossless Decoder

- **March 2026 (`~2.5x` → `1.23–1.31x`):** Packed 6-bit literal tables, trivial-code/literal fast paths, direct `u32` `ColorCache`, infallible `BitReader::fill()`, and SSE2 inverse transforms.
- **December 2026 (PR `#125` + PR `#140` — `1.23–1.31x` slower → `3.6–34.6%` FASTER than C `libwebp 1.6.0`):**
  - Switched internal VP8L pixels to packed `u32` ARGB with L2-resident 16-row strip inverse transforms (`RowProcessor`) emitting directly into caller output (`garb` single-pass conversion, eliminating 3 full-frame buffers / ~132 MB mmap churn on 12 MP).
  - 256-bit AVX2 `SubtractGreen`, `ColorTransform`, and fused out-of-place `Predictor` kernels (incl. 6-cycle Predictor 11 and 4-cycle Predictor 12), plus 128-bit SSE2/NEON/Wasm128 strip kernels.
  - Fixed 9-bit `PrimaryTable = [u16; 512]`, BMI2-specialized opaque-RGB tile loop (1 refill/literal, skipping ALPHA tree), horizontal tile coalescing, inline short LZ77 copies, and direct-to-sink VP8L `push_decoder` (`#140`).

---

## Profiling Methodology & Architecture

- **Timing:** `zenbench 0.1.12` (interleaved A/B rounds with paired statistics) via `benches/vs_libwebp_zenbench.rs`
- **RD quality:** `dev/rd_multimetric.rs` (`fast-ssim2 0.9.1`, `butteraugli 0.9.3`, `zensim-a` Revision-7 Profile A, score-only)
- **Instruction / cache / alloc profiling:** `perf stat`, `valgrind --tool=callgrind` / `cachegrind`, `heaptrack`
- **Build rules:** `#![forbid(unsafe_code)]`, runtime SIMD dispatch via `archmage` (`#[attune]` / `#[arcane]` / `#[rite]`), default compiler target (no `-C target-cpu=native`)
