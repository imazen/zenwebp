# VP8 Lossy Decoder Optimization, 2026-12-02

Baseline codec: `5343145a` (`zenwebp 0.5.0`, stacked atop the VP8L lossless optimization commit).
Peer: C `libwebp v1.6.0` (SSE2/SSE4.1 VP8 DSP, AVX2 VP8L DSP).
Toolchain: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, default features, no `-C target-cpu=native`.
Host: AMD Ryzen 9 5900XT (Zen 3, AVX2+FMA+BMI2).

This changes private decoder implementation only (`#![forbid(unsafe_code)]`,
`#![no_std] + alloc`). Public API, dependencies, and golden decode hashes are
unchanged. Every benchmarked decode is verified byte-for-byte identical to C
`libwebp v1.6.0` (0-bit tolerance) across `RGB`, `RGBA`, `BGR`, `BGRA`, `ARGB`,
and all SIMD dispatch tiers (`for_each_token_permutation`).

## Root Causes & Changes

1. **Zero-copy direct decode & allocation elimination (`api.rs`, `extended.rs`, `vp8v2/mod.rs`, `vp8v2/header.rs`, `vp8v2/context.rs`, `bit_reader.rs`):**
   - `DecodeRequest::decode_{rgb,rgba}_into`, `oneshot::decode_{rgb,rgba,bgr,bgra,argb}{,_into}`,
     and `WebPDecoder::read_image_ctl` / `decode_native_internal` previously bounced
     static VP8 frames through full-frame intermediate `Vec<u8>` buffers + separate
     swizzle passes, allocated 464 KB of unused `FILTER_PADDING_{Y,UV}` ring buffer
     padding, and copied VP8 token partition slices into owned buffers.
   - Static VP8 decodes now parse borrowed partition slices (`VP8SliceBitReader<'a>`,
     `VP8BorrowedPartitions<'a>`) and write directly into the caller's strided
     buffer (`decode_to_slice_with_stop` / `OutputFormat`), with in-place strided
     alpha application (`apply_alpha_to_strided_output`) and `FILTER_PADDING_{Y,UV} = 0`.
   - Page faults on 12 MP `RGBA` decode dropped **19.3x** (`685,975 -> 35,577`),
     matching C `libwebp v1.6.0` (`35,664`).

2. **V3 register-pinned bool/coefficient decoder & compact `i16` transform path (`bit_reader.rs`, `vp8v2/coefficients.rs`, `vp8v2/predict_fused.rs`, `vp8v2/pipeline.rs`, `common/transform.rs`, `common/prediction.rs`):**
   - Replaced branchy loop normalization in `VP8SliceBitReader` / `LocalBitReader`
     with single-branch split-normalize (`((r | 1).leading_zeros() as i32) - 24`
     lowering to `lzcnt` + BMI2 `shlx`/`shrx`), branchless `get_bit_val`, and
     by-value cold tail reload (`load_tail_slow`) so `LocalBitReader` is fully
     SROA'd into CPU registers with zero stack spills in the coefficient loop.
   - Narrowed macroblock residual storage from `i32` to `[i16; MB_COEFF_SIZE]`
     with 2-bit non-zero codes (`0=skip, 1=DC, 2=AC3, 3=full`) in `nz_y: u32` /
     `nz_uv: u16`, added `#[attune(v3, inline(never))] read_coefficients_v3`,
     trimmed ~1,000 lines of dead pipeline code, hoisted `ActivePartitionReader`
     across each MB row under a single `#[arcane] process_mb_row_v3` entry, and
     added 2-block parallel SSE2 IDCT (`idct_add_residue_i16_two_sse2_inner`),
     AC3 fast-path IDCT, and `#[inline(always)]` intra prediction helpers.

3. **AVX2 256-bit paired-row fancy upsampling & direct 5-format YUV output (`vp8v2/yuv_exact.rs`):**
   - Added single-`#[arcane]`-per-row AVX2 YUV420 conversion (`convert_cache_rows_v3`
     and `yuv420_to_slice_v3`) sharing one paired fancy chroma upsample across
     adjacent `(odd, even)` luma rows (128 output pixels/iter), 256-bit YUV->RGB
     math (`yuv_to_rgb_16_avx2`), 9-`vpshufb` 3-channel RGB/BGR stores, and
     256-bit 4-channel RGBA/BGRA/ARGB stores with zero post-pass swizzling.
   - Kept `yuv_fused.rs` untouched for compact Wasm128 codegen.

4. **Branchless AVX2/SSE2 fused loop filter (`loop_filter.rs`):**
   - Upgraded `do_filter6_16` to 256-bit AVX2 (`vpmovsxbw` + saturating 8-bit
     `adds_epi8`/`subs_epi8`), replaced `do_filter4_16` shifts with exact 8-bit
     operations and `avg_epu8`, simplified `high_edge_variance_16` via
     `_mm_max_epu8`, fused MB-edge + inner subblock register handoff
     (`normal_{h,v}_filter{16,_uv}_mb_and_inner`), removed mispredicting
     `_mm_testz_si128` early-outs, and const-specialized inner loop offsets to
     eliminate stack-frame spills.

## 12 MP Witness Results (`zenbench`, 12 interleaved rounds)

Four 4000x3000 lossy WebP witnesses encoded with `cwebp 1.6.0` (`-q 75` / `-q 85`).
Measured with default `zenbench` resource gating enabled (`zenbench::run`,
`unreliable=false`, `cpu_load = 0.0%`, `~42 GiB` available RAM, `50-62 C` CPU
temp, exclusive host benchmark lock). Non-zero noisy counts were advisory
background-daemon ticks (`HeavyProcesses`) at `0.0%` CPU load.

### RGBA8 into caller buffer (`decode_rgba_into` vs `WebPDecodeRGBAInto`)

| Witness | Baseline `zenwebp` | New `zenwebp` | C `libwebp 1.6.0` | vs Baseline | vs C `libwebp` | Noisy |
|---|---:|---:|---:|---:|---:|---:|
| `photo-4000-q75` (663 KB) | 122.77 ms | **47.13 ±0.22 ms** | 52.95 ±0.15 ms | **2.60x** (-61.6%) | **-11.0%** | 0/12 |
| `photo-4000-q85` (1.0 MB) | 138.61 ms | **59.80 ±0.09 ms** | 67.92 ±0.08 ms | **2.32x** (-56.9%) | **-11.9%** | 1/12 |
| `screen-4000-q75` (494 KB) | 106.89 ms | **35.16 ±0.40 ms** | 39.14 ±0.07 ms | **3.04x** (-67.1%) | **-10.2%** | 0/12 |
| `map-4000-q75` (1.1 MB) | 136.93 ms | **58.00 ±0.14 ms** | 66.88 ±0.14 ms | **2.36x** (-57.6%) | **-13.3%** | 1/12 |

### RGB8 into caller buffer (`decode_rgb_into` vs `WebPDecodeRGBInto`)

| Witness | Baseline `zenwebp` | New `zenwebp` | C `libwebp 1.6.0` | vs Baseline | vs C `libwebp` | Noisy |
|---|---:|---:|---:|---:|---:|---:|
| `photo-4000-q75` | 100.07 ms | **47.36 ±0.20 ms** | 53.21 ±0.22 ms | **2.11x** (-52.7%) | **-11.0%** | 2/12 |
| `photo-4000-q85` | 114.58 ms | **59.45 ±0.21 ms** | 68.20 ±0.13 ms | **1.93x** (-48.1%) | **-12.8%** | 0/12 |
| `screen-4000-q75` | 83.18 ms | **34.54 ±0.24 ms** | 39.80 ±0.13 ms | **2.41x** (-58.5%) | **-13.2%** | 3/12 |
| `map-4000-q75` | 113.97 ms | **57.97 ±0.19 ms** | 67.40 ±0.14 ms | **1.97x** (-49.1%) | **-14.0%** | 1/12 |

### BGRA8 into caller buffer & Allocating APIs (`bgra-into`, `decode_rgba`, `decode_rgb`)

| Witness | `bgra-into` (`zen` / `lib`, delta) | `decode_rgba` (`zen` / `lib`, delta) | `decode_rgb` (`zen` / `lib`, delta) |
|---|---:|---:|---:|
| `photo-4000-q75` | **47.47** / 53.01 ms (**-10.4%**) | **67.06** / 71.94 ms (**-6.8%**) | **61.28** / 67.63 ms (**-9.4%**) |
| `photo-4000-q85` | **60.81** / 67.96 ms (**-10.5%**) | **78.71** / 87.75 ms (**-10.3%**) | **73.98** / 82.69 ms (**-10.5%**) |
| `screen-4000-q75` | **35.35** / 39.43 ms (**-10.4%**) | **54.53** / 58.93 ms (**-7.5%**) | **48.63** / 53.46 ms (**-9.0%**) |
| `map-4000-q75` | **57.80** / 66.59 ms (**-13.2%**) | **77.20** / 86.26 ms (**-10.5%**) | **71.87** / 81.85 ms (**-12.2%**) |

Suite noisy rounds (`unreliable=false` for all): `bgra-into` 3/48 (`2,0,0,1`), `rgba` 6/48 (`3,0,0,3`), `rgb` 12/48 (`4,1,6,1`).

### Hardware Counters (`perf stat`, `photo-4000-q75` `rgba-into`, 20 timed + 1 warmup)

| Metric | Baseline `zenwebp` | New `zenwebp` | C `libwebp 1.6.0` | New vs Baseline | New vs C `libwebp` |
|---|---:|---:|---:|---:|---:|
| Cycles | 14.11B | **5.62B** | 6.23B | **-60.2%** | **-9.8%** |
| Instructions | 19.31B | **13.41B** | 14.48B | **-30.5%** | **-7.4%** |
| Branch misses | 162.62M | **65.88M** | 68.23M | **-59.5%** | **-3.4%** |
| L1d load misses | 303.70M | **76.93M** | 99.73M | **-74.7%** | **-22.9%** |
| Page faults | 685,975 | **35,577** | 35,664 | **-94.8%** | **-0.2%** |

## Committed Gallery Fixtures (`zenbench`, 16 interleaved rounds)

### `tests/images/gallery1/{1..5}.webp` (opaque VP8, `decode_rgba` & `decode_rgb`)

| Fixture | Baseline `rgba` | New `rgba` | C `libwebp` `rgba` | vs `libwebp` (`rgba`) | New `rgb` / `libwebp` (delta) |
|---|---:|---:|---:|---:|---:|
| `gallery-1` (550x368) | 1.773 ms | **1.327 ±0.007 ms** | 1.561 ±0.006 ms | **-15.0%** | **1.370** / 1.610 ms (**-14.9%**) |
| `gallery-2` (550x404) | 3.105 ms | **2.367 ±0.007 ms** | 2.815 ±0.008 ms | **-15.9%** | **2.442** / 2.886 ms (**-15.4%**) |
| `gallery-3` (1280x720) | 10.887 ms | **8.275 ±0.026 ms** | 9.936 ±0.070 ms | **-16.7%** | **8.223** / 9.899 ms (**-16.9%**) |
| `gallery-4` (1024x772) | 9.581 ms | **7.137 ±0.014 ms** | 8.368 ±0.023 ms | **-14.7%** | **7.155** / 8.408 ms (**-14.9%**) |
| `gallery-5` (1024x752) | 5.463 ms | **4.172 ±0.024 ms** | 4.803 ±0.016 ms | **-13.1%** | **4.146** / 4.808 ms (**-13.8%**) |

### `tests/images/gallery2/{1..5}_webp_a.webp` (VP8 + lossless `ALPH`, `decode_rgba_into`)

| Fixture | Baseline `zenwebp` | New `zenwebp` | C `libwebp 1.6.0` | vs Baseline | vs C `libwebp` |
|---|---:|---:|---:|---:|---:|
| `gallery-a-1` (400x301) | 1.128 ms | **0.771 ±0.005 ms** | 1.116 ±0.009 ms | **1.46x** (-31.6%) | **-30.9%** |
| `gallery-a-2` (386x395) | 1.125 ms | **0.760 ±0.006 ms** | 1.154 ±0.006 ms | **1.48x** (-32.4%) | **-34.1%** |
| `gallery-a-3` (800x600) | 3.274 ms | **2.269 ±0.016 ms** | 3.298 ±0.015 ms | **1.44x** (-30.7%) | **-31.2%** |
| `gallery-a-4` (421x163) | 0.828 ms | **0.588 ±0.004 ms** | 0.842 ±0.007 ms | **1.41x** (-29.0%) | **-30.2%** |
| `gallery-a-5` (300x300) | 2.216 ms | **1.670 ±0.004 ms** | 2.166 ±0.007 ms | **1.33x** (-24.6%) | **-22.9%** |

*(Gallery suites run in <200 ms per group and inherit `zenbench`'s cached `HeavyProcesses` tick at 0.0% CPU load; `unreliable=false` across all groups, MAD `<= 0.03 ms`, independently re-verified across two back-to-back gated runs within <1%.)*

## VP8L Lossless Regression Check (12 MP RGB8, 8 rounds)

| Witness | `zenwebp` | C `libwebp 1.6.0` | vs C `libwebp` | Noisy |
|---|---:|---:|---:|---:|
| `indexed-4000` | **37.30 ±0.29 ms** | 42.93 ±0.38 ms | **-13.1%** | 2/8 |
| `screen-4000` | **47.58 ±0.48 ms** | 59.20 ±0.22 ms | **-19.6%** | 2/8 |
| `map-4000` | **85.25 ±0.55 ms** | 116.29 ±1.67 ms | **-26.7%** | 0/8 |
| `photo-4000` | **92.84 ±0.54 ms** | 124.90 ±0.55 ms | **-25.7%** | 1/8 |

## Verification & Wasm Size

- `cargo fmt --check -p zenwebp` & `just clippy` (all 18 stable features, `-D warnings`): clean (0 warnings).
- `cargo test --release --lib --tests --features testable_dispatch` + `cargo test --release --doc`: **869 passed, 0 failed** (including `golden_codec`, `simd_tier_parity` with `avx512`, `libwebp_decode_parity`, `vs_libwebp_matrix`, `dither`, `decode_limits_enforced`, `how_far_pulse`, `whereat_lossless_origins`, `animation_decode_contract`, `fuzz_regression`).
- Cross-arch `cargo check` for `aarch64-unknown-linux-gnu` (`default` + `no_std`), `i686-unknown-linux-gnu` (`default` + `no_std`), `arm-unknown-linux-gnueabi` (`no_std`): all clean.
- `wasm32-wasip1` lib tests under `wasmtime`: **322/322 pass** (`+simd128`), **316/316 pass** (`-simd128`).
- Linked `decode_parity_dump.wasm` (`+simd128`): **491,793** code bytes (+7,213 B / +1.49% vs 484,580 baseline), **609,807** stripped bytes, **209,565** stripped gzip bytes.
