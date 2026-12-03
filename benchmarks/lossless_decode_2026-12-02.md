# VP8L Lossless Decoder Optimization, 2026-12-02

Baseline codec: `5343145a` (`zenwebp 0.5.0`). Peer: C `libwebp v1.6.0` (AVX2).
Toolchain: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, default features, no
`-C target-cpu=native`. Host: AMD Ryzen 9 5900XT (AVX2), pinned to `taskset -c 0-15`.

This changes private decoder implementation only (`#![forbid(unsafe_code)]`,
`#![no_std] + alloc`). The public API, dependencies, and golden decode hashes
are unchanged. Every benchmarked decode is verified byte-for-byte identical to
C `libwebp v1.6.0` and ground-truth pixels (0-bit tolerance).

## Root Causes & Changes

1. **Direct strip-based VP8L emission & allocation elimination (`api.rs`, `extended.rs`, `lossless.rs`):**
   - `DecodeRequest::decode_rgb_into` / `decode_rgba_into` / `decode_rgba` / `decode_rgb`
     and `oneshot::decode_{bgra,bgr,argb}{,_into}` previously bounced opaque VP8L
     images through up to three full-frame buffers (`48 MB RGBA -> 36 MB RGB ->
     48 MB RGBA -> caller output`) and three `garb` passes (~132 MB mmap/munmap
     and ~372k page faults per 12 MP decode).
   - Static VP8L decodes now run inverse transforms in L2-resident 16-row strips
     (`RowProcessor`) directly from the `transformed_width * height` `u32` ARGB
     LZ77 history buffer into the caller's strided output buffer via per-format
     `EmitRowsFn` function pointers (preserving dead-code elimination on Wasm).
   - `AnimationState::ctx` is now lazily initialized so lossless decodes and header
     probes never allocate lossy VP8 `FrameTables`.
   - `ALPH` lossless alpha chunks decode directly into the 1-bpp green plane
     without a 4x RGBA scratch buffer.

2. **AVX2/SSE2/portable ARGB `u32` strip inverse transforms (`lossless_transform.rs`, `lossless_transform_simd.rs`):**
   - Switched internal VP8L pixels to endian-independent packed ARGB `u32`
     (`[B, G, R, A]` on little-endian), enabling single-pass `garb::bytes::bgra_to_*_strided`
     emission and 4-byte SIMD operations.
   - Added 256-bit AVX2 kernels for `SubtractGreen` (`vpshufb`), `ColorTransform`
     (8-pixel `vpshufb` + `vpmulhw` + `vpblendvb` with adjacent-block multiplier
     coalescing and out-of-place fusion), and `Predictor` (adjacent-block coalescing,
     zero-copy out-of-place fusion for hot modes 1/2/3/4/11/12, 6-cycle critical-path
     AVX2 Predictor 11 via `_mm256_sad_epu8` + zero-extended `vmovd` + `_mm_blendv_epi8`,
     4-cycle AVX2 Predictor 12 via precomputed `i16` diffs + `_mm_packus_epi16`,
     and VEX 128-bit Predictor 13).
   - Added 128-bit SSE2 (`X64V1Token`) strip kernels and compact portable
     128-bit NEON/Wasm128 strip kernels for `SubtractGreen` and hot predictors
     plus unrolled little-endian `ColorTransform` (keeping Wasm helpers
     out-of-line to avoid code bloat).

3. **Entropy decode & LZ77 loop optimization (`huffman.rs`, `lossless.rs`):**
   - Fixed-size 9-bit `PrimaryTable = [u16; 512]` (heap-allocated for non-single
     trees only; `Single` allocates 0 bytes), removing per-lookup bounds checks
     and runtime masks, with memory-limit accounting in `read_huffman_codes`.
   - Pure `HuffmanTree::lookup_secondary` taking no `&mut BitReader`, paired with
     local-register `(buf, nbits, pos)` hoisting in all `decode_segment_*` loops,
     `X64V3Token` (BMI2 `shlx`/`shrx`) specialization for opaque/constant-alpha RGB
     tiles (1 refill per literal, skipping the ALPHA tree), horizontal same-group
     tile coalescing, `#[inline(never)]` `decode_non_literal_fast`, inline short
     copies (`length <= 8`) in `copy_block_u32`, fixed `[u32; 2048]` `ColorCache`,
     and periodic backward-copy suffix insertion (`length.min(dist)`).

## 12 MP Witness Results (`zenbench`, 16 interleaved rounds)

Four 4000x3000 RGB8 witnesses encoded with `cwebp 1.6.0 -lossless -z 9`.
Measured with default `zenbench` resource gating enabled (`zenbench::run`,
`unreliable=false`, `cpu_load <= 4.5%`, `44.1 GiB` available RAM, `55-62 C`
CPU temp, exclusive benchmark host lock). Any non-zero noisy-round counts were
advisory single-core daemon ticks (`HeavyProcesses`) at `<= 4.5%` total CPU load.

### RGB8 (`decode_rgb_into` vs `WebPDecodeRGBInto`)

| Witness | Baseline `zenwebp` | New `zenwebp` | C `libwebp 1.6.0` | vs Baseline | vs C `libwebp` | Noisy |
|---|---:|---:|---:|---:|---:|---:|
| `indexed-4000` (21 KB) | 111.01 ms | **38.13 ±0.67 ms** | 43.51 ±0.48 ms | **2.91x** (-65.6%) | **-12.3%** | 5/16 |
| `screen-4000` (2.2 MB) | 112.40 ms | **47.80 ±0.34 ms** | 59.44 ±0.33 ms | **2.35x** (-57.5%) | **-19.6%** | 2/16 |
| `map-4000` (8.3 MB) | 173.53 ms | **88.31 ±2.06 ms** | 118.07 ±2.60 ms | **1.97x** (-49.1%) | **-25.2%** | 7/16* |
| `photo-4000` (8.5 MB) | 176.07 ms | **94.74 ±1.54 ms** | 127.61 ±2.37 ms | **1.86x** (-46.2%) | **-25.8%** | 2/16 |

*\*In the matching 0/16 noisy single-group gated run, `map-4000` RGB8 measured **86.46 ±1.28 ms** vs C `libwebp` 116.97 ±1.20 ms (**-26.1%**).*

### RGBA8 (`decode_rgba_into` vs `WebPDecodeRGBAInto`)

| Witness | New `zenwebp` | C `libwebp 1.6.0` | vs C `libwebp` | Noisy |
|---|---:|---:|---:|---:|
| `indexed-4000` | **39.90 ±0.45 ms** | 45.05 ±0.38 ms | **-11.4%** | 2/16 |
| `screen-4000` | **49.92 ±0.40 ms** | 61.13 ±0.79 ms | **-18.3%** | 9/16 |
| `map-4000` | **87.49 ±1.39 ms** | 117.32 ±0.97 ms | **-25.4%** | 0/16 |
| `photo-4000` | **93.20 ±0.33 ms** | 127.01 ±0.80 ms | **-26.6%** | 0/16 |

### Hardware Counters (`perf stat`, 10 timed + 1 warmup decodes, RGB8)

| Witness | Baseline insns / pf | New `zenwebp` insns / pf | C `libwebp 1.6.0` insns / pf |
|---|---:|---:|---:|
| `indexed-4000` | 8.33B / 372k | **3.13B / 147k** | 3.90B / 147k |
| `screen-4000` | 10.33B / 373k | **3.96B / 147k** | 5.44B / 148k |
| `map-4000` | 18.43B / 374k | **8.22B / 150k** | 11.15B / 150k |
| `photo-4000` | 20.23B / 375k | **9.06B / 149k** | 12.54B / 150k |

## Committed Gallery VP8L (`predictor_coalesce`, 20 rounds)

`ZENWEBP_BENCH_FIXTURES=gallery cargo bench --bench predictor_coalesce --features _benchmarks -- --format=llm --rounds=20`

| Fixture | `zenwebp` | `libwebp` | Delta (`zenwebp` vs `libwebp`) |
|---|---:|---:|---:|
| `gallery/vp8l/1` (400x301) | **728.7 µs** | 1,047.2 µs | **-30.4%** |
| `gallery/vp8l/2` (386x395) | **725.2 µs** | 751.0 µs | **-3.4%** |
| `gallery/vp8l/3` (800x600) | **2.16 ms** | 2.80 ms | **-22.9%** |
| `gallery/vp8l/4` (421x163) | **320.1 µs** | 450.7 µs | **-29.0%** |
| `gallery/vp8l/5` (300x300) | **914.1 µs** | 1,118 µs | **-18.2%** |

## Verification & Wasm Size

- `cargo test --release --all-targets --features testable_dispatch` (700+ unit & integration tests, including `golden_codec`, `simd_tier_parity`, `how_far_pulse`, `decode_limits_enforced`, `fuzz_regression`, `libwebp_decode_parity`, `vs_libwebp_matrix`, `whereat_lossless_origins`) + `cargo test --doc`: all pass.
- `cargo check` for `--no-default-features`, `--features mode_debug`, `--features _dev`, `--features avx512`: all clean.
- `cargo clippy --all-targets -- -D warnings` & `rustfmt --check`: clean.
- `wasm32-wasip1` `+simd128` and `-simd128` lossless tests under `wasmtime`: 26/26 pass.
- Linked `decode_parity_dump.wasm` (`+simd128`): 484,580 code bytes, 540,240 stripped bytes, 193,565 stripped gzip bytes (`RowProcessor::process_strip` 1,920 B; `dispatch_predictor_run_portable` 4,427 B).
