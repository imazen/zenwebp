# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenwebp/latest?style=flat-square)](https://github.com/imazen/zenwebp/releases)

All notable changes to `zenwebp` are documented here. Release notes for `0.1.0`–`0.4.5`
live in [CHANGES.md](CHANGES.md). Versions follow Cargo SemVer.

## [Unreleased]

### Fixed

- **Live-signal `zenanalyze` content classifier (`--features analyzer`):**
  Replaced the inert rules in `decide_bucket_from_diag` and
  `decide_bucket_stable` that read culled `0.0` likelihood fields
  (`screen_content`, `text_likelihood`, `natural_likelihood`,
  `line_art_score`) with rules over the live `CLASSIFIER_FEATURES`
  (`edge_slope_stdev`, `flat_color_block_ratio`, `distinct_color_bins`,
  `uniformity`, `skin_tone_fraction`, `palette_fits_in_256`), non-finite
  signal fallback, and a `distinct_color_bins > 32` grayscale guard. Also
  updated the dormant `target-zensim` starting-quality path to reuse
  `detect_bucket`'s live classification when that feature returns.

### QUEUED BREAKING CHANGES

<!-- Not yet landed. Batch into a future 0.x minor once approved. -->
- Decide default and semantics for `LossyConfig::exact` (lossy transparent-area cleanup opt-out, #78-A).

## [0.6.0] - 2026-12-26

`zenpixels`-native core API release: drops `zenyuv` in favor of built-in `#[attune]` SIMD
`VP8RGBToY` and owned `SharpYuvConfig`, makes every `zenwebp` decode API return color- and
orientation-tagged `zenpixels` buffers (`PixelBuf`, `PlanarBuf`, or `DecodedInfo`), removes
metadata-dropping `oneshot`, `pixel::decode*`, and `YuvPlanes` APIs (plus `ARGB8`/`RGB565`/`RGBA4444`
raw packed decoders), closes animation/resource-limit honesty gaps (#172), tightens legacy test
contracts, and streamlines internal features and CI test binaries.

### Breaking Changes & Migration

- **Dropped `zenyuv` dependency in favor of built-in `#[attune]` SIMD `VP8RGBToY` (#170):**
  - Eliminates `zenyuv` (and duplicate `linear-srgb 0.6.x`) from `zenwebp`'s
    dependency tree while keeping `imgref` optional.
  - Adds exact 16-bit `VP8RGBToY` SIMD kernels via `#[attune]` / `attuned!`
    across x86_64 AVX2 (`v3` `vpmaddwd`, 16 px/iter), aarch64 NEON (`vld3q_u8`
    + `vmlal_u16`, 16 px/iter), WASM SIMD128 (`i32x4`), and scalar — bringing
    bit-exact SIMD luma conversion to all methods `m0`–`m6` (previously `m1`–`m6`
    used a scalar `rgb_to_y` loop) and working in `no_std`.
  - Upgraded `gamma_chroma` SIMD downsampling from `#[magetypes]` / `incant!`
    to `#[attune]` / `attuned!`.
- **Owned `zenwebp::SharpYuvConfig` enum (#170):** Replaced `pub use zenyuv::SharpYuvConfig`
  with `zenwebp`'s own `#[non_exhaustive]` `SharpYuvConfig` enum (`Libwebp`
  default) backed by the exact libwebp SharpYUV port, and removed the unused
  `ValidationError::SharpYuvConvergenceThresholdInvalid` variant.
- **`zenpixels`-native core decode & encode API (no silent color/ICC/orientation loss) (#171, #176):**
  - `DecodeRequest::{decode, decode_rgba, decode_rgb, decode_bgra, decode_bgr, decode_rgba_premultiplied, decode_bgra_premultiplied}`
    and matching `decoder::*` free functions return `DecodeResult<zenpixels::PixelBuf>`
    tagged with the embedded `ICCP` profile (or `ColorSpace::SRGB` — `Primaries::Bt709`
    + `Transfer::Srgb` — when untagged), `ColorOrigin`, `AlphaMode` (`Straight`,
    `None`, or `Premultiplied`), and pending EXIF `Orientation`.
  - `DecodeRequest::decode_yuv420` and `decoder::decode_yuv420` now return
    `DecodeResult<zenpixels::PlanarBuf>` (replacing `YuvPlanes`) tagged with
    `ChromaSiting::Center`, `MatrixCoefficients::BT601`, `SignalRange::Narrow`,
    embedded `ICCP` (or `ColorSpace::SRGB`), `ColorOrigin`, and pending EXIF
    `Orientation`.
  - `DecodeRequest::decode_into(&mut PixelViewMut<'_>)`, `decoder::decode_into`,
    and `StreamingDecoder::finish_into` accept `zenpixels::PixelViewMut<'_>`
    (single-slab strided and banded views, validating dimensions before writing)
    and return `DecodeResult<DecodedInfo>` (`format()`, `color_origin()`,
    `orientation()`). Removed `DecodeRequest::{decode_rgba_into, decode_rgb_into, stride}`.
  - **Removed `zenwebp::oneshot`**, `YuvPlanes`, and `pixel::{DecodePixel, decode, decode_into, decode_append, decode_to_img}`
    so no public decode API silently discards color, ICC, `ColorOrigin`, or EXIF
    orientation. This also removes the non-`zenpixels` raw packed decoders
    (`decode_argb`, `decode_argb_premultiplied`, `decode_argb_into`,
    `decode_rgb565`, `decode_rgba4444`).
  - Removed unused `MuxError::FrameOutOfBounds` (#78-C).
  - Added `WebPDecoder::new_with_config` to enforce `Limits` during header parsing.
  - `StreamingDecoder::{finish, finish_rgba, finish_rgb}` now return
    `DecodeResult<zenpixels::PixelBuf>`.
  - Added `EncodeRequest::{lossy_view, lossless_view, new_view}` accepting
    `zenpixels::PixelView<'_>` (supporting strided zero-copy U8 including `BGR8`,
    banded views, `AlphaMode::Opaque` clamping, pending EXIF orientation
    reconciliation, linear F32 quantized to sRGB8, and automatic ICC
    forwarding/synthesis from `PixelFormat`; explicit `.with_icc_profile(...)`
    overrides verbatim without validation or conversion).
  - **Migration note:** Replace `oneshot::decode_rgba(bytes)` with
    `zenwebp::decoder::decode_rgba(bytes)` (call `.into_vec::<u8>()?` explicitly
    at your boundary if you want raw bytes after reading `.format()` /
    `.orientation()`). Replace `finish_rgba_into` with
    `finish_into(&mut PixelViewMut<'_>)` (returns `DecodedInfo`). Replace
    `YuvPlanes` with `zenpixels::PlanarBuf`. Callers requiring C `MODE_Argb`,
    `MODE_RGB_565`, or `MODE_RGBA_4444` output can use `webpx` or pack from
    `decoder::decode_rgba`.
- **Internal feature flags renamed & condensed (`8 → 6`, all `__`-prefixed) (#174):**
  `_dev` + `_profiling` + `_wasm_profiling` → `__dev = ["std"]`;
  `mode_debug` → `__mode_debug = ["std"]`;
  `testable_dispatch` → `__testable_dispatch = []`;
  `_benchmarks` → `__benchmarks = []`;
  `_corpus_tests` → `__corpus_tests = []`;
  `__expert` unchanged. Public features are unaffected (`fast-yuv` remains a
  deprecated no-op for compatibility).

### Performance

- **VP8 lossy encoder overhaul across all methods `m0`–`m6`:** Every lossy mode
  `m0`–`m6` now beats official `libwebp 1.6.0` (`v1.6.0` `4fa2191`) by
  **1.15×–1.47×** (`75/75` faster on every mode on x86_64 AVX2+FMA) and
  unreleased `libwebp` `main` (`7dbad401`) by **1.08×–1.42×** (up from `0.53×`
  at `m0`, `0.81×` at `m1`, `0.97×` at `m2`, and `1.02×–1.09×` at `m3`–`m6`),
  with **-1.65% to -4.86% Mean5 perceptual BD-rate** on the 75-image study:
  - **AVX2 analysis pass (`src/encoder/analysis/`):** 2-block-at-once
    `ftransform2_bins_v3`, zero-word fast path + 2-way interleaved histogram
    accumulation, AVX2 `histogram_from_two_distributions_v3`, and token-hoisted
    `analyze_image_loop_v3` cut histogram analysis by `~4.7×` (`105 → 22.5 ms`).
  - **Entropy coder & zero-buffer `m0` direct emission (`src/encoder/arithmetic.rs`, `vp8/residuals.rs`, `vp8/header.rs`):**
    Register-hoisted `write_tokens` with by-value `flush_regs` and unified
    `[u8; 2048]` `flat_probas`, `256` tokens/MB initial capacity, precompiled
    `const fn compile_tree` header coding, and zero-buffer direct arithmetic
    coding after the `m0` `fast_probe` boundary (bit-exact under
    `StrictLibwebpParity`, taking `m0_parity` to `1.12×` and `m1_parity` to
    `1.25×` of `libwebp`).
  - **Mode selection & reconstruction (`src/encoder/vp8/`):** Carried
    `I4WinnerCarry` out of `pick_intra4_sse` (skipping duplicate transform and
    prediction), hoisted AVX2 tokens across 16-block I16 / 8-block chroma
    reconstruction and SSE mode loops, upgraded SSE4×4/16×16 and fused
    `quantize_dequantize_luma16_ac` to true 256-bit AVX2, added precomputed
    `nz_mask`, gated unused `LevelCosts`/mid-row refreshes at `m0`–`m2`, and
    skipped unused per-MB PSNR SSE when `target_psnr == 0`.
  - **Quality fixes (`m0`–`m3`):** Gated `store_max_edge_active()` to
    `method >= 3` (fixing pre-quant `SSE(src, pred)` loop-filter over-bumping
    at `m0`–`m2`), disabled mismatched inter-MB chroma DC diffusion at `m2`,
    extended `use_perceptual_dc_quant()` to `m0`–`m6` and
    `use_clean_loop_filter()` to `m2`–`m6`, and switched `m0` from full-RD
    `pick_best_uv` to `pick_uv_sse` + `FastMBAnalyze` + `fast_probe`.
- **Cross-platform SIMD parity across ARM64 NEON, WebAssembly SIMD128 + relaxed-SIMD, and opt-in x86_64 AVX-512:**
  - **ARM64 NEON:** Added hoisted NEON macroblock decode (`process_mb_row_neon`),
    2-block parallel `idct_add_residue_i16_two_neon`, paired-row NEON
    `yuv_exact` direct RGB/RGBA/BGR/BGRA/ARGB output, fused NEON loop-filter
    transposes with stride bounds-check hoisting (`assert!(stride <= MAX_STRIDE)`),
    native NEON VP8L inverse transforms (`add_green`, `transform_color`,
    predictors), NEON `ftransform2`/analysis/quantize/mode-selection/SSE
    kernels, and `I4WinnerCarry` on `aarch64`. On the full 75-image study on
    Apple M6, `zenwebp` now beats `libwebp 1.6.0` across **every mode** (lossy
    `1.03×–1.43×`, VP8/VP8+ALPH decode `1.04×` / `316–327 MP/s`, VP8L decode
    `1.25×–1.26×`, VP8L encode `1.25×–2.13×`), 100% byte-identical to x86_64.
  - **WebAssembly (`wasm32-wasip1`, SIMD128 + `Wasm128RelaxedToken`):**
    Enabled 56-bit VP8 bit reader on `wasm32`, replaced scalar lane-by-lane
    loads/stores with single-instruction `v128_load`/`v128_store`, added native
    WASM128 kernels across VP8 decode/encode (`yuv_exact`, `process_mb_row`,
    `ftransform2`, `idct4x4_i16`, `rgb_to_y`, `quantize_dequantize_luma16_ac`,
    analysis, masking, mode selection) and VP8L transforms, plus bit-exact
    `relaxed-simd` (`i8x16_relaxed_swizzle` / `i8x16_relaxed_laneselect`)
    dispatch — accelerating lossy encode by `1.47×–2.44×` (x86_64) /
    `1.32×–1.99×` (ARM64), VP8 decode by `2.02×–2.26×`, and VP8L decode by
    `1.45×` (`+5.2%` from relaxed-SIMD on x86_64), 100% byte-identical across
    all three tiers.
  - **x86_64 AVX-512 (opt-in `--features avx512`, `X64V4Token`):** Added
    512-bit kernels for 32-px `rgb_to_y`, 2-block `quantize_dequantize_luma16_ac`,
    16-px `VP8+ALPH` alpha merge, 16-px VP8L transforms (`add_green`,
    `transform_color`, `predict_sub_row`, `collect_color_{red,blue}`), and
    16-lane/64-bin VP8L entropy & histogram clustering (`VP8 m0` `1.17×`,
    `VP8L m5` `1.87×`, `VP8L m6 q100` `2.23×` / `2.40×` geomean).
- **Cached `#[attune]` SIMD RMW alpha dispatch (`apply_alpha_to_strided_output`):**
  Added safe runtime-dispatched AVX2 (8 px/iter), SSE2 (4 px/iter), NEON
  (`vld4q_u8`/`vst4q_u8`, 16 px/iter), WASM SIMD128 (4 px/iter), and scalar
  kernels in `src/decoder/extended.rs` (no `MASKMOVDQU`, zero `unsafe`). On the
  75-image `VP8+ALPH RGBA into` decode benchmark vs `libwebp` `main` `7dbad401`,
  `zenwebp` runs **1.30× faster** (`351.5 vs 456.2 ms`, winning `75/75`).
- **`O(X ∩ Y)` VP8L entropy cache and fast paths (`src/encoder/vp8l/entropy.rs`, `meta_huffman.rs`):**
  Added `PlaneCache` / `HistoEntropyCache` (64-bit `nz_mask` bitmasks, `popcnt`
  nonzeros, maximal zero-run jumps for `zbits`, `fast_slog2` only on `X ∩ Y`,
  incremental updates on cluster merge, 32 MiB cap) for histogram clustering and
  `remap_tiles_streaming`. Added `gap != 0` guard in `EntropyAcc::visit`,
  `mask == 0xff` dense fast path in `get_combined_entropy_unrefined_impl_v3`,
  and `shifted & 0xff` bounds-check removal in `fast_slog2_slow`. Improves
  `VP8L m6 q100` on the 75-image benchmark from `0.97×` (`160.7 s`) to
  **`1.46×` faster** (`115.0 s`, `1.55×` geomean vs `libwebp` `main` `7dbad401`,
  `1.35×` vs quiet-host `7dbad401` baseline) with bit-identical output bytes.
- **Gated internal trace atomics behind `__mode_debug`:** Moved 19 always-on
  `AtomicU64::fetch_add` counters (`entropy::trace` and
  `meta_huffman::cluster_trace`) from `#[cfg(feature = "std")]` to
  `#[cfg(feature = "__mode_debug")]`, eliminating atomic overhead in default
  `std` builds.
- **Updated `benchmarks/libwebp-study` harness and reports:** Migrated from
  removed `zenwebp::oneshot` APIs to `decoder::decode_into` / `decode_rgb` /
  `decode_rgba`, added `VP8+ALPH RGBA into` decode and full `m0`–`m6` lossy +
  lossless coverage, pinned the default baseline to official `libwebp v1.6.0`
  (`4fa2191`, report in `benchmarks/vs_libwebp_2026-12-27.md`), and published
  the commit-specific `libwebp main` (`7dbad401`) comparison in
  `benchmarks/vs_libwebp_main_2026-12-27.md`.

### Fixed

- **`zencodec` animation cumulative limits, typed `LimitExceeded`, and probe controls (#172, #175):**
  - Un-gated `categorized_error` in `src/codec/mod.rs` and added shared
    `wrap_limit_error` / `check_input_size_limit` helpers so all `zencodec` limit
    refusals preserve typed `LimitExceeded` causes across still, push, pull, and
    animation paths (no `InvalidParameter` downgrades).
  - Tracked cumulative pixels and enforced `max_total_pixels` and
    `max_animation_ms` on both `NativeAnimationFrameDecoder` and
    `WebpAnimationFrameEncoder`; preserved typed `LimitExceeded::Frames` from
    `AnimationDecoder::new_with_config`.
  - Stored `ResourceLimits` on `WebpDecoderConfig::with_limits` and merged with
    inner `DecodeConfig::limits` via `effective_limits()` so `config.with_limits()`
    propagates into `decode()` and `probe_header()`.
  - Enforced pre-cancellation and `max_input_bytes` on `probe()` / `probe_header()`,
    while allowing header inspection over dimension, pixel, frame, and pixel-buffer
    memory caps for inspect-then-decide callers (matching `zencodec::ResourceLimits`).
  - Guarded `do_decode()` with typed `check_memory(min_out)` so lossy fast-path
    decode cannot bypass `max_memory`.
- **Encode resource estimate working-set margin (#168):** Added a 2 MiB streaming
  working-set margin to `peak_memory_bytes_max` in `WebpEncoderConfig::estimate_resources`
  to cover allocator and cold-run overhead beyond the live-allocation heuristic.
- **Tighter memory limits, alpha inspection, and single-walk metadata parsing (#171):**
  - Tightened memory-limit checks across `decode()`, `finish()`,
    `decode_yuv420()`, `AnimationDecoder`, and `EncodeRequest`, including
    in-place `RGBA -> RGB` compaction for opaque VP8L, live-output + ICC
    deduction from the VP8L workspace budget, direct RGB-to-BGR/BGRA/ARGB
    conversion without intermediate RGBA buffers, metadata byte accounting on
    encode admission (`LimitExceeded(Memory)`), and pre-conversion memory
    checks on targeted encodes.
  - Fixed `decoder::decode()` to inspect decoded VP8L alpha bytes even when
    the header `alpha_is_used` hint is cleared (never silently drops real
    transparency under tight caps), and staged `AlphaMode::Opaque` `decode_into`
    destinations before writing.
  - Fixed single-walk ICC/EXIF parsing on decode (no second demuxer; ICC bytes
    budgeted and validated before mutating caller output buffers; SHORT + LONG
    EXIF orientation reader parity with `zencodec`).

### Changed

- **Greenfield test contracts & consolidated test binaries (#173, #174):**
  - Tightened legacy test assertions across 8 test files (exact 0-diff parity vs
    `libwebp` across all 16 `dither` tests; unconditional veto steps 2–4 in
    `targeting_and_psy`; typed errors; source frame-0 oracle; explicit layout
    match; exact Display P3 ICC byte equality).
  - Consolidated 76 standalone `tests/*.rs` files into 5 multi-module binaries
    (`tests/{decode,encode,lossless,animation,contracts}/main.rs`), reducing
    top-level integration test binaries from 90 to 18 (−80%) and deduplicating
    `tests/support/ssim2.rs` into `tests/encode/main.rs`.
  - Set `[profile.dev]` and `[profile.test]` to `opt-level = 3` with
    `debug-assertions = true` (was `opt-level = 2`), cutting `Test (macOS arm64)`
    CI time from 23m3s to 10m39s (−54%).

## [0.5.2] - 2026-12-20

### Fixed

- **VP8L lossless compression parity (`m4`/`m6`):** Fixed `get_backward_references`
  Phase 1/2 LZ77 candidate evaluation to score raw 1D distances (matching
  `libwebp`'s `BackwardReferencesLz77` / `BackwardReferencesRle` before the
  final 2D plane-code pass) and preserved the `box_chain` through
  `TraceBackwards` (#166). Across the 75-image study (78.1 MPix vs `libwebp 1.6.0`):
  - `VP8L m4 q75` (default): total size delta dropped from `+0.15%` (`+1.78%`
    on screenshots) to **`+0.00%`** (`+0.005%`, `+2,256 B` of `49.7 MB`;
    `+0.13%` on screenshots) while staying **`1.29×` faster** (`1.78×` on
    screenshots).
  - `VP8L m6 q75`: improved from `-0.12%` (`-0.21%` on screenshots) to
    **`-0.16%`** (`-0.80%` on screenshots) at **`1.68×` speed** (`1.82×`
    geomean).

### Changed

- **Comparative study & docs:** Added `PART=lossless` mode to
  `./benchmarks/libwebp-study/run.sh`, refreshed lossless tables in
  `benchmarks/vs_libwebp_2026-12-20.md`, `docs/PERFORMANCE.md`, and `README.md`,
  and updated crate/README first-sentence claims.

## [0.5.1] - 2026-12-20

Major lossy & lossless encode performance and perceptual quality release — verified across
75 public images (78.1 MPix) against fresh upstream CMake Release `libwebp 1.6.0` (`8d94efe`)
via `./benchmarks/libwebp-study/run.sh`: faster than libwebp on lossy decode (`1.03–1.05×`),
lossless decode (`1.05–1.07×`), default/high-quality lossy encode (`1.03–1.05×` at `m4`–`m6`),
and lossless encode (`1.20–1.67×` at `m0`–`m6 q75`), with **`-3.35%` to `-4.40%` perceptual
BD-rate savings** across 5 independent metrics.

### Highlights & Performance

- **Faster lossy (VP8) encode — now faster than upstream `libwebp 1.6.0` at `m4`–`m6`:**
  Ported Intra4 lower-bound skip and SharpYUV SIMD/early-out (#148), optimized trellis DP and
  Intra4 trellis reconstruction (#151), added AVX2/NEON histogram bins, fused I16 quant/IDCT,
  strided TDisto (#157), AVX2/NEON single-pass `compute_masking_alpha` (#158), and dropped the
  dead psy trellis branch + added `m3+` I4 SSE presort (#159).
- **Smaller, higher-quality lossy (VP8) files (`-3.58%` at `m4`, `-4.40%` at `m5` winning
  75/75 images, `-3.35%` at `m6`; `zen m5` beats `libwebp m6` at `1.97×` speed):**
  - 1-pass open-loop activity-lambda trellis adaptive quantization at `m5`/`m6` (#162).
  - Proportional finer luma DC/Y2 quantization deltas, zero legacy high-frequency sharpening,
    and cleaner edge-preserving loop filter at `m4+` under `CostModel::ZenwebpDefault` (#163).
- **Faster lossless (VP8L) encode — `1.20×` (`m0`), `1.30×` (`m4`), `1.67×` (`m6 q75`) faster
  than upstream `libwebp 1.6.0`:** Ported streaming palette remap, transform skip, zero-gap RLE
  entropy cost + SIMD zero-skip, `k→1` collapse, 1-color fast path (#149, #150), optimized
  `TraceBackwards` cost model and single-hash `ColorCache::lookup_or_insert` (#152), added
  AVX2/NEON predictor residual and cross-color transform kernels (#153), sparse combined
  entropy + SIMD select + O(N) Huffman (#154), and Z-order multi-scale super-tile residuals +
  hoisted `sum_slog2` (#156).
- **Reproducible 75-image comparative study:** Added standalone `./benchmarks/libwebp-study/run.sh`
  and full report in `benchmarks/vs_libwebp_2026-12-20.md` (#164).

### Added

- **Pluggable `zenpsy-api` perceptual targeting & orthogonal spatial RDO:** Added [`PsyTarget`],
  [`PsyEncodeResult`], [`EncodeError::Metric`], `pub use zenpsy_api`, and
  `EncodeRequest::{encode_to_metric, encode_to_preparable_metric, encode_to_prepared_metric}`
  (#146), plus opt-in orthogonal spatial RDO (1-pass cues, 2-pass `MapView`, SNS-preserving
  marginal RDO, and `PsyVeto` layer; #160, #161).
- **VP8L `target_size` via 6-band `near_lossless` heuristic + binary search:** Lossless
  configs with `target_size > 0` now search the 6 discrete VP8L `near_lossless` bands
  (`[0, 20, 40, 60, 80, 100]`, up to the configured ceiling) using a bits-per-pixel initial
  estimate, fast `m2` probes on `m4+` followed by a single exact-method final emit, and exact
  container + metadata byte overhead subtraction (#146).
- **`zencodec 0.2` calibrated `Effort::Work(WorkBudget)`, `DecodeParams`, and `WebpCustomParams`:**
  - Deterministic `PerImage` and `PerMegapixel` work budgets across VP8 `m0..=6` and VP8L
    `m0..=6` + `Effort::ARCHIVAL`, wired through `OperatingPoint`, `WebpEncoder`,
    `WebpRowEncoder`, and `WebpAnimationFrameEncoder` (#145).
  - `Fidelity::zensim_a(s)` calibration (`ZensimProfile::A`) (#145).
  - `WebpCustomParams::{with_lossless, with_target_size, with_target_psnr, with_alpha_effort}`
    and `--features __expert` `with_sharp_yuv_setting` (#145).
  - `WebpDecoderConfig::with_prefer_streaming(bool)` and `WebpDecodeJob::with_crop_hint(PixelRect)`
    with early macroblock-row termination on static lossy VP8 decodes (#145).
  - `AnimationFrameEncoder::begin(...)` declaration & frame-count effort scaling (#145).
  - Expanded `OperatingPoint::relative_file_size()` and refreshed `decode_cost()` (#145).
- **`how-far-really` protocol & cancellation-latency audit:** Integration tests verifying zero
  `how-far` protocol incidents and ≤ 20 ms cancellation latency across VP8, SharpYUV, VP8L,
  target searches, `PsyTarget`, decode, and `zencodec` adapters (#146).

### Changed

- **Faster, accurate VP8 `target_size` and `target_psnr`:** Hoisted `PreparedLossyFrame`
  (single RGB→YUV / SharpYUV, transparent cleanup, and DCT + k-means pass), fast `m2` coarse
  warm-start on `m4..=6`, Illinois-damped safeguarded secant/bisection, partition-0 overflow
  retry, and exact container + `ALPH` + metadata overhead subtraction (1.6×–4.0× faster on
  `m4`/`m6`; #146).
- **Smooth multi-pass progress & VP8L phase progress:** Monotonic `ScaledProgress` on
  multi-pass target searches and coarse phase progress (`5/35/70/99/100%`) on VP8L (#146).

### Fixed

- **EXIF orientation error context:** Restored full EXIF orientation error context in the
  `zencodec` adapter (#147).
- **Swallowed cancellation in multi-config VP8L (`m5`/`m6`) & preprocessing coverage:** Fixed
  `encode_argb_multi_config` discarding `EncodeError::Cancelled`, and threaded cooperative
  `Stop` checks through VP8 RGB→YUV, SharpYUV, and DCT segment analysis (#146).
- **`Fidelity::codec_quality(q)` native dial mapping:** Maps directly to WebP's native VP8
  quality dial (`0..=100`); explicit callers can continue using `with_calibrated_quality(q)`
  (#145).
- **`EncodeParams::prefer_streaming(false)` & stale doc comment:** Accepted `prefer_streaming(false)`
  with zero adjustments and fixed `with_dithering_strength` default doc comment (`0`, not `50`)
  (#145).

## [0.5.0] - 2026-12-10

Major codec, streaming, performance, and ecosystem release over `0.4.6`.

### Breaking Changes

- **Always-on `zencodec 0.2` + `zenpixels 0.6` integration:** The `zencodec` Cargo feature
  has been removed; unified codec traits (`WebpEncoderConfig`, `WebpDecoderConfig`,
  `WebpDecodeJob`, `WebpEncodeJob`, streaming/row/animation adapters) are now always
  enabled (still `no_std + alloc` compatible).
- **`zencodec` adapter error envelope & `Pulse` contract:** All `zencodec::{encode,decode}`
  trait impls now return `whereat::At<zencodec::CodecError>` (preserving `ErrorCategory`
  and codec name across type-erased `Dyn*` dispatch, with native errors accessible as
  causes via `find_cause`), accept `how_far::Pulse` via `with_pulse` / `Option<&dyn Pulse>`,
  and operate on `zenpixels 0.6` `PixelDescriptor` / `PixelSlice` / `PixelBuffer` types.
- **Typed encode limit errors:** `EncodeError::LimitExceeded(String)` is now
  `EncodeError::LimitExceeded(zencodec::LimitKind, String)` so callers get structured
  `Width` / `Height` / `Pixels` / `Memory` / `OutputSize` categories.
- **Expert tuning methods moved behind `__expert`:** `LossyConfig::with_sharp_yuv`,
  `LossyConfig::with_sharp_yuv_config`, `LossyConfig::with_partition_limit`,
  `EncoderConfig::with_sharp_yuv`, `EncoderConfig::with_partition_limit`, and
  `WebpEncoderConfig::with_sharp_yuv` are now gated behind `--features __expert`
  (`InternalParams`).
- **Consistent `whereat::At<DecodeError>` traces:** `WebPDecoder::build` and
  `mux::AnimationDecoder`'s fallible methods (`new`, `next_frame`, `decode_next`,
  `decode_all`, `reset`, `set_background_color`, `icc_profile`, `exif_metadata`,
  `xmp_metadata`, and `Iterator::Item`) now return `whereat::At<DecodeError>` instead of
  bare `DecodeError` (use `.error()` or `.decompose().0` for the inner enum).
- **`decode_yuv420` rejects animated inputs:** `oneshot::decode_yuv420` and
  `DecodeRequest::decode_yuv420` now return `DecodeError::UnsupportedFeature` on animated
  WebP inputs (matching `libwebp`'s `WebPDecode`), while RGB/RGBA/BGRA pixel decodes
  continue to return the first frame.
- **Exact `libwebp` premultiplied & 16-bit decode semantics:**
  `decode_{rgba,bgra,argb}_premultiplied` now round down (`floor(C * A / 255)`) matching
  `libwebp`, and `decode_rgb565` / `decode_rgba4444` truncate channels and store pixels
  high-byte-first (`WEBP_SWAP_16BIT_CSP=0`).
- **`WebpAnimationFrameEncoder` auto-traits:** `WebpAnimationFrameEncoder` no longer
  implements `UnwindSafe` / `RefUnwindSafe`.
- **Removed experimental `picker` feature:** Dropped the off-by-default v0.1 research
  `picker` feature (`encoder::picker`) and `zenpredict` optional dependency.
- **Deferred features:** Closed-loop `target-zensim` and `ablation` remain deferred out
  of `0.5.0` until `zensim 0.3.0` is published on crates.io.

### Performance & Compression

- **VP8 & VP8L decoder overhaul (#125):** Zero-copy VP8 bit reader, AVX2/NEON/SIMD128 YUV
  conversion, fused macroblock loop filtering, strip-based VP8L inverse transforms, and
  register-pinned entropy decoding. In interleaved `zenbench` runs against C `libwebp 1.6.0`
  (Zen 4 x86_64, no `-C target-cpu=native`), `zenwebp 0.5.0` decodes **6–15% faster** on
  lossy images and **4–35% faster** on lossless images across `_into` and allocating paths.
- **Lossy encoder speed & RD parity (#38, #142):** Complete `i16` coefficient pipeline,
  fused final pass carrying I4/I16/UV winners, hoisted trellis cost tables, and full
  libwebp-exact alpha pipeline. On 50-image CID22-512 + CLIC2025 + screenshots multi-metric
  sweeps (`fast-ssim2`, `butteraugli`, `zensim-a`), `zenwebp` matches or edges `libwebp 1.6.0`
  at `m4` (within 0.3–1.8% BD-rate at `1.22x` wall) and beats `libwebp` at `m5`/`m6` in
  perceptual RD while avoiding `libwebp`'s 40× `m6` alpha slowdown.
- **Lossless encoder compression (#70, #71):** Ported predictor transform-bits search and
  independent `do_no_cache` dual-reference tracking so `m5`/`m6` match or beat `libwebp`
  byte size (`m0` encodes 2.7× faster at 14.7% smaller files; `m5`/`m6` match within
  0.05–0.33% bytes, 0-bit verified).
- **Refreshed benchmarks & charts (#142):** Added `benches/vs_libwebp_zenbench.rs`,
  `dev/rd_multimetric.rs`, `benchmarks/vs_libwebp_2026-12-10.md`, and theme-matched
  light/dark SVG charts under `benchmarks/charts/`.

### Added

- **Streaming, bandwise, and zero-copy native planar paths (#140):**
  - Direct-to-sink VP8 push decode (`WebpDecodeJob::push_decoder`) writing
    16-row macroblock strips straight into caller buffers without full-frame intermediate
    copies.
  - Native planar YUV 4:2:0 decode and encode without unnecessary RGB roundtrips.
  - Zero-copy borrowing for whole-pixel strides and compacting bridge for sub-pixel byte
    strides; bandwise `WebpRowEncoder` (`zencodec::encode::RowEncoder`) preserving the
    declared strip protocol.
- **Unified RIFF container walker & unknown-chunk preservation (#141):** Consolidated
  container parsing across decoder, demuxer, muxer, and metadata APIs with configurable
  unknown-chunk handling (`MuxOptions::with_preserve_unknown_chunks`,
  `WebPMux::from_data_with_options`, `WebPMux::unknown_chunks` / `add_unknown_chunk` /
  `retain_unknown_chunks` / `clear_unknown_chunks`, `WebPDemuxer::unknown_chunks`).
- **Operating points & source-aware negotiation (#138):** Added `zencodec` effort,
  decode-complexity, and typed WebP operating-point selection across still, row, and
  animation jobs (including VP8 filter-off tiers and VP8L exhaustive search), plus
  source-aware pixel format negotiation and orientation-aware animation composition.
- **`zenmeta` EXIF orientation upsert (#139):** Structured orientation writes now delegate
  to `zenmeta` while keeping IFD0 within orientation-reader limits and preserving existing
  EXIF/XMP/ICC payloads.
- **Cooperative cancellation & progress via `how-far` (#104, #105, #119, #122):** Added
  `Pulse` / `StopOnly` / `NoPulse` re-exports and `with_pulse` across native and `zencodec`
  encode/decode/animation entry points, polling once per VP8 macroblock row, inside VP8L
  and ALPH kernels, and during VP8X container walks while preserving `StopReason::TimedOut`.
- **Exact rational animation timing (#105, #113):** Added `push_frame_exact` and cumulative
  rational millisecond quantization with upfront 24-bit duration and `u32` timeline overflow
  checks.
- **Optional `inventory` structural metadata walker (#112):** Default-off `inventory`
  feature reports every consumed/unconsumed RIFF container part and integrates with
  `zencodec` metadata contracts.
- **Whole-file incremental (`sans-I/O`) decode (#116):** Implemented
  `dyn_incremental_decoder` (`DecodeCapabilities::incremental`) for `zencodec-io` drivers.
- **Color profile preservation & CICP synthesis (`cms` feature):** Synthesizes RGB ICC
  profiles for non-sRGB / gray CICP sources (with optional `cms` ICC database for PQ/HLG),
  accepts `GrayA8`, and preserves rendered RGB ICC bytes verbatim through lossless still
  and animation encodes.
- **Content-classification contract (`analyzer` feature):** Exposes `zenanalyze-api`
  (`Offer` / `Request` / `Select`) interchange boundary alongside crates.io `zenanalyze 0.2`.
- **Golden hash & roundtrip fuzz test suites:** 510-case cross-target golden codec hashes
  (including `wasm32` scalar and `+simd128` under `wasmtime`) plus `encode_lossless_roundtrip`,
  `encode_lossy_roundtrip`, and `demux_container` fuzz targets.

### Changed

- **Modularized `src/codec/` layout & trace preservation (#139):** Split monolithic
  `codec.rs` into focused submodules, pruned dead YUV code paths, and ensured `whereat`
  locations propagate cleanly across native and `zencodec` error chains.
- **SIMD & allocation modernization:** Upgraded `archmage` / `magetypes` to `0.9.33`
  (`#[attune]` dispatch, explicit token tiers), unified fresh zeroed allocations through
  `bytemuck::allocation::try_zeroed_vec` (honoring `prefer_fallible_allocations` on both
  encode and decode, verified on 32-bit `i686`), and migrated hot pixel loops from
  `chunks_exact` to `as_chunks` (#76).
- **Packaging & dependency hygiene:** Removed `png` and `webp` from `[dependencies]` (moved
  profiling binaries to `[[example]]` targets), deduplicated `garb 0.3.0` / `linear-srgb 0.7.1`,
  swapped unmaintained `paste` dev-dep for `pastey`, fixed crate `include` to ship both
  `LICENSE-AGPL3` and `LICENSE-COMMERCIAL`, and updated `Cargo.toml` license expression to
  `(AGPL-3.0-only OR LicenseRef-Imazen-Commercial) AND (MIT OR Apache-2.0)`.

### Fixed

- **Dimensions & container validation (#107, #108, #109, #121):** Reject lossy dimensions
  above `16383` upfront instead of truncating the 14-bit VP8 header (lossless up to `16384`
  stays valid); bound VP8X chunk walks strictly inside RIFF size so trailing bytes do not
  drop metadata or fail decodes; step ANMF frames by padded chunk size; reject invalid
  bare image chunks in animated containers matching `libwebp`'s `WebPDemux`.
- **Streaming encode byte parity:** `push_rows` + `finish` for lossy RGB8 without sharp YUV
  now produces byte-exact output identical to one-shot `encode`.
- **Lossless `decode_yuv420` parity:** Matches `libwebp` main byte-for-byte on lossless
  inputs (including alpha) and honors caller `DecodeConfig` / `Limits`.
- **Single-frame animation downgrade:** `WebPMux::downgrade_single_frame_to_static` only
  applies to full-canvas frames at `(0, 0)`, preserving canvas size and offset for single
  sub-canvas frames.
- **Linear CICP on `f32` inputs:** Converts linear CICP transfer tags to sRGB (keeping
  primaries) when encoding 8-bit sRGB WebP samples so readers decode correct brightness.
- **Tuned `m6` alpha slowdown:** Tuned lossy default no longer escalates alpha VP8L to
  quality 100 at `method = 6` (~40× speedup on RGBA `m6`; `StrictLibwebpParity` retains
  the `libwebp` escalation).
- **32-bit container & WASM/NEON parity fixes** (also backported to `0.4.6`): Fixed 32-bit
  `u64 → usize` seek/chunk-walk truncation loops, `wasm32` `+simd128` loop-filter /
  `tdisto` / chroma-SSE mismatches, lossless Huffman cluster corruption (#72, #118),
  `DecodeConfig::limits` enforcement across all entry points, animation compositing, and
  timeout `StopReason` preservation.

## [0.4.6] - 2026-10-24

Maintenance bug-fix release on the `0.4.x` line (backported from `main` on top of `0.4.4`;
`0.4.5` was yanked): lossless Huffman emit fix (#72, #118), demuxer bounds and 32-bit
wrap-around fixes, `DecodeConfig::limits` enforcement, animation compositing and
`UpsamplingMethod::Simple` parity, `wasm32 +simd128` and `aarch64` NEON kernel fixes, and
pre-stopped lossy decode cancellation. See the `v0.4.6` tag for full notes.
