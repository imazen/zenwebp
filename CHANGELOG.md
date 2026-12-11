# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenwebp/latest?style=flat-square)](https://github.com/imazen/zenwebp/releases)

All notable changes to `zenwebp` are documented here. Release notes for `0.1.0`–`0.4.5`
live in [CHANGES.md](CHANGES.md). Versions follow Cargo SemVer.

## [Unreleased]

### Added

- **Pluggable `zenpsy-api` perceptual targeting:** Added [`PsyTarget`], [`PsyEncodeResult`],
  [`EncodeError::Metric`], `pub use zenpsy_api`, and `EncodeRequest::{encode_to_metric,
  encode_to_preparable_metric, encode_to_prepared_metric}`. Works with any full-reference
  `zenpsy_api::Metric`, `PrepareReference`, `PreparedReference`, or type-erased `DynMetric`,
  supporting both `Direction::Higher` and `Direction::Lower` metrics, both VP8 continuous
  quality (with hoisted YUV/analysis/ALPH and single reused decode buffer) and VP8L 6-band
  `near_lossless` binary search, `max_bytes`, `strict`, and `how-far` cancellation/progress.
- **VP8L `target_size` via 6-band `near_lossless` heuristic + binary search:** Lossless
  configs with `target_size > 0` now search the 6 discrete VP8L `near_lossless` bands
  (`[0, 20, 40, 60, 80, 100]`, up to the configured ceiling) using a bits-per-pixel initial
  estimate, fast `m2` probes on `m4+` followed by a single exact-method final emit, and exact
  container + metadata byte overhead subtraction.
- **`how-far-really` protocol & cancellation-latency audit:** Added integration tests proving
  zero `how-far` protocol incidents across VP8, SharpYUV, VP8L, `target_size`, `target_psnr`,
  `PsyTarget`, decode, and `zencodec` adapters, and ≤ 20 ms cancellation latency on 1K inputs.
- **`zencodec 0.2` calibrated `Effort::Work(WorkBudget)`:** Deterministic, cross-machine
  `PerImage` and `PerMegapixel` work budgets (exact `u128` comparison) across VP8 `m0..=6`
  and VP8L `m0..=6` + `Effort::ARCHIVAL`, wired through `OperatingPoint`, one-shot
  `WebpEncoder`, `WebpRowEncoder`, and `WebpAnimationFrameEncoder` (`supports_work_budget() == true`).
- **`Fidelity::zensim_a(s)` calibration:** Measured 51-image `ZENSIM_A_TO_Q` inverse curve
  (`ZensimProfile::A`) mapping `LossyTarget::ApproxZensimA` monotonically onto VP8 quality.
- **Extended `WebpCustomParams` controls:** Added `with_lossless(bool)` (enabling VP8L
  `near_lossless < 100` from a lossy template without conflicting with `Fidelity::Lossless`),
  `with_target_size(u32)`, `with_target_psnr(f32)` (canonicalized to preserve `Eq`),
  `with_alpha_effort(u8)`, and `--features __expert` `with_sharp_yuv_setting(SharpYuvSetting)`
  / `sharp_yuv_setting()` preserving custom `zenyuv::SharpYuvConfig` across replay.
- **Full `DecodeParams` support (`prefer_streaming` & `crop_hint`):**
  - `WebpDecoderConfig::with_prefer_streaming(bool)` / `prefers_streaming()` (default `Some(true)`),
    controlling native strip streaming vs full-frame decode on `streaming_decoder()` and
    `push_decoder()` with 0-bit identical output.
  - `WebpDecodeJob::with_crop_hint(PixelRect)` honoring source-coordinate crops (applied
    before EXIF orientation) across `output_info()` (`OutputInfo::crop_applied`), `decoder()`,
    `push_decoder()`, and `streaming_decoder()`, with early macroblock-row termination on
    static lossy VP8 decodes.
- **`AnimationFrameEncoder::begin(...)` declaration & frame-count effort scaling:** Validates
  canvas dimensions, pixel format, and optional `frame_count` upfront and factors declared
  `frame_count` into `Effort::Adaptive` and `Effort::Work` so `WebpAnimationFrameEncoder`
  matches `OperatingPoint` resolved with `ImageCharacteristics::with_frame_count(n)`.
- **Full `OperatingPoint::relative_file_size()` & refreshed `decode_cost()`:** Expanded
  `relative_file_size()` across all VP8 `m0..=6` × decode complexity tiers and VP8L `m0..=6`
  + `ARCHIVAL`, and updated `decode_cost()` constants from interleaved `zenbench` measurements
  on `0.5.0` vs baseline 4:2:0 JPEG (`1.0`).

### Changed

- **Faster, accurate VP8 `target_size` and `target_psnr`:** Replaced the naive re-encoding
  loop with a hoisted `PreparedLossyFrame` (computing RGB→YUV / SharpYUV, transparent
  cleanup, and DCT + k-means segmentation once with zero YUV clones), fast `m2` coarse
  warm-start on `m4..=6`, Illinois-damped safeguarded secant/bisection (`BracketedSearch`),
  automatic partition-0 overflow retry, and exact container + pre-encoded `ALPH` + metadata
  overhead subtraction (1.6×–4.0× faster on `m4`/`m6`, zero change to default-path speed,
  RAM, or bitstream bytes).
- **Smooth multi-pass progress & VP8L phase progress:** Multi-pass target searches now scale
  sub-pass progress monotonically via `ScaledProgress` instead of hitting 100% on pass 1, and
  VP8L encodes emit coarse phase progress (`5/35/70/99/100%`).

### Fixed

- **Swallowed cancellation in multi-config VP8L (`m5`/`m6`) & preprocessing coverage:** Fixed
  `encode_argb_multi_config` silently discarding `EncodeError::Cancelled` in its crunch loop,
  and threaded cooperative `Stop` checks (zero overhead when `Unstoppable`) through VP8
  RGB→YUV, SharpYUV, and DCT segment analysis.
- **Stale doc comment on `WebpDecoderConfig::with_dithering_strength`:** Corrected `Default: 50`
  to `Default: 0` (matching `DecodeConfig::default()`).
- **`Fidelity::codec_quality(q)` native dial mapping:** Now sets WebP's native VP8 quality
  dial directly (`0..=100`, matching `zencodec`'s `CodecSpecificQuality` contract and
  reconciling cleanly with `WebpCustomParams::with_native_quality`) instead of remapping
  through `calibrated_webp_quality(q)`. Explicit callers can continue using
  `WebpEncoderConfig::with_calibrated_quality(q)`.
- **`EncodeParams::prefer_streaming(false)`:** Now accepted cleanly with zero adjustments
  (`WebpEncoderConfig::prefers_streaming() == Some(false)`), while `Some(true)` continues to
  record advisory `ResolutionAdjustment::IgnoredUnsupported`.

### QUEUED BREAKING CHANGES

<!-- Not yet landed. Batch into a future 0.x minor once approved. -->
- Remove `MuxError::FrameOutOfBounds` — never constructed anywhere in the crate (#78-C).
- Decide default and semantics for `LossyConfig::exact` (lossy transparent-area cleanup opt-out, #78-A).
- Align duplicate-chunk policy across demuxer (last-wins) and decoder (first-wins) for `ICCP`/`EXIF`/`XMP`/`VP8L` (#78-C).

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
