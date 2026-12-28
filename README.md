# <img src="https://raw.githubusercontent.com/imazen/zenwebp/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenwebp

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenwebp/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenwebp/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenwebp?style=flat-square)](https://crates.io/crates/zenwebp)
[![docs.rs](https://img.shields.io/docsrs/zenwebp/latest?style=flat-square)](https://docs.rs/zenwebp/latest/zenwebp/)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-52525b?style=flat-square)](https://github.com/imazen/zenwebp/blob/main/Cargo.toml)
[![fuzzing](https://img.shields.io/badge/fuzzing-continuous-0f766e?style=flat-square)](#license--support)
[![codecov](https://img.shields.io/codecov/c/github/imazen/zenwebp/main?style=flat-square)](https://codecov.io/gh/imazen/zenwebp)
[![crates.io downloads](https://img.shields.io/crates/d/zenwebp?style=flat-square)](https://crates.io/crates/zenwebp)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenwebp-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenwebp-light.svg">
    <img alt="Imazen-Supported zenwebp spec plate" src="https://www.imazen.io/badges/zenwebp.svg">
  </picture>
</a>

**zenwebp** is a pure safe-Rust WebP codec that **decodes and encodes faster
than libwebp 1.6.0, with smaller higher-quality lossy files and matching-to-smaller
lossless files**
([reproducible 75-image study](https://github.com/imazen/zenwebp/blob/main/benchmarks/vs_libwebp_2026-12-27.md)).
It supports lossy (VP8) and lossless (VP8L) encode and decode, alpha, animation,
and ICC/EXIF/XMP metadata with no C dependencies, `no_std` + `alloc` support,
and runtime SIMD on x86 (SSE2/SSE4.1/AVX2 and opt-in AVX-512), ARM64 (NEON),
and WASM (SIMD128 + relaxed-SIMD).

## Quick start

```toml
[dependencies]
zenwebp = "0.6.0"
```

```rust
use zenwebp::{EncodeRequest, LossyConfig};

// Decode to a color- and orientation-tagged zenpixels::PixelBuf (native RGB8 or RGBA8):
let img = zenwebp::decoder::decode(webp_bytes)?;
let (w, h) = (img.width(), img.height());
let fmt = img.format();            // embedded ICC profile when present, or ColorSpace::SRGB
let orient = img.orientation();    // pending EXIF orientation

// Re-encode zero-copy from a PixelView (preserves ICC / color metadata automatically):
let webp = EncodeRequest::lossy_view(&LossyConfig::new().with_quality(85.0), img.as_view())
    .encode()?;
```

**New to zenwebp?** The [API guide](https://github.com/imazen/zenwebp/blob/main/examples/api_guide.rs)
demonstrates the public API with runnable examples.

## Decoding

All top-level decode functions return color- and orientation-tagged `zenpixels`
buffers so ICC profiles, `ColorOrigin`, `AlphaMode`, and pending EXIF
orientation are never silently dropped:

```rust
// Native layout (RGB8 when opaque, RGBA8 when alpha is present):
let img = zenwebp::decoder::decode(webp_bytes)?;

// Or request a specific layout (alpha = 255 for opaque images on RGBA/BGRA):
let rgba = zenwebp::decoder::decode_rgba(webp_bytes)?;

// Planar YUV 4:2:0 as a zenpixels::PlanarBuf (Center, BT.601, Narrow + ICC/SRGB/origin/orientation):
let yuv = zenwebp::decoder::decode_yuv420(webp_bytes)?;
```

Also available on both `zenwebp::decoder` and `DecodeRequest`: `decode_rgb`,
`decode_bgra`, `decode_bgr`, `decode_rgba_premultiplied`,
`decode_bgra_premultiplied`, and `decode_into(&mut PixelViewMut<'_>)` (returns
`DecodedInfo` with `format()`, `color_origin()`, and `orientation()`).

**Color tagging.** `SampleLayout::{RGB8,RGBA8,BGR8,BGRA8}` describes the byte
order only — color space is stored separately in `PixelFormat::color()`. When a
WebP carries an `ICCP` chunk, `zenwebp` tags the output with that embedded ICC
profile (`ColorAuthority::Icc` — **not** sRGB). When untagged, it defaults to
`ColorSpace::SRGB` (`Primaries::Bt709` + `Transfer::Srgb`). No color conversion
is performed during decode.

**Migrating from `webpx`, `webp`, or `libwebp`:** `decoder::decode_rgba` is
still a one-line call. If your caller explicitly wants untagged bytes and
handles color/orientation separately, unwrap at your boundary:

```rust
let img = zenwebp::decoder::decode_rgba(webp_bytes)?;
let (w, h, format, orient) = (img.width(), img.height(), img.format().clone(), img.orientation());
let raw_bytes: Vec<u8> = img.into_vec::<u8>()?; // explicit opt-out of metadata carrier
```

For two-phase decoding (inspect headers before allocating), use `WebPDecoder`:

```rust
use zenwebp::WebPDecoder;

let webp_bytes: &[u8] = /* your WebP data */;
let mut decoder = WebPDecoder::build(webp_bytes)?;
let info = decoder.info();
println!("{}x{}, alpha={}, orientation={:?}",
    info.width, info.height, info.has_alpha, info.orientation);

let mut output = vec![0u8; decoder.output_buffer_size().unwrap()];
decoder.read_image(&mut output)?;
```

**`read_image` output format.** `read_image` writes the image's *native* format:
packed **RGBA8** (4 bytes/pixel, `R,G,B,A`) when `info.has_alpha`, otherwise packed
**RGB8** (3 bytes/pixel, `R,G,B`). It does not take a format parameter — the channel
count follows the bitstream. The buffer must be **exactly** `output_buffer_size()`
bytes (`width * height * {3 or 4}`); any other length returns
`DecodeError::ImageTooLarge`. Check `info.icc_profile` and `info.orientation`
alongside `info.has_alpha` before interpreting the bytes.

## Encoding

Prefer `EncodeRequest::lossy_view` / `lossless_view` with a
`zenpixels::PixelView<'_>` (or `lossy_planar` with a `zenpixels::PlanarView<'_>`):
embedded RGB ICC profiles are forwarded automatically, non-sRGB primaries (such
as Display P3) synthesize ICC, and pending EXIF orientation is reconciled.

```rust
use zenpixels::{PixelFormat, PixelView};
use zenwebp::{EncodeRequest, LossyConfig};

let rgb_pixels: &[u8] = /* your RGB data */;
let (width, height) = (800, 600);
let fmt = PixelFormat::RGB8_SRGB;
let view = PixelView::from_bytes(rgb_pixels, width, height, &fmt)?;

let config = LossyConfig::new()
    .with_quality(85.0)
    .with_method(4);  // 0 = fast, 6 = best

let webp = EncodeRequest::lossy_view(&config, view).encode()?;
```

Lossless takes the same shape via `EncodeRequest::lossless_view`:

```rust
use zenpixels::{PixelFormat, PixelView};
use zenwebp::{EncodeRequest, LosslessConfig};

let rgba_pixels: &[u8] = /* your RGBA data */;
let (width, height) = (800, 600);
let fmt = PixelFormat::RGBA8_SRGB;
let view = PixelView::from_bytes(rgba_pixels, width, height, &fmt)?;

let config = LosslessConfig::new()
    .with_quality(90.0)
    .with_method(6);

let webp = EncodeRequest::lossless_view(&config, view).encode()?;
```

For raw untagged byte slices (no ICC unless you attach one with
`.with_icc_profile(...)`), `EncodeRequest::lossy` / `lossless` also accept
`PixelLayout`: `Rgb8`, `Rgba8`, `Bgr8`, `Bgra8`, `Argb8`, `L8`, `La8`, and
`Yuv420`. (See the [feature comparison](https://github.com/imazen/zenwebp#feature-comparison-with-libwebp)
for the full input-format matrix.)

ICC/EXIF/XMP metadata can be embedded during encode with
`EncodeRequest::with_icc_profile` / `with_metadata`, or added to, read from, and
removed from already-encoded bytes via the `zenwebp::metadata` module (no pixel
re-encode). Animation is built with `mux::AnimationEncoder`.

## Transcode (decode → re-encode)

```rust
use zenwebp::{LossyConfig, EncodeRequest};

// Preserves native RGB8/RGBA8, embedded ICC profile, ColorOrigin, and pending orientation.
let pixels = zenwebp::decoder::decode(input_webp)?;
let cfg = LossyConfig::new().with_quality(75.0);
let out = EncodeRequest::lossy_view(&cfg, pixels.as_view()).encode()?;
```

Explicit `.with_icc_profile(bytes)` overrides the view's `ColorSpace` verbatim
without validation or conversion.

## Untrusted input: error handling & limits

Decode/encode return `Result<_, whereat::At<E>>` (`At<DecodeError>` /
`At<EncodeError>`). The `At<…>` wrapper records a build-time source location for
your logs; get the underlying error with `err.error()` (borrow) or
`err.into_inner()` (owned), then match the variant:

```rust
use zenwebp::DecodeError;

match zenwebp::decoder::decode(webp_bytes) {
    Ok(pixels) => {
        // `pixels` is a zenpixels::PixelBuf (RGB8 or RGBA8 + embedded ICC/orientation)
        let (w, h) = (pixels.width(), pixels.height());
        let _bytes = pixels.as_contiguous_bytes();
    }
    Err(e) => {
        // `e.location()` is the whereat capture site (file:line) — log it for triage:
        if let Some(loc) = e.location() {
            eprintln!("decode failed at {}:{}", loc.file(), loc.line());
        }
        match e.error() {
            DecodeError::Cancelled(_)          => eprintln!("cancelled / timed out"), // 499
            // pixel/dimension caps surface here; the message says which limit:
            DecodeError::InvalidParameter(msg) => eprintln!("rejected: {msg}"),  // 400/413
            DecodeError::MemoryLimitExceeded   => eprintln!("too large"),        // 413
            other => eprintln!("decode failed: {other:?}"),                      // 400/500
        }
    }
}
```

The one-shot helpers decode with `DecodeConfig::default()`, which already
enforces a server-safe `Limits` (≤120 MP, 16384×16384, 1 GB memory). To tighten
or relax the caps, build a `DecodeConfig` with `Limits` builders and drive the
decode explicitly with `DecodeRequest`:

```rust
use zenwebp::{DecodeConfig, DecodeRequest, Limits};

// `Limits` is `#[non_exhaustive]` with private fields — chain builder methods
// starting from `Limits::default()` to keep the other server-safe caps.
let limits = Limits::default()
    .max_total_pixels(40_000_000)       // 40 MP hard cap
    .max_memory(256 * 1024 * 1024)      // 256 MB during decode
    .max_dimensions(8192, 8192);
let config = DecodeConfig::default().limits(limits);

let pixels = DecodeRequest::new(&config, webp_bytes).decode_rgba()?;
let (w, h) = (pixels.width(), pixels.height());
```

`DecodeConfig` also has builder shortcuts for the common caps —
`DecodeConfig::default().max_dimensions(8192, 8192).max_memory(256 << 20)` — and
`Limits::none()` removes every cap (only for fully trusted input).

The two-phase `WebPDecoder` accepts the same `DecodeConfig` via
`WebPDecoder::new_with_config`, enforcing dimension/pixel/frame/file-size limits
**during** header parsing (and check `config.limits.check_memory(output_len)?`
before allocating the output buffer):

```rust
use zenwebp::{DecodeConfig, WebPDecoder};

let webp_bytes: &[u8] = /* untrusted WebP data */;
let config = DecodeConfig::default()
    .max_dimensions(8192, 8192)
    .max_memory(256 * 1024 * 1024);
let mut decoder = WebPDecoder::new_with_config(webp_bytes, &config)?;
let output_len = decoder.output_buffer_size().ok_or("image too large")?;
config.limits.check_memory(output_len)?;

let mut output = vec![0u8; output_len];
decoder.read_image(&mut output)?;
```

## Untrusted input: cancellation (no thread killing)

Both decode and encode accept a cooperative `enough::Stop` token, so a
long-running operation on a hostile input can be aborted from another thread
without `kill`-ing it (which would leak the work-in-progress allocations). The
token types are re-exported at the crate root (`zenwebp::Stop` / `StopReason` /
`Unstoppable`), so you don't need to add `enough` to your own `Cargo.toml`. Wrap
your own cancel flag — an `AtomicBool`, a deadline, a request-aborted handle — in
a tiny `impl Stop`:

```rust
use core::sync::atomic::{AtomicBool, Ordering};
use zenwebp::{Stop, StopReason};
use zenwebp::{DecodeConfig, DecodeRequest, EncodeRequest, LossyConfig, PixelLayout};

struct CancelFlag<'a>(&'a AtomicBool);
impl Stop for CancelFlag<'_> {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)   // also StopReason::TimedOut for deadlines
        } else {
            Ok(())
        }
    }
}

let cancelled = AtomicBool::new(false);
let stop = CancelFlag(&cancelled);
// (another thread / a timeout sets `cancelled` to true to abort)

// Cancellable decode: pass the token via `.stop(...)`.
let config = DecodeConfig::default();
let decoded = DecodeRequest::new(&config, webp_bytes).stop(&stop).decode_rgba();

// Cancellable encode: pass the token via `.with_stop(...)`.
let cfg = LossyConfig::new().with_quality(75.0);
let encoded = EncodeRequest::lossy(&cfg, &rgb_pixels, PixelLayout::Rgb8, w, h)
    .with_stop(&stop)
    .encode();
```

A cancelled operation returns `DecodeError::Cancelled(StopReason)` /
`EncodeError::Cancelled(StopReason)`. The token is checked across every major
stage — RGB→YUV (including SharpYUV), DCT segment analysis, VP8 macroblock rows,
VP8L transforms/entropy/multi-config search, and decode — bounding cancellation
latency (audited with `how-far-really` for ≤ 20 ms response on large inputs).
The default (`Unstoppable`, used when you don't call `.stop(...)`) is zero-cost.
When you also want approximate progress reporting alongside cancellation, pass a
[`how_far::Pulse`](https://crates.io/crates/how-far) via
`EncodeRequest::with_pulse` / `DecodeRequest::pulse` (`Pulse`, `NoPulse`, and
`StopOnly` are re-exported at the crate root). For a ready-made, thread-safe
cancel/deadline token see
[`almost_enough::Stopper`](https://crates.io/crates/almost-enough).

## Features

- **Pure Rust** — no C dependencies, builds anywhere Rust does
- **Pure safe-Rust** — memory safety guaranteed; SIMD via safe abstractions
- **`no_std` compatible** — works with just `alloc`, no standard library needed
- **SIMD accelerated** — SSE2/SSE4.1/AVX2 on x86, NEON on ARM64, SIMD128 on WASM
- **Full format support** — lossy, lossless, alpha, animation (encode + decode),
  ICC/EXIF/XMP metadata, EXIF orientation parsing, mux/demux, chroma dithering
- **Metadata module** — `zenwebp::metadata` extracts/embeds/removes ICC, EXIF, and
  XMP in encoded WebP bytes without decoding pixels
- **Server-safe** — memory/pixel limits and cooperative cancellation for untrusted input
- **zencodec integration** — always-available unified codec traits (no feature flag),
  streaming/push decode, decode-time `crop_hint`, color/metadata policy, resource
  estimation, calibrated `Effort::Work` budgets, `Fidelity::zensim_a`, and
  `EncodeParams` / `OperatingPoint` / `WebpCustomParams` selection
  ([guide & roadmap](https://github.com/imazen/zenwebp/blob/main/docs/zencodec-params.md))

### Safe SIMD

We achieve both safety and performance through safe abstractions over CPU intrinsics:

- [`archmage`](https://crates.io/crates/archmage) and [`magetypes`](https://crates.io/crates/magetypes)
  — token-gated safe intrinsics with runtime CPU detection
- [`safe_unaligned_simd`](https://crates.io/crates/safe_unaligned_simd) — safe unaligned load/store

These abstractions may not be perfect, but we trust them over hand-rolled unsafe code.

### Decoder

Supports all WebP features: lossy and lossless compression, alpha channel,
animation, and the extended format with ICC/EXIF/XMP chunks. Output formats:
RGB, RGBA, BGR, BGRA, premultiplied RGBA/BGRA (as `zenpixels::PixelBuf`), and
YUV 4:2:0 (as `zenpixels::PlanarBuf`), all carrying embedded ICC/`ColorOrigin`
and pending EXIF orientation. Chroma dithering matches libwebp pixel-for-pixel.

### Encoder

Supports lossy and lossless encoding with configurable quality (0–100) and a
speed/quality tradeoff (method 0–6). Lossy adds content-aware presets, fast
target file size (hoisted YUV + segment analysis, coarse-to-fine bracketed
secant search with exact container/ALPH/metadata overhead accounting), target
PSNR, SNS, and trellis quantization; lossless adds the full predictor /
cross-color / palette / meta-Huffman transform pipeline plus `target_size`
(6-band `near_lossless` bpp heuristic + binary search). Both lossy and lossless
also support pluggable perceptual targeting via [`zenpsy-api`](https://crates.io/crates/zenpsy-api)
(`PsyTarget` + `EncodeRequest::encode_to_metric` / `encode_to_preparable_metric` /
`encode_to_prepared_metric`) for any higher- or lower-is-better metric
(SSIMULACRA2, Butteraugli, zensim, PSNR, etc.).

```rust
use zenwebp::{LossyConfig, LosslessConfig, EncodeRequest, PixelLayout, PsyTarget};

// Lossless encoding (or add `.with_target_size(bytes)` to auto-pick near_lossless)
let config = LosslessConfig::new().with_quality(100.0);
let webp = EncodeRequest::lossless(&config, pixels, PixelLayout::Rgba8, w, h).encode()?;

// Fast lossy encoding (larger files)
let config = LossyConfig::new().with_quality(75.0).with_method(0);
let webp = EncodeRequest::lossy(&config, pixels, PixelLayout::Rgb8, w, h).encode()?;

// High quality lossy (slower, smaller files) or target byte budget
let config = LossyConfig::new().with_method(6).with_target_size(40_000);
let webp = EncodeRequest::lossy(&config, pixels, PixelLayout::Rgb8, w, h).encode()?;

// Pluggable perceptual targeting with any `zenpsy_api::Metric` / `PrepareReference`:
// let res = EncodeRequest::lossy(&LossyConfig::new(), pixels, PixelLayout::Rgb8, w, h)
//     .encode_to_preparable_metric(&my_ssim2_metric, &PsyTarget::new(82.0))?;
```

<!-- crates.io:skip-start -->
## Feature comparison with libwebp

### Decoder

| Feature | zenwebp | libwebp |
|---------|:-------:|:-------:|
| Lossy (VP8) | :white_check_mark: | :white_check_mark: |
| Lossless (VP8L) | :white_check_mark: | :white_check_mark: |
| Alpha channel | :white_check_mark: | :white_check_mark: |
| Animation decode + encode (ANIM/ANMF) | :white_check_mark: | :white_check_mark: |
| Extended format (VP8X) | :white_check_mark: | :white_check_mark: |
| ICC/EXIF/XMP metadata | :white_check_mark: | :white_check_mark: |
| Metadata without pixel decode | :white_check_mark: | :white_check_mark: |
| Output: RGB, RGBA | :white_check_mark: | :white_check_mark: |
| Output: BGR, BGRA | :white_check_mark: | :white_check_mark: |
| Output: ARGB | :x: use `webpx` or reorder `RGBA8` | :white_check_mark: |
| Output: YUV 4:2:0 | :white_check_mark: (`zenpixels::PlanarBuf`) | :white_check_mark: |
| Output: RGB565, RGBA4444 | :x: use `webpx` or pack from `RGBA8` | :white_check_mark: |
| Premultiplied alpha output (RGBA, BGRA) | :white_check_mark: | :white_check_mark: |
| Fancy chroma upsampling | :white_check_mark: | :white_check_mark: |
| Bilinear chroma upsampling | :white_check_mark: | :white_check_mark: |
| Nearest-neighbor upsampling | :white_check_mark: | :white_check_mark: |
| Streaming / push decode (16-row strips, 1.5 MB peak) | :white_check_mark: | :x: |
| Incremental decode (partial bytes in, rows out) | :x: complete input slice | :white_check_mark: |
| Crop during decode | :white_check_mark: via `zencodec` `crop_hint` | :white_check_mark: |
| Scale during decode | :x: | :white_check_mark: |
| 2-thread decode pipeline (reconstruct + filter overlap) | :x: | :white_check_mark: width >= 512 |
| Chroma dithering (hides banding at high Q) | :white_check_mark: default off | :white_check_mark: default off |
| [Memory limits](#untrusted-input-error-handling--limits) | :white_check_mark: | :x: |

### Encoder (Lossy VP8)

| Feature | zenwebp | libwebp |
|---------|:-------:|:-------:|
| Quality (0-100) | :white_check_mark: | :white_check_mark: |
| Method (0-6) speed/quality | :white_check_mark: | :white_check_mark: |
| Presets (Photo, Drawing, etc.) | :white_check_mark: 6 | :white_check_mark: 6 |
| Auto preset (content-aware selection) | :white_check_mark: | :x: |
| Target file size | :white_check_mark: bracketed secant + container/ALPH overhead | :white_check_mark: multi-pass |
| Target PSNR | :white_check_mark: | :white_check_mark: |
| Pluggable perceptual targeting (`zenpsy-api`: SSIM2, Butteraugli, zensim, …) | :white_check_mark: | :x: |
| SNS (spatial noise shaping) | :white_check_mark: | :white_check_mark: |
| Filter strength/sharpness | :white_check_mark: | :white_check_mark: |
| Autofilter | :white_check_mark: | :white_check_mark: |
| Segments (1-4) | :white_check_mark: | :white_check_mark: |
| Token partitions | 1 | 1-8 |
| Intra16 modes (DC/V/H/TM) | :white_check_mark: | :white_check_mark: |
| Intra4 modes (10 modes) | :white_check_mark: | :white_check_mark: |
| Trellis quantization (m5-6) | :white_check_mark: | :white_check_mark: |
| Alpha channel (lossless + lossy quant) | :white_check_mark: | :white_check_mark: |
| Sharp YUV conversion | :white_check_mark: | :white_check_mark: |
| Multi-pass encoding | :white_check_mark: | :white_check_mark: |
| Near-lossless | :white_check_mark: | :white_check_mark: |
| Encoding statistics | :white_check_mark: | :white_check_mark: |
| Progress & cooperative cancellation (`how-far` / `enough`) | :white_check_mark: | :white_check_mark: progress only |
| [Cancellation without thread killing](#untrusted-input-cancellation-no-thread-killing) (key for untrusted input) | :white_check_mark: | :x: |
| Alpha encoded on 2nd thread | :x: | :white_check_mark: |

### Encoder (Lossless VP8L)

| Feature | zenwebp | libwebp |
|---------|:-------:|:-------:|
| Predictor transform (14 modes) | :white_check_mark: | :white_check_mark: |
| Cross-color transform | :white_check_mark: | :white_check_mark: |
| Subtract green transform | :white_check_mark: | :white_check_mark: |
| Color indexing (palette) | :white_check_mark: | :white_check_mark: |
| Palette sorting strategies | :white_check_mark: 2 | :white_check_mark: |
| Pixel bundling (2/4/8 per pixel) | :white_check_mark: | :white_check_mark: |
| Color cache (auto-sized) | :white_check_mark: | :white_check_mark: |
| LZ77 (standard + RLE + box) | :white_check_mark: | :white_check_mark: |
| TraceBackwards DP (Zopfli-style) | :white_check_mark: | :white_check_mark: |
| Meta-Huffman (spatial codes) | :white_check_mark: | :white_check_mark: |
| Multi-config testing (m5-6) | :white_check_mark: | :white_check_mark: |
| Near-lossless (pixel + residual) | :white_check_mark: | :white_check_mark: |
| Target file size (`near_lossless` heuristic search) | :white_check_mark: | :x: |
| AnalyzeEntropy (5 modes) | :white_check_mark: | :white_check_mark: |

### Encoder input formats

| Format | zenwebp | libwebp |
|--------|:-------:|:-------:|
| RGB, RGBA | :white_check_mark: | :white_check_mark: |
| BGR, BGRA | :white_check_mark: | :white_check_mark: |
| ARGB | :white_check_mark: | :white_check_mark: |
| YUV 4:2:0 | :white_check_mark: | :white_check_mark: |
| L8 (grayscale) | :white_check_mark: | :x: requires conversion |
| LA8 (grayscale + alpha) | :white_check_mark: | :x: requires conversion |
| Streaming input (push_rows) | :white_check_mark: | :x: |

### Container / metadata

| Feature | zenwebp | libwebp |
|---------|:-------:|:-------:|
| RIFF container read/write | :white_check_mark: | :white_check_mark: |
| VP8X extended format | :white_check_mark: | :white_check_mark: |
| ICC/EXIF/XMP read | :white_check_mark: | :white_check_mark: |
| ICC/EXIF/XMP write | :white_check_mark: | :white_check_mark: via libwebpmux |
| Unknown RIFF chunk preservation (configurable) | :white_check_mark: | :white_check_mark: via libwebpmux |
| Animation encode | :white_check_mark: | :white_check_mark: |
| Mux API (assemble chunks) | :white_check_mark: | :white_check_mark: via libwebpmux |
| Demux API (frame iteration) | :white_check_mark: | :white_check_mark: via libwebpdemux |

### Platform / build

| Feature | zenwebp | libwebp |
|---------|:-------:|:-------:|
| Language | Pure Rust | C |
| Memory safety | :white_check_mark: Pure safe-Rust | :x: manual C memory management |
| no_std + alloc | :white_check_mark: | :x: |
| WASM | :white_check_mark: | :white_check_mark: via Emscripten |
| WASM SIMD128 + relaxed-SIMD | :white_check_mark: | :white_check_mark: via SIMDe |
| SSE2 / SSE4.1 | :white_check_mark: | :white_check_mark: |
| AVX2 / AVX-512 (opt-in `avx512`) | :white_check_mark: VP8 + VP8L | :white_check_mark: AVX2 VP8L only |
| NEON (ARM64) | :white_check_mark: | :white_check_mark: |
| MIPS DSP | :x: | :white_check_mark: |
| Runtime CPU detection | :white_check_mark: | :white_check_mark: |

## Performance

Principled comparison of `zenwebp 0.6.0` against official CMake Release
**`libwebp 1.6.0`** (`v1.6.0` tag, commit `4fa2191`, full SSE2/SSE4.1/AVX2
runtime dispatch) across **75 standard public images (78.1 MPix)** from
[`imazen/codec-corpus`](https://github.com/imazen/codec-corpus) v1.1.0 (41 CID22
validation + 12 CLIC2025 2K + 12 `gb82` + 10 `gb82-sc` screenshots), using
**shipped runtime SIMD dispatch** (no `-C target-cpu=native`), single-threaded
(`thread_level = 0`), with 0-bit pixel-exact decode and lossless roundtrip
verification.

- Full `libwebp 1.6.0` report:
  [`benchmarks/vs_libwebp_2026-12-27.md`](https://github.com/imazen/zenwebp/blob/main/benchmarks/vs_libwebp_2026-12-27.md)
  (and [`docs/PERFORMANCE.md`](https://github.com/imazen/zenwebp/blob/main/docs/PERFORMANCE.md))
- Commit-specific comparison vs unreleased `libwebp` `main` (`7dbad401`, where
  `zenwebp 0.6.0` also beats `main` on every mode `m0`–`m6` lossy/lossless and
  decode):
  [`benchmarks/vs_libwebp_main_2026-12-27.md`](https://github.com/imazen/zenwebp/blob/main/benchmarks/vs_libwebp_main_2026-12-27.md)
- Reproduce in one command: `./benchmarks/libwebp-study/run.sh`

### Lossy and lossless decoder

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/decode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/charts/decode_light.svg">
  <img alt="WebP decode throughput comparing zenwebp 0.6.0 against libwebp 1.6.0 across VP8, VP8+ALPH, and VP8L" src="benchmarks/charts/decode_light.svg">
</picture>

**Bit-exact with libwebp** — 0 pixel diffs across all 300 study streams (plus
12,825 scraped WebP files and 218 conformance files) and **faster than
`libwebp 1.6.0`** on lossy, lossy+alpha, and lossless:

| Decode pipeline (75 images, 78.1 MPix) | `zenwebp` | `libwebp 1.6.0` | Speedup |
|---|---:|---:|---:|
| Lossy (VP8) RGBA into (`libwebp`-enc) | **260.6 ms (300 MP/s)** | 283.3 ms (276 MP/s) | **1.09×** (75/75 faster) |
| Lossy (VP8) RGB into (`zenwebp`-enc) | **250.8 ms (311 MP/s)** | 274.2 ms (285 MP/s) | **1.09×** (75/75 faster) |
| Lossy+Alpha (VP8+ALPH) RGBA into | **347.2 ms (225 MP/s)** | 518.7 ms (151 MP/s) | **1.49×** (75/75 faster) |
| Lossless (VP8L) RGBA into (`libwebp`-enc) | **376.3 ms (208 MP/s)** | 531.5 ms (147 MP/s) | **1.41×** (74/75 faster) |
| Lossless (VP8L) RGB into (`libwebp`-enc) | **376.2 ms (208 MP/s)** | 531.4 ms (147 MP/s) | **1.41×** (74/75 faster) |

Direct-to-sink `push_decoder` (VP8 lossy) emits 16-row strips straight into
caller/sink slabs without holding the full decoded frame in memory (measured
1.5 MB peak on the 2940×1912 lossy benchmark case below). VP8L `push_decoder`
keeps the transformed pixel history during lossless decode; pull
`streaming_decoder` may buffer a full decode depending on path; and
`decoder::StreamingDecoder` buffers incoming bytes until `finish*`:

| Decode mode | Peak memory (2940×1912 lossy VP8) |
|-------------|-----------------------------------|
| VP8 `push_decoder` | 1.5 MB |
| `decode_rgb()` (full frame) | 35 MB |
| libwebp `WebPDecodeRGB` | 34 MB |

### Lossy encoder

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/encode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="benchmarks/charts/encode_light.svg">
  <img alt="WebP encode speed and quality comparing zenwebp 0.6.0 against libwebp 1.6.0 across lossy m0-m6 and lossless m0-m6 + q100" src="benchmarks/charts/encode_light.svg">
</picture>

`zenwebp` encodes **faster than `libwebp 1.6.0` across every method `m0`–`m6`**
(75/75 images faster at every method) and beats `libwebp 1.6.0` across **five
independent perceptual metrics** (`fast-ssim2`, `butteraugli` 3-norm & max-norm,
`cvvdp`, `zensim` Profile B; BD-rate over `q ∈ {15..92}`, negative = smaller at
identical quality):

| Method | Speed vs `libwebp 1.6.0` | Mean 5-metric BD-rate | SSIMULACRA2 | `zensim-B` | Wins |
|---|---:|---:|---:|---:|---:|
| **`m0` (fastest)** | **1.15×** (75/75 faster) | **-3.29%** | -4.00% | -4.38% | 72/75 |
| **`m1`** | **1.19×** (75/75 faster) | **-4.86%** | -5.09% | -4.55% | 71/75 |
| **`m2`** | **1.47×** (75/75 faster) | **-1.65%** | -3.15% | -2.37% | 63/75 |
| **`m3`** | **1.47×** (75/75 faster) | **-2.38%** | -3.64% | -3.07% | 66/75 |
| **`m4` (default)** | **1.38×** (75/75 faster) | **-3.57%** | -4.87% | -4.31% | 72/75 |
| **`m5`** | **1.34×** (75/75 faster) | **-4.43%** | -5.23% | -5.27% | **75/75** |
| **`m6` (best)** | **1.21×** (75/75 faster) | **-3.36%** | -4.50% | -3.87% | 69/75 |
| **`zen m5` vs `lib m6`** | **2.37× faster** | **-1.73%** | -2.80% | -2.12% | 61/75 |

At the same quality setting (`q = 70`), `m5` is simultaneously **2.07% smaller**
and higher quality (`+1.12` SSIMULACRA2, `+1.32` zensim-B, `-0.026` Butteraugli
3-norm, `+0.024` CVVDP), and `zenwebp m5` is **1.22× faster than `libwebp m4`**
while beating `libwebp m6` across all 5 perceptual metrics (**2.37× faster**).
(For L2 PSNR or byte-exact libwebp output, opt into
`CostModel::StrictLibwebpParity`.)

### Lossless encoder

All modes (`m0`–`m6`, plus `m6 q100`) beat `libwebp 1.6.0` on speed, with all
outputs verified 100% pixel-exact through `libwebp`'s decoder:

| Method / Q | Speed vs `libwebp 1.6.0` | Total Size Delta |
|---|---:|---:|
| **`m0 q75`** | **1.16× faster** (`1.10×` geomean) | **-4.86%** (`-52.18%` on screenshots) |
| **`m1`–`m3 q75`** | **1.30×–1.36× faster** (`1.25×–1.44×` geomean) | **-0.01% to -0.05%** |
| **`m4 q75` (default)** | **1.39× faster** (`1.44×` geomean) | **-0.04%** (`-19 KB` of `49.7 MB`) |
| **`m5 q75`** | **1.85× faster** (`2.02×` geomean) | **-0.05%** |
| **`m6 q75`** | **1.79× faster** (`1.89×` geomean) | **-0.19%** (`-0.89%` on screenshots) |
| **`m6 q100`** | **2.18× faster** (`2.38×` geomean) | **+0.03%** (`+12 KB` of `48.7 MB`) |

### Cross-platform SIMD (ARM64 NEON, AVX-512, WebAssembly)

- **ARM64 NEON (Apple M6, full 75-image study):** Beats `libwebp 1.6.0` across
  every mode — lossy encode **1.03×–1.43×**, VP8 / `VP8+ALPH` decode **1.04×**
  (`316–327 MP/s`), VP8L decode **1.25×–1.26×**, and VP8L encode **1.25×–2.13×**
  (byte-identical to x86_64).
- **x86_64 AVX-512 (opt-in `--features avx512`):** Adds 1–4% on wide VP8L
  entropy/histogram, luma conversion, and 2-block quantization paths (`VP8 m0`
  `1.17×`, `VP8L m5` `1.87×`, `VP8L m6 q100` `2.23×` / `2.40×` geomean).
- **WebAssembly (`wasm32-wasip1`, byte-identical across scalar / SIMD128 /
  relaxed-SIMD):** `+simd128` speeds up lossy encode **1.47×–2.44×** (x86_64
  `wasmtime`) / **1.32×–1.99×** (ARM64 `wasmtime`) and VP8 decode **2.02×–2.20×**;
  `+relaxed-simd` adds **+5.2%** on VP8L decode (`1.45×`) and **+2.5–3.5%** on
  VP8/VP8+ALPH decode (`2.26×` / `2.23×`) on x86_64.
<!-- crates.io:skip-end -->

## Status

**Preview** (`0.6.x`): production-tested for lossy, lossless, alpha, animation,
and metadata; API is stabilizing toward `1.0` (`cargo semver-checks` gated on
releases).

**Not supported** (use `webpx` if you require these):
- Incremental partial-byte decoding (streaming `push_decoder` and `StreamingDecoder`
  emit 16-row strips from a complete input slice, not chunked network reads)
- Decode-time scaling (compose with `zenresize`; decode-time crop is supported via
  `zencodec` `crop_hint` with early macroblock-row termination on static VP8)
- Multi-partition VP8 token streams (`>1` partition) or multi-threaded encode
- MIPS DSP intrinsics

## no_std support

```toml
[dependencies]
zenwebp = { version = "0.6.0", default-features = false }
```

Both encoder and decoder work without std. The decoder takes `&[u8]` slices and the
encoder writes to `Vec<u8>`. Only `EncodeRequest::encode_to` (writing to a
`std::io::Write`) requires the `std` feature.

## Production Supply Chain

Default non-dev builds (`[dependencies]`, excluding dev/test/bench crates) resolve
**32 crates** (19 direct, 13 transitive, zero duplicate versions; `+1`
`winarm-cpufeatures` on Windows ARM64):

- **Imazen-maintained (14):** `archmage`, `archmage-macros`, `enough`, `garb`,
  `how-far`, `linear-srgb`, `magemath`, `magetypes`, `whereat`, `zencodec`,
  `zenmeta`, `zenpixels`, `zenpixels-convert`, `zenpsy-api` (plus
  `winarm-cpufeatures` on Windows ARM64) — maintained in-house under the same
  security, semver, and pure safe-Rust standards.
- **Widely audited external (13):** `bytemuck` + `bytemuck_derive` (POD casting
  and fallible zeroed heap allocations), `hashbrown` (Rust `std` SwissTable),
  `libm` (`no_std` math), `num-traits`, `rgb` (`pixel-types` default feature),
  `safe_unaligned_simd` (minimal safe wrapper over `core::arch` unaligned SIMD
  loads/stores), `thiserror` + `thiserror-impl`, and compile-time-only
  proc-macro support (`proc-macro2`, `quote`, `syn`, `unicode-ident`).
- **Other runtime dependencies (5 in default builds, +1 optional):**
  - `byteorder-lite` (`Unlicense OR MIT`): tiny, zero-dep, `no_std`-compatible
    little/big-endian byte reader/writer (by the `image-rs` maintainers).
  - `self_cell` (`Apache-2.0 OR GPL-2.0-only`, used under Apache-2.0): minimal
    macro for self-referential owned animation decoder state in `no_std`.
  - `foldhash` (`Zlib`, transitive via `hashbrown`): Rust `std` / `hashbrown`'s
    default non-cryptographic hasher.
  - `spin` (`MIT`, transitive via `zencodec`): `no_std` synchronization primitive.
  - `once_cell` (`MIT OR Apache-2.0`, transitive via `zenpixels-convert 0.6.1`):
    not used directly by `zenwebp`; tracked for upstream migration to `OnceLock`.
  - `lz4_flex` (`MIT`, optional — pulled only when `--features cms` enables
    `zenpixels-convert/icc-db`): pure-Rust LZ4 decompression for embedded ICC tables.

## Credits

zenwebp started as a fork of [`image-webp`](https://github.com/image-rs/image-webp),
the pure-Rust WebP crate from the [image-rs](https://github.com/image-rs) project.
The original decoder and lossless encoder formed the foundation on which zenwebp was
built, and the lossless decoder still shares the most DNA with image-webp. We're
grateful to the image-rs maintainers for their well-structured, battle-tested
codebase — if you don't need lossy encoding, animation, or SIMD, their crate is a
smaller, simpler dependency.

From that foundation, zenwebp added a ground-up lossy encoder with full RD
optimization, a redesigned streaming decoder, SIMD acceleration via
[archmage](https://crates.io/crates/archmage) /
[magetypes](https://crates.io/crates/magetypes) (and
[safe_unaligned_simd](https://crates.io/crates/safe_unaligned_simd)), animation
encoding, and extensive optimization across all pipelines to reach libwebp feature
and performance parity.

- **[libwebp](https://chromium.googlesource.com/webm/libwebp)** —
  reference implementation (James Zern and contributors).
  Our lossy encoder follows libwebp's algorithms for RD
  optimization, trellis quantization, and mode selection. The WebP format
  comes from the WebM project — see the reference implementation.
- **Claude** (Anthropic) — AI-assisted development.

Contributions are welcome — please open an issue or pull request. Code review is
recommended for production use.

## License & Support
Dual-licensed:
[AGPL-3.0](https://github.com/imazen/zenwebp/blob/main/LICENSE-AGPL3) or
[commercial](https://github.com/imazen/zenwebp/blob/main/LICENSE-COMMERCIAL).

I've maintained and developed open-source image server software — and the 40+
library ecosystem it depends on — full-time since 2011. Fifteen years of
continual maintenance, backwards compatibility, support, and the (very rare)
security patch. That kind of stability requires sustainable funding, and
dual-licensing is how we make it work without venture capital or rug-pulls.
Support sustainable and secure software; swap patch tuesday for patch leap-year.

[Our open-source products](https://www.imazen.io/open-source)

**Your options:**

- **Startup license** — $1 if your company has under $1M revenue and fewer
  than 5 employees. [Get a key →](https://www.imazen.io/pricing)
- **Commercial subscription** — Governed by the Imazen Site-wide Subscription
  License v1.1 or later. Apache 2.0-like terms, no source-sharing requirement.
  Sliding scale by company size.
  [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL v3** — Free and open. Share your source if you distribute.

See [LICENSE-COMMERCIAL](https://github.com/imazen/zenwebp/blob/main/LICENSE-COMMERCIAL)
for details.

Upstream code from [image-rs/image-webp](https://github.com/image-rs/image-webp) is
licensed under MIT OR Apache-2.0 (texts in `upstream-notices/`). Our additions and improvements are dual-licensed
(AGPL-3.0 or commercial) as above. Versions 0.1.x–0.3.x of zenwebp were MIT OR
Apache-2.0.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · **zenwebp** · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zenpsy-api] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zenpsy-api]: https://github.com/imazen/zenpixels
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
