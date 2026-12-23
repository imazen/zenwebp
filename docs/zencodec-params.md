# zencodec Parameter & Operating-Point Guide

`zenwebp` implements the `zencodec 0.2` unified parameter and operating-point
contract (`EncodeParams`, `CustomCodecParams`, `OperatingPoint`, `Effort`,
`DecodeComplexity`, `Fidelity`, and `DecodeParams`) with no Cargo feature flag required.

Implementation: `src/codec/operating_point.rs`, `src/codec/encode.rs`, `src/codec/decode.rs`,
`src/codec/streaming.rs`, `src/codec/animation_encode.rs`.

## Quick Start

### Per-request `EncodeParams` + `WebpCustomParams`

```rust
use zencodec::encode::{
    ConflictPolicy, DecodeComplexity, Effort, EncodeParams, EncoderConfig, Fidelity,
};
use zencodec::estimate::ImageCharacteristics;
use zenpixels::PixelFormat;
use zenwebp::zencodec::{WebpCustomParams, WebpEncoderConfig};

let params = EncodeParams::new()
    .with_fidelity(Fidelity::ssim2(82.0))
    .with_effort(Effort::work_per_megapixel(100))
    .with_decode_complexity(DecodeComplexity::Fast)
    .with_alpha_quality(90.0)
    .with_custom(WebpCustomParams::new().with_sns_strength(40))
    .with_conflict_policy(ConflictPolicy::SnapToSupported);

// Apply atomically to a template config:
let config = params.apply(WebpEncoderConfig::lossy())?;

// Or inspect the resolved operating point before encoding:
let image = ImageCharacteristics::new(1920, 1080, PixelFormat::RGBA8_SRGB);
let point = WebpEncoderConfig::lossy().try_resolve_operating_point_with(&params, &image)?;
assert_eq!(point.effective_native_effort(), Some(4));
assert!(point.resolved_fingerprint().is_some());
```

### Type-erased replay (`OperatingPoint::apply_to_params`)

`OperatingPoint` carries a replay-safe `WebpCustomParams` payload (`resolved_custom`)
and a byte-identity fingerprint (`resolved_fingerprint`) computed by
`encoder::resolved_state::fingerprint`. Replaying `point.apply_to_params(&base)` through
either concrete `WebpEncoderConfig` or an erased `DynEncoderConfig` / `CodecSet`
reproduces the exact resolved native settings (including VP8/VP8L mode, rate-control
targets, alpha effort, and `__expert` custom `SharpYuvConfig`) without re-running
external content analysis.

### Per-request `DecodeParams`

```rust
use zencodec::OrientationHint;
use zencodec::decode::{DecodeParams, DecoderConfig};
use zenpixels::PixelRect;
use zenwebp::zencodec::WebpDecoderConfig;

let params = DecodeParams::new()
    .with_prefer_streaming(true)
    .with_crop_hint(PixelRect::new(32, 16, 256, 256))
    .with_orientation(OrientationHint::Correct)
    .with_start_frame_index(0);

let config = params.apply_config(WebpDecoderConfig::new());
let job = params.apply_job(config.job());
```

---

## Supported Axes

### `Fidelity`

| Request | Behavior | `ConflictPolicy::Strict` |
|---|---|---|
| `Fidelity::Lossless` | Selects VP8L lossless (`near_lossless = 100` enforced; conflicts with `near_lossless < 100`). | Accepted |
| `Fidelity::codec_quality(q)` | Sets WebP's native VP8 quality dial directly (`0.0..=100.0`, no cross-codec remap; matches `WebpCustomParams::with_native_quality`). Callers wanting libjpeg-turbo SSIM2 parity can use `WebpEncoderConfig::with_calibrated_quality(q)` explicitly. | Accepted |
| `Fidelity::ssim2(s)` | Maps via measured inverse table (`SSIM2_TO_Q`, 600-image sweep) to native VP8 quality; reports `Fidelity::codec_quality(q)`. | `Substituted` (snaps under `SnapToSupported`) |
| `Fidelity::butteraugli(d)` | Maps via measured inverse table (`BUTTER_MAX_TO_Q`, butteraugli max-norm) to native VP8 quality; reports `Fidelity::codec_quality(q)`. | `Substituted` (snaps under `SnapToSupported`) |
| `Fidelity::zensim_a(s)` | Maps via measured inverse table (`ZENSIM_A_TO_Q`, 51-image CID22-512 + gb82-sc `ZensimProfile::A` sweep) to native VP8 quality; reports `Fidelity::codec_quality(q)`. | `Substituted` (snaps under `SnapToSupported`) |
| `Fidelity::zensim_b(s)` | No `ZensimProfile::B` model exists yet in `zensim 0.3`; keeps the active lossy quality dial. | `Substituted` |

### `Effort`

| Request | VP8 (lossy) | VP8L (lossless) |
|---|---|---|
| `Effort::Fixed(0.0..=1.0)` | Maps linearly to `method 0..=6` | Maps linearly to `method 0..=6` |
| `Effort::Fixed(>1.0..=1.5)` (`ARCHIVAL`) | Unsupported (clamps to `1.0` under `SnapToSupported`) | Exhaustive transform search (`method = 6, quality = 100`, up to 8 candidate tries) |
| `Effort::Adaptive(base)` | Deterministic scaling by `width * height * frame_count` anchored at `1 MP` | Deterministic scaling by `width * height * frame_count` anchored at `1 MP` |
| `Effort::Work(WorkBudget)` | Calibrated deterministic `PerImage` / `PerMegapixel` budget (`[36, 38, 42, 88, 96, 106, 230]` units/MP for `m0..=6`, exact `u128` comparison) | Calibrated deterministic `PerImage` / `PerMegapixel` budget (`[120, 510, 720, 800, 820, 2790, 2800]` units/MP for `m0..=6`, `23_880` units/MP for `ARCHIVAL`) |
| `Effort::CodecSpecific(0..=6)` | Direct native `method 0..=6` | Direct native `method 0..=6` |
| Legacy `generic_effort(0..=10)` | Maps `(e * 6) / 10` to `method 0..=6` (conflict-checked against `effort`) | Maps `(e * 6) / 10` to `method 0..=6` |

For animations, `AnimationFrameEncoder::begin(width, height, descriptor, frame_count)`
validates the canvas, pixel format, and declared frame count upfront and forwards
`frame_count` into `Effort::Adaptive` and `Effort::Work` resolution so the encoded frames
match `OperatingPoint` resolved with `ImageCharacteristics::with_frame_count(n)`
byte-for-byte. Undeclared streaming animations (no `begin()` or `frame_count = None`)
fall back to single-frame (`frame_count = 1`) effort resolution.

### `DecodeComplexity`, `decode_cost`, and `relative_file_size`

| Mode | Advertised Options | Effect |
|---|---|---|
| VP8 (default) | `Fastest`, `Fast`, `Normal \| Unconstrained` | `Fast` sets `filter_strength = 0`; `Fastest` sets `filter_strength = 0, segments = 1`. |
| VP8 (`filter_strength = 0` or `segments = 1` already pinned) | Collapses duplicate tiers into aliases on remaining options | Preserves pinned template tools; honors `ConflictPolicy`. |
| VP8 (`Preset::Auto`) | `Normal \| Unconstrained` only | Requesting `Fast`/`Fastest` conflicts with `Preset::Auto` and either errors (`Strict`) or switches to `Preset::Default` per policy. |
| VP8L | `Normal \| Unconstrained` only | Single profile (`m0` emits more raw literals and decodes slower than `m4`, so VP8L has no faster decode tier; `Fast`/`Fastest` snap under `SnapToSupported`, error otherwise). |

- **`OperatingPoint::decode_cost()`:** Calibrated via interleaved `zenbench` on `zenwebp`
  vs baseline 4:2:0 JPEG (`1.0`) across CID22-512 photos and gb82-sc graphics
  (Photo: VP8 Normal `3.0`, Fast/Fastest `2.7`, VP8L `4.6`; Graphic: VP8 Normal `1.9`,
  Fast `1.7`, Fastest `1.8`, VP8L `1.8`; Mixed/unknown: VP8 Normal `2.5`, Fast/Fastest
  `2.2`, VP8L `3.2`).
- **`OperatingPoint::relative_file_size()`:** Populated across all VP8 methods `m0..=6`
  × decode complexity tools (anchored at `1.0 = m4` default tools) and all VP8L methods
  `m0..=6` + `Effort::ARCHIVAL` (`m6 q100`, anchored at `1.0 = m4 q75`), broken out by
  `ContentClass::Photo`, `Graphic`/`Text`, and `Mixed`.

### `WebpCustomParams` (`impl CustomCodecParams`)

| Field | Mode | Range / Notes |
|---|---|---|
| `with_lossless(bool)` | VP8 & VP8L | Explicitly select VP8L (`true`) or VP8 (`false`), enabling VP8L `near_lossless < 100` from a lossy template without conflicting with `Fidelity::Lossless`; conflict-checked against `Fidelity` |
| `with_method(u8)` | VP8 & VP8L | `0..=6`; conflict-checked against `Effort` / `generic_effort` |
| `with_native_quality(u8)` | VP8 & VP8L | `0..=100`; conflict-checked against `Fidelity` on VP8 and archival `q = 100` on VP8L |
| `with_preset(Preset)` | VP8 | Content preset (`Default`, `Picture`, `Photo`, `Drawing`, `Icon`, `Text`, `Auto`) |
| `with_sns_strength(u8)` | VP8 | `0..=100` |
| `with_filter_strength(u8)` | VP8 | `0..=100`; conflict-checked against restricted `DecodeComplexity` |
| `with_filter_sharpness(u8)` | VP8 | `0..=7` |
| `with_segments(u8)` | VP8 | `1..=4`; conflict-checked against `DecodeComplexity::Fastest` |
| `with_target_size(u32)` | VP8 & VP8L | Target output size in bytes (`0` disables rate control) |
| `with_target_psnr(f32)` | VP8 | Target PSNR in dB (`0.0` disables; finite and `>= 0.0` required; canonicalized for `Eq`) |
| `with_alpha_effort(u8)` | VP8 | Alpha plane compression effort (`0..=6`) |
| `with_sharp_yuv(bool)` / `with_sharp_yuv_setting(SharpYuvSetting)` | VP8 | Requires `--features __expert`; preserves [`SharpYuvConfig`](../src/encoder/config.rs) across `OperatingPoint` replay |
| `with_near_lossless(u8)` | VP8L | `0..=100` (`100` = off); conflicts with `Fidelity::Lossless` when `< 100` |
| `with_exact(bool)` | VP8L | Preserve RGB channels under fully transparent pixels |

Setting VP8-only fields on a VP8L config (or VP8L-only fields on a VP8 config) returns
`EncodeParamsError::UnsupportedKnob` under `Strict` / `PreferCustom`, or records
`ResolutionAdjustment::IgnoredUnsupported` under `PreferStandard` / `SnapToSupported`.

### Other Standard Knobs & `DecodeParams`

- **`alpha_quality`:** Supported on VP8 (`0.0..=100.0`, rounded to `u8`); rejected on VP8L under `Strict`, ignored otherwise.
- **`prefer_streaming` (encode):** `WebpEncoderConfig::prefers_streaming()` returns `Some(false)`. `EncodeParams::prefer_streaming(false)` is accepted cleanly with zero adjustments (`point.is_exact()`); `Some(true)` remains advisory and records `IgnoredUnsupported { axis: Streaming }` (WebP buffers full raster until `finish`).
- **External analysis (`--features analyzer`):** When `ImageCharacteristics` attaches a `zenanalyze_api::OwnedOffer` containing the classifier features and `Preset::Auto` is active on an RGB8/RGBA8 still image, `try_resolve_operating_point` freezes the classified preset and `(sns, filter, sharpness, segments)` tuple directly into the resolved `OperatingPoint`.
- **`DecodeParams`:**
  - `prefer_streaming`: `WebpDecoderConfig::with_prefer_streaming(bool)` / `prefers_streaming()` defaults to `Some(true)` (native strip streaming on `streaming_decoder` and direct-to-sink `push_decoder`); `false` opts into full-frame decode with 0-bit identical pixels.
  - `crop_hint`: Honored in source coordinates (before EXIF orientation) across `output_info()` (`OutputInfo::crop_applied`), `decoder()`, `push_decoder()`, and `streaming_decoder()`. Static lossy VP8 decodes use early macroblock-row termination (skipping all macroblock rows below `crop.y + crop.height` and avoiding full-frame output allocations). `animation_frame_decoder` continues to yield full-canvas frames.
  - `orientation`: `Preserve` / `Correct` / `Ignore` / `ExactTransform` / `CorrectAndTransform`.
  - `start_frame_index`: Seeks/skips animation frames before yielding.

---

## Remaining Upstream / Future Items

- **`Fidelity::zensim_b(s)`:** Pending release of `ZensimProfile::B` in a future `zensim` crate version; currently falls back honestly to the active lossy quality dial (`Substituted`).
- **Codec-specific decode params (`upsampling`, `dithering_strength`):** Pending a `CustomDecodeParams` extension on `zencodec::decode::DecodeParams` upstream; currently configured on `WebpDecoderConfig::with_upsampling` / `with_dithering_strength`.
