# zencodec Parameter & Operating-Point Guide

`zenwebp 0.5.0` implements the `zencodec 0.2` unified parameter and operating-point
contract (`EncodeParams`, `CustomCodecParams`, `OperatingPoint`, `Effort`,
`DecodeComplexity`, `Fidelity`, and `DecodeParams`) with no Cargo feature flag required.

Implementation: `src/codec/operating_point.rs`, `src/codec/encode.rs`, `src/codec/decode.rs`.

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
    .with_effort(Effort::Fixed(0.5))
    .with_decode_complexity(DecodeComplexity::Fast)
    .with_alpha_quality(90.0)
    .with_custom(WebpCustomParams::new().with_sns_strength(40))
    .with_conflict_policy(ConflictPolicy::SnapToSupported);

// Apply atomically to a template config:
let config = params.apply(WebpEncoderConfig::lossy())?;

// Or inspect the resolved operating point before encoding:
let image = ImageCharacteristics::new(1920, 1080, PixelFormat::RGBA8_SRGB);
let point = WebpEncoderConfig::lossy().try_resolve_operating_point_with(&params, &image)?;
assert_eq!(point.effective_native_effort(), Some(3));
assert!(point.resolved_fingerprint().is_some());
```

### Type-erased replay (`OperatingPoint::apply_to_params`)

`OperatingPoint` carries a replay-safe `WebpCustomParams` payload (`resolved_custom`)
and a byte-identity fingerprint (`resolved_fingerprint`) computed by
`encoder::resolved_state::fingerprint`. Replaying `point.apply_to_params(&base)` through
either concrete `WebpEncoderConfig` or an erased `DynEncoderConfig` / `CodecSet`
reproduces the exact resolved native settings without double-calibrating quality or
re-running external content analysis.

### Per-request `DecodeParams`

```rust
use zencodec::OrientationHint;
use zencodec::decode::{DecodeParams, DecoderConfig};
use zenwebp::zencodec::WebpDecoderConfig;

let params = DecodeParams::new()
    .with_orientation(OrientationHint::Correct)
    .with_start_frame_index(0);

let config = params.apply_config(WebpDecoderConfig::new());
let job = params.apply_job(config.job());
```

---

## Supported Axes (`0.5.0`)

### `Fidelity`

| Request | Behavior in `0.5.0` | `ConflictPolicy::Strict` |
|---|---|---|
| `Fidelity::Lossless` | Selects VP8L lossless (`near_lossless = 100` enforced; conflicts with `near_lossless < 100`). | Accepted |
| `Fidelity::codec_quality(q)` | Selects VP8 lossy via `calibrated_webp_quality(q)` (libjpeg-turbo SSIM2 remap); replay from `OperatingPoint` bypasses double-remap. *(See Gap #1 below.)* | Accepted |
| `Fidelity::ssim2(s)` | Maps via measured inverse table (`SSIM2_TO_Q`, 600-image 2026-06-23 sweep) to native VP8 quality; reports `Fidelity::codec_quality(q)`. | `Substituted` (snaps under `SnapToSupported`) |
| `Fidelity::butteraugli(d)` | Maps via measured inverse table (`BUTTER_MAX_TO_Q`, butteraugli max-norm) to native VP8 quality; reports `Fidelity::codec_quality(q)`. | `Substituted` (snaps under `SnapToSupported`) |
| `Fidelity::zensim_a(s)` / `zensim_b(s)` | Not yet calibrated — hits wildcard fallback keeping the template's current quality. *(See Gap #2 below.)* | `Substituted` |

### `Effort`

| Request | VP8 (lossy) | VP8L (lossless) |
|---|---|---|
| `Effort::Fixed(0.0..=1.0)` | Maps linearly to `method 0..=6` | Maps linearly to `method 0..=6` |
| `Effort::Fixed(>1.0..=1.5)` (`ARCHIVAL`) | Unsupported (clamps to `1.0` under `SnapToSupported`) | Exhaustive transform search (`method = 6, quality = 100`, up to 8 candidate tries) |
| `Effort::Adaptive(base)` | Deterministic per-raster scaling anchored at `1 MP` (`resolve_adaptive`) | Deterministic per-raster scaling anchored at `1 MP` |
| `Effort::CodecSpecific(0..=6)` | Direct native `method 0..=6` | Direct native `method 0..=6` |
| `Effort::Work(WorkBudget)` | Unsupported (`EffortError::Unsupported`) | Unsupported (`EffortError::Unsupported`) |
| Legacy `generic_effort(0..=10)` | Maps `(e * 6) / 10` to `method 0..=6` (conflict-checked against `effort`) | Maps `(e * 6) / 10` to `method 0..=6` |

### `DecodeComplexity`

| Mode | Advertised Options | Effect |
|---|---|---|
| VP8 (default) | `Fastest`, `Fast`, `Normal \| Unconstrained` | `Fast` sets `filter_strength = 0`; `Fastest` sets `filter_strength = 0, segments = 1`. |
| VP8 (`filter_strength = 0` or `segments = 1` already pinned) | Collapses duplicate tiers into aliases on remaining options | Preserves pinned template tools; honors `ConflictPolicy`. |
| VP8 (`Preset::Auto`) | `Normal \| Unconstrained` only | Requesting `Fast`/`Fastest` conflicts with `Preset::Auto` and either errors (`Strict`) or switches to `Preset::Default` per policy. |
| VP8L | `Normal \| Unconstrained` only | Single profile (`Fast`/`Fastest` snap under `SnapToSupported`, error otherwise). |

### `WebpCustomParams` (`impl CustomCodecParams`)

| Field | Mode | Range / Notes |
|---|---|---|
| `with_method(u8)` | VP8 & VP8L | `0..=6`; conflict-checked against `Effort` / `generic_effort` |
| `with_native_quality(u8)` | VP8 & VP8L | `0..=100`; conflict-checked against `Fidelity` on VP8 and archival `q = 100` on VP8L |
| `with_preset(Preset)` | VP8 | Content preset (`Default`, `Picture`, `Photo`, `Drawing`, `Icon`, `Text`, `Auto`) |
| `with_sns_strength(u8)` | VP8 | `0..=100` |
| `with_filter_strength(u8)` | VP8 | `0..=100`; conflict-checked against restricted `DecodeComplexity` |
| `with_filter_sharpness(u8)` | VP8 | `0..=7` |
| `with_segments(u8)` | VP8 | `1..=4`; conflict-checked against `DecodeComplexity::Fastest` |
| `with_sharp_yuv(bool)` | VP8 | Requires `--features __expert` |
| `with_near_lossless(u8)` | VP8L | `0..=100` (`100` = off); conflicts with `Fidelity::Lossless` when `< 100` |
| `with_exact(bool)` | VP8L | Preserve RGB channels under fully transparent pixels |

Setting VP8-only fields on a VP8L config (or VP8L-only fields on a VP8 config) returns
`EncodeParamsError::UnsupportedKnob` under `Strict` / `PreferCustom`, or records
`ResolutionAdjustment::IgnoredUnsupported` under `PreferStandard` / `SnapToSupported`.

### Other Standard Knobs & `DecodeParams`

- **`alpha_quality`:** Supported on VP8 (`0.0..=100.0`, rounded to `u8`); rejected on VP8L under `Strict`, ignored otherwise.
- **`prefer_streaming` (encode):** Always records `IgnoredUnsupported` in `0.5.0` (WebP buffers full raster until `finish`).
- **External analysis (`--features analyzer`):** When `ImageCharacteristics` attaches a `zenanalyze_api::OwnedOffer` containing the classifier features and `Preset::Auto` is active on an RGB8/RGBA8 still image, `try_resolve_operating_point` freezes the classified preset and `(sns, filter, sharpness, segments)` tuple directly into the resolved `OperatingPoint`.
- **`DecodeParams`:** Honors `orientation` (`Preserve` / `Correct` / `Ignore`) and `start_frame_index`.

---

## Known Gaps & Planned Improvements

The following gaps were audited against `zencodec 0.2.0` at `0.5.0` release time and are
tracked for upcoming `0.5.x` / `0.6.0` work:

1. **`Fidelity::codec_quality(q)` scale mismatch (`src/codec/encode.rs`):**
   `with_fidelity(Fidelity::codec_quality(q))` currently routes through `calibrated_webp_quality(q)`
   (libjpeg-turbo SSIM2 remap) rather than WebP's native quality dial, causing `resolved_target_fidelity()`
   to disagree with `OperatingPoint::effective_fidelity()` and causing `Fidelity::codec_quality(q)` +
   `WebpCustomParams::native_quality(q)` to conflict under `Strict`.
2. **`Fidelity::zensim_a` and `Fidelity::zensim_b` uncalibrated (`src/codec/encode.rs`):**
   Both fall through to the wildcard arm (keeping template default `q = 75`). Add measured
   `ZENSIM_A_TO_Q` (from the `2026-12-10` sweep) and `ZENSIM_B_TO_Q` (once `zensim 0.3` ships).
3. **`decode_cost` inversion & stale pre-#125 measurements (`src/codec/operating_point.rs`):**
   `VP8_FAST` advertises `2.2` while `VP8_FASTEST` advertises `2.3` (higher than `Fast`), and
   all `decode_cost` constants predate PR `#125`'s decoder overhaul. Re-measure VP8 tiers and
   evaluate whether VP8L has a genuine `Fast` tier relative to baseline 4:2:0 JPEG (`1.0`).
4. **`prefer_streaming(false)` false warning (`src/codec/operating_point.rs`):**
   Currently any `Some(bool)` emits `IgnoredUnsupported`; `Some(false)` matches WebP's buffered
   behavior and should be accepted cleanly.
5. **Narrow `OperatingPoint::relative_file_size()` coverage (`src/codec/operating_point.rs`):**
   Currently returns `None` for any `method != 4`, `q` outside `50..=90`, non-default `Preset`,
   `sns_strength != 50`, or VP8L outside `m4 q75`. Populate across `m0..m6` + VP8L archival
   from the `2026-12-10` multi-metric sweep so `enumerate_operating_points` / `select_encode_params`
   can compare full size/speed frontiers.
6. **`Effort::Work(WorkBudget)` unimplemented (`src/codec/operating_point.rs`):**
   `heuristics::estimate_encode` already models per-method cost; map `PerImage` / `PerMegapixel`
   deterministically onto the highest method `0..=6` (or VP8L archival) within budget and set
   `.with_work_budget(true)`.
7. **Missing native knobs on `WebpCustomParams`:**
   Add `target_size`, `target_psnr`, `alpha_effort`, and an explicit VP8/VP8L mode toggle (so
   VP8L `near_lossless < 100` can be requested from a lossy template via `EncodeParams` without
   conflicting with `Fidelity::Lossless`). Preserve non-default `SharpYuvConfig` on replay under
   `__expert`.
8. **`DecodeParams` coverage (`src/codec/decode.rs`):**
   Wire `WebpDecoderConfig::with_prefer_streaming` / `prefers_streaming` (backing `push_decoder` /
   `streaming_decoder`), implement early macroblock-row stop for `crop_hint` on VP8 decodes, and
   expose `upsampling` / `dithering_strength` once `zencodec` adds custom decode params.
9. **Animation `Effort::Adaptive` frame-count handling (`src/codec/operating_point.rs`):**
   `resolve_adaptive` currently ignores `image.frame_count()` when `> 1`; use known frame counts
   when declared via `ImageCharacteristics` or `AnimationFrameEncoder::begin(..., Some(n))`.
