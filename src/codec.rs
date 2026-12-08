//! zencodec trait implementations for zenwebp.
//!
//! Provides [`WebpEncoderConfig`] and [`WebpDecoderConfig`] types that implement
//! the 4-layer trait hierarchy from zencodec, wrapping the native zenwebp API.
//!
//! The native API remains untouched — this is a thin adapter layer.
//!
//! # Trait mapping
//!
//! | zencodec | zenwebp adapter |
//! |----------------|-----------------|
//! | `EncoderConfig` | [`WebpEncoderConfig`] |
//! | `EncodeJob` | [`WebpEncodeJob`] |
//! | `Encoder` | [`WebpEncoder`] |
//! | `RowEncoder` | [`WebpRowEncoder`] |
//! | `AnimationFrameEncoder` | [`WebpAnimationFrameEncoder`] |
//! | `DecoderConfig` | [`WebpDecoderConfig`] |
//! | `DecodeJob<'a>` | [`WebpDecodeJob`] |
//! | `Decode` | [`WebpDecoder`] |
//! | `AnimationFrameDecoder` | [`WebpAnimationFrameDecoder`] |

mod byte_stride;
mod operating_point;

pub use operating_point::WebpCustomParams;

use alloc::borrow::Cow;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::decode::{AnimationFrame, DecodeOutput, OutputInfo, OwnedAnimationFrame, SinkError};
use zencodec::encode::{
    DecodeComplexity, DecodeComplexityError, DecodeComplexityOption, Effort, EffortError,
    EffortSupport, EncodeOutput, EncodeParams, EncodeParamsError, OperatingPoint,
};
use zencodec::estimate::ImageCharacteristics;
use zencodec::{
    ImageFormat, ImageInfo, ImageSequence, Metadata, Orientation, OrientationHint, ResourceLimits,
    UnsupportedOperation,
};
use zenpixels::{
    AlphaMode, ChannelOrder, ColorSpace, PixelBuf, PixelFormat, PixelView, SampleLayout,
    SampleType, SignalRange, Transfer,
};

use crate::encoder::config::EncoderConfig;
use crate::mux::{AnimationConfig, AnimationDecoder, AnimationEncoder, MuxError};
use crate::{DecodeConfig, DecodeError, DecodeRequest, EncodeError, EncodeRequest, PixelLayout};

/// Convert the public [`zencodec::resources::AllocPreference`] into the decoder-internal
/// [`crate::decoder::alloc_util::AllocPreference`] mirror.
///
/// This is the single boundary where the optional `zencodec` policy crosses
/// into the codec-agnostic decoder. The native decode API never reaches here,
/// so it always sees [`CodecDefault`](crate::decoder::alloc_util::AllocPreference::CodecDefault).
#[inline]
fn alloc_pref_from_zencodec(
    pref: zencodec::resources::AllocPreference,
) -> crate::decoder::alloc_util::AllocPreference {
    use crate::decoder::alloc_util::AllocPreference as Internal;
    match pref {
        zencodec::resources::AllocPreference::Fallible => Internal::Fallible,
        zencodec::resources::AllocPreference::Infallible => Internal::Infallible,
        // CodecDefault and any future #[non_exhaustive] variant → defer to the
        // per-site default.
        _ => Internal::CodecDefault,
    }
}

// ── Error envelope bridges (Pattern B) ───────────────────────────────────────
//
// The zencodec trait impls below surface `At<zencodec::CodecError>` — the
// codec-agnostic envelope — so a generic consumer recovers the
// [`ErrorCategory`](zencodec::ErrorCategory) **and** the codec name *through
// `Dyn*` dispatch*. Once a result is erased to a `BoxedError`
// (`Box<dyn Error + Send + Sync>`), the concrete native error is no longer
// downcastable, so a native `type Error` would lose its category; the envelope
// is a single concrete type a consumer can recover after any erasure.
//
// The native [`EncodeError`] / [`DecodeError`] stay as the *detail* and the
// *category source*: [`CodecError::of`](zencodec::CodecError::of) reads both the
// category and `codec_name()` (`Some("zenwebp")`) from the value and keeps the
// `At` location trace on the outside.
//
// Only `EncodeError` and `DecodeError` flow out of a zencodec trait method, so
// only they need a bridge: `MuxError` is mapped to `EncodeError` before it exits,
// `ValidationError` is config-only (not on any trait path), and `ProbeError` is
// discarded on the `source_encoding_details` probe.
//
// Two conversion shapes appear below:
// - A **bare** native value (`EncodeError::from(op)`) → these `From` impls give a
//   plain `.into()` / `?` (used by the `reject` / policy-decline stubs).
// - An **already-located** `At<native>` (the common case: every `at!(...)` site
//   and every helper that returns `At<native>`) → converted explicitly with
//   [`CodecError::of`](zencodec::CodecError::of), which keeps the existing `at!`
//   location trace on the *outside* as `At<CodecError>`. `At` is a foreign,
//   non-`#[fundamental]` type, so `From<At<native>> for At<CodecError>` is
//   forbidden by the orphan rule — hence the explicit `.map_err(CodecError::of)`
//   rather than a blanket `?`.

impl From<EncodeError> for At<zencodec::CodecError> {
    #[track_caller]
    fn from(e: EncodeError) -> Self {
        use whereat::ErrorAtExt;
        zencodec::CodecError::of(e.start_at())
    }
}

impl From<DecodeError> for At<zencodec::CodecError> {
    #[track_caller]
    fn from(e: DecodeError) -> Self {
        use whereat::ErrorAtExt;
        zencodec::CodecError::of(e.start_at())
    }
}

/// Bridge a decode-sink error into the same envelope used by native decode.
fn wrap_sink_to_codec(e: SinkError) -> At<zencodec::CodecError> {
    zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))
}

// ── Encoding ────────────────────────────────────────────────────────────────

/// WebP encoder configuration implementing [`zencodec::encode::EncoderConfig`].
///
/// Wraps the native [`EncoderConfig`] and resolves zencodec parameter requests
/// for VP8 and VP8L. Both use methods 0–6. Adaptive effort selects a method
/// from raster dimensions. VP8L's archival stop selects method 6 at quality
/// 100, which searches all viable transform configurations.
///
/// VP8 offers filter-off decode profiles, optionally with segmentation
/// disabled, alongside its unrestricted profile. VP8L has a single
/// unrestricted profile. Row jobs accept strips and emit at finish.
///
/// ```
/// use zencodec::encode::{DecodeComplexity, Effort, EncodeParams};
/// use zenwebp::zencodec::{WebpCustomParams, WebpEncoderConfig};
///
/// let params = EncodeParams::new()
///     .with_effort(Effort::Fixed(0.5))
///     .with_decode_complexity(DecodeComplexity::Fast)
///     .with_custom(WebpCustomParams::new().with_sns_strength(40));
/// let encoder = params.apply(WebpEncoderConfig::lossy())?;
/// assert_eq!(encoder.inner().as_lossy().unwrap().method, 3);
/// # Ok::<(), zencodec::encode::EncodeParamsError>(())
/// ```
#[derive(Clone, Debug)]
pub struct WebpEncoderConfig {
    inner: EncoderConfig,
    /// Trait-level effort (0-10 signed scale).
    trait_effort: Option<i32>,
    effort_request: Option<Effort>,
    decode_request: Option<DecodeComplexity>,
    /// Trait-level calibrated quality (0.0-100.0).
    trait_quality: Option<f32>,
}

impl WebpEncoderConfig {
    /// Create a lossy encoder config with defaults.
    #[must_use]
    pub fn lossy() -> Self {
        Self {
            inner: EncoderConfig::new_lossy(),
            trait_effort: None,
            effort_request: None,
            decode_request: None,
            trait_quality: None,
        }
    }

    /// Create a lossless encoder config with defaults.
    #[must_use]
    pub fn lossless() -> Self {
        Self {
            inner: EncoderConfig::new_lossless(),
            trait_effort: None,
            effort_request: None,
            decode_request: None,
            trait_quality: None,
        }
    }

    /// Create from a preset with the given quality.
    #[must_use]
    pub fn with_preset(preset: crate::Preset, quality: f32) -> Self {
        Self {
            inner: EncoderConfig::with_preset(preset, quality),
            trait_effort: None,
            effort_request: None,
            decode_request: None,
            trait_quality: None,
        }
    }

    /// Set encoding quality (0.0 = smallest, 100.0 = best).
    #[must_use]
    pub fn with_quality(mut self, quality: f32) -> Self {
        self.inner = self.inner.with_quality(quality);
        self
    }

    /// Set quality/speed tradeoff (0-10, mapped to WebP method 0-6).
    #[must_use]
    pub fn with_effort_u32(self, effort: u32) -> Self {
        let method = ((effort as u64 * 6) / 10).min(6) as u8;
        self.with_method(method)
    }

    /// Enable or disable lossless encoding (inherent method).
    #[must_use]
    pub fn with_lossless_mode(mut self, lossless: bool) -> Self {
        if self.inner.is_lossless() != lossless {
            self.decode_request = None;
            if !lossless
                && self
                    .effort_request
                    .is_some_and(operating_point::is_archival)
            {
                self.effort_request = None;
            }
        }
        self.inner = self.inner.with_lossless(lossless);
        self
    }

    /// Set alpha plane quality (0.0-100.0).
    #[must_use]
    pub fn with_alpha_quality_value(mut self, quality: f32) -> Self {
        let aq = quality.clamp(0.0, 100.0) as u8;
        match &mut self.inner {
            EncoderConfig::Lossy(cfg) => cfg.alpha_quality = aq,
            EncoderConfig::Lossless(cfg) => cfg.alpha_quality = aq,
        }
        self
    }

    /// Enable sharp YUV conversion (lossy only). Expert-only — see
    /// [`crate::InternalParams`].
    #[cfg(feature = "__expert")]
    #[must_use]
    pub fn with_sharp_yuv(mut self, enable: bool) -> Self {
        self.inner = self.inner.with_sharp_yuv(enable);
        self
    }

    /// Set SNS strength (lossy only, 0-100).
    #[must_use]
    pub fn with_sns_strength(mut self, strength: u8) -> Self {
        self.inner = self.inner.with_sns_strength(strength);
        self
    }

    /// Set near-lossless preprocessing (lossless only, 0-100, 100=off).
    #[must_use]
    pub fn with_near_lossless(mut self, value: u8) -> Self {
        self.inner = self.inner.with_near_lossless(value);
        self
    }

    /// Preserve exact RGB values under fully transparent pixels (lossless only).
    ///
    /// No-op if the config is lossy.
    #[must_use]
    pub fn with_exact(mut self, exact: bool) -> Self {
        if let crate::encoder::config::EncoderConfig::Lossless(ref mut cfg) = self.inner {
            *cfg = cfg.clone().with_exact(exact);
        }
        self
    }

    /// Set filter strength (lossy only, 0-100).
    #[must_use]
    pub fn with_filter_strength(mut self, strength: u8) -> Self {
        self.inner = self.inner.with_filter_strength(strength);
        self
    }

    /// Set filter sharpness (lossy only, 0-7).
    #[must_use]
    pub fn with_filter_sharpness(mut self, sharpness: u8) -> Self {
        self.inner = self.inner.with_filter_sharpness(sharpness);
        self
    }

    /// Set target file size in bytes (lossy/lossless). 0 = disabled.
    #[must_use]
    pub fn with_target_size(mut self, bytes: u32) -> Self {
        self.inner = self.inner.with_target_size(bytes);
        self
    }

    /// Set target PSNR in dB (lossy only). 0.0 = disabled.
    #[must_use]
    pub fn with_target_psnr(mut self, psnr: f32) -> Self {
        self.inner = self.inner.with_target_psnr(psnr);
        self
    }

    /// Set number of segments (lossy only, 1-4).
    #[must_use]
    pub fn with_segments(mut self, segments: u8) -> Self {
        self.inner = self.inner.with_segments(segments);
        self
    }

    /// Set content-aware preset (lossy only).
    #[must_use]
    pub fn with_preset_value(mut self, preset: crate::Preset) -> Self {
        if let crate::encoder::config::EncoderConfig::Lossy(ref mut cfg) = self.inner {
            *cfg = cfg.clone().with_preset_value(preset);
            self.decode_request = None;
        }
        self
    }

    /// Set the native encoding method (0–6).
    #[must_use]
    pub fn with_method(mut self, method: u8) -> Self {
        self.inner = self.inner.with_method(method);
        self.effort_request = None;
        self.trait_effort = None;
        self
    }

    /// Access the underlying [`EncoderConfig`].
    #[must_use]
    pub fn inner(&self) -> &EncoderConfig {
        &self.inner
    }

    /// Mutably access the underlying [`EncoderConfig`].
    pub fn inner_mut(&mut self) -> &mut EncoderConfig {
        self.effort_request = None;
        self.trait_effort = None;
        self.decode_request = None;
        &mut self.inner
    }

    /// Set calibrated quality (0.0–100.0, libjpeg-turbo SSIMULACRA2 scale).
    #[must_use]
    pub fn with_calibrated_quality(mut self, quality: f32) -> Self {
        let clamped = quality.clamp(0.0, 100.0);
        self.trait_quality = Some(clamped);
        let native = calibrated_webp_quality(clamped);
        self.inner = self.inner.with_quality(native);
        self
    }

    /// Get calibrated quality, if set via [`with_calibrated_quality`](Self::with_calibrated_quality)
    /// or [`with_fidelity`](zencodec::encode::EncoderConfig::with_fidelity).
    pub fn calibrated_quality(&self) -> Option<f32> {
        self.trait_quality
    }

    /// Set effort (inherent convenience, delegates to trait).
    #[must_use]
    pub fn with_effort(self, effort: i32) -> Self {
        <Self as zencodec::encode::EncoderConfig>::with_generic_effort(self, effort)
    }

    /// Get the legacy generic effort (0–10), when explicitly set.
    pub fn generic_effort(&self) -> Option<i32> {
        <Self as zencodec::encode::EncoderConfig>::generic_effort(self)
    }
}

static ENCODE_DESCRIPTORS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::BGRA8_SRGB,
    PixelFormat::RGBX8_SRGB,
    PixelFormat::BGRX8_SRGB,
    PixelFormat::GRAY8_SRGB,
    PixelFormat::RGBF32_LINEAR,
    PixelFormat::RGBAF32_LINEAR,
    PixelFormat::GRAYF32_LINEAR,
];

static ENCODE_CAPABILITIES: zencodec::encode::EncodeCapabilities =
    zencodec::encode::EncodeCapabilities::new()
        .with_icc(true)
        .with_exif(true)
        .with_xmp(true)
        // WebP has no CICP carrier: color is signaled only via an embedded ICC
        // profile. Declare this explicitly so `resolve_color_emit` knows a
        // CICP-only source must synthesize an ICC rather than emit CICP. The two
        // carrier flags (`cicp_is_valid_carrier` / `cicp_safe_sole_carrier`)
        // stay at their `false` default for the same reason.
        .with_cicp(false)
        .with_stop(true)
        .with_lossy(true)
        .with_lossless(true)
        .with_animation(true)
        .with_animation_timing(true)
        .with_push_rows(true)
        .with_native_alpha(true)
        .with_effort_range(0, 10)
        .with_quality_range(0.0, 100.0)
        .with_enforces_max_pixels(true)
        .with_enforces_max_memory(true);

/// Map generic quality (libjpeg-turbo scale) to WebP native quality.
///
/// Calibrated on CID22-512 corpus (209 images) to produce the same median
/// SSIMULACRA2 as libjpeg-turbo at each quality level.
fn calibrated_webp_quality(generic_q: f32) -> f32 {
    const TABLE: &[(f32, f32)] = &[
        (5.0, 5.0),
        (10.0, 5.0),
        (15.0, 5.0),
        (20.0, 10.4),
        (25.0, 18.0),
        (30.0, 25.4),
        (35.0, 32.3),
        (40.0, 37.8),
        (45.0, 43.4),
        (50.0, 49.2),
        (55.0, 54.3),
        (60.0, 59.5),
        (65.0, 65.8),
        (70.0, 73.4),
        (72.0, 76.0),
        (75.0, 78.1),
        (78.0, 80.3),
        (80.0, 81.8),
        (82.0, 83.4),
        (85.0, 85.9),
        (87.0, 87.5),
        (90.0, 90.5),
        (92.0, 92.2),
        (95.0, 97.4),
        (97.0, 99.0),
        (99.0, 99.0),
    ];
    interp_quality(TABLE, generic_q)
}

/// Set the **native** VP8 quality dial directly, bypassing the generic→native
/// [`calibrated_webp_quality`] remap. The Fidelity metric tables were swept
/// against the native dial (`LossyConfig::with_quality`, the same entry point
/// the zenmetrics omni fleet sweep used), so a table value must reach the
/// encoder un-recalibrated; routing it through `with_generic_quality` would
/// re-apply the calibration and encode at the wrong quality.
fn set_native_quality(mut cfg: WebpEncoderConfig, q: f32) -> WebpEncoderConfig {
    let clamped = q.clamp(0.0, 100.0);
    cfg.trait_quality = Some(clamped);
    cfg.inner = cfg.inner.with_quality(clamped);
    cfg
}

/// Piecewise linear interpolation with clamping at table bounds.
fn interp_quality(table: &[(f32, f32)], x: f32) -> f32 {
    if x <= table[0].0 {
        return table[0].1;
    }
    if x >= table[table.len() - 1].0 {
        return table[table.len() - 1].1;
    }
    for i in 1..table.len() {
        if x <= table[i].0 {
            let (x0, y0) = table[i - 1];
            let (x1, y1) = table[i];
            let t = (x - x0) / (x1 - x0);
            return y0 + t * (y1 - y0);
        }
    }
    table[table.len() - 1].1
}

impl zencodec::encode::EncoderConfig for WebpEncoderConfig {
    type Error = At<zencodec::CodecError>;
    type Job = WebpEncodeJob;

    fn format() -> ImageFormat {
        ImageFormat::WebP
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        ENCODE_DESCRIPTORS
    }

    fn capabilities() -> &'static zencodec::encode::EncodeCapabilities {
        &ENCODE_CAPABILITIES
    }

    fn with_generic_effort(mut self, effort: i32) -> Self {
        let clamped = effort.clamp(0, 10);
        let method = ((clamped as u64 * 6) / 10).min(6) as u8;
        self = self.with_method(method);
        self.trait_effort = Some(clamped);
        self
    }

    fn generic_effort(&self) -> Option<i32> {
        self.trait_effort
    }

    fn try_with_effort(self, effort: Effort) -> Result<Self, EffortError> {
        self.apply_effort(effort)
    }

    fn effort(&self) -> Option<Effort> {
        self.effort_request
            .or_else(|| Some(Effort::CodecSpecific(i32::from(self.inner.get_method()))))
    }

    fn supported_efforts(&self) -> EffortSupport {
        self.effort_support()
    }

    fn try_with_decode_complexity(
        self,
        tier: DecodeComplexity,
    ) -> Result<Self, DecodeComplexityError> {
        self.apply_decode_complexity(tier)
    }

    fn decode_complexity(&self) -> Option<DecodeComplexity> {
        self.decode_request
    }

    fn supported_decode_complexities(&self) -> Cow<'static, [DecodeComplexityOption]> {
        self.decode_options()
    }

    fn try_with_params(self, params: &EncodeParams) -> Result<Self, EncodeParamsError> {
        self.configure_params(params).map(|(config, _)| config)
    }

    fn try_resolve_operating_point(
        &self,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        Ok(self.resolve_point(image, None, Vec::new()))
    }

    fn try_resolve_operating_point_with(
        &self,
        params: &EncodeParams,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        let (config, adjustments) = self.clone().configure_params(params)?;
        Ok(config.resolve_point(image, Some(params), adjustments))
    }

    /// Honor a [`Fidelity`](zencodec::encode::Fidelity) target as natively as
    /// WebP allows.
    ///
    /// - `Lossless` → VP8L lossless.
    /// - `Lossy(CodecSpecificQuality(q))` → the VP8 quality dial.
    /// - `Lossy(ApproxSsim2(s))` → the VP8 quality that *measured* SSIM2 `s` on
    ///   the omni fleet sweep (WebP has no native SSIM2 loop; reported as
    ///   `codec_quality`).
    /// - `Lossy(ApproxButteraugli(d))` → the VP8 quality that measured
    ///   butteraugli max-norm `d`.
    ///
    /// The two metric arms interpolate a measured inverse table (median over
    /// 600 images × 3 knobs × 15 q from the cvvdp-v15rc / multi-codec omni
    /// fleet sweep, 2026-06-23) rather than a linear guess — `100 − 12·d` put
    /// `d = 2.41` at quality 71, but it measures quality 95; the old SSIM2
    /// pass-through over-shot (quality 70 lands near SSIM2 81, not 70). See
    /// `benchmarks/codec_metric_to_q_2026-06-23.md`.
    ///
    /// The lossy arms switch to VP8 first (`with_lossless_mode(false)`, which
    /// preserves quality/method) so the request is honored and
    /// `resolved_target_fidelity` reports it correctly even from a
    /// lossless-configured start.
    fn with_fidelity(self, fidelity: zencodec::encode::Fidelity) -> Self {
        use zencodec::encode::{Fidelity, LossyTarget};

        // Measured metric → VP8-quality inverse tables, sorted ascending by the
        // metric. `BUTTER_MAX_TO_Q` is keyed on butteraugli max-norm distance
        // (lower = better, so quality descends); `SSIM2_TO_Q` on SSIM2 (higher =
        // better, quality ascends). Provenance above.
        const BUTTER_MAX_TO_Q: &[(f32, f32)] = &[
            (2.41, 95.0),
            (2.57, 90.0),
            (2.86, 85.0),
            (2.93, 80.0),
            (3.39, 75.0),
            (3.51, 65.0),
            (3.72, 60.0),
            (3.80, 55.0),
            (4.00, 45.0),
            (4.90, 35.0),
            (5.57, 25.0),
            (6.55, 15.0),
            (7.47, 10.0),
            (9.07, 5.0),
        ];
        const SSIM2_TO_Q: &[(f32, f32)] = &[
            (53.1, 5.0),
            (58.3, 10.0),
            (62.6, 15.0),
            (69.0, 25.0),
            (71.1, 30.0),
            (73.2, 35.0),
            (76.6, 45.0),
            (78.8, 55.0),
            (79.7, 60.0),
            (80.5, 65.0),
            (82.1, 75.0),
            (84.0, 80.0),
            (85.3, 85.0),
            (86.8, 90.0),
            (87.8, 95.0),
        ];

        match fidelity {
            Fidelity::Lossless => self.with_lossless_mode(true),
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)) => {
                self.with_lossless_mode(false).with_calibrated_quality(q)
            }
            Fidelity::Lossy(LossyTarget::ApproxSsim2(s)) => {
                let q = interp_quality(SSIM2_TO_Q, s).clamp(0.0, 100.0);
                set_native_quality(self.with_lossless_mode(false), q)
            }
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(d)) => {
                let q = interp_quality(BUTTER_MAX_TO_Q, d).clamp(0.0, 100.0);
                set_native_quality(self.with_lossless_mode(false), q)
            }
            // Unsupported metric targets keep the selected quality. Report
            // that actual fallback rather than claiming the metric or None.
            _ => {
                let mut config = self.with_lossless_mode(false);
                config
                    .trait_quality
                    .get_or_insert(config.inner.get_quality());
                config
            }
        }
    }

    fn resolved_target_fidelity(&self) -> Option<zencodec::encode::Fidelity> {
        use zencodec::encode::Fidelity;
        if matches!(self.inner, EncoderConfig::Lossless(_)) {
            Some(Fidelity::Lossless)
        } else {
            self.calibrated_quality().map(Fidelity::codec_quality)
        }
    }

    fn estimate_encode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::{ResourceEstimate, ThreadingInformation};
        let bpp = image.pixel_format().layout().bytes_per_pixel() as u8;
        // zenwebp encode is single-threaded; model it as SERIAL.
        let inner = self.resolve_inner(image);
        let e = crate::heuristics::estimate_encode(image.width(), image.height(), bpp, &inner);
        // heuristics models the encoder's working set (VmHWM marginal); the zencodec
        // convention (ResourceEstimate::conservative) is total peak = input buffer
        // (held by the caller during encode) + working, so add the input buffer.
        let input = image.uncompressed_frame_bytes();
        // Exhaustive VP8L can run eight candidate encodes serially.
        let attempts =
            if inner.is_lossless() && inner.get_method() == 6 && inner.get_quality() >= 99.5 {
                8
            } else {
                1
            };
        let time_ms = (e.time_ms * attempts as f32) as u64;
        ResourceEstimate::new(e.peak_memory_bytes.saturating_add(input), time_ms)
            .with_peak_memory_bytes_max(e.peak_memory_bytes_max.saturating_add(input))
            .with_threading(ThreadingInformation::SERIAL)
            .at_cores(compute.cores())
    }

    fn with_alpha_quality(self, quality: f32) -> Self {
        if self.inner.is_lossless() {
            self
        } else {
            self.with_alpha_quality_value(quality)
        }
    }

    fn alpha_quality(&self) -> Option<f32> {
        self.inner
            .as_lossy()
            .map(|cfg| f32::from(cfg.alpha_quality))
    }

    fn job(self) -> WebpEncodeJob {
        WebpEncodeJob {
            config: self,
            pulse: None,
            icc: None,
            exif: None,
            xmp: None,
            cicp: None,
            orientation: Orientation::Identity,
            limits: ResourceLimits::none(),
            canvas_size: None,
            loop_count: None,
            policy: None,
        }
    }
}

// ── Encode Job ──────────────────────────────────────────────────────────────

/// Per-operation WebP encode job.
pub struct WebpEncodeJob {
    config: WebpEncoderConfig,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    icc: Option<Arc<[u8]>>,
    exif: Option<Arc<[u8]>>,
    xmp: Option<Arc<[u8]>>,
    /// CICP from `Metadata::cicp`. WebP has no CICP carrier, so this never
    /// reaches the bitstream directly; it feeds `resolve_color_emit`, which may
    /// decide to synthesize an ICC profile from it (the only color carrier WebP
    /// has) when the source had no ICC of its own.
    cicp: Option<zencodec::Cicp>,
    orientation: Orientation,
    limits: ResourceLimits,
    canvas_size: Option<(u32, u32)>,
    loop_count: Option<Option<u32>>,
    policy: Option<zencodec::encode::EncodePolicy>,
}

fn minimal_orientation_exif(orientation: Orientation) -> Vec<u8> {
    let mut buf = Vec::with_capacity(26);
    buf.extend_from_slice(b"II"); // little-endian TIFF
    buf.extend_from_slice(&42u16.to_le_bytes()); // classic TIFF magic
    buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
    buf.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD0 entry
    buf.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
    buf.extend_from_slice(&3u16.to_le_bytes()); // SHORT
    buf.extend_from_slice(&1u32.to_le_bytes()); // count = 1
    buf.extend_from_slice(&u16::from(orientation.to_exif()).to_le_bytes()); // inline value
    buf.extend_from_slice(&0u16.to_le_bytes()); // inline pad
    buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD offset = 0
    buf
}

fn upsert_classic_tiff_orientation(data: &[u8], orientation: Orientation) -> Option<Vec<u8>> {
    use zencodec::exif::{ByteOrder, ClassicTiff};

    const TAG_ORIENTATION: u16 = 0x0112;
    const MAX_IFD_ENTRIES: u16 = 1000;

    let tiff = ClassicTiff::parse(data)?;
    let count = tiff.order.read_u16(tiff.tiff, tiff.ifd0_offset)?;
    if count > MAX_IFD_ENTRIES {
        return None;
    }
    let entries_start = tiff.ifd0_offset.checked_add(2)?;
    let entries_end = entries_start.checked_add(usize::from(count).checked_mul(12)?)?;
    let next_ifd_end = entries_end.checked_add(4)?;
    let next_ifd = tiff.tiff.get(entries_end..next_ifd_end)?;

    let w16 = |dst: &mut [u8], v: u16| match tiff.order {
        ByteOrder::Little => dst.copy_from_slice(&v.to_le_bytes()),
        ByteOrder::Big => dst.copy_from_slice(&v.to_be_bytes()),
    };
    let w32 = |dst: &mut [u8], v: u32| match tiff.order {
        ByteOrder::Little => dst.copy_from_slice(&v.to_le_bytes()),
        ByteOrder::Big => dst.copy_from_slice(&v.to_be_bytes()),
    };

    let mut orient_entry = [0u8; 12];
    w16(&mut orient_entry[0..2], TAG_ORIENTATION);
    w16(&mut orient_entry[2..4], 3); // SHORT
    w32(&mut orient_entry[4..8], 1); // count = 1
    w16(&mut orient_entry[8..10], u16::from(orientation.to_exif()));

    let mut rebuilt = Vec::with_capacity(usize::from(count) + 1);
    let mut inserted = false;
    for i in 0..usize::from(count) {
        let off = entries_start + i * 12;
        let entry = &tiff.tiff[off..off + 12];
        let tag = tiff.order.read_u16(tiff.tiff, off)?;
        if tag == TAG_ORIENTATION {
            continue;
        }
        if !inserted && tag > TAG_ORIENTATION {
            rebuilt.push(orient_entry);
            inserted = true;
        }
        let mut copy = [0u8; 12];
        copy.copy_from_slice(entry);
        rebuilt.push(copy);
    }
    if !inserted {
        rebuilt.push(orient_entry);
    }
    if rebuilt.len() > usize::from(MAX_IFD_ENTRIES) {
        return None;
    }
    let new_count = u16::try_from(rebuilt.len()).ok()?;

    let extra = 1 + 2 + rebuilt.len() * 12 + 4;
    let out_cap = data.len().checked_add(extra)?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_cap).ok()?;
    out.extend_from_slice(data);
    if !(out.len() - tiff.prefix_len).is_multiple_of(2) {
        out.push(0);
    }
    let new_ifd0_off = u32::try_from(out.len() - tiff.prefix_len).ok()?;
    w32(
        &mut out[tiff.prefix_len + 4..tiff.prefix_len + 8],
        new_ifd0_off,
    );

    let mut count_bytes = [0u8; 2];
    w16(&mut count_bytes, new_count);
    out.extend_from_slice(&count_bytes);
    for entry in rebuilt {
        out.extend_from_slice(&entry);
    }
    out.extend_from_slice(next_ifd);
    Some(out)
}

impl WebpEncodeJob {
    fn prepared_exif(&self) -> Result<Option<Arc<[u8]>>, At<zencodec::CodecError>> {
        let original = self.exif.as_deref();
        let tagged = original.and_then(zencodec::helpers::parse_exif_orientation);
        if tagged == Some(self.orientation)
            || (self.orientation == Orientation::Identity && tagged.is_none())
        {
            return Ok(self.exif.clone());
        }
        let bytes = match original {
            Some(bytes) => zencodec::helpers::set_exif_orientation(bytes, self.orientation)
                .or_else(|| upsert_classic_tiff_orientation(bytes, self.orientation))
                .ok_or_else(|| {
                    at!(zencodec::CodecError::new(
                        Some("zenwebp"),
                        zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
                            zencodec::errors::InvalidKind::Parameters
                        ))
                    ))
                })?,
            None => minimal_orientation_exif(self.orientation),
        };
        Ok(Some(Arc::from(bytes)))
    }

    fn build_inner_config(&self) -> EncoderConfig {
        let mut inner = self.config.decode_config();
        let mut limits = crate::Limits::none();
        if let Some(px) = self.limits.max_pixels {
            limits = limits.max_total_pixels(px);
        }
        // `max_memory_bytes` is deliberately NOT forwarded: `crate::Limits` is
        // the decoder's allocation-budget type, and the native ENCODE path
        // never reads its `max_memory` — forwarding it stored a limit nothing
        // checked. The encode memory budget is enforced honestly in one place:
        // `WebpEncoder::do_encode`'s pre-flight against the calibrated
        // `heuristics::estimate_encode` peak. Dimension/pixel caps stay
        // forwarded — the native encode genuinely validates those.
        if self.limits.max_width.is_some() || self.limits.max_height.is_some() {
            limits = limits.max_dimensions(
                self.limits.max_width.unwrap_or(u32::MAX),
                self.limits.max_height.unwrap_or(u32::MAX),
            );
        }
        // `prefer_fallible_allocations` reaches the encoder's top-level
        // O(pixels) buffers through `EncoderParams::alloc_pref` (#63): every
        // encoder site defaults to infallible, so only `Fallible` changes
        // behaviour (allocation failure → `LimitExceeded(Memory)`).
        limits = limits.with_alloc_pref(alloc_pref_from_zencodec(
            self.limits.prefer_fallible_allocations,
        ));
        inner = inner.limits(limits);
        inner
    }

    fn row_plan(
        &self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<zencodec::encode::EncodePlan, At<zencodec::CodecError>> {
        use zencodec::encode::{EncodePlan, InputRetention, OutputTiming, RowEncoder};

        let (width, height) = (declaration.width, declaration.height);
        crate::encoder::validate_frame_dimensions(width, height, !self.config.inner.is_lossless())
            .map_err(zencodec::CodecError::of)?;
        if let Some(canvas) = self.canvas_size
            && canvas != (width, height)
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "declared row-encode dimensions do not match canvas_size".into()
                )
            )));
        }
        if declaration.validate_format().is_err()
            || !supports_still_input(&declaration.pixel_format)
        {
            return Err(WebpRowEncoder::reject(UnsupportedOperation::RowLevelEncode));
        }
        declaration.validate_exact_depth().map_err(|e| {
            zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(alloc::format!("{e}"))))
        })?;
        self.limits.check_dimensions(width, height).map_err(|e| {
            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )))
        })?;
        Ok(EncodePlan::rows(OutputTiming::AT_FINISH).with_retention(InputRetention::FullFrame))
    }

    fn _build_metadata(&self) -> crate::ImageMetadata<'_> {
        let mut meta = crate::ImageMetadata::new();
        if let Some(ref icc) = self.icc {
            meta = meta.with_icc_profile(icc.as_ref());
        }
        if let Some(ref exif) = self.exif {
            meta = meta.with_exif(exif.as_ref());
        }
        if let Some(ref xmp) = self.xmp {
            meta = meta.with_xmp(xmp.as_ref());
        }
        meta
    }

    fn _has_metadata(&self) -> bool {
        self.icc.is_some() || self.exif.is_some() || self.xmp.is_some()
    }
}

impl zencodec::encode::EncodeJob for WebpEncodeJob {
    type Error = At<zencodec::CodecError>;
    type Enc = WebpEncoder;
    type RowEnc = WebpRowEncoder;
    type AnimationFrameEnc = WebpAnimationFrameEncoder;

    /// Cancellation and progress. A still encode declares 100 units and
    /// reports percent; an animation encoder reports one unit per accepted
    /// frame (the total is unknown until `finish`).
    fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn try_set_policy(
        &mut self,
        policy: zencodec::encode::EncodePolicy,
    ) -> Result<(), UnsupportedOperation> {
        use zencodec::encode::EncodePolicy;
        if policy == EncodePolicy::none() {
            self.policy = None;
            return Ok(());
        }
        let mut admitted = EncodePolicy::none();
        admitted.color = policy.color;
        if admitted != policy {
            return Err(UnsupportedOperation::EncodePolicy);
        }
        self.policy = Some(policy);
        Ok(())
    }

    fn with_unfiltered_metadata(mut self, meta: Metadata) -> Self {
        self.icc = meta.icc_profile;
        self.exif = meta.exif;
        self.xmp = meta.xmp;
        // Capture CICP so the color-emit resolver can synthesize an ICC from it
        // when the source carries CICP but no ICC (WebP's only color carrier).
        self.cicp = meta.cicp;
        self.orientation = meta.orientation;
        self
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn resource_limits(&self) -> Option<ResourceLimits> {
        Some(self.limits)
    }

    fn with_canvas_size(mut self, width: u32, height: u32) -> Self {
        self.canvas_size = Some((width, height));
        self
    }

    fn with_loop_count(mut self, count: Option<u32>) -> Self {
        self.loop_count = Some(count);
        self
    }

    fn encoder(self) -> Result<WebpEncoder, At<zencodec::CodecError>> {
        let exif = self.prepared_exif()?;
        let inner_config = self.build_inner_config();
        let policy = self.policy.unwrap_or_default();
        // Metadata retention is no longer gated here with a coarse all-or-nothing
        // `resolve_icc/exif/xmp` switch. Callers filter metadata upfront (e.g., via
        // `zenmeta::metadata::filter` for sub-field EXIF retention, ICC drop rules,
        // and orientation-tag reconciliation) *before* the bytes reach this job — so
        // by the time we get here, `self.icc/exif/xmp` already reflect the
        // caller's retention choice. Pass them through verbatim.
        //
        // The color carrier (ICC vs synthesized-from-CICP) is resolved later in
        // `do_encode` via `resolve_color_emit`, under this policy.
        Ok(WebpEncoder {
            inner_config,
            adaptive_effort: self.config.adaptive_effort(),
            pulse: self.pulse,
            icc: self.icc,
            exif,
            xmp: self.xmp,
            cicp: self.cicp,
            color_policy: policy.resolve_color(zencodec::ColorEmitPolicy::Balanced),
            limits: self.limits,
        })
    }

    fn plan_encode(
        &self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<zencodec::encode::EncodePlan, zencodec::encode::BoxedError> {
        Ok(self.row_plan(declaration)?)
    }

    fn row_encoder(
        self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<WebpRowEncoder, At<zencodec::CodecError>> {
        if let Some(pulse) = self.pulse.as_ref() {
            enough::Stop::check(pulse)
                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        }
        let plan = self.row_plan(declaration)?;
        let encoder = self.encoder()?;
        Ok(WebpRowEncoder {
            encoder,
            declaration: declaration.clone(),
            plan,
            stream: None,
        })
    }

    fn animation_frame_encoder(
        self,
    ) -> Result<WebpAnimationFrameEncoder, At<zencodec::CodecError>> {
        let exif = self.prepared_exif()?;
        let inner_config = self.build_inner_config();
        let loop_count = match self.loop_count {
            Some(Some(0)) | None => crate::decoder::LoopCount::Forever,
            Some(None) => crate::decoder::LoopCount::Forever,
            Some(Some(n)) => {
                let n16 = u16::try_from(n).map_err(|_| {
                    zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                        "WebP supports at most 65535 total animation plays".into()
                    )))
                })?;
                crate::decoder::LoopCount::Times(
                    core::num::NonZeroU16::new(n16)
                        .unwrap_or(core::num::NonZeroU16::new(1).unwrap()),
                )
            }
        };
        Ok(WebpAnimationFrameEncoder {
            inner_config,
            adaptive_effort: self.config.adaptive_effort(),
            anim_enc: None,
            cumulative_ms: 0,
            timing: zencodec::animation::TimingQuantizer::new(1000, 0x00ff_ffff)
                .expect("valid WebP clock"),
            last_frame_duration_ms: 100,
            canvas_size: self.canvas_size,
            loop_count,
            limits: self.limits,
            pulse: self.pulse,
            icc: self.icc,
            exif,
            xmp: self.xmp,
            cicp: self.cicp,
            color_policy: self
                .policy
                .unwrap_or_default()
                .resolve_color(zencodec::ColorEmitPolicy::Balanced),
            frames: 0,
            frame_color: None,
            failed: false,
        })
    }
}

// ── Encoder ─────────────────────────────────────────────────────────────────

/// Streaming accumulation state for row-level encoding.
///
/// Rows are kept in the layout `encode` would hand the encoder, and
/// `finish` runs the same encode on them, so `push_rows` + `finish` gives the
/// bytes `encode` gives. (A YUV accumulator that converted row pairs during
/// push was removed on 2026-10-15: it used its own converter with a fixed
/// chroma precision, so its pixels differed from `encode` at method >= 1.)
enum StreamAccum {
    /// Accumulated pixel bytes in the encode layout.
    Raw {
        pixels: Vec<u8>,
        layout: PixelLayout,
        width: u32,
        total_rows: u32,
        descriptor: PixelFormat,
    },
}

/// Single-image WebP encoder.
pub struct WebpEncoder {
    inner_config: EncoderConfig,
    adaptive_effort: Option<f32>,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    icc: Option<Arc<[u8]>>,
    exif: Option<Arc<[u8]>>,
    xmp: Option<Arc<[u8]>>,
    /// CICP carried from the source metadata. Feeds `resolve_color_emit` in
    /// `do_encode`; WebP has no CICP carrier so it is never emitted as-is.
    cicp: Option<zencodec::Cicp>,
    /// Resolved color-emission policy (from the job's `EncodePolicy`, defaulting
    /// to `ColorEmitPolicy::Balanced`).
    color_policy: zencodec::ColorEmitPolicy,
    limits: ResourceLimits,
}

/// Started row-level WebP encoder.
///
/// Buffers pushed strips in the encoder's native input layout and encodes on
/// [`RowEncoder::finish_output`](zencodec::encode::RowEncoder::finish_output),
/// reporting [`OutputTiming::AT_FINISH`](zencodec::encode::OutputTiming::AT_FINISH)
/// and [`InputRetention::FullFrame`](zencodec::encode::InputRetention::FullFrame).
pub struct WebpRowEncoder {
    encoder: WebpEncoder,
    declaration: zencodec::encode::EncodeDeclaration,
    plan: zencodec::encode::EncodePlan,
    stream: Option<StreamAccum>,
}

impl WebpEncoder {
    fn do_encode(
        self,
        pixels: &[u8],
        layout: PixelLayout,
        w: u32,
        h: u32,
        stride_pixels: usize,
        spec: &PixelFormat,
    ) -> Result<EncodeOutput, At<EncodeError>> {
        self.limits
            .check_dimensions(w, h)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))?;
        let bpp = layout.bytes_per_pixel() as u64;
        // Honest pre-flight: gate on the calibrated peak estimate — the
        // encoder's working set (`heuristics::estimate_encode`, VmHWM-marginal
        // calibrated, 2026-06-23 sweep, safe-upper-bound `_EST` fit) PLUS the
        // input buffer held for the encode's duration — not just the
        // `w*h*bpp` input buffer, which under-states the real peak (lossless:
        // 18 MB fixed + 24 B/px working vs a 3-4 B/px input). Same
        // input+working convention as `estimate_encode_resources`. This is
        // the single encode-side memory enforcement point.
        let input_bytes = w as u64 * h as u64 * bpp;
        let inner = operating_point::resolve_adaptive(
            self.inner_config,
            self.adaptive_effort,
            &ImageCharacteristics::new(w, h, spec.clone()),
        );
        let est = crate::heuristics::estimate_encode(w, h, bpp as u8, &inner);
        let estimated_mem = est.peak_memory_bytes.saturating_add(input_bytes);
        self.limits
            .check_memory(estimated_mem)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))?;

        let mut req = EncodeRequest::new(&inner, pixels, layout, w, h).with_stride(stride_pixels);
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        if let Some(stop) = stop {
            req = req.with_stop(stop);
        }
        if let Some(pulse) = pulse {
            req = req.with_pulse(pulse);
        }
        let icc_holder = resolve_webp_icc(
            spec,
            self.icc.as_ref(),
            self.cicp,
            self.color_policy,
            layout,
        )?;
        {
            let icc_bytes = icc_holder.as_deref();
            let mut meta = crate::ImageMetadata::new();
            if let Some(icc) = icc_bytes {
                meta = meta.with_icc_profile(icc);
            }
            if let Some(ref exif) = self.exif {
                meta = meta.with_exif(exif.as_ref());
            }
            if let Some(ref xmp) = self.xmp {
                meta = meta.with_xmp(xmp.as_ref());
            }
            req = req.with_metadata(meta);
        }
        let data = req.encode()?;
        self.limits
            .check_output_size(data.len() as u64)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))?;
        Ok(EncodeOutput::new(data, ImageFormat::WebP))
    }
}

fn supports_still_input(spec: &PixelFormat) -> bool {
    match spec.layout().sample() {
        SampleType::U8 => {
            spec.range().unwrap_or(SignalRange::Full) == SignalRange::Full
                && spec.color().alpha() != AlphaMode::Premultiplied
                && (spec.layout() == SampleLayout::GRAYA8
                    || ENCODE_DESCRIPTORS
                        .iter()
                        .any(|supported| supported.layout() == spec.layout()))
        }
        SampleType::F32 => ENCODE_DESCRIPTORS.contains(spec),
        _ => false,
    }
}

/// Convert a type-erased PixelView to raw bytes + PixelLayout for the native WebP API.
///
/// Returns `(bytes, layout, width, height, stride_pixels)`.
/// For passthrough formats (RGB8, RGBA8), bytes may be borrowed zero-copy.
/// For converted formats, bytes are always owned and contiguous (stride = width).
/// Cast `&[u8]` to `&[f32]`, copying to an aligned buffer only if needed.
fn as_f32_slice(data: &[u8]) -> Cow<'_, [f32]> {
    match bytemuck::try_cast_slice(data) {
        Ok(s) => Cow::Borrowed(s),
        Err(bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned) => Cow::Owned(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes(*c))
                .collect(),
        ),
        Err(e) => panic!("cannot cast &[u8] to &[f32]: {e:?}"),
    }
}

#[allow(clippy::type_complexity)]
fn pixels_to_webp_input<'a>(
    pixels: &PixelView<'a>,
) -> Result<(alloc::borrow::Cow<'a, [u8]>, PixelLayout, u32, u32, usize), At<EncodeError>> {
    let desc = pixels.format();
    let w = pixels.width();
    let h = pixels.height();

    if !supports_still_input(desc) {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }
    if desc.layout() == SampleLayout::RGB8 {
        let (bytes, stride_pixels) =
            byte_stride::whole_pixel_rows(pixels).map_err(encode_buffer_error)?;
        Ok((bytes, PixelLayout::Rgb8, w, h, stride_pixels))
    } else if desc.layout() == SampleLayout::RGBA8 {
        let (bytes, stride_pixels) =
            byte_stride::whole_pixel_rows(pixels).map_err(encode_buffer_error)?;
        Ok((bytes, PixelLayout::Rgba8, w, h, stride_pixels))
    } else if desc.layout() == SampleLayout::BGRA8 {
        let row_bytes = (w as usize) * 4;
        let mut rgba = alloc::vec![0u8; row_bytes * (h as usize)];
        for y in 0..h {
            let dst = &mut rgba[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
            crate::packed_pixels::bgra_to_rgba(pixels.row(y), dst).map_err(|e| {
                EncodeError::InvalidBufferSize(alloc::format!("pixel conversion: {e}"))
            })?;
        }
        Ok((Cow::Owned(rgba), PixelLayout::Rgba8, w, h, w as usize))
    } else if desc.layout() == SampleLayout::RGBX8 {
        // Byte 3 is padding — strip row-by-row to 3-channel RGB.
        let row_bytes = (w as usize) * 3;
        let mut rgb = alloc::vec![0u8; row_bytes * (h as usize)];
        for y in 0..h {
            let dst = &mut rgb[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
            crate::packed_pixels::rgba_to_rgb(pixels.row(y), dst).map_err(|e| {
                EncodeError::InvalidBufferSize(alloc::format!("pixel conversion: {e}"))
            })?;
        }
        Ok((Cow::Owned(rgb), PixelLayout::Rgb8, w, h, w as usize))
    } else if desc.layout() == SampleLayout::BGRX8 {
        // BGRA layout with padding byte — strip row-by-row to 3-channel RGB via swap.
        let row_bytes = (w as usize) * 3;
        let mut rgb = alloc::vec![0u8; row_bytes * (h as usize)];
        for y in 0..h {
            let dst = &mut rgb[(y as usize) * row_bytes..(y as usize + 1) * row_bytes];
            crate::packed_pixels::bgra_to_rgb(pixels.row(y), dst).map_err(|e| {
                EncodeError::InvalidBufferSize(alloc::format!("pixel conversion: {e}"))
            })?;
        }
        Ok((Cow::Owned(rgb), PixelLayout::Rgb8, w, h, w as usize))
    } else if desc.layout() == SampleLayout::GRAY8 {
        let (bytes, stride_pixels) =
            byte_stride::whole_pixel_rows(pixels).map_err(encode_buffer_error)?;
        // Pass through as L8 — encoder accepts grayscale natively in both
        // lossy (constant U=V=128 chroma plane) and lossless (gray→RGBA
        // happens inside encode_lossless_full) paths. Avoids the 3× alloc
        // that gray→RGB expansion required.
        Ok((bytes, PixelLayout::L8, w, h, stride_pixels))
    } else if desc.layout() == SampleLayout::GRAYA8 {
        let (bytes, stride_pixels) =
            byte_stride::whole_pixel_rows(pixels).map_err(encode_buffer_error)?;
        Ok((bytes, PixelLayout::La8, w, h, stride_pixels))
    } else if *desc == PixelFormat::RGBF32_LINEAR {
        let raw = pixels.to_contiguous_bytes().map_err(encode_buffer_error)?;
        let floats = as_f32_slice(&raw);
        let mut rgb = alloc::vec![0u8; floats.len()];
        linear_srgb::default::linear_to_srgb_u8_slice(&floats, &mut rgb);
        Ok((Cow::Owned(rgb), PixelLayout::Rgb8, w, h, w as usize))
    } else if *desc == PixelFormat::RGBAF32_LINEAR {
        let raw = pixels.to_contiguous_bytes().map_err(encode_buffer_error)?;
        let floats = as_f32_slice(&raw);
        let mut rgba = alloc::vec![0u8; floats.len()];
        linear_srgb::default::linear_to_srgb_u8_rgba_slice(&floats, &mut rgba);
        Ok((Cow::Owned(rgba), PixelLayout::Rgba8, w, h, w as usize))
    } else if *desc == PixelFormat::GRAYF32_LINEAR {
        let raw = pixels.to_contiguous_bytes().map_err(encode_buffer_error)?;
        let floats = as_f32_slice(&raw);
        let mut gray_u8 = alloc::vec![0u8; floats.len()];
        linear_srgb::default::linear_to_srgb_u8_slice(&floats, &mut gray_u8);
        // gray→rgb: no crate::packed_pixels::gray_to_rgb without experimental feature, expand manually
        let mut rgb = alloc::vec![0u8; floats.len() * 3];
        for (i, &g) in gray_u8.iter().enumerate() {
            rgb[i * 3] = g;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = g;
        }
        Ok((Cow::Owned(rgb), PixelLayout::Rgb8, w, h, w as usize))
    } else {
        Err(at!(EncodeError::InvalidBufferSize(alloc::format!(
            "unsupported pixel format for WebP encode: {:?}",
            desc
        ))))
    }
}

impl zencodec::encode::Encoder for WebpEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, At<zencodec::CodecError>> {
        let (buf, layout, w, h, stride) =
            pixels_to_webp_input(&pixels).map_err(zencodec::CodecError::of)?;
        self.do_encode(&buf, layout, w, h, stride, pixels.format())
            .map_err(zencodec::CodecError::of)
    }
}

impl zencodec::encode::RowEncoder for WebpRowEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn plan(&self) -> &zencodec::encode::EncodePlan {
        &self.plan
    }

    fn preferred_strip_height(&self) -> u32 {
        match &self.encoder.inner_config {
            // Row pair for chroma subsampling (YUV420 processes 2 rows at a time)
            EncoderConfig::Lossy(_) => 2,
            // Lossless has no row-level preference
            EncoderConfig::Lossless(_) => 1,
        }
    }

    fn push_rows(&mut self, rows: PixelView<'_>) -> Result<(), At<zencodec::CodecError>> {
        let bad_rows = || {
            zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                "rows do not match the declared canvas or prior strips".into()
            )))
        };
        let strip_h = rows.height();
        if let Some(pulse) = self.encoder.pulse.as_ref() {
            enough::Stop::check(pulse)
                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        }
        let previous = match &self.stream {
            Some(StreamAccum::Raw {
                width,
                total_rows,
                descriptor,
                ..
            }) => {
                if *width != rows.width() || descriptor != rows.format() {
                    return Err(bad_rows());
                }
                *total_rows
            }
            None => 0,
        };
        let total = previous.checked_add(strip_h).ok_or_else(bad_rows)?;
        if rows.width() != self.declaration.width
            || total > self.declaration.height
            || &self.declaration.pixel_format != rows.format()
        {
            return Err(bad_rows());
        }
        if let Some(exact) = self.declaration.exact_depth {
            for y in 0..strip_h {
                let row_view = rows.sub_rows(y, 1).map_err(|_| bad_rows())?;
                let holds = exact.holds_for(&row_view).map_err(|e| {
                    zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(alloc::format!(
                        "{e}"
                    ))))
                })?;
                if !holds {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize(alloc::format!(
                            "row {} contradicted declared exact depth {exact:?}",
                            previous + y
                        ))
                    )));
                }
            }
        }
        if strip_h == 0 {
            return Ok(());
        }
        let (buf, layout, width, _, stride_pixels) =
            pixels_to_webp_input(&rows).map_err(zencodec::CodecError::of)?;
        let row_bytes = width as usize * layout.bytes_per_pixel();
        let append_bytes = row_bytes
            .checked_mul(strip_h as usize)
            .ok_or_else(bad_rows)?;
        self.encoder
            .limits
            .check_memory(row_bytes as u64 * total as u64)
            .map_err(|e| {
                zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                    e.kind(),
                    alloc::format!("{e}")
                )))
            })?;
        let StreamAccum::Raw {
            pixels, total_rows, ..
        } = self.stream.get_or_insert_with(|| StreamAccum::Raw {
            pixels: Vec::new(),
            layout,
            width,
            total_rows: 0,
            descriptor: rows.format().clone(),
        });
        pixels.try_reserve(append_bytes).map_err(|_| {
            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                zencodec::errors::LimitKind::Memory,
                "row accumulation allocation failed".into()
            )))
        })?;
        // Native input stride is in pixels; only visible bytes belong to the
        // packed accumulator. Strip padding must never become image samples.
        let stride = stride_pixels * layout.bytes_per_pixel();
        for y in 0..strip_h as usize {
            pixels.extend_from_slice(&buf[y * stride..y * stride + row_bytes]);
        }
        *total_rows = total;
        Ok(())
    }

    fn finish_output(
        mut self,
    ) -> Result<zencodec::output_patch::OutputFinish<EncodeOutput>, At<zencodec::CodecError>> {
        let stream = self.stream.take().ok_or_else(|| {
            zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize("no rows pushed".into())))
        })?;

        match stream {
            StreamAccum::Raw {
                pixels,
                layout,
                width,
                total_rows,
                descriptor,
            } => {
                if total_rows != self.declaration.height {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize("incomplete declared canvas".into())
                    )));
                }
                let output = self
                    .encoder
                    .do_encode(
                        &pixels,
                        layout,
                        width,
                        total_rows,
                        width as usize,
                        &descriptor,
                    )
                    .map_err(zencodec::CodecError::of)?;
                Ok(zencodec::output_patch::OutputFinish::forward(output))
            }
        }
    }
}

// ── Full Frame Encoder ──────────────────────────────────────────────────────

/// Animation WebP full-frame encoder.
///
/// The animation encoder is created lazily on the first frame push
/// (to determine canvas dimensions).
pub struct WebpAnimationFrameEncoder {
    inner_config: EncoderConfig,
    adaptive_effort: Option<f32>,
    anim_enc: Option<AnimationEncoder>,
    cumulative_ms: u32,
    timing: zencodec::animation::TimingQuantizer,
    last_frame_duration_ms: u32,
    canvas_size: Option<(u32, u32)>,
    loop_count: crate::decoder::LoopCount,
    limits: ResourceLimits,
    /// The job's pulse: checked with each call's pulse; one unit per accepted
    /// frame.
    pulse: Option<how_far::SharedPulse>,
    icc: Option<Arc<[u8]>>,
    exif: Option<Arc<[u8]>>,
    xmp: Option<Arc<[u8]>>,
    cicp: Option<zencodec::Cicp>,
    color_policy: zencodec::ColorEmitPolicy,
    frames: u32,
    frame_color: Option<ColorSpace>,
    failed: bool,
}

/// Convert a [`MuxError`] to an [`EncodeError`].
fn mux_to_encode_err(e: MuxError) -> EncodeError {
    use alloc::string::ToString;
    match e {
        MuxError::EncodeError(e) => e,
        MuxError::InvalidDimensions { .. } => EncodeError::InvalidDimensions,
        other => EncodeError::InvalidBufferSize(other.to_string()),
    }
}

impl WebpAnimationFrameEncoder {
    fn ensure_encoder(
        &mut self,
        frame_w: u32,
        frame_h: u32,
        layout: PixelLayout,
        pixels: &PixelView<'_>,
    ) -> Result<(), At<EncodeError>> {
        let (cw, ch) = self.canvas_size.unwrap_or((frame_w, frame_h));
        if (cw, ch) != (frame_w, frame_h) {
            return Err(at!(EncodeError::InvalidDimensions));
        }
        if self.anim_enc.is_none() {
            let config = AnimationConfig {
                loop_count: self.loop_count,
                ..AnimationConfig::default()
            };
            let mut enc = AnimationEncoder::new(cw, ch, config).map_err_at(mux_to_encode_err)?;
            if let Some(icc) = resolve_webp_icc(
                pixels.format(),
                self.icc.as_ref(),
                self.cicp,
                self.color_policy,
                layout,
            )? {
                enc.icc_profile(icc.into_owned());
            }
            if let Some(exif) = &self.exif {
                enc.exif(exif.to_vec());
            }
            if let Some(xmp) = &self.xmp {
                enc.xmp(xmp.to_vec());
            }
            self.canvas_size = Some((cw, ch));
            self.anim_enc = Some(enc);
        }
        Ok(())
    }

    fn push_frame_ms(
        &mut self,
        pixels: PixelView<'_>,
        duration_ms: u32,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), At<zencodec::CodecError>> {
        use zencodec::encode::AnimationFrameEncoder;
        if self.failed {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize("animation encoder has failed".into())
            )));
        }
        if duration_ms > 0x00ff_ffff {
            return Err(Self::reject(UnsupportedOperation::AnimationTiming));
        }
        let next_ms = self
            .cumulative_ms
            .checked_add(duration_ms)
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        let job = self.pulse.clone();
        let stops = AnimationStops {
            job: job.as_ref().map(|p| p as &dyn enough::Stop),
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        enough::Stop::check(&stops)
            .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        let frames = self
            .frames
            .checked_add(1)
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.limits
            .check_frames(frames)
            .and_then(|_| {
                self.limits
                    .check_dimensions(pixels.width(), pixels.height())
            })
            .map_err(|e| {
                zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                    e.kind(),
                    alloc::format!("{e}")
                )))
            })?;
        if self
            .canvas_size
            .is_some_and(|size| size != (pixels.width(), pixels.height()))
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidDimensions
            )));
        }
        let desc = pixels.format();
        if desc.layout().sample() != SampleType::U8
            || desc.range().unwrap_or(zenpixels::SignalRange::Full) != zenpixels::SignalRange::Full
            || matches!(
                desc.color().alpha(),
                AlphaMode::Premultiplied | AlphaMode::Undefined
            )
        {
            return Err(Self::reject(UnsupportedOperation::PixelFormat));
        }
        if self.frame_color.as_ref().is_some_and(|previous| {
            previous.clone().with_alpha(AlphaMode::None)
                != desc.color().clone().with_alpha(AlphaMode::None)
        }) {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "animation frames must share one color interpretation".into()
                )
            )));
        }
        let layout = match desc.layout().order() {
            ChannelOrder::Rgb => PixelLayout::Rgb8,
            ChannelOrder::Rgba => PixelLayout::Rgba8,
            ChannelOrder::Bgra => PixelLayout::Bgra8,
            ChannelOrder::Gray => PixelLayout::L8,
            ChannelOrder::GrayAlpha => PixelLayout::La8,
            _ => return Err(Self::reject(UnsupportedOperation::PixelFormat)),
        };
        let (w, h) = (pixels.width(), pixels.height());

        let retained = self
            .anim_enc
            .as_ref()
            .map_or(0, AnimationEncoder::retained_bytes);
        let inner = operating_point::resolve_adaptive(
            self.inner_config.clone(),
            self.adaptive_effort,
            &ImageCharacteristics::new(w, h, desc.clone()),
        );
        let estimate =
            crate::heuristics::estimate_encode(w, h, layout.bytes_per_pixel() as u8, &inner);
        let memory = estimate
            .peak_memory_bytes
            .saturating_add(u64::from(w) * u64::from(h) * 8)
            .saturating_add(retained);
        self.limits.check_memory(memory).map_err(|e| {
            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )))
        })?;
        // AnimationEncoder::add_frame assumes tightly-packed rows
        // (stride == width). Pack to contiguous if the caller's PixelView has
        // padded rows — e.g. imageflow's SIMD-aligned bitmaps, where the t_stride
        // may be larger than width * bytes_per_pixel.
        let bpp = layout.bytes_per_pixel();
        let dst_stride_bytes = w as usize * bpp;
        let buf: alloc::borrow::Cow<'_, [u8]> = if let Some((bytes, stride)) = pixels.as_strided()
            && stride == dst_stride_bytes
        {
            alloc::borrow::Cow::Borrowed(bytes)
        } else {
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(dst_stride_bytes * h as usize)
                .map_err(|_| {
                    zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                        "animation allocation failed".into()
                    )))
                })?;
            for row in 0..h {
                enough::Stop::check(&stops)
                    .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                packed.extend_from_slice(pixels.row(row));
            }
            alloc::borrow::Cow::Owned(packed)
        };
        self.ensure_encoder(w, h, layout, &pixels)
            .map_err(zencodec::CodecError::of)?;
        let timestamp_ms = self.cumulative_ms;
        let enc = self.anim_enc.as_mut().unwrap();
        // Cancellation only: the job's pulse counts frames, not the frame's
        // encode percent.
        enc.add_frame_with_pulse(
            &buf,
            layout,
            timestamp_ms,
            &inner,
            &how_far::StopOnly::borrowed(&stops),
        )
        .map_err_at(mux_to_encode_err)
        .map_err(zencodec::CodecError::of)?;
        if let Err(error) = self.limits.check_memory(enc.retained_bytes()) {
            self.failed = true;
            return Err(zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                error.kind(),
                alloc::format!("{error}")
            ))));
        }
        self.cumulative_ms = next_ms;
        self.last_frame_duration_ms = duration_ms;
        self.frames = frames;
        self.frame_color = Some(desc.color().clone());
        if let Some(pulse) = &self.pulse {
            how_far::Report::advance(pulse, 1);
        }
        Ok(())
    }
}

impl zencodec::encode::AnimationFrameEncoder for WebpAnimationFrameEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn push_frame(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<zencodec::animation::FrameDuration, Self::Error> {
        let mut timing = self.timing.clone();
        let encoded = timing
            .quantize(duration)
            .map_err(|_| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_exact(pixels, encoded, pulse)?;
        self.timing = timing;
        Ok(encoded)
    }

    fn push_frame_exact(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), Self::Error> {
        let ticks = duration
            .ticks_at(1000)
            .ok()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_ms(pixels, ticks, pulse)
    }

    fn finish(
        self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<EncodeOutput, At<zencodec::CodecError>> {
        if self.failed {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize("animation encoder has failed".into())
            )));
        }
        let job = self.pulse.clone();
        let stops = AnimationStops {
            job: job.as_ref().map(|p| p as &dyn enough::Stop),
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        enough::Stop::check(&stops)
            .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        let enc = self
            .anim_enc
            .ok_or_else(|| EncodeError::InvalidBufferSize("no frames added".into()))
            .map_err(|e| zencodec::CodecError::of(at!(e)))?;
        let data = enc
            .finalize(self.last_frame_duration_ms)
            .map_err_at(mux_to_encode_err)
            .map_err(zencodec::CodecError::of)?;
        self.limits
            .check_output_size(data.len() as u64)
            .map_err(|e| {
                zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                    e.kind(),
                    alloc::format!("{e}")
                )))
            })?;
        Ok(EncodeOutput::new(data, ImageFormat::WebP))
    }
}

// ── Decoding ────────────────────────────────────────────────────────────────

/// WebP decoder configuration implementing [`zencodec::decode::DecoderConfig`].
///
/// Wraps [`DecodeConfig`] for the trait interface.
#[derive(Clone, Debug)]
pub struct WebpDecoderConfig {
    inner: DecodeConfig,
}

impl WebpDecoderConfig {
    /// Create a new decoder config with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: DecodeConfig::default(),
        }
    }

    /// Set the chroma upsampling method.
    #[must_use]
    pub fn with_upsampling(mut self, method: crate::decoder::UpsamplingMethod) -> Self {
        self.inner = self.inner.upsampling(method);
        self
    }

    /// Set chroma dithering strength (0=off, 100=max). Default: 50.
    #[must_use]
    pub fn with_dithering_strength(mut self, strength: u8) -> Self {
        self.inner = self.inner.with_dithering_strength(strength);
        self
    }

    /// Set resource limits on the inner decode config.
    #[must_use]
    pub fn with_limits(mut self, limits: ResourceLimits) -> Self {
        if let Some(px) = limits.max_pixels {
            self.inner.limits = self.inner.limits.max_total_pixels(px);
        }
        if let Some(mem) = limits.max_memory_bytes {
            self.inner.limits = self.inner.limits.max_memory(mem);
        }
        if limits.max_width.is_some() || limits.max_height.is_some() {
            self.inner.limits = self.inner.limits.max_dimensions(
                limits.max_width.unwrap_or(u32::MAX),
                limits.max_height.unwrap_or(u32::MAX),
            );
        }
        self
    }

    /// Access the underlying [`DecodeConfig`].
    #[must_use]
    pub fn inner(&self) -> &DecodeConfig {
        &self.inner
    }

    /// Mutably access the underlying [`DecodeConfig`].
    pub fn inner_mut(&mut self) -> &mut DecodeConfig {
        &mut self.inner
    }

    /// Convenience: probe image header.
    pub fn probe_header(&self, data: &[u8]) -> Result<ImageInfo, At<zencodec::CodecError>> {
        use zencodec::decode::{DecodeJob, DecoderConfig};
        <Self as DecoderConfig>::job(self.clone()).probe(data)
    }

    /// Convenience: decode image with this config.
    pub fn decode(&self, data: &[u8]) -> Result<DecodeOutput, At<zencodec::CodecError>> {
        use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
        <Self as DecoderConfig>::job(self.clone())
            .decoder(Cow::Borrowed(data), &[])
            .at()?
            .decode()
    }
}

impl Default for WebpDecoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

static DECODE_DESCRIPTORS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::BGRA8_SRGB,
];

static DECODE_CAPABILITIES: zencodec::decode::DecodeCapabilities =
    zencodec::decode::DecodeCapabilities::new()
        .with_incremental(true)
        .with_icc(true)
        .with_exif(true)
        .with_xmp(true)
        .with_stop(true)
        .with_animation(true)
        .with_cheap_probe(true)
        .with_native_alpha(true)
        .with_streaming(true)
        .with_inventory(cfg!(feature = "inventory"))
        .with_enforces_max_pixels(true)
        .with_enforces_max_memory(true)
        .with_enforces_max_input_bytes(true);

impl zencodec::decode::DecoderConfig for WebpDecoderConfig {
    type Error = At<zencodec::CodecError>;
    type Job<'a> = WebpDecodeJob;

    fn formats() -> &'static [ImageFormat] {
        &[ImageFormat::WebP]
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        DECODE_DESCRIPTORS
    }

    fn capabilities() -> &'static zencodec::decode::DecodeCapabilities {
        &DECODE_CAPABILITIES
    }

    fn estimate_decode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::{ResourceEstimate, ThreadingInformation};
        let bpp = image.pixel_format().layout().bytes_per_pixel() as u8;
        // `estimate_decode` returns the VP8 working set (fixed decoder state +
        // ~12 B/px for the row cache, reconstruction buffer and loop-filter
        // accumulator) separately from the output buffer; peak holds both at
        // once. zenwebp decode is single-threaded (the 2-thread pipeline was
        // measured net-negative — see CLAUDE.md), so model it as SERIAL.
        let d = crate::heuristics::estimate_decode(image.width(), image.height(), bpp);
        let peak = d.peak_memory_bytes.saturating_add(d.output_bytes);
        ResourceEstimate::new(peak, d.time_ms as u64)
            .with_threading(ThreadingInformation::SERIAL)
            .at_cores(compute.cores())
    }

    fn job<'a>(self) -> Self::Job<'a> {
        WebpDecodeJob {
            config: self,
            pulse: None,
            limits: ResourceLimits::none(),
            start_frame_index: 0,
            policy: None,
            preferred: Vec::new(),
            orientation: OrientationHint::Preserve,
        }
    }
}

// ── Decode Job ──────────────────────────────────────────────────────────────

/// Per-operation WebP decode job.
#[derive(Clone)]
pub struct WebpDecodeJob {
    config: WebpDecoderConfig,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    limits: ResourceLimits,
    start_frame_index: u32,
    policy: Option<zencodec::decode::DecodePolicy>,
    preferred: Vec<PixelFormat>,
    /// How to handle the image's stored EXIF orientation.
    ///
    /// Default: [`OrientationHint::Preserve`] — the zencodec ecosystem default.
    /// Under `Preserve` the decoder does **not** bake the orientation into the
    /// pixels: [`decode`](zencodec::decode::Decode::decode) returns pixels in
    /// stored orientation and [`ImageInfo`] reports the stored (coded)
    /// dimensions plus the intrinsic EXIF [`Orientation`]. Under
    /// [`Correct`](OrientationHint::Correct) the decoder applies the orientation
    /// and reports display dimensions with [`Orientation::Identity`]. Either way
    /// [`ImageInfo::display_width`]/[`display_height`](ImageInfo::display_height)
    /// yield the upright dimensions.
    ///
    /// Set per-job via
    /// [`DecodeJob::with_orientation`](zencodec::decode::DecodeJob::with_orientation).
    orientation: OrientationHint,
}

impl WebpDecodeJob {
    /// Set preferred pixel formats for `output_info()` prediction.
    ///
    /// This is an inherent method (not part of the trait) because
    /// `output_info()` does not receive a `preferred` list.
    /// Call this before `output_info()` to predict the actual decode format.
    #[must_use]
    pub fn with_preferred(mut self, preferred: &[PixelFormat]) -> Self {
        self.preferred = preferred.to_vec();
        self
    }

    /// Apply decode policy to strip metadata from an `ImageInfo`.
    fn apply_policy_to_info(&self, mut info: ImageInfo) -> ImageInfo {
        if let Some(ref policy) = self.policy {
            if !policy.resolve_icc(true) {
                info.source_color.icc_profile = None;
            }
            if !policy.resolve_exif(true) {
                info.embedded_metadata.exif = None;
            }
            if !policy.resolve_xmp(true) {
                info.embedded_metadata.xmp = None;
            }
        }
        info
    }

    fn build_config(&self) -> DecodeConfig {
        let mut cfg = self.config.inner.clone();
        if let Some(px) = self.limits.max_pixels {
            cfg.limits = cfg.limits.max_total_pixels(px);
        }
        if let Some(mem) = self.limits.max_memory_bytes {
            cfg.limits = cfg.limits.max_memory(mem);
        }
        if self.limits.max_width.is_some() || self.limits.max_height.is_some() {
            cfg.limits = cfg.limits.max_dimensions(
                self.limits.max_width.unwrap_or(u32::MAX),
                self.limits.max_height.unwrap_or(u32::MAX),
            );
        }
        if let Some(max_frames) = self.limits.max_frames {
            cfg.limits = cfg.limits.max_frame_count(max_frames as u64);
        }
        // Honor the allocation-fallibility preference for the big
        // untrusted-sized decode buffers (output, VP8 row cache, lossless
        // plane). The native decode API leaves this at CodecDefault.
        cfg.limits = cfg.limits.with_alloc_pref(alloc_pref_from_zencodec(
            self.limits.prefer_fallible_allocations,
        ));
        cfg
    }

    fn effective_input_size_limit(&self) -> Option<u64> {
        self.limits
            .max_input_bytes
            .or(self.config.inner.limits.max_file_size)
    }
    fn native_streaming_decoder<'a>(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpStreamingDecoder, At<zencodec::CodecError>> {
        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::InvalidParameter(alloc::format!(
                    "input size {} exceeds limit {}",
                    data.len(),
                    max
                ))
            )));
        }

        let cfg = self.build_config();
        let dither_strength = cfg.dithering_strength;
        // The strip pipeline only implements fancy upsampling. Reject
        // point-sampled requests so callers fall back to the full decode,
        // which honors `UpsamplingMethod::Simple`.
        if cfg.upsampling == crate::decoder::UpsamplingMethod::Simple {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(
                    "streaming decode supports fancy upsampling only".into(),
                )
            )));
        }

        // Determine bpp from preferred list
        let has_alpha_preferred = preferred.contains(&PixelFormat::RGBA8_SRGB)
            || preferred.contains(&PixelFormat::BGRA8_SRGB);
        let default_bpp: usize = if has_alpha_preferred { 4 } else { 3 };

        // Parse RIFF/WebP container
        let data_ref: &[u8] = &data;
        if data_ref.len() < 20 {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::NotEnoughInitData
            )));
        }
        if &data_ref[..4] != b"RIFF" {
            let mut sig = [0u8; 4];
            sig.copy_from_slice(&data_ref[..4]);
            return Err(zencodec::CodecError::of(at!(
                DecodeError::RiffSignatureInvalid(sig)
            )));
        }
        if &data_ref[8..12] != b"WEBP" {
            let mut sig = [0u8; 4];
            sig.copy_from_slice(&data_ref[8..12]);
            return Err(zencodec::CodecError::of(at!(
                DecodeError::WebpSignatureInvalid(sig)
            )));
        }

        let first_chunk = &data_ref[12..16];

        match first_chunk {
            b"VP8 " => {
                let chunk_size =
                    u32::from_le_bytes([data_ref[16], data_ref[17], data_ref[18], data_ref[19]])
                        as usize;
                let vp8_start = 20;
                let vp8_end = (vp8_start + chunk_size).min(data_ref.len());
                let vp8_data = &data_ref[vp8_start..vp8_end];

                // Probe info for the trait
                let native_info = crate::ImageInfo::from_webp(data_ref).ok();
                let info = if let Some(ref ni) = native_info {
                    to_image_info(ni, None)
                } else {
                    // Fallback: will be populated after header parse
                    ImageInfo::new(0, 0, ImageFormat::WebP)
                };

                WebpStreamingDecoder::new(
                    vp8_data,
                    None,
                    default_bpp,
                    preferred,
                    info,
                    dither_strength,
                    cfg.limits.alloc_pref,
                )
                .map_err(zencodec::CodecError::of)
            }
            b"VP8X" => {
                use crate::mux::WebPDemuxer;
                let demuxer = WebPDemuxer::new(data_ref)
                    .map_err_at(|inner| {
                        DecodeError::InvalidParameter(alloc::format!("demux error: {inner}"))
                    })
                    .map_err(zencodec::CodecError::of)?;

                if demuxer.is_animated() {
                    return Err(zencodec::CodecError::of(at!(
                        DecodeError::UnsupportedFeature(
                            "streaming decode does not support animation".into()
                        )
                    )));
                }

                let frame = demuxer
                    .frame(1)
                    .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ChunkMissing)))?;

                if !frame.is_lossy {
                    return Err(zencodec::CodecError::of(at!(
                        DecodeError::UnsupportedFeature(
                            "streaming decode only supports lossy VP8, got VP8L".into()
                        )
                    )));
                }

                // Decode alpha plane up front (it's small: width*height bytes)
                let alpha_plane = if let Some(alpha_data) = frame.alpha_data {
                    let native_info =
                        crate::ImageInfo::from_webp(data_ref).map_err(zencodec::CodecError::of)?;
                    let w = native_info.width as u16;
                    let h = native_info.height as u16;
                    let alpha_chunk =
                        crate::decoder::extended::read_alpha_chunk(alpha_data, w, h, &cfg.limits)
                            .map_err(zencodec::CodecError::of)?;

                    // Apply alpha filtering to produce final alpha plane
                    let fw = usize::from(w);
                    let fh = usize::from(h);
                    // Full-frame alpha plane from header dims → fallible by
                    // default (#63/#78-B).
                    let mut alpha_out = crate::decoder::alloc_util::alloc_zeroed(
                        cfg.limits.alloc_pref,
                        true,
                        fw * fh,
                    )
                    .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?;
                    for y in 0..fh {
                        for x in 0..fw {
                            let predictor =
                                crate::decoder::extended::get_alpha_predictor_from_alpha(
                                    x,
                                    y,
                                    fw,
                                    alpha_chunk.filtering_method,
                                    &alpha_out,
                                );
                            let idx = y * fw + x;
                            alpha_out[idx] = predictor.wrapping_add(alpha_chunk.data[idx]);
                        }
                    }
                    Some(alpha_out)
                } else {
                    None
                };

                let native_info = crate::ImageInfo::from_webp(data_ref).ok();
                let info = if let Some(ref ni) = native_info {
                    to_image_info(ni, None)
                } else {
                    ImageInfo::new(0, 0, ImageFormat::WebP)
                };

                let bpp = if alpha_plane.is_some() {
                    4
                } else {
                    default_bpp
                };

                WebpStreamingDecoder::new(
                    frame.bitstream,
                    alpha_plane,
                    bpp,
                    preferred,
                    info,
                    dither_strength,
                    cfg.limits.alloc_pref,
                )
                .map_err(zencodec::CodecError::of)
            }
            b"VP8L" => Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(
                    "streaming decode does not support lossless VP8L".into()
                )
            ))),
            _ => Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(alloc::format!(
                    "streaming decode: unsupported chunk type {first_chunk:?}"
                ))
            ))),
        }
    }
}

impl<'a> zencodec::decode::DecodeJob<'a> for WebpDecodeJob {
    type Error = At<zencodec::CodecError>;
    type Dec = WebpDecoder<'a>;
    type StreamDec = WebpStreamingDecoder;
    type AnimationFrameDec = WebpAnimationFrameDecoder;

    /// Cancellation and progress. Still decodes (one-shot, scanline-batch and
    /// push) declare the image height and report decoded rows; with a pulse
    /// the scanline-batch decoder takes its full-image path, like any stop
    /// token. Animation decoders declare the frame count and report one unit
    /// per decoded frame.
    fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn try_set_policy(
        &mut self,
        policy: zencodec::decode::DecodePolicy,
    ) -> Result<(), UnsupportedOperation> {
        use zencodec::decode::DecodePolicy;
        if policy == DecodePolicy::none() {
            self.policy = None;
            return Ok(());
        }
        let mut admitted = DecodePolicy::none();
        admitted.allow_icc = policy.allow_icc;
        admitted.allow_exif = policy.allow_exif;
        admitted.allow_xmp = policy.allow_xmp;
        admitted.allow_animation = policy.allow_animation;
        if admitted != policy {
            return Err(UnsupportedOperation::DecodePolicy);
        }
        self.policy = Some(policy);
        Ok(())
    }

    fn with_orientation(mut self, hint: OrientationHint) -> Self {
        self.orientation = hint;
        self
    }

    fn with_start_frame_index(mut self, index: u32) -> Self {
        self.start_frame_index = index;
        self
    }

    fn probe(&self, data: &[u8]) -> Result<ImageInfo, At<zencodec::CodecError>> {
        let mut info = match crate::ImageInfo::from_webp(data) {
            Ok(native) => to_image_info(&native, None),
            Err(error)
                if matches!(error.error(), DecodeError::ChunkMissing)
                    && data.len() >= 30
                    && (data.len() as u64)
                        < u64::from(u32::from_le_bytes(data[4..8].try_into().unwrap())) + 8
                    && &data[12..16] == b"VP8X"
                    && data[16..20] == 10u32.to_le_bytes() =>
            {
                // The VP8X canvas header is complete even when no image chunk
                // has arrived. Reuse the native parser; frame count is unknown
                // until the container walk sees the frames.
                let mut reader = crate::slice_reader::SliceReader::new(&data[20..30]);
                let header = crate::decoder::extended::read_extended_header(&mut reader)
                    .map_err(zencodec::CodecError::of)?;
                let mut info =
                    ImageInfo::new(header.canvas_width, header.canvas_height, ImageFormat::WebP)
                        .with_alpha(header.alpha)
                        .with_bit_depth(8)
                        .with_channel_count(if header.alpha { 4 } else { 3 });
                if header.animation {
                    info = info.with_sequence(ImageSequence::Animation {
                        frame_count: None,
                        loop_count: None,
                        random_access: false,
                    });
                }
                info
            }
            Err(error) => return Err(zencodec::CodecError::of(error)),
        };
        // Report consistently with what `decode()` will produce. `Preserve`
        // (default) keeps `to_image_info`'s stored dims + intrinsic EXIF tag.
        // The bake hints report the display (post-orientation) dims + Identity.
        info = report_probe_for_hint(info, self.orientation);
        if let Ok(probe) = crate::detect::probe(data) {
            info = info.with_source_encoding_details(probe);
        }
        Ok(self.apply_policy_to_info(info))
    }

    #[cfg(feature = "inventory")]
    fn inventory(
        &self,
        data: &[u8],
    ) -> Result<zencodec::inventory::Inventory, At<zencodec::CodecError>> {
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }
        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            use zencodec::errors::CategorizedError;
            let error = zencodec::LimitExceeded::InputSize {
                actual: data.len() as u64,
                max,
            };
            return Err(at!(zencodec::CodecError::from_parts(
                Some("zenwebp"),
                error.category(),
                alloc::boxed::Box::new(error)
            )));
        }
        let mut job = crate::inventory::JobView::default();
        if let Some(ref policy) = self.policy {
            job.strip_icc = !policy.resolve_icc(true);
            job.strip_exif = !policy.resolve_exif(true);
            job.strip_xmp = !policy.resolve_xmp(true);
            job.deny_animation = !policy.resolve_animation(true);
        }
        // `do_decode` checks the job's limits against `from_webp`'s dimensions,
        // and `build_config` hands the frame limit to `read_data` on the general
        // (animated) path. `probe()` applies neither.
        if let Ok(info) = crate::ImageInfo::from_webp(data) {
            if let Err(e) = self.limits.check_dimensions(info.width, info.height) {
                job.decode_fails = Some(alloc::format!("{e}"));
            } else if info.has_animation
                && let Some(max) = self.limits.max_frames
                && u64::from(info.frame_count) > max as u64
            {
                job.decode_fails = Some(alloc::format!(
                    "frame count {} exceeds limit {max}",
                    info.frame_count
                ));
            }
        }
        let stop = self.pulse.clone();
        let mut check = || -> Result<(), crate::inventory::WalkError> {
            if let Some(ref s) = stop {
                use enough::Stop;
                s.check()
                    .map_err(|e| crate::inventory::WalkError::Decode(DecodeError::from(e)))?;
            }
            Ok(())
        };
        crate::inventory::walk(data, &mut check, &job).map_err(|e| match e {
            crate::inventory::WalkError::Decode(e) => zencodec::CodecError::of(at!(e)),
            crate::inventory::WalkError::Parts(e) => {
                use zencodec::errors::CategorizedError;
                at!(zencodec::CodecError::from_parts(
                    Some("zenwebp"),
                    e.category(),
                    alloc::boxed::Box::new(e)
                ))
            }
        })
    }

    fn output_info(&self, data: &[u8]) -> Result<OutputInfo, At<zencodec::CodecError>> {
        let native = crate::ImageInfo::from_webp(data).map_err(zencodec::CodecError::of)?;
        let mut desc = if native.has_alpha {
            PixelFormat::RGBA8_SRGB
        } else {
            PixelFormat::RGB8_SRGB
        };
        // Apply RGBA→BGRA negotiation if the stored preferred list requests it.
        if !self.preferred.is_empty()
            && self.preferred.contains(&PixelFormat::BGRA8_SRGB)
            && desc == PixelFormat::RGBA8_SRGB
        {
            desc = PixelFormat::BGRA8_SRGB;
        }
        let info = to_image_info(&native, None);
        desc = zencodec::helpers::pixel_format_for_decoded_pixels(
            desc.layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)
        .map_err(zencodec::CodecError::of)?;
        desc = retained_decode_spec(desc, &self.apply_policy_to_info(info))
            .map_err(zencodec::CodecError::of)?;
        // Report the post-orientation output geometry + the transform the
        // decoder will apply. `Preserve` applies nothing (output = stored dims);
        // a bake hint outputs the resolved orientation's dims and records it.
        let intrinsic = native
            .exif
            .as_ref()
            .and_then(|e| crate::exif_orientation::parse_orientation(e))
            .and_then(Orientation::from_exif)
            .unwrap_or(Orientation::Identity);
        let resolved = if self.orientation.bakes() {
            resolve_orientation(self.orientation, intrinsic)
        } else {
            Orientation::Identity
        };
        let (ow, oh) = resolved.output_dimensions(native.width, native.height);
        Ok(OutputInfo::full_decode(ow, oh, desc).with_orientation_applied(resolved))
    }

    fn decoder(
        mut self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpDecoder<'a>, At<zencodec::CodecError>> {
        let cfg = self.build_config();
        Ok(WebpDecoder {
            config: cfg,
            pulse: self.pulse.take(),
            input_size_limit: self.effective_input_size_limit(),
            limits: self.limits,
            data,
            preferred: preferred.to_vec(),
            policy: self.policy,
            orientation: self.orientation,
        })
    }

    fn streaming_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpStreamingDecoder, At<zencodec::CodecError>> {
        use zencodec::decode::Decode;
        let info = self.probe(&data)?;
        self.limits.check_image_info(&info).map_err(|error| {
            use zencodec::errors::CategorizedError;
            at!(zencodec::CodecError::from_parts(
                Some("zenwebp"),
                error.category(),
                alloc::boxed::Box::new(error)
            ))
        })?;
        // The strip core handles native lossy pixels. Other modes use the
        // one-shot decoder as a full-image batch, which StreamingDecode permits.
        // This also preserves orientation, policy, format and limit semantics.
        if !self.orientation.bakes()
            && self.policy.is_none()
            && self.pulse.is_none()
            && self.limits.max_memory_bytes.is_none()
            && preferred.is_empty()
            && let Ok(stream) = self
                .clone()
                .native_streaming_decoder(Cow::Borrowed(&data), preferred)
        {
            return Ok(stream);
        }
        let output = self.decoder(data, preferred)?.decode()?;
        Ok(WebpStreamingDecoder::from_output(output))
    }

    fn wrap_sink_error(err: SinkError) -> Self::Error {
        wrap_sink_to_codec(err)
    }

    fn push_decoder(
        self,
        data: Cow<'a, [u8]>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
        preferred: &[PixelFormat],
    ) -> Result<OutputInfo, Self::Error> {
        push_decoder_impl(self, data, sink, preferred)
    }

    fn animation_frame_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpAnimationFrameDecoder, At<zencodec::CodecError>> {
        if let Some(stop) = &self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        // Block animation if policy denies it.
        if let Some(ref policy) = self.policy
            && !policy.resolve_animation(true)
        {
            return Err(DecodeError::from(UnsupportedOperation::AnimationDecode).into());
        }

        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::InvalidParameter(alloc::format!(
                    "input size {} exceeds limit {}",
                    data.len(),
                    max
                ))
            )));
        }

        let cfg = self.build_config();

        // Parse container info before moving data into the self-referential struct.
        let native_info = crate::ImageInfo::from_webp(&data).ok();

        if native_info.as_ref().is_some_and(|info| !info.has_animation) {
            use zencodec::decode::Decode;
            self.limits.check_frames(1).map_err(|error| {
                use zencodec::errors::CategorizedError;
                at!(zencodec::CodecError::from_parts(
                    Some("zenwebp"),
                    error.category(),
                    alloc::boxed::Box::new(error)
                ))
            })?;
            let emitted = self.start_frame_index != 0;
            let output = self.decoder(data, preferred)?.decode()?;
            let (pixels, details) = output.into_parts();
            return Ok(WebpAnimationFrameDecoder {
                inner: WebpAnimationInner::Still(alloc::boxed::Box::new(StillAnimation {
                    pixels: Some(pixels),
                    info: details.info,
                    emitted,
                })),
            });
        }

        // Probe animation metadata with a temporary decoder.
        let probe_anim =
            AnimationDecoder::new_with_config(&data, &cfg).map_err(zencodec::CodecError::of)?;
        let anim_info = probe_anim.info();
        let total_frames = anim_info.frame_count;
        let anim_loop_count = match anim_info.loop_count {
            crate::decoder::LoopCount::Forever => Some(0),
            crate::decoder::LoopCount::Times(n) => Some(n.get() as u32),
        };
        let base_info = if let Some(ref ni) = native_info {
            to_image_info(ni, Some(anim_loop_count))
        } else {
            ImageInfo::new(
                anim_info.canvas_width,
                anim_info.canvas_height,
                ImageFormat::WebP,
            )
            .with_alpha(anim_info.has_alpha)
            .with_bit_depth(8)
            .with_channel_count(if anim_info.has_alpha { 4 } else { 3 })
            .with_sequence(ImageSequence::Animation {
                frame_count: Some(anim_info.frame_count),
                loop_count: anim_loop_count,
                random_access: false,
            })
        };
        let source_desc = zencodec::helpers::pixel_format_for_decoded_pixels(
            if anim_info.has_alpha {
                SampleLayout::RGBA8
            } else {
                SampleLayout::RGB8
            },
            &base_info.source_color,
            None,
        )
        .map_err(decode_color_error)
        .map_err(zencodec::CodecError::of)?;
        let base_info = self.apply_policy_to_info(base_info);
        let native_spec =
            retained_decode_spec(source_desc, &base_info).map_err(zencodec::CodecError::of)?;
        let frame_spec =
            negotiated_target_spec(&native_spec, preferred, zenpixels::SampleClaims::NONE)
                .unwrap_or_else(|| native_spec.clone());
        let orientation = resolve_orientation(self.orientation, base_info.orientation);
        let shared_info = Arc::new(report_probe_for_hint(base_info, self.orientation));
        drop(probe_anim);

        // Build the self-referential struct: owned data + borrowing AnimationDecoder.
        // The AnimationDecoder borrows &[u8] from the owned Vec, so we use self_cell
        // to safely express this relationship without unsafe code.
        let owned_data = data.into_owned();
        let alloc_pref = cfg.limits.alloc_pref;
        let decoder = OwnedAnimDecoder::try_new(
            AnimDecoderOwner {
                data: owned_data,
                config: cfg,
            },
            |owner| AnimationDecoder::new_with_config(&owner.data, &owner.config),
        )
        .map_err(zencodec::CodecError::of)?;

        let canvas_width = anim_info.canvas_width;
        let canvas_height = anim_info.canvas_height;
        let bpp: usize = frame_spec.layout().bytes_per_pixel();
        let buf_size = shared_info.width as usize * shared_info.height as usize * bpp;
        // Canvas-sized composited-frame buffer → fallible by default (#63).
        let frame_buf = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, buf_size)
            .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?;

        Ok(WebpAnimationFrameDecoder {
            inner: WebpAnimationInner::Native(alloc::boxed::Box::new(
                NativeAnimationFrameDecoder {
                    decoder,
                    pulse: self.pulse.inspect(|pulse| {
                        crate::pulse::declare_total(pulse, u64::from(total_frames));
                    }),
                    failed: false,
                    frame_buf,
                    alloc_pref,
                    stored_width: canvas_width,
                    stored_height: canvas_height,
                    orientation,
                    origin: shared_info.source_color.color_origin(),
                    current_duration_ms: 0,
                    native_spec,
                    frame_spec,
                    next_frame_index: 0,
                    start_frame_index: self.start_frame_index,
                    frames_skipped: false,
                    info: shared_info,
                    total_frames,
                    anim_loop_count,
                    limits: self.limits,
                    accumulated_duration_ms: 0,
                },
            )),
        })
    }

    /// Incremental (sans-I/O) decode: the header is reported as soon as it
    /// probes, and the image decodes through `push_decoder` once the whole
    /// file is offered (VP8 parsing and reconstruction are fused per macroblock and VP8L transforms run on the whole image, so neither can yet resume between inputs).
    fn dyn_incremental_decoder(
        self,
        preferred: &[PixelFormat],
    ) -> Result<
        alloc::boxed::Box<zencodec::decode::DynIncrementalDecoder>,
        zencodec::decode::BoxedError,
    > {
        let mut limits = self.limits;
        limits.max_input_bytes = self.effective_input_size_limit();
        Ok(zencodec::decode::erase_incremental(
            crate::whole_file::LimitedWholeFile::new(
                self.clone(),
                self,
                preferred,
                limits,
                "zenwebp",
            ),
        ))
    }
}

// ── Decoder ─────────────────────────────────────────────────────────────────

/// Single-image WebP decoder.
pub struct WebpDecoder<'a> {
    config: DecodeConfig,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    input_size_limit: Option<u64>,
    limits: ResourceLimits,
    data: Cow<'a, [u8]>,
    preferred: Vec<PixelFormat>,
    policy: Option<zencodec::decode::DecodePolicy>,
    /// How to handle the image's stored EXIF orientation. Inherited from the
    /// [`WebpDecodeJob`]. Default [`OrientationHint::Preserve`].
    orientation: OrientationHint,
}

impl WebpDecoder<'_> {
    /// Apply decode policy to strip metadata from an `ImageInfo`.
    fn apply_policy_to_info(&self, mut info: ImageInfo) -> ImageInfo {
        if let Some(ref policy) = self.policy {
            if !policy.resolve_icc(true) {
                info.source_color.icc_profile = None;
            }
            if !policy.resolve_exif(true) {
                info.embedded_metadata.exif = None;
            }
            if !policy.resolve_xmp(true) {
                info.embedded_metadata.xmp = None;
            }
        }
        info
    }

    fn check_input_size(&self, data: &[u8]) -> Result<(), At<DecodeError>> {
        if let Some(max) = self.input_size_limit
            && data.len() as u64 > max
        {
            return Err(at!(DecodeError::InvalidParameter(alloc::format!(
                "input size {} exceeds limit {}",
                data.len(),
                max
            ))));
        }
        Ok(())
    }

    fn do_decode(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        // Honor cancellation before any work, and never swallow a
        // cancellation from the lossy fast path by retrying the general
        // path — a pre-stopped token must fail the decode.
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop).map_err(|e| at!(DecodeError::Cancelled(e)))?;
        }
        self.check_input_size(data)?;

        if let Ok(info) = crate::ImageInfo::from_webp(data) {
            self.limits
                .check_dimensions(info.width, info.height)
                .map_err(|e| at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))?;
        }

        // Try lossy VP8 direct path first (single-pass RGB / RGBA / BGRA, preserves
        // WebPDemuxer last-chunk & simple-VP8 truncation semantics).
        match self.do_decode_lossy(data) {
            Ok(result) => return Ok(result),
            // Preserve the cancellation trace — don't retry the general path.
            Err(e) if matches!(e.error(), DecodeError::Cancelled(_)) => return Err(e),
            Err(_) => {}
        }

        // General path (lossless VP8L, animation, etc) — single-pass RGB / RGBA / BGRA.
        self.do_decode_general(data)
    }

    /// Decode lossy VP8 direct path (single-pass RGB8, RGBA8, or BGRA8 with alpha).
    fn do_decode_lossy(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        use crate::decoder::vp8v2::OutputFormat;

        let native_info = crate::ImageInfo::from_webp(data).ok();
        let has_alpha = native_info.as_ref().is_some_and(|i| i.has_alpha);
        let want_bgra = has_alpha && self.preferred.contains(&PixelFormat::BGRA8_SRGB);
        let (out_fmt, base_spec) = if want_bgra {
            (OutputFormat::Bgra, PixelFormat::BGRA8_SRGB)
        } else if has_alpha {
            (OutputFormat::Rgba, PixelFormat::RGBA8_SRGB)
        } else {
            (OutputFormat::Rgb, PixelFormat::RGB8_SRGB)
        };

        let mut req = DecodeRequest::new(&self.config, data);
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        if let Some(stop) = stop {
            req = req.stop(stop);
        }
        if let Some(pulse) = pulse {
            req = req.pulse(pulse);
        }
        let (pixels, w, h) = req.decode_lossy_format(out_fmt)?;

        let w = u32::from(w);
        let h = u32::from(h);
        let buf = PixelBuf::from_bytes(pixels, w, h, base_spec)
            .map_err(|_| at!(DecodeError::InvalidParameter("pixel count mismatch".into())))?;

        let info = if let Some(ref ni) = native_info {
            to_image_info(ni, None)
        } else {
            ImageInfo::new(w, h, ImageFormat::WebP)
                .with_alpha(has_alpha)
                .with_bit_depth(8)
                .with_channel_count(if has_alpha { 4 } else { 3 })
        };
        let descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
            buf.format().layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)?;
        let info = self.apply_policy_to_info(info);
        let descriptor = retained_decode_spec(descriptor, &info)?;
        let buf = buf
            .relabel_format(descriptor)
            .map_err(decode_buffer_error)?
            .with_origin(info.source_color.color_origin());

        let mut output = DecodeOutput::new(buf, info);
        if let Ok(probe) = crate::detect::probe(data) {
            output = output.with_source_encoding_details(probe);
        }
        Ok(output)
    }

    /// General decode path (handles lossless VP8L, animation frames, etc.).
    fn do_decode_general(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        use crate::decoder::vp8v2::OutputFormat;

        let mut req = DecodeRequest::new(&self.config, data);
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        if let Some(stop) = stop {
            req = req.stop(stop);
        }
        if let Some(pulse) = pulse {
            req = req.pulse(pulse);
        }

        let native_info = crate::ImageInfo::from_webp(data).ok();
        let (buf, w, h) = if let Some(ref ni) = native_info {
            let want_bgra = ni.has_alpha && self.preferred.contains(&PixelFormat::BGRA8_SRGB);
            let (out_fmt, base_spec) = if want_bgra {
                (OutputFormat::Bgra, PixelFormat::BGRA8_SRGB)
            } else if ni.has_alpha {
                (OutputFormat::Rgba, PixelFormat::RGBA8_SRGB)
            } else {
                (OutputFormat::Rgb, PixelFormat::RGB8_SRGB)
            };
            let (pixels, w, h) = req.decode_format(out_fmt)?;
            let buf = PixelBuf::from_bytes(pixels, w, h, base_spec)
                .map_err(|_| at!(DecodeError::InvalidParameter("pixel count mismatch".into())))?;
            (buf, w, h)
        } else {
            let (pixels, w, h, layout) = req.decode()?;
            let buf = match layout {
                PixelLayout::Rgb8 => PixelBuf::from_bytes(pixels, w, h, PixelFormat::RGB8_SRGB)
                    .map_err(|_| {
                        at!(DecodeError::InvalidParameter("pixel count mismatch".into()))
                    })?,
                PixelLayout::Rgba8 => PixelBuf::from_bytes(pixels, w, h, PixelFormat::RGBA8_SRGB)
                    .map_err(|_| {
                    at!(DecodeError::InvalidParameter("pixel count mismatch".into()))
                })?,
                _ => {
                    let mut rgba_req = DecodeRequest::new(&self.config, data);
                    let (stop, pulse) = native_controls(self.pulse.as_ref());
                    if let Some(stop) = stop {
                        rgba_req = rgba_req.stop(stop);
                    }
                    if let Some(pulse) = pulse {
                        rgba_req = rgba_req.pulse(pulse);
                    }
                    let (rgba_pixels, rw, rh) = rgba_req.decode_rgba()?;
                    PixelBuf::from_bytes(rgba_pixels, rw, rh, PixelFormat::RGBA8_SRGB).map_err(
                        |_| at!(DecodeError::InvalidParameter("pixel count mismatch".into())),
                    )?
                }
            };
            (buf, w, h)
        };

        let has_alpha = buf.format().layout().order().has_alpha_slot();
        let info = if let Some(ref ni) = native_info {
            to_image_info(ni, None)
        } else {
            ImageInfo::new(w, h, ImageFormat::WebP)
                .with_alpha(has_alpha)
                .with_bit_depth(8)
                .with_channel_count(if has_alpha { 4 } else { 3 })
        };
        let descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
            buf.format().layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)?;
        let info = self.apply_policy_to_info(info);
        let descriptor = retained_decode_spec(descriptor, &info)?;
        let buf = buf
            .relabel_format(descriptor)
            .map_err(decode_buffer_error)?
            .with_origin(info.source_color.color_origin());

        let mut output = DecodeOutput::new(buf, info);
        if let Ok(probe) = crate::detect::probe(data) {
            output = output.with_source_encoding_details(probe);
        }
        Ok(output)
    }
}

fn decode_color_error(error: At<zenpixels::ColorError>) -> At<DecodeError> {
    at!(DecodeError::InvalidParameter(alloc::format!("{error}")))
}

fn decode_orientation_error(error: At<zenpixels_convert::ConvertError>) -> At<DecodeError> {
    match error.error() {
        zenpixels_convert::ConvertError::AllocationFailed => at!(DecodeError::MemoryLimitExceeded),
        _ => at!(DecodeError::InvalidParameter(alloc::format!("{error}"))),
    }
}

fn decode_buffer_error(error: At<zenpixels::BufferError>) -> At<DecodeError> {
    match error.error() {
        zenpixels::BufferError::AllocationFailed => at!(DecodeError::MemoryLimitExceeded),
        _ => at!(DecodeError::InvalidParameter(alloc::format!("{error}"))),
    }
}

fn retained_decode_spec(
    spec: PixelFormat,
    info: &ImageInfo,
) -> Result<PixelFormat, At<DecodeError>> {
    if let ColorSpace::Icc { profile, alpha, .. } = spec.color()
        && info.source_color.icc_profile.is_none()
    {
        let (primaries, transfer) = zenpixels::icc::IccIdentification::from_icc(profile).map_or(
            (zenpixels::Primaries::Unknown, Transfer::Unknown),
            |identified| (identified.primaries(), identified.transfer()),
        );
        return PixelFormat::new(
            spec.layout(),
            ColorSpace::SRGB
                .with_primaries(primaries)
                .with_transfer(transfer)
                .with_alpha(*alpha),
        )
        .map_err(decode_color_error);
    }
    Ok(spec)
}

fn negotiated_target_spec(
    source: &PixelFormat,
    preferred: &[PixelFormat],
    claims: zenpixels::SampleClaims,
) -> Option<PixelFormat> {
    const WEBP_DECODE_TARGETS: &[PixelFormat] = &[
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGB8_SRGB,
        PixelFormat::BGRA8_SRGB,
    ];
    let target = zencodec::decode::negotiate_decode_target(
        source,
        preferred,
        WEBP_DECODE_TARGETS,
        claims,
        zencodec::decode::DecodeNegotiationPolicy::PreferLosslessThenRequested,
    )?;
    source
        .with_layout_adapting_alpha(target.layout(), AlphaMode::Opaque)
        .ok()
}

/// Apply source-aware preferred format negotiation to decoded output.
fn negotiate_format(
    mut pixels: PixelBuf,
    preferred: &[PixelFormat],
) -> Result<PixelBuf, At<DecodeError>> {
    let Some(dst_fmt) =
        negotiated_target_spec(pixels.format(), preferred, pixels.attached_claims())
    else {
        return Ok(pixels);
    };

    // Fast zero-allocation in-place swizzle for RGBA8 -> BGRA8 preserving source color space.
    if pixels.format().layout() == SampleLayout::RGBA8 && dst_fmt.layout() == SampleLayout::BGRA8 {
        pixels
            .swizzle_in_place(zenpixels::ChannelOrder::Bgra)
            .map_err(decode_buffer_error)?;
        return Ok(pixels);
    }

    let policy =
        zenpixels_convert::ConvertPolicy::codec_fit().with_source_claims(pixels.attached_claims());
    Ok(
        zenpixels_convert::PixelPlan::convert(&pixels.as_view(), &dst_fmt, &policy)
            .unwrap_or(pixels),
    )
}

impl WebpDecoder<'_> {
    fn decode_with_orientation(
        self,
    ) -> Result<(DecodeOutput, Orientation), At<zencodec::CodecError>> {
        let output = self
            .do_decode(&self.data)
            .map_err(zencodec::CodecError::of)?;
        let output = if self.preferred.is_empty() {
            output
        } else {
            let (pixels, details) = output.into_parts();
            let pixels =
                negotiate_format(pixels, &self.preferred).map_err(zencodec::CodecError::of)?;
            DecodeOutput::from_parts(pixels, details)
        };
        // Honor the orientation hint. On the default `Preserve` path this is a
        // no-op (`hint_bakes` is false): pixels stay stored-orientation and the
        // info keeps the intrinsic EXIF tag. On `Correct`/`ExactTransform`/
        // `CorrectAndTransform` the resolved orientation is baked into the
        // pixels and the info reports display dims + `Identity`.
        apply_orientation_to_output(output, self.orientation).map_err(zencodec::CodecError::of)
    }
}

impl zencodec::decode::Decode for WebpDecoder<'_> {
    type Error = At<zencodec::CodecError>;

    fn decode(self) -> Result<DecodeOutput, Self::Error> {
        self.decode_with_orientation().map(|(output, _)| output)
    }
}

fn push_full_image_to_sink<'a>(
    job: WebpDecodeJob,
    data: Cow<'a, [u8]>,
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<OutputInfo, At<zencodec::CodecError>> {
    use zencodec::decode::DecodeJob;

    // DecodeRequest can recover a VP8 still when the strict metadata probe
    // rejects the container. Treat the completed decode as authoritative.
    let (output, orientation) = job.decoder(data, preferred)?.decode_with_orientation()?;
    let view = output.pixels();
    let (width, height, spec) = (view.width(), view.height(), view.format().clone());
    sink.begin(width, height, spec.clone())
        .map_err(wrap_sink_to_codec)?;
    zencodec::helpers::copy_rows_to_sink(sink, zencodec::decode::BatchMeta::final_rows(0), &view)
        .map_err(wrap_sink_to_codec)?;
    sink.finish().map_err(wrap_sink_to_codec)?;
    Ok(OutputInfo::full_decode(width, height, spec).with_orientation_applied(orientation))
}

// ── push_decoder dispatch ─────────────────────────────────────────────────

/// Return `true` iff the input is a lossy VP8 single image eligible for
/// zero-copy streaming decode.
///
/// The check is intentionally quick — just enough to decide between the
/// native streaming path and the full-decode fallback:
///
/// * `VP8 ` chunk after the RIFF/WEBP magic → lossy bitstream, eligible.
/// * `VP8X` chunk → inspect VP8X flags. Animations, VP8L bitstreams, and
///   truly unknown encodings disqualify; plain lossy (optionally with ALPH)
///   qualifies.
/// * Anything else (VP8L as the first chunk, truncated, unknown) is not
///   eligible.
fn is_lossy_streaming_candidate(data: &[u8]) -> bool {
    let Ok(info) = crate::detect::probe(data) else {
        return false;
    };
    !info.has_animation && matches!(info.bitstream, crate::detect::BitstreamType::Lossy { .. })
}

/// Native row-streaming `push_decoder` for lossy VP8.
///
/// Feeds each macroblock-row strip directly to the sink, skipping the
/// full-frame RGB/RGBA allocation of the fallback. For lossless (VP8L), animations, or lossy streams where the
/// internal streaming decoder cannot be constructed, transparently falls
/// back to the full-decode helper so the caller still gets a correct image.
fn push_decoder_impl<'a>(
    job: WebpDecodeJob,
    data: Cow<'a, [u8]>,
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<OutputInfo, At<zencodec::CodecError>> {
    // Fast path only applies to lossy single-image VP8. For VP8L, animation,
    // or anything the container scanner can't classify, fall back to the
    // helper-driven full decode — it handles all the same cases `decode()` does.
    if !is_lossy_streaming_candidate(&data) {
        return push_full_image_to_sink(job, data, sink, preferred);
    }

    // Dimension limit enforcement (matches `WebpDecoder::do_decode`).
    if let Ok(info) = crate::ImageInfo::from_webp(&data) {
        job.limits
            .check_dimensions(info.width, info.height)
            .map_err(|e| {
                zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))
            })?;
    }

    use zencodec::decode::{DecodeJob, StreamingDecode};

    // Clone stop out of the job so we can still check cancellation after
    // `streaming_decoder` consumes `job` below.
    let stop = job.pulse.clone();
    let fallback_job = job.clone();

    // Build the streaming decoder. If this rejects the input (e.g.
    // extra_y_rows < 2 — filter disabled — or any other edge case we
    // haven't pre-filtered), retry with the full-decode helper using a
    // cloned job so `self` is not consumed.
    let mut stream = match job.streaming_decoder(Cow::Borrowed(&data), preferred) {
        Ok(s) => s,
        Err(_) => {
            return push_full_image_to_sink(fallback_job, data, sink, preferred);
        }
    };

    let (width, height) = stream.dimensions();
    let descriptor = stream.descriptor().clone();
    // Tell the sink what's coming. After this, any error path must not
    // call `sink.finish()`.
    sink.begin(width, height, descriptor.clone())
        .map_err(wrap_sink_to_codec)?;

    while let Some((y_start, pixel_slice)) = stream.next_batch()? {
        // Cooperative cancellation between strips.
        if let Some(ref s) = stop {
            use enough::Stop;
            s.check()
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }

        zencodec::helpers::copy_rows_to_sink(
            sink,
            zencodec::decode::BatchMeta::final_rows(y_start),
            &pixel_slice,
        )
        .map_err(wrap_sink_to_codec)?;
    }

    sink.finish().map_err(wrap_sink_to_codec)?;

    Ok(OutputInfo::full_decode(width, height, descriptor))
}

// ── Streaming Decoder ─────────────────────────────────────────────────────

/// WebP scanline-batch decoder. Native lossy VP8 uses macroblock-row strips;
/// VP8L, animation first frames and settings requiring a full decode yield one
/// full-image batch. Both paths preserve the one-shot pixels and metadata.
pub struct WebpStreamingDecoder {
    inner: WebpStreamingInner,
}

enum WebpStreamingInner {
    Native(alloc::boxed::Box<Vp8StreamingDecoder>),
    Full(alloc::boxed::Box<FullImageStream>),
}

struct FullImageStream {
    pixels: PixelBuf,
    info: ImageInfo,
    emitted: bool,
}

impl WebpStreamingDecoder {
    fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        bpp: usize,
        preferred: &[PixelFormat],
        info: ImageInfo,
        dither_strength: u8,
        alloc_pref: crate::decoder::alloc_util::AllocPreference,
    ) -> Result<Self, At<DecodeError>> {
        Vp8StreamingDecoder::new(
            vp8_data,
            alpha_plane,
            bpp,
            preferred,
            info,
            dither_strength,
            alloc_pref,
        )
        .map(|native| Self {
            inner: WebpStreamingInner::Native(alloc::boxed::Box::new(native)),
        })
    }

    fn from_output(output: DecodeOutput) -> Self {
        let (pixels, details) = output.into_parts();
        Self {
            inner: WebpStreamingInner::Full(alloc::boxed::Box::new(FullImageStream {
                pixels,
                info: details.info,
                emitted: false,
            })),
        }
    }

    fn dimensions(&self) -> (u32, u32) {
        match &self.inner {
            WebpStreamingInner::Native(s) => (s.width, s.height),
            WebpStreamingInner::Full(full) => (full.pixels.width(), full.pixels.height()),
        }
    }

    fn descriptor(&self) -> &PixelFormat {
        match &self.inner {
            WebpStreamingInner::Native(s) => &s.descriptor,
            WebpStreamingInner::Full(full) => full.pixels.format(),
        }
    }
}

impl zencodec::decode::StreamingDecode for WebpStreamingDecoder {
    type Error = At<zencodec::CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, Self::Error> {
        match &mut self.inner {
            WebpStreamingInner::Native(native) => native.next_batch(),
            WebpStreamingInner::Full(full) => {
                if full.emitted {
                    return Ok(None);
                }
                full.emitted = true;
                Ok(Some((0, full.pixels.as_view())))
            }
        }
    }

    fn info(&self) -> &ImageInfo {
        match &self.inner {
            WebpStreamingInner::Native(native) => native.info(),
            WebpStreamingInner::Full(full) => &full.info,
        }
    }
}

struct Vp8StreamingDecoder {
    /// VP8 decoder context (owns row cache and decode state).
    ctx: crate::decoder::vp8v2::DecoderContext,
    /// Reusable strip buffer for RGB/RGBA output.
    strip_buf: Vec<u8>,
    /// Current MB row index (0-based, incremented after each next_batch).
    current_mby: usize,
    /// Total MB row count.
    mbheight: usize,
    /// Visible pixel width.
    width: u32,
    /// Visible pixel height.
    height: u32,
    /// Bytes per pixel (3 for RGB, 4 for RGBA).
    bpp: usize,
    /// Pixel descriptor for the output.
    descriptor: PixelFormat,
    /// Image info for the trait.
    info: Arc<ImageInfo>,
    origin: zenpixels::ColorOrigin,
    /// Decoded alpha plane (if VP8X with alpha). Applied per-strip.
    alpha_plane: Option<Vec<u8>>,
}

impl Vp8StreamingDecoder {
    /// Construct a streaming decoder from parsed VP8 data.
    ///
    /// `vp8_data` is the raw VP8 bitstream (after container parsing).
    /// `alpha_data` is the optional alpha chunk (already decompressed into a plane).
    fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        bpp: usize,
        preferred: &[PixelFormat],
        info: ImageInfo,
        dither_strength: u8,
        alloc_pref: crate::decoder::alloc_util::AllocPreference,
    ) -> Result<Self, At<DecodeError>> {
        let mut ctx =
            crate::decoder::vp8v2::DecoderContext::new().with_dithering_strength(dither_strength);
        // Set the allocation-fallibility policy BEFORE `read_frame_header`,
        // which triggers `ensure_capacity` (the untrusted-sized VP8 row cache).
        ctx.set_alloc_pref(alloc_pref);
        ctx.read_frame_header(vp8_data)?;

        let width = ctx.width();
        let height = ctx.height();
        let mbheight = usize::from(ctx.mbheight());
        let extra_y_rows = ctx.extra_y_rows();

        // Check that extra_y_rows >= 2 for streaming (fancy upsampling)
        if extra_y_rows < 2 {
            // Fallback: for no-filter case, streaming is not supported.
            // This is extremely rare (very high quality / filter disabled).
            return Err(at!(DecodeError::UnsupportedFeature(
                "streaming decode requires filter (extra_y_rows >= 2)".into(),
            )));
        }

        ctx.init_streaming_uv_buffers();

        // Determine output format
        let has_alpha = alpha_plane.is_some();
        let effective_bpp = if has_alpha { 4 } else { bpp };
        let mut descriptor = if has_alpha || effective_bpp == 4 {
            PixelFormat::RGBA8_SRGB
        } else {
            PixelFormat::RGB8_SRGB
        };

        // Apply BGRA negotiation
        if !preferred.is_empty()
            && preferred.contains(&PixelFormat::BGRA8_SRGB)
            && descriptor == PixelFormat::RGBA8_SRGB
        {
            descriptor = PixelFormat::BGRA8_SRGB;
        }

        descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
            descriptor.layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)?;

        // Max strip rows: last MB row may emit extra_y_rows + 16 rows.
        // For the first row of a single-row image, it's 16.
        let max_strip_rows = if mbheight == 1 { 16 } else { extra_y_rows + 16 };
        // One strip's worth of output, sized from the (untrusted) header width →
        // fallible by default. Guard the size against overflow from malicious
        // dimensions before allocating.
        let strip_buf_size = usize::from(width)
            .checked_mul(max_strip_rows)
            .and_then(|n| n.checked_mul(effective_bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let strip_buf = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, strip_buf_size)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;

        Ok(Self {
            ctx,
            strip_buf,
            current_mby: 0,
            mbheight,
            width: u32::from(width),
            height: u32::from(height),
            bpp: effective_bpp,
            descriptor,
            origin: info.source_color.color_origin(),
            info: Arc::new(info),
            alpha_plane,
        })
    }
}

impl zencodec::decode::StreamingDecode for Vp8StreamingDecoder {
    type Error = At<zencodec::CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, At<zencodec::CodecError>> {
        if self.current_mby >= self.mbheight {
            return Ok(None);
        }

        let mby = self.current_mby;
        let (y_start, num_rows) = self
            .ctx
            .decode_strip_mb_row(mby, &mut self.strip_buf, self.bpp)
            .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;

        self.current_mby += 1;

        if num_rows == 0 {
            return Ok(None);
        }

        let width = self.width as usize;
        let row_bytes = width * self.bpp;
        let strip_bytes = num_rows * row_bytes;

        // Apply alpha plane if present
        if let Some(ref alpha) = self.alpha_plane
            && self.bpp == 4
        {
            let fw = width;
            for row in 0..num_rows {
                let img_y = y_start + row;
                if img_y >= self.height as usize {
                    break;
                }
                for x in 0..fw {
                    let alpha_index = img_y * fw + x;
                    let strip_index = row * row_bytes + x * 4 + 3;
                    if alpha_index < alpha.len() && strip_index < self.strip_buf.len() {
                        self.strip_buf[strip_index] = alpha[alpha_index];
                    }
                }
            }
        }

        // Apply RGBA→BGRA swizzle if negotiated
        if self.descriptor.layout().order() == ChannelOrder::Bgra {
            let strip_data = &mut self.strip_buf[..strip_bytes];
            let _ = crate::packed_pixels::rgba_to_bgra_inplace(strip_data);
        }

        let slice = PixelView::new(
            &self.strip_buf[..strip_bytes],
            self.width,
            num_rows as u32,
            row_bytes,
            &self.descriptor,
        )
        .map_err(|_| {
            zencodec::CodecError::of(at!(DecodeError::InvalidParameter(
                "strip slice mismatch".into()
            )))
        })?;

        Ok(Some((y_start as u32, slice.with_origin(&self.origin))))
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }
}

// ── Full Frame Decoder ──────────────────────────────────────────────────────

/// Owned data for the self-referential animation decoder.
struct AnimDecoderOwner {
    data: Vec<u8>,
    config: DecodeConfig,
}

// self_cell exposes a safe owner/dependent API. AnimationDecoder<'a> is
// covariant in 'a, which allows borrowing the dependent.
self_cell::self_cell! {
    struct OwnedAnimDecoder {
        owner: AnimDecoderOwner,
        #[covariant]
        dependent: AnimationDecoder,
    }
}

/// Animation WebP full-frame decoder.
///
/// Decodes frames lazily — each `render_next_frame` call decodes exactly one
/// frame via the underlying [`AnimationDecoder`]. Zero per-frame allocations
/// on the borrowing path (`render_next_frame`); one allocation on the owned
/// path (`render_next_frame_owned`).
///
/// Memory usage is O(canvas_size) instead of O(N_frames × canvas_size).
///
/// The [`AnimationDecoder`] borrows `&[u8]` from the input data. A self-referential
/// struct (`OwnedAnimDecoder` via `self_cell`) stores the owned data alongside
/// the borrowing decoder, satisfying the `'static` requirement on `AnimationFrameDec`.
pub struct WebpAnimationFrameDecoder {
    inner: WebpAnimationInner,
}

enum WebpAnimationInner {
    Native(alloc::boxed::Box<NativeAnimationFrameDecoder>),
    Still(alloc::boxed::Box<StillAnimation>),
}

struct StillAnimation {
    pixels: Option<PixelBuf>,
    info: ImageInfo,
    emitted: bool,
}

impl zencodec::decode::AnimationFrameDecoder for WebpAnimationFrameDecoder {
    type Error = At<zencodec::CodecError>;

    fn wrap_sink_error(err: SinkError) -> Self::Error {
        NativeAnimationFrameDecoder::wrap_sink_error(err)
    }

    fn info(&self) -> &ImageInfo {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.info(),
            WebpAnimationInner::Still(still) => &still.info,
        }
    }

    fn frame_count(&self) -> Option<u32> {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.frame_count(),
            WebpAnimationInner::Still(_) => Some(1),
        }
    }

    fn loop_count(&self) -> Option<u32> {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.loop_count(),
            WebpAnimationInner::Still(_) => None,
        }
    }

    fn render_next_frame(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<AnimationFrame<'_>>, Self::Error> {
        if let Some(stop) = pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        match &mut self.inner {
            WebpAnimationInner::Native(native) => native.render_next_frame(pulse),
            WebpAnimationInner::Still(still) => {
                if still.emitted {
                    return Ok(None);
                }
                still.emitted = true;
                Ok(still
                    .pixels
                    .as_ref()
                    .map(|pixels| AnimationFrame::new(pixels.as_view(), 0, 0)))
            }
        }
    }

    fn render_next_frame_owned(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<OwnedAnimationFrame>, Self::Error> {
        if let Some(stop) = pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        match &mut self.inner {
            WebpAnimationInner::Native(native) => native.render_next_frame_owned(pulse),
            WebpAnimationInner::Still(still) => {
                if still.emitted {
                    return Ok(None);
                }
                still.emitted = true;
                Ok(still
                    .pixels
                    .take()
                    .map(|pixels| OwnedAnimationFrame::new(pixels, 0, 0)))
            }
        }
    }
    fn render_next_frame_to_sink(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
    ) -> Result<Option<OutputInfo>, Self::Error> {
        if let WebpAnimationInner::Native(native) = &mut self.inner {
            return native.render_next_frame_to_sink(pulse, sink);
        }
        zencodec::helpers::copy_frame_to_sink(self, pulse, sink)
    }
}

struct NativeAnimationFrameDecoder {
    decoder: OwnedAnimDecoder,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    failed: bool,
    /// Reusable buffer for composited frame data. Pre-allocated to canvas size;
    /// reused across frames without reallocating.
    frame_buf: Vec<u8>,
    /// Allocation policy for re-creating `frame_buf` after it was taken.
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
    stored_width: u32,
    stored_height: u32,
    orientation: Orientation,
    origin: zenpixels::ColorOrigin,
    /// Duration of the most recently decoded frame.
    current_duration_ms: u32,
    /// Native format produced by `AnimationDecoder` before preferred-format conversion.
    native_spec: PixelFormat,
    /// Interpretation shared by every composited frame.
    frame_spec: PixelFormat,
    /// Frame index of the next frame to yield.
    next_frame_index: u32,
    /// Frames before this index are decoded (for compositing) but not returned.
    start_frame_index: u32,
    /// Whether we've already skipped past start_frame_index.
    frames_skipped: bool,
    info: Arc<ImageInfo>,
    total_frames: u32,
    anim_loop_count: Option<u32>,
    /// Resource limits for frame count and animation duration enforcement.
    limits: ResourceLimits,
    /// Accumulated duration of all yielded frames in milliseconds.
    accumulated_duration_ms: u64,
}

impl NativeAnimationFrameDecoder {
    /// Decode and discard frames before `start_frame_index` (needed for
    /// correct compositing state). Called lazily on first `render_next_frame`.
    fn skip_to_start(&mut self, pulse: &dyn how_far::Pulse) -> Result<(), At<DecodeError>> {
        if self.frames_skipped {
            return Ok(());
        }
        self.frames_skipped = true;
        let skip_count = self.start_frame_index as usize;
        for _ in 0..skip_count {
            let done = self
                .decoder
                .with_dependent_mut(|_, anim| match anim.decode_next_with_pulse(pulse) {
                    Ok(Some(info)) => Ok(Some(info.duration_ms)),
                    Ok(None) => Ok(None),
                    Err(e) => Err(e),
                })
                .at()?;
            let Some(duration) = done else {
                break;
            };
            self.record_frame(duration)?;
        }
        Ok(())
    }

    /// Decode next frame into `self.frame_buf` (zero-alloc: reuses buffer).
    /// Returns `true` if a frame was decoded, `false` if no more frames.
    fn decode_next_into_buf(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> Result<bool, At<DecodeError>> {
        // Re-allocate if frame_buf was taken by render_next_frame_owned.
        let expected_size = self.info.width as usize
            * self.info.height as usize
            * self.frame_spec.layout().bytes_per_pixel();
        if self.frame_buf.len() < expected_size {
            crate::decoder::alloc_util::try_resize_zeroed(
                self.alloc_pref,
                true,
                &mut self.frame_buf,
                expected_size,
            )
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        }

        let frame_buf = &mut self.frame_buf;
        let native_layout = self.native_spec.layout();
        let target_layout = self.frame_spec.layout();
        let in_place_swizzle =
            native_layout == SampleLayout::RGBA8 && target_layout == SampleLayout::BGRA8;
        let same_bpp_path = native_layout == target_layout || in_place_swizzle;

        let result = self.decoder.with_dependent_mut(|_, anim| {
            let Some(frame) = anim.decode_next_with_pulse(pulse).at()? else {
                return Ok(None);
            };
            let data = anim.current_frame_data();
            if same_bpp_path {
                if self.orientation.is_identity() {
                    frame_buf[..expected_size].copy_from_slice(data);
                } else {
                    let src = PixelView::from_bytes(
                        data,
                        self.stored_width,
                        self.stored_height,
                        &self.native_spec,
                    )
                    .map_err(decode_buffer_error)?;
                    let stride = self.info.width as usize * native_layout.bytes_per_pixel();
                    let mut dst = zenpixels::PixelViewMut::new(
                        &mut frame_buf[..expected_size],
                        self.info.width,
                        self.info.height,
                        stride,
                        &self.native_spec,
                    )
                    .map_err(decode_buffer_error)?;
                    zenpixels_convert::orient::apply_orientation_into(
                        &src,
                        self.orientation,
                        &mut dst,
                    )
                    .map_err(decode_orientation_error)?;
                }
            } else {
                let src = PixelView::from_bytes(
                    data,
                    self.stored_width,
                    self.stored_height,
                    &self.native_spec,
                )
                .map_err(decode_buffer_error)?;
                let dst_stride = self.info.width as usize * target_layout.bytes_per_pixel();
                let mut dst = zenpixels::PixelViewMut::new(
                    &mut frame_buf[..expected_size],
                    self.info.width,
                    self.info.height,
                    dst_stride,
                    &self.frame_spec,
                )
                .map_err(decode_buffer_error)?;
                let policy = zenpixels_convert::ConvertPolicy::codec_fit();
                if self.orientation.is_identity() {
                    zenpixels_convert::PixelPlan::convert_into(&src, &mut dst, &policy)
                        .map_err(|e| at!(DecodeError::InvalidParameter(e.to_string())))?;
                } else {
                    let oriented =
                        zenpixels_convert::orient::apply_orientation(&src, self.orientation)
                            .map_err(decode_orientation_error)?;
                    zenpixels_convert::PixelPlan::convert_into(
                        &oriented.as_view(),
                        &mut dst,
                        &policy,
                    )
                    .map_err(|e| at!(DecodeError::InvalidParameter(e.to_string())))?;
                }
            }
            Ok::<_, At<DecodeError>>(Some(frame.duration_ms))
        })?;

        match result {
            Some(duration_ms) => {
                self.current_duration_ms = duration_ms;
                // Apply RGBA→BGRA swizzle in-place if preferred.
                if in_place_swizzle {
                    crate::packed_pixels::rgba_to_bgra_inplace(
                        &mut self.frame_buf[..expected_size],
                    )
                    .expect("validated 4bpp animation canvas");
                }
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn record_frame(&mut self, duration_ms: u32) -> Result<(), At<DecodeError>> {
        self.next_frame_index = self
            .next_frame_index
            .checked_add(1)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        self.accumulated_duration_ms = self
            .accumulated_duration_ms
            .checked_add(u64::from(duration_ms))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        self.limits
            .check_frames(self.next_frame_index)
            .and_then(|_| self.limits.check_animation_ms(self.accumulated_duration_ms))
            .map_err(|e| at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))
    }

    fn advance(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<u32>, At<DecodeError>> {
        if self.failed {
            return Err(at!(DecodeError::InvalidParameter(
                "animation decoder has failed".into()
            )));
        }
        // One unit per decoded frame to the job's pulse when it can report;
        // otherwise it is only a stop (see `native_controls`).
        let job = self.pulse.clone();
        let (job_stop, job_report) = native_controls(job.as_ref());
        let stops = AnimationStops {
            job: job_stop,
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        let base: &dyn how_far::Pulse = job_report.unwrap_or(&how_far::NoPulse);
        let ctl = how_far::WithStop::borrowed(base, &stops);
        let result = (|| {
            enough::Stop::check(&ctl).map_err(|e| at!(DecodeError::from(e)))?;
            self.skip_to_start(&ctl)?;
            if !self.decode_next_into_buf(&ctl)? {
                return Ok(None);
            }
            let index = self.next_frame_index;
            self.record_frame(self.current_duration_ms)?;
            Ok(Some(index))
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

impl zencodec::decode::AnimationFrameDecoder for NativeAnimationFrameDecoder {
    type Error = At<zencodec::CodecError>;

    fn wrap_sink_error(err: SinkError) -> At<zencodec::CodecError> {
        zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{err}"))))
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }

    fn frame_count(&self) -> Option<u32> {
        Some(self.total_frames)
    }

    fn loop_count(&self) -> Option<u32> {
        self.anim_loop_count
    }

    fn render_next_frame(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<AnimationFrame<'_>>, At<zencodec::CodecError>> {
        let Some(idx) = self.advance(pulse).map_err(zencodec::CodecError::of)? else {
            return Ok(None);
        };

        let slice = PixelView::from_bytes(
            &self.frame_buf,
            self.info.width,
            self.info.height,
            &self.frame_spec,
        )
        .map_err(decode_buffer_error)
        .map_err(zencodec::CodecError::of)?
        .with_origin(&self.origin);
        Ok(Some(AnimationFrame::new(
            slice,
            self.current_duration_ms,
            idx,
        )))
    }

    fn render_next_frame_owned(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<OwnedAnimationFrame>, At<zencodec::CodecError>> {
        let Some(idx) = self.advance(pulse).map_err(zencodec::CodecError::of)? else {
            return Ok(None);
        };

        // Take the frame_buf for the owned PixelBuf. A fresh buffer will
        // be allocated on the next call (unavoidable for owned output).
        let data = core::mem::take(&mut self.frame_buf);
        let buf = PixelBuf::from_bytes(
            data,
            self.info.width,
            self.info.height,
            self.frame_spec.clone(),
        )
        .map_err(|_| {
            zencodec::CodecError::of(at!(DecodeError::InvalidParameter(
                "frame size mismatch".into()
            )))
        })?;
        let buf = buf.with_origin(self.origin.clone());
        Ok(Some(OwnedAnimationFrame::new(
            buf,
            self.current_duration_ms,
            idx,
        )))
    }

    fn render_next_frame_to_sink(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
    ) -> Result<Option<OutputInfo>, Self::Error> {
        let orientation = self.orientation;
        Ok(zencodec::helpers::copy_frame_to_sink(self, pulse, sink)?
            .map(|info| info.with_orientation_applied(orientation)))
    }
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Convert a native `crate::ImageInfo` to a `zencodec::ImageInfo`.
///
/// `loop_count` is optional because lightweight probing paths may not have
/// parsed the ANIM chunk. When available (e.g. from the animation decoder),
/// pass `Some(count)` where `0` means infinite looping.
fn to_image_info(native: &crate::ImageInfo, loop_count: Option<Option<u32>>) -> ImageInfo {
    let channel_count: u8 = if native.has_alpha { 4 } else { 3 };
    let mut info = ImageInfo::new(native.width, native.height, ImageFormat::WebP)
        .with_alpha(native.has_alpha)
        .with_bit_depth(8)
        .with_channel_count(channel_count)
        .with_sequence(if native.has_animation {
            ImageSequence::Animation {
                frame_count: Some(native.frame_count),
                loop_count: loop_count.unwrap_or(None),
                random_access: false,
            }
        } else {
            ImageSequence::Single
        });
    if let Some(ref icc) = native.icc_profile {
        // WebP signals color only via the ICCP chunk (no CICP carrier), so an
        // embedded profile is authoritative. Set it explicitly rather than
        // relying on `ColorAuthority`'s default.
        info = info
            .with_icc_profile(icc.clone())
            .with_color_authority(zencodec::color::ColorAuthority::Icc);
    }
    if let Some(ref exif) = native.exif {
        // Extract orientation from EXIF before storing the raw blob.
        // WebP EXIF is raw TIFF bytes (no Exif\0\0 prefix).
        if let Some(orient_val) = crate::exif_orientation::parse_orientation(exif) {
            info = info.with_orientation(Orientation::from_exif(orient_val).unwrap_or_default());
        }
        info = info.with_exif(exif.clone());
    }
    if let Some(ref xmp) = native.xmp {
        info = info.with_xmp(xmp.clone());
    }
    info
}

// ── Orientation baking ──────────────────────────────────────────────────────
//
// WebP carries orientation only as the EXIF `Orientation` tag (TIFF tag 274);
// the bitstream dimensions are always the stored (coded) dimensions. So unlike
// HEIC's container `irot`/`imir` (which the probe folds into display dims),
// `to_image_info` always reports the coded dims + the intrinsic EXIF tag — which
// is exactly the `Preserve` contract. The bake path below transforms the decoded
// pixels and rewrites the reported dims/tag for the non-`Preserve` hints.

/// Whether `hint` puts the decoder on the bake path (transform the pixels) vs.
/// the preserve path (leave them stored-orientation).
///
/// Resolve the net [`Orientation`] to bake into the *stored* pixels for a given
/// hint, given the image's intrinsic EXIF `orientation`.
///
/// - [`Preserve`](OrientationHint::Preserve): nothing to bake — returns
///   [`Identity`](Orientation::Identity) (callers gate on [`OrientationHint::bakes`] first,
///   so this arm is only a defensive default).
/// - [`Correct`](OrientationHint::Correct): the intrinsic orientation (applying
///   it to stored pixels yields the upright image).
/// - [`ExactTransform`](OrientationHint::ExactTransform): the literal transform,
///   ignoring EXIF.
/// - [`CorrectAndTransform`](OrientationHint::CorrectAndTransform): the intrinsic
///   correction first, then the requested transform.
fn resolve_orientation(hint: OrientationHint, intrinsic: Orientation) -> Orientation {
    match hint {
        OrientationHint::Preserve => Orientation::Identity,
        OrientationHint::Correct => intrinsic,
        OrientationHint::ExactTransform(t) => t,
        OrientationHint::CorrectAndTransform(t) => intrinsic.then(t),
        // `OrientationHint` is `#[non_exhaustive]`; treat any future variant as a
        // no-op bake rather than guessing — the reported tag stays consistent.
        _ => Orientation::Identity,
    }
}

/// Bake `hint` into a decoded [`DecodeOutput`].
///
/// On the [`Preserve`](OrientationHint::Preserve) path ([`OrientationHint::bakes`] is
/// `false`) the output is returned unchanged: pixels stay in stored orientation
/// and `ImageInfo` keeps the stored dims + intrinsic EXIF tag that
/// [`to_image_info`] already set.
///
/// Otherwise the resolved orientation (see [`resolve_orientation`]) is physically
/// applied to the pixels via [`zenpixels_convert::orient::apply_orientation_owned`],
/// and the reported `ImageInfo` is rewritten to the baked buffer's dimensions
/// with [`Orientation::Identity`] (the pixels are final — no orientation remains
/// to apply). The intrinsic EXIF orientation is read from the `ImageInfo` the
/// decode path already computed, so it matches what `probe()` reports.
fn apply_orientation_to_output(
    output: DecodeOutput,
    hint: OrientationHint,
) -> Result<(DecodeOutput, Orientation), At<DecodeError>> {
    if !hint.bakes() {
        return Ok((output, Orientation::Identity));
    }
    let (buf, mut details) = output.into_parts();
    let resolved = resolve_orientation(hint, details.info.orientation);
    let baked = zenpixels_convert::orient::apply_orientation_owned(buf, resolved)
        .map_err(decode_orientation_error)?;

    details.info.width = baked.width();
    details.info.height = baked.height();
    details.info = details.info.with_orientation(Orientation::Identity);
    Ok((DecodeOutput::from_parts(baked, details), resolved))
}

/// Rewrite a probe [`ImageInfo`] (stored dims + intrinsic EXIF tag, as produced
/// by [`to_image_info`]) to match what [`apply_orientation_to_output`] will
/// report for `hint`.
///
/// On the [`Preserve`](OrientationHint::Preserve) path the info is returned
/// unchanged. On a bake hint the dims are set to the resolved orientation's
/// output geometry and the tag becomes [`Orientation::Identity`].
fn report_probe_for_hint(mut info: ImageInfo, hint: OrientationHint) -> ImageInfo {
    if !hint.bakes() {
        return info;
    }
    let resolved = resolve_orientation(hint, info.orientation);
    let (ow, oh) = resolved.output_dimensions(info.width, info.height);
    info.width = ow;
    info.height = oh;
    info.with_orientation(Orientation::Identity)
}

/// A stored job pulse as the native layer takes it: the native requests check
/// a pulse and a stop separately, so one value passed as both would be checked
/// twice per poll. A pulse that can report is the native pulse and checks
/// itself. One that never reports is only a stop: zencodec's deprecated
/// `with_stop` wraps its token in `how_far::StopOnly`, so it polls exactly where
/// the token did, and skipping its reports skips only counting work.
fn native_controls(
    pulse: Option<&how_far::SharedPulse>,
) -> (Option<&dyn enough::Stop>, Option<&dyn how_far::Pulse>) {
    match pulse {
        Some(pulse) if how_far::Report::may_report(pulse) => (None, Some(pulse)),
        Some(pulse) => (Some(pulse), None),
        None => (None, None),
    }
}

/// The job's and a call's cancellation, checked in that order.
struct AnimationStops<'a> {
    job: Option<&'a dyn enough::Stop>,
    call: Option<&'a dyn enough::Stop>,
}
impl enough::Stop for AnimationStops<'_> {
    fn check(&self) -> Result<(), enough::StopReason> {
        if let Some(s) = self.job {
            s.check()?;
        }
        if let Some(s) = self.call {
            s.check()?;
        }
        Ok(())
    }
}

fn active_icc(color: &ColorSpace) -> Option<&Arc<[u8]>> {
    match color {
        ColorSpace::Icc { profile, .. } => Some(profile),
        _ => None,
    }
}

fn encode_buffer_error(error: At<zenpixels::BufferError>) -> At<EncodeError> {
    match error.error() {
        zenpixels::BufferError::AllocationFailed => at!(EncodeError::LimitExceeded(
            zencodec::errors::LimitKind::Memory,
            "pixel row packing allocation failed".into(),
        )),
        _ => at!(EncodeError::InvalidBufferSize(alloc::format!("{error}"))),
    }
}

/// Shared still/animation lowering: WebP has ICC as its sole color carrier.
fn resolve_webp_icc<'a>(
    spec: &'a PixelFormat,
    authored_icc: Option<&'a Arc<[u8]>>,
    mut cicp: Option<zencodec::Cicp>,
    policy: zencodec::ColorEmitPolicy,
    layout: PixelLayout,
) -> Result<Option<Cow<'a, [u8]>>, At<EncodeError>> {
    // Gray expands to RGB, RGBX loses its padding and the native float
    // adapter writes sRGB-transfer codes. Plan against the stored samples.
    let alpha = match layout {
        PixelLayout::La8 | PixelLayout::Rgba8 | PixelLayout::Bgra8 | PixelLayout::Argb8 => {
            AlphaMode::Straight
        }
        _ => AlphaMode::None,
    };
    let active = active_icc(spec.color());
    if let (Some(active), Some(authored)) = (active, authored_icc)
        && active != authored
    {
        return Err(at!(EncodeError::IccSynthesisUnavailable(
            "authored ICC differs from the current RGB ICC".into()
        )));
    }
    let mut source = zencodec::SourceColor::default().with_channel_count(3);
    let mut current = match spec.color() {
        ColorSpace::Gray {
            transfer,
            range,
            diffuse_white,
            ..
        } => ColorSpace::Rgb {
            primaries: zenpixels::Primaries::Bt709,
            transfer: *transfer,
            range: *range,
            alpha,
            diffuse_white: *diffuse_white,
        },
        color => color.clone().with_alpha(alpha),
    };
    if spec.layout().sample() == SampleType::F32 {
        current = current.with_transfer(Transfer::Srgb);
        if let Some(c) = cicp.as_mut()
            && c.transfer_characteristics == 8
        {
            c.transfer_characteristics = 13;
        }
    }

    let icc = authored_icc.or(active);
    if let Some(icc) = icc {
        if zenpixels::IccColorSpace::from_icc(icc) != Some(zenpixels::IccColorSpace::Rgb) {
            return Err(at!(EncodeError::IccSynthesisUnavailable(
                "WebP output requires an RGB ICC profile".into()
            )));
        }
        // The legacy metadata entry point also permits an explicit ICC
        // declaration for RGB byte views made with the default spec.
        current = ColorSpace::Icc {
            profile: icc.clone(),
            color_channels: 3,
            alpha,
            intent: zenpixels::RenderingIntent::RelativeColorimetric,
        };
        source = source
            .with_icc_profile(icc.clone())
            .with_color_authority(zencodec::color::ColorAuthority::Icc);
    } else if let Some(c) = cicp {
        source = source
            .with_cicp(c)
            .with_color_authority(zencodec::color::ColorAuthority::Cicp);
        if current == ColorSpace::SRGB.with_alpha(alpha) {
            if c.matrix_coefficients != 0 || !c.full_range {
                return Err(at!(EncodeError::IccSynthesisUnavailable(
                    "CICP must describe full-range RGB codes for WebP ICC export".into()
                )));
            }
            current = c.to_color_space(alpha).unwrap_or_else(|_| {
                ColorSpace::SRGB
                    .with_alpha(alpha)
                    .with_primaries(zenpixels::Primaries::Unknown)
                    .with_transfer(Transfer::Unknown)
            });
        }
    }

    let plan = zencodec::color::resolve_color_emit(&source, &current, &ENCODE_CAPABILITIES, policy)
        .map_err(|error| {
            let message = if matches!(
                current,
                ColorSpace::Rgb {
                    transfer: Transfer::Hlg(_),
                    ..
                }
            ) {
                "HLG needs an explicit rendering-qualified RGB ICC profile".into()
            } else {
                alloc::format!("{error}")
            };
            at!(EncodeError::IccSynthesisUnavailable(message))
        })?;
    match plan.icc {
        zencodec::color::IccDisposition::KeepSource => {
            Ok(icc.map(|profile| Cow::Borrowed(profile.as_ref())))
        }
        zencodec::color::IccDisposition::Drop => Ok(None),
        zencodec::color::IccDisposition::SynthesizeFrom(cicp) => {
            use zenpixels_convert::icc_profiles::SynthesizedIcc;
            match SynthesizedIcc::for_cicp(cicp) {
                SynthesizedIcc::Profile(bytes) => Ok(Some(bytes)),
                outcome => Err(at!(EncodeError::IccSynthesisUnavailable(alloc::format!(
                    "CICP primaries {} / transfer {} ({outcome:?}); {}",
                    cicp.color_primaries,
                    cicp.transfer_characteristics,
                    if cicp.transfer_characteristics == 18 {
                        "supply an ICC profile with explicit HLG rendering or convert to a supported output"
                    } else if matches!(outcome, SynthesizedIcc::IccDbDisabled) {
                        "enable cms (ICC database) or supply an RGB ICC profile"
                    } else {
                        "supply an RGB ICC profile or convert to a supported output"
                    }
                )))),
            }
        }
        zencodec::color::IccDisposition::SynthesizeGrayFrom(_) => {
            Err(at!(EncodeError::IccSynthesisUnavailable(
                "gray inputs expand to RGB before WebP ICC export".into()
            )))
        }
        _ => Err(at!(EncodeError::IccSynthesisUnavailable(
            "unsupported ICC emission disposition".into()
        ))),
    }
}

#[cfg(test)]
mod tests {

    /// `push_rows` + `finish` must give the bytes `encode` gives: lossy and
    /// lossless, RGB8 and RGBA8, odd and even sizes, every strip height, every
    /// lossy method (method >= 1 selects libwebp-exact chroma, which the
    /// removed row-pair YUV accumulator did not use).
    #[test]
    fn push_rows_matches_one_shot_bytes() {
        use zencodec::encode::{EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, RowEncoder};
        for (w, h) in [(1u32, 1u32), (2, 2), (3, 5), (17, 9), (67, 45)] {
            for desc in [PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB] {
                let bpp = desc.layout().bytes_per_pixel();
                let px: Vec<u8> = (0..(w * h) as usize * bpp)
                    .map(|i| (i * 37 % 251) as u8 ^ (i / 7) as u8)
                    .collect();
                let stride = w as usize * bpp;
                let whole = || PixelView::new(&px, w, h, stride, &desc).unwrap();
                let mut configs: Vec<(alloc::string::String, WebpEncoderConfig)> = (0..=6u8)
                    .map(|m| {
                        (
                            alloc::format!("lossy m{m}"),
                            WebpEncoderConfig::lossy().with_quality(80.0).with_method(m),
                        )
                    })
                    .collect();
                configs.push(("lossless".into(), WebpEncoderConfig::lossless()));
                for (name, cfg) in configs {
                    let want = cfg
                        .clone()
                        .job()
                        .encoder()
                        .unwrap()
                        .encode(whole())
                        .unwrap()
                        .into_vec();
                    let decl = EncodeDeclaration::new(w, h, desc.clone());
                    for strip in [1u32, 2, 3, 7, h] {
                        let mut enc = cfg.clone().job().row_encoder(&decl).unwrap();
                        let mut y = 0;
                        while y < h {
                            let n = strip.min(h - y);
                            let s = PixelView::new(
                                &px[y as usize * stride..(y + n) as usize * stride],
                                w,
                                n,
                                stride,
                                &desc,
                            )
                            .unwrap();
                            enc.push_rows(s).unwrap();
                            y += n;
                        }
                        let got = enc.finish().unwrap().into_vec();
                        assert_eq!(
                            got, want,
                            "{w}x{h} {desc:?} {name} strip {strip}: push_rows differs from encode"
                        );
                    }
                }
            }
        }
    }
    use alloc::vec;

    use super::*;
    use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
    use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};

    fn make_rgb8_pixels(w: u32, h: u32) -> PixelBuf {
        let mut buf = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
        let mut s = buf.as_view_mut();
        for y in 0..h {
            let row = s.row_mut(y);
            for (i, b) in row.iter_mut().enumerate() {
                *b = ((y * w * 3 + i as u32) % 256) as u8;
            }
        }
        buf
    }

    fn make_rgba8_pixels(w: u32, h: u32) -> PixelBuf {
        let mut buf = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB).unwrap();
        let mut s = buf.as_view_mut();
        for y in 0..h {
            let row = s.row_mut(y);
            for chunk in row.as_chunks_mut::<4>().0 {
                *chunk = [100, 150, 200, 255];
            }
        }
        buf
    }

    #[test]
    fn roundtrip_rgb8_lossy() {
        let buf = make_rgb8_pixels(64, 64);
        let enc = WebpEncoderConfig::lossy().with_quality(90.0);
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);

        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert_eq!(decoded.width(), 64);
        assert_eq!(decoded.height(), 64);
    }

    #[test]
    fn roundtrip_rgba8_lossless() {
        let buf = make_rgba8_pixels(32, 32);
        let enc = WebpEncoderConfig::lossless();
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
        assert!(!output.is_empty());

        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert_eq!(decoded.width(), 32);
        assert_eq!(decoded.height(), 32);
    }

    #[test]
    fn probe_header() {
        let buf = make_rgb8_pixels(16, 16);
        let enc = WebpEncoderConfig::lossy();
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

        let dec = WebpDecoderConfig::new();
        let info = dec.probe_header(output.data()).unwrap();
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 16);
        assert_eq!(info.format, ImageFormat::WebP);
    }

    #[test]
    fn job_with_stop() {
        let buf = make_rgb8_pixels(8, 8);
        let enc = WebpEncoderConfig::lossy();
        let output = enc
            .job()
            .with_pulse(how_far::SharedPulse::new(how_far::StopOnly::new(
                enough::Unstoppable,
            )))
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();
        assert!(!output.is_empty());
    }

    #[test]
    fn four_layer_encode_flow() {
        let buf = make_rgb8_pixels(8, 8);
        let config = WebpEncoderConfig::lossy().with_quality(80.0);
        let output = config
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);
    }

    #[test]
    fn four_layer_decode_flow() {
        let buf = make_rgb8_pixels(8, 8);
        let encoded = WebpEncoderConfig::lossy()
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        let config = WebpDecoderConfig::new();
        let job = config.clone().job();
        let info = job.output_info(encoded.data()).unwrap();
        assert_eq!(info.width, 8);
        assert_eq!(info.height, 8);

        let decoded = config
            .job()
            .decoder(Cow::Borrowed(encoded.data()), &[])
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(decoded.width(), 8);
        assert_eq!(decoded.height(), 8);
    }

    #[test]
    fn effort_and_quality_getters() {
        let config = WebpEncoderConfig::lossy()
            .with_calibrated_quality(75.0)
            .with_effort(5);

        assert_eq!(config.calibrated_quality(), Some(75.0));
        assert_eq!(config.generic_effort(), Some(5));
        assert!(!config.inner().is_lossless());

        let lossless = WebpEncoderConfig::lossless();
        assert!(lossless.inner().is_lossless());
    }

    #[test]
    fn fidelity_targets_roundtrip() {
        use zencodec::encode::{EncoderConfig as ZEncoderConfig, Fidelity};

        // Lossless wins, even from a lossy-configured start.
        let ll = WebpEncoderConfig::lossy().with_fidelity(Fidelity::Lossless);
        assert_eq!(ll.resolved_target_fidelity(), Some(Fidelity::Lossless));
        assert!(ll.inner().is_lossless());

        // Lossy quality even from a lossless start (the with_lossless_mode(false) switch).
        let cq = WebpEncoderConfig::lossless().with_fidelity(Fidelity::codec_quality(70.0));
        assert_eq!(
            cq.resolved_target_fidelity(),
            Some(Fidelity::codec_quality(70.0))
        );
        assert!(!cq.inner().is_lossless());

        // SSIM2 + butteraugli map through the measured inverse tables (omni
        // fleet sweep 2026-06-23), reported as codec_quality. Check the clamped
        // extremes (robust, no interpolation) and the mapping direction.
        use zencodec::encode::LossyTarget;
        let q_of = |c: &WebpEncoderConfig| match c.resolved_target_fidelity() {
            Some(Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q))) => q,
            other => panic!("expected codec_quality, got {other:?}"),
        };
        // Excellent target → top of the dial; poor target → bottom.
        assert_eq!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(95.0))),
            95.0
        );
        assert_eq!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(50.0))),
            5.0
        );
        assert_eq!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(1.0))),
            95.0
        );
        assert_eq!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(10.0))),
            5.0
        );
        // Monotone interior: higher SSIM2 → higher quality; larger butteraugli
        // distance (worse) → lower quality.
        assert!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(70.0)))
                < q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(85.0)))
        );
        assert!(
            q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(5.0)))
                < q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(3.0)))
        );
    }

    #[test]
    fn output_info_minimal() {
        let buf = make_rgb8_pixels(4, 4);
        let encoded = WebpEncoderConfig::lossy()
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        let dec = WebpDecoderConfig::new();
        let info = dec.job().output_info(encoded.data()).unwrap();
        assert_eq!(info.width, 4);
        assert_eq!(info.height, 4);
    }

    #[test]
    fn encoder_trait_roundtrip() {
        let buf = make_rgb8_pixels(16, 16);
        let config = WebpEncoderConfig::lossy().with_quality(80.0);
        let encoder = config.job().encoder().unwrap();
        let output = encoder.encode(buf.as_view()).unwrap();
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);

        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert!(decoded.width() > 0);
        assert!(decoded.height() > 0);
    }

    /// The encode memory pre-flight gates on the CALIBRATED peak estimate
    /// (`heuristics::estimate_encode` working set + the held input buffer),
    /// not just the raw `w*h*bpp` input buffer. 1024×1024 RGB8 lossy: the
    /// input buffer is 3 MiB — the old input-buffer check ADMITTED it under
    /// an 8 MiB cap — but the calibrated peak (8.5 MB fixed + 3.4 B/px
    /// working + the held input) is ~15 MB, well past the budget. The honest
    /// check must reject up front with `LimitKind::Memory`.
    #[test]
    fn encode_memory_preflight_rejects_calibrated_peak_over_budget() {
        use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};

        let cap: u64 = 8 * 1024 * 1024;
        let (w, h) = (1024u32, 1024u32);
        let input_bytes = w as u64 * h as u64 * 3;
        assert!(
            input_bytes < cap,
            "input buffer must fit the cap (the old check admitted this size)"
        );
        // Pin the test's premise to the model the gate reads: the calibrated
        // peak for this exact config must exceed the cap.
        let config = WebpEncoderConfig::lossy();
        let est = crate::heuristics::estimate_encode(w, h, 3, &config.inner)
            .peak_memory_bytes
            .saturating_add(input_bytes);
        assert!(est > cap, "calibrated peak {est} must exceed cap {cap}");

        let buf = make_rgb8_pixels(w, h);
        let err = config
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(cap))
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .expect_err("honest pre-flight must reject");
        assert_eq!(
            err.error().category(),
            ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory)),
            "rejection must be the memory-limit path, got: {err}"
        );
    }

    /// A budget that covers the calibrated peak admits the encode and it
    /// completes (moderate 64 MiB cap for a 1024×1024 RGB8 lossy encode whose
    /// modeled peak is ~15 MiB).
    #[test]
    fn encode_memory_preflight_admits_within_budget() {
        let (w, h) = (1024u32, 1024u32);
        let config = WebpEncoderConfig::lossy();
        let cap: u64 = 64 * 1024 * 1024;
        let est = crate::heuristics::estimate_encode(w, h, 3, &config.inner)
            .peak_memory_bytes
            .saturating_add(w as u64 * h as u64 * 3);
        assert!(
            est <= cap,
            "modeled peak {est} must fit the moderate cap {cap}"
        );

        let buf = make_rgb8_pixels(w, h);
        let output = config
            .job()
            .with_limits(ResourceLimits::none().with_max_memory(cap))
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .expect("64 MiB budget must admit a 1 MP lossy encode");
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);
    }

    #[test]
    fn encoder_trait_gray8() {
        let mut buf = PixelBuf::new(16, 16, PixelFormat::GRAY8_SRGB).unwrap();
        {
            let mut s = buf.as_view_mut();
            for y in 0..16u32 {
                let row = s.row_mut(y);
                for (i, b) in row.iter_mut().enumerate() {
                    *b = ((y as usize * 16 + i) % 256) as u8;
                }
            }
        }
        let config = WebpEncoderConfig::lossy().with_quality(80.0);
        let output = config
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();
        assert!(!output.is_empty());
    }

    #[test]
    fn dyn_encoder_path() {
        let buf = make_rgb8_pixels(32, 32);
        let config = WebpEncoderConfig::lossy().with_quality(75.0);
        let dyn_enc = config.job().dyn_encoder().unwrap();
        let output = dyn_enc.encode(buf.as_view()).unwrap();
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);
    }

    // ── Error envelope (Pattern B): category + codec name survive Dyn erasure ──

    /// The forcing test for Pattern B. Drive the decoder through **`Dyn`**
    /// dispatch, where the error is erased to a `BoxedError`
    /// (`Box<dyn Error + Send + Sync>`). Under Pattern A (a native `type Error`)
    /// the concrete error is no longer downcastable, so both lookups return
    /// `None`; under Pattern B the single concrete `At<CodecError>` envelope
    /// survives the erasure and a generic consumer recovers the category and the
    /// originating codec name. Models the testkit's
    /// `minimal_envelope_category_survives_dyn_erasure`.
    #[test]
    fn envelope_category_survives_dyn_erasure() {
        use zencodec::decode::DynDecoderConfig;
        use zencodec::errors::ImageError;
        use zencodec::{CodecError, CodecErrorExt, ErrorCategory};

        let cfg = WebpDecoderConfig::new();
        let dyn_cfg: &dyn DynDecoderConfig = &cfg;
        // A non-RIFF buffer past the 20-byte length guard fails the RIFF
        // signature check → `DecodeError::RiffSignatureInvalid` → `Image(Malformed)`.
        let erased = dyn_cfg
            .dyn_job()
            .probe(b"not a valid webp file")
            .expect_err("malformed input must fail to probe");

        assert_eq!(
            erased.error_category(),
            Some(ErrorCategory::Image(ImageError::Malformed))
        );
        assert_eq!(
            erased.codec_error().and_then(CodecError::codec),
            Some("zenwebp")
        );
    }

    /// On the typed (non-erased) path the `At<CodecError>` answers the category
    /// and codec name directly, and the native `DecodeError` is still reachable
    /// as the envelope's detail via the source chain.
    #[test]
    fn envelope_on_typed_decode_path() {
        use zencodec::decode::{DecodeJob, DecoderConfig};
        use zencodec::errors::ImageError;
        use zencodec::{CodecError, CodecErrorExt, ErrorCategory};

        let err = <WebpDecoderConfig as DecoderConfig>::job(WebpDecoderConfig::new())
            .probe(b"not a valid webp file")
            .expect_err("malformed input must fail to probe");

        // The concrete envelope answers both axes without any downcast.
        assert_eq!(
            err.error().category(),
            ErrorCategory::Image(ImageError::Malformed)
        );
        assert_eq!(err.error().codec(), Some("zenwebp"));
        // ...and the extension trait recovers them by walking the chain too.
        assert_eq!(
            err.error_category(),
            Some(ErrorCategory::Image(ImageError::Malformed))
        );
        assert_eq!(
            err.codec_error().and_then(CodecError::codec),
            Some("zenwebp")
        );
        // The native DecodeError detail is still reachable for its message.
        assert!(err.find_cause::<DecodeError>().is_some());
    }

    #[test]
    fn encode_in_place() {
        let mut data = vec![0u8; 16 * 16 * 4];
        for chunk in data.as_chunks_mut::<4>().0 {
            *chunk = [100, 150, 200, 255];
        }
        let format = PixelFormat::RGBA8_SRGB;
        let view = zenpixels::PixelViewMut::new(&mut data, 16, 16, 16 * 4, &format).unwrap();
        let config = WebpEncoderConfig::lossy().with_quality(75.0);
        let output = config
            .job()
            .encoder()
            .unwrap()
            .encode_in_place(view)
            .unwrap();
        assert!(!output.is_empty());
    }

    #[test]
    fn capabilities_encode() {
        let caps = WebpEncoderConfig::capabilities();
        assert!(caps.icc());
        assert!(caps.exif());
        assert!(caps.xmp());
        assert!(caps.stop());
        assert!(caps.lossy());
        assert!(caps.lossless());
        assert!(caps.animation());
        assert!(caps.push_rows());
        assert!(caps.native_alpha());
        assert!(caps.enforces_max_pixels());
        assert!(caps.enforces_max_memory());
        assert_eq!(caps.effort_range(), Some([0, 10]));
        assert_eq!(caps.quality_range(), Some([0.0, 100.0]));
        // WebP doesn't natively support these
        assert!(!caps.cicp());
        assert!(!caps.hdr());
        assert!(!caps.native_16bit());
    }

    #[test]
    fn capabilities_decode() {
        let caps = WebpDecoderConfig::capabilities();
        assert!(caps.icc());
        assert!(caps.exif());
        assert!(caps.xmp());
        assert!(caps.stop());
        assert!(caps.animation());
        assert!(caps.cheap_probe());
        assert!(caps.native_alpha());
        assert!(caps.enforces_max_pixels());
        assert!(caps.enforces_max_memory());
        // WebP doesn't natively support these
        assert!(!caps.cicp());
        assert!(!caps.hdr());
        assert!(!caps.native_16bit());
        assert!(caps.streaming());
    }

    #[test]
    fn animation_roundtrip_lazy_decode() {
        use zencodec::animation::FrameDuration;
        use zencodec::decode::AnimationFrameDecoder;
        use zencodec::encode::AnimationFrameEncoder;

        // Encode a 3-frame animation.
        let frame1 = make_rgba8_pixels(16, 16);
        let frame2 = make_rgba8_pixels(16, 16);
        let frame3 = make_rgba8_pixels(16, 16);
        let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
        let mut enc = enc_config.job().animation_frame_encoder().unwrap();
        enc.push_frame(frame1.as_view(), FrameDuration::from_millis(100), None)
            .unwrap();
        enc.push_frame(frame2.as_view(), FrameDuration::from_millis(100), None)
            .unwrap();
        enc.push_frame(frame3.as_view(), FrameDuration::from_millis(100), None)
            .unwrap();
        let output = enc.finish(None).unwrap();
        assert!(!output.is_empty());

        // Decode lazily through AnimationFrameDecoder.
        let dec_config = WebpDecoderConfig::new();
        let mut dec = dec_config
            .job()
            .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
            .unwrap();

        assert_eq!(dec.frame_count(), Some(3));

        // Each render_next_frame decodes one frame lazily.
        let f1 = dec.render_next_frame(None).unwrap().expect("frame 1");
        assert_eq!(f1.frame_index(), 0);
        assert_eq!(f1.duration(), FrameDuration::from_millis(100));

        let f2 = dec.render_next_frame_owned(None).unwrap().expect("frame 2");
        assert_eq!(f2.frame_index(), 1);

        let f3 = dec.render_next_frame(None).unwrap().expect("frame 3");
        assert_eq!(f3.frame_index(), 2);

        // No more frames.
        assert!(dec.render_next_frame(None).unwrap().is_none());
    }

    #[test]
    fn animation_lazy_decode_with_start_frame() {
        use zencodec::animation::FrameDuration;
        use zencodec::decode::AnimationFrameDecoder;
        use zencodec::encode::AnimationFrameEncoder;

        // Encode 4 frames.
        let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
        let mut enc = enc_config.job().animation_frame_encoder().unwrap();
        for _ in 0..4 {
            let frame = make_rgba8_pixels(8, 8);
            enc.push_frame(frame.as_view(), FrameDuration::from_millis(50), None)
                .unwrap();
        }
        let output = enc.finish(None).unwrap();

        // Decode starting from frame 2.
        let dec_config = WebpDecoderConfig::new();
        let mut dec = dec_config
            .job()
            .with_start_frame_index(2)
            .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
            .unwrap();

        // First yielded frame should be index 2.
        let f = dec.render_next_frame(None).unwrap().expect("frame 2");
        assert_eq!(f.frame_index(), 2);

        let f = dec.render_next_frame(None).unwrap().expect("frame 3");
        assert_eq!(f.frame_index(), 3);

        assert!(dec.render_next_frame(None).unwrap().is_none());
    }

    #[test]
    fn streaming_encode_lossy_rgb8() {
        use zencodec::encode::{EncodeDeclaration, RowEncoder};
        // Push rows in strips of 2, verify output decodes correctly.
        let buf = make_rgb8_pixels(64, 64);
        let config = WebpEncoderConfig::lossy().with_quality(90.0);
        let decl = EncodeDeclaration::new(64, 64, PixelFormat::RGB8_SRGB);
        let mut encoder = config
            .job()
            .with_canvas_size(64, 64)
            .row_encoder(&decl)
            .unwrap();
        assert_eq!(encoder.preferred_strip_height(), 2);

        // Push 32 strips of 2 rows each
        let raw = buf.as_view().to_contiguous_bytes().unwrap();
        let raw = raw.as_ref();
        let row_bytes = 64 * 3;
        for y in (0..64).step_by(2) {
            let strip = PixelView::new(
                &raw[y * row_bytes..(y + 2) * row_bytes],
                64,
                2,
                row_bytes,
                &zenpixels::formats::RGB8_SRGB,
            )
            .unwrap();
            encoder.push_rows(strip).unwrap();
        }

        let output = encoder.finish().unwrap();
        assert!(!output.is_empty());
        assert_eq!(output.format(), ImageFormat::WebP);

        // Verify decodable
        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert_eq!(decoded.width(), 64);
        assert_eq!(decoded.height(), 64);
    }

    #[test]
    fn streaming_encode_lossy_rgb8_odd_height() {
        use zencodec::encode::{EncodeDeclaration, RowEncoder};
        // Image with odd height: tests the pending row chroma handling.
        let buf = make_rgb8_pixels(32, 33);
        let config = WebpEncoderConfig::lossy().with_quality(80.0);
        let decl = EncodeDeclaration::new(32, 33, PixelFormat::RGB8_SRGB);
        let mut encoder = config
            .job()
            .with_canvas_size(32, 33)
            .row_encoder(&decl)
            .unwrap();

        // Push one row at a time: 16 pairs + 1 leftover
        let raw = buf.as_view().to_contiguous_bytes().unwrap();
        let raw = raw.as_ref();
        let row_bytes = 32 * 3;
        for y in 0..33usize {
            let strip = PixelView::new(
                &raw[y * row_bytes..(y + 1) * row_bytes],
                32,
                1,
                row_bytes,
                &zenpixels::formats::RGB8_SRGB,
            )
            .unwrap();
            encoder.push_rows(strip).unwrap();
        }

        let output = encoder.finish().unwrap();
        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert_eq!(decoded.width(), 32);
        assert_eq!(decoded.height(), 33);
    }

    #[test]
    fn streaming_encode_lossless_rgba8() {
        use zencodec::encode::{EncodeDeclaration, RowEncoder};
        // Lossless RGBA: uses the Raw accumulation path.
        let buf = make_rgba8_pixels(16, 16);
        let config = WebpEncoderConfig::lossless();
        let decl = EncodeDeclaration::new(16, 16, PixelFormat::RGBA8_SRGB);
        let mut encoder = config
            .job()
            .with_canvas_size(16, 16)
            .row_encoder(&decl)
            .unwrap();
        assert_eq!(encoder.preferred_strip_height(), 1);

        let raw = buf.as_view().to_contiguous_bytes().unwrap();
        let raw = raw.as_ref();
        let row_bytes = 16 * 4;
        for y in 0..16usize {
            let strip = PixelView::new(
                &raw[y * row_bytes..(y + 1) * row_bytes],
                16,
                1,
                row_bytes,
                &zenpixels::formats::RGBA8_SRGB,
            )
            .unwrap();
            encoder.push_rows(strip).unwrap();
        }

        let output = encoder.finish().unwrap();
        assert!(!output.is_empty());

        let dec = WebpDecoderConfig::new();
        let decoded = dec.decode(output.data()).unwrap();
        assert_eq!(decoded.width(), 16);
        assert_eq!(decoded.height(), 16);
    }

    #[test]
    fn streaming_encode_matches_oneshot() {
        use zencodec::encode::{EncodeDeclaration, RowEncoder};
        // Verify streaming produces output of similar size to one-shot.
        let buf = make_rgb8_pixels(64, 64);
        let config = WebpEncoderConfig::lossy().with_quality(75.0);

        // One-shot
        let oneshot_output = config
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        // Streaming (full image in one push)
        let decl = EncodeDeclaration::new(64, 64, PixelFormat::RGB8_SRGB);
        let mut encoder = config
            .job()
            .with_canvas_size(64, 64)
            .row_encoder(&decl)
            .unwrap();
        encoder.push_rows(buf.as_view()).unwrap();
        let stream_output = encoder.finish().unwrap();

        // Streaming via YUV path may differ slightly from one-shot RGB path
        // due to different conversion rounding, but sizes should be similar.
        let oneshot_len = oneshot_output.data().len();
        let stream_len = stream_output.data().len();
        let ratio = stream_len as f64 / oneshot_len as f64;
        assert!(
            (0.8..1.25).contains(&ratio),
            "streaming output size {stream_len} too different from one-shot {oneshot_len} (ratio {ratio:.3})"
        );
    }

    #[test]
    fn streaming_encode_capabilities() {
        let caps = WebpEncoderConfig::capabilities();
        assert!(caps.push_rows());
    }

    #[test]
    fn last_frame_duration_preserved() {
        use zencodec::animation::FrameDuration;
        use zencodec::decode::AnimationFrameDecoder;
        use zencodec::encode::AnimationFrameEncoder;

        // Encode 3 frames with distinct durations: 200, 50, 300.
        let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
        let mut enc = enc_config.job().animation_frame_encoder().unwrap();
        let frame = make_rgba8_pixels(16, 16);
        enc.push_frame(frame.as_view(), FrameDuration::from_millis(200), None)
            .unwrap();
        enc.push_frame(frame.as_view(), FrameDuration::from_millis(50), None)
            .unwrap();
        enc.push_frame(frame.as_view(), FrameDuration::from_millis(300), None)
            .unwrap();
        let output = enc.finish(None).unwrap();

        // Decode and verify each frame's duration.
        let dec_config = WebpDecoderConfig::new();
        let mut dec = dec_config
            .job()
            .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
            .unwrap();

        let f1 = dec.render_next_frame(None).unwrap().expect("frame 1");
        assert_eq!(
            f1.duration(),
            zencodec::animation::FrameDuration::from_millis(200),
            "first frame duration should be 200ms"
        );

        let f2 = dec.render_next_frame(None).unwrap().expect("frame 2");
        assert_eq!(
            f2.duration(),
            zencodec::animation::FrameDuration::from_millis(50),
            "second frame duration should be 50ms"
        );

        let f3 = dec.render_next_frame(None).unwrap().expect("frame 3");
        assert_eq!(
            f3.duration(),
            zencodec::animation::FrameDuration::from_millis(300),
            "last frame duration should be 300ms, not hardcoded 100ms"
        );

        assert!(dec.render_next_frame(None).unwrap().is_none());
    }

    #[test]
    fn decode_capabilities_enforces_max_input_bytes() {
        let caps = WebpDecoderConfig::capabilities();
        assert!(
            caps.enforces_max_input_bytes(),
            "decode capabilities should report enforces_max_input_bytes since effective_input_size_limit is checked"
        );
    }

    #[test]
    fn streaming_decode_basic() {
        use zencodec::decode::StreamingDecode;

        // Encode a small test image
        let buf = make_rgb8_pixels(64, 64);
        let enc = WebpEncoderConfig::lossy().with_quality(90.0);
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

        // Stream decode
        let dec = WebpDecoderConfig::new();
        let mut stream = dec
            .job()
            .streaming_decoder(Cow::Borrowed(output.data()), &[])
            .unwrap();

        let info = stream.info();
        assert_eq!(info.width, 64);
        assert_eq!(info.height, 64);

        let mut total_rows = 0u32;
        let mut last_y = 0u32;
        while let Some((y, strip)) = stream.next_batch().unwrap() {
            assert!(strip.height() > 0, "strip should have rows");
            assert_eq!(strip.width(), 64);
            if total_rows > 0 {
                assert!(
                    y > last_y,
                    "y offsets should increase: got {y} after {last_y}"
                );
            }
            last_y = y;
            total_rows += strip.height();
        }
        assert_eq!(total_rows, 64, "should have decoded all 64 rows");

        // Should return None when done
        assert!(stream.next_batch().unwrap().is_none());
    }

    #[test]
    fn streaming_decode_matches_oneshot() {
        use zencodec::decode::{Decode, StreamingDecode};

        // Encode a test image
        let buf = make_rgb8_pixels(48, 48);
        let enc = WebpEncoderConfig::lossy().with_quality(75.0);
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
        let data = output.data();

        // One-shot decode (reference)
        let dec = WebpDecoderConfig::new();
        let oneshot = dec
            .clone()
            .job()
            .decoder(Cow::Borrowed(data), &[])
            .unwrap()
            .decode()
            .unwrap();
        let oneshot_buf = oneshot.into_buffer();
        let oneshot_rows = oneshot_buf.height();
        let oneshot_width = oneshot_buf.width();
        let bpp = oneshot_buf.format().layout().bytes_per_pixel();

        // Streaming decode — request the same format as oneshot
        let mut stream = dec
            .job()
            .streaming_decoder(Cow::Borrowed(data), &[])
            .unwrap();

        let mut assembled = alloc::vec![0u8; oneshot_width as usize * oneshot_rows as usize * bpp];
        while let Some((y, strip)) = stream.next_batch().unwrap() {
            let y = y as usize;
            let row_bytes = oneshot_width as usize * bpp;
            for row in 0..strip.height() as usize {
                let src = strip.row(row as u32);
                let dst_start = (y + row) * row_bytes;
                assembled[dst_start..dst_start + row_bytes].copy_from_slice(src);
            }
        }

        // Compare pixel-by-pixel
        let reference = oneshot_buf.into_vec::<u8>().unwrap();
        assert_eq!(
            assembled.len(),
            reference.len(),
            "buffer sizes should match"
        );
        assert_eq!(
            assembled, reference,
            "streaming and oneshot should produce identical pixels"
        );
    }

    #[test]
    fn streaming_decode_large_image() {
        use zencodec::decode::StreamingDecode;

        // Encode a larger image to exercise multiple MB rows
        let buf = make_rgb8_pixels(128, 96);
        let enc = WebpEncoderConfig::lossy().with_quality(80.0);
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

        let dec = WebpDecoderConfig::new();
        let mut stream = dec
            .job()
            .streaming_decoder(Cow::Borrowed(output.data()), &[])
            .unwrap();

        let mut total_rows = 0u32;
        let mut batch_count = 0u32;
        while let Some((_y, strip)) = stream.next_batch().unwrap() {
            total_rows += strip.height();
            batch_count += 1;
        }
        assert_eq!(total_rows, 96);
        // 96 / 16 = 6 MB rows, but delayed output means different batch count
        assert!(batch_count >= 1, "should have at least one batch");
    }

    #[test]
    fn streaming_decode_lossless_matches_pixels() {
        // Encode a lossless image
        let buf = make_rgba8_pixels(8, 8);
        let enc = WebpEncoderConfig::lossless();
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

        let dec = WebpDecoderConfig::new();
        use zencodec::decode::StreamingDecode;

        let mut stream = dec
            .job()
            .streaming_decoder(Cow::Borrowed(output.data()), &[PixelFormat::RGBA8_SRGB])
            .unwrap();
        let (y, pixels) = stream.next_batch().unwrap().unwrap();
        assert_eq!(y, 0);
        assert_eq!(pixels.height(), 8);
        assert_eq!(pixels.format(), &PixelFormat::RGBA8_SRGB);
        for row in 0..8 {
            assert_eq!(pixels.row(row), buf.as_view().row(row));
        }
        assert!(stream.next_batch().unwrap().is_none());
    }

    #[test]
    fn streaming_decode_with_alpha() {
        use zencodec::decode::StreamingDecode;

        // Encode RGBA image
        let buf = make_rgba8_pixels(32, 32);
        let enc = WebpEncoderConfig::lossy().with_quality(90.0);
        let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

        // Check if it has alpha
        let native_info = crate::ImageInfo::from_webp(output.data()).unwrap();

        if native_info.has_alpha {
            let dec = WebpDecoderConfig::new();
            let mut stream = dec
                .job()
                .streaming_decoder(Cow::Borrowed(output.data()), &[PixelFormat::RGBA8_SRGB])
                .unwrap();

            let info = stream.info();
            assert_eq!(info.width, 32);

            let mut total_rows = 0u32;
            while let Some((_y, strip)) = stream.next_batch().unwrap() {
                // RGBA: 4 bytes per pixel
                let expected_row_bytes = 32 * 4;
                assert_eq!(
                    strip.row(0).len(),
                    expected_row_bytes,
                    "should be 4bpp RGBA"
                );
                total_rows += strip.height();
            }
            assert_eq!(total_rows, 32);
        }
    }

    // ── push_decoder tests ─────────────────────────────────────────────

    /// A minimal sink that collects every strip into a single flat buffer,
    /// then lets tests compare it byte-for-byte against a reference.
    struct CollectSink {
        buf: alloc::vec::Vec<u8>,
        width: u32,
        height: u32,
        descriptor: Option<PixelFormat>,
        began: bool,
        finished: bool,
        strips_received: u32,
    }

    impl CollectSink {
        fn new() -> Self {
            Self {
                buf: alloc::vec::Vec::new(),
                width: 0,
                height: 0,
                descriptor: None,
                began: false,
                finished: false,
                strips_received: 0,
            }
        }
    }

    impl zencodec::decode::DecodeRowSink for CollectSink {
        fn begin(
            &mut self,
            width: u32,
            height: u32,
            descriptor: PixelFormat,
        ) -> Result<(), SinkError> {
            self.width = width;
            self.height = height;
            let bpp = descriptor.layout().bytes_per_pixel();
            self.descriptor = Some(descriptor);
            let total = (width as usize) * (height as usize) * bpp;
            self.buf.clear();
            self.buf.resize(total, 0);
            self.began = true;
            Ok(())
        }

        fn provide_next_buffer(
            &mut self,
            strip: zencodec::decode::RowStrip,
            descriptor: &PixelFormat,
        ) -> Result<zenpixels::PixelViewMut<'_>, SinkError> {
            assert!(self.began, "provide_next_buffer before begin");
            assert!(!self.finished, "provide_next_buffer after finish");
            assert_eq!(strip.width, self.width);
            assert_eq!(Some(descriptor), self.descriptor.as_ref());
            let bpp = descriptor.layout().bytes_per_pixel();
            let row_bytes = (strip.width as usize) * bpp;
            let start = (strip.y as usize) * row_bytes;
            let end = start + (strip.height as usize) * row_bytes;
            assert!(end <= self.buf.len(), "strip exceeds buffer");
            self.strips_received += 1;
            let slice = zenpixels::PixelViewMut::new(
                &mut self.buf[start..end],
                strip.width,
                strip.height,
                row_bytes,
                self.descriptor.as_ref().unwrap(),
            )
            .expect("valid slice");
            Ok(slice)
        }

        fn finish(&mut self) -> Result<(), SinkError> {
            self.finished = true;
            Ok(())
        }
    }

    fn push_decode(data: &[u8], preferred: &[PixelFormat]) -> (CollectSink, OutputInfo) {
        use zencodec::decode::DecodeJob;
        let mut sink = CollectSink::new();
        let dec = WebpDecoderConfig::new();
        let info = dec
            .job()
            .push_decoder(Cow::Borrowed(data), &mut sink, preferred)
            .expect("push_decoder");
        (sink, info)
    }

    fn full_decode(
        data: &[u8],
        preferred: &[PixelFormat],
    ) -> (alloc::vec::Vec<u8>, u32, u32, PixelFormat) {
        use zencodec::decode::DecodeJob;
        let dec = WebpDecoderConfig::new();
        let out = dec
            .job()
            .decoder(Cow::Borrowed(data), preferred)
            .unwrap()
            .decode()
            .unwrap();
        let buf = out.into_buffer();
        let width = buf.width();
        let height = buf.height();
        let desc = buf.format().clone();
        (buf.into_vec::<u8>().unwrap(), width, height, desc)
    }

    /// Decode `data` under the given [`AllocPreference`](zencodec::resources::AllocPreference)
    /// (via the zencodec `ResourceLimits` boundary) and return the raw decoded bytes.
    fn decode_with_alloc_pref(
        data: &[u8],
        pref: Option<zencodec::resources::AllocPreference>,
    ) -> alloc::vec::Vec<u8> {
        use zencodec::ResourceLimits;
        use zencodec::decode::DecodeJob;
        let job = WebpDecoderConfig::new().job();
        let job = match pref {
            Some(p) => job.with_limits(ResourceLimits::none().with_prefer_fallible_allocations(p)),
            None => job,
        };
        job.decoder(Cow::Borrowed(data), &[])
            .unwrap()
            .decode()
            .unwrap()
            .into_buffer()
            .into_vec::<u8>()
            .unwrap()
    }

    /// Decoding with `AllocPreference::Fallible` (the `try_reserve` path) and
    /// `Infallible` (the `vec!` path) must each produce byte-identical pixels
    /// to the default (`CodecDefault`) decode, for every decode path that has
    /// an untrusted-sized allocation (lossy VP8, lossy+alpha VP8X, lossless
    /// VP8L). The allocation policy must change *how* memory is obtained, never
    /// *what* is decoded.
    #[test]
    fn fallible_alloc_decode_matches_default() {
        use zencodec::resources::AllocPreference;
        let assert_all_modes_agree = |data: &[u8], label: &str| {
            let default = decode_with_alloc_pref(data, None);
            let fallible = decode_with_alloc_pref(data, Some(AllocPreference::Fallible));
            let infallible = decode_with_alloc_pref(data, Some(AllocPreference::Infallible));
            assert!(!default.is_empty(), "{label}: decode produced no bytes");
            assert_eq!(
                default, fallible,
                "{label}: Fallible decode must be byte-identical to the default"
            );
            assert_eq!(
                default, infallible,
                "{label}: Infallible decode must be byte-identical to the default"
            );
        };

        // (1) Lossy VP8, no alpha → streaming cache + RGB output buffer.
        let rgb = make_rgb8_pixels(96, 64);
        let lossy = WebpEncoderConfig::lossy()
            .with_quality(85.0)
            .job()
            .encoder()
            .unwrap()
            .encode(rgb.as_view())
            .unwrap();
        assert_all_modes_agree(lossy.data(), "lossy-rgb");

        // (2) Lossy VP8 + ALPH → adds the alpha plane to the streaming path.
        let rgba = make_rgba8_pixels(48, 48);
        let lossy_alpha = WebpEncoderConfig::lossy()
            .with_quality(90.0)
            .job()
            .encoder()
            .unwrap()
            .encode(rgba.as_view())
            .unwrap();
        assert_all_modes_agree(lossy_alpha.data(), "lossy-rgba");

        // (3) Lossless VP8L → the ARGB plane + RGBA expansion buffers.
        let lossless = WebpEncoderConfig::lossless()
            .job()
            .encoder()
            .unwrap()
            .encode(rgba.as_view())
            .unwrap();
        assert_all_modes_agree(lossless.data(), "lossless-rgba");
    }

    /// `estimate_decode_resources` must report a non-trivial peak (output
    /// buffer + VP8 working set), a SERIAL thread plan, and scale its peak with
    /// image area.
    #[test]
    fn estimate_decode_resources_reports_peak_and_serial() {
        use zencodec::decode::DecoderConfig;
        use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};

        let cfg = WebpDecoderConfig::new();
        let compute = ComputeEnvironment::default();

        let small = ImageCharacteristics::new(256, 256, PixelFormat::RGBA8_SRGB);
        let large = ImageCharacteristics::new(2048, 2048, PixelFormat::RGBA8_SRGB);

        let es = cfg.estimate_decode_resources(&small, &compute);
        let el = cfg.estimate_decode_resources(&large, &compute);

        // Peak must at least cover the output buffer (256*256*4 = 262_144).
        assert!(
            es.peak_memory_bytes_est().unwrap() >= 256 * 256 * 4,
            "peak must cover the output buffer"
        );
        // Peak scales with area (64x the pixels → strictly larger peak).
        assert!(
            el.peak_memory_bytes_est().unwrap() > es.peak_memory_bytes_est().unwrap(),
            "peak must grow with image area"
        );
        // zenwebp decode is single-threaded.
        let threading = es.threading().expect("decode estimate declares threading");
        assert!(!threading.is_parallel());
        assert_eq!(threading.max_efficient_threads(), Some(1));
    }

    /// Exact byte-for-byte parity between `push_decoder` and the full-decode
    /// path on a lossy-no-alpha VP8 stream (hits the native streaming path).
    #[test]
    fn push_decoder_parity_lossy_rgb() {
        let rgb = make_rgb8_pixels(128, 96);
        let enc = WebpEncoderConfig::lossy().with_quality(85.0);
        let output = enc.job().encoder().unwrap().encode(rgb.as_view()).unwrap();
        let data = output.data();

        let (sink, info) = push_decode(data, &[]);
        let (reference, rw, rh, rdesc) = full_decode(data, &[]);

        assert_eq!(sink.width, rw);
        assert_eq!(sink.height, rh);
        assert_eq!(sink.descriptor, Some(rdesc.clone()));
        assert_eq!(info.native_format, rdesc);
        assert!(sink.began && sink.finished);
        assert!(sink.strips_received >= 1);
        assert_eq!(sink.buf, reference, "streaming bytes must match oneshot");
    }

    /// Parity on a lossy VP8 + VP8X container with ALPH chunk. This uses
    /// the same streaming path but `alpha_plane` is applied per-strip.
    #[test]
    fn push_decoder_parity_lossy_with_alpha() {
        let rgba = make_rgba8_pixels(48, 48);
        let enc = WebpEncoderConfig::lossy().with_quality(90.0);
        let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
        let data = output.data();

        // Only run the parity assertion if the encoder actually produced alpha.
        let native_info = crate::ImageInfo::from_webp(data).unwrap();
        if !native_info.has_alpha {
            return;
        }

        let (sink, _info) = push_decode(data, &[PixelFormat::RGBA8_SRGB]);
        let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::RGBA8_SRGB]);
        assert_eq!(rdesc, PixelFormat::RGBA8_SRGB);
        assert_eq!(sink.descriptor, Some(PixelFormat::RGBA8_SRGB));
        assert_eq!(sink.buf, reference, "alpha strip must match full decode");
    }

    /// Lossless VP8L is **not** eligible for the native streaming path —
    /// push_decoder must fall back to the helper and still produce a
    /// correct image that matches the full-decode output byte-for-byte.
    #[test]
    fn push_decoder_fallback_lossless() {
        let rgba = make_rgba8_pixels(32, 32);
        let enc = WebpEncoderConfig::lossless();
        let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
        let data = output.data();

        // Sanity: the container must actually be VP8L or VP8X+VP8L for the
        // fallback path to be exercised. If the encoder produced plain VP8
        // (unlikely for lossless), this test degenerates into a lossy parity
        // check, which is still valid.
        let (sink, _info) = push_decode(data, &[]);
        let (reference, _, _, _) = full_decode(data, &[]);
        assert_eq!(sink.buf, reference, "lossless fallback must be exact");
    }

    /// `Cow::Owned` must work as well as `Cow::Borrowed` (the function
    /// body owns `data` throughout, so both lifetimes are equivalent).
    #[test]
    fn push_decoder_cow_owned_works() {
        use zencodec::decode::DecodeJob;
        let rgb = make_rgb8_pixels(32, 32);
        let enc = WebpEncoderConfig::lossy().with_quality(80.0);
        let output = enc.job().encoder().unwrap().encode(rgb.as_view()).unwrap();

        let borrowed = {
            let mut sink = CollectSink::new();
            WebpDecoderConfig::new()
                .job()
                .push_decoder(Cow::Borrowed(output.data()), &mut sink, &[])
                .unwrap();
            sink.buf
        };
        let owned_bytes = output.data().to_vec();
        let owned = {
            let mut sink = CollectSink::new();
            WebpDecoderConfig::new()
                .job()
                .push_decoder(Cow::Owned(owned_bytes), &mut sink, &[])
                .unwrap();
            sink.buf
        };

        assert_eq!(owned, borrowed, "Cow::Owned must match Cow::Borrowed");
    }

    /// BGRA negotiation: when the sink asks for BGRA, the streaming path
    /// must swizzle and deliver BGRA, and the result must still match the
    /// full-decode BGRA output.
    #[test]
    fn push_decoder_bgra_negotiation() {
        let rgba = make_rgba8_pixels(16, 16);
        let enc = WebpEncoderConfig::lossy().with_quality(90.0);
        let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
        let data = output.data();

        let native_info = crate::ImageInfo::from_webp(data).unwrap();
        if !native_info.has_alpha {
            return;
        }

        let (sink, _info) = push_decode(data, &[PixelFormat::BGRA8_SRGB]);
        assert_eq!(sink.descriptor, Some(PixelFormat::BGRA8_SRGB));
        let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::BGRA8_SRGB]);
        assert_eq!(rdesc, PixelFormat::BGRA8_SRGB);
        assert_eq!(sink.buf, reference);
    }

    /// Real corpus image: gallery1/1.webp is a plain lossy VP8 at 550x368.
    /// This exercises a larger input than the synthetic gradients and
    /// verifies parity on a real-world encoder's output.
    #[test]
    fn push_decoder_parity_corpus_gallery1() {
        let data = include_bytes!("../tests/images/gallery1/1.webp");
        let (sink, info) = push_decode(data, &[]);
        let (reference, rw, rh, _) = full_decode(data, &[]);
        assert_eq!(sink.width, rw);
        assert_eq!(sink.height, rh);
        assert_eq!(info.native_format, sink.descriptor.unwrap());
        assert_eq!(sink.buf, reference, "gallery1/1.webp parity");
    }

    /// Real corpus image with alpha (VP8X + VP8 + ALPH).
    #[test]
    fn push_decoder_parity_corpus_alpha() {
        let data = include_bytes!("../tests/images/gallery2/1_webp_a.webp");
        let native = crate::ImageInfo::from_webp(data).unwrap();
        if !native.has_alpha {
            // Corpus layout guarantees _a files have alpha; assert for safety.
            panic!("expected 1_webp_a.webp to have alpha");
        }
        let (sink, _info) = push_decode(data, &[PixelFormat::RGBA8_SRGB]);
        let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::RGBA8_SRGB]);
        assert_eq!(rdesc, PixelFormat::RGBA8_SRGB);
        assert_eq!(sink.descriptor, Some(PixelFormat::RGBA8_SRGB));
        assert_eq!(sink.buf, reference, "gallery2/1_webp_a.webp parity");
    }

    /// Real corpus lossless image — must go through the fallback path.
    #[test]
    fn push_decoder_parity_corpus_lossless() {
        let data = include_bytes!("../tests/images/gallery2/1_webp_ll.webp");
        let (sink, _info) = push_decode(data, &[]);
        let (reference, _, _, _) = full_decode(data, &[]);
        assert_eq!(sink.buf, reference, "lossless fallback parity");
    }

    // ── Color-emit: CICP-only source synthesizes an ICC (the key 0.1.21 fix) ──

    use zencodec::Metadata;
    use zenpixels::Cicp;

    #[test]
    fn gray_cicp_resolves_an_rgb_profile_for_webp_output() {
        let spec = PixelFormat::GRAY8_SRGB;
        for layout in [PixelLayout::L8, PixelLayout::La8] {
            let profile = resolve_webp_icc(
                &spec,
                None,
                Some(Cicp::DISPLAY_P3),
                zencodec::ColorEmitPolicy::Balanced,
                layout,
            )
            .unwrap()
            .expect("gray input expands to RGB and needs its color profile");
            assert_eq!(&profile[16..20], b"RGB ", "{layout:?} output profile class");
        }
    }

    #[test]
    fn gray_cicp_keeps_pixels_and_rgb_icc_through_encode() {
        for alpha in [false, true] {
            let descriptor = if alpha {
                PixelFormat::GRAYA8_SRGB
            } else {
                PixelFormat::GRAY8_SRGB
            };
            let mut buffer = PixelBuf::new(2, 2, descriptor).unwrap();
            let gray = [20_u8, 60, 90, 180];
            let opacity = [255_u8, 128, 200, 17];
            let mut expected = Vec::new();
            for y in 0..2_u32 {
                let mut slice = buffer.as_view_mut();
                let row = slice.row_mut(y);
                for x in 0..2_usize {
                    let i = y as usize * 2 + x;
                    row[x * if alpha { 2 } else { 1 }] = gray[i];
                    expected.extend_from_slice(&[gray[i]; 3]);
                    if alpha {
                        row[x * 2 + 1] = opacity[i];
                        expected.push(opacity[i]);
                    }
                }
            }
            let output = WebpEncoderConfig::lossless()
                .job()
                .with_unfiltered_metadata(Metadata::none().with_cicp(Cicp::DISPLAY_P3))
                .encoder()
                .unwrap()
                .encode(buffer.as_view())
                .unwrap();
            let info = crate::ImageInfo::from_webp(output.data()).unwrap();
            let profile = info
                .icc_profile
                .expect("expanded gray output needs its RGB profile");
            assert_eq!(&profile[16..20], b"RGB ");
            // The Rust decoder runs on every target, including WASM.
            let (decoded, width, height, _) = full_decode(output.data(), &[]);
            assert_eq!((width, height), (2, 2));
            assert_eq!(decoded, expected, "alpha={alpha}");
            // The C oracle dependency is available only on native targets.
            #[cfg(not(target_arch = "wasm32"))]
            {
                let independent = webp::Decoder::new(output.data())
                    .decode()
                    .expect("independent libwebp decode");
                assert_eq!(&*independent, expected.as_slice(), "alpha={alpha}");
            }
        }
    }

    /// A CICP-only sRGB source must NOT embed an ICC: sRGB is the universally
    /// assumed default and the bundled table has no sRGB profile, so synthesizing
    /// one would be redundant bytes. (Guards against over-eager synthesis.)
    #[test]
    fn cicp_only_srgb_source_embeds_no_icc() {
        let buf = make_rgb8_pixels(32, 32);
        let meta = Metadata::none().with_cicp(Cicp::SRGB);
        let out = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        let info = crate::ImageInfo::from_webp(out.data()).unwrap();
        assert!(
            info.icc_profile.is_none(),
            "sRGB is the assumed default — no ICC should be synthesized or embedded"
        );
    }

    /// An explicit source ICC is embedded verbatim (KeepSource disposition),
    /// confirming the resolver doesn't disturb the existing ICC path.
    #[test]
    fn source_icc_is_kept_verbatim() {
        let buf = make_rgb8_pixels(32, 32);
        // Use the bundled Display P3 profile as a stand-in for a real source ICC.
        let src_icc: Arc<[u8]> = Arc::from(
            zenpixels_convert::icc_profiles::DISPLAY_P3_V4
                .to_vec()
                .into_boxed_slice(),
        );
        let meta = Metadata::none().with_icc(src_icc.clone());
        let out = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        let info = crate::ImageInfo::from_webp(out.data()).unwrap();
        assert_eq!(
            info.icc_profile.as_deref(),
            Some(src_icc.as_ref()),
            "an explicit source ICC must be embedded unchanged"
        );
    }

    /// Decode-side authority: a WebP carrying an ICCP chunk must report
    /// `ColorAuthority::Icc` on its `source_color` (WebP's only color carrier).
    #[test]
    fn decode_sets_icc_color_authority() {
        let buf = make_rgb8_pixels(32, 32);
        let src_icc: Arc<[u8]> = Arc::from(
            zenpixels_convert::icc_profiles::DISPLAY_P3_V4
                .to_vec()
                .into_boxed_slice(),
        );
        let meta = Metadata::none().with_icc(src_icc);
        let out = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(meta)
            .encoder()
            .unwrap()
            .encode(buf.as_view())
            .unwrap();

        let native = crate::ImageInfo::from_webp(out.data()).unwrap();
        let info = to_image_info(&native, None);
        assert_eq!(
            info.source_color.color_authority,
            zencodec::color::ColorAuthority::Icc,
            "an ICCP profile must mark ICC as the authoritative color carrier"
        );
    }

    /// Animation path under every allocation policy (#63): the composited
    /// frame buffer (canvas-sized, allocated in the constructor and re-created
    /// by `try_resize_zeroed` after `render_next_frame_owned` takes it) must
    /// yield byte-identical frames for `CodecDefault`, `Fallible` and
    /// `Infallible`.
    #[test]
    fn fallible_alloc_animation_decode_matches_default() {
        use zencodec::ResourceLimits;
        use zencodec::animation::FrameDuration;
        use zencodec::decode::AnimationFrameDecoder;
        use zencodec::encode::AnimationFrameEncoder;
        use zencodec::resources::AllocPreference;

        let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
        let mut enc = enc_config.job().animation_frame_encoder().unwrap();
        for _ in 0..3 {
            enc.push_frame(
                make_rgba8_pixels(24, 20).as_view(),
                FrameDuration::from_millis(100),
                None,
            )
            .unwrap();
        }
        let data = enc.finish(None).unwrap().data().to_vec();

        let frames = |pref: Option<AllocPreference>| -> Vec<alloc::vec::Vec<u8>> {
            let job = WebpDecoderConfig::new().job();
            let job = match pref {
                Some(p) => {
                    job.with_limits(ResourceLimits::none().with_prefer_fallible_allocations(p))
                }
                None => job,
            };
            let mut dec = job
                .animation_frame_decoder(Cow::Owned(data.clone()), &[])
                .unwrap();
            let mut out = Vec::new();
            // The owned path takes `frame_buf`, so every frame after the
            // first goes through the fallible re-allocation branch.
            while let Some(f) = dec.render_next_frame_owned(None).unwrap() {
                out.push(f.into_buffer().into_vec::<u8>().unwrap());
            }
            out
        };
        let default = frames(None);
        assert_eq!(default.len(), 3);
        assert!(default.iter().all(|f| !f.is_empty()));
        assert_eq!(default, frames(Some(AllocPreference::Fallible)));
        assert_eq!(default, frames(Some(AllocPreference::Infallible)));
    }

    /// `ResourceLimits::prefer_fallible_allocations` must reach the ENCODER's
    /// `EncoderParams::alloc_pref` through `WebpEncodeJob::build_inner_config`
    /// (#63). Liveness: this fails (every arm reads `CodecDefault`) if the
    /// lowering line in `build_inner_config` is removed.
    #[test]
    fn encode_job_lowers_alloc_preference_into_encoder_params() {
        use crate::decoder::alloc_util::AllocPreference as Internal;
        use zencodec::encode::{EncodeJob, EncoderConfig as _};
        use zencodec::resources::AllocPreference;
        for (pref, expect) in [
            (AllocPreference::Fallible, Internal::Fallible),
            (AllocPreference::Infallible, Internal::Infallible),
            (AllocPreference::CodecDefault, Internal::CodecDefault),
        ] {
            for cfg in [WebpEncoderConfig::lossy(), WebpEncoderConfig::lossless()] {
                let job = cfg
                    .job()
                    .with_limits(ResourceLimits::none().with_prefer_fallible_allocations(pref));
                let inner = job.build_inner_config();
                assert_eq!(inner.to_params().alloc_pref, expect, "{pref:?}");
            }
        }
        // Unset limits: the encoder's own default.
        let job = WebpEncoderConfig::lossless().job();
        assert_eq!(
            job.build_inner_config().to_params().alloc_pref,
            Internal::CodecDefault
        );
    }

    #[test]
    fn exif_orientation_insertion_respects_reader_ifd_limit() {
        for count in [999u16, 1000] {
            let mut tiff = b"II*\0".to_vec();
            tiff.extend_from_slice(&8u32.to_le_bytes());
            tiff.extend_from_slice(&count.to_le_bytes());
            for tag in 0x0200..0x0200 + count {
                tiff.extend_from_slice(&tag.to_le_bytes());
                tiff.extend_from_slice(&3u16.to_le_bytes());
                tiff.extend_from_slice(&1u32.to_le_bytes());
                tiff.extend_from_slice(&0u32.to_le_bytes());
            }
            tiff.extend_from_slice(&0u32.to_le_bytes());
            let job = WebpEncoderConfig::lossless()
                .job()
                .with_unfiltered_metadata(
                    Metadata::none()
                        .with_exif(tiff)
                        .with_orientation(Orientation::Rotate90),
                );

            if count == 999 {
                let exif = job.prepared_exif().unwrap().unwrap();
                assert_eq!(
                    zencodec::helpers::parse_exif_orientation(&exif),
                    Some(Orientation::Rotate90),
                );
            } else {
                let error = job.prepared_exif().unwrap_err();
                assert_eq!(
                    error.error().category(),
                    zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
                        zencodec::errors::InvalidKind::Parameters
                    )),
                );
            }
        }
    }

    /// Verify `WebpEncodeJob::prepared_exif` synthesizes, patches in place,
    /// inserts into existing orientation-free TIFFs (preserving existing tags),
    /// and rejects malformed EXIF blobs.
    #[test]
    fn prepared_exif_reconciles_orientation_across_all_shapes() {
        use zencodec::exif::ClassicTiff;
        use zencodec::helpers::parse_exif_orientation;

        // 1. No source EXIF + non-identity orientation -> minimal 26-byte TIFF.
        let job = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(Metadata::none().with_orientation(Orientation::Rotate90));
        let synth = job.prepared_exif().unwrap().expect("synthesized EXIF");
        assert_eq!(synth.len(), 26);
        assert_eq!(parse_exif_orientation(&synth), Some(Orientation::Rotate90));

        // 2. Existing EXIF with a different orientation -> patched in place (same len).
        let job = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(
                Metadata::none()
                    .with_exif(synth.clone())
                    .with_orientation(Orientation::Rotate270),
            );
        let patched = job.prepared_exif().unwrap().expect("patched EXIF");
        assert_eq!(patched.len(), synth.len());
        assert_eq!(
            parse_exif_orientation(&patched),
            Some(Orientation::Rotate270)
        );

        // 3. Existing valid TIFF without tag 0x0112 (e.g. Make tag 0x010F only) ->
        //    orientation inserted while preserving existing entry value.
        let mut no_orient = b"II".to_vec();
        no_orient.extend_from_slice(&42u16.to_le_bytes());
        no_orient.extend_from_slice(&8u32.to_le_bytes());
        no_orient.extend_from_slice(&1u16.to_le_bytes());
        no_orient.extend_from_slice(&0x010Fu16.to_le_bytes()); // Make
        no_orient.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        no_orient.extend_from_slice(&4u32.to_le_bytes());
        no_orient.extend_from_slice(b"Cam\0");
        no_orient.extend_from_slice(&0u32.to_le_bytes());
        let job = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(
                Metadata::none()
                    .with_exif(no_orient)
                    .with_orientation(Orientation::FlipH),
            );
        let upserted = job.prepared_exif().unwrap().expect("upserted EXIF");
        assert_eq!(parse_exif_orientation(&upserted), Some(Orientation::FlipH));
        let tiff = ClassicTiff::parse(&upserted).expect("valid classic TIFF");
        let make = tiff
            .find_entry(tiff.ifd0_offset, 0x010F)
            .expect("Make tag preserved");
        assert_eq!(make.value, b"Cam\0");

        // 4. Malformed EXIF + non-identity orientation -> Parameter error.
        let job = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(
                Metadata::none()
                    .with_exif(b"not a tiff".as_slice())
                    .with_orientation(Orientation::Rotate180),
            );
        let err = job.prepared_exif().unwrap_err();
        assert_eq!(
            err.error().category(),
            zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
                zencodec::errors::InvalidKind::Parameters
            ))
        );
    }
}

#[cfg(test)]
mod webp_negotiate_tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn negotiate_rgb8_expands_to_rgba8_and_bgra8_and_swizzles_display_p3() {
        let rgb = PixelBuf::from_bytes(vec![10, 20, 30], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
        let rgba = negotiate_format(rgb, &[PixelFormat::RGBA8_SRGB]).unwrap();
        assert_eq!(rgba.format().layout(), SampleLayout::RGBA8);
        assert_eq!(rgba.format().color().alpha(), AlphaMode::Opaque);
        assert_eq!(rgba.row(0), &[10, 20, 30, 255]);

        let p3_rgba =
            PixelBuf::from_bytes(vec![10, 20, 30, 128], 1, 1, PixelFormat::RGBA8_DISPLAY_P3)
                .unwrap();
        let p3_bgra = negotiate_format(p3_rgba, &[PixelFormat::BGRA8_SRGB]).unwrap();
        assert_eq!(p3_bgra.format().layout(), SampleLayout::BGRA8);
        assert_eq!(
            p3_bgra.format().color(),
            PixelFormat::RGBA8_DISPLAY_P3.color()
        );
        assert_eq!(p3_bgra.row(0), &[30, 20, 10, 128]);
    }

    #[test]
    fn banded_encode_rgb8_rgba8_bgra8_matches_single_slab_bit_for_bit() {
        use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
        let (w, h) = (32u32, 24u32);
        for (name, fmt) in [
            ("rgb8", PixelFormat::RGB8_SRGB),
            ("rgba8", PixelFormat::RGBA8_SRGB),
            ("bgra8", PixelFormat::BGRA8_SRGB),
        ] {
            let bpp = fmt.bytes_per_pixel();
            let row_bytes = (w as usize) * bpp;
            let mut slab = PixelBuf::new(w, h, fmt.clone()).unwrap();
            let mut banded =
                PixelBuf::new_banded(w, h, fmt, zenpixels::BandSizing::RowsPerBand(7)).unwrap();
            assert!(
                banded.as_strided().is_none(),
                "{name}: expected multi-band buf"
            );
            for y in 0..h {
                let mut row = alloc::vec![0u8; row_bytes];
                for x in 0..(w as usize) {
                    let base = x * bpp;
                    row[base] = ((x * 7 + y as usize * 13) & 0xff) as u8;
                    row[base + 1] = ((x * 11 + y as usize * 5) & 0xff) as u8;
                    row[base + 2] = ((x * 3 + y as usize * 17) & 0xff) as u8;
                    if bpp == 4 {
                        row[base + 3] = if (x + y as usize) % 3 == 0 { 255 } else { 180 };
                    }
                }
                slab.as_view_mut().row_mut(y).copy_from_slice(&row);
                banded.as_view_mut().row_mut(y).copy_from_slice(&row);
            }
            let cfg = WebpEncoderConfig::lossy().with_quality(82.0);
            let out_slab = cfg
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(slab.as_view())
                .unwrap();
            let out_banded = cfg
                .job()
                .encoder()
                .unwrap()
                .encode(banded.as_view())
                .unwrap();
            assert_eq!(
                out_slab.data(),
                out_banded.data(),
                "{name}: banded WebP output must be bit-identical to single-slab"
            );
        }
    }
}
