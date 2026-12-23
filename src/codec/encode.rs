//! WebP encoder configuration, jobs, still encoder, and row encoder adapters.

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::encode::{
    DecodeComplexity, DecodeComplexityError, DecodeComplexityOption, Effort, EffortError,
    EffortSupport, EncodeOutput, EncodeParams, EncodeParamsError, OperatingPoint,
};
use zencodec::estimate::ImageCharacteristics;
use zencodec::{ImageFormat, Metadata, Orientation, ResourceLimits, UnsupportedOperation};
use zenpixels::{AlphaMode, PixelFormat, PixelView, SampleLayout, SampleType, SignalRange};

use super::animation_encode::WebpAnimationFrameEncoder;
use super::color::resolve_webp_icc;
use super::row_encode::{LossyYuvWriter, WebpRowEncoder};
use super::{alloc_pref_from_zencodec, native_controls, operating_point};
use crate::encoder::config::EncoderConfig;
use crate::{EncodeError, EncodeRequest, PixelLayout};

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
    pub(super) inner: EncoderConfig,
    /// Trait-level effort (0-10 signed scale).
    pub(super) trait_effort: Option<i32>,
    pub(super) effort_request: Option<Effort>,
    pub(super) decode_request: Option<DecodeComplexity>,
    /// Trait-level calibrated quality (0.0-100.0).
    pub(super) trait_quality: Option<f32>,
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

pub(super) static ENCODE_CAPABILITIES: zencodec::encode::EncodeCapabilities =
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
pub(super) fn calibrated_webp_quality(generic_q: f32) -> f32 {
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
pub(super) fn set_native_quality(mut cfg: WebpEncoderConfig, q: f32) -> WebpEncoderConfig {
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
    /// - `Lossless` → VP8L lossless (with `near_lossless = 100`).
    /// - `Lossy(CodecSpecificQuality(q))` → WebP's native VP8 quality dial
    ///   (`0.0..=100.0`, no cross-codec remap).
    /// - `Lossy(ApproxSsim2(s))` → the VP8 quality that *measured* SSIM2 `s` on
    ///   the omni fleet sweep (WebP has no native SSIM2 loop; reported as
    ///   `codec_quality`).
    /// - `Lossy(ApproxButteraugli(d))` → the VP8 quality that measured
    ///   butteraugli max-norm `d`.
    /// - `Lossy(ApproxZensimA(s))` → the VP8 quality that measured
    ///   `ZensimProfile::A` score `s` (51-image CID22-512 + gb82-sc m4 sweep,
    ///   2026-12-10; reported as `codec_quality`).
    /// - Other / future targets (including `ApproxZensimB`, which has no
    ///   published model yet) fall back to the active lossy quality dial so
    ///   `try_with_fidelity` honestly reports `Substituted`.
    ///
    /// The lossy arms switch to VP8 first (`with_lossless_mode(false)`, which
    /// preserves quality/method) so the request is honored and
    /// `resolved_target_fidelity` reports it correctly even from a
    /// lossless-configured start.
    fn with_fidelity(self, fidelity: zencodec::encode::Fidelity) -> Self {
        use zencodec::encode::{Fidelity, LossyTarget};

        // Measured metric → VP8-quality inverse tables, sorted ascending by the
        // metric. `BUTTER_MAX_TO_Q` is keyed on butteraugli max-norm distance
        // (lower = better, so quality descends); `SSIM2_TO_Q` and `ZENSIM_A_TO_Q`
        // are keyed on higher-is-better perceptual scores (quality ascends).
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
        // Measured 2026-12-10 on zenwebp 0.5.0 VP8 m4 across 51 images
        // (41 CID22-512 validation photos + 10 gb82-sc graphics) using
        // ZensimProfile::A (median score per q).
        const ZENSIM_A_TO_Q: &[(f32, f32)] = &[
            (31.04, 5.0),
            (38.59, 10.0),
            (43.81, 15.0),
            (52.96, 25.0),
            (58.81, 35.0),
            (65.45, 50.0),
            (68.88, 60.0),
            (70.33, 65.0),
            (72.82, 75.0),
            (76.44, 80.0),
            (79.35, 85.0),
            (82.98, 90.0),
            (86.23, 95.0),
        ];

        match fidelity {
            Fidelity::Lossless => self.with_lossless_mode(true).with_near_lossless(100),
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)) => {
                set_native_quality(self.with_lossless_mode(false), q)
            }
            Fidelity::Lossy(LossyTarget::ApproxSsim2(s)) => {
                let q = interp_quality(SSIM2_TO_Q, s).clamp(0.0, 100.0);
                set_native_quality(self.with_lossless_mode(false), q)
            }
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(d)) => {
                let q = interp_quality(BUTTER_MAX_TO_Q, d).clamp(0.0, 100.0);
                set_native_quality(self.with_lossless_mode(false), q)
            }
            Fidelity::Lossy(LossyTarget::ApproxZensimA(s)) => {
                let q = interp_quality(ZENSIM_A_TO_Q, s).clamp(0.0, 100.0);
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
        match &self.inner {
            EncoderConfig::Lossless(vp8l) => {
                (vp8l.near_lossless == 100).then_some(Fidelity::Lossless)
            }
            EncoderConfig::Lossy(vp8) => self
                .trait_quality
                .map(|_| Fidelity::codec_quality(vp8.quality)),
        }
    }

    fn prefers_streaming(&self) -> Option<bool> {
        Some(false)
    }

    fn estimate_encode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::{ResourceEstimate, ThreadingInformation};
        // Streaming working-set allowance covering allocator and cold-run
        // overhead beyond the live-allocation heuristic.
        const STREAMING_WORKING_SET_MARGIN: u64 = 2 << 20;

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
            .with_peak_memory_bytes_max(
                e.peak_memory_bytes_max
                    .saturating_add(input)
                    .saturating_add(STREAMING_WORKING_SET_MARGIN),
            )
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

impl WebpEncodeJob {
    pub(super) fn prepared_exif(&self) -> Result<Option<Arc<[u8]>>, At<zencodec::CodecError>> {
        let original = self.exif.as_deref();
        let tagged = original.and_then(zencodec::helpers::parse_exif_orientation);
        if tagged == Some(self.orientation)
            || (self.orientation == Orientation::Identity && tagged.is_none())
        {
            return Ok(self.exif.clone());
        }
        match zenmeta::exif::upsert_orientation(original, self.orientation) {
            Ok(Some(Cow::Borrowed(_))) => Ok(self.exif.clone()),
            Ok(Some(Cow::Owned(bytes)))
                if zencodec::helpers::parse_exif_orientation(&bytes) == Some(self.orientation) =>
            {
                Ok(Some(Arc::from(bytes)))
            }
            Ok(None) => Ok(None),
            Ok(Some(_)) | Err(_) => Err(at!(zencodec::CodecError::new(
                Some("zenwebp"),
                zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
                    zencodec::errors::InvalidKind::Parameters,
                )),
            ))
            .at_str("reconcile WebP EXIF orientation")
            .at_data(|| self.orientation.to_exif())),
        }
    }

    pub(super) fn build_inner_config(&self) -> EncoderConfig {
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
        let exif = self.prepared_exif().at()?;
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
            deferred_effort: self.config.deferred_effort(),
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
        let plan = self.row_plan(declaration).at()?;
        let encoder = self.encoder().at()?;
        Ok(WebpRowEncoder::new(encoder, declaration.clone(), plan))
    }

    fn animation_frame_encoder(
        self,
    ) -> Result<WebpAnimationFrameEncoder, At<zencodec::CodecError>> {
        let exif = self.prepared_exif().at()?;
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
            deferred_effort: self.config.deferred_effort(),
            anim_enc: None,
            begun: false,
            declared_frame_count: None,
            declared_descriptor: None,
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
            pack_scratch: Vec::new(),
        })
    }
}

// ── Encoder ─────────────────────────────────────────────────────────────────

/// Whether a resolved lossy [`EncoderConfig`] can accumulate rows directly into
/// MB-aligned YUV 4:2:0 planes with 0-bit parity against one-shot `encode()`.
///
/// Sharp YUV (`params.sharp_yuv.is_some()`), `target_zensim` closed-loop
/// iteration, and `--features analyzer` + `Preset::Auto` require the full
/// packed RGB(A) raster upfront and fall back to the `Raw` accumulator.
pub(super) fn can_stream_lossy(inner: &EncoderConfig) -> bool {
    let EncoderConfig::Lossy(cfg) = inner else {
        return false;
    };
    if cfg.target_zensim.is_some() {
        return false;
    }
    let params = inner.to_params();
    #[cfg(feature = "analyzer")]
    if params.preset == crate::Preset::Auto {
        return false;
    }
    params.sharp_yuv.is_none()
}

/// Map a supported U8 [`PixelFormat`] to `(PixelLayout, force_opaque)`.
///
/// Honors [`AlphaMode::Opaque`] on `RGBA8`, `BGRA8`, and `GRAYA8` so borrowed
/// storage with arbitrary values in the alpha lane encodes as fully opaque
/// (`A = 255`) rather than leaking stale transparency.
pub(crate) fn u8_layout_info(desc: &PixelFormat) -> Option<(PixelLayout, bool)> {
    let alpha_opaque = desc.color().alpha() == AlphaMode::Opaque;
    match desc.layout() {
        SampleLayout::RGB8 => Some((PixelLayout::Rgb8, false)),
        SampleLayout::BGR8 => Some((PixelLayout::Bgr8, false)),
        SampleLayout::RGBA8 => Some((PixelLayout::Rgba8, alpha_opaque)),
        SampleLayout::BGRA8 => Some((PixelLayout::Bgra8, alpha_opaque)),
        SampleLayout::RGBX8 => Some((PixelLayout::Rgba8, true)),
        SampleLayout::BGRX8 => Some((PixelLayout::Bgra8, true)),
        SampleLayout::GRAY8 => Some((PixelLayout::L8, false)),
        SampleLayout::GRAYA8 => Some((PixelLayout::La8, alpha_opaque)),
        _ => None,
    }
}

/// Single-image WebP encoder.
pub struct WebpEncoder {
    pub(super) inner_config: EncoderConfig,
    pub(super) deferred_effort: Option<operating_point::DeferredEffort>,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pub(super) pulse: Option<how_far::SharedPulse>,
    icc: Option<Arc<[u8]>>,
    exif: Option<Arc<[u8]>>,
    xmp: Option<Arc<[u8]>>,
    /// CICP carried from the source metadata. Feeds `resolve_color_emit` in
    /// `do_encode`; WebP has no CICP carrier so it is never emitted as-is.
    cicp: Option<zencodec::Cicp>,
    /// Resolved color-emission policy (from the job's `EncodePolicy`, defaulting
    /// to `ColorEmitPolicy::Balanced`).
    color_policy: zencodec::ColorEmitPolicy,
    pub(super) limits: ResourceLimits,
}

impl WebpEncoder {
    fn check_encode_limits(
        &self,
        w: u32,
        h: u32,
        bpp: u64,
        inner: &EncoderConfig,
    ) -> Result<(), At<EncodeError>> {
        self.limits
            .check_dimensions(w, h)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))?;
        // Honest pre-flight: gate on the calibrated peak estimate — the
        // encoder's working set (`heuristics::estimate_encode`, VmHWM-marginal
        // calibrated, 2026-06-23 sweep, safe-upper-bound `_EST` fit) PLUS the
        // input buffer held for the encode's duration — not just the
        // `w*h*bpp` input buffer, which under-states the real peak (lossless:
        // 18 MB fixed + 24 B/px working vs a 3-4 B/px input). Same
        // input+working convention as `estimate_encode_resources`. This is
        // the single encode-side memory enforcement point.
        let input_bytes = w as u64 * h as u64 * bpp;
        let est = crate::heuristics::estimate_encode(w, h, bpp as u8, inner);
        let estimated_mem = est.peak_memory_bytes.saturating_add(input_bytes);
        self.limits
            .check_memory(estimated_mem)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn do_encode_into(
        self,
        pixels: &[u8],
        layout: PixelLayout,
        w: u32,
        h: u32,
        stride_bytes: usize,
        force_opaque: bool,
        spec: &PixelFormat,
        output: &mut Vec<u8>,
    ) -> Result<usize, At<EncodeError>> {
        let effective_alpha = layout.has_alpha() && !force_opaque;
        let bpp = if force_opaque {
            3u64
        } else {
            layout.bytes_per_pixel() as u64
        };
        let (inner, _) = operating_point::resolve_effort(
            self.inner_config.clone(),
            self.deferred_effort,
            &ImageCharacteristics::new(w, h, spec.clone()),
        );
        self.check_encode_limits(w, h, bpp, &inner)?;

        let mut req = EncodeRequest::new(&inner, pixels, layout, w, h)
            .with_byte_stride(stride_bytes)
            .with_force_opaque(force_opaque);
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
            effective_alpha,
        )
        .at_named("resolve WebP output ICC")?;
        {
            let mut meta = crate::ImageMetadata::new();
            if let Some(icc) = icc_holder.as_deref() {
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
        let start_len = output.len();
        req.encode_into(output).at_named("encode WebP image")?;
        let written = output.len() - start_len;
        if let Err(e) = self.limits.check_output_size(written as u64) {
            output.truncate(start_len);
            return Err(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )));
        }
        Ok(written)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn do_encode_prepared_yuv_into(
        self,
        y_bytes: Vec<u8>,
        u_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        alpha_plane: Option<Vec<u8>>,
        w: u32,
        h: u32,
        spec: &PixelFormat,
        inner_override: Option<EncoderConfig>,
        output: &mut Vec<u8>,
    ) -> Result<usize, At<EncodeError>> {
        let has_alpha = alpha_plane.is_some();
        let bpp = if has_alpha { 4u64 } else { 3u64 };
        let inner = inner_override.unwrap_or_else(|| {
            operating_point::resolve_effort(
                self.inner_config.clone(),
                self.deferred_effort,
                &ImageCharacteristics::new(w, h, spec.clone()),
            )
            .0
        });
        self.check_encode_limits(w, h, bpp, &inner)?;
        let params = inner.to_params();
        crate::encoder::validate_frame_dimensions(w, h, true).at()?;
        inner
            .get_limits()
            .check_dimensions(w, h)
            .map_err(|e| at!(EncodeError::InvalidBufferSize(alloc::format!("{e}"))))?;

        let icc_holder = resolve_webp_icc(
            spec,
            self.icc.as_ref(),
            self.cicp,
            self.color_policy,
            has_alpha,
        )
        .at_named("resolve WebP output ICC")?;
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        let start_len = output.len();
        let res = crate::pulse::encode_with_pulse(
            pulse,
            stop.unwrap_or(&enough::Unstoppable),
            &crate::encoder::NoProgress,
            |stop, progress| {
                let mut encoder = crate::encoder::WebPEncoder::new(output);
                encoder.set_params(params);
                encoder.set_stop(stop);
                encoder.set_progress(progress);
                if let Some(icc) = icc_holder.as_deref() {
                    encoder.set_icc_profile(icc.to_vec());
                }
                if let Some(ref exif) = self.exif {
                    encoder.set_exif_metadata(exif.to_vec());
                }
                if let Some(ref xmp) = self.xmp {
                    encoder.set_xmp_metadata(xmp.to_vec());
                }
                encoder.encode_prepared_yuv(y_bytes, u_bytes, v_bytes, alpha_plane, w, h)
            },
        );
        if let Err(err) = res.at_named("encode WebP image") {
            output.truncate(start_len);
            return Err(err);
        }
        let written = output.len() - start_len;
        if let Err(e) = self.limits.check_output_size(written as u64) {
            output.truncate(start_len);
            return Err(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )));
        }
        Ok(written)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn do_encode_prepared_argb_into(
        self,
        argb: Vec<u32>,
        w: u32,
        h: u32,
        has_alpha: bool,
        spec: &PixelFormat,
        output: &mut Vec<u8>,
    ) -> Result<usize, At<EncodeError>> {
        let bpp = if has_alpha { 4u64 } else { 3u64 };
        let (inner, _) = operating_point::resolve_effort(
            self.inner_config.clone(),
            self.deferred_effort,
            &ImageCharacteristics::new(w, h, spec.clone()),
        );
        self.check_encode_limits(w, h, bpp, &inner)?;
        let params = inner.to_params();
        crate::encoder::validate_frame_dimensions(w, h, false).at()?;
        inner
            .get_limits()
            .check_dimensions(w, h)
            .map_err(|e| at!(EncodeError::InvalidBufferSize(alloc::format!("{e}"))))?;

        let icc_holder = resolve_webp_icc(
            spec,
            self.icc.as_ref(),
            self.cicp,
            self.color_policy,
            has_alpha,
        )
        .at_named("resolve WebP output ICC")?;
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        let start_len = output.len();
        let res = crate::pulse::encode_with_pulse(
            pulse,
            stop.unwrap_or(&enough::Unstoppable),
            &crate::encoder::NoProgress,
            |stop, progress| {
                let mut encoder = crate::encoder::WebPEncoder::new(output);
                encoder.set_params(params);
                encoder.set_stop(stop);
                encoder.set_progress(progress);
                if let Some(icc) = icc_holder.as_deref() {
                    encoder.set_icc_profile(icc.to_vec());
                }
                if let Some(ref exif) = self.exif {
                    encoder.set_exif_metadata(exif.to_vec());
                }
                if let Some(ref xmp) = self.xmp {
                    encoder.set_xmp_metadata(xmp.to_vec());
                }
                encoder.encode_prepared_argb(argb, w, h, has_alpha)
            },
        );
        if let Err(err) = res.at_named("encode WebP image") {
            output.truncate(start_len);
            return Err(err);
        }
        let written = output.len() - start_len;
        if let Err(e) = self.limits.check_output_size(written as u64) {
            output.truncate(start_len);
            return Err(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )));
        }
        Ok(written)
    }

    fn encode_view_into(
        self,
        pixels: PixelView<'_>,
        output: &mut Vec<u8>,
    ) -> Result<usize, At<EncodeError>> {
        let desc = pixels.format();
        if !supports_still_input(desc) {
            return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
        }
        let w = pixels.width();
        let h = pixels.height();

        // Zero-intermediate fast path for multi-band U8 `PixelView`s: convert
        // directly band-by-band into VP8L ARGB or VP8 YUV420 without first
        // materializing a contiguous full-frame raw byte buffer.
        if pixels.as_strided().is_none()
            && let Some((layout, force_opaque)) = u8_layout_info(desc)
        {
            let (inner, _) = operating_point::resolve_effort(
                self.inner_config.clone(),
                self.deferred_effort,
                &ImageCharacteristics::new(w, h, desc.clone()),
            );
            if inner.is_lossless() {
                let effective_alpha = layout.has_alpha() && !force_opaque;
                let bpp = if force_opaque {
                    3u64
                } else {
                    layout.bytes_per_pixel() as u64
                };
                self.check_encode_limits(w, h, bpp, &inner)?;
                let ww = w as usize;
                let hh = h as usize;
                let mut argb: Vec<u32> = crate::decoder::alloc_util::alloc_zeroed_typed(
                    inner.to_params().alloc_pref,
                    false,
                    ww.checked_mul(hh)
                        .ok_or_else(|| at!(EncodeError::InvalidDimensions))?,
                )
                .map_err(crate::encoder::alloc_failed_error)?;
                for band in pixels.bands() {
                    let y0 = band.start_y() as usize;
                    let bh = band.height() as usize;
                    crate::encoder::vp8l::write_layout_to_argb_rows(
                        band.as_bytes(),
                        band.stride_bytes(),
                        &mut argb[y0 * ww..(y0 + bh) * ww],
                        ww,
                        bh,
                        layout,
                        force_opaque,
                    );
                }
                return self.do_encode_prepared_argb_into(
                    argb,
                    w,
                    h,
                    effective_alpha,
                    desc,
                    output,
                );
            } else if can_stream_lossy(&inner) {
                let bpp = if force_opaque {
                    3u64
                } else {
                    layout.bytes_per_pixel() as u64
                };
                self.check_encode_limits(w, h, bpp, &inner)?;
                let mut writer = LossyYuvWriter::new(w, h, desc.clone(), inner, &self.limits)?;
                writer.push_view(&pixels);
                let (y, u, v, alpha, resolved_inner, spec) = writer.finish();
                return self.do_encode_prepared_yuv_into(
                    y,
                    u,
                    v,
                    alpha,
                    w,
                    h,
                    &spec,
                    Some(resolved_inner),
                    output,
                );
            }
        }

        let input = pixels_to_webp_input(&pixels).at()?;
        self.do_encode_into(
            &input.bytes,
            input.layout,
            input.width,
            input.height,
            input.stride_bytes,
            input.force_opaque,
            desc,
            output,
        )
    }
}

pub(super) fn supports_still_input(spec: &PixelFormat) -> bool {
    match spec.layout().sample() {
        SampleType::U8 => {
            spec.range().unwrap_or(SignalRange::Full) == SignalRange::Full
                && spec.color().alpha() != AlphaMode::Premultiplied
                && (spec.layout() == SampleLayout::GRAYA8
                    || spec.layout() == SampleLayout::BGR8
                    || ENCODE_DESCRIPTORS
                        .iter()
                        .any(|supported| supported.layout() == spec.layout()))
        }
        SampleType::F32 => ENCODE_DESCRIPTORS.contains(spec),
        _ => false,
    }
}

/// Cast `&[u8]` to `&[f32]`, copying to an aligned buffer only if needed.
pub(super) fn as_f32_slice(data: &[u8]) -> Cow<'_, [f32]> {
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

pub(crate) struct EncodedPixels<'a> {
    pub(crate) bytes: Cow<'a, [u8]>,
    pub(crate) layout: PixelLayout,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride_bytes: usize,
    pub(crate) force_opaque: bool,
}

/// Convert a type-erased [`PixelView`] into native WebP encoder input with
/// arbitrary byte-stride zero-copy for all supported U8 layouts (`RGB8`,
/// `BGR8`, `RGBA8`, `BGRA8`, `RGBX8`, `BGRX8`, `GRAY8`, `GRAYA8`).
pub(crate) fn pixels_to_webp_input<'a>(
    pixels: &PixelView<'a>,
) -> Result<EncodedPixels<'a>, At<EncodeError>> {
    pixels_to_webp_input_with_controls(
        pixels,
        crate::decoder::alloc_util::AllocPreference::CodecDefault,
        None,
        None,
    )
}

/// Like [`pixels_to_webp_input`], but uses fallible allocation under `alloc_pref`
/// and polls `stop` / `pulse` per row during F32→sRGB8 conversion.
pub(crate) fn pixels_to_webp_input_with_controls<'a>(
    pixels: &PixelView<'a>,
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<EncodedPixels<'a>, At<EncodeError>> {
    let desc = pixels.format();
    let w = pixels.width();
    let h = pixels.height();

    if let Some(stop) = stop {
        stop.check().map_err(|r| at!(EncodeError::from(r)))?;
    }
    if let Some(pulse) = pulse {
        pulse.check().map_err(|r| at!(EncodeError::from(r)))?;
    }

    if !supports_still_input(desc) {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }
    if let Some((layout, force_opaque)) = u8_layout_info(desc) {
        if let Some((bytes, stride_bytes)) = pixels.as_strided() {
            return Ok(EncodedPixels {
                bytes: Cow::Borrowed(bytes),
                layout,
                width: w,
                height: h,
                stride_bytes,
                force_opaque,
            });
        }
        let bpp = layout.bytes_per_pixel();
        let row_bytes = (w as usize)
            .checked_mul(bpp)
            .ok_or_else(|| at!(EncodeError::InvalidBufferSize("row stride overflow".into())))?;
        let total = row_bytes.checked_mul(h as usize).ok_or_else(|| {
            at!(EncodeError::InvalidBufferSize(
                "pixel buffer size overflow".into()
            ))
        })?;
        let mut flat =
            crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, total).map_err(|_| {
                at!(EncodeError::LimitExceeded(
                    zencodec::errors::LimitKind::Memory,
                    alloc::format!("cannot allocate {total} bytes for banded view"),
                ))
            })?;
        for (y, src_row) in pixels.rows().enumerate() {
            if let Some(stop) = stop {
                stop.check().map_err(|r| at!(EncodeError::from(r)))?;
            }
            if let Some(pulse) = pulse {
                pulse.check().map_err(|r| at!(EncodeError::from(r)))?;
            }
            flat[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src_row);
        }
        return Ok(EncodedPixels {
            bytes: Cow::Owned(flat),
            layout,
            width: w,
            height: h,
            stride_bytes: row_bytes,
            force_opaque,
        });
    }

    let ww = w as usize;
    let hh = h as usize;
    let (layout, channels, is_rgba) = if *desc == PixelFormat::RGBF32_LINEAR {
        (PixelLayout::Rgb8, 3usize, false)
    } else if *desc == PixelFormat::RGBAF32_LINEAR {
        (PixelLayout::Rgba8, 4usize, true)
    } else if *desc == PixelFormat::GRAYF32_LINEAR {
        (PixelLayout::L8, 1usize, false)
    } else {
        return Err(at!(EncodeError::InvalidBufferSize(alloc::format!(
            "unsupported pixel format for WebP encode: {:?}",
            desc
        ))));
    };
    let row_bytes = ww
        .checked_mul(channels)
        .ok_or_else(|| at!(EncodeError::InvalidBufferSize("row stride overflow".into())))?;
    let total = row_bytes.checked_mul(hh).ok_or_else(|| {
        at!(EncodeError::InvalidBufferSize(
            "pixel buffer size overflow".into()
        ))
    })?;
    let mut out =
        crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, total).map_err(|_| {
            at!(EncodeError::LimitExceeded(
                zencodec::errors::LimitKind::Memory,
                alloc::format!("cannot allocate {total} bytes for F32->sRGB8 conversion"),
            ))
        })?;
    for y in 0..hh {
        if let Some(stop) = stop {
            stop.check().map_err(|r| at!(EncodeError::from(r)))?;
        }
        if let Some(pulse) = pulse {
            pulse.check().map_err(|r| at!(EncodeError::from(r)))?;
        }
        let floats = as_f32_slice(pixels.row(y as u32));
        let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
        if is_rgba {
            linear_srgb::default::linear_to_srgb_u8_rgba_slice(&floats, dst_row);
        } else {
            linear_srgb::default::linear_to_srgb_u8_slice(&floats, dst_row);
        }
    }
    Ok(EncodedPixels {
        bytes: Cow::Owned(out),
        layout,
        width: w,
        height: h,
        stride_bytes: row_bytes,
        force_opaque: false,
    })
}

impl zencodec::encode::Encoder for WebpEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, At<zencodec::CodecError>> {
        let mut out = Vec::new();
        self.encode_view_into(pixels, &mut out)
            .at()
            .map_err(zencodec::CodecError::of)?;
        Ok(EncodeOutput::new(out, ImageFormat::WebP))
    }

    fn encode_into(
        self,
        pixels: PixelView<'_>,
        out: &mut Vec<u8>,
    ) -> Result<usize, At<zencodec::CodecError>> {
        self.encode_view_into(pixels, out)
            .at()
            .map_err(zencodec::CodecError::of)
    }
}
