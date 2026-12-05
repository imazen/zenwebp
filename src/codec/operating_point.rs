//! WebP's native controls and the zencodec operating-point transaction.

use alloc::{borrow::Cow, vec, vec::Vec};
use core::hash::{Hash, Hasher};

use zencodec::ImageFormat;
use zencodec::encode::{
    ConflictPolicy, ConflictResolution, CustomCodecParams, CustomParamsError, DecodeComplexity,
    DecodeComplexityError, DecodeComplexityOption, Effort, EffortError, EffortStep, EffortSupport,
    EncodeParams, EncodeParamsError, EncoderConfig as _, Fidelity, FidelityTargetError,
    OperatingPoint, ResolutionAdjustment, ResolutionAxis, custom_params_eq,
};
use zencodec::estimate::{ContentClass, ImageCharacteristics};

use super::WebpEncoderConfig;
use crate::{EncoderConfig, Preset};

/// WebP-native overrides for [`EncodeParams`].
///
/// An unset field inherits the registered encoder config. Preset, SNS, filter,
/// segments, and SharpYUV apply to VP8. Near-lossless preprocessing and hidden
/// RGB preservation apply to VP8L.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WebpCustomParams {
    method: Option<u8>,
    native_quality: Option<u8>,
    preset: Option<Preset>,
    sns_strength: Option<u8>,
    filter_strength: Option<u8>,
    filter_sharpness: Option<u8>,
    segments: Option<u8>,
    #[cfg(feature = "__expert")]
    sharp_yuv: Option<bool>,
    near_lossless: Option<u8>,
    exact: Option<bool>,
    // A resolved point reports the native dial. The existing shared fidelity
    // setter accepts calibrated quality, so avoid calibrating it again on replay.
    replay: bool,
}

macro_rules! custom_field {
    ($field:ident, $setter:ident, $ty:ty, $doc:literal) => {
        #[doc = $doc]
        #[must_use]
        pub fn $setter(mut self, value: $ty) -> Self {
            self.$field = Some(value);
            self
        }

        #[doc = concat!("Return the explicit `", stringify!($field), "` override.")]
        #[must_use]
        pub const fn $field(&self) -> Option<$ty> {
            self.$field
        }
    };
}

impl WebpCustomParams {
    /// Create an empty override.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    custom_field!(method, with_method, u8, "Pin the native WebP method (0–6).");
    custom_field!(
        native_quality,
        with_native_quality,
        u8,
        "Pin the VP8 quality or VP8L compression quality dial (0–100)."
    );
    custom_field!(preset, with_preset, Preset, "Select a VP8 preset.");
    custom_field!(
        sns_strength,
        with_sns_strength,
        u8,
        "Set VP8 spatial noise shaping (0–100)."
    );
    custom_field!(
        filter_strength,
        with_filter_strength,
        u8,
        "Set VP8 loop filter strength (0–100)."
    );
    custom_field!(
        filter_sharpness,
        with_filter_sharpness,
        u8,
        "Set VP8 loop filter sharpness (0–7)."
    );
    custom_field!(
        segments,
        with_segments,
        u8,
        "Set the VP8 segment count (1–4)."
    );
    #[cfg(feature = "__expert")]
    custom_field!(
        sharp_yuv,
        with_sharp_yuv,
        bool,
        "Enable or disable VP8 SharpYUV conversion."
    );
    custom_field!(
        near_lossless,
        with_near_lossless,
        u8,
        "Set VP8L near-lossless preprocessing (0–100, 100 disables it)."
    );
    custom_field!(
        exact,
        with_exact,
        bool,
        "Preserve VP8L RGB values under fully transparent pixels."
    );
}

impl CustomCodecParams for WebpCustomParams {
    fn format(&self) -> ImageFormat {
        ImageFormat::WebP
    }

    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        custom_params_eq(self, other)
    }
}

const METHOD_RANGE: [i32; 2] = [0, 6];
const ARCHIVAL_LEVEL: f32 = 1.5;
// Single-core RGB8 decode estimates relative to baseline 4:2:0 JPEG.
// Discovery has no image class. These mix the photo and graphic anchors.
const VP8L_DECODE: [DecodeComplexityOption; 1] =
    [DecodeComplexityOption::default_combined("VP8L").with_decode_cost(1.2)];
const VP8_DEFAULT: DecodeComplexityOption =
    DecodeComplexityOption::default_combined("VP8 default tools").with_decode_cost(2.4);
const VP8_FAST: DecodeComplexityOption =
    DecodeComplexityOption::new(DecodeComplexity::Fast, "VP8 without loop filter")
        .with_decode_cost(2.2);
const VP8_FASTEST: DecodeComplexityOption = DecodeComplexityOption::new(
    DecodeComplexity::Fastest,
    "VP8 without loop filter or segmentation",
)
.with_decode_cost(2.3);

const fn effort_steps(labels: [&'static str; 7]) -> [EffortStep; 7] {
    let mut steps = [EffortStep::new(Effort::Fixed(0.0), ""); 7];
    let mut method = 0;
    while method < 7 {
        steps[method] = EffortStep::new(Effort::Fixed(method as f32 / 6.0), labels[method])
            .with_native_effort(method as i32);
        method += 1;
    }
    steps
}

const VP8_EFFORT: [EffortStep; 7] = effort_steps([
    "VP8 method 0",
    "VP8 method 1",
    "VP8 method 2",
    "VP8 method 3",
    "VP8 method 4",
    "VP8 method 5",
    "VP8 method 6",
]);
const VP8L_EFFORT: [EffortStep; 8] = {
    let inner = effort_steps([
        "VP8L method 0",
        "VP8L method 1",
        "VP8L method 2",
        "VP8L method 3",
        "VP8L method 4",
        "VP8L method 5",
        "VP8L method 6",
    ]);
    [
        inner[0],
        inner[1],
        inner[2],
        inner[3],
        inner[4],
        inner[5],
        inner[6],
        EffortStep::new(Effort::ARCHIVAL, "VP8L exhaustive transform search")
            .with_archival(true)
            .with_native_effort(6),
    ]
};

pub(super) fn is_archival(effort: Effort) -> bool {
    matches!(effort, Effort::Fixed(level) if level > 1.0)
}

fn is_restricted(tier: DecodeComplexity) -> bool {
    matches!(tier, DecodeComplexity::Fast | DecodeComplexity::Fastest)
}

fn merge_pin<T: Copy + PartialEq>(
    pin: &mut Option<T>,
    standard: T,
    axis: ResolutionAxis,
    field: &'static str,
    detail: &'static str,
    policy: ConflictPolicy,
    adjustments: &mut Vec<ResolutionAdjustment>,
) -> Result<bool, CustomParamsError> {
    if pin.is_none_or(|value| value == standard) {
        return Ok(true);
    }
    let (winner, adjustment) = policy.resolve_conflict(axis, field, detail)?;
    adjustments.push(adjustment);
    if winner == ConflictResolution::UseStandard {
        *pin = Some(standard);
        Ok(true)
    } else {
        Ok(false)
    }
}

fn checked_value(
    value: u8,
    range: core::ops::RangeInclusive<u8>,
    policy: ConflictPolicy,
    adjustments: &mut Vec<ResolutionAdjustment>,
    detail: &'static str,
) -> Result<u8, EncodeParamsError> {
    if range.contains(&value) {
        return Ok(value);
    }
    if policy == ConflictPolicy::SnapToSupported {
        adjustments.push(ResolutionAdjustment::Clamped {
            axis: ResolutionAxis::Custom,
            detail,
        });
        Ok(value.clamp(*range.start(), *range.end()))
    } else {
        Err(EncodeParamsError::InvalidValue {
            axis: ResolutionAxis::Custom,
            detail,
        })
    }
}

/// Adaptive effort is per raster. Streaming animation does not know the
/// final frame count when it has to encode its first frame.
pub(super) fn resolve_adaptive(
    inner: EncoderConfig,
    base: Option<f32>,
    image: &ImageCharacteristics,
) -> EncoderConfig {
    let Some(base) = base else { return inner };
    let level = if image.frame_count() > 1 {
        Effort::adaptive_level_for_pixels(base, image.pixels())
    } else {
        Effort::adaptive_level_for_image(base, image)
    };
    inner.with_method(Effort::map_level_to_range(level, METHOD_RANGE) as u8)
}

impl WebpEncoderConfig {
    pub(super) fn adaptive_effort(&self) -> Option<f32> {
        match self.effort_request {
            Some(Effort::Adaptive(base)) => Some(base),
            _ => None,
        }
    }

    pub(super) fn effort_support(&self) -> EffortSupport {
        let (steps, max): (&'static [EffortStep], f32) = if self.inner.is_lossless() {
            (&VP8L_EFFORT, ARCHIVAL_LEVEL)
        } else {
            (&VP8_EFFORT, 1.0)
        };
        EffortSupport::new(Cow::Borrowed(steps))
            .with_max_fixed(Some(max))
            .with_adaptive(true)
            .with_native_range(METHOD_RANGE)
    }

    pub(super) fn apply_effort(mut self, effort: Effort) -> Result<Self, EffortError> {
        effort.validate()?;
        let method = match effort {
            Effort::Fixed(level) if level <= 1.0 => Effort::map_level_to_range(level, METHOD_RANGE),
            Effort::Fixed(level) if self.inner.is_lossless() && level <= ARCHIVAL_LEVEL => 6,
            Effort::Adaptive(base) if base <= 1.0 => Effort::map_level_to_range(base, METHOD_RANGE),
            Effort::CodecSpecific(native) if (0..=6).contains(&native) => native,
            _ => return Err(EffortError::Unsupported),
        };
        self = self.with_method(method as u8);
        self.effort_request = Some(effort);
        Ok(self)
    }

    pub(super) fn decode_options(&self) -> Cow<'static, [DecodeComplexityOption]> {
        let normal = VP8_DEFAULT;
        let Some(vp8) = self.inner.as_lossy() else {
            return Cow::Borrowed(&VP8L_DECODE);
        };
        if vp8.preset == Some(Preset::Auto) {
            return Cow::Owned(vec![normal]);
        }

        let native = vp8.to_params();
        let mut fastest = VP8_FASTEST;
        if native.filter_strength == 0 {
            if native.num_segments == 1 {
                return Cow::Owned(vec![
                    fastest
                        .with_alias(DecodeComplexity::Fast)
                        .with_alias(DecodeComplexity::Normal)
                        .with_alias(DecodeComplexity::Unconstrained),
                ]);
            }
            let fast = VP8_FAST
                .with_alias(DecodeComplexity::Normal)
                .with_alias(DecodeComplexity::Unconstrained);
            Cow::Owned(vec![fastest, fast])
        } else if native.num_segments == 1 {
            fastest = fastest.with_alias(DecodeComplexity::Fast);
            Cow::Owned(vec![fastest, normal])
        } else {
            Cow::Owned(vec![fastest, VP8_FAST, normal])
        }
    }

    pub(super) fn apply_decode_complexity(
        mut self,
        tier: DecodeComplexity,
    ) -> Result<Self, DecodeComplexityError> {
        if !self
            .decode_options()
            .iter()
            .any(|option| option.matches(tier))
        {
            return Err(DecodeComplexityError::Unsupported);
        }
        self.decode_request = Some(tier);
        Ok(self)
    }

    pub(super) fn decode_config(&self) -> EncoderConfig {
        let mut inner = self.inner.clone();
        if let EncoderConfig::Lossy(vp8) = &mut inner {
            if self.decode_request.is_some_and(is_restricted) {
                vp8.filter_strength = Some(0);
            }
            if self.decode_request == Some(DecodeComplexity::Fastest) {
                vp8.segments = Some(1);
            }
        }
        if let EncoderConfig::Lossless(vp8l) = &mut inner
            && self.effort_request.is_some_and(is_archival)
        {
            vp8l.quality = 100.0;
        }
        inner
    }

    pub(super) fn resolve_inner(&self, image: &ImageCharacteristics) -> EncoderConfig {
        resolve_adaptive(self.decode_config(), self.adaptive_effort(), image)
    }

    pub(super) fn configure_params(
        mut self,
        params: &EncodeParams,
    ) -> Result<(Self, Vec<ResolutionAdjustment>), EncodeParamsError> {
        let policy = params.conflict_policy();
        let (custom, foreign) = policy.extract_custom::<WebpCustomParams>(params)?;
        let mut adjustments = Vec::new();
        adjustments.extend(foreign);
        let mut custom = custom.cloned().unwrap_or_default();
        let requested_fidelity = params.fidelity();
        let replay_quality = custom.replay
            && custom
                .native_quality
                .is_some_and(|q| requested_fidelity == Some(Fidelity::codec_quality(f32::from(q))));

        if let Some(fidelity) = requested_fidelity {
            // A replay's native quality also fixes the VP8 mode.
            self = if replay_quality {
                self.with_lossless_mode(false)
            } else {
                match self.clone().try_with_fidelity(fidelity) {
                    Ok(config) => config,
                    Err(FidelityTargetError::Substituted { .. })
                        if policy == ConflictPolicy::SnapToSupported =>
                    {
                        adjustments.push(ResolutionAdjustment::Snapped {
                            axis: ResolutionAxis::Fidelity,
                            detail: "target mapped to the available WebP quality dial",
                        });
                        self.with_fidelity(fidelity)
                    }
                    Err(error) => return Err(error.into()),
                }
            };
        }

        if let Some(quality) = custom.native_quality {
            let quality = checked_value(
                quality,
                0..=100,
                policy,
                &mut adjustments,
                "native_quality must be in 0..=100",
            )?;
            custom.native_quality = Some(quality);
            if requested_fidelity.is_none_or(Fidelity::is_lossless)
                || replay_quality
                || !merge_pin(
                    &mut custom.native_quality,
                    self.inner.to_params().lossy_quality,
                    ResolutionAxis::Fidelity,
                    "native_quality",
                    "fidelity and native_quality select different VP8 quality values",
                    policy,
                    &mut adjustments,
                )?
            {
                self = self.with_quality(f32::from(quality));
            }
        }

        self = self.configure_effort(params, &mut custom, &mut adjustments)?;
        if self.effort_request.is_some_and(is_archival)
            && !merge_pin(
                &mut custom.native_quality,
                100,
                ResolutionAxis::Effort,
                "native_quality",
                "VP8L exhaustive effort requires native quality 100",
                policy,
                &mut adjustments,
            )?
        {
            self = self.with_method(6);
        }
        self.apply_custom_tools(&custom, params, &mut adjustments)?;
        self.configure_decode(params, &mut adjustments)?;

        if let Some(quality) = params.alpha_quality() {
            if !quality.is_finite()
                || (policy != ConflictPolicy::SnapToSupported && !(0.0..=100.0).contains(&quality))
            {
                return Err(EncodeParamsError::InvalidValue {
                    axis: ResolutionAxis::AlphaQuality,
                    detail: "alpha_quality must be finite and in 0..=100",
                });
            }
            if self.inner.is_lossless() {
                let detail = "VP8L has no separately quantized alpha plane";
                if policy == ConflictPolicy::Strict {
                    return Err(EncodeParamsError::UnsupportedKnob {
                        axis: ResolutionAxis::AlphaQuality,
                        detail,
                    });
                }
                adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
                    axis: ResolutionAxis::AlphaQuality,
                    detail,
                });
            } else {
                self = self.with_alpha_quality_value(quality);
                if self.alpha_quality() != Some(quality) {
                    adjustments.push(ResolutionAdjustment::Clamped {
                        axis: ResolutionAxis::AlphaQuality,
                        detail: "VP8 alpha quality uses whole percentages in 0..=100",
                    });
                }
            }
        }
        if params.prefer_streaming().is_some() {
            adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
                axis: ResolutionAxis::Streaming,
                detail: "WebP row input buffers a full raster before emitting bytes",
            });
        }
        Ok((self, adjustments))
    }

    fn configure_effort(
        mut self,
        params: &EncodeParams,
        custom: &mut WebpCustomParams,
        adjustments: &mut Vec<ResolutionAdjustment>,
    ) -> Result<Self, EncodeParamsError> {
        let policy = params.conflict_policy();
        let standard = params.effort();
        let generic = params.generic_effort();
        if standard.is_some() && generic.is_some() {
            if policy == ConflictPolicy::Strict {
                return Err(CustomParamsError::Conflict {
                    axis: ResolutionAxis::Effort,
                    detail: "generic_effort and effort are both set",
                }
                .into());
            }
            adjustments.push(ResolutionAdjustment::StandardOverridden {
                axis: ResolutionAxis::Effort,
                detail: "effort takes precedence over generic_effort",
            });
        }
        if let Some(requested) = standard {
            requested.validate()?;
            let effort = match requested {
                Effort::Fixed(level) => {
                    let max = self.effort_support().max_fixed().unwrap_or(1.0);
                    Effort::Fixed(clamp_effort(level, max, policy, adjustments))
                }
                Effort::Adaptive(base) => {
                    Effort::Adaptive(clamp_effort(base, 1.0, policy, adjustments))
                }
                _ => requested,
            };
            self = self.apply_effort(effort)?;
        } else if let Some(generic) = generic {
            self = self.with_generic_effort(generic);
            if !(0..=10).contains(&generic) {
                adjustments.push(ResolutionAdjustment::Clamped {
                    axis: ResolutionAxis::Effort,
                    detail: "generic_effort clamped to 0..=10",
                });
            }
        }

        if let Some(native) = custom.method {
            let native = checked_value(
                native,
                0..=6,
                policy,
                adjustments,
                "method must be in 0..=6",
            )?;
            custom.method = Some(native);
            // A fixed method cannot satisfy a shape-adaptive request.
            let expected = if self.adaptive_effort().is_some() {
                u8::MAX
            } else {
                self.inner.get_method()
            };
            if (standard.is_none() && generic.is_none())
                || !merge_pin(
                    &mut custom.method,
                    expected,
                    ResolutionAxis::Effort,
                    "method",
                    "effort and method select different WebP search settings",
                    policy,
                    adjustments,
                )?
            {
                self = self.with_method(native);
            }
        }
        Ok(self)
    }

    fn apply_custom_tools(
        &mut self,
        custom: &WebpCustomParams,
        params: &EncodeParams,
        adjustments: &mut Vec<ResolutionAdjustment>,
    ) -> Result<(), EncodeParamsError> {
        let policy = params.conflict_policy();
        let sharp_yuv = {
            #[cfg(feature = "__expert")]
            {
                custom.sharp_yuv
            }
            #[cfg(not(feature = "__expert"))]
            {
                None::<bool>
            }
        };
        match &mut self.inner {
            EncoderConfig::Lossy(vp8) => {
                if custom.near_lossless.is_some() || custom.exact.is_some() {
                    inapplicable(policy, adjustments, "near_lossless and exact require VP8L")?;
                }
                if let Some(preset) = custom.preset {
                    vp8.preset = Some(preset);
                }
                for (pin, field, range, detail) in [
                    (
                        custom.sns_strength,
                        &mut vp8.sns_strength,
                        0..=100,
                        "sns_strength must be in 0..=100",
                    ),
                    (
                        custom.filter_strength,
                        &mut vp8.filter_strength,
                        0..=100,
                        "filter_strength must be in 0..=100",
                    ),
                    (
                        custom.filter_sharpness,
                        &mut vp8.filter_sharpness,
                        0..=7,
                        "filter_sharpness must be in 0..=7",
                    ),
                    (
                        custom.segments,
                        &mut vp8.segments,
                        1..=4,
                        "segments must be in 1..=4",
                    ),
                ] {
                    if let Some(value) = pin {
                        *field = Some(checked_value(value, range, policy, adjustments, detail)?);
                    }
                }
                #[cfg(feature = "__expert")]
                if let Some(sharp) = sharp_yuv {
                    vp8.sharp_yuv = sharp.then(Default::default);
                }
            }
            EncoderConfig::Lossless(vp8l) => {
                if custom.preset.is_some()
                    || custom.sns_strength.is_some()
                    || custom.filter_strength.is_some()
                    || custom.filter_sharpness.is_some()
                    || custom.segments.is_some()
                    || sharp_yuv.is_some()
                {
                    inapplicable(
                        policy,
                        adjustments,
                        "preset, SNS, loop filter, segments and SharpYUV require VP8",
                    )?;
                }
                if let Some(value) = custom.near_lossless {
                    vp8l.near_lossless = checked_value(
                        value,
                        0..=100,
                        policy,
                        adjustments,
                        "near_lossless must be in 0..=100",
                    )?;
                }
                if params.fidelity() == Some(Fidelity::Lossless) && vp8l.near_lossless != 100 {
                    let mut pin = Some(vp8l.near_lossless);
                    merge_pin(
                        &mut pin,
                        100,
                        ResolutionAxis::Fidelity,
                        "near_lossless",
                        "near-lossless preprocessing changes VP8L input pixels",
                        policy,
                        adjustments,
                    )?;
                    vp8l.near_lossless = pin.expect("near_lossless is set");
                }
                if let Some(exact) = custom.exact {
                    vp8l.exact = exact;
                }
            }
        }
        Ok(())
    }

    fn configure_decode(
        &mut self,
        params: &EncodeParams,
        adjustments: &mut Vec<ResolutionAdjustment>,
    ) -> Result<(), EncodeParamsError> {
        let policy = params.conflict_policy();
        let Some(mut tier) = params.decode_complexity().or(self.decode_request) else {
            return Ok(());
        };
        if is_restricted(tier)
            && (params.decode_complexity().is_some() || params.custom().is_some())
            && let EncoderConfig::Lossy(vp8) = &mut self.inner
        {
            if vp8.preset == Some(Preset::Auto)
                && !merge_pin(
                    &mut vp8.preset,
                    Preset::Default,
                    ResolutionAxis::DecodeComplexity,
                    "preset",
                    "Auto tunes the loop filter and segments from image content",
                    policy,
                    adjustments,
                )?
            {
                self.decode_request = Some(DecodeComplexity::Unconstrained);
                return Ok(());
            }
            let restrict_filter = merge_pin(
                &mut vp8.filter_strength,
                0,
                ResolutionAxis::DecodeComplexity,
                "filter_strength",
                "requested VP8 decode tier disables the loop filter",
                policy,
                adjustments,
            )?;
            if !restrict_filter {
                self.decode_request = Some(DecodeComplexity::Unconstrained);
                return Ok(());
            }
            if tier == DecodeComplexity::Fastest
                && !merge_pin(
                    &mut vp8.segments,
                    1,
                    ResolutionAxis::DecodeComplexity,
                    "segments",
                    "Fastest VP8 disables segmentation",
                    policy,
                    adjustments,
                )?
            {
                tier = DecodeComplexity::Fast;
            }
        }
        let options = self.decode_options();
        if !options.iter().any(|option| option.matches(tier)) {
            if policy != ConflictPolicy::SnapToSupported {
                return Err(DecodeComplexityError::Unsupported.into());
            }
            tier = tier
                .snap_to_supported(&options)
                .ok_or(DecodeComplexityError::Unsupported)?
                .tier();
            adjustments.push(ResolutionAdjustment::Snapped {
                axis: ResolutionAxis::DecodeComplexity,
                detail: "decode tier snapped to a profile available in the active WebP mode",
            });
        }
        self.decode_request = Some(tier);
        Ok(())
    }

    pub(super) fn resolve_point(
        &self,
        image: &ImageCharacteristics,
        requested: Option<&EncodeParams>,
        mut adjustments: Vec<ResolutionAdjustment>,
    ) -> OperatingPoint {
        let mut inner = self.resolve_inner(image);
        let tier = self
            .decode_request
            .unwrap_or(DecodeComplexity::Unconstrained);
        let options = self.decode_options();
        let option = options.iter().find(|option| option.matches(tier));
        let requested_effort = requested
            .and_then(EncodeParams::effort)
            .or(self.effort_request);
        let native = inner.to_params();
        let effective_effort = match self.effort_request {
            Some(Effort::Fixed(level)) if level > 1.0 => Effort::ARCHIVAL,
            Some(Effort::Fixed(_) | Effort::Adaptive(_)) => Effort::Fixed(
                Effort::normalize_from_range(i32::from(native.method), METHOD_RANGE),
            ),
            _ => Effort::CodecSpecific(i32::from(native.method)),
        };
        if let (Some(Effort::Fixed(level)), Effort::Fixed(effective)) =
            (self.effort_request, effective_effort)
            && level != effective
        {
            adjustments.push(ResolutionAdjustment::Snapped {
                axis: ResolutionAxis::Effort,
                detail: "fixed effort rounded to a WebP method or the exhaustive stop",
            });
        }

        // An external Offer is available during planning. Freeze its concrete
        // tuning in the replay params so the encode needs no second analysis.
        resolve_offered_preset(&mut inner, image);
        let native = inner.to_params();
        let mut point = OperatingPoint::new(option.map_or(tier, DecodeComplexityOption::tier))
            .with_resolved_fingerprint(fingerprint(&inner, image))
            .with_effective_effort(effective_effort)
            .with_effective_native_effort(i32::from(native.method))
            .with_resolved_custom(resolved_custom(&inner))
            .with_adjustments(adjustments);
        if let Some(tier) = requested
            .and_then(EncodeParams::decode_complexity)
            .or(self.decode_request)
        {
            point = point.with_requested_decode_complexity(tier);
        }
        if let Some(effort) = requested_effort {
            point = point.with_requested_effort(effort);
        }
        if let Some(fidelity) = requested.and_then(EncodeParams::fidelity) {
            point = point.with_requested_fidelity(fidelity);
        }
        if native.use_lossy {
            if native.target_size == 0
                && native.target_psnr <= 0.0
                && inner
                    .as_lossy()
                    .is_some_and(|vp8| vp8.target_zensim.is_none())
            {
                point = point.with_effective_fidelity(Fidelity::codec_quality(f32::from(
                    native.lossy_quality,
                )));
            }
        } else if native.near_lossless == 100 {
            point = point.with_effective_fidelity(Fidelity::Lossless);
        }
        point = point.with_decode_cost(decode_cost(&native, image.content_class()));
        if let Some(ratio) = relative_file_size(&native, image.content_class()) {
            point = point.with_relative_file_size(ratio);
        }
        point
    }
}

fn clamp_effort(
    value: f32,
    max: f32,
    policy: ConflictPolicy,
    adjustments: &mut Vec<ResolutionAdjustment>,
) -> f32 {
    if value > max && policy == ConflictPolicy::SnapToSupported {
        adjustments.push(ResolutionAdjustment::Clamped {
            axis: ResolutionAxis::Effort,
            detail: "effort exceeds the active WebP mode's range",
        });
        max
    } else {
        value
    }
}

fn inapplicable(
    policy: ConflictPolicy,
    adjustments: &mut Vec<ResolutionAdjustment>,
    detail: &'static str,
) -> Result<(), EncodeParamsError> {
    if matches!(
        policy,
        ConflictPolicy::Strict | ConflictPolicy::PreferCustom
    ) {
        return Err(EncodeParamsError::UnsupportedKnob {
            axis: ResolutionAxis::Custom,
            detail,
        });
    }
    adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
        axis: ResolutionAxis::Custom,
        detail,
    });
    Ok(())
}

fn resolved_custom(inner: &EncoderConfig) -> WebpCustomParams {
    let params = inner.to_params();
    let mut custom = WebpCustomParams::new()
        .with_method(params.method)
        .with_native_quality(params.lossy_quality);
    custom.replay = true;
    match inner {
        EncoderConfig::Lossy(vp8) => {
            custom.preset = vp8.preset;
            custom.sns_strength = vp8.sns_strength;
            custom.filter_strength = vp8.filter_strength;
            custom.filter_sharpness = vp8.filter_sharpness;
            custom.segments = vp8.segments;
            #[cfg(feature = "__expert")]
            {
                custom.sharp_yuv = match vp8.sharp_yuv {
                    None => Some(false),
                    Some(config) if config == Default::default() => Some(true),
                    Some(_) => None,
                };
            }
        }
        EncoderConfig::Lossless(_) => {
            custom.near_lossless = Some(params.near_lossless);
            custom.exact = Some(params.exact);
        }
    }
    custom
}

#[cfg(feature = "analyzer")]
fn resolve_offered_preset(inner: &mut EncoderConfig, image: &ImageCharacteristics) {
    use crate::encoder::analysis::{
        analyzer_preset_tuning,
        classifier::{CLASSIFIER_FEATURES, classify_image_type_from_owned_offer},
    };
    let EncoderConfig::Lossy(vp8) = inner else {
        return;
    };
    if vp8.preset != Some(Preset::Auto)
        || image.frame_count() > 1
        || !matches!(
            image.pixel_format().layout(),
            zenpixels::SampleLayout::RGB8 | zenpixels::SampleLayout::RGBA8
        )
    {
        return;
    }
    let Some(offer) = image.analysis_arc::<zenanalyze_api::OwnedOffer>() else {
        return;
    };
    if !CLASSIFIER_FEATURES
        .iter()
        .all(|name| offer.get(name).is_some())
    {
        return;
    }
    let (bucket, _) = classify_image_type_from_owned_offer(&offer, image.width(), image.height());
    let (preset, (sns, filter, sharpness, segments)) = analyzer_preset_tuning(bucket);
    vp8.preset = Some(preset);
    vp8.sns_strength = Some(sns);
    vp8.filter_strength = Some(filter);
    vp8.filter_sharpness = Some(sharpness);
    vp8.segments = Some(segments);
}

#[cfg(not(feature = "analyzer"))]
fn resolve_offered_preset(_: &mut EncoderConfig, _: &ImageCharacteristics) {}

// Reference: five CID22 photos and five synthetic graphics at 512²,
// native method 4, qualities 50/75/90, using baseline 4:2:0 JPEG as
// the reference. Coarse CPU-cost hints, with segmentation-off's
// extra entropy work included in the measurement.
fn decode_cost(params: &crate::encoder::EncoderParams, class: Option<ContentClass>) -> f32 {
    let (normal, fast, fastest, lossless) = match class {
        Some(ContentClass::Photo) => (3.4, 3.2, 3.2, 3.5),
        Some(ContentClass::Graphic | ContentClass::Text) => (1.7, 1.5, 1.6, 0.4),
        _ => (2.4, 2.2, 2.3, 1.2),
    };
    if !params.use_lossy {
        lossless
    } else if params.filter_strength != 0 || params.preset == Preset::Auto {
        normal
    } else if params.num_segments == 1 {
        fastest
    } else {
        fast
    }
}

fn relative_file_size(
    params: &crate::encoder::EncoderParams,
    class: Option<ContentClass>,
) -> Option<f32> {
    if params.method != 4 {
        return None;
    }
    if !params.use_lossy {
        return (params.lossy_quality == 75 && params.near_lossless == 100 && !params.exact)
            .then_some(1.0);
    }
    if params.preset != Preset::Default
        || params.sns_strength != 50
        || params.target_size != 0
        || params.target_psnr != 0.0
        || params.sharp_yuv.is_some()
        || params.alpha_quality != 100
        || params.alpha_effort.is_some()
        || params.partition_limit.is_some()
        || params.filter_sharpness != 0
        || params.smooth_segment_map
        || params.multi_pass_stats
        || params.cost_model != crate::CostModel::ZenwebpDefault
        || params.segment_quant_overrides.is_some()
        || !(50..=90).contains(&params.lossy_quality)
    {
        return None;
    }
    match (params.filter_strength, params.num_segments) {
        (60 | 0, 4) => Some(1.0),
        (0, 1) => Some(match class {
            Some(ContentClass::Photo) => 1.03,
            Some(ContentClass::Graphic | ContentClass::Text) => 1.07,
            _ => 1.05,
        }),
        _ => None,
    }
}

/// Hash the native settings after default/preset lowering and adaptive effort
/// selection. Operation metadata and resource limits are supplied separately.
fn fingerprint(inner: &EncoderConfig, image: &ImageCharacteristics) -> u64 {
    let mut hash = FingerprintHasher(0xcbf2_9ce4_8422_2325);
    let crate::encoder::EncoderParams {
        use_lossy,
        lossy_quality,
        method,
        sns_strength,
        filter_strength,
        filter_sharpness,
        num_segments,
        preset,
        target_size,
        target_psnr,
        sharp_yuv,
        alpha_quality,
        alpha_effort,
        partition_limit,
        exact,
        near_lossless,
        smooth_segment_map,
        cost_model,
        multi_pass_stats,
        segment_quant_overrides,
        alloc_pref: _,
    } = inner.to_params();

    (use_lossy, lossy_quality, method).hash(&mut hash);
    if use_lossy {
        // Concrete presets are just defaults for these fields. Auto still
        // changes the encode pipeline and must be distinguished.
        (
            preset == Preset::Auto,
            sns_strength,
            filter_strength,
            filter_sharpness,
            num_segments,
        )
            .hash(&mut hash);
        (target_size, float_bits(target_psnr), partition_limit).hash(&mut hash);
        sharp_yuv
            .map(|config| {
                (
                    config.max_iterations,
                    float_bits(config.convergence_threshold),
                    config.refine_y,
                )
            })
            .hash(&mut hash);
        (image
            .pixel_format()
            .layout()
            .order()
            .has_alpha_slot()
            .then_some((alpha_quality, alpha_effort.unwrap_or(method))))
        .hash(&mut hash);
        (
            smooth_segment_map && (num_segments > 1 || preset == Preset::Auto),
            cost_model as u8,
            multi_pass_stats && method == 4,
            segment_quant_overrides,
        )
            .hash(&mut hash);
        #[cfg(feature = "target-zensim")]
        inner
            .as_lossy()
            .and_then(|vp8| vp8.target_zensim)
            .map(|target| {
                (
                    float_bits(target.target),
                    target.max_overshoot.map(float_bits),
                    target.max_undershoot_ship.map(float_bits),
                    target.max_undershoot.map(float_bits),
                    target.max_passes,
                )
            })
            .hash(&mut hash);
    } else {
        (
            exact && image.pixel_format().layout().order().has_alpha_slot(),
            near_lossless,
        )
            .hash(&mut hash);
    }
    hash.finish()
}

fn float_bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

struct FingerprintHasher(u64);

impl Hasher for FingerprintHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}
