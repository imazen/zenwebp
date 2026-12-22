//! WebP's native controls and the zencodec operating-point transaction.

use alloc::{borrow::Cow, vec, vec::Vec};

use zencodec::ImageFormat;
use zencodec::encode::{
    ConflictPolicy, ConflictResolution, CustomCodecParams, CustomParamsError, DecodeComplexity,
    DecodeComplexityError, DecodeComplexityOption, Effort, EffortError, EffortStep, EffortSupport,
    EncodeParams, EncodeParamsError, EncoderConfig as _, Fidelity, FidelityTargetError,
    OperatingPoint, ResolutionAdjustment, ResolutionAxis, WorkBudget, custom_params_eq,
};
use zencodec::estimate::{ContentClass, ImageCharacteristics};

use super::WebpEncoderConfig;
use crate::{EncoderConfig, Preset};

#[cfg(feature = "__expert")]
use crate::{SharpYuvConfig, SharpYuvSetting};

/// Canonical bit representation for `f32` so [`WebpCustomParams`] keeps `Eq`.
#[inline]
const fn canon_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

/// `Eq`-preserving internal representation of `__expert` SharpYUV overrides.
#[cfg(feature = "__expert")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CustomSharpYuv {
    Off,
    On,
    CustomLibwebp,
    CustomNewton {
        max_iterations: u32,
        convergence_threshold_bits: u32,
        refine_y: bool,
    },
}

#[cfg(feature = "__expert")]
impl CustomSharpYuv {
    const fn from_setting(setting: SharpYuvSetting) -> Self {
        match setting {
            SharpYuvSetting::Off => Self::Off,
            SharpYuvSetting::On => Self::On,
            SharpYuvSetting::Custom(SharpYuvConfig::Libwebp) => Self::CustomLibwebp,
            SharpYuvSetting::Custom(SharpYuvConfig::Newton {
                max_iterations,
                convergence_threshold,
                refine_y,
            }) => Self::CustomNewton {
                max_iterations,
                convergence_threshold_bits: canon_f32_bits(convergence_threshold),
                refine_y,
            },
        }
    }

    const fn to_setting(self) -> SharpYuvSetting {
        match self {
            Self::Off => SharpYuvSetting::Off,
            Self::On => SharpYuvSetting::On,
            Self::CustomLibwebp => SharpYuvSetting::Custom(SharpYuvConfig::Libwebp),
            Self::CustomNewton {
                max_iterations,
                convergence_threshold_bits,
                refine_y,
            } => SharpYuvSetting::Custom(SharpYuvConfig::Newton {
                max_iterations,
                convergence_threshold: f32::from_bits(convergence_threshold_bits),
                refine_y,
            }),
        }
    }

    const fn as_bool(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// WebP-native overrides for [`EncodeParams`].
///
/// An unset field inherits the registered encoder config. `lossless` selects
/// VP8L vs VP8 directly (allowing VP8L `near_lossless < 100` from a lossy
/// template without conflicting with [`Fidelity::Lossless`]). Preset, SNS,
/// filter, segments, `target_psnr`, `alpha_effort`, and SharpYUV apply to VP8.
/// Near-lossless preprocessing and hidden RGB preservation (`exact`) apply to
/// VP8L. `method`, `native_quality`, and `target_size` apply to both.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WebpCustomParams {
    lossless: Option<bool>,
    method: Option<u8>,
    native_quality: Option<u8>,
    preset: Option<Preset>,
    sns_strength: Option<u8>,
    filter_strength: Option<u8>,
    filter_sharpness: Option<u8>,
    segments: Option<u8>,
    target_size: Option<u32>,
    target_psnr_bits: Option<u32>,
    alpha_effort: Option<u8>,
    #[cfg(feature = "__expert")]
    sharp_yuv: Option<CustomSharpYuv>,
    near_lossless: Option<u8>,
    exact: Option<bool>,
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

    custom_field!(
        lossless,
        with_lossless,
        bool,
        "Explicitly select VP8L lossless (`true`) or VP8 lossy (`false`) coding mode."
    );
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
    custom_field!(
        target_size,
        with_target_size,
        u32,
        "Set target output size in bytes (0 disables rate control)."
    );
    custom_field!(
        alpha_effort,
        with_alpha_effort,
        u8,
        "Set VP8 alpha compression effort (0–6)."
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

    /// Set VP8 target PSNR in dB (0.0 disables PSNR search).
    #[must_use]
    pub fn with_target_psnr(mut self, psnr: f32) -> Self {
        self.target_psnr_bits = Some(canon_f32_bits(psnr));
        self
    }

    /// Return the explicit `target_psnr` override.
    #[must_use]
    pub const fn target_psnr(&self) -> Option<f32> {
        match self.target_psnr_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }

    /// Enable or disable VP8 SharpYUV conversion (default SharpYUV parameters).
    #[cfg(feature = "__expert")]
    #[must_use]
    pub fn with_sharp_yuv(mut self, enable: bool) -> Self {
        self.sharp_yuv = Some(if enable {
            CustomSharpYuv::On
        } else {
            CustomSharpYuv::Off
        });
        self
    }

    /// Return the explicit boolean `sharp_yuv` override (`true` for both `On` and `Custom`).
    #[cfg(feature = "__expert")]
    #[must_use]
    pub const fn sharp_yuv(&self) -> Option<bool> {
        match self.sharp_yuv {
            Some(s) => Some(s.as_bool()),
            None => None,
        }
    }

    /// Set an explicit [`SharpYuvSetting`] (including custom `zenyuv::SharpYuvConfig`).
    #[cfg(feature = "__expert")]
    #[must_use]
    pub fn with_sharp_yuv_setting(mut self, setting: SharpYuvSetting) -> Self {
        self.sharp_yuv = Some(CustomSharpYuv::from_setting(setting));
        self
    }

    /// Return the explicit [`SharpYuvSetting`] override.
    #[cfg(feature = "__expert")]
    #[must_use]
    pub const fn sharp_yuv_setting(&self) -> Option<SharpYuvSetting> {
        match self.sharp_yuv {
            Some(s) => Some(s.to_setting()),
            None => None,
        }
    }
}

impl CustomCodecParams for WebpCustomParams {
    fn format(&self) -> ImageFormat {
        ImageFormat::WebP
    }

    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        custom_params_eq(self, other)
    }
}

/// Geometry-dependent effort request resolved once image dimensions (and
/// optional animation frame count) are known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DeferredEffort {
    Adaptive(f32),
    Work(WorkBudget),
}

const METHOD_RANGE: [i32; 2] = [0, 6];
const ARCHIVAL_LEVEL: f32 = 1.5;

// Single-core RGB8 decode cost estimates relative to baseline 4:2:0 JPEG (1.0).
// Measured 2026-12-10 via interleaved zenbench on zenwebp 0.5.0 vs zenjpeg
// baseline 4:2:0 across 5 CID22-512 photos and 5 gb82-sc graphics (q75, m4):
//   Photo:   VP8 normal 3.00x, Fast(f=0) 2.70x, Fastest(f=0,s=1) 2.74x, VP8L m4 4.65x (m0 4.71x)
//   Graphic: VP8 normal 1.93x, Fast(f=0) 1.75x, Fastest(f=0,s=1) 1.79x, VP8L m4 1.77x (m0 2.77x)
// VP8L m0 emits more raw literals and decodes slower than m4, so VP8L has a
// single decode-complexity tier. Discovery averages photo and graphic anchors.
const VP8L_DECODE: [DecodeComplexityOption; 1] =
    [DecodeComplexityOption::default_combined("VP8L").with_decode_cost(3.2)];
const VP8_DEFAULT: DecodeComplexityOption =
    DecodeComplexityOption::default_combined("VP8 default tools").with_decode_cost(2.5);
const VP8_FAST: DecodeComplexityOption =
    DecodeComplexityOption::new(DecodeComplexity::Fast, "VP8 without loop filter")
        .with_decode_cost(2.2);
const VP8_FASTEST: DecodeComplexityOption = DecodeComplexityOption::new(
    DecodeComplexity::Fastest,
    "VP8 without loop filter or segmentation",
)
.with_decode_cost(2.2);

// Deterministic cross-machine work units per megapixel for `Effort::Work`
// (1 unit ≈ 1 ms on `ComputeEnvironment::conservative()`). Calibrated
// 2026-12-10 from interleaved zenbench encode speeds across 5 CID22-512 photos
// (1.311 MP) scaled by ~1.5x to conservative single-core baseline, enforced
// strictly monotonic so a larger budget never picks a lower effort stop.
const VP8_WORK_UNITS_PER_MP: [u64; 7] = [36, 38, 42, 88, 96, 106, 230];
const VP8L_WORK_UNITS_PER_MP: [u64; 7] = [120, 510, 720, 800, 820, 2_790, 2_800];
const VP8L_ARCHIVAL_WORK_UNITS_PER_MP: u64 = 23_880;

/// Whether a stop costing `units_per_mp` fits inside `budget` for `total_pixels`.
///
/// Compares directly in exact `u128` arithmetic so `WorkBudget::PerMegapixel`
/// is truly resolution-independent (no integer-truncation penalty on small
/// images) and `WorkBudget::PerImage` never overflows.
#[inline]
fn fits_work_budget(budget: WorkBudget, total_pixels: u64, units_per_mp: u64) -> bool {
    match budget {
        WorkBudget::PerMegapixel(allowed_per_mp) => units_per_mp <= allowed_per_mp,
        WorkBudget::PerImage(allowed_units) => {
            let cost_scaled =
                u128::from(total_pixels.max(1)).saturating_mul(u128::from(units_per_mp));
            let budget_scaled = u128::from(allowed_units).saturating_mul(1_000_000);
            cost_scaled <= budget_scaled
        }
        _ => {
            // Future WorkBudget variant: fall back to zencodec's generic total-unit projection.
            false
        }
    }
}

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

/// Resolve a deferred (`Adaptive` or `Work`) effort request once image
/// geometry (and any declared animation frame count) is known.
///
/// Accounts for `image.frame_count()` (`width * height * frame_count`) so
/// `OperatingPoint` resolution and `AnimationFrameEncoder::begin(..., Some(n))`
/// match identically; undeclared streaming animations pass `frame_count = 1`.
pub(super) fn resolve_effort(
    mut inner: EncoderConfig,
    deferred: Option<DeferredEffort>,
    image: &ImageCharacteristics,
) -> (EncoderConfig, bool) {
    match deferred {
        None => {
            let archival = inner.is_lossless()
                && inner.get_method() == 6
                && inner.to_params().lossy_quality == 100;
            (inner, archival)
        }
        Some(DeferredEffort::Adaptive(base)) => {
            let level = Effort::adaptive_level_for_image(base, image);
            inner = inner.with_method(Effort::map_level_to_range(level, METHOD_RANGE) as u8);
            (inner, false)
        }
        Some(DeferredEffort::Work(budget)) => {
            let total_pixels = image
                .pixels()
                .saturating_mul(u64::from(image.frame_count().max(1)));
            let fits = |units_per_mp: u64| match budget {
                WorkBudget::PerMegapixel(_) | WorkBudget::PerImage(_) => {
                    fits_work_budget(budget, total_pixels, units_per_mp)
                }
                _ => {
                    let allowed = budget.budget_for_image(image);
                    fits_work_budget(WorkBudget::PerImage(allowed), total_pixels, units_per_mp)
                }
            };
            if inner.is_lossless() {
                if fits(VP8L_ARCHIVAL_WORK_UNITS_PER_MP) {
                    if let EncoderConfig::Lossless(vp8l) = &mut inner {
                        vp8l.method = 6;
                        vp8l.quality = 100.0;
                    }
                    return (inner, true);
                }
                let mut chosen = 0u8;
                for (method, &units_per_mp) in VP8L_WORK_UNITS_PER_MP.iter().enumerate() {
                    if fits(units_per_mp) {
                        chosen = method as u8;
                    }
                }
                (inner.with_method(chosen), false)
            } else {
                let mut chosen = 0u8;
                for (method, &units_per_mp) in VP8_WORK_UNITS_PER_MP.iter().enumerate() {
                    if fits(units_per_mp) {
                        chosen = method as u8;
                    }
                }
                (inner.with_method(chosen), false)
            }
        }
    }
}

impl WebpEncoderConfig {
    pub(super) fn deferred_effort(&self) -> Option<DeferredEffort> {
        match self.effort_request {
            Some(Effort::Adaptive(base)) => Some(DeferredEffort::Adaptive(base)),
            Some(Effort::Work(budget)) => Some(DeferredEffort::Work(budget)),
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
            .with_work_budget(true)
            .with_native_range(METHOD_RANGE)
    }

    pub(super) fn apply_effort(mut self, effort: Effort) -> Result<Self, EffortError> {
        effort.validate()?;
        let method = match effort {
            Effort::Fixed(level) if level <= 1.0 => Effort::map_level_to_range(level, METHOD_RANGE),
            Effort::Fixed(level) if self.inner.is_lossless() && level <= ARCHIVAL_LEVEL => 6,
            Effort::Adaptive(base) if base <= 1.0 => Effort::map_level_to_range(base, METHOD_RANGE),
            Effort::Work(_) => i32::from(self.inner.get_method()),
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
        resolve_effort(self.decode_config(), self.deferred_effort(), image).0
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

        if let Some(fidelity) = requested_fidelity {
            self = match self.clone().try_with_fidelity(fidelity) {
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
            };
        }

        if let Some(want_lossless) = custom.lossless
            && (requested_fidelity.is_none()
                || !merge_pin(
                    &mut custom.lossless,
                    self.inner.is_lossless(),
                    ResolutionAxis::Fidelity,
                    "lossless",
                    "fidelity and lossless custom override select different WebP modes",
                    policy,
                    &mut adjustments,
                )?)
        {
            self = self.with_lossless_mode(want_lossless);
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
        if params.prefer_streaming() == Some(true) {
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
            // A fixed method cannot satisfy a shape- or budget-deferred request.
            let expected = if self.deferred_effort().is_some() {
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
                None::<()>
            }
        };
        if let Some(psnr) = custom.target_psnr()
            && (!psnr.is_finite() || psnr < 0.0)
        {
            return Err(EncodeParamsError::InvalidValue {
                axis: ResolutionAxis::Custom,
                detail: "target_psnr must be finite and >= 0.0",
            });
        }
        if let Some(bytes) = custom.target_size {
            self.inner = self.inner.clone().with_target_size(bytes);
        }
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
                    (
                        custom.alpha_effort,
                        &mut vp8.alpha_effort,
                        0..=6,
                        "alpha_effort must be in 0..=6",
                    ),
                ] {
                    if let Some(value) = pin {
                        *field = Some(checked_value(value, range, policy, adjustments, detail)?);
                    }
                }
                if let Some(psnr) = custom.target_psnr() {
                    vp8.target_psnr = psnr;
                }
                #[cfg(feature = "__expert")]
                if let Some(sharp) = sharp_yuv {
                    vp8.sharp_yuv = match sharp.to_setting() {
                        SharpYuvSetting::Off => None,
                        SharpYuvSetting::On => Some(SharpYuvConfig::Libwebp),
                        SharpYuvSetting::Custom(cfg) => Some(cfg),
                    };
                }
            }
            EncoderConfig::Lossless(vp8l) => {
                if custom.preset.is_some()
                    || custom.sns_strength.is_some()
                    || custom.filter_strength.is_some()
                    || custom.filter_sharpness.is_some()
                    || custom.segments.is_some()
                    || custom.target_psnr().is_some()
                    || custom.alpha_effort.is_some()
                    || sharp_yuv.is_some()
                {
                    inapplicable(
                        policy,
                        adjustments,
                        "preset, SNS, loop filter, segments, target_psnr, alpha_effort and SharpYUV require VP8",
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
        let (mut inner, resolved_archival) =
            resolve_effort(self.decode_config(), self.deferred_effort(), image);
        let tier = self
            .decode_request
            .unwrap_or(DecodeComplexity::Unconstrained);
        let options = self.decode_options();
        let option = options.iter().find(|option| option.matches(tier));
        let requested_effort = requested
            .and_then(EncodeParams::effort)
            .or(self.effort_request);
        let method = i32::from(inner.get_method());
        let effective_effort = match self.effort_request {
            Some(Effort::Fixed(level)) if level > 1.0 => Effort::ARCHIVAL,
            Some(Effort::Work(_)) if resolved_archival => Effort::ARCHIVAL,
            Some(Effort::Fixed(_) | Effort::Adaptive(_) | Effort::Work(_)) => {
                Effort::Fixed(Effort::normalize_from_range(method, METHOD_RANGE))
            }
            _ => Effort::CodecSpecific(method),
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
            .with_resolved_fingerprint(crate::encoder::resolved_state::fingerprint(&inner))
            .with_effective_effort(effective_effort)
            .with_effective_native_effort(method)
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
        .with_lossless(!params.use_lossy)
        .with_method(params.method)
        .with_native_quality(params.lossy_quality);
    if params.target_size > 0 {
        custom.target_size = Some(params.target_size);
    }
    match inner {
        EncoderConfig::Lossy(vp8) => {
            custom.preset = vp8.preset;
            custom.sns_strength = vp8.sns_strength;
            custom.filter_strength = vp8.filter_strength;
            custom.filter_sharpness = vp8.filter_sharpness;
            custom.segments = vp8.segments;
            custom.alpha_effort = vp8.alpha_effort;
            if vp8.target_psnr > 0.0 {
                custom.target_psnr_bits = Some(canon_f32_bits(vp8.target_psnr));
            }
            #[cfg(feature = "__expert")]
            {
                custom.sharp_yuv = Some(match vp8.sharp_yuv {
                    None => CustomSharpYuv::Off,
                    Some(SharpYuvConfig::Libwebp) => CustomSharpYuv::On,
                    Some(config) => CustomSharpYuv::from_setting(SharpYuvSetting::Custom(config)),
                });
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

// Single-core RGB8 decode cost relative to baseline 4:2:0 JPEG (1.0).
// Measured 2026-12-10 via interleaved zenbench on zenwebp 0.5.0 vs zenjpeg
// baseline 4:2:0 across 5 CID22-512 photos and 5 gb82-sc graphics (q75 m4).
fn decode_cost(params: &crate::encoder::EncoderParams, class: Option<ContentClass>) -> f32 {
    let (normal, fast, fastest, lossless) = match class {
        Some(ContentClass::Photo) => (3.0, 2.7, 2.7, 4.6),
        Some(ContentClass::Graphic | ContentClass::Text) => (1.9, 1.7, 1.8, 1.8),
        _ => (2.5, 2.2, 2.2, 3.2),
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

// Relative file-size multiplier anchored at 1.0 = method 4 default tools in
// the active coding mode (VP8 m4 default or VP8L m4 q75).
// Measured 2026-12-10 across 15 CID22-512 photos and 10 gb82-sc graphics
// (q50/75/90 for VP8, q75 + archival m6 q100 for VP8L).
fn relative_file_size(
    params: &crate::encoder::EncoderParams,
    class: Option<ContentClass>,
) -> Option<f32> {
    let m = usize::from(params.method.min(6));
    if !params.use_lossy {
        if params.near_lossless != 100 || params.exact || params.target_size != 0 {
            return None;
        }
        if params.method == 6 && params.lossy_quality == 100 {
            return Some(match class {
                Some(ContentClass::Photo) => 0.975,
                Some(ContentClass::Graphic | ContentClass::Text) => 0.935,
                _ => 0.96,
            });
        }
        if params.lossy_quality != 75 {
            return None;
        }
        const VP8L_PHOTO: [f32; 7] = [1.12, 1.04, 1.02, 1.00, 1.00, 0.99, 0.99];
        const VP8L_GRAPHIC: [f32; 7] = [1.12, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00];
        const VP8L_MIXED: [f32; 7] = [1.12, 1.03, 1.01, 1.00, 1.00, 0.99, 0.99];
        return Some(match class {
            Some(ContentClass::Photo) => VP8L_PHOTO[m],
            Some(ContentClass::Graphic | ContentClass::Text) => VP8L_GRAPHIC[m],
            _ => VP8L_MIXED[m],
        });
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
    {
        return None;
    }
    const VP8_PHOTO: [f32; 7] = [1.15, 1.15, 1.04, 1.00, 1.00, 0.98, 0.96];
    const VP8_GRAPHIC: [f32; 7] = [1.14, 1.14, 1.04, 1.00, 1.00, 0.98, 0.97];
    const VP8_MIXED: [f32; 7] = [1.15, 1.15, 1.04, 1.00, 1.00, 0.98, 0.965];
    let method_mult = match class {
        Some(ContentClass::Photo) => VP8_PHOTO[m],
        Some(ContentClass::Graphic | ContentClass::Text) => VP8_GRAPHIC[m],
        _ => VP8_MIXED[m],
    };
    let tool_mult = match (params.filter_strength, params.num_segments) {
        (60 | 0, 4) => 1.0,
        (0, 1) => match class {
            Some(ContentClass::Photo) => 1.03,
            Some(ContentClass::Graphic | ContentClass::Text) => 1.07,
            _ => 1.05,
        },
        _ => return None,
    };
    Some(method_mult * tool_mult)
}
