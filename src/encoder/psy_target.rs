//! Pluggable perceptual quality targeting via [`zenpsy_api`].
//!
//! Drives closed-loop WebP encoding against any full-reference quality metric
//! implementing [`zenpsy_api::Metric`] (one-shot), [`zenpsy_api::PrepareReference`]
//! (precomputed reference cache), or [`zenpsy_api::PreparedReference`] (caller-owned
//! reference cache) — including type-erased [`zenpsy_api::DynMetric`] wrappers.
//!
//! - **Lossy VP8:** hoists RGB→YUV (including SharpYUV), transparent-area cleanup,
//!   DCT + k-means segment analysis, and optional `ALPH` compression ONCE via
//!   [`PreparedLossyFrame`](super::vp8::PreparedLossyFrame), decodes each trial
//!   into a single reused buffer, and runs [`BracketedSearch`](super::search::BracketedSearch)
//!   over signed quality margin for both [`Direction::Higher`] and [`Direction::Lower`]
//!   metrics.
//! - **Lossless VP8L:** binary-searches the 6 discrete `near_lossless` bands
//!   (`[0, 20, 40, 60, 80, 100]`, at most 3 evaluations) to find the smallest
//!   band meeting the target score and optional byte cap.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zenpixels::{PixelView, formats};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricResult,
    PrepareReference, PreparedReference, WarmReference,
};

use super::api::{
    EncodeError, EncodeProgress, EncodeResult, EncodeStats, EncoderParams, PixelLayout,
    alloc_failed_error, alpha_is_opaque, encode_alpha_lossless, write_webp_container,
};
use super::search::{BracketedSearch, ScaledProgress, vp8l_near_lossless_bands};
use super::spatial_rdo::{SpatialMbPlan, refine_spatial_plan_from_map};
use super::vp8::PreparedLossyFrame;
use crate::decoder::{DecodeConfig, DecodeError, DecodeRequest, Limits};

/// Configuration for closed-loop perceptual targeting with any [`zenpsy_api::Metric`].
///
/// Works with both lossy VP8 (continuous quality search) and lossless VP8L
/// (6-band `near_lossless` binary search). Quality direction
/// ([`Direction::Higher`] vs [`Direction::Lower`]) is read automatically from
/// the metric's [`zenpsy_api::ScoreSpec`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PsyTarget {
    target_score: f64,
    score_key: Option<Cow<'static, str>>,
    tolerance: Option<f64>,
    min_quality: f32,
    max_quality: f32,
    max_passes: u8,
    max_bytes: Option<u32>,
    strict: bool,
    coarse_warm_start: bool,
    spatial_rdo: bool,
    spatial_rdo_strength: f32,
    map_key: Option<Cow<'static, str>>,
}

impl PsyTarget {
    /// Create a perceptual target in the metric's native score units.
    ///
    /// For example:
    /// - SSIMULACRA2 / zensim (`Direction::Higher`): `PsyTarget::new(85.0)`
    /// - Butteraugli (`Direction::Lower`): `PsyTarget::new(1.5)`
    /// - PSNR (`Direction::Higher`): `PsyTarget::new(40.0)`
    #[must_use]
    pub const fn new(target_score: f64) -> Self {
        Self {
            target_score,
            score_key: None,
            tolerance: None,
            min_quality: 1.0,
            max_quality: 100.0,
            max_passes: 7,
            max_bytes: None,
            strict: false,
            coarse_warm_start: false,
            spatial_rdo: false,
            spatial_rdo_strength: 0.5,
            map_key: None,
        }
    }

    /// Target score in the metric's native units.
    #[must_use]
    pub const fn target_score(&self) -> f64 {
        self.target_score
    }

    /// Select a named scalar score from a multi-score [`Evaluation`] instead of
    /// [`Evaluation::primary_score`].
    #[must_use]
    pub fn with_score_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.score_key = Some(key.into());
        self
    }

    /// Configured named score key, or `None` for the metric's primary score.
    #[must_use]
    pub fn score_key(&self) -> Option<&str> {
        self.score_key.as_deref()
    }

    /// Set the convergence tolerance on the better-than-target side, in native units.
    ///
    /// A trial is accepted immediately when it meets `target_score` within
    /// `tolerance` (avoiding further passes once overshoot is small). When unset,
    /// a sensible scale-aware tolerance is chosen automatically from the metric's
    /// scale.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance.max(0.0));
        self
    }

    /// Explicit convergence tolerance, if configured.
    #[must_use]
    pub const fn tolerance(&self) -> Option<f64> {
        self.tolerance
    }

    /// Set the VP8 quality search bounds (`1.0..=100.0`). Default: `1.0..=100.0`.
    #[must_use]
    pub fn with_quality_range(mut self, min_quality: f32, max_quality: f32) -> Self {
        let lo = min_quality.clamp(1.0, 100.0);
        let hi = max_quality.clamp(1.0, 100.0);
        if lo <= hi {
            self.min_quality = lo;
            self.max_quality = hi;
        } else {
            self.min_quality = hi;
            self.max_quality = lo;
        }
        self
    }

    /// Minimum VP8 quality considered by the search.
    #[must_use]
    pub const fn min_quality(&self) -> f32 {
        self.min_quality
    }

    /// Maximum VP8 quality considered by the search.
    #[must_use]
    pub const fn max_quality(&self) -> f32 {
        self.max_quality
    }

    /// Maximum number of search passes (`1..=16`). Default: `7`.
    #[must_use]
    pub fn with_max_passes(mut self, max_passes: u8) -> Self {
        self.max_passes = max_passes.clamp(1, 16);
        self
    }

    /// Maximum number of search passes.
    #[must_use]
    pub const fn max_passes(&self) -> u8 {
        self.max_passes
    }

    /// Cap the final WebP byte size.
    ///
    /// Trials exceeding `max_bytes` are rejected before decoding or scoring, and
    /// the search moves to lower quality / stronger near-lossless quantization.
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: u32) -> Self {
        self.max_bytes = Some(max_bytes);
        self
    }

    /// Optional final WebP byte size ceiling.
    #[must_use]
    pub const fn max_bytes(&self) -> Option<u32> {
        self.max_bytes
    }

    /// When `true`, return [`EncodeError::Metric`] if no trial meets `target_score`
    /// within the quality range / byte cap. Default: `false` (returns the closest
    /// achievable encode with [`PsyEncodeResult::target_met`] set to `false`).
    #[must_use]
    pub const fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Whether failing to reach `target_score` returns an error.
    #[must_use]
    pub const fn strict(&self) -> bool {
        self.strict
    }

    /// Enable fast `method = 2` coarse warm-start passes on slow VP8 methods
    /// (`method >= 4`).
    ///
    /// Defaults to `false` to minimize expensive metric evaluations; enable when
    /// pairing a very fast metric with `method = 5` or `6` on large images.
    #[must_use]
    pub const fn with_coarse_warm_start(mut self, enabled: bool) -> Self {
        self.coarse_warm_start = enabled;
        self
    }

    /// Whether `method = 2` coarse warm-start is enabled for slow VP8 methods.
    #[must_use]
    pub const fn coarse_warm_start(&self) -> bool {
        self.coarse_warm_start
    }

    /// Enable closed-loop spatial RDO refinement using the metric's per-pixel
    /// error [`zenpsy_api::MapView`] (opt-in, default `false`).
    ///
    /// When enabled on lossy VP8, after quality search converges, requests the
    /// metric's native error map (or [`Self::with_map_key`]), optionally weights
    /// it with [`EncodeRequest::with_spatial_cues`](super::api::EncodeRequest::with_spatial_cues),
    /// and runs one refinement pass modulating per-macroblock `lambda` and VP8's
    /// 4 quantization segments. Keeps the refined bitstream only when it improves
    /// on the baseline winner.
    ///
    /// Score-only metrics that refuse diagnostic maps fall back cleanly with
    /// [`PsyEncodeResult::spatial_rdo_applied`] set to `false` unless an explicit
    /// [`Self::with_map_key`] was requested.
    #[must_use]
    pub const fn with_spatial_rdo(mut self, enabled: bool) -> Self {
        self.spatial_rdo = enabled;
        self
    }

    /// Whether closed-loop `MapView` spatial RDO refinement is enabled.
    #[must_use]
    pub const fn spatial_rdo(&self) -> bool {
        self.spatial_rdo
    }

    /// Set the spatial RDO modulation strength (`0.0..=1.0`, default `0.5`).
    #[must_use]
    pub fn with_spatial_rdo_strength(mut self, strength: f32) -> Self {
        self.spatial_rdo_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self
    }

    /// Configured spatial RDO strength (`0.0..=1.0`).
    #[must_use]
    pub const fn spatial_rdo_strength(&self) -> f32 {
        self.spatial_rdo_strength
    }

    /// Select a named error [`zenpsy_api::MapView`] key for [`Self::with_spatial_rdo`]
    /// instead of the metric's primary native map.
    #[must_use]
    pub fn with_map_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.map_key = Some(key.into());
        self
    }

    /// Configured named error map key, or `None` for the metric's primary map.
    #[must_use]
    pub fn map_key(&self) -> Option<&str> {
        self.map_key.as_deref()
    }
}

/// Output of closed-loop perceptual targeting.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PsyEncodeResult {
    webp: Vec<u8>,
    score: f64,
    score_key: Cow<'static, str>,
    direction: Direction,
    quality: f32,
    near_lossless: Option<u8>,
    passes: u8,
    target_met: bool,
    spatial_rdo_applied: bool,
    stats: EncodeStats,
}

impl PsyEncodeResult {
    /// Encoded WebP bitstream bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.webp
    }

    /// Consume the result and return the encoded WebP bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.webp
    }

    /// Achieved metric score in the metric's native units.
    #[must_use]
    pub const fn score(&self) -> f64 {
        self.score
    }

    /// Score descriptor key reported by the metric.
    #[must_use]
    pub fn score_key(&self) -> &str {
        &self.score_key
    }

    /// Quality direction of the targeted score.
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.direction
    }

    /// Selected VP8 quality (`1.0..=100.0`), or `100.0` for lossless VP8L.
    #[must_use]
    pub const fn quality(&self) -> f32 {
        self.quality
    }

    /// Selected VP8L `near_lossless` band (`0..=100`), or `None` for lossy VP8.
    #[must_use]
    pub const fn near_lossless(&self) -> Option<u8> {
        self.near_lossless
    }

    /// Total encode passes executed during the search.
    #[must_use]
    pub const fn passes(&self) -> u8 {
        self.passes
    }

    /// Whether the returned bitstream satisfies the requested target score
    /// (and `max_bytes`, if set).
    #[must_use]
    pub const fn target_met(&self) -> bool {
        self.target_met
    }

    /// Whether closed-loop [`zenpsy_api::MapView`] spatial RDO refinement ran
    /// and produced the returned bitstream.
    #[must_use]
    pub const fn spatial_rdo_applied(&self) -> bool {
        self.spatial_rdo_applied
    }

    /// Encoder statistics for the selected bitstream.
    #[must_use]
    pub const fn stats(&self) -> &EncodeStats {
        &self.stats
    }
}

/// Inputs extracted from [`EncodeRequest`](super::api::EncodeRequest) for
/// perceptual targeting.
pub(crate) struct PsyEncodeInput<'a> {
    pub(crate) pixels: &'a [u8],
    pub(crate) color: PixelLayout,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride_bytes: usize,
    pub(crate) force_opaque: bool,
    pub(crate) params: EncoderParams,
    pub(crate) icc_profile: &'a [u8],
    pub(crate) exif_metadata: &'a [u8],
    pub(crate) xmp_metadata: &'a [u8],
    pub(crate) spatial_cues: Option<&'a zenpsy_api::cues::PrecomputedCues>,
    pub(crate) spatial_cue_strength: f32,
}

struct MeasuredScore {
    value: f64,
    key: Cow<'static, str>,
    direction: Direction,
    spatial_plan: Option<SpatialMbPlan>,
}

/// Parameters for extracting a [`SpatialMbPlan`] from a metric's [`zenpsy_api::MapView`].
#[derive(Clone, Copy)]
struct SpatialMapRequest<'a> {
    map_key: Option<&'a str>,
    cues: Option<&'a zenpsy_api::cues::PrecomputedCues>,
    cue_strength: f32,
    width: u32,
    height: u32,
    num_segments: usize,
    rdo_strength: f32,
}

struct MetricScaleHint {
    tolerance: f64,
    initial_step_scale: f64,
    initial_q: Option<f32>,
}

struct TrialCandidate {
    webp: Vec<u8>,
    score: f64,
    score_key: Cow<'static, str>,
    direction: Direction,
    margin: f64,
    quality: f32,
    near_lossless: Option<u8>,
    stats: EncodeStats,
    under_byte_cap: bool,
    spatial_rdo_applied: bool,
}

/// Map a `zenpsy-api` error into `At<EncodeError>`, preserving cancellation
/// (`ErrorKind::Stopped` → `EncodeError::Cancelled`) and location traces.
#[track_caller]
fn map_metric_error(err: At<MetricError>) -> At<EncodeError> {
    err.map_error(|e| match e.kind() {
        ErrorKind::Stopped(reason) => EncodeError::Cancelled(reason),
        _ => EncodeError::Metric(format!("{e}")),
    })
    .at()
}

/// Map an internal decode error during closed-loop evaluation.
#[track_caller]
fn map_decode_error(err: At<DecodeError>) -> At<EncodeError> {
    err.map_error(|e| match e {
        DecodeError::Cancelled(reason) => EncodeError::Cancelled(reason),
        other => EncodeError::Metric(format!("internal decode failed during targeting: {other}")),
    })
    .at()
}

/// Reference pixels backing a [`FrameView`] for scoring: zero-copy when the
/// input is already `Rgb8` or non-opaque `Rgba8`, converted once otherwise.
enum ReferencePixels<'a> {
    Borrowed {
        data: &'a [u8],
        stride_bytes: usize,
        has_alpha: bool,
    },
    Owned {
        data: Vec<u8>,
        stride_bytes: usize,
        has_alpha: bool,
    },
}

impl<'a> ReferencePixels<'a> {
    fn prepare(input: &PsyEncodeInput<'a>) -> EncodeResult<Self> {
        let w = input.width as usize;
        let h = input.height as usize;
        let has_alpha = input.color.has_alpha() && !input.force_opaque;

        match input.color {
            PixelLayout::Rgb8 => Ok(Self::Borrowed {
                data: input.pixels,
                stride_bytes: input.stride_bytes,
                has_alpha: false,
            }),
            PixelLayout::Rgba8 if !input.force_opaque => Ok(Self::Borrowed {
                data: input.pixels,
                stride_bytes: input.stride_bytes,
                has_alpha: true,
            }),
            _ => {
                let dst_bpp = if has_alpha { 4usize } else { 3usize };
                let dst_stride = w * dst_bpp;
                let mut out = crate::decoder::alloc_util::alloc_zeroed(
                    input.params.alloc_pref,
                    false,
                    dst_stride * h,
                )
                .map_err(alloc_failed_error)?;
                let src_bpp = input.color.bytes_per_pixel();
                for y in 0..h {
                    let src_row =
                        &input.pixels[y * input.stride_bytes..y * input.stride_bytes + w * src_bpp];
                    let dst_row = &mut out[y * dst_stride..(y + 1) * dst_stride];
                    match input.color {
                        PixelLayout::Rgba8 => {
                            // force_opaque == true: strip alpha
                            for x in 0..w {
                                dst_row[x * 3] = src_row[x * 4];
                                dst_row[x * 3 + 1] = src_row[x * 4 + 1];
                                dst_row[x * 3 + 2] = src_row[x * 4 + 2];
                            }
                        }
                        PixelLayout::Bgr8 => {
                            for x in 0..w {
                                dst_row[x * 3] = src_row[x * 3 + 2];
                                dst_row[x * 3 + 1] = src_row[x * 3 + 1];
                                dst_row[x * 3 + 2] = src_row[x * 3];
                            }
                        }
                        PixelLayout::Bgra8 => {
                            for x in 0..w {
                                dst_row[x * dst_bpp] = src_row[x * 4 + 2];
                                dst_row[x * dst_bpp + 1] = src_row[x * 4 + 1];
                                dst_row[x * dst_bpp + 2] = src_row[x * 4];
                                if has_alpha {
                                    dst_row[x * 4 + 3] = src_row[x * 4 + 3];
                                }
                            }
                        }
                        PixelLayout::Argb8 => {
                            for x in 0..w {
                                dst_row[x * dst_bpp] = src_row[x * 4 + 1];
                                dst_row[x * dst_bpp + 1] = src_row[x * 4 + 2];
                                dst_row[x * dst_bpp + 2] = src_row[x * 4 + 3];
                                if has_alpha {
                                    dst_row[x * 4 + 3] = src_row[x * 4];
                                }
                            }
                        }
                        PixelLayout::L8 => {
                            for x in 0..w {
                                let g = src_row[x];
                                dst_row[x * 3] = g;
                                dst_row[x * 3 + 1] = g;
                                dst_row[x * 3 + 2] = g;
                            }
                        }
                        PixelLayout::La8 => {
                            for x in 0..w {
                                let g = src_row[x * 2];
                                dst_row[x * dst_bpp] = g;
                                dst_row[x * dst_bpp + 1] = g;
                                dst_row[x * dst_bpp + 2] = g;
                                if has_alpha {
                                    dst_row[x * 4 + 3] = src_row[x * 2 + 1];
                                }
                            }
                        }
                        PixelLayout::Rgb8 | PixelLayout::Yuv420 => {
                            return Err(at!(EncodeError::UnsupportedOperation(
                                zencodec::UnsupportedOperation::PixelFormat,
                            )));
                        }
                    }
                }
                Ok(Self::Owned {
                    data: out,
                    stride_bytes: dst_stride,
                    has_alpha,
                })
            }
        }
    }

    fn has_alpha(&self) -> bool {
        match self {
            Self::Borrowed { has_alpha, .. } | Self::Owned { has_alpha, .. } => *has_alpha,
        }
    }

    fn frame_view(&self, width: u32, height: u32) -> EncodeResult<FrameView<'_>> {
        let (data, stride, has_alpha) = match self {
            Self::Borrowed {
                data,
                stride_bytes,
                has_alpha,
            } => (*data, *stride_bytes, *has_alpha),
            Self::Owned {
                data,
                stride_bytes,
                has_alpha,
            } => (data.as_slice(), *stride_bytes, *has_alpha),
        };
        let format = if has_alpha {
            &formats::RGBA8_SRGB
        } else {
            &formats::RGB8_SRGB
        };
        let view = PixelView::new(data, width, height, stride, format)
            .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
        Ok(FrameView::from(view))
    }
}

/// Extract the requested (or primary) score from a validated [`Evaluation`].
fn extract_score(
    eval: &impl Evaluation,
    requested_key: Option<&str>,
) -> EncodeResult<MeasuredScore> {
    let score = match requested_key {
        Some(key) => eval.score(key).ok_or_else(|| {
            at!(EncodeError::Metric(format!(
                "metric did not emit requested score key `{key}`"
            )))
        })?,
        None => eval
            .primary_score()
            .ok_or_else(|| at!(EncodeError::Metric("metric emitted no scores".into())))?,
    };
    let direction = score.spec.direction();
    if !matches!(direction, Direction::Higher | Direction::Lower) {
        return Err(at!(EncodeError::Metric(format!(
            "score `{}` has non-ordered direction ({direction:?}) and cannot be targeted",
            score.spec.key()
        ))));
    }
    Ok(MeasuredScore {
        value: score.value,
        key: Cow::Owned(score.spec.key().into()),
        direction,
        spatial_plan: None,
    })
}

/// Extract a [`SpatialMbPlan`] from an evaluation's requested (or primary) `MapView`.
fn extract_spatial_plan_from_map(
    map: Option<zenpsy_api::MapView<'_>>,
    req: SpatialMapRequest<'_>,
) -> EncodeResult<Option<SpatialMbPlan>> {
    let Some(map_view) = map else {
        if let Some(key) = req.map_key {
            return Err(at!(EncodeError::Metric(format!(
                "metric did not emit requested error map key `{key}`"
            ))));
        }
        return Ok(None);
    };
    let plan = refine_spatial_plan_from_map(
        &map_view,
        req.cues,
        req.cue_strength,
        req.width,
        req.height,
        req.num_segments,
        req.rdo_strength,
    )?;
    Ok(plan.is_active().then_some(plan))
}

/// Compute signed quality margin (`>= 0.0` means target met; monotonically
/// increasing with encoder quality).
#[inline]
fn signed_margin(score: f64, target: f64, direction: Direction) -> f64 {
    match direction {
        Direction::Higher => {
            if score == f64::INFINITY {
                1e6
            } else {
                score - target
            }
        }
        Direction::Lower => {
            if score == f64::INFINITY {
                -1e6
            } else {
                target - score
            }
        }
        _ => f64::NAN,
    }
}

/// Infer sensible tolerance, initial step scale, and VP8 starting quality from
/// optional metric family / score-key metadata. Any unknown metric falls back to
/// scale-invariant defaults and learns its true slope after pass 2.
fn infer_scale_hint(
    target: &PsyTarget,
    metric_family: Option<&str>,
    key_hint: Option<&str>,
) -> MetricScaleHint {
    let mut is_ssim2 = false;
    let mut is_zensim = false;
    let mut is_vmaf = false;
    let mut is_psnr = false;
    let mut is_butteraugli = false;
    let mut is_dssim = false;

    for raw in [metric_family, key_hint, target.score_key()]
        .into_iter()
        .flatten()
    {
        if contains_ascii_ci(raw, "ssimulacra2") || contains_ascii_ci(raw, "ssim2") {
            is_ssim2 = true;
        } else if contains_ascii_ci(raw, "zensim") {
            is_zensim = true;
        } else if contains_ascii_ci(raw, "vmaf") {
            is_vmaf = true;
        } else if contains_ascii_ci(raw, "psnr") {
            is_psnr = true;
        } else if contains_ascii_ci(raw, "butteraugli") {
            is_butteraugli = true;
        } else if contains_ascii_ci(raw, "dssim") || contains_ascii_ci(raw, "lpips") {
            is_dssim = true;
        }
    }

    let t = target.target_score;
    let (default_tol, step_scale, initial_q) = if is_ssim2 {
        (1.0, 2.0, Some((t * 1.15 - 15.0) as f32))
    } else if is_zensim {
        (1.0, 2.0, Some((t * 1.10 - 10.0) as f32))
    } else if is_vmaf {
        (1.0, 2.0, Some((t * 1.05 - 8.0) as f32))
    } else if is_psnr {
        (0.2, 4.0, None)
    } else if is_butteraugli {
        (0.05, 18.0, Some((104.0 - t * 14.0) as f32))
    } else if is_dssim {
        (0.002, 100.0, None)
    } else {
        let tol = (t.abs() * 0.01).clamp(1e-4, 0.5);
        let scale = (15.0 / t.abs().max(1.0)).clamp(0.5, 100.0);
        (tol, scale, None)
    };

    MetricScaleHint {
        tolerance: target.tolerance.unwrap_or(default_tol),
        initial_step_scale: step_scale,
        initial_q: initial_q.map(|q| q.clamp(target.min_quality, target.max_quality)),
    }
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len())
        .any(|w| w.iter().zip(n).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}

/// Decode a candidate WebP bitstream into `decode_buf` (reused across all trials)
/// and score it via `score_fn`, optionally extracting a [`SpatialMbPlan`] from the
/// metric's error map.
#[allow(clippy::too_many_arguments)]
fn decode_and_score<F>(
    webp: &[u8],
    width: u32,
    height: u32,
    has_alpha: bool,
    decode_buf: &mut [u8],
    stop: &dyn enough::Stop,
    spatial_req: Option<SpatialMapRequest<'_>>,
    score_fn: &mut F,
) -> EncodeResult<MeasuredScore>
where
    F: FnMut(
        &FrameView<'_>,
        EvalOpts<'_>,
        Option<SpatialMapRequest<'_>>,
    ) -> EncodeResult<MeasuredScore>,
{
    let dec_cfg = DecodeConfig::default().limits(Limits::none());
    let req = DecodeRequest::new(&dec_cfg, webp).stop(stop);
    if has_alpha {
        req.decode_rgba_into(decode_buf).map_err(map_decode_error)?;
    } else {
        req.decode_rgb_into(decode_buf).map_err(map_decode_error)?;
    }

    let format = if has_alpha {
        &formats::RGBA8_SRGB
    } else {
        &formats::RGB8_SRGB
    };
    let view = PixelView::from_bytes(decode_buf, width, height, format)
        .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
    let candidate = FrameView::from(view);

    // Wrap `stop` in `StopOnly` so metric evaluation checks cancellation on every
    // `opts.checkpoint()` without creating nested `how_far::Stages` completions on
    // our caller's outer `Pulse`.
    let stop_pulse = how_far::StopOnly::borrowed(stop);
    let base_opts = EvalOpts::new().with_pulse(&stop_pulse);
    match spatial_req {
        Some(sreq) => match sreq.map_key {
            Some(key) => score_fn(&candidate, base_opts.with_map(key), Some(sreq)),
            None => score_fn(&candidate, base_opts.with_native_map(), Some(sreq)),
        },
        None => score_fn(&candidate, base_opts, None),
    }
}

/// Update `best_meeting` (smallest file meeting target & byte cap) and
/// `best_fallback` (best achievable quality under byte cap, or smallest file if
/// all trials exceed `max_bytes`).
fn record_candidate(
    best_meeting: &mut Option<TrialCandidate>,
    best_fallback: &mut Option<TrialCandidate>,
    cand: TrialCandidate,
) {
    if cand.under_byte_cap && cand.margin >= 0.0 {
        let replace = match best_meeting {
            None => true,
            Some(prev) => {
                cand.webp.len() < prev.webp.len()
                    || (cand.webp.len() == prev.webp.len() && cand.margin > prev.margin)
            }
        };
        if replace {
            *best_meeting = Some(cand);
        }
        return;
    }

    let replace = match best_fallback {
        None => true,
        Some(prev) => match (cand.under_byte_cap, prev.under_byte_cap) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => cand.margin > prev.margin,
            (false, false) => cand.webp.len() < prev.webp.len(),
        },
    };
    if replace {
        *best_fallback = Some(cand);
    }
}

fn finalize_result(
    best_meeting: Option<TrialCandidate>,
    best_fallback: Option<TrialCandidate>,
    target: &PsyTarget,
    passes: u8,
) -> EncodeResult<PsyEncodeResult> {
    if let Some(winner) = best_meeting {
        return Ok(PsyEncodeResult {
            webp: winner.webp,
            score: winner.score,
            score_key: winner.score_key,
            direction: winner.direction,
            quality: winner.quality,
            near_lossless: winner.near_lossless,
            passes,
            target_met: true,
            spatial_rdo_applied: winner.spatial_rdo_applied,
            stats: winner.stats,
        });
    }

    let fallback = best_fallback.ok_or_else(|| {
        at!(EncodeError::Metric(
            "perceptual targeting produced no candidate".into()
        ))
    })?;

    if target.strict {
        return Err(at!(EncodeError::Metric(format!(
            "target score {} ({}) unreachable within constraints; best achieved {} ({} bytes)",
            target.target_score,
            fallback.score_key,
            fallback.score,
            fallback.webp.len()
        ))));
    }

    Ok(PsyEncodeResult {
        webp: fallback.webp,
        score: fallback.score,
        score_key: fallback.score_key,
        direction: fallback.direction,
        quality: fallback.quality,
        near_lossless: fallback.near_lossless,
        passes,
        target_met: false,
        spatial_rdo_applied: fallback.spatial_rdo_applied,
        stats: fallback.stats,
    })
}

/// Core shared perceptual-targeting driver for both VP8 lossy and VP8L lossless.
#[allow(clippy::too_many_arguments)]
fn run_psy_search<F>(
    input: &PsyEncodeInput<'_>,
    target: &PsyTarget,
    ref_has_alpha: bool,
    hint: MetricScaleHint,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
    mut score_fn: F,
) -> EncodeResult<PsyEncodeResult>
where
    F: FnMut(
        &FrameView<'_>,
        EvalOpts<'_>,
        Option<SpatialMapRequest<'_>>,
    ) -> EncodeResult<MeasuredScore>,
{
    if !target.target_score.is_finite() {
        return Err(at!(EncodeError::Metric(
            "PsyTarget target_score must be finite".into()
        )));
    }
    stop.check().map_err(|e| at!(EncodeError::from(e)))?;

    let bpp = if ref_has_alpha { 4usize } else { 3usize };
    let decode_len = (input.width as usize)
        .checked_mul(input.height as usize)
        .and_then(|px| px.checked_mul(bpp))
        .ok_or_else(|| at!(EncodeError::InvalidDimensions))?;
    let mut decode_buf =
        crate::decoder::alloc_util::alloc_zeroed(input.params.alloc_pref, false, decode_len)
            .map_err(alloc_failed_error)?;

    if input.params.use_lossy {
        run_vp8_psy_search(
            input,
            target,
            ref_has_alpha,
            hint,
            &mut decode_buf,
            stop,
            progress,
            &mut score_fn,
        )
    } else {
        run_vp8l_psy_search(
            input,
            target,
            ref_has_alpha,
            &mut decode_buf,
            stop,
            progress,
            &mut score_fn,
        )
    }
}

/// VP8 lossy perceptual targeting with hoisted YUV/analysis/ALPH reuse.
#[allow(clippy::too_many_arguments)]
fn run_vp8_psy_search<F>(
    input: &PsyEncodeInput<'_>,
    target: &PsyTarget,
    ref_has_alpha: bool,
    hint: MetricScaleHint,
    decode_buf: &mut [u8],
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
    score_fn: &mut F,
) -> EncodeResult<PsyEncodeResult>
where
    F: FnMut(
        &FrameView<'_>,
        EvalOpts<'_>,
        Option<SpatialMapRequest<'_>>,
    ) -> EncodeResult<MeasuredScore>,
{
    // Pre-encode the lossless ALPH chunk ONCE if the image actually carries
    // non-opaque alpha, then reuse it across every trial container wrap.
    let lossy_with_alpha = input.color.has_alpha()
        && !input.force_opaque
        && !alpha_is_opaque(
            input.pixels,
            input.width,
            input.height,
            input.stride_bytes,
            input.color,
        );
    let pre_encoded_alpha = if lossy_with_alpha {
        let mut alpha_chunk = Vec::new();
        encode_alpha_lossless(
            &mut alpha_chunk,
            input.pixels,
            input.width,
            input.height,
            input.stride_bytes,
            input.color,
            input.params.alpha_quality,
            input.params.method,
            input.params.cost_model,
            input.params.alloc_pref,
            stop,
        )
        .at_named("encode ALPH payload")?;
        Some(alpha_chunk)
    } else {
        None
    };

    // Hoist RGB→YUV (incl. SharpYUV), transparent cleanup, and DCT+k-means
    // segmentation ONCE across all trials.
    let mut prepared = PreparedLossyFrame::from_pixels(
        input.pixels,
        input.color,
        input.width,
        input.height,
        input.stride_bytes,
        input.force_opaque,
        &input.params,
        stop,
    )?;

    let min_q = target.min_quality;
    let max_q = target.max_quality;
    let final_method = input.params.method.min(6);
    let mut start_q = hint
        .initial_q
        .unwrap_or_else(|| f32::from(input.params.lossy_quality))
        .clamp(min_q, max_q);

    let mut total_passes = 0u8;
    let est_passes = usize::from(target.max_passes.max(1));

    // Optional m2 coarse warm-start (opt-in; skips metric evaluations by default).
    if target.coarse_warm_start && final_method >= 4 && target.max_passes >= 5 {
        let coarse_budget = 2u8;
        let mut coarse = BracketedSearch::new(
            min_q,
            max_q,
            1.0,
            0.0,
            0.0,
            hint.tolerance * 2.0,
            coarse_budget,
            hint.initial_step_scale,
        );
        let mut q = coarse.snap(start_q);
        let mut best_q = q;
        let mut best_abs_margin = f64::MAX;
        loop {
            let p = ScaledProgress::for_pass(
                progress,
                usize::from(total_passes),
                est_passes.max(usize::from(total_passes) + 1),
            );
            total_passes = total_passes.saturating_add(1);
            let (vp8_frame, _) = prepared.encode_trial(q as u8, Some(2), stop, &p)?;
            let mut webp = Vec::with_capacity(vp8_frame.len() + 64);
            write_webp_container(
                &mut webp,
                input.width,
                input.height,
                b"VP8 ",
                &vp8_frame,
                pre_encoded_alpha.as_deref(),
                lossy_with_alpha,
                input.icc_profile,
                input.exif_metadata,
                input.xmp_metadata,
            );
            if target
                .max_bytes
                .is_some_and(|cap| webp.len() > cap as usize)
            {
                match coarse.reject_above(q) {
                    Some(next) => {
                        q = next;
                        best_q = next;
                        continue;
                    }
                    None => break,
                }
            }
            let measured = decode_and_score(
                &webp,
                input.width,
                input.height,
                ref_has_alpha,
                decode_buf,
                stop,
                None,
                score_fn,
            )?;
            let margin = signed_margin(measured.value, target.target_score, measured.direction);
            if margin.abs() < best_abs_margin {
                best_abs_margin = margin.abs();
                best_q = q;
            }
            match coarse.next_q(q, margin) {
                Some(next) => q = next,
                None => break,
            }
        }
        start_q = best_q;
    }

    let remaining_passes = target.max_passes.saturating_sub(total_passes).max(1);
    let mut search = BracketedSearch::new(
        min_q,
        max_q,
        1.0,
        0.0,
        0.0,
        hint.tolerance,
        remaining_passes,
        hint.initial_step_scale,
    );
    let mut q = search.snap(start_q);
    let mut best_meeting: Option<TrialCandidate> = None;
    let mut best_fallback: Option<TrialCandidate> = None;

    loop {
        let p = ScaledProgress::for_pass(
            progress,
            usize::from(total_passes),
            est_passes.max(usize::from(total_passes) + 1),
        );
        total_passes = total_passes.saturating_add(1);

        let (vp8_frame, mut stats) = prepared.encode_trial(q as u8, None, stop, &p)?;
        let mut webp = Vec::with_capacity(vp8_frame.len() + 64);
        stats.coded_size = write_webp_container(
            &mut webp,
            input.width,
            input.height,
            b"VP8 ",
            &vp8_frame,
            pre_encoded_alpha.as_deref(),
            lossy_with_alpha,
            input.icc_profile,
            input.exif_metadata,
            input.xmp_metadata,
        );

        let under_byte_cap = target
            .max_bytes
            .is_none_or(|cap| webp.len() <= cap as usize);

        if !under_byte_cap {
            // Skip decode + metric evaluation when over byte budget; tighten upper bound.
            // Only score if this is the very last fallback and we have nothing else yet.
            let next = search.reject_above(q);
            if next.is_none() && best_meeting.is_none() && best_fallback.is_none() {
                let measured = decode_and_score(
                    &webp,
                    input.width,
                    input.height,
                    ref_has_alpha,
                    decode_buf,
                    stop,
                    None,
                    score_fn,
                )?;
                let margin = signed_margin(measured.value, target.target_score, measured.direction);
                record_candidate(
                    &mut best_meeting,
                    &mut best_fallback,
                    TrialCandidate {
                        webp,
                        score: measured.value,
                        score_key: measured.key,
                        direction: measured.direction,
                        margin,
                        quality: q,
                        near_lossless: None,
                        stats,
                        under_byte_cap: false,
                        spatial_rdo_applied: false,
                    },
                );
            }
            match next {
                Some(nq) => {
                    q = nq;
                    continue;
                }
                None => break,
            }
        }

        let measured = decode_and_score(
            &webp,
            input.width,
            input.height,
            ref_has_alpha,
            decode_buf,
            stop,
            None,
            score_fn,
        )?;
        let margin = signed_margin(measured.value, target.target_score, measured.direction);
        record_candidate(
            &mut best_meeting,
            &mut best_fallback,
            TrialCandidate {
                webp,
                score: measured.value,
                score_key: measured.key,
                direction: measured.direction,
                margin,
                quality: q,
                near_lossless: None,
                stats,
                under_byte_cap: true,
                spatial_rdo_applied: false,
            },
        );

        match search.next_q(q, margin) {
            Some(next) => q = next,
            None => break,
        }
    }

    // Optional closed-loop MapView spatial RDO refinement pass on the converged
    // winner: requests the metric's error map ONCE, derives per-MB lambda +
    // 4-segment spatial guidance (incorporating `spatial_cues` when attached),
    // encodes one refinement pass at the winning quality, and keeps it when it
    // improves on the baseline winner.
    if target.spatial_rdo && target.spatial_rdo_strength > 0.0 {
        let base_winner = best_meeting.as_ref().or(best_fallback.as_ref());
        if let Some(winner) = base_winner {
            let winner_q = winner.quality;
            let winner_webp_len = winner.webp.len();
            let sreq = SpatialMapRequest {
                map_key: target.map_key(),
                cues: input.spatial_cues,
                cue_strength: input.spatial_cue_strength,
                width: input.width,
                height: input.height,
                num_segments: prepared.effective_num_segments(),
                rdo_strength: target.spatial_rdo_strength,
            };
            let map_eval = decode_and_score(
                &winner.webp,
                input.width,
                input.height,
                ref_has_alpha,
                decode_buf,
                stop,
                Some(sreq),
                score_fn,
            )?;
            if let Some(plan) = map_eval.spatial_plan {
                let p = ScaledProgress::for_pass(
                    progress,
                    usize::from(total_passes),
                    usize::from(total_passes) + 1,
                );
                total_passes = total_passes.saturating_add(1);
                let (vp8_frame, mut stats) =
                    prepared.encode_trial_with_spatial(winner_q as u8, &plan, stop, &p)?;
                let mut webp = Vec::with_capacity(vp8_frame.len() + 64);
                stats.coded_size = write_webp_container(
                    &mut webp,
                    input.width,
                    input.height,
                    b"VP8 ",
                    &vp8_frame,
                    pre_encoded_alpha.as_deref(),
                    lossy_with_alpha,
                    input.icc_profile,
                    input.exif_metadata,
                    input.xmp_metadata,
                );
                let under_byte_cap = target
                    .max_bytes
                    .is_none_or(|cap| webp.len() <= cap as usize);
                if under_byte_cap {
                    let refined = decode_and_score(
                        &webp,
                        input.width,
                        input.height,
                        ref_has_alpha,
                        decode_buf,
                        stop,
                        None,
                        score_fn,
                    )?;
                    let margin =
                        signed_margin(refined.value, target.target_score, refined.direction);
                    let refined_cand = TrialCandidate {
                        webp,
                        score: refined.value,
                        score_key: refined.key,
                        direction: refined.direction,
                        margin,
                        quality: winner_q,
                        near_lossless: None,
                        stats,
                        under_byte_cap: true,
                        spatial_rdo_applied: true,
                    };
                    // Prefer the spatial-RDO bitstream whenever it beats the
                    // baseline under `record_candidate`, OR when both meet the
                    // target and spatial RDO achieves strictly better score at
                    // <= baseline bytes.
                    let strictly_better_at_same_or_smaller = if let Some(ref prev) = best_meeting {
                        refined_cand.margin > prev.margin
                            && refined_cand.webp.len() <= winner_webp_len
                    } else {
                        false
                    };
                    if strictly_better_at_same_or_smaller {
                        best_meeting = Some(refined_cand);
                    } else {
                        record_candidate(&mut best_meeting, &mut best_fallback, refined_cand);
                    }
                }
            }
        }
    }

    progress
        .on_progress(100)
        .map_err(|e| at!(EncodeError::from(e)))?;
    finalize_result(best_meeting, best_fallback, target, total_passes)
}

/// VP8L lossless perceptual targeting via binary search over the 6 discrete
/// `near_lossless` quantization bands (`[0, 20, 40, 60, 80, 100]`).
#[allow(clippy::too_many_arguments)]
fn run_vp8l_psy_search<F>(
    input: &PsyEncodeInput<'_>,
    target: &PsyTarget,
    ref_has_alpha: bool,
    decode_buf: &mut [u8],
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
    score_fn: &mut F,
) -> EncodeResult<PsyEncodeResult>
where
    F: FnMut(
        &FrameView<'_>,
        EvalOpts<'_>,
        Option<SpatialMapRequest<'_>>,
    ) -> EncodeResult<MeasuredScore>,
{
    let w = input.width as usize;
    let h = input.height as usize;
    let mut argb: Vec<u32> =
        crate::decoder::alloc_util::alloc_zeroed_typed(input.params.alloc_pref, false, w * h)
            .map_err(alloc_failed_error)?;
    super::vp8l::write_layout_to_argb_rows(
        input.pixels,
        input.stride_bytes,
        &mut argb,
        w,
        h,
        input.color,
        input.force_opaque,
    );
    let has_alpha = input.color.has_alpha() && !input.force_opaque;

    let bands = vp8l_near_lossless_bands(input.params.near_lossless.min(100));
    let mut lo = 0usize;
    let mut hi = bands.len() - 1;
    let mut passes = 0u8;
    let max_passes = target.max_passes.min(bands.len() as u8).max(1);
    let est_passes = 3usize.min(usize::from(max_passes));

    let mut best_meeting: Option<TrialCandidate> = None;
    let mut best_fallback: Option<TrialCandidate> = None;

    while lo <= hi && passes < max_passes {
        let mid = lo + (hi - lo) / 2;
        let nl = bands[mid];
        let p = ScaledProgress::for_pass(progress, usize::from(passes), est_passes);
        passes = passes.saturating_add(1);

        let vp8l_cfg = super::vp8l::Vp8lConfig {
            quality: super::vp8l::Vp8lQuality {
                quality: input.params.lossy_quality,
                method: input.params.method,
            },
            exact: input.params.exact,
            near_lossless: nl,
            ..super::vp8l::Vp8lConfig::default()
        };

        let is_last_possible = lo == hi || passes >= max_passes;
        let trial_argb = if is_last_possible {
            core::mem::take(&mut argb)
        } else {
            argb.clone()
        };

        let vp8l_frame = super::vp8l::encode_vp8l_argb_with_progress(
            trial_argb,
            input.width,
            input.height,
            has_alpha,
            &vp8l_cfg,
            stop,
            &p,
        )?;

        let mut webp = Vec::with_capacity(vp8l_frame.len() + 64);
        let coded_size = write_webp_container(
            &mut webp,
            input.width,
            input.height,
            b"VP8L",
            &vp8l_frame,
            None,
            has_alpha,
            input.icc_profile,
            input.exif_metadata,
            input.xmp_metadata,
        );
        let stats = EncodeStats {
            coded_size,
            ..Default::default()
        };

        let under_byte_cap = target
            .max_bytes
            .is_none_or(|cap| webp.len() <= cap as usize);

        if !under_byte_cap {
            if mid == 0 {
                if best_meeting.is_none() && best_fallback.is_none() {
                    let measured = decode_and_score(
                        &webp,
                        input.width,
                        input.height,
                        ref_has_alpha,
                        decode_buf,
                        stop,
                        None,
                        score_fn,
                    )?;
                    let margin =
                        signed_margin(measured.value, target.target_score, measured.direction);
                    record_candidate(
                        &mut best_meeting,
                        &mut best_fallback,
                        TrialCandidate {
                            webp,
                            score: measured.value,
                            score_key: measured.key,
                            direction: measured.direction,
                            margin,
                            quality: 100.0,
                            near_lossless: Some(nl),
                            stats,
                            under_byte_cap: false,
                            spatial_rdo_applied: false,
                        },
                    );
                }
                break;
            }
            hi = mid - 1;
            continue;
        }

        let measured = decode_and_score(
            &webp,
            input.width,
            input.height,
            ref_has_alpha,
            decode_buf,
            stop,
            None,
            score_fn,
        )?;
        let margin = signed_margin(measured.value, target.target_score, measured.direction);
        record_candidate(
            &mut best_meeting,
            &mut best_fallback,
            TrialCandidate {
                webp,
                score: measured.value,
                score_key: measured.key,
                direction: measured.direction,
                margin,
                quality: 100.0,
                near_lossless: Some(nl),
                stats,
                under_byte_cap: true,
                spatial_rdo_applied: false,
            },
        );

        if margin >= 0.0 {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    progress
        .on_progress(100)
        .map_err(|e| at!(EncodeError::from(e)))?;
    finalize_result(best_meeting, best_fallback, target, passes)
}

/// Entry point for [`EncodeRequest::encode_to_metric`](super::api::EncodeRequest::encode_to_metric).
#[track_caller]
pub(crate) fn encode_to_metric<M: Metric + ?Sized>(
    input: PsyEncodeInput<'_>,
    metric: &mut M,
    target: &PsyTarget,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PsyEncodeResult> {
    let ref_pixels = ReferencePixels::prepare(&input)?;
    let reference = ref_pixels.frame_view(input.width, input.height)?;
    let metric_id = metric.id();
    let spec_key = metric.score_specs().first().map(|s| s.key());
    let hint = infer_scale_hint(target, Some(metric_id.family()), spec_key);
    let requested_key = target.score_key();

    run_psy_search(
        &input,
        target,
        ref_pixels.has_alpha(),
        hint,
        stop,
        progress,
        |candidate, eval_opts, spatial_req| {
            let eval = match zenpsy_api::score(metric, &reference, candidate, eval_opts) {
                Ok(e) => e,
                Err(err)
                    if spatial_req.is_some_and(|r| r.map_key.is_none())
                        && err.error().kind() == ErrorKind::UnsupportedRequest =>
                {
                    return Ok(MeasuredScore {
                        value: 0.0,
                        key: Cow::Borrowed(""),
                        direction: Direction::Higher,
                        spatial_plan: None,
                    });
                }
                Err(err) => return Err(map_metric_error(err)),
            };
            let mut measured = extract_score(&eval, requested_key)?;
            if let Some(sreq) = spatial_req {
                let map = match sreq.map_key {
                    Some(k) => eval.map(k),
                    None => eval.primary_map(),
                };
                measured.spatial_plan = extract_spatial_plan_from_map(map, sreq)?;
            }
            Ok(measured)
        },
    )
}

/// Entry point for [`EncodeRequest::encode_to_preparable_metric`](super::api::EncodeRequest::encode_to_preparable_metric).
#[track_caller]
pub(crate) fn encode_to_preparable_metric<M: PrepareReference + ?Sized>(
    input: PsyEncodeInput<'_>,
    metric: &M,
    target: &PsyTarget,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PsyEncodeResult> {
    let ref_pixels = ReferencePixels::prepare(&input)?;
    let reference = ref_pixels.frame_view(input.width, input.height)?;
    let metric_id = metric.id();
    let spec_key = metric.score_specs().first().map(|s| s.key());
    let hint = infer_scale_hint(target, Some(metric_id.family()), spec_key);

    let stop_pulse = how_far::StopOnly::borrowed(stop);
    let prep_opts = EvalOpts::new().with_pulse(&stop_pulse);
    let mut prepared =
        zenpsy_api::prepare_reference(metric, &reference, prep_opts).map_err(map_metric_error)?;

    encode_to_prepared_with_hint(input, &mut prepared, target, hint, stop, progress)
}

/// Entry point for [`EncodeRequest::encode_to_prepared_metric`](super::api::EncodeRequest::encode_to_prepared_metric).
#[track_caller]
pub(crate) fn encode_to_prepared_metric<P: WarmReference>(
    input: PsyEncodeInput<'_>,
    prepared: &mut PreparedReference<P>,
    target: &PsyTarget,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PsyEncodeResult> {
    let hint = infer_scale_hint(target, None, None);
    encode_to_prepared_with_hint(input, prepared, target, hint, stop, progress)
}

#[track_caller]
fn encode_to_prepared_with_hint<P: WarmReference>(
    input: PsyEncodeInput<'_>,
    prepared: &mut PreparedReference<P>,
    target: &PsyTarget,
    hint: MetricScaleHint,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PsyEncodeResult> {
    let ref_has_alpha = input.color.has_alpha() && !input.force_opaque;
    let requested_key = target.score_key();

    run_psy_search(
        &input,
        target,
        ref_has_alpha,
        hint,
        stop,
        progress,
        |candidate, eval_opts, spatial_req| {
            let mut extracted: Option<EncodeResult<MeasuredScore>> = None;
            let res = prepared.with_evaluation(candidate, eval_opts, &mut |view| -> MetricResult<()> {
                let score = match requested_key {
                    Some(key) => view.score(key).ok_or_else(|| {
                        at!(EncodeError::Metric(format!(
                            "metric did not emit requested score key `{key}`"
                        )))
                    }),
                    None => view
                        .primary_score()
                        .ok_or_else(|| at!(EncodeError::Metric("metric emitted no scores".into()))),
                }
                .and_then(|s| {
                    let direction = s.spec.direction();
                    if !matches!(direction, Direction::Higher | Direction::Lower) {
                        return Err(at!(EncodeError::Metric(format!(
                            "score `{}` has non-ordered direction ({direction:?}) and cannot be targeted",
                            s.spec.key()
                        ))));
                    }
                    let spatial_plan = if let Some(sreq) = spatial_req {
                        let map = match sreq.map_key {
                            Some(k) => view.map(k),
                            None => view.primary_map(),
                        };
                        extract_spatial_plan_from_map(map, sreq)?
                    } else {
                        None
                    };
                    Ok(MeasuredScore {
                        value: s.value,
                        key: Cow::Owned(s.spec.key().into()),
                        direction,
                        spatial_plan,
                    })
                });
                extracted = Some(score);
                Ok(())
            });
            match res {
                Ok(()) => {}
                Err(err)
                    if spatial_req.is_some_and(|r| r.map_key.is_none())
                        && err.error().kind() == ErrorKind::UnsupportedRequest =>
                {
                    return Ok(MeasuredScore {
                        value: 0.0,
                        key: Cow::Borrowed(""),
                        direction: Direction::Higher,
                        spatial_plan: None,
                    });
                }
                Err(err) => return Err(map_metric_error(err)),
            }
            extracted
                .unwrap_or_else(|| Err(at!(EncodeError::Metric("metric emitted no scores".into()))))
        },
    )
}
