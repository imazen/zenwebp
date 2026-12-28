//! Per-macroblock (`16×16`) closed-loop perceptual RDO via [`zenpsy_api::PatchSession`].
//!
//! Drives VP8's inner macroblock loop directly against any incremental full-frame
//! metric implementing [`zenpsy_api::PreparePatchSession`]:
//!
//! 1. **Hoisted frame setup:** converts pixels to YUV420 (including SharpYUV when
//!    enabled), runs DCT susceptibility analysis, and performs k-means segmentation
//!    ONCE via [`PreparedLossyFrame`](super::vp8::PreparedLossyFrame).
//! 2. **Baseline & empirical Lagrangian calibration:** encodes a baseline at the
//!    requested quality, capturing its un-deblocked BT.601 reconstruction in the
//!    exact pixel domain used by candidate macroblocks. Unless an explicit
//!    [`PatchRdoConfig::with_rate_lambda`] is supplied, two nearby quality trials
//!    (`q - 6` and `q + 6`) measure the metric's local marginal slope
//!    `μ = ΔD / ΔR` directly — automatically adapting to any metric scale and
//!    polarity ([`Direction::Higher`] or [`Direction::Lower`]).
//! 3. **Incremental `16×16` macroblock search:** opens a checked
//!    [`zenpsy_api::PreparedPatchSession`] on the baseline reconstruction and, for
//!    each `16×16` VP8 macroblock, races VP8's active quantization segments and
//!    per-macroblock RD/trellis lambda multipliers (`{0.5×, 1.0×, 2.0×}`),
//!    minimizing `D_patch + μ · R_bits` (including exact VP8 segment-tree syntax
//!    bits) via either 6-probe [`PatchRdoStrategy::CoordinateDescent`] (default)
//!    or 12-probe [`PatchRdoStrategy::Exhaustive`], then commits each winning
//!    patch into the live session and updates VP8's segment-tree probabilities
//!    for the final bitstream header.

use alloc::borrow::Cow;
use alloc::format;
use alloc::vec::Vec;

use whereat::{ResultAtExt, at};
use zenpixels::{PixelRect, PixelView, formats};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult,
    PatchSession, PreparePatchSession, PrepareReference, PreparedPatchSession, PreparedReference,
    StageDecision,
};

use super::alpha::{alpha_levels_for_quality, quantize_levels};
use super::api::{
    EncodeError, EncodeProgress, EncodeResult, EncodeStats, PixelLayout, alloc_failed_error,
    alpha_is_opaque, encode_alpha_lossless, write_webp_container,
};
use super::cost::vp8_bit_cost;
use super::psy_target::{PsyEncodeInput, ReferencePixels, map_metric_error};
use super::search::ScaledProgress;
use super::vp8::PreparedLossyFrame;
use crate::decoder::yuv::{yuv_to_b, yuv_to_g, yuv_to_r};

/// Default per-macroblock RD/trellis lambda multipliers in 8.8 fixed-point
/// (`128 = 0.5×`, `256 = 1.0×`, `512 = 2.0×`).
pub(crate) const DEFAULT_LAMBDA_SCALES: [u16; 3] = [128, 256, 512];

/// Macroblock candidate search strategy for [`PatchRdoConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PatchRdoStrategy {
    /// Two-phase coordinate descent (default).
    ///
    /// Phase 1 sweeps all active VP8 segments at neutral `1.0×` lambda (up to 4
    /// probes); Phase 2 refines the remaining lambda multipliers (`0.5×`, `2.0×`)
    /// on the winning segment without re-probing `1.0×` (2 probes). Uses at most
    /// 6 probes per macroblock (~1.5× faster than [`Self::Exhaustive`] with
    /// nearly identical rate-distortion gains).
    #[default]
    CoordinateDescent,
    /// Full Cartesian search over every active segment × lambda multiplier
    /// combination (up to 12 probes per macroblock at 4 segments × 3 lambdas).
    Exhaustive,
}

/// Configuration for per-macroblock (`16×16`) perceptual RDO via
/// [`zenpsy_api::PreparePatchSession`].
///
/// Construct with [`PatchRdoConfig::new`] (or [`Default::default`]) and refine
/// with fluent `with_*` setters.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PatchRdoConfig {
    strategy: PatchRdoStrategy,
    race_segments: bool,
    race_lambda: bool,
    race_intra_modes: bool,
    include_segment_cost: bool,
    score_key: Option<Cow<'static, str>>,
    rate_lambda_scale: f64,
    rate_lambda: Option<f64>,
}

impl Default for PatchRdoConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchRdoConfig {
    /// Create the default `16×16` macroblock patch-RDO configuration:
    ///
    /// - Strategy: [`PatchRdoStrategy::CoordinateDescent`] (6 probes/MB)
    /// - Segment racing: `true`
    /// - Per-MB lambda racing (`{0.5×, 1.0×, 2.0×}`): `true`
    /// - Direct I16-vs-I4 mode racing: `false` (delegated to VP8's internal RD)
    /// - Include VP8 segment-tree syntax bit cost: `true`
    /// - Empirical marginal Lagrangian calibration (`rate_lambda_scale = 1.0`)
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strategy: PatchRdoStrategy::CoordinateDescent,
            race_segments: true,
            race_lambda: true,
            race_intra_modes: false,
            include_segment_cost: true,
            score_key: None,
            rate_lambda_scale: 1.0,
            rate_lambda: None,
        }
    }

    /// Set the macroblock candidate search strategy.
    #[must_use]
    pub const fn with_strategy(mut self, strategy: PatchRdoStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Configured search strategy.
    #[must_use]
    pub const fn strategy(&self) -> PatchRdoStrategy {
        self.strategy
    }

    /// Enable or disable per-macroblock VP8 segment racing (default `true`).
    ///
    /// When enabled with `num_segments > 1`, each macroblock evaluates all
    /// distinct active VP8 quantization segments and updates the frame's
    /// segment-tree probabilities to match the winning assignments.
    #[must_use]
    pub const fn with_race_segments(mut self, enabled: bool) -> Self {
        self.race_segments = enabled;
        self
    }

    /// Whether VP8 segment racing is enabled.
    #[must_use]
    pub const fn race_segments(&self) -> bool {
        self.race_segments
    }

    /// Enable or disable per-macroblock RD/trellis lambda multiplier racing
    /// across `{0.5×, 1.0×, 2.0×}` (default `true`, zero bitstream header overhead).
    #[must_use]
    pub const fn with_race_lambda(mut self, enabled: bool) -> Self {
        self.race_lambda = enabled;
        self
    }

    /// Whether per-macroblock lambda multiplier racing is enabled.
    #[must_use]
    pub const fn race_lambda(&self) -> bool {
        self.race_lambda
    }

    /// Enable or disable direct `PatchSession` arbitration between each
    /// macroblock's best Intra16 and Intra4 reconstructions (default `false`).
    ///
    /// When `false`, VP8's internal rate-distortion loop picks Intra16 vs Intra4
    /// for each `(segment, lambda)` candidate; when `true`, both reconstructions
    /// are probed directly against the patch session (doubling probes per MB).
    #[must_use]
    pub const fn with_race_intra_modes(mut self, enabled: bool) -> Self {
        self.race_intra_modes = enabled;
        self
    }

    /// Whether direct Intra16-vs-Intra4 racing is enabled.
    #[must_use]
    pub const fn race_intra_modes(&self) -> bool {
        self.race_intra_modes
    }

    /// Include exact VP8 segment-tree syntax bit cost in each candidate's rate
    /// estimate (default `true`).
    #[must_use]
    pub const fn with_include_segment_cost(mut self, enabled: bool) -> Self {
        self.include_segment_cost = enabled;
        self
    }

    /// Whether VP8 segment-tree syntax bit cost is included in candidate rates.
    #[must_use]
    pub const fn include_segment_cost(&self) -> bool {
        self.include_segment_cost
    }

    /// Select a named scalar score from a multi-score [`zenpsy_api::Evaluation`]
    /// instead of [`zenpsy_api::Evaluation::rdo_score`] (which prefers
    /// `LinearEnergy`, then non-`Max` scores, before `primary_score`).
    #[must_use]
    pub fn with_score_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.score_key = Some(key.into());
        self
    }

    /// Configured named score key, or `None` to select automatically via
    /// [`zenpsy_api::Evaluation::rdo_score`].
    #[must_use]
    pub fn score_key(&self) -> Option<&str> {
        self.score_key.as_deref()
    }

    /// Scale factor applied to the marginal rate weight `μ` (default `1.0`).
    ///
    /// Values `< 1.0` favor higher visual fidelity (slightly larger files);
    /// values `> 1.0` favor stronger bitrate savings. Non-finite or non-positive
    /// values fall back to `1.0`.
    #[must_use]
    pub fn with_rate_lambda_scale(mut self, scale: f64) -> Self {
        self.rate_lambda_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        self
    }

    /// Configured multiplier applied to the marginal rate weight `μ`.
    #[must_use]
    pub const fn rate_lambda_scale(&self) -> f64 {
        self.rate_lambda_scale
    }

    /// Supply an explicit marginal rate weight `μ` (metric distortion units per
    /// bit), skipping the two quality-bracket calibration passes.
    ///
    /// Negative values are clamped to `0.0`. Non-finite values are ignored
    /// (retaining automatic empirical calibration).
    #[must_use]
    pub fn with_rate_lambda(mut self, lambda: f64) -> Self {
        if lambda.is_finite() {
            self.rate_lambda = Some(lambda.max(0.0));
        }
        self
    }

    /// Explicit marginal rate weight `μ`, if configured.
    #[must_use]
    pub const fn rate_lambda(&self) -> Option<f64> {
        self.rate_lambda
    }

    #[inline]
    pub(crate) const fn is_active(&self) -> bool {
        self.race_segments || self.race_lambda || self.race_intra_modes
    }

    #[inline]
    pub(crate) const fn search_options(&self) -> PatchSearchOptions {
        PatchSearchOptions {
            strategy: self.strategy,
            race_segments: self.race_segments,
            race_lambda: self.race_lambda,
            race_intra_modes: self.race_intra_modes,
            include_segment_cost: self.include_segment_cost,
        }
    }
}

/// Output of per-macroblock `PatchSession` RDO encoding.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PatchRdoResult {
    webp: Vec<u8>,
    stats: EncodeStats,
    patch_probes: u64,
    segment_changes: u32,
    rate_lambda: f64,
}

impl PatchRdoResult {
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

    /// Encoder statistics for the emitted bitstream.
    #[must_use]
    pub const fn stats(&self) -> &EncodeStats {
        &self.stats
    }

    /// Total number of speculative patch evaluations
    /// ([`zenpsy_api::StagedPatchSession::stage_patch`] or
    /// [`PatchSession::with_probe_patch`]) performed across all macroblocks.
    #[must_use]
    pub const fn patch_probes(&self) -> u64 {
        self.patch_probes
    }

    /// Number of macroblocks whose final VP8 segment assignment differed from
    /// the pass-1 k-means baseline segment map.
    #[must_use]
    pub const fn segment_changes(&self) -> u32 {
        self.segment_changes
    }

    /// Effective marginal rate weight `μ` (distortion units per bit) used during
    /// macroblock Lagrangian selection.
    #[must_use]
    pub const fn rate_lambda(&self) -> f64 {
        self.rate_lambda
    }
}

/// Internal VP8 macroblock search options lowered from [`PatchRdoConfig`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PatchSearchOptions {
    pub(crate) strategy: PatchRdoStrategy,
    pub(crate) race_segments: bool,
    pub(crate) race_lambda: bool,
    pub(crate) race_intra_modes: bool,
    pub(crate) include_segment_cost: bool,
}

/// One candidate reconstruction for a `16×16` VP8 macroblock.
pub(crate) struct MbPatchCandidate {
    pub(crate) seg_id: u8,
    /// Estimated rate cost in `1/256`-bit units (mode + coeffs + optional seg_id).
    pub(crate) rate_q8: u32,
    /// BT.601 RGB8 (`yuv_to_r/g/b` with nearest 2×2 chroma), row-major `16×16`.
    pub(crate) rgb16x16: [u8; 16 * 16 * 3],
    pub(crate) valid_w: u8,
    pub(crate) valid_h: u8,
}

/// Crate-internal callback bridged from `Vp8Encoder` to a live
/// [`PreparedPatchSession`].
pub(crate) trait MbPatchOracle {
    /// Reset per-macroblock candidate state (and discard any stale staged
    /// candidate) before probing candidates for a new macroblock.
    fn begin_mb(&mut self);

    /// Speculatively evaluate `candidates` at macroblock `(mbx, mby)` and return
    /// `(phase_best_index, improved_mb_best)` without mutating committed session
    /// state. `improved_mb_best` is `true` iff a candidate in `candidates`
    /// initialized or strictly beat the current macroblock's best Lagrangian
    /// cost across all phases since [`Self::begin_mb`].
    fn probe_candidates(
        &mut self,
        mbx: usize,
        mby: usize,
        candidates: &[MbPatchCandidate],
    ) -> EncodeResult<(usize, bool)>;

    /// Commit the winning macroblock candidate into the live patch session.
    fn commit_candidate(
        &mut self,
        mbx: usize,
        mby: usize,
        winner: &MbPatchCandidate,
    ) -> EncodeResult<()>;

    /// Reset the live patch session back to the pass-1 baseline before a
    /// partition-0 overflow retry pass.
    fn reset_for_retry(&mut self) -> EncodeResult<()>;
}

/// Exact VP8 segment-tree bit cost in `1/256`-bit units.
#[inline]
pub(crate) fn segment_id_bit_cost_q8(seg_id: u8, probs: &[u8; 3]) -> u32 {
    let b0 = seg_id >= 2;
    let c0 = u32::from(vp8_bit_cost(b0, probs[0]));
    if !b0 {
        c0 + u32::from(vp8_bit_cost(seg_id == 1, probs[1]))
    } else {
        c0 + u32::from(vp8_bit_cost(seg_id == 3, probs[2]))
    }
}

/// Convert a full YUV420 reconstruction (`y_stride = mb_w * 16`, `uv_stride = mb_w * 8`)
/// to packed BT.601 RGB8 (or RGBA8 when `alpha_plane` is `Some`), using the exact
/// same nearest-2×2 chroma formula as [`MbPatchCandidate::rgb16x16`].
pub(crate) fn yuv_frame_to_packed_fallible(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    alpha_plane: Option<&[u8]>,
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
) -> EncodeResult<Vec<u8>> {
    let bpp = if alpha_plane.is_some() {
        4usize
    } else {
        3usize
    };
    let len = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(bpp))
        .ok_or_else(|| at!(EncodeError::InvalidDimensions))?;
    let mut out = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, len)
        .map_err(alloc_failed_error)?;
    for py in 0..height {
        let y_row = &y[py * y_stride..];
        let u_row = &u[(py / 2) * uv_stride..];
        let v_row = &v[(py / 2) * uv_stride..];
        let dst = &mut out[py * width * bpp..(py + 1) * width * bpp];
        if let Some(alpha) = alpha_plane {
            let a_row = &alpha[py * width..];
            for px in 0..width {
                let yv = y_row[px];
                let uv = u_row[px / 2];
                let vv = v_row[px / 2];
                let o = px * 4;
                dst[o] = yuv_to_r(yv, vv);
                dst[o + 1] = yuv_to_g(yv, uv, vv);
                dst[o + 2] = yuv_to_b(yv, uv);
                dst[o + 3] = a_row[px];
            }
        } else {
            for px in 0..width {
                let yv = y_row[px];
                let uv = u_row[px / 2];
                let vv = v_row[px / 2];
                let o = px * 3;
                dst[o] = yuv_to_r(yv, vv);
                dst[o + 1] = yuv_to_g(yv, uv, vv);
                dst[o + 2] = yuv_to_b(yv, uv);
            }
        }
    }
    Ok(out)
}

/// Convert a metric score into a lower-is-better distortion value.
#[inline]
fn to_distortion(val: f64, dir: Direction) -> f64 {
    match dir {
        Direction::Lower => val,
        Direction::Higher => -val,
        _ => f64::NAN,
    }
}

/// Extract `(score_value, direction, perfect)` for the requested score key (or
/// [`EvaluationRef::rdo_score`] when `requested_key` is `None`) from a borrowed
/// [`EvaluationRef`].
fn extract_eval_score_with_perfect(
    view: &EvaluationRef<'_>,
    requested_key: Option<&str>,
) -> EncodeResult<(f64, Direction, Option<f64>)> {
    let score = match requested_key {
        Some(key) => view.score(key).ok_or_else(|| {
            at!(EncodeError::Metric(format!(
                "metric did not emit requested score key `{key}`"
            )))
        })?,
        None => view
            .rdo_score()
            .ok_or_else(|| at!(EncodeError::Metric("metric emitted no scores".into())))?,
    };
    let direction = score.spec.direction();
    if !matches!(direction, Direction::Higher | Direction::Lower) {
        return Err(at!(EncodeError::Metric(format!(
            "score `{}` has non-ordered direction ({direction:?}) and cannot guide patch RDO",
            score.spec.key()
        ))));
    }
    Ok((score.value, direction, score.spec.perfect()))
}

/// Extract `(score_value, direction)` for the requested score key (or
/// [`EvaluationRef::rdo_score`] when `requested_key` is `None`) from a borrowed
/// [`EvaluationRef`].
fn extract_eval_score(
    view: &EvaluationRef<'_>,
    requested_key: Option<&str>,
) -> EncodeResult<(f64, Direction)> {
    let (val, dir, _) = extract_eval_score_with_perfect(view, requested_key)?;
    Ok((val, dir))
}

/// Build the exact alpha plane that the emitted WebP `ALPH` chunk represents
/// (lossless source alpha at `alpha_quality == 100`, or level-quantized alpha
/// matching `encode_alpha_lossless` when `alpha_quality < 100`).
fn extract_emitted_alpha_plane(input: &PsyEncodeInput<'_>) -> EncodeResult<Vec<u8>> {
    let w = input.width as usize;
    let h = input.height as usize;
    let bpp = input.color.bytes_per_pixel();
    let alpha_offset = match input.color {
        PixelLayout::Argb8 => 0usize,
        PixelLayout::La8 | PixelLayout::Rgba8 | PixelLayout::Bgra8 => bpp - 1,
        _ => {
            return Err(at!(EncodeError::UnsupportedOperation(
                zencodec::UnsupportedOperation::PixelFormat,
            )));
        }
    };
    let len = w
        .checked_mul(h)
        .ok_or_else(|| at!(EncodeError::InvalidDimensions))?;
    let mut alpha =
        crate::decoder::alloc_util::alloc_with_capacity(input.params.alloc_pref, false, len)
            .map_err(alloc_failed_error)?;
    let row_bytes = w * bpp;
    for y in 0..h {
        let row = &input.pixels[y * input.stride_bytes..y * input.stride_bytes + row_bytes];
        alpha.extend(row.iter().skip(alpha_offset).step_by(bpp));
    }
    let aq = input.params.alpha_quality.min(100);
    if aq < 100 {
        let levels = alpha_levels_for_quality(aq);
        quantize_levels(&mut alpha, levels);
    }
    Ok(alpha)
}

/// Pack a `16×16` candidate into a tight `valid_w × valid_h` RGB8 or RGBA8
/// stack buffer (zero heap allocation).
fn pack_candidate_patch<'b>(
    cand: &MbPatchCandidate,
    mbx: usize,
    mby: usize,
    alpha_plane: Option<(&[u8], usize)>,
    scratch: &'b mut [u8; 16 * 16 * 4],
) -> (&'b [u8], &'static zenpixels::PixelFormat) {
    let vw = usize::from(cand.valid_w);
    let vh = usize::from(cand.valid_h);
    if let Some((alpha, full_w)) = alpha_plane {
        let x0 = mbx * 16;
        let y0 = mby * 16;
        let mut dst = 0usize;
        for py in 0..vh {
            let srow = py * 16 * 3;
            let arow = (y0 + py) * full_w + x0;
            for px in 0..vw {
                let s = srow + px * 3;
                scratch[dst] = cand.rgb16x16[s];
                scratch[dst + 1] = cand.rgb16x16[s + 1];
                scratch[dst + 2] = cand.rgb16x16[s + 2];
                scratch[dst + 3] = alpha[arow + px];
                dst += 4;
            }
        }
        (&scratch[..vw * vh * 4], &formats::RGBA8_SRGB)
    } else if vw == 16 && vh == 16 {
        scratch[..16 * 16 * 3].copy_from_slice(&cand.rgb16x16);
        (&scratch[..16 * 16 * 3], &formats::RGB8_SRGB)
    } else {
        let mut dst = 0usize;
        for py in 0..vh {
            let srow = py * 16 * 3;
            scratch[dst..dst + vw * 3].copy_from_slice(&cand.rgb16x16[srow..srow + vw * 3]);
            dst += vw * 3;
        }
        (&scratch[..vw * vh * 3], &formats::RGB8_SRGB)
    }
}

struct SessionPatchOracle<'a, S: PatchSession> {
    session: PreparedPatchSession<S>,
    score_key: Option<&'a str>,
    mu: f64,
    stop: &'a dyn enough::Stop,
    stock_seg_map: &'a [u8],
    mb_w: usize,
    alpha_plane: Option<(&'a [u8], usize)>,
    baseline_packed: &'a [u8],
    width: u32,
    height: u32,
    probes: u64,
    seg_changes: u32,
    mb_has_any: bool,
    mb_best_cost: f64,
    mb_best_bits: f64,
    mb_staged_winner: bool,
}

impl<S: PatchSession> MbPatchOracle for SessionPatchOracle<'_, S> {
    fn begin_mb(&mut self) {
        self.mb_has_any = false;
        self.mb_best_cost = f64::INFINITY;
        self.mb_best_bits = f64::INFINITY;
        self.mb_staged_winner = false;
        if let Some(staged) = self.session.as_staged_mut() {
            staged.discard_staged();
        }
    }

    fn probe_candidates(
        &mut self,
        mbx: usize,
        mby: usize,
        candidates: &[MbPatchCandidate],
    ) -> EncodeResult<(usize, bool)> {
        if candidates.is_empty() {
            return Err(at!(EncodeError::Metric(
                "patch RDO received zero macroblock candidates".into()
            )));
        }
        self.stop.check().map_err(|e| at!(EncodeError::from(e)))?;

        let vw = u32::from(candidates[0].valid_w);
        let vh = u32::from(candidates[0].valid_h);
        let rect = PixelRect::new((mbx * 16) as u32, (mby * 16) as u32, vw, vh);
        let stop_pulse = how_far::StopOnly::borrowed(self.stop);
        let opts = EvalOpts::new().with_pulse(&stop_pulse);
        let mut scratch = [0u8; 16 * 16 * 4];

        let mut phase_best_idx = 0usize;
        let mut phase_best_cost = f64::INFINITY;
        let mut phase_best_bits = f64::INFINITY;
        let mut improved_mb_best = false;

        let score_key = self.score_key;
        let mu = self.mu;
        let alpha_plane = self.alpha_plane;
        let stop = self.stop;

        if let Some(staged) = self.session.as_staged_mut() {
            let mut mb_has_any = self.mb_has_any;
            let mut mb_best_cost = self.mb_best_cost;
            let mut mb_best_bits = self.mb_best_bits;
            let mut mb_staged_winner = self.mb_staged_winner;
            let mut probes = self.probes;

            for (i, cand) in candidates.iter().enumerate() {
                stop.check().map_err(|e| at!(EncodeError::from(e)))?;
                let (slice, fmt) = pack_candidate_patch(cand, mbx, mby, alpha_plane, &mut scratch);
                let pv = PixelView::from_bytes(slice, vw, vh, fmt)
                    .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
                let fv = FrameView::from(pv);
                let bits = f64::from(cand.rate_q8) / 256.0;

                let mut extract_err: Option<whereat::At<EncodeError>> = None;
                let stage_res =
                    staged.stage_patch(rect, &fv, opts, &mut |ev| -> MetricResult<StageDecision> {
                        match extract_eval_score(ev, score_key) {
                            Ok((val, dir)) => {
                                let dist = to_distortion(val, dir);
                                let cost = if dist.is_finite() {
                                    dist + mu * bits
                                } else {
                                    // Non-finite score (e.g. +inf PSNR on a lossless block):
                                    // strongly preferred when Direction::Higher (-inf),
                                    // rejected when Direction::Lower (+inf).
                                    dist
                                };
                                if i == 0
                                    || cost < phase_best_cost
                                    || (cost == phase_best_cost && bits < phase_best_bits)
                                {
                                    phase_best_cost = cost;
                                    phase_best_bits = bits;
                                    phase_best_idx = i;
                                }
                                let beats_mb = !mb_has_any
                                    || cost < mb_best_cost
                                    || (cost == mb_best_cost && bits < mb_best_bits);
                                if beats_mb {
                                    mb_has_any = true;
                                    mb_best_cost = cost;
                                    mb_best_bits = bits;
                                    improved_mb_best = true;
                                    mb_staged_winner = true;
                                    Ok(StageDecision::KeepAsBest)
                                } else {
                                    Ok(StageDecision::Discard)
                                }
                            }
                            Err(err) => {
                                extract_err = Some(err);
                                Ok(StageDecision::Discard)
                            }
                        }
                    });
                if let Some(err) = extract_err {
                    self.mb_has_any = mb_has_any;
                    self.mb_best_cost = mb_best_cost;
                    self.mb_best_bits = mb_best_bits;
                    self.mb_staged_winner = mb_staged_winner;
                    self.probes = probes;
                    return Err(err);
                }
                stage_res.map_err(map_metric_error)?;
                probes = probes.saturating_add(1);
            }

            self.mb_has_any = mb_has_any;
            self.mb_best_cost = mb_best_cost;
            self.mb_best_bits = mb_best_bits;
            self.mb_staged_winner = mb_staged_winner;
            self.probes = probes;
        } else {
            for (i, cand) in candidates.iter().enumerate() {
                self.stop.check().map_err(|e| at!(EncodeError::from(e)))?;
                let (slice, fmt) =
                    pack_candidate_patch(cand, mbx, mby, self.alpha_plane, &mut scratch);
                let pv = PixelView::from_bytes(slice, vw, vh, fmt)
                    .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
                let fv = FrameView::from(pv);

                let mut extracted: Option<EncodeResult<(f64, Direction)>> = None;
                self.session
                    .with_probe_patch(rect, &fv, opts, &mut |ev| -> MetricResult<()> {
                        extracted = Some(extract_eval_score(ev, self.score_key));
                        Ok(())
                    })
                    .map_err(map_metric_error)?;
                let (val, dir) = extracted.unwrap_or_else(|| {
                    Err(at!(EncodeError::Metric("metric emitted no scores".into())))
                })?;
                let dist = to_distortion(val, dir);
                self.probes = self.probes.saturating_add(1);
                let bits = f64::from(cand.rate_q8) / 256.0;
                let cost = if dist.is_finite() {
                    dist + self.mu * bits
                } else {
                    dist
                };
                if i == 0
                    || cost < phase_best_cost
                    || (cost == phase_best_cost && bits < phase_best_bits)
                {
                    phase_best_cost = cost;
                    phase_best_bits = bits;
                    phase_best_idx = i;
                }
                let beats_mb = !self.mb_has_any
                    || cost < self.mb_best_cost
                    || (cost == self.mb_best_cost && bits < self.mb_best_bits);
                if beats_mb {
                    self.mb_has_any = true;
                    self.mb_best_cost = cost;
                    self.mb_best_bits = bits;
                    improved_mb_best = true;
                }
            }
        }
        Ok((phase_best_idx, improved_mb_best))
    }

    fn commit_candidate(
        &mut self,
        mbx: usize,
        mby: usize,
        winner: &MbPatchCandidate,
    ) -> EncodeResult<()> {
        self.stop.check().map_err(|e| at!(EncodeError::from(e)))?;
        if self.mb_staged_winner
            && let Some(staged) = self.session.as_staged_mut()
        {
            staged.commit_staged().map_err(map_metric_error)?;
            self.mb_staged_winner = false;
        } else {
            let vw = u32::from(winner.valid_w);
            let vh = u32::from(winner.valid_h);
            let rect = PixelRect::new((mbx * 16) as u32, (mby * 16) as u32, vw, vh);
            let stop_pulse = how_far::StopOnly::borrowed(self.stop);
            let opts = EvalOpts::new().with_pulse(&stop_pulse);
            let mut scratch = [0u8; 16 * 16 * 4];
            let (slice, fmt) =
                pack_candidate_patch(winner, mbx, mby, self.alpha_plane, &mut scratch);
            let pv = PixelView::from_bytes(slice, vw, vh, fmt)
                .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
            let fv = FrameView::from(pv);
            self.session
                .with_apply_patch(rect, &fv, opts, &mut |_| Ok(()))
                .map_err(map_metric_error)?;
            self.mb_staged_winner = false;
        }

        let mb_idx = mby * self.mb_w + mbx;
        if mb_idx < self.stock_seg_map.len() && winner.seg_id != self.stock_seg_map[mb_idx] {
            self.seg_changes = self.seg_changes.saturating_add(1);
        }
        Ok(())
    }

    fn reset_for_retry(&mut self) -> EncodeResult<()> {
        self.stop.check().map_err(|e| at!(EncodeError::from(e)))?;
        let fmt = if self.alpha_plane.is_some() {
            &formats::RGBA8_SRGB
        } else {
            &formats::RGB8_SRGB
        };
        let pv = PixelView::from_bytes(self.baseline_packed, self.width, self.height, fmt)
            .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
        let fv = FrameView::from(pv);
        let stop_pulse = how_far::StopOnly::borrowed(self.stop);
        let opts = EvalOpts::new().with_pulse(&stop_pulse);
        self.session
            .reset_candidate(&fv, opts)
            .map_err(map_metric_error)?;
        self.seg_changes = 0;
        self.mb_has_any = false;
        self.mb_best_cost = f64::INFINITY;
        self.mb_best_bits = f64::INFINITY;
        self.mb_staged_winner = false;
        Ok(())
    }
}

/// Entry point for [`EncodeRequest::encode_with_patch_rdo`](super::api::EncodeRequest::encode_with_patch_rdo).
#[track_caller]
pub(crate) fn encode_with_patch_rdo<M>(
    input: PsyEncodeInput<'_>,
    metric: &M,
    config: &PatchRdoConfig,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PatchRdoResult>
where
    M: PrepareReference + ?Sized,
    M::Prepared: PreparePatchSession,
{
    if !input.params.use_lossy {
        return Err(at!(EncodeError::UnsupportedOperation(
            zencodec::UnsupportedOperation::EncodePolicy,
        )));
    }
    stop.check().map_err(|e| at!(EncodeError::from(e)))?;

    let ref_pixels = ReferencePixels::prepare(&input)?;
    let reference = ref_pixels.frame_view(input.width, input.height)?;
    let stop_pulse = how_far::StopOnly::borrowed(stop);
    let prep_opts = EvalOpts::new().with_pulse(&stop_pulse);
    let prepared =
        zenpsy_api::prepare_reference(metric, &reference, prep_opts).map_err(map_metric_error)?;

    encode_with_prepared_patch_rdo(input, &prepared, config, stop, progress)
}

/// Entry point for [`EncodeRequest::encode_with_prepared_patch_rdo`](super::api::EncodeRequest::encode_with_prepared_patch_rdo).
#[track_caller]
pub(crate) fn encode_with_prepared_patch_rdo<P>(
    input: PsyEncodeInput<'_>,
    prepared: &PreparedReference<P>,
    config: &PatchRdoConfig,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<PatchRdoResult>
where
    P: PreparePatchSession,
{
    if !input.params.use_lossy {
        return Err(at!(EncodeError::UnsupportedOperation(
            zencodec::UnsupportedOperation::EncodePolicy,
        )));
    }
    stop.check().map_err(|e| at!(EncodeError::from(e)))?;

    // Fail fast before alpha compression, YUV/segmentation prep, or trial
    // encodes when the prepared reference does not support PatchSession for
    // its active profile/configuration or was bound to different dimensions.
    if !prepared.supports_patch_session() {
        return Err(map_metric_error(whereat::at(
            MetricError::new(ErrorKind::UnsupportedRequest)
                .with_message("prepared reference does not support patch sessions"),
        )));
    }
    let bound = prepared.bound_frame_spec();
    if bound.size() != (input.width, input.height) {
        return Err(map_metric_error(whereat::at(
            MetricError::new(ErrorKind::DimensionMismatch).with_message(format!(
                "prepared reference size {:?} does not match encode request ({}, {})",
                bound.size(),
                input.width,
                input.height
            )),
        )));
    }

    let ref_has_alpha = input.color.has_alpha() && !input.force_opaque;

    // Pre-encode lossless/quantized ALPH chunk ONCE if the image actually has
    // non-opaque alpha, and capture the matching alpha plane for RGBA8 patch views.
    let lossy_with_alpha = ref_has_alpha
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

    let alpha_plane = if ref_has_alpha {
        Some(extract_emitted_alpha_plane(&input)?)
    } else {
        None
    };

    // Hoist RGB→YUV420 (incl. SharpYUV), transparent cleanup, and DCT+k-means
    // segmentation ONCE across baseline, calibration, and pass 2.
    let mut frame = PreparedLossyFrame::from_pixels(
        input.pixels,
        input.color,
        input.width,
        input.height,
        input.stride_bytes,
        input.force_opaque,
        &input.params,
        stop,
    )?;

    let q = input.params.lossy_quality.min(100);

    // If all racing axes are disabled, short-circuit to a single stock encode
    // (zero patch probes, bit-exact with standard lossy encoding).
    if !config.is_active() {
        let (vp8_frame, mut stats) = frame.encode_trial(q, None, stop, progress)?;
        let mut webp = crate::decoder::alloc_util::alloc_with_capacity(
            input.params.alloc_pref,
            false,
            vp8_frame.len().saturating_add(64),
        )
        .map_err(alloc_failed_error)?;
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
        return Ok(PatchRdoResult {
            webp,
            stats,
            patch_probes: 0,
            segment_changes: 0,
            rate_lambda: 0.0,
        });
    }

    let fmt = if ref_has_alpha {
        &formats::RGBA8_SRGB
    } else {
        &formats::RGB8_SRGB
    };
    let stop_pulse = how_far::StopOnly::borrowed(stop);
    let eval_opts = EvalOpts::new().with_pulse(&stop_pulse);

    // Phase 1a: Baseline pass at `q` capturing un-deblocked BT.601 RGB8/RGBA8
    // reconstruction in the exact same pixel domain as candidate MBs.
    let p_base = ScaledProgress::for_pass(progress, 0, 10);
    let base_trial = frame.encode_trial_with_recon(q, alpha_plane.as_deref(), stop, &p_base)?;
    let baseline_packed = base_trial.recon_packed;
    let baseline_seg_map = base_trial.segment_map;

    // Phase 1b + Phase 2 setup: open the checked PatchSession through `&PreparedReference`
    // and calibrate empirical marginal Lagrangian slope `mu = ΔD / ΔR` through the
    // exact same session evaluator (using `reset_candidate` + `with_current`) unless
    // the caller supplied an explicit `rate_lambda`.
    fn make_fv<'b>(
        buf: &'b [u8],
        width: u32,
        height: u32,
        fmt: &'static zenpixels::PixelFormat,
    ) -> EncodeResult<FrameView<'b>> {
        let pv = PixelView::from_bytes(buf, width, height, fmt)
            .map_err(|e| at!(EncodeError::InvalidBufferSize(format!("{e}"))))?;
        Ok(FrameView::from(pv))
    }
    let read_current =
        |session: &PreparedPatchSession<P::Session<'_>>| -> EncodeResult<(f64, Direction, Option<f64>)> {
            let mut extracted: Option<EncodeResult<(f64, Direction, Option<f64>)>> = None;
            session
                .with_current(&mut |ev| -> MetricResult<()> {
                    extracted = Some(extract_eval_score_with_perfect(ev, config.score_key()));
                    Ok(())
                })
                .map_err(map_metric_error)?;
            extracted
                .unwrap_or_else(|| Err(at!(EncodeError::Metric("metric emitted no scores".into()))))
        };

    let (session, mu) = if let Some(explicit) = config.rate_lambda {
        let base_fv = make_fv(&baseline_packed, input.width, input.height, fmt)?;
        let session = prepared
            .prepare_patch_session(&base_fv, eval_opts)
            .map_err(map_metric_error)?;
        // Validate score key & direction from session's committed baseline.
        let _ = read_current(&session)?;
        (session, explicit * config.rate_lambda_scale)
    } else {
        let (q_lo, q_hi) = if q <= 5 {
            (1u8, q.saturating_add(12).min(98))
        } else if q >= 98 {
            (q.saturating_sub(12).max(1), 100u8)
        } else {
            (q.saturating_sub(6).max(5), q.saturating_add(6).min(98))
        };

        let p_lo = ScaledProgress::for_pass(progress, 1, 10);
        let trial_lo = frame.encode_trial_with_recon(q_lo, alpha_plane.as_deref(), stop, &p_lo)?;
        let p_hi = ScaledProgress::for_pass(progress, 2, 10);
        let trial_hi = frame.encode_trial_with_recon(q_hi, alpha_plane.as_deref(), stop, &p_hi)?;

        let lo_fv = make_fv(&trial_lo.recon_packed, input.width, input.height, fmt)?;
        let mut session = prepared
            .prepare_patch_session(&lo_fv, eval_opts)
            .map_err(map_metric_error)?;
        let (val_lo, dir_lo, _) = read_current(&session)?;

        let hi_fv = make_fv(&trial_hi.recon_packed, input.width, input.height, fmt)?;
        session
            .reset_candidate(&hi_fv, eval_opts)
            .map_err(map_metric_error)?;
        let (val_hi, dir_hi, _) = read_current(&session)?;

        let eval_bracket = |v_lo: f64,
                            d_lo: Direction,
                            b_lo: usize,
                            v_hi: f64,
                            d_hi: Direction,
                            b_hi: usize|
         -> Option<f64> {
            let dir = if d_lo == d_hi { d_lo } else { d_hi };
            let d_dist = to_distortion(v_lo, dir) - to_distortion(v_hi, dir);
            let d_bits = (b_hi as f64 - b_lo as f64) * 8.0;
            if d_bits >= 8.0 && d_dist.is_finite() && d_dist > 1e-12 {
                Some(d_dist / d_bits)
            } else {
                None
            }
        };

        let mut mu_base = eval_bracket(
            val_lo,
            dir_lo,
            trial_lo.vp8_frame.len(),
            val_hi,
            dir_hi,
            trial_hi.vp8_frame.len(),
        );

        // Scale-free fallback: if the narrow q±6 bracket is flat or non-monotonic,
        // try a full-range bracket (1..=100).
        if mu_base.is_none() && (q_lo, q_hi) != (1, 100) {
            let wide_lo = frame.encode_trial_with_recon(1, alpha_plane.as_deref(), stop, &p_lo)?;
            let wide_hi =
                frame.encode_trial_with_recon(100, alpha_plane.as_deref(), stop, &p_hi)?;
            let wlo_fv = make_fv(&wide_lo.recon_packed, input.width, input.height, fmt)?;
            session
                .reset_candidate(&wlo_fv, eval_opts)
                .map_err(map_metric_error)?;
            let (wv_lo, wd_lo, _) = read_current(&session)?;
            let whi_fv = make_fv(&wide_hi.recon_packed, input.width, input.height, fmt)?;
            session
                .reset_candidate(&whi_fv, eval_opts)
                .map_err(map_metric_error)?;
            let (wv_hi, wd_hi, _) = read_current(&session)?;
            mu_base = eval_bracket(
                wv_lo,
                wd_lo,
                wide_lo.vp8_frame.len(),
                wv_hi,
                wd_hi,
                wide_hi.vp8_frame.len(),
            );
        }

        let base_fv = make_fv(&baseline_packed, input.width, input.height, fmt)?;
        session
            .reset_candidate(&base_fv, eval_opts)
            .map_err(map_metric_error)?;

        // If even the wide bracket is flat (e.g. tiny image with constant VP8
        // size or flat metric), derive a scale-free fallback from the baseline's
        // own distortion vs perfect when available and non-zero, or skip RDO
        // cleanly and emit the baseline encode instead of using an arbitrary
        // scale-dependent constant.
        if mu_base.is_none() {
            let (val_base, dir_base, perfect_opt) = read_current(&session)?;
            if let Some(perfect) = perfect_opt {
                let base_loss =
                    (to_distortion(val_base, dir_base) - to_distortion(perfect, dir_base)).max(0.0);
                let base_bits = (base_trial.vp8_frame.len() as f64 * 8.0).max(64.0);
                if base_loss.is_finite() && base_loss > 1e-12 {
                    mu_base = Some(base_loss / (base_bits * 4.0));
                }
            }
        }

        let Some(mu_base) = mu_base else {
            drop(session);
            let (vp8_frame, mut stats) = frame.encode_trial(q, None, stop, progress)?;
            let mut webp = crate::decoder::alloc_util::alloc_with_capacity(
                input.params.alloc_pref,
                false,
                vp8_frame.len().saturating_add(64),
            )
            .map_err(alloc_failed_error)?;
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
            return Ok(PatchRdoResult {
                webp,
                stats,
                patch_probes: 0,
                segment_changes: 0,
                rate_lambda: 0.0,
            });
        };

        (session, mu_base * config.rate_lambda_scale)
    };

    let mb_w = (input.width as usize).div_ceil(16);
    let mut oracle = SessionPatchOracle {
        session,
        score_key: config.score_key(),
        mu,
        stop,
        stock_seg_map: &baseline_seg_map,
        mb_w,
        alpha_plane: alpha_plane.as_deref().map(|a| (a, input.width as usize)),
        baseline_packed: &baseline_packed,
        width: input.width,
        height: input.height,
        probes: 0,
        seg_changes: 0,
        mb_has_any: false,
        mb_best_cost: f64::INFINITY,
        mb_best_bits: f64::INFINITY,
        mb_staged_winner: false,
    };

    let p_main = ScaledProgress::new(progress, 30, 99);
    let (vp8_frame, mut stats) = frame.encode_trial_with_patch_rdo(
        q,
        config.search_options(),
        &mut oracle,
        stop,
        &p_main,
    )?;

    let mut webp = crate::decoder::alloc_util::alloc_with_capacity(
        input.params.alloc_pref,
        false,
        vp8_frame.len().saturating_add(64),
    )
    .map_err(alloc_failed_error)?;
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

    progress
        .on_progress(100)
        .map_err(|e| at!(EncodeError::from(e)))?;

    Ok(PatchRdoResult {
        webp,
        stats,
        patch_probes: oracle.probes,
        segment_changes: oracle.seg_changes,
        rate_lambda: mu,
    })
}
