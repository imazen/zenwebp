//! Segment-based quantization analysis for VP8 encoding.
//!
//! This module provides macroblock-level analysis for adaptive quantization,
//! computing complexity metrics and assigning segments using k-means clustering.
//!
//! ## Module organization
//!
//! - `classifier`: Content type detection for auto-preset selection
//! - `histogram`: DCT coefficient histogram collection (SIMD candidate)
//! - `iterator`: Macroblock iteration for analysis pass
//! - `prediction`: Intra prediction for analysis (SIMD candidate)
//! - `segment`: K-means segment assignment and quantization
//!
//! ## Analysis pipeline
//!
//! 1. For each macroblock, compute DCT histograms using best I16/UV prediction
//! 2. Derive alpha (compressibility) from histogram shape
//! 3. Cluster macroblocks into 1-4 segments using k-means on alpha
//! 4. Compute per-segment quantization based on alpha centers
//!
//! Ported from libwebp src/enc/analysis_enc.c

#![allow(dead_code)]

// Submodules
pub mod classifier;
pub mod histogram;
pub mod iterator;
pub mod prediction;
pub mod segment;

use alloc::vec::Vec;

// Re-exports
pub use classifier::{
    ClassifierDiag, ImageContentType, classify_image_type, classify_image_type_diag,
    content_type_to_tuning,
};
// Offer-taking surface: every signature here names `zenanalyze-api` types only, so
// a host on ANY `zenanalyze` version can drive these by handing in its own `Offer`.
// See `docs/sole-contract.md` in imazen/zenanalyze.
#[cfg(feature = "analyzer")]
pub use classifier::{
    CLASSIFIER_FEATURES, ZenanalyzeDiag, classifier_request, classify_image_type_from_offer,
    classify_image_type_from_owned_offer, decide_bucket_from_diag, decide_bucket_stable,
    diag_from_offer, diag_from_owned_offer, rgba8_to_rgb8,
};
// The self-scanning convenience entries — these run a pass with the `zenanalyze`
// this crate pinned, so the analyzer version is ours rather than the caller's.
// Prefer the offer-taking entries above when a host already ran a pass.
#[cfg(feature = "analyzer")]
pub use classifier::{classify_image_type_rgb8, classify_image_type_rgb8_diag};
pub use histogram::{collect_histogram_bps, forward_dct_4x4};
pub use iterator::AnalysisIterator;
pub use segment::{
    assign_segments_kmeans, compute_segment_quant, compute_segment_quant_libm, smooth_segment_map,
};

//------------------------------------------------------------------------------
// Constants

/// Maximum alpha value for macroblock complexity
pub const MAX_ALPHA: u8 = 255;

/// Alpha scale factor (from libwebp: ALPHA_SCALE = 2 * MAX_ALPHA = 510)
const ALPHA_SCALE: u32 = 2 * MAX_ALPHA as u32;

/// Maximum coefficient threshold for histogram binning (from libwebp)
const MAX_COEFF_THRESH: usize = 31;

/// Number of segments
pub const NUM_SEGMENTS: usize = 4;

/// Number of intra16 modes to test during analysis (DC=0, TM=1)
const MAX_INTRA16_MODE: usize = 2;

/// Number of UV modes to test during analysis (DC=0, TM=1)
const MAX_UV_MODE: usize = 2;

/// Bytes per stride in libwebp's work buffers
const BPS: usize = 32;

/// Offset to Y plane in work buffer
const Y_OFF_ENC: usize = 0;

/// Offset to U plane in work buffer
const U_OFF_ENC: usize = 16;

/// Offset to V plane in work buffer
const V_OFF_ENC: usize = 24;

/// Offsets to each 4x4 block within a BPS-strided buffer
/// Ported from libwebp's VP8DspScan
/// The 0 * BPS expressions are intentional to match libwebp's pattern
#[allow(clippy::erasing_op, clippy::identity_op)]
const VP8_DSP_SCAN: [usize; 24] = [
    // Luma (16 blocks)
    0 + 0 * BPS,
    4 + 0 * BPS,
    8 + 0 * BPS,
    12 + 0 * BPS,
    0 + 4 * BPS,
    4 + 4 * BPS,
    8 + 4 * BPS,
    12 + 4 * BPS,
    0 + 8 * BPS,
    4 + 8 * BPS,
    8 + 8 * BPS,
    12 + 8 * BPS,
    0 + 12 * BPS,
    4 + 12 * BPS,
    8 + 12 * BPS,
    12 + 12 * BPS,
    // U (4 blocks)
    0 + 0 * BPS,
    4 + 0 * BPS,
    0 + 4 * BPS,
    4 + 4 * BPS,
    // V (4 blocks, offset by 8 from U)
    8 + 0 * BPS,
    12 + 0 * BPS,
    8 + 4 * BPS,
    12 + 4 * BPS,
];

/// Mode offsets for I16 predictions in yuv_p buffer
/// Ported from libwebp's VP8I16ModeOffsets
const I16DC16: usize = 0;
const I16TM16: usize = I16DC16 + 16;
#[allow(clippy::identity_op)] // 1 * 16 matches libwebp's pattern (row * block_size * stride)
const I16VE16: usize = 1 * 16 * BPS;
const I16HE16: usize = I16VE16 + 16;

const VP8_I16_MODE_OFFSETS: [usize; 4] = [I16DC16, I16TM16, I16VE16, I16HE16];

/// Mode offsets for chroma predictions in yuv_p buffer
/// Ported from libwebp's VP8UVModeOffsets
const C8DC8: usize = 2 * 16 * BPS;
const C8TM8: usize = C8DC8 + 16;
const C8VE8: usize = 2 * 16 * BPS + 8 * BPS;
const C8HE8: usize = C8VE8 + 16;

const VP8_UV_MODE_OFFSETS: [usize; 4] = [C8DC8, C8TM8, C8VE8, C8HE8];

/// Size of prediction buffer (I16 + Chroma + I4 preds)
const PRED_SIZE_ENC: usize = 32 * BPS + 16 * BPS + 8 * BPS;

/// Size of YUV work buffer
const YUV_SIZE_ENC: usize = BPS * 16;

//------------------------------------------------------------------------------
// DCT histogram

/// DCT histogram result for alpha calculation
/// Ported from libwebp's VP8Histogram struct
#[derive(Default, Clone, Copy)]
pub struct DctHistogram {
    /// Maximum count in any histogram bin
    pub max_value: u32,
    /// Highest bin index with non-zero count
    pub last_non_zero: usize,
}

impl DctHistogram {
    /// Initialize histogram with default values (from libwebp's InitHistogram)
    pub fn new() -> Self {
        Self {
            max_value: 0,
            last_non_zero: 1,
        }
    }

    /// Compute histogram data from a distribution array
    /// Ported from libwebp's VP8SetHistogramData
    #[inline]
    pub fn from_distribution(distribution: &[u32; MAX_COEFF_THRESH + 1]) -> Self {
        let mut max_value: u32 = 0;
        let mut last_non_zero: usize = 1;

        for (k, &count) in distribution.iter().enumerate() {
            if count > 0 {
                if count > max_value {
                    max_value = count;
                }
                last_non_zero = k;
            }
        }

        Self {
            max_value,
            last_non_zero,
        }
    }

    /// Get alpha value from histogram.
    /// Ported from libwebp's GetAlpha (analysis_enc.c).
    ///
    /// Alpha measures the "compressibility" of the block:
    /// - High alpha = many non-zero coefficients relative to max (harder)
    /// - Low alpha (0) = few non-zero coefficients (easier to compress)
    ///
    /// Formula: `ALPHA_SCALE * last_non_zero / max_value`
    pub fn get_alpha(&self) -> i32 {
        if self.max_value <= 1 {
            return 0;
        }
        let value = ALPHA_SCALE * self.last_non_zero as u32 / self.max_value;
        value as i32
    }
}

//------------------------------------------------------------------------------
// Alpha finalization

/// Finalize alpha value by inverting and clipping
/// Ported from libwebp's FinalAlphaValue
#[inline]
fn final_alpha_value(alpha: i32) -> u8 {
    let alpha = MAX_ALPHA as i32 - alpha;
    alpha.clamp(0, MAX_ALPHA as i32) as u8
}

//------------------------------------------------------------------------------
// Main analysis functions

/// Analyze a single macroblock and return (mixed alpha, raw uv_alpha)
/// Ported from libwebp's MBAnalyze
///
/// Returns:
/// - mixed alpha: finalized alpha value combining luma and chroma (for segment assignment)
/// - raw uv_alpha: unfinalized chroma alpha (for UV quant delta computation)
///
/// When `method >= 4`, `sns_strength > 0`, and `cost_model = ZenwebpDefault`,
/// blends in a masking-based alpha from local variance to improve adaptive
/// quantization for textured regions. Disabled under `StrictLibwebpParity`.
/// Returns `(finalized_alpha, raw_uv_alpha, analysis_uv_mode)`. The UV mode is
/// libwebp's `MBAnalyzeBestUVMode` pick (0 = DC, 1 = TM — `MAX_UV_MODE` is 2)
/// and is what libwebp uses verbatim as the chroma mode at m0
/// (`refine_uv_mode = 0`).
pub fn analyze_macroblock(
    it: &mut AnalysisIterator,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
) -> (u8, i32, usize) {
    let (a, uv, mode, _, _) = analyze_macroblock_with_masking(it, method, sns_strength, cost_model);
    (a, uv, mode)
}

fn analyze_macroblock_with_masking(
    it: &mut AnalysisIterator,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
) -> (u8, i32, usize, u8, u8) {
    // libwebp's `MBAnalyze` uses `FastMBAnalyze` at method <= 1, which returns
    // `best_alpha = 0` (it only does the fast DC-variance mode split, not the
    // full per-mode histogram/susceptibility analysis). The full analysis runs
    // only at method >= 2. zenwebp always ran the full luma analysis, so its
    // segmentation histogram — and therefore the k-means centers, segment
    // quantizers, and per-MB segment map — diverged from libwebp at m0/m1
    // (seg_same 38.9% at m0/m1 vs 100% at m2+). Match libwebp's FastMBAnalyze
    // alpha under parity; the tuned default keeps the fuller analysis. A
    // CID22+imazen-26 sweep confirmed the fuller analysis is what makes the
    // tuned m0/m1 tier smaller: the alpha=0 fast path is +4.25% bytes (for
    // +0.92 zsim / -8% time), a size regression on a draft tier whose purpose
    // is minimum size — so the tuned default keeps the fuller analysis and only
    // parity takes the fast path. See benchmarks/tuned_candidates_2026-07-14.md.
    let use_fast = method == 0
        || (method <= 1 && cost_model == crate::encoder::api::CostModel::StrictLibwebpParity);
    let best_alpha = if use_fast {
        0
    } else {
        it.analyze_best_intra16_mode().0
    };
    let (best_uv_alpha, uv_mode) = it.analyze_best_uv_mode();

    // Final susceptibility mix
    let alpha = (3 * best_alpha + best_uv_alpha + 2) >> 2;

    // Blend with masking alpha for perceptual adaptive quantization.
    // Only when method >= 4 AND sns_strength > 0 (user hasn't disabled SNS)
    // AND cost_model is ZenwebpDefault (libwebp parity disables this blend).
    let (alpha, masking, min_act) = if method >= 4
        && sns_strength > 0
        && cost_model == crate::encoder::api::CostModel::ZenwebpDefault
    {
        let (masking, min_act) =
            crate::encoder::psy::compute_masking_and_min_activity(&it.yuv_in[Y_OFF_ENC..], BPS);
        (
            crate::encoder::psy::blend_masking_alpha(alpha, masking, method),
            masking,
            min_act,
        )
    } else {
        (alpha, 128, 128)
    };

    // Finalize: invert and clip
    (
        final_alpha_value(alpha),
        best_uv_alpha,
        uv_mode,
        masking,
        min_act,
    )
}

/// Per-macroblock mode hint from the analysis pass.
///
/// Populated only when `method <= 1`, mirroring libwebp's `FastMBAnalyze`
/// which writes per-MB intra16/intra4 decisions during analysis that the
/// encode pass then consumes via `RefineUsingDistortion(refine_uv_mode=0)`.
///
/// At higher methods (m>=2) the encode pass re-evaluates everything and
/// these hints are irrelevant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MbModeHint {
    /// Use Intra16 with DC prediction (libwebp `VP8SetIntra16Mode(it, 0)`).
    I16Dc,
    /// Use Intra4 with all sub-blocks DC-predicted
    /// (libwebp `VP8SetIntra4Mode(it, all_zeros)`).
    I4AllDc,
}

/// Analysis result containing per-MB alphas and global statistics.
pub struct AnalysisResult {
    /// Per-macroblock alpha values (finalized, for segment assignment)
    pub mb_alphas: Vec<u8>,
    /// Histogram of alpha values
    pub alpha_histogram: [u32; 256],
    /// Average UV alpha across all macroblocks (raw, for UV quant delta)
    /// Range is typically ~30 (bad) to ~100 (ok to decimate UV more).
    pub uv_alpha_avg: i32,
    /// Per-macroblock mode hints (only populated when `method <= 1`).
    ///
    /// `None` means the encoder should run its normal mode-selection path.
    /// `Some(hints)` means the encoder should consume the hints directly,
    /// matching libwebp's `RefineUsingDistortion(try_both_modes=0)` flow.
    pub mb_mode_hints: Option<Vec<MbModeHint>>,
    /// Per-macroblock analysis UV mode (`0` = DC, `1` = TM), same gate as
    /// `mb_mode_hints`. libwebp uses this verbatim as the chroma mode at m0
    /// (`refine_uv_mode = 0`); the m1+ SSE refinement supersedes it.
    pub mb_uv_hints: Option<Vec<u8>>,
}

/// Internal analysis result carrying per-MB perceptual masking stats alongside
/// the public [`AnalysisResult`] without altering its struct-literal layout.
pub(crate) struct FullAnalysisResult {
    pub result: AnalysisResult,
    /// Per-macroblock perceptual masking alpha (`0` = flat/edge/dark, `255` = textured)
    pub mb_masking: Vec<u8>,
    /// Per-macroblock min-4x4-subblock activity (`0` = contains flat/edge-on-smooth, `255` = isotropic texture)
    pub mb_min_activity: Vec<u8>,
}

/// Compute the FastMBAnalyze decision for a single macroblock.
///
/// Ported from libwebp's `FastMBAnalyze` (analysis_enc.c:260). Splits the
/// 16×16 luma block into 16 4×4 sub-blocks, computes per-sub-block DC mean,
/// and uses the variance ratio to pick between Intra16-DC (low variance,
/// flat block) and Intra4-all-DC (high variance, more sub-block detail).
///
/// `quality` is the user-facing 0-100 quality (libwebp `config->quality`).
/// `y_in` is the 16×16 luma source plane in BPS-strided layout
/// (`yuv_in + Y_OFF_ENC` in libwebp).
fn fast_mb_analyze(y_in: &[u8], stride: usize, quality: i32) -> MbModeHint {
    // libwebp threshold: 8 + (17-8)*q/100, ranging from 8 (lowest q) to 17 (highest q).
    // Higher q => higher threshold => more likely to pick I4 (more local detail preserved).
    let q = quality.clamp(0, 100);
    let k_threshold: u64 = 8 + (17 - 8) * q as u64 / 100;

    // Compute 16 per-4×4-block DC sums (each is the sum of all 16 pixels in the 4×4 block).
    // libwebp's `VP8Mean16x4` writes 4 DC values per call (one per 4×4 column in a 4-row strip),
    // and is called 4 times to fill all 16. We compute the same 16 sums directly.
    let mut dc = [0u32; 16];
    for row_blk in 0..4 {
        for col_blk in 0..4 {
            let mut sum: u32 = 0;
            for r in 0..4 {
                let row_base = (row_blk * 4 + r) * stride + col_blk * 4;
                for c in 0..4 {
                    sum += y_in[row_base + c] as u32;
                }
            }
            dc[row_blk * 4 + col_blk] = sum;
        }
    }

    let (mut m, mut m2): (u64, u64) = (0, 0);
    for &d in &dc {
        m += d as u64;
        m2 += (d as u64) * (d as u64);
    }

    // libwebp: `if (kThreshold * m2 < m * m) -> I16-DC, else -> I4-all-DC`
    if k_threshold.saturating_mul(m2) < m.saturating_mul(m) {
        MbModeHint::I16Dc
    } else {
        MbModeHint::I4AllDc
    }
}

/// Run full analysis pass on image and return alpha histogram + per-MB alphas
/// Ported from libwebp's VP8EncAnalyze / DoSegmentsJob
///
/// `method` controls whether perceptual masking is blended into alpha values.
/// `cost_model` selects between zenwebp's perceptual extensions
/// (`ZenwebpDefault`) and strict libwebp parity (`StrictLibwebpParity`,
/// which disables the SATD masking-alpha blend).
///
/// `quality` is the user-facing 0-100 quality, used by `FastMBAnalyze`
/// when `method <= 1` to populate per-MB mode hints.
#[allow(clippy::too_many_arguments)]
pub fn analyze_image(
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
) -> AnalysisResult {
    // Default behavior: collect FastMBAnalyze hints whenever libwebp would
    // (method <= 1). Internal callers that already know the hints will be
    // discarded (e.g. partition_limit will force I16-only) should call
    // `analyze_image_with_hint_gate` directly to skip the per-MB DC sums.
    analyze_image_with_hint_gate(
        y_src,
        u_src,
        v_src,
        width,
        height,
        y_stride,
        uv_stride,
        method,
        sns_strength,
        cost_model,
        quality,
        method <= 1,
    )
}

/// Internal variant of [`analyze_image`] that lets the caller force-disable
/// FastMBAnalyze hint collection.
///
/// `collect_mode_hints` overrides the default `method <= 1` decision. Setting
/// it to `false` skips the per-MB 4×4-block DC sums that feed `fast_mb_analyze`.
/// Useful when `partition_limit >= 100` will force I16-only mode selection
/// regardless of the hint, so collecting it would be wasted work.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_image_with_hint_gate(
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
    collect_mode_hints: bool,
) -> AnalysisResult {
    analyze_image_cancellable(
        y_src,
        u_src,
        v_src,
        width,
        height,
        y_stride,
        uv_stride,
        method,
        sns_strength,
        cost_model,
        quality,
        collect_mode_hints,
        None,
    )
    .expect("infallible when stop is None")
    .result
}

/// Cancellable variant of [`analyze_image_with_hint_gate`].
///
/// When `stop` is `None` (the default `Unstoppable` fast path), zero
/// cancellation checks run in the macroblock loop. When `Some(stop)`, polls
/// every 16 macroblocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_image_cancellable(
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
    collect_mode_hints: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<FullAnalysisResult, enough::StopReason> {
    let mut it = AnalysisIterator::new(width, height);
    it.reset();

    let total_mbs = it.mb_w * it.mb_h;
    let mut mb_alphas = Vec::with_capacity(total_mbs);
    let mut mb_masking = Vec::with_capacity(total_mbs);
    let mut mb_min_activity = Vec::with_capacity(total_mbs);
    let mut alpha_histogram = [0u32; 256];
    let mut uv_alpha_sum: i64 = 0;

    let mut mb_mode_hints: Vec<MbModeHint> = if collect_mode_hints {
        Vec::with_capacity(total_mbs)
    } else {
        Vec::new()
    };
    let mut mb_uv_hints: Vec<u8> = if collect_mode_hints {
        Vec::with_capacity(total_mbs)
    } else {
        Vec::new()
    };

    let mut mb_idx = 0usize;
    #[cfg(target_arch = "x86_64")]
    if let Some(token) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
        uv_alpha_sum = analyze_image_loop_v3(
            token,
            &mut it,
            y_src,
            u_src,
            v_src,
            y_stride,
            uv_stride,
            method,
            sns_strength,
            cost_model,
            quality,
            collect_mode_hints,
            stop,
            &mut mb_mode_hints,
            &mut mb_uv_hints,
            &mut mb_alphas,
            &mut mb_masking,
            &mut mb_min_activity,
            &mut alpha_histogram,
        )?;
    } else {
        loop {
            if let Some(s) = stop
                && (mb_idx & 15) == 0
            {
                s.check()?;
            }
            mb_idx += 1;

            it.import(y_src, u_src, v_src, y_stride, uv_stride);

            if collect_mode_hints {
                let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
                mb_mode_hints.push(hint);
            }

            let (alpha, uv_alpha, uv_mode, masking, min_act) =
                analyze_macroblock_with_masking(&mut it, method, sns_strength, cost_model);
            if collect_mode_hints {
                mb_uv_hints.push(uv_mode as u8);
            }
            mb_alphas.push(alpha);
            mb_masking.push(masking);
            mb_min_activity.push(min_act);
            alpha_histogram[alpha as usize] += 1;
            uv_alpha_sum += uv_alpha as i64;

            if !it.next() {
                break;
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(token) = <archmage::NeonToken as archmage::SimdToken>::summon() {
        uv_alpha_sum = analyze_image_loop_neon(
            token,
            &mut it,
            y_src,
            u_src,
            v_src,
            y_stride,
            uv_stride,
            method,
            sns_strength,
            cost_model,
            quality,
            collect_mode_hints,
            stop,
            &mut mb_mode_hints,
            &mut mb_uv_hints,
            &mut mb_alphas,
            &mut mb_masking,
            &mut mb_min_activity,
            &mut alpha_histogram,
        )?;
    } else {
        loop {
            if let Some(s) = stop
                && (mb_idx & 15) == 0
            {
                s.check()?;
            }
            mb_idx += 1;

            it.import(y_src, u_src, v_src, y_stride, uv_stride);

            if collect_mode_hints {
                let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
                mb_mode_hints.push(hint);
            }

            let (alpha, uv_alpha, uv_mode, masking, min_act) =
                analyze_macroblock_with_masking(&mut it, method, sns_strength, cost_model);
            if collect_mode_hints {
                mb_uv_hints.push(uv_mode as u8);
            }
            mb_alphas.push(alpha);
            mb_masking.push(masking);
            mb_min_activity.push(min_act);
            alpha_histogram[alpha as usize] += 1;
            uv_alpha_sum += uv_alpha as i64;

            if !it.next() {
                break;
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(token) = <archmage::Wasm128Token as archmage::SimdToken>::summon() {
        uv_alpha_sum = analyze_image_loop_wasm128(
            token,
            &mut it,
            y_src,
            u_src,
            v_src,
            y_stride,
            uv_stride,
            method,
            sns_strength,
            cost_model,
            quality,
            collect_mode_hints,
            stop,
            &mut mb_mode_hints,
            &mut mb_uv_hints,
            &mut mb_alphas,
            &mut mb_masking,
            &mut mb_min_activity,
            &mut alpha_histogram,
        )?;
    } else {
        loop {
            if let Some(s) = stop
                && (mb_idx & 15) == 0
            {
                s.check()?;
            }
            mb_idx += 1;

            it.import(y_src, u_src, v_src, y_stride, uv_stride);

            if collect_mode_hints {
                let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
                mb_mode_hints.push(hint);
            }

            let (alpha, uv_alpha, uv_mode, masking, min_act) =
                analyze_macroblock_with_masking(&mut it, method, sns_strength, cost_model);
            if collect_mode_hints {
                mb_uv_hints.push(uv_mode as u8);
            }
            mb_alphas.push(alpha);
            mb_masking.push(masking);
            mb_min_activity.push(min_act);
            alpha_histogram[alpha as usize] += 1;
            uv_alpha_sum += uv_alpha as i64;

            if !it.next() {
                break;
            }
        }
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        if let Some(s) = stop
            && (mb_idx & 15) == 0
        {
            s.check()?;
        }
        mb_idx += 1;

        it.import(y_src, u_src, v_src, y_stride, uv_stride);

        if collect_mode_hints {
            let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
            mb_mode_hints.push(hint);
        }

        let (alpha, uv_alpha, uv_mode, masking, min_act) =
            analyze_macroblock_with_masking(&mut it, method, sns_strength, cost_model);
        if collect_mode_hints {
            mb_uv_hints.push(uv_mode as u8);
        }
        mb_alphas.push(alpha);
        mb_masking.push(masking);
        mb_min_activity.push(min_act);
        alpha_histogram[alpha as usize] += 1;
        uv_alpha_sum += uv_alpha as i64;

        if !it.next() {
            break;
        }
    }

    // Compute average UV alpha (matching libwebp's enc->uv_alpha = sum / total_mb)
    let uv_alpha_avg = if total_mbs > 0 {
        (uv_alpha_sum / total_mbs as i64) as i32
    } else {
        64 // MID_ALPHA default
    };

    Ok(FullAnalysisResult {
        result: AnalysisResult {
            mb_alphas,
            alpha_histogram,
            uv_alpha_avg,
            mb_mode_hints: if collect_mode_hints {
                Some(mb_mode_hints)
            } else {
                None
            },
            mb_uv_hints: if collect_mode_hints {
                Some(mb_uv_hints)
            } else {
                None
            },
        },
        mb_masking,
        mb_min_activity,
    })
}

/// Hoisted AVX2 analysis loop: enters `#[arcane]` once per image instead of
/// 6× per macroblock (`pred_luma16_tm`, `pred_chroma8_tm`, 4× `collect_histogram`).
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn analyze_image_loop_v3(
    token: archmage::X64V3Token,
    it: &mut AnalysisIterator,
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
    collect_mode_hints: bool,
    stop: Option<&dyn enough::Stop>,
    mb_mode_hints: &mut Vec<MbModeHint>,
    mb_uv_hints: &mut Vec<u8>,
    mb_alphas: &mut Vec<u8>,
    mb_masking: &mut Vec<u8>,
    mb_min_activity: &mut Vec<u8>,
    alpha_histogram: &mut [u32; 256],
) -> Result<i64, enough::StopReason> {
    let use_fast = method == 0
        || (method <= 1 && cost_model == crate::encoder::api::CostModel::StrictLibwebpParity);
    let use_masking = method >= 4
        && sns_strength > 0
        && cost_model == crate::encoder::api::CostModel::ZenwebpDefault;
    let mut uv_alpha_sum: i64 = 0;
    let mut mb_idx = 0usize;

    loop {
        if let Some(s) = stop
            && (mb_idx & 15) == 0
        {
            s.check()?;
        }
        mb_idx += 1;

        it.import(y_src, u_src, v_src, y_stride, uv_stride);

        if collect_mode_hints {
            let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
            mb_mode_hints.push(hint);
        }

        let best_alpha = if use_fast {
            0
        } else {
            it.analyze_best_intra16_mode_v3(token).0
        };
        let (best_uv_alpha, uv_mode) = it.analyze_best_uv_mode_v3(token);

        let mixed = (3 * best_alpha + best_uv_alpha + 2) >> 2;
        let (alpha_pre, masking, min_act) = if use_masking {
            let (masking, min_act) =
                crate::encoder::psy::compute_masking_and_min_activity(&it.yuv_in[Y_OFF_ENC..], BPS);
            (
                crate::encoder::psy::blend_masking_alpha(mixed, masking, method),
                masking,
                min_act,
            )
        } else {
            (mixed, 128, 128)
        };
        let alpha = final_alpha_value(alpha_pre);

        if collect_mode_hints {
            mb_uv_hints.push(uv_mode as u8);
        }
        mb_alphas.push(alpha);
        mb_masking.push(masking);
        mb_min_activity.push(min_act);
        alpha_histogram[alpha as usize] += 1;
        uv_alpha_sum += best_uv_alpha as i64;

        if !it.next() {
            break;
        }
    }

    Ok(uv_alpha_sum)
}

/// Hoisted NEON analysis loop: enters `#[arcane]` once per image instead of
/// 6× per macroblock (`pred_luma16_tm`, `pred_chroma8_tm`, 4× `collect_histogram`).
#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn analyze_image_loop_neon(
    token: archmage::NeonToken,
    it: &mut AnalysisIterator,
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
    collect_mode_hints: bool,
    stop: Option<&dyn enough::Stop>,
    mb_mode_hints: &mut Vec<MbModeHint>,
    mb_uv_hints: &mut Vec<u8>,
    mb_alphas: &mut Vec<u8>,
    mb_masking: &mut Vec<u8>,
    mb_min_activity: &mut Vec<u8>,
    alpha_histogram: &mut [u32; 256],
) -> Result<i64, enough::StopReason> {
    let use_fast = method == 0
        || (method <= 1 && cost_model == crate::encoder::api::CostModel::StrictLibwebpParity);
    let use_masking = method >= 4
        && sns_strength > 0
        && cost_model == crate::encoder::api::CostModel::ZenwebpDefault;
    let mut uv_alpha_sum: i64 = 0;
    let mut mb_idx = 0usize;

    loop {
        if let Some(s) = stop
            && (mb_idx & 15) == 0
        {
            s.check()?;
        }
        mb_idx += 1;

        it.import(y_src, u_src, v_src, y_stride, uv_stride);

        if collect_mode_hints {
            let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
            mb_mode_hints.push(hint);
        }

        let best_alpha = if use_fast {
            0
        } else {
            it.analyze_best_intra16_mode_neon(token).0
        };
        let (best_uv_alpha, uv_mode) = it.analyze_best_uv_mode_neon(token);

        let mixed = (3 * best_alpha + best_uv_alpha + 2) >> 2;
        let (alpha_pre, masking, min_act) = if use_masking {
            let (masking, min_act) =
                crate::encoder::psy::compute_masking_and_min_activity(&it.yuv_in[Y_OFF_ENC..], BPS);
            (
                crate::encoder::psy::blend_masking_alpha(mixed, masking, method),
                masking,
                min_act,
            )
        } else {
            (mixed, 128, 128)
        };
        let alpha = final_alpha_value(alpha_pre);

        if collect_mode_hints {
            mb_uv_hints.push(uv_mode as u8);
        }
        mb_alphas.push(alpha);
        mb_masking.push(masking);
        mb_min_activity.push(min_act);
        alpha_histogram[alpha as usize] += 1;
        uv_alpha_sum += best_uv_alpha as i64;

        if !it.next() {
            break;
        }
    }

    Ok(uv_alpha_sum)
}

/// Hoisted WASM128 analysis loop: enters `#[arcane]` once per image instead of
/// 6× per macroblock (`pred_luma16_tm`, `pred_chroma8_tm`, 4× `collect_histogram`).
#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn analyze_image_loop_wasm128(
    token: archmage::Wasm128Token,
    it: &mut AnalysisIterator,
    y_src: &[u8],
    u_src: &[u8],
    v_src: &[u8],
    y_stride: usize,
    uv_stride: usize,
    method: u8,
    sns_strength: u8,
    cost_model: crate::encoder::api::CostModel,
    quality: i32,
    collect_mode_hints: bool,
    stop: Option<&dyn enough::Stop>,
    mb_mode_hints: &mut Vec<MbModeHint>,
    mb_uv_hints: &mut Vec<u8>,
    mb_alphas: &mut Vec<u8>,
    mb_masking: &mut Vec<u8>,
    mb_min_activity: &mut Vec<u8>,
    alpha_histogram: &mut [u32; 256],
) -> Result<i64, enough::StopReason> {
    let use_fast = method == 0
        || (method <= 1 && cost_model == crate::encoder::api::CostModel::StrictLibwebpParity);
    let use_masking = method >= 4
        && sns_strength > 0
        && cost_model == crate::encoder::api::CostModel::ZenwebpDefault;
    let mut uv_alpha_sum: i64 = 0;
    let mut mb_idx = 0usize;

    loop {
        if let Some(s) = stop
            && (mb_idx & 15) == 0
        {
            s.check()?;
        }
        mb_idx += 1;

        it.import(y_src, u_src, v_src, y_stride, uv_stride);

        if collect_mode_hints {
            let hint = fast_mb_analyze(&it.yuv_in[Y_OFF_ENC..], BPS, quality);
            mb_mode_hints.push(hint);
        }

        let best_alpha = if use_fast {
            0
        } else {
            it.analyze_best_intra16_mode_wasm128(token).0
        };
        let (best_uv_alpha, uv_mode) = it.analyze_best_uv_mode_wasm128(token);

        let mixed = (3 * best_alpha + best_uv_alpha + 2) >> 2;
        let (alpha_pre, masking, min_act) = if use_masking {
            let (masking, min_act) =
                crate::encoder::psy::compute_masking_and_min_activity(&it.yuv_in[Y_OFF_ENC..], BPS);
            (
                crate::encoder::psy::blend_masking_alpha(mixed, masking, method),
                masking,
                min_act,
            )
        } else {
            (mixed, 128, 128)
        };
        let alpha = final_alpha_value(alpha_pre);

        if collect_mode_hints {
            mb_uv_hints.push(uv_mode as u8);
        }
        mb_alphas.push(alpha);
        mb_masking.push(masking);
        mb_min_activity.push(min_act);
        alpha_histogram[alpha as usize] += 1;
        uv_alpha_sum += best_uv_alpha as i64;

        if !it.next() {
            break;
        }
    }

    Ok(uv_alpha_sum)
}

#[cfg(feature = "analyzer")]
pub(crate) fn analyzer_preset_tuning(
    content: ImageContentType,
) -> (super::Preset, (u8, u8, u8, u8)) {
    use super::Preset;
    let preset = match content {
        ImageContentType::Photo => Preset::Photo,
        ImageContentType::Drawing | ImageContentType::Text => Preset::Default,
        ImageContentType::Icon => Preset::Icon,
    };
    (preset, content_type_to_tuning(content))
}
