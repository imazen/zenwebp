//! VP8 lossy encoder implementation.
//!
//! This module provides DCT-based lossy compression for WebP images,
//! compatible with the VP8 intra-frame format.
//!
//! ## Module organization
//!
//! - `header`: VP8 bitstream header encoding
//! - `mode_selection`: Intra mode selection (I4, I16, UV) with RD optimization
//! - `prediction`: Block prediction generation
//! - residuals: Token buffer and coefficient encoding
//!
//! ## Encoding pipeline
//!
//! 1. **Color conversion**: RGB → YUV420 (with optional sharp YUV)
//! 2. **Analysis pass**: Compute per-MB complexity (alpha) for segmentation
//! 3. **Segmentation**: K-means clustering assigns MBs to 1-4 quantization segments
//! 4. **Mode selection**: For each MB, choose best prediction mode via RD cost
//! 5. **Transform & quantize**: DCT + quantization + optional trellis optimization
//! 6. **Entropy coding**: Arithmetic coding of residual coefficients
//! 7. **Loop filter**: Deblocking filter parameters computed for decoder
//!
//! ## Quality settings
//!
//! The encoder supports quality 0-100 (like JPEG), with method levels 0-6
//! controlling the speed/quality trade-off:
//! - Methods 0-2: Fast, basic mode selection
//! - Methods 3-4: Better mode decisions, perceptual optimizations
//! - Methods 5-6: Exhaustive search, trellis quantization

use alloc::vec;
use alloc::vec::Vec;
use archmage::prelude::*;
use core::mem;

#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use super::analysis::analyze_image_cancellable;
use super::api::EncodeError;
use super::api::PixelLayout;
use super::arithmetic::ArithmeticEncoder;
use super::cost::{
    LevelCosts, ProbaStats, assign_segments_kmeans, classify_image_type, compute_segment_quant,
    content_type_to_tuning,
};
use super::search::{BracketedSearch, ScaledProgress};
use super::vec_writer::VecWriter;
use crate::common::prediction::*;
use crate::common::types::Frame;
use crate::common::types::*;
// VP8_AC_TABLE2 is pulled in via the `common::types::*` glob above so the
// decoder can share the same definition without depending on the encoder.
// convert_image_sharp_yuv_with_config_strided_bytes is called via full path below
use crate::decoder::yuv::convert_image_y_strided_bytes;

mod header;
pub(crate) mod mode_selection;
mod prediction;
mod residuals;

//------------------------------------------------------------------------------
// Quality to quantization index mapping
//
// Use centralized functions from fast_math module

use super::fast_math::quality_to_quant_index;

/// Running totals threaded through a single encoding-pass row loop.
///
/// Kept on the stack of [`Vp8Encoder::encode_image`] so the per-row helper
/// ([`Vp8Encoder::encode_mb_row`]) and per-MB helper
/// ([`Vp8Encoder::encode_macroblock`]) can mutate the same accumulators
/// without threading 8 distinct `&mut` references.
///
/// The fields mirror the per-pass locals that used to live inline in
/// `encode_image` (`total_mb`, `skip_mb`, `block_count_i4`, `block_count_i16`,
/// `sse_y/u/v`, `refresh_countdown`); after each pass the orchestrator copies
/// them back out so the existing post-pass code path keeps the same shape.
struct MbRowState {
    total_mb: u32,
    skip_mb: u32,
    block_count_i4: u32,
    block_count_i16: u32,
    sse_y: u64,
    sse_u: u64,
    sse_v: u64,
    refresh_countdown: i32,
}

/// Quality-independent segment analysis cached across multi-trial search passes
/// (`target_size`, `target_psnr`, and `zenpsy-api` perceptual targeting).
struct CachedSegmentAnalysis {
    centers: [u8; 4],
    mid_alpha: i32,
    segment_map: Vec<u8>,
    mb_alphas: Vec<u8>,
    /// Precomputed open-loop trellis lambda scale (`256 = 1.0x`) for
    /// `ZenwebpDefault` at `method >= 5 && sns_strength > 0`; empty otherwise.
    openloop_lambda_scale: Vec<u16>,
    uv_alpha_avg: i32,
    /// Resolved `(sns_strength, filter_strength, filter_sharpness, num_segments)`
    /// when `Preset::Auto` classified the YUV frame.
    auto_tuning: Option<(u8, u8, u8, u8)>,
}

//------------------------------------------------------------------------------
// SSE (Sum of Squared Errors) distortion functions
//
// These measure the distortion between source and predicted blocks.
// Lower SSE = better prediction = less data to encode.

/// Compute SSE for a 16x16 luma block within bordered prediction buffer
/// Compares source YUV data against predicted block with border
#[inline]
pub(crate) fn sse_16x16_luma(
    src_y: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; LUMA_BLOCK_SIZE],
) -> u32 {
    incant!(
        sse_16x16_luma_dispatch(src_y, src_width, mbx, mby, pred),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn sse_16x16_luma_dispatch_v3(
    _token: X64V3Token,
    src_y: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; LUMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_sse::sse_16x16_luma_sse2(_token, src_y, src_width, mbx, mby, pred)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sse_16x16_luma_dispatch_neon(
    token: NeonToken,
    src_y: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; LUMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_neon::sse_16x16_luma_neon(token, src_y, src_width, mbx, mby, pred)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn sse_16x16_luma_dispatch_wasm128(
    token: Wasm128Token,
    src_y: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; LUMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_wasm::sse_16x16_luma_wasm(token, src_y, src_width, mbx, mby, pred)
}

#[inline(always)]
fn sse_16x16_luma_dispatch_scalar(
    _token: ScalarToken,
    src_y: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; LUMA_BLOCK_SIZE],
) -> u32 {
    let mut sse = 0u32;
    let src_base = mby * 16 * src_width + mbx * 16;
    for y in 0..16 {
        let src_row = src_base + y * src_width;
        let pred_row = (y + 1) * LUMA_STRIDE + 1;
        for x in 0..16 {
            let diff = i32::from(src_y[src_row + x]) - i32::from(pred[pred_row + x]);
            sse += (diff * diff) as u32;
        }
    }
    sse
}

/// Compute SSE for an 8x8 chroma block within bordered prediction buffer
#[inline]
pub(crate) fn sse_8x8_chroma(
    src_uv: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; CHROMA_BLOCK_SIZE],
) -> u32 {
    incant!(
        sse_8x8_chroma_dispatch(src_uv, src_width, mbx, mby, pred),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn sse_8x8_chroma_dispatch_v3(
    _token: X64V3Token,
    src_uv: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; CHROMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_sse::sse_8x8_chroma_sse2(_token, src_uv, src_width, mbx, mby, pred)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn sse_8x8_chroma_dispatch_neon(
    token: NeonToken,
    src_uv: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; CHROMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_neon::sse_8x8_chroma_neon(token, src_uv, src_width, mbx, mby, pred)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn sse_8x8_chroma_dispatch_wasm128(
    token: Wasm128Token,
    src_uv: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; CHROMA_BLOCK_SIZE],
) -> u32 {
    crate::common::simd_wasm::sse_8x8_chroma_wasm(token, src_uv, src_width, mbx, mby, pred)
}

#[inline(always)]
fn sse_8x8_chroma_dispatch_scalar(
    _token: ScalarToken,
    src_uv: &[u8],
    src_width: usize,
    mbx: usize,
    mby: usize,
    pred: &[u8; CHROMA_BLOCK_SIZE],
) -> u32 {
    let mut sse = 0u32;
    let src_base = mby * 8 * src_width + mbx * 8;
    for y in 0..8 {
        let src_row = src_base + y * src_width;
        let pred_row = (y + 1) * CHROMA_STRIDE + 1;
        for x in 0..8 {
            let diff = i32::from(src_uv[src_row + x]) - i32::from(pred[pred_row + x]);
            sse += (diff * diff) as u32;
        }
    }
    sse
}

// currently in decoder it actually stores this information on the macroblock but that's confusing
// because it doesn't update the macroblock, just the complexity values as we decode
// this is used as the complexity per 13.3 in the decoder
#[derive(Clone, Copy, Default)]
struct Complexity {
    y2: u8,
    y: [u8; 4],
    u: [u8; 2],
    v: [u8; 2],
}

#[derive(Default)]
struct QuantizationIndices {
    yac_abs: u8,
    ydc_delta: Option<i8>,
    y2dc_delta: Option<i8>,
    y2ac_delta: Option<i8>,
    uvdc_delta: Option<i8>,
    uvac_delta: Option<i8>,
}

/// TODO: Consider merging this with the MacroBlock from the decoder
#[derive(Clone, Copy, Default)]
struct MacroblockInfo {
    luma_mode: LumaMode,
    // note ideally this would be on LumaMode::B
    // since that it's where it's valid but need to change the decoder to
    // work with that as well
    luma_bpred: Option<[IntraMode; 16]>,
    chroma_mode: ChromaMode,
    // whether the macroblock uses custom segment values
    // if None, will use the frame level values
    segment_id: Option<usize>,

    coeffs_skipped: bool,

    /// Winning-mode distortion `D` (source-vs-reconstruction SSE) for I16
    /// macroblocks. `None` for I4 mode (LumaMode::B). Threaded from
    /// `pick_best_intra16` / `pick_intra16_fast_dc` via
    /// `choose_macroblock_info`. Consumed by the `store_max_delta` call
    /// site to gate `max_edge_per_segment` updates on `D > segment.min_disto`,
    /// matching libwebp's `quant_enc.c:1111` per-MB filter-strength gate
    /// (issue #44).
    intra16_d: Option<u32>,
    /// The I16 CANDIDATE's Y2 (zigzag) and blocky flag, retained even when I4
    /// wins the macroblock.
    ///
    /// libwebp runs `StoreMaxDelta` at the end of `PickBestIntra16`
    /// (`quant_enc.c:1035`), i.e. BEFORE `PickBestIntra4` can override the mode:
    ///
    /// ```c
    /// if ((rd->nz & 0x100ffff) == 0x1000000 && rd->D > dqm->min_disto) {
    ///   StoreMaxDelta(dqm, rd->y_dc_levels);
    /// }
    /// ```
    ///
    /// So a macroblock whose I16 candidate is blocky-and-high-distortion feeds
    /// `max_edge` even if it is finally emitted as I4. zenwebp used to gate that
    /// on the FINAL mode (`!is_i4`) and drop `intra16_d` for I4 macroblocks,
    /// which under-counted `max_edge` and left the segment's loop-filter level
    /// un-bumped. Measured on CID22 382297 q5/m4/sns50/flt60/segs4: one missed
    /// macroblock put `max_edge[1]` at 1 instead of 2, so segment 1's filter
    /// level came out 29 where libwebp writes 55 — a header-field divergence
    /// with every mode decision otherwise identical. (#38)
    ///
    /// `intra16_cand_d` is the I16 CANDIDATE's raw distortion (unlike
    /// `intra16_d`, which is the WINNING mode's and is None for I4). It is what
    /// libwebp's `rd->D > dqm->min_disto` half of the gate compares.
    intra16_cand_d: u32,
    intra16_y2_zz: [i16; 16],
    intra16_blocky: bool,
}

/// Space-joined level list for the LEVFINAL debug dump (#38).
#[cfg(feature = "__mode_debug")]
fn fmt_levels(levels: &[i16; 16]) -> alloc::string::String {
    use core::fmt::Write as _;
    let mut s = alloc::string::String::new();
    for v in levels {
        let _ = write!(s, " {v}");
    }
    s
}

/// Quantized zigzag coefficients for a macroblock, stored for multi-pass encoding.
/// libwebp stores quantized coefficients from pass 1 and reuses them in pass 2+.
/// These are the final quantized values (post-trellis if applicable), ready for
/// direct token recording without re-quantization.
#[derive(Clone)]
struct QuantizedMbCoeffs {
    /// Y2 DC transform coefficients (16 values), only used for I16 mode
    y2_zigzag: [i16; 16],
    /// Y1 block coefficients (16 blocks × 16 values), zigzag order
    y1_zigzag: [[i16; 16]; 16],
    /// U block coefficients (4 blocks × 16 values), zigzag order
    u_zigzag: [[i16; 16]; 4],
    /// V block coefficients (4 blocks × 16 values), zigzag order
    v_zigzag: [[i16; 16]; 4],
}

impl QuantizedMbCoeffs {
    /// Check if all coefficients are zero from direct references (avoids
    /// copying 800 bytes into a `QuantizedMbCoeffs` temporary).
    #[inline]
    fn is_all_zero_parts(
        is_i4: bool,
        first_coeff_y1: usize,
        y2_zigzag: &[i16; 16],
        y1_zigzag: &[[i16; 16]; 16],
        u_zigzag: &[[i16; 16]; 4],
        v_zigzag: &[[i16; 16]; 4],
    ) -> bool {
        let mut acc: u32 = 0;
        if !is_i4 {
            for &c in y2_zigzag {
                acc |= c as u32;
            }
        }
        for block in y1_zigzag {
            for &c in &block[first_coeff_y1..] {
                acc |= c as u32;
            }
        }
        for block in u_zigzag {
            for &c in block {
                acc |= c as u32;
            }
        }
        for block in v_zigzag {
            for &c in block {
                acc |= c as u32;
            }
        }
        acc == 0
    }

    /// Check if all coefficients are zero (for skip detection).
    /// Uses bitwise OR accumulator — faster than iterating with early-exit
    /// because it avoids branch mispredictions on the common non-zero case.
    #[inline]
    fn is_all_zero(&self, is_i4: bool, first_coeff_y1: usize) -> bool {
        Self::is_all_zero_parts(
            is_i4,
            first_coeff_y1,
            &self.y2_zigzag,
            &self.y1_zigzag,
            &self.u_zigzag,
            &self.v_zigzag,
        )
    }

    /// Returns true if this MB matches libwebp's "blocky I16" gating
    /// condition for `StoreMaxDelta` (`quant_enc.c:1111`):
    /// Y2 has any nonzero AND all 16 Y1 AC coefficients are zero.
    /// In libwebp's `nz` mask this is `(nz & 0x100ffff) == 0x1000000`.
    /// Caller must already know the MB is I16 (Y2 only exists then).
    #[inline]
    fn is_blocky_i16(&self) -> bool {
        // Y1 AC = positions 1..16 of every Y1 block (DC is position 0).
        let mut y1_ac_acc: u32 = 0;
        for block in &self.y1_zigzag {
            for &c in &block[1..16] {
                y1_ac_acc |= c as u32;
            }
        }
        if y1_ac_acc != 0 {
            return false;
        }
        let mut y2_acc: u32 = 0;
        for &c in &self.y2_zigzag {
            y2_acc |= c as u32;
        }
        y2_acc != 0
    }
}

struct Vp8Encoder<'a> {
    writer: &'a mut Vec<u8>,
    frame: Frame,
    /// The encoder for the macroblock headers and the compressed frame header
    encoder: ArithmeticEncoder,
    segments: [Segment; MAX_SEGMENTS],
    segments_enabled: bool,
    segments_update_map: bool,
    segment_tree_probs: [Prob; 3],
    /// Segment ID for each macroblock (mb_width * mb_height)
    segment_map: Vec<u8>,
    /// Per-MB FastMBAnalyze hints (only populated when `method <= 1`).
    /// When `Some`, `choose_macroblock_info` consumes hints directly to skip
    /// full RD mode evaluation, mirroring libwebp's `RefineUsingDistortion`
    /// flow at m0/m1. Empty for higher methods.
    fast_mb_hints: Vec<crate::encoder::analysis::MbModeHint>,
    /// Per-MB analysis UV mode (0 = DC, 1 = TM), populated alongside
    /// `fast_mb_hints`. Consumed at m0 under `StrictLibwebpParity` where
    /// libwebp leaves the chroma mode at the analysis pick (`refine_uv_mode`
    /// is 0). Empty otherwise.
    fast_mb_uv_hints: Vec<u8>,

    macroblock_no_skip_coeff: Option<u8>,
    quantization_indices: QuantizationIndices,

    token_probs: TokenProbTables,
    /// Token statistics for adaptive probability updates
    proba_stats: ProbaStats,
    /// libwebp `fast_probe` (StatLoop, `frame_enc.c`): at method 0 the
    /// stats-collection pass records residuals over only the first
    /// `nb_mbs>>2` (or 50 if the frame has ≤200 MBs) macroblocks, and the
    /// emitted coefficient probabilities are finalized from that subset. When
    /// `Some(limit)` — set under `StrictLibwebpParity` at method 0 — snapshot
    /// `proba_stats` after `limit` MBs and derive the emitted probabilities
    /// from the snapshot, matching libwebp. `None` records the whole frame
    /// (the tuned default, and every method ≥ 1).
    fast_probe_stat_limit: Option<usize>,
    /// Frozen copy of `proba_stats` taken at the `fast_probe_stat_limit`
    /// boundary; `compute_updated_probabilities` reads this instead of the
    /// full-frame `proba_stats` when present.
    fast_probe_snapshot: Option<ProbaStats>,
    /// `skip_mb` frozen at the same `fast_probe_stat_limit` boundary. libwebp
    /// counts `nb_skip` in `OneStatPass` over only the stats subset (m0
    /// `fast_probe`), while `FinalizeSkipProba` divides by the FULL frame —
    /// so at m0 the skip probability must come from the subset count.
    /// `None` when the subset never closed (m1/m2, frames smaller than the
    /// limit, tuned default): use the full-frame `skip_mb`. (#38)
    fast_probe_skip_count: Option<u32>,
    /// Updated probabilities computed from statistics
    updated_probs: Option<TokenProbTables>,
    /// Precomputed level costs for coefficient cost estimation
    level_costs: LevelCosts,
    /// Whether to use trellis quantization for better RD optimization
    do_trellis: bool,
    /// Whether to use trellis during mode selection (RD_OPT_TRELLIS_ALL, method >= 6)
    do_trellis_i4_mode: bool,
    /// Whether to use chroma error diffusion to reduce banding
    do_error_diffusion: bool,
    /// Encoding method (0-6): 0=fastest, 6=best quality
    method: u8,
    /// Spatial noise shaping strength (0-100)
    sns_strength: u8,
    /// Preprocessing options. Matches libwebp's `WebPConfig::preprocessing`.
    /// Default `Preprocessing::none()` (off), matching libwebp's default.
    smooth_segment_map: bool,
    /// Cost model selection (mode selection + trellis). Default
    /// `ZenwebpDefault` enables perceptual extensions per method level;
    /// `StrictLibwebpParity` disables them.
    cost_model: super::api::CostModel,
    /// Run a stat-collection pre-pass (m4 only — m5/m6 already saturate).
    /// Default `false`. Set via `LossyConfig::with_multi_pass_stats(true)`.
    multi_pass_stats: bool,
    /// libwebp's `enc->do_search` — `(target_size > 0 || target_PSNR > 0)`
    /// (`webp_enc.c:118`). It disables `StatLoop`'s `fast_probe`, so the m0/m3
    /// stats pass covers the whole frame instead of a subset. zen drives target
    /// search from an outer loop (`encode_with_quality_search`), which re-runs
    /// this encoder per q, so the inner encode has no notion of the search on
    /// its own — this field carries it in. Only read under
    /// `StrictLibwebpParity`. (#38)
    do_search: bool,
    /// Per-segment additive quant_index offsets applied AFTER
    /// `compute_segment_quant`'s SNS modulation. `None` (default) leaves
    /// segments untouched. Crate-internal hook for `target_zensim`'s
    /// per-segment correction pass.
    segment_quant_overrides: Option<[i8; 4]>,
    /// Optional per-MB fixed-point 8.8 lambda multiplier (`256 = 1.0x`) from
    /// [`zenpsy_api`] spatial RDO guidance. Empty means uniform `1.0x` (zero cost).
    mb_lambda_scale: Vec<u16>,
    /// Optional per-MB alpha bias (`-80..=80`) added to DCT `mb_alphas` before
    /// k-means segment assignment for spatial RDO guidance.
    mb_alpha_bias: Option<Vec<i8>>,
    /// When true, `mb_lambda_scale` applies only to trellis RDOQ lambdas
    /// (open-loop activity AQ) and leaves mode-selection lambdas unscaled.
    /// Explicit spatial guidance (`with_spatial_cues` / `PsyTarget`) sets this
    /// to `false` so both mode-selection and trellis lambdas scale.
    aq_trellis_only: bool,
    /// Loop filter strength (0-100)
    filter_strength: u8,
    /// Loop filter sharpness (0-7)
    filter_sharpness: u8,
    /// Number of segments (1-4)
    num_segments: u8,
    /// Selected preset (used for Auto detection)
    preset: super::api::Preset,
    /// Partition limit (0-100): extra I4 penalty to prevent partition 0 overflow
    partition_limit: u8,

    top_complexity: Vec<Complexity>,
    left_complexity: Complexity,

    top_b_pred: Vec<IntraMode>,
    left_b_pred: [IntraMode; 4],

    macroblock_width: u16,
    macroblock_height: u16,

    /// Coefficient-data partitions. The VP8 bitstream supports 1, 2, 4, or 8
    /// partitions (interleaved by MB row mod num_parts), but zenwebp currently
    /// always emits exactly one. Implementing multi-partition output would
    /// require routing token emission through `partitions[r % num_parts]` and
    /// growing this Vec — there is no public knob to request that today.
    /// Kept as a Vec to avoid churning the header-emission code (which already
    /// computes `partitions.len().ilog2()`) when multi-partition is added. (#35-#3)
    partitions: Vec<ArithmeticEncoder>,

    // the left borders used in prediction
    left_border_y: [u8; 16 + 1],
    left_border_u: [u8; 8 + 1],
    left_border_v: [u8; 8 + 1],

    // the top borders used in prediction
    top_border_y: Vec<u8>,
    top_border_u: Vec<u8>,
    top_border_v: Vec<u8>,

    // Error diffusion state for chroma DC coefficients
    // This implements Floyd-Steinberg-like error spreading to reduce banding
    // top_derr[mbx][channel][0..2] = errors from block above
    // left_derr[channel][0..2] = errors from block to the left
    top_derr: Vec<[[i8; 2]; 2]>,
    left_derr: [[i8; 2]; 2],

    /// Token buffer for deferred coefficient encoding (method >= 2).
    /// Stores bit-level tokens during the recording pass for later emission
    /// with optimized probability tables.
    token_buffer: Option<residuals::TokenBuffer>,
    /// Stored macroblock info from token recording pass, used to write
    /// headers without redoing mode selection.
    stored_mb_info: Vec<MacroblockInfo>,
    /// Stored quantized coefficients for token buffer approach.
    /// Mode decisions + quantized zigzag coefficients stored during encoding.
    stored_mb_coeffs: Vec<QuantizedMbCoeffs>,
    /// Maximum observed edge magnitude per segment (port of libwebp's
    /// `VP8SegmentInfo::max_edge`, `vp8i_enc.h:199`). Updated per-MB by
    /// `store_max_delta` when a "blocky" I16 macroblock is detected (Y2
    /// nonzero, all Y1 AC zero), then consumed by `adjust_filter_strength`
    /// after the encode loop to bump per-segment loop-filter levels for
    /// edge-rich segments. See libwebp `quant_enc.c:1031-1040, 1108-1113`
    /// and `filter_enc.c:198-237` (`VP8AdjustFilterStrength`). #34
    max_edge_per_segment: [i32; MAX_SEGMENTS],
    /// Set to `true` after the trellis-reuse cache verification has run
    /// once during the current encode. Used by the `cfg(debug_assertions)`
    /// guard in `record_residual_tokens_storing` to bound the cost of
    /// re-running `trellis_quantize_block` for verification — once per
    /// encode is enough to detect a regression at the moment it's
    /// introduced, and avoids 16× per-MB debug-build overhead at m5/m6.
    /// Reset to `false` per encode in `init_for_encode`. Used only under
    /// `cfg(debug_assertions)` but kept on the struct unconditionally so
    /// the field offsets match between debug and release builds.
    verified_trellis_reuse: bool,
    /// Whether to compute per-MB source-vs-recon SSE for `EncodeStats.psnr` /
    /// `target_psnr` (mirrors libwebp's `pic->stats != NULL` gate).
    compute_psnr: bool,
    /// True once `fast_probe_stat_limit` (m0, 25% of MBs) has finalized
    /// probabilities & skip flag, flushed the buffered prefix into
    /// `partitions[0]`, and switched the remaining 75% of MBs to direct
    /// arithmetic coding without `TokenBuffer` overhead.
    direct_emit_active: bool,
    /// Optional Y/U/V reconstruction capture planes populated during the last
    /// pass when baseline BT.601 reconstruction is requested by patch RDO.
    capture_recon: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    /// Optional per-MB `PatchSession` search options (only active when an
    /// `MbPatchOracle` is attached).
    patch_search: Option<super::patch_rdo::PatchSearchOptions>,
    /// Allocation-fallibility policy forwarded from `EncoderParams`.
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
}

impl<'a> Vp8Encoder<'a> {
    fn new(writer: &'a mut Vec<u8>) -> Self {
        Self {
            writer,
            frame: Frame::default(),
            encoder: ArithmeticEncoder::new(),
            segments: core::array::from_fn(|_| Segment::default()),
            segments_enabled: false,
            segments_update_map: false,
            segment_tree_probs: [255, 255, 255], // Default probs
            segment_map: Vec::new(),
            fast_mb_hints: Vec::new(),
            fast_mb_uv_hints: Vec::new(),

            macroblock_no_skip_coeff: None,
            quantization_indices: QuantizationIndices::default(),

            token_probs: Default::default(),
            proba_stats: ProbaStats::new(),
            fast_probe_stat_limit: None,
            fast_probe_snapshot: None,
            compute_psnr: true,
            direct_emit_active: false,
            fast_probe_skip_count: None,
            updated_probs: None,
            level_costs: LevelCosts::new(),
            // Trellis quantization for RD-optimized coefficient selection.
            // Uses proper probability-dependent init/EOB/skip costs from LevelCosts.
            do_trellis: true,
            // Trellis during I4 mode selection (RD_OPT_TRELLIS_ALL) - method 6
            do_trellis_i4_mode: false,
            // Error diffusion improves quality in smooth gradients
            do_error_diffusion: true,
            // Default to balanced method
            method: 4,
            sns_strength: 50,
            smooth_segment_map: false,
            cost_model: super::api::CostModel::ZenwebpDefault,
            multi_pass_stats: false,
            do_search: false,
            segment_quant_overrides: None,
            mb_lambda_scale: Vec::new(),
            mb_alpha_bias: None,
            aq_trellis_only: false,
            filter_strength: 60,
            filter_sharpness: 0,
            num_segments: 4,
            preset: super::api::Preset::Default,
            partition_limit: 0,

            top_complexity: Vec::new(),
            left_complexity: Complexity::default(),

            top_b_pred: Vec::new(),
            left_b_pred: [IntraMode::default(); 4],

            macroblock_width: 0,
            macroblock_height: 0,

            partitions: vec![ArithmeticEncoder::new()],

            left_border_y: [0u8; 16 + 1],
            left_border_u: [0u8; 8 + 1],
            left_border_v: [0u8; 8 + 1],
            top_border_y: Vec::new(),
            top_border_u: Vec::new(),
            top_border_v: Vec::new(),

            // Error diffusion starts with zero
            top_derr: Vec::new(),
            left_derr: [[0; 2]; 2],

            token_buffer: None,
            stored_mb_info: Vec::new(),
            stored_mb_coeffs: Vec::new(),
            max_edge_per_segment: [0; MAX_SEGMENTS],
            verified_trellis_reuse: false,
            capture_recon: None,
            patch_search: None,
            alloc_pref: crate::decoder::alloc_util::AllocPreference::CodecDefault,
        }
    }

    /// Take the encoder's segment_map and grid dimensions for diagnostics.
    /// Used by the `target-zensim` closed-loop iteration to drive
    /// per-segment correction from the encoder's actual k-means assignment
    /// rather than a spatial proxy. Empty `segment_map` means segments
    /// were disabled (`num_segments == 1`) or the analysis pass didn't run.
    #[cfg(feature = "target-zensim")]
    fn into_diagnostics(self) -> super::api::EncodeDiagnostics {
        super::api::EncodeDiagnostics {
            segment_map: self.segment_map,
            mb_width: self.macroblock_width,
            mb_height: self.macroblock_height,
            num_segments: self.num_segments,
        }
    }

    /// Get the segment for a macroblock at (mbx, mby).
    ///
    /// When segments are enabled, looks up the segment ID from the segment map.
    /// Otherwise, returns segment 0.
    #[inline]
    fn get_segment_for_mb(&self, mbx: usize, mby: usize) -> &Segment {
        let segment_id = if self.segments_enabled && !self.segment_map.is_empty() {
            let mb_idx = mby * usize::from(self.macroblock_width) + mbx;
            self.segment_map[mb_idx] as usize
        } else {
            0
        };
        &self.segments[segment_id]
    }

    /// Get segment ID for a macroblock at (mbx, mby).
    #[inline]
    fn get_segment_id_for_mb(&self, mbx: usize, mby: usize) -> Option<usize> {
        if self.segments_enabled && !self.segment_map.is_empty() {
            let mb_idx = mby * usize::from(self.macroblock_width) + mbx;
            Some(self.segment_map[mb_idx] as usize)
        } else {
            None
        }
    }

    /// Compute updated probabilities from recorded statistics.
    ///
    /// IMPORTANT: For multi-pass encoding, this computes the optimal probabilities
    /// to use for emission. The header encoder compares against COEFF_PROBS (decoder
    /// defaults) to decide which updates to signal.
    ///
    /// Returns true if any probabilities were updated (changed from COEFF_PROBS defaults).
    /// This matches libwebp's FinalizeTokenProbas which sets dirty = has_changed where
    /// has_changed is true only if any coefficient was set to a value different from default.
    fn compute_updated_probabilities(&mut self) -> bool {
        // libwebp ships DEFAULT coefficient probabilities at RD_OPT_NONE
        // (method <= 2) with a single segment. `OneStatPass` returns
        // `size_p0 = ΣH + segment_hdr.size`, which is 0 there — H is 0 without
        // rate optimization, and the segment header is empty with one segment —
        // and `StatLoop` treats `size_p0 == 0` as a failure, returning before
        // `FinalizeTokenProbas` ever runs (frame_enc.c:648). The result is
        // default-proba coding (larger output, same pixels). Reproduce that
        // under `StrictLibwebpParity`; the tuned default keeps the
        // image-adapted proba update (which is strictly smaller).
        if self.cost_model == super::api::CostModel::StrictLibwebpParity
            && self.method <= 2
            && !self.segments_enabled
        {
            self.updated_probs = Some(COEFF_PROBS);
            return false;
        }

        // Always start from COEFF_PROBS (decoder defaults) for computing what to update.
        // This ensures the header signaling matches what the decoder expects.
        let mut updated = COEFF_PROBS;
        let mut has_changed = false;

        // Under libwebp fast_probe (method-0 parity), finalize from the
        // subset snapshot taken at the boundary rather than the full frame.
        let stats_src = self
            .fast_probe_snapshot
            .as_ref()
            .unwrap_or(&self.proba_stats);

        for t in 0..4 {
            for b in 0..8 {
                for c in 0..3 {
                    for p in 0..11 {
                        // Compare against COEFF_PROBS (decoder defaults), not token_probs
                        let default_prob = COEFF_PROBS[t][b][c][p];
                        let update_prob = COEFF_UPDATE_PROBS[t][b][c][p];

                        let (should_update, new_p, _savings) =
                            stats_src.should_update(t, b, c, p, default_prob, update_prob);

                        // Update if savings are positive, matching libwebp's approach.
                        // The signaling cost (8 bits for value + 1 bit flag) is already
                        // included in the should_update calculation.
                        if should_update {
                            updated[t][b][c][p] = new_p;
                            // has_changed is true if new_p differs from default (matching libwebp)
                            has_changed |= new_p != default_prob;
                        }
                    }
                }
            }
        }

        // Full stats+proba dump per finalize, format-matched to the
        // instrumented libwebp's REFRESHDBG2 block in `FinalizeTokenProbas`
        // (libwebp--zen38trace) so the two can be diffed line-by-line. (#38)
        #[cfg(feature = "__mode_debug")]
        if std::env::var("REFRESHDBG2").is_ok() {
            use core::fmt::Write as _;
            for t in 0..4 {
                for b in 0..8 {
                    for c in 0..3 {
                        let mut line = alloc::string::String::new();
                        let _ = write!(line, "FDUMP {t} {b} {c} S");
                        for p in 0..11 {
                            let v = stats_src.stats[t][b][c][p];
                            let _ = write!(line, " {}/{}", v & 0xffff, (v >> 16) & 0xffff);
                        }
                        let _ = write!(line, " P");
                        for p in 0..11 {
                            let _ = write!(line, " {}", updated[t][b][c][p]);
                        }
                        eprintln!("{line}");
                    }
                }
            }
            eprintln!("FDUMP-END");
        }

        // Always set updated_probs with the computed values.
        // For multi-pass, this ensures the header has the final probabilities to signal.
        // If no updates are beneficial, updated will equal COEFF_PROBS.
        self.updated_probs = Some(updated);

        has_changed
    }

    /// Reset encoder state for a new encoding pass.
    /// Used by multi-pass encoding (method >= 5) to reset all state before
    /// re-encoding with updated probability/cost tables.
    fn reset_for_new_pass(&mut self) {
        // Reset complexity tracking
        for complexity in self.top_complexity.iter_mut() {
            *complexity = Complexity::default();
        }
        self.left_complexity = Complexity::default();

        // Reset B-pred tracking
        for pred in self.top_b_pred.iter_mut() {
            *pred = IntraMode::default();
        }
        self.left_b_pred = [IntraMode::default(); 4];

        // Reset border pixels to initial state
        self.left_border_y = [129u8; 16 + 1];
        self.left_border_u = [129u8; 8 + 1];
        self.left_border_v = [129u8; 8 + 1];

        for val in self.top_border_y.iter_mut() {
            *val = 127;
        }
        for val in self.top_border_u.iter_mut() {
            *val = 127;
        }
        for val in self.top_border_v.iter_mut() {
            *val = 127;
        }

        // Reset chroma error diffusion state
        self.left_derr = [[0; 2]; 2];
        for derr in self.top_derr.iter_mut() {
            *derr = [[0; 2]; 2];
        }

        // Estimate output size: ~0.3 bytes per pixel is conservative for most quality levels
        let num_pixels =
            usize::from(self.macroblock_width) * usize::from(self.macroblock_height) * 256; // 16x16 per macroblock
        let estimated_partition_size = num_pixels / 4; // ~0.25 bytes per pixel for coefficients

        // Reset partitions with pre-allocated capacity
        self.partitions = vec![ArithmeticEncoder::with_capacity(estimated_partition_size)];

        // Reset encoder (header is small, ~1KB is plenty)
        self.encoder = ArithmeticEncoder::with_capacity(1024);

        // Reset per-segment max edge tracking for this encode (#34).
        self.max_edge_per_segment = [0; MAX_SEGMENTS];

        // Reset the trellis-reuse verification flag so the
        // `cfg(debug_assertions)` guard in `record_residual_tokens_storing`
        // re-verifies the cache once per new encode (catches drift on the
        // first block, then stays out of the per-MB hot path).
        self.verified_trellis_reuse = false;
    }

    /// Update `max_edge_per_segment` for a "blocky" I16 macroblock.
    ///
    /// Port of libwebp's `StoreMaxDelta` (`quant_enc.c:1031-1040`). Looks at
    /// the first three AC coefficients of the Y2 (WHT) block — these encode
    /// the average DC differences between adjacent Y1 sub-blocks, so a large
    /// magnitude here corresponds to visible inter-block edges that the loop
    /// filter should attenuate.
    ///
    /// `y2_zigzag` is in zigzag order, matching libwebp's `y_dc_levels`
    /// (which is the output of `VP8EncQuantizeBlockWHT`, also zigzag-ordered).
    /// Indices 1, 2, 4 correspond to natural-order positions 1, 4, 2.
    #[inline]
    /// Whether the edge-based loop-filter bump (`store_max_delta` →
    /// `VP8AdjustFilterStrength`) should accumulate this MB. libwebp only calls
    /// `StoreMaxDelta` from `PickBestIntra16` — the RD path (method >= 3); at
    /// m0-2 (`RefineUsingDistortion`/`SimpleQuantize`) it never accumulates, so
    /// `max_edge` stays 0 and the filter is left at its analysis-time level.
    /// (At m0-2 `intra16_d` is pre-quantization `SSE(src, pred)` rather than
    /// post-quantization `SSE(src, recon)`, so firing the gate there over-bumps
    /// the loop filter and degrades perceptual quality at m2.)
    fn store_max_edge_active(&self) -> bool {
        self.method >= 3
    }

    fn store_max_delta(&mut self, segment_id: usize, y2_zigzag: &[i16; 16]) {
        let v0 = u32::from(y2_zigzag[1].unsigned_abs());
        let v1 = u32::from(y2_zigzag[2].unsigned_abs());
        let v2 = u32::from(y2_zigzag[4].unsigned_abs());
        let max_v = v0.max(v1).max(v2) as i32;
        if max_v > self.max_edge_per_segment[segment_id] {
            self.max_edge_per_segment[segment_id] = max_v;
        }
    }

    /// Post-encode adjustment of per-segment loop-filter strengths based on
    /// observed edge magnitudes (port of libwebp's `VP8AdjustFilterStrength`,
    /// `filter_enc.c:198-237`, called from `PostLoopFinalize` in
    /// `frame_enc.c:730`).
    ///
    /// For each segment, computes a target filter strength from the maximum
    /// observed Y2 edge magnitude scaled by the Y2 AC quantizer:
    /// `delta = (max_edge * y2.q[1]) >> 3` (the `>> 3` accounts for inverse
    /// WHT scaling). This delta is mapped to a filter level via
    /// `filter_strength_from_delta`, and the per-segment level is bumped
    /// upward only — never lowered. Finally the frame-level
    /// `filter_level` is raised to the maximum per-segment fstrength.
    ///
    /// Effect: edge-rich segments (text/charts) get stronger filtering than
    /// the analysis-time estimate, reducing blocking artifacts.
    ///
    /// Note: zenwebp stores `loopfilter_level` as a signed delta from
    /// `frame.filter_level`, while libwebp stores it as an absolute
    /// `dqm.fstrength`. We convert to absolute, bump, then recompute the
    /// delta against the (possibly raised) frame-level filter.
    ///
    /// Per-MB `D > min_disto` gate: applied at the `store_max_delta` call
    /// site (issue #44). `MacroblockInfo::intra16_d` carries the winning
    /// I16 mode's raw source-vs-reconstruction SSE through from
    /// `pick_best_intra16` / `pick_intra16_fast_dc`; only MBs whose `D`
    /// exceeds `Segment::min_disto` (= `20 * y1.q[0]` per
    /// `quant_enc.c:264`) contribute to `max_edge_per_segment`. This
    /// matches libwebp's gate at `quant_enc.c:1111` and prevents
    /// flat-region MBs (whose Y2 AC may encode faint cross-MB DC drift)
    /// from over-bumping the filter on `color_blocks`-style content.
    ///
    /// When `max_edge_per_segment` is all-zero (no blocky-I16 MBs were
    /// observed), the body still runs and may raise `frame.filter_level`
    /// to the maximum existing per-segment absolute fstrength
    /// (`frame_level + loopfilter_level`). This matches libwebp: the
    /// function unconditionally assigns `enc->filter_hdr.level = max_level`
    /// at `filter_enc.c:236`.
    fn adjust_filter_strength(&mut self) {
        if self.filter_strength == 0 {
            return;
        }

        // Bounds reference for the asserts and clamps below:
        //   frame_level       ∈ [0, 63]   — u8 set by `compute_filter_level`
        //                                   (≤ 63 by construction) or by an
        //                                   earlier call to this function.
        //   loopfilter_level  ∈ [-63, 63] — i8, signed-6-bit bitstream field;
        //                                   clamped at write time.
        //   absolute[s]       ∈ [-63, 126] in worst case (frame=63 + loop=63
        //                                   or frame=0 + loop=-63).
        //   edge_strength     ∈ [0, 63]   — `LEVELS_FROM_DELTA` saturates
        //                                   at 63 (loop filter is 6-bit).
        let mut absolute = [0i32; MAX_SEGMENTS];
        let frame_level = i32::from(self.frame.filter_level);
        debug_assert!(
            (0..=63).contains(&frame_level),
            "frame.filter_level={frame_level} outside [0, 63]"
        );
        for s in 0..MAX_SEGMENTS {
            absolute[s] = frame_level + i32::from(self.segments[s].loopfilter_level);
        }

        let mut max_level = 0i32;
        for s in 0..MAX_SEGMENTS {
            let max_edge = self.max_edge_per_segment[s];
            #[cfg(feature = "__mode_debug")]
            if std::env::var("FSDBG").is_ok() {
                eprintln!(
                    "ZENADJ seg{s} max_edge={max_edge} y2q1={} fstrength_before={}",
                    self.segments[s].y2ac, self.segments[s].loopfilter_level
                );
            }
            // y2.q[1] is the Y2 AC quantizer in libwebp's expanded matrix.
            // zenwebp stores it directly on Segment as `y2ac` (i16).
            let y2_q1 = i32::from(self.segments[s].y2ac);
            let delta_raw = max_edge.saturating_mul(y2_q1) >> 3;
            // Clamp to u8 for the table lookup (table saturates at 63 well
            // before MAX_DELTA_SIZE=64; libwebp clamps inside the function).
            let delta_u8 = delta_raw.clamp(0, 255) as u8;
            let eff_sharp = self.effective_filter_sharpness();
            let raw_edge_strength = super::cost::filter_strength_from_delta(eff_sharp, delta_u8);
            let edge_strength = i32::from(self.scale_filter_level(raw_edge_strength));
            if edge_strength > absolute[s] {
                absolute[s] = edge_strength;
            }
            if absolute[s] > max_level {
                max_level = absolute[s];
            }
        }

        // Raise frame filter_level to the max per-segment fstrength
        // (matches libwebp `enc->filter_hdr.level = max_level`). `max_level`
        // can theoretically reach 126 (= max possible absolute[s]) so the
        // clamp can fire; the bitstream field is 6-bit unsigned (0–63).
        let new_frame_level = max_level.clamp(0, 63) as u8;
        self.frame.filter_level = new_frame_level;

        // Recompute per-segment deltas against the (possibly raised) frame
        // level. With absolute[s] ∈ [-63, 126] and new_frame ∈ [0, 63], the
        // delta is in [-126, 126]; the bitstream signed-6-bit field is
        // [-63, 63], so the clamp can fire at extremes. In well-formed
        // pre-state where frame_level ≈ analysis-time `compute_filter_level`
        // and loopfilter_level deltas are small, the clamp is a no-op.
        let new_frame_i32 = i32::from(new_frame_level);
        for s in 0..MAX_SEGMENTS {
            let raw_delta = absolute[s] - new_frame_i32;
            let clamped = raw_delta.clamp(-63, 63);
            debug_assert!(
                raw_delta == clamped,
                "loopfilter_level delta clamp fired: seg={s} absolute={} \
                 new_frame={new_frame_level} raw_delta={raw_delta} → clamped={clamped} — \
                 either the per-segment fstrength range exceeded expectation or \
                 frame_level was set outside [0, 63] before this call",
                absolute[s],
            );
            self.segments[s].loopfilter_level = clamped as i8;
        }
    }

    /// Port of libwebp's `WebPCleanupTransparentArea` (YUV flavor,
    /// `picture_tools_enc.c`), run AFTER RGB→YUV conversion exactly like
    /// libwebp's lossy flow (`webp_enc.c`: convert, then cleanup): per 8×8
    /// luma block, mixed-alpha blocks get their invisible lumas replaced by
    /// the block's visible-luma average (`SmoothenBlock`), fully-transparent
    /// blocks are flattened (Y 8×8, U/V 4×4) to the first pixel of the run;
    /// right/bottom partial blocks are smoothened only. `exact(true)` opts
    /// out, same as libwebp. Alpha itself is untouched. (#38)
    #[allow(clippy::too_many_arguments)]
    fn cleanup_transparent_area_yuv(
        alpha: &[u8],
        a_stride: usize,
        y_plane: &mut [u8],
        y_stride: usize,
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        uv_stride: usize,
        width: usize,
        height: usize,
    ) {
        const SIZE: usize = 8;
        const SIZE2: usize = SIZE / 2;

        // `SmoothenBlock`: average visible lumas over invisible ones;
        // returns true when the whole block is transparent.
        fn smoothen_block(
            alpha: &[u8],
            a_stride: usize,
            a_off: usize,
            luma: &mut [u8],
            y_stride: usize,
            y_off: usize,
            w: usize,
            h: usize,
        ) -> bool {
            let mut sum = 0u32;
            let mut count = 0u32;
            for y in 0..h {
                for x in 0..w {
                    if alpha[a_off + y * a_stride + x] != 0 {
                        count += 1;
                        sum += u32::from(luma[y_off + y * y_stride + x]);
                    }
                }
            }
            if count > 0 && count < (w * h) as u32 {
                let avg = (sum / count) as u8;
                for y in 0..h {
                    for x in 0..w {
                        if alpha[a_off + y * a_stride + x] == 0 {
                            luma[y_off + y * y_stride + x] = avg;
                        }
                    }
                }
            }
            count == 0
        }

        fn flatten(plane: &mut [u8], off: usize, v: u8, stride: usize, size: usize) {
            for y in 0..size {
                plane[off + y * stride..off + y * stride + size].fill(v);
            }
        }

        let mut y = 0usize;
        while y + SIZE <= height {
            let a_row = y * a_stride;
            let y_row = y * y_stride;
            let uv_row = (y / 2) * uv_stride;
            let mut need_reset = true;
            let mut values = [0u8; 3];
            let mut x = 0usize;
            while x + SIZE <= width {
                if smoothen_block(
                    alpha,
                    a_stride,
                    a_row + x,
                    y_plane,
                    y_stride,
                    y_row + x,
                    SIZE,
                    SIZE,
                ) {
                    if need_reset {
                        values[0] = y_plane[y_row + x];
                        values[1] = u_plane[uv_row + (x >> 1)];
                        values[2] = v_plane[uv_row + (x >> 1)];
                        need_reset = false;
                    }
                    flatten(y_plane, y_row + x, values[0], y_stride, SIZE);
                    flatten(u_plane, uv_row + (x >> 1), values[1], uv_stride, SIZE2);
                    flatten(v_plane, uv_row + (x >> 1), values[2], uv_stride, SIZE2);
                } else {
                    need_reset = true;
                }
                x += SIZE;
            }
            if x < width {
                smoothen_block(
                    alpha,
                    a_stride,
                    a_row + x,
                    y_plane,
                    y_stride,
                    y_row + x,
                    width - x,
                    SIZE,
                );
            }
            y += SIZE;
        }
        if y < height {
            let sub_height = height - y;
            let a_row = y * a_stride;
            let y_row = y * y_stride;
            let mut x = 0usize;
            while x + SIZE <= width {
                smoothen_block(
                    alpha,
                    a_stride,
                    a_row + x,
                    y_plane,
                    y_stride,
                    y_row + x,
                    SIZE,
                    sub_height,
                );
                x += SIZE;
            }
            if x < width {
                smoothen_block(
                    alpha,
                    a_stride,
                    a_row + x,
                    y_plane,
                    y_stride,
                    y_row + x,
                    width - x,
                    sub_height,
                );
            }
        }
    }

    /// Convert input pixels to YUV420 planes and prime the encoder frame buffers.
    ///
    /// Handles ARGB→RGBA fixup, transparent-area cleanup, planar YUV import,
    /// sharp-YUV / fast-YUV / luma-only dispatch, and a strided-buffer-size
    /// sanity check, then forwards into [`Self::setup_encoding`] which fills
    /// `self.frame.{ybuf,ubuf,vbuf}` and initialises per-segment quant /
    /// filter state.
    /// Convert input pixels to MB-aligned YUV420 planes with optional
    /// transparent-area cleanup. Shared between the single-pass encode path
    /// and [`PreparedLossyFrame`] (multi-trial search paths) so RGB→YUV and
    /// SharpYUV only ever run once per image.
    #[allow(clippy::too_many_arguments)]
    fn convert_input_to_yuv(
        data: &[u8],
        color: PixelLayout,
        width: u16,
        height: u16,
        stride_bytes: usize,
        force_opaque: bool,
        params: &super::api::EncoderParams,
        stop: Option<&dyn enough::Stop>,
    ) -> super::api::EncodeResult<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if let Some(s) = stop {
            s.check().map_err(|e| at!(EncodeError::from(e)))?;
        }
        // For ARGB input, convert to RGBA so the standard RGBA code path handles it.
        let argb_converted;
        let (data, color, stride_bytes) = if color == PixelLayout::Argb8 {
            let w = usize::from(width);
            let h = usize::from(height);
            let bpp = 4usize;
            let row_bytes = w * bpp;
            // Top-level O(pixels) buffer: infallible by default, `try_reserve`
            // under `AllocPreference::Fallible` (#63).
            let mut out =
                crate::decoder::alloc_util::alloc_zeroed(params.alloc_pref, false, w * h * 4)
                    .map_err(super::api::alloc_failed_error)?;
            for y in 0..h {
                if let Some(s) = stop
                    && (y & 15) == 0
                {
                    s.check().map_err(|e| at!(EncodeError::from(e)))?;
                }
                crate::packed_pixels::argb_to_rgba(
                    &data[y * stride_bytes..y * stride_bytes + row_bytes],
                    &mut out[y * w * 4..(y + 1) * w * 4],
                )
                .expect("validated buffer sizes");
            }
            argb_converted = out;
            (argb_converted.as_slice(), PixelLayout::Rgba8, w * 4)
        } else {
            (data, color, stride_bytes)
        };

        let (mut y_bytes, mut u_bytes, mut v_bytes) = if color == PixelLayout::Yuv420 {
            // YUV420 planar data: [Y, U, V] packed into a single buffer
            let w = usize::from(width);
            let h = usize::from(height);
            let y_size = w * h;
            let uv_w = w.div_ceil(2);
            let uv_h = h.div_ceil(2);
            let uv_size = uv_w * uv_h;

            let y_plane = &data[..y_size];
            let u_plane = &data[y_size..y_size + uv_size];
            let v_plane = &data[y_size + uv_size..y_size + uv_size * 2];

            crate::decoder::yuv::import_yuv420_planes(y_plane, u_plane, v_plane, width, height)
        } else if params.sharp_yuv.is_some() && !matches!(color, PixelLayout::L8 | PixelLayout::La8)
        {
            if width >= 4 && height >= 4 {
                let early_out_iter0 =
                    params.cost_model != super::api::CostModel::StrictLibwebpParity;
                crate::encoder::sharpyuv::convert_image_sharp_libwebp_strided_bytes(
                    data,
                    color,
                    width,
                    height,
                    stride_bytes,
                    early_out_iter0,
                    stop,
                )
                .map_err(|e| at!(EncodeError::from(e)))?
            } else {
                let prec = if params.cost_model == super::api::CostModel::StrictLibwebpParity {
                    crate::decoder::yuv::ChromaPrec::LibwebpExact
                } else {
                    crate::decoder::yuv::ChromaPrec::TunedByteRound
                };
                crate::decoder::yuv::convert_image_yuv_fast_strided_bytes(
                    data,
                    color,
                    width,
                    height,
                    stride_bytes,
                    force_opaque,
                    prec,
                )
            }
        } else {
            match color {
                PixelLayout::Rgb8 | PixelLayout::Rgba8 | PixelLayout::Bgr8 | PixelLayout::Bgra8 => {
                    let prec = if params.cost_model == super::api::CostModel::StrictLibwebpParity
                        || params.method >= 1
                    {
                        crate::decoder::yuv::ChromaPrec::LibwebpExact
                    } else {
                        crate::decoder::yuv::ChromaPrec::TunedByteRound
                    };
                    crate::decoder::yuv::convert_image_yuv_fast_strided_bytes(
                        data,
                        color,
                        width,
                        height,
                        stride_bytes,
                        force_opaque,
                        prec,
                    )
                }
                PixelLayout::L8 => {
                    convert_image_y_strided_bytes::<1>(data, width, height, stride_bytes)
                }
                PixelLayout::La8 => {
                    convert_image_y_strided_bytes::<2>(data, width, height, stride_bytes)
                }
                PixelLayout::Yuv420 | PixelLayout::Argb8 => unreachable!(),
            }
        };

        if let Some(s) = stop {
            s.check().map_err(|e| at!(EncodeError::from(e)))?;
        }

        if color != PixelLayout::Yuv420 {
            let bpp = match color {
                PixelLayout::L8 => 1usize,
                PixelLayout::La8 => 2,
                PixelLayout::Rgb8 | PixelLayout::Bgr8 => 3,
                PixelLayout::Rgba8 | PixelLayout::Bgra8 | PixelLayout::Argb8 => 4,
                PixelLayout::Yuv420 => unreachable!(),
            };
            let w = usize::from(width);
            let h = usize::from(height);
            let min_size = if h > 0 {
                stride_bytes * (h - 1) + w * bpp
            } else {
                0
            };
            assert!(
                data.len() >= min_size,
                "buffer too small: got {}, need at least {} for {}x{} stride_bytes={} {:?}",
                data.len(),
                min_size,
                w,
                h,
                stride_bytes,
                color
            );
        }

        if !force_opaque
            && !params.exact
            && matches!(
                color,
                PixelLayout::Rgba8 | PixelLayout::Bgra8 | PixelLayout::La8
            )
        {
            let (bpp, a_off) = if color == PixelLayout::La8 {
                (2usize, 1usize)
            } else {
                (4, 3)
            };
            let w = usize::from(width);
            let h = usize::from(height);
            let alpha_plane: alloc::vec::Vec<u8> = (0..h)
                .flat_map(|y| {
                    let row = y * stride_bytes;
                    data[row..row + w * bpp].chunks_exact(bpp).map(|p| p[a_off])
                })
                .collect();
            Self::cleanup_transparent_and_repad(
                &alpha_plane,
                &mut y_bytes,
                &mut u_bytes,
                &mut v_bytes,
                w,
                h,
            );
            if let Some(s) = stop {
                s.check().map_err(|e| at!(EncodeError::from(e)))?;
            }
        }

        // ZYUVDUMP=<path>: dump the tight Y/U/V region of the encoder input
        // planes (mb-aligned strides trimmed) for input-conversion parity
        // diffing against libwebp's `dump_encoder_yuv` (#38 SharpYUV).
        #[cfg(feature = "__mode_debug")]
        if let Ok(path) = std::env::var("ZYUVDUMP") {
            let w = usize::from(width);
            let h = usize::from(height);
            let (lw, cw) = (w.div_ceil(16) * 16, w.div_ceil(16) * 8);
            let (tcw, tch) = (w.div_ceil(2), h.div_ceil(2));
            let mut out = alloc::vec::Vec::new();
            for j in 0..h {
                out.extend_from_slice(&y_bytes[j * lw..j * lw + w]);
            }
            for j in 0..tch {
                out.extend_from_slice(&u_bytes[j * cw..j * cw + tcw]);
            }
            for j in 0..tch {
                out.extend_from_slice(&v_bytes[j * cw..j * cw + tcw]);
            }
            std::fs::write(path, out).unwrap();
        }

        Ok((y_bytes, u_bytes, v_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_input_for_encoding(
        &mut self,
        data: &[u8],
        color: PixelLayout,
        width: u16,
        height: u16,
        stride_bytes: usize,
        force_opaque: bool,
        params: &super::api::EncoderParams,
        stop: Option<&dyn enough::Stop>,
    ) -> super::api::EncodeResult<()> {
        let (y_bytes, u_bytes, v_bytes) = Self::convert_input_to_yuv(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            params,
            stop,
        )?;
        self.setup_encoding_with_cache(
            params.lossy_quality,
            width,
            height,
            y_bytes,
            u_bytes,
            v_bytes,
            None,
            stop,
        )
    }

    fn cleanup_transparent_and_repad(
        alpha_plane: &[u8],
        y_bytes: &mut [u8],
        u_bytes: &mut [u8],
        v_bytes: &mut [u8],
        w: usize,
        h: usize,
    ) {
        if !alpha_plane.contains(&0) {
            return;
        }
        let y_stride = w.div_ceil(16) * 16;
        let uv_stride = w.div_ceil(16) * 8;
        Self::cleanup_transparent_area_yuv(
            alpha_plane,
            w,
            y_bytes,
            y_stride,
            u_bytes,
            v_bytes,
            uv_stride,
            w,
            h,
        );
        // The MB-alignment padding was replicated from the
        // PRE-cleanup edges; refresh it so padded columns/rows
        // extend the cleaned pixels (libwebp replicates from its
        // tight planes at import time, i.e. post-cleanup).
        crate::decoder::yuv::pad_yuv_mb_edges(y_bytes, u_bytes, v_bytes, w, h);
    }

    /// Whether ZenwebpDefault's perceptual luma DC/Y2 quant deltas (`-6..=0`)
    /// and cleaner edge-preserving loop filter apply (zero speed cost,
    /// substantial perceptual BD-rate win across all methods m0-m6).
    #[inline]
    fn use_perceptual_dc_quant(&self) -> bool {
        self.cost_model == super::api::CostModel::ZenwebpDefault
    }

    /// Compute the frame-level perceptual luma DC/Y2 quantizer delta (`-6..=0`)
    /// proportional to the base quantizer index so relative step reduction stays
    /// ~10–15% across the quality curve without overspending bits at high quality
    /// (`q >= 85`, where a flat `-6` cuts `DC_QUANT` by >40%).
    #[inline]
    fn perceptual_dc_delta(&self, base_quant_index: u8) -> i32 {
        if self.use_perceptual_dc_quant() {
            -((i32::from(base_quant_index) + 2) / 6).min(6)
        } else {
            0
        }
    }

    /// Whether ZenwebpDefault's cleaner edge-preserving loop filter
    /// (`sharpness 0 -> 1` and `179/256 ≈ 0.70x` strength) applies: active at
    /// `method >= 2` when loop filtering is enabled and the caller/preset left
    /// sharpness at its default `0`. (`m0`-`m1` keep full loop filtering to
    /// prevent blocking on smooth low-q gradients without I4-vs-I16 bailout.)
    #[inline]
    fn use_clean_loop_filter(&self) -> bool {
        self.use_perceptual_dc_quant()
            && self.method >= 2
            && self.filter_strength > 0
            && self.filter_sharpness == 0
    }

    /// Effective loop-filter sharpness written to the VP8 header and used to
    /// derive per-segment filter levels.
    #[inline]
    fn effective_filter_sharpness(&self) -> u8 {
        if self.use_clean_loop_filter() {
            1
        } else {
            self.filter_sharpness
        }
    }

    /// Scale a computed loop-filter level by `179/256 ≈ 0.70` when
    /// `use_clean_loop_filter()` is active.
    #[inline]
    fn scale_filter_level(&self, level: u8) -> u8 {
        if self.use_clean_loop_filter() {
            (((u32::from(level) * 179) + 128) >> 8).min(63) as u8
        } else {
            level
        }
    }

    /// Scale a segment mode-selection lambda by the per-macroblock AQ/spatial multiplier.
    #[inline(always)]
    pub(super) fn scale_lambda(&self, base: u32, mbx: usize, mby: usize) -> u32 {
        if self.mb_lambda_scale.is_empty() || self.aq_trellis_only {
            return base;
        }
        let idx = mby * usize::from(self.macroblock_width) + mbx;
        let scale = u64::from(self.mb_lambda_scale[idx]);
        ((u64::from(base) * scale + 128) >> 8).max(1) as u32
    }

    /// Scale a segment trellis lambda by the per-macroblock AQ/spatial multiplier
    /// (`256 = 1.0x`). Zero overhead (single branch) when inactive.
    #[inline(always)]
    pub(super) fn scale_trellis_lambda(&self, base: u32, mbx: usize, mby: usize) -> u32 {
        if self.mb_lambda_scale.is_empty() {
            return base;
        }
        let idx = mby * usize::from(self.macroblock_width) + mbx;
        let scale = u64::from(self.mb_lambda_scale[idx]);
        ((u64::from(base) * scale + 128) >> 8).max(1) as u32
    }

    /// Compute per-macroblock open-loop trellis lambda multipliers (`256 = 1.0x`)
    /// from three signals already produced by the analysis pass:
    /// 1. `a_act = (256 - mb_alpha).max(16)` — DCT luma+chroma complexity
    /// 2. `m_act = mb_masking + 16` — mean 4x4 WHT AC energy × Weber luminance − edge/flat penalty
    /// 3. `min_act = mb_min_activity + 16` — min 4x4 WHT AC energy × Weber luminance
    ///    (keeps sharp edges bordering flat regions low-activity to avoid ringing)
    ///
    /// Uses a single `libm::log` and `libm::exp` per macroblock via
    /// `(log(a) + log(m) + log(min)) / 3 = log(a * m * min) / 3`, centered on
    /// the frame mean and clamped to `[160, 384]` (`0.625x .. 1.50x`).
    fn compute_openloop_trellis_lambda_scale(
        mb_alphas: &[u8],
        mb_masking: &[u8],
        mb_min_activity: &[u8],
    ) -> Vec<u16> {
        const K_OVER_3: f64 = 0.35 / 3.0;
        const CLAMP_LO: f64 = 160.0;
        const CLAMP_HI: f64 = 384.0;

        let n = mb_alphas.len();
        if n == 0 || mb_masking.len() != n || mb_min_activity.len() != n {
            return Vec::new();
        }
        let mut log_prods = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for i in 0..n {
            let a_act = (256u32 - u32::from(mb_alphas[i])).max(16);
            let m_act = u32::from(mb_masking[i]) + 16;
            let min_act = u32::from(mb_min_activity[i]) + 16;
            let lp = libm::log(f64::from(a_act * m_act * min_act));
            log_prods.push(lp);
            sum += lp;
        }
        let mean = sum / (n as f64);
        let mut scales = Vec::with_capacity(n);
        for lp in log_prods {
            let scale = (256.0 * libm::exp(K_OVER_3 * (lp - mean))).clamp(CLAMP_LO, CLAMP_HI);
            scales.push(libm::round(scale) as u16);
        }
        scales
    }

    fn populate_openloop_activity_lambda(
        &mut self,
        mb_alphas: &[u8],
        mb_masking: &[u8],
        mb_min_activity: &[u8],
    ) {
        if !self.mb_lambda_scale.is_empty()
            || self.cost_model != super::api::CostModel::ZenwebpDefault
            || self.sns_strength == 0
            || self.method < 5
        {
            return;
        }
        let scales =
            Self::compute_openloop_trellis_lambda_scale(mb_alphas, mb_masking, mb_min_activity);
        if !scales.is_empty() {
            self.mb_lambda_scale = scales;
            self.aq_trellis_only = true;
        }
    }

    fn apply_encoder_params(&mut self, params: &super::api::EncoderParams) {
        // Store method and configure features based on it
        self.method = params.method.min(6); // Clamp to 0-6
        // Method feature mapping (aligned with libwebp):
        //   m0-2: RD_OPT_NONE - fast mode, no RD optimization
        //   m3-4: RD_OPT_BASIC - RD scoring for mode selection, no trellis
        //   m5:   RD_OPT_TRELLIS - trellis quantization during encoding
        //   m6:   RD_OPT_TRELLIS_ALL - trellis during I4 mode selection
        self.do_trellis = self.method >= 5;
        self.do_trellis_i4_mode = self.method >= 6;
        // Store tuning parameters
        self.sns_strength = params.sns_strength.min(100);
        self.smooth_segment_map = params.smooth_segment_map;
        self.cost_model = params.cost_model;
        self.do_error_diffusion = params.lossy_quality <= 98
            || self.cost_model != super::api::CostModel::StrictLibwebpParity;
        self.multi_pass_stats = params.multi_pass_stats;
        self.do_search = params.target_size > 0 || params.target_psnr > 0.0;
        self.compute_psnr = params.compute_psnr || params.target_psnr > 0.0;
        self.segment_quant_overrides = params.segment_quant_overrides;
        if let Some(plan) = &params.spatial_guidance {
            self.mb_lambda_scale = plan.mb_lambda_scale.clone();
            self.mb_alpha_bias = plan.mb_alpha_bias.clone();
            self.aq_trellis_only = false;
        } else {
            self.mb_lambda_scale.clear();
            self.mb_alpha_bias = None;
            self.aq_trellis_only = false;
        }
        self.filter_strength = params.filter_strength.min(100);
        self.filter_sharpness = params.filter_sharpness.min(7);
        self.num_segments = params.num_segments.clamp(1, 4);
        self.preset = params.preset;
        self.partition_limit = params.partition_limit.unwrap_or(0).min(100);
        self.alloc_pref = params.alloc_pref;
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_image(
        &mut self,
        data: &[u8],
        color: PixelLayout,
        width: u16,
        height: u16,
        stride_bytes: usize,
        force_opaque: bool,
        params: &super::api::EncoderParams,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        let active_stop = stop.may_stop().then_some(stop);
        self.apply_encoder_params(params);
        self.prepare_input_for_encoding(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            params,
            active_stop,
        )
        .at()?;
        self.encode_loaded_frame(None, stop, progress)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prepared_yuv(
        &mut self,
        y_bytes: Vec<u8>,
        u_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        width: u16,
        height: u16,
        params: &super::api::EncoderParams,
        cached: Option<&CachedSegmentAnalysis>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        self.encode_prepared_yuv_with_oracle(
            y_bytes, u_bytes, v_bytes, width, height, params, cached, None, stop, progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prepared_yuv_with_oracle<'o>(
        &mut self,
        y_bytes: Vec<u8>,
        u_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        width: u16,
        height: u16,
        params: &super::api::EncoderParams,
        cached: Option<&CachedSegmentAnalysis>,
        oracle: Option<&mut (dyn super::patch_rdo::MbPatchOracle + 'o)>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        let active_stop = stop.may_stop().then_some(stop);
        self.apply_encoder_params(params);
        self.setup_encoding_with_cache(
            params.lossy_quality,
            width,
            height,
            y_bytes,
            u_bytes,
            v_bytes,
            cached,
            active_stop,
        )
        .at()?;
        self.encode_loaded_frame(oracle, stop, progress)
    }

    fn encode_loaded_frame<'o>(
        &mut self,
        mut oracle: Option<&mut (dyn super::patch_rdo::MbPatchOracle + 'o)>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        // Calculate initial level costs only when RD mode selection or trellis
        // will consult them (RD_OPT_NONE m0-m2 without RD fallback never reads them).
        let needs_level_costs = self.method >= 3 || self.partition_limit >= 100 || oracle.is_some();
        if needs_level_costs && self.level_costs.is_dirty() {
            self.level_costs.calculate(&self.token_probs);
        }

        // Token buffer encoding (matching libwebp's VP8EncTokenLoop).
        //
        // Records coefficient decisions as compact tokens while collecting
        // probability statistics with mid-stream refresh. For method >= 5,
        // performs multiple passes: each pass does FULL re-encoding with
        // level_costs derived from the previous pass's observed probabilities.
        //
        // Benefits of multi-pass (matches libwebp's approach):
        // - Image-specific probability tables (not generic defaults)
        // - Better mode selection with empirical cost tables
        // - More efficient arithmetic coding with observed probabilities
        //
        // Key insight: Each pass does full re-encoding (predict → residual → DCT →
        // quantize → record). Mode decisions and quantization may differ between
        // passes because level_costs change. Borders come from reconstructed pixels,
        // so each pass has consistent predictions within itself.

        let num_mb = usize::from(self.macroblock_width) * usize::from(self.macroblock_height);

        // Number of passes based on method (mirrors libwebp's `StatLoop` behavior).
        // libwebp runs `config->pass` stat-collection passes before the final emit
        // pass, refreshing both `proba` and `level_costs` between iterations
        // (`frame_enc.c:626-684, 795-906, 840-844`). The first pass uses default
        // costs; the second pass benefits from image-tuned probabilities, which
        // makes mode selection and trellis pick options that are actually cheap
        // under the real distribution.
        //
        // Earlier in zenwebp's history multi-pass was tested without refreshing
        // `level_costs` mid-pass and reportedly hurt compression — but the
        // existing infrastructure here (lines 884-895) DOES rebuild level_costs
        // between passes, so the prior negative result no longer applies. #27.
        //
        // 2 passes at m4 only. m5/m6 already use trellis quantization, which is
        // image-adapted via the per-pass `proba_stats` accumulation; adding a
        // second pass at m5/m6 measurably regresses size (+0.6 to +0.9% on
        // CID22 — see `differences/baselines/post-batch2-27.tsv`). At m4 the
        // second pass net-helps (-0.1 to -0.4%) because the simple-quant
        // m4 path doesn't have a per-MB feedback mechanism otherwise.
        // Multi-pass stat collection is opt-in via `LossyConfig::with_multi_pass_stats(true)`
        // (default OFF, gated only at m4). m5/m6 already image-adapt via per-pass
        // `proba_stats` in trellis; adding a second pass at those tiers regresses size
        // (see #27 investigation). Multi-pass at m4 doubles encode time for ~0.1% size
        // win on photos — useful inside `target_size`/`target_zensim` search loops.
        // libwebp calls `StatLoop(enc)` UNCONDITIONALLY as the first statement of
        // `VP8EncLoop` (frame_enc.c), for every method: a stats pass that
        // finalizes the coefficient probabilities (`FinalizeTokenProbas`) and
        // rebuilds the level-cost tables (`VP8CalculateLevelCosts`) BEFORE the
        // encode loop. So every RD decision libwebp makes — from the very first
        // MB — is scored against image-adapted probabilities, whereas zen's
        // single pass scores against the shipped defaults and only drifts toward
        // adapted values via the mid-row refresh.
        //
        // That is the root of the m3-m6 byte-parity gap: those are exactly the
        // cost-driven methods (332 of 426 remaining failures), and it shows up
        // most at high q where there are more and larger coefficients for a wrong
        // rate to mis-score. Traced to a single table entry at q90/m3 mb(28,7):
        // identical levels, identical everything on the rate path, but
        // `prob[band1][ctx2]` was still `[39,77,162,232,…]` (defaults) in zen vs
        // `[17,51,85,127,…]` (adapted) in libwebp. See
        // `benchmarks/byteparity_scope_2026-07-14.md`.
        //
        // zen's existing two-pass machinery IS this: pass 0 accumulates stats,
        // then pass 1 applies `updated_probs` and rebuilds `level_costs` (below).
        // It was just gated to m4. Under parity, run it for every method.
        // Parity-gated: the tuned default keeps its prior pass count, since a
        // stats pass changes its bytes and would need a fresh A/B first.
        // MEASURED AND REJECTED (2026-07-15): naively running zen's existing
        // two-pass here under parity (`= 2` for every method) REGRESSED the
        // byteparity grid 3578/4004 -> 2299/4004, with m3-m6 going from ~70-99
        // failures each to ~400 (nearly every cell). zen's pass-0/pass-1 is NOT
        // semantically libwebp's StatLoop: libwebp's stats pass uses
        // `rd_opt = (method >= 3 || do_search) ? RD_OPT_BASIC : RD_OPT_NONE`
        // (so m5/m6 stat with BASIC, not trellis), never emits, and its token
        // loop then calls `ResetTokenStats` on the last pass and re-finalizes
        // probabilities from THAT pass's own stats every `max_count` MBs.
        // A faithful port has to reproduce those semantics; do not re-attempt
        // by flipping this count.
        let num_passes: usize = if self.multi_pass_stats && self.method == 4 {
            2
        } else {
            1
        };

        // Stats accumulators (populated during last pass)
        let mut final_sse_y: u64 = 0;
        let mut final_sse_u: u64 = 0;
        let mut final_sse_v: u64 = 0;
        let mut final_block_count_i4: u32 = 0;
        let mut final_block_count_i16: u32 = 0;
        let mut final_skip_mb: u32 = 0;

        for pass in 0..num_passes {
            let is_last_pass = pass == num_passes - 1;

            self.fast_probe_snapshot = None;
            self.fast_probe_skip_count = None;
            self.direct_emit_active = false;
            self.fast_probe_stat_limit = if self.method == 0 && !self.do_search && oracle.is_none()
            {
                Some(if num_mb > 200 { num_mb >> 2 } else { 50 })
            } else {
                None
            };

            // Clear token buffer for this pass. Under m0 fast_probe, only the
            // first `limit` MBs (25%) are buffered before switching to direct
            // emission, so size the buffer to that prefix (4× smaller).
            let buf_mbs = self
                .fast_probe_stat_limit
                .map_or(num_mb, |limit| limit.min(num_mb));
            let mut tb = residuals::TokenBuffer::with_estimated_capacity(buf_mbs);
            tb.set_cat56_stat_node9(
                self.cost_model == super::api::CostModel::StrictLibwebpParity && self.method >= 3,
            );
            self.token_buffer = Some(tb);

            // Reset statistics only on first pass or last pass (matches libwebp).
            // For intermediate passes, statistics ACCUMULATE across passes, giving
            // a more robust probability estimate based on multiple encodings.
            if pass == 0 || is_last_pass {
                self.proba_stats.reset();
            }

            // Clear stored info - we only keep the last pass's results
            self.stored_mb_info.clear();
            self.stored_mb_info.reserve(num_mb);
            // stored_mb_coeffs is only needed for multi-pass re-encoding.
            // Since num_passes == 1, skip the 1.6MB allocation entirely.
            if num_passes > 1 {
                self.stored_mb_coeffs.clear();
                self.stored_mb_coeffs.reserve(num_mb);
            }

            if pass > 0 {
                // Pass 1+: Apply updated probabilities from previous pass
                // This gives us image-specific cost tables for mode selection and trellis
                if let Some(ref updated) = self.updated_probs {
                    self.token_probs = *updated;
                }

                // Recalculate level_costs from the new probabilities
                // This is the key to multi-pass: trellis and mode selection use
                // empirical costs, potentially making different (better) decisions
                self.level_costs.mark_dirty();
                self.level_costs.calculate(&self.token_probs);
            }

            // Reset all encoder state for this pass
            self.reset_for_new_pass();

            // Mid-stream refresh interval: roughly every total_mb/8 macroblocks
            let max_count = (num_mb / 8).max(96) as i32; // MIN_COUNT = 96 (matches libwebp)
            let mut refresh_countdown = max_count;

            let mut total_mb: u32 = 0;
            let mut skip_mb: u32 = 0;
            let mut block_count_i4: u32 = 0;
            let mut block_count_i16: u32 = 0;
            // SSE accumulators for PSNR computation
            let mut sse_y: u64 = 0;
            let mut sse_u: u64 = 0;
            let mut sse_v: u64 = 0;
            let y_stride = usize::from(self.macroblock_width) * 16;
            let uv_stride = usize::from(self.macroblock_width) * 8;
            let mut last_progress_pct: u8 = 0;

            // Pre-allocate `mb_lambda_scale` once before the final pass if patch
            // RDO races per-MB lambda multipliers.
            if is_last_pass
                && oracle.is_some()
                && self.patch_search.is_some_and(|p| p.race_lambda)
                && self.mb_lambda_scale.is_empty()
            {
                let mut scales = crate::decoder::alloc_util::alloc_zeroed_typed::<u16>(
                    self.alloc_pref,
                    false,
                    num_mb,
                )
                .map_err(super::api::alloc_failed_error)?;
                scales.fill(super::spatial_rdo::LAMBDA_SCALE_ONE);
                self.mb_lambda_scale = scales;
            }

            // ===== ENCODING PASS =====
            // Each pass does full encoding: mode selection + transform + quantize + record
            let mut row_state = MbRowState {
                total_mb,
                skip_mb,
                block_count_i4,
                block_count_i16,
                sse_y,
                sse_u,
                sse_v,
                refresh_countdown,
            };
            for mby in 0..self.macroblock_height {
                let row_oracle = if is_last_pass {
                    oracle.as_deref_mut()
                } else {
                    None
                };
                self.encode_mb_row(
                    mby,
                    y_stride,
                    uv_stride,
                    num_passes,
                    max_count,
                    is_last_pass,
                    &mut row_state,
                    row_oracle,
                    stop,
                )?;

                // Report progress after each row
                let pct = ((u32::from(mby) + 1) * 100 / u32::from(self.macroblock_height)) as u8;
                if pct > last_progress_pct {
                    last_progress_pct = pct;
                    progress
                        .on_progress(pct.min(99))
                        .map_err(|e| at!(EncodeError::from(e)))?; // cap at 99, report 100 after finalize
                }
            }
            total_mb = row_state.total_mb;
            skip_mb = row_state.skip_mb;
            block_count_i4 = row_state.block_count_i4;
            block_count_i16 = row_state.block_count_i16;
            sse_y = row_state.sse_y;
            sse_u = row_state.sse_u;
            sse_v = row_state.sse_v;
            refresh_countdown = row_state.refresh_countdown;
            let _ = refresh_countdown; // consumed when the pass ends

            // Compute skip probability from actual data.
            // libwebp gates per-MB skip-bit emission on `skip_proba < SKIP_PROBA_THRESHOLD (250)`
            // (libwebp `src/enc/frame_enc.c:118-132` `FinalizeSkipProba` / `use_skip_proba`).
            // When fewer than ~2% of MBs are skip-eligible, the per-MB skip bit costs more than
            // it saves, so libwebp signals `use_skip_proba=0` in the frame header and omits the
            // per-MB skip bits entirely — the decoder then assumes every MB has residual data.
            //
            // We now record EOB-at-0 tokens for every skipped MB during the encode loop (matches
            // libwebp's `RecordTokens` behavior — `frame_enc.c:415`), and the token buffer tracks
            // per-MB span offsets via `begin_mb()`. At emit time:
            //   - `use_skip_proba=0` (`macroblock_no_skip_coeff = None`): emit ALL tokens — the
            //     decoder reads residuals for every MB, so the EOB tokens for skipped MBs are
            //     exactly what it expects.
            //   - `use_skip_proba=1` (`Some(prob)`): the per-MB skip flag tells the decoder which
            //     MBs to skip; we filter those MBs' tokens out of the emission stream so the
            //     decoder sees the residuals exactly where it expects them.
            // This is the full #25 fix — the gate now fires whenever `prob >= 250`, not only
            // when `skip_mb == 0`.
            if !self.direct_emit_active {
                if self.cost_model == super::api::CostModel::StrictLibwebpParity {
                    if self.method >= 3 || !self.segments_enabled {
                        self.macroblock_no_skip_coeff = None;
                    } else {
                        let total = u64::from(total_mb);
                        let nb_skip = u64::from(self.fast_probe_skip_count.unwrap_or(skip_mb));
                        let skip_proba =
                            ((total - nb_skip) * 255).checked_div(total).unwrap_or(255) as u8;
                        const SKIP_PROBA_THRESHOLD: u8 = 250; // frame_enc.c:111
                        self.macroblock_no_skip_coeff = if skip_proba < SKIP_PROBA_THRESHOLD {
                            Some(skip_proba)
                        } else {
                            None
                        };
                    }
                } else if total_mb > 0 {
                    let non_skip_mb = total_mb - skip_mb;
                    let prob = ((255 * non_skip_mb + total_mb / 2) / total_mb).min(255) as u8;
                    const SKIP_PROBA_THRESHOLD: u8 = 250;
                    if prob >= SKIP_PROBA_THRESHOLD {
                        self.macroblock_no_skip_coeff = None;
                    } else {
                        self.macroblock_no_skip_coeff = Some(prob.clamp(1, 254));
                    }
                }

                // Finalize probabilities from this pass (used by next pass or final emission)
                self.compute_updated_probabilities();
            }

            // Save stats from final pass
            final_sse_y = sse_y;
            final_sse_u = sse_u;
            final_sse_v = sse_v;
            final_block_count_i4 = block_count_i4;
            final_block_count_i16 = block_count_i16;
            final_skip_mb = skip_mb;
        }

        // ===== FINALIZE: write bitstream =====

        // Bump per-segment loop-filter strength based on observed edge
        // magnitudes (port of libwebp's `VP8AdjustFilterStrength`, called
        // from `PostLoopFinalize` in `frame_enc.c:730`). Must run before
        // the header writer reads `frame.filter_level` and per-segment
        // `loopfilter_level` deltas. #34
        self.adjust_filter_strength();

        // Write compressed frame header (includes probability updates)
        if oracle.is_some() && self.patch_search.is_some_and(|p| p.race_segments) {
            self.recompute_segment_tree_probs();
        }
        self.encode_compressed_frame_header();

        // Write macroblock headers from stored info.
        // Take the vec out to avoid borrow conflict with self.write_macroblock_header.
        let stored_mb_info = mem::take(&mut self.stored_mb_info);

        // Reset b-pred tracking state for header writing
        for pred in self.top_b_pred.iter_mut() {
            *pred = IntraMode::default();
        }
        self.left_b_pred = [IntraMode::default(); 4];

        let mb_w = usize::from(self.macroblock_width);
        for (idx, mb_info) in stored_mb_info.iter().enumerate() {
            let mbx = idx % mb_w;
            if mbx == 0 {
                self.left_b_pred = [IntraMode::default(); 4];
            }
            self.write_macroblock_header(mb_info, mbx);
        }

        // Emit tokens to partition using final probabilities.
        // When the per-MB skip flag is in use (`macroblock_no_skip_coeff = Some`),
        // skip the recorded EOB tokens for MBs whose `coeffs_skipped=true` flag was
        // already written into the header — the decoder reads no residuals for them.
        // When the gate fires (`= None`), every MB's tokens are emitted unconditionally,
        // matching libwebp's `use_skip_proba=0` path. (#25)
        if !self.direct_emit_active {
            let final_probs = self.updated_probs.as_ref().unwrap_or(&self.token_probs);
            let token_buf = self.token_buffer.take().unwrap();
            if self.macroblock_no_skip_coeff.is_some() {
                // Build skip mask from stored MB info (already moved out into local `stored_mb_info`).
                let skip_mask: Vec<bool> =
                    stored_mb_info.iter().map(|m| m.coeffs_skipped).collect();
                token_buf.emit_tokens_filtered(&mut self.partitions[0], final_probs, &skip_mask);
            } else {
                token_buf.emit_tokens(&mut self.partitions[0], final_probs);
            }
        }

        // Assemble output
        let compressed_header_encoder = mem::take(&mut self.encoder);
        let compressed_header_bytes = compressed_header_encoder.flush_and_get_buffer();

        // VP8 frame tag encodes partition 0 size in 19 bits (max 524,287 bytes).
        // Exceeding this produces a corrupt bitstream that decoders reject.
        const VP8_MAX_PARTITION0_SIZE: u32 = (1 << 19) - 1;
        let partition0_size = compressed_header_bytes.len() as u32;
        if partition0_size > VP8_MAX_PARTITION0_SIZE {
            return Err(at!(EncodeError::Partition0Overflow {
                size: partition0_size,
                max: VP8_MAX_PARTITION0_SIZE,
            }));
        }

        self.write_uncompressed_frame_header(partition0_size);

        self.writer.write_all(&compressed_header_bytes);

        self.write_partitions();

        // VP8 bitstream even-length padding.
        //
        // libwebp pads the whole VP8 bitstream to an even length and counts
        // the pad byte INSIDE the VP8 chunk size (`syntax_enc.c`
        // `VP8EncWrite`: `pad = vp8_size & 1; vp8_size += pad;`, then
        // `PutVP8Header(pic, vp8_size)` writes the padded, even size). The
        // pad byte therefore lives inside the `VP8 ` chunk and the chunk needs
        // no separate RIFF alignment byte.
        //
        // zenwebp's default emits the true (possibly odd) bitstream length as
        // the chunk size and lets `write_chunk` add the spec-standard RIFF
        // padding byte AFTER the chunk (not counted in the chunk size). Both
        // are valid WebP and decode identically, but they differ in the
        // `VP8 ` chunk-size field (and pad-byte position) whenever the stream
        // is odd-length — which blocks byte-identity with libwebp on ~half of
        // all inputs. Under `StrictLibwebpParity`, append the pad here so it
        // lands inside the chunk exactly as libwebp does; `write_chunk` then
        // sees an even payload and adds no further padding.
        if self.cost_model == super::api::CostModel::StrictLibwebpParity
            && self.writer.len() % 2 == 1
        {
            self.writer.push(0);
        }

        // Clean up
        self.stored_mb_info.clear();

        // Build encoding statistics
        let num_pixels_y =
            u64::from(self.macroblock_width) * 16 * u64::from(self.macroblock_height) * 16;
        let num_pixels_uv =
            u64::from(self.macroblock_width) * 8 * u64::from(self.macroblock_height) * 8;

        let psnr_y = sse_to_psnr(final_sse_y, num_pixels_y);
        let psnr_u = sse_to_psnr(final_sse_u, num_pixels_uv);
        let psnr_v = sse_to_psnr(final_sse_v, num_pixels_uv);
        let total_sse = final_sse_y + final_sse_u + final_sse_v;
        let total_pixels = num_pixels_y + 2 * num_pixels_uv;
        let psnr_all = sse_to_psnr(total_sse, total_pixels);

        let mut stats = super::api::EncodeStats {
            psnr: [psnr_y, psnr_u, psnr_v, psnr_all, 0.0],
            block_count_i4: final_block_count_i4,
            block_count_i16: final_block_count_i16,
            block_count_skip: final_skip_mb,
            ..Default::default()
        };

        // Fill segment info
        for (i, segment) in self.segments.iter().enumerate().take(4) {
            stats.segment_quant[i] = segment.quant_index;
            stats.segment_level[i] = self.frame.filter_level;
        }

        progress
            .on_progress(100)
            .map_err(|e| at!(EncodeError::from(e)))?;

        Ok(stats)
    }

    /// Encode a single macroblock row.
    ///
    /// Resets per-row left state, walks every `mbx` in the row, and forwards
    /// per-MB work into [`Self::encode_macroblock`]. Cancellation checks fire
    /// every 16 MBs on the stock path (and every MB when a `PatchSession`
    /// oracle is attached) via `stop.check()`.
    /// Mutates `row_state` and all per-row encoder state in `self`.
    #[allow(clippy::too_many_arguments)]
    fn encode_mb_row<'o>(
        &mut self,
        mby: u16,
        y_stride: usize,
        uv_stride: usize,
        num_passes: usize,
        max_count: i32,
        is_last_pass: bool,
        row_state: &mut MbRowState,
        mut oracle: Option<&mut (dyn super::patch_rdo::MbPatchOracle + 'o)>,
        stop: &dyn enough::Stop,
    ) -> super::api::EncodeResult<()> {
        // Reset left state for start of row
        self.left_complexity = Complexity::default();
        self.left_b_pred = [IntraMode::default(); 4];
        self.left_derr = [[0; 2]; 2]; // reset chroma error diffusion for row start
        self.left_border_y = [129u8; 16 + 1];
        self.left_border_u = [129u8; 8 + 1];
        self.left_border_v = [129u8; 8 + 1];

        let needs_mid_row_refresh = self.method >= 3 || self.partition_limit >= 100;
        let check_every_mb = oracle.is_some();
        for mbx in 0..self.macroblock_width {
            // Check for cancellation every MB under patch RDO (<= 20 ms latency),
            // or every 16 MBs on the stock path.
            if check_every_mb || row_state.total_mb & 15 == 0 {
                stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            }

            // Mid-stream probability refresh (like libwebp's VP8EncTokenLoop).
            // Only needed when mid-frame RD mode selection reads `updated_probs`
            // or `level_costs`; RD_OPT_NONE (m0-m2 without RD fallback) only
            // finalizes probabilities once at frame end.
            if needs_mid_row_refresh {
                row_state.refresh_countdown -= 1;
                if row_state.refresh_countdown < 0 {
                    let _changed = self.compute_updated_probabilities();
                    #[cfg(feature = "__mode_debug")]
                    if std::env::var("REFRESHDBG").is_ok() {
                        let s = self.proba_stats.stats[3][1][2];
                        let split = |v: u32| (v & 0xffff, (v >> 16) & 0xffff); // (nb, total)
                        eprintln!(
                            "REFRESH at mb({mbx},{mby}) changed={_changed} prob[3][1][2]={:?}",
                            self.updated_probs.as_ref().map(|p| p[3][1][2])
                        );
                        eprintln!(
                            "  stats[3][1][2] (nb,total) per proba idx: {:?}",
                            (0..11).map(|i| split(s[i])).collect::<alloc::vec::Vec<_>>()
                        );
                    }
                    let tuned_refresh = self.cost_model == super::api::CostModel::ZenwebpDefault
                        && (3..=4).contains(&self.method);
                    if (self.cost_model == super::api::CostModel::StrictLibwebpParity
                        || tuned_refresh)
                        && let Some(updated) = self.updated_probs
                    {
                        self.level_costs.mark_dirty();
                        self.level_costs.calculate(&updated);
                    }
                    row_state.refresh_countdown = max_count;
                }
            }

            self.encode_macroblock(
                mbx,
                mby,
                y_stride,
                uv_stride,
                num_passes,
                is_last_pass,
                row_state,
                oracle.as_deref_mut(),
            )?;
        }

        Ok(())
    }

    fn recompute_segment_tree_probs(&mut self) {
        if !self.segments_enabled || self.segment_map.is_empty() {
            return;
        }
        let mut seg_counts = [0u32; 4];
        for &seg_id in &self.segment_map {
            seg_counts[usize::from(seg_id).min(3)] += 1;
        }
        #[allow(clippy::manual_checked_ops)]
        let get_proba = |a: u32, b: u32| -> u8 {
            let total = a + b;
            if total == 0 {
                255
            } else {
                // Clamp to 1..=255: VP8 boolean arithmetic coding forbids prob == 0
                // whenever `bit == false` can occur (e.g., a == 1, b >= 1000).
                ((255 * a + total / 2) / total).clamp(1, 255) as u8
            }
        };
        let any_nonzero = seg_counts[1] > 0 || seg_counts[2] > 0 || seg_counts[3] > 0;
        if !any_nonzero {
            self.segment_tree_probs = [255, 255, 255];
            self.segments_update_map = false;
            return;
        }
        self.segment_tree_probs[0] =
            get_proba(seg_counts[0] + seg_counts[1], seg_counts[2] + seg_counts[3]);
        self.segment_tree_probs[1] = get_proba(seg_counts[0], seg_counts[1]);
        self.segment_tree_probs[2] = get_proba(seg_counts[2], seg_counts[3]);
        // Keep the map active whenever any macroblock uses a non-zero segment,
        // even if a rare segment rounds all three tree probabilities to 255.
        self.segments_update_map = self.segments_enabled;
    }

    #[allow(clippy::type_complexity)]
    fn choose_macroblock_info_with_oracle<'o>(
        &mut self,
        mbx: usize,
        mby: usize,
        oracle: &mut (dyn super::patch_rdo::MbPatchOracle + 'o),
    ) -> super::api::EncodeResult<(
        MacroblockInfo,
        Option<alloc::boxed::Box<mode_selection::I4WinnerCarry>>,
        Option<alloc::boxed::Box<mode_selection::I16WinnerCarry>>,
        Option<alloc::boxed::Box<mode_selection::UvWinnerCarry>>,
    )> {
        use super::patch_rdo::{
            DEFAULT_LAMBDA_SCALES, MbPatchCandidate, PatchRdoStrategy, segment_id_bit_cost_q8,
        };
        use crate::decoder::yuv::{yuv_to_b, yuv_to_g, yuv_to_r};

        let search = self
            .patch_search
            .unwrap_or(super::patch_rdo::PatchSearchOptions {
                strategy: PatchRdoStrategy::CoordinateDescent,
                race_segments: true,
                race_lambda: true,
                race_intra_modes: false,
                include_segment_cost: true,
            });

        let mb_w = usize::from(self.macroblock_width);
        let mb_idx = mby * mb_w + mbx;
        let orig_seg = if self.segments_enabled && !self.segment_map.is_empty() {
            self.segment_map[mb_idx]
        } else {
            0
        };

        let mut seg_list = [0u8; 4];
        let mut seg_len = 0usize;
        if search.race_segments && self.segments_enabled && !self.segment_map.is_empty() {
            for s in 0..usize::from(self.num_segments.clamp(1, 4)) {
                let dup = seg_list[..seg_len].iter().any(|&prev| {
                    let a = &self.segments[usize::from(prev)];
                    let b = &self.segments[s];
                    a.quant_index == b.quant_index && a.loopfilter_level == b.loopfilter_level
                });
                if !dup {
                    seg_list[seg_len] = s as u8;
                    seg_len += 1;
                }
            }
        } else {
            seg_list[0] = orig_seg;
            seg_len = 1;
        }
        let segs = &seg_list[..seg_len];

        let orig_aq_trellis_only = self.aq_trellis_only;
        let orig_lambda_empty = self.mb_lambda_scale.is_empty();
        let orig_lambda_val = if !orig_lambda_empty {
            self.mb_lambda_scale[mb_idx]
        } else {
            super::spatial_rdo::LAMBDA_SCALE_ONE
        };

        let lam_storage: [u16; 3];
        let lams: &[u16] = if search.race_lambda {
            &DEFAULT_LAMBDA_SCALES
        } else {
            lam_storage = [orig_lambda_val, 0, 0];
            &lam_storage[..1]
        };

        let valid_w = usize::from(self.frame.width)
            .saturating_sub(mbx * 16)
            .clamp(1, 16) as u8;
        let valid_h = usize::from(self.frame.height)
            .saturating_sub(mby * 16)
            .clamp(1, 16) as u8;

        let build_rgb16 = |y_ws: &[u8; LUMA_BLOCK_SIZE],
                           u_ws: &[u8; CHROMA_BLOCK_SIZE],
                           v_ws: &[u8; CHROMA_BLOCK_SIZE]|
         -> [u8; 16 * 16 * 3] {
            let mut rgb = [0u8; 16 * 16 * 3];
            for py in 0..16 {
                let yr = (py + 1) * LUMA_STRIDE + 1;
                let uvr = (py / 2 + 1) * CHROMA_STRIDE + 1;
                for px in 0..16 {
                    let yv = y_ws[yr + px];
                    let uv = u_ws[uvr + px / 2];
                    let vv = v_ws[uvr + px / 2];
                    let o = (py * 16 + px) * 3;
                    rgb[o] = yuv_to_r(yv, vv);
                    rgb[o + 1] = yuv_to_g(yv, uv, vv);
                    rgb[o + 2] = yuv_to_b(yv, uv);
                }
            }
            rgb
        };

        type MbMeta = (
            MacroblockInfo,
            Option<alloc::boxed::Box<mode_selection::I4WinnerCarry>>,
            Option<alloc::boxed::Box<mode_selection::I16WinnerCarry>>,
            Option<alloc::boxed::Box<mode_selection::UvWinnerCarry>>,
            u8,
            u16,
        );

        let mut i16_recon_buf = [0u8; LUMA_BLOCK_SIZE];
        let mut i4_recon_buf = [0u8; LUMA_BLOCK_SIZE];
        let mut uv_recon_buf = ([0u8; CHROMA_BLOCK_SIZE], [0u8; CHROMA_BLOCK_SIZE]);

        let mut eval_pair = |this: &mut Self,
                             seg_id: u8,
                             lam_scale: u16,
                             cands: &mut Vec<MbPatchCandidate>,
                             metas: &mut Vec<MbMeta>| {
            if !this.segment_map.is_empty() {
                this.segment_map[mb_idx] = seg_id;
            }
            let seg_bits_q8 = if search.include_segment_cost && this.segments_update_map {
                segment_id_bit_cost_q8(seg_id, &this.segment_tree_probs)
            } else {
                0
            };
            if search.race_lambda {
                this.mb_lambda_scale[mb_idx] = lam_scale;
                this.aq_trellis_only = false;
            }
            let (i16_mode, i16_score, i16_d, i16_y2_zz, i16_blocky, i16_carry, i16_bits_q8) =
                this.pick_best_intra16_inner::<true>(mbx, mby, Some(&mut i16_recon_buf));
            let (chroma_mode, uv_carry, uv_bits_q8) =
                this.pick_best_uv_inner::<true>(mbx, mby, Some(&mut uv_recon_buf));

            let i4_res = if this.method >= 2 && this.partition_limit < 100 {
                this.pick_best_intra4_inner::<true>(
                    mbx,
                    mby,
                    i16_score,
                    search.race_intra_modes,
                    Some(&mut i4_recon_buf),
                )
            } else {
                None
            };

            let seg_id_opt = this.get_segment_id_for_mb(mbx, mby);
            let push_i16 = search.race_intra_modes || i4_res.is_none();
            if push_i16 {
                cands.push(MbPatchCandidate {
                    seg_id,
                    rate_q8: seg_bits_q8 + i16_bits_q8 + uv_bits_q8,
                    rgb16x16: build_rgb16(&i16_recon_buf, &uv_recon_buf.0, &uv_recon_buf.1),
                    valid_w,
                    valid_h,
                });
                metas.push((
                    MacroblockInfo {
                        luma_mode: i16_mode,
                        luma_bpred: None,
                        chroma_mode,
                        segment_id: seg_id_opt,
                        coeffs_skipped: false,
                        intra16_d: Some(i16_d),
                        intra16_cand_d: i16_d,
                        intra16_y2_zz: i16_y2_zz,
                        intra16_blocky: i16_blocky,
                    },
                    None,
                    i16_carry,
                    uv_carry.clone(),
                    seg_id,
                    lam_scale,
                ));
            }
            if let Some((i4_modes, _i4_score, i4_carry, i4_bits_q8)) = i4_res {
                cands.push(MbPatchCandidate {
                    seg_id,
                    rate_q8: seg_bits_q8 + i4_bits_q8 + uv_bits_q8,
                    rgb16x16: build_rgb16(&i4_recon_buf, &uv_recon_buf.0, &uv_recon_buf.1),
                    valid_w,
                    valid_h,
                });
                metas.push((
                    MacroblockInfo {
                        luma_mode: LumaMode::B,
                        luma_bpred: Some(i4_modes),
                        chroma_mode,
                        segment_id: seg_id_opt,
                        coeffs_skipped: false,
                        intra16_d: None,
                        intra16_cand_d: i16_d,
                        intra16_y2_zz: i16_y2_zz,
                        intra16_blocky: i16_blocky,
                    },
                    i4_carry,
                    None,
                    uv_carry,
                    seg_id,
                    lam_scale,
                ));
            }
        };

        oracle.begin_mb();
        let (info, i4_c, i16_c, uv_c, win_seg, win_lam) = if search.strategy
            == PatchRdoStrategy::CoordinateDescent
            && segs.len() > 1
            && lams.len() > 1
        {
            let lam0 = if lams.contains(&super::spatial_rdo::LAMBDA_SCALE_ONE) {
                super::spatial_rdo::LAMBDA_SCALE_ONE
            } else {
                lams[lams.len() / 2]
            };
            let cap_p1 = segs.len() * if search.race_intra_modes { 2 } else { 1 };
            let mut seg_cands = Vec::with_capacity(cap_p1);
            let mut seg_metas = Vec::with_capacity(cap_p1);
            for &seg_id in segs {
                eval_pair(self, seg_id, lam0, &mut seg_cands, &mut seg_metas);
            }
            let (win_s, _) = oracle.probe_candidates(mbx, mby, &seg_cands)?;
            let win_s = win_s.min(seg_metas.len() - 1);
            let mut win_cand = seg_cands.swap_remove(win_s);
            let mut win_meta = seg_metas.swap_remove(win_s);
            let win_seg_p1 = win_meta.4;

            let cap_p2 = (lams.len() - 1) * if search.race_intra_modes { 2 } else { 1 };
            let mut lam_cands = Vec::with_capacity(cap_p2);
            let mut lam_metas = Vec::with_capacity(cap_p2);
            for &lam_scale in lams {
                if lam_scale != lam0 {
                    eval_pair(self, win_seg_p1, lam_scale, &mut lam_cands, &mut lam_metas);
                }
            }
            if !lam_cands.is_empty() {
                let (win_l, improved) = oracle.probe_candidates(mbx, mby, &lam_cands)?;
                if improved {
                    let win_l = win_l.min(lam_metas.len() - 1);
                    win_cand = lam_cands.swap_remove(win_l);
                    win_meta = lam_metas.swap_remove(win_l);
                }
            }
            oracle.commit_candidate(mbx, mby, &win_cand)?;
            win_meta
        } else {
            let cap = segs.len() * lams.len() * if search.race_intra_modes { 2 } else { 1 };
            let mut cands = Vec::with_capacity(cap);
            let mut metas = Vec::with_capacity(cap);
            for &seg_id in segs {
                for &lam_scale in lams {
                    eval_pair(self, seg_id, lam_scale, &mut cands, &mut metas);
                }
            }
            let win = if cands.len() <= 1 {
                0
            } else {
                oracle
                    .probe_candidates(mbx, mby, &cands)?
                    .0
                    .min(metas.len() - 1)
            };
            let win_cand = cands.swap_remove(win);
            let win_meta = metas.swap_remove(win);
            oracle.commit_candidate(mbx, mby, &win_cand)?;
            win_meta
        };

        if !self.segment_map.is_empty() {
            self.segment_map[mb_idx] = win_seg;
        }
        if search.race_lambda {
            self.mb_lambda_scale[mb_idx] = win_lam;
            self.aq_trellis_only = false;
        } else {
            self.aq_trellis_only = orig_aq_trellis_only;
            if orig_lambda_empty {
                self.mb_lambda_scale.clear();
            } else {
                self.mb_lambda_scale[mb_idx] = orig_lambda_val;
            }
        }
        Ok((info, i4_c, i16_c, uv_c))
    }

    /// Encode a single macroblock: mode select, transform, quantize, record tokens.
    ///
    /// The orchestrator for one (mbx, mby) pair. Selects intra mode via
    /// [`Self::choose_macroblock_info`], runs DCT/transform on luma + chroma,
    /// accumulates per-MB SSE for PSNR, routes through the trellis / non-trellis
    /// quantize+record path, then appends the per-MB info to `self.stored_mb_info`.
    ///
    /// `row_state` carries per-row sums that the caller integrates into per-pass
    /// totals. Side effects on `self`: token buffer, complexity context, segment
    /// edge tracking (`max_edge_per_segment`), and `stored_mb_info` /
    /// `stored_mb_coeffs` vectors.
    #[allow(clippy::too_many_arguments)]
    fn encode_macroblock<'o>(
        &mut self,
        mbx: u16,
        mby: u16,
        y_stride: usize,
        uv_stride: usize,
        num_passes: usize,
        is_last_pass: bool,
        row_state: &mut MbRowState,
        oracle: Option<&mut (dyn super::patch_rdo::MbPatchOracle + 'o)>,
    ) -> super::api::EncodeResult<()> {
        let (macroblock_info, i4_carry, i16_carry, uv_carry) = if let Some(or) = oracle {
            self.choose_macroblock_info_with_oracle(mbx.into(), mby.into(), or)?
        } else {
            self.choose_macroblock_info(mbx.into(), mby.into())
        };

        // Update b_pred context for next macroblock's mode selection
        // This must happen during encoding pass, not just header writing
        let mbx_usize = usize::from(mbx);
        if let Some(bpred) = macroblock_info.luma_bpred {
            // I4 mode: update with per-block modes
            // top_b_pred gets the bottom row (row 3)
            for x in 0..4 {
                self.top_b_pred[mbx_usize * 4 + x] = bpred[3 * 4 + x];
            }
            // left_b_pred gets the rightmost column (column 3)
            for y in 0..4 {
                self.left_b_pred[y] = bpred[y * 4 + 3];
            }
        } else {
            // I16 mode: all context slots get the derived intra mode
            let intra_mode = macroblock_info
                .luma_mode
                .into_intra()
                .unwrap_or(IntraMode::DC);
            for x in 0..4 {
                self.top_b_pred[mbx_usize * 4 + x] = intra_mode;
            }
            for y in 0..4 {
                self.left_b_pred[y] = intra_mode;
            }
        }

        // Transform blocks (updates border state for next macroblock)
        let y_block_data = self.transform_luma_block(
            mbx.into(),
            mby.into(),
            &macroblock_info,
            i4_carry,
            i16_carry,
        );

        let (u_block_data, v_block_data) = self.transform_chroma_blocks(
            mbx.into(),
            mby.into(),
            macroblock_info.chroma_mode,
            uv_carry,
        );

        if is_last_pass && let Some((ref mut ry, ref mut ru, ref mut rv)) = self.capture_recon {
            let mx = usize::from(mbx);
            let my = usize::from(mby);
            for py in 0..16 {
                let dst = (my * 16 + py) * y_stride + mx * 16;
                let src = (py + 1) * LUMA_STRIDE + 1;
                ry[dst..dst + 16].copy_from_slice(&y_block_data.pred_block[src..src + 16]);
            }
            for py in 0..8 {
                let dst = (my * 8 + py) * uv_stride + mx * 8;
                let src = (py + 1) * CHROMA_STRIDE + 1;
                ru[dst..dst + 8].copy_from_slice(&u_block_data.pred_block[src..src + 8]);
                rv[dst..dst + 8].copy_from_slice(&v_block_data.pred_block[src..src + 8]);
            }
        }

        // Accumulate SSE for PSNR computation only when the caller needs
        // EncodeStats PSNR or target_psnr search (matches libwebp's
        // `if (enc->pic->stats != NULL)` gate).
        if self.compute_psnr {
            row_state.sse_y += u64::from(sse_16x16_luma(
                &self.frame.ybuf,
                y_stride,
                usize::from(mbx),
                usize::from(mby),
                &y_block_data.pred_block,
            ));
            row_state.sse_u += u64::from(sse_8x8_chroma(
                &self.frame.ubuf,
                uv_stride,
                usize::from(mbx),
                usize::from(mby),
                &u_block_data.pred_block,
            ));
            row_state.sse_v += u64::from(sse_8x8_chroma(
                &self.frame.vbuf,
                uv_stride,
                usize::from(mbx),
                usize::from(mby),
                &v_block_data.pred_block,
            ));
        }

        // Count block types
        if macroblock_info.luma_mode == LumaMode::B {
            row_state.block_count_i4 += 1;
        } else {
            row_state.block_count_i16 += 1;
        }

        // Quantize and record tokens.
        //
        // For non-trellis methods (0-4): quantize once into stored
        // coefficients, derive the skip from them, record from stored.
        //
        // For trellis methods (5-6): use integrated path since trellis
        // quantization depends on complexity context updated per-block.
        row_state.total_mb += 1;
        let is_i4 = macroblock_info.luma_mode == LumaMode::B;
        let first_coeff_y1 = if is_i4 { 0usize } else { 1 };

        let mut mb_info = macroblock_info;
        let store_coeffs = num_passes > 1;
        // Segment id resolved here so both trellis/non-trellis paths
        // can update `max_edge_per_segment` (#34).
        let mb_segment_id = macroblock_info.segment_id.unwrap_or(0);

        // Mark the start of this MB's tokens so we can selectively
        // suppress them at emit time when the per-MB skip flag is in
        // play (`macroblock_no_skip_coeff = Some`). When the flag is
        // omitted (`= None`), every MB's tokens are emitted, so the
        // EOB tokens we record below for skipped MBs are exactly what
        // the decoder expects (matches libwebp #25).
        if !self.direct_emit_active {
            self.token_buffer
                .as_mut()
                .expect("token buffer not initialized")
                .begin_mb();
        }

        if self.do_trellis && self.cost_model == crate::encoder::api::CostModel::StrictLibwebpParity
        {
            // libwebp's m5/m6 skip decision is `is_skipped = (rd->nz == 0)`
            // (`VP8Decimate`, quant_enc.c) — the nz of the FINAL trellis
            // quantization, not a separate simple-quant test.
            // The old separate skip test re-quantized with the simple bias,
            // which drops borderline coefficients the trellis keeps (the
            // trellis derives level0 with a NEUTRAL bias plus the sharpen
            // term, then RD-scores keeping vs dropping) — so the two disagree
            // on rare MBs. Traced at 1025469 q20 m5 sns0 mb(14,4): simple
            // quant says all-zero, the trellis keeps a single AC level=1
            // (identical trellis output on both sides), libwebp codes it and
            // zen skipped it. Record the actual levels and derive the skip
            // from them; for an all-zero MB the recorded tokens are the same
            // EOB-at-0 stream the ZERO path records, so agreeing MBs are
            // byte-unchanged. (#38)
            //
            // StoreMaxDelta runs BEFORE the skip test: libwebp stores it at
            // the end of PickBestIntra16, before the skip decision, so a
            // finally-skipped MB still feeds max_edge (see the non-trellis
            // branch below for the same ordering).
            #[cfg(feature = "__mode_debug")]
            if std::env::var("SMDBG").is_ok() {
                eprintln!(
                    "ZENSM mb({mbx},{mby}) seg={mb_segment_id} blocky={} cand_d={} min_disto={} y2_124={},{},{}",
                    macroblock_info.intra16_blocky,
                    macroblock_info.intra16_cand_d,
                    self.segments[mb_segment_id].min_disto,
                    macroblock_info.intra16_y2_zz[1],
                    macroblock_info.intra16_y2_zz[2],
                    macroblock_info.intra16_y2_zz[4],
                );
            }
            if self.store_max_edge_active()
                && macroblock_info.intra16_blocky
                && macroblock_info.intra16_cand_d > self.segments[mb_segment_id].min_disto
            {
                let y2 = macroblock_info.intra16_y2_zz;
                self.store_max_delta(mb_segment_id, &y2);
            }
            let stored_coeffs = self.record_residual_tokens_storing(
                &macroblock_info,
                mbx as usize,
                mby as usize,
                &y_block_data,
                &u_block_data,
                &v_block_data,
            );
            // Final recorded levels for one MB, format-matched to the
            // LEVFINAL dump in the instrumented libwebp's VP8Decimate
            // (libwebp--zen38trace). TARGX/TARGY select the MB. (#38)
            #[cfg(feature = "__mode_debug")]
            if std::env::var("LEVFINAL").is_ok()
                && std::env::var("TARGX").is_ok_and(|v| v == mbx.to_string())
                && std::env::var("TARGY").is_ok_and(|v| v == mby.to_string())
            {
                eprintln!("LEVFINAL mb({mbx},{mby}) type={}", i32::from(!is_i4));
                eprintln!("  y_dc: {}", fmt_levels(&stored_coeffs.y2_zigzag));
                for (b, blk) in stored_coeffs.y1_zigzag.iter().enumerate() {
                    eprintln!("  y_ac[{b:2}]: {}", fmt_levels(blk));
                }
                for (b, blk) in stored_coeffs.u_zigzag.iter().enumerate() {
                    eprintln!("  uv[{b}]: {}", fmt_levels(blk));
                }
                for (b, blk) in stored_coeffs.v_zigzag.iter().enumerate() {
                    eprintln!("  uv[{}]: {}", b + 4, fmt_levels(blk));
                }
            }
            if stored_coeffs.is_all_zero(is_i4, first_coeff_y1) {
                row_state.skip_mb += 1;
                mb_info.coeffs_skipped = true;
            }
            if store_coeffs {
                self.stored_mb_coeffs.push(stored_coeffs);
            }
        } else if self.do_trellis {
            // Tuned trellis path (m5/m6): record the FINAL (trellis) levels
            // and derive the skip from them, like the parity arm above.
            // Historically the skip was decided by a separate simple-quant
            // test (`check_all_coeffs_zero`, since removed), which disagreed
            // with the trellis on borderline coefficients — the encoder then
            // reconstructed WITH a kept coefficient (and predicted subsequent
            // MBs from it) while signaling a skip, so its reference drifted
            // from the decoder's pixels. Deriving the skip from the recorded
            // levels fixes that mismatch; measured on the 15-image A/B corpus
            // (m4 control ±0): m5 +0.011% size / +0.104 zsim, m6 +0.015% /
            // +0.097 — adopted per
            // `benchmarks/tuned_candidates_2026-07-16.md`.
            let stored_coeffs = self.record_residual_tokens_storing(
                &macroblock_info,
                mbx as usize,
                mby as usize,
                &y_block_data,
                &u_block_data,
                &v_block_data,
            );
            if stored_coeffs.is_all_zero(is_i4, first_coeff_y1) {
                row_state.skip_mb += 1;
                mb_info.coeffs_skipped = true;
            } else {
                // Track edge magnitude for I16 "blocky" MBs (#34). Gate on
                // `D > min_disto` per libwebp `quant_enc.c:1111` (issue #44);
                // flat-region MBs produce small D and are filtered out,
                // preventing the loop filter from over-bumping on synthetic
                // color-block content. (The parity variant — I16 CANDIDATE
                // gating, fired before the skip decision — lives in the
                // StrictLibwebpParity trellis branch above.)
                let blocky = stored_coeffs.is_blocky_i16();
                if self.store_max_edge_active() && !is_i4 && blocky {
                    let d = macroblock_info.intra16_d.unwrap_or(0);
                    if d > self.segments[mb_segment_id].min_disto {
                        self.store_max_delta(mb_segment_id, &stored_coeffs.y2_zigzag);
                    }
                }
            }
            if store_coeffs {
                self.stored_mb_coeffs.push(stored_coeffs);
            }
        } else if self.direct_emit_active {
            // Post-fast_probe direct emission (m0, remaining 75% of MBs):
            // probabilities and skip flag are finalized, so encode straight
            // into `partitions[0]` without touching `TokenBuffer`.
            let all_zero = (y_block_data.nz_mask
                | u32::from(u_block_data.nz_mask)
                | u32::from(v_block_data.nz_mask))
                == 0;
            if all_zero {
                row_state.skip_mb += 1;
                mb_info.coeffs_skipped = true;
                self.emit_all_zero_mb_direct(
                    is_i4,
                    mbx as usize,
                    self.macroblock_no_skip_coeff.is_some(),
                );
            } else {
                self.emit_mb_direct(
                    is_i4,
                    mbx as usize,
                    &y_block_data.y2_zigzag,
                    &y_block_data.y1_zigzag,
                    &u_block_data.zigzag,
                    &v_block_data.zigzag,
                    y_block_data.nz_mask,
                    u_block_data.nz_mask,
                    v_block_data.nz_mask,
                );
            }
        } else {
            // Non-trellis path: 1-instruction skip & blocky check via precomputed
            // per-block `nz_mask`, then record directly from block references.
            let all_zero = (y_block_data.nz_mask
                | u32::from(u_block_data.nz_mask)
                | u32::from(v_block_data.nz_mask))
                == 0;
            // libwebp records max_edge inside PickBestIntra16, which runs before
            // both the I4 override AND the skip decision — so it must fire here
            // regardless of `is_i4` or `all_zero`. See the trellis branch above.
            // (#38)
            if self.cost_model == crate::encoder::api::CostModel::StrictLibwebpParity
                && self.store_max_edge_active()
                && macroblock_info.intra16_blocky
                && macroblock_info.intra16_cand_d > self.segments[mb_segment_id].min_disto
            {
                let y2 = macroblock_info.intra16_y2_zz;
                self.store_max_delta(mb_segment_id, &y2);
            }
            let update_stats = self.fast_probe_snapshot.is_none();
            if all_zero {
                row_state.skip_mb += 1;
                mb_info.coeffs_skipped = true;
                self.record_all_zero_mb(is_i4, mbx as usize, update_stats);
            } else {
                // Track edge magnitude for I16 "blocky" MBs (#34).
                // See trellis branch above for the `D > min_disto`
                // rationale (issue #44).
                if self.cost_model != crate::encoder::api::CostModel::StrictLibwebpParity
                    && self.store_max_edge_active()
                    && !is_i4
                    && (y_block_data.nz_mask & 0x1_FFFF) == 0x1_0000
                {
                    let d = macroblock_info.intra16_d.unwrap_or(0);
                    if d > self.segments[mb_segment_id].min_disto {
                        self.store_max_delta(mb_segment_id, &y_block_data.y2_zigzag);
                    }
                }
                self.record_from_parts(
                    is_i4,
                    mbx as usize,
                    &y_block_data.y2_zigzag,
                    &y_block_data.y1_zigzag,
                    &u_block_data.zigzag,
                    &v_block_data.zigzag,
                    y_block_data.nz_mask,
                    u_block_data.nz_mask,
                    v_block_data.nz_mask,
                    update_stats,
                );
            }
            // Only store quantized coefficients when multi-pass needs them
            if store_coeffs {
                let stored_coeffs =
                    self.quantize_mb_coeffs(&y_block_data, &u_block_data, &v_block_data);
                self.stored_mb_coeffs.push(stored_coeffs);
            }
        }

        // Store macroblock info for header writing
        self.stored_mb_info.push(mb_info);

        // Freeze the proba-stat histogram at the libwebp fast_probe boundary
        // (method-0 StatLoop subset, 25% of MBs). When more MBs remain,
        // finalize probabilities & skip_proba immediately, flush the buffered
        // prefix into `partitions[0]`, drop `TokenBuffer`, and switch the
        // remaining 75% of the frame to zero-buffer direct arithmetic coding.
        if let Some(limit) = self.fast_probe_stat_limit
            && row_state.total_mb as usize == limit
            && self.fast_probe_snapshot.is_none()
        {
            self.fast_probe_snapshot = Some(self.proba_stats.clone());
            self.fast_probe_skip_count = Some(row_state.skip_mb);
            let total_mbs =
                usize::from(self.macroblock_width) * usize::from(self.macroblock_height);
            if num_passes == 1 && limit < total_mbs {
                self.compute_updated_probabilities();
                if self.cost_model == super::api::CostModel::StrictLibwebpParity
                    && !self.segments_enabled
                {
                    self.macroblock_no_skip_coeff = None;
                } else {
                    let total = total_mbs as u64;
                    let nb_skip = u64::from(row_state.skip_mb);
                    let skip_proba =
                        ((total - nb_skip) * 255).checked_div(total).unwrap_or(255) as u8;
                    const SKIP_PROBA_THRESHOLD: u8 = 250;
                    self.macroblock_no_skip_coeff = if skip_proba < SKIP_PROBA_THRESHOLD {
                        Some(skip_proba)
                    } else {
                        None
                    };
                }
                let final_probs = *self.updated_probs.as_ref().unwrap_or(&self.token_probs);
                let token_buf = self.token_buffer.take().unwrap();
                if self.macroblock_no_skip_coeff.is_some() {
                    let skip_mask: Vec<bool> = self
                        .stored_mb_info
                        .iter()
                        .map(|m| m.coeffs_skipped)
                        .collect();
                    token_buf.emit_tokens_filtered(
                        &mut self.partitions[0],
                        &final_probs,
                        &skip_mask,
                    );
                } else {
                    token_buf.emit_tokens(&mut self.partitions[0], &final_probs);
                }
                self.direct_emit_active = true;
            }
        }
        Ok(())
    }

    /// Merge segments with identical quantizer and filter settings.
    ///
    /// This reduces the number of effective segments when different alpha regions
    /// end up with the same quantization and filter parameters. Reducing segment
    /// count can save bits in the bitstream.
    ///
    /// Ported from libwebp's SimplifySegments.
    #[allow(clippy::needless_range_loop)] // s1 indexes both seg_map and self.segments
    fn simplify_segments(&mut self) {
        // Map from old segment ID to new segment ID
        let mut seg_map = [0u8, 1, 2, 3];
        let num_segments = self.num_segments as usize;
        let mut num_final_segments = 1usize;

        // Check each segment starting from 1 to see if it matches an earlier segment
        for s1 in 1..num_segments {
            let seg1 = &self.segments[s1];
            let mut found = false;

            // Check if we already have a segment with same quant_index and loopfilter_level
            for s2 in 0..num_final_segments {
                let seg2 = &self.segments[s2];
                if seg1.quant_index == seg2.quant_index
                    && seg1.loopfilter_level == seg2.loopfilter_level
                {
                    seg_map[s1] = s2 as u8;
                    found = true;
                    break;
                }
            }

            if !found {
                // This is a new unique segment
                seg_map[s1] = num_final_segments as u8;
                if num_final_segments != s1 {
                    // Move segment data to its new position
                    self.segments[num_final_segments] = self.segments[s1].clone();
                }
                num_final_segments += 1;
            }
        }

        // If we reduced segments, remap the segment map
        if num_final_segments < num_segments {
            for seg_id in &mut self.segment_map {
                *seg_id = seg_map[*seg_id as usize];
            }
            self.num_segments = num_final_segments as u8;

            // Replicate trailing segment infos (cosmetic, required by bitstream syntax)
            for i in num_final_segments..num_segments {
                self.segments[i] = self.segments[num_final_segments - 1].clone();
            }
        }
    }

    /// Analyze image complexity and assign macroblocks to segments.
    ///
    /// This performs a DCT-based analysis pass (ported from libwebp) to:
    /// 1. Compute "alpha" (compressibility) for each macroblock using DCT histogram
    /// 2. Build a histogram of alpha values
    /// 3. Use k-means clustering to assign macroblocks to 4 segments
    /// 4. Configure per-segment quantization based on alpha
    ///
    /// Segments allow different quantization for different image regions:
    /// - Flat areas (high alpha from segment perspective) can use more aggressive quantization
    /// - Textured areas (low alpha) need finer quantization to preserve detail
    ///
    /// Ported from libwebp's VP8EncAnalyze / MBAnalyze.
    fn analyze_and_assign_segments(
        &mut self,
        quality: u8,
        stop: Option<&dyn enough::Stop>,
    ) -> super::api::EncodeResult<()> {
        let y_stride = usize::from(self.macroblock_width * 16);
        let uv_stride = usize::from(self.macroblock_width * 8);
        let width = usize::from(self.frame.width);
        let height = usize::from(self.frame.height);

        let collect_mode_hints = self.method <= 1
            && (self.partition_limit < 100
                || self.cost_model == super::api::CostModel::StrictLibwebpParity);
        let full_analysis = analyze_image_cancellable(
            &self.frame.ybuf,
            &self.frame.ubuf,
            &self.frame.vbuf,
            width,
            height,
            y_stride,
            uv_stride,
            self.method,
            self.sns_strength,
            self.cost_model,
            i32::from(quality),
            collect_mode_hints,
            stop,
        )
        .map_err(|e| at!(EncodeError::from(e)))?;
        let analysis = full_analysis.result;

        // Auto-detect content type when Preset::Auto is selected.
        // Runs after analyze_image (reuses alpha histogram, nearly free).
        if self.preset == super::api::Preset::Auto {
            let content_type = classify_image_type(
                &self.frame.ybuf,
                width,
                height,
                y_stride,
                &analysis.alpha_histogram,
            );
            let (sns, filter, sharp, segs) = content_type_to_tuning(content_type);
            self.sns_strength = sns;
            self.filter_strength = filter;
            self.filter_sharpness = sharp;
            self.num_segments = segs;
        }

        // Apply optional 1-pass spatial cue alpha bias before k-means clustering.
        let (biased_alphas, biased_hist);
        let (mb_alphas_ref, alpha_hist_ref) = if let Some(ref bias) = self.mb_alpha_bias
            && bias.len() == analysis.mb_alphas.len()
        {
            let mut alphas = Vec::with_capacity(analysis.mb_alphas.len());
            let mut hist = [0u32; 256];
            for (&a, &b) in analysis.mb_alphas.iter().zip(bias.iter()) {
                let adj = (i32::from(a) + i32::from(b)).clamp(0, 255) as u8;
                alphas.push(adj);
                hist[adj as usize] += 1;
            }
            biased_alphas = alphas;
            biased_hist = hist;
            (biased_alphas.as_slice(), &biased_hist)
        } else {
            (analysis.mb_alphas.as_slice(), &analysis.alpha_histogram)
        };

        // Use k-means to assign segments
        // weighted_average is computed from final cluster centers, matching libwebp
        let (centers, alpha_to_segment, mid_alpha) =
            assign_segments_kmeans(alpha_hist_ref, usize::from(self.num_segments));

        // Assign segment IDs to macroblocks
        self.segment_map = mb_alphas_ref
            .iter()
            .map(|&alpha| alpha_to_segment[alpha as usize])
            .collect();

        // Store FastMBAnalyze mode hints from the analysis pass.
        self.fast_mb_hints = analysis.mb_mode_hints.unwrap_or_default();
        self.fast_mb_uv_hints = analysis.mb_uv_hints.unwrap_or_default();

        if self.num_segments > 1 && self.smooth_segment_map {
            super::cost::smooth_segment_map(
                &mut self.segment_map,
                usize::from(self.macroblock_width),
                usize::from(self.macroblock_height),
            );
        }

        self.apply_segment_quantization(quality, &centers, mid_alpha, analysis.uv_alpha_avg);
        self.populate_openloop_activity_lambda(
            &analysis.mb_alphas,
            &full_analysis.mb_masking,
            &full_analysis.mb_min_activity,
        );
        Ok(())
    }

    /// Apply per-segment quantization, filter deltas, simplification, and tree
    /// probabilities from already-computed k-means centers and `self.segment_map`.
    /// Shared by both fresh `analyze_and_assign_segments` and cached search trials
    /// so cached multi-pass encodes are bit-identical to fresh single-pass encodes.
    fn apply_segment_quantization(
        &mut self,
        quality: u8,
        centers: &[u8],
        mid_alpha: i32,
        uv_alpha_avg: i32,
    ) {
        // Find min and max of centers for alpha transformation (libwebp SetSegmentAlphas)
        let min_center = centers.iter().copied().min().unwrap_or(0) as i32;
        let max_center = centers.iter().copied().max().unwrap_or(255) as i32;
        let effective_range = if max_center == min_center {
            1
        } else {
            max_center - min_center
        };

        // Configure per-segment quantization using preset's SNS strength
        let sns_strength = self.sns_strength;

        // Compute UV quant deltas from uv_alpha average (from libwebp's VP8SetSegmentParams)
        const MID_UV_ALPHA: i32 = 64;
        const MIN_UV_ALPHA: i32 = 30;
        const MAX_UV_ALPHA: i32 = 100;
        const MAX_DQ_UV: i32 = 6;
        const MIN_DQ_UV: i32 = -4;

        let dq_uv_ac =
            (uv_alpha_avg - MID_UV_ALPHA) * (MAX_DQ_UV - MIN_DQ_UV) / (MAX_UV_ALPHA - MIN_UV_ALPHA);
        let dq_uv_ac = (dq_uv_ac * i32::from(sns_strength) / 100).clamp(MIN_DQ_UV, MAX_DQ_UV);
        let dq_uv_dc = (-4 * i32::from(sns_strength) / 100).clamp(-15, 15);

        // Write UV quant deltas to the bitstream header (luma DC/Y2 deltas are
        // derived from `base_quant_index_new` after pass 1 below).
        if dq_uv_dc != 0 {
            self.quantization_indices.uvdc_delta = Some(dq_uv_dc as i8);
        }
        if dq_uv_ac != 0 {
            self.quantization_indices.uvac_delta = Some(dq_uv_ac as i8);
        }

        // libwebp uses segment 0's modulated quantizer + filter as the bitstream
        // base (`enc->base_quant = enc->dqm[0].quant;` at `quant_enc.c:404`), so
        // segment 0's delta is always 0 (saves ~9 bits per non-zero delta in the
        // segment header). zenwebp previously used the unmodulated
        // `quality_to_quant_index(quality)`, making segment 0 always carry a
        // non-zero delta when SNS modulation was active. (#30 C)
        //
        // Pass 1 computes the per-segment (quant, filter) tuples; segment 0's
        // values then become the bitstream base, and pass 2 (the matrix-init
        // loop below) writes deltas relative to that.
        let mut seg_quant_indices = [0u8; 4];
        let mut seg_filters = [0u8; 4];
        for (seg_idx, &center) in centers.iter().enumerate() {
            let center = center as i32;
            let transformed_alpha = (255 * (center - mid_alpha) / effective_range).clamp(-127, 127);
            let beta = (255 * (center - min_center) / effective_range).clamp(0, 255) as u8;
            // Parity needs libwebp's exact libm pow chain — the fast
            // approximation flips the truncated quant index at integer
            // boundaries (synth 33x17 q90: seg1 12 vs 11). (#38)
            let mut seg_quant_index =
                if self.cost_model == super::api::CostModel::StrictLibwebpParity {
                    super::analysis::compute_segment_quant_libm(
                        quality,
                        transformed_alpha,
                        sns_strength,
                    )
                } else {
                    compute_segment_quant(quality, transformed_alpha, sns_strength)
                };
            // target_zensim per-segment correction: apply additive
            // override (clamped) AFTER SNS modulation. `None` (default)
            // leaves the value untouched, so non-target-zensim encodes
            // are bit-identical to before.
            if let Some(deltas) = self.segment_quant_overrides {
                let delta = deltas.get(seg_idx).copied().unwrap_or(0) as i32;
                seg_quant_index = (i32::from(seg_quant_index) + delta).clamp(0, 127) as u8;
            }
            // libwebp's `SetupFilterStrength` reads `filter_hdr.sharpness` at
            // the TOP of the function but only assigns it from the config at
            // the BOTTOM (`quant_enc.c:294`) — so the per-segment strength
            // derivation always sees the PREVIOUS call's sharpness, which at
            // the default single pass is the zero-initialized value. Dumped
            // live (LIBFS, config sharpness=1): `base = qstep` — the identity
            // row 0, not row 1. The header sharpness field and
            // `VP8AdjustFilterStrength` use the real config value. Parity
            // reproduces the stale read (0); the tuned default keeps zen's
            // read-through behavior, deriving strength with the same
            // sharpness the decoder will actually filter with. (#38)
            let eff_sharp = self.effective_filter_sharpness();
            let strength_sharpness =
                if self.cost_model == super::api::CostModel::StrictLibwebpParity {
                    0
                } else {
                    eff_sharp
                };
            let raw_seg_filter = super::cost::compute_filter_level_with_beta(
                seg_quant_index,
                strength_sharpness,
                self.filter_strength,
                beta,
            );
            let seg_filter = self.scale_filter_level(raw_seg_filter);
            seg_quant_indices[seg_idx] = seg_quant_index;
            seg_filters[seg_idx] = seg_filter;
        }

        let base_quant_index_new = seg_quant_indices[0];
        let base_filter_new = seg_filters[0];
        self.quantization_indices.yac_abs = base_quant_index_new;
        let dq_dc = self.perceptual_dc_delta(base_quant_index_new);
        let (dq_ydc, dq_y2dc, dq_y2ac) = (dq_dc, dq_dc, dq_dc);
        self.quantization_indices.ydc_delta = (dq_ydc != 0).then_some(dq_ydc as i8);
        self.quantization_indices.y2dc_delta = (dq_y2dc != 0).then_some(dq_y2dc as i8);
        self.quantization_indices.y2ac_delta = (dq_y2ac != 0).then_some(dq_y2ac as i8);
        self.frame.sharpness_level = self.effective_filter_sharpness();

        // Update the frame-level filter strength to match segment 0's
        // SNS-modulated value. libwebp's `SetupFilterStrength` does this
        // unconditionally (`quant_enc.c:293`):
        //   `enc->filter_hdr.level = enc->dqm[0].fstrength;`
        //
        // Without this, `frame.filter_level` is left at the value
        // `setup_encoding` computed from the *un-modulated* base quant
        // index, which is much lower than segment 0's post-SNS quant.
        // Per-segment `loopfilter_level` deltas are then computed against
        // the wrong base, leaving every segment's absolute filter level
        // ~10–12 below libwebp's. This was previously masked by #34's
        // unfiltered `store_max_delta` bumping the strength back up, but
        // once the proper `D > min_disto` gate (#44) prunes flat-region
        // contributions, the under-filtering became visible as a 5–18
        // zensim regression on smooth gradients at low quality.
        self.frame.filter_level = base_filter_new;

        for seg_idx in 0..centers.len() {
            let seg_quant_index = seg_quant_indices[seg_idx];
            let seg_quant_usize = seg_quant_index as usize;

            // Compute the delta from segment 0's modulated quant.
            let delta = seg_quant_index as i8 - base_quant_index_new as i8;

            // Use the per-segment filter level computed in pass 1; delta is
            // relative to segment 0's filter (the new bitstream base).
            let seg_filter = seg_filters[seg_idx];
            let filter_delta = (seg_filter as i8) - (base_filter_new as i8);

            // Apply luma DC/Y2 and UV quant deltas (RFC 6386 §9.6 / libwebp SetupMatrices)
            let ydc_idx = (seg_quant_usize as i32 + dq_ydc).clamp(0, 127) as usize;
            let y2dc_idx = (seg_quant_usize as i32 + dq_y2dc).clamp(0, 127) as usize;
            let y2ac_idx = (seg_quant_usize as i32 + dq_y2ac).clamp(0, 127) as usize;
            let uv_dc_idx = (seg_quant_usize as i32 + dq_uv_dc).clamp(0, 117) as usize;
            let uv_ac_idx = (seg_quant_usize as i32 + dq_uv_ac).clamp(0, 127) as usize;

            let mut segment = Segment {
                ydc: DC_QUANT[ydc_idx],
                yac: AC_QUANT[seg_quant_usize],
                y2dc: DC_QUANT[y2dc_idx] * 2,
                // Y2 AC uses libwebp's dedicated `kAcTable2` lookup (`quant_enc.c:236`,
                // verified byte-identical to our `VP8_AC_TABLE2`). Previously we
                // synthesized the value as `kAcTable * 155/100` which deviates by up
                // to ~10% at mid-quantizer. Decoder side updated to match (#24).
                y2ac: VP8_AC_TABLE2[y2ac_idx] as i16,
                uvdc: DC_QUANT[uv_dc_idx],
                uvac: AC_QUANT[uv_ac_idx],
                quantizer_level: delta,
                loopfilter_level: filter_delta,
                quant_index: seg_quant_index,
                ..Default::default()
            };
            segment.init_matrices(self.sns_strength, self.method, self.cost_model);
            self.segments[seg_idx] = segment;
        }

        // The VP8 segment header always carries 4 quant + 4 filter slots.
        // `SimplifySegments` (below) fills the `[num_final..config]` slots with the
        // last surviving segment (`dqm[num_final-1]`), matching libwebp. But the
        // slots BEYOND the configured count — `[config..4]` — are never touched by
        // either the k-means (0..config) or SimplifySegments (..config); libwebp
        // leaves them at their base/segment-0 values, so `PutSegmentHeader` emits
        // seg0's quant+filter for them (verified: a 2-segment encode has
        // `dqm[2] == dqm[3] == dqm[0]`). zenwebp left them holding segment-1's
        // values, diverging the segment header on every segs<4 encode. Match
        // libwebp under parity by pointing `[config..4]` at segment 0 (delta 0 →
        // absolute = base). Use the pre-simplify count so we don't clobber
        // SimplifySegments' correct `[num_final..config]` replication.
        let config_num_segments = self.num_segments as usize;

        // Simplify segments by merging those with identical quant and filter settings
        // This can reduce the number of effective segments and save bits in the bitstream
        if self.num_segments > 1 {
            self.simplify_segments();
        }

        if self.cost_model == super::api::CostModel::StrictLibwebpParity {
            for i in config_num_segments..self.segments.len() {
                self.segments[i] = self.segments[0].clone();
            }
        }

        // Compute segment tree probabilities from actual distribution
        // This matches libwebp's SetSegmentProbas
        let mut seg_counts = [0u32; 4];
        for &seg_id in &self.segment_map {
            seg_counts[seg_id as usize] += 1;
        }

        // Segment tree uses 3 probabilities for binary splits:
        // prob[0] = P(segment < 2), prob[1] = P(segment == 0 | segment < 2)
        // prob[2] = P(segment == 2 | segment >= 2)
        #[allow(clippy::manual_checked_ops)]
        let get_proba = |a: u32, b: u32| -> u8 {
            let total = a + b;
            if total == 0 {
                255 // default
            } else {
                ((255 * a + total / 2) / total) as u8
            }
        };

        self.segment_tree_probs[0] =
            get_proba(seg_counts[0] + seg_counts[1], seg_counts[2] + seg_counts[3]);
        self.segment_tree_probs[1] = get_proba(seg_counts[0], seg_counts[1]);
        self.segment_tree_probs[2] = get_proba(seg_counts[2], seg_counts[3]);

        // Only enable update_map if probabilities differ from default (255)
        let should_update_map = self.segment_tree_probs[0] != 255
            || self.segment_tree_probs[1] != 255
            || self.segment_tree_probs[2] != 255;

        // libwebp writes `segmentation_enabled = (num_segments > 1)`
        // (`PutSegmentHeader`, after `SimplifySegments` collapses equivalent
        // segments — `quant_enc.c`). When the segments collapse to 1 (uniform
        // quant + filter, e.g. sns=0 where the SNS quantizer spread is 0),
        // libwebp disables segmentation entirely. zenwebp set `segments_enabled`
        // unconditionally, writing a full 4-segment header for uniform segments —
        // which made the whole sns0/segs>1 config diverge (segmentation on where
        // libwebp turned it off). Match libwebp under parity; the tuned default
        // keeps its prior behavior pending a measured adoption.
        self.segments_enabled = if self.cost_model == super::api::CostModel::StrictLibwebpParity {
            self.num_segments > 1
        } else {
            true
        };
        self.segments_update_map = should_update_map && self.segments_enabled;

        // Reset borders for actual encoding pass
        self.left_border_y = [129u8; 16 + 1];
        self.left_border_u = [129u8; 8 + 1];
        self.left_border_v = [129u8; 8 + 1];
    }

    // sets up the encoding of the encoder by setting all the encoder params based on the width and height
    #[allow(clippy::too_many_arguments)]
    fn setup_encoding_with_cache(
        &mut self,
        lossy_quality: u8,
        width: u16,
        height: u16,
        y_buf: Vec<u8>,
        u_buf: Vec<u8>,
        v_buf: Vec<u8>,
        cached: Option<&CachedSegmentAnalysis>,
        stop: Option<&dyn enough::Stop>,
    ) -> super::api::EncodeResult<()> {
        // choosing the quantization quality based on the quality passed in
        if lossy_quality > 100 {
            panic!("lossy quality must be between 0 and 100");
        }

        // Use libwebp-style quality curve to match expected behavior at Q75
        // This emulates jpeg-like behavior where Q75 is "good quality".
        // libwebp's base quant TRUNCATES `127*(1-c)` (`VP8SetSegmentParams`);
        // `quality_to_quant_index` rounds, which diverges by +1 at q10/30/50/80
        // (frac >= 0.5). For segs>1 this value is overwritten by the truncating
        // `compute_segment_quant`, so only segs1 is affected — under parity use
        // the truncating form so segs1 is byte-exact away from q75. The tuned
        // default keeps the (rounded) value pending a measured adoption.
        let quant_index: u8 = if self.cost_model == super::api::CostModel::StrictLibwebpParity {
            super::fast_math::quality_to_quant_index_trunc(lossy_quality)
        } else {
            quality_to_quant_index(lossy_quality)
        };
        let quant_index_usize: usize = quant_index as usize;

        let mb_width = width.div_ceil(16);
        let mb_height = height.div_ceil(16);
        self.macroblock_width = mb_width;
        self.macroblock_height = mb_height;

        // Compute optimal filter level based on quantization and preset tuning
        // params. Parity derives strength with sharpness 0 — libwebp's
        // `SetupFilterStrength` reads `filter_hdr.sharpness` before assigning
        // it from the config, so its derivation always sees the previous
        // call's value (0 at the default single pass); see the per-segment
        // loop in `encode_image` for the full story. (#38)
        let eff_sharp = self.effective_filter_sharpness();
        let strength_sharpness = if self.cost_model == super::api::CostModel::StrictLibwebpParity {
            0
        } else {
            eff_sharp
        };
        let raw_filter_level = super::cost::compute_filter_level(
            quant_index,
            strength_sharpness,
            self.filter_strength,
        );
        let filter_level = self.scale_filter_level(raw_filter_level);

        self.frame = Frame {
            width,
            height,

            ybuf: y_buf,
            ubuf: u_buf,
            vbuf: v_buf,

            // VP8 profile, deduced from config like libwebp (webp_enc.c):
            // normal loop filter -> 0, filter disabled -> 2. (Profile 1 is
            // the simple-filter variant, which we never emit.)
            version: if self.filter_strength > 0 { 0 } else { 2 },

            for_display: true,
            pixel_type: 0,

            filter_type: false,
            filter_level,
            sharpness_level: eff_sharp,
        };

        self.top_complexity = vec![Complexity::default(); usize::from(mb_width)];
        self.top_b_pred = vec![IntraMode::default(); 4 * usize::from(mb_width)];
        self.left_b_pred = [IntraMode::default(); 4];

        self.token_probs = COEFF_PROBS;

        // Enable skip mode for zero macroblocks
        // The probability is P(not skip) - 200 means ~78% expected to have coefficients
        self.macroblock_no_skip_coeff = Some(200);

        let dq_dc = self.perceptual_dc_delta(quant_index);
        let quantization_indices = QuantizationIndices {
            yac_abs: quant_index,
            ydc_delta: (dq_dc != 0).then_some(dq_dc as i8),
            y2dc_delta: (dq_dc != 0).then_some(dq_dc as i8),
            y2ac_delta: (dq_dc != 0).then_some(dq_dc as i8),
            ..Default::default()
        };
        self.quantization_indices = quantization_indices;

        // Initialize all 4 segments with base quantization first
        // This provides fallback values before segment analysis. At
        // `num_segments == 1` this init IS the final segment (the
        // segment-analysis reconfiguration never runs), so it must apply the
        // same index clips libwebp's `SetupMatrices` does — in particular the
        // UV DC clip to 117 (`m->uv.q[0] = kDcTable[clip(q + dq_uv_dc, 0,
        // 117)]`, quant_enc.c:233). Only quality 0 reaches indices above 117,
        // which is how the unclipped lookup survived every q1-q100 sweep:
        // at q0/segs1 zen quantized UV DC with step 157 (index 127) while
        // libwebp — and both DECODERS — use 132 (index 117), diverging every
        // chroma DC. (#38)
        let ydc_idx = (quant_index_usize as i32 + dq_dc).clamp(0, 127) as usize;
        let y2dc_idx = (quant_index_usize as i32 + dq_dc).clamp(0, 127) as usize;
        let y2ac_idx = (quant_index_usize as i32 + dq_dc).clamp(0, 127) as usize;
        for seg_idx in 0..4 {
            let mut segment = Segment {
                ydc: DC_QUANT[ydc_idx],
                yac: AC_QUANT[quant_index_usize],
                y2dc: DC_QUANT[y2dc_idx] * 2,
                y2ac: VP8_AC_TABLE2[y2ac_idx] as i16,
                uvdc: DC_QUANT[quant_index_usize.min(117)],
                uvac: AC_QUANT[quant_index_usize],
                quantizer_level: 0, // No delta for base segment
                quant_index,
                ..Default::default()
            };
            segment.init_matrices(self.sns_strength, self.method, self.cost_model);
            self.segments[seg_idx] = segment;
        }

        // Segment-based quantization using DCT histogram analysis (ported from libwebp).
        // This allows different quantization for different image regions:
        // - Flat areas get more aggressive quantization
        // - Textured areas get finer quantization
        //
        // Only enable for images large enough to benefit (overhead vs gain tradeoff).
        // libwebp uses segments for images with method > 0 and multiple segments configured.
        // libwebp gates segmentation on `config->emulate_jpeg_size || num_segments > 1
        // || method <= 1` (`analysis_enc.c:434-436`) — no min-MB threshold. zenwebp
        // previously skipped segmentation entirely below 256 MBs (~256x256 images),
        // losing alpha-driven quantizer differentiation on icons/thumbnails. Removed
        // the `>= 256` gate in #30.
        let use_segments = self.num_segments > 1;

        if use_segments {
            if let Some(c) = cached {
                if let Some((sns, filter, sharp, segs)) = c.auto_tuning {
                    self.sns_strength = sns;
                    self.filter_strength = filter;
                    self.filter_sharpness = sharp;
                    self.num_segments = segs;
                }
                if let Some(bias) = self.mb_alpha_bias.take()
                    && bias.len() == c.mb_alphas.len()
                {
                    let mut alphas = Vec::with_capacity(c.mb_alphas.len());
                    let mut hist = [0u32; 256];
                    for (&a, &b) in c.mb_alphas.iter().zip(bias.iter()) {
                        let adj = (i32::from(a) + i32::from(b)).clamp(0, 255) as u8;
                        alphas.push(adj);
                        hist[adj as usize] += 1;
                    }
                    let (centers, alpha_to_segment, mid_alpha) =
                        assign_segments_kmeans(&hist, usize::from(self.num_segments));
                    let mut segment_map: Vec<u8> = alphas
                        .iter()
                        .map(|&a| alpha_to_segment[a as usize])
                        .collect();
                    if self.num_segments > 1 && self.smooth_segment_map {
                        super::cost::smooth_segment_map(
                            &mut segment_map,
                            usize::from(self.macroblock_width),
                            usize::from(self.macroblock_height),
                        );
                    }
                    self.segment_map = segment_map;
                    self.fast_mb_hints.clear();
                    self.fast_mb_uv_hints.clear();
                    self.apply_segment_quantization(
                        lossy_quality,
                        &centers,
                        mid_alpha,
                        c.uv_alpha_avg,
                    );
                } else {
                    self.segment_map = c.segment_map.clone();
                    self.fast_mb_hints.clear();
                    self.fast_mb_uv_hints.clear();
                    self.apply_segment_quantization(
                        lossy_quality,
                        &c.centers,
                        c.mid_alpha,
                        c.uv_alpha_avg,
                    );
                }
                if self.mb_lambda_scale.is_empty()
                    && !c.openloop_lambda_scale.is_empty()
                    && self.method >= 5
                    && self.sns_strength > 0
                    && self.cost_model == super::api::CostModel::ZenwebpDefault
                {
                    self.mb_lambda_scale = c.openloop_lambda_scale.clone();
                    self.aq_trellis_only = true;
                }
            } else {
                // DCT-based segment analysis and assignment.
                // For Preset::Auto, this also runs content detection and may override
                // sns_strength, filter_strength, filter_sharpness, and num_segments.
                self.analyze_and_assign_segments(lossy_quality, stop)?;
            }

            // If Auto detection changed filter params, recompute frame filter level
            if self.preset == super::api::Preset::Auto {
                let eff_sharp = self.effective_filter_sharpness();
                let new_filter = self.scale_filter_level(super::cost::compute_filter_level(
                    quant_index,
                    eff_sharp,
                    self.filter_strength,
                ));
                self.frame.filter_level = new_filter;
                self.frame.sharpness_level = eff_sharp;
            }
        } else {
            // Single segment: no per-region quantizer differentiation.
            self.segments_enabled = false;
            self.segments_update_map = false;
            self.segment_map = Vec::new();

            let mut uv_alpha_avg: i32 = 0; // libwebp's no-analysis default (analysis_enc.c:372)
            if self.method <= 1
                && (self.partition_limit < 100
                    || self.cost_model == super::api::CostModel::StrictLibwebpParity)
            {
                let y_stride = usize::from(self.macroblock_width * 16);
                let uv_stride = usize::from(self.macroblock_width * 8);
                let width = usize::from(self.frame.width);
                let height = usize::from(self.frame.height);
                let analysis = analyze_image_cancellable(
                    &self.frame.ybuf,
                    &self.frame.ubuf,
                    &self.frame.vbuf,
                    width,
                    height,
                    y_stride,
                    uv_stride,
                    self.method,
                    self.sns_strength,
                    self.cost_model,
                    i32::from(lossy_quality),
                    true,
                    stop,
                )
                .map_err(|e| at!(EncodeError::from(e)))?
                .result;
                self.fast_mb_hints = analysis.mb_mode_hints.unwrap_or_default();
                self.fast_mb_uv_hints = analysis.mb_uv_hints.unwrap_or_default();
                uv_alpha_avg = analysis.uv_alpha_avg;
            }

            // libwebp applies the uv_alpha-derived UV quant deltas at EVERY
            // segment count — `VP8SetSegmentParams` runs unconditionally, and
            // when its analysis pass doesn't (method >= 2 with one segment)
            // `enc->uv_alpha` keeps the 0 default (`analysis_enc.c:372`),
            // still yielding non-zero deltas whenever sns_strength > 0
            // (traced at 382297 q50 m4 sns80 segs1: lib writes uvac_delta=-4,
            // zen wrote none, flipping 24% of UV picks). zenwebp's tuned
            // single-segment path skips the deltas: MEASURED AND REJECTED
            // for adoption (A/B 2026-07-16, segs1 sns50, 180 cells: +0.35
            // zsim for +2.8% bytes overall, +7.3% bytes at q90 — on/below
            // the tuned RD curve, and at m2+ the delta comes from libwebp's
            // unset uv_alpha=0 default, not content). Parity computes them
            // here. (#38)
            if self.cost_model == super::api::CostModel::StrictLibwebpParity {
                const MID_UV_ALPHA: i32 = 64;
                const MIN_UV_ALPHA: i32 = 30;
                const MAX_UV_ALPHA: i32 = 100;
                const MAX_DQ_UV: i32 = 6;
                const MIN_DQ_UV: i32 = -4;
                let sns = i32::from(self.sns_strength);
                let dq_uv_ac = (uv_alpha_avg - MID_UV_ALPHA) * (MAX_DQ_UV - MIN_DQ_UV)
                    / (MAX_UV_ALPHA - MIN_UV_ALPHA);
                let dq_uv_ac = (dq_uv_ac * sns / 100).clamp(MIN_DQ_UV, MAX_DQ_UV);
                let dq_uv_dc = (-4 * sns / 100).clamp(-15, 15);
                if dq_uv_dc != 0 {
                    self.quantization_indices.uvdc_delta = Some(dq_uv_dc as i8);
                }
                if dq_uv_ac != 0 {
                    self.quantization_indices.uvac_delta = Some(dq_uv_ac as i8);
                }
                let qi = i32::from(quant_index);
                let uv_dc_idx = (qi + dq_uv_dc).clamp(0, 117) as usize;
                let uv_ac_idx = (qi + dq_uv_ac).clamp(0, 127) as usize;
                for seg in self.segments.iter_mut() {
                    seg.uvdc = DC_QUANT[uv_dc_idx];
                    seg.uvac = AC_QUANT[uv_ac_idx];
                }
                let (sns_strength, method, cost_model) =
                    (self.sns_strength, self.method, self.cost_model);
                for seg in self.segments.iter_mut() {
                    seg.init_matrices(sns_strength, method, cost_model);
                }
            }
        }

        self.left_border_y = [129u8; 16 + 1];
        self.left_border_u = [129u8; 8 + 1];
        self.left_border_v = [129u8; 8 + 1];

        self.top_border_y = vec![127u8; usize::from(self.macroblock_width) * 16 + 4];
        self.top_border_u = vec![127u8; usize::from(self.macroblock_width) * 8];
        self.top_border_v = vec![127u8; usize::from(self.macroblock_width) * 8];

        // Initialize error diffusion arrays (one entry per macroblock column)
        // [channel][position], channels are U=0, V=1
        self.top_derr = vec![[[0i8; 2]; 2]; usize::from(self.macroblock_width)];
        self.left_derr = [[0; 2]; 2];
        Ok(())
    }
}

/// Output of [`PreparedLossyFrame::encode_trial_with_recon`].
pub(crate) struct ReconTrialOutput {
    pub(crate) vp8_frame: Vec<u8>,
    pub(crate) recon_packed: Vec<u8>,
    pub(crate) segment_map: Vec<u8>,
}

/// Prepared lossy VP8 frame that holds MB-aligned YUV planes and quality-independent
/// segment analysis across multiple quality search trials (`target_size`,
/// `target_psnr`, and `zenpsy-api` `PsyTarget`).
///
/// RGB→YUV (including SharpYUV), transparent-area cleanup, and DCT susceptibility +
/// k-means segmentation run ONCE; every subsequent trial moves the YUV planes into
/// `Vp8Encoder` with zero clones and reconfigures only the 4-segment quantizers.
pub(crate) struct PreparedLossyFrame {
    width: u16,
    height: u16,
    y_bytes: Vec<u8>,
    u_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    params: super::api::EncoderParams,
    cached_segments: Option<CachedSegmentAnalysis>,
}

impl PreparedLossyFrame {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_pixels(
        data: &[u8],
        color: PixelLayout,
        width: u32,
        height: u32,
        stride_bytes: usize,
        force_opaque: bool,
        params: &super::api::EncoderParams,
        stop: &dyn enough::Stop,
    ) -> super::api::EncodeResult<Self> {
        super::api::validate_frame_dimensions(width, height, true).at()?;
        let width_u16: u16 = width
            .try_into()
            .map_err(|_| at!(EncodeError::InvalidDimensions))?;
        let height_u16: u16 = height
            .try_into()
            .map_err(|_| at!(EncodeError::InvalidDimensions))?;
        let active_stop = stop.may_stop().then_some(stop);
        if let Some(s) = active_stop {
            s.check().map_err(|e| at!(EncodeError::from(e)))?;
        }
        let resolved_params =
            resolve_auto_preset_via_analyzer(params, data, width, height, stride_bytes, color);
        let eff_params = resolved_params.unwrap_or_else(|| params.clone());
        let (y_bytes, u_bytes, v_bytes) = Vp8Encoder::convert_input_to_yuv(
            data,
            color,
            width_u16,
            height_u16,
            stride_bytes,
            force_opaque,
            &eff_params,
            active_stop,
        )?;
        Self::from_yuv(
            y_bytes, u_bytes, v_bytes, width_u16, height_u16, eff_params, stop,
        )
    }

    pub(crate) fn from_yuv(
        y_bytes: Vec<u8>,
        u_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        width: u16,
        height: u16,
        params: super::api::EncoderParams,
        stop: &dyn enough::Stop,
    ) -> super::api::EncodeResult<Self> {
        let active_stop = stop.may_stop().then_some(stop);
        let method = params.method.min(6);
        let num_segments = params.num_segments.clamp(1, 4);

        // Cache DCT analysis + k-means segmentation once when multi-segment and
        // method >= 2 (at method <= 1, FastMBAnalyze hints depend on quality).
        let cached_segments = if num_segments > 1 && method >= 2 {
            let mb_w = usize::from(width.div_ceil(16));
            let mb_h = usize::from(height.div_ceil(16));
            let y_stride = mb_w * 16;
            let uv_stride = mb_w * 8;
            let full_analysis = analyze_image_cancellable(
                &y_bytes,
                &u_bytes,
                &v_bytes,
                usize::from(width),
                usize::from(height),
                y_stride,
                uv_stride,
                method,
                params.sns_strength.min(100),
                params.cost_model,
                i32::from(params.lossy_quality),
                false,
                active_stop,
            )
            .map_err(|e| at!(EncodeError::from(e)))?;
            let analysis = full_analysis.result;

            let mut eff_segs = num_segments;
            let auto_tuning = if params.preset == super::api::Preset::Auto {
                let ct = classify_image_type(
                    &y_bytes,
                    usize::from(width),
                    usize::from(height),
                    y_stride,
                    &analysis.alpha_histogram,
                );
                let tuning = content_type_to_tuning(ct);
                eff_segs = tuning.3;
                Some(tuning)
            } else {
                None
            };

            let (biased_alphas, biased_hist);
            let (mb_alphas_ref, alpha_hist_ref) = if let Some(ref plan) = params.spatial_guidance
                && let Some(ref bias) = plan.mb_alpha_bias
                && bias.len() == analysis.mb_alphas.len()
            {
                let mut alphas = Vec::with_capacity(analysis.mb_alphas.len());
                let mut hist = [0u32; 256];
                for (&a, &b) in analysis.mb_alphas.iter().zip(bias.iter()) {
                    let adj = (i32::from(a) + i32::from(b)).clamp(0, 255) as u8;
                    alphas.push(adj);
                    hist[adj as usize] += 1;
                }
                biased_alphas = alphas;
                biased_hist = hist;
                (biased_alphas.as_slice(), &biased_hist)
            } else {
                (analysis.mb_alphas.as_slice(), &analysis.alpha_histogram)
            };

            let (centers, alpha_to_segment, mid_alpha) =
                assign_segments_kmeans(alpha_hist_ref, usize::from(eff_segs));
            let mut segment_map: Vec<u8> = mb_alphas_ref
                .iter()
                .map(|&a| alpha_to_segment[a as usize])
                .collect();
            if eff_segs > 1 && params.smooth_segment_map {
                super::cost::smooth_segment_map(&mut segment_map, mb_w, mb_h);
            }
            let eff_sns = auto_tuning.map_or(params.sns_strength.min(100), |t| t.0);
            let openloop_lambda_scale = if params.cost_model
                == super::api::CostModel::ZenwebpDefault
                && method >= 5
                && eff_sns > 0
            {
                Vp8Encoder::compute_openloop_trellis_lambda_scale(
                    &analysis.mb_alphas,
                    &full_analysis.mb_masking,
                    &full_analysis.mb_min_activity,
                )
            } else {
                Vec::new()
            };
            Some(CachedSegmentAnalysis {
                centers,
                mid_alpha,
                segment_map,
                mb_alphas: mb_alphas_ref.to_vec(),
                openloop_lambda_scale,
                uv_alpha_avg: analysis.uv_alpha_avg,
                auto_tuning,
            })
        } else {
            None
        };

        Ok(Self {
            width,
            height,
            y_bytes,
            u_bytes,
            v_bytes,
            params,
            cached_segments,
        })
    }

    /// Effective segment count resolved for this prepared frame (`1..=4`).
    pub(crate) fn effective_num_segments(&self) -> usize {
        if let Some(ref c) = self.cached_segments
            && let Some((_, _, _, segs)) = c.auto_tuning
        {
            return usize::from(segs.clamp(1, 4));
        }
        usize::from(self.params.num_segments.clamp(1, 4))
    }

    /// Cached per-macroblock DCT compressibility (`mb_alphas`, `0..=255`) from
    /// pass-1 segment analysis, if available.
    pub(crate) fn cached_mb_alphas(&self) -> Option<&[u8]> {
        self.cached_segments
            .as_ref()
            .map(|c| c.mb_alphas.as_slice())
    }

    /// Encode one trial at `quality` (optionally overriding `method` for fast
    /// coarse bracketing), reusing YUV planes with zero clones and honoring
    /// automatic partition-0 overflow escalation.
    pub(crate) fn encode_trial(
        &mut self,
        quality: u8,
        method_override: Option<u8>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<(Vec<u8>, super::api::EncodeStats)> {
        self.encode_trial_inner(quality, method_override, None, stop, progress)
    }

    /// Encode one trial at `quality` with explicit spatial RDO guidance
    /// (`mb_lambda_scale`, `mb_alpha_bias`).
    pub(crate) fn encode_trial_with_spatial(
        &mut self,
        quality: u8,
        plan: &super::spatial_rdo::SpatialMbPlan,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<(Vec<u8>, super::api::EncodeStats)> {
        self.encode_trial_inner(quality, None, Some(plan), stop, progress)
    }

    /// Encode one trial at `quality`, also returning its un-deblocked BT.601
    /// RGB8 (or RGBA8 when `alpha_plane` is `Some`) reconstruction and baseline
    /// per-MB segment map.
    pub(crate) fn encode_trial_with_recon(
        &mut self,
        quality: u8,
        alpha_plane: Option<&[u8]>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<ReconTrialOutput> {
        let mut trial_params = self.params.clone();
        trial_params.lossy_quality = quality.min(100);
        let use_cache = trial_params.method >= 2;

        let custom_limit;
        let retry_limits: &[u8] = if let Some(limit) = trial_params.partition_limit {
            custom_limit = [limit];
            &custom_limit
        } else {
            &[0, 40, 70, 100]
        };

        let mb_w = usize::from(self.width.div_ceil(16));
        let mb_h = usize::from(self.height.div_ceil(16));
        let y_len = mb_w
            .checked_mul(16)
            .and_then(|s| s.checked_mul(mb_h * 16))
            .ok_or_else(|| at!(EncodeError::InvalidDimensions))?;
        let uv_len = mb_w
            .checked_mul(8)
            .and_then(|s| s.checked_mul(mb_h * 8))
            .ok_or_else(|| at!(EncodeError::InvalidDimensions))?;
        let alloc_pref = trial_params.alloc_pref;

        let mut last_overflow = None;
        for &limit in retry_limits {
            stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            let mut trial_buf = Vec::new();
            let mut p = trial_params.clone();
            p.partition_limit = Some(limit);

            let ry = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, y_len)
                .map_err(super::api::alloc_failed_error)?;
            let ru = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_len)
                .map_err(super::api::alloc_failed_error)?;
            let rv = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_len)
                .map_err(super::api::alloc_failed_error)?;

            let y = mem::take(&mut self.y_bytes);
            let u = mem::take(&mut self.u_bytes);
            let v = mem::take(&mut self.v_bytes);
            let cached_ref = if use_cache {
                self.cached_segments.as_ref()
            } else {
                None
            };

            let mut enc = Vp8Encoder::new(&mut trial_buf);
            enc.capture_recon = Some((ry, ru, rv));
            let res = enc.encode_prepared_yuv(
                y,
                u,
                v,
                self.width,
                self.height,
                &p,
                cached_ref,
                stop,
                progress,
            );
            // Always recover YUV planes (zero clones on both Ok and Err).
            self.y_bytes = mem::take(&mut enc.frame.ybuf);
            self.u_bytes = mem::take(&mut enc.frame.ubuf);
            self.v_bytes = mem::take(&mut enc.frame.vbuf);

            match res {
                Ok(_stats) => {
                    let (ry, ru, rv) = enc
                        .capture_recon
                        .take()
                        .expect("capture_recon was set before encode");
                    let recon_packed = super::patch_rdo::yuv_frame_to_packed_fallible(
                        &ry,
                        &ru,
                        &rv,
                        alpha_plane,
                        usize::from(self.width),
                        usize::from(self.height),
                        mb_w * 16,
                        mb_w * 8,
                        alloc_pref,
                    )?;
                    let seg_map = mem::take(&mut enc.segment_map);
                    return Ok(ReconTrialOutput {
                        vp8_frame: trial_buf,
                        recon_packed,
                        segment_map: seg_map,
                    });
                }
                Err(e)
                    if matches!(e.error(), EncodeError::Partition0Overflow { .. })
                        && trial_params.partition_limit.is_none()
                        && limit < 100 =>
                {
                    last_overflow = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(last_overflow.unwrap_or_else(|| {
            at!(EncodeError::Partition0Overflow {
                size: 0,
                max: (1 << 19) - 1,
            })
        }))
    }

    /// Encode one trial at `quality` with per-macroblock `PatchSession` RDO.
    ///
    /// Automatically resets the patch session back to the pass-1 baseline if
    /// partition 0 overflows and retries at a higher `partition_limit`.
    pub(crate) fn encode_trial_with_patch_rdo<'o>(
        &mut self,
        quality: u8,
        search: super::patch_rdo::PatchSearchOptions,
        oracle: &mut (dyn super::patch_rdo::MbPatchOracle + 'o),
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<(Vec<u8>, super::api::EncodeStats)> {
        let mut trial_params = self.params.clone();
        trial_params.lossy_quality = quality.min(100);
        let use_cache = trial_params.method >= 2;

        let custom_limit;
        let retry_limits: &[u8] = if let Some(limit) = trial_params.partition_limit {
            custom_limit = [limit];
            &custom_limit
        } else {
            &[0, 40, 70, 100]
        };

        let mut last_overflow = None;
        for (attempt, &limit) in retry_limits.iter().enumerate() {
            stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            if attempt > 0 {
                oracle.reset_for_retry()?;
            }
            let mut trial_buf = Vec::new();
            let mut p = trial_params.clone();
            p.partition_limit = Some(limit);

            let y = mem::take(&mut self.y_bytes);
            let u = mem::take(&mut self.u_bytes);
            let v = mem::take(&mut self.v_bytes);
            let cached_ref = if use_cache {
                self.cached_segments.as_ref()
            } else {
                None
            };

            let mut enc = Vp8Encoder::new(&mut trial_buf);
            enc.patch_search = Some(search);
            let res = enc.encode_prepared_yuv_with_oracle(
                y,
                u,
                v,
                self.width,
                self.height,
                &p,
                cached_ref,
                Some(oracle),
                stop,
                progress,
            );
            // Always recover YUV planes (zero clones on both Ok and Err).
            self.y_bytes = mem::take(&mut enc.frame.ybuf);
            self.u_bytes = mem::take(&mut enc.frame.ubuf);
            self.v_bytes = mem::take(&mut enc.frame.vbuf);

            match res {
                Ok(stats) => return Ok((trial_buf, stats)),
                Err(e)
                    if matches!(e.error(), EncodeError::Partition0Overflow { .. })
                        && trial_params.partition_limit.is_none()
                        && limit < 100 =>
                {
                    last_overflow = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(last_overflow.unwrap_or_else(|| {
            at!(EncodeError::Partition0Overflow {
                size: 0,
                max: (1 << 19) - 1,
            })
        }))
    }

    fn encode_trial_inner(
        &mut self,
        quality: u8,
        method_override: Option<u8>,
        spatial_override: Option<&super::spatial_rdo::SpatialMbPlan>,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<(Vec<u8>, super::api::EncodeStats)> {
        let mut trial_params = self.params.clone();
        trial_params.lossy_quality = quality.min(100);
        if let Some(m) = method_override {
            trial_params.method = m.min(6);
        }
        if let Some(plan) = spatial_override {
            trial_params.spatial_guidance = Some(alloc::boxed::Box::new(plan.clone()));
        }
        // Only reuse cached segments when method >= 2 (m0/m1 need quality-dependent FastMBAnalyze hints).
        let use_cache = trial_params.method >= 2;

        let custom_limit;
        let retry_limits: &[u8] = if let Some(limit) = trial_params.partition_limit {
            custom_limit = [limit];
            &custom_limit
        } else {
            &[0, 40, 70, 100]
        };

        let mut last_overflow = None;
        for &limit in retry_limits {
            stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            let mut trial_buf = Vec::new();
            let mut p = trial_params.clone();
            p.partition_limit = Some(limit);

            let y = mem::take(&mut self.y_bytes);
            let u = mem::take(&mut self.u_bytes);
            let v = mem::take(&mut self.v_bytes);
            let cached_ref = if use_cache {
                self.cached_segments.as_ref()
            } else {
                None
            };

            let mut enc = Vp8Encoder::new(&mut trial_buf);
            let res = enc.encode_prepared_yuv(
                y,
                u,
                v,
                self.width,
                self.height,
                &p,
                cached_ref,
                stop,
                progress,
            );
            // Always recover the YUV planes (zero clones on both Ok and Err!).
            self.y_bytes = mem::take(&mut enc.frame.ybuf);
            self.u_bytes = mem::take(&mut enc.frame.ubuf);
            self.v_bytes = mem::take(&mut enc.frame.vbuf);

            match res {
                Ok(stats) => return Ok((trial_buf, stats)),
                Err(e)
                    if matches!(e.error(), EncodeError::Partition0Overflow { .. })
                        && trial_params.partition_limit.is_none()
                        && limit < 100 =>
                {
                    last_overflow = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }

        Err(last_overflow.unwrap_or_else(|| {
            at!(EncodeError::Partition0Overflow {
                size: 0,
                max: (1 << 19) - 1,
            })
        }))
    }

    /// Bracketed log-byte search for `target_size` (using fast `m2` coarse
    /// warm-start on `m5`/`m6` followed by exact-method refinement).
    fn search_target_size(
        &mut self,
        writer: &mut Vec<u8>,
        vp8_target_bytes: u32,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        let target_bytes = f64::from(vp8_target_bytes.max(1));
        let target_ln = libm::log(target_bytes);
        let final_method = self.params.method.min(6);

        let mut start_q = f32::from(self.params.lossy_quality.clamp(1, 100));
        let mut pass_counter = 0usize;

        // Stage 1: on slower methods (m4/m5/m6), quickly bracket the quality
        // neighborhood at m2 (~3-7x faster), shifting target for the m2/final ratio.
        let est_total_passes = if final_method >= 4 { 6usize } else { 5usize };
        if final_method >= 4 {
            let ratio_shift = match final_method {
                4 => 0.035,
                5 => 0.065,
                _ => 0.075,
            };
            let coarse_target_ln = target_ln + ratio_shift;
            let mut coarse =
                BracketedSearch::new(1.0, 100.0, 1.0, coarse_target_ln, 0.025, 0.025, 5, 25.0);
            let mut q = start_q;
            let mut best_coarse_q = q;
            let mut best_coarse_err = f64::MAX;
            loop {
                let p = ScaledProgress::for_pass(progress, pass_counter, est_total_passes);
                pass_counter += 1;
                let (buf, _) = self.encode_trial(q as u8, Some(2), stop, &p)?;
                let val = libm::log(buf.len().max(1) as f64);
                let err = (val - coarse_target_ln).abs();
                if err < best_coarse_err {
                    best_coarse_err = err;
                    best_coarse_q = q;
                }
                match coarse.next_q(q, val) {
                    Some(next) => q = next,
                    None => break,
                }
            }
            start_q = best_coarse_q;
        }

        // Stage 2: exact final-method bracketed secant/bisection in ln(bytes) space.
        let max_exact_passes = if final_method >= 4 { 4u8 } else { 6u8 };
        let mut search = BracketedSearch::new(
            1.0,
            100.0,
            1.0,
            target_ln,
            0.015,
            0.015,
            max_exact_passes,
            25.0,
        );
        let mut q = search.snap(start_q);
        let mut best_output: Option<Vec<u8>> = None;
        let mut best_stats = super::api::EncodeStats::default();
        let mut best_diff = f64::MAX;

        loop {
            let p = ScaledProgress::for_pass(
                progress,
                pass_counter,
                est_total_passes.max(pass_counter + 1),
            );
            pass_counter += 1;
            let (buf, stats) = self.encode_trial(q as u8, None, stop, &p)?;
            let size = buf.len().max(1) as f64;
            let diff = (size - target_bytes).abs();
            if diff < best_diff {
                best_diff = diff;
                best_stats = stats;
                best_output = Some(buf);
            }
            match search.next_q(q, libm::log(size)) {
                Some(next) => q = next,
                None => break,
            }
        }

        if let Some(output) = best_output {
            writer.extend_from_slice(&output);
        }
        progress
            .on_progress(100)
            .map_err(|e| at!(EncodeError::from(e)))?;
        Ok(best_stats)
    }

    /// Bracketed PSNR (dB) search (using fast `m2` coarse warm-start on `m5`/`m6`
    /// followed by exact-method refinement).
    fn search_target_psnr(
        &mut self,
        writer: &mut Vec<u8>,
        target_psnr: f32,
        stop: &dyn enough::Stop,
        progress: &dyn super::api::EncodeProgress,
    ) -> super::api::EncodeResult<super::api::EncodeStats> {
        let target = f64::from(target_psnr);
        let final_method = self.params.method.min(6);
        let mut start_q = f32::from(self.params.lossy_quality.clamp(1, 100));
        let mut pass_counter = 0usize;
        let est_total_passes = if final_method >= 4 { 6usize } else { 5usize };

        if final_method >= 4 {
            let mut coarse = BracketedSearch::new(1.0, 100.0, 1.0, target, 0.15, 0.15, 5, 4.0);
            let mut q = start_q;
            let mut best_coarse_q = q;
            let mut best_coarse_err = f64::MAX;
            loop {
                let p = ScaledProgress::for_pass(progress, pass_counter, est_total_passes);
                pass_counter += 1;
                let (_, stats) = self.encode_trial(q as u8, Some(2), stop, &p)?;
                let val = f64::from(stats.psnr[3]);
                let err = (val - target).abs();
                if err < best_coarse_err {
                    best_coarse_err = err;
                    best_coarse_q = q;
                }
                match coarse.next_q(q, val) {
                    Some(next) => q = next,
                    None => break,
                }
            }
            start_q = best_coarse_q;
        }

        let max_exact_passes = if final_method >= 4 { 4u8 } else { 6u8 };
        let mut search =
            BracketedSearch::new(1.0, 100.0, 1.0, target, 0.05, 0.05, max_exact_passes, 4.0);
        let mut q = search.snap(start_q);
        let mut best_output: Option<Vec<u8>> = None;
        let mut best_stats = super::api::EncodeStats::default();
        let mut best_diff = f64::MAX;

        loop {
            let p = ScaledProgress::for_pass(
                progress,
                pass_counter,
                est_total_passes.max(pass_counter + 1),
            );
            pass_counter += 1;
            let (buf, stats) = self.encode_trial(q as u8, None, stop, &p)?;
            let psnr = f64::from(stats.psnr[3]);
            let diff = (psnr - target).abs();
            if diff < best_diff {
                best_diff = diff;
                best_stats = stats;
                best_output = Some(buf);
            }
            match search.next_q(q, psnr) {
                Some(next) => q = next,
                None => break,
            }
        }

        if let Some(output) = best_output {
            writer.extend_from_slice(&output);
        }
        progress
            .on_progress(100)
            .map_err(|e| at!(EncodeError::from(e)))?;
        Ok(best_stats)
    }
}

/// Convert SSE to PSNR in dB. Returns 99.0 for perfect reconstruction (SSE=0).
fn sse_to_psnr(sse: u64, num_pixels: u64) -> f32 {
    if sse == 0 || num_pixels == 0 {
        99.0
    } else {
        let mse = sse as f64 / num_pixels as f64;
        (10.0 * libm::log10(255.0 * 255.0 / mse)) as f32
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_frame_lossy(
    writer: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
    color: PixelLayout,
    params: &super::api::EncoderParams,
    stop: &dyn enough::Stop,
    progress: &dyn super::api::EncodeProgress,
) -> super::api::EncodeResult<super::api::EncodeStats> {
    encode_frame_lossy_with_opaque(
        writer,
        data,
        width,
        height,
        stride_bytes,
        color,
        false,
        params,
        stop,
        progress,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_frame_lossy_with_opaque(
    writer: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
    color: PixelLayout,
    force_opaque: bool,
    params: &super::api::EncoderParams,
    stop: &dyn enough::Stop,
    progress: &dyn super::api::EncodeProgress,
) -> super::api::EncodeResult<super::api::EncodeStats> {
    super::api::validate_frame_dimensions(width, height, true).at()?;
    let width_u16: u16 = width
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;
    let height_u16: u16 = height
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;

    let resolved_params =
        resolve_auto_preset_via_analyzer(params, data, width, height, stride_bytes, color);
    let params_eff = resolved_params.as_ref().unwrap_or(params);

    if params_eff.target_size > 0 {
        let mut prepared = PreparedLossyFrame::from_pixels(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            params_eff,
            stop,
        )?;
        prepared.search_target_size(writer, params_eff.target_size, stop, progress)
    } else if params_eff.target_psnr > 0.0 {
        let mut prepared = PreparedLossyFrame::from_pixels(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            params_eff,
            stop,
        )?;
        prepared.search_target_psnr(writer, params_eff.target_psnr, stop, progress)
    } else {
        encode_with_partition_retry(
            writer,
            data,
            width_u16,
            height_u16,
            stride_bytes,
            color,
            force_opaque,
            params_eff,
            stop,
            progress,
        )
    }
}

/// Encode pre-built macroblock-aligned YUV 4:2:0 planes directly as a VP8 frame.
///
/// Applies transparent-area YUV cleanup + MB-edge repadding when `!params.exact`
/// and `alpha_plane` contains zeros, then runs the full VP8 pipeline (including
/// partition retry, `target_size`, and `target_psnr`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_frame_lossy_yuv(
    writer: &mut Vec<u8>,
    mut y_bytes: Vec<u8>,
    mut u_bytes: Vec<u8>,
    mut v_bytes: Vec<u8>,
    alpha_plane: Option<&[u8]>,
    width: u32,
    height: u32,
    params: &super::api::EncoderParams,
    stop: &dyn enough::Stop,
    progress: &dyn super::api::EncodeProgress,
) -> super::api::EncodeResult<super::api::EncodeStats> {
    super::api::validate_frame_dimensions(width, height, true).at()?;
    let width_u16: u16 = width
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;
    let height_u16: u16 = height
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;

    if !params.exact
        && let Some(alpha) = alpha_plane
    {
        Vp8Encoder::cleanup_transparent_and_repad(
            alpha,
            &mut y_bytes,
            &mut u_bytes,
            &mut v_bytes,
            width as usize,
            height as usize,
        );
    }

    if params.target_size > 0 {
        let mut prepared = PreparedLossyFrame::from_yuv(
            y_bytes,
            u_bytes,
            v_bytes,
            width_u16,
            height_u16,
            params.clone(),
            stop,
        )?;
        return prepared.search_target_size(writer, params.target_size, stop, progress);
    }

    if params.target_psnr > 0.0 {
        let mut prepared = PreparedLossyFrame::from_yuv(
            y_bytes,
            u_bytes,
            v_bytes,
            width_u16,
            height_u16,
            params.clone(),
            stop,
        )?;
        return prepared.search_target_psnr(writer, params.target_psnr, stop, progress);
    }

    if params.partition_limit.is_some() {
        let mut vp8_encoder = Vp8Encoder::new(writer);
        return vp8_encoder.encode_prepared_yuv(
            y_bytes, u_bytes, v_bytes, width_u16, height_u16, params, None, stop, progress,
        );
    }

    // Automatic partition-limit escalation: move planes into trial 0 without
    // cloning, and recover them from `vp8_encoder.frame` if partition 0
    // overflows so retries also avoid cloning!
    const RETRY_LIMITS: [u8; 4] = [0, 40, 70, 100];
    let mut last_overflow = None;
    for &limit in &RETRY_LIMITS {
        stop.check().map_err(|e| at!(EncodeError::from(e)))?;

        let mut trial_buf = Vec::new();
        let mut trial_params = params.clone();
        trial_params.partition_limit = Some(limit);

        let mut vp8_encoder = Vp8Encoder::new(&mut trial_buf);
        match vp8_encoder.encode_prepared_yuv(
            y_bytes,
            u_bytes,
            v_bytes,
            width_u16,
            height_u16,
            &trial_params,
            None,
            stop,
            progress,
        ) {
            Ok(stats) => {
                writer.extend_from_slice(&trial_buf);
                return Ok(stats);
            }
            Err(e)
                if matches!(e.error(), EncodeError::Partition0Overflow { .. }) && limit < 100 =>
            {
                y_bytes = core::mem::take(&mut vp8_encoder.frame.ybuf);
                u_bytes = core::mem::take(&mut vp8_encoder.frame.ubuf);
                v_bytes = core::mem::take(&mut vp8_encoder.frame.vbuf);
                last_overflow = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        }
    }

    Err(last_overflow.unwrap_or_else(|| {
        at!(EncodeError::Partition0Overflow {
            size: 0,
            max: (1 << 19) - 1,
        })
    }))
}

/// When the `analyzer` feature is on and `params.preset == Auto`,
/// run zenanalyze on the source RGB(A)8 buffer, derive the bucket and
/// tuning, and return a clone of `params` with `(sns_strength,
/// filter_strength, filter_sharpness, num_segments)` overridden and
/// `preset` set to a concrete (non-Auto) value so the inner encoder's
/// own classifier short-circuits. Returns `None` when no override is
/// needed (analyzer off, preset != Auto, layout unsupported, etc.).
#[cfg(feature = "analyzer")]
fn resolve_auto_preset_via_analyzer(
    params: &super::api::EncoderParams,
    data: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
    color: PixelLayout,
) -> Option<super::api::EncoderParams> {
    use crate::encoder::analysis::{
        analyzer_preset_tuning, classifier::classify_image_type_rgb8, classifier::rgba8_to_rgb8,
    };
    if params.preset != super::api::Preset::Auto {
        return None;
    }
    let bucket = match color {
        PixelLayout::Rgb8 if stride_bytes == (width as usize) * 3 => {
            let n = (width as usize) * (height as usize) * 3;
            if data.len() < n {
                return None;
            }
            classify_image_type_rgb8(&data[..n], width, height)
        }
        PixelLayout::Rgba8 if stride_bytes == (width as usize) * 4 => {
            let n = (width as usize) * (height as usize) * 4;
            if data.len() < n {
                return None;
            }
            let rgb = rgba8_to_rgb8(&data[..n]);
            classify_image_type_rgb8(&rgb, width, height)
        }
        _ => return None,
    };

    let (preset, (sns, filter, sharp, segs)) = analyzer_preset_tuning(bucket);
    let mut p = params.clone();
    p.sns_strength = sns;
    p.filter_strength = filter;
    p.filter_sharpness = sharp;
    p.num_segments = segs;
    p.preset = preset;
    Some(p)
}

#[cfg(not(feature = "analyzer"))]
fn resolve_auto_preset_via_analyzer(
    _params: &super::api::EncoderParams,
    _data: &[u8],
    _width: u32,
    _height: u32,
    _stride_bytes: usize,
    _color: PixelLayout,
) -> Option<super::api::EncoderParams> {
    None
}

/// Encode a single frame, automatically retrying with increasing partition_limit
/// if partition 0 overflows and the user didn't set an explicit limit.
#[allow(clippy::too_many_arguments)]
fn encode_with_partition_retry(
    writer: &mut Vec<u8>,
    data: &[u8],
    width: u16,
    height: u16,
    stride_bytes: usize,
    color: PixelLayout,
    force_opaque: bool,
    params: &super::api::EncoderParams,
    stop: &dyn enough::Stop,
    progress: &dyn super::api::EncodeProgress,
) -> super::api::EncodeResult<super::api::EncodeStats> {
    // If the user set an explicit partition_limit, use it as-is (no retry).
    if params.partition_limit.is_some() {
        let mut vp8_encoder = Vp8Encoder::new(writer);
        return vp8_encoder.encode_image(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            params,
            stop,
            progress,
        );
    }

    // Automatic mode: try encoding, retry with increasing partition_limit on overflow.
    // Escalation steps chosen to quickly find a working limit without too many retries.
    const RETRY_LIMITS: [u8; 4] = [0, 40, 70, 100];

    let mut last_overflow = None;
    for &limit in &RETRY_LIMITS {
        stop.check().map_err(|e| at!(EncodeError::from(e)))?;

        let mut trial_buf = Vec::new();
        let mut trial_params = params.clone();
        trial_params.partition_limit = Some(limit);

        let mut vp8_encoder = Vp8Encoder::new(&mut trial_buf);
        match vp8_encoder.encode_image(
            data,
            color,
            width,
            height,
            stride_bytes,
            force_opaque,
            &trial_params,
            stop,
            progress,
        ) {
            Ok(stats) => {
                writer.extend_from_slice(&trial_buf);
                return Ok(stats);
            }
            Err(e)
                if matches!(e.error(), EncodeError::Partition0Overflow { .. }) && limit < 100 =>
            {
                last_overflow = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        }
    }

    // All retry limits exhausted — return the last overflow error (trace preserved).
    Err(last_overflow.unwrap_or_else(|| {
        at!(EncodeError::Partition0Overflow {
            size: 0,
            max: (1 << 19) - 1,
        })
    }))
}

#[cfg(feature = "target-zensim")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_frame_lossy_with_diagnostics(
    writer: &mut Vec<u8>,
    data: &[u8],
    width: u32,
    height: u32,
    stride_bytes: usize,
    color: PixelLayout,
    params: &super::api::EncoderParams,
    stop: &dyn enough::Stop,
    progress: &dyn super::api::EncodeProgress,
) -> super::api::EncodeResult<(super::api::EncodeStats, super::api::EncodeDiagnostics)> {
    super::api::validate_frame_dimensions(width, height, true).at()?;
    let width_u16: u16 = width
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;
    let height_u16: u16 = height
        .try_into()
        .map_err(|_| at!(EncodeError::InvalidDimensions))?;

    let resolved_params =
        resolve_auto_preset_via_analyzer(params, data, width, height, stride_bytes, color);
    let params = resolved_params.as_ref().unwrap_or(params);

    if params.partition_limit.is_some() {
        let mut vp8_encoder = Vp8Encoder::new(writer);
        let stats = vp8_encoder.encode_image(
            data,
            color,
            width_u16,
            height_u16,
            stride_bytes,
            false,
            params,
            stop,
            progress,
        )?;
        let diag = vp8_encoder.into_diagnostics();
        return Ok((stats, diag));
    }

    const RETRY_LIMITS: [u8; 4] = [0, 40, 70, 100];
    let mut last_overflow = None;
    for &limit in &RETRY_LIMITS {
        stop.check().map_err(|e| at!(EncodeError::from(e)))?;

        let mut trial_buf = Vec::new();
        let mut trial_params = params.clone();
        trial_params.partition_limit = Some(limit);

        let mut vp8_encoder = Vp8Encoder::new(&mut trial_buf);
        match vp8_encoder.encode_image(
            data,
            color,
            width_u16,
            height_u16,
            stride_bytes,
            false,
            &trial_params,
            stop,
            progress,
        ) {
            Ok(stats) => {
                let diag = vp8_encoder.into_diagnostics();
                writer.extend_from_slice(&trial_buf);
                return Ok((stats, diag));
            }
            Err(e)
                if matches!(e.error(), EncodeError::Partition0Overflow { .. }) && limit < 100 =>
            {
                last_overflow = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        }
    }

    Err(last_overflow.unwrap_or_else(|| {
        at!(EncodeError::Partition0Overflow {
            size: 0,
            max: (1 << 19) - 1,
        })
    }))
}

/// wasm SIMD128 (and x86, same domain) SSE kernels vs the scalar reference.
#[cfg(test)]
mod openloop_aq_tests {
    use super::*;
    use crate::LossyConfig;
    use crate::encoder::api::{EncodeRequest, NoProgress, PixelLayout};

    #[test]
    fn openloop_scale_bounds_uniform_and_ordering() {
        // Uniform frame stays at neutral 256 (1.0x).
        let uniform = Vp8Encoder::compute_openloop_trellis_lambda_scale(
            &[120, 120, 120, 120],
            &[80, 80, 80, 80],
            &[40, 40, 40, 40],
        );
        assert_eq!(uniform, alloc::vec![256, 256, 256, 256]);

        // Mixed frame: flat MB < edge-on-smooth MB < isotropic textured MB, all within [160, 384].
        let scales = Vp8Encoder::compute_openloop_trellis_lambda_scale(
            &[255, 80, 10],
            &[0, 160, 240],
            &[0, 0, 220],
        );
        assert_eq!(scales.len(), 3);
        for &s in &scales {
            assert!((160..=384).contains(&s), "scale out of clamp: {s}");
        }
        assert!(
            scales[0] < 256,
            "flat MB should be finer (<256): {scales:?}"
        );
        assert!(
            scales[1] < scales[2],
            "edge-on-smooth (min_act=0) must stay finer than isotropic texture: {scales:?}"
        );
        assert!(
            scales[2] > 256,
            "isotropic textured MB should be coarser (>256): {scales:?}"
        );
    }

    #[test]
    fn prepared_frame_matches_oneshot_with_openloop_aq() {
        let (w, h) = (64usize, 64usize);
        let mut rgb = alloc::vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                let tex = if x >= 32 {
                    (((x * 7 + y * 13) & 3) as u8) * 40
                } else {
                    0
                };
                rgb[idx] = (x * 3) as u8 ^ tex;
                rgb[idx + 1] = (y * 3) as u8 ^ tex;
                rgb[idx + 2] = 100u8.wrapping_add(tex);
            }
        }
        for method in [4u8, 5, 6] {
            let cfg = LossyConfig::new().with_quality(70.0).with_method(method);
            let oneshot = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w as u32, h as u32)
                .encode()
                .expect("oneshot encode");

            let params = cfg.to_params();
            let mut prepared = PreparedLossyFrame::from_pixels(
                &rgb,
                PixelLayout::Rgb8,
                w as u32,
                h as u32,
                w * 3,
                true,
                &params,
                &enough::Unstoppable,
            )
            .expect("prepare");
            let (cached, _stats) = prepared
                .encode_trial(70, None, &enough::Unstoppable, &NoProgress)
                .expect("cached encode");
            // EncodeRequest wraps the raw VP8 payload in a 20-byte RIFF/WEBP/VP8 header
            // (plus 1 zero padding byte when payload length is odd).
            assert_eq!(&oneshot[0..4], b"RIFF");
            assert_eq!(&oneshot[12..16], b"VP8 ");
            let vp8_len = u32::from_le_bytes(oneshot[16..20].try_into().unwrap()) as usize;
            assert_eq!(
                &oneshot[20..20 + vp8_len],
                cached.as_slice(),
                "PreparedLossyFrame must be bit-identical to oneshot at m{method}"
            );
        }
    }

    #[test]
    fn perceptual_dc_and_clean_filter_respects_method_and_user_knobs() {
        let mut buf = Vec::new();
        let mut enc = Vp8Encoder::new(&mut buf);

        // m2-m6: perceptual DC deltas + sharpness 0->1 and 0.70x clean filter.
        for m in [2, 3, 4] {
            enc.apply_encoder_params(&LossyConfig::new().with_method(m).to_params());
            assert!(enc.use_perceptual_dc_quant());
            assert!(enc.use_clean_loop_filter());
            assert_eq!(enc.effective_filter_sharpness(), 1);
            assert_eq!(enc.scale_filter_level(40), 28);
        }

        // m0-m1: perceptual DC deltas active, full loop filter preserved.
        for m in [0, 1] {
            enc.apply_encoder_params(&LossyConfig::new().with_method(m).to_params());
            assert!(enc.use_perceptual_dc_quant());
            assert!(!enc.use_clean_loop_filter());
            assert_eq!(enc.effective_filter_sharpness(), 0);
            assert_eq!(enc.scale_filter_level(40), 40);
        }

        // Explicit filter_strength = 0 stays disabled.
        enc.apply_encoder_params(
            &LossyConfig::new()
                .with_method(6)
                .with_filter_strength(0)
                .to_params(),
        );
        assert!(enc.use_perceptual_dc_quant());
        assert!(!enc.use_clean_loop_filter());
        assert_eq!(enc.effective_filter_sharpness(), 0);

        // Explicit sharpness > 0 (or Preset::Photo) is preserved untouched.
        enc.apply_encoder_params(
            &LossyConfig::new()
                .with_method(6)
                .with_filter_sharpness(3)
                .to_params(),
        );
        assert!(enc.use_perceptual_dc_quant());
        assert!(!enc.use_clean_loop_filter());
        assert_eq!(enc.effective_filter_sharpness(), 3);
        assert_eq!(enc.scale_filter_level(40), 40);
    }
}

#[cfg(all(
    test,
    any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "x86_64"
    )
))]
mod simd_parity {
    use super::*;
    use alloc::vec::Vec;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn sse_mb_kernels_match_scalar() {
        #[cfg(target_arch = "wasm32")]
        let (t, luma, chroma) = (
            Wasm128Token::summon().expect("+simd128"),
            sse_16x16_luma_dispatch_wasm128,
            sse_8x8_chroma_dispatch_wasm128,
        );
        #[cfg(target_arch = "x86_64")]
        let (t, luma, chroma) = (
            X64V3Token::summon().expect("AVX2"),
            sse_16x16_luma_dispatch_v3,
            sse_8x8_chroma_dispatch_v3,
        );
        let mut s = 0x2468_ace0_1357_9bdfu64;
        for case in 0..2_000 {
            let (mbw, mbh) = (
                1 + (rng(&mut s) % 4) as usize,
                1 + (rng(&mut s) % 4) as usize,
            );
            let (mbx, mby) = ((rng(&mut s) as usize) % mbw, (rng(&mut s) as usize) % mbh);
            let yw = mbw * 16;
            let y: Vec<u8> = (0..yw * mbh * 16).map(|_| rng(&mut s) as u8).collect();
            let uvw = mbw * 8;
            let uv: Vec<u8> = (0..uvw * mbh * 8).map(|_| rng(&mut s) as u8).collect();
            let py: [u8; LUMA_BLOCK_SIZE] = core::array::from_fn(|_| rng(&mut s) as u8);
            let pc: [u8; CHROMA_BLOCK_SIZE] = core::array::from_fn(|_| rng(&mut s) as u8);
            assert_eq!(
                luma(t, &y, yw, mbx, mby, &py),
                sse_16x16_luma_dispatch_scalar(ScalarToken, &y, yw, mbx, mby, &py),
                "sse_16x16_luma case {case}"
            );
            assert_eq!(
                chroma(t, &uv, uvw, mbx, mby, &pc),
                sse_8x8_chroma_dispatch_scalar(ScalarToken, &uv, uvw, mbx, mby, &pc),
                "sse_8x8_chroma case {case} mb ({mbx},{mby}) of {mbw}x{mbh}"
            );
        }
    }
}
