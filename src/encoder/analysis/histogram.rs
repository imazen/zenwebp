//! DCT histogram collection for alpha estimation.
//!
//! This module computes DCT coefficient distributions for macroblock analysis.
//! The alpha value derived from histograms indicates block complexity/compressibility.
//!
//! ## SIMD Optimization Opportunities
//!
//! - `forward_dct_4x4`: 4x4 DCT butterfly operations (multiply-accumulate)
//! - Histogram accumulation with clamping

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::{BPS, DctHistogram, MAX_COEFF_THRESH, VP8_DSP_SCAN};

//------------------------------------------------------------------------------
// Forward DCT 4x4

/// Forward 4x4 DCT on residual (src - pred)
/// Ported from libwebp's FTransform_C
///
/// This is a SIMD optimization target - the butterfly operations
/// can be parallelized across rows/columns.
#[inline]
#[allow(clippy::identity_op)] // 0 + i patterns match libwebp's C code for clarity
pub fn forward_dct_4x4(
    src: &[u8],
    pred: &[u8],
    src_stride: usize,
    pred_stride: usize,
) -> [i16; 16] {
    let mut tmp = [0i32; 16];
    let mut out = [0i16; 16];

    // Horizontal pass: compute differences and first butterfly
    for i in 0..4 {
        let src_row = i * src_stride;
        let pred_row = i * pred_stride;
        // One bounds check per row instead of four.
        let s: &[u8; 4] = src[src_row..src_row + 4].try_into().unwrap();
        let p: &[u8; 4] = pred[pred_row..pred_row + 4].try_into().unwrap();

        let d0 = i32::from(s[0]) - i32::from(p[0]);
        let d1 = i32::from(s[1]) - i32::from(p[1]);
        let d2 = i32::from(s[2]) - i32::from(p[2]);
        let d3 = i32::from(s[3]) - i32::from(p[3]);

        let a0 = d0 + d3;
        let a1 = d1 + d2;
        let a2 = d1 - d2;
        let a3 = d0 - d3;

        tmp[0 + i * 4] = (a0 + a1) * 8;
        tmp[2 + i * 4] = (a0 - a1) * 8;
        tmp[1 + i * 4] = (a2 * 2217 + a3 * 5352 + 1812) >> 9;
        tmp[3 + i * 4] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }

    // Vertical pass
    for i in 0..4 {
        let a0 = tmp[0 + i] + tmp[12 + i];
        let a1 = tmp[4 + i] + tmp[8 + i];
        let a2 = tmp[4 + i] - tmp[8 + i];
        let a3 = tmp[0 + i] - tmp[12 + i];

        out[0 + i] = ((a0 + a1 + 7) >> 4) as i16;
        out[8 + i] = ((a0 - a1 + 7) >> 4) as i16;
        out[4 + i] = (((a2 * 2217 + a3 * 5352 + 12000) >> 16) + if a3 != 0 { 1 } else { 0 }) as i16;
        out[12 + i] = ((a3 * 2217 - a2 * 5352 + 51000) >> 16) as i16;
    }

    out
}

//------------------------------------------------------------------------------
// Histogram collection

/// Collect DCT histogram for a range of 4x4 blocks
/// Ported from libwebp's CollectHistogram_C / VP8CollectHistogram
///
/// # Arguments
/// * `src` - Source pixels (BPS stride)
/// * `pred` - Prediction pixels (BPS stride)
/// * `start_block` - First block index (in VP8DspScan)
/// * `end_block` - One past last block index
pub fn collect_histogram_bps(
    src: &[u8],
    pred: &[u8],
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    let mut distribution = [0u32; MAX_COEFF_THRESH + 1];

    for &scan_off in &VP8_DSP_SCAN[start_block..end_block] {
        let src_off = scan_off;
        let pred_off = scan_off;

        let dct_out = forward_dct_4x4(&src[src_off..], &pred[pred_off..], BPS, BPS);

        for coeff in dct_out.iter() {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            let clipped = v.min(MAX_COEFF_THRESH);
            distribution[clipped] += 1;
        }
    }

    DctHistogram::from_distribution(&distribution)
}

/// Collect histogram with explicit base offsets
/// Used when source and prediction are in different buffer regions
pub fn collect_histogram_with_offset(
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    use archmage::prelude::*;
    incant!(
        collect_histogram_dispatch(
            src_buf,
            src_base,
            pred_buf,
            pred_base,
            start_block,
            end_block
        ),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn collect_histogram_dispatch_v3(
    token: archmage::X64V3Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_sse2(
        token,
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn collect_histogram_dispatch_neon(
    token: archmage::NeonToken,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_neon(
        token,
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn collect_histogram_dispatch_wasm128(
    _token: archmage::Wasm128Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_scalar(
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

#[inline(always)]
fn collect_histogram_dispatch_scalar(
    _token: archmage::ScalarToken,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_scalar(
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

/// Scalar fallback for histogram collection
fn collect_histogram_with_offset_scalar(
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    let mut distribution = [0u32; MAX_COEFF_THRESH + 1];

    for j in start_block..end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);

        for coeff in dct_out.iter() {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            let clipped = v.min(MAX_COEFF_THRESH);
            distribution[clipped] += 1;
        }
    }

    DctHistogram::from_distribution(&distribution)
}

/// SIMD histogram collection using ftransform2 for paired-block DCT and AVX2
/// bin computation (`abs >> 3`, clamped to `MAX_COEFF_THRESH`, matching
/// libwebp's `CollectHistogram_SSE41` without scalar abs/shift/clamp).
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn collect_histogram_with_offset_sse2(
    _token: archmage::X64V3Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    use archmage::intrinsics::x86_64 as simd_mem;
    use core::arch::x86_64::*;

    let mut distribution = [0u32; MAX_COEFF_THRESH + 1];
    let max_thresh = _mm256_set1_epi16(MAX_COEFF_THRESH as i16);

    // Process blocks in pairs using ftransform2
    let mut j = start_block;
    while j + 1 < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        // ftransform2 processes two adjacent 4x4 blocks (8 bytes wide per row)
        let mut dct_out = [0i16; 32];
        crate::common::transform::ftransform2_sse2(
            _token,
            &src_buf[src_off..],
            &pred_buf[pred_off..],
            BPS,
            BPS,
            &mut dct_out,
        );

        // Compute all 32 clamped bin indices in 2 AVX2 vectors (6 instructions):
        // bin = min(|coeff| >> 3, MAX_COEFF_THRESH). DCT coeffs are bounded by
        // +-2040, so _mm256_abs_epi16 never overflows i16.
        let (lo, hi) = dct_out.split_at(16);
        let v0 = simd_mem::_mm256_loadu_si256(<&[i16; 16]>::try_from(lo).unwrap());
        let v1 = simd_mem::_mm256_loadu_si256(<&[i16; 16]>::try_from(hi).unwrap());
        let b0 = _mm256_min_epi16(_mm256_srai_epi16::<3>(_mm256_abs_epi16(v0)), max_thresh);
        let b1 = _mm256_min_epi16(_mm256_srai_epi16::<3>(_mm256_abs_epi16(v1)), max_thresh);
        let mut bins = [0i16; 32];
        let (blo, bhi) = bins.split_at_mut(16);
        simd_mem::_mm256_storeu_si256(<&mut [i16; 16]>::try_from(blo).unwrap(), b0);
        simd_mem::_mm256_storeu_si256(<&mut [i16; 16]>::try_from(bhi).unwrap(), b1);

        for &b in &bins {
            distribution[(b as usize) & MAX_COEFF_THRESH] += 1;
        }

        j += 2;
    }

    // Handle odd trailing block (shouldn't happen with VP8_DSP_SCAN but be safe)
    if j < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);

        for &coeff in &dct_out {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            distribution[v.min(MAX_COEFF_THRESH)] += 1;
        }
    }

    DctHistogram::from_distribution(&distribution)
}

/// NEON histogram collection using ftransform2 for paired-block DCT and NEON
/// bin computation (`abs >> 3`, clamped to `MAX_COEFF_THRESH`).
#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn collect_histogram_with_offset_neon(
    _token: archmage::NeonToken,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    use archmage::intrinsics::aarch64 as simd_mem;
    use core::arch::aarch64::*;

    let mut distribution = [0u32; MAX_COEFF_THRESH + 1];
    let max_thresh = vdupq_n_s32(MAX_COEFF_THRESH as i32);

    let mut j = start_block;
    while j + 1 < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let mut dct_out = [[0i32; 16]; 2];
        crate::common::transform::ftransform2_neon(
            _token,
            &src_buf[src_off..],
            &pred_buf[pred_off..],
            BPS,
            BPS,
            &mut dct_out,
        );

        let mut bins = [0i32; 4];
        for blk in &dct_out {
            for chunk in blk.chunks_exact(4) {
                let v = simd_mem::vld1q_s32(<&[i32; 4]>::try_from(chunk).unwrap());
                let b = vminq_s32(vshrq_n_s32::<3>(vabsq_s32(v)), max_thresh);
                simd_mem::vst1q_s32(&mut bins, b);
                for &idx in &bins {
                    distribution[(idx as usize) & MAX_COEFF_THRESH] += 1;
                }
            }
        }

        j += 2;
    }

    if j < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);

        for &coeff in &dct_out {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            distribution[v.min(MAX_COEFF_THRESH)] += 1;
        }
    }

    DctHistogram::from_distribution(&distribution)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collect_histogram_simd_matches_scalar() {
        let mut s = 0x1357_9bdf_2468_ace0_u64;
        let mut next = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut src = [0u8; 20 * BPS];
        let mut pred = [0u8; 20 * BPS];
        for case in 0..100 {
            let spread = [1u64, 16, 64, 256][case % 4];
            for p in &mut src {
                *p = (next() % spread) as u8;
            }
            for p in &mut pred {
                *p = (next() % spread) as u8;
            }
            let h_disp = collect_histogram_with_offset(&src, 0, &pred, 0, 0, 16);
            let h_scal = collect_histogram_with_offset_scalar(&src, 0, &pred, 0, 0, 16);
            assert_eq!(h_disp.max_value, h_scal.max_value, "max_value case {case}");
            assert_eq!(
                h_disp.last_non_zero, h_scal.last_non_zero,
                "last_non_zero case {case}"
            );
            assert_eq!(h_disp.get_alpha(), h_scal.get_alpha(), "alpha case {case}");
        }
    }
}
