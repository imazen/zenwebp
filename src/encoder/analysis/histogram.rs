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
    token: archmage::Wasm128Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_wasm128(
        token,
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

/// AVX2 2-block-at-once Pass 1 + Pass 2 DCT directly into clamped histogram
/// bins (`min(|coeff| >> 3, MAX_COEFF_THRESH)`), keeping Block 0 in the low
/// 128-bit lane and Block 1 in the high 128-bit lane of each YMM register.
/// Bit-identical to running `ftransform2_sse2` + `abs >> 3` + `min(31)`.
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
#[inline]
fn ftransform2_bins_v3(
    _token: archmage::X64V3Token,
    src: &[u8],
    ref_: &[u8],
    src_stride: usize,
    ref_stride: usize,
) -> [u64; 4] {
    use archmage::intrinsics::x86_64 as simd_mem;
    use core::arch::x86_64::*;

    let src_min = src_stride * 3 + 8;
    let ref_min = ref_stride * 3 + 8;
    assert!(src.len() >= src_min && ref_.len() >= ref_min);

    let zero128 = _mm_setzero_si128();
    let s0 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(<&[u8; 8]>::try_from(&src[..8]).unwrap()),
        zero128,
    );
    let s1 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(<&[u8; 8]>::try_from(&src[src_stride..src_stride + 8]).unwrap()),
        zero128,
    );
    let s2 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(
            <&[u8; 8]>::try_from(&src[src_stride * 2..src_stride * 2 + 8]).unwrap(),
        ),
        zero128,
    );
    let s3 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(
            <&[u8; 8]>::try_from(&src[src_stride * 3..src_stride * 3 + 8]).unwrap(),
        ),
        zero128,
    );

    let r0 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(<&[u8; 8]>::try_from(&ref_[..8]).unwrap()),
        zero128,
    );
    let r1 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(<&[u8; 8]>::try_from(&ref_[ref_stride..ref_stride + 8]).unwrap()),
        zero128,
    );
    let r2 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(
            <&[u8; 8]>::try_from(&ref_[ref_stride * 2..ref_stride * 2 + 8]).unwrap(),
        ),
        zero128,
    );
    let r3 = _mm_unpacklo_epi8(
        simd_mem::_mm_loadu_si64(
            <&[u8; 8]>::try_from(&ref_[ref_stride * 3..ref_stride * 3 + 8]).unwrap(),
        ),
        zero128,
    );

    let diff0 = _mm_sub_epi16(s0, r0);
    let diff1 = _mm_sub_epi16(s1, r1);
    let diff2 = _mm_sub_epi16(s2, r2);
    let diff3 = _mm_sub_epi16(s3, r3);

    // Low 128-bit lane = block 0, high 128-bit lane = block 1.
    let in01 = _mm256_set_m128i(
        _mm_unpackhi_epi32(diff0, diff1),
        _mm_unpacklo_epi32(diff0, diff1),
    );
    let in23 = _mm256_set_m128i(
        _mm_unpackhi_epi32(diff2, diff3),
        _mm_unpacklo_epi32(diff2, diff3),
    );

    // Pass 1 (lane-local 256-bit mirror of ftransform_pass1_i16)
    let k937 = _mm256_set1_epi32(937);
    let k1812 = _mm256_set1_epi32(1812);
    let k88p = _mm256_set1_epi16(8);
    let k88m = _mm256_set1_epi32(((((-8i16) as u16 as u32) << 16) | 8u32) as i32);
    let k5352_2217p = _mm256_set1_epi32(((2217u32 << 16) | 5352u32) as i32);
    let k5352_2217m = _mm256_set1_epi32(((((-5352i16) as u16 as u32) << 16) | 2217u32) as i32);

    let shuf01_p = _mm256_shufflehi_epi16::<0b10_11_00_01>(in01);
    let shuf23_p = _mm256_shufflehi_epi16::<0b10_11_00_01>(in23);
    let s01 = _mm256_unpacklo_epi64(shuf01_p, shuf23_p);
    let s32 = _mm256_unpackhi_epi64(shuf01_p, shuf23_p);
    let a01 = _mm256_add_epi16(s01, s32);
    let a32 = _mm256_sub_epi16(s01, s32);

    let tmp0 = _mm256_madd_epi16(a01, k88p);
    let tmp2 = _mm256_madd_epi16(a01, k88m);
    let tmp1 = _mm256_srai_epi32::<9>(_mm256_add_epi32(_mm256_madd_epi16(a32, k5352_2217p), k1812));
    let tmp3 = _mm256_srai_epi32::<9>(_mm256_add_epi32(_mm256_madd_epi16(a32, k5352_2217m), k937));

    let s03 = _mm256_packs_epi32(tmp0, tmp2);
    let s12 = _mm256_packs_epi32(tmp1, tmp3);
    let s_lo = _mm256_unpacklo_epi16(s03, s12);
    let s_hi = _mm256_unpackhi_epi16(s03, s12);
    let v23 = _mm256_unpackhi_epi32(s_lo, s_hi);
    let v01 = _mm256_unpacklo_epi32(s_lo, s_hi);
    let v32 = _mm256_shuffle_epi32::<0b01_00_11_10>(v23);

    // Pass 2 (lane-local 256-bit mirror of ftransform_pass2_i16)
    let zero = _mm256_setzero_si256();
    let seven = _mm256_set1_epi16(7);
    let k5352_2217 = _mm256_set1_epi32(((5352u32 << 16) | 2217u32) as i32);
    let k2217_5352 = _mm256_set1_epi32(((2217u32 << 16) | ((-5352i16) as u16 as u32)) as i32);
    let k12000_plus_one = _mm256_set1_epi32(12000 + (1 << 16));
    let k51000 = _mm256_set1_epi32(51000);

    let a32 = _mm256_sub_epi16(v01, v32);
    let a22 = _mm256_unpackhi_epi64(a32, a32);
    let b23 = _mm256_unpacklo_epi16(a22, a32);
    let e1 = _mm256_srai_epi32::<16>(_mm256_add_epi32(
        _mm256_madd_epi16(b23, k5352_2217),
        k12000_plus_one,
    ));
    let e3 = _mm256_srai_epi32::<16>(_mm256_add_epi32(_mm256_madd_epi16(b23, k2217_5352), k51000));
    let f1 = _mm256_packs_epi32(e1, e1);
    let f3 = _mm256_packs_epi32(e3, e3);
    let g1 = _mm256_add_epi16(f1, _mm256_cmpeq_epi16(a32, zero));

    let a01 = _mm256_add_epi16(v01, v32);
    let a01_plus_7 = _mm256_add_epi16(a01, seven);
    let a11 = _mm256_unpackhi_epi64(a01, a01);
    let d0 = _mm256_srai_epi16::<4>(_mm256_add_epi16(a01_plus_7, a11));
    let d2 = _mm256_srai_epi16::<4>(_mm256_sub_epi16(a01_plus_7, a11));

    let out_lo = _mm256_unpacklo_epi64(d0, g1);
    let out_hi = _mm256_unpacklo_epi64(d2, f3);

    // Clamped bin indices (0..=31) packed directly to 32 bytes in one YMM,
    // extracted as four u64 lanes (avoids 32 port-5 `vpextrb` instructions).
    let max_thresh = _mm256_set1_epi16(MAX_COEFF_THRESH as i16);
    let b0 = _mm256_min_epi16(_mm256_srai_epi16::<3>(_mm256_abs_epi16(out_lo)), max_thresh);
    let b1 = _mm256_min_epi16(_mm256_srai_epi16::<3>(_mm256_abs_epi16(out_hi)), max_thresh);
    let packed = _mm256_packus_epi16(b0, b1);

    let lo128 = _mm256_castsi256_si128(packed);
    let hi128 = _mm256_extracti128_si256::<1>(packed);
    [
        _mm_cvtsi128_si64(lo128) as u64,
        _mm_extract_epi64::<1>(lo128) as u64,
        _mm_cvtsi128_si64(hi128) as u64,
        _mm_extract_epi64::<1>(hi128) as u64,
    ]
}

/// Accumulate 8 packed bin bytes (each in `0..=31`) into two interleaved
/// histograms to halve store-to-load forwarding stalls on repeated zero bins,
/// with a 1-instruction fast path when all 8 high-frequency bins are zero.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
#[inline(always)]
fn accum_8_bins(w: u64, d0: &mut [u32; 32], d1: &mut [u32; 32]) {
    if w == 0 {
        d0[0] += 8;
        return;
    }
    d0[(w as usize) & 31] += 1;
    d1[((w >> 8) as usize) & 31] += 1;
    d0[((w >> 16) as usize) & 31] += 1;
    d1[((w >> 24) as usize) & 31] += 1;
    d0[((w >> 32) as usize) & 31] += 1;
    d1[((w >> 40) as usize) & 31] += 1;
    d0[((w >> 48) as usize) & 31] += 1;
    d1[((w >> 56) as usize) & 31] += 1;
}

/// AVX2 merge + reduction of two 32-bin histograms (`max_value`, `last_non_zero`).
/// Bit-identical to `DctHistogram::from_distribution`.
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
#[inline]
fn histogram_from_two_distributions_v3(
    _token: archmage::X64V3Token,
    dist0: &[u32; MAX_COEFF_THRESH + 1],
    dist1: &[u32; MAX_COEFF_THRESH + 1],
) -> DctHistogram {
    use archmage::intrinsics::x86_64 as simd_mem;
    use core::arch::x86_64::*;

    let d0 = _mm256_add_epi32(
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist0[0..8]).unwrap()),
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist1[0..8]).unwrap()),
    );
    let d1 = _mm256_add_epi32(
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist0[8..16]).unwrap()),
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist1[8..16]).unwrap()),
    );
    let d2 = _mm256_add_epi32(
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist0[16..24]).unwrap()),
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist1[16..24]).unwrap()),
    );
    let d3 = _mm256_add_epi32(
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist0[24..32]).unwrap()),
        simd_mem::_mm256_loadu_si256(<&[u32; 8]>::try_from(&dist1[24..32]).unwrap()),
    );

    // max_value across all 32 lanes
    let m01 = _mm256_max_epu32(d0, d1);
    let m23 = _mm256_max_epu32(d2, d3);
    let m8 = _mm256_max_epu32(m01, m23);
    let m4 = _mm_max_epu32(
        _mm256_castsi256_si128(m8),
        _mm256_extracti128_si256::<1>(m8),
    );
    let m2 = _mm_max_epu32(m4, _mm_shuffle_epi32::<0b01_00_11_10>(m4));
    let m1 = _mm_max_epu32(m2, _mm_shuffle_epi32::<0b00_00_00_01>(m2));
    let max_value = _mm_cvtsi128_si32(m1) as u32;

    // 32-bit bitmask of non-zero bins
    let zero = _mm256_setzero_si256();
    let z0 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d0, zero))) as u32;
    let z1 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d1, zero))) as u32;
    let z2 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d2, zero))) as u32;
    let z3 = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(d3, zero))) as u32;
    let nz_mask =
        ((!z0) & 0xff) | (((!z1) & 0xff) << 8) | (((!z2) & 0xff) << 16) | (((!z3) & 0xff) << 24);
    let last_non_zero = if nz_mask == 0 {
        1
    } else {
        (31 - nz_mask.leading_zeros()) as usize
    };

    DctHistogram {
        max_value,
        last_non_zero,
    }
}

/// `#[rite]` AVX2 histogram collector callable inside hoisted `#[arcane]` loops
/// without per-call dispatch or `vzeroupper` transitions.
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
pub(crate) fn collect_histogram_with_offset_v3_rite(
    token: archmage::X64V3Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    let mut dist0 = [0u32; MAX_COEFF_THRESH + 1];
    let mut dist1 = [0u32; MAX_COEFF_THRESH + 1];

    let mut j = start_block;
    while j + 1 < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let [w0, w1, w2, w3] =
            ftransform2_bins_v3(token, &src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        accum_8_bins(w0, &mut dist0, &mut dist1);
        accum_8_bins(w1, &mut dist0, &mut dist1);
        accum_8_bins(w2, &mut dist0, &mut dist1);
        accum_8_bins(w3, &mut dist0, &mut dist1);
        j += 2;
    }

    if j < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        for &coeff in &dct_out {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            dist0[v.min(MAX_COEFF_THRESH)] += 1;
        }
    }

    histogram_from_two_distributions_v3(token, &dist0, &dist1)
}

/// SIMD histogram collection entry shim for standalone callers.
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn collect_histogram_with_offset_sse2(
    token: archmage::X64V3Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_v3_rite(
        token,
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

/// NEON paired 4x4 DCT directly into 32 packed clamped histogram bins (`[u64; 4]`).
/// Bit-identical to `ftransform2` + `abs >> 3` + `min(31)`.
#[cfg(target_arch = "aarch64")]
#[archmage::rite]
#[inline]
fn ftransform2_bins_neon(
    token: archmage::NeonToken,
    src: &[u8],
    ref_: &[u8],
    src_stride: usize,
    ref_stride: usize,
) -> [u64; 4] {
    use core::arch::aarch64::*;

    let (b0_01, b0_23, b1_01, b1_23) =
        crate::common::transform::ftransform2_neon_vecs(token, src, ref_, src_stride, ref_stride);

    let max_thresh = vdupq_n_s16(MAX_COEFF_THRESH as i16);
    let c0 = vminq_s16(vshrq_n_s16::<3>(vabsq_s16(b0_01)), max_thresh);
    let c1 = vminq_s16(vshrq_n_s16::<3>(vabsq_s16(b0_23)), max_thresh);
    let c2 = vminq_s16(vshrq_n_s16::<3>(vabsq_s16(b1_01)), max_thresh);
    let c3 = vminq_s16(vshrq_n_s16::<3>(vabsq_s16(b1_23)), max_thresh);

    let p0 = vreinterpretq_u64_u8(vcombine_u8(vqmovun_s16(c0), vqmovun_s16(c1)));
    let p1 = vreinterpretq_u64_u8(vcombine_u8(vqmovun_s16(c2), vqmovun_s16(c3)));
    [
        vgetq_lane_u64::<0>(p0),
        vgetq_lane_u64::<1>(p0),
        vgetq_lane_u64::<0>(p1),
        vgetq_lane_u64::<1>(p1),
    ]
}

/// NEON merge + reduction of two 32-bin histograms (`max_value`, `last_non_zero`).
/// Bit-identical to `DctHistogram::from_distribution`.
#[cfg(target_arch = "aarch64")]
#[archmage::rite]
#[inline]
fn histogram_from_two_distributions_neon(
    _token: archmage::NeonToken,
    dist0: &[u32; MAX_COEFF_THRESH + 1],
    dist1: &[u32; MAX_COEFF_THRESH + 1],
) -> DctHistogram {
    use archmage::intrinsics::aarch64 as simd_mem;
    use core::arch::aarch64::*;

    let mut max_v = vdupq_n_u32(0);
    let mut nz_mask = 0u32;
    let bit_weights = simd_mem::vld1q_u32(&[1u32, 2, 4, 8]);

    for g in 0..8 {
        let base = g * 4;
        let a = simd_mem::vld1q_u32(<&[u32; 4]>::try_from(&dist0[base..base + 4]).unwrap());
        let b = simd_mem::vld1q_u32(<&[u32; 4]>::try_from(&dist1[base..base + 4]).unwrap());
        let sum = vaddq_u32(a, b);
        max_v = vmaxq_u32(max_v, sum);
        let nz = vtstq_u32(sum, sum);
        let bits = vaddvq_u32(vandq_u32(nz, bit_weights));
        nz_mask |= bits << base;
    }

    let max_value = vmaxvq_u32(max_v);
    let last_non_zero = if nz_mask == 0 {
        1
    } else {
        (31 - nz_mask.leading_zeros()) as usize
    };

    DctHistogram {
        max_value,
        last_non_zero,
    }
}

/// `#[rite]` NEON histogram collector callable inside hoisted `#[arcane]` loops
/// without per-call dispatch.
#[cfg(target_arch = "aarch64")]
#[archmage::rite]
pub(crate) fn collect_histogram_with_offset_neon_rite(
    token: archmage::NeonToken,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    let mut dist0 = [0u32; MAX_COEFF_THRESH + 1];
    let mut dist1 = [0u32; MAX_COEFF_THRESH + 1];

    let mut j = start_block;
    while j + 1 < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let [w0, w1, w2, w3] =
            ftransform2_bins_neon(token, &src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        accum_8_bins(w0, &mut dist0, &mut dist1);
        accum_8_bins(w1, &mut dist0, &mut dist1);
        accum_8_bins(w2, &mut dist0, &mut dist1);
        accum_8_bins(w3, &mut dist0, &mut dist1);
        j += 2;
    }

    if j < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        for &coeff in &dct_out {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            dist0[v.min(MAX_COEFF_THRESH)] += 1;
        }
    }

    histogram_from_two_distributions_neon(token, &dist0, &dist1)
}

/// NEON histogram collection entry shim for standalone callers.
#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn collect_histogram_with_offset_neon(
    token: archmage::NeonToken,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_neon_rite(
        token,
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
}

/// WASM128 paired 4x4 DCT directly into 32 packed clamped histogram bins (`[u64; 4]`).
#[cfg(target_arch = "wasm32")]
#[archmage::rite]
#[inline]
fn ftransform2_bins_wasm128(
    token: archmage::Wasm128Token,
    src: &[u8],
    ref_: &[u8],
    src_stride: usize,
    ref_stride: usize,
) -> [u64; 4] {
    use core::arch::wasm32::*;

    let (b0_01, b0_23, b1_01, b1_23) =
        crate::common::transform::ftransform2_wasm_vecs(token, src, ref_, src_stride, ref_stride);

    let max_thresh = i16x8_splat(MAX_COEFF_THRESH as i16);
    let c0 = i16x8_min(i16x8_shr(i16x8_abs(b0_01), 3), max_thresh);
    let c1 = i16x8_min(i16x8_shr(i16x8_abs(b0_23), 3), max_thresh);
    let c2 = i16x8_min(i16x8_shr(i16x8_abs(b1_01), 3), max_thresh);
    let c3 = i16x8_min(i16x8_shr(i16x8_abs(b1_23), 3), max_thresh);

    let p0 = u8x16_narrow_i16x8(c0, c1);
    let p1 = u8x16_narrow_i16x8(c2, c3);
    [
        u64x2_extract_lane::<0>(p0),
        u64x2_extract_lane::<1>(p0),
        u64x2_extract_lane::<0>(p1),
        u64x2_extract_lane::<1>(p1),
    ]
}

/// WASM128 merge + reduction of two 32-bin histograms (`max_value`, `last_non_zero`).
#[cfg(target_arch = "wasm32")]
#[archmage::rite]
#[inline]
fn histogram_from_two_distributions_wasm128(
    _token: archmage::Wasm128Token,
    dist0: &[u32; MAX_COEFF_THRESH + 1],
    dist1: &[u32; MAX_COEFF_THRESH + 1],
) -> DctHistogram {
    use archmage::intrinsics::wasm32 as simd_mem;
    use core::arch::wasm32::*;

    let zero = i32x4_splat(0);
    let mut max_v = zero;
    let mut nz_mask = 0u32;

    for g in 0..8 {
        let base = g * 4;
        let a = simd_mem::v128_load(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(
            <&[u32; 4]>::try_from(&dist0[base..base + 4]).unwrap(),
        ));
        let b = simd_mem::v128_load(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(
            <&[u32; 4]>::try_from(&dist1[base..base + 4]).unwrap(),
        ));
        let sum = u32x4_add(a, b);
        max_v = u32x4_max(max_v, sum);
        let nz = u32x4_ne(sum, zero);
        nz_mask |= (i32x4_bitmask(nz) as u32) << base;
    }

    let m0 = u32x4_extract_lane::<0>(max_v);
    let m1 = u32x4_extract_lane::<1>(max_v);
    let m2 = u32x4_extract_lane::<2>(max_v);
    let m3 = u32x4_extract_lane::<3>(max_v);
    let max_value = m0.max(m1).max(m2.max(m3));
    let last_non_zero = if nz_mask == 0 {
        1
    } else {
        (31 - nz_mask.leading_zeros()) as usize
    };

    DctHistogram {
        max_value,
        last_non_zero,
    }
}

/// `#[rite]` WASM128 histogram collector callable inside hoisted `#[arcane]` loops.
#[cfg(target_arch = "wasm32")]
#[archmage::rite]
pub(crate) fn collect_histogram_with_offset_wasm128_rite(
    token: archmage::Wasm128Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    let mut dist0 = [0u32; MAX_COEFF_THRESH + 1];
    let mut dist1 = [0u32; MAX_COEFF_THRESH + 1];

    let mut j = start_block;
    while j + 1 < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let [w0, w1, w2, w3] =
            ftransform2_bins_wasm128(token, &src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        accum_8_bins(w0, &mut dist0, &mut dist1);
        accum_8_bins(w1, &mut dist0, &mut dist1);
        accum_8_bins(w2, &mut dist0, &mut dist1);
        accum_8_bins(w3, &mut dist0, &mut dist1);
        j += 2;
    }

    if j < end_block {
        let scan_off = VP8_DSP_SCAN[j];
        let src_off = src_base + scan_off;
        let pred_off = pred_base + scan_off;

        let dct_out = forward_dct_4x4(&src_buf[src_off..], &pred_buf[pred_off..], BPS, BPS);
        for &coeff in &dct_out {
            let v = (coeff.unsigned_abs() >> 3) as usize;
            dist0[v.min(MAX_COEFF_THRESH)] += 1;
        }
    }

    histogram_from_two_distributions_wasm128(token, &dist0, &dist1)
}

#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
fn collect_histogram_with_offset_wasm128(
    token: archmage::Wasm128Token,
    src_buf: &[u8],
    src_base: usize,
    pred_buf: &[u8],
    pred_base: usize,
    start_block: usize,
    end_block: usize,
) -> DctHistogram {
    collect_histogram_with_offset_wasm128_rite(
        token,
        src_buf,
        src_base,
        pred_buf,
        pred_base,
        start_block,
        end_block,
    )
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
