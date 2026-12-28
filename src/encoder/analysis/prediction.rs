//! Prediction functions for analysis pass.
//!
//! These generate intra predictions for luma (16x16) and chroma (8x8) blocks
//! for use in DCT histogram analysis. Only DC and TM modes are used during
//! analysis (libwebp's MAX_INTRA16_MODE = 2).
//!
//! ## SIMD Optimizations
//!
//! - `pred_luma16_tm`, `pred_chroma8_tm`: TrueMotion prediction with SIMD clamping

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::{BPS, C8DC8, C8TM8, I16DC16, I16TM16};

use archmage::prelude::*;

#[cfg(target_arch = "aarch64")]
use archmage::intrinsics::aarch64 as simd_mem;
#[cfg(target_arch = "wasm32")]
use archmage::intrinsics::wasm32 as simd_mem;
#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

//------------------------------------------------------------------------------
// Block fill helpers

/// Fill a block with a constant value (BPS stride)
#[inline]
fn fill_block(dst: &mut [u8], value: u8, size: usize) {
    // One bounds check for the whole block; the loops below are check-free
    // (`size` is 8 or 16, both with BPS row stride).
    let dst = &mut dst[..(size - 1) * BPS + size];
    for y in 0..size {
        for x in 0..size {
            dst[y * BPS + x] = value;
        }
    }
}

/// Vertical prediction: copy top row to all rows
#[inline]
fn vertical_pred(dst: &mut [u8], top: Option<&[u8]>, size: usize) {
    if let Some(top) = top {
        let dst = &mut dst[..(size - 1) * BPS + size];
        let top = &top[..size];
        for y in 0..size {
            for x in 0..size {
                dst[y * BPS + x] = top[x];
            }
        }
    } else {
        fill_block(dst, 127, size);
    }
}

/// Horizontal prediction: copy left column to all columns
#[inline]
fn horizontal_pred(dst: &mut [u8], left: Option<&[u8]>, size: usize) {
    if let Some(left) = left {
        let dst = &mut dst[..(size - 1) * BPS + size];
        let left = &left[..size];
        for y in 0..size {
            for x in 0..size {
                dst[y * BPS + x] = left[y];
            }
        }
    } else {
        fill_block(dst, 129, size);
    }
}

//------------------------------------------------------------------------------
// Luma 16x16 predictions

/// Generate DC prediction for 16x16 luma block
/// Ported from libwebp's DCMode (size=16, round=16, shift=5)
pub fn pred_luma16_dc(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    let dc_val = match (top, left) {
        (Some(top), Some(left)) => {
            // Both borders: sum all 32 samples
            let dc: u32 = top[..16].iter().map(|&x| u32::from(x)).sum::<u32>()
                + left[..16].iter().map(|&x| u32::from(x)).sum::<u32>();
            ((dc + 16) >> 5) as u8
        }
        (Some(top), None) => {
            // Top only: sum 16 samples, double, then shift by 5
            let mut dc: u32 = top[..16].iter().map(|&x| u32::from(x)).sum();
            dc += dc; // Double
            ((dc + 16) >> 5) as u8
        }
        (None, Some(left)) => {
            // Left only: sum 16 samples, double, then shift by 5
            let mut dc: u32 = left[..16].iter().map(|&x| u32::from(x)).sum();
            dc += dc; // Double
            ((dc + 16) >> 5) as u8
        }
        (None, None) => {
            // No borders: use 128
            0x80u8
        }
    };

    // Fill 16x16 block
    for y in 0..16 {
        for x in 0..16 {
            dst[y * BPS + x] = dc_val;
        }
    }
}

/// Generate TM (TrueMotion) prediction for 16x16 luma block
/// Ported from libwebp's TrueMotion
///
/// left_with_corner\[0\] = top-left corner, left_with_corner\[1..17\] = left pixels
pub fn pred_luma16_tm(dst: &mut [u8], left_with_corner: Option<&[u8]>, top: Option<&[u8]>) {
    match (left_with_corner, top) {
        (Some(left), Some(top)) => {
            incant!(
                pred_luma16_tm_impl(dst, left, top),
                [v3, neon, wasm128, scalar]
            );
        }
        (Some(left), None) => {
            horizontal_pred(dst, Some(&left[1..17]), 16);
        }
        (None, Some(top)) => {
            vertical_pred(dst, Some(top), 16);
        }
        (None, None) => {
            fill_block(dst, 129, 16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pred_luma16_tm_impl_v3(token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_sse2(token, dst, left, top);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn pred_luma16_tm_impl_neon(token: NeonToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_neon(token, dst, left, top);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_luma16_tm_impl_wasm128(token: Wasm128Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_wasm128(token, dst, left, top);
}

#[inline(always)]
fn pred_luma16_tm_impl_scalar(_token: ScalarToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_scalar(dst, left, top);
}

/// Scalar TrueMotion for 16x16 luma.
#[inline]
fn pred_luma16_tm_scalar(dst: &mut [u8], left: &[u8], top: &[u8]) {
    let tl = i32::from(left[0]);
    for y in 0..16 {
        let l = i32::from(left[1 + y]);
        for x in 0..16 {
            let t = i32::from(top[x]);
            dst[y * BPS + x] = (l + t - tl).clamp(0, 255) as u8;
        }
    }
}

// pred_luma16_tm_dispatch removed — replaced by incant! in pred_luma16_tm

/// SSE2 TrueMotion: Process 16 pixels per row (`#[rite]` for hoisted loops).
/// Formula: dst[y][x] = clamp(left[y] + top[x] - tl, 0, 255)
#[cfg(target_arch = "x86_64")]
#[rite]
pub(crate) fn pred_luma16_tm_v3_rite(_token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    let zero = _mm_setzero_si128();

    // Load top row (16 bytes)
    let top_arr = <&[u8; 16]>::try_from(&top[..16]).unwrap();
    let top_vec = simd_mem::_mm_loadu_si128(top_arr);
    // Unpack to i16: top_lo = top[0..8], top_hi = top[8..16]
    let top_lo = _mm_unpacklo_epi8(top_vec, zero);
    let top_hi = _mm_unpackhi_epi8(top_vec, zero);

    // Broadcast top-left corner
    let tl = _mm_set1_epi16(i16::from(left[0]));

    // Precompute (top - tl) for each column
    let top_minus_tl_lo = _mm_sub_epi16(top_lo, tl);
    let top_minus_tl_hi = _mm_sub_epi16(top_hi, tl);

    for y in 0..16 {
        // Broadcast left[y+1] to all 8 positions
        let l = _mm_set1_epi16(i16::from(left[1 + y]));

        // Compute left + (top - tl) = left + top - tl
        let sum_lo = _mm_add_epi16(l, top_minus_tl_lo);
        let sum_hi = _mm_add_epi16(l, top_minus_tl_hi);

        // Clamp to [0, 255] and pack to u8
        let packed = _mm_packus_epi16(sum_lo, sum_hi);

        // Store 16 bytes to dst row
        let dst_arr = <&mut [u8; 16]>::try_from(&mut dst[y * BPS..y * BPS + 16]).unwrap();
        simd_mem::_mm_storeu_si128(dst_arr, packed);
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn pred_luma16_tm_sse2(token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_v3_rite(token, dst, left, top);
}

#[cfg(target_arch = "x86_64")]
#[rite]
pub(crate) fn make_luma16_preds_v3(
    token: X64V3Token,
    yuv_p: &mut [u8],
    left_with_corner: Option<&[u8]>,
    top: Option<&[u8]>,
) {
    let left_only = left_with_corner.map(|l| &l[1..17]);
    pred_luma16_dc(&mut yuv_p[I16DC16..], left_only, top);
    match (left_with_corner, top) {
        (Some(left), Some(top)) => pred_luma16_tm_v3_rite(token, &mut yuv_p[I16TM16..], left, top),
        (Some(left), None) => horizontal_pred(&mut yuv_p[I16TM16..], Some(&left[1..17]), 16),
        (None, Some(top)) => vertical_pred(&mut yuv_p[I16TM16..], Some(top), 16),
        (None, None) => fill_block(&mut yuv_p[I16TM16..], 129, 16),
    }
}

/// Generate all I16 predictions into yuv_p buffer
/// Ported from libwebp's VP8EncPredLuma16
///
/// left_with_corner: full y_left array where \[0\]=corner, \[1..17\]=left pixels
pub fn make_luma16_preds(yuv_p: &mut [u8], left_with_corner: Option<&[u8]>, top: Option<&[u8]>) {
    // DC prediction at I16DC16 (only needs left pixels, not corner)
    let left_only = left_with_corner.map(|l| &l[1..17]);
    pred_luma16_dc(&mut yuv_p[I16DC16..], left_only, top);

    // TM prediction at I16TM16 (needs corner at [0] and left pixels at [1..17])
    pred_luma16_tm(&mut yuv_p[I16TM16..], left_with_corner, top);

    // Note: V and H predictions not implemented since we only test DC and TM (MAX_INTRA16_MODE=2)
}

//------------------------------------------------------------------------------
// Chroma 8x8 predictions

/// Generate DC prediction for 8x8 chroma block into BPS-strided buffer
/// Ported from libwebp's DCMode (size=8, round=8, shift=4)
pub fn pred_chroma8_dc(dst: &mut [u8], left: Option<&[u8]>, top: Option<&[u8]>) {
    let dc_val = match (top, left) {
        (Some(top), Some(left)) => {
            // Both borders: sum all 16 samples
            let mut dc: u32 = 0;
            for i in 0..8 {
                dc += u32::from(top[i]);
                dc += u32::from(left[i]);
            }
            ((dc + 8) >> 4) as u8
        }
        (Some(top), None) => {
            // Top only: sum 8 samples, double, then shift by 4
            let mut dc: u32 = 0;
            for i in 0..8 {
                dc += u32::from(top[i]);
            }
            dc += dc; // Double
            ((dc + 8) >> 4) as u8
        }
        (None, Some(left)) => {
            // Left only: sum 8 samples, double, then shift by 4
            let mut dc: u32 = 0;
            for i in 0..8 {
                dc += u32::from(left[i]);
            }
            dc += dc; // Double
            ((dc + 8) >> 4) as u8
        }
        (None, None) => {
            // No borders: use 128
            0x80u8
        }
    };

    // Fill 8x8 block (fixed-size window: one bounds check at entry, none
    // in the loops — see CLAUDE.md "bounds check elimination").
    let dst: &mut [u8; 7 * BPS + 8] = (&mut dst[..7 * BPS + 8]).try_into().unwrap();
    for y in 0..8 {
        for x in 0..8 {
            dst[y * BPS + x] = dc_val;
        }
    }
}

/// Generate TM prediction for 8x8 chroma block
/// Ported from libwebp's TrueMotion
///
/// left_with_corner: \[0\]=corner, \[1..9\]=left pixels (matching u_left/v_left layout)
pub fn pred_chroma8_tm(dst: &mut [u8], left_with_corner: Option<&[u8]>, top: Option<&[u8]>) {
    match (left_with_corner, top) {
        (Some(left), Some(top)) => {
            incant!(
                pred_chroma8_tm_impl(dst, left, top),
                [v3, neon, wasm128, scalar]
            );
        }
        (Some(left), None) => {
            horizontal_pred(dst, Some(&left[1..9]), 8);
        }
        (None, Some(top)) => {
            vertical_pred(dst, Some(top), 8);
        }
        (None, None) => {
            fill_block(dst, 129, 8);
        }
    }
}

/// Scalar TrueMotion for 8x8 chroma.
#[inline]
fn pred_chroma8_tm_scalar(dst: &mut [u8], left: &[u8], top: &[u8]) {
    let dst: &mut [u8; 7 * BPS + 8] = (&mut dst[..7 * BPS + 8]).try_into().unwrap();
    let left: &[u8; 9] = (&left[..9]).try_into().unwrap();
    let top: &[u8; 8] = (&top[..8]).try_into().unwrap();
    let tl = i32::from(left[0]);
    for y in 0..8 {
        let l = i32::from(left[1 + y]);
        for x in 0..8 {
            let t = i32::from(top[x]);
            dst[y * BPS + x] = (l + t - tl).clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pred_chroma8_tm_impl_v3(token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_sse2(token, dst, left, top);
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn pred_chroma8_tm_impl_neon(token: NeonToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_neon(token, dst, left, top);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_chroma8_tm_impl_wasm128(token: Wasm128Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_wasm128(token, dst, left, top);
}

#[inline(always)]
fn pred_chroma8_tm_impl_scalar(_token: ScalarToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_scalar(dst, left, top);
}

/// SSE2 TrueMotion for 8x8 chroma (`#[rite]` for hoisted loops).
#[cfg(target_arch = "x86_64")]
#[rite]
pub(crate) fn pred_chroma8_tm_v3_rite(_token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    let dst: &mut [u8; 7 * BPS + 8] = (&mut dst[..7 * BPS + 8]).try_into().unwrap();
    let left: &[u8; 9] = (&left[..9]).try_into().unwrap();
    let zero = _mm_setzero_si128();

    let top_bytes = simd_mem::_mm_loadu_si64(<&[u8; 8]>::try_from(&top[..8]).unwrap());
    let top_i16 = _mm_unpacklo_epi8(top_bytes, zero);
    let tl = _mm_set1_epi16(i16::from(left[0]));
    let top_minus_tl = _mm_sub_epi16(top_i16, tl);

    for y in 0..8 {
        let l = _mm_set1_epi16(i16::from(left[1 + y]));
        let sum = _mm_add_epi16(l, top_minus_tl);
        let packed = _mm_packus_epi16(sum, zero);
        let dst_row: &mut [u8; 8] = (&mut dst[y * BPS..y * BPS + 8]).try_into().unwrap();
        dst_row.copy_from_slice(&(_mm_cvtsi128_si64(packed) as u64).to_ne_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn pred_chroma8_tm_sse2(token: X64V3Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_v3_rite(token, dst, left, top);
}

#[cfg(target_arch = "x86_64")]
#[rite]
pub(crate) fn make_chroma8_preds_v3(
    token: X64V3Token,
    yuv_p: &mut [u8],
    u_left: Option<&[u8]>,
    v_left: Option<&[u8]>,
    uv_top: Option<&[u8]>,
) {
    let u_left_only = u_left.map(|l| &l[1..9]);
    let v_left_only = v_left.map(|l| &l[1..9]);
    let u_top = uv_top.map(|t| &t[0..8]);
    let v_top = uv_top.map(|t| &t[8..16]);

    pred_chroma8_dc(&mut yuv_p[C8DC8..], u_left_only, u_top);
    pred_chroma8_dc(&mut yuv_p[C8DC8 + 8..], v_left_only, v_top);

    match (u_left, u_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_v3_rite(token, &mut yuv_p[C8TM8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8..], 129, 8),
    }
    match (v_left, v_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_v3_rite(token, &mut yuv_p[C8TM8 + 8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8 + 8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8 + 8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8 + 8..], 129, 8),
    }
}

// =============================================================================
// NEON (aarch64) TrueMotion predictions
// =============================================================================

// pred_luma16_tm_neon_dispatch removed — replaced by incant! in pred_luma16_tm

/// NEON TrueMotion: Process 16 pixels per row (`#[rite]` for hoisted loops).
/// Formula: dst[y][x] = clamp(left[y] + top[x] - tl, 0, 255)
#[cfg(target_arch = "aarch64")]
#[rite]
pub(crate) fn pred_luma16_tm_neon_rite(_token: NeonToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    let top_vec = simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&top[..16]).unwrap());
    let top_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(top_vec)));
    let top_hi = vreinterpretq_s16_u16(vmovl_high_u8(top_vec));

    let tl = vdupq_n_s16(i16::from(left[0]));
    let top_minus_tl_lo = vsubq_s16(top_lo, tl);
    let top_minus_tl_hi = vsubq_s16(top_hi, tl);

    for y in 0..16 {
        let l = vdupq_n_s16(i16::from(left[1 + y]));
        let sum_lo = vaddq_s16(l, top_minus_tl_lo);
        let sum_hi = vaddq_s16(l, top_minus_tl_hi);
        let packed = vcombine_u8(vqmovun_s16(sum_lo), vqmovun_s16(sum_hi));
        let dst_arr = <&mut [u8; 16]>::try_from(&mut dst[y * BPS..y * BPS + 16]).unwrap();
        simd_mem::vst1q_u8(dst_arr, packed);
    }
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn pred_luma16_tm_neon(token: NeonToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_neon_rite(token, dst, left, top);
}

#[cfg(target_arch = "aarch64")]
#[rite]
pub(crate) fn make_luma16_preds_neon(
    token: NeonToken,
    yuv_p: &mut [u8],
    left_with_corner: Option<&[u8]>,
    top: Option<&[u8]>,
) {
    let left_only = left_with_corner.map(|l| &l[1..17]);
    pred_luma16_dc(&mut yuv_p[I16DC16..], left_only, top);
    match (left_with_corner, top) {
        (Some(left), Some(top)) => {
            pred_luma16_tm_neon_rite(token, &mut yuv_p[I16TM16..], left, top)
        }
        (Some(left), None) => horizontal_pred(&mut yuv_p[I16TM16..], Some(&left[1..17]), 16),
        (None, Some(top)) => vertical_pred(&mut yuv_p[I16TM16..], Some(top), 16),
        (None, None) => fill_block(&mut yuv_p[I16TM16..], 129, 16),
    }
}

/// NEON TrueMotion for 8x8 chroma (`#[rite]` for hoisted loops).
#[cfg(target_arch = "aarch64")]
#[rite]
pub(crate) fn pred_chroma8_tm_neon_rite(
    _token: NeonToken,
    dst: &mut [u8],
    left: &[u8],
    top: &[u8],
) {
    let top_bytes = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&top[..8]).unwrap());
    let top_i16 = vreinterpretq_s16_u16(vmovl_u8(top_bytes));

    let tl = vdupq_n_s16(i16::from(left[0]));
    let top_minus_tl = vsubq_s16(top_i16, tl);

    for y in 0..8 {
        let l = vdupq_n_s16(i16::from(left[1 + y]));
        let sum = vaddq_s16(l, top_minus_tl);
        let packed = vqmovun_s16(sum);
        let dst_arr = <&mut [u8; 8]>::try_from(&mut dst[y * BPS..y * BPS + 8]).unwrap();
        simd_mem::vst1_u8(dst_arr, packed);
    }
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn pred_chroma8_tm_neon(token: NeonToken, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_neon_rite(token, dst, left, top);
}

#[cfg(target_arch = "aarch64")]
#[rite]
pub(crate) fn make_chroma8_preds_neon(
    token: NeonToken,
    yuv_p: &mut [u8],
    u_left: Option<&[u8]>,
    v_left: Option<&[u8]>,
    uv_top: Option<&[u8]>,
) {
    let u_left_only = u_left.map(|l| &l[1..9]);
    let v_left_only = v_left.map(|l| &l[1..9]);
    let u_top = uv_top.map(|t| &t[0..8]);
    let v_top = uv_top.map(|t| &t[8..16]);

    pred_chroma8_dc(&mut yuv_p[C8DC8..], u_left_only, u_top);
    pred_chroma8_dc(&mut yuv_p[C8DC8 + 8..], v_left_only, v_top);

    match (u_left, u_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_neon_rite(token, &mut yuv_p[C8TM8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8..], 129, 8),
    }
    match (v_left, v_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_neon_rite(token, &mut yuv_p[C8TM8 + 8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8 + 8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8 + 8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8 + 8..], 129, 8),
    }
}

/// Generate all chroma predictions into yuv_p buffer
/// Ported from libwebp's VP8EncPredChroma8
///
/// Note: In libwebp, U and V predictions are interleaved in the buffer.
/// u_left_with_corner/v_left_with_corner: \[0\]=corner, \[1..9\]=left pixels
/// uv_top: U at [0..8], V at [8..16]
pub fn make_chroma8_preds(
    yuv_p: &mut [u8],
    u_left_with_corner: Option<&[u8]>,
    v_left_with_corner: Option<&[u8]>,
    uv_top: Option<&[u8]>,
) {
    // Extract U and V top borders if available
    let (u_top, v_top) = if let Some(uv_top) = uv_top {
        (Some(&uv_top[0..8]), Some(&uv_top[8..16]))
    } else {
        (None, None)
    };

    // For DC prediction, extract just the left pixels (no corner)
    let u_left_only = u_left_with_corner.map(|l| &l[1..9]);
    let v_left_only = v_left_with_corner.map(|l| &l[1..9]);

    // DC prediction for U at C8DC8
    pred_chroma8_dc(&mut yuv_p[C8DC8..], u_left_only, u_top);

    // DC prediction for V at C8DC8 + 8 (V is 8 pixels to the right of U)
    pred_chroma8_dc(&mut yuv_p[C8DC8 + 8..], v_left_only, v_top);

    // TM prediction for U at C8TM8 (needs corner)
    pred_chroma8_tm(&mut yuv_p[C8TM8..], u_left_with_corner, u_top);

    // TM prediction for V at C8TM8 + 8
    pred_chroma8_tm(&mut yuv_p[C8TM8 + 8..], v_left_with_corner, v_top);
}

// =============================================================================
// WASM SIMD128 TrueMotion predictions
// =============================================================================

#[cfg(target_arch = "wasm32")]
#[rite]
pub(crate) fn pred_luma16_tm_wasm128_rite(
    _token: Wasm128Token,
    dst: &mut [u8],
    left: &[u8],
    top: &[u8],
) {
    let top_vec = simd_mem::v128_load(<&[u8; 16]>::try_from(&top[..16]).unwrap());
    let top_lo = u16x8_extend_low_u8x16(top_vec);
    let top_hi = u16x8_extend_high_u8x16(top_vec);

    let tl = i16x8_splat(i16::from(left[0]));
    let top_minus_tl_lo = i16x8_sub(top_lo, tl);
    let top_minus_tl_hi = i16x8_sub(top_hi, tl);

    for y in 0..16 {
        let l = i16x8_splat(i16::from(left[1 + y]));
        let sum_lo = i16x8_add(l, top_minus_tl_lo);
        let sum_hi = i16x8_add(l, top_minus_tl_hi);
        let packed = u8x16_narrow_i16x8(sum_lo, sum_hi);
        let dst_arr = <&mut [u8; 16]>::try_from(&mut dst[y * BPS..y * BPS + 16]).unwrap();
        simd_mem::v128_store(dst_arr, packed);
    }
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn pred_luma16_tm_wasm128(token: Wasm128Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_luma16_tm_wasm128_rite(token, dst, left, top);
}

#[cfg(target_arch = "wasm32")]
#[rite]
pub(crate) fn make_luma16_preds_wasm128(
    token: Wasm128Token,
    yuv_p: &mut [u8],
    left_with_corner: Option<&[u8]>,
    top: Option<&[u8]>,
) {
    let left_only = left_with_corner.map(|l| &l[1..17]);
    pred_luma16_dc(&mut yuv_p[I16DC16..], left_only, top);
    match (left_with_corner, top) {
        (Some(left), Some(top)) => {
            pred_luma16_tm_wasm128_rite(token, &mut yuv_p[I16TM16..], left, top)
        }
        (Some(left), None) => horizontal_pred(&mut yuv_p[I16TM16..], Some(&left[1..17]), 16),
        (None, Some(top)) => vertical_pred(&mut yuv_p[I16TM16..], Some(top), 16),
        (None, None) => fill_block(&mut yuv_p[I16TM16..], 129, 16),
    }
}

#[cfg(target_arch = "wasm32")]
#[rite]
pub(crate) fn pred_chroma8_tm_wasm128_rite(
    _token: Wasm128Token,
    dst: &mut [u8],
    left: &[u8],
    top: &[u8],
) {
    let top_u64 = u64::from_ne_bytes(top[..8].try_into().unwrap());
    let top_i16 = u16x8_extend_low_u8x16(u64x2(top_u64, 0));

    let tl = i16x8_splat(i16::from(left[0]));
    let top_minus_tl = i16x8_sub(top_i16, tl);

    for y in 0..8 {
        let l = i16x8_splat(i16::from(left[1 + y]));
        let sum = i16x8_add(l, top_minus_tl);
        let packed = u64x2_extract_lane::<0>(u8x16_narrow_i16x8(sum, sum));
        dst[y * BPS..y * BPS + 8].copy_from_slice(&packed.to_ne_bytes());
    }
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn pred_chroma8_tm_wasm128(token: Wasm128Token, dst: &mut [u8], left: &[u8], top: &[u8]) {
    pred_chroma8_tm_wasm128_rite(token, dst, left, top);
}

#[cfg(target_arch = "wasm32")]
#[rite]
pub(crate) fn make_chroma8_preds_wasm128(
    token: Wasm128Token,
    yuv_p: &mut [u8],
    u_left: Option<&[u8]>,
    v_left: Option<&[u8]>,
    uv_top: Option<&[u8]>,
) {
    let u_left_only = u_left.map(|l| &l[1..9]);
    let v_left_only = v_left.map(|l| &l[1..9]);
    let u_top = uv_top.map(|t| &t[0..8]);
    let v_top = uv_top.map(|t| &t[8..16]);

    pred_chroma8_dc(&mut yuv_p[C8DC8..], u_left_only, u_top);
    pred_chroma8_dc(&mut yuv_p[C8DC8 + 8..], v_left_only, v_top);

    match (u_left, u_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_wasm128_rite(token, &mut yuv_p[C8TM8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8..], 129, 8),
    }
    match (v_left, v_top) {
        (Some(l), Some(t)) => pred_chroma8_tm_wasm128_rite(token, &mut yuv_p[C8TM8 + 8..], l, t),
        (Some(l), None) => horizontal_pred(&mut yuv_p[C8TM8 + 8..], Some(&l[1..9]), 8),
        (None, Some(t)) => vertical_pred(&mut yuv_p[C8TM8 + 8..], Some(t), 8),
        (None, None) => fill_block(&mut yuv_p[C8TM8 + 8..], 129, 8),
    }
}
