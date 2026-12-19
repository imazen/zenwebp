//! Spectral distortion functions for VP8 encoding.
//!
//! This module contains Hadamard transform-based distortion functions (TDisto)
//! and flatness detection utilities. These are prime candidates for SIMD
//! optimization as they operate on 4x4/8x8/16x16 pixel blocks.
//!
//! ## Key functions
//!
//! - [`t_transform`]: Weighted 4x4 Hadamard transform (SIMD candidate)
//! - [`tdisto_4x4`], [`tdisto_16x16`]: Spectral distortion measurement
//! - [`is_flat_source_16`]: Flat block detection (SIMD candidate)
//!
//! ## Relationship to psy module
//!
//! The `t_transform` here computes a *weighted* Hadamard for distortion.
//! The `psy::satd_4x4` computes an *unweighted* Hadamard
//! for energy measurement. Both use the same transform kernel.

#![allow(dead_code)]

use archmage::prelude::*;

#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

/// Hadamard transform for a 4x4 block, weighted by w[].
/// Returns the sum of |transformed_coeff| * weight.
///
/// This is a 4x4 Hadamard (Walsh-Hadamard) transform that measures
/// frequency-weighted energy in the block.
///
/// # Arguments
/// * `input` - 4x4 block of pixels (accessed with given stride)
/// * `stride` - Row stride of input buffer
/// * `w` - 16 weights for frequency weighting (CSF table)
#[inline]
pub fn t_transform(input: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    t_transform_scalar(input, stride, w)
}

/// Scalar implementation of t_transform.
#[inline]
fn t_transform_scalar(input: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut tmp = [0i32; 16];

    // Horizontal pass
    for i in 0..4 {
        let row = i * stride;
        let a0 = i32::from(input[row]) + i32::from(input[row + 2]);
        let a1 = i32::from(input[row + 1]) + i32::from(input[row + 3]);
        let a2 = i32::from(input[row + 1]) - i32::from(input[row + 3]);
        let a3 = i32::from(input[row]) - i32::from(input[row + 2]);
        tmp[i * 4] = a0 + a1;
        tmp[i * 4 + 1] = a3 + a2;
        tmp[i * 4 + 2] = a3 - a2;
        tmp[i * 4 + 3] = a0 - a1;
    }

    // Vertical pass with weighting
    let mut sum = 0i32;
    for i in 0..4 {
        let a0 = tmp[i] + tmp[8 + i];
        let a1 = tmp[4 + i] + tmp[12 + i];
        let a2 = tmp[4 + i] - tmp[12 + i];
        let a3 = tmp[i] - tmp[8 + i];
        let b0 = a0 + a1;
        let b1 = a3 + a2;
        let b2 = a3 - a2;
        let b3 = a0 - a1;

        sum += i32::from(w[i]) * b0.abs();
        sum += i32::from(w[4 + i]) * b1.abs();
        sum += i32::from(w[8 + i]) * b2.abs();
        sum += i32::from(w[12 + i]) * b3.abs();
    }
    sum
}

/// Compute spectral distortion between two 4x4 blocks.
///
/// Returns |TTransform(a) - TTransform(b)| >> 5
///
/// This measures the perceptual difference between blocks using
/// a frequency-weighted Hadamard transform.
///
/// Uses fused SIMD implementation that processes both blocks in parallel
/// like libwebp's Disto4x4_SSE2.
///
/// # Arguments
/// * `a` - First 4x4 block (source)
/// * `b` - Second 4x4 block (prediction/reconstruction)
/// * `stride` - Row stride of both buffers
/// * `w` - 16 weights for frequency weighting (CSF table)
#[inline]
pub fn tdisto_4x4(a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    incant!(
        tdisto_4x4_dispatch(a, b, stride, w),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn tdisto_4x4_dispatch_v3(
    _token: X64V3Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    crate::common::simd_sse::tdisto_4x4_fused_sse2(_token, a, b, stride, w)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tdisto_4x4_dispatch_neon(
    token: NeonToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    crate::common::simd_neon::tdisto_4x4_fused_neon(token, a, b, stride, w)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn tdisto_4x4_dispatch_wasm128(
    token: Wasm128Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    crate::common::simd_wasm::tdisto_4x4_fused_wasm(token, a, b, stride, w)
}

#[inline(always)]
fn tdisto_4x4_dispatch_scalar(
    _token: ScalarToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    let sum1 = t_transform(a, stride, w);
    let sum2 = t_transform(b, stride, w);
    (sum2 - sum1).abs() >> 5
}

/// Compute spectral distortion between two 16x16 blocks.
///
/// Calls tdisto_4x4 16 times for each 4x4 sub-block.
/// On x86_64 with SIMD, dispatches once and calls SSE2 variant directly for all 16 blocks.
///
/// # Arguments
/// * `a` - First 16x16 block (source)
/// * `b` - Second 16x16 block (prediction/reconstruction)
/// * `stride` - Row stride of both buffers
/// * `w` - 16 weights for frequency weighting (CSF table)
#[inline]
pub fn tdisto_16x16(a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    incant!(
        tdisto_16x16_dispatch(a, b, stride, w),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tdisto_16x16_dispatch_v3(
    token: X64V3Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_16x16_sse2(token, a, b, stride, w)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tdisto_16x16_dispatch_neon(
    token: NeonToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_16x16_neon(token, a, b, stride, w)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn tdisto_16x16_dispatch_wasm128(
    token: Wasm128Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_16x16_wasm(token, a, b, stride, w)
}

#[inline(always)]
fn tdisto_16x16_dispatch_scalar(
    _token: ScalarToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let offset = y * 4 * stride + x * 4;
            d += tdisto_4x4(&a[offset..], &b[offset..], stride, w);
        }
    }
    d
}

/// SSE2 variant: single dispatch for all 16 sub-blocks
#[arcane]
fn tdisto_16x16_sse2(_token: X64V3Token, a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_sse::tdisto_4x4_fused_sse2(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// Compute spectral distortion between two 8x8 blocks (for chroma).
///
/// Calls tdisto_4x4 4 times for each 4x4 sub-block.
/// On x86_64 with SIMD, dispatches once and calls SSE2 variant directly.
#[inline]
pub fn tdisto_8x8(a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    incant!(
        tdisto_8x8_dispatch(a, b, stride, w),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn tdisto_8x8_dispatch_v3(
    token: X64V3Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_8x8_sse2(token, a, b, stride, w)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tdisto_8x8_dispatch_neon(
    token: NeonToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_8x8_neon(token, a, b, stride, w)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn tdisto_8x8_dispatch_wasm128(
    token: Wasm128Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    tdisto_8x8_wasm(token, a, b, stride, w)
}

#[inline(always)]
fn tdisto_8x8_dispatch_scalar(
    _token: ScalarToken,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let offset = y * 4 * stride + x * 4;
            d += tdisto_4x4(&a[offset..], &b[offset..], stride, w);
        }
    }
    d
}

/// NEON variant: single dispatch for all 16 sub-blocks
#[arcane]
fn tdisto_16x16_neon(_token: NeonToken, a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_neon::tdisto_4x4_fused_inner(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// NEON variant: single dispatch for all 4 sub-blocks
#[arcane]
fn tdisto_8x8_neon(_token: NeonToken, a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_neon::tdisto_4x4_fused_inner(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// Wasm SIMD128 variant: single dispatch for all 16 sub-blocks
#[arcane]
fn tdisto_16x16_wasm(
    _token: Wasm128Token,
    a: &[u8],
    b: &[u8],
    stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_wasm::tdisto_4x4_fused_wasm(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// Wasm SIMD128 variant: single dispatch for all 4 sub-blocks
#[arcane]
fn tdisto_8x8_wasm(_token: Wasm128Token, a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_wasm::tdisto_4x4_fused_wasm(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// SSE2 variant: single dispatch for all 4 sub-blocks
#[arcane]
fn tdisto_8x8_sse2(_token: X64V3Token, a: &[u8], b: &[u8], stride: usize, w: &[u16; 16]) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let offset = y * 4 * stride + x * 4;
            d += crate::common::simd_sse::tdisto_4x4_fused_sse2(
                _token,
                &a[offset..],
                &b[offset..],
                stride,
                w,
            );
        }
    }
    d
}

/// Compute spectral distortion between two 16x16 blocks with independent strides.
#[inline]
pub fn tdisto_16x16_strided(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    incant!(
        tdisto_16x16_strided_dispatch(a, a_stride, b, b_stride, w),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn tdisto_16x16_strided_dispatch_v3(
    _token: X64V3Token,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_sse::tdisto_4x4_fused_strided_sse2(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn tdisto_16x16_strided_dispatch_neon(
    _token: NeonToken,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_neon::tdisto_4x4_fused_strided_inner(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn tdisto_16x16_strided_dispatch_wasm128(
    _token: Wasm128Token,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_wasm::tdisto_4x4_fused_strided_wasm(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[inline(always)]
fn tdisto_16x16_strided_dispatch_scalar(
    _token: ScalarToken,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            let sum1 = t_transform(&a[a_off..], a_stride, w);
            let sum2 = t_transform(&b[b_off..], b_stride, w);
            d += (sum2 - sum1).abs() >> 5;
        }
    }
    d
}

/// Compute spectral distortion between two 8x8 blocks with independent strides.
#[inline]
pub fn tdisto_8x8_strided(
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    incant!(
        tdisto_8x8_strided_dispatch(a, a_stride, b, b_stride, w),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn tdisto_8x8_strided_dispatch_v3(
    _token: X64V3Token,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_sse::tdisto_4x4_fused_strided_sse2(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn tdisto_8x8_strided_dispatch_neon(
    _token: NeonToken,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_neon::tdisto_4x4_fused_strided_inner(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn tdisto_8x8_strided_dispatch_wasm128(
    _token: Wasm128Token,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            d += crate::common::simd_wasm::tdisto_4x4_fused_strided_wasm(
                _token,
                &a[a_off..],
                a_stride,
                &b[b_off..],
                b_stride,
                w,
            );
        }
    }
    d
}

#[inline(always)]
fn tdisto_8x8_strided_dispatch_scalar(
    _token: ScalarToken,
    a: &[u8],
    a_stride: usize,
    b: &[u8],
    b_stride: usize,
    w: &[u16; 16],
) -> i32 {
    let mut d = 0i32;
    for y in 0..2 {
        for x in 0..2 {
            let a_off = y * 4 * a_stride + x * 4;
            let b_off = y * 4 * b_stride + x * 4;
            let sum1 = t_transform(&a[a_off..], a_stride, w);
            let sum2 = t_transform(&b[b_off..], b_stride, w);
            d += (sum2 - sum1).abs() >> 5;
        }
    }
    d
}

//------------------------------------------------------------------------------
// Flat source detection
//
// Detects if a source block is "flat" (uniform color).
// Used to force DC mode at image edges to avoid prediction artifacts.

/// Check if a 16x16 source block is flat (all pixels same value).
///
/// Returns true if the first pixel value repeats throughout the block.
/// This is used for edge macroblocks where prediction from unavailable
/// neighbors would create artifacts.
///
/// # Arguments
/// * `src` - Source pixels (16x16 block accessed with given stride)
/// * `stride` - Row stride of source buffer
///
/// NOTE on its tier behaviour, measured 2026-07-31 (benches/kernel_tiers.rs):
/// this predicate's NEON-vs-scalar ratio is WORKLOAD-DEPENDENT, and the
/// dispatch is deliberately left alone because of it.
///
///   flat 16x16 block  (full traversal):  8.2 ns vs 111.3 ns   13.6x
///   non-flat block    (early exit):      7.7 ns vs   5.9 ns    0.76x
///
/// `is_flat_source_16_scalar` returns at the FIRST differing pixel, so on
/// non-flat input it finishes in about one comparison while any vector form
/// loads a whole 16-byte row. Measuring only non-flat input reports 0.74x and
/// reads like a broken SIMD path; measuring only flat input reports 13.6x and
/// reads like a huge win. Both are real, and which one dominates depends on
/// content — flat 16x16 blocks are uncommon in photographs and common in
/// screen content.
///
/// Arithmetic for anyone revisiting: the scalar early exit saves ~2 ns per
/// non-flat block, the vector path saves ~103 ns per flat one, so SIMD wins on
/// average once roughly 2% of blocks are flat. Do NOT "fix" this to scalar on
/// the strength of the non-flat number alone.
#[inline]
pub fn is_flat_source_16(src: &[u8], stride: usize) -> bool {
    incant!(
        is_flat_source_16_impl(src, stride),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn is_flat_source_16_impl_v3(_token: X64V3Token, src: &[u8], stride: usize) -> bool {
    is_flat_source_16_sse2(_token, src, stride)
}

#[cfg(target_arch = "aarch64")]
fn is_flat_source_16_impl_neon(token: NeonToken, src: &[u8], stride: usize) -> bool {
    crate::common::simd_neon::is_flat_source_16_neon(token, src, stride)
}

#[cfg(target_arch = "wasm32")]
fn is_flat_source_16_impl_wasm128(token: Wasm128Token, src: &[u8], stride: usize) -> bool {
    crate::common::simd_wasm::is_flat_source_16_wasm(token, src, stride)
}

fn is_flat_source_16_impl_scalar(_token: ScalarToken, src: &[u8], stride: usize) -> bool {
    is_flat_source_16_scalar(src, stride)
}

/// Scalar implementation of is_flat_source_16.
#[inline]
pub fn is_flat_source_16_scalar(src: &[u8], stride: usize) -> bool {
    let v = src[0];
    for y in 0..16 {
        let row = y * stride;
        for x in 0..16 {
            if src[row + x] != v {
                return false;
            }
        }
    }
    true
}

/// SSE2 implementation: broadcast first pixel, compare 16 bytes per row.
#[rite]
pub(crate) fn is_flat_source_16_sse2(_token: X64V3Token, src: &[u8], stride: usize) -> bool {
    // Broadcast first pixel value to all 16 bytes
    let v = _mm_set1_epi8(src[0] as i8);

    for y in 0..16 {
        let row_start = y * stride;
        // Load 16 bytes from this row
        let row_arr = <&[u8; 16]>::try_from(&src[row_start..row_start + 16]).unwrap();
        let row_bytes = simd_mem::_mm_loadu_si128(row_arr);
        // Compare for equality: 0xFF where equal, 0x00 where different
        let cmp = _mm_cmpeq_epi8(row_bytes, v);
        // Extract comparison mask: 0xFFFF if all equal
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0xFFFF {
            return false;
        }
    }
    true
}

/// Check if quantized AC coefficients indicate a flat block.
///
/// Returns true if the number of non-zero AC coefficients is below threshold.
/// Used to detect flat content that should prefer DC mode.
///
/// # Arguments
/// * `levels` - Quantized coefficient levels (16 coeffs per block)
/// * `num_blocks` - Number of 4x4 blocks to check
/// * `thresh` - Maximum allowed non-zero AC coefficients
///
/// Check if coefficients are "flat" (few non-zero AC coefficients).
/// Returns true if total non-zero AC count <= thresh.
#[inline]
pub fn is_flat_coeffs(levels: &[i16], num_blocks: usize, thresh: i32) -> bool {
    incant!(
        is_flat_coeffs_dispatch(levels, num_blocks, thresh),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn is_flat_coeffs_dispatch_v3(
    _token: X64V3Token,
    levels: &[i16],
    num_blocks: usize,
    thresh: i32,
) -> bool {
    is_flat_coeffs_sse2(_token, levels, num_blocks, thresh)
}

#[cfg(target_arch = "aarch64")]
fn is_flat_coeffs_dispatch_neon(
    token: NeonToken,
    levels: &[i16],
    num_blocks: usize,
    thresh: i32,
) -> bool {
    crate::common::simd_neon::is_flat_coeffs_neon(token, levels, num_blocks, thresh)
}

#[cfg(target_arch = "wasm32")]
fn is_flat_coeffs_dispatch_wasm128(
    token: Wasm128Token,
    levels: &[i16],
    num_blocks: usize,
    thresh: i32,
) -> bool {
    crate::common::simd_wasm::is_flat_coeffs_wasm(token, levels, num_blocks, thresh)
}

fn is_flat_coeffs_dispatch_scalar(
    _token: ScalarToken,
    levels: &[i16],
    num_blocks: usize,
    thresh: i32,
) -> bool {
    is_flat_coeffs_scalar(levels, num_blocks, thresh)
}

/// SSE2 implementation using archmage
#[rite]
pub(crate) fn is_flat_coeffs_sse2(
    _token: X64V3Token,
    levels: &[i16],
    num_blocks: usize,
    thresh: i32,
) -> bool {
    let zero = _mm_setzero_si128();
    let mut total_nz = 0i32;

    for block in 0..num_blocks {
        let base = block * 16;

        // Load 16 i16 values
        let v = simd_mem::_mm_loadu_si128(<&[i16; 8]>::try_from(&levels[base..base + 8]).unwrap());
        let v2 =
            simd_mem::_mm_loadu_si128(<&[i16; 8]>::try_from(&levels[base + 8..base + 16]).unwrap());

        // Compare to zero - result is 0xFFFF for zero, 0 for non-zero
        let eq0 = _mm_cmpeq_epi16(v, zero);
        let eq8 = _mm_cmpeq_epi16(v2, zero);

        // Pack comparison results to bytes (one byte per i16)
        let packed = _mm_packs_epi16(eq0, eq8);

        // Get mask: bit is 1 if value was zero
        let mask = _mm_movemask_epi8(packed) as u32;

        // Count non-zeros (invert mask, then popcnt)
        // Mask out DC (position 0)
        let nz_mask = (!mask) & 0xFFFE; // Clear bit 0 (DC)
        total_nz += nz_mask.count_ones() as i32;

        // Early exit
        if total_nz > thresh {
            return false;
        }
    }

    true
}

/// Scalar implementation
fn is_flat_coeffs_scalar(levels: &[i16], num_blocks: usize, thresh: i32) -> bool {
    let mut score = 0i32;
    for block in 0..num_blocks {
        for i in 1..16 {
            if levels[block * 16 + i] != 0 {
                score += 1;
                if score > thresh {
                    return false;
                }
            }
        }
    }
    true
}

// Platform-specific is_flat_coeffs removed — replaced by unified incant! dispatch above

/// Flatness threshold for I16 mode (FLATNESS_LIMIT_I16 in libwebp)
/// libwebp uses 0, which means "always check for flatness" in I16 mode
pub const FLATNESS_LIMIT_I16: i32 = 0;

/// Flatness threshold for I4 mode (FLATNESS_LIMIT_I4 in libwebp)
/// libwebp uses 3 (not 2)
pub const FLATNESS_LIMIT_I4: i32 = 3;

/// Flatness threshold for UV mode (FLATNESS_LIMIT_UV in libwebp)
pub const FLATNESS_LIMIT_UV: i32 = 2;

/// Flatness penalty added to rate when UV coefficients are flat (libwebp)
/// This discourages selection of non-DC modes when content is flat.
pub const FLATNESS_PENALTY: u32 = 140;

/// wasm SIMD128 kernels vs the scalar reference on random inputs.
#[cfg(all(
    test,
    any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "x86_64"
    )
))]
mod wasm_parity {
    use super::*;
    // The same randomized domain runs against the x86 tier too: an input on
    // which x86 also disagrees with scalar is outside the production domain.
    #[cfg(target_arch = "wasm32")]
    fn tok() -> Wasm128Token {
        Wasm128Token::summon().expect("+simd128")
    }
    #[cfg(target_arch = "x86_64")]
    fn tok() -> X64V3Token {
        X64V3Token::summon().expect("AVX2")
    }
    macro_rules! simd {
        ($f:ident) => {
            paste::paste! {{
                #[cfg(target_arch = "wasm32")]
                let f = [<$f _wasm128>];
                #[cfg(target_arch = "x86_64")]
                let f = [<$f _v3>];
                f
            }}
        };
    }
    use alloc::vec::Vec;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn distortion_kernels_match_scalar() {
        let t = tok();
        let mut s = 0x0bad_cafe_dead_beefu64;
        for case in 0..5_000 {
            let stride = 16 + (rng(&mut s) % 24) as usize;
            let spread = [4u64, 32, 256][case % 3];
            let base = (rng(&mut s) % 256) as i64;
            let px = |s: &mut u64| {
                (base + (rng(s) % spread) as i64 - spread as i64 / 2).clamp(0, 255) as u8
            };
            let a: Vec<u8> = (0..stride * 16).map(|_| px(&mut s)).collect();
            let b: Vec<u8> = (0..stride * 16).map(|_| px(&mut s)).collect();
            // The weight tables the encoder actually passes.
            let w: [u16; 16] = [
                crate::encoder::tables::VP8_WEIGHT_Y,
                crate::encoder::psy::PSY_WEIGHT_Y,
                crate::encoder::psy::PSY_WEIGHT_UV,
            ][(rng(&mut s) % 3) as usize];
            assert_eq!(
                simd!(tdisto_4x4_dispatch)(t, &a, &b, stride, &w),
                tdisto_4x4_dispatch_scalar(ScalarToken, &a, &b, stride, &w),
                "tdisto_4x4 case {case}"
            );
            assert_eq!(
                simd!(tdisto_8x8_dispatch)(t, &a, &b, stride, &w),
                tdisto_8x8_dispatch_scalar(ScalarToken, &a, &b, stride, &w),
                "tdisto_8x8 case {case}"
            );
            assert_eq!(
                simd!(tdisto_16x16_dispatch)(t, &a, &b, stride, &w),
                tdisto_16x16_dispatch_scalar(ScalarToken, &a, &b, stride, &w),
                "tdisto_16x16 case {case}"
            );
            let b_stride = 17 + (rng(&mut s) % 16) as usize;
            let b2: Vec<u8> = (0..b_stride * 16).map(|_| px(&mut s)).collect();
            assert_eq!(
                simd!(tdisto_16x16_strided_dispatch)(t, &a, stride, &b2, b_stride, &w),
                tdisto_16x16_strided_dispatch_scalar(ScalarToken, &a, stride, &b2, b_stride, &w),
                "tdisto_16x16_strided case {case}"
            );
            assert_eq!(
                simd!(tdisto_8x8_strided_dispatch)(t, &a, stride, &b2, b_stride, &w),
                tdisto_8x8_strided_dispatch_scalar(ScalarToken, &a, stride, &b2, b_stride, &w),
                "tdisto_8x8_strided case {case}"
            );
            assert_eq!(
                simd!(is_flat_source_16_impl)(t, &a, stride),
                is_flat_source_16_impl_scalar(ScalarToken, &a, stride),
                "is_flat_source_16 case {case}"
            );
            let nb = 1 + (rng(&mut s) % 16) as usize;
            let density = rng(&mut s) % 8;
            let levels: Vec<i16> = (0..nb * 16)
                .map(|_| {
                    if rng(&mut s) % 8 < density {
                        (rng(&mut s) % 9) as i16 - 4
                    } else {
                        0
                    }
                })
                .collect();
            let thresh = (rng(&mut s) % 40) as i32;
            assert_eq!(
                simd!(is_flat_coeffs_dispatch)(t, &levels, nb, thresh),
                is_flat_coeffs_dispatch_scalar(ScalarToken, &levels, nb, thresh),
                "is_flat_coeffs case {case} nb {nb} thresh {thresh}"
            );
        }
    }
}
