//! Image transforms for VP8L encoding.
//!
//! Transforms are applied to decorrelate image data before entropy coding.

#![allow(clippy::too_many_arguments)]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use archmage::prelude::*;

use super::encode::{MAX_TRANSFORM_BITS, optimize_sampling};

#[cfg(target_arch = "aarch64")]
use archmage::intrinsics::aarch64 as simd_mem;
#[cfg(target_arch = "wasm32")]
use archmage::intrinsics::wasm32 as simd_mem;
#[cfg(target_arch = "x86")]
use archmage::intrinsics::x86 as simd_mem;
#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

use super::types::{argb_alpha, argb_blue, argb_green, argb_red, make_argb, subsample_size};
use enough::Stop;

/// Rows between `stop` polls in row-wise O(pixels) transform passes.
const TRANSFORM_STOP_CHECK_ROWS: usize = 64;
/// Pixels between `stop` polls in flat per-pixel transform loops.
const TRANSFORM_STOP_CHECK_PIXELS: usize = 1 << 15;

/// Transform type identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformType {
    Predictor = 0,
    CrossColor = 1,
    SubtractGreen = 2,
    ColorIndexing = 3,
}

/// Predictor modes (14 total, per VP8L spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PredictorMode {
    Black = 0,                 // 0xff000000
    Left = 1,                  // L
    Top = 2,                   // T
    TopRight = 3,              // TR
    TopLeft = 4,               // TL
    AvgAvgLtrT = 5,            // Avg(Avg(L,TR), T)
    AvgLTl = 6,                // Avg(L, TL)
    AvgLT = 7,                 // Avg(L, T)
    AvgTlT = 8,                // Avg(TL, T)
    AvgTTr = 9,                // Avg(T, TR)
    AvgAvgLTlAvgTTr = 10,      // Avg(Avg(L,TL), Avg(T,TR))
    Select = 11,               // Select(L, T, TL)
    ClampAddSubtractFull = 12, // Clamp(L + T - TL)
    ClampAddSubtractHalf = 13, // Clamp(Avg(L,T) + (Avg(L,T)-TL)/2)
}

impl PredictorMode {
    /// Get all predictor modes.
    pub const fn all() -> [PredictorMode; 14] {
        [
            PredictorMode::Black,
            PredictorMode::Left,
            PredictorMode::Top,
            PredictorMode::TopRight,
            PredictorMode::TopLeft,
            PredictorMode::AvgAvgLtrT,
            PredictorMode::AvgLTl,
            PredictorMode::AvgLT,
            PredictorMode::AvgTlT,
            PredictorMode::AvgTTr,
            PredictorMode::AvgAvgLTlAvgTTr,
            PredictorMode::Select,
            PredictorMode::ClampAddSubtractFull,
            PredictorMode::ClampAddSubtractHalf,
        ]
    }

    /// Convert from u8 mode value.
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => PredictorMode::Black,
            1 => PredictorMode::Left,
            2 => PredictorMode::Top,
            3 => PredictorMode::TopRight,
            4 => PredictorMode::TopLeft,
            5 => PredictorMode::AvgAvgLtrT,
            6 => PredictorMode::AvgLTl,
            7 => PredictorMode::AvgLT,
            8 => PredictorMode::AvgTlT,
            9 => PredictorMode::AvgTTr,
            10 => PredictorMode::AvgAvgLTlAvgTTr,
            11 => PredictorMode::Select,
            12 => PredictorMode::ClampAddSubtractFull,
            _ => PredictorMode::ClampAddSubtractHalf,
        }
    }
}

/// Apply subtract green transform in place.
/// R -= G, B -= G
///
/// On x86/x86_64 with SIMD, processes 4 pixels at a time with SSE2,
/// matching libwebp's SubtractGreenFromBlueAndRed_SSE2.
pub fn apply_subtract_green(pixels: &mut [u32]) {
    incant!(
        apply_subtract_green_impl(pixels),
        [v4, v1, neon, wasm128_relaxed, wasm128, scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn apply_subtract_green_impl_v4(token: X64V4Token, pixels: &mut [u32]) {
    let shuf128 = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    let shuf = _mm512_broadcast_i32x4(shuf128);
    let (chunks, rem) = pixels.as_chunks_mut::<16>();
    for chunk in chunks {
        let inp = simd_mem::_mm512_loadu_si512(&*chunk);
        let g = _mm512_shuffle_epi8(inp, shuf);
        simd_mem::_mm512_storeu_si512(chunk, _mm512_sub_epi8(inp, g));
    }
    if !rem.is_empty() {
        apply_subtract_green_sse2(token.v1(), rem);
    }
}

/// Scalar fallback for subtract green.
fn apply_subtract_green_impl_scalar(_token: ScalarToken, pixels: &mut [u32]) {
    for pixel in pixels.iter_mut() {
        let a = argb_alpha(*pixel);
        let r = argb_red(*pixel);
        let g = argb_green(*pixel);
        let b = argb_blue(*pixel);

        let new_r = r.wrapping_sub(g);
        let new_b = b.wrapping_sub(g);

        *pixel = make_argb(a, new_r, g, new_b);
    }
}

/// Entry point for SSE2 subtract green.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn apply_subtract_green_impl_v1(_token: X64V1Token, pixels: &mut [u32]) {
    apply_subtract_green_sse2(_token, pixels);
}

/// NEON subtract green using single-instruction `vqtbl1q_u8` green broadcast.
#[cfg(target_arch = "aarch64")]
#[arcane]
fn apply_subtract_green_impl_neon(_token: NeonToken, pixels: &mut [u32]) {
    let idx = simd_mem::vld1q_u8(&[
        1u8, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ]);
    let simd_len = pixels.len() & !3;
    let mut i = 0;
    while i < simd_len {
        let chunk = pixels[i..].first_chunk_mut::<4>().unwrap();
        let inp = vreinterpretq_u8_u32(simd_mem::vld1q_u32(&*chunk));
        let mask = vqtbl1q_u8(inp, idx);
        let out = vsubq_u8(inp, mask);
        simd_mem::vst1q_u32(chunk, vreinterpretq_u32_u8(out));
        i += 4;
    }
    for pixel in &mut pixels[simd_len..] {
        let a = argb_alpha(*pixel);
        let r = argb_red(*pixel);
        let g = argb_green(*pixel);
        let b = argb_blue(*pixel);
        *pixel = make_argb(a, r.wrapping_sub(g), g, b.wrapping_sub(g));
    }
}

/// WASM128 subtract green using single-instruction `u8x16_swizzle`.
#[cfg(target_arch = "wasm32")]
#[arcane]
fn apply_subtract_green_impl_wasm128(_token: Wasm128Token, pixels: &mut [u32]) {
    let idx = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (chunks, tail) = pixels.as_chunks_mut::<4>();
    for chunk in chunks {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let inp = simd_mem::v128_load(bytes);
        let mask = u8x16_swizzle(inp, idx);
        simd_mem::v128_store(bytes, i8x16_sub(inp, mask));
    }
    for pixel in tail {
        let a = argb_alpha(*pixel);
        let r = argb_red(*pixel);
        let g = argb_green(*pixel);
        let b = argb_blue(*pixel);
        *pixel = make_argb(a, r.wrapping_sub(g), g, b.wrapping_sub(g));
    }
}

/// WASM128 relaxed-SIMD subtract green using `i8x16_relaxed_swizzle`
/// (bit-exact across x86 `pshufb` and ARM64 `tbl` because zero lanes use `0xFF`).
#[cfg(target_arch = "wasm32")]
#[arcane]
fn apply_subtract_green_impl_wasm128_relaxed(_token: Wasm128RelaxedToken, pixels: &mut [u32]) {
    let idx = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (chunks, tail) = pixels.as_chunks_mut::<4>();
    for chunk in chunks {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let inp = simd_mem::v128_load(bytes);
        let mask = i8x16_relaxed_swizzle(inp, idx);
        simd_mem::v128_store(bytes, i8x16_sub(inp, mask));
    }
    for pixel in tail {
        let a = argb_alpha(*pixel);
        let r = argb_red(*pixel);
        let g = argb_green(*pixel);
        let b = argb_blue(*pixel);
        *pixel = make_argb(a, r.wrapping_sub(g), g, b.wrapping_sub(g));
    }
}

/// SSE2 subtract green matching libwebp's SubtractGreenFromBlueAndRed_SSE2.
///
/// For each pixel (ARGB packed as u32):
///   R -= G (wrapping), B -= G (wrapping), A and G unchanged.
/// Processes 4 pixels per SSE2 iteration.
#[cfg(target_arch = "x86_64")]
#[rite]
fn apply_subtract_green_sse2(_token: X64V1Token, pixels: &mut [u32]) {
    let len = pixels.len();
    let simd_len = len & !3; // Round down to multiple of 4

    let mut i = 0;
    while i < simd_len {
        // Load 4 pixels: [a0 r0 g0 b0 | a1 r1 g1 b1 | a2 r2 g2 b2 | a3 r3 g3 b3]
        let chunk = pixels[i..].first_chunk_mut::<4>().unwrap();
        let inp = simd_mem::_mm_loadu_si128(&*chunk);

        // Shift right 8 bits as 16-bit elements: each u16 pair becomes [0 a | 0 g]
        let ag = _mm_srli_epi16(inp, 8);

        // Shuffle to replicate green into both positions of each pixel:
        // Low 64 bits: shufflelo with pattern (2,2,0,0) -> [0 g0 | 0 g0 | 0 g1 | 0 g1]
        let b = _mm_shufflelo_epi16(ag, 0xA0); // _MM_SHUFFLE(2,2,0,0) = 0b10_10_00_00 = 0xA0
        // High 64 bits: shufflehi with same pattern
        let c = _mm_shufflehi_epi16(b, 0xA0); // [0 g0 | 0 g0 | 0 g1 | 0 g1 | 0 g2 | 0 g2 | 0 g3 | 0 g3]

        // Subtract as bytes (wrapping): R -= G, B -= G. A -= 0, G -= G = 0 wait...
        // Actually: the green bytes in the subtrahend are at the same positions as green
        // in the original, so G -= G = 0. But we want G unchanged!
        // In libwebp, the output has G in the green position. Let me re-check...
        //
        // libwebp: `out = _mm_sub_epi8(in, C)` where C has green spread to all channel positions.
        // But C is [0 g 0 g] for each pixel, so:
        //   A byte: a - 0 = a (unchanged)
        //   R byte: r - g = new_r
        //   G byte: g - 0 = g (unchanged) -- wait, position!
        //
        // Layout per pixel (big-endian in u32): a(31:24) r(23:16) g(15:8) b(7:0)
        // In memory (little-endian): b(7:0) g(15:8) r(23:16) a(31:24)
        //
        // After srli_epi16 by 8: each pair of bytes shifts right by 8 as u16:
        //   Memory layout per pixel: [b g r a] -> shifts each u16 right by 8
        //   u16_lo = (g << 8 | b) >> 8 = g (as byte in low position)
        //   u16_hi = (a << 8 | r) >> 8 = a (as byte in low position)
        //   So result per pixel in memory: [g 0 a 0]
        //
        // After shuffle (replicate position 0 and 2 of each 64-bit half):
        //   Position 0 = g, position 2 = g (from first pixel in low 64 bits)
        //   So C per pixel in memory: [g 0 g 0]
        //
        // Subtract: [b g r a] - [g 0 g 0] = [b-g, g-0, r-g, a-0] = [b-g, g, r-g, a]
        //
        // That's exactly what we want! G stays as g (unchanged), R and B get green subtracted.

        let out = _mm_sub_epi8(inp, c);
        simd_mem::_mm_storeu_si128(chunk, out);
        i += 4;
    }

    // Handle remaining pixels with scalar
    while i < len {
        let pixel = pixels[i];
        let a = argb_alpha(pixel);
        let r = argb_red(pixel);
        let g = argb_green(pixel);
        let b = argb_blue(pixel);
        let new_r = r.wrapping_sub(g);
        let new_b = b.wrapping_sub(g);
        pixels[i] = make_argb(a, new_r, g, new_b);
        i += 1;
    }
}

/// Predict a pixel using the given mode and neighbors.
/// Must match the decoder's predictor functions exactly for lossless round-tripping.
#[inline(always)]
fn predict(mode: PredictorMode, left: u32, top: u32, top_left: u32, top_right: u32) -> u32 {
    match mode {
        PredictorMode::Black => 0xff000000,
        PredictorMode::Left => left,
        PredictorMode::Top => top,
        PredictorMode::TopRight => top_right,
        PredictorMode::TopLeft => top_left,
        PredictorMode::AvgAvgLtrT => average2(average2(left, top_right), top),
        PredictorMode::AvgLTl => average2(left, top_left),
        PredictorMode::AvgLT => average2(left, top),
        PredictorMode::AvgTlT => average2(top_left, top),
        PredictorMode::AvgTTr => average2(top, top_right),
        PredictorMode::AvgAvgLTlAvgTTr => {
            average2(average2(left, top_left), average2(top, top_right))
        }
        PredictorMode::Select => select(left, top, top_left),
        PredictorMode::ClampAddSubtractFull => clamp_add_subtract_full(left, top, top_left),
        PredictorMode::ClampAddSubtractHalf => clamp_add_subtract_half(left, top, top_left),
    }
}

/// Average two pixels component-wise (floor `(a + b) / 2` per byte, SWAR).
#[inline(always)]
fn average2(a: u32, b: u32) -> u32 {
    (a & b) + (((a ^ b) & 0xfefe_fefe) >> 1)
}

/// Select predictor: choose left or top based on gradient.
/// Matches decoder's tie-breaking: when distances are equal, returns top.
#[inline]
fn select(left: u32, top: u32, top_left: u32) -> u32 {
    // predict_left = |T - TL|: distance from prediction (L+T-TL) to L
    let pa = (argb_alpha(top) as i16 - argb_alpha(top_left) as i16).unsigned_abs();
    let pr = (argb_red(top) as i16 - argb_red(top_left) as i16).unsigned_abs();
    let pg = (argb_green(top) as i16 - argb_green(top_left) as i16).unsigned_abs();
    let pb = (argb_blue(top) as i16 - argb_blue(top_left) as i16).unsigned_abs();
    let predict_left = pa + pr + pg + pb;

    // predict_top = |L - TL|: distance from prediction (L+T-TL) to T
    let pa = (argb_alpha(left) as i16 - argb_alpha(top_left) as i16).unsigned_abs();
    let pr = (argb_red(left) as i16 - argb_red(top_left) as i16).unsigned_abs();
    let pg = (argb_green(left) as i16 - argb_green(top_left) as i16).unsigned_abs();
    let pb = (argb_blue(left) as i16 - argb_blue(top_left) as i16).unsigned_abs();
    let predict_top = pa + pr + pg + pb;

    // If prediction is closer to left, choose left; otherwise choose top.
    // On ties (predict_left == predict_top), choose top (matching decoder).
    if predict_left < predict_top {
        left
    } else {
        top
    }
}

/// Clamp a value to [0, 255].
#[inline]
fn clamp(val: i16) -> u8 {
    val.clamp(0, 255) as u8
}

/// ClampAddSubtractFull: left + top - top_left, clamped.
#[inline]
fn clamp_add_subtract_full(left: u32, top: u32, top_left: u32) -> u32 {
    let a = clamp(argb_alpha(left) as i16 + argb_alpha(top) as i16 - argb_alpha(top_left) as i16);
    let r = clamp(argb_red(left) as i16 + argb_red(top) as i16 - argb_red(top_left) as i16);
    let g = clamp(argb_green(left) as i16 + argb_green(top) as i16 - argb_green(top_left) as i16);
    let b = clamp(argb_blue(left) as i16 + argb_blue(top) as i16 - argb_blue(top_left) as i16);
    make_argb(a, r, g, b)
}

/// ClampAddSubtractHalf: clamp(avg + (avg - top_left) / 2) per component,
/// where avg = (left + top) / 2.
#[inline]
fn clamp_add_subtract_half(left: u32, top: u32, top_left: u32) -> u32 {
    let avg_a = (argb_alpha(left) as i16 + argb_alpha(top) as i16) / 2;
    let avg_r = (argb_red(left) as i16 + argb_red(top) as i16) / 2;
    let avg_g = (argb_green(left) as i16 + argb_green(top) as i16) / 2;
    let avg_b = (argb_blue(left) as i16 + argb_blue(top) as i16) / 2;
    let a = (avg_a + (avg_a - argb_alpha(top_left) as i16) / 2).clamp(0, 255) as u8;
    let r = (avg_r + (avg_r - argb_red(top_left) as i16) / 2).clamp(0, 255) as u8;
    let g = (avg_g + (avg_g - argb_green(top_left) as i16) / 2).clamp(0, 255) as u8;
    let b = (avg_b + (avg_b - argb_blue(top_left) as i16) / 2).clamp(0, 255) as u8;
    make_argb(a, r, g, b)
}

/// Compute residual (pixel - prediction) with per-byte wrapping (SWAR).
#[inline(always)]
fn residual(pixel: u32, pred: u32) -> u32 {
    let lo = (pixel & 0x00ff_00ff)
        .wrapping_add(0x0100_0100)
        .wrapping_sub(pred & 0x00ff_00ff)
        & 0x00ff_00ff;
    let hi = ((pixel >> 8) & 0x00ff_00ff)
        .wrapping_add(0x0100_0100)
        .wrapping_sub((pred >> 8) & 0x00ff_00ff)
        & 0x00ff_00ff;
    lo | (hi << 8)
}

/// Scalar interior predictor-sub for one row slice (`mode` hoisted outside loop).
#[inline]
fn predict_sub_row_scalar(
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    let n = out.len();
    let cur = &cur[..n];
    let left = &left[..n];
    let top = &top[..n];
    let top_left = &top_left[..n];
    let top_right = &top_right[..n];
    match mode {
        PredictorMode::Black => {
            for i in 0..n {
                out[i] = residual(cur[i], 0xff00_0000);
            }
        }
        PredictorMode::Left => {
            for i in 0..n {
                out[i] = residual(cur[i], left[i]);
            }
        }
        PredictorMode::Top => {
            for i in 0..n {
                out[i] = residual(cur[i], top[i]);
            }
        }
        PredictorMode::TopRight => {
            for i in 0..n {
                out[i] = residual(cur[i], top_right[i]);
            }
        }
        PredictorMode::TopLeft => {
            for i in 0..n {
                out[i] = residual(cur[i], top_left[i]);
            }
        }
        PredictorMode::AvgAvgLtrT => {
            for i in 0..n {
                out[i] = residual(cur[i], average2(average2(left[i], top_right[i]), top[i]));
            }
        }
        PredictorMode::AvgLTl => {
            for i in 0..n {
                out[i] = residual(cur[i], average2(left[i], top_left[i]));
            }
        }
        PredictorMode::AvgLT => {
            for i in 0..n {
                out[i] = residual(cur[i], average2(left[i], top[i]));
            }
        }
        PredictorMode::AvgTlT => {
            for i in 0..n {
                out[i] = residual(cur[i], average2(top_left[i], top[i]));
            }
        }
        PredictorMode::AvgTTr => {
            for i in 0..n {
                out[i] = residual(cur[i], average2(top[i], top_right[i]));
            }
        }
        PredictorMode::AvgAvgLTlAvgTTr => {
            for i in 0..n {
                out[i] = residual(
                    cur[i],
                    average2(
                        average2(left[i], top_left[i]),
                        average2(top[i], top_right[i]),
                    ),
                );
            }
        }
        PredictorMode::Select => {
            for i in 0..n {
                out[i] = residual(cur[i], select(left[i], top[i], top_left[i]));
            }
        }
        PredictorMode::ClampAddSubtractFull => {
            for i in 0..n {
                out[i] = residual(
                    cur[i],
                    clamp_add_subtract_full(left[i], top[i], top_left[i]),
                );
            }
        }
        PredictorMode::ClampAddSubtractHalf => {
            for i in 0..n {
                out[i] = residual(
                    cur[i],
                    clamp_add_subtract_half(left[i], top[i], top_left[i]),
                );
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn avg2_v4(_token: X64V4Token, a: __m512i, b: __m512i, ones: __m512i) -> __m512i {
    _mm512_sub_epi8(
        _mm512_avg_epu8(a, b),
        _mm512_and_si512(_mm512_xor_si512(a, b), ones),
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn predict_sub_row_v4(
    token: X64V4Token,
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    let n = out.len();
    let simd_n = n & !15;
    let mut i = 0usize;
    let ones = _mm512_set1_epi8(1);

    macro_rules! ld16 {
        ($s:expr) => {
            simd_mem::_mm512_loadu_si512($s[i..].first_chunk::<16>().unwrap())
        };
    }
    macro_rules! loop16 {
        ($pred:expr) => {
            while i < simd_n {
                let c = ld16!(cur);
                let pred = $pred;
                simd_mem::_mm512_storeu_si512(
                    out[i..].first_chunk_mut::<16>().unwrap(),
                    _mm512_sub_epi8(c, pred),
                );
                i += 16;
            }
        };
    }

    match mode {
        PredictorMode::Black => {
            let black = _mm512_set1_epi32(0xff00_0000u32 as i32);
            loop16!(black);
        }
        PredictorMode::Left => loop16!(ld16!(left)),
        PredictorMode::Top => loop16!(ld16!(top)),
        PredictorMode::TopRight => loop16!(ld16!(top_right)),
        PredictorMode::TopLeft => loop16!(ld16!(top_left)),
        PredictorMode::AvgAvgLtrT => {
            loop16!(avg2_v4(
                token,
                avg2_v4(token, ld16!(left), ld16!(top_right), ones),
                ld16!(top),
                ones
            ));
        }
        PredictorMode::AvgLTl => loop16!(avg2_v4(token, ld16!(left), ld16!(top_left), ones)),
        PredictorMode::AvgLT => loop16!(avg2_v4(token, ld16!(left), ld16!(top), ones)),
        PredictorMode::AvgTlT => loop16!(avg2_v4(token, ld16!(top_left), ld16!(top), ones)),
        PredictorMode::AvgTTr => loop16!(avg2_v4(token, ld16!(top), ld16!(top_right), ones)),
        PredictorMode::AvgAvgLTlAvgTTr => {
            loop16!(avg2_v4(
                token,
                avg2_v4(token, ld16!(left), ld16!(top_left), ones),
                avg2_v4(token, ld16!(top), ld16!(top_right), ones),
                ones
            ));
        }
        PredictorMode::Select => {
            let ones16 = _mm512_set1_epi16(1);
            loop16!({
                let (l, t, tl) = (ld16!(left), ld16!(top), ld16!(top_left));
                let abs_t_tl = _mm512_or_si512(_mm512_subs_epu8(t, tl), _mm512_subs_epu8(tl, t));
                let abs_l_tl = _mm512_or_si512(_mm512_subs_epu8(l, tl), _mm512_subs_epu8(tl, l));
                let p_left = _mm512_madd_epi16(_mm512_maddubs_epi16(abs_t_tl, ones), ones16);
                let p_top = _mm512_madd_epi16(_mm512_maddubs_epi16(abs_l_tl, ones), ones16);
                _mm512_mask_mov_epi32(t, _mm512_cmpgt_epi32_mask(p_top, p_left), l)
            });
        }
        PredictorMode::ClampAddSubtractFull => {
            let zero = _mm512_setzero_si512();
            loop16!({
                let (l, t, tl) = (ld16!(left), ld16!(top), ld16!(top_left));
                let lo = _mm512_sub_epi16(
                    _mm512_add_epi16(_mm512_unpacklo_epi8(l, zero), _mm512_unpacklo_epi8(t, zero)),
                    _mm512_unpacklo_epi8(tl, zero),
                );
                let hi = _mm512_sub_epi16(
                    _mm512_add_epi16(_mm512_unpackhi_epi8(l, zero), _mm512_unpackhi_epi8(t, zero)),
                    _mm512_unpackhi_epi8(tl, zero),
                );
                _mm512_packus_epi16(lo, hi)
            });
        }
        PredictorMode::ClampAddSubtractHalf => {
            let zero = _mm512_setzero_si512();
            loop16!({
                let (l, t, tl) = (ld16!(left), ld16!(top), ld16!(top_left));
                let avg = avg2_v4(token, l, t, ones);
                let (avg_lo, avg_hi) = (
                    _mm512_unpacklo_epi8(avg, zero),
                    _mm512_unpackhi_epi8(avg, zero),
                );
                let d_lo = _mm512_sub_epi16(avg_lo, _mm512_unpacklo_epi8(tl, zero));
                let d_hi = _mm512_sub_epi16(avg_hi, _mm512_unpackhi_epi8(tl, zero));
                let half_lo =
                    _mm512_srai_epi16::<1>(_mm512_add_epi16(d_lo, _mm512_srli_epi16::<15>(d_lo)));
                let half_hi =
                    _mm512_srai_epi16::<1>(_mm512_add_epi16(d_hi, _mm512_srli_epi16::<15>(d_hi)));
                _mm512_packus_epi16(
                    _mm512_add_epi16(avg_lo, half_lo),
                    _mm512_add_epi16(avg_hi, half_hi),
                )
            });
        }
    }

    if i < n {
        predict_sub_row_v3(
            token.v3(),
            mode,
            &cur[i..n],
            &left[i..n],
            &top[i..n],
            &top_left[i..n],
            &top_right[i..n],
            &mut out[i..n],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[rite]
fn avg2_v3(_token: X64V3Token, a: __m256i, b: __m256i) -> __m256i {
    let fe = _mm256_set1_epi8(0xfeu8 as i8);
    let xor_half = _mm256_srli_epi16(_mm256_and_si256(_mm256_xor_si256(a, b), fe), 1);
    _mm256_add_epi8(_mm256_and_si256(a, b), xor_half)
}

#[cfg(target_arch = "x86_64")]
#[rite]
fn predict_sub_row_v3(
    _token: X64V3Token,
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    let n = out.len();
    let simd_n = n & !7;
    let mut i = 0usize;

    macro_rules! ld8 {
        ($s:expr) => {
            simd_mem::_mm256_loadu_si256($s[i..].first_chunk::<8>().unwrap())
        };
    }
    macro_rules! loop8 {
        ($pred:expr) => {
            while i < simd_n {
                let c = ld8!(cur);
                let pred = $pred;
                simd_mem::_mm256_storeu_si256(
                    out[i..].first_chunk_mut::<8>().unwrap(),
                    _mm256_sub_epi8(c, pred),
                );
                i += 8;
            }
        };
    }

    match mode {
        PredictorMode::Black => {
            let black = _mm256_set1_epi32(0xff00_0000u32 as i32);
            loop8!(black);
        }
        PredictorMode::Left => loop8!(ld8!(left)),
        PredictorMode::Top => loop8!(ld8!(top)),
        PredictorMode::TopRight => loop8!(ld8!(top_right)),
        PredictorMode::TopLeft => loop8!(ld8!(top_left)),
        PredictorMode::AvgAvgLtrT => {
            loop8!(avg2_v3(
                _token,
                avg2_v3(_token, ld8!(left), ld8!(top_right)),
                ld8!(top)
            ));
        }
        PredictorMode::AvgLTl => loop8!(avg2_v3(_token, ld8!(left), ld8!(top_left))),
        PredictorMode::AvgLT => loop8!(avg2_v3(_token, ld8!(left), ld8!(top))),
        PredictorMode::AvgTlT => loop8!(avg2_v3(_token, ld8!(top_left), ld8!(top))),
        PredictorMode::AvgTTr => loop8!(avg2_v3(_token, ld8!(top), ld8!(top_right))),
        PredictorMode::AvgAvgLTlAvgTTr => {
            loop8!(avg2_v3(
                _token,
                avg2_v3(_token, ld8!(left), ld8!(top_left)),
                avg2_v3(_token, ld8!(top), ld8!(top_right))
            ));
        }
        PredictorMode::Select => {
            let ones8 = _mm256_set1_epi8(1);
            let ones16 = _mm256_set1_epi16(1);
            loop8!({
                let (l, t, tl) = (ld8!(left), ld8!(top), ld8!(top_left));
                let abs_t_tl = _mm256_or_si256(_mm256_subs_epu8(t, tl), _mm256_subs_epu8(tl, t));
                let abs_l_tl = _mm256_or_si256(_mm256_subs_epu8(l, tl), _mm256_subs_epu8(tl, l));
                let p_left = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_t_tl, ones8), ones16);
                let p_top = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_l_tl, ones8), ones16);
                _mm256_blendv_epi8(t, l, _mm256_cmpgt_epi32(p_top, p_left))
            });
        }
        PredictorMode::ClampAddSubtractFull => {
            let zero = _mm256_setzero_si256();
            loop8!({
                let (l, t, tl) = (ld8!(left), ld8!(top), ld8!(top_left));
                let lo = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_unpacklo_epi8(l, zero), _mm256_unpacklo_epi8(t, zero)),
                    _mm256_unpacklo_epi8(tl, zero),
                );
                let hi = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_unpackhi_epi8(l, zero), _mm256_unpackhi_epi8(t, zero)),
                    _mm256_unpackhi_epi8(tl, zero),
                );
                _mm256_packus_epi16(lo, hi)
            });
        }
        PredictorMode::ClampAddSubtractHalf => {
            let zero = _mm256_setzero_si256();
            loop8!({
                let (l, t, tl) = (ld8!(left), ld8!(top), ld8!(top_left));
                let avg = avg2_v3(_token, l, t);
                let (avg_lo, avg_hi) = (
                    _mm256_unpacklo_epi8(avg, zero),
                    _mm256_unpackhi_epi8(avg, zero),
                );
                let d_lo = _mm256_sub_epi16(avg_lo, _mm256_unpacklo_epi8(tl, zero));
                let d_hi = _mm256_sub_epi16(avg_hi, _mm256_unpackhi_epi8(tl, zero));
                // Truncating division toward zero: (d + (d < 0 ? 1 : 0)) >> 1.
                let half_lo =
                    _mm256_srai_epi16(_mm256_add_epi16(d_lo, _mm256_srli_epi16(d_lo, 15)), 1);
                let half_hi =
                    _mm256_srai_epi16(_mm256_add_epi16(d_hi, _mm256_srli_epi16(d_hi, 15)), 1);
                _mm256_packus_epi16(
                    _mm256_add_epi16(avg_lo, half_lo),
                    _mm256_add_epi16(avg_hi, half_hi),
                )
            });
        }
    }

    if i < n {
        predict_sub_row_scalar(
            mode,
            &cur[i..n],
            &left[i..n],
            &top[i..n],
            &top_left[i..n],
            &top_right[i..n],
            &mut out[i..n],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[rite]
fn predict_sub_row_neon(
    _token: NeonToken,
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    let n = out.len();
    let simd_n = n & !3;
    let mut i = 0usize;

    macro_rules! ld4 {
        ($s:expr) => {
            vreinterpretq_u8_u32(simd_mem::vld1q_u32($s[i..].first_chunk::<4>().unwrap()))
        };
    }
    macro_rules! loop4 {
        ($pred:expr) => {
            while i < simd_n {
                let c = ld4!(cur);
                let pred = $pred;
                simd_mem::vst1q_u32(
                    out[i..].first_chunk_mut::<4>().unwrap(),
                    vreinterpretq_u32_u8(vsubq_u8(c, pred)),
                );
                i += 4;
            }
        };
    }

    match mode {
        PredictorMode::Black => {
            let black = vreinterpretq_u8_u32(vdupq_n_u32(0xff00_0000));
            loop4!(black);
        }
        PredictorMode::Left => loop4!(ld4!(left)),
        PredictorMode::Top => loop4!(ld4!(top)),
        PredictorMode::TopRight => loop4!(ld4!(top_right)),
        PredictorMode::TopLeft => loop4!(ld4!(top_left)),
        PredictorMode::AvgAvgLtrT => {
            loop4!(vhaddq_u8(vhaddq_u8(ld4!(left), ld4!(top_right)), ld4!(top)))
        }
        PredictorMode::AvgLTl => loop4!(vhaddq_u8(ld4!(left), ld4!(top_left))),
        PredictorMode::AvgLT => loop4!(vhaddq_u8(ld4!(left), ld4!(top))),
        PredictorMode::AvgTlT => loop4!(vhaddq_u8(ld4!(top_left), ld4!(top))),
        PredictorMode::AvgTTr => loop4!(vhaddq_u8(ld4!(top), ld4!(top_right))),
        PredictorMode::AvgAvgLTlAvgTTr => {
            loop4!(vhaddq_u8(
                vhaddq_u8(ld4!(left), ld4!(top_left)),
                vhaddq_u8(ld4!(top), ld4!(top_right))
            ));
        }
        PredictorMode::Select => {
            loop4!({
                let (l, t, tl) = (ld4!(left), ld4!(top), ld4!(top_left));
                let p_left = vpaddlq_u16(vpaddlq_u8(vabdq_u8(t, tl)));
                let p_top = vpaddlq_u16(vpaddlq_u8(vabdq_u8(l, tl)));
                vbslq_u8(vreinterpretq_u8_u32(vcgtq_u32(p_top, p_left)), l, t)
            });
        }
        PredictorMode::ClampAddSubtractFull => {
            loop4!({
                let (l, t, tl) = (ld4!(left), ld4!(top), ld4!(top_left));
                let lo = vsubq_s16(
                    vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(l), vget_low_u8(t))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(tl))),
                );
                let hi = vsubq_s16(
                    vreinterpretq_s16_u16(vaddl_u8(vget_high_u8(l), vget_high_u8(t))),
                    vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(tl))),
                );
                vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi))
            });
        }
        PredictorMode::ClampAddSubtractHalf => {
            loop4!({
                let (l, t, tl) = (ld4!(left), ld4!(top), ld4!(top_left));
                let avg = vhaddq_u8(l, t);
                let avg_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(avg)));
                let avg_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(avg)));
                let d_lo = vsubq_s16(avg_lo, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(tl))));
                let d_hi = vsubq_s16(avg_hi, vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(tl))));
                let half_lo = vshrq_n_s16::<1>(vaddq_s16(
                    d_lo,
                    vreinterpretq_s16_u16(vshrq_n_u16::<15>(vreinterpretq_u16_s16(d_lo))),
                ));
                let half_hi = vshrq_n_s16::<1>(vaddq_s16(
                    d_hi,
                    vreinterpretq_s16_u16(vshrq_n_u16::<15>(vreinterpretq_u16_s16(d_hi))),
                ));
                vcombine_u8(
                    vqmovun_s16(vaddq_s16(avg_lo, half_lo)),
                    vqmovun_s16(vaddq_s16(avg_hi, half_hi)),
                )
            });
        }
    }

    if i < n {
        predict_sub_row_scalar(
            mode,
            &cur[i..n],
            &left[i..n],
            &top[i..n],
            &top_left[i..n],
            &top_right[i..n],
            &mut out[i..n],
        );
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn avg2_wasm(a: v128, b: v128) -> v128 {
    // Floor average: avgr(a, b) - ((a ^ b) & 1)
    let ones = u8x16_splat(1);
    i8x16_sub(u8x16_avgr(a, b), v128_and(v128_xor(a, b), ones))
}

#[cfg(target_arch = "wasm32")]
macro_rules! predict_sub_row_wasm_body {
    ($select_fn:ident, $mode:expr, $cur:expr, $left:expr, $top:expr, $top_left:expr, $top_right:expr, $out:expr) => {{
        let n = $out.len();
        let simd_n = n & !3;
        let mut i = 0usize;

        macro_rules! ld4 {
            ($s:expr) => {
                simd_mem::v128_load(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(
                    $s[i..].first_chunk::<4>().unwrap(),
                ))
            };
        }
        macro_rules! loop4 {
            ($pred:expr) => {
                while i < simd_n {
                    let c = ld4!($cur);
                    let pred = $pred;
                    simd_mem::v128_store(
                        bytemuck::cast_mut::<[u32; 4], [u8; 16]>(
                            $out[i..].first_chunk_mut::<4>().unwrap(),
                        ),
                        i8x16_sub(c, pred),
                    );
                    i += 4;
                }
            };
        }

        match $mode {
            PredictorMode::Black => {
                let black = u32x4_splat(0xff00_0000);
                loop4!(black);
            }
            PredictorMode::Left => loop4!(ld4!($left)),
            PredictorMode::Top => loop4!(ld4!($top)),
            PredictorMode::TopRight => loop4!(ld4!($top_right)),
            PredictorMode::TopLeft => loop4!(ld4!($top_left)),
            PredictorMode::AvgAvgLtrT => {
                loop4!(avg2_wasm(
                    avg2_wasm(ld4!($left), ld4!($top_right)),
                    ld4!($top)
                ));
            }
            PredictorMode::AvgLTl => loop4!(avg2_wasm(ld4!($left), ld4!($top_left))),
            PredictorMode::AvgLT => loop4!(avg2_wasm(ld4!($left), ld4!($top))),
            PredictorMode::AvgTlT => loop4!(avg2_wasm(ld4!($top_left), ld4!($top))),
            PredictorMode::AvgTTr => loop4!(avg2_wasm(ld4!($top), ld4!($top_right))),
            PredictorMode::AvgAvgLTlAvgTTr => {
                loop4!(avg2_wasm(
                    avg2_wasm(ld4!($left), ld4!($top_left)),
                    avg2_wasm(ld4!($top), ld4!($top_right))
                ));
            }
            PredictorMode::Select => {
                loop4!({
                    let (l, t, tl) = (ld4!($left), ld4!($top), ld4!($top_left));
                    let abs_t_tl = u8x16_sub(u8x16_max(t, tl), u8x16_min(t, tl));
                    let abs_l_tl = u8x16_sub(u8x16_max(l, tl), u8x16_min(l, tl));
                    let p_left = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(abs_t_tl));
                    let p_top = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(abs_l_tl));
                    $select_fn(l, t, u32x4_gt(p_top, p_left))
                });
            }
            PredictorMode::ClampAddSubtractFull => {
                loop4!({
                    let (l, t, tl) = (ld4!($left), ld4!($top), ld4!($top_left));
                    let lo = i16x8_sub(
                        i16x8_add(u16x8_extend_low_u8x16(l), u16x8_extend_low_u8x16(t)),
                        u16x8_extend_low_u8x16(tl),
                    );
                    let hi = i16x8_sub(
                        i16x8_add(u16x8_extend_high_u8x16(l), u16x8_extend_high_u8x16(t)),
                        u16x8_extend_high_u8x16(tl),
                    );
                    u8x16_narrow_i16x8(lo, hi)
                });
            }
            PredictorMode::ClampAddSubtractHalf => {
                loop4!({
                    let (l, t, tl) = (ld4!($left), ld4!($top), ld4!($top_left));
                    let avg = avg2_wasm(l, t);
                    let avg_lo = u16x8_extend_low_u8x16(avg);
                    let avg_hi = u16x8_extend_high_u8x16(avg);
                    let d_lo = i16x8_sub(avg_lo, u16x8_extend_low_u8x16(tl));
                    let d_hi = i16x8_sub(avg_hi, u16x8_extend_high_u8x16(tl));
                    let half_lo = i16x8_shr(i16x8_add(d_lo, u16x8_shr(d_lo, 15)), 1);
                    let half_hi = i16x8_shr(i16x8_add(d_hi, u16x8_shr(d_hi, 15)), 1);
                    u8x16_narrow_i16x8(i16x8_add(avg_lo, half_lo), i16x8_add(avg_hi, half_hi))
                });
            }
        }

        if i < n {
            predict_sub_row_scalar(
                $mode,
                &$cur[i..n],
                &$left[i..n],
                &$top[i..n],
                &$top_left[i..n],
                &$top_right[i..n],
                &mut $out[i..n],
            );
        }
    }};
}

#[cfg(target_arch = "wasm32")]
#[rite]
fn predict_sub_row_wasm128(
    _token: Wasm128Token,
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    predict_sub_row_wasm_body!(
        v128_bitselect,
        mode,
        cur,
        left,
        top,
        top_left,
        top_right,
        out
    );
}

#[cfg(target_arch = "wasm32")]
#[rite]
fn predict_sub_row_wasm128_relaxed(
    _token: Wasm128RelaxedToken,
    mode: PredictorMode,
    cur: &[u32],
    left: &[u32],
    top: &[u32],
    top_left: &[u32],
    top_right: &[u32],
    out: &mut [u32],
) {
    predict_sub_row_wasm_body!(
        i8x16_relaxed_laneselect,
        mode,
        cur,
        left,
        top,
        top_left,
        top_right,
        out
    );
}

macro_rules! predict_sub_tile_body {
    ($row_fn:ident($($prefix:expr),*), $pixels:expr, $width:expr, $x_start:expr, $y_start:expr, $x_end:expr, $y_end:expr, $out:expr) => {{
        let tile_w = $x_end - $x_start;
        let mut out_off = 0usize;
        let mut y = $y_start;

        if y == 0 && y < $y_end {
            if $x_start == 0 {
                $out[0] = residual($pixels[0], 0xff00_0000);
                for dx in 1..tile_w {
                    $out[dx] = residual($pixels[dx], $pixels[dx - 1]);
                }
            } else {
                for dx in 0..tile_w {
                    let x = $x_start + dx;
                    $out[dx] = residual($pixels[x], $pixels[x - 1]);
                }
            }
            out_off = tile_w;
            y = 1;
        }

        if $x_start == 0 {
            while y < $y_end {
                let row = y * $width;
                let upper = (y - 1) * $width;
                $out[out_off] = residual($pixels[row], $pixels[upper]);
                if tile_w > 1 {
                    let len = tile_w - 1;
                    $row_fn(
                        $($prefix,)*
                        &$pixels[row + 1..row + 1 + len],
                        &$pixels[row..row + len],
                        &$pixels[upper + 1..upper + 1 + len],
                        &$pixels[upper..upper + len],
                        &$pixels[upper + 2..upper + 2 + len],
                        &mut $out[out_off + 1..out_off + tile_w],
                    );
                }
                out_off += tile_w;
                y += 1;
            }
        } else {
            while y < $y_end {
                let row = y * $width + $x_start;
                let upper = (y - 1) * $width + $x_start;
                $row_fn(
                    $($prefix,)*
                    &$pixels[row..row + tile_w],
                    &$pixels[row - 1..row - 1 + tile_w],
                    &$pixels[upper..upper + tile_w],
                    &$pixels[upper - 1..upper - 1 + tile_w],
                    &$pixels[upper + 1..upper + 1 + tile_w],
                    &mut $out[out_off..out_off + tile_w],
                );
                out_off += tile_w;
                y += 1;
            }
        }
    }};
}

macro_rules! predict_sub_image_row_body {
    ($row_fn:ident($($prefix:expr),*), $pixels:expr, $width:expr, $y:expr, $size_bits:expr, $block_modes:expr, $row_out:expr) => {{
        let row = $y * $width;
        let upper = ($y - 1) * $width;
        $row_out[0] = residual($pixels[row], $pixels[upper]);
        let block_size = 1usize << $size_bits;
        for (bx, &mode_argb) in $block_modes.iter().enumerate() {
            let x0 = (bx * block_size).max(1);
            let x1 = ((bx + 1) * block_size).min($width);
            if x0 >= x1 {
                continue;
            }
            let len = x1 - x0;
            let mode = PredictorMode::from_u8(argb_green(mode_argb));
            $row_fn(
                $($prefix,)*
                mode,
                &$pixels[row + x0..row + x0 + len],
                &$pixels[row + x0 - 1..row + x0 - 1 + len],
                &$pixels[upper + x0..upper + x0 + len],
                &$pixels[upper + x0 - 1..upper + x0 - 1 + len],
                &$pixels[upper + x0 + 1..upper + x0 + 1 + len],
                &mut $row_out[x0..x1],
            );
        }
    }};
}

/// Fill `out` (`(y_end - y_start) * (x_end - x_start)` elements) with predictor
/// residuals for a single tile and mode. Dispatches SIMD once per tile/mode.
fn predict_sub_tile(
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    incant!(
        predict_sub_tile_impl(mode, pixels, width, x_start, y_start, x_end, y_end, out),
        [v4, v3, neon, wasm128_relaxed, wasm128, scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn predict_sub_tile_impl_v4(
    _token: X64V4Token,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_v4(_token, mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn predict_sub_tile_impl_v3(
    _token: X64V3Token,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_v3(_token, mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn predict_sub_tile_impl_neon(
    _token: NeonToken,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_neon(_token, mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn predict_sub_tile_impl_wasm128(
    _token: Wasm128Token,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_wasm128(_token, mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn predict_sub_tile_impl_wasm128_relaxed(
    _token: Wasm128RelaxedToken,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_wasm128_relaxed(_token, mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

fn predict_sub_tile_impl_scalar(
    _token: ScalarToken,
    mode: PredictorMode,
    pixels: &[u32],
    width: usize,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    out: &mut [u32],
) {
    predict_sub_tile_body!(
        predict_sub_row_scalar(mode),
        pixels,
        width,
        x_start,
        y_start,
        x_end,
        y_end,
        out
    );
}

/// Apply chosen per-block predictor modes to one interior image row (`y >= 1`),
/// writing residuals into `row_out`.
fn predict_sub_image_row(
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    incant!(
        predict_sub_image_row_impl(pixels, width, y, size_bits, block_modes, row_out),
        [v4, v3, neon, wasm128_relaxed, wasm128, scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn predict_sub_image_row_impl_v4(
    _token: X64V4Token,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_v4(_token),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn predict_sub_image_row_impl_v3(
    _token: X64V3Token,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_v3(_token),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn predict_sub_image_row_impl_neon(
    _token: NeonToken,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_neon(_token),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn predict_sub_image_row_impl_wasm128(
    _token: Wasm128Token,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_wasm128(_token),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn predict_sub_image_row_impl_wasm128_relaxed(
    _token: Wasm128RelaxedToken,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_wasm128_relaxed(_token),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

fn predict_sub_image_row_impl_scalar(
    _token: ScalarToken,
    pixels: &[u32],
    width: usize,
    y: usize,
    size_bits: u8,
    block_modes: &[u32],
    row_out: &mut [u32],
) {
    predict_sub_image_row_body!(
        predict_sub_row_scalar(),
        pixels,
        width,
        y,
        size_bits,
        block_modes,
        row_out
    );
}

/// Apply predictor transform.
/// Returns the predictor mode data (subsampled image of modes) and the tile
/// bits it is sampled at.
///
/// Border handling matches the VP8L decoder:
/// - (0,0): Black predictor (0xff000000)
/// - Row 0, x>0: Left predictor (fixed, regardless of mode)
/// - Col 0, y>0: Top predictor (fixed, regardless of mode)
/// - Interior (y>0, x>0): mode from predictor_data
///
/// Like libwebp's VP8LResidualImage, every sampling in `[min_bits, max_bits]`
/// is tried (methods above 4 pass min_bits < max_bits) and the winner is the
/// level with the lowest mode-usage entropy plus per-plane entropy of the
/// accumulated best-mode residuals; the winning mode image is then coarsened
/// via `optimize_sampling` when repetitive. Per-mode residuals are computed
/// once per `max_bits` super-tile at full SIMD width and reused across all
/// levels in Z-order.
///
/// When `max_quantization <= 1` (exact lossless), pixels are processed in
/// reverse order so neighbors remain as original values.
///
/// When `max_quantization > 1` (near-lossless), pixels are processed in
/// forward order. Each pixel's residual is quantized, and the source pixel
/// is updated with the reconstructed value (predict + quantized_residual)
/// so subsequent predictions use the reconstructed data. This matches
/// libwebp's CopyImageWithPrediction / GetResidual flow.
#[allow(clippy::too_many_arguments)]
pub fn apply_predictor_transform(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    min_bits: u8,
    max_bits: u8,
    max_quantization: u32,
    used_subtract_green: bool,
    low_effort: bool,
) -> (Vec<u32>, u8) {
    apply_predictor_transform_with_stop(
        pixels,
        width,
        height,
        min_bits,
        max_bits,
        max_quantization,
        used_subtract_green,
        low_effort,
        &enough::Unstoppable,
    )
    .expect("Unstoppable never stops")
}

pub(crate) fn apply_predictor_transform_with_stop(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    min_bits: u8,
    max_bits: u8,
    max_quantization: u32,
    used_subtract_green: bool,
    low_effort: bool,
    stop: &dyn enough::Stop,
) -> Result<(Vec<u32>, u8), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    // Method 0: no per-tile search — every tile uses Select (libwebp's
    // kPredLowEffort = 11 in VP8LResidualImage), at the coarsest sampling.
    if low_effort {
        let blocks_x = subsample_size(width as u32, max_bits) as usize;
        let blocks_y = subsample_size(height as u32, max_bits) as usize;
        let mut predictor_data = vec![0u32; blocks_x * blocks_y];
        predictor_data.fill(0xff000000 | ((PredictorMode::Select as u32) << 8));
        if max_quantization == 1 {
            // Exact-lossless fast pass: fixed predictor, no per-pixel tile
            // lookup or mode dispatch (the generic pass below is ~15x more
            // instructions; libwebp has PredictorSub11_SSE2 for this).
            apply_select_residuals(pixels, width, height, &stop)?;
            return Ok((predictor_data, max_bits));
        }
        // Near-lossless + m0: fall through to the generic (quantizing) pass.
        let data = finish_predictor_transform(
            pixels,
            width,
            height,
            max_bits,
            max_quantization,
            used_subtract_green,
            predictor_data,
            blocks_x,
            &stop,
        )?;
        return Ok((data, max_bits));
    }

    let min_bits = min_bits.min(max_bits);
    let (diff_mask, min_mode) = get_plane_diff_mask(pixels, max_quantization);
    let (mut predictor_data, bits) = if min_bits == max_bits {
        let (modes, _, _) =
            select_predictor_modes(pixels, width, height, min_bits, min_mode, diff_mask, &stop)?;
        (modes, min_bits)
    } else {
        select_predictor_modes_multiscale(
            pixels, width, height, min_bits, max_bits, min_mode, diff_mask, &stop,
        )?
    };

    // Coarsen the mode image when it is repetitive (VP8LOptimizeSampling).
    let final_bits =
        optimize_sampling(&mut predictor_data, width, height, bits, MAX_TRANSFORM_BITS);
    let blocks_x = subsample_size(width as u32, final_bits) as usize;
    let blocks_y = subsample_size(height as u32, final_bits) as usize;
    predictor_data.truncate(blocks_x * blocks_y);

    let data = finish_predictor_transform(
        pixels,
        width,
        height,
        final_bits,
        max_quantization,
        used_subtract_green,
        predictor_data,
        blocks_x,
        &stop,
    )?;
    Ok((data, final_bits))
}

/// One full greedy per-tile predictor-mode selection pass at a given tile
/// size. Returns the mode image, the accumulated best-mode residual
/// histograms, and the per-mode usage counts — the inputs libwebp's
/// GetBestPredictorsAndSubSampling uses to cost a sampling level.
/// Per-tile mode selection result: mode image, accumulated residual
/// histograms, per-mode usage counts.
type ModeSelection = (Vec<u32>, Box<[[u32; 256]; 4]>, [u32; 14]);

/// Returns `(diff_mask, min_mode)` for skipping constant planes during spatial
/// predictor selection (libwebp 56804941c / 5d6ea6f89).
///
/// Bit `p` of `diff_mask` (0 = Alpha, 1 = Red, 2 = Green, 3 = Blue) is 1 iff
/// plane `p` varies across the image. `min_mode` is 1 when a constant plane
/// differs from `ARGB_BLACK` (`0xff000000`), skipping mode 0 so it cannot
/// pollute that constant plane with non-zero residuals.
fn get_plane_diff_mask(pixels: &[u32], max_quantization: u32) -> (u8, usize) {
    if max_quantization > 1 || pixels.is_empty() {
        return (0xf, 0);
    }
    let first = pixels[0];
    let mut has_diff = 0u32;
    for &p in &pixels[1..] {
        has_diff |= p ^ first;
    }
    let mut diff_mask = 0u8;
    if (has_diff & 0xff00_0000) != 0 {
        diff_mask |= 1;
    }
    if (has_diff & 0x00ff_0000) != 0 {
        diff_mask |= 2;
    }
    if (has_diff & 0x0000_ff00) != 0 {
        diff_mask |= 4;
    }
    if (has_diff & 0x0000_00ff) != 0 {
        diff_mask |= 8;
    }
    let mut min_mode = 0usize;
    const ARGB_BLACK: u32 = 0xff00_0000;
    for plane in 0..4 {
        if ((diff_mask >> plane) & 1) == 0 {
            let mask = 0xff00_0000u32 >> (8 * plane);
            if (first & mask) != (ARGB_BLACK & mask) {
                min_mode = 1;
            }
        }
    }
    (diff_mask, min_mode)
}

/// Per-plane accumulated histogram with cached per-bin `fast_slog2` values
/// and totals, enabling sparse-tile combined Shannon entropy evaluation in
/// `O(nonzero_bins(tile))` instead of `O(nonzero_bins(tile | accumulated))`.
struct AccumulatedHisto {
    counts: [u32; 256],
    slog2: [u64; 256],
    sum: u32,
    slog2_total: u64,
}

impl AccumulatedHisto {
    fn new_boxed() -> Box<Self> {
        // Boxed directly via vec to avoid large stack temporaries.
        Box::new(Self {
            counts: [0u32; 256],
            slog2: [0u64; 256],
            sum: 0,
            slog2_total: 0,
        })
    }

    fn new_boxed_4() -> Box<[Self; 4]> {
        Box::new([
            Self {
                counts: [0u32; 256],
                slog2: [0u64; 256],
                sum: 0,
                slog2_total: 0,
            },
            Self {
                counts: [0u32; 256],
                slog2: [0u64; 256],
                sum: 0,
                slog2_total: 0,
            },
            Self {
                counts: [0u32; 256],
                slog2: [0u64; 256],
                sum: 0,
                slog2_total: 0,
            },
            Self {
                counts: [0u32; 256],
                slog2: [0u64; 256],
                sum: 0,
                slog2_total: 0,
            },
        ])
    }

    /// Add `delta` into `self` and zero `delta` in a single pass, updating
    /// cached `slog2` values only for bins where `delta[i] > 0`.
    /// Skips all-zero 8-bin chunks in bulk for sparse tiles.
    #[inline]
    fn merge_and_clear(&mut self, delta: &mut [u32; 256]) {
        let mut i = 0usize;
        while i < 256 {
            let any = delta[i]
                | delta[i + 1]
                | delta[i + 2]
                | delta[i + 3]
                | delta[i + 4]
                | delta[i + 5]
                | delta[i + 6]
                | delta[i + 7];
            if any != 0 {
                for j in i..i + 8 {
                    let d = delta[j];
                    if d != 0 {
                        delta[j] = 0;
                        let new_c = self.counts[j] + d;
                        self.counts[j] = new_c;
                        self.sum += d;
                        let old_s = self.slog2[j];
                        let new_s = fast_slog2(new_c);
                        self.slog2[j] = new_s;
                        self.slog2_total = self.slog2_total + new_s - old_s;
                    }
                }
            }
            i += 8;
        }
    }

    /// Exact `combined_shannon_entropy(tile, &self.counts)` when the caller
    /// already precomputed `sum_slog2 = fast_slog2(sum_x) + fast_slog2(sum_x + self.sum)`.
    #[inline]
    fn combined_entropy_with_sum(&self, tile: &[u32; 256], sum_slog2: u64) -> u64 {
        combined_shannon_entropy_sparse(
            tile,
            &self.counts,
            &self.slog2,
            sum_slog2,
            self.slog2_total,
        )
    }

    /// Exact `combined_shannon_entropy(tile, &self.counts)` visiting only
    /// nonzero bins of `tile`.
    #[cfg(test)]
    #[inline]
    fn combined_entropy(&self, tile: &[u32; 256]) -> u64 {
        let sum_x: u32 = tile.iter().copied().sum();
        let sum_slog2 = fast_slog2(sum_x) + fast_slog2(sum_x + self.sum);
        self.combined_entropy_with_sum(tile, sum_slog2)
    }
}

/// Multi-scale Z-order predictor mode selection across `min_bits..=max_bits`.
///
/// Computes per-mode residuals ONCE per `max_bits` super-tile (at full SIMD
/// width, avoiding scalar fallback on `4x4` tiles) into a single L1/L2-hot
/// buffer, then scores all sub-tiles across `min_bits..=max_bits` in super-tile
/// Z-order (matching libwebp's `GetBestPredictorsAndSubSampling` traversal so
/// left/above neighbor modes are always populated at every scale).
#[allow(clippy::too_many_arguments)]
fn select_predictor_modes_multiscale(
    pixels: &[u32],
    width: usize,
    height: usize,
    min_bits: u8,
    max_bits: u8,
    min_mode: usize,
    diff_mask: u8,
    stop: &dyn enough::Stop,
) -> Result<(Vec<u32>, u8), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let num_levels = (max_bits - min_bits + 1) as usize;
    let all_modes = PredictorMode::all();
    let num_modes = all_modes.len() - min_mode;

    struct LevelState {
        bits: u8,
        blocks_x: usize,
        blocks_y: usize,
        predictor_data: Vec<u32>,
        accumulated: Box<[AccumulatedHisto; 4]>,
        usage: [u32; 14],
    }

    let mut levels: Vec<LevelState> = (min_bits..=max_bits)
        .map(|bits| {
            let blocks_x = subsample_size(width as u32, bits) as usize;
            let blocks_y = subsample_size(height as u32, bits) as usize;
            LevelState {
                bits,
                blocks_x,
                blocks_y,
                predictor_data: vec![0u32; blocks_x * blocks_y],
                accumulated: AccumulatedHisto::new_boxed_4(),
                usage: [0u32; 14],
            }
        })
        .collect();

    let super_size = 1usize << max_bits;
    let super_blocks_x = subsample_size(width as u32, max_bits) as usize;
    let super_blocks_y = subsample_size(height as u32, max_bits) as usize;

    let mut super_residuals = vec![0u32; num_modes * super_size * super_size];
    let mut tile_histo: Box<[[u32; 256]; 4]> = Box::new([[0u32; 256]; 4]);
    let mut best_histo: Box<[[u32; 256]; 4]> = Box::new([[0u32; 256]; 4]);
    // First active plane index for reading `accumulated[p].sum` (all active
    // planes share identical pixel counts).
    let first_plane = (0..4).find(|&p| (diff_mask >> p) & 1 != 0).unwrap_or(0);

    for sy in 0..super_blocks_y {
        stop.check()?;
        let sy_start = sy * super_size;
        let sy_end = (sy_start + super_size).min(height);
        let sh = sy_end - sy_start;

        for sx in 0..super_blocks_x {
            let sx_start = sx * super_size;
            let sx_end = (sx_start + super_size).min(width);
            let sw = sx_end - sx_start;
            let slen = sw * sh;

            // Compute residuals ONCE for this super-tile across all candidate modes.
            for (mi, &mode) in all_modes[min_mode..].iter().enumerate() {
                let dst = &mut super_residuals[mi * slen..(mi + 1) * slen];
                predict_sub_tile(mode, pixels, width, sx_start, sy_start, sx_end, sy_end, dst);
            }

            // Score every scale's sub-tiles inside this super-tile in Z-order.
            for level in &mut levels {
                let bits = level.bits;
                let step = 1usize << (max_bits - bits);
                let by0 = sy * step;
                let by1 = (by0 + step).min(level.blocks_y);
                let bx0 = sx * step;
                let bx1 = (bx0 + step).min(level.blocks_x);
                let block_size = 1usize << bits;

                for by in by0..by1 {
                    let y_start = by * block_size;
                    let y_end = (y_start + block_size).min(height);
                    let ry0 = y_start - sy_start;
                    let rh = y_end - y_start;

                    for bx in bx0..bx1 {
                        let x_start = bx * block_size;
                        let x_end = (x_start + block_size).min(width);
                        let rx0 = x_start - sx_start;
                        let rw = x_end - x_start;
                        let tile_len = rw * rh;

                        let left_mode = if bx > 0 {
                            argb_green(level.predictor_data[by * level.blocks_x + bx - 1])
                        } else {
                            0xff
                        };
                        let above_mode = if by > 0 {
                            argb_green(level.predictor_data[(by - 1) * level.blocks_x + bx])
                        } else {
                            0xff
                        };

                        let acc_sum = level.accumulated[first_plane].sum;
                        let sum_slog2 =
                            fast_slog2(tile_len as u32) + fast_slog2(tile_len as u32 + acc_sum);

                        let mut best_mode = all_modes[min_mode];
                        let mut best_cost = i64::MAX;
                        let mut has_best = false;
                        let contiguous = rw == sw;

                        for (mi, &mode) in all_modes[min_mode..].iter().enumerate() {
                            let mode_buf = &super_residuals[mi * slen..(mi + 1) * slen];
                            if contiguous {
                                let slice = &mode_buf[ry0 * sw..(ry0 + rh) * sw];
                                update_histo_slice(&mut tile_histo, slice, diff_mask);
                            } else {
                                update_histo_rect(
                                    &mut tile_histo,
                                    mode_buf,
                                    sw,
                                    rx0,
                                    ry0,
                                    rw,
                                    rh,
                                    diff_mask,
                                );
                            }

                            let cost = prediction_cost_spatial_histogram(
                                &level.accumulated,
                                &tile_histo,
                                mode as u8,
                                left_mode,
                                above_mode,
                                diff_mask,
                                sum_slog2,
                            );

                            if cost < best_cost {
                                best_cost = cost;
                                best_mode = mode;
                                core::mem::swap(&mut tile_histo, &mut best_histo);
                                if has_best {
                                    clear_histo_dense(&mut tile_histo, diff_mask);
                                }
                                has_best = true;
                            } else if tile_len >= 128 {
                                clear_histo_dense(&mut tile_histo, diff_mask);
                            } else if contiguous {
                                let slice = &mode_buf[ry0 * sw..(ry0 + rh) * sw];
                                clear_histo_slice(&mut tile_histo, slice, diff_mask);
                            } else {
                                clear_histo_rect(
                                    &mut tile_histo,
                                    mode_buf,
                                    sw,
                                    rx0,
                                    ry0,
                                    rw,
                                    rh,
                                    diff_mask,
                                );
                            }
                        }

                        for plane in 0..4 {
                            if (diff_mask >> plane) & 1 != 0 {
                                level.accumulated[plane].merge_and_clear(&mut best_histo[plane]);
                            }
                        }

                        level.usage[best_mode as usize] += 1;
                        level.predictor_data[by * level.blocks_x + bx] =
                            0xff000000 | ((best_mode as u32) << 8);
                    }
                }
            }
        }
    }

    debug_assert_eq!(levels.len(), num_levels);
    let mut best_idx = 0usize;
    let mut best_cost = u64::MAX;
    for (idx, level) in levels.iter().enumerate() {
        let mut cost = shannon_entropy(&level.usage);
        for plane_idx in 0..4 {
            if (diff_mask >> plane_idx) & 1 != 0 {
                cost += shannon_entropy(&level.accumulated[plane_idx].counts);
            }
        }
        if cost < best_cost {
            best_cost = cost;
            best_idx = idx;
        }
    }
    let winner = levels.swap_remove(best_idx);
    Ok((winner.predictor_data, winner.bits))
}

fn select_predictor_modes(
    pixels: &[u32],
    width: usize,
    height: usize,
    size_bits: u8,
    min_mode: usize,
    diff_mask: u8,
    stop: &dyn enough::Stop,
) -> Result<ModeSelection, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let block_size = 1usize << size_bits;
    let blocks_x = subsample_size(width as u32, size_bits) as usize;
    let blocks_y = subsample_size(height as u32, size_bits) as usize;

    let mut predictor_data = vec![0u32; blocks_x * blocks_y];
    // Accumulated histogram tracks the global residual distribution of the
    // winning modes across all tiles processed so far.
    let mut accumulated = AccumulatedHisto::new_boxed_4();
    let mut usage = [0u32; 14];
    let mut tile_histo: Box<[[u32; 256]; 4]> = Box::new([[0u32; 256]; 4]);
    let mut best_histo: Box<[[u32; 256]; 4]> = Box::new([[0u32; 256]; 4]);
    let mut scratch = Vec::with_capacity(block_size * block_size);

    for by in 0..blocks_y {
        // One tile row covers >= 2^size_bits image rows — a poll per row of
        // tiles keeps the gap bounded by a fraction of a millisecond.
        stop.check()?;
        for bx in 0..blocks_x {
            // Get left and above modes for spatial coherence bias.
            // 0xff means no neighbor (edge tiles), ensuring no bias match.
            let left_mode = if bx > 0 {
                argb_green(predictor_data[by * blocks_x + bx - 1])
            } else {
                0xff
            };
            let above_mode = if by > 0 {
                argb_green(predictor_data[(by - 1) * blocks_x + bx])
            } else {
                0xff
            };

            let best_mode = choose_best_predictor(
                pixels,
                width,
                height,
                bx,
                by,
                block_size,
                &mut accumulated,
                left_mode,
                above_mode,
                min_mode,
                diff_mask,
                &mut tile_histo,
                &mut best_histo,
                &mut scratch,
            );
            usage[best_mode as usize] += 1;
            // Store mode in green channel (as per spec), alpha=0xff (matching libwebp's ARGB_BLACK | mode<<8)
            predictor_data[by * blocks_x + bx] = 0xff000000 | ((best_mode as u32) << 8);
        }
    }

    let mut acc_counts: Box<[[u32; 256]; 4]> = Box::new([[0u32; 256]; 4]);
    for p in 0..4 {
        acc_counts[p] = accumulated[p].counts;
    }
    Ok((predictor_data, acc_counts, usage))
}

/// Shannon entropy in fixed point, matching libwebp's VP8LShannonEntropy:
/// SLog2(sum) - Σ SLog2(x_i).
fn shannon_entropy(xs: &[u32]) -> u64 {
    let mut sum = 0u32;
    let mut ret = 0u64;
    for &x in xs {
        if x != 0 {
            sum += x;
            ret += fast_slog2(x);
        }
    }
    fast_slog2(sum).saturating_sub(ret)
}

/// Exact-lossless residual pass with every interior pixel predicted by
/// Select (mode 11): row 0 uses Left, column 0 uses Top, (0,0) uses opaque
/// black — the spec's border rules, which the decoder applies regardless of
/// the signaled tile mode. Select reads ORIGINAL neighbors only, so the pass
/// streams forward with a one-row history buffer and SIMD row prediction.
fn apply_select_residuals(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    incant!(
        apply_select_residuals_impl(pixels, width, height, stop),
        [v4, v3, neon, wasm128_relaxed, wasm128, scalar]
    )
}

macro_rules! apply_select_residuals_body {
    ($row_fn:ident($($prefix:expr),*), $pixels:expr, $width:expr, $height:expr, $stop:expr) => {{
        let stop = $stop.may_stop().then_some($stop);
        let mut prev_row = vec![0u32; $width];
        let mut cur_row = vec![0u32; $width];

        // Row 0: (0,0) = opaque black, the rest = Left predictor.
        {
            let row = &mut $pixels[..$width];
            cur_row.copy_from_slice(row);
            row[0] = residual(cur_row[0], 0xff00_0000);
            for (dst, w) in row[1..].iter_mut().zip(cur_row.windows(2)) {
                *dst = residual(w[1], w[0]);
            }
            core::mem::swap(&mut prev_row, &mut cur_row);
        }

        for y in 1..$height {
            if y & (TRANSFORM_STOP_CHECK_ROWS - 1) == 0 {
                stop.check()?;
            }
            let row = &mut $pixels[y * $width..(y + 1) * $width];
            cur_row.copy_from_slice(row);
            // Column 0: Top predictor.
            row[0] = residual(cur_row[0], prev_row[0]);
            // Interior: Select(original left, original top, original top-left).
            if $width > 1 {
                $row_fn(
                    $($prefix,)*
                    PredictorMode::Select,
                    &cur_row[1..$width],
                    &cur_row[..$width - 1],
                    &prev_row[1..$width],
                    &prev_row[..$width - 1],
                    &prev_row[1..$width],
                    &mut row[1..$width],
                );
            }
            core::mem::swap(&mut prev_row, &mut cur_row);
        }

        Ok(())
    }};
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn apply_select_residuals_impl_v4(
    _token: X64V4Token,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(predict_sub_row_v4(_token), pixels, width, height, stop)
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn apply_select_residuals_impl_v3(
    _token: X64V3Token,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(predict_sub_row_v3(_token), pixels, width, height, stop)
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn apply_select_residuals_impl_neon(
    _token: NeonToken,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(predict_sub_row_neon(_token), pixels, width, height, stop)
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn apply_select_residuals_impl_wasm128(
    _token: Wasm128Token,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(predict_sub_row_wasm128(_token), pixels, width, height, stop)
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn apply_select_residuals_impl_wasm128_relaxed(
    _token: Wasm128RelaxedToken,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(
        predict_sub_row_wasm128_relaxed(_token),
        pixels,
        width,
        height,
        stop
    )
}

fn apply_select_residuals_impl_scalar(
    _token: ScalarToken,
    pixels: &mut [u32],
    width: usize,
    height: usize,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    apply_select_residuals_body!(predict_sub_row_scalar(), pixels, width, height, stop)
}

/// Compute and store predictor residuals for the chosen per-tile modes.
/// Shared by the searched (m1+) and fixed-predictor (m0 low-effort) paths.
#[allow(clippy::too_many_arguments)]
fn finish_predictor_transform(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    size_bits: u8,
    max_quantization: u32,
    used_subtract_green: bool,
    predictor_data: Vec<u32>,
    blocks_x: usize,
    stop: &dyn enough::Stop,
) -> Result<Vec<u32>, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    if max_quantization > 1 {
        // Forward-order processing with near-lossless residual quantization.
        // Precompute max_diffs for all interior rows from ORIGINAL pixel data
        // before any modifications.
        let mut all_max_diffs = vec![0u8; width * height];
        for y in 1..height.saturating_sub(1) {
            if y & (TRANSFORM_STOP_CHECK_ROWS - 1) == 0 {
                stop.check()?;
            }
            super::near_lossless::max_diffs_for_row(
                pixels,
                width,
                y,
                &mut all_max_diffs[y * width..],
                used_subtract_green,
            );
        }

        // Process forward, storing residuals separately since we update source
        // pixels with reconstructed values for subsequent predictions.
        let mut residuals = vec![0u32; width * height];

        for y in 0..height {
            if y & (TRANSFORM_STOP_CHECK_ROWS - 1) == 0 {
                stop.check()?;
            }
            for x in 0..width {
                let idx = y * width + x;
                let pred = if y == 0 && x == 0 {
                    0xff000000
                } else if y == 0 {
                    // First row: Left predictor (uses possibly-reconstructed left)
                    pixels[x - 1]
                } else if x == 0 {
                    // First column: Top predictor (uses possibly-reconstructed top)
                    pixels[(y - 1) * width]
                } else {
                    let bx = x >> size_bits;
                    let by = y >> size_bits;
                    let mode =
                        PredictorMode::from_u8(argb_green(predictor_data[by * blocks_x + bx]));
                    let left = pixels[y * width + x - 1];
                    let top = pixels[(y - 1) * width + x];
                    let top_left = pixels[(y - 1) * width + x - 1];
                    let top_right = if x + 1 < width {
                        pixels[(y - 1) * width + x + 1]
                    } else {
                        pixels[y * width]
                    };
                    predict(mode, left, top, top_left, top_right)
                };

                // Matching libwebp's GetResidual conditions for skipping quantization:
                // border pixels, mode 0 (Black), first/last row, first/last column
                let mode_val = if y > 0 && x > 0 {
                    argb_green(predictor_data[(y >> size_bits) * blocks_x + (x >> size_bits)])
                } else {
                    0 // border uses fixed predictors, treat as mode 0
                };

                if mode_val == 0 || y == 0 || y == height - 1 || x == 0 || x == width - 1 {
                    // Exact residual for borders and mode 0
                    residuals[idx] = residual(pixels[idx], pred);
                    // No source update needed (reconstructed == original for exact residual)
                } else {
                    let max_diff = all_max_diffs[idx];
                    let (res, recon) = super::near_lossless::near_lossless_residual(
                        pixels[idx],
                        pred,
                        max_quantization,
                        max_diff,
                        used_subtract_green,
                    );
                    residuals[idx] = res;
                    // Update source pixel with reconstructed value for subsequent predictions
                    pixels[idx] = recon;
                }
            }
        }

        // Copy residuals to output
        pixels.copy_from_slice(&residuals);
    } else {
        // Exact lossless: process rows bottom-to-top into a single row buffer
        // so each row reads unmodified original neighbors while using SIMD.
        let mut row_buf = vec![0u32; width];
        for y in (1..height).rev() {
            if y & (TRANSFORM_STOP_CHECK_ROWS - 1) == 0 {
                stop.check()?;
            }
            let by = y >> size_bits;
            let block_modes = &predictor_data[by * blocks_x..(by + 1) * blocks_x];
            predict_sub_image_row(pixels, width, y, size_bits, block_modes, &mut row_buf);
            pixels[y * width..(y + 1) * width].copy_from_slice(&row_buf);
        }
        if height > 0 && width > 0 {
            for x in (1..width).rev() {
                pixels[x] = residual(pixels[x], pixels[x - 1]);
            }
            pixels[0] = residual(pixels[0], 0xff00_0000);
        }
    }

    Ok(predictor_data)
}

/// Choose the best predictor mode for a block using entropy-based scoring.
/// Matches libwebp's GetBestPredictorForTile + PredictionCostSpatialHistogram.
///
/// Scores each mode by building per-channel residual histograms and evaluating:
/// 1. Combined Shannon entropy (tile + accumulated global distribution)
/// 2. Prediction cost bias (favoring residuals near 0)
/// 3. Spatial coherence bonus (favoring same mode as left/above neighbors)
///
/// Updates `accumulated` with the best mode's histogram for subsequent tiles.
///
/// `tile_histo` is a persistent scoring buffer: after scoring each mode, only
/// the entries actually touched (tracked via `scratch`, the mode's residual
/// list) are re-zeroed. Fine samplings (methods above 4 search down to 4x4
/// tiles) would otherwise spend more time clearing 4x256 histograms than
/// computing residuals.
#[allow(clippy::too_many_arguments)]
fn choose_best_predictor(
    pixels: &[u32],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
    block_size: usize,
    accumulated: &mut [AccumulatedHisto; 4],
    left_mode: u8,
    above_mode: u8,
    min_mode: usize,
    diff_mask: u8,
    tile_histo: &mut Box<[[u32; 256]; 4]>,
    best_histo: &mut Box<[[u32; 256]; 4]>,
    scratch: &mut Vec<u32>,
) -> PredictorMode {
    let x_start = bx * block_size;
    let y_start = by * block_size;
    let x_end = (x_start + block_size).min(width);
    let y_end = (y_start + block_size).min(height);

    let tile_len = (x_end - x_start) * (y_end - y_start);
    scratch.resize(tile_len, 0);

    let all_modes = PredictorMode::all();
    let mut best_mode = all_modes[min_mode];
    let mut best_cost = i64::MAX;
    let mut has_best = false;
    let first_plane = (0..4).find(|&p| (diff_mask >> p) & 1 != 0).unwrap_or(0);
    let sum_slog2 =
        fast_slog2(tile_len as u32) + fast_slog2(tile_len as u32 + accumulated[first_plane].sum);

    for &mode in &all_modes[min_mode..] {
        predict_sub_tile(
            mode,
            pixels,
            width,
            x_start,
            y_start,
            x_end,
            y_end,
            &mut scratch[..tile_len],
        );

        update_histo_slice(tile_histo, &scratch[..tile_len], diff_mask);

        let cost = prediction_cost_spatial_histogram(
            accumulated,
            tile_histo,
            mode as u8,
            left_mode,
            above_mode,
            diff_mask,
            sum_slog2,
        );

        if cost < best_cost {
            best_cost = cost;
            best_mode = mode;
            core::mem::swap(tile_histo, best_histo);
            if has_best {
                // `tile_histo` now holds the previous winner; dense zeroing
                // on active planes is ~25 ns and only runs ~2-3x per tile.
                clear_histo_dense(tile_histo, diff_mask);
            }
            has_best = true;
        } else {
            clear_histo_slice(tile_histo, &scratch[..tile_len], diff_mask);
        }
    }

    // Merge the winning mode's histogram into `accumulated` and re-zero
    // `best_histo` for the next tile in one pass.
    for plane in 0..4 {
        if (diff_mask >> plane) & 1 != 0 {
            accumulated[plane].merge_and_clear(&mut best_histo[plane]);
        }
    }

    best_mode
}

/// Cross-color transform multipliers for a tile.
#[derive(Debug, Clone, Copy, Default)]
pub struct CrossColorMultipliers {
    pub green_to_red: u8,
    pub green_to_blue: u8,
    pub red_to_blue: u8,
}

/// Fixed-point precision for entropy calculations (matching libwebp).
const LOG_2_PRECISION_BITS: u32 = 23;

/// Spatial predictor bias: reward tiles that keep the same mode as neighbors.
const SPATIAL_PREDICTOR_BIAS: i64 = 15i64 << LOG_2_PRECISION_BITS;

/// ColorTransformDelta: 3.5-bit fixed point multiply (matching libwebp).
#[inline]
fn color_transform_delta(color_pred: i8, color: i8) -> i32 {
    (color_pred as i32 * color as i32) >> 5
}

/// Compute v * log2(v) in fixed-point (matching libwebp's VP8LFastSLog2).
/// Delegates to the entropy module's optimized lookup-table version.
#[inline]
fn fast_slog2(v: u32) -> u64 {
    super::entropy::fast_slog2_public(v)
}

/// Exact `combined_shannon_entropy(x, y)` using cached `y_slog2[i] = fast_slog2(y[i])`,
/// precomputed `sum_slog2 = fast_slog2(sum(x)) + fast_slog2(sum(x) + sum(y))`,
/// and `y_slog2_total = sum(y_slog2)`.
///
/// Only scans nonzero bins of `x` (the sparse tile histogram), skipping all
/// `x[i] == 0` bins where `SLog2(0) + SLog2(0 + y[i]) == SLog2(y[i])` is
/// already accounted for in `y_slog2_total`. Bit-exact with
/// `combined_shannon_entropy(x, y)`.
fn combined_shannon_entropy_sparse(
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    incant!(
        combined_shannon_entropy_sparse_impl(x, y, y_slog2, sum_slog2, y_slog2_total),
        [v4, v3, v1, neon, wasm128, scalar]
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn combined_shannon_entropy_sparse_impl_v4(
    _token: X64V4Token,
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    let mut add_term: u64 = 0;
    let mut sub_term: u64 = 0;
    let zero = _mm512_setzero_si512();

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::_mm512_loadu_si512(x[i..].first_chunk::<16>().unwrap());
        let x1 = simd_mem::_mm512_loadu_si512(x[i + 16..].first_chunk::<16>().unwrap());
        let x2 = simd_mem::_mm512_loadu_si512(x[i + 32..].first_chunk::<16>().unwrap());
        let x3 = simd_mem::_mm512_loadu_si512(x[i + 48..].first_chunk::<16>().unwrap());

        let m0 = _mm512_cmpneq_epi32_mask(x0, zero) as u64;
        let m1 = _mm512_cmpneq_epi32_mask(x1, zero) as u64;
        let m2 = _mm512_cmpneq_epi32_mask(x2, zero) as u64;
        let m3 = _mm512_cmpneq_epi32_mask(x3, zero) as u64;
        let mut m = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            let idx = i + j;
            let xv = x[idx];
            add_term += fast_slog2(xv) + fast_slog2(xv + y[idx]);
            sub_term += y_slog2[idx];
            m &= m - 1;
        }
        i += 64;
    }

    let retval = y_slog2_total + add_term - sub_term;
    sum_slog2 - retval
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn combined_shannon_entropy_sparse_impl_v3(
    _token: X64V3Token,
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    let mut add_term: u64 = 0;
    let mut sub_term: u64 = 0;
    let zero = _mm256_setzero_si256();

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::_mm256_loadu_si256(x[i..].first_chunk::<8>().unwrap());
        let x1 = simd_mem::_mm256_loadu_si256(x[i + 8..].first_chunk::<8>().unwrap());
        let x2 = simd_mem::_mm256_loadu_si256(x[i + 16..].first_chunk::<8>().unwrap());
        let x3 = simd_mem::_mm256_loadu_si256(x[i + 24..].first_chunk::<8>().unwrap());

        let or_all = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        if _mm256_testz_si256(or_all, or_all) == 0 {
            let m0 = ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x0, zero)))
                as u32)
                ^ 0xff)
                & 0xff;
            let m1 = ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x1, zero)))
                as u32)
                ^ 0xff)
                & 0xff;
            let m2 = ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x2, zero)))
                as u32)
                ^ 0xff)
                & 0xff;
            let m3 = ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x3, zero)))
                as u32)
                ^ 0xff)
                & 0xff;
            let mut m = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                let idx = i + j;
                let xv = x[idx];
                add_term += fast_slog2(xv) + fast_slog2(xv + y[idx]);
                sub_term += y_slog2[idx];
                m &= m - 1;
            }
        }
        i += 32;
    }

    let retval = y_slog2_total + add_term - sub_term;
    sum_slog2 - retval
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn combined_shannon_entropy_sparse_impl_v1(
    _token: X64V1Token,
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    let mut add_term: u64 = 0;
    let mut sub_term: u64 = 0;
    let zero = _mm_setzero_si128();

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::_mm_loadu_si128(x[i..].first_chunk::<4>().unwrap());
        let x1 = simd_mem::_mm_loadu_si128(x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = simd_mem::_mm_loadu_si128(x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = simd_mem::_mm_loadu_si128(x[i + 12..].first_chunk::<4>().unwrap());

        let m0 =
            ((_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x0, zero))) as u32) ^ 0xf) & 0xf;
        let m1 =
            ((_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x1, zero))) as u32) ^ 0xf) & 0xf;
        let m2 =
            ((_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x2, zero))) as u32) ^ 0xf) & 0xf;
        let m3 =
            ((_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(x3, zero))) as u32) ^ 0xf) & 0xf;
        let mut m = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            let idx = i + j;
            let xv = x[idx];
            add_term += fast_slog2(xv) + fast_slog2(xv + y[idx]);
            sub_term += y_slog2[idx];
            m &= m - 1;
        }
        i += 16;
    }

    let retval = y_slog2_total + add_term - sub_term;
    sum_slog2 - retval
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn combined_shannon_entropy_sparse_impl_neon(
    _token: NeonToken,
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    let mut add_term: u64 = 0;
    let mut sub_term: u64 = 0;

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::vld1q_u32(x[i..].first_chunk::<4>().unwrap());
        let x1 = simd_mem::vld1q_u32(x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = simd_mem::vld1q_u32(x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = simd_mem::vld1q_u32(x[i + 12..].first_chunk::<4>().unwrap());

        let or_x = vorrq_u32(vorrq_u32(x0, x1), vorrq_u32(x2, x3));
        let or2 = vorr_u32(vget_low_u32(or_x), vget_high_u32(or_x));
        if (vget_lane_u32::<0>(or2) | vget_lane_u32::<1>(or2)) != 0 {
            for (q_idx, xq) in [x0, x1, x2, x3].into_iter().enumerate() {
                let qor = vorr_u32(vget_low_u32(xq), vget_high_u32(xq));
                if (vget_lane_u32::<0>(qor) | vget_lane_u32::<1>(qor)) != 0 {
                    let base = i + q_idx * 4;
                    let lanes = [
                        vgetq_lane_u32::<0>(xq),
                        vgetq_lane_u32::<1>(xq),
                        vgetq_lane_u32::<2>(xq),
                        vgetq_lane_u32::<3>(xq),
                    ];
                    for (k, &xv) in lanes.iter().enumerate() {
                        if xv != 0 {
                            let idx = base + k;
                            add_term += fast_slog2(xv) + fast_slog2(xv + y[idx]);
                            sub_term += y_slog2[idx];
                        }
                    }
                }
            }
        }
        i += 16;
    }

    let retval = y_slog2_total + add_term - sub_term;
    sum_slog2 - retval
}

#[magetypes(wasm128, scalar)]
#[inline(always)]
fn combined_shannon_entropy_sparse_impl(
    token: Token,
    x: &[u32; 256],
    y: &[u32; 256],
    y_slog2: &[u64; 256],
    sum_slog2: u64,
    y_slog2_total: u64,
) -> u64 {
    use magetypes::simd::generic::u32x4 as GenericU32x4;
    #[allow(non_camel_case_types)]
    type u32x4 = GenericU32x4<Token>;

    let mut add_term: u64 = 0;
    let mut sub_term: u64 = 0;
    let zero = u32x4::zero_t(token);

    let mut i = 0usize;
    while i < 256 {
        let x0 = u32x4::from_array_t(token, *x[i..].first_chunk::<4>().unwrap());
        let x1 = u32x4::from_array_t(token, *x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = u32x4::from_array_t(token, *x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = u32x4::from_array_t(token, *x[i + 12..].first_chunk::<4>().unwrap());

        let mut m = (x0.simd_ne(zero).bitmask() & 0xF)
            | ((x1.simd_ne(zero).bitmask() & 0xF) << 4)
            | ((x2.simd_ne(zero).bitmask() & 0xF) << 8)
            | ((x3.simd_ne(zero).bitmask() & 0xF) << 12);

        while m != 0 {
            let j = m.trailing_zeros() as usize;
            let idx = i + j;
            let xv = x[idx];
            add_term += fast_slog2(xv) + fast_slog2(xv + y[idx]);
            sub_term += y_slog2[idx];
            m &= m - 1;
        }
        i += 16;
    }

    let retval = y_slog2_total + add_term - sub_term;
    sum_slog2 - retval
}

/// Combined Shannon entropy of distributions X and X+Y (matching libwebp).
/// Returns SLog2(sumX) + SLog2(sumXY) - Σ(SLog2(x_i) + SLog2(x_i+y_i))
///
/// On x86/x86_64 with SIMD enabled, uses SSE2 bitmask scanning to skip zero
/// entries in bulk (16 at a time via pack+movemask), matching libwebp's
/// CombinedShannonEntropy_SSE2.
fn combined_shannon_entropy(x: &[u32; 256], y: &[u32; 256]) -> u64 {
    incant!(
        combined_shannon_entropy_impl(x, y),
        [v4, v3, v1, neon, wasm128, scalar]
    )
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn combined_shannon_entropy_impl_v4(_token: X64V4Token, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = _mm512_setzero_si512();

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::_mm512_loadu_si512(x[i..].first_chunk::<16>().unwrap());
        let y0 = simd_mem::_mm512_loadu_si512(y[i..].first_chunk::<16>().unwrap());
        let mx = _mm512_cmpneq_epi32_mask(x0, zero) as u32;
        let mut my = (_mm512_cmpneq_epi32_mask(y0, zero) as u32) | mx;

        while my != 0 {
            let j = my.trailing_zeros() as usize;
            let xv = x[i + j];
            if (mx >> j) & 1 != 0 {
                sum_x += xv;
                retval += fast_slog2(xv);
            }
            let xy = xv + y[i + j];
            sum_xy += xy;
            retval += fast_slog2(xy);
            my &= my - 1;
        }
        i += 16;
    }

    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// AVX2 combined Shannon entropy: 8-wide zero-skipping with `vcmpeqd` + `vmovmskps`.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn combined_shannon_entropy_impl_v3(_token: X64V3Token, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = _mm256_setzero_si256();

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::_mm256_loadu_si256(x[i..].first_chunk::<8>().unwrap());
        let y0 = simd_mem::_mm256_loadu_si256(y[i..].first_chunk::<8>().unwrap());
        let mx =
            (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x0, zero))) as u32) ^ 0xff;
        let mut my =
            ((_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(y0, zero))) as u32) ^ 0xff)
                | mx;

        while my != 0 {
            let j = my.trailing_zeros() as usize;
            let xv = x[i + j];
            if (mx >> j) & 1 != 0 {
                sum_x += xv;
                retval += fast_slog2(xv);
            }
            let xy = xv + y[i + j];
            sum_xy += xy;
            retval += fast_slog2(xy);
            my &= my - 1;
        }
        i += 8;
    }

    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// Entry point for SSE2 combined Shannon entropy (adds #[target_feature]).
#[cfg(target_arch = "x86_64")]
#[arcane]
fn combined_shannon_entropy_impl_v1(_token: X64V1Token, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    combined_shannon_entropy_sse2(_token, x, y)
}

/// NEON combined Shannon entropy (libwebp 3b275be20 + b7866f6ab):
/// skips all-zero 16-bin blocks, all-zero 4-lane quads, and individual zero
/// lanes without movemask overhead.
#[cfg(target_arch = "aarch64")]
#[arcane]
fn combined_shannon_entropy_impl_neon(_token: NeonToken, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x_v = vdupq_n_u32(0);
    let mut sum_y_v = vdupq_n_u32(0);

    let mut i = 0usize;
    while i < 256 {
        let x0 = simd_mem::vld1q_u32(x[i..].first_chunk::<4>().unwrap());
        let x1 = simd_mem::vld1q_u32(x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = simd_mem::vld1q_u32(x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = simd_mem::vld1q_u32(x[i + 12..].first_chunk::<4>().unwrap());
        let y0 = simd_mem::vld1q_u32(y[i..].first_chunk::<4>().unwrap());
        let y1 = simd_mem::vld1q_u32(y[i + 4..].first_chunk::<4>().unwrap());
        let y2 = simd_mem::vld1q_u32(y[i + 8..].first_chunk::<4>().unwrap());
        let y3 = simd_mem::vld1q_u32(y[i + 12..].first_chunk::<4>().unwrap());

        sum_x_v = vaddq_u32(sum_x_v, vaddq_u32(vaddq_u32(x0, x1), vaddq_u32(x2, x3)));
        sum_y_v = vaddq_u32(sum_y_v, vaddq_u32(vaddq_u32(y0, y1), vaddq_u32(y2, y3)));

        let or_x = vorrq_u32(vorrq_u32(x0, x1), vorrq_u32(x2, x3));
        let or_y = vorrq_u32(vorrq_u32(y0, y1), vorrq_u32(y2, y3));
        let or_xy = vorrq_u32(or_x, or_y);
        let or2 = vorr_u32(vget_low_u32(or_xy), vget_high_u32(or_xy));
        if (vget_lane_u32::<0>(or2) | vget_lane_u32::<1>(or2)) != 0 {
            for (xq, yq) in [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] {
                let qor = vorrq_u32(xq, yq);
                let qor2 = vorr_u32(vget_low_u32(qor), vget_high_u32(qor));
                if (vget_lane_u32::<0>(qor2) | vget_lane_u32::<1>(qor2)) != 0 {
                    let xy = vaddq_u32(xq, yq);
                    let x_lanes = [
                        vgetq_lane_u32::<0>(xq),
                        vgetq_lane_u32::<1>(xq),
                        vgetq_lane_u32::<2>(xq),
                        vgetq_lane_u32::<3>(xq),
                    ];
                    let xy_lanes = [
                        vgetq_lane_u32::<0>(xy),
                        vgetq_lane_u32::<1>(xy),
                        vgetq_lane_u32::<2>(xy),
                        vgetq_lane_u32::<3>(xy),
                    ];
                    for k in 0..4 {
                        let xv = x_lanes[k];
                        let xyv = xy_lanes[k];
                        if (xv | xyv) != 0 {
                            if xv != 0 {
                                retval += fast_slog2(xv);
                            }
                            retval += fast_slog2(xyv);
                        }
                    }
                }
            }
        }
        i += 16;
    }

    let sum_x = vaddvq_u32(sum_x_v);
    let sum_xy = sum_x + vaddvq_u32(sum_y_v);
    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// Generic SIMD combined Shannon entropy using magetypes u32x4 zero-detection.
///
/// Loads 16 u32 values at a time (4 × u32x4), creates a bitmask of nonzero
/// positions via `simd_ne` + `bitmask()`, then iterates only nonzero entries.
#[magetypes(wasm128, scalar)]
#[inline(always)]
fn combined_shannon_entropy_impl(token: Token, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    use magetypes::simd::generic::u32x4 as GenericU32x4;
    #[allow(non_camel_case_types)]
    type u32x4 = GenericU32x4<Token>;

    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = u32x4::zero_t(token);

    let mut i = 0usize;
    while i < 256 {
        // Load 16 u32 values from X and Y (4 × u32x4 each)
        let x0 = u32x4::from_array_t(token, *x[i..].first_chunk::<4>().unwrap());
        let x1 = u32x4::from_array_t(token, *x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = u32x4::from_array_t(token, *x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = u32x4::from_array_t(token, *x[i + 12..].first_chunk::<4>().unwrap());

        let y0 = u32x4::from_array_t(token, *y[i..].first_chunk::<4>().unwrap());
        let y1 = u32x4::from_array_t(token, *y[i + 4..].first_chunk::<4>().unwrap());
        let y2 = u32x4::from_array_t(token, *y[i + 8..].first_chunk::<4>().unwrap());
        let y3 = u32x4::from_array_t(token, *y[i + 12..].first_chunk::<4>().unwrap());

        // Build 16-bit bitmask: bit j set if x[i+j] != 0
        let mx = (x0.simd_ne(zero).bitmask() & 0xF)
            | ((x1.simd_ne(zero).bitmask() & 0xF) << 4)
            | ((x2.simd_ne(zero).bitmask() & 0xF) << 8)
            | ((x3.simd_ne(zero).bitmask() & 0xF) << 12);

        // my = positions where EITHER x or y is nonzero
        let mut my = mx
            | (y0.simd_ne(zero).bitmask() & 0xF)
            | ((y1.simd_ne(zero).bitmask() & 0xF) << 4)
            | ((y2.simd_ne(zero).bitmask() & 0xF) << 8)
            | ((y3.simd_ne(zero).bitmask() & 0xF) << 12);

        // Iterate only nonzero positions using bit scanning
        while my != 0 {
            let j = my.trailing_zeros() as usize;

            if (mx >> j) & 1 != 0 {
                let xv = x[i + j];
                sum_x += xv;
                retval += fast_slog2(xv);
            }

            let xy = x[i + j] + y[i + j];
            sum_xy += xy;
            retval += fast_slog2(xy);

            my &= my - 1; // Clear lowest set bit
        }

        i += 16;
    }

    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// SSE2 combined Shannon entropy matching libwebp's CombinedShannonEntropy_SSE2.
///
/// Loads 16 u32 values at a time, packs to bytes via signed saturation
/// (i32->i16->i8), then uses cmpgt+movemask to create a bitmask of nonzero
/// positions. Iterates only nonzero entries using trailing_zeros().
/// For sparse histograms (90%+ zeros), this skips most entries entirely.
#[cfg(target_arch = "x86_64")]
#[rite]
fn combined_shannon_entropy_sse2(_token: X64V1Token, x: &[u32; 256], y: &[u32; 256]) -> u64 {
    let mut retval: u64 = 0;
    let mut sum_x: u32 = 0;
    let mut sum_xy: u32 = 0;
    let zero = _mm_setzero_si128();

    let mut i = 0usize;
    while i < 256 {
        // Load 16 u32 values from X (4 SSE2 registers)
        let x0 = simd_mem::_mm_loadu_si128(x[i..].first_chunk::<4>().unwrap());
        let x1 = simd_mem::_mm_loadu_si128(x[i + 4..].first_chunk::<4>().unwrap());
        let x2 = simd_mem::_mm_loadu_si128(x[i + 8..].first_chunk::<4>().unwrap());
        let x3 = simd_mem::_mm_loadu_si128(x[i + 12..].first_chunk::<4>().unwrap());

        // Load 16 u32 values from Y
        let y0 = simd_mem::_mm_loadu_si128(y[i..].first_chunk::<4>().unwrap());
        let y1 = simd_mem::_mm_loadu_si128(y[i + 4..].first_chunk::<4>().unwrap());
        let y2 = simd_mem::_mm_loadu_si128(y[i + 8..].first_chunk::<4>().unwrap());
        let y3 = simd_mem::_mm_loadu_si128(y[i + 12..].first_chunk::<4>().unwrap());

        // Pack 16 x i32 -> 16 x i8 via signed saturation (i32->i16->i8).
        // Any nonzero u32 histogram count packs to nonzero i8 (saturates to [1,127]).
        // Zero stays zero.
        let x4 = _mm_packs_epi16(_mm_packs_epi32(x0, x1), _mm_packs_epi32(x2, x3));
        let y4 = _mm_packs_epi16(_mm_packs_epi32(y0, y1), _mm_packs_epi32(y2, y3));

        // Create bitmask: bit j is set if X[i+j] > 0 (signed comparison)
        let mx = _mm_movemask_epi8(_mm_cmpgt_epi8(x4, zero)) as u32;
        // my = positions where EITHER X or Y is nonzero
        let mut my = (_mm_movemask_epi8(_mm_cmpgt_epi8(y4, zero)) as u32) | mx;

        // Iterate only nonzero positions using bit scanning
        while my != 0 {
            let j = my.trailing_zeros() as usize;

            // If X[i+j] is nonzero, accumulate its contribution
            if (mx >> j) & 1 != 0 {
                let xv = x[i + j];
                sum_x += xv;
                retval += fast_slog2(xv);
            }

            // X[i+j] + Y[i+j] -- when mx bit is clear, X[i+j] == 0,
            // so this reduces to Y[i+j]
            let xy = x[i + j] + y[i + j];
            sum_xy += xy;
            retval += fast_slog2(xy);

            my &= my - 1; // Clear lowest set bit
        }

        i += 16;
    }

    fast_slog2(sum_x) + fast_slog2(sum_xy) - retval
}

/// Precompute the 15 exponential decay weights for `prediction_cost_bias` at
/// compile time, matching `exp_val = div_round(6 * exp_val, 10)` exactly.
const fn make_bias_weights(exp_val_init: u64) -> [u64; 15] {
    let mut weights = [0u64; 15];
    let mut exp_val = exp_val_init << LOG_2_PRECISION_BITS;
    let mut i = 0usize;
    while i < 15 {
        weights[i] = exp_val;
        exp_val = (6 * exp_val + 5) / 10;
        i += 1;
    }
    weights
}

const SPATIAL_BIAS_WEIGHTS: [u64; 15] = make_bias_weights(94);
const CROSS_COLOR_BIAS_WEIGHTS: [u64; 15] = make_bias_weights(240);

/// Prediction cost bias favoring values near 0 (matching libwebp) with
/// precomputed weights, unsigned multiply-shift division, and zero-skipping.
#[inline]
fn prediction_cost_bias_const(counts: &[u32; 256], weight_0: u64, weights: &[u64; 15]) -> i64 {
    let mut bits = (weight_0 * counts[0] as u64) << LOG_2_PRECISION_BITS;
    for (idx, &w) in weights.iter().enumerate() {
        let i = idx + 1;
        let c = counts[i] as u64 + counts[256 - i] as u64;
        if c != 0 {
            bits += (w * c + 50) / 100;
        }
    }
    -(((bits + 5) / 10) as i64)
}

/// Update active channel histograms from a sub-rectangle `(rx0, ry0, rw, rh)`
/// inside a strided super-tile residual buffer (`stride = sw`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn update_histo_rect(
    histo: &mut [[u32; 256]; 4],
    buf: &[u32],
    stride: usize,
    rx0: usize,
    ry0: usize,
    rw: usize,
    rh: usize,
    diff_mask: u8,
) {
    match diff_mask {
        0xf => {
            for dy in 0..rh {
                let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                for &argb in row {
                    histo[0][(argb >> 24) as usize] += 1;
                    histo[1][((argb >> 16) & 0xff) as usize] += 1;
                    histo[2][((argb >> 8) & 0xff) as usize] += 1;
                    histo[3][(argb & 0xff) as usize] += 1;
                }
            }
        }
        0xe => {
            for dy in 0..rh {
                let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                for &argb in row {
                    histo[1][((argb >> 16) & 0xff) as usize] += 1;
                    histo[2][((argb >> 8) & 0xff) as usize] += 1;
                    histo[3][(argb & 0xff) as usize] += 1;
                }
            }
        }
        _ => {
            for plane in 0..4 {
                if (diff_mask >> plane) & 1 != 0 {
                    let h = &mut histo[plane];
                    let shift = (3 - plane) * 8;
                    for dy in 0..rh {
                        let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                        for &argb in row {
                            h[((argb >> shift) & 0xff) as usize] += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Sparsely clear touched bins from a sub-rectangle inside a strided super-tile
/// residual buffer (caller handles `rw * rh >= 128` via `clear_histo_dense`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn clear_histo_rect(
    histo: &mut [[u32; 256]; 4],
    buf: &[u32],
    stride: usize,
    rx0: usize,
    ry0: usize,
    rw: usize,
    rh: usize,
    diff_mask: u8,
) {
    match diff_mask {
        0xf => {
            for dy in 0..rh {
                let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                for &argb in row {
                    histo[0][(argb >> 24) as usize] = 0;
                    histo[1][((argb >> 16) & 0xff) as usize] = 0;
                    histo[2][((argb >> 8) & 0xff) as usize] = 0;
                    histo[3][(argb & 0xff) as usize] = 0;
                }
            }
        }
        0xe => {
            for dy in 0..rh {
                let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                for &argb in row {
                    histo[1][((argb >> 16) & 0xff) as usize] = 0;
                    histo[2][((argb >> 8) & 0xff) as usize] = 0;
                    histo[3][(argb & 0xff) as usize] = 0;
                }
            }
        }
        _ => {
            for plane in 0..4 {
                if (diff_mask >> plane) & 1 != 0 {
                    let h = &mut histo[plane];
                    let shift = (3 - plane) * 8;
                    for dy in 0..rh {
                        let row = &buf[(ry0 + dy) * stride + rx0..][..rw];
                        for &argb in row {
                            h[((argb >> shift) & 0xff) as usize] = 0;
                        }
                    }
                }
            }
        }
    }
}

/// Update active channel histograms from a slice of ARGB residuals (libwebp 56804941c).
/// Layout: [alpha_0..255, red_0..255, green_0..255, blue_0..255].
#[inline]
fn update_histo_slice(histo: &mut [[u32; 256]; 4], residuals: &[u32], diff_mask: u8) {
    match diff_mask {
        0xf => {
            for &argb in residuals {
                histo[0][(argb >> 24) as usize] += 1;
                histo[1][((argb >> 16) & 0xff) as usize] += 1;
                histo[2][((argb >> 8) & 0xff) as usize] += 1;
                histo[3][(argb & 0xff) as usize] += 1;
            }
        }
        // Opaque RGB images (the common case): single pass over residuals
        // instead of 3 separate plane loops.
        0xe => {
            for &argb in residuals {
                histo[1][((argb >> 16) & 0xff) as usize] += 1;
                histo[2][((argb >> 8) & 0xff) as usize] += 1;
                histo[3][(argb & 0xff) as usize] += 1;
            }
        }
        _ => {
            for plane in 0..4 {
                if (diff_mask >> plane) & 1 != 0 {
                    let h = &mut histo[plane];
                    let shift = (3 - plane) * 8;
                    for &argb in residuals {
                        h[((argb >> shift) & 0xff) as usize] += 1;
                    }
                }
            }
        }
    }
}

/// Zero active planes densely (`memset`). Faster than walking `residuals`
/// whenever a tile has more than ~128 pixels.
#[inline]
fn clear_histo_dense(histo: &mut [[u32; 256]; 4], diff_mask: u8) {
    match diff_mask {
        0xf => histo.fill([0u32; 256]),
        0xe => {
            histo[1].fill(0);
            histo[2].fill(0);
            histo[3].fill(0);
        }
        _ => {
            for plane in 0..4 {
                if (diff_mask >> plane) & 1 != 0 {
                    histo[plane].fill(0);
                }
            }
        }
    }
}

/// Re-zero touched entries on active planes only.
/// Uses dense `fill(0)` for medium/large tiles (`>= 128` pixels, where clearing
/// 3-4 KB sequentially via SIMD stores beats random byte-extracted stores) and
/// sparse residual-guided clearing for fine `4x4`/`8x8` tiles.
#[inline]
fn clear_histo_slice(histo: &mut [[u32; 256]; 4], residuals: &[u32], diff_mask: u8) {
    if residuals.len() >= 128 {
        clear_histo_dense(histo, diff_mask);
        return;
    }
    match diff_mask {
        0xf => {
            for &argb in residuals {
                histo[0][(argb >> 24) as usize] = 0;
                histo[1][((argb >> 16) & 0xff) as usize] = 0;
                histo[2][((argb >> 8) & 0xff) as usize] = 0;
                histo[3][(argb & 0xff) as usize] = 0;
            }
        }
        0xe => {
            for &argb in residuals {
                histo[1][((argb >> 16) & 0xff) as usize] = 0;
                histo[2][((argb >> 8) & 0xff) as usize] = 0;
                histo[3][(argb & 0xff) as usize] = 0;
            }
        }
        _ => {
            for plane in 0..4 {
                if (diff_mask >> plane) & 1 != 0 {
                    let h = &mut histo[plane];
                    let shift = (3 - plane) * 8;
                    for &argb in residuals {
                        h[((argb >> shift) & 0xff) as usize] = 0;
                    }
                }
            }
        }
    }
}

/// Score a predictor mode using entropy + bias + spatial coherence.
/// Matching libwebp's PredictionCostSpatialHistogram (56804941c).
fn prediction_cost_spatial_histogram(
    accumulated: &[AccumulatedHisto; 4],
    tile: &[[u32; 256]; 4],
    mode: u8,
    left_mode: u8,
    above_mode: u8,
    diff_mask: u8,
    sum_slog2: u64,
) -> i64 {
    let mut retval: i64 = 0;
    for i in 0..4 {
        if (diff_mask >> i) & 1 != 0 {
            retval += prediction_cost_bias_const(&tile[i], 1, &SPATIAL_BIAS_WEIGHTS);
            retval += accumulated[i].combined_entropy_with_sum(&tile[i], sum_slog2) as i64;
        }
    }
    if mode == left_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    if mode == above_mode {
        retval -= SPATIAL_PREDICTOR_BIAS;
    }
    retval
}

/// Cross-color prediction cost (matching libwebp's PredictionCostCrossColor).
fn prediction_cost_cross_color(
    accumulated: &AccumulatedHisto,
    counts: &[u32; 256],
    sum_slog2: u64,
) -> i64 {
    accumulated.combined_entropy_with_sum(counts, sum_slog2) as i64
        + prediction_cost_bias_const(counts, 3, &CROSS_COLOR_BIAS_WEIGHTS)
}

/// Collect histogram of transformed red values for a tile.
fn collect_color_red_transforms(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    incant!(
        collect_color_red_impl(
            argb,
            width,
            start_x,
            start_y,
            end_x,
            end_y,
            green_to_red,
            histo
        ),
        [v4, v3, neon, wasm128, scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn collect_color_red_impl_v4(
    _token: X64V4Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    let g2r = green_to_red as i8;
    let v_g2r = _mm512_set1_epi16(i16::from(g2r));
    let mask_ff = _mm512_set1_epi32(0xff);
    let mut tmp = [0u32; 16];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !15;
        while x < simd_len {
            let p = simd_mem::_mm512_loadu_si512(row[x..].first_chunk::<16>().unwrap());
            let g_i16 = _mm512_srai_epi16::<8>(p);
            let delta = _mm512_srai_epi16::<5>(_mm512_mullo_epi16(g_i16, v_g2r));
            let r_even = _mm512_srli_epi32::<16>(p);
            let out = _mm512_and_si512(_mm512_sub_epi16(r_even, delta), mask_ff);
            simd_mem::_mm512_storeu_si512(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 16;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let new_red = (pixel >> 16) as i32 - color_transform_delta(g2r, green);
            histo[(new_red & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn collect_color_red_impl_v3(
    _token: X64V3Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    let g2r = green_to_red as i8;
    let v_g2r = _mm256_set1_epi16(i16::from(g2r));
    let mask_ff = _mm256_set1_epi32(0xff);
    let mut tmp = [0u32; 8];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !7;
        while x < simd_len {
            let p = simd_mem::_mm256_loadu_si256(row[x..].first_chunk::<8>().unwrap());
            // Even i16 lanes hold green sign-extended to i16; |g * g2r| <= 16384 fits i16.
            let g_i16 = _mm256_srai_epi16(p, 8);
            let delta = _mm256_srai_epi16(_mm256_mullo_epi16(g_i16, v_g2r), 5);
            let r_even = _mm256_srli_epi32(p, 16);
            let out = _mm256_and_si256(_mm256_sub_epi16(r_even, delta), mask_ff);
            simd_mem::_mm256_storeu_si256(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 8;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let new_red = (pixel >> 16) as i32 - color_transform_delta(g2r, green);
            histo[(new_red & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn collect_color_red_impl_neon(
    _token: NeonToken,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    let g2r = green_to_red as i8;
    let v_g2r = vdupq_n_s16(i16::from(g2r));
    let mask_ff = vdupq_n_u32(0xff);
    let mut tmp = [0u32; 4];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !3;
        while x < simd_len {
            let p = simd_mem::vld1q_u32(row[x..].first_chunk::<4>().unwrap());
            let g_i16 = vshrq_n_s16::<8>(vreinterpretq_s16_u32(p));
            let delta = vshrq_n_s16::<5>(vmulq_s16(g_i16, v_g2r));
            let r_even = vreinterpretq_s16_u32(vshrq_n_u32::<16>(p));
            let out = vandq_u32(vreinterpretq_u32_s16(vsubq_s16(r_even, delta)), mask_ff);
            simd_mem::vst1q_u32(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 4;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let new_red = (pixel >> 16) as i32 - color_transform_delta(g2r, green);
            histo[(new_red & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn collect_color_red_impl_wasm128(
    _token: Wasm128Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    let g2r = green_to_red as i8;
    let v_g2r = i16x8_splat(i16::from(g2r));
    let mask_ff = u32x4_splat(0xff);
    let mut tmp = [0u32; 4];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !3;
        while x < simd_len {
            let p = simd_mem::v128_load(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(
                row[x..].first_chunk::<4>().unwrap(),
            ));
            let g_i16 = i16x8_shr(p, 8);
            let delta = i16x8_shr(i16x8_mul(g_i16, v_g2r), 5);
            let r_even = u32x4_shr(p, 16);
            let out = v128_and(i16x8_sub(r_even, delta), mask_ff);
            simd_mem::v128_store(bytemuck::cast_mut::<[u32; 4], [u8; 16]>(&mut tmp), out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 4;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let new_red = (pixel >> 16) as i32 - color_transform_delta(g2r, green);
            histo[(new_red & 0xff) as usize] += 1;
        }
    }
}

fn collect_color_red_impl_scalar(
    _token: ScalarToken,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_red: u8,
    histo: &mut [u32; 256],
) {
    let g2r = green_to_red as i8;
    for y in start_y..end_y {
        for &pixel in &argb[y * width + start_x..y * width + end_x] {
            let green = (pixel >> 8) as u8 as i8;
            let new_red = (pixel >> 16) as i32 - color_transform_delta(g2r, green);
            histo[(new_red & 0xff) as usize] += 1;
        }
    }
}

/// Collect histogram of transformed blue values for a tile.
fn collect_color_blue_transforms(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    incant!(
        collect_color_blue_impl(
            argb,
            width,
            start_x,
            start_y,
            end_x,
            end_y,
            green_to_blue,
            red_to_blue,
            histo
        ),
        [v4, v3, neon, wasm128, scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn collect_color_blue_impl_v4(
    _token: X64V4Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    let g2b = green_to_blue as i8;
    let r2b = red_to_blue as i8;
    let v_g2b = _mm512_set1_epi16(i16::from(g2b));
    let v_r2b = _mm512_set1_epi16(i16::from(r2b));
    let mask_ff = _mm512_set1_epi32(0xff);
    let mut tmp = [0u32; 16];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !15;
        while x < simd_len {
            let p = simd_mem::_mm512_loadu_si512(row[x..].first_chunk::<16>().unwrap());
            let g_i16 = _mm512_srai_epi16::<8>(p);
            let r_i16 = _mm512_srai_epi32::<24>(_mm512_slli_epi32::<8>(p));
            let delta_g = _mm512_srai_epi16::<5>(_mm512_mullo_epi16(g_i16, v_g2b));
            let delta_r = _mm512_srai_epi16::<5>(_mm512_mullo_epi16(r_i16, v_r2b));
            let out = _mm512_and_si512(
                _mm512_sub_epi16(_mm512_sub_epi16(p, delta_g), delta_r),
                mask_ff,
            );
            simd_mem::_mm512_storeu_si512(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 16;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let red = (pixel >> 16) as u8 as i8;
            let mut new_blue = pixel as i32 & 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            histo[(new_blue & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn collect_color_blue_impl_v3(
    _token: X64V3Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    let g2b = green_to_blue as i8;
    let r2b = red_to_blue as i8;
    let v_g2b = _mm256_set1_epi16(i16::from(g2b));
    let v_r2b = _mm256_set1_epi16(i16::from(r2b));
    let mask_ff = _mm256_set1_epi32(0xff);
    let mut tmp = [0u32; 8];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !7;
        while x < simd_len {
            let p = simd_mem::_mm256_loadu_si256(row[x..].first_chunk::<8>().unwrap());
            let g_i16 = _mm256_srai_epi16(p, 8);
            let r_i16 = _mm256_srai_epi32(_mm256_slli_epi32(p, 8), 24);
            let delta_g = _mm256_srai_epi16(_mm256_mullo_epi16(g_i16, v_g2b), 5);
            let delta_r = _mm256_srai_epi16(_mm256_mullo_epi16(r_i16, v_r2b), 5);
            let out = _mm256_and_si256(
                _mm256_sub_epi16(_mm256_sub_epi16(p, delta_g), delta_r),
                mask_ff,
            );
            simd_mem::_mm256_storeu_si256(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 8;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let red = (pixel >> 16) as u8 as i8;
            let mut new_blue = pixel as i32 & 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            histo[(new_blue & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[arcane]
fn collect_color_blue_impl_neon(
    _token: NeonToken,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    let g2b = green_to_blue as i8;
    let r2b = red_to_blue as i8;
    let v_g2b = vdupq_n_s16(i16::from(g2b));
    let v_r2b = vdupq_n_s16(i16::from(r2b));
    let mask_ff = vdupq_n_u32(0xff);
    let mut tmp = [0u32; 4];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !3;
        while x < simd_len {
            let p = simd_mem::vld1q_u32(row[x..].first_chunk::<4>().unwrap());
            let g_i16 = vshrq_n_s16::<8>(vreinterpretq_s16_u32(p));
            let r_i16 = vreinterpretq_s16_s32(vshrq_n_s32::<24>(vreinterpretq_s32_u32(
                vshlq_n_u32::<8>(p),
            )));
            let delta_g = vshrq_n_s16::<5>(vmulq_s16(g_i16, v_g2b));
            let delta_r = vshrq_n_s16::<5>(vmulq_s16(r_i16, v_r2b));
            let sub = vsubq_s16(vsubq_s16(vreinterpretq_s16_u32(p), delta_g), delta_r);
            let out = vandq_u32(vreinterpretq_u32_s16(sub), mask_ff);
            simd_mem::vst1q_u32(&mut tmp, out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 4;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let red = (pixel >> 16) as u8 as i8;
            let mut new_blue = pixel as i32 & 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            histo[(new_blue & 0xff) as usize] += 1;
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn collect_color_blue_impl_wasm128(
    _token: Wasm128Token,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    let g2b = green_to_blue as i8;
    let r2b = red_to_blue as i8;
    let v_g2b = i16x8_splat(i16::from(g2b));
    let v_r2b = i16x8_splat(i16::from(r2b));
    let mask_ff = u32x4_splat(0xff);
    let mut tmp = [0u32; 4];

    for y in start_y..end_y {
        let row = &argb[y * width + start_x..y * width + end_x];
        let mut x = 0usize;
        let simd_len = row.len() & !3;
        while x < simd_len {
            let p = simd_mem::v128_load(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(
                row[x..].first_chunk::<4>().unwrap(),
            ));
            let g_i16 = i16x8_shr(p, 8);
            let r_i16 = i32x4_shr(i32x4_shl(p, 8), 24);
            let delta_g = i16x8_shr(i16x8_mul(g_i16, v_g2b), 5);
            let delta_r = i16x8_shr(i16x8_mul(r_i16, v_r2b), 5);
            let out = v128_and(i16x8_sub(i16x8_sub(p, delta_g), delta_r), mask_ff);
            simd_mem::v128_store(bytemuck::cast_mut::<[u32; 4], [u8; 16]>(&mut tmp), out);
            for &v in &tmp {
                histo[(v & 0xff) as usize] += 1;
            }
            x += 4;
        }
        for &pixel in &row[x..] {
            let green = (pixel >> 8) as u8 as i8;
            let red = (pixel >> 16) as u8 as i8;
            let mut new_blue = pixel as i32 & 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            histo[(new_blue & 0xff) as usize] += 1;
        }
    }
}

fn collect_color_blue_impl_scalar(
    _token: ScalarToken,
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    green_to_blue: u8,
    red_to_blue: u8,
    histo: &mut [u32; 256],
) {
    let g2b = green_to_blue as i8;
    let r2b = red_to_blue as i8;
    for y in start_y..end_y {
        for &pixel in &argb[y * width + start_x..y * width + end_x] {
            let green = (pixel >> 8) as u8 as i8;
            let red = (pixel >> 16) as u8 as i8;
            let mut new_blue = pixel as i32 & 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            histo[(new_blue & 0xff) as usize] += 1;
        }
    }
}

/// Cost of a green_to_red transform on a tile (matching libwebp).
fn get_prediction_cost_red(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    prev_x: &CrossColorMultipliers,
    prev_y: &CrossColorMultipliers,
    green_to_red: u8,
    accumulated_red_histo: &AccumulatedHisto,
    sum_slog2: u64,
) -> i64 {
    let mut histo = [0u32; 256];
    collect_color_red_transforms(
        argb,
        width,
        start_x,
        start_y,
        end_x,
        end_y,
        green_to_red,
        &mut histo,
    );
    let mut cur_diff = prediction_cost_cross_color(accumulated_red_histo, &histo, sum_slog2);
    if green_to_red == prev_x.green_to_red {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if green_to_red == prev_y.green_to_red {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if green_to_red == 0 {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    cur_diff
}

/// Cost of green_to_blue + red_to_blue transform on a tile (matching libwebp).
#[allow(clippy::too_many_arguments)]
fn get_prediction_cost_blue(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    prev_x: &CrossColorMultipliers,
    prev_y: &CrossColorMultipliers,
    green_to_blue: u8,
    red_to_blue: u8,
    accumulated_blue_histo: &AccumulatedHisto,
    sum_slog2: u64,
) -> i64 {
    let mut histo = [0u32; 256];
    collect_color_blue_transforms(
        argb,
        width,
        start_x,
        start_y,
        end_x,
        end_y,
        green_to_blue,
        red_to_blue,
        &mut histo,
    );
    let mut cur_diff = prediction_cost_cross_color(accumulated_blue_histo, &histo, sum_slog2);
    if green_to_blue == prev_x.green_to_blue {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if green_to_blue == prev_y.green_to_blue {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if red_to_blue == prev_x.red_to_blue {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if red_to_blue == prev_y.red_to_blue {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if green_to_blue == 0 {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    if red_to_blue == 0 {
        cur_diff -= 3i64 << LOG_2_PRECISION_BITS;
    }
    cur_diff
}

/// Coarse-to-fine 1D search for best green_to_red (matching libwebp).
fn get_best_green_to_red(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    prev_x: &CrossColorMultipliers,
    prev_y: &CrossColorMultipliers,
    quality: u8,
    accumulated_red_histo: &AccumulatedHisto,
) -> u8 {
    let max_iters = 4 + ((7 * quality as i32) >> 8); // range [4..6]
    let tile_len = ((end_x - start_x) * (end_y - start_y)) as u32;
    let sum_slog2 = fast_slog2(tile_len) + fast_slog2(tile_len + accumulated_red_histo.sum);
    let mut green_to_red_best: i32 = 0;
    let mut best_diff = get_prediction_cost_red(
        argb,
        width,
        start_x,
        start_y,
        end_x,
        end_y,
        prev_x,
        prev_y,
        0,
        accumulated_red_histo,
        sum_slog2,
    );

    for iter in 0..max_iters {
        let delta: i32 = 32 >> iter;
        for &offset in &[-delta, delta] {
            let green_to_red_cur = offset + green_to_red_best;
            let cur_diff = get_prediction_cost_red(
                argb,
                width,
                start_x,
                start_y,
                end_x,
                end_y,
                prev_x,
                prev_y,
                green_to_red_cur as u8,
                accumulated_red_histo,
                sum_slog2,
            );
            if cur_diff < best_diff {
                best_diff = cur_diff;
                green_to_red_best = green_to_red_cur;
            }
        }
    }
    (green_to_red_best & 0xff) as u8
}

/// Coarse-to-fine 2D 8-axis search for best green_to_blue + red_to_blue (matching libwebp).
fn get_best_green_red_to_blue(
    argb: &[u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    prev_x: &CrossColorMultipliers,
    prev_y: &CrossColorMultipliers,
    quality: u8,
    accumulated_blue_histo: &AccumulatedHisto,
) -> (u8, u8) {
    const OFFSETS: [[i8; 2]; 8] = [
        [0, -1],
        [0, 1],
        [-1, 0],
        [1, 0],
        [-1, -1],
        [-1, 1],
        [1, -1],
        [1, 1],
    ];
    // Must stay positive and non-increasing: skip_delta below assumes a value
    // never recurs once a smaller one has been tried, and uses -1 as "none".
    const DELTA_LUT: [i32; 7] = [16, 16, 8, 4, 2, 2, 2];
    let iters = if quality < 25 {
        1
    } else if quality > 50 {
        7
    } else {
        4
    };
    let tile_len = ((end_x - start_x) * (end_y - start_y)) as u32;
    let sum_slog2 = fast_slog2(tile_len) + fast_slog2(tile_len + accumulated_blue_histo.sum);

    let mut green_to_blue_best: i32 = 0;
    let mut red_to_blue_best: i32 = 0;
    // The delta that just found nothing, if any: repeating it would re-probe
    // the same eight points around the same centre (libwebp c410d1d73).
    let mut skip_delta: i32 = -1;
    let mut best_diff = get_prediction_cost_blue(
        argb,
        width,
        start_x,
        start_y,
        end_x,
        end_y,
        prev_x,
        prev_y,
        0,
        0,
        accumulated_blue_histo,
        sum_slog2,
    );

    for iter in 0..iters {
        let delta = DELTA_LUT[iter as usize];
        if delta == skip_delta {
            continue;
        }
        skip_delta = delta;
        for (axis, offset) in OFFSETS.iter().enumerate() {
            let green_to_blue_cur = offset[0] as i32 * delta + green_to_blue_best;
            let red_to_blue_cur = offset[1] as i32 * delta + red_to_blue_best;
            let cur_diff = get_prediction_cost_blue(
                argb,
                width,
                start_x,
                start_y,
                end_x,
                end_y,
                prev_x,
                prev_y,
                green_to_blue_cur as u8,
                red_to_blue_cur as u8,
                accumulated_blue_histo,
                sum_slog2,
            );
            if cur_diff < best_diff {
                best_diff = cur_diff;
                green_to_blue_best = green_to_blue_cur;
                red_to_blue_best = red_to_blue_cur;
                skip_delta = -1;
            }
            // For low quality, only axis-aligned (first 4 directions)
            if quality < 25 && axis == 3 {
                break;
            }
        }
        if delta == 2 && green_to_blue_best == 0 && red_to_blue_best == 0 {
            break;
        }
    }

    (
        (green_to_blue_best & 0xff) as u8,
        (red_to_blue_best & 0xff) as u8,
    )
}

/// Apply cross-color transform to decorrelate color channels.
///
/// Uses libwebp's entropy-based coarse-to-fine search with accumulated
/// histograms and spatial consistency bonuses.
///
/// Forward transform (encoding):
///   new_R = (R - green_to_red * G_signed / 32) & 0xFF
///   new_B = (B - green_to_blue * G_signed / 32 - red_to_blue * R_orig_signed / 32) & 0xFF
///
/// The multiplier data is stored as a sub-image where:
///   blue channel  = green_to_red
///   green channel = green_to_blue
///   red channel   = red_to_blue
///   alpha         = 0xFF
pub fn apply_cross_color_transform(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    transform_bits: u8,
    quality: u8,
) -> Vec<u32> {
    apply_cross_color_transform_with_stop(
        pixels,
        width,
        height,
        transform_bits,
        quality,
        &enough::Unstoppable,
    )
    .expect("Unstoppable never stops")
}

pub(crate) fn apply_cross_color_transform_with_stop(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    transform_bits: u8,
    quality: u8,
    stop: &dyn enough::Stop,
) -> Result<Vec<u32>, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let block_size = 1usize << transform_bits;
    let tiles_x = subsample_size(width as u32, transform_bits) as usize;
    let tiles_y = subsample_size(height as u32, transform_bits) as usize;

    let mut transform_data = vec![0u32; tiles_x * tiles_y];
    let mut accumulated_red_histo = AccumulatedHisto::new_boxed();
    let mut accumulated_blue_histo = AccumulatedHisto::new_boxed();
    let mut delta_red = [0u32; 256];
    let mut delta_blue = [0u32; 256];

    let mut prev_x = CrossColorMultipliers::default();
    let mut prev_y = CrossColorMultipliers::default();

    for ty in 0..tiles_y {
        // One tile row covers >= 2^transform_bits image rows.
        stop.check()?;
        for tx in 0..tiles_x {
            let start_x = tx * block_size;
            let start_y = ty * block_size;
            let end_x = (start_x + block_size).min(width);
            let end_y = (start_y + block_size).min(height);

            // Get prev_y from tile above
            if ty != 0 {
                let above_code = transform_data[(ty - 1) * tiles_x + tx];
                prev_y.green_to_red = above_code as u8;
                prev_y.green_to_blue = (above_code >> 8) as u8;
                prev_y.red_to_blue = (above_code >> 16) as u8;
            }

            // Find best green_to_red
            let best_g2r = get_best_green_to_red(
                pixels,
                width,
                start_x,
                start_y,
                end_x,
                end_y,
                &prev_x,
                &prev_y,
                quality,
                &accumulated_red_histo,
            );

            // Find best green_to_blue + red_to_blue
            let (best_g2b, best_r2b) = get_best_green_red_to_blue(
                pixels,
                width,
                start_x,
                start_y,
                end_x,
                end_y,
                &prev_x,
                &prev_y,
                quality,
                &accumulated_blue_histo,
            );

            prev_x = CrossColorMultipliers {
                green_to_red: best_g2r,
                green_to_blue: best_g2b,
                red_to_blue: best_r2b,
            };

            // Store as sub-image pixel (MultipliersToColorCode)
            let color_code = 0xFF000000u32
                | ((best_r2b as u32) << 16)
                | ((best_g2b as u32) << 8)
                | (best_g2r as u32);
            transform_data[ty * tiles_x + tx] = color_code;

            // Apply forward transform to this tile
            apply_cross_color_tile(pixels, width, start_x, start_y, end_x, end_y, &prev_x);

            // Gather accumulated histogram data (matching libwebp's skip logic)
            for y in start_y..end_y {
                for x in start_x..end_x {
                    let ix = y * width + x;
                    let pix = pixels[ix];
                    // Skip repeated pixels (handled by backward references)
                    if ix >= 2 && pix == pixels[ix - 2] && pix == pixels[ix - 1] {
                        continue;
                    }
                    if ix >= width + 2
                        && pixels[ix - 2] == pixels[ix - width - 2]
                        && pixels[ix - 1] == pixels[ix - width - 1]
                        && pix == pixels[ix - width]
                    {
                        continue;
                    }
                    delta_red[((pix >> 16) & 0xff) as usize] += 1;
                    delta_blue[(pix & 0xff) as usize] += 1;
                }
            }
            accumulated_red_histo.merge_and_clear(&mut delta_red);
            accumulated_blue_histo.merge_and_clear(&mut delta_blue);
        }
    }

    Ok(transform_data)
}

/// Apply cross-color forward transform to a single tile (matching libwebp's VP8LTransformColor_C).
///
/// On x86/x86_64 with SIMD, processes 4 pixels at a time with SSE2,
/// matching libwebp's TransformColor_SSE2.
#[inline]
fn apply_cross_color_tile(
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    incant!(
        apply_cross_color_tile_impl(pixels, width, start_x, start_y, end_x, end_y, m),
        [v1, neon, wasm128, scalar]
    );
}

/// Scalar cross-color tile transform.
fn apply_cross_color_tile_impl_scalar(
    _token: ScalarToken,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    let g2r = m.green_to_red as i8;
    let g2b = m.green_to_blue as i8;
    let r2b = m.red_to_blue as i8;

    for y in start_y..end_y {
        for x in start_x..end_x {
            let idx = y * width + x;
            let argb = pixels[idx];
            let green = (argb >> 8) as u8 as i8;
            let red = (argb >> 16) as u8 as i8;
            let mut new_red = (red as i32) & 0xff;
            let mut new_blue = argb as i32 & 0xff;
            new_red -= color_transform_delta(g2r, green);
            new_red &= 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            new_blue &= 0xff;
            pixels[idx] = (argb & 0xff00ff00u32) | ((new_red as u32) << 16) | (new_blue as u32);
        }
    }
}

/// Pre-shift multiplier to 16-bit for mulhi_epi16 (matching libwebp's CST_5b macro).
/// The multiplier is treated as a signed 3.5 fixed-point value, pre-shifted so that
/// mulhi_epi16 produces (color * multiplier) >> 5.
#[cfg(target_arch = "x86_64")]
#[inline]
fn cst_5b(x: u8) -> i16 {
    // Equivalent to C's: (((int16_t)((uint16_t)(X) << 8)) >> 5)
    (((x as u16) << 8) as i16) >> 5
}

/// Generic cross-color tile transform with 4-pixel unrolling for autovectorization.
///
/// For each pixel: new_R = R - (g2r * G) >> 5, new_B = B - (g2b * G) >> 5 - (r2b * R_orig) >> 5.
/// Note: encoder uses ORIGINAL red for blue correction (decoder uses corrected R').
///
/// Takes a `U8x16Backend` token for type consistency with the archmage dispatch
/// pattern (matching `apply_subtract_green_generic`), though the implementation uses
/// scalar 4-pixel unrolling since magetypes lacks widening i8→i16 multiply.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
#[inline(always)]
fn apply_cross_color_tile_generic<T: magetypes::simd::backends::U8x16Backend>(
    _token: T,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    let g2r = m.green_to_red as i8 as i32;
    let g2b = m.green_to_blue as i8 as i32;
    let r2b = m.red_to_blue as i8 as i32;
    let tile_width = end_x - start_x;

    for y in start_y..end_y {
        let row_start = y * width + start_x;
        let row = &mut pixels[row_start..row_start + tile_width];

        // Process 4 pixels at a time for autovectorization
        let (chunks, tail) = row.as_chunks_mut::<4>();
        for chunk in chunks {
            for px in chunk.iter_mut() {
                let argb = *px;
                let green = (argb >> 8) as u8 as i8 as i32;
                let red = (argb >> 16) as u8 as i8 as i32;
                let new_red = (((argb >> 16) as i32 & 0xff) - ((g2r * green) >> 5)) & 0xff;
                let new_blue =
                    ((argb as i32 & 0xff) - ((g2b * green) >> 5) - ((r2b * red) >> 5)) & 0xff;
                *px = (argb & 0xff00ff00u32) | ((new_red as u32) << 16) | (new_blue as u32);
            }
        }

        // Scalar tail
        for px in tail {
            let argb = *px;
            let green = (argb >> 8) as u8 as i8 as i32;
            let red = (argb >> 16) as u8 as i8 as i32;
            let new_red = (((argb >> 16) as i32 & 0xff) - ((g2r * green) >> 5)) & 0xff;
            let new_blue =
                ((argb as i32 & 0xff) - ((g2b * green) >> 5) - ((r2b * red) >> 5)) & 0xff;
            *px = (argb & 0xff00ff00u32) | ((new_red as u32) << 16) | (new_blue as u32);
        }
    }
}

/// NEON cross-color tile: calls generic implementation (matching apply_subtract_green pattern).
#[cfg(target_arch = "aarch64")]
fn apply_cross_color_tile_impl_neon(
    token: NeonToken,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    apply_cross_color_tile_generic(token, pixels, width, start_x, start_y, end_x, end_y, m);
}

/// WASM128 cross-color tile: calls generic implementation.
#[cfg(target_arch = "wasm32")]
fn apply_cross_color_tile_impl_wasm128(
    token: Wasm128Token,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    apply_cross_color_tile_generic(token, pixels, width, start_x, start_y, end_x, end_y, m);
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn apply_cross_color_tile_impl_v1(
    _token: X64V1Token,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    apply_cross_color_tile_sse2(_token, pixels, width, start_x, start_y, end_x, end_y, m);
}

/// SSE2 cross-color transform matching libwebp's TransformColor_SSE2.
///
/// Processes 4 pixels at a time. For each pixel:
///   new_R = R - (green_to_red * G_signed) >> 5
///   new_B = B - (green_to_blue * G_signed) >> 5 - (red_to_blue * R_orig_signed) >> 5
/// A and G channels are preserved.
#[cfg(target_arch = "x86_64")]
#[rite]
fn apply_cross_color_tile_sse2(
    _token: X64V1Token,
    pixels: &mut [u32],
    width: usize,
    start_x: usize,
    start_y: usize,
    end_x: usize,
    end_y: usize,
    m: &CrossColorMultipliers,
) {
    // Pre-compute SIMD constants matching libwebp's MK_CST_16 pattern
    // mults_rb: packed [green_to_red(hi16), green_to_blue(lo16)] for mulhi_epi16
    let g2r_cst = cst_5b(m.green_to_red);
    let g2b_cst = cst_5b(m.green_to_blue);
    let r2b_cst = cst_5b(m.red_to_blue);

    let mults_rb_val = ((g2r_cst as u16 as u32) << 16) | (g2b_cst as u16 as u32);
    let mults_rb = _mm_set1_epi32(mults_rb_val as i32);
    let mults_b2_val = (r2b_cst as u16 as u32) << 16;
    let mults_b2 = _mm_set1_epi32(mults_b2_val as i32);
    let mask_ag = _mm_set1_epi32(0xff00ff00u32 as i32);
    let mask_rb = _mm_set1_epi32(0x00ff00ff_i32);

    let tile_width = end_x - start_x;

    for y in start_y..end_y {
        let row_start = y * width + start_x;
        let row = &mut pixels[row_start..row_start + tile_width];

        let mut x = 0;
        while x + 4 <= tile_width {
            let chunk = row[x..].first_chunk_mut::<4>().unwrap();
            let inp = simd_mem::_mm_loadu_si128(&*chunk);

            // A = (inp & mask_ag): extract alpha and green bytes [a 0 g 0]
            let a_val = _mm_and_si128(inp, mask_ag);

            // Shuffle green to both 16-bit positions: [g 0 g 0] per pixel
            let b_val = _mm_shufflelo_epi16(a_val, 0xA0); // _MM_SHUFFLE(2,2,0,0)
            let c_val = _mm_shufflehi_epi16(b_val, 0xA0);

            // D = mulhi(green_spread, mults_rb): [x dr x db1] per pixel
            let d_val = _mm_mulhi_epi16(c_val, mults_rb);

            // E = inp << 8 as epi16: [r 0 b 0] (original red/blue in high bytes)
            let e_val = _mm_slli_epi16(inp, 8);

            // F = mulhi(E, mults_b2): [x db2 0 0] per pixel
            let f_val = _mm_mulhi_epi16(e_val, mults_b2);

            // G = F >> 16 as epi32: shift red_to_blue contribution to blue position
            let g_val = _mm_srli_epi32(f_val, 16);

            // H = D + G: combine both blue contributions with red contribution
            let h_val = _mm_add_epi8(g_val, d_val);

            // I = H & mask_rb: keep only the delta bytes in R and B positions
            let i_val = _mm_and_si128(h_val, mask_rb);

            // out = inp - I: subtract deltas from R and B
            let out = _mm_sub_epi8(inp, i_val);

            simd_mem::_mm_storeu_si128(chunk, out);
            x += 4;
        }

        // Scalar tail for remaining pixels
        let g2r = m.green_to_red as i8;
        let g2b = m.green_to_blue as i8;
        let r2b = m.red_to_blue as i8;
        while x < tile_width {
            let argb = row[x];
            let green = (argb >> 8) as u8 as i8;
            let red = (argb >> 16) as u8 as i8;
            let mut new_red = (red as i32) & 0xff;
            let mut new_blue = argb as i32 & 0xff;
            new_red -= color_transform_delta(g2r, green);
            new_red &= 0xff;
            new_blue -= color_transform_delta(g2b, green);
            new_blue -= color_transform_delta(r2b, red);
            new_blue &= 0xff;
            row[x] = (argb & 0xff00ff00u32) | ((new_red as u32) << 16) | (new_blue as u32);
            x += 1;
        }
    }
}

/// Simple predictor transform using only vertical prediction.
/// Used for quick encoding at lower quality levels.
pub fn apply_simple_predictor(pixels: &mut [u32], width: usize, height: usize) {
    // Process from bottom-right to top-left
    for y in (1..height).rev() {
        for x in (0..width).rev() {
            let idx = y * width + x;
            let top = pixels[(y - 1) * width + x];
            pixels[idx] = residual(pixels[idx], top);
        }
    }
    // First row: subtract left neighbor
    for x in (1..width).rev() {
        let left = pixels[x - 1];
        pixels[x] = residual(pixels[x], left);
    }
    // Top-left corner: subtract 0xff000000 (black with full alpha)
    pixels[0] = residual(pixels[0], 0xff000000);
}

/// Color indexing (palette) transform data.
pub struct ColorIndexTransform {
    pub palette: Vec<u32>,
}

/// Compute the xbits value for pixel packing based on palette size.
/// Returns: 3 (8 pixels/word) for <=2 colors, 2 (4/word) for <=4,
/// 1 (2/word) for <=16, 0 (no packing) otherwise.
pub fn palette_xbits(palette_size: usize) -> u8 {
    if palette_size <= 2 {
        3
    } else if palette_size <= 4 {
        2
    } else if palette_size <= 16 {
        1
    } else {
        0
    }
}

/// Compute distance between two palette colors for sorting.
/// Component distances are weighted 9x for RGB, 1x for alpha.
/// Matches libwebp's PaletteColorDistance.
fn palette_color_distance(col1: u32, col2: u32) -> u32 {
    let diff = sub_pixels_color(col1, col2);
    let component_distance = |v: u8| -> u32 { if v <= 128 { v as u32 } else { 256 - v as u32 } };
    let score = component_distance(diff as u8)
        + component_distance((diff >> 8) as u8)
        + component_distance((diff >> 16) as u8);
    score * 9 + component_distance((diff >> 24) as u8)
}

/// Subtract two pixels component-wise (wrapping). Same as sub_pixels below
/// but works on u32 directly.
fn sub_pixels_color(a: u32, b: u32) -> u32 {
    let aa = (a >> 24).wrapping_sub(b >> 24) & 0xff;
    let ar = ((a >> 16) & 0xff).wrapping_sub((b >> 16) & 0xff) & 0xff;
    let ag = ((a >> 8) & 0xff).wrapping_sub((b >> 8) & 0xff) & 0xff;
    let ab = (a & 0xff).wrapping_sub(b & 0xff) & 0xff;
    (aa << 24) | (ar << 16) | (ag << 8) | ab
}

/// Sort palette to minimize L1 deltas between consecutive entries.
/// Matches libwebp's PaletteSortMinimizeDeltas. Greedy nearest-neighbor ordering
/// weighted toward RGB channels over alpha.
fn palette_sort_minimize_deltas(palette_sorted: &[u32]) -> Vec<u32> {
    let num_colors = palette_sorted.len();
    let mut palette: Vec<u32> = palette_sorted.to_vec();

    // Check if palette already has monotonic deltas (no benefit to reorder)
    if !palette_has_non_monotonous_deltas(&palette) {
        return palette;
    }

    // For palettes > 17 colors, move 0 to the end (matching libwebp)
    if num_colors > 17 && palette[0] == 0 {
        let last = num_colors - 1;
        palette.swap(0, last);
    }

    // Greedy nearest-neighbor reordering (selection sort by distance)
    let mut predict = 0u32;
    #[allow(clippy::needless_range_loop)]
    for i in 0..num_colors {
        let mut best_ix = i;
        let mut best_score = u32::MAX;
        for k in i..num_colors {
            let cur_score = palette_color_distance(palette[k], predict);
            if best_score > cur_score {
                best_score = cur_score;
                best_ix = k;
            }
        }
        palette.swap(best_ix, i);
        predict = palette[i];
    }

    palette
}

/// Check if palette has non-monotonous deltas (both positive and negative
/// changes in the same component). If monotonous, no benefit to reorder.
/// Matches libwebp's PaletteHasNonMonotonousDeltas.
fn palette_has_non_monotonous_deltas(palette: &[u32]) -> bool {
    let mut predict = 0u32;
    let mut sign_found = 0u8;
    for &color in palette {
        let diff = sub_pixels_color(color, predict);
        let rd = ((diff >> 16) & 0xff) as u8;
        let gd = ((diff >> 8) & 0xff) as u8;
        let bd = (diff & 0xff) as u8;
        if rd != 0 {
            sign_found |= if rd < 0x80 { 1 } else { 2 };
        }
        if gd != 0 {
            sign_found |= if gd < 0x80 { 8 } else { 16 };
        }
        if bd != 0 {
            sign_found |= if bd < 0x80 { 64 } else { 128 };
        }
        predict = color;
    }
    (sign_found & (sign_found << 1)) != 0
}

/// Bundle multiple palette indices into packed pixels.
/// For palette_size <=2: 8 indices per pixel (1 bit each)
/// For palette_size <=4: 4 indices per pixel (2 bits each)
/// For palette_size <=16: 2 indices per pixel (4 bits each)
/// Matches libwebp's VP8LBundleColorMap_C.
pub fn bundle_color_map(pixels: &[u32], width: usize, xbits: u8) -> Vec<u32> {
    bundle_color_map_with_stop(pixels, width, xbits, &enough::Unstoppable)
        .expect("Unstoppable never stops")
}

pub(crate) fn bundle_color_map_with_stop(
    pixels: &[u32],
    width: usize,
    xbits: u8,
    stop: &dyn enough::Stop,
) -> Result<Vec<u32>, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    if xbits == 0 {
        // No packing needed - just ensure format is 0xff000000 | (idx << 8)
        let mut dst = Vec::with_capacity(pixels.len());
        for (i, &p) in pixels.iter().enumerate() {
            if i & (TRANSFORM_STOP_CHECK_PIXELS - 1) == 0 {
                stop.check()?;
            }
            dst.push(0xff000000 | ((argb_green(p) as u32) << 8));
        }
        return Ok(dst);
    }

    let bit_depth = 1u32 << (3 - xbits);
    let mask = (1usize << xbits) - 1;
    let packed_width = subsample_size(width as u32, xbits) as usize;
    let height = pixels.len() / width;
    let mut dst = Vec::with_capacity(packed_width * height);

    for y in 0..height {
        if y & (TRANSFORM_STOP_CHECK_ROWS - 1) == 0 {
            stop.check()?;
        }
        let row_start = y * width;
        let mut code = 0xff000000u32;
        for x in 0..width {
            let xsub = x & mask;
            if xsub == 0 {
                code = 0xff000000;
            }
            let idx = argb_green(pixels[row_start + x]) as u32;
            code |= idx << (8 + bit_depth * xsub as u32);
            if xsub == mask || x == width - 1 {
                dst.push(code);
            }
        }
    }

    Ok(dst)
}

impl ColorIndexTransform {
    /// Try to build a color index transform.
    /// Returns None if image has more than 256 colors.
    /// Palette is sorted to minimize deltas (default strategy).
    pub fn try_build(pixels: &[u32]) -> Option<Self> {
        Self::try_build_with_stop(pixels, &enough::Unstoppable).expect("Unstoppable never stops")
    }

    pub(crate) fn try_build_with_stop(
        pixels: &[u32],
        stop: &dyn enough::Stop,
    ) -> Result<Option<Self>, enough::StopReason> {
        // may_stop collapses Unstoppable: checks below are a None-test.
        let stop = stop.may_stop().then_some(stop);
        Self::try_build_with_sorting_with_stop(pixels, true, &stop)
    }

    /// Try to build a color index transform with a specific sorting strategy.
    /// `minimize_delta`: true = greedy nearest-neighbor, false = lexicographic.
    /// Returns None if image has more than 256 colors.
    pub fn try_build_with_sorting(pixels: &[u32], minimize_delta: bool) -> Option<Self> {
        Self::try_build_with_sorting_with_stop(pixels, minimize_delta, &enough::Unstoppable)
            .expect("Unstoppable never stops")
    }

    pub(crate) fn try_build_with_sorting_with_stop(
        pixels: &[u32],
        minimize_delta: bool,
        stop: &dyn enough::Stop,
    ) -> Result<Option<Self>, enough::StopReason> {
        // may_stop collapses Unstoppable: checks below are a None-test.
        let stop = stop.may_stop().then_some(stop);
        let mut seen = alloc::collections::BTreeSet::new();

        for (i, &pixel) in pixels.iter().enumerate() {
            if i & (TRANSFORM_STOP_CHECK_PIXELS - 1) == 0 {
                stop.check()?;
            }
            seen.insert(pixel);
            if seen.len() > 256 {
                return Ok(None);
            }
        }

        // BTreeSet iterates in sorted order (lexicographic on u32 = ARGB)
        let palette_sorted: Vec<u32> = seen.into_iter().collect();

        let palette = if minimize_delta {
            // Sort to minimize deltas for better delta encoding (matches libwebp kMinimizeDelta)
            palette_sort_minimize_deltas(&palette_sorted)
        } else {
            // Use lexicographic order directly
            palette_sorted
        };

        Ok(Some(Self { palette }))
    }

    /// Build from a pre-sorted palette (for multi-config testing).
    pub fn from_palette(palette: Vec<u32>) -> Self {
        Self { palette }
    }

    /// Get xbits value for pixel packing.
    pub fn xbits(&self) -> u8 {
        palette_xbits(self.palette.len())
    }

    /// Apply the transform: convert ARGB to palette indices in green channel.
    pub fn apply(&self, pixels: &mut [u32]) {
        self.apply_with_stop(pixels, &enough::Unstoppable)
            .expect("Unstoppable never stops")
    }

    pub(crate) fn apply_with_stop(
        &self,
        pixels: &mut [u32],
        stop: &dyn enough::Stop,
    ) -> Result<(), enough::StopReason> {
        // may_stop collapses Unstoppable: checks below are a None-test.
        let stop = stop.may_stop().then_some(stop);
        // Build reverse lookup using a hash map for fast lookups
        let mut lookup = alloc::collections::BTreeMap::new();
        for (i, &color) in self.palette.iter().enumerate() {
            lookup.insert(color, i as u8);
        }

        for (i, pixel) in pixels.iter_mut().enumerate() {
            if i & (TRANSFORM_STOP_CHECK_PIXELS - 1) == 0 {
                stop.check()?;
            }
            let idx = lookup[pixel];
            // Store index in green channel (A=0xff, R=0, G=idx, B=0)
            *pixel = make_argb(255, 0, idx, 0);
        }
        Ok(())
    }

    /// Apply the transform and bundle pixels into packed format.
    /// Returns the packed pixel buffer and the new (packed) width.
    pub fn apply_and_bundle(&self, pixels: &mut [u32], width: usize) -> (Vec<u32>, usize) {
        self.apply_and_bundle_with_stop(pixels, width, &enough::Unstoppable)
            .expect("Unstoppable never stops")
    }

    pub(crate) fn apply_and_bundle_with_stop(
        &self,
        pixels: &mut [u32],
        width: usize,
        stop: &dyn enough::Stop,
    ) -> Result<(Vec<u32>, usize), enough::StopReason> {
        // may_stop collapses Unstoppable: checks below are a None-test.
        let stop = stop.may_stop().then_some(stop);
        // First apply: convert ARGB to palette indices
        self.apply_with_stop(pixels, &stop)?;

        let xbits = self.xbits();
        if xbits == 0 {
            // No packing needed
            return Ok((pixels.to_vec(), width));
        }

        let packed_width = subsample_size(width as u32, xbits) as usize;
        let packed = bundle_color_map_with_stop(pixels, width, xbits, &stop)?;
        Ok((packed, packed_width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_subtract_green() {
        let mut pixels = vec![make_argb(255, 100, 50, 150)];
        apply_subtract_green(&mut pixels);

        let p = pixels[0];
        assert_eq!(argb_alpha(p), 255);
        assert_eq!(argb_red(p), 50); // 100 - 50
        assert_eq!(argb_green(p), 50); // unchanged
        assert_eq!(argb_blue(p), 100); // 150 - 50
    }

    #[test]
    fn test_average2() {
        let a = make_argb(100, 100, 100, 100);
        let b = make_argb(200, 200, 200, 200);
        let avg = average2(a, b);

        assert_eq!(argb_alpha(avg), 150);
        assert_eq!(argb_red(avg), 150);
        assert_eq!(argb_green(avg), 150);
        assert_eq!(argb_blue(avg), 150);
    }

    #[test]
    fn test_residual() {
        let pixel = make_argb(100, 50, 80, 200);
        let pred = make_argb(90, 60, 70, 150);
        let res = residual(pixel, pred);

        assert_eq!(argb_alpha(res), 10); // 100 - 90
        assert_eq!(argb_red(res), 246); // 50 - 60 = -10 = 246 (wrapping)
        assert_eq!(argb_green(res), 10); // 80 - 70
        assert_eq!(argb_blue(res), 50); // 200 - 150
    }

    #[test]
    fn test_color_index_small_palette() {
        let pixels = vec![
            make_argb(255, 255, 0, 0), // Red
            make_argb(255, 0, 255, 0), // Green
            make_argb(255, 255, 0, 0), // Red again
        ];

        let transform = ColorIndexTransform::try_build_with_stop(&pixels, &enough::Unstoppable)
            .unwrap()
            .unwrap();
        assert_eq!(transform.palette.len(), 2);
        assert_eq!(transform.xbits(), 3); // Can pack 8 per pixel
    }

    #[test]
    fn test_color_index_too_many_colors() {
        // Create 257 unique colors - use different channels to ensure uniqueness
        let pixels: Vec<u32> = (0..257)
            .map(|i| make_argb(255, (i % 256) as u8, (i / 256) as u8, 0))
            .collect();
        assert!(
            ColorIndexTransform::try_build_with_stop(&pixels, &enough::Unstoppable)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn test_palette_bundle_2_colors() {
        // 2-color palette: xbits=3, 8 pixels per packed pixel
        let indices: Vec<u32> = (0..16).map(|i| make_argb(255, 0, i & 1, 0)).collect();
        let bundled = bundle_color_map_with_stop(&indices, 16, 3, &enough::Unstoppable).unwrap();
        // 16 pixels / 8 per packed = 2 packed pixels
        assert_eq!(bundled.len(), 2);
        // First packed pixel: indices 0,1,0,1,0,1,0,1
        // Each in 1-bit slots at positions 8,9,10,11,12,13,14,15
        let first = bundled[0];
        assert_eq!(first & 0xff000000, 0xff000000); // alpha=255
    }

    #[test]
    fn test_palette_bundle_16_colors() {
        // 16-color palette: xbits=1, 2 pixels per packed pixel
        let indices: Vec<u32> = (0..8)
            .map(|i| make_argb(255, 0, (i * 3) & 0xf, 0))
            .collect();
        let bundled = bundle_color_map_with_stop(&indices, 8, 1, &enough::Unstoppable).unwrap();
        // 8 pixels / 2 per packed = 4 packed pixels
        assert_eq!(bundled.len(), 4);
    }

    #[test]
    fn test_palette_sort_minimize_deltas() {
        // Create palette with colors that should be reordered
        let sorted = vec![
            make_argb(255, 0, 0, 0),       // black
            make_argb(255, 128, 128, 128), // gray
            make_argb(255, 255, 0, 0),     // red
            make_argb(255, 255, 255, 255), // white
        ];
        let reordered = palette_sort_minimize_deltas(&sorted);
        // Should start from 0 (closest to predict=0), then pick nearest neighbors
        assert_eq!(reordered[0], make_argb(255, 0, 0, 0)); // black closest to 0
        assert_eq!(reordered.len(), 4);
    }

    #[test]
    fn test_predict_sub_tile_simd_matches_scalar() {
        // Test all 14 predictor modes across interior, border, odd, and wide tiles.
        let mut seed = 0x1234_5678u32;
        let width = 37usize;
        let height = 21usize;
        let mut pixels = Vec::with_capacity(width * height);
        for _ in 0..width * height {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            pixels.push(seed);
        }
        // Inject extreme edge values (0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff)
        let extremes = [0x0000_0000u32, 0xffff_ffff, 0x7f80_01fe, 0x807f_fe01];
        for (i, &v) in extremes.iter().enumerate() {
            pixels[width + 2 + i] = v;
            pixels[2 * width + 2 + i] = v ^ 0xffff_ffff;
        }

        let tiles = [
            (0, 0, 16, 16),
            (16, 0, 37, 16),
            (0, 16, 16, 21),
            (16, 16, 37, 21),
            (1, 1, 35, 19),
        ];
        for &(xs, ys, xe, ye) in &tiles {
            let len = (xe - xs) * (ye - ys);
            for &mode in &PredictorMode::all() {
                let mut expected = vec![0u32; len];
                predict_sub_tile_impl_scalar(
                    ScalarToken,
                    mode,
                    &pixels,
                    width,
                    xs,
                    ys,
                    xe,
                    ye,
                    &mut expected,
                );
                let mut got = vec![0u32; len];
                predict_sub_tile(mode, &pixels, width, xs, ys, xe, ye, &mut got);
                assert_eq!(
                    got, expected,
                    "predict_sub_tile mismatch for mode={mode:?} tile=({xs},{ys})..({xe},{ye})"
                );
            }
        }
    }

    #[test]
    fn test_collect_color_transforms_simd_matches_scalar() {
        let mut seed = 0xdead_beefu32;
        let width = 35usize;
        let height = 19usize;
        let mut pixels = Vec::with_capacity(width * height);
        for _ in 0..width * height {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            pixels.push(seed);
        }
        let mults = [0u8, 1, 32, 64, 127, 128, 192, 255];
        for &g2r in &mults {
            let mut h_scalar = [0u32; 256];
            let mut h_simd = [0u32; 256];
            collect_color_red_impl_scalar(
                ScalarToken,
                &pixels,
                width,
                3,
                2,
                34,
                18,
                g2r,
                &mut h_scalar,
            );
            collect_color_red_transforms(&pixels, width, 3, 2, 34, 18, g2r, &mut h_simd);
            assert_eq!(h_simd, h_scalar, "collect_color_red mismatch for g2r={g2r}");
        }
        for &g2b in &[0u8, 1, 127, 128, 255] {
            for &r2b in &[0u8, 1, 127, 128, 255] {
                let mut h_scalar = [0u32; 256];
                let mut h_simd = [0u32; 256];
                collect_color_blue_impl_scalar(
                    ScalarToken,
                    &pixels,
                    width,
                    3,
                    2,
                    34,
                    18,
                    g2b,
                    r2b,
                    &mut h_scalar,
                );
                collect_color_blue_transforms(&pixels, width, 3, 2, 34, 18, g2b, r2b, &mut h_simd);
                assert_eq!(
                    h_simd, h_scalar,
                    "collect_color_blue mismatch for g2b={g2b}, r2b={r2b}"
                );
            }
        }
    }

    #[test]
    fn test_accumulated_histo_combined_entropy_exact() {
        let mut acc = AccumulatedHisto::new_boxed();
        let mut seed = 0x9e37_79b9u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };

        // Incremental merges followed by sparse, single-bin, and dense probes.
        for step in 0..8 {
            let mut delta = [0u32; 256];
            for _ in 0..(16 << (step % 4)) {
                delta[(next() >> 24) as usize] += 1 + (next() & 7);
            }
            // Test every single bin position in isolation against current acc.
            if step == 3 {
                for pos in 0..256 {
                    let mut single = [0u32; 256];
                    single[pos] = 1 + (pos as u32 % 17);
                    assert_eq!(
                        acc.combined_entropy(&single),
                        combined_shannon_entropy(&single, &acc.counts),
                        "single-bin mismatch at pos={pos}"
                    );
                }
            }
            // Test sparse and dense tiles before merging.
            assert_eq!(
                acc.combined_entropy(&delta),
                combined_shannon_entropy(&delta, &acc.counts),
                "sparse mismatch at step={step}"
            );
            let mut large = [0u32; 256];
            for (i, slot) in large.iter_mut().enumerate() {
                if (i + step) % 3 == 0 {
                    *slot = 500 + (next() & 0x3fff);
                }
            }
            assert_eq!(
                acc.combined_entropy(&large),
                combined_shannon_entropy(&large, &acc.counts),
                "large-count mismatch at step={step}"
            );
            acc.merge_and_clear(&mut delta);
            assert!(delta.iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn test_apply_select_residuals_simd_matches_scalar() {
        let mut seed = 0x517c_c1b7u32;
        for &(w, h) in &[(1, 1), (1, 9), (9, 1), (37, 23)] {
            let mut pixels = Vec::with_capacity(w * h);
            for _ in 0..w * h {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                pixels.push(seed);
            }
            let mut expected = pixels.clone();
            apply_select_residuals_impl_scalar(
                ScalarToken,
                &mut expected,
                w,
                h,
                &enough::Unstoppable,
            )
            .unwrap();
            let mut got = pixels;
            apply_select_residuals(&mut got, w, h, &enough::Unstoppable).unwrap();
            assert_eq!(got, expected, "apply_select_residuals mismatch for {w}x{h}");
        }
    }

    #[test]
    fn test_prediction_cost_bias_const_exact() {
        fn ref_div_round(a: i64, b: i64) -> i64 {
            if (a < 0) == (b < 0) {
                (a + b / 2) / b
            } else {
                (a - b / 2) / b
            }
        }
        fn ref_bias(counts: &[u32; 256], weight_0: u64, mut exp_val: u64) -> i64 {
            let mut bits = (weight_0 * counts[0] as u64) << LOG_2_PRECISION_BITS;
            exp_val <<= LOG_2_PRECISION_BITS;
            for i in 1..16 {
                bits += ref_div_round(
                    (exp_val * (counts[i] as u64 + counts[256 - i] as u64)) as i64,
                    100,
                ) as u64;
                exp_val = ref_div_round((6 * exp_val) as i64, 10) as u64;
            }
            -ref_div_round(bits as i64, 10)
        }

        let mut seed = 0xfeed_faceu32;
        for _ in 0..32 {
            let mut counts = [0u32; 256];
            for slot in &mut counts {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if (seed >> 28) == 0 {
                    *slot = (seed >> 16) & 0x3ff;
                }
            }
            assert_eq!(
                prediction_cost_bias_const(&counts, 1, &SPATIAL_BIAS_WEIGHTS),
                ref_bias(&counts, 1, 94)
            );
            assert_eq!(
                prediction_cost_bias_const(&counts, 3, &CROSS_COLOR_BIAS_WEIGHTS),
                ref_bias(&counts, 3, 240)
            );
        }
    }
}
