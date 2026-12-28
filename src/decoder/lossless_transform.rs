use alloc::boxed::Box;
use alloc::vec::Vec;
use whereat::{At, at};

use archmage::prelude::*;

use super::internal_error::InternalDecodeError;
use super::lossless::subsample_size;

/// Number of rows processed per strip in the L2-cache-resident VP8L inverse
/// transform pipeline (matches libwebp's `NUM_ARGB_CACHE_ROWS`).
pub(crate) const NUM_STRIP_ROWS: usize = 16;

/// Precomputed lookup table for `ColorIndexingTransform`.
///
/// Built once when parsing transforms so every 16-row strip unpacks directly
/// via fixed-size table indexing with zero per-strip heap allocations or
/// bounds checks.
#[derive(Debug, Clone)]
pub(crate) enum ColorIndexTable {
    /// 17..=256 colors (8 bits per pixel, 1 pixel per packed byte).
    Bits0(Box<[u32; 256]>),
    /// 5..=16 colors (4 bits per pixel, 2 pixels per packed byte).
    Bits1(Box<[[u32; 2]; 256]>),
    /// 3..=4 colors (2 bits per pixel, 4 pixels per packed byte).
    Bits2(Box<[[u32; 4]; 256]>),
    /// 1..=2 colors (1 bit per pixel, 8 pixels per packed byte).
    Bits3(Box<[[u32; 8]; 256]>),
}

impl ColorIndexTable {
    /// Build the expanded lookup table from an already delta-decoded `color_map`
    /// of `table_size` ARGB `u32` entries.
    pub(crate) fn build(
        table_size: u16,
        color_map: &[u32],
    ) -> Result<Self, At<InternalDecodeError>> {
        if table_size == 0 {
            return Err(at!(InternalDecodeError::TransformError));
        }
        let get = |idx: usize| -> u32 {
            if idx < usize::from(table_size) {
                color_map[idx]
            } else {
                0 // WebP spec: out-of-bounds palette indices decode as 0x00000000
            }
        };
        if table_size > 16 {
            let mut boxed: Box<[u32; 256]> = bytemuck::allocation::try_zeroed_box()
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
            for (i, slot) in boxed.iter_mut().enumerate() {
                *slot = get(i);
            }
            Ok(Self::Bits0(boxed))
        } else if table_size <= 2 {
            let mut boxed: Box<[[u32; 8]; 256]> = bytemuck::allocation::try_zeroed_box()
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
            for (packed, entry) in boxed.iter_mut().enumerate() {
                for (sub, dst) in entry.iter_mut().enumerate() {
                    *dst = get((packed >> sub) & 1);
                }
            }
            Ok(Self::Bits3(boxed))
        } else if table_size <= 4 {
            let mut boxed: Box<[[u32; 4]; 256]> = bytemuck::allocation::try_zeroed_box()
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
            for (packed, entry) in boxed.iter_mut().enumerate() {
                for (sub, dst) in entry.iter_mut().enumerate() {
                    *dst = get((packed >> (sub * 2)) & 3);
                }
            }
            Ok(Self::Bits2(boxed))
        } else {
            let mut boxed: Box<[[u32; 2]; 256]> = bytemuck::allocation::try_zeroed_box()
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
            for (packed, entry) in boxed.iter_mut().enumerate() {
                entry[0] = get(packed & 0xf);
                entry[1] = get((packed >> 4) & 0xf);
            }
            Ok(Self::Bits1(boxed))
        }
    }

    #[inline]
    pub(crate) const fn bits(&self) -> u8 {
        match self {
            Self::Bits0(_) => 0,
            Self::Bits1(_) => 1,
            Self::Bits2(_) => 2,
            Self::Bits3(_) => 3,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum TransformType {
    PredictorTransform {
        /// Width (in pixels) at the stage this transform runs.
        width: u16,
        size_bits: u8,
        /// Tile modes stored in the green channel `(entry >> 8) & 0xf`.
        predictor_data: Vec<u32>,
    },
    ColorTransform {
        /// Width (in pixels) at the stage this transform runs.
        width: u16,
        size_bits: u8,
        /// Per-tile color multipliers (g2r in byte 0, g2b in byte 1, r2b in byte 2).
        transform_data: Vec<u32>,
    },
    SubtractGreen {
        /// Width (in pixels) at the stage this transform runs.
        width: u16,
    },
    ColorIndexingTransform {
        /// Final (expanded) width after this transform runs.
        width: u16,
        table: ColorIndexTable,
    },
}

// =============================================================================
// SWAR ARGB u32 pixel primitives (endian-independent, bit-exact)
// =============================================================================

/// Byte-wise wrapping addition of two ARGB `u32` pixels (all 4 channels in parallel).
#[inline(always)]
pub(crate) const fn add_pixels_u32(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00);
    let red_and_blue = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff);
    (alpha_and_green & 0xff00_ff00) | (red_and_blue & 0x00ff_00ff)
}

/// Byte-wise floor average `floor((a + b) / 2)` of two ARGB `u32` pixels.
#[inline(always)]
pub(crate) const fn average2_u32(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

/// `Average2(Average2(a0, a2), a1)` — used by predictor 5.
#[inline(always)]
pub(crate) const fn average3_u32(a0: u32, a1: u32, a2: u32) -> u32 {
    average2_u32(average2_u32(a0, a2), a1)
}

/// `Average2(Average2(a0, a1), Average2(a2, a3))` — used by predictor 10.
#[inline(always)]
pub(crate) const fn average4_u32(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    average2_u32(average2_u32(a0, a1), average2_u32(a2, a3))
}

/// Predictor 11 (`Select`): chooses `l` if `sum|t - tl| < sum|l - tl|`, else `t`.
#[inline(always)]
pub(crate) const fn select_u32(t: u32, l: u32, tl: u32) -> u32 {
    let mut pa: i32 = 0;
    let mut pb: i32 = 0;
    let mut shift = 0u32;
    while shift < 32 {
        let tc = ((t >> shift) & 0xff) as i32;
        let lc = ((l >> shift) & 0xff) as i32;
        let tlc = ((tl >> shift) & 0xff) as i32;
        pa += (tc - tlc).abs();
        pb += (lc - tlc).abs();
        shift += 8;
    }
    if pa < pb { l } else { t }
}

/// Clamp `v` to `[0, 255]`.
#[inline(always)]
const fn clip255(v: i32) -> u32 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u32
    }
}

/// Predictor 12 (`ClampedAddSubtractFull`): per-channel `clamp(l + t - tl, 0, 255)`.
#[inline(always)]
pub(crate) const fn clamped_add_subtract_full_u32(l: u32, t: u32, tl: u32) -> u32 {
    let b = clip255((l & 0xff) as i32 + (t & 0xff) as i32 - (tl & 0xff) as i32);
    let g =
        clip255(((l >> 8) & 0xff) as i32 + ((t >> 8) & 0xff) as i32 - ((tl >> 8) & 0xff) as i32);
    let r =
        clip255(((l >> 16) & 0xff) as i32 + ((t >> 16) & 0xff) as i32 - ((tl >> 16) & 0xff) as i32);
    let a = clip255((l >> 24) as i32 + (t >> 24) as i32 - (tl >> 24) as i32);
    (a << 24) | (r << 16) | (g << 8) | b
}

/// Predictor 13 (`ClampedAddSubtractHalf`): per-channel `clamp(ave + (ave - tl) / 2, 0, 255)`
/// where `ave = floor((l + t) / 2)` and division truncates toward zero.
#[inline(always)]
pub(crate) const fn clamped_add_subtract_half_u32(l: u32, t: u32, tl: u32) -> u32 {
    let ave = average2_u32(l, t);
    let ab = (ave & 0xff) as i32;
    let ag = ((ave >> 8) & 0xff) as i32;
    let ar = ((ave >> 16) & 0xff) as i32;
    let aa = (ave >> 24) as i32;
    let b = clip255(ab + (ab - (tl & 0xff) as i32) / 2);
    let g = clip255(ag + (ag - ((tl >> 8) & 0xff) as i32) / 2);
    let r = clip255(ar + (ar - ((tl >> 16) & 0xff) as i32) / 2);
    let a = clip255(aa + (aa - (tl >> 24) as i32) / 2);
    (a << 24) | (r << 16) | (g << 8) | b
}

/// Color transform fixed-point delta `(t * c) >> 5` (low 8 bits used).
#[inline(always)]
pub(crate) const fn color_transform_delta(t: i8, c: i8) -> u32 {
    ((t as i32) * (c as i32)) as u32 >> 5
}

/// Inverse cross-color transform on one ARGB `u32` pixel.
#[inline(always)]
pub(crate) const fn transform_color_inverse_pixel(px: u32, g2r: i8, g2b: i8, r2b: i8) -> u32 {
    let green = (px >> 8) as u8 as i8;
    let red = (((px >> 16) & 0xff).wrapping_add(color_transform_delta(g2r, green))) & 0xff;
    let blue = ((px & 0xff)
        .wrapping_add(color_transform_delta(g2b, green))
        .wrapping_add(color_transform_delta(r2b, red as u8 as i8)))
        & 0xff;
    (px & 0xff00_ff00) | (red << 16) | blue
}

/// Inverse subtract-green transform on one ARGB `u32` pixel.
#[inline(always)]
pub(crate) const fn add_green_pixel(px: u32) -> u32 {
    let green = (px >> 8) & 0xff;
    let rb = (px & 0x00ff_00ff).wrapping_add((green << 16) | green) & 0x00ff_00ff;
    (px & 0xff00_ff00) | rb
}

/// Compute `block_xsize` for transforms.
#[inline(always)]
pub(crate) fn block_xsize(width: u16, size_bits: u8) -> usize {
    usize::from(subsample_size(width, size_bits))
}

// =============================================================================
// Strip-based inverse predictor transform
// =============================================================================

/// Apply inverse predictor transform to a strip of `num_rows` starting at `y_start`.
///
/// Layout of `strip_buf`:
/// - `strip_buf[0..width]` holds the saved previous row (row `y_start - 1`) when
///   `y_start > 0`.
/// - `strip_buf[width .. (num_rows + 1) * width]` holds the current strip's rows
///   (already populated with residuals when `in_rows` is `None`, or copied from
///   `in_rows` when `Some`).
/// - On return, `strip_buf[0..width]` is updated with the last reconstructed row
///   of this strip so the next strip can predict from it.
pub(crate) fn apply_predictor_transform_strip(
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let w = usize::from(width);
    if w == 0 || num_rows == 0 {
        return;
    }
    let strip_pixels = num_rows * w;
    let src_opt = in_rows.map(|s| &s[..strip_pixels]);
    attuned!(
        apply_predictor_strip_impl(
            src_opt,
            strip_buf,
            width,
            y_start,
            num_rows,
            size_bits,
            predictor_data
        ),
        [
            _v4(cfg(avx512)),
            _v3,
            _v1,
            _neon,
            _wasm128_relaxed,
            _wasm128,
            _scalar
        ]
    );
    // Save the last reconstructed row into slot 0 for the next strip.
    strip_buf.copy_within(num_rows * w..(num_rows + 1) * w, 0);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
fn apply_predictor_strip_impl_v4_t(
    token: X64V4Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    super::lossless_transform_simd::apply_predictor_strip_v4_entry(
        token,
        in_rows,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_predictor_strip_impl_v3_t(
    token: X64V3Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    super::lossless_transform_simd::apply_predictor_strip_v3_entry(
        token,
        in_rows,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_predictor_strip_impl_v1_t(
    token: X64V1Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let w = usize::from(width);
    if let Some(src) = in_rows {
        strip_buf[w..w + src.len()].copy_from_slice(src);
    }
    super::lossless_transform_simd::apply_predictor_strip_sse2_entry(
        token,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data,
    );
}

#[cfg(target_arch = "aarch64")]
fn apply_predictor_strip_impl_neon_t(
    token: NeonToken,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    #[cfg(target_endian = "little")]
    {
        let w = usize::from(width);
        if let Some(src) = in_rows {
            strip_buf[w..w + src.len()].copy_from_slice(src);
        }
        super::lossless_transform_simd::apply_predictor_strip_neon_entry(
            token,
            strip_buf,
            width,
            y_start,
            num_rows,
            size_bits,
            predictor_data,
        );
    }
    #[cfg(target_endian = "big")]
    {
        let _ = token;
        apply_predictor_strip_impl_scalar_t(
            ScalarToken,
            in_rows,
            strip_buf,
            width,
            y_start,
            num_rows,
            size_bits,
            predictor_data,
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn apply_predictor_strip_impl_wasm128_relaxed_t(
    token: Wasm128RelaxedToken,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let w = usize::from(width);
    if let Some(src) = in_rows {
        strip_buf[w..w + src.len()].copy_from_slice(src);
    }
    super::lossless_transform_simd::apply_predictor_strip_wasm128_relaxed_entry(
        token,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data,
    );
}

#[cfg(target_arch = "wasm32")]
fn apply_predictor_strip_impl_wasm128_t(
    token: Wasm128Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let w = usize::from(width);
    if let Some(src) = in_rows {
        strip_buf[w..w + src.len()].copy_from_slice(src);
    }
    super::lossless_transform_simd::apply_predictor_strip_wasm128_entry(
        token,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data,
    );
}

// =============================================================================
// Scalar predictor row-run kernels (used by scalar tier & fallback tails)
// =============================================================================

#[inline(always)]
pub(crate) fn pred_0_scalar(out: &mut [u32]) {
    for px in out.iter_mut() {
        *px = add_pixels_u32(*px, 0xff00_0000);
    }
}

#[inline(always)]
pub(crate) fn pred_1_scalar(out: &mut [u32], mut left: u32) {
    for px in out.iter_mut() {
        left = add_pixels_u32(*px, left);
        *px = left;
    }
}

#[inline(always)]
pub(crate) fn pred_add_scalar(out: &mut [u32], pred: &[u32]) {
    for (dst, &p) in out.iter_mut().zip(pred.iter()) {
        *dst = add_pixels_u32(*dst, p);
    }
}

#[inline(always)]
pub(crate) fn pred_5_scalar(out: &mut [u32], t: &[u32], tr: &[u32], mut left: u32) {
    for ((dst, &tv), &trv) in out.iter_mut().zip(t.iter()).zip(tr.iter()) {
        left = add_pixels_u32(*dst, average3_u32(left, tv, trv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_6_scalar(out: &mut [u32], tl: &[u32], mut left: u32) {
    for (dst, &tlv) in out.iter_mut().zip(tl.iter()) {
        left = add_pixels_u32(*dst, average2_u32(left, tlv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_7_scalar(out: &mut [u32], t: &[u32], mut left: u32) {
    for (dst, &tv) in out.iter_mut().zip(t.iter()) {
        left = add_pixels_u32(*dst, average2_u32(left, tv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_avg_scalar(out: &mut [u32], a: &[u32], b: &[u32]) {
    for ((dst, &av), &bv) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *dst = add_pixels_u32(*dst, average2_u32(av, bv));
    }
}

#[inline(always)]
pub(crate) fn pred_10_scalar(out: &mut [u32], tl: &[u32], t: &[u32], tr: &[u32], mut left: u32) {
    for (((dst, &tlv), &tv), &trv) in out.iter_mut().zip(tl.iter()).zip(t.iter()).zip(tr.iter()) {
        left = add_pixels_u32(*dst, average4_u32(left, tlv, tv, trv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_11_scalar(out: &mut [u32], tl: &[u32], t: &[u32], mut left: u32) {
    for ((dst, &tlv), &tv) in out.iter_mut().zip(tl.iter()).zip(t.iter()) {
        left = add_pixels_u32(*dst, select_u32(tv, left, tlv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_12_scalar(out: &mut [u32], tl: &[u32], t: &[u32], mut left: u32) {
    for ((dst, &tlv), &tv) in out.iter_mut().zip(tl.iter()).zip(t.iter()) {
        left = add_pixels_u32(*dst, clamped_add_subtract_full_u32(left, tv, tlv));
        *dst = left;
    }
}

#[inline(always)]
pub(crate) fn pred_13_scalar(out: &mut [u32], tl: &[u32], t: &[u32], mut left: u32) {
    for ((dst, &tlv), &tv) in out.iter_mut().zip(tl.iter()).zip(t.iter()) {
        left = add_pixels_u32(*dst, clamped_add_subtract_half_u32(left, tv, tlv));
        *dst = left;
    }
}

#[inline(always)]
fn dispatch_predictor_run_scalar(
    predictor: u8,
    out: &mut [u32],
    tl: &[u32],
    t: &[u32],
    tr: &[u32],
    left: u32,
) {
    match predictor {
        0 => pred_0_scalar(out),
        1 => pred_1_scalar(out, left),
        2 => pred_add_scalar(out, t),
        3 => pred_add_scalar(out, tr),
        4 => pred_add_scalar(out, tl),
        5 => pred_5_scalar(out, t, tr, left),
        6 => pred_6_scalar(out, tl, left),
        7 => pred_7_scalar(out, t, left),
        8 => pred_avg_scalar(out, tl, t),
        9 => pred_avg_scalar(out, t, tr),
        10 => pred_10_scalar(out, tl, t, tr, left),
        11 => pred_11_scalar(out, tl, t, left),
        12 => pred_12_scalar(out, tl, t, left),
        13 => pred_13_scalar(out, tl, t, left),
        _ => {}
    }
}

pub(crate) fn apply_predictor_strip_impl_scalar_t(
    _token: ScalarToken,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    if let Some(src) = in_rows {
        strip_buf[w..w + src.len()].copy_from_slice(src);
    }
    let mut r_start = 0usize;

    if y_start == 0 {
        let row0 = &mut strip_buf[w..2 * w];
        row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
        if w > 1 {
            let left0 = row0[0];
            pred_1_scalar(&mut row0[1..], left0);
        }
        r_start = 1;
    }

    for r in r_start..num_rows {
        let y = y_start + r;
        let row_off = (r + 1) * w;
        // Left border pixel (col 0) uses Top predictor (mode 2).
        strip_buf[row_off] = add_pixels_u32(strip_buf[row_off], strip_buf[row_off - w]);
        if w <= 1 {
            continue;
        }
        let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
        let upper = &prev_and_col0[row_off - w..row_off + 1];
        let left0 = prev_and_col0[row_off];
        let cur_tail = &mut cur_rest[..w - 1];

        let row_block_base = (y >> size_bits) * bx_count;
        let mut run_start = 0usize;
        let mut run_end = 0usize;
        let mut run_pred = 255u8;

        for bx in 0..bx_count {
            let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
            let xs = (bx << size_bits).max(1);
            let xe = ((bx + 1) << size_bits).min(w);
            if pred == run_pred && xs == run_end {
                run_end = xe;
            } else {
                if run_start < run_end {
                    let left = if run_start == 1 {
                        left0
                    } else {
                        cur_tail[run_start - 2]
                    };
                    dispatch_predictor_run_scalar(
                        run_pred,
                        &mut cur_tail[run_start - 1..run_end - 1],
                        &upper[run_start - 1..run_end - 1],
                        &upper[run_start..run_end],
                        &upper[run_start + 1..run_end + 1],
                        left,
                    );
                }
                run_pred = pred;
                run_start = xs;
                run_end = xe;
            }
        }
        if run_start < run_end {
            let left = if run_start == 1 {
                left0
            } else {
                cur_tail[run_start - 2]
            };
            dispatch_predictor_run_scalar(
                run_pred,
                &mut cur_tail[run_start - 1..run_end - 1],
                &upper[run_start - 1..run_end - 1],
                &upper[run_start..run_end],
                &upper[run_start + 1..run_end + 1],
                left,
            );
        }
    }
}

// =============================================================================
// Strip-based inverse cross-color transform
// =============================================================================

/// Apply inverse cross-color transform to `num_rows` starting at `y_start`.
///
/// Reads from `in_rows` when `Some` (out-of-place into `out_rows`), or mutates
/// `out_rows` in-place when `None`.
pub(crate) fn apply_color_transform_strip(
    in_rows: Option<&[u32]>,
    out_rows: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let w = usize::from(width);
    if w == 0 || num_rows == 0 {
        return;
    }
    let len = num_rows * w;
    if let Some(src) = in_rows {
        attuned!(
            apply_color_strip_src_impl(
                &src[..len],
                &mut out_rows[..len],
                width,
                y_start,
                num_rows,
                size_bits,
                transform_data
            ),
            [_v4(cfg(avx512)), _v3, _v1, _neon, _wasm128, _scalar]
        );
    } else {
        attuned!(
            apply_color_strip_inplace_impl(
                &mut out_rows[..len],
                width,
                y_start,
                num_rows,
                size_bits,
                transform_data
            ),
            [_v4(cfg(avx512)), _v3, _v1, _neon, _wasm128, _scalar]
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
fn apply_color_strip_src_impl_v4_t(
    token: X64V4Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_src_v4_entry(
        token,
        src,
        dst,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
fn apply_color_strip_inplace_impl_v4_t(
    token: X64V4Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_inplace_v4_entry(
        token,
        data,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_color_strip_src_impl_v3_t(
    token: X64V3Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_src_v3_entry(
        token,
        src,
        dst,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_color_strip_inplace_impl_v3_t(
    token: X64V3Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_inplace_v3_entry(
        token,
        data,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_color_strip_src_impl_v1_t(
    token: X64V1Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_src_sse2_entry(
        token,
        src,
        dst,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "x86_64")]
fn apply_color_strip_inplace_impl_v1_t(
    token: X64V1Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_inplace_sse2_entry(
        token,
        data,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "aarch64")]
fn apply_color_strip_src_impl_neon_t(
    token: NeonToken,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    #[cfg(target_endian = "little")]
    super::lossless_transform_simd::transform_color_strip_src_neon_entry(
        token,
        src,
        dst,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
    #[cfg(target_endian = "big")]
    {
        let _ = token;
        apply_color_strip_src_impl_scalar_t(
            ScalarToken,
            src,
            dst,
            width,
            y_start,
            num_rows,
            size_bits,
            transform_data,
        );
    }
}

#[cfg(target_arch = "aarch64")]
fn apply_color_strip_inplace_impl_neon_t(
    token: NeonToken,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    #[cfg(target_endian = "little")]
    super::lossless_transform_simd::transform_color_strip_inplace_neon_entry(
        token,
        data,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
    #[cfg(target_endian = "big")]
    {
        let _ = token;
        apply_color_strip_inplace_impl_scalar_t(
            ScalarToken,
            data,
            width,
            y_start,
            num_rows,
            size_bits,
            transform_data,
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn apply_color_strip_src_impl_wasm128_t(
    token: Wasm128Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_src_wasm128_entry(
        token,
        src,
        dst,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

#[cfg(target_arch = "wasm32")]
fn apply_color_strip_inplace_impl_wasm128_t(
    token: Wasm128Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    super::lossless_transform_simd::transform_color_strip_inplace_wasm128_entry(
        token,
        data,
        width,
        y_start,
        num_rows,
        size_bits,
        transform_data,
    );
}

fn apply_color_strip_src_impl_scalar_t(
    _token: ScalarToken,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let tile_w = 1usize << size_bits;

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let src_row = &src[r * w..(r + 1) * w];
        let dst_row = &mut dst[r * w..(r + 1) * w];

        for ((sb, db), &tf) in src_row
            .chunks(tile_w)
            .zip(dst_row.chunks_mut(tile_w))
            .zip(tf_row.iter())
        {
            let g2r = tf as u8 as i8;
            let g2b = (tf >> 8) as u8 as i8;
            let r2b = (tf >> 16) as u8 as i8;
            for (&s, d) in sb.iter().zip(db.iter_mut()) {
                *d = transform_color_inverse_pixel(s, g2r, g2b, r2b);
            }
        }
    }
}

fn apply_color_strip_inplace_impl_scalar_t(
    _token: ScalarToken,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let tile_w = 1usize << size_bits;

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];

        for (block, &tf) in row.chunks_mut(tile_w).zip(tf_row.iter()) {
            let g2r = tf as u8 as i8;
            let g2b = (tf >> 8) as u8 as i8;
            let r2b = (tf >> 16) as u8 as i8;
            for px in block.iter_mut() {
                *px = transform_color_inverse_pixel(*px, g2r, g2b, r2b);
            }
        }
    }
}

// =============================================================================
// Strip-based inverse subtract-green transform
// =============================================================================

/// Apply inverse subtract-green transform (`AddGreenToBlueAndRed`) to a strip.
pub(crate) fn apply_subtract_green_strip(in_rows: Option<&[u32]>, out_rows: &mut [u32]) {
    if let Some(src) = in_rows {
        let n = out_rows.len();
        attuned!(
            apply_subtract_green_src_impl(&src[..n], out_rows),
            [
                _v4(cfg(avx512)),
                _v3,
                _v1,
                _neon,
                _wasm128_relaxed,
                _wasm128,
                _scalar
            ]
        );
    } else {
        attuned!(
            apply_subtract_green_inplace_impl(out_rows),
            [
                _v4(cfg(avx512)),
                _v3,
                _v1,
                _neon,
                _wasm128_relaxed,
                _wasm128,
                _scalar
            ]
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
fn apply_subtract_green_src_impl_v4_t(token: X64V4Token, src: &[u32], dst: &mut [u32]) {
    super::lossless_transform_simd::add_green_src_v4_entry(token, src, dst);
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
fn apply_subtract_green_inplace_impl_v4_t(token: X64V4Token, data: &mut [u32]) {
    super::lossless_transform_simd::add_green_inplace_v4_entry(token, data);
}

#[cfg(target_arch = "x86_64")]
fn apply_subtract_green_src_impl_v3_t(token: X64V3Token, src: &[u32], dst: &mut [u32]) {
    super::lossless_transform_simd::add_green_src_v3_entry(token, src, dst);
}

#[cfg(target_arch = "x86_64")]
fn apply_subtract_green_inplace_impl_v3_t(token: X64V3Token, data: &mut [u32]) {
    super::lossless_transform_simd::add_green_inplace_v3_entry(token, data);
}

#[cfg(target_arch = "x86_64")]
fn apply_subtract_green_src_impl_v1_t(token: X64V1Token, src: &[u32], dst: &mut [u32]) {
    dst.copy_from_slice(src);
    super::lossless_transform_simd::add_green_inplace_sse2_entry(token, dst);
}

#[cfg(target_arch = "x86_64")]
fn apply_subtract_green_inplace_impl_v1_t(token: X64V1Token, data: &mut [u32]) {
    super::lossless_transform_simd::add_green_inplace_sse2_entry(token, data);
}

#[cfg(target_arch = "aarch64")]
fn apply_subtract_green_src_impl_neon_t(token: NeonToken, src: &[u32], dst: &mut [u32]) {
    #[cfg(target_endian = "little")]
    super::lossless_transform_simd::add_green_src_neon_entry(token, src, dst);
    #[cfg(target_endian = "big")]
    {
        let _ = token;
        apply_subtract_green_src_impl_scalar_t(ScalarToken, src, dst);
    }
}

#[cfg(target_arch = "aarch64")]
fn apply_subtract_green_inplace_impl_neon_t(token: NeonToken, data: &mut [u32]) {
    #[cfg(target_endian = "little")]
    super::lossless_transform_simd::add_green_inplace_neon_entry(token, data);
    #[cfg(target_endian = "big")]
    {
        let _ = token;
        apply_subtract_green_inplace_impl_scalar_t(ScalarToken, data);
    }
}

#[cfg(target_arch = "wasm32")]
fn apply_subtract_green_src_impl_wasm128_relaxed_t(
    token: Wasm128RelaxedToken,
    src: &[u32],
    dst: &mut [u32],
) {
    super::lossless_transform_simd::add_green_src_wasm128_relaxed_entry(token, src, dst);
}

#[cfg(target_arch = "wasm32")]
fn apply_subtract_green_inplace_impl_wasm128_relaxed_t(
    token: Wasm128RelaxedToken,
    data: &mut [u32],
) {
    super::lossless_transform_simd::add_green_inplace_wasm128_relaxed_entry(token, data);
}

#[cfg(target_arch = "wasm32")]
fn apply_subtract_green_src_impl_wasm128_t(token: Wasm128Token, src: &[u32], dst: &mut [u32]) {
    super::lossless_transform_simd::add_green_src_wasm128_entry(token, src, dst);
}

#[cfg(target_arch = "wasm32")]
fn apply_subtract_green_inplace_impl_wasm128_t(token: Wasm128Token, data: &mut [u32]) {
    super::lossless_transform_simd::add_green_inplace_wasm128_entry(token, data);
}

fn apply_subtract_green_src_impl_scalar_t(_token: ScalarToken, src: &[u32], dst: &mut [u32]) {
    for (&s, d) in src.iter().zip(dst.iter_mut()) {
        *d = add_green_pixel(s);
    }
}

fn apply_subtract_green_inplace_impl_scalar_t(_token: ScalarToken, data: &mut [u32]) {
    for px in data.iter_mut() {
        *px = add_green_pixel(*px);
    }
}

// =============================================================================
// Strip-based inverse color-indexing transform
// =============================================================================

/// Unpack a strip of color-indexed pixels from `in_rows` (or in-place in `out_rows`).
///
/// When `in_rows` is `None` and pixel-bundling is active (`bits > 0`), the
/// packed pixels at `out_rows[0..num_rows * sub_w]` are first shifted to the
/// tail of `out_rows[..num_rows * final_w]` and then expanded forward without
/// overlap (same strategy as libwebp's `VP8LInverseTransform`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub(crate) fn apply_color_indexing_strip(
    in_rows: Option<&[u32]>,
    out_rows: &mut [u32],
    final_width: u16,
    num_rows: usize,
    table: &ColorIndexTable,
) {
    let w = usize::from(final_width);
    if w == 0 || num_rows == 0 {
        return;
    }
    let out_len = num_rows * w;
    let out_slice = &mut out_rows[..out_len];

    match table {
        ColorIndexTable::Bits0(tbl) => {
            if let Some(src) = in_rows {
                for (dst, &s) in out_slice.iter_mut().zip(src[..out_len].iter()) {
                    *dst = tbl[((s >> 8) & 0xff) as usize];
                }
            } else {
                for px in out_slice.iter_mut() {
                    *px = tbl[((*px >> 8) & 0xff) as usize];
                }
            }
        }
        ColorIndexTable::Bits1(tbl) => {
            expand_bundled_flat(in_rows, out_slice, w, num_rows, 1, tbl.as_flattened());
        }
        ColorIndexTable::Bits2(tbl) => {
            expand_bundled_flat(in_rows, out_slice, w, num_rows, 2, tbl.as_flattened());
        }
        ColorIndexTable::Bits3(tbl) => {
            expand_bundled_flat(in_rows, out_slice, w, num_rows, 3, tbl.as_flattened());
        }
    }
}

/// Non-generic bundled palette expansion (`k = 1 << bits` in `{2, 4, 8}`).
/// Keeping one shared loop avoids 3×2 monomorphization bloat on Wasm.
fn expand_bundled_flat(
    in_rows: Option<&[u32]>,
    out_slice: &mut [u32],
    final_width: usize,
    num_rows: usize,
    bits: u8,
    tbl_flat: &[u32],
) {
    let k = 1usize << bits;
    let sub_w = usize::from(subsample_size(final_width as u16, bits));
    let full_blocks = final_width / k;
    let tail_pixels = final_width - full_blocks * k;

    if let Some(src) = in_rows {
        for r in 0..num_rows {
            let src_row = &src[r * sub_w..(r + 1) * sub_w];
            let dst_row = &mut out_slice[r * final_width..(r + 1) * final_width];
            for b in 0..full_blocks {
                let idx = ((src_row[b] >> 8) & 0xff) as usize;
                let off = idx << bits;
                dst_row[b * k..b * k + k].copy_from_slice(&tbl_flat[off..off + k]);
            }
            if tail_pixels > 0 {
                let idx = ((src_row[full_blocks] >> 8) & 0xff) as usize;
                let off = idx << bits;
                dst_row[full_blocks * k..full_blocks * k + tail_pixels]
                    .copy_from_slice(&tbl_flat[off..off + tail_pixels]);
            }
        }
    } else {
        // Move packed rows to the end of `out_slice`, then expand forward.
        let in_len = num_rows * sub_w;
        let out_len = num_rows * final_width;
        let src_base = out_len - in_len;
        out_slice.copy_within(0..in_len, src_base);

        for r in 0..num_rows {
            let mut read_pos = src_base + r * sub_w;
            let mut write_pos = r * final_width;
            for _ in 0..full_blocks {
                let idx = ((out_slice[read_pos] >> 8) & 0xff) as usize;
                read_pos += 1;
                let off = idx << bits;
                out_slice[write_pos..write_pos + k].copy_from_slice(&tbl_flat[off..off + k]);
                write_pos += k;
            }
            if tail_pixels > 0 {
                let idx = ((out_slice[read_pos] >> 8) & 0xff) as usize;
                let off = idx << bits;
                out_slice[write_pos..write_pos + tail_pixels]
                    .copy_from_slice(&tbl_flat[off..off + tail_pixels]);
            }
        }
    }
}

// =============================================================================
// Byte-slice subtract-green wrapper (used by benches/kernel_tiers.rs)
// =============================================================================

/// Dev-only per-kernel access for `benches/kernel_tiers.rs`. NOT public API.
#[cfg(feature = "__dev")]
#[doc(hidden)]
pub mod __bench_kernels {
    /// Inverse subtract-green transform (decode side), dispatched.
    ///
    /// Note: byte-wise `b0 += b1, b2 += b1` is identical for RGBA and BGRA
    /// byte layouts, so this operates directly on RGBA byte slices.
    pub fn apply_subtract_green_transform(image_data: &mut [u8]) {
        #[cfg(target_endian = "little")]
        {
            if let Ok(u32s) = bytemuck::try_cast_slice_mut::<u8, u32>(image_data) {
                super::apply_subtract_green_strip(None, u32s);
                return;
            }
        }
        for pixel in image_data.as_chunks_mut::<4>().0 {
            pixel[0] = pixel[0].wrapping_add(pixel[1]);
            pixel[2] = pixel[2].wrapping_add(pixel[1]);
        }
    }
}

// =============================================================================
// Unit tests: strip transforms & SIMD parity against scalar reference
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Apply a predictor transform across a full image using 16-row strips,
    /// returning the reconstructed ARGB u32 pixels.
    fn run_predictor_strips(
        input: &[u32],
        width: u16,
        height: u16,
        size_bits: u8,
        predictor_data: &[u32],
        scalar_only: bool,
    ) -> Vec<u32> {
        let w = usize::from(width);
        let h = usize::from(height);
        let mut strip_buf = vec![0u32; (NUM_STRIP_ROWS + 1) * w];
        let mut out = vec![0u32; w * h];
        let mut y = 0usize;
        while y < h {
            let n = (h - y).min(NUM_STRIP_ROWS);
            let src = &input[y * w..(y + n) * w];
            if scalar_only {
                apply_predictor_strip_impl_scalar_t(
                    ScalarToken,
                    Some(src),
                    &mut strip_buf,
                    width,
                    y,
                    n,
                    size_bits,
                    predictor_data,
                );
                strip_buf.copy_within(n * w..(n + 1) * w, 0);
            } else {
                apply_predictor_transform_strip(
                    Some(src),
                    &mut strip_buf,
                    width,
                    y,
                    n,
                    size_bits,
                    predictor_data,
                );
            }
            out[y * w..(y + n) * w].copy_from_slice(&strip_buf[w..w + n * w]);
            y += n;
        }
        out
    }

    #[test]
    fn all_14_predictors_match_scalar_across_widths_and_strips() {
        for &w in &[1u16, 2, 3, 7, 8, 15, 16, 17, 31, 33, 64, 97] {
            let h = 35u16; // crosses multiple 16-row strips
            let size_bits = 3u8;
            let bx = block_xsize(w, size_bits);
            let by = usize::from(subsample_size(h, size_bits));

            let input: Vec<u32> = (0..usize::from(w) * usize::from(h))
                .map(|i| {
                    let x = (i as u32)
                        .wrapping_mul(0x9e37_79b1)
                        .wrapping_add(0x1357_9bdf);
                    x ^ (x >> 13)
                })
                .collect();

            // Mixed modes across tiles
            let mut pred_data = vec![0u32; bx * by];
            for (i, slot) in pred_data.iter_mut().enumerate() {
                let mode = (i % 14) as u32;
                *slot = mode << 8;
            }
            let expected = run_predictor_strips(&input, w, h, size_bits, &pred_data, true);
            let actual = run_predictor_strips(&input, w, h, size_bits, &pred_data, false);
            assert_eq!(actual, expected, "mixed predictor mismatch for width={w}");

            // Uniform per-mode (exercises maximum block coalescing)
            for mode in 0..14u32 {
                pred_data.fill(mode << 8);
                let expected = run_predictor_strips(&input, w, h, size_bits, &pred_data, true);
                let actual = run_predictor_strips(&input, w, h, size_bits, &pred_data, false);
                assert_eq!(
                    actual, expected,
                    "uniform mode {mode} mismatch for width={w}"
                );
            }
        }
    }

    #[test]
    fn color_transform_strip_matches_scalar() {
        for &w in &[1u16, 3, 7, 8, 15, 16, 17, 33, 64] {
            let h = 21u16;
            let size_bits = 3u8;
            let bx = block_xsize(w, size_bits);
            let by = usize::from(subsample_size(h, size_bits));
            let input: Vec<u32> = (0..usize::from(w) * usize::from(h))
                .map(|i| (i as u32).wrapping_mul(0x27d4_eb2d))
                .collect();
            let tf_data: Vec<u32> = (0..bx * by)
                .map(|i| {
                    let g2r = ((i * 53 + 17) & 0xff) as u32;
                    let g2b = ((i * 97 + 201) & 0xff) as u32;
                    let r2b = ((i * 131 + 128) & 0xff) as u32;
                    g2r | (g2b << 8) | (r2b << 16)
                })
                .collect();

            let mut expected = vec![0u32; input.len()];
            apply_color_strip_src_impl_scalar_t(
                ScalarToken,
                &input,
                &mut expected,
                w,
                0,
                usize::from(h),
                size_bits,
                &tf_data,
            );

            // Out-of-place
            let mut out_src = vec![0u32; input.len()];
            apply_color_transform_strip(
                Some(&input),
                &mut out_src,
                w,
                0,
                usize::from(h),
                size_bits,
                &tf_data,
            );
            assert_eq!(out_src, expected, "color src mismatch width={w}");

            // In-place
            let mut out_ip = input.clone();
            apply_color_transform_strip(
                None,
                &mut out_ip,
                w,
                0,
                usize::from(h),
                size_bits,
                &tf_data,
            );
            assert_eq!(out_ip, expected, "color inplace mismatch width={w}");
        }
    }

    #[test]
    fn subtract_green_strip_matches_scalar() {
        for &len in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 65] {
            let input: Vec<u32> = (0..len)
                .map(|i| (i as u32).wrapping_mul(0x1656_67b1) ^ 0xa5a5_5a5a)
                .collect();
            let mut expected = input.clone();
            apply_subtract_green_inplace_impl_scalar_t(ScalarToken, &mut expected);

            let mut out_src = vec![0u32; len];
            apply_subtract_green_strip(Some(&input), &mut out_src);
            assert_eq!(out_src, expected, "add_green src len={len}");

            let mut out_ip = input.clone();
            apply_subtract_green_strip(None, &mut out_ip);
            assert_eq!(out_ip, expected, "add_green inplace len={len}");
        }
    }

    #[test]
    fn color_indexing_strip_inplace_matches_out_of_place() {
        for &table_size in &[1u16, 2, 3, 4, 5, 16, 17, 256] {
            let map: Vec<u32> = (0..usize::from(table_size))
                .map(|i| 0xff00_0000 | (i as u32).wrapping_mul(0x0103_0507))
                .collect();
            let table = ColorIndexTable::build(table_size, &map).unwrap();
            let bits = table.bits();
            for &w in &[1u16, 2, 3, 5, 7, 8, 9, 15, 16, 17, 33] {
                let num_rows = 5usize;
                let sub_w = usize::from(subsample_size(w, bits));
                let packed: Vec<u32> = (0..num_rows * sub_w)
                    .map(|i| (((i * 73 + 11) & 0xff) as u32) << 8)
                    .collect();

                let mut out_oop = vec![0u32; num_rows * usize::from(w)];
                apply_color_indexing_strip(Some(&packed), &mut out_oop, w, num_rows, &table);

                let mut out_ip = vec![0u32; num_rows * usize::from(w)];
                out_ip[..packed.len()].copy_from_slice(&packed);
                apply_color_indexing_strip(None, &mut out_ip, w, num_rows, &table);

                assert_eq!(
                    out_ip, out_oop,
                    "color_indexing mismatch table_size={table_size} w={w}"
                );
            }
        }
    }
}
