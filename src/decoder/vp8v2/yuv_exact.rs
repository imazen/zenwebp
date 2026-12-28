//! Fused fancy-upsample + YUV→RGB kernel, bit-exact with libwebp.
//!
//! Replaces the two-stage pipeline (upsample chroma → convert YUV444 → RGB)
//! with a single pass that keeps everything in registers. Uses archmage SIMD
//! with `attuned!` dispatch across V3 (AVX2+FMA), NEON, and WASM128 tiers.
//!
//! ## Exact math
//!
//! Fancy upsample weights (per libwebp):
//! ```text
//! (9*near + 3*h_neighbor + 3*v_neighbor + diag + 8) >> 4
//! ```
//!
//! YUV→RGB (BT.601, libwebp `src/dsp/yuv.h`):
//! ```text
//! mulhi(v, c) = (v as u32 * c as u32) >> 8
//! R = clip((mulhi(Y,19077) + mulhi(V,26149) - 14234) >> 6)
//! G = clip((mulhi(Y,19077) - mulhi(U,6419) - mulhi(V,13320) + 8708) >> 6)
//! B = clip((mulhi(Y,19077) + mulhi(U,33050) - 17685) >> 6)
//! clip(x) = x.clamp(0,255) as u8
//! ```

use alloc::vec::Vec;
use archmage::prelude::*;

use crate::decoder::yuv::{get_fancy_chroma_value, yuv_to_b, yuv_to_g, yuv_to_r};

// ============================================================================
// Public API
// ============================================================================

/// Target pixel layout for direct VP8 YUV→RGB/RGBA conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    #[cfg_attr(not(test), allow(dead_code))]
    Argb,
}

impl OutputFormat {
    #[inline(always)]
    pub(crate) const fn bpp(self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra | Self::Argb => 4,
        }
    }

    #[inline(always)]
    pub(crate) const fn alpha_offset(self) -> Option<usize> {
        match self {
            Self::Rgb | Self::Bgr => None,
            Self::Rgba | Self::Bgra => Some(3),
            Self::Argb => Some(0),
        }
    }
}

/// Apply channel swizzle in-place on a single decoded RGB/RGBA row when the
/// requested output format is BGR, BGRA, or ARGB.
#[inline(always)]
fn swizzle_row_inplace(row: &mut [u8], format: OutputFormat) {
    match format {
        OutputFormat::Rgb | OutputFormat::Rgba => {}
        OutputFormat::Bgr => {
            for px in row.as_chunks_mut::<3>().0 {
                px.swap(0, 2);
            }
        }
        OutputFormat::Bgra => {
            let _ = crate::packed_pixels::rgba_to_bgra_inplace(row);
        }
        OutputFormat::Argb => {
            let _ = crate::packed_pixels::rgba_to_argb_inplace(row);
        }
    }
}

/// Convert full-frame YUV420 (with fancy chroma upsampling) to RGB or RGBA,
/// bit-exact with libwebp. `bpp` must be 3 (RGB) or 4 (RGBA).
///
/// Buffer layout:
/// - `y_stride` = macroblock-aligned luma width (typically `mbwidth * 16`)
/// - `uv_stride` = macroblock-aligned chroma width (typically `mbwidth * 8`)
/// - `ybuf` has `y_stride * mbheight * 16` bytes
/// - `ubuf`/`vbuf` have `uv_stride * (mbheight * 8 + 1)` bytes
///
/// `output` is resized to `width * height * bpp`.
#[cfg_attr(not(any(test, feature = "__dev")), allow(dead_code))]
pub(crate) fn yuv420_to_rgb_exact(
    ybuf: &[u8],
    ubuf: &[u8],
    vbuf: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    output: &mut Vec<u8>,
    bpp: usize,
) {
    debug_assert!(bpp == 3 || bpp == 4);
    output.resize(width * height * bpp, 0);
    let format = if bpp == 4 {
        OutputFormat::Rgba
    } else {
        OutputFormat::Rgb
    };
    yuv420_to_slice_exact(
        ybuf,
        ubuf,
        vbuf,
        width,
        height,
        y_stride,
        uv_stride,
        output,
        width * bpp,
        format,
    );
}

/// Convert full-frame YUV420 (with fancy chroma upsampling) directly into a
/// caller-provided strided slice, bit-exact with libwebp.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yuv420_to_slice_exact(
    ybuf: &[u8],
    ubuf: &[u8],
    vbuf: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    output: &mut [u8],
    dst_stride: usize,
    format: OutputFormat,
) {
    if height == 0 || width == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = archmage::X64V3Token::summon() {
        x86_impl::yuv420_to_slice_v3(
            token, ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride, format,
        );
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(token) = archmage::NeonToken::summon() {
        neon_impl::yuv420_to_slice_neon(
            token, ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride, format,
        );
        return;
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(token) = archmage::Wasm128Token::summon() {
        wasm_impl::yuv420_to_slice_wasm128(
            token, ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride, format,
        );
        return;
    }

    let bpp = format.bpp();
    let row_bytes = width * bpp;
    let chroma_width = (width + 1) / 2;

    // First row: only one chroma row (mirror top = bottom)
    {
        let dst_row = &mut output[..row_bytes];
        fill_1uv_row(
            dst_row,
            &ybuf[..width],
            &ubuf[..chroma_width],
            &vbuf[..chroma_width],
            bpp,
        );
        swizzle_row_inplace(dst_row, format);
    }

    let mut y_row_idx = 1;
    let mut uv_row_idx = 0;

    while y_row_idx + 1 < height {
        let y0_start = y_row_idx * y_stride;
        let y1_start = (y_row_idx + 1) * y_stride;
        let uv0_start = uv_row_idx * uv_stride;
        let uv1_start = (uv_row_idx + 1) * uv_stride;
        let rgb0_start = y_row_idx * dst_stride;
        let rgb1_start = (y_row_idx + 1) * dst_stride;

        let y_row_0 = &ybuf[y0_start..y0_start + width];
        let y_row_1 = &ybuf[y1_start..y1_start + width];
        let u_near = &ubuf[uv0_start..uv0_start + chroma_width];
        let u_far = &ubuf[uv1_start..uv1_start + chroma_width];
        let v_near = &vbuf[uv0_start..uv0_start + chroma_width];
        let v_far = &vbuf[uv1_start..uv1_start + chroma_width];

        {
            let dst0 = &mut output[rgb0_start..rgb0_start + row_bytes];
            fill_2uv_dispatch(dst0, y_row_0, u_near, u_far, v_near, v_far, bpp);
            swizzle_row_inplace(dst0, format);
        }
        {
            let dst1 = &mut output[rgb1_start..rgb1_start + row_bytes];
            fill_2uv_dispatch(dst1, y_row_1, u_far, u_near, v_far, v_near, bpp);
            swizzle_row_inplace(dst1, format);
        }

        y_row_idx += 2;
        uv_row_idx += 1;
    }

    // If height is even, the last row has only one chroma row (mirror bottom)
    if y_row_idx < height {
        let y_start = y_row_idx * y_stride;
        let uv_start = uv_row_idx * uv_stride;
        let rgb_start = y_row_idx * dst_stride;
        let dst_row = &mut output[rgb_start..rgb_start + row_bytes];

        fill_1uv_row(
            dst_row,
            &ybuf[y_start..y_start + width],
            &ubuf[uv_start..uv_start + chroma_width],
            &vbuf[uv_start..uv_start + chroma_width],
            bpp,
        );
        swizzle_row_inplace(dst_row, format);
    }
}

/// Convert full-frame YUV420 to point-sampled pixels directly into a strided slice.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yuv420_to_slice_sampled(
    ybuf: &[u8],
    ubuf: &[u8],
    vbuf: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    output: &mut [u8],
    dst_stride: usize,
    format: OutputFormat,
) {
    if height == 0 || width == 0 {
        return;
    }
    let bpp = format.bpp();
    let row_bytes = width * bpp;
    let chroma_width = (width + 1) / 2;
    for y in 0..height {
        let out_row = &mut output[y * dst_stride..y * dst_stride + row_bytes];
        let y_row = &ybuf[y * y_stride..][..width];
        let uv_off = (y / 2) * uv_stride;
        let u_row = &ubuf[uv_off..][..chroma_width];
        let v_row = &vbuf[uv_off..][..chroma_width];
        for (x, (dst, &luma)) in out_row.chunks_exact_mut(bpp).zip(y_row).enumerate() {
            write_pixel(dst, luma, u_row[x / 2], v_row[x / 2]);
        }
        swizzle_row_inplace(out_row, format);
    }
}

/// Compute `(src_y_start, dst_img_y_row, num_y_rows)` for macroblock row `mby`.
#[inline]
pub(crate) fn strip_row_range(
    mby: usize,
    mbheight: usize,
    extra_y_rows: usize,
    height: usize,
) -> (usize, usize, usize) {
    let is_first_row = mby == 0;
    let is_last_row = mby == mbheight - 1;

    let (src_y_start, max_y_rows, dst_img_y_row) = if is_first_row && is_last_row {
        (extra_y_rows, 16usize, 0usize)
    } else if is_first_row {
        (extra_y_rows, 16 - extra_y_rows, 0usize)
    } else if is_last_row {
        (0usize, extra_y_rows + 16, mby * 16 - extra_y_rows)
    } else {
        (0usize, 16usize, mby * 16 - extra_y_rows)
    };

    let num_y_rows = max_y_rows.min(height.saturating_sub(dst_img_y_row));
    (src_y_start, dst_img_y_row, num_y_rows)
}

/// Convert a sub-range `sub_start..sub_start + sub_count` of the visible cache
/// rows from one MB row directly into a strided destination slice `dst`.
///
/// Row `k` (`0..sub_count`) is written to `dst[k * dst_stride .. k * dst_stride + width * format.bpp()]`.
/// Padding bytes beyond `width * bpp` on each row (and trailing padding after the last row)
/// are never read or written.
///
/// Unified kernel used by full-frame streaming decode, `Vp8StreamingDecoder`,
/// and direct-to-sink `push_decoder` — guaranteed bit-identical across all paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_cache_rows_substrip(
    cache_y: &[u8],
    cache_u: &[u8],
    cache_v: &[u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    mby: usize,
    mbheight: usize,
    width: usize,
    height: usize,
    sub_start: usize,
    sub_count: usize,
    dst: &mut [u8],
    dst_stride: usize,
    format: OutputFormat,
    prev_last_u_row: &[u8],
    prev_last_v_row: &[u8],
) {
    if sub_count == 0 || width == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = archmage::X64V3Token::summon() {
        x86_impl::convert_cache_rows_substrip_v3(
            token,
            cache_y,
            cache_u,
            cache_v,
            cache_y_stride,
            cache_uv_stride,
            extra_y_rows,
            mby,
            mbheight,
            width,
            height,
            sub_start,
            sub_count,
            dst,
            dst_stride,
            format,
            prev_last_u_row,
            prev_last_v_row,
        );
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(token) = archmage::NeonToken::summon() {
        neon_impl::convert_cache_rows_substrip_neon(
            token,
            cache_y,
            cache_u,
            cache_v,
            cache_y_stride,
            cache_uv_stride,
            extra_y_rows,
            mby,
            mbheight,
            width,
            height,
            sub_start,
            sub_count,
            dst,
            dst_stride,
            format,
            prev_last_u_row,
            prev_last_v_row,
        );
        return;
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(token) = archmage::Wasm128Token::summon() {
        wasm_impl::convert_cache_rows_substrip_wasm128(
            token,
            cache_y,
            cache_u,
            cache_v,
            cache_y_stride,
            cache_uv_stride,
            extra_y_rows,
            mby,
            mbheight,
            width,
            height,
            sub_start,
            sub_count,
            dst,
            dst_stride,
            format,
            prev_last_u_row,
            prev_last_v_row,
        );
        return;
    }

    let bpp = format.bpp();
    let row_bytes = width * bpp;
    let extra_uv_rows = extra_y_rows / 2;
    let is_first_row = mby == 0;
    let (src_y_start, dst_img_y_row, num_y_rows) =
        strip_row_range(mby, mbheight, extra_y_rows, height);
    debug_assert!(sub_start + sub_count <= num_y_rows);

    let chroma_width = (width + 1) / 2;
    let first_cache_img_uv = if is_first_row {
        0isize - extra_uv_rows as isize
    } else {
        (mby * 8 - extra_uv_rows) as isize
    };

    for k in 0..sub_count {
        let i = sub_start + k;
        let cache_y_row = src_y_start + i;
        let img_y_row = dst_img_y_row + i;
        let rgb_offset = k * dst_stride;

        let y_start = cache_y_row * cache_y_stride;
        let y_row = &cache_y[y_start..y_start + width];
        let rgb_row = &mut dst[rgb_offset..rgb_offset + row_bytes];

        let img_uv_row = (img_y_row / 2) as isize;
        let cache_uv_row_signed = img_uv_row - first_cache_img_uv;
        debug_assert!(cache_uv_row_signed >= 0, "cache UV row underflow");
        let cache_uv_row = cache_uv_row_signed as usize;

        let use_1uv = img_y_row == 0 || (img_y_row == height - 1 && height % 2 == 0);

        if use_1uv {
            let uv_start = cache_uv_row * cache_uv_stride;
            fill_1uv_row(
                rgb_row,
                y_row,
                &cache_u[uv_start..uv_start + chroma_width],
                &cache_v[uv_start..uv_start + chroma_width],
                bpp,
            );
        } else if img_y_row % 2 == 1 {
            let near_start = cache_uv_row * cache_uv_stride;
            let far_start = (cache_uv_row + 1) * cache_uv_stride;

            fill_2uv_dispatch(
                rgb_row,
                y_row,
                &cache_u[near_start..near_start + chroma_width],
                &cache_u[far_start..far_start + chroma_width],
                &cache_v[near_start..near_start + chroma_width],
                &cache_v[far_start..far_start + chroma_width],
                bpp,
            );
        } else {
            let near_start = cache_uv_row * cache_uv_stride;
            let img_far_uv = img_uv_row - 1;
            let cache_far_uv = img_far_uv - first_cache_img_uv;

            if cache_far_uv < 0 {
                fill_2uv_dispatch(
                    rgb_row,
                    y_row,
                    &cache_u[near_start..near_start + chroma_width],
                    &prev_last_u_row[..chroma_width],
                    &cache_v[near_start..near_start + chroma_width],
                    &prev_last_v_row[..chroma_width],
                    bpp,
                );
            } else {
                let far_start = cache_far_uv as usize * cache_uv_stride;
                fill_2uv_dispatch(
                    rgb_row,
                    y_row,
                    &cache_u[near_start..near_start + chroma_width],
                    &cache_u[far_start..far_start + chroma_width],
                    &cache_v[near_start..near_start + chroma_width],
                    &cache_v[far_start..far_start + chroma_width],
                    bpp,
                );
            }
        }
        swizzle_row_inplace(rgb_row, format);
    }
}

/// Convert visible cache rows from one MB row directly to a full-frame RGB/RGBA/BGRA buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn convert_cache_rows_to_slice(
    cache_y: &[u8],
    cache_u: &[u8],
    cache_v: &[u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    mby: usize,
    mbheight: usize,
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    format: OutputFormat,
    prev_last_u_row: &[u8],
    prev_last_v_row: &[u8],
) {
    let (_, dst_img_y_row, num_y_rows) = strip_row_range(mby, mbheight, extra_y_rows, height);
    if num_y_rows == 0 {
        return;
    }
    convert_cache_rows_substrip(
        cache_y,
        cache_u,
        cache_v,
        cache_y_stride,
        cache_uv_stride,
        extra_y_rows,
        mby,
        mbheight,
        width,
        height,
        0,
        num_y_rows,
        &mut output[dst_img_y_row * dst_stride..],
        dst_stride,
        format,
        prev_last_u_row,
        prev_last_v_row,
    );
}

/// Dispatch 2-UV row conversion: use fused kernel for RGB (bpp=3), non-fused for RGBA.
#[inline(always)]
fn fill_2uv_dispatch(
    rgb_row: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    if bpp == 3 {
        crate::decoder::yuv_fused::fused_row_2uv(rgb_row, y_row, u_near, u_far, v_near, v_far);
    } else {
        attuned!(
            fill_2uv_row(rgb_row, y_row, u_near, u_far, v_near, v_far, bpp),
            [_v3, _neon, _wasm128, _scalar]
        );
    }
}

// ============================================================================
// Edge row (1 chroma row — first/last row of image)
// ============================================================================

/// Process one Y row with a single chroma row (edge: top or bottom of image).
/// The chroma row serves as both near and far (mirrored).
fn fill_1uv_row(rgb: &mut [u8], y_row: &[u8], u_row: &[u8], v_row: &[u8], bpp: usize) {
    let width = y_row.len();
    if width == 0 {
        return;
    }

    // First pixel
    write_pixel(&mut rgb[..bpp], y_row[0], u_row[0], v_row[0]);

    // Interior: pairs
    let mut yx = 1;
    let mut cx = 0;
    while yx + 1 < width && cx + 1 < u_row.len() {
        // Left pixel of pair
        let u = get_fancy_chroma_value(u_row[cx], u_row[cx + 1], u_row[cx], u_row[cx + 1]);
        let v = get_fancy_chroma_value(v_row[cx], v_row[cx + 1], v_row[cx], v_row[cx + 1]);
        write_pixel(&mut rgb[yx * bpp..(yx + 1) * bpp], y_row[yx], u, v);

        // Right pixel of pair
        let u = get_fancy_chroma_value(u_row[cx + 1], u_row[cx], u_row[cx + 1], u_row[cx]);
        let v = get_fancy_chroma_value(v_row[cx + 1], v_row[cx], v_row[cx + 1], v_row[cx]);
        write_pixel(
            &mut rgb[(yx + 1) * bpp..(yx + 2) * bpp],
            y_row[yx + 1],
            u,
            v,
        );

        yx += 2;
        cx += 1;
    }

    // Last pixel (odd width)
    if yx < width {
        let lc = u_row.len() - 1;
        write_pixel(
            &mut rgb[yx * bpp..(yx + 1) * bpp],
            y_row[yx],
            u_row[lc],
            v_row[lc],
        );
    }
}

// ============================================================================
// Interior row — scalar fallback
// ============================================================================

/// Scalar: process one Y row using two chroma rows (near + far).
fn fill_2uv_row_scalar_t(
    _token: archmage::ScalarToken,
    rgb: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    fill_2uv_row_generic(rgb, y_row, u_near, u_far, v_near, v_far, bpp);
}

/// Shared scalar implementation (used by all non-SIMD tiers and as tail handler).
#[inline(always)]
pub(crate) fn fill_2uv_row_generic(
    rgb: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    let width = y_row.len();
    let chroma_width = u_near.len();
    if width == 0 {
        return;
    }

    // First pixel (mirror left edge)
    {
        let u = get_fancy_chroma_value(u_near[0], u_near[0], u_far[0], u_far[0]);
        let v = get_fancy_chroma_value(v_near[0], v_near[0], v_far[0], v_far[0]);
        write_pixel(&mut rgb[..bpp], y_row[0], u, v);
    }

    // Interior: pairs
    let mut yx = 1;
    let mut cx = 0;
    while yx + 1 < width && cx + 1 < chroma_width {
        {
            let u = get_fancy_chroma_value(u_near[cx], u_near[cx + 1], u_far[cx], u_far[cx + 1]);
            let v = get_fancy_chroma_value(v_near[cx], v_near[cx + 1], v_far[cx], v_far[cx + 1]);
            write_pixel(&mut rgb[yx * bpp..(yx + 1) * bpp], y_row[yx], u, v);
        }
        {
            let u = get_fancy_chroma_value(u_near[cx + 1], u_near[cx], u_far[cx + 1], u_far[cx]);
            let v = get_fancy_chroma_value(v_near[cx + 1], v_near[cx], v_far[cx + 1], v_far[cx]);
            write_pixel(
                &mut rgb[(yx + 1) * bpp..(yx + 2) * bpp],
                y_row[yx + 1],
                u,
                v,
            );
        }
        yx += 2;
        cx += 1;
    }

    // Last pixel (mirror right edge)
    if yx < width {
        let lc = chroma_width - 1;
        let u = get_fancy_chroma_value(u_near[lc], u_near[lc], u_far[lc], u_far[lc]);
        let v = get_fancy_chroma_value(v_near[lc], v_near[lc], v_far[lc], v_far[lc]);
        write_pixel(&mut rgb[yx * bpp..(yx + 1) * bpp], y_row[yx], u, v);
    }
}

// ============================================================================
// x86_64 V3 (AVX2+FMA) — 256-bit paired-row fancy upsample + direct 5-format store
// ============================================================================

#[cfg(target_arch = "x86_64")]
fn fill_2uv_row_v3_t(
    token: archmage::X64V3Token,
    rgb: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    x86_impl::fill_2uv_row_arcane(token, rgb, y_row, u_near, u_far, v_near, v_far, bpp);
}

#[cfg(target_arch = "x86_64")]
mod x86_impl {
    use archmage::intrinsics::x86_64 as simd_mem;
    use archmage::prelude::*;

    use super::OutputFormat;
    use crate::decoder::yuv::{get_fancy_chroma_value, yuv_to_b, yuv_to_g, yuv_to_r};

    const FMT_RGB: u8 = 0;
    const FMT_RGBA: u8 = 1;
    const FMT_BGR: u8 = 2;
    const FMT_BGRA: u8 = 3;
    const FMT_ARGB: u8 = 4;

    #[inline(always)]
    const fn fmt_bpp(fmt: u8) -> usize {
        match fmt {
            FMT_RGB | FMT_BGR => 3,
            _ => 4,
        }
    }

    #[inline(always)]
    fn write_pixel_fmt<const FMT: u8>(dst: &mut [u8], y: u8, u: u8, v: u8) {
        let r = yuv_to_r(y, v);
        let g = yuv_to_g(y, u, v);
        let b = yuv_to_b(y, u);
        match FMT {
            FMT_RGB => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
            FMT_RGBA => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                dst[3] = 255;
            }
            FMT_BGR => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
            }
            FMT_BGRA => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
                dst[3] = 255;
            }
            FMT_ARGB => {
                dst[0] = 255;
                dst[1] = r;
                dst[2] = g;
                dst[3] = b;
            }
            _ => unreachable!(),
        }
    }

    /// 1-UV edge row (first or last image row), writing directly in `FMT`.
    #[inline(always)]
    fn fill_1uv_row_fmt<const FMT: u8>(rgb: &mut [u8], y_row: &[u8], u_row: &[u8], v_row: &[u8]) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        if width == 0 {
            return;
        }

        write_pixel_fmt::<FMT>(&mut rgb[..bpp], y_row[0], u_row[0], v_row[0]);

        let mut yx = 1usize;
        let mut cx = 0usize;
        while yx + 1 < width && cx + 1 < u_row.len() {
            let u = get_fancy_chroma_value(u_row[cx], u_row[cx + 1], u_row[cx], u_row[cx + 1]);
            let v = get_fancy_chroma_value(v_row[cx], v_row[cx + 1], v_row[cx], v_row[cx + 1]);
            write_pixel_fmt::<FMT>(&mut rgb[yx * bpp..(yx + 1) * bpp], y_row[yx], u, v);

            let u = get_fancy_chroma_value(u_row[cx + 1], u_row[cx], u_row[cx + 1], u_row[cx]);
            let v = get_fancy_chroma_value(v_row[cx + 1], v_row[cx], v_row[cx + 1], v_row[cx]);
            write_pixel_fmt::<FMT>(
                &mut rgb[(yx + 1) * bpp..(yx + 2) * bpp],
                y_row[yx + 1],
                u,
                v,
            );

            yx += 2;
            cx += 1;
        }

        if yx < width {
            let lc = u_row.len() - 1;
            write_pixel_fmt::<FMT>(
                &mut rgb[yx * bpp..(yx + 1) * bpp],
                y_row[yx],
                u_row[lc],
                v_row[lc],
            );
        }
    }

    /// AVX2 256-bit paired fancy upsample: 32 chroma quads → BOTH top-row `(top_d1, top_d2)`
    /// AND bottom-row `(bot_d1, bot_d2)` in one pass (reuses `m1`, `m2` via exact symmetry).
    #[attune(v3, import_intrinsics, inline(hint))]
    fn fancy_upsample_32_pair_avx2(
        a: __m256i,
        b: __m256i,
        c: __m256i,
        d: __m256i,
    ) -> (__m256i, __m256i, __m256i, __m256i) {
        let one = _mm256_set1_epi8(1);
        let s = _mm256_avg_epu8(a, d);
        let t = _mm256_avg_epu8(b, c);
        let st = _mm256_xor_si256(s, t);
        let ad = _mm256_xor_si256(a, d);
        let bc = _mm256_xor_si256(b, c);

        let k = _mm256_sub_epi8(
            _mm256_avg_epu8(s, t),
            _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(ad, bc), st), one),
        );

        let m1 = _mm256_sub_epi8(
            _mm256_avg_epu8(k, t),
            _mm256_and_si256(
                _mm256_or_si256(_mm256_and_si256(bc, st), _mm256_xor_si256(k, t)),
                one,
            ),
        );

        let m2 = _mm256_sub_epi8(
            _mm256_avg_epu8(k, s),
            _mm256_and_si256(
                _mm256_or_si256(_mm256_and_si256(ad, st), _mm256_xor_si256(k, s)),
                one,
            ),
        );

        let top_d1 = _mm256_avg_epu8(a, m1);
        let top_d2 = _mm256_avg_epu8(b, m2);
        let bot_d1 = _mm256_avg_epu8(c, m2);
        let bot_d2 = _mm256_avg_epu8(d, m1);
        (top_d1, top_d2, bot_d1, bot_d2)
    }

    /// AVX2 256-bit single-row fancy upsample: 32 chroma quads → `(diag1, diag2)`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn fancy_upsample_32_single_avx2(
        a: __m256i,
        b: __m256i,
        c: __m256i,
        d: __m256i,
    ) -> (__m256i, __m256i) {
        let one = _mm256_set1_epi8(1);
        let s = _mm256_avg_epu8(a, d);
        let t = _mm256_avg_epu8(b, c);
        let st = _mm256_xor_si256(s, t);
        let ad = _mm256_xor_si256(a, d);
        let bc = _mm256_xor_si256(b, c);

        let k = _mm256_sub_epi8(
            _mm256_avg_epu8(s, t),
            _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(ad, bc), st), one),
        );

        let m1 = _mm256_sub_epi8(
            _mm256_avg_epu8(k, t),
            _mm256_and_si256(
                _mm256_or_si256(_mm256_and_si256(bc, st), _mm256_xor_si256(k, t)),
                one,
            ),
        );

        let m2 = _mm256_sub_epi8(
            _mm256_avg_epu8(k, s),
            _mm256_and_si256(
                _mm256_or_si256(_mm256_and_si256(ad, st), _mm256_xor_si256(k, s)),
                one,
            ),
        );

        (_mm256_avg_epu8(a, m1), _mm256_avg_epu8(b, m2))
    }

    /// 128-bit paired fancy upsample: 16 chroma quads → top `(t1, t2)` and bottom `(b1, b2)`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn fancy_upsample_16_pair_sse2(
        a: __m128i,
        b: __m128i,
        c: __m128i,
        d: __m128i,
    ) -> (__m128i, __m128i, __m128i, __m128i) {
        let one = _mm_set1_epi8(1);
        let s = _mm_avg_epu8(a, d);
        let t = _mm_avg_epu8(b, c);
        let st = _mm_xor_si128(s, t);
        let ad = _mm_xor_si128(a, d);
        let bc = _mm_xor_si128(b, c);

        let k = _mm_sub_epi8(
            _mm_avg_epu8(s, t),
            _mm_and_si128(_mm_or_si128(_mm_or_si128(ad, bc), st), one),
        );

        let m1 = _mm_sub_epi8(
            _mm_avg_epu8(k, t),
            _mm_and_si128(
                _mm_or_si128(_mm_and_si128(bc, st), _mm_xor_si128(k, t)),
                one,
            ),
        );

        let m2 = _mm_sub_epi8(
            _mm_avg_epu8(k, s),
            _mm_and_si128(
                _mm_or_si128(_mm_and_si128(ad, st), _mm_xor_si128(k, s)),
                one,
            ),
        );

        (
            _mm_avg_epu8(a, m1),
            _mm_avg_epu8(b, m2),
            _mm_avg_epu8(c, m2),
            _mm_avg_epu8(d, m1),
        )
    }

    /// Convert 16 YUV444 pixels (u8 in high byte of each u16 lane) → (R, G, B) i16x16.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn yuv_to_rgb_16_avx2(y: __m256i, u: __m256i, v: __m256i) -> (__m256i, __m256i, __m256i) {
        let k19077 = _mm256_set1_epi16(19077);
        let k26149 = _mm256_set1_epi16(26149);
        let k14234 = _mm256_set1_epi16(14234);
        let k33050 = _mm256_set1_epi16(33050u16 as i16);
        let k17685 = _mm256_set1_epi16(17685);
        let k6419 = _mm256_set1_epi16(6419);
        let k13320 = _mm256_set1_epi16(13320);
        let k8708 = _mm256_set1_epi16(8708);

        let y1 = _mm256_mulhi_epu16(y, k19077);

        let r0 = _mm256_mulhi_epu16(v, k26149);
        let r1 = _mm256_sub_epi16(y1, k14234);
        let r2 = _mm256_add_epi16(r1, r0);
        let r = _mm256_srai_epi16(r2, 6);

        let g0 = _mm256_mulhi_epu16(u, k6419);
        let g1 = _mm256_mulhi_epu16(v, k13320);
        let g2 = _mm256_add_epi16(y1, k8708);
        let g3 = _mm256_add_epi16(g0, g1);
        let g4 = _mm256_sub_epi16(g2, g3);
        let g = _mm256_srai_epi16(g4, 6);

        let b0 = _mm256_mulhi_epu16(u, k33050);
        let b1 = _mm256_adds_epu16(b0, y1);
        let b2 = _mm256_subs_epu16(b1, k17685);
        let b = _mm256_srli_epi16(b2, 6);

        (r, g, b)
    }

    /// Pack 3 channels (16 pixels per 128-bit lane) → 48 bytes per lane via `vpshufb`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn store_3ch_32_split_avx2(
        c0: __m256i,
        c1: __m256i,
        c2: __m256i,
        out_lo: &mut [u8; 48],
        out_hi: &mut [u8; 48],
    ) {
        let m0_c0 = _mm256_setr_epi8(
            0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5, //
            0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5,
        );
        let m0_c1 = _mm256_setr_epi8(
            -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, //
            -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1,
        );
        let m0_c2 = _mm256_setr_epi8(
            -1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, //
            -1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1,
        );
        let v0 = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_shuffle_epi8(c0, m0_c0),
                _mm256_shuffle_epi8(c1, m0_c1),
            ),
            _mm256_shuffle_epi8(c2, m0_c2),
        );

        let m1_c0 = _mm256_setr_epi8(
            -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1, //
            -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1,
        );
        let m1_c1 = _mm256_setr_epi8(
            5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, //
            5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10,
        );
        let m1_c2 = _mm256_setr_epi8(
            -1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, //
            -1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1,
        );
        let v1 = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_shuffle_epi8(c0, m1_c0),
                _mm256_shuffle_epi8(c1, m1_c1),
            ),
            _mm256_shuffle_epi8(c2, m1_c2),
        );

        let m2_c0 = _mm256_setr_epi8(
            -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1, //
            -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1,
        );
        let m2_c1 = _mm256_setr_epi8(
            -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, //
            -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1,
        );
        let m2_c2 = _mm256_setr_epi8(
            10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, //
            10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15,
        );
        let v2 = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_shuffle_epi8(c0, m2_c0),
                _mm256_shuffle_epi8(c1, m2_c1),
            ),
            _mm256_shuffle_epi8(c2, m2_c2),
        );

        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_lo[0..16]).unwrap(),
            _mm256_castsi256_si128(v0),
        );
        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_lo[16..32]).unwrap(),
            _mm256_castsi256_si128(v1),
        );
        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_lo[32..48]).unwrap(),
            _mm256_castsi256_si128(v2),
        );

        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_hi[0..16]).unwrap(),
            _mm256_extracti128_si256::<1>(v0),
        );
        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_hi[16..32]).unwrap(),
            _mm256_extracti128_si256::<1>(v1),
        );
        simd_mem::_mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut out_hi[32..48]).unwrap(),
            _mm256_extracti128_si256::<1>(v2),
        );
    }

    /// Pack 4 channels (16 pixels per 128-bit lane) → 64 bytes per lane via 256-bit stores.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn store_4ch_32_split_avx2(
        c0: __m256i,
        c1: __m256i,
        c2: __m256i,
        c3: __m256i,
        out_lo: &mut [u8; 64],
        out_hi: &mut [u8; 64],
    ) {
        let c01_lo = _mm256_unpacklo_epi8(c0, c1);
        let c01_hi = _mm256_unpackhi_epi8(c0, c1);
        let c23_lo = _mm256_unpacklo_epi8(c2, c3);
        let c23_hi = _mm256_unpackhi_epi8(c2, c3);

        let p0 = _mm256_unpacklo_epi16(c01_lo, c23_lo);
        let p1 = _mm256_unpackhi_epi16(c01_lo, c23_lo);
        let p2 = _mm256_unpacklo_epi16(c01_hi, c23_hi);
        let p3 = _mm256_unpackhi_epi16(c01_hi, c23_hi);

        let lo0 = _mm256_permute2x128_si256::<0x20>(p0, p1);
        let lo1 = _mm256_permute2x128_si256::<0x20>(p2, p3);
        let hi0 = _mm256_permute2x128_si256::<0x31>(p0, p1);
        let hi1 = _mm256_permute2x128_si256::<0x31>(p2, p3);

        simd_mem::_mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut out_lo[0..32]).unwrap(), lo0);
        simd_mem::_mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut out_lo[32..64]).unwrap(), lo1);
        simd_mem::_mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut out_hi[0..32]).unwrap(), hi0);
        simd_mem::_mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut out_hi[32..64]).unwrap(), hi1);
    }

    /// Convert 32 YUV444 pixels (16 in lane 0, 16 in lane 1) and store directly in `FMT`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn convert_and_store_32_split_avx2<const FMT: u8>(
        y: __m256i,
        u: __m256i,
        v: __m256i,
        out_lo: &mut [u8],
        out_hi: &mut [u8],
    ) {
        let zero = _mm256_setzero_si256();
        let (r0, g0, b0) = yuv_to_rgb_16_avx2(
            _mm256_unpacklo_epi8(zero, y),
            _mm256_unpacklo_epi8(zero, u),
            _mm256_unpacklo_epi8(zero, v),
        );
        let (r1, g1, b1) = yuv_to_rgb_16_avx2(
            _mm256_unpackhi_epi8(zero, y),
            _mm256_unpackhi_epi8(zero, u),
            _mm256_unpackhi_epi8(zero, v),
        );
        let r = _mm256_packus_epi16(r0, r1);
        let g = _mm256_packus_epi16(g0, g1);
        let b = _mm256_packus_epi16(b0, b1);

        match FMT {
            FMT_RGB => store_3ch_32_split_avx2(
                r,
                g,
                b,
                <&mut [u8; 48]>::try_from(out_lo).unwrap(),
                <&mut [u8; 48]>::try_from(out_hi).unwrap(),
            ),
            FMT_BGR => store_3ch_32_split_avx2(
                b,
                g,
                r,
                <&mut [u8; 48]>::try_from(out_lo).unwrap(),
                <&mut [u8; 48]>::try_from(out_hi).unwrap(),
            ),
            FMT_RGBA => {
                let alpha = _mm256_set1_epi8(-1i8);
                store_4ch_32_split_avx2(
                    r,
                    g,
                    b,
                    alpha,
                    <&mut [u8; 64]>::try_from(out_lo).unwrap(),
                    <&mut [u8; 64]>::try_from(out_hi).unwrap(),
                );
            }
            FMT_BGRA => {
                let alpha = _mm256_set1_epi8(-1i8);
                store_4ch_32_split_avx2(
                    b,
                    g,
                    r,
                    alpha,
                    <&mut [u8; 64]>::try_from(out_lo).unwrap(),
                    <&mut [u8; 64]>::try_from(out_hi).unwrap(),
                );
            }
            FMT_ARGB => {
                let alpha = _mm256_set1_epi8(-1i8);
                store_4ch_32_split_avx2(
                    alpha,
                    r,
                    g,
                    b,
                    <&mut [u8; 64]>::try_from(out_lo).unwrap(),
                    <&mut [u8; 64]>::try_from(out_hi).unwrap(),
                );
            }
            _ => unreachable!(),
        }
    }

    /// Emit 64 pixels for one row given already-upsampled 256-bit `(u_d1, u_d2, v_d1, v_d2)`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn emit_64_row_avx2<const FMT: u8>(
        y: &[u8; 64],
        u_d1: __m256i,
        u_d2: __m256i,
        v_d1: __m256i,
        v_d2: __m256i,
        out: &mut [u8],
    ) {
        let u_lo = _mm256_unpacklo_epi8(u_d1, u_d2); // lane 0: 0..16, lane 1: 32..48
        let u_hi = _mm256_unpackhi_epi8(u_d1, u_d2); // lane 0: 16..32, lane 1: 48..64
        let v_lo = _mm256_unpacklo_epi8(v_d1, v_d2);
        let v_hi = _mm256_unpackhi_epi8(v_d1, v_d2);

        let y0 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&y[0..16]).unwrap());
        let y1 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&y[16..32]).unwrap());
        let y2 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&y[32..48]).unwrap());
        let y3 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&y[48..64]).unwrap());
        let y_lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(y0), y2);
        let y_hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(y1), y3);

        let q = 16 * fmt_bpp(FMT);
        let (p0, rest) = out.split_at_mut(q);
        let (p1, rest) = rest.split_at_mut(q);
        let (p2, p3) = rest.split_at_mut(q);

        convert_and_store_32_split_avx2::<FMT>(y_lo, u_lo, v_lo, p0, p2);
        convert_and_store_32_split_avx2::<FMT>(y_hi, u_hi, v_hi, p1, p3);
    }

    /// Emit 32 pixels for one row given already-upsampled 128-bit `(u_d1, u_d2, v_d1, v_d2)`.
    #[attune(v3, import_intrinsics, inline(hint))]
    fn emit_32_row_avx2<const FMT: u8>(
        y: &[u8; 32],
        u_d1: __m128i,
        u_d2: __m128i,
        v_d1: __m128i,
        v_d2: __m128i,
        out: &mut [u8],
    ) {
        let u = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(u_d1, u_d2)),
            _mm_unpackhi_epi8(u_d1, u_d2),
        );
        let v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(v_d1, v_d2)),
            _mm_unpackhi_epi8(v_d1, v_d2),
        );
        let y_vec = simd_mem::_mm256_loadu_si256(y);

        let q = 16 * fmt_bpp(FMT);
        let (p0, p1) = out.split_at_mut(q);
        convert_and_store_32_split_avx2::<FMT>(y_vec, u, v, p0, p1);
    }

    /// Paired-row AVX2 fancy upsample + YUV→`FMT` conversion:
    /// `dst_top` uses `(near = top, far = bot)`, `dst_bot` uses `(near = bot, far = top)`.
    #[attune(v3, import_intrinsics, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn fill_2uv_pair_avx2<const FMT: u8>(
        dst_top: &mut [u8],
        dst_bot: &mut [u8],
        y_top: &[u8],
        y_bot: &[u8],
        u_top: &[u8],
        u_bot: &[u8],
        v_top: &[u8],
        v_bot: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_top.len();
        let chroma_width = u_top.len();
        if width == 0 {
            return;
        }

        // Left edge pixel (x = 0)
        {
            let ut = get_fancy_chroma_value(u_top[0], u_top[0], u_bot[0], u_bot[0]);
            let vt = get_fancy_chroma_value(v_top[0], v_top[0], v_bot[0], v_bot[0]);
            write_pixel_fmt::<FMT>(&mut dst_top[..bpp], y_top[0], ut, vt);

            let ub = get_fancy_chroma_value(u_bot[0], u_bot[0], u_top[0], u_top[0]);
            let vb = get_fancy_chroma_value(v_bot[0], v_bot[0], v_top[0], v_top[0]);
            write_pixel_fmt::<FMT>(&mut dst_bot[..bpp], y_bot[0], ub, vb);
        }

        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step64 = 64 * bpp;
        let step32 = 32 * bpp;

        // 64 Y pixels × 2 rows = 128 output pixels per AVX2 iteration!
        while yx + 64 <= width && cx + 33 <= chroma_width {
            let ut = <&[u8; 33]>::try_from(&u_top[cx..cx + 33]).unwrap();
            let ub = <&[u8; 33]>::try_from(&u_bot[cx..cx + 33]).unwrap();
            let vt = <&[u8; 33]>::try_from(&v_top[cx..cx + 33]).unwrap();
            let vb = <&[u8; 33]>::try_from(&v_bot[cx..cx + 33]).unwrap();

            let (ut1, ut2, ub1, ub2) = fancy_upsample_32_pair_avx2(
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&ut[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&ut[1..33]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&ub[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&ub[1..33]).unwrap()),
            );
            let (vt1, vt2, vb1, vb2) = fancy_upsample_32_pair_avx2(
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vt[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vt[1..33]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vb[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vb[1..33]).unwrap()),
            );

            emit_64_row_avx2::<FMT>(
                <&[u8; 64]>::try_from(&y_top[yx..yx + 64]).unwrap(),
                ut1,
                ut2,
                vt1,
                vt2,
                &mut dst_top[off..off + step64],
            );
            emit_64_row_avx2::<FMT>(
                <&[u8; 64]>::try_from(&y_bot[yx..yx + 64]).unwrap(),
                ub1,
                ub2,
                vb1,
                vb2,
                &mut dst_bot[off..off + step64],
            );

            yx += 64;
            cx += 32;
            off += step64;
        }

        // 32 Y pixels × 2 rows tail
        if yx + 32 <= width && cx + 17 <= chroma_width {
            let ut = <&[u8; 17]>::try_from(&u_top[cx..cx + 17]).unwrap();
            let ub = <&[u8; 17]>::try_from(&u_bot[cx..cx + 17]).unwrap();
            let vt = <&[u8; 17]>::try_from(&v_top[cx..cx + 17]).unwrap();
            let vb = <&[u8; 17]>::try_from(&v_bot[cx..cx + 17]).unwrap();

            let (ut1, ut2, ub1, ub2) = fancy_upsample_16_pair_sse2(
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&ut[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&ut[1..17]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&ub[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&ub[1..17]).unwrap()),
            );
            let (vt1, vt2, vb1, vb2) = fancy_upsample_16_pair_sse2(
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vt[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vt[1..17]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vb[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vb[1..17]).unwrap()),
            );

            emit_32_row_avx2::<FMT>(
                <&[u8; 32]>::try_from(&y_top[yx..yx + 32]).unwrap(),
                ut1,
                ut2,
                vt1,
                vt2,
                &mut dst_top[off..off + step32],
            );
            emit_32_row_avx2::<FMT>(
                <&[u8; 32]>::try_from(&y_bot[yx..yx + 32]).unwrap(),
                ub1,
                ub2,
                vb1,
                vb2,
                &mut dst_bot[off..off + step32],
            );

            yx += 32;
            cx += 16;
            off += step32;
        }

        // Scalar remainder
        while yx + 1 < width && cx + 1 < chroma_width {
            let ut0 = get_fancy_chroma_value(u_top[cx], u_top[cx + 1], u_bot[cx], u_bot[cx + 1]);
            let vt0 = get_fancy_chroma_value(v_top[cx], v_top[cx + 1], v_bot[cx], v_bot[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut0, vt0);

            let ut1 = get_fancy_chroma_value(u_top[cx + 1], u_top[cx], u_bot[cx + 1], u_bot[cx]);
            let vt1 = get_fancy_chroma_value(v_top[cx + 1], v_top[cx], v_bot[cx + 1], v_bot[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_top[off + bpp..off + 2 * bpp],
                y_top[yx + 1],
                ut1,
                vt1,
            );

            let ub0 = get_fancy_chroma_value(u_bot[cx], u_bot[cx + 1], u_top[cx], u_top[cx + 1]);
            let vb0 = get_fancy_chroma_value(v_bot[cx], v_bot[cx + 1], v_top[cx], v_top[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub0, vb0);

            let ub1 = get_fancy_chroma_value(u_bot[cx + 1], u_bot[cx], u_top[cx + 1], u_top[cx]);
            let vb1 = get_fancy_chroma_value(v_bot[cx + 1], v_bot[cx], v_top[cx + 1], v_top[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_bot[off + bpp..off + 2 * bpp],
                y_bot[yx + 1],
                ub1,
                vb1,
            );

            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let ut = get_fancy_chroma_value(u_top[lc], u_top[lc], u_bot[lc], u_bot[lc]);
            let vt = get_fancy_chroma_value(v_top[lc], v_top[lc], v_bot[lc], v_bot[lc]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut, vt);

            let ub = get_fancy_chroma_value(u_bot[lc], u_bot[lc], u_top[lc], u_top[lc]);
            let vb = get_fancy_chroma_value(v_bot[lc], v_bot[lc], v_top[lc], v_top[lc]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub, vb);
        }
    }

    /// Single-row AVX2 fancy upsample + YUV→`FMT` conversion (for unpaired MB boundary rows).
    #[attune(v3, import_intrinsics, inline(hint))]
    fn fill_2uv_single_avx2<const FMT: u8>(
        dst: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        let chroma_width = u_near.len();
        if width == 0 {
            return;
        }

        {
            let u = get_fancy_chroma_value(u_near[0], u_near[0], u_far[0], u_far[0]);
            let v = get_fancy_chroma_value(v_near[0], v_near[0], v_far[0], v_far[0]);
            write_pixel_fmt::<FMT>(&mut dst[..bpp], y_row[0], u, v);
        }

        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step64 = 64 * bpp;
        let step32 = 32 * bpp;

        while yx + 64 <= width && cx + 33 <= chroma_width {
            let un = <&[u8; 33]>::try_from(&u_near[cx..cx + 33]).unwrap();
            let uf = <&[u8; 33]>::try_from(&u_far[cx..cx + 33]).unwrap();
            let vn = <&[u8; 33]>::try_from(&v_near[cx..cx + 33]).unwrap();
            let vf = <&[u8; 33]>::try_from(&v_far[cx..cx + 33]).unwrap();

            let (ud1, ud2) = fancy_upsample_32_single_avx2(
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&un[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&un[1..33]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&uf[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&uf[1..33]).unwrap()),
            );
            let (vd1, vd2) = fancy_upsample_32_single_avx2(
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vn[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vn[1..33]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vf[0..32]).unwrap()),
                simd_mem::_mm256_loadu_si256(<&[u8; 32]>::try_from(&vf[1..33]).unwrap()),
            );

            emit_64_row_avx2::<FMT>(
                <&[u8; 64]>::try_from(&y_row[yx..yx + 64]).unwrap(),
                ud1,
                ud2,
                vd1,
                vd2,
                &mut dst[off..off + step64],
            );

            yx += 64;
            cx += 32;
            off += step64;
        }

        if yx + 32 <= width && cx + 17 <= chroma_width {
            let un = <&[u8; 17]>::try_from(&u_near[cx..cx + 17]).unwrap();
            let uf = <&[u8; 17]>::try_from(&u_far[cx..cx + 17]).unwrap();
            let vn = <&[u8; 17]>::try_from(&v_near[cx..cx + 17]).unwrap();
            let vf = <&[u8; 17]>::try_from(&v_far[cx..cx + 17]).unwrap();

            let (ud1, ud2, _, _) = fancy_upsample_16_pair_sse2(
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&un[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&un[1..17]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&uf[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&uf[1..17]).unwrap()),
            );
            let (vd1, vd2, _, _) = fancy_upsample_16_pair_sse2(
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vn[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vn[1..17]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vf[0..16]).unwrap()),
                simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&vf[1..17]).unwrap()),
            );

            emit_32_row_avx2::<FMT>(
                <&[u8; 32]>::try_from(&y_row[yx..yx + 32]).unwrap(),
                ud1,
                ud2,
                vd1,
                vd2,
                &mut dst[off..off + step32],
            );

            yx += 32;
            cx += 16;
            off += step32;
        }

        while yx + 1 < width && cx + 1 < chroma_width {
            let u0 = get_fancy_chroma_value(u_near[cx], u_near[cx + 1], u_far[cx], u_far[cx + 1]);
            let v0 = get_fancy_chroma_value(v_near[cx], v_near[cx + 1], v_far[cx], v_far[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u0, v0);

            let u1 = get_fancy_chroma_value(u_near[cx + 1], u_near[cx], u_far[cx + 1], u_far[cx]);
            let v1 = get_fancy_chroma_value(v_near[cx + 1], v_near[cx], v_far[cx + 1], v_far[cx]);
            write_pixel_fmt::<FMT>(&mut dst[off + bpp..off + 2 * bpp], y_row[yx + 1], u1, v1);

            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let u = get_fancy_chroma_value(u_near[lc], u_near[lc], u_far[lc], u_far[lc]);
            let v = get_fancy_chroma_value(v_near[lc], v_near[lc], v_far[lc], v_far[lc]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u, v);
        }
    }

    #[attune(v3, import_intrinsics, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn convert_cache_rows_substrip_fmt<const FMT: u8>(
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let extra_uv_rows = extra_y_rows / 2;
        let is_first_row = mby == 0;
        let (src_y_start, dst_img_y_row, num_y_rows) =
            super::strip_row_range(mby, mbheight, extra_y_rows, height);
        debug_assert!(sub_start + sub_count <= num_y_rows);

        let chroma_width = (width + 1) / 2;
        let first_cache_img_uv = if is_first_row {
            0isize - extra_uv_rows as isize
        } else {
            (mby * 8 - extra_uv_rows) as isize
        };

        let mut k = 0usize;
        while k < sub_count {
            let i = sub_start + k;
            let cache_y_row = src_y_start + i;
            let img_y_row = dst_img_y_row + i;
            let img_uv_row = (img_y_row / 2) as isize;
            let cache_uv_row_signed = img_uv_row - first_cache_img_uv;
            debug_assert!(cache_uv_row_signed >= 0, "cache UV row underflow");
            let cache_uv_row = cache_uv_row_signed as usize;

            let use_1uv = img_y_row == 0 || (img_y_row == height - 1 && height % 2 == 0);
            if use_1uv {
                let y_start = cache_y_row * cache_y_stride;
                let uv_start = cache_uv_row * cache_uv_stride;
                let rgb_offset = k * dst_stride;
                fill_1uv_row_fmt::<FMT>(
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[uv_start..uv_start + chroma_width],
                    &cache_v[uv_start..uv_start + chroma_width],
                );
                k += 1;
            } else if img_y_row % 2 == 1 {
                let near_start = cache_uv_row * cache_uv_stride;
                let far_start = (cache_uv_row + 1) * cache_uv_stride;
                let u_top = &cache_u[near_start..near_start + chroma_width];
                let u_bot = &cache_u[far_start..far_start + chroma_width];
                let v_top = &cache_v[near_start..near_start + chroma_width];
                let v_bot = &cache_v[far_start..far_start + chroma_width];

                // Note: if `k + 1 < sub_count`, row `img_y_row + 1` is an even row strictly
                // `< height` (since `sub_start + sub_count <= num_y_rows <= height - dst_img_y_row`),
                // so `img_y_row + 1` can NEVER be `height - 1` when `height % 2 == 0` (that's odd!).
                // Thus paired `fill_2uv_pair_avx2` is always exact for `(img_y_row, img_y_row + 1)`.
                if k + 1 < sub_count {
                    let y0_start = cache_y_row * cache_y_stride;
                    let y1_start = (cache_y_row + 1) * cache_y_stride;
                    let rgb0_off = k * dst_stride;
                    let pair_out = &mut dst[rgb0_off..rgb0_off + dst_stride + row_bytes];
                    let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
                    fill_2uv_pair_avx2::<FMT>(
                        &mut r0_full[..row_bytes],
                        &mut r1_full[..row_bytes],
                        &cache_y[y0_start..y0_start + width],
                        &cache_y[y1_start..y1_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 2;
                } else {
                    let y_start = cache_y_row * cache_y_stride;
                    let rgb_offset = k * dst_stride;
                    fill_2uv_single_avx2::<FMT>(
                        &mut dst[rgb_offset..rgb_offset + row_bytes],
                        &cache_y[y_start..y_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 1;
                }
            } else {
                let y_start = cache_y_row * cache_y_stride;
                let rgb_offset = k * dst_stride;
                let near_start = cache_uv_row * cache_uv_stride;
                let img_far_uv = img_uv_row - 1;
                let cache_far_uv = img_far_uv - first_cache_img_uv;
                let (u_far, v_far) = if cache_far_uv < 0 {
                    (
                        &prev_last_u_row[..chroma_width],
                        &prev_last_v_row[..chroma_width],
                    )
                } else {
                    let far_start = cache_far_uv as usize * cache_uv_stride;
                    (
                        &cache_u[far_start..far_start + chroma_width],
                        &cache_v[far_start..far_start + chroma_width],
                    )
                };
                fill_2uv_single_avx2::<FMT>(
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[near_start..near_start + chroma_width],
                    u_far,
                    &cache_v[near_start..near_start + chroma_width],
                    v_far,
                );
                k += 1;
            }
        }
    }

    #[attune(v3, import_intrinsics, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn yuv420_to_slice_fmt<const FMT: u8>(
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let chroma_width = (width + 1) / 2;

        fill_1uv_row_fmt::<FMT>(
            &mut output[..row_bytes],
            &ybuf[..width],
            &ubuf[..chroma_width],
            &vbuf[..chroma_width],
        );

        let mut y_row_idx = 1usize;
        let mut uv_row_idx = 0usize;

        while y_row_idx + 1 < height {
            let y0_start = y_row_idx * y_stride;
            let y1_start = (y_row_idx + 1) * y_stride;
            let uv0_start = uv_row_idx * uv_stride;
            let uv1_start = (uv_row_idx + 1) * uv_stride;
            let rgb0_start = y_row_idx * dst_stride;

            let pair_out = &mut output[rgb0_start..rgb0_start + dst_stride + row_bytes];
            let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
            fill_2uv_pair_avx2::<FMT>(
                &mut r0_full[..row_bytes],
                &mut r1_full[..row_bytes],
                &ybuf[y0_start..y0_start + width],
                &ybuf[y1_start..y1_start + width],
                &ubuf[uv0_start..uv0_start + chroma_width],
                &ubuf[uv1_start..uv1_start + chroma_width],
                &vbuf[uv0_start..uv0_start + chroma_width],
                &vbuf[uv1_start..uv1_start + chroma_width],
            );

            y_row_idx += 2;
            uv_row_idx += 1;
        }

        if y_row_idx < height {
            let y_start = y_row_idx * y_stride;
            let uv_start = uv_row_idx * uv_stride;
            let rgb_start = y_row_idx * dst_stride;
            fill_1uv_row_fmt::<FMT>(
                &mut output[rgb_start..rgb_start + row_bytes],
                &ybuf[y_start..y_start + width],
                &ubuf[uv_start..uv_start + chroma_width],
                &vbuf[uv_start..uv_start + chroma_width],
            );
        }
    }

    /// Single `#[attune(wrap)]` entry per substrip for streaming cache → strided slice.
    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_cache_rows_substrip_v3(
        _token: X64V3Token,
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                convert_cache_rows_substrip_fmt::<{ $fmt }>(
                    cache_y,
                    cache_u,
                    cache_v,
                    cache_y_stride,
                    cache_uv_stride,
                    extra_y_rows,
                    mby,
                    mbheight,
                    width,
                    height,
                    sub_start,
                    sub_count,
                    dst,
                    dst_stride,
                    prev_last_u_row,
                    prev_last_v_row,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    /// Single `#[attune(wrap)]` entry for full-frame YUV420 → strided slice.
    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn yuv420_to_slice_v3(
        _token: X64V3Token,
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                yuv420_to_slice_fmt::<{ $fmt }>(
                    ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    /// Single `#[attune(wrap)]` entry point for one interior row (used by unit tests & strip helper).
    #[attune(wrap)]
    pub(super) fn fill_2uv_row_arcane(
        _token: X64V3Token,
        rgb: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
        bpp: usize,
    ) {
        if bpp == 3 {
            fill_2uv_single_avx2::<FMT_RGB>(rgb, y_row, u_near, u_far, v_near, v_far);
        } else {
            fill_2uv_single_avx2::<FMT_RGBA>(rgb, y_row, u_near, u_far, v_near, v_far);
        }
    }
}

// ============================================================================
// aarch64 NEON — fused upsample + YUV→RGB, matching x86 V3 structure
// ============================================================================

#[cfg(target_arch = "aarch64")]
fn fill_2uv_row_neon_t(
    token: archmage::NeonToken,
    rgb: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    neon_impl::fill_2uv_row_arcane(token, rgb, y_row, u_near, u_far, v_near, v_far, bpp);
}

#[cfg(target_arch = "aarch64")]
mod neon_impl {
    use archmage::intrinsics::aarch64 as simd_mem;
    use archmage::prelude::*;

    use super::{OutputFormat, write_pixel};
    use crate::decoder::yuv::{get_fancy_chroma_value, yuv_to_b, yuv_to_g, yuv_to_r};

    const FMT_RGB: u8 = 0;
    const FMT_RGBA: u8 = 1;
    const FMT_BGR: u8 = 2;
    const FMT_BGRA: u8 = 3;
    const FMT_ARGB: u8 = 4;

    #[inline(always)]
    const fn fmt_bpp(fmt: u8) -> usize {
        if fmt == FMT_RGB || fmt == FMT_BGR {
            3
        } else {
            4
        }
    }

    #[inline(always)]
    fn write_pixel_fmt<const FMT: u8>(dst: &mut [u8], y: u8, u: u8, v: u8) {
        let r = yuv_to_r(y, v);
        let g = yuv_to_g(y, u, v);
        let b = yuv_to_b(y, u);
        match FMT {
            FMT_RGB => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
            FMT_RGBA => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                dst[3] = 255;
            }
            FMT_BGR => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
            }
            FMT_BGRA => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
                dst[3] = 255;
            }
            FMT_ARGB => {
                dst[0] = 255;
                dst[1] = r;
                dst[2] = g;
                dst[3] = b;
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn fill_1uv_row_fmt<const FMT: u8>(dst: &mut [u8], y_row: &[u8], u_row: &[u8], v_row: &[u8]) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        if width == 0 {
            return;
        }
        write_pixel_fmt::<FMT>(&mut dst[..bpp], y_row[0], u_row[0], v_row[0]);
        let mut yx = 1usize;
        let mut cx = 0usize;
        while yx + 1 < width && cx + 1 < u_row.len() {
            let u0 = get_fancy_chroma_value(u_row[cx], u_row[cx + 1], u_row[cx], u_row[cx + 1]);
            let v0 = get_fancy_chroma_value(v_row[cx], v_row[cx + 1], v_row[cx], v_row[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst[yx * bpp..(yx + 1) * bpp], y_row[yx], u0, v0);
            let u1 = get_fancy_chroma_value(u_row[cx + 1], u_row[cx], u_row[cx + 1], u_row[cx]);
            let v1 = get_fancy_chroma_value(v_row[cx + 1], v_row[cx], v_row[cx + 1], v_row[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst[(yx + 1) * bpp..(yx + 2) * bpp],
                y_row[yx + 1],
                u1,
                v1,
            );
            yx += 2;
            cx += 1;
        }
        if yx < width {
            let lc = u_row.len() - 1;
            write_pixel_fmt::<FMT>(
                &mut dst[yx * bpp..(yx + 1) * bpp],
                y_row[yx],
                u_row[lc],
                v_row[lc],
            );
        }
    }

    /// Paired-row 16-chroma → 32×2 luma-aligned upsampling in 128-bit NEON:
    /// computes shared `(s, t, k, m1, m2)` once for both rows (`top` and `bot`).
    /// Returns `(top_lo16, top_hi16, bot_lo16, bot_hi16)`.
    #[attune(neon, inline(hint))]
    fn upsample_32_pair_neon(
        _token: NeonToken,
        a: uint8x16_t,
        b: uint8x16_t,
        c: uint8x16_t,
        d: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
        let one = vdupq_n_u8(1);
        let s = vrhaddq_u8(a, d);
        let t = vrhaddq_u8(b, c);
        let st = veorq_u8(s, t);
        let ad = veorq_u8(a, d);
        let bc = veorq_u8(b, c);

        let k = vsubq_u8(
            vrhaddq_u8(s, t),
            vandq_u8(vorrq_u8(vorrq_u8(ad, bc), st), one),
        );

        let m1 = vsubq_u8(
            vrhaddq_u8(k, t),
            vandq_u8(vorrq_u8(vandq_u8(bc, st), veorq_u8(k, t)), one),
        );
        let m2 = vsubq_u8(
            vrhaddq_u8(k, s),
            vandq_u8(vorrq_u8(vandq_u8(ad, st), veorq_u8(k, s)), one),
        );

        let top_d1 = vrhaddq_u8(a, m1);
        let top_d2 = vrhaddq_u8(b, m2);
        let bot_d1 = vrhaddq_u8(c, m2);
        let bot_d2 = vrhaddq_u8(d, m1);

        (
            vzip1q_u8(top_d1, top_d2),
            vzip2q_u8(top_d1, top_d2),
            vzip1q_u8(bot_d1, bot_d2),
            vzip2q_u8(bot_d1, bot_d2),
        )
    }

    #[attune(neon, inline(hint))]
    fn convert_and_store_16_fmt_neon<const FMT: u8>(
        token: NeonToken,
        y_vals: uint8x16_t,
        u_vals: uint8x16_t,
        v_vals: uint8x16_t,
        out: &mut [u8],
    ) {
        let (r, g, b) = yuv_to_rgb_16_neon(token, y_vals, u_vals, v_vals);
        match FMT {
            FMT_RGB => {
                simd_mem::vst3q_u8(
                    <&mut [u8; 48]>::try_from(&mut out[..48]).unwrap(),
                    uint8x16x3_t(r, g, b),
                );
            }
            FMT_BGR => {
                simd_mem::vst3q_u8(
                    <&mut [u8; 48]>::try_from(&mut out[..48]).unwrap(),
                    uint8x16x3_t(b, g, r),
                );
            }
            FMT_RGBA => {
                let a = vdupq_n_u8(0xFF);
                simd_mem::vst4q_u8(
                    <&mut [u8; 64]>::try_from(&mut out[..64]).unwrap(),
                    uint8x16x4_t(r, g, b, a),
                );
            }
            FMT_BGRA => {
                let a = vdupq_n_u8(0xFF);
                simd_mem::vst4q_u8(
                    <&mut [u8; 64]>::try_from(&mut out[..64]).unwrap(),
                    uint8x16x4_t(b, g, r, a),
                );
            }
            FMT_ARGB => {
                let a = vdupq_n_u8(0xFF);
                simd_mem::vst4q_u8(
                    <&mut [u8; 64]>::try_from(&mut out[..64]).unwrap(),
                    uint8x16x4_t(a, r, g, b),
                );
            }
            _ => unreachable!(),
        }
    }

    #[attune(neon, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn fill_2uv_pair_neon<const FMT: u8>(
        token: NeonToken,
        dst_top: &mut [u8],
        dst_bot: &mut [u8],
        y_top: &[u8],
        y_bot: &[u8],
        u_top: &[u8],
        u_bot: &[u8],
        v_top: &[u8],
        v_bot: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_top.len();
        let chroma_width = u_top.len();
        if width == 0 {
            return;
        }

        {
            let ut = get_fancy_chroma_value(u_top[0], u_top[0], u_bot[0], u_bot[0]);
            let vt = get_fancy_chroma_value(v_top[0], v_top[0], v_bot[0], v_bot[0]);
            write_pixel_fmt::<FMT>(&mut dst_top[..bpp], y_top[0], ut, vt);

            let ub = get_fancy_chroma_value(u_bot[0], u_bot[0], u_top[0], u_top[0]);
            let vb = get_fancy_chroma_value(v_bot[0], v_bot[0], v_top[0], v_top[0]);
            write_pixel_fmt::<FMT>(&mut dst_bot[..bpp], y_bot[0], ub, vb);
        }

        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step16 = 16 * bpp;
        let step32 = 32 * bpp;

        // 32 Y pixels × 2 rows = 64 output pixels per NEON iteration
        while yx + 32 <= width && cx + 17 <= chroma_width {
            let ut = <&[u8; 17]>::try_from(&u_top[cx..cx + 17]).unwrap();
            let ub = <&[u8; 17]>::try_from(&u_bot[cx..cx + 17]).unwrap();
            let vt = <&[u8; 17]>::try_from(&v_top[cx..cx + 17]).unwrap();
            let vb = <&[u8; 17]>::try_from(&v_bot[cx..cx + 17]).unwrap();

            let (ut0, ut1, ub0, ub1) = upsample_32_pair_neon(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ut[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ut[1..17]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ub[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ub[1..17]).unwrap()),
            );
            let (vt0, vt1, vb0, vb1) = upsample_32_pair_neon(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vt[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vt[1..17]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vb[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vb[1..17]).unwrap()),
            );

            let yt = <&[u8; 32]>::try_from(&y_top[yx..yx + 32]).unwrap();
            let yb = <&[u8; 32]>::try_from(&y_bot[yx..yx + 32]).unwrap();

            let (dt0, dt1) = dst_top[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&yt[0..16]).unwrap()),
                ut0,
                vt0,
                dt0,
            );
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&yt[16..32]).unwrap()),
                ut1,
                vt1,
                dt1,
            );

            let (db0, db1) = dst_bot[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&yb[0..16]).unwrap()),
                ub0,
                vb0,
                db0,
            );
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&yb[16..32]).unwrap()),
                ub1,
                vb1,
                db1,
            );

            yx += 32;
            cx += 16;
            off += step32;
        }

        // 16 Y pixels × 2 rows tail
        if yx + 16 <= width && cx + 9 <= chroma_width {
            let ut = <&[u8; 9]>::try_from(&u_top[cx..cx + 9]).unwrap();
            let ub = <&[u8; 9]>::try_from(&u_bot[cx..cx + 9]).unwrap();
            let vt = <&[u8; 9]>::try_from(&v_top[cx..cx + 9]).unwrap();
            let vb = <&[u8; 9]>::try_from(&v_bot[cx..cx + 9]).unwrap();

            let ua = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&ut[0..8]).unwrap());
            let ub_r = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&ut[1..9]).unwrap());
            let uc = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&ub[0..8]).unwrap());
            let ud = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&ub[1..9]).unwrap());
            let va = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vt[0..8]).unwrap());
            let vb_r = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vt[1..9]).unwrap());
            let vc = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vb[0..8]).unwrap());
            let vd = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vb[1..9]).unwrap());

            let ut_up = upsample_16pixels_neon(token, ua, ub_r, uc, ud);
            let vt_up = upsample_16pixels_neon(token, va, vb_r, vc, vd);
            let ub_up = upsample_16pixels_neon(token, uc, ud, ua, ub_r);
            let vb_up = upsample_16pixels_neon(token, vc, vd, va, vb_r);

            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&y_top[yx..yx + 16]).unwrap()),
                ut_up,
                vt_up,
                &mut dst_top[off..off + step16],
            );
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&y_bot[yx..yx + 16]).unwrap()),
                ub_up,
                vb_up,
                &mut dst_bot[off..off + step16],
            );

            yx += 16;
            cx += 8;
            off += step16;
        }

        // Scalar remainder
        while yx + 1 < width && cx + 1 < chroma_width {
            let ut0 = get_fancy_chroma_value(u_top[cx], u_top[cx + 1], u_bot[cx], u_bot[cx + 1]);
            let vt0 = get_fancy_chroma_value(v_top[cx], v_top[cx + 1], v_bot[cx], v_bot[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut0, vt0);
            let ut1 = get_fancy_chroma_value(u_top[cx + 1], u_top[cx], u_bot[cx + 1], u_bot[cx]);
            let vt1 = get_fancy_chroma_value(v_top[cx + 1], v_top[cx], v_bot[cx + 1], v_bot[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_top[off + bpp..off + 2 * bpp],
                y_top[yx + 1],
                ut1,
                vt1,
            );

            let ub0 = get_fancy_chroma_value(u_bot[cx], u_bot[cx + 1], u_top[cx], u_top[cx + 1]);
            let vb0 = get_fancy_chroma_value(v_bot[cx], v_bot[cx + 1], v_top[cx], v_top[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub0, vb0);
            let ub1 = get_fancy_chroma_value(u_bot[cx + 1], u_bot[cx], u_top[cx + 1], u_top[cx]);
            let vb1 = get_fancy_chroma_value(v_bot[cx + 1], v_bot[cx], v_top[cx + 1], v_top[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_bot[off + bpp..off + 2 * bpp],
                y_bot[yx + 1],
                ub1,
                vb1,
            );

            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let ut = get_fancy_chroma_value(u_top[lc], u_top[lc], u_bot[lc], u_bot[lc]);
            let vt = get_fancy_chroma_value(v_top[lc], v_top[lc], v_bot[lc], v_bot[lc]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut, vt);

            let ub = get_fancy_chroma_value(u_bot[lc], u_bot[lc], u_top[lc], u_top[lc]);
            let vb = get_fancy_chroma_value(v_bot[lc], v_bot[lc], v_top[lc], v_top[lc]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub, vb);
        }
    }

    #[attune(neon, inline(hint))]
    fn fill_2uv_single_neon<const FMT: u8>(
        token: NeonToken,
        dst: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        let chroma_width = u_near.len();
        if width == 0 {
            return;
        }
        {
            let u = get_fancy_chroma_value(u_near[0], u_near[0], u_far[0], u_far[0]);
            let v = get_fancy_chroma_value(v_near[0], v_near[0], v_far[0], v_far[0]);
            write_pixel_fmt::<FMT>(&mut dst[..bpp], y_row[0], u, v);
        }
        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step16 = 16 * bpp;
        let step32 = 32 * bpp;

        while yx + 32 <= width && cx + 17 <= chroma_width {
            let un = <&[u8; 17]>::try_from(&u_near[cx..cx + 17]).unwrap();
            let uf = <&[u8; 17]>::try_from(&u_far[cx..cx + 17]).unwrap();
            let vn = <&[u8; 17]>::try_from(&v_near[cx..cx + 17]).unwrap();
            let vf = <&[u8; 17]>::try_from(&v_far[cx..cx + 17]).unwrap();

            let (u0, u1, _, _) = upsample_32_pair_neon(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&un[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&un[1..17]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&uf[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&uf[1..17]).unwrap()),
            );
            let (v0, v1, _, _) = upsample_32_pair_neon(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vn[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vn[1..17]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vf[0..16]).unwrap()),
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&vf[1..17]).unwrap()),
            );
            let ya = <&[u8; 32]>::try_from(&y_row[yx..yx + 32]).unwrap();
            let (d0, d1) = dst[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ya[0..16]).unwrap()),
                u0,
                v0,
                d0,
            );
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ya[16..32]).unwrap()),
                u1,
                v1,
                d1,
            );
            yx += 32;
            cx += 16;
            off += step32;
        }

        if yx + 16 <= width && cx + 9 <= chroma_width {
            let un = <&[u8; 9]>::try_from(&u_near[cx..cx + 9]).unwrap();
            let uf = <&[u8; 9]>::try_from(&u_far[cx..cx + 9]).unwrap();
            let vn = <&[u8; 9]>::try_from(&v_near[cx..cx + 9]).unwrap();
            let vf = <&[u8; 9]>::try_from(&v_far[cx..cx + 9]).unwrap();
            let u_up = upsample_16pixels_neon(
                token,
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[0..8]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[1..9]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[0..8]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[1..9]).unwrap()),
            );
            let v_up = upsample_16pixels_neon(
                token,
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[0..8]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[1..9]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[0..8]).unwrap()),
                simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[1..9]).unwrap()),
            );
            convert_and_store_16_fmt_neon::<FMT>(
                token,
                simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&y_row[yx..yx + 16]).unwrap()),
                u_up,
                v_up,
                &mut dst[off..off + step16],
            );
            yx += 16;
            cx += 8;
            off += step16;
        }

        while yx + 1 < width && cx + 1 < chroma_width {
            let u0 = get_fancy_chroma_value(u_near[cx], u_near[cx + 1], u_far[cx], u_far[cx + 1]);
            let v0 = get_fancy_chroma_value(v_near[cx], v_near[cx + 1], v_far[cx], v_far[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u0, v0);
            let u1 = get_fancy_chroma_value(u_near[cx + 1], u_near[cx], u_far[cx + 1], u_far[cx]);
            let v1 = get_fancy_chroma_value(v_near[cx + 1], v_near[cx], v_far[cx + 1], v_far[cx]);
            write_pixel_fmt::<FMT>(&mut dst[off + bpp..off + 2 * bpp], y_row[yx + 1], u1, v1);
            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let u = get_fancy_chroma_value(u_near[lc], u_near[lc], u_far[lc], u_far[lc]);
            let v = get_fancy_chroma_value(v_near[lc], v_near[lc], v_far[lc], v_far[lc]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u, v);
        }
    }

    #[attune(neon, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn convert_cache_rows_substrip_fmt_neon<const FMT: u8>(
        token: NeonToken,
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let extra_uv_rows = extra_y_rows / 2;
        let is_first_row = mby == 0;
        let (src_y_start, dst_img_y_row, num_y_rows) =
            super::strip_row_range(mby, mbheight, extra_y_rows, height);
        debug_assert!(sub_start + sub_count <= num_y_rows);

        let chroma_width = (width + 1) / 2;
        let first_cache_img_uv = if is_first_row {
            0isize - extra_uv_rows as isize
        } else {
            (mby * 8 - extra_uv_rows) as isize
        };

        let mut k = 0usize;
        while k < sub_count {
            let i = sub_start + k;
            let cache_y_row = src_y_start + i;
            let img_y_row = dst_img_y_row + i;
            let img_uv_row = (img_y_row / 2) as isize;
            let cache_uv_row = (img_uv_row - first_cache_img_uv) as usize;

            let use_1uv = img_y_row == 0 || (img_y_row == height - 1 && height % 2 == 0);
            if use_1uv {
                let y_start = cache_y_row * cache_y_stride;
                let uv_start = cache_uv_row * cache_uv_stride;
                let rgb_offset = k * dst_stride;
                fill_1uv_row_fmt::<FMT>(
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[uv_start..uv_start + chroma_width],
                    &cache_v[uv_start..uv_start + chroma_width],
                );
                k += 1;
            } else if img_y_row % 2 == 1 {
                let near_start = cache_uv_row * cache_uv_stride;
                let far_start = (cache_uv_row + 1) * cache_uv_stride;
                let u_top = &cache_u[near_start..near_start + chroma_width];
                let u_bot = &cache_u[far_start..far_start + chroma_width];
                let v_top = &cache_v[near_start..near_start + chroma_width];
                let v_bot = &cache_v[far_start..far_start + chroma_width];

                if k + 1 < sub_count {
                    let y0_start = cache_y_row * cache_y_stride;
                    let y1_start = (cache_y_row + 1) * cache_y_stride;
                    let rgb0_off = k * dst_stride;
                    let pair_out = &mut dst[rgb0_off..rgb0_off + dst_stride + row_bytes];
                    let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
                    fill_2uv_pair_neon::<FMT>(
                        token,
                        &mut r0_full[..row_bytes],
                        &mut r1_full[..row_bytes],
                        &cache_y[y0_start..y0_start + width],
                        &cache_y[y1_start..y1_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 2;
                } else {
                    let y_start = cache_y_row * cache_y_stride;
                    let rgb_offset = k * dst_stride;
                    fill_2uv_single_neon::<FMT>(
                        token,
                        &mut dst[rgb_offset..rgb_offset + row_bytes],
                        &cache_y[y_start..y_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 1;
                }
            } else {
                let y_start = cache_y_row * cache_y_stride;
                let rgb_offset = k * dst_stride;
                let near_start = cache_uv_row * cache_uv_stride;
                let cache_far_uv = (img_uv_row - 1) - first_cache_img_uv;
                let (u_far, v_far) = if cache_far_uv < 0 {
                    (
                        &prev_last_u_row[..chroma_width],
                        &prev_last_v_row[..chroma_width],
                    )
                } else {
                    let far_start = cache_far_uv as usize * cache_uv_stride;
                    (
                        &cache_u[far_start..far_start + chroma_width],
                        &cache_v[far_start..far_start + chroma_width],
                    )
                };
                fill_2uv_single_neon::<FMT>(
                    token,
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[near_start..near_start + chroma_width],
                    u_far,
                    &cache_v[near_start..near_start + chroma_width],
                    v_far,
                );
                k += 1;
            }
        }
    }

    #[attune(neon, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn yuv420_to_slice_fmt_neon<const FMT: u8>(
        token: NeonToken,
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let chroma_width = (width + 1) / 2;

        fill_1uv_row_fmt::<FMT>(
            &mut output[..row_bytes],
            &ybuf[..width],
            &ubuf[..chroma_width],
            &vbuf[..chroma_width],
        );

        let mut y_row_idx = 1usize;
        let mut uv_row_idx = 0usize;

        while y_row_idx + 1 < height {
            let y0_start = y_row_idx * y_stride;
            let y1_start = (y_row_idx + 1) * y_stride;
            let uv0_start = uv_row_idx * uv_stride;
            let uv1_start = (uv_row_idx + 1) * uv_stride;
            let rgb0_start = y_row_idx * dst_stride;

            let pair_out = &mut output[rgb0_start..rgb0_start + dst_stride + row_bytes];
            let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
            fill_2uv_pair_neon::<FMT>(
                token,
                &mut r0_full[..row_bytes],
                &mut r1_full[..row_bytes],
                &ybuf[y0_start..y0_start + width],
                &ybuf[y1_start..y1_start + width],
                &ubuf[uv0_start..uv0_start + chroma_width],
                &ubuf[uv1_start..uv1_start + chroma_width],
                &vbuf[uv0_start..uv0_start + chroma_width],
                &vbuf[uv1_start..uv1_start + chroma_width],
            );

            y_row_idx += 2;
            uv_row_idx += 1;
        }

        if y_row_idx < height {
            let y_start = y_row_idx * y_stride;
            let uv_start = uv_row_idx * uv_stride;
            let rgb_start = y_row_idx * dst_stride;
            fill_1uv_row_fmt::<FMT>(
                &mut output[rgb_start..rgb_start + row_bytes],
                &ybuf[y_start..y_start + width],
                &ubuf[uv_start..uv_start + chroma_width],
                &vbuf[uv_start..uv_start + chroma_width],
            );
        }
    }

    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_cache_rows_substrip_neon(
        token: NeonToken,
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                convert_cache_rows_substrip_fmt_neon::<{ $fmt }>(
                    token,
                    cache_y,
                    cache_u,
                    cache_v,
                    cache_y_stride,
                    cache_uv_stride,
                    extra_y_rows,
                    mby,
                    mbheight,
                    width,
                    height,
                    sub_start,
                    sub_count,
                    dst,
                    dst_stride,
                    prev_last_u_row,
                    prev_last_v_row,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn yuv420_to_slice_neon(
        token: NeonToken,
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                yuv420_to_slice_fmt_neon::<{ $fmt }>(
                    token, ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    // YUV→RGB constants matching libwebp's upsampling_neon.c
    // vqdmulh computes (2*a*b) >> 16, so with a = val<<7:
    //   result = (2 * val * 128 * coeff) >> 16 = (val * coeff) >> 8
    // This matches the x86 mulhi_epu16(val<<8, coeff) = (val*coeff) >> 8.
    const K_COEFFS1: [i16; 4] = [19077, 26149, 6419, 13320];
    const R_ROUNDER: i16 = -14234;
    const G_ROUNDER: i16 = 8708;
    const B_ROUNDER: i16 = -17685;
    // 33050 = 32768 + 282; split because 33050 > i16::MAX
    const B_MULT_EXTRA: i16 = 282;

    /// Fancy upsample 8 chroma pairs → 16 luma-aligned chroma values.
    /// Matches libwebp UPSAMPLE_16PIXELS macro (NEON variant).
    /// Input: 8-element halves (near[cx..cx+8], near[cx+1..cx+9], far[..], far[..+1])
    /// Output: 16-element interleaved result.
    #[attune(neon, inline(hint))]
    fn upsample_16pixels_neon(
        _token: NeonToken,
        a: uint8x8_t,
        b: uint8x8_t,
        c: uint8x8_t,
        d: uint8x8_t,
    ) -> uint8x16_t {
        let one = vdup_n_u8(1);

        let s = vrhadd_u8(a, d); // (a+d+1)/2
        let t = vrhadd_u8(b, c); // (b+c+1)/2
        let st = veor_u8(s, t);
        let ad = veor_u8(a, d);
        let bc = veor_u8(b, c);

        let t1 = vorr_u8(ad, bc);
        let t2 = vorr_u8(t1, st);
        let t3 = vand_u8(t2, one);
        let t4 = vrhadd_u8(s, t);
        let k = vsub_u8(t4, t3);

        // m1 = (k + t + 1) / 2 - (((b^c) & (s^t)) | (k^t)) & 1
        let tmp1 = vrhadd_u8(k, t);
        let tmp2 = vand_u8(bc, st);
        let tmp3 = veor_u8(k, t);
        let tmp4 = vorr_u8(tmp2, tmp3);
        let tmp5 = vand_u8(tmp4, one);
        let m1 = vsub_u8(tmp1, tmp5);

        // m2 = (k + s + 1) / 2 - (((a^d) & (s^t)) | (k^s)) & 1
        let tmp1 = vrhadd_u8(k, s);
        let tmp2 = vand_u8(ad, st);
        let tmp3 = veor_u8(k, s);
        let tmp4 = vorr_u8(tmp2, tmp3);
        let tmp5 = vand_u8(tmp4, one);
        let m2 = vsub_u8(tmp1, tmp5);

        let diag1 = vrhadd_u8(a, m1);
        let diag2 = vrhadd_u8(b, m2);

        let zip = vzip_u8(diag1, diag2);
        vcombine_u8(zip.0, zip.1)
    }

    /// Convert 16 YUV444 pixels to interleaved RGB and store 48 bytes.
    /// Uses vst3q_u8 for hardware-accelerated RGB interleaving.
    #[attune(neon, inline(hint))]
    fn convert_and_store_rgb16_neon(
        _token: NeonToken,
        y_vals: uint8x16_t,
        u_vals: uint8x16_t,
        v_vals: uint8x16_t,
        rgb: &mut [u8; 48],
    ) {
        let (r, g, b) = yuv_to_rgb_16_neon(_token, y_vals, u_vals, v_vals);

        let rgb_array = uint8x16x3_t(r, g, b);
        simd_mem::vst3q_u8(rgb, rgb_array);
    }

    /// Convert 16 YUV444 pixels to interleaved RGBA and store 64 bytes.
    /// Uses vst4q_u8 for hardware-accelerated RGBA interleaving.
    #[attune(neon, inline(hint))]
    fn convert_and_store_rgba16_neon(
        _token: NeonToken,
        y_vals: uint8x16_t,
        u_vals: uint8x16_t,
        v_vals: uint8x16_t,
        rgba: &mut [u8; 64],
    ) {
        let (r, g, b) = yuv_to_rgb_16_neon(_token, y_vals, u_vals, v_vals);
        let a = vdupq_n_u8(0xFF);

        let rgba_array = uint8x16x4_t(r, g, b, a);
        simd_mem::vst4q_u8(rgba, rgba_array);
    }

    /// Core YUV→RGB conversion for 16 pixels. Returns (R, G, B) as uint8x16_t.
    /// Math matches libwebp upsampling_neon.c exactly.
    #[attune(neon, inline(hint))]
    fn yuv_to_rgb_16_neon(
        _token: NeonToken,
        y_vals: uint8x16_t,
        u_vals: uint8x16_t,
        v_vals: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
        let coeffs1 = simd_mem::vld1_s16(&K_COEFFS1);

        let y_lo = vget_low_u8(y_vals);
        let y_hi = vget_high_u8(y_vals);
        let u_lo = vget_low_u8(u_vals);
        let u_hi = vget_high_u8(u_vals);
        let v_lo = vget_low_u8(v_vals);
        let v_hi = vget_high_u8(v_vals);

        // Widen to i16 and shift left by 7 (multiply by 128)
        let y_lo16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(y_lo));
        let y_hi16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(y_hi));
        let u_lo16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(u_lo));
        let u_hi16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(u_hi));
        let v_lo16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(v_lo));
        let v_hi16 = vreinterpretq_s16_u16(vshll_n_u8::<7>(v_hi));

        // Y * 19077
        let y1_lo = vqdmulhq_lane_s16::<0>(y_lo16, coeffs1);
        let y1_hi = vqdmulhq_lane_s16::<0>(y_hi16, coeffs1);

        // R = Y1 + V*26149 - 14234
        let r_rounder = vdupq_n_s16(R_ROUNDER);
        let r0_lo = vqdmulhq_lane_s16::<1>(v_lo16, coeffs1);
        let r0_hi = vqdmulhq_lane_s16::<1>(v_hi16, coeffs1);
        let r1_lo = vaddq_s16(y1_lo, r_rounder);
        let r1_hi = vaddq_s16(y1_hi, r_rounder);
        let r2_lo = vaddq_s16(r1_lo, r0_lo);
        let r2_hi = vaddq_s16(r1_hi, r0_hi);

        // G = Y1 - U*6419 - V*13320 + 8708
        let g_rounder = vdupq_n_s16(G_ROUNDER);
        let g0_lo = vqdmulhq_lane_s16::<2>(u_lo16, coeffs1);
        let g0_hi = vqdmulhq_lane_s16::<2>(u_hi16, coeffs1);
        let g1_lo = vqdmulhq_lane_s16::<3>(v_lo16, coeffs1);
        let g1_hi = vqdmulhq_lane_s16::<3>(v_hi16, coeffs1);
        let g2_lo = vaddq_s16(y1_lo, g_rounder);
        let g2_hi = vaddq_s16(y1_hi, g_rounder);
        let g3_lo = vaddq_s16(g0_lo, g1_lo);
        let g3_hi = vaddq_s16(g0_hi, g1_hi);
        let g4_lo = vsubq_s16(g2_lo, g3_lo);
        let g4_hi = vsubq_s16(g2_hi, g3_hi);

        // B = Y1 + U*33050 - 17685
        // 33050 = 32768 + 282, split: vqdmulh(U, 282) + U
        let b_rounder = vdupq_n_s16(B_ROUNDER);
        let b0_lo = vqdmulhq_n_s16(u_lo16, B_MULT_EXTRA);
        let b0_hi = vqdmulhq_n_s16(u_hi16, B_MULT_EXTRA);
        let b1_lo = vaddq_s16(b0_lo, vreinterpretq_s16_u16(vshll_n_u8::<7>(u_lo)));
        let b1_hi = vaddq_s16(b0_hi, vreinterpretq_s16_u16(vshll_n_u8::<7>(u_hi)));
        let b2_lo = vaddq_s16(y1_lo, b_rounder);
        let b2_hi = vaddq_s16(y1_hi, b_rounder);
        let b3_lo = vaddq_s16(b2_lo, b1_lo);
        let b3_hi = vaddq_s16(b2_hi, b1_hi);

        // Shift right by 6, clamp to 0..255
        let r_lo = vqshrun_n_s16::<6>(r2_lo);
        let r_hi = vqshrun_n_s16::<6>(r2_hi);
        let g_lo = vqshrun_n_s16::<6>(g4_lo);
        let g_hi = vqshrun_n_s16::<6>(g4_hi);
        let b_lo = vqshrun_n_s16::<6>(b3_lo);
        let b_hi = vqshrun_n_s16::<6>(b3_hi);

        let r = vcombine_u8(r_lo, r_hi);
        let g = vcombine_u8(g_lo, g_hi);
        let b = vcombine_u8(b_lo, b_hi);

        (r, g, b)
    }

    /// Single `#[attune(wrap)]` entry point for one interior row.
    /// Handles both RGB (bpp=3) and RGBA (bpp=4).
    #[attune(wrap)]
    pub(super) fn fill_2uv_row_arcane(
        _token: NeonToken,
        rgb: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
        bpp: usize,
    ) {
        let width = y_row.len();
        let chroma_width = u_near.len();

        if width == 0 {
            return;
        }

        // First pixel (mirror left edge)
        {
            let u = get_fancy_chroma_value(u_near[0], u_near[0], u_far[0], u_far[0]);
            let v = get_fancy_chroma_value(v_near[0], v_near[0], v_far[0], v_far[0]);
            write_pixel(&mut rgb[..bpp], y_row[0], u, v);
        }

        let mut yx: usize = 1;
        let mut cx: usize = 0;
        let mut rgb_off: usize = bpp;

        // 32 Y pixels (16 chroma pairs) per SIMD iteration
        while yx + 32 <= width && cx + 17 <= chroma_width {
            let un: &[u8; 17] = u_near[cx..cx + 17].try_into().unwrap();
            let uf: &[u8; 17] = u_far[cx..cx + 17].try_into().unwrap();
            let vn: &[u8; 17] = v_near[cx..cx + 17].try_into().unwrap();
            let vf: &[u8; 17] = v_far[cx..cx + 17].try_into().unwrap();

            // Load chroma halves (8 samples each) and upsample to 16
            let u_a0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[0..8]).unwrap());
            let u_b0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[1..9]).unwrap());
            let u_c0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[0..8]).unwrap());
            let u_d0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[1..9]).unwrap());
            let u_a1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[8..16]).unwrap());
            let u_b1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[9..17]).unwrap());
            let u_c1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[8..16]).unwrap());
            let u_d1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[9..17]).unwrap());

            let v_a0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[0..8]).unwrap());
            let v_b0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[1..9]).unwrap());
            let v_c0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[0..8]).unwrap());
            let v_d0 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[1..9]).unwrap());
            let v_a1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[8..16]).unwrap());
            let v_b1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[9..17]).unwrap());
            let v_c1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[8..16]).unwrap());
            let v_d1 = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[9..17]).unwrap());

            let u_up0 = upsample_16pixels_neon(_token, u_a0, u_b0, u_c0, u_d0);
            let u_up1 = upsample_16pixels_neon(_token, u_a1, u_b1, u_c1, u_d1);
            let v_up0 = upsample_16pixels_neon(_token, v_a0, v_b0, v_c0, v_d0);
            let v_up1 = upsample_16pixels_neon(_token, v_a1, v_b1, v_c1, v_d1);

            let ya: &[u8; 32] = y_row[yx..yx + 32].try_into().unwrap();
            let y0 = simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ya[0..16]).unwrap());
            let y1 = simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&ya[16..32]).unwrap());

            if bpp == 3 {
                let out: &mut [u8; 96] = (&mut rgb[rgb_off..rgb_off + 96]).try_into().unwrap();
                let (rgb_0, rgb_1) = out.split_at_mut(48);
                convert_and_store_rgb16_neon(
                    _token,
                    y0,
                    u_up0,
                    v_up0,
                    <&mut [u8; 48]>::try_from(rgb_0).unwrap(),
                );
                convert_and_store_rgb16_neon(
                    _token,
                    y1,
                    u_up1,
                    v_up1,
                    <&mut [u8; 48]>::try_from(rgb_1).unwrap(),
                );
            } else {
                let out: &mut [u8; 128] = (&mut rgb[rgb_off..rgb_off + 128]).try_into().unwrap();
                let (rgba_0, rgba_1) = out.split_at_mut(64);
                convert_and_store_rgba16_neon(
                    _token,
                    y0,
                    u_up0,
                    v_up0,
                    <&mut [u8; 64]>::try_from(rgba_0).unwrap(),
                );
                convert_and_store_rgba16_neon(
                    _token,
                    y1,
                    u_up1,
                    v_up1,
                    <&mut [u8; 64]>::try_from(rgba_1).unwrap(),
                );
            }

            yx += 32;
            cx += 16;
            rgb_off += 32 * bpp;
        }

        // 16 Y pixels (8 chroma pairs) per iteration
        while yx + 16 <= width && cx + 9 <= chroma_width {
            let un: &[u8; 9] = u_near[cx..cx + 9].try_into().unwrap();
            let uf: &[u8; 9] = u_far[cx..cx + 9].try_into().unwrap();
            let vn: &[u8; 9] = v_near[cx..cx + 9].try_into().unwrap();
            let vf: &[u8; 9] = v_far[cx..cx + 9].try_into().unwrap();

            let u_a = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[0..8]).unwrap());
            let u_b = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&un[1..9]).unwrap());
            let u_c = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[0..8]).unwrap());
            let u_d = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&uf[1..9]).unwrap());
            let v_a = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[0..8]).unwrap());
            let v_b = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vn[1..9]).unwrap());
            let v_c = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[0..8]).unwrap());
            let v_d = simd_mem::vld1_u8(<&[u8; 8]>::try_from(&vf[1..9]).unwrap());

            let u_up = upsample_16pixels_neon(_token, u_a, u_b, u_c, u_d);
            let v_up = upsample_16pixels_neon(_token, v_a, v_b, v_c, v_d);

            let ya: &[u8; 16] = y_row[yx..yx + 16].try_into().unwrap();
            let y_vec = simd_mem::vld1q_u8(ya);

            if bpp == 3 {
                convert_and_store_rgb16_neon(
                    _token,
                    y_vec,
                    u_up,
                    v_up,
                    <&mut [u8; 48]>::try_from(&mut rgb[rgb_off..rgb_off + 48]).unwrap(),
                );
            } else {
                convert_and_store_rgba16_neon(
                    _token,
                    y_vec,
                    u_up,
                    v_up,
                    <&mut [u8; 64]>::try_from(&mut rgb[rgb_off..rgb_off + 64]).unwrap(),
                );
            }

            yx += 16;
            cx += 8;
            rgb_off += 16 * bpp;
        }

        // Scalar remainder: pairs
        while yx + 1 < width && cx + 1 < chroma_width {
            {
                let u =
                    get_fancy_chroma_value(u_near[cx], u_near[cx + 1], u_far[cx], u_far[cx + 1]);
                let v =
                    get_fancy_chroma_value(v_near[cx], v_near[cx + 1], v_far[cx], v_far[cx + 1]);
                write_pixel(&mut rgb[rgb_off..rgb_off + bpp], y_row[yx], u, v);
            }
            {
                let u =
                    get_fancy_chroma_value(u_near[cx + 1], u_near[cx], u_far[cx + 1], u_far[cx]);
                let v =
                    get_fancy_chroma_value(v_near[cx + 1], v_near[cx], v_far[cx + 1], v_far[cx]);
                write_pixel(
                    &mut rgb[rgb_off + bpp..rgb_off + 2 * bpp],
                    y_row[yx + 1],
                    u,
                    v,
                );
            }
            yx += 2;
            cx += 1;
            rgb_off += 2 * bpp;
        }

        // Last pixel (mirror right edge)
        if yx < width {
            let lc = chroma_width - 1;
            let u = get_fancy_chroma_value(u_near[lc], u_near[lc], u_far[lc], u_far[lc]);
            let v = get_fancy_chroma_value(v_near[lc], v_near[lc], v_far[lc], v_far[lc]);
            write_pixel(&mut rgb[rgb_off..rgb_off + bpp], y_row[yx], u, v);
        }
    }
}

// ============================================================================
// wasm32 SIMD128 — paired-row fused upsample + YUV→RGB/RGBA/BGR/BGRA/ARGB
// ============================================================================

#[cfg(target_arch = "wasm32")]
fn fill_2uv_row_wasm128_t(
    token: archmage::Wasm128Token,
    rgb: &mut [u8],
    y_row: &[u8],
    u_near: &[u8],
    u_far: &[u8],
    v_near: &[u8],
    v_far: &[u8],
    bpp: usize,
) {
    wasm_impl::fill_2uv_row_arcane(token, rgb, y_row, u_near, u_far, v_near, v_far, bpp);
}

#[cfg(target_arch = "wasm32")]
mod wasm_impl {
    use archmage::prelude::*;

    use super::OutputFormat;
    use crate::decoder::yuv::{get_fancy_chroma_value, yuv_to_b, yuv_to_g, yuv_to_r};

    const FMT_RGB: u8 = 0;
    const FMT_RGBA: u8 = 1;
    const FMT_BGR: u8 = 2;
    const FMT_BGRA: u8 = 3;
    const FMT_ARGB: u8 = 4;

    #[inline(always)]
    const fn fmt_bpp(fmt: u8) -> usize {
        if fmt == FMT_RGB || fmt == FMT_BGR {
            3
        } else {
            4
        }
    }

    #[inline(always)]
    fn write_pixel_fmt<const FMT: u8>(dst: &mut [u8], y: u8, u: u8, v: u8) {
        let r = yuv_to_r(y, v);
        let g = yuv_to_g(y, u, v);
        let b = yuv_to_b(y, u);
        match FMT {
            FMT_RGB => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
            FMT_RGBA => {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
                dst[3] = 255;
            }
            FMT_BGR => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
            }
            FMT_BGRA => {
                dst[0] = b;
                dst[1] = g;
                dst[2] = r;
                dst[3] = 255;
            }
            FMT_ARGB => {
                dst[0] = 255;
                dst[1] = r;
                dst[2] = g;
                dst[3] = b;
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn fill_1uv_row_fmt<const FMT: u8>(dst: &mut [u8], y_row: &[u8], u_row: &[u8], v_row: &[u8]) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        if width == 0 {
            return;
        }
        write_pixel_fmt::<FMT>(&mut dst[..bpp], y_row[0], u_row[0], v_row[0]);
        let mut yx = 1usize;
        let mut cx = 0usize;
        while yx + 1 < width && cx + 1 < u_row.len() {
            let u0 = get_fancy_chroma_value(u_row[cx], u_row[cx + 1], u_row[cx], u_row[cx + 1]);
            let v0 = get_fancy_chroma_value(v_row[cx], v_row[cx + 1], v_row[cx], v_row[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst[yx * bpp..(yx + 1) * bpp], y_row[yx], u0, v0);
            let u1 = get_fancy_chroma_value(u_row[cx + 1], u_row[cx], u_row[cx + 1], u_row[cx]);
            let v1 = get_fancy_chroma_value(v_row[cx + 1], v_row[cx], v_row[cx + 1], v_row[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst[(yx + 1) * bpp..(yx + 2) * bpp],
                y_row[yx + 1],
                u1,
                v1,
            );
            yx += 2;
            cx += 1;
        }
        if yx < width {
            let lc = u_row.len() - 1;
            write_pixel_fmt::<FMT>(
                &mut dst[yx * bpp..(yx + 1) * bpp],
                y_row[yx],
                u_row[lc],
                v_row[lc],
            );
        }
    }

    /// Paired-row 16-chroma → 32×2 luma-aligned upsampling in WASM SIMD128:
    /// computes shared `(s, t, k, m1, m2)` once for both rows (`top` and `bot`).
    #[attune(wasm128, inline(hint))]
    fn upsample_32_pair_wasm(
        _token: Wasm128Token,
        a: v128,
        b: v128,
        c: v128,
        d: v128,
    ) -> (v128, v128, v128, v128) {
        let one = u8x16_splat(1);
        let s = u8x16_avgr(a, d);
        let t = u8x16_avgr(b, c);
        let st = v128_xor(s, t);
        let ad = v128_xor(a, d);
        let bc = v128_xor(b, c);

        let k = u8x16_sub(
            u8x16_avgr(s, t),
            v128_and(v128_or(v128_or(ad, bc), st), one),
        );
        let m1 = u8x16_sub(
            u8x16_avgr(k, t),
            v128_and(v128_or(v128_and(bc, st), v128_xor(k, t)), one),
        );
        let m2 = u8x16_sub(
            u8x16_avgr(k, s),
            v128_and(v128_or(v128_and(ad, st), v128_xor(k, s)), one),
        );

        let top_d1 = u8x16_avgr(a, m1);
        let top_d2 = u8x16_avgr(b, m2);
        let bot_d1 = u8x16_avgr(c, m2);
        let bot_d2 = u8x16_avgr(d, m1);

        let top_lo =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(top_d1, top_d2);
        let top_hi = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
            top_d1, top_d2,
        );
        let bot_lo =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(bot_d1, bot_d2);
        let bot_hi = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
            bot_d1, bot_d2,
        );
        (top_lo, top_hi, bot_lo, bot_hi)
    }

    #[attune(wasm128, inline(hint))]
    fn mulhi_epu16_wasm(_token: Wasm128Token, a: v128, b: v128) -> v128 {
        let lo = u32x4_shr(u32x4_extmul_low_u16x8(a, b), 16);
        let hi = u32x4_shr(u32x4_extmul_high_u16x8(a, b), 16);
        i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(lo, hi)
    }

    #[attune(wasm128, inline(hint))]
    fn yuv_to_rgb_half_wasm(
        token: Wasm128Token,
        y16: v128,
        u16v: v128,
        v16v: v128,
    ) -> (v128, v128, v128) {
        let y_s = u16x8_shl(y16, 8);
        let u_s = u16x8_shl(u16v, 8);
        let v_s = u16x8_shl(v16v, 8);

        let y1 = mulhi_epu16_wasm(token, y_s, u16x8_splat(19077));
        let rv = mulhi_epu16_wasm(token, v_s, u16x8_splat(26149));
        let r = i16x8_shr(i16x8_sub(i16x8_add(y1, rv), u16x8_splat(14234)), 6);

        let gu = mulhi_epu16_wasm(token, u_s, u16x8_splat(6419));
        let gv = mulhi_epu16_wasm(token, v_s, u16x8_splat(13320));
        let g = i16x8_shr(
            i16x8_sub(i16x8_add(y1, u16x8_splat(8708)), i16x8_add(gu, gv)),
            6,
        );

        let bu = mulhi_epu16_wasm(token, u_s, u16x8_splat(33050));
        let b = i16x8_shr(i16x8_sub(i16x8_add(y1, bu), u16x8_splat(17685)), 6);
        (r, g, b)
    }

    #[attune(wasm128, inline(hint))]
    fn yuv_to_rgb_16_wasm(token: Wasm128Token, y: v128, u: v128, v: v128) -> (v128, v128, v128) {
        let (r_lo, g_lo, b_lo) = yuv_to_rgb_half_wasm(
            token,
            u16x8_extend_low_u8x16(y),
            u16x8_extend_low_u8x16(u),
            u16x8_extend_low_u8x16(v),
        );
        let (r_hi, g_hi, b_hi) = yuv_to_rgb_half_wasm(
            token,
            u16x8_extend_high_u8x16(y),
            u16x8_extend_high_u8x16(u),
            u16x8_extend_high_u8x16(v),
        );
        (
            u8x16_narrow_i16x8(r_lo, r_hi),
            u8x16_narrow_i16x8(g_lo, g_hi),
            u8x16_narrow_i16x8(b_lo, b_hi),
        )
    }

    #[attune(wasm128, inline(hint))]
    fn store_rgba_4x4_wasm(
        _token: Wasm128Token,
        c0: v128,
        c1: v128,
        c2: v128,
        c3: v128,
        out: &mut [u8],
    ) {
        let c01_lo =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c0, c1);
        let c01_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(c0, c1);
        let c23_lo =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c2, c3);
        let c23_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(c2, c3);

        let p0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c01_lo, c23_lo);
        let p1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c01_lo, c23_lo);
        let p2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(c01_hi, c23_hi);
        let p3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(c01_hi, c23_hi);

        v128_store(<&mut [u8; 16]>::try_from(&mut out[0..16]).unwrap(), p0);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[16..32]).unwrap(), p1);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[32..48]).unwrap(), p2);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[48..64]).unwrap(), p3);
    }

    #[attune(wasm128, inline(hint))]
    fn store_rgb_16_wasm(_token: Wasm128Token, c0: v128, c1: v128, c2: v128, out: &mut [u8]) {
        // Pack 16 planar (c0, c1, c2) pixels into 48 interleaved bytes via three 16-byte stores:
        // Bytes 0..16:  p0(c0,c1,c2), p1(c0,c1,c2), p2(c0,c1,c2), p3(c0,c1,c2), p4(c0,c1,c2), p5.c0
        // Bytes 16..32: p5(c1,c2), p6..p9(c0,c1,c2), p10(c0,c1)
        // Bytes 32..48: p10.c2, p11..p15(c0,c1,c2)
        let c01_lo =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(c0, c1);
        let c01_hi =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(c0, c1);
        let w0 = i8x16_shuffle::<0, 1, 16, 2, 3, 17, 4, 5, 18, 6, 7, 19, 8, 9, 20, 10>(c01_lo, c2);
        let w1a =
            i8x16_shuffle::<11, 21, 12, 13, 22, 14, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0>(c01_lo, c2);
        let w1b = i8x16_shuffle::<0, 1, 24, 2, 3, 25, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0>(c01_hi, c2);
        let w1 = i64x2_shuffle::<0, 2>(w1a, w1b);
        let w2 =
            i8x16_shuffle::<26, 6, 7, 27, 8, 9, 28, 10, 11, 29, 12, 13, 30, 14, 15, 31>(c01_hi, c2);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[0..16]).unwrap(), w0);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[16..32]).unwrap(), w1);
        v128_store(<&mut [u8; 16]>::try_from(&mut out[32..48]).unwrap(), w2);
    }

    #[attune(wasm128, inline(hint))]
    fn convert_and_store_16_fmt_wasm<const FMT: u8>(
        token: Wasm128Token,
        y: v128,
        u: v128,
        v: v128,
        out: &mut [u8],
    ) {
        let (r, g, b) = yuv_to_rgb_16_wasm(token, y, u, v);
        let a = u8x16_splat(0xFF);
        match FMT {
            FMT_RGB => store_rgb_16_wasm(token, r, g, b, out),
            FMT_BGR => store_rgb_16_wasm(token, b, g, r, out),
            FMT_RGBA => store_rgba_4x4_wasm(token, r, g, b, a, out),
            FMT_BGRA => store_rgba_4x4_wasm(token, b, g, r, a, out),
            FMT_ARGB => store_rgba_4x4_wasm(token, a, r, g, b, out),
            _ => unreachable!(),
        }
    }

    #[attune(wasm128, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn fill_2uv_pair_wasm<const FMT: u8>(
        token: Wasm128Token,
        dst_top: &mut [u8],
        dst_bot: &mut [u8],
        y_top: &[u8],
        y_bot: &[u8],
        u_top: &[u8],
        u_bot: &[u8],
        v_top: &[u8],
        v_bot: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_top.len();
        let chroma_width = u_top.len();
        if width == 0 {
            return;
        }
        {
            let ut = get_fancy_chroma_value(u_top[0], u_top[0], u_bot[0], u_bot[0]);
            let vt = get_fancy_chroma_value(v_top[0], v_top[0], v_bot[0], v_bot[0]);
            write_pixel_fmt::<FMT>(&mut dst_top[..bpp], y_top[0], ut, vt);

            let ub = get_fancy_chroma_value(u_bot[0], u_bot[0], u_top[0], u_top[0]);
            let vb = get_fancy_chroma_value(v_bot[0], v_bot[0], v_top[0], v_top[0]);
            write_pixel_fmt::<FMT>(&mut dst_bot[..bpp], y_bot[0], ub, vb);
        }

        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step16 = 16 * bpp;
        let step32 = 32 * bpp;

        while yx + 32 <= width && cx + 17 <= chroma_width {
            let ut = <&[u8; 17]>::try_from(&u_top[cx..cx + 17]).unwrap();
            let ub = <&[u8; 17]>::try_from(&u_bot[cx..cx + 17]).unwrap();
            let vt = <&[u8; 17]>::try_from(&v_top[cx..cx + 17]).unwrap();
            let vb = <&[u8; 17]>::try_from(&v_bot[cx..cx + 17]).unwrap();

            let (ut0, ut1, ub0, ub1) = upsample_32_pair_wasm(
                token,
                v128_load(<&[u8; 16]>::try_from(&ut[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&ut[1..17]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&ub[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&ub[1..17]).unwrap()),
            );
            let (vt0, vt1, vb0, vb1) = upsample_32_pair_wasm(
                token,
                v128_load(<&[u8; 16]>::try_from(&vt[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vt[1..17]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vb[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vb[1..17]).unwrap()),
            );

            let yt = <&[u8; 32]>::try_from(&y_top[yx..yx + 32]).unwrap();
            let yb = <&[u8; 32]>::try_from(&y_bot[yx..yx + 32]).unwrap();

            let (dt0, dt1) = dst_top[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&yt[0..16]).unwrap()),
                ut0,
                vt0,
                dt0,
            );
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&yt[16..32]).unwrap()),
                ut1,
                vt1,
                dt1,
            );

            let (db0, db1) = dst_bot[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&yb[0..16]).unwrap()),
                ub0,
                vb0,
                db0,
            );
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&yb[16..32]).unwrap()),
                ub1,
                vb1,
                db1,
            );

            yx += 32;
            cx += 16;
            off += step32;
        }

        while yx + 1 < width && cx + 1 < chroma_width {
            let ut0 = get_fancy_chroma_value(u_top[cx], u_top[cx + 1], u_bot[cx], u_bot[cx + 1]);
            let vt0 = get_fancy_chroma_value(v_top[cx], v_top[cx + 1], v_bot[cx], v_bot[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut0, vt0);
            let ut1 = get_fancy_chroma_value(u_top[cx + 1], u_top[cx], u_bot[cx + 1], u_bot[cx]);
            let vt1 = get_fancy_chroma_value(v_top[cx + 1], v_top[cx], v_bot[cx + 1], v_bot[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_top[off + bpp..off + 2 * bpp],
                y_top[yx + 1],
                ut1,
                vt1,
            );

            let ub0 = get_fancy_chroma_value(u_bot[cx], u_bot[cx + 1], u_top[cx], u_top[cx + 1]);
            let vb0 = get_fancy_chroma_value(v_bot[cx], v_bot[cx + 1], v_top[cx], v_top[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub0, vb0);
            let ub1 = get_fancy_chroma_value(u_bot[cx + 1], u_bot[cx], u_top[cx + 1], u_top[cx]);
            let vb1 = get_fancy_chroma_value(v_bot[cx + 1], v_bot[cx], v_top[cx + 1], v_top[cx]);
            write_pixel_fmt::<FMT>(
                &mut dst_bot[off + bpp..off + 2 * bpp],
                y_bot[yx + 1],
                ub1,
                vb1,
            );

            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let ut = get_fancy_chroma_value(u_top[lc], u_top[lc], u_bot[lc], u_bot[lc]);
            let vt = get_fancy_chroma_value(v_top[lc], v_top[lc], v_bot[lc], v_bot[lc]);
            write_pixel_fmt::<FMT>(&mut dst_top[off..off + bpp], y_top[yx], ut, vt);
            let ub = get_fancy_chroma_value(u_bot[lc], u_bot[lc], u_top[lc], u_top[lc]);
            let vb = get_fancy_chroma_value(v_bot[lc], v_bot[lc], v_top[lc], v_top[lc]);
            write_pixel_fmt::<FMT>(&mut dst_bot[off..off + bpp], y_bot[yx], ub, vb);
        }
    }

    #[attune(wasm128, inline(hint))]
    fn fill_2uv_single_wasm<const FMT: u8>(
        token: Wasm128Token,
        dst: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
    ) {
        let bpp = fmt_bpp(FMT);
        let width = y_row.len();
        let chroma_width = u_near.len();
        if width == 0 {
            return;
        }
        {
            let u = get_fancy_chroma_value(u_near[0], u_near[0], u_far[0], u_far[0]);
            let v = get_fancy_chroma_value(v_near[0], v_near[0], v_far[0], v_far[0]);
            write_pixel_fmt::<FMT>(&mut dst[..bpp], y_row[0], u, v);
        }
        let mut yx = 1usize;
        let mut cx = 0usize;
        let mut off = bpp;
        let step16 = 16 * bpp;
        let step32 = 32 * bpp;

        while yx + 32 <= width && cx + 17 <= chroma_width {
            let un = <&[u8; 17]>::try_from(&u_near[cx..cx + 17]).unwrap();
            let uf = <&[u8; 17]>::try_from(&u_far[cx..cx + 17]).unwrap();
            let vn = <&[u8; 17]>::try_from(&v_near[cx..cx + 17]).unwrap();
            let vf = <&[u8; 17]>::try_from(&v_far[cx..cx + 17]).unwrap();

            let (u0, u1, _, _) = upsample_32_pair_wasm(
                token,
                v128_load(<&[u8; 16]>::try_from(&un[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&un[1..17]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&uf[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&uf[1..17]).unwrap()),
            );
            let (v0, v1, _, _) = upsample_32_pair_wasm(
                token,
                v128_load(<&[u8; 16]>::try_from(&vn[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vn[1..17]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vf[0..16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&vf[1..17]).unwrap()),
            );
            let ya = <&[u8; 32]>::try_from(&y_row[yx..yx + 32]).unwrap();
            let (d0, d1) = dst[off..off + step32].split_at_mut(step16);
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&ya[0..16]).unwrap()),
                u0,
                v0,
                d0,
            );
            convert_and_store_16_fmt_wasm::<FMT>(
                token,
                v128_load(<&[u8; 16]>::try_from(&ya[16..32]).unwrap()),
                u1,
                v1,
                d1,
            );
            yx += 32;
            cx += 16;
            off += step32;
        }

        while yx + 1 < width && cx + 1 < chroma_width {
            let u0 = get_fancy_chroma_value(u_near[cx], u_near[cx + 1], u_far[cx], u_far[cx + 1]);
            let v0 = get_fancy_chroma_value(v_near[cx], v_near[cx + 1], v_far[cx], v_far[cx + 1]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u0, v0);
            let u1 = get_fancy_chroma_value(u_near[cx + 1], u_near[cx], u_far[cx + 1], u_far[cx]);
            let v1 = get_fancy_chroma_value(v_near[cx + 1], v_near[cx], v_far[cx + 1], v_far[cx]);
            write_pixel_fmt::<FMT>(&mut dst[off + bpp..off + 2 * bpp], y_row[yx + 1], u1, v1);
            yx += 2;
            cx += 1;
            off += 2 * bpp;
        }

        if yx < width {
            let lc = chroma_width - 1;
            let u = get_fancy_chroma_value(u_near[lc], u_near[lc], u_far[lc], u_far[lc]);
            let v = get_fancy_chroma_value(v_near[lc], v_near[lc], v_far[lc], v_far[lc]);
            write_pixel_fmt::<FMT>(&mut dst[off..off + bpp], y_row[yx], u, v);
        }
    }

    #[attune(wasm128, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn convert_cache_rows_substrip_fmt_wasm<const FMT: u8>(
        token: Wasm128Token,
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let extra_uv_rows = extra_y_rows / 2;
        let is_first_row = mby == 0;
        let (src_y_start, dst_img_y_row, num_y_rows) =
            super::strip_row_range(mby, mbheight, extra_y_rows, height);
        debug_assert!(sub_start + sub_count <= num_y_rows);

        let chroma_width = (width + 1) / 2;
        let first_cache_img_uv = if is_first_row {
            0isize - extra_uv_rows as isize
        } else {
            (mby * 8 - extra_uv_rows) as isize
        };

        let mut k = 0usize;
        while k < sub_count {
            let i = sub_start + k;
            let cache_y_row = src_y_start + i;
            let img_y_row = dst_img_y_row + i;
            let img_uv_row = (img_y_row / 2) as isize;
            let cache_uv_row = (img_uv_row - first_cache_img_uv) as usize;

            let use_1uv = img_y_row == 0 || (img_y_row == height - 1 && height % 2 == 0);
            if use_1uv {
                let y_start = cache_y_row * cache_y_stride;
                let uv_start = cache_uv_row * cache_uv_stride;
                let rgb_offset = k * dst_stride;
                fill_1uv_row_fmt::<FMT>(
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[uv_start..uv_start + chroma_width],
                    &cache_v[uv_start..uv_start + chroma_width],
                );
                k += 1;
            } else if img_y_row % 2 == 1 {
                let near_start = cache_uv_row * cache_uv_stride;
                let far_start = (cache_uv_row + 1) * cache_uv_stride;
                let u_top = &cache_u[near_start..near_start + chroma_width];
                let u_bot = &cache_u[far_start..far_start + chroma_width];
                let v_top = &cache_v[near_start..near_start + chroma_width];
                let v_bot = &cache_v[far_start..far_start + chroma_width];

                if k + 1 < sub_count {
                    let y0_start = cache_y_row * cache_y_stride;
                    let y1_start = (cache_y_row + 1) * cache_y_stride;
                    let rgb0_off = k * dst_stride;
                    let pair_out = &mut dst[rgb0_off..rgb0_off + dst_stride + row_bytes];
                    let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
                    fill_2uv_pair_wasm::<FMT>(
                        token,
                        &mut r0_full[..row_bytes],
                        &mut r1_full[..row_bytes],
                        &cache_y[y0_start..y0_start + width],
                        &cache_y[y1_start..y1_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 2;
                } else {
                    let y_start = cache_y_row * cache_y_stride;
                    let rgb_offset = k * dst_stride;
                    fill_2uv_single_wasm::<FMT>(
                        token,
                        &mut dst[rgb_offset..rgb_offset + row_bytes],
                        &cache_y[y_start..y_start + width],
                        u_top,
                        u_bot,
                        v_top,
                        v_bot,
                    );
                    k += 1;
                }
            } else {
                let y_start = cache_y_row * cache_y_stride;
                let rgb_offset = k * dst_stride;
                let near_start = cache_uv_row * cache_uv_stride;
                let cache_far_uv = (img_uv_row - 1) - first_cache_img_uv;
                let (u_far, v_far) = if cache_far_uv < 0 {
                    (
                        &prev_last_u_row[..chroma_width],
                        &prev_last_v_row[..chroma_width],
                    )
                } else {
                    let far_start = cache_far_uv as usize * cache_uv_stride;
                    (
                        &cache_u[far_start..far_start + chroma_width],
                        &cache_v[far_start..far_start + chroma_width],
                    )
                };
                fill_2uv_single_wasm::<FMT>(
                    token,
                    &mut dst[rgb_offset..rgb_offset + row_bytes],
                    &cache_y[y_start..y_start + width],
                    &cache_u[near_start..near_start + chroma_width],
                    u_far,
                    &cache_v[near_start..near_start + chroma_width],
                    v_far,
                );
                k += 1;
            }
        }
    }

    #[attune(wasm128, inline(hint))]
    #[allow(clippy::too_many_arguments)]
    fn yuv420_to_slice_fmt_wasm<const FMT: u8>(
        token: Wasm128Token,
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
    ) {
        let row_bytes = width * fmt_bpp(FMT);
        let chroma_width = (width + 1) / 2;

        fill_1uv_row_fmt::<FMT>(
            &mut output[..row_bytes],
            &ybuf[..width],
            &ubuf[..chroma_width],
            &vbuf[..chroma_width],
        );

        let mut y_row_idx = 1usize;
        let mut uv_row_idx = 0usize;

        while y_row_idx + 1 < height {
            let y0_start = y_row_idx * y_stride;
            let y1_start = (y_row_idx + 1) * y_stride;
            let uv0_start = uv_row_idx * uv_stride;
            let uv1_start = (uv_row_idx + 1) * uv_stride;
            let rgb0_start = y_row_idx * dst_stride;

            let pair_out = &mut output[rgb0_start..rgb0_start + dst_stride + row_bytes];
            let (r0_full, r1_full) = pair_out.split_at_mut(dst_stride);
            fill_2uv_pair_wasm::<FMT>(
                token,
                &mut r0_full[..row_bytes],
                &mut r1_full[..row_bytes],
                &ybuf[y0_start..y0_start + width],
                &ybuf[y1_start..y1_start + width],
                &ubuf[uv0_start..uv0_start + chroma_width],
                &ubuf[uv1_start..uv1_start + chroma_width],
                &vbuf[uv0_start..uv0_start + chroma_width],
                &vbuf[uv1_start..uv1_start + chroma_width],
            );

            y_row_idx += 2;
            uv_row_idx += 1;
        }

        if y_row_idx < height {
            let y_start = y_row_idx * y_stride;
            let uv_start = uv_row_idx * uv_stride;
            let rgb_start = y_row_idx * dst_stride;
            fill_1uv_row_fmt::<FMT>(
                &mut output[rgb_start..rgb_start + row_bytes],
                &ybuf[y_start..y_start + width],
                &ubuf[uv_start..uv_start + chroma_width],
                &vbuf[uv_start..uv_start + chroma_width],
            );
        }
    }

    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_cache_rows_substrip_wasm128(
        token: Wasm128Token,
        cache_y: &[u8],
        cache_u: &[u8],
        cache_v: &[u8],
        cache_y_stride: usize,
        cache_uv_stride: usize,
        extra_y_rows: usize,
        mby: usize,
        mbheight: usize,
        width: usize,
        height: usize,
        sub_start: usize,
        sub_count: usize,
        dst: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        prev_last_u_row: &[u8],
        prev_last_v_row: &[u8],
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                convert_cache_rows_substrip_fmt_wasm::<{ $fmt }>(
                    token,
                    cache_y,
                    cache_u,
                    cache_v,
                    cache_y_stride,
                    cache_uv_stride,
                    extra_y_rows,
                    mby,
                    mbheight,
                    width,
                    height,
                    sub_start,
                    sub_count,
                    dst,
                    dst_stride,
                    prev_last_u_row,
                    prev_last_v_row,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    #[attune(wrap)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn yuv420_to_slice_wasm128(
        token: Wasm128Token,
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
    ) {
        macro_rules! go {
            ($fmt:expr) => {
                yuv420_to_slice_fmt_wasm::<{ $fmt }>(
                    token, ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, dst_stride,
                )
            };
        }
        match format {
            OutputFormat::Rgb => go!(FMT_RGB),
            OutputFormat::Rgba => go!(FMT_RGBA),
            OutputFormat::Bgr => go!(FMT_BGR),
            OutputFormat::Bgra => go!(FMT_BGRA),
            OutputFormat::Argb => go!(FMT_ARGB),
        }
    }

    #[attune(wrap)]
    pub(super) fn fill_2uv_row_arcane(
        token: Wasm128Token,
        rgb: &mut [u8],
        y_row: &[u8],
        u_near: &[u8],
        u_far: &[u8],
        v_near: &[u8],
        v_far: &[u8],
        bpp: usize,
    ) {
        if bpp == 3 {
            fill_2uv_single_wasm::<FMT_RGB>(token, rgb, y_row, u_near, u_far, v_near, v_far);
        } else {
            fill_2uv_single_wasm::<FMT_RGBA>(token, rgb, y_row, u_near, u_far, v_near, v_far);
        }
    }
}

// ============================================================================
// Helpers
// ============================================================================

/// Write one pixel (RGB or RGBA) using the exact libwebp YUV→RGB formula.
#[inline(always)]
fn write_pixel(dst: &mut [u8], y: u8, u: u8, v: u8) {
    dst[0] = yuv_to_r(y, v);
    dst[1] = yuv_to_g(y, u, v);
    dst[2] = yuv_to_b(y, u);
    if dst.len() >= 4 {
        dst[3] = 255;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    #[cfg(not(target_arch = "wasm32"))]
    use crate::{DecodeConfig, DecodeRequest};
    use crate::{EncodeRequest, EncoderConfig, PixelLayout};
    #[allow(unused_imports)]
    use alloc::{vec, vec::Vec};
    use archmage::attuned;

    fn encode_lossy(rgb: &[u8], w: usize, h: usize, quality: f32) -> alloc::vec::Vec<u8> {
        let config = EncoderConfig::new_lossy()
            .with_quality(quality)
            .with_method(4);
        EncodeRequest::new(&config, rgb, PixelLayout::Rgb8, w as u32, h as u32)
            .encode()
            .expect("encode failed")
    }

    /// Encode 64x64 Q75, decode with yuv_exact, compare against webpx::decode_rgb().
    /// Asserts zero diffs (bit-exact with libwebp).
    // libwebp cross-check: `webpx` is a non-wasm dev-dependency.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bit_exact_vs_libwebp_64x64_q75() {
        let (w, h) = (64, 64);
        let mut pixels = alloc::vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                pixels[idx] = (x * 4) as u8;
                pixels[idx + 1] = (y * 4) as u8;
                pixels[idx + 2] = ((x + y) * 2) as u8;
            }
        }

        let webp = encode_lossy(&pixels, w, h, 75.0);

        // Decode with our yuv_exact kernel
        let config = DecodeConfig::default();
        let (zen_rgb, zen_w, zen_h) = DecodeRequest::new(&config, &webp)
            .decode_rgb_lossy()
            .expect("decode failed");

        // Decode with libwebp (via webpx)
        let (lib_rgb, lib_w, lib_h) = webpx::decode_rgb(&webp).expect("webpx decode failed");

        assert_eq!(zen_w as u32, lib_w, "width mismatch");
        assert_eq!(zen_h as u32, lib_h, "height mismatch");
        assert_eq!(zen_rgb.len(), lib_rgb.len(), "buffer size mismatch");

        let mut max_diff = 0u8;
        let mut diff_count = 0usize;
        for (i, (&a, &b)) in zen_rgb.iter().zip(lib_rgb.iter()).enumerate() {
            let d = a.abs_diff(b);
            if d > 0 {
                diff_count += 1;
                if d > max_diff {
                    max_diff = d;
                    let px = i / 3;
                    let ch = ["R", "G", "B"][i % 3];
                    std::eprintln!("diff at pixel {px} ({ch}): zen={a} libwebp={b} diff={d}");
                }
            }
        }

        assert_eq!(
            diff_count, 0,
            "yuv_exact vs libwebp: {diff_count} byte diffs, max_diff={max_diff}"
        );
    }

    /// Same test but for RGBA output.
    // libwebp cross-check: `webpx` is a non-wasm dev-dependency.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bit_exact_vs_libwebp_64x64_q75_rgba() {
        let (w, h) = (64, 64);
        let mut pixels = alloc::vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                pixels[idx] = (x * 4) as u8;
                pixels[idx + 1] = (y * 4) as u8;
                pixels[idx + 2] = ((x + y) * 2) as u8;
            }
        }

        let webp = encode_lossy(&pixels, w, h, 75.0);

        // Decode with RGBA
        let config = DecodeConfig::default();
        let (zen_rgba, zen_w, zen_h) = DecodeRequest::new(&config, &webp)
            .decode_rgba_lossy()
            .expect("decode failed");

        // Decode with libwebp RGBA
        let (lib_rgba, lib_w, lib_h) = webpx::decode_rgba(&webp).expect("webpx decode failed");

        assert_eq!(zen_w as u32, lib_w);
        assert_eq!(zen_h as u32, lib_h);
        assert_eq!(zen_rgba.len(), lib_rgba.len());

        let mut max_diff = 0u8;
        let mut diff_count = 0usize;
        for (&a, &b) in zen_rgba.iter().zip(lib_rgba.iter()) {
            let d = a.abs_diff(b);
            if d > 0 {
                diff_count += 1;
                max_diff = max_diff.max(d);
            }
        }

        assert_eq!(
            diff_count, 0,
            "yuv_exact RGBA vs libwebp: {diff_count} byte diffs, max_diff={max_diff}"
        );
    }

    /// Quick decode speed comparison: zenwebp (yuv_exact) vs libwebp.
    // libwebp cross-check: `webpx` is a non-wasm dev-dependency.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bench_vs_libwebp_512() {
        let (w, h) = (512, 512);
        let mut pixels = alloc::vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                pixels[idx] = ((x * 255) / w) as u8;
                pixels[idx + 1] = ((y * 255) / h) as u8;
                pixels[idx + 2] = 128;
            }
        }

        let webp = encode_lossy(&pixels, w, h, 75.0);

        let n = 50;
        let config = DecodeConfig::default();

        // Warm up
        for _ in 0..3 {
            let _ = DecodeRequest::new(&config, &webp)
                .decode_rgb_lossy()
                .unwrap();
            let _ = webpx::decode_rgb(&webp).unwrap();
        }

        let start = std::time::Instant::now();
        for _ in 0..n {
            let _ = DecodeRequest::new(&config, &webp)
                .decode_rgb_lossy()
                .unwrap();
        }
        let zen_time = start.elapsed();

        let start = std::time::Instant::now();
        for _ in 0..n {
            let _ = webpx::decode_rgb(&webp).unwrap();
        }
        let lib_time = start.elapsed();

        let zen_us = zen_time.as_micros() as f64 / n as f64;
        let lib_us = lib_time.as_micros() as f64 / n as f64;

        std::eprintln!("512x512 Q75 RGB decode ({n} iters):");
        std::eprintln!("  zenwebp (yuv_exact): {zen_us:.0} us");
        std::eprintln!("  libwebp:             {lib_us:.0} us");
        std::eprintln!("  ratio:               {:.2}x", zen_us / lib_us);
    }

    /// Test odd dimensions to verify edge handling.
    // libwebp cross-check: `webpx` is a non-wasm dev-dependency.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn bit_exact_vs_libwebp_odd_dimensions() {
        for &(w, h) in &[(1, 1), (3, 3), (17, 9), (63, 63), (65, 33)] {
            let mut pixels = alloc::vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 3;
                    pixels[idx] = ((x * 255) / w.max(1)) as u8;
                    pixels[idx + 1] = ((y * 255) / h.max(1)) as u8;
                    pixels[idx + 2] = 128;
                }
            }

            let webp = encode_lossy(&pixels, w, h, 75.0);

            let config = DecodeConfig::default();
            let (zen_rgb, zen_w, zen_h) = DecodeRequest::new(&config, &webp)
                .decode_rgb_lossy()
                .expect("decode failed");

            let (lib_rgb, lib_w, lib_h) = webpx::decode_rgb(&webp).expect("webpx decode failed");

            assert_eq!(zen_w as u32, lib_w, "{w}x{h}: width mismatch");
            assert_eq!(zen_h as u32, lib_h, "{w}x{h}: height mismatch");

            let mut max_diff = 0u8;
            let mut diff_count = 0usize;
            for (&a, &b) in zen_rgb.iter().zip(lib_rgb.iter()) {
                let d = a.abs_diff(b);
                if d > 0 {
                    diff_count += 1;
                    max_diff = max_diff.max(d);
                }
            }

            assert_eq!(diff_count, 0, "{w}x{h}: {diff_count} diffs, max={max_diff}");
        }
    }

    /// Compare streaming conversion vs full-frame conversion to isolate
    /// streaming-specific bugs.
    #[test]
    fn streaming_matches_fullframe() {
        for &(w, h, q) in &[
            (64, 64, 75.0),
            (64, 64, 99.0),
            (64, 64, 100.0),
            (15, 15, 75.0),
            (3, 3, 75.0),
            (128, 128, 75.0),
            (256, 256, 75.0),
        ] {
            let mut pixels = alloc::vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 3;
                    pixels[idx] = ((x * 255) / w.max(1)) as u8;
                    pixels[idx + 1] = ((y * 255) / h.max(1)) as u8;
                    pixels[idx + 2] = 128;
                }
            }

            let webp = encode_lossy(&pixels, w, h, q as f32);

            // Strip RIFF header to get raw VP8 data
            let chunk_size = u32::from_le_bytes([webp[16], webp[17], webp[18], webp[19]]) as usize;
            let vp8_data = &webp[20..20 + chunk_size.min(webp.len() - 20)];

            // Full-frame: decode_to_frame + yuv420_to_rgb_exact
            let mut ctx1 = super::super::DecoderContext::new();
            let frame = ctx1.decode_to_frame(vp8_data).expect("frame decode failed");
            let fw = usize::from(frame.width);
            let fh = usize::from(frame.height);
            let mbwidth = (fw + 15) / 16;
            let y_stride = mbwidth * 16;
            let uv_stride = mbwidth * 8;
            let mut fullframe_rgb = alloc::vec::Vec::new();
            super::yuv420_to_rgb_exact(
                &frame.ybuf,
                &frame.ubuf,
                &frame.vbuf,
                fw,
                fh,
                y_stride,
                uv_stride,
                &mut fullframe_rgb,
                3,
            );

            // Streaming: decode_to_rgb
            let mut ctx2 = super::super::DecoderContext::new();
            let mut streaming_rgb = alloc::vec::Vec::new();
            let (sw, sh) = ctx2
                .decode_to_rgb(vp8_data, &mut streaming_rgb, 3)
                .expect("streaming decode failed");

            assert_eq!(fw, usize::from(sw));
            assert_eq!(fh, usize::from(sh));
            assert_eq!(fullframe_rgb.len(), streaming_rgb.len());

            let mut max_diff = 0u8;
            let mut diff_count = 0usize;
            for (&a, &b) in fullframe_rgb.iter().zip(streaming_rgb.iter()) {
                let d = a.abs_diff(b);
                if d > 0 {
                    diff_count += 1;
                    max_diff = max_diff.max(d);
                }
            }

            assert_eq!(
                diff_count, 0,
                "{w}x{h} Q{q}: streaming differs from fullframe: {diff_count} diffs, max={max_diff}"
            );
        }
    }

    /// Verify all SIMD tiers produce identical output for fill_2uv_row.
    /// On x86: tests V3 vs scalar. On aarch64: tests NEON vs scalar.
    #[test]
    fn simd_tiers_produce_identical_output() {
        let _token_lock = crate::test_token_lock::lock_tokens_for_test();
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        // Generate test data: 128 Y pixels, 65 chroma samples
        let width = 128usize;
        let chroma_width = (width + 1) / 2;
        let y_row: Vec<u8> = (0..width).map(|i| (i * 2) as u8).collect();
        let u_near: Vec<u8> = (0..chroma_width).map(|i| (i * 3 + 10) as u8).collect();
        let u_far: Vec<u8> = (0..chroma_width).map(|i| (i * 3 + 20) as u8).collect();
        let v_near: Vec<u8> = (0..chroma_width).map(|i| (i * 3 + 30) as u8).collect();
        let v_far: Vec<u8> = (0..chroma_width).map(|i| (i * 3 + 40) as u8).collect();

        for bpp in [3, 4] {
            // Compute reference output with all tokens enabled (best SIMD)
            let mut reference = vec![0u8; width * bpp];
            super::fill_2uv_row_generic(
                &mut reference,
                &y_row,
                &u_near,
                &u_far,
                &v_near,
                &v_far,
                bpp,
            );

            let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let mut output = vec![0u8; width * bpp];
                attuned!(
                    super::fill_2uv_row(&mut output, &y_row, &u_near, &u_far, &v_near, &v_far, bpp,),
                    [_v3, _neon, _wasm128, _scalar]
                );

                assert_eq!(
                    output, reference,
                    "bpp={bpp}, tier '{perm}' differs from scalar reference"
                );
            });

            std::eprintln!("fill_2uv_row bpp={bpp}: {report}");
        }
    }

    /// Same permutation test but with odd widths to exercise scalar tails.
    #[test]
    fn simd_tiers_identical_odd_widths() {
        let _token_lock = crate::test_token_lock::lock_tokens_for_test();
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        for width in [1, 3, 15, 17, 31, 33, 63, 65] {
            let chroma_width = (width + 1) / 2;
            let y_row: Vec<u8> = (0..width).map(|i| (i * 7 + 50) as u8).collect();
            let u_near: Vec<u8> = (0..chroma_width).map(|i| (i * 5 + 100) as u8).collect();
            let u_far: Vec<u8> = (0..chroma_width).map(|i| (i * 5 + 110) as u8).collect();
            let v_near: Vec<u8> = (0..chroma_width).map(|i| (i * 5 + 120) as u8).collect();
            let v_far: Vec<u8> = (0..chroma_width).map(|i| (i * 5 + 130) as u8).collect();

            for bpp in [3, 4] {
                let mut reference = vec![0u8; width * bpp];
                super::fill_2uv_row_generic(
                    &mut reference,
                    &y_row,
                    &u_near,
                    &u_far,
                    &v_near,
                    &v_far,
                    bpp,
                );

                let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                    let mut output = vec![0u8; width * bpp];
                    attuned!(
                        super::fill_2uv_row(
                            &mut output,
                            &y_row,
                            &u_near,
                            &u_far,
                            &v_near,
                            &v_far,
                            bpp,
                        ),
                        [_v3, _neon, _wasm128, _scalar]
                    );

                    assert_eq!(
                        output, reference,
                        "w={width} bpp={bpp}, tier '{perm}' differs from scalar"
                    );
                });

                if width == 128 {
                    std::eprintln!("w={width} bpp={bpp}: {report}");
                }
            }
        }
    }

    /// Verify all 5 OutputFormats (RGB, RGBA, BGR, BGRA, ARGB) and paired-row
    /// AVX2 paths produce 0-bit exact parity with scalar across odd/even widths
    /// (covering 64px, 32px, and scalar tails), odd/even heights, and padded
    /// destination strides.
    #[test]
    fn all_formats_and_paired_rows_match_scalar() {
        use super::OutputFormat;

        let formats = [
            OutputFormat::Rgb,
            OutputFormat::Rgba,
            OutputFormat::Bgr,
            OutputFormat::Bgra,
            OutputFormat::Argb,
        ];

        for &(w, h) in &[
            (1usize, 1usize),
            (3, 3),
            (17, 9),
            (63, 16),
            (64, 17),
            (129, 32),
            (195, 33),
        ] {
            let mbw = w.div_ceil(16);
            let mbh = h.div_ceil(16);
            let y_stride = mbw * 16;
            let uv_stride = mbw * 8;
            let ybuf: Vec<u8> = (0..mbh * 16 * y_stride)
                .map(|i| ((i * 37 + 13) & 0xFF) as u8)
                .collect();
            let ubuf: Vec<u8> = (0..(mbh * 8 + 1) * uv_stride)
                .map(|i| ((i * 53 + 71) & 0xFF) as u8)
                .collect();
            let vbuf: Vec<u8> = (0..(mbh * 8 + 1) * uv_stride)
                .map(|i| ((i * 97 + 19) & 0xFF) as u8)
                .collect();

            for format in formats {
                let bpp = format.bpp();
                let dst_stride = w * bpp + 7; // non-tight stride
                let mut actual = vec![0xA5u8; h * dst_stride];
                super::yuv420_to_slice_exact(
                    &ybuf,
                    &ubuf,
                    &vbuf,
                    w,
                    h,
                    y_stride,
                    uv_stride,
                    &mut actual,
                    dst_stride,
                    format,
                );

                // Compute pure-scalar reference row by row
                let mut expected = vec![0xA5u8; h * dst_stride];
                let row_bytes = w * bpp;
                let chroma_width = (w + 1) / 2;
                super::fill_1uv_row(
                    &mut expected[..row_bytes],
                    &ybuf[..w],
                    &ubuf[..chroma_width],
                    &vbuf[..chroma_width],
                    bpp,
                );
                super::swizzle_row_inplace(&mut expected[..row_bytes], format);
                let mut y_idx = 1usize;
                let mut uv_idx = 0usize;
                while y_idx + 1 < h {
                    let r0 = &mut expected[y_idx * dst_stride..y_idx * dst_stride + row_bytes];
                    super::fill_2uv_row_generic(
                        r0,
                        &ybuf[y_idx * y_stride..][..w],
                        &ubuf[uv_idx * uv_stride..][..chroma_width],
                        &ubuf[(uv_idx + 1) * uv_stride..][..chroma_width],
                        &vbuf[uv_idx * uv_stride..][..chroma_width],
                        &vbuf[(uv_idx + 1) * uv_stride..][..chroma_width],
                        bpp,
                    );
                    super::swizzle_row_inplace(r0, format);

                    let r1 = &mut expected
                        [(y_idx + 1) * dst_stride..(y_idx + 1) * dst_stride + row_bytes];
                    super::fill_2uv_row_generic(
                        r1,
                        &ybuf[(y_idx + 1) * y_stride..][..w],
                        &ubuf[(uv_idx + 1) * uv_stride..][..chroma_width],
                        &ubuf[uv_idx * uv_stride..][..chroma_width],
                        &vbuf[(uv_idx + 1) * uv_stride..][..chroma_width],
                        &vbuf[uv_idx * uv_stride..][..chroma_width],
                        bpp,
                    );
                    super::swizzle_row_inplace(r1, format);
                    y_idx += 2;
                    uv_idx += 1;
                }
                if y_idx < h {
                    let r = &mut expected[y_idx * dst_stride..y_idx * dst_stride + row_bytes];
                    super::fill_1uv_row(
                        r,
                        &ybuf[y_idx * y_stride..][..w],
                        &ubuf[uv_idx * uv_stride..][..chroma_width],
                        &vbuf[uv_idx * uv_stride..][..chroma_width],
                        bpp,
                    );
                    super::swizzle_row_inplace(r, format);
                }

                assert_eq!(
                    actual, expected,
                    "yuv420_to_slice_exact {w}x{h} {format:?} mismatch vs scalar"
                );
            }
        }
    }
}

/// Dev-only per-kernel access for `benches/kernel_tiers.rs`. NOT public API.
#[cfg(feature = "__dev")]
#[doc(hidden)]
pub mod __bench_kernels {
    /// Exact YUV 4:2:0 -> RGB conversion, dispatched.
    #[allow(clippy::too_many_arguments)]
    pub fn yuv420_to_rgb_exact(
        ybuf: &[u8],
        ubuf: &[u8],
        vbuf: &[u8],
        width: usize,
        height: usize,
        y_stride: usize,
        uv_stride: usize,
        output: &mut alloc::vec::Vec<u8>,
        bpp: usize,
    ) {
        super::yuv420_to_rgb_exact(
            ybuf, ubuf, vbuf, width, height, y_stride, uv_stride, output, bpp,
        )
    }
}
