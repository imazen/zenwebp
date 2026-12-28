//! Utilities for YUV <-> RGB conversion and chroma downsampling.
//!
//! Images in VP8 are encoded in Y'CbCr 4:2:0 format as detailed here:
//! <https://en.wikipedia.org/wiki/YCbCr>.
//!
//! The Y plane has one sample per pixel, while the U and V planes are half
//! resolution in each dimension. Fancy upsampling interpolates chroma across
//! neighboring 2x2 samples as `(9*u0 + 3*u1 + 3*u2 + u3 + 8) / 16` (mirroring
//! edges).

// Allow dead code when std is disabled - some helpers are std-only SIMD paths.
#![cfg_attr(not(feature = "std"), allow(dead_code))]

use alloc::vec;
use alloc::vec::Vec;

use archmage::prelude::*;

/// `_mm_mulhi_epu16` emulation
fn mulhi(v: u8, coeff: u16) -> i32 {
    ((u32::from(v) * u32::from(coeff)) >> 8) as i32
}

/// This function has been rewritten to encourage auto-vectorization.
///
/// Based on [src/dsp/yuv.h](https://github.com/webmproject/libwebp/blob/8534f53960befac04c9631e6e50d21dcb42dfeaf/src/dsp/yuv.h#L79)
/// from the libwebp source.
/// ```text
/// const YUV_FIX2: i32 = 6;
/// const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;
/// fn clip(v: i32) -> u8 {
///     if (v & !YUV_MASK2) == 0 {
///         (v >> YUV_FIX2) as u8
///     } else if v < 0 {
///         0
///     } else {
///         255
///     }
/// }
/// ```
// Clippy suggests the clamp method, but it seems to optimize worse as of rustc 1.82.0 nightly.
#[allow(clippy::manual_clamp)]
fn clip(v: i32) -> u8 {
    const YUV_FIX2: i32 = 6;
    (v >> YUV_FIX2).max(0).min(255) as u8
}

#[inline(always)]
pub(crate) fn yuv_to_r(y: u8, v: u8) -> u8 {
    clip(mulhi(y, 19077) + mulhi(v, 26149) - 14234)
}

#[inline(always)]
pub(crate) fn yuv_to_g(y: u8, u: u8, v: u8) -> u8 {
    clip(mulhi(y, 19077) - mulhi(u, 6419) - mulhi(v, 13320) + 8708)
}

#[inline(always)]
pub(crate) fn yuv_to_b(y: u8, u: u8) -> u8 {
    clip(mulhi(y, 19077) + mulhi(u, 33050) - 17685)
}

#[inline]
pub(crate) fn get_fancy_chroma_value(main: u8, secondary1: u8, secondary2: u8, tertiary: u8) -> u8 {
    let val0 = u16::from(main);
    let val1 = u16::from(secondary1);
    let val2 = u16::from(secondary2);
    let val3 = u16::from(tertiary);
    ((9 * val0 + 3 * val1 + 3 * val2 + val3 + 8) / 16) as u8
}

#[inline]
#[allow(dead_code)]
pub(crate) fn set_pixel(rgb: &mut [u8], y: u8, u: u8, v: u8) {
    rgb[0] = yuv_to_r(y, v);
    rgb[1] = yuv_to_g(y, u, v);
    rgb[2] = yuv_to_b(y, u);
}

// constants used for yuv -> rgb conversion, using ones from libwebp
const YUV_FIX: i32 = 16;
const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

// ---------------------------------------------------------------------------
// Gamma-corrected chroma downsampling tables (from libwebp picture_csp_enc.c)
//
// libwebp uses gamma = 0.80 (not sRGB) to compensate for resolution loss
// during 4:2:0 chroma subsampling. Each RGB channel is converted to a
// linearish space before averaging, then converted back.
//
// GAMMA_FIX=12 => kGammaScale = 4095, GAMMA_TAB_FIX=7, GAMMA_TAB_SIZE=32.
// Forward: GammaToLinear[v] = round(pow(v/255, 0.80) * 4095)
// Inverse: LinearToGamma[i] = round(255 * pow(i * 128/4095, 1.25))

/// sRGB byte -> linear^0.80 (scale 0..4095). 256 entries.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) const GAMMA_TO_LINEAR_TAB: [u16; 256] = [
    0, 49, 85, 117, 147, 176, 204, 231, 257, 282, 307, 331, 355, 379, 402, 425, 447, 469, 491, 513,
    534, 556, 577, 598, 618, 639, 659, 679, 699, 719, 739, 759, 778, 798, 817, 836, 855, 874, 893,
    912, 930, 949, 967, 986, 1004, 1022, 1040, 1059, 1077, 1094, 1112, 1130, 1148, 1165, 1183,
    1200, 1218, 1235, 1252, 1270, 1287, 1304, 1321, 1338, 1355, 1372, 1389, 1406, 1422, 1439, 1456,
    1472, 1489, 1505, 1522, 1538, 1555, 1571, 1587, 1604, 1620, 1636, 1652, 1668, 1684, 1700, 1716,
    1732, 1748, 1764, 1780, 1796, 1812, 1827, 1843, 1859, 1874, 1890, 1905, 1921, 1937, 1952, 1967,
    1983, 1998, 2014, 2029, 2044, 2059, 2075, 2090, 2105, 2120, 2135, 2151, 2166, 2181, 2196, 2211,
    2226, 2241, 2256, 2270, 2285, 2300, 2315, 2330, 2345, 2359, 2374, 2389, 2403, 2418, 2433, 2447,
    2462, 2477, 2491, 2506, 2520, 2535, 2549, 2564, 2578, 2592, 2607, 2621, 2636, 2650, 2664, 2679,
    2693, 2707, 2721, 2736, 2750, 2764, 2778, 2792, 2806, 2820, 2835, 2849, 2863, 2877, 2891, 2905,
    2919, 2933, 2947, 2961, 2975, 2988, 3002, 3016, 3030, 3044, 3058, 3072, 3085, 3099, 3113, 3127,
    3140, 3154, 3168, 3182, 3195, 3209, 3222, 3236, 3250, 3263, 3277, 3291, 3304, 3318, 3331, 3345,
    3358, 3372, 3385, 3399, 3412, 3426, 3439, 3452, 3466, 3479, 3493, 3506, 3519, 3533, 3546, 3559,
    3573, 3586, 3599, 3612, 3626, 3639, 3652, 3665, 3678, 3692, 3705, 3718, 3731, 3744, 3757, 3771,
    3784, 3797, 3810, 3823, 3836, 3849, 3862, 3875, 3888, 3901, 3914, 3927, 3940, 3953, 3966, 3979,
    3992, 4005, 4018, 4031, 4044, 4056, 4069, 4082, 4095,
];

/// Linear^0.80 -> gamma-space byte. 33 entries (GAMMA_TAB_SIZE + 1).
/// Indexed at steps of 128 across the [0..4095] linear range.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) const LINEAR_TO_GAMMA_TAB: [u8; 33] = [
    0, 3, 8, 13, 19, 25, 31, 38, 45, 52, 60, 67, 75, 83, 91, 99, 107, 116, 124, 133, 142, 151, 160,
    169, 178, 187, 197, 206, 216, 226, 235, 245, 255,
];

/// Convert an sRGB byte to linear^0.80 fixed-point (0..4095).
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn gamma_to_linear(v: u8) -> u32 {
    GAMMA_TO_LINEAR_TAB[v as usize] as u32
}

// ---------------------------------------------------------------------------
// Gamma-corrected chroma downsampling — two precision modes.
//
// Both modes gamma-average each R/G/B channel over the 2×2 block (linear^0.80
// space), then apply the VP8 U/V matrix. They differ only in intermediate
// precision, and — crucially — reduce to the SAME final matrix+descale, so the
// SIMD kernel is shared and only the LUT differs:
//
//   uv = VP8ClipUV(matrix(R4, G4, B4)) = (matrix(R4,G4,B4) + (1<<17) + (128<<18)) >> 18
//
// where R4/G4/B4 are the averaged channels at YUV_FIX+2 (×4) precision.
//
//   * ChromaPrec::LibwebpExact — R4 = LinearToGamma(sum, 0), keeping full ×4
//     precision through the matrix as libwebp does (`picture_csp_enc.c`,
//     `dsp/yuv.h`: SUM4 → VP8ClipUV). Byte-identical to libwebp; used under
//     `CostModel::StrictLibwebpParity`.
//   * ChromaPrec::TunedByteRound — R4 = round(sum/4)→byte→×4. Rounds each
//     averaged channel to a byte first (2 fewer sub-byte bits). This is
//     zenwebp's historical tuned behavior; it is *measurably better* than
//     libwebp-exact on synthetic low-q gradient/noise (zensim regression
//     matrix), so the tuned default keeps it.
//
// The `×4` scaling makes both share the `>> 18` + VP8ClipUV tail exactly:
// for the tuned path, `byte×4` fed through the ×4 matrix and `>> 18` equals the
// historical `byte` matrix `>> 16` (the extra ×4 cancels the extra `>> 2`),
// while the added clamp only fixes the old cast-wrap at out-of-range U/V.
//
// Edge identity (both modes): SUM4 with replicated pixels equals SUM2, because
// the averaged-channel value is a function of the linear sum and the tab index
// `sum>>9` is invariant under the (pixels×2, weight÷2) rewrite. So the odd-
// width / odd-height / corner call sites pass replicated pixels and need no
// special-casing.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) enum ChromaPrec {
    /// Byte-rounded averaged channels — zenwebp tuned default.
    TunedByteRound,
    /// Full YUV_FIX+2 precision — byte-identical to libwebp.
    LibwebpExact,
}

/// Shorthand for the tuned default used by the scalar reference / streaming
/// paths (the production one-shot path selects per `CostModel`).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
const TUNED: ChromaPrec = ChromaPrec::TunedByteRound;

/// libwebp `Interpolate()`: `v = base_value << shift`. Returns the un-descaled
/// interpolated value `v1·x + v0·(512 − x)`.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn gamma_interpolate(v: u32) -> i32 {
    let tab_pos = (v >> 9) as usize; // v >> (GAMMA_TAB_FIX + 2)
    let x = (v & 511) as i32; // v & ((kGammaTabScale << 2) - 1)
    let v0 = LINEAR_TO_GAMMA_TAB[tab_pos] as i32;
    let v1 = LINEAR_TO_GAMMA_TAB[tab_pos + 1] as i32;
    v1 * x + v0 * (512 - x)
}

/// libwebp `LinearToGamma(base_value, shift)`: the averaged channel value at
/// YUV_FIX+2 (×4) fixed-point precision, suitable for `VP8RGBToU/V`.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn linear_to_gamma_fx(base_value: u32, shift: u32) -> i32 {
    // (y + kGammaTabRounder) >> GAMMA_TAB_FIX, with kGammaTabRounder = 64.
    (gamma_interpolate(base_value << shift) + 64) >> 7
}

/// Byte-rounded inverse gamma: linear^0.80 value (0..4095) → sRGB byte, via the
/// 33-entry table with a 7-bit fractional interpolation. Used by the tuned path.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn linear_to_gamma_byte(v: u32) -> u8 {
    // Real averaged values are ≤ 4095 (tab_idx ≤ 31), but the dense LUT builder
    // sweeps a couple of unreachable sums that round to 4096; clamp so those
    // never over-index the 33-entry table.
    let tab_idx = ((v >> 7) as usize).min(31); // 0..31, +1 ≤ 32
    let frac = v & 0x7F;
    let v0 = LINEAR_TO_GAMMA_TAB[tab_idx] as u32;
    let v1 = LINEAR_TO_GAMMA_TAB[tab_idx + 1] as u32;
    ((v0 * (128 - frac) + v1 * frac + 64) >> 7) as u8
}

/// Averaged channel value at ×4 precision for a given 4-pixel gamma-linear
/// `sum` (0..16380), in the selected precision mode. Both feed the identical
/// `>> 18` + clamp tail below.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn channel_x4(sum: u32, prec: ChromaPrec) -> i32 {
    match prec {
        ChromaPrec::LibwebpExact => linear_to_gamma_fx(sum, 0),
        // Round the average to a byte (historical behavior), then ×4 so the
        // shared `>> 18` matrix tail reproduces the historical `>> 16`.
        ChromaPrec::TunedByteRound => (linear_to_gamma_byte((sum + 2) >> 2) as i32) * 4,
    }
}

/// libwebp `VP8ClipUV`: descale from YUV_FIX+2, add the 128 chroma bias, clamp.
/// `rounding = YUV_HALF << 2 = 1 << 17`.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn vp8_clip_uv(uv: i32) -> u8 {
    let x = (uv + (1 << 17) + (128 << 18)) >> 18;
    x.clamp(0, 255) as u8
}

/// U/V from ×4-precision averaged R/G/B channels (the shared matrix tail).
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn uv_from_channels_x4(r: i32, g: i32, b: i32) -> (u8, u8) {
    (
        vp8_clip_uv(-9719 * r - 19081 * g + 28800 * b),
        vp8_clip_uv(28800 * r - 24116 * g - 4684 * b),
    )
}

/// converts the whole image to yuv data and adds values on the end to make it match the macroblock sizes
/// downscales the u/v data as well so it's half the width and height of the y data
// zenyuv path replaces this in production; kept for test_helpers parity testing.
#[allow(dead_code)]
pub(crate) fn convert_image_yuv<const BPP: usize>(
    image_data: &[u8],
    width: u16,
    height: u16,
    stride: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let width = usize::from(width);
    let height = usize::from(height);
    let mb_width = width.div_ceil(16);
    let mb_height = height.div_ceil(16);
    let y_size = 16 * mb_width * 16 * mb_height;
    let luma_width = 16 * mb_width;
    let chroma_width = 8 * mb_width;
    let chroma_size = 8 * mb_width * 8 * mb_height;
    let mut y_bytes = vec![0u8; y_size];
    let mut u_bytes = vec![0u8; chroma_size];
    let mut v_bytes = vec![0u8; chroma_size];

    // Process pairs of rows for chroma downsampling (2x2 averaging)
    let row_pairs = height / 2;
    let odd_height = height & 1 != 0;
    let col_pairs = width / 2;
    let odd_width = width & 1 != 0;

    for row_pair in 0..row_pairs {
        let src_row1 = row_pair * 2;
        let src_row2 = src_row1 + 1;
        let chroma_row = row_pair;

        // Process pairs of columns
        for col_pair in 0..col_pairs {
            let src_col1 = col_pair * 2;
            let src_col2 = src_col1 + 1;
            let chroma_col = col_pair;

            // Get 4 RGB pixels for 2x2 block
            let rgb1 = &image_data[(src_row1 * stride + src_col1) * BPP..][..BPP];
            let rgb2 = &image_data[(src_row1 * stride + src_col2) * BPP..][..BPP];
            let rgb3 = &image_data[(src_row2 * stride + src_col1) * BPP..][..BPP];
            let rgb4 = &image_data[(src_row2 * stride + src_col2) * BPP..][..BPP];

            // Convert to Y
            y_bytes[src_row1 * luma_width + src_col1] = rgb_to_y(rgb1);
            y_bytes[src_row1 * luma_width + src_col2] = rgb_to_y(rgb2);
            y_bytes[src_row2 * luma_width + src_col1] = rgb_to_y(rgb3);
            y_bytes[src_row2 * luma_width + src_col2] = rgb_to_y(rgb4);

            // Convert to U/V with gamma-corrected chroma downsampling
            let (u, v) = gamma_downsample_uv_4(rgb1, rgb2, rgb3, rgb4, TUNED);
            u_bytes[chroma_row * chroma_width + chroma_col] = u;
            v_bytes[chroma_row * chroma_width + chroma_col] = v;
        }

        // Handle last column if width is odd
        if odd_width {
            let src_col = width - 1;
            let chroma_col = col_pairs;

            // Get 2 RGB pixels (vertical pair for odd-width edge)
            let rgb1 = &image_data[(src_row1 * stride + src_col) * BPP..][..BPP];
            let rgb3 = &image_data[(src_row2 * stride + src_col) * BPP..][..BPP];

            // Convert to Y
            y_bytes[src_row1 * luma_width + src_col] = rgb_to_y(rgb1);
            y_bytes[src_row2 * luma_width + src_col] = rgb_to_y(rgb3);

            // Convert to U/V with gamma-corrected averaging of 2 pixels
            let (u, v) = gamma_downsample_uv_2(rgb1, rgb3, TUNED);
            u_bytes[chroma_row * chroma_width + chroma_col] = u;
            v_bytes[chroma_row * chroma_width + chroma_col] = v;
        }
    }

    // Handle last row if height is odd
    if odd_height {
        let src_row = height - 1;
        let chroma_row = row_pairs;

        // Process pairs of columns
        for col_pair in 0..col_pairs {
            let src_col1 = col_pair * 2;
            let src_col2 = src_col1 + 1;
            let chroma_col = col_pair;

            // Get 2 RGB pixels (horizontal pair for odd-height edge)
            let rgb1 = &image_data[(src_row * stride + src_col1) * BPP..][..BPP];
            let rgb2 = &image_data[(src_row * stride + src_col2) * BPP..][..BPP];

            // Convert to Y
            y_bytes[src_row * luma_width + src_col1] = rgb_to_y(rgb1);
            y_bytes[src_row * luma_width + src_col2] = rgb_to_y(rgb2);

            // Convert to U/V with gamma-corrected averaging of 2 pixels
            let (u, v) = gamma_downsample_uv_2(rgb1, rgb2, TUNED);
            u_bytes[chroma_row * chroma_width + chroma_col] = u;
            v_bytes[chroma_row * chroma_width + chroma_col] = v;
        }

        // Handle corner case: both width and height are odd
        if odd_width {
            let src_col = width - 1;
            let chroma_col = col_pairs;

            let rgb = &image_data[(src_row * stride + src_col) * BPP..][..BPP];

            // Convert to Y
            y_bytes[src_row * luma_width + src_col] = rgb_to_y(rgb);

            // U/V: single pixel gamma-averaged with itself (SUM2, rgb_stride=0).
            let (u, v) = gamma_downsample_uv_2(rgb, rgb, TUNED);
            u_bytes[chroma_row * chroma_width + chroma_col] = u;
            v_bytes[chroma_row * chroma_width + chroma_col] = v;
        }
    }

    // Replicate edge pixels to fill macroblock padding
    // Horizontal padding for Y
    for y in 0..height {
        let last_y = y_bytes[y * luma_width + width - 1];
        for x in width..luma_width {
            y_bytes[y * luma_width + x] = last_y;
        }
    }

    // Vertical padding for Y (including horizontal padding area)
    for y in height..(mb_height * 16) {
        for x in 0..luma_width {
            y_bytes[y * luma_width + x] = y_bytes[(height - 1) * luma_width + x];
        }
    }

    // Horizontal padding for U/V
    let chroma_height = height.div_ceil(2);
    let actual_chroma_width = width.div_ceil(2);
    for y in 0..chroma_height {
        let last_u = u_bytes[y * chroma_width + actual_chroma_width - 1];
        let last_v = v_bytes[y * chroma_width + actual_chroma_width - 1];
        for x in actual_chroma_width..chroma_width {
            u_bytes[y * chroma_width + x] = last_u;
            v_bytes[y * chroma_width + x] = last_v;
        }
    }

    // Vertical padding for U/V
    for y in chroma_height..(mb_height * 8) {
        for x in 0..chroma_width {
            u_bytes[y * chroma_width + x] = u_bytes[(chroma_height - 1) * chroma_width + x];
            v_bytes[y * chroma_width + x] = v_bytes[(chroma_height - 1) * chroma_width + x];
        }
    }

    (y_bytes, u_bytes, v_bytes)
}

/// libwebp `kWebpMatrix` Y-from-gray lookup table.
///
/// For R = G = B input the entire RGB→Y transform collapses to a
/// function of one byte:
///
/// ```text
/// Y = ((Y_R + Y_G + Y_B) * g + (16 << YUV_FIX) + YUV_HALF) >> YUV_FIX
///   = ((16839 + 33059 + 6420) * g + 1081344) >> 16
/// ```
///
/// Pre-baked at compile time as a 256-byte `.rodata` table. The inner
/// loop over input pixels auto-vectorizes to `pshufb`-style table
/// lookups — faster than any explicit SIMD multiply because there's
/// no arithmetic, just byte-load-byte-store.
///
/// Coefficients match libwebp's `kWebpMatrix` exactly
/// (`libwebp/sharpyuv/sharpyuv_csp.c`). Byte-identical to what
/// zenyuv's `Matrix::WebpEncoder + Range::Limited` produces for
/// grayscale RGB input — verified by zenyuv's own
/// `webp_encoder_matches_libwebp_kwebp_matrix` test.
const KWEBP_GRAY_TO_Y: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut g = 0;
    while g < 256 {
        let coeff: i32 = 16839 + 33059 + 6420;
        let offset: i32 = (16 << YUV_FIX) + YUV_HALF;
        let y = (coeff * g as i32 + offset) >> YUV_FIX;
        t[g] = if y < 0 {
            0
        } else if y > 255 {
            255
        } else {
            y as u8
        };
        g += 1;
    }
    t
};

pub(crate) fn convert_image_y<const BPP: usize>(
    image_data: &[u8],
    width: u16,
    height: u16,
    stride: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    convert_image_y_strided_bytes::<BPP>(image_data, width, height, stride * BPP)
}

pub(crate) fn convert_image_y_strided_bytes<const BPP: usize>(
    image_data: &[u8],
    width: u16,
    height: u16,
    stride_bytes: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // L8/La8 sRGB-grayscale → libwebp-parity YUV via a const LUT.
    //
    // Per-pixel gray-to-Y for libwebp's kWebpMatrix is a function of
    // one byte (see `KWEBP_GRAY_TO_Y` docs above), so a 256-byte LUT
    // lookup replaces the entire SIMD pipeline. No transient buffer,
    // no zenyuv kernel call, no arithmetic in the hot loop. Output Y
    // matches libwebp's PREC=16 Y bytewise.
    //
    // Chroma is constant 128: R = G = B mathematically produces
    // U = V = 128 (the (R-G) and (B-G) contributions cancel). The +128
    // fill matches the decoder's `(128 << YUV_FIX) + YUV_HALF` chroma
    // bias so DC residual stays at zero and no bits are spent coding
    // a constant offset.
    let width = usize::from(width);
    let height = usize::from(height);
    let mb_width = width.div_ceil(16);
    let mb_height = height.div_ceil(16);
    let y_size = 16 * mb_width * 16 * mb_height;
    let luma_width = 16 * mb_width;
    let chroma_size = 8 * mb_width * 8 * mb_height;
    let mut y_bytes = alloc::vec![0u8; y_size];
    let u_bytes = alloc::vec![128u8; chroma_size];
    let v_bytes = alloc::vec![128u8; chroma_size];

    // LUT scan over input rows. For BPP=2 (La8) we read byte 0 of each
    // pair (the gray byte); the alpha byte is handled separately by
    // the encoder's alpha-plane path.
    for y in 0..height {
        let src_row = &image_data[y * stride_bytes..y * stride_bytes + width * BPP];
        for x in 0..width {
            y_bytes[y * luma_width + x] = KWEBP_GRAY_TO_Y[src_row[x * BPP] as usize];
        }
    }

    // Edge replication for macroblock padding (Y plane only — chroma
    // is already constant).
    for y in 0..height {
        let last_y = y_bytes[y * luma_width + width - 1];
        for x in width..luma_width {
            y_bytes[y * luma_width + x] = last_y;
        }
    }
    for y in height..(mb_height * 16) {
        for x in 0..luma_width {
            y_bytes[y * luma_width + x] = y_bytes[(height - 1) * luma_width + x];
        }
    }

    (y_bytes, u_bytes, v_bytes)
}

/// Convert a horizontal band of L8 (`BPP = 1`) or La8 (`BPP = 2`) rows directly
/// into MB-aligned `y_bytes` starting at `y_row_offset`.
pub(crate) fn convert_gray_rows_into_y_band<const BPP: usize>(
    src: &[u8],
    src_stride_bytes: usize,
    width: usize,
    band_h: usize,
    y_row_offset: usize,
    y_bytes: &mut [u8],
    luma_width: usize,
) {
    for r in 0..band_h {
        let src_row = &src[r * src_stride_bytes..r * src_stride_bytes + width * BPP];
        let dst_row = &mut y_bytes[(y_row_offset + r) * luma_width..][..width];
        for (dst, px) in dst_row.iter_mut().zip(src_row.as_chunks::<BPP>().0) {
            *dst = KWEBP_GRAY_TO_Y[px[0] as usize];
        }
    }
}

// values come from libwebp
// Y = 0.2568 * R + 0.5041 * G + 0.0979 * B + 16
// U = -0.1482 * R - 0.2910 * G + 0.4392 * B + 128
// V = 0.4392 * R - 0.3678 * G - 0.0714 * B + 128

// this is converted to 16 bit fixed point by multiplying by 2^16
// and shifting back

// Encoder-only functions below (used when std feature is enabled)
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn rgb_to_y(rgb: &[u8]) -> u8 {
    let luma = 16839 * i32::from(rgb[0]) + 33059 * i32::from(rgb[1]) + 6420 * i32::from(rgb[2]);
    ((luma + YUV_HALF + (16 << YUV_FIX)) >> YUV_FIX) as u8
}

/// Compute gamma-corrected U/V for a 2×2 pixel block (SUM4), in the selected
/// precision mode. Each R/G/B channel is averaged in linear^0.80 space, then
/// the VP8 U/V matrix + VP8ClipUV are applied.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn gamma_downsample_uv_4(
    p1: &[u8],
    p2: &[u8],
    p3: &[u8],
    p4: &[u8],
    prec: ChromaPrec,
) -> (u8, u8) {
    let gtl = gamma_to_linear;
    let r = channel_x4(gtl(p1[0]) + gtl(p2[0]) + gtl(p3[0]) + gtl(p4[0]), prec);
    let g = channel_x4(gtl(p1[1]) + gtl(p2[1]) + gtl(p3[1]) + gtl(p4[1]), prec);
    let b = channel_x4(gtl(p1[2]) + gtl(p2[2]) + gtl(p3[2]) + gtl(p4[2]), prec);
    uv_from_channels_x4(r, g, b)
}

/// Compute gamma-corrected U/V for a 1×2 or 2×1 pixel pair (SUM2), in the
/// selected precision mode. By the replication identity SUM2(a,b) ≡
/// SUM4(a,a,b,b), so the 2-pixel sum is doubled and routed through the same
/// `channel_x4` as SUM4.
#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn gamma_downsample_uv_2(p1: &[u8], p2: &[u8], prec: ChromaPrec) -> (u8, u8) {
    let gtl = gamma_to_linear;
    let r = channel_x4(2 * (gtl(p1[0]) + gtl(p2[0])), prec);
    let g = channel_x4(2 * (gtl(p1[1]) + gtl(p2[1])), prec);
    let b = channel_x4(2 * (gtl(p1[2]) + gtl(p2[2])), prec);
    uv_from_channels_x4(r, g, b)
}

// ---------------------------------------------------------------------------
// Alpha-weighted chroma (libwebp `WebPAccumulateRGBA`, dsp/yuv.c).
//
// For a 2×2 block whose summed alpha is neither 0 nor 4·255, libwebp averages
// each channel in linear space WEIGHTED BY ALPHA — transparent pixels don't
// pollute the chroma of their visible neighbors:
//
//   value = LinearToGamma(DIVIDE_BY_ALPHA(Σ aᵢ·GammaToLinear(cᵢ), Σ aᵢ), 0)
//
// `kInvAlpha[a]` is exactly floor((1 << kAlphaFix) / a) with kAlphaFix = 19
// (verified against the baked table), so it is computed instead of baked;
// `DIVIDE_BY_ALPHA(sum, a) = (sum · kInvAlpha[a]) >> (kAlphaFix − 2)` — the
// ×4 premultiply LinearToGamma expects is folded into the shift. (#38)

#[inline(always)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn divide_by_alpha(sum: u32, a: u32) -> u32 {
    debug_assert!(a > 0 && a <= 4 * 0xff);
    (sum * ((1u32 << 19) / a)) >> 17
}

/// Weighted SUM4 → (u, v), libwebp-exact precision only.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn gamma_downsample_uv_4_weighted(ps: [&[u8]; 4], alphas: [u32; 4], total_a: u32) -> (u8, u8) {
    let gtl = gamma_to_linear;
    let ch = |c: usize| -> i32 {
        let wsum = alphas[0] * gtl(ps[0][c])
            + alphas[1] * gtl(ps[1][c])
            + alphas[2] * gtl(ps[2][c])
            + alphas[3] * gtl(ps[3][c]);
        linear_to_gamma_fx(divide_by_alpha(wsum, total_a), 0)
    };
    uv_from_channels_x4(ch(0), ch(1), ch(2))
}

/// Weighted SUM2 → (u, v): the two pixels count twice (libwebp's `step=0` /
/// doubled-alpha forms), so `total_a = 2·(a1 + a2)`.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
fn gamma_downsample_uv_2_weighted(p1: &[u8], p2: &[u8], a1: u32, a2: u32) -> (u8, u8) {
    let gtl = gamma_to_linear;
    let total_a = 2 * (a1 + a2);
    let ch = |c: usize| -> i32 {
        let wsum = 2 * (a1 * gtl(p1[c]) + a2 * gtl(p2[c]));
        linear_to_gamma_fx(divide_by_alpha(wsum, total_a), 0)
    };
    uv_from_channels_x4(ch(0), ch(1), ch(2))
}

/// Fast RGB/RGBA/BGR/BGRA → YUV420 conversion using `#[attune]` SIMD for exact
/// `VP8RGBToY` luma and gamma-corrected chroma downsampling for U/V.
pub(crate) fn convert_image_yuv_fast(
    image_data: &[u8],
    color: crate::encoder::PixelLayout,
    width: u16,
    height: u16,
    stride: usize,
    prec: ChromaPrec,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    convert_image_yuv_fast_strided_bytes(
        image_data,
        color,
        width,
        height,
        stride * color.bytes_per_pixel(),
        false,
        prec,
    )
}

/// Byte-stride variant of [`convert_image_yuv_fast`].
pub(crate) fn convert_image_yuv_fast_strided_bytes(
    image_data: &[u8],
    color: crate::encoder::PixelLayout,
    width: u16,
    height: u16,
    stride_bytes: usize,
    force_opaque: bool,
    prec: ChromaPrec,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    encode_yuv_planes(
        image_data,
        color,
        width,
        height,
        stride_bytes,
        force_opaque,
        prec,
    )
}

type YuvPlanes = (Vec<u8>, Vec<u8>, Vec<u8>);

/// Cancellation-aware variant of [`convert_image_yuv_fast`], polling `stop`
/// and `pulse` at the start of every 16-row band.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_image_yuv_fast_with_controls(
    image_data: &[u8],
    color: crate::encoder::PixelLayout,
    width: u16,
    height: u16,
    stride: usize,
    prec: ChromaPrec,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<YuvPlanes, whereat::At<crate::decoder::DecodeError>> {
    encode_yuv_planes_with_controls(
        image_data,
        color,
        width,
        height,
        stride * color.bytes_per_pixel(),
        false,
        prec,
        stop,
        pulse,
    )
}

/// Pack `h` strided rows of `Rgb8`/`Bgr8`/`Rgba8`/`Bgra8` into a tightly-packed
/// `w * h * 3` RGB slice using SIMD kernels.
pub(crate) fn pack_layout_rows_to_rgb(
    src: &[u8],
    color: crate::encoder::PixelLayout,
    w: usize,
    h: usize,
    src_stride_bytes: usize,
    dst_rgb: &mut [u8],
) {
    use crate::encoder::PixelLayout;
    if w == 0 || h == 0 {
        return;
    }
    let tight_rgb_stride = w * 3;
    debug_assert_eq!(dst_rgb.len(), tight_rgb_stride * h);
    match color {
        PixelLayout::Rgb8 => {
            if src_stride_bytes == tight_rgb_stride {
                dst_rgb.copy_from_slice(&src[..tight_rgb_stride * h]);
            } else {
                for y in 0..h {
                    dst_rgb[y * tight_rgb_stride..(y + 1) * tight_rgb_stride].copy_from_slice(
                        &src[y * src_stride_bytes..y * src_stride_bytes + tight_rgb_stride],
                    );
                }
            }
        }
        PixelLayout::Bgr8 => {
            crate::packed_pixels::bgr_to_rgb_strided(
                src,
                dst_rgb,
                w,
                h,
                src_stride_bytes,
                tight_rgb_stride,
            )
            .expect("validated sizes");
        }
        PixelLayout::Rgba8 => {
            crate::packed_pixels::rgba_to_rgb_strided(
                src,
                dst_rgb,
                w,
                h,
                src_stride_bytes,
                tight_rgb_stride,
            )
            .expect("validated sizes");
        }
        PixelLayout::Bgra8 => {
            crate::packed_pixels::bgra_to_rgb_strided(
                src,
                dst_rgb,
                w,
                h,
                src_stride_bytes,
                tight_rgb_stride,
            )
            .expect("validated sizes");
        }
        _ => unreachable!(),
    }
}

/// Copy a tight `src_w x src_h` plane into a `dst_w x dst_h` buffer with edge replication
/// on the right and bottom borders.
pub(crate) fn pad_plane(
    src: &[u8],
    dst: &mut [u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) {
    for y in 0..src_h {
        let sr = &src[y * src_w..(y + 1) * src_w];
        let dr = &mut dst[y * dst_w..(y + 1) * dst_w];
        dr[..src_w].copy_from_slice(sr);
        if dst_w > src_w {
            let last = sr[src_w - 1];
            for x in src_w..dst_w {
                dr[x] = last;
            }
        }
    }
    if dst_h > src_h {
        // Replicate the last written row
        let (filled, rest) = dst.split_at_mut(src_h * dst_w);
        let last_row = &filled[(src_h - 1) * dst_w..];
        for chunk in rest.chunks_exact_mut(dst_w) {
            chunk.copy_from_slice(last_row);
        }
    }
}

/// Replicate rows [src_h..dst_h) by copying the last written row. Used when an
/// image already has mb-aligned width but height < mb-aligned height.
fn pad_plane_vertical(dst: &mut [u8], row_w: usize, src_h: usize, dst_h: usize) {
    if dst_h <= src_h {
        return;
    }
    let (filled, rest) = dst.split_at_mut(src_h * row_w);
    let last_row = &filled[(src_h - 1) * row_w..src_h * row_w];
    for chunk in rest.chunks_exact_mut(row_w) {
        chunk.copy_from_slice(last_row);
    }
}

/// L2-hot bandwise RGB/RGBA/BGR/BGRA → YUV420 (mb-aligned) converter.
///
/// Processes 16-row strips so RGB packing, exact SIMD `VP8RGBToY` luma, and
/// gamma-corrected U/V chroma stay cache-hot without allocating full-frame
/// intermediate RGB, Y, or alpha buffers.
#[allow(clippy::too_many_arguments)]
fn encode_yuv_planes(
    image_data: &[u8],
    color: crate::encoder::PixelLayout,
    width: u16,
    height: u16,
    src_stride_bytes: usize,
    force_opaque: bool,
    prec: ChromaPrec,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    encode_yuv_planes_with_controls(
        image_data,
        color,
        width,
        height,
        src_stride_bytes,
        force_opaque,
        prec,
        None,
        None,
    )
    .expect("infallible without cancellation controls")
}

#[allow(clippy::too_many_arguments)]
fn encode_yuv_planes_with_controls(
    image_data: &[u8],
    color: crate::encoder::PixelLayout,
    width: u16,
    height: u16,
    src_stride_bytes: usize,
    force_opaque: bool,
    prec: ChromaPrec,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<YuvPlanes, whereat::At<crate::decoder::DecodeError>> {
    use crate::encoder::PixelLayout;

    let w = usize::from(width);
    let h = usize::from(height);
    let mb_width = w.div_ceil(16);
    let mb_height = h.div_ceil(16);
    let luma_width = 16 * mb_width;
    let chroma_width = 8 * mb_width;
    let luma_height = 16 * mb_height;
    let chroma_height = 8 * mb_height;
    let y_size = luma_width * luma_height;
    let chroma_size = chroma_width * chroma_height;

    debug_assert!(matches!(
        color,
        PixelLayout::Rgb8 | PixelLayout::Bgr8 | PixelLayout::Rgba8 | PixelLayout::Bgra8
    ));

    // Allocate mb-aligned output buffers up-front.
    let mut y_bytes = alloc::vec![0u8; y_size];
    let mut u_bytes = alloc::vec![0u8; chroma_size];
    let mut v_bytes = alloc::vec![0u8; chroma_size];

    const BAND_H: usize = 16;
    let is_tight_rgb = color == PixelLayout::Rgb8 && src_stride_bytes == w * 3;
    let need_alpha = !force_opaque
        && prec == ChromaPrec::LibwebpExact
        && matches!(color, PixelLayout::Rgba8 | PixelLayout::Bgra8);
    let max_band = h.min(BAND_H);
    let mut rgb_scratch = if is_tight_rgb {
        Vec::new()
    } else {
        alloc::vec![0u8; max_band * w * 3]
    };
    let mut alpha_scratch = if need_alpha {
        alloc::vec![0u8; max_band * w]
    } else {
        Vec::new()
    };

    let mut y_off = 0usize;
    while y_off < h {
        super::api::check_cancel(stop, pulse)?;
        let band_h = (h - y_off).min(BAND_H);
        let src_start = y_off * src_stride_bytes;
        let src_slice = &image_data[src_start..];
        let rgb_band: &[u8] = if is_tight_rgb {
            &src_slice[..band_h * w * 3]
        } else {
            let band_rgb = &mut rgb_scratch[..band_h * w * 3];
            pack_layout_rows_to_rgb(src_slice, color, w, band_h, src_stride_bytes, band_rgb);
            band_rgb
        };
        let alpha_band: Option<&[u8]> = if need_alpha {
            let a_dst = &mut alpha_scratch[..band_h * w];
            for r in 0..band_h {
                let row = &src_slice[r * src_stride_bytes..r * src_stride_bytes + w * 4];
                let dst_row = &mut a_dst[r * w..(r + 1) * w];
                for (dst, px) in dst_row.iter_mut().zip(row.as_chunks::<4>().0) {
                    *dst = px[3];
                }
            }
            Some(a_dst)
        } else {
            None
        };
        convert_rgb_rows_into_yuv_band(
            rgb_band,
            w,
            band_h,
            y_off,
            &mut y_bytes,
            &mut u_bytes,
            &mut v_bytes,
            luma_width,
            chroma_width,
            prec,
            alpha_band,
        );
        y_off += band_h;
    }
    pad_yuv_mb_edges(&mut y_bytes, &mut u_bytes, &mut v_bytes, w, h);
    Ok((y_bytes, u_bytes, v_bytes))
}

/// Exact 16-bit `VP8RGBToY` (`((16839*R + 33059*G + 6420*B + (16<<16) + 32768) >> 16)`)
/// over `h` tight RGB24 rows (`w * 3` bytes/row) into strided Y (`luma_width` bytes/row).
///
/// Bit-identical across AVX2 (`v3`), NEON, WASM128, and scalar for all 16.7M RGB triplets.
pub(crate) fn rgb_to_y_rows(rgb: &[u8], w: usize, h: usize, y_bytes: &mut [u8], luma_width: usize) {
    if w == 0 || h == 0 {
        return;
    }
    debug_assert!(rgb.len() >= h * w * 3);
    debug_assert!(y_bytes.len() >= (h - 1) * luma_width + w);
    attuned!(
        rgb_to_y_rows_impl(rgb, w, h, y_bytes, luma_width),
        [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn rgb_to_y_rows_impl_v4_t(
    _token: X64V4Token,
    rgb: &[u8],
    w: usize,
    h: usize,
    y_bytes: &mut [u8],
    luma_width: usize,
) {
    use archmage::intrinsics::x86_64 as simd_mem;
    use core::arch::x86_64::*;

    const Y_BIAS: i32 = (16 << YUV_FIX) + YUV_HALF;
    let coeff_rb = _mm512_set1_epi32((6420 << 16) | 16839);
    let coeff_gg = _mm512_set1_epi32((16530 << 16) | 16529);
    let bias = _mm512_set1_epi32(Y_BIAS);

    let shuf_rb_lo_128 = _mm_setr_epi8(0, -1, 2, -1, 3, -1, 5, -1, 6, -1, 8, -1, 9, -1, 11, -1);
    let shuf_gg_lo_128 = _mm_setr_epi8(1, -1, 1, -1, 4, -1, 4, -1, 7, -1, 7, -1, 10, -1, 10, -1);
    let shuf_rb_hi_128 = _mm_setr_epi8(4, -1, 6, -1, 7, -1, 9, -1, 10, -1, 12, -1, 13, -1, 15, -1);
    let shuf_gg_hi_128 = _mm_setr_epi8(5, -1, 5, -1, 8, -1, 8, -1, 11, -1, 11, -1, 14, -1, 14, -1);
    let shuf_rb_lo = _mm512_broadcast_i32x4(shuf_rb_lo_128);
    let shuf_gg_lo = _mm512_broadcast_i32x4(shuf_gg_lo_128);
    let shuf_rb_hi = _mm512_broadcast_i32x4(shuf_rb_hi_128);
    let shuf_gg_hi = _mm512_broadcast_i32x4(shuf_gg_hi_128);

    // Fix lane order after _mm512_packus_epi16:
    // y16 has 128-bit lanes: L0=[Y0..7], L1=[Y8..15], L2=[Y16..23], L3=[Y24..31].
    // Extract low 256b and high 256b, pack each to 16 bytes -> 32 Y bytes.
    for r in 0..h {
        let src_row = &rgb[r * w * 3..(r + 1) * w * 3];
        let dst_row = &mut y_bytes[r * luma_width..][..w];
        let (src_chunks, src_rem) = src_row.as_chunks::<96>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<32>();

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let l0 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[0..16]).unwrap());
            let l1 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[24..40]).unwrap());
            let l2 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[48..64]).unwrap());
            let l3 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[72..88]).unwrap());
            let v_lo = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set_m128i(l1, l0)),
                _mm256_set_m128i(l3, l2),
            );

            let h0 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[8..24]).unwrap());
            let h1 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[32..48]).unwrap());
            let h2 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[56..72]).unwrap());
            let h3 = simd_mem::_mm_loadu_si128(<&[u8; 16]>::try_from(&sc[80..96]).unwrap());
            let v_hi = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set_m128i(h1, h0)),
                _mm256_set_m128i(h3, h2),
            );

            let y_03 = _mm512_srai_epi32::<16>(_mm512_add_epi32(
                _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_shuffle_epi8(v_lo, shuf_rb_lo), coeff_rb),
                    _mm512_madd_epi16(_mm512_shuffle_epi8(v_lo, shuf_gg_lo), coeff_gg),
                ),
                bias,
            ));
            let y_47 = _mm512_srai_epi32::<16>(_mm512_add_epi32(
                _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_shuffle_epi8(v_hi, shuf_rb_hi), coeff_rb),
                    _mm512_madd_epi16(_mm512_shuffle_epi8(v_hi, shuf_gg_hi), coeff_gg),
                ),
                bias,
            ));

            let y16 = _mm512_packus_epi32(y_03, y_47);
            let y16_lo = _mm512_castsi512_si256(y16);
            let y16_hi = _mm512_extracti64x4_epi64::<1>(y16);
            let y8_lo = _mm_packus_epi16(
                _mm256_castsi256_si128(y16_lo),
                _mm256_extracti128_si256::<1>(y16_lo),
            );
            let y8_hi = _mm_packus_epi16(
                _mm256_castsi256_si128(y16_hi),
                _mm256_extracti128_si256::<1>(y16_hi),
            );
            let (d0, d1) = dc.split_at_mut(16);
            simd_mem::_mm_storeu_si128(<&mut [u8; 16]>::try_from(d0).unwrap(), y8_lo);
            simd_mem::_mm_storeu_si128(<&mut [u8; 16]>::try_from(d1).unwrap(), y8_hi);
        }

        for (dst, px) in dst_rem.iter_mut().zip(src_rem.as_chunks::<3>().0) {
            *dst = rgb_to_y(px);
        }
    }
}

#[attune(_v3_t, import_intrinsics)]
fn rgb_to_y_rows_impl(rgb: &[u8], w: usize, h: usize, y_bytes: &mut [u8], luma_width: usize) {
    // 16839*R + 33059*G + 6420*B + (16<<16) + 32768, shifted right by 16.
    // Split 33059 = 16529 + 16530 so every coefficient fits in signed i16 for
    // exact vpmaddwd (`_mm256_madd_epi16`) without overflow.
    const Y_BIAS: i32 = (16 << YUV_FIX) + YUV_HALF;
    let coeff_rb = _mm256_set1_epi32((6420 << 16) | 16839);
    let coeff_gg = _mm256_set1_epi32((16530 << 16) | 16529);
    let bias = _mm256_set1_epi32(Y_BIAS);

    // Each 128-bit lane loads 8 pixels via two overlapping 16-byte loads:
    //   v_lo lane: bytes 0..16  (p0..p3 at 0..12)
    //   v_hi lane: bytes 8..24  (p4..p7 at 4..16)
    // vpshufb extracts zero-extended i16 pairs [r, b] and [g, g] directly.
    let shuf_rb_lo = _mm256_setr_epi8(
        0, -1, 2, -1, 3, -1, 5, -1, 6, -1, 8, -1, 9, -1, 11, -1, 0, -1, 2, -1, 3, -1, 5, -1, 6, -1,
        8, -1, 9, -1, 11, -1,
    );
    let shuf_gg_lo = _mm256_setr_epi8(
        1, -1, 1, -1, 4, -1, 4, -1, 7, -1, 7, -1, 10, -1, 10, -1, 1, -1, 1, -1, 4, -1, 4, -1, 7,
        -1, 7, -1, 10, -1, 10, -1,
    );
    let shuf_rb_hi = _mm256_setr_epi8(
        4, -1, 6, -1, 7, -1, 9, -1, 10, -1, 12, -1, 13, -1, 15, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10,
        -1, 12, -1, 13, -1, 15, -1,
    );
    let shuf_gg_hi = _mm256_setr_epi8(
        5, -1, 5, -1, 8, -1, 8, -1, 11, -1, 11, -1, 14, -1, 14, -1, 5, -1, 5, -1, 8, -1, 8, -1, 11,
        -1, 11, -1, 14, -1, 14, -1,
    );

    for r in 0..h {
        let src_row = &rgb[r * w * 3..(r + 1) * w * 3];
        let dst_row = &mut y_bytes[r * luma_width..][..w];
        let (src_chunks, src_rem) = src_row.as_chunks::<48>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<16>();

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let lo0 = _mm_loadu_si128(<&[u8; 16]>::try_from(&sc[0..16]).unwrap());
            let lo1 = _mm_loadu_si128(<&[u8; 16]>::try_from(&sc[8..24]).unwrap());
            let hi0 = _mm_loadu_si128(<&[u8; 16]>::try_from(&sc[24..40]).unwrap());
            let hi1 = _mm_loadu_si128(<&[u8; 16]>::try_from(&sc[32..48]).unwrap());

            let v_lo = _mm256_set_m128i(hi0, lo0);
            let v_hi = _mm256_set_m128i(hi1, lo1);

            let rb_03 = _mm256_shuffle_epi8(v_lo, shuf_rb_lo);
            let gg_03 = _mm256_shuffle_epi8(v_lo, shuf_gg_lo);
            let y_03 = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(rb_03, coeff_rb),
                    _mm256_madd_epi16(gg_03, coeff_gg),
                ),
                bias,
            ));

            let rb_47 = _mm256_shuffle_epi8(v_hi, shuf_rb_hi);
            let gg_47 = _mm256_shuffle_epi8(v_hi, shuf_gg_hi);
            let y_47 = _mm256_srai_epi32::<16>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_madd_epi16(rb_47, coeff_rb),
                    _mm256_madd_epi16(gg_47, coeff_gg),
                ),
                bias,
            ));

            // Pack [Y0..3 | Y8..11] and [Y4..7 | Y12..15] -> [Y0..7 | Y8..15] (u16) -> [Y0..15] (u8).
            let y16 = _mm256_packus_epi32(y_03, y_47);
            let y8 = _mm_packus_epi16(
                _mm256_castsi256_si128(y16),
                _mm256_extracti128_si256::<1>(y16),
            );
            _mm_storeu_si128(dc, y8);
        }

        for (dst, px) in dst_rem.iter_mut().zip(src_rem.as_chunks::<3>().0) {
            *dst = rgb_to_y(px);
        }
    }
}

#[attune(_neon_t, import_intrinsics)]
fn rgb_to_y_rows_impl(rgb: &[u8], w: usize, h: usize, y_bytes: &mut [u8], luma_width: usize) {
    let kr = vdup_n_u16(16839);
    let kg = vdup_n_u16(33059);
    let kb = vdup_n_u16(6420);
    let bias = vdupq_n_u32(((16 << YUV_FIX) + YUV_HALF) as u32);

    for r in 0..h {
        let src_row = &rgb[r * w * 3..(r + 1) * w * 3];
        let dst_row = &mut y_bytes[r * luma_width..][..w];
        let (src_chunks, src_rem) = src_row.as_chunks::<48>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<16>();

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let rgb_v = vld3q_u8(sc);
            let r_lo = vmovl_u8(vget_low_u8(rgb_v.0));
            let g_lo = vmovl_u8(vget_low_u8(rgb_v.1));
            let b_lo = vmovl_u8(vget_low_u8(rgb_v.2));

            let q0 = vshrn_n_u32::<16>(vaddq_u32(
                vmlal_u16(
                    vmlal_u16(vmull_u16(vget_low_u16(r_lo), kr), vget_low_u16(g_lo), kg),
                    vget_low_u16(b_lo),
                    kb,
                ),
                bias,
            ));
            let q1 = vshrn_n_u32::<16>(vaddq_u32(
                vmlal_u16(
                    vmlal_u16(vmull_u16(vget_high_u16(r_lo), kr), vget_high_u16(g_lo), kg),
                    vget_high_u16(b_lo),
                    kb,
                ),
                bias,
            ));
            let y_lo = vmovn_u16(vcombine_u16(q0, q1));

            let r_hi = vmovl_high_u8(rgb_v.0);
            let g_hi = vmovl_high_u8(rgb_v.1);
            let b_hi = vmovl_high_u8(rgb_v.2);

            let q2 = vshrn_n_u32::<16>(vaddq_u32(
                vmlal_u16(
                    vmlal_u16(vmull_u16(vget_low_u16(r_hi), kr), vget_low_u16(g_hi), kg),
                    vget_low_u16(b_hi),
                    kb,
                ),
                bias,
            ));
            let q3 = vshrn_n_u32::<16>(vaddq_u32(
                vmlal_u16(
                    vmlal_u16(vmull_u16(vget_high_u16(r_hi), kr), vget_high_u16(g_hi), kg),
                    vget_high_u16(b_hi),
                    kb,
                ),
                bias,
            ));
            let y_hi = vmovn_u16(vcombine_u16(q2, q3));

            vst1q_u8(dc, vcombine_u8(y_lo, y_hi));
        }

        for (dst, px) in dst_rem.iter_mut().zip(src_rem.as_chunks::<3>().0) {
            *dst = rgb_to_y(px);
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[arcane]
fn rgb_to_y_rows_impl_wasm128_t(
    _token: Wasm128Token,
    rgb: &[u8],
    w: usize,
    h: usize,
    y_bytes: &mut [u8],
    luma_width: usize,
) {
    use archmage::intrinsics::wasm32 as simd_mem;
    use core::arch::wasm32::*;

    let kr = u16x8_splat(16839);
    let kg = u16x8_splat(33059);
    let kb = u16x8_splat(6420);
    let bias = u32x4_splat((16 << YUV_FIX) as u32 + YUV_HALF as u32);

    for r in 0..h {
        let src_row = &rgb[r * w * 3..(r + 1) * w * 3];
        let dst_row = &mut y_bytes[r * luma_width..][..w];
        let (src_chunks, src_rem) = src_row.as_chunks::<48>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<16>();

        for (sc, dc) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v0 = simd_mem::v128_load(<&[u8; 16]>::try_from(&sc[0..16]).unwrap());
            let v1 = simd_mem::v128_load(<&[u8; 16]>::try_from(&sc[16..32]).unwrap());
            let v2 = simd_mem::v128_load(<&[u8; 16]>::try_from(&sc[32..48]).unwrap());

            // Pixels 0..8
            let r0 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                0,
                3,
                6,
                9,
                12,
                15,
                18,
                21,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v0, v1));
            let g0 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                1,
                4,
                7,
                10,
                13,
                16,
                19,
                22,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v0, v1));
            let b0 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                2,
                5,
                8,
                11,
                14,
                17,
                20,
                23,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v0, v1));

            let y0_lo = u32x4_shr(
                u32x4_add(
                    u32x4_add(
                        u32x4_extmul_low_u16x8(r0, kr),
                        u32x4_extmul_low_u16x8(g0, kg),
                    ),
                    u32x4_add(u32x4_extmul_low_u16x8(b0, kb), bias),
                ),
                16,
            );
            let y0_hi = u32x4_shr(
                u32x4_add(
                    u32x4_add(
                        u32x4_extmul_high_u16x8(r0, kr),
                        u32x4_extmul_high_u16x8(g0, kg),
                    ),
                    u32x4_add(u32x4_extmul_high_u16x8(b0, kb), bias),
                ),
                16,
            );
            let y0_16 = i16x8_narrow_i32x4(y0_lo, y0_hi);

            // Pixels 8..16
            let r1 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                8,
                11,
                14,
                17,
                20,
                23,
                26,
                29,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v1, v2));
            let g1 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                9,
                12,
                15,
                18,
                21,
                24,
                27,
                30,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v1, v2));
            let b1 = u16x8_extend_low_u8x16(i8x16_shuffle::<
                10,
                13,
                16,
                19,
                22,
                25,
                28,
                31,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            >(v1, v2));

            let y1_lo = u32x4_shr(
                u32x4_add(
                    u32x4_add(
                        u32x4_extmul_low_u16x8(r1, kr),
                        u32x4_extmul_low_u16x8(g1, kg),
                    ),
                    u32x4_add(u32x4_extmul_low_u16x8(b1, kb), bias),
                ),
                16,
            );
            let y1_hi = u32x4_shr(
                u32x4_add(
                    u32x4_add(
                        u32x4_extmul_high_u16x8(r1, kr),
                        u32x4_extmul_high_u16x8(g1, kg),
                    ),
                    u32x4_add(u32x4_extmul_high_u16x8(b1, kb), bias),
                ),
                16,
            );
            let y1_16 = i16x8_narrow_i32x4(y1_lo, y1_hi);

            simd_mem::v128_store(dc, u8x16_narrow_i16x8(y0_16, y1_16));
        }

        for (dst, px) in dst_rem.iter_mut().zip(src_rem.as_chunks::<3>().0) {
            *dst = rgb_to_y(px);
        }
    }
}

#[attune(_scalar_t)]
fn rgb_to_y_rows_impl(rgb: &[u8], w: usize, h: usize, y_bytes: &mut [u8], luma_width: usize) {
    for r in 0..h {
        let src_row = &rgb[r * w * 3..(r + 1) * w * 3];
        let dst_row = &mut y_bytes[r * luma_width..][..w];
        for (dst, px) in dst_row.iter_mut().zip(src_row.as_chunks::<3>().0) {
            *dst = rgb_to_y(px);
        }
    }
}

/// Build the dense 16384-entry LUT mapping a 4-pixel gamma-linear SUM (0..16380,
/// i.e. NOT pre-divided by 4) directly to the ×4-precision averaged channel
/// value for the selected mode (see [`channel_x4`]). Indexed by `sum & 0x3FFF`
/// (max real sum is 4·4095 = 16380 < 16384, so `tab_pos = sum>>9 ≤ 31` and the
/// 33-entry inverse table is never over-indexed). The two LUTs feed the same
/// SIMD matrix/descale tail; only the LUT differs between tuned and parity.
#[cfg(feature = "std")]
fn chroma_channel_lut(prec: ChromaPrec) -> &'static [i16; 16384] {
    use std::sync::OnceLock;
    static PARITY: OnceLock<alloc::boxed::Box<[i16; 16384]>> = OnceLock::new();
    static TUNED: OnceLock<alloc::boxed::Box<[i16; 16384]>> = OnceLock::new();
    let cell = match prec {
        ChromaPrec::LibwebpExact => &PARITY,
        ChromaPrec::TunedByteRound => &TUNED,
    };
    cell.get_or_init(|| {
        let mut t = alloc::boxed::Box::new([0i16; 16384]);
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = channel_x4(i as u32, prec) as i16;
        }
        t
    })
}

/// Portable SIMD kernel for gamma-corrected U/V chroma downsampling using
/// `#[attune(_*_t, define(i32x8))]` and register-accumulated gamma LUT lookup.
#[cfg(feature = "std")]
#[attune(_*_t, define(i32x8))]
fn gamma_chroma_rows_generic(
    token: Token,
    rgb: &[u8],
    w: usize,
    row_pairs: usize,
    bulk_col_pairs: usize,
    u_bytes: &mut [u8],
    v_bytes: &mut [u8],
    chroma_width: usize,
    gamma_lut: &[u16; 256],
    inv_gamma_fx_dense: &[i16; 16384],
) {
    // libwebp keeps the gamma-averaged R/G/B at YUV_FIX+2 (×4) precision through
    // the U/V matrix, then VP8ClipUV descales by 18 and adds the 128 bias:
    //   uv = (-9719·R -19081·G +28800·B + (1<<17) + (128<<18)) >> 18, clamped.
    let uv_bias = (128i32 << 18) + (1 << 17);
    let u_r = i32x8::splat_t(token, -9719);
    let u_g = i32x8::splat_t(token, -19081);
    let u_b = i32x8::splat_t(token, 28800);
    let v_r = i32x8::splat_t(token, 28800);
    let v_g = i32x8::splat_t(token, -24116);
    let v_b = i32x8::splat_t(token, -4684);
    let uv_bias_v = i32x8::splat_t(token, uv_bias);

    for row_pair in 0..row_pairs {
        let r1 = row_pair * 2;
        let r2 = r1 + 1;
        let top_row_off = r1 * w * 3;
        let bot_row_off = r2 * w * 3;
        let mut cp = 0;
        while cp < bulk_col_pairs {
            let col0 = cp * 2;
            let top: &[u8; 48] = (&rgb[top_row_off + col0 * 3..top_row_off + col0 * 3 + 48])
                .try_into()
                .unwrap();
            let bot: &[u8; 48] = (&rgb[bot_row_off + col0 * 3..bot_row_off + col0 * 3 + 48])
                .try_into()
                .unwrap();

            // Accumulate 2×2 gamma-linear sums directly in registers and look up
            // the ×4-precision inverse-gamma value (max sum = 4*4095 = 16380 <= 0x3FFF).
            let mut r_fx = [0i32; 8];
            let mut g_fx = [0i32; 8];
            let mut b_fx = [0i32; 8];
            for i in 0..8 {
                let b0 = i * 6;
                let r_sum = usize::from(gamma_lut[usize::from(top[b0])])
                    + usize::from(gamma_lut[usize::from(top[b0 + 3])])
                    + usize::from(gamma_lut[usize::from(bot[b0])])
                    + usize::from(gamma_lut[usize::from(bot[b0 + 3])]);
                let g_sum = usize::from(gamma_lut[usize::from(top[b0 + 1])])
                    + usize::from(gamma_lut[usize::from(top[b0 + 4])])
                    + usize::from(gamma_lut[usize::from(bot[b0 + 1])])
                    + usize::from(gamma_lut[usize::from(bot[b0 + 4])]);
                let b_sum = usize::from(gamma_lut[usize::from(top[b0 + 2])])
                    + usize::from(gamma_lut[usize::from(top[b0 + 5])])
                    + usize::from(gamma_lut[usize::from(bot[b0 + 2])])
                    + usize::from(gamma_lut[usize::from(bot[b0 + 5])]);
                r_fx[i] = i32::from(inv_gamma_fx_dense[r_sum & 0x3FFF]);
                g_fx[i] = i32::from(inv_gamma_fx_dense[g_sum & 0x3FFF]);
                b_fx[i] = i32::from(inv_gamma_fx_dense[b_sum & 0x3FFF]);
            }

            // SIMD YCbCr matrix on ×4 values (VP8ClipUV: >>18)
            let r_v = i32x8::from_array_t(token, r_fx);
            let g_v = i32x8::from_array_t(token, g_fx);
            let b_v = i32x8::from_array_t(token, b_fx);
            let u_vals = uv_bias_v + r_v * u_r + g_v * u_g + b_v * u_b;
            let v_vals = uv_bias_v + r_v * v_r + g_v * v_g + b_v * v_b;

            let mut u_i32 = [0i32; 8];
            let mut v_i32 = [0i32; 8];
            u_vals.shr_arithmetic_const::<18>().store(&mut u_i32);
            v_vals.shr_arithmetic_const::<18>().store(&mut v_i32);

            let idx = row_pair * chroma_width + cp;
            let u_dst: &mut [u8; 8] = (&mut u_bytes[idx..idx + 8]).try_into().unwrap();
            let v_dst: &mut [u8; 8] = (&mut v_bytes[idx..idx + 8]).try_into().unwrap();
            for i in 0..8 {
                u_dst[i] = u_i32[i].clamp(0, 255) as u8;
                v_dst[i] = v_i32[i].clamp(0, 255) as u8;
            }

            cp += 8;
        }
    }
}

/// Compute gamma-corrected U/V chroma for a contiguous band of tight RGB rows
/// (`w * h * 3` bytes) into `u_bytes`/`v_bytes` (row stride `chroma_width`),
/// without MB edge padding.
///
/// Caller must ensure `u_bytes`/`v_bytes` have at least `h.div_ceil(2) * chroma_width` bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gamma_chroma_band(
    rgb: &[u8],
    w: usize,
    h: usize,
    u_bytes: &mut [u8],
    v_bytes: &mut [u8],
    chroma_width: usize,
    prec: ChromaPrec,
    alpha: Option<&[u8]>,
) {
    let row_pairs = h / 2;
    let odd_height = h & 1 != 0;
    let col_pairs = w / 2;
    let odd_width = w & 1 != 0;

    let px = |x: usize, y: usize| -> &[u8] { &rgb[(y * w + x) * 3..(y * w + x) * 3 + 3] };

    #[cfg(feature = "std")]
    let simd_col_pairs = {
        let bulk_col_pairs = col_pairs & !7;
        if bulk_col_pairs > 0 {
            attuned!(
                gamma_chroma_rows_generic(
                    rgb,
                    w,
                    row_pairs,
                    bulk_col_pairs,
                    u_bytes,
                    v_bytes,
                    chroma_width,
                    &GAMMA_TO_LINEAR_TAB,
                    chroma_channel_lut(prec),
                ),
                [_v3, _neon, _wasm128, _scalar]
            );
        }
        bulk_col_pairs
    };
    #[cfg(not(feature = "std"))]
    let simd_col_pairs = 0usize;

    // Scalar tail for UV only — Y is already correct from zenyuv.
    for row_pair in 0..row_pairs {
        let r1 = row_pair * 2;
        let r2 = r1 + 1;
        for col_pair in simd_col_pairs..col_pairs {
            let c1 = col_pair * 2;
            let c2 = c1 + 1;
            let (u, v) =
                gamma_downsample_uv_4(px(c1, r1), px(c2, r1), px(c1, r2), px(c2, r2), prec);
            let idx = row_pair * chroma_width + col_pair;
            u_bytes[idx] = u;
            v_bytes[idx] = v;
        }
        if odd_width {
            let c = w - 1;
            let (u, v) = gamma_downsample_uv_2(px(c, r1), px(c, r2), prec);
            let idx = row_pair * chroma_width + col_pairs;
            u_bytes[idx] = u;
            v_bytes[idx] = v;
        }
    }
    if odd_height {
        let r = h - 1;
        for col_pair in 0..col_pairs {
            let c1 = col_pair * 2;
            let c2 = c1 + 1;
            let (u, v) = gamma_downsample_uv_2(px(c1, r), px(c2, r), prec);
            let idx = row_pairs * chroma_width + col_pair;
            u_bytes[idx] = u;
            v_bytes[idx] = v;
        }
        if odd_width {
            // Corner pixel: libwebp does SUM2 with rgb_stride=0 (the pixel
            // averaged with itself), NOT a per-pixel conversion.
            let c = w - 1;
            let p = px(c, r);
            let (u, v) = gamma_downsample_uv_2(p, p, prec);
            let idx = row_pairs * chroma_width + col_pairs;
            u_bytes[idx] = u;
            v_bytes[idx] = v;
        }
    }

    // Alpha-weighted fixup: recompute the (rare) mixed-alpha blocks.
    if let Some(a_plane) = alpha {
        let a = |x: usize, y: usize| -> u32 { u32::from(a_plane[y * w + x]) };
        for row_pair in 0..row_pairs {
            let (r1, r2) = (row_pair * 2, row_pair * 2 + 1);
            for col_pair in 0..col_pairs {
                let (c1, c2) = (col_pair * 2, col_pair * 2 + 1);
                let alphas = [a(c1, r1), a(c2, r1), a(c1, r2), a(c2, r2)];
                let total: u32 = alphas.iter().sum();
                if total != 0 && total != 4 * 0xff {
                    let idx = row_pair * chroma_width + col_pair;
                    let (u, v) = gamma_downsample_uv_4_weighted(
                        [px(c1, r1), px(c2, r1), px(c1, r2), px(c2, r2)],
                        alphas,
                        total,
                    );
                    u_bytes[idx] = u;
                    v_bytes[idx] = v;
                }
            }
            if odd_width {
                let c = w - 1;
                let (a1, a2) = (a(c, r1), a(c, r2));
                let total = 2 * (a1 + a2);
                if total != 0 && total != 4 * 0xff {
                    let idx = row_pair * chroma_width + col_pairs;
                    let (u, v) = gamma_downsample_uv_2_weighted(px(c, r1), px(c, r2), a1, a2);
                    u_bytes[idx] = u;
                    v_bytes[idx] = v;
                }
            }
        }
        if odd_height {
            let r = h - 1;
            for col_pair in 0..col_pairs {
                let (c1, c2) = (col_pair * 2, col_pair * 2 + 1);
                let (a1, a2) = (a(c1, r), a(c2, r));
                let total = 2 * (a1 + a2);
                if total != 0 && total != 4 * 0xff {
                    let idx = row_pairs * chroma_width + col_pair;
                    let (u, v) = gamma_downsample_uv_2_weighted(px(c1, r), px(c2, r), a1, a2);
                    u_bytes[idx] = u;
                    v_bytes[idx] = v;
                }
            }
            // Corner: SUM2 of the pixel with itself — total alpha 4·a is 0
            // or 1020 for every a∈{0,255}; mixed is impossible only for
            // those extremes, so re-derive when 0 < a < 255.
            if odd_width {
                let c = w - 1;
                let av = a(c, r);
                let total = 4 * av;
                if total != 0 && total != 4 * 0xff {
                    let idx = row_pairs * chroma_width + col_pairs;
                    let p = px(c, r);
                    let (u, v) = gamma_downsample_uv_2_weighted(p, p, av, av);
                    u_bytes[idx] = u;
                    v_bytes[idx] = v;
                }
            }
        }
    }
}

/// Convert a horizontal band of tight RGB rows (`w * band_h * 3` bytes) directly
/// into MB-aligned `(y_bytes, u_bytes, v_bytes)` starting at even `y_row_offset`.
///
/// Uses exact 16-bit `#[attune]` SIMD `VP8RGBToY` for luma across all tiers
/// and precision modes, and gamma-corrected chroma downsampling for U/V.
/// Caller must call [`pad_yuv_mb_edges`] once all rows are written.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_rgb_rows_into_yuv_band(
    rgb: &[u8],
    w: usize,
    band_h: usize,
    y_row_offset: usize,
    y_bytes: &mut [u8],
    u_bytes: &mut [u8],
    v_bytes: &mut [u8],
    luma_width: usize,
    chroma_width: usize,
    prec: ChromaPrec,
    alpha_band: Option<&[u8]>,
) {
    debug_assert_eq!(y_row_offset % 2, 0);
    if band_h == 0 || w == 0 {
        return;
    }
    let y_off = y_row_offset * luma_width;
    rgb_to_y_rows(rgb, w, band_h, &mut y_bytes[y_off..], luma_width);
    let uv_off = (y_row_offset / 2) * chroma_width;
    gamma_chroma_band(
        rgb,
        w,
        band_h,
        &mut u_bytes[uv_off..],
        &mut v_bytes[uv_off..],
        chroma_width,
        prec,
        alpha_band,
    );
}

/// Replicate right and bottom macroblock padding edges for `(y_bytes, u_bytes, v_bytes)`.
pub(crate) fn pad_yuv_mb_edges(
    y_bytes: &mut [u8],
    u_bytes: &mut [u8],
    v_bytes: &mut [u8],
    w: usize,
    h: usize,
) {
    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let luma_w = mb_w * 16;
    let luma_h = mb_h * 16;
    let chroma_w = mb_w * 8;
    let chroma_h = mb_h * 8;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);

    if luma_w > w {
        for y in 0..h {
            let row = &mut y_bytes[y * luma_w..(y + 1) * luma_w];
            let last = row[w - 1];
            row[w..].fill(last);
        }
    }
    pad_plane_vertical(y_bytes, luma_w, h, luma_h);

    if chroma_w > cw {
        for y in 0..ch {
            let u_row = &mut u_bytes[y * chroma_w..(y + 1) * chroma_w];
            let last_u = u_row[cw - 1];
            u_row[cw..].fill(last_u);
            let v_row = &mut v_bytes[y * chroma_w..(y + 1) * chroma_w];
            let last_v = v_row[cw - 1];
            v_row[cw..].fill(last_v);
        }
    }
    pad_plane_vertical(u_bytes, chroma_w, ch, chroma_h);
    pad_plane_vertical(v_bytes, chroma_w, ch, chroma_h);
}

/// Import raw YUV 4:2:0 planes into macroblock-aligned buffers.
///
/// Copies Y/U/V planes with macroblock padding (edge replication).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn import_yuv420_planes(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: u16,
    height: u16,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let w = usize::from(width);
    let uv_w = w.div_ceil(2);
    import_yuv420_planes_strided(y_plane, w, u_plane, uv_w, v_plane, uv_w, width, height)
}

/// Import strided raw YUV 4:2:0 planes into macroblock-aligned buffers.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn import_yuv420_planes_strided(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    width: u16,
    height: u16,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let w = usize::from(width);
    let h = usize::from(height);
    let mb_width = w.div_ceil(16);
    let mb_height = h.div_ceil(16);
    let luma_width = 16 * mb_width;
    let chroma_width = 8 * mb_width;
    let y_size = luma_width * 16 * mb_height;
    let chroma_size = chroma_width * 8 * mb_height;

    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);

    let mut y_bytes = vec![0u8; y_size];
    let mut u_bytes = vec![0u8; chroma_size];
    let mut v_bytes = vec![0u8; chroma_size];

    for y in 0..h {
        let src_start = y * y_stride;
        let dst_start = y * luma_width;
        y_bytes[dst_start..dst_start + w].copy_from_slice(&y_plane[src_start..src_start + w]);
    }
    for y in 0..uv_h {
        let u_start = y * u_stride;
        let v_start = y * v_stride;
        let dst_start = y * chroma_width;
        u_bytes[dst_start..dst_start + uv_w].copy_from_slice(&u_plane[u_start..u_start + uv_w]);
        v_bytes[dst_start..dst_start + uv_w].copy_from_slice(&v_plane[v_start..v_start + uv_w]);
    }

    pad_yuv_mb_edges(&mut y_bytes, &mut u_bytes, &mut v_bytes, w, h);
    (y_bytes, u_bytes, v_bytes)
}

/// Validate a [`zenpixels::PlanarView`] for VP8 native 4:2:0 YCbCr (or YCbCrA) encoding.
///
/// Requires:
/// - 3-plane `Y + Cb + Cr` or 4-plane `Y + Cb + Cr + Alpha`
/// - `U8` samples with `(1, 1)` luma/alpha and `(2, 2)` chroma subsampling
/// - Even `crop_origin` (VP8 4:2:0 phase alignment)
/// - `BT.601` or unspecified matrix coefficients
/// - `Narrow` (limited) or unspecified signal range
/// - Straight (or unspecified) alpha when an alpha plane is present
#[allow(clippy::type_complexity)]
pub(crate) fn validate_yuv420_planar_view<'a>(
    planes: &zenpixels::PlanarView<'a>,
) -> crate::encoder::EncodeResult<(
    zenpixels::PlaneView<'a>,
    zenpixels::PlaneView<'a>,
    zenpixels::PlaneView<'a>,
    Option<zenpixels::PlaneView<'a>>,
)> {
    use crate::encoder::EncodeError;
    use whereat::at;
    use zencodec::UnsupportedOperation;
    use zenpixels::{AlphaMode, MatrixCoefficients, SampleType, SignalRange};

    let (y_plane, cb_plane, cr_plane, alpha_plane) = planes
        .ycbcra_planes()
        .ok_or_else(|| at!(EncodeError::from(UnsupportedOperation::PixelFormat)))?;

    let w = planes.width();
    let h = planes.height();
    let (ox, oy) = planes.crop_origin();
    if ox % 2 != 0 || oy % 2 != 0 {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);

    let y_fmt = y_plane.format();
    let cb_fmt = cb_plane.format();
    let cr_fmt = cr_plane.format();
    if y_fmt.sample() != SampleType::U8
        || cb_fmt.sample() != SampleType::U8
        || cr_fmt.sample() != SampleType::U8
        || y_fmt.components() != 1
        || cb_fmt.components() != 1
        || cr_fmt.components() != 1
        || y_fmt.subsampling_divisors() != (1, 1)
        || cb_fmt.subsampling_divisors() != (2, 2)
        || cr_fmt.subsampling_divisors() != (2, 2)
        || y_plane.size() != (w, h)
        || cb_plane.size() != (uv_w, uv_h)
        || cr_plane.size() != (uv_w, uv_h)
    {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }

    if let Some(a) = &alpha_plane {
        let a_fmt = a.format();
        if a_fmt.sample() != SampleType::U8
            || a_fmt.components() != 1
            || a_fmt.subsampling_divisors() != (1, 1)
            || a.size() != (w, h)
        {
            return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
        }
        if matches!(
            planes.effective_alpha(),
            Some(AlphaMode::Premultiplied | AlphaMode::Undefined)
        ) {
            return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
        }
    }

    if let Some(matrix) = planes.matrix_coefficients()
        && matrix != MatrixCoefficients::BT601
    {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }
    if let Some(range) = planes.effective_range()
        && range != SignalRange::Narrow
    {
        return Err(at!(EncodeError::from(UnsupportedOperation::PixelFormat)));
    }

    Ok((y_plane, cb_plane, cr_plane, alpha_plane))
}

/// Copy rows from a validated 4:2:0 [`zenpixels::PlanarView`] strip into MB-aligned
/// `(y_bytes, u_bytes, v_bytes)` (and optional tight `alpha_plane`) starting at even `y_offset`.
///
/// Works seamlessly on both single-slab strided and multi-band `PlaneView`s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_planar_strip_into_mb_planes(
    y_plane: &zenpixels::PlaneView<'_>,
    cb_plane: &zenpixels::PlaneView<'_>,
    cr_plane: &zenpixels::PlaneView<'_>,
    alpha_plane: Option<&zenpixels::PlaneView<'_>>,
    y_offset: usize,
    y_bytes: &mut [u8],
    u_bytes: &mut [u8],
    v_bytes: &mut [u8],
    alpha_out: Option<&mut [u8]>,
    luma_width: usize,
    chroma_width: usize,
) {
    debug_assert_eq!(y_offset % 2, 0);
    let w = y_plane.width() as usize;
    let h = y_plane.height() as usize;
    let uv_w = cb_plane.width() as usize;
    let uv_h = cb_plane.height() as usize;
    let uv_offset = y_offset / 2;

    for r in 0..h {
        let dst = (y_offset + r) * luma_width;
        y_bytes[dst..dst + w].copy_from_slice(y_plane.row(r as u32));
    }
    for r in 0..uv_h {
        let dst = (uv_offset + r) * chroma_width;
        u_bytes[dst..dst + uv_w].copy_from_slice(cb_plane.row(r as u32));
        v_bytes[dst..dst + uv_w].copy_from_slice(cr_plane.row(r as u32));
    }
    if let (Some(a_in), Some(a_dst)) = (alpha_plane, alpha_out) {
        for r in 0..h {
            let dst = (y_offset + r) * w;
            a_dst[dst..dst + w].copy_from_slice(a_in.row(r as u32));
        }
    }
}

/// Import a full-frame 4:2:0 YCbCr/YCbCrA [`zenpixels::PlanarView`] directly into
/// MB-aligned `(y_bytes, u_bytes, v_bytes)` plus an optional tight alpha plane.
#[allow(clippy::type_complexity)]
pub(crate) fn import_yuv420_planar_view(
    planes: &zenpixels::PlanarView<'_>,
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
) -> crate::encoder::EncodeResult<(Vec<u8>, Vec<u8>, Vec<u8>, Option<Vec<u8>>)> {
    let (y_plane, cb_plane, cr_plane, alpha_plane) = validate_yuv420_planar_view(planes)?;
    let w = planes.width();
    let h = planes.height();
    crate::encoder::validate_frame_dimensions(w, h, true)?;

    let ww = w as usize;
    let hh = h as usize;
    let mb_w = ww.div_ceil(16);
    let mb_h = hh.div_ceil(16);
    let luma_w = mb_w * 16;
    let chroma_w = mb_w * 8;
    let y_size = luma_w * mb_h * 16;
    let uv_size = chroma_w * mb_h * 8;

    let mut y_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, y_size)
        .map_err(crate::encoder::alloc_failed_error)?;
    let mut u_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
        .map_err(crate::encoder::alloc_failed_error)?;
    let mut v_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
        .map_err(crate::encoder::alloc_failed_error)?;
    let mut alpha_out = if alpha_plane.is_some() {
        Some(
            crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, ww * hh)
                .map_err(crate::encoder::alloc_failed_error)?,
        )
    } else {
        None
    };

    copy_planar_strip_into_mb_planes(
        &y_plane,
        &cb_plane,
        &cr_plane,
        alpha_plane.as_ref(),
        0,
        &mut y_bytes,
        &mut u_bytes,
        &mut v_bytes,
        alpha_out.as_deref_mut(),
        luma_w,
        chroma_w,
    );
    pad_yuv_mb_edges(&mut y_bytes, &mut u_bytes, &mut v_bytes, ww, hh);
    Ok((y_bytes, u_bytes, v_bytes, alpha_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_yuv_conversions() {
        let (y, u, v) = (203, 40, 42);

        assert_eq!(yuv_to_r(y, v), 80);
        assert_eq!(yuv_to_g(y, u, v), 255);
        assert_eq!(yuv_to_b(y, u), 40);
    }

    #[test]
    fn rgb_to_y_rows_matches_scalar_all_widths() {
        let mut seed = 0x9E37_79B9u32;
        for w in 0usize..=67 {
            let h = 3usize;
            let stride = w.div_ceil(16).max(1) * 16;
            let mut rgb = vec![0u8; w * h * 3];
            for b in &mut rgb {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (seed >> 24) as u8;
            }
            let mut actual = vec![0xAAu8; stride * h];
            let mut expected = vec![0xAAu8; stride * h];
            rgb_to_y_rows(&rgb, w, h, &mut actual, stride);
            rgb_to_y_rows_impl_scalar_t(ScalarToken, &rgb, w, h, &mut expected, stride);
            assert_eq!(actual, expected, "mismatch at width={w} stride={stride}");
        }
    }
}
