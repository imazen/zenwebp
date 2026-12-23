//! One-shot decode convenience functions.
//!
//! This module is the **flat / raw-buffer adapter layer** on top of the
//! `zenpixels`-native [`crate::decoder`] API:
//!
//! - [`crate::oneshot::decode`] returns the native [`zenpixels::PixelBuf`] (preserving `RGB8`/`RGBA8`
//!   and embedded `ICCP` color profiles).
//! - [`crate::oneshot::decode_yuv420`] returns [`crate::decoder::YuvPlanes`] (with zero-copy
//!   `as_planar_view()` / `into_planar_buf()`).
//! - `decode_rgba`, `decode_rgb`, `decode_bgra`, `decode_bgr`,
//!   `decode_rgba_premultiplied`, and `decode_bgra_premultiplied` adapt the
//!   corresponding `crate::decoder::*` [`zenpixels::PixelBuf`] to a flat
//!   `(Vec<u8>, u32, u32)` tuple with zero extra copies.
//! - `decode_argb`, `decode_argb_premultiplied`, `decode_rgb565`, and
//!   `decode_rgba4444` adapt `zenpixels` output into libwebp-compatible packed
//!   byte orders that have no direct `zenpixels::SampleLayout` counterpart.
//! - `decode_*_into` write straight into a caller-owned `&mut [u8]` with pixel
//!   stride for `webpx`-compatible drop-in migration.
//!
//! For color-managed decoding (preserving embedded ICC profiles and
//! [`ColorOrigin`](zenpixels::ColorOrigin)), use [`crate::decoder`] or
//! [`crate::DecodeRequest`].
//!
//! # Example
//!
//! ```rust,no_run
//! let webp_data: &[u8] = &[]; // your WebP data
//! let (pixels, width, height) = zenwebp::oneshot::decode_rgba(webp_data)?;
//! # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
//! ```

use alloc::vec::Vec;
use whereat::at;

use crate::decoder::vp8v2::OutputFormat;
use crate::decoder::{DecodeConfig, DecodeError, DecodeRequest, DecodeResult};

pub use crate::decoder::{decode, decode_yuv420};

/// Unwrap a tightly packed `U8` [`zenpixels::PixelBuf`] into `(Vec<u8>, width, height)`
/// zero-copy, discarding color-space metadata at the `oneshot` boundary.
#[track_caller]
fn pixel_buf_to_flat(buf: zenpixels::PixelBuf) -> DecodeResult<(Vec<u8>, u32, u32)> {
    let (w, h) = (buf.width(), buf.height());
    let pixels = buf
        .into_vec::<u8>()
        .map_err(crate::codec::color::decode_buffer_error)?;
    Ok((pixels, w, h))
}

/// Decode WebP data to RGBA pixels (flat `(Vec<u8>, width, height)`).
///
/// Discards embedded ICC color metadata; use [`crate::decoder::decode_rgba`]
/// to receive a color-tagged [`zenpixels::PixelBuf`].
#[track_caller]
pub fn decode_rgba(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_rgba(data)?)
}

/// Decode WebP data to RGB pixels (flat `(Vec<u8>, width, height)`, no alpha).
///
/// Discards embedded ICC color metadata; use [`crate::decoder::decode_rgb`]
/// to receive a color-tagged [`zenpixels::PixelBuf`].
#[track_caller]
pub fn decode_rgb(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_rgb(data)?)
}

/// Decode WebP data to BGRA pixels (flat `(Vec<u8>, width, height)`).
///
/// Discards embedded ICC color metadata; use [`crate::decoder::decode_bgra`]
/// to receive a color-tagged [`zenpixels::PixelBuf`].
#[track_caller]
pub fn decode_bgra(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_bgra(data)?)
}

/// Decode WebP data to BGR pixels (flat `(Vec<u8>, width, height)`, no alpha).
///
/// Discards embedded ICC color metadata; use [`crate::decoder::decode_bgr`]
/// to receive a color-tagged [`zenpixels::PixelBuf`].
#[track_caller]
pub fn decode_bgr(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_bgr(data)?)
}

/// Decode WebP data to premultiplied RGBA pixels (flat `(Vec<u8>, width, height)`).
///
/// `C' = floor(C * A / 255)`, byte-identical to libwebp's `MODE_rgbA`.
/// Discards embedded ICC color metadata; use
/// [`crate::decoder::decode_rgba_premultiplied`] to keep it.
#[track_caller]
pub fn decode_rgba_premultiplied(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_rgba_premultiplied(data)?)
}

/// Decode WebP data to premultiplied BGRA pixels (flat `(Vec<u8>, width, height)`).
///
/// `C' = floor(C * A / 255)`, byte-identical to libwebp's `MODE_bgrA`.
/// Discards embedded ICC color metadata; use
/// [`crate::decoder::decode_bgra_premultiplied`] to keep it.
#[track_caller]
pub fn decode_bgra_premultiplied(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pixel_buf_to_flat(crate::decoder::decode_bgra_premultiplied(data)?)
}

/// Decode WebP data to ARGB pixels (alpha, red, green, blue order).
///
/// Adapts [`crate::decoder::decode_rgba`] because `zenpixels::ChannelOrder`
/// does not define an ARGB ordering.
#[track_caller]
pub fn decode_argb(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    let (mut rgba, w, h) = decode_rgba(data)?;
    crate::packed_pixels::rgba_to_argb_inplace(&mut rgba)
        .map_err(|e| at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))?;
    Ok((rgba, w, h))
}

/// Decode WebP data to premultiplied ARGB pixels.
///
/// `C' = floor(C * A / 255)`, byte-identical to libwebp's `MODE_Argb`.
#[track_caller]
pub fn decode_argb_premultiplied(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    let (mut rgba, w, h) = decode_rgba_premultiplied(data)?;
    crate::packed_pixels::rgba_to_argb_inplace(&mut rgba)
        .map_err(|e| at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))?;
    Ok((rgba, w, h))
}

/// Pack decoded RGBA into a 2-byte-per-pixel libwebp-order format with `pack`.
fn pack_16bit(data: &[u8], pack: fn(&[u8; 4]) -> [u8; 2]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    let (rgba, w, h) = decode_rgba(data)?;
    let mut out = crate::decoder::alloc_util::alloc_zeroed(
        crate::decoder::alloc_util::AllocPreference::CodecDefault,
        true,
        (w as usize) * (h as usize) * 2,
    )
    .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
    for (dst, src) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(rgba.as_chunks::<4>().0)
    {
        *dst = pack(src);
    }
    Ok((out, w, h))
}

/// Decode WebP data to RGB565 pixels (2 bytes per pixel).
///
/// Byte-identical to libwebp's `MODE_RGB_565` (default
/// `WEBP_SWAP_16BIT_CSP=0`): channels are truncated to 5/6/5 bits (not
/// rounded) and stored high byte first — byte 0 is `RRRRRGGG`, byte 1 is
/// `GGGBBBBB` (i.e. the `R[15:11] G[10:5] B[4:0]` u16 in big-endian order).
#[track_caller]
pub fn decode_rgb565(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pack_16bit(data, |p| {
        [
            (p[0] & 0xf8) | (p[1] >> 5),
            ((p[1] << 3) & 0xe0) | (p[2] >> 3),
        ]
    })
}

/// Decode WebP data to RGBA4444 pixels (2 bytes per pixel, not premultiplied).
///
/// Byte-identical to libwebp's `MODE_RGBA_4444` (default
/// `WEBP_SWAP_16BIT_CSP=0`): channels are truncated to 4 bits (not rounded)
/// and stored high byte first — byte 0 is `RRRRGGGG`, byte 1 is `BBBBAAAA`
/// (i.e. the `R[15:12] G[11:8] B[7:4] A[3:0]` u16 in big-endian order).
#[track_caller]
pub fn decode_rgba4444(data: &[u8]) -> DecodeResult<(Vec<u8>, u32, u32)> {
    pack_16bit(data, |p| {
        [(p[0] & 0xf0) | (p[1] >> 4), (p[2] & 0xf0) | (p[3] >> 4)]
    })
}

/// Decode WebP data directly into a pre-allocated RGBA buffer.
///
/// Validates embedded ICC profile compatibility before writing (matching
/// [`decode_rgba`]). For color-managed decoding into a `zenpixels` view, use
/// [`crate::decoder::decode_into`].
#[track_caller]
pub fn decode_rgba_into(
    data: &[u8],
    output: &mut [u8],
    stride_pixels: u32,
) -> DecodeResult<(u32, u32)> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into_raw_pixels(
        output,
        stride_pixels,
        OutputFormat::Rgba,
    )
}

/// Decode WebP data directly into a pre-allocated RGB buffer.
///
/// Validates embedded ICC profile compatibility before writing (matching
/// [`decode_rgb`]). For color-managed decoding into a `zenpixels` view, use
/// [`crate::decoder::decode_into`].
#[track_caller]
pub fn decode_rgb_into(
    data: &[u8],
    output: &mut [u8],
    stride_pixels: u32,
) -> DecodeResult<(u32, u32)> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into_raw_pixels(
        output,
        stride_pixels,
        OutputFormat::Rgb,
    )
}

/// Decode WebP data directly into a pre-allocated BGRA buffer.
///
/// Also suitable for BGRX output — alpha bytes are set to 255 for opaque images.
#[track_caller]
pub fn decode_bgra_into(
    data: &[u8],
    output: &mut [u8],
    stride_pixels: u32,
) -> DecodeResult<(u32, u32)> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into_raw_pixels(
        output,
        stride_pixels,
        OutputFormat::Bgra,
    )
}

/// Decode WebP data directly into a pre-allocated BGR buffer.
#[track_caller]
pub fn decode_bgr_into(
    data: &[u8],
    output: &mut [u8],
    stride_pixels: u32,
) -> DecodeResult<(u32, u32)> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into_raw_pixels(
        output,
        stride_pixels,
        OutputFormat::Bgr,
    )
}

/// Decode WebP data directly into a pre-allocated ARGB buffer.
///
/// Also suitable for XRGB output — alpha bytes are set to 255 for opaque images.
#[track_caller]
pub fn decode_argb_into(
    data: &[u8],
    output: &mut [u8],
    stride_pixels: u32,
) -> DecodeResult<(u32, u32)> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into_raw_pixels(
        output,
        stride_pixels,
        OutputFormat::Argb,
    )
}
