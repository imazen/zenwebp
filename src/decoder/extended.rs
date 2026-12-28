use alloc::vec::Vec;

use archmage::prelude::*;
#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use super::alpha_blending::do_alpha_blending;
use super::api::DecodeError;
use super::lossless::LosslessDecoder;
use crate::slice_reader::SliceReader;

#[derive(Debug, Clone)]
pub(crate) struct WebPExtendedInfo {
    pub(crate) alpha: bool,

    pub(crate) canvas_width: u32,
    pub(crate) canvas_height: u32,

    #[allow(unused)]
    pub(crate) icc_profile: bool,
    pub(crate) exif_metadata: bool,
    pub(crate) xmp_metadata: bool,
    pub(crate) animation: bool,

    pub(crate) background_color: Option<[u8; 4]>,
    pub(crate) background_color_hint: [u8; 4],
}

/// Rectangle and disposal state of the previously composited animation frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrevFrame {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The previous frame asked to be disposed to the background.
    pub(crate) dispose_to_background: bool,
    /// The previous frame was composited as a keyframe.
    pub(crate) was_keyframe: bool,
}

/// Composites a frame onto a canvas, mirroring libwebp's `WebPAnimDecoderGetNext`
/// (`src/demux/anim_decode.c`) so animated output is byte-identical to libwebp.
///
/// The model, in libwebp's terms:
/// 1. A frame is a *keyframe* when it is the first frame, when it is full-canvas
///    and either declares no alpha or does not blend, or when the previous frame
///    was disposed to the background and was itself full-canvas or a keyframe.
///    A keyframe starts from a canvas filled with `clear_color`.
/// 2. Otherwise the canvas is the previous canvas with the previous frame's
///    rectangle filled with `clear_color` if that frame was disposed.
/// 3. The frame's pixels are written raw. When blending (and not a keyframe),
///    pixels with alpha < 255 are then blended against the pre-frame canvas —
///    except inside a disposed previous rectangle, where libwebp treats the
///    blend against transparent as a no-op and keeps the raw pixel.
///
/// `clear_color` is transparent black unless the caller overrode the background
/// (libwebp always uses transparent). With an opaque/colored override, the
/// "blend against cleared pixel is a no-op" shortcut no longer holds, so those
/// pixels are blended against the clear color instead.
///
/// `frame` is RGB (`frame_bpp == 3`, implicitly opaque) or RGBA (`4`).
/// `frame_declares_alpha` is the container/bitstream alpha flag libwebp's demuxer
/// reports (ALPH chunk for VP8, the header bit for VP8L), used only for the
/// keyframe decision. Returns whether the frame was a keyframe.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_frame(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    clear_color: [u8; 4],
    frame: &[u8],
    frame_bpp: usize,
    frame_offset_x: u32,
    frame_offset_y: u32,
    frame_width: u32,
    frame_height: u32,
    frame_declares_alpha: bool,
    frame_use_alpha_blending: bool,
    prev: Option<PrevFrame>,
) -> Result<bool, whereat::At<DecodeError>> {
    // Validate canvas size with checked arithmetic
    let canvas_stride = (canvas_width as usize)
        .checked_mul(4)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    let expected_canvas_size = canvas_stride
        .checked_mul(canvas_height as usize)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    if canvas.len() < expected_canvas_size
        || frame_offset_x.saturating_add(frame_width) > canvas_width
        || frame_offset_y.saturating_add(frame_height) > canvas_height
    {
        return Err(at!(DecodeError::ImageTooLarge));
    }
    let frame_stride = (frame_width as usize) * frame_bpp;
    if (frame_bpp != 3 && frame_bpp != 4) || frame.len() < frame_stride * frame_height as usize {
        return Err(at!(DecodeError::ImageTooLarge));
    }

    let is_full = |w: u32, h: u32| w == canvas_width && h == canvas_height;
    let is_keyframe = match prev {
        None => true,
        Some(p) => {
            ((!frame_declares_alpha || !frame_use_alpha_blending)
                && is_full(frame_width, frame_height))
                || (p.dispose_to_background && (is_full(p.width, p.height) || p.was_keyframe))
        }
    };

    if is_keyframe {
        canvas[..expected_canvas_size]
            .as_chunks_mut::<4>()
            .0
            .fill(clear_color);
    } else if let Some(p) = prev
        && p.dispose_to_background
    {
        for y in p.y..p.y + p.height {
            let row = y as usize * canvas_stride + p.x as usize * 4;
            canvas[row..row + p.width as usize * 4]
                .as_chunks_mut::<4>()
                .0
                .fill(clear_color);
        }
    }

    let clear_is_transparent = clear_color == [0, 0, 0, 0];
    // Region whose pre-frame pixels are known to be `clear_color`.
    let cleared = |x: u32, y: u32| -> bool {
        if is_keyframe {
            return true;
        }
        match prev {
            Some(p) if p.dispose_to_background => {
                x >= p.x && x < p.x + p.width && y >= p.y && y < p.y + p.height
            }
            _ => false,
        }
    };

    for fy in 0..frame_height {
        let cy = frame_offset_y + fy;
        let src_row = &frame[fy as usize * frame_stride..][..frame_stride];
        let dst_row = &mut canvas[cy as usize * canvas_stride + frame_offset_x as usize * 4..]
            [..frame_width as usize * 4];
        for (fx, dst) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let s = &src_row[fx * frame_bpp..];
            let src = [s[0], s[1], s[2], if frame_bpp == 4 { s[3] } else { 255 }];
            *dst = if !frame_use_alpha_blending || src[3] == 255 {
                src
            } else if cleared(frame_offset_x + fx as u32, cy) {
                if clear_is_transparent {
                    src
                } else {
                    do_alpha_blending(src, clear_color)
                }
            } else {
                do_alpha_blending(src, *dst)
            };
        }
    }

    Ok(is_keyframe)
}

pub(crate) fn get_alpha_predictor(
    x: usize,
    y: usize,
    width: usize,
    filtering_method: FilteringMethod,
    image_slice: &[u8],
) -> u8 {
    match filtering_method {
        FilteringMethod::None => 0,
        FilteringMethod::Horizontal => {
            if x == 0 && y == 0 {
                0
            } else if x == 0 {
                let index = (y - 1) * width + x;
                image_slice[index * 4 + 3]
            } else {
                let index = y * width + x - 1;
                image_slice[index * 4 + 3]
            }
        }
        FilteringMethod::Vertical => {
            if x == 0 && y == 0 {
                0
            } else if y == 0 {
                let index = y * width + x - 1;
                image_slice[index * 4 + 3]
            } else {
                let index = (y - 1) * width + x;
                image_slice[index * 4 + 3]
            }
        }
        FilteringMethod::Gradient => {
            let (left, top, top_left) = match (x, y) {
                (0, 0) => (0, 0, 0),
                (0, y) => {
                    let above_index = (y - 1) * width + x;
                    let val = image_slice[above_index * 4 + 3];
                    (val, val, val)
                }
                (x, 0) => {
                    let before_index = y * width + x - 1;
                    let val = image_slice[before_index * 4 + 3];
                    (val, val, val)
                }
                (x, y) => {
                    let left_index = y * width + x - 1;
                    let left = image_slice[left_index * 4 + 3];
                    let top_index = (y - 1) * width + x;
                    let top = image_slice[top_index * 4 + 3];
                    let top_left_index = (y - 1) * width + x - 1;
                    let top_left = image_slice[top_left_index * 4 + 3];

                    (left, top, top_left)
                }
            };

            let combination = i16::from(left) + i16::from(top) - i16::from(top_left);
            i16::clamp(combination, 0, 255).try_into().unwrap()
        }
    }
}

/// Same as [`get_alpha_predictor`] but reads from a standalone alpha plane
/// (one byte per pixel) instead of an RGBA interleaved buffer.
#[allow(dead_code)]
pub(crate) fn get_alpha_predictor_from_alpha(
    x: usize,
    y: usize,
    width: usize,
    filtering_method: FilteringMethod,
    alpha_plane: &[u8],
) -> u8 {
    match filtering_method {
        FilteringMethod::None => 0,
        FilteringMethod::Horizontal => {
            if x == 0 && y == 0 {
                0
            } else if x == 0 {
                alpha_plane[(y - 1) * width + x]
            } else {
                alpha_plane[y * width + x - 1]
            }
        }
        FilteringMethod::Vertical => {
            if x == 0 && y == 0 {
                0
            } else if y == 0 {
                alpha_plane[y * width + x - 1]
            } else {
                alpha_plane[(y - 1) * width + x]
            }
        }
        FilteringMethod::Gradient => {
            let (left, top, top_left) = match (x, y) {
                (0, 0) => (0, 0, 0),
                (0, y) => {
                    let val = alpha_plane[(y - 1) * width + x];
                    (val, val, val)
                }
                (x, 0) => {
                    let val = alpha_plane[y * width + x - 1];
                    (val, val, val)
                }
                (x, y) => {
                    let left = alpha_plane[y * width + x - 1];
                    let top = alpha_plane[(y - 1) * width + x];
                    let top_left = alpha_plane[(y - 1) * width + x - 1];
                    (left, top, top_left)
                }
            };

            let combination = i16::from(left) + i16::from(top) - i16::from(top_left);
            i16::clamp(combination, 0, 255).try_into().unwrap()
        }
    }
}

/// Unfilter `alpha_chunk.data` in-place (width × height bytes).
pub(crate) fn unfilter_alpha_chunk_inplace(
    alpha_chunk: &mut AlphaChunk,
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    let data = &mut alpha_chunk.data[..width * height];
    match alpha_chunk.filtering_method {
        FilteringMethod::None => {}
        FilteringMethod::Horizontal => {
            for x in 1..width {
                data[x] = data[x].wrapping_add(data[x - 1]);
            }
            for y in 1..height {
                let row = y * width;
                data[row] = data[row].wrapping_add(data[row - width]);
                for x in 1..width {
                    data[row + x] = data[row + x].wrapping_add(data[row + x - 1]);
                }
            }
        }
        FilteringMethod::Vertical => {
            for x in 1..width {
                data[x] = data[x].wrapping_add(data[x - 1]);
            }
            for y in 1..height {
                let (prev, curr) = data[(y - 1) * width..(y + 1) * width].split_at_mut(width);
                for (c, &p) in curr.iter_mut().zip(prev.iter()) {
                    *c = c.wrapping_add(p);
                }
            }
        }
        FilteringMethod::Gradient => {
            for x in 1..width {
                data[x] = data[x].wrapping_add(data[x - 1]);
            }
            for y in 1..height {
                let (prev, curr) = data[(y - 1) * width..(y + 1) * width].split_at_mut(width);
                curr[0] = curr[0].wrapping_add(prev[0]);
                for x in 1..width {
                    let left = i16::from(curr[x - 1]);
                    let top = i16::from(prev[x]);
                    let top_left = i16::from(prev[x - 1]);
                    let pred = (left + top - top_left).clamp(0, 255) as u8;
                    curr[x] = curr[x].wrapping_add(pred);
                }
            }
        }
    }
}

/// Unfilter `alpha_chunk.data` in-place and scatter into the alpha byte of a
/// strided 4-bpp output buffer (`alpha_offset` is 3 for RGBA/BGRA, 0 for ARGB).
///
/// Uses cached SIMD read-modify-write (no non-temporal `MASKMOVDQU`) across
/// AVX2 (`v3`), SSE2 (`v1`), NEON, WASM128, and scalar.
pub(crate) fn apply_alpha_to_strided_output(
    alpha_chunk: &mut AlphaChunk,
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    debug_assert!(alpha_offset == 0 || alpha_offset == 3);
    unfilter_alpha_chunk_inplace(alpha_chunk, width, height);
    let data = &alpha_chunk.data[..width * height];
    attuned!(
        dispatch_alpha_rows_impl(data, width, height, output, dst_stride, alpha_offset),
        [_v4(cfg(avx512)), _v3, _v1, _neon, _wasm128, _scalar]
    );
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
fn dispatch_alpha_rows_impl_v4_t(
    _token: X64V4Token,
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    use archmage::intrinsics::x86_64 as simd_mem;
    use core::arch::x86_64::*;

    let shift_hi = alpha_offset == 3;
    // Byte mask selecting byte 3 (RGBA/BGRA) or byte 0 (ARGB) in every 4-byte pixel across 16 pixels.
    let byte_mask: u64 = if shift_hi {
        0x8888_8888_8888_8888
    } else {
        0x1111_1111_1111_1111
    };
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        let (src_chunks, src_rem) = src_row.as_chunks::<16>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<64>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let mut a_vec = _mm512_cvtepu8_epi32(simd_mem::_mm_loadu_si128(sc));
            if shift_hi {
                a_vec = _mm512_slli_epi32::<24>(a_vec);
            }
            let d = simd_mem::_mm512_loadu_si512(&*dc);
            let out = _mm512_mask_mov_epi8(d, byte_mask, a_vec);
            simd_mem::_mm512_storeu_si512(dc, out);
        }
        for (px, &a) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

#[attune(_v3_t, import_intrinsics)]
fn dispatch_alpha_rows_impl(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    let shift_hi = alpha_offset == 3;
    let mask = if shift_hi {
        _mm256_set1_epi32(0xFF00_0000_u32 as i32)
    } else {
        _mm256_set1_epi32(0x0000_00FF_u32 as i32)
    };
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        let (src_chunks, src_rem) = src_row.as_chunks::<8>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<32>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let a_bytes = i64::from_le_bytes(*sc);
            let mut a_vec = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(a_bytes));
            if shift_hi {
                a_vec = _mm256_slli_epi32::<24>(a_vec);
            }
            let d = _mm256_loadu_si256(dc);
            let out = _mm256_or_si256(_mm256_andnot_si256(mask, d), a_vec);
            _mm256_storeu_si256(dc, out);
        }
        for (px, &a) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

#[attune(_v1_t, import_intrinsics)]
fn dispatch_alpha_rows_impl(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    let shift_hi = alpha_offset == 3;
    let zero = _mm_setzero_si128();
    let mask = if shift_hi {
        _mm_set1_epi32(0xFF00_0000_u32 as i32)
    } else {
        _mm_set1_epi32(0x0000_00FF_u32 as i32)
    };
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        let (src_chunks, src_rem) = src_row.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<16>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let a_i32 = i32::from_le_bytes(*sc);
            let a0 = _mm_cvtsi32_si128(a_i32);
            let a1 = _mm_unpacklo_epi8(a0, zero);
            let mut a_vec = _mm_unpacklo_epi16(a1, zero);
            if shift_hi {
                a_vec = _mm_slli_epi32::<24>(a_vec);
            }
            let d = _mm_loadu_si128(dc);
            let out = _mm_or_si128(_mm_andnot_si128(mask, d), a_vec);
            _mm_storeu_si128(dc, out);
        }
        for (px, &a) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

#[attune(_neon_t, import_intrinsics)]
fn dispatch_alpha_rows_impl(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        let (src_chunks, src_rem) = src_row.as_chunks::<16>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<64>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let a = vld1q_u8(sc);
            let mut px = vld4q_u8(dc);
            if alpha_offset == 3 {
                px.3 = a;
            } else {
                px.0 = a;
            }
            vst4q_u8(dc, px);
        }
        for (px, &a) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

#[attune(_wasm128_t, import_intrinsics)]
fn dispatch_alpha_rows_impl(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    let shift_hi = alpha_offset == 3;
    let mask = if shift_hi {
        u32x4_splat(0xFF00_0000)
    } else {
        u32x4_splat(0x0000_00FF)
    };
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        let (src_chunks, src_rem) = src_row.as_chunks::<4>();
        let (dst_chunks, dst_rem) = dst_row.as_chunks_mut::<16>();
        for (dc, sc) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            let mut a_vec = u32x4(
                u32::from(sc[0]),
                u32::from(sc[1]),
                u32::from(sc[2]),
                u32::from(sc[3]),
            );
            if shift_hi {
                a_vec = u32x4_shl(a_vec, 24);
            }
            let d = v128_load(dc);
            let out = v128_or(v128_andnot(d, mask), a_vec);
            v128_store(dc, out);
        }
        for (px, &a) in dst_rem
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_rem.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

#[attune(_scalar_t)]
fn dispatch_alpha_rows_impl(
    data: &[u8],
    width: usize,
    height: usize,
    output: &mut [u8],
    dst_stride: usize,
    alpha_offset: usize,
) {
    for y in 0..height {
        let src_row = &data[y * width..(y + 1) * width];
        let dst_row = &mut output[y * dst_stride..y * dst_stride + width * 4];
        for (px, &a) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.iter())
        {
            px[alpha_offset] = a;
        }
    }
}

pub(crate) fn read_extended_header(
    reader: &mut SliceReader,
) -> Result<WebPExtendedInfo, whereat::At<DecodeError>> {
    let chunk_flags = reader.read_u8().map_err(|error| at!(error))?;

    let icc_profile = chunk_flags & 0b00100000 != 0;
    let alpha = chunk_flags & 0b00010000 != 0;
    let exif_metadata = chunk_flags & 0b00001000 != 0;
    let xmp_metadata = chunk_flags & 0b00000100 != 0;
    let animation = chunk_flags & 0b00000010 != 0;

    // reserved bytes are ignored
    let _reserved_bytes = read_3_bytes(reader).map_err(|error| at!(error))?;

    let canvas_width = read_3_bytes(reader).map_err(|error| at!(error))? + 1;
    let canvas_height = read_3_bytes(reader).map_err(|error| at!(error))? + 1;

    //product of canvas dimensions cannot be larger than u32 max
    if u32::checked_mul(canvas_width, canvas_height).is_none() {
        return Err(at!(DecodeError::ImageTooLarge));
    }

    let info = WebPExtendedInfo {
        icc_profile,
        alpha,
        exif_metadata,
        xmp_metadata,
        animation,
        canvas_width,
        canvas_height,
        background_color_hint: [0; 4],
        background_color: None,
    };

    Ok(info)
}

pub(crate) fn read_3_bytes(reader: &mut SliceReader) -> Result<u32, DecodeError> {
    let mut buffer: [u8; 3] = [0; 3];
    reader.read_exact(&mut buffer)?;
    let value: u32 =
        (u32::from(buffer[2]) << 16) | (u32::from(buffer[1]) << 8) | u32::from(buffer[0]);
    Ok(value)
}

#[derive(Debug)]
pub(crate) struct AlphaChunk {
    _preprocessing: bool,
    pub(crate) filtering_method: FilteringMethod,
    pub(crate) data: Vec<u8>,
}

#[derive(Debug, Copy, Clone)]
pub(crate) enum FilteringMethod {
    None,
    Horizontal,
    Vertical,
    Gradient,
}

pub(crate) fn read_alpha_chunk(
    data: &[u8],
    width: u16,
    height: u16,
    limits: &super::limits::Limits,
) -> Result<AlphaChunk, whereat::At<DecodeError>> {
    read_alpha_chunk_with_stop(data, width, height, limits, None)
}

pub(crate) fn read_alpha_chunk_with_stop(
    data: &[u8],
    width: u16,
    height: u16,
    limits: &super::limits::Limits,
    stop: Option<&dyn enough::Stop>,
) -> Result<AlphaChunk, whereat::At<DecodeError>> {
    if let Some(stop) = stop {
        stop.check().map_err(|e| at!(DecodeError::from(e)))?;
    }
    if data.is_empty() {
        return Err(at!(DecodeError::BitStreamError));
    }
    let info_byte = data[0];

    let preprocessing = (info_byte & 0b00110000) >> 4;
    let filtering = (info_byte & 0b00001100) >> 2;
    let compression = info_byte & 0b00000011;

    let preprocessing = match preprocessing {
        0 => false,
        1 => true,
        _ => return Err(at!(DecodeError::InvalidAlphaPreprocessing)),
    };

    let filtering_method = match filtering {
        0 => FilteringMethod::None,
        1 => FilteringMethod::Horizontal,
        2 => FilteringMethod::Vertical,
        3 => FilteringMethod::Gradient,
        _ => unreachable!(),
    };

    let lossless_compression = match compression {
        0 => false,
        1 => true,
        _ => return Err(at!(DecodeError::InvalidCompressionMethod)),
    };

    let alpha_data = &data[1..];
    let decoded_data = if lossless_compression {
        let green_size = usize::from(width) * usize::from(height);
        limits.check_memory(green_size).at()?;

        let mut decoder = LosslessDecoder::new(alpha_data);
        decoder.set_stop(stop);
        decoder.set_limits(Some(limits));

        // Decode VP8L directly into the 1-byte-per-pixel green (alpha) plane,
        // avoiding a 4× full-frame RGBA intermediate allocation.
        let mut green =
            crate::decoder::alloc_util::alloc_zeroed(limits.alloc_pref, true, green_size)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        decoder
            .decode_frame_into(
                u32::from(width),
                u32::from(height),
                true,
                &mut green,
                usize::from(width),
                super::lossless::emit_alpha_green_rows,
            )
            .at_named("decode compressed ALPH payload")?;
        green
    } else {
        let required = usize::from(width) * usize::from(height);
        limits.check_memory(required).at()?;
        if alpha_data.len() < required {
            return Err(at!(DecodeError::BitStreamError));
        }
        let mut buf = crate::decoder::alloc_util::alloc_zeroed(limits.alloc_pref, true, required)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        buf.copy_from_slice(&alpha_data[..required]);
        buf
    };

    let chunk = AlphaChunk {
        _preprocessing: preprocessing,
        filtering_method,
        data: decoded_data,
    };

    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    // `vec!` is not in the `no_std` prelude; the glob above re-imports `Vec`
    // (a type) but not the macro, so bring it in explicitly for the test bodies.
    use alloc::vec;

    /// Before the fix, clearing the canvas for a non-alpha frame used 3-byte
    /// stride on the always-RGBA canvas, corrupting pixel alignment.
    #[test]
    fn dispose_clear_fullsize_rgb_frame() {
        let w = 4u32;
        let h = 4u32;
        // Canvas pre-filled with a recognizable pattern (0xAA in every byte).
        let mut canvas = vec![0xAA_u8; (w * h * 4) as usize];

        // RGB frame (no alpha) — white pixels.
        let frame = vec![0xFF_u8; (w * h * 3) as usize];

        // Dispose previous full-size frame to transparent black, then composite
        // the RGB frame.  `frame_use_alpha_blending = true` prevents the
        // fast-path early return so the clear code actually runs.
        composite_frame(
            &mut canvas,
            w,
            h,
            [0, 0, 0, 0],
            &frame,
            3,
            0,
            0,
            w,
            h,
            false, // frame_declares_alpha
            true,  // frame_use_alpha_blending
            Some(PrevFrame {
                x: 0,
                y: 0,
                width: w,
                height: h,
                dispose_to_background: true,
                was_keyframe: false,
            }),
        )
        .unwrap();

        // After clear + RGB→RGBA composite, every pixel should be opaque white.
        for (i, pixel) in canvas.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                *pixel,
                [0xFF, 0xFF, 0xFF, 0xFF],
                "pixel {i} corrupted: {pixel:?}"
            );
        }
    }

    /// Same bug for sub-frame clear: 3-byte stride wrote to wrong canvas offsets.
    #[test]
    fn dispose_clear_subframe_rgb_frame() {
        let canvas_w = 8u32;
        let canvas_h = 8u32;
        let mut canvas = vec![0xAA_u8; (canvas_w * canvas_h * 4) as usize];

        // Previous frame occupied (2,2)-(6,6) — a 4×4 sub-frame.
        let prev_x = 2u32;
        let prev_y = 2u32;
        let prev_w = 4u32;
        let prev_h = 4u32;

        // New frame: 4×4 RGB at (0,0).
        let frame_w = 4u32;
        let frame_h = 4u32;
        let frame = vec![0xFF_u8; (frame_w * frame_h * 3) as usize];

        composite_frame(
            &mut canvas,
            canvas_w,
            canvas_h,
            [0, 0, 0, 0],
            &frame,
            3,
            0,
            0,
            frame_w,
            frame_h,
            false,
            true,
            Some(PrevFrame {
                x: prev_x,
                y: prev_y,
                width: prev_w,
                height: prev_h,
                dispose_to_background: true,
                was_keyframe: false,
            }),
        )
        .unwrap();

        let stride = canvas_w as usize * 4;

        // The previous-frame rectangle (2,2)-(6,6) should be cleared to [0,0,0,0].
        for y in prev_y as usize..(prev_y + prev_h) as usize {
            for x in prev_x as usize..(prev_x + prev_w) as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                // Pixels inside new frame (0..4, 0..4) get overwritten by composite,
                // so only check the region that is cleared but NOT overwritten.
                if x >= frame_w as usize || y >= frame_h as usize {
                    assert_eq!(
                        pixel,
                        [0, 0, 0, 0],
                        "prev-frame pixel ({x},{y}) not cleared: {pixel:?}"
                    );
                }
            }
        }

        // New frame region (0,0)-(4,4) should be opaque white from RGB→RGBA.
        for y in 0..frame_h as usize {
            for x in 0..frame_w as usize {
                let idx = y * stride + x * 4;
                let pixel = &canvas[idx..idx + 4];
                assert_eq!(
                    pixel,
                    [0xFF, 0xFF, 0xFF, 0xFF],
                    "new-frame pixel ({x},{y}) wrong: {pixel:?}"
                );
            }
        }

        // Pixels outside both rectangles should be untouched (0xAA).
        let pixel = &canvas[7 * 4..7 * 4 + 4]; // (7,0) — outside both
        assert_eq!(pixel, [0xAA, 0xAA, 0xAA, 0xAA], "untouched pixel modified");
    }

    #[test]
    fn apply_alpha_simd_matches_scalar_all_widths_and_offsets() {
        for &alpha_offset in &[0usize, 3usize] {
            for w in 0..=67usize {
                let h = 3usize;
                let stride = w * 4 + 12;
                let alpha_src: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
                let base_out: Vec<u8> = (0..stride * h)
                    .map(|i| ((i * 53 + 7) & 0xff) as u8)
                    .collect();

                let mut expected = base_out.clone();
                dispatch_alpha_rows_impl_scalar_t(
                    ScalarToken,
                    &alpha_src,
                    w,
                    h,
                    &mut expected,
                    stride,
                    alpha_offset,
                );

                let mut chunk = AlphaChunk {
                    _preprocessing: false,
                    data: alpha_src.clone(),
                    filtering_method: FilteringMethod::None,
                };
                let mut got = base_out.clone();
                apply_alpha_to_strided_output(&mut chunk, w, h, &mut got, stride, alpha_offset);
                assert_eq!(
                    got, expected,
                    "mismatch for w={w} alpha_offset={alpha_offset}"
                );
            }
        }
    }
}
