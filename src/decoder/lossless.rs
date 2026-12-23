//! Decoding of lossless WebP images
//!
//! [Lossless spec](https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification)

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem;

use whereat::{At, ResultAtExt, at};

use super::api::DecodeError;
use super::huffman::{HuffmanTree, PrimaryTable, read_table_bits};
use super::internal_error::InternalDecodeError;
use super::limits::Limits;
use super::lossless_transform::{
    ColorIndexTable, NUM_STRIP_ROWS, TransformType, apply_color_indexing_strip,
    apply_color_transform_strip, apply_predictor_transform_strip, apply_subtract_green_strip,
};

const CODE_LENGTH_CODES: usize = 19;
const CODE_LENGTH_CODE_ORDER: [usize; CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

#[rustfmt::skip]
const DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),  (1, 0),  (1, 1),  (-1, 1), (0, 2),  (2, 0),  (1, 2),  (-1, 2),
    (2, 1),  (-2, 1), (2, 2),  (-2, 2), (0, 3),  (3, 0),  (1, 3),  (-1, 3),
    (3, 1),  (-3, 1), (2, 3),  (-2, 3), (3, 2),  (-3, 2), (0, 4),  (4, 0),
    (1, 4),  (-1, 4), (4, 1),  (-4, 1), (3, 3),  (-3, 3), (2, 4),  (-2, 4),
    (4, 2),  (-4, 2), (0, 5),  (3, 4),  (-3, 4), (4, 3),  (-4, 3), (5, 0),
    (1, 5),  (-1, 5), (5, 1),  (-5, 1), (2, 5),  (-2, 5), (5, 2),  (-5, 2),
    (4, 4),  (-4, 4), (3, 5),  (-3, 5), (5, 3),  (-5, 3), (0, 6),  (6, 0),
    (1, 6),  (-1, 6), (6, 1),  (-6, 1), (2, 6),  (-2, 6), (6, 2),  (-6, 2),
    (4, 5),  (-4, 5), (5, 4),  (-5, 4), (3, 6),  (-3, 6), (6, 3),  (-6, 3),
    (0, 7),  (7, 0),  (1, 7),  (-1, 7), (5, 5),  (-5, 5), (7, 1),  (-7, 1),
    (4, 6),  (-4, 6), (6, 4),  (-6, 4), (2, 7),  (-2, 7), (7, 2),  (-7, 2),
    (3, 7),  (-3, 7), (7, 3),  (-7, 3), (5, 6),  (-5, 6), (6, 5),  (-6, 5),
    (8, 0),  (4, 7),  (-4, 7), (7, 4),  (-7, 4), (8, 1),  (8, 2),  (6, 6),
    (-6, 6), (8, 3),  (5, 7),  (-5, 7), (7, 5),  (-7, 5), (8, 4),  (6, 7),
    (-6, 7), (7, 6),  (-7, 6), (8, 5),  (7, 7),  (-7, 7), (8, 6),  (8, 7)
];

const GREEN: usize = 0;
const RED: usize = 1;
const BLUE: usize = 2;
const ALPHA: usize = 3;
const DIST: usize = 4;

const HUFFMAN_CODES_PER_META_CODE: usize = 5;

type HuffmanCodeGroup = [HuffmanTree; HUFFMAN_CODES_PER_META_CODE];

const ALPHABET_SIZE: [u16; HUFFMAN_CODES_PER_META_CODE] = [256 + 24, 256, 256, 256, 40];

/// Row-emission function signature for direct strip-based VP8L output.
///
/// Using a function pointer per output format lets linkers dead-code-eliminate
/// unused `garb` color-conversion kernels on Wasm and minimal binaries.
pub(crate) type EmitRowsFn =
    fn(src: &[u32], width: usize, num_rows: usize, dst: &mut [u8], dst_stride: usize);

#[cfg(target_endian = "little")]
pub(crate) fn emit_rgb_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if width == 0 || num_rows == 0 {
        return;
    }
    let res = crate::packed_pixels::bgra_to_rgb_strided(
        bytemuck::cast_slice(src),
        dst,
        width,
        num_rows,
        width * 4,
        dst_stride,
    );
    debug_assert!(res.is_ok(), "emit_rgb_rows contract violated: {res:?}");
}

#[cfg(target_endian = "big")]
pub(crate) fn emit_rgb_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..];
        for (i, &px) in s_row.iter().enumerate() {
            d_row[i * 3] = (px >> 16) as u8;
            d_row[i * 3 + 1] = (px >> 8) as u8;
            d_row[i * 3 + 2] = px as u8;
        }
    }
}

#[cfg(target_endian = "little")]
pub(crate) fn emit_rgba_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if width == 0 || num_rows == 0 {
        return;
    }
    let res = crate::packed_pixels::bgra_to_rgba_strided(
        bytemuck::cast_slice(src),
        dst,
        width,
        num_rows,
        width * 4,
        dst_stride,
    );
    debug_assert!(res.is_ok(), "emit_rgba_rows contract violated: {res:?}");
}

#[cfg(target_endian = "big")]
pub(crate) fn emit_rgba_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..];
        for (i, &px) in s_row.iter().enumerate() {
            d_row[i * 4] = (px >> 16) as u8;
            d_row[i * 4 + 1] = (px >> 8) as u8;
            d_row[i * 4 + 2] = px as u8;
            d_row[i * 4 + 3] = (px >> 24) as u8;
        }
    }
}

#[cfg(target_endian = "little")]
pub(crate) fn emit_bgra_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if width == 0 || num_rows == 0 {
        return;
    }
    let src_bytes: &[u8] = bytemuck::cast_slice(src);
    let src_stride = width * 4;
    if dst_stride == src_stride {
        dst[..src_bytes.len()].copy_from_slice(src_bytes);
    } else {
        for r in 0..num_rows {
            dst[r * dst_stride..][..src_stride]
                .copy_from_slice(&src_bytes[r * src_stride..][..src_stride]);
        }
    }
}

#[cfg(target_endian = "big")]
pub(crate) fn emit_bgra_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..];
        for (i, &px) in s_row.iter().enumerate() {
            d_row[i * 4] = px as u8;
            d_row[i * 4 + 1] = (px >> 8) as u8;
            d_row[i * 4 + 2] = (px >> 16) as u8;
            d_row[i * 4 + 3] = (px >> 24) as u8;
        }
    }
}

#[cfg(target_endian = "little")]
pub(crate) fn emit_bgr_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if width == 0 || num_rows == 0 {
        return;
    }
    let res = crate::packed_pixels::bgra_to_bgr_strided(
        bytemuck::cast_slice(src),
        dst,
        width,
        num_rows,
        width * 4,
        dst_stride,
    );
    debug_assert!(res.is_ok(), "emit_bgr_rows contract violated: {res:?}");
}

#[cfg(target_endian = "big")]
pub(crate) fn emit_bgr_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..];
        for (i, &px) in s_row.iter().enumerate() {
            d_row[i * 3] = px as u8;
            d_row[i * 3 + 1] = (px >> 8) as u8;
            d_row[i * 3 + 2] = (px >> 16) as u8;
        }
    }
}

#[cfg(target_endian = "little")]
pub(crate) fn emit_argb_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    if width == 0 || num_rows == 0 {
        return;
    }
    let res = crate::packed_pixels::bgra_to_argb_strided(
        bytemuck::cast_slice(src),
        dst,
        width,
        num_rows,
        width * 4,
        dst_stride,
    );
    debug_assert!(res.is_ok(), "emit_argb_rows contract violated: {res:?}");
}

#[cfg(target_endian = "big")]
pub(crate) fn emit_argb_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..];
        for (i, &px) in s_row.iter().enumerate() {
            d_row[i * 4] = (px >> 24) as u8;
            d_row[i * 4 + 1] = (px >> 16) as u8;
            d_row[i * 4 + 2] = (px >> 8) as u8;
            d_row[i * 4 + 3] = px as u8;
        }
    }
}

pub(crate) fn emit_alpha_green_rows(
    src: &[u32],
    width: usize,
    num_rows: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..num_rows {
        let s_row = &src[r * width..(r + 1) * width];
        let d_row = &mut dst[r * dst_stride..][..width];
        for (&px, out_b) in s_row.iter().zip(d_row.iter_mut()) {
            *out_b = (px >> 8) as u8;
        }
    }
}

/// Lift a hot-path `InternalDecodeError` into a traced error at THIS call site (#60).
#[inline]
#[track_caller]
fn traced<T>(r: Result<T, InternalDecodeError>) -> Result<T, At<InternalDecodeError>> {
    match r {
        Ok(v) => Ok(v),
        Err(e) => Err(at!(e).at_skipped_frames()),
    }
}

#[inline]
pub(crate) fn subsample_size(size: u16, bits: u8) -> u16 {
    ((u32::from(size) + (1u32 << bits) - 1) >> bits)
        .try_into()
        .unwrap()
}

const NUM_TRANSFORM_TYPES: usize = 4;

/// Decodes lossless WebP images (VP8L).
pub(crate) struct LosslessDecoder<'a> {
    bit_reader: BitReader<'a>,
    #[cfg(feature = "__mode_debug")]
    tf_dump: Vec<TransformDump>,
    #[cfg(feature = "__mode_debug")]
    main_dump: MainImageDump,
    transforms: [Option<TransformType>; NUM_TRANSFORM_TYPES],
    transform_order: Vec<u8>,
    width: u16,
    height: u16,
    stop: Option<&'a dyn enough::Stop>,
    report: Option<&'a dyn how_far::Report>,
    limits: Option<&'a Limits>,
}

impl<'a> LosslessDecoder<'a> {
    /// Create a new decoder.
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            bit_reader: BitReader::new(data),
            #[cfg(feature = "__mode_debug")]
            tf_dump: Vec::new(),
            #[cfg(feature = "__mode_debug")]
            main_dump: MainImageDump::default(),
            transforms: [None, None, None, None],
            transform_order: Vec::new(),
            width: 0,
            height: 0,
            stop: None,
            report: None,
            limits: None,
        }
    }

    pub(crate) fn set_stop(&mut self, stop: Option<&'a dyn enough::Stop>) {
        self.stop = stop;
    }

    pub(crate) fn set_report(&mut self, report: Option<&'a dyn how_far::Report>) {
        self.report = report;
    }

    pub(crate) fn set_limits(&mut self, limits: Option<&'a Limits>) {
        self.limits = limits;
    }

    fn alloc_u32_checked(&self, count: usize) -> Result<Vec<u32>, At<InternalDecodeError>> {
        let byte_size = count
            .checked_mul(4)
            .ok_or_else(|| at!(InternalDecodeError::MemoryLimitExceeded))?;
        let pref = self.limits.map_or(
            crate::decoder::alloc_util::AllocPreference::CodecDefault,
            |l| l.alloc_pref,
        );
        if let Some(limits) = self.limits {
            limits
                .check_memory(byte_size)
                .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
        }
        crate::decoder::alloc_util::alloc_zeroed_typed::<u32>(pref, true, count)
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))
    }

    /// Decode a VP8L frame into a packed RGBA buffer (`width * height * 4` bytes).
    pub(crate) fn decode_frame(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
        buf: &mut [u8],
    ) -> Result<(), At<DecodeError>> {
        self.decode_frame_into(
            width,
            height,
            implicit_dimensions,
            buf,
            width as usize * 4,
            emit_rgba_rows,
        )
    }

    /// Decode a VP8L frame directly into `output` using `emit_rows` and
    /// `stride_bytes`, applying inverse transforms in L2-hot 16-row strips.
    pub(crate) fn decode_frame_into(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
        output: &mut [u8],
        stride_bytes: usize,
        emit_rows: EmitRowsFn,
    ) -> Result<(), At<DecodeError>> {
        self.decode_frame_with_target(
            width,
            height,
            implicit_dimensions,
            RowTarget::Slice {
                output,
                stride_bytes,
                emit_rows,
            },
        )
        .map_err_at(DecodeError::from)
    }

    /// Decode a VP8L frame directly to a strip callback in L2-hot 16-row strips,
    /// without allocating a full-frame RGB/RGBA output buffer.
    ///
    /// `on_strip(final_argb, final_width, y_start, num_rows)` receives each
    /// inverse-transformed 16-row strip in top-to-bottom order and returns
    /// `false` to abort early (e.g. on sink error). Returns `Ok(true)` if the
    /// full image completed, or `Ok(false)` if `on_strip` requested early abort.
    pub(crate) fn decode_frame_to_strips(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
        on_strip: LosslessStripCallback<'_>,
    ) -> Result<bool, At<DecodeError>> {
        match self.decode_frame_with_target(
            width,
            height,
            implicit_dimensions,
            RowTarget::Callback(on_strip),
        ) {
            Ok(()) => Ok(true),
            Err(err) if *err.error() == InternalDecodeError::SinkAborted => Ok(false),
            Err(err) => Err(err.map_error(DecodeError::from)),
        }
    }

    fn read_header(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
    ) -> Result<(), At<InternalDecodeError>> {
        if implicit_dimensions {
            self.width = width as u16;
            self.height = height as u16;
        } else {
            let signature = traced(self.bit_reader.read_bits::<u8>(8))?;
            if signature != 0x2f {
                return Err(at!(InternalDecodeError::BitStreamError));
            }

            self.width = traced(self.bit_reader.read_bits::<u16>(14))? + 1;
            self.height = traced(self.bit_reader.read_bits::<u16>(14))? + 1;
            if u32::from(self.width) != width || u32::from(self.height) != height {
                return Err(at!(InternalDecodeError::BitStreamError));
            }

            let _alpha_used = traced(self.bit_reader.read_bits::<u8>(1))?;
            let version_num = traced(self.bit_reader.read_bits::<u8>(3))?;
            if version_num != 0 {
                return Err(at!(InternalDecodeError::BitStreamError));
            }
        }
        Ok(())
    }

    /// Diagnostic (`mode_debug`): parse header + transforms + main image token stats.
    #[cfg(feature = "__mode_debug")]
    pub(crate) fn debug_transforms(
        data: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<(Vec<TransformDump>, u64, MainImageDump), At<DecodeError>> {
        let mut d = Self::new(data);
        let mut main_start = 0u64;
        let mut buf: Vec<u32> =
            bytemuck::allocation::try_zeroed_vec(width as usize * height as usize)
                .map_err(|()| at!(DecodeError::MemoryLimitExceeded))?;
        (|| -> Result<(), At<InternalDecodeError>> {
            d.read_header(width, height, false)?;
            let transformed_width = d.read_transforms()?;
            main_start = d.bit_reader.bits_consumed();
            let n = usize::from(transformed_width) * usize::from(d.height);
            token_stats::reset();
            d.decode_image_stream(transformed_width, d.height, true, &mut buf[..n], None)
        })()
        .map_err_at(DecodeError::from)?;
        d.main_dump.tokens = token_stats::snapshot();
        Ok((
            core::mem::take(&mut d.tf_dump),
            main_start,
            core::mem::take(&mut d.main_dump),
        ))
    }

    fn decode_frame_with_target(
        &mut self,
        width: u32,
        height: u32,
        implicit_dimensions: bool,
        target: RowTarget<'_>,
    ) -> Result<(), At<InternalDecodeError>> {
        self.read_header(width, height, implicit_dimensions)
            .at_named("read VP8L frame header")?;

        let transformed_width = self.read_transforms().at_named("read VP8L transforms")?;
        let tw = usize::from(transformed_width);
        let fw = usize::from(self.width);
        let h = usize::from(self.height);

        // Allocate LZ77 pixel history at `transformed_width * height` (up to 8x
        // smaller than `width * height` when pixel-bundling is active) plus a
        // small L2-resident strip buffer `(NUM_STRIP_ROWS + 1) * final_width`.
        let num_pixels = tw * h;
        let mut pixels = self.alloc_u32_checked(num_pixels)?;
        let transforms = core::mem::take(&mut self.transforms);
        let transform_order = core::mem::take(&mut self.transform_order);
        let strip_rows = h.min(NUM_STRIP_ROWS);
        let strip_buf = if transform_order.is_empty() {
            Vec::new()
        } else {
            self.alloc_u32_checked((strip_rows + 1) * fw)?
        };

        let mut processor = RowProcessor {
            transforms: &transforms,
            transform_order: &transform_order,
            transformed_width,
            final_width: self.width,
            strip_buf,
            target,
        };

        let res = self.decode_image_stream(
            transformed_width,
            self.height,
            true,
            &mut pixels,
            Some(&mut processor),
        );
        self.transforms = transforms;
        self.transform_order = transform_order;
        res
    }

    fn decode_image_stream(
        &mut self,
        xsize: u16,
        ysize: u16,
        is_argb_img: bool,
        data: &mut [u32],
        processor: Option<&mut RowProcessor<'_, '_>>,
    ) -> Result<(), At<InternalDecodeError>> {
        let color_cache_bits = self.read_color_cache()?;
        let color_cache = match color_cache_bits {
            Some(bits) => Some(ColorCache::new(bits)?),
            None => None,
        };
        #[cfg(feature = "__mode_debug")]
        if is_argb_img {
            self.main_dump.cache_bits = color_cache_bits;
        }

        let huffman_info = self
            .read_huffman_codes(is_argb_img, xsize, ysize, color_cache)
            .at_named("read VP8L Huffman tables")?;
        #[cfg(feature = "__mode_debug")]
        if is_argb_img {
            self.main_dump.pixel_data_start = self.bit_reader.bits_consumed();
        }
        let report = if is_argb_img { self.report } else { None };
        traced(self.decode_image_data(xsize, ysize, huffman_info, data, report, processor))
            .at_str("decode VP8L image symbols")
    }

    fn read_transforms(&mut self) -> Result<u16, At<InternalDecodeError>> {
        let mut xsize = self.width;

        while traced(self.bit_reader.read_bits::<u8>(1))? == 1 {
            if let Some(stop) = self.stop {
                stop.check()
                    .map_err(|r| at!(InternalDecodeError::from(r)))?;
            }
            let transform_type_val = traced(self.bit_reader.read_bits::<u8>(2))?;

            if self.transforms[usize::from(transform_type_val)].is_some() {
                return Err(at!(InternalDecodeError::TransformError));
            }

            self.transform_order.push(transform_type_val);
            #[cfg(feature = "__mode_debug")]
            let bits_before = self.bit_reader.bits_consumed();

            let transform_type = match transform_type_val {
                0 => {
                    let size_bits = traced(self.bit_reader.read_bits::<u8>(3))? + 2;
                    let block_xsize = subsample_size(xsize, size_bits);
                    let block_ysize = subsample_size(self.height, size_bits);

                    let mut predictor_data = self
                        .alloc_u32_checked(usize::from(block_xsize) * usize::from(block_ysize))?;
                    self.decode_image_stream(
                        block_xsize,
                        block_ysize,
                        false,
                        &mut predictor_data,
                        None,
                    )?;

                    TransformType::PredictorTransform {
                        width: xsize,
                        size_bits,
                        predictor_data,
                    }
                }
                1 => {
                    let size_bits = traced(self.bit_reader.read_bits::<u8>(3))? + 2;
                    let block_xsize = subsample_size(xsize, size_bits);
                    let block_ysize = subsample_size(self.height, size_bits);

                    let mut transform_data = self
                        .alloc_u32_checked(usize::from(block_xsize) * usize::from(block_ysize))?;
                    self.decode_image_stream(
                        block_xsize,
                        block_ysize,
                        false,
                        &mut transform_data,
                        None,
                    )?;

                    TransformType::ColorTransform {
                        width: xsize,
                        size_bits,
                        transform_data,
                    }
                }
                2 => TransformType::SubtractGreen { width: xsize },
                3 => {
                    let color_table_size = traced(self.bit_reader.read_bits::<u16>(8))? + 1;
                    let mut color_map = self.alloc_u32_checked(usize::from(color_table_size))?;
                    self.decode_image_stream(color_table_size, 1, false, &mut color_map, None)?;

                    let expanded_width = xsize;
                    Self::adjust_color_map(&mut color_map);
                    let table = ColorIndexTable::build(color_table_size, &color_map)?;
                    xsize = subsample_size(xsize, table.bits());

                    TransformType::ColorIndexingTransform {
                        width: expanded_width,
                        table,
                    }
                }
                _ => unreachable!(),
            };

            #[cfg(feature = "__mode_debug")]
            self.tf_dump.push(TransformDump {
                kind: transform_type_val,
                size_bits: match &transform_type {
                    TransformType::PredictorTransform { size_bits, .. }
                    | TransformType::ColorTransform { size_bits, .. } => *size_bits,
                    _ => 0,
                },
                bits: self.bit_reader.bits_consumed() - bits_before,
                data: match &transform_type {
                    TransformType::PredictorTransform { predictor_data, .. } => {
                        argb_slice_to_rgba_bytes(predictor_data)
                    }
                    TransformType::ColorTransform { transform_data, .. } => {
                        argb_slice_to_rgba_bytes(transform_data)
                    }
                    _ => Vec::new(),
                },
            });

            self.transforms[usize::from(transform_type_val)] = Some(transform_type);
        }

        Ok(xsize)
    }

    /// Delta-decode the color map (channel-wise wrapping addition of previous entry).
    fn adjust_color_map(color_map: &mut [u32]) {
        for i in 1..color_map.len() {
            color_map[i] =
                super::lossless_transform::add_pixels_u32(color_map[i], color_map[i - 1]);
        }
    }

    #[inline(never)]
    fn read_huffman_codes(
        &mut self,
        read_meta: bool,
        xsize: u16,
        ysize: u16,
        color_cache: Option<ColorCache>,
    ) -> Result<HuffmanInfo, At<InternalDecodeError>> {
        let mut num_huff_groups = 1u32;

        let mut huffman_bits = 0;
        let mut huffman_xsize = 1;
        let mut entropy_image = Vec::new();

        #[cfg(feature = "__mode_debug")]
        let meta_start = self.bit_reader.bits_consumed();
        #[cfg(feature = "__mode_debug")]
        if read_meta {
            self.main_dump.num_groups = 1;
            self.main_dump.histo_bits = 0;
            self.main_dump.entropy_image_bits = 1;
        }
        if read_meta && traced(self.bit_reader.read_bits::<u8>(1))? == 1 {
            huffman_bits = traced(self.bit_reader.read_bits::<u8>(3))? + 2;
            huffman_xsize = subsample_size(xsize, huffman_bits);
            let huffman_ysize = subsample_size(ysize, huffman_bits);

            let mut data =
                self.alloc_u32_checked(usize::from(huffman_xsize) * usize::from(huffman_ysize))?;
            self.decode_image_stream(huffman_xsize, huffman_ysize, false, &mut data, None)?;

            entropy_image = bytemuck::allocation::try_zeroed_vec(data.len())
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
            for (dst, &pixel) in entropy_image.iter_mut().zip(data.iter()) {
                // Meta Huffman group is stored in red (bits 16..23) and green (bits 8..15).
                let meta_huff_code = ((pixel >> 8) & 0xffff) as u16;
                if u32::from(meta_huff_code) >= num_huff_groups {
                    num_huff_groups = u32::from(meta_huff_code) + 1;
                }
                *dst = meta_huff_code;
            }
            #[cfg(feature = "__mode_debug")]
            {
                self.main_dump.histo_bits = huffman_bits;
                self.main_dump.num_groups = num_huff_groups;
                self.main_dump.entropy_image_bits = self.bit_reader.bits_consumed() - meta_start;
            }
        }

        const MAX_HUFF_GROUPS: u32 = 16384;
        if num_huff_groups > MAX_HUFF_GROUPS {
            return Err(at!(InternalDecodeError::HuffmanError));
        }

        // Cap upfront capacity so a truncated input declaring a huge meta-code
        // cannot trigger a multi-MiB allocation before hitting EOF.
        let mut hufftree_groups = Vec::new();
        hufftree_groups
            .try_reserve((num_huff_groups as usize).min(64))
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
        let mut huff_table_bytes = entropy_image.len().saturating_mul(mem::size_of::<u16>());

        let per_group_fixed = mem::size_of::<HuffmanCodeGroup>() + mem::size_of::<GroupMeta>();
        for i in 0..num_huff_groups {
            if (i & 63) == 0
                && let Some(stop) = self.stop
            {
                stop.check()
                    .map_err(|r| at!(InternalDecodeError::from(r)))?;
            }
            huff_table_bytes = huff_table_bytes.saturating_add(per_group_fixed);
            if let Some(limits) = self.limits {
                limits
                    .check_memory(huff_table_bytes)
                    .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
            }

            let mut group: HuffmanCodeGroup = Default::default();
            for j in 0..HUFFMAN_CODES_PER_META_CODE {
                let mut alphabet_size = ALPHABET_SIZE[j];
                if j == 0
                    && let Some(color_cache) = color_cache.as_ref()
                {
                    alphabet_size += 1 << color_cache.color_cache_bits;
                }

                let tree = self.read_huffman_code(alphabet_size)?;
                let tree_bytes = tree.heap_bytes();
                if tree_bytes != 0 {
                    huff_table_bytes = huff_table_bytes.saturating_add(tree_bytes);
                    if let Some(limits) = self.limits {
                        limits
                            .check_memory(huff_table_bytes)
                            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
                    }
                }
                group[j] = tree;
            }
            hufftree_groups
                .try_reserve(1)
                .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
            hufftree_groups.push(group);
        }

        let huffman_mask = if huffman_bits == 0 {
            !0
        } else {
            (1 << huffman_bits) - 1
        };

        let mut info = HuffmanInfo {
            xsize: huffman_xsize,
            color_cache,
            image: entropy_image,
            bits: huffman_bits,
            mask: huffman_mask,
            huffman_code_groups: hufftree_groups,
            group_meta: Vec::new(),
        };
        info.build_group_meta(self.limits, huff_table_bytes)?;

        Ok(info)
    }

    fn read_huffman_code(
        &mut self,
        alphabet_size: u16,
    ) -> Result<HuffmanTree, At<InternalDecodeError>> {
        let simple = traced(self.bit_reader.read_bits::<u8>(1))? == 1;

        if simple {
            let num_symbols = traced(self.bit_reader.read_bits::<u8>(1))? + 1;
            let is_first_8bits = traced(self.bit_reader.read_bits::<u8>(1))?;
            let zero_symbol = traced(self.bit_reader.read_bits::<u16>(1 + 7 * is_first_8bits))?;

            if zero_symbol >= alphabet_size {
                return Err(at!(InternalDecodeError::BitStreamError));
            }

            if num_symbols == 1 {
                Ok(HuffmanTree::build_single_node(zero_symbol))
            } else {
                let one_symbol = traced(self.bit_reader.read_bits::<u16>(8))?;
                if one_symbol >= alphabet_size {
                    return Err(at!(InternalDecodeError::BitStreamError));
                }
                HuffmanTree::build_two_node(zero_symbol, one_symbol).at()
            }
        } else {
            let mut code_length_code_lengths = [0u16; CODE_LENGTH_CODES];

            let num_code_lengths = 4 + traced(self.bit_reader.read_bits::<usize>(4))?;
            for i in 0..num_code_lengths {
                code_length_code_lengths[CODE_LENGTH_CODE_ORDER[i]] =
                    traced(self.bit_reader.read_bits(3))?;
            }

            let new_code_lengths =
                self.read_huffman_code_lengths(&code_length_code_lengths, alphabet_size)?;

            HuffmanTree::build_implicit(&new_code_lengths).at()
        }
    }

    fn read_huffman_code_lengths(
        &mut self,
        code_length_code_lengths: &[u16],
        num_symbols: u16,
    ) -> Result<Vec<u16>, At<InternalDecodeError>> {
        let table = HuffmanTree::build_implicit(code_length_code_lengths).at()?;

        let mut max_symbol = if traced(self.bit_reader.read_bits::<u8>(1))? == 1 {
            let length_nbits = 2 + 2 * traced(self.bit_reader.read_bits::<u8>(3))?;
            let max_minus_two = traced(self.bit_reader.read_bits::<u16>(length_nbits))?;
            if max_minus_two > num_symbols - 2 {
                return Err(at!(InternalDecodeError::BitStreamError));
            }
            2 + max_minus_two
        } else {
            num_symbols
        };

        let mut code_lengths: Vec<u16> =
            bytemuck::allocation::try_zeroed_vec(usize::from(num_symbols))
                .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
        let mut prev_code_len = 8;

        let mut symbol = 0;
        while symbol < num_symbols {
            if max_symbol == 0 {
                break;
            }
            max_symbol -= 1;

            self.bit_reader.fill();
            let code_len = traced(table.read_symbol(&mut self.bit_reader))?;

            if code_len < 16 {
                code_lengths[usize::from(symbol)] = code_len;
                symbol += 1;
                if code_len != 0 {
                    prev_code_len = code_len;
                }
            } else {
                let use_prev = code_len == 16;
                let slot = code_len - 16;
                let extra_bits = match slot {
                    0 => 2,
                    1 => 3,
                    2 => 7,
                    _ => return Err(at!(InternalDecodeError::BitStreamError)),
                };
                let repeat_offset = match slot {
                    0 | 1 => 3,
                    2 => 11,
                    _ => return Err(at!(InternalDecodeError::BitStreamError)),
                };

                let mut repeat =
                    traced(self.bit_reader.read_bits::<u16>(extra_bits))? + repeat_offset;

                if symbol + repeat > num_symbols {
                    return Err(at!(InternalDecodeError::BitStreamError));
                }

                let length = if use_prev { prev_code_len } else { 0 };
                while repeat > 0 {
                    repeat -= 1;
                    code_lengths[usize::from(symbol)] = length;
                    symbol += 1;
                }
            }
        }

        Ok(code_lengths)
    }

    fn decode_image_data(
        &mut self,
        width: u16,
        height: u16,
        huffman_info: HuffmanInfo,
        data: &mut [u32],
        report: Option<&dyn how_far::Report>,
        processor: Option<&mut RowProcessor<'_, '_>>,
    ) -> Result<(), InternalDecodeError> {
        if huffman_info.color_cache.is_some() {
            self.decode_image_data_inner::<true>(
                width,
                height,
                huffman_info,
                data,
                report,
                processor,
            )
        } else {
            self.decode_image_data_inner::<false>(
                width,
                height,
                huffman_info,
                data,
                report,
                processor,
            )
        }
    }

    /// Tile-segment VP8L pixel decode loop.
    ///
    /// Processes pixels tile-segment by tile-segment within each row so the
    /// active Huffman group, packed-table flag, trivial-literal flag, constant
    /// alpha flag, and primary table pointers are hoisted out of the inner
    /// pixel loop. Flushes completed 16-row strips to `RowProcessor` while
    /// they are hot in L2 cache.
    fn decode_image_data_inner<const HAS_CACHE: bool>(
        &mut self,
        width: u16,
        height: u16,
        mut huffman_info: HuffmanInfo,
        pixels: &mut [u32],
        report: Option<&dyn how_far::Report>,
        mut processor: Option<&mut RowProcessor<'_, '_>>,
    ) -> Result<(), InternalDecodeError> {
        let w = usize::from(width);
        let h = usize::from(height);
        let num_values = w * h;
        debug_assert!(pixels.len() >= num_values);
        let pixels = &mut pixels[..num_values];

        let len_code_limit: u16 = 256 + 24;
        let color_cache_limit: u16 = len_code_limit
            + huffman_info
                .color_cache
                .as_ref()
                .map_or(0, |cc| 1u16 << cc.color_cache_bits);
        let mask = usize::from(huffman_info.mask);

        let HuffmanInfo {
            ref mut color_cache,
            ref huffman_code_groups,
            ref group_meta,
            ref image,
            xsize,
            bits: group_bits,
            ..
        } = huffman_info;

        let mut index: usize = 0;
        let mut row: usize = 0;
        let mut row_end: usize = w;
        let mut last_flushed_row: usize = 0;
        let mut next_flush_row: usize = NUM_STRIP_ROWS.min(h);
        let mut next_flush_pixel: usize = next_flush_row * w;
        let mut reported_rows: usize = 0;

        #[cfg(target_arch = "x86_64")]
        let v3_token = {
            use archmage::SimdToken;
            archmage::X64V3Token::summon()
        };

        if let Some(stop) = self.stop {
            stop.check()?;
        }

        while index < num_values {
            let col: usize;
            // Keep (row, col, row_end) synchronized after a tile segment or multi-row copy.
            if index >= row_end {
                if index < row_end + w {
                    row += 1;
                    col = index - row_end;
                    row_end += w;
                } else {
                    row = index / w;
                    col = index - row * w;
                    row_end = (row + 1) * w;
                }

                // Flush any completed 16-row strips while they are still hot in L2 cache.
                while index >= next_flush_pixel && last_flushed_row < h {
                    let flush_end = (last_flushed_row + NUM_STRIP_ROWS).min(h);
                    if let Some(proc) = processor.as_deref_mut()
                        && !proc.process_strip(
                            pixels,
                            last_flushed_row,
                            flush_end - last_flushed_row,
                        )
                    {
                        return Err(InternalDecodeError::SinkAborted);
                    }
                    last_flushed_row = flush_end;
                    next_flush_row = (last_flushed_row + NUM_STRIP_ROWS).min(h);
                    next_flush_pixel = next_flush_row * w;

                    if let Some(report) = report
                        && last_flushed_row > reported_rows
                    {
                        report.advance((last_flushed_row - reported_rows) as u64);
                        reported_rows = last_flushed_row;
                    }
                    if let Some(stop) = self.stop {
                        stop.check()?;
                    }
                }
            } else {
                col = index - (row_end - w);
            }

            let group_idx = get_huff_index(image, xsize, group_bits, col as u16, row as u16);
            let tree = &huffman_code_groups[group_idx];
            let meta = &group_meta[group_idx];

            // Segment ends at the right edge of the coalesced same-group Huffman run (or strip).
            let seg_end = if group_bits == 0 {
                // Single group for the whole image: run up to the next strip flush boundary!
                next_flush_pixel
            } else {
                let huff_row_off = (row >> group_bits) * usize::from(xsize);
                let mut tile_end_col = ((col | mask) + 1).min(w);
                while tile_end_col < w
                    && usize::from(image[huff_row_off + (tile_end_col >> group_bits)]) == group_idx
                {
                    tile_end_col = ((tile_end_col | mask) + 1).min(w);
                }
                (row_end - w) + tile_end_col
            };

            // Fast path 1: trivial code (all 5 trees single-symbol, zero bits read).
            if meta.is_trivial_code {
                pixels[index..seg_end].fill(meta.trivial_pixel);
                if HAS_CACHE {
                    color_cache.as_mut().unwrap().insert_u32(meta.trivial_pixel);
                }
                index = seg_end;
                continue;
            }

            // Fast path 2..5: unchecked inner loops while >= 16 bytes remain in input.
            if self.bit_reader.remaining() >= 16 {
                if let Some(packed) = meta.packed_table.as_deref() {
                    index = decode_segment_packed::<HAS_CACHE>(
                        &mut self.bit_reader,
                        tree,
                        packed,
                        width,
                        pixels,
                        index,
                        seg_end,
                        num_values,
                        len_code_limit,
                        color_cache_limit,
                        color_cache,
                    )?;
                } else if meta.is_trivial_literal
                    && let Some((g_pri, g_sec)) = tree[GREEN].as_table()
                {
                    index = decode_segment_trivial_lit::<HAS_CACHE>(
                        &mut self.bit_reader,
                        tree,
                        g_pri,
                        g_sec,
                        meta.literal_arb,
                        width,
                        pixels,
                        index,
                        seg_end,
                        num_values,
                        len_code_limit,
                        color_cache_limit,
                        color_cache,
                    )?;
                } else if let (
                    Some(a_hi),
                    Some((g_pri, g_sec)),
                    Some((r_pri, r_sec)),
                    Some((b_pri, b_sec)),
                ) = (
                    meta.const_alpha_shifted,
                    tree[GREEN].as_table(),
                    tree[RED].as_table(),
                    tree[BLUE].as_table(),
                ) {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if let Some(tok) = v3_token {
                            index = decode_segment_const_alpha_rgb_v3::<HAS_CACHE>(
                                tok,
                                &mut self.bit_reader,
                                tree,
                                g_pri,
                                g_sec,
                                r_pri,
                                r_sec,
                                b_pri,
                                b_sec,
                                a_hi,
                                width,
                                pixels,
                                index,
                                seg_end,
                                num_values,
                                len_code_limit,
                                color_cache_limit,
                                color_cache,
                            )?;
                        } else {
                            index = decode_segment_const_alpha_rgb::<HAS_CACHE>(
                                &mut self.bit_reader,
                                tree,
                                g_pri,
                                g_sec,
                                r_pri,
                                r_sec,
                                b_pri,
                                b_sec,
                                a_hi,
                                width,
                                pixels,
                                index,
                                seg_end,
                                num_values,
                                len_code_limit,
                                color_cache_limit,
                                color_cache,
                            )?;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        index = decode_segment_const_alpha_rgb::<HAS_CACHE>(
                            &mut self.bit_reader,
                            tree,
                            g_pri,
                            g_sec,
                            r_pri,
                            r_sec,
                            b_pri,
                            b_sec,
                            a_hi,
                            width,
                            pixels,
                            index,
                            seg_end,
                            num_values,
                            len_code_limit,
                            color_cache_limit,
                            color_cache,
                        )?;
                    }
                } else {
                    index = decode_segment_general::<HAS_CACHE>(
                        &mut self.bit_reader,
                        tree,
                        meta,
                        width,
                        pixels,
                        index,
                        seg_end,
                        num_values,
                        len_code_limit,
                        color_cache_limit,
                        color_cache,
                    )?;
                }
            }

            // Checked tail when fewer than 16 input bytes remain (last few pixels of stream).
            while index < seg_end {
                index = decode_one_checked(
                    &mut self.bit_reader,
                    tree,
                    meta,
                    width,
                    pixels,
                    index,
                    num_values,
                    len_code_limit,
                    color_cache_limit,
                    color_cache,
                )?;
            }
        }

        // Flush any remaining rows in strips of at most NUM_STRIP_ROWS
        // (a single long backward copy can jump past multiple strips to `num_values`).
        while last_flushed_row < h {
            let flush_end = (last_flushed_row + NUM_STRIP_ROWS).min(h);
            if let Some(proc) = processor.as_deref_mut()
                && !proc.process_strip(pixels, last_flushed_row, flush_end - last_flushed_row)
            {
                return Err(InternalDecodeError::SinkAborted);
            }
            last_flushed_row = flush_end;
        }
        if let Some(report) = report
            && h > reported_rows
        {
            report.advance((h - reported_rows) as u64);
        }
        Ok(())
    }

    fn read_color_cache(&mut self) -> Result<Option<u8>, At<InternalDecodeError>> {
        if traced(self.bit_reader.read_bits::<u8>(1))? == 1 {
            let code_bits = traced(self.bit_reader.read_bits::<u8>(4))?;

            if !(1..=11).contains(&code_bits) {
                return Err(at!(InternalDecodeError::InvalidColorCacheBits));
            }

            Ok(Some(code_bits))
        } else {
            Ok(None)
        }
    }

    #[inline(always)]
    fn get_copy_distance_checked(
        bit_reader: &mut BitReader<'_>,
        prefix_code: u16,
    ) -> Result<usize, InternalDecodeError> {
        if prefix_code < 4 {
            return Ok(usize::from(prefix_code + 1));
        }
        let extra_bits: u8 = ((prefix_code - 2) >> 1) as u8;
        let offset = (2 + (usize::from(prefix_code) & 1)) << extra_bits;
        let bits = bit_reader.peek(extra_bits) as usize;
        bit_reader.consume(extra_bits)?;
        Ok(offset + bits + 1)
    }

    #[inline(always)]
    fn get_copy_distance_unchecked(bit_reader: &mut BitReader<'_>, prefix_code: u16) -> usize {
        if prefix_code < 4 {
            return usize::from(prefix_code + 1);
        }
        let extra_bits: u8 = ((prefix_code - 2) >> 1) as u8;
        let offset = (2 + (usize::from(prefix_code) & 1)) << extra_bits;
        let bits = bit_reader.peek(extra_bits) as usize;
        bit_reader.consume_unchecked(extra_bits);
        offset + bits + 1
    }

    #[inline(always)]
    fn plane_code_to_distance(xsize: u16, plane_code: usize) -> usize {
        if plane_code > 120 {
            plane_code - 120
        } else {
            let (xoffset, yoffset) = DISTANCE_MAP[plane_code - 1];
            let dist = i32::from(xoffset) + i32::from(yoffset) * i32::from(xsize);
            if dist < 1 { 1 } else { dist as usize }
        }
    }
}

// =============================================================================
// Strip processor & output emission
// =============================================================================

/// Strip callback invoked by [`LosslessDecoder::decode_frame_to_strips`]:
/// receives `(argb_pixels, final_width, y_start, num_rows)` and returns `false`
/// to abort decoding early (e.g. on sink error).
pub(crate) type LosslessStripCallback<'a> = &'a mut dyn FnMut(&[u32], usize, usize, usize) -> bool;

enum RowTarget<'a> {
    Slice {
        output: &'a mut [u8],
        stride_bytes: usize,
        emit_rows: EmitRowsFn,
    },
    Callback(LosslessStripCallback<'a>),
}

struct RowProcessor<'t, 'o> {
    transforms: &'t [Option<TransformType>; NUM_TRANSFORM_TYPES],
    transform_order: &'t [u8],
    transformed_width: u16,
    final_width: u16,
    strip_buf: Vec<u32>,
    target: RowTarget<'o>,
}

impl RowProcessor<'_, '_> {
    #[inline(never)]
    fn process_strip(&mut self, pixels: &[u32], y_start: usize, num_rows: usize) -> bool {
        let tw = usize::from(self.transformed_width);
        let fw = usize::from(self.final_width);
        let src_strip = &pixels[y_start * tw..(y_start + num_rows) * tw];
        let mut in_is_strip = false;

        for &trans_index in self.transform_order.iter().rev() {
            let transform = self.transforms[usize::from(trans_index)].as_ref().unwrap();
            let in_opt = if in_is_strip { None } else { Some(src_strip) };
            match transform {
                TransformType::PredictorTransform {
                    width,
                    size_bits,
                    predictor_data,
                } => {
                    let pw = usize::from(*width);
                    let base = fw - pw;
                    apply_predictor_transform_strip(
                        in_opt,
                        &mut self.strip_buf[base..],
                        *width,
                        y_start,
                        num_rows,
                        *size_bits,
                        predictor_data,
                    );
                }
                TransformType::ColorTransform {
                    width,
                    size_bits,
                    transform_data,
                } => {
                    apply_color_transform_strip(
                        in_opt,
                        &mut self.strip_buf[fw..],
                        *width,
                        y_start,
                        num_rows,
                        *size_bits,
                        transform_data,
                    );
                }
                TransformType::SubtractGreen { width } => {
                    let len = num_rows * usize::from(*width);
                    apply_subtract_green_strip(in_opt, &mut self.strip_buf[fw..fw + len]);
                }
                TransformType::ColorIndexingTransform { width, table } => {
                    apply_color_indexing_strip(
                        in_opt,
                        &mut self.strip_buf[fw..],
                        *width,
                        num_rows,
                        table,
                    );
                }
            }
            in_is_strip = true;
        }

        let final_pixels = if in_is_strip {
            &self.strip_buf[fw..fw + num_rows * fw]
        } else {
            src_strip
        };

        match &mut self.target {
            RowTarget::Slice {
                output,
                stride_bytes,
                emit_rows,
            } => {
                let dst_off = y_start * *stride_bytes;
                (emit_rows)(
                    final_pixels,
                    fw,
                    num_rows,
                    &mut output[dst_off..],
                    *stride_bytes,
                );
                true
            }
            RowTarget::Callback(cb) => cb(final_pixels, fw, y_start, num_rows),
        }
    }
}

#[cfg(feature = "__mode_debug")]
fn argb_slice_to_rgba_bytes(src: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &px in src {
        out.push((px >> 16) as u8);
        out.push((px >> 8) as u8);
        out.push(px as u8);
        out.push((px >> 24) as u8);
    }
    out
}

// =============================================================================
// Fast LZ77 block copy & hoisted tile-segment decode loops
// =============================================================================

#[inline(always)]
fn get_huff_index(image: &[u16], xsize: u16, bits: u8, x: u16, y: u16) -> usize {
    if bits == 0 {
        return 0;
    }
    let position = usize::from(y >> bits) * usize::from(xsize) + usize::from(x >> bits);
    usize::from(image[position])
}

/// Branchless local-register bit-window refill.
/// Caller guarantees `*pos + 8 <= data.len()`.
#[inline(always)]
fn fill_local_bits(data: &[u8], pos: &mut usize, buf: &mut u64, nbits: &mut u8) {
    let chunk: [u8; 8] = data[*pos..*pos + 8].try_into().unwrap();
    let lookahead = u64::from_le_bytes(chunk);
    let advance = usize::from((63u8.wrapping_sub(*nbits)) >> 3) & 7;
    *buf |= lookahead << *nbits;
    *pos += advance;
    *nbits |= 56;
}

/// Fast safe LZ77 copy of `length` `u32` pixels from `index - dist` to `index`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn copy_block_u32(pixels: &mut [u32], index: usize, dist: usize, length: usize) {
    if dist >= length {
        let src = index - dist;
        if length <= 8 {
            // Avoid PLT memmove call overhead on short copies (typical in photos/maps).
            let (left, right) = pixels.split_at_mut(index);
            for (d, &s) in right[..length].iter_mut().zip(&left[src..src + length]) {
                *d = s;
            }
        } else {
            pixels.copy_within(src..src + length, index);
        }
    } else if dist == 1 {
        let val = pixels[index - 1];
        pixels[index..index + length].fill(val);
    } else if dist == 2 {
        let p0 = pixels[index - 2];
        let p1 = pixels[index - 1];
        let (pairs, tail) = pixels[index..index + length].as_chunks_mut::<2>();
        for pair in pairs {
            *pair = [p0, p1];
        }
        if let Some(last) = tail.first_mut() {
            *last = p0;
        }
    } else if dist == 4 {
        let pat: [u32; 4] = [
            pixels[index - 4],
            pixels[index - 3],
            pixels[index - 2],
            pixels[index - 1],
        ];
        let (quads, tail) = pixels[index..index + length].as_chunks_mut::<4>();
        for q in quads {
            *q = pat;
        }
        tail.copy_from_slice(&pat[..tail.len()]);
    } else {
        // Overlapping copy with period `dist` (< length): copy first `dist` pixels
        // non-overlapping, then double until `length` pixels are written.
        let src = index - dist;
        pixels.copy_within(src..src + dist, index);
        let mut copied = dist;
        while copied < length {
            let step = copied.min(length - copied);
            pixels.copy_within(index..index + step, index + copied);
            copied += step;
        }
    }
}

/// Handle a non-literal green code (`code >= 256`: backward reference or color cache)
/// inside the unchecked fast loop (`bit_reader.remaining() >= 8` at entry after top fill).
///
/// Kept `#[inline(never)]` so `copy_within` (`memmove`) never pollutes register
/// allocation of the hot literal loops.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_non_literal_fast(
    bit_reader: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    code: u16,
    width: u16,
    pixels: &mut [u32],
    index: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    if code < len_code_limit {
        let length_symbol = code - 256;
        let length = LosslessDecoder::get_copy_distance_unchecked(bit_reader, length_symbol);
        #[cfg(feature = "__mode_debug")]
        {
            token_stats::COPIES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            token_stats::COPIED_PIXELS
                .fetch_add(length as u64, core::sync::atomic::Ordering::Relaxed);
        }

        // GREEN (<=15) + length_extra (<=10) + DIST (<=15) <= 40 <= 56, so DIST fits
        // before refilling; refill unconditionally before dist_extra (<=18 bits).
        let dist_symbol = tree[DIST].read_symbol_unchecked(bit_reader);
        bit_reader.fill_fast();
        let dist_code = LosslessDecoder::get_copy_distance_unchecked(bit_reader, dist_symbol);
        let dist = LosslessDecoder::plane_code_to_distance(width, dist_code);

        if index < dist || num_values - index < length {
            return Err(InternalDecodeError::BitStreamError);
        }

        copy_block_u32(pixels, index, dist, length);

        if dist != 1
            && let Some(cc) = color_cache.as_mut()
        {
            // Because a copy with dist < length is strictly periodic with period `dist`,
            // every distinct pixel's final occurrence lies in the last `min(length, dist)`
            // pixels in exact sequential order.
            let suffix = length.min(dist);
            let start = index + length - suffix;
            cc.insert_slice(&pixels[start..index + length]);
        }

        Ok(index + length)
    } else if code < color_cache_limit
        && let Some(cc) = color_cache.as_mut()
    {
        #[cfg(feature = "__mode_debug")]
        token_stats::CACHE_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let key = usize::from(code - len_code_limit);
        let px = cc.lookup_u32(key);
        pixels[index] = px;
        cc.insert_u32(px);
        Ok(index + 1)
    } else {
        Err(InternalDecodeError::BitStreamError)
    }
}

/// Fast loop for a tile segment with a 6-bit packed literal table.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_segment_packed<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    packed: &PackedTable,
    width: u16,
    pixels: &mut [u32],
    mut index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    let data = br.data;
    if data.len() < 16 {
        return Ok(index);
    }
    let safe_end = data.len() - 16;
    let seg_end = seg_end.min(pixels.len());

    let mut pos = br.pos;
    let mut buf = br.buffer;
    let mut nbits = br.nbits;

    while index < seg_end && pos <= safe_end {
        fill_local_bits(data, &mut pos, &mut buf, &mut nbits);
        let raw = packed[(buf as usize) & (PACKED_TABLE_SIZE - 1)];
        let entry_bits = (raw >> 32) as u8;
        let entry_val = raw as u32;
        if entry_bits < BITS_SPECIAL_MARKER {
            buf >>= entry_bits;
            nbits -= entry_bits;
            pixels[index] = entry_val;
            if HAS_CACHE {
                color_cache.as_mut().unwrap().insert_u32(entry_val);
            }
            #[cfg(feature = "__mode_debug")]
            token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            index += 1;
        } else {
            let bits = entry_bits - BITS_SPECIAL_MARKER;
            buf >>= bits;
            nbits -= bits;
            let code = entry_val as u16;
            br.pos = pos;
            br.buffer = buf;
            br.nbits = nbits;
            index = decode_non_literal_fast(
                br,
                tree,
                code,
                width,
                pixels,
                index,
                num_values,
                len_code_limit,
                color_cache_limit,
                color_cache,
            )?;
            pos = br.pos;
            buf = br.buffer;
            nbits = br.nbits;
        }
    }
    br.pos = pos;
    br.buffer = buf;
    br.nbits = nbits;
    Ok(index)
}

/// Fast loop for a tile segment where R/B/A are constant (`is_trivial_literal`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_segment_trivial_lit<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    g_pri: &PrimaryTable,
    g_sec: &[u16],
    literal_arb: u32,
    width: u16,
    pixels: &mut [u32],
    mut index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    let data = br.data;
    if data.len() < 16 {
        return Ok(index);
    }
    let safe_end = data.len() - 16;
    let seg_end = seg_end.min(pixels.len());

    let mut pos = br.pos;
    let mut buf = br.buffer;
    let mut nbits = br.nbits;

    while index < seg_end && pos <= safe_end {
        fill_local_bits(data, &mut pos, &mut buf, &mut nbits);
        let code = read_table_bits(g_pri, g_sec, &mut buf, &mut nbits);
        if code < 256 {
            #[cfg(feature = "__mode_debug")]
            token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let px = literal_arb | (u32::from(code) << 8);
            pixels[index] = px;
            if HAS_CACHE {
                color_cache.as_mut().unwrap().insert_u32(px);
            }
            index += 1;
        } else {
            br.pos = pos;
            br.buffer = buf;
            br.nbits = nbits;
            index = decode_non_literal_fast(
                br,
                tree,
                code,
                width,
                pixels,
                index,
                num_values,
                len_code_limit,
                color_cache_limit,
                color_cache,
            )?;
            pos = br.pos;
            buf = br.buffer;
            nbits = br.nbits;
        }
    }
    br.pos = pos;
    br.buffer = buf;
    br.nbits = nbits;
    Ok(index)
}

/// Shared register-pinned body for opaque / constant-alpha RGB tiles.
///
/// Needs only ONE refill per literal pixel (`15 + 15 + 15 = 45 <= 56` bits),
/// skips the ALPHA tree completely, and keeps `(buf, nbits, pos)` in CPU
/// registers across the entire literal loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_segment_const_alpha_rgb_body<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    g_pri: &PrimaryTable,
    g_sec: &[u16],
    r_pri: &PrimaryTable,
    r_sec: &[u16],
    b_pri: &PrimaryTable,
    b_sec: &[u16],
    alpha_shifted: u32,
    width: u16,
    pixels: &mut [u32],
    mut index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    let data = br.data;
    if data.len() < 16 {
        return Ok(index);
    }
    let safe_end = data.len() - 16;
    let seg_end = seg_end.min(pixels.len());

    let mut pos = br.pos;
    let mut buf = br.buffer;
    let mut nbits = br.nbits;

    while index < seg_end && pos <= safe_end {
        fill_local_bits(data, &mut pos, &mut buf, &mut nbits);
        let code = read_table_bits(g_pri, g_sec, &mut buf, &mut nbits);
        if code < 256 {
            #[cfg(feature = "__mode_debug")]
            token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let r = read_table_bits(r_pri, r_sec, &mut buf, &mut nbits);
            let b = read_table_bits(b_pri, b_sec, &mut buf, &mut nbits);
            let px = alpha_shifted | (u32::from(r) << 16) | (u32::from(code) << 8) | u32::from(b);
            pixels[index] = px;
            if HAS_CACHE {
                color_cache.as_mut().unwrap().insert_u32(px);
            }
            index += 1;
        } else {
            br.pos = pos;
            br.buffer = buf;
            br.nbits = nbits;
            index = decode_non_literal_fast(
                br,
                tree,
                code,
                width,
                pixels,
                index,
                num_values,
                len_code_limit,
                color_cache_limit,
                color_cache,
            )?;
            pos = br.pos;
            buf = br.buffer;
            nbits = br.nbits;
        }
    }
    br.pos = pos;
    br.buffer = buf;
    br.nbits = nbits;
    Ok(index)
}

/// x86_64 V3 (BMI2 `shrx`/`shlx`) specialization of the constant-alpha RGB loop.
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn decode_segment_const_alpha_rgb_v3<const HAS_CACHE: bool>(
    _token: archmage::X64V3Token,
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    g_pri: &PrimaryTable,
    g_sec: &[u16],
    r_pri: &PrimaryTable,
    r_sec: &[u16],
    b_pri: &PrimaryTable,
    b_sec: &[u16],
    alpha_shifted: u32,
    width: u16,
    pixels: &mut [u32],
    index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    decode_segment_const_alpha_rgb_body::<HAS_CACHE>(
        br,
        tree,
        g_pri,
        g_sec,
        r_pri,
        r_sec,
        b_pri,
        b_sec,
        alpha_shifted,
        width,
        pixels,
        index,
        seg_end,
        num_values,
        len_code_limit,
        color_cache_limit,
        color_cache,
    )
}

/// Portable fast loop for opaque / constant-alpha RGB tiles.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_segment_const_alpha_rgb<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    g_pri: &PrimaryTable,
    g_sec: &[u16],
    r_pri: &PrimaryTable,
    r_sec: &[u16],
    b_pri: &PrimaryTable,
    b_sec: &[u16],
    alpha_shifted: u32,
    width: u16,
    pixels: &mut [u32],
    index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    decode_segment_const_alpha_rgb_body::<HAS_CACHE>(
        br,
        tree,
        g_pri,
        g_sec,
        r_pri,
        r_sec,
        b_pri,
        b_sec,
        alpha_shifted,
        width,
        pixels,
        index,
        seg_end,
        num_values,
        len_code_limit,
        color_cache_limit,
        color_cache,
    )
}

/// Fast loop for general RGBA / mixed single+table tiles.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_segment_general<const HAS_CACHE: bool>(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    meta: &GroupMeta,
    width: u16,
    pixels: &mut [u32],
    mut index: usize,
    seg_end: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    let data = br.data;
    if data.len() < 16 {
        return Ok(index);
    }
    let safe_end = data.len() - 16;
    let seg_end = seg_end.min(pixels.len());

    let mut pos = br.pos;
    let mut buf = br.buffer;
    let mut nbits = br.nbits;

    while index < seg_end && pos <= safe_end {
        fill_local_bits(data, &mut pos, &mut buf, &mut nbits);
        let code = tree[GREEN].read_symbol_bits(&mut buf, &mut nbits);
        if code < 256 {
            #[cfg(feature = "__mode_debug")]
            token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            let px = if meta.is_trivial_literal {
                meta.literal_arb | (u32::from(code) << 8)
            } else if let Some(a_hi) = meta.const_alpha_shifted {
                let r = tree[RED].read_symbol_bits(&mut buf, &mut nbits);
                let b = tree[BLUE].read_symbol_bits(&mut buf, &mut nbits);
                a_hi | (u32::from(r) << 16) | (u32::from(code) << 8) | u32::from(b)
            } else {
                let r = tree[RED].read_symbol_bits(&mut buf, &mut nbits);
                if nbits < 30 {
                    fill_local_bits(data, &mut pos, &mut buf, &mut nbits);
                }
                let b = tree[BLUE].read_symbol_bits(&mut buf, &mut nbits);
                let a = tree[ALPHA].read_symbol_bits(&mut buf, &mut nbits);
                (u32::from(a) << 24) | (u32::from(r) << 16) | (u32::from(code) << 8) | u32::from(b)
            };
            pixels[index] = px;
            if HAS_CACHE {
                color_cache.as_mut().unwrap().insert_u32(px);
            }
            index += 1;
        } else {
            br.pos = pos;
            br.buffer = buf;
            br.nbits = nbits;
            index = decode_non_literal_fast(
                br,
                tree,
                code,
                width,
                pixels,
                index,
                num_values,
                len_code_limit,
                color_cache_limit,
                color_cache,
            )?;
            pos = br.pos;
            buf = br.buffer;
            nbits = br.nbits;
        }
    }
    br.pos = pos;
    br.buffer = buf;
    br.nbits = nbits;
    Ok(index)
}

/// Checked single-token decode used only for the final < 16 bytes of a bitstream.
#[inline(never)]
#[cold]
#[allow(clippy::too_many_arguments)]
fn decode_one_checked(
    br: &mut BitReader<'_>,
    tree: &HuffmanCodeGroup,
    meta: &GroupMeta,
    width: u16,
    pixels: &mut [u32],
    index: usize,
    num_values: usize,
    len_code_limit: u16,
    color_cache_limit: u16,
    color_cache: &mut Option<ColorCache>,
) -> Result<usize, InternalDecodeError> {
    br.fill();
    let code = if let Some(packed) = meta.packed_table.as_deref() {
        let raw = packed[(br.peek_full() as usize) & (PACKED_TABLE_SIZE - 1)];
        let entry_bits = (raw >> 32) as u8;
        let entry_val = raw as u32;
        if entry_bits < BITS_SPECIAL_MARKER {
            br.consume(entry_bits)?;
            pixels[index] = entry_val;
            if let Some(cc) = color_cache.as_mut() {
                cc.insert_u32(entry_val);
            }
            #[cfg(feature = "__mode_debug")]
            token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            return Ok(index + 1);
        }
        br.consume(entry_bits - BITS_SPECIAL_MARKER)?;
        entry_val as u16
    } else {
        tree[GREEN].read_symbol(br)?
    };

    if code < 256 {
        #[cfg(feature = "__mode_debug")]
        token_stats::LITERALS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let px = if meta.is_trivial_literal {
            meta.literal_arb | (u32::from(code) << 8)
        } else {
            let r = tree[RED].read_symbol(br)?;
            if br.nbits < 30 {
                br.fill();
            }
            let b = tree[BLUE].read_symbol(br)?;
            let a = tree[ALPHA].read_symbol(br)?;
            (u32::from(a) << 24) | (u32::from(r) << 16) | (u32::from(code) << 8) | u32::from(b)
        };
        pixels[index] = px;
        if let Some(cc) = color_cache.as_mut() {
            cc.insert_u32(px);
        }
        Ok(index + 1)
    } else if code < len_code_limit {
        let length_symbol = code - 256;
        let length = LosslessDecoder::get_copy_distance_checked(br, length_symbol)?;
        #[cfg(feature = "__mode_debug")]
        {
            token_stats::COPIES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            token_stats::COPIED_PIXELS
                .fetch_add(length as u64, core::sync::atomic::Ordering::Relaxed);
        }
        if br.nbits < 33 {
            br.fill();
        }
        let dist_symbol = tree[DIST].read_symbol(br)?;
        let dist_code = LosslessDecoder::get_copy_distance_checked(br, dist_symbol)?;
        let dist = LosslessDecoder::plane_code_to_distance(width, dist_code);

        if index < dist || num_values - index < length {
            return Err(InternalDecodeError::BitStreamError);
        }
        copy_block_u32(pixels, index, dist, length);
        if dist != 1
            && let Some(cc) = color_cache.as_mut()
        {
            let suffix = length.min(dist);
            let start = index + length - suffix;
            cc.insert_slice(&pixels[start..index + length]);
        }
        Ok(index + length)
    } else if code < color_cache_limit
        && let Some(cc) = color_cache.as_mut()
    {
        #[cfg(feature = "__mode_debug")]
        token_stats::CACHE_HITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let key = usize::from(code - len_code_limit);
        let px = cc.lookup_u32(key);
        pixels[index] = px;
        cc.insert_u32(px);
        Ok(index + 1)
    } else {
        Err(InternalDecodeError::BitStreamError)
    }
}

// =============================================================================
// Packed tables, HuffmanInfo, ColorCache, BitReader
// =============================================================================

const PACKED_BITS: u8 = 6;
const PACKED_TABLE_SIZE: usize = 1 << PACKED_BITS;
const BITS_SPECIAL_MARKER: u8 = 64;

/// 6-bit packed Huffman literal lookup table allocated directly on the heap
/// via `bytemuck::allocation::try_zeroed_box` only for groups that qualify.
///
/// Each entry packs `(u64::from(bits) << 32) | u64::from(value)`, where
/// `value` is ARGB `u32` for literals (`bits < BITS_SPECIAL_MARKER`) or the
/// green symbol (`bits - BITS_SPECIAL_MARKER`) for non-literals.
type PackedTable = [u64; PACKED_TABLE_SIZE];

#[inline(always)]
const fn pack_table_entry(bits: u8, value: u32) -> u64 {
    (bits as u64) << 32 | (value as u64)
}

#[derive(Debug, Clone)]
struct GroupMeta {
    is_trivial_literal: bool,
    literal_arb: u32,
    is_trivial_code: bool,
    trivial_pixel: u32,
    const_alpha_shifted: Option<u32>,
    packed_table: Option<Box<PackedTable>>,
}

#[derive(Debug, Clone)]
struct HuffmanInfo {
    xsize: u16,
    color_cache: Option<ColorCache>,
    image: Vec<u16>,
    bits: u8,
    mask: u16,
    huffman_code_groups: Vec<HuffmanCodeGroup>,
    group_meta: Vec<GroupMeta>,
}

impl HuffmanInfo {
    fn build_group_meta(
        &mut self,
        limits: Option<&Limits>,
        mut mem_bytes: usize,
    ) -> Result<(), At<InternalDecodeError>> {
        let num_groups = self.huffman_code_groups.len();
        self.group_meta = Vec::new();
        self.group_meta
            .try_reserve_exact(num_groups)
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;

        for group in &self.huffman_code_groups {
            let const_alpha_shifted = group[ALPHA].single_symbol().map(|a| u32::from(a) << 24);
            let is_trivial_literal = group[RED].is_single_node()
                && group[BLUE].is_single_node()
                && const_alpha_shifted.is_some();

            let mut literal_arb = 0u32;
            let mut is_trivial_code = false;
            let mut trivial_pixel = 0u32;

            if is_trivial_literal {
                let (red, _) = group[RED].decode_primary(0);
                let (blue, _) = group[BLUE].decode_primary(0);
                let alpha = const_alpha_shifted.unwrap();
                literal_arb = alpha | (u32::from(red) << 16) | u32::from(blue);

                if group[GREEN].is_single_node() {
                    let (green, _) = group[GREEN].decode_primary(0);
                    if green < 256 {
                        is_trivial_code = true;
                        trivial_pixel = literal_arb | (u32::from(green) << 8);
                    }
                }
            }

            let mut max_bits_total: u16 = 0;
            let mut can_pack = !is_trivial_code;
            for tree in &group[0..4] {
                max_bits_total += u16::from(tree.max_code_bits());
            }
            if max_bits_total >= u16::from(PACKED_BITS) {
                can_pack = false;
            }

            let packed_table = if can_pack {
                mem_bytes = mem_bytes.saturating_add(mem::size_of::<PackedTable>());
                if let Some(lim) = limits {
                    lim.check_memory(mem_bytes)
                        .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
                }
                let mut tbl: Box<PackedTable> = bytemuck::allocation::try_zeroed_box()
                    .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
                for (code, slot) in tbl.iter_mut().enumerate() {
                    let bits = code as u16;
                    let (green_sym, green_bits) = group[GREEN].decode_primary(bits);

                    if green_sym >= 256 {
                        *slot = pack_table_entry(
                            green_bits + BITS_SPECIAL_MARKER,
                            u32::from(green_sym),
                        );
                    } else {
                        let rem1 = bits >> green_bits;
                        let (red_sym, red_bits) = group[RED].decode_primary(rem1);
                        let rem2 = rem1 >> red_bits;
                        let (blue_sym, blue_bits) = group[BLUE].decode_primary(rem2);
                        let rem3 = rem2 >> blue_bits;
                        let (alpha_sym, alpha_bits) = group[ALPHA].decode_primary(rem3);

                        *slot = pack_table_entry(
                            green_bits + red_bits + blue_bits + alpha_bits,
                            (u32::from(alpha_sym) << 24)
                                | (u32::from(red_sym) << 16)
                                | (u32::from(green_sym) << 8)
                                | u32::from(blue_sym),
                        );
                    }
                }
                Some(tbl)
            } else {
                None
            };

            self.group_meta.push(GroupMeta {
                is_trivial_literal,
                literal_arb,
                is_trivial_code,
                trivial_pixel,
                const_alpha_shifted,
                packed_table,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ColorCache {
    color_cache_bits: u8,
    hash_shift: u8,
    /// Fixed 2048-entry table (max `1 << 11`) so `& 2047` eliminates all bounds checks.
    colors: Box<[u32; 2048]>,
}

impl ColorCache {
    fn new(bits: u8) -> Result<Self, At<InternalDecodeError>> {
        let colors: Box<[u32; 2048]> = bytemuck::allocation::try_zeroed_box()
            .map_err(|()| at!(InternalDecodeError::MemoryLimitExceeded))?;
        Ok(Self {
            color_cache_bits: bits,
            hash_shift: 32 - bits,
            colors,
        })
    }

    #[inline(always)]
    fn insert_u32(&mut self, argb: u32) {
        let index = ((0x1e35_a7bd_u32.wrapping_mul(argb)) >> self.hash_shift) as usize & 2047;
        self.colors[index] = argb;
    }

    #[inline(always)]
    fn insert_slice(&mut self, pixels: &[u32]) {
        let shift = self.hash_shift;
        let colors = &mut *self.colors;
        for &argb in pixels {
            let index = ((0x1e35_a7bd_u32.wrapping_mul(argb)) >> shift) as usize & 2047;
            colors[index] = argb;
        }
    }

    #[inline(always)]
    fn lookup_u32(&self, index: usize) -> u32 {
        self.colors[index & 2047]
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    pub(crate) buffer: u64,
    pub(crate) nbits: u8,
}

#[cfg(feature = "__mode_debug")]
pub(crate) mod token_stats {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static LITERALS: AtomicU64 = AtomicU64::new(0);
    pub static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
    pub static COPIES: AtomicU64 = AtomicU64::new(0);
    pub static COPIED_PIXELS: AtomicU64 = AtomicU64::new(0);
    pub fn reset() {
        for c in [&LITERALS, &CACHE_HITS, &COPIES, &COPIED_PIXELS] {
            c.store(0, Relaxed);
        }
    }
    pub fn snapshot() -> [u64; 4] {
        [
            LITERALS.load(Relaxed),
            CACHE_HITS.load(Relaxed),
            COPIES.load(Relaxed),
            COPIED_PIXELS.load(Relaxed),
        ]
    }
}

#[cfg(feature = "__mode_debug")]
#[derive(Debug, Clone, Default)]
pub(crate) struct MainImageDump {
    pub cache_bits: Option<u8>,
    pub histo_bits: u8,
    pub num_groups: u32,
    pub entropy_image_bits: u64,
    pub pixel_data_start: u64,
    pub tokens: [u64; 4],
}

#[cfg(feature = "__mode_debug")]
#[derive(Debug, Clone)]
pub(crate) struct TransformDump {
    pub kind: u8,
    pub size_bits: u8,
    pub bits: u64,
    pub data: Vec<u8>,
}

impl<'a> BitReader<'a> {
    #[cfg(feature = "__mode_debug")]
    pub(crate) fn bits_consumed(&self) -> u64 {
        (self.pos as u64) * 8 - u64::from(self.nbits)
    }

    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buffer: 0,
            nbits: 0,
        }
    }

    #[inline(always)]
    pub(crate) const fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Branchless fast-path refill when caller guarantees `self.remaining() >= 8`.
    #[inline(always)]
    pub(crate) fn fill_fast(&mut self) {
        debug_assert!(self.nbits < 64);
        debug_assert!(self.remaining() >= 8);
        if let Some(chunk) = self.data[self.pos..].first_chunk::<8>() {
            let lookahead = u64::from_le_bytes(*chunk);
            let advance = usize::from((63u8.wrapping_sub(self.nbits)) >> 3) & 7;
            self.pos += advance;
            self.buffer |= lookahead << self.nbits;
            self.nbits |= 56;
        }
    }

    /// Infallible refill that handles both normal and EOF-tail reads.
    #[inline(always)]
    pub(crate) fn fill(&mut self) {
        debug_assert!(self.nbits < 64);
        if let Some(chunk) = self.data[self.pos..].first_chunk::<8>() {
            let lookahead = u64::from_le_bytes(*chunk);
            let advance = usize::from((63u8.wrapping_sub(self.nbits)) >> 3) & 7;
            self.pos += advance;
            self.buffer |= lookahead << self.nbits;
            self.nbits |= 56;
        } else {
            self.fill_slow();
        }
    }

    #[inline(never)]
    #[cold]
    fn fill_slow(&mut self) {
        while self.pos < self.data.len() && self.nbits < 56 {
            self.buffer |= u64::from(self.data[self.pos]) << self.nbits;
            self.nbits += 8;
            self.pos += 1;
        }
    }

    #[inline(always)]
    pub(crate) const fn peek(&self, num: u8) -> u64 {
        self.buffer & ((1u64 << num) - 1)
    }

    #[inline(always)]
    pub(crate) const fn peek_full(&self) -> u64 {
        self.buffer
    }

    #[inline(always)]
    pub(crate) fn consume(&mut self, num: u8) -> Result<(), InternalDecodeError> {
        if self.nbits < num {
            return Err(InternalDecodeError::BitStreamError);
        }
        self.buffer >>= num;
        self.nbits -= num;
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn consume_unchecked(&mut self, num: u8) {
        debug_assert!(self.nbits >= num);
        self.buffer >>= num;
        self.nbits -= num;
    }

    pub(crate) fn read_bits<T: TryFrom<u32>>(&mut self, num: u8) -> Result<T, InternalDecodeError> {
        debug_assert!(num as usize <= 8 * mem::size_of::<T>());
        debug_assert!(num <= 32);

        if self.nbits < num {
            self.fill();
        }
        let value = self.peek(num) as u32;
        self.consume(num)?;

        value.try_into().map_err(|_| {
            debug_assert!(false, "Value too large to fit in type");
            InternalDecodeError::BitStreamError
        })
    }
}

#[cfg(test)]
mod test {
    use super::BitReader;

    #[test]
    fn bit_read_test() {
        let data = [0x9C, 0x41, 0xE1];
        let mut bit_reader = BitReader::new(&data);

        assert_eq!(bit_reader.read_bits::<u8>(3).unwrap(), 4);
        assert_eq!(bit_reader.read_bits::<u8>(2).unwrap(), 3);
        assert_eq!(bit_reader.read_bits::<u8>(6).unwrap(), 12);
        assert_eq!(bit_reader.read_bits::<u16>(10).unwrap(), 40);
        assert_eq!(bit_reader.read_bits::<u8>(3).unwrap(), 7);
    }

    #[test]
    fn bit_read_error_test() {
        let data = [0x6A];
        let mut bit_reader = BitReader::new(&data);

        assert_eq!(bit_reader.read_bits::<u8>(3).unwrap(), 2);
        assert_eq!(bit_reader.read_bits::<u8>(5).unwrap(), 13);
        assert!(bit_reader.read_bits::<u8>(4).is_err());
    }
}
