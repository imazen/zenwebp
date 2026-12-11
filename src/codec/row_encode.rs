//! Bandwise and planar row-level WebP encoder (`WebpRowEncoder`).

use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::encode::EncodeOutput;
use zencodec::estimate::ImageCharacteristics;
use zencodec::{ImageFormat, ResourceLimits, UnsupportedOperation};
use zenpixels::{AlphaMode, PixelFormat, PixelView, SampleLayout};

use super::encode::{
    WebpEncoder, as_f32_slice, can_stream_lossy, pixels_to_webp_input, supports_still_input,
    u8_layout_info,
};
use super::operating_point;
use crate::encoder::config::EncoderConfig;
use crate::{EncodeError, PixelLayout};

/// Pack `count` rows starting at `row_idx` from a non-gray `PixelView` into
/// tightly-packed `dst_rgb` (`count * w * 3` bytes), and for `RGBAF32_LINEAR`
/// also write their quantized alpha channel into `alpha_plane`.
fn pack_view_rows_to_rgb_and_f32_alpha(
    rows: &PixelView<'_>,
    row_idx: usize,
    count: usize,
    y_start: usize,
    dst_rgb: &mut [u8],
    mut alpha_plane: Option<&mut [u8]>,
    rgba_row_scratch: &mut Vec<u8>,
) {
    let w = rows.width() as usize;
    let desc = rows.format();
    if let Some((layout, _)) = u8_layout_info(desc) {
        if let Some((bytes, stride)) = rows.as_strided() {
            crate::decoder::yuv::pack_layout_rows_to_rgb(
                &bytes[row_idx * stride..],
                layout,
                w,
                count,
                stride,
                dst_rgb,
            );
        } else {
            let row_stride = w * layout.bytes_per_pixel();
            for r in 0..count {
                crate::decoder::yuv::pack_layout_rows_to_rgb(
                    rows.row((row_idx + r) as u32),
                    layout,
                    w,
                    1,
                    row_stride,
                    &mut dst_rgb[r * w * 3..(r + 1) * w * 3],
                );
            }
        }
    } else if *desc == PixelFormat::RGBF32_LINEAR {
        for r in 0..count {
            let floats = as_f32_slice(rows.row((row_idx + r) as u32));
            linear_srgb::default::linear_to_srgb_u8_slice(
                &floats,
                &mut dst_rgb[r * w * 3..(r + 1) * w * 3],
            );
        }
    } else if *desc == PixelFormat::RGBAF32_LINEAR {
        rgba_row_scratch.resize(w * 4, 0);
        for r in 0..count {
            let floats = as_f32_slice(rows.row((row_idx + r) as u32));
            linear_srgb::default::linear_to_srgb_u8_rgba_slice(&floats, rgba_row_scratch);
            if let Some(a_plane) = alpha_plane.as_deref_mut() {
                let dst_a = &mut a_plane[(y_start + row_idx + r) * w..][..w];
                for (dst, px) in dst_a.iter_mut().zip(rgba_row_scratch.as_chunks::<4>().0) {
                    *dst = px[3];
                }
            }
            crate::decoder::yuv::pack_layout_rows_to_rgb(
                rgba_row_scratch,
                PixelLayout::Rgba8,
                w,
                1,
                w * 4,
                &mut dst_rgb[r * w * 3..(r + 1) * w * 3],
            );
        }
    } else {
        unreachable!("validated non-gray still input format");
    }
}

/// Incremental bandwise YUV 4:2:0 (+ optional alpha) writer for lossy VP8.
///
/// Converts pushed strips straight into MB-aligned `(y_bytes, u_bytes, v_bytes)`
/// using the exact same `ChromaPrec` and alpha-weighted chroma rules as one-shot
/// `encode()`, producing 0-bit identical bitstreams across methods 0–6, odd/even
/// dimensions, arbitrary strip heights, and alpha.
pub(super) struct LossyYuvWriter {
    y_bytes: Vec<u8>,
    u_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    alpha_plane: Option<Vec<u8>>,
    pub(super) w: usize,
    pub(super) h: usize,
    luma_w: usize,
    chroma_w: usize,
    prec: crate::decoder::yuv::ChromaPrec,
    is_gray: bool,
    ctx: zenyuv::YuvContext,
    pending_rgb: Vec<u8>,
    rgb_scratch: Vec<u8>,
    y_scratch: Vec<u8>,
    rgba_row_scratch: Vec<u8>,
    written_yuv_rows: usize,
    pub(super) total_rows: u32,
    pub(super) descriptor: PixelFormat,
    resolved_inner: EncoderConfig,
}

impl LossyYuvWriter {
    pub(super) fn new(
        width: u32,
        height: u32,
        descriptor: PixelFormat,
        resolved_inner: EncoderConfig,
        limits: &ResourceLimits,
    ) -> Result<Self, At<EncodeError>> {
        let params = resolved_inner.to_params();
        let prec = if params.cost_model == crate::encoder::CostModel::StrictLibwebpParity
            || params.method >= 1
        {
            crate::decoder::yuv::ChromaPrec::LibwebpExact
        } else {
            crate::decoder::yuv::ChromaPrec::TunedByteRound
        };
        let w = width as usize;
        let h = height as usize;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let luma_w = mb_w * 16;
        let luma_h = mb_h * 16;
        let chroma_w = mb_w * 8;
        let chroma_h = mb_h * 8;
        let y_size = luma_w * luma_h;
        let uv_size = chroma_w * chroma_h;

        let has_real_alpha = matches!(
            descriptor.layout(),
            SampleLayout::RGBA8 | SampleLayout::BGRA8 | SampleLayout::GRAYA8
        ) || descriptor == PixelFormat::RGBAF32_LINEAR;
        let is_gray = matches!(
            descriptor.layout(),
            SampleLayout::GRAY8 | SampleLayout::GRAYA8
        ) || descriptor == PixelFormat::GRAYF32_LINEAR;

        let alpha_size = if has_real_alpha { w * h } else { 0 };
        let total_mem = (y_size + 2 * uv_size + alpha_size) as u64;
        limits
            .check_memory(total_mem)
            .map_err(|e| at!(EncodeError::LimitExceeded(e.kind(), alloc::format!("{e}"))))?;

        let alloc_pref = params.alloc_pref;
        let y_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, y_size)
            .map_err(crate::encoder::alloc_failed_error)?;
        let mut u_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
            .map_err(crate::encoder::alloc_failed_error)?;
        let mut v_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
            .map_err(crate::encoder::alloc_failed_error)?;
        if is_gray {
            u_bytes.fill(128);
            v_bytes.fill(128);
        }
        let alpha_plane = if has_real_alpha {
            Some(
                crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, alpha_size)
                    .map_err(crate::encoder::alloc_failed_error)?,
            )
        } else {
            None
        };

        Ok(Self {
            y_bytes,
            u_bytes,
            v_bytes,
            alpha_plane,
            w,
            h,
            luma_w,
            chroma_w,
            prec,
            is_gray,
            ctx: zenyuv::YuvContext::new(zenyuv::Range::Limited, zenyuv::Matrix::WebpEncoder),
            pending_rgb: Vec::new(),
            rgb_scratch: Vec::new(),
            y_scratch: Vec::new(),
            rgba_row_scratch: Vec::new(),
            written_yuv_rows: 0,
            total_rows: 0,
            descriptor,
            resolved_inner,
        })
    }

    pub(super) fn push_view(&mut self, rows: &PixelView<'_>) {
        let strip_h = rows.height() as usize;
        if strip_h == 0 {
            return;
        }
        let y_start = self.total_rows as usize;
        let w = self.w;
        let desc = rows.format();

        if self.is_gray {
            match desc.layout() {
                SampleLayout::GRAY8 => {
                    for band in rows.bands() {
                        crate::decoder::yuv::convert_gray_rows_into_y_band::<1>(
                            band.as_bytes(),
                            band.stride_bytes(),
                            w,
                            band.height() as usize,
                            y_start + band.start_y() as usize,
                            &mut self.y_bytes,
                            self.luma_w,
                        );
                    }
                }
                SampleLayout::GRAYA8 => {
                    for band in rows.bands() {
                        let band_y = y_start + band.start_y() as usize;
                        let band_h = band.height() as usize;
                        let band_stride = band.stride_bytes();
                        let band_bytes = band.as_bytes();
                        crate::decoder::yuv::convert_gray_rows_into_y_band::<2>(
                            band_bytes,
                            band_stride,
                            w,
                            band_h,
                            band_y,
                            &mut self.y_bytes,
                            self.luma_w,
                        );
                        if let Some(a_plane) = self.alpha_plane.as_deref_mut() {
                            for r in 0..band_h {
                                let src_row = &band_bytes[r * band_stride..][..w * 2];
                                let dst_a = &mut a_plane[(band_y + r) * w..][..w];
                                for (dst, px) in dst_a.iter_mut().zip(src_row.as_chunks::<2>().0) {
                                    *dst = px[1];
                                }
                            }
                        }
                    }
                }
                _ => {
                    // GRAYF32_LINEAR
                    self.y_scratch.resize(w, 0);
                    for r in 0..strip_h {
                        let floats = as_f32_slice(rows.row(r as u32));
                        linear_srgb::default::linear_to_srgb_u8_slice(
                            &floats,
                            &mut self.y_scratch[..w],
                        );
                        crate::decoder::yuv::convert_gray_rows_into_y_band::<1>(
                            &self.y_scratch[..w],
                            w,
                            w,
                            1,
                            y_start + r,
                            &mut self.y_bytes,
                            self.luma_w,
                        );
                    }
                }
            }
            self.written_yuv_rows += strip_h;
            self.total_rows += strip_h as u32;
            return;
        }

        // Copy U8 alpha channel upfront so `alpha_plane[written_yuv_rows * w..]`
        // is contiguous across any pending odd row + new strip rows.
        if matches!(desc.layout(), SampleLayout::RGBA8 | SampleLayout::BGRA8)
            && let Some(a_plane) = self.alpha_plane.as_deref_mut()
        {
            for band in rows.bands() {
                let band_y = y_start + band.start_y() as usize;
                let band_h = band.height() as usize;
                let band_stride = band.stride_bytes();
                let band_bytes = band.as_bytes();
                for r in 0..band_h {
                    let src_row = &band_bytes[r * band_stride..][..w * 4];
                    let dst_a = &mut a_plane[(band_y + r) * w..][..w];
                    for (dst, px) in dst_a.iter_mut().zip(src_row.as_chunks::<4>().0) {
                        *dst = px[3];
                    }
                }
            }
        }

        // Zero-copy fast path for tight contiguous RGB8 when aligned on an even row.
        if self.pending_rgb.is_empty()
            && desc.layout() == SampleLayout::RGB8
            && strip_h >= 2
            && let Some((bytes, stride)) = rows.as_strided()
            && stride == w * 3
        {
            let even_h = strip_h & !1;
            let mut off = 0usize;
            while off < even_h {
                let chunk_h = (even_h - off).min(16);
                crate::decoder::yuv::convert_rgb_rows_into_yuv_band(
                    &mut self.ctx,
                    &mut self.y_scratch,
                    &bytes[off * w * 3..(off + chunk_h) * w * 3],
                    w,
                    chunk_h,
                    self.written_yuv_rows,
                    &mut self.y_bytes,
                    &mut self.u_bytes,
                    &mut self.v_bytes,
                    self.luma_w,
                    self.chroma_w,
                    self.prec,
                    None,
                );
                self.written_yuv_rows += chunk_h;
                off += chunk_h;
            }
            if strip_h & 1 == 1 {
                self.pending_rgb
                    .extend_from_slice(&bytes[even_h * w * 3..strip_h * w * 3]);
            }
            self.total_rows += strip_h as u32;
            return;
        }

        // General L2-hot 16-row even-batch conversion.
        const CHUNK_H: usize = 16;
        let mut row_idx = 0usize;
        while row_idx < strip_h {
            let has_pending = !self.pending_rgb.is_empty();
            let avail = (strip_h - row_idx) + usize::from(has_pending);
            if avail < 2 {
                // Single trailing odd row: stash in `pending_rgb` for the next
                // strip (or `finish` if the image has odd height).
                self.pending_rgb.resize(w * 3, 0);
                pack_view_rows_to_rgb_and_f32_alpha(
                    rows,
                    row_idx,
                    1,
                    y_start,
                    &mut self.pending_rgb,
                    self.alpha_plane.as_deref_mut(),
                    &mut self.rgba_row_scratch,
                );
                break;
            }
            let batch_h = avail.min(CHUNK_H) & !1;
            let take_from_strip = batch_h - usize::from(has_pending);
            self.rgb_scratch.resize(batch_h * w * 3, 0);
            let dst_row = if has_pending {
                self.rgb_scratch[..w * 3].copy_from_slice(&self.pending_rgb);
                self.pending_rgb.clear();
                1
            } else {
                0
            };
            pack_view_rows_to_rgb_and_f32_alpha(
                rows,
                row_idx,
                take_from_strip,
                y_start,
                &mut self.rgb_scratch[dst_row * w * 3..batch_h * w * 3],
                self.alpha_plane.as_deref_mut(),
                &mut self.rgba_row_scratch,
            );
            let alpha_band = if self.prec == crate::decoder::yuv::ChromaPrec::LibwebpExact {
                self.alpha_plane
                    .as_deref()
                    .map(|a| &a[self.written_yuv_rows * w..(self.written_yuv_rows + batch_h) * w])
            } else {
                None
            };
            crate::decoder::yuv::convert_rgb_rows_into_yuv_band(
                &mut self.ctx,
                &mut self.y_scratch,
                &self.rgb_scratch[..batch_h * w * 3],
                w,
                batch_h,
                self.written_yuv_rows,
                &mut self.y_bytes,
                &mut self.u_bytes,
                &mut self.v_bytes,
                self.luma_w,
                self.chroma_w,
                self.prec,
                alpha_band,
            );
            self.written_yuv_rows += batch_h;
            row_idx += take_from_strip;
        }
        self.total_rows += strip_h as u32;
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn finish(
        mut self,
    ) -> (
        Vec<u8>,
        Vec<u8>,
        Vec<u8>,
        Option<Vec<u8>>,
        EncoderConfig,
        PixelFormat,
    ) {
        if !self.pending_rgb.is_empty() {
            let alpha_band = if self.prec == crate::decoder::yuv::ChromaPrec::LibwebpExact {
                self.alpha_plane.as_deref().map(|a| {
                    &a[self.written_yuv_rows * self.w..(self.written_yuv_rows + 1) * self.w]
                })
            } else {
                None
            };
            crate::decoder::yuv::convert_rgb_rows_into_yuv_band(
                &mut self.ctx,
                &mut self.y_scratch,
                &self.pending_rgb,
                self.w,
                1,
                self.written_yuv_rows,
                &mut self.y_bytes,
                &mut self.u_bytes,
                &mut self.v_bytes,
                self.luma_w,
                self.chroma_w,
                self.prec,
                alpha_band,
            );
            self.written_yuv_rows += 1;
        }
        debug_assert_eq!(self.written_yuv_rows, self.h);
        crate::decoder::yuv::pad_yuv_mb_edges(
            &mut self.y_bytes,
            &mut self.u_bytes,
            &mut self.v_bytes,
            self.w,
            self.h,
        );
        (
            self.y_bytes,
            self.u_bytes,
            self.v_bytes,
            self.alpha_plane,
            self.resolved_inner,
            self.descriptor,
        )
    }
}

/// Streaming accumulation state for row-level encoding.
///
/// - `LosslessArgb` writes pushed strips straight into VP8L's native `Vec<u32>`
///   ARGB canvas in a single SIMD pass (no intermediate raw byte buffer).
/// - `LossyYuv` converts pushed strips straight into MB-aligned YUV 4:2:0
///   (+ optional alpha) planes with exact 0-bit parity against one-shot `encode`.
/// - `PlanarYuv` copies native 4:2:0 YCbCr(A) strips from `push_planar` /
///   `push_strip` directly into MB-aligned planes without RGB materialization.
/// - `Raw` buffers packed bytes only for configs that need the full RGB(A)
///   raster upfront (`sharp_yuv`, `target_zensim`, or `analyzer` + `Preset::Auto`).
#[allow(clippy::large_enum_variant)]
enum StreamAccum {
    LosslessArgb {
        argb: Vec<u32>,
        has_alpha: bool,
        width: u32,
        total_rows: u32,
        descriptor: PixelFormat,
    },
    LossyYuv(LossyYuvWriter),
    PlanarYuv {
        y_bytes: Vec<u8>,
        u_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        alpha_plane: Option<Vec<u8>>,
        luma_w: usize,
        chroma_w: usize,
        width: u32,
        total_rows: u32,
        descriptor: PixelFormat,
    },
    Raw {
        pixels: Vec<u8>,
        layout: PixelLayout,
        force_opaque: bool,
        width: u32,
        total_rows: u32,
        descriptor: PixelFormat,
    },
}

/// Started row-level WebP encoder.
///
/// Accumulates pushed strips directly into native VP8 YUV 4:2:0 planes or
/// VP8L ARGB pixels (or native planar YCbCr via
/// [`RowEncoder::push_planar`](zencodec::encode::RowEncoder::push_planar))
/// and emits the WebP container on
/// [`RowEncoder::finish_output`](zencodec::encode::RowEncoder::finish_output),
/// reporting [`OutputTiming::AT_FINISH`](zencodec::encode::OutputTiming::AT_FINISH)
/// and [`InputRetention::FullFrame`](zencodec::encode::InputRetention::FullFrame).
pub struct WebpRowEncoder {
    encoder: WebpEncoder,
    declaration: zencodec::encode::EncodeDeclaration,
    plan: zencodec::encode::EncodePlan,
    stream: Option<StreamAccum>,
}

impl WebpRowEncoder {
    pub(super) fn new(
        encoder: WebpEncoder,
        declaration: zencodec::encode::EncodeDeclaration,
        plan: zencodec::encode::EncodePlan,
    ) -> Self {
        Self {
            encoder,
            declaration,
            plan,
            stream: None,
        }
    }
}

impl zencodec::encode::RowEncoder for WebpRowEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn plan(&self) -> &zencodec::encode::EncodePlan {
        &self.plan
    }

    fn preferred_strip_height(&self) -> u32 {
        match &self.encoder.inner_config {
            // Row pair for chroma subsampling (YUV420 processes 2 rows at a time)
            EncoderConfig::Lossy(_) => 2,
            // Lossless has no row-level preference
            EncoderConfig::Lossless(_) => 1,
        }
    }

    fn push_rows(&mut self, rows: PixelView<'_>) -> Result<(), At<zencodec::CodecError>> {
        let bad_rows = || {
            EncodeError::InvalidBufferSize(
                "rows do not match the declared canvas or prior strips".into(),
            )
        };
        let strip_h = rows.height();
        if let Some(pulse) = self.encoder.pulse.as_ref() {
            enough::Stop::check(pulse)
                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        }
        let previous = match &self.stream {
            Some(StreamAccum::LosslessArgb {
                width,
                total_rows,
                descriptor,
                ..
            }) => {
                if *width != rows.width() || descriptor != rows.format() {
                    return Err(zencodec::CodecError::of(at!(bad_rows())));
                }
                *total_rows
            }
            Some(StreamAccum::LossyYuv(writer)) => {
                if writer.w != rows.width() as usize || &writer.descriptor != rows.format() {
                    return Err(zencodec::CodecError::of(at!(bad_rows())));
                }
                writer.total_rows
            }
            Some(StreamAccum::Raw {
                width,
                total_rows,
                descriptor,
                ..
            }) => {
                if *width != rows.width() || descriptor != rows.format() {
                    return Err(zencodec::CodecError::of(at!(bad_rows())));
                }
                *total_rows
            }
            Some(StreamAccum::PlanarYuv { .. }) => {
                return Err(zencodec::CodecError::of(at!(
                    EncodeError::InvalidBufferSize(
                        "cannot mix push_rows and push_planar on the same RowEncoder".into(),
                    )
                )));
            }
            None => 0,
        };
        let total = previous
            .checked_add(strip_h)
            .ok_or_else(|| zencodec::CodecError::of(at!(bad_rows())))?;
        if rows.width() != self.declaration.width
            || total > self.declaration.height
            || &self.declaration.pixel_format != rows.format()
        {
            return Err(zencodec::CodecError::of(at!(bad_rows())));
        }
        if let Some(exact) = self.declaration.exact_depth {
            for y in 0..strip_h {
                let row_view = rows.sub_rows(y, 1).map_err(|error| {
                    zencodec::CodecError::of(
                        error
                            .at()
                            .at_crate(crate::at_crate_info())
                            .map_error(|_| bad_rows()),
                    )
                })?;
                let holds = exact.holds_for(&row_view).map_err(|e| {
                    zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(alloc::format!(
                        "{e}"
                    ))))
                })?;
                if !holds {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize(alloc::format!(
                            "row {} contradicted declared exact depth {exact:?}",
                            previous + y
                        ))
                    )));
                }
            }
        }
        if strip_h == 0 {
            return Ok(());
        }

        let w = self.declaration.width;
        let h = self.declaration.height;
        let desc = rows.format();

        // Lazily initialize the optimal bandwise accumulator on first non-empty strip.
        if self.stream.is_none() {
            if !supports_still_input(desc) {
                return Err(Self::reject(UnsupportedOperation::PixelFormat));
            }
            if self.encoder.inner_config.is_lossless() {
                let has_alpha = match u8_layout_info(desc) {
                    Some((layout, force_opaque)) => layout.has_alpha() && !force_opaque,
                    None => *desc == PixelFormat::RGBAF32_LINEAR,
                };
                let argb_bytes = u64::from(w) * u64::from(h) * 4;
                self.encoder.limits.check_memory(argb_bytes).map_err(|e| {
                    zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                        e.kind(),
                        alloc::format!("{e}")
                    )))
                })?;
                let alloc_pref = self.encoder.inner_config.to_params().alloc_pref;
                let argb: Vec<u32> = crate::decoder::alloc_util::alloc_zeroed_typed(
                    alloc_pref,
                    false,
                    (w as usize) * (h as usize),
                )
                .map_err(|e| zencodec::CodecError::of(crate::encoder::alloc_failed_error(e)))?;
                self.stream = Some(StreamAccum::LosslessArgb {
                    argb,
                    has_alpha,
                    width: w,
                    total_rows: 0,
                    descriptor: desc.clone(),
                });
            } else {
                let (resolved_inner, _) = operating_point::resolve_effort(
                    self.encoder.inner_config.clone(),
                    self.encoder.deferred_effort,
                    &ImageCharacteristics::new(w, h, desc.clone()),
                );
                if can_stream_lossy(&resolved_inner) {
                    let writer = LossyYuvWriter::new(
                        w,
                        h,
                        desc.clone(),
                        resolved_inner,
                        &self.encoder.limits,
                    )
                    .map_err(zencodec::CodecError::of)?;
                    self.stream = Some(StreamAccum::LossyYuv(writer));
                } else {
                    let (layout, force_opaque) = match u8_layout_info(desc) {
                        Some(pair) => pair,
                        None if *desc == PixelFormat::RGBF32_LINEAR => (PixelLayout::Rgb8, false),
                        None if *desc == PixelFormat::RGBAF32_LINEAR => (PixelLayout::Rgba8, false),
                        None if *desc == PixelFormat::GRAYF32_LINEAR => (PixelLayout::L8, false),
                        None => return Err(Self::reject(UnsupportedOperation::PixelFormat)),
                    };
                    let row_bytes = w as usize * layout.bytes_per_pixel();
                    let full_bytes = row_bytes
                        .checked_mul(h as usize)
                        .ok_or_else(|| zencodec::CodecError::of(at!(bad_rows())))?;
                    self.encoder
                        .limits
                        .check_memory(full_bytes as u64)
                        .map_err(|e| {
                            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                                e.kind(),
                                alloc::format!("{e}")
                            )))
                        })?;
                    let mut pixels = Vec::new();
                    pixels.try_reserve_exact(full_bytes).map_err(|_| {
                        zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                            zencodec::errors::LimitKind::Memory,
                            "row accumulation allocation failed".into()
                        )))
                    })?;
                    self.stream = Some(StreamAccum::Raw {
                        pixels,
                        layout,
                        force_opaque,
                        width: w,
                        total_rows: 0,
                        descriptor: desc.clone(),
                    });
                }
            }
        }

        match self.stream.as_mut().unwrap() {
            StreamAccum::LosslessArgb {
                argb,
                width,
                total_rows,
                ..
            } => {
                let ww = *width as usize;
                let y_base = *total_rows as usize;
                if let Some((layout, force_opaque)) = u8_layout_info(desc) {
                    for band in rows.bands() {
                        let y0 = y_base + band.start_y() as usize;
                        let bh = band.height() as usize;
                        crate::encoder::vp8l::write_layout_to_argb_rows(
                            band.as_bytes(),
                            band.stride_bytes(),
                            &mut argb[y0 * ww..(y0 + bh) * ww],
                            ww,
                            bh,
                            layout,
                            force_opaque,
                        );
                    }
                } else {
                    let input = pixels_to_webp_input(&rows)
                        .at()
                        .map_err(zencodec::CodecError::of)?;
                    crate::encoder::vp8l::write_layout_to_argb_rows(
                        &input.bytes,
                        input.stride_bytes,
                        &mut argb[y_base * ww..(y_base + strip_h as usize) * ww],
                        ww,
                        strip_h as usize,
                        input.layout,
                        input.force_opaque,
                    );
                }
                *total_rows = total;
            }
            StreamAccum::LossyYuv(writer) => {
                writer.push_view(&rows);
            }
            StreamAccum::Raw {
                pixels,
                layout,
                total_rows,
                ..
            } => {
                let input = pixels_to_webp_input(&rows)
                    .at()
                    .map_err(zencodec::CodecError::of)?;
                let row_bytes = w as usize * layout.bytes_per_pixel();
                for y in 0..strip_h as usize {
                    pixels.extend_from_slice(
                        &input.bytes[y * input.stride_bytes..y * input.stride_bytes + row_bytes],
                    );
                }
                *total_rows = total;
            }
            StreamAccum::PlanarYuv { .. } => unreachable!(),
        }
        Ok(())
    }

    fn push_planar(
        &mut self,
        planes: zenpixels::PlanarView<'_>,
    ) -> Result<(), At<zencodec::CodecError>> {
        if let Some(pulse) = self.encoder.pulse.as_ref() {
            enough::Stop::check(pulse)
                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        }
        match &self.encoder.inner_config {
            EncoderConfig::Lossless(_) => {
                return Err(Self::reject(UnsupportedOperation::PixelFormat));
            }
            EncoderConfig::Lossy(cfg) if cfg.target_zensim.is_some() => {
                return Err(zencodec::CodecError::of(at!(
                    EncodeError::TargetZensimUnsupportedLayout(PixelLayout::Yuv420)
                )));
            }
            EncoderConfig::Lossy(_) => {}
        }

        let (y_plane, cb_plane, cr_plane, alpha_plane_view) =
            crate::decoder::yuv::validate_yuv420_planar_view(&planes)
                .at()
                .map_err(zencodec::CodecError::of)?;

        let strip_h = planes.height();
        let has_alpha = alpha_plane_view.is_some();
        let previous = match &self.stream {
            Some(StreamAccum::PlanarYuv {
                width,
                total_rows,
                alpha_plane,
                ..
            }) => {
                if *width != planes.width() || alpha_plane.is_some() != has_alpha {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize(
                            "planar strip width or alpha plane presence does not match prior strips"
                                .into()
                        )
                    )));
                }
                *total_rows
            }
            Some(_) => {
                return Err(zencodec::CodecError::of(at!(
                    EncodeError::InvalidBufferSize(
                        "cannot mix push_planar and push_rows on the same RowEncoder".into(),
                    )
                )));
            }
            None => 0,
        };

        let total = previous.checked_add(strip_h).ok_or_else(|| {
            zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                "planar strip row count overflow".into()
            )))
        })?;
        if planes.width() != self.declaration.width || total > self.declaration.height {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "planar strip does not match declared canvas dimensions".into()
                )
            )));
        }
        if strip_h == 0 {
            return Ok(());
        }
        if total < self.declaration.height && strip_h % 2 != 0 {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "non-final 4:2:0 planar strip height must be even".into()
                )
            )));
        }

        let w = self.declaration.width;
        let h = self.declaration.height;
        if self.stream.is_none() {
            let ww = w as usize;
            let hh = h as usize;
            let mb_w = ww.div_ceil(16);
            let mb_h = hh.div_ceil(16);
            let luma_w = mb_w * 16;
            let chroma_w = mb_w * 8;
            let y_size = luma_w * mb_h * 16;
            let uv_size = chroma_w * mb_h * 8;
            let alpha_size = if has_alpha { ww * hh } else { 0 };
            self.encoder
                .limits
                .check_memory((y_size + 2 * uv_size + alpha_size) as u64)
                .map_err(|e| {
                    zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                        e.kind(),
                        alloc::format!("{e}")
                    )))
                })?;
            let alloc_pref = self.encoder.inner_config.to_params().alloc_pref;
            let y_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, y_size)
                .map_err(|e| zencodec::CodecError::of(crate::encoder::alloc_failed_error(e)))?;
            let u_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
                .map_err(|e| zencodec::CodecError::of(crate::encoder::alloc_failed_error(e)))?;
            let v_bytes = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, uv_size)
                .map_err(|e| zencodec::CodecError::of(crate::encoder::alloc_failed_error(e)))?;
            let alpha_plane = if has_alpha {
                Some(
                    crate::decoder::alloc_util::alloc_zeroed(alloc_pref, false, alpha_size)
                        .map_err(|e| {
                            zencodec::CodecError::of(crate::encoder::alloc_failed_error(e))
                        })?,
                )
            } else {
                None
            };
            let target_layout = if has_alpha {
                SampleLayout::RGBA8
            } else {
                SampleLayout::RGB8
            };
            let target_alpha = if has_alpha {
                AlphaMode::Straight
            } else {
                AlphaMode::None
            };
            let descriptor = planes
                .color()
                .and_then(|c| {
                    PixelFormat::new(target_layout, c.clone().with_alpha(target_alpha)).ok()
                })
                .unwrap_or_else(|| self.declaration.pixel_format.clone());
            self.stream = Some(StreamAccum::PlanarYuv {
                y_bytes,
                u_bytes,
                v_bytes,
                alpha_plane,
                luma_w,
                chroma_w,
                width: w,
                total_rows: 0,
                descriptor,
            });
        }

        let Some(StreamAccum::PlanarYuv {
            y_bytes,
            u_bytes,
            v_bytes,
            alpha_plane,
            luma_w,
            chroma_w,
            total_rows,
            ..
        }) = self.stream.as_mut()
        else {
            unreachable!()
        };

        crate::decoder::yuv::copy_planar_strip_into_mb_planes(
            &y_plane,
            &cb_plane,
            &cr_plane,
            alpha_plane_view.as_ref(),
            *total_rows as usize,
            y_bytes,
            u_bytes,
            v_bytes,
            alpha_plane.as_deref_mut(),
            *luma_w,
            *chroma_w,
        );
        *total_rows = total;
        Ok(())
    }

    fn finish_output(
        mut self,
    ) -> Result<zencodec::output_patch::OutputFinish<EncodeOutput>, At<zencodec::CodecError>> {
        let stream = self.stream.take().ok_or_else(|| {
            zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize("no rows pushed".into())))
        })?;

        let mut out = Vec::new();
        match stream {
            StreamAccum::LosslessArgb {
                argb,
                has_alpha,
                width,
                total_rows,
                descriptor,
            } => {
                if total_rows != self.declaration.height {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize("incomplete declared canvas".into())
                    )));
                }
                self.encoder
                    .do_encode_prepared_argb_into(
                        argb,
                        width,
                        total_rows,
                        has_alpha,
                        &descriptor,
                        &mut out,
                    )
                    .map_err(zencodec::CodecError::of)?;
            }
            StreamAccum::LossyYuv(writer) => {
                if writer.total_rows != self.declaration.height {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize("incomplete declared canvas".into())
                    )));
                }
                let w = writer.w as u32;
                let h = writer.h as u32;
                let (y, u, v, alpha, resolved_inner, descriptor) = writer.finish();
                self.encoder
                    .do_encode_prepared_yuv_into(
                        y,
                        u,
                        v,
                        alpha,
                        w,
                        h,
                        &descriptor,
                        Some(resolved_inner),
                        &mut out,
                    )
                    .map_err(zencodec::CodecError::of)?;
            }
            StreamAccum::PlanarYuv {
                mut y_bytes,
                mut u_bytes,
                mut v_bytes,
                alpha_plane,
                width,
                total_rows,
                descriptor,
                ..
            } => {
                if total_rows != self.declaration.height {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize("incomplete declared canvas".into())
                    )));
                }
                crate::decoder::yuv::pad_yuv_mb_edges(
                    &mut y_bytes,
                    &mut u_bytes,
                    &mut v_bytes,
                    width as usize,
                    total_rows as usize,
                );
                self.encoder
                    .do_encode_prepared_yuv_into(
                        y_bytes,
                        u_bytes,
                        v_bytes,
                        alpha_plane,
                        width,
                        total_rows,
                        &descriptor,
                        None,
                        &mut out,
                    )
                    .map_err(zencodec::CodecError::of)?;
            }
            StreamAccum::Raw {
                pixels,
                layout,
                force_opaque,
                width,
                total_rows,
                descriptor,
            } => {
                if total_rows != self.declaration.height {
                    return Err(zencodec::CodecError::of(at!(
                        EncodeError::InvalidBufferSize("incomplete declared canvas".into())
                    )));
                }
                let stride_bytes = width as usize * layout.bytes_per_pixel();
                self.encoder
                    .do_encode_into(
                        &pixels,
                        layout,
                        width,
                        total_rows,
                        stride_bytes,
                        force_opaque,
                        &descriptor,
                        &mut out,
                    )
                    .map_err(zencodec::CodecError::of)?;
            }
        }
        Ok(zencodec::output_patch::OutputFinish::forward(
            EncodeOutput::new(out, ImageFormat::WebP),
        ))
    }
}
