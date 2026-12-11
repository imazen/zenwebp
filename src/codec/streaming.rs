//! Streaming (strip-by-strip) WebP decoder adapters.

use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::ImageInfo;
use zencodec::decode::DecodeOutput;
use zenpixels::{PixelBuf, PixelFormat, PixelView};

use crate::DecodeError;
use crate::decoder::vp8v2::OutputFormat;

// ── Streaming Decoder ─────────────────────────────────────────────────────

/// WebP scanline-batch decoder. Native lossy VP8 uses macroblock-row strips;
/// VP8L, animation first frames and settings requiring a full decode yield one
/// full-image batch. Both paths preserve the one-shot pixels and metadata.
pub struct WebpStreamingDecoder {
    pub(super) inner: WebpStreamingInner,
}

pub(super) enum WebpStreamingInner {
    Native(alloc::boxed::Box<Vp8StreamingDecoder>),
    Full(alloc::boxed::Box<FullImageStream>),
}

pub(super) struct FullImageStream {
    pixels: PixelBuf,
    info: ImageInfo,
    emitted: bool,
}

impl WebpStreamingDecoder {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        output_format: OutputFormat,
        descriptor: PixelFormat,
        info: ImageInfo,
        dither_strength: u8,
        limits: &crate::Limits,
        pulse: Option<how_far::SharedPulse>,
        crop_rect: Option<[u32; 4]>,
    ) -> Result<Self, At<DecodeError>> {
        Vp8StreamingDecoder::new(
            vp8_data,
            alpha_plane,
            output_format,
            descriptor,
            info,
            dither_strength,
            limits,
            pulse,
            crop_rect,
        )
        .map(|native| Self {
            inner: WebpStreamingInner::Native(alloc::boxed::Box::new(native)),
        })
    }

    pub(super) fn from_output(output: DecodeOutput) -> Self {
        let (pixels, details) = output.into_parts();
        Self {
            inner: WebpStreamingInner::Full(alloc::boxed::Box::new(FullImageStream {
                pixels,
                info: details.info,
                emitted: false,
            })),
        }
    }
}

impl zencodec::decode::StreamingDecode for WebpStreamingDecoder {
    type Error = At<zencodec::CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, Self::Error> {
        match &mut self.inner {
            WebpStreamingInner::Native(native) => native.next_batch(),
            WebpStreamingInner::Full(full) => {
                if full.emitted {
                    return Ok(None);
                }
                full.emitted = true;
                Ok(Some((0, full.pixels.as_view())))
            }
        }
    }

    fn info(&self) -> &ImageInfo {
        match &self.inner {
            WebpStreamingInner::Native(native) => native.info(),
            WebpStreamingInner::Full(full) => &full.info,
        }
    }
}

pub(super) struct Vp8StreamingDecoder {
    /// VP8 decoder context (owns row cache and decode state).
    ctx: crate::decoder::vp8v2::DecoderContext,
    /// Reusable strip buffer for RGB/RGBA/BGRA output.
    strip_buf: Vec<u8>,
    /// Current MB row index (0-based, incremented after each next_batch).
    current_mby: usize,
    /// Total MB row count.
    mbheight: usize,
    /// Visible pixel width.
    width: u32,
    /// Visible pixel height.
    height: u32,
    /// Direct VP8 output pixel format (eliminates post-decode channel swizzles).
    output_format: OutputFormat,
    /// Pixel descriptor for the output.
    descriptor: PixelFormat,
    /// Image info for the trait.
    info: Arc<ImageInfo>,
    origin: zenpixels::ColorOrigin,
    /// Decoded alpha plane (if VP8X with alpha). Applied per-strip.
    alpha_plane: Option<Vec<u8>>,
    /// Cooperative cancellation and row progress reporting.
    pulse: Option<how_far::SharedPulse>,
    /// Optional source-coordinate crop `[x, y, w, h]`. Enables vertical
    /// early-stop once `y + h` has been decoded.
    crop_rect: Option<[u32; 4]>,
}

impl Vp8StreamingDecoder {
    /// Construct a streaming decoder from parsed VP8 data.
    ///
    /// `vp8_data` is the raw VP8 bitstream (after container parsing).
    /// `alpha_plane` is the optional unfiltered alpha plane (`width * height` bytes).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        output_format: OutputFormat,
        descriptor: PixelFormat,
        mut info: ImageInfo,
        dither_strength: u8,
        limits: &crate::Limits,
        pulse: Option<how_far::SharedPulse>,
        crop_rect: Option<[u32; 4]>,
    ) -> Result<Self, At<DecodeError>> {
        let mut ctx =
            crate::decoder::vp8v2::DecoderContext::new().with_dithering_strength(dither_strength);
        // Set the allocation-fallibility policy BEFORE `read_frame_header`,
        // which triggers `ensure_capacity` (the untrusted-sized VP8 row cache).
        ctx.set_alloc_pref(limits.alloc_pref);
        ctx.read_frame_header(vp8_data).at()?;

        let width = ctx.width();
        let height = ctx.height();
        if u32::from(width) != info.width || u32::from(height) != info.height {
            return Err(at!(DecodeError::InvalidParameter(
                "VP8 frame dimensions do not match container header".into(),
            )));
        }
        let mbheight = usize::from(ctx.mbheight());
        let extra_y_rows = ctx.extra_y_rows();

        // Check that extra_y_rows >= 2 for streaming (fancy upsampling)
        if extra_y_rows < 2 {
            return Err(at!(DecodeError::UnsupportedFeature(
                "streaming decode requires filter (extra_y_rows >= 2)".into(),
            )));
        }

        let effective_bpp = output_format.bpp();
        // Max strip rows: last MB row may emit extra_y_rows + 16 rows.
        // For the first row of a single-row image, it's 16.
        let max_strip_rows = if mbheight == 1 { 16 } else { extra_y_rows + 16 };
        let strip_buf_size = usize::from(width)
            .checked_mul(max_strip_rows)
            .and_then(|n| n.checked_mul(effective_bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;

        let alpha_bytes = alpha_plane.as_ref().map_or(0, Vec::len);
        let row_cache_bytes = usize::from(width).div_ceil(16) * 16 * (extra_y_rows + 16) * 3 / 2;
        limits
            .check_memory(
                strip_buf_size
                    .saturating_add(alpha_bytes)
                    .saturating_add(row_cache_bytes),
            )
            .at()?;

        ctx.init_streaming_uv_buffers();

        let strip_buf =
            crate::decoder::alloc_util::alloc_zeroed(limits.alloc_pref, true, strip_buf_size)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;

        let report_rows = crop_rect.map_or(u32::from(height), |[_, _, _, ch]| ch);
        if let Some([_, _, cw, ch]) = crop_rect {
            info.width = cw;
            info.height = ch;
        }

        if let Some(ref p) = pulse
            && how_far::Report::may_report(p)
        {
            crate::pulse::declare_total(p, u64::from(report_rows));
        }

        Ok(Self {
            ctx,
            strip_buf,
            current_mby: 0,
            mbheight,
            width: u32::from(width),
            height: u32::from(height),
            output_format,
            descriptor,
            origin: info.source_color.color_origin(),
            info: Arc::new(info),
            alpha_plane,
            pulse,
            crop_rect,
        })
    }
}

impl zencodec::decode::StreamingDecode for Vp8StreamingDecoder {
    type Error = At<zencodec::CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, At<zencodec::CodecError>> {
        let width = self.width as usize;
        let bpp = self.output_format.bpp();
        let row_bytes = width * bpp;

        while self.current_mby < self.mbheight {
            if let Some(ref p) = self.pulse {
                enough::Stop::check(p)
                    .map_err(|r| zencodec::CodecError::of(at!(DecodeError::Cancelled(r))))?;
            }

            let mby = self.current_mby;
            let (y_start, num_rows) = self
                .ctx
                .decode_strip_mb_row(mby, &mut self.strip_buf, row_bytes, self.output_format)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;

            self.current_mby += 1;

            if num_rows == 0 {
                return Ok(None);
            }

            // Apply alpha plane directly into target alpha byte (3 for RGBA/BGRA, 0 for ARGB).
            if let Some(ref alpha) = self.alpha_plane
                && let Some(a_off) = self.output_format.alpha_offset()
            {
                let fw = width;
                for row in 0..num_rows {
                    let img_y = y_start + row;
                    if img_y >= self.height as usize {
                        break;
                    }
                    let a_row = &alpha[img_y * fw..img_y * fw + fw];
                    let dst_row = &mut self.strip_buf[row * row_bytes..(row + 1) * row_bytes];
                    for (px, &a) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(a_row.iter()) {
                        px[a_off] = a;
                    }
                }
            }

            if let Some([cx, cy, cw, ch]) = self.crop_rect {
                let crop_y0 = cy as usize;
                let crop_y1 = (cy + ch) as usize;
                let y_lo = y_start.max(crop_y0);
                let y_hi = (y_start + num_rows).min(crop_y1);
                if y_hi <= y_lo {
                    if y_start + num_rows >= crop_y1 {
                        self.current_mby = self.mbheight;
                        return Ok(None);
                    }
                    continue;
                }
                let out_rows = y_hi - y_lo;
                let out_y = (y_lo - crop_y0) as u32;
                let out_row_bytes = cw as usize * bpp;
                let x_byte_off = cx as usize * bpp;
                let src_row_base = y_lo - y_start;
                for r in 0..out_rows {
                    let src_start = (src_row_base + r) * row_bytes + x_byte_off;
                    let dst_start = r * out_row_bytes;
                    if src_start != dst_start {
                        self.strip_buf
                            .copy_within(src_start..src_start + out_row_bytes, dst_start);
                    }
                }
                if y_hi >= crop_y1 {
                    // Early-stop: skip all remaining VP8 macroblock rows below crop bottom.
                    self.current_mby = self.mbheight;
                }
                if let Some(ref p) = self.pulse
                    && how_far::Report::may_report(p)
                {
                    how_far::Report::advance(p, out_rows as u64);
                }
                let strip_bytes = out_rows * out_row_bytes;
                let slice = PixelView::new(
                    &self.strip_buf[..strip_bytes],
                    cw,
                    out_rows as u32,
                    out_row_bytes,
                    &self.descriptor,
                )
                .map_err(|error| {
                    zencodec::CodecError::of(error.at().at_crate(crate::at_crate_info()).map_error(
                        |_| DecodeError::InvalidParameter("strip slice mismatch".into()),
                    ))
                })?;
                return Ok(Some((out_y, slice.with_origin(&self.origin))));
            }

            if let Some(ref p) = self.pulse
                && how_far::Report::may_report(p)
            {
                how_far::Report::advance(p, num_rows as u64);
            }

            let strip_bytes = num_rows * row_bytes;
            let slice =
                PixelView::new(
                    &self.strip_buf[..strip_bytes],
                    self.width,
                    num_rows as u32,
                    row_bytes,
                    &self.descriptor,
                )
                .map_err(|error| {
                    zencodec::CodecError::of(error.at().at_crate(crate::at_crate_info()).map_error(
                        |_| DecodeError::InvalidParameter("strip slice mismatch".into()),
                    ))
                })?;

            return Ok(Some((y_start as u32, slice.with_origin(&self.origin))));
        }

        Ok(None)
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }
}
