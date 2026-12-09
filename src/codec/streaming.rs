//! Streaming (strip-by-strip) WebP decoder adapters.

use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::ImageInfo;
use zencodec::decode::DecodeOutput;
use zenpixels::{ChannelOrder, PixelBuf, PixelFormat, PixelView};

use super::color::decode_color_error;
use crate::DecodeError;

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
    pub(super) fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        bpp: usize,
        preferred: &[PixelFormat],
        info: ImageInfo,
        dither_strength: u8,
        alloc_pref: crate::decoder::alloc_util::AllocPreference,
    ) -> Result<Self, At<DecodeError>> {
        Vp8StreamingDecoder::new(
            vp8_data,
            alpha_plane,
            bpp,
            preferred,
            info,
            dither_strength,
            alloc_pref,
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

    pub(super) fn dimensions(&self) -> (u32, u32) {
        match &self.inner {
            WebpStreamingInner::Native(s) => (s.width, s.height),
            WebpStreamingInner::Full(full) => (full.pixels.width(), full.pixels.height()),
        }
    }

    pub(super) fn descriptor(&self) -> &PixelFormat {
        match &self.inner {
            WebpStreamingInner::Native(s) => &s.descriptor,
            WebpStreamingInner::Full(full) => full.pixels.format(),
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
    /// Reusable strip buffer for RGB/RGBA output.
    strip_buf: Vec<u8>,
    /// Current MB row index (0-based, incremented after each next_batch).
    current_mby: usize,
    /// Total MB row count.
    mbheight: usize,
    /// Visible pixel width.
    width: u32,
    /// Visible pixel height.
    height: u32,
    /// Bytes per pixel (3 for RGB, 4 for RGBA).
    bpp: usize,
    /// Pixel descriptor for the output.
    descriptor: PixelFormat,
    /// Image info for the trait.
    info: Arc<ImageInfo>,
    origin: zenpixels::ColorOrigin,
    /// Decoded alpha plane (if VP8X with alpha). Applied per-strip.
    alpha_plane: Option<Vec<u8>>,
}

impl Vp8StreamingDecoder {
    /// Construct a streaming decoder from parsed VP8 data.
    ///
    /// `vp8_data` is the raw VP8 bitstream (after container parsing).
    /// `alpha_data` is the optional alpha chunk (already decompressed into a plane).
    pub(super) fn new(
        vp8_data: &[u8],
        alpha_plane: Option<Vec<u8>>,
        bpp: usize,
        preferred: &[PixelFormat],
        info: ImageInfo,
        dither_strength: u8,
        alloc_pref: crate::decoder::alloc_util::AllocPreference,
    ) -> Result<Self, At<DecodeError>> {
        let mut ctx =
            crate::decoder::vp8v2::DecoderContext::new().with_dithering_strength(dither_strength);
        // Set the allocation-fallibility policy BEFORE `read_frame_header`,
        // which triggers `ensure_capacity` (the untrusted-sized VP8 row cache).
        ctx.set_alloc_pref(alloc_pref);
        ctx.read_frame_header(vp8_data).at()?;

        let width = ctx.width();
        let height = ctx.height();
        let mbheight = usize::from(ctx.mbheight());
        let extra_y_rows = ctx.extra_y_rows();

        // Check that extra_y_rows >= 2 for streaming (fancy upsampling)
        if extra_y_rows < 2 {
            // Fallback: for no-filter case, streaming is not supported.
            // This is extremely rare (very high quality / filter disabled).
            return Err(at!(DecodeError::UnsupportedFeature(
                "streaming decode requires filter (extra_y_rows >= 2)".into(),
            )));
        }

        ctx.init_streaming_uv_buffers();

        // Determine output format
        let has_alpha = alpha_plane.is_some();
        let effective_bpp = if has_alpha { 4 } else { bpp };
        let mut descriptor = if has_alpha || effective_bpp == 4 {
            PixelFormat::RGBA8_SRGB
        } else {
            PixelFormat::RGB8_SRGB
        };

        // Apply BGRA negotiation
        if !preferred.is_empty()
            && preferred.contains(&PixelFormat::BGRA8_SRGB)
            && descriptor == PixelFormat::RGBA8_SRGB
        {
            descriptor = PixelFormat::BGRA8_SRGB;
        }

        descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
            descriptor.layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)?;

        // Max strip rows: last MB row may emit extra_y_rows + 16 rows.
        // For the first row of a single-row image, it's 16.
        let max_strip_rows = if mbheight == 1 { 16 } else { extra_y_rows + 16 };
        // One strip's worth of output, sized from the (untrusted) header width →
        // fallible by default. Guard the size against overflow from malicious
        // dimensions before allocating.
        let strip_buf_size = usize::from(width)
            .checked_mul(max_strip_rows)
            .and_then(|n| n.checked_mul(effective_bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let strip_buf = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, strip_buf_size)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;

        Ok(Self {
            ctx,
            strip_buf,
            current_mby: 0,
            mbheight,
            width: u32::from(width),
            height: u32::from(height),
            bpp: effective_bpp,
            descriptor,
            origin: info.source_color.color_origin(),
            info: Arc::new(info),
            alpha_plane,
        })
    }
}

impl zencodec::decode::StreamingDecode for Vp8StreamingDecoder {
    type Error = At<zencodec::CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, At<zencodec::CodecError>> {
        if self.current_mby >= self.mbheight {
            return Ok(None);
        }

        let mby = self.current_mby;
        let (y_start, num_rows) = self
            .ctx
            .decode_strip_mb_row(mby, &mut self.strip_buf, self.bpp)
            .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;

        self.current_mby += 1;

        if num_rows == 0 {
            return Ok(None);
        }

        let width = self.width as usize;
        let row_bytes = width * self.bpp;
        let strip_bytes = num_rows * row_bytes;

        // Apply alpha plane if present
        if let Some(ref alpha) = self.alpha_plane
            && self.bpp == 4
        {
            let fw = width;
            for row in 0..num_rows {
                let img_y = y_start + row;
                if img_y >= self.height as usize {
                    break;
                }
                for x in 0..fw {
                    let alpha_index = img_y * fw + x;
                    let strip_index = row * row_bytes + x * 4 + 3;
                    if alpha_index < alpha.len() && strip_index < self.strip_buf.len() {
                        self.strip_buf[strip_index] = alpha[alpha_index];
                    }
                }
            }
        }

        // Apply RGBA→BGRA swizzle if negotiated
        if self.descriptor.layout().order() == ChannelOrder::Bgra {
            let strip_data = &mut self.strip_buf[..strip_bytes];
            let _ = crate::packed_pixels::rgba_to_bgra_inplace(strip_data);
        }

        let slice = PixelView::new(
            &self.strip_buf[..strip_bytes],
            self.width,
            num_rows as u32,
            row_bytes,
            &self.descriptor,
        )
        .map_err(|error| {
            zencodec::CodecError::of(
                error
                    .at()
                    .at_crate(crate::at_crate_info())
                    .map_error(|_| DecodeError::InvalidParameter("strip slice mismatch".into())),
            )
        })?;

        Ok(Some((y_start as u32, slice.with_origin(&self.origin))))
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }
}
