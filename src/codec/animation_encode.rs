//! WebP animation frame encoder adapter.

use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::encode::EncodeOutput;
use zencodec::estimate::ImageCharacteristics;
use zencodec::{ImageFormat, ResourceLimits, UnsupportedOperation};
use zenpixels::{AlphaMode, ChannelOrder, ColorSpace, PixelView, SampleType};

use super::AnimationStops;
use super::color::resolve_webp_icc;
use super::operating_point;
use crate::encoder::config::EncoderConfig;
use crate::mux::{AnimationConfig, AnimationEncoder, MuxError};
use crate::{EncodeError, PixelLayout};

// ── Full Frame Encoder ──────────────────────────────────────────────────────

/// Animation WebP full-frame encoder.
///
/// The animation encoder is created lazily on the first frame push
/// (to determine canvas dimensions).
pub struct WebpAnimationFrameEncoder {
    pub(super) inner_config: EncoderConfig,
    pub(super) deferred_effort: Option<operating_point::DeferredEffort>,
    pub(super) anim_enc: Option<AnimationEncoder>,
    pub(super) begun: bool,
    pub(super) declared_frame_count: Option<u32>,
    pub(super) declared_descriptor: Option<zenpixels::PixelFormat>,
    pub(super) cumulative_ms: u32,
    pub(super) timing: zencodec::animation::TimingQuantizer,
    pub(super) last_frame_duration_ms: u32,
    pub(super) canvas_size: Option<(u32, u32)>,
    pub(super) loop_count: crate::decoder::LoopCount,
    pub(super) limits: ResourceLimits,
    /// The job's pulse: checked with each call's pulse; one unit per accepted
    /// frame.
    pub(super) pulse: Option<how_far::SharedPulse>,
    pub(super) icc: Option<Arc<[u8]>>,
    pub(super) exif: Option<Arc<[u8]>>,
    pub(super) xmp: Option<Arc<[u8]>>,
    pub(super) cicp: Option<zencodec::Cicp>,
    pub(super) color_policy: zencodec::ColorEmitPolicy,
    pub(super) frames: u32,
    pub(super) accumulated_pixels: u64,
    pub(super) frame_color: Option<ColorSpace>,
    pub(super) failed: bool,
    /// Reusable scratch buffer for packing padded or banded frames across pushes.
    pub(super) pack_scratch: Vec<u8>,
}

/// Channel-stripping conversion applied while packing animation frames.
#[derive(Clone, Copy)]
enum StripMode {
    /// 4bpp RGBA/RGBX -> 3bpp RGB (drop byte 3).
    RgbaToRgb,
    /// 4bpp BGRA/BGRX -> 3bpp RGB (swap B↔R and drop byte 3).
    BgraToRgb,
    /// 2bpp GrayAlpha with `AlphaMode::Opaque` -> 1bpp Gray (drop byte 1).
    GrayAlphaToGray,
}

impl StripMode {
    const fn src_bpp(self) -> usize {
        match self {
            Self::RgbaToRgb | Self::BgraToRgb => 4,
            Self::GrayAlphaToGray => 2,
        }
    }
}

/// Validate an animation frame's pixel format and resolve its target WebP
/// [`PixelLayout`] plus any required alpha/padding strip conversion.
fn resolve_animation_pixel_format(
    desc: &zenpixels::PixelFormat,
) -> Option<(PixelLayout, Option<StripMode>)> {
    let order = desc.layout().order();
    let is_padded_4bpp = matches!(order, ChannelOrder::Rgbx | ChannelOrder::Bgrx);
    if desc.layout().sample() != SampleType::U8
        || !desc.layout().packing().is_full()
        || desc.range().unwrap_or(zenpixels::SignalRange::Full) != zenpixels::SignalRange::Full
        || matches!(desc.color().alpha(), AlphaMode::Premultiplied)
        || (!is_padded_4bpp && desc.color().alpha() == AlphaMode::Undefined)
    {
        return None;
    }
    let opaque = desc.color().alpha() == AlphaMode::Opaque;
    match order {
        ChannelOrder::Rgb => Some((PixelLayout::Rgb8, None)),
        ChannelOrder::Rgbx => Some((PixelLayout::Rgb8, Some(StripMode::RgbaToRgb))),
        ChannelOrder::Bgrx => Some((PixelLayout::Rgb8, Some(StripMode::BgraToRgb))),
        ChannelOrder::Rgba if opaque => Some((PixelLayout::Rgb8, Some(StripMode::RgbaToRgb))),
        ChannelOrder::Rgba => Some((PixelLayout::Rgba8, None)),
        ChannelOrder::Bgra if opaque => Some((PixelLayout::Rgb8, Some(StripMode::BgraToRgb))),
        ChannelOrder::Bgra => Some((PixelLayout::Bgra8, None)),
        ChannelOrder::Gray => Some((PixelLayout::L8, None)),
        ChannelOrder::GrayAlpha if opaque => {
            Some((PixelLayout::L8, Some(StripMode::GrayAlphaToGray)))
        }
        ChannelOrder::GrayAlpha => Some((PixelLayout::La8, None)),
        _ => None,
    }
}

/// Convert a [`MuxError`] to an [`EncodeError`].
fn mux_to_encode_err(e: MuxError) -> EncodeError {
    use alloc::string::ToString;
    match e {
        MuxError::EncodeError(e) => e,
        MuxError::InvalidDimensions { .. } => EncodeError::InvalidDimensions,
        other => EncodeError::InvalidBufferSize(other.to_string()),
    }
}

impl WebpAnimationFrameEncoder {
    fn ensure_encoder(
        &mut self,
        frame_w: u32,
        frame_h: u32,
        layout: PixelLayout,
        pixels: &PixelView<'_>,
    ) -> Result<(), At<EncodeError>> {
        let (cw, ch) = self.canvas_size.unwrap_or((frame_w, frame_h));
        if (cw, ch) != (frame_w, frame_h) {
            return Err(at!(EncodeError::InvalidDimensions));
        }
        if self.anim_enc.is_none() {
            let config = AnimationConfig {
                loop_count: self.loop_count,
                ..AnimationConfig::default()
            };
            let mut enc = AnimationEncoder::new(cw, ch, config)
                .at()
                .map_err_at(mux_to_encode_err)?;
            if let Some(icc) = resolve_webp_icc(
                pixels.format(),
                self.icc.as_ref(),
                self.cicp,
                self.color_policy,
                layout.has_alpha(),
            )? {
                enc.icc_profile(icc.into_owned());
            }
            if let Some(exif) = &self.exif {
                enc.exif(exif.to_vec());
            }
            if let Some(xmp) = &self.xmp {
                enc.xmp(xmp.to_vec());
            }
            self.canvas_size = Some((cw, ch));
            self.anim_enc = Some(enc);
        }
        Ok(())
    }

    fn push_frame_ms(
        &mut self,
        pixels: PixelView<'_>,
        duration_ms: u32,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), At<zencodec::CodecError>> {
        use zencodec::encode::AnimationFrameEncoder;
        if self.failed {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize("animation encoder has failed".into())
            )));
        }
        if duration_ms > 0x00ff_ffff {
            return Err(Self::reject(UnsupportedOperation::AnimationTiming));
        }
        let next_ms = self
            .cumulative_ms
            .checked_add(duration_ms)
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        let job = self.pulse.clone();
        let stops = AnimationStops {
            job: job.as_ref().map(|p| p as &dyn enough::Stop),
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        enough::Stop::check(&stops)
            .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        let frames = self
            .frames
            .checked_add(1)
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        if let Some(declared) = self.declared_frame_count
            && frames > declared
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(alloc::format!(
                    "frame {frames} exceeds declared frame_count {declared}"
                ))
            )));
        }
        let frame_pixels = u64::from(pixels.width()).saturating_mul(u64::from(pixels.height()));
        let next_pixels = self
            .accumulated_pixels
            .checked_add(frame_pixels)
            .ok_or_else(|| {
                super::wrap_limit_error(zencodec::LimitExceeded::TotalPixels {
                    actual: u64::MAX,
                    max: self.limits.max_total_pixels.unwrap_or(u64::MAX),
                })
            })?;
        self.limits
            .check_frames(frames)
            .and_then(|_| {
                self.limits
                    .check_dimensions(pixels.width(), pixels.height())
            })
            .and_then(|_| self.limits.check_animation_ms(u64::from(next_ms)))
            .and_then(|_| self.limits.check_total_pixels(next_pixels))
            .map_err(super::wrap_limit_error)?;
        if self
            .canvas_size
            .is_some_and(|size| size != (pixels.width(), pixels.height()))
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidDimensions
            )));
        }
        let desc = pixels.format();
        if let Some(ref declared) = self.declared_descriptor
            && desc != declared
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "animation frame pixel format does not match begin() declaration".into()
                )
            )));
        }
        let (layout, strip_mode) = resolve_animation_pixel_format(desc)
            .ok_or_else(|| Self::reject(UnsupportedOperation::PixelFormat))?;
        if self.frame_color.as_ref().is_some_and(|previous| {
            previous.clone().with_alpha(AlphaMode::None)
                != desc.color().clone().with_alpha(AlphaMode::None)
        }) {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(
                    "animation frames must share one color interpretation".into()
                )
            )));
        }
        let (w, h) = (pixels.width(), pixels.height());

        let retained = self
            .anim_enc
            .as_ref()
            .map_or(0, AnimationEncoder::retained_bytes);
        let mut chars = ImageCharacteristics::new(w, h, desc.clone());
        if let Some(fc) = self.declared_frame_count {
            chars = chars.with_frame_count(fc);
        }
        let (inner, _) = operating_point::resolve_effort(
            self.inner_config.clone(),
            self.deferred_effort,
            &chars,
        );
        let estimate =
            crate::heuristics::estimate_encode(w, h, layout.bytes_per_pixel() as u8, &inner);
        let memory = estimate
            .peak_memory_bytes
            .saturating_add(u64::from(w) * u64::from(h) * 8)
            .saturating_add(retained);
        self.limits.check_memory(memory).map_err(|e| {
            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )))
        })?;
        // AnimationEncoder::add_frame assumes tightly-packed rows
        // (stride == width). Pack into reusable `self.pack_scratch` when
        // stripping padded/opaque channels or when rows are strided / multi-band.
        let bpp = layout.bytes_per_pixel();
        let w_usize = w as usize;
        let h_usize = h as usize;
        let dst_stride_bytes = w_usize
            .checked_mul(bpp)
            .ok_or_else(|| zencodec::CodecError::of(at!(EncodeError::InvalidDimensions)))?;
        let tight_bytes = if strip_mode.is_some() {
            None
        } else {
            pixels
                .as_strided()
                .and_then(|(bytes, stride)| (stride == dst_stride_bytes).then_some(bytes))
        };
        if tight_bytes.is_none() {
            let needed = dst_stride_bytes
                .checked_mul(h_usize)
                .ok_or_else(|| zencodec::CodecError::of(at!(EncodeError::InvalidDimensions)))?;
            self.pack_scratch.clear();
            if self.pack_scratch.capacity() < needed {
                self.pack_scratch.try_reserve_exact(needed).map_err(|_| {
                    zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                        "animation allocation failed".into()
                    )))
                })?;
            }
            if let Some(mode) = strip_mode {
                self.pack_scratch.resize(needed, 0);
                if w_usize > 0 && h_usize > 0 {
                    let map_err = |_| {
                        zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                            "animation padded/opaque row strip failed".into()
                        )))
                    };
                    if let Some((src, src_stride)) = pixels.as_strided() {
                        // Process in 64-row strips so garb uses single-dispatch strided
                        // SIMD while cooperative cancellation stays responsive.
                        const STRIP_ROWS: usize = 64;
                        let mut y0 = 0usize;
                        while y0 < h_usize {
                            enough::Stop::check(&stops)
                                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                            let rows = (h_usize - y0).min(STRIP_ROWS);
                            let src_slice = &src[y0 * src_stride..];
                            let dst_slice = &mut self.pack_scratch
                                [y0 * dst_stride_bytes..(y0 + rows) * dst_stride_bytes];
                            match mode {
                                StripMode::RgbaToRgb => garb::bytes::rgba_to_rgb_strided(
                                    src_slice,
                                    dst_slice,
                                    w_usize,
                                    rows,
                                    src_stride,
                                    dst_stride_bytes,
                                ),
                                StripMode::BgraToRgb => garb::bytes::bgra_to_rgb_strided(
                                    src_slice,
                                    dst_slice,
                                    w_usize,
                                    rows,
                                    src_stride,
                                    dst_stride_bytes,
                                ),
                                StripMode::GrayAlphaToGray => {
                                    garb::bytes::gray_alpha_to_gray_strided(
                                        src_slice,
                                        dst_slice,
                                        w_usize,
                                        rows,
                                        src_stride,
                                        dst_stride_bytes,
                                    )
                                }
                            }
                            .map_err(map_err)?;
                            y0 += rows;
                        }
                    } else {
                        let src_row_bytes = w_usize * mode.src_bpp();
                        for row in 0..h {
                            enough::Stop::check(&stops)
                                .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                            let src_row = &pixels.row(row)[..src_row_bytes];
                            let dst_off = row as usize * dst_stride_bytes;
                            let dst_row =
                                &mut self.pack_scratch[dst_off..dst_off + dst_stride_bytes];
                            match mode {
                                StripMode::RgbaToRgb => garb::bytes::rgba_to_rgb(src_row, dst_row),
                                StripMode::BgraToRgb => garb::bytes::bgra_to_rgb(src_row, dst_row),
                                StripMode::GrayAlphaToGray => {
                                    garb::bytes::gray_alpha_to_gray(src_row, dst_row)
                                }
                            }
                            .map_err(map_err)?;
                        }
                    }
                }
            } else {
                for row in 0..h {
                    enough::Stop::check(&stops)
                        .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                    self.pack_scratch
                        .extend_from_slice(&pixels.row(row)[..dst_stride_bytes]);
                }
            }
        }
        self.ensure_encoder(w, h, layout, &pixels)
            .at()
            .map_err(zencodec::CodecError::of)?;
        let timestamp_ms = self.cumulative_ms;
        let enc = self.anim_enc.as_mut().unwrap();
        let frame_bytes: &[u8] = tight_bytes.unwrap_or(&self.pack_scratch);
        // Cancellation only: the job's pulse counts frames, not the frame's
        // encode percent.
        enc.add_frame_with_pulse(
            frame_bytes,
            layout,
            timestamp_ms,
            &inner,
            &how_far::StopOnly::borrowed(&stops),
        )
        .map_err_at(mux_to_encode_err)
        .at()
        .map_err(zencodec::CodecError::of)?;
        if let Err(error) = self.limits.check_memory(enc.retained_bytes()) {
            self.failed = true;
            return Err(zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                error.kind(),
                alloc::format!("{error}")
            ))));
        }
        self.cumulative_ms = next_ms;
        self.last_frame_duration_ms = duration_ms;
        self.frames = frames;
        self.accumulated_pixels = next_pixels;
        self.frame_color = Some(desc.color().clone());
        if let Some(pulse) = &self.pulse {
            how_far::Report::advance(pulse, 1);
        }
        Ok(())
    }
}

impl zencodec::encode::AnimationFrameEncoder for WebpAnimationFrameEncoder {
    type Error = At<zencodec::CodecError>;

    fn reject(op: UnsupportedOperation) -> At<zencodec::CodecError> {
        EncodeError::from(op).into()
    }

    fn begin(
        &mut self,
        width: u32,
        height: u32,
        descriptor: zenpixels::PixelFormat,
        frame_count: Option<u32>,
    ) -> Result<zencodec::encode::AnimationOutputTiming, Self::Error> {
        if self.failed || self.begun || self.frames > 0 {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize("animation encoder has already started".into())
            )));
        }
        crate::encoder::validate_frame_dimensions(width, height, !self.inner_config.is_lossless())
            .map_err(zencodec::CodecError::of)?;
        if let Some(canvas) = self.canvas_size
            && canvas != (width, height)
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidDimensions
            )));
        }
        self.limits.check_dimensions(width, height).map_err(|e| {
            zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                e.kind(),
                alloc::format!("{e}")
            )))
        })?;
        if let Some(fc) = frame_count {
            if fc == 0 {
                return Err(zencodec::CodecError::of(at!(
                    EncodeError::InvalidBufferSize("declared frame_count must be >= 1".into())
                )));
            }
            self.limits.check_frames(fc).map_err(|e| {
                zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                    e.kind(),
                    alloc::format!("{e}")
                )))
            })?;
        }
        if resolve_animation_pixel_format(&descriptor).is_none() {
            return Err(Self::reject(UnsupportedOperation::PixelFormat));
        }
        self.begun = true;
        self.canvas_size = Some((width, height));
        self.declared_frame_count = frame_count;
        self.declared_descriptor = Some(descriptor);
        Ok(zencodec::encode::AnimationOutputTiming::AT_FINISH)
    }

    fn push_frame(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<zencodec::animation::FrameDuration, Self::Error> {
        let mut timing = self.timing.clone();
        let encoded = timing
            .quantize(duration)
            .map_err(|_| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_exact(pixels, encoded, pulse).at()?;
        self.timing = timing;
        Ok(encoded)
    }

    fn push_frame_exact(
        &mut self,
        pixels: PixelView<'_>,
        duration: zencodec::animation::FrameDuration,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<(), Self::Error> {
        let ticks = duration
            .ticks_at(1000)
            .ok()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| Self::reject(UnsupportedOperation::AnimationTiming))?;
        self.push_frame_ms(pixels, ticks, pulse)
    }

    fn finish(
        self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<EncodeOutput, At<zencodec::CodecError>> {
        if self.failed {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize("animation encoder has failed".into())
            )));
        }
        if let Some(declared) = self.declared_frame_count
            && self.frames != declared
        {
            return Err(zencodec::CodecError::of(at!(
                EncodeError::InvalidBufferSize(alloc::format!(
                    "pushed {} frames, but begin() declared {declared}",
                    self.frames
                ))
            )));
        }
        let job = self.pulse.clone();
        let stops = AnimationStops {
            job: job.as_ref().map(|p| p as &dyn enough::Stop),
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        enough::Stop::check(&stops)
            .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
        let enc = self
            .anim_enc
            .ok_or_else(|| EncodeError::InvalidBufferSize("no frames added".into()))
            .map_err(|e| zencodec::CodecError::of(at!(e)))?;
        let data = enc
            .finalize(self.last_frame_duration_ms)
            .map_err_at(mux_to_encode_err)
            .at()
            .map_err(zencodec::CodecError::of)?;
        self.limits
            .check_output_size(data.len() as u64)
            .map_err(|e| {
                zencodec::CodecError::of(at!(EncodeError::LimitExceeded(
                    e.kind(),
                    alloc::format!("{e}")
                )))
            })?;
        Ok(EncodeOutput::new(data, ImageFormat::WebP))
    }
}

#[cfg(test)]
mod tests {
    use zencodec::animation::FrameDuration;
    use zencodec::encode::{AnimationFrameEncoder as _, EncodeJob as _, EncoderConfig as _};
    use zenpixels::{PixelFormat, PixelView};

    #[test]
    fn animation_encoder_accepts_rgbx8_and_bgrx8_ignoring_padding_byte() {
        let (w, h) = (16u32, 12u32);
        let stride = (w as usize + 3) * 4;
        let mut rgbx = alloc::vec![0xAAu8; stride * h as usize];
        let mut bgrx = alloc::vec![0xBBu8; stride * h as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let r = ((x * 15) & 0xFF) as u8;
                let g = ((y * 19) & 0xFF) as u8;
                let b = (((x + y) * 9) & 0xFF) as u8;
                let off = y * stride + x * 4;
                // Padding byte 3 intentionally 0x00 to prove it is stripped as opaque.
                rgbx[off..off + 4].copy_from_slice(&[r, g, b, 0x00]);
                bgrx[off..off + 4].copy_from_slice(&[b, g, r, 0x00]);
            }
        }

        let encode_one = |buf: &[u8], fmt: PixelFormat| -> alloc::vec::Vec<u8> {
            let mut enc = crate::zencodec::WebpEncoderConfig::lossless()
                .job()
                .animation_frame_encoder()
                .unwrap();
            enc.begin(w, h, fmt.clone(), Some(1)).unwrap();
            let view = PixelView::new(buf, w, h, stride, fmt).unwrap();
            enc.push_frame(view, FrameDuration::from_millis(50), None)
                .unwrap();
            enc.finish(None).unwrap().into_vec()
        };

        let out_rgbx = encode_one(&rgbx, PixelFormat::RGBX8_SRGB);
        let out_bgrx = encode_one(&bgrx, PixelFormat::BGRX8_SRGB);
        assert_eq!(
            out_rgbx, out_bgrx,
            "RGBX8 and BGRX8 lossless animation frames must match"
        );

        let dec = crate::decoder::decode_rgba(&out_bgrx).unwrap();
        assert_eq!((dec.width(), dec.height()), (w, h));
        let dec_rgba = dec.into_vec::<u8>().unwrap();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let expected = &rgbx[y * stride + x * 4..y * stride + x * 4 + 3];
                let got = &dec_rgba[(y * w as usize + x) * 4..(y * w as usize + x) * 4 + 4];
                assert_eq!(&got[..3], expected, "RGB mismatch at ({x}, {y})");
                assert_eq!(got[3], 255, "BGRX8 output must decode opaque at ({x}, {y})");
            }
        }
    }

    #[test]
    fn animation_encoder_strided_dirty_padding_odd_widths_and_opaque_modes() {
        use zenpixels::{AlphaMode, PixelFormat};

        // Include 1x1, odd widths, and height > 64 to exercise multi-strip strided garb.
        for &(w, h) in &[(1u32, 1u32), (3, 5), (17, 7), (33, 70)] {
            let wu = w as usize;
            let hu = h as usize;
            let stride1 = wu + 5;
            let stride2 = wu * 2 + 5;
            let stride3 = wu * 3 + 7;
            let stride4 = (wu + 3) * 4 + 3;

            let mut rgb = alloc::vec![0xA1u8; stride3 * hu];
            let mut rgba = alloc::vec![0xB2u8; stride4 * hu];
            let mut rgbx = alloc::vec![0xC3u8; stride4 * hu];
            let mut bgra = alloc::vec![0xD4u8; stride4 * hu];
            let mut bgrx = alloc::vec![0xE5u8; stride4 * hu];
            let mut gray = alloc::vec![0x77u8; stride1 * hu];
            let mut graya = alloc::vec![0x88u8; stride2 * hu];

            for y in 0..hu {
                for x in 0..wu {
                    let r = ((x * 19 + y * 11 + 5) & 0xFF) as u8;
                    let g = ((x * 7 + y * 23 + 13) & 0xFF) as u8;
                    let b = ((x * 31 + y * 17 + 3) & 0xFF) as u8;
                    let a = (((x * 13 + y * 29 + 7) & 0xFE) | 1) as u8;
                    let dirty_x = ((x ^ y).wrapping_mul(41) & 0xFE) as u8;

                    let o3 = y * stride3 + x * 3;
                    rgb[o3..o3 + 3].copy_from_slice(&[r, g, b]);

                    let o4 = y * stride4 + x * 4;
                    rgba[o4..o4 + 4].copy_from_slice(&[r, g, b, a]);
                    rgbx[o4..o4 + 4].copy_from_slice(&[r, g, b, dirty_x]);
                    bgra[o4..o4 + 4].copy_from_slice(&[b, g, r, a]);
                    bgrx[o4..o4 + 4].copy_from_slice(&[b, g, r, dirty_x ^ 0x5A]);

                    gray[y * stride1 + x] = r;
                    let o2 = y * stride2 + x * 2;
                    graya[o2..o2 + 2].copy_from_slice(&[r, dirty_x]);
                }
            }

            let encode_two_frames =
                |buf: &[u8], stride: usize, fmt: PixelFormat| -> alloc::vec::Vec<u8> {
                    let mut enc = crate::zencodec::WebpEncoderConfig::lossless()
                        .job()
                        .animation_frame_encoder()
                        .unwrap();
                    enc.begin(w, h, fmt.clone(), Some(2)).unwrap();
                    let view = PixelView::new(buf, w, h, stride, fmt).unwrap();
                    enc.push_frame(view.reborrow(), FrameDuration::from_millis(40), None)
                        .unwrap();
                    enc.push_frame(view, FrameDuration::from_millis(60), None)
                        .unwrap();
                    enc.finish(None).unwrap().into_vec()
                };

            let out_rgb = encode_two_frames(&rgb, stride3, PixelFormat::RGB8_SRGB);
            let out_rgbx = encode_two_frames(&rgbx, stride4, PixelFormat::RGBX8_SRGB);
            let out_bgrx = encode_two_frames(&bgrx, stride4, PixelFormat::BGRX8_SRGB);
            assert_eq!(out_rgbx, out_rgb, "RGBX8 != RGB8 for {w}x{h}");
            assert_eq!(out_bgrx, out_rgb, "BGRX8 != RGB8 for {w}x{h}");

            // Opaque-marked RGBA8 and BGRA8 must also strip byte 3 and match RGB8.
            let rgba_opaque_fmt = PixelFormat::RGBA8_SRGB
                .with_alpha(AlphaMode::Opaque)
                .unwrap();
            let bgra_opaque_fmt = PixelFormat::BGRA8_SRGB
                .with_alpha(AlphaMode::Opaque)
                .unwrap();
            assert_eq!(
                encode_two_frames(&rgbx, stride4, rgba_opaque_fmt),
                out_rgb,
                "RGBA8(Opaque) != RGB8 for {w}x{h}"
            );
            assert_eq!(
                encode_two_frames(&bgrx, stride4, bgra_opaque_fmt),
                out_rgb,
                "BGRA8(Opaque) != RGB8 for {w}x{h}"
            );

            // Straight-alpha BGRA8 must match RGBA8 byte-for-byte.
            let out_rgba = encode_two_frames(&rgba, stride4, PixelFormat::RGBA8_SRGB);
            let out_bgra = encode_two_frames(&bgra, stride4, PixelFormat::BGRA8_SRGB);
            assert_eq!(out_bgra, out_rgba, "BGRA8 != RGBA8 for {w}x{h}");

            // Gray8 and GrayAlpha8(Opaque) with dirty alpha byte must match byte-for-byte.
            let out_gray = encode_two_frames(&gray, stride1, PixelFormat::GRAY8_SRGB);
            let graya_opaque_fmt = PixelFormat::GRAYA8_SRGB
                .with_alpha(AlphaMode::Opaque)
                .unwrap();
            let out_graya_opaque = encode_two_frames(&graya, stride2, graya_opaque_fmt);
            assert_eq!(
                out_graya_opaque, out_gray,
                "GRAYA8(Opaque) != GRAY8 for {w}x{h}"
            );
        }
    }

    #[test]
    fn animation_encoder_rejects_reduced_bit_packing() {
        use zenpixels::{BitPacking, SampleLayout};

        let cases = [
            (SampleLayout::RGBX8, PixelFormat::RGBX8_SRGB, 4usize),
            (SampleLayout::BGRX8, PixelFormat::BGRX8_SRGB, 4),
            (SampleLayout::RGBA8, PixelFormat::RGBA8_SRGB, 4),
            (SampleLayout::BGRA8, PixelFormat::BGRA8_SRGB, 4),
            (SampleLayout::GRAYA8, PixelFormat::GRAYA8_SRGB, 2),
        ];
        let packings = [BitPacking::lsb(4).unwrap(), BitPacking::msb(4).unwrap()];

        for (base_layout, base_fmt, bpp) in cases {
            for packing in packings {
                let reduced_layout = base_layout.try_with_packing(packing).unwrap();
                let reduced_fmt =
                    PixelFormat::new(reduced_layout, base_fmt.color().clone()).unwrap();
                let buf = alloc::vec![0x0Fu8; 8 * 8 * bpp];

                // Explicit begin() must reject reduced-bit packing.
                let mut enc = crate::zencodec::WebpEncoderConfig::lossless()
                    .job()
                    .animation_frame_encoder()
                    .unwrap();
                assert!(
                    enc.begin(8, 8, reduced_fmt.clone(), Some(1)).is_err(),
                    "begin() must reject reduced packing {packing:?} for {base_layout:?}"
                );

                // Implicit first push_frame() without begin() must also reject it.
                let mut enc = crate::zencodec::WebpEncoderConfig::lossless()
                    .job()
                    .animation_frame_encoder()
                    .unwrap();
                let view = PixelView::new(&buf, 8, 8, 8 * bpp, reduced_fmt).unwrap();
                assert!(
                    enc.push_frame(view, FrameDuration::from_millis(50), None)
                        .is_err(),
                    "push_frame() must reject reduced packing {packing:?} for {base_layout:?}"
                );
            }
        }
    }
}
