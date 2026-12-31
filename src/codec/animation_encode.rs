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
        let order = desc.layout().order();
        let is_padded_4bpp = matches!(order, ChannelOrder::Rgbx | ChannelOrder::Bgrx);
        if desc.layout().sample() != SampleType::U8
            || desc.range().unwrap_or(zenpixels::SignalRange::Full) != zenpixels::SignalRange::Full
            || matches!(desc.color().alpha(), AlphaMode::Premultiplied)
            || (!is_padded_4bpp && desc.color().alpha() == AlphaMode::Undefined)
        {
            return Err(Self::reject(UnsupportedOperation::PixelFormat));
        }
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
        let strip_4_to_3_bgra = match (order, desc.color().alpha()) {
            (ChannelOrder::Rgbx, _) | (ChannelOrder::Rgba, AlphaMode::Opaque) => Some(false),
            (ChannelOrder::Bgrx, _) | (ChannelOrder::Bgra, AlphaMode::Opaque) => Some(true),
            _ => None,
        };
        let layout = match order {
            ChannelOrder::Rgb | ChannelOrder::Rgbx | ChannelOrder::Bgrx => PixelLayout::Rgb8,
            ChannelOrder::Rgba if strip_4_to_3_bgra.is_some() => PixelLayout::Rgb8,
            ChannelOrder::Bgra if strip_4_to_3_bgra.is_some() => PixelLayout::Rgb8,
            ChannelOrder::Rgba => PixelLayout::Rgba8,
            ChannelOrder::Bgra => PixelLayout::Bgra8,
            ChannelOrder::Gray => PixelLayout::L8,
            ChannelOrder::GrayAlpha => PixelLayout::La8,
            _ => return Err(Self::reject(UnsupportedOperation::PixelFormat)),
        };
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
        // stripping 4bpp padding/opaque alpha to 3bpp RGB or when rows are
        // strided / multi-band.
        let bpp = layout.bytes_per_pixel();
        let dst_stride_bytes = w as usize * bpp;
        let tight_bytes = if strip_4_to_3_bgra.is_some() {
            None
        } else {
            pixels
                .as_strided()
                .and_then(|(bytes, stride)| (stride == dst_stride_bytes).then_some(bytes))
        };
        if tight_bytes.is_none() {
            let needed = dst_stride_bytes * h as usize;
            self.pack_scratch.clear();
            if self.pack_scratch.capacity() < needed {
                self.pack_scratch
                    .try_reserve_exact(needed - self.pack_scratch.capacity())
                    .map_err(|_| {
                        zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                            "animation allocation failed".into()
                        )))
                    })?;
            }
            if let Some(is_bgra) = strip_4_to_3_bgra {
                self.pack_scratch.resize(needed, 0);
                let src_row_bytes = w as usize * 4;
                for row in 0..h {
                    enough::Stop::check(&stops)
                        .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                    let src_row = &pixels.row(row)[..src_row_bytes];
                    let dst_off = row as usize * dst_stride_bytes;
                    let dst_row = &mut self.pack_scratch[dst_off..dst_off + dst_stride_bytes];
                    let conv = if is_bgra {
                        garb::bytes::bgra_to_rgb(src_row, dst_row)
                    } else {
                        garb::bytes::rgba_to_rgb(src_row, dst_row)
                    };
                    conv.map_err(|_| {
                        zencodec::CodecError::of(at!(EncodeError::InvalidBufferSize(
                            "animation RGBX/BGRX row strip failed".into()
                        )))
                    })?;
                }
            } else {
                for row in 0..h {
                    enough::Stop::check(&stops)
                        .map_err(|e| zencodec::CodecError::of(at!(EncodeError::from(e))))?;
                    self.pack_scratch.extend_from_slice(pixels.row(row));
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
        let order = descriptor.layout().order();
        let is_padded_4bpp = matches!(order, ChannelOrder::Rgbx | ChannelOrder::Bgrx);
        if descriptor.layout().sample() != SampleType::U8
            || descriptor.range().unwrap_or(zenpixels::SignalRange::Full)
                != zenpixels::SignalRange::Full
            || matches!(descriptor.color().alpha(), AlphaMode::Premultiplied)
            || (!is_padded_4bpp && descriptor.color().alpha() == AlphaMode::Undefined)
            || !matches!(
                order,
                ChannelOrder::Rgb
                    | ChannelOrder::Rgba
                    | ChannelOrder::Bgra
                    | ChannelOrder::Rgbx
                    | ChannelOrder::Bgrx
                    | ChannelOrder::Gray
                    | ChannelOrder::GrayAlpha
            )
        {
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
}
