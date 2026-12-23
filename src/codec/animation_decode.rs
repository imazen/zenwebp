//! Animation frame WebP decoder adapters.

use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::decode::{AnimationFrame, OutputInfo, OwnedAnimationFrame, SinkError};
use zencodec::{ImageInfo, Orientation, ResourceLimits};
use zenpixels::{PixelBuf, PixelFormat, PixelView, SampleLayout};

use super::AnimationStops;
use super::color::decode_buffer_error;
use super::native_controls;
use super::orientation::decode_orientation_error;
use crate::mux::AnimationDecoder;
use crate::{DecodeConfig, DecodeError};

// ── Full Frame Decoder ──────────────────────────────────────────────────────

/// Owned data for the self-referential animation decoder.
pub(super) struct AnimDecoderOwner {
    pub(super) data: Vec<u8>,
    pub(super) config: DecodeConfig,
}

// self_cell exposes a safe owner/dependent API. AnimationDecoder<'a> is
// covariant in 'a, which allows borrowing the dependent.
self_cell::self_cell! {
    pub(super) struct OwnedAnimDecoder {
        owner: AnimDecoderOwner,
        #[covariant]
        dependent: AnimationDecoder,
    }
}

/// Animation WebP full-frame decoder.
///
/// Decodes frames lazily — each `render_next_frame` call decodes exactly one
/// frame via the underlying [`AnimationDecoder`]. Zero per-frame allocations
/// on the borrowing path (`render_next_frame`); one allocation on the owned
/// path (`render_next_frame_owned`).
///
/// Memory usage is O(canvas_size) instead of O(N_frames × canvas_size).
///
/// The [`AnimationDecoder`] borrows `&[u8]` from the input data. A self-referential
/// struct (`OwnedAnimDecoder` via `self_cell`) stores the owned data alongside
/// the borrowing decoder, satisfying the `'static` requirement on `AnimationFrameDec`.
pub struct WebpAnimationFrameDecoder {
    pub(super) inner: WebpAnimationInner,
}

pub(super) enum WebpAnimationInner {
    Native(alloc::boxed::Box<NativeAnimationFrameDecoder>),
    Still(alloc::boxed::Box<StillAnimation>),
}

pub(super) struct StillAnimation {
    pub(super) pixels: Option<PixelBuf>,
    pub(super) info: ImageInfo,
    pub(super) emitted: bool,
}

impl zencodec::decode::AnimationFrameDecoder for WebpAnimationFrameDecoder {
    type Error = At<zencodec::CodecError>;

    fn wrap_sink_error(err: SinkError) -> Self::Error {
        NativeAnimationFrameDecoder::wrap_sink_error(err)
    }

    fn info(&self) -> &ImageInfo {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.info(),
            WebpAnimationInner::Still(still) => &still.info,
        }
    }

    fn frame_count(&self) -> Option<u32> {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.frame_count(),
            WebpAnimationInner::Still(_) => Some(1),
        }
    }

    fn loop_count(&self) -> Option<u32> {
        match &self.inner {
            WebpAnimationInner::Native(native) => native.loop_count(),
            WebpAnimationInner::Still(_) => None,
        }
    }

    fn render_next_frame(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<AnimationFrame<'_>>, Self::Error> {
        if let Some(stop) = pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        match &mut self.inner {
            WebpAnimationInner::Native(native) => native.render_next_frame(pulse),
            WebpAnimationInner::Still(still) => {
                if still.emitted {
                    return Ok(None);
                }
                still.emitted = true;
                Ok(still
                    .pixels
                    .as_ref()
                    .map(|pixels| AnimationFrame::new(pixels.as_view(), 0, 0)))
            }
        }
    }

    fn render_next_frame_owned(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<OwnedAnimationFrame>, Self::Error> {
        if let Some(stop) = pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        match &mut self.inner {
            WebpAnimationInner::Native(native) => native.render_next_frame_owned(pulse),
            WebpAnimationInner::Still(still) => {
                if still.emitted {
                    return Ok(None);
                }
                still.emitted = true;
                Ok(still
                    .pixels
                    .take()
                    .map(|pixels| OwnedAnimationFrame::new(pixels, 0, 0)))
            }
        }
    }
    fn render_next_frame_to_sink(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
    ) -> Result<Option<OutputInfo>, Self::Error> {
        if let WebpAnimationInner::Native(native) = &mut self.inner {
            return native.render_next_frame_to_sink(pulse, sink);
        }
        whereat::at_crate!(zencodec::helpers::copy_frame_to_sink(self, pulse, sink).at())
    }
}

pub(super) struct NativeAnimationFrameDecoder {
    pub(super) decoder: OwnedAnimDecoder,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pub(super) pulse: Option<how_far::SharedPulse>,
    pub(super) failed: bool,
    /// Reusable buffer for composited frame data. Pre-allocated to canvas size;
    /// reused across frames without reallocating.
    pub(super) frame_buf: Vec<u8>,
    /// Allocation policy for re-creating `frame_buf` after it was taken.
    pub(super) alloc_pref: crate::decoder::alloc_util::AllocPreference,
    pub(super) stored_width: u32,
    pub(super) stored_height: u32,
    pub(super) orientation: Orientation,
    pub(super) origin: zenpixels::ColorOrigin,
    /// Duration of the most recently decoded frame.
    pub(super) current_duration_ms: u32,
    /// Native format produced by `AnimationDecoder` before preferred-format conversion.
    pub(super) native_spec: PixelFormat,
    /// Interpretation shared by every composited frame.
    pub(super) frame_spec: PixelFormat,
    /// Frame index of the next frame to yield.
    pub(super) next_frame_index: u32,
    /// Frames before this index are decoded (for compositing) but not returned.
    pub(super) start_frame_index: u32,
    /// Whether we've already skipped past start_frame_index.
    pub(super) frames_skipped: bool,
    pub(super) info: Arc<ImageInfo>,
    pub(super) total_frames: u32,
    pub(super) anim_loop_count: Option<u32>,
    /// Resource limits for frame count, animation duration, and cumulative pixel enforcement.
    pub(super) limits: ResourceLimits,
    /// Accumulated duration of all yielded frames in milliseconds.
    pub(super) accumulated_duration_ms: u64,
    /// Accumulated decoded pixels across all yielded frames.
    pub(super) accumulated_pixels: u64,
}

impl NativeAnimationFrameDecoder {
    /// Decode and discard frames before `start_frame_index` (needed for
    /// correct compositing state). Called lazily on first `render_next_frame`.
    fn skip_to_start(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> Result<(), At<zencodec::CodecError>> {
        if self.frames_skipped {
            return Ok(());
        }
        self.frames_skipped = true;
        let skip_count = self.start_frame_index as usize;
        for _ in 0..skip_count {
            let done = self
                .decoder
                .with_dependent_mut(|_, anim| match anim.decode_next_with_pulse(pulse) {
                    Ok(Some(info)) => Ok(Some(info.duration_ms)),
                    Ok(None) => Ok(None),
                    Err(e) => Err(e),
                })
                .at()
                .map_err(zencodec::CodecError::of)?;
            let Some(duration) = done else {
                break;
            };
            self.record_frame(duration)?;
        }
        Ok(())
    }

    #[inline]
    fn can_borrow_canvas_directly(&self) -> bool {
        self.native_spec.layout() == self.frame_spec.layout() && self.orientation.is_identity()
    }

    /// Decode next frame directly inside `self.decoder`'s composited canvas
    /// without copying into `self.frame_buf`.
    fn decode_next_in_place(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> Result<bool, At<DecodeError>> {
        let result = self.decoder.with_dependent_mut(|_, anim| {
            let Some(frame) = anim
                .decode_next_with_pulse(pulse)
                .at_named("decode WebP animation frame")?
            else {
                return Ok(None);
            };
            Ok::<_, At<DecodeError>>(Some(frame.duration_ms))
        })?;

        match result {
            Some(duration_ms) => {
                self.current_duration_ms = duration_ms;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Decode next frame into `self.frame_buf` (zero-alloc: reuses buffer).
    /// Returns `true` if a frame was decoded, `false` if no more frames.
    fn decode_next_into_buf(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> Result<bool, At<DecodeError>> {
        // Re-allocate if frame_buf was taken by render_next_frame_owned.
        let expected_size = self.info.width as usize
            * self.info.height as usize
            * self.frame_spec.layout().bytes_per_pixel();
        if self.frame_buf.len() < expected_size {
            crate::decoder::alloc_util::try_resize_zeroed(
                self.alloc_pref,
                true,
                &mut self.frame_buf,
                expected_size,
            )
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        }

        let frame_buf = &mut self.frame_buf;
        let native_layout = self.native_spec.layout();
        let target_layout = self.frame_spec.layout();
        let in_place_swizzle =
            native_layout == SampleLayout::RGBA8 && target_layout == SampleLayout::BGRA8;
        let same_bpp_path = native_layout == target_layout || in_place_swizzle;

        let result = self.decoder.with_dependent_mut(|_, anim| {
            let Some(frame) = anim
                .decode_next_with_pulse(pulse)
                .at_named("decode WebP animation frame")?
            else {
                return Ok(None);
            };
            let data = anim.current_frame_data();
            if same_bpp_path {
                if self.orientation.is_identity() {
                    frame_buf[..expected_size].copy_from_slice(data);
                } else {
                    let src = PixelView::from_bytes(
                        data,
                        self.stored_width,
                        self.stored_height,
                        &self.native_spec,
                    )
                    .map_err(decode_buffer_error)?;
                    let stride = self.info.width as usize * native_layout.bytes_per_pixel();
                    let mut dst = zenpixels::PixelViewMut::new(
                        &mut frame_buf[..expected_size],
                        self.info.width,
                        self.info.height,
                        stride,
                        &self.native_spec,
                    )
                    .map_err(decode_buffer_error)?;
                    zenpixels_convert::orient::apply_orientation_into(
                        &src,
                        self.orientation,
                        &mut dst,
                    )
                    .map_err(decode_orientation_error)?;
                }
            } else {
                let src = PixelView::from_bytes(
                    data,
                    self.stored_width,
                    self.stored_height,
                    &self.native_spec,
                )
                .map_err(decode_buffer_error)?;
                let dst_stride = self.info.width as usize * target_layout.bytes_per_pixel();
                let mut dst = zenpixels::PixelViewMut::new(
                    &mut frame_buf[..expected_size],
                    self.info.width,
                    self.info.height,
                    dst_stride,
                    &self.frame_spec,
                )
                .map_err(decode_buffer_error)?;
                let policy = zenpixels_convert::ConvertPolicy::codec_fit();
                if self.orientation.is_identity() {
                    zenpixels_convert::PixelPlan::convert_into(&src, &mut dst, &policy)
                        .map_err(|e| at!(DecodeError::InvalidParameter(e.to_string())))?;
                } else {
                    let oriented =
                        zenpixels_convert::orient::apply_orientation(&src, self.orientation)
                            .map_err(decode_orientation_error)?;
                    zenpixels_convert::PixelPlan::convert_into(
                        &oriented.as_view(),
                        &mut dst,
                        &policy,
                    )
                    .map_err(|e| at!(DecodeError::InvalidParameter(e.to_string())))?;
                }
            }
            Ok::<_, At<DecodeError>>(Some(frame.duration_ms))
        })?;

        match result {
            Some(duration_ms) => {
                self.current_duration_ms = duration_ms;
                // Apply RGBA→BGRA swizzle in-place if preferred.
                if in_place_swizzle {
                    crate::packed_pixels::rgba_to_bgra_inplace(
                        &mut self.frame_buf[..expected_size],
                    )
                    .expect("validated 4bpp animation canvas");
                }
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn record_frame(&mut self, duration_ms: u32) -> Result<(), At<zencodec::CodecError>> {
        self.next_frame_index = self
            .next_frame_index
            .checked_add(1)
            .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
        self.accumulated_duration_ms = self
            .accumulated_duration_ms
            .checked_add(u64::from(duration_ms))
            .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
        let frame_pixels =
            u64::from(self.stored_width).saturating_mul(u64::from(self.stored_height));
        self.accumulated_pixels = self
            .accumulated_pixels
            .checked_add(frame_pixels)
            .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
        self.limits
            .check_frames(self.next_frame_index)
            .and_then(|_| self.limits.check_animation_ms(self.accumulated_duration_ms))
            .and_then(|_| self.limits.check_total_pixels(self.accumulated_pixels))
            .map_err(super::wrap_limit_error)
    }

    fn advance(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
        copy_to_frame_buf: bool,
    ) -> Result<Option<u32>, At<zencodec::CodecError>> {
        if self.failed {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::InvalidParameter("animation decoder has failed".into())
            )));
        }
        // One unit per decoded frame to the job's pulse when it can report;
        // otherwise it is only a stop (see `native_controls`).
        let job = self.pulse.clone();
        let (job_stop, job_report) = native_controls(job.as_ref());
        let stops = AnimationStops {
            job: job_stop,
            call: pulse.map(|p| p as &dyn enough::Stop),
        };
        let base: &dyn how_far::Pulse = job_report.unwrap_or(&how_far::NoPulse);
        let ctl = how_far::WithStop::borrowed(base, &stops);
        let result = (|| {
            enough::Stop::check(&ctl)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
            self.skip_to_start(&ctl).at()?;
            let decoded = if copy_to_frame_buf {
                self.decode_next_into_buf(&ctl)
                    .map_err(zencodec::CodecError::of)?
            } else {
                self.decode_next_in_place(&ctl)
                    .map_err(zencodec::CodecError::of)?
            };
            if !decoded {
                return Ok(None);
            }
            let index = self.next_frame_index;
            self.record_frame(self.current_duration_ms)?;
            Ok(Some(index))
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

impl zencodec::decode::AnimationFrameDecoder for NativeAnimationFrameDecoder {
    type Error = At<zencodec::CodecError>;

    fn wrap_sink_error(err: SinkError) -> At<zencodec::CodecError> {
        zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{err}"))))
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }

    fn frame_count(&self) -> Option<u32> {
        Some(self.total_frames)
    }

    fn loop_count(&self) -> Option<u32> {
        self.anim_loop_count
    }

    fn render_next_frame(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<AnimationFrame<'_>>, At<zencodec::CodecError>> {
        let borrow_direct = self.can_borrow_canvas_directly();
        let Some(idx) = self.advance(pulse, !borrow_direct)? else {
            return Ok(None);
        };

        let bytes = if borrow_direct {
            self.decoder.borrow_dependent().current_frame_data()
        } else {
            &self.frame_buf
        };
        let slice =
            PixelView::from_bytes(bytes, self.info.width, self.info.height, &self.frame_spec)
                .map_err(decode_buffer_error)
                .at()
                .map_err(zencodec::CodecError::of)?
                .with_origin(&self.origin);
        Ok(Some(AnimationFrame::new(
            slice,
            self.current_duration_ms,
            idx,
        )))
    }

    fn render_next_frame_owned(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
    ) -> Result<Option<OwnedAnimationFrame>, At<zencodec::CodecError>> {
        let Some(idx) = self.advance(pulse, true)? else {
            return Ok(None);
        };

        // Take the frame_buf for the owned PixelBuf. A fresh buffer will
        // be allocated on the next call (unavoidable for owned output).
        let data = core::mem::take(&mut self.frame_buf);
        let buf = PixelBuf::from_bytes(
            data,
            self.info.width,
            self.info.height,
            self.frame_spec.clone(),
        )
        .map_err(|error| {
            zencodec::CodecError::of(
                error
                    .at()
                    .at_crate(crate::at_crate_info())
                    .map_error(|_| DecodeError::InvalidParameter("frame size mismatch".into())),
            )
        })?;
        let buf = buf.with_origin(self.origin.clone());
        Ok(Some(OwnedAnimationFrame::new(
            buf,
            self.current_duration_ms,
            idx,
        )))
    }

    fn render_next_frame_to_sink(
        &mut self,
        pulse: Option<&dyn zencodec::Pulse>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
    ) -> Result<Option<OutputInfo>, Self::Error> {
        let orientation = self.orientation;
        Ok(
            whereat::at_crate!(zencodec::helpers::copy_frame_to_sink(self, pulse, sink).at())?
                .map(|info| info.with_orientation_applied(orientation)),
        )
    }
}
