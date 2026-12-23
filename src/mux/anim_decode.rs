//! Animation decoder.
//!
//! High-level API for decoding animated WebP files frame-by-frame.
//!
//! # Example
//!
//! ```rust,no_run
//! use zenwebp::mux::AnimationDecoder;
//!
//! let webp_data: &[u8] = &[]; // your animated WebP data
//! let mut decoder = AnimationDecoder::new(webp_data)?;
//! let info = decoder.info();
//! println!("{}x{}, {} frames", info.canvas_width, info.canvas_height, info.frame_count);
//!
//! while let Some(frame) = decoder.next_frame()? {
//!     println!("frame at {}ms, duration {}ms", frame.timestamp_ms, frame.duration_ms);
//! }
//! # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
//! ```

use alloc::vec::Vec;

#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use crate::decoder::{DecodeConfig, DecodeError, LoopCount, UpsamplingMethod, WebPDecoder};

/// Frame metadata without pixel data (returned by [`AnimationDecoder::decode_next`]).
#[derive(Debug, Clone, Copy)]
pub struct FrameInfo {
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Cumulative presentation timestamp in milliseconds.
    pub timestamp_ms: u32,
    /// Display duration of this frame in milliseconds.
    pub duration_ms: u32,
}

/// A decoded animation frame with owned RGBA pixel data.
#[derive(Debug, Clone)]
pub struct AnimFrame {
    /// Composited canvas pixels: RGBA (`width * height * 4` bytes) when
    /// [`AnimationInfo::has_alpha`] is true, otherwise RGB (`* 3` bytes).
    /// `has_alpha` is also true when compositing can leave transparent pixels
    /// (a background dispose or a first frame smaller than the canvas), so RGB
    /// output only ever drops an alpha channel that is uniformly 255.
    pub data: Vec<u8>,
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
    /// Cumulative presentation timestamp in milliseconds.
    pub timestamp_ms: u32,
    /// Display duration of this frame in milliseconds.
    pub duration_ms: u32,
}

/// Metadata about an animated WebP image.
#[derive(Debug, Clone)]
pub struct AnimationInfo {
    /// Canvas width in pixels.
    pub canvas_width: u32,
    /// Canvas height in pixels.
    pub canvas_height: u32,
    /// Total number of frames.
    pub frame_count: u32,
    /// Loop count for the animation.
    pub loop_count: LoopCount,
    /// Background color hint (BGRA byte order, per WebP spec).
    pub background_color: [u8; 4],
    /// Whether the image has alpha.
    pub has_alpha: bool,
}

/// High-level animated WebP decoder.
///
/// Wraps [`WebPDecoder`] and provides an iterator-like interface over frames,
/// returning owned RGBA (or RGB when `has_alpha` is `false`) snapshots of the
/// composited canvas at each frame.
pub struct AnimationDecoder<'a> {
    decoder: WebPDecoder<'a>,
    buf: Vec<u8>,
    cumulative_ms: u64,
    failed: bool,
    frames_read: u32,
    total_frames: u32,
    /// `Limits::max_memory` from the config, applied to the RETAINED total
    /// in [`Self::decode_all`] (the per-frame `check_memory` inside
    /// `read_frame` only ever sees one canvas at a time) (#78).
    max_memory: Option<u64>,
}

impl<'a> AnimationDecoder<'a> {
    /// Create a new animation decoder from WebP data.
    ///
    /// Returns an error if the data is not a valid animated WebP.
    pub fn new(data: &'a [u8]) -> Result<Self, whereat::At<DecodeError>> {
        Self::new_with_config(data, &DecodeConfig::default())
    }

    /// Create a new animation decoder with custom decode configuration.
    ///
    /// Returns an error if the data is not a valid animated WebP.
    pub fn new_with_config(
        data: &'a [u8],
        config: &DecodeConfig,
    ) -> Result<Self, whereat::At<DecodeError>> {
        // Limits go through the constructor so the container walk's
        // frame-count / dimension gates in `read_data` enforce them (a later
        // `set_limits` runs after those checks).
        let decoder = WebPDecoder::new_with_options_and_limits(
            data,
            config.to_options(),
            config.limits.clone(),
            None,
            None,
        )
        .at_named("open animated WebP")?;
        if !decoder.is_animated() {
            return Err(at!(DecodeError::InvalidParameter(
                alloc::string::String::from("not an animated WebP"),
            )));
        }
        let total_frames = decoder.num_frames();
        let buf_size = decoder
            .output_buffer_size()
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        config.limits.check_memory(buf_size)?;
        // Canvas-sized animation frame buffer (from the decoded header
        // dimensions) → fallible by default (graceful OOM on a malicious
        // header).
        let buf =
            crate::decoder::alloc_util::alloc_zeroed(config.limits.alloc_pref, true, buf_size)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        Ok(Self {
            decoder,
            buf,
            cumulative_ms: 0,
            failed: false,
            frames_read: 0,
            total_frames,
            max_memory: config.limits.max_memory,
        })
    }

    /// Get metadata about the animation.
    pub fn info(&self) -> AnimationInfo {
        let (w, h) = self.decoder.dimensions();
        AnimationInfo {
            canvas_width: w,
            canvas_height: h,
            frame_count: self.total_frames,
            loop_count: self.decoder.loop_count(),
            background_color: self.decoder.background_color_hint().unwrap_or([0, 0, 0, 0]),
            has_alpha: self.decoder.has_alpha(),
        }
    }

    /// Returns `true` if there are more frames to decode.
    pub fn has_more_frames(&self) -> bool {
        self.frames_read < self.total_frames
    }

    /// Returns the number of frames decoded so far.
    pub fn frames_read(&self) -> u32 {
        self.frames_read
    }

    /// Set memory limit for the underlying decoder.
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.decoder.set_memory_limit(limit);
    }

    /// Set background color for compositing.
    pub fn set_background_color(&mut self, color: [u8; 4]) -> Result<(), whereat::At<DecodeError>> {
        self.decoder.set_background_color(color)
    }

    /// Set a cooperative cancellation token.
    pub fn set_stop(&mut self, stop: &'a dyn enough::Stop) {
        self.decoder.set_stop(Some(stop));
    }

    /// Report progress to, and take cancellation from, a [`how_far::Pulse`]:
    /// the frame count is declared as its total and each decoded frame
    /// advances it by one. Checked together with any [`set_stop`](Self::set_stop) token.
    pub fn set_pulse(&mut self, pulse: &'a dyn how_far::Pulse) {
        self.decoder.set_pulse(Some(pulse));
    }

    /// Set upsampling method for lossy frames.
    pub fn set_lossy_upsampling(&mut self, method: UpsamplingMethod) {
        self.decoder.set_lossy_upsampling(method);
    }

    /// Read the embedded ICC profile, if any.
    pub fn icc_profile(&mut self) -> Result<Option<Vec<u8>>, whereat::At<DecodeError>> {
        self.decoder.icc_profile()
    }

    /// Read the embedded EXIF metadata, if any.
    pub fn exif_metadata(&mut self) -> Result<Option<Vec<u8>>, whereat::At<DecodeError>> {
        self.decoder.exif_metadata()
    }

    /// Read the embedded XMP metadata, if any.
    pub fn xmp_metadata(&mut self) -> Result<Option<Vec<u8>>, whereat::At<DecodeError>> {
        self.decoder.xmp_metadata()
    }

    /// Total duration of all frames in milliseconds.
    ///
    /// Only accurate after all frames have been read, or from the container
    /// header if available.
    pub fn loop_duration(&self) -> u64 {
        self.decoder.loop_duration()
    }

    /// Decode the next frame, returning `None` when all frames have been read.
    pub fn next_frame(&mut self) -> Result<Option<AnimFrame>, whereat::At<DecodeError>> {
        let info = match self.decode_next()? {
            Some(info) => info,
            None => return Ok(None),
        };
        let mut data = crate::decoder::alloc_util::alloc_zeroed(
            crate::decoder::alloc_util::AllocPreference::CodecDefault,
            true,
            self.buf.len(),
        )
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        data.copy_from_slice(&self.buf);
        Ok(Some(AnimFrame {
            data,
            width: info.width,
            height: info.height,
            timestamp_ms: info.timestamp_ms,
            duration_ms: info.duration_ms,
        }))
    }

    /// Decode the next frame without allocating.
    ///
    /// Returns frame metadata on success. The composited pixel data is
    /// available via [`current_frame_data()`](Self::current_frame_data)
    /// until the next call to `decode_next` or `next_frame`.
    pub fn decode_next(&mut self) -> Result<Option<FrameInfo>, whereat::At<DecodeError>> {
        self.decode_next_ctl(None)
    }

    /// [`decode_next`](Self::decode_next) with a pulse for this call only.
    ///
    /// Its cancellation is checked within VP8, VP8L and alpha decoding,
    /// together with the stored [`set_stop`](Self::set_stop) / [`set_pulse`](Self::set_pulse)
    /// policy, and it is advanced by one unit when the frame is complete. An
    /// error poisons further output until [`reset`](Self::reset). Pass
    /// `&how_far::StopOnly::borrowed(&token)` for cancellation alone.
    pub fn decode_next_with_pulse(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Option<FrameInfo>, whereat::At<DecodeError>> {
        self.decode_next_ctl(Some(pulse))
    }

    fn decode_next_ctl(
        &mut self,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<Option<FrameInfo>, whereat::At<DecodeError>> {
        if self.failed {
            return Err(at!(DecodeError::InvalidParameter(
                "animation decode failed; reset required".into(),
            )));
        }
        let frame = match pulse {
            Some(pulse) => self.decoder.read_frame_with_pulse(&mut self.buf, pulse),
            None => self.decoder.read_frame(&mut self.buf),
        };
        let result = (|| match frame {
            Ok(duration_ms) => {
                let timestamp_ms = u32::try_from(self.cumulative_ms)
                    .map_err(|_| at!(DecodeError::ImageTooLarge))?;
                let next_ms = self
                    .cumulative_ms
                    .checked_add(u64::from(duration_ms))
                    .filter(|&ms| ms <= u64::from(u32::MAX))
                    .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
                self.cumulative_ms = next_ms;
                self.frames_read += 1;
                let (w, h) = self.decoder.dimensions();
                Ok(Some(FrameInfo {
                    width: w,
                    height: h,
                    timestamp_ms,
                    duration_ms,
                }))
            }
            Err(ref e) if matches!(e.error(), DecodeError::NoMoreFrames) => Ok(None),
            Err(e) => Err(e.at().at_data(|| self.frames_read)),
        })();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    /// Borrow the current composited frame data.
    ///
    /// Valid after a successful [`decode_next()`](Self::decode_next) call.
    /// The format is RGBA (4 bytes/pixel) if `has_alpha`, otherwise RGB
    /// (3 bytes/pixel), matching [`output_buffer_size`](WebPDecoder::output_buffer_size).
    #[inline]
    pub fn current_frame_data(&self) -> &[u8] {
        &self.buf
    }

    /// Reset the decoder to the first frame.
    pub fn reset(&mut self) -> Result<(), whereat::At<DecodeError>> {
        self.decoder.reset_animation().at()?;
        self.cumulative_ms = 0;
        self.failed = false;
        self.frames_read = 0;
        Ok(())
    }

    /// Reset to frame 0 and decode all frames at once.
    ///
    /// Every frame is a full canvas copy, so the retained total is
    /// `working canvas + frames × canvas`. That aggregate is checked against
    /// `Limits::max_memory` **before** each frame is cloned into the output
    /// vector and fails with [`DecodeError::MemoryLimitExceeded`] when the next
    /// frame would exceed the budget (#78). Use [`Self::next_frame`] /
    /// [`Self::decode_next`] to stream frames under a tighter budget.
    pub fn decode_all(&mut self) -> Result<Vec<AnimFrame>, whereat::At<DecodeError>> {
        self.reset()?;
        let frame_bytes = self.buf.len() as u64;
        let mut retained = frame_bytes;
        let mut frames = Vec::new();
        for _ in 0..self.total_frames {
            let next_retained = retained.saturating_add(frame_bytes);
            if let Some(max) = self.max_memory
                && next_retained > max
            {
                return Err(at!(DecodeError::MemoryLimitExceeded));
            }
            let Some(frame) = self.next_frame()? else {
                break;
            };
            retained = next_retained;
            frames
                .try_reserve(1)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
            frames.push(frame);
        }
        Ok(frames)
    }
}

impl Iterator for AnimationDecoder<'_> {
    type Item = Result<AnimFrame, whereat::At<DecodeError>>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_frame() {
            Ok(Some(frame)) => Some(Ok(frame)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}
