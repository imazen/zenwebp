//! WebP container assembler.
//!
//! Assembles a valid WebP file from pre-encoded bitstream chunks and metadata.
//!
//! # Example
//!
//! ```rust,no_run
//! use zenwebp::mux::{WebPMux, MuxFrame, BlendMethod, DisposeMethod};
//! use zenwebp::decoder::LoopCount;
//!
//! let mut mux = WebPMux::new(320, 240);
//! mux.set_animation([0, 0, 0, 0], LoopCount::Forever);
//!
//! // Add pre-encoded frames
//! mux.push_frame(MuxFrame {
//!     x_offset: 0,
//!     y_offset: 0,
//!     width: 320,
//!     height: 240,
//!     duration_ms: 100,
//!     dispose: DisposeMethod::Background,
//!     blend: BlendMethod::Overwrite,
//!     bitstream: vec![], // VP8L data here
//!     alpha_data: None,
//!     is_lossless: true,
//! })?;
//!
//! let webp_bytes = mux.assemble()?;
//! # Ok::<(), whereat::At<zenwebp::mux::MuxError>>(())
//! ```

use alloc::vec::Vec;

#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use super::demux::{BlendMethod, DisposeMethod, WebPDemuxer};
use super::error::{MuxError, MuxResult};
use crate::decoder::LoopCount;
use crate::encoder::{VecWriter, write_chunk};

/// A single frame to be muxed into a WebP container.
#[derive(Debug, Clone)]
pub struct MuxFrame {
    /// Horizontal offset on the canvas. Must be even.
    pub x_offset: u32,
    /// Vertical offset on the canvas. Must be even.
    pub y_offset: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Frame duration in milliseconds (max 16777215).
    pub duration_ms: u32,
    /// How the frame area is disposed after rendering.
    pub dispose: DisposeMethod,
    /// How the frame is blended onto the canvas.
    pub blend: BlendMethod,
    /// Raw VP8 or VP8L bitstream data.
    pub bitstream: Vec<u8>,
    /// Raw ALPH chunk payload (for lossy frames with separate alpha).
    pub alpha_data: Option<Vec<u8>>,
    /// Whether the bitstream is VP8L (lossless). `false` means VP8 (lossy).
    pub is_lossless: bool,
}

/// Options controlling how [`WebPMux::from_data_with_options`] imports an
/// existing WebP container.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct MuxOptions {
    preserve_unknown_chunks: bool,
}

impl Default for MuxOptions {
    fn default() -> Self {
        Self {
            preserve_unknown_chunks: true,
        }
    }
}

impl MuxOptions {
    /// Create default mux options (`preserve_unknown_chunks = true`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Control whether top-level unknown chunks are preserved when loading an
    /// existing WebP file via [`WebPMux::from_data_with_options`].
    ///
    /// Defaults to `true`. Set to `false` to strip unknown chunks without
    /// copying their payloads.
    #[must_use]
    pub fn with_preserve_unknown_chunks(mut self, preserve: bool) -> Self {
        self.preserve_unknown_chunks = preserve;
        self
    }

    /// Whether top-level unknown chunks are preserved when loading an existing
    /// WebP file.
    #[must_use]
    pub fn preserve_unknown_chunks(&self) -> bool {
        self.preserve_unknown_chunks
    }
}

/// WebP container assembler.
///
/// Builds a complete WebP file from pre-encoded frame data and optional metadata.
/// Supports both single-image and animated WebP output.
pub struct WebPMux {
    canvas_width: u32,
    canvas_height: u32,
    // Animation parameters (None = not animated)
    animation: Option<AnimationParams>,
    // Frames (only used for animated)
    frames: Vec<MuxFrame>,
    // Single image (only used for non-animated)
    single_image: Option<MuxFrame>,
    // Metadata
    icc_profile: Option<Vec<u8>>,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
    // Preserved or caller-supplied top-level unknown chunks in order
    unknown_chunks: Vec<([u8; 4], Vec<u8>)>,
}

#[derive(Debug, Clone)]
struct AnimationParams {
    background_color: [u8; 4],
    loop_count: LoopCount,
}

impl WebPMux {
    pub(crate) fn retained_bytes(&self) -> u64 {
        let frame_bytes = |frame: &MuxFrame| {
            frame.bitstream.len() as u64 + frame.alpha_data.as_ref().map_or(0, |v| v.len() as u64)
        };
        self.frames.iter().map(frame_bytes).sum::<u64>()
            + self.single_image.as_ref().map_or(0, frame_bytes)
            + self.icc_profile.as_ref().map_or(0, |v| v.len() as u64)
            + self.exif.as_ref().map_or(0, |v| v.len() as u64)
            + self.xmp.as_ref().map_or(0, |v| v.len() as u64)
            + self
                .unknown_chunks
                .iter()
                .map(|(_, v)| v.len() as u64)
                .sum::<u64>()
    }

    /// Create a new mux assembler with the given canvas dimensions.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            canvas_width: width,
            canvas_height: height,
            animation: None,
            frames: Vec::new(),
            single_image: None,
            icc_profile: None,
            exif: None,
            xmp: None,
            unknown_chunks: Vec::new(),
        }
    }

    /// Parse an existing WebP file into a mux assembler.
    ///
    /// This allows modifying an existing file (e.g., adding metadata, replacing frames).
    ///
    /// Top-level unknown chunks are preserved in file order by default; use
    /// [`from_data_with_options`](Self::from_data_with_options),
    /// [`retain_unknown_chunks`](Self::retain_unknown_chunks), or
    /// [`clear_unknown_chunks`](Self::clear_unknown_chunks) to strip or filter
    /// them. Duplicate `ICCP`, `EXIF`, and `XMP ` chunks are deduplicated to
    /// the first occurrence.
    #[track_caller]
    pub fn from_data(data: &[u8]) -> MuxResult<Self> {
        Self::from_data_with_options(data, &MuxOptions::default()).at()
    }

    /// Parse an existing WebP file into a mux assembler using the given [`MuxOptions`].
    ///
    /// Duplicate `ICCP`, `EXIF`, and `XMP ` chunks are deduplicated to the
    /// first occurrence. When `options.preserve_unknown_chunks()` is `true`
    /// (the default), top-level unknown chunks are retained in file order; when
    /// `false`, they are skipped without copying their payloads.
    #[track_caller]
    pub fn from_data_with_options(data: &[u8], options: &MuxOptions) -> MuxResult<Self> {
        let demuxer = WebPDemuxer::new(data).at()?;
        let mut mux = Self::new(demuxer.canvas_width(), demuxer.canvas_height());

        if let Some(icc) = demuxer.icc_profile() {
            mux.icc_profile = Some(icc.to_vec());
        }
        if let Some(exif) = demuxer.exif() {
            mux.exif = Some(exif.to_vec());
        }
        if let Some(xmp) = demuxer.xmp() {
            mux.xmp = Some(xmp.to_vec());
        }
        if options.preserve_unknown_chunks {
            mux.unknown_chunks = demuxer
                .unknown_chunks()
                .map(|(fourcc, payload)| (fourcc, payload.to_vec()))
                .collect();
        }

        if demuxer.is_animated() {
            mux.animation = Some(AnimationParams {
                background_color: demuxer.background_color(),
                loop_count: demuxer.loop_count(),
            });

            for frame in demuxer.frames() {
                mux.frames.push(MuxFrame {
                    x_offset: frame.x_offset,
                    y_offset: frame.y_offset,
                    width: frame.width,
                    height: frame.height,
                    duration_ms: frame.duration_ms,
                    dispose: frame.dispose,
                    blend: frame.blend,
                    bitstream: frame.bitstream.to_vec(),
                    alpha_data: frame.alpha_data.map(|d| d.to_vec()),
                    is_lossless: !frame.is_lossy,
                });
            }
        } else if let Some(frame) = demuxer.frame(1) {
            mux.single_image = Some(MuxFrame {
                x_offset: 0,
                y_offset: 0,
                width: frame.width,
                height: frame.height,
                duration_ms: 0,
                dispose: DisposeMethod::None,
                blend: BlendMethod::Overwrite,
                bitstream: frame.bitstream.to_vec(),
                alpha_data: frame.alpha_data.map(|d| d.to_vec()),
                is_lossless: !frame.is_lossy,
            });
        }

        Ok(mux)
    }

    /// Set ICC profile metadata.
    pub fn set_icc_profile(&mut self, data: Vec<u8>) {
        self.icc_profile = Some(data);
    }

    /// Get ICC profile metadata.
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc_profile.as_deref()
    }

    /// Set EXIF metadata.
    pub fn set_exif(&mut self, data: Vec<u8>) {
        self.exif = Some(data);
    }

    /// Get EXIF metadata.
    pub fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// Set XMP metadata.
    pub fn set_xmp(&mut self, data: Vec<u8>) {
        self.xmp = Some(data);
    }

    /// Get XMP metadata.
    pub fn xmp(&self) -> Option<&[u8]> {
        self.xmp.as_deref()
    }

    /// Remove ICC profile metadata.
    pub fn clear_icc_profile(&mut self) {
        self.icc_profile = None;
    }

    /// Remove EXIF metadata.
    pub fn clear_exif(&mut self) {
        self.exif = None;
    }

    /// Remove XMP metadata.
    pub fn clear_xmp(&mut self) {
        self.xmp = None;
    }

    /// Iterate over top-level unknown chunks that will be written by
    /// [`assemble`](Self::assemble), in order.
    pub fn unknown_chunks(&self) -> impl ExactSizeIterator<Item = ([u8; 4], &[u8])> + '_ {
        self.unknown_chunks
            .iter()
            .map(|(fourcc, data)| (*fourcc, data.as_slice()))
    }

    /// Append a custom top-level chunk to be written by [`assemble`](Self::assemble).
    ///
    /// Rejects standard/reserved WebP FourCCs (`RIFF`, `WEBP`, `VP8X`, `VP8 `,
    /// `VP8L`, `ALPH`, `ANIM`, `ANMF`, `ICCP`, `EXIF`, `XMP `). Presence of any
    /// unknown chunk causes a still image to be assembled in extended (`VP8X`)
    /// format.
    #[track_caller]
    pub fn add_unknown_chunk(&mut self, fourcc: [u8; 4], data: Vec<u8>) -> MuxResult<()> {
        if crate::container::is_known_fourcc(fourcc) {
            return Err(at!(MuxError::InvalidFormat(alloc::format!(
                "cannot add standard WebP chunk {:?} as an unknown chunk",
                fourcc
            ))));
        }
        self.unknown_chunks.push((fourcc, data));
        Ok(())
    }

    /// Keep only the unknown chunks for which `f(fourcc, payload)` returns `true`.
    pub fn retain_unknown_chunks(&mut self, mut f: impl FnMut([u8; 4], &[u8]) -> bool) {
        self.unknown_chunks
            .retain(|(fourcc, data)| f(*fourcc, data.as_slice()));
    }

    /// Remove all stored top-level unknown chunks.
    pub fn clear_unknown_chunks(&mut self) {
        self.unknown_chunks.clear();
    }

    /// Configure this mux for animation output.
    ///
    /// The `background_color` is in BGRA byte order as per the WebP spec.
    pub fn set_animation(&mut self, background_color: [u8; 4], loop_count: LoopCount) {
        self.animation = Some(AnimationParams {
            background_color,
            loop_count,
        });
    }

    /// Add a frame to the animation.
    ///
    /// Frame offsets must be even. The frame must fit within the canvas.
    #[track_caller]
    pub fn push_frame(&mut self, frame: MuxFrame) -> MuxResult<()> {
        validate_frame_region(
            self.canvas_width,
            self.canvas_height,
            frame.width,
            frame.height,
            frame.x_offset,
            frame.y_offset,
        )?;
        // The ANMF duration field is 24 bits; `write_u24_le` used to truncate
        // anything larger silently (#78).
        if frame.duration_ms > 0x00FF_FFFF {
            return Err(whereat::at!(MuxError::FrameDurationTooLarge {
                duration_ms: frame.duration_ms,
            }));
        }
        self.frames.push(frame);
        Ok(())
    }

    /// Set a single (non-animated) image.
    pub fn set_image(&mut self, frame: MuxFrame) {
        self.single_image = Some(frame);
    }

    /// Number of animation frames.
    pub fn num_frames(&self) -> u32 {
        self.frames.len() as u32
    }

    /// Convert a 1-frame animation to a static image.
    ///
    /// Moves the single frame from the animation frames list to the
    /// static `single_image` slot and clears the animation flag.
    /// No-op unless there is exactly 1 animation frame and it covers the
    /// whole canvas at offset (0, 0), as in libwebp's `MuxCleanup`; a still
    /// cannot carry a smaller frame's canvas size or offset.
    pub fn downgrade_single_frame_to_static(&mut self) {
        let full_canvas = |f: &MuxFrame| {
            f.x_offset == 0
                && f.y_offset == 0
                && f.width == self.canvas_width
                && f.height == self.canvas_height
        };
        if self.animation.is_some() && self.frames.len() == 1 && full_canvas(&self.frames[0]) {
            let frame = self.frames.pop().unwrap();
            self.animation = None;
            self.single_image = Some(frame);
        }
    }

    /// Assemble the final WebP file.
    #[track_caller]
    pub fn assemble(&self) -> MuxResult<Vec<u8>> {
        // VP8X stores `canvas - 1` in 24 bits; a zero canvas (reachable via
        // `new(0, _)` or `from_data` on a zero-width VP8 header the demuxer
        // accepts) underflowed that field — panic in debug, a 16 MP canvas
        // in release (#78).
        if self.canvas_width == 0
            || self.canvas_height == 0
            || self.canvas_width > 1 << 24
            || self.canvas_height > 1 << 24
        {
            return Err(at!(MuxError::InvalidDimensions {
                width: self.canvas_width,
                height: self.canvas_height,
            }));
        }
        if self.animation.is_some() {
            self.assemble_animated().at_named("assemble animated WebP")
        } else {
            self.assemble_single().at_named("assemble still WebP")
        }
    }

    fn assemble_single(&self) -> MuxResult<Vec<u8>> {
        let frame = self
            .single_image
            .as_ref()
            .ok_or_else(|| at!(MuxError::NoFrames))?;

        let frame_chunk = if frame.is_lossless { b"VP8L" } else { b"VP8 " };
        let has_alpha = frame.alpha_data.is_some() || frame.is_lossless;

        let needs_extended = self.icc_profile.is_some()
            || self.exif.is_some()
            || self.xmp.is_some()
            || frame.alpha_data.is_some()
            || !self.unknown_chunks.is_empty();

        if !needs_extended {
            // Simple container
            let riff_total = checked_riff_total(4u64 + padded_chunk_len(frame.bitstream.len()))?;
            let mut out = Vec::with_capacity(riff_total as usize + 8);
            out.write_all(b"RIFF");
            out.write_u32_le(riff_total);
            out.write_all(b"WEBP");
            write_chunk(&mut out, frame_chunk, &frame.bitstream);
            return Ok(out);
        }

        // Extended container
        let mut total = 4u64 + padded_chunk_len(10); // "WEBP" + VP8X

        if let Some(icc) = &self.icc_profile {
            total += padded_chunk_len(icc.len());
        }
        if let Some(alpha) = &frame.alpha_data {
            total += padded_chunk_len(alpha.len());
        }
        total += padded_chunk_len(frame.bitstream.len());
        if let Some(exif) = &self.exif {
            total += padded_chunk_len(exif.len());
        }
        if let Some(xmp) = &self.xmp {
            total += padded_chunk_len(xmp.len());
        }
        for (_, payload) in &self.unknown_chunks {
            total += padded_chunk_len(payload.len());
        }
        let total = checked_riff_total(total)?;

        let mut out = Vec::with_capacity(total as usize + 8);
        out.write_all(b"RIFF");
        out.write_u32_le(total);
        out.write_all(b"WEBP");

        // VP8X
        let mut flags = 0u8;
        if self.xmp.is_some() {
            flags |= 1 << 2;
        }
        if self.exif.is_some() {
            flags |= 1 << 3;
        }
        if has_alpha {
            flags |= 1 << 4;
        }
        if self.icc_profile.is_some() {
            flags |= 1 << 5;
        }

        let mut vp8x = Vec::with_capacity(10);
        vp8x.push(flags);
        vp8x.write_all(&[0; 3]); // reserved
        vp8x.write_u24_le(self.canvas_width - 1);
        vp8x.write_u24_le(self.canvas_height - 1);
        write_chunk(&mut out, b"VP8X", &vp8x);

        if let Some(icc) = &self.icc_profile {
            write_chunk(&mut out, b"ICCP", icc);
        }
        if let Some(alpha) = &frame.alpha_data {
            write_chunk(&mut out, b"ALPH", alpha);
        }
        write_chunk(&mut out, frame_chunk, &frame.bitstream);
        if let Some(exif) = &self.exif {
            write_chunk(&mut out, b"EXIF", exif);
        }
        if let Some(xmp) = &self.xmp {
            write_chunk(&mut out, b"XMP ", xmp);
        }
        for (fourcc, payload) in &self.unknown_chunks {
            write_chunk(&mut out, fourcc, payload);
        }

        Ok(out)
    }

    fn assemble_animated(&self) -> MuxResult<Vec<u8>> {
        if self.frames.is_empty() {
            return Err(at!(MuxError::NoFrames));
        }

        let anim = self.animation.as_ref().unwrap();

        // Calculate total size
        let mut total = 4u64 + padded_chunk_len(10); // "WEBP" + VP8X
        if let Some(icc) = &self.icc_profile {
            total += padded_chunk_len(icc.len());
        }
        total += padded_chunk_len(6); // ANIM chunk

        for frame in &self.frames {
            let anmf_payload_size = self.anmf_payload_size(frame);
            total += padded_chunk_len(anmf_payload_size);
        }

        if let Some(exif) = &self.exif {
            total += padded_chunk_len(exif.len());
        }
        if let Some(xmp) = &self.xmp {
            total += padded_chunk_len(xmp.len());
        }
        for (_, payload) in &self.unknown_chunks {
            total += padded_chunk_len(payload.len());
        }
        let total = checked_riff_total(total)?;

        let mut out = Vec::with_capacity(total as usize + 8);
        out.write_all(b"RIFF");
        out.write_u32_le(total);
        out.write_all(b"WEBP");

        // VP8X flags
        let has_alpha = self
            .frames
            .iter()
            .any(|f| f.alpha_data.is_some() || f.is_lossless);
        let mut flags = 0u8;
        if self.xmp.is_some() {
            flags |= 1 << 2;
        }
        if self.exif.is_some() {
            flags |= 1 << 3;
        }
        if has_alpha {
            flags |= 1 << 4;
        }
        if self.icc_profile.is_some() {
            flags |= 1 << 5;
        }
        flags |= 1 << 1; // animation flag

        let mut vp8x = Vec::with_capacity(10);
        vp8x.push(flags);
        vp8x.write_all(&[0; 3]);
        vp8x.write_u24_le(self.canvas_width - 1);
        vp8x.write_u24_le(self.canvas_height - 1);
        write_chunk(&mut out, b"VP8X", &vp8x);

        if let Some(icc) = &self.icc_profile {
            write_chunk(&mut out, b"ICCP", icc);
        }

        // ANIM chunk
        let mut anim_data = Vec::with_capacity(6);
        anim_data.write_all(&anim.background_color);
        let lc = match anim.loop_count {
            LoopCount::Forever => 0u16,
            LoopCount::Times(n) => n.get(),
        };
        anim_data.write_u16_le(lc);
        write_chunk(&mut out, b"ANIM", &anim_data);

        // ANMF chunks
        for frame in &self.frames {
            self.write_anmf(&mut out, frame);
        }

        if let Some(exif) = &self.exif {
            write_chunk(&mut out, b"EXIF", exif);
        }
        if let Some(xmp) = &self.xmp {
            write_chunk(&mut out, b"XMP ", xmp);
        }
        for (fourcc, payload) in &self.unknown_chunks {
            write_chunk(&mut out, fourcc, payload);
        }

        Ok(out)
    }

    fn anmf_payload_size(&self, frame: &MuxFrame) -> usize {
        let mut size = 16usize; // ANMF header fields (6*3 + 1 = 16 bytes... no: 3+3+3+3+3+1 = 16)
        if let Some(alpha) = &frame.alpha_data {
            size += 8 + alpha.len() + (alpha.len() & 1); // ALPH chunk
        }
        size += 8 + frame.bitstream.len() + (frame.bitstream.len() & 1); // VP8/VP8L chunk
        size
    }

    fn write_anmf(&self, out: &mut Vec<u8>, frame: &MuxFrame) {
        let payload_size = self.anmf_payload_size(frame);

        // ANMF chunk header
        out.write_all(b"ANMF");
        out.write_u32_le(payload_size as u32);

        // ANMF payload: offsets stored in 2-pixel units
        out.write_u24_le(frame.x_offset / 2);
        out.write_u24_le(frame.y_offset / 2);
        out.write_u24_le(frame.width - 1);
        out.write_u24_le(frame.height - 1);
        out.write_u24_le(frame.duration_ms);

        let mut flags = 0u8;
        if matches!(frame.dispose, DisposeMethod::Background) {
            flags |= 1;
        }
        if matches!(frame.blend, BlendMethod::Overwrite) {
            flags |= 2;
        }
        out.push(flags);

        // Sub-chunks
        if let Some(alpha) = &frame.alpha_data {
            write_chunk(out, b"ALPH", alpha);
        }

        let frame_chunk = if frame.is_lossless { b"VP8L" } else { b"VP8 " };
        write_chunk(out, frame_chunk, &frame.bitstream);
    }
}

/// Total bytes occupied by a RIFF chunk (8-byte header + payload + odd pad byte).
#[inline]
const fn padded_chunk_len(payload_len: usize) -> u64 {
    let n = payload_len as u64;
    8 + n + (n & 1)
}

/// Convert a `u64` RIFF payload size into `u32`, rejecting files exceeding the
/// 4 GiB RIFF container limit.
fn checked_riff_total(total: u64) -> MuxResult<u32> {
    u32::try_from(total)
        .map_err(|_| at!(MuxError::InvalidFormat("RIFF size exceeds u32::MAX".into())))
}

/// Shared admission check for a mux frame and the native animation encoder.
pub(crate) fn validate_frame_region(
    canvas_width: u32,
    canvas_height: u32,
    width: u32,
    height: u32,
    x_offset: u32,
    y_offset: u32,
) -> MuxResult<()> {
    if !x_offset.is_multiple_of(2) || !y_offset.is_multiple_of(2) {
        return Err(whereat::at!(MuxError::OddFrameOffset {
            x: x_offset,
            y: y_offset,
        }));
    }
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return Err(whereat::at!(MuxError::InvalidDimensions { width, height }));
    }
    // Sum in u64: an offset near u32::MAX wrapped the u32 sum back under
    // the canvas size and the frame was accepted (#78).
    if u64::from(x_offset) + u64::from(width) > u64::from(canvas_width)
        || u64::from(y_offset) + u64::from(height) > u64::from(canvas_height)
    {
        return Err(whereat::at!(MuxError::FrameOutsideCanvas {
            x: x_offset,
            y: y_offset,
            width,
            height,
            canvas_width,
            canvas_height,
        }));
    }
    Ok(())
}
