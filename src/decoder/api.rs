use alloc::string::String;
use thiserror::Error;
use whereat::{ResultAtExt, at};

/// Errors that can occur when attempting to decode a WebP image
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DecodeError {
    /// An IO error occurred while reading the file
    #[cfg(feature = "std")]
    #[error("IO Error: {0}")]
    IoError(#[from] std::io::Error),

    /// RIFF's "RIFF" signature not found or invalid
    #[error("Invalid RIFF signature: {0:x?}")]
    RiffSignatureInvalid([u8; 4]),

    /// WebP's "WEBP" signature not found or invalid
    #[error("Invalid WebP signature: {0:x?}")]
    WebpSignatureInvalid([u8; 4]),

    /// An expected chunk was missing
    #[error("An expected chunk was missing")]
    ChunkMissing,

    /// Chunk Header was incorrect or invalid in its usage
    #[error("Invalid Chunk header: {0:x?}")]
    ChunkHeaderInvalid([u8; 4]),

    /// The ALPH chunk preprocessing info flag was invalid
    #[error("Alpha chunk preprocessing flag invalid")]
    InvalidAlphaPreprocessing,

    /// Invalid compression method
    #[error("Invalid compression method")]
    InvalidCompressionMethod,

    /// Alpha chunk doesn't match the frame's size
    #[error("Alpha chunk size mismatch")]
    AlphaChunkSizeMismatch,

    /// Image is too large, either for the platform's pointer size or generally
    #[error("Image too large")]
    ImageTooLarge,

    /// Frame would go out of the canvas
    #[error("Frame outside image")]
    FrameOutsideImage,

    /// Signature of 0x2f not found
    #[error("Invalid lossless signature: {0:x?}")]
    LosslessSignatureInvalid(u8),

    /// Version Number was not zero
    #[error("Invalid lossless version number: {0}")]
    VersionNumberInvalid(u8),

    /// Invalid color cache bits
    #[error("Invalid color cache bits: {0}")]
    InvalidColorCacheBits(u8),

    /// An invalid Huffman code was encountered
    #[error("Invalid Huffman code")]
    HuffmanError,

    /// The bitstream was somehow corrupt
    #[error("Corrupt bitstream")]
    BitStreamError,

    /// The transforms specified were invalid
    #[error("Invalid transform")]
    TransformError,

    /// VP8's `[0x9D, 0x01, 0x2A]` magic not found or invalid
    #[error("Invalid VP8 magic: {0:x?}")]
    Vp8MagicInvalid([u8; 3]),

    /// VP8 Decoder initialisation wasn't provided with enough data
    #[error("Not enough VP8 init data")]
    NotEnoughInitData,

    /// At time of writing, only the YUV colour-space encoded as `0` is specified
    #[error("Invalid VP8 color space: {0}")]
    ColorSpaceInvalid(u8),

    /// LUMA prediction mode was not recognised
    #[error("Invalid VP8 luma prediction mode: {0}")]
    LumaPredictionModeInvalid(i8),

    /// Intra-prediction mode was not recognised
    #[error("Invalid VP8 intra prediction mode: {0}")]
    IntraPredictionModeInvalid(i8),

    /// Chroma prediction mode was not recognised
    #[error("Invalid VP8 chroma prediction mode: {0}")]
    ChromaPredictionModeInvalid(i8),

    /// Inconsistent image sizes
    #[error("Inconsistent image sizes")]
    InconsistentImageSizes,

    /// The file may be valid, but this crate doesn't support decoding it.
    #[error("Unsupported feature: {0}")]
    UnsupportedFeature(String),

    /// Invalid function call or parameter
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Memory limit exceeded
    #[error("Memory limit exceeded")]
    MemoryLimitExceeded,

    /// Invalid chunk size
    #[error("Invalid chunk size")]
    InvalidChunkSize,

    /// No more frames in image
    #[error("No more frames")]
    NoMoreFrames,

    /// Decoding was cancelled via a [`enough::Stop`] token.
    #[error("Decoding cancelled: {0}")]
    Cancelled(enough::StopReason),

    /// Unsupported codec operation.
    #[error("{0}")]
    UnsupportedOperation(#[from] zencodec::UnsupportedOperation),
}

/// Result type alias using `At<DecodeError>` for automatic location tracking.
///
/// Errors wrapped in `At<>` automatically capture file and line information,
/// making debugging easier in production environments.
pub type DecodeResult<T> = core::result::Result<T, whereat::At<DecodeError>>;

impl From<enough::StopReason> for DecodeError {
    fn from(reason: enough::StopReason) -> Self {
        Self::Cancelled(reason)
    }
}

// Codec-agnostic error taxonomy (zencodec PR #103/#116, origin-first two-level
// reshape). Maps every `DecodeError` variant to exactly one coarse
// `ErrorCategory` so consumers can route on the category (HTTP status, retry
// policy, logging) without naming this enum.
impl zencodec::errors::CategorizedError for DecodeError {
    fn codec_name(&self) -> Option<&'static str> {
        Some("zenwebp")
    }

    fn category(&self) -> zencodec::ErrorCategory {
        use zencodec::errors::{
            ErrorCategory as C, ImageError as IE, InvalidKind as IK, LimitKind as L,
            RequestError as RE, ResourceError as ReE, UnsupportedImageKind as UIK,
        };
        match self {
            // === I/O ===
            #[cfg(feature = "std")]
            DecodeError::IoError(_) => C::Io(zencodec::errors::CodecIoKind::opaque()),

            // === Malformed / corrupt bitstream content ===
            DecodeError::RiffSignatureInvalid(_)
            | DecodeError::WebpSignatureInvalid(_)
            | DecodeError::ChunkMissing
            | DecodeError::ChunkHeaderInvalid(_)
            | DecodeError::InvalidAlphaPreprocessing
            | DecodeError::InvalidCompressionMethod
            | DecodeError::AlphaChunkSizeMismatch
            | DecodeError::FrameOutsideImage
            | DecodeError::LosslessSignatureInvalid(_)
            | DecodeError::VersionNumberInvalid(_)
            | DecodeError::InvalidColorCacheBits(_)
            | DecodeError::HuffmanError
            | DecodeError::BitStreamError
            | DecodeError::TransformError
            | DecodeError::Vp8MagicInvalid(_)
            | DecodeError::ColorSpaceInvalid(_)
            | DecodeError::LumaPredictionModeInvalid(_)
            | DecodeError::IntraPredictionModeInvalid(_)
            | DecodeError::ChromaPredictionModeInvalid(_)
            | DecodeError::InconsistentImageSizes
            | DecodeError::InvalidChunkSize => C::Image(IE::Malformed),

            // === Truncated / insufficient input ===
            DecodeError::NotEnoughInitData => C::Image(IE::UnexpectedEof),
            // Animation-iteration end is a NORMAL control-flow signal, not
            // truncated/incomplete image bytes — deliberately NOT
            // `Image(UnexpectedEof)`. The crate's own idiomatic entry point
            // (`AnimationDecoder::next_frame`/`decode_next`,
            // `mux/anim_decode.rs`) already intercepts this exact variant and
            // turns it into a clean `Ok(None)` before it ever reaches a
            // caller inspecting `category()`; it only surfaces as a `category()`-
            // visible `Err` when a caller drives the lower-level
            // `WebPDecoder::read_frame` directly, one call past `num_frames()`
            // (both are public, so the caller can and should check before
            // calling again). That is exactly `InvalidKind::State` — "the
            // operation was invoked ... out of sequence" — a caller-request
            // fault, not an image-bytes fault. Mapping it to `Image(_)` would
            // also make it silently pass the truncation-conformance check's
            // "is this OK" tolerance (`is_incomplete_input_category` accepts
            // the whole `Image(_)` arm), which is wrong: this has nothing to
            // do with a truncated bitstream.
            DecodeError::NoMoreFrames => C::Request(RE::Invalid(IK::State)),

            // === Format handled, but the bitstream uses an unimplemented feature ===
            DecodeError::UnsupportedFeature(_) => C::Image(IE::Unsupported(UIK::Feature)),

            // === Caller-supplied parameter invalid (not the image's fault) ===
            DecodeError::InvalidParameter(_) => C::Request(RE::Invalid(IK::Parameters)),

            // === Resource limits (closest LimitKind) ===
            // "Image too large" caps total image extent, so Pixels is the fit.
            DecodeError::ImageTooLarge => C::Resource(ReE::Limits(L::Pixels)),
            DecodeError::MemoryLimitExceeded => C::Resource(ReE::Limits(L::Memory)),

            // === Cancellation — delegate to the StopReason cause type ===
            // (TimedOut vs Cancelled is preserved through the delegation.)
            DecodeError::Cancelled(reason) => reason.category(),

            // === Unsupported codec operation — delegate to the zencodec cause type ===
            DecodeError::UnsupportedOperation(op) => op.category(),
        }
    }
}

// Core decoder implementation using SliceReader for no_std compatibility
use alloc::format;
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroU16;
use core::ops::Range;

use hashbrown::HashMap;

use super::extended::{self, WebPExtendedInfo, get_alpha_predictor, read_alpha_chunk};
use super::lossless::{
    EmitRowsFn, LosslessDecoder, emit_argb_rows, emit_bgr_rows, emit_bgra_rows, emit_rgb_rows,
    emit_rgba_rows,
};
use super::vp8v2::{DecoderContext, OutputFormat};
use crate::slice_reader::SliceReader;

/// All possible RIFF chunks in a WebP image file
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Hash, Eq)]
pub(crate) enum WebPRiffChunk {
    RIFF,
    WEBP,
    VP8,
    VP8L,
    VP8X,
    ANIM,
    ANMF,
    ALPH,
    ICCP,
    EXIF,
    XMP,
    Unknown([u8; 4]),
}

impl WebPRiffChunk {
    pub(crate) const fn from_fourcc(chunk_fourcc: [u8; 4]) -> Self {
        match &chunk_fourcc {
            b"RIFF" => Self::RIFF,
            b"WEBP" => Self::WEBP,
            b"VP8 " => Self::VP8,
            b"VP8L" => Self::VP8L,
            b"VP8X" => Self::VP8X,
            b"ANIM" => Self::ANIM,
            b"ANMF" => Self::ANMF,
            b"ALPH" => Self::ALPH,
            b"ICCP" => Self::ICCP,
            b"EXIF" => Self::EXIF,
            b"XMP " => Self::XMP,
            _ => Self::Unknown(chunk_fourcc),
        }
    }

    pub(crate) const fn to_fourcc(self) -> [u8; 4] {
        match self {
            Self::RIFF => *b"RIFF",
            Self::WEBP => *b"WEBP",
            Self::VP8 => *b"VP8 ",
            Self::VP8L => *b"VP8L",
            Self::VP8X => *b"VP8X",
            Self::ANIM => *b"ANIM",
            Self::ANMF => *b"ANMF",
            Self::ALPH => *b"ALPH",
            Self::ICCP => *b"ICCP",
            Self::EXIF => *b"EXIF",
            Self::XMP => *b"XMP ",
            Self::Unknown(fourcc) => fourcc,
        }
    }

    pub(crate) const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown(_))
    }
}

// enum WebPImage {
//     Lossy(VP8Frame),
//     Lossless(LosslessFrame),
//     Extended(ExtendedImage),
// }

enum ImageKind {
    Lossy,
    Lossless,
    Extended(WebPExtendedInfo),
}

struct AnimationState {
    failed: bool,
    next_frame: u32,
    next_frame_start: u64,
    dispose_next_frame: bool,
    previous_frame_width: u32,
    previous_frame_height: u32,
    previous_frame_x_offset: u32,
    previous_frame_y_offset: u32,
    /// The previous frame was composited as a keyframe (libwebp's
    /// `prev_frame_was_keyframe`), part of the next frame's keyframe test.
    previous_frame_was_keyframe: bool,
    canvas: Option<Vec<u8>>,
    /// Reusable scratch buffer for per-frame decode data.
    /// Avoids allocating a fresh Vec<u8> for every animation frame.
    frame_scratch: Vec<u8>,
    /// Reusable decoder context for lossy VP8 frames in animations and still VP8.
    /// Lazily heap-allocated on the first lossy frame so lossless decodes and header
    /// probes never allocate lossy `FrameTables` or bloat `WebPDecoder` on the stack.
    ctx: Option<alloc::boxed::Box<DecoderContext>>,
}
impl AnimationState {
    #[inline]
    fn ctx_mut(&mut self) -> &mut DecoderContext {
        self.ctx
            .get_or_insert_with(|| alloc::boxed::Box::new(DecoderContext::new()))
    }
}
impl Default for AnimationState {
    fn default() -> Self {
        Self {
            failed: false,
            next_frame: 0,
            next_frame_start: 0,
            dispose_next_frame: true,
            previous_frame_width: 0,
            previous_frame_height: 0,
            previous_frame_x_offset: 0,
            previous_frame_y_offset: 0,
            previous_frame_was_keyframe: false,
            canvas: None,
            frame_scratch: Vec::new(),
            ctx: None,
        }
    }
}

/// Number of times that an animation loops.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LoopCount {
    /// The animation loops forever.
    Forever,
    /// Each frame of the animation is displayed the specified number of times.
    Times(NonZeroU16),
}

impl core::fmt::Display for LoopCount {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LoopCount::Forever => f.write_str("infinite"),
            LoopCount::Times(n) => write!(f, "{} time{}", n, if n.get() == 1 { "" } else { "s" }),
        }
    }
}

impl From<u16> for LoopCount {
    fn from(n: u16) -> Self {
        match NonZeroU16::new(n) {
            None => LoopCount::Forever,
            Some(n) => LoopCount::Times(n),
        }
    }
}

/// WebP decoder configuration. Reusable across requests.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeConfig {
    /// Upsampling method for lossy chroma reconstruction. Default: `Bilinear`.
    pub upsampling: UpsamplingMethod,

    /// Decode limits for dimensions, memory, frame count, etc.
    pub limits: super::limits::Limits,

    /// Chroma dithering strength for lossy decoding (0-100, 0=off). Default: 0.
    /// Adds noise to U/V planes to hide banding at low quality settings.
    /// libwebp defaults to 0 in both simple and advanced APIs.
    pub dithering_strength: u8,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            upsampling: UpsamplingMethod::Bilinear,
            limits: super::limits::Limits::default(),
            dithering_strength: 0,
        }
    }
}

impl DecodeConfig {
    /// Set the upsampling method.
    #[must_use]
    pub fn upsampling(mut self, method: UpsamplingMethod) -> Self {
        self.upsampling = method;
        self
    }

    /// Set decode limits.
    #[must_use]
    pub fn limits(mut self, limits: super::limits::Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Set maximum dimensions.
    #[must_use]
    pub fn max_dimensions(mut self, width: u32, height: u32) -> Self {
        self.limits = self.limits.max_dimensions(width, height);
        self
    }

    /// Set maximum memory usage.
    #[must_use]
    pub fn max_memory(mut self, bytes: u64) -> Self {
        self.limits = self.limits.max_memory(bytes);
        self
    }

    /// Disable fancy upsampling.
    #[must_use]
    pub fn no_fancy_upsampling(mut self) -> Self {
        self.upsampling = UpsamplingMethod::Simple;
        self
    }

    /// Set chroma dithering strength (0=off, 100=max). Default: 0.
    ///
    /// Adds random noise to U/V chroma planes after loop filtering to hide
    /// banding artifacts from coarse chroma quantization at low quality settings.
    #[must_use]
    pub fn with_dithering_strength(mut self, strength: u8) -> Self {
        self.dithering_strength = strength;
        self
    }

    pub(crate) fn to_options(&self) -> WebPDecodeOptions {
        WebPDecodeOptions {
            lossy_upsampling: self.upsampling,
            dithering_strength: self.dithering_strength,
        }
    }
}

/// Decoding request that borrows configuration and input data.
///
/// # Example
///
/// ```rust,no_run
/// use zenwebp::{DecodeConfig, DecodeRequest};
///
/// let config = DecodeConfig::default();
/// let webp_data: &[u8] = &[]; // your WebP data
/// let pixels = DecodeRequest::new(&config, webp_data).decode()?;
/// println!("{}x{} ({:?})", pixels.width(), pixels.height(), pixels.format());
/// # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
/// ```
pub struct DecodeRequest<'a> {
    config: &'a DecodeConfig,
    data: &'a [u8],
    stop: Option<&'a dyn enough::Stop>,
    pulse: Option<&'a dyn how_far::Pulse>,
}

impl<'a> DecodeRequest<'a> {
    /// Create a new decoding request.
    #[must_use]
    pub fn new(config: &'a DecodeConfig, data: &'a [u8]) -> Self {
        Self {
            config,
            data,
            stop: None,
            pulse: None,
        }
    }

    /// Set a cooperative cancellation token.
    #[must_use]
    pub fn stop(mut self, stop: &'a dyn enough::Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Report progress to, and take cancellation from, a [`how_far::Pulse`].
    ///
    /// The image height is declared as the pulse's total and decoded rows
    /// advance it (one unit for the first frame of an animation). Checked
    /// together with any [`stop`](Self::stop) token.
    #[must_use]
    pub fn pulse(mut self, pulse: &'a dyn how_far::Pulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    /// Decode to the image's native pixel format as a [`zenpixels::PixelBuf`].
    ///
    /// Returns [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8) when the
    /// image has alpha, or [`SampleLayout::RGB8`](zenpixels::SampleLayout::RGB8)
    /// when opaque — avoiding unnecessary alpha expansion or stripping.
    /// Attaches the embedded ICC profile (`ICCP` chunk) to the buffer's
    /// [`PixelFormat`](zenpixels::PixelFormat) and [`ColorOrigin`](zenpixels::ColorOrigin)
    /// when present; otherwise tags the buffer as sRGB.
    ///
    /// For flat raw byte tuples `(Vec<u8>, u32, u32)`, use [`crate::oneshot`].
    pub fn decode(self) -> DecodeResult<zenpixels::PixelBuf> {
        let options = self.config.to_options();
        let limits = &self.config.limits;
        let mut decoder = WebPDecoder::new_with_options_and_limits(
            self.data,
            options,
            limits.clone(),
            self.stop,
            self.pulse,
        )?;
        let (w, h) = decoder.dimensions();
        let has_alpha = decoder.has_alpha();
        let output_size = decoder
            .output_buffer_size()
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let layout = if has_alpha {
            zenpixels::SampleLayout::RGBA8
        } else {
            zenpixels::SampleLayout::RGB8
        };
        // Validate memory budget and ICC color profile *before* allocating or
        // decoding pixels — single container walk, no second demuxer.
        limits.check_memory(output_size)?;
        let (mut spec, origin, orientation) =
            decoder.decoded_color_and_orientation(layout, false, output_size)?;

        // On static VP8L streams whose header clears `alpha_is_used`, decode into
        // RGBA (`4 B/px`, strictly budgeted) and check the actual alpha bytes
        // before stripping so real transparency is never silently dropped — and a
        // tight cap between 3 and 4 B/px returns `MemoryLimitExceeded` instead of
        // changing output transparency. When all pixels are opaque, compact
        // `RGBA -> RGB` **in place** (no second full-frame allocation).
        let pixels = if decoder.is_static_lossless() && !has_alpha {
            let rgba_bytes = (w as usize)
                .checked_mul(h as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
            let icc_len = decoder
                .chunks
                .get(&WebPRiffChunk::ICCP)
                .map_or(0, |r| (r.end - r.start) as usize);
            let live_bytes = rgba_bytes.saturating_add(icc_len);
            limits.check_memory(live_bytes)?;
            let mut rgba = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, rgba_bytes)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
            decoder
                .read_lossless_into(&mut rgba, (w as usize) * 4, emit_rgba_rows)
                .at()?;
            let mut any_transparent = false;
            for (y, row) in rgba.chunks_exact((w as usize) * 4).enumerate() {
                if y % 64 == 0 {
                    if let Some(stop) = self.stop {
                        stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                    if let Some(pulse) = self.pulse {
                        pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                }
                if row.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
                    any_transparent = true;
                    break;
                }
            }
            if any_transparent {
                // Swap layout to RGBA8 while reusing the already-allocated ICC `Arc<[u8]>`.
                let color = spec
                    .color()
                    .clone()
                    .with_alpha(zenpixels::AlphaMode::Straight);
                spec = zenpixels::PixelFormat::new(zenpixels::SampleLayout::RGBA8, color).map_err(
                    |e| {
                        e.at()
                            .at_crate(crate::at_crate_info())
                            .map_error(|err| DecodeError::InvalidParameter(alloc::format!("{err}")))
                    },
                )?;
                rgba
            } else {
                // Compact RGBA -> RGB strictly in place (peak stays 4 B/px, never 7 B/px).
                let px_count = (w as usize) * (h as usize);
                for i in 0..px_count {
                    if i & 0xFFFF == 0 {
                        if let Some(stop) = self.stop {
                            stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                        }
                        if let Some(pulse) = self.pulse {
                            pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                        }
                    }
                    let src = i * 4;
                    let dst = i * 3;
                    rgba[dst] = rgba[src];
                    rgba[dst + 1] = rgba[src + 1];
                    rgba[dst + 2] = rgba[src + 2];
                }
                rgba.truncate(output_size);
                rgba
            }
        } else {
            let mut out = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
            decoder.read_image(&mut out).at()?;
            out
        };
        let buf = zenpixels::PixelBuf::from_bytes(pixels, w, h, spec)
            .map_err(|e| {
                e.at()
                    .at_crate(crate::at_crate_info())
                    .map_error(|_| DecodeError::InvalidParameter("pixel count mismatch".into()))
            })?
            .with_origin(origin)
            .with_orientation(orientation);
        Ok(buf)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8).
    ///
    /// Lossy VP8 images without an `ALPH` chunk set alpha to 255; lossless VP8L
    /// images always preserve the alpha bytes encoded in the bitstream per RFC 9649
    /// (treating the header's `alpha_is_used` bit as a hint, matching `libwebp`).
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    ///
    /// RGB bytes underneath fully transparent pixels (alpha=0) are returned
    /// exactly as the bitstream encodes them — the decoder never zeros, clamps,
    /// or otherwise rewrites RGB based on the alpha value. Encoders may decide
    /// at compression time to discard those bytes (libwebp's `exact=false` is
    /// the canonical example), but that is an encode-side trade-off; the
    /// decoder's contract is byte-for-byte preservation of whatever the bitstream
    /// contains. See issue #46 for the test gate that enforces this against
    /// libwebp on lossless and VP8X+ALPH inputs.
    pub fn decode_rgba(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Rgba, false)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGB8`](zenpixels::SampleLayout::RGB8)
    /// (no alpha). If the image has alpha, it is discarded.
    ///
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    pub fn decode_rgb(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Rgb, false)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGRA8`](zenpixels::SampleLayout::BGRA8).
    ///
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    pub fn decode_bgra(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Bgra, false)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGR8`](zenpixels::SampleLayout::BGR8)
    /// (no alpha). If the image has alpha, it is discarded.
    ///
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    pub fn decode_bgr(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Bgr, false)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8)
    /// with [`AlphaMode::Premultiplied`](zenpixels::AlphaMode::Premultiplied).
    ///
    /// Each color channel is multiplied by its alpha and rounded down,
    /// `C' = floor(C * A / 255)` — byte-identical to libwebp's `MODE_rgbA`.
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    pub fn decode_rgba_premultiplied(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Rgba, true)
    }

    /// Decode to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGRA8`](zenpixels::SampleLayout::BGRA8)
    /// with [`AlphaMode::Premultiplied`](zenpixels::AlphaMode::Premultiplied).
    ///
    /// `C' = floor(C * A / 255)`, byte-identical to libwebp's `MODE_bgrA`.
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present, or tags
    /// the buffer as sRGB.
    pub fn decode_bgra_premultiplied(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.decode_format_buf(OutputFormat::Bgra, true)
    }

    /// Decode directly into a caller-owned [`zenpixels::PixelViewMut`].
    ///
    /// Supports `RGB8`, `RGBA8`, `BGR8`, and `BGRA8` (including
    /// [`AlphaMode::Premultiplied`](zenpixels::AlphaMode::Premultiplied) for
    /// alpha layouts), both single-slab strided and banded views. Validates
    /// dimensions, alpha-mode compatibility, memory budget, and embedded ICC
    /// profile **before** writing any bytes to `output`.
    ///
    /// Note: if decoding fails later inside the bitstream or due to mid-stream
    /// cancellation (for example, VP8 decoded before an invalid `ALPH` chunk),
    /// `output` may contain partial decoded rows.
    ///
    /// Returns the decoded image's authoritative [`zenpixels::PixelFormat`]
    /// (with the embedded `ICCP` profile when present, or sRGB otherwise).
    /// Note that `output` and its owning buffer retain their prior format,
    /// `ColorOrigin`, and pending `Orientation` metadata; if you need those
    /// tags alongside the pixels, prefer [`Self::decode`] / [`crate::decoder::decode`].
    pub fn decode_into(
        self,
        output: &mut zenpixels::PixelViewMut<'_>,
    ) -> DecodeResult<zenpixels::PixelFormat> {
        let layout = output.format().layout();
        let format = if layout == zenpixels::SampleLayout::RGBA8 {
            OutputFormat::Rgba
        } else if layout == zenpixels::SampleLayout::RGB8 {
            OutputFormat::Rgb
        } else if layout == zenpixels::SampleLayout::BGRA8 {
            OutputFormat::Bgra
        } else if layout == zenpixels::SampleLayout::BGR8 {
            OutputFormat::Bgr
        } else {
            return Err(at!(DecodeError::InvalidParameter(format!(
                "unsupported output PixelViewMut layout: {layout:?}"
            ))));
        };
        let alpha_mode = output.format().color().alpha();
        let premultiplied = match alpha_mode {
            zenpixels::AlphaMode::Premultiplied => {
                if !matches!(format, OutputFormat::Rgba | OutputFormat::Bgra) {
                    return Err(at!(DecodeError::InvalidParameter(String::from(
                        "premultiplied alpha requires an alpha output layout (RGBA8 or BGRA8)"
                    ))));
                }
                true
            }
            zenpixels::AlphaMode::Straight | zenpixels::AlphaMode::None => false,
            zenpixels::AlphaMode::Opaque => false,
            other => {
                return Err(at!(DecodeError::InvalidParameter(format!(
                    "unsupported output alpha mode: {other:?}"
                ))));
            }
        };
        let (dst_w, dst_h) = (output.width(), output.height());
        let options = self.config.to_options();
        let limits = self.config.limits.clone();

        // Single checked container walk: validate dimensions, alpha-mode
        // compatibility, memory budget, and ICCP *before* mutating `output`.
        let mut decoder = WebPDecoder::new_with_options_and_limits(
            self.data,
            options,
            limits.clone(),
            self.stop,
            self.pulse,
        )?;
        let (w, h) = decoder.dimensions();
        if (w, h) != (dst_w, dst_h) {
            return Err(at!(DecodeError::InvalidParameter(format!(
                "output view dimensions {dst_w}x{dst_h} do not match image dimensions {w}x{h}"
            ))));
        }
        if alpha_mode == zenpixels::AlphaMode::Opaque && decoder.has_alpha() {
            return Err(at!(DecodeError::InvalidParameter(String::from(
                "cannot decode alpha image into AlphaMode::Opaque destination"
            ))));
        }
        let bpp = format.bpp();
        let row_bytes = (w as usize)
            .checked_mul(bpp)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let output_bytes = row_bytes
            .checked_mul(h as usize)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let (spec, _origin, _orientation) =
            decoder.decoded_color_and_orientation(layout, premultiplied, output_bytes)?;

        if let Some((dst, dst_stride)) = output.as_strided_mut() {
            let dst_stride = validate_output_byte_stride(dst.len(), w, h, bpp, dst_stride)?;
            if alpha_mode == zenpixels::AlphaMode::Opaque && decoder.is_static_lossless() {
                // Header `alpha_is_used` may lie; stage into RGBA and verify
                // every pixel is actually opaque before mutating `dst`.
                let rgba_bytes = (w as usize)
                    .checked_mul(h as usize)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
                limits.check_memory(rgba_bytes)?;
                let mut staged =
                    super::alloc_util::alloc_zeroed(limits.alloc_pref, true, rgba_bytes)
                        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                decoder.read_lossless_into(&mut staged, (w as usize) * 4, emit_rgba_rows)?;
                if staged.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
                    return Err(at!(DecodeError::InvalidParameter(String::from(
                        "cannot decode transparent VP8L image into AlphaMode::Opaque destination"
                    ))));
                }
                copy_native_to_output(staged, w, h, true, format, dst, dst_stride)?;
            } else if decoder.is_static_lossless() {
                decoder.read_lossless_into(dst, dst_stride, emit_rows_for_format(format))?;
            } else if decoder.is_static_lossy() {
                decoder.read_lossy_into(dst, dst_stride, format)?;
            } else {
                let native_size = decoder
                    .output_buffer_size()
                    .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
                let native_matches = (decoder.has_alpha() && format == OutputFormat::Rgba)
                    || (!decoder.has_alpha() && format == OutputFormat::Rgb);
                if native_matches && dst_stride == row_bytes && dst.len() >= native_size {
                    decoder.read_image(&mut dst[..native_size]).at()?;
                } else {
                    limits.check_memory(native_size)?;
                    let mut pixels =
                        super::alloc_util::alloc_zeroed(limits.alloc_pref, true, native_size)
                            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                    decoder.read_image(&mut pixels).at()?;
                    copy_native_to_output(
                        pixels,
                        w,
                        h,
                        decoder.has_alpha(),
                        format,
                        dst,
                        dst_stride,
                    )?;
                }
            }
            if premultiplied {
                premultiply_libwebp_strided(
                    dst, w as usize, h as usize, dst_stride, 3, self.stop, self.pulse,
                )?;
            }
        } else {
            limits.check_memory(output_bytes)?;
            let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_bytes)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
            if alpha_mode == zenpixels::AlphaMode::Opaque && decoder.is_static_lossless() {
                decoder.read_lossless_into(&mut pixels, row_bytes, emit_rows_for_format(format))?;
                if pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
                    return Err(at!(DecodeError::InvalidParameter(String::from(
                        "cannot decode transparent VP8L image into AlphaMode::Opaque destination"
                    ))));
                }
            } else if decoder.is_static_lossless() {
                decoder.read_lossless_into(&mut pixels, row_bytes, emit_rows_for_format(format))?;
            } else if decoder.is_static_lossy() {
                decoder.read_lossy_into(&mut pixels, row_bytes, format)?;
            } else {
                let native_size = decoder
                    .output_buffer_size()
                    .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
                let native_matches = (decoder.has_alpha() && format == OutputFormat::Rgba)
                    || (!decoder.has_alpha() && format == OutputFormat::Rgb);
                if native_matches {
                    decoder.read_image(&mut pixels).at()?;
                } else {
                    limits.check_memory(native_size.saturating_add(output_bytes))?;
                    let mut native =
                        super::alloc_util::alloc_zeroed(limits.alloc_pref, true, native_size)
                            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                    decoder.read_image(&mut native).at()?;
                    copy_native_to_output(
                        native,
                        w,
                        h,
                        decoder.has_alpha(),
                        format,
                        &mut pixels,
                        row_bytes,
                    )?;
                }
            }
            if premultiplied {
                premultiply_libwebp_strided(
                    &mut pixels,
                    w as usize,
                    h as usize,
                    row_bytes,
                    3,
                    self.stop,
                    self.pulse,
                )?;
            }
            for (y, dst_row) in output.rows_mut().enumerate() {
                if let Some(stop) = self.stop {
                    stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                }
                if let Some(pulse) = self.pulse {
                    pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                }
                dst_row.copy_from_slice(&pixels[y * row_bytes..][..row_bytes]);
            }
        }

        Ok(spec)
    }

    fn decode_format_buf(
        self,
        format: OutputFormat,
        premultiplied: bool,
    ) -> DecodeResult<zenpixels::PixelBuf> {
        let layout = match format {
            OutputFormat::Rgb => zenpixels::SampleLayout::RGB8,
            OutputFormat::Rgba => zenpixels::SampleLayout::RGBA8,
            OutputFormat::Bgr => zenpixels::SampleLayout::BGR8,
            OutputFormat::Bgra => zenpixels::SampleLayout::BGRA8,
            OutputFormat::Argb => {
                return Err(at!(DecodeError::InvalidParameter(String::from(
                    "ARGB8 has no zenpixels::SampleLayout; use oneshot::decode_argb"
                ))));
            }
        };
        let options = self.config.to_options();
        let limits = &self.config.limits;
        let mut decoder = WebPDecoder::new_with_options_and_limits(
            self.data,
            options,
            limits.clone(),
            self.stop,
            self.pulse,
        )?;
        let (w, h) = decoder.dimensions();
        let bpp = format.bpp();
        let output_size = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        limits.check_memory(output_size)?;
        let (spec, origin, orientation) =
            decoder.decoded_color_and_orientation(layout, premultiplied, output_size)?;

        let mut pixels = if decoder.is_static_lossless() || decoder.is_static_lossy() {
            let mut out = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
            let stride = (w as usize) * bpp;
            if decoder.is_static_lossless() {
                decoder
                    .read_lossless_into(&mut out, stride, emit_rows_for_format(format))
                    .at()?;
            } else {
                decoder.read_lossy_into(&mut out, stride, format).at()?;
            }
            out
        } else {
            let native_size = decoder
                .output_buffer_size()
                .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
            let native_matches = (decoder.has_alpha() && format == OutputFormat::Rgba)
                || (!decoder.has_alpha() && format == OutputFormat::Rgb);
            if native_matches {
                let mut out = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, native_size)
                    .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                decoder.read_image(&mut out).at()?;
                out
            } else {
                limits.check_memory(native_size.saturating_add(output_size))?;
                let mut native =
                    super::alloc_util::alloc_zeroed(limits.alloc_pref, true, native_size)
                        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                decoder.read_image(&mut native).at()?;
                let mut out = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
                    .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                copy_native_to_output(
                    native,
                    w,
                    h,
                    decoder.has_alpha(),
                    format,
                    &mut out,
                    (w as usize) * bpp,
                )?;
                out
            }
        };
        if premultiplied {
            premultiply_libwebp_strided(
                &mut pixels,
                w as usize,
                h as usize,
                (w as usize) * bpp,
                3,
                self.stop,
                self.pulse,
            )?;
        }
        let buf = zenpixels::PixelBuf::from_bytes(pixels, w, h, spec)
            .map_err(|e| {
                e.at()
                    .at_crate(crate::at_crate_info())
                    .map_error(|_| DecodeError::InvalidParameter("pixel count mismatch".into()))
            })?
            .with_origin(origin)
            .with_orientation(orientation);
        Ok(buf)
    }

    /// Decode directly into a caller-supplied raw slice with pixel stride.
    ///
    /// Used by `crate::oneshot::decode_*_into` so raw-buffer adaptation lives
    /// only in the `oneshot` layer with a single header walk. Validates
    /// embedded ICC profile compatibility *before* writing any bytes
    /// (matching the core `decoder::*` / `oneshot::decode_*` policy).
    pub(crate) fn decode_into_raw_pixels(
        self,
        output: &mut [u8],
        stride_pixels: u32,
        format: OutputFormat,
    ) -> DecodeResult<(u32, u32)> {
        let options = self.config.to_options();
        let limits = &self.config.limits;
        let mut decoder = WebPDecoder::new_with_options_and_limits(
            self.data,
            options,
            limits.clone(),
            self.stop,
            self.pulse,
        )?;
        let (w, h) = decoder.dimensions();
        let bpp = format.bpp();
        let dst_stride = validate_output_stride(output.len(), w, h, bpp, Some(stride_pixels))?;
        let layout = match format {
            OutputFormat::Rgb => zenpixels::SampleLayout::RGB8,
            OutputFormat::Rgba | OutputFormat::Argb => zenpixels::SampleLayout::RGBA8,
            OutputFormat::Bgr => zenpixels::SampleLayout::BGR8,
            OutputFormat::Bgra => zenpixels::SampleLayout::BGRA8,
        };
        let output_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let _ = decoder.decoded_color_and_orientation(layout, false, output_bytes)?;

        if decoder.is_static_lossless() || decoder.is_static_lossy() {
            if decoder.is_static_lossless() {
                decoder.read_lossless_into(output, dst_stride, emit_rows_for_format(format))?;
            } else {
                decoder.read_lossy_into(output, dst_stride, format)?;
            }
            return Ok((w, h));
        }

        let native_size = decoder
            .output_buffer_size()
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        limits.check_memory(native_size)?;
        let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, native_size)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        decoder.read_image(&mut pixels).at()?;
        copy_native_to_output(
            pixels,
            w,
            h,
            decoder.has_alpha(),
            format,
            output,
            dst_stride,
        )?;
        Ok((w, h))
    }

    /// Decode directly into a packed buffer in any supported [`OutputFormat`].
    ///
    /// Static VP8 and VP8L images decode in a single pass and single allocation
    /// (zero intermediate RGBA buffer or channel-swizzle pass). Animated images
    /// decode to their native format and convert to `format`.
    #[allow(dead_code)]
    pub(crate) fn decode_format(self, format: OutputFormat) -> DecodeResult<(Vec<u8>, u32, u32)> {
        let options = self.config.to_options();
        match decode_static_or_native(
            self.data,
            &options,
            &self.config.limits,
            self.stop,
            self.pulse,
            format,
            emit_rows_for_format(format),
        )? {
            (StaticDecode::Done(pixels), w, h) => Ok((pixels, w, h)),
            (StaticDecode::Native { pixels, has_alpha }, w, h) => {
                let pref = self.config.limits.alloc_pref;
                let out = match format {
                    OutputFormat::Rgba => native_to_rgba(pixels, w, h, has_alpha, pref)?,
                    OutputFormat::Rgb => {
                        if !has_alpha {
                            pixels
                        } else {
                            let mut rgb = super::alloc_util::alloc_zeroed(
                                pref,
                                true,
                                (w as usize) * (h as usize) * 3,
                            )
                            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                            crate::packed_pixels::rgba_to_rgb(&pixels, &mut rgb)
                                .map_err(|e| at!(garb_err(e)))?;
                            rgb
                        }
                    }
                    OutputFormat::Bgra => {
                        let mut rgba = native_to_rgba(pixels, w, h, has_alpha, pref)?;
                        crate::packed_pixels::rgba_to_bgra_inplace(&mut rgba)
                            .map_err(|e| at!(garb_err(e)))?;
                        rgba
                    }
                    OutputFormat::Argb => {
                        let mut rgba = native_to_rgba(pixels, w, h, has_alpha, pref)?;
                        crate::packed_pixels::rgba_to_argb_inplace(&mut rgba)
                            .map_err(|e| at!(garb_err(e)))?;
                        rgba
                    }
                    OutputFormat::Bgr => {
                        if !has_alpha {
                            let mut bgr = pixels;
                            for p in bgr.as_chunks_mut::<3>().0 {
                                p.swap(0, 2);
                            }
                            bgr
                        } else {
                            let mut bgr = super::alloc_util::alloc_zeroed(
                                pref,
                                true,
                                (w as usize) * (h as usize) * 3,
                            )
                            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                            crate::packed_pixels::rgba_to_bgr(&pixels, &mut bgr)
                                .map_err(|e| at!(garb_err(e)))?;
                            bgr
                        }
                    }
                };
                Ok((out, w, h))
            }
        }
    }

    /// Decode directly into a caller buffer with an arbitrary byte row stride.
    ///
    /// `dst_stride_bytes` may be any byte stride `>= width * format.bpp()`,
    /// including non-pixel-aligned SIMD strides used by `zenpixels::PixelViewMut`.
    /// Only the visible bytes of each row
    /// (`row * dst_stride_bytes..row * dst_stride_bytes + width * bpp`) are written;
    /// trailing padding after the last row is not required.
    #[allow(dead_code)]
    pub(crate) fn decode_into_bytes(
        self,
        output: &mut [u8],
        dst_stride_bytes: usize,
        format: OutputFormat,
    ) -> DecodeResult<(u32, u32)> {
        let options = self.config.to_options();
        let (res, w, h) = decode_static_into_or_native(
            self.data,
            &options,
            &self.config.limits,
            self.stop,
            self.pulse,
            output,
            StrideSpec::Bytes(dst_stride_bytes),
            None,
            format,
            emit_rows_for_format(format),
        )?;
        if let StaticDecodeInto::Native {
            pixels,
            has_alpha,
            dst_stride,
        } = res
        {
            copy_native_to_output(pixels, w, h, has_alpha, format, output, dst_stride)?;
        }
        Ok((w, h))
    }

    /// Read image info without decoding pixel data.
    pub fn info(self) -> DecodeResult<ImageInfo> {
        ImageInfo::from_webp(self.data)
    }

    /// Decode to YUV 4:2:0 planes.
    ///
    /// For lossy VP8 images, returns native YUV planes without upsampling. For
    /// lossless VP8L images, decodes to RGB and converts with libwebp's exact
    /// RGB→YUV import. Animated files are refused.
    ///
    /// Honors the request's [`Limits`](super::limits::Limits), `stop`, and
    /// `pulse` controls (#78-B).
    pub fn decode_yuv420(self) -> DecodeResult<YuvPlanes> {
        decode_yuv420_with_config(self.data, self.config, self.stop, self.pulse)
    }

    /// Decode lossy VP8 to RGB.
    #[allow(dead_code)]
    pub(crate) fn decode_rgb_lossy(self) -> DecodeResult<(Vec<u8>, u16, u16)> {
        self.decode_lossy_format(OutputFormat::Rgb)
    }

    /// Decode lossy VP8 to RGBA.
    #[allow(dead_code)]
    pub(crate) fn decode_rgba_lossy(self) -> DecodeResult<(Vec<u8>, u16, u16)> {
        self.decode_lossy_format(OutputFormat::Rgba)
    }

    /// Single-pass lossy VP8 decode directly into `format`.
    ///
    /// Uses `WebPDemuxer` on VP8X containers (first-chunk semantics, matching
    /// `WebPDecoder`) and clamps truncated simple `VP8 ` chunks to `data.len()`,
    /// matching `native_streaming_decoder`. When `format` has an alpha slot
    /// (`Rgba`/`Bgra`/`Argb`) and an `ALPH` chunk is present, alpha is applied
    /// directly into `format.alpha_offset()`.
    pub(crate) fn decode_lossy_format(
        self,
        format: OutputFormat,
    ) -> DecodeResult<(Vec<u8>, u16, u16)> {
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            self.decode_lossy_ctl(format, stop, pulse)
        })
    }

    fn decode_lossy_ctl(
        self,
        format: OutputFormat,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> DecodeResult<(Vec<u8>, u16, u16)> {
        // Entry check; the VP8 decoder then checks once per macroblock row.
        if let Some(stop) = stop {
            stop.check()
                .map_err(|r| whereat::at!(DecodeError::Cancelled(r)))?;
        }
        let data = self.data;
        let dither_strength = self.config.dithering_strength;

        let hdr = match crate::container::parse_riff_header(data) {
            Ok(h) => h,
            Err(
                crate::container::RiffHeaderError::TooShort
                | crate::container::RiffHeaderError::TruncatedFirstChunkHeader,
            ) => return Err(whereat::at!(DecodeError::NotEnoughInitData)),
            Err(crate::container::RiffHeaderError::InvalidRiff(sig)) => {
                return Err(whereat::at!(DecodeError::RiffSignatureInvalid(sig)));
            }
            Err(crate::container::RiffHeaderError::InvalidWebp(sig)) => {
                return Err(whereat::at!(DecodeError::WebpSignatureInvalid(sig)));
            }
        };

        match &hdr.first_fourcc {
            b"VP8 " => {
                // Simple lossy VP8
                let vp8_data = hdr.first_payload_clamped(data);

                let mut ctx = DecoderContext::new().with_dithering_strength(dither_strength);
                ctx.set_upsampling(self.config.upsampling);
                ctx.set_alloc_pref(self.config.limits.alloc_pref);
                let mut output = Vec::new();
                let (w, h) = ctx
                    .decode_to_format_with_stop(vp8_data, &mut output, format, stop, pulse)
                    .at()?;
                Ok((output, w, h))
            }
            b"VP8X" => {
                // Extended format — use the demuxer to find the VP8 bitstream
                use crate::mux::WebPDemuxer;

                let demuxer = WebPDemuxer::new(data).map_err_at(|inner| {
                    DecodeError::InvalidParameter(alloc::format!("demux error: {inner}"))
                })?;

                if demuxer.is_animated() {
                    return Err(whereat::at!(DecodeError::UnsupportedFeature(
                        "lossy single-frame decode does not support animation; use AnimationDecoder"
                            .into()
                    )));
                }

                let frame = demuxer
                    .frame(1)
                    .ok_or_else(|| whereat::at!(DecodeError::ChunkMissing))?;

                if !frame.is_lossy {
                    return Err(whereat::at!(DecodeError::UnsupportedFeature(
                        "lossy decoder only supports VP8, got VP8L".into()
                    )));
                }

                let mut ctx = DecoderContext::new().with_dithering_strength(dither_strength);
                ctx.set_upsampling(self.config.upsampling);
                ctx.set_alloc_pref(self.config.limits.alloc_pref);
                let mut output = Vec::new();

                let (w, h) = ctx.decode_to_format_with_stop(
                    frame.bitstream,
                    &mut output,
                    format,
                    stop,
                    pulse,
                )?;

                // Apply alpha channel directly into the decoded output buffer if present.
                if let Some(alpha_data) = frame.alpha_data
                    && let Some(alpha_off) = format.alpha_offset()
                {
                    let mut alpha_chunk = read_alpha_chunk(alpha_data, w, h, &self.config.limits)?;
                    let fw = usize::from(w);
                    let fh = usize::from(h);
                    extended::apply_alpha_to_strided_output(
                        &mut alpha_chunk,
                        fw,
                        fh,
                        &mut output,
                        fw * 4,
                        alpha_off,
                    );
                }

                Ok((output, w, h))
            }
            other => Err(whereat::at!(DecodeError::UnsupportedFeature(
                alloc::format!("lossy decoder only supports VP8, got {:?}", other)
            ))),
        }
    }
}

/// WebP decoder configuration options (internal, used by AnimationDecoder)
#[derive(Clone)]
#[non_exhaustive]
pub(crate) struct WebPDecodeOptions {
    /// The upsampling method used in conversion from lossy yuv to rgb
    pub lossy_upsampling: UpsamplingMethod,
    /// Chroma dithering strength (0=off, 100=max). Default: 0.
    pub dithering_strength: u8,
}

impl Default for WebPDecodeOptions {
    fn default() -> Self {
        Self {
            lossy_upsampling: UpsamplingMethod::Bilinear,
            dithering_strength: 0,
        }
    }
}

/// Methods for upsampling the chroma values in lossy decoding
///
/// The chroma red and blue planes are encoded in VP8 as half the size of the luma plane
/// Therefore we need to upsample these values up to fit each pixel in the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpsamplingMethod {
    /// Fancy upsampling
    ///
    /// Does bilinear interpolation using the 4 values nearest to the pixel, weighting based on the distance
    /// from the pixel.
    #[default]
    Bilinear,
    /// Simple upsampling, just uses the closest u/v value to the pixel when upsampling
    ///
    /// Matches the -nofancy option in dwebp.
    /// Should be faster but may lead to slightly jagged edges.
    Simple,
}

/// WebP image format decoder.
pub struct WebPDecoder<'a> {
    r: SliceReader<'a>,
    memory_limit: usize,
    limits: super::limits::Limits,
    live_icc_bytes: usize,

    width: u32,
    height: u32,

    kind: ImageKind,
    animation: AnimationState,

    is_lossy: bool,
    has_alpha: bool,
    num_frames: u32,
    loop_count: LoopCount,
    loop_duration: u64,

    chunks: HashMap<WebPRiffChunk, Range<u64>>,
    /// End of the RIFF payload (`8 + riff_size`). The VP8X chunk walk in
    /// `read_data` and the ANMF walk in `read_frame` both stop here, so every
    /// frame `read_data` counts is one `read_frame` can reach.
    riff_end: u64,

    webp_decode_options: WebPDecodeOptions,

    stop: Option<&'a dyn enough::Stop>,
    pulse: Option<&'a dyn how_far::Pulse>,
}

impl<'a> WebPDecoder<'a> {
    /// Create a new `WebPDecoder` from the data slice (alias for [`new`](Self::new)).
    ///
    /// This method parses the WebP headers and prepares for decoding. Use [`info()`](Self::info)
    /// to inspect metadata before calling decode methods.
    ///
    /// # Example - Two-phase decoding
    ///
    /// ```rust,no_run
    /// use zenwebp::WebPDecoder;
    ///
    /// # let webp_data: &[u8] = &[]; // your WebP data
    /// // Phase 1: Parse headers
    /// let mut decoder = WebPDecoder::build(webp_data)?;
    ///
    /// // Phase 2: Inspect metadata
    /// let info = decoder.info();
    /// println!("{}x{}, alpha={}", info.width, info.height, info.has_alpha);
    ///
    /// // Phase 3: Decode (no re-parsing)
    /// let mut output = vec![0u8; decoder.output_buffer_size().unwrap()];
    /// decoder.read_image(&mut output)?;
    /// # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
    /// ```
    pub fn build(data: &'a [u8]) -> DecodeResult<Self> {
        Self::new(data)
    }

    /// Create a new `WebPDecoder` from the data slice.
    pub fn new(data: &'a [u8]) -> DecodeResult<Self> {
        Self::new_with_options(data, WebPDecodeOptions::default())
    }

    /// Create a new `WebPDecoder` with caller-supplied [`DecodeConfig`] so
    /// [`Limits`](super::limits::Limits) (dimensions, pixels, frames, and file
    /// size) are enforced **during** header parsing.
    ///
    /// Callers allocating their own output buffer should also check
    /// `config.limits.check_memory(output_len)?` before allocating
    /// [`output_buffer_size`](Self::output_buffer_size).
    pub fn new_with_config(data: &'a [u8], config: &DecodeConfig) -> DecodeResult<Self> {
        Self::new_with_options_and_limits(
            data,
            config.to_options(),
            config.limits.clone(),
            None,
            None,
        )
    }

    /// Resolve the authoritative [`zenpixels::PixelFormat`], [`zenpixels::ColorOrigin`],
    /// and pending EXIF [`zenpixels::Orientation`] directly from this decoder's
    /// already-walked chunk table (no second demuxer, zero extra `Vec` copies).
    ///
    /// Budgets `output_bytes + icc.len()` against `self.limits` before copying
    /// the ICC profile into an `Arc<[u8]>`, and polls `stop`/`pulse`.
    fn decoded_color_and_orientation(
        &mut self,
        layout: zenpixels::SampleLayout,
        premultiplied: bool,
        output_bytes: usize,
    ) -> DecodeResult<(
        zenpixels::PixelFormat,
        zenpixels::ColorOrigin,
        zenpixels::Orientation,
    )> {
        if let Some(stop) = self.stop {
            stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
        }
        if let Some(pulse) = self.pulse {
            pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
        }
        let mut source_color = zencodec::SourceColor::default().with_channel_count(3);
        self.live_icc_bytes = 0;
        if let Some(range) = self.chunks.get(&WebPRiffChunk::ICCP) {
            let icc_slice = self.chunk_slice(range)?;
            let total = output_bytes.saturating_add(icc_slice.len());
            self.limits.check_memory(total)?;
            let icc_arc: alloc::sync::Arc<[u8]> = alloc::sync::Arc::from(icc_slice);
            self.live_icc_bytes = icc_arc.len();
            source_color = source_color
                .with_icc_profile(icc_arc)
                .with_color_authority(zencodec::color::ColorAuthority::Icc);
        }
        let mut spec =
            zencodec::helpers::pixel_format_for_decoded_pixels(layout, &source_color, None)
                .map_err(|e| {
                    e.at()
                        .at_crate(crate::at_crate_info())
                        .map_error(|err| DecodeError::InvalidParameter(alloc::format!("{err}")))
                })?;
        if premultiplied {
            spec = spec
                .with_alpha(zenpixels::AlphaMode::Premultiplied)
                .map_err(|e| {
                    e.at()
                        .at_crate(crate::at_crate_info())
                        .map_error(|err| DecodeError::InvalidParameter(alloc::format!("{err}")))
                })?;
        }
        let orientation = self
            .chunks
            .get(&WebPRiffChunk::EXIF)
            .and_then(|r| self.chunk_slice(r).ok())
            .and_then(zencodec::helpers::parse_exif_orientation)
            .unwrap_or(zenpixels::Orientation::Identity);
        Ok((spec, source_color.color_origin(), orientation))
    }

    /// Get image information without decoding the full image.
    ///
    /// Copies any embedded ICCP, EXIF, and XMP chunks out of the container
    /// (bounded by [`set_memory_limit`](Self::set_memory_limit)) without
    /// re-walking the chunk list or decoding pixels.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use zenwebp::WebPDecoder;
    ///
    /// let webp_data: &[u8] = &[]; // your WebP data
    /// let decoder = WebPDecoder::new(webp_data)?;
    /// let info = decoder.info();
    /// println!("Format: {:?}, {}x{}", info.format, info.width, info.height);
    /// # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
    /// ```
    pub fn info(&self) -> ImageInfo {
        let icc_profile = self
            .read_chunk_direct(WebPRiffChunk::ICCP, self.memory_limit)
            .unwrap_or(None);
        let exif = self
            .read_chunk_direct(WebPRiffChunk::EXIF, self.memory_limit)
            .unwrap_or(None);
        let xmp = self
            .read_chunk_direct(WebPRiffChunk::XMP, self.memory_limit)
            .unwrap_or(None);
        let orientation = exif
            .as_deref()
            .and_then(crate::exif_orientation::parse_orientation)
            .and_then(zenpixels::Orientation::from_exif);
        ImageInfo {
            width: self.width,
            height: self.height,
            has_alpha: self.has_alpha,
            is_lossy: self.is_lossy,
            has_animation: self.is_animated(),
            frame_count: self.num_frames,
            format: if self.is_lossy {
                BitstreamFormat::Lossy
            } else {
                BitstreamFormat::Lossless
            },
            orientation,
            icc_profile,
            exif,
            xmp,
        }
    }

    /// Create a new `WebPDecoder` from the data slice with the given options
    /// and limits.
    ///
    /// `limits` MUST be supplied here rather than via a later `set_limits`
    /// call: `read_data()` runs the container/header `check_dimensions` /
    /// `check_frame_count` gates inline, so a limit applied afterward would
    /// only ever see the default ceilings. (This was the bug that made
    /// `DecodeConfig::limits(...)`'s dimension/pixel/frame caps dead on every
    /// entry point.)
    ///
    /// The same applies to `stop` and `pulse`: `read_data()` walks the VP8X
    /// chunk list before `set_stop`/`set_pulse` could ever run, so tokens must
    /// arrive here to abort that scan consistently across quiet and reporting pulses.
    pub(crate) fn new_with_options_and_limits(
        data: &'a [u8],
        webp_decode_options: WebPDecodeOptions,
        limits: super::limits::Limits,
        stop: Option<&'a dyn enough::Stop>,
        pulse: Option<&'a dyn how_far::Pulse>,
    ) -> DecodeResult<Self> {
        // `Limits::max_file_size` had no caller on the native path — the
        // documented 100 MB default was never enforced outside the zencodec
        // adapter (#78).
        limits.check_file_size(data.len() as u64).at()?;
        let mut decoder = Self {
            r: SliceReader::new(data),
            width: 0,
            height: 0,
            num_frames: 0,
            kind: ImageKind::Lossy,
            chunks: HashMap::new(),
            riff_end: 0,
            animation: Default::default(),
            memory_limit: usize::MAX,
            limits,
            live_icc_bytes: 0,
            is_lossy: false,
            has_alpha: false,
            loop_count: LoopCount::Times(NonZeroU16::new(1).unwrap()),
            loop_duration: 0,
            webp_decode_options,
            stop,
            pulse,
        };
        decoder.read_data().at_named("read WebP container")?;
        Ok(decoder)
    }

    /// Create a new `WebPDecoder` with the given options and default limits.
    pub(crate) fn new_with_options(
        data: &'a [u8],
        webp_decode_options: WebPDecodeOptions,
    ) -> DecodeResult<Self> {
        Self::new_with_options_and_limits(
            data,
            webp_decode_options,
            super::limits::Limits::default(),
            None,
            None,
        )
    }

    fn read_data(&mut self) -> DecodeResult<()> {
        use crate::container::{RiffChunkCursor, RiffHeaderError, parse_riff_header};

        let hdr = match parse_riff_header(self.r.get_ref()) {
            Ok(h) => h,
            Err(RiffHeaderError::TooShort | RiffHeaderError::TruncatedFirstChunkHeader) => {
                return Err(at!(DecodeError::BitStreamError).at_str("read RIFF header"));
            }
            Err(RiffHeaderError::InvalidRiff(_)) => {
                return Err(at!(DecodeError::ChunkHeaderInvalid(*b"RIFF")));
            }
            Err(RiffHeaderError::InvalidWebp(fourcc)) => {
                return Err(at!(DecodeError::WebpSignatureInvalid(fourcc)));
            }
        };

        self.r
            .seek_from_start(hdr.first_payload_start)
            .map_err(|error| at!(error))?;
        let chunk = WebPRiffChunk::from_fourcc(hdr.first_fourcc);

        match chunk {
            WebPRiffChunk::VP8 => {
                let tag = self.r.read_u24_le().map_err(|error| at!(error))?;

                let keyframe = tag & 1 == 0;
                if !keyframe {
                    return Err(at!(DecodeError::UnsupportedFeature(
                        "Non-keyframe frames".into(),
                    )));
                }

                let mut tag = [0u8; 3];
                self.r.read_exact(&mut tag).map_err(|error| at!(error))?;
                if tag != [0x9d, 0x01, 0x2a] {
                    return Err(at!(DecodeError::Vp8MagicInvalid(tag)));
                }

                let w = self.r.read_u16_le().map_err(|error| at!(error))?;
                let h = self.r.read_u16_le().map_err(|error| at!(error))?;

                self.width = u32::from(w & 0x3FFF);
                self.height = u32::from(h & 0x3FFF);
                if self.width == 0 || self.height == 0 {
                    return Err(at!(DecodeError::InconsistentImageSizes));
                }

                self.limits.check_dimensions(self.width, self.height).at()?;

                self.chunks.insert(
                    WebPRiffChunk::VP8,
                    hdr.first_payload_start..hdr.first_declared_end(),
                );
                self.kind = ImageKind::Lossy;
                self.is_lossy = true;
            }
            WebPRiffChunk::VP8L => {
                let signature = self.r.read_u8().map_err(|error| at!(error))?;
                if signature != 0x2f {
                    return Err(at!(DecodeError::LosslessSignatureInvalid(signature)));
                }

                let header = self.r.read_u32_le().map_err(|error| at!(error))?;
                let version = header >> 29;
                if version != 0 {
                    return Err(at!(DecodeError::VersionNumberInvalid(version as u8)));
                }

                // Field + 1, NOT (1 + header) & mask: the latter carries into
                // bit 14 for a max 0x3FFF field and wraps a legal 16384-wide
                // image to 0 (then the VP8L decoder's own dimension check
                // rejects the file). Matches decoder/lossless.rs.
                self.width = (header & 0x3FFF) + 1;
                self.height = ((header >> 14) & 0x3FFF) + 1;
                self.limits.check_dimensions(self.width, self.height).at()?;
                self.chunks.insert(
                    WebPRiffChunk::VP8L,
                    hdr.first_payload_start..hdr.first_declared_end(),
                );
                self.kind = ImageKind::Lossless;
                self.has_alpha = (header >> 28) & 1 != 0;
            }
            WebPRiffChunk::VP8X => {
                let mut info =
                    extended::read_extended_header(&mut self.r).at_named("read VP8X header")?;
                self.width = info.canvas_width;
                self.height = info.canvas_height;
                self.limits.check_dimensions(self.width, self.height).at()?;

                // Chunks live inside the RIFF payload: a chunk header must
                // fit before `8 + riff_size`. Bytes after it are trailing data (#107).
                self.riff_end = hdr.riff_end;
                let data = self.r.get_ref();
                let data_len = data.len() as u64;
                if hdr.second_chunk_pos > data_len {
                    return Err(at!(DecodeError::BitStreamError));
                }

                // Whether compositing can leave transparent canvas pixels even
                // though no frame carries alpha (see `anim_can_be_transparent`).
                let mut anim_transparent = false;
                // (dispose_to_background) of the previous ANMF frame.
                let mut prev_anmf: Option<bool> = None;

                let mut cursor = RiffChunkCursor::new(data, hdr.second_chunk_pos, self.riff_end);
                while let Some(raw) = cursor.next_chunk() {
                    // A stream of tiny chunks keeps this walk running —
                    // poll the stop/pulse token each chunk so the scan stays killable.
                    if let Some(stop) = self.stop {
                        stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                    if let Some(pulse) = self.pulse {
                        pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }

                    let chunk = WebPRiffChunk::from_fourcc(raw.fourcc);
                    if !chunk.is_unknown() {
                        self.chunks
                            .entry(chunk)
                            .or_insert(raw.payload_start..raw.declared_end);
                    }

                    if chunk == WebPRiffChunk::ANMF {
                        self.num_frames += 1;
                        self.limits.check_frame_count(self.num_frames as usize)?;
                        if raw.size < 24 {
                            return Err(at!(DecodeError::InvalidChunkSize));
                        }

                        let mut fr = SliceReader::new(&data[raw.payload_start_usize()..]);
                        let fx = extended::read_3_bytes(&mut fr).map_err(|error| at!(error))? * 2;
                        let fy = extended::read_3_bytes(&mut fr).map_err(|error| at!(error))? * 2;
                        let fw = extended::read_3_bytes(&mut fr).map_err(|error| at!(error))? + 1;
                        let fh = extended::read_3_bytes(&mut fr).map_err(|error| at!(error))? + 1;
                        let duration_flags = fr.read_u32_le().map_err(|error| at!(error))?;
                        let duration = duration_flags & 0xffffff;
                        let dispose_bg = (duration_flags >> 24) & 1 != 0;
                        self.loop_duration = self.loop_duration.wrapping_add(u64::from(duration));

                        // If the image is animated, the image data chunk will be inside the
                        // ANMF chunks, so we must inspect them to determine whether the
                        // image contains any lossy image data. VP8 chunks store lossy data
                        // and the spec says that lossless images SHOULD NOT contain ALPH
                        // chunks, so we treat both as indicators of lossy images.
                        let (subchunk, ..) =
                            read_chunk_header(&mut fr).map_err(|error| at!(error))?;
                        if let WebPRiffChunk::VP8 | WebPRiffChunk::ALPH = subchunk {
                            self.is_lossy = true;
                        }
                        let frame_alpha = match subchunk {
                            WebPRiffChunk::ALPH => true,
                            WebPRiffChunk::VP8 => false,
                            // VP8L `alpha_is_used`: bit 28 after the 0x2f signature byte.
                            WebPRiffChunk::VP8L if raw.size >= 29 => {
                                let mut hdr = [0u8; 5];
                                fr.read_exact(&mut hdr).map_err(|error| at!(error))?;
                                (u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) >> 28) & 1
                                    != 0
                            }
                            _ => true,
                        };
                        let opaque_full = !frame_alpha
                            && fx == 0
                            && fy == 0
                            && fw == info.canvas_width
                            && fh == info.canvas_height;
                        anim_transparent |= frame_alpha
                            || match prev_anmf {
                                // Frame 1 must cover the zero-filled canvas.
                                None => !opaque_full,
                                // A background dispose leaves a hole
                                // unless this frame repaints everything.
                                Some(prev_dispose_bg) => prev_dispose_bg && !opaque_full,
                            };
                        prev_anmf = Some(dispose_bg);
                    }

                    // Match the old seek_relative check: a chunk whose padded
                    // payload runs past EOF fails the strict container walk.
                    if raw.next_pos > data_len {
                        return Err(at!(DecodeError::BitStreamError));
                    }
                }
                self.is_lossy = self.is_lossy || self.chunks.contains_key(&WebPRiffChunk::VP8);

                // NOTE: We allow malformed images that have `info.icc_profile` set without a ICCP chunk,
                // because this is relatively common.
                if info.animation
                    && (!self.chunks.contains_key(&WebPRiffChunk::ANIM)
                        || !self.chunks.contains_key(&WebPRiffChunk::ANMF))
                    || info.exif_metadata && !self.chunks.contains_key(&WebPRiffChunk::EXIF)
                    || info.xmp_metadata && !self.chunks.contains_key(&WebPRiffChunk::XMP)
                    || !info.animation
                        && self.chunks.contains_key(&WebPRiffChunk::VP8)
                            == self.chunks.contains_key(&WebPRiffChunk::VP8L)
                {
                    return Err(at!(DecodeError::ChunkMissing));
                }

                // Decode ANIM chunk.
                if info.animation {
                    match self.read_chunk(WebPRiffChunk::ANIM, 6) {
                        Ok(Some(chunk)) => {
                            let mut cursor = SliceReader::new(&chunk);
                            cursor
                                .read_exact(&mut info.background_color_hint)
                                .map_err(|error| at!(error))?;
                            self.loop_count =
                                match cursor.read_u16_le().map_err(|error| at!(error))? {
                                    0 => LoopCount::Forever,
                                    n => LoopCount::Times(NonZeroU16::new(n).unwrap()),
                                };
                            self.animation.next_frame_start =
                                self.chunks.get(&WebPRiffChunk::ANMF).unwrap().start - 8;
                        }
                        Ok(None) => return Err(at!(DecodeError::ChunkMissing)),
                        Err(ref e) if matches!(e.error(), DecodeError::MemoryLimitExceeded) => {
                            return Err(at!(DecodeError::InvalidChunkSize));
                        }
                        Err(e) => return Err(e),
                    }
                }

                // If the image is animated, the image data chunk will be inside the ANMF chunks. We
                // store the ALPH, VP8, and VP8L chunks (as applicable) of the first frame in the
                // hashmap so that we can read them later.
                if let Some(range) = self.chunks.get(&WebPRiffChunk::ANMF).cloned() {
                    let mut position = range.start + 16;
                    self.r
                        .seek_from_start(position)
                        .map_err(|error| at!(error))?;
                    for _ in 0..2 {
                        let (subchunk, subchunk_size, subchunk_size_rounded) =
                            read_chunk_header(&mut self.r).map_err(|error| at!(error))?;
                        let subrange = position + 8..position + 8 + subchunk_size;
                        self.chunks.entry(subchunk).or_insert(subrange.clone());

                        position += 8 + subchunk_size_rounded;
                        if position + 8 > range.end {
                            break;
                        }
                    }
                }

                // libwebp's WebPAnimDecoder always yields RGBA. An animation
                // whose VP8X alpha flag is clear (no frame carries alpha) can
                // still composite to transparent canvas pixels — a first frame
                // smaller than the canvas, or a background dispose the next
                // frame does not fully repaint — so report alpha then too,
                // or RGB output would turn those pixels opaque black.
                self.has_alpha = info.alpha || (info.animation && anim_transparent);
                self.kind = ImageKind::Extended(info);
            }
            _ => return Err(at!(DecodeError::ChunkHeaderInvalid(chunk.to_fourcc()))),
        };

        Ok(())
    }

    /// Set a cooperative cancellation token for decoding.
    pub fn set_stop(&mut self, stop: Option<&'a dyn enough::Stop>) {
        self.stop = stop;
    }

    /// Report progress to, and take cancellation from, a [`how_far::Pulse`].
    ///
    /// [`read_image`](Self::read_image) declares the image height as the
    /// pulse's total and advances it by decoded rows; [`read_frame`](Self::read_frame)
    /// declares the frame count and advances one unit per frame. Cancellation
    /// is checked together with any [`set_stop`](Self::set_stop) token.
    pub fn set_pulse(&mut self, pulse: Option<&'a dyn how_far::Pulse>) {
        self.pulse = pulse;
    }

    /// Sets the maximum size in bytes of a metadata chunk (ICCP / EXIF / XMP)
    /// the decoder will copy out for [`Self::icc_profile`],
    /// [`Self::exif_metadata`] and [`Self::xmp_metadata`].
    ///
    /// This does **not** bound the image buffers — those are governed by
    /// [`Limits::max_memory`](super::limits::Limits::max_memory) via
    /// [`Self::set_limits`] / `DecodeConfig::limits`.
    pub fn set_memory_limit(&mut self, limit: usize) {
        self.memory_limit = limit;
    }

    /// Set decode limits for validation.
    pub fn set_limits(&mut self, limits: super::limits::Limits) {
        self.limits = limits;
    }

    /// Get the background color specified in the image file if the image is extended and animated webp.
    pub fn background_color_hint(&self) -> Option<[u8; 4]> {
        if let ImageKind::Extended(info) = &self.kind {
            Some(info.background_color_hint)
        } else {
            None
        }
    }

    /// Sets the background color if the image is an extended and animated webp.
    pub fn set_background_color(&mut self, color: [u8; 4]) -> DecodeResult<()> {
        if let ImageKind::Extended(info) = &mut self.kind {
            info.background_color = Some(color);
            Ok(())
        } else {
            Err(at!(DecodeError::InvalidParameter(
                "Background color can only be set on animated webp".into(),
            )))
        }
    }

    /// Returns the (width, height) of the image in pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns whether the image has an alpha channel. If so, the pixel format is Rgba8 and
    /// otherwise Rgb8.
    pub fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// Returns true if the image is animated.
    pub fn is_animated(&self) -> bool {
        match &self.kind {
            ImageKind::Lossy | ImageKind::Lossless => false,
            ImageKind::Extended(extended) => extended.animation,
        }
    }

    /// Returns whether the image is lossy. For animated images, this is true if any frame is lossy.
    pub fn is_lossy(&self) -> bool {
        self.is_lossy
    }

    /// Returns the number of frames of a single loop of the animation, or zero if the image is not
    /// animated.
    pub fn num_frames(&self) -> u32 {
        self.num_frames
    }

    /// Returns the number of times the animation should loop.
    pub fn loop_count(&self) -> LoopCount {
        self.loop_count
    }

    /// Returns the total duration of one loop through the animation in milliseconds, or zero if the
    /// image is not animated.
    ///
    /// This is the sum of the durations of all individual frames of the image.
    pub fn loop_duration(&self) -> u64 {
        self.loop_duration
    }

    fn read_chunk(
        &mut self,
        chunk: WebPRiffChunk,
        max_size: usize,
    ) -> DecodeResult<Option<Vec<u8>>> {
        self.read_chunk_direct(chunk, max_size)
    }

    fn read_chunk_direct(
        &self,
        chunk: WebPRiffChunk,
        max_size: usize,
    ) -> DecodeResult<Option<Vec<u8>>> {
        match self.chunks.get(&chunk) {
            Some(range) => {
                let len = (range.end - range.start) as usize;
                if len > max_size {
                    return Err(at!(DecodeError::MemoryLimitExceeded));
                }
                let slice = self.chunk_slice(range)?;
                Ok(Some(slice.to_vec()))
            }
            None => Ok(None),
        }
    }

    /// Get a slice of the underlying buffer for a chunk range, with bounds validation.
    fn chunk_slice(&self, range: &core::ops::Range<u64>) -> DecodeResult<&[u8]> {
        slice_chunk(self.r.get_ref(), range)
    }

    /// Returns the raw bytes of the ICC profile, or None if there is no ICC profile.
    pub fn icc_profile(&mut self) -> DecodeResult<Option<Vec<u8>>> {
        self.read_chunk(WebPRiffChunk::ICCP, self.memory_limit)
    }

    /// Returns the raw bytes of the EXIF metadata, or None if there is no EXIF metadata.
    pub fn exif_metadata(&mut self) -> DecodeResult<Option<Vec<u8>>> {
        self.read_chunk(WebPRiffChunk::EXIF, self.memory_limit)
    }

    /// Returns the raw bytes of the XMP metadata, or None if there is no XMP metadata.
    pub fn xmp_metadata(&mut self) -> DecodeResult<Option<Vec<u8>>> {
        self.read_chunk(WebPRiffChunk::XMP, self.memory_limit)
    }

    /// Returns the number of bytes required to store the image or a single frame, or None if that
    /// would take more than `usize::MAX` bytes.
    pub fn output_buffer_size(&self) -> Option<usize> {
        let bytes_per_pixel = if self.has_alpha() { 4 } else { 3 };
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(bytes_per_pixel)
    }

    /// Returns the raw bytes of the image. For animated images, this is the first frame.
    ///
    /// Fails with `ImageTooLarge` if `buf` has length different than `output_buffer_size()`
    ///
    /// A pulse set with [`set_pulse`](Self::set_pulse) is told the image height
    /// as its total and advanced by decoded rows (one unit for the first frame
    /// of an animation).
    pub fn read_image(&mut self, buf: &mut [u8]) -> DecodeResult<()> {
        if Some(buf.len()) != self.output_buffer_size() {
            return Err(at!(DecodeError::ImageTooLarge));
        }
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            if let Some(pulse) = pulse {
                let units = if self.is_animated() { 1 } else { self.height };
                crate::pulse::declare_total(pulse, u64::from(units));
            }
            self.read_image_ctl(buf, stop, pulse)
        })
    }

    fn read_image_ctl(
        &mut self,
        buf: &mut [u8],
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> DecodeResult<()> {
        let report = pulse.map(|p| p as &dyn how_far::Report);
        if self.is_animated() {
            let saved = core::mem::take(&mut self.animation);
            self.animation.next_frame_start =
                self.chunks.get(&WebPRiffChunk::ANMF).unwrap().start - 8;
            let result = self.read_frame_ctl(buf, stop.unwrap_or(&enough::Unstoppable), None);
            self.animation = saved;
            result?;
            if let Some(report) = report {
                report.advance(1);
            }
        } else if let Some(range) = self.chunks.get(&WebPRiffChunk::VP8L) {
            let data_slice = self.chunk_slice(range)?;
            let ll_limits = self.lossless_limits(buf.len());
            let mut decoder = LosslessDecoder::new(data_slice);
            decoder.set_stop(stop);
            decoder.set_report(report);
            decoder.set_limits(Some(&ll_limits));

            let (emit_rows, bpp): (EmitRowsFn, usize) = if self.has_alpha {
                (emit_rgba_rows, 4)
            } else {
                (emit_rgb_rows, 3)
            };
            decoder.decode_frame_into(
                self.width,
                self.height,
                false,
                buf,
                self.width as usize * bpp,
                emit_rows,
            )?;
        } else {
            let format = if self.has_alpha() {
                OutputFormat::Rgba
            } else {
                OutputFormat::Rgb
            };
            self.read_lossy_into_ctl(buf, self.width as usize * format.bpp(), format, stop, pulse)
                .at()?;
        }

        Ok(())
    }

    /// Reads the next frame of the animation.
    ///
    /// The frame contents are written into `buf` and the method returns the duration of the frame
    /// in milliseconds. If there are no more frames, the method returns
    /// `DecodeError::NoMoreFrames` and `buf` is left unchanged.
    ///
    pub fn read_frame(&mut self, buf: &mut [u8]) -> DecodeResult<u32> {
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            if let Some(pulse) = pulse
                && self.animation.next_frame == 0
            {
                crate::pulse::declare_total(pulse, u64::from(self.num_frames));
            }
            self.read_frame_ctl(buf, stop.unwrap_or(&enough::Unstoppable), pulse)
        })
    }

    /// [`read_frame`](Self::read_frame) with a pulse for this call only.
    ///
    /// The pulse's cancellation is checked together with the decoder's stored
    /// [`set_stop`](Self::set_stop) / [`set_pulse`](Self::set_pulse) policy,
    /// inside the VP8, VP8L and alpha decoders. The pulse is advanced by one
    /// unit when the frame is complete; the stored pulse is not. Pass
    /// `&how_far::StopOnly::borrowed(&token)` for cancellation alone.
    pub fn read_frame_with_pulse(
        &mut self,
        buf: &mut [u8],
        pulse: &dyn how_far::Pulse,
    ) -> DecodeResult<u32> {
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stored, _| match stored {
            Some(stored) => {
                let combined = how_far::WithStop::borrowed(pulse, stored);
                self.read_frame_ctl(buf, &combined, Some(&combined))
            }
            None => self.read_frame_ctl(buf, pulse, Some(pulse)),
        })
    }

    /// Decode one frame; a decode error poisons the animation until
    /// [`reset_animation`](Self::reset_animation). `pulse` gets one unit per
    /// completed frame.
    fn read_frame_ctl(
        &mut self,
        buf: &mut [u8],
        stop: &dyn enough::Stop,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> DecodeResult<u32> {
        if self.animation.failed {
            return Err(at!(DecodeError::InvalidParameter(String::from(
                "animation decode failed; reset required",
            ))));
        }
        let index = self.animation.next_frame;
        let result = self
            .read_frame_inner(buf, stop)
            .at_named("decode ANMF frame")
            .at_data(|| index);
        match &result {
            Ok(_) => {
                if let Some(pulse) = pulse {
                    pulse.advance(1);
                }
            }
            Err(e) if matches!(e.error(), DecodeError::NoMoreFrames) => {}
            Err(_) => self.animation.failed = true,
        }
        result
    }

    fn read_frame_inner(&mut self, buf: &mut [u8], stop: &dyn enough::Stop) -> DecodeResult<u32> {
        stop.check().map_err(|e| at!(DecodeError::from(e)))?;
        if !self.is_animated() {
            return Err(at!(DecodeError::InvalidParameter(String::from(
                "not an animated WebP",
            ))));
        }
        if Some(buf.len()) != self.output_buffer_size() {
            return Err(at!(DecodeError::ImageTooLarge));
        }

        if self.animation.next_frame == self.num_frames {
            return Err(at!(DecodeError::NoMoreFrames));
        }

        let ImageKind::Extended(info) = &self.kind else {
            unreachable!()
        };

        // Walk to the next ANMF the way `read_data` counted it: chunks are
        // padded to even size (#108), and other chunks may sit between frames
        // (#109).
        let data_len = self.r.get_ref().len() as u64;
        let mut cursor = crate::container::RiffChunkCursor::new(
            self.r.get_ref(),
            self.animation.next_frame_start,
            self.riff_end,
        );
        let anmf = loop {
            let Some(raw) = cursor.next_chunk() else {
                return Err(at!(DecodeError::ChunkHeaderInvalid(*b"ANMF")));
            };
            if &raw.fourcc == b"ANMF" {
                if raw.size >= 32 {
                    break raw;
                }
                return Err(at!(DecodeError::ChunkHeaderInvalid(*b"ANMF")));
            }
            if raw.next_pos > data_len {
                return Err(at!(DecodeError::BitStreamError));
            }
        };
        self.r
            .seek_from_start(anmf.payload_start)
            .map_err(|error| at!(error))?;
        let anmf_size_rounded = anmf.next_pos - anmf.payload_start;
        let anmf_start = anmf.chunk_start;

        // Read ANMF chunk
        let frame_x = extended::read_3_bytes(&mut self.r).map_err(|error| at!(error))? * 2;
        let frame_y = extended::read_3_bytes(&mut self.r).map_err(|error| at!(error))? * 2;
        let frame_width = extended::read_3_bytes(&mut self.r).map_err(|error| at!(error))? + 1;
        let frame_height = extended::read_3_bytes(&mut self.r).map_err(|error| at!(error))? + 1;
        if frame_width > 16384 || frame_height > 16384 {
            return Err(at!(DecodeError::ImageTooLarge));
        }
        if frame_x + frame_width > self.width || frame_y + frame_height > self.height {
            return Err(at!(DecodeError::FrameOutsideImage));
        }
        let duration = extended::read_3_bytes(&mut self.r).map_err(|error| at!(error))?;
        let frame_info = self.r.read_u8().map_err(|error| at!(error))?;
        let use_alpha_blending = frame_info & 0b00000010 == 0;
        let dispose = frame_info & 0b00000001 != 0;

        // Read normal bitstream now
        // Sub-chunk bounds use the padded ANMF size, as libwebp's
        // `ParseAnimationFrame` does: the ANMF's own pad byte may pad its last
        // sub-chunk.
        let (chunk, chunk_size, chunk_size_rounded) = read_chunk_header(&mut self.r)
            .map_err(|error| at!(error).at_str("read WebP chunk header"))?;
        if chunk_size_rounded + 24 > anmf_size_rounded {
            return Err(at!(DecodeError::ChunkHeaderInvalid(chunk.to_fourcc())));
        }

        // (bytes per pixel in frame_scratch, alpha flag as libwebp's demuxer
        // reports it — used for the keyframe decision only).
        let (frame_bpp, frame_declares_alpha): (usize, bool) = match chunk {
            WebPRiffChunk::VP8 => {
                // Lossy VP8 decode with buffer reuse across animation frames.
                // DecoderContext is lazily created and reused across lossy frames,
                // saving ~100KB of allocation per frame.
                let data_slice = self
                    .r
                    .take_slice(chunk_size as usize)
                    .map_err(|error| at!(error))?;
                let ctx = self
                    .animation
                    .ctx
                    .get_or_insert_with(|| alloc::boxed::Box::new(DecoderContext::new()));
                ctx.set_dithering_strength(self.webp_decode_options.dithering_strength);
                ctx.set_upsampling(self.webp_decode_options.lossy_upsampling);
                ctx.set_alloc_pref(self.limits.alloc_pref);
                let (w, h) = ctx.decode_to_rgb_with_stop(
                    data_slice,
                    &mut self.animation.frame_scratch,
                    3,
                    Some(stop),
                    None,
                )?;
                if u32::from(w) != frame_width || u32::from(h) != frame_height {
                    return Err(at!(DecodeError::InconsistentImageSizes));
                }
                (3, false)
            }
            WebPRiffChunk::VP8L => {
                let data_slice = self
                    .r
                    .take_slice(chunk_size as usize)
                    .map_err(|error| at!(error))?;
                // VP8L header: 0x2f signature, then 14+14 bits of size and
                // the `alpha_is_used` bit (bit 28 of the following LE u32).
                let vp8l_alpha = data_slice
                    .get(1..5)
                    .is_some_and(|b| (u32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 28) & 1 != 0);
                let mut lossless_decoder = LosslessDecoder::new(data_slice);
                lossless_decoder.set_stop(Some(stop));
                lossless_decoder.set_limits(Some(&self.limits));
                let frame_alloc = frame_width as usize * frame_height as usize * 4;
                self.limits.check_memory(frame_alloc)?;
                // Per-frame RGBA scratch sized from the frame header dimensions
                // → fallible by default (graceful OOM on a malicious header).
                super::alloc_util::try_resize_zeroed(
                    self.limits.alloc_pref,
                    true,
                    &mut self.animation.frame_scratch,
                    frame_alloc,
                )
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                lossless_decoder.decode_frame(
                    frame_width,
                    frame_height,
                    false,
                    &mut self.animation.frame_scratch,
                )?;
                (4, vp8l_alpha)
            }
            WebPRiffChunk::ALPH => {
                if chunk_size_rounded + 32 > anmf_size_rounded {
                    return Err(at!(DecodeError::ChunkHeaderInvalid(chunk.to_fourcc())));
                }

                // read alpha
                let alpha_slice = self
                    .r
                    .take_slice(chunk_size as usize)
                    .map_err(|error| at!(error))?;
                // Skip padding if chunk_size is odd
                if chunk_size_rounded > chunk_size {
                    self.r
                        .seek_relative((chunk_size_rounded - chunk_size) as i64)
                        .map_err(|error| at!(error))?;
                }
                let alpha_chunk = extended::read_alpha_chunk_with_stop(
                    alpha_slice,
                    frame_width as u16,
                    frame_height as u16,
                    &self.limits,
                    Some(stop),
                )?;

                // read opaque — lossy decode with buffer reuse
                let (next_chunk, next_chunk_size, next_chunk_size_rounded) =
                    read_chunk_header(&mut self.r).map_err(|error| at!(error))?;
                if chunk_size_rounded + next_chunk_size_rounded + 32 > anmf_size_rounded {
                    return Err(at!(DecodeError::ChunkHeaderInvalid(next_chunk.to_fourcc())));
                }

                let vp8_slice = self
                    .r
                    .take_slice(next_chunk_size as usize)
                    .map_err(|error| at!(error))?;
                let ctx = self
                    .animation
                    .ctx
                    .get_or_insert_with(|| alloc::boxed::Box::new(DecoderContext::new()));
                ctx.set_dithering_strength(self.webp_decode_options.dithering_strength);
                ctx.set_upsampling(self.webp_decode_options.lossy_upsampling);
                ctx.set_alloc_pref(self.limits.alloc_pref);
                let (w, h) = ctx.decode_to_rgb_with_stop(
                    vp8_slice,
                    &mut self.animation.frame_scratch,
                    4,
                    Some(stop),
                    None,
                )?;

                // The alpha plane was sized from the ANMF frame dimensions, but the
                // reconstruction loop below (and composite_frame afterwards) indexes it
                // with the embedded VP8's own decoded dimensions. A crafted animated
                // WebP whose VP8 keyframe declares different dims than its ANMF frame
                // would otherwise index `alpha_chunk.data` (or `frame_scratch`) out of
                // bounds and panic. Mirror the plain-VP8 arm and reject the mismatch.
                if u32::from(w) != frame_width || u32::from(h) != frame_height {
                    return Err(at!(DecodeError::InconsistentImageSizes));
                }

                let fw = usize::from(w);
                let fh = usize::from(h);

                for y in 0..fh {
                    stop.check().map_err(|e| at!(DecodeError::from(e)))?;
                    for x in 0..fw {
                        let predictor: u8 = get_alpha_predictor(
                            x,
                            y,
                            fw,
                            alpha_chunk.filtering_method,
                            &self.animation.frame_scratch,
                        );

                        let alpha_index = y * fw + x;
                        let buffer_index = alpha_index * 4 + 3;

                        self.animation.frame_scratch[buffer_index] =
                            predictor.wrapping_add(alpha_chunk.data[alpha_index]);
                    }
                }

                (4, true)
            }
            _ => return Err(at!(DecodeError::ChunkHeaderInvalid(chunk.to_fourcc()))),
        };

        stop.check().map_err(|e| at!(DecodeError::from(e)))?;
        // libwebp's WebPAnimDecoder ignores the ANIM background color and
        // composites onto transparent black; a caller-set background
        // (`set_background_color`) overrides that.
        let clear_color = info.background_color.unwrap_or([0, 0, 0, 0]);

        if self.animation.canvas.is_none() {
            self.animation.canvas = {
                let canvas_alloc = self.width as usize * self.height as usize * 4;
                self.limits.check_memory(canvas_alloc)?;
                // The animation canvas is the allocation `alloc_util`'s own
                // doc names as fallible-by-default; it was a plain `vec!`
                // until #63/#78-B. Frame 1 is always a keyframe, which fills it.
                let canvas =
                    super::alloc_util::alloc_zeroed(self.limits.alloc_pref, true, canvas_alloc)
                        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
                Some(canvas)
            }
        }
        let prev = (self.animation.next_frame > 0).then_some(extended::PrevFrame {
            x: self.animation.previous_frame_x_offset,
            y: self.animation.previous_frame_y_offset,
            width: self.animation.previous_frame_width,
            height: self.animation.previous_frame_height,
            dispose_to_background: self.animation.dispose_next_frame,
            was_keyframe: self.animation.previous_frame_was_keyframe,
        });
        let is_keyframe = extended::composite_frame(
            self.animation.canvas.as_mut().unwrap(),
            self.width,
            self.height,
            clear_color,
            &self.animation.frame_scratch,
            frame_bpp,
            frame_x,
            frame_y,
            frame_width,
            frame_height,
            frame_declares_alpha,
            use_alpha_blending,
            prev,
        )?;

        stop.check().map_err(|e| at!(DecodeError::from(e)))?;
        self.animation.previous_frame_width = frame_width;
        self.animation.previous_frame_height = frame_height;
        self.animation.previous_frame_x_offset = frame_x;
        self.animation.previous_frame_y_offset = frame_y;
        self.animation.previous_frame_was_keyframe = is_keyframe;

        self.animation.dispose_next_frame = dispose;
        self.animation.next_frame_start = anmf_start + 8 + anmf_size_rounded;
        self.animation.next_frame += 1;

        if self.has_alpha() {
            buf.copy_from_slice(self.animation.canvas.as_ref().unwrap());
        } else {
            crate::packed_pixels::rgba_to_rgb(self.animation.canvas.as_ref().unwrap(), buf)
                .map_err(|error| at!(garb_err(error)))?;
        }

        Ok(duration)
    }

    /// Resets the animation to the first frame.
    ///
    pub fn reset_animation(&mut self) -> DecodeResult<()> {
        if !self.is_animated() {
            return Err(at!(DecodeError::InvalidParameter(String::from(
                "not an animated WebP",
            ))));
        }
        self.animation.failed = false;
        self.animation.next_frame = 0;
        self.animation.next_frame_start = self.chunks.get(&WebPRiffChunk::ANMF).unwrap().start - 8;
        self.animation.dispose_next_frame = true;
        // Compositing state must restart from the fresh-decoder shape too:
        // the canvas is re-created (background-filled) on the next frame,
        // and there is no "previous frame" rectangle to dispose. Leaving the
        // last pass's canvas + rectangle in place made frame 1 of the next
        // pass clear only the LAST frame's rectangle and paint over stale
        // pixels everywhere else (#78: `decode_all()` twice returned two
        // different first frames).
        self.animation.canvas = None;
        self.animation.previous_frame_width = 0;
        self.animation.previous_frame_height = 0;
        self.animation.previous_frame_x_offset = 0;
        self.animation.previous_frame_y_offset = 0;
        self.animation.previous_frame_was_keyframe = false;
        Ok(())
    }

    /// Sets the upsampling method that is used in lossy decoding
    pub fn set_lossy_upsampling(&mut self, upsampling_method: UpsamplingMethod) {
        self.webp_decode_options.lossy_upsampling = upsampling_method;
    }

    /// True if this is a static (non-animated) VP8L lossless image.
    #[inline]
    pub(crate) fn is_static_lossless(&self) -> bool {
        !self.is_animated() && self.chunks.contains_key(&WebPRiffChunk::VP8L)
    }

    /// True if this is a static (non-animated) VP8 lossy image.
    #[inline]
    fn is_static_lossy(&self) -> bool {
        !self.is_animated() && self.chunks.contains_key(&WebPRiffChunk::VP8)
    }

    /// Decode a static VP8 lossy image directly into `output` with `dst_stride`
    /// and target [`OutputFormat`], avoiding intermediate full-frame buffers.
    fn read_lossy_into(
        &mut self,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
    ) -> DecodeResult<()> {
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            self.read_lossy_into_ctl(output, dst_stride, format, stop, pulse)
        })
    }

    fn read_lossy_into_ctl(
        &mut self,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> DecodeResult<()> {
        let range = self
            .chunks
            .get(&WebPRiffChunk::VP8)
            .ok_or_else(|| at!(DecodeError::ChunkMissing))?
            .clone();
        let data_buf = self.r.get_ref();
        let vp8_data = slice_chunk(data_buf, &range)?;

        if let Some(stop) = stop {
            stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
        }

        let dithering_strength = self.webp_decode_options.dithering_strength;
        let lossy_upsampling = self.webp_decode_options.lossy_upsampling;
        let alloc_pref = self.limits.alloc_pref;
        let expected = Some((self.width, self.height));
        let ctx = self.animation.ctx_mut();
        ctx.set_dithering_strength(dithering_strength);
        ctx.set_upsampling(lossy_upsampling);
        ctx.set_alloc_pref(alloc_pref);
        let (w, h) = ctx.decode_to_slice_with_stop(
            vp8_data, output, dst_stride, format, expected, stop, pulse,
        )?;

        if self.has_alpha()
            && let Some(alpha_off) = format.alpha_offset()
        {
            let alpha_range = self
                .chunks
                .get(&WebPRiffChunk::ALPH)
                .ok_or_else(|| at!(DecodeError::ChunkMissing))?
                .clone();
            let alpha_slice = slice_chunk(data_buf, &alpha_range)?;
            let mut alpha_chunk =
                extended::read_alpha_chunk_with_stop(alpha_slice, w, h, &self.limits, stop).at()?;
            if let Some(stop) = stop {
                stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
            }
            extended::apply_alpha_to_strided_output(
                &mut alpha_chunk,
                usize::from(w),
                usize::from(h),
                output,
                dst_stride,
                alpha_off,
            );
        }

        Ok(())
    }

    /// Decode a static VP8L image directly into `output` using `emit_rows` and
    /// `stride_bytes`, honoring `self.limits`, `self.stop`, and `self.pulse`.
    /// Clone decoder limits with live output and retained ICC bytes deducted
    /// so VP8L workspace allocations (e.g. history buffer) share `max_memory`.
    fn lossless_limits(&self, output_bytes: usize) -> super::limits::Limits {
        let mut limits = self.limits.clone();
        if let Some(max) = limits.max_memory {
            let live = (output_bytes as u64).saturating_add(self.live_icc_bytes as u64);
            limits.max_memory = Some(max.saturating_sub(live));
        }
        limits
    }

    fn read_lossless_into(
        &mut self,
        output: &mut [u8],
        stride_bytes: usize,
        emit_rows: EmitRowsFn,
    ) -> DecodeResult<()> {
        let range = self
            .chunks
            .get(&WebPRiffChunk::VP8L)
            .ok_or_else(|| at!(DecodeError::ChunkMissing))?
            .clone();
        let data_slice = self.chunk_slice(&range)?;
        let width = self.width;
        let height = self.height;
        let ll_limits = self.lossless_limits(output.len());
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            if let Some(pulse) = pulse {
                crate::pulse::declare_total(pulse, u64::from(height));
            }
            let report = pulse.map(|p| p as &dyn how_far::Report);
            let mut decoder = LosslessDecoder::new(data_slice);
            decoder.set_stop(stop);
            decoder.set_report(report);
            decoder.set_limits(Some(&ll_limits));
            decoder
                .decode_frame_into(width, height, false, output, stride_bytes, emit_rows)
                .at_named("decode VP8L image")?;
            Ok(())
        })
    }

    /// Decode a static VP8L image directly to 16-row ARGB strips via `on_strip`,
    /// without allocating a full-frame RGB/RGBA output buffer.
    ///
    /// Returns `Ok(true)` if all rows completed, or `Ok(false)` if `on_strip`
    /// aborted early (e.g. on sink error).
    pub(crate) fn read_lossless_to_strips(
        &mut self,
        on_strip: super::lossless::LosslessStripCallback<'_>,
    ) -> DecodeResult<bool> {
        let range = self
            .chunks
            .get(&WebPRiffChunk::VP8L)
            .ok_or_else(|| at!(DecodeError::ChunkMissing))?
            .clone();
        let data_slice = self.chunk_slice(&range)?;
        let width = self.width;
        let height = self.height;
        let limits = &self.limits;
        crate::pulse::with_pulse_opt(self.pulse, self.stop, |stop, pulse| {
            if let Some(pulse) = pulse {
                crate::pulse::declare_total(pulse, u64::from(height));
            }
            let report = pulse.map(|p| p as &dyn how_far::Report);
            let mut decoder = LosslessDecoder::new(data_slice);
            decoder.set_stop(stop);
            decoder.set_report(report);
            decoder.set_limits(Some(limits));
            decoder
                .decode_frame_to_strips(width, height, false, on_strip)
                .at_named("decode VP8L image")
        })
    }
}

/// Convert a garb SizeError into a DecodeError.
fn garb_err(e: crate::packed_pixels::SizeError) -> DecodeError {
    DecodeError::InvalidParameter(alloc::format!("pixel conversion: {e}"))
}

pub(crate) fn read_fourcc(r: &mut SliceReader) -> Result<WebPRiffChunk, DecodeError> {
    let mut chunk_fourcc = [0; 4];
    r.read_exact(&mut chunk_fourcc)?;
    Ok(WebPRiffChunk::from_fourcc(chunk_fourcc))
}

pub(crate) fn read_chunk_header(
    r: &mut SliceReader,
) -> Result<(WebPRiffChunk, u64, u64), DecodeError> {
    let chunk = read_fourcc(r)?;
    let chunk_size = r.read_u32_le()?;
    let chunk_size_rounded = chunk_size.saturating_add(chunk_size & 1);
    Ok((chunk, chunk_size.into(), chunk_size_rounded.into()))
}

// ============================================================================
// Internal decode helpers
// ============================================================================

/// Decode WebP data to its native pixel format (RGB or RGBA).
/// Returns (pixels, width, height, has_alpha).
#[allow(dead_code)]
fn decode_native_internal(
    data: &[u8],
    options: &WebPDecodeOptions,
    limits: &super::limits::Limits,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> DecodeResult<(Vec<u8>, u32, u32, bool)> {
    // Limits and the stop token must reach the constructor so `read_data`'s
    // dimension/frame gates and the VP8X chunk walk see them; a later
    // `set_limits`/`set_stop` runs after those checks.
    let mut decoder = WebPDecoder::new_with_options_and_limits(
        data,
        options.clone(),
        limits.clone(),
        stop,
        pulse,
    )?;
    let (w, h) = decoder.dimensions();
    let output_size = decoder
        .output_buffer_size()
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    limits.check_memory(output_size)?;
    // Final decoded output buffer sized from the decoded header dimensions →
    // fallible by default (graceful OOM on a malicious header).
    let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
    decoder.read_image(&mut pixels).at()?;
    Ok((pixels, w, h, decoder.has_alpha()))
}

/// YUV decodes refuse animated files, as libwebp's `WebPDecode` does: the
/// planes would come from a composited canvas, not a frame's own YUV.
/// [`AnimationDecoder`](crate::mux::AnimationDecoder) decodes frames.
fn refuse_animation(decoder: &WebPDecoder<'_>) -> DecodeResult<()> {
    if decoder.is_animated() {
        return Err(at!(DecodeError::UnsupportedFeature(String::from(
            "animated WebP: decode its frames with AnimationDecoder",
        ))));
    }
    Ok(())
}

#[allow(dead_code)]
enum StrideSpec {
    /// Whole-pixel stride (`None` = packed `width`); requires `stride * h` bytes.
    Pixels(Option<u32>),
    /// Arbitrary byte stride (`>= width * bpp`); requires `(h - 1) * stride + row_bytes` bytes.
    Bytes(usize),
}

#[allow(dead_code)]
fn emit_rows_for_format(format: OutputFormat) -> EmitRowsFn {
    match format {
        OutputFormat::Rgb => emit_rgb_rows,
        OutputFormat::Rgba => emit_rgba_rows,
        OutputFormat::Bgr => emit_bgr_rows,
        OutputFormat::Bgra => emit_bgra_rows,
        OutputFormat::Argb => emit_argb_rows,
    }
}

/// Validate output buffer length and pixel stride, returning `dst_stride` in bytes.
fn validate_output_stride(
    output_len: usize,
    w: u32,
    h: u32,
    bpp: usize,
    stride_pixels: Option<u32>,
) -> DecodeResult<usize> {
    let wu = w as usize;
    let hu = h as usize;
    let stride_px = stride_pixels.unwrap_or(w) as usize;
    if stride_px < wu {
        return Err(at!(DecodeError::InvalidParameter(format!(
            "stride_pixels {} < width {}",
            stride_px, w
        ))));
    }
    let dst_stride = stride_px
        .checked_mul(bpp)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    let required = dst_stride
        .checked_mul(hu)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    if output_len < required {
        return Err(at!(DecodeError::InvalidParameter(format!(
            "output buffer too small: got {}, need {}",
            output_len, required
        ))));
    }
    Ok(dst_stride)
}

/// Validate output buffer length and arbitrary byte stride, returning `dst_stride_bytes`.
///
/// Matches `zenpixels` strided-slice bounds: `dst_stride_bytes >= w * bpp` and, for `h > 0`,
/// `output_len >= (h - 1) * dst_stride_bytes + w * bpp` (no trailing padding required after
/// the last row).
fn validate_output_byte_stride(
    output_len: usize,
    w: u32,
    h: u32,
    bpp: usize,
    dst_stride_bytes: usize,
) -> DecodeResult<usize> {
    let wu = w as usize;
    let hu = h as usize;
    let row_bytes = wu
        .checked_mul(bpp)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    if dst_stride_bytes < row_bytes {
        return Err(at!(DecodeError::InvalidParameter(format!(
            "dst_stride_bytes {} < row_bytes {}",
            dst_stride_bytes, row_bytes
        ))));
    }
    let required = if hu == 0 {
        0
    } else {
        dst_stride_bytes
            .checked_mul(hu - 1)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?
    };
    if output_len < required {
        return Err(at!(DecodeError::InvalidParameter(format!(
            "output buffer too small: got {}, need {}",
            output_len, required
        ))));
    }
    Ok(dst_stride_bytes)
}

/// Bounds-validated chunk slice helper safe against `u64 -> usize` truncation on 32-bit targets.
fn slice_chunk<'a>(buf: &'a [u8], range: &Range<u64>) -> DecodeResult<&'a [u8]> {
    let start = usize::try_from(range.start).map_err(|_| at!(DecodeError::InvalidChunkSize))?;
    let end = usize::try_from(range.end).map_err(|_| at!(DecodeError::InvalidChunkSize))?;
    buf.get(start..end)
        .ok_or_else(|| at!(DecodeError::InvalidChunkSize))
}

enum StaticDecode {
    /// Static VP8L or VP8 decoded directly into the requested output format.
    Done(Vec<u8>),
    /// Animated image decoded into its native (RGB or RGBA) format.
    Native { pixels: Vec<u8>, has_alpha: bool },
}

/// Non-generic helper that decodes static VP8L or VP8 directly into a single
/// output buffer in the requested format, or falls back to native `read_image`
/// for animated images.
#[allow(clippy::too_many_arguments)]
fn decode_static_or_native(
    data: &[u8],
    options: &WebPDecodeOptions,
    limits: &super::limits::Limits,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
    format: OutputFormat,
    emit_rows: EmitRowsFn,
) -> DecodeResult<(StaticDecode, u32, u32)> {
    let mut decoder = WebPDecoder::new_with_options_and_limits(
        data,
        options.clone(),
        limits.clone(),
        stop,
        pulse,
    )?;
    let (w, h) = decoder.dimensions();
    let bpp = format.bpp();

    if decoder.is_static_lossless() || decoder.is_static_lossy() {
        let output_size = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(bpp))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        limits.check_memory(output_size)?;
        let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        let stride = w as usize * bpp;
        if decoder.is_static_lossless() {
            decoder
                .read_lossless_into(&mut pixels, stride, emit_rows)
                .at()?;
        } else {
            decoder.read_lossy_into(&mut pixels, stride, format).at()?;
        }
        return Ok((StaticDecode::Done(pixels), w, h));
    }

    let output_size = decoder
        .output_buffer_size()
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    limits.check_memory(output_size)?;
    let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
    decoder.read_image(&mut pixels).at()?;
    Ok((
        StaticDecode::Native {
            pixels,
            has_alpha: decoder.has_alpha(),
        },
        w,
        h,
    ))
}

enum StaticDecodeInto {
    /// Static VP8L or VP8 emitted directly into caller's `output`.
    Done,
    /// Animated image decoded into native (RGB or RGBA) buffer; caller
    /// converts into `output` using `dst_stride`.
    Native {
        pixels: Vec<u8>,
        has_alpha: bool,
        dst_stride: usize,
    },
}

/// Non-generic helper that emits static VP8L or VP8 directly into `output`,
/// or falls back to native `read_image` for animated images.
#[allow(clippy::too_many_arguments)]
fn decode_static_into_or_native(
    data: &[u8],
    options: &WebPDecodeOptions,
    limits: &super::limits::Limits,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
    output: &mut [u8],
    stride: StrideSpec,
    expected_dims: Option<(u32, u32)>,
    format: OutputFormat,
    emit_rows: EmitRowsFn,
) -> DecodeResult<(StaticDecodeInto, u32, u32)> {
    let mut decoder = WebPDecoder::new_with_options_and_limits(
        data,
        options.clone(),
        limits.clone(),
        stop,
        pulse,
    )?;
    let (w, h) = decoder.dimensions();
    if let Some((exp_w, exp_h)) = expected_dims
        && (w, h) != (exp_w, exp_h)
    {
        return Err(at!(DecodeError::InvalidParameter(format!(
            "output view dimensions {exp_w}x{exp_h} do not match image dimensions {w}x{h}"
        ))));
    }
    let bpp = format.bpp();
    let dst_stride = match stride {
        StrideSpec::Pixels(stride_pixels) => {
            validate_output_stride(output.len(), w, h, bpp, stride_pixels)?
        }
        StrideSpec::Bytes(dst_stride_bytes) => {
            validate_output_byte_stride(output.len(), w, h, bpp, dst_stride_bytes)?
        }
    };

    if decoder.is_static_lossless() || decoder.is_static_lossy() {
        if decoder.is_static_lossless() {
            decoder.read_lossless_into(output, dst_stride, emit_rows)?;
        } else {
            decoder.read_lossy_into(output, dst_stride, format)?;
        }
        return Ok((StaticDecodeInto::Done, w, h));
    }

    let output_size = decoder
        .output_buffer_size()
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    limits.check_memory(output_size)?;
    let mut pixels = super::alloc_util::alloc_zeroed(limits.alloc_pref, true, output_size)
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
    decoder.read_image(&mut pixels).at()?;
    Ok((
        StaticDecodeInto::Native {
            pixels,
            has_alpha: decoder.has_alpha(),
            dst_stride,
        },
        w,
        h,
    ))
}

/// Expand native (RGB or RGBA) pixels to RGBA when `!has_alpha`.
fn native_to_rgba(
    pixels: Vec<u8>,
    w: u32,
    h: u32,
    has_alpha: bool,
    alloc_pref: super::alloc_util::AllocPreference,
) -> DecodeResult<Vec<u8>> {
    if has_alpha {
        Ok(pixels)
    } else {
        let mut rgba =
            super::alloc_util::alloc_zeroed(alloc_pref, true, (w as usize) * (h as usize) * 4)
                .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        crate::packed_pixels::rgb_to_rgba(&pixels, &mut rgba).map_err(|e| at!(garb_err(e)))?;
        Ok(rgba)
    }
}

/// Copy native decoded bytes (RGB or RGBA) into `output` in `format` with `dst_stride`.
#[allow(clippy::too_many_arguments)]
fn copy_native_to_output(
    pixels: Vec<u8>,
    w: u32,
    h: u32,
    has_alpha: bool,
    format: OutputFormat,
    output: &mut [u8],
    dst_stride: usize,
) -> DecodeResult<()> {
    let wu = w as usize;
    let hu = h as usize;
    match format {
        OutputFormat::Rgba => {
            if has_alpha {
                let row_bytes = wu * 4;
                for y in 0..hu {
                    output[y * dst_stride..][..row_bytes]
                        .copy_from_slice(&pixels[y * row_bytes..][..row_bytes]);
                }
            } else {
                crate::packed_pixels::rgb_to_rgba_strided(
                    &pixels,
                    output,
                    wu,
                    hu,
                    wu * 3,
                    dst_stride,
                )
                .map_err(|e| at!(garb_err(e)))?;
            }
        }
        OutputFormat::Rgb => {
            if !has_alpha {
                let row_bytes = wu * 3;
                for y in 0..hu {
                    output[y * dst_stride..][..row_bytes]
                        .copy_from_slice(&pixels[y * row_bytes..][..row_bytes]);
                }
            } else {
                crate::packed_pixels::rgba_to_rgb_strided(
                    &pixels,
                    output,
                    wu,
                    hu,
                    wu * 4,
                    dst_stride,
                )
                .map_err(|e| at!(garb_err(e)))?;
            }
        }
        OutputFormat::Bgra => {
            if has_alpha {
                crate::packed_pixels::rgba_to_bgra_strided(
                    &pixels,
                    output,
                    wu,
                    hu,
                    wu * 4,
                    dst_stride,
                )
                .map_err(|e| at!(garb_err(e)))?;
            } else {
                for y in 0..hu {
                    let src = &pixels[y * wu * 3..][..wu * 3];
                    let dst = &mut output[y * dst_stride..][..wu * 4];
                    for (d, s) in dst
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<3>().0)
                    {
                        *d = [s[2], s[1], s[0], 255];
                    }
                }
            }
        }
        OutputFormat::Argb => {
            if has_alpha {
                crate::packed_pixels::rgba_to_argb_strided(
                    &pixels,
                    output,
                    wu,
                    hu,
                    wu * 4,
                    dst_stride,
                )
                .map_err(|e| at!(garb_err(e)))?;
            } else {
                for y in 0..hu {
                    let src = &pixels[y * wu * 3..][..wu * 3];
                    let dst = &mut output[y * dst_stride..][..wu * 4];
                    for (d, s) in dst
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<3>().0)
                    {
                        *d = [255, s[0], s[1], s[2]];
                    }
                }
            }
        }
        OutputFormat::Bgr => {
            if has_alpha {
                crate::packed_pixels::rgba_to_bgr_strided(
                    &pixels,
                    output,
                    wu,
                    hu,
                    wu * 4,
                    dst_stride,
                )
                .map_err(|e| at!(garb_err(e)))?;
            } else {
                for y in 0..hu {
                    let src = &pixels[y * wu * 3..][..wu * 3];
                    let dst = &mut output[y * dst_stride..][..wu * 3];
                    for (d, s) in dst
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<3>().0)
                    {
                        *d = [s[2], s[1], s[0]];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolve the authoritative [`zenpixels::PixelFormat`] and [`zenpixels::ColorOrigin`]
/// for a decoded WebP image (delegating to [`WebPDecoder::decoded_color_and_orientation`]).
///
/// Unused helper kept only if internal tests need it; prefer
/// [`WebPDecoder::decoded_color_and_orientation`] on an already-constructed decoder.
#[allow(dead_code)]
fn _unused_color_marker() {}

// ============================================================================
// Core zenpixels-native free decode functions
// (Raw flat-buffer adapters live in `crate::oneshot`.)
// ============================================================================

/// Decode WebP data to its native pixel format as a [`zenpixels::PixelBuf`].
///
/// Returns `RGBA8` when the image has alpha or `RGB8` when opaque, tagged with
/// the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
///
/// # Example
///
/// ```rust,no_run
/// let webp_data: &[u8] = &[]; // your WebP data
/// let pixels = zenwebp::decoder::decode(webp_data)?;
/// println!("{}x{} ({:?})", pixels.width(), pixels.height(), pixels.format());
/// # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
/// ```
#[track_caller]
pub fn decode(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode()
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8).
///
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
/// For a flat `(Vec<u8>, u32, u32)` tuple, use [`crate::oneshot::decode_rgba`].
#[track_caller]
pub fn decode_rgba(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_rgba()
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGB8`](zenpixels::SampleLayout::RGB8).
///
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
/// For a flat `(Vec<u8>, u32, u32)` tuple, use [`crate::oneshot::decode_rgb`].
#[track_caller]
pub fn decode_rgb(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_rgb()
}

/// Decode WebP data directly into a caller-owned [`zenpixels::PixelViewMut`].
///
/// Supports `RGB8`, `RGBA8`, `BGR8`, and `BGRA8` (including premultiplied alpha
/// on alpha layouts), both single-slab strided and banded views.
///
/// Returns the decoded image's authoritative [`zenpixels::PixelFormat`].
#[track_caller]
pub fn decode_into(
    data: &[u8],
    output: &mut zenpixels::PixelViewMut<'_>,
) -> DecodeResult<zenpixels::PixelFormat> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_into(output)
}

/// Image information obtained from WebP data header.
#[derive(Debug, Clone)]
pub struct ImageInfo {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Whether the image has an alpha channel.
    pub has_alpha: bool,
    /// Whether the image uses lossy compression.
    pub is_lossy: bool,
    /// Whether the image is animated.
    pub has_animation: bool,
    /// Number of frames (1 for static images).
    pub frame_count: u32,
    /// Bitstream format (lossy or lossless).
    pub format: BitstreamFormat,
    /// EXIF orientation (1-8), parsed from the EXIF chunk if present.
    ///
    /// WebP does not apply orientation during decode — pixels are returned
    /// in stored order. Use this value to transform for display.
    /// `None` if no EXIF data or no orientation tag.
    pub orientation: Option<zenpixels::Orientation>,
    /// ICC color profile, if present.
    pub icc_profile: Option<Vec<u8>>,
    /// EXIF metadata, if present.
    pub exif: Option<Vec<u8>>,
    /// XMP metadata, if present.
    pub xmp: Option<Vec<u8>>,
}

impl ImageInfo {
    /// Minimum bytes needed to probe WebP metadata.
    ///
    /// This is a conservative estimate that covers the RIFF header, VP8/VP8L chunk
    /// header, and enough data to read basic image metadata. Actual images may be
    /// larger, but this is sufficient for probing.
    pub const PROBE_BYTES: usize = 64;

    /// Parse image information from WebP data (alias for [`from_webp`](Self::from_webp)).
    ///
    /// This is a fast probing operation that only parses headers without decoding
    /// the full image data.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use zenwebp::ImageInfo;
    ///
    /// let webp_data: &[u8] = &[]; // your WebP data
    /// let info = ImageInfo::from_bytes(webp_data)?;
    /// println!("{}x{}, alpha={}", info.width, info.height, info.has_alpha);
    /// # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
    /// ```
    #[track_caller]
    pub fn from_bytes(data: &[u8]) -> DecodeResult<Self> {
        Self::from_webp(data)
    }

    /// Parse image information from WebP data.
    ///
    /// Extracts dimensions, format info, and metadata (ICC, EXIF, XMP) in a single
    /// pass. This replaces the need to use both [`WebPDecoder`] and
    /// [`WebPDemuxer`](crate::mux::WebPDemuxer) for probing.
    #[track_caller]
    pub fn from_webp(data: &[u8]) -> DecodeResult<Self> {
        let mut decoder = WebPDecoder::new(data)?;
        let (width, height) = decoder.dimensions();
        let is_lossy = decoder.is_lossy();
        let is_animated = decoder.is_animated();
        let frame_count = if is_animated { decoder.num_frames() } else { 1 };
        let format = if is_lossy {
            BitstreamFormat::Lossy
        } else {
            BitstreamFormat::Lossless
        };
        let icc_profile = decoder.icc_profile().unwrap_or(None);
        let exif = decoder.exif_metadata().unwrap_or(None);
        let xmp = decoder.xmp_metadata().unwrap_or(None);
        let orientation = exif
            .as_deref()
            .and_then(crate::exif_orientation::parse_orientation)
            .and_then(zenpixels::Orientation::from_exif);
        Ok(Self {
            width,
            height,
            has_alpha: decoder.has_alpha(),
            is_lossy,
            has_animation: is_animated,
            frame_count,
            format,
            orientation,
            icc_profile,
            exif,
            xmp,
        })
    }

    /// Estimate resource consumption for decoding this image.
    ///
    /// Returns memory, time, and output size estimates. See
    /// [`heuristics::estimate_decode`](crate::heuristics::estimate_decode) for details.
    #[must_use]
    pub fn estimate_decode(&self, output_bpp: u8) -> crate::heuristics::DecodeEstimate {
        if self.has_animation {
            crate::heuristics::estimate_animation_decode(self.width, self.height, self.frame_count)
        } else {
            crate::heuristics::estimate_decode(self.width, self.height, output_bpp)
        }
    }
}

/// Bitstream compression format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BitstreamFormat {
    /// Lossy compression (VP8).
    #[default]
    Lossy,
    /// Lossless compression (VP8L).
    Lossless,
}

impl core::fmt::Display for BitstreamFormat {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BitstreamFormat::Lossy => f.write_str("lossy"),
            BitstreamFormat::Lossless => f.write_str("lossless"),
        }
    }
}

/// Decoded YUV 4:2:0 planar image data.
///
/// Contains separate Y, U, and V planes at their native resolutions.
/// Y is full resolution, U and V are half resolution in each dimension.
#[derive(Debug, Clone)]
pub struct YuvPlanes {
    /// Luma plane (full resolution).
    pub y: Vec<u8>,
    /// Chroma blue plane (half resolution in each dimension).
    pub u: Vec<u8>,
    /// Chroma red plane (half resolution in each dimension).
    pub v: Vec<u8>,
    /// Width of the luma plane in pixels.
    pub y_width: u32,
    /// Height of the luma plane in pixels.
    pub y_height: u32,
    /// Width of each chroma plane in pixels.
    pub uv_width: u32,
    /// Height of each chroma plane in pixels.
    pub uv_height: u32,
}

impl YuvPlanes {
    /// Borrow these planes as a zero-copy [`zenpixels::PlanarView`].
    ///
    /// Tags the view with WebP VP8's native YCbCr 4:2:0 metadata:
    /// [`ChromaSiting::Center`](zenpixels::ChromaSiting::Center),
    /// [`MatrixCoefficients::BT601`](zenpixels::MatrixCoefficients::BT601), and
    /// [`SignalRange::Narrow`](zenpixels::SignalRange::Narrow).
    pub fn as_planar_view(
        &self,
    ) -> core::result::Result<zenpixels::PlanarView<'_>, whereat::At<zenpixels::BufferError>> {
        use zenpixels::{
            ChromaSiting, MatrixCoefficients, PlanarView, PlaneFormat, PlaneRole, PlaneView,
            SampleType, SignalRange,
        };
        let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
        let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
        let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();
        let y = PlaneView::from_bytes(&self.y, self.y_width, self.y_height, y_fmt)?;
        let u = PlaneView::from_bytes(&self.u, self.uv_width, self.uv_height, u_fmt)?;
        let v = PlaneView::from_bytes(&self.v, self.uv_width, self.uv_height, v_fmt)?;
        Ok(PlanarView::new_with_crop_origin(
            self.y_width,
            self.y_height,
            (0, 0),
            ChromaSiting::Center,
            &[y, u, v],
        )?
        .with_matrix_coefficients(MatrixCoefficients::BT601)
        .with_range_override(SignalRange::Narrow))
    }

    /// Move these planes into an owned [`zenpixels::PlanarBuf`] without copying pixel data.
    ///
    /// Tags the buffer with WebP VP8's native YCbCr 4:2:0 metadata:
    /// [`ChromaSiting::Center`](zenpixels::ChromaSiting::Center),
    /// [`MatrixCoefficients::BT601`](zenpixels::MatrixCoefficients::BT601), and
    /// [`SignalRange::Narrow`](zenpixels::SignalRange::Narrow).
    pub fn into_planar_buf(
        self,
    ) -> core::result::Result<zenpixels::PlanarBuf, whereat::At<zenpixels::BufferError>> {
        use zenpixels::{
            ChromaSiting, MatrixCoefficients, PlanarBuf, PlaneBuf, PlaneFormat, PlaneRole,
            SampleType, SignalRange,
        };
        let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
        let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
        let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();
        let y = PlaneBuf::from_samples(self.y, self.y_width, self.y_height, y_fmt)?;
        let u = PlaneBuf::from_samples(self.u, self.uv_width, self.uv_height, u_fmt)?;
        let v = PlaneBuf::from_samples(self.v, self.uv_width, self.uv_height, v_fmt)?;
        Ok(PlanarBuf::new_with_crop_origin(
            self.y_width,
            self.y_height,
            (0, 0),
            ChromaSiting::Center,
            alloc::vec![y, u, v],
        )?
        .with_matrix_coefficients(MatrixCoefficients::BT601)
        .with_range_override(SignalRange::Narrow))
    }
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGRA8`](zenpixels::SampleLayout::BGRA8).
///
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
/// For a flat `(Vec<u8>, u32, u32)` tuple, use [`crate::oneshot::decode_bgra`].
#[track_caller]
pub fn decode_bgra(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_bgra()
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGR8`](zenpixels::SampleLayout::BGR8).
///
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
/// For a flat `(Vec<u8>, u32, u32)` tuple, use [`crate::oneshot::decode_bgr`].
#[track_caller]
pub fn decode_bgr(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_bgr()
}

/// Decode WebP data to raw YUV 4:2:0 planes.
///
/// For VP8 lossy images, returns the native YUV planes without upsampling.
/// For VP8L lossless images, decodes to RGB, then converts with libwebp's
/// encoder RGB->YUV import, as libwebp does after 1.6.0. Animated files are
/// refused, as libwebp does.
///
/// # Returns
/// [`YuvPlanes`] containing separate Y, U, and V buffers.
#[track_caller]
pub fn decode_yuv420(data: &[u8]) -> DecodeResult<YuvPlanes> {
    decode_yuv420_with_config(data, &DecodeConfig::default(), None, None)
}

/// [`decode_yuv420`] under a caller-supplied [`DecodeConfig`]: the config's
/// limits gate the header (dimensions / pixels / frames) and decide whether
/// the plane buffers are allocated fallibly.
#[track_caller]
fn decode_yuv420_with_config(
    data: &[u8],
    config: &DecodeConfig,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> DecodeResult<YuvPlanes> {
    let decoder = WebPDecoder::new_with_options_and_limits(
        data,
        config.to_options(),
        config.limits.clone(),
        stop,
        pulse,
    )?;
    let alloc_pref = config.limits.alloc_pref;
    refuse_animation(&decoder)?;
    let (expected_w, expected_h) = decoder.dimensions();

    if decoder.is_lossy() {
        // For lossy images, extract the native YUV planes from the VP8 frame
        if let Some(range) = decoder.chunks.get(&WebPRiffChunk::VP8) {
            let data_slice = decoder.chunk_slice(range)?;
            let mut ctx = super::vp8v2::DecoderContext::new();
            let mut frame = ctx.decode_to_frame_checked(
                data_slice,
                Some((expected_w, expected_h)),
                Some(&config.limits),
                stop,
                pulse,
            )?;
            let w = u32::from(frame.width);
            let h = u32::from(frame.height);
            let uv_w = w.div_ceil(2);
            let uv_h = h.div_ceil(2);

            let buffer_width = {
                let diff = w % 16;
                if diff > 0 {
                    (w + 16 - diff) as usize
                } else {
                    w as usize
                }
            };
            let chroma_bw = buffer_width / 2;

            // Zero-copy fast path: when width is MB-aligned (multiple of 16),
            // each plane already has tight row stride (`w` and `w/2`). Truncate
            // any trailing vertical MB padding and move the decoded Vecs out.
            if buffer_width == w as usize {
                frame.ybuf.truncate((w as usize) * (h as usize));
                frame.ubuf.truncate((uv_w as usize) * (uv_h as usize));
                frame.vbuf.truncate((uv_w as usize) * (uv_h as usize));
                return Ok(YuvPlanes {
                    y: frame.ybuf,
                    u: frame.ubuf,
                    v: frame.vbuf,
                    y_width: w,
                    y_height: h,
                    uv_width: uv_w,
                    uv_height: uv_h,
                });
            }

            // Plane buffers sized from the frame header → fallible by
            // default (#63).
            let oom = |_| at!(DecodeError::MemoryLimitExceeded);
            let mut y = super::alloc_util::alloc_with_capacity(alloc_pref, true, (w * h) as usize)
                .map_err(oom)?;
            for row in 0..h as usize {
                if row % 64 == 0 {
                    if let Some(stop) = stop {
                        stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                    if let Some(pulse) = pulse {
                        pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                }
                y.extend_from_slice(
                    &frame.ybuf[row * buffer_width..row * buffer_width + w as usize],
                );
            }

            let mut u =
                super::alloc_util::alloc_with_capacity(alloc_pref, true, (uv_w * uv_h) as usize)
                    .map_err(oom)?;
            let mut v =
                super::alloc_util::alloc_with_capacity(alloc_pref, true, (uv_w * uv_h) as usize)
                    .map_err(oom)?;
            for row in 0..uv_h as usize {
                if row % 64 == 0 {
                    if let Some(stop) = stop {
                        stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                    if let Some(pulse) = pulse {
                        pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
                    }
                }
                u.extend_from_slice(&frame.ubuf[row * chroma_bw..row * chroma_bw + uv_w as usize]);
                v.extend_from_slice(&frame.vbuf[row * chroma_bw..row * chroma_bw + uv_w as usize]);
            }

            return Ok(YuvPlanes {
                y,
                u,
                v,
                y_width: w,
                y_height: h,
                uv_width: uv_w,
                uv_height: uv_h,
            });
        }
    }

    // Lossless images: budget RGB + padded YUV planes together before decoding.
    let mb_w_est = (expected_w as usize).div_ceil(16);
    let mb_h_est = (expected_h as usize).div_ceil(16);
    let rgb_est = (expected_w as usize)
        .saturating_mul(expected_h as usize)
        .saturating_mul(3);
    let yuv_est = (mb_w_est * 16)
        .saturating_mul(mb_h_est * 16)
        .saturating_add(
            (mb_w_est * 8)
                .saturating_mul(mb_h_est * 8)
                .saturating_mul(2),
        );
    config
        .limits
        .check_memory(rgb_est.saturating_add(yuv_est))?;

    // Lossless images: decode to RGB, then convert with the
    // encoder's libwebp-exact RGB->YUV import. libwebp does the same since
    // its fix for bug 432241412 ("Have lossless use ImportYUVAFromRGB",
    // after 1.6.0): exact Y, YUV_FIX+2 gamma chroma, alpha ignored (no
    // alpha-weighted chroma). Byte-exact with libwebp main on 897 lossless
    // files, alpha included; 1.6.0 used an older conversion.
    let mut req = DecodeRequest::new(config, data);
    if let Some(s) = stop {
        req = req.stop(s);
    }
    if let Some(p) = pulse {
        req = req.pulse(p);
    }
    let (rgb, w, h) = req.decode_format(OutputFormat::Rgb)?;
    let (mut y_bytes, mut u_bytes, mut v_bytes) = super::yuv::convert_image_yuv_fast_with_controls(
        &rgb,
        crate::encoder::PixelLayout::Rgb8,
        w as u16,
        h as u16,
        w as usize,
        super::yuv::ChromaPrec::LibwebpExact,
        stop,
        pulse,
    )?;
    drop(rgb);

    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let mb_width = (w as usize).div_ceil(16);

    let luma_width = 16 * mb_width;
    let chroma_width = 8 * mb_width;

    if luma_width == w as usize {
        y_bytes.truncate((w as usize) * (h as usize));
        u_bytes.truncate((uv_w as usize) * (uv_h as usize));
        v_bytes.truncate((uv_w as usize) * (uv_h as usize));
        return Ok(YuvPlanes {
            y: y_bytes,
            u: u_bytes,
            v: v_bytes,
            y_width: w,
            y_height: h,
            uv_width: uv_w,
            uv_height: uv_h,
        });
    }

    // Check padded + tight planes together before allocating tight output buffers.
    let padded_live = y_bytes
        .len()
        .saturating_add(u_bytes.len())
        .saturating_add(v_bytes.len());
    let tight_out = ((w as usize).saturating_mul(h as usize)).saturating_add(
        (uv_w as usize)
            .saturating_mul(uv_h as usize)
            .saturating_mul(2),
    );
    config
        .limits
        .check_memory(padded_live.saturating_add(tight_out))?;

    // Tight plane buffers sized from the decoded dimensions → fallible by
    // default, same policy as the lossy branch above (#63).
    let oom = |_| at!(DecodeError::MemoryLimitExceeded);
    let mut y =
        super::alloc_util::alloc_with_capacity(alloc_pref, true, (w * h) as usize).map_err(oom)?;
    for row in 0..h as usize {
        if row % 64 == 0 {
            if let Some(stop) = stop {
                stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
            }
            if let Some(pulse) = pulse {
                pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
            }
        }
        y.extend_from_slice(&y_bytes[row * luma_width..row * luma_width + w as usize]);
    }

    let mut u = super::alloc_util::alloc_with_capacity(alloc_pref, true, (uv_w * uv_h) as usize)
        .map_err(oom)?;
    let mut v = super::alloc_util::alloc_with_capacity(alloc_pref, true, (uv_w * uv_h) as usize)
        .map_err(oom)?;
    for row in 0..uv_h as usize {
        if row % 64 == 0 {
            if let Some(stop) = stop {
                stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
            }
            if let Some(pulse) = pulse {
                pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
            }
        }
        u.extend_from_slice(&u_bytes[row * chroma_width..row * chroma_width + uv_w as usize]);
        v.extend_from_slice(&v_bytes[row * chroma_width..row * chroma_width + uv_w as usize]);
    }

    Ok(YuvPlanes {
        y,
        u,
        v,
        y_width: w,
        y_height: h,
        uv_width: uv_w,
        uv_height: uv_h,
    })
}

/// Premultiply 4-byte pixels in place exactly as libwebp's
/// `WebPApplyAlphaMultiply` does: `C' = floor(C * A / 255)`, computed as
/// `(C * A * 32897) >> 23` (bit-identical for all 8-bit `C`, `A`). Opaque
/// pixels are left untouched. `alpha` is the alpha byte's index (0 or 3).
pub(crate) fn premultiply_libwebp(pixels: &mut [u8], alpha: usize) {
    for px in pixels.as_chunks_mut::<4>().0 {
        let a = u32::from(px[alpha]);
        if a != 255 {
            let m = a * 32897;
            for (i, c) in px.iter_mut().enumerate() {
                if i != alpha {
                    *c = ((u32::from(*c) * m) >> 23) as u8;
                }
            }
        }
    }
}

/// Premultiply active `width` 4-byte pixels per row in a strided buffer without
/// touching padding bytes, polling cancellation tokens per row.
fn premultiply_libwebp_strided(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    stride_bytes: usize,
    alpha: usize,
    stop: Option<&dyn enough::Stop>,
    pulse: Option<&dyn how_far::Pulse>,
) -> DecodeResult<()> {
    let row_bytes = width * 4;
    for y in 0..height {
        if let Some(stop) = stop {
            stop.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
        }
        if let Some(pulse) = pulse {
            pulse.check().map_err(|r| at!(DecodeError::Cancelled(r)))?;
        }
        premultiply_libwebp(&mut pixels[y * stride_bytes..][..row_bytes], alpha);
    }
    Ok(())
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8)
/// with [`AlphaMode::Premultiplied`](zenpixels::AlphaMode::Premultiplied).
///
/// Each color channel is multiplied by its alpha and rounded down,
/// `C' = floor(C * A / 255)` — byte-identical to libwebp's `MODE_rgbA`.
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
#[track_caller]
pub fn decode_rgba_premultiplied(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_rgba_premultiplied()
}

/// Decode WebP data to a [`zenpixels::PixelBuf`] in [`SampleLayout::BGRA8`](zenpixels::SampleLayout::BGRA8)
/// with [`AlphaMode::Premultiplied`](zenpixels::AlphaMode::Premultiplied).
///
/// `C' = floor(C * A / 255)`, byte-identical to libwebp's `MODE_bgrA`.
/// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB otherwise.
#[track_caller]
pub fn decode_bgra_premultiplied(data: &[u8]) -> DecodeResult<zenpixels::PixelBuf> {
    DecodeRequest::new(&DecodeConfig::default(), data).decode_bgra_premultiplied()
}

#[cfg(test)]
mod tests {
    use super::*;
    const RGB_BPP: usize = 3;

    #[test]
    fn add_with_overflow_size() {
        let bytes = vec![
            0x52, 0x49, 0x46, 0x46, 0xaf, 0x37, 0x80, 0x47, 0x57, 0x45, 0x42, 0x50, 0x6c, 0x64,
            0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xfb, 0x7e, 0x73, 0x00, 0x06, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65,
            0x40, 0xfb, 0xff, 0xff, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65, 0x65,
            0x00, 0x00, 0x00, 0x00, 0x62, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x49,
            0x49, 0x54, 0x55, 0x50, 0x4c, 0x54, 0x59, 0x50, 0x45, 0x33, 0x37, 0x44, 0x4d, 0x46,
        ];

        let _ = WebPDecoder::new(&bytes);
    }

    #[test]
    fn decode_2x2_single_color_image() {
        // Image data created from imagemagick and output of xxd:
        // $ convert -size 2x2 xc:#f00 red.webp
        // $ xxd -g 1 red.webp | head

        const NUM_PIXELS: usize = 2 * 2 * RGB_BPP;
        // 2x2 red pixel image
        let bytes = [
            0x52, 0x49, 0x46, 0x46, 0x3c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x20, 0x30, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x02, 0x00,
            0x02, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02, 0x74, 0xba, 0x01, 0xf8, 0x00, 0x03,
            0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20, 0xb9, 0x61, 0x75, 0xc8, 0xd7, 0xff,
            0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2, 0x00, 0x00, 0x00,
        ];

        let mut data = [0; NUM_PIXELS];
        let mut decoder = WebPDecoder::new(&bytes).unwrap();
        decoder.read_image(&mut data).unwrap();

        // All pixels should be the same (or very close) for a solid-color image.
        // The `yuv` crate's bilinear chroma upsampling uses slightly different
        // rounding than our hand-written upsample, so allow +-1 tolerance.
        let first_pixel = &data[..RGB_BPP];
        for (i, ch) in data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                let diff = (ch[c] as i16 - first_pixel[c] as i16).unsigned_abs();
                assert!(
                    diff <= 1,
                    "pixel {i} channel {c}: got {} expected {} (diff {diff})",
                    ch[c],
                    first_pixel[c]
                );
            }
        }
    }

    #[test]
    fn decode_3x3_single_color_image() {
        // Test that any odd pixel "tail" is decoded properly

        const NUM_PIXELS: usize = 3 * 3 * RGB_BPP;
        // 3x3 red pixel image
        let bytes = [
            0x52, 0x49, 0x46, 0x46, 0x3c, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x20, 0x30, 0x00, 0x00, 0x00, 0xd0, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x03, 0x00,
            0x03, 0x00, 0x02, 0x00, 0x34, 0x25, 0xa0, 0x02, 0x74, 0xba, 0x01, 0xf8, 0x00, 0x03,
            0xb0, 0x00, 0xfe, 0xf0, 0xc4, 0x0b, 0xff, 0x20, 0xb9, 0x61, 0x75, 0xc8, 0xd7, 0xff,
            0x20, 0x3f, 0xe4, 0x07, 0xfc, 0x80, 0xff, 0xf8, 0xf2, 0x00, 0x00, 0x00,
        ];

        let mut data = [0; NUM_PIXELS];
        let mut decoder = WebPDecoder::new(&bytes).unwrap();
        decoder.read_image(&mut data).unwrap();

        // All pixels should be the same (or very close) for a solid-color image.
        // The `yuv` crate's bilinear chroma upsampling uses slightly different
        // rounding than our hand-written upsample, so allow +-1 tolerance.
        let first_pixel = &data[..RGB_BPP];
        for (i, ch) in data.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                let diff = (ch[c] as i16 - first_pixel[c] as i16).unsigned_abs();
                assert!(
                    diff <= 1,
                    "pixel {i} channel {c}: got {} expected {} (diff {diff})",
                    ch[c],
                    first_pixel[c]
                );
            }
        }
    }
}

#[cfg(test)]
mod decode_category_tests {
    use super::DecodeError;
    use zencodec::errors::{
        CategorizedError, ErrorCategory as C, ImageError as IE, InvalidKind as IK, LimitKind as L,
        RequestError as RE, ResourceError as ReE, UnsupportedImageKind as UIK,
        UnsupportedOperation as UO,
    };

    #[test]
    fn decode_error_category_mapping() {
        assert_eq!(DecodeError::HuffmanError.codec_name(), Some("zenwebp"));

        // Malformed bitstream content.
        assert_eq!(
            DecodeError::RiffSignatureInvalid([0; 4]).category(),
            C::Image(IE::Malformed)
        );
        assert_eq!(
            DecodeError::HuffmanError.category(),
            C::Image(IE::Malformed)
        );
        assert_eq!(
            DecodeError::BitStreamError.category(),
            C::Image(IE::Malformed)
        );
        assert_eq!(
            DecodeError::InvalidChunkSize.category(),
            C::Image(IE::Malformed)
        );
        assert_eq!(
            DecodeError::ChromaPredictionModeInvalid(9).category(),
            C::Image(IE::Malformed)
        );

        // Truncated / end-of-input.
        assert_eq!(
            DecodeError::NotEnoughInitData.category(),
            C::Image(IE::UnexpectedEof)
        );
        // NoMoreFrames is a normal end-of-animation control signal, NOT
        // truncated/incomplete input — it must not read as Image(_) (see the
        // reasoning at the category() match arm).
        assert_eq!(
            DecodeError::NoMoreFrames.category(),
            C::Request(RE::Invalid(IK::State))
        );

        // Unimplemented feature / caller params.
        assert_eq!(
            DecodeError::UnsupportedFeature("x".into()).category(),
            C::Image(IE::Unsupported(UIK::Feature))
        );
        assert_eq!(
            DecodeError::InvalidParameter("x".into()).category(),
            C::Request(RE::Invalid(IK::Parameters))
        );

        // Resource limits.
        assert_eq!(
            DecodeError::ImageTooLarge.category(),
            C::Resource(ReE::Limits(L::Pixels))
        );
        assert_eq!(
            DecodeError::MemoryLimitExceeded.category(),
            C::Resource(ReE::Limits(L::Memory))
        );

        // Cancellation delegates to StopReason (cancel vs timeout preserved).
        assert_eq!(
            DecodeError::Cancelled(enough::StopReason::Cancelled).category(),
            C::Stopped(enough::StopReason::Cancelled)
        );
        assert_eq!(
            DecodeError::Cancelled(enough::StopReason::TimedOut).category(),
            C::Stopped(enough::StopReason::TimedOut)
        );

        // Unsupported operation delegates to the zencodec cause type.
        assert_eq!(
            DecodeError::UnsupportedOperation(UO::AnimationDecode).category(),
            C::Request(RE::Unsupported(UO::AnimationDecode))
        );

        // The At<E> blanket impl forwards both category and codec name.
        let traced = whereat::at!(DecodeError::HuffmanError);
        assert_eq!(traced.category(), C::Image(IE::Malformed));
        assert_eq!(traced.codec_name(), Some("zenwebp"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn decode_io_error_is_io() {
        assert_eq!(
            DecodeError::IoError(std::io::Error::other("boom")).category(),
            C::Io(zencodec::errors::CodecIoKind::opaque())
        );
    }
}

#[cfg(test)]
mod yuv420_config_tests {
    use super::*;
    use crate::decoder::alloc_util::AllocPreference;
    use crate::decoder::limits::Limits;
    use crate::{EncodeRequest, EncoderConfig, PixelLayout};

    fn lossy_32x32() -> Vec<u8> {
        let mut rgb = vec![0u8; 32 * 32 * 3];
        for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            px[0] = (i % 32 * 8) as u8;
            px[1] = (i / 32 * 8) as u8;
            px[2] = 128;
        }
        EncodeRequest::new(
            &EncoderConfig::new_lossy().with_quality(80.0),
            &rgb,
            PixelLayout::Rgb8,
            32,
            32,
        )
        .encode()
        .unwrap()
    }

    /// `DecodeRequest::decode_yuv420` used to call the config-less free
    /// function, discarding the request's limits entirely (#78-B): a
    /// dimension cap must reject the image on this path like on every
    /// other. Watched to FAIL with the free-function call restored.
    #[test]
    fn decode_yuv420_honors_request_limits() {
        let webp = lossy_32x32();
        let ok = DecodeRequest::new(&DecodeConfig::default(), &webp)
            .decode_yuv420()
            .expect("32x32 decodes under default limits");
        assert_eq!((ok.y_width, ok.y_height), (32, 32));
        assert_eq!(ok.y.len(), 32 * 32);

        let tight = DecodeConfig::default().limits(Limits::default().max_dimensions(8, 8));
        assert!(
            DecodeRequest::new(&tight, &webp).decode_yuv420().is_err(),
            "max_dimensions(8, 8) must reject a 32x32 image on the YUV path"
        );
    }

    /// The plane buffers now go through `alloc_util` (#63): every
    /// allocation policy must yield identical planes.
    #[test]
    fn decode_yuv420_planes_identical_across_alloc_policies() {
        let webp = lossy_32x32();
        let planes = |pref: AllocPreference| {
            let cfg = DecodeConfig::default().limits(Limits::default().with_alloc_pref(pref));
            let p = DecodeRequest::new(&cfg, &webp).decode_yuv420().unwrap();
            (p.y, p.u, p.v)
        };
        let base = planes(AllocPreference::CodecDefault);
        assert_eq!(base, planes(AllocPreference::Fallible));
        assert_eq!(base, planes(AllocPreference::Infallible));
    }
}

#[cfg(test)]
mod byte_stride_and_format_tests {
    use super::*;
    use crate::mux::{AnimationConfig, AnimationEncoder};
    use crate::{EncodeRequest, EncoderConfig, PixelLayout};

    const W: u32 = 19;
    const H: u32 = 13;

    fn sample_rgb() -> Vec<u8> {
        let mut out = vec![0u8; (W * H * 3) as usize];
        for y in 0..H {
            for x in 0..W {
                let i = ((y * W + x) * 3) as usize;
                out[i] = ((x * 13 + y * 7) & 0xff) as u8;
                out[i + 1] = ((x * 5 + y * 19 + 40) & 0xff) as u8;
                out[i + 2] = ((x * 23 + y * 3 + 90) & 0xff) as u8;
            }
        }
        out
    }

    fn sample_rgba() -> Vec<u8> {
        let mut out = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let i = ((y * W + x) * 4) as usize;
                out[i] = ((x * 13 + y * 7) & 0xff) as u8;
                out[i + 1] = ((x * 5 + y * 19 + 40) & 0xff) as u8;
                out[i + 2] = ((x * 23 + y * 3 + 90) & 0xff) as u8;
                out[i + 3] = ((x * 11 + y * 17 + 15) & 0xff) as u8;
            }
        }
        out
    }

    fn fixtures() -> Vec<(&'static str, Vec<u8>)> {
        let rgb = sample_rgb();
        let rgba = sample_rgba();
        let vp8 = EncodeRequest::new(
            &EncoderConfig::new_lossy().with_quality(75.0),
            &rgb,
            PixelLayout::Rgb8,
            W,
            H,
        )
        .encode()
        .unwrap();
        let vp8_alpha = EncodeRequest::new(
            &EncoderConfig::new_lossy().with_quality(75.0),
            &rgba,
            PixelLayout::Rgba8,
            W,
            H,
        )
        .encode()
        .unwrap();
        let vp8l = EncodeRequest::new(
            &EncoderConfig::new_lossless(),
            &rgba,
            PixelLayout::Rgba8,
            W,
            H,
        )
        .encode()
        .unwrap();

        let frame_cfg = EncoderConfig::new_lossy().with_quality(75.0);
        let mut anim_rgb = AnimationEncoder::new(W, H, AnimationConfig::default()).unwrap();
        anim_rgb
            .add_frame(&rgb, PixelLayout::Rgb8, 0, &frame_cfg)
            .unwrap();
        anim_rgb
            .add_frame(&rgb, PixelLayout::Rgb8, 100, &frame_cfg)
            .unwrap();
        let anim_opaque = anim_rgb.finalize(100).unwrap();

        let mut anim_rgba = AnimationEncoder::new(W, H, AnimationConfig::default()).unwrap();
        anim_rgba
            .add_frame(&rgba, PixelLayout::Rgba8, 0, &frame_cfg)
            .unwrap();
        anim_rgba
            .add_frame(&rgba, PixelLayout::Rgba8, 100, &frame_cfg)
            .unwrap();
        let anim_alpha = anim_rgba.finalize(100).unwrap();

        vec![
            ("vp8", vp8),
            ("vp8+alph", vp8_alpha),
            ("vp8l", vp8l),
            ("anim_rgb", anim_opaque),
            ("anim_rgba", anim_alpha),
        ]
    }

    #[test]
    fn decode_format_and_odd_byte_strides_match_oneshot() {
        let formats = [
            OutputFormat::Rgb,
            OutputFormat::Rgba,
            OutputFormat::Bgr,
            OutputFormat::Bgra,
            OutputFormat::Argb,
        ];
        let cfg = DecodeConfig::default();

        for (label, webp) in fixtures() {
            for fmt in formats {
                let (expected, ew, eh) = match fmt {
                    OutputFormat::Rgb => crate::oneshot::decode_rgb(&webp).unwrap(),
                    OutputFormat::Rgba => crate::oneshot::decode_rgba(&webp).unwrap(),
                    OutputFormat::Bgr => crate::oneshot::decode_bgr(&webp).unwrap(),
                    OutputFormat::Bgra => crate::oneshot::decode_bgra(&webp).unwrap(),
                    OutputFormat::Argb => crate::oneshot::decode_argb(&webp).unwrap(),
                };
                assert_eq!((ew, eh), (W, H), "{label} {fmt:?}");

                // Packed decode_format must match oneshot bit-for-bit.
                let (got, gw, gh) = DecodeRequest::new(&cfg, &webp).decode_format(fmt).unwrap();
                assert_eq!((gw, gh), (W, H), "{label} {fmt:?}");
                assert_eq!(got, expected, "decode_format mismatch on {label} {fmt:?}");

                let bpp = fmt.bpp();
                let row_bytes = W as usize * bpp;

                // Non-pixel-aligned byte strides (e.g. +1, +3, +5 bytes).
                for extra in [0usize, 1, 3, 5] {
                    let stride = row_bytes + extra;

                    // 1. Exact unpadded last-row length: (H - 1) * stride + row_bytes
                    let min_len = (H as usize - 1) * stride + row_bytes;
                    let mut tight_buf = vec![0xA5u8; min_len];
                    let (dw, dh) = DecodeRequest::new(&cfg, &webp)
                        .decode_into_bytes(&mut tight_buf, stride, fmt)
                        .unwrap();
                    assert_eq!((dw, dh), (W, H));
                    for y in 0..H as usize {
                        let start = y * stride;
                        assert_eq!(
                            &tight_buf[start..start + row_bytes],
                            &expected[y * row_bytes..(y + 1) * row_bytes],
                            "tight row {y} mismatch on {label} {fmt:?} extra={extra}"
                        );
                        if y + 1 < H as usize {
                            assert!(
                                tight_buf[start + row_bytes..start + stride]
                                    .iter()
                                    .all(|&b| b == 0xA5),
                                "inter-row sentinel clobbered at row {y} on {label} {fmt:?}"
                            );
                        }
                    }

                    // 2. Full padded buffer with trailing bytes after the last row.
                    let mut padded_buf = vec![0xA5u8; H as usize * stride + 7];
                    DecodeRequest::new(&cfg, &webp)
                        .decode_into_bytes(&mut padded_buf, stride, fmt)
                        .unwrap();
                    for y in 0..H as usize {
                        let start = y * stride;
                        assert_eq!(
                            &padded_buf[start..start + row_bytes],
                            &expected[y * row_bytes..(y + 1) * row_bytes],
                            "padded row {y} mismatch on {label} {fmt:?} extra={extra}"
                        );
                        assert!(
                            padded_buf[start + row_bytes..start + stride]
                                .iter()
                                .all(|&b| b == 0xA5),
                            "padding sentinel clobbered at row {y} on {label} {fmt:?}"
                        );
                    }
                    assert!(
                        padded_buf[H as usize * stride..].iter().all(|&b| b == 0xA5),
                        "trailing sentinel clobbered on {label} {fmt:?}"
                    );
                }

                // Error bounds: stride too small, or 1 byte short of unpadded last-row min.
                let mut ok_buf = vec![0u8; (H as usize) * (row_bytes + 5)];
                assert!(
                    DecodeRequest::new(&cfg, &webp)
                        .decode_into_bytes(&mut ok_buf, row_bytes - 1, fmt)
                        .is_err(),
                    "stride < row_bytes must fail on {label} {fmt:?}"
                );
                let short_len = (H as usize - 1) * (row_bytes + 3) + row_bytes - 1;
                let mut short_buf = vec![0u8; short_len];
                assert!(
                    DecodeRequest::new(&cfg, &webp)
                        .decode_into_bytes(&mut short_buf, row_bytes + 3, fmt)
                        .is_err(),
                    "buffer 1 byte too short must fail on {label} {fmt:?}"
                );
            }
        }
    }

    #[test]
    fn decode_into_bytes_simple_upsampling_unpadded_last_row() {
        let rgb = sample_rgb();
        let vp8 = EncodeRequest::new(
            &EncoderConfig::new_lossy().with_quality(75.0),
            &rgb,
            PixelLayout::Rgb8,
            W,
            H,
        )
        .encode()
        .unwrap();
        let cfg = DecodeConfig::default().upsampling(UpsamplingMethod::Simple);
        for fmt in [
            OutputFormat::Rgb,
            OutputFormat::Rgba,
            OutputFormat::Bgr,
            OutputFormat::Bgra,
            OutputFormat::Argb,
        ] {
            let (expected, _, _) = DecodeRequest::new(&cfg, &vp8).decode_format(fmt).unwrap();
            let row_bytes = W as usize * fmt.bpp();
            let stride = row_bytes + 1;
            let mut out = vec![0xA5u8; (H as usize - 1) * stride + row_bytes];
            DecodeRequest::new(&cfg, &vp8)
                .decode_into_bytes(&mut out, stride, fmt)
                .unwrap();
            for y in 0..H as usize {
                assert_eq!(
                    &out[y * stride..y * stride + row_bytes],
                    &expected[y * row_bytes..(y + 1) * row_bytes],
                    "simple upsampling row {y} mismatch for {fmt:?}"
                );
            }
        }
    }
}
