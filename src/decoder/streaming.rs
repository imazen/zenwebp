//! Streaming WebP decoder for incremental data delivery.
//!
//! Buffers incoming data and reports when enough is available to extract
//! image information or perform a full decode. Useful for network streams
//! and memory-constrained environments where data arrives in chunks.
//!
//! # Example
//!
//! ```rust,no_run
//! use zenwebp::decoder::{StreamingDecoder, StreamStatus};
//!
//! let mut decoder = StreamingDecoder::new();
//!
//! // Feed data as it arrives
//! let network_chunks: Vec<Vec<u8>> = vec![]; // your data chunks
//! for chunk in &network_chunks {
//!     match decoder.append(chunk)? {
//!         StreamStatus::NeedMoreData => continue,
//!         StreamStatus::HeaderReady => {
//!             let info = decoder.info()?;
//!             println!("{}x{}", info.width, info.height);
//!         }
//!         StreamStatus::Complete => break,
//!         _ => {}
//!     }
//! }
//!
//! let pixels = decoder.finish_rgba()?;
//! # Ok::<(), whereat::At<zenwebp::DecodeError>>(())
//! ```

use alloc::vec::Vec;

#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use super::api::{DecodeConfig, DecodeError, DecodeResult, ImageInfo, WebPDecoder};

/// Smallest buffer worth handing to `WebPDecoder::new`: RIFF header (12) +
/// chunk header (8) + the VP8/VP8L/VP8X header bytes.
const HEADER_MIN_BYTES: usize = 30;

/// Status returned from [`StreamingDecoder::append`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamStatus {
    /// More data is needed before any useful work can be done.
    NeedMoreData,
    /// Enough data has been received to parse image headers.
    /// Call [`StreamingDecoder::info`] to inspect dimensions and format.
    HeaderReady,
    /// The declared RIFF size has been fully received.
    /// Call a `finish_*` method to decode.
    Complete,
}

/// Incremental WebP decoder that buffers data from a stream.
///
/// Data is appended via [`append`](Self::append). Once the full RIFF payload
/// has arrived ([`StreamStatus::Complete`]), call [`finish_rgba`](Self::finish_rgba)
/// or another finish method to decode the image.
pub struct StreamingDecoder {
    buf: Vec<u8>,
    riff_size: Option<u32>,
    header_parsed: bool,
    /// Buffered length at which the next header parse is attempted. Doubles
    /// after each failed attempt so a stream delivered in tiny pieces costs
    /// O(n) total parsing instead of O(n²) (#78); a completed stream is
    /// always parsed regardless.
    next_header_attempt: usize,
    config: DecodeConfig,
}

impl StreamingDecoder {
    /// Create a new streaming decoder with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            riff_size: None,
            header_parsed: false,
            next_header_attempt: HEADER_MIN_BYTES,
            config: DecodeConfig::default(),
        }
    }

    /// Create a new streaming decoder with custom configuration.
    #[must_use]
    pub fn with_config(config: DecodeConfig) -> Self {
        Self {
            buf: Vec::new(),
            riff_size: None,
            header_parsed: false,
            next_header_attempt: HEADER_MIN_BYTES,
            config,
        }
    }

    /// Append data to the internal buffer and check progress.
    ///
    /// Returns the current status after incorporating the new data.
    pub fn append(&mut self, data: &[u8]) -> Result<StreamStatus, whereat::At<DecodeError>> {
        // `Limits::max_file_size` bounds the buffered stream too; without
        // this the buffer grew without limit (#78).
        self.config
            .limits
            .check_file_size((self.buf.len() as u64).saturating_add(data.len() as u64))
            .at()?;
        self.buf.extend_from_slice(data);

        // Try to parse RIFF header (12 bytes minimum)
        if self.riff_size.is_none() && self.buf.len() >= 12 {
            if &self.buf[0..4] != b"RIFF" {
                return Err(at!(DecodeError::RiffSignatureInvalid(
                    self.buf[0..4].try_into().unwrap(),
                )));
            }
            let size = u32::from_le_bytes(self.buf[4..8].try_into().unwrap());
            if &self.buf[8..12] != b"WEBP" {
                return Err(at!(DecodeError::WebpSignatureInvalid(
                    self.buf[8..12].try_into().unwrap(),
                )));
            }
            self.riff_size = Some(size);
        }

        // Check if all data has arrived. Compute in u64: `riff_size as usize
        // + 8` wraps on a 32-bit target for a file declaring a near-u32::MAX
        // RIFF size, which would report Complete after a handful of bytes and
        // hand `finish_*` truncated garbage (same class as the #74 container
        // spin — narrow only after the arithmetic).
        let complete = self.riff_size.is_some_and(|riff_size| {
            let total = u64::from(riff_size) + 8; // RIFF header is 8 bytes before payload
            self.buf.len() as u64 >= total
        });

        // Check if we have enough for headers (RIFF + first chunk header).
        // `WebPDecoder::new` walks every chunk in the buffer, so retrying it
        // on every append is quadratic in the number of pieces; retry only
        // once the buffer has doubled since the last failure (or the stream
        // is complete, so `info()` is available whenever `Complete` is).
        if !self.header_parsed && (complete || self.buf.len() >= self.next_header_attempt) {
            // Try parsing — if it succeeds, headers are ready
            if WebPDecoder::new(&self.buf).is_ok() {
                self.header_parsed = true;
            } else {
                self.next_header_attempt = self.buf.len().saturating_mul(2).max(HEADER_MIN_BYTES);
            }
        }

        if complete {
            return Ok(StreamStatus::Complete);
        }

        if self.header_parsed {
            Ok(StreamStatus::HeaderReady)
        } else {
            Ok(StreamStatus::NeedMoreData)
        }
    }

    /// Get image information, available after [`StreamStatus::HeaderReady`].
    pub fn info(&self) -> DecodeResult<ImageInfo> {
        if !self.header_parsed {
            return Err(whereat::at!(DecodeError::InvalidParameter(
                alloc::string::String::from("headers not yet available"),
            )));
        }
        ImageInfo::from_webp(&self.buf)
    }

    /// Returns the number of bytes buffered so far.
    #[must_use]
    pub fn bytes_buffered(&self) -> usize {
        self.buf.len()
    }

    /// Returns the total expected size in bytes, if the RIFF header has been
    /// parsed. Returns `None` when the declared size does not fit in `usize`
    /// (only possible on 32-bit targets, for a file that could never be
    /// buffered there anyway).
    #[must_use]
    pub fn total_size(&self) -> Option<usize> {
        self.riff_size
            .and_then(|s| usize::try_from(u64::from(s) + 8).ok())
    }

    /// Returns true if all data has been received.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        // u64 arithmetic: `size as usize + 8` wraps on 32-bit targets for a
        // near-u32::MAX declared size and would report completion after a
        // handful of bytes (see `append`).
        self.riff_size
            .is_some_and(|s| self.buf.len() as u64 >= u64::from(s) + 8)
    }

    /// Consume the decoder and decode to its native pixel format as a
    /// [`zenpixels::PixelBuf`].
    ///
    /// Returns `RGBA8` when the image has alpha or `RGB8` when opaque, tagged
    /// with the embedded ICC profile (`ICCP` chunk) when present or sRGB
    /// otherwise. Returns an error if data is incomplete.
    pub fn finish(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.ensure_complete().at()?;
        super::api::DecodeRequest::new(&self.config, &self.buf).decode()
    }

    /// Consume the decoder and decode to a [`zenpixels::PixelBuf`] in
    /// [`SampleLayout::RGBA8`](zenpixels::SampleLayout::RGBA8).
    ///
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB
    /// otherwise. Returns an error if data is incomplete.
    pub fn finish_rgba(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.ensure_complete().at()?;
        super::api::DecodeRequest::new(&self.config, &self.buf).decode_rgba()
    }

    /// Consume the decoder and decode to a [`zenpixels::PixelBuf`] in
    /// [`SampleLayout::RGB8`](zenpixels::SampleLayout::RGB8).
    ///
    /// Attaches the embedded ICC profile (`ICCP` chunk) when present or sRGB
    /// otherwise. Returns an error if data is incomplete.
    pub fn finish_rgb(self) -> DecodeResult<zenpixels::PixelBuf> {
        self.ensure_complete().at()?;
        super::api::DecodeRequest::new(&self.config, &self.buf).decode_rgb()
    }

    /// Consume the decoder and decode directly into a caller-owned
    /// [`zenpixels::PixelViewMut`].
    ///
    /// Returns the decoded image's authoritative
    /// [`DecodedInfo`](super::DecodedInfo) (format, color origin, and pending
    /// EXIF orientation), or an error if data is incomplete.
    pub fn finish_into(
        self,
        output: &mut zenpixels::PixelViewMut<'_>,
    ) -> DecodeResult<super::DecodedInfo> {
        self.ensure_complete().at()?;
        super::api::DecodeRequest::new(&self.config, &self.buf).decode_into(output)
    }

    /// Take ownership of the buffered data without decoding.
    ///
    /// Useful if you want to decode later or pass to another decoder.
    #[must_use]
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    fn ensure_complete(&self) -> Result<(), whereat::At<DecodeError>> {
        if !self.is_complete() {
            return Err(at!(DecodeError::InvalidParameter(
                alloc::string::String::from("data incomplete"),
            )));
        }
        Ok(())
    }
}

impl Default for StreamingDecoder {
    fn default() -> Self {
        Self::new()
    }
}
