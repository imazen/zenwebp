//! WebP encoder detection and quality estimation.
//!
//! Identifies whether a WebP file is lossy or lossless, estimates the quality
//! level for lossy files, and provides re-encoding recommendations — all from
//! header-only parsing without pixel decoding.
//!
//! # Example
//!
//! ```rust,ignore
//! use zenwebp::detect::{probe, BitstreamType};
//!
//! let webp_data = std::fs::read("photo.webp").unwrap();
//! let info = probe(&webp_data).unwrap();
//!
//! match info.bitstream {
//!     BitstreamType::Lossy { quality_estimate, quantizer_index } => {
//!         println!("Lossy WebP, estimated quality: {:.0}", quality_estimate);
//!         println!("VP8 base quantizer: {}", quantizer_index);
//!     }
//!     BitstreamType::Lossless => {
//!         println!("Lossless WebP — no quality to detect");
//!     }
//! }
//!
//! if let Some(q) = info.recommended_quality() {
//!     println!("Re-encode at quality {:.0} to match", q);
//! }
//! ```

use alloc::vec::Vec;

/// Result of probing a WebP file.
#[derive(Debug, Clone)]
pub struct WebPProbe {
    /// Image dimensions.
    pub width: u32,
    /// Image height.
    pub height: u32,
    /// Whether the image has an alpha channel.
    pub has_alpha: bool,
    /// Whether the image is animated.
    pub has_animation: bool,
    /// Number of frames (1 for static images).
    pub frame_count: u32,
    /// Bitstream type with quality details.
    pub bitstream: BitstreamType,
    /// ICC color profile, if present.
    pub icc_profile: Option<Vec<u8>>,
}

/// Bitstream format with quality estimation details.
#[derive(Debug, Clone)]
pub enum BitstreamType {
    /// Lossy VP8 compression with quality estimation.
    Lossy {
        /// Estimated quality (0-100) that produced this file.
        ///
        /// Reversed from the VP8 base quantizer using libwebp's quality mapping.
        /// Exact when the file was produced with libwebp/zenwebp; approximate
        /// for other encoders.
        quality_estimate: f32,
        /// VP8 base quantizer index (0-127).
        ///
        /// Lower = higher quality. 0 = best quality, 127 = worst.
        quantizer_index: u8,
        /// Whether segments with per-segment quantizer overrides are used.
        has_segment_quant: bool,
        /// Filter level (0-63). Higher = more deblocking.
        filter_level: u8,
        /// Sharpness level (0-7).
        sharpness_level: u8,
    },
    /// Lossless VP8L compression — no quality level to detect.
    Lossless,
}

/// Errors that can occur during WebP probing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProbeError {
    /// Data is too short to be a WebP file.
    TooShort,
    /// Missing RIFF signature.
    NotWebP,
    /// VP8 bitstream header is truncated or malformed.
    Truncated,
    /// VP8 magic bytes not found.
    InvalidVP8Magic,
}

impl core::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooShort => write!(f, "data too short to be a WebP file"),
            Self::NotWebP => write!(f, "not a WebP file (missing RIFF/WEBP signature)"),
            Self::Truncated => write!(f, "truncated WebP bitstream header"),
            Self::InvalidVP8Magic => write!(f, "invalid VP8 magic bytes"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ProbeError {}

// Codec-agnostic error taxonomy (zencodec PR #103/#116, origin-first two-level
// reshape). Maps every `ProbeError` variant to exactly one coarse
// `ErrorCategory` so consumers can route on the category without naming this
// enum.
impl zencodec::errors::CategorizedError for ProbeError {
    fn codec_name(&self) -> Option<&'static str> {
        Some("zenwebp")
    }

    fn category(&self) -> zencodec::ErrorCategory {
        use zencodec::errors::{ErrorCategory as C, ImageError as IE, UnsupportedImageKind as UIK};
        match self {
            // Not enough bytes / truncated header — the input ended early.
            ProbeError::TooShort | ProbeError::Truncated => C::Image(IE::UnexpectedEof),
            // Missing RIFF/WEBP signature: this isn't a WebP file at all.
            ProbeError::NotWebP => C::Image(IE::Unsupported(UIK::Type)),
            // Container is WebP-shaped but the VP8 magic is wrong — corrupt.
            ProbeError::InvalidVP8Magic => C::Image(IE::Malformed),
        }
    }
}

/// Probe a WebP file from its raw bytes.
///
/// Reads only container and bitstream headers. No pixel decoding is performed.
/// For lossy files, extracts the VP8 base quantizer and reverse-maps it to an
/// estimated quality level.
pub fn probe(data: &[u8]) -> Result<WebPProbe, ProbeError> {
    use crate::container::{
        RiffChunkCursor, RiffHeaderError, parse_riff_header, parse_vp8x_header,
    };

    let hdr = match parse_riff_header(data) {
        Ok(h) => h,
        Err(RiffHeaderError::TooShort) => return Err(ProbeError::TooShort),
        Err(RiffHeaderError::InvalidRiff(_) | RiffHeaderError::InvalidWebp(_)) => {
            return Err(ProbeError::NotWebP);
        }
        Err(RiffHeaderError::TruncatedFirstChunkHeader) => return Err(ProbeError::Truncated),
    };

    match &hdr.first_fourcc {
        // Simple lossy format: the first chunk is the entire image.
        b"VP8 " => {
            let payload = hdr.first_payload_clamped(data);
            let ParsedBitstream::Lossy(info) = parse_vp8_header(payload)? else {
                unreachable!()
            };
            Ok(WebPProbe {
                width: info.width,
                height: info.height,
                has_alpha: false,
                has_animation: false,
                frame_count: 1,
                bitstream: BitstreamType::Lossy {
                    quality_estimate: quant_index_to_quality(info.yac_abs),
                    quantizer_index: info.yac_abs,
                    has_segment_quant: info.has_segment_quant,
                    filter_level: info.filter_level,
                    sharpness_level: info.sharpness_level,
                },
                icc_profile: None,
            })
        }
        // Simple lossless format: the first chunk is the entire image.
        b"VP8L" => {
            let payload = hdr.first_payload_clamped(data);
            let (width, height, has_alpha) = parse_vp8l_header(payload).unwrap_or((0, 0, false));
            Ok(WebPProbe {
                width,
                height,
                has_alpha,
                has_animation: false,
                frame_count: 1,
                bitstream: BitstreamType::Lossless,
                icc_profile: None,
            })
        }
        // Extended (VP8X) format: walk chunks bounded by `8 + riff_size` in a
        // single pass, keeping the first VP8X, first ICCP, and first bitstream.
        b"VP8X" => {
            let vp8x = parse_vp8x_header(hdr.first_payload_clamped(data));
            let mut canvas_width = vp8x.map_or(0, |h| h.canvas_width);
            let mut canvas_height = vp8x.map_or(0, |h| h.canvas_height);
            let mut has_alpha = vp8x.is_some_and(|h| h.has_alpha);
            let has_animation = vp8x.is_some_and(|h| h.is_animated);
            let mut anmf_count = 0u32;
            let mut seen_icc = false;
            let mut icc_profile = None;
            let mut bitstream_result = None;

            let mut cursor = RiffChunkCursor::new(data, hdr.second_chunk_pos, hdr.riff_end);
            while let Some(chunk) = cursor.next_chunk() {
                match &chunk.fourcc {
                    b"VP8 " if bitstream_result.is_none() => {
                        bitstream_result = Some(parse_vp8_header(chunk.payload_clamped(data))?);
                    }
                    b"VP8L" if bitstream_result.is_none() => {
                        if vp8x.is_none()
                            && let Some((w, h, alpha)) =
                                parse_vp8l_header(chunk.payload_clamped(data))
                        {
                            canvas_width = w;
                            canvas_height = h;
                            has_alpha = alpha;
                        }
                        bitstream_result = Some(ParsedBitstream::Lossless);
                    }
                    b"ANMF" if has_animation => {
                        anmf_count += 1;
                        let payload = chunk.payload_clamped(data);
                        if bitstream_result.is_none() && payload.len() >= 24 {
                            let sub = &payload[16..];
                            let sub_fourcc = &sub[0..4];
                            let sub_size =
                                u32::from_le_bytes([sub[4], sub[5], sub[6], sub[7]]) as usize;
                            let sub_end = 8usize.saturating_add(sub_size).min(sub.len());
                            let sub_payload = &sub[8..sub_end];
                            match sub_fourcc {
                                b"VP8 " => {
                                    bitstream_result = Some(parse_vp8_header(sub_payload)?);
                                }
                                b"VP8L" => {
                                    bitstream_result = Some(ParsedBitstream::Lossless);
                                }
                                _ => {}
                            }
                        }
                    }
                    b"ICCP" if !seen_icc => {
                        seen_icc = true;
                        let payload = chunk.payload_clamped(data);
                        if !payload.is_empty() {
                            icc_profile = Some(payload.to_vec());
                        }
                    }
                    _ => {}
                }
            }

            let parsed = bitstream_result.ok_or(ProbeError::Truncated)?;
            let bitstream = match parsed {
                ParsedBitstream::Lossy(info) => BitstreamType::Lossy {
                    quality_estimate: quant_index_to_quality(info.yac_abs),
                    quantizer_index: info.yac_abs,
                    has_segment_quant: info.has_segment_quant,
                    filter_level: info.filter_level,
                    sharpness_level: info.sharpness_level,
                },
                ParsedBitstream::Lossless => BitstreamType::Lossless,
            };

            Ok(WebPProbe {
                width: canvas_width,
                height: canvas_height,
                has_alpha,
                has_animation,
                frame_count: if has_animation { anmf_count } else { 1 },
                bitstream,
                icc_profile,
            })
        }
        _ => Err(ProbeError::Truncated),
    }
}

/// Parse `(width, height, has_alpha)` from a 5-byte VP8L header if valid.
fn parse_vp8l_header(payload: &[u8]) -> Option<(u32, u32, bool)> {
    if payload.len() < 5 || payload[0] != 0x2f {
        return None;
    }
    let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
    let w = (bits & 0x3FFF) + 1;
    let h = ((bits >> 14) & 0x3FFF) + 1;
    let has_alpha = ((bits >> 28) & 1) != 0;
    Some((w, h, has_alpha))
}

impl WebPProbe {
    /// Estimated source quality (0-100), or `None` for lossless.
    pub fn estimated_quality(&self) -> Option<f32> {
        match &self.bitstream {
            BitstreamType::Lossy {
                quality_estimate, ..
            } => Some(*quality_estimate),
            BitstreamType::Lossless => None,
        }
    }

    /// Recommended zenwebp quality for re-encoding that matches the source.
    ///
    /// Returns `None` for lossless files (use lossless re-encoding instead).
    /// For lossy files, returns a quality value that should produce similar
    /// perceptual quality without unnecessary size bloat.
    pub fn recommended_quality(&self) -> Option<f32> {
        match &self.bitstream {
            BitstreamType::Lossy {
                quality_estimate, ..
            } => {
                // Use the same quality — zenwebp uses the same mapping as libwebp
                Some(*quality_estimate)
            }
            BitstreamType::Lossless => None,
        }
    }

    /// Whether this file is lossless.
    pub fn is_lossless(&self) -> bool {
        matches!(self.bitstream, BitstreamType::Lossless)
    }
}

// ── Internal parsing ────────────────────────────────────────────────

/// Intermediate result from parsing a VP8 bitstream header.
enum ParsedBitstream {
    Lossy(Vp8HeaderInfo),
    Lossless,
}

struct Vp8HeaderInfo {
    width: u32,
    height: u32,
    yac_abs: u8,
    has_segment_quant: bool,
    filter_level: u8,
    sharpness_level: u8,
}

/// Parse a VP8 lossy bitstream header to extract the base quantizer.
///
/// This reads the uncompressed frame header (10 bytes) and then decodes
/// just enough of the boolean-coded header to reach the quantizer fields.
fn parse_vp8_header(data: &[u8]) -> Result<ParsedBitstream, ProbeError> {
    let (w, h, part_data) = parse_uncompressed_header(data)?;
    let mut reader = MiniBoolReader::new(part_data)?;

    // color_space (1 bit) + pixel_type (1 bit)
    reader.read_literal(1)?;
    reader.read_literal(1)?;

    let has_segment_quant = skip_segment_updates(&mut reader)?;

    let _filter_type = reader.read_flag()?;
    let filter_level = reader.read_literal(6)?;
    let sharpness_level = reader.read_literal(3)?;

    skip_loop_filter_adjustments(&mut reader)?;

    // Number of partitions (2 bits → 1 << value)
    reader.read_literal(2)?;

    // QUANTIZER INDICES — what we came for.
    let yac_abs = reader.read_literal(7)?;

    Ok(ParsedBitstream::Lossy(Vp8HeaderInfo {
        width: w as u32,
        height: h as u32,
        yac_abs,
        has_segment_quant,
        filter_level,
        sharpness_level,
    }))
}

/// Returns `(width_low14, height_low14, first_partition_slice)`. Validates the keyframe
/// marker bit and the VP8 start-code magic.
fn parse_uncompressed_header(data: &[u8]) -> Result<(u16, u16, &[u8]), ProbeError> {
    if data.len() < 10 {
        return Err(ProbeError::Truncated);
    }
    let tag = u32::from(data[0]) | (u32::from(data[1]) << 8) | (u32::from(data[2]) << 16);
    let keyframe = tag & 1 == 0;
    if !keyframe {
        // Non-keyframe — can't reliably extract quantizer
        return Err(ProbeError::Truncated);
    }
    let first_partition_size = (tag >> 5) as usize;

    if data[3..6] != [0x9d, 0x01, 0x2a] {
        return Err(ProbeError::InvalidVP8Magic);
    }

    let w = u16::from_le_bytes([data[6], data[7]]) & 0x3FFF;
    let h = u16::from_le_bytes([data[8], data[9]]) & 0x3FFF;

    let part_start = 10;
    let part_end = (part_start + first_partition_size).min(data.len());
    if part_end <= part_start {
        return Err(ProbeError::Truncated);
    }
    Ok((w, h, &data[part_start..part_end]))
}

/// Walk the segmentation block. Returns whether per-segment quantizer updates were declared.
/// We don't need the segment values themselves — only whether they exist.
fn skip_segment_updates(reader: &mut MiniBoolReader<'_>) -> Result<bool, ProbeError> {
    if !reader.read_flag()? {
        return Ok(false);
    }
    let update_map = reader.read_flag()?;
    let update_data = reader.read_flag()?;
    if update_data {
        let _absolute_delta = reader.read_flag()?;
        // 4 segments × (quantizer 7-bit signed, then loopfilter 6-bit signed)
        skip_optional_signed_array(reader, 4, 7)?;
        skip_optional_signed_array(reader, 4, 6)?;
    }
    if update_map {
        for _ in 0..3 {
            if reader.read_flag()? {
                reader.read_literal(8)?;
            }
        }
    }
    Ok(update_data)
}

/// Walk the loop-filter-adjustment block. We don't need any of the values; this just
/// advances `reader` to the partition-count field.
fn skip_loop_filter_adjustments(reader: &mut MiniBoolReader<'_>) -> Result<(), ProbeError> {
    if !reader.read_flag()? {
        return Ok(());
    }
    if !reader.read_flag()? {
        return Ok(());
    }
    // 4 ref_deltas + 4 mode_deltas, each 6-bit signed.
    skip_optional_signed_array(reader, 4, 6)?;
    skip_optional_signed_array(reader, 4, 6)?;
    Ok(())
}

/// Read `count` (present-flag, optional `n_bits` magnitude + 1 sign-bit) pairs and discard.
/// The VP8 stream uses this pattern for segment quantizers, loop-filter deltas, and
/// loop-filter adjustments.
fn skip_optional_signed_array(
    reader: &mut MiniBoolReader<'_>,
    count: usize,
    n_bits: u8,
) -> Result<(), ProbeError> {
    for _ in 0..count {
        if reader.read_flag()? {
            reader.read_literal(n_bits)?;
            reader.read_literal(1)?;
        }
    }
    Ok(())
}

/// Reverse the libwebp quality-to-quantizer mapping.
///
/// libwebp maps quality → compression → quant_index:
///   compression = cbrt(linear_c)  where linear_c = piecewise(quality/100)
///   quant_index = round(127 * (1 - compression))
///
/// We invert this to recover the approximate quality from a quant index.
fn quant_index_to_quality(qi: u8) -> f32 {
    if qi == 0 {
        return 100.0;
    }
    if qi >= 127 {
        return 0.0;
    }

    // quant_index = round(127 * (1 - compression))
    // compression = 1 - quant_index / 127
    let compression = 1.0 - (qi as f64 / 127.0);

    // compression = cbrt(linear_c)
    // linear_c = compression³
    let linear_c = compression * compression * compression;

    // linear_c = if quality < 75: (quality/100) * (2/3)
    //            else:             2*(quality/100) - 1
    //
    // Invert:
    // if linear_c < 0.5: quality = linear_c * 150
    // else:              quality = (linear_c + 1) * 50
    let quality = if linear_c < 0.5 {
        linear_c * 150.0
    } else {
        (linear_c + 1.0) * 50.0
    };

    quality.clamp(0.0, 100.0) as f32
}

// ── Minimal boolean reader ──────────────────────────────────────────

/// Minimal VP8 boolean (arithmetic) decoder for header parsing only.
///
/// This is a stripped-down version that reads just enough to parse
/// the quantizer fields. It doesn't need to be fast — it runs once.
struct MiniBoolReader<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bits_left: i32,
}

impl<'a> MiniBoolReader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, ProbeError> {
        if data.len() < 2 {
            return Err(ProbeError::Truncated);
        }
        // Initialize with the first two bytes
        let value = (u32::from(data[0]) << 8) | u32::from(data[1]);
        Ok(Self {
            data,
            pos: 2,
            range: 255,
            value,
            bits_left: 16,
        })
    }

    fn read_flag(&mut self) -> Result<bool, ProbeError> {
        Ok(self.read_bool(128)? != 0)
    }

    fn read_bool(&mut self, prob: u8) -> Result<u8, ProbeError> {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let big = self.value >= (split << 8);
        let (new_range, bit) = if big {
            (self.range - split, 1u8)
        } else {
            (split, 0u8)
        };
        if big {
            self.value -= split << 8;
        }
        self.range = new_range;

        // Renormalize
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bits_left -= 1;
            if self.bits_left <= 0 {
                if self.pos < self.data.len() {
                    self.value |= u32::from(self.data[self.pos]);
                    self.pos += 1;
                }
                self.bits_left = 8;
            }
        }

        Ok(bit)
    }

    fn read_literal(&mut self, n: u8) -> Result<u8, ProbeError> {
        let mut val = 0u8;
        for _ in 0..n {
            val = (val << 1) | self.read_bool(128)?;
        }
        Ok(val)
    }
}

impl zencodec::decode::SourceEncodingDetails for WebPProbe {
    fn source_generic_quality(&self) -> Option<f32> {
        self.estimated_quality()
    }

    fn is_lossless(&self) -> bool {
        matches!(self.bitstream, BitstreamType::Lossless)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quant_roundtrip() {
        // Verify that quality → quant → quality roundtrips approximately
        use crate::encoder::fast_math::quality_to_quant_index;

        for q in [0, 10, 25, 50, 75, 80, 85, 90, 95, 100] {
            let qi = quality_to_quant_index(q);
            let recovered = quant_index_to_quality(qi);
            let diff = (recovered - q as f32).abs();
            assert!(
                diff < 3.0,
                "Q{q} → qi={qi} → recovered={recovered:.1}, diff={diff:.1}"
            );
        }
    }

    #[test]
    fn test_quant_to_quality_boundaries() {
        assert_eq!(quant_index_to_quality(0), 100.0);
        assert_eq!(quant_index_to_quality(127), 0.0);

        // Mid-range should be reasonable (cubic mapping is non-linear)
        let mid = quant_index_to_quality(63);
        assert!(mid > 10.0 && mid < 80.0, "qi=63 → {mid}");
    }

    #[test]
    fn test_probe_too_short() {
        assert_eq!(probe(&[]).unwrap_err(), ProbeError::TooShort);
        assert_eq!(probe(&[0; 11]).unwrap_err(), ProbeError::TooShort);
    }

    #[test]
    fn test_probe_not_webp() {
        let bad = b"RIFF\x00\x00\x00\x00NOPE";
        assert_eq!(probe(bad).unwrap_err(), ProbeError::NotWebP);
    }
}

#[cfg(test)]
mod probe_category_tests {
    use super::ProbeError;
    use zencodec::errors::{
        CategorizedError, ErrorCategory as C, ImageError as IE, UnsupportedImageKind as UIK,
    };

    #[test]
    fn probe_error_category_mapping() {
        assert_eq!(ProbeError::NotWebP.codec_name(), Some("zenwebp"));
        assert_eq!(ProbeError::TooShort.category(), C::Image(IE::UnexpectedEof));
        assert_eq!(
            ProbeError::Truncated.category(),
            C::Image(IE::UnexpectedEof)
        );
        assert_eq!(
            ProbeError::NotWebP.category(),
            C::Image(IE::Unsupported(UIK::Type))
        );
        assert_eq!(
            ProbeError::InvalidVP8Magic.category(),
            C::Image(IE::Malformed)
        );

        // The At<E> blanket impl forwards both category and codec name.
        let traced = whereat::at!(ProbeError::NotWebP);
        assert_eq!(traced.category(), C::Image(IE::Unsupported(UIK::Type)));
        assert_eq!(traced.codec_name(), Some("zenwebp"));
    }
}
