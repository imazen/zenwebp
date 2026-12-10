//! Unified RIFF/WebP container header and chunk walker.
//!
//! Shared by [`WebPDecoder`](crate::decoder::WebPDecoder),
//! [`WebPDemuxer`](crate::mux::WebPDemuxer), and [`detect::probe`](crate::detect::probe)
//! so every reader agrees on RIFF framing, `8 + riff_size` bounds, 64-bit
//! chunk-offset arithmetic (safe on 32-bit/wasm32 targets), odd-byte padding,
//! and known vs. unknown FourCC classification.

/// Returns `true` if `fourcc` is a standard RIFF/WebP container or image chunk
/// identifier defined by the WebP specification.
#[inline]
pub(crate) const fn is_known_fourcc(fourcc: [u8; 4]) -> bool {
    matches!(
        &fourcc,
        b"RIFF"
            | b"WEBP"
            | b"VP8 "
            | b"VP8L"
            | b"VP8X"
            | b"ANIM"
            | b"ANMF"
            | b"ALPH"
            | b"ICCP"
            | b"EXIF"
            | b"XMP "
    )
}

/// Byte offset of the chunk following a chunk header at `chunk_start` with
/// declared payload length `size`.
///
/// Always computed in `u64`: on 32-bit targets (such as `wasm32`) a `usize`
/// sum wraps, and a crafted chunk declaring `size == 0xFFFF_FFF8` would land
/// back on `chunk_start` and spin forever.
#[inline]
pub(crate) const fn next_chunk_pos(chunk_start: u64, size: u32) -> u64 {
    chunk_start + 8 + (size as u64) + ((size & 1) as u64)
}

/// Error from parsing the 12-byte `RIFF....WEBP` header and the first chunk's
/// 8-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RiffHeaderError {
    /// Input is shorter than the 12-byte RIFF/WEBP file header.
    TooShort,
    /// Bytes `0..4` are not `"RIFF"`.
    InvalidRiff([u8; 4]),
    /// Bytes `8..12` are not `"WEBP"`.
    InvalidWebp([u8; 4]),
    /// Input has a valid 12-byte RIFF/WEBP header but fewer than 8 bytes for
    /// the first chunk header.
    TruncatedFirstChunkHeader,
}

/// Parsed RIFF/WEBP container header and first top-level chunk header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RiffHeader {
    /// Declared RIFF payload size (bytes `4..8`, little-endian).
    pub riff_size: u32,
    /// Exclusive end of the declared RIFF payload: `8 + u64::from(riff_size)`.
    pub riff_end: u64,
    /// FourCC of the first top-level chunk (bytes `12..16`).
    pub first_fourcc: [u8; 4],
    /// Declared payload size of the first top-level chunk (bytes `16..20`).
    pub first_size: u32,
    /// Byte offset where the first chunk's payload begins (always `20`).
    pub first_payload_start: u64,
    /// Byte offset where the second top-level chunk begins (after odd padding).
    pub second_chunk_pos: u64,
}

impl RiffHeader {
    /// Exclusive end of the first chunk's declared payload (`20 + first_size`).
    #[inline]
    pub(crate) const fn first_declared_end(&self) -> u64 {
        self.first_payload_start + (self.first_size as u64)
    }

    /// Clamped payload slice for the first chunk (`20..min(20 + first_size, data.len())`).
    #[inline]
    pub(crate) fn first_payload_clamped<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        let start = self.first_payload_start as usize;
        let end = self.first_declared_end().min(data.len() as u64) as usize;
        &data[start..end]
    }
}

/// Parse the RIFF/WEBP container header and the first chunk header from `data`.
pub(crate) fn parse_riff_header(data: &[u8]) -> Result<RiffHeader, RiffHeaderError> {
    if data.len() < 12 {
        return Err(RiffHeaderError::TooShort);
    }
    let riff = [data[0], data[1], data[2], data[3]];
    if &riff != b"RIFF" {
        return Err(RiffHeaderError::InvalidRiff(riff));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let webp = [data[8], data[9], data[10], data[11]];
    if &webp != b"WEBP" {
        return Err(RiffHeaderError::InvalidWebp(webp));
    }
    if data.len() < 20 {
        return Err(RiffHeaderError::TruncatedFirstChunkHeader);
    }
    let first_fourcc = [data[12], data[13], data[14], data[15]];
    let first_size = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    Ok(RiffHeader {
        riff_size,
        riff_end: 8u64 + u64::from(riff_size),
        first_fourcc,
        first_size,
        first_payload_start: 20,
        second_chunk_pos: next_chunk_pos(12, first_size),
    })
}

/// Decoded 10-byte `VP8X` extended-header payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Vp8xHeader {
    /// Raw flags byte (offset 0 of VP8X payload).
    #[allow(dead_code)]
    pub flags: u8,
    /// Bit 5: ICCP chunk flag.
    pub has_icc: bool,
    /// Bit 4: Alpha flag.
    pub has_alpha: bool,
    /// Bit 3: EXIF chunk flag.
    pub has_exif: bool,
    /// Bit 2: XMP chunk flag.
    pub has_xmp: bool,
    /// Bit 1: Animation flag.
    pub is_animated: bool,
    /// Canvas width in pixels (`1..=16_777_216`).
    pub canvas_width: u32,
    /// Canvas height in pixels (`1..=16_777_216`).
    pub canvas_height: u32,
}

/// Parse the 10-byte `VP8X` extended header from `payload` (at least 10 bytes).
pub(crate) fn parse_vp8x_header(payload: &[u8]) -> Option<Vp8xHeader> {
    if payload.len() < 10 {
        return None;
    }
    let flags = payload[0];
    let canvas_width =
        1 + (u32::from(payload[4]) | (u32::from(payload[5]) << 8) | (u32::from(payload[6]) << 16));
    let canvas_height =
        1 + (u32::from(payload[7]) | (u32::from(payload[8]) << 8) | (u32::from(payload[9]) << 16));
    Some(Vp8xHeader {
        flags,
        has_icc: (flags & 0b0010_0000) != 0,
        has_alpha: (flags & 0b0001_0000) != 0,
        has_exif: (flags & 0b0000_1000) != 0,
        has_xmp: (flags & 0b0000_0100) != 0,
        is_animated: (flags & 0b0000_0010) != 0,
        canvas_width,
        canvas_height,
    })
}

/// A parsed top-level RIFF chunk header yielded by [`RiffChunkCursor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawChunkHeader {
    /// Byte offset of the 8-byte chunk header.
    pub chunk_start: u64,
    /// 4-byte chunk identifier.
    pub fourcc: [u8; 4],
    /// Declared payload size in bytes.
    pub size: u32,
    /// Byte offset where the chunk payload starts (`chunk_start + 8`).
    pub payload_start: u64,
    /// Declared exclusive end of the payload (`chunk_start + 8 + size`).
    pub declared_end: u64,
    /// Exclusive end of the payload clamped to `data.len()`.
    pub clamped_end: usize,
    /// Byte offset of the next chunk (`chunk_start + 8 + size + (size & 1)` in `u64`).
    pub next_pos: u64,
}

impl RawChunkHeader {
    /// Payload start as `usize` (always valid because `chunk_start + 8 <= data.len()`).
    #[inline]
    pub(crate) const fn payload_start_usize(&self) -> usize {
        self.payload_start as usize
    }

    /// Clamped payload slice within `data`.
    #[inline]
    pub(crate) fn payload_clamped<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.payload_start_usize()..self.clamped_end]
    }
}

/// Zero-copy cursor over top-level RIFF chunks bounded by both `riff_end`
/// (`8 + riff_size`) and `data.len()`.
#[derive(Debug, Clone)]
pub(crate) struct RiffChunkCursor<'a> {
    data: &'a [u8],
    pos: u64,
    limit: u64,
}

impl<'a> RiffChunkCursor<'a> {
    /// Create a cursor starting at `start_pos`, stopping once an 8-byte chunk
    /// header would cross `riff_end` (`8 + riff_size`) or `data.len()`.
    #[inline]
    pub(crate) fn new(data: &'a [u8], start_pos: u64, riff_end: u64) -> Self {
        Self {
            data,
            pos: start_pos,
            limit: riff_end.min(data.len() as u64),
        }
    }

    /// Read the next chunk header and advance past its padded payload.
    pub(crate) fn next_chunk(&mut self) -> Option<RawChunkHeader> {
        if self.pos.saturating_add(8) > self.limit {
            return None;
        }
        let p = usize::try_from(self.pos).ok()?;
        let fourcc = [
            self.data[p],
            self.data[p + 1],
            self.data[p + 2],
            self.data[p + 3],
        ];
        let size = u32::from_le_bytes([
            self.data[p + 4],
            self.data[p + 5],
            self.data[p + 6],
            self.data[p + 7],
        ]);
        let payload_start = self.pos + 8;
        let declared_end = payload_start + u64::from(size);
        let clamped_end = declared_end.min(self.data.len() as u64) as usize;
        let next_pos = next_chunk_pos(self.pos, size);
        let chunk = RawChunkHeader {
            chunk_start: self.pos,
            fourcc,
            size,
            payload_start,
            declared_end,
            clamped_end,
            next_pos,
        };
        self.pos = next_pos;
        Some(chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::{is_known_fourcc, next_chunk_pos};

    /// Regression: the chunk walk must move forward for every declared size,
    /// including values that wrap a 32-bit `usize` on wasm32.
    #[test]
    fn chunk_walk_advance_does_not_wrap_on_32bit() {
        assert_eq!(next_chunk_pos(30, 0xFFFF_FFF8), 30 + 8 + 0xFFFF_FFF8);
        assert_eq!(next_chunk_pos(4096, 0xFFFF_FFF0), 4096 + 8 + 0xFFFF_FFF0);
        assert_eq!(next_chunk_pos(0, 0xFFFF_FFFF), 8 + 0xFFFF_FFFF + 1);
        for size in [0u32, 1, 2, 0x7FFF_FFFF, 0xFFFF_FFF8, 0xFFFF_FFFF] {
            assert!(
                next_chunk_pos(30, size) >= 38,
                "size {size:#x} did not advance"
            );
        }
    }

    #[test]
    fn known_fourcc_classification() {
        for known in [
            b"RIFF", b"WEBP", b"VP8 ", b"VP8L", b"VP8X", b"ANIM", b"ANMF", b"ALPH", b"ICCP",
            b"EXIF", b"XMP ",
        ] {
            assert!(is_known_fourcc(*known));
        }
        for unknown in [b"ZEN1", b"JUNK", b"C2PA", b"UUID", b"\0\0\0\0"] {
            assert!(!is_known_fourcc(*unknown));
        }
    }
}
