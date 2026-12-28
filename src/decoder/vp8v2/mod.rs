//! Lossy VP8 decoder targeting libwebp C parity.
//!
//! Key design points:
//! - `DecoderContext` with buffer reuse (no memset per decode)
//! - Streaming row pipeline (no full-frame Y/U/V buffers)
//! - Single `#[attune(wrap)]` per MB row (predict+IDCT+filter in one region)
//! - Precomputed filter/dequant tables in `FrameTables`
//! - Flat u8 probability tables (no TreeNode indirection)
//! - Fixed-size arrays for per-MB working storage

#[allow(dead_code)]
mod coefficients;
mod context;
mod header;
mod pipeline;
pub(super) mod predict_fused;
mod tables;
#[cfg(feature = "__dev")]
pub mod yuv_exact;
#[cfg(not(feature = "__dev"))]
pub(crate) mod yuv_exact;

pub(crate) use context::DecoderContext;
pub(crate) use yuv_exact::OutputFormat;

use alloc::vec::Vec;

use crate::common::types::Frame;
use crate::common::types::{ChromaMode, IntraMode, LumaMode};
use whereat::{At, ResultAtExt, at};

use crate::decoder::api::DecodeError;
use crate::decoder::bit_reader::{VP8BorrowedPartitions, VP8SliceBitReader};
use crate::decoder::internal_error::InternalDecodeError;
use crate::decoder::loop_filter::MbFilterParams;

use context::PreviousMacroBlock;

/// Per-macroblock data from coefficient parsing, consumed by the
/// prediction + reconstruction + filter pipeline.
#[derive(Clone, Copy, Default)]
pub(super) struct MbRowEntry {
    /// Luma prediction mode for this macroblock.
    pub(super) luma_mode: LumaMode,
    /// Chroma prediction mode for this macroblock.
    pub(super) chroma_mode: ChromaMode,
    /// I4 sub-block prediction modes (only valid when `luma_mode == LumaMode::B`).
    pub(super) bpred: [IntraMode; 16],
    /// Segment index (0-3).
    pub(super) segmentid: u8,
    /// Whether all coefficients were skipped (zero block).
    pub(super) coeffs_skipped: bool,
    /// Per-luma-block 2-bit transform code (blocks 0..16):
    /// `0` = all zero, `1` = DC-only, `2` = AC3 (indices 0,1,4), `3` = full 4×4.
    pub(super) nz_y: u32,
    /// Per-chroma-block 2-bit transform code (U blocks 0..4, V blocks 4..8).
    pub(super) nz_uv: u16,
    /// True if any block in this MB has non-zero DCT coefficients.
    pub(super) non_zero_dct: bool,
    /// True if any UV sub-block has non-zero AC coefficients.
    /// Used to suppress dithering on blocks with actual chroma detail.
    pub(super) has_nonzero_uv_ac: bool,
}

impl DecoderContext {
    /// Decode a VP8 bitstream to a `Frame` (Y/U/V planes).
    ///
    /// The `data` must be the raw VP8 bitstream (inside the RIFF/WebP
    /// container, after the VP8 chunk header has been stripped).
    #[allow(dead_code)] // only test code calls the un-stopped variant
    pub fn decode_to_frame(&mut self, data: &[u8]) -> Result<Frame, whereat::At<DecodeError>> {
        self.decode_to_frame_with_stop(data, None)
    }

    /// [`Self::decode_to_frame`] with cancellation checked once per
    /// macroblock row; a fired token aborts with [`DecodeError::Cancelled`].
    pub(crate) fn decode_to_frame_with_stop(
        &mut self,
        data: &[u8],
        stop: Option<&dyn enough::Stop>,
    ) -> Result<Frame, At<DecodeError>> {
        self.decode_to_frame_checked(data, None, None, stop, None)
    }

    /// Parse the VP8 keyframe header first, validate `expected_dims` and
    /// padded YUV plane memory against `limits` **before** allocating planes,
    /// and decode with combined `stop` / `pulse` cancellation.
    pub(crate) fn decode_to_frame_checked(
        &mut self,
        data: &[u8],
        expected_dims: Option<(u32, u32)>,
        limits: Option<&super::limits::Limits>,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<Frame, At<DecodeError>> {
        let (mut hdr, mut parts) = self
            .parse_header_borrowed(data)
            .at_named("parse VP8 keyframe header")?;
        let w = u32::from(self.tables.width);
        let h = u32::from(self.tables.height);
        if let Some((exp_w, exp_h)) = expected_dims
            && (w, h) != (exp_w, exp_h)
        {
            return Err(whereat::at!(DecodeError::InvalidParameter(alloc::format!(
                "VP8 frame dimensions {w}x{h} do not match container dimensions {exp_w}x{exp_h}"
            ))));
        }
        if let Some(lim) = limits {
            lim.check_dimensions(w, h)?;
            let mb_w = (w as usize).div_ceil(16);
            let mb_h = (h as usize).div_ceil(16);
            let padded_luma = (mb_w * 16).saturating_mul(mb_h * 16);
            // VP8 frame decoding allocates `mb_h * 8 + 1` chroma rows.
            let padded_chroma = (mb_w * 8).saturating_mul((mb_h * 8).saturating_add(1));
            let padded_total = padded_luma.saturating_add(padded_chroma.saturating_mul(2));
            let tight_total = if (w as usize) != mb_w * 16 {
                let uv_w = (w as usize).div_ceil(2);
                let uv_h = (h as usize).div_ceil(2);
                (w as usize)
                    .saturating_mul(h as usize)
                    .saturating_add(uv_w.saturating_mul(uv_h).saturating_mul(2))
            } else {
                0
            };
            lim.check_memory(padded_total.saturating_add(tight_total))?;
        }
        crate::pulse::with_pulse_opt(pulse, stop, |stop, pulse| {
            let report = pulse.map(|p| p as &dyn how_far::Report);
            if let Some(p) = pulse {
                crate::pulse::declare_total(p, u64::from(h));
            }
            self.decode_to_frame_internal(&mut hdr, &mut parts, stop, report)
                .map_err_at(DecodeError::from)
        })
    }

    /// Internal: decode MB rows to full-frame Y/U/V and build a Frame.
    fn decode_to_frame_internal(
        &mut self,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
        stop: Option<&dyn enough::Stop>,
        report: Option<&dyn how_far::Report>,
    ) -> Result<Frame, At<InternalDecodeError>> {
        self.decode_mb_rows(hdr, parts, stop, report).at()?;

        let tables = &self.tables;

        // Build Frame from YUV plane buffers
        let frame = Frame {
            width: tables.width,
            height: tables.height,
            ybuf: core::mem::take(&mut self.ybuf),
            ubuf: core::mem::take(&mut self.ubuf),
            vbuf: core::mem::take(&mut self.vbuf),
            version: tables.version,
            for_display: tables.for_display,
            pixel_type: tables.pixel_type,
            filter_type: tables.filter_type,
            filter_level: tables.filter_level,
            sharpness_level: tables.sharpness_level,
        };

        // Reclaim empty vecs (will be reallocated on next decode if needed)
        self.ybuf = Vec::new();
        self.ubuf = Vec::new();
        self.vbuf = Vec::new();

        Ok(frame)
    }

    /// Decode a VP8 bitstream to RGB or RGBA pixels.
    #[cfg(test)]
    pub fn decode_to_rgb(
        &mut self,
        data: &[u8],
        output: &mut Vec<u8>,
        bpp: usize,
    ) -> Result<(u16, u16), whereat::At<DecodeError>> {
        self.decode_to_rgb_with_stop(data, output, bpp, None, None)
    }

    /// [`Self::decode_to_rgb`] with cancellation checked once per macroblock
    /// row. A `pulse` is told the image height once the frame header is read
    /// and advanced by the pixel rows each macroblock row completes.
    pub(crate) fn decode_to_rgb_with_stop(
        &mut self,
        data: &[u8],
        output: &mut Vec<u8>,
        bpp: usize,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<(u16, u16), whereat::At<DecodeError>> {
        let format = match bpp {
            3 => OutputFormat::Rgb,
            4 => OutputFormat::Rgba,
            _ => {
                return Err(at!(DecodeError::InvalidParameter(alloc::format!(
                    "unsupported bpp: {bpp}"
                ))));
            }
        };
        self.decode_to_format_with_stop(data, output, format, stop, pulse)
    }

    /// Decode a VP8 frame into `output` in any supported [`OutputFormat`].
    pub(crate) fn decode_to_format_with_stop(
        &mut self,
        data: &[u8],
        output: &mut Vec<u8>,
        format: OutputFormat,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<(u16, u16), whereat::At<DecodeError>> {
        if let Some(stop) = stop {
            stop.check().map_err(|e| at!(DecodeError::from(e)))?;
        }
        let bpp = format.bpp();

        let (mut hdr, mut parts) = self
            .parse_header_borrowed(data)
            .at_named("parse VP8 keyframe header")?;
        let w = self.tables.width;
        let h = self.tables.height;
        let pixel_count = usize::from(w)
            .checked_mul(usize::from(h))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let output_size = pixel_count
            .checked_mul(bpp)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        crate::decoder::alloc_util::try_resize_zeroed(self.alloc_pref, true, output, output_size)
            .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        self.decode_parsed_to_slice(
            &mut hdr,
            &mut parts,
            output,
            usize::from(w) * bpp,
            format,
            stop,
            pulse,
        )?;
        Ok((w, h))
    }

    /// Zero-copy direct VP8 decode into a caller-provided strided output slice
    /// in any supported [`OutputFormat`]. Validates `expected_dims` (if given)
    /// before writing to `output`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_to_slice_with_stop(
        &mut self,
        data: &[u8],
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        expected_dims: Option<(u32, u32)>,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<(u16, u16), whereat::At<DecodeError>> {
        if let Some(stop) = stop {
            stop.check().map_err(|e| at!(DecodeError::from(e)))?;
        }
        let (mut hdr, mut parts) = self
            .parse_header_borrowed(data)
            .at_named("parse VP8 keyframe header")?;
        let w = self.tables.width;
        let h = self.tables.height;
        if let Some((ew, eh)) = expected_dims
            && (u32::from(w) != ew || u32::from(h) != eh)
        {
            return Err(at!(DecodeError::InconsistentImageSizes));
        }
        let min_row_bytes = usize::from(w)
            .checked_mul(format.bpp())
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let required = if h == 0 {
            0
        } else {
            dst_stride
                .checked_mul(usize::from(h - 1))
                .and_then(|n| n.checked_add(min_row_bytes))
                .ok_or_else(|| at!(DecodeError::ImageTooLarge))?
        };
        if dst_stride < min_row_bytes || output.len() < required {
            return Err(at!(DecodeError::ImageTooLarge));
        }
        self.decode_parsed_to_slice(
            &mut hdr, &mut parts, output, dst_stride, format, stop, pulse,
        )?;
        Ok((w, h))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_parsed_to_slice(
        &mut self,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        stop: Option<&dyn enough::Stop>,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> Result<(), whereat::At<DecodeError>> {
        let h = self.tables.height;
        if let Some(pulse) = pulse {
            crate::pulse::declare_total(pulse, u64::from(h));
        }
        let report = pulse.map(|p| p as &dyn how_far::Report);

        let sampled = self.upsampling == crate::decoder::UpsamplingMethod::Simple;
        if self.tables.extra_y_rows >= 2 && !sampled {
            self.decode_mb_rows_to_slice(hdr, parts, output, dst_stride, format, stop, report)
                .at_named("decode VP8 macroblock rows")
                .map_err_at(DecodeError::from)?;
        } else {
            let frame = self
                .decode_to_frame_internal(hdr, parts, stop, report)
                .at_named("decode VP8 macroblock rows")
                .map_err_at(DecodeError::from)?;
            if let Some(stop) = stop {
                stop.check().map_err(|e| at!(DecodeError::from(e)))?;
            }
            let fw = usize::from(frame.width);
            let fh = usize::from(frame.height);
            let mbwidth = (fw + 15) / 16;
            let y_stride = mbwidth * 16;
            let uv_stride = mbwidth * 8;
            if sampled {
                yuv_exact::yuv420_to_slice_sampled(
                    &frame.ybuf,
                    &frame.ubuf,
                    &frame.vbuf,
                    fw,
                    fh,
                    y_stride,
                    uv_stride,
                    output,
                    dst_stride,
                    format,
                );
            } else {
                yuv_exact::yuv420_to_slice_exact(
                    &frame.ybuf,
                    &frame.ubuf,
                    &frame.vbuf,
                    fw,
                    fh,
                    y_stride,
                    uv_stride,
                    output,
                    dst_stride,
                    format,
                );
            }
        }
        Ok(())
    }

    /// Main decode loop for full-frame Y/U/V output. For each row: parse +
    /// predict/IDCT each MB individually, filter the row, copy to ybuf/ubuf/vbuf.
    fn decode_mb_rows(
        &mut self,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
        stop: Option<&dyn enough::Stop>,
        report: Option<&dyn how_far::Report>,
    ) -> Result<(), At<InternalDecodeError>> {
        let mbwidth = usize::from(self.tables.mbwidth);
        let mbheight = usize::from(self.tables.mbheight);

        // Allocate full-frame Y/U/V buffers (overflow → error, not panic)
        let luma_w = mbwidth
            .checked_mul(16)
            .ok_or_else(|| at!(InternalDecodeError::BitStreamError))?;
        let chroma_w = mbwidth
            .checked_mul(8)
            .ok_or_else(|| at!(InternalDecodeError::BitStreamError))?;
        let chroma_h = mbheight
            .checked_mul(8)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| at!(InternalDecodeError::BitStreamError))?;
        let ybuf_len = mbheight
            .checked_mul(16)
            .and_then(|n| n.checked_mul(luma_w))
            .ok_or_else(|| at!(InternalDecodeError::BitStreamError))?;
        let uvbuf_len = chroma_h
            .checked_mul(chroma_w)
            .ok_or_else(|| at!(InternalDecodeError::BitStreamError))?;

        // Full-frame Y/U/V buffers sized from the (untrusted) header macroblock
        // dimensions → fallible by default (graceful OOM on a malicious
        // header). Reused buffers with enough capacity allocate nothing.
        use crate::decoder::alloc_util::try_resize_zeroed;
        try_resize_zeroed(self.alloc_pref, true, &mut self.ybuf, ybuf_len)
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
        try_resize_zeroed(self.alloc_pref, true, &mut self.ubuf, uvbuf_len)
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;
        try_resize_zeroed(self.alloc_pref, true, &mut self.vbuf, uvbuf_len)
            .map_err(|_| at!(InternalDecodeError::MemoryLimitExceeded))?;

        for mby in 0..mbheight {
            if let Some(stop) = stop {
                stop.check()
                    .map_err(|r| at!(InternalDecodeError::from(r)))?;
            }
            self.process_mb_row_with(mby, hdr, parts)
                .map_err(|e| at!(e).at_skipped_frames().at_data(|| mby))?;

            // Output cache to Y/U/V frame buffers
            self.output_row_from_cache(mby, mbheight, mbwidth);
            self.rotate_extra_rows();

            // Reset left borders for next row
            self.left_border_y.fill(129u8);
            self.left_border_u.fill(129u8);
            self.left_border_v.fill(129u8);
            self.report_mb_row(report, mby);
        }

        Ok(())
    }

    /// Advance `report` by the visible pixel rows macroblock row `mby` covers.
    fn report_mb_row(&self, report: Option<&dyn how_far::Report>, mby: usize) {
        if let Some(report) = report {
            let height = usize::from(self.tables.height);
            let rows = height.saturating_sub(mby * 16).min(16);
            report.advance(rows as u64);
        }
    }

    /// Streaming decode loop: converts cache rows directly to caller's strided output.
    /// No full-frame Y/U/V buffers are allocated.
    #[allow(clippy::too_many_arguments)]
    fn decode_mb_rows_to_slice(
        &mut self,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
        output: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
        stop: Option<&dyn enough::Stop>,
        report: Option<&dyn how_far::Report>,
    ) -> Result<(), At<InternalDecodeError>> {
        let mbheight = usize::from(self.tables.mbheight);
        let width = usize::from(self.tables.width);
        let height = usize::from(self.tables.height);
        let extra_y_rows = self.tables.extra_y_rows;
        let chroma_width = (width + 1) / 2;

        // Resize boundary UV row buffers (used for fancy upsampling at MB boundaries)
        self.prev_last_u_row.resize(chroma_width, 128);
        self.prev_last_v_row.resize(chroma_width, 128);

        for mby in 0..mbheight {
            if let Some(stop) = stop {
                stop.check()
                    .map_err(|r| at!(InternalDecodeError::from(r)))?;
            }
            self.process_mb_row_with(mby, hdr, parts)
                .map_err(|e| at!(e).at_skipped_frames().at_data(|| mby))?;

            // Convert cache rows directly to output
            yuv_exact::convert_cache_rows_to_slice(
                &self.cache_y,
                &self.cache_u,
                &self.cache_v,
                self.cache_y_stride,
                self.cache_uv_stride,
                extra_y_rows,
                mby,
                mbheight,
                width,
                height,
                output,
                dst_stride,
                format,
                &self.prev_last_u_row,
                &self.prev_last_v_row,
            );

            // Save the boundary UV row for the next iteration's fancy upsampling.
            if mby + 1 < mbheight {
                let boundary_cache_uv_row = 7;
                let uv_start = boundary_cache_uv_row * self.cache_uv_stride;
                self.prev_last_u_row[..chroma_width]
                    .copy_from_slice(&self.cache_u[uv_start..uv_start + chroma_width]);
                self.prev_last_v_row[..chroma_width]
                    .copy_from_slice(&self.cache_v[uv_start..uv_start + chroma_width]);
            }

            self.rotate_extra_rows();

            // Reset left borders for next row
            self.left_border_y.fill(129u8);
            self.left_border_u.fill(129u8);
            self.left_border_v.fill(129u8);
            self.report_mb_row(report, mby);
        }

        Ok(())
    }

    /// Decode one MB row and convert to `format` in a strip buffer with `dst_stride`.
    #[allow(dead_code)]
    pub(crate) fn decode_strip_mb_row(
        &mut self,
        mby: usize,
        strip: &mut [u8],
        dst_stride: usize,
        format: OutputFormat,
    ) -> Result<(usize, usize), InternalDecodeError> {
        let mut out_range = (0usize, 0usize);
        let res = self.decode_strip_mb_row_direct(mby, format, |y_start, num_rows, convert| {
            out_range = (y_start, num_rows);
            if num_rows > 0 {
                convert(0, num_rows, strip, dst_stride);
            }
            Ok::<(), core::convert::Infallible>(())
        })?;
        let Ok(()) = res;
        Ok(out_range)
    }

    /// Decode and filter one MB row, then let `emit` convert substrips directly
    /// from the L1/L2-hot row cache into caller-owned strided destination buffers
    /// (zero staging allocation, zero memcpy).
    ///
    /// `emit` receives `(y_start, num_rows, convert_substrip)` where
    /// `convert_substrip(sub_start, sub_count, dst_slice, dst_stride)` converts
    /// rows `sub_start..sub_start + sub_count` of this MB row's strip directly
    /// into `dst_slice` with row byte stride `dst_stride` in `format`.
    pub(crate) fn decode_strip_mb_row_direct<E>(
        &mut self,
        mby: usize,
        format: OutputFormat,
        emit: impl FnOnce(usize, usize, &dyn Fn(usize, usize, &mut [u8], usize)) -> Result<(), E>,
    ) -> Result<Result<(), E>, InternalDecodeError> {
        let mbheight = usize::from(self.tables.mbheight);
        let width = usize::from(self.tables.width);
        let height = usize::from(self.tables.height);
        let extra_y_rows = self.tables.extra_y_rows;
        let chroma_width = (width + 1) / 2;

        let mut hdr_owned = core::mem::take(&mut self.header_reader);
        let mut parts_owned = core::mem::take(&mut self.partitions);
        let row_res = {
            let mut hdr = hdr_owned.as_slice_reader();
            let mut parts = parts_owned.as_borrowed();
            let r = self.process_mb_row_with(mby, &mut hdr, &mut parts);
            hdr_owned.save_state(hdr.into_state());
            parts_owned.save_states(&parts.states);
            r
        };
        self.header_reader = hdr_owned;
        self.partitions = parts_owned;
        row_res?;

        let (_, y_start, num_rows) =
            yuv_exact::strip_row_range(mby, mbheight, extra_y_rows, height);
        {
            let cache_y = &self.cache_y;
            let cache_u = &self.cache_u;
            let cache_v = &self.cache_v;
            let cache_y_stride = self.cache_y_stride;
            let cache_uv_stride = self.cache_uv_stride;
            let prev_u = &self.prev_last_u_row;
            let prev_v = &self.prev_last_v_row;
            let convert =
                |sub_start: usize, sub_count: usize, dst: &mut [u8], dst_stride: usize| {
                    yuv_exact::convert_cache_rows_substrip(
                        cache_y,
                        cache_u,
                        cache_v,
                        cache_y_stride,
                        cache_uv_stride,
                        extra_y_rows,
                        mby,
                        mbheight,
                        width,
                        height,
                        sub_start,
                        sub_count,
                        dst,
                        dst_stride,
                        format,
                        prev_u,
                        prev_v,
                    );
                };
            if let Err(err) = emit(y_start, num_rows, &convert) {
                return Ok(Err(err));
            }
        }

        // Save boundary UV row for next MB row's fancy upsampling
        if mby + 1 < mbheight {
            let boundary_cache_uv_row = 7;
            let uv_start = boundary_cache_uv_row * self.cache_uv_stride;
            self.prev_last_u_row[..chroma_width]
                .copy_from_slice(&self.cache_u[uv_start..uv_start + chroma_width]);
            self.prev_last_v_row[..chroma_width]
                .copy_from_slice(&self.cache_v[uv_start..uv_start + chroma_width]);
        }

        self.rotate_extra_rows();

        // Reset left borders for next row
        self.left_border_y.fill(129u8);
        self.left_border_u.fill(129u8);
        self.left_border_v.fill(129u8);

        Ok(Ok(()))
    }

    /// Initialize boundary UV row buffers for streaming decode.
    /// Must be called after `read_frame_header` and before `decode_strip_mb_row`.
    #[allow(dead_code)]
    pub(crate) fn init_streaming_uv_buffers(&mut self) {
        let width = usize::from(self.tables.width);
        let chroma_width = (width + 1) / 2;
        self.prev_last_u_row.resize(chroma_width, 128);
        self.prev_last_v_row.resize(chroma_width, 128);
    }

    /// Parse + predict/IDCT + filter one MB row using borrowed partition readers.
    fn process_mb_row_with(
        &mut self,
        mby: usize,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
    ) -> Result<(), InternalDecodeError> {
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = {
            use archmage::SimdToken;
            archmage::X64V3Token::summon()
        } {
            process_mb_row_v3(token, self, mby, hdr, parts)?;
            let mbwidth = usize::from(self.tables.mbwidth);
            crate::decoder::loop_filter::filter_row_simd(
                token,
                &mut self.cache_y,
                &mut self.cache_u,
                &mut self.cache_v,
                self.cache_y_stride,
                self.cache_uv_stride,
                self.tables.extra_y_rows,
                self.tables.filter_type,
                mby,
                &self.mb_filter_params[..mbwidth],
            );
            if self.dither_enabled {
                self.apply_row_dither(mbwidth);
            }
            return Ok(());
        }

        #[cfg(target_arch = "aarch64")]
        if let Some(token) = {
            use archmage::SimdToken;
            archmage::NeonToken::summon()
        } {
            process_mb_row_neon(token, self, mby, hdr, parts)?;
            let mbwidth = usize::from(self.tables.mbwidth);
            crate::decoder::loop_filter::filter_row_simd(
                token,
                &mut self.cache_y,
                &mut self.cache_u,
                &mut self.cache_v,
                self.cache_y_stride,
                self.cache_uv_stride,
                self.tables.extra_y_rows,
                self.tables.filter_type,
                mby,
                &self.mb_filter_params[..mbwidth],
            );
            if self.dither_enabled {
                self.apply_row_dither(mbwidth);
            }
            return Ok(());
        }

        #[cfg(target_arch = "wasm32")]
        if let Some(token) = {
            use archmage::SimdToken;
            archmage::Wasm128Token::summon()
        } {
            process_mb_row_wasm128(token, self, mby, hdr, parts)?;
            let mbwidth = usize::from(self.tables.mbwidth);
            crate::decoder::loop_filter::filter_row_simd(
                token,
                &mut self.cache_y,
                &mut self.cache_u,
                &mut self.cache_v,
                self.cache_y_stride,
                self.cache_uv_stride,
                self.tables.extra_y_rows,
                self.tables.filter_type,
                mby,
                &self.mb_filter_params[..mbwidth],
            );
            if self.dither_enabled {
                self.apply_row_dither(mbwidth);
            }
            return Ok(());
        }

        self.process_mb_row_generic(mby, hdr, parts)
    }

    /// Apply chroma dithering to the current cache row.
    fn apply_row_dither(&mut self, mbwidth: usize) {
        let extra_uv_rows = self.tables.extra_y_rows / 2;
        let cache_uv_stride = self.cache_uv_stride;
        let dither_buf = core::mem::take(&mut self.mb_dither_buf);
        crate::decoder::dither::dither_row(
            &mut self.dither_rg,
            crate::decoder::dither::DitherRowParams {
                cache_u: &mut self.cache_u,
                cache_v: &mut self.cache_v,
                cache_uv_stride,
                extra_uv_rows,
                mb_dither_amps: &dither_buf[..mbwidth],
            },
        );
        self.mb_dither_buf = dither_buf;
    }

    /// Generic / NEON / Wasm128 / scalar MB-row parse + predict/IDCT + filter.
    fn process_mb_row_generic(
        &mut self,
        mby: usize,
        hdr: &mut VP8SliceBitReader<'_>,
        parts: &mut VP8BorrowedPartitions<'_>,
    ) -> Result<(), InternalDecodeError> {
        let mbwidth = usize::from(self.tables.mbwidth);
        let extra_y_rows = self.tables.extra_y_rows;
        let filter_type = self.tables.filter_type;
        let dither_enabled = self.dither_enabled;
        // num_partitions is 1, 2, 4, or 8 — always fits usize.
        let p = mby % self.tables.num_partitions as usize;
        self.left = PreviousMacroBlock::default();
        let mut reader = parts.active_reader(p);

        for mbx in 0..mbwidth {
            let mb = &mut self.mb_row_data[mbx];
            *mb = MbRowEntry::default();

            coefficients::read_macroblock_header(
                hdr,
                &self.tables,
                &mut self.top[mbx],
                &mut self.left,
                mb,
            )?;

            if !mb.coeffs_skipped {
                coefficients::read_residual_data(
                    &mut reader,
                    mb,
                    &mut self.coeff_blocks,
                    &self.tables.probs_by_pos,
                    &self.tables.dequant[mb.segmentid as usize],
                    &mut self.top[mbx],
                    &mut self.left,
                )?;
            } else {
                // Clear complexity context for skipped blocks
                let top_mb = &mut self.top[mbx];
                if mb.luma_mode != LumaMode::B {
                    self.left.complexity[0] = 0;
                    top_mb.complexity[0] = 0;
                }
                for i in 1usize..9 {
                    self.left.complexity[i] = 0;
                    top_mb.complexity[i] = 0;
                }
            }

            // Immediately predict+IDCT this MB (consumes coeff_blocks)
            predict_fused::process_luma_mb(
                &mut self.luma_ws,
                &mut self.coeff_blocks,
                mb,
                &mut self.cache_y,
                self.cache_y_stride,
                extra_y_rows,
                mbx,
                mby,
                mbwidth,
                &mut self.top_border_y,
                &mut self.left_border_y,
            );
            predict_fused::process_chroma_mb(
                &mut self.chroma_u_ws,
                &mut self.chroma_v_ws,
                &mut self.coeff_blocks,
                mb,
                &mut self.cache_u,
                &mut self.cache_v,
                self.cache_uv_stride,
                extra_y_rows,
                mbx,
                mby,
                &mut self.top_border_u,
                &mut self.left_border_u,
                &mut self.top_border_v,
                &mut self.left_border_v,
            );

            // Compute filter params from precomputed table
            let is_b = mb.luma_mode == LumaMode::B;
            // segmentid is 0..=3 (from read_segment_id), is_b is bool.
            let fp = &self.tables.filter[mb.segmentid as usize][is_b as usize];
            let do_subblock_filtering = is_b || (!mb.coeffs_skipped && mb.non_zero_dct);
            self.mb_filter_params[mbx] = MbFilterParams {
                filter_level: fp.filter_level,
                interior_limit: fp.interior_limit,
                hev_threshold: fp.hev_threshold,
                mbedge_limit: fp.mbedge_limit,
                sub_bedge_limit: fp.sub_bedge_limit,
                do_subblock_filtering,
            };

            // Compute dither amplitude inline.
            // Dithering is suppressed for skipped MBs and MBs with UV AC content.
            if dither_enabled {
                self.mb_dither_buf[mbx] = if mb.coeffs_skipped || mb.has_nonzero_uv_ac {
                    0
                } else {
                    self.dither_amp[mb.segmentid as usize]
                };
            }
        }

        // Filter the entire row (single SIMD boundary)
        pipeline::filter_mb_row(
            &mut self.cache_y,
            &mut self.cache_u,
            &mut self.cache_v,
            self.cache_y_stride,
            self.cache_uv_stride,
            extra_y_rows,
            filter_type,
            mby,
            &self.mb_filter_params[..mbwidth],
        );

        // Apply chroma dithering after filtering, before output.
        if dither_enabled {
            self.apply_row_dither(mbwidth);
        }

        Ok(())
    }

    /// Copy the filtered row from cache to the final Y/U/V frame buffers.
    fn output_row_from_cache(&mut self, mby: usize, mbheight: usize, mbwidth: usize) {
        let luma_w = mbwidth * 16;
        let chroma_w = mbwidth * 8;
        let extra_y_rows = self.tables.extra_y_rows;
        let extra_uv_rows = extra_y_rows / 2;
        let is_first_row = mby == 0;
        let is_last_row = mby == mbheight - 1;

        let (src_start_row, num_y_rows, dst_start_y_row) = if is_first_row && is_last_row {
            (extra_y_rows, 16usize, 0usize)
        } else if is_first_row {
            (extra_y_rows, 16 - extra_y_rows, 0usize)
        } else if is_last_row {
            (0, extra_y_rows + 16, mby * 16 - extra_y_rows)
        } else {
            (0, 16, mby * 16 - extra_y_rows)
        };

        // Copy Y
        {
            let src_start = src_start_row * self.cache_y_stride;
            let dst_start = dst_start_y_row * luma_w;
            let total = num_y_rows * luma_w;
            self.ybuf[dst_start..dst_start + total]
                .copy_from_slice(&self.cache_y[src_start..src_start + total]);
        }

        // Copy U/V
        let (src_start_row_uv, num_uv_rows, dst_start_uv_row) = if is_first_row && is_last_row {
            (extra_uv_rows, 8usize, 0usize)
        } else if is_first_row {
            (extra_uv_rows, 8 - extra_uv_rows, 0usize)
        } else if is_last_row {
            (0, extra_uv_rows + 8, mby * 8 - extra_uv_rows)
        } else {
            (0, 8, mby * 8 - extra_uv_rows)
        };

        {
            let src_start = src_start_row_uv * self.cache_uv_stride;
            let dst_start = dst_start_uv_row * chroma_w;
            let total = num_uv_rows * chroma_w;
            self.ubuf[dst_start..dst_start + total]
                .copy_from_slice(&self.cache_u[src_start..src_start + total]);
            self.vbuf[dst_start..dst_start + total]
                .copy_from_slice(&self.cache_v[src_start..src_start + total]);
        }
    }

    /// Copy bottom rows of current cache to extra area for next row's filtering.
    fn rotate_extra_rows(&mut self) {
        let extra_y_rows = self.tables.extra_y_rows;
        let extra_uv_rows = extra_y_rows / 2;

        if extra_y_rows == 0 {
            return;
        }

        let src_start = 16 * self.cache_y_stride;
        let copy_size = extra_y_rows * self.cache_y_stride;
        self.cache_y
            .copy_within(src_start..src_start + copy_size, 0);

        let src_start_uv = 8 * self.cache_uv_stride;
        let copy_size_uv = extra_uv_rows * self.cache_uv_stride;
        self.cache_u
            .copy_within(src_start_uv..src_start_uv + copy_size_uv, 0);
        self.cache_v
            .copy_within(src_start_uv..src_start_uv + copy_size_uv, 0);
    }
}

/// Fused x86-64 V3 MB-row loop: parses MB headers (with `lzcnt` + BMI2),
/// reads residuals via `read_coefficients_v3`, runs luma + chroma predict/IDCT
/// via `#[attune(v3)]` helpers (zero per-MB dispatch), and builds loop
/// filter + dither tables for the entire row inside one `#[attune(wrap)]` region.
#[archmage::attune(wrap)]
fn process_mb_row_v3(
    token: archmage::X64V3Token,
    ctx: &mut DecoderContext,
    mby: usize,
    hdr: &mut VP8SliceBitReader<'_>,
    parts: &mut VP8BorrowedPartitions<'_>,
) -> Result<(), InternalDecodeError> {
    let mbwidth = usize::from(ctx.tables.mbwidth);
    let extra_y_rows = ctx.tables.extra_y_rows;
    let dither_enabled = ctx.dither_enabled;
    let p = mby % ctx.tables.num_partitions as usize;
    ctx.left = PreviousMacroBlock::default();
    let mut reader = parts.active_reader(p);

    for mbx in 0..mbwidth {
        let mb = &mut ctx.mb_row_data[mbx];
        *mb = MbRowEntry::default();

        coefficients::read_macroblock_header(
            hdr,
            &ctx.tables,
            &mut ctx.top[mbx],
            &mut ctx.left,
            mb,
        )?;

        if !mb.coeffs_skipped {
            coefficients::read_residual_data_v3(
                token,
                &mut reader,
                mb,
                &mut ctx.coeff_blocks,
                &ctx.tables.probs_by_pos,
                &ctx.tables.dequant[mb.segmentid as usize],
                &mut ctx.top[mbx],
                &mut ctx.left,
            )?;
        } else {
            let top_mb = &mut ctx.top[mbx];
            if mb.luma_mode != LumaMode::B {
                ctx.left.complexity[0] = 0;
                top_mb.complexity[0] = 0;
            }
            for i in 1usize..9 {
                ctx.left.complexity[i] = 0;
                top_mb.complexity[i] = 0;
            }
        }

        predict_fused::process_luma_mb_v3_inner(
            token,
            &mut ctx.luma_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_y,
            ctx.cache_y_stride,
            extra_y_rows,
            mbx,
            mby,
            mbwidth,
            &mut ctx.top_border_y,
            &mut ctx.left_border_y,
        );
        predict_fused::process_chroma_mb_v3_inner(
            token,
            &mut ctx.chroma_u_ws,
            &mut ctx.chroma_v_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_u,
            &mut ctx.cache_v,
            ctx.cache_uv_stride,
            extra_y_rows,
            mbx,
            mby,
            &mut ctx.top_border_u,
            &mut ctx.left_border_u,
            &mut ctx.top_border_v,
            &mut ctx.left_border_v,
        );

        let is_b = mb.luma_mode == LumaMode::B;
        let fp = &ctx.tables.filter[mb.segmentid as usize][is_b as usize];
        let do_subblock_filtering = is_b || (!mb.coeffs_skipped && mb.non_zero_dct);
        ctx.mb_filter_params[mbx] = MbFilterParams {
            filter_level: fp.filter_level,
            interior_limit: fp.interior_limit,
            hev_threshold: fp.hev_threshold,
            mbedge_limit: fp.mbedge_limit,
            sub_bedge_limit: fp.sub_bedge_limit,
            do_subblock_filtering,
        };

        if dither_enabled {
            ctx.mb_dither_buf[mbx] = if mb.coeffs_skipped || mb.has_nonzero_uv_ac {
                0
            } else {
                ctx.dither_amp[mb.segmentid as usize]
            };
        }
    }

    Ok(())
}

/// Fused aarch64 NEON MB-row loop: parses MB headers + residuals, runs luma +
/// chroma predict/IDCT via `#[attune(neon)]` helpers (zero per-MB dispatch),
/// and populates loop filter + dither tables inside one `#[attune(wrap)]` region.
#[archmage::attune(wrap)]
fn process_mb_row_neon(
    token: archmage::NeonToken,
    ctx: &mut DecoderContext,
    mby: usize,
    hdr: &mut VP8SliceBitReader<'_>,
    parts: &mut VP8BorrowedPartitions<'_>,
) -> Result<(), InternalDecodeError> {
    let mbwidth = usize::from(ctx.tables.mbwidth);
    let extra_y_rows = ctx.tables.extra_y_rows;
    let dither_enabled = ctx.dither_enabled;
    let p = mby % ctx.tables.num_partitions as usize;
    ctx.left = PreviousMacroBlock::default();
    let mut reader = parts.active_reader(p);

    for mbx in 0..mbwidth {
        let mb = &mut ctx.mb_row_data[mbx];
        *mb = MbRowEntry::default();

        coefficients::read_macroblock_header(
            hdr,
            &ctx.tables,
            &mut ctx.top[mbx],
            &mut ctx.left,
            mb,
        )?;

        if !mb.coeffs_skipped {
            coefficients::read_residual_data(
                &mut reader,
                mb,
                &mut ctx.coeff_blocks,
                &ctx.tables.probs_by_pos,
                &ctx.tables.dequant[mb.segmentid as usize],
                &mut ctx.top[mbx],
                &mut ctx.left,
            )?;
        } else {
            let top_mb = &mut ctx.top[mbx];
            if mb.luma_mode != LumaMode::B {
                ctx.left.complexity[0] = 0;
                top_mb.complexity[0] = 0;
            }
            for i in 1usize..9 {
                ctx.left.complexity[i] = 0;
                top_mb.complexity[i] = 0;
            }
        }

        predict_fused::process_luma_mb_neon_inner(
            token,
            &mut ctx.luma_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_y,
            ctx.cache_y_stride,
            extra_y_rows,
            mbx,
            mby,
            mbwidth,
            &mut ctx.top_border_y,
            &mut ctx.left_border_y,
        );
        predict_fused::process_chroma_mb_neon_inner(
            token,
            &mut ctx.chroma_u_ws,
            &mut ctx.chroma_v_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_u,
            &mut ctx.cache_v,
            ctx.cache_uv_stride,
            extra_y_rows,
            mbx,
            mby,
            &mut ctx.top_border_u,
            &mut ctx.left_border_u,
            &mut ctx.top_border_v,
            &mut ctx.left_border_v,
        );

        let is_b = mb.luma_mode == LumaMode::B;
        let fp = &ctx.tables.filter[mb.segmentid as usize][is_b as usize];
        let do_subblock_filtering = is_b || (!mb.coeffs_skipped && mb.non_zero_dct);
        ctx.mb_filter_params[mbx] = MbFilterParams {
            filter_level: fp.filter_level,
            interior_limit: fp.interior_limit,
            hev_threshold: fp.hev_threshold,
            mbedge_limit: fp.mbedge_limit,
            sub_bedge_limit: fp.sub_bedge_limit,
            do_subblock_filtering,
        };

        if dither_enabled {
            ctx.mb_dither_buf[mbx] = if mb.coeffs_skipped || mb.has_nonzero_uv_ac {
                0
            } else {
                ctx.dither_amp[mb.segmentid as usize]
            };
        }
    }

    Ok(())
}

/// Fused wasm32 SIMD128 MB-row loop: parses MB headers + residuals, runs luma +
/// chroma predict/IDCT via `#[attune(wasm128)]` helpers (zero per-MB dispatch),
/// and populates loop filter + dither tables inside one `#[attune(wrap)]` region.
#[archmage::attune(wrap)]
fn process_mb_row_wasm128(
    token: archmage::Wasm128Token,
    ctx: &mut DecoderContext,
    mby: usize,
    hdr: &mut VP8SliceBitReader<'_>,
    parts: &mut VP8BorrowedPartitions<'_>,
) -> Result<(), InternalDecodeError> {
    let mbwidth = usize::from(ctx.tables.mbwidth);
    let extra_y_rows = ctx.tables.extra_y_rows;
    let dither_enabled = ctx.dither_enabled;
    let p = mby % ctx.tables.num_partitions as usize;
    ctx.left = PreviousMacroBlock::default();
    let mut reader = parts.active_reader(p);

    for mbx in 0..mbwidth {
        let mb = &mut ctx.mb_row_data[mbx];
        *mb = MbRowEntry::default();

        coefficients::read_macroblock_header(
            hdr,
            &ctx.tables,
            &mut ctx.top[mbx],
            &mut ctx.left,
            mb,
        )?;

        if !mb.coeffs_skipped {
            coefficients::read_residual_data(
                &mut reader,
                mb,
                &mut ctx.coeff_blocks,
                &ctx.tables.probs_by_pos,
                &ctx.tables.dequant[mb.segmentid as usize],
                &mut ctx.top[mbx],
                &mut ctx.left,
            )?;
        } else {
            let top_mb = &mut ctx.top[mbx];
            if mb.luma_mode != LumaMode::B {
                ctx.left.complexity[0] = 0;
                top_mb.complexity[0] = 0;
            }
            for i in 1usize..9 {
                ctx.left.complexity[i] = 0;
                top_mb.complexity[i] = 0;
            }
        }

        predict_fused::process_luma_mb_wasm128_inner(
            token,
            &mut ctx.luma_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_y,
            ctx.cache_y_stride,
            extra_y_rows,
            mbx,
            mby,
            mbwidth,
            &mut ctx.top_border_y,
            &mut ctx.left_border_y,
        );
        predict_fused::process_chroma_mb_wasm128_inner(
            token,
            &mut ctx.chroma_u_ws,
            &mut ctx.chroma_v_ws,
            &mut ctx.coeff_blocks,
            mb,
            &mut ctx.cache_u,
            &mut ctx.cache_v,
            ctx.cache_uv_stride,
            extra_y_rows,
            mbx,
            mby,
            &mut ctx.top_border_u,
            &mut ctx.left_border_u,
            &mut ctx.top_border_v,
            &mut ctx.left_border_v,
        );

        let is_b = mb.luma_mode == LumaMode::B;
        let fp = &ctx.tables.filter[mb.segmentid as usize][is_b as usize];
        let do_subblock_filtering = is_b || (!mb.coeffs_skipped && mb.non_zero_dct);
        ctx.mb_filter_params[mbx] = MbFilterParams {
            filter_level: fp.filter_level,
            interior_limit: fp.interior_limit,
            hev_threshold: fp.hev_threshold,
            mbedge_limit: fp.mbedge_limit,
            sub_bedge_limit: fp.sub_bedge_limit,
            do_subblock_filtering,
        };

        if dither_enabled {
            ctx.mb_dither_buf[mbx] = if mb.coeffs_skipped || mb.has_nonzero_uv_ac {
                0
            } else {
                ctx.dither_amp[mb.segmentid as usize]
            };
        }
    }

    Ok(())
}
