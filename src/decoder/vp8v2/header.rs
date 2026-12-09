//! Frame header parsing for the v2 VP8 decoder.
//!
//! Reads the VP8 keyframe header from the bitstream and populates
//! `FrameTables` and `DecoderContext` buffers using zero-copy borrowed
//! `VP8SliceBitReader` / `VP8BorrowedPartitions` from `bit_reader.rs`.

#[allow(unused_imports)]
use whereat::{ResultAtExt, at};

use super::context::DecoderContext;
use super::tables::{DequantPair, PrecomputedFilterParams};
use crate::common::types::*;
use crate::decoder::api::DecodeError;
use crate::decoder::bit_reader::{VP8BorrowedPartitions, VP8SliceBitReader};
use crate::slice_reader::SliceReader;

impl DecoderContext {
    /// Parse the VP8 keyframe header and prepare the decoder context, copying
    /// partition bytes into `self` for streaming decoders that do not retain
    /// the input slice across calls.
    pub(crate) fn read_frame_header(
        &mut self,
        data: &[u8],
    ) -> Result<(), whereat::At<DecodeError>> {
        let (b, parts) = self.parse_header_borrowed(data).at()?;
        let part0_owned = b.data().to_vec();
        self.header_reader
            .init_with_state(part0_owned, b.into_state());
        self.partitions.init(
            parts.data.to_vec(),
            &parts.boundaries[..parts.num_partitions],
        );
        Ok(())
    }

    /// Parse the VP8 keyframe header without copying partition 0 or token
    /// partition bytes. Returns zero-copy readers borrowing from `data`.
    pub(crate) fn parse_header_borrowed<'a>(
        &mut self,
        data: &'a [u8],
    ) -> Result<(VP8SliceBitReader<'a>, VP8BorrowedPartitions<'a>), whereat::At<DecodeError>> {
        let mut r = SliceReader::new(data);

        // ---- Frame tag (3 bytes) ----
        let tag = r
            .read_u24_le()
            .map_err(|error| at!(error).at_str("read VP8 frame tag"))?;

        let keyframe = tag & 1 == 0;
        if !keyframe {
            return Err(at!(DecodeError::UnsupportedFeature(
                "Non-keyframe frames".into(),
            )));
        }

        // (tag >> 1) & 7 is 0..=7, always fits u8.
        self.tables.version = ((tag >> 1) & 7) as u8;
        self.tables.for_display = (tag >> 4) & 1 != 0;
        let first_partition_size = tag >> 5;

        // ---- Start code ----
        let mut start_code = [0u8; 3];
        r.read_exact(&mut start_code).map_err(|error| at!(error))?;
        if start_code != [0x9d, 0x01, 0x2a] {
            return Err(at!(DecodeError::Vp8MagicInvalid(start_code)));
        }

        // ---- Dimensions ----
        let w = r.read_u16_le().map_err(|error| at!(error))?;
        let h = r.read_u16_le().map_err(|error| at!(error))?;
        self.tables.width = w & 0x3FFF;
        self.tables.height = h & 0x3FFF;

        // Reject zero dimensions (no valid WebP has 0×0 or 0×N pixels)
        if self.tables.width == 0 || self.tables.height == 0 {
            return Err(at!(DecodeError::ImageTooLarge));
        }

        // WebP spec limit: 16383×16383
        if self.tables.width > 16383 || self.tables.height > 16383 {
            return Err(at!(DecodeError::ImageTooLarge));
        }

        self.tables.mbwidth = self.tables.width.div_ceil(16);
        self.tables.mbheight = self.tables.height.div_ceil(16);

        // Overflow-safe macroblock count check.
        // Max valid: ceil(16383/16) * ceil(16383/16) = 1024 * 1024 = 1_048_576
        let mb_count = u32::from(self.tables.mbwidth)
            .checked_mul(u32::from(self.tables.mbheight))
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        // Sanity bound: ~1M macroblocks for 16383×16383
        if mb_count > 1024 * 1024 {
            return Err(at!(DecodeError::ImageTooLarge));
        }

        // ---- Borrow partition 0 slice directly (zero-copy) ----
        // first_partition_size is at most 19 bits (u24 >> 5), always fits usize.
        let size = first_partition_size as usize;
        let part0_start = r.position() as usize;
        let part0_end = part0_start
            .checked_add(size)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| at!(DecodeError::BitStreamError))?;
        let mut b = VP8SliceBitReader::new(&data[part0_start..part0_end])
            .at_named("initialize VP8 header partition")?;
        let token_rest = &data[part0_end..];

        // ---- Color space & pixel type ----
        let color_space = b.read_literal(1);
        self.tables.pixel_type = b.read_literal(1);
        if color_space != 0 {
            return Err(at!(DecodeError::ColorSpaceInvalid(color_space)));
        }

        // ---- Segments ----
        self.tables.segments_enabled = b.read_flag();
        if self.tables.segments_enabled {
            self.read_segment_updates(&mut b)?;
        }

        // ---- Filter parameters ----
        self.tables.filter_type = b.read_flag();
        self.tables.filter_level = b.read_literal(6);
        self.tables.sharpness_level = b.read_literal(3);

        self.tables.loop_filter_adjustments_enabled = b.read_flag();
        if self.tables.loop_filter_adjustments_enabled {
            self.read_loop_filter_adjustments(&mut b)?;
        }

        // ---- Partitions ----
        // read_literal(2) returns 0..=3, so num_partitions is 1, 2, 4, or 8.
        let num_partitions = 1usize << (b.read_literal(2) as usize);
        b.check(()).map_err(|e| at!(DecodeError::from(e)))?;
        debug_assert!(num_partitions <= 8);
        self.tables.num_partitions = num_partitions as u8;

        // Determine extra cache rows from filter settings
        self.tables.extra_y_rows = if self.tables.filter_level == 0 {
            0
        } else if self.tables.filter_type {
            2 // simple filter
        } else {
            8 // normal filter
        };

        // ---- Size buffers ----
        self.ensure_capacity(
            self.tables.mbwidth,
            self.tables.mbheight,
            self.tables.extra_y_rows,
        )
        .at()?;

        // ---- Initialize borrowed token partitions (zero-copy) ----
        let parts = Self::init_partitions_borrowed(token_rest, num_partitions)
            .at_named("initialize VP8 token partitions")?;

        // ---- Quantization ----
        self.read_quantization_indices(&mut b)?;

        // ---- Refresh entropy probs ----
        let _ = b.read_literal(1);

        // ---- Token probabilities ----
        self.update_token_probabilities(&mut b)?;
        self.populate_probs_by_position();

        // ---- Skip coefficient flag ----
        let mb_no_skip_coeff = b.read_literal(1);
        self.tables.prob_skip_false = if mb_no_skip_coeff == 1 {
            Some(b.read_literal(8))
        } else {
            None
        };
        b.check(()).map_err(|e| at!(DecodeError::from(e)))?;

        // ---- Precompute filter parameters ----
        self.precompute_filter_params();

        // ---- Initialize chroma dithering ----
        if self.dither_strength > 0 {
            let (enabled, amps) = crate::decoder::dither::init_dither_amplitudes(
                &self.tables.uv_quant_indices,
                self.dither_strength,
            );
            self.dither_enabled = enabled;
            self.dither_amp = amps;
            self.dither_rg = crate::decoder::dither::VP8Random::new();
        } else {
            self.dither_enabled = false;
            self.dither_amp = [0; MAX_SEGMENTS];
        }

        Ok((b, parts))
    }

    fn read_segment_updates(
        &mut self,
        b: &mut VP8SliceBitReader<'_>,
    ) -> Result<(), whereat::At<DecodeError>> {
        self.tables.segments_update_map = b.read_flag();
        let update_segment_feature_data = b.read_flag();

        if update_segment_feature_data {
            let segment_feature_mode = b.read_flag();

            for i in 0..MAX_SEGMENTS {
                self.tables.segment_delta_values[i] = !segment_feature_mode;
            }

            for i in 0..MAX_SEGMENTS {
                // 7-bit signed value: -127..=127, fits i8.
                self.tables.segment_quantizer_level[i] = b.read_optional_signed_value(7) as i8;
            }

            for i in 0..MAX_SEGMENTS {
                // 6-bit signed value: -63..=63, fits i8.
                self.tables.segment_loopfilter_level[i] = b.read_optional_signed_value(6) as i8;
            }
        }

        if self.tables.segments_update_map {
            for i in 0..3 {
                let update = b.read_flag();
                self.tables.segment_tree_probs[i] = if update { b.read_literal(8) } else { 255 };
            }
        }

        b.check(()).map_err(|e| at!(DecodeError::from(e)))
    }

    fn read_loop_filter_adjustments(
        &mut self,
        b: &mut VP8SliceBitReader<'_>,
    ) -> Result<(), whereat::At<DecodeError>> {
        if b.read_flag() {
            for i in 0..4 {
                self.tables.ref_delta[i] = b.read_optional_signed_value(6);
            }
            for i in 0..4 {
                self.tables.mode_delta[i] = b.read_optional_signed_value(6);
            }
        }

        b.check(()).map_err(|e| at!(DecodeError::from(e)))
    }

    fn init_partitions_borrowed<'a>(
        rem: &'a [u8],
        n: usize,
    ) -> Result<VP8BorrowedPartitions<'a>, whereat::At<DecodeError>> {
        use byteorder_lite::{ByteOrder, LittleEndian};

        let mut boundaries = [(0usize, 0usize); 8];
        let size_table_bytes = if n > 1 { 3 * (n - 1) } else { 0 };
        if size_table_bytes > rem.len() {
            return Err(at!(DecodeError::BitStreamError));
        }
        let (size_table, part_data) = rem.split_at(size_table_bytes);
        let mut offset = 0usize;

        for (i, s) in size_table.as_chunks::<3>().0.iter().enumerate() {
            let size = LittleEndian::read_u24(s) as usize;
            if size > part_data.len() - offset {
                return Err(at!(DecodeError::BitStreamError));
            }
            boundaries[i] = (offset, size);
            offset += size;
        }

        let last_size = part_data.len() - offset;
        if last_size == 0 {
            return Err(at!(DecodeError::BitStreamError));
        }
        boundaries[n - 1] = (offset, last_size);

        Ok(VP8BorrowedPartitions::init_from_slice(
            part_data,
            &boundaries[..n],
        ))
    }

    fn read_quantization_indices(
        &mut self,
        b: &mut VP8SliceBitReader<'_>,
    ) -> Result<(), whereat::At<DecodeError>> {
        fn dc_quant(index: i32) -> i16 {
            DC_QUANT[index.clamp(0, 127) as usize]
        }
        fn ac_quant(index: i32) -> i16 {
            AC_QUANT[index.clamp(0, 127) as usize]
        }

        let yac_abs = b.read_literal(7);
        let ydc_delta = b.read_optional_signed_value(4);
        let y2dc_delta = b.read_optional_signed_value(4);
        let y2ac_delta = b.read_optional_signed_value(4);
        let uvdc_delta = b.read_optional_signed_value(4);
        let uvac_delta = b.read_optional_signed_value(4);

        let n = if self.tables.segments_enabled {
            MAX_SEGMENTS
        } else {
            1
        };

        for i in 0..n {
            let base = i32::from(if self.tables.segments_enabled {
                if self.tables.segment_delta_values[i] {
                    i16::from(self.tables.segment_quantizer_level[i]) + i16::from(yac_abs)
                } else {
                    i16::from(self.tables.segment_quantizer_level[i])
                }
            } else {
                i16::from(yac_abs)
            });

            let ydc = dc_quant(base + ydc_delta);
            let yac = ac_quant(base);

            let y2dc = dc_quant(base + y2dc_delta) * 2;
            // Y2 AC uses libwebp's dedicated `kAcTable2` lookup, not `kAcTable * 155/100`.
            // Encoder side updated in #24; both must move together to keep the
            // round-trip bit-exact (and to produce libwebp-compatible files).
            // Table lives in `common::types` (already glob-imported at line 15).
            let y2ac_idx = (base + y2ac_delta).clamp(0, 127) as usize;
            let y2ac = VP8_AC_TABLE2[y2ac_idx] as i16;

            let mut uvdc = dc_quant(base + uvdc_delta);
            if uvdc > 132 {
                uvdc = 132;
            }
            let uvac = ac_quant(base + uvac_delta);

            // Plane indices: 0 = Y, 1 = Y2, 2 = UV
            self.tables.dequant[i][0] = DequantPair { dc: ydc, ac: yac };
            self.tables.dequant[i][1] = DequantPair { dc: y2dc, ac: y2ac };
            self.tables.dequant[i][2] = DequantPair { dc: uvdc, ac: uvac };

            // Store UV AC quantizer index for dithering amplitude computation
            self.tables.uv_quant_indices[i] = base + uvac_delta;
        }

        b.check(()).map_err(|e| at!(DecodeError::from(e)))
    }

    fn update_token_probabilities(
        &mut self,
        b: &mut VP8SliceBitReader<'_>,
    ) -> Result<(), whereat::At<DecodeError>> {
        // Start from the default probabilities on each frame
        // (matching v1 which initializes from COEFF_PROBS at construction)
        let mut probs = COEFF_PROBS;

        for (i, is) in COEFF_UPDATE_PROBS.iter().enumerate() {
            for (j, js) in is.iter().enumerate() {
                for (k, ks) in js.iter().enumerate() {
                    for (t, &update_prob) in ks.iter().enumerate().take(NUM_DCT_TOKENS - 1) {
                        if b.read_bool(update_prob) {
                            probs[i][j][k][t] = b.read_literal(8);
                        }
                    }
                }
            }
        }

        // Populate position-indexed probability table directly.
        // Maps coefficient position -> band -> flat u8 probs.
        let out = &mut *self.tables.probs_by_pos;
        for (plane_idx, plane_probs) in probs.iter().enumerate() {
            for pos in 0..17 {
                let band = if pos < 16 {
                    // COEFF_BANDS values are 0..=7, always fits usize.
                    COEFF_BANDS[pos] as usize
                } else {
                    7
                };
                for (ctx, ctx_probs) in plane_probs[band].iter().enumerate() {
                    out[plane_idx][pos][ctx].copy_from_slice(&ctx_probs[..11]);
                }
            }
        }

        b.check(()).map_err(|e| at!(DecodeError::from(e)))
    }

    fn populate_probs_by_position(&mut self) {
        // Already done inline in update_token_probabilities for v2,
        // since we store flat u8 probs rather than TreeNode arrays.
        // This is a no-op but kept for API symmetry with v1.
    }

    fn precompute_filter_params(&mut self) {
        let base_filter_level = i32::from(self.tables.filter_level);

        for seg_id in 0..MAX_SEGMENTS {
            for is_b in 0..2u8 {
                let mut filter_level = base_filter_level;

                if filter_level == 0 {
                    self.tables.filter[seg_id][is_b as usize] = PrecomputedFilterParams::default();
                    continue;
                }

                if self.tables.segments_enabled {
                    if self.tables.segment_delta_values[seg_id] {
                        filter_level += i32::from(self.tables.segment_loopfilter_level[seg_id]);
                    } else {
                        filter_level = i32::from(self.tables.segment_loopfilter_level[seg_id]);
                    }
                }

                filter_level = filter_level.clamp(0, 63);

                if self.tables.loop_filter_adjustments_enabled {
                    filter_level += self.tables.ref_delta[0];
                    if is_b != 0 {
                        filter_level += self.tables.mode_delta[0];
                    }
                }

                // Clamped to 0..=63, always fits u8.
                let filter_level = filter_level.clamp(0, 63) as u8;

                // Interior limit
                let mut interior_limit = filter_level;
                if self.tables.sharpness_level > 0 {
                    interior_limit >>= if self.tables.sharpness_level > 4 {
                        2
                    } else {
                        1
                    };
                    if interior_limit > 9 - self.tables.sharpness_level {
                        interior_limit = 9 - self.tables.sharpness_level;
                    }
                }
                if interior_limit == 0 {
                    interior_limit = 1;
                }

                // HEV threshold
                let hev_threshold = if filter_level >= 40 {
                    2
                } else if filter_level >= 15 {
                    1
                } else {
                    0
                };

                let mbedge_limit = (filter_level + 2) * 2 + interior_limit;
                let sub_bedge_limit = (filter_level * 2) + interior_limit;

                self.tables.filter[seg_id][is_b as usize] = PrecomputedFilterParams {
                    filter_level,
                    interior_limit,
                    hev_threshold,
                    mbedge_limit,
                    sub_bedge_limit,
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    /// Build a minimal VP8 keyframe bitstream for testing header parsing.
    ///
    /// Frame tag: keyframe (bit 0 = 0), version 0, for_display, first_partition_size.
    /// Start code: [0x9D, 0x01, 0x2A].
    /// Dimensions: width, height (LE u16, no scaling bits).
    /// Partition 0 data: `part0_len` bytes of filler (0x80 = neutral probs).
    fn build_vp8_frame(width: u16, height: u16, part0_len: usize) -> Vec<u8> {
        let mut data = Vec::new();

        // Frame tag: keyframe=0, version=0, for_display=1, first_partition_size=part0_len
        let tag: u32 = (part0_len as u32) << 5 | (1 << 4); // for_display=1, keyframe=0
        data.push((tag & 0xFF) as u8);
        data.push(((tag >> 8) & 0xFF) as u8);
        data.push(((tag >> 16) & 0xFF) as u8);

        // Start code
        data.extend_from_slice(&[0x9D, 0x01, 0x2A]);

        // Dimensions (LE u16)
        data.extend_from_slice(&width.to_le_bytes());
        data.extend_from_slice(&height.to_le_bytes());

        // Partition 0 data: fill with 0x80 (neutral boolean decoder state)
        data.extend(core::iter::repeat(0x80).take(part0_len));

        // Token partition data (at least 1 byte for the last partition)
        data.push(0x00);

        data
    }

    #[test]
    fn reject_zero_width() {
        let data = build_vp8_frame(0, 100, 32);
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "width=0 should be rejected");
    }

    #[test]
    fn reject_zero_height() {
        let data = build_vp8_frame(100, 0, 32);
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "height=0 should be rejected");
    }

    #[test]
    fn reject_zero_dimensions() {
        let data = build_vp8_frame(0, 0, 32);
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "0x0 should be rejected");
    }

    #[test]
    fn accept_max_dimensions() {
        // 16383×16383 is the WebP spec max — should parse without error
        // (it will fail later during partition parsing since our test data
        // doesn't contain valid partition data, but the dimension check passes)
        let data = build_vp8_frame(16383, 16383, 64);
        let mut ctx = DecoderContext::new();
        // This may fail during partition init (not enough data), but must
        // NOT fail on the dimension check itself.
        let result = ctx.read_frame_header(&data);
        // We expect a partition/bitstream error, not ImageTooLarge
        if let Err(e) = &result {
            let msg = alloc::format!("{e}");
            assert!(
                !msg.contains("too large"),
                "16383x16383 should not be rejected as too large, got: {msg}"
            );
        }
    }

    #[test]
    fn reject_truncated_partition() {
        // Build a frame that claims a large partition 0 but doesn't have the data
        let mut data = Vec::new();
        let part0_len: u32 = 10000; // claim 10000 bytes of partition 0 data

        // Frame tag
        let tag: u32 = part0_len << 5 | (1 << 4);
        data.push((tag & 0xFF) as u8);
        data.push(((tag >> 8) & 0xFF) as u8);
        data.push(((tag >> 16) & 0xFF) as u8);

        // Start code
        data.extend_from_slice(&[0x9D, 0x01, 0x2A]);

        // Valid dimensions
        data.extend_from_slice(&100u16.to_le_bytes());
        data.extend_from_slice(&100u16.to_le_bytes());

        // Only provide 10 bytes of partition data (much less than claimed 10000)
        data.extend_from_slice(&[0x80; 10]);

        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "truncated partition 0 should be rejected");
    }

    #[test]
    fn reject_truncated_multi_partition() {
        // Build a frame where multi-partition size table claims more data than exists.
        // We need to get past header parsing far enough to reach init_partitions.
        // The simplest approach: build a valid-ish header with a small partition 0,
        // then corrupt the token partition sizes.

        let part0_len = 4usize; // very short partition 0

        let mut data = Vec::new();

        // Frame tag
        let tag: u32 = (part0_len as u32) << 5 | (1 << 4);
        data.push((tag & 0xFF) as u8);
        data.push(((tag >> 8) & 0xFF) as u8);
        data.push(((tag >> 16) & 0xFF) as u8);

        // Start code
        data.extend_from_slice(&[0x9D, 0x01, 0x2A]);

        // 2×2 image
        data.extend_from_slice(&2u16.to_le_bytes());
        data.extend_from_slice(&2u16.to_le_bytes());

        // Partition 0 data: 4 bytes that set num_partitions > 1.
        // The boolean decoder will read these. With carefully chosen bytes,
        // we can set num_partitions=2 (read_literal(2) returns 1 => 1<<1=2).
        // However, getting the exact byte values right is complex because the
        // boolean decoder's state depends on prior reads. Instead, just provide
        // minimal data and expect a bitstream error somewhere.
        data.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);

        // No more data for token partitions — should fail
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        // Should fail with some error (bitstream or partition truncation)
        assert!(
            result.is_err(),
            "frame with insufficient partition data should fail"
        );
    }

    #[test]
    fn reject_empty_data() {
        let data: &[u8] = &[];
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(data);
        assert!(result.is_err(), "empty data should be rejected");
    }

    #[test]
    fn reject_too_short_for_frame_tag() {
        let data: &[u8] = &[0x00, 0x00]; // only 2 bytes, need 3 for frame tag
        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(data);
        assert!(result.is_err(), "2-byte data should be rejected");
    }

    #[test]
    fn reject_bad_start_code() {
        let mut data = Vec::new();
        // Frame tag (keyframe, version 0, partition_size=1)
        let tag: u32 = 1u32 << 5 | (1 << 4);
        data.push((tag & 0xFF) as u8);
        data.push(((tag >> 8) & 0xFF) as u8);
        data.push(((tag >> 16) & 0xFF) as u8);
        // Bad start code
        data.extend_from_slice(&[0x00, 0x00, 0x00]);
        data.extend_from_slice(&100u16.to_le_bytes());
        data.extend_from_slice(&100u16.to_le_bytes());
        data.extend_from_slice(&[0x80; 32]);

        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "bad start code should be rejected");
    }

    #[test]
    fn reject_non_keyframe() {
        // Frame tag with keyframe bit = 1 (non-keyframe)
        let mut data = vec![0x01u8, 0x00, 0x00]; // bit 0 = 1 = non-keyframe
        data.extend_from_slice(&[0x9D, 0x01, 0x2A]);
        data.extend_from_slice(&100u16.to_le_bytes());
        data.extend_from_slice(&100u16.to_le_bytes());
        data.extend_from_slice(&[0x80; 32]);

        let mut ctx = DecoderContext::new();
        let result = ctx.read_frame_header(&data);
        assert!(result.is_err(), "non-keyframe should be rejected");
    }
}
