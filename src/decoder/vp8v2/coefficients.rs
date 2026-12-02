//! Coefficient reading, dequantization, and macroblock header parsing for
//! the v2 VP8 decoder.
//!
//! All functions are free-standing (no `self`) and operate on explicit
//! parameters. The hot `read_coefficients` and `get_large_value` functions
//! are `#[inline(never)]` (and `#[attune(v3, inline(never))]` on x86-64 V3
//! for `lzcnt` + BMI2 `shrx`/`shlx`) to prevent BTB aliasing from repeated
//! inlining while keeping hot bool-decoder state in local CPU registers.

use super::MbRowEntry;
use super::context::PreviousMacroBlock;
use super::tables::{DequantPair, FrameTables};
use crate::common::prediction::{MB_COEFF_SIZE, coeff_block_i16};
use crate::common::transform;
use crate::common::types::*;
use crate::decoder::bit_reader::{ActivePartitionReader, VP8SliceBitReader};
use crate::decoder::internal_error::InternalDecodeError;

// ---- Zigzag scan order (same as common::types::ZIGZAG) ----
const ZIGZAG: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

// ---- Extra-value probability tables (category 3-6) ----
// Indexed starting at category offset 2 (cats 3..6 use indices 2..6)
const PROB_DCT_CAT: [[u8; 12]; 6] = [
    [159, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [165, 145, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [173, 148, 140, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [176, 155, 140, 135, 0, 0, 0, 0, 0, 0, 0, 0],
    [180, 157, 141, 134, 130, 0, 0, 0, 0, 0, 0, 0],
    [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0],
];

/// Lengths of extra-value probability sequences for categories 3..6.
const CAT_LENGTHS: [usize; 4] = [3, 4, 5, 11];

// ============================================================================
// Coefficient parsing (hot path)
// ============================================================================

macro_rules! get_large_value_body {
    ($reader:expr, $prob:expr) => {{
        let mut br = $reader.copy_local();
        let v = if !br.get_bit_bool($prob[6]) {
            if !br.get_bit_bool($prob[7]) {
                // Cat 1: value 5 or 6
                5 + br.get_bit_val(159)
            } else {
                // Cat 2: value 7..10
                7 + 2 * br.get_bit_val(165) + br.get_bit_val(145)
            }
        } else {
            // Categories 3-6
            let bit1 = br.get_bit_val($prob[8]);
            let bit0 = br.get_bit_val($prob[9 + bit1 as usize]);
            let cat = (2 * bit1 + bit0) as usize;

            let cat_probs = &PROB_DCT_CAT[2 + cat];
            let cat_len = CAT_LENGTHS[cat];
            let mut extra = 0i32;
            for &p in cat_probs.iter().take(cat_len) {
                extra = extra + extra + br.get_bit_val(p);
            }
            3 + (8 << cat) + extra
        };
        $reader.commit_local(&br);
        v
    }};
}

macro_rules! read_coefficients_body {
    ($reader:expr, $output:expr, $probs:expr, $first:expr, $complexity:expr, $dq:expr, $call_large:expr) => {{
        debug_assert!($complexity <= 2);

        let dq_dc = i32::from($dq.dc);
        let dq_ac = i32::from($dq.ac);
        let mut br = $reader.copy_local();

        let mut n = $first;
        let mut prob = &$probs[n][$complexity];

        while n < 16 {
            // Is there a non-zero coefficient at this position?
            if !br.get_bit_bool(prob[0]) {
                $reader.commit_local(&br);
                return n;
            }

            // Skip zero-run: advance past zero coefficients
            while !br.get_bit_bool(prob[1]) {
                n += 1;
                if n >= 16 {
                    $reader.commit_local(&br);
                    return 16;
                }
                prob = &$probs[n][0]; // context 0 = preceded by zero
            }

            let v: i32;
            let next_ctx: usize;

            if !br.get_bit_bool(prob[2]) {
                // DCT_1: value is 1
                v = 1;
                next_ctx = 1;
            } else {
                if !br.get_bit_bool(prob[3]) {
                    if !br.get_bit_bool(prob[4]) {
                        // DCT_2
                        v = 2;
                    } else {
                        // DCT_3 or DCT_4 (branchless)
                        v = 3 + br.get_bit_val(prob[5]);
                    }
                } else {
                    // Large value (categories 1-6)
                    $reader.commit_local(&br);
                    v = ($call_large)($reader, prob);
                    br = $reader.copy_local();
                }
                next_ctx = 2;
            }

            // Branchless sign reading (VP8GetSigned) + dequantize.
            // Per RFC 6386 §14.4, valid VP8 dequantized coefficients fit in
            // signed 16-bit (`i16`); truncating via `as i16` matches libwebp's
            // `int16_t` storage and stays panic-free on adversarial streams.
            let dq_val = if n == 0 { dq_dc } else { dq_ac };
            $output[ZIGZAG[n] as usize] = (br.get_signed(v) * dq_val) as i16;

            n += 1;
            if n < 16 {
                prob = &$probs[n][next_ctx];
            }
        }

        $reader.commit_local(&br);
        16
    }};
}

/// Decode large coefficient values (categories 1-6), generic fallback.
#[inline(never)]
fn get_large_value_generic(reader: &mut ActivePartitionReader<'_>, prob: &[u8; 11]) -> i32 {
    get_large_value_body!(reader, prob)
}

/// Read and dequantize DCT coefficients for one 4x4 block (generic / NEON / Wasm).
/// Returns the position of the last non-zero coefficient plus one (`first..=16`).
#[inline(never)]
fn read_coefficients_generic(
    reader: &mut ActivePartitionReader<'_>,
    output: &mut [i16; 16],
    probs: &[[[u8; 11]; 3]; 17],
    first: usize,
    complexity: usize,
    dq: DequantPair,
) -> usize {
    read_coefficients_body!(
        reader,
        output,
        probs,
        first,
        complexity,
        dq,
        get_large_value_generic
    )
}

/// Decode large coefficient values (x86-64 V3: `lzcnt` + BMI2 `shrx`/`shlx`).
#[cfg(target_arch = "x86_64")]
#[archmage::attune(v3, inline(never))]
fn get_large_value_v3(
    _token: archmage::X64V3Token,
    reader: &mut ActivePartitionReader<'_>,
    prob: &[u8; 11],
) -> i32 {
    get_large_value_body!(reader, prob)
}

/// Read and dequantize DCT coefficients for one 4x4 block (x86-64 V3:
/// `lzcnt` + BMI2 `shrx`/`shlx`, single non-inlined copy to prevent BTB aliasing).
#[cfg(target_arch = "x86_64")]
#[archmage::attune(v3, inline(never))]
fn read_coefficients_v3(
    token: archmage::X64V3Token,
    reader: &mut ActivePartitionReader<'_>,
    output: &mut [i16; 16],
    probs: &[[[u8; 11]; 3]; 17],
    first: usize,
    complexity: usize,
    dq: DequantPair,
) -> usize {
    read_coefficients_body!(reader, output, probs, first, complexity, dq, |r, p| {
        get_large_value_v3(token, r, p)
    })
}

/// Map `(nz, dc_nonzero)` to a 2-bit transform code matching libwebp's `NzCodeBits`:
/// - `0` = all zero (skip IDCT)
/// - `1` = DC-only (`nz <= 1` and `block[0] != 0`)
/// - `2` = AC3 (`nz <= 3`, only indices `0, 1, 4` touched)
/// - `3` = full 4×4 IDCT (`nz > 3`)
#[inline(always)]
fn nz_code(nz: usize, dc_nonzero: bool) -> u32 {
    if nz > 3 {
        3
    } else if nz > 1 {
        2
    } else {
        u32::from(dc_nonzero)
    }
}

// ============================================================================
// Residual data parsing (per macroblock)
// ============================================================================

macro_rules! read_residual_data_body {
    ($reader:expr, $mb:expr, $coeff_blocks:expr, $probs:expr, $dequant:expr, $top:expr, $left:expr, $read_fn:expr) => {{
        const PLANE_Y1: usize = 0; // Plane::YCoeff1
        const PLANE_Y2: usize = 1; // Plane::Y2
        const PLANE_CHROMA: usize = 2; // Plane::Chroma
        const PLANE_Y0: usize = 3; // Plane::YCoeff0

        let has_y2 = $mb.luma_mode != LumaMode::B;

        let (y_plane, first_y) = if has_y2 {
            // ---- Y2 block (Walsh-Hadamard coefficients) ----
            let complexity = $top.complexity[0] + $left.complexity[0];
            let mut dc = [0i16; 16];
            let y2_nz = ($read_fn)(
                $reader,
                &mut dc,
                &$probs[PLANE_Y2],
                0,
                complexity as usize,
                $dequant[1],
            );

            let ctx = u8::from(y2_nz > 0);
            $left.complexity[0] = ctx;
            $top.complexity[0] = ctx;

            if y2_nz > 1 {
                transform::iwht4x4_i16(&dc, $coeff_blocks);
            } else if y2_nz == 1 {
                let dc0 = ((i32::from(dc[0]) + 3) >> 3) as i16;
                if dc0 != 0 {
                    for k in 0..16 {
                        $coeff_blocks[16 * k] = dc0;
                    }
                }
            }

            (PLANE_Y1, 1usize)
        } else {
            (PLANE_Y0, 0usize)
        };

        // ---- 16 Y sub-blocks ----
        let y_probs = &$probs[y_plane];
        let y_dq = $dequant[0];
        let mut nz_y = 0u32;
        for y in 0usize..4 {
            let mut left_ctx = $left.complexity[y + 1];
            for x in 0usize..4 {
                let i = x + y * 4;
                let complexity = $top.complexity[x + 1] + left_ctx;

                let block = coeff_block_i16($coeff_blocks, i);
                let nz = ($read_fn)($reader, block, y_probs, first_y, complexity as usize, y_dq);

                let code = nz_code(nz, block[0] != 0);
                nz_y |= code << (2 * i);

                let c = u8::from(nz > first_y);
                left_ctx = c;
                $top.complexity[x + 1] = c;
            }
            $left.complexity[y + 1] = left_ctx;
        }

        // ---- 8 chroma sub-blocks (4 U + 4 V) ----
        let chroma_probs = &$probs[PLANE_CHROMA];
        let uv_dq = $dequant[2];
        let mut nz_uv = 0u16;

        for &j in &[5usize, 7usize] {
            let base_idx = if j == 5 { 0usize } else { 4usize };
            for y in 0usize..2 {
                let mut left_ctx = $left.complexity[y + j];
                for x in 0usize..2 {
                    let sub = base_idx + x + y * 2;
                    let i = 16 + sub;
                    let complexity = $top.complexity[x + j] + left_ctx;

                    let block = coeff_block_i16($coeff_blocks, i);
                    let nz =
                        ($read_fn)($reader, block, chroma_probs, 0, complexity as usize, uv_dq);

                    let code = nz_code(nz, block[0] != 0);
                    nz_uv |= (code as u16) << (2 * sub);

                    let c = u8::from(nz > 0);
                    left_ctx = c;
                    $top.complexity[x + j] = c;
                }
                $left.complexity[y + j] = left_ctx;
            }
        }

        $mb.nz_y = nz_y;
        $mb.nz_uv = nz_uv;
        $mb.non_zero_dct = (nz_y | u32::from(nz_uv)) != 0;
        // Any UV block with code >= 2 (bit 1 set in its 2-bit pair) has UV AC
        // coefficients — matches libwebp's `(non_zero_uv & 0xaaaa) != 0`.
        $mb.has_nonzero_uv_ac = (nz_uv & 0xAAAA) != 0;

        if $reader.is_eof() {
            return Err(InternalDecodeError::BitStreamError);
        }

        Ok(())
    }};
}

/// Read all DCT coefficients for a macroblock (generic / NEON / Wasm).
pub(super) fn read_residual_data(
    reader: &mut ActivePartitionReader<'_>,
    mb: &mut MbRowEntry,
    coeff_blocks: &mut [i16; MB_COEFF_SIZE],
    probs: &[[[[u8; 11]; 3]; 17]; 4],
    dequant: &[DequantPair; 3],
    top: &mut PreviousMacroBlock,
    left: &mut PreviousMacroBlock,
) -> Result<(), InternalDecodeError> {
    read_residual_data_body!(
        reader,
        mb,
        coeff_blocks,
        probs,
        dequant,
        top,
        left,
        read_coefficients_generic
    )
}

/// Read all DCT coefficients for a macroblock (x86-64 V3: calls `read_coefficients_v3`).
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
#[allow(clippy::too_many_arguments)]
pub(super) fn read_residual_data_v3(
    token: archmage::X64V3Token,
    reader: &mut ActivePartitionReader<'_>,
    mb: &mut MbRowEntry,
    coeff_blocks: &mut [i16; MB_COEFF_SIZE],
    probs: &[[[[u8; 11]; 3]; 17]; 4],
    dequant: &[DequantPair; 3],
    top: &mut PreviousMacroBlock,
    left: &mut PreviousMacroBlock,
) -> Result<(), InternalDecodeError> {
    read_residual_data_body!(
        reader,
        mb,
        coeff_blocks,
        probs,
        dequant,
        top,
        left,
        |r, out, p, f, c, dq| read_coefficients_v3(token, r, out, p, f, c, dq)
    )
}

// ============================================================================
// Macroblock header parsing
// ============================================================================

#[inline(always)]
fn read_segment_id(b: &mut VP8SliceBitReader<'_>, probs: &[u8; 3]) -> u8 {
    if !b.read_bool(probs[0]) {
        if !b.read_bool(probs[1]) { 0 } else { 1 }
    } else if !b.read_bool(probs[2]) {
        2
    } else {
        3
    }
}

#[inline(always)]
fn read_ymode(b: &mut VP8SliceBitReader<'_>) -> Result<LumaMode, InternalDecodeError> {
    if !b.read_bool(145) {
        Ok(LumaMode::B)
    } else if !b.read_bool(156) {
        if !b.read_bool(163) {
            Ok(LumaMode::DC)
        } else {
            Ok(LumaMode::V)
        }
    } else if !b.read_bool(128) {
        Ok(LumaMode::H)
    } else {
        Ok(LumaMode::TM)
    }
}

#[inline(always)]
fn read_uvmode(b: &mut VP8SliceBitReader<'_>) -> Result<ChromaMode, InternalDecodeError> {
    if !b.read_bool(142) {
        Ok(ChromaMode::DC)
    } else if !b.read_bool(114) {
        Ok(ChromaMode::V)
    } else if !b.read_bool(183) {
        Ok(ChromaMode::H)
    } else {
        Ok(ChromaMode::TM)
    }
}

#[inline(always)]
fn read_bmode(
    b: &mut VP8SliceBitReader<'_>,
    probs: &[Prob; 9],
) -> Result<IntraMode, InternalDecodeError> {
    let mode = if !b.read_bool(probs[0]) {
        IntraMode::DC
    } else if !b.read_bool(probs[1]) {
        IntraMode::TM
    } else if !b.read_bool(probs[2]) {
        IntraMode::VE
    } else if !b.read_bool(probs[3]) {
        if !b.read_bool(probs[4]) {
            IntraMode::HE
        } else if !b.read_bool(probs[5]) {
            IntraMode::RD
        } else {
            IntraMode::VR
        }
    } else if !b.read_bool(probs[6]) {
        IntraMode::LD
    } else if !b.read_bool(probs[7]) {
        IntraMode::VL
    } else if !b.read_bool(probs[8]) {
        IntraMode::HD
    } else {
        IntraMode::HU
    };
    Ok(mode)
}

/// Read the macroblock header from partition 0 (mode data).
/// Marked `#[inline(always)]` so it inherits V3 (`lzcnt` + BMI2) inside `process_mb_row_v3`.
#[inline(always)]
pub(super) fn read_macroblock_header(
    b: &mut VP8SliceBitReader<'_>,
    tables: &FrameTables,
    top: &mut PreviousMacroBlock,
    left: &mut PreviousMacroBlock,
    mb: &mut MbRowEntry,
) -> Result<(), InternalDecodeError> {
    // ---- Segment ID ----
    if tables.segments_enabled && tables.segments_update_map {
        mb.segmentid = read_segment_id(b, &tables.segment_tree_probs);
    }

    // ---- Skip flag ----
    mb.coeffs_skipped = if let Some(prob) = tables.prob_skip_false {
        b.read_bool(prob)
    } else {
        false
    };

    // ---- Luma mode ----
    mb.luma_mode = read_ymode(b)?;

    // ---- B-prediction sub-modes or broadcast ----
    match mb.luma_mode.into_intra() {
        None => {
            for y in 0usize..4 {
                for x in 0usize..4 {
                    let top_mode = top.bpred[x];
                    let left_mode = left.bpred[y];
                    let bmode = read_bmode(
                        b,
                        &KEYFRAME_BPRED_MODE_PROBS[top_mode as usize][left_mode as usize],
                    )?;
                    mb.bpred[x + y * 4] = bmode;
                    top.bpred[x] = bmode;
                    left.bpred[y] = bmode;
                }
            }
        }
        Some(mode) => {
            for i in 0usize..4 {
                mb.bpred[12 + i] = mode;
                left.bpred[i] = mode;
            }
        }
    }

    // ---- Chroma mode ----
    mb.chroma_mode = read_uvmode(b)?;

    // Store bottom row of bpred for the next row's top context
    top.bpred = [mb.bpred[12], mb.bpred[13], mb.bpred[14], mb.bpred[15]];

    // ---- Check for EOF ----
    b.check(())?;

    Ok(())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::bit_reader::VP8Partitions;
    use alloc::vec;

    fn make_reader_parts(data: &[u8]) -> VP8Partitions {
        let mut parts = VP8Partitions::new();
        let boundaries = [(0, data.len())];
        parts.init(data.to_vec(), &boundaries);
        parts
    }

    #[test]
    fn zigzag_matches_common() {
        assert_eq!(ZIGZAG, crate::common::types::ZIGZAG);
    }

    #[test]
    fn prob_dct_cat_matches_common() {
        assert_eq!(PROB_DCT_CAT, crate::common::types::PROB_DCT_CAT);
    }

    #[test]
    fn read_coefficients_all_zero() {
        let data = vec![0u8; 64];
        let mut parts = make_reader_parts(&data);
        let mut reader = parts.active_reader(0);

        let mut output = [0i16; 16];
        let probs = [[[0u8; 11]; 3]; 17];
        let dq = DequantPair { dc: 10, ac: 20 };

        let nz = read_coefficients_generic(&mut reader, &mut output, &probs, 0, 0, dq);

        assert_eq!(nz, 0, "should return 0 for all-zero block");
        assert_eq!(output, [0i16; 16], "output should remain zero");
    }

    #[test]
    fn get_large_value_valid() {
        let data: alloc::vec::Vec<u8> = (0..64).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let mut parts = make_reader_parts(&data);
        let mut reader = parts.active_reader(0);

        let prob = [128u8; 11];
        let v = get_large_value_generic(&mut reader, &prob);
        assert!(v >= 5, "large value must be >= 5, got {v}");
    }

    #[test]
    fn wht_dc_only_broadcast() {
        let mut coeff_blocks = [0i16; MB_COEFF_SIZE];
        let dc = 80i32;
        let dc0 = ((dc + 3) >> 3) as i16;
        for k in 0..16 {
            coeff_blocks[16 * k] = dc0;
        }

        for k in 0..16 {
            assert_eq!(coeff_blocks[16 * k], dc0, "Y block {k} DC should be {dc0}");
            for c in 1..16 {
                assert_eq!(
                    coeff_blocks[16 * k + c],
                    0,
                    "Y block {k} coeff {c} should be 0"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::absurd_extreme_comparisons, unused_comparisons)]
    fn dequant_pair_dc_ac_indexing() {
        let dq = DequantPair { dc: 7, ac: 13 };
        let pair = [i32::from(dq.dc), i32::from(dq.ac)];
        assert_eq!(pair[(0usize > 0) as usize], 7);
        assert_eq!(pair[(1usize > 0) as usize], 13);
        assert_eq!(pair[(15usize > 0) as usize], 13);
    }

    #[test]
    fn mb_row_entry_default() {
        let mb = MbRowEntry::default();
        assert_eq!(mb.segmentid, 0);
        assert!(!mb.coeffs_skipped);
        assert_eq!(mb.nz_y, 0);
        assert_eq!(mb.nz_uv, 0);
        assert!(!mb.non_zero_dct);
        assert!(!mb.has_nonzero_uv_ac);
        assert_eq!(mb.luma_mode, LumaMode::DC);
        assert_eq!(mb.chroma_mode, ChromaMode::DC);
    }

    #[test]
    fn non_zero_blocks_y2_dc_only() {
        let mb = MbRowEntry {
            nz_y: 0x5555_5555, // DC-only across all 16 Y blocks
            ..MbRowEntry::default()
        };
        assert_eq!(mb.nz_y, 0x5555_5555);
        assert_eq!(mb.nz_uv, 0);
    }

    #[test]
    fn complexity_layout() {
        let pmb = PreviousMacroBlock::default();
        assert_eq!(pmb.complexity.len(), 9);
        assert_eq!(pmb.complexity[0], 0);
        assert_eq!(pmb.complexity[5], 0);
        assert_eq!(pmb.complexity[7], 0);
    }

    #[test]
    fn read_coefficients_first_one() {
        let data = vec![0u8; 64];
        let mut parts = make_reader_parts(&data);
        let mut reader = parts.active_reader(0);

        let mut output = [0i16; 16];
        let probs = [[[0u8; 11]; 3]; 17];
        let dq = DequantPair { dc: 10, ac: 20 };

        let nz = read_coefficients_generic(&mut reader, &mut output, &probs, 1, 0, dq);

        assert_eq!(nz, 1, "should return first=1 for all-zero block at first=1");
        assert_eq!(output, [0i16; 16]);
    }

    #[test]
    fn read_coefficients_nonzero() {
        let data = vec![0xFFu8; 128];
        let mut parts = make_reader_parts(&data);
        let mut reader = parts.active_reader(0);

        let mut output = [0i16; 16];
        let probs = [[[128u8; 11]; 3]; 17];
        let dq = DequantPair { dc: 4, ac: 8 };

        let nz = read_coefficients_generic(&mut reader, &mut output, &probs, 0, 0, dq);

        assert!(nz > 0, "expected non-zero block from the 0xFF stream");
        assert!(
            output.iter().any(|&c| c != 0),
            "nz={nz} but every coefficient is 0"
        );
        assert_eq!(
            output[0] % 4,
            0,
            "DC not a multiple of dq.dc: {}",
            output[0]
        );
        for (i, &c) in output.iter().enumerate().skip(1) {
            assert_eq!(c % 8, 0, "AC[{i}] not a multiple of dq.ac: {c}");
        }
    }
}
