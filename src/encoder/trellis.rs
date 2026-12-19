//! Trellis quantization for rate-distortion optimized coefficient selection.
//!
//! Uses dynamic programming to find optimal coefficient levels that minimize
//! the RD cost: distortion + lambda * rate.
//!
//! ## Psy-trellis integration
//!
//! When `method >= 5`, the trellis uses [`super::psy::PsyConfig`] to add
//! perceptual penalties for zeroing coefficients that carry visible texture.
//! The penalty is JND-gated: coefficients below the JND threshold are considered
//! imperceptible and can be zeroed without penalty.

#![allow(dead_code)]

use super::cost::{LevelCostArray, LevelCosts, RD_DISTO_MULT};
use super::psy::PsyConfig;
use super::quantize::{VP8Matrix, quantdiv, quantization_bias};
use super::tables::{
    MAX_LEVEL, MAX_VARIABLE_LEVEL, VP8_ENC_BANDS, VP8_LEVEL_FIXED_COSTS, VP8_WEIGHT_TRELLIS,
};

/// Maximum cost value for RD optimization.
///
/// Matches libwebp's `MAX_COST` (`cost_enc.h:32`): `0x7fffffffffffff` ≈ 3.6e16.
/// Either value is fine in practice — the sentinel is never reached during
/// trellis traversal — but harmonizing makes byte-comparison sweeps trivial
/// and matches the reference implementation. (#35-#9)
const MAX_COST: i64 = 0x7fffffffffffff;

/// Compact u8 zigzag table so index loads stay 1 byte and `& 15` eliminates bounds checks.
const ZIGZAG_U8: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Band index for `n + 1` (`VP8_ENC_BANDS[n + 1]` for `n in 0..16`), all `<= 7`.
/// Position 15 has no successor (`eob_cost` is guarded by `n < 15`), so slot 15
/// carries a valid in-range band (7) to avoid any branch on `next_costs`.
const BAND_NEXT: [u8; 16] = [1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7];

/// Trellis node for dynamic programming
#[derive(Clone, Copy, Default)]
struct TrellisNode {
    prev: i8,   // best previous node (0 or 1)
    sign: bool, // sign of coefficient
    level: i16, // quantized level
}

/// Placeholder cost table for dead score states (whose score is `MAX_COST`).
static DUMMY_COSTS: LevelCostArray = [0; crate::encoder::cost::level_costs::LEVEL_COST_ARRAY_SIZE];

/// RD score calculation for trellis
#[inline]
pub(crate) fn rd_score_trellis(lambda: u32, rate: i64, distortion: i64) -> i64 {
    rate * lambda as i64 + (RD_DISTO_MULT as i64) * distortion
}

/// Trellis-optimized quantization for a 4x4 block.
///
/// Uses dynamic programming to find optimal coefficient levels that minimize
/// the RD cost: distortion + lambda * rate.
///
/// This implementation follows libwebp's approach:
/// - Each state stores a reference to the cost table for the *next* position
/// - Context is computed as min(level, 2) from the current level
/// - Predecessors' cost tables are used to compute transition costs
///
/// # Arguments
/// * `coeffs` - Input DCT coefficients (will be modified with reconstructed values)
/// * `out` - Output quantized levels
/// * `mtx` - Quantization matrix
/// * `lambda` - Rate-distortion trade-off parameter
/// * `first` - First coefficient to process (1 for I16_AC mode, 0 otherwise)
/// * `level_costs` - Probability-dependent level costs
/// * `ctype` - Token type for level cost lookup (0=Y2/I16_AC, 1=Y_AC/I16_DC, 2=UV, 3=I4_AC)
/// * `ctx0` - Initial context from neighboring blocks (0, 1, or 2)
/// * `psy_config` - Perceptual config; when psy_trellis_strength > 0, adds a
///   penalty for zeroing perceptually important coefficients
///
/// # Returns
/// True if any non-zero coefficient was produced
#[allow(clippy::too_many_arguments)]
#[allow(private_interfaces)] // psy_config is pub(crate), but this function is exposed for debugging
pub fn trellis_quantize_block(
    coeffs: &mut [i16; 16],
    out: &mut [i16; 16],
    mtx: &VP8Matrix,
    lambda: u32,
    first: usize,
    level_costs: &LevelCosts,
    ctype: usize,
    ctx0: usize,
    psy_config: &PsyConfig,
) -> bool {
    if psy_config.psy_trellis_strength == 0 {
        trellis_quantize_block_inner::<false>(
            coeffs,
            out,
            mtx,
            lambda,
            first,
            level_costs,
            ctype,
            ctx0,
            psy_config,
        )
    } else {
        trellis_quantize_block_inner::<true>(
            coeffs,
            out,
            mtx,
            lambda,
            first,
            level_costs,
            ctype,
            ctx0,
            psy_config,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn trellis_quantize_block_inner<const PSY: bool>(
    coeffs: &mut [i16; 16],
    out: &mut [i16; 16],
    mtx: &VP8Matrix,
    lambda: u32,
    first: usize,
    level_costs: &LevelCosts,
    ctype: usize,
    ctx0: usize,
    psy_config: &PsyConfig,
) -> bool {
    // Hoist per-ctype cost tables once (single bounds check on ctype).
    let (level_cost_t, eob_cost_t, init_cost_t) = level_costs.ctype_trellis_tables(ctype);
    let lambda_i64 = i64::from(lambda);

    // Find last significant coefficient based on threshold
    let q1 = i32::from(mtx.q[1]);
    let thresh = (q1 * q1) >> 2;
    let mut last = first as i32 - 1;
    for n in (first..16).rev() {
        let j = (ZIGZAG_U8[n] & 15) as usize;
        let c = i32::from(coeffs[j]);
        if c * c > thresh {
            last = n as i32;
            break;
        }
    }
    // Extend by one to not lose too much
    if last < 15 {
        last += 1;
    }

    // Flat 16x2 node table: index = (n << 1) | delta, bounded via `& 31`.
    let mut nodes = [TrellisNode::default(); 32];

    // Best terminal path tracking in scalar registers.
    let mut best_last: i32 = -1;
    let mut best_delta: usize = 0;
    let mut best_term_prev: i8 = 0;

    // Initial skip score (all zeros = signal EOB immediately at `first`).
    let first_band = (VP8_ENC_BANDS[first & 15] & 7) as usize;
    let ctx0_c = ctx0.min(2);
    let skip_cost = i64::from(eob_cost_t[first_band][ctx0_c]);
    let mut best_score = skip_cost * lambda_i64;

    // Register-held predecessor score states for NUM_NODES = 2 (no stack array swap).
    let initial_costs = &level_cost_t[first_band][ctx0_c];
    let init_rate = if ctx0_c == 0 {
        i64::from(init_cost_t[first_band][0])
    } else {
        0
    };
    let init_score = init_rate * lambda_i64;
    let mut prev_s0: i64 = init_score;
    let mut prev_c0: &LevelCostArray = initial_costs;
    let mut prev_s1: i64 = init_score;
    let mut prev_c1: &LevelCostArray = initial_costs;

    // Hoist loop-invariant quantization biases and psy parameters.
    let neutral_bias = quantization_bias(0x00);
    let thresh_bias = quantization_bias(0x80);
    let is_chroma = ctype == 3;
    let psy_strength = i64::from(psy_config.psy_trellis_strength);

    let last_usize = (last as usize).min(15);
    for n in first..=last_usize {
        let j = (ZIGZAG_U8[n] & 15) as usize;
        let q = i32::from(mtx.q[j]);
        let iq = mtx.iq[j];

        // Sign from original coefficient; coeff_with_sharpen is always >= 0.
        let c = i32::from(coeffs[j]);
        let sign = c < 0;
        let abs_coeff = c.unsigned_abs();
        let coeff_with_sharpen = abs_coeff + u32::from(mtx.sharpen[j]);
        let cws_i32 = coeff_with_sharpen as i32;

        // Base quantized level (neutral bias) and pruning upper bound (thresh bias).
        // Since neutral_bias < thresh_bias and coeff_with_sharpen >= 0,
        // 0 <= level0 <= thresh_level <= MAX_LEVEL (2047) always holds.
        let level0 = quantdiv(coeff_with_sharpen, iq, neutral_bias).min(MAX_LEVEL as i32);
        let thresh_level = quantdiv(coeff_with_sharpen, iq, thresh_bias).min(MAX_LEVEL as i32);

        let orig_error_sq = i64::from(cws_i32) * i64::from(cws_i32);
        let weight = i64::from(VP8_WEIGHT_TRELLIS[j]);

        // Hoist next-position band tables once per `n` (shared across delta=0 and delta=1).
        let band_next = (BAND_NEXT[n] & 7) as usize;
        let next_lc = &level_cost_t[band_next];
        let next_eob = &eob_cost_t[band_next];

        // ---- delta = 0: level = level0 (always valid: 0 <= level0 <= thresh_level) ----
        let l0 = level0 as usize;
        let ctx_0 = l0.min(2);
        let cur_c0 = &next_lc[ctx_0];

        let new_err0 = i64::from(cws_i32 - level0 * q);
        let mut delta_dist0 = weight * (new_err0 * new_err0 - orig_error_sq);

        // Psy-trellis JND-gated penalty for zeroing perceptible coefficients
        // (only delta=0 can have level == 0 since level1 = level0 + 1 >= 1).
        if PSY && level0 == 0 && abs_coeff > 0 {
            let below_jnd = if is_chroma {
                psy_config.is_below_jnd_uv(j, c)
            } else {
                psy_config.is_below_jnd_y(j, c)
            };
            if !below_jnd {
                let psy_weight = i64::from(psy_config.trellis_weights[j]);
                let psy_penalty = (psy_strength * psy_weight * i64::from(abs_coeff)) >> 16;
                delta_dist0 += psy_penalty;
            }
        }

        let fixed0 = i64::from(VP8_LEVEL_FIXED_COSTS[l0 & 0x7FF]);
        let var_idx0 = l0.min(MAX_VARIABLE_LEVEL) & 0x7F;
        let s0_0 = prev_s0 + i64::from(prev_c0[var_idx0]) * lambda_i64;
        let s0_1 = prev_s1 + i64::from(prev_c1[var_idx0]) * lambda_i64;
        let (best_p0_score, best_prev0) = if s0_1 < s0_0 {
            (s0_1, 1i8)
        } else {
            (s0_0, 0i8)
        };
        let cur_s0 = best_p0_score + fixed0 * lambda_i64 + i64::from(RD_DISTO_MULT) * delta_dist0;

        nodes[(n << 1) & 31] = TrellisNode {
            prev: best_prev0,
            sign,
            level: level0 as i16,
        };

        if level0 != 0 && cur_s0 < best_score {
            let eob_cost = if n < 15 {
                i64::from(next_eob[ctx_0])
            } else {
                0
            };
            let terminal_score = cur_s0 + eob_cost * lambda_i64;
            if terminal_score < best_score {
                best_score = terminal_score;
                best_last = n as i32;
                best_delta = 0;
                best_term_prev = best_prev0;
            }
        }

        // ---- delta = 1: level = level0 + 1 (always >= 1; valid iff level0 < thresh_level) ----
        let (cur_s1, cur_c1) = if level0 < thresh_level {
            let level1 = level0 + 1;
            let l1 = level1 as usize;
            let ctx_1 = l1.min(2);
            let next_c1 = &next_lc[ctx_1];

            let new_err1 = i64::from(cws_i32 - level1 * q);
            let delta_dist1 = weight * (new_err1 * new_err1 - orig_error_sq);

            let fixed1 = i64::from(VP8_LEVEL_FIXED_COSTS[l1 & 0x7FF]);
            let var_idx1 = l1.min(MAX_VARIABLE_LEVEL) & 0x7F;
            let s1_0 = prev_s0 + i64::from(prev_c0[var_idx1]) * lambda_i64;
            let s1_1 = prev_s1 + i64::from(prev_c1[var_idx1]) * lambda_i64;
            let (best_p1_score, best_prev1) = if s1_1 < s1_0 {
                (s1_1, 1i8)
            } else {
                (s1_0, 0i8)
            };
            let score1 =
                best_p1_score + fixed1 * lambda_i64 + i64::from(RD_DISTO_MULT) * delta_dist1;

            nodes[((n << 1) | 1) & 31] = TrellisNode {
                prev: best_prev1,
                sign,
                level: level1 as i16,
            };

            if score1 < best_score {
                let eob_cost = if n < 15 {
                    i64::from(next_eob[ctx_1])
                } else {
                    0
                };
                let terminal_score = score1 + eob_cost * lambda_i64;
                if terminal_score < best_score {
                    best_score = terminal_score;
                    best_last = n as i32;
                    best_delta = 1;
                    best_term_prev = best_prev1;
                }
            }

            (score1, next_c1)
        } else {
            (MAX_COST, &DUMMY_COSTS)
        };

        prev_s0 = cur_s0;
        prev_c0 = cur_c0;
        prev_s1 = cur_s1;
        prev_c1 = cur_c1;
    }

    // Clear output
    if first == 1 {
        // Preserve DC for I16_AC mode
        out[1..].fill(0);
        coeffs[1..].fill(0);
    } else {
        out.fill(0);
        coeffs.fill(0);
    }

    // No non-zero coefficients - skip block
    if best_last < 0 {
        return false;
    }

    // Unwind best path
    let mut has_nz = false;
    let mut best_node_delta = best_delta & 1;
    let mut n = (best_last as usize) & 15;

    // Patch the prev for the terminal node
    nodes[((n << 1) | best_node_delta) & 31].prev = best_term_prev;

    loop {
        let node = nodes[((n << 1) | best_node_delta) & 31];
        let j = (ZIGZAG_U8[n] & 15) as usize;
        let level = if node.sign {
            -i32::from(node.level)
        } else {
            i32::from(node.level)
        };

        out[n] = level as i16;
        has_nz |= level != 0;

        // Reconstruct coefficient for subsequent prediction
        coeffs[j] = (level * i32::from(mtx.q[j])) as i16;

        if n == first {
            break;
        }
        best_node_delta = (node.prev as usize) & 1;
        n -= 1;
    }

    has_nz
}
