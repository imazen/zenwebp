//! SIMD implementations of VP8L strip-based inverse transforms on ARGB `u32` pixels.
//!
//! Pixels are stored as `u32` in ARGB order `(A << 24) | (R << 16) | (G << 8) | B`,
//! which in little-endian memory is `[B, G, R, A]` (matching libwebp's `uint32_t`).
//! This module is gated on `target_endian = "little"` in `decoder/mod.rs`.
//!
//! Uses archmage `#[attune(wrap)]` entry points with `#[attune(v3/v1, inline(hint))]` inner kernels so LLVM
//! inlines every predictor into a single target-feature region with zero per-op
//! SIMD shims.

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use archmage::prelude::*;

#[cfg(target_arch = "aarch64")]
use archmage::intrinsics::aarch64 as simd_mem_neon;
#[cfg(target_arch = "wasm32")]
use archmage::intrinsics::wasm32 as simd_mem_wasm;
#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use super::lossless_transform::transform_color_inverse_pixel;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    target_arch = "wasm32"
))]
use super::lossless_transform::{
    add_green_pixel, add_pixels_u32, block_xsize, pred_0_scalar, pred_1_scalar, pred_5_scalar,
    pred_6_scalar, pred_7_scalar, pred_10_scalar, pred_11_scalar, pred_12_scalar, pred_add_scalar,
    pred_avg_scalar,
};

// =============================================================================
// x86_64 V4 (AVX-512) — 512-bit inverse transforms
// =============================================================================

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
pub(crate) fn add_green_inplace_v4_entry(token: X64V4Token, data: &mut [u32]) {
    let shuf128 = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    let shuf = _mm512_broadcast_i32x4(shuf128);
    let (chunks, rem) = data.as_chunks_mut::<16>();
    for chunk in chunks {
        let inp = simd_mem::_mm512_loadu_si512(&*chunk);
        let g = _mm512_shuffle_epi8(inp, shuf);
        simd_mem::_mm512_storeu_si512(chunk, _mm512_add_epi8(inp, g));
    }
    if !rem.is_empty() {
        add_green_inplace_v3_entry(token.v3(), rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
pub(crate) fn add_green_src_v4_entry(token: X64V4Token, src: &[u32], dst: &mut [u32]) {
    let shuf128 = _mm_setr_epi8(1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1);
    let shuf = _mm512_broadcast_i32x4(shuf128);
    let (s_chunks, s_rem) = src.as_chunks::<16>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<16>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let inp = simd_mem::_mm512_loadu_si512(sc);
        let g = _mm512_shuffle_epi8(inp, shuf);
        simd_mem::_mm512_storeu_si512(dc, _mm512_add_epi8(inp, g));
    }
    if !s_rem.is_empty() {
        add_green_src_v3_entry(token.v3(), s_rem, d_rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn color_constants_v4(_token: X64V4Token, tf: u32) -> (__m512i, __m512i) {
    let g2r = tf as u8 as i8;
    let g2b = (tf >> 8) as u8 as i8;
    let r2b = (tf >> 16) as u8 as i8;
    let cst_g2r = ((g2r as i16) << 3) as u16;
    let cst_g2b = ((g2b as i16) << 3) as u16;
    let cst_r2b = ((r2b as i16) << 3) as u16;
    let mults_rb = _mm512_set1_epi32((((cst_g2r as u32) << 16) | (cst_g2b as u32)) as i32);
    let mults_b2 = _mm512_set1_epi32(cst_r2b as u32 as i32);
    (mults_rb, mults_b2)
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
pub(crate) fn transform_color_strip_src_v4_entry(
    token: X64V4Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    // Keep A (byte 3) and G (byte 1) from original input -> mask bit set for odd bytes: 0xAAAA_...
    let ag_mask: u64 = 0xAAAA_AAAA_AAAA_AAAA;
    let perm1 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13,
    ));
    let perm2 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1,
    ));
    let (mask_ag_v3, perm1_v3, perm2_v3) = color_perms_v3(token.v3());

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let s_row = &src[r * w..(r + 1) * w];
        let d_row = &mut dst[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf == 0 {
                d_row[xs..xe].copy_from_slice(&s_row[xs..xe]);
            } else {
                let (mults_rb, mults_b2) = color_constants_v4(token, tf);
                let (s16, s_rem) = s_row[xs..xe].as_chunks::<16>();
                let (d16, d_rem) = d_row[xs..xe].as_chunks_mut::<16>();
                for (sc, dc) in s16.iter().zip(d16.iter_mut()) {
                    let a = simd_mem::_mm512_loadu_si512(sc);
                    let b = _mm512_shuffle_epi8(a, perm1);
                    let c = _mm512_mulhi_epi16(b, mults_rb);
                    let d = _mm512_add_epi8(a, c);
                    let e = _mm512_shuffle_epi8(d, perm2);
                    let f = _mm512_mulhi_epi16(e, mults_b2);
                    let g = _mm512_add_epi8(d, f);
                    simd_mem::_mm512_storeu_si512(dc, _mm512_mask_mov_epi8(g, ag_mask, a));
                }
                if !s_rem.is_empty() {
                    transform_color_run_src_v3(
                        token.v3(),
                        s_rem,
                        d_rem,
                        tf,
                        mask_ag_v3,
                        perm1_v3,
                        perm2_v3,
                    );
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
pub(crate) fn transform_color_strip_inplace_v4_entry(
    token: X64V4Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let ag_mask: u64 = 0xAAAA_AAAA_AAAA_AAAA;
    let perm1 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13,
    ));
    let perm2 = _mm512_broadcast_i32x4(_mm_setr_epi8(
        -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1,
    ));
    let (mask_ag_v3, perm1_v3, perm2_v3) = color_perms_v3(token.v3());

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf != 0 {
                let (mults_rb, mults_b2) = color_constants_v4(token, tf);
                let (c16, rem) = row[xs..xe].as_chunks_mut::<16>();
                for chunk in c16 {
                    let a = simd_mem::_mm512_loadu_si512(&*chunk);
                    let b = _mm512_shuffle_epi8(a, perm1);
                    let c = _mm512_mulhi_epi16(b, mults_rb);
                    let d = _mm512_add_epi8(a, c);
                    let e = _mm512_shuffle_epi8(d, perm2);
                    let f = _mm512_mulhi_epi16(e, mults_b2);
                    let g = _mm512_add_epi8(d, f);
                    simd_mem::_mm512_storeu_si512(chunk, _mm512_mask_mov_epi8(g, ag_mask, a));
                }
                if !rem.is_empty() {
                    transform_color_run_inplace_v3(
                        token.v3(),
                        rem,
                        tf,
                        mask_ag_v3,
                        perm1_v3,
                        perm2_v3,
                    );
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn pred_0_v4(token: X64V4Token, out: &mut [u32]) {
    let black = _mm512_set1_epi32(0xff00_0000_u32 as i32);
    let (c16, rem) = out.as_chunks_mut::<16>();
    for chunk in c16 {
        let v = simd_mem::_mm512_loadu_si512(&*chunk);
        simd_mem::_mm512_storeu_si512(chunk, _mm512_add_epi8(v, black));
    }
    if !rem.is_empty() {
        pred_0_v3(token.v3(), rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn pred_add_v4(token: X64V4Token, out: &mut [u32], pred: &[u32]) {
    let (o16, o_rem) = out.as_chunks_mut::<16>();
    let (p16, p_rem) = pred.as_chunks::<16>();
    for (oc, pc) in o16.iter_mut().zip(p16.iter()) {
        let a = simd_mem::_mm512_loadu_si512(&*oc);
        let b = simd_mem::_mm512_loadu_si512(pc);
        simd_mem::_mm512_storeu_si512(oc, _mm512_add_epi8(a, b));
    }
    if !o_rem.is_empty() {
        pred_add_v3(token.v3(), o_rem, p_rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn pred_add_src_v4(token: X64V4Token, src: &[u32], out: &mut [u32], pred: &[u32]) {
    let (s16, s_rem) = src.as_chunks::<16>();
    let (o16, o_rem) = out.as_chunks_mut::<16>();
    let (p16, p_rem) = pred.as_chunks::<16>();
    for ((sc, oc), pc) in s16.iter().zip(o16.iter_mut()).zip(p16.iter()) {
        let a = simd_mem::_mm512_loadu_si512(sc);
        let b = simd_mem::_mm512_loadu_si512(pc);
        simd_mem::_mm512_storeu_si512(oc, _mm512_add_epi8(a, b));
    }
    if !o_rem.is_empty() {
        pred_add_src_v3(token.v3(), s_rem, o_rem, p_rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[rite]
fn pred_avg_v4(token: X64V4Token, out: &mut [u32], a: &[u32], b: &[u32]) {
    let ones = _mm512_set1_epi8(1);
    let (o16, o_rem) = out.as_chunks_mut::<16>();
    let (a16, a_rem) = a.as_chunks::<16>();
    let (b16, b_rem) = b.as_chunks::<16>();
    for ((oc, ac), bc) in o16.iter_mut().zip(a16.iter()).zip(b16.iter()) {
        let av = simd_mem::_mm512_loadu_si512(ac);
        let bv = simd_mem::_mm512_loadu_si512(bc);
        let avg = _mm512_sub_epi8(
            _mm512_avg_epu8(av, bv),
            _mm512_and_si512(_mm512_xor_si512(av, bv), ones),
        );
        let src = simd_mem::_mm512_loadu_si512(&*oc);
        simd_mem::_mm512_storeu_si512(oc, _mm512_add_epi8(src, avg));
    }
    if !o_rem.is_empty() {
        pred_avg_v3(token.v3(), o_rem, a_rem, b_rem);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[arcane]
pub(crate) fn apply_predictor_strip_v4_entry(
    token: X64V4Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mut r_start = 0usize;
    let v3 = token.v3();

    if let Some(src_all) = in_rows {
        if y_start == 0 {
            let src0 = &src_all[..w];
            let row0 = &mut strip_buf[w..2 * w];
            row0[0] = add_pixels_u32(src0[0], 0xff00_0000);
            if w > 1 {
                let left0 = row0[0];
                pred_1_src_v3(v3, &src0[1..], &mut row0[1..], left0);
            }
            r_start = 1;
        }

        for r in r_start..num_rows {
            let y = y_start + r;
            let src_row = &src_all[r * w..(r + 1) * w];
            let row_off = (r + 1) * w;
            strip_buf[row_off] = add_pixels_u32(src_row[0], strip_buf[row_off - w]);
            if w <= 1 {
                continue;
            }
            let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
            let upper = &prev_and_col0[row_off - w..row_off + 1];
            let left0 = prev_and_col0[row_off];
            let cur_tail = &mut cur_rest[..w - 1];
            let src_tail = &src_row[1..w];

            let row_block_base = (y >> size_bits) * bx_count;
            let mut run_start = 0usize;
            let mut run_end = 0usize;
            let mut run_pred = 255u8;

            macro_rules! run_src_v4 {
                ($rp:expr, $rs:expr, $re:expr) => {{
                    let left = if $rs == 1 { left0 } else { cur_tail[$rs - 2] };
                    let s = &src_tail[$rs - 1..$re - 1];
                    let o = &mut cur_tail[$rs - 1..$re - 1];
                    match $rp {
                        0 => {
                            o.copy_from_slice(s);
                            pred_0_v4(token, o);
                        }
                        2 => pred_add_src_v4(token, s, o, &upper[$rs..$re]),
                        3 => pred_add_src_v4(token, s, o, &upper[$rs + 1..$re + 1]),
                        4 => pred_add_src_v4(token, s, o, &upper[$rs - 1..$re - 1]),
                        8 => {
                            o.copy_from_slice(s);
                            pred_avg_v4(token, o, &upper[$rs - 1..$re - 1], &upper[$rs..$re]);
                        }
                        9 => {
                            o.copy_from_slice(s);
                            pred_avg_v4(token, o, &upper[$rs..$re], &upper[$rs + 1..$re + 1]);
                        }
                        _ => dispatch_predictor_run_src_v3(v3, $rp, s, o, upper, $rs, $re, left),
                    }
                }};
            }

            for bx in 0..bx_count {
                let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
                let xs = (bx << size_bits).max(1);
                let xe = ((bx + 1) << size_bits).min(w);
                if pred == run_pred && xs == run_end {
                    run_end = xe;
                } else {
                    if run_start < run_end {
                        run_src_v4!(run_pred, run_start, run_end);
                    }
                    run_pred = pred;
                    run_start = xs;
                    run_end = xe;
                }
            }
            if run_start < run_end {
                run_src_v4!(run_pred, run_start, run_end);
            }
        }
    } else {
        if y_start == 0 {
            let row0 = &mut strip_buf[w..2 * w];
            row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
            if w > 1 {
                let left0 = row0[0];
                pred_1_v3(v3, &mut row0[1..], left0);
            }
            r_start = 1;
        }

        for r in r_start..num_rows {
            let y = y_start + r;
            let row_off = (r + 1) * w;
            strip_buf[row_off] = add_pixels_u32(strip_buf[row_off], strip_buf[row_off - w]);
            if w <= 1 {
                continue;
            }
            let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
            let upper = &prev_and_col0[row_off - w..row_off + 1];
            let left0 = prev_and_col0[row_off];
            let cur_tail = &mut cur_rest[..w - 1];

            let row_block_base = (y >> size_bits) * bx_count;
            let mut run_start = 0usize;
            let mut run_end = 0usize;
            let mut run_pred = 255u8;

            macro_rules! run_ip_v4 {
                ($rp:expr, $rs:expr, $re:expr) => {{
                    let left = if $rs == 1 { left0 } else { cur_tail[$rs - 2] };
                    let o = &mut cur_tail[$rs - 1..$re - 1];
                    match $rp {
                        0 => pred_0_v4(token, o),
                        2 => pred_add_v4(token, o, &upper[$rs..$re]),
                        3 => pred_add_v4(token, o, &upper[$rs + 1..$re + 1]),
                        4 => pred_add_v4(token, o, &upper[$rs - 1..$re - 1]),
                        8 => pred_avg_v4(token, o, &upper[$rs - 1..$re - 1], &upper[$rs..$re]),
                        9 => pred_avg_v4(token, o, &upper[$rs..$re], &upper[$rs + 1..$re + 1]),
                        _ => dispatch_predictor_run_v3(v3, $rp, o, upper, $rs, $re, left),
                    }
                }};
            }

            for bx in 0..bx_count {
                let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
                let xs = (bx << size_bits).max(1);
                let xe = ((bx + 1) << size_bits).min(w);
                if pred == run_pred && xs == run_end {
                    run_end = xe;
                } else {
                    if run_start < run_end {
                        run_ip_v4!(run_pred, run_start, run_end);
                    }
                    run_pred = pred;
                    run_start = xs;
                    run_end = xe;
                }
            }
            if run_start < run_end {
                run_ip_v4!(run_pred, run_start, run_end);
            }
        }
    }
}

// =============================================================================
// x86_64 V3 (AVX2) — 256-bit inverse transforms
// =============================================================================

#[attune(v3, inline(hint))]
fn add_green_shuf_v3(_token: X64V3Token) -> __m256i {
    // Replicate byte 1 (G) to bytes 0 (B) and 2 (R), zero bytes 1 (G) and 3 (A),
    // independently in both 128-bit lanes.
    _mm256_setr_epi8(
        1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1, 9,
        -1, 9, -1, 13, -1, 13, -1,
    )
}

#[attune(wrap)]
pub(crate) fn add_green_inplace_v3_entry(token: X64V3Token, data: &mut [u32]) {
    let shuf = add_green_shuf_v3(token);
    let (chunks, rem) = data.as_chunks_mut::<8>();
    for chunk in chunks {
        let inp = simd_mem::_mm256_loadu_si256(chunk);
        let g = _mm256_shuffle_epi8(inp, shuf);
        let out = _mm256_add_epi8(inp, g);
        simd_mem::_mm256_storeu_si256(chunk, out);
    }
    let shuf128 = _mm256_castsi256_si128(shuf);
    let (chunks4, tail) = rem.as_chunks_mut::<4>();
    for chunk in chunks4 {
        let inp = simd_mem::_mm_loadu_si128(chunk);
        let g = _mm_shuffle_epi8(inp, shuf128);
        simd_mem::_mm_storeu_si128(chunk, _mm_add_epi8(inp, g));
    }
    for px in tail {
        *px = add_green_pixel(*px);
    }
}

#[attune(wrap)]
pub(crate) fn add_green_src_v3_entry(token: X64V3Token, src: &[u32], dst: &mut [u32]) {
    let shuf = add_green_shuf_v3(token);
    let (s_chunks, s_rem) = src.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let inp = simd_mem::_mm256_loadu_si256(sc);
        let g = _mm256_shuffle_epi8(inp, shuf);
        simd_mem::_mm256_storeu_si256(dc, _mm256_add_epi8(inp, g));
    }
    let shuf128 = _mm256_castsi256_si128(shuf);
    let (s4, st) = s_rem.as_chunks::<4>();
    let (d4, dt) = d_rem.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
        let inp = simd_mem::_mm_loadu_si128(sc);
        let g = _mm_shuffle_epi8(inp, shuf128);
        simd_mem::_mm_storeu_si128(dc, _mm_add_epi8(inp, g));
    }
    for (&s, d) in st.iter().zip(dt.iter_mut()) {
        *d = add_green_pixel(s);
    }
}

// --- AVX2 cross-color transform inverse ---

#[attune(v3, inline(hint))]
fn color_constants_v3(_token: X64V3Token, tf: u32) -> (__m256i, __m256i) {
    let g2r = tf as u8 as i8;
    let g2b = (tf >> 8) as u8 as i8;
    let r2b = (tf >> 16) as u8 as i8;
    let cst_g2r = ((g2r as i16) << 3) as u16;
    let cst_g2b = ((g2b as i16) << 3) as u16;
    let cst_r2b = ((r2b as i16) << 3) as u16;
    let mults_rb = _mm256_set1_epi32((((cst_g2r as u32) << 16) | (cst_g2b as u32)) as i32);
    let mults_b2 = _mm256_set1_epi32(cst_r2b as u32 as i32);
    (mults_rb, mults_b2)
}

#[attune(v3, inline(hint))]
fn color_perms_v3(_token: X64V3Token) -> (__m256i, __m256i, __m256i) {
    let mask_ag = _mm256_set1_epi32(0xff00_ff00_u32 as i32);
    // [B, G, R, A] -> [0, G, 0, G] (G in high byte of both u16 words)
    let perm1 = _mm256_setr_epi8(
        -1, 1, -1, 1, -1, 5, -1, 5, -1, 9, -1, 9, -1, 13, -1, 13, -1, 1, -1, 1, -1, 5, -1, 5, -1,
        9, -1, 9, -1, 13, -1, 13,
    );
    // [B', x, R', x] -> [0, R', 0, 0] (R' in high byte of word 0)
    let perm2 = _mm256_setr_epi8(
        -1, 2, -1, -1, -1, 6, -1, -1, -1, 10, -1, -1, -1, 14, -1, -1, -1, 2, -1, -1, -1, 6, -1, -1,
        -1, 10, -1, -1, -1, 14, -1, -1,
    );
    (mask_ag, perm1, perm2)
}

#[attune(v3, inline(hint))]
fn transform_color_run_src_v3(
    token: X64V3Token,
    src: &[u32],
    dst: &mut [u32],
    tf: u32,
    mask_ag: __m256i,
    perm1: __m256i,
    perm2: __m256i,
) {
    let (mults_rb, mults_b2) = color_constants_v3(token, tf);
    let (s_chunks, s_rem) = src.as_chunks::<8>();
    let (d_chunks, d_rem) = dst.as_chunks_mut::<8>();
    for (sc, dc) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let a = simd_mem::_mm256_loadu_si256(sc);
        let b = _mm256_shuffle_epi8(a, perm1);
        let c = _mm256_mulhi_epi16(b, mults_rb);
        let d = _mm256_add_epi8(a, c);
        let e = _mm256_shuffle_epi8(d, perm2);
        let f = _mm256_mulhi_epi16(e, mults_b2);
        let g = _mm256_add_epi8(d, f);
        let out = _mm256_blendv_epi8(g, a, mask_ag);
        simd_mem::_mm256_storeu_si256(dc, out);
    }
    if !s_rem.is_empty() {
        let mask_ag128 = _mm256_castsi256_si128(mask_ag);
        let perm1_128 = _mm256_castsi256_si128(perm1);
        let perm2_128 = _mm256_castsi256_si128(perm2);
        let mults_rb128 = _mm256_castsi256_si128(mults_rb);
        let mults_b2_128 = _mm256_castsi256_si128(mults_b2);
        let (s4, st) = s_rem.as_chunks::<4>();
        let (d4, dt) = d_rem.as_chunks_mut::<4>();
        for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
            let a = simd_mem::_mm_loadu_si128(sc);
            let b = _mm_shuffle_epi8(a, perm1_128);
            let c = _mm_mulhi_epi16(b, mults_rb128);
            let d = _mm_add_epi8(a, c);
            let e = _mm_shuffle_epi8(d, perm2_128);
            let f = _mm_mulhi_epi16(e, mults_b2_128);
            let g = _mm_add_epi8(d, f);
            simd_mem::_mm_storeu_si128(dc, _mm_blendv_epi8(g, a, mask_ag128));
        }
        let g2r = tf as u8 as i8;
        let g2b = (tf >> 8) as u8 as i8;
        let r2b = (tf >> 16) as u8 as i8;
        for (&s, d) in st.iter().zip(dt.iter_mut()) {
            *d = transform_color_inverse_pixel(s, g2r, g2b, r2b);
        }
    }
}

#[attune(v3, inline(hint))]
fn transform_color_run_inplace_v3(
    token: X64V3Token,
    data: &mut [u32],
    tf: u32,
    mask_ag: __m256i,
    perm1: __m256i,
    perm2: __m256i,
) {
    let (mults_rb, mults_b2) = color_constants_v3(token, tf);
    let (chunks, rem) = data.as_chunks_mut::<8>();
    for chunk in chunks {
        let a = simd_mem::_mm256_loadu_si256(chunk);
        let b = _mm256_shuffle_epi8(a, perm1);
        let c = _mm256_mulhi_epi16(b, mults_rb);
        let d = _mm256_add_epi8(a, c);
        let e = _mm256_shuffle_epi8(d, perm2);
        let f = _mm256_mulhi_epi16(e, mults_b2);
        let g = _mm256_add_epi8(d, f);
        let out = _mm256_blendv_epi8(g, a, mask_ag);
        simd_mem::_mm256_storeu_si256(chunk, out);
    }
    if !rem.is_empty() {
        let mask_ag128 = _mm256_castsi256_si128(mask_ag);
        let perm1_128 = _mm256_castsi256_si128(perm1);
        let perm2_128 = _mm256_castsi256_si128(perm2);
        let mults_rb128 = _mm256_castsi256_si128(mults_rb);
        let mults_b2_128 = _mm256_castsi256_si128(mults_b2);
        let (c4, tail) = rem.as_chunks_mut::<4>();
        for chunk in c4 {
            let a = simd_mem::_mm_loadu_si128(chunk);
            let b = _mm_shuffle_epi8(a, perm1_128);
            let c = _mm_mulhi_epi16(b, mults_rb128);
            let d = _mm_add_epi8(a, c);
            let e = _mm_shuffle_epi8(d, perm2_128);
            let f = _mm_mulhi_epi16(e, mults_b2_128);
            let g = _mm_add_epi8(d, f);
            simd_mem::_mm_storeu_si128(chunk, _mm_blendv_epi8(g, a, mask_ag128));
        }
        let g2r = tf as u8 as i8;
        let g2b = (tf >> 8) as u8 as i8;
        let r2b = (tf >> 16) as u8 as i8;
        for px in tail {
            *px = transform_color_inverse_pixel(*px, g2r, g2b, r2b);
        }
    }
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_src_v3_entry(
    token: X64V3Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let (mask_ag, perm1, perm2) = color_perms_v3(token);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let s_row = &src[r * w..(r + 1) * w];
        let d_row = &mut dst[r * w..(r + 1) * w];

        // Coalesce adjacent blocks with identical (g2r, g2b, r2b) multipliers.
        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf == 0 {
                d_row[xs..xe].copy_from_slice(&s_row[xs..xe]);
            } else {
                transform_color_run_src_v3(
                    token,
                    &s_row[xs..xe],
                    &mut d_row[xs..xe],
                    tf,
                    mask_ag,
                    perm1,
                    perm2,
                );
            }
        }
    }
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_inplace_v3_entry(
    token: X64V3Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let (mask_ag, perm1, perm2) = color_perms_v3(token);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf != 0 {
                transform_color_run_inplace_v3(token, &mut row[xs..xe], tf, mask_ag, perm1, perm2);
            }
        }
    }
}

// --- AVX2 predictor kernels ---

#[attune(v3, inline(hint))]
fn average2_m256i(_token: X64V3Token, a: __m256i, b: __m256i, ones: __m256i) -> __m256i {
    let avg1 = _mm256_avg_epu8(a, b);
    let odd = _mm256_and_si256(_mm256_xor_si256(a, b), ones);
    _mm256_sub_epi8(avg1, odd)
}

#[attune(v3, inline(hint))]
fn average2_m128i_v3(_token: X64V3Token, a: __m128i, b: __m128i, ones: __m128i) -> __m128i {
    let avg1 = _mm_avg_epu8(a, b);
    let odd = _mm_and_si128(_mm_xor_si128(a, b), ones);
    _mm_sub_epi8(avg1, odd)
}

#[attune(v3, inline(hint))]
fn pred_0_v3(_token: X64V3Token, out: &mut [u32]) {
    let black = _mm256_set1_epi32(0xff00_0000_u32 as i32);
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for chunk in chunks {
        let v = simd_mem::_mm256_loadu_si256(chunk);
        simd_mem::_mm256_storeu_si256(chunk, _mm256_add_epi8(v, black));
    }
    let black128 = _mm256_castsi256_si128(black);
    let (c4, tail) = rem.as_chunks_mut::<4>();
    for chunk in c4 {
        let v = simd_mem::_mm_loadu_si128(chunk);
        simd_mem::_mm_storeu_si128(chunk, _mm_add_epi8(v, black128));
    }
    pred_0_scalar(tail);
}

#[attune(v3, inline(hint))]
fn pred_1_v3(_token: X64V3Token, out: &mut [u32], left_init: u32) {
    let bcast_7 = _mm256_set1_epi32(7);
    let mut prev = _mm256_set1_epi32(left_init as i32);
    let (chunks, rem) = out.as_chunks_mut::<8>();
    for chunk in chunks {
        let src = simd_mem::_mm256_loadu_si256(chunk);
        let s0 = _mm256_add_epi8(src, _mm256_slli_si256(src, 4));
        let s1 = _mm256_add_epi8(s0, _mm256_slli_si256(s0, 8));
        // Broadcast lane 3 of low 128-bit lane across high 128-bit lane, zero low 128-bit lane.
        // imm8 = 0x08: low lane zeroed (bit 3=1), high lane gets low lane of first operand (bits 5:4=0).
        let bcast_lo = _mm256_shuffle_epi32(s1, 0xff);
        let carry = _mm256_permute2x128_si256(bcast_lo, bcast_lo, 0x08);
        let sum2 = _mm256_add_epi8(s1, carry);
        let res = _mm256_add_epi8(sum2, prev);
        simd_mem::_mm256_storeu_si256(chunk, res);
        prev = _mm256_permutevar8x32_epi32(res, bcast_7);
    }
    let mut prev128 = _mm256_castsi256_si128(prev);
    let (c4, tail) = rem.as_chunks_mut::<4>();
    for chunk in c4 {
        let src = simd_mem::_mm_loadu_si128(chunk);
        let s0 = _mm_add_epi8(src, _mm_slli_si128(src, 4));
        let s1 = _mm_add_epi8(s0, _mm_slli_si128(s0, 8));
        let res = _mm_add_epi8(s1, prev128);
        simd_mem::_mm_storeu_si128(chunk, res);
        prev128 = _mm_shuffle_epi32(res, 0xff);
    }
    if !tail.is_empty() {
        let left = _mm_cvtsi128_si32(prev128) as u32;
        pred_1_scalar(tail, left);
    }
}

#[attune(v3, inline(hint))]
fn pred_add_v3(_token: X64V3Token, out: &mut [u32], pred: &[u32]) {
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (p8, p_rem) = pred.as_chunks::<8>();
    for (oc, pc) in o8.iter_mut().zip(p8.iter()) {
        let a = simd_mem::_mm256_loadu_si256(oc);
        let b = simd_mem::_mm256_loadu_si256(pc);
        simd_mem::_mm256_storeu_si256(oc, _mm256_add_epi8(a, b));
    }
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (p4, pt) = p_rem.as_chunks::<4>();
    for (oc, pc) in o4.iter_mut().zip(p4.iter()) {
        let a = simd_mem::_mm_loadu_si128(oc);
        let b = simd_mem::_mm_loadu_si128(pc);
        simd_mem::_mm_storeu_si128(oc, _mm_add_epi8(a, b));
    }
    pred_add_scalar(ot, pt);
}

#[attune(v3, inline(hint))]
fn pred_avg_v3(token: X64V3Token, out: &mut [u32], a: &[u32], b: &[u32]) {
    let ones = _mm256_set1_epi8(1);
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (a8, a_rem) = a.as_chunks::<8>();
    let (b8, b_rem) = b.as_chunks::<8>();
    for ((oc, ac), bc) in o8.iter_mut().zip(a8.iter()).zip(b8.iter()) {
        let av = simd_mem::_mm256_loadu_si256(ac);
        let bv = simd_mem::_mm256_loadu_si256(bc);
        let avg = average2_m256i(token, av, bv, ones);
        let src = simd_mem::_mm256_loadu_si256(oc);
        simd_mem::_mm256_storeu_si256(oc, _mm256_add_epi8(src, avg));
    }
    let ones128 = _mm256_castsi256_si128(ones);
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (a4, at) = a_rem.as_chunks::<4>();
    let (b4, bt) = b_rem.as_chunks::<4>();
    for ((oc, ac), bc) in o4.iter_mut().zip(a4.iter()).zip(b4.iter()) {
        let av = simd_mem::_mm_loadu_si128(ac);
        let bv = simd_mem::_mm_loadu_si128(bc);
        let avg = average2_m128i_v3(token, av, bv, ones128);
        let src = simd_mem::_mm_loadu_si128(oc);
        simd_mem::_mm_storeu_si128(oc, _mm_add_epi8(src, avg));
    }
    pred_avg_scalar(ot, at, bt);
}

#[attune(v3, inline(hint))]
fn pred_10_v3(
    token: X64V3Token,
    out: &mut [u32],
    tl: &[u32],
    t: &[u32],
    tr: &[u32],
    left_init: u32,
) {
    let ones256 = _mm256_set1_epi8(1);
    let ones128 = _mm256_castsi256_si128(ones256);
    let mut l_xmm = _mm_cvtsi32_si128(left_init as i32);

    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (tl8, tl_rem) = tl.as_chunks::<8>();
    let (t8, t_rem) = t.as_chunks::<8>();
    let (tr8, tr_rem) = tr.as_chunks::<8>();

    for (((oc, tlc), tc), trc) in o8.iter_mut().zip(tl8.iter()).zip(t8.iter()).zip(tr8.iter()) {
        let tv = simd_mem::_mm256_loadu_si256(tc);
        let trv = simd_mem::_mm256_loadu_si256(trc);
        let avg_ttr = average2_m256i(token, tv, trv, ones256);
        let mut avg_lo = _mm256_castsi256_si128(avg_ttr);
        let mut avg_hi = _mm256_extracti128_si256(avg_ttr, 1);

        for j in 0..4 {
            let tlv = _mm_cvtsi32_si128(tlc[j] as i32);
            let src = _mm_cvtsi32_si128(oc[j] as i32);
            let avg_ltl = average2_m128i_v3(token, l_xmm, tlv, ones128);
            let pred = average2_m128i_v3(token, avg_ltl, avg_lo, ones128);
            l_xmm = _mm_add_epi8(src, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            if j != 3 {
                avg_lo = _mm_srli_si128(avg_lo, 4);
            }
        }
        for j in 4..8 {
            let tlv = _mm_cvtsi32_si128(tlc[j] as i32);
            let src = _mm_cvtsi32_si128(oc[j] as i32);
            let avg_ltl = average2_m128i_v3(token, l_xmm, tlv, ones128);
            let pred = average2_m128i_v3(token, avg_ltl, avg_hi, ones128);
            l_xmm = _mm_add_epi8(src, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            if j != 7 {
                avg_hi = _mm_srli_si128(avg_hi, 4);
            }
        }
    }
    if !o_rem.is_empty() {
        pred_10_scalar(
            o_rem,
            tl_rem,
            t_rem,
            tr_rem,
            _mm_cvtsi128_si32(l_xmm) as u32,
        );
    }
}

/// Predictor 11 (Select) AVX2 kernel with 6-cycle serial critical path on `L`.
///
/// Precomputes `pa = sum|T - TL|` for 8 pixels at a time in AVX2 using
/// `_mm256_sad_epu8`, then keeps bytes 4..15 of `L`, `T`, `TL`, and `src`
/// identically zero so each pixel's dependency chain on `L` is only:
/// `vpsadbw` (3c) -> `vpcmpgtd` (1c) -> `vpblendvb` (1c) -> `vpaddb` (1c).
///
/// `upper_tl` has length `out.len() + 1`: `tl[i] == upper_tl[i]`, `t[i] == upper_tl[i + 1]`.
#[attune(v3, inline(hint))]
fn pred_11_v3(_token: X64V3Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];

    let mut l_xmm = _mm_cvtsi32_si128(left_init as i32);
    let mut tl_xmm = _mm_cvtsi32_si128(tl_all[0] as i32);

    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (tl8, tl_rem) = tl_all.as_chunks::<8>();
    let (t8, t_rem) = t_all.as_chunks::<8>();

    for ((oc, tlc), tc) in o8.iter_mut().zip(tl8.iter()).zip(t8.iter()) {
        // Compute pa = sum|T - TL| for all 8 pixels in parallel.
        let t256 = simd_mem::_mm256_loadu_si256(tc);
        let tl256 = simd_mem::_mm256_loadu_si256(tlc);
        let t_lo = _mm256_unpacklo_epi32(t256, t256);
        let tl_lo = _mm256_unpacklo_epi32(tl256, t256);
        let t_hi = _mm256_unpackhi_epi32(t256, t256);
        let tl_hi = _mm256_unpackhi_epi32(tl256, t256);
        let s_lo = _mm256_sad_epu8(t_lo, tl_lo);
        let s_hi = _mm256_sad_epu8(t_hi, tl_hi);
        let pa256 = _mm256_packs_epi32(s_lo, s_hi);

        let mut pa_lo = _mm256_castsi256_si128(pa256);
        let mut pa_hi = _mm256_extracti128_si256(pa256, 1);

        // Low 4 pixels
        for j in 0..4 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(oc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa_lo);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 3 {
                pa_lo = _mm_srli_si128(pa_lo, 4);
            }
        }
        // High 4 pixels
        for j in 4..8 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(oc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa_hi);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 7 {
                pa_hi = _mm_srli_si128(pa_hi, 4);
            }
        }
    }

    // 4-pixel tail using SSE/VEX
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_rem.as_chunks::<4>();
    let (t4, tt) = t_rem.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let t128 = simd_mem::_mm_loadu_si128(tc);
        let tl128 = simd_mem::_mm_loadu_si128(tlc);
        let s_lo = _mm_sad_epu8(
            _mm_unpacklo_epi32(t128, t128),
            _mm_unpacklo_epi32(tl128, t128),
        );
        let s_hi = _mm_sad_epu8(
            _mm_unpackhi_epi32(t128, t128),
            _mm_unpackhi_epi32(tl128, t128),
        );
        let mut pa = _mm_packs_epi32(s_lo, s_hi);
        for j in 0..4 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(oc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 3 {
                pa = _mm_srli_si128(pa, 4);
            }
        }
    }
    if !ot.is_empty() {
        pred_11_scalar(ot, tlt, tt, _mm_cvtsi128_si32(l_xmm) as u32);
    }
}

/// Predictor 12 (ClampedAddSubtractFull) AVX2 kernel with 4-cycle serial path on `L`.
#[attune(v3, inline(hint))]
fn pred_12_v3(_token: X64V3Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];

    let zero256 = _mm256_setzero_si256();
    let zero128 = _mm256_castsi256_si128(zero256);
    let mut l16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(left_init as i32), zero128);

    macro_rules! step12 {
        ($diff:expr, $dst:expr) => {{
            let all = _mm_add_epi16(l16, $diff);
            let pred = _mm_packus_epi16(all, all);
            let res = _mm_add_epi8(_mm_cvtsi32_si128($dst as i32), pred);
            $dst = _mm_cvtsi128_si32(res) as u32;
            l16 = _mm_unpacklo_epi8(res, zero128);
        }};
    }

    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (tl8, tl_rem) = tl_all.as_chunks::<8>();
    let (t8, t_rem) = t_all.as_chunks::<8>();

    for ((oc, tlc), tc) in o8.iter_mut().zip(tl8.iter()).zip(t8.iter()) {
        let t256 = simd_mem::_mm256_loadu_si256(tc);
        let tl256 = simd_mem::_mm256_loadu_si256(tlc);
        let diff_lo = _mm256_sub_epi16(
            _mm256_unpacklo_epi8(t256, zero256),
            _mm256_unpacklo_epi8(tl256, zero256),
        );
        let diff_hi = _mm256_sub_epi16(
            _mm256_unpackhi_epi8(t256, zero256),
            _mm256_unpackhi_epi8(tl256, zero256),
        );

        let d01 = _mm256_castsi256_si128(diff_lo);
        let d23 = _mm256_castsi256_si128(diff_hi);
        let d45 = _mm256_extracti128_si256(diff_lo, 1);
        let d67 = _mm256_extracti128_si256(diff_hi, 1);

        step12!(d01, oc[0]);
        step12!(_mm_srli_si128(d01, 8), oc[1]);
        step12!(d23, oc[2]);
        step12!(_mm_srli_si128(d23, 8), oc[3]);
        step12!(d45, oc[4]);
        step12!(_mm_srli_si128(d45, 8), oc[5]);
        step12!(d67, oc[6]);
        step12!(_mm_srli_si128(d67, 8), oc[7]);
    }

    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_rem.as_chunks::<4>();
    let (t4, tt) = t_rem.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let t128 = simd_mem::_mm_loadu_si128(tc);
        let tl128 = simd_mem::_mm_loadu_si128(tlc);
        let d01 = _mm_sub_epi16(
            _mm_unpacklo_epi8(t128, zero128),
            _mm_unpacklo_epi8(tl128, zero128),
        );
        let d23 = _mm_sub_epi16(
            _mm_unpackhi_epi8(t128, zero128),
            _mm_unpackhi_epi8(tl128, zero128),
        );
        step12!(d01, oc[0]);
        step12!(_mm_srli_si128(d01, 8), oc[1]);
        step12!(d23, oc[2]);
        step12!(_mm_srli_si128(d23, 8), oc[3]);
    }

    if !ot.is_empty() {
        let left = _mm_cvtsi128_si32(_mm_packus_epi16(l16, l16)) as u32;
        pred_12_scalar(ot, tlt, tt, left);
    }
}

/// Predictor 13 (ClampedAddSubtractHalf) VEX 128-bit kernel keeping `L` and `TL` unpacked in XMM.
#[attune(v3, inline(hint))]
fn pred_13_v3(_token: X64V3Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let zero = _mm_setzero_si128();
    let mut l16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(left_init as i32), zero);
    let mut tl16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(upper_tl[0] as i32), zero);

    for (dst, &tv) in out.iter_mut().zip(upper_tl[1..n + 1].iter()) {
        let t16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(tv as i32), zero);
        let ave = _mm_srli_epi16(_mm_add_epi16(l16, t16), 1);
        let diff = _mm_sub_epi16(ave, tl16);
        let b_gt_a = _mm_cmpgt_epi16(tl16, ave);
        let adj = _mm_sub_epi16(diff, b_gt_a);
        let pred16 = _mm_add_epi16(ave, _mm_srai_epi16(adj, 1));
        let pred8 = _mm_packus_epi16(pred16, pred16);
        let res = _mm_add_epi8(_mm_cvtsi32_si128(*dst as i32), pred8);
        *dst = _mm_cvtsi128_si32(res) as u32;
        l16 = _mm_unpacklo_epi8(res, zero);
        tl16 = t16;
    }
}

#[attune(v3, inline(hint))]
fn dispatch_predictor_run_v3(
    token: X64V3Token,
    predictor: u8,
    out: &mut [u32],
    upper: &[u32],
    run_start: usize,
    run_end: usize,
    left: u32,
) {
    let tl = &upper[run_start - 1..run_end - 1];
    let t = &upper[run_start..run_end];
    let tr = &upper[run_start + 1..run_end + 1];
    let upper_tl = &upper[run_start - 1..run_end];
    match predictor {
        0 => pred_0_v3(token, out),
        1 => pred_1_v3(token, out, left),
        2 => pred_add_v3(token, out, t),
        3 => pred_add_v3(token, out, tr),
        4 => pred_add_v3(token, out, tl),
        5 => pred_5_scalar(out, t, tr, left),
        6 => pred_6_scalar(out, tl, left),
        7 => pred_7_scalar(out, t, left),
        8 => pred_avg_v3(token, out, tl, t),
        9 => pred_avg_v3(token, out, t, tr),
        10 => pred_10_v3(token, out, tl, t, tr, left),
        11 => pred_11_v3(token, out, upper_tl, left),
        12 => pred_12_v3(token, out, upper_tl, left),
        13 => pred_13_v3(token, out, upper_tl, left),
        _ => {}
    }
}

#[attune(v3, inline(hint))]
fn pred_1_src_v3(_token: X64V3Token, src: &[u32], out: &mut [u32], left_init: u32) {
    let bcast_7 = _mm256_set1_epi32(7);
    let mut prev = _mm256_set1_epi32(left_init as i32);
    let (s8, s_rem) = src.as_chunks::<8>();
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    for (sc, oc) in s8.iter().zip(o8.iter_mut()) {
        let v = simd_mem::_mm256_loadu_si256(sc);
        let s0 = _mm256_add_epi8(v, _mm256_slli_si256(v, 4));
        let s1 = _mm256_add_epi8(s0, _mm256_slli_si256(s0, 8));
        let bcast_lo = _mm256_shuffle_epi32(s1, 0xff);
        let carry = _mm256_permute2x128_si256(bcast_lo, bcast_lo, 0x08);
        let sum2 = _mm256_add_epi8(s1, carry);
        let res = _mm256_add_epi8(sum2, prev);
        simd_mem::_mm256_storeu_si256(oc, res);
        prev = _mm256_permutevar8x32_epi32(res, bcast_7);
    }
    let mut prev128 = _mm256_castsi256_si128(prev);
    let (s4, st) = s_rem.as_chunks::<4>();
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    for (sc, oc) in s4.iter().zip(o4.iter_mut()) {
        let v = simd_mem::_mm_loadu_si128(sc);
        let s0 = _mm_add_epi8(v, _mm_slli_si128(v, 4));
        let s1 = _mm_add_epi8(s0, _mm_slli_si128(s0, 8));
        let res = _mm_add_epi8(s1, prev128);
        simd_mem::_mm_storeu_si128(oc, res);
        prev128 = _mm_shuffle_epi32(res, 0xff);
    }
    if !ot.is_empty() {
        let mut left = _mm_cvtsi128_si32(prev128) as u32;
        for (&sv, d) in st.iter().zip(ot.iter_mut()) {
            left = add_pixels_u32(sv, left);
            *d = left;
        }
    }
}

#[attune(v3, inline(hint))]
fn pred_add_src_v3(_token: X64V3Token, src: &[u32], out: &mut [u32], pred: &[u32]) {
    let (s8, s_rem) = src.as_chunks::<8>();
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (p8, p_rem) = pred.as_chunks::<8>();
    for ((sc, oc), pc) in s8.iter().zip(o8.iter_mut()).zip(p8.iter()) {
        let a = simd_mem::_mm256_loadu_si256(sc);
        let b = simd_mem::_mm256_loadu_si256(pc);
        simd_mem::_mm256_storeu_si256(oc, _mm256_add_epi8(a, b));
    }
    let (s4, st) = s_rem.as_chunks::<4>();
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (p4, pt) = p_rem.as_chunks::<4>();
    for ((sc, oc), pc) in s4.iter().zip(o4.iter_mut()).zip(p4.iter()) {
        let a = simd_mem::_mm_loadu_si128(sc);
        let b = simd_mem::_mm_loadu_si128(pc);
        simd_mem::_mm_storeu_si128(oc, _mm_add_epi8(a, b));
    }
    for ((&sv, d), &pv) in st.iter().zip(ot.iter_mut()).zip(pt.iter()) {
        *d = add_pixels_u32(sv, pv);
    }
}

#[attune(v3, inline(hint))]
fn pred_11_src_v3(
    _token: X64V3Token,
    src: &[u32],
    out: &mut [u32],
    upper_tl: &[u32],
    left_init: u32,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];

    let mut l_xmm = _mm_cvtsi32_si128(left_init as i32);
    let mut tl_xmm = _mm_cvtsi32_si128(tl_all[0] as i32);

    let (s8, s_rem) = src.as_chunks::<8>();
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (tl8, tl_rem) = tl_all.as_chunks::<8>();
    let (t8, t_rem) = t_all.as_chunks::<8>();

    for (((sc, oc), tlc), tc) in s8.iter().zip(o8.iter_mut()).zip(tl8.iter()).zip(t8.iter()) {
        let t256 = simd_mem::_mm256_loadu_si256(tc);
        let tl256 = simd_mem::_mm256_loadu_si256(tlc);
        let t_lo = _mm256_unpacklo_epi32(t256, t256);
        let tl_lo = _mm256_unpacklo_epi32(tl256, t256);
        let t_hi = _mm256_unpackhi_epi32(t256, t256);
        let tl_hi = _mm256_unpackhi_epi32(tl256, t256);
        let s_lo = _mm256_sad_epu8(t_lo, tl_lo);
        let s_hi = _mm256_sad_epu8(t_hi, tl_hi);
        let pa256 = _mm256_packs_epi32(s_lo, s_hi);

        let mut pa_lo = _mm256_castsi256_si128(pa256);
        let mut pa_hi = _mm256_extracti128_si256(pa256, 1);

        for j in 0..4 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(sc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa_lo);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 3 {
                pa_lo = _mm_srli_si128(pa_lo, 4);
            }
        }
        for j in 4..8 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(sc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa_hi);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 7 {
                pa_hi = _mm_srli_si128(pa_hi, 4);
            }
        }
    }

    let (s4, st) = s_rem.as_chunks::<4>();
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_rem.as_chunks::<4>();
    let (t4, tt) = t_rem.as_chunks::<4>();
    for (((sc, oc), tlc), tc) in s4.iter().zip(o4.iter_mut()).zip(tl4.iter()).zip(t4.iter()) {
        let t128 = simd_mem::_mm_loadu_si128(tc);
        let tl128 = simd_mem::_mm_loadu_si128(tlc);
        let s_lo = _mm_sad_epu8(
            _mm_unpacklo_epi32(t128, t128),
            _mm_unpacklo_epi32(tl128, t128),
        );
        let s_hi = _mm_sad_epu8(
            _mm_unpackhi_epi32(t128, t128),
            _mm_unpackhi_epi32(tl128, t128),
        );
        let mut pa = _mm_packs_epi32(s_lo, s_hi);
        for j in 0..4 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(sc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa);
            let pred = _mm_blendv_epi8(t_xmm, l_xmm, mask);
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 3 {
                pa = _mm_srli_si128(pa, 4);
            }
        }
    }
    if !ot.is_empty() {
        ot.copy_from_slice(st);
        pred_11_scalar(ot, tlt, tt, _mm_cvtsi128_si32(l_xmm) as u32);
    }
}

#[attune(v3, inline(hint))]
fn pred_12_src_v3(
    _token: X64V3Token,
    src: &[u32],
    out: &mut [u32],
    upper_tl: &[u32],
    left_init: u32,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];

    let zero256 = _mm256_setzero_si256();
    let zero128 = _mm256_castsi256_si128(zero256);
    let mut l16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(left_init as i32), zero128);

    macro_rules! step12_src {
        ($diff:expr, $s:expr, $d:expr) => {{
            let all = _mm_add_epi16(l16, $diff);
            let pred = _mm_packus_epi16(all, all);
            let res = _mm_add_epi8(_mm_cvtsi32_si128($s as i32), pred);
            $d = _mm_cvtsi128_si32(res) as u32;
            l16 = _mm_unpacklo_epi8(res, zero128);
        }};
    }

    let (s8, s_rem) = src.as_chunks::<8>();
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (tl8, tl_rem) = tl_all.as_chunks::<8>();
    let (t8, t_rem) = t_all.as_chunks::<8>();

    for (((sc, oc), tlc), tc) in s8.iter().zip(o8.iter_mut()).zip(tl8.iter()).zip(t8.iter()) {
        let t256 = simd_mem::_mm256_loadu_si256(tc);
        let tl256 = simd_mem::_mm256_loadu_si256(tlc);
        let diff_lo = _mm256_sub_epi16(
            _mm256_unpacklo_epi8(t256, zero256),
            _mm256_unpacklo_epi8(tl256, zero256),
        );
        let diff_hi = _mm256_sub_epi16(
            _mm256_unpackhi_epi8(t256, zero256),
            _mm256_unpackhi_epi8(tl256, zero256),
        );
        let d01 = _mm256_castsi256_si128(diff_lo);
        let d23 = _mm256_castsi256_si128(diff_hi);
        let d45 = _mm256_extracti128_si256(diff_lo, 1);
        let d67 = _mm256_extracti128_si256(diff_hi, 1);

        step12_src!(d01, sc[0], oc[0]);
        step12_src!(_mm_srli_si128(d01, 8), sc[1], oc[1]);
        step12_src!(d23, sc[2], oc[2]);
        step12_src!(_mm_srli_si128(d23, 8), sc[3], oc[3]);
        step12_src!(d45, sc[4], oc[4]);
        step12_src!(_mm_srli_si128(d45, 8), sc[5], oc[5]);
        step12_src!(d67, sc[6], oc[6]);
        step12_src!(_mm_srli_si128(d67, 8), sc[7], oc[7]);
    }

    if !o_rem.is_empty() {
        o_rem.copy_from_slice(s_rem);
        let left = _mm_cvtsi128_si32(_mm_packus_epi16(l16, l16)) as u32;
        pred_12_scalar(o_rem, tl_rem, t_rem, left);
    }
}

#[attune(v3, inline(hint))]
fn dispatch_predictor_run_src_v3(
    token: X64V3Token,
    predictor: u8,
    src: &[u32],
    out: &mut [u32],
    upper: &[u32],
    run_start: usize,
    run_end: usize,
    left: u32,
) {
    match predictor {
        1 => pred_1_src_v3(token, src, out, left),
        2 => pred_add_src_v3(token, src, out, &upper[run_start..run_end]),
        3 => pred_add_src_v3(token, src, out, &upper[run_start + 1..run_end + 1]),
        4 => pred_add_src_v3(token, src, out, &upper[run_start - 1..run_end - 1]),
        11 => pred_11_src_v3(token, src, out, &upper[run_start - 1..run_end], left),
        12 => pred_12_src_v3(token, src, out, &upper[run_start - 1..run_end], left),
        _ => {
            out.copy_from_slice(src);
            dispatch_predictor_run_v3(token, predictor, out, upper, run_start, run_end, left);
        }
    }
}

/// Monolithic AVX2 strip predictor transform with adjacent-block coalescing
/// and zero-copy out-of-place fusion for hot modes (1, 2, 3, 4, 11, 12).
#[attune(wrap)]
pub(crate) fn apply_predictor_strip_v3_entry(
    token: X64V3Token,
    in_rows: Option<&[u32]>,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mut r_start = 0usize;

    if let Some(src_all) = in_rows {
        if y_start == 0 {
            let src0 = &src_all[..w];
            let row0 = &mut strip_buf[w..2 * w];
            row0[0] = add_pixels_u32(src0[0], 0xff00_0000);
            if w > 1 {
                let left0 = row0[0];
                pred_1_src_v3(token, &src0[1..], &mut row0[1..], left0);
            }
            r_start = 1;
        }

        for r in r_start..num_rows {
            let y = y_start + r;
            let src_row = &src_all[r * w..(r + 1) * w];
            let row_off = (r + 1) * w;
            strip_buf[row_off] = add_pixels_u32(src_row[0], strip_buf[row_off - w]);
            if w <= 1 {
                continue;
            }
            let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
            let upper = &prev_and_col0[row_off - w..row_off + 1];
            let left0 = prev_and_col0[row_off];
            let cur_tail = &mut cur_rest[..w - 1];
            let src_tail = &src_row[1..w];

            let row_block_base = (y >> size_bits) * bx_count;
            let mut run_start = 0usize;
            let mut run_end = 0usize;
            let mut run_pred = 255u8;

            for bx in 0..bx_count {
                let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
                let xs = (bx << size_bits).max(1);
                let xe = ((bx + 1) << size_bits).min(w);
                if pred == run_pred && xs == run_end {
                    run_end = xe;
                } else {
                    if run_start < run_end {
                        let left = if run_start == 1 {
                            left0
                        } else {
                            cur_tail[run_start - 2]
                        };
                        dispatch_predictor_run_src_v3(
                            token,
                            run_pred,
                            &src_tail[run_start - 1..run_end - 1],
                            &mut cur_tail[run_start - 1..run_end - 1],
                            upper,
                            run_start,
                            run_end,
                            left,
                        );
                    }
                    run_pred = pred;
                    run_start = xs;
                    run_end = xe;
                }
            }
            if run_start < run_end {
                let left = if run_start == 1 {
                    left0
                } else {
                    cur_tail[run_start - 2]
                };
                dispatch_predictor_run_src_v3(
                    token,
                    run_pred,
                    &src_tail[run_start - 1..run_end - 1],
                    &mut cur_tail[run_start - 1..run_end - 1],
                    upper,
                    run_start,
                    run_end,
                    left,
                );
            }
        }
        return;
    }

    if y_start == 0 {
        let row0 = &mut strip_buf[w..2 * w];
        row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
        if w > 1 {
            let left0 = row0[0];
            pred_1_v3(token, &mut row0[1..], left0);
        }
        r_start = 1;
    }

    for r in r_start..num_rows {
        let y = y_start + r;
        let row_off = (r + 1) * w;
        strip_buf[row_off] = add_pixels_u32(strip_buf[row_off], strip_buf[row_off - w]);
        if w <= 1 {
            continue;
        }
        let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
        let upper = &prev_and_col0[row_off - w..row_off + 1];
        let left0 = prev_and_col0[row_off];
        let cur_tail = &mut cur_rest[..w - 1];

        let row_block_base = (y >> size_bits) * bx_count;
        let mut run_start = 0usize;
        let mut run_end = 0usize;
        let mut run_pred = 255u8;

        for bx in 0..bx_count {
            let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
            let xs = (bx << size_bits).max(1);
            let xe = ((bx + 1) << size_bits).min(w);
            if pred == run_pred && xs == run_end {
                run_end = xe;
            } else {
                if run_start < run_end {
                    let left = if run_start == 1 {
                        left0
                    } else {
                        cur_tail[run_start - 2]
                    };
                    dispatch_predictor_run_v3(
                        token,
                        run_pred,
                        &mut cur_tail[run_start - 1..run_end - 1],
                        upper,
                        run_start,
                        run_end,
                        left,
                    );
                }
                run_pred = pred;
                run_start = xs;
                run_end = xe;
            }
        }
        if run_start < run_end {
            let left = if run_start == 1 {
                left0
            } else {
                cur_tail[run_start - 2]
            };
            dispatch_predictor_run_v3(
                token,
                run_pred,
                &mut cur_tail[run_start - 1..run_end - 1],
                upper,
                run_start,
                run_end,
                left,
            );
        }
    }
}

// =============================================================================
// x86_64 V1 (SSE2) — 128-bit inverse transforms
// =============================================================================

#[attune(wrap)]
pub(crate) fn add_green_inplace_sse2_entry(_token: X64V1Token, data: &mut [u32]) {
    let (chunks, tail) = data.as_chunks_mut::<4>();
    for chunk in chunks {
        let inp = simd_mem::_mm_loadu_si128(chunk);
        let shifted = _mm_srli_epi16(inp, 8);
        let b = _mm_shufflelo_epi16(shifted, 0xa0);
        let c = _mm_shufflehi_epi16(b, 0xa0);
        simd_mem::_mm_storeu_si128(chunk, _mm_add_epi8(inp, c));
    }
    for px in tail {
        *px = add_green_pixel(*px);
    }
}

#[attune(v1, inline(hint))]
fn transform_color_run_sse2_core(
    _token: X64V1Token,
    inp: __m128i,
    mults_rb: __m128i,
    mults_b2: __m128i,
    mask_ag: __m128i,
) -> __m128i {
    let a = _mm_and_si128(inp, mask_ag);
    let b = _mm_shufflelo_epi16(a, 0xa0);
    let c = _mm_shufflehi_epi16(b, 0xa0);
    let d = _mm_mulhi_epi16(c, mults_rb);
    let e = _mm_add_epi8(inp, d);
    let f = _mm_slli_epi16(e, 8);
    let g = _mm_mulhi_epi16(f, mults_b2);
    let h = _mm_srli_epi32(g, 8);
    let i = _mm_add_epi8(h, f);
    let j = _mm_srli_epi16(i, 8);
    _mm_or_si128(j, a)
}

#[attune(v1, inline(hint))]
fn color_constants_sse2(_token: X64V1Token, tf: u32) -> (__m128i, __m128i) {
    let g2r = tf as u8 as i8;
    let g2b = (tf >> 8) as u8 as i8;
    let r2b = (tf >> 16) as u8 as i8;
    let cst_g2r = ((g2r as i16) << 3) as u16;
    let cst_g2b = ((g2b as i16) << 3) as u16;
    let cst_r2b = ((r2b as i16) << 3) as u16;
    let mults_rb = _mm_set1_epi32((((cst_g2r as u32) << 16) | (cst_g2b as u32)) as i32);
    let mults_b2 = _mm_set1_epi32(((cst_r2b as u32) << 16) as i32);
    (mults_rb, mults_b2)
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_src_sse2_entry(
    token: X64V1Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mask_ag = _mm_set1_epi32(0xff00_ff00_u32 as i32);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let s_row = &src[r * w..(r + 1) * w];
        let d_row = &mut dst[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf == 0 {
                d_row[xs..xe].copy_from_slice(&s_row[xs..xe]);
            } else {
                let (mults_rb, mults_b2) = color_constants_sse2(token, tf);
                let (s4, st) = s_row[xs..xe].as_chunks::<4>();
                let (d4, dt) = d_row[xs..xe].as_chunks_mut::<4>();
                for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
                    let inp = simd_mem::_mm_loadu_si128(sc);
                    let out =
                        transform_color_run_sse2_core(token, inp, mults_rb, mults_b2, mask_ag);
                    simd_mem::_mm_storeu_si128(dc, out);
                }
                let g2r = tf as u8 as i8;
                let g2b = (tf >> 8) as u8 as i8;
                let r2b = (tf >> 16) as u8 as i8;
                for (&s, d) in st.iter().zip(dt.iter_mut()) {
                    *d = transform_color_inverse_pixel(s, g2r, g2b, r2b);
                }
            }
        }
    }
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_inplace_sse2_entry(
    token: X64V1Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mask_ag = _mm_set1_epi32(0xff00_ff00_u32 as i32);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf != 0 {
                let (mults_rb, mults_b2) = color_constants_sse2(token, tf);
                let (c4, tail) = row[xs..xe].as_chunks_mut::<4>();
                for chunk in c4 {
                    let inp = simd_mem::_mm_loadu_si128(chunk);
                    let out =
                        transform_color_run_sse2_core(token, inp, mults_rb, mults_b2, mask_ag);
                    simd_mem::_mm_storeu_si128(chunk, out);
                }
                let g2r = tf as u8 as i8;
                let g2b = (tf >> 8) as u8 as i8;
                let r2b = (tf >> 16) as u8 as i8;
                for px in tail {
                    *px = transform_color_inverse_pixel(*px, g2r, g2b, r2b);
                }
            }
        }
    }
}

#[attune(v1, inline(hint))]
fn pred_0_sse2(_token: X64V1Token, out: &mut [u32]) {
    let black = _mm_set1_epi32(0xff00_0000_u32 as i32);
    let (c4, tail) = out.as_chunks_mut::<4>();
    for chunk in c4 {
        let v = simd_mem::_mm_loadu_si128(chunk);
        simd_mem::_mm_storeu_si128(chunk, _mm_add_epi8(v, black));
    }
    pred_0_scalar(tail);
}

#[attune(v1, inline(hint))]
fn pred_1_sse2(_token: X64V1Token, out: &mut [u32], left_init: u32) {
    let mut prev = _mm_set1_epi32(left_init as i32);
    let (c4, tail) = out.as_chunks_mut::<4>();
    for chunk in c4 {
        let src = simd_mem::_mm_loadu_si128(chunk);
        let s0 = _mm_add_epi8(src, _mm_slli_si128(src, 4));
        let s1 = _mm_add_epi8(s0, _mm_slli_si128(s0, 8));
        let res = _mm_add_epi8(s1, prev);
        simd_mem::_mm_storeu_si128(chunk, res);
        prev = _mm_shuffle_epi32(res, 0xff);
    }
    if !tail.is_empty() {
        pred_1_scalar(tail, _mm_cvtsi128_si32(prev) as u32);
    }
}

#[attune(v1, inline(hint))]
fn pred_add_sse2(_token: X64V1Token, out: &mut [u32], pred: &[u32]) {
    let (o4, ot) = out.as_chunks_mut::<4>();
    let (p4, pt) = pred.as_chunks::<4>();
    for (oc, pc) in o4.iter_mut().zip(p4.iter()) {
        let a = simd_mem::_mm_loadu_si128(oc);
        let b = simd_mem::_mm_loadu_si128(pc);
        simd_mem::_mm_storeu_si128(oc, _mm_add_epi8(a, b));
    }
    pred_add_scalar(ot, pt);
}

#[attune(v1, inline(hint))]
fn pred_avg_sse2(_token: X64V1Token, out: &mut [u32], a: &[u32], b: &[u32]) {
    let ones = _mm_set1_epi8(1);
    let (o4, ot) = out.as_chunks_mut::<4>();
    let (a4, at) = a.as_chunks::<4>();
    let (b4, bt) = b.as_chunks::<4>();
    for ((oc, ac), bc) in o4.iter_mut().zip(a4.iter()).zip(b4.iter()) {
        let av = simd_mem::_mm_loadu_si128(ac);
        let bv = simd_mem::_mm_loadu_si128(bc);
        let avg = _mm_sub_epi8(
            _mm_avg_epu8(av, bv),
            _mm_and_si128(_mm_xor_si128(av, bv), ones),
        );
        let src = simd_mem::_mm_loadu_si128(oc);
        simd_mem::_mm_storeu_si128(oc, _mm_add_epi8(src, avg));
    }
    pred_avg_scalar(ot, at, bt);
}

#[attune(v1, inline(hint))]
fn pred_11_sse2(_token: X64V1Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];
    let mut l_xmm = _mm_cvtsi32_si128(left_init as i32);
    let mut tl_xmm = _mm_cvtsi32_si128(tl_all[0] as i32);

    let (o4, ot) = out.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_all.as_chunks::<4>();
    let (t4, tt) = t_all.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let t128 = simd_mem::_mm_loadu_si128(tc);
        let tl128 = simd_mem::_mm_loadu_si128(tlc);
        let s_lo = _mm_sad_epu8(
            _mm_unpacklo_epi32(t128, t128),
            _mm_unpacklo_epi32(tl128, t128),
        );
        let s_hi = _mm_sad_epu8(
            _mm_unpackhi_epi32(t128, t128),
            _mm_unpackhi_epi32(tl128, t128),
        );
        let mut pa = _mm_packs_epi32(s_lo, s_hi);
        for j in 0..4 {
            let t_xmm = _mm_cvtsi32_si128(tc[j] as i32);
            let src_xmm = _mm_cvtsi32_si128(oc[j] as i32);
            let pb = _mm_sad_epu8(l_xmm, tl_xmm);
            let mask = _mm_cmpgt_epi32(pb, pa);
            let pred = _mm_or_si128(_mm_and_si128(mask, l_xmm), _mm_andnot_si128(mask, t_xmm));
            l_xmm = _mm_add_epi8(src_xmm, pred);
            oc[j] = _mm_cvtsi128_si32(l_xmm) as u32;
            tl_xmm = t_xmm;
            if j != 3 {
                pa = _mm_srli_si128(pa, 4);
            }
        }
    }
    if !ot.is_empty() {
        pred_11_scalar(ot, tlt, tt, _mm_cvtsi128_si32(l_xmm) as u32);
    }
}

#[attune(v1, inline(hint))]
fn pred_12_sse2(_token: X64V1Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];
    let zero = _mm_setzero_si128();
    let mut l16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(left_init as i32), zero);

    macro_rules! step12 {
        ($diff:expr, $dst:expr) => {{
            let all = _mm_add_epi16(l16, $diff);
            let pred = _mm_packus_epi16(all, all);
            let res = _mm_add_epi8(_mm_cvtsi32_si128($dst as i32), pred);
            $dst = _mm_cvtsi128_si32(res) as u32;
            l16 = _mm_unpacklo_epi8(res, zero);
        }};
    }

    let (o4, ot) = out.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_all.as_chunks::<4>();
    let (t4, tt) = t_all.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let t128 = simd_mem::_mm_loadu_si128(tc);
        let tl128 = simd_mem::_mm_loadu_si128(tlc);
        let d01 = _mm_sub_epi16(
            _mm_unpacklo_epi8(t128, zero),
            _mm_unpacklo_epi8(tl128, zero),
        );
        let d23 = _mm_sub_epi16(
            _mm_unpackhi_epi8(t128, zero),
            _mm_unpackhi_epi8(tl128, zero),
        );
        step12!(d01, oc[0]);
        step12!(_mm_srli_si128(d01, 8), oc[1]);
        step12!(d23, oc[2]);
        step12!(_mm_srli_si128(d23, 8), oc[3]);
    }
    if !ot.is_empty() {
        let left = _mm_cvtsi128_si32(_mm_packus_epi16(l16, l16)) as u32;
        pred_12_scalar(ot, tlt, tt, left);
    }
}

#[attune(v1, inline(hint))]
fn pred_13_sse2(_token: X64V1Token, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let zero = _mm_setzero_si128();
    let mut l16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(left_init as i32), zero);
    let mut tl16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(upper_tl[0] as i32), zero);

    for (dst, &tv) in out.iter_mut().zip(upper_tl[1..n + 1].iter()) {
        let t16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(tv as i32), zero);
        let ave = _mm_srli_epi16(_mm_add_epi16(l16, t16), 1);
        let diff = _mm_sub_epi16(ave, tl16);
        let b_gt_a = _mm_cmpgt_epi16(tl16, ave);
        let adj = _mm_sub_epi16(diff, b_gt_a);
        let pred16 = _mm_add_epi16(ave, _mm_srai_epi16(adj, 1));
        let pred8 = _mm_packus_epi16(pred16, pred16);
        let res = _mm_add_epi8(_mm_cvtsi32_si128(*dst as i32), pred8);
        *dst = _mm_cvtsi128_si32(res) as u32;
        l16 = _mm_unpacklo_epi8(res, zero);
        tl16 = t16;
    }
}

#[attune(wrap)]
pub(crate) fn apply_predictor_strip_sse2_entry(
    token: X64V1Token,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mut r_start = 0usize;

    if y_start == 0 {
        let row0 = &mut strip_buf[w..2 * w];
        row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
        if w > 1 {
            let left0 = row0[0];
            pred_1_sse2(token, &mut row0[1..], left0);
        }
        r_start = 1;
    }

    for r in r_start..num_rows {
        let y = y_start + r;
        let row_off = (r + 1) * w;
        strip_buf[row_off] = add_pixels_u32(strip_buf[row_off], strip_buf[row_off - w]);
        if w <= 1 {
            continue;
        }
        let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
        let upper = &prev_and_col0[row_off - w..row_off + 1];
        let left0 = prev_and_col0[row_off];
        let cur_tail = &mut cur_rest[..w - 1];

        let row_block_base = (y >> size_bits) * bx_count;
        let mut run_start = 0usize;
        let mut run_end = 0usize;
        let mut run_pred = 255u8;

        for bx in 0..bx_count {
            let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
            let xs = (bx << size_bits).max(1);
            let xe = ((bx + 1) << size_bits).min(w);
            if pred == run_pred && xs == run_end {
                run_end = xe;
            } else {
                if run_start < run_end {
                    let left = if run_start == 1 {
                        left0
                    } else {
                        cur_tail[run_start - 2]
                    };
                    let out = &mut cur_tail[run_start - 1..run_end - 1];
                    let tl = &upper[run_start - 1..run_end - 1];
                    let t = &upper[run_start..run_end];
                    let tr = &upper[run_start + 1..run_end + 1];
                    let upper_tl = &upper[run_start - 1..run_end];
                    match run_pred {
                        0 => pred_0_sse2(token, out),
                        1 => pred_1_sse2(token, out, left),
                        2 => pred_add_sse2(token, out, t),
                        3 => pred_add_sse2(token, out, tr),
                        4 => pred_add_sse2(token, out, tl),
                        5 => pred_5_scalar(out, t, tr, left),
                        6 => pred_6_scalar(out, tl, left),
                        7 => pred_7_scalar(out, t, left),
                        8 => pred_avg_sse2(token, out, tl, t),
                        9 => pred_avg_sse2(token, out, t, tr),
                        10 => pred_10_scalar(out, tl, t, tr, left),
                        11 => pred_11_sse2(token, out, upper_tl, left),
                        12 => pred_12_sse2(token, out, upper_tl, left),
                        13 => pred_13_sse2(token, out, upper_tl, left),
                        _ => {}
                    }
                }
                run_pred = pred;
                run_start = xs;
                run_end = xe;
            }
        }
        if run_start < run_end {
            let left = if run_start == 1 {
                left0
            } else {
                cur_tail[run_start - 2]
            };
            let out = &mut cur_tail[run_start - 1..run_end - 1];
            let tl = &upper[run_start - 1..run_end - 1];
            let t = &upper[run_start..run_end];
            let tr = &upper[run_start + 1..run_end + 1];
            let upper_tl = &upper[run_start - 1..run_end];
            match run_pred {
                0 => pred_0_sse2(token, out),
                1 => pred_1_sse2(token, out, left),
                2 => pred_add_sse2(token, out, t),
                3 => pred_add_sse2(token, out, tr),
                4 => pred_add_sse2(token, out, tl),
                5 => pred_5_scalar(out, t, tr, left),
                6 => pred_6_scalar(out, tl, left),
                7 => pred_7_scalar(out, t, left),
                8 => pred_avg_sse2(token, out, tl, t),
                9 => pred_avg_sse2(token, out, t, tr),
                10 => pred_10_scalar(out, tl, t, tr, left),
                11 => pred_11_sse2(token, out, upper_tl, left),
                12 => pred_12_sse2(token, out, upper_tl, left),
                13 => pred_13_sse2(token, out, upper_tl, left),
                _ => {}
            }
        }
    }
}

// =============================================================================
// aarch64 NEON — 128-bit native inverse transforms (LE [B, G, R, A])
// =============================================================================

#[attune(wrap)]
pub(crate) fn add_green_inplace_neon_entry(_token: NeonToken, data: &mut [u32]) {
    let shuf = simd_mem_neon::vld1q_u8(&[
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ]);
    let (chunks, rem) = data.as_chunks_mut::<8>();
    for chunk in chunks {
        let bytes: &mut [u8; 32] = bytemuck::cast_mut(chunk);
        let (b0, b1) = bytes.split_at_mut(16);
        let b0: &mut [u8; 16] = b0.try_into().unwrap();
        let b1: &mut [u8; 16] = b1.try_into().unwrap();
        let i0 = simd_mem_neon::vld1q_u8(b0);
        let i1 = simd_mem_neon::vld1q_u8(b1);
        simd_mem_neon::vst1q_u8(b0, vaddq_u8(i0, vqtbl1q_u8(i0, shuf)));
        simd_mem_neon::vst1q_u8(b1, vaddq_u8(i1, vqtbl1q_u8(i1, shuf)));
    }
    let (c4, tail) = rem.as_chunks_mut::<4>();
    for chunk in c4 {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let inp = simd_mem_neon::vld1q_u8(bytes);
        simd_mem_neon::vst1q_u8(bytes, vaddq_u8(inp, vqtbl1q_u8(inp, shuf)));
    }
    for px in tail {
        *px = add_green_pixel(*px);
    }
}

#[attune(wrap)]
pub(crate) fn add_green_src_neon_entry(_token: NeonToken, src: &[u32], dst: &mut [u32]) {
    let shuf = simd_mem_neon::vld1q_u8(&[
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    ]);
    let (s8, s_rem) = src.as_chunks::<8>();
    let (d8, d_rem) = dst.as_chunks_mut::<8>();
    for (sc, dc) in s8.iter().zip(d8.iter_mut()) {
        let sb: &[u8; 32] = bytemuck::cast_ref(sc);
        let db: &mut [u8; 32] = bytemuck::cast_mut(dc);
        let (sb0, sb1) = sb.split_at(16);
        let (db0, db1) = db.split_at_mut(16);
        let i0 = simd_mem_neon::vld1q_u8(sb0.try_into().unwrap());
        let i1 = simd_mem_neon::vld1q_u8(sb1.try_into().unwrap());
        simd_mem_neon::vst1q_u8(db0.try_into().unwrap(), vaddq_u8(i0, vqtbl1q_u8(i0, shuf)));
        simd_mem_neon::vst1q_u8(db1.try_into().unwrap(), vaddq_u8(i1, vqtbl1q_u8(i1, shuf)));
    }
    let (s4, st) = s_rem.as_chunks::<4>();
    let (d4, dt) = d_rem.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
        let inp = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(sc));
        simd_mem_neon::vst1q_u8(
            bytemuck::cast_mut::<[u32; 4], [u8; 16]>(dc),
            vaddq_u8(inp, vqtbl1q_u8(inp, shuf)),
        );
    }
    for (&s, d) in st.iter().zip(dt.iter_mut()) {
        *d = add_green_pixel(s);
    }
}

#[attune(neon, inline(hint))]
fn transform_color_16_neon(
    _token: NeonToken,
    px: uint8x16x4_t,
    g2r: i16,
    g2b: i16,
    r2b: i16,
) -> uint8x16x4_t {
    let (b, g, r, a) = (px.0, px.1, px.2, px.3);
    let g_s8 = vreinterpretq_s8_u8(g);
    let g_lo = vmovl_s8(vget_low_s8(g_s8));
    let g_hi = vmovl_high_s8(g_s8);

    let dr_lo = vshrn_n_s16::<5>(vmulq_n_s16(g_lo, g2r));
    let dr_hi = vshrn_n_s16::<5>(vmulq_n_s16(g_hi, g2r));
    let r_new = vaddq_u8(r, vreinterpretq_u8_s8(vcombine_s8(dr_lo, dr_hi)));

    let r_s8 = vreinterpretq_s8_u8(r_new);
    let r_lo = vmovl_s8(vget_low_s8(r_s8));
    let r_hi = vmovl_high_s8(r_s8);

    let db1_lo = vshrn_n_s16::<5>(vmulq_n_s16(g_lo, g2b));
    let db1_hi = vshrn_n_s16::<5>(vmulq_n_s16(g_hi, g2b));
    let db2_lo = vshrn_n_s16::<5>(vmulq_n_s16(r_lo, r2b));
    let db2_hi = vshrn_n_s16::<5>(vmulq_n_s16(r_hi, r2b));
    let b_new = vaddq_u8(
        vaddq_u8(b, vreinterpretq_u8_s8(vcombine_s8(db1_lo, db1_hi))),
        vreinterpretq_u8_s8(vcombine_s8(db2_lo, db2_hi)),
    );
    uint8x16x4_t(b_new, g, r_new, a)
}

#[attune(neon, inline(hint))]
fn transform_color_run_src_neon(token: NeonToken, src: &[u32], dst: &mut [u32], tf: u32) {
    let g2r_i8 = tf as u8 as i8;
    let g2b_i8 = (tf >> 8) as u8 as i8;
    let r2b_i8 = (tf >> 16) as u8 as i8;
    let (g2r, g2b, r2b) = (i16::from(g2r_i8), i16::from(g2b_i8), i16::from(r2b_i8));
    let (s16, s_rem) = src.as_chunks::<16>();
    let (d16, d_rem) = dst.as_chunks_mut::<16>();
    for (sc, dc) in s16.iter().zip(d16.iter_mut()) {
        let px = simd_mem_neon::vld4q_u8(bytemuck::cast_ref::<[u32; 16], [u8; 64]>(sc));
        let out = transform_color_16_neon(token, px, g2r, g2b, r2b);
        simd_mem_neon::vst4q_u8(bytemuck::cast_mut::<[u32; 16], [u8; 64]>(dc), out);
    }
    for (&s, d) in s_rem.iter().zip(d_rem.iter_mut()) {
        *d = transform_color_inverse_pixel(s, g2r_i8, g2b_i8, r2b_i8);
    }
}

#[attune(neon, inline(hint))]
fn transform_color_run_inplace_neon(token: NeonToken, data: &mut [u32], tf: u32) {
    let g2r_i8 = tf as u8 as i8;
    let g2b_i8 = (tf >> 8) as u8 as i8;
    let r2b_i8 = (tf >> 16) as u8 as i8;
    let (g2r, g2b, r2b) = (i16::from(g2r_i8), i16::from(g2b_i8), i16::from(r2b_i8));
    let (c16, rem) = data.as_chunks_mut::<16>();
    for chunk in c16 {
        let bytes: &mut [u8; 64] = bytemuck::cast_mut(chunk);
        let px = simd_mem_neon::vld4q_u8(bytes);
        let out = transform_color_16_neon(token, px, g2r, g2b, r2b);
        simd_mem_neon::vst4q_u8(bytes, out);
    }
    for px in rem {
        *px = transform_color_inverse_pixel(*px, g2r_i8, g2b_i8, r2b_i8);
    }
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_src_neon_entry(
    token: NeonToken,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let s_row = &src[r * w..(r + 1) * w];
        let d_row = &mut dst[r * w..(r + 1) * w];
        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf == 0 {
                d_row[xs..xe].copy_from_slice(&s_row[xs..xe]);
            } else {
                transform_color_run_src_neon(token, &s_row[xs..xe], &mut d_row[xs..xe], tf);
            }
        }
    }
}

#[attune(wrap)]
pub(crate) fn transform_color_strip_inplace_neon_entry(
    token: NeonToken,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];
        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf != 0 {
                transform_color_run_inplace_neon(token, &mut row[xs..xe], tf);
            }
        }
    }
}

#[attune(neon, inline(hint))]
fn pred_0_neon(_token: NeonToken, out: &mut [u32]) {
    let black = vreinterpretq_u8_u32(vdupq_n_u32(0xff00_0000));
    let (o8, rem) = out.as_chunks_mut::<8>();
    for chunk in o8 {
        let b: &mut [u8; 32] = bytemuck::cast_mut(chunk);
        let (b0, b1) = b.split_at_mut(16);
        let b0: &mut [u8; 16] = b0.try_into().unwrap();
        let b1: &mut [u8; 16] = b1.try_into().unwrap();
        simd_mem_neon::vst1q_u8(b0, vaddq_u8(simd_mem_neon::vld1q_u8(b0), black));
        simd_mem_neon::vst1q_u8(b1, vaddq_u8(simd_mem_neon::vld1q_u8(b1), black));
    }
    let (o4, tail) = rem.as_chunks_mut::<4>();
    for chunk in o4 {
        let b: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        simd_mem_neon::vst1q_u8(b, vaddq_u8(simd_mem_neon::vld1q_u8(b), black));
    }
    pred_0_scalar(tail);
}

#[attune(neon, inline(hint))]
fn pred_1_neon(_token: NeonToken, out: &mut [u32], left_init: u32) {
    let zero = vdupq_n_u8(0);
    let mut prev = vreinterpretq_u8_u32(vdupq_n_u32(left_init));
    let (o4, tail) = out.as_chunks_mut::<4>();
    for chunk in o4 {
        let b: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let src = simd_mem_neon::vld1q_u8(b);
        let s0 = vaddq_u8(src, vextq_u8::<12>(zero, src));
        let s1 = vaddq_u8(s0, vextq_u8::<8>(zero, s0));
        let res = vaddq_u8(s1, prev);
        simd_mem_neon::vst1q_u8(b, res);
        prev = vreinterpretq_u8_u32(vdupq_laneq_u32::<3>(vreinterpretq_u32_u8(res)));
    }
    if !tail.is_empty() {
        pred_1_scalar(tail, vgetq_lane_u32::<0>(vreinterpretq_u32_u8(prev)));
    }
}

#[attune(neon, inline(hint))]
fn pred_add_neon(_token: NeonToken, out: &mut [u32], pred: &[u32]) {
    let (o8, o_rem) = out.as_chunks_mut::<8>();
    let (p8, p_rem) = pred.as_chunks::<8>();
    for (oc, pc) in o8.iter_mut().zip(p8.iter()) {
        let ob: &mut [u8; 32] = bytemuck::cast_mut(oc);
        let pb: &[u8; 32] = bytemuck::cast_ref(pc);
        let (ob0, ob1) = ob.split_at_mut(16);
        let (pb0, pb1) = pb.split_at(16);
        let ob0: &mut [u8; 16] = ob0.try_into().unwrap();
        let ob1: &mut [u8; 16] = ob1.try_into().unwrap();
        simd_mem_neon::vst1q_u8(
            ob0,
            vaddq_u8(
                simd_mem_neon::vld1q_u8(ob0),
                simd_mem_neon::vld1q_u8(pb0.try_into().unwrap()),
            ),
        );
        simd_mem_neon::vst1q_u8(
            ob1,
            vaddq_u8(
                simd_mem_neon::vld1q_u8(ob1),
                simd_mem_neon::vld1q_u8(pb1.try_into().unwrap()),
            ),
        );
    }
    let (o4, ot) = o_rem.as_chunks_mut::<4>();
    let (p4, pt) = p_rem.as_chunks::<4>();
    for (oc, pc) in o4.iter_mut().zip(p4.iter()) {
        let ob: &mut [u8; 16] = bytemuck::cast_mut(oc);
        let pb: &[u8; 16] = bytemuck::cast_ref(pc);
        simd_mem_neon::vst1q_u8(
            ob,
            vaddq_u8(simd_mem_neon::vld1q_u8(ob), simd_mem_neon::vld1q_u8(pb)),
        );
    }
    pred_add_scalar(ot, pt);
}

#[attune(neon, inline(hint))]
fn pred_avg_neon(_token: NeonToken, out: &mut [u32], a: &[u32], b: &[u32]) {
    let (o4, ot) = out.as_chunks_mut::<4>();
    let (a4, at) = a.as_chunks::<4>();
    let (b4, bt) = b.as_chunks::<4>();
    for ((oc, ac), bc) in o4.iter_mut().zip(a4.iter()).zip(b4.iter()) {
        let ob: &mut [u8; 16] = bytemuck::cast_mut(oc);
        let av = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(ac));
        let bv = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(bc));
        // vhaddq_u8 computes exact floor((a + b) / 2) in one instruction.
        let avg = vhaddq_u8(av, bv);
        simd_mem_neon::vst1q_u8(ob, vaddq_u8(simd_mem_neon::vld1q_u8(ob), avg));
    }
    pred_avg_scalar(ot, at, bt);
}

#[attune(neon, inline(hint))]
fn pred_11_neon(_token: NeonToken, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];
    let mut l_v = vreinterpret_u8_u32(vdup_n_u32(left_init));
    let mut tl_v = vreinterpret_u8_u32(vdup_n_u32(tl_all[0]));

    let (o4, ot) = out.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_all.as_chunks::<4>();
    let (t4, tt) = t_all.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let tv = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(tc));
        let tlv = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(tlc));
        // 4 per-pixel sums |T - TL| in 3 instructions.
        let pa4 = vpaddlq_u16(vpaddlq_u8(vabdq_u8(tv, tlv)));
        let mut pas = [0u32; 4];
        simd_mem_neon::vst1q_u32(&mut pas, pa4);

        for j in 0..4 {
            let t_px = vreinterpret_u8_u32(vdup_n_u32(tc[j]));
            let pb = vaddlv_u8(vabd_u8(l_v, tl_v)) as u32 >> 1; // vdup_n_u32 duplicated 2× in 64-bit
            let pred = if pas[j] < pb { l_v } else { t_px };
            let src = vreinterpret_u8_u32(vdup_n_u32(oc[j]));
            l_v = vadd_u8(src, pred);
            oc[j] = vget_lane_u32::<0>(vreinterpret_u32_u8(l_v));
            tl_v = t_px;
        }
    }
    if !ot.is_empty() {
        pred_11_scalar(ot, tlt, tt, vget_lane_u32::<0>(vreinterpret_u32_u8(l_v)));
    }
}

#[attune(neon, inline(hint))]
fn pred_12_neon(_token: NeonToken, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];
    let mut l16 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(vset_lane_u32::<0>(
        left_init,
        vdup_n_u32(0),
    ))));

    macro_rules! step12 {
        ($diff:expr, $dst:expr) => {{
            let pred = vqmovun_s16(vaddq_s16(l16, $diff));
            let src = vreinterpret_u8_u32(vset_lane_u32::<0>($dst, vdup_n_u32(0)));
            let res = vadd_u8(src, pred);
            $dst = vget_lane_u32::<0>(vreinterpret_u32_u8(res));
            l16 = vreinterpretq_s16_u16(vmovl_u8(res));
        }};
    }

    let (o4, ot) = out.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_all.as_chunks::<4>();
    let (t4, tt) = t_all.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let tv = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(tc));
        let tlv = simd_mem_neon::vld1q_u8(bytemuck::cast_ref::<[u32; 4], [u8; 16]>(tlc));
        let d01 = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(tv), vget_low_u8(tlv)));
        let d23 = vreinterpretq_s16_u16(vsubl_high_u8(tv, tlv));
        step12!(d01, oc[0]);
        step12!(vextq_s16::<4>(d01, d01), oc[1]);
        step12!(d23, oc[2]);
        step12!(vextq_s16::<4>(d23, d23), oc[3]);
    }
    if !ot.is_empty() {
        let left = vget_lane_u32::<0>(vreinterpret_u32_u8(vqmovun_s16(l16)));
        pred_12_scalar(ot, tlt, tt, left);
    }
}

#[attune(neon, inline(hint))]
fn pred_13_neon(_token: NeonToken, out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let zero_u32 = vdup_n_u32(0);
    let zero_s16 = vdupq_n_s16(0);
    let mut l8 = vreinterpret_u8_u32(vset_lane_u32::<0>(left_init, zero_u32));
    let mut tl8 = vreinterpret_u8_u32(vset_lane_u32::<0>(upper_tl[0], zero_u32));

    for (dst, &tv) in out.iter_mut().zip(upper_tl[1..n + 1].iter()) {
        let t8 = vreinterpret_u8_u32(vset_lane_u32::<0>(tv, zero_u32));
        let ave = vhadd_u8(l8, t8);
        let diff = vreinterpretq_s16_u16(vsubl_u8(ave, tl8));
        // Truncate toward zero: (diff - (diff < 0 ? -1 : 0)) >> 1
        let neg = vreinterpretq_s16_u16(vcltq_s16(diff, zero_s16));
        let adj = vsubq_s16(diff, neg);
        let pred16 = vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(ave)), vshrq_n_s16::<1>(adj));
        let pred8 = vqmovun_s16(pred16);
        let src8 = vreinterpret_u8_u32(vset_lane_u32::<0>(*dst, zero_u32));
        l8 = vadd_u8(src8, pred8);
        *dst = vget_lane_u32::<0>(vreinterpret_u32_u8(l8));
        tl8 = t8;
    }
}

#[attune(wrap)]
pub(crate) fn apply_predictor_strip_neon_entry(
    token: NeonToken,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mut r_start = 0usize;

    if y_start == 0 {
        let row0 = &mut strip_buf[w..2 * w];
        row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
        if w > 1 {
            let left0 = row0[0];
            pred_1_neon(token, &mut row0[1..], left0);
        }
        r_start = 1;
    }

    for r in r_start..num_rows {
        let y = y_start + r;
        let row_off = (r + 1) * w;
        strip_buf[row_off] = add_pixels_u32(strip_buf[row_off], strip_buf[row_off - w]);
        if w <= 1 {
            continue;
        }
        let (prev_and_col0, cur_rest) = strip_buf.split_at_mut(row_off + 1);
        let upper = &prev_and_col0[row_off - w..row_off + 1];
        let left0 = prev_and_col0[row_off];
        let cur_tail = &mut cur_rest[..w - 1];

        let row_block_base = (y >> size_bits) * bx_count;
        let mut run_start = 0usize;
        let mut run_end = 0usize;
        let mut run_pred = 255u8;

        for bx in 0..bx_count {
            let pred = ((predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
            let xs = (bx << size_bits).max(1);
            let xe = ((bx + 1) << size_bits).min(w);
            if pred == run_pred && xs == run_end {
                run_end = xe;
            } else {
                if run_start < run_end {
                    let left = if run_start == 1 {
                        left0
                    } else {
                        cur_tail[run_start - 2]
                    };
                    let out = &mut cur_tail[run_start - 1..run_end - 1];
                    let tl = &upper[run_start - 1..run_end - 1];
                    let t = &upper[run_start..run_end];
                    let tr = &upper[run_start + 1..run_end + 1];
                    let upper_tl = &upper[run_start - 1..run_end];
                    match run_pred {
                        0 => pred_0_neon(token, out),
                        1 => pred_1_neon(token, out, left),
                        2 => pred_add_neon(token, out, t),
                        3 => pred_add_neon(token, out, tr),
                        4 => pred_add_neon(token, out, tl),
                        5 => pred_5_scalar(out, t, tr, left),
                        6 => pred_6_scalar(out, tl, left),
                        7 => pred_7_scalar(out, t, left),
                        8 => pred_avg_neon(token, out, tl, t),
                        9 => pred_avg_neon(token, out, t, tr),
                        10 => pred_10_scalar(out, tl, t, tr, left),
                        11 => pred_11_neon(token, out, upper_tl, left),
                        12 => pred_12_neon(token, out, upper_tl, left),
                        13 => pred_13_neon(token, out, upper_tl, left),
                        _ => {}
                    }
                }
                run_pred = pred;
                run_start = xs;
                run_end = xe;
            }
        }
        if run_start < run_end {
            let left = if run_start == 1 {
                left0
            } else {
                cur_tail[run_start - 2]
            };
            let out = &mut cur_tail[run_start - 1..run_end - 1];
            let tl = &upper[run_start - 1..run_end - 1];
            let t = &upper[run_start..run_end];
            let tr = &upper[run_start + 1..run_end + 1];
            let upper_tl = &upper[run_start - 1..run_end];
            match run_pred {
                0 => pred_0_neon(token, out),
                1 => pred_1_neon(token, out, left),
                2 => pred_add_neon(token, out, t),
                3 => pred_add_neon(token, out, tr),
                4 => pred_add_neon(token, out, tl),
                5 => pred_5_scalar(out, t, tr, left),
                6 => pred_6_scalar(out, tl, left),
                7 => pred_7_scalar(out, t, left),
                8 => pred_avg_neon(token, out, tl, t),
                9 => pred_avg_neon(token, out, t, tr),
                10 => pred_10_scalar(out, tl, t, tr, left),
                11 => pred_11_neon(token, out, upper_tl, left),
                12 => pred_12_neon(token, out, upper_tl, left),
                13 => pred_13_neon(token, out, upper_tl, left),
                _ => {}
            }
        }
    }
}

// =============================================================================
// Native WASM SIMD128 + Relaxed-SIMD inverse transforms
// =============================================================================

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn add_green_inplace_wasm128_entry(_token: Wasm128Token, data: &mut [u32]) {
    let shuf = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (chunks, tail) = data.as_chunks_mut::<4>();
    for chunk in chunks {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let inp = simd_mem_wasm::v128_load(bytes);
        let g = u8x16_swizzle(inp, shuf);
        simd_mem_wasm::v128_store(bytes, i8x16_add(inp, g));
    }
    for px in tail {
        *px = add_green_pixel(*px);
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn add_green_src_wasm128_entry(_token: Wasm128Token, src: &[u32], dst: &mut [u32]) {
    let shuf = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (s4, st) = src.as_chunks::<4>();
    let (d4, dt) = dst.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
        let inp = simd_mem_wasm::v128_load(sc);
        let g = u8x16_swizzle(inp, shuf);
        simd_mem_wasm::v128_store(dc, i8x16_add(inp, g));
    }
    for (&s, d) in st.iter().zip(dt.iter_mut()) {
        *d = add_green_pixel(s);
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn add_green_inplace_wasm128_relaxed_entry(
    _token: Wasm128RelaxedToken,
    data: &mut [u32],
) {
    let shuf = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (chunks, tail) = data.as_chunks_mut::<4>();
    for chunk in chunks {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let inp = simd_mem_wasm::v128_load(bytes);
        let g = i8x16_relaxed_swizzle(inp, shuf);
        simd_mem_wasm::v128_store(bytes, i8x16_add(inp, g));
    }
    for px in tail {
        *px = add_green_pixel(*px);
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn add_green_src_wasm128_relaxed_entry(
    _token: Wasm128RelaxedToken,
    src: &[u32],
    dst: &mut [u32],
) {
    let shuf = u8x16(
        1, 255, 1, 255, 5, 255, 5, 255, 9, 255, 9, 255, 13, 255, 13, 255,
    );
    let (s4, st) = src.as_chunks::<4>();
    let (d4, dt) = dst.as_chunks_mut::<4>();
    for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
        let inp = simd_mem_wasm::v128_load(sc);
        let g = i8x16_relaxed_swizzle(inp, shuf);
        simd_mem_wasm::v128_store(dc, i8x16_add(inp, g));
    }
    for (&s, d) in st.iter().zip(dt.iter_mut()) {
        *d = add_green_pixel(s);
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn transform_color_4px_wasm(
    inp: v128,
    mults_rb: v128,
    v_r2b: v128,
    mask_rb: v128,
    mask_b: v128,
) -> v128 {
    // Little-endian pixel layout: [B, G, R, A].
    // i16x8_shr(inp, 8) puts sign-extended G in even i16 lanes (0, 2, 4, 6).
    let g_even = i16x8_shr(inp, 8);
    let g_both = i16x8_shuffle::<0, 0, 2, 2, 4, 4, 6, 6>(g_even, g_even);
    let delta_rb = v128_and(i16x8_shr(i16x8_mul(g_both, mults_rb), 5), mask_rb);
    let d = i8x16_add(inp, delta_rb);
    // Updated red is byte 2 of each u32; sign-extend to i32 (fits in low i16 lane).
    let r_ext = i32x4_shr(i32x4_shl(d, 8), 24);
    let delta_b2 = v128_and(i16x8_shr(i16x8_mul(r_ext, v_r2b), 5), mask_b);
    i8x16_add(d, delta_b2)
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn transform_color_strip_src_wasm128_entry(
    _token: Wasm128Token,
    src: &[u32],
    dst: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mask_rb = u32x4_splat(0x00ff_00ff);
    let mask_b = u32x4_splat(0x0000_00ff);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let s_row = &src[r * w..(r + 1) * w];
        let d_row = &mut dst[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf == 0 {
                d_row[xs..xe].copy_from_slice(&s_row[xs..xe]);
            } else {
                let g2r = tf as u8 as i8;
                let g2b = (tf >> 8) as u8 as i8;
                let r2b = (tf >> 16) as u8 as i8;
                let mults_rb = i16x8(
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                );
                let v_r2b = i16x8_splat(i16::from(r2b));
                let (s4, st) = s_row[xs..xe].as_chunks::<4>();
                let (d4, dt) = d_row[xs..xe].as_chunks_mut::<4>();
                for (sc, dc) in s4.iter().zip(d4.iter_mut()) {
                    let inp = simd_mem_wasm::v128_load(sc);
                    let out = transform_color_4px_wasm(inp, mults_rb, v_r2b, mask_rb, mask_b);
                    simd_mem_wasm::v128_store(dc, out);
                }
                for (&s, d) in st.iter().zip(dt.iter_mut()) {
                    *d = transform_color_inverse_pixel(s, g2r, g2b, r2b);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[attune(wrap)]
pub(crate) fn transform_color_strip_inplace_wasm128_entry(
    _token: Wasm128Token,
    data: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    transform_data: &[u32],
) {
    let bx_count = block_xsize(width, size_bits);
    let w = usize::from(width);
    let mask_rb = u32x4_splat(0x00ff_00ff);
    let mask_b = u32x4_splat(0x0000_00ff);

    for r in 0..num_rows {
        let y = y_start + r;
        let tf_row = &transform_data[(y >> size_bits) * bx_count..];
        let row = &mut data[r * w..(r + 1) * w];

        let mut bx = 0usize;
        while bx < bx_count {
            let tf = tf_row[bx] & 0x00ff_ffff;
            let xs = bx << size_bits;
            bx += 1;
            while bx < bx_count && (tf_row[bx] & 0x00ff_ffff) == tf {
                bx += 1;
            }
            let xe = (bx << size_bits).min(w);
            if tf != 0 {
                let g2r = tf as u8 as i8;
                let g2b = (tf >> 8) as u8 as i8;
                let r2b = (tf >> 16) as u8 as i8;
                let mults_rb = i16x8(
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                    i16::from(g2b),
                    i16::from(g2r),
                );
                let v_r2b = i16x8_splat(i16::from(r2b));
                let (c4, tail) = row[xs..xe].as_chunks_mut::<4>();
                for chunk in c4 {
                    let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
                    let inp = simd_mem_wasm::v128_load(bytes);
                    let out = transform_color_4px_wasm(inp, mults_rb, v_r2b, mask_rb, mask_b);
                    simd_mem_wasm::v128_store(bytes, out);
                }
                for px in tail {
                    *px = transform_color_inverse_pixel(*px, g2r, g2b, r2b);
                }
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_0_wasm(out: &mut [u32]) {
    let black = u32x4_splat(0xff00_0000);
    let (c4, tail) = out.as_chunks_mut::<4>();
    for chunk in c4 {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let v = simd_mem_wasm::v128_load(bytes);
        simd_mem_wasm::v128_store(bytes, i8x16_add(v, black));
    }
    pred_0_scalar(tail);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_1_wasm(out: &mut [u32], left_init: u32) {
    let zero = u32x4_splat(0);
    let mut prev = u32x4_splat(left_init);
    let (c4, tail) = out.as_chunks_mut::<4>();
    for chunk in c4 {
        let bytes: &mut [u8; 16] = bytemuck::cast_mut(chunk);
        let src = simd_mem_wasm::v128_load(bytes);
        let s0 = i8x16_add(src, i32x4_shuffle::<4, 0, 1, 2>(src, zero));
        let s1 = i8x16_add(s0, i32x4_shuffle::<4, 5, 0, 1>(s0, zero));
        let res = i8x16_add(s1, prev);
        simd_mem_wasm::v128_store(bytes, res);
        prev = i32x4_shuffle::<3, 3, 3, 3>(res, res);
    }
    if !tail.is_empty() {
        pred_1_scalar(tail, u32x4_extract_lane::<0>(prev));
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_add_wasm(out: &mut [u32], pred: &[u32]) {
    let (o4, ot) = out.as_chunks_mut::<4>();
    let (p4, pt) = pred.as_chunks::<4>();
    for (oc, pc) in o4.iter_mut().zip(p4.iter()) {
        let cur = simd_mem_wasm::v128_load(&*oc);
        let p = simd_mem_wasm::v128_load(pc);
        simd_mem_wasm::v128_store(oc, i8x16_add(cur, p));
    }
    pred_add_scalar(ot, pt);
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_avg_wasm(out: &mut [u32], a: &[u32], b: &[u32]) {
    let ones = u8x16_splat(1);
    let (o4, ot) = out.as_chunks_mut::<4>();
    let (a4, at) = a.as_chunks::<4>();
    let (b4, bt) = b.as_chunks::<4>();
    for ((oc, ac), bc) in o4.iter_mut().zip(a4.iter()).zip(b4.iter()) {
        let av = simd_mem_wasm::v128_load(ac);
        let bv = simd_mem_wasm::v128_load(bc);
        let avg = i8x16_sub(u8x16_avgr(av, bv), v128_and(v128_xor(av, bv), ones));
        let cur = simd_mem_wasm::v128_load(&*oc);
        simd_mem_wasm::v128_store(oc, i8x16_add(cur, avg));
    }
    pred_avg_scalar(ot, at, bt);
}

#[cfg(target_arch = "wasm32")]
macro_rules! pred_11_wasm_body {
    ($select_fn:ident, $out:expr, $upper_tl:expr, $left_init:expr) => {{
        let n = $out.len();
        if n == 0 {
            return;
        }
        let tl_all = &$upper_tl[..n];
        let t_all = &$upper_tl[1..n + 1];
        let mut l_v = u32x4($left_init, 0, 0, 0);
        let mut tl_v = u32x4(tl_all[0], 0, 0, 0);

        let (o4, ot) = $out.as_chunks_mut::<4>();
        let (tl4, tlt) = tl_all.as_chunks::<4>();
        let (t4, tt) = t_all.as_chunks::<4>();
        for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
            let tv = simd_mem_wasm::v128_load(tc);
            let tlv = simd_mem_wasm::v128_load(tlc);
            let abd_pa = u8x16_sub(u8x16_max(tv, tlv), u8x16_min(tv, tlv));
            let pa4 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(abd_pa));
            let pas = [
                u32x4_extract_lane::<0>(pa4),
                u32x4_extract_lane::<1>(pa4),
                u32x4_extract_lane::<2>(pa4),
                u32x4_extract_lane::<3>(pa4),
            ];
            for j in 0..4 {
                let t_cur = u32x4(tc[j], 0, 0, 0);
                let src_cur = u32x4(oc[j], 0, 0, 0);
                let abd_pb = u8x16_sub(u8x16_max(l_v, tl_v), u8x16_min(l_v, tl_v));
                let pb = u32x4_extract_lane::<0>(u32x4_extadd_pairwise_u16x8(
                    u16x8_extadd_pairwise_u8x16(abd_pb),
                ));
                let mask = i32x4_splat(if pb > pas[j] { -1 } else { 0 });
                let pred = $select_fn(l_v, t_cur, mask);
                l_v = i8x16_add(src_cur, pred);
                oc[j] = u32x4_extract_lane::<0>(l_v);
                tl_v = t_cur;
            }
        }
        if !ot.is_empty() {
            pred_11_scalar(ot, tlt, tt, u32x4_extract_lane::<0>(l_v));
        }
    }};
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_12_wasm(out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let tl_all = &upper_tl[..n];
    let t_all = &upper_tl[1..n + 1];
    let mut l16 = u16x8_extend_low_u8x16(u32x4(left_init, 0, 0, 0));

    let (o4, ot) = out.as_chunks_mut::<4>();
    let (tl4, tlt) = tl_all.as_chunks::<4>();
    let (t4, tt) = t_all.as_chunks::<4>();
    for ((oc, tlc), tc) in o4.iter_mut().zip(tl4.iter()).zip(t4.iter()) {
        let tv = simd_mem_wasm::v128_load(tc);
        let tlv = simd_mem_wasm::v128_load(tlc);
        let d01 = i16x8_sub(u16x8_extend_low_u8x16(tv), u16x8_extend_low_u8x16(tlv));
        let d23 = i16x8_sub(u16x8_extend_high_u8x16(tv), u16x8_extend_high_u8x16(tlv));

        let diffs = [
            d01,
            u64x2_shuffle::<1, 1>(d01, d01),
            d23,
            u64x2_shuffle::<1, 1>(d23, d23),
        ];
        for (dst, d) in oc.iter_mut().zip(diffs) {
            let all = i16x8_add(l16, d);
            let pred = u8x16_narrow_i16x8(all, all);
            let res = i8x16_add(u32x4(*dst, 0, 0, 0), pred);
            *dst = u32x4_extract_lane::<0>(res);
            l16 = u16x8_extend_low_u8x16(res);
        }
    }
    if !ot.is_empty() {
        let left = u32x4_extract_lane::<0>(u8x16_narrow_i16x8(l16, l16));
        pred_12_scalar(ot, tlt, tt, left);
    }
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn pred_13_wasm(out: &mut [u32], upper_tl: &[u32], left_init: u32) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let mut l16 = u16x8_extend_low_u8x16(u32x4(left_init, 0, 0, 0));
    let mut tl16 = u16x8_extend_low_u8x16(u32x4(upper_tl[0], 0, 0, 0));
    for (dst, &tv) in out.iter_mut().zip(upper_tl[1..n + 1].iter()) {
        let t16 = u16x8_extend_low_u8x16(u32x4(tv, 0, 0, 0));
        let ave = u16x8_shr(i16x8_add(l16, t16), 1);
        let diff = i16x8_sub(ave, tl16);
        let b_gt_a = i16x8_gt(tl16, ave);
        let adj = i16x8_sub(diff, b_gt_a);
        let pred16 = i16x8_add(ave, i16x8_shr(adj, 1));
        let pred8 = u8x16_narrow_i16x8(pred16, pred16);
        let res = i8x16_add(u32x4(*dst, 0, 0, 0), pred8);
        *dst = u32x4_extract_lane::<0>(res);
        l16 = u16x8_extend_low_u8x16(res);
        tl16 = t16;
    }
}

#[cfg(target_arch = "wasm32")]
macro_rules! apply_predictor_strip_wasm_body {
    ($select_fn:ident, $strip_buf:expr, $width:expr, $y_start:expr, $num_rows:expr, $size_bits:expr, $predictor_data:expr) => {{
        let bx_count = block_xsize($width, $size_bits);
        let w = usize::from($width);
        let mut r_start = 0usize;

        if $y_start == 0 {
            let row0 = &mut $strip_buf[w..2 * w];
            row0[0] = add_pixels_u32(row0[0], 0xff00_0000);
            if w > 1 {
                let left0 = row0[0];
                pred_1_wasm(&mut row0[1..], left0);
            }
            r_start = 1;
        }

        for r in r_start..$num_rows {
            let y = $y_start + r;
            let row_off = (r + 1) * w;
            $strip_buf[row_off] = add_pixels_u32($strip_buf[row_off], $strip_buf[row_off - w]);
            if w <= 1 {
                continue;
            }
            let (prev_and_col0, cur_rest) = $strip_buf.split_at_mut(row_off + 1);
            let upper = &prev_and_col0[row_off - w..row_off + 1];
            let left0 = prev_and_col0[row_off];
            let cur_tail = &mut cur_rest[..w - 1];

            let row_block_base = (y >> $size_bits) * bx_count;
            let mut run_start = 0usize;
            let mut run_end = 0usize;
            let mut run_pred = 255u8;

            macro_rules! run_one {
                ($rp:expr, $rs:expr, $re:expr) => {{
                    let left = if $rs == 1 { left0 } else { cur_tail[$rs - 2] };
                    let out = &mut cur_tail[$rs - 1..$re - 1];
                    let tl = &upper[$rs - 1..$re - 1];
                    let t = &upper[$rs..$re];
                    let tr = &upper[$rs + 1..$re + 1];
                    let upper_tl = &upper[$rs - 1..$re];
                    match $rp {
                        0 => pred_0_wasm(out),
                        1 => pred_1_wasm(out, left),
                        2 => pred_add_wasm(out, t),
                        3 => pred_add_wasm(out, tr),
                        4 => pred_add_wasm(out, tl),
                        5 => pred_5_scalar(out, t, tr, left),
                        6 => pred_6_scalar(out, tl, left),
                        7 => pred_7_scalar(out, t, left),
                        8 => pred_avg_wasm(out, tl, t),
                        9 => pred_avg_wasm(out, t, tr),
                        10 => pred_10_scalar(out, tl, t, tr, left),
                        11 => pred_11_wasm_body!($select_fn, out, upper_tl, left),
                        12 => pred_12_wasm(out, upper_tl, left),
                        13 => pred_13_wasm(out, upper_tl, left),
                        _ => {}
                    }
                }};
            }

            for bx in 0..bx_count {
                let pred = (($predictor_data[row_block_base + bx] >> 8) & 0xf) as u8;
                let xs = (bx << $size_bits).max(1);
                let xe = ((bx + 1) << $size_bits).min(w);
                if pred == run_pred && xs == run_end {
                    run_end = xe;
                } else {
                    if run_start < run_end {
                        run_one!(run_pred, run_start, run_end);
                    }
                    run_pred = pred;
                    run_start = xs;
                    run_end = xe;
                }
            }
            if run_start < run_end {
                run_one!(run_pred, run_start, run_end);
            }
        }
    }};
}

#[attune(wrap)]
pub(crate) fn apply_predictor_strip_wasm128_entry(
    _token: Wasm128Token,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    apply_predictor_strip_wasm_body!(
        v128_bitselect,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data
    );
}

#[attune(wrap)]
pub(crate) fn apply_predictor_strip_wasm128_relaxed_entry(
    _token: Wasm128RelaxedToken,
    strip_buf: &mut [u32],
    width: u16,
    y_start: usize,
    num_rows: usize,
    size_bits: u8,
    predictor_data: &[u32],
) {
    apply_predictor_strip_wasm_body!(
        i8x16_relaxed_laneselect,
        strip_buf,
        width,
        y_start,
        num_rows,
        size_bits,
        predictor_data
    );
}

// =============================================================================
// SIMD tier differential tests
// =============================================================================

#[cfg(test)]
mod tests {
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    use alloc::vec;
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    use alloc::vec::Vec;
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    use archmage::prelude::*;

    #[test]
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    fn all_x86_tiers_match_scalar_for_every_predictor_and_color_transform() {
        use super::super::lossless::subsample_size;
        use super::super::lossless_transform::{
            NUM_STRIP_ROWS, apply_color_transform_strip, apply_predictor_strip_impl_scalar_t,
            apply_predictor_transform_strip, apply_subtract_green_strip, block_xsize,
        };
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let w = 73u16;
        let h = 37u16;
        let size_bits = 3u8;
        let bx = block_xsize(w, size_bits);
        let by = usize::from(subsample_size(h, size_bits));

        let input: Vec<u32> = (0..usize::from(w) * usize::from(h))
            .map(|i| {
                let x = (i as u32)
                    .wrapping_mul(0x85eb_ca6b)
                    .wrapping_add(0xc2b2_ae35);
                x ^ (x >> 11)
            })
            .collect();

        let mut pred_data = vec![0u32; bx * by];
        for (i, slot) in pred_data.iter_mut().enumerate() {
            *slot = ((i % 14) as u32) << 8;
        }
        let tf_data: Vec<u32> = (0..bx * by)
            .map(|i| {
                (((i * 37 + 19) & 0xff) as u32)
                    | ((((i * 73 + 211) & 0xff) as u32) << 8)
                    | ((((i * 127 + 128) & 0xff) as u32) << 16)
            })
            .collect();

        // Reference scalar predictor output across strips
        let mut ref_pred = vec![0u32; input.len()];
        {
            let mut strip = vec![0u32; (NUM_STRIP_ROWS + 1) * usize::from(w)];
            let mut y = 0usize;
            while y < usize::from(h) {
                let n = (usize::from(h) - y).min(NUM_STRIP_ROWS);
                apply_predictor_strip_impl_scalar_t(
                    ScalarToken,
                    Some(&input[y * usize::from(w)..(y + n) * usize::from(w)]),
                    &mut strip,
                    w,
                    y,
                    n,
                    size_bits,
                    &pred_data,
                );
                ref_pred[y * usize::from(w)..(y + n) * usize::from(w)]
                    .copy_from_slice(&strip[usize::from(w)..usize::from(w) + n * usize::from(w)]);
                strip.copy_within(n * usize::from(w)..(n + 1) * usize::from(w), 0);
                y += n;
            }
        }

        let _lock = crate::test_token_lock::lock_tokens_for_test();
        let mut ref_color: Option<Vec<u32>> = None;
        let mut ref_green: Option<Vec<u32>> = None;

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            // Predictor across all strips
            let mut got_pred = vec![0u32; input.len()];
            let mut strip = vec![0u32; (NUM_STRIP_ROWS + 1) * usize::from(w)];
            let mut y = 0usize;
            while y < usize::from(h) {
                let n = (usize::from(h) - y).min(NUM_STRIP_ROWS);
                apply_predictor_transform_strip(
                    Some(&input[y * usize::from(w)..(y + n) * usize::from(w)]),
                    &mut strip,
                    w,
                    y,
                    n,
                    size_bits,
                    &pred_data,
                );
                got_pred[y * usize::from(w)..(y + n) * usize::from(w)]
                    .copy_from_slice(&strip[usize::from(w)..usize::from(w) + n * usize::from(w)]);
                y += n;
            }
            assert_eq!(got_pred, ref_pred, "predictor src mismatch on tier {perm}");

            // Predictor in-place across all strips
            let mut got_pred_ip = vec![0u32; input.len()];
            let mut strip_ip = vec![0u32; (NUM_STRIP_ROWS + 1) * usize::from(w)];
            let mut y_ip = 0usize;
            while y_ip < usize::from(h) {
                let n = (usize::from(h) - y_ip).min(NUM_STRIP_ROWS);
                strip_ip[usize::from(w)..usize::from(w) + n * usize::from(w)]
                    .copy_from_slice(&input[y_ip * usize::from(w)..(y_ip + n) * usize::from(w)]);
                apply_predictor_transform_strip(
                    None,
                    &mut strip_ip,
                    w,
                    y_ip,
                    n,
                    size_bits,
                    &pred_data,
                );
                got_pred_ip[y_ip * usize::from(w)..(y_ip + n) * usize::from(w)].copy_from_slice(
                    &strip_ip[usize::from(w)..usize::from(w) + n * usize::from(w)],
                );
                y_ip += n;
            }
            assert_eq!(
                got_pred_ip, ref_pred,
                "predictor inplace mismatch on tier {perm}"
            );

            // Color transform (both out-of-place and in-place)
            let mut got_color_src = vec![0u32; input.len()];
            apply_color_transform_strip(
                Some(&input),
                &mut got_color_src,
                w,
                0,
                usize::from(h),
                size_bits,
                &tf_data,
            );
            let mut got_color_ip = input.clone();
            apply_color_transform_strip(
                None,
                &mut got_color_ip,
                w,
                0,
                usize::from(h),
                size_bits,
                &tf_data,
            );
            assert_eq!(got_color_src, got_color_ip, "color src vs ip on {perm}");
            match &ref_color {
                Some(r) => assert_eq!(&got_color_src, r, "color tier mismatch on {perm}"),
                None => ref_color = Some(got_color_src),
            }

            // Subtract-green (both out-of-place and in-place)
            let mut got_green_src = vec![0u32; input.len()];
            apply_subtract_green_strip(Some(&input), &mut got_green_src);
            let mut got_green_ip = input.clone();
            apply_subtract_green_strip(None, &mut got_green_ip);
            assert_eq!(got_green_src, got_green_ip, "green src vs ip on {perm}");
            match &ref_green {
                Some(r) => assert_eq!(&got_green_src, r, "green tier mismatch on {perm}"),
                None => ref_green = Some(got_green_src),
            }
        });
        assert!(report.permutations_run >= 1);
    }
}
