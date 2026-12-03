//! Row-level loop filter dispatch for the v2 VP8 decoder.

#![allow(clippy::too_many_arguments)]

use archmage::prelude::*;

use crate::decoder::loop_filter::{self, MbFilterParams};

// =============================================================================
// Public dispatch: filter an entire MB row
// =============================================================================

/// Filter a row of macroblocks using the best available SIMD path.
///
/// Called after all MBs in the row have been predict+IDCT'd to cache.
#[inline(always)]
pub(super) fn filter_mb_row(
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_filter_params: &[MbFilterParams],
) {
    incant!(
        filter_mb_row_dispatch(
            cache_y,
            cache_u,
            cache_v,
            cache_y_stride,
            cache_uv_stride,
            extra_y_rows,
            filter_type,
            mby,
            mb_filter_params
        ),
        [v3, neon, wasm128, scalar]
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn filter_mb_row_dispatch_v3(
    token: X64V3Token,
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_filter_params: &[MbFilterParams],
) {
    loop_filter::filter_row_simd(
        token,
        cache_y,
        cache_u,
        cache_v,
        cache_y_stride,
        cache_uv_stride,
        extra_y_rows,
        filter_type,
        mby,
        mb_filter_params,
    );
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn filter_mb_row_dispatch_neon(
    token: NeonToken,
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_filter_params: &[MbFilterParams],
) {
    loop_filter::filter_row_simd(
        token,
        cache_y,
        cache_u,
        cache_v,
        cache_y_stride,
        cache_uv_stride,
        extra_y_rows,
        filter_type,
        mby,
        mb_filter_params,
    );
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn filter_mb_row_dispatch_wasm128(
    token: Wasm128Token,
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_filter_params: &[MbFilterParams],
) {
    loop_filter::filter_row_simd(
        token,
        cache_y,
        cache_u,
        cache_v,
        cache_y_stride,
        cache_uv_stride,
        extra_y_rows,
        filter_type,
        mby,
        mb_filter_params,
    );
}

#[inline(always)]
fn filter_mb_row_dispatch_scalar(
    _token: ScalarToken,
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_filter_params: &[MbFilterParams],
) {
    filter_row_scalar(
        cache_y,
        cache_u,
        cache_v,
        cache_y_stride,
        cache_uv_stride,
        extra_y_rows,
        filter_type,
        mby,
        mb_filter_params,
    );
}

// =============================================================================
// Scalar loop filter fallback
// =============================================================================

fn filter_row_scalar(
    cache_y: &mut [u8],
    cache_u: &mut [u8],
    cache_v: &mut [u8],
    cache_y_stride: usize,
    cache_uv_stride: usize,
    extra_y_rows: usize,
    filter_type: bool,
    mby: usize,
    mb_params: &[MbFilterParams],
) {
    use crate::decoder::loop_filter::*;

    let extra_uv_rows = extra_y_rows / 2;
    let mbwidth = mb_params.len();

    for mbx in 0..mbwidth {
        let p = &mb_params[mbx];
        if p.filter_level == 0 {
            continue;
        }

        if mbx > 0 {
            if filter_type {
                simple_filter_horizontal_16_rows(
                    cache_y,
                    extra_y_rows,
                    mbx * 16,
                    cache_y_stride,
                    p.mbedge_limit,
                );
            } else {
                normal_filter_horizontal_mb_16_rows(
                    cache_y,
                    extra_y_rows,
                    mbx * 16,
                    cache_y_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.mbedge_limit,
                );
                normal_filter_horizontal_uv_mb(
                    cache_u,
                    cache_v,
                    extra_uv_rows,
                    mbx * 8,
                    cache_uv_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.mbedge_limit,
                );
            }
        }

        if p.do_subblock_filtering {
            if filter_type {
                for x in (4usize..16 - 1).step_by(4) {
                    simple_filter_horizontal_16_rows(
                        cache_y,
                        extra_y_rows,
                        mbx * 16 + x,
                        cache_y_stride,
                        p.sub_bedge_limit,
                    );
                }
            } else {
                for x in (4usize..16 - 3).step_by(4) {
                    normal_filter_horizontal_sub_16_rows(
                        cache_y,
                        extra_y_rows,
                        mbx * 16 + x,
                        cache_y_stride,
                        p.hev_threshold,
                        p.interior_limit,
                        p.sub_bedge_limit,
                    );
                }
                normal_filter_horizontal_uv_sub(
                    cache_u,
                    cache_v,
                    extra_uv_rows,
                    mbx * 8 + 4,
                    cache_uv_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.sub_bedge_limit,
                );
            }
        }

        if mby > 0 {
            if filter_type {
                simple_filter_vertical_16_cols(
                    cache_y,
                    extra_y_rows,
                    mbx * 16,
                    cache_y_stride,
                    p.mbedge_limit,
                );
            } else {
                normal_filter_vertical_mb_16_cols(
                    cache_y,
                    extra_y_rows,
                    mbx * 16,
                    cache_y_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.mbedge_limit,
                );
                normal_filter_vertical_uv_mb(
                    cache_u,
                    cache_v,
                    extra_uv_rows,
                    mbx * 8,
                    cache_uv_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.mbedge_limit,
                );
            }
        }

        if p.do_subblock_filtering {
            if filter_type {
                for y in (4usize..16 - 1).step_by(4) {
                    simple_filter_vertical_16_cols(
                        cache_y,
                        extra_y_rows + y,
                        mbx * 16,
                        cache_y_stride,
                        p.sub_bedge_limit,
                    );
                }
            } else {
                for y in (4usize..16 - 3).step_by(4) {
                    normal_filter_vertical_sub_16_cols(
                        cache_y,
                        extra_y_rows + y,
                        mbx * 16,
                        cache_y_stride,
                        p.hev_threshold,
                        p.interior_limit,
                        p.sub_bedge_limit,
                    );
                }
                normal_filter_vertical_uv_sub(
                    cache_u,
                    cache_v,
                    extra_uv_rows + 4,
                    mbx * 8,
                    cache_uv_stride,
                    p.hev_threshold,
                    p.interior_limit,
                    p.sub_bedge_limit,
                );
            }
        }
    }
}
