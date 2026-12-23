//! Consolidated encode integration tests.

#[path = "../support/ssim2.rs"]
mod ssim2_metric;

mod alloc_pref_encode;
mod clic_benchmark;
mod codec_benchmark;
mod debug_encode;
mod edge_tile_ssim2_comparison;
mod encode_dimensions;
mod encode_quality_no_panic;
mod heuristics;
mod i4_quantization_parity;
mod large_encode_roundtrip;
mod lossy_alpha_effort;
mod lossy_cancellation;
mod lossy_encoder_quality;
mod perf_cliff_canary;
mod targeting_and_psy;
mod vs_libwebp_matrix;
mod yuv_benchmark;
mod yuv_quality_comparison;
mod zensim_regression_matrix;
mod zenyuv_parity;
