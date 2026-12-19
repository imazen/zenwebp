//! Main VP8L encoder implementation.

use alloc::vec;
use alloc::vec::Vec;

use super::backward_refs::{get_backward_references, get_backward_references_with_palette};
use super::bitwriter::BitWriter;
use super::color_cache::ColorCache;
use super::histogram::{
    distance_code_extra_bits, distance_code_to_prefix, length_code_extra_bits, length_to_code,
};
use super::huffman::{
    HuffmanCode, build_huffman_codes, build_huffman_lengths, write_huffman_tree,
    write_single_entry_tree,
};
use super::meta_huffman::{build_meta_huffman, build_single_histogram};
use super::transforms::{
    ColorIndexTransform, apply_cross_color_transform_with_stop,
    apply_predictor_transform_with_stop, apply_subtract_green,
};
use super::types::{
    NUM_LENGTH_CODES, NUM_LITERAL_CODES, PixOrCopy, Vp8lConfig, argb_alpha, argb_blue, argb_green,
    argb_red, make_argb, subsample_size,
};

use super::entropy::vp8l_bits_entropy;
use crate::encoder::api::{EncodeError, EncodeProgress, EncodeResult, NoProgress};
use crate::encoder::search::ScaledProgress;
use enough::Stop;
#[allow(unused_imports)]
use whereat::at;

/// Encode an image using VP8L lossless compression.
pub fn encode_vp8l(
    pixels: &[u8],
    width: u32,
    height: u32,
    has_alpha: bool,
    config: &Vp8lConfig,
    stop: &dyn enough::Stop,
) -> EncodeResult<Vec<u8>> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    encode_vp8l_with_alloc(
        pixels,
        width,
        height,
        has_alpha,
        config,
        crate::decoder::alloc_util::AllocPreference::CodecDefault,
        &stop,
    )
}

/// [`encode_vp8l`] with an explicit allocation-fallibility policy for the
/// ARGB plane (the encoder's largest single buffer, 4 bytes/pixel). The
/// public entry point uses `CodecDefault` (= infallible here); the crate's
/// encode paths forward `EncoderParams::alloc_pref` (#63).
pub(crate) fn encode_vp8l_with_alloc(
    pixels: &[u8],
    width: u32,
    height: u32,
    has_alpha: bool,
    config: &Vp8lConfig,
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
    stop: &dyn enough::Stop,
) -> EncodeResult<Vec<u8>> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(at!(EncodeError::InvalidDimensions));
    }

    // #38 BITDBG: stream boundary marker (pairs with LBIT STREAM) so
    // per-trial TREE stores can be tallied per VP8L stream.
    #[cfg(feature = "mode_debug")]
    if std::env::var("BITDBG").is_ok() {
        std::eprintln!("ZBIT STREAM w={width} h={height}");
    }

    let w = width as usize;
    let h = height as usize;
    let expected_len = w * h * if has_alpha { 4 } else { 3 };
    if pixels.len() != expected_len {
        return Err(at!(EncodeError::InvalidBufferSize(alloc::format!(
            "expected {} bytes, got {}",
            expected_len,
            pixels.len()
        ))));
    }

    // Convert RGBA/RGB bytes to packed ARGB u32 array.
    // On little-endian, ARGB u32 has byte order [B,G,R,A] = BGRA,
    // so we use garb's SIMD-accelerated rgba_to_bgra / rgb_to_bgra.
    let mut argb: Vec<u32> =
        crate::decoder::alloc_util::alloc_zeroed_typed(alloc_pref, false, w * h)
            .map_err(crate::encoder::api::alloc_failed_error)?;
    #[cfg(target_endian = "little")]
    {
        let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut argb);
        if has_alpha {
            crate::packed_pixels::rgba_to_bgra(pixels, dst_bytes)
                .expect("encode_vp8l: validated buffer sizes");
        } else {
            crate::packed_pixels::rgb_to_bgra(pixels, dst_bytes)
                .expect("encode_vp8l: validated buffer sizes");
        }
    }
    #[cfg(target_endian = "big")]
    {
        if has_alpha {
            for (dst, p) in argb.iter_mut().zip(pixels.as_chunks::<4>().0) {
                *dst = make_argb(p[3], p[0], p[1], p[2]);
            }
        } else {
            for (dst, p) in argb.iter_mut().zip(pixels.as_chunks::<3>().0) {
                *dst = make_argb(255, p[0], p[1], p[2]);
            }
        }
    }

    // Encode with the full pipeline (handles transparent cleanup & validation)
    encode_vp8l_argb(argb, width, height, has_alpha, config, &stop)
}

/// Encode pre-packed ARGB `u32` pixels (`0xAARRGGBB`, i.e., `[B, G, R, A]` bytes
/// on little-endian) directly through the full VP8L pipeline with zero
/// intermediate RGB/RGBA staging copy.
pub(crate) fn encode_vp8l_argb(
    argb: Vec<u32>,
    width: u32,
    height: u32,
    has_alpha: bool,
    config: &Vp8lConfig,
    stop: &dyn enough::Stop,
) -> EncodeResult<Vec<u8>> {
    encode_vp8l_argb_with_progress(argb, width, height, has_alpha, config, stop, &NoProgress)
}

/// [`encode_vp8l_argb`] with coarse phase progress reporting (`5%..99%`).
pub(crate) fn encode_vp8l_argb_with_progress(
    mut argb: Vec<u32>,
    width: u32,
    height: u32,
    has_alpha: bool,
    config: &Vp8lConfig,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<Vec<u8>> {
    let stop = stop.may_stop().then_some(stop);
    if width == 0 || width > 16384 || height == 0 || height > 16384 {
        return Err(at!(EncodeError::InvalidDimensions));
    }
    let w = width as usize;
    let h = height as usize;
    if argb.len() != w * h {
        return Err(at!(EncodeError::InvalidBufferSize(alloc::format!(
            "expected {} ARGB pixels, got {}",
            w * h,
            argb.len()
        ))));
    }

    #[cfg(feature = "mode_debug")]
    if std::env::var("BITDBG").is_ok() {
        std::eprintln!("ZBIT STREAM w={width} h={height}");
    }

    if has_alpha && !config.exact {
        cleanup_transparent_argb(&mut argb);
    }

    encode_argb(&mut argb, w, h, has_alpha, config, &stop, progress)
}

/// Convert strided source rows of any supported [`crate::encoder::PixelLayout`]
/// directly into packed VP8L ARGB `u32` pixels (`0xAARRGGBB`) in a single SIMD
/// pass. When `force_opaque` is true (used for `RGBX8`/`BGRX8`), the alpha byte
/// is forced to `0xFF`.
pub(crate) fn write_layout_to_argb_rows(
    src: &[u8],
    src_stride_bytes: usize,
    dst_argb: &mut [u32],
    width: usize,
    height: usize,
    layout: crate::encoder::PixelLayout,
    force_opaque: bool,
) {
    use crate::encoder::PixelLayout;
    if width == 0 || height == 0 {
        return;
    }
    debug_assert_eq!(dst_argb.len(), width * height);

    #[cfg(target_endian = "little")]
    {
        let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst_argb);
        let dst_stride = width * 4;
        match layout {
            PixelLayout::Rgb8 => {
                crate::packed_pixels::rgb_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
            }
            PixelLayout::Rgba8 => {
                crate::packed_pixels::rgba_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
                if force_opaque {
                    crate::packed_pixels::fill_alpha_bgra(dst_bytes).expect("validated sizes");
                }
            }
            PixelLayout::Bgr8 => {
                crate::packed_pixels::bgr_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
            }
            PixelLayout::Bgra8 => {
                if src_stride_bytes == dst_stride {
                    dst_bytes.copy_from_slice(&src[..dst_stride * height]);
                } else {
                    for y in 0..height {
                        dst_bytes[y * dst_stride..(y + 1) * dst_stride].copy_from_slice(
                            &src[y * src_stride_bytes..y * src_stride_bytes + dst_stride],
                        );
                    }
                }
                if force_opaque {
                    crate::packed_pixels::fill_alpha_bgra(dst_bytes).expect("validated sizes");
                }
            }
            PixelLayout::Argb8 => {
                crate::packed_pixels::argb_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
                if force_opaque {
                    crate::packed_pixels::fill_alpha_bgra(dst_bytes).expect("validated sizes");
                }
            }
            PixelLayout::L8 => {
                crate::packed_pixels::gray_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
            }
            PixelLayout::La8 => {
                crate::packed_pixels::gray_alpha_to_bgra_strided(
                    src,
                    dst_bytes,
                    width,
                    height,
                    src_stride_bytes,
                    dst_stride,
                )
                .expect("validated sizes");
                if force_opaque {
                    crate::packed_pixels::fill_alpha_bgra(dst_bytes).expect("validated sizes");
                }
            }
            PixelLayout::Yuv420 => unreachable!("YUV420 is not valid for VP8L"),
        }
    }

    #[cfg(target_endian = "big")]
    {
        for y in 0..height {
            let dst_row = &mut dst_argb[y * width..(y + 1) * width];
            let src_row = &src[y * src_stride_bytes..];
            match layout {
                PixelLayout::Rgb8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 3].as_chunks::<3>().0)
                    {
                        *dst = make_argb(255, p[0], p[1], p[2]);
                    }
                }
                PixelLayout::Rgba8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 4].as_chunks::<4>().0)
                    {
                        let a = if force_opaque { 255 } else { p[3] };
                        *dst = make_argb(a, p[0], p[1], p[2]);
                    }
                }
                PixelLayout::Bgr8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 3].as_chunks::<3>().0)
                    {
                        *dst = make_argb(255, p[2], p[1], p[0]);
                    }
                }
                PixelLayout::Bgra8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 4].as_chunks::<4>().0)
                    {
                        let a = if force_opaque { 255 } else { p[3] };
                        *dst = make_argb(a, p[2], p[1], p[0]);
                    }
                }
                PixelLayout::Argb8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 4].as_chunks::<4>().0)
                    {
                        let a = if force_opaque { 255 } else { p[0] };
                        *dst = make_argb(a, p[1], p[2], p[3]);
                    }
                }
                PixelLayout::L8 => {
                    for (dst, &g) in dst_row.iter_mut().zip(&src_row[..width]) {
                        *dst = make_argb(255, g, g, g);
                    }
                }
                PixelLayout::La8 => {
                    for (dst, p) in dst_row
                        .iter_mut()
                        .zip(src_row[..width * 2].as_chunks::<2>().0)
                    {
                        let a = if force_opaque { 255 } else { p[1] };
                        *dst = make_argb(a, p[0], p[0], p[0]);
                    }
                }
                PixelLayout::Yuv420 => unreachable!("YUV420 is not valid for VP8L"),
            }
        }
    }
}

/// Mask off RGB bits of any pixel whose alpha byte is 0. The u32 ARGB layout
/// has alpha in the high byte (little-endian: [B,G,R,A] in memory). Pixels
/// with alpha=0 become `0x00_00_00_00`, freeing the encoder to represent
/// them with a single palette/cache entry.
#[inline]
fn cleanup_transparent_argb(argb: &mut [u32]) {
    for px in argb.iter_mut() {
        if (*px >> 24) == 0 {
            *px = 0;
        }
    }
}

/// Result of entropy analysis for transform selection.
/// Matches libwebp's EntropyIx enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntropyMode {
    /// No transforms (raw pixel values).
    Direct,
    /// Predictor transform only.
    Spatial,
    /// Subtract green transform only.
    SubGreen,
    /// Subtract green + predictor transforms.
    SpatialSubGreen,
    /// Palette transform.
    Palette,
}

struct AnalyzeResult {
    mode: EntropyMode,
    /// True if raw input image has R == 0 && B == 0 on every pixel (libwebp b5a422670).
    red_and_blue_always_zero: bool,
    /// True if the chosen entropy mode's transformed R & B channels are always zero.
    red_and_blue_transformed_always_zero: bool,
}

/// Transform combination to try during multi-config encoding.
/// Extends EntropyMode with PaletteAndSpatial variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrunchMode {
    Direct,
    Spatial,
    SubGreen,
    SpatialSubGreen,
    Palette,
    PaletteAndSpatial,
}

impl CrunchMode {
    fn from_entropy_mode(mode: EntropyMode) -> Self {
        match mode {
            EntropyMode::Direct => CrunchMode::Direct,
            EntropyMode::Spatial => CrunchMode::Spatial,
            EntropyMode::SubGreen => CrunchMode::SubGreen,
            EntropyMode::SpatialSubGreen => CrunchMode::SpatialSubGreen,
            EntropyMode::Palette => CrunchMode::Palette,
        }
    }
}

/// Palette sorting strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PaletteSorting {
    /// Lexicographic sort (BTreeSet natural order).
    Lexicographic,
    /// Greedy nearest-neighbor to minimize deltas (current default).
    MinimizeDelta,
}

/// Configuration for one encoding attempt in multi-config mode.
#[derive(Debug, Clone, Copy)]
struct CrunchConfig {
    mode: CrunchMode,
    palette_sorting: PaletteSorting,
}

/// Generate the list of configurations to try based on method and quality.
///
/// - Methods 0-4: single config (entropy-based best guess)
/// - Method 5, quality >= 75: best guess + PaletteAndSpatial variant if palette available
/// - Method 6, quality == 100: brute-force all viable modes
fn generate_crunch_configs(
    analysis: &AnalyzeResult,
    palette_available: bool,
    method: u8,
    quality: u8,
) -> Vec<CrunchConfig> {
    let best_mode = CrunchMode::from_entropy_mode(analysis.mode);
    let default_sorting = PaletteSorting::MinimizeDelta;

    // Method 6, quality 100: brute-force all viable modes
    if method >= 6 && quality >= 100 {
        let mut configs = Vec::with_capacity(8);
        // All 4 non-palette modes, skipping SubtractGreen variants when input
        // R & B are already identically zero (libwebp b5a422670).
        for &mode in &[
            CrunchMode::Direct,
            CrunchMode::Spatial,
            CrunchMode::SubGreen,
            CrunchMode::SpatialSubGreen,
        ] {
            if matches!(mode, CrunchMode::SubGreen | CrunchMode::SpatialSubGreen)
                && analysis.red_and_blue_always_zero
            {
                continue;
            }
            configs.push(CrunchConfig {
                mode,
                palette_sorting: default_sorting,
            });
        }
        // Both palette modes if palette available, each with 2 sorting strategies
        if palette_available {
            for &mode in &[CrunchMode::Palette, CrunchMode::PaletteAndSpatial] {
                for &sorting in &[PaletteSorting::Lexicographic, PaletteSorting::MinimizeDelta] {
                    configs.push(CrunchConfig {
                        mode,
                        palette_sorting: sorting,
                    });
                }
            }
        }
        return configs;
    }

    // Method 5, quality >= 75: best guess + variant
    if method >= 5 && quality >= 75 && palette_available {
        let mut configs = vec![CrunchConfig {
            mode: best_mode,
            palette_sorting: default_sorting,
        }];
        // If best is Palette, also try PaletteAndSpatial (and vice versa)
        let variant = match best_mode {
            CrunchMode::Palette => Some(CrunchMode::PaletteAndSpatial),
            CrunchMode::PaletteAndSpatial => Some(CrunchMode::Palette),
            _ => None,
        };
        if let Some(v) = variant {
            configs.push(CrunchConfig {
                mode: v,
                palette_sorting: default_sorting,
            });
        }
        return configs;
    }

    // Default: single config
    vec![CrunchConfig {
        mode: best_mode,
        palette_sorting: default_sorting,
    }]
}

/// Analyze image entropy to determine the best transform combination.
///
/// Matches libwebp's AnalyzeEntropy: builds 13 histograms (256 buckets each)
/// in a single pass, estimates Shannon entropy for 5 transform modes, and picks
/// the mode with lowest total entropy.
fn analyze_entropy(
    argb: &[u32],
    width: usize,
    height: usize,
    use_palette: bool,
    palette_size: usize,
    transform_bits: u8,
) -> AnalyzeResult {
    // Short-circuit for small palettes (always win due to pixel packing)
    if use_palette && palette_size <= 16 {
        let rb_zero = argb.iter().all(|&p| (p & 0x00ff_00ff) == 0);
        return AnalyzeResult {
            mode: EntropyMode::Palette,
            red_and_blue_always_zero: rb_zero,
            red_and_blue_transformed_always_zero: true,
        };
    }

    // 13 histogram categories matching libwebp's HistoIx enum
    const HISTO_ALPHA: usize = 0;
    const HISTO_RED: usize = 1;
    const HISTO_GREEN: usize = 2;
    const HISTO_BLUE: usize = 3;
    const HISTO_ALPHA_PRED: usize = 4;
    const HISTO_RED_PRED: usize = 5;
    const HISTO_GREEN_PRED: usize = 6;
    const HISTO_BLUE_PRED: usize = 7;
    const HISTO_RED_SUB_GREEN: usize = 8;
    const HISTO_BLUE_SUB_GREEN: usize = 9;
    const HISTO_RED_PRED_SUB_GREEN: usize = 10;
    const HISTO_BLUE_PRED_SUB_GREEN: usize = 11;
    const HISTO_PALETTE: usize = 12;
    const NUM_HISTO: usize = 13;
    const NUM_BUCKETS: usize = 256;

    let mut histo = [[0u32; NUM_BUCKETS]; NUM_HISTO];

    // Scan all pixels, building histograms
    let mut pix_prev = argb[0]; // Skip first pixel (no left neighbor)
    for y in 0..height {
        for x in 0..width {
            let pix = argb[y * width + x];
            let pix_diff = sub_pixels(pix, pix_prev);
            pix_prev = pix;

            // Skip pixels identical to left neighbor or above neighbor
            if pix_diff == 0 || (y > 0 && pix == argb[(y - 1) * width + x]) {
                continue;
            }

            let a = (pix >> 24) as usize;
            let r = ((pix >> 16) & 0xff) as usize;
            let g = ((pix >> 8) & 0xff) as usize;
            let b = (pix & 0xff) as usize;

            // kDirect: raw channel values
            histo[HISTO_ALPHA][a] += 1;
            histo[HISTO_RED][r] += 1;
            histo[HISTO_GREEN][g] += 1;
            histo[HISTO_BLUE][b] += 1;

            // kSpatial: per-channel prediction difference
            let da = ((pix_diff >> 24) & 0xff) as usize;
            let dr = ((pix_diff >> 16) & 0xff) as usize;
            let dg = ((pix_diff >> 8) & 0xff) as usize;
            let db = (pix_diff & 0xff) as usize;
            histo[HISTO_ALPHA_PRED][da] += 1;
            histo[HISTO_RED_PRED][dr] += 1;
            histo[HISTO_GREEN_PRED][dg] += 1;
            histo[HISTO_BLUE_PRED][db] += 1;

            // kSubGreen: R-G and B-G (mod 256)
            histo[HISTO_RED_SUB_GREEN][(r.wrapping_sub(g)) & 0xff] += 1;
            histo[HISTO_BLUE_SUB_GREEN][(b.wrapping_sub(g)) & 0xff] += 1;

            // kSpatialSubGreen: (R-G) and (B-G) of prediction difference
            histo[HISTO_RED_PRED_SUB_GREEN][(dr.wrapping_sub(dg)) & 0xff] += 1;
            histo[HISTO_BLUE_PRED_SUB_GREEN][(db.wrapping_sub(dg)) & 0xff] += 1;

            // kPalette: hash of raw pixel
            let hash = hash_pix(pix);
            histo[HISTO_PALETTE][hash as usize] += 1;
        }
    }

    // Add one zero to predicted histograms (matching libwebp's correction).
    // The pix_diff == 0 skip removes zeros too aggressively.
    histo[HISTO_RED_PRED_SUB_GREEN][0] += 1;
    histo[HISTO_BLUE_PRED_SUB_GREEN][0] += 1;
    histo[HISTO_RED_PRED][0] += 1;
    histo[HISTO_GREEN_PRED][0] += 1;
    histo[HISTO_BLUE_PRED][0] += 1;
    histo[HISTO_ALPHA_PRED][0] += 1;

    // Compute VP8LBitsEntropy for each histogram
    let mut entropy_comp = [0u64; NUM_HISTO];
    for j in 0..NUM_HISTO {
        entropy_comp[j] = vp8l_bits_entropy(&histo[j]);
    }

    // Combine into 5 mode entropies
    let mut entropy = [0u64; 5];
    entropy[0] = entropy_comp[HISTO_ALPHA]
        + entropy_comp[HISTO_RED]
        + entropy_comp[HISTO_GREEN]
        + entropy_comp[HISTO_BLUE]; // kDirect
    entropy[1] = entropy_comp[HISTO_ALPHA_PRED]
        + entropy_comp[HISTO_RED_PRED]
        + entropy_comp[HISTO_GREEN_PRED]
        + entropy_comp[HISTO_BLUE_PRED]; // kSpatial
    entropy[2] = entropy_comp[HISTO_ALPHA]
        + entropy_comp[HISTO_RED_SUB_GREEN]
        + entropy_comp[HISTO_GREEN]
        + entropy_comp[HISTO_BLUE_SUB_GREEN]; // kSubGreen
    entropy[3] = entropy_comp[HISTO_ALPHA_PRED]
        + entropy_comp[HISTO_RED_PRED_SUB_GREEN]
        + entropy_comp[HISTO_GREEN_PRED]
        + entropy_comp[HISTO_BLUE_PRED_SUB_GREEN]; // kSpatialSubGreen
    entropy[4] = entropy_comp[HISTO_PALETTE]; // kPalette

    // Add transform overhead costs (in LOG_2_PRECISION_BITS fixed-point)
    // kLog2Table[14] = log2(14) * (1 << 23): cost of storing 14 predictor modes per tile
    const LOG2_14_FIXED: u64 = 31938408;
    // kLog2Table[24] = log2(24) * (1 << 23): cost of storing color transform per tile
    const LOG2_24_FIXED: u64 = 38461453;

    let tiles_w = subsample_size(width as u32, transform_bits) as u64;
    let tiles_h = subsample_size(height as u32, transform_bits) as u64;
    entropy[1] += tiles_w * tiles_h * LOG2_14_FIXED; // kSpatial overhead
    entropy[3] += tiles_w * tiles_h * LOG2_24_FIXED; // kSpatialSubGreen overhead

    // Palette overhead: palette_size * 8 bits estimated per entry
    const LOG_2_PRECISION_BITS: u32 = 23;
    if use_palette {
        entropy[4] += (palette_size as u64 * 8) << LOG_2_PRECISION_BITS;
    }

    // Find minimum entropy mode
    let last_mode = if use_palette { 5 } else { 4 };
    let mut best_idx = 0usize;
    for k in 1..last_mode {
        if entropy[k] < entropy[best_idx] {
            best_idx = k;
        }
    }

    let mode = match best_idx {
        0 => EntropyMode::Direct,
        1 => EntropyMode::Spatial,
        2 => EntropyMode::SubGreen,
        3 => EntropyMode::SpatialSubGreen,
        4 => EntropyMode::Palette,
        _ => unreachable!(),
    };

    // Every skipped pixel above equals an earlier pixel (pix_prev or
    // prev_row[x]), so argb[0] together with HISTO_RED and HISTO_BLUE cover
    // all distinct colors in the image (libwebp b5a422670).
    let red_and_blue_always_zero = (argb[0] & 0x00ff_00ff) == 0
        && (1..NUM_BUCKETS).all(|i| (histo[HISTO_RED][i] | histo[HISTO_BLUE][i]) == 0);

    // Check if red and blue are always zero in the chosen mode's histograms
    let (red_histo_idx, blue_histo_idx) = match best_idx {
        0 => (HISTO_RED, HISTO_BLUE),
        1 => (HISTO_RED_PRED, HISTO_BLUE_PRED),
        2 => (HISTO_RED_SUB_GREEN, HISTO_BLUE_SUB_GREEN),
        3 => (HISTO_RED_PRED_SUB_GREEN, HISTO_BLUE_PRED_SUB_GREEN),
        4 => (HISTO_RED, HISTO_BLUE), // palette mode
        _ => unreachable!(),
    };

    let red_and_blue_transformed_always_zero =
        (1..NUM_BUCKETS).all(|i| (histo[red_histo_idx][i] | histo[blue_histo_idx][i]) == 0);

    AnalyzeResult {
        mode,
        red_and_blue_always_zero,
        red_and_blue_transformed_always_zero,
    }
}

/// Hash a pixel for palette entropy approximation (matching libwebp's HashPix).
#[inline]
fn hash_pix(pix: u32) -> u8 {
    let v = (pix as u64).wrapping_add((pix >> 19) as u64);
    let h = v.wrapping_mul(0x39c5fba7u64);
    ((h & 0xffffffff) >> 24) as u8
}

/// Fast path for 1-color lossless images (libwebp 5c32b3455 / 0a5b7aef1).
/// Skips entropy analysis, LZ77, and histogram clustering, emitting the 5
/// minimal single-symbol Huffman trees directly (28..32 bytes with headers).
fn encode_single_color_vp8l(
    color: u32,
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &Vp8lConfig,
) -> Vec<u8> {
    let mut writer = BitWriter::with_capacity(32);

    if !config.omit_headers {
        writer.write_bits(0x2f, 8);
        writer.write_bits((width - 1) as u64, 14);
        writer.write_bits((height - 1) as u64, 14);
        writer.write_bit(has_alpha);
        writer.write_bits(0, 3);
    }

    let g = (color >> 8) & 0xff;
    let r = (color >> 16) & 0xff;
    let b = color & 0xff;
    let c = if config.use_subtract_green && r == g && b == g && g > 1 {
        // SubtractGreen zeroes R and B to save 11 bits on gray with G > 1.
        writer.write_bit(true);
        writer.write_bits(2, 2); // SubtractGreen = 2
        color & 0xff00_ff00
    } else {
        color
    };

    writer.write_bit(false); // No more transforms.
    writer.write_bit(false); // No color cache.
    writer.write_bit(false); // No histogram image.

    // 4 single-symbol trees (G, R, B, A) + empty distance tree, 0 data bits.
    for shift in [8u32, 16, 0, 24] {
        let sym = u64::from((c >> shift) & 0xff);
        if sym <= 1 {
            writer.write_bits(0x01 | (sym << 3), 4);
        } else {
            writer.write_bits(0x05 | (sym << 3), 11);
        }
    }
    writer.write_bits(0x01, 4); // Empty distance tree.
    writer.finish()
}

/// Encode ARGB pixels (internal). Orchestrates multi-config testing for high
/// quality/method settings, keeping the smallest output.
pub(crate) fn encode_argb(
    argb: &mut [u32],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &Vp8lConfig,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<Vec<u8>> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);

    // 1-color fast path (libwebp 5c32b3455): when all pixels are identical,
    // emit 5 minimal single-symbol Huffman trees directly.
    if !config.parity
        && config.use_palette
        && let Some(&first) = argb.first()
        && argb.iter().all(|&p| p == first)
    {
        progress
            .on_progress(100)
            .map_err(|e| at!(EncodeError::from(e)))?;
        return Ok(encode_single_color_vp8l(
            first, width, height, has_alpha, config,
        ));
    }

    // Determine if palette is available (needed for config generation)
    let palette_candidate = if config.use_palette {
        can_use_palette(argb)
    } else {
        false
    };

    // Method 0 (low_effort): skip the entropy analysis entirely — libwebp's
    // EncoderAnalyze comments "AnalyzeEntropy is somewhat slow" and hardwires
    // the single config: palette when available, else SubtractGreen+Predictor,
    // with the cheap (sorted/lexicographic) palette order.
    let (configs, red_and_blue_transformed_always_zero) = if config.quality.method == 0 {
        // rb_zero is unused at m0: low_effort forces cross-color off anyway
        // (libwebp leaves the flag unset on this path).
        (
            vec![CrunchConfig {
                mode: if palette_candidate {
                    CrunchMode::Palette
                } else {
                    CrunchMode::SpatialSubGreen
                },
                palette_sorting: PaletteSorting::Lexicographic,
            }],
            false,
        )
    } else {
        // Run entropy analysis (used for single-config best guess)
        let palette_size_est = if palette_candidate {
            // Quick count for entropy estimation (don't build full transform yet)
            ColorIndexTransform::try_build_with_stop(argb, &stop)
                .map_err(|e| at!(EncodeError::from(e)))?
                .as_ref()
                .map(|p| p.palette.len())
                .unwrap_or(0)
        } else {
            0
        };
        let histo_bits_est =
            get_histo_bits_palette(width, height, config.quality.method, palette_candidate);
        let transform_bits_est = get_transform_bits(config.quality.method, histo_bits_est);
        let transform_bits_clamped = clamp_bits(
            width,
            height,
            transform_bits_est,
            MIN_TRANSFORM_BITS,
            MAX_TRANSFORM_BITS,
            MAX_PREDICTOR_IMAGE_SIZE,
        );
        let analysis = analyze_entropy(
            argb,
            width,
            height,
            palette_candidate,
            palette_size_est,
            transform_bits_clamped,
        );

        let configs = generate_crunch_configs(
            &analysis,
            palette_candidate,
            config.quality.method,
            config.quality.quality,
        );
        // #38 alpha-parity diagnostics, format-comparable to the VP8LDBG dump
        // in the instrumented libwebp tree (EncoderAnalyze).
        #[cfg(feature = "mode_debug")]
        if std::env::var("ZVP8LDBG").is_ok() {
            std::eprintln!(
                "ZVP8LDBG analyze {width}x{height} q={} m={} palette_size={palette_size_est} use_palette={} histo_bits={histo_bits_est} transform_bits={transform_bits_clamped} mode={:?} rb_zero={} n_configs={}",
                config.quality.quality,
                config.quality.method,
                u8::from(palette_candidate),
                analysis.mode,
                u8::from(analysis.red_and_blue_transformed_always_zero),
                configs.len(),
            );
            for (i, c) in configs.iter().enumerate() {
                std::eprintln!(
                    "ZVP8LDBG   config[{i}] mode={:?} sorting={:?}",
                    c.mode,
                    c.palette_sorting
                );
            }
        }
        (configs, analysis.red_and_blue_transformed_always_zero)
    };

    progress
        .on_progress(5)
        .map_err(|e| at!(EncodeError::from(e)))?;

    let result = if configs.len() == 1 {
        let sub = ScaledProgress::new(progress, 5, 99);
        // Single config: encode in place (no clone needed)
        encode_argb_single_config(
            argb,
            width,
            height,
            has_alpha,
            config,
            &configs[0],
            red_and_blue_transformed_always_zero,
            None,
            &stop,
            &sub,
        )
    } else {
        // Multi-config: clone original pixels, try each config, keep smallest.
        // Track tested palettes per CrunchMode to skip duplicate sorted
        // palettes without re-encoding (libwebp 59070caec).
        let original = argb.to_vec();
        let mut best_output: Option<Vec<u8>> = None;
        let total_configs = configs.len();
        let mut tested_palettes: Vec<Vec<u32>> = Vec::new();
        let mut last_palette_mode: Option<CrunchMode> = None;

        for (idx, crunch_config) in configs.iter().enumerate() {
            stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            let prebuilt_palette = if matches!(
                crunch_config.mode,
                CrunchMode::Palette | CrunchMode::PaletteAndSpatial
            ) {
                if last_palette_mode != Some(crunch_config.mode) {
                    tested_palettes.clear();
                    last_palette_mode = Some(crunch_config.mode);
                }
                let minimize_delta =
                    matches!(crunch_config.palette_sorting, PaletteSorting::MinimizeDelta);
                let pt = ColorIndexTransform::try_build_with_sorting_with_stop(
                    &original,
                    minimize_delta,
                    &stop,
                )
                .map_err(|e| at!(EncodeError::from(e)))?;
                if let Some(ref p) = pt {
                    if tested_palettes.iter().any(|prev| prev == &p.palette) {
                        continue;
                    }
                    tested_palettes.push(p.palette.clone());
                }
                pt
            } else {
                None
            };

            argb.copy_from_slice(&original);
            let start = 5u8 + ((idx * 94) / total_configs) as u8;
            let end = (5u8 + (((idx + 1) * 94) / total_configs) as u8).min(99);
            let sub = ScaledProgress::new(progress, start, end);
            match encode_argb_single_config(
                argb,
                width,
                height,
                has_alpha,
                config,
                crunch_config,
                red_and_blue_transformed_always_zero,
                prebuilt_palette,
                &stop,
                &sub,
            ) {
                Ok(output) => {
                    let keep = match &best_output {
                        None => true,
                        Some(best) => output.len() < best.len(),
                    };
                    if keep {
                        best_output = Some(output);
                    }
                }
                Err(e) if matches!(e.error(), EncodeError::Cancelled(_)) => return Err(e),
                Err(_) => {
                    // Skip configs that fail (e.g., palette mode on non-palette image)
                }
            }
        }

        best_output.ok_or_else(|| {
            at!(EncodeError::InvalidBufferSize(alloc::format!(
                "all {} crunch configs failed",
                configs.len()
            )))
        })
    };

    // Print instrumentation stats if ZENWEBP_TRACE is set
    #[cfg(feature = "std")]
    {
        if std::env::var("ZENWEBP_TRACE").is_ok() {
            super::entropy::print_entropy_stats();
            super::meta_huffman::print_clustering_stats();
        }
    }

    result
}

/// Encode ARGB pixels with a specific transform configuration.
#[allow(clippy::too_many_arguments)]
fn encode_argb_single_config(
    argb: &mut [u32],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &Vp8lConfig,
    crunch: &CrunchConfig,
    red_and_blue_always_zero: bool,
    prebuilt_palette: Option<ColorIndexTransform>,
    stop: &dyn enough::Stop,
    progress: &dyn EncodeProgress,
) -> EncodeResult<Vec<u8>> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let mut writer = BitWriter::with_capacity(width * height / 2);

    // The ALPH-embedded stream (`config.omit_headers`) begins directly at
    // the transform bits: no signature, no dimensions, no version. libwebp
    // writes those only in `VP8LEncodeImage`, not in the `VP8LEncodeStream`
    // used for the alpha plane. (#38)
    if !config.omit_headers {
        // Write VP8L signature
        writer.write_bits(0x2f, 8);

        // Write dimensions
        writer.write_bits((width - 1) as u64, 14);
        writer.write_bits((height - 1) as u64, 14);

        // Alpha hint and version
        writer.write_bit(has_alpha);
        writer.write_bits(0, 3); // version 0
    }

    // Derive transform flags from CrunchMode
    let use_palette = matches!(
        crunch.mode,
        CrunchMode::Palette | CrunchMode::PaletteAndSpatial
    );
    let use_predictor = config.use_predictor
        && matches!(
            crunch.mode,
            CrunchMode::Spatial | CrunchMode::SpatialSubGreen | CrunchMode::PaletteAndSpatial
        );
    let use_subtract_green = config.use_subtract_green
        && matches!(
            crunch.mode,
            CrunchMode::SubGreen | CrunchMode::SpatialSubGreen
        );
    // Cross-color only when: not palette, R/B not always zero, and predictor is on.
    // For PaletteAndSpatial, cross-color is never used (matching libwebp).
    // Method 0 never uses cross-color (libwebp: low_effort → use_cross_color = 0).
    // libwebp: `use_cross_color = red_and_blue_always_zero ? 0 : use_predict`
    // (vp8l_enc.c) — an image whose R/B channels are constant-zero for the
    // chosen mode (e.g. every alpha-in-green ALPH plane) gains nothing from
    // cross-color, and libwebp skips the transform entirely. (#38)
    let use_cross_color = config.use_cross_color
        && config.quality.method != 0
        && !use_palette
        && use_predictor
        && !red_and_blue_always_zero
        && !matches!(crunch.mode, CrunchMode::PaletteAndSpatial);

    // Build palette transform if needed (reusing prebuilt palette from crunch dedup)
    let minimize_delta = matches!(crunch.palette_sorting, PaletteSorting::MinimizeDelta);
    let palette_transform = if use_palette {
        if prebuilt_palette.is_some() {
            prebuilt_palette
        } else {
            ColorIndexTransform::try_build_with_sorting_with_stop(argb, minimize_delta, &stop)
                .map_err(|e| at!(EncodeError::from(e)))?
        }
    } else {
        None
    };

    // Apply near-lossless preprocessing if enabled.
    // Matching libwebp: only when not palette and not predictor mode.
    if config.near_lossless < 100 && !use_palette && !use_predictor {
        super::near_lossless::apply_near_lossless(argb, width, height, config.near_lossless, &stop)
            .map_err(|e| at!(EncodeError::from(e)))?;
    }

    // Apply transforms and signal them in bitstream.
    // Order: SubtractGreen → Predictor → CrossColor (matching libwebp).
    // For PaletteAndSpatial: ColorIndexing first, then Predictor.
    // The decoder reverses this order (LIFO).

    // For non-palette modes: SubtractGreen → Predictor → CrossColor
    if !use_palette {
        // Subtract green transform (applied first, decorrelates R/B from G)
        if use_subtract_green {
            writer.write_bit(true); // transform present
            writer.write_bits(2, 2); // subtract green = 2
            // Chunked so `stop` is polled between ~1M-pixel slices even on
            // adversarially large images (the per-pixel pass itself is SIMD
            // and exact — splitting it changes nothing).
            for chunk in argb.chunks_mut(1 << 20) {
                apply_subtract_green(chunk);
                stop.check().map_err(|e| at!(EncodeError::from(e)))?;
            }
        }

        // Predictor transform (applied second, on subtract-green'd image)
        if use_predictor {
            write_predictor_transform(
                &mut writer,
                argb,
                width,
                height,
                config,
                config.near_lossless,
                use_subtract_green,
                &stop,
            )
            .map_err(|e| at!(EncodeError::from(e)))?;
        }

        // Cross-color transform (applied third, on predictor residuals)
        if use_cross_color {
            write_cross_color_transform(&mut writer, argb, width, height, config, &stop)
                .map_err(|e| at!(EncodeError::from(e)))?;
        }
    }

    // Color indexing transform
    // After palette, we may operate on a packed (narrower) image.
    let mut packed_buf: Option<Vec<u32>> = None;
    let mut enc_width = width; // Effective width for LZ77/Huffman (may be packed)

    if let Some(ref palette) = palette_transform {
        let palette_size = palette.palette.len();
        // Matching libwebp: if last element is 0 and palette_size > 17, omit it
        // (decoder fills with zeros). Only for non-packed palettes.
        let encoded_palette_size = if palette.palette[palette_size - 1] == 0 && palette_size > 17 {
            palette_size - 1
        } else {
            palette_size
        };

        writer.write_bit(true); // transform present
        writer.write_bits(3, 2); // color indexing = 3
        writer.write_bits((encoded_palette_size - 1) as u64, 8);

        // Write palette with delta encoding using encode_image_no_huffman
        let mut tmp_palette = Vec::with_capacity(encoded_palette_size);
        tmp_palette.push(palette.palette[0]);
        for w in palette.palette[..encoded_palette_size].windows(2) {
            tmp_palette.push(sub_pixels(w[1], w[0]));
        }
        zbit_img(1);
        encode_image_no_huffman(
            &mut writer,
            &tmp_palette,
            encoded_palette_size,
            1,
            20,
            config.parity,
            &stop,
        )
        .map_err(|e| at!(EncodeError::from(e)))?;
        zbit_img(0);

        // Apply transform and bundle pixels
        let xbits = palette.xbits();
        palette
            .apply_with_stop(argb, &stop)
            .map_err(|e| at!(EncodeError::from(e)))?;

        if xbits > 0 {
            let packed_width = subsample_size(width as u32, xbits) as usize;
            let packed = super::transforms::bundle_color_map_with_stop(argb, width, xbits, &stop)
                .map_err(|e| at!(EncodeError::from(e)))?;
            enc_width = packed_width;
            packed_buf = Some(packed);
        }

        // PaletteAndSpatial: apply predictor on the palette-indexed image
        if matches!(crunch.mode, CrunchMode::PaletteAndSpatial) {
            // Predictor operates on the indexed (possibly packed) image
            let pred_argb: &mut [u32] = if let Some(ref mut buf) = packed_buf {
                buf
            } else {
                argb
            };
            // The predictor runs on the palette INDEX plane here, and
            // near-lossless residual quantization on indices would swap
            // colors arbitrarily (index ± 1 is an unrelated palette entry).
            // libwebp forces strength 100 for palette images
            // (`EncodeStreamHook`: `enc->use_palette_ ? 100 : near_lossless`);
            // without this guard `with_near_lossless(q < 100)` corrupted
            // every PaletteAndSpatial encode (#78-A).
            write_predictor_transform(
                &mut writer,
                pred_argb,
                enc_width,
                pred_argb.len() / enc_width,
                config,
                100,
                false, // no subtract green with palette
                &stop,
            )
            .map_err(|e| at!(EncodeError::from(e)))?;
        }
    }

    // No more transforms
    writer.write_bit(false);
    progress
        .on_progress(35)
        .map_err(|e| at!(EncodeError::from(e)))?;

    // Use packed buffer if palette bundling was applied
    let enc_argb: &[u32] = if let Some(ref buf) = packed_buf {
        buf
    } else {
        argb
    };
    let enc_height = enc_argb.len() / enc_width;

    // Build backward references (determines optimal cache_bits via entropy estimation)
    let cache_bits_max = match config.cache_bits {
        None => {
            // Auto-detect optimal cache size
            if let Some(ref pt) = palette_transform {
                palette_cache_bits_ceiling(pt.palette.len())
            } else {
                10 // Auto-detect: try all sizes up to MAX_COLOR_CACHE_BITS
            }
        }
        Some(bits) => bits.min(10),
    };
    let enc_palette_size = palette_transform
        .as_ref()
        .map(|pt| pt.palette.len())
        .unwrap_or(0);
    stop.check().map_err(|e| at!(EncodeError::from(e)))?;

    // libwebp's do_no_cache mode (EncoderAnalyze: method 5+, quality 75+):
    // carry an independently optimized cache-free token stream alongside the
    // cache-optimized one, and pick between them by full encode below.
    let auto_cache = config.cache_bits.is_none();
    let do_no_cache = auto_cache && config.quality.method >= 5 && config.quality.quality >= 75;

    let result = if enc_palette_size > 0 {
        get_backward_references_with_palette(
            enc_argb,
            enc_width,
            enc_height,
            config.quality.quality,
            config.quality.method,
            cache_bits_max,
            enc_palette_size,
            do_no_cache,
            config.parity,
            &stop,
        )
    } else {
        get_backward_references(
            enc_argb,
            enc_width,
            enc_height,
            config.quality.quality,
            config.quality.method,
            cache_bits_max,
            do_no_cache,
            config.parity,
            &stop,
        )
    }
    .map_err(|e| at!(EncodeError::from(e)))?;

    progress
        .on_progress(70)
        .map_err(|e| at!(EncodeError::from(e)))?;

    let is_palette = palette_transform.is_some();

    if let Some(refs_no_cache) = result.refs_no_cache {
        // Trial 1: the independently optimized cache-free stream.
        stop.check().map_err(|e| at!(EncodeError::from(e)))?;
        let output_no_cache = encode_image_data(
            writer.clone(),
            &refs_no_cache,
            0,
            enc_argb,
            enc_width,
            enc_height,
            config,
            is_palette,
            &stop,
        )
        .map_err(|e| at!(EncodeError::from(e)).at_str("encode VP8L image data"))?;

        // Trial 2: the cache-optimized stream.
        stop.check().map_err(|e| at!(EncodeError::from(e)))?;
        let output_with_cache = encode_image_data(
            writer,
            &result.refs,
            result.cache_bits,
            enc_argb,
            enc_width,
            enc_height,
            config,
            is_palette,
            &stop,
        )
        .map_err(|e| at!(EncodeError::from(e)).at_str("encode VP8L image data"))?;

        #[cfg(feature = "std")]
        if std::env::var_os("ZENWEBP_CACHE_TRIAL_TRACE").is_some() {
            std::eprintln!(
                "cache_trial: no_cache={} with_cache={} (bits={})",
                output_no_cache.len(),
                output_with_cache.len(),
                result.cache_bits
            );
        }
        if output_no_cache.len() <= output_with_cache.len() {
            Ok(output_no_cache)
        } else {
            Ok(output_with_cache)
        }
    } else {
        encode_image_data(
            writer,
            &result.refs,
            result.cache_bits,
            enc_argb,
            enc_width,
            enc_height,
            config,
            is_palette,
            &stop,
        )
        .map_err(|e| at!(EncodeError::from(e)).at_str("encode VP8L image data"))
    }
}

/// Apply and signal predictor transform.
///
/// `near_lossless` is the residual-quantization strength for THIS plane
/// (100 = exact); callers pass 100 for the palette-index plane regardless of
/// `config.near_lossless`.
fn write_predictor_transform(
    writer: &mut BitWriter,
    argb: &mut [u32],
    width: usize,
    height: usize,
    config: &Vp8lConfig,
    near_lossless: u8,
    use_subtract_green: bool,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let (min_bits, max_bits) = if config.predictor_bits == 0 {
        let histo_bits = get_histo_bits(width, height, config.quality.method);
        let transform_bits = get_transform_bits(config.quality.method, histo_bits);
        let max_bits = clamp_bits(
            width,
            height,
            transform_bits,
            MIN_TRANSFORM_BITS,
            MAX_TRANSFORM_BITS,
            MAX_PREDICTOR_IMAGE_SIZE,
        );
        // libwebp's ApplyPredictFilter: methods above 4 also search finer
        // samplings, down to max_bits - 2*(method-4).
        let reduction = 2 * config.quality.method.saturating_sub(4);
        let min_bits = clamp_bits(
            width,
            height,
            max_bits.saturating_sub(reduction).max(MIN_TRANSFORM_BITS),
            MIN_TRANSFORM_BITS,
            MAX_TRANSFORM_BITS,
            MAX_PREDICTOR_IMAGE_SIZE,
        )
        .min(max_bits);
        (min_bits, max_bits)
    } else {
        let bits = config
            .predictor_bits
            .clamp(MIN_TRANSFORM_BITS, MAX_TRANSFORM_BITS);
        (bits, bits)
    };
    let max_quantization = if near_lossless < 100 {
        super::near_lossless::max_quantization_from_quality(near_lossless)
    } else {
        1
    };
    let (predictor_data, actual_bits) = apply_predictor_transform_with_stop(
        argb,
        width,
        height,
        min_bits,
        max_bits,
        max_quantization,
        use_subtract_green,
        config.quality.method == 0,
        &stop,
    )?;

    // Signal predictor transform
    writer.write_bit(true); // transform present
    writer.write_bits(0, 2); // predictor = 0
    writer.write_bits((actual_bits - 2) as u64, 3);

    // Write predictor sub-image
    let pred_w = subsample_size(width as u32, actual_bits) as usize;
    let pred_h = subsample_size(height as u32, actual_bits) as usize;
    write_predictor_image(
        writer,
        &predictor_data,
        pred_w,
        pred_h,
        config.quality.quality,
        config.parity,
        &stop,
    )?;
    Ok(())
}

/// Apply and signal cross-color transform.
fn write_cross_color_transform(
    writer: &mut BitWriter,
    argb: &mut [u32],
    width: usize,
    height: usize,
    config: &Vp8lConfig,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    let cc_bits = if config.cross_color_bits == 0 {
        let histo_bits = get_histo_bits(width, height, config.quality.method);
        let transform_bits = get_transform_bits(config.quality.method, histo_bits);
        clamp_bits(
            width,
            height,
            transform_bits,
            MIN_TRANSFORM_BITS,
            MAX_TRANSFORM_BITS,
            MAX_PREDICTOR_IMAGE_SIZE,
        )
    } else {
        config
            .cross_color_bits
            .clamp(MIN_TRANSFORM_BITS, MAX_TRANSFORM_BITS)
    };
    let mut cross_color_data = apply_cross_color_transform_with_stop(
        argb,
        width,
        height,
        cc_bits,
        config.quality.quality,
        &stop,
    )?;

    // Coarsen the multiplier image when it is repetitive, matching the
    // VP8LOptimizeSampling call at the end of VP8LColorSpaceTransform.
    let actual_bits = optimize_sampling(
        &mut cross_color_data,
        width,
        height,
        cc_bits,
        MAX_TRANSFORM_BITS,
    );
    cross_color_data.truncate(
        subsample_size(width as u32, actual_bits) as usize
            * subsample_size(height as u32, actual_bits) as usize,
    );

    // Signal cross-color transform
    writer.write_bit(true); // transform present
    writer.write_bits(1, 2); // cross-color = 1
    writer.write_bits((actual_bits - 2) as u64, 3);

    // Write cross-color sub-image
    let cc_w = subsample_size(width as u32, actual_bits) as usize;
    let cc_h = subsample_size(height as u32, actual_bits) as usize;
    write_cross_color_image(
        writer,
        &cross_color_data,
        cc_w,
        cc_h,
        config.quality.quality,
        config.parity,
        &stop,
    )?;
    Ok(())
}

/// Encode image data from backward references into a VP8L bitstream.
///
/// Handles: color cache signaling, meta-Huffman, Huffman tree construction/writing,
/// and image data encoding. Returns the finished byte buffer.
#[allow(clippy::too_many_arguments)]
fn encode_image_data(
    mut writer: BitWriter,
    refs: &super::types::BackwardRefs,
    cache_bits: u8,
    enc_argb: &[u32],
    enc_width: usize,
    enc_height: usize,
    config: &Vp8lConfig,
    is_palette: bool,
    stop: &dyn enough::Stop,
) -> Result<Vec<u8>, enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    // #38 REFDBG: dump the final backward-ref stream (pairs with LREF in
    // libwebp's StoreImageToBitMask) for bit-level LZ77 comparison.
    #[cfg(feature = "mode_debug")]
    if std::env::var("REFDBG").is_ok() {
        std::eprintln!("ZREF IMG w={enc_width}");
        for token in refs.iter() {
            match *token {
                super::types::PixOrCopy::Literal(v) => std::eprintln!("ZREF L {v:08x}"),
                super::types::PixOrCopy::CacheIdx(i) => std::eprintln!("ZREF C {i}"),
                super::types::PixOrCopy::Copy { len, dist } => {
                    std::eprintln!("ZREF M d={dist} l={len}")
                }
            }
        }
    }

    // #78 emit-time invariant (debug builds, like the #72 one below): the
    // backward-reference stream must cover exactly enc_width * enc_height
    // pixels — a short or long stream is a valid-but-wrong VP8L image that
    // the decoder either truncates or rejects.
    debug_assert_eq!(
        refs.iter()
            .map(|t| match *t {
                super::types::PixOrCopy::Copy { len, .. } => usize::from(len),
                _ => 1,
            })
            .sum::<usize>(),
        enc_width * enc_height,
        "VP8L: backward-ref stream pixel count != enc_width * enc_height"
    );

    // Write color cache info
    if cache_bits > 0 {
        writer.write_bit(true);
        writer.write_bits(cache_bits as u64, 4);
    } else {
        writer.write_bit(false);
    }

    // Build histogram(s) — either single or meta-Huffman with clustering
    let use_meta = config.use_meta_huffman && enc_width > 16 && enc_height > 16;
    let histo_bits = if use_meta {
        get_histo_bits_palette(enc_width, enc_height, config.quality.method, is_palette)
    } else {
        0u8
    };

    // Histogram construction + meta-Huffman clustering are O(refs) passes —
    // poll before them so a big image can't run them unobserved.
    stop.check()?;

    let meta_info = if use_meta {
        build_meta_huffman(
            refs,
            enc_width,
            enc_height,
            histo_bits,
            cache_bits,
            config.quality.quality,
            config.quality.method == 0,
            config.parity,
            &stop,
        )?
    } else {
        build_single_histogram(refs, cache_bits, &stop)?
    };

    // Write meta-Huffman flag and prefix image.
    // Apply optimize_sampling to potentially coarsen the histogram image,
    // matching libwebp's VP8LOptimizeSampling call in EncodeImageInternal.
    let mut meta_info = meta_info;
    if meta_info.num_histograms > 1 {
        writer.write_bit(true); // meta-Huffman present

        // Convert histogram symbols to ARGB pixels (green channel = symbol index)
        // matching libwebp's format: symbol << 8 stored in green channel
        let mut histo_argb: Vec<u32> = meta_info
            .histogram_symbols
            .iter()
            .map(|&sym| (sym as u32) << 8)
            .collect();

        // Optimize sampling: check if histogram image can use coarser blocks
        let actual_histo_bits = optimize_sampling(
            &mut histo_argb,
            enc_width,
            enc_height,
            meta_info.histo_bits,
            MAX_HUFFMAN_BITS,
        );

        writer.write_bits((actual_histo_bits - 2) as u64, 3);

        // Write histogram prefix image (encoded as sub-image)
        let actual_w = subsample_size(enc_width as u32, actual_histo_bits) as usize;
        let actual_h = subsample_size(enc_height as u32, actual_histo_bits) as usize;

        // Convert back to ARGB format for encoding
        let histo_argb_pixels: Vec<u32> = histo_argb[..actual_w * actual_h]
            .iter()
            .map(|&v| {
                let sym = v >> 8;
                make_argb(0, (sym >> 8) as u8, (sym & 0xFF) as u8, 0)
            })
            .collect();

        zbit_img(2);
        encode_image_no_huffman(
            &mut writer,
            &histo_argb_pixels,
            actual_w,
            actual_h,
            config.quality.quality,
            config.parity,
            &stop,
        )?;
        zbit_img(0);

        // Update meta_info to reflect optimized sampling for image data encoding
        if actual_histo_bits != meta_info.histo_bits {
            // Rebuild symbols array at new resolution
            let new_symbols: Vec<u16> = histo_argb[..actual_w * actual_h]
                .iter()
                .map(|&v| (v >> 8) as u16)
                .collect();
            meta_info.histo_bits = actual_histo_bits;
            meta_info.histogram_symbols = new_symbols;
        }
    } else {
        writer.write_bit(false); // no meta-Huffman
    }

    // #72 emit-time invariant (debug builds — runs in `cargo test` and under
    // cargo-fuzz, both of which enable debug-assertions): the number of
    // Huffman groups we are about to write MUST equal what the decoder
    // derives from the entropy image, i.e. `max(histogram_symbols) + 1`.
    // Issue #72 shipped a stream where an extra trailing group was written
    // for a remap-stranded cluster; the decoder sized its group list from the
    // entropy image's max symbol and parsed the surplus trees as pixel data
    // (silent whole-image corruption). This pins that invariant at the emit
    // site rather than relying only on the downstream roundtrip gate.
    debug_assert_eq!(
        meta_info.histograms.len(),
        meta_info.num_histograms,
        "VP8L: histogram count desync (histograms.len vs num_histograms)"
    );
    if meta_info.num_histograms > 1 {
        let max_sym = meta_info
            .histogram_symbols
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as usize;
        debug_assert_eq!(
            meta_info.histograms.len(),
            max_sym + 1,
            "VP8L #72 invariant: trees written ({}) != entropy-image max symbol + 1 ({}); \
             decoder would misparse the surplus trees as pixel data",
            meta_info.histograms.len(),
            max_sym + 1
        );
        // #78: the entropy image must be exactly the tile grid the decoder
        // derives from (width, height, histo_bits) — one symbol per tile.
        let tiles_w = super::types::subsample_size(enc_width as u32, meta_info.histo_bits) as usize;
        let tiles_h =
            super::types::subsample_size(enc_height as u32, meta_info.histo_bits) as usize;
        debug_assert_eq!(
            meta_info.histogram_symbols.len(),
            tiles_w * tiles_h,
            "VP8L: entropy image has {} symbols, tile grid is {}x{} at histo_bits={}",
            meta_info.histogram_symbols.len(),
            tiles_w,
            tiles_h,
            meta_info.histo_bits
        );
    }
    // #78: every group's green/length/cache alphabet must match the
    // cache_bits signaled in the header, or the decoder builds a
    // different-sized tree than the one we serialize.
    debug_assert!(
        meta_info
            .histograms
            .iter()
            .all(|h| h.literal.len() == super::histogram::literal_alphabet_size(cache_bits)),
        "VP8L: histogram green alphabet size != literal_alphabet_size(cache_bits={cache_bits})"
    );

    // Build Huffman codes for each histogram group (5 trees per group)
    let mut all_codes: Vec<HuffmanGroupCodes> = Vec::with_capacity(meta_info.num_histograms);
    for h in &meta_info.histograms {
        all_codes.push(build_huffman_group(h));
    }

    // Write all Huffman trees (5 per histogram group)
    for group in &all_codes {
        write_huffman_tree(&mut writer, &group.literal_lengths);
        write_huffman_tree(&mut writer, &group.red_lengths);
        write_huffman_tree(&mut writer, &group.blue_lengths);
        write_huffman_tree(&mut writer, &group.alpha_lengths);
        write_huffman_tree(&mut writer, &group.dist_lengths);
    }

    // Write image data with spatially-varying Huffman selection
    let mut color_cache = if cache_bits > 0 {
        Some(ColorCache::new(cache_bits))
    } else {
        None
    };

    let histo_xsize = if meta_info.num_histograms > 1 {
        subsample_size(enc_width as u32, meta_info.histo_bits) as usize
    } else {
        0
    };

    let mut x = 0usize;
    let mut y = 0usize;
    let mut argb_idx = 0usize;
    // Tokens advance argb_idx by whole match lengths; poll on the crossed
    // boundary so giant copies can't skip every check residue.
    let mut next_check = EMIT_STOP_CHECK_PIXELS;

    for token in refs.iter() {
        if argb_idx >= next_check {
            stop.check()?;
            next_check = argb_idx.saturating_add(EMIT_STOP_CHECK_PIXELS);
        }
        // Select Huffman group for current tile
        let group_idx = if meta_info.num_histograms > 1 {
            let tile_idx = (y >> meta_info.histo_bits) * histo_xsize + (x >> meta_info.histo_bits);
            meta_info.histogram_symbols[tile_idx] as usize
        } else {
            0
        };
        let codes = &all_codes[group_idx];

        match *token {
            PixOrCopy::Literal(argb_val) => {
                if !codes.literal_trivial {
                    let g = argb_green(argb_val) as usize;
                    writer.write_bits(
                        codes.literal_codes[g].code as u64,
                        codes.literal_codes[g].length,
                    );
                }
                if !codes.red_trivial {
                    let r = argb_red(argb_val) as usize;
                    writer.write_bits(codes.red_codes[r].code as u64, codes.red_codes[r].length);
                }
                if !codes.blue_trivial {
                    let b = argb_blue(argb_val) as usize;
                    writer.write_bits(codes.blue_codes[b].code as u64, codes.blue_codes[b].length);
                }
                if !codes.alpha_trivial {
                    let a = argb_alpha(argb_val) as usize;
                    writer.write_bits(
                        codes.alpha_codes[a].code as u64,
                        codes.alpha_codes[a].length,
                    );
                }

                if let Some(ref mut cache) = color_cache {
                    cache.insert(argb_val);
                }
                x += 1;
                if x >= enc_width {
                    x = 0;
                    y += 1;
                }
                argb_idx += 1;
            }
            PixOrCopy::CacheIdx(idx) => {
                if !codes.literal_trivial {
                    let code = NUM_LITERAL_CODES + NUM_LENGTH_CODES + idx as usize;
                    writer.write_bits(
                        codes.literal_codes[code].code as u64,
                        codes.literal_codes[code].length,
                    );
                }

                if let Some(ref mut cache) = color_cache {
                    cache.insert(enc_argb[argb_idx]);
                }
                x += 1;
                if x >= enc_width {
                    x = 0;
                    y += 1;
                }
                argb_idx += 1;
            }
            PixOrCopy::Copy { len, dist } => {
                let (len_prefix, len_extra) = length_to_code(len);
                let len_code = NUM_LITERAL_CODES + len_prefix as usize;
                if !codes.literal_trivial {
                    writer.write_bits(
                        codes.literal_codes[len_code].code as u64,
                        codes.literal_codes[len_code].length,
                    );
                }

                let len_extra_bits = length_code_extra_bits(len_prefix);
                if len_extra_bits > 0 {
                    writer.write_bits(len_extra as u64, len_extra_bits);
                }

                let (dist_prefix, dist_extra) = distance_code_to_prefix(dist);
                if !codes.dist_trivial {
                    writer.write_bits(
                        codes.dist_codes[dist_prefix as usize].code as u64,
                        codes.dist_codes[dist_prefix as usize].length,
                    );
                }

                let dist_extra_bits = distance_code_extra_bits(dist_prefix);
                if dist_extra_bits > 0 {
                    writer.write_bits(dist_extra as u64, dist_extra_bits);
                }

                if let Some(ref mut cache) = color_cache {
                    cache.insert_slice(&enc_argb[argb_idx..argb_idx + len as usize]);
                }
                x += len as usize;
                while x >= enc_width {
                    x -= enc_width;
                    y += 1;
                }
                argb_idx += len as usize;
            }
        }
    }

    Ok(writer.finish())
}

/// Pixels between `stop` polls in the token emit loop and other O(pixels)
/// encode passes driven from this file.
const EMIT_STOP_CHECK_PIXELS: usize = 1 << 15;

/// Maximum number of histogram tiles (matching libwebp's MAX_HUFF_IMAGE_SIZE).
const MAX_HUFF_IMAGE_SIZE: usize = 2600;
/// Min/max Huffman bits range (VP8L spec: 3 bits, range [2, 9]).
pub(super) const MIN_HUFFMAN_BITS: u8 = 2;
pub(super) const MAX_HUFFMAN_BITS: u8 = 9; // 2 + (1 << 3) - 1
/// Transform bits range (VP8L spec).
const MIN_TRANSFORM_BITS: u8 = 2;
pub(super) const MAX_TRANSFORM_BITS: u8 = 9; // MIN_TRANSFORM_BITS + (1 << NUM_TRANSFORM_BITS) - 1
/// Maximum predictor/cross-color sub-image size.
const MAX_PREDICTOR_IMAGE_SIZE: usize = 1 << 14; // 16384

/// Clamp bits to keep sub-image size within limits (matching libwebp's ClampBits).
fn clamp_bits(
    width: usize,
    height: usize,
    bits: u8,
    min_bits: u8,
    max_bits: u8,
    image_size_max: usize,
) -> u8 {
    let mut bits = bits.clamp(min_bits, max_bits);
    let mut image_size =
        subsample_size(width as u32, bits) as usize * subsample_size(height as u32, bits) as usize;
    while bits < max_bits && image_size > image_size_max {
        bits += 1;
        image_size = subsample_size(width as u32, bits) as usize
            * subsample_size(height as u32, bits) as usize;
    }
    // Don't reduce below needed: if image_size == 1 at current bits,
    // try going smaller
    while bits > min_bits {
        let smaller_size = subsample_size(width as u32, bits - 1) as usize
            * subsample_size(height as u32, bits - 1) as usize;
        if smaller_size != 1 {
            break;
        }
        bits -= 1;
    }
    bits
}

/// Calculate optimal histogram bits based on method and image size.
/// Matches libwebp's GetHistoBits + ClampBits.
fn get_histo_bits(width: usize, height: usize, method: u8) -> u8 {
    get_histo_bits_palette(width, height, method, false)
}

/// Calculate histogram bits with palette awareness.
/// Matches libwebp's GetHistoBits: use_palette adds +2 to base bits.
fn get_histo_bits_palette(width: usize, height: usize, method: u8, use_palette: bool) -> u8 {
    let base = if use_palette { 9i32 } else { 7i32 };
    let histo_bits = base - method as i32;
    clamp_bits(
        width,
        height,
        histo_bits.clamp(MIN_HUFFMAN_BITS as i32, MAX_HUFFMAN_BITS as i32) as u8,
        MIN_HUFFMAN_BITS,
        MAX_HUFFMAN_BITS,
        MAX_HUFF_IMAGE_SIZE,
    )
}

/// Calculate optimal transform bits (predictor/cross-color) based on method.
/// Matches libwebp's GetTransformBits.
fn get_transform_bits(method: u8, histo_bits: u8) -> u8 {
    let max_transform_bits: u8 = if method < 4 {
        6
    } else if method > 4 {
        4
    } else {
        5
    };
    histo_bits.min(max_transform_bits)
}

/// Color-cache search ceiling (in bits) for a palette image, when
/// `Vp8lConfig::cache_bits` is `None`. A tuned operating point, pinned by
/// `palette_cache_bits_ceiling_is_pinned` (#77).
///
/// History: the auto-detect code meant to use libwebp's
/// `BitsLog2Floor(palette_size) + 1` (`EncodeStreamHook`), but computed the
/// log2 as `31 - leading_zeros()` on a `usize`. That is only a log2-floor on
/// 32-bit targets; on 64-bit `leading_zeros()` is 64-based, the subtraction
/// saturated to 0, and the ceiling was 1 bit for every palette — so the same
/// image encoded to different bytes on i686 and x86_64.
///
/// Measured 2026-08-27 before unifying (90 real palette PNGs from the
/// `codec-corpus` png-8 set, ≤ 2.5 MP, m0/m3/m4/m5/m6 = 450 cells, default
/// lossless config; `benchmarks/palette_cache_ceiling_2026-08-27.md`),
/// total bytes relative to this ceiling of 1:
///
/// | ceiling            | Δ bytes  | cells better / worse / tied |
/// |--------------------|----------|-----------------------------|
/// | 0 (no cache)       | +1.569 % | 25 / 266 / 159              |
/// | **1**              | —        | —                           |
/// | 2                  | +0.020 % | 97 / 125 / 228              |
/// | 3                  | +0.507 % | 57 / 168 / 225              |
/// | libwebp log2+1     | +1.056 % | 36 / 191 / 223              |
///
/// The libwebp ceiling loses at every method (m0, which takes the ceiling
/// verbatim, +1.43 % with zero wins; even m5/m6 with the full-encode
/// cache/no-cache arbiter +0.71 %): the cost-estimated cache search is not
/// monotone in its ceiling, so a wider search picks worse caches. The
/// 64-bit behaviour is therefore kept as the tuned default and made
/// explicit, which unifies all targets with zero byte change on 64-bit.
/// `StrictLibwebpParity` is unaffected (it sets bits via `Some(bits)`).
pub(super) const PALETTE_CACHE_BITS_CEILING: u8 = 1;

/// See [`PALETTE_CACHE_BITS_CEILING`]. Takes the palette size so the call
/// site documents what the ceiling is a function of; the tuned point is
/// currently flat in it.
#[inline]
pub(super) fn palette_cache_bits_ceiling(_palette_size: usize) -> u8 {
    PALETTE_CACHE_BITS_CEILING
}

/// Optimize the sampling of a sub-image (predictor or histogram).
///
/// Matches libwebp's VP8LOptimizeSampling: checks if the sub-image can be
/// represented at a coarser resolution (larger blocks) without losing
/// information. If so, subsamples the image and returns the new bits value.
///
/// For example, if every 2x2 group of tiles has the same predictor mode,
/// we can double the block size (bits + 1) and halve the sub-image.
pub(super) fn optimize_sampling(
    image: &mut [u32],
    full_width: usize,
    full_height: usize,
    bits: u8,
    max_bits: u8,
) -> u8 {
    let width = subsample_size(full_width as u32, bits) as usize;
    let height = subsample_size(full_height as u32, bits) as usize;
    let mut best_bits = bits;

    // Check rows first: can we merge adjacent row pairs?
    while best_bits < max_bits {
        let square_size = 1usize << (best_bits - bits);
        let new_square_size = 1usize << (best_bits + 1 - bits);
        let mut is_good = true;
        let mut y = 0;
        while y + square_size < height {
            // Check if row y and row y+square_size are identical
            let row1_start = y * width;
            let row2_start = (y + square_size) * width;
            if image[row1_start..row1_start + width] != image[row2_start..row2_start + width] {
                is_good = false;
                break;
            }
            y += new_square_size;
        }
        if is_good {
            best_bits += 1;
        } else {
            break;
        }
    }

    if best_bits == bits {
        return bits;
    }

    // Check columns: verify that within each row, values are constant within blocks.
    while best_bits > bits {
        let square_size = 1usize << (best_bits - bits);
        let mut is_good = true;
        'outer: for y in 0..height {
            let mut x = 0;
            while x < width {
                let end = (x + square_size).min(width);
                let val = image[y * width + x];
                for i in (x + 1)..end {
                    if image[y * width + i] != val {
                        is_good = false;
                        break 'outer;
                    }
                }
                x += square_size;
            }
        }
        if is_good {
            break;
        }
        best_bits -= 1;
    }

    if best_bits == bits {
        return bits;
    }

    // Subsample the image
    let square_size = 1usize << (best_bits - bits);
    let old_width = width;
    let new_width = subsample_size(full_width as u32, best_bits) as usize;
    let new_height = subsample_size(full_height as u32, best_bits) as usize;
    for y in 0..new_height {
        for x in 0..new_width {
            image[y * new_width + x] = image[square_size * (y * old_width + x)];
        }
    }

    best_bits
}

/// Pre-built Huffman codes for one histogram group (5 trees).
struct HuffmanGroupCodes {
    literal_lengths: Vec<u8>,
    literal_codes: Vec<HuffmanCode>,
    literal_trivial: bool,
    red_lengths: Vec<u8>,
    red_codes: Vec<HuffmanCode>,
    red_trivial: bool,
    blue_lengths: Vec<u8>,
    blue_codes: Vec<HuffmanCode>,
    blue_trivial: bool,
    alpha_lengths: Vec<u8>,
    alpha_codes: Vec<HuffmanCode>,
    alpha_trivial: bool,
    dist_lengths: Vec<u8>,
    dist_codes: Vec<HuffmanCode>,
    dist_trivial: bool,
}

/// Build Huffman codes for one histogram.
fn build_huffman_group(h: &super::histogram::Histogram) -> HuffmanGroupCodes {
    let literal_lengths = build_huffman_lengths(&h.literal, 15);
    let literal_codes = build_huffman_codes(&literal_lengths);
    let literal_trivial = literal_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let red_lengths = build_huffman_lengths(&h.red, 15);
    let red_codes = build_huffman_codes(&red_lengths);
    let red_trivial = red_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let blue_lengths = build_huffman_lengths(&h.blue, 15);
    let blue_codes = build_huffman_codes(&blue_lengths);
    let blue_trivial = blue_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let alpha_lengths = build_huffman_lengths(&h.alpha, 15);
    let alpha_codes = build_huffman_codes(&alpha_lengths);
    let alpha_trivial = alpha_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let dist_lengths = build_huffman_lengths(&h.distance, 15);
    let dist_codes = build_huffman_codes(&dist_lengths);
    let dist_trivial = dist_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    HuffmanGroupCodes {
        literal_lengths,
        literal_codes,
        literal_trivial,
        red_lengths,
        red_codes,
        red_trivial,
        blue_lengths,
        blue_codes,
        blue_trivial,
        alpha_lengths,
        alpha_codes,
        alpha_trivial,
        dist_lengths,
        dist_codes,
        dist_trivial,
    }
}

/// Check if the image can use a palette (≤256 unique colors).
/// Matches libwebp's GetColorPalette: returns true if unique color count ≤ MAX_PALETTE_SIZE.
fn can_use_palette(argb: &[u32]) -> bool {
    // Use hash-based approach matching libwebp's GetColorPalette for speed
    const HASH_SIZE: usize = 256 * 4; // COLOR_HASH_SIZE
    const HASH_SHIFT: u32 = 22; // 32 - log2(HASH_SIZE)

    let mut in_use = [false; HASH_SIZE];
    let mut colors = [0u32; HASH_SIZE];
    let mut num_colors = 0;
    let mut last_pix = !argb.first().copied().unwrap_or(0);

    for &pix in argb {
        if pix == last_pix {
            continue;
        }
        last_pix = pix;
        // Hash matching libwebp's VP8LHashPix
        let mut key = ((pix.wrapping_mul(0x1e35a7bd)) >> HASH_SHIFT) as usize;
        loop {
            if !in_use[key] {
                colors[key] = pix;
                in_use[key] = true;
                num_colors += 1;
                if num_colors > 256 {
                    return false;
                }
                break;
            } else if colors[key] == pix {
                break;
            } else {
                key = (key + 1) & (HASH_SIZE - 1);
            }
        }
    }

    true
}

/// #38 BITDBG: label the nested image for the ZBIT TREE dumps. No-op unless
/// mode_debug. 0=main 1=palette 2=entropy 3=predictor 4=crosscolor.
#[inline]
fn zbit_img(_idx: usize) {
    #[cfg(feature = "mode_debug")]
    crate::encoder::vp8l::huffman::ZBIT_IMG.store(_idx, core::sync::atomic::Ordering::Relaxed);
}

/// Encode a sub-image (predictor modes, cross-color data, histogram image,
/// palette) using full LZ77 + Huffman but no meta-Huffman or transforms.
/// Matches libwebp's EncodeImageNoHuffman.
fn encode_image_no_huffman(
    writer: &mut BitWriter,
    argb: &[u32],
    width: usize,
    height: usize,
    quality: u8,
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    use super::backward_refs::{
        apply_2d_locality, backward_references_lz77, backward_references_rle,
    };
    use super::entropy::estimate_histogram_bits_with_parity;
    use super::hash_chain::HashChain;
    use super::histogram::Histogram;

    let size = argb.len();
    if size == 0 {
        // Write no-cache flag and trivial trees
        writer.write_bit(false); // no color cache
        for _ in 0..5 {
            write_single_entry_tree(writer, 0);
        }
        return Ok(());
    }

    // No color cache for sub-images (matching libwebp: cache_bits=0)
    let cache_bits: u8 = 0;

    // Build hash chain for the sub-image
    let hash_chain = HashChain::new(argb, quality, width, false, parity, &stop)?;

    // Try LZ77 Standard and RLE, pick best by entropy
    let refs_lz77 = backward_references_lz77(argb, width, height, cache_bits, &hash_chain, &stop)?;
    let refs_rle = backward_references_rle(argb, width, height, cache_bits, &stop)?;

    let histo_lz77 = Histogram::from_refs_with_plane_codes(&refs_lz77, cache_bits, width, &stop)?;
    let histo_rle = Histogram::from_refs_with_plane_codes(&refs_rle, cache_bits, width, &stop)?;

    let cost_lz77 = estimate_histogram_bits_with_parity(&histo_lz77, parity);
    let cost_rle = estimate_histogram_bits_with_parity(&histo_rle, parity);

    let mut best_refs = if cost_rle < cost_lz77 {
        refs_rle
    } else {
        refs_lz77
    };

    // Apply 2D locality transform
    apply_2d_locality(&mut best_refs, width, &stop)?;

    // Build single histogram from refs
    let histo = Histogram::from_refs(&best_refs, cache_bits, &stop)?;

    // Build Huffman codes for each channel
    let lit_lengths = build_huffman_lengths(&histo.literal, 15);
    let lit_codes = build_huffman_codes(&lit_lengths);
    let lit_trivial = lit_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let red_lengths = build_huffman_lengths(&histo.red, 15);
    let red_codes = build_huffman_codes(&red_lengths);
    let red_trivial = red_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let blue_lengths = build_huffman_lengths(&histo.blue, 15);
    let blue_codes = build_huffman_codes(&blue_lengths);
    let blue_trivial = blue_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let alpha_lengths = build_huffman_lengths(&histo.alpha, 15);
    let alpha_codes = build_huffman_codes(&alpha_lengths);
    let alpha_trivial = alpha_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    let dist_lengths = build_huffman_lengths(&histo.distance, 15);
    let dist_codes = build_huffman_codes(&dist_lengths);
    let dist_trivial = dist_lengths.iter().filter(|&&l| l > 0).count() <= 1;

    // Write no color cache flag
    writer.write_bit(false);

    // Write 5 Huffman trees
    write_huffman_tree(writer, &lit_lengths);
    write_huffman_tree(writer, &red_lengths);
    write_huffman_tree(writer, &blue_lengths);
    write_huffman_tree(writer, &alpha_lengths);
    write_huffman_tree(writer, &dist_lengths);

    // Write image data with LZ77 tokens
    for token in best_refs.iter() {
        match *token {
            PixOrCopy::Literal(argb_val) => {
                let g = argb_green(argb_val) as usize;
                let r = argb_red(argb_val) as usize;
                let b = argb_blue(argb_val) as usize;
                let a = argb_alpha(argb_val) as usize;

                if !lit_trivial {
                    writer.write_bits(lit_codes[g].code as u64, lit_codes[g].length);
                }
                if !red_trivial {
                    writer.write_bits(red_codes[r].code as u64, red_codes[r].length);
                }
                if !blue_trivial {
                    writer.write_bits(blue_codes[b].code as u64, blue_codes[b].length);
                }
                if !alpha_trivial {
                    writer.write_bits(alpha_codes[a].code as u64, alpha_codes[a].length);
                }
            }
            PixOrCopy::CacheIdx(_) => {
                // No color cache for sub-images, shouldn't happen
            }
            PixOrCopy::Copy { len, dist } => {
                // Write length code
                let (len_code, len_extra_bits) = super::histogram::length_to_code(len);
                let len_extra_bits_count = super::histogram::length_code_extra_bits(len_code);
                if !lit_trivial {
                    let lit_idx = NUM_LITERAL_CODES + len_code as usize;
                    writer.write_bits(lit_codes[lit_idx].code as u64, lit_codes[lit_idx].length);
                }
                if len_extra_bits_count > 0 {
                    writer.write_bits(len_extra_bits as u64, len_extra_bits_count);
                }

                // Write distance code
                let (dist_code, dist_extra_bits) = super::histogram::distance_code_to_prefix(dist);
                let dist_extra_bits_count = super::histogram::distance_code_extra_bits(dist_code);
                if !dist_trivial {
                    writer.write_bits(
                        dist_codes[dist_code as usize].code as u64,
                        dist_codes[dist_code as usize].length,
                    );
                }
                if dist_extra_bits_count > 0 {
                    writer.write_bits(dist_extra_bits as u64, dist_extra_bits_count);
                }
            }
        }
    }

    Ok(())
}

/// Write predictor sub-image (variable modes per block).
///
/// The sub-image encodes one pixel per block with the predictor mode in the
/// green channel (0-13). Other channels are zero. Uses Huffman coding for
/// the green channel and trivial single-entry trees for other channels.
fn write_predictor_image(
    writer: &mut BitWriter,
    predictor_data: &[u32],
    width: usize,
    height: usize,
    quality: u8,
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    zbit_img(3);
    encode_image_no_huffman(
        writer,
        predictor_data,
        width,
        height,
        quality,
        parity,
        &stop,
    )?;
    zbit_img(0);
    Ok(())
}

/// Write cross-color sub-image (multiplier data).
fn write_cross_color_image(
    writer: &mut BitWriter,
    cross_color_data: &[u32],
    width: usize,
    height: usize,
    quality: u8,
    parity: bool,
    stop: &dyn enough::Stop,
) -> Result<(), enough::StopReason> {
    // may_stop collapses Unstoppable: checks below are a None-test.
    let stop = stop.may_stop().then_some(stop);
    zbit_img(4);
    encode_image_no_huffman(
        writer,
        cross_color_data,
        width,
        height,
        quality,
        parity,
        &stop,
    )?;
    zbit_img(0);
    Ok(())
}

/// Subtract two pixels component-wise (wrapping).
#[inline]
fn sub_pixels(a: u32, b: u32) -> u32 {
    let aa = argb_alpha(a).wrapping_sub(argb_alpha(b));
    let ar = argb_red(a).wrapping_sub(argb_red(b));
    let ag = argb_green(a).wrapping_sub(argb_green(b));
    let ab = argb_blue(a).wrapping_sub(argb_blue(b));
    make_argb(aa, ar, ag, ab)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encode_simple() {
        // 4x4 red image
        let pixels: Vec<u8> = [255, 0, 0].repeat(16);
        let config = Vp8lConfig::default();

        let result = encode_vp8l(&pixels, 4, 4, false, &config, &enough::Unstoppable);
        assert!(result.is_ok());

        let data = result.unwrap();
        // Check VP8L signature
        assert_eq!(data[0], 0x2f);
    }

    /// Wrap a raw VP8L stream in a minimal RIFF container and decode it with
    /// the crate's own decoder, so encode unit tests assert PIXELS, not just
    /// "returned Ok" (a valid-but-wrong stream passes an is_ok check — the
    /// #72 failure shape).
    fn decode_stream(stream: &[u8]) -> (alloc::vec::Vec<u8>, crate::PixelLayout) {
        let mut file = alloc::vec::Vec::new();
        file.extend_from_slice(b"RIFF");
        let chunk = stream.len() as u32;
        let padded = chunk + (chunk & 1);
        file.extend_from_slice(&(4 + 8 + padded).to_le_bytes());
        file.extend_from_slice(b"WEBP");
        file.extend_from_slice(b"VP8L");
        file.extend_from_slice(&chunk.to_le_bytes());
        file.extend_from_slice(stream);
        if chunk & 1 == 1 {
            file.push(0);
        }
        let config = crate::DecodeConfig::default();
        let (px, _, _, layout) = crate::DecodeRequest::new(&config, &file)
            .decode()
            .expect("encoded VP8L stream must decode");
        (px, layout)
    }

    #[test]
    fn test_encode_with_alpha() {
        // 4x4 semi-transparent red
        let pixels: Vec<u8> = [255, 0, 0, 128].repeat(16);
        let config = Vp8lConfig::default();

        let data = encode_vp8l(&pixels, 4, 4, true, &config, &enough::Unstoppable).unwrap();
        let (decoded, layout) = decode_stream(&data);
        assert_eq!(layout, crate::PixelLayout::Rgba8);
        assert_eq!(decoded, pixels, "lossless RGBA roundtrip must be exact");
    }

    #[test]
    fn test_encode_gradient() {
        // 16x16 gradient
        let mut pixels = Vec::with_capacity(16 * 16 * 3);
        for y in 0..16 {
            for x in 0..16 {
                pixels.push((x * 16) as u8);
                pixels.push((y * 16) as u8);
                pixels.push(128);
            }
        }

        let config = Vp8lConfig::default();
        let data = encode_vp8l(&pixels, 16, 16, false, &config, &enough::Unstoppable).unwrap();
        let (decoded, layout) = decode_stream(&data);
        match layout {
            crate::PixelLayout::Rgb8 => {
                assert_eq!(decoded, pixels, "lossless RGB roundtrip must be exact");
            }
            crate::PixelLayout::Rgba8 => {
                let rgb: Vec<u8> = decoded
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                assert!(
                    decoded.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
                    "opaque input must decode opaque"
                );
                assert_eq!(rgb, pixels, "lossless RGB roundtrip must be exact");
            }
            other => panic!("unexpected layout {other:?}"),
        }
    }

    #[test]
    fn test_sub_pixels() {
        let a = make_argb(100, 50, 200, 10);
        let b = make_argb(50, 100, 100, 5);
        let diff = sub_pixels(a, b);

        assert_eq!(argb_alpha(diff), 50); // 100 - 50
        assert_eq!(argb_red(diff), 206); // 50 - 100 = -50 = 206 (wrapping)
        assert_eq!(argb_green(diff), 100); // 200 - 100
        assert_eq!(argb_blue(diff), 5); // 10 - 5
    }

    #[test]
    fn test_generate_configs_single() {
        // m4, q75: single config
        let analysis = AnalyzeResult {
            mode: EntropyMode::SpatialSubGreen,
            red_and_blue_always_zero: false,
            red_and_blue_transformed_always_zero: false,
        };
        let configs = generate_crunch_configs(&analysis, false, 4, 75);
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].mode, CrunchMode::SpatialSubGreen);
    }

    #[test]
    fn test_generate_configs_m5_palette() {
        // m5, q75, palette available: best guess + variant
        let analysis = AnalyzeResult {
            mode: EntropyMode::Palette,
            red_and_blue_always_zero: true,
            red_and_blue_transformed_always_zero: true,
        };
        let configs = generate_crunch_configs(&analysis, true, 5, 75);
        assert_eq!(configs.len(), 2);
        assert_eq!(configs[0].mode, CrunchMode::Palette);
        assert_eq!(configs[1].mode, CrunchMode::PaletteAndSpatial);
    }

    #[test]
    fn test_generate_configs_m5_no_palette() {
        // m5, q75, no palette: single config
        let analysis = AnalyzeResult {
            mode: EntropyMode::Spatial,
            red_and_blue_always_zero: false,
            red_and_blue_transformed_always_zero: false,
        };
        let configs = generate_crunch_configs(&analysis, false, 5, 75);
        assert_eq!(configs.len(), 1);
    }

    #[test]
    fn test_generate_configs_m6_q100_brute() {
        // m6, q100, palette available: 4 non-palette + 2*2 palette = 8
        let analysis = AnalyzeResult {
            mode: EntropyMode::Direct,
            red_and_blue_always_zero: false,
            red_and_blue_transformed_always_zero: false,
        };
        let configs = generate_crunch_configs(&analysis, true, 6, 100);
        assert_eq!(configs.len(), 8);
    }

    #[test]
    fn test_generate_configs_m6_q100_no_palette() {
        // m6, q100, no palette: 4 non-palette modes
        let analysis = AnalyzeResult {
            mode: EntropyMode::Direct,
            red_and_blue_always_zero: false,
            red_and_blue_transformed_always_zero: false,
        };
        let configs = generate_crunch_configs(&analysis, false, 6, 100);
        assert_eq!(configs.len(), 4);
    }

    #[test]
    fn test_multi_config_palette_image() {
        // 8x8 image with 4 colors: should trigger palette mode.
        // Test that multi-config mode (m5 q75) produces valid output.
        let colors: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];
        let mut pixels = Vec::with_capacity(8 * 8 * 3);
        for i in 0..64 {
            let c = colors[i % 4];
            pixels.extend_from_slice(&c);
        }

        let mut config = Vp8lConfig::default();
        config.quality.method = 5;
        config.quality.quality = 75;
        let result = encode_vp8l(&pixels, 8, 8, false, &config, &enough::Unstoppable);
        assert!(result.is_ok());
        assert_eq!(result.unwrap()[0], 0x2f); // VP8L signature
    }

    #[test]
    fn test_brute_force_all_modes() {
        // 16x16 image with few colors: m6 q100 brute-force
        let colors: [[u8; 3]; 4] = [[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]];
        let mut pixels = Vec::with_capacity(16 * 16 * 3);
        for i in 0..256 {
            let c = colors[i % 4];
            pixels.extend_from_slice(&c);
        }

        let mut config = Vp8lConfig::default();
        config.quality.method = 6;
        config.quality.quality = 100;
        let result = encode_vp8l(&pixels, 16, 16, false, &config, &enough::Unstoppable);
        assert!(result.is_ok());
        assert_eq!(result.unwrap()[0], 0x2f); // VP8L signature
    }

    #[test]
    fn test_palette_and_spatial_forced() {
        // Force PaletteAndSpatial mode directly and verify output is valid VP8L.
        let colors: [[u8; 3]; 8] = [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
            [100, 110, 120],
            [130, 140, 150],
            [160, 170, 180],
            [190, 200, 210],
            [220, 230, 240],
        ];
        let w = 16usize;
        let h = 16usize;
        let mut pixels = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            let c = colors[i % 8];
            pixels.extend_from_slice(&c);
        }

        // Convert to ARGB
        let mut argb: Vec<u32> = pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| make_argb(255, p[0], p[1], p[2]))
            .collect();

        let config = Vp8lConfig::default();
        let crunch = CrunchConfig {
            mode: CrunchMode::PaletteAndSpatial,
            palette_sorting: PaletteSorting::MinimizeDelta,
        };

        let result = encode_argb_single_config(
            &mut argb,
            w,
            h,
            false,
            &config,
            &crunch,
            false,
            None,
            &enough::Unstoppable,
            &NoProgress,
        );
        assert!(result.is_ok(), "PaletteAndSpatial encoding failed");
        let data = result.unwrap();
        assert_eq!(data[0], 0x2f); // VP8L signature
        assert!(data.len() > 10); // Non-trivial output
    }

    #[test]
    fn test_palette_sorting_lexicographic() {
        // Test lexicographic sorting produces different (but valid) output
        let colors: [[u8; 3]; 4] = [[10, 20, 30], [40, 50, 60], [70, 80, 90], [100, 110, 120]];
        let w = 8usize;
        let h = 8usize;
        let mut pixels = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            let c = colors[i % 4];
            pixels.extend_from_slice(&c);
        }

        let mut argb: Vec<u32> = pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| make_argb(255, p[0], p[1], p[2]))
            .collect();

        let config = Vp8lConfig::default();

        // MinimizeDelta sorting
        let mut argb_md = argb.clone();
        let crunch_md = CrunchConfig {
            mode: CrunchMode::Palette,
            palette_sorting: PaletteSorting::MinimizeDelta,
        };
        let result_md = encode_argb_single_config(
            &mut argb_md,
            w,
            h,
            false,
            &config,
            &crunch_md,
            false,
            None,
            &enough::Unstoppable,
            &NoProgress,
        )
        .unwrap();

        // Lexicographic sorting
        let crunch_lex = CrunchConfig {
            mode: CrunchMode::Palette,
            palette_sorting: PaletteSorting::Lexicographic,
        };
        let result_lex = encode_argb_single_config(
            &mut argb,
            w,
            h,
            false,
            &config,
            &crunch_lex,
            false,
            None,
            &enough::Unstoppable,
            &NoProgress,
        )
        .unwrap();

        // Both should be valid VP8L
        assert_eq!(result_md[0], 0x2f);
        assert_eq!(result_lex[0], 0x2f);
    }

    #[test]
    fn test_single_color_fast_path() {
        let w = 37usize;
        let h = 29usize;
        // (r, g, b, a, expected_vp8l_payload_bytes)
        // libwebp 5c32b3455 sizes include 20-byte RIFF/VP8L container; raw VP8L
        // stream is 20 bytes smaller (8..12 bytes).
        let cases = [
            ([0u8, 0, 0, 0], 8usize),
            ([1, 1, 1, 255], 10),
            ([128, 128, 128, 255], 10),
            ([0x12, 0x34, 0x56, 255], 12),
        ];
        for (rgba, max_stream_len) in cases {
            let mut pixels = Vec::with_capacity(w * h * 4);
            for _ in 0..(w * h) {
                pixels.extend_from_slice(&rgba);
            }
            for &(method, quality, near_lossless) in
                &[(0u8, 75u8, 100u8), (6, 100, 100), (4, 75, 60)]
            {
                let mut config = Vp8lConfig::default();
                config.quality.method = method;
                config.quality.quality = quality;
                config.near_lossless = near_lossless;
                config.exact = true;
                let stream = encode_vp8l(
                    &pixels,
                    w as u32,
                    h as u32,
                    true,
                    &config,
                    &enough::Unstoppable,
                )
                .unwrap();
                assert!(
                    stream.len() <= max_stream_len,
                    "rgba={rgba:?} m={method}: got {} bytes, expected <= {max_stream_len}",
                    stream.len()
                );
                let (decoded, layout) = decode_stream(&stream);
                let bpp = layout.bytes_per_pixel();
                assert_eq!(decoded.len(), w * h * bpp);
                for px in decoded.chunks_exact(bpp) {
                    assert_eq!(px[0], rgba[0]);
                    assert_eq!(px[1], rgba[1]);
                    assert_eq!(px[2], rgba[2]);
                    if bpp == 4 {
                        assert_eq!(px[3], rgba[3]);
                    }
                }
            }
        }
    }

    #[test]
    fn test_skip_subgreen_when_rb_zero() {
        let analysis = AnalyzeResult {
            mode: EntropyMode::Direct,
            red_and_blue_always_zero: true,
            red_and_blue_transformed_always_zero: true,
        };
        let configs = generate_crunch_configs(&analysis, false, 6, 100);
        assert_eq!(configs.len(), 2);
        assert!(
            configs
                .iter()
                .all(|c| !matches!(c.mode, CrunchMode::SubGreen | CrunchMode::SpatialSubGreen))
        );
    }
}

#[cfg(test)]
mod palette_cache_ceiling_tests {
    use super::*;

    /// The palette color-cache ceiling is a pinned tuned default (#77). It
    /// must be the same number on every target — the previous code derived
    /// it from `usize::leading_zeros()` and so differed between 32- and
    /// 64-bit builds — and it must stay at the measured optimum until a
    /// new corpus sweep moves it (see the const's doc table).
    #[test]
    fn palette_cache_bits_ceiling_is_pinned() {
        for palette_size in 1..=256usize {
            assert_eq!(
                palette_cache_bits_ceiling(palette_size),
                1,
                "palette_size {palette_size}: the tuned ceiling moved — re-measure before changing it"
            );
        }
        // Reference for what the platform-dependent code produced on
        // 32-bit targets (libwebp's BitsLog2Floor + 1), which measured
        // +1.06 % bytes on the png-8 corpus: it must NOT come back.
        let libwebp = |ps: usize| ((31 - (ps as u32).leading_zeros()) as u8 + 1).min(10);
        assert_eq!(libwebp(256), 9);
        assert_ne!(palette_cache_bits_ceiling(256), libwebp(256));
    }
}
