//! Content type classification for auto-preset selection.
//!
//! Analyzes the Y plane and alpha histogram to detect content type
//! (photo, drawing, text, icon) and select appropriate encoding parameters.
//!
//! ## SIMD Optimizations
//!
//! - `compute_edge_density`: SIMD horizontal abs_diff scan

#![allow(dead_code)]

use archmage::prelude::*;

#[cfg(target_arch = "aarch64")]
use archmage::intrinsics::aarch64 as simd_mem;
#[cfg(target_arch = "x86_64")]
use archmage::intrinsics::x86_64 as simd_mem;

/// Detected content type for auto-preset selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageContentType {
    /// Natural photograph or complex texture.
    Photo,
    /// Hand or line drawing, screenshot, UI.
    Drawing,
    /// Text-heavy content.
    Text,
    /// Small icon or sprite.
    Icon,
}

/// Diagnostic info from the classifier.
#[derive(Debug, Clone, Copy)]
pub struct ClassifierDiag {
    /// Detected content type.
    pub content_type: ImageContentType,
    /// Fraction of alpha histogram in low quarter (0-63).
    pub low_frac: f32,
    /// Fraction of alpha histogram in high quarter (192-255).
    pub high_frac: f32,
    /// Whether the alpha histogram is bimodal.
    pub is_bimodal: bool,
    /// Fraction of sampled pixels with sharp horizontal transitions.
    pub edge_density: f32,
    /// Fraction of sampled blocks with few distinct Y values.
    pub uniformity: f32,
}

/// Classify image content type from Y plane and alpha histogram.
///
/// This runs after `analyze_image()` and uses the alpha histogram (nearly free)
/// plus a lightweight scan of the Y plane to determine content type.
///
/// Heuristics:
/// 1. Small images (≤128x128) → Icon
/// 2. Bimodal alpha histogram + high edge density + uniform blocks → Text
/// 3. Bimodal alpha histogram + uniform blocks → Drawing (screenshots, UI)
/// 4. Otherwise → Photo
pub fn classify_image_type(
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    alpha_histogram: &[u32; 256],
) -> ImageContentType {
    classify_image_type_diag(y_src, width, height, y_stride, alpha_histogram).content_type
}

/// Classify with full diagnostic output.
pub fn classify_image_type_diag(
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    alpha_histogram: &[u32; 256],
) -> ClassifierDiag {
    // 1. Small images → Icon
    if width <= 128 && height <= 128 {
        return ClassifierDiag {
            content_type: ImageContentType::Icon,
            low_frac: 0.0,
            high_frac: 0.0,
            is_bimodal: false,
            edge_density: 0.0,
            uniformity: 0.0,
        };
    }

    // Compute alpha histogram shape
    let total: u32 = alpha_histogram.iter().sum();
    if total == 0 {
        return ClassifierDiag {
            content_type: ImageContentType::Photo,
            low_frac: 0.0,
            high_frac: 0.0,
            is_bimodal: false,
            edge_density: 0.0,
            uniformity: 0.0,
        };
    }

    // Check if histogram is bimodal: significant mass at both ends
    // Low alpha = flat/simple regions, high alpha = textured regions
    let low_quarter: u32 = alpha_histogram[..64].iter().sum();
    let high_quarter: u32 = alpha_histogram[192..].iter().sum();
    let low_frac = low_quarter as f32 / total as f32;
    let high_frac = high_quarter as f32 / total as f32;
    let is_bimodal = low_frac > 0.15 && high_frac > 0.15;

    // 2. Compute edge density from Y plane
    // Sample every 16th row, count sharp horizontal transitions
    let edge_density = compute_edge_density(y_src, width, height, y_stride);

    // 3. Compute color uniformity: count distinct Y values in sampled blocks
    let uniformity = compute_color_uniformity(y_src, width, height, y_stride);

    // Classification logic: uniformity-based approach.
    // High uniformity (many flat blocks) → Photo tuning (SNS=80, lighter filter)
    // Low uniformity (complex textures) → Default tuning (SNS=50, stronger filter)
    //
    // Empirically, Drawing/Text presets produce larger files than Default on all
    // tested corpora (CID22, gb82-sc screenshots). Photo preset benefits images
    // with large uniform regions (screenshots, graphics, and clean photos).
    let content_type = if uniformity >= 0.45 {
        ImageContentType::Photo
    } else {
        ImageContentType::Drawing // "complex content" — uses Default tuning values
    };

    ClassifierDiag {
        content_type,
        low_frac,
        high_frac,
        is_bimodal,
        edge_density,
        uniformity,
    }
}

/// Compute edge density by scanning the Y plane for sharp horizontal transitions.
/// Returns fraction of sampled pixels that are sharp edges (0.0 to 1.0).
fn compute_edge_density(y_src: &[u8], width: usize, height: usize, y_stride: usize) -> f32 {
    incant!(
        compute_edge_density_impl(y_src, width, height, y_stride),
        [v3, neon, wasm128, scalar]
    )
}

#[cfg(target_arch = "x86_64")]
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn compute_edge_density_impl_v3(
    token: X64V3Token,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    compute_edge_density_sse2(token, y_src, width, height, y_stride)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn compute_edge_density_impl_neon(
    token: NeonToken,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    compute_edge_density_neon(token, y_src, width, height, y_stride)
}

#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn compute_edge_density_impl_wasm128(
    _token: Wasm128Token,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    compute_edge_density_scalar(y_src, width, height, y_stride)
}

#[inline(always)]
fn compute_edge_density_impl_scalar(
    _token: ScalarToken,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    compute_edge_density_scalar(y_src, width, height, y_stride)
}

/// Scalar implementation of edge density computation.
fn compute_edge_density_scalar(y_src: &[u8], width: usize, height: usize, y_stride: usize) -> f32 {
    if width < 2 || height < 16 {
        return 0.0;
    }

    let mut edge_count = 0u32;
    let mut sample_count = 0u32;
    let threshold = 32u8;

    let mut y = 0;
    while y < height {
        let row = &y_src[y * y_stride..][..width];
        for x in 1..width {
            let diff = row[x].abs_diff(row[x - 1]);
            if diff > threshold {
                edge_count += 1;
            }
            sample_count += 1;
        }
        y += 16;
    }

    if sample_count == 0 {
        return 0.0;
    }
    edge_count as f32 / sample_count as f32
}

// compute_edge_density_dispatch removed — replaced by incant! in compute_edge_density

/// SSE2 edge density: Process 16 pixels at a time.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn compute_edge_density_sse2(
    _token: X64V3Token,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    if width < 2 || height < 16 {
        return 0.0;
    }

    let mut edge_count = 0u32;
    let mut sample_count = 0u32;
    let threshold_vec = _mm_set1_epi8(32i8);

    let mut y = 0;
    while y < height {
        let row = &y_src[y * y_stride..];

        // Process 16 pixels at a time (comparing pixels x and x-1)
        let mut x = 1usize;
        while x + 15 < width {
            // Load pixels at positions [x, x+1, ..., x+15] and [x-1, x, ..., x+14]
            let curr_arr = <&[u8; 16]>::try_from(&row[x..x + 16]).unwrap();
            let prev_arr = <&[u8; 16]>::try_from(&row[x - 1..x + 15]).unwrap();
            let curr = simd_mem::_mm_loadu_si128(curr_arr);
            let prev = simd_mem::_mm_loadu_si128(prev_arr);

            // Compute |curr - prev| using saturating sub both ways
            let diff1 = _mm_subs_epu8(curr, prev);
            let diff2 = _mm_subs_epu8(prev, curr);
            let abs_diff = _mm_or_si128(diff1, diff2);

            // Compare: abs_diff > threshold
            // Subtract (threshold+1) and check for non-zero (if >= 33, result is non-zero)
            let above_thresh = _mm_subs_epu8(abs_diff, threshold_vec);
            // Convert to 0xFF where above threshold
            let zero = _mm_setzero_si128();
            let mask = _mm_cmpeq_epi8(above_thresh, zero);
            // Invert: we want 0xFF where above threshold (mask is 0xFF where NOT above)
            let edges = _mm_andnot_si128(mask, _mm_set1_epi8(-1i8));

            // Count set bytes (each edge pixel has 0xFF)
            let mask_bits = _mm_movemask_epi8(edges) as u32;
            edge_count += mask_bits.count_ones();
            sample_count += 16;

            x += 16;
        }

        // Handle remaining pixels with scalar
        while x < width {
            let diff = row[x].abs_diff(row[x - 1]);
            if diff > 32 {
                edge_count += 1;
            }
            sample_count += 1;
            x += 1;
        }

        y += 16;
    }

    if sample_count == 0 {
        return 0.0;
    }
    edge_count as f32 / sample_count as f32
}

// =============================================================================
// NEON (aarch64) edge density
// =============================================================================

// compute_edge_density_neon_dispatch removed — replaced by incant! in compute_edge_density

/// NEON edge density: Process 16 pixels at a time.
#[cfg(target_arch = "aarch64")]
#[arcane]
fn compute_edge_density_neon(
    _token: NeonToken,
    y_src: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
) -> f32 {
    if width < 2 || height < 16 {
        return 0.0;
    }

    let mut edge_count = 0u32;
    let mut sample_count = 0u32;
    let threshold_vec = vdupq_n_u8(32);

    let mut y = 0;
    while y < height {
        let row = &y_src[y * y_stride..];

        // Process 16 pixels at a time (comparing pixels x and x-1)
        let mut x = 1usize;
        while x + 15 < width {
            // Load pixels at positions [x, x+15] and [x-1, x+14]
            let curr = simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&row[x..x + 16]).unwrap());
            let prev = simd_mem::vld1q_u8(<&[u8; 16]>::try_from(&row[x - 1..x + 15]).unwrap());

            // Compute |curr - prev| using absolute difference
            let abs_diff = vabdq_u8(curr, prev);

            // Compare: abs_diff > threshold
            // vcgtq_u8 returns 0xFF for lanes where abs_diff > threshold
            let above_thresh = vcgtq_u8(abs_diff, threshold_vec);

            // Count set bytes: each edge pixel has 0xFF, AND with 1 gives 0 or 1
            // Use horizontal add after masking with 1
            let ones = vandq_u8(above_thresh, vdupq_n_u8(1));

            // Sum all the 1s: vaddlvq_u8 sums all u8 lanes into a u16
            edge_count += vaddlvq_u8(ones) as u32;
            sample_count += 16;

            x += 16;
        }

        // Handle remaining pixels with scalar
        while x < width {
            let diff = row[x].abs_diff(row[x - 1]);
            if diff > 32 {
                edge_count += 1;
            }
            sample_count += 1;
            x += 1;
        }

        y += 16;
    }

    if sample_count == 0 {
        return 0.0;
    }
    edge_count as f32 / sample_count as f32
}

/// Compute color uniformity by sampling 16x16 blocks and measuring Y value spread.
/// Returns fraction of blocks that are "uniform" (low Y variance), 0.0 to 1.0.
fn compute_color_uniformity(y_src: &[u8], width: usize, height: usize, y_stride: usize) -> f32 {
    let mb_w = width / 16;
    let mb_h = height / 16;
    if mb_w == 0 || mb_h == 0 {
        return 0.0;
    }

    let mut uniform_count = 0u32;
    let mut total_blocks = 0u32;

    // Sample every 4th macroblock in both dimensions
    let mut mby = 0;
    while mby < mb_h {
        let mut mbx = 0;
        while mbx < mb_w {
            // Count distinct Y values in this 16x16 block
            let mut seen = [false; 256];
            let mut distinct = 0u32;
            for dy in 0..16 {
                let row_y = mby * 16 + dy;
                if row_y >= height {
                    break;
                }
                let row = &y_src[row_y * y_stride..];
                for dx in 0..16 {
                    let col_x = mbx * 16 + dx;
                    if col_x >= width {
                        break;
                    }
                    let val = row[col_x] as usize;
                    if !seen[val] {
                        seen[val] = true;
                        distinct += 1;
                    }
                }
            }

            // A block with few distinct values is "uniform"
            // Screenshots/drawings typically have <32 distinct values per block
            if distinct <= 32 {
                uniform_count += 1;
            }
            total_blocks += 1;

            mbx += 4;
        }
        mby += 4;
    }

    if total_blocks == 0 {
        return 0.0;
    }
    uniform_count as f32 / total_blocks as f32
}

/// The bare feature names this classifier reads, in no particular order.
///
/// Named rather than version-pinned on purpose: the decision below is a set of
/// hand-tuned thresholds, and a re-definition of, say, `edge_slope_stdev` moves
/// the numbers a little but does not invalidate the rule — so
/// [`Select::Names`](zenanalyze_api::Select::Names) is the right selector, and it
/// is what lets this file name features **without naming a `zenanalyze`
/// version**. (A compiled model would need
/// [`Select::Features`](zenanalyze_api::Select::Features) instead, so a code
/// drift misses rather than silently feeding it drifted inputs.)
#[cfg(feature = "analyzer")]
pub const CLASSIFIER_FEATURES: [&str; 10] = [
    "flat_color_block_ratio",
    "distinct_color_bins",
    "variance",
    "edge_density",
    "uniformity",
    "high_freq_energy_ratio",
    "palette_fits_in_256",
    "palette_log2_size",
    "skin_tone_fraction",
    "edge_slope_stdev",
];

/// This classifier's ask, for an orchestrator unionizing several codecs'
/// requests before running one shared analysis pass.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn classifier_request() -> zenanalyze_api::Request<'static> {
    zenanalyze_api::Request::new(zenanalyze_api::Select::Names(&CLASSIFIER_FEATURES))
}

/// Read the classifier's signals out of anything that can look a feature up by
/// bare name. Absent features keep their [`Default`] value, which is what the
/// pre-contract code did for the four likelihoods culled from zenanalyze.
#[cfg(feature = "analyzer")]
fn diag_from_lookup(get: impl Fn(&str) -> Option<zenanalyze_api::Value>) -> ZenanalyzeDiag {
    use zenanalyze_api::Value;
    let f32_of = |name: &str| get(name).map_or(0.0, Value::to_f32);
    let u32_of = |name: &str| match get(name) {
        Some(Value::U32(x)) => x,
        Some(v) => v.to_f32() as u32,
        None => 0,
    };
    ZenanalyzeDiag {
        // Culled from zenanalyze's post-cull schema (ids 27/28/29/45 stay
        // reserved); zero here, as before, so the thresholds that read them are
        // inert rather than wrong.
        screen_content: 0.0,
        text_likelihood: 0.0,
        natural_likelihood: 0.0,
        line_art_score: 0.0,
        flat_color_block_ratio: f32_of("flat_color_block_ratio"),
        distinct_color_bins: u32_of("distinct_color_bins"),
        variance: f32_of("variance"),
        edge_density: f32_of("edge_density"),
        uniformity: f32_of("uniformity"),
        high_freq_energy_ratio: f32_of("high_freq_energy_ratio"),
        palette_fits_in_256: matches!(get("palette_fits_in_256"), Some(Value::Bool(true))),
        // `ZenanalyzeDiag.indexed_palette_width` keeps the legacy field name for
        // dev tooling that reads its printouts; the value comes from the
        // wider-codomain `palette_log2_size` (codomain `{1..15, 24}`), which
        // replaced `indexed_palette_width` upstream.
        indexed_palette_width: u32_of("palette_log2_size"),
        skin_tone_fraction: f32_of("skin_tone_fraction"),
        edge_slope_stdev: f32_of("edge_slope_stdev"),
    }
}

/// Read the classifier's signals out of a borrowed [`Offer`](zenanalyze_api::Offer)
/// — the shared-pass path: an orchestrator runs ONE analysis for every codec and
/// lends the result here, so this classification costs no extra pixels.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn diag_from_offer(offer: &zenanalyze_api::Offer<'_>) -> ZenanalyzeDiag {
    diag_from_lookup(|name| offer.get(name).map(zenanalyze_api::FeatureResult::value))
}

/// [`diag_from_offer`] for the owned twin (a deserialized offer — a parquet row,
/// a stored stamp).
#[cfg(feature = "analyzer")]
#[must_use]
pub fn diag_from_owned_offer(offer: &zenanalyze_api::OwnedOffer) -> ZenanalyzeDiag {
    diag_from_lookup(|name| {
        offer
            .get(name)
            .map(zenanalyze_api::OwnedFeatureResult::value)
    })
}

/// Classify content type from a shared [`Offer`](zenanalyze_api::Offer).
///
/// `width`/`height` ≤ 128 routes to `Icon` (preserving the small-image
/// carve-out) without consulting the offer. Larger images are routed by
/// [`decide_bucket_from_diag`] over the live `zenanalyze` signals in
/// [`CLASSIFIER_FEATURES`]. Callers should request all [`CLASSIFIER_FEATURES`];
/// a partial offer that omits `skin_tone_fraction` skips the photo rescue.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn classify_image_type_from_offer(
    offer: &zenanalyze_api::Offer<'_>,
    width: u32,
    height: u32,
) -> (ImageContentType, ZenanalyzeDiag) {
    if width <= 128 && height <= 128 {
        return (ImageContentType::Icon, ZenanalyzeDiag::default());
    }
    let diag = diag_from_offer(offer);
    (decide_bucket_from_diag(&diag), diag)
}

/// [`classify_image_type_from_offer`] for the owned twin — a deserialized offer,
/// or one this crate just produced for itself.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn classify_image_type_from_owned_offer(
    offer: &zenanalyze_api::OwnedOffer,
    width: u32,
    height: u32,
) -> (ImageContentType, ZenanalyzeDiag) {
    if width <= 128 && height <= 128 {
        return (ImageContentType::Icon, ZenanalyzeDiag::default());
    }
    let diag = diag_from_owned_offer(offer);
    (decide_bucket_from_diag(&diag), diag)
}

/// Classify image content type, running one analysis pass over the RGB8 source.
///
/// One pass extracts the palette / flat-colour / edge signals that distinguish
/// "screenshot or UI graphic" from "natural photograph", so the same thresholds
/// drive zenwebp / zenjpeg / zenavif preset selection from a single shared signal
/// source.
///
/// **Prefer [`classify_image_type_from_offer`] when an orchestrator already ran a
/// pass** — this entry point runs its own, and the host already paid for that one.
/// The contract's flow is push: take the offer you were handed, ask whether it is
/// enough, and only scan yourself when it is not.
///
/// The `zenanalyze` version is this crate's own — a caller that needs a *different*
/// analyzer version runs its own pass and hands the result to
/// [`classify_image_type_from_offer`], which names no `zenanalyze` type.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn classify_image_type_rgb8(rgb: &[u8], width: u32, height: u32) -> ImageContentType {
    classify_image_type_rgb8_diag(rgb, width, height).0
}

/// Diagnostic variant of [`classify_image_type_rgb8`] returning the raw signals
/// alongside the bucket decision. Used by the classifier-comparison harness in
/// `dev/`.
///
/// Falls back to `(Photo, default)` — never a panic — if the buffer is malformed
/// or this build cannot produce the signals.
#[cfg(feature = "analyzer")]
#[must_use]
pub fn classify_image_type_rgb8_diag(
    rgb: &[u8],
    width: u32,
    height: u32,
) -> (ImageContentType, ZenanalyzeDiag) {
    if width <= 128 && height <= 128 {
        return (ImageContentType::Icon, ZenanalyzeDiag::default());
    }
    if rgb.len() != (width as usize) * (height as usize) * 3 {
        return (ImageContentType::Photo, ZenanalyzeDiag::default());
    }
    let Ok(offer) = zenanalyze::offer_for_request(rgb, width, height, &classifier_request()) else {
        return (ImageContentType::Photo, ZenanalyzeDiag::default());
    };
    let diag = diag_from_owned_offer(&offer);
    (decide_bucket_from_diag(&diag), diag)
}

#[cfg(feature = "analyzer")]
#[inline]
fn has_non_finite_signals(diag: &ZenanalyzeDiag) -> bool {
    !diag.flat_color_block_ratio.is_finite()
        || !diag.edge_slope_stdev.is_finite()
        || !diag.uniformity.is_finite()
        || !diag.skin_tone_fraction.is_finite()
}

#[cfg(feature = "analyzer")]
#[inline]
fn photo_rescue(diag: &ZenanalyzeDiag) -> bool {
    diag.skin_tone_fraction >= 0.15 && diag.edge_slope_stdev < 35.0
}

/// Threshold-only decision over the live `zenanalyze` signals without
/// `palette_fits_in_256`. Used by the validation harness to isolate the
/// contribution of the palette-width rule from the core flat-block and
/// edge-slope rules.
#[cfg(feature = "analyzer")]
pub fn decide_bucket_stable(diag: &ZenanalyzeDiag) -> ImageContentType {
    if has_non_finite_signals(diag) || photo_rescue(diag) {
        return ImageContentType::Photo;
    }
    if diag.edge_slope_stdev >= 38.0
        && diag.flat_color_block_ratio >= 0.35
        && (diag.distinct_color_bins > 32 || diag.flat_color_block_ratio >= 0.70)
    {
        return ImageContentType::Drawing;
    }
    if diag.flat_color_block_ratio >= 0.50
        && diag.distinct_color_bins < 4096
        && diag.distinct_color_bins > 32
        && (diag.flat_color_block_ratio >= 0.70
            || (diag.uniformity >= 0.80 && diag.edge_slope_stdev >= 15.0))
    {
        return ImageContentType::Drawing;
    }
    ImageContentType::Photo
}

/// Threshold-only decision over the live `zenanalyze` signals in
/// [`CLASSIFIER_FEATURES`]. Pulled out so the validation harness in
/// `dev/zenanalyze_validate_vs_gpt.rs` can replay the decision against
/// pre-recorded signals when calibrating.
///
/// The four legacy soft-likelihood fields on [`ZenanalyzeDiag`]
/// (`screen_content`, `text_likelihood`, `natural_likelihood`,
/// `line_art_score`) were culled from `zenanalyze` and are always `0.0`;
/// this function relies exclusively on the live physical signals populated
/// by [`diag_from_offer`]. Non-finite signal values fall back safely to
/// [`ImageContentType::Photo`].
///
/// Order of tests matters:
///
/// 0. **Photo rescue:** `skin_tone_fraction >= 0.15` AND
///    `edge_slope_stdev < 35.0` → `Photo`. Keeps portraits with smooth
///    studio backgrounds out of `Drawing`.
/// 1. **Sharp synthetic edges + flat regions:** `edge_slope_stdev >= 38.0`
///    AND `flat_color_block_ratio >= 0.35` (with a `<= 32`-bin B&W film
///    guard unless `flat_color_block_ratio >= 0.70`) → `Drawing`. Catches
///    UI screenshots, documents, charts, and hybrid web pages.
/// 2. **Flat low-palette graphics:** `flat_color_block_ratio >= 0.50` AND
///    `32 < distinct_color_bins < 4096` AND (`flat_color_block_ratio >= 0.70`
///    OR (`uniformity >= 0.80` AND `edge_slope_stdev >= 15.0`)) → `Drawing`.
///    Excludes smooth blurred photographic textures (`edge_slope_stdev < 15`)
///    and grayscale photographs (`<= 32` bins) while preserving partial-offer
///    compatibility when `flat_color_block_ratio >= 0.70`.
/// 3. **Indexed non-grayscale graphics:** `palette_fits_in_256` AND
///    `distinct_color_bins > 32` AND (`edge_slope_stdev >= 35.0` OR
///    `flat_color_block_ratio >= 0.35`) → `Drawing`. Catches indexed UI and
///    graphics while excluding all exact-grayscale photographs (which populate
///    at most 32 5-bit RGB bins along `R == G == B`, even when lifted or
///    low-contrast), partial offers missing `distinct_color_bins` (`0`), and
///    dark low-palette night photos. Photographs already reduced to 256
///    colours, or toned, can also match this rule.
#[cfg(feature = "analyzer")]
pub fn decide_bucket_from_diag(diag: &ZenanalyzeDiag) -> ImageContentType {
    // 0. Non-finite fallback + photo rescue: meaningful skin-tone fraction and
    //    a photographic edge-stddev cluster keep smooth-background portraits
    //    on Photo even when they have a small palette or flat backdrop.
    if has_non_finite_signals(diag) || photo_rescue(diag) {
        return ImageContentType::Photo;
    }
    // 1–2. Core flat-block + edge-slope rules (shared with `decide_bucket_stable`).
    if decide_bucket_stable(diag) == ImageContentType::Drawing {
        return ImageContentType::Drawing;
    }
    // 3. Indexed non-grayscale graphics: any exact-grayscale photo populates at
    //    most 32 bins along R == G == B (fewer when blacks/whites are lifted),
    //    so requiring > 32 excludes all grayscale photos as well as partial
    //    offers missing `distinct_color_bins` (0).
    let indexed_graphics = diag.palette_fits_in_256
        && diag.distinct_color_bins > 32
        && (diag.edge_slope_stdev >= 35.0 || diag.flat_color_block_ratio >= 0.35);
    if indexed_graphics {
        ImageContentType::Drawing
    } else {
        ImageContentType::Photo
    }
}

/// Streaming-analyzer signals for diagnostic and calibration use.
///
/// Live fields are populated from [`CLASSIFIER_FEATURES`] by
/// [`diag_from_offer`] and [`diag_from_owned_offer`]. The four legacy
/// soft-likelihood fields (`screen_content`, `text_likelihood`,
/// `natural_likelihood`, `line_art_score`) were culled from `zenanalyze`
/// and remain on this struct at `0.0` for compatibility only;
/// [`decide_bucket_from_diag`] ignores them.
#[cfg(feature = "analyzer")]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZenanalyzeDiag {
    /// Legacy field kept for struct compatibility (culled from `zenanalyze`;
    /// always populated as `0.0` and ignored by [`decide_bucket_from_diag`]).
    pub screen_content: f32,
    /// Legacy field kept for struct compatibility (culled from `zenanalyze`;
    /// always populated as `0.0` and ignored by [`decide_bucket_from_diag`]).
    pub text_likelihood: f32,
    /// Legacy field kept for struct compatibility (culled from `zenanalyze`;
    /// always populated as `0.0` and ignored by [`decide_bucket_from_diag`]).
    pub natural_likelihood: f32,
    /// Fraction of 8×8 blocks with R/G/B ranges all ≤ 4.
    pub flat_color_block_ratio: f32,
    /// Distinct 5-bit-per-channel RGB bins observed.
    pub distinct_color_bins: u32,
    /// Luma variance on BT.601 [0, 255] scale.
    pub variance: f32,
    /// Fraction of sampled interior pixels with `|∇L| > 20`.
    pub edge_density: f32,
    /// Fraction of 8×8 blocks with luma variance < 25.
    pub uniformity: f32,
    /// `Σ AC[k≥16] / Σ AC[k∈1..16]` over sampled luma blocks.
    pub high_freq_energy_ratio: f32,
    /// `true` iff the source RGB fits in a 256-colour palette (no
    /// quantization required).
    pub palette_fits_in_256: bool,
    /// Populated from `zenanalyze`'s `palette_log2_size` (codomain `{1..15, 24}`;
    /// `0` only if absent from the offer). Keeps the legacy field name for
    /// struct compatibility.
    pub indexed_palette_width: u32,
    /// Legacy field kept for struct compatibility (culled from `zenanalyze`;
    /// always populated as `0.0` and ignored by [`decide_bucket_from_diag`]).
    pub line_art_score: f32,
    /// Fraction of pixels whose RGB falls inside a canonical LAB
    /// skin-tone region (Chai & Ngan / Vezhnevets). Tier 1 streaming.
    /// One-direction signal: non-zero → likely natural photo, zero →
    /// ambiguous (could be landscape / artwork / nature). Experimental.
    ///
    /// Empirical p50s (per `AnalysisFeature::SkinToneFraction` docs):
    /// `photo_portrait` 0.21, `photo_natural` 0.04, `illustration`
    /// 0.08, `screen_*` ≤ 0.03.
    pub skin_tone_fraction: f32,
    /// Standard deviation of luma gradient magnitudes across pixels
    /// crossing the `EdgeDensity` threshold (`|∇L| > 20` on 0–255).
    /// Tier 1 — accumulated piggyback on the same SIMD edge sweep.
    /// Experimental.
    ///
    /// Empirical p50s: `photo_*` 20–24, `illustration` ~21,
    /// `screen_document` ~55, `screen_ui` ~42. So **high** (> ~32)
    /// reads as screen content; **low–mid** (15–32) reads as
    /// photographic; very low (<15) reads as smooth content
    /// (illustrations or low-detail photos overlap here).
    pub edge_slope_stdev: f32,
}

/// Convert RGBA8 to RGB8 (drops the alpha channel) for the classifier.
/// `analyze_features` could ingest RGBA8 directly via PixelSlice; this
/// helper exists because the classifier entry deliberately stays
/// rgb8-only to keep the API surface small.
#[cfg(feature = "analyzer")]
pub fn rgba8_to_rgb8(rgba: &[u8]) -> alloc::vec::Vec<u8> {
    use alloc::vec::Vec;
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[..3]);
    }
    out
}

/// Get tuning parameters for a detected content type.
/// Returns (sns_strength, filter_strength, filter_sharpness, num_segments).
pub fn content_type_to_tuning(content_type: ImageContentType) -> (u8, u8, u8, u8) {
    match content_type {
        ImageContentType::Photo => (80, 30, 3, 4), // Photo preset: high SNS for uniform regions
        ImageContentType::Drawing => (50, 60, 0, 4), // Default tuning: moderate SNS, strong filter
        ImageContentType::Text => (50, 60, 0, 4), // Default tuning (Text preset was counterproductive)
        ImageContentType::Icon => (0, 0, 0, 4),   // Icon preset: no SNS, no filter
    }
}

/// Tests for the contract-only path — no `zenanalyze` in the build.
///
/// This is the regression gate for the failure that motivated the migration: the
/// classifier used to name upstream enum variants directly, so a rename
/// (`IndexedPaletteWidth` → `PaletteLog2Size`) stopped the crate compiling. The
/// names now live in `CLASSIFIER_FEATURES` and are read out of an offer, and a
/// hand-built offer is the only way to prove that every one of them still reaches
/// the field it feeds. Building the offer by hand (rather than through a
/// provider) is the point: it needs no analyzer at all, so this runs in exactly
/// the configuration a consumer ships.
#[cfg(all(test, feature = "analyzer"))]
mod contract_tests {
    use super::*;
    use zenanalyze_api::{FeatureResult, NamedFeature, Offer, OwnedFeatureResult, Provenance};

    /// Cells for `(name, value)` pairs, qualified with an arbitrary but valid
    /// code version — the classifier matches by BARE name, so the hex is free.
    fn cells(pairs: &[(&str, zenanalyze_api::Value)]) -> Vec<OwnedFeatureResult> {
        pairs
            .iter()
            .map(|(name, value)| {
                let qualified = NamedFeature::qualified_for(name, 0x1234_5678);
                OwnedFeatureResult::new(&qualified, *value)
            })
            .collect()
    }

    fn offer_of<'a>(cells: &'a [OwnedFeatureResult]) -> Vec<FeatureResult<'a>> {
        cells.iter().map(OwnedFeatureResult::as_ref).collect()
    }

    /// Every name in `CLASSIFIER_FEATURES` lands in the `ZenanalyzeDiag` field it
    /// feeds, with its native type preserved. A typo or a stale name would leave
    /// the corresponding field at its default and this catches it — the check the
    /// pre-contract code got from the compiler, and which by-name lookup gives up.
    #[test]
    fn every_classifier_feature_reaches_its_diag_field() {
        use zenanalyze_api::Value;
        let owned = cells(&[
            ("flat_color_block_ratio", Value::F32(0.11)),
            ("distinct_color_bins", Value::U32(1234)),
            ("variance", Value::F32(22.5)),
            ("edge_density", Value::F32(0.33)),
            ("uniformity", Value::F32(0.44)),
            ("high_freq_energy_ratio", Value::F32(0.55)),
            ("palette_fits_in_256", Value::Bool(true)),
            ("palette_log2_size", Value::U32(7)),
            ("skin_tone_fraction", Value::F32(0.66)),
            ("edge_slope_stdev", Value::F32(77.0)),
        ]);
        let borrowed = offer_of(&owned);
        let diag = diag_from_offer(&Offer::new(&borrowed, Provenance::new("test")));

        assert_eq!(diag.flat_color_block_ratio, 0.11);
        assert_eq!(diag.distinct_color_bins, 1234, "u32 must survive natively");
        assert_eq!(diag.variance, 22.5);
        assert_eq!(diag.edge_density, 0.33);
        assert_eq!(diag.uniformity, 0.44);
        assert_eq!(diag.high_freq_energy_ratio, 0.55);
        assert!(diag.palette_fits_in_256, "bool must survive natively");
        assert_eq!(
            diag.indexed_palette_width, 7,
            "the legacy field reads palette_log2_size, the name that replaced \
             IndexedPaletteWidth upstream"
        );
        assert_eq!(diag.skin_tone_fraction, 0.66);
        assert_eq!(diag.edge_slope_stdev, 77.0);

        // The four likelihoods were culled upstream and stay 0.0 for struct
        // compatibility; `decide_bucket_from_diag` ignores them and uses the
        // live signals above.
        assert_eq!(diag.screen_content, 0.0);
        assert_eq!(diag.text_likelihood, 0.0);
        assert_eq!(diag.natural_likelihood, 0.0);
        assert_eq!(diag.line_art_score, 0.0);

        // And the ask names exactly these ten, so an orchestrator's shared pass
        // covers the rule.
        assert_eq!(CLASSIFIER_FEATURES.len(), 10);
        for name in CLASSIFIER_FEATURES {
            assert!(
                owned.iter().any(|c| c.name() == name),
                "{name} is requested but was not exercised above"
            );
        }
    }

    /// A feature the offer doesn't carry keeps its default rather than reading a
    /// neighbour's value — the property that lets the rule survive an upstream
    /// cull instead of failing to build.
    #[test]
    fn a_missing_feature_defaults_instead_of_shifting_the_others() {
        use zenanalyze_api::Value;
        let owned = cells(&[("variance", Value::F32(9.0))]);
        let borrowed = offer_of(&owned);
        let diag = diag_from_offer(&Offer::new(&borrowed, Provenance::new("test")));
        assert_eq!(diag.variance, 9.0);
        assert_eq!(diag.edge_density, 0.0);
        assert_eq!(diag.distinct_color_bins, 0);
        assert!(!diag.palette_fits_in_256);
    }

    /// The offer entry reproduces the documented decisions: the small-image
    /// carve-out short-circuits to `Icon` without consulting the offer, and a
    /// screen-content-shaped diag routes to `Drawing` through the flat-block rule.
    #[test]
    fn offer_entry_preserves_the_icon_carve_out_and_the_drawing_rule() {
        use zenanalyze_api::Value;
        let owned = cells(&[
            ("flat_color_block_ratio", Value::F32(0.90)),
            ("distinct_color_bins", Value::U32(64)),
        ]);
        let borrowed = offer_of(&owned);
        let offer = Offer::new(&borrowed, Provenance::new("test"));

        // <= 128 in BOTH dims: Icon, and the offer is not read.
        assert_eq!(
            classify_image_type_from_offer(&offer, 128, 128).0,
            ImageContentType::Icon
        );
        // Above the carve-out: flat >= 0.50 and distinct < 4096 => Drawing.
        assert_eq!(
            classify_image_type_from_offer(&offer, 512, 512).0,
            ImageContentType::Drawing
        );
    }

    /// Regression test: live `zenanalyze` signals (with culled likelihoods at
    /// `0.0`) must still classify hybrid web pages, indexed retro UI, grayscale
    /// film photos, and smooth-background portraits accurately.
    #[test]
    fn live_signals_separate_ui_hybrids_and_indexed_graphics_from_photos() {
        // Hybrid web page (high edge slope + moderate flat blocks, many colors)
        // — previously misclassified as Photo because culled screen_content was 0.0.
        let web_hybrid = ZenanalyzeDiag {
            flat_color_block_ratio: 0.42,
            distinct_color_bins: 6500,
            uniformity: 0.72,
            edge_slope_stdev: 44.0,
            skin_tone_fraction: 0.02,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&web_hybrid),
            ImageContentType::Drawing
        );
        assert_eq!(decide_bucket_stable(&web_hybrid), ImageContentType::Drawing);

        // Indexed non-grayscale UI graphic (fits in 256 colors, >32 bins)
        let retro_ui = ZenanalyzeDiag {
            flat_color_block_ratio: 0.36,
            distinct_color_bins: 48,
            uniformity: 0.65,
            edge_slope_stdev: 36.0,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&retro_ui),
            ImageContentType::Drawing
        );

        // High-contrast full-range B&W film photo (32 bins along R==G==B, fits in 256)
        // — must stay Photo.
        let bw_photo = ZenanalyzeDiag {
            flat_color_block_ratio: 0.57,
            distinct_color_bins: 32,
            uniformity: 0.65,
            edge_slope_stdev: 52.0,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_from_diag(&bw_photo), ImageContentType::Photo);

        // Lifted/faded grayscale photo (e.g. 8..247 range -> 30 bins < 32, sharp
        // grain/detail slope 43.2, palette fits in 256) — must stay Photo.
        let faded_bw_photo = ZenanalyzeDiag {
            flat_color_block_ratio: 0.099,
            distinct_color_bins: 30,
            uniformity: 0.25,
            edge_slope_stdev: 43.2,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&faded_bw_photo),
            ImageContentType::Photo
        );

        // Smooth blurry bokeh texture photo (high flat ratio, low edge slope)
        // — must stay Photo.
        let blurry_photo = ZenanalyzeDiag {
            flat_color_block_ratio: 0.56,
            distinct_color_bins: 2481,
            uniformity: 0.92,
            edge_slope_stdev: 6.9,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&blurry_photo),
            ImageContentType::Photo
        );

        // Dark low-palette night photo (palette_fits_in_256, low slope, low flat)
        // — must stay Photo.
        let night_photo = ZenanalyzeDiag {
            flat_color_block_ratio: 0.21,
            distinct_color_bins: 121,
            uniformity: 0.41,
            edge_slope_stdev: 20.9,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&night_photo),
            ImageContentType::Photo
        );

        // Portrait with smooth studio background — skin rescue keeps Photo.
        let portrait = ZenanalyzeDiag {
            flat_color_block_ratio: 0.60,
            distinct_color_bins: 1800,
            uniformity: 0.88,
            edge_slope_stdev: 19.0,
            skin_tone_fraction: 0.24,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_from_diag(&portrait), ImageContentType::Photo);

        // Culled likelihood fields alone (if manually populated on a Photo-like diag)
        // must NOT resurrect dead culled-field behavior.
        let dead_fields_only = ZenanalyzeDiag {
            screen_content: 0.99,
            text_likelihood: 0.99,
            line_art_score: 0.99,
            flat_color_block_ratio: 0.05,
            distinct_color_bins: 12000,
            uniformity: 0.20,
            edge_slope_stdev: 22.0,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&dead_fields_only),
            ImageContentType::Photo
        );
    }

    /// Boundary tests pinning every threshold, inequality direction, and guard
    /// in `decide_bucket_stable` and `decide_bucket_from_diag`.
    #[test]
    fn decision_thresholds_and_guards_at_exact_boundaries() {
        // --- Rule 0: photo_rescue (skin >= 0.15 && slp < 35.0) ---
        // Even with flat=0.90 + pal256=true, photo rescue wins over all rules.
        let rescue_at_edge = ZenanalyzeDiag {
            flat_color_block_ratio: 0.90,
            distinct_color_bins: 64,
            uniformity: 0.95,
            edge_slope_stdev: 34.99,
            skin_tone_fraction: 0.15,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&rescue_at_edge),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&rescue_at_edge),
            ImageContentType::Photo
        );
        // Just below skin threshold (0.149) -> rescue inactive -> Drawing.
        let below_skin = ZenanalyzeDiag {
            skin_tone_fraction: 0.149,
            ..rescue_at_edge
        };
        assert_eq!(
            decide_bucket_from_diag(&below_skin),
            ImageContentType::Drawing
        );
        assert_eq!(decide_bucket_stable(&below_skin), ImageContentType::Drawing);
        // At slope == 35.0 (strict `<` fails) -> rescue inactive -> Drawing.
        let at_slope_35 = ZenanalyzeDiag {
            edge_slope_stdev: 35.0,
            ..rescue_at_edge
        };
        assert_eq!(
            decide_bucket_from_diag(&at_slope_35),
            ImageContentType::Drawing
        );
        assert_eq!(
            decide_bucket_stable(&at_slope_35),
            ImageContentType::Drawing
        );

        // --- Rule 1: sharp_synthetic (slp >= 38 && flat >= 0.35 && (bins > 32 || flat >= 0.70)) ---
        let r1_exact = ZenanalyzeDiag {
            edge_slope_stdev: 38.0,
            flat_color_block_ratio: 0.35,
            distinct_color_bins: 33,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_stable(&r1_exact), ImageContentType::Drawing);
        assert_eq!(
            decide_bucket_from_diag(&r1_exact),
            ImageContentType::Drawing
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                edge_slope_stdev: 37.99,
                ..r1_exact
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                flat_color_block_ratio: 0.349,
                ..r1_exact
            }),
            ImageContentType::Photo
        );
        // Exact 32-bin B&W guard: blocked at flat=0.699, allowed at flat=0.70.
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                distinct_color_bins: 32,
                flat_color_block_ratio: 0.699,
                ..r1_exact
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                distinct_color_bins: 32,
                flat_color_block_ratio: 0.70,
                ..r1_exact
            }),
            ImageContentType::Drawing
        );

        // --- Rule 2: flat_limited_palette ---
        // flat >= 0.50 && 32 < bins < 4096 && (flat >= 0.70 || (unif >= 0.80 && slp >= 15.0))
        let r2_unif = ZenanalyzeDiag {
            flat_color_block_ratio: 0.50,
            distinct_color_bins: 4095,
            uniformity: 0.80,
            edge_slope_stdev: 15.0,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_stable(&r2_unif), ImageContentType::Drawing);
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                flat_color_block_ratio: 0.499,
                ..r2_unif
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                distinct_color_bins: 4096,
                ..r2_unif
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                distinct_color_bins: 32,
                ..r2_unif
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                uniformity: 0.799,
                ..r2_unif
            }),
            ImageContentType::Photo
        );
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                edge_slope_stdev: 14.99,
                ..r2_unif
            }),
            ImageContentType::Photo
        );
        // Partial-offer compatibility: flat >= 0.70 triggers even if unif/slp are 0.
        let r2_partial = ZenanalyzeDiag {
            flat_color_block_ratio: 0.70,
            distinct_color_bins: 33,
            uniformity: 0.0,
            edge_slope_stdev: 0.0,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_stable(&r2_partial), ImageContentType::Drawing);
        assert_eq!(
            decide_bucket_stable(&ZenanalyzeDiag {
                flat_color_block_ratio: 0.699,
                ..r2_partial
            }),
            ImageContentType::Photo
        );

        // --- Rule 3: indexed_graphics (only in decide_bucket_from_diag, NOT stable) ---
        // pal256 && bins > 32 && (slp >= 35.0 || flat >= 0.35)
        let r3_via_slope = ZenanalyzeDiag {
            palette_fits_in_256: true,
            distinct_color_bins: 33,
            edge_slope_stdev: 35.0,
            flat_color_block_ratio: 0.0,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(
            decide_bucket_from_diag(&r3_via_slope),
            ImageContentType::Drawing
        );
        assert_eq!(
            decide_bucket_stable(&r3_via_slope),
            ImageContentType::Photo,
            "decide_bucket_stable must exclude palette_fits_in_256"
        );
        let r3_via_flat = ZenanalyzeDiag {
            edge_slope_stdev: 0.0,
            flat_color_block_ratio: 0.35,
            ..r3_via_slope
        };
        assert_eq!(
            decide_bucket_from_diag(&r3_via_flat),
            ImageContentType::Drawing
        );
        assert_eq!(
            decide_bucket_from_diag(&ZenanalyzeDiag {
                edge_slope_stdev: 34.99,
                flat_color_block_ratio: 0.349,
                ..r3_via_slope
            }),
            ImageContentType::Photo
        );
        // Any bin count <= 32 (missing 0, lifted/faded gray 30, full-range gray 32)
        // must be excluded by Rule 3.
        for low_bins in [0u32, 30, 32] {
            assert_eq!(
                decide_bucket_from_diag(&ZenanalyzeDiag {
                    distinct_color_bins: low_bins,
                    ..r3_via_slope
                }),
                ImageContentType::Photo,
                "Rule 3 must reject bins={low_bins} <= 32"
            );
        }
        assert_eq!(
            decide_bucket_from_diag(&ZenanalyzeDiag {
                palette_fits_in_256: false,
                ..r3_via_slope
            }),
            ImageContentType::Photo
        );
    }

    /// Non-finite signal values (`NaN`, `+/-inf`) must fall back safely to
    /// `Photo` rather than bypassing photo rescue or misrouting to `Drawing`.
    #[test]
    fn non_finite_signals_fall_back_to_photo() {
        let drawing = ZenanalyzeDiag {
            flat_color_block_ratio: 0.85,
            distinct_color_bins: 120,
            uniformity: 0.90,
            edge_slope_stdev: 55.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: true,
            ..ZenanalyzeDiag::default()
        };
        assert_eq!(decide_bucket_from_diag(&drawing), ImageContentType::Drawing);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for mutated in [
                ZenanalyzeDiag {
                    flat_color_block_ratio: bad,
                    ..drawing
                },
                ZenanalyzeDiag {
                    edge_slope_stdev: bad,
                    ..drawing
                },
                ZenanalyzeDiag {
                    uniformity: bad,
                    ..drawing
                },
                ZenanalyzeDiag {
                    skin_tone_fraction: bad,
                    ..drawing
                },
            ] {
                assert_eq!(decide_bucket_from_diag(&mutated), ImageContentType::Photo);
                assert_eq!(decide_bucket_stable(&mutated), ImageContentType::Photo);
            }
        }
    }

    /// End-to-end check through the real `zenanalyze` extraction path
    /// (`classify_image_type_rgb8_diag`): a crisp multi-color UI card classifies
    /// as `Drawing` and a textured multi-color photo-like frame classifies as
    /// `Photo`.
    #[test]
    fn live_zenanalyze_rgb8_end_to_end_separates_ui_from_textured_photo() {
        let (w, h) = (256u32, 256u32);

        // Synthetic crisp UI screenshot: flat light canvas, colored header bar,
        // sidebar, cards, and crisp dark 1px text-like bars (>32 color bins via
        // accent panels so it's clearly non-grayscale UI).
        let mut ui = vec![245u8; (w * h * 3) as usize];
        let set_px = |buf: &mut [u8], x: u32, y: u32, rgb: [u8; 3]| {
            let idx = ((y * w + x) * 3) as usize;
            buf[idx..idx + 3].copy_from_slice(&rgb);
        };
        for y in 0..h {
            for x in 0..w {
                if y < 32 {
                    // Header bar with slight color steps across accent badges
                    let badge = ((x / 16) as u8) * 12;
                    set_px(&mut ui, x, y, [24, 90u8.saturating_add(badge), 210]);
                } else if x < 56 {
                    // Sidebar
                    set_px(&mut ui, x, y, [232, 236, 242]);
                } else if (y % 16 == 6 || y % 16 == 8) && (72..236).contains(&x) && (x % 6 < 4) {
                    // Crisp dark text strokes on flat white
                    set_px(&mut ui, x, y, [20, 24, 30]);
                } else if (x == 70 || x == 238) && (48..224).contains(&y) {
                    set_px(&mut ui, x, y, [180, 186, 196]);
                } else if (180..212).contains(&y) && (80..220).contains(&x) {
                    // Colored button strip with distinct flat swatches
                    let idx = ((x - 80) / 4) as u8;
                    set_px(
                        &mut ui,
                        x,
                        y,
                        [
                            40u8.saturating_add(idx.wrapping_mul(5)),
                            150u8.saturating_sub(idx.wrapping_mul(3)),
                            90u8.saturating_add(idx.wrapping_mul(4)),
                        ],
                    );
                }
            }
        }
        let (ui_bucket, ui_diag) = classify_image_type_rgb8_diag(&ui, w, h);
        assert_eq!(
            ui_bucket,
            ImageContentType::Drawing,
            "synthetic UI should classify as Drawing; diag={ui_diag:?}"
        );
        assert!(ui_diag.flat_color_block_ratio >= 0.35);

        // Synthetic natural-like textured photo: smooth multi-frequency color
        // gradients + pseudo-random sensor grain so almost no 8x8 blocks are flat
        // and thousands of 5-bit RGB bins are populated.
        let mut photo = vec![0u8; (w * h * 3) as usize];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for y in 0..h {
            for x in 0..w {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let n0 = ((rng >> 32) & 0x1f) as i32 - 16;
                let n1 = ((rng >> 40) & 0x1f) as i32 - 16;
                let n2 = ((rng >> 48) & 0x1f) as i32 - 16;
                let r = ((x as i32 * 200 / w as i32 + 28 + n0).clamp(0, 255)) as u8;
                let g = ((y as i32 * 190 / h as i32 + 32 + n1).clamp(0, 255)) as u8;
                let b = ((((x + y) as i32) * 180 / (w + h) as i32 + 36 + n2).clamp(0, 255)) as u8;
                set_px(&mut photo, x, y, [r, g, b]);
            }
        }
        let (photo_bucket, photo_diag) = classify_image_type_rgb8_diag(&photo, w, h);
        assert_eq!(
            photo_bucket,
            ImageContentType::Photo,
            "synthetic textured photo should classify as Photo; diag={photo_diag:?}"
        );

        // End-to-end `Preset::Auto` encode + independent C libwebp decode
        // (`webpx`) verifying that Auto routes UI to Drawing/Default tuning and
        // textured photo to Photo tuning with valid bitstreams.
        #[cfg(not(target_arch = "wasm32"))]
        {
            use crate::{EncodeRequest, EncoderConfig, LossyConfig, PixelLayout, Preset};

            let auto_cfg = EncoderConfig::Lossy(LossyConfig::with_preset(Preset::Auto, 75.0));
            let default_cfg = EncoderConfig::Lossy(LossyConfig::with_preset(Preset::Default, 75.0));
            let photo_cfg = EncoderConfig::Lossy(LossyConfig::with_preset(Preset::Photo, 75.0));

            let ui_auto = EncodeRequest::new(&auto_cfg, &ui, PixelLayout::Rgb8, w, h)
                .encode()
                .expect("Preset::Auto UI encode");
            let ui_default = EncodeRequest::new(&default_cfg, &ui, PixelLayout::Rgb8, w, h)
                .encode()
                .expect("Preset::Default UI encode");
            assert_eq!(
                ui_auto, ui_default,
                "Preset::Auto on UI should match Drawing/Default tuning"
            );
            let (dec_ui, dw, dh) = webpx::decode_rgb(&ui_auto).expect("libwebp decode UI");
            assert_eq!((dw, dh), (w, h));
            assert_eq!(dec_ui.len(), ui.len());
            let zen_ui = crate::decoder::decode_rgb(&ui_auto).expect("zenwebp decode UI");
            assert_eq!(zen_ui.as_contiguous_bytes(), Some(dec_ui.as_slice()));

            let ph_auto = EncodeRequest::new(&auto_cfg, &photo, PixelLayout::Rgb8, w, h)
                .encode()
                .expect("Preset::Auto photo encode");
            let ph_photo = EncodeRequest::new(&photo_cfg, &photo, PixelLayout::Rgb8, w, h)
                .encode()
                .expect("Preset::Photo photo encode");
            assert_eq!(
                ph_auto, ph_photo,
                "Preset::Auto on textured photo should match Photo tuning"
            );
            let (dec_ph, pw, ph) = webpx::decode_rgb(&ph_auto).expect("libwebp decode photo");
            assert_eq!((pw, ph), (w, h));
            assert_eq!(dec_ph.len(), photo.len());
            let zen_ph = crate::decoder::decode_rgb(&ph_auto).expect("zenwebp decode photo");
            assert_eq!(zen_ph.as_contiguous_bytes(), Some(dec_ph.as_slice()));
        }
    }
}
