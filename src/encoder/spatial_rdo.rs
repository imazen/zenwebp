//! Spatial RDO guidance from [`zenpsy_api`] cues and perceptual error maps.
//!
//! Translates per-pixel or patch-grid spatial importance ([`PrecomputedCues`] /
//! [`CueView`]) and closed-loop error heatmaps ([`MapView`]) into VP8
//! macroblock-level encoder controls:
//!
//! 1. **Per-MB lambda scaling (`mb_lambda_scale`, fixed-point 8.8, `256 = 1.0x`)**:
//!    modulates `lambda_i16`, `lambda_i4`, `lambda_uv`, `lambda_mode`, and
//!    `lambda_trellis_*` once per macroblock with zero bitstream syntax overhead,
//!    bypassing VP8's 4-segment quantizer ceiling.
//! 2. **SNS-preserving alpha bias (`mb_alpha_bias`)**: adds a per-MB bias onto
//!    VP8's pass-1 DCT compressibility (`mb_alphas`) before k-means segment
//!    clustering. Positive bias shifts a macroblock toward finer VP8 QP under
//!    `c = c_base^(1 - amp * alpha)`, combining perceptual error density with
//!    VP8's native spatial noise shaping rather than fighting it.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use whereat::at;
use zenpixels::PixelRect;
use zenpsy_api::cues::{CueEvaluation, CueView, PrecomputedCues, RegionKind};
use zenpsy_api::{ErrorKind, MapNormalization, MapView, ScoreScale};

use super::api::{EncodeError, EncodeResult};

/// Fixed-point 8.8 unit scale (`1.0x`).
pub(crate) const LAMBDA_SCALE_ONE: u16 = 256;

/// Minimum allowed per-MB lambda scale (`0.3125x` — preserves detail strongly).
const LAMBDA_SCALE_MIN: f64 = 80.0;
/// Maximum allowed per-MB lambda scale (`3.0x` — aggressively saves bits).
const LAMBDA_SCALE_MAX: f64 = 768.0;

/// Per-macroblock spatial RDO guidance consumed by the VP8 encoder.
#[derive(Clone, Debug, Default)]
pub(crate) struct SpatialMbPlan {
    /// Per-MB fixed-point 8.8 lambda multiplier (`256 = 1.0x`).
    /// Empty means uniform `1.0x` (zero overhead on the hot path).
    pub(crate) mb_lambda_scale: Vec<u16>,
    /// Optional per-MB alpha bias (`-80..=80`) added to VP8's DCT `mb_alphas`
    /// before k-means segment assignment (positive = finer QP segment).
    pub(crate) mb_alpha_bias: Option<Vec<i8>>,
}

impl SpatialMbPlan {
    /// Returns true if this plan carries any active modulation.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.mb_lambda_scale.is_empty() || self.mb_alpha_bias.is_some()
    }

    /// Return a damped copy of this plan (`factor` in `(0.0, 1.0)`), pulling
    /// `mb_lambda_scale` toward `1.0x` in log space and scaling `mb_alpha_bias`
    /// linearly — used by [`super::psy_target::PsyVeto`] damped retries without
    /// re-evaluating the metric's error map.
    pub(crate) fn damped(&self, factor: f64) -> Self {
        let f = factor.clamp(0.0, 1.0);
        let mb_lambda_scale = self
            .mb_lambda_scale
            .iter()
            .map(|&s| {
                let ratio = (f64::from(s) / f64::from(LAMBDA_SCALE_ONE)).max(1e-3);
                let scaled = (f64::from(LAMBDA_SCALE_ONE) * libm::pow(ratio, f))
                    .clamp(LAMBDA_SCALE_MIN, LAMBDA_SCALE_MAX);
                libm::round(scaled) as u16
            })
            .collect();
        let mb_alpha_bias = self.mb_alpha_bias.as_ref().map(|bias| {
            bias.iter()
                .map(|&b| libm::round(f64::from(b) * f).clamp(-80.0, 80.0) as i8)
                .collect()
        });
        Self {
            mb_lambda_scale,
            mb_alpha_bias,
        }
    }
}

/// Macroblock pixel rectangle clamped to the active image dimensions.
#[inline]
fn mb_rect(mbx: usize, mby: usize, width: u32, height: u32) -> PixelRect {
    let x = (mbx * 16) as u32;
    let y = (mby * 16) as u32;
    let w = width.saturating_sub(x).clamp(1, 16);
    let h = height.saturating_sub(y).clamp(1, 16);
    PixelRect::new(x, y, w, h)
}

fn region_priority(kind: RegionKind) -> f64 {
    match kind {
        RegionKind::Face | RegionKind::Text => 1.0,
        RegionKind::Focus | RegionKind::Subject => 0.85,
        RegionKind::Person | RegionKind::Pet | RegionKind::Product => 0.75,
        _ => 0.7,
    }
}

/// Extract per-MB normalized cue importance (`[0.0, 1.0]`) from `PrecomputedCues`.
///
/// Prefers the primary dense [`CueView`]; if none is attached, falls back to
/// rasterizing any [`zenpsy_api::cues::SemanticRegion`] boxes into per-MB priority.
/// Uncovered border macroblocks (e.g. letterboxed cues) receive the mean of
/// covered macroblocks. Returns `Ok(None)` if `cues` contains neither dense
/// cues nor regions, or if zero macroblocks are covered.
fn per_mb_cue_importance(
    cues: &PrecomputedCues,
    width: u32,
    height: u32,
) -> EncodeResult<Option<Vec<f64>>> {
    let mb_w = (width as usize).div_ceil(16);
    let mb_h = (height as usize).div_ceil(16);
    let num_mb = mb_w * mb_h;

    if let Some(cue) = cues.cues().next() {
        let mut raw = Vec::with_capacity(num_mb);
        let mut sum = 0.0f64;
        let mut covered = 0usize;
        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                let rect = mb_rect(mbx, mby, width, height);
                match cue.mean_rect(rect) {
                    Ok(v) => {
                        let c = if v.is_finite() {
                            v.clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        raw.push(Some(c));
                        sum += c;
                        covered += 1;
                    }
                    Err(e) if e.error().kind() == ErrorKind::Degenerate => {
                        raw.push(None);
                    }
                    Err(e) => {
                        return Err(at!(EncodeError::Metric(format!("spatial cue error: {e}"))));
                    }
                }
            }
        }
        if covered == 0 {
            return Ok(None);
        }
        let fill = sum / (covered as f64);
        return Ok(Some(raw.into_iter().map(|v| v.unwrap_or(fill)).collect()));
    }

    let regions = cues.regions();
    if regions.is_empty() {
        return Ok(None);
    }

    let mut vals = vec![0.0f64; num_mb];
    for reg in regions {
        let Some(r) = reg.to_pixel_rect(width, height) else {
            continue;
        };
        let weight = f64::from(reg.confidence().clamp(0.0, 1.0)) * region_priority(reg.kind());
        if !(weight.is_finite() && weight > 0.0) {
            continue;
        }
        let x0 = (r.x as usize) / 16;
        let y0 = (r.y as usize) / 16;
        let x1 = ((r.x + r.width).saturating_sub(1) as usize) / 16;
        let y1 = ((r.y + r.height).saturating_sub(1) as usize) / 16;
        for mby in y0..=y1.min(mb_h - 1) {
            for mbx in x0..=x1.min(mb_w - 1) {
                let slot = &mut vals[mby * mb_w + mbx];
                if weight > *slot {
                    *slot = weight;
                }
            }
        }
    }
    let max_v = vals.iter().copied().fold(0.0f64, f64::max);
    if max_v > 0.0 {
        for v in &mut vals {
            *v = (*v / max_v).clamp(0.0, 1.0);
        }
    }
    Ok(Some(vals))
}

/// Build 1-pass spatial RDO guidance from [`PrecomputedCues`] (zero extra encode pass).
///
/// Higher-importance macroblocks receive lower `lambda` (spending more bits and
/// preserving fine detail / I4 modes) and a positive alpha bias (pulling them
/// toward higher `alpha`, which in VP8's SNS formula `c = c_base^(1 - amp*alpha)`
/// yields larger `c` and therefore a *lower* / finer quantizer index);
/// lower-importance macroblocks receive higher `lambda` and negative alpha bias
/// so overall file size stays balanced.
pub(crate) fn spatial_plan_from_cues(
    cues: &PrecomputedCues,
    width: u32,
    height: u32,
    strength: f32,
) -> EncodeResult<SpatialMbPlan> {
    let s = f64::from(strength.clamp(0.0, 1.0));
    if s <= 0.0 {
        return Ok(SpatialMbPlan::default());
    }
    let Some(vals) = per_mb_cue_importance(cues, width, height)? else {
        return Ok(SpatialMbPlan::default());
    };
    if vals.is_empty() {
        return Ok(SpatialMbPlan::default());
    }

    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let max_dev = vals
        .iter()
        .map(|&v| (v - mean).abs())
        .fold(0.0f64, f64::max);
    if max_dev < 1e-4 {
        return Ok(SpatialMbPlan::default());
    }

    let mut mb_lambda_scale = Vec::with_capacity(vals.len());
    let mut mb_alpha_bias = Vec::with_capacity(vals.len());

    // At strength = 1.0, delta = +0.5 -> lambda_scale ≈ 0.50x (128), alpha_bias = +24 (finer QP);
    // delta = -0.5 -> lambda_scale ≈ 2.0x (512), alpha_bias = -24 (coarser QP).
    const K_LAMBDA: f64 = 1.4;
    const K_ALPHA: f64 = 48.0;

    for &v in &vals {
        let delta = v - mean;
        let scale = (f64::from(LAMBDA_SCALE_ONE) * libm::exp(-K_LAMBDA * s * delta))
            .clamp(LAMBDA_SCALE_MIN, LAMBDA_SCALE_MAX);
        mb_lambda_scale.push(libm::round(scale) as u16);

        let bias = libm::round(K_ALPHA * s * delta).clamp(-48.0, 48.0) as i8;
        mb_alpha_bias.push(bias);
    }

    Ok(SpatialMbPlan {
        mb_lambda_scale,
        mb_alpha_bias: Some(mb_alpha_bias),
    })
}

/// Area-weighted RMS (`L_2`) intensive density over `rect` for non-additive
/// distortion density fields (`Butteraugli`, `CVVDP`, `Zensim`, etc.).
fn rms_rect_density(map: &MapView<'_>, rect: PixelRect) -> zenpsy_api::MetricResult<f64> {
    let mut sq_sum = 0.0f64;
    let covered = map.visit_rect_densities(rect, |area, d| {
        if d.is_finite() && d > 0.0 {
            sq_sum += (area as f64) * d * d;
        }
    })?;
    if covered == 0 {
        return zenpsy_api::fail(
            zenpsy_api::MetricError::new(ErrorKind::Degenerate)
                .with_message("map does not cover requested rect"),
        );
    }
    Ok(libm::sqrt(sq_sum / (covered as f64)))
}

/// Build closed-loop spatial RDO guidance from a pass-1 perceptual error [`MapView`]
/// (optionally weighted by [`PrecomputedCues`] via
/// [`MapView::cue_weighted_mean_rect_density`] and normalized by VP8's pass-1
/// macroblock DCT activity `mb_alphas`).
///
/// Uses contract-driven spatial pooling (`p = 1` area mean for
/// [`MapNormalization::AdditiveShare`] Euler shares such as SSIMULACRA2; `p = 2`
/// area-weighted RMS for intensive distortion [`MapNormalization::Density`]
/// fields such as Butteraugli, CVVDP, and Zensim), normalizes
/// [`ScoreScale::LinearEnergy`] (`d ∝ amp²`) onto the same degree-1 amplitude
/// scale as [`ScoreScale::PerceptualDistance`] (`d ∝ amp`) via `sqrt`, rejects
/// [`ScoreScale::Psychophysical`] fail-closed, and applies marginal
/// distortion-per-bit normalization (`log(d_i) - β · log(activity_i)`),
/// preserving VP8's native SNS segmentation instead of replacing it.
pub(crate) fn refine_spatial_plan_from_map(
    map: &MapView<'_>,
    cues: Option<&PrecomputedCues>,
    cue_strength: f32,
    width: u32,
    height: u32,
    num_segments: usize,
    strength: f32,
    mb_alphas: Option<&[u8]>,
) -> EncodeResult<SpatialMbPlan> {
    let s = f64::from(strength.clamp(0.0, 1.0));
    if s <= 0.0 {
        return Ok(SpatialMbPlan::default());
    }

    let is_linear_energy = match map.spec.scale() {
        ScoreScale::PerceptualDistance | ScoreScale::Unspecified => false,
        ScoreScale::LinearEnergy => true,
        ScoreScale::Psychophysical => {
            return Err(at!(EncodeError::Metric(
                "spatial RDO requires a PerceptualDistance or LinearEnergy map, not Psychophysical"
                    .into()
            )));
        }
        _ => {
            return Err(at!(EncodeError::Metric(
                "spatial RDO encountered unsupported map ScoreScale".into()
            )));
        }
    };

    let mb_w = (width as usize).div_ceil(16);
    let mb_h = (height as usize).div_ceil(16);
    let num_mb = mb_w * mb_h;
    if num_mb == 0 {
        return Ok(SpatialMbPlan::default());
    }

    // Use dense cue weighting when dimensions match; otherwise unweighted density
    // (or region-derived multiplicative boost if only SemanticRegions exist).
    let dense_cue: Option<CueView<'_>> = cues.and_then(|c| c.cues().next()).filter(|cue| {
        (cue.grid().input_width(), cue.grid().input_height())
            == (map.grid.input_width(), map.grid.input_height())
    });
    let cs = f64::from(cue_strength.clamp(0.0, 1.0));
    let region_boost = if dense_cue.is_none() {
        cues.and_then(|c| per_mb_cue_importance(c, width, height).ok().flatten())
    } else {
        None
    };

    let use_rms = !matches!(
        map.spec.map_normalization(),
        MapNormalization::AdditiveShare
    );

    let mut raw_densities = Vec::with_capacity(num_mb);
    let mut sum_d = 0.0f64;
    let mut covered = 0usize;
    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let rect = mb_rect(mbx, mby, width, height);
            let res = if let Some(ref cue) = dense_cue {
                map.cue_weighted_mean_rect_density(cue, rect, cs)
            } else if is_linear_energy {
                // For quadratic energy maps (`d ∝ amp²`), `sqrt(mean(d))` equals
                // `rms(amp)` identically for `Density` maps and preserves Euler
                // energy conservation for `AdditiveShare` maps before mapping to
                // degree-1 amplitude.
                map.mean_rect_density(rect)
            } else if use_rms {
                rms_rect_density(map, rect)
            } else {
                map.mean_rect_density(rect)
            };
            match res {
                Ok(mut d) => {
                    if !d.is_finite() || d < 0.0 {
                        d = 0.0;
                    } else if is_linear_energy {
                        d = libm::sqrt(d);
                    }
                    if let Some(ref rb) = region_boost {
                        let c = rb[mby * mb_w + mbx];
                        d *= (1.0 - cs) + cs * c;
                    }
                    raw_densities.push(Some(d));
                    sum_d += d;
                    covered += 1;
                }
                Err(e) if e.error().kind() == ErrorKind::Degenerate => {
                    raw_densities.push(None);
                }
                Err(e) => {
                    return Err(at!(EncodeError::Metric(format!("spatial map error: {e}"))));
                }
            }
        }
    }

    if covered == 0 {
        return Ok(SpatialMbPlan::default());
    }
    let mean_d = sum_d / (covered as f64);
    if mean_d <= 1e-12 {
        return Ok(SpatialMbPlan::default());
    }
    let eps = mean_d * 0.05;

    // Centered log(d_i) and centered log(activity_i) kept separate:
    // - Per-MB lambda uses full marginal bit-cost weighting (β_lambda = 1.0)
    // - Segment alpha bias uses half activity weighting (β_alpha = 0.5) since
    //   VP8's base `mb_alphas` already encodes activity once.
    const BETA_LAMBDA: f64 = 1.0;
    const BETA_ALPHA: f64 = 0.5;
    const K_MAP_LAMBDA: f64 = 0.75;
    const K_MAP_ALPHA: f64 = 36.0;

    let has_alphas = mb_alphas.is_some_and(|a| a.len() == num_mb);
    let mut log_d = Vec::with_capacity(num_mb);
    let mut log_d_sum = 0.0f64;
    let mut log_act = Vec::with_capacity(num_mb);
    let mut log_act_sum = 0.0f64;

    for (i, d_opt) in raw_densities.into_iter().enumerate() {
        let d = d_opt.unwrap_or(mean_d);
        let ld = libm::log((d + eps) / (mean_d + eps));
        log_d.push(ld);
        log_d_sum += ld;
        if has_alphas {
            let a = mb_alphas.unwrap()[i];
            let act = (256.0 - f64::from(a)).max(16.0);
            let la = libm::log(act);
            log_act.push(la);
            log_act_sum += la;
        }
    }
    let ld_mean = log_d_sum / (num_mb as f64);
    for ld in &mut log_d {
        *ld -= ld_mean;
    }
    if has_alphas {
        let la_mean = log_act_sum / (num_mb as f64);
        for la in &mut log_act {
            *la -= la_mean;
        }
    }

    let mut max_abs = 0.0f64;
    let mut mb_lambda_scale = Vec::with_capacity(num_mb);
    let mut mb_alpha_bias = if num_segments > 1 {
        Some(Vec::with_capacity(num_mb))
    } else {
        None
    };

    for i in 0..num_mb {
        let ld = log_d[i];
        let la = if has_alphas { log_act[i] } else { 0.0 };
        let lr_lam = ld - BETA_LAMBDA * la;
        let lr_alp = ld - BETA_ALPHA * la;
        let a = lr_lam.abs().max(lr_alp.abs());
        if a > max_abs {
            max_abs = a;
        }
        let scale = (f64::from(LAMBDA_SCALE_ONE) * libm::exp(-K_MAP_LAMBDA * s * lr_lam))
            .clamp(LAMBDA_SCALE_MIN, LAMBDA_SCALE_MAX);
        mb_lambda_scale.push(libm::round(scale) as u16);

        if let Some(ref mut bias) = mb_alpha_bias {
            // Positive alpha bias -> higher alpha -> finer VP8 QP under SNS
            let b = libm::round(K_MAP_ALPHA * s * lr_alp).clamp(-80.0, 80.0) as i8;
            bias.push(b);
        }
    }

    if max_abs < 1e-4 {
        return Ok(SpatialMbPlan::default());
    }

    Ok(SpatialMbPlan {
        mb_lambda_scale,
        mb_alpha_bias,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenpsy_api::cues::{CueKind, CueSpec, RegionKind, SemanticRegion};
    use zenpsy_api::{Direction, MapGrid, ScoreSpec};

    #[test]
    fn uniform_cues_produce_neutral_plan() {
        let spec = CueSpec::new(CueKind::Saliency);
        let vals = vec![0.5f32; 64 * 64];
        let cues = PrecomputedCues::new(64, 64)
            .with_cue_f32(spec, 64, 64, MapGrid::new(64, 64).unwrap(), vals)
            .unwrap();
        let plan = spatial_plan_from_cues(&cues, 64, 64, 1.0).unwrap();
        assert!(!plan.is_active());
    }

    #[test]
    fn high_cue_roi_gets_lower_lambda_and_positive_alpha_bias() {
        let spec = CueSpec::new(CueKind::Saliency);
        let mut vals = vec![0.1f32; 64 * 64];
        for y in 0..16 {
            for x in 0..16 {
                vals[y * 64 + x] = 1.0;
            }
        }
        let cues = PrecomputedCues::new(64, 64)
            .with_cue_f32(spec, 64, 64, MapGrid::new(64, 64).unwrap(), vals)
            .unwrap();
        let plan = spatial_plan_from_cues(&cues, 64, 64, 0.8).unwrap();
        assert!(plan.is_active());
        assert_eq!(plan.mb_lambda_scale.len(), 16);
        assert!(plan.mb_lambda_scale[0] < LAMBDA_SCALE_ONE);
        assert!(plan.mb_lambda_scale[15] > LAMBDA_SCALE_ONE);
        let bias = plan.mb_alpha_bias.as_ref().unwrap();
        assert!(bias[0] > 0);
        assert!(bias[15] < 0);
    }

    #[test]
    fn semantic_regions_fallback_works_without_dense_cue() {
        let reg =
            SemanticRegion::from_pixels(RegionKind::Face, [0.0, 0.0, 16.0, 16.0], 64, 64, 1.0)
                .unwrap();
        let cues = PrecomputedCues::new(64, 64).with_regions(vec![reg]);
        let plan = spatial_plan_from_cues(&cues, 64, 64, 0.8).unwrap();
        assert!(plan.is_active());
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[15]);
    }

    #[test]
    fn map_view_refines_lambda_and_alpha_bias_with_odd_dims_and_patch_grid() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower)
            .with_perfect(0.0)
            .with_map_normalization(MapNormalization::Density);
        // Odd image size 53x37 (4x3 = 12 MBs), 16x16 patch map grid (4x3 cells)
        let mut map_vals = vec![1.0f32; 4 * 3];
        map_vals[0] = 20.0;
        map_vals[1] = 15.0;
        let grid = MapGrid::new(53, 37)
            .unwrap()
            .with_cells(0, 0, 16, 16)
            .unwrap();
        let map = MapView::from_f32(&MAP_SPEC, &map_vals, 4, 3)
            .unwrap()
            .with_grid(grid);

        let plan = refine_spatial_plan_from_map(&map, None, 0.5, 53, 37, 4, 0.8, None).unwrap();
        assert!(plan.is_active());
        assert_eq!(plan.mb_lambda_scale.len(), 12);
        // High-error MB 0 gets lowest lambda and positive alpha bias (finer QP)
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[11]);
        let bias = plan.mb_alpha_bias.as_ref().unwrap();
        assert!(bias[0] > 0);
        assert!(bias[11] < 0);

        // Damped plan moves scales toward 256 and halves alpha bias magnitude
        let damped = plan.damped(0.5);
        assert!(damped.mb_lambda_scale[0] > plan.mb_lambda_scale[0]);
        assert!(damped.mb_lambda_scale[0] < LAMBDA_SCALE_ONE);
        assert!(damped.mb_alpha_bias.as_ref().unwrap()[0] < bias[0]);
        assert!(damped.mb_alpha_bias.as_ref().unwrap()[0] > 0);
    }

    #[test]
    fn additive_share_uses_area_mean_and_activity_normalization() {
        static SHARE_SPEC: ScoreSpec = ScoreSpec::new("ssim2.map", Direction::Lower)
            .with_perfect(0.0)
            .with_map_normalization(MapNormalization::AdditiveShare);
        let mut map_vals = vec![1.0e-4f32; 64 * 64];
        for y in 0..16 {
            for x in 0..16 {
                map_vals[y * 64 + x] = 8.0e-4;
            }
        }
        let map = MapView::from_f32(&SHARE_SPEC, &map_vals, 64, 64).unwrap();
        // Uniform mb_alphas -> pure map signal
        let uniform_alphas = [128u8; 16];
        let plan =
            refine_spatial_plan_from_map(&map, None, 0.5, 64, 64, 4, 0.8, Some(&uniform_alphas))
                .unwrap();
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[15]);
        assert!(plan.mb_alpha_bias.as_ref().unwrap()[0] > plan.mb_alpha_bias.as_ref().unwrap()[15]);

        // Equal error map, but MB 0 is smooth (alpha=220, cheap bits) vs MB 15 busy (alpha=30, costly)
        let flat_vals = vec![2.0e-4f32; 64 * 64];
        let flat_map = MapView::from_f32(&SHARE_SPEC, &flat_vals, 64, 64).unwrap();
        let mut alphas = [128u8; 16];
        alphas[0] = 220;
        alphas[15] = 30;
        let plan_act =
            refine_spatial_plan_from_map(&flat_map, None, 0.5, 64, 64, 4, 0.8, Some(&alphas))
                .unwrap();
        assert!(plan_act.mb_lambda_scale[0] < plan_act.mb_lambda_scale[15]);
    }

    #[test]
    fn map_view_respects_cue_weighting() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower).with_perfect(0.0);
        let map_vals = vec![5.0f32; 64 * 64];
        let map = MapView::from_f32(&MAP_SPEC, &map_vals, 64, 64).unwrap();

        let cue_spec = CueSpec::new(CueKind::Saliency);
        let mut cue_vals = vec![0.05f32; 64 * 64];
        for y in 0..16 {
            for x in 0..16 {
                cue_vals[y * 64 + x] = 1.0;
            }
        }
        let cues = PrecomputedCues::new(64, 64)
            .with_cue_f32(cue_spec, 64, 64, MapGrid::new(64, 64).unwrap(), cue_vals)
            .unwrap();

        let plan =
            refine_spatial_plan_from_map(&map, Some(&cues), 1.0, 64, 64, 4, 0.8, None).unwrap();
        assert!(plan.is_active());
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[15]);
        assert!(plan.mb_alpha_bias.as_ref().unwrap()[0] > 0);
    }

    #[test]
    fn cropped_interior_map_fills_uncovered_border_mbs_neutrally() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower).with_perfect(0.0);
        let mut map_vals = vec![1.0f32; 2 * 2];
        map_vals[0] = 16.0;
        let grid = MapGrid::new(64, 64)
            .unwrap()
            .with_cells(16, 16, 16, 16)
            .unwrap();
        let map = MapView::from_f32(&MAP_SPEC, &map_vals, 2, 2)
            .unwrap()
            .with_grid(grid);

        let plan = refine_spatial_plan_from_map(&map, None, 0.5, 64, 64, 4, 0.8, None).unwrap();
        assert!(plan.is_active());
        assert!(plan.mb_lambda_scale[5] < plan.mb_lambda_scale[10]);
        assert!(plan.mb_lambda_scale[5] < plan.mb_lambda_scale[0]);
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[10]);
    }

    #[test]
    fn score_scale_linear_energy_matches_perceptual_distance_and_rejects_psychophysical() {
        static PD_SPEC: ScoreSpec = ScoreSpec::new("pd.map", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance)
            .with_map_normalization(MapNormalization::Density);
        static EN_SPEC: ScoreSpec = ScoreSpec::new("en.map", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy)
            .with_map_normalization(MapNormalization::Density);
        static PSY_SPEC: ScoreSpec = ScoreSpec::new("psy.map", Direction::Higher)
            .with_perfect(100.0)
            .with_scale(ScoreScale::Psychophysical)
            .with_map_normalization(MapNormalization::Density);

        let (w, h) = (32u32, 32u32);
        let mut amp_vals = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                amp_vals[y * (w as usize) + x] = 0.5 + ((x * 5 + y * 3) % 19) as f32 * 0.2;
            }
        }
        let energy_vals: Vec<f32> = amp_vals.iter().map(|&a| a * a).collect();

        let pd_map = MapView::from_f32(&PD_SPEC, &amp_vals, w, h).unwrap();
        let en_map = MapView::from_f32(&EN_SPEC, &energy_vals, w, h).unwrap();
        let psy_map = MapView::from_f32(&PSY_SPEC, &amp_vals, w, h).unwrap();

        let plan_pd = refine_spatial_plan_from_map(&pd_map, None, 0.0, w, h, 4, 0.8, None).unwrap();
        let plan_en = refine_spatial_plan_from_map(&en_map, None, 0.0, w, h, 4, 0.8, None).unwrap();
        assert_eq!(plan_pd.mb_lambda_scale, plan_en.mb_lambda_scale);
        assert_eq!(plan_pd.mb_alpha_bias, plan_en.mb_alpha_bias);

        let err = refine_spatial_plan_from_map(&psy_map, None, 0.0, w, h, 4, 0.8, None)
            .expect_err("Psychophysical map must fail closed");
        assert!(matches!(err.error(), EncodeError::Metric(_)));
    }
}
