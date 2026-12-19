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
//! 2. **4-segment re-partitioning & QP deltas (`segment_map_override`,
//!    `segment_quant_overrides`)**: allocates VP8's finest quantizer segment to
//!    the highest perceptual-error / highest-importance macroblocks and coarser
//!    segments to well-masked or low-error regions, keeping frame-average QP
//!    balanced.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use whereat::at;
use zenpixels::PixelRect;
use zenpsy_api::cues::{CueEvaluation, CueView, PrecomputedCues, RegionKind};
use zenpsy_api::{ErrorKind, MapView};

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
    /// Optional per-MB alpha bias (`-64..=64`) added before k-means segment
    /// assignment on 1-pass cue-guided encodes (negative = finer QP segment).
    pub(crate) mb_alpha_bias: Option<Vec<i8>>,
    /// Optional explicit per-MB segment assignment (`0..num_segments`) for
    /// 2-pass closed-loop `MapView` spatial RDO.
    pub(crate) segment_map_override: Option<Vec<u8>>,
    /// Optional per-segment QP deltas applied after SNS setup.
    pub(crate) segment_quant_overrides: Option<[i8; 4]>,
}

impl SpatialMbPlan {
    /// Returns true if this plan carries any active modulation.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.mb_lambda_scale.is_empty()
            || self.mb_alpha_bias.is_some()
            || self.segment_map_override.is_some()
            || self.segment_quant_overrides.is_some()
    }
}

/// Macroblock pixel rectangle clamped to the active image dimensions.
#[inline]
fn mb_rect(mbx: usize, mby: usize, width: u32, height: u32) -> PixelRect {
    let x = (mbx as u32) * 16;
    let y = (mby as u32) * 16;
    let w = 16u32.min(width.saturating_sub(x)).max(1);
    let h = 16u32.min(height.saturating_sub(y)).max(1);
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
        segment_map_override: None,
        segment_quant_overrides: None,
    })
}

/// Build closed-loop spatial RDO guidance from a pass-1 perceptual error [`MapView`]
/// (optionally weighted by [`PrecomputedCues`] via
/// [`MapView::cue_weighted_mean_rect_density`]).
///
/// Produces:
/// - `mb_lambda_scale`: per-MB lambda multiplier inversely proportional to local
///   perceptual error density relative to frame mean.
/// - `segment_map_override` + `segment_quant_overrides` (when `num_segments > 1`):
///   partitions macroblocks into `num_segments` error-density buckets (segment 0 =
///   highest error density / finest QP; segment `N-1` = lowest error density /
///   coarsest QP) with mean-neutral QP deltas.
pub(crate) fn refine_spatial_plan_from_map(
    map: &MapView<'_>,
    cues: Option<&PrecomputedCues>,
    cue_strength: f32,
    width: u32,
    height: u32,
    num_segments: usize,
    strength: f32,
) -> EncodeResult<SpatialMbPlan> {
    let s = f64::from(strength.clamp(0.0, 1.0));
    if s <= 0.0 {
        return Ok(SpatialMbPlan::default());
    }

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

    let mut raw_densities = Vec::with_capacity(num_mb);
    let mut sum_d = 0.0f64;
    let mut covered = 0usize;
    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let rect = mb_rect(mbx, mby, width, height);
            let res = if let Some(ref cue) = dense_cue {
                map.cue_weighted_mean_rect_density(cue, rect, cs)
            } else {
                map.mean_rect_density(rect)
            };
            match res {
                Ok(mut d) => {
                    if !d.is_finite() || d < 0.0 {
                        d = 0.0;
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
    if mean_d <= 1e-9 {
        return Ok(SpatialMbPlan::default());
    }
    let densities: Vec<f64> = raw_densities
        .into_iter()
        .map(|d| d.unwrap_or(mean_d))
        .collect();
    let eps = mean_d * 0.05;

    // Log-ratio of each MB's error density vs frame mean, centered to zero mean.
    let mut log_ratios = Vec::with_capacity(num_mb);
    let mut log_sum = 0.0f64;
    for &d in &densities {
        let lr = libm::log((d + eps) / (mean_d + eps));
        log_ratios.push(lr);
        log_sum += lr;
    }
    let log_mean = log_sum / (num_mb as f64);
    let mut max_abs = 0.0f64;
    for lr in &mut log_ratios {
        *lr -= log_mean;
        let a = lr.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-4 {
        return Ok(SpatialMbPlan::default());
    }

    // 1. Per-MB lambda scale (high error -> lower lambda -> keep detail)
    const K_MAP_LAMBDA: f64 = 0.75;
    let mut mb_lambda_scale = Vec::with_capacity(num_mb);
    for &lr in &log_ratios {
        let scale = (f64::from(LAMBDA_SCALE_ONE) * libm::exp(-K_MAP_LAMBDA * s * lr))
            .clamp(LAMBDA_SCALE_MIN, LAMBDA_SCALE_MAX);
        mb_lambda_scale.push(libm::round(scale) as u16);
    }

    // 2. Spatial 4-segment partition + mean-neutral QP deltas when multi-segment
    let eff_segs = num_segments.clamp(1, 4);
    let (segment_map_override, segment_quant_overrides) = if eff_segs > 1 && num_mb >= eff_segs {
        // Rank MBs by descending error density so segment 0 = highest error (finest QP).
        let mut order: Vec<usize> = (0..num_mb).collect();
        order.sort_by(|&a, &b| {
            densities[b]
                .total_cmp(&densities[a])
                .then_with(|| a.cmp(&b))
        });

        let mut seg_map = vec![0u8; num_mb];
        for (rank, &mb_idx) in order.iter().enumerate() {
            let seg = (rank * eff_segs) / num_mb;
            seg_map[mb_idx] = seg.min(eff_segs - 1) as u8;
        }

        // Scale QP spread gently with actual error contrast (max +/- 10 at strength=1.0).
        let spread = (max_abs.min(2.0) * 0.5) * s;
        let max_delta = libm::round(10.0 * spread).clamp(0.0, 10.0);
        let mut deltas = [0i8; 4];
        if max_delta >= 1.0 {
            let denom = (eff_segs - 1) as f64;
            for (seg, slot) in deltas.iter_mut().enumerate().take(eff_segs) {
                // seg 0 -> -max_delta (finer), seg N-1 -> +max_delta (coarser)
                let t = 2.0 * (seg as f64 / denom) - 1.0;
                *slot = libm::round(t * max_delta).clamp(-12.0, 12.0) as i8;
            }
        }
        (Some(seg_map), Some(deltas))
    } else {
        (None, None)
    };

    Ok(SpatialMbPlan {
        mb_lambda_scale,
        mb_alpha_bias: None,
        segment_map_override,
        segment_quant_overrides,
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
        // 64x64 image (4x4 MBs); top-left 16x16 MB has saliency 1.0, rest 0.1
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
        // MB 0 (ROI) has lower lambda scale and positive alpha bias (finer QP) vs background MB 15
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
    fn map_view_refines_lambda_and_segments_with_odd_dims_and_patch_grid() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower).with_perfect(0.0);
        // Odd image size 53x37 (4x3 = 12 MBs), 16x16 patch map grid (4x3 cells)
        let mut map_vals = vec![1.0f32; 4 * 3];
        map_vals[0] = 20.0; // top-left MB has high perceptual error
        map_vals[1] = 15.0;
        let grid = MapGrid::new(53, 37)
            .unwrap()
            .with_cells(0, 0, 16, 16)
            .unwrap();
        let map = MapView::from_f32(&MAP_SPEC, &map_vals, 4, 3)
            .unwrap()
            .with_grid(grid);

        let plan = refine_spatial_plan_from_map(&map, None, 0.5, 53, 37, 4, 0.8).unwrap();
        assert!(plan.is_active());
        assert_eq!(plan.mb_lambda_scale.len(), 12);
        // High-error MB 0 gets lowest lambda and segment 0 (finest QP)
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[11]);
        let seg_map = plan.segment_map_override.as_ref().unwrap();
        assert_eq!(seg_map[0], 0);
        assert_eq!(seg_map[11], 3);
        let deltas = plan.segment_quant_overrides.unwrap();
        assert!(deltas[0] < 0);
        assert!(deltas[3] > 0);
    }

    #[test]
    fn map_view_respects_cue_weighting() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower).with_perfect(0.0);
        // Uniform error map = 5.0 everywhere, but cue highlights MB 0 (1.0) vs rest (0.05)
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

        let plan = refine_spatial_plan_from_map(&map, Some(&cues), 1.0, 64, 64, 4, 0.8).unwrap();
        assert!(plan.is_active());
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[15]);
        assert_eq!(plan.segment_map_override.as_ref().unwrap()[0], 0);
    }

    #[test]
    fn cropped_interior_map_fills_uncovered_border_mbs_neutrally() {
        static MAP_SPEC: ScoreSpec = ScoreSpec::new("err.map", Direction::Lower).with_perfect(0.0);
        // 64x64 image (4x4 MBs), map only covers the interior 32x32 pixels at (16, 16)
        let mut map_vals = vec![1.0f32; 2 * 2];
        map_vals[0] = 16.0; // interior MB (1, 1) has high error
        let grid = MapGrid::new(64, 64)
            .unwrap()
            .with_cells(16, 16, 16, 16)
            .unwrap();
        let map = MapView::from_f32(&MAP_SPEC, &map_vals, 2, 2)
            .unwrap()
            .with_grid(grid);

        let plan = refine_spatial_plan_from_map(&map, None, 0.5, 64, 64, 4, 0.8).unwrap();
        assert!(plan.is_active());
        // Interior high-error MB (1,1) = idx 5 gets lowest lambda; interior low-error MB (2,2) = idx 10 gets higher lambda
        assert!(plan.mb_lambda_scale[5] < plan.mb_lambda_scale[10]);
        // Uncovered border MB (0,0) = idx 0 stays between the two
        assert!(plan.mb_lambda_scale[5] < plan.mb_lambda_scale[0]);
        assert!(plan.mb_lambda_scale[0] < plan.mb_lambda_scale[10]);
    }
}
