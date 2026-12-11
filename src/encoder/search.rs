//! Unified bracketed search solvers and progress scaling for target-mode encoding.
//!
//! Shared across:
//! - VP8 `target_size` (log-byte secant/bisection)
//! - VP8 `target_psnr` (PSNR dB secant/bisection)
//! - VP8L `target_size` (6-band `near_lossless` heuristic + binary search)
//! - Pluggable `zenpsy-api` perceptual targeting (`PsyTarget`)

use crate::encoder::api::EncodeProgress;

/// Discrete VP8L `near_lossless` quantization bands (`limit_bits = 5..=0`).
///
/// VP8L's near-lossless quantizer maps `0..=100` to 6 power-of-two shift bands
/// via `5 - quality / 20`, so these 6 values cover every distinct VP8L output.
pub(crate) const VP8L_NEAR_LOSSLESS_BANDS: [u8; 6] = [0, 20, 40, 60, 80, 100];

/// Return the slice of [`VP8L_NEAR_LOSSLESS_BANDS`] at or below `ceiling`.
#[inline]
pub(crate) fn vp8l_near_lossless_bands(ceiling: u8) -> &'static [u8] {
    let count = VP8L_NEAR_LOSSLESS_BANDS
        .iter()
        .take_while(|&&b| b <= ceiling)
        .count()
        .max(1);
    &VP8L_NEAR_LOSSLESS_BANDS[..count]
}

/// Heuristic starting band index inside `bands` for VP8L `target_size` search,
/// derived from the target bits-per-pixel budget.
#[inline]
pub(crate) fn vp8l_near_lossless_heuristic(
    target_bytes: u32,
    pixels: u64,
    has_alpha: bool,
    band_count: usize,
) -> usize {
    let max_idx = band_count.saturating_sub(1);
    if max_idx == 0 {
        return 0;
    }
    let raw_bpp = (f64::from(target_bytes) * 8.0) / (pixels.max(1) as f64);
    let eff_bpp = if has_alpha { raw_bpp / 1.25 } else { raw_bpp };
    let guess = if eff_bpp >= 5.5 {
        5
    } else if eff_bpp >= 3.5 {
        4
    } else if eff_bpp >= 2.2 {
        3
    } else if eff_bpp >= 1.3 {
        2
    } else if eff_bpp >= 0.7 {
        1
    } else {
        0
    };
    guess.min(max_idx)
}

/// Safeguarded bracketed secant + bisection solver for monotonically increasing
/// `f(q)` over `[min_q, max_q]` targeting `target` within `[target - lower_tol, target + upper_tol]`.
///
/// Guarantees:
/// - Once both lower (`f(q) < target`) and upper (`f(q) >= target`) brackets exist,
///   every proposal stays strictly inside `[lo + 0.15*span, hi - 0.15*span]` so the
///   bracket provably shrinks even on non-linear or flat-plateau curves.
/// - Never proposes the same snapped quality twice.
#[derive(Clone, Debug)]
pub(crate) struct BracketedSearch {
    min_q: f32,
    max_q: f32,
    step: f32,
    target: f64,
    lower_tol: f64,
    upper_tol: f64,
    max_passes: u8,
    initial_step_scale: f64,
    passes: u8,
    /// Highest quality observed strictly below `target`.
    lo: Option<(f32, f64)>,
    /// Lowest quality observed at or above `target`.
    hi: Option<(f32, f64)>,
    /// Effective residual weight on `lo`/`hi` for Illinois regula-falsi damping
    /// (prevents one-sided linear crawling on convex curves like WebP quality).
    lo_weight: f64,
    hi_weight: f64,
    /// Last bracket side updated: `-1` = `lo`, `+1` = `hi`, `0` = none.
    last_side: i8,
    /// Most recent `(q, value)` sample for unbracketed secant extrapolation.
    prev: Option<(f32, f64)>,
    /// Previously evaluated `(q, value)` before `prev`.
    prev2: Option<(f32, f64)>,
}

impl BracketedSearch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        min_q: f32,
        max_q: f32,
        step: f32,
        target: f64,
        lower_tol: f64,
        upper_tol: f64,
        max_passes: u8,
        initial_step_scale: f64,
    ) -> Self {
        let (min_q, max_q) = if min_q <= max_q {
            (min_q, max_q)
        } else {
            (max_q, min_q)
        };
        Self {
            min_q,
            max_q,
            step: step.max(1.0 / 64.0),
            target,
            lower_tol: lower_tol.max(0.0),
            upper_tol: upper_tol.max(0.0),
            max_passes: max_passes.max(1),
            initial_step_scale: initial_step_scale.max(0.1),
            passes: 0,
            lo: None,
            hi: None,
            lo_weight: 1.0,
            hi_weight: 1.0,
            last_side: 0,
            prev: None,
            prev2: None,
        }
    }

    #[inline]
    pub(crate) fn snap(&self, q: f32) -> f32 {
        (libm::roundf(q / self.step) * self.step).clamp(self.min_q, self.max_q)
    }

    #[inline]
    pub(crate) fn in_band(&self, value: f64) -> bool {
        value >= self.target - self.lower_tol && value <= self.target + self.upper_tol
    }

    /// Tighten the upper quality ceiling (e.g., when a candidate exceeded `max_bytes`).
    ///
    /// Returns the next valid quality below the tightened ceiling, or `None` if no
    /// lower quality remains or the pass budget is exhausted.
    pub(crate) fn reject_above(&mut self, q: f32) -> Option<f32> {
        self.passes = self.passes.saturating_add(1);
        let new_max = self.snap(q - self.step);
        if q <= self.min_q + self.step * 0.5 || new_max < self.min_q {
            self.max_q = self.min_q;
            return None;
        }
        if new_max < self.max_q {
            self.max_q = new_max;
        }
        if self.hi.is_some_and(|(hq, _)| hq > self.max_q) {
            self.hi = None;
        }
        if self.passes >= self.max_passes {
            return None;
        }
        if let Some((lq, _)) = self.lo {
            if lq < self.max_q - self.step * 0.5 {
                let mid = self.snap(lq + (self.max_q - lq) * 0.5);
                if mid > lq + self.step * 0.5 && mid <= self.max_q {
                    return Some(mid);
                }
            }
            if self.max_q > lq + self.step * 0.5 {
                return Some(self.max_q);
            }
            return None;
        }
        // No lower bound yet: step down aggressively to get under budget quickly.
        let down = ((self.max_q - self.min_q) * 0.35).max(self.step);
        let candidate = self.snap((self.max_q - down).max(self.min_q));
        Some(candidate)
    }

    /// Record a completed trial `(q, value)` and return the next quality to try,
    /// or `None` if converged, bracket-exhausted, or pass budget reached.
    pub(crate) fn next_q(&mut self, q: f32, value: f64) -> Option<f32> {
        self.passes = self.passes.saturating_add(1);
        self.prev2 = self.prev;
        self.prev = Some((q, value));

        if value < self.target {
            if self.lo.is_none_or(|(lq, _)| q >= lq) {
                self.lo = Some((q, value));
                self.lo_weight = 1.0;
                if self.last_side == -1 {
                    self.hi_weight *= 0.5;
                }
                self.last_side = -1;
            }
        } else if self.hi.is_none_or(|(hq, _)| q <= hq) {
            self.hi = Some((q, value));
            self.hi_weight = 1.0;
            if self.last_side == 1 {
                self.lo_weight *= 0.5;
            }
            self.last_side = 1;
        }

        if self.passes >= self.max_passes || self.in_band(value) {
            return None;
        }

        let eps = self.step * 0.5;
        let raw_next = match (self.lo, self.hi) {
            (Some((lq, lv)), Some((hq, hv))) => {
                let span = hq - lq;
                if span <= self.step + 1e-6 {
                    return None;
                }
                let fl = (lv - self.target) * self.lo_weight;
                let fh = (hv - self.target) * self.hi_weight;
                let denom = fh - fl;
                let t = if denom.abs() > 1e-12 {
                    (-fl / denom).clamp(0.15, 0.85)
                } else {
                    0.5
                };
                let candidate = self.snap(lq + (t as f32) * span);
                if candidate <= lq + eps || candidate >= hq - eps {
                    // Grid snap collapsed onto an endpoint; bisect strictly inside.
                    let mid = self.snap(lq + span * 0.5);
                    if mid <= lq + eps || mid >= hq - eps {
                        return None;
                    }
                    mid
                } else {
                    candidate
                }
            }
            (Some((lq, lv)), None) => {
                if lq >= self.max_q - eps {
                    return None;
                }
                let step_up = self
                    .extrapolated_step(lq, lv, true)
                    .unwrap_or_else(|| {
                        ((self.target - lv) * self.initial_step_scale)
                            .clamp(f64::from(self.step), 30.0)
                    })
                    .max(f64::from(self.step));
                let candidate = self.snap((lq + step_up as f32).min(self.max_q));
                if candidate <= lq + eps {
                    self.snap((lq + self.step).min(self.max_q))
                } else {
                    candidate
                }
            }
            (None, Some((hq, hv))) => {
                if hq <= self.min_q + eps {
                    return None;
                }
                let step_down = self
                    .extrapolated_step(hq, hv, false)
                    .unwrap_or_else(|| {
                        ((hv - self.target) * self.initial_step_scale)
                            .clamp(f64::from(self.step), 30.0)
                    })
                    .max(f64::from(self.step));
                let candidate = self.snap((hq - step_down as f32).max(self.min_q));
                if candidate >= hq - eps {
                    self.snap((hq - self.step).max(self.min_q))
                } else {
                    candidate
                }
            }
            (None, None) => return None,
        };

        if (raw_next - q).abs() < eps {
            None
        } else {
            Some(raw_next)
        }
    }

    /// Estimate step magnitude via secant through the last two samples when
    /// moving in the expected monotonic direction.
    fn extrapolated_step(&self, cur_q: f32, cur_v: f64, going_up: bool) -> Option<f64> {
        let (p2_q, p2_v) = self.prev2?;
        let dq = f64::from(cur_q - p2_q);
        let dv = cur_v - p2_v;
        if dq.abs() < 1e-6 {
            return None;
        }
        let slope = dv / dq;
        // Require positive monotonic slope so noise never sends extrapolation backwards.
        if slope <= 1e-9 {
            return None;
        }
        let raw_delta = (self.target - cur_v) / slope;
        let mag = if going_up { raw_delta } else { -raw_delta };
        if mag > 0.0 && mag.is_finite() {
            Some(mag.clamp(f64::from(self.step), 35.0))
        } else {
            None
        }
    }
}

/// Maps a sub-pass's `0..=100` percent reports into a monotonic slice
/// `[start_pct, end_pct]` of an outer [`EncodeProgress`], preventing multi-pass
/// searches from hitting 100% on pass 1 and stalling.
pub(crate) struct ScaledProgress<'a> {
    inner: &'a dyn EncodeProgress,
    start_pct: u8,
    span_pct: u8,
}

impl<'a> ScaledProgress<'a> {
    #[inline]
    pub(crate) fn new(inner: &'a dyn EncodeProgress, start_pct: u8, end_pct: u8) -> Self {
        let start = start_pct.min(99);
        let end = end_pct.clamp(start, 99);
        Self {
            inner,
            start_pct: start,
            span_pct: end - start,
        }
    }

    /// Partition `0..99` evenly across `total` passes and return the slice for `pass`.
    #[inline]
    pub(crate) fn for_pass(inner: &'a dyn EncodeProgress, pass: usize, total: usize) -> Self {
        let total = total.max(1);
        let pass = pass.min(total - 1);
        let start = ((pass * 99) / total) as u8;
        let end = (((pass + 1) * 99) / total).min(99) as u8;
        Self::new(inner, start, end)
    }
}

impl EncodeProgress for ScaledProgress<'_> {
    fn on_progress(&self, percent: u8) -> Result<(), enough::StopReason> {
        let clamped = u16::from(percent.min(100));
        let mapped = u16::from(self.start_pct) + (clamped * u16::from(self.span_pct)) / 100;
        self.inner.on_progress((mapped as u8).min(99))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bracketed_search_converges_fast_on_exponential_size_curve() {
        // Synthetic exponential byte-size curve: size(q) = 5000 * exp(0.03 * q).
        // Target = 25_000 bytes => ln(5) / 0.03 ≈ 53.65.
        let target = libm::log(25_000.0);
        let mut s = BracketedSearch::new(1.0, 100.0, 1.0, target, 0.015, 0.015, 8, 25.0);
        let mut q = 75.0f32;
        let mut best_q = q;
        let mut best_err = f64::MAX;
        loop {
            let val = libm::log(5_000.0 * libm::exp(0.03 * f64::from(q)));
            let err = (val - target).abs();
            if err < best_err {
                best_err = err;
                best_q = q;
            }
            match s.next_q(q, val) {
                Some(next) => q = next,
                None => break,
            }
        }
        assert!((best_q - 54.0).abs() <= 1.0, "best_q={best_q}");
        assert!(s.passes <= 4, "expected <=4 passes, got {}", s.passes);
    }

    #[test]
    fn bracketed_search_handles_plateau_without_oscillating() {
        // Flat saturation plateau above q=60.
        let mut s = BracketedSearch::new(1.0, 100.0, 1.0, 80.0, 0.5, 0.5, 10, 2.0);
        let mut q = 95.0f32;
        let mut seen = alloc::vec::Vec::new();
        loop {
            assert!(!seen.contains(&(q as u8)), "repeated quality {q}");
            seen.push(q as u8);
            let val = if q >= 60.0 { 95.0 } else { f64::from(q) * 1.5 };
            match s.next_q(q, val) {
                Some(next) => q = next,
                None => break,
            }
        }
        assert!((q - 53.0).abs() <= 2.0, "ended at q={q}");
    }

    #[test]
    fn vp8l_heuristic_monotonic_with_bpp() {
        let pixels = 512 * 512;
        let mut prev = 0usize;
        for kb in [10u32, 30, 50, 80, 130, 220] {
            let idx = vp8l_near_lossless_heuristic(kb * 1024, pixels, false, 6);
            assert!(idx >= prev);
            prev = idx;
        }
        assert_eq!(prev, 5);
    }
}
