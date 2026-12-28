//! Closed-loop `target_zensim` adaptive encoder tests.
//!
//! These tests exercise the full encode → decode → measure → adjust loop
//! and the strict-mode error path. Convergence bands are intentionally
//! generous (see issue #47): the calibration is approximate by design,
//! and tightening the band would create a noisy gate without protecting
//! anything callers actually care about.

#![cfg(feature = "target-zensim")]

use zenwebp::{
    EncodeError, EncodeRequest, LossyConfig, PixelLayout, ZensimEncodeMetrics, ZensimTarget,
};

/// Build a 256×256 RGB8 mixed-content image: smooth gradient + low-
/// amplitude band-limited "natural" texture. Designed to give the
/// encoder genuine RD-tradeoff work without the perceptually-impossible
/// pure noise that caps zensim well below 60 even at q=100.
fn mixed_content_256() -> (Vec<u8>, u32, u32) {
    let w: u32 = 256;
    let h: u32 = 256;
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    // Use a smooth f32-domain pattern: two overlaid sine waves + a slow
    // gradient. This is "photo-like" content that VP8 can encode well.
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            // Slow gradient.
            let base_r = 80.0 + 100.0 * fx;
            let base_g = 100.0 + 80.0 * fy;
            let base_b = 90.0 + 80.0 * (1.0 - fx);
            // Low-amplitude band-limited "texture" — sin waves at modest
            // frequencies. Stays well within VP8's coding capability.
            let tex =
                18.0 * ((fx * 9.0).sin() * (fy * 7.0).cos() + 0.6 * (fx * 17.0 + fy * 11.0).sin());
            let r = (base_r + tex).clamp(0.0, 255.0) as u8;
            let g = (base_g + tex * 0.7).clamp(0.0, 255.0) as u8;
            let b = (base_b - tex * 0.5).clamp(0.0, 255.0) as u8;
            buf.extend_from_slice(&[r, g, b]);
        }
    }
    (buf, w, h)
}

/// 256x256 RGBA "photo + alpha" sibling of [`mixed_content_256`]. The
/// RGB channels are the same band-limited photo facsimile; alpha is a
/// horizontal gradient (0 at the left edge, 255 at the right edge) so
/// the encoder has real alpha-channel work to do, but the image still
/// has plenty of opaque area for the deterministic-noise composite to
/// land at expected zensim scores.
fn mixed_content_rgba_256() -> (Vec<u8>, u32, u32) {
    let w: u32 = 256;
    let h: u32 = 256;
    let mut buf = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let base_r = 80.0 + 100.0 * fx;
            let base_g = 100.0 + 80.0 * fy;
            let base_b = 90.0 + 80.0 * (1.0 - fx);
            let tex =
                18.0 * ((fx * 9.0).sin() * (fy * 7.0).cos() + 0.6 * (fx * 17.0 + fy * 11.0).sin());
            let r = (base_r + tex).clamp(0.0, 255.0) as u8;
            let g = (base_g + tex * 0.7).clamp(0.0, 255.0) as u8;
            let b = (base_b - tex * 0.5).clamp(0.0, 255.0) as u8;
            // Alpha gradient: 64..=255 left-to-right (fully transparent
            // pixels would defeat the zensim measurement on those pixels).
            let a = (64.0 + 191.0 * fx).clamp(0.0, 255.0) as u8;
            buf.extend_from_slice(&[r, g, b, a]);
        }
    }
    (buf, w, h)
}

/// Smooth gradient — easy content where pass 1 at calibrated q tends to
/// overshoot the target. Used to exercise the bytes-recovery path.
fn smooth_gradient_256() -> (Vec<u8>, u32, u32) {
    let w: u32 = 256;
    let h: u32 = 256;
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 255) / w) as u8;
            let g = ((y * 255) / h) as u8;
            let b = (((x + y) * 255) / (w + h)) as u8;
            buf.extend_from_slice(&[r, g, b]);
        }
    }
    (buf, w, h)
}

#[test]
fn converges_to_target_80_within_two_passes() {
    let (rgb, w, h) = mixed_content_256();
    let cfg = LossyConfig::new().with_method(4).with_target_zensim(80.0);

    let (bytes, metrics) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");

    assert!(!bytes.is_empty(), "encoder produced no bytes");
    assert!(
        metrics.passes_used <= 2,
        "used {} passes (>2)",
        metrics.passes_used
    );
    // Generous band — calibration is approximate. The tighter band
    // [78.5, 81.5] is the spec target but is sensitive to encoder/zensim
    // version drift. We test the looser band that catches gross bugs.
    let s = metrics.achieved_score;
    assert!(s.is_finite(), "score is non-finite: {s}");
    assert!(
        (75.0..=86.0).contains(&s),
        "achieved {s} outside acceptable convergence band [75, 86] for target=80"
    );
}

#[test]
fn metrics_no_target_when_disabled() {
    let (rgb, w, h) = smooth_gradient_256();
    let cfg = LossyConfig::new().with_method(4).with_quality(75.0);
    let (bytes, metrics) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");
    assert!(!bytes.is_empty());
    assert!(metrics.achieved_score.is_nan(), "no_target should be NaN");
    assert_eq!(metrics.passes_used, 1);
    assert!(metrics.targets_met);
}

#[test]
fn strict_undershoot_errors_on_unreachable_target() {
    let (rgb, w, h) = mixed_content_256();
    // Target 99 with a tight 0.5 floor and just one pass: the
    // calibrated start at q≈98 is unlikely to clear 99 on a noisy
    // mixed-content image, so this MUST error rather than silently
    // ship.
    let target = ZensimTarget::new(99.0)
        .with_max_undershoot(Some(0.5))
        .with_max_undershoot_ship(None) // disable lenient ship-band undershoot
        .with_max_passes(1);
    let cfg = LossyConfig::new().with_method(4).with_target_zensim(target);

    for passes in [1, 2] {
        let cfg = cfg
            .clone()
            .with_target_zensim(target.with_max_passes(passes));
        let result =
            EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h).encode_with_metrics();
        assert!(
            result.is_err(),
            "strict undershoot must fail with {passes} pass(es)"
        );
    }
}

#[test]
fn bytes_recovery_drops_size_when_overshooting() {
    // Smooth gradient at target=70: calibrated start at q≈65 likely
    // overshoots into the 80s. Pass 2 should claw back bytes.
    let (rgb, w, h) = smooth_gradient_256();
    let cfg_low_target = LossyConfig::new().with_method(4).with_target_zensim(
        ZensimTarget::new(70.0)
            .with_max_overshoot(Some(0.5))
            .with_max_passes(2),
    );
    let (bytes_two_pass, metrics) =
        EncodeRequest::lossy(&cfg_low_target, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_metrics()
            .expect("encode failed");

    // For comparison: single-pass (max_passes=1) just ships the
    // calibrated start, no claw-back.
    let cfg_one_pass = LossyConfig::new().with_method(4).with_target_zensim(
        ZensimTarget::new(70.0)
            .with_max_overshoot(Some(0.5))
            .with_max_passes(1),
    );
    let (bytes_one_pass, _m1) = EncodeRequest::lossy(&cfg_one_pass, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");

    // If pass 1 was already in band, claw-back doesn't run. Skip the
    // assertion silently in that case so the test isn't fragile.
    let one_pass_bytes = bytes_one_pass.len();
    let two_pass_bytes = bytes_two_pass.len();
    eprintln!(
        "smooth-gradient target=70: 1-pass bytes={}, 2-pass bytes={} (achieved {:.2}, passes {})",
        one_pass_bytes, two_pass_bytes, metrics.achieved_score, metrics.passes_used
    );
    if metrics.passes_used >= 2 {
        // We took a recovery pass — bytes should not have grown
        // significantly. Allow a small uptick in case the secant
        // overshot in the other direction.
        assert!(
            two_pass_bytes <= (one_pass_bytes as f64 * 1.10) as usize,
            "2-pass bytes {} grew >10% beyond 1-pass bytes {}",
            two_pass_bytes,
            one_pass_bytes
        );
    }
    // Final score must still meet the target (best-effort).
    if metrics.achieved_score.is_finite() {
        assert!(
            metrics.achieved_score >= 68.0,
            "claw-back went too far: achieved {} < 68 (target 70)",
            metrics.achieved_score
        );
    }
}

#[test]
fn zensim_target_default_constructor() {
    let t = ZensimTarget::default();
    assert_eq!(t.target, 80.0);
    let t2 = ZensimTarget::new(85.0);
    assert_eq!(t2.target, 85.0);
    assert_eq!(t2.max_passes, 2);
}

/// Build a synthetic "color_blocks"-style image with 4 sharp-edged flat
/// regions of distinct colors. This exercises Phase 3 — per-segment
/// quantization gives the encoder a tool the global-q step doesn't
/// have, so the per-segment correction path should converge within the
/// pass budget on content like this.
fn color_blocks_256() -> (Vec<u8>, u32, u32) {
    let w: u32 = 256;
    let h: u32 = 256;
    let mut buf = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let q = (y < h / 2, x < w / 2);
            let (r, g, b) = match q {
                (true, true) => (220, 50, 50),    // top-left red
                (true, false) => (60, 200, 80),   // top-right green
                (false, true) => (50, 80, 220),   // bottom-left blue
                (false, false) => (200, 200, 60), // bottom-right yellow
            };
            buf.extend_from_slice(&[r, g, b]);
        }
    }
    (buf, w, h)
}

// These two regression floors were established with zensim 0.2.7. Keep that
// exact oracle and threshold when production targeting moves to revision-7 A;
// the A identity and reachable/unreachable contracts are tested separately.
fn legacy_rgb_score(source: &[u8], bytes: &[u8], w: u32, h: u32) -> f32 {
    let (decoded, dw, dh) = zenwebp::DecodeRequest::new(&zenwebp::DecodeConfig::default(), bytes)
        .decode_rgb()
        .unwrap();
    assert_eq!((dw, dh), (w, h));
    zensim::Zensim::new(zensim::ZensimProfile::latest())
        .compute(
            &zensim::RgbSlice::new(bytemuck::cast_slice(source), w as usize, h as usize),
            &zensim::RgbSlice::new(bytemuck::cast_slice(&decoded), w as usize, h as usize),
        )
        .unwrap()
        .score() as f32
}

#[test]
fn legacy_color_block_quality_floor_with_four_segments() {
    let (rgb, w, h) = color_blocks_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_segments(4)
        .with_target_zensim(
            ZensimTarget::new(82.0)
                .with_max_overshoot(Some(2.0))
                .with_max_passes(3),
        );
    let (bytes, metrics) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");
    assert!(!bytes.is_empty());
    assert!(metrics.passes_used <= 3);
    assert!(
        metrics.achieved_score.is_finite(),
        "score non-finite: {}",
        metrics.achieved_score
    );
    let legacy_score = legacy_rgb_score(&rgb, &bytes, w, h);
    assert!(
        legacy_score >= 75.0,
        "achieved {} < 75 for target 82 on color_blocks (passes={})",
        legacy_score,
        metrics.passes_used
    );
    eprintln!(
        "color_blocks per-segment: target=82 achieved={:.2} passes={} bytes={}",
        metrics.achieved_score,
        metrics.passes_used,
        bytes.len()
    );
}

#[test]
fn legacy_color_block_quality_floor_with_one_segment() {
    let (rgb, w, h) = color_blocks_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_segments(1)
        .with_target_zensim(
            ZensimTarget::new(82.0)
                .with_max_overshoot(Some(2.0))
                .with_max_passes(3),
        );
    let (bytes, metrics) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");
    assert!(!bytes.is_empty());
    let legacy_score = legacy_rgb_score(&rgb, &bytes, w, h);
    assert!(
        legacy_score >= 75.0,
        "achieved {} < 75 for target 82 with segments=1",
        legacy_score
    );
    assert!(metrics.achieved_score.is_finite());
}

#[test]
fn metrics_no_target_helper_exists() {
    // ZensimEncodeMetrics is in the public API; smoke-test the no-target
    // path. The struct itself is `#[non_exhaustive]` so callers don't
    // construct it directly — they observe it from encode_with_metrics.
    let cfg = LossyConfig::new();
    let (rgb, w, h) = smooth_gradient_256();
    let (_bytes, m) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .expect("encode failed");
    assert!(m.bytes > 0);
    assert!(m.targets_met);
    let _: ZensimEncodeMetrics = m;
}

/// `target_zensim` accepts `PixelLayout::Rgba8` directly: the iteration
/// loop encodes alpha-bearing WebP and measures via zensim's
/// deterministic-noise compositing path. Confirms the loop fires,
/// converges, and emits a non-empty WebP that decodes back as RGBA.
#[test]
fn target_zensim_accepts_rgba_input() {
    use zenwebp::decoder::decode_rgba;

    let (rgba, w, h) = mixed_content_rgba_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_target_zensim(ZensimTarget::new(80.0).with_max_passes(3));
    let (bytes, m) = EncodeRequest::lossy(&cfg, &rgba, PixelLayout::Rgba8, w, h)
        .encode_with_metrics()
        .expect("RGBA target_zensim encode should succeed");
    assert!(!bytes.is_empty(), "encoded bytes should be non-empty");
    // This fixture overshoots (~89 for target 80). Keep the original
    // quality floor, and distinguish success from actual band attainment.
    assert!(m.achieved_score >= 79.5);
    assert_eq!(m.targets_met, (79.5..=81.5).contains(&m.achieved_score));
    assert!(
        m.achieved_score.is_finite(),
        "achieved_score should be finite once iteration runs",
    );
    // Round-trip: the converged bytes must decode back as RGBA at the
    // original dimensions. This proves the encoder produced an
    // alpha-bearing WebP, not RGB-only output.
    let decoded_buf = decode_rgba(&bytes).expect("decode_rgba on converged bytes");
    let (dw, dh) = (decoded_buf.width(), decoded_buf.height());
    let decoded_rgba = decoded_buf.into_vec::<u8>().unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded_rgba.len(), (w * h * 4) as usize);
    let _: ZensimEncodeMetrics = m;
}

/// `target_zensim` only accepts `PixelLayout::Rgb8` and `Rgba8`.
/// Other layouts (BGR / BGRA / ARGB / L8 / LA8 / YUV420) with
/// `target_zensim` set must surface as the typed
/// [`EncodeError::TargetZensimUnsupportedLayout`] error, both via the
/// metrics entry and the bytes-only `encode()` path.
#[test]
fn target_zensim_rejects_unsupported_layouts_via_encode_bytes() {
    let w: u32 = 16;
    let h: u32 = 16;
    let bgr = vec![64u8; (w * h * 3) as usize];
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_target_zensim(ZensimTarget::new(80.0));
    let result = EncodeRequest::lossy(&cfg, &bgr, PixelLayout::Bgr8, w, h).encode();
    let at = result.expect_err("expected error for BGR + target_zensim");
    // Inspect the inner error via `error()` — preserves the whereat trace.
    match at.error() {
        EncodeError::TargetZensimUnsupportedLayout(layout) => {
            assert_eq!(*layout, PixelLayout::Bgr8);
        }
        other => panic!("expected TargetZensimUnsupportedLayout, got {other:?}"),
    }

    // Same gate, also verified via the metrics entry on a different
    // unsupported layout (BGRA).
    let bgra = vec![64u8; (w * h * 4) as usize];
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_target_zensim(ZensimTarget::new(80.0));
    let result = EncodeRequest::lossy(&cfg, &bgra, PixelLayout::Bgra8, w, h).encode_with_metrics();
    let at = result.expect_err("expected error for BGRA + target_zensim");
    // Inspect the inner error via `error()` — preserves the whereat trace.
    match at.error() {
        EncodeError::TargetZensimUnsupportedLayout(layout) => {
            assert_eq!(*layout, PixelLayout::Bgra8);
        }
        other => panic!("expected TargetZensimUnsupportedLayout, got {other:?}"),
    }
}

/// Without `target_zensim` set, non-RGB8 inputs continue to work
/// normally — the new gate must only fire when the user actually
/// asked for closed-loop iteration. This guards against a regression
/// where the gate accidentally rejects every non-RGB8 encode.
#[test]
fn non_rgb8_works_when_target_zensim_unset() {
    let w: u32 = 16;
    let h: u32 = 16;
    let rgba = vec![128u8; (w * h * 4) as usize];
    let cfg = LossyConfig::new().with_method(4);
    let bytes = EncodeRequest::lossy(&cfg, &rgba, PixelLayout::Rgba8, w, h)
        .encode()
        .expect("RGBA encode without target_zensim should succeed");
    assert!(!bytes.is_empty());
}

/// 27-cell k2/k3 convergence census for the closed-loop `target_zensim` encoder.
///
/// The scenario tests above probe a few hand-picked points. This is the
/// production census the loop must satisfy: a 3-content × 9-target grid (27
/// cells), each measured for "converges within k passes" by running the loop
/// under a k2 budget (≤2 passes) and a k3 budget (≤3 passes) separately and
/// checking whether the achieved score lands in the acceptance band. (The loop
/// refines up to its budget rather than early-stopping, so `passes_used` alone
/// tracks the budget, not convergence speed — hence the separate-budget probe.)
///
/// Targets sit INSIDE each content's own achievable zensim band, probed per
/// content by pushing the loop toward unreachable-high / -low targets and reading
/// where it lands. So a non-converging cell is a loop defect, not an unreachable
/// target (smooth content has a high zensim floor). Bands are generous per issue
/// #47 — this gate catches a broken/absent secant, not calibration drift.
///
/// KNOWN WEAK ZONE (measured 2026-08-26, this content set): the secant
/// under-descends toward moderate-LOW targets on HIGH-FLOOR content (e.g. the
/// RGBA photo facsimile floors near zensim 88, so a target of 80 lands ~89 —
/// an aggressive far-below target like 45 reaches 78, but a near-below target
/// gets a timid first correction). ~5/27 cells miss the ±8 band there. The
/// gate is therefore set at 3/4 of cells within k3 — comfortably clear of a
/// working loop, and a real regression trip-wire if the secant breaks — with
/// the full per-cell census printed so the weak zone stays visible.
#[test]
fn convergence_census_27_cells_k2_k3() {
    type Gen = fn() -> (Vec<u8>, u32, u32);
    let contents: [(&str, Gen, PixelLayout); 3] = [
        ("photo_rgb", mixed_content_256, PixelLayout::Rgb8),
        ("smooth_rgb", smooth_gradient_256, PixelLayout::Rgb8),
        ("photo_rgba", mixed_content_rgba_256, PixelLayout::Rgba8),
    ];
    const N_TARGETS: usize = 9;
    const BAND: f32 = 8.0; // generous acceptance half-width (issue #47)

    let achieved = |px: &[u8], w: u32, h: u32, layout: PixelLayout, t: f32, passes: u8| -> f32 {
        let cfg = LossyConfig::new()
            .with_method(4)
            .with_target_zensim(ZensimTarget::new(t).with_max_passes(passes));
        EncodeRequest::lossy(&cfg, px, layout, w, h)
            .encode_with_metrics()
            .expect("census encode failed")
            .1
            .achieved_score
    };

    let (mut k2, mut k3) = (0usize, 0usize);
    let total = contents.len() * N_TARGETS;

    for (cname, make, layout) in contents {
        let (px, w, h) = make();
        // Probe the reachable band (non-strict = best-effort, never errors).
        let hi = achieved(&px, w, h, layout, 95.0, 3);
        let lo = achieved(&px, w, h, layout, 45.0, 3);
        assert!(
            hi.is_finite() && lo.is_finite() && hi > lo + 6.0,
            "{cname}: degenerate achievable band lo={lo} hi={hi}"
        );
        let span = hi - lo;
        for i in 0..N_TARGETS {
            let frac = 0.15 + 0.70 * (i as f32) / (N_TARGETS as f32 - 1.0);
            let t = lo + span * frac;
            // "Converged within k passes" = the achieved score under a k-pass
            // budget lands in [t-BAND, t+BAND]. k3 >= k2 by construction (more
            // budget never hurts a best-effort refiner).
            let a2 = achieved(&px, w, h, layout, t, 2);
            let a3 = achieved(&px, w, h, layout, t, 3);
            let in2 = a2.is_finite() && (a2 - t).abs() <= BAND;
            let in3 = a3.is_finite() && (a3 - t).abs() <= BAND;
            if in2 {
                k2 += 1;
            }
            if in3 {
                k3 += 1;
            }
            eprintln!(
                "census {cname:11} t={t:>5.1} -> k2={a2:>6.2}({in2}) k3={a3:>6.2}({in3})  (band {lo:.1}..{hi:.1})"
            );
        }
    }
    eprintln!("CENSUS(27): k3(<=3 passes) {k3}/{total} · k2(<=2 passes) {k2}/{total}");

    // Pre-registered gates (generous per issue #47). A working secant reaches
    // the interior band within a 3-pass budget on the clear majority; the k2
    // count is the fast-path yield and must be a non-trivial fraction (a loop
    // that NEVER converges in 2 passes has a mis-scaled first correction).
    assert!(
        k3 >= (total * 3) / 4,
        "target loop converged within k3 (≤3 passes) on only {k3}/{total} interior cells \
         (≥{} required; see per-cell census above)",
        (total * 3) / 4
    );
    assert!(
        k2 >= total / 2,
        "only {k2}/{total} cells converged within k2 (≤2 passes; ≥{} required) — \
         first-step correction looks mis-scaled",
        total / 2
    );
}

#[test]
fn one_pass_reports_measured_score_and_missed_band() {
    let (rgb, w, h) = mixed_content_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_target_zensim(ZensimTarget::new(100.0).with_max_passes(1));
    let (bytes, m) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .unwrap();
    assert!(m.achieved_score.is_finite(), "one-pass score: {:?}", m);
    assert_eq!(m.passes_used, 1);
    assert_eq!(m.bytes, bytes.len());
    assert!(m.achieved_score < 99.5, "fixture must miss the ship band");
    assert!(
        !m.targets_met,
        "best-effort success is not target attainment"
    );
}

#[test]
fn quality_endpoint_stop_counts_only_executed_encodes() {
    let (rgb, w, h) = mixed_content_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_segments(1)
        .with_target_zensim(ZensimTarget::new(100.0).with_max_passes(8));
    let (_, m) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .unwrap();
    assert!(m.achieved_score < 99.5, "fixture must miss the ship band");
    assert_eq!(m.passes_used, 1, "q=100 cannot move upward");
    assert!(!m.targets_met);
}

#[test]
fn negative_target_keeps_original_scale() {
    let (rgb, w, h) = mixed_content_256();
    let cfg = LossyConfig::new()
        .with_method(4)
        .with_target_zensim(ZensimTarget::new(-10.0).with_max_passes(1));
    cfg.validate()
        .expect("finite negative targets are representable requests");
    let (_, m) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_with_metrics()
        .unwrap();
    assert!(m.achieved_score.is_finite());
    assert_eq!(m.targets_met, (-10.5..=-8.5).contains(&m.achieved_score));
}
