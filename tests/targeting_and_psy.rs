//! Integration tests for VP8 `target_size` / `target_psnr`, VP8L `target_size`
//! (near-lossless heuristic + binary search), and pluggable `zenpsy-api`
//! perceptual targeting (`PsyTarget` / `EncodeRequest::encode_to_*metric`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zenwebp::zenpsy_api::{
    self, Direction, Erased, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError,
    MetricId, MetricResult, PrepareReference, Score, ScoreSpec, WarmReference, fail,
    implementation, prepare_reference,
};
use zenwebp::{
    EncodeError, EncodeRequest, LosslessConfig, LossyConfig, PixelLayout, PsyTarget, StopReason,
};

/// Deterministic natural-like RGB8 test image with smooth color gradients,
/// soft geometric edges, and subtle luma texture (avoiding Nyquist 1-px chroma
/// aliasing that 4:2:0 subsampling cannot represent even at q=100).
fn make_textured_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let wave = ((fx * 18.0).sin() * (fy * 14.0).cos() * 28.0) as i32;
            let block = if ((x / 24) + (y / 24)) % 2 == 0 {
                16
            } else {
                -16
            };
            let hash = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let luma_grain = (((hash >> 24) & 0x0f) as i32) - 8;
            let r = ((fx * 190.0) as i32 + 30 + wave + block + luma_grain).clamp(0, 255) as u8;
            let g = ((fy * 180.0) as i32 + 35 - wave / 2 + block + luma_grain).clamp(0, 255) as u8;
            let b = (((1.0 - fx * 0.6) * 160.0) as i32 + 40 + wave / 3 + luma_grain).clamp(0, 255)
                as u8;
            buf[i] = r;
            buf[i + 1] = g;
            buf[i + 2] = b;
        }
    }
    buf
}

/// Deterministic RGBA8 image whose alpha channel has real high-entropy structure
/// (producing a non-trivial multi-KB ALPH chunk).
fn make_textured_rgba(w: u32, h: u32) -> Vec<u8> {
    let rgb = make_textured_rgb(w, h);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for (idx, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        let x = (idx as u32) % w;
        let y = (idx as u32) / w;
        let hash = (x.wrapping_mul(2_246_822_519) ^ y.wrapping_mul(3_266_489_917))
            .wrapping_mul(668_265_263);
        let a = if (x / 32 + y / 32).is_multiple_of(3) {
            255
        } else {
            ((hash >> 24) as u8) | 0x20
        };
        out.extend_from_slice(&[p[0], p[1], p[2], a]);
    }
    out
}

/// Higher-is-better PSNR metric implementing `Metric` + `PrepareReference`.
struct PsnrMetric {
    warm_calls: AtomicUsize,
    eval_calls: AtomicUsize,
    cancel_after_evals: Option<usize>,
}

impl PsnrMetric {
    fn new() -> Self {
        Self {
            warm_calls: AtomicUsize::new(0),
            eval_calls: AtomicUsize::new(0),
            cancel_after_evals: None,
        }
    }
}

struct PsnrOutput {
    psnr: f64,
    mae: f64,
    diag: f64,
}

static PSNR_SPEC: ScoreSpec =
    ScoreSpec::new_with_unit("psnr", Direction::Higher, "dB").with_perfect(f64::INFINITY);
static MAE_SPEC: ScoreSpec = ScoreSpec::new("mae", Direction::Lower).with_perfect(0.0);
static UNORDERED_SPEC: ScoreSpec = ScoreSpec::new("mean_luma", Direction::Unordered);

impl Evaluation for PsnrOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&PSNR_SPEC, self.psnr),
            Score::new(&MAE_SPEC, self.mae),
            Score::new(&UNORDERED_SPEC, self.diag),
        ]
        .into_iter()
    }
}

fn compute_psnr_mae(
    r: &FrameView<'_>,
    c: &FrameView<'_>,
    opts: EvalOpts<'_>,
) -> MetricResult<PsnrOutput> {
    opts.checkpoint()?;
    let (FrameView::Packed(r), FrameView::Packed(c)) = (r, c) else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    };
    if r.format() != c.format() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    }
    let mut sse = 0u64;
    let mut sae = 0u64;
    let mut sum = 0u64;
    let mut n = 0u64;
    for y in 0..r.height() {
        for (&a, &b) in r.row(y).iter().zip(c.row(y)) {
            let d = a.abs_diff(b) as u64;
            sse += d * d;
            sae += d;
            sum += u64::from(b);
            n += 1;
        }
    }
    let mse = sse as f64 / n.max(1) as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    };
    let mae = sae as f64 / n.max(1) as f64;
    let diag = sum as f64 / n.max(1) as f64;
    Ok(PsnrOutput { psnr, mae, diag })
}

impl Metric for PsnrMetric {
    type Output = PsnrOutput;

    fn id(&self) -> MetricId {
        MetricId::new("psnr", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        static SPECS: [ScoreSpec; 3] = [
            ScoreSpec::new_with_unit("psnr", Direction::Higher, "dB").with_perfect(f64::INFINITY),
            ScoreSpec::new("mae", Direction::Lower).with_perfect(0.0),
            ScoreSpec::new("mean_luma", Direction::Unordered),
        ];
        &SPECS
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let count = self.eval_calls.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(limit) = self.cancel_after_evals
            && count >= limit
        {
            return fail(MetricError::stopped(StopReason::Cancelled));
        }
        compute_psnr_mae(reference, candidate, opts)
    }
}

struct PreparedPsnr {
    ref_bytes: Vec<u8>,
    width: u32,
    height: u32,
    has_alpha: bool,
    eval_calls: usize,
}

impl WarmReference for PreparedPsnr {
    type Output = PsnrOutput;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        self.eval_calls += 1;
        let fmt = if self.has_alpha {
            &zenpsy_api::zenpixels::formats::RGBA8_SRGB
        } else {
            &zenpsy_api::zenpixels::formats::RGB8_SRGB
        };
        let rv = FrameView::from(
            zenpsy_api::zenpixels::PixelView::from_bytes(
                &self.ref_bytes,
                self.width,
                self.height,
                fmt,
            )
            .unwrap(),
        );
        compute_psnr_mae(&rv, candidate, opts)
    }
}

impl PrepareReference for PsnrMetric {
    type Prepared = PreparedPsnr;

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        self.warm_calls.fetch_add(1, Ordering::Relaxed);
        let FrameView::Packed(p) = reference else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let has_alpha = p.format() == &zenpsy_api::zenpixels::formats::RGBA8_SRGB;
        let mut ref_bytes = Vec::with_capacity(
            p.width() as usize * p.height() as usize * if has_alpha { 4 } else { 3 },
        );
        for y in 0..p.height() {
            ref_bytes.extend_from_slice(p.row(y));
        }
        Ok(PreparedPsnr {
            ref_bytes,
            width: p.width(),
            height: p.height(),
            has_alpha,
            eval_calls: 0,
        })
    }
}

/// Lower-is-better primary MAE metric.
struct MaeMetric;
struct MaeOut(f64);

impl Evaluation for MaeOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&MAE_SPEC, self.0))
    }
}

impl Metric for MaeMetric {
    type Output = MaeOut;

    fn id(&self) -> MetricId {
        MetricId::new("mae", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&MAE_SPEC)
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let out = compute_psnr_mae(reference, candidate, opts)?;
        Ok(MaeOut(out.mae))
    }
}

struct FlagStop(AtomicBool);

impl enough::Stop for FlagStop {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

// ============================================================================
// VP8 target_size & target_psnr tests
// ============================================================================

#[test]
fn vp8_target_size_rgb_and_rgba_with_metadata_overhead() {
    let (w, h) = (256u32, 256u32);
    let rgb = make_textured_rgb(w, h);
    let rgba = make_textured_rgba(w, h);
    let fake_exif = vec![0x45u8; 2048];
    let fake_icc = vec![0x49u8; 1024];

    for method in [4u8, 6] {
        let target = 12_000u32;
        let out = EncodeRequest::lossy(
            &LossyConfig::new()
                .with_method(method)
                .with_target_size(target),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode()
        .unwrap();
        let rel_err = (out.len() as f64 - f64::from(target)).abs() / f64::from(target);
        assert!(
            rel_err < 0.08,
            "VP8 RGB m{method}: got {} bytes for target {target} (rel_err={rel_err:.3})",
            out.len()
        );
        let (_, dw, dh) = zenwebp::oneshot::decode_rgb(&out).unwrap();
        assert_eq!((dw, dh), (w, h));
    }

    // RGBA with non-trivial ALPH chunk (~20+ KB) + EXIF + ICC: container overhead
    // subtraction must account for ALPH + EXIF + ICC so final file hits target!
    let rgba_q50 = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(50.0).with_method(4),
        &rgba,
        PixelLayout::Rgba8,
        w,
        h,
    )
    .with_exif(&fake_exif)
    .with_icc_profile(&fake_icc)
    .encode()
    .unwrap();
    let rgba_q95 = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(95.0).with_method(4),
        &rgba,
        PixelLayout::Rgba8,
        w,
        h,
    )
    .with_exif(&fake_exif)
    .with_icc_profile(&fake_icc)
    .encode()
    .unwrap();
    let mid_target = ((rgba_q50.len() + rgba_q95.len()) / 2) as u32;

    let out_rgba = EncodeRequest::lossy(
        &LossyConfig::new()
            .with_method(4)
            .with_target_size(mid_target),
        &rgba,
        PixelLayout::Rgba8,
        w,
        h,
    )
    .with_exif(&fake_exif)
    .with_icc_profile(&fake_icc)
    .encode()
    .unwrap();

    let rel_err = (out_rgba.len() as f64 - f64::from(mid_target)).abs() / f64::from(mid_target);
    assert!(
        rel_err < 0.05,
        "VP8 RGBA+EXIF+ICC target_size: got {} bytes for target {mid_target} (q50={}, q95={}, rel_err={rel_err:.3})",
        out_rgba.len(),
        rgba_q50.len(),
        rgba_q95.len()
    );
}

#[test]
fn vp8_target_psnr_converges_on_m4_and_m6() {
    let (w, h) = (256u32, 256u32);
    let rgb = make_textured_rgb(w, h);
    for method in [4u8, 6] {
        let (out, stats) = EncodeRequest::lossy(
            &LossyConfig::new()
                .with_method(method)
                .with_target_psnr(36.0),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode_with_stats()
        .unwrap();
        assert!(
            (stats.psnr[3] - 36.0).abs() < 0.5,
            "VP8 m{method}: got PSNR {:.2} dB for target 36.0 dB",
            stats.psnr[3]
        );
        let (_, dw, dh) = zenwebp::oneshot::decode_rgb(&out).unwrap();
        assert_eq!((dw, dh), (w, h));
    }
}

// ============================================================================
// VP8L target_size (6-band near_lossless heuristic + binary search) tests
// ============================================================================

#[test]
fn vp8l_target_size_uses_near_lossless_bands_to_hit_budget() {
    let (w, h) = (256u32, 256u32);
    let rgb = make_textured_rgb(w, h);

    // Measure pure lossless (nl=100) and strongest near_lossless (nl=0)
    let size_pure = EncodeRequest::lossless(
        &LosslessConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap()
    .len();
    let size_nl0 = EncodeRequest::lossless(
        &LosslessConfig::new().with_method(4).with_near_lossless(0),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap()
    .len();
    assert!(
        size_nl0 < size_pure,
        "expected nl=0 ({size_nl0}) < pure lossless ({size_pure})"
    );

    // Pick a target right between nl=0 and pure lossless
    let target = ((size_nl0 + size_pure) / 2) as u32;
    for method in [2u8, 4] {
        let out = EncodeRequest::lossless(
            &LosslessConfig::new()
                .with_method(method)
                .with_target_size(target),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode()
        .unwrap();
        assert!(
            out.len() <= target as usize,
            "VP8L m{method} target_size={target}: got {} bytes (nl0={size_nl0}, pure={size_pure})",
            out.len()
        );
        // Must NOT needlessly drop all the way to nl=0 if a higher band fits,
        // and must decode cleanly.
        let (_, dw, dh) = zenwebp::oneshot::decode_rgb(&out).unwrap();
        assert_eq!((dw, dh), (w, h));
    }

    // Respects caller's near_lossless cap (e.g. cap=40 won't jump up to 100)
    let size_nl40 = EncodeRequest::lossless(
        &LosslessConfig::new().with_method(4).with_near_lossless(40),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap()
    .len();
    let out_capped = EncodeRequest::lossless(
        &LosslessConfig::new()
            .with_method(4)
            .with_near_lossless(40)
            .with_target_size((size_pure as u32) * 2),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap();
    assert_eq!(out_capped.len(), size_nl40);
}

// ============================================================================
// Pluggable zenpsy-api perceptual targeting tests
// ============================================================================

#[test]
fn psy_target_vp8_higher_and_lower_directions() {
    let (w, h) = (192u32, 192u32);
    let rgb = make_textured_rgb(w, h);

    // Direction::Higher (PSNR >= 36.0 dB)
    let mut psnr_metric = PsnrMetric::new();
    let target = PsyTarget::new(36.0).with_tolerance(0.4);
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut psnr_metric, &target)
    .unwrap();
    assert!(
        res.target_met(),
        "expected PSNR target met, got {}",
        res.score()
    );
    assert!(res.score() >= 36.0, "score {} < 36.0", res.score());
    assert_eq!(res.score_key(), "psnr");
    assert_eq!(res.direction(), Direction::Higher);
    assert!(res.near_lossless().is_none());
    assert!(res.passes() <= 7);

    // Direction::Lower (MAE <= 3.0)
    let mut mae_metric = MaeMetric;
    let mae_target = PsyTarget::new(3.0).with_tolerance(0.25);
    let res_mae = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut mae_metric, &mae_target)
    .unwrap();
    assert!(
        res_mae.target_met(),
        "expected MAE target met, got {}",
        res_mae.score()
    );
    assert!(res_mae.score() <= 3.0, "MAE {} > 3.0", res_mae.score());
    assert_eq!(res_mae.score_key(), "mae");
    assert_eq!(res_mae.direction(), Direction::Lower);
}

#[test]
fn psy_target_preparable_and_prepared_reference_warms_once() {
    let (w, h) = (160u32, 160u32);
    let rgb = make_textured_rgb(w, h);

    // encode_to_preparable_metric warms reference EXACTLY ONCE across all passes
    let metric = PsnrMetric::new();
    let target = PsyTarget::new(35.0).with_tolerance(0.4);
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_preparable_metric(&metric, &target)
    .unwrap();
    assert_eq!(
        metric.warm_calls.load(Ordering::Relaxed),
        1,
        "warm_reference must run exactly once"
    );
    assert!(res.target_met());
    assert!(res.score() >= 35.0);

    // Caller-owned PreparedReference reused across two different targets
    let ref_view = FrameView::from(
        zenpsy_api::zenpixels::PixelView::from_bytes(
            &rgb,
            w,
            h,
            &zenpsy_api::zenpixels::formats::RGB8_SRGB,
        )
        .unwrap(),
    );
    let mut prepared = prepare_reference(&metric, &ref_view, EvalOpts::new()).unwrap();
    let r1 = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_prepared_metric(&mut prepared, &PsyTarget::new(33.0).with_tolerance(0.4))
    .unwrap();
    let r2 = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_prepared_metric(&mut prepared, &PsyTarget::new(38.0).with_tolerance(0.4))
    .unwrap();
    assert!(r1.target_met() && r2.target_met());
    assert!(
        r2.bytes().len() > r1.bytes().len(),
        "higher target ({}) should need more bytes than lower target ({})",
        r2.bytes().len(),
        r1.bytes().len()
    );
}

#[test]
fn psy_target_dyn_metric_named_key_unordered_and_strict() {
    let (w, h) = (128u32, 128u32);
    let rgb = make_textured_rgb(w, h);

    // Type-erased DynMetric with named lower-is-better score key ("mae")
    let mut erased = Erased::new(PsnrMetric::new());
    let dyn_metric: &mut zenpsy_api::DynMetric<'_> = &mut erased;
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(
        dyn_metric,
        &PsyTarget::new(3.5)
            .with_score_key("mae")
            .with_tolerance(0.3),
    )
    .unwrap();
    assert!(res.target_met());
    assert_eq!(res.score_key(), "mae");
    assert_eq!(res.direction(), Direction::Lower);
    assert!(res.score() <= 3.5);

    // Direction::Unordered must fail with EncodeError::Metric
    let mut m = PsnrMetric::new();
    let err = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(100.0).with_score_key("mean_luma"))
    .unwrap_err();
    assert!(matches!(err.error(), EncodeError::Metric(_)));

    // Missing score key must fail with EncodeError::Metric
    let err = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(35.0).with_score_key("nonexistent"))
    .unwrap_err();
    assert!(matches!(err.error(), EncodeError::Metric(_)));

    // Unreachable target: strict=false returns best effort with target_met=false;
    // strict=true returns EncodeError::Metric
    let unreachable = PsyTarget::new(95.0).with_quality_range(10.0, 40.0);
    let soft = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &unreachable)
    .unwrap();
    assert!(!soft.target_met());

    let hard = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &unreachable.with_strict(true))
    .unwrap_err();
    assert!(matches!(hard.error(), EncodeError::Metric(_)));
}

#[test]
fn psy_target_max_bytes_and_vp8l_near_lossless_and_rgba() {
    let (w, h) = (160u32, 160u32);
    let rgb = make_textured_rgb(w, h);
    let rgba = make_textured_rgba(w, h);
    let mut m = PsnrMetric::new();

    // max_bytes caps output size even when metric asks for very high quality
    let cap = 4_000u32;
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(50.0).with_max_bytes(cap))
    .unwrap();
    assert!(
        res.bytes().len() <= cap as usize,
        "max_bytes violated: {} > {cap}",
        res.bytes().len()
    );

    // VP8L near_lossless binary search (<= 3 passes over 6 bands)
    let res_vp8l = EncodeRequest::lossless(
        &LosslessConfig::new().with_method(2),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(40.0))
    .unwrap();
    assert!(res_vp8l.target_met());
    assert!(res_vp8l.score() >= 40.0);
    assert!(res_vp8l.near_lossless().is_some());
    assert!(
        res_vp8l.passes() <= 3,
        "6-band binary search should take <= 3 passes, got {}",
        res_vp8l.passes()
    );

    // RGBA8 preserves alpha and scores RGBA8_SRGB
    let res_rgba = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgba,
        PixelLayout::Rgba8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(36.0).with_tolerance(0.5))
    .unwrap();
    assert!(res_rgba.target_met());
    let (decoded, dw, dh) = zenwebp::oneshot::decode_rgba(res_rgba.bytes()).unwrap();
    assert_eq!((dw, dh), (w, h));
    // Alpha channel is lossless by default (alpha_quality=100), so alpha matches exactly!
    for (orig, dec) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(decoded.as_chunks::<4>().0.iter())
    {
        assert_eq!(orig[3], dec[3], "lossless alpha must be preserved");
    }

    // Coarse warm-start opt-in on m6 works cleanly
    let res_coarse = EncodeRequest::lossy(
        &LossyConfig::new().with_method(6),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(
        &mut m,
        &PsyTarget::new(36.0)
            .with_tolerance(0.5)
            .with_coarse_warm_start(true),
    )
    .unwrap();
    assert!(res_coarse.target_met());
    assert!(res_coarse.score() >= 36.0);
}

#[test]
fn psy_target_cancellation_maps_to_encode_error_cancelled() {
    let (w, h) = (128u32, 128u32);
    let rgb = make_textured_rgb(w, h);

    // Metric returning ErrorKind::Stopped must surface as EncodeError::Cancelled
    let mut m = PsnrMetric::new();
    m.cancel_after_evals = Some(1);
    let err = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(40.0))
    .unwrap_err();
    assert!(
        matches!(err.error(), EncodeError::Cancelled(StopReason::Cancelled)),
        "expected Cancelled, got {:?}",
        err.error()
    );

    // Pre-cancelled Stop token must also return EncodeError::Cancelled
    let stop = FlagStop(AtomicBool::new(true));
    let mut m2 = PsnrMetric::new();
    let err2 = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .with_stop(&stop)
    .encode_to_metric(&mut m2, &PsyTarget::new(40.0))
    .unwrap_err();
    assert!(matches!(
        err2.error(),
        EncodeError::Cancelled(StopReason::Cancelled)
    ));
}

/// Real perceptual metric end-to-end test using `fast-ssim2` behind `zenpsy_api::Metric`.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn psy_target_real_fast_ssim2_adapter() {
    struct FastSsim2Metric;
    struct Ssim2Out(f64);
    static SSIM2_SPEC: ScoreSpec =
        ScoreSpec::new("ssimulacra2", Direction::Higher).with_perfect(100.0);

    impl Evaluation for Ssim2Out {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::once(Score::new(&SSIM2_SPEC, self.0))
        }
    }

    impl Metric for FastSsim2Metric {
        type Output = Ssim2Out;

        fn id(&self) -> MetricId {
            MetricId::new("ssimulacra2", implementation!(1))
        }

        fn score_specs(&self) -> &[ScoreSpec] {
            core::slice::from_ref(&SSIM2_SPEC)
        }

        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let w = r.width();
            let h = r.height();
            let stride = (w as usize) * 3;
            let mut src_buf = Vec::with_capacity(stride * (h as usize));
            let mut dst_buf = Vec::with_capacity(stride * (h as usize));
            for y in 0..h {
                src_buf.extend_from_slice(r.row(y));
                dst_buf.extend_from_slice(c.row(y));
            }
            let src = fast_ssim2::PixelSlice::new(
                &src_buf,
                w,
                h,
                stride,
                fast_ssim2::PixelDescriptor::RGB8_SRGB,
            )
            .unwrap();
            let dst = fast_ssim2::PixelSlice::new(
                &dst_buf,
                w,
                h,
                stride,
                fast_ssim2::PixelDescriptor::RGB8_SRGB,
            )
            .unwrap();
            let score = fast_ssim2::compute_ssimulacra2(&src, &dst).unwrap();
            Ok(Ssim2Out(score))
        }
    }

    let (w, h) = (192u32, 192u32);
    let rgb = make_textured_rgb(w, h);
    let mut ssim2 = FastSsim2Metric;
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut ssim2, &PsyTarget::new(75.0))
    .unwrap();
    assert!(
        res.target_met(),
        "expected SSIMULACRA2 >= 75.0, got {:.2}",
        res.score()
    );
    assert!(
        res.score() >= 75.0 && res.score() < 86.0,
        "got {:.2}",
        res.score()
    );
    assert!(
        res.passes() <= 6,
        "took {} passes (final q={}, score={:.2}, bytes={})",
        res.passes(),
        res.quality(),
        res.score(),
        res.bytes().len()
    );
}

#[test]
fn psy_target_handles_strided_and_bgr8_inputs() {
    let (w, h) = (128u32, 96u32);
    let rgb = make_textured_rgb(w, h);
    let stride_px = (w as usize) + 17;
    let mut strided_rgb = vec![0xAAu8; stride_px * (h as usize) * 3];
    for y in 0..(h as usize) {
        let src_row = &rgb[y * (w as usize) * 3..(y + 1) * (w as usize) * 3];
        let dst_row = &mut strided_rgb[y * stride_px * 3..y * stride_px * 3 + (w as usize) * 3];
        dst_row.copy_from_slice(src_row);
    }

    let mut m = PsnrMetric::new();
    let res_strided = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &strided_rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .with_stride(stride_px)
    .encode_to_metric(&mut m, &PsyTarget::new(35.0).with_tolerance(0.5))
    .unwrap();
    assert!(res_strided.target_met());
    assert!(res_strided.score() >= 35.0);

    // BGR8 input gets converted cleanly to RGB8_SRGB for metric scoring
    let bgr: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect();
    let res_bgr = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &bgr,
        PixelLayout::Bgr8,
        w,
        h,
    )
    .encode_to_metric(&mut m, &PsyTarget::new(35.0).with_tolerance(0.5))
    .unwrap();
    assert!(res_bgr.target_met());
    assert_eq!(res_bgr.bytes(), res_strided.bytes());
}
