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
    EncodeError, EncodeRequest, LosslessConfig, LossyConfig, PixelLayout, PsyTarget, PsyVeto,
    StopReason,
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
        let ____buf = zenwebp::decoder::decode_rgb(&out).unwrap();
        let (dw, dh) = (____buf.width(), ____buf.height());
        let _ = ____buf.into_vec::<u8>().unwrap();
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
        let ____buf = zenwebp::decoder::decode_rgb(&out).unwrap();
        let (dw, dh) = (____buf.width(), ____buf.height());
        let _ = ____buf.into_vec::<u8>().unwrap();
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
        let ____buf = zenwebp::decoder::decode_rgb(&out).unwrap();
        let (dw, dh) = (____buf.width(), ____buf.height());
        let _ = ____buf.into_vec::<u8>().unwrap();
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
    let __decoded_buf = zenwebp::decoder::decode_rgba(res_rgba.bytes()).unwrap();
    let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
    let decoded = __decoded_buf.into_vec::<u8>().unwrap();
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

// ============================================================================
// zenpsy-api spatial RDO tests (1-pass PrecomputedCues + 2-pass MapView)
// ============================================================================

#[test]
fn vp8_spatial_cues_one_pass_improves_roi_and_lossless_ignores() {
    use zenpsy_api::MapGrid;
    use zenpsy_api::cues::{CueKind, CueSpec, PrecomputedCues};

    let (w, h) = (256u32, 256u32);
    let rgb = make_textured_rgb(w, h);

    // Highlight top-left 128x128 quadrant as high-importance ROI (1.0), rest 0.05.
    let mut cue_vals = vec![0.05f32; (w * h) as usize];
    for y in 0..128 {
        for x in 0..128 {
            cue_vals[(y * w + x) as usize] = 1.0;
        }
    }
    let cues = PrecomputedCues::new(w, h)
        .with_cue_f32(
            CueSpec::new(CueKind::Saliency),
            w,
            h,
            MapGrid::new(w, h).unwrap(),
            cue_vals,
        )
        .unwrap();

    let cfg = LossyConfig::new().with_quality(55.0).with_method(4);
    let base = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let zero_strength = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .with_spatial_cues(&cues)
        .with_spatial_cue_strength(0.0)
        .encode()
        .unwrap();
    assert_eq!(
        base, zero_strength,
        "strength=0.0 must be byte-identical to unguided encode"
    );

    let guided = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .with_spatial_cues(&cues)
        .with_spatial_cue_strength(0.9)
        .encode()
        .unwrap();
    assert_ne!(base, guided, "spatial cues must steer VP8 encoding");

    let __dec_base_buf = zenwebp::decoder::decode_rgb(&base).unwrap();
    let (bw, bh) = (__dec_base_buf.width(), __dec_base_buf.height());
    let dec_base = __dec_base_buf.into_vec::<u8>().unwrap();
    let __dec_guided_buf = zenwebp::decoder::decode_rgb(&guided).unwrap();
    let (gw, gh) = (__dec_guided_buf.width(), __dec_guided_buf.height());
    let dec_guided = __dec_guided_buf.into_vec::<u8>().unwrap();
    assert_eq!((bw, bh), (w, h));
    assert_eq!((gw, gh), (w, h));

    let region_mse = |dec: &[u8], x0: u32, y0: u32, x1: u32, y1: u32| -> f64 {
        let mut sse = 0u64;
        let mut n = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * w + x) * 3) as usize;
                for c in 0..3 {
                    let d = rgb[i + c].abs_diff(dec[i + c]) as u64;
                    sse += d * d;
                    n += 1;
                }
            }
        }
        sse as f64 / n as f64
    };

    let roi_mse_base = region_mse(&dec_base, 0, 0, 128, 128);
    let roi_mse_guided = region_mse(&dec_guided, 0, 0, 128, 128);
    let bg_mse_base = region_mse(&dec_base, 128, 128, 256, 256);
    let bg_mse_guided = region_mse(&dec_guided, 128, 128, 256, 256);
    assert!(
        roi_mse_guided < roi_mse_base,
        "expected ROI MSE to drop with cues: guided={roi_mse_guided:.2} vs base={roi_mse_base:.2}"
    );
    assert!(
        bg_mse_guided > bg_mse_base,
        "expected background MSE to relax to keep size balanced: guided={bg_mse_guided:.2} vs base={bg_mse_base:.2}"
    );

    // Lossless ignores spatial cues cleanly without error and stays bit-exact.
    let ll_cfg = LosslessConfig::new().with_method(2);
    let ll_base = EncodeRequest::lossless(&ll_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let ll_guided = EncodeRequest::lossless(&ll_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .with_spatial_cues(&cues)
        .encode()
        .unwrap();
    assert_eq!(ll_base, ll_guided);
}

/// Test metric emitting both a spatially-weighted PSNR score (giving extra
/// weight to high-error tail regions) and a per-pixel error `MapView` when
/// requested via `EvalOpts`.
struct MapPsnrMetric {
    map_requests: AtomicUsize,
}

struct MapPsnrOutput {
    score: f64,
    err_map: Option<(Vec<f32>, u32, u32)>,
}

static WEIGHTED_PSNR_SPEC: ScoreSpec =
    ScoreSpec::new_with_unit("wpsnr", Direction::Higher, "dB").with_perfect(f64::INFINITY);
static MSE_MAP_SPEC: ScoreSpec = ScoreSpec::new("mse.map", Direction::Lower).with_perfect(0.0);

impl Evaluation for MapPsnrOutput {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&WEIGHTED_PSNR_SPEC, self.score))
    }

    fn maps(&self) -> impl Iterator<Item = zenpsy_api::MapView<'_>> {
        self.err_map
            .iter()
            .map(|(vals, w, h)| zenpsy_api::MapView::from_f32(&MSE_MAP_SPEC, vals, *w, *h).unwrap())
    }
}

fn eval_map_psnr(
    reference: &FrameView<'_>,
    candidate: &FrameView<'_>,
    opts: EvalOpts<'_>,
    map_requests: &AtomicUsize,
) -> MetricResult<MapPsnrOutput> {
    opts.checkpoint()?;
    let want_map = match opts.map_request() {
        zenpsy_api::MapRequest::None => false,
        zenpsy_api::MapRequest::Native => {
            map_requests.fetch_add(1, Ordering::Relaxed);
            true
        }
        zenpsy_api::MapRequest::Named("mse.map") => {
            map_requests.fetch_add(1, Ordering::Relaxed);
            true
        }
        zenpsy_api::MapRequest::Named(_) | zenpsy_api::MapRequest::NamedSet(_) | _ => {
            return fail(
                MetricError::new(ErrorKind::UnsupportedRequest).with_message("unknown map key"),
            );
        }
    };

    let (FrameView::Packed(r), FrameView::Packed(c)) = (reference, candidate) else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput));
    };
    let (w, h) = (r.width(), r.height());
    let mut err_vals = if want_map {
        Vec::with_capacity((w * h) as usize)
    } else {
        Vec::new()
    };

    // Per-pixel MSE, plus an L4-like penalty on the worst 16x16 MB errors so
    // equalizing spatial error strictly improves the score!
    let mb_w = (w as usize).div_ceil(16);
    let mb_h = (h as usize).div_ceil(16);
    let mut mb_sse = vec![0.0f64; mb_w * mb_h];
    let mut mb_cnt = vec![0u32; mb_w * mb_h];
    for y in 0..h {
        let rr = r.row(y);
        let cr = c.row(y);
        for x in 0..w {
            let p = (x as usize) * 3;
            let d0 = f64::from(rr[p].abs_diff(cr[p]));
            let d1 = f64::from(rr[p + 1].abs_diff(cr[p + 1]));
            let d2 = f64::from(rr[p + 2].abs_diff(cr[p + 2]));
            let mse = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0;
            let mb = (y as usize / 16) * mb_w + (x as usize / 16);
            mb_sse[mb] += mse;
            mb_cnt[mb] += 1;
            if want_map {
                err_vals.push(mse as f32);
            }
        }
    }
    // Root-mean-square of per-MB MSE (L4 pixel error) rewards reducing peak-error MBs.
    let mut sq_sum = 0.0f64;
    for (s, c) in mb_sse.iter().zip(mb_cnt.iter()) {
        let m = *s / f64::from((*c).max(1));
        sq_sum += m * m;
    }
    let eff_mse = (sq_sum / (mb_sse.len().max(1) as f64)).sqrt();
    let score = if eff_mse <= 1e-12 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / eff_mse).log10()
    };

    Ok(MapPsnrOutput {
        score,
        err_map: want_map.then_some((err_vals, w, h)),
    })
}

impl Metric for MapPsnrMetric {
    type Output = MapPsnrOutput;

    fn id(&self) -> MetricId {
        MetricId::new("map-psnr", implementation!(1))
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&WEIGHTED_PSNR_SPEC)
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        eval_map_psnr(reference, candidate, opts, &self.map_requests)
    }
}

struct PreparedMapPsnr {
    ref_bytes: Vec<u8>,
    width: u32,
    height: u32,
    map_requests: AtomicUsize,
}

impl WarmReference for PreparedMapPsnr {
    type Output = MapPsnrOutput;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let rv = FrameView::from(
            zenpsy_api::zenpixels::PixelView::from_bytes(
                &self.ref_bytes,
                self.width,
                self.height,
                &zenpsy_api::zenpixels::formats::RGB8_SRGB,
            )
            .unwrap(),
        );
        eval_map_psnr(&rv, candidate, opts, &self.map_requests)
    }
}

impl PrepareReference for MapPsnrMetric {
    type Prepared = PreparedMapPsnr;

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let FrameView::Packed(p) = reference else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let mut ref_bytes = Vec::with_capacity(p.width() as usize * p.height() as usize * 3);
        for y in 0..p.height() {
            ref_bytes.extend_from_slice(p.row(y));
        }
        Ok(PreparedMapPsnr {
            ref_bytes,
            width: p.width(),
            height: p.height(),
            map_requests: AtomicUsize::new(0),
        })
    }
}

#[test]
fn psy_target_closed_loop_spatial_rdo_with_map_view() {
    use zenpsy_api::MapGrid;
    use zenpsy_api::cues::{CueKind, CueSpec, PrecomputedCues};

    // High spatial contrast: left half smooth gradient, right half busy high-contrast texture.
    let (w, h) = (256u32, 256u32);
    let textured = make_textured_rgb(w, h);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            if x < w / 2 {
                rgb[i] = (x as u8).saturating_add(40);
                rgb[i + 1] = (y as u8).saturating_div(2).saturating_add(60);
                rgb[i + 2] = 120;
            } else {
                rgb[i] = textured[i];
                rgb[i + 1] = textured[i + 1];
                rgb[i + 2] = textured[i + 2];
            }
        }
    }

    // 1. Default PsyTarget has spatial_rdo OFF and never requests maps.
    let target_default = PsyTarget::new(34.0).with_tolerance(0.5);
    assert!(!target_default.spatial_rdo());
    let mut m_default = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let res_default = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m_default, &target_default)
    .unwrap();
    assert_eq!(m_default.map_requests.load(Ordering::Relaxed), 0);
    assert!(!res_default.spatial_rdo_applied());

    // 2. Opt-in spatial RDO requests the map ONCE and runs refinement cleanly.
    let mut m_rdo = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let target_rdo = PsyTarget::new(34.0)
        .with_tolerance(0.5)
        .with_spatial_rdo(true)
        .with_spatial_rdo_strength(0.8);
    let res_rdo = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(&mut m_rdo, &target_rdo)
    .unwrap();
    assert_eq!(
        m_rdo.map_requests.load(Ordering::Relaxed),
        1,
        "map must be requested exactly once on the converged winner"
    );
    assert!(res_rdo.target_met());
    let ____buf = zenwebp::decoder::decode_rgb(res_rdo.bytes()).unwrap();
    let (dw, dh) = (____buf.width(), ____buf.height());
    let _ = ____buf.into_vec::<u8>().unwrap();
    assert_eq!((dw, dh), (w, h));
    assert!(
        res_rdo.passes() > res_default.passes() && res_rdo.passes() <= res_default.passes() + 4,
        "expected 1..=4 refinement passes (default={}, rdo={})",
        res_default.passes(),
        res_rdo.passes()
    );
    assert!(
        res_rdo.score() >= res_default.score() - 1e-6
            || res_rdo.bytes().len() < res_default.bytes().len(),
        "refinement must not regress baseline winner: rdo=({:.2} dB, {} B) vs default=({:.2} dB, {} B)",
        res_rdo.score(),
        res_rdo.bytes().len(),
        res_default.score(),
        res_default.bytes().len(),
    );

    // 3. Works through PrepareReference + explicit map key + PrecomputedCues.
    let mut cue_vals = vec![0.2f32; (w * h) as usize];
    for y in 0..h {
        for x in (w / 2)..w {
            cue_vals[(y * w + x) as usize] = 1.0;
        }
    }
    let cues = PrecomputedCues::new(w, h)
        .with_cue_f32(
            CueSpec::new(CueKind::Saliency),
            w,
            h,
            MapGrid::new(w, h).unwrap(),
            cue_vals,
        )
        .unwrap();
    let m_prep = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let res_prep = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .with_spatial_cues(&cues)
    .encode_to_preparable_metric(
        &m_prep,
        &PsyTarget::new(34.0)
            .with_tolerance(0.5)
            .with_spatial_rdo(true)
            .with_map_key("mse.map"),
    )
    .unwrap();
    assert!(res_prep.target_met());
    let ____buf = zenwebp::decoder::decode_rgb(res_prep.bytes()).unwrap();
    let (pw, ph) = (____buf.width(), ____buf.height());
    let _ = ____buf.into_vec::<u8>().unwrap();
    assert_eq!((pw, ph), (w, h));
}

#[test]
fn psy_target_spatial_rdo_graceful_fallback_and_missing_key() {
    /// Score-only metric that refuses map requests with `UnsupportedRequest`.
    struct ScoreOnlyRefusingMetric;

    impl Metric for ScoreOnlyRefusingMetric {
        type Output = PsnrOutput;

        fn id(&self) -> MetricId {
            MetricId::new("psnr-nomap", implementation!(1))
        }

        fn score_specs(&self) -> &[ScoreSpec] {
            static SPECS: [ScoreSpec; 1] =
                [ScoreSpec::new_with_unit("psnr", Direction::Higher, "dB")
                    .with_perfect(f64::INFINITY)];
            &SPECS
        }

        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            if opts.diagnostics() {
                return fail(
                    MetricError::new(ErrorKind::UnsupportedRequest)
                        .with_message("maps not supported"),
                );
            }
            compute_psnr_mae(reference, candidate, opts)
        }
    }

    let (w, h) = (128u32, 128u32);
    let rgb = make_textured_rgb(w, h);

    // 1. Metric refuses default native map -> graceful fallback to score-only winner.
    let mut m = ScoreOnlyRefusingMetric;
    let res = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(
        &mut m,
        &PsyTarget::new(35.0)
            .with_tolerance(0.5)
            .with_spatial_rdo(true),
    )
    .unwrap();
    assert!(res.target_met());
    assert!(!res.spatial_rdo_applied());

    // 2. Explicit unknown map key returns EncodeError::Metric instead of silently succeeding.
    let mut m_map = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let err = EncodeRequest::lossy(
        &LossyConfig::new().with_method(4),
        &rgb,
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode_to_metric(
        &mut m_map,
        &PsyTarget::new(35.0)
            .with_tolerance(0.5)
            .with_spatial_rdo(true)
            .with_map_key("does.not.exist"),
    )
    .unwrap_err();
    assert!(
        matches!(err.error(), EncodeError::Metric(_)),
        "expected EncodeError::Metric for missing explicit map key, got {:?}",
        err.error()
    );
}

#[test]
fn psy_veto_deferred_laziness_rejection_damped_retry_and_errors() {
    /// Configurable veto metric tracking how many times it was warmed & evaluated.
    struct CountingVetoMetric {
        warm_calls: AtomicUsize,
        eval_calls: AtomicUsize,
        /// When true, call 1 (baseline) returns 10.0 and subsequent calls return 0.0 (huge regression).
        force_regress: bool,
        cancel_on_eval: bool,
    }

    struct VetoOut(f64);
    static VETO_SPEC: ScoreSpec =
        ScoreSpec::new("veto.score", Direction::Higher).with_perfect(100.0);

    impl Evaluation for VetoOut {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::once(Score::new(&VETO_SPEC, self.0))
        }
    }

    impl Metric for CountingVetoMetric {
        type Output = VetoOut;

        fn id(&self) -> MetricId {
            MetricId::new("counting-veto", implementation!(1))
        }

        fn score_specs(&self) -> &[ScoreSpec] {
            core::slice::from_ref(&VETO_SPEC)
        }

        fn evaluate(
            &mut self,
            _reference: &FrameView<'_>,
            _candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let n = self.eval_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.cancel_on_eval {
                return fail(MetricError::stopped(StopReason::Cancelled));
            }
            let val = if self.force_regress && n > 1 {
                0.0
            } else {
                10.0
            };
            Ok(VetoOut(val))
        }
    }

    struct PreparedCountingVeto<'a> {
        parent: &'a CountingVetoMetric,
    }

    impl WarmReference for PreparedCountingVeto<'_> {
        type Output = VetoOut;

        fn is_deterministic(&self) -> bool {
            true
        }

        fn evaluate(
            &mut self,
            _candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let n = self.parent.eval_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if self.parent.cancel_on_eval {
                return fail(MetricError::stopped(StopReason::Cancelled));
            }
            let val = if self.parent.force_regress && n > 1 {
                0.0
            } else {
                10.0
            };
            Ok(VetoOut(val))
        }
    }

    impl PrepareReference for CountingVetoMetric {
        type Prepared = PreparedCountingVeto<'static>;

        fn warm_reference(
            &self,
            _reference: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            opts.checkpoint()?;
            self.warm_calls.fetch_add(1, Ordering::Relaxed);
            // Not used directly; use PsnrMetric for preparable laziness below.
            fail(MetricError::new(ErrorKind::UnsupportedRequest))
        }
    }

    let (w, h) = (256u32, 256u32);
    let textured = make_textured_rgb(w, h);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            if x < w / 2 {
                rgb[i] = (x as u8).saturating_add(40);
                rgb[i + 1] = (y as u8).saturating_div(2).saturating_add(60);
                rgb[i + 2] = 120;
            } else {
                rgb[i] = textured[i];
                rgb[i + 1] = textured[i + 1];
                rgb[i + 2] = textured[i + 2];
            }
        }
    }

    let base_cfg = LossyConfig::new().with_method(5).with_quality(90.0);
    let base_target = PsyTarget::new(20.0).with_max_passes(1);
    let rdo_target = base_target.clone().with_spatial_rdo(true);

    // 1. Strict laziness: when spatial_rdo is false, veto metric is NEVER warmed or evaluated.
    let m_prim = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let veto_psnr = PsnrMetric::new();
    let res_off = EncodeRequest::lossy(&base_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_preparable_metric_with_veto(
            &m_prim,
            &base_target,
            &veto_psnr,
            &PsyVeto::new(0.1),
        )
        .unwrap();
    assert!(!res_off.spatial_rdo_applied());
    assert!(!res_off.spatial_rdo_vetoed());
    assert_eq!(veto_psnr.warm_calls.load(Ordering::Relaxed), 0);
    assert_eq!(veto_psnr.eval_calls.load(Ordering::Relaxed), 0);

    // 2. Permissive veto accepts spatial RDO (exercises preparable + Direction::Lower score_key).
    let veto_psnr2 = PsnrMetric::new();
    let res_ok = EncodeRequest::lossy(&base_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_preparable_metric_with_veto(
            &m_prim,
            &rdo_target,
            &veto_psnr2,
            &PsyVeto::new(5.0).with_score_key("mae"),
        )
        .unwrap();
    assert!(res_ok.target_met());
    assert!(res_ok.spatial_rdo_applied());
    assert!(!res_ok.spatial_rdo_vetoed());
    assert_eq!(veto_psnr2.warm_calls.load(Ordering::Relaxed), 1);

    // 3. Rejecting veto blocks spatial RDO, sets spatial_rdo_vetoed() == true,
    //    and preserves exact baseline bytes (both with and without damped_retry).
    let mut m_prim2 = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let mut veto_reject = CountingVetoMetric {
        warm_calls: AtomicUsize::new(0),
        eval_calls: AtomicUsize::new(0),
        force_regress: true,
        cancel_on_eval: false,
    };
    let res_vetoed = EncodeRequest::lossy(&base_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_metric_with_veto(
            &mut m_prim2,
            &rdo_target,
            &mut veto_reject,
            &PsyVeto::new(0.5).with_damped_retry(true),
        )
        .unwrap();
    assert!(veto_reject.eval_calls.load(Ordering::Relaxed) > 0);
    assert!(!res_vetoed.spatial_rdo_applied());
    assert!(res_vetoed.spatial_rdo_vetoed());
    assert_eq!(res_vetoed.bytes(), res_off.bytes());

    // 4. Prepared-reference veto entry point + cancellation propagation from veto metric.
    let mut m_prim3 = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let mut veto_cancel = CountingVetoMetric {
        warm_calls: AtomicUsize::new(0),
        eval_calls: AtomicUsize::new(0),
        force_regress: false,
        cancel_on_eval: true,
    };
    let err = EncodeRequest::lossy(&base_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_metric_with_veto(
            &mut m_prim3,
            &rdo_target,
            &mut veto_cancel,
            &PsyVeto::new(0.5),
        )
        .unwrap_err();
    assert!(matches!(
        err.error(),
        EncodeError::Cancelled(StopReason::Cancelled)
    ));

    // Prepared reference veto entry point works cleanly.
    let rv = FrameView::from(
        zenpsy_api::zenpixels::PixelView::from_bytes(
            &rgb,
            w,
            h,
            &zenpsy_api::zenpixels::formats::RGB8_SRGB,
        )
        .unwrap(),
    );
    let mut prep_prim = prepare_reference(&m_prim, &rv, EvalOpts::new()).unwrap();
    let mut prep_veto = prepare_reference(&veto_psnr2, &rv, EvalOpts::new()).unwrap();
    let res_prep = EncodeRequest::lossy(&base_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_prepared_metric_with_veto(
            &mut prep_prim,
            &rdo_target,
            &mut prep_veto,
            &PsyVeto::new(5.0),
        )
        .unwrap();
    assert!(res_prep.target_met());
    assert!(res_prep.spatial_rdo_applied());
    assert!(!res_prep.spatial_rdo_vetoed());
}

#[test]
fn metric_views_match_packed_and_refuse_materialization_before_scoring() {
    use zenpixels::{AlphaMode, BandSizing, Orientation, PixelBuf, PixelFormat, PixelView};

    let (w, h) = (64, 48);
    let rgb = make_textured_rgb(w, h);
    let cfg = LossyConfig::new();
    let target = PsyTarget::new(32.0);
    let mut metric = PsnrMetric::new();
    let expected = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_metric(&mut metric, &target)
        .unwrap();
    let fmt = PixelFormat::RGB8_SRGB;
    let view = PixelView::from_bytes(&rgb, w, h, &fmt).unwrap();
    let actual = EncodeRequest::lossy_view(&cfg, view.clone())
        .encode_to_metric(&mut metric, &target)
        .unwrap();
    assert_eq!(actual.bytes(), expected.bytes());
    assert_eq!(actual.score(), expected.score());

    let banded = PixelBuf::new_banded(w, h, &fmt, BandSizing::RowsPerBand(7)).unwrap();
    let linear = PixelBuf::new(w, h, PixelFormat::RGBF32_LINEAR).unwrap();
    let opaque = PixelBuf::new(
        w,
        h,
        PixelFormat::RGBA8_SRGB
            .with_alpha(AlphaMode::Opaque)
            .unwrap(),
    )
    .unwrap();
    let tiny = LossyConfig::new().with_max_memory(1);
    let mut unused = PsnrMetric::new();
    for (config, input) in [
        (&tiny, banded.as_view()),
        (&tiny, linear.as_view()),
        (&cfg, view.with_orientation(Orientation::Rotate90)),
        (&cfg, opaque.as_view()),
    ] {
        let err = EncodeRequest::lossy_view(config, input)
            .encode_to_metric(&mut unused, &target)
            .unwrap_err();
        assert!(matches!(
            err.error(),
            EncodeError::UnsupportedOperation(zencodec::UnsupportedOperation::PixelFormat)
        ));
    }
    let yuv = zenwebp::decoder::decode_yuv420(actual.bytes()).unwrap();
    let planar = EncodeRequest::lossy_planar(&cfg, yuv.as_view())
        .encode_to_metric(&mut unused, &target)
        .unwrap_err();
    assert!(matches!(
        planar.error(),
        EncodeError::UnsupportedOperation(zencodec::UnsupportedOperation::PixelFormat)
    ));
    assert_eq!(unused.eval_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn spatial_veto_scores_baseline_and_candidate() {
    // One primary pass at high quality leaves room to save bytes at a
    // permissive target, so spatial refinement must actually consult the veto.
    let (w, h) = (128, 96);
    let rgb = make_textured_rgb(w, h);
    let cfg = LossyConfig::new().with_quality(90.0);
    let target = PsyTarget::new(20.0)
        .with_max_passes(1)
        .with_spatial_rdo(true);
    let mut primary = MapPsnrMetric {
        map_requests: AtomicUsize::new(0),
    };
    let mut veto = PsnrMetric::new();
    veto.cancel_after_evals = Some(2);
    let err = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode_to_metric_with_veto(&mut primary, &target, &mut veto, &PsyVeto::new(0.0))
        .unwrap_err();
    assert!(matches!(
        err.error(),
        EncodeError::Cancelled(StopReason::Cancelled)
    ));
    assert_eq!(veto.eval_calls.load(Ordering::Relaxed), 2);
}

// ============================================================================
// zenpsy-api 16x16 PatchSession RDO tests
// ============================================================================

mod patch_rdo_tests {
    use super::*;
    use std::sync::{Arc, Mutex, PoisonError};
    use zenwebp::zenpsy_api::{
        EvaluationRef, PatchSession, PreparePatchSession, PreparedReference,
        zenpixels::{PixelRect, PixelView, formats},
    };
    use zenwebp::{PatchRdoConfig, PatchRdoStrategy};

    static WERR_SPEC: ScoreSpec = ScoreSpec::new("werr", Direction::Lower).with_perfect(0.0);
    static WQUAL_SPEC: ScoreSpec = ScoreSpec::new("wqual", Direction::Higher).with_perfect(100.0);
    static PATCH_DIAG_SPEC: ScoreSpec = ScoreSpec::new("diag", Direction::Unordered);

    struct WeightedOut {
        werr: f64,
        wqual: f64,
        diag: f64,
    }

    impl Evaluation for WeightedOut {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            [
                Score::new(&WERR_SPEC, self.werr),
                Score::new(&WQUAL_SPEC, self.wqual),
                Score::new(&PATCH_DIAG_SPEC, self.diag),
            ]
            .into_iter()
        }
    }

    /// Deterministic spatial pixel weight: emphasizes the left half and top-left
    /// quadrant strongly (`8x`–`12x`) and de-emphasizes the bottom-right (`0.25x`)
    /// so perceptual RDO has a strong incentive to move segments/lambdas away from
    /// VP8's unguided k-means assignment.
    fn pixel_weight(x: u32, y: u32, w: u32, h: u32) -> f64 {
        let left = x < w.div_ceil(2);
        let top = y < h.div_ceil(2);
        match (left, top) {
            (true, true) => 12.0,
            (true, false) => 6.0,
            (false, true) => 1.5,
            (false, false) => 0.25,
        }
    }

    #[derive(Default)]
    struct MockCounters {
        warm_calls: AtomicUsize,
        eval_calls: AtomicUsize,
        probe_calls: AtomicUsize,
        apply_calls: AtomicUsize,
        reset_calls: AtomicUsize,
        rects: Mutex<Vec<PixelRect>>,
        cancel_after_probes: Option<usize>,
        stop_flag_after_probes: Option<(usize, Arc<FlagStop>)>,
        stop_reason: Option<StopReason>,
    }

    struct WeightedPatchMetric {
        counters: Arc<MockCounters>,
    }

    impl WeightedPatchMetric {
        fn new() -> Self {
            Self {
                counters: Arc::new(MockCounters::default()),
            }
        }
    }

    struct PreparedWeightedPatch {
        ref_bytes: Vec<u8>,
        width: u32,
        height: u32,
        bpp: usize,
        counters: Arc<MockCounters>,
    }

    impl PreparedWeightedPatch {
        fn eval_full(&self, cand: &[u8]) -> WeightedOut {
            let mut sum = 0.0f64;
            let mut wsum = 0.0f64;
            let w = self.width as usize;
            let h = self.height as usize;
            for y in 0..h {
                for x in 0..w {
                    let wt = pixel_weight(x as u32, y as u32, self.width, self.height);
                    let o = (y * w + x) * self.bpp;
                    let mut px_err = 0.0f64;
                    for c in 0..self.bpp {
                        let d = f64::from(self.ref_bytes[o + c]) - f64::from(cand[o + c]);
                        px_err += d * d;
                    }
                    sum += wt * (px_err / self.bpp as f64);
                    wsum += wt;
                }
            }
            let werr = (sum / wsum.max(1.0)).sqrt();
            WeightedOut {
                werr,
                wqual: 100.0 - werr,
                diag: wsum,
            }
        }
    }

    struct WeightedPatchSession<'a> {
        parent: &'a PreparedWeightedPatch,
        live_bytes: Vec<u8>,
        running_sum: f64,
        weight_sum: f64,
    }

    impl WeightedPatchSession<'_> {
        fn output_for_sum(&self, sum: f64) -> WeightedOut {
            let werr = (sum.max(0.0) / self.weight_sum.max(1.0)).sqrt();
            WeightedOut {
                werr,
                wqual: 100.0 - werr,
                diag: self.weight_sum,
            }
        }

        fn patch_delta_sum(&self, region: PixelRect, patch: &FrameView<'_>) -> MetricResult<f64> {
            let FrameView::Packed(p) = patch else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let bpp = self.parent.bpp;
            let w = self.parent.width as usize;
            let mut delta = 0.0f64;
            for py in 0..region.height {
                let row = p.row(py);
                let fy = (region.y + py) as usize;
                for px in 0..region.width {
                    let fx = (region.x + px) as usize;
                    let wt =
                        pixel_weight(fx as u32, fy as u32, self.parent.width, self.parent.height);
                    let fo = (fy * w + fx) * bpp;
                    let po = (px as usize) * bpp;
                    let mut old_err = 0.0f64;
                    let mut new_err = 0.0f64;
                    for c in 0..bpp {
                        let r = f64::from(self.parent.ref_bytes[fo + c]);
                        let od = r - f64::from(self.live_bytes[fo + c]);
                        let nd = r - f64::from(row[po + c]);
                        old_err += od * od;
                        new_err += nd * nd;
                    }
                    delta += wt * ((new_err - old_err) / bpp as f64);
                }
            }
            Ok(delta)
        }
    }

    impl Metric for WeightedPatchMetric {
        type Output = WeightedOut;

        fn id(&self) -> MetricId {
            MetricId::new("weighted-patch-mock", implementation!(1))
        }

        fn score_specs(&self) -> &[ScoreSpec] {
            static SPECS: [ScoreSpec; 3] = [
                ScoreSpec::new("werr", Direction::Lower).with_perfect(0.0),
                ScoreSpec::new("wqual", Direction::Higher).with_perfect(100.0),
                ScoreSpec::new("diag", Direction::Unordered),
            ];
            &SPECS
        }

        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            let mut prep = self.warm_reference(reference, opts)?;
            prep.evaluate(candidate, opts)
        }
    }

    impl WarmReference for PreparedWeightedPatch {
        type Output = WeightedOut;

        fn is_deterministic(&self) -> bool {
            true
        }

        fn evaluate(
            &mut self,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            self.counters.eval_calls.fetch_add(1, Ordering::Relaxed);
            let FrameView::Packed(c) = candidate else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let mut buf = Vec::with_capacity((self.width * self.height) as usize * self.bpp);
            for y in 0..self.height {
                buf.extend_from_slice(&c.row(y)[..(self.width as usize) * self.bpp]);
            }
            Ok(self.eval_full(&buf))
        }
    }

    impl PrepareReference for WeightedPatchMetric {
        type Prepared = PreparedWeightedPatch;

        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            opts.checkpoint()?;
            self.counters.warm_calls.fetch_add(1, Ordering::Relaxed);
            let FrameView::Packed(p) = reference else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let bpp = if p.format() == &formats::RGBA8_SRGB {
                4
            } else if p.format() == &formats::RGB8_SRGB {
                3
            } else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let mut ref_bytes = Vec::with_capacity((p.width() * p.height()) as usize * bpp);
            for y in 0..p.height() {
                ref_bytes.extend_from_slice(&p.row(y)[..(p.width() as usize) * bpp]);
            }
            Ok(PreparedWeightedPatch {
                ref_bytes,
                width: p.width(),
                height: p.height(),
                bpp,
                counters: Arc::clone(&self.counters),
            })
        }
    }

    impl PreparePatchSession for PreparedWeightedPatch {
        type Session<'a>
            = WeightedPatchSession<'a>
        where
            Self: 'a;

        fn warm_patch_session<'a>(
            &'a self,
            baseline: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Session<'a>> {
            opts.checkpoint()?;
            let FrameView::Packed(b) = baseline else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let mut live_bytes = Vec::with_capacity((self.width * self.height) as usize * self.bpp);
            for y in 0..self.height {
                live_bytes.extend_from_slice(&b.row(y)[..(self.width as usize) * self.bpp]);
            }
            let mut running_sum = 0.0f64;
            let mut weight_sum = 0.0f64;
            let w = self.width as usize;
            let h = self.height as usize;
            for y in 0..h {
                for x in 0..w {
                    let wt = pixel_weight(x as u32, y as u32, self.width, self.height);
                    let o = (y * w + x) * self.bpp;
                    let mut px_err = 0.0f64;
                    for c in 0..self.bpp {
                        let d = f64::from(self.ref_bytes[o + c]) - f64::from(live_bytes[o + c]);
                        px_err += d * d;
                    }
                    running_sum += wt * (px_err / self.bpp as f64);
                    weight_sum += wt;
                }
            }
            Ok(WeightedPatchSession {
                parent: self,
                live_bytes,
                running_sum,
                weight_sum,
            })
        }
    }

    impl PatchSession for WeightedPatchSession<'_> {
        type Output = WeightedOut;

        fn is_deterministic(&self) -> bool {
            true
        }

        fn with_current(
            &self,
            consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
        ) -> MetricResult<()> {
            let out = self.output_for_sum(self.running_sum);
            consumer(&EvaluationRef::new(&out))
        }

        fn reset_candidate(
            &mut self,
            baseline: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            self.parent
                .counters
                .reset_calls
                .fetch_add(1, Ordering::Relaxed);
            let fresh = self.parent.warm_patch_session(baseline, opts)?;
            self.live_bytes = fresh.live_bytes;
            self.running_sum = fresh.running_sum;
            Ok(self.output_for_sum(self.running_sum))
        }

        fn probe_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let count = self
                .parent
                .counters
                .probe_calls
                .fetch_add(1, Ordering::Relaxed)
                + 1;
            if let Some((limit, ref flag)) = self.parent.counters.stop_flag_after_probes
                && count >= limit
            {
                flag.0.store(true, Ordering::Relaxed);
            }
            if let Some(limit) = self.parent.counters.cancel_after_probes
                && count >= limit
            {
                let reason = self
                    .parent
                    .counters
                    .stop_reason
                    .unwrap_or(StopReason::Cancelled);
                return fail(MetricError::stopped(reason));
            }
            let delta = self.patch_delta_sum(region, patch)?;
            Ok(self.output_for_sum(self.running_sum + delta))
        }

        fn apply_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            self.parent
                .counters
                .apply_calls
                .fetch_add(1, Ordering::Relaxed);
            self.parent
                .counters
                .rects
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(region);
            let delta = self.patch_delta_sum(region, patch)?;
            let FrameView::Packed(p) = patch else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput));
            };
            let bpp = self.parent.bpp;
            let w = self.parent.width as usize;
            for py in 0..region.height {
                let row = p.row(py);
                let fy = (region.y + py) as usize;
                let dst_start = (fy * w + region.x as usize) * bpp;
                let row_bytes = (region.width as usize) * bpp;
                self.live_bytes[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&row[..row_bytes]);
            }
            self.running_sum += delta;
            Ok(self.output_for_sum(self.running_sum))
        }
    }

    fn eval_weighted_err_rgb(src: &[u8], dec: &[u8], w: u32, h: u32) -> f64 {
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                let wt = pixel_weight(x, y, w, h);
                let o = ((y * w + x) * 3) as usize;
                let mut e = 0.0f64;
                for c in 0..3 {
                    let d = f64::from(src[o + c]) - f64::from(dec[o + c]);
                    e += d * d;
                }
                sum += wt * (e / 3.0);
                wsum += wt;
            }
        }
        (sum / wsum.max(1.0)).sqrt()
    }

    /// Verify disabled axes match stock bit-for-bit with zero probes.
    #[test]
    fn patch_rdo_disabled_axes_match_stock_bit_exact() {
        let (w, h) = (96u32, 80u32);
        let rgb = make_textured_rgb(w, h);
        let disabled = PatchRdoConfig::new()
            .with_race_segments(false)
            .with_race_lambda(false);

        for (q, method) in [(50.0f32, 4u8), (75.0, 6), (90.0, 6)] {
            let cfg = LossyConfig::new().with_quality(q).with_method(method);
            let stock = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode()
                .unwrap();
            let metric = WeightedPatchMetric::new();
            let res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode_with_patch_rdo(&metric, &disabled)
                .unwrap();
            assert_eq!(
                res.bytes(),
                stock.as_slice(),
                "disabled PatchRdoConfig must be bit-identical to stock at q={q} m={method}"
            );
            assert_eq!(res.patch_probes(), 0);
            assert_eq!(res.segment_changes(), 0);
            assert_eq!(res.rate_lambda(), 0.0);
            assert_eq!(metric.counters.probe_calls.load(Ordering::Relaxed), 0);
        }
    }

    /// Mixed-content 128x128 image combining smooth gradients, medium waves,
    /// and crisp textured regions so VP8's 4 segments span a realistic quantizer
    /// range (mirroring real photos/UI content).
    fn make_mixed_contrast_rgb(w: u32, h: u32) -> Vec<u8> {
        let base = make_textured_rgb(w, h);
        let mut out = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 3) as usize;
                let tx = (x / 16) % 2;
                let ty = (y / 16) % 2;
                if tx == 0 && ty == 0 {
                    // Smooth gradient macroblocks (low DCT activity -> coarse stock segment)
                    out[i] = ((x * 160 / w.max(1)) as u8).saturating_add(40);
                    out[i + 1] = ((y * 150 / h.max(1)) as u8).saturating_add(50);
                    out[i + 2] = 110u8.saturating_add(((x + y) / 4) as u8);
                } else if tx == 1 && ty == 1 {
                    // High-contrast crisp detail macroblocks (high activity -> fine stock segment)
                    let pat = if ((x / 2) + (y / 2)) % 2 == 0 {
                        48i32
                    } else {
                        -48
                    };
                    out[i] = (i32::from(base[i]) + pat).clamp(0, 255) as u8;
                    out[i + 1] = (i32::from(base[i + 1]) - pat / 2).clamp(0, 255) as u8;
                    out[i + 2] = (i32::from(base[i + 2]) + pat / 3).clamp(0, 255) as u8;
                } else {
                    out[i] = base[i];
                    out[i + 1] = base[i + 1];
                    out[i + 2] = base[i + 2];
                }
            }
        }
        out
    }

    /// Verify 6-probe coordinate descent vs 12-probe exhaustive, RD reduction,
    /// single reference warming, Direction::Higher/Lower parity, explicit
    /// rate_lambda, and PreparedReference reuse.
    #[test]
    fn patch_rdo_coordinate_descent_vs_exhaustive_reduces_perceptual_rd_cost() {
        let (w, h) = (128u32, 128u32);
        let rgb = make_mixed_contrast_rgb(w, h);
        let num_mb = ((w / 16) * (h / 16)) as u64;
        let cfg = LossyConfig::new().with_quality(65.0).with_method(6);

        let (stock, stock_stats) = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_stats()
            .unwrap();
        let stock_dec = zenwebp::decoder::decode_rgb(&stock)
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        let stock_err = eval_weighted_err_rgb(&rgb, &stock_dec, w, h);

        // 1. Default CoordinateDescent via encode_with_patch_rdo (Direction::Lower).
        let metric_cd = WeightedPatchMetric::new();
        let res_cd = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&metric_cd, &PatchRdoConfig::new())
            .unwrap();
        assert_eq!(
            metric_cd.counters.warm_calls.load(Ordering::Relaxed),
            1,
            "reference must warm once"
        );
        assert_eq!(
            metric_cd.counters.eval_calls.load(Ordering::Relaxed),
            0,
            "calibration runs via shared PatchSession, not &mut WarmReference::evaluate"
        );
        assert_eq!(
            metric_cd.counters.reset_calls.load(Ordering::Relaxed),
            2,
            "empirical calibration must reset PatchSession for q_hi and baseline once each"
        );
        assert_eq!(
            metric_cd.counters.apply_calls.load(Ordering::Relaxed) as u64,
            num_mb
        );
        // 4 segments + 2 remaining lambdas = 6 probes/MB (at most 6*num_mb).
        assert!(
            res_cd.patch_probes() > 0 && res_cd.patch_probes() <= 6 * num_mb,
            "expected <= 6 probes/MB, got {} for {num_mb} MBs",
            res_cd.patch_probes()
        );
        assert!(
            res_cd.segment_changes() > 0,
            "weighted perceptual metric should shift VP8 segments"
        );
        assert!(res_cd.rate_lambda() > 0.0 && res_cd.rate_lambda().is_finite());
        assert_ne!(res_cd.bytes(), stock.as_slice());

        let dec_cd = zenwebp::decoder::decode_rgb(res_cd.bytes())
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        let err_cd = eval_weighted_err_rgb(&rgb, &dec_cd, w, h);
        let mu = res_cd.rate_lambda();

        // Compare against stock encoded at the SAME byte budget (iso-bitrate):
        // PatchSession RDO must achieve strictly lower weighted perceptual error
        // at matched size AND strictly lower Lagrangian RD cost!
        let stock_iso = EncodeRequest::lossy(
            &LossyConfig::new()
                .with_method(6)
                .with_target_size(res_cd.bytes().len() as u32),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode()
        .unwrap();
        let stock_iso_dec = zenwebp::decoder::decode_rgb(&stock_iso)
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        let stock_iso_err = eval_weighted_err_rgb(&rgb, &stock_iso_dec, w, h);
        let stock_rd = stock_err + mu * (stock.len() as f64 * 8.0);
        let cd_rd = err_cd + mu * (res_cd.bytes().len() as f64 * 8.0);
        eprintln!(
            "[mock weighted RDO] seg_q={:?} stock_q65=({} B, err={stock_err:.3}, rd={stock_rd:.3}) stock_iso=({} B, err={stock_iso_err:.3}) cd=({} B, err={err_cd:.3}, rd={cd_rd:.3}, probes={}, segchg={}, mu={mu:.2e})",
            stock_stats.segment_quant,
            stock.len(),
            stock_iso.len(),
            res_cd.bytes().len(),
            res_cd.patch_probes(),
            res_cd.segment_changes(),
        );
        assert!(
            err_cd < stock_iso_err && cd_rd < stock_rd,
            "CoordinateDescent must beat stock on both iso-bitrate error and RD cost: cd=(err={err_cd:.3}, rd={cd_rd:.3}, {} B) vs stock=(err={stock_err:.3}, rd={stock_rd:.3}, {} B) stock_iso=(err={stock_iso_err:.3}, {} B)",
            res_cd.bytes().len(),
            stock.len(),
            stock_iso.len()
        );

        // 2. Exhaustive 12-probe vs CoordinateDescent 6-probe via shared PreparedReference.
        let metric_shared = WeightedPatchMetric::new();
        let ref_view =
            FrameView::from(PixelView::from_bytes(&rgb, w, h, &formats::RGB8_SRGB).unwrap());
        let prepared: PreparedReference<_> =
            prepare_reference(&metric_shared, &ref_view, EvalOpts::new()).unwrap();

        let res_exh = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_prepared_patch_rdo(
                &prepared,
                &PatchRdoConfig::new().with_strategy(PatchRdoStrategy::Exhaustive),
            )
            .unwrap();
        assert!(
            res_exh.patch_probes() > res_cd.patch_probes(),
            "Exhaustive ({}) should probe strictly more candidates than CoordinateDescent ({})",
            res_exh.patch_probes(),
            res_cd.patch_probes()
        );
        let dec_exh = zenwebp::decoder::decode_rgb(res_exh.bytes())
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        let err_exh = eval_weighted_err_rgb(&rgb, &dec_exh, w, h);
        let stock_iso_exh = EncodeRequest::lossy(
            &LossyConfig::new()
                .with_method(6)
                .with_target_size(res_exh.bytes().len() as u32),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .encode()
        .unwrap();
        let stock_iso_exh_dec = zenwebp::decoder::decode_rgb(&stock_iso_exh)
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        let stock_iso_exh_err = eval_weighted_err_rgb(&rgb, &stock_iso_exh_dec, w, h);
        eprintln!(
            "[mock weighted RDO] exh=({} B, err={err_exh:.3}, probes={}) vs stock_iso_exh=({} B, err={stock_iso_exh_err:.3})",
            res_exh.bytes().len(),
            res_exh.patch_probes(),
            stock_iso_exh.len(),
        );
        assert!(
            err_exh < stock_iso_exh_err,
            "Exhaustive must beat iso-bitrate stock on weighted error: exh={err_exh:.3} ({} B) vs stock_iso={stock_iso_exh_err:.3} ({} B)",
            res_exh.bytes().len(),
            stock_iso_exh.len()
        );

        // 3. Direction::Higher ("wqual") matches Direction::Lower ("werr") bit-for-bit
        //    since wqual = 100 - werr has identical negated gradient and identical mu!
        let res_higher = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_prepared_patch_rdo(
                &prepared,
                &PatchRdoConfig::new().with_score_key("wqual"),
            )
            .unwrap();
        assert_eq!(
            res_higher.bytes(),
            res_cd.bytes(),
            "Direction::Higher mirror score must produce identical decisions to Direction::Lower"
        );
        assert_eq!(
            metric_shared.counters.warm_calls.load(Ordering::Relaxed),
            1,
            "reused PreparedReference must warm only once across multiple encodes"
        );

        // 4. Explicit rate_lambda skips the 2 calibration evaluations completely.
        let metric_expl = WeightedPatchMetric::new();
        let res_expl = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&metric_expl, &PatchRdoConfig::new().with_rate_lambda(mu))
            .unwrap();
        assert_eq!(
            metric_expl.counters.eval_calls.load(Ordering::Relaxed),
            0,
            "explicit rate_lambda must skip calibration evaluations"
        );
        assert_eq!(
            metric_expl.counters.reset_calls.load(Ordering::Relaxed),
            0,
            "explicit rate_lambda must skip calibration session resets"
        );
        assert_eq!(res_expl.bytes(), res_cd.bytes());

        // 5. Lambda-only race (race_segments=false) keeps segment_changes == 0;
        //    race_intra_modes=true and include_segment_cost=false also work cleanly.
        let res_lam = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_prepared_patch_rdo(
                &prepared,
                &PatchRdoConfig::new().with_race_segments(false),
            )
            .unwrap();
        assert_eq!(res_lam.segment_changes(), 0);
        assert_eq!(res_lam.patch_probes(), 3 * num_mb);

        let res_i4 = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_prepared_patch_rdo(
                &prepared,
                &PatchRdoConfig::new()
                    .with_race_intra_modes(true)
                    .with_include_segment_cost(false),
            )
            .unwrap();
        assert!(res_i4.patch_probes() >= res_cd.patch_probes());
        let dec_i4 = zenwebp::decoder::decode_rgb(res_i4.bytes()).unwrap();
        assert_eq!((dec_i4.width(), dec_i4.height()), (w, h));
    }

    /// Verify non-16-aligned dimensions, all methods (0..=6), single-segment mode,
    /// and pixel-exact agreement with independent libwebp (`webpx`) decoder.
    #[test]
    fn patch_rdo_non_16_aligned_dimensions_methods_and_libwebp_decode() {
        for (w, h) in [(1u32, 1u32), (15, 15), (17, 31), (33, 19), (49, 37)] {
            let rgb = make_textured_rgb(w, h);
            let cfg = LossyConfig::new().with_quality(70.0).with_method(6);
            let metric = WeightedPatchMetric::new();
            let res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode_with_patch_rdo(&metric, &PatchRdoConfig::new())
                .unwrap();

            let mb_w = w.div_ceil(16);
            let mb_h = h.div_ceil(16);
            let rects = metric
                .counters
                .rects
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            assert_eq!(rects.len(), (mb_w * mb_h) as usize);
            for (idx, r) in rects.iter().enumerate() {
                let mbx = (idx as u32) % mb_w;
                let mby = (idx as u32) / mb_w;
                let exp_w = (w - mbx * 16).min(16);
                let exp_h = (h - mby * 16).min(16);
                assert_eq!(*r, PixelRect::new(mbx * 16, mby * 16, exp_w, exp_h));
            }

            let zen_dec = zenwebp::decoder::decode_rgb(res.bytes()).unwrap();
            assert_eq!((zen_dec.width(), zen_dec.height()), (w, h));
            let zen_px = zen_dec.into_vec::<u8>().unwrap();

            #[cfg(not(target_arch = "wasm32"))]
            {
                let (lib_px, lw, lh) = webpx::decode_rgb(res.bytes()).unwrap();
                assert_eq!((lw, lh), (w, h));
                assert_eq!(
                    zen_px, lib_px,
                    "zenwebp and libwebp decoders must match pixel-for-pixel on {w}x{h}"
                );
            }
        }

        // Methods 0, 1, 2, 4, 6 + single-segment (segments=1) must never panic.
        let (w, h) = (33u32, 19u32);
        let rgb = make_textured_rgb(w, h);
        for (method, segs) in [(0u8, 4u8), (1, 4), (2, 4), (4, 4), (6, 1)] {
            let cfg = LossyConfig::new()
                .with_quality(72.0)
                .with_method(method)
                .with_segments(segs);
            let metric = WeightedPatchMetric::new();
            let res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode_with_patch_rdo(&metric, &PatchRdoConfig::new())
                .unwrap();
            let dec = zenwebp::decoder::decode_rgb(res.bytes()).unwrap();
            assert_eq!((dec.width(), dec.height()), (w, h));
        }
    }

    /// Verify RGBA8 (transparent), BGR8, strided RGB8, PixelView, and error contracts.
    #[test]
    fn patch_rdo_formats_views_and_error_contracts() {
        let (w, h) = (64u32, 48u32);
        let rgb = make_textured_rgb(w, h);
        let rgba = make_textured_rgba(w, h);
        let cfg = LossyConfig::new().with_quality(70.0).with_method(6);
        let rdo = PatchRdoConfig::new();

        // Reference RGB8 output
        let m_rgb = WeightedPatchMetric::new();
        let res_rgb = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m_rgb, &rdo)
            .unwrap();

        // BGR8 and strided RGB8 and PixelView must match packed RGB8 bit-for-bit.
        let bgr: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[2], p[1], p[0]])
            .collect();
        let m_bgr = WeightedPatchMetric::new();
        let res_bgr = EncodeRequest::lossy(&cfg, &bgr, PixelLayout::Bgr8, w, h)
            .encode_with_patch_rdo(&m_bgr, &rdo)
            .unwrap();
        assert_eq!(res_bgr.bytes(), res_rgb.bytes());

        let stride_px = (w as usize) + 9;
        let mut strided = vec![0x5Au8; stride_px * (h as usize) * 3];
        for y in 0..(h as usize) {
            strided[y * stride_px * 3..y * stride_px * 3 + (w as usize) * 3]
                .copy_from_slice(&rgb[y * (w as usize) * 3..(y + 1) * (w as usize) * 3]);
        }
        let m_strided = WeightedPatchMetric::new();
        let res_strided = EncodeRequest::lossy(&cfg, &strided, PixelLayout::Rgb8, w, h)
            .with_stride(stride_px)
            .encode_with_patch_rdo(&m_strided, &rdo)
            .unwrap();
        assert_eq!(res_strided.bytes(), res_rgb.bytes());

        let view = PixelView::from_bytes(&rgb, w, h, &formats::RGB8_SRGB).unwrap();
        let m_view = WeightedPatchMetric::new();
        let res_view = EncodeRequest::lossy_view(&cfg, view)
            .encode_with_patch_rdo(&m_view, &rdo)
            .unwrap();
        assert_eq!(res_view.bytes(), res_rgb.bytes());

        // RGBA8 with real transparency (lossless alpha & quantized alpha_quality=70).
        for aq in [100u8, 70] {
            let acfg = LossyConfig::new()
                .with_quality(70.0)
                .with_method(6)
                .with_alpha_quality(aq);
            let m_rgba = WeightedPatchMetric::new();
            let res_rgba = EncodeRequest::lossy(&acfg, &rgba, PixelLayout::Rgba8, w, h)
                .encode_with_patch_rdo(&m_rgba, &rdo)
                .unwrap();
            let dec = zenwebp::decoder::decode_rgba(res_rgba.bytes())
                .unwrap()
                .into_vec::<u8>()
                .unwrap();
            if aq == 100 {
                for (orig, d) in rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dec.as_chunks::<4>().0.iter())
                {
                    assert_eq!(orig[3], d[3], "lossless alpha must be preserved");
                }
            }
        }

        // Error contracts: lossless, unordered score, missing score key, Yuv420.
        let m_err = WeightedPatchMetric::new();
        let err_ll = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m_err, &rdo)
            .unwrap_err();
        assert!(matches!(
            err_ll.error(),
            EncodeError::UnsupportedOperation(zencodec::UnsupportedOperation::EncodePolicy)
        ));

        let err_unord = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m_err, &PatchRdoConfig::new().with_score_key("diag"))
            .unwrap_err();
        assert!(matches!(err_unord.error(), EncodeError::Metric(_)));

        let err_missing = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m_err, &PatchRdoConfig::new().with_score_key("nope"))
            .unwrap_err();
        assert!(matches!(err_missing.error(), EncodeError::Metric(_)));

        let err_yuv = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Yuv420, w, h)
            .encode_with_patch_rdo(&m_err, &rdo)
            .unwrap_err();
        assert!(matches!(
            err_yuv.error(),
            EncodeError::UnsupportedOperation(zencodec::UnsupportedOperation::PixelFormat)
        ));
    }

    /// Verify how-far Pulse & Stop cancellation stops within <= 20 ms and
    /// maps ErrorKind::Stopped to EncodeError::Cancelled.
    #[test]
    fn patch_rdo_how_far_cancellation_and_progress() {
        let (w, h) = (128u32, 128u32);
        let rgb = make_textured_rgb(w, h);
        let cfg = LossyConfig::new().with_quality(70.0).with_method(6);

        // 1. Pre-cancelled Stop token fails immediately with 0 probes.
        let pre_stop = FlagStop(AtomicBool::new(true));
        let m0 = WeightedPatchMetric::new();
        let err0 = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .with_stop(&pre_stop)
            .encode_with_patch_rdo(&m0, &PatchRdoConfig::new())
            .unwrap_err();
        assert!(matches!(
            err0.error(),
            EncodeError::Cancelled(StopReason::Cancelled)
        ));
        assert_eq!(m0.counters.probe_calls.load(Ordering::Relaxed), 0);

        // 2. Mid-MB-loop cancellation via how_far::Pulse (trips on 5th probe).
        let mid_flag = Arc::new(FlagStop(AtomicBool::new(false)));
        let mid_pulse = zenwebp::StopOnly::borrowed(mid_flag.as_ref());
        let m1 = WeightedPatchMetric {
            counters: Arc::new(MockCounters {
                stop_flag_after_probes: Some((5, Arc::clone(&mid_flag))),
                ..MockCounters::default()
            }),
        };
        let t0 = std::time::Instant::now();
        let err1 = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .with_pulse(&mid_pulse)
            .encode_with_patch_rdo(&m1, &PatchRdoConfig::new().with_rate_lambda(1e-3))
            .unwrap_err();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(matches!(
            err1.error(),
            EncodeError::Cancelled(StopReason::Cancelled)
        ));
        let probes_before_stop = m1.counters.probe_calls.load(Ordering::Relaxed);
        assert!(
            probes_before_stop <= 6,
            "must cancel promptly after 5th probe, ran {probes_before_stop} probes"
        );
        // After calibration is skipped, 5 probes + baseline should cancel well within 20 ms
        // (allow generous debug-build margin while asserting promptness in release).
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 20.0,
            "mid-loop cancellation took {elapsed_ms:.2} ms (limit 20 ms)"
        );
        let _ = elapsed_ms;

        // 3. PatchSession returning ErrorKind::Stopped(TimedOut) maps to EncodeError::Cancelled.
        let m2 = WeightedPatchMetric {
            counters: Arc::new(MockCounters {
                cancel_after_probes: Some(3),
                stop_reason: Some(StopReason::TimedOut),
                ..MockCounters::default()
            }),
        };
        let err2 = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m2, &PatchRdoConfig::new().with_rate_lambda(1e-3))
            .unwrap_err();
        assert!(matches!(
            err2.error(),
            EncodeError::Cancelled(StopReason::TimedOut)
        ));

        // 4. DiagnosticPulse + Profiler audits zero protocol findings & <=20 ms gaps.
        let profiler =
            how_far_really::profile::Profiler::new(how_far_really::profile::StdClock::new(), 4096);
        let tree = how_far_along::PulseTree::new(
            how_far_along::Phase::new("patch-rdo", how_far::Total::Unknown),
            zenwebp::Unstoppable,
        );
        let diag = how_far_really::diagnostics::DiagnosticPulse::new(tree, &profiler);
        let observer = diag.observer();
        let m3 = WeightedPatchMetric::new();
        let res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, 64, 64)
            .with_pulse(&diag)
            .encode_with_patch_rdo(&m3, &PatchRdoConfig::new())
            .unwrap();
        assert!(res.patch_probes() > 0);
        diag.finish(how_far::Outcome::Succeeded).unwrap();
        profiler.operation_returned();
        let trace = profiler.snapshot().with_progress(observer.snapshot());
        let findings = trace.diagnose(&how_far_really::diagnostics::Options::default());
        let proto: Vec<_> = findings
            .iter()
            .filter(|f| {
                matches!(
                    f.kind,
                    how_far_really::diagnostics::Kind::AbandonedPhase
                        | how_far_really::diagnostics::Kind::CountMismatch
                        | how_far_really::diagnostics::Kind::ProtocolMisuse
                        | how_far_really::diagnostics::Kind::InvalidReport
                        | how_far_really::diagnostics::Kind::StopOutcomeMismatch
                        | how_far_really::diagnostics::Kind::UnobservedCancellation
                )
            })
            .collect();
        assert!(
            proto.is_empty(),
            "unexpected how-far protocol findings: {proto:?}"
        );
    }

    /// Real perceptual metric integration test using `fast-ssim2` behind
    /// `zenpsy_api::PreparePatchSession` + independent `webpx` (`libwebp`) decode.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn patch_rdo_real_fast_ssim2_patch_session() {
        static SSIM2_PATCH_SPEC: ScoreSpec =
            ScoreSpec::new("ssimulacra2", Direction::Higher).with_perfect(100.0);

        struct Ssim2Out(f64);
        impl Evaluation for Ssim2Out {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                core::iter::once(Score::new(&SSIM2_PATCH_SPEC, self.0))
            }
        }

        struct FastSsim2PatchMetric;
        struct PreparedFastSsim2 {
            ref_rgb: Vec<u8>,
            width: u32,
            height: u32,
        }
        struct FastSsim2Session<'a> {
            parent: &'a PreparedFastSsim2,
            live_rgb: Vec<u8>,
            scratch_rgb: Vec<u8>,
            current_score: f64,
        }

        fn ssim2_rgb(src: &[u8], dst: &[u8], w: u32, h: u32) -> f64 {
            let stride = (w as usize) * 3;
            let a = fast_ssim2::PixelSlice::new(
                src,
                w,
                h,
                stride,
                fast_ssim2::PixelDescriptor::RGB8_SRGB,
            )
            .unwrap();
            let b = fast_ssim2::PixelSlice::new(
                dst,
                w,
                h,
                stride,
                fast_ssim2::PixelDescriptor::RGB8_SRGB,
            )
            .unwrap();
            fast_ssim2::compute_ssimulacra2(&a, &b).unwrap()
        }

        impl Metric for FastSsim2PatchMetric {
            type Output = Ssim2Out;
            fn id(&self) -> MetricId {
                MetricId::new("fast-ssim2-patch", implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                core::slice::from_ref(&SSIM2_PATCH_SPEC)
            }
            fn evaluate(
                &mut self,
                reference: &FrameView<'_>,
                candidate: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                let mut p = self.warm_reference(reference, opts)?;
                p.evaluate(candidate, opts)
            }
        }

        impl WarmReference for PreparedFastSsim2 {
            type Output = Ssim2Out;
            fn is_deterministic(&self) -> bool {
                true
            }
            fn evaluate(
                &mut self,
                candidate: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                opts.checkpoint()?;
                let FrameView::Packed(c) = candidate else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                let mut buf = Vec::with_capacity((self.width * self.height) as usize * 3);
                for y in 0..self.height {
                    buf.extend_from_slice(&c.row(y)[..(self.width as usize) * 3]);
                }
                Ok(Ssim2Out(ssim2_rgb(
                    &self.ref_rgb,
                    &buf,
                    self.width,
                    self.height,
                )))
            }
        }

        impl PrepareReference for FastSsim2PatchMetric {
            type Prepared = PreparedFastSsim2;
            fn warm_reference(
                &self,
                reference: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                opts.checkpoint()?;
                let FrameView::Packed(p) = reference else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                let mut ref_rgb = Vec::with_capacity((p.width() * p.height()) as usize * 3);
                for y in 0..p.height() {
                    ref_rgb.extend_from_slice(&p.row(y)[..(p.width() as usize) * 3]);
                }
                Ok(PreparedFastSsim2 {
                    ref_rgb,
                    width: p.width(),
                    height: p.height(),
                })
            }
        }

        impl PreparePatchSession for PreparedFastSsim2 {
            type Session<'a>
                = FastSsim2Session<'a>
            where
                Self: 'a;

            fn warm_patch_session<'a>(
                &'a self,
                baseline: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                opts.checkpoint()?;
                let FrameView::Packed(b) = baseline else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                let mut live_rgb = Vec::with_capacity((self.width * self.height) as usize * 3);
                for y in 0..self.height {
                    live_rgb.extend_from_slice(&b.row(y)[..(self.width as usize) * 3]);
                }
                let current_score = ssim2_rgb(&self.ref_rgb, &live_rgb, self.width, self.height);
                let scratch_rgb = live_rgb.clone();
                Ok(FastSsim2Session {
                    parent: self,
                    live_rgb,
                    scratch_rgb,
                    current_score,
                })
            }
        }

        impl PatchSession for FastSsim2Session<'_> {
            type Output = Ssim2Out;
            fn is_deterministic(&self) -> bool {
                true
            }
            fn with_current(
                &self,
                consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                let out = Ssim2Out(self.current_score);
                consumer(&EvaluationRef::new(&out))
            }
            fn reset_candidate(
                &mut self,
                baseline: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                opts.checkpoint()?;
                let fresh = self.parent.warm_patch_session(baseline, opts)?;
                self.live_rgb = fresh.live_rgb;
                self.current_score = fresh.current_score;
                Ok(Ssim2Out(self.current_score))
            }
            fn probe_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                opts.checkpoint()?;
                let FrameView::Packed(p) = patch else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                self.scratch_rgb.copy_from_slice(&self.live_rgb);
                let w = self.parent.width as usize;
                for py in 0..region.height {
                    let row = p.row(py);
                    let dst = ((region.y + py) as usize * w + region.x as usize) * 3;
                    let n = (region.width as usize) * 3;
                    self.scratch_rgb[dst..dst + n].copy_from_slice(&row[..n]);
                }
                let s = ssim2_rgb(
                    &self.parent.ref_rgb,
                    &self.scratch_rgb,
                    self.parent.width,
                    self.parent.height,
                );
                Ok(Ssim2Out(s))
            }
            fn apply_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                opts.checkpoint()?;
                let FrameView::Packed(p) = patch else {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput));
                };
                let w = self.parent.width as usize;
                for py in 0..region.height {
                    let row = p.row(py);
                    let dst = ((region.y + py) as usize * w + region.x as usize) * 3;
                    let n = (region.width as usize) * 3;
                    self.live_rgb[dst..dst + n].copy_from_slice(&row[..n]);
                }
                self.current_score = ssim2_rgb(
                    &self.parent.ref_rgb,
                    &self.live_rgb,
                    self.parent.width,
                    self.parent.height,
                );
                Ok(Ssim2Out(self.current_score))
            }
        }

        let (w, h) = (64u32, 64u32);
        let rgb = make_textured_rgb(w, h);
        let cfg = LossyConfig::new().with_quality(65.0).with_method(6);
        let stock = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode()
            .unwrap();
        let (stock_dec, sw, sh) = webpx::decode_rgb(&stock).unwrap();
        assert_eq!((sw, sh), (w, h));
        let stock_s2 = ssim2_rgb(&rgb, &stock_dec, w, h);

        let res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&FastSsim2PatchMetric, &PatchRdoConfig::new())
            .unwrap();
        assert!(res.patch_probes() > 0);
        let (rdo_dec, rw, rh) = webpx::decode_rgb(res.bytes()).unwrap();
        assert_eq!((rw, rh), (w, h));
        let zen_dec = zenwebp::decoder::decode_rgb(res.bytes())
            .unwrap()
            .into_vec::<u8>()
            .unwrap();
        assert_eq!(rdo_dec, zen_dec);
        let rdo_s2 = ssim2_rgb(&rgb, &rdo_dec, w, h);

        // Verify SSIMULACRA2 RD cost (-ssim2 + mu * bits) improves or stays competitive.
        let mu = res.rate_lambda();
        let stock_rd = -stock_s2 + mu * (stock.len() as f64 * 8.0);
        let rdo_rd = -rdo_s2 + mu * (res.bytes().len() as f64 * 8.0);
        assert!(
            rdo_rd < stock_rd,
            "fast-ssim2 PatchSession RDO must improve SSIMULACRA2 RD cost: rdo={rdo_rd:.4} (s2={rdo_s2:.2}, {} B) vs stock={stock_rd:.4} (s2={stock_s2:.2}, {} B)",
            res.bytes().len(),
            stock.len()
        );
    }

    /// Verify `StagedPatchSession` (`as_staged_mut` + `stage_patch` + `commit_staged`)
    /// eliminates re-probing / `apply_patch` on commit across both `CoordinateDescent`
    /// and `Exhaustive` strategies, matches the fallback `probe_patch + apply_patch`
    /// path bit-for-bit, and handles single-candidate macroblocks cleanly.
    #[test]
    fn patch_rdo_staged_session_avoids_reprobing_winner_and_matches_fallback() {
        use zenwebp::zenpsy_api::{StageDecision, StagedPatchSession};

        #[derive(Default)]
        struct StagedCounters {
            stage_calls: AtomicUsize,
            commit_staged_calls: AtomicUsize,
            discard_staged_calls: AtomicUsize,
            probe_calls: AtomicUsize,
            apply_calls: AtomicUsize,
        }

        struct StagedWeightedMetric {
            inner: WeightedPatchMetric,
            staged: Arc<StagedCounters>,
        }

        struct PreparedStagedWeighted {
            inner: PreparedWeightedPatch,
            staged: Arc<StagedCounters>,
        }

        struct StagedSlot {
            region: PixelRect,
            pixels: Vec<u8>,
            delta_sum: f64,
        }

        struct StagedWeightedSession<'a> {
            inner: WeightedPatchSession<'a>,
            staged: Arc<StagedCounters>,
            slot: Option<StagedSlot>,
        }

        impl Metric for StagedWeightedMetric {
            type Output = WeightedOut;
            fn id(&self) -> MetricId {
                MetricId::new("staged-weighted-patch-mock", implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                self.inner.score_specs()
            }
            fn evaluate(
                &mut self,
                reference: &FrameView<'_>,
                candidate: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.inner.evaluate(reference, candidate, opts)
            }
        }

        impl WarmReference for PreparedStagedWeighted {
            type Output = WeightedOut;
            fn is_deterministic(&self) -> bool {
                true
            }
            fn evaluate(
                &mut self,
                candidate: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.inner.evaluate(candidate, opts)
            }
        }

        impl PrepareReference for StagedWeightedMetric {
            type Prepared = PreparedStagedWeighted;
            fn warm_reference(
                &self,
                reference: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                Ok(PreparedStagedWeighted {
                    inner: self.inner.warm_reference(reference, opts)?,
                    staged: Arc::clone(&self.staged),
                })
            }
        }

        impl PreparePatchSession for PreparedStagedWeighted {
            type Session<'a>
                = StagedWeightedSession<'a>
            where
                Self: 'a;

            fn warm_patch_session<'a>(
                &'a self,
                baseline: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                Ok(StagedWeightedSession {
                    inner: self.inner.warm_patch_session(baseline, opts)?,
                    staged: Arc::clone(&self.staged),
                    slot: None,
                })
            }
        }

        impl PatchSession for StagedWeightedSession<'_> {
            type Output = WeightedOut;

            fn is_deterministic(&self) -> bool {
                true
            }

            fn with_current(
                &self,
                consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                self.inner.with_current(consumer)
            }

            fn reset_candidate(
                &mut self,
                baseline: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.slot = None;
                self.inner.reset_candidate(baseline, opts)
            }

            fn probe_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.staged.probe_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.probe_patch(region, patch, opts)
            }

            fn apply_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.slot = None;
                self.staged.apply_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.apply_patch(region, patch, opts)
            }

            fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
                Some(self)
            }

            fn as_staged_mut(
                &mut self,
            ) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
                Some(self)
            }
        }

        impl StagedPatchSession for StagedWeightedSession<'_> {
            fn has_staged(&self) -> bool {
                self.slot.is_some()
            }

            fn stage_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
                decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
            ) -> MetricResult<StageDecision> {
                opts.checkpoint()?;
                self.staged.stage_calls.fetch_add(1, Ordering::Relaxed);
                let delta_sum = self.inner.patch_delta_sum(region, patch)?;
                let out = self
                    .inner
                    .output_for_sum(self.inner.running_sum + delta_sum);
                let decision = decide(&EvaluationRef::new(&out))?;
                if decision == StageDecision::KeepAsBest {
                    let FrameView::Packed(p) = patch else {
                        return fail(MetricError::new(ErrorKind::UnsupportedInput));
                    };
                    let bpp = self.inner.parent.bpp;
                    let row_bytes = (region.width as usize) * bpp;
                    let mut pixels = Vec::with_capacity(row_bytes * (region.height as usize));
                    for py in 0..region.height {
                        pixels.extend_from_slice(&p.row(py)[..row_bytes]);
                    }
                    self.slot = Some(StagedSlot {
                        region,
                        pixels,
                        delta_sum,
                    });
                }
                Ok(decision)
            }

            fn commit_staged(&mut self) -> MetricResult<()> {
                let Some(slot) = self.slot.take() else {
                    return fail(MetricError::new(ErrorKind::InvalidConfig));
                };
                self.staged
                    .commit_staged_calls
                    .fetch_add(1, Ordering::Relaxed);
                let bpp = self.inner.parent.bpp;
                let w = self.inner.parent.width as usize;
                let row_bytes = (slot.region.width as usize) * bpp;
                for py in 0..slot.region.height {
                    let fy = (slot.region.y + py) as usize;
                    let dst_start = (fy * w + slot.region.x as usize) * bpp;
                    let src_start = (py as usize) * row_bytes;
                    self.inner.live_bytes[dst_start..dst_start + row_bytes]
                        .copy_from_slice(&slot.pixels[src_start..src_start + row_bytes]);
                }
                self.inner.running_sum += slot.delta_sum;
                Ok(())
            }

            fn discard_staged(&mut self) {
                self.staged
                    .discard_staged_calls
                    .fetch_add(1, Ordering::Relaxed);
                self.slot = None;
            }
        }

        let (w, h) = (96u32, 80u32);
        let rgb = make_mixed_contrast_rgb(w, h);
        let num_mb = ((w / 16) * (h / 16)) as usize;
        let cfg = LossyConfig::new().with_quality(68.0).with_method(6);

        for strategy in [
            PatchRdoStrategy::CoordinateDescent,
            PatchRdoStrategy::Exhaustive,
        ] {
            let rdo_cfg = PatchRdoConfig::new().with_strategy(strategy);
            let fallback_metric = WeightedPatchMetric::new();
            let fallback_res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode_with_patch_rdo(&fallback_metric, &rdo_cfg)
                .unwrap();

            let staged_counters = Arc::new(StagedCounters::default());
            let staged_metric = StagedWeightedMetric {
                inner: WeightedPatchMetric::new(),
                staged: Arc::clone(&staged_counters),
            };
            let staged_res = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .encode_with_patch_rdo(&staged_metric, &rdo_cfg)
                .unwrap();

            assert_eq!(
                staged_res.bytes(),
                fallback_res.bytes(),
                "staged and fallback paths must produce identical WebP bytes for {strategy:?}"
            );
            assert_eq!(staged_res.patch_probes(), fallback_res.patch_probes());
            assert_eq!(staged_res.segment_changes(), fallback_res.segment_changes());
            assert_eq!(
                staged_counters.stage_calls.load(Ordering::Relaxed) as u64,
                staged_res.patch_probes(),
                "every candidate probe must route through stage_patch"
            );
            assert_eq!(
                staged_counters.commit_staged_calls.load(Ordering::Relaxed),
                num_mb,
                "every macroblock winner must commit via commit_staged without re-probing"
            );
            assert_eq!(
                staged_counters.probe_calls.load(Ordering::Relaxed),
                0,
                "staged path must not call probe_patch"
            );
            assert_eq!(
                staged_counters.apply_calls.load(Ordering::Relaxed),
                0,
                "staged path must not re-evaluate winner via apply_patch"
            );

            let zen_dec = zenwebp::decoder::decode_rgb(staged_res.bytes())
                .unwrap()
                .into_vec::<u8>()
                .unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            {
                let (lib_dec, lw, lh) = webpx::decode_rgb(staged_res.bytes()).unwrap();
                assert_eq!((lw, lh), (w, h));
                assert_eq!(zen_dec, lib_dec);
            }
        }

        // Single-candidate macroblocks (1 segment, lambda racing off) skip probing
        // and commit directly via apply_patch with zero wasted commit_staged calls.
        let single_cfg = LossyConfig::new()
            .with_quality(68.0)
            .with_method(4)
            .with_segments(1);
        let single_counters = Arc::new(StagedCounters::default());
        let single_metric = StagedWeightedMetric {
            inner: WeightedPatchMetric::new(),
            staged: Arc::clone(&single_counters),
        };
        let single_res = EncodeRequest::lossy(&single_cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(
                &single_metric,
                &PatchRdoConfig::new().with_race_lambda(false),
            )
            .unwrap();
        assert_eq!(single_res.patch_probes(), 0);
        assert_eq!(
            single_counters.commit_staged_calls.load(Ordering::Relaxed),
            0
        );
        assert_eq!(single_counters.apply_calls.load(Ordering::Relaxed), num_mb);
    }

    /// Verify `supports_patch_session() == false` fails fast before calibration
    /// trials or `warm_patch_session`.
    #[test]
    fn patch_rdo_supports_patch_session_false_fails_fast() {
        struct UnsupportedPatchMetric {
            inner: WeightedPatchMetric,
            warm_session_calls: Arc<AtomicUsize>,
        }
        struct PreparedUnsupported {
            inner: PreparedWeightedPatch,
            warm_session_calls: Arc<AtomicUsize>,
        }

        impl Metric for UnsupportedPatchMetric {
            type Output = WeightedOut;
            fn id(&self) -> MetricId {
                MetricId::new("no-patch-profile", implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                self.inner.score_specs()
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.inner.evaluate(r, c, opts)
            }
        }
        impl WarmReference for PreparedUnsupported {
            type Output = WeightedOut;
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.inner.evaluate(c, opts)
            }
        }
        impl PrepareReference for UnsupportedPatchMetric {
            type Prepared = PreparedUnsupported;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                Ok(PreparedUnsupported {
                    inner: self.inner.warm_reference(r, opts)?,
                    warm_session_calls: Arc::clone(&self.warm_session_calls),
                })
            }
        }
        impl PreparePatchSession for PreparedUnsupported {
            type Session<'a>
                = WeightedPatchSession<'a>
            where
                Self: 'a;

            fn supports_patch_session(&self) -> bool {
                false
            }

            fn warm_patch_session<'a>(
                &'a self,
                baseline: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                self.warm_session_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.warm_patch_session(baseline, opts)
            }
        }

        let (w, h) = (64u32, 64u32);
        let rgb = make_textured_rgb(w, h);
        let cfg = LossyConfig::new().with_quality(70.0).with_method(4);
        let warm_session_calls = Arc::new(AtomicUsize::new(0));
        let metric = UnsupportedPatchMetric {
            inner: WeightedPatchMetric::new(),
            warm_session_calls: Arc::clone(&warm_session_calls),
        };
        let err = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&metric, &PatchRdoConfig::new())
            .unwrap_err();
        assert!(matches!(err.error(), EncodeError::Metric(_)));
        assert_eq!(
            metric.inner.counters.eval_calls.load(Ordering::Relaxed),
            0,
            "fail-fast check must skip calibration evaluations"
        );
        assert_eq!(
            warm_session_calls.load(Ordering::Relaxed),
            0,
            "fail-fast check must reject before warm_patch_session"
        );
    }

    /// Verify default `score_key == None` selects `Evaluation::rdo_score()`
    /// (preferring `LinearEnergy` / non-`Max` over a flat-gradient `SpatialPooling::Max`
    /// headline score).
    #[test]
    fn patch_rdo_rdo_score_skips_spatial_pooling_max() {
        use zenwebp::zenpsy_api::{ScoreScale, SpatialPooling};

        static MAX_DEAD_SPEC: ScoreSpec = ScoreSpec::new("max_dead", Direction::Lower)
            .with_perfect(0.0)
            .with_spatial_pooling(SpatialPooling::Max);
        static LINEAR_E_SPEC: ScoreSpec = ScoreSpec::new("linear_e", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy)
            .with_spatial_pooling(SpatialPooling::Mean);

        struct MaxAndLinearOut {
            linear_e: f64,
        }
        impl Evaluation for MaxAndLinearOut {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                [
                    Score::new(&MAX_DEAD_SPEC, 10.0), // constant flat-gradient Max score
                    Score::new(&LINEAR_E_SPEC, self.linear_e),
                ]
                .into_iter()
            }
        }

        struct MaxAndLinearMetric(WeightedPatchMetric);
        struct PreparedMaxAndLinear(PreparedWeightedPatch);
        struct SessionMaxAndLinear<'a>(WeightedPatchSession<'a>);

        impl Metric for MaxAndLinearMetric {
            type Output = MaxAndLinearOut;
            fn id(&self) -> MetricId {
                MetricId::new("max-and-linear", implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                static SPECS: [ScoreSpec; 2] = [
                    ScoreSpec::new("max_dead", Direction::Lower)
                        .with_perfect(0.0)
                        .with_spatial_pooling(SpatialPooling::Max),
                    ScoreSpec::new("linear_e", Direction::Lower)
                        .with_perfect(0.0)
                        .with_scale(ScoreScale::LinearEnergy)
                        .with_spatial_pooling(SpatialPooling::Mean),
                ];
                &SPECS
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(MaxAndLinearOut {
                    linear_e: self.0.evaluate(r, c, opts)?.werr,
                })
            }
        }
        impl WarmReference for PreparedMaxAndLinear {
            type Output = MaxAndLinearOut;
            fn is_deterministic(&self) -> bool {
                true
            }
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(MaxAndLinearOut {
                    linear_e: self.0.evaluate(c, opts)?.werr,
                })
            }
        }
        impl PrepareReference for MaxAndLinearMetric {
            type Prepared = PreparedMaxAndLinear;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                Ok(PreparedMaxAndLinear(self.0.warm_reference(r, opts)?))
            }
        }
        impl PreparePatchSession for PreparedMaxAndLinear {
            type Session<'a>
                = SessionMaxAndLinear<'a>
            where
                Self: 'a;
            fn warm_patch_session<'a>(
                &'a self,
                b: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                Ok(SessionMaxAndLinear(self.0.warm_patch_session(b, opts)?))
            }
        }
        impl PatchSession for SessionMaxAndLinear<'_> {
            type Output = MaxAndLinearOut;
            fn is_deterministic(&self) -> bool {
                true
            }
            fn with_current(
                &self,
                consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                let out = MaxAndLinearOut {
                    linear_e: self.0.output_for_sum(self.0.running_sum).werr,
                };
                consumer(&EvaluationRef::new(&out))
            }
            fn reset_candidate(
                &mut self,
                b: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(MaxAndLinearOut {
                    linear_e: self.0.reset_candidate(b, opts)?.werr,
                })
            }
            fn probe_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(MaxAndLinearOut {
                    linear_e: self.0.probe_patch(region, patch, opts)?.werr,
                })
            }
            fn apply_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(MaxAndLinearOut {
                    linear_e: self.0.apply_patch(region, patch, opts)?.werr,
                })
            }
        }

        let (w, h) = (96u32, 80u32);
        let rgb = make_mixed_contrast_rgb(w, h);
        let cfg = LossyConfig::new().with_quality(68.0).with_method(6);

        let m_auto = MaxAndLinearMetric(WeightedPatchMetric::new());
        let res_auto = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&m_auto, &PatchRdoConfig::new())
            .unwrap();

        let m_explicit = MaxAndLinearMetric(WeightedPatchMetric::new());
        let res_explicit = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(
                &m_explicit,
                &PatchRdoConfig::new().with_score_key("linear_e"),
            )
            .unwrap();

        assert!(
            res_auto.segment_changes() > 0,
            "rdo_score() must bypass flat-gradient SpatialPooling::Max score"
        );
        assert_eq!(res_auto.bytes(), res_explicit.bytes());
    }

    /// Verify scale-free calibration fallback (no arbitrary 1e-4 constant on flat
    /// metrics) and fail-fast dimension checking on shared `&PreparedReference`.
    #[test]
    fn patch_rdo_scale_free_fallback_and_prepared_dim_check() {
        static FLAT_SPEC: ScoreSpec = ScoreSpec::new("flat", Direction::Lower).with_perfect(0.0);
        struct FlatOut;
        impl Evaluation for FlatOut {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                core::iter::once(Score::new(&FLAT_SPEC, 0.0))
            }
        }
        struct FlatMetric;
        struct FlatPrepared;
        struct FlatSession;
        impl Metric for FlatMetric {
            type Output = FlatOut;
            fn id(&self) -> MetricId {
                MetricId::new("flat-zero-mock", implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                core::slice::from_ref(&FLAT_SPEC)
            }
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(FlatOut)
            }
        }
        impl WarmReference for FlatPrepared {
            type Output = FlatOut;
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(FlatOut)
            }
        }
        impl PrepareReference for FlatMetric {
            type Prepared = FlatPrepared;
            fn warm_reference(
                &self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                Ok(FlatPrepared)
            }
        }
        impl PreparePatchSession for FlatPrepared {
            type Session<'a>
                = FlatSession
            where
                Self: 'a;
            fn warm_patch_session<'a>(
                &'a self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                Ok(FlatSession)
            }
        }
        impl PatchSession for FlatSession {
            type Output = FlatOut;
            fn with_current(
                &self,
                c: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                c(&EvaluationRef::new(&FlatOut))
            }
            fn reset_candidate(
                &mut self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(FlatOut)
            }
            fn probe_patch(
                &mut self,
                _: PixelRect,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(FlatOut)
            }
            fn apply_patch(
                &mut self,
                _: PixelRect,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                Ok(FlatOut)
            }
        }

        let (w, h) = (64u32, 48u32);
        let rgb = make_textured_rgb(w, h);
        let cfg = LossyConfig::new().with_quality(70.0).with_method(6);

        // Flat zero-loss metric must cleanly skip RDO (0 probes, rate_lambda == 0.0)
        // rather than inventing an arbitrary 1e-4 fallback.
        let res_flat = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_patch_rdo(&FlatMetric, &PatchRdoConfig::new())
            .unwrap();
        assert_eq!(res_flat.patch_probes(), 0);
        assert_eq!(res_flat.rate_lambda(), 0.0);
        let stock = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode()
            .unwrap();
        assert_eq!(res_flat.bytes(), stock.as_slice());

        // Prepared reference with mismatched dimensions must fail fast before encoding.
        let small_rgb = make_textured_rgb(32, 32);
        let small_view = FrameView::from(
            PixelView::from_bytes(&small_rgb, 32, 32, &formats::RGB8_SRGB).unwrap(),
        );
        let prep_small = prepare_reference(&FlatMetric, &small_view, EvalOpts::new()).unwrap();
        let err = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
            .encode_with_prepared_patch_rdo(&prep_small, &PatchRdoConfig::new())
            .unwrap_err();
        assert!(matches!(err.error(), EncodeError::Metric(_)));
    }
}
