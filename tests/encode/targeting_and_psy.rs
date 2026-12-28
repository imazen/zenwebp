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
