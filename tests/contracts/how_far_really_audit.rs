//! `how-far-really` protocol, checkpoint-gap, and cancellation-latency audit
//! across VP8, SharpYUV, VP8L, `target_size`, `target_psnr`, `PsyTarget`,
//! and decoding.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use how_far::{Outcome, StopReason, Total, Unstoppable};
use how_far_along::{Phase, PulseTree};
use how_far_really::diagnostics::{DiagnosticPulse, Kind, Options};
use how_far_really::profile::{Profiler, StdClock};
use zenwebp::zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, FrameView, Metric, MetricError, MetricId,
    MetricResult, Score, ScoreSpec, fail, implementation,
};
use zenwebp::{
    DecodeConfig, DecodeError, DecodeRequest, EncodeError, EncodeRequest, LosslessConfig,
    LossyConfig, PixelLayout, PsyTarget,
};

fn make_image(w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            let hash = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let grain = ((hash >> 24) & 0x1f) as u8;
            buf[i] = ((x * 255 / w.max(1)) as u8).wrapping_add(grain);
            buf[i + 1] = ((y * 255 / h.max(1)) as u8).wrapping_add(grain);
            buf[i + 2] = (((x + y) * 127 / (w + h).max(1)) as u8).wrapping_add(grain);
        }
    }
    buf
}

fn is_protocol_finding(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::AbandonedPhase
            | Kind::CountMismatch
            | Kind::ProtocolMisuse
            | Kind::InvalidReport
            | Kind::StopOutcomeMismatch
            | Kind::UnobservedCancellation
    )
}

fn audit_operation<T, E: core::fmt::Debug>(
    label: &str,
    opts: &Options,
    run: impl FnOnce(&DiagnosticPulse) -> Result<T, E>,
) -> Vec<how_far_really::diagnostics::Finding> {
    let profiler = Profiler::new(StdClock::new(), 512);
    let tree = PulseTree::new(Phase::new(label, Total::Unknown), Unstoppable);
    let measured = DiagnosticPulse::new(tree, &profiler);
    let observer = measured.observer();
    let res = run(&measured);
    assert!(res.is_ok(), "{label} failed unexpectedly: {:?}", res.err());
    measured.finish(Outcome::Succeeded).unwrap();
    profiler.operation_returned();
    let trace = profiler.snapshot().with_progress(observer.snapshot());
    let findings = trace.diagnose(opts);
    let proto: Vec<_> = findings
        .iter()
        .filter(|f| is_protocol_finding(f.kind))
        .collect();
    assert!(
        proto.is_empty(),
        "{label}: unexpected how-far protocol findings:\n{}",
        proto
            .iter()
            .map(|f| format!("{f}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    findings
}

struct SharedStop(Arc<AtomicBool>);
impl enough::Stop for SharedStop {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

struct SimplePsnr;
struct SimplePsnrOut(f64);
static SIMPLE_PSNR_SPEC: ScoreSpec =
    ScoreSpec::new_with_unit("psnr", Direction::Higher, "dB").with_perfect(f64::INFINITY);

impl Evaluation for SimplePsnrOut {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SIMPLE_PSNR_SPEC, self.0))
    }
}

impl Metric for SimplePsnr {
    type Output = SimplePsnrOut;
    fn id(&self) -> MetricId {
        MetricId::new("psnr", implementation!(1))
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        core::slice::from_ref(&SIMPLE_PSNR_SPEC)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        let (FrameView::Packed(r), FrameView::Packed(c)) = (r, c) else {
            return fail(MetricError::new(ErrorKind::UnsupportedInput));
        };
        let (mut sse, mut n) = (0u64, 0u64);
        for y in 0..r.height() {
            for (&a, &b) in r.row(y).iter().zip(c.row(y)) {
                let d = a.abs_diff(b) as u64;
                sse += d * d;
                n += 1;
            }
        }
        let mse = sse as f64 / n.max(1) as f64;
        let psnr = if mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        Ok(SimplePsnrOut(psnr))
    }
}

#[test]
fn all_encode_and_decode_modes_have_zero_protocol_findings() {
    let (w, h) = (256u32, 256u32);
    let rgb = make_image(w, h);
    let opts = Options::default();

    // 1. VP8 default m4
    audit_operation("vp8_m4", &opts, |pulse| {
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(4),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 2. VP8 SharpYUV (when __expert feature is enabled)
    #[cfg(feature = "__expert")]
    audit_operation("vp8_sharpyuv", &opts, |pulse| {
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(4).with_sharp_yuv(true),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 3. VP8 target_size (m4 and m6)
    audit_operation("vp8_target_size_m4", &opts, |pulse| {
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(4).with_target_size(12_000),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });
    audit_operation("vp8_target_size_m6", &opts, |pulse| {
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(6).with_target_size(12_000),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 4. VP8 target_psnr
    audit_operation("vp8_target_psnr", &opts, |pulse| {
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(4).with_target_psnr(36.0),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 5. VP8L lossless m4 and m6
    audit_operation("vp8l_m4", &opts, |pulse| {
        EncodeRequest::lossless(
            &LosslessConfig::new().with_method(4),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });
    audit_operation("vp8l_m6", &opts, |pulse| {
        EncodeRequest::lossless(
            &LosslessConfig::new().with_method(6),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 6. VP8L target_size (6-band near_lossless search)
    audit_operation("vp8l_target_size", &opts, |pulse| {
        EncodeRequest::lossless(
            &LosslessConfig::new()
                .with_method(4)
                .with_target_size(35_000),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode()
    });

    // 7. Pluggable zenpsy-api targeting (both VP8 and VP8L)
    audit_operation("psy_target_vp8", &opts, |pulse| {
        let mut m = SimplePsnr;
        EncodeRequest::lossy(
            &LossyConfig::new().with_method(4),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode_to_metric(&mut m, &PsyTarget::new(36.0).with_tolerance(0.5))
    });
    audit_operation("psy_target_vp8l", &opts, |pulse| {
        let mut m = SimplePsnr;
        EncodeRequest::lossless(
            &LosslessConfig::new().with_method(2),
            &rgb,
            PixelLayout::Rgb8,
            w,
            h,
        )
        .with_pulse(pulse)
        .encode_to_metric(&mut m, &PsyTarget::new(40.0))
    });

    // 8. Still decode (VP8 and VP8L)
    let vp8_bytes = EncodeRequest::lossy(&LossyConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let vp8l_bytes = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let dec_cfg = DecodeConfig::default();
    audit_operation("decode_vp8", &opts, |pulse| {
        DecodeRequest::new(&dec_cfg, &vp8_bytes)
            .pulse(pulse)
            .decode_rgb()
    });
    audit_operation("decode_vp8l", &opts, |pulse| {
        DecodeRequest::new(&dec_cfg, &vp8l_bytes)
            .pulse(pulse)
            .decode_rgb()
    });

    // 9. zencodec WebpEncodeJob + WebpDecodeJob with_pulse
    audit_operation("zencodec_encode", &opts, |pulse| {
        use how_far::Pulse as _;
        use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
        let enc_cfg = zenwebp::zencodec::WebpEncoderConfig::lossy().with_quality(75.0);
        let enc = enc_cfg.job().with_pulse(pulse.share().unwrap()).encoder()?;
        let view = zenpsy_api::zenpixels::PixelView::from_bytes(
            &rgb,
            w,
            h,
            &zenpsy_api::zenpixels::formats::RGB8_SRGB,
        )
        .unwrap();
        enc.encode(view)
    });
    audit_operation("zencodec_decode", &opts, |pulse| {
        use how_far::Pulse as _;
        use zencodec::decode::{Decode as _, DecodeJob as _, DecoderConfig as _};
        let dec_cfg = zenwebp::zencodec::WebpDecoderConfig::new();
        dec_cfg
            .job()
            .with_pulse(pulse.share().unwrap())
            .decoder(std::borrow::Cow::Borrowed(&vp8_bytes), &[])?
            .decode()
    });
}

#[test]
fn large_image_stop_gaps_and_midflight_cancellation_are_responsive() {
    let (w, h) = (1024u32, 1024u32);
    let rgb = make_image(w, h);

    // Tight 20 ms budget in release; generous in unoptimized debug builds.
    let gap_budget = if cfg!(debug_assertions) {
        Duration::from_millis(250)
    } else {
        Duration::from_millis(20)
    };
    let mut opts = Options::default();
    opts.stop_gap_target = gap_budget;

    // Check StopGap findings on heavy encode paths (VP8 m6, VP8 m6 target_size, VP8L m6, and SharpYUV)
    #[allow(unused_mut)]
    let mut heavy_runs = vec![
        (
            "vp8_m6_1k",
            audit_operation("vp8_m6_1k", &opts, |pulse| {
                EncodeRequest::lossy(
                    &LossyConfig::new().with_method(6),
                    &rgb,
                    PixelLayout::Rgb8,
                    w,
                    h,
                )
                .with_pulse(pulse)
                .encode()
            }),
        ),
        (
            "vp8_target_size_m6_1k",
            audit_operation("vp8_target_size_m6_1k", &opts, |pulse| {
                EncodeRequest::lossy(
                    &LossyConfig::new().with_method(6).with_target_size(60_000),
                    &rgb,
                    PixelLayout::Rgb8,
                    w,
                    h,
                )
                .with_pulse(pulse)
                .encode()
            }),
        ),
        (
            "vp8l_m6_1k",
            audit_operation("vp8l_m6_1k", &opts, |pulse| {
                EncodeRequest::lossless(
                    &LosslessConfig::new().with_method(6),
                    &rgb,
                    PixelLayout::Rgb8,
                    w,
                    h,
                )
                .with_pulse(pulse)
                .encode()
            }),
        ),
    ];
    #[cfg(feature = "__expert")]
    heavy_runs.push((
        "vp8_sharpyuv_1k",
        audit_operation("vp8_sharpyuv_1k", &opts, |pulse| {
            EncodeRequest::lossy(
                &LossyConfig::new().with_method(4).with_sharp_yuv(true),
                &rgb,
                PixelLayout::Rgb8,
                w,
                h,
            )
            .with_pulse(pulse)
            .encode()
        }),
    ));
    for (name, findings) in heavy_runs {
        let stop_gaps: Vec<_> = findings
            .iter()
            .filter(|f| f.kind == Kind::StopGap)
            .collect();
        assert!(
            stop_gaps.is_empty(),
            "{name}: stop gaps exceeded {gap_budget:?}:\n{}",
            stop_gaps
                .iter()
                .map(|f| format!("{f}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    // Real mid-flight threaded cancellation on VP8L m6 (verifies multi-config
    // cancellation is never swallowed AND returns quickly) and VP8 SharpYUV.
    let cancel_budget = if cfg!(debug_assertions) {
        Duration::from_millis(300)
    } else {
        Duration::from_millis(20)
    };
    for (name, is_lossless) in [("vp8_sharpyuv_cancel", false), ("vp8l_m6_cancel", true)] {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_bg = Arc::clone(&flag);
        let profiler = Arc::new(Profiler::new(StdClock::new(), 256));
        let prof_bg = Arc::clone(&profiler);

        let tree = PulseTree::new(
            Phase::new(name, Total::Unknown),
            SharedStop(Arc::clone(&flag)),
        );
        let measured = DiagnosticPulse::new(tree, &profiler);
        let observer = measured.observer();

        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(12));
            prof_bg.cancellation_requested();
            flag_bg.store(true, Ordering::Relaxed);
        });

        let res = if is_lossless {
            EncodeRequest::lossless(
                &LosslessConfig::new().with_method(6),
                &rgb,
                PixelLayout::Rgb8,
                w,
                h,
            )
            .with_pulse(&measured)
            .encode()
        } else {
            let cfg = LossyConfig::new().with_method(6);
            #[cfg(feature = "__expert")]
            let cfg = cfg.with_sharp_yuv(true);
            EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
                .with_pulse(&measured)
                .encode()
        };
        profiler.operation_returned();
        trigger.join().unwrap();

        assert!(
            matches!(
                &res,
                Err(e) if matches!(e.error(), EncodeError::Cancelled(StopReason::Cancelled))
            ),
            "{name}: expected Cancelled, got {res:?}"
        );
        let outcome =
            Outcome::from_result(&res, |e| matches!(e.error(), EncodeError::Cancelled(_)));
        measured.finish(outcome).unwrap();

        let trace = profiler.snapshot().with_progress(observer.snapshot());
        if let Some(lat) = trace.cancellation_return_latency() {
            assert!(
                lat <= cancel_budget,
                "{name}: cancellation return latency {lat:?} > {cancel_budget:?}"
            );
        }
        let proto: Vec<_> = trace
            .diagnose(&opts)
            .into_iter()
            .filter(|f| is_protocol_finding(f.kind))
            .collect();
        assert!(
            proto.is_empty(),
            "{name}: protocol findings on cancelled run:\n{}",
            proto
                .iter()
                .map(|f| format!("{f}"))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    // Verify still decode cancellation reports zero protocol findings too
    let vp8_bytes = EncodeRequest::lossy(&LossyConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    let profiler = Profiler::new(StdClock::new(), 64);
    let tree = PulseTree::new(
        Phase::new("decode_cancel", Total::Unknown),
        SharedStop(flag),
    );
    let measured = DiagnosticPulse::new(tree, &profiler);
    let observer = measured.observer();
    profiler.cancellation_requested();
    let dec_res = DecodeRequest::new(&DecodeConfig::default(), &vp8_bytes)
        .pulse(&measured)
        .decode_rgb();
    profiler.operation_returned();
    assert!(matches!(
        dec_res,
        Err(ref e) if matches!(e.error(), DecodeError::Cancelled(StopReason::Cancelled))
    ));
    measured
        .finish(Outcome::from_result(&dec_res, |e| {
            matches!(e.error(), DecodeError::Cancelled(_))
        }))
        .unwrap();
    let trace = profiler.snapshot().with_progress(observer.snapshot());
    let proto: Vec<_> = trace
        .diagnose(&opts)
        .into_iter()
        .filter(|f| is_protocol_finding(f.kind))
        .collect();
    assert!(
        proto.is_empty(),
        "decode_cancel protocol findings: {proto:?}"
    );
}
