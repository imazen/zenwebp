#![cfg(not(target_arch = "wasm32"))]

use zencodec::encode::{
    ConflictPolicy, CustomCodecParams, CustomParamsError, DecodeComplexity, DecodeComplexityError,
    DynEncoderConfig, Effort, EffortError, EncodeDeclaration, EncodeJob, EncodeParams,
    EncodeParamsError, Encoder, EncoderConfig, Fidelity, ResolutionAdjustment, ResolutionAxis,
    custom_params_eq, enumerate_dyn_operating_points_with, enumerate_operating_points_with,
    select_dyn_encode_params, select_encode_params,
};
use zencodec::estimate::{ComputeEnvironment, ContentClass, ImageCharacteristics};
use zencodec::{CodecSet, ImageFormat};
use zenpixels::{PixelFormat, PixelView};
use zenwebp::mux::WebPDemuxer;
use zenwebp::zencodec::{WebpCustomParams, WebpEncoderConfig};
use zenwebp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout, Preset};

const W: u32 = 153;
const H: u32 = 131;
static RGB: PixelFormat = PixelFormat::RGB8_SRGB;
static RGBA: PixelFormat = PixelFormat::RGBA8_SRGB;

fn fixture() -> Vec<u8> {
    (0..H)
        .flat_map(|y| {
            (0..W).flat_map(move |x| {
                let pattern = match (x / 20 + y / 23) % 4 {
                    0 => x ^ y,
                    1 => x * y * 17,
                    2 => x * 3 + y / 2,
                    _ => (x ^ (y * 3)) * 11,
                };
                [
                    pattern as u8,
                    (pattern + y * 3) as u8,
                    (pattern + x * 6) as u8,
                ]
            })
        })
        .collect()
}

fn view(bytes: &[u8]) -> PixelView<'_> {
    PixelView::new(bytes, W, H, W as usize * 3, &RGB).unwrap()
}

fn image() -> ImageCharacteristics {
    ImageCharacteristics::new(W, H, PixelFormat::RGB8_SRGB)
}

fn checked_pixels(bytes: &[u8]) -> Vec<u8> {
    let (reference, w, h) = webpx::decode_rgba(bytes).unwrap();
    let (native, nw, nh) = zenwebp::oneshot::decode_rgba(bytes).unwrap();
    assert_eq!((w, h), (W, H));
    assert_eq!((nw, nh), (w, h));
    assert_eq!(native, reference);
    reference
}

fn profile(bytes: &[u8]) -> u8 {
    let frame = WebPDemuxer::new(bytes).unwrap().frame(1).unwrap();
    assert!(frame.is_lossy);
    frame.bitstream[0] >> 1 & 7
}

#[test]
fn mode_discovery_and_enumeration_agree_through_erasure() {
    let config = WebpEncoderConfig::lossy();
    let erased: &dyn DynEncoderConfig = &config;
    let compute = ComputeEnvironment::default();
    let declaration = EncodeDeclaration::new(W, H, PixelFormat::RGB8_SRGB);

    for (base, stops, tiers) in [
        (EncodeParams::new(), 7, 3),
        (EncodeParams::new().with_fidelity(Fidelity::Lossless), 8, 1),
    ] {
        let effort = erased.dyn_supported_efforts_with(&base).unwrap();
        assert_eq!(effort.steps().len(), stops);
        assert_eq!(effort.native_range(), Some([0, 6]));
        assert!(effort.supports_adaptive());
        assert!(effort.supports_work_budget());
        assert_eq!(effort.steps().last().unwrap().is_archival(), stops == 8);
        let decode = erased
            .dyn_supported_decode_complexities_with(&base)
            .unwrap();
        assert_eq!(decode.len(), tiers);
        assert!(decode.last().unwrap().matches(DecodeComplexity::Normal));
        assert!(
            decode
                .last()
                .unwrap()
                .matches(DecodeComplexity::Unconstrained)
        );

        let concrete = enumerate_operating_points_with(
            &config,
            &base,
            &image(),
            &compute,
            None,
            Some(&declaration),
        )
        .unwrap();
        let dynamic = enumerate_dyn_operating_points_with(
            erased,
            &base,
            &image(),
            &compute,
            None,
            Some(&declaration),
        )
        .unwrap();
        assert_eq!(concrete.len(), stops * tiers);
        assert_eq!(dynamic.len(), concrete.len());
        for (a, b) in concrete.iter().zip(&dynamic) {
            assert_eq!(a.operating_point(), b.operating_point());
            assert_eq!(a.collapsed_pairs(), b.collapsed_pairs());
            assert_eq!(
                a.plan().unwrap().as_ref().unwrap(),
                b.plan().unwrap().as_ref().unwrap()
            );
        }
    }

    let one_segment = WebpEncoderConfig::lossy().with_segments(1);
    let options = one_segment.supported_decode_complexities();
    assert_eq!(options.len(), 2);
    assert!(options[0].matches(DecodeComplexity::Fast));
    assert!(options[0].matches(DecodeComplexity::Fastest));
    let no_tools = one_segment.with_filter_strength(0);
    assert_eq!(no_tools.supported_decode_complexities().len(), 1);
}

#[test]
fn effort_snaps_adapts_and_selects_a_real_vp8l_exhaustive_search() {
    let config = WebpEncoderConfig::lossy();
    for value in [f32::NAN, f32::INFINITY, -0.1] {
        assert!(matches!(
            config.clone().try_with_effort(Effort::Fixed(value)),
            Err(EffortError::InvalidValue)
        ));
    }
    for effort in [
        Effort::ARCHIVAL,
        Effort::CodecSpecific(-1),
        Effort::CodecSpecific(7),
    ] {
        assert!(matches!(
            config.clone().try_with_effort(effort),
            Err(EffortError::Unsupported)
        ));
    }
    let rounded = EncodeParams::new().with_effort(Effort::Fixed(0.56));
    let point = config
        .try_resolve_operating_point_with(&rounded, &image())
        .unwrap();
    assert_eq!(point.effective_native_effort(), Some(3));
    assert!(matches!(
        point.adjustments(),
        [ResolutionAdjustment::Snapped {
            axis: ResolutionAxis::Effort,
            ..
        }]
    ));

    let adaptive = EncodeParams::new().with_effort(Effort::Adaptive(0.25));
    let point = config
        .try_resolve_operating_point_with(&adaptive, &image())
        .unwrap();
    let large = ImageCharacteristics::new(1000, 1000, PixelFormat::RGB8_SRGB);
    let large = config
        .try_resolve_operating_point_with(&adaptive, &large)
        .unwrap();
    assert_eq!(point.effective_native_effort(), Some(6));
    assert_eq!(large.effective_native_effort(), Some(2));
    let bytes = fixture();
    let expected = EncodeRequest::lossy(
        &LossyConfig::new().with_method(6),
        &bytes,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();
    let encoded = config
        .dyn_job_with(&adaptive)
        .unwrap()
        .encode(view(&bytes))
        .unwrap()
        .into_vec();
    assert_eq!(encoded, expected);
    let faster = config
        .clone()
        .with_method(0)
        .job()
        .encoder()
        .unwrap()
        .encode(view(&bytes))
        .unwrap()
        .into_vec();
    assert_ne!(checked_pixels(&encoded), checked_pixels(&faster));

    let mut rows = config
        .dyn_job_with(&adaptive)
        .unwrap()
        .into_row_encoder(&EncodeDeclaration::new(W, H, PixelFormat::RGB8_SRGB))
        .unwrap();
    rows.push_rows(view(&bytes)).unwrap();
    assert_eq!(rows.finish().unwrap().into_vec(), expected);

    let vp8l = WebpEncoderConfig::lossless();
    let exhaustive = EncodeParams::new().with_effort(Effort::ARCHIVAL);
    let point = vp8l
        .try_resolve_operating_point_with(&exhaustive, &image())
        .unwrap();
    assert_eq!(point.effective_effort(), Some(Effort::ARCHIVAL));
    assert_eq!(point.effective_native_effort(), Some(6));
    assert_eq!(
        point
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .native_quality(),
        Some(100)
    );
    let encoded = vp8l
        .dyn_job_with(&exhaustive)
        .unwrap()
        .encode(view(&bytes))
        .unwrap()
        .into_vec();
    let expected = EncodeRequest::lossless(
        &LosslessConfig::new().with_method(6).with_quality(100.0),
        &bytes,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();
    assert_eq!(encoded, expected);
    let practical = vp8l
        .clone()
        .with_method(6)
        .job()
        .encoder()
        .unwrap()
        .encode(view(&bytes))
        .unwrap()
        .into_vec();
    assert_ne!(encoded, practical);
    assert!(
        checked_pixels(&encoded)
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bytes.as_chunks::<3>().0)
            .all(|(a, b)| &a[..3] == b && a[3] == 255)
    );
    let replay = point.apply_to_params(&exhaustive);
    assert_eq!(
        vp8l.dyn_job_with(&replay)
            .unwrap()
            .encode(view(&bytes))
            .unwrap()
            .into_vec(),
        encoded
    );
}

#[test]
fn decode_profiles_control_bitstream_and_reconstruction() {
    let config = WebpEncoderConfig::lossy().with_quality(51.0);
    let raw = fixture();
    let mut streams = Vec::new();
    for (tier, expected, wire_profile) in [
        (DecodeComplexity::Normal, LossyConfig::new(), 0),
        (
            DecodeComplexity::Fast,
            LossyConfig::new().with_filter_strength(0),
            2,
        ),
        (
            DecodeComplexity::Fastest,
            LossyConfig::new().with_filter_strength(0).with_segments(1),
            2,
        ),
    ] {
        let expected =
            EncodeRequest::lossy(&expected.with_quality(51.0), &raw, PixelLayout::Rgb8, W, H)
                .encode()
                .unwrap();
        let params = EncodeParams::new().with_decode_complexity(tier);
        let actual = config
            .dyn_job_with(&params)
            .unwrap()
            .encode(view(&raw))
            .unwrap()
            .into_vec();
        assert_eq!(profile(&actual), wire_profile);
        assert_eq!(actual, expected);
        streams.push(checked_pixels(&actual));
    }
    assert_ne!(streams[0], streams[1]);
    assert_ne!(streams[1], streams[2]);

    let request = EncodeParams::new().with_decode_complexity(DecodeComplexity::Fastest);
    let photo = config
        .try_resolve_operating_point_with(
            &request,
            &image().with_content_class(ContentClass::Photo),
        )
        .unwrap();
    let graphic = config
        .try_resolve_operating_point_with(
            &request,
            &image().with_content_class(ContentClass::Graphic),
        )
        .unwrap();
    assert!(photo.decode_cost().unwrap() > graphic.decode_cost().unwrap());
    assert!(photo.relative_file_size().unwrap() < graphic.relative_file_size().unwrap());
    assert!(photo.collapses_with(&graphic));
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Foreign;

impl CustomCodecParams for Foreign {
    fn format(&self) -> ImageFormat {
        ImageFormat::Unknown
    }
    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        custom_params_eq(self, other)
    }
}

#[test]
fn atomic_policy_resolution_reports_every_override() {
    let config = WebpEncoderConfig::lossy();
    let custom = WebpCustomParams::new()
        .with_method(6)
        .with_filter_strength(42)
        .with_segments(3);
    let request = EncodeParams::new()
        .with_effort(Effort::CodecSpecific(1))
        .with_decode_complexity(DecodeComplexity::Fastest)
        .with_custom(custom);

    assert!(matches!(
        config.clone().try_with_params(&request),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Effort,
            ..
        }))
    ));
    let decode_conflict = EncodeParams::new()
        .with_decode_complexity(DecodeComplexity::Fast)
        .with_custom(WebpCustomParams::new().with_filter_strength(42));
    assert!(matches!(
        config.clone().try_with_params(&decode_conflict),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::DecodeComplexity,
            ..
        }))
    ));

    for policy in [
        ConflictPolicy::PreferStandard,
        ConflictPolicy::PreferCustom,
        ConflictPolicy::SnapToSupported,
    ] {
        let params = request.clone().with_conflict_policy(policy);
        let point = config
            .try_resolve_operating_point_with(&params, &image())
            .unwrap();
        assert!(!point.is_exact());
        assert_eq!(
            point.requested_decode_complexity(),
            Some(DecodeComplexity::Fastest)
        );
        let native = point.resolved_custom_as::<WebpCustomParams>().unwrap();
        if policy == ConflictPolicy::PreferCustom {
            assert_eq!(native.method(), Some(6));
            assert_eq!(native.filter_strength(), Some(42));
            assert_eq!(native.segments(), Some(3));
            assert_eq!(
                point.effective_decode_complexity(),
                DecodeComplexity::Unconstrained
            );
            assert!(
                point
                    .adjustments()
                    .iter()
                    .all(|a| matches!(a, ResolutionAdjustment::StandardOverridden { .. }))
            );
        } else {
            assert_eq!(native.method(), Some(1));
            assert_eq!(native.filter_strength(), Some(0));
            assert_eq!(native.segments(), Some(1));
            assert_eq!(
                point.effective_decode_complexity(),
                DecodeComplexity::Fastest
            );
            assert_eq!(point.adjustments().len(), 3);
            assert!(
                point
                    .adjustments()
                    .iter()
                    .all(|a| matches!(a, ResolutionAdjustment::CustomOverridden { .. }))
            );
        }
        let replay = point.apply_to_params(&params);
        let raw = fixture();
        let direct = config
            .dyn_job_with(&params)
            .unwrap()
            .encode(view(&raw))
            .unwrap()
            .into_vec();
        let replayed = config
            .dyn_job_with(&replay)
            .unwrap()
            .encode(view(&raw))
            .unwrap()
            .into_vec();
        assert_eq!(direct, replayed);
        checked_pixels(&direct);
    }

    for policy in [
        ConflictPolicy::Strict,
        ConflictPolicy::PreferCustom,
        ConflictPolicy::PreferStandard,
        ConflictPolicy::SnapToSupported,
    ] {
        let foreign = EncodeParams::new()
            .with_custom(Foreign)
            .with_conflict_policy(policy);
        let point = config.try_resolve_operating_point_with(&foreign, &image());
        if matches!(
            policy,
            ConflictPolicy::Strict | ConflictPolicy::PreferCustom
        ) {
            assert!(matches!(
                point,
                Err(EncodeParamsError::Custom(
                    CustomParamsError::ForeignType { .. }
                ))
            ));
        } else {
            assert!(matches!(
                point.unwrap().adjustments(),
                [ResolutionAdjustment::IgnoredForeignCustom { .. }]
            ));
        }
    }

    let vp8l = EncodeParams::new()
        .with_fidelity(Fidelity::Lossless)
        .with_decode_complexity(DecodeComplexity::Fast)
        .with_effort(Effort::Fixed(2.0))
        .with_prefer_streaming(true);
    assert!(matches!(
        config.clone().try_with_params(&vp8l),
        Err(EncodeParamsError::Effort(EffortError::Unsupported))
    ));
    let vp8l = vp8l.with_effort(Effort::ARCHIVAL);
    assert!(matches!(
        config.clone().try_with_params(&vp8l),
        Err(EncodeParamsError::DecodeComplexity(
            DecodeComplexityError::Unsupported
        ))
    ));
    let point = config
        .try_resolve_operating_point_with(
            &vp8l.with_conflict_policy(ConflictPolicy::SnapToSupported),
            &image(),
        )
        .unwrap();
    assert_eq!(
        point.effective_decode_complexity(),
        DecodeComplexity::Unconstrained
    );
    assert!(point.adjustments().iter().any(|a| matches!(
        a,
        ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::Streaming,
            ..
        }
    )));
}

#[test]
fn alpha_and_near_lossless_knobs_change_the_expected_pixels() {
    let config = WebpEncoderConfig::lossy();
    let raw = fixture();
    let rgba: Vec<_> = raw
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], ((i * 7 + i / 13) % 255) as u8])
        .collect();
    let rgba_view = || PixelView::new(&rgba, W, H, W as usize * 4, &RGBA).unwrap();
    let alpha = EncodeParams::new().with_alpha_quality(30.0);
    let encoded = config
        .dyn_job_with(&alpha)
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    let reference = config
        .dyn_job_with(&EncodeParams::new().with_alpha_quality(100.0))
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    assert_ne!(encoded, reference);
    let decoded = checked_pixels(&encoded);
    let exact_alpha = checked_pixels(&reference);
    let mut changed = 0;
    for ((lossy, exact), source) in decoded
        .as_chunks::<4>()
        .0
        .iter()
        .zip(exact_alpha.as_chunks::<4>().0)
        .zip(rgba.as_chunks::<4>().0)
    {
        assert_eq!(exact[3], source[3]);
        assert!(lossy[3].abs_diff(source[3]) <= 60);
        changed += usize::from(lossy[3] != source[3]);
    }
    assert!(changed > 100);

    let lossless = alpha.with_fidelity(Fidelity::Lossless);
    assert!(matches!(
        config.clone().try_with_params(&lossless),
        Err(EncodeParamsError::UnsupportedKnob {
            axis: ResolutionAxis::AlphaQuality,
            ..
        })
    ));
    assert!(matches!(
        config
            .clone()
            .try_with_params(&EncodeParams::new().with_alpha_quality(f32::NAN)),
        Err(EncodeParamsError::InvalidValue {
            axis: ResolutionAxis::AlphaQuality,
            ..
        })
    ));
    let snap = lossless.with_conflict_policy(ConflictPolicy::SnapToSupported);
    let point = config
        .try_resolve_operating_point_with(&snap, &image())
        .unwrap();
    assert!(matches!(
        point.adjustments(),
        [ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::AlphaQuality,
            ..
        }]
    ));
    assert!(
        config
            .dyn_job_with(&point.apply_to_params(&snap))
            .unwrap()
            .encode(rgba_view())
            .is_ok()
    );

    let keep = EncodeParams::new().with_custom(WebpCustomParams::new().with_exact(true));
    let vp8l = WebpEncoderConfig::lossless();
    let exact = vp8l
        .dyn_job_with(&keep)
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    assert_eq!(checked_pixels(&exact), rgba);
    let near = EncodeParams::new().with_custom(WebpCustomParams::new().with_near_lossless(40));
    let point = vp8l
        .try_resolve_operating_point_with(&near, &image())
        .unwrap();
    assert_eq!(point.effective_fidelity(), None);
    let processed = vp8l
        .dyn_job_with(&near)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let encoded = vp8l
        .dyn_job_with(&point.apply_to_params(&near))
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(processed, encoded);
    let pixels = checked_pixels(&processed);
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw.as_chunks::<3>().0)
            .any(|(a, b)| &a[..3] != b)
    );
    assert!(matches!(
        vp8l.try_with_params(&near.with_fidelity(Fidelity::Lossless)),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Fidelity,
            ..
        }))
    ));
}

#[test]
fn concrete_and_erased_selection_replay_through_codec_set() {
    let config = WebpEncoderConfig::lossy();
    let rejected = EncodeParams::new().with_effort(Effort::ARCHIVAL);
    let selected = EncodeParams::new()
        .with_fidelity(Fidelity::codec_quality(63.0))
        .with_effort(Effort::Adaptive(0.1))
        .with_decode_complexity(DecodeComplexity::Fast)
        .with_custom(
            WebpCustomParams::new()
                .with_preset(Preset::Photo)
                .with_sns_strength(20),
        );
    let choices = [rejected, selected.clone()];
    let image = image();
    let compute = ComputeEnvironment::default();
    let concrete = select_encode_params(&config, &choices, &image, &compute, None, None).unwrap();
    let erased = select_dyn_encode_params(&config, &choices, &image, &compute, None, None).unwrap();
    assert_eq!(concrete.index(), 1);
    assert_eq!(concrete.index(), erased.index());
    assert_eq!(concrete.operating_point(), erased.operating_point());
    assert_eq!(concrete.prior_rejections().len(), 1);
    assert_eq!(
        concrete.prior_rejections()[0].stage,
        erased.prior_rejections()[0].stage
    );
    assert!(matches!(
        erased.prior_rejections()[0].encode_params_error(),
        Some(EncodeParamsError::Effort(EffortError::Unsupported))
    ));

    let raw = fixture();
    let set = CodecSet::new().with_encoder(config.clone());
    let expected = set
        .encode_with_params(ImageFormat::WebP, &selected, view(&raw))
        .unwrap()
        .into_vec();
    let replay = concrete.operating_point().apply_to_params(&selected);
    let actual = set
        .encode_job_from(&config, Some(&replay))
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(actual, expected);
    assert_eq!(profile(&actual), 2);
    checked_pixels(&actual);

    let point = config
        .try_resolve_operating_point_with(&replay, &image)
        .unwrap();
    assert!(point.collapses_with(concrete.operating_point()));
    let default = config.try_resolve_operating_point(&image).unwrap();
    assert!(!default.collapses_with(&point));
    let normal = config
        .try_resolve_operating_point_with(
            &EncodeParams::new().with_decode_complexity(DecodeComplexity::Normal),
            &image,
        )
        .unwrap();
    assert!(normal.is_exact());
    assert!(normal.collapses_with(&default));
}

#[cfg(feature = "analyzer")]
#[test]
fn auto_preset_replays_a_shared_offer() {
    use std::sync::Arc;
    use zenwebp::encoder::analysis::classifier::classifier_request;

    let raw = fixture();
    let offer = Arc::new(zenanalyze::offer_for_request(&raw, W, H, &classifier_request()).unwrap());
    let image = image().with_analysis_arc(Arc::clone(&offer));
    let config = WebpEncoderConfig::with_preset(Preset::Auto, 75.0);
    let point = config.try_resolve_operating_point(&image).unwrap();
    let preset = point
        .resolved_custom_as::<WebpCustomParams>()
        .unwrap()
        .preset()
        .unwrap();
    assert_ne!(preset, Preset::Auto);
    assert_eq!(Arc::strong_count(&offer), 2);
    let base = EncodeParams::new();
    let replay = point.apply_to_params(&base);
    let expected = config
        .dyn_job_with(&base)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let actual = config
        .dyn_job_with(&replay)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(actual, expected);
    checked_pixels(&actual);
}

#[test]
fn adaptive_animation_uses_the_resolved_method_and_decode_tools() {
    use zencodec::animation::FrameDuration;
    use zencodec::encode::AnimationFrameEncoder;

    let params = EncodeParams::new()
        .with_effort(Effort::Adaptive(0.25))
        .with_decode_complexity(DecodeComplexity::Fastest);
    let config = WebpEncoderConfig::lossy().with_quality(51.0);
    let point = config
        .try_resolve_operating_point_with(&params, &image().with_frame_count(2))
        .unwrap();
    assert_eq!(point.effective_native_effort(), Some(5));
    let mut animation = params
        .apply(config)
        .unwrap()
        .job()
        .animation_frame_encoder()
        .unwrap();
    animation.begin(W, H, RGB.clone(), Some(2)).unwrap();
    let raw = fixture();
    let second: Vec<_> = raw.iter().map(|p| !p).collect();
    for source in [&raw, &second] {
        animation
            .push_frame(view(source), FrameDuration::from_millis(45), None)
            .unwrap();
    }
    let bytes = animation.finish(None).unwrap().into_vec();
    let demuxer = WebPDemuxer::new(&bytes).unwrap();
    assert!(demuxer.is_animated());
    assert_eq!(demuxer.frame_count(), 2);
    let native = LossyConfig::new()
        .with_method(5)
        .with_quality(51.0)
        .with_filter_strength(0)
        .with_segments(1);
    for (frame, source) in demuxer.frames().zip([&raw, &second]) {
        assert!(frame.is_lossy);
        assert_eq!(frame.bitstream[0] >> 1 & 7, 2);
        let still = EncodeRequest::lossy(&native, source, PixelLayout::Rgb8, W, H)
            .encode()
            .unwrap();
        assert_eq!(
            frame.bitstream,
            WebPDemuxer::new(&still)
                .unwrap()
                .frame(1)
                .unwrap()
                .bitstream
        );
        checked_pixels(&still);
    }
}

#[test]
fn quality_search_targets_have_distinct_fingerprints() {
    use zenwebp::{EncoderConfig as NativeConfig, ZensimTarget};

    let resolve = |native| {
        let mut config = WebpEncoderConfig::lossy();
        *config.inner_mut() = NativeConfig::Lossy(native);
        config
            .try_resolve_operating_point(&image())
            .unwrap()
            .resolved_fingerprint()
            .unwrap()
    };
    let base = LossyConfig::new();
    let target = ZensimTarget::new(80.0);
    let fixed = resolve(base.clone());
    let targeted = resolve(base.clone().with_target_zensim(target));
    assert_ne!(fixed, targeted);
    assert_ne!(targeted, resolve(base.clone().with_target_zensim(40.0)));

    // With scoring disabled, the target still changes the starting quality.
    // Pass count only affects measured search.
    let one_pass = resolve(base.clone().with_target_zensim(target.with_max_passes(1)));
    assert_eq!(targeted != one_pass, cfg!(feature = "target-zensim"));

    #[cfg(not(feature = "target-zensim"))]
    {
        let raw = fixture();
        let encode = |cfg: &LossyConfig| {
            EncodeRequest::lossy(cfg, &raw, PixelLayout::Rgb8, W, H)
                .encode()
                .unwrap()
        };
        let single_pass = encode(&base.clone().with_target_zensim(40.0));
        let higher = encode(&base.with_target_zensim(80.0));
        assert_ne!(single_pass, higher);
        assert_ne!(checked_pixels(&single_pass), checked_pixels(&higher));
    }
}

#[test]
fn codec_quality_sets_native_dial_directly_and_reconciles_with_custom() {
    let config = WebpEncoderConfig::lossy();
    let raw = fixture();

    // Fidelity::codec_quality(75.0) must set native WebP quality = 75 directly
    // (no double remapping through calibrated_webp_quality).
    let params = EncodeParams::new().with_fidelity(Fidelity::codec_quality(75.0));
    let point = config
        .try_resolve_operating_point_with(&params, &image())
        .unwrap();
    assert!(point.is_exact());
    assert_eq!(
        point.effective_fidelity(),
        Some(Fidelity::codec_quality(75.0))
    );
    assert_eq!(
        point
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .native_quality(),
        Some(75)
    );
    let actual = config
        .dyn_job_with(&params)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let expected = EncodeRequest::lossy(
        &LossyConfig::new().with_quality(75.0),
        &raw,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();
    assert_eq!(actual, expected);

    // Matching native_quality in WebpCustomParams must NOT conflict under Strict.
    let matching = params
        .clone()
        .with_custom(WebpCustomParams::new().with_native_quality(75));
    let point_match = config
        .try_resolve_operating_point_with(&matching, &image())
        .unwrap();
    assert!(point_match.is_exact());

    // Divergent native_quality conflicts under Strict.
    let divergent = params.with_custom(WebpCustomParams::new().with_native_quality(60));
    assert!(matches!(
        config.clone().try_with_params(&divergent),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Fidelity,
            ..
        }))
    ));

    // Explicit calibrated quality helper remains distinct from raw quality 75.
    let calibrated = WebpEncoderConfig::lossy()
        .with_calibrated_quality(75.0)
        .job()
        .encoder()
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_ne!(calibrated, expected);
}

#[test]
fn zensim_a_target_is_calibrated_and_monotonic() {
    use zencodec::encode::FidelityTargetError;

    let config = WebpEncoderConfig::lossy();
    let raw = fixture();
    let mut prev_q = 0u8;
    for score in [32.0f32, 48.0, 62.0, 72.0, 80.0, 86.0] {
        // Under Strict, calibrated open-loop perceptual targets honestly report Substituted.
        let strict = EncodeParams::new().with_fidelity(Fidelity::zensim_a(score));
        assert!(matches!(
            config.clone().try_with_params(&strict),
            Err(EncodeParamsError::Fidelity(
                FidelityTargetError::Substituted { .. }
            ))
        ));

        // Under SnapToSupported, ZENSIM_A_TO_Q maps monotonically to native VP8 quality.
        let snapped = strict.with_conflict_policy(ConflictPolicy::SnapToSupported);
        let point = config
            .try_resolve_operating_point_with(&snapped, &image())
            .unwrap();
        let q = point
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .native_quality()
            .unwrap();
        assert!(
            q >= prev_q,
            "non-monotonic q at score {score}: {q} < {prev_q}"
        );
        prev_q = q;
        assert!(point.adjustments().iter().any(|a| matches!(
            a,
            ResolutionAdjustment::Snapped {
                axis: ResolutionAxis::Fidelity,
                ..
            }
        )));
    }
    assert!(prev_q >= 90);

    let snapped = EncodeParams::new()
        .with_fidelity(Fidelity::zensim_a(75.0))
        .with_conflict_policy(ConflictPolicy::SnapToSupported);
    let encoded = config
        .dyn_job_with(&snapped)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    checked_pixels(&encoded);

    // zensim_b remains honestly uncalibrated: falls back to the active lossy quality
    // rather than inventing a curve before ZensimProfile::B exists.
    let b_low = config
        .try_resolve_operating_point_with(
            &EncodeParams::new()
                .with_fidelity(Fidelity::zensim_b(35.0))
                .with_conflict_policy(ConflictPolicy::SnapToSupported),
            &image(),
        )
        .unwrap();
    let b_high = config
        .try_resolve_operating_point_with(
            &EncodeParams::new()
                .with_fidelity(Fidelity::zensim_b(90.0))
                .with_conflict_policy(ConflictPolicy::SnapToSupported),
            &image(),
        )
        .unwrap();
    assert_eq!(
        b_low
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .native_quality(),
        b_high
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .native_quality()
    );
}

#[test]
fn prefer_streaming_false_is_exact_and_true_is_advisory() {
    let config = WebpEncoderConfig::lossy();
    assert_eq!(config.prefers_streaming(), Some(false));

    let no_stream = EncodeParams::new().with_prefer_streaming(false);
    let exact = config
        .try_resolve_operating_point_with(&no_stream, &image())
        .unwrap();
    assert!(exact.is_exact());
    assert!(exact.adjustments().is_empty());

    let want_stream = EncodeParams::new().with_prefer_streaming(true);
    let advisory = config
        .try_resolve_operating_point_with(&want_stream, &image())
        .unwrap();
    assert!(matches!(
        advisory.adjustments(),
        [ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::Streaming,
            ..
        }]
    ));
}

#[test]
fn decode_cost_and_relative_file_size_cover_all_vp8_and_vp8l_stops() {
    let lossy = WebpEncoderConfig::lossy();
    let lossless = WebpEncoderConfig::lossless();

    for class in [
        ContentClass::Photo,
        ContentClass::Graphic,
        ContentClass::Mixed,
    ] {
        let img = image().with_content_class(class);

        // VP8 methods m0..=6: populated and monotonically non-increasing file size.
        let mut sizes = Vec::new();
        for m in 0..=6 {
            let p = lossy
                .try_resolve_operating_point_with(
                    &EncodeParams::new().with_effort(Effort::CodecSpecific(m)),
                    &img,
                )
                .unwrap();
            let rel = p
                .relative_file_size()
                .expect("VP8 relative_file_size should be populated for all methods");
            let cost = p
                .decode_cost()
                .expect("VP8 decode_cost should be populated");
            assert!(rel > 0.5 && rel < 2.0);
            assert!(cost > 1.0 && cost < 6.0);
            sizes.push(rel);
        }
        assert!(sizes[0] > sizes[4]);
        assert!(sizes[4] > sizes[6]);

        // VP8 decode complexity tiers: Fast/Fastest cheaper to decode than Normal,
        // and Fastest >= Fast >= Normal relative file size.
        let normal = lossy
            .try_resolve_operating_point_with(
                &EncodeParams::new().with_decode_complexity(DecodeComplexity::Normal),
                &img,
            )
            .unwrap();
        let fast = lossy
            .try_resolve_operating_point_with(
                &EncodeParams::new().with_decode_complexity(DecodeComplexity::Fast),
                &img,
            )
            .unwrap();
        let fastest = lossy
            .try_resolve_operating_point_with(
                &EncodeParams::new().with_decode_complexity(DecodeComplexity::Fastest),
                &img,
            )
            .unwrap();
        assert!(fast.decode_cost().unwrap() < normal.decode_cost().unwrap());
        assert!(fastest.decode_cost().unwrap() <= normal.decode_cost().unwrap());
        assert!(fastest.relative_file_size().unwrap() >= fast.relative_file_size().unwrap());

        // VP8L methods m0..=6 + ARCHIVAL: populated and monotonic.
        let mut vp8l_sizes = Vec::new();
        for m in 0..=6 {
            let p = lossless
                .try_resolve_operating_point_with(
                    &EncodeParams::new().with_effort(Effort::CodecSpecific(m)),
                    &img,
                )
                .unwrap();
            let rel = p
                .relative_file_size()
                .expect("VP8L relative_file_size should be populated");
            assert!(p.decode_cost().is_some());
            vp8l_sizes.push(rel);
        }
        let archival = lossless
            .try_resolve_operating_point_with(
                &EncodeParams::new().with_effort(Effort::ARCHIVAL),
                &img,
            )
            .unwrap();
        let archival_rel = archival
            .relative_file_size()
            .expect("VP8L ARCHIVAL relative_file_size should be populated");
        assert!(vp8l_sizes[0] > vp8l_sizes[4]);
        assert!(vp8l_sizes[4] >= vp8l_sizes[6]);
        assert!(archival_rel < vp8l_sizes[6]);
    }
}

#[test]
fn work_budget_effort_is_deterministic_monotonic_and_matches_all_encode_paths() {
    use zencodec::animation::FrameDuration;
    use zencodec::encode::AnimationFrameEncoder;

    let lossy = WebpEncoderConfig::lossy();
    let lossless = WebpEncoderConfig::lossless();

    // Monotonic VP8 WorkBudget::PerMegapixel across budgets.
    let mut prev = 0i32;
    for units in [1u64, 36, 40, 45, 90, 100, 110, 250, 10_000] {
        let p = lossy
            .try_resolve_operating_point_with(
                &EncodeParams::new().with_effort(Effort::work_per_megapixel(units)),
                &image(),
            )
            .unwrap();
        let m = p.effective_native_effort().unwrap();
        assert!(
            m >= prev,
            "non-monotonic VP8 work budget {units}: {m} < {prev}"
        );
        prev = m;
    }
    assert_eq!(prev, 6);

    // VP8L reaches ARCHIVAL only when budget >= archival cost.
    let mid_vp8l = lossless
        .try_resolve_operating_point_with(
            &EncodeParams::new().with_effort(Effort::work_per_megapixel(3_000)),
            &image(),
        )
        .unwrap();
    assert_eq!(mid_vp8l.effective_native_effort(), Some(6));
    assert_ne!(mid_vp8l.effective_effort(), Some(Effort::ARCHIVAL));

    let archival_vp8l = lossless
        .try_resolve_operating_point_with(
            &EncodeParams::new().with_effort(Effort::work_per_megapixel(30_000)),
            &image(),
        )
        .unwrap();
    assert_eq!(archival_vp8l.effective_effort(), Some(Effort::ARCHIVAL));
    assert_eq!(archival_vp8l.effective_native_effort(), Some(6));

    // PerImage budget scales cleanly with image size & frame count.
    let megapixel = ImageCharacteristics::new(1000, 1000, PixelFormat::RGB8_SRGB);
    let per_image = EncodeParams::new().with_effort(Effort::work(100));
    let mp_point = lossy
        .try_resolve_operating_point_with(&per_image, &megapixel)
        .unwrap();
    let two_frame = lossy
        .try_resolve_operating_point_with(&per_image, &megapixel.clone().with_frame_count(2))
        .unwrap();
    assert_eq!(mp_point.effective_native_effort(), Some(4));
    assert_eq!(two_frame.effective_native_effort(), Some(2));

    // Work budget conflicts with explicit custom method under Strict.
    let conflict = EncodeParams::new()
        .with_effort(Effort::work_per_megapixel(100))
        .with_custom(WebpCustomParams::new().with_method(6));
    assert!(matches!(
        lossy.clone().try_with_params(&conflict),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Effort,
            ..
        }))
    ));

    // Byte-exact agreement across one-shot, RowEncoder, and AnimationFrameEncoder with begin().
    let raw = fixture();
    let work_params = EncodeParams::new().with_effort(Effort::work_per_megapixel(90));
    let op = lossy
        .try_resolve_operating_point_with(&work_params, &image())
        .unwrap();
    let chosen_method = op.effective_native_effort().unwrap() as u8;
    assert_eq!(chosen_method, 3);

    let expected = EncodeRequest::lossy(
        &LossyConfig::new().with_method(chosen_method),
        &raw,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();

    let oneshot = lossy
        .dyn_job_with(&work_params)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(oneshot, expected);

    let mut rows = lossy
        .dyn_job_with(&work_params)
        .unwrap()
        .into_row_encoder(&EncodeDeclaration::new(W, H, PixelFormat::RGB8_SRGB))
        .unwrap();
    rows.push_rows(view(&raw)).unwrap();
    assert_eq!(rows.finish().unwrap().into_vec(), expected);

    // PerImage budget on a 4-frame animation matches OperatingPoint when begin() declares 4 frames.
    // 4 frames * 153 * 131 = 80,172 pixels (~0.0802 MP).
    // Budget = 8 units => m4 costs ceil(0.0802 * 96) = 8, m5 costs ceil(0.0802 * 106) = 9 -> picks m4.
    let anim_work = EncodeParams::new().with_effort(Effort::work(8));
    let anim_op = lossy
        .try_resolve_operating_point_with(&anim_work, &image().with_frame_count(4))
        .unwrap();
    let anim_method = anim_op.effective_native_effort().unwrap() as u8;
    assert_eq!(anim_method, 4);

    let mut anim = anim_work
        .apply(lossy.clone())
        .unwrap()
        .job()
        .animation_frame_encoder()
        .unwrap();
    anim.begin(W, H, RGB.clone(), Some(4)).unwrap();
    for _ in 0..4 {
        anim.push_frame(view(&raw), FrameDuration::from_millis(50), None)
            .unwrap();
    }
    let anim_bytes = anim.finish(None).unwrap().into_vec();
    let demux = WebPDemuxer::new(&anim_bytes).unwrap();
    assert_eq!(demux.frame_count(), 4);
    let expected_frame = EncodeRequest::lossy(
        &LossyConfig::new().with_method(anim_method),
        &raw,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();
    assert_eq!(
        demux.frame(1).unwrap().bitstream,
        WebPDemuxer::new(&expected_frame)
            .unwrap()
            .frame(1)
            .unwrap()
            .bitstream
    );
}

#[test]
fn webp_custom_params_extended_knobs_and_validation() {
    let lossy = WebpEncoderConfig::lossy();
    let lossless = WebpEncoderConfig::lossless();
    let raw = fixture();
    let rgba: Vec<_> = raw
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], ((i * 5 + 13) % 255) as u8])
        .collect();
    let rgba_view = || PixelView::new(&rgba, W, H, W as usize * 4, &RGBA).unwrap();

    // 1. with_lossless(true) + with_near_lossless(60) from a lossy template!
    let nl_from_lossy = EncodeParams::new().with_custom(
        WebpCustomParams::new()
            .with_lossless(true)
            .with_near_lossless(60),
    );
    let pt = lossy
        .try_resolve_operating_point_with(&nl_from_lossy, &image())
        .unwrap();
    assert!(pt.is_exact());
    let resolved = pt.resolved_custom_as::<WebpCustomParams>().unwrap();
    assert_eq!(resolved.lossless(), Some(true));
    assert_eq!(resolved.near_lossless(), Some(60));
    let nl_bytes = lossy
        .dyn_job_with(&nl_from_lossy)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let nl_replay = lossy
        .dyn_job_with(&pt.apply_to_params(&nl_from_lossy))
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(nl_bytes, nl_replay);
    assert!(
        !WebPDemuxer::new(&nl_bytes)
            .unwrap()
            .frame(1)
            .unwrap()
            .is_lossy
    );

    // with_lossless(true) conflicts with Fidelity::codec_quality(75.0) under Strict.
    let mode_conflict = EncodeParams::new()
        .with_fidelity(Fidelity::codec_quality(75.0))
        .with_custom(WebpCustomParams::new().with_lossless(true));
    assert!(matches!(
        lossy.clone().try_with_params(&mode_conflict),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Fidelity,
            ..
        }))
    ));
    let prefer_custom = lossy
        .try_resolve_operating_point_with(
            &mode_conflict
                .clone()
                .with_conflict_policy(ConflictPolicy::PreferCustom),
            &image(),
        )
        .unwrap();
    assert_eq!(
        prefer_custom
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .lossless(),
        Some(true)
    );

    // 2. with_target_size on VP8 and VP8L.
    let ts_params = EncodeParams::new().with_custom(WebpCustomParams::new().with_target_size(2500));
    let ts_point = lossy
        .try_resolve_operating_point_with(&ts_params, &image())
        .unwrap();
    assert_eq!(
        ts_point
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .target_size(),
        Some(2500)
    );
    let ts_out = lossy
        .dyn_job_with(&ts_params)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let ts_replay = lossy
        .dyn_job_with(&ts_point.apply_to_params(&ts_params))
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(ts_out, ts_replay);
    checked_pixels(&ts_out);

    // 3. with_target_psnr on VP8 + validation + VP8L rejection.
    let psnr_params =
        EncodeParams::new().with_custom(WebpCustomParams::new().with_target_psnr(38.0));
    let psnr_point = lossy
        .try_resolve_operating_point_with(&psnr_params, &image())
        .unwrap();
    assert_eq!(
        psnr_point
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .target_psnr(),
        Some(38.0)
    );
    let psnr_out = lossy
        .dyn_job_with(&psnr_params)
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    let psnr_replay = lossy
        .dyn_job_with(&psnr_point.apply_to_params(&psnr_params))
        .unwrap()
        .encode(view(&raw))
        .unwrap()
        .into_vec();
    assert_eq!(psnr_out, psnr_replay);
    for bad in [f32::NAN, f32::INFINITY, -1.0] {
        assert!(matches!(
            lossy.clone().try_with_params(
                &EncodeParams::new().with_custom(WebpCustomParams::new().with_target_psnr(bad))
            ),
            Err(EncodeParamsError::InvalidValue {
                axis: ResolutionAxis::Custom,
                ..
            })
        ));
    }
    assert!(matches!(
        lossless.clone().try_with_params(&psnr_params),
        Err(EncodeParamsError::UnsupportedKnob {
            axis: ResolutionAxis::Custom,
            ..
        })
    ));

    // 4. with_alpha_effort on RGBA VP8 + range check + VP8L rejection.
    let ae0 = EncodeParams::new().with_custom(WebpCustomParams::new().with_alpha_effort(0));
    let ae6 = EncodeParams::new().with_custom(WebpCustomParams::new().with_alpha_effort(6));
    let ae0_pt = lossy
        .try_resolve_operating_point_with(&ae0, &image())
        .unwrap();
    assert_eq!(
        ae0_pt
            .resolved_custom_as::<WebpCustomParams>()
            .unwrap()
            .alpha_effort(),
        Some(0)
    );
    let out0 = lossy
        .dyn_job_with(&ae0)
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    let out0_replay = lossy
        .dyn_job_with(&ae0_pt.apply_to_params(&ae0))
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    let out6 = lossy
        .dyn_job_with(&ae6)
        .unwrap()
        .encode(rgba_view())
        .unwrap()
        .into_vec();
    assert_eq!(out0, out0_replay);
    assert_ne!(out0, out6);
    assert!(matches!(
        lossy.clone().try_with_params(
            &EncodeParams::new().with_custom(WebpCustomParams::new().with_alpha_effort(7))
        ),
        Err(EncodeParamsError::InvalidValue {
            axis: ResolutionAxis::Custom,
            ..
        })
    ));
    assert!(matches!(
        lossless.clone().try_with_params(&ae0),
        Err(EncodeParamsError::UnsupportedKnob {
            axis: ResolutionAxis::Custom,
            ..
        })
    ));

    // 5. __expert SharpYuvSetting::Custom round-trip & replay fidelity.
    #[cfg(feature = "__expert")]
    {
        use zenwebp::{SharpYuvConfig, SharpYuvSetting};
        let custom_cfg = SharpYuvConfig::newton()
            .with_max_iterations(2)
            .with_convergence_threshold(0.25)
            .with_refine_y(false);
        let sy_params = EncodeParams::new().with_custom(
            WebpCustomParams::new().with_sharp_yuv_setting(SharpYuvSetting::Custom(custom_cfg)),
        );
        let sy_pt = lossy
            .try_resolve_operating_point_with(&sy_params, &image())
            .unwrap();
        let sy_resolved = sy_pt.resolved_custom_as::<WebpCustomParams>().unwrap();
        assert_eq!(sy_resolved.sharp_yuv(), Some(true));
        match sy_resolved.sharp_yuv_setting() {
            Some(SharpYuvSetting::Custom(SharpYuvConfig::Newton {
                max_iterations,
                convergence_threshold,
                refine_y,
                ..
            })) => {
                assert_eq!(max_iterations, 2);
                assert_eq!(convergence_threshold, 0.25);
                assert!(!refine_y);
            }
            other => panic!("expected SharpYuvSetting::Custom(Newton), got {other:?}"),
        }
        let direct = lossy
            .dyn_job_with(&sy_params)
            .unwrap()
            .encode(view(&raw))
            .unwrap()
            .into_vec();
        let replay = lossy
            .dyn_job_with(&sy_pt.apply_to_params(&sy_params))
            .unwrap()
            .encode(view(&raw))
            .unwrap()
            .into_vec();
        assert_eq!(direct, replay);
    }
}

#[test]
fn animation_begin_validates_declaration_and_undeclared_falls_back_to_single_frame() {
    use zencodec::animation::FrameDuration;
    use zencodec::encode::AnimationFrameEncoder;

    let config = WebpEncoderConfig::lossy().with_quality(60.0);
    let raw = fixture();

    // Undeclared streaming animation (no begin()) falls back to frame_count = 1.
    let params = EncodeParams::new().with_effort(Effort::Adaptive(0.25));
    let mut undeclared = params
        .apply(config.clone())
        .unwrap()
        .job()
        .animation_frame_encoder()
        .unwrap();
    undeclared
        .push_frame(view(&raw), FrameDuration::from_millis(50), None)
        .unwrap();
    undeclared
        .push_frame(view(&raw), FrameDuration::from_millis(50), None)
        .unwrap();
    let undeclared_bytes = undeclared.finish(None).unwrap().into_vec();
    let expected_m6 = EncodeRequest::lossy(
        &LossyConfig::new().with_method(6).with_quality(60.0),
        &raw,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap();
    assert_eq!(
        WebPDemuxer::new(&undeclared_bytes)
            .unwrap()
            .frame(1)
            .unwrap()
            .bitstream,
        WebPDemuxer::new(&expected_m6)
            .unwrap()
            .frame(1)
            .unwrap()
            .bitstream
    );

    // Double begin() fails.
    let mut anim = config.clone().job().animation_frame_encoder().unwrap();
    anim.begin(W, H, RGB.clone(), Some(2)).unwrap();
    assert!(anim.begin(W, H, RGB.clone(), Some(2)).is_err());

    // Declared frame_count == 0 fails.
    let mut anim = config.clone().job().animation_frame_encoder().unwrap();
    assert!(anim.begin(W, H, RGB.clone(), Some(0)).is_err());

    // Pushing more frames than declared fails.
    let mut anim = config.clone().job().animation_frame_encoder().unwrap();
    anim.begin(W, H, RGB.clone(), Some(1)).unwrap();
    anim.push_frame(view(&raw), FrameDuration::from_millis(40), None)
        .unwrap();
    assert!(
        anim.push_frame(view(&raw), FrameDuration::from_millis(40), None)
            .is_err()
    );

    // Finishing with fewer frames than declared fails.
    let mut anim = config.clone().job().animation_frame_encoder().unwrap();
    anim.begin(W, H, RGB.clone(), Some(2)).unwrap();
    anim.push_frame(view(&raw), FrameDuration::from_millis(40), None)
        .unwrap();
    assert!(anim.finish(None).is_err());

    // Pushing mismatched pixel format fails.
    let mut anim = config.clone().job().animation_frame_encoder().unwrap();
    anim.begin(W, H, RGBA.clone(), Some(1)).unwrap();
    assert!(
        anim.push_frame(view(&raw), FrameDuration::from_millis(40), None)
            .is_err()
    );
}
