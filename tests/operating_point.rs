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
        assert!(!effort.supports_work_budget());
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
        Effort::work(100),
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
    let rejected = EncodeParams::new().with_effort(Effort::work_per_megapixel(30));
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
    assert_eq!(point.effective_native_effort(), Some(6));
    let mut animation = params
        .apply(config)
        .unwrap()
        .job()
        .animation_frame_encoder()
        .unwrap();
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
        .with_method(6)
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
