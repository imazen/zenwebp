//! Unit tests for the zencodec adapter layer.

use super::color::resolve_webp_icc;
use super::decode::negotiate_format;
use super::*;
use crate::{DecodeError, PixelLayout};
use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;
use zencodec::decode::{OutputInfo, SinkError};
use zencodec::{ImageFormat, Orientation, ResourceLimits};
use zenpixels::{AlphaMode, PixelBuf, PixelFormat, PixelView, SampleLayout};

/// `push_rows` + `finish` must give the bytes `encode` gives: lossy and
/// lossless, RGB8 and RGBA8, odd and even sizes, every strip height, every
/// lossy method (method >= 1 selects libwebp-exact chroma, which the
/// removed row-pair YUV accumulator did not use).
#[test]
fn push_rows_matches_one_shot_bytes() {
    use zencodec::encode::{EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, RowEncoder};
    for (w, h) in [(1u32, 1u32), (2, 2), (3, 5), (17, 9), (67, 45)] {
        for desc in [PixelFormat::RGB8_SRGB, PixelFormat::RGBA8_SRGB] {
            let bpp = desc.layout().bytes_per_pixel();
            let px: Vec<u8> = (0..(w * h) as usize * bpp)
                .map(|i| (i * 37 % 251) as u8 ^ (i / 7) as u8)
                .collect();
            let stride = w as usize * bpp;
            let whole = || PixelView::new(&px, w, h, stride, &desc).unwrap();
            let mut configs: Vec<(alloc::string::String, WebpEncoderConfig)> = (0..=6u8)
                .map(|m| {
                    (
                        alloc::format!("lossy m{m}"),
                        WebpEncoderConfig::lossy().with_quality(80.0).with_method(m),
                    )
                })
                .collect();
            configs.push(("lossless".into(), WebpEncoderConfig::lossless()));
            for (name, cfg) in configs {
                let want = cfg
                    .clone()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(whole())
                    .unwrap()
                    .into_vec();
                let decl = EncodeDeclaration::new(w, h, desc.clone());
                for strip in [1u32, 2, 3, 7, h] {
                    let mut enc = cfg.clone().job().row_encoder(&decl).unwrap();
                    let mut y = 0;
                    while y < h {
                        let n = strip.min(h - y);
                        let s = PixelView::new(
                            &px[y as usize * stride..(y + n) as usize * stride],
                            w,
                            n,
                            stride,
                            &desc,
                        )
                        .unwrap();
                        enc.push_rows(s).unwrap();
                        y += n;
                    }
                    let got = enc.finish().unwrap().into_vec();
                    assert_eq!(
                        got, want,
                        "{w}x{h} {desc:?} {name} strip {strip}: push_rows differs from encode"
                    );
                }
            }
        }
    }
}
use alloc::vec;

use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};

fn make_rgb8_pixels(w: u32, h: u32) -> PixelBuf {
    let mut buf = PixelBuf::new(w, h, PixelFormat::RGB8_SRGB).unwrap();
    let mut s = buf.as_view_mut();
    for y in 0..h {
        let row = s.row_mut(y);
        for (i, b) in row.iter_mut().enumerate() {
            *b = ((y * w * 3 + i as u32) % 256) as u8;
        }
    }
    buf
}

fn make_rgba8_pixels(w: u32, h: u32) -> PixelBuf {
    let mut buf = PixelBuf::new(w, h, PixelFormat::RGBA8_SRGB).unwrap();
    let mut s = buf.as_view_mut();
    for y in 0..h {
        let row = s.row_mut(y);
        for chunk in row.as_chunks_mut::<4>().0 {
            *chunk = [100, 150, 200, 255];
        }
    }
    buf
}

#[test]
fn roundtrip_rgb8_lossy() {
    let buf = make_rgb8_pixels(64, 64);
    let enc = WebpEncoderConfig::lossy().with_quality(90.0);
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);

    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn roundtrip_rgba8_lossless() {
    let buf = make_rgba8_pixels(32, 32);
    let enc = WebpEncoderConfig::lossless();
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
    assert!(!output.is_empty());

    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert_eq!(decoded.width(), 32);
    assert_eq!(decoded.height(), 32);
}

#[test]
fn probe_header() {
    let buf = make_rgb8_pixels(16, 16);
    let enc = WebpEncoderConfig::lossy();
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

    let dec = WebpDecoderConfig::new();
    let info = dec.probe_header(output.data()).unwrap();
    assert_eq!(info.width, 16);
    assert_eq!(info.height, 16);
    assert_eq!(info.format, ImageFormat::WebP);
}

#[test]
fn job_with_stop() {
    let buf = make_rgb8_pixels(8, 8);
    let enc = WebpEncoderConfig::lossy();
    let output = enc
        .job()
        .with_pulse(how_far::SharedPulse::new(how_far::StopOnly::new(
            enough::Unstoppable,
        )))
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();
    assert!(!output.is_empty());
}

#[test]
fn four_layer_encode_flow() {
    let buf = make_rgb8_pixels(8, 8);
    let config = WebpEncoderConfig::lossy().with_quality(80.0);
    let output = config
        .job()
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);
}

#[test]
fn four_layer_decode_flow() {
    let buf = make_rgb8_pixels(8, 8);
    let encoded = WebpEncoderConfig::lossy()
        .job()
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    let config = WebpDecoderConfig::new();
    let job = config.clone().job();
    let info = job.output_info(encoded.data()).unwrap();
    assert_eq!(info.width, 8);
    assert_eq!(info.height, 8);

    let decoded = config
        .job()
        .decoder(Cow::Borrowed(encoded.data()), &[])
        .unwrap()
        .decode()
        .unwrap();
    assert_eq!(decoded.width(), 8);
    assert_eq!(decoded.height(), 8);
}

#[test]
fn effort_and_quality_getters() {
    let config = WebpEncoderConfig::lossy()
        .with_calibrated_quality(75.0)
        .with_effort(5);

    assert_eq!(config.calibrated_quality(), Some(75.0));
    assert_eq!(config.generic_effort(), Some(5));
    assert!(!config.inner().is_lossless());

    let lossless = WebpEncoderConfig::lossless();
    assert!(lossless.inner().is_lossless());
}

#[test]
fn fidelity_targets_roundtrip() {
    use zencodec::encode::{EncoderConfig as ZEncoderConfig, Fidelity};

    // Lossless wins, even from a lossy-configured start.
    let ll = WebpEncoderConfig::lossy().with_fidelity(Fidelity::Lossless);
    assert_eq!(ll.resolved_target_fidelity(), Some(Fidelity::Lossless));
    assert!(ll.inner().is_lossless());

    // Lossy quality even from a lossless start (the with_lossless_mode(false) switch).
    let cq = WebpEncoderConfig::lossless().with_fidelity(Fidelity::codec_quality(70.0));
    assert_eq!(
        cq.resolved_target_fidelity(),
        Some(Fidelity::codec_quality(70.0))
    );
    assert!(!cq.inner().is_lossless());

    // SSIM2 + butteraugli map through the measured inverse tables (omni
    // fleet sweep 2026-06-23), reported as codec_quality. Check the clamped
    // extremes (robust, no interpolation) and the mapping direction.
    use zencodec::encode::LossyTarget;
    let q_of = |c: &WebpEncoderConfig| match c.resolved_target_fidelity() {
        Some(Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q))) => q,
        other => panic!("expected codec_quality, got {other:?}"),
    };
    // Excellent target → top of the dial; poor target → bottom.
    assert_eq!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(95.0))),
        95.0
    );
    assert_eq!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(50.0))),
        5.0
    );
    assert_eq!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(1.0))),
        95.0
    );
    assert_eq!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(10.0))),
        5.0
    );
    // Monotone interior: higher SSIM2 → higher quality; larger butteraugli
    // distance (worse) → lower quality.
    assert!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(70.0)))
            < q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::ssim2(85.0)))
    );
    assert!(
        q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(5.0)))
            < q_of(&WebpEncoderConfig::lossy().with_fidelity(Fidelity::butteraugli(3.0)))
    );
}

#[test]
fn output_info_minimal() {
    let buf = make_rgb8_pixels(4, 4);
    let encoded = WebpEncoderConfig::lossy()
        .job()
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    let dec = WebpDecoderConfig::new();
    let info = dec.job().output_info(encoded.data()).unwrap();
    assert_eq!(info.width, 4);
    assert_eq!(info.height, 4);
}

#[test]
fn encoder_trait_roundtrip() {
    let buf = make_rgb8_pixels(16, 16);
    let config = WebpEncoderConfig::lossy().with_quality(80.0);
    let encoder = config.job().encoder().unwrap();
    let output = encoder.encode(buf.as_view()).unwrap();
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);

    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert!(decoded.width() > 0);
    assert!(decoded.height() > 0);
}

/// The encode memory pre-flight gates on the CALIBRATED peak estimate
/// (`heuristics::estimate_encode` working set + the held input buffer),
/// not just the raw `w*h*bpp` input buffer. 1024×1024 RGB8 lossy: the
/// input buffer is 3 MiB — the old input-buffer check ADMITTED it under
/// an 8 MiB cap — but the calibrated peak (8.5 MB fixed + 3.4 B/px
/// working + the held input) is ~15 MB, well past the budget. The honest
/// check must reject up front with `LimitKind::Memory`.
#[test]
fn encode_memory_preflight_rejects_calibrated_peak_over_budget() {
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};

    let cap: u64 = 8 * 1024 * 1024;
    let (w, h) = (1024u32, 1024u32);
    let input_bytes = w as u64 * h as u64 * 3;
    assert!(
        input_bytes < cap,
        "input buffer must fit the cap (the old check admitted this size)"
    );
    // Pin the test's premise to the model the gate reads: the calibrated
    // peak for this exact config must exceed the cap.
    let config = WebpEncoderConfig::lossy();
    let est = crate::heuristics::estimate_encode(w, h, 3, &config.inner)
        .peak_memory_bytes
        .saturating_add(input_bytes);
    assert!(est > cap, "calibrated peak {est} must exceed cap {cap}");

    let buf = make_rgb8_pixels(w, h);
    let err = config
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(cap))
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .expect_err("honest pre-flight must reject");
    assert_eq!(
        err.error().category(),
        ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory)),
        "rejection must be the memory-limit path, got: {err}"
    );
}

/// A budget that covers the calibrated peak admits the encode and it
/// completes (moderate 64 MiB cap for a 1024×1024 RGB8 lossy encode whose
/// modeled peak is ~15 MiB).
#[test]
fn encode_memory_preflight_admits_within_budget() {
    let (w, h) = (1024u32, 1024u32);
    let config = WebpEncoderConfig::lossy();
    let cap: u64 = 64 * 1024 * 1024;
    let est = crate::heuristics::estimate_encode(w, h, 3, &config.inner)
        .peak_memory_bytes
        .saturating_add(w as u64 * h as u64 * 3);
    assert!(
        est <= cap,
        "modeled peak {est} must fit the moderate cap {cap}"
    );

    let buf = make_rgb8_pixels(w, h);
    let output = config
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(cap))
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .expect("64 MiB budget must admit a 1 MP lossy encode");
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);
}

#[test]
fn encoder_trait_gray8() {
    let mut buf = PixelBuf::new(16, 16, PixelFormat::GRAY8_SRGB).unwrap();
    {
        let mut s = buf.as_view_mut();
        for y in 0..16u32 {
            let row = s.row_mut(y);
            for (i, b) in row.iter_mut().enumerate() {
                *b = ((y as usize * 16 + i) % 256) as u8;
            }
        }
    }
    let config = WebpEncoderConfig::lossy().with_quality(80.0);
    let output = config
        .job()
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();
    assert!(!output.is_empty());
}

#[test]
fn dyn_encoder_path() {
    let buf = make_rgb8_pixels(32, 32);
    let config = WebpEncoderConfig::lossy().with_quality(75.0);
    let dyn_enc = config.job().dyn_encoder().unwrap();
    let output = dyn_enc.encode(buf.as_view()).unwrap();
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);
}

// ── Error envelope (Pattern B): category + codec name survive Dyn erasure ──

/// The forcing test for Pattern B. Drive the decoder through **`Dyn`**
/// dispatch, where the error is erased to a `BoxedError`
/// (`Box<dyn Error + Send + Sync>`). Under Pattern A (a native `type Error`)
/// the concrete error is no longer downcastable, so both lookups return
/// `None`; under Pattern B the single concrete `At<CodecError>` envelope
/// survives the erasure and a generic consumer recovers the category and the
/// originating codec name. Models the testkit's
/// `minimal_envelope_category_survives_dyn_erasure`.
#[test]
fn envelope_category_survives_dyn_erasure() {
    use zencodec::decode::DynDecoderConfig;
    use zencodec::errors::ImageError;
    use zencodec::{CodecError, CodecErrorExt, ErrorCategory};

    let cfg = WebpDecoderConfig::new();
    let dyn_cfg: &dyn DynDecoderConfig = &cfg;
    // A non-RIFF buffer past the 20-byte length guard fails the RIFF
    // signature check → `DecodeError::RiffSignatureInvalid` → `Image(Malformed)`.
    let erased = dyn_cfg
        .dyn_job()
        .probe(b"not a valid webp file")
        .expect_err("malformed input must fail to probe");

    assert_eq!(
        erased.error_category(),
        Some(ErrorCategory::Image(ImageError::Malformed))
    );
    assert_eq!(
        erased.codec_error().and_then(CodecError::codec),
        Some("zenwebp")
    );
}

/// On the typed (non-erased) path the `At<CodecError>` answers the category
/// and codec name directly, and the native `DecodeError` is still reachable
/// as the envelope's detail via the source chain.
#[test]
fn envelope_on_typed_decode_path() {
    use zencodec::decode::{DecodeJob, DecoderConfig};
    use zencodec::errors::ImageError;
    use zencodec::{CodecError, CodecErrorExt, ErrorCategory};

    let err = <WebpDecoderConfig as DecoderConfig>::job(WebpDecoderConfig::new())
        .probe(b"not a valid webp file")
        .expect_err("malformed input must fail to probe");

    // The concrete envelope answers both axes without any downcast.
    assert_eq!(
        err.error().category(),
        ErrorCategory::Image(ImageError::Malformed)
    );
    assert_eq!(err.error().codec(), Some("zenwebp"));
    // ...and the extension trait recovers them by walking the chain too.
    assert_eq!(
        err.error_category(),
        Some(ErrorCategory::Image(ImageError::Malformed))
    );
    assert_eq!(
        err.codec_error().and_then(CodecError::codec),
        Some("zenwebp")
    );
    // The native DecodeError detail is still reachable for its message.
    assert!(err.find_cause::<DecodeError>().is_some());
}

#[test]
fn encode_in_place() {
    let mut data = vec![0u8; 16 * 16 * 4];
    for chunk in data.as_chunks_mut::<4>().0 {
        *chunk = [100, 150, 200, 255];
    }
    let format = PixelFormat::RGBA8_SRGB;
    let view = zenpixels::PixelViewMut::new(&mut data, 16, 16, 16 * 4, &format).unwrap();
    let config = WebpEncoderConfig::lossy().with_quality(75.0);
    let output = config
        .job()
        .encoder()
        .unwrap()
        .encode_in_place(view)
        .unwrap();
    assert!(!output.is_empty());
}

#[test]
fn capabilities_encode() {
    let caps = WebpEncoderConfig::capabilities();
    assert!(caps.icc());
    assert!(caps.exif());
    assert!(caps.xmp());
    assert!(caps.stop());
    assert!(caps.lossy());
    assert!(caps.lossless());
    assert!(caps.animation());
    assert!(caps.push_rows());
    assert!(caps.native_alpha());
    assert!(caps.enforces_max_pixels());
    assert!(caps.enforces_max_memory());
    assert_eq!(caps.effort_range(), Some([0, 10]));
    assert_eq!(caps.quality_range(), Some([0.0, 100.0]));
    // WebP doesn't natively support these
    assert!(!caps.cicp());
    assert!(!caps.hdr());
    assert!(!caps.native_16bit());
}

#[test]
fn capabilities_decode() {
    let caps = WebpDecoderConfig::capabilities();
    assert!(caps.icc());
    assert!(caps.exif());
    assert!(caps.xmp());
    assert!(caps.stop());
    assert!(caps.animation());
    assert!(caps.cheap_probe());
    assert!(caps.native_alpha());
    assert!(caps.enforces_max_pixels());
    assert!(caps.enforces_max_memory());
    // WebP doesn't natively support these
    assert!(!caps.cicp());
    assert!(!caps.hdr());
    assert!(!caps.native_16bit());
    assert!(caps.streaming());
}

#[test]
fn animation_roundtrip_lazy_decode() {
    use zencodec::animation::FrameDuration;
    use zencodec::decode::AnimationFrameDecoder;
    use zencodec::encode::AnimationFrameEncoder;

    // Encode a 3-frame animation.
    let frame1 = make_rgba8_pixels(16, 16);
    let frame2 = make_rgba8_pixels(16, 16);
    let frame3 = make_rgba8_pixels(16, 16);
    let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
    let mut enc = enc_config.job().animation_frame_encoder().unwrap();
    enc.push_frame(frame1.as_view(), FrameDuration::from_millis(100), None)
        .unwrap();
    enc.push_frame(frame2.as_view(), FrameDuration::from_millis(100), None)
        .unwrap();
    enc.push_frame(frame3.as_view(), FrameDuration::from_millis(100), None)
        .unwrap();
    let output = enc.finish(None).unwrap();
    assert!(!output.is_empty());

    // Decode lazily through AnimationFrameDecoder.
    let dec_config = WebpDecoderConfig::new();
    let mut dec = dec_config
        .job()
        .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
        .unwrap();

    assert_eq!(dec.frame_count(), Some(3));

    // Each render_next_frame decodes one frame lazily.
    let f1 = dec.render_next_frame(None).unwrap().expect("frame 1");
    assert_eq!(f1.frame_index(), 0);
    assert_eq!(f1.duration(), FrameDuration::from_millis(100));

    let f2 = dec.render_next_frame_owned(None).unwrap().expect("frame 2");
    assert_eq!(f2.frame_index(), 1);

    let f3 = dec.render_next_frame(None).unwrap().expect("frame 3");
    assert_eq!(f3.frame_index(), 2);

    // No more frames.
    assert!(dec.render_next_frame(None).unwrap().is_none());
}

#[test]
fn animation_lazy_decode_with_start_frame() {
    use zencodec::animation::FrameDuration;
    use zencodec::decode::AnimationFrameDecoder;
    use zencodec::encode::AnimationFrameEncoder;

    // Encode 4 frames.
    let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
    let mut enc = enc_config.job().animation_frame_encoder().unwrap();
    for _ in 0..4 {
        let frame = make_rgba8_pixels(8, 8);
        enc.push_frame(frame.as_view(), FrameDuration::from_millis(50), None)
            .unwrap();
    }
    let output = enc.finish(None).unwrap();

    // Decode starting from frame 2.
    let dec_config = WebpDecoderConfig::new();
    let mut dec = dec_config
        .job()
        .with_start_frame_index(2)
        .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
        .unwrap();

    // First yielded frame should be index 2.
    let f = dec.render_next_frame(None).unwrap().expect("frame 2");
    assert_eq!(f.frame_index(), 2);

    let f = dec.render_next_frame(None).unwrap().expect("frame 3");
    assert_eq!(f.frame_index(), 3);

    assert!(dec.render_next_frame(None).unwrap().is_none());
}

#[test]
fn streaming_encode_lossy_rgb8() {
    use zencodec::encode::{EncodeDeclaration, RowEncoder};
    // Push rows in strips of 2, verify output decodes correctly.
    let buf = make_rgb8_pixels(64, 64);
    let config = WebpEncoderConfig::lossy().with_quality(90.0);
    let decl = EncodeDeclaration::new(64, 64, PixelFormat::RGB8_SRGB);
    let mut encoder = config
        .job()
        .with_canvas_size(64, 64)
        .row_encoder(&decl)
        .unwrap();
    assert_eq!(encoder.preferred_strip_height(), 2);

    // Push 32 strips of 2 rows each
    let raw = buf.as_view().to_contiguous_bytes().unwrap();
    let raw = raw.as_ref();
    let row_bytes = 64 * 3;
    for y in (0..64).step_by(2) {
        let strip = PixelView::new(
            &raw[y * row_bytes..(y + 2) * row_bytes],
            64,
            2,
            row_bytes,
            &zenpixels::formats::RGB8_SRGB,
        )
        .unwrap();
        encoder.push_rows(strip).unwrap();
    }

    let output = encoder.finish().unwrap();
    assert!(!output.is_empty());
    assert_eq!(output.format(), ImageFormat::WebP);

    // Verify decodable
    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn streaming_encode_lossy_rgb8_odd_height() {
    use zencodec::encode::{EncodeDeclaration, RowEncoder};
    // Image with odd height: tests the pending row chroma handling.
    let buf = make_rgb8_pixels(32, 33);
    let config = WebpEncoderConfig::lossy().with_quality(80.0);
    let decl = EncodeDeclaration::new(32, 33, PixelFormat::RGB8_SRGB);
    let mut encoder = config
        .job()
        .with_canvas_size(32, 33)
        .row_encoder(&decl)
        .unwrap();

    // Push one row at a time: 16 pairs + 1 leftover
    let raw = buf.as_view().to_contiguous_bytes().unwrap();
    let raw = raw.as_ref();
    let row_bytes = 32 * 3;
    for y in 0..33usize {
        let strip = PixelView::new(
            &raw[y * row_bytes..(y + 1) * row_bytes],
            32,
            1,
            row_bytes,
            &zenpixels::formats::RGB8_SRGB,
        )
        .unwrap();
        encoder.push_rows(strip).unwrap();
    }

    let output = encoder.finish().unwrap();
    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert_eq!(decoded.width(), 32);
    assert_eq!(decoded.height(), 33);
}

#[test]
fn streaming_encode_lossless_rgba8() {
    use zencodec::encode::{EncodeDeclaration, RowEncoder};
    // Lossless RGBA: uses the Raw accumulation path.
    let buf = make_rgba8_pixels(16, 16);
    let config = WebpEncoderConfig::lossless();
    let decl = EncodeDeclaration::new(16, 16, PixelFormat::RGBA8_SRGB);
    let mut encoder = config
        .job()
        .with_canvas_size(16, 16)
        .row_encoder(&decl)
        .unwrap();
    assert_eq!(encoder.preferred_strip_height(), 1);

    let raw = buf.as_view().to_contiguous_bytes().unwrap();
    let raw = raw.as_ref();
    let row_bytes = 16 * 4;
    for y in 0..16usize {
        let strip = PixelView::new(
            &raw[y * row_bytes..(y + 1) * row_bytes],
            16,
            1,
            row_bytes,
            &zenpixels::formats::RGBA8_SRGB,
        )
        .unwrap();
        encoder.push_rows(strip).unwrap();
    }

    let output = encoder.finish().unwrap();
    assert!(!output.is_empty());

    let dec = WebpDecoderConfig::new();
    let decoded = dec.decode(output.data()).unwrap();
    assert_eq!(decoded.width(), 16);
    assert_eq!(decoded.height(), 16);
}

#[test]
fn streaming_encode_matches_oneshot() {
    use zencodec::encode::{EncodeDeclaration, RowEncoder};
    // Verify streaming produces output of similar size to one-shot.
    let buf = make_rgb8_pixels(64, 64);
    let config = WebpEncoderConfig::lossy().with_quality(75.0);

    // One-shot
    let oneshot_output = config
        .clone()
        .job()
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    // Streaming (full image in one push)
    let decl = EncodeDeclaration::new(64, 64, PixelFormat::RGB8_SRGB);
    let mut encoder = config
        .job()
        .with_canvas_size(64, 64)
        .row_encoder(&decl)
        .unwrap();
    encoder.push_rows(buf.as_view()).unwrap();
    let stream_output = encoder.finish().unwrap();

    // Streaming via YUV path may differ slightly from one-shot RGB path
    // due to different conversion rounding, but sizes should be similar.
    let oneshot_len = oneshot_output.data().len();
    let stream_len = stream_output.data().len();
    let ratio = stream_len as f64 / oneshot_len as f64;
    assert!(
        (0.8..1.25).contains(&ratio),
        "streaming output size {stream_len} too different from one-shot {oneshot_len} (ratio {ratio:.3})"
    );
}

#[test]
fn streaming_encode_capabilities() {
    let caps = WebpEncoderConfig::capabilities();
    assert!(caps.push_rows());
}

#[test]
fn last_frame_duration_preserved() {
    use zencodec::animation::FrameDuration;
    use zencodec::decode::AnimationFrameDecoder;
    use zencodec::encode::AnimationFrameEncoder;

    // Encode 3 frames with distinct durations: 200, 50, 300.
    let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
    let mut enc = enc_config.job().animation_frame_encoder().unwrap();
    let frame = make_rgba8_pixels(16, 16);
    enc.push_frame(frame.as_view(), FrameDuration::from_millis(200), None)
        .unwrap();
    enc.push_frame(frame.as_view(), FrameDuration::from_millis(50), None)
        .unwrap();
    enc.push_frame(frame.as_view(), FrameDuration::from_millis(300), None)
        .unwrap();
    let output = enc.finish(None).unwrap();

    // Decode and verify each frame's duration.
    let dec_config = WebpDecoderConfig::new();
    let mut dec = dec_config
        .job()
        .animation_frame_decoder(Cow::Owned(output.data().to_vec()), &[])
        .unwrap();

    let f1 = dec.render_next_frame(None).unwrap().expect("frame 1");
    assert_eq!(
        f1.duration(),
        zencodec::animation::FrameDuration::from_millis(200),
        "first frame duration should be 200ms"
    );

    let f2 = dec.render_next_frame(None).unwrap().expect("frame 2");
    assert_eq!(
        f2.duration(),
        zencodec::animation::FrameDuration::from_millis(50),
        "second frame duration should be 50ms"
    );

    let f3 = dec.render_next_frame(None).unwrap().expect("frame 3");
    assert_eq!(
        f3.duration(),
        zencodec::animation::FrameDuration::from_millis(300),
        "last frame duration should be 300ms, not hardcoded 100ms"
    );

    assert!(dec.render_next_frame(None).unwrap().is_none());
}

#[test]
fn decode_capabilities_enforces_max_input_bytes() {
    let caps = WebpDecoderConfig::capabilities();
    assert!(
        caps.enforces_max_input_bytes(),
        "decode capabilities should report enforces_max_input_bytes since effective_input_size_limit is checked"
    );
}

#[test]
fn streaming_decode_basic() {
    use zencodec::decode::StreamingDecode;

    // Encode a small test image
    let buf = make_rgb8_pixels(64, 64);
    let enc = WebpEncoderConfig::lossy().with_quality(90.0);
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

    // Stream decode
    let dec = WebpDecoderConfig::new();
    let mut stream = dec
        .job()
        .streaming_decoder(Cow::Borrowed(output.data()), &[])
        .unwrap();

    let info = stream.info();
    assert_eq!(info.width, 64);
    assert_eq!(info.height, 64);

    let mut total_rows = 0u32;
    let mut last_y = 0u32;
    while let Some((y, strip)) = stream.next_batch().unwrap() {
        assert!(strip.height() > 0, "strip should have rows");
        assert_eq!(strip.width(), 64);
        if total_rows > 0 {
            assert!(
                y > last_y,
                "y offsets should increase: got {y} after {last_y}"
            );
        }
        last_y = y;
        total_rows += strip.height();
    }
    assert_eq!(total_rows, 64, "should have decoded all 64 rows");

    // Should return None when done
    assert!(stream.next_batch().unwrap().is_none());
}

#[test]
fn streaming_decode_matches_oneshot() {
    use zencodec::decode::{Decode, StreamingDecode};

    // Encode a test image
    let buf = make_rgb8_pixels(48, 48);
    let enc = WebpEncoderConfig::lossy().with_quality(75.0);
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();
    let data = output.data();

    // One-shot decode (reference)
    let dec = WebpDecoderConfig::new();
    let oneshot = dec
        .clone()
        .job()
        .decoder(Cow::Borrowed(data), &[])
        .unwrap()
        .decode()
        .unwrap();
    let oneshot_buf = oneshot.into_buffer();
    let oneshot_rows = oneshot_buf.height();
    let oneshot_width = oneshot_buf.width();
    let bpp = oneshot_buf.format().layout().bytes_per_pixel();

    // Streaming decode — request the same format as oneshot
    let mut stream = dec
        .job()
        .streaming_decoder(Cow::Borrowed(data), &[])
        .unwrap();

    let mut assembled = alloc::vec![0u8; oneshot_width as usize * oneshot_rows as usize * bpp];
    while let Some((y, strip)) = stream.next_batch().unwrap() {
        let y = y as usize;
        let row_bytes = oneshot_width as usize * bpp;
        for row in 0..strip.height() as usize {
            let src = strip.row(row as u32);
            let dst_start = (y + row) * row_bytes;
            assembled[dst_start..dst_start + row_bytes].copy_from_slice(src);
        }
    }

    // Compare pixel-by-pixel
    let reference = oneshot_buf.into_vec::<u8>().unwrap();
    assert_eq!(
        assembled.len(),
        reference.len(),
        "buffer sizes should match"
    );
    assert_eq!(
        assembled, reference,
        "streaming and oneshot should produce identical pixels"
    );
}

#[test]
fn streaming_decode_large_image() {
    use zencodec::decode::StreamingDecode;

    // Encode a larger image to exercise multiple MB rows
    let buf = make_rgb8_pixels(128, 96);
    let enc = WebpEncoderConfig::lossy().with_quality(80.0);
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

    let dec = WebpDecoderConfig::new();
    let mut stream = dec
        .job()
        .streaming_decoder(Cow::Borrowed(output.data()), &[])
        .unwrap();

    let mut total_rows = 0u32;
    let mut batch_count = 0u32;
    while let Some((_y, strip)) = stream.next_batch().unwrap() {
        total_rows += strip.height();
        batch_count += 1;
    }
    assert_eq!(total_rows, 96);
    // 96 / 16 = 6 MB rows, but delayed output means different batch count
    assert!(batch_count >= 1, "should have at least one batch");
}

#[test]
fn streaming_decode_lossless_matches_pixels() {
    // Encode a lossless image
    let buf = make_rgba8_pixels(8, 8);
    let enc = WebpEncoderConfig::lossless();
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

    let dec = WebpDecoderConfig::new();
    use zencodec::decode::StreamingDecode;

    let mut stream = dec
        .job()
        .streaming_decoder(Cow::Borrowed(output.data()), &[PixelFormat::RGBA8_SRGB])
        .unwrap();
    let (y, pixels) = stream.next_batch().unwrap().unwrap();
    assert_eq!(y, 0);
    assert_eq!(pixels.height(), 8);
    assert_eq!(pixels.format(), &PixelFormat::RGBA8_SRGB);
    for row in 0..8 {
        assert_eq!(pixels.row(row), buf.as_view().row(row));
    }
    assert!(stream.next_batch().unwrap().is_none());
}

#[test]
fn streaming_decode_with_alpha() {
    use zencodec::decode::StreamingDecode;

    // Encode RGBA image
    let buf = make_rgba8_pixels(32, 32);
    let enc = WebpEncoderConfig::lossy().with_quality(90.0);
    let output = enc.job().encoder().unwrap().encode(buf.as_view()).unwrap();

    // Check if it has alpha
    let native_info = crate::ImageInfo::from_webp(output.data()).unwrap();

    if native_info.has_alpha {
        let dec = WebpDecoderConfig::new();
        let mut stream = dec
            .job()
            .streaming_decoder(Cow::Borrowed(output.data()), &[PixelFormat::RGBA8_SRGB])
            .unwrap();

        let info = stream.info();
        assert_eq!(info.width, 32);

        let mut total_rows = 0u32;
        while let Some((_y, strip)) = stream.next_batch().unwrap() {
            // RGBA: 4 bytes per pixel
            let expected_row_bytes = 32 * 4;
            assert_eq!(
                strip.row(0).len(),
                expected_row_bytes,
                "should be 4bpp RGBA"
            );
            total_rows += strip.height();
        }
        assert_eq!(total_rows, 32);
    }
}

// ── push_decoder tests ─────────────────────────────────────────────

/// A minimal sink that collects every strip into a single flat buffer,
/// then lets tests compare it byte-for-byte against a reference.
struct CollectSink {
    buf: alloc::vec::Vec<u8>,
    width: u32,
    height: u32,
    descriptor: Option<PixelFormat>,
    began: bool,
    finished: bool,
    strips_received: u32,
}

impl CollectSink {
    fn new() -> Self {
        Self {
            buf: alloc::vec::Vec::new(),
            width: 0,
            height: 0,
            descriptor: None,
            began: false,
            finished: false,
            strips_received: 0,
        }
    }
}

impl zencodec::decode::DecodeRowSink for CollectSink {
    fn begin(&mut self, width: u32, height: u32, descriptor: PixelFormat) -> Result<(), SinkError> {
        self.width = width;
        self.height = height;
        let bpp = descriptor.layout().bytes_per_pixel();
        self.descriptor = Some(descriptor);
        let total = (width as usize) * (height as usize) * bpp;
        self.buf.clear();
        self.buf.resize(total, 0);
        self.began = true;
        Ok(())
    }

    fn provide_next_buffer(
        &mut self,
        strip: zencodec::decode::RowStrip,
        descriptor: &PixelFormat,
    ) -> Result<zenpixels::PixelViewMut<'_>, SinkError> {
        assert!(self.began, "provide_next_buffer before begin");
        assert!(!self.finished, "provide_next_buffer after finish");
        assert_eq!(strip.width, self.width);
        assert_eq!(Some(descriptor), self.descriptor.as_ref());
        let bpp = descriptor.layout().bytes_per_pixel();
        let row_bytes = (strip.width as usize) * bpp;
        let start = (strip.y as usize) * row_bytes;
        let end = start + (strip.height as usize) * row_bytes;
        assert!(end <= self.buf.len(), "strip exceeds buffer");
        self.strips_received += 1;
        let slice = zenpixels::PixelViewMut::new(
            &mut self.buf[start..end],
            strip.width,
            strip.height,
            row_bytes,
            self.descriptor.as_ref().unwrap(),
        )
        .expect("valid slice");
        Ok(slice)
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finished = true;
        Ok(())
    }
}

fn push_decode(data: &[u8], preferred: &[PixelFormat]) -> (CollectSink, OutputInfo) {
    use zencodec::decode::DecodeJob;
    let mut sink = CollectSink::new();
    let dec = WebpDecoderConfig::new();
    let info = dec
        .job()
        .push_decoder(Cow::Borrowed(data), &mut sink, preferred)
        .expect("push_decoder");
    (sink, info)
}

fn full_decode(
    data: &[u8],
    preferred: &[PixelFormat],
) -> (alloc::vec::Vec<u8>, u32, u32, PixelFormat) {
    use zencodec::decode::DecodeJob;
    let dec = WebpDecoderConfig::new();
    let out = dec
        .job()
        .decoder(Cow::Borrowed(data), preferred)
        .unwrap()
        .decode()
        .unwrap();
    let buf = out.into_buffer();
    let width = buf.width();
    let height = buf.height();
    let desc = buf.format().clone();
    (buf.into_vec::<u8>().unwrap(), width, height, desc)
}

/// Decode `data` under the given [`AllocPreference`](zencodec::resources::AllocPreference)
/// (via the zencodec `ResourceLimits` boundary) and return the raw decoded bytes.
fn decode_with_alloc_pref(
    data: &[u8],
    pref: Option<zencodec::resources::AllocPreference>,
) -> alloc::vec::Vec<u8> {
    use zencodec::ResourceLimits;
    use zencodec::decode::DecodeJob;
    let job = WebpDecoderConfig::new().job();
    let job = match pref {
        Some(p) => job.with_limits(ResourceLimits::none().with_prefer_fallible_allocations(p)),
        None => job,
    };
    job.decoder(Cow::Borrowed(data), &[])
        .unwrap()
        .decode()
        .unwrap()
        .into_buffer()
        .into_vec::<u8>()
        .unwrap()
}

/// Decoding with `AllocPreference::Fallible` (the `try_reserve` path) and
/// `Infallible` (the `vec!` path) must each produce byte-identical pixels
/// to the default (`CodecDefault`) decode, for every decode path that has
/// an untrusted-sized allocation (lossy VP8, lossy+alpha VP8X, lossless
/// VP8L). The allocation policy must change *how* memory is obtained, never
/// *what* is decoded.
#[test]
fn fallible_alloc_decode_matches_default() {
    use zencodec::resources::AllocPreference;
    let assert_all_modes_agree = |data: &[u8], label: &str| {
        let default = decode_with_alloc_pref(data, None);
        let fallible = decode_with_alloc_pref(data, Some(AllocPreference::Fallible));
        let infallible = decode_with_alloc_pref(data, Some(AllocPreference::Infallible));
        assert!(!default.is_empty(), "{label}: decode produced no bytes");
        assert_eq!(
            default, fallible,
            "{label}: Fallible decode must be byte-identical to the default"
        );
        assert_eq!(
            default, infallible,
            "{label}: Infallible decode must be byte-identical to the default"
        );
    };

    // (1) Lossy VP8, no alpha → streaming cache + RGB output buffer.
    let rgb = make_rgb8_pixels(96, 64);
    let lossy = WebpEncoderConfig::lossy()
        .with_quality(85.0)
        .job()
        .encoder()
        .unwrap()
        .encode(rgb.as_view())
        .unwrap();
    assert_all_modes_agree(lossy.data(), "lossy-rgb");

    // (2) Lossy VP8 + ALPH → adds the alpha plane to the streaming path.
    let rgba = make_rgba8_pixels(48, 48);
    let lossy_alpha = WebpEncoderConfig::lossy()
        .with_quality(90.0)
        .job()
        .encoder()
        .unwrap()
        .encode(rgba.as_view())
        .unwrap();
    assert_all_modes_agree(lossy_alpha.data(), "lossy-rgba");

    // (3) Lossless VP8L → the ARGB plane + RGBA expansion buffers.
    let lossless = WebpEncoderConfig::lossless()
        .job()
        .encoder()
        .unwrap()
        .encode(rgba.as_view())
        .unwrap();
    assert_all_modes_agree(lossless.data(), "lossless-rgba");
}

/// `estimate_decode_resources` must report a non-trivial peak (output
/// buffer + VP8 working set), a SERIAL thread plan, and scale its peak with
/// image area.
#[test]
fn estimate_decode_resources_reports_peak_and_serial() {
    use zencodec::decode::DecoderConfig;
    use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};

    let cfg = WebpDecoderConfig::new();
    let compute = ComputeEnvironment::default();

    let small = ImageCharacteristics::new(256, 256, PixelFormat::RGBA8_SRGB);
    let large = ImageCharacteristics::new(2048, 2048, PixelFormat::RGBA8_SRGB);

    let es = cfg.estimate_decode_resources(&small, &compute);
    let el = cfg.estimate_decode_resources(&large, &compute);

    // Peak must at least cover the output buffer (256*256*4 = 262_144).
    assert!(
        es.peak_memory_bytes_est().unwrap() >= 256 * 256 * 4,
        "peak must cover the output buffer"
    );
    // Peak scales with area (64x the pixels → strictly larger peak).
    assert!(
        el.peak_memory_bytes_est().unwrap() > es.peak_memory_bytes_est().unwrap(),
        "peak must grow with image area"
    );
    // zenwebp decode is single-threaded.
    let threading = es.threading().expect("decode estimate declares threading");
    assert!(!threading.is_parallel());
    assert_eq!(threading.max_efficient_threads(), Some(1));
}

#[test]
fn estimate_encode_resources_includes_streaming_working_set_margin() {
    use zencodec::encode::EncoderConfig;
    use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};

    let compute = ComputeEnvironment::default();
    let image = ImageCharacteristics::new(200, 200, PixelFormat::RGBA8_SRGB);
    let input = image.uncompressed_frame_bytes();
    let margin = 2u64 << 20;

    for cfg in [WebpEncoderConfig::lossy(), WebpEncoderConfig::lossless()] {
        let est = cfg.estimate_encode_resources(&image, &compute);
        let raw = crate::heuristics::estimate_encode(200, 200, 4, cfg.inner());
        assert_eq!(
            est.peak_memory_bytes_est().unwrap(),
            raw.peak_memory_bytes.saturating_add(input)
        );
        assert_eq!(
            est.peak_memory_bytes_max().unwrap(),
            raw.peak_memory_bytes_max
                .saturating_add(input)
                .saturating_add(margin)
        );
        assert!(
            est.peak_memory_bytes_max().unwrap() >= est.peak_memory_bytes_est().unwrap() + margin
        );
    }
}

/// Exact byte-for-byte parity between `push_decoder` and the full-decode
/// path on a lossy-no-alpha VP8 stream (hits the native streaming path).
#[test]
fn push_decoder_parity_lossy_rgb() {
    let rgb = make_rgb8_pixels(128, 96);
    let enc = WebpEncoderConfig::lossy().with_quality(85.0);
    let output = enc.job().encoder().unwrap().encode(rgb.as_view()).unwrap();
    let data = output.data();

    let (sink, info) = push_decode(data, &[]);
    let (reference, rw, rh, rdesc) = full_decode(data, &[]);

    assert_eq!(sink.width, rw);
    assert_eq!(sink.height, rh);
    assert_eq!(sink.descriptor, Some(rdesc.clone()));
    assert_eq!(info.native_format, rdesc);
    assert!(sink.began && sink.finished);
    assert!(sink.strips_received >= 1);
    assert_eq!(sink.buf, reference, "streaming bytes must match oneshot");
}

/// Parity on a lossy VP8 + VP8X container with ALPH chunk. This uses
/// the same streaming path but `alpha_plane` is applied per-strip.
#[test]
fn push_decoder_parity_lossy_with_alpha() {
    let rgba = make_rgba8_pixels(48, 48);
    let enc = WebpEncoderConfig::lossy().with_quality(90.0);
    let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
    let data = output.data();

    // Only run the parity assertion if the encoder actually produced alpha.
    let native_info = crate::ImageInfo::from_webp(data).unwrap();
    if !native_info.has_alpha {
        return;
    }

    let (sink, _info) = push_decode(data, &[PixelFormat::RGBA8_SRGB]);
    let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::RGBA8_SRGB]);
    assert_eq!(rdesc, PixelFormat::RGBA8_SRGB);
    assert_eq!(sink.descriptor, Some(PixelFormat::RGBA8_SRGB));
    assert_eq!(sink.buf, reference, "alpha strip must match full decode");
}

/// Lossless VP8L is **not** eligible for the native streaming path —
/// push_decoder must fall back to the helper and still produce a
/// correct image that matches the full-decode output byte-for-byte.
#[test]
fn push_decoder_fallback_lossless() {
    let rgba = make_rgba8_pixels(32, 32);
    let enc = WebpEncoderConfig::lossless();
    let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
    let data = output.data();

    // Sanity: the container must actually be VP8L or VP8X+VP8L for the
    // fallback path to be exercised. If the encoder produced plain VP8
    // (unlikely for lossless), this test degenerates into a lossy parity
    // check, which is still valid.
    let (sink, _info) = push_decode(data, &[]);
    let (reference, _, _, _) = full_decode(data, &[]);
    assert_eq!(sink.buf, reference, "lossless fallback must be exact");
}

/// `Cow::Owned` must work as well as `Cow::Borrowed` (the function
/// body owns `data` throughout, so both lifetimes are equivalent).
#[test]
fn push_decoder_cow_owned_works() {
    use zencodec::decode::DecodeJob;
    let rgb = make_rgb8_pixels(32, 32);
    let enc = WebpEncoderConfig::lossy().with_quality(80.0);
    let output = enc.job().encoder().unwrap().encode(rgb.as_view()).unwrap();

    let borrowed = {
        let mut sink = CollectSink::new();
        WebpDecoderConfig::new()
            .job()
            .push_decoder(Cow::Borrowed(output.data()), &mut sink, &[])
            .unwrap();
        sink.buf
    };
    let owned_bytes = output.data().to_vec();
    let owned = {
        let mut sink = CollectSink::new();
        WebpDecoderConfig::new()
            .job()
            .push_decoder(Cow::Owned(owned_bytes), &mut sink, &[])
            .unwrap();
        sink.buf
    };

    assert_eq!(owned, borrowed, "Cow::Owned must match Cow::Borrowed");
}

/// BGRA negotiation: when the sink asks for BGRA, the streaming path
/// must swizzle and deliver BGRA, and the result must still match the
/// full-decode BGRA output.
#[test]
fn push_decoder_bgra_negotiation() {
    let rgba = make_rgba8_pixels(16, 16);
    let enc = WebpEncoderConfig::lossy().with_quality(90.0);
    let output = enc.job().encoder().unwrap().encode(rgba.as_view()).unwrap();
    let data = output.data();

    let native_info = crate::ImageInfo::from_webp(data).unwrap();
    if !native_info.has_alpha {
        return;
    }

    let (sink, _info) = push_decode(data, &[PixelFormat::BGRA8_SRGB]);
    assert_eq!(sink.descriptor, Some(PixelFormat::BGRA8_SRGB));
    let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::BGRA8_SRGB]);
    assert_eq!(rdesc, PixelFormat::BGRA8_SRGB);
    assert_eq!(sink.buf, reference);
}

/// Real corpus image: gallery1/1.webp is a plain lossy VP8 at 550x368.
/// This exercises a larger input than the synthetic gradients and
/// verifies parity on a real-world encoder's output.
#[test]
fn push_decoder_parity_corpus_gallery1() {
    let data = include_bytes!("../../tests/images/gallery1/1.webp");
    let (sink, info) = push_decode(data, &[]);
    let (reference, rw, rh, _) = full_decode(data, &[]);
    assert_eq!(sink.width, rw);
    assert_eq!(sink.height, rh);
    assert_eq!(info.native_format, sink.descriptor.unwrap());
    assert_eq!(sink.buf, reference, "gallery1/1.webp parity");
}

/// Real corpus image with alpha (VP8X + VP8 + ALPH).
#[test]
fn push_decoder_parity_corpus_alpha() {
    let data = include_bytes!("../../tests/images/gallery2/1_webp_a.webp");
    let native = crate::ImageInfo::from_webp(data).unwrap();
    if !native.has_alpha {
        // Corpus layout guarantees _a files have alpha; assert for safety.
        panic!("expected 1_webp_a.webp to have alpha");
    }
    let (sink, _info) = push_decode(data, &[PixelFormat::RGBA8_SRGB]);
    let (reference, _, _, rdesc) = full_decode(data, &[PixelFormat::RGBA8_SRGB]);
    assert_eq!(rdesc, PixelFormat::RGBA8_SRGB);
    assert_eq!(sink.descriptor, Some(PixelFormat::RGBA8_SRGB));
    assert_eq!(sink.buf, reference, "gallery2/1_webp_a.webp parity");
}

/// Real corpus lossless image — must go through the fallback path.
#[test]
fn push_decoder_parity_corpus_lossless() {
    let data = include_bytes!("../../tests/images/gallery2/1_webp_ll.webp");
    let (sink, _info) = push_decode(data, &[]);
    let (reference, _, _, _) = full_decode(data, &[]);
    assert_eq!(sink.buf, reference, "lossless fallback parity");
}

// ── Color-emit: CICP-only source synthesizes an ICC (the key 0.1.21 fix) ──

use zencodec::Metadata;
use zenpixels::Cicp;

#[test]
fn gray_cicp_resolves_an_rgb_profile_for_webp_output() {
    let spec = PixelFormat::GRAY8_SRGB;
    for layout in [PixelLayout::L8, PixelLayout::La8] {
        let profile = resolve_webp_icc(
            &spec,
            None,
            Some(Cicp::DISPLAY_P3),
            zencodec::ColorEmitPolicy::Balanced,
            layout.has_alpha(),
        )
        .unwrap()
        .expect("gray input expands to RGB and needs its color profile");
        assert_eq!(&profile[16..20], b"RGB ", "{layout:?} output profile class");
    }
}

#[test]
fn gray_cicp_keeps_pixels_and_rgb_icc_through_encode() {
    for alpha in [false, true] {
        let descriptor = if alpha {
            PixelFormat::GRAYA8_SRGB
        } else {
            PixelFormat::GRAY8_SRGB
        };
        let mut buffer = PixelBuf::new(2, 2, descriptor).unwrap();
        let gray = [20_u8, 60, 90, 180];
        let opacity = [255_u8, 128, 200, 17];
        let mut expected = Vec::new();
        for y in 0..2_u32 {
            let mut slice = buffer.as_view_mut();
            let row = slice.row_mut(y);
            for x in 0..2_usize {
                let i = y as usize * 2 + x;
                row[x * if alpha { 2 } else { 1 }] = gray[i];
                expected.extend_from_slice(&[gray[i]; 3]);
                if alpha {
                    row[x * 2 + 1] = opacity[i];
                    expected.push(opacity[i]);
                }
            }
        }
        let output = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(Metadata::none().with_cicp(Cicp::DISPLAY_P3))
            .encoder()
            .unwrap()
            .encode(buffer.as_view())
            .unwrap();
        let info = crate::ImageInfo::from_webp(output.data()).unwrap();
        let profile = info
            .icc_profile
            .expect("expanded gray output needs its RGB profile");
        assert_eq!(&profile[16..20], b"RGB ");
        // The Rust decoder runs on every target, including WASM.
        let (decoded, width, height, _) = full_decode(output.data(), &[]);
        assert_eq!((width, height), (2, 2));
        assert_eq!(decoded, expected, "alpha={alpha}");
        // The C oracle dependency is available only on native targets.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let independent = webp::Decoder::new(output.data())
                .decode()
                .expect("independent libwebp decode");
            assert_eq!(&*independent, expected.as_slice(), "alpha={alpha}");
        }
    }
}

/// A CICP-only sRGB source must NOT embed an ICC: sRGB is the universally
/// assumed default and the bundled table has no sRGB profile, so synthesizing
/// one would be redundant bytes. (Guards against over-eager synthesis.)
#[test]
fn cicp_only_srgb_source_embeds_no_icc() {
    let buf = make_rgb8_pixels(32, 32);
    let meta = Metadata::none().with_cicp(Cicp::SRGB);
    let out = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(meta)
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    let info = crate::ImageInfo::from_webp(out.data()).unwrap();
    assert!(
        info.icc_profile.is_none(),
        "sRGB is the assumed default — no ICC should be synthesized or embedded"
    );
}

/// An explicit source ICC is embedded verbatim (KeepSource disposition),
/// confirming the resolver doesn't disturb the existing ICC path.
#[test]
fn source_icc_is_kept_verbatim() {
    let buf = make_rgb8_pixels(32, 32);
    // Use the bundled Display P3 profile as a stand-in for a real source ICC.
    let src_icc: Arc<[u8]> = Arc::from(
        zenpixels_convert::icc_profiles::DISPLAY_P3_V4
            .to_vec()
            .into_boxed_slice(),
    );
    let meta = Metadata::none().with_icc(src_icc.clone());
    let out = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(meta)
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    let info = crate::ImageInfo::from_webp(out.data()).unwrap();
    assert_eq!(
        info.icc_profile.as_deref(),
        Some(src_icc.as_ref()),
        "an explicit source ICC must be embedded unchanged"
    );
}

/// Decode-side authority: a WebP carrying an ICCP chunk must report
/// `ColorAuthority::Icc` on its `source_color` (WebP's only color carrier).
#[test]
fn decode_sets_icc_color_authority() {
    let buf = make_rgb8_pixels(32, 32);
    let src_icc: Arc<[u8]> = Arc::from(
        zenpixels_convert::icc_profiles::DISPLAY_P3_V4
            .to_vec()
            .into_boxed_slice(),
    );
    let meta = Metadata::none().with_icc(src_icc);
    let out = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(meta)
        .encoder()
        .unwrap()
        .encode(buf.as_view())
        .unwrap();

    let native = crate::ImageInfo::from_webp(out.data()).unwrap();
    let info = to_image_info(&native, None);
    assert_eq!(
        info.source_color.color_authority,
        zencodec::color::ColorAuthority::Icc,
        "an ICCP profile must mark ICC as the authoritative color carrier"
    );
}

/// Animation path under every allocation policy (#63): the composited
/// frame buffer (canvas-sized, allocated in the constructor and re-created
/// by `try_resize_zeroed` after `render_next_frame_owned` takes it) must
/// yield byte-identical frames for `CodecDefault`, `Fallible` and
/// `Infallible`.
#[test]
fn fallible_alloc_animation_decode_matches_default() {
    use zencodec::ResourceLimits;
    use zencodec::animation::FrameDuration;
    use zencodec::decode::AnimationFrameDecoder;
    use zencodec::encode::AnimationFrameEncoder;
    use zencodec::resources::AllocPreference;

    let enc_config = WebpEncoderConfig::lossy().with_quality(90.0);
    let mut enc = enc_config.job().animation_frame_encoder().unwrap();
    for _ in 0..3 {
        enc.push_frame(
            make_rgba8_pixels(24, 20).as_view(),
            FrameDuration::from_millis(100),
            None,
        )
        .unwrap();
    }
    let data = enc.finish(None).unwrap().data().to_vec();

    let frames = |pref: Option<AllocPreference>| -> Vec<alloc::vec::Vec<u8>> {
        let job = WebpDecoderConfig::new().job();
        let job = match pref {
            Some(p) => job.with_limits(ResourceLimits::none().with_prefer_fallible_allocations(p)),
            None => job,
        };
        let mut dec = job
            .animation_frame_decoder(Cow::Owned(data.clone()), &[])
            .unwrap();
        let mut out = Vec::new();
        // The owned path takes `frame_buf`, so every frame after the
        // first goes through the fallible re-allocation branch.
        while let Some(f) = dec.render_next_frame_owned(None).unwrap() {
            out.push(f.into_buffer().into_vec::<u8>().unwrap());
        }
        out
    };
    let default = frames(None);
    assert_eq!(default.len(), 3);
    assert!(default.iter().all(|f| !f.is_empty()));
    assert_eq!(default, frames(Some(AllocPreference::Fallible)));
    assert_eq!(default, frames(Some(AllocPreference::Infallible)));
}

/// `ResourceLimits::prefer_fallible_allocations` must reach the ENCODER's
/// `EncoderParams::alloc_pref` through `WebpEncodeJob::build_inner_config`
/// (#63). Liveness: this fails (every arm reads `CodecDefault`) if the
/// lowering line in `build_inner_config` is removed.
#[test]
fn encode_job_lowers_alloc_preference_into_encoder_params() {
    use crate::decoder::alloc_util::AllocPreference as Internal;
    use zencodec::encode::{EncodeJob, EncoderConfig as _};
    use zencodec::resources::AllocPreference;
    for (pref, expect) in [
        (AllocPreference::Fallible, Internal::Fallible),
        (AllocPreference::Infallible, Internal::Infallible),
        (AllocPreference::CodecDefault, Internal::CodecDefault),
    ] {
        for cfg in [WebpEncoderConfig::lossy(), WebpEncoderConfig::lossless()] {
            let job = cfg
                .job()
                .with_limits(ResourceLimits::none().with_prefer_fallible_allocations(pref));
            let inner = job.build_inner_config();
            assert_eq!(inner.to_params().alloc_pref, expect, "{pref:?}");
        }
    }
    // Unset limits: the encoder's own default.
    let job = WebpEncoderConfig::lossless().job();
    assert_eq!(
        job.build_inner_config().to_params().alloc_pref,
        Internal::CodecDefault
    );
}

#[test]
fn exif_orientation_insertion_respects_reader_ifd_limit() {
    // Use 0x0300.. so synthetic tags don't collide with TIFF thumbnail pointer
    // tags 0x0201/0x0202 (which `zenmeta` strips when offset/length are zero).
    for count in [999u16, 1000] {
        let mut tiff = b"II*\0".to_vec();
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&count.to_le_bytes());
        for tag in 0x0300..0x0300 + count {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&3u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&0u32.to_le_bytes());
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        let job = WebpEncoderConfig::lossless()
            .job()
            .with_unfiltered_metadata(
                Metadata::none()
                    .with_exif(tiff)
                    .with_orientation(Orientation::Rotate90),
            );

        if count == 999 {
            let exif = job.prepared_exif().unwrap().unwrap();
            assert_eq!(
                zencodec::helpers::parse_exif_orientation(&exif),
                Some(Orientation::Rotate90),
            );
        } else {
            let error = job.prepared_exif().unwrap_err();
            assert_eq!(
                error.error().category(),
                zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
                    zencodec::errors::InvalidKind::Parameters
                )),
            );
        }
    }
}

/// Verify `WebpEncodeJob::prepared_exif` synthesizes, patches in place,
/// inserts into existing orientation-free TIFFs (preserving existing tags),
/// and rejects malformed EXIF blobs.
#[test]
fn prepared_exif_reconciles_orientation_across_all_shapes() {
    use zencodec::exif::ClassicTiff;
    use zencodec::helpers::parse_exif_orientation;

    // 1. No source EXIF + non-identity orientation -> minimal 26-byte TIFF.
    let job = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(Metadata::none().with_orientation(Orientation::Rotate90));
    let synth = job.prepared_exif().unwrap().expect("synthesized EXIF");
    assert_eq!(synth.len(), 26);
    assert_eq!(parse_exif_orientation(&synth), Some(Orientation::Rotate90));

    // 2. Existing EXIF with a different orientation -> patched in place (same len).
    let job = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(
            Metadata::none()
                .with_exif(synth.clone())
                .with_orientation(Orientation::Rotate270),
        );
    let patched = job.prepared_exif().unwrap().expect("patched EXIF");
    assert_eq!(patched.len(), synth.len());
    assert_eq!(
        parse_exif_orientation(&patched),
        Some(Orientation::Rotate270)
    );

    // 3. Existing valid TIFF without tag 0x0112 (e.g. Make tag 0x010F only) ->
    //    orientation inserted while preserving existing entry value.
    let mut no_orient = b"II".to_vec();
    no_orient.extend_from_slice(&42u16.to_le_bytes());
    no_orient.extend_from_slice(&8u32.to_le_bytes());
    no_orient.extend_from_slice(&1u16.to_le_bytes());
    no_orient.extend_from_slice(&0x010Fu16.to_le_bytes()); // Make
    no_orient.extend_from_slice(&2u16.to_le_bytes()); // ASCII
    no_orient.extend_from_slice(&4u32.to_le_bytes());
    no_orient.extend_from_slice(b"Cam\0");
    no_orient.extend_from_slice(&0u32.to_le_bytes());
    let job = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(
            Metadata::none()
                .with_exif(no_orient)
                .with_orientation(Orientation::FlipH),
        );
    let upserted = job.prepared_exif().unwrap().expect("upserted EXIF");
    assert_eq!(parse_exif_orientation(&upserted), Some(Orientation::FlipH));
    let tiff = ClassicTiff::parse(&upserted).expect("valid classic TIFF");
    let make = tiff
        .find_entry(tiff.ifd0_offset, 0x010F)
        .expect("Make tag preserved");
    assert_eq!(make.value, b"Cam\0");

    // 4. Malformed EXIF + non-identity orientation -> Parameter error.
    let job = WebpEncoderConfig::lossless()
        .job()
        .with_unfiltered_metadata(
            Metadata::none()
                .with_exif(b"not a tiff".as_slice())
                .with_orientation(Orientation::Rotate180),
        );
    let err = job.prepared_exif().unwrap_err();
    assert_eq!(
        err.error().category(),
        zencodec::ErrorCategory::Request(zencodec::errors::RequestError::Invalid(
            zencodec::errors::InvalidKind::Parameters
        ))
    );
    assert!(
        err.contexts()
            .any(|context| context.as_text() == Some("reconcile WebP EXIF orientation")),
        "{}",
        err.full_trace()
    );
    assert!(
        err.contexts()
            .any(|context| context.downcast_ref::<u8>() == Some(&Orientation::Rotate180.to_exif())),
        "{}",
        err.full_trace()
    );
}

#[cfg(test)]
mod webp_negotiate_tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn negotiate_rgb8_expands_to_rgba8_and_bgra8_and_swizzles_display_p3() {
        let rgb = PixelBuf::from_bytes(vec![10, 20, 30], 1, 1, PixelFormat::RGB8_SRGB).unwrap();
        let rgba = negotiate_format(rgb, &[PixelFormat::RGBA8_SRGB]).unwrap();
        assert_eq!(rgba.format().layout(), SampleLayout::RGBA8);
        assert_eq!(rgba.format().color().alpha(), AlphaMode::Opaque);
        assert_eq!(rgba.row(0), &[10, 20, 30, 255]);

        let p3_rgba =
            PixelBuf::from_bytes(vec![10, 20, 30, 128], 1, 1, PixelFormat::RGBA8_DISPLAY_P3)
                .unwrap();
        let p3_bgra = negotiate_format(p3_rgba, &[PixelFormat::BGRA8_SRGB]).unwrap();
        assert_eq!(p3_bgra.format().layout(), SampleLayout::BGRA8);
        assert_eq!(
            p3_bgra.format().color(),
            PixelFormat::RGBA8_DISPLAY_P3.color()
        );
        assert_eq!(p3_bgra.row(0), &[30, 20, 10, 128]);
    }

    #[test]
    fn banded_encode_rgb8_rgba8_bgra8_matches_single_slab_bit_for_bit() {
        use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
        let (w, h) = (32u32, 24u32);
        for (name, fmt) in [
            ("rgb8", PixelFormat::RGB8_SRGB),
            ("rgba8", PixelFormat::RGBA8_SRGB),
            ("bgra8", PixelFormat::BGRA8_SRGB),
        ] {
            let bpp = fmt.bytes_per_pixel();
            let row_bytes = (w as usize) * bpp;
            let mut slab = PixelBuf::new(w, h, fmt.clone()).unwrap();
            let mut banded =
                PixelBuf::new_banded(w, h, fmt, zenpixels::BandSizing::RowsPerBand(7)).unwrap();
            assert!(
                banded.as_strided().is_none(),
                "{name}: expected multi-band buf"
            );
            for y in 0..h {
                let mut row = alloc::vec![0u8; row_bytes];
                for x in 0..(w as usize) {
                    let base = x * bpp;
                    row[base] = ((x * 7 + y as usize * 13) & 0xff) as u8;
                    row[base + 1] = ((x * 11 + y as usize * 5) & 0xff) as u8;
                    row[base + 2] = ((x * 3 + y as usize * 17) & 0xff) as u8;
                    if bpp == 4 {
                        row[base + 3] = if (x + y as usize) % 3 == 0 { 255 } else { 180 };
                    }
                }
                slab.as_view_mut().row_mut(y).copy_from_slice(&row);
                banded.as_view_mut().row_mut(y).copy_from_slice(&row);
            }
            let cfg = WebpEncoderConfig::lossy().with_quality(82.0);
            let out_slab = cfg
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(slab.as_view())
                .unwrap();
            let out_banded = cfg
                .job()
                .encoder()
                .unwrap()
                .encode(banded.as_view())
                .unwrap();
            assert_eq!(
                out_slab.data(),
                out_banded.data(),
                "{name}: banded WebP output must be bit-identical to single-slab"
            );
        }
    }
}

fn assert_linked_webp_trace<E: core::fmt::Debug + core::fmt::Display>(error: &whereat::At<E>) {
    assert!(error.frame_count() >= 2, "{}", error.full_trace());
    assert_eq!(error.crate_info().unwrap().name(), "zenwebp");
    let linked = alloc::format!("{}", error.display_with_meta());
    assert!(linked.contains("github.com/imazen/zenwebp/"), "{linked}");
}

#[test]
fn whereat_trace_survives_native_and_adapter_decode() {
    use zencodec::decode::{Decode, DecodeJob};

    // The RIFF signature is present but the chunk length word is missing.
    let data = b"RIFF";
    let native = crate::DecodeRequest::new(&crate::DecodeConfig::default(), data)
        .decode_rgb()
        .unwrap_err();
    assert_linked_webp_trace(&native);

    let adapter = WebpDecoderConfig::new()
        .job()
        .decoder(Cow::Borrowed(data), &[])
        .unwrap()
        .decode()
        .expect_err("truncated RIFF header must fail");
    assert_linked_webp_trace(&adapter);
    assert_eq!(adapter.error().codec(), Some("zenwebp"));
    for name in ["read RIFF header", "read WebP container"] {
        let trace = alloc::format!("{}", adapter.full_trace());
        assert!(trace.contains(name), "{trace}");
    }
}

#[test]
fn whereat_trace_survives_native_and_adapter_encode() {
    let width = 16384;
    let pixels = vec![0; width as usize * 3];
    let native = crate::EncodeRequest::lossy(
        &crate::LossyConfig::new(),
        &pixels,
        PixelLayout::Rgb8,
        width,
        1,
    )
    .encode()
    .unwrap_err();
    assert_linked_webp_trace(&native);

    let format = PixelFormat::RGB8_SRGB;
    let view = PixelView::new(&pixels, width, 1, pixels.len(), &format).unwrap();
    let adapter = WebpEncoderConfig::lossy()
        .job()
        .encoder()
        .unwrap()
        .encode(view)
        .unwrap_err();
    assert_linked_webp_trace(&adapter);
    assert_eq!(adapter.error().codec(), Some("zenwebp"));
}

#[test]
fn whereat_trace_survives_dependency_error_mapping() {
    use super::color::{decode_buffer_error, decode_color_error, encode_buffer_error};
    use super::orientation::decode_orientation_error;
    use zenpixels::{ColorSpace, SampleLayout};

    fn assert_dependency_boundary<E: core::fmt::Debug + core::fmt::Display>(
        mapped: whereat::At<E>,
        frames: usize,
        dependency: &str,
    ) {
        assert_eq!(mapped.frame_count(), frames + 1);
        assert_eq!(mapped.crate_info().unwrap().name(), dependency);
        let trace = alloc::format!("{}", mapped.full_trace());
        assert!(trace.contains("[crate: zenwebp]"), "{trace}");
        let linked = alloc::format!("{}", mapped.display_with_meta());
        assert!(linked.contains("github.com/imazen/zenpixels/"), "{linked}");
        assert!(linked.contains("github.com/imazen/zenwebp/"), "{linked}");
    }

    let buffer_error = || {
        PixelBuf::from_bytes(vec![], 2, 2, PixelFormat::RGB8_SRGB)
            .unwrap_err()
            .at()
    };
    let incoming = buffer_error();
    let frames = incoming.frame_count();
    assert_dependency_boundary(encode_buffer_error(incoming), frames, "zenpixels");
    assert_dependency_boundary(decode_buffer_error(buffer_error()), frames, "zenpixels");

    let incoming = PixelFormat::new(SampleLayout::RGB8, ColorSpace::GRAY_SRGB)
        .unwrap_err()
        .at();
    let frames = incoming.frame_count();
    assert_dependency_boundary(decode_color_error(incoming), frames, "zenpixels");

    let src = make_rgb8_pixels(3, 2);
    let mut dst = make_rgb8_pixels(3, 2);
    let incoming = zenpixels_convert::orient::apply_orientation_into(
        &src.as_view(),
        Orientation::Rotate90,
        &mut dst.as_view_mut(),
    )
    .unwrap_err()
    .at();
    let frames = incoming.frame_count();
    assert_dependency_boundary(
        decode_orientation_error(incoming),
        frames,
        "zenpixels-convert",
    );
}

#[test]
fn whereat_trace_from_native_errors_has_crate_info_at_caller() {
    use whereat::At;
    use zencodec::CodecError;

    let encode_line = line!() + 1;
    let encode = <At<CodecError>>::from(crate::EncodeError::InvalidDimensions);
    let decode_line = line!() + 1;
    let decode = <At<CodecError>>::from(crate::DecodeError::BitStreamError);
    for (error, line) in [(encode, encode_line), (decode, decode_line)] {
        assert_eq!(error.crate_info().unwrap().name(), "zenwebp");
        let location = error.frames().next().unwrap().location().unwrap();
        assert_eq!(location.file(), file!(), "{location}");
        assert_eq!(location.line(), line);
    }
}
