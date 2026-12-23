//! Integration tests for `zenwebp`'s `zenpixels 0.6`-native packed decode & encode API:
//! - `DecodeRequest::decode() -> DecodeResult<zenpixels::PixelBuf>`
//! - `oneshot::decode() -> DecodeResult<zenpixels::PixelBuf>`
//! - `EncodeRequest::{lossy_view, lossless_view, new_view}(..., zenpixels::PixelView<'_>)`

use zenpixels::{
    AlphaMode, ColorSpace, PixelBuf, PixelFormat, PixelView, Primaries, SampleLayout, Transfer,
};
use zenwebp::{
    DecodeConfig, DecodeRequest, EncodeRequest, EncoderConfig, LosslessConfig, LossyConfig,
    PixelLayout,
};

fn pattern_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 7 + y * 3) & 0xFF) as u8);
            out.push((((x * 5) ^ (y * 11)) & 0xFF) as u8);
            out.push(((y * 13 + 40) & 0xFF) as u8);
        }
    }
    out
}

fn pattern_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 7 + y * 3) & 0xFF) as u8);
            out.push((((x * 5) ^ (y * 11)) & 0xFF) as u8);
            out.push(((y * 13 + 40) & 0xFF) as u8);
            out.push(if (x + y) % 5 == 0 { 128 } else { 255 });
        }
    }
    out
}

#[test]
fn oneshot_and_request_decode_return_native_pixel_buf() {
    let (w, h) = (32, 24);
    let rgb = pattern_rgb(w, h);
    let rgba = pattern_rgba(w, h);

    // Opaque lossless -> RGB8_SRGB
    let webp_rgb = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let decoded_rgb = zenwebp::oneshot::decode(&webp_rgb).unwrap();
    assert_eq!((decoded_rgb.width(), decoded_rgb.height()), (w, h));
    assert_eq!(decoded_rgb.format(), &PixelFormat::RGB8_SRGB);
    assert_eq!(decoded_rgb.as_contiguous_bytes().unwrap(), rgb.as_slice());

    // Alpha lossless -> RGBA8_SRGB
    let webp_rgba =
        EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, w, h)
            .encode()
            .unwrap();
    let decoded_rgba = DecodeRequest::new(&DecodeConfig::default(), &webp_rgba)
        .decode()
        .unwrap();
    assert_eq!((decoded_rgba.width(), decoded_rgba.height()), (w, h));
    assert_eq!(decoded_rgba.format(), &PixelFormat::RGBA8_SRGB);
    assert_eq!(decoded_rgba.as_contiguous_bytes().unwrap(), rgba.as_slice());
}

#[test]
fn encode_view_strided_matches_packed_byte_for_byte() {
    let (w, h) = (37, 29);
    let rgb = pattern_rgb(w, h);
    let stride = (w as usize) * 3 + 11; // padded non-multiple-of-3 byte stride
    let mut padded = vec![0xEEu8; stride * (h as usize)];
    for y in 0..h as usize {
        padded[y * stride..y * stride + (w as usize) * 3]
            .copy_from_slice(&rgb[y * (w as usize) * 3..(y + 1) * (w as usize) * 3]);
    }
    let view = PixelView::new(&padded, w, h, stride, PixelFormat::RGB8_SRGB).unwrap();

    // Lossy
    let lossy_cfg = LossyConfig::new().with_quality(80.0).with_method(4);
    let from_packed = EncodeRequest::lossy(&lossy_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let from_view = EncodeRequest::lossy_view(&lossy_cfg, view.clone())
        .encode()
        .unwrap();
    assert_eq!(from_view, from_packed);

    // Lossless
    let lossless_cfg = LosslessConfig::new().with_method(4);
    let ll_packed = EncodeRequest::lossless(&lossless_cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let ll_view = EncodeRequest::lossless_view(&lossless_cfg, view.clone())
        .encode()
        .unwrap();
    assert_eq!(ll_view, ll_packed);

    // Enum config via new_view
    let enum_cfg = EncoderConfig::Lossless(lossless_cfg);
    let ll_enum = EncodeRequest::new_view(&enum_cfg, view).encode().unwrap();
    assert_eq!(ll_enum, ll_packed);

    // Independent libwebp decode verifies pixel-exact lossless output
    let (lib_px, lw, lh) = webpx::decode_rgb(&ll_view).unwrap();
    assert_eq!((lw, lh), (w, h));
    assert_eq!(lib_px, rgb);
}

#[test]
fn display_p3_view_synthesizes_icc_and_survives_pixel_buf_roundtrip() {
    let (w, h) = (24, 24);
    let rgb = pattern_rgb(w, h);
    let p3_format = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            zenpixels::SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let view = PixelView::from_bytes(&rgb, w, h, &p3_format).unwrap();

    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .encode()
        .unwrap();

    // ICC profile must be synthesized and embedded in the WebP container.
    let embedded_icc = zenwebp::metadata::icc_profile(&webp)
        .unwrap()
        .expect("Display P3 PixelView must embed synthesized ICC profile");
    assert!(!embedded_icc.is_empty());

    // Decoding back via oneshot::decode attaches that exact ICC to PixelBuf.
    let decoded = zenwebp::oneshot::decode(&webp).unwrap();
    assert_eq!(decoded.as_contiguous_bytes().unwrap(), rgb.as_slice());
    match decoded.format().color() {
        ColorSpace::Icc { profile, .. } => assert_eq!(profile.as_ref(), embedded_icc.as_slice()),
        other => panic!("expected ColorSpace::Icc after Display P3 roundtrip, got {other:?}"),
    }

    // Re-encoding the decoded PixelBuf preserves the exact ICC bytes without manual plumbing.
    let reencoded = EncodeRequest::lossless_view(&LosslessConfig::new(), decoded.as_view())
        .encode()
        .unwrap();
    let re_icc = zenwebp::metadata::icc_profile(&reencoded)
        .unwrap()
        .expect("re-encoded PixelBuf must keep ICC");
    assert_eq!(re_icc, embedded_icc);

    // Explicit .with_icc_profile override wins over the view's ColorSpace.
    let custom_icc = b"custom-test-icc-override";
    let overridden = EncodeRequest::lossless_view(&LosslessConfig::new(), decoded.as_view())
        .with_icc_profile(custom_icc)
        .encode()
        .unwrap();
    assert_eq!(
        zenwebp::metadata::icc_profile(&overridden)
            .unwrap()
            .as_deref(),
        Some(custom_icc.as_slice())
    );
}

#[test]
fn unsupported_sample_layout_rejected_without_silent_narrowing() {
    let (w, h) = (8, 8);
    let bytes16 = vec![0u8; (w * h * 6) as usize];
    let buf16 = PixelBuf::from_bytes(bytes16, w, h, PixelFormat::RGB16_SRGB).unwrap();
    let res = EncodeRequest::lossy_view(&LossyConfig::new(), buf16.as_view()).encode();
    assert!(
        res.is_err(),
        "RGB16 must be rejected with a typed error, never silently narrowed"
    );
}

#[test]
fn linear_f32_view_encodes_and_decodes_cleanly() {
    let (w, h) = (16, 16);
    let mut f32_bytes = Vec::with_capacity((w * h * 12) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32) / (w as f32);
            let g = (y as f32) / (h as f32);
            let b = 0.25f32;
            f32_bytes.extend_from_slice(&r.to_ne_bytes());
            f32_bytes.extend_from_slice(&g.to_ne_bytes());
            f32_bytes.extend_from_slice(&b.to_ne_bytes());
        }
    }
    let fmt = PixelFormat::RGBF32_LINEAR;
    let view = PixelView::from_bytes(&f32_bytes, w, h, &fmt).unwrap();
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .encode()
        .unwrap();
    let decoded = zenwebp::oneshot::decode(&webp).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (w, h));
    assert_eq!(decoded.format(), &PixelFormat::RGB8_SRGB);
}
