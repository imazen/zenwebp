//! Integration tests for `zenwebp`'s `zenpixels 0.6`-native packed decode & encode API:
//! - `DecodeRequest::decode() -> DecodeResult<zenpixels::PixelBuf>`
//! - `oneshot::decode() -> DecodeResult<zenpixels::PixelBuf>`
//! - `EncodeRequest::{lossy_view, lossless_view, new_view}(..., zenpixels::PixelView<'_>)`

use zencodec::errors::{CategorizedError, ErrorCategory, RequestError};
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

    // Single-pass targeting must use only visible samples when packing the source.
    let targeted = lossy_cfg.clone().with_target_zensim(80.0);
    let packed = EncodeRequest::lossy(&targeted, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let strided = EncodeRequest::lossy_view(&targeted, view.clone())
        .encode()
        .unwrap();
    assert_eq!(strided, packed);
    let (reference, sw, sh) = webpx::decode_rgb(&strided).unwrap();
    assert_eq!((sw, sh), (w, h));
    assert_eq!(zenwebp::oneshot::decode_rgb(&strided).unwrap().0, reference);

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
    assert!(matches!(
        res.unwrap_err().error(),
        zenwebp::EncodeError::UnsupportedOperation(zencodec::UnsupportedOperation::PixelFormat)
    ));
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
    let narrow = LosslessConfig::new().with_max_dimensions(w - 1, h);
    assert!(
        EncodeRequest::lossless_view(&narrow, view.clone())
            .encode()
            .is_err()
    );
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .encode()
        .unwrap();
    let decoded = zenwebp::oneshot::decode(&webp).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (w, h));
    assert_eq!(decoded.format(), &PixelFormat::RGB8_SRGB);
    // Linear samples 0, 0.25 and 0.5 map to sRGB codes 0, 137 and 188.
    let (lib, ..) = webpx::decode_rgb(&webp).unwrap();
    assert_eq!(decoded.as_contiguous_bytes().unwrap(), lib);
    let samples = lib.as_chunks::<3>().0;
    assert_eq!(samples[0], [0, 0, 137]);
    assert_eq!(samples[w as usize / 2], [188, 0, 137]);
    assert_eq!(samples[(w * h / 2) as usize], [0, 188, 137]);
}

#[test]
fn all_core_decoder_formats_preserve_icc_and_match_oneshot_flat_adapters() {
    let (w, h) = (16, 12);
    let rgba = pattern_rgba(w, h);
    let p3_format = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            zenpixels::SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let view = PixelView::from_bytes(&rgba, w, h, &p3_format).unwrap();
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .encode()
        .unwrap();
    let expected_icc = zenwebp::metadata::icc_profile(&webp)
        .unwrap()
        .expect("embedded Display P3 ICC");

    let cases = [
        (
            "rgba",
            zenwebp::decoder::decode_rgba(&webp).unwrap(),
            zenwebp::oneshot::decode_rgba(&webp).unwrap(),
            AlphaMode::Straight,
        ),
        (
            "rgb",
            zenwebp::decoder::decode_rgb(&webp).unwrap(),
            zenwebp::oneshot::decode_rgb(&webp).unwrap(),
            AlphaMode::None,
        ),
        (
            "bgra",
            zenwebp::decoder::decode_bgra(&webp).unwrap(),
            zenwebp::oneshot::decode_bgra(&webp).unwrap(),
            AlphaMode::Straight,
        ),
        (
            "bgr",
            zenwebp::decoder::decode_bgr(&webp).unwrap(),
            zenwebp::oneshot::decode_bgr(&webp).unwrap(),
            AlphaMode::None,
        ),
        (
            "rgba_premul",
            zenwebp::decoder::decode_rgba_premultiplied(&webp).unwrap(),
            zenwebp::oneshot::decode_rgba_premultiplied(&webp).unwrap(),
            AlphaMode::Premultiplied,
        ),
        (
            "bgra_premul",
            zenwebp::decoder::decode_bgra_premultiplied(&webp).unwrap(),
            zenwebp::oneshot::decode_bgra_premultiplied(&webp).unwrap(),
            AlphaMode::Premultiplied,
        ),
    ];

    for (name, buf, (flat, fw, fh), expected_alpha) in cases {
        assert_eq!((buf.width(), buf.height()), (w, h), "{name} dims");
        assert_eq!((fw, fh), (w, h), "{name} flat dims");
        assert_eq!(buf.format().color().alpha(), expected_alpha, "{name} alpha");
        match buf.format().color() {
            ColorSpace::Icc { profile, .. } => {
                assert_eq!(profile.as_ref(), expected_icc.as_slice(), "{name} ICC");
            }
            other => panic!("{name}: expected ColorSpace::Icc, got {other:?}"),
        }
        assert_eq!(
            buf.as_contiguous_bytes().unwrap(),
            flat.as_slice(),
            "{name} oneshot adapter must match core PixelBuf byte-for-byte"
        );
    }
}

#[test]
fn decode_into_pixel_view_mut_strided_premul_and_validation() {
    let (w, h) = (17, 13);
    let rgba = pattern_rgba(w, h);
    let p3_format = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            zenpixels::SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    )
    .unwrap();
    let view = PixelView::from_bytes(&rgba, w, h, &p3_format).unwrap();
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .encode()
        .unwrap();
    let expected_icc = zenwebp::metadata::icc_profile(&webp).unwrap().unwrap();
    let expected_premul = zenwebp::decoder::decode_rgba_premultiplied(&webp).unwrap();

    // Odd byte stride (non-pixel-aligned) + premultiplied alpha + sentinel preservation
    let row_bytes = (w as usize) * 4;
    let stride = row_bytes + 7;
    let mut dst_buf = vec![0xCCu8; stride * (h as usize)];
    let premul_fmt = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Premultiplied)
        .unwrap();
    let mut dst_view =
        zenpixels::PixelViewMut::new(&mut dst_buf, w, h, stride, &premul_fmt).unwrap();
    let got_fmt = zenwebp::decoder::decode_into(&webp, &mut dst_view).unwrap();
    assert_eq!(got_fmt.color().alpha(), AlphaMode::Premultiplied);
    match got_fmt.color() {
        ColorSpace::Icc { profile, .. } => assert_eq!(profile.as_ref(), expected_icc.as_slice()),
        other => panic!("expected ColorSpace::Icc from decode_into, got {other:?}"),
    }
    let exp_bytes = expected_premul.as_contiguous_bytes().unwrap();
    // Independent floor premultiplication, including pixels crossing band boundaries.
    let bgra: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, a]| {
            let mul = |c| (u16::from(c) * u16::from(a) / 255) as u8;
            [mul(b), mul(g), mul(r), a]
        })
        .collect();
    let fmt = PixelFormat::BGRA8_SRGB
        .with_alpha(AlphaMode::Premultiplied)
        .unwrap();
    let mut bands = PixelBuf::new_banded(w, h, fmt, zenpixels::BandSizing::RowsPerBand(5)).unwrap();
    let spec = zenwebp::decoder::decode_into(&webp, &mut bands.as_view_mut()).unwrap();
    assert_eq!(spec.layout(), SampleLayout::BGRA8);
    assert_eq!(spec.color().alpha(), AlphaMode::Premultiplied);
    assert!(bands.rows().eq(bgra.chunks_exact(row_bytes)));
    for y in 0..h as usize {
        assert_eq!(
            &dst_buf[y * stride..y * stride + row_bytes],
            &exp_bytes[y * row_bytes..(y + 1) * row_bytes],
            "row {y} pixels"
        );
        assert!(
            dst_buf[y * stride + row_bytes..(y + 1) * stride]
                .iter()
                .all(|&b| b == 0xCC),
            "row {y} padding must remain untouched"
        );
    }

    // Wrong dimensions (same byte count: w*h swapped? Use (w+1, h-1) or (1, w*h)) rejected
    let mut wrong_buf = vec![0xAAu8; (w * h * 4) as usize];
    let fmt_rgba = PixelFormat::RGBA8_SRGB;
    let mut wrong_view =
        zenpixels::PixelViewMut::from_bytes(&mut wrong_buf, 1, w * h, &fmt_rgba).unwrap();
    let err = zenwebp::decoder::decode_into(&webp, &mut wrong_view);
    assert!(
        err.is_err(),
        "dimension mismatch must be rejected before writing"
    );
    assert!(
        wrong_buf.iter().all(|&b| b == 0xAA),
        "destination must remain untouched on dimension mismatch"
    );

    // Unsupported layout (RGB16) rejected
    let mut buf16 = vec![0u8; (w * h * 6) as usize];
    let fmt16 = PixelFormat::RGB16_SRGB;
    let mut view16 = zenpixels::PixelViewMut::from_bytes(&mut buf16, w, h, &fmt16).unwrap();
    assert!(
        zenwebp::decoder::decode_into(&webp, &mut view16).is_err(),
        "RGB16 output view must be rejected"
    );

    // AlphaMode::Opaque destination rejected when image has alpha (buffer untouched)
    let mut opaque_buf = vec![0x55u8; (w * h * 4) as usize];
    let opaque_fmt = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let mut opaque_view =
        zenpixels::PixelViewMut::from_bytes(&mut opaque_buf, w, h, &opaque_fmt).unwrap();
    assert!(
        zenwebp::decoder::decode_into(&webp, &mut opaque_view).is_err(),
        "Opaque destination must reject live alpha image before writing"
    );
    assert!(opaque_buf.iter().all(|&b| b == 0x55));

    // Exact unpadded last-row slice: (h - 1) * stride + row_bytes (no trailing padding on last row)
    let tight_len = (h as usize - 1) * stride + row_bytes;
    let mut tight_buf = vec![0xCCu8; tight_len];
    let mut tight_view =
        zenpixels::PixelViewMut::new(&mut tight_buf, w, h, stride, premul_fmt).unwrap();
    let tight_fmt = zenwebp::decoder::decode_into(&webp, &mut tight_view).unwrap();
    assert_eq!(tight_fmt.color().alpha(), AlphaMode::Premultiplied);
    for y in 0..h as usize {
        assert_eq!(
            &tight_buf[y * stride..y * stride + row_bytes],
            &exp_bytes[y * row_bytes..(y + 1) * row_bytes],
        );
    }
}

#[test]
fn opaque_alpha_mode_forces_255_on_rgba_bgra_and_graya() {
    let (w, h) = (16, 12);
    // Deliberately put arbitrary A=17 into borrowed AlphaMode::Opaque storage.
    let mut rgba = pattern_rgba(w, h);
    for px in rgba.as_chunks_mut::<4>().0 {
        px[3] = 17;
    }
    let opaque_rgba_fmt = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let view = PixelView::from_bytes(&rgba, w, h, &opaque_rgba_fmt).unwrap();

    for webp in [
        EncodeRequest::lossless_view(&LosslessConfig::new(), view.clone())
            .encode()
            .unwrap(),
        EncodeRequest::lossy_view(&LossyConfig::new().with_quality(80.0), view)
            .encode()
            .unwrap(),
    ] {
        let (lib_rgba, lw, lh) = webpx::decode_rgba(&webp).unwrap();
        assert_eq!((lw, lh), (w, h));
        assert!(
            lib_rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255),
            "AlphaMode::Opaque RGBA8 must encode A=255 everywhere"
        );
    }

    // BGRA8 with AlphaMode::Opaque
    let opaque_bgra_fmt = PixelFormat::BGRA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let bgra_view = PixelView::from_bytes(&rgba, w, h, &opaque_bgra_fmt).unwrap();
    let webp_bgra = EncodeRequest::lossless_view(&LosslessConfig::new(), bgra_view)
        .encode()
        .unwrap();
    let (lib_bgra, ..) = webpx::decode_rgba(&webp_bgra).unwrap();
    assert!(lib_bgra.as_chunks::<4>().0.iter().all(|p| p[3] == 255));

    // GRAYA8 with AlphaMode::Opaque
    let ga: Vec<u8> = (0..(w * h)).flat_map(|i| [(i & 0xFF) as u8, 17]).collect();
    let opaque_ga_fmt = PixelFormat::new(
        SampleLayout::GRAYA8,
        ColorSpace::gray(
            Transfer::Srgb,
            zenpixels::SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    )
    .unwrap();
    let ga_view = PixelView::from_bytes(&ga, w, h, &opaque_ga_fmt).unwrap();
    let webp_ga = EncodeRequest::lossless_view(&LosslessConfig::new(), ga_view)
        .encode()
        .unwrap();
    let (lib_ga, ..) = webpx::decode_rgba(&webp_ga).unwrap();
    assert!(lib_ga.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
}

#[test]
fn bgr8_view_encode_roundtrips_and_f32_quantizes_linear_half_to_srgb() {
    let (w, h) = (16, 12);
    let rgb = pattern_rgb(w, h);
    let bgr: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0]])
        .collect();
    let fmt_bgr = PixelFormat::BGR8_SRGB;
    let bgr_view = PixelView::from_bytes(&bgr, w, h, &fmt_bgr).unwrap();
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), bgr_view)
        .encode()
        .unwrap();
    let decoded = zenwebp::decoder::decode_rgb(&webp).unwrap();
    assert_eq!(decoded.as_contiguous_bytes().unwrap(), rgb.as_slice());

    // Linear 0.5 -> sRGB8 ~188
    let f32_px: Vec<u8> = [0.5f32, 0.5, 0.5]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .cycle()
        .take(4 * 4 * 12)
        .collect();
    let fmt_f32 = PixelFormat::RGBF32_LINEAR;
    let f32_view = PixelView::from_bytes(&f32_px, 4, 4, &fmt_f32).unwrap();
    let webp_f32 = EncodeRequest::lossless_view(&LosslessConfig::new(), f32_view)
        .encode()
        .unwrap();
    let dec_f32 = zenwebp::decoder::decode_rgb(&webp_f32).unwrap();
    let first = &dec_f32.as_contiguous_bytes().unwrap()[..3];
    assert!(
        first.iter().all(|&c| (186..=190).contains(&c)),
        "expected linear 0.5 -> sRGB8 near 188, got {first:?}"
    );
}

#[test]
fn pending_orientation_roundtrips_and_conflicts_fail() {
    let (w, h) = (16, 12);
    let rgb = pattern_rgb(w, h);
    let fmt = PixelFormat::RGB8_SRGB;
    let view = PixelView::from_bytes(&rgb, w, h, &fmt)
        .unwrap()
        .with_orientation(zenpixels::Orientation::Rotate90);
    let webp = EncodeRequest::lossless_view(&LosslessConfig::new(), view.clone())
        .encode()
        .unwrap();
    let decoded = zenwebp::decoder::decode(&webp).unwrap();
    assert_eq!(decoded.orientation(), zenpixels::Orientation::Rotate90);
    assert_eq!((decoded.width(), decoded.height()), (w, h));
    assert_eq!(decoded.as_contiguous_bytes().unwrap(), rgb.as_slice());

    // Conflicting explicit EXIF orientation must fail rather than silently clobber.
    let exif_180 = zenmeta::exif::upsert_orientation(None, zenpixels::Orientation::Rotate180)
        .unwrap()
        .unwrap();
    let err = EncodeRequest::lossless_view(&LosslessConfig::new(), view)
        .with_exif(&exif_180)
        .encode()
        .unwrap_err();
    assert!(matches!(
        err.error().category(),
        ErrorCategory::Request(RequestError::Invalid(_))
    ));
}

#[test]
fn target_zensim_fallback_preserves_display_p3_icc() {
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
    let cfg = LossyConfig::new().with_target_zensim(zenwebp::ZensimTarget::new(80.0));
    let webp = EncodeRequest::lossy_view(&cfg, view.clone())
        .encode()
        .unwrap();
    let ordinary = EncodeRequest::lossy_view(&LossyConfig::new(), view)
        .encode()
        .unwrap();
    let expected_icc = zenwebp::metadata::icc_profile(&ordinary)
        .unwrap()
        .expect("ordinary Display P3 encode must synthesize ICC");
    let got_icc = zenwebp::metadata::icc_profile(&webp)
        .unwrap()
        .expect("Display P3 view must retain synthesized ICC on target_zensim path");
    assert_eq!(got_icc, expected_icc);
}

#[test]
fn memory_limits_enforced_on_decode_finish_yuv_and_encode() {
    let (w, h) = (200u32, 200u32);
    let rgb = pattern_rgb(w, h);
    let webp = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();

    // 200x200 RGB8 = 120,000 bytes > 100,000 byte cap
    let tight = DecodeConfig::default().max_memory(100_000);
    assert!(DecodeRequest::new(&tight, &webp).decode().is_err());
    assert!(DecodeRequest::new(&tight, &webp).decode_yuv420().is_err());
    let dec = zenwebp::WebPDecoder::new_with_config(&webp, &tight).unwrap();
    let out_len = dec.output_buffer_size().unwrap();
    assert!(tight.limits.check_memory(out_len).is_err());

    let mut s = zenwebp::decoder::StreamingDecoder::with_config(tight);
    s.append(&webp).unwrap();
    assert!(s.finish().is_err());

    // Encoder memory cap must reject before allocating working set
    let enc_tight = LossyConfig::new().with_max_memory(1024);
    assert!(
        EncodeRequest::lossy(&enc_tight, &rgb, PixelLayout::Rgb8, w, h)
            .encode()
            .is_err()
    );
}

#[test]
fn vp8l_lying_alpha_hint_preserves_alpha_and_rejects_opaque_dest_and_tight_cap() {
    let (w, h) = (32u32, 32u32);
    let mut rgba = pattern_rgba(w, h);
    for px in rgba.as_chunks_mut::<4>().0 {
        px[3] = 17;
    }
    let mut webp = EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, w, h)
        .encode()
        .unwrap();
    // Flip VP8L header `alpha_is_used` bit (bit 28 of header word after 0x2f signature) to 0.
    // Simple VP8L chunk layout: RIFF(12) + "VP8L"(4) + size(4) + 0x2f(1) + header_le(4).
    assert_eq!(&webp[12..16], b"VP8L");
    assert_eq!(webp[20], 0x2f);
    let hdr = u32::from_le_bytes(webp[21..25].try_into().unwrap());
    assert_ne!(
        (hdr >> 28) & 1,
        0,
        "fixture must start with alpha_is_used=1"
    );
    webp[21..25].copy_from_slice(&(hdr & !(1 << 28)).to_le_bytes());

    // Native decode must still return RGBA8 with A=17 intact.
    let decoded = zenwebp::decoder::decode(&webp).unwrap();
    assert_eq!(decoded.format().layout(), SampleLayout::RGBA8);
    assert!(
        decoded
            .as_contiguous_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| p[3] == 17)
    );

    // Cap between 3 B/px (3072) and 4 B/px (4096) must return MemoryLimitExceeded,
    // NOT silently fall back to RGB8.
    let tight = DecodeConfig::default().max_memory((w * h * 3 + 512) as u64);
    let err = DecodeRequest::new(&tight, &webp).decode().unwrap_err();
    assert!(
        matches!(err.error(), zenwebp::DecodeError::MemoryLimitExceeded),
        "expected MemoryLimitExceeded, got {:?}",
        err.error()
    );

    // AlphaMode::Opaque destination must reject before touching sentinel bytes.
    let mut opaque_buf = vec![0x77u8; (w * h * 4) as usize];
    let opaque_fmt = PixelFormat::RGBA8_SRGB
        .with_alpha(AlphaMode::Opaque)
        .unwrap();
    let mut opaque_view =
        zenpixels::PixelViewMut::from_bytes(&mut opaque_buf, w, h, &opaque_fmt).unwrap();
    assert!(zenwebp::decoder::decode_into(&webp, &mut opaque_view).is_err());
    assert!(
        opaque_buf.iter().all(|&b| b == 0x77),
        "Opaque destination must remain untouched when VP8L contains live alpha"
    );
    let mut bands =
        PixelBuf::new_banded(w, h, opaque_fmt, zenpixels::BandSizing::RowsPerBand(7)).unwrap();
    for row in bands.rows_mut() {
        row.fill(0x77);
    }
    let err = zenwebp::decoder::decode_into(&webp, &mut bands.as_view_mut()).unwrap_err();
    assert!(matches!(
        err.error(),
        zenwebp::DecodeError::InvalidParameter(_)
    ));
    assert!(bands.rows().flatten().all(|&v| v == 0x77));
}

#[test]
fn encode_metadata_counts_against_memory_limit() {
    let (w, h) = (16u32, 16u32);
    let rgb = pattern_rgb(w, h);
    let fmt = PixelFormat::RGB8_SRGB;
    let view = PixelView::from_bytes(&rgb, w, h, &fmt).unwrap();
    let xmp = vec![b' '; 10 * 1024 * 1024];
    let cfg = LossyConfig::new().with_max_memory(9 * 1024 * 1024);
    let err = EncodeRequest::lossy_view(&cfg, view)
        .with_xmp(&xmp)
        .encode()
        .unwrap_err();
    assert!(
        matches!(
            err.error(),
            zenwebp::EncodeError::LimitExceeded(zencodec::errors::LimitKind::Memory, _)
        ),
        "expected LimitExceeded(Memory), got {:?}",
        err.error()
    );

    // A 16x16 view carrying a 10 MiB RGB ICC must also fail under a 9 MiB cap
    // before pixel conversion or metadata copying.
    let mut icc = vec![0u8; 10 * 1024 * 1024];
    let icc_len = icc.len() as u32;
    icc[0..4].copy_from_slice(&icc_len.to_be_bytes());
    icc[12..16].copy_from_slice(b"mntr");
    icc[16..20].copy_from_slice(b"RGB ");
    icc[36..40].copy_from_slice(b"acsp");
    let icc_arc: std::sync::Arc<[u8]> = std::sync::Arc::from(icc);
    let icc_color = ColorSpace::icc(
        icc_arc,
        3,
        AlphaMode::None,
        zenpixels::RenderingIntent::RelativeColorimetric,
    );
    let icc_fmt = PixelFormat::new(SampleLayout::RGB8, icc_color).unwrap();
    let icc_view = PixelView::from_bytes(&rgb, w, h, &icc_fmt).unwrap();
    let err = EncodeRequest::lossy_view(&cfg, icc_view)
        .encode()
        .unwrap_err();
    assert!(
        matches!(
            err.error(),
            zenwebp::EncodeError::LimitExceeded(zencodec::errors::LimitKind::Memory, _)
        ),
        "expected LimitExceeded(Memory) for view ICC, got {:?}",
        err.error()
    );
}

#[test]
fn vp8l_declared_alpha_deducts_output_from_workspace_budget() {
    let (w, h) = (64u32, 64u32);
    let mut rgba = pattern_rgba(w, h);
    for px in rgba.as_chunks_mut::<4>().0 {
        px[3] = 200;
    }
    let webp = EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, w, h)
        .encode()
        .unwrap();
    // Output alone is 16 KiB; full-width VP8L history adds another 16 KiB.
    let out_bytes = (w * h * 4) as u64;
    let tight = DecodeConfig::default().max_memory(out_bytes + out_bytes / 2);
    let err = DecodeRequest::new(&tight, &webp).decode().unwrap_err();
    assert!(
        matches!(err.error(), zenwebp::DecodeError::MemoryLimitExceeded),
        "expected MemoryLimitExceeded for native decode, got {:?}",
        err.error()
    );
    let err = DecodeRequest::new(&tight, &webp).decode_rgba().unwrap_err();
    assert!(
        matches!(err.error(), zenwebp::DecodeError::MemoryLimitExceeded),
        "expected MemoryLimitExceeded for decode_rgba, got {:?}",
        err.error()
    );
}

#[test]
fn opaque_animation_direct_bgr_bgra_argb_match_rgb() {
    let (w, h) = (8u32, 6u32);
    let mut enc =
        zenwebp::mux::AnimationEncoder::new(w, h, zenwebp::mux::AnimationConfig::default())
            .unwrap();
    let rgb0 = pattern_rgb(w, h);
    let rgb1: Vec<u8> = rgb0.iter().map(|&b| b.wrapping_add(17)).collect();
    let ll = EncoderConfig::new_lossless();
    enc.add_frame(&rgb0, PixelLayout::Rgb8, 0, &ll).unwrap();
    enc.add_frame(&rgb1, PixelLayout::Rgb8, 50, &ll).unwrap();
    let anim = enc.finalize(50).unwrap();

    // Verify native decode stays opaque RGB8 and direct conversions match RGB byte-for-byte.
    let (rgb, dw, dh) = zenwebp::oneshot::decode_rgb(&anim).unwrap();
    assert_eq!((dw, dh), (w, h));
    assert_eq!(rgb, rgb0);
    let (bgr, _, _) = zenwebp::oneshot::decode_bgr(&anim).unwrap();
    let (bgra, _, _) = zenwebp::oneshot::decode_bgra(&anim).unwrap();
    let (argb, _, _) = zenwebp::oneshot::decode_argb(&anim).unwrap();
    for i in 0..(w * h) as usize {
        let [r, g, b] = [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]];
        assert_eq!(&bgr[i * 3..][..3], &[b, g, r]);
        assert_eq!(&bgra[i * 4..][..4], &[b, g, r, 255]);
        assert_eq!(&argb[i * 4..][..4], &[255, r, g, b]);
    }
    // Verify direct decode_into on BGR8 matches as well.
    let mut bgr_out = vec![0u8; (w * h * 3) as usize];
    let bgr_fmt = PixelFormat::BGR8_SRGB;
    let mut bgr_view = zenpixels::PixelViewMut::from_bytes(&mut bgr_out, w, h, &bgr_fmt).unwrap();
    let cfg = DecodeConfig::default();
    DecodeRequest::new(&cfg, &anim)
        .decode_into(&mut bgr_view)
        .unwrap();
    assert_eq!(bgr_out, bgr);
}

#[test]
fn opaque_bands_and_pushed_rows_ignore_stored_alpha() {
    use zencodec::encode::{EncodeDeclaration, EncodeJob, Encoder, EncoderConfig as _, RowEncoder};
    use zenwebp::zencodec::WebpEncoderConfig;

    let (w, h) = (17, 13);
    for format in [
        PixelFormat::RGBA8_SRGB,
        PixelFormat::BGRA8_SRGB,
        PixelFormat::GRAYA8_SRGB,
    ] {
        let format = format.with_alpha(AlphaMode::Opaque).unwrap();
        let mut buf =
            PixelBuf::new_banded(w, h, &format, zenpixels::BandSizing::RowsPerBand(7)).unwrap();
        let mut expected = Vec::new();
        let channels = format.layout().bytes_per_pixel();
        for (y, row) in buf.rows_mut().enumerate() {
            for (x, p) in row.chunks_exact_mut(channels).enumerate() {
                let c = (x * 7 + y * 3) as u8;
                let rgb = if channels == 2 { [c; 3] } else { [c, 82, 201] };
                if channels == 2 {
                    p[0] = c;
                } else if format.layout() == SampleLayout::BGRA8 {
                    p[..3].copy_from_slice(&[201, 82, c]);
                } else {
                    p[..3].copy_from_slice(&rgb);
                }
                p[channels - 1] = 17;
                expected.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        let view = buf.as_view();
        assert!(view.as_strided().is_none());
        let native = EncodeRequest::lossless_view(&LosslessConfig::new(), view.clone())
            .encode()
            .unwrap();
        let shared = WebpEncoderConfig::lossless()
            .job()
            .encoder()
            .unwrap()
            .encode(view.clone())
            .unwrap();
        for bytes in [native.as_slice(), shared.data()] {
            let rgba = webpx::decode_rgba(bytes).unwrap().0;
            assert_eq!(rgba, expected);
        }
        // A genuinely opaque VP8L must also succeed on the staged output path.
        let opaque = PixelFormat::RGBA8_SRGB
            .with_alpha(AlphaMode::Opaque)
            .unwrap();
        let mut out =
            PixelBuf::new_banded(w, h, opaque, zenpixels::BandSizing::RowsPerBand(5)).unwrap();
        zenwebp::decoder::decode_into(&native, &mut out.as_view_mut()).unwrap();
        assert!(out.rows().eq(expected.chunks_exact(w as usize * 4)));
        let cfg = WebpEncoderConfig::lossy();
        let full = cfg
            .clone()
            .job()
            .encoder()
            .unwrap()
            .encode(view.clone())
            .unwrap();
        let mut rows = cfg
            .job()
            .row_encoder(&EncodeDeclaration::new(w, h, format.clone()))
            .unwrap();
        rows.push_rows(view.sub_rows(0, 7).unwrap()).unwrap();
        rows.push_rows(view.sub_rows(7, 6).unwrap()).unwrap();
        let pushed = rows.finish().unwrap();
        for bytes in [full.data(), pushed.data()] {
            let rgba = webpx::decode_rgba(bytes).unwrap().0;
            assert_eq!(rgba.len(), expected.len());
            assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        }
        assert_eq!(full.data(), pushed.data());
    }
}

#[test]
fn targeted_exif_counts_rewritten_bytes_but_borrows_matching_orientation() {
    use zenpixels::Orientation;
    use zenwebp::EncodeError;

    let rgb = pattern_rgb(16, 16);
    let view = PixelView::from_bytes(&rgb, 16, 16, PixelFormat::RGB8_SRGB)
        .unwrap()
        .with_orientation(Orientation::Rotate90);
    // TIFF IFD0 with a large ImageDescription and no orientation.
    let mut exif = b"II*\0\x08\0\0\0\x01\0\x0e\x01\x02\0".to_vec();
    let len = 64 * 1024u32;
    exif.extend_from_slice(&len.to_le_bytes());
    exif.extend_from_slice(&[26, 0, 0, 0, 0, 0, 0, 0]);
    exif.resize(26 + len as usize - 1, b'x');
    exif.push(0);
    let base = zenwebp::heuristics::estimate_encode(16, 16, 3, &EncoderConfig::new_lossy())
        .peak_memory_bytes;
    // Leave room for one copy plus orientation, but not two simultaneous copies.
    let direct = LossyConfig::new().with_max_memory(base + u64::from(len) + 4096);
    let target = direct.clone().with_target_zensim(80.0);
    let encode = |cfg: &LossyConfig, data: &[u8]| {
        EncodeRequest::lossy_view(cfg, view.clone())
            .with_exif(data)
            .encode()
    };
    let err = encode(&target, &exif).unwrap_err();
    assert!(matches!(
        err.error(),
        EncodeError::LimitExceeded(zencodec::errors::LimitKind::Memory, _)
    ));
    let direct_webp = encode(&direct, &exif).unwrap();
    let tagged = webpx::get_exif(&direct_webp).unwrap().unwrap();
    assert!(tagged.len() >= len as usize);
    let borrowed = encode(&target, &tagged).unwrap();
    assert_eq!(webpx::get_exif(&borrowed).unwrap().unwrap(), tagged);
    assert_eq!(
        zenwebp::decoder::decode(&borrowed).unwrap().orientation(),
        Orientation::Rotate90
    );

    // Oversized invalid EXIF must be refused on budget before parsing.
    let too_large = vec![0; len as usize * 2];
    assert!(matches!(
        encode(&direct, &too_large).unwrap_err().error(),
        EncodeError::LimitExceeded(zencodec::errors::LimitKind::Memory, _)
    ));
    assert!(matches!(
        encode(&direct, b"bad TIFF").unwrap_err().error().category(),
        ErrorCategory::Request(RequestError::Invalid(_))
    ));
}

#[test]
fn yuv_admission_covers_live_planes_and_checks_inner_dimensions() {
    use zenwebp::DecodeError;
    let decode = |data: &[u8], limit| {
        DecodeRequest::new(&DecodeConfig::default().max_memory(limit), data).decode_yuv420()
    };
    // VP8 adds a row to each padded chroma plane. A 17-wide image
    // additionally needs the three tight planes during repacking.
    for (w, limit) in [(16, 400), (17, 800 + 17 * 16 + 2 * 9 * 8)] {
        let mut bytes = EncodeRequest::lossy(
            &LossyConfig::new(),
            &pattern_rgb(w, 16),
            PixelLayout::Rgb8,
            w,
            16,
        )
        .with_xmp(b"test")
        .encode()
        .unwrap();
        assert!(matches!(
            decode(&bytes, limit - 1).unwrap_err().error(),
            DecodeError::MemoryLimitExceeded
        ));
        let planes = decode(&bytes, limit).unwrap();
        let oracle = webpx::decode_yuv(&bytes).unwrap();
        assert_eq!(
            (planes.y, planes.u, planes.v),
            (oracle.y, oracle.u, oracle.v)
        );
        assert_eq!(&bytes[12..16], b"VP8X");
        bytes[24] = 7; // Advertise an 8-wide canvas, leaving the VP8 frame intact.
        assert!(matches!(
            decode(&bytes, limit).unwrap_err().error(),
            DecodeError::InvalidParameter(_)
        ));
    }
    // A two-color VP8L has compact history. RGB alone fits, but the
    // simultaneous RGB and YUV buffers need exactly 4.5 bytes per pixel.
    let rgb = [0, 42, 91, 34, 80, 250].repeat(64 * 64 / 2);
    let bytes = EncodeRequest::lossless(&LosslessConfig::new(), &rgb, PixelLayout::Rgb8, 64, 64)
        .encode()
        .unwrap();
    let limit = 64 * 64 * 9 / 2;
    let tight = DecodeConfig::default().max_memory(limit - 1);
    assert_eq!(
        DecodeRequest::new(&tight, &bytes)
            .decode_rgb()
            .unwrap()
            .as_contiguous_bytes()
            .unwrap(),
        rgb
    );
    assert!(matches!(
        decode(&bytes, limit - 1).unwrap_err().error(),
        DecodeError::MemoryLimitExceeded
    ));
    assert_eq!(decode(&bytes, limit).unwrap().y.len(), 64 * 64);
}

#[test]
fn raw_decoders_honor_pixel_stride_channel_order_and_padding() {
    use zenwebp::oneshot::{
        decode_argb_into, decode_bgr_into, decode_bgra_into, decode_rgb_into, decode_rgba_into,
    };
    let (w, h) = (19, 13);
    let rgba = pattern_rgba(w, h);
    let bytes = EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, w, h)
        .encode()
        .unwrap();
    assert_eq!(webpx::decode_rgba(&bytes).unwrap().0, rgba);
    // WebP stores RGB samples. A gray ICC cannot describe them.
    let mut gray = [0u8; 132];
    gray[..4].copy_from_slice(&132u32.to_be_bytes());
    gray[12..20].copy_from_slice(b"mntrGRAY");
    gray[36..40].copy_from_slice(b"acsp");
    let incompatible =
        EncodeRequest::lossless(&LosslessConfig::new(), &rgba, PixelLayout::Rgba8, w, h)
            .with_icc_profile(&gray)
            .encode()
            .unwrap();
    assert_eq!(
        webpx::get_icc_profile(&incompatible).unwrap().unwrap(),
        gray
    );
    let stride = w + 3;
    for (decode, order) in [
        (
            decode_rgb_into as fn(&[u8], &mut [u8], u32) -> zenwebp::DecodeResult<(u32, u32)>,
            &[0, 1, 2][..],
        ),
        (decode_bgr_into, &[2, 1, 0]),
        (decode_rgba_into, &[0, 1, 2, 3]),
        (decode_bgra_into, &[2, 1, 0, 3]),
        (decode_argb_into, &[3, 0, 1, 2]),
    ] {
        let pitch = stride as usize * order.len();
        let mut dst = vec![0xcd; pitch * h as usize];
        let err = decode(&incompatible, &mut dst, stride).unwrap_err();
        assert!(matches!(
            err.error(),
            zenwebp::DecodeError::InvalidParameter(_)
        ));
        assert!(dst.iter().all(|&v| v == 0xcd));
        for (len, s) in [(dst.len(), w - 1), (pitch * (h - 1) as usize, stride)] {
            let err = decode(&bytes, &mut dst[..len], s).unwrap_err();
            assert!(matches!(
                err.error(),
                zenwebp::DecodeError::InvalidParameter(_)
            ));
            assert!(dst.iter().all(|&v| v == 0xcd));
        }
        assert_eq!(decode(&bytes, &mut dst, stride).unwrap(), (w, h));
        for (src, row) in rgba
            .chunks_exact(w as usize * 4)
            .zip(dst.chunks_exact(pitch))
        {
            let expected: Vec<_> = src
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| order.iter().map(move |&i| p[i]))
                .collect();
            assert_eq!(&row[..expected.len()], expected);
            assert!(row[expected.len()..].iter().all(|&v| v == 0xcd));
        }
    }
}
