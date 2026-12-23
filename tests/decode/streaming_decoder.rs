//! `StreamingDecoder` behavioral tests.
//!
//! This public API had ZERO executed tests until 2026-08-21 (0/91 lines in
//! the coverage run — only a `no_run` doc example). Found alongside a live
//! 32-bit bug: `riff_size as usize + 8` wrapped for a near-u32::MAX declared
//! RIFF size, reporting `Complete` after a handful of bytes and handing
//! `finish_*` truncated garbage. The `huge_declared_riff_size` test is the
//! gate for that fix; it exercises the wrap on the i686/wasm32 CI targets.

use zenwebp::decoder::{StreamStatus, StreamingDecoder};
use zenwebp::{DecodeConfig, DecodeRequest, EncodeRequest, EncoderConfig, PixelLayout};

/// Odd-dimensioned RGBA test image (exercises non-MB-aligned paths).
fn test_webp() -> (Vec<u8>, Vec<u8>, u32, u32) {
    let (w, h) = (33u32, 17u32);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            rgba.extend_from_slice(&[(x * 7) as u8, (y * 13) as u8, ((x ^ y) & 0xff) as u8, 255]);
        }
    }
    let config = EncoderConfig::new_lossy().with_quality(75.0);
    let webp = EncodeRequest::new(&config, &rgba, PixelLayout::Rgba8, w, h)
        .encode()
        .unwrap();
    (webp, rgba, w, h)
}

#[test]
fn chunked_delivery_matches_one_shot() {
    let (webp, _rgba, w, h) = test_webp();

    // One-shot reference decode.
    let config = DecodeConfig::default();
    let reference = DecodeRequest::new(&config, &webp).decode_rgba().unwrap();
    assert_eq!((reference.width(), reference.height()), (w, h));

    // Feed in awkward 7-byte chunks; statuses must progress monotonically
    // NeedMoreData -> HeaderReady -> Complete.
    let mut dec = StreamingDecoder::new();
    let mut seen_header = false;
    let mut seen_complete = false;
    for chunk in webp.chunks(7) {
        let status = dec.append(chunk).unwrap();
        match status {
            StreamStatus::NeedMoreData => {
                assert!(!seen_header, "status regressed from HeaderReady");
                assert!(!seen_complete, "status regressed from Complete");
            }
            StreamStatus::HeaderReady => {
                assert!(!seen_complete, "status regressed from Complete");
                seen_header = true;
                let info = dec.info().unwrap();
                assert_eq!((info.width, info.height), (w, h));
            }
            StreamStatus::Complete => seen_complete = true,
            _ => {}
        }
    }
    assert!(seen_complete, "full file must reach Complete");
    assert!(dec.is_complete());
    assert_eq!(dec.bytes_buffered(), webp.len());
    assert_eq!(dec.total_size(), Some(webp.len()));

    let pixels = dec.finish_rgba().unwrap();
    assert_eq!((pixels.width(), pixels.height()), (w, h));
    assert_eq!(
        pixels.as_contiguous_bytes().unwrap(),
        reference.as_contiguous_bytes().unwrap(),
        "chunked decode must match one-shot decode exactly"
    );
}

#[test]
fn single_append_completes_and_decodes() {
    let (webp, _rgba, w, h) = test_webp();
    let mut dec = StreamingDecoder::new();
    assert_eq!(dec.append(&webp).unwrap(), StreamStatus::Complete);

    let config = DecodeConfig::default();
    let reference = DecodeRequest::new(&config, &webp).decode_rgb().unwrap();
    let pixels = dec.finish_rgb().unwrap();
    assert_eq!((pixels.width(), pixels.height()), (w, h));
    assert_eq!(
        pixels.as_contiguous_bytes().unwrap(),
        reference.as_contiguous_bytes().unwrap()
    );
}

#[test]
fn finish_rgba_into_matches() {
    let (webp, _rgba, w, h) = test_webp();
    let mut dec = StreamingDecoder::new();
    dec.append(&webp).unwrap();

    let config = DecodeConfig::default();
    let reference = DecodeRequest::new(&config, &webp).decode_rgba().unwrap();

    let mut out = vec![0u8; (w * h * 4) as usize];
    let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
    let mut dst = zenpixels::PixelViewMut::from_bytes(&mut out, w, h, &fmt_rgba).unwrap();
    let info = dec.finish_into(&mut dst).unwrap();
    assert_eq!(info.format(), reference.format());
    assert_eq!(info.color_origin(), reference.origin());
    assert_eq!(info.orientation(), reference.orientation());
    assert_eq!(out.as_slice(), reference.as_contiguous_bytes().unwrap());
}

#[test]
fn bad_signatures_error() {
    let mut dec = StreamingDecoder::new();
    let err = dec.append(b"XIFF\x00\x00\x00\x00WEBPVP8 ").unwrap_err();
    assert!(
        matches!(err.error(), zenwebp::DecodeError::RiffSignatureInvalid(_)),
        "expected RiffSignatureInvalid, got: {:?}",
        err.error()
    );

    let mut dec = StreamingDecoder::new();
    let err = dec.append(b"RIFF\x00\x00\x00\x00XEBPVP8 ").unwrap_err();
    assert!(
        matches!(err.error(), zenwebp::DecodeError::WebpSignatureInvalid(_)),
        "expected WebpSignatureInvalid, got: {:?}",
        err.error()
    );
}

#[test]
fn premature_finish_errors() {
    let (webp, ..) = test_webp();
    let mut dec = StreamingDecoder::new();
    // Header + a bit of payload, but not the whole file.
    dec.append(&webp[..40]).unwrap();
    assert!(!dec.is_complete());
    assert!(
        dec.finish_rgba().is_err(),
        "incomplete data must not decode"
    );

    // info() before headers are parseable must error, not panic.
    let dec = StreamingDecoder::new();
    assert!(dec.info().is_err());
}

/// Large declared RIFF size (`0xFFFF_FFF4 + 8 = 0xFFFF_FFFC`, still
/// representable in `u32`) must not report Complete after 112 bytes.
/// See `riff_payload_plus_header_exceeds_u32` for the `u32`-overflow case.
#[test]
fn huge_declared_riff_size_does_not_complete_early() {
    let mut header = Vec::new();
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&0xFFFF_FFF4u32.to_le_bytes());
    header.extend_from_slice(b"WEBP");
    header.extend_from_slice(&[0u8; 100]);

    let mut dec = StreamingDecoder::new();
    let status = dec.append(&header).unwrap();
    assert_ne!(
        status,
        StreamStatus::Complete,
        "112 bytes of a 4 GB-declared file must not be Complete"
    );
    assert!(!dec.is_complete());
    assert!(dec.finish_rgba().is_err());
}

#[test]
fn into_inner_returns_exact_buffer() {
    let (webp, ..) = test_webp();
    let mut dec = StreamingDecoder::new();
    for chunk in webp.chunks(11) {
        dec.append(chunk).unwrap();
    }
    assert_eq!(dec.into_inner(), webp);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn finish_rgb_and_finish_into_require_the_complete_declared_payload() {
    let (webp, _, w, h) = test_webp();
    let mut partial = StreamingDecoder::new();
    partial.append(&webp[..webp.len() - 1]).unwrap();
    let mut dst = zenpixels::PixelBuf::new(w, h, zenpixels::PixelFormat::RGB8_SRGB).unwrap();
    let err = partial.finish_into(&mut dst.as_view_mut()).unwrap_err();
    assert!(matches!(
        err.error(),
        zenwebp::DecodeError::InvalidParameter(_)
    ));
    assert!(dst.rows().flatten().all(|&b| b == 0));

    let mut complete = StreamingDecoder::new();
    for chunk in webp.chunks(11) {
        complete.append(chunk).unwrap();
    }
    let rgb = complete.finish_rgb().unwrap();
    assert_eq!(rgb.format(), &zenpixels::PixelFormat::RGB8_SRGB);
    assert_eq!(
        rgb.as_contiguous_bytes().unwrap(),
        webpx::decode_rgb(&webp).unwrap().0
    );
}

#[test]
fn riff_payload_plus_header_exceeds_u32() {
    let mut dec = StreamingDecoder::new();
    let status = dec.append(b"RIFF\xfc\xff\xff\xffWEBP").unwrap();
    assert_ne!(status, StreamStatus::Complete);
    assert!(!dec.is_complete());
    assert_eq!(dec.total_size(), usize::try_from(0x1_0000_0004_u64).ok());
    assert!(matches!(
        dec.finish_rgb().unwrap_err().error(),
        zenwebp::DecodeError::InvalidParameter(_)
    ));
}
