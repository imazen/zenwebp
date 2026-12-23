//! Still decodes of an animated file (user decision 2026-10-25): the pixel
//! decodes return the first frame, and `decode_yuv420` refuses the file as
//! libwebp's `WebPDecode` does (its planes would come from a composited
//! canvas, not the frame's own YUV).
#![forbid(unsafe_code)]
#![cfg(not(target_arch = "wasm32"))]

use std::borrow::Cow;
use zencodec::decode::{Decode as _, DecodeJob as _, DecoderConfig as _};
use zenwebp::decoder::{self, DecodeError};
use zenwebp::mux::{AnimationConfig, AnimationDecoder, AnimationEncoder};
use zenwebp::zencodec::WebpDecoderConfig;
use zenwebp::{DecodeConfig, DecodeRequest, EncoderConfig, PixelLayout};

const W: u32 = 8;
const H: u32 = 6;

fn animation() -> Vec<u8> {
    let mut enc = AnimationEncoder::new(W, H, AnimationConfig::default()).unwrap();
    for (i, ms) in [0u32, 50].into_iter().enumerate() {
        let px: Vec<u8> = (0..W * H)
            .flat_map(|p| [(p * 9) as u8, (i * 120) as u8, 77, 255])
            .collect();
        enc.add_frame(&px, PixelLayout::Rgba8, ms, &EncoderConfig::new_lossless())
            .unwrap();
    }
    enc.finalize(50).unwrap()
}

fn refused<T: std::fmt::Debug>(label: &str, r: Result<T, whereat::At<DecodeError>>) {
    match r {
        Err(e) if matches!(e.error(), DecodeError::UnsupportedFeature(_)) => {}
        other => panic!("{label}: expected UnsupportedFeature, got {other:?}"),
    }
}

#[test]
fn yuv_decode_refuses_animated_files_like_libwebp() {
    let data = animation();
    assert!(
        webpx::decode_yuv(&data).is_err(),
        "libwebp oracle decodes it"
    );
    refused("decode_yuv420", decoder::decode_yuv420(&data));
    let config = DecodeConfig::default();
    refused(
        "DecodeRequest::decode_yuv420",
        DecodeRequest::new(&config, &data).decode_yuv420(),
    );
}

#[test]
fn pixel_decodes_of_animated_files_return_the_first_frame() {
    let data = animation();
    let first: Vec<u8> = (0..W * H)
        .flat_map(|p| [(p * 9) as u8, 0, 77, 255])
        .collect();
    let rgb: Vec<u8> = (0..W * H).flat_map(|p| [(p * 9) as u8, 0, 77]).collect();

    let dec_rgba = decoder::decode_rgba(&data).unwrap();
    assert_eq!((dec_rgba.width(), dec_rgba.height()), (W, H));
    assert_eq!(dec_rgba.format().layout(), zenpixels::SampleLayout::RGBA8);
    assert_eq!(dec_rgba.into_vec::<u8>().unwrap(), first);
    let dec_rgb = decoder::decode_rgb(&data).unwrap();
    assert_eq!((dec_rgb.width(), dec_rgb.height()), (W, H));
    assert_eq!(dec_rgb.format().layout(), zenpixels::SampleLayout::RGB8);
    assert_eq!(dec_rgb.into_vec::<u8>().unwrap(), rgb);
    let config = DecodeConfig::default();
    let decoded = DecodeRequest::new(&config, &data).decode().unwrap();
    assert_eq!((decoded.width(), decoded.height()), (W, H));
    let px = decoded.as_contiguous_bytes().unwrap();
    match decoded.format().layout() {
        zenpixels::SampleLayout::RGBA8 => assert!(px == first.as_slice()),
        zenpixels::SampleLayout::RGB8 => assert!(px == rgb.as_slice()),
        other => panic!("unexpected layout {other:?}"),
    }
    let mut buf = vec![0u8; (W * H * 4) as usize];
    let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
    let mut dst = zenpixels::PixelViewMut::from_bytes(&mut buf, W, H, &fmt_rgba).unwrap();
    decoder::decode_into(&data, &mut dst).unwrap();
    assert!(buf == first);

    let out = WebpDecoderConfig::new()
        .job()
        .decoder(Cow::Borrowed(&data), &[zenpixels::PixelFormat::RGBA8_SRGB])
        .unwrap()
        .decode()
        .unwrap();
    let px = out.pixels();
    let mut got = Vec::new();
    for y in 0..px.height() {
        got.extend_from_slice(px.row(y));
    }
    assert!(
        got == first,
        "zencodec still decode returns the first frame"
    );
}

#[test]
fn decode_all_rewinds_and_budgets_retained_frames() {
    // Leave enough space for the VP8L tables even at the smaller retention cap.
    let (w, h) = (64, 64);
    let mut encoder = AnimationEncoder::new(w, h, AnimationConfig::default()).unwrap();
    for (time, red) in [(0, 42), (50, 200)] {
        let pixels = [red, 68, 94, 123].repeat((w * h) as usize);
        encoder
            .add_frame(
                &pixels,
                PixelLayout::Rgba8,
                time,
                &EncoderConfig::new_lossless(),
            )
            .unwrap();
    }
    let data = encoder.finalize(50).unwrap();
    let oracle = webpx::AnimationDecoder::new(&data)
        .unwrap()
        .decode_all()
        .unwrap();
    let canvas = u64::from(w * h * 4);
    let open = |limit| {
        AnimationDecoder::new_with_config(&data, &DecodeConfig::default().max_memory(limit))
    };
    assert!(
        matches!(open(canvas - 1), Err(e) if matches!(e.error(), DecodeError::MemoryLimitExceeded))
    );
    let mut short = open(3 * canvas - 1).unwrap();
    let err = short.decode_all().unwrap_err();
    assert!(matches!(err.error(), DecodeError::MemoryLimitExceeded));
    // Refusing the second snapshot must leave that frame available to stream.
    assert_eq!(short.next_frame().unwrap().unwrap().data, oracle[1].data);
    let mut exact = open(3 * canvas).unwrap();
    exact.decode_next().unwrap().unwrap();
    let frames = exact.decode_all().unwrap();
    assert_eq!(frames.len(), 2);
    for (frame, reference) in frames.iter().zip(oracle) {
        assert_eq!(frame.data, reference.data);
    }
}
