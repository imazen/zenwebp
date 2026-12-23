#![cfg(not(target_arch = "wasm32"))]
use zencodec::encode::{
    EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, InputRetention, OutputTiming, RowEncoder,
};
use zenpixels::{PixelFormat, PixelView};
use zenwebp::zencodec::WebpEncoderConfig;

#[test]
fn declared_rows_preserve_strided_pixels_and_protocol() {
    for (lossy, cfg) in [
        WebpEncoderConfig::lossless(),
        WebpEncoderConfig::lossy().with_quality(80.0),
    ]
    .into_iter()
    .enumerate()
    {
        let desc = PixelFormat::RGB8_SRGB;
        for stride in [15, 18, 24] {
            let (w, h) = (5, 4);
            let mut bytes = vec![199; stride * h as usize];
            for y in 0..h as usize {
                for x in 0..w as usize * 3 {
                    bytes[y * stride + x] = (x * 13 + y * 41) as u8;
                }
            }
            let image = || PixelView::new(&bytes, w, h, stride, &desc).unwrap();
            let packed: Vec<u8> = bytes
                .chunks(stride)
                .flat_map(|row| row[..w as usize * 3].iter().copied())
                .collect();
            let expected = cfg
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(PixelView::new(&packed, w, h, w as usize * 3, &desc).unwrap())
                .unwrap()
                .into_vec();
            let (decoded, ow, oh) = webpx::decode_rgba(&expected).unwrap();
            assert_eq!((ow, oh), (w, h));
            if lossy == 0 {
                let rgba: Vec<u8> = packed
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2], 255])
                    .collect();
                assert_eq!(decoded, rgba);
            }
            assert_eq!(
                cfg.clone()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(image())
                    .unwrap()
                    .into_vec(),
                expected
            );
            let decl = EncodeDeclaration::new(w, h, desc.clone());
            assert!(
                cfg.clone()
                    .job()
                    .row_encoder(&EncodeDeclaration::new(0, h, desc.clone()))
                    .is_err()
            );
            let mut enc = cfg.clone().job().row_encoder(&decl).unwrap();
            assert_eq!(enc.plan().timing, OutputTiming::AT_FINISH);
            assert_eq!(enc.plan().retention, InputRetention::FullFrame);
            for y in [0, 2] {
                enc.push_rows(PixelView::new(&bytes[y * stride..], w, 2, stride, &desc).unwrap())
                    .unwrap();
            }
            assert_eq!(enc.finish().unwrap().into_vec(), expected);

            let mut enc = cfg.clone().job().row_encoder(&decl).unwrap();
            enc.push_rows(PixelView::new(&bytes, w, 2, stride, &desc).unwrap())
                .unwrap();
            assert!(enc.finish().is_err());

            let mut enc = cfg.clone().job().row_encoder(&decl).unwrap();
            assert!(
                enc.push_rows(PixelView::new(&bytes, w - 1, 1, stride, &desc).unwrap())
                    .is_err()
            );
            enc.push_rows(image()).unwrap();
            assert!(
                enc.push_rows(PixelView::new(&bytes, w, 1, stride, &desc).unwrap())
                    .is_err()
            );
            assert_eq!(enc.finish().unwrap().into_vec(), expected);
        }
    }
}

#[test]
fn shared_streaming_conformance_exercises_declared_webp_rows() {
    for config in [WebpEncoderConfig::lossless(), WebpEncoderConfig::lossy()] {
        zencodec_testkit::check_streaming_output_honesty(
            config,
            zenwebp::zencodec::WebpDecoderConfig::new(),
            &zencodec_testkit::TestImage::rgb8_gradient(5, 4),
        )
        .unwrap();
    }
}

#[test]
fn row_encoder_accepts_a_supported_webp_canvas() {
    let decl = EncodeDeclaration::new(5, 4, PixelFormat::RGB8_SRGB);
    let encoder = WebpEncoderConfig::lossless()
        .job()
        .row_encoder(&decl)
        .unwrap();
    assert_eq!(encoder.plan().timing, OutputTiming::AT_FINISH);
    assert_eq!(encoder.plan().retention, InputRetention::FullFrame);
}

#[test]
fn row_encoder_does_not_encode_padding_as_samples() {
    let desc = PixelFormat::RGB8_SRGB;
    let packed: Vec<u8> = (0..60).map(|i| (i * 3) as u8).collect();
    let mut padded = vec![199; 96];
    for y in 0..4 {
        padded[y * 24..y * 24 + 15].copy_from_slice(&packed[y * 15..y * 15 + 15]);
    }
    let cfg = WebpEncoderConfig::lossless();
    let expected = cfg
        .clone()
        .job()
        .encoder()
        .unwrap()
        .encode(PixelView::new(&packed, 5, 4, 15, &desc).unwrap())
        .unwrap()
        .into_vec();
    let decl = EncodeDeclaration::new(5, 4, desc.clone());
    let mut encoder = cfg.job().row_encoder(&decl).unwrap();
    encoder
        .push_rows(PixelView::new(&padded, 5, 4, 24, &desc).unwrap())
        .unwrap();
    assert_eq!(encoder.finish().unwrap().into_vec(), expected);
}
