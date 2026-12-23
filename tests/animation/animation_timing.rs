use std::borrow::Cow;
use zencodec::animation::FrameDuration;
use zencodec::decode::{AnimationFrameDecoder as _, DecodeJob as _, DecoderConfig as _};
use zencodec::encode::{AnimationFrameEncoder as _, EncodeJob as _, EncoderConfig as _};
use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};

#[test]
fn ordinary_timing_and_exact_admission_match_encoded_frames() {
    let mut encoder = WebpEncoderConfig::lossless()
        .job()
        .animation_frame_encoder()
        .unwrap();
    let mut expected = Vec::new();
    for index in 0..30 {
        let bytes = [index * 7, 40, 60].repeat(256);
        let pixels = || {
            zenpixels::PixelView::new(&bytes, 16, 16, 48, &zenpixels::formats::RGB8_SRGB).unwrap()
        };
        if index == 0 {
            assert!(
                encoder
                    .push_frame_exact(pixels(), FrameDuration::new(1, 30).unwrap(), None)
                    .is_err()
            );
            assert!(
                encoder
                    .push_frame_exact(pixels(), FrameDuration::from_millis(0x0100_0000), None)
                    .is_err()
            );
        }
        expected.push(
            encoder
                .push_frame(pixels(), FrameDuration::new(1, 30).unwrap(), None)
                .unwrap(),
        );
    }
    assert_eq!(expected[0], FrameDuration::from_millis(33));
    assert_eq!(expected[1], FrameDuration::from_millis(34));
    assert_eq!(
        expected
            .iter()
            .map(|d| d.ticks_at(1000).unwrap())
            .sum::<u64>(),
        1000
    );
    let mut decoder = WebpDecoderConfig::new()
        .job()
        .animation_frame_decoder(Cow::Owned(encoder.finish(None).unwrap().into_vec()), &[])
        .unwrap();
    for duration in expected {
        assert_eq!(
            decoder
                .render_next_frame_owned(None)
                .unwrap()
                .unwrap()
                .duration(),
            duration
        );
    }
    assert!(decoder.render_next_frame_owned(None).unwrap().is_none());
}

#[test]
fn cumulative_timestamp_overflow_rejects_before_acceptance() {
    let mut encoder = WebpEncoderConfig::lossless()
        .job()
        .animation_frame_encoder()
        .unwrap();
    let bytes = [20, 40, 60];
    let pixels =
        || zenpixels::PixelView::new(&bytes, 1, 1, 3, &zenpixels::formats::RGB8_SRGB).unwrap();
    let maximum = FrameDuration::from_millis(0x00ff_ffff);
    for _ in 0..256 {
        encoder.push_frame_exact(pixels(), maximum, None).unwrap();
    }
    assert!(encoder.push_frame_exact(pixels(), maximum, None).is_err());
    encoder
        .push_frame_exact(pixels(), FrameDuration::from_millis(0), None)
        .unwrap();
    let bytes = encoder.finish(None).unwrap().into_vec();
    let mut decoder = WebpDecoderConfig::new()
        .job()
        .with_limits(zencodec::ResourceLimits::none())
        .animation_frame_decoder(Cow::Owned(bytes), &[])
        .unwrap();
    for _ in 0..256 {
        assert_eq!(
            decoder
                .render_next_frame_owned(None)
                .unwrap()
                .unwrap()
                .duration(),
            maximum
        );
    }
    assert_eq!(
        decoder
            .render_next_frame_owned(None)
            .unwrap()
            .unwrap()
            .duration(),
        FrameDuration::from_millis(0)
    );
    assert!(decoder.render_next_frame_owned(None).unwrap().is_none());
}

#[path = "../support/icc.rs"]
mod icc;

// Native timing, metadata and admission cases from PR105.
mod native_contract {
    use std::borrow::Cow;
    use zencodec::animation::FrameDuration;
    use zencodec::decode::{AnimationFrameDecoder, DecodeJob, DecoderConfig};
    use zencodec::encode::{AnimationFrameEncoder, EncodeJob, EncoderConfig};
    use zenpixels::{PixelBuf, PixelFormat};
    use zenwebp::mux::{AnimationConfig, AnimationDecoder, AnimationEncoder, WebPDemuxer};
    use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};

    fn pixels() -> PixelBuf {
        PixelBuf::from_bytes([12, 34, 56, 255].repeat(4), 2, 2, PixelFormat::RGBA8_SRGB).unwrap()
    }

    /// One pushed frame is written as a still image whatever its duration
    /// or loop count (#11; libwebp's `WebPAnimEncoderAssemble` does the same).
    #[test]
    fn single_frame_animation_encodes_as_still() {
        let pixels = pixels();
        for plays in [0, 1, 2, 65535] {
            for milliseconds in [0, 1, 0x00FF_FFFF] {
                let mut encoder = WebpEncoderConfig::lossless()
                    .job()
                    .with_loop_count(Some(plays))
                    .animation_frame_encoder()
                    .unwrap();
                encoder
                    .push_frame(
                        pixels.as_view(),
                        FrameDuration::from_millis(milliseconds),
                        None,
                    )
                    .unwrap();
                let encoded = encoder.finish(None).unwrap();
                let demux = WebPDemuxer::new(encoded.data()).unwrap();
                assert!(!demux.is_animated(), "one frame must encode as a still");
                assert_eq!(demux.frames().count(), 1);
                let mut decoder = WebpDecoderConfig::new()
                    .job()
                    .animation_frame_decoder(Cow::Borrowed(encoded.data()), &[])
                    .unwrap();
                let frame = decoder.render_next_frame(None).unwrap().unwrap();
                assert_eq!(frame.pixels().row(0), pixels.as_view().row(0));
                assert!(decoder.render_next_frame(None).unwrap().is_none());
            }
        }

        assert!(
            WebpEncoderConfig::lossless()
                .job()
                .with_loop_count(Some(65536))
                .animation_frame_encoder()
                .is_err()
        );
    }

    #[test]
    fn shared_animation_packs_padded_rows_without_changing_pixels() {
        let tight = [
            12, 34, 56, 255, 78, 90, 123, 255, 142, 33, 64, 255, 231, 82, 11, 255,
        ];
        let mut padded = [0xA5u8; 24];
        padded[..8].copy_from_slice(&tight[..8]);
        padded[12..20].copy_from_slice(&tight[8..]);
        let mut encoder = WebpEncoderConfig::lossless()
            .job()
            .animation_frame_encoder()
            .unwrap();
        // Two frames: a single frame would be written as a still.
        for ms in [7, 9] {
            encoder
                .push_frame_exact(
                    zenpixels::PixelView::new(&padded, 2, 2, 12, &zenpixels::formats::RGBA8_SRGB)
                        .unwrap(),
                    FrameDuration::from_millis(ms),
                    None,
                )
                .unwrap();
        }
        let output = encoder.finish(None).unwrap();
        let mut decoder = AnimationDecoder::new(output.data()).unwrap();
        for ms in [7, 9] {
            let frame = decoder.next_frame().unwrap().unwrap();
            assert_eq!(frame.data, tight);
            assert_eq!(frame.duration_ms, ms);
        }
        assert!(decoder.next_frame().unwrap().is_none());
    }

    #[test]
    fn exact_delays_reject_fractional_and_oversized_values_before_accepting() {
        let pixels = pixels();
        let mut encoder = WebpEncoderConfig::lossless()
            .job()
            .animation_frame_encoder()
            .unwrap();
        for duration in [
            FrameDuration::new(1, 30000).unwrap(),
            FrameDuration::from_millis(0x0100_0000),
            FrameDuration::new(u64::MAX, 1).unwrap(),
        ] {
            assert!(
                encoder
                    .push_frame_exact(pixels.as_view(), duration, None)
                    .is_err()
            );
        }
        for milliseconds in [0, 1, 10] {
            encoder
                .push_frame(
                    pixels.as_view(),
                    FrameDuration::from_millis(milliseconds),
                    None,
                )
                .unwrap();
        }
        let encoded = encoder.finish(None).unwrap();
        let demux = WebPDemuxer::new(encoded.data()).unwrap();
        assert_eq!(
            demux
                .frames()
                .map(|frame| frame.duration_ms)
                .collect::<Vec<_>>(),
            [0, 1, 10]
        );
    }

    #[test]
    fn native_timeline_refuses_overflow_and_preserves_public_u32_types() {
        use zenwebp::mux::{BlendMethod, DisposeMethod, MuxFrame, WebPMux};
        let pixels = pixels().into_vec::<u8>().unwrap();
        let config = zenwebp::EncoderConfig::new_lossless();
        // Explicit u32 variables witness source compatibility of the encoder API.
        let mut encoder = AnimationEncoder::new(2, 2, AnimationConfig::default()).unwrap();
        let timestamp: u32 = u32::MAX;
        encoder
            .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, timestamp, &config)
            .unwrap();
        assert!(
            encoder.finalize(1).is_err(),
            "final frame must not cross the u32 timeline ceiling"
        );
        let mut encoder = AnimationEncoder::new(2, 2, AnimationConfig::default()).unwrap();
        encoder
            .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, timestamp, &config)
            .unwrap();
        assert!(
            encoder.finalize(0).is_ok(),
            "exact ceiling is representable"
        );

        // The mux can construct wire-valid durations beyond the native API's timeline.
        let mut single = AnimationEncoder::new(2, 2, AnimationConfig::default()).unwrap();
        single
            .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 0, &config)
            .unwrap();
        let seed = single.finalize(1).unwrap();
        let demux = WebPDemuxer::new(&seed).unwrap();
        let bitstream = demux.frame(1).unwrap().bitstream.to_vec();
        let mut mux = WebPMux::new(2, 2);
        mux.set_animation([0; 4], zenwebp::decoder::LoopCount::Forever);
        for duration_ms in std::iter::repeat_n(0x00FF_FFFF, 256).chain([255, 0, 1]) {
            mux.push_frame(MuxFrame {
                x_offset: 0,
                y_offset: 0,
                width: 2,
                height: 2,
                duration_ms,
                dispose: DisposeMethod::None,
                blend: BlendMethod::Overwrite,
                bitstream: bitstream.clone(),
                alpha_data: None,
                is_lossless: true,
            })
            .unwrap();
        }
        let wire = mux.assemble().unwrap();
        let mut decoder = AnimationDecoder::new(&wire).unwrap();
        for index in 0..256u32 {
            let frame = decoder.next_frame().unwrap().unwrap();
            let timestamp: u32 = frame.timestamp_ms;
            assert_eq!(timestamp, index * 0x00FF_FFFF);
            assert_eq!(frame.data, pixels);
        }
        let end = decoder.next_frame().unwrap().unwrap();
        assert_eq!(end.timestamp_ms, u32::MAX - 255);
        assert_eq!(end.duration_ms, 255);
        let zero = decoder.next_frame().unwrap().unwrap();
        assert_eq!(zero.timestamp_ms, u32::MAX);
        assert_eq!(zero.duration_ms, 0);
        assert!(
            decoder.next_frame().is_err(),
            "unrepresentable timeline must refuse, not saturate or wrap"
        );
        assert!(
            decoder.next_frame().is_err(),
            "overflow refusal must remain terminal until reset"
        );
        decoder.reset().unwrap();
        assert_eq!(decoder.next_frame().unwrap().unwrap().timestamp_ms, 0u32);
    }

    #[test]
    fn native_timestamp_errors_retain_pending_frame() {
        let mut encoder = AnimationEncoder::new(2, 2, AnimationConfig::default()).unwrap();
        let config = zenwebp::EncoderConfig::new_lossless();
        let pixels = pixels().into_vec::<u8>().unwrap();
        encoder
            .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 100, &config)
            .unwrap();
        assert!(
            encoder
                .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 99, &config)
                .is_err()
        );
        assert!(
            encoder
                .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, u32::MAX, &config)
                .is_err()
        );
        encoder
            .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 101, &config)
            .unwrap();
        let bytes = encoder.finalize(1).unwrap();
        let demux = WebPDemuxer::new(&bytes).unwrap();
        assert_eq!(
            demux
                .frames()
                .map(|frame| frame.duration_ms)
                .collect::<Vec<_>>(),
            [1, 1]
        );
    }

    #[test]
    fn animation_retains_metadata_and_synthesizes_cicp_color_like_still_images() {
        let icc = zenpixels_convert::icc_profiles::DISPLAY_P3_V4;
        let first = [12, 34, 56, 255].repeat(4);
        let second = [210, 79, 18, 255].repeat(4);
        for explicit_icc in [false, true] {
            let mut metadata = zencodec::Metadata::none()
                .with_exif(&b"Exif\0\0animation-exif"[..])
                .with_xmp(&b"<x:xmpmeta>animation</x:xmpmeta>"[..]);
            if explicit_icc {
                metadata = metadata.with_icc(icc);
            } else {
                metadata = metadata.with_cicp(zenpixels::Cicp::DISPLAY_P3);
            }
            let mut encoder = WebpEncoderConfig::lossless()
                .job()
                .with_unfiltered_metadata(metadata)
                .animation_frame_encoder()
                .unwrap();
            let spec = PixelFormat::new(
                zenpixels::SampleLayout::RGBA8,
                zenpixels::ColorSpace::DISPLAY_P3_ALPHA,
            )
            .unwrap();
            for bytes in [&first, &second] {
                let view = zenpixels::PixelView::from_bytes(bytes, 2, 2, &spec).unwrap();
                encoder
                    .push_frame(view, FrameDuration::from_millis(10), None)
                    .unwrap();
            }
            let output = encoder.finish(None).unwrap();
            let demux = WebPDemuxer::new(output.data()).unwrap();
            assert!(demux.is_animated());
            let embedded = demux.icc_profile().expect("ICC carrier");
            super::icc::assert_p3(embedded, explicit_icc);
            if explicit_icc {
                assert_eq!(embedded, icc);
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let frames = webpx::AnimationDecoder::new(output.data())
                    .unwrap()
                    .decode_all()
                    .unwrap();
                assert_eq!(frames.len(), 2);
                assert_eq!(frames[0].data, first);
                assert_eq!(frames[1].data, second);
            }
            assert_eq!(demux.exif(), Some(&b"Exif\0\0animation-exif"[..]));
            assert_eq!(demux.xmp(), Some(&b"<x:xmpmeta>animation</x:xmpmeta>"[..]));
        }
    }

    #[test]
    fn animation_frame_limits_and_dimensions_reject_before_acceptance() {
        let pixels = pixels();
        let mut encoder = WebpEncoderConfig::lossless()
            .job()
            .with_limits(zencodec::ResourceLimits::none().with_max_frames(1))
            .animation_frame_encoder()
            .unwrap();
        encoder
            .push_frame(pixels.as_view(), FrameDuration::from_millis(10), None)
            .unwrap();
        assert!(
            encoder
                .push_frame(pixels.as_view(), FrameDuration::from_millis(20), None)
                .is_err()
        );
        let output = encoder.finish(None).unwrap();
        assert_eq!(WebPDemuxer::new(output.data()).unwrap().frames().count(), 1);
        let mut encoder = WebpEncoderConfig::lossless()
            .job()
            .animation_frame_encoder()
            .unwrap();
        encoder
            .push_frame(pixels.as_view(), FrameDuration::from_millis(10), None)
            .unwrap();
        let mismatch = PixelBuf::from_bytes(vec![0; 4], 1, 1, PixelFormat::RGBA8_SRGB).unwrap();
        assert!(
            encoder
                .push_frame(mismatch.as_view(), FrameDuration::from_millis(20), None)
                .is_err()
        );
        let output = encoder.finish(None).unwrap();
        assert_eq!(WebPDemuxer::new(output.data()).unwrap().frames().count(), 1);
    }

    #[test]
    fn cancellation_reaches_native_animation_kernels_from_job_and_per_call_tokens() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct PollLimit(Arc<AtomicUsize>);
        impl enough::Stop for PollLimit {
            fn check(&self) -> Result<(), enough::StopReason> {
                if self.0.fetch_add(1, Ordering::Relaxed) >= 8 {
                    Err(enough::StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }
        let data: Vec<_> = (0..64 * 64 * 4)
            .map(|i| ((i * 37 + i / 5 * 113) % 256) as u8)
            .collect();
        let pixels = PixelBuf::from_bytes(data, 64, 64, PixelFormat::RGBA8_SRGB).unwrap();
        for job_stop in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut job = WebpEncoderConfig::lossless().job();
            if job_stop {
                job = job.with_pulse(zencodec::SharedPulse::new(
                    zencodec::how_far::StopOnly::new(PollLimit(calls.clone())),
                ));
            }
            let mut encoder = job.animation_frame_encoder().unwrap();
            let per_call = PollLimit(calls.clone());
            let per_call_pulse = zencodec::how_far::StopOnly::borrowed(&per_call);
            let stop = if job_stop {
                None
            } else {
                Some(&per_call_pulse as &dyn zencodec::Pulse)
            };
            assert!(
                encoder
                    .push_frame(pixels.as_view(), FrameDuration::from_millis(10), stop)
                    .is_err(),
                "job_stop={job_stop}: encoder ignored cancellation"
            );
            assert!(
                calls.load(Ordering::Relaxed) > 8,
                "must reach internal polls beyond wrapper checks"
            );
        }
    }

    #[test]
    fn native_animation_rejects_short_buffers_and_bad_regions_without_losing_pending_frame() {
        use zenwebp::mux::{BlendMethod, DisposeMethod};
        let config = zenwebp::EncoderConfig::new_lossless();
        for layout in [
            zenwebp::PixelLayout::L8,
            zenwebp::PixelLayout::La8,
            zenwebp::PixelLayout::Rgb8,
            zenwebp::PixelLayout::Bgr8,
            zenwebp::PixelLayout::Rgba8,
            zenwebp::PixelLayout::Bgra8,
            zenwebp::PixelLayout::Argb8,
            zenwebp::PixelLayout::Yuv420,
        ] {
            let mut encoder = AnimationEncoder::new(2, 2, AnimationConfig::default()).unwrap();
            let pixels = pixels().into_vec::<u8>().unwrap();
            encoder
                .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 0, &config)
                .unwrap();
            assert!(encoder.add_frame(&[], layout, 10, &config).is_err());
            for (w, h, x, y) in [
                (1, 1, 1, 0),
                (1, 1, 0, 1),
                (2, 2, 2, 0),
                (2, 2, 0, u32::MAX - 1),
                (0, 1, 0, 0),
            ] {
                assert!(
                    encoder
                        .add_frame_advanced(
                            &pixels,
                            zenwebp::PixelLayout::Rgba8,
                            w,
                            h,
                            x,
                            y,
                            10,
                            &config,
                            DisposeMethod::None,
                            BlendMethod::Overwrite
                        )
                        .is_err()
                );
            }
            // A second frame keeps the output animated (one frame would be a
            // still); the first must be the pending frame, unchanged.
            encoder
                .add_frame(&pixels, zenwebp::PixelLayout::Rgba8, 10, &config)
                .unwrap();
            let output = encoder.finalize(10).unwrap();
            let mut decoder = AnimationDecoder::new(&output).unwrap();
            let first = decoder.next_frame().unwrap().unwrap();
            assert_eq!(first.data, pixels);
            assert_eq!(first.duration_ms, 10);
            assert_eq!(decoder.next_frame().unwrap().unwrap().data, pixels);
            assert!(decoder.next_frame().unwrap().is_none());
        }
    }
}
