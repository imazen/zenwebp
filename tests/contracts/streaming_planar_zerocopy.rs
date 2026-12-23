#![cfg(all(feature = "std", not(target_arch = "wasm32")))]
//! Comprehensive tests for:
//! - #123: Direct-to-sink VP8 & VP8L `push_decoder` (zero staging buffer, arbitrary
//!   stride + sentinel preservation, bounded `max_buffer_rows`, multi-band sinks,
//!   native streaming unlocks)
//! - 1b: Native `zenpixels 0.6` planar YUV420 (`YuvPlanes::as_planar_view` /
//!   `into_planar_buf`, `EncodeRequest::lossy_planar`, `RowEncoder::push_planar`
//!   and `push_strip`)
//! - Zero-copy & bandwise encode (`BGRA8`, `RGBX8`, `BGRX8`, arbitrary byte-stride
//!   `RGB8`, `GRAYF32_LINEAR`, multi-band `PixelView`, `encode_into`, bandwise
//!   `WebpRowEncoder` 0-bit parity across methods 0..=6)
//! - Zero-copy borrowed animation decode & scratch-reusing animation encode

use std::borrow::Cow;
use std::num::NonZeroU32;

use zencodec::decode::{
    AnimationFrameDecoder, Decode, DecodeJob, DecodePolicy, DecodeRowSink, DecoderConfig, RowStrip,
    SinkError, StreamingDecode,
};
use zencodec::encode::{
    AnimationFrameEncoder, EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, RowEncoder,
};
use zencodec::{OrientationHint, ResourceLimits, UnsupportedOperation};
use zenpixels::{
    AlphaMode, BandSizing, ChromaSiting, ColorSpace, MatrixCoefficients, PixelBuf, PixelFormat,
    PixelView, PixelViewMut, PlanarBuf, PlanarView, PlaneBuf, PlaneFormat, PlaneRole, PlaneView,
    RowAlign, SampleType, SignalRange, Strip,
};
use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};
use zenwebp::{EncodeRequest, LossyConfig, PixelLayout};

// ── Test helpers ─────────────────────────────────────────────────────────────

const SENTINEL: u8 = 0xA5;

fn make_rgba_pattern(w: u32, h: u32, with_alpha: bool) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 4;
            out[idx] = ((x * 23 + y * 7) & 0xff) as u8;
            out[idx + 1] = ((x * 11 + y * 29) & 0xff) as u8;
            out[idx + 2] = (((x * 37) ^ (y * 19)) & 0xff) as u8;
            out[idx + 3] = if !with_alpha {
                255
            } else if (x + y) % 7 == 0 {
                0
            } else if (x * 3 + y) % 5 == 0 {
                128
            } else {
                255
            };
        }
    }
    out
}

fn make_rgb_pattern(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 3;
            out[idx] = ((x * 17 + y * 13) & 0xff) as u8;
            out[idx + 1] = ((x * 5 + y * 31) & 0xff) as u8;
            out[idx + 2] = (((x * 41) ^ (y * 23)) & 0xff) as u8;
        }
    }
    out
}

/// Sink that enforces `max_buffer_rows`, fills padding bytes with `SENTINEL`,
/// verifies monotonic full coverage of `[0..height)`, and optionally hands back
/// multi-band `PixelBuf::new_banded` destinations with distinct band allocations.
struct SentinelSink {
    buf: Vec<u8>,
    banded_strips: Vec<PixelBuf>,
    width: u32,
    height: u32,
    stride: usize,
    extra_pad: usize,
    max_rows: u32,
    banded: bool,
    format: Option<PixelFormat>,
    delivered_rows: Vec<(u32, u32)>,
    fail_on_call: Option<usize>,
    bad_geometry_on_call: Option<usize>,
    bad_buf: Vec<u8>,
    calls: usize,
    finished: bool,
}

impl SentinelSink {
    fn new(extra_pad: usize, max_rows: u32, banded: bool) -> Self {
        Self {
            buf: Vec::new(),
            banded_strips: Vec::new(),
            width: 0,
            height: 0,
            stride: 0,
            extra_pad,
            max_rows,
            banded,
            format: None,
            delivered_rows: Vec::new(),
            fail_on_call: None,
            bad_geometry_on_call: None,
            bad_buf: Vec::new(),
            calls: 0,
            finished: false,
        }
    }

    fn verify_and_extract(&self) -> Vec<u8> {
        assert!(self.finished, "sink.finish() was not called");
        let fmt = self.format.as_ref().expect("begin not called");
        let bpp = fmt.layout().bytes_per_pixel();
        let row_bytes = self.width as usize * bpp;

        // Verify monotonic, contiguous full-frame coverage of [0..height).
        let mut expected_y = 0u32;
        for &(y, h) in &self.delivered_rows {
            assert_eq!(y, expected_y, "non-contiguous strip y");
            assert!(h > 0, "zero-height strip delivered");
            assert!(
                h <= self.max_rows,
                "strip height {h} exceeded max_buffer_rows {}",
                self.max_rows
            );
            expected_y += h;
        }
        assert_eq!(expected_y, self.height, "incomplete row coverage");

        let mut tight = Vec::with_capacity(row_bytes * self.height as usize);
        if self.banded {
            for pb in &self.banded_strips {
                for band in pb.bands() {
                    let bstride = band.stride_bytes();
                    let bbytes = band.as_bytes();
                    for r in 0..band.height() as usize {
                        let start = r * bstride;
                        tight.extend_from_slice(&bbytes[start..start + row_bytes]);
                        let pad_end = ((r + 1) * bstride).min(bbytes.len());
                        for (off, &byte) in bbytes[start + row_bytes..pad_end].iter().enumerate() {
                            assert_eq!(
                                byte, SENTINEL,
                                "banded padding clobbered at row {r} pad+{off}"
                            );
                        }
                    }
                }
            }
        } else {
            for r in 0..self.height as usize {
                let start = r * self.stride;
                tight.extend_from_slice(&self.buf[start..start + row_bytes]);
                let pad_end = ((r + 1) * self.stride).min(self.buf.len());
                for (off, &byte) in self.buf[start + row_bytes..pad_end].iter().enumerate() {
                    assert_eq!(
                        byte, SENTINEL,
                        "strided padding clobbered at row {r} pad+{off}"
                    );
                }
            }
            // Check trailing sentinel bytes past the last row.
            let tail_start = self.height as usize * self.stride;
            for (off, &byte) in self.buf[tail_start..].iter().enumerate() {
                assert_eq!(byte, SENTINEL, "trailing sentinel clobbered at +{off}");
            }
        }
        tight
    }
}

impl DecodeRowSink for SentinelSink {
    fn begin(&mut self, width: u32, height: u32, format: PixelFormat) -> Result<(), SinkError> {
        let row_bytes = width as usize * format.layout().bytes_per_pixel();
        self.width = width;
        self.height = height;
        self.stride = row_bytes + self.extra_pad;
        self.format = Some(format);
        self.delivered_rows.clear();
        self.banded_strips.clear();
        self.calls = 0;
        self.finished = false;
        if !self.banded {
            self.buf = vec![SENTINEL; self.stride * height as usize + 16];
        }
        Ok(())
    }

    fn max_buffer_rows(&self) -> NonZeroU32 {
        NonZeroU32::new(self.max_rows).unwrap()
    }

    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        let call = self.calls;
        self.calls += 1;
        if self.fail_on_call == Some(call) {
            return Err("synthetic sink error".into());
        }
        if self.bad_geometry_on_call == Some(call) {
            let fmt = self.format.as_ref().expect("begin must be called");
            let bad_w = (strip.width + 1).max(2);
            let bad_stride = bad_w as usize * fmt.layout().bytes_per_pixel();
            self.bad_buf = vec![0u8; bad_stride * strip.height as usize];
            return PixelViewMut::new(&mut self.bad_buf, bad_w, strip.height, bad_stride, fmt)
                .map_err(|e| Box::new(e) as SinkError);
        }

        self.delivered_rows.push((strip.y, strip.height));
        let fmt = self.format.as_ref().expect("begin must be called");
        assert_eq!(format, fmt);

        if self.banded {
            let band_rows = (strip.height / 2).max(1);
            let mut pb = PixelBuf::new_banded_aligned(
                strip.width,
                strip.height,
                fmt.clone(),
                RowAlign::Cache64,
                BandSizing::RowsPerBand(band_rows),
            )
            .map_err(|e| Box::new(e) as SinkError)?;
            for mut band in pb.bands_mut() {
                band.as_bytes_mut().fill(SENTINEL);
            }
            self.banded_strips.push(pb);
            Ok(self.banded_strips.last_mut().unwrap().as_view_mut())
        } else {
            let row_bytes = strip.width as usize * fmt.layout().bytes_per_pixel();
            let start = strip.y as usize * self.stride;
            // Deliberately trim trailing padding after the last row of the strip!
            let len = (strip.height as usize - 1) * self.stride + row_bytes;
            PixelViewMut::new(
                &mut self.buf[start..start + len],
                strip.width,
                strip.height,
                self.stride,
                fmt,
            )
            .map_err(|e| Box::new(e) as SinkError)
        }
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finished = true;
        Ok(())
    }
}

fn encode_test_webp(w: u32, h: u32, lossless: bool, with_alpha: bool) -> Vec<u8> {
    let cfg = if lossless {
        WebpEncoderConfig::lossless().with_method(1)
    } else {
        WebpEncoderConfig::lossy().with_quality(80.0).with_method(1)
    };
    if with_alpha {
        let px = make_rgba_pattern(w, h, true);
        let fmt = PixelFormat::RGBA8_SRGB;
        let view = PixelView::from_bytes(&px, w, h, &fmt).unwrap();
        cfg.job()
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap()
            .into_vec()
    } else {
        let px = make_rgb_pattern(w, h);
        let fmt = PixelFormat::RGB8_SRGB;
        let view = PixelView::from_bytes(&px, w, h, &fmt).unwrap();
        cfg.job()
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap()
            .into_vec()
    }
}

// ── 1. #123 Direct-to-sink VP8 & VP8L push_decoder & streaming unlocks ───────

#[test]
fn push_decoder_capability_is_advertised() {
    assert!(WebpDecoderConfig::capabilities().push_decoder());
}

#[test]
fn push_decoder_direct_vp8_and_vp8l_parity_and_sentinel_preservation() {
    let dims = [(1, 1), (17, 19), (19, 13), (33, 17), (64, 48)];
    let prefs: &[&[PixelFormat]] = &[
        &[],
        &[PixelFormat::RGB8_SRGB],
        &[PixelFormat::RGBA8_SRGB],
        &[PixelFormat::BGRA8_SRGB],
    ];

    for &(w, h) in &dims {
        for &(lossless, with_alpha) in &[(false, false), (false, true), (true, false), (true, true)]
        {
            let webp = encode_test_webp(w, h, lossless, with_alpha);
            for &pref in prefs {
                let expected = WebpDecoderConfig::new()
                    .job()
                    .decoder(Cow::Borrowed(&webp), pref)
                    .unwrap()
                    .decode()
                    .unwrap();
                let exp_bytes = expected.pixels().to_contiguous_bytes().unwrap();
                let exp_fmt = expected.pixels().format().clone();

                // Exercise packed, odd-padded (+1, +5), 64-byte padded, bounded max_rows,
                // and multi-band Cache64 sinks.
                for &(pad, max_rows, banded) in &[
                    (0usize, 16u32, false),
                    (1, 3, false),
                    (5, 1, false),
                    (64, 8, false),
                    (0, 5, true),
                ] {
                    let mut sink = SentinelSink::new(pad, max_rows, banded);
                    let out_info = WebpDecoderConfig::new()
                        .job()
                        .push_decoder(Cow::Borrowed(&webp), &mut sink, pref)
                        .unwrap();
                    assert_eq!(out_info.width, w);
                    assert_eq!(out_info.height, h);
                    assert_eq!(out_info.native_format, exp_fmt);
                    let got = sink.verify_and_extract();
                    assert_eq!(
                        got,
                        exp_bytes.as_ref(),
                        "0-bit mismatch for {w}x{h} lossless={lossless} alpha={with_alpha} pref={pref:?} pad={pad} max_rows={max_rows} banded={banded}"
                    );
                    if !with_alpha && exp_fmt.layout().bytes_per_pixel() == 4 {
                        for (i, px) in got.as_chunks::<4>().0.iter().enumerate() {
                            assert_eq!(px[3], 255, "opaque alpha byte not 255 at pixel {i}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn push_decoder_propagates_sink_errors_and_rejects_bad_geometry() {
    for &lossless in &[false, true] {
        let webp = encode_test_webp(33, 35, lossless, true);

        let mut fail_sink = SentinelSink::new(4, 8, false);
        fail_sink.fail_on_call = Some(1);
        let err = WebpDecoderConfig::new()
            .job()
            .push_decoder(Cow::Borrowed(&webp), &mut fail_sink, &[])
            .unwrap_err();
        assert!(
            format!("{err}").contains("synthetic sink error"),
            "unexpected error for lossless={lossless}: {err}"
        );

        let mut bad_geo = SentinelSink::new(0, 8, false);
        bad_geo.bad_geometry_on_call = Some(0);
        let err = WebpDecoderConfig::new()
            .job()
            .push_decoder(Cow::Borrowed(&webp), &mut bad_geo, &[])
            .unwrap_err();
        assert!(
            format!("{err}").contains("geometry or descriptor"),
            "unexpected geometry error for lossless={lossless}: {err}"
        );
    }
}

#[test]
fn streaming_decoder_unlocked_for_bgra_policy_pulse_and_upright_orientation() {
    let webp = encode_test_webp(48, 50, false, false);
    let expected = WebpDecoderConfig::new()
        .job()
        .decoder(Cow::Borrowed(&webp), &[PixelFormat::BGRA8_SRGB])
        .unwrap()
        .decode()
        .unwrap();
    let exp_bytes = expected.pixels().to_contiguous_bytes().unwrap();

    // Streaming with preferred BGRA8, DecodePolicy, OrientationHint::Correct,
    // and generous max_memory_bytes must run native multi-strip streaming (not single Full batch).
    let mut job = WebpDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Correct)
        .with_limits(ResourceLimits::none().with_max_memory(16 * 1024 * 1024));
    job.try_set_policy(DecodePolicy::none().with_allow_exif(false))
        .unwrap();

    let mut stream = job
        .streaming_decoder(Cow::Borrowed(&webp), &[PixelFormat::BGRA8_SRGB])
        .unwrap();
    let mut batches = 0usize;
    let mut collected = Vec::new();
    let mut next_y = 0u32;
    while let Some((y, strip)) = stream.next_batch().unwrap() {
        assert_eq!(y, next_y);
        assert_eq!(strip.format(), expected.pixels().format());
        next_y += strip.height();
        collected.extend_from_slice(&strip.to_contiguous_bytes().unwrap());
        batches += 1;
    }
    assert_eq!(next_y, 50);
    assert!(batches >= 3, "expected native strip batches, got {batches}");
    assert_eq!(collected, exp_bytes.as_ref());
}

#[test]
fn output_info_decode_streaming_push_agree_with_stripped_icc_and_bgra() {
    // Encode with a Display P3 ICC profile so stripping ICC under DecodePolicy
    // derives primaries/transfer consistently across all 4 entry points.
    let px = make_rgb_pattern(32, 32);
    let p3_fmt = PixelFormat::RGB8_DISPLAY_P3;
    let view = PixelView::from_bytes(&px, 32, 32, &p3_fmt).unwrap();
    let webp = WebpEncoderConfig::lossy()
        .with_quality(80.0)
        .job()
        .encoder()
        .unwrap()
        .encode(view)
        .unwrap()
        .into_vec();

    let policy = DecodePolicy::none().with_allow_icc(false);
    let pref = [PixelFormat::BGRA8_SRGB];

    let mut job_info = WebpDecoderConfig::new().job().with_preferred(&pref);
    job_info.try_set_policy(policy).unwrap();
    let oi = job_info.output_info(&webp).unwrap();

    let mut job_dec = WebpDecoderConfig::new().job();
    job_dec.try_set_policy(policy).unwrap();
    let dec = job_dec
        .decoder(Cow::Borrowed(&webp), &pref)
        .unwrap()
        .decode()
        .unwrap();

    let mut job_stream = WebpDecoderConfig::new().job();
    job_stream.try_set_policy(policy).unwrap();
    let mut stream = job_stream
        .streaming_decoder(Cow::Borrowed(&webp), &pref)
        .unwrap();
    let (_, first_strip) = stream.next_batch().unwrap().unwrap();
    let stream_fmt = first_strip.format().clone();

    let mut job_push = WebpDecoderConfig::new().job();
    job_push.try_set_policy(policy).unwrap();
    let mut sink = SentinelSink::new(8, 16, false);
    let push_info = job_push
        .push_decoder(Cow::Borrowed(&webp), &mut sink, &pref)
        .unwrap();

    assert_eq!(oi.native_format, *dec.pixels().format());
    assert_eq!(stream_fmt, *dec.pixels().format());
    assert_eq!(push_info.native_format, *dec.pixels().format());
    assert_eq!(
        sink.verify_and_extract(),
        dec.pixels().to_contiguous_bytes().unwrap().as_ref()
    );
}

// ── 2. 1b Native zenpixels 0.6 planar YUV420 ─────────────────────────────────

#[test]
fn yuv_planes_as_planar_view_and_into_planar_buf_aligned_and_odd() {
    for &(w, h) in &[(32u32, 32u32), (17, 19), (33, 17)] {
        let webp = encode_test_webp(w, h, false, false);
        let yuv = zenwebp::oneshot::decode_yuv420(&webp).unwrap();
        assert_eq!((yuv.y_width, yuv.y_height), (w, h));
        let y_ptr = yuv.y.as_ptr();
        let u_ptr = yuv.u.as_ptr();
        let v_ptr = yuv.v.as_ptr();

        let view = yuv.as_planar_view().unwrap();
        assert_eq!((view.width(), view.height()), (w, h));
        assert_eq!(view.chroma_siting(), ChromaSiting::Center);
        assert_eq!(view.matrix_coefficients(), Some(MatrixCoefficients::BT601));
        assert_eq!(view.effective_range(), Some(SignalRange::Narrow));

        let (yv, cbv, crv, av) = view.ycbcra_planes().expect("3-plane YCbCr");
        assert!(av.is_none());
        // Zero-copy borrow directly into YuvPlanes buffers!
        assert_eq!(yv.as_strided().unwrap().0.as_ptr(), y_ptr);
        assert_eq!(cbv.as_strided().unwrap().0.as_ptr(), u_ptr);
        assert_eq!(crv.as_strided().unwrap().0.as_ptr(), v_ptr);
        assert_eq!(yv.size(), (w, h));
        assert_eq!(cbv.size(), (w.div_ceil(2), h.div_ceil(2)));
        assert_eq!(crv.size(), (w.div_ceil(2), h.div_ceil(2)));

        let expected_y = yuv.y.clone();
        let expected_u = yuv.u.clone();
        let expected_v = yuv.v.clone();

        let buf = yuv.into_planar_buf().unwrap();
        assert_eq!((buf.width(), buf.height()), (w, h));
        let bview = buf.as_view();
        let (by, bu, bv, ba) = bview.ycbcra_planes().unwrap();
        assert!(ba.is_none());
        assert_eq!(by.as_strided().unwrap().0.as_ptr(), y_ptr);
        assert_eq!(bu.as_strided().unwrap().0.as_ptr(), u_ptr);
        assert_eq!(bv.as_strided().unwrap().0.as_ptr(), v_ptr);
        for r in 0..h {
            assert_eq!(
                by.row(r),
                &expected_y[r as usize * w as usize..(r as usize + 1) * w as usize]
            );
        }
        let uv_w = w.div_ceil(2) as usize;
        for r in 0..h.div_ceil(2) {
            assert_eq!(
                bu.row(r),
                &expected_u[r as usize * uv_w..(r as usize + 1) * uv_w]
            );
            assert_eq!(
                bv.row(r),
                &expected_v[r as usize * uv_w..(r as usize + 1) * uv_w]
            );
        }
    }
}

fn make_planar_buf(w: u32, h: u32, with_alpha: bool) -> PlanarBuf {
    let uv_w = w.div_ceil(2);
    let uv_h = h.div_ceil(2);
    let y_data: Vec<u8> = (0..h as usize)
        .flat_map(|y| (0..w as usize).map(move |x| (16 + ((x * 5 + y * 9) % 219)) as u8))
        .collect();
    let u_data: Vec<u8> = (0..uv_h as usize)
        .flat_map(|y| (0..uv_w as usize).map(move |x| (16 + ((x * 13 + y * 7) % 224)) as u8))
        .collect();
    let v_data: Vec<u8> = (0..uv_h as usize)
        .flat_map(|y| (0..uv_w as usize).map(move |x| (16 + (((x * 11) ^ (y * 17)) % 224)) as u8))
        .collect();

    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
    let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();

    let y_plane = PlaneBuf::from_samples(y_data, w, h, y_fmt).unwrap();
    let cb_plane = PlaneBuf::from_samples(u_data, uv_w, uv_h, u_fmt).unwrap();
    let cr_plane = PlaneBuf::from_samples(v_data, uv_w, uv_h, v_fmt).unwrap();

    let mut planes = vec![y_plane, cb_plane, cr_plane];
    if with_alpha {
        let a_data: Vec<u8> = (0..h as usize)
            .flat_map(|y| (0..w as usize).map(move |x| if (x + y) % 5 == 0 { 96 } else { 255 }))
            .collect();
        let a_fmt = PlaneFormat::new(PlaneRole::Alpha, SampleType::U8);
        planes.push(PlaneBuf::from_samples(a_data, w, h, a_fmt).unwrap());
    }

    let mut buf = PlanarBuf::new_with_crop_origin(w, h, (0, 0), ChromaSiting::Center, planes)
        .unwrap()
        .with_matrix_coefficients(MatrixCoefficients::BT601)
        .with_range_override(SignalRange::Narrow);
    if with_alpha {
        buf = buf.with_color(ColorSpace::SRGB_ALPHA);
    }
    buf
}

#[test]
fn lossy_planar_and_push_planar_match_bit_for_bit_3plane_and_4plane() {
    for &(w, h, strip_heights) in &[
        (32u32, 32u32, &[4u32, 6, 6, 16][..]),
        (17u32, 19u32, &[6u32, 8, 5][..]),
    ] {
        for &with_alpha in &[false, true] {
            let pbuf = make_planar_buf(w, h, with_alpha);
            let cfg = LossyConfig::new().with_quality(82.0).with_method(2);
            let oneshot = EncodeRequest::lossy_planar(&cfg, pbuf.as_view())
                .encode()
                .unwrap();

            // Decode and verify dimensions & alpha presence.
            let (rgba, dw, dh) = zenwebp::oneshot::decode_rgba(&oneshot).unwrap();
            assert_eq!((dw, dh), (w, h));
            if with_alpha {
                assert!(
                    rgba.as_chunks::<4>().0.iter().any(|p| p[3] < 200),
                    "expected non-opaque alpha in 4-plane YUVA420 roundtrip"
                );
            }

            // Now encode via RowEncoder::push_planar and push_strip(Strip::Planar).
            for &via_strip in &[false, true] {
                let decl_fmt = if with_alpha {
                    PixelFormat::RGBA8_SRGB
                } else {
                    PixelFormat::RGB8_SRGB
                };
                let decl = EncodeDeclaration::new(w, h, decl_fmt);
                let mut row_enc = WebpEncoderConfig::lossy()
                    .with_quality(82.0)
                    .with_method(2)
                    .job()
                    .row_encoder(&decl)
                    .unwrap();

                let pv = pbuf.as_view();
                let mut y_off = 0u32;
                for &sh in strip_heights {
                    let sub = pv.sub_rows(y_off, sh).unwrap();
                    if via_strip {
                        row_enc.push_strip(Strip::Planar(sub)).unwrap();
                    } else {
                        row_enc.push_planar(sub).unwrap();
                    }
                    y_off += sh;
                }
                assert_eq!(y_off, h);
                let streamed = row_enc.finish().unwrap().into_vec();
                assert_eq!(
                    streamed, oneshot,
                    "push_planar (via_strip={via_strip}) must be 0-bit identical to EncodeRequest::lossy_planar for {w}x{h} alpha={with_alpha}"
                );
            }
        }
    }
}

#[test]
fn lossy_planar_and_push_planar_reject_invalid_inputs() {
    let w = 16u32;
    let h = 16u32;
    let uv_w = 8u32;
    let uv_h = 8u32;
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
    let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();
    let a_fmt = PlaneFormat::new(PlaneRole::Alpha, SampleType::U8);

    let y = PlaneBuf::from_samples(vec![128u8; 256], w, h, y_fmt).unwrap();
    let u = PlaneBuf::from_samples(vec![128u8; 64], uv_w, uv_h, u_fmt).unwrap();
    let v = PlaneBuf::from_samples(vec![128u8; 64], uv_w, uv_h, v_fmt).unwrap();
    let cfg = LossyConfig::new();

    // 1. BT.709 matrix rejected
    let bt709 = PlanarBuf::new_with_crop_origin(
        w,
        h,
        (0, 0),
        ChromaSiting::Center,
        vec![y.clone(), u.clone(), v.clone()],
    )
    .unwrap()
    .with_matrix_coefficients(MatrixCoefficients::BT709)
    .with_range_override(SignalRange::Narrow);
    assert!(
        EncodeRequest::lossy_planar(&cfg, bt709.as_view())
            .encode()
            .is_err()
    );

    // 2. Full signal range rejected
    let full_range = PlanarBuf::new_with_crop_origin(
        w,
        h,
        (0, 0),
        ChromaSiting::Center,
        vec![y.clone(), u.clone(), v.clone()],
    )
    .unwrap()
    .with_matrix_coefficients(MatrixCoefficients::BT601)
    .with_range_override(SignalRange::Full);
    assert!(
        EncodeRequest::lossy_planar(&cfg, full_range.as_view())
            .encode()
            .is_err()
    );

    // 3. Odd crop_origin rejected
    let valid_for_crop = make_planar_buf(16, 16, false);
    let odd_origin = valid_for_crop
        .as_view()
        .crop(zenpixels::PixelRect::new(1, 0, 14, 16))
        .unwrap();
    assert_eq!(odd_origin.crop_origin(), (1, 0));
    assert!(
        EncodeRequest::lossy_planar(&cfg, odd_origin)
            .encode()
            .is_err()
    );

    // 4. Premultiplied alpha rejected
    let a = PlaneBuf::from_samples(vec![200u8; 256], w, h, a_fmt).unwrap();
    let premul =
        PlanarBuf::new_with_crop_origin(w, h, (0, 0), ChromaSiting::Center, vec![y, u, v, a])
            .unwrap()
            .with_matrix_coefficients(MatrixCoefficients::BT601)
            .with_range_override(SignalRange::Narrow)
            .with_color(ColorSpace::SRGB.with_alpha(AlphaMode::Premultiplied));
    assert!(
        EncodeRequest::lossy_planar(&cfg, premul.as_view())
            .encode()
            .is_err()
    );

    // 5. Lossless RowEncoder rejects push_planar with UnsupportedOperation::PixelFormat
    let valid = make_planar_buf(16, 16, false);
    let decl = EncodeDeclaration::new(16, 16, PixelFormat::RGB8_SRGB);
    let mut ll_enc = WebpEncoderConfig::lossless()
        .job()
        .row_encoder(&decl)
        .unwrap();
    let err = ll_enc.push_planar(valid.as_view()).unwrap_err();
    assert_eq!(
        zencodec::find_cause::<UnsupportedOperation>(err.error()),
        Some(&UnsupportedOperation::PixelFormat)
    );

    // 6. Non-final odd strip height rejected by push_planar
    let mut lossy_enc = WebpEncoderConfig::lossy().job().row_encoder(&decl).unwrap();
    let odd_strip = valid.as_view().sub_rows(0, 4).unwrap();
    // Sub-row 0..3 has height 3 (non-final odd)
    let yv = odd_strip.ycbcr_planes().unwrap();
    let y3 = PlaneView::from_bytes(&yv.0.as_strided().unwrap().0[..16 * 3], 16, 3, y_fmt).unwrap();
    let u2 = PlaneView::from_bytes(&yv.1.as_strided().unwrap().0[..8 * 2], 8, 2, u_fmt).unwrap();
    let v2 = PlaneView::from_bytes(&yv.2.as_strided().unwrap().0[..8 * 2], 8, 2, v_fmt).unwrap();
    let odd_pv =
        PlanarView::new_with_crop_origin(16, 3, (0, 0), ChromaSiting::Center, &[y3, u2, v2])
            .unwrap()
            .with_matrix_coefficients(MatrixCoefficients::BT601)
            .with_range_override(SignalRange::Narrow);
    assert!(lossy_enc.push_planar(odd_pv).is_err());

    // 7. Mixing push_rows and push_planar rejected
    let mut mix_enc = WebpEncoderConfig::lossy().job().row_encoder(&decl).unwrap();
    mix_enc
        .push_planar(valid.as_view().sub_rows(0, 4).unwrap())
        .unwrap();
    let rgb_row = make_rgb_pattern(16, 4);
    let rgb_fmt = PixelFormat::RGB8_SRGB;
    assert!(
        mix_enc
            .push_rows(PixelView::from_bytes(&rgb_row, 16, 4, &rgb_fmt).unwrap())
            .is_err()
    );
}

#[test]
fn lossy_planar_accepts_strided_and_banded_planes() {
    let w = 20u32;
    let h = 18u32;
    let pbuf = make_planar_buf(w, h, false);
    let cfg = LossyConfig::new().with_quality(80.0);
    let expected = EncodeRequest::lossy_planar(&cfg, pbuf.as_view())
        .encode()
        .unwrap();

    // Strided PlanarView with padded strides on every plane.
    let (yv, cbv, crv, _) = pbuf.as_view().ycbcra_planes().unwrap();
    let y_fmt = PlaneFormat::new(PlaneRole::Y, SampleType::U8);
    let u_fmt = PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling_420();
    let v_fmt = PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling_420();

    let y_stride = w as usize + 13;
    let uv_w = w.div_ceil(2) as usize;
    let uv_h = h.div_ceil(2) as usize;
    let uv_stride = uv_w + 9;
    let mut y_pad = vec![SENTINEL; y_stride * h as usize];
    let mut u_pad = vec![SENTINEL; uv_stride * uv_h];
    let mut v_pad = vec![SENTINEL; uv_stride * uv_h];
    for r in 0..h as usize {
        y_pad[r * y_stride..r * y_stride + w as usize].copy_from_slice(yv.row(r as u32));
    }
    for r in 0..uv_h {
        u_pad[r * uv_stride..r * uv_stride + uv_w].copy_from_slice(cbv.row(r as u32));
        v_pad[r * uv_stride..r * uv_stride + uv_w].copy_from_slice(crv.row(r as u32));
    }
    let yp = PlaneView::new(&y_pad, w, h, y_stride, y_fmt).unwrap();
    let up = PlaneView::new(&u_pad, uv_w as u32, uv_h as u32, uv_stride, u_fmt).unwrap();
    let vp = PlaneView::new(&v_pad, uv_w as u32, uv_h as u32, uv_stride, v_fmt).unwrap();
    let strided_pv =
        PlanarView::new_with_crop_origin(w, h, (0, 0), ChromaSiting::Center, &[yp, up, vp])
            .unwrap()
            .with_matrix_coefficients(MatrixCoefficients::BT601)
            .with_range_override(SignalRange::Narrow);
    let got_strided = EncodeRequest::lossy_planar(&cfg, strided_pv)
        .encode()
        .unwrap();
    assert_eq!(got_strided, expected);

    // Co-banded PlanarBuf (PlanarBuf::new_banded)
    let mut banded =
        PlanarBuf::new_banded(w, h, &[y_fmt, u_fmt, v_fmt], BandSizing::RowsPerBand(6))
            .unwrap()
            .with_matrix_coefficients(MatrixCoefficients::BT601)
            .with_range_override(SignalRange::Narrow);
    assert!(banded.is_banded());
    {
        let mut pvm = banded.as_view_mut();
        let ps = pvm.planes_mut();
        for r in 0..h {
            ps[0].row_mut(r).copy_from_slice(yv.row(r));
        }
        for r in 0..uv_h as u32 {
            ps[1].row_mut(r).copy_from_slice(cbv.row(r));
            ps[2].row_mut(r).copy_from_slice(crv.row(r));
        }
    }
    let got_banded = EncodeRequest::lossy_planar(&cfg, banded.as_view())
        .encode()
        .unwrap();
    assert_eq!(got_banded, expected);
}

// ── 3. Zero-copy & bandwise encode + encode_into ─────────────────────────────

#[test]
fn encode_into_preserves_prefix_and_truncates_on_error() {
    let px = make_rgb_pattern(32, 24);
    let fmt = PixelFormat::RGB8_SRGB;
    let view = PixelView::from_bytes(&px, 32, 24, &fmt).unwrap();

    // Native EncodeRequest::encode_into
    let cfg = LossyConfig::new().with_quality(75.0);
    let expected = EncodeRequest::lossy(&cfg, &px, PixelLayout::Rgb8, 32, 24)
        .encode()
        .unwrap();
    let mut buf = b"PREFIX:".to_vec();
    EncodeRequest::lossy(&cfg, &px, PixelLayout::Rgb8, 32, 24)
        .encode_into(&mut buf)
        .unwrap();
    assert_eq!(&buf[..7], b"PREFIX:");
    assert_eq!(&buf[7..], expected.as_slice());

    // Error truncates back to prefix
    let mut err_buf = b"KEEP".to_vec();
    assert!(
        EncodeRequest::lossy(&cfg, &px, PixelLayout::Rgb8, 0, 24)
            .encode_into(&mut err_buf)
            .is_err()
    );
    assert_eq!(err_buf, b"KEEP");

    // Adapter WebpEncoder::encode_into
    let exp_z = WebpEncoderConfig::lossy()
        .with_quality(75.0)
        .job()
        .encoder()
        .unwrap()
        .encode(view.clone())
        .unwrap()
        .into_vec();
    let mut zbuf = b"HDR".to_vec();
    let written = WebpEncoderConfig::lossy()
        .with_quality(75.0)
        .job()
        .encoder()
        .unwrap()
        .encode_into(view.clone(), &mut zbuf)
        .unwrap();
    assert_eq!(written, exp_z.len());
    assert_eq!(&zbuf[..3], b"HDR");
    assert_eq!(&zbuf[3..], exp_z.as_slice());

    // Output size limit truncates back to prefix
    let mut lim_buf = b"KEEP2".to_vec();
    assert!(
        WebpEncoderConfig::lossy()
            .with_quality(75.0)
            .job()
            .with_limits(ResourceLimits::none().with_max_output(10))
            .encoder()
            .unwrap()
            .encode_into(view, &mut lim_buf)
            .is_err()
    );
    assert_eq!(lim_buf, b"KEEP2");
}

#[test]
fn zero_copy_strided_rgbx_bgrx_bgra_and_banded_match_tight_bit_for_bit() {
    let (w, h) = (37u32, 29u32);
    let rgb = make_rgb_pattern(w, h);
    let rgba = make_rgba_pattern(w, h, true);
    let bgra: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    // Put non-255 garbage into byte 3 of RGBX8 and BGRX8 to prove force_opaque ignores it!
    let rgbx: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], (i * 73 % 251) as u8])
        .collect();
    let bgrx: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[2], p[1], p[0], (i * 97 % 251) as u8])
        .collect();

    // Cache64-aligned RGB8: row_bytes = 111, stride = 128 (128 % 3 != 0!)
    let mut rgb_c64 =
        PixelBuf::new_aligned(w, h, PixelFormat::RGB8_SRGB, RowAlign::Cache64).unwrap();
    {
        let mut vm = rgb_c64.as_view_mut();
        for y in 0..h {
            vm.row_mut(y).copy_from_slice(
                &rgb[y as usize * w as usize * 3..(y as usize + 1) * w as usize * 3],
            );
        }
    }

    // Multi-band RGB8 & BGRA8 buffers (BandSizing::RowsPerBand(7) + Cache64 stride)
    let mut banded_rgb = PixelBuf::new_banded_aligned(
        w,
        h,
        PixelFormat::RGB8_SRGB,
        RowAlign::Cache64,
        BandSizing::RowsPerBand(7),
    )
    .unwrap();
    assert!(banded_rgb.as_strided().is_none());
    {
        let mut vm = banded_rgb.as_view_mut();
        for y in 0..h {
            vm.row_mut(y).copy_from_slice(
                &rgb[y as usize * w as usize * 3..(y as usize + 1) * w as usize * 3],
            );
        }
    }

    let mut banded_bgra = PixelBuf::new_banded_aligned(
        w,
        h,
        PixelFormat::BGRA8_SRGB,
        RowAlign::Cache64,
        BandSizing::RowsPerBand(9),
    )
    .unwrap();
    assert!(banded_bgra.as_strided().is_none());
    {
        let mut vm = banded_bgra.as_view_mut();
        for y in 0..h {
            vm.row_mut(y).copy_from_slice(
                &bgra[y as usize * w as usize * 4..(y as usize + 1) * w as usize * 4],
            );
        }
    }

    for &lossless in &[false, true] {
        for &method in &[0u8, 1, 4] {
            let cfg = if lossless {
                WebpEncoderConfig::lossless().with_method(method)
            } else {
                WebpEncoderConfig::lossy()
                    .with_quality(78.0)
                    .with_method(method)
            };
            let enc = |view: PixelView<'_>| {
                cfg.clone()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(view)
                    .unwrap()
                    .into_vec()
            };

            let ref_rgb = enc(PixelView::from_bytes(&rgb, w, h, &PixelFormat::RGB8_SRGB).unwrap());
            let got_c64 = enc(rgb_c64.as_view());
            let got_rgbx =
                enc(PixelView::from_bytes(&rgbx, w, h, &PixelFormat::RGBX8_SRGB).unwrap());
            let got_bgrx =
                enc(PixelView::from_bytes(&bgrx, w, h, &PixelFormat::BGRX8_SRGB).unwrap());
            let got_banded_rgb = enc(banded_rgb.as_view());

            assert_eq!(
                got_c64, ref_rgb,
                "Cache64 RGB8 mismatch ll={lossless} m={method}"
            );
            assert_eq!(got_rgbx, ref_rgb, "RGBX8 mismatch ll={lossless} m={method}");
            assert_eq!(got_bgrx, ref_rgb, "BGRX8 mismatch ll={lossless} m={method}");
            assert_eq!(
                got_banded_rgb, ref_rgb,
                "banded RGB8 mismatch ll={lossless} m={method}"
            );

            let ref_rgba =
                enc(PixelView::from_bytes(&rgba, w, h, &PixelFormat::RGBA8_SRGB).unwrap());
            let got_bgra =
                enc(PixelView::from_bytes(&bgra, w, h, &PixelFormat::BGRA8_SRGB).unwrap());
            let got_banded_bgra = enc(banded_bgra.as_view());
            assert_eq!(
                got_bgra, ref_rgba,
                "BGRA8 mismatch ll={lossless} m={method}"
            );
            assert_eq!(
                got_banded_bgra, ref_rgba,
                "banded BGRA8 mismatch ll={lossless} m={method}"
            );
        }
    }
}

#[test]
fn row_encoder_bandwise_0bit_parity_across_methods_formats_and_odd_strips() {
    let dims = [(32u32, 32u32), (17, 19), (19, 13)];
    let strip_plans: &[&[u32]] = &[&[1], &[3], &[5], &[16], &[1, 4, 3, 2, 9]];

    for &(w, h) in &dims {
        let rgb = make_rgb_pattern(w, h);
        let rgba = make_rgba_pattern(w, h, true);
        let bgra: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[2], p[1], p[0], p[3]])
            .collect();
        let rgbx: Vec<u8> = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1], p[2], (i * 53 % 251) as u8])
            .collect();
        let gray: Vec<u8> = (0..w as usize * h as usize)
            .map(|i| ((i * 19 + 7) & 0xff) as u8)
            .collect();
        let graya: Vec<u8> = (0..w as usize * h as usize)
            .flat_map(|i| {
                [
                    ((i * 19 + 7) & 0xff) as u8,
                    if i % 6 == 0 { 0 } else { 200 },
                ]
            })
            .collect();
        let gray_f32: Vec<u8> = gray
            .iter()
            .flat_map(|&g| (g as f32 / 255.0).to_ne_bytes())
            .collect();
        let rgba_f32: Vec<u8> = rgba
            .iter()
            .flat_map(|&v| (v as f32 / 255.0).to_ne_bytes())
            .collect();

        let cases: &[(&str, PixelFormat, &[u8])] = &[
            ("rgb8", PixelFormat::RGB8_SRGB, &rgb),
            ("rgba8", PixelFormat::RGBA8_SRGB, &rgba),
            ("bgra8", PixelFormat::BGRA8_SRGB, &bgra),
            ("rgbx8", PixelFormat::RGBX8_SRGB, &rgbx),
            ("gray8", PixelFormat::GRAY8_SRGB, &gray),
            ("graya8", PixelFormat::GRAYA8_SRGB, &graya),
            ("grayf32", PixelFormat::GRAYF32_LINEAR, &gray_f32),
            ("rgbaf32", PixelFormat::RGBAF32_LINEAR, &rgba_f32),
        ];

        for &(name, ref fmt, data) in cases {
            let full_view = PixelView::from_bytes(data, w, h, fmt).unwrap();
            for &(lossless, method) in &[(false, 0u8), (false, 1), (false, 4), (true, 0), (true, 2)]
            {
                let cfg = if lossless {
                    WebpEncoderConfig::lossless().with_method(method)
                } else {
                    WebpEncoderConfig::lossy()
                        .with_quality(80.0)
                        .with_method(method)
                };
                let oneshot = cfg
                    .clone()
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(full_view.clone())
                    .unwrap()
                    .into_vec();

                for &plan in strip_plans {
                    let decl = EncodeDeclaration::new(w, h, fmt.clone());
                    let mut renc = cfg.clone().job().row_encoder(&decl).unwrap();
                    let mut y = 0u32;
                    let mut pi = 0usize;
                    while y < h {
                        let sh = plan[pi % plan.len()].min(h - y);
                        pi += 1;
                        let sub = full_view.sub_rows(y, sh).unwrap();
                        renc.push_rows(sub).unwrap();
                        y += sh;
                    }
                    let streamed = renc.finish().unwrap().into_vec();
                    assert_eq!(
                        streamed, oneshot,
                        "row_encoder mismatch for {w}x{h} {name} ll={lossless} m={method} plan={plan:?}"
                    );
                }
            }
        }
    }
}

// ── 4. Animation zero-copy decode & scratch-reusing padded encode ────────────

#[test]
fn animation_zero_copy_borrowed_decode_and_padded_encode_parity() {
    let (w, h) = (32u32, 24u32);
    let dur = zencodec::animation::FrameDuration::from_millis(40);

    // Encode tight animation vs padded-stride animation (reusing pack_scratch across 4 frames).
    let mut enc_tight = WebpEncoderConfig::lossy()
        .with_quality(80.0)
        .job()
        .animation_frame_encoder()
        .unwrap();
    let mut enc_padded = WebpEncoderConfig::lossy()
        .with_quality(80.0)
        .job()
        .animation_frame_encoder()
        .unwrap();

    let rgba_fmt = PixelFormat::RGBA8_SRGB;
    let pad_stride = w as usize * 4 + 28;
    for f in 0..4u32 {
        let mut px = make_rgba_pattern(w, h, true);
        for b in px.iter_mut().step_by(17) {
            *b = b.wrapping_add((f * 41) as u8);
        }
        let tight_view = PixelView::from_bytes(&px, w, h, &rgba_fmt).unwrap();
        enc_tight.push_frame(tight_view, dur, None).unwrap();

        let mut padded = vec![SENTINEL; pad_stride * h as usize];
        for r in 0..h as usize {
            padded[r * pad_stride..r * pad_stride + w as usize * 4]
                .copy_from_slice(&px[r * w as usize * 4..(r + 1) * w as usize * 4]);
        }
        let padded_view = PixelView::new(&padded, w, h, pad_stride, &rgba_fmt).unwrap();
        enc_padded.push_frame(padded_view, dur, None).unwrap();
    }
    let tight_anim = enc_tight.finish(None).unwrap().into_vec();
    let padded_anim = enc_padded.finish(None).unwrap().into_vec();
    assert_eq!(
        padded_anim, tight_anim,
        "padded animation encode must match tight bit-for-bit"
    );

    // Compare render_next_frame (zero-copy borrow), render_next_frame_owned, and render_next_frame_to_sink.
    let mut dec_borrow = WebpDecoderConfig::new()
        .job()
        .animation_frame_decoder(Cow::Borrowed(&tight_anim), &[])
        .unwrap();
    let mut dec_owned = WebpDecoderConfig::new()
        .job()
        .animation_frame_decoder(Cow::Borrowed(&tight_anim), &[])
        .unwrap();
    let mut dec_sink = WebpDecoderConfig::new()
        .job()
        .animation_frame_decoder(Cow::Borrowed(&tight_anim), &[])
        .unwrap();

    let mut frame_count = 0usize;
    loop {
        let fb = dec_borrow.render_next_frame(None).unwrap();
        let fo = dec_owned.render_next_frame_owned(None).unwrap();
        let mut sink = SentinelSink::new(12, 8, false);
        let fs = dec_sink.render_next_frame_to_sink(None, &mut sink).unwrap();
        match (fb, fo, fs) {
            (Some(b), Some(o), Some(_info)) => {
                assert_eq!(b.frame_index(), o.frame_index());
                assert_eq!(b.duration(), o.duration());
                let bb = b.pixels().to_contiguous_bytes().unwrap();
                let ob = o.pixels().to_contiguous_bytes().unwrap();
                let sb = sink.verify_and_extract();
                assert_eq!(bb.as_ref(), ob.as_ref());
                assert_eq!(sb, ob.as_ref());
                frame_count += 1;
            }
            (None, None, None) => break,
            _ => panic!("animation decoder frame count mismatch"),
        }
    }
    assert_eq!(frame_count, 4);

    // Also test BGRA8 preferred animation decode (non-direct fallback path).
    let mut dec_bgra = WebpDecoderConfig::new()
        .job()
        .animation_frame_decoder(Cow::Borrowed(&tight_anim), &[PixelFormat::BGRA8_SRGB])
        .unwrap();
    let mut bgra_frames = 0usize;
    while let Some(frame) = dec_bgra.render_next_frame(None).unwrap() {
        assert_eq!(
            frame.pixels().format().layout(),
            zenpixels::SampleLayout::BGRA8
        );
        bgra_frames += 1;
    }
    assert_eq!(bgra_frames, 4);
}
