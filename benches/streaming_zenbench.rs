#![cfg(not(target_arch = "wasm32"))]
//! Benchmarks for streaming, push-decode, strided/zero-copy encode, and animation paths.
//!
//! Run with: `cargo bench --bench streaming_zenbench`

use std::borrow::Cow;
use std::time::Duration;
use zenbench::black_box;
use zencodec::decode::{
    AnimationFrameDecoder, Decode, DecodeJob, DecodeRowSink, DecoderConfig, RowStrip, SinkError,
    StreamingDecode,
};
use zencodec::encode::{
    AnimationFrameEncoder, EncodeDeclaration, EncodeJob, Encoder, EncoderConfig, RowEncoder,
};
use zenpixels::{PixelBuf, PixelFormat, PixelView, PixelViewMut, RowAlign};
use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};

struct StridedSink {
    buf: Vec<u8>,
    stride: usize,
    extra_pad: usize,
    format: Option<PixelFormat>,
}

impl StridedSink {
    fn new(extra_pad: usize) -> Self {
        Self {
            buf: Vec::new(),
            stride: 0,
            extra_pad,
            format: None,
        }
    }
}

impl DecodeRowSink for StridedSink {
    fn begin(&mut self, width: u32, height: u32, format: PixelFormat) -> Result<(), SinkError> {
        let row_bytes = width as usize * format.layout().bytes_per_pixel();
        self.stride = row_bytes + self.extra_pad;
        let needed = self.stride * height as usize;
        if self.buf.len() < needed {
            self.buf.resize(needed, 0);
        }
        self.format = Some(format);
        Ok(())
    }

    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        _format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        let start = strip.y as usize * self.stride;
        let end = start + strip.height as usize * self.stride;
        let fmt = self.format.as_ref().expect("begin must be called first");
        PixelViewMut::new(
            &mut self.buf[start..end],
            strip.width,
            strip.height,
            self.stride,
            fmt,
        )
        .map_err(|e| Box::new(e) as SinkError)
    }
}

fn synth_pixels(w: u32, h: u32, bpp: usize) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * bpp];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * bpp;
            let v = ((x.wrapping_mul(37) ^ y.wrapping_mul(73)) & 0xff) as u8;
            out[idx] = ((x * 255 / w as usize) as u8).wrapping_add(v >> 3);
            out[idx + 1] = ((y * 255 / h as usize) as u8).wrapping_add(v >> 2);
            out[idx + 2] = v;
            if bpp == 4 {
                out[idx + 3] = if (x ^ y) & 15 == 0 { 128 } else { 255 };
            }
        }
    }
    out
}

zenbench::main!(|suite| {
    let vp8_gallery: &'static [u8] = include_bytes!("../tests/images/gallery1/1.webp");
    let vp8_alpha_gallery: &'static [u8] = include_bytes!("../tests/images/gallery2/1_webp_a.webp");
    let vp8l_gallery: &'static [u8] = include_bytes!("../tests/images/gallery2/1_webp_ll.webp");

    // 1024x768 fixtures for decode & encode
    let (w, h) = (1024u32, 768u32);
    let rgb_buf =
        PixelBuf::from_bytes(synth_pixels(w, h, 3), w, h, PixelFormat::RGB8_SRGB).expect("rgb buf");
    let bgra_buf = PixelBuf::from_bytes(synth_pixels(w, h, 4), w, h, PixelFormat::BGRA8_SRGB)
        .expect("bgra buf");
    let rgbx_buf = PixelBuf::from_bytes(synth_pixels(w, h, 4), w, h, PixelFormat::RGBX8_SRGB)
        .expect("rgbx buf");

    // 1000x750 Cache64-aligned RGB8: row_bytes = 3000, stride = 3008 (3008 % 3 != 0)
    let mut rgb_cache64 =
        PixelBuf::new_aligned(1000, 750, PixelFormat::RGB8_SRGB, RowAlign::Cache64)
            .expect("aligned rgb");
    {
        let src = synth_pixels(1000, 750, 3);
        let mut vm = rgb_cache64.as_view_mut();
        for y in 0..750u32 {
            let off = y as usize * 3000;
            vm.row_mut(y).copy_from_slice(&src[off..off + 3000]);
        }
    }

    let vp8_1024 = WebpEncoderConfig::lossy()
        .with_quality(80.0)
        .job()
        .encoder()
        .unwrap()
        .encode(rgb_buf.as_view())
        .unwrap()
        .into_vec();

    // 5-frame animation fixture (256x256)
    let anim_bytes = {
        let mut aenc = WebpEncoderConfig::lossy()
            .with_quality(80.0)
            .job()
            .animation_frame_encoder()
            .unwrap();
        for f in 0..5u32 {
            let mut px = synth_pixels(256, 256, 4);
            for b in px.iter_mut().step_by(64) {
                *b = b.wrapping_add((f * 31) as u8);
            }
            let rgba_fmt = PixelFormat::RGBA8_SRGB;
            let view = PixelView::from_bytes(&px, 256, 256, &rgba_fmt).unwrap();
            aenc.push_frame(
                view,
                zencodec::animation::FrameDuration::from_millis(50),
                None,
            )
            .unwrap();
        }
        aenc.finish(None).unwrap().into_vec()
    };

    // --- Decode: push_decoder, streaming_decoder, oneshot BGRA, YUV420 ---
    suite.compare("decode_vp8_1024x768", |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(150))
            .min_rounds(15)
            .max_rounds(60)
            .max_time(Duration::from_secs(3));

        let d1 = vp8_1024.clone();
        group.bench("push_decoder_packed", move |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(Cow::Borrowed(black_box(&d1)), &mut sink, &[])
                    .unwrap();
                black_box(info);
                black_box(sink.buf[0]);
            })
        });

        let d2 = vp8_1024.clone();
        group.bench("push_decoder_padded64", move |b| {
            let mut sink = StridedSink::new(64);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(Cow::Borrowed(black_box(&d2)), &mut sink, &[])
                    .unwrap();
                black_box(info);
                black_box(sink.buf[0]);
            })
        });

        let d3 = vp8_1024.clone();
        group.bench("streaming_decoder_rgb", move |b| {
            b.iter(|| {
                let mut stream = WebpDecoderConfig::new()
                    .job()
                    .streaming_decoder(Cow::Borrowed(black_box(&d3)), &[])
                    .unwrap();
                let mut sum = 0u8;
                while let Some((_y, strip)) = stream.next_batch().unwrap() {
                    sum = sum.wrapping_add(strip.row(0)[0]);
                }
                black_box(sum);
            })
        });

        let d4 = vp8_1024.clone();
        group.bench("push_decoder_bgra_pref", move |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(
                        Cow::Borrowed(black_box(&d4)),
                        &mut sink,
                        &[PixelFormat::BGRA8_SRGB],
                    )
                    .unwrap();
                black_box(info);
                black_box(sink.buf[0]);
            })
        });

        let d5 = vp8_1024.clone();
        group.bench("oneshot_opaque_bgra", move |b| {
            b.iter(|| {
                let out = WebpDecoderConfig::new()
                    .job()
                    .decoder(Cow::Borrowed(black_box(&d5)), &[PixelFormat::BGRA8_SRGB])
                    .unwrap()
                    .decode()
                    .unwrap();
                black_box(out.pixels().row(0)[0]);
            })
        });

        let d6 = vp8_1024.clone();
        group.bench("decode_yuv420_aligned", move |b| {
            b.iter(|| {
                let yuv = zenwebp::decoder::decode_yuv420(black_box(&d6)).unwrap();
                black_box(yuv.as_view().ycbcra_planes().unwrap().0.row(0)[0]);
            })
        });
    });

    suite.compare("decode_gallery", |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(150))
            .min_rounds(15)
            .max_rounds(60)
            .max_time(Duration::from_secs(3));

        group.bench("push_vp8_gallery1", |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(Cow::Borrowed(black_box(vp8_gallery)), &mut sink, &[])
                    .unwrap();
                black_box(info);
            })
        });

        group.bench("push_vp8_alpha_bgra", |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(
                        Cow::Borrowed(black_box(vp8_alpha_gallery)),
                        &mut sink,
                        &[PixelFormat::BGRA8_SRGB],
                    )
                    .unwrap();
                black_box(info);
            })
        });

        group.bench("push_vp8l_rgba", |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(Cow::Borrowed(black_box(vp8l_gallery)), &mut sink, &[])
                    .unwrap();
                black_box(info);
            })
        });

        group.bench("push_vp8l_bgra", |b| {
            let mut sink = StridedSink::new(0);
            b.iter(|| {
                let info = WebpDecoderConfig::new()
                    .job()
                    .push_decoder(
                        Cow::Borrowed(black_box(vp8l_gallery)),
                        &mut sink,
                        &[PixelFormat::BGRA8_SRGB],
                    )
                    .unwrap();
                black_box(info);
            })
        });
    });

    // --- Encode: BGRA8, RGBX8, Cache64 RGB8, encode_into, push_rows ---
    suite.compare("encode_1024x768_m1", |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(150))
            .min_rounds(10)
            .max_rounds(40)
            .max_time(Duration::from_secs(3));

        let bgra_lossy = bgra_buf.clone();
        group.bench("lossy_bgra8_oneshot", move |b| {
            b.iter(|| {
                let out = WebpEncoderConfig::lossy()
                    .with_quality(80.0)
                    .with_method(1)
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(black_box(bgra_lossy.as_view()))
                    .unwrap();
                black_box(out.len());
            })
        });

        let rgbx_lossy = rgbx_buf.clone();
        group.bench("lossy_rgbx8_oneshot", move |b| {
            b.iter(|| {
                let out = WebpEncoderConfig::lossy()
                    .with_quality(80.0)
                    .with_method(1)
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(black_box(rgbx_lossy.as_view()))
                    .unwrap();
                black_box(out.len());
            })
        });

        let rgb_strided = rgb_cache64.clone();
        group.bench("lossy_rgb8_cache64", move |b| {
            b.iter(|| {
                let out = WebpEncoderConfig::lossy()
                    .with_quality(80.0)
                    .with_method(1)
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(black_box(rgb_strided.as_view()))
                    .unwrap();
                black_box(out.len());
            })
        });

        let bgra_ll = bgra_buf.clone();
        group.bench("lossless_bgra8_m0", move |b| {
            b.iter(|| {
                let out = WebpEncoderConfig::lossless()
                    .with_method(0)
                    .job()
                    .encoder()
                    .unwrap()
                    .encode(black_box(bgra_ll.as_view()))
                    .unwrap();
                black_box(out.len());
            })
        });

        let rgb_into = rgb_buf.clone();
        group.bench("lossy_rgb8_encode_into", move |b| {
            let mut out = Vec::with_capacity(256 * 1024);
            b.iter(|| {
                out.clear();
                let n = WebpEncoderConfig::lossy()
                    .with_quality(80.0)
                    .with_method(1)
                    .job()
                    .encoder()
                    .unwrap()
                    .encode_into(black_box(rgb_into.as_view()), &mut out)
                    .unwrap();
                black_box(n);
            })
        });
    });

    suite.compare("row_encoder_1024x768_m1", |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(150))
            .min_rounds(10)
            .max_rounds(40)
            .max_time(Duration::from_secs(3));

        let rgb_rows = rgb_buf.clone();
        group.bench("push_rows_lossy_rgb8_s16", move |b| {
            let decl = EncodeDeclaration::new(w, h, PixelFormat::RGB8_SRGB);
            b.iter(|| {
                let mut enc = WebpEncoderConfig::lossy()
                    .with_quality(80.0)
                    .with_method(1)
                    .job()
                    .row_encoder(&decl)
                    .unwrap();
                let view = rgb_rows.as_view();
                for y in (0..h).step_by(16) {
                    enc.push_rows(view.sub_rows(y, 16.min(h - y)).unwrap())
                        .unwrap();
                }
                let out = enc.finish().unwrap();
                black_box(out.len());
            })
        });

        let bgra_rows = bgra_buf.clone();
        group.bench("push_rows_lossless_bgra8_s16", move |b| {
            let decl = EncodeDeclaration::new(w, h, PixelFormat::BGRA8_SRGB);
            b.iter(|| {
                let mut enc = WebpEncoderConfig::lossless()
                    .with_method(0)
                    .job()
                    .row_encoder(&decl)
                    .unwrap();
                let view = bgra_rows.as_view();
                for y in (0..h).step_by(16) {
                    enc.push_rows(view.sub_rows(y, 16.min(h - y)).unwrap())
                        .unwrap();
                }
                let out = enc.finish().unwrap();
                black_box(out.len());
            })
        });
    });

    suite.compare("animation_decode_256x256x5", |group| {
        group
            .config()
            .warmup_time(Duration::from_millis(150))
            .min_rounds(15)
            .max_rounds(60)
            .max_time(Duration::from_secs(3));

        let anim = anim_bytes.clone();
        group.bench("render_next_frame_borrowed", move |b| {
            b.iter(|| {
                let mut dec = WebpDecoderConfig::new()
                    .job()
                    .animation_frame_decoder(Cow::Borrowed(black_box(&anim)), &[])
                    .unwrap();
                let mut sum = 0u8;
                while let Some(frame) = dec.render_next_frame(None).unwrap() {
                    sum = sum.wrapping_add(frame.pixels().row(0)[0]);
                }
                black_box(sum);
            })
        });
    });
});
