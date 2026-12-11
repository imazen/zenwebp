#![cfg(not(target_arch = "wasm32"))]

use std::borrow::Cow;

use zencodec::decode::{
    Decode, DecodeJob, DecodeParams, DecodeRowSink, DecoderConfig, OutputInfo, RowStrip, SinkError,
    StreamingDecode,
};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zencodec::{CodecSet, ImageFormat, Metadata, Orientation, OrientationHint};
use zenpixels::{PixelFormat, PixelRect, PixelView, PixelViewMut};
use zenwebp::zencodec::{WebpDecoderConfig, WebpEncoderConfig};
use zenwebp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout};

const W: u32 = 153;
const H: u32 = 131;

fn rgb_fixture() -> Vec<u8> {
    (0..H)
        .flat_map(|y| {
            (0..W).flat_map(move |x| {
                let v = ((x * 7 + y * 13) ^ (x * y / 5)) as u8;
                [
                    v,
                    v.wrapping_add((y * 3) as u8),
                    v.wrapping_add((x * 5) as u8),
                ]
            })
        })
        .collect()
}

fn rgba_fixture() -> Vec<u8> {
    rgb_fixture()
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], ((i * 11 + i / 17) % 255) as u8])
        .collect()
}

fn encode_vp8_rgb(filter_strength: u8) -> Vec<u8> {
    let raw = rgb_fixture();
    EncodeRequest::lossy(
        &LossyConfig::new()
            .with_quality(75.0)
            .with_filter_strength(filter_strength),
        &raw,
        PixelLayout::Rgb8,
        W,
        H,
    )
    .encode()
    .unwrap()
}

fn encode_vp8_rgba() -> Vec<u8> {
    let raw = rgba_fixture();
    EncodeRequest::lossy(
        &LossyConfig::new().with_quality(75.0),
        &raw,
        PixelLayout::Rgba8,
        W,
        H,
    )
    .encode()
    .unwrap()
}

fn encode_vp8l_rgb() -> Vec<u8> {
    let raw = rgb_fixture();
    EncodeRequest::lossless(&LosslessConfig::new(), &raw, PixelLayout::Rgb8, W, H)
        .encode()
        .unwrap()
}

fn encode_vp8l_rgba() -> Vec<u8> {
    let raw = rgba_fixture();
    EncodeRequest::lossless(&LosslessConfig::new(), &raw, PixelLayout::Rgba8, W, H)
        .encode()
        .unwrap()
}

fn encode_vp8_with_orientation(orientation: Orientation) -> Vec<u8> {
    let raw = rgb_fixture();
    let fmt = PixelFormat::RGB8_SRGB;
    let view = PixelView::new(&raw, W, H, W as usize * 3, &fmt).unwrap();
    WebpEncoderConfig::lossy()
        .with_quality(75.0)
        .job()
        .with_unfiltered_metadata(Metadata::none().with_orientation(orientation))
        .encoder()
        .unwrap()
        .encode(view)
        .unwrap()
        .into_vec()
}

struct CollectingSink {
    width: u32,
    height: u32,
    format: Option<PixelFormat>,
    buf: Vec<u8>,
    stride: usize,
    batches: usize,
    finished: bool,
    max_rows: u32,
}

impl CollectingSink {
    fn new(max_rows: u32) -> Self {
        Self {
            width: 0,
            height: 0,
            format: None,
            buf: Vec::new(),
            stride: 0,
            batches: 0,
            finished: false,
            max_rows,
        }
    }
}

impl DecodeRowSink for CollectingSink {
    fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new(self.max_rows).unwrap()
    }

    fn begin(&mut self, width: u32, height: u32, format: PixelFormat) -> Result<(), SinkError> {
        self.width = width;
        self.height = height;
        let bpp = format.layout().bytes_per_pixel();
        self.stride = width as usize * bpp;
        self.buf = vec![0u8; self.stride * height as usize];
        self.format = Some(format);
        Ok(())
    }

    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        self.batches += 1;
        let stored_fmt = self.format.as_ref().unwrap();
        assert_eq!(stored_fmt, format);
        let start = strip.y as usize * self.stride;
        let len = strip.height as usize * self.stride;
        PixelViewMut::new(
            &mut self.buf[start..start + len],
            strip.width,
            strip.height,
            self.stride,
            stored_fmt,
        )
        .map_err(|e| format!("{e}").into())
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        self.finished = true;
        Ok(())
    }
}

fn manual_crop(src: &[u8], src_w: u32, bpp: usize, x: u32, y: u32, w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(w as usize * h as usize * bpp);
    let src_stride = src_w as usize * bpp;
    let x_off = x as usize * bpp;
    let row_bytes = w as usize * bpp;
    for r in 0..h as usize {
        let row_start = (y as usize + r) * src_stride + x_off;
        out.extend_from_slice(&src[row_start..row_start + row_bytes]);
    }
    out
}

fn collect_streaming(
    mut dec: zenwebp::zencodec::WebpStreamingDecoder,
) -> (Vec<u8>, u32, u32, usize, PixelFormat) {
    let mut rows = Vec::new();
    let mut batches = 0usize;
    let mut width = 0;
    let mut height = 0;
    let mut fmt = None;
    let mut expected_y = 0u32;
    while let Some((y, strip)) = dec.next_batch().unwrap() {
        assert_eq!(y, expected_y, "streaming batches must be contiguous");
        expected_y += strip.height();
        width = strip.width();
        height += strip.height();
        fmt = Some(strip.format().clone());
        for r in 0..strip.height() {
            rows.extend_from_slice(strip.row(r));
        }
        batches += 1;
    }
    (rows, width, height, batches, fmt.unwrap())
}

fn assert_crop_all_paths_match(
    webp: &[u8],
    preferred: &[PixelFormat],
    crop: PixelRect,
    expected_rect: Option<[u32; 4]>,
    orientation: OrientationHint,
) {
    let cfg = WebpDecoderConfig::new();

    // Uncropped reference (with same preferred format & orientation).
    let full_job = cfg.clone().job().with_orientation(orientation);
    let full_no_orient = cfg
        .clone()
        .job()
        .decoder(Cow::Borrowed(webp), preferred)
        .unwrap()
        .decode()
        .unwrap();
    let full_view = full_no_orient.pixels();
    let full_bpp = full_view.format().layout().bytes_per_pixel();
    let full_bytes: Vec<u8> = (0..full_view.height())
        .flat_map(|r| full_view.row(r).iter().copied())
        .collect();
    let _ = full_job;

    // 1. output_info prediction.
    let job = cfg
        .clone()
        .job()
        .with_preferred(preferred)
        .with_orientation(orientation)
        .with_crop_hint(crop);
    let predicted: OutputInfo = job.output_info(webp).unwrap();
    assert_eq!(predicted.crop_applied, expected_rect);

    // 2. One-shot decoder().
    let oneshot = cfg
        .clone()
        .job()
        .with_orientation(orientation)
        .with_crop_hint(crop)
        .decoder(Cow::Borrowed(webp), preferred)
        .unwrap()
        .decode()
        .unwrap();
    let oneshot_view = oneshot.pixels();
    assert_eq!(oneshot_view.width(), predicted.width);
    assert_eq!(oneshot_view.height(), predicted.height);
    assert_eq!(oneshot_view.format(), &predicted.native_format);
    let oneshot_bytes: Vec<u8> = (0..oneshot_view.height())
        .flat_map(|r| oneshot_view.row(r).iter().copied())
        .collect();

    // When orientation is Preserve, check 0-bit parity directly against manual sub-rect of uncropped decode.
    if orientation == OrientationHint::Preserve {
        let expected_pixels = match expected_rect {
            Some([cx, cy, cw, ch]) => {
                manual_crop(&full_bytes, full_view.width(), full_bpp, cx, cy, cw, ch)
            }
            None => full_bytes.clone(),
        };
        assert_eq!(
            oneshot_bytes, expected_pixels,
            "one-shot cropped decode must be 0-bit identical to uncropped sub-rect"
        );
    }

    // 3. push_decoder() with small sink buffer (max_rows = 7) to exercise chunked band writes.
    let mut sink = CollectingSink::new(7);
    let push_info = cfg
        .clone()
        .job()
        .with_orientation(orientation)
        .with_crop_hint(crop)
        .push_decoder(Cow::Borrowed(webp), &mut sink, preferred)
        .unwrap();
    assert!(sink.finished);
    assert_eq!(push_info.width, predicted.width);
    assert_eq!(push_info.height, predicted.height);
    assert_eq!(push_info.crop_applied, expected_rect);
    assert_eq!(push_info.orientation_applied, predicted.orientation_applied);
    assert_eq!(
        sink.buf, oneshot_bytes,
        "push_decoder cropped output must be 0-bit identical to one-shot"
    );

    // 4. streaming_decoder().
    let stream = cfg
        .clone()
        .job()
        .with_orientation(orientation)
        .with_crop_hint(crop)
        .streaming_decoder(Cow::Borrowed(webp), preferred)
        .unwrap();
    let (stream_bytes, sw, sh, _batches, sfmt) = collect_streaming(stream);
    assert_eq!(sw, predicted.width);
    assert_eq!(sh, predicted.height);
    assert_eq!(sfmt, predicted.native_format);
    assert_eq!(
        stream_bytes, oneshot_bytes,
        "streaming_decoder cropped output must be 0-bit identical to one-shot"
    );

    // 5. Type-erased CodecSet + DecodeParams path.
    let params = DecodeParams::new()
        .with_crop_hint(crop)
        .with_orientation(orientation);
    let set = CodecSet::new().with_decoder(cfg);
    let erased = set
        .decode_job_with(ImageFormat::WebP, &params)
        .unwrap()
        .into_decoder(Cow::Borrowed(webp), preferred)
        .unwrap()
        .decode()
        .unwrap();
    let erased_view = erased.pixels();
    let erased_bytes: Vec<u8> = (0..erased_view.height())
        .flat_map(|r| erased_view.row(r).iter().copied())
        .collect();
    assert_eq!(erased_bytes, oneshot_bytes);
}

#[test]
fn prefer_streaming_round_trips_and_controls_strip_streaming_with_zero_bit_parity() {
    let default_cfg = WebpDecoderConfig::new();
    assert_eq!(default_cfg.prefers_streaming(), Some(true));
    assert_eq!(
        default_cfg
            .clone()
            .with_prefer_streaming(false)
            .prefers_streaming(),
        Some(false)
    );
    assert_eq!(
        DecodeParams::new()
            .with_prefer_streaming(false)
            .apply_config(default_cfg.clone())
            .prefers_streaming(),
        Some(false)
    );

    let vp8 = encode_vp8_rgb(60);
    let vp8l = encode_vp8l_rgba();

    // VP8 streaming: prefer_streaming(true) yields multiple MB-row batches;
    // prefer_streaming(false) yields a single full-image batch, 0-bit identical.
    let (stream_px, sw, sh, stream_batches, _) = collect_streaming(
        default_cfg
            .clone()
            .with_prefer_streaming(true)
            .job()
            .streaming_decoder(Cow::Borrowed(&vp8), &[])
            .unwrap(),
    );
    let (full_px, fw, fh, full_batches, _) = collect_streaming(
        default_cfg
            .clone()
            .with_prefer_streaming(false)
            .job()
            .streaming_decoder(Cow::Borrowed(&vp8), &[])
            .unwrap(),
    );
    assert_eq!((sw, sh), (fw, fh));
    assert!(stream_batches > 1, "expected multi-strip VP8 streaming");
    assert_eq!(
        full_batches, 1,
        "prefer_streaming(false) should emit 1 full batch"
    );
    assert_eq!(stream_px, full_px);

    // push_decoder: prefer_streaming(true) vs prefer_streaming(false) are 0-bit identical on VP8 and VP8L.
    for data in [&vp8, &vp8l] {
        let mut s_true = CollectingSink::new(16);
        let mut s_false = CollectingSink::new(16);
        default_cfg
            .clone()
            .with_prefer_streaming(true)
            .job()
            .push_decoder(Cow::Borrowed(data), &mut s_true, &[])
            .unwrap();
        default_cfg
            .clone()
            .with_prefer_streaming(false)
            .job()
            .push_decoder(Cow::Borrowed(data), &mut s_false, &[])
            .unwrap();
        assert_eq!(s_true.buf, s_false.buf);
    }
}

#[test]
fn crop_hint_zero_bit_parity_across_vp8_vp8l_alpha_bgra_and_edge_cases() {
    let vp8 = encode_vp8_rgb(60);
    let vp8_nofilter = encode_vp8_rgb(0);
    let vp8_alpha = encode_vp8_rgba();
    let vp8l = encode_vp8l_rgb();
    let vp8l_alpha = encode_vp8l_rgba();

    // Static VP8 RGB: unaligned interior crop, top-band early-stop crop, bottom-right, 1x1.
    for rect in [
        PixelRect::new(17, 19, 63, 47),
        PixelRect::new(0, 0, 100, 15),
        PixelRect::new(90, 80, 63, 51),
        PixelRect::new(77, 66, 1, 1),
    ] {
        assert_crop_all_paths_match(
            &vp8,
            &[],
            rect,
            Some([rect.x, rect.y, rect.width, rect.height]),
            OrientationHint::Preserve,
        );
    }

    // Negotiated BGRA8 and RGBA8 on opaque VP8.
    assert_crop_all_paths_match(
        &vp8,
        &[PixelFormat::BGRA8_SRGB],
        PixelRect::new(13, 21, 55, 39),
        Some([13, 21, 55, 39]),
        OrientationHint::Preserve,
    );
    assert_crop_all_paths_match(
        &vp8,
        &[PixelFormat::RGBA8_SRGB],
        PixelRect::new(13, 21, 55, 39),
        Some([13, 21, 55, 39]),
        OrientationHint::Preserve,
    );

    // Filter-off VP8 (extra_y_rows < 2 fallback path).
    assert_crop_all_paths_match(
        &vp8_nofilter,
        &[],
        PixelRect::new(11, 25, 49, 33),
        Some([11, 25, 49, 33]),
        OrientationHint::Preserve,
    );

    // VP8X + ALPH (RGBA8 & negotiated BGRA8).
    assert_crop_all_paths_match(
        &vp8_alpha,
        &[],
        PixelRect::new(23, 17, 61, 53),
        Some([23, 17, 61, 53]),
        OrientationHint::Preserve,
    );
    assert_crop_all_paths_match(
        &vp8_alpha,
        &[PixelFormat::BGRA8_SRGB],
        PixelRect::new(23, 17, 61, 53),
        Some([23, 17, 61, 53]),
        OrientationHint::Preserve,
    );

    // VP8L lossless RGB and RGBA.
    assert_crop_all_paths_match(
        &vp8l,
        &[],
        PixelRect::new(19, 29, 57, 41),
        Some([19, 29, 57, 41]),
        OrientationHint::Preserve,
    );
    assert_crop_all_paths_match(
        &vp8l_alpha,
        &[PixelFormat::BGRA8_SRGB],
        PixelRect::new(7, 31, 45, 37),
        Some([7, 31, 45, 37]),
        OrientationHint::Preserve,
    );

    // Clamped partially out-of-bounds crop.
    assert_crop_all_paths_match(
        &vp8,
        &[],
        PixelRect::new(120, 100, 100, 100),
        Some([120, 100, W - 120, H - 100]),
        OrientationHint::Preserve,
    );

    // No-op edge cases: full-image crop, zero-size crop, completely out-of-bounds crop.
    for noop in [
        PixelRect::new(0, 0, W, H),
        PixelRect::new(10, 10, 0, 20),
        PixelRect::new(10, 10, 20, 0),
        PixelRect::new(W + 10, H + 10, 20, 20),
    ] {
        assert_crop_all_paths_match(&vp8, &[], noop, None, OrientationHint::Preserve);
    }
}

#[test]
fn crop_hint_applies_in_source_coordinates_before_exif_orientation() {
    // EXIF Rotate90 CW (width and height swap after baking orientation).
    let rotated = encode_vp8_with_orientation(Orientation::Rotate90);
    let crop = PixelRect::new(15, 22, 60, 40);

    // Under OrientationHint::Preserve: output is 60x40, orientation_applied = Identity.
    assert_crop_all_paths_match(
        &rotated,
        &[],
        crop,
        Some([15, 22, 60, 40]),
        OrientationHint::Preserve,
    );

    // Under OrientationHint::Correct: crop 60x40 in source coordinates FIRST, then Rotate90 -> 40x60!
    let info = WebpDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Correct)
        .with_crop_hint(crop)
        .output_info(&rotated)
        .unwrap();
    assert_eq!(info.width, 40);
    assert_eq!(info.height, 60);
    assert_eq!(info.orientation_applied, Orientation::Rotate90);
    assert_eq!(info.crop_applied, Some([15, 22, 60, 40]));

    assert_crop_all_paths_match(
        &rotated,
        &[],
        crop,
        Some([15, 22, 60, 40]),
        OrientationHint::Correct,
    );
}
