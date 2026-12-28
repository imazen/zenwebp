//! Integration tests for unified RIFF container walking (#111) and configurable
//! unknown-chunk preservation in `WebPDemuxer` / `WebPMux` (#110).
#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::num::NonZeroU32;

use zencodec::decode::{
    DecodeJob, DecodeRowSink, DecoderConfig, RowStrip, SinkError, StreamingDecode,
};
use zenpixels::{PixelFormat, PixelViewMut};
use zenwebp::mux::{AnimationConfig, AnimationEncoder, MuxError, MuxOptions, WebPDemuxer, WebPMux};
use zenwebp::zencodec::WebpDecoderConfig;
use zenwebp::{EncodeRequest, EncoderConfig, ImageInfo, ImageMetadata, PixelLayout, WebPDecoder};

type Chunk = ([u8; 4], Vec<u8>);

fn chunk_bytes(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff(chunks: &[Chunk]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (fourcc, payload) in chunks {
        body.extend(chunk_bytes(fourcc, payload));
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}

fn chunks_of(data: &[u8]) -> Vec<Chunk> {
    let riff_size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let end = (8 + riff_size).min(data.len());
    let mut out = Vec::new();
    let mut pos = 12;
    while pos + 8 <= end {
        let fourcc: [u8; 4] = data[pos..pos + 4].try_into().unwrap();
        let size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_end = (pos + 8 + size).min(data.len());
        out.push((fourcc, data[pos + 8..payload_end].to_vec()));
        pos += 8 + size + (size & 1);
    }
    out
}

fn vp8x_payload(w: u32, h: u32, flags: u8) -> Vec<u8> {
    let mut v = vec![flags, 0, 0, 0];
    v.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
    v.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
    v
}

fn pattern_rgb(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            px.push(((x * 13 + y * 7) as u8) ^ seed);
            px.push(((x * 5 + y * 19) as u8).wrapping_add(seed));
            px.push(((x ^ y) as u8).wrapping_mul(seed | 1));
        }
    }
    px
}

fn pattern_rgba(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for (i, rgb) in pattern_rgb(w, h, seed)
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
    {
        px.extend_from_slice(rgb);
        px.push(((i as u8).wrapping_mul(17) ^ seed).max(16));
    }
    px
}

fn encode_lossy_rgb(w: u32, h: u32, seed: u8) -> Vec<u8> {
    EncodeRequest::new(
        &EncoderConfig::new_lossy().with_quality(75.0),
        &pattern_rgb(w, h, seed),
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap()
}

fn encode_lossy_rgba(w: u32, h: u32, seed: u8) -> Vec<u8> {
    EncodeRequest::new(
        &EncoderConfig::new_lossy().with_quality(75.0),
        &pattern_rgba(w, h, seed),
        PixelLayout::Rgba8,
        w,
        h,
    )
    .encode()
    .unwrap()
}

fn encode_lossless_rgb(w: u32, h: u32, seed: u8) -> Vec<u8> {
    EncodeRequest::new(
        &EncoderConfig::new_lossless(),
        &pattern_rgb(w, h, seed),
        PixelLayout::Rgb8,
        w,
        h,
    )
    .encode()
    .unwrap()
}

fn find_chunk<'a>(chunks: &'a [Chunk], fourcc: &[u8; 4]) -> &'a [u8] {
    &chunks.iter().find(|c| &c.0 == fourcc).unwrap().1
}

// ── #110: WebPDemuxer & WebPMux configurable unknown-chunk preservation ──────

#[test]
fn demuxer_unknown_chunks_in_order_and_bounded_to_riff_end() {
    let simple = encode_lossy_rgb(16, 16, 1);
    let vp8 = find_chunk(&chunks_of(&simple), b"VP8 ").to_vec();

    // Extended WebP with odd-sized, even-sized, and empty unknown chunks,
    // plus duplicate standard chunks and a chunk past the declared RIFF end.
    let mut data = riff(&[
        (*b"VP8X", vp8x_payload(16, 16, 0x20 | 0x08 | 0x04)),
        (*b"C2PA", b"odd-len".to_vec()),
        (*b"ICCP", b"first-icc".to_vec()),
        (*b"ICCP", b"second-icc".to_vec()),
        (*b"VP8 ", vp8.clone()),
        (*b"VP8X", vp8x_payload(32, 32, 0x10)),
        (*b"EMPT", vec![]),
        (*b"EXIF", b"II*\0first".to_vec()),
        (*b"XMP ", b"<x/>".to_vec()),
        (*b"ZEN1", b"even".to_vec()),
    ]);
    data.extend(chunk_bytes(b"PAST", b"outside-riff"));

    let demux = WebPDemuxer::new(&data).unwrap();
    let unknown: Vec<([u8; 4], &[u8])> = demux.unknown_chunks().collect();
    assert_eq!(
        unknown,
        vec![
            (*b"C2PA", &b"odd-len"[..]),
            (*b"EMPT", &[][..]),
            (*b"ZEN1", &b"even"[..]),
        ]
    );
    assert_eq!(demux.icc_profile(), Some(&b"first-icc"[..]));
    assert_eq!(demux.exif(), Some(&b"II*\0first"[..]));
    assert_eq!(demux.xmp(), Some(&b"<x/>"[..]));

    // Simple-format files never yield unknown chunks, even if extra chunks follow.
    let simple_with_tail = riff(&[(*b"VP8 ", vp8), (*b"ZEN1", b"ignored".to_vec())]);
    let demux_simple = WebPDemuxer::new(&simple_with_tail).unwrap();
    assert_eq!(demux_simple.unknown_chunks().len(), 0);
}

#[test]
fn mux_preserves_unknown_chunks_by_default_and_is_configurable() {
    let base_lossy = encode_lossy_rgb(24, 16, 7);
    let vp8 = find_chunk(&chunks_of(&base_lossy), b"VP8 ").to_vec();
    let __want_px_buf = zenwebp::decoder::decode_rgba(&base_lossy).unwrap();
    let (want_w, want_h) = (__want_px_buf.width(), __want_px_buf.height());
    let want_px = __want_px_buf.into_vec::<u8>().unwrap();

    // Still image with two unknown chunks (odd and even payloads).
    let with_unknown = riff(&[
        (*b"VP8X", vp8x_payload(24, 16, 0)),
        (*b"C2PA", b"c2pa-manifest-odd".to_vec()),
        (*b"VP8 ", vp8),
        (*b"ZEN1", b"custom-1".to_vec()),
    ]);

    // 1. Default `from_data`: preserves unknown chunks in file order.
    let mux = WebPMux::from_data(&with_unknown).unwrap();
    assert_eq!(
        mux.unknown_chunks().collect::<Vec<_>>(),
        vec![
            (*b"C2PA", &b"c2pa-manifest-odd"[..]),
            (*b"ZEN1", &b"custom-1"[..]),
        ]
    );
    let assembled = mux.assemble().unwrap();
    let demux = WebPDemuxer::new(&assembled).unwrap();
    assert_eq!(
        demux.unknown_chunks().collect::<Vec<_>>(),
        vec![
            (*b"C2PA", &b"c2pa-manifest-odd"[..]),
            (*b"ZEN1", &b"custom-1"[..]),
        ]
    );
    let __got_px_buf = zenwebp::decoder::decode_rgba(&assembled).unwrap();
    let (got_w, got_h) = (__got_px_buf.width(), __got_px_buf.height());
    let got_px = __got_px_buf.into_vec::<u8>().unwrap();
    assert_eq!((got_w, got_h), (want_w, want_h));
    assert_eq!(got_px, want_px);

    // 2. Opt-out at load time via `MuxOptions`: strips unknown chunks and allows
    //    assembling back to a simple container when no other VP8X chunks remain.
    let opts = MuxOptions::new().with_preserve_unknown_chunks(false);
    assert!(!opts.preserve_unknown_chunks());
    let mut mux_strip = WebPMux::from_data_with_options(&with_unknown, &opts).unwrap();
    assert_eq!(mux_strip.unknown_chunks().len(), 0);
    let stripped = mux_strip.assemble().unwrap();
    assert_eq!(&stripped[12..16], b"VP8 ", "reverts to simple container");
    assert_eq!(
        zenwebp::decoder::decode_rgba(&stripped)
            .unwrap()
            .into_vec::<u8>()
            .unwrap(),
        want_px
    );

    // 3. Opt-out on load + explicitly adding a new unknown chunk promotes back to VP8X.
    mux_strip
        .add_unknown_chunk(*b"JUMB", b"new-payload".to_vec())
        .unwrap();
    let with_added = mux_strip.assemble().unwrap();
    assert_eq!(&with_added[12..16], b"VP8X");
    assert_eq!(
        WebPDemuxer::new(&with_added)
            .unwrap()
            .unknown_chunks()
            .collect::<Vec<_>>(),
        vec![(*b"JUMB", &b"new-payload"[..])]
    );

    // 4. Post-load filtering (`retain_unknown_chunks`) and clearing (`clear_unknown_chunks`).
    let mut mux_filter = WebPMux::from_data(&with_unknown).unwrap();
    mux_filter.retain_unknown_chunks(|fourcc, _| &fourcc == b"C2PA");
    let filtered = mux_filter.assemble().unwrap();
    assert_eq!(
        WebPDemuxer::new(&filtered)
            .unwrap()
            .unknown_chunks()
            .collect::<Vec<_>>(),
        vec![(*b"C2PA", &b"c2pa-manifest-odd"[..])]
    );
    mux_filter.clear_unknown_chunks();
    let cleared = mux_filter.assemble().unwrap();
    assert_eq!(
        WebPDemuxer::new(&cleared).unwrap().unknown_chunks().len(),
        0
    );

    // 5. `metadata::embed` and `metadata::remove_exif` preserve unknown chunks automatically.
    let meta = ImageMetadata::new().with_exif(b"II*\0\x08\0\0\0\0\0\0\0");
    let embedded = zenwebp::metadata::embed(&with_unknown, &meta).unwrap();
    let demux_emb = WebPDemuxer::new(&embedded).unwrap();
    assert_eq!(
        demux_emb.unknown_chunks().collect::<Vec<_>>(),
        vec![
            (*b"C2PA", &b"c2pa-manifest-odd"[..]),
            (*b"ZEN1", &b"custom-1"[..]),
        ]
    );
    assert_eq!(demux_emb.exif(), Some(&b"II*\0\x08\0\0\0\0\0\0\0"[..]));

    let removed = zenwebp::metadata::remove_exif(&embedded).unwrap();
    let demux_rem = WebPDemuxer::new(&removed).unwrap();
    assert_eq!(demux_rem.exif(), None);
    assert_eq!(
        demux_rem.unknown_chunks().collect::<Vec<_>>(),
        vec![
            (*b"C2PA", &b"c2pa-manifest-odd"[..]),
            (*b"ZEN1", &b"custom-1"[..]),
        ]
    );
}

#[test]
fn mux_unknown_chunks_animated_and_reserved_fourcc_rejection() {
    // Reject every standard WebP FourCC in `add_unknown_chunk`.
    let mut mux = WebPMux::new(16, 16);
    for reserved in [
        b"RIFF", b"WEBP", b"VP8X", b"VP8 ", b"VP8L", b"ALPH", b"ANIM", b"ANMF", b"ICCP", b"EXIF",
        b"XMP ",
    ] {
        let err = mux.add_unknown_chunk(*reserved, vec![1, 2, 3]).unwrap_err();
        assert!(
            matches!(err.error(), MuxError::InvalidFormat(_)),
            "expected InvalidFormat for {:?}, got {err:?}",
            reserved
        );
    }

    // Adding an unknown chunk to a simple lossless file promotes it to VP8X and preserves pixels.
    let simple_ll = encode_lossless_rgb(16, 16, 3);
    assert_eq!(&simple_ll[12..16], b"VP8L");
    let want_ll_px = zenwebp::decoder::decode_rgba(&simple_ll)
        .unwrap()
        .into_vec::<u8>()
        .unwrap();
    let mut mux_ll = WebPMux::from_data(&simple_ll).unwrap();
    mux_ll
        .add_unknown_chunk(*b"C2PA", b"signed".to_vec())
        .unwrap();
    let out_ll = mux_ll.assemble().unwrap();
    assert_eq!(&out_ll[12..16], b"VP8X");
    assert_eq!(
        WebPDemuxer::new(&out_ll)
            .unwrap()
            .unknown_chunks()
            .collect::<Vec<_>>(),
        vec![(*b"C2PA", &b"signed"[..])]
    );
    assert_eq!(
        zenwebp::decoder::decode_rgba(&out_ll)
            .unwrap()
            .into_vec::<u8>()
            .unwrap(),
        want_ll_px
    );

    // Animated WebP round-trip preserves unknown chunks alongside all frames.
    let mut enc = AnimationEncoder::new(16, 16, AnimationConfig::default()).unwrap();
    enc.add_frame(
        &pattern_rgba(16, 16, 1),
        PixelLayout::Rgba8,
        0,
        &EncoderConfig::new_lossless(),
    )
    .unwrap();
    enc.add_frame(
        &pattern_rgba(16, 16, 2),
        PixelLayout::Rgba8,
        100,
        &EncoderConfig::new_lossy(),
    )
    .unwrap();
    let anim = enc.finalize(100).unwrap();

    let mut mux_anim = WebPMux::from_data(&anim).unwrap();
    mux_anim
        .add_unknown_chunk(*b"ZEN2", b"anim-meta".to_vec())
        .unwrap();
    let anim_with_unknown = mux_anim.assemble().unwrap();

    // Second round-trip via `from_data` keeps the unknown chunk and frames intact.
    let anim_rt = WebPMux::from_data(&anim_with_unknown)
        .unwrap()
        .assemble()
        .unwrap();
    let demux = WebPDemuxer::new(&anim_rt).unwrap();
    assert!(demux.is_animated());
    assert_eq!(demux.num_frames(), 2);
    assert_eq!(
        demux.unknown_chunks().collect::<Vec<_>>(),
        vec![(*b"ZEN2", &b"anim-meta"[..])]
    );

    // Opt-out strips unknown chunks from animated WebP too.
    let anim_stripped = WebPMux::from_data_with_options(
        &anim_with_unknown,
        &MuxOptions::new().with_preserve_unknown_chunks(false),
    )
    .unwrap()
    .assemble()
    .unwrap();
    assert_eq!(
        WebPDemuxer::new(&anim_stripped)
            .unwrap()
            .unknown_chunks()
            .len(),
        0
    );
}

// ── #111: Unified RIFF container walker cross-reader parity ──────────────────

fn decode_via_streaming(data: &[u8]) -> Vec<u8> {
    let mut stream = WebpDecoderConfig::new()
        .job()
        .streaming_decoder(Cow::Borrowed(data), &[])
        .unwrap();
    let mut out = Vec::new();
    while let Some((_, batch)) = stream.next_batch().unwrap() {
        out.extend_from_slice(&batch.to_contiguous_bytes().unwrap());
    }
    out
}

struct VecSink {
    buf: Vec<u8>,
    width: u32,
    stride: usize,
    format: Option<PixelFormat>,
}

impl DecodeRowSink for VecSink {
    fn begin(&mut self, width: u32, height: u32, format: PixelFormat) -> Result<(), SinkError> {
        self.width = width;
        self.stride = width as usize * format.layout().bytes_per_pixel();
        self.buf = vec![0u8; self.stride * height as usize];
        self.format = Some(format);
        Ok(())
    }

    fn max_buffer_rows(&self) -> NonZeroU32 {
        NonZeroU32::new(16).unwrap()
    }

    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        format: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        let start = strip.y as usize * self.stride;
        let end = start + strip.height as usize * self.stride;
        PixelViewMut::new(
            &mut self.buf[start..end],
            strip.width,
            strip.height,
            self.stride,
            format.clone(),
        )
        .map_err(|e| format!("{e}").into())
    }
}

fn decode_via_push(data: &[u8]) -> Vec<u8> {
    let mut sink = VecSink {
        buf: Vec::new(),
        width: 0,
        stride: 0,
        format: None,
    };
    WebpDecoderConfig::new()
        .job()
        .push_decoder(Cow::Borrowed(data), &mut sink, &[])
        .unwrap();
    sink.buf
}

#[test]
fn unified_walker_first_wins_across_all_readers_and_pipelines() {
    let a = encode_lossy_rgba(32, 24, 0x11);
    let b = encode_lossy_rgba(32, 24, 0x77);
    let ca = chunks_of(&a);
    let cb = chunks_of(&b);

    let first_icc = b"icc-first-profile".to_vec();
    let first_exif = b"II*\0first-exif".to_vec();
    let first_xmp = b"<x:xmpmeta>first</x:xmpmeta>".to_vec();

    // Duplicate ICCP, EXIF, XMP, ALPH, VP8, plus second VP8X and trailing chunks past RIFF end.
    let mut data = riff(&[
        (*b"VP8X", vp8x_payload(32, 24, 0x10)), // metadata flags intentionally cleared!
        (*b"ICCP", first_icc.clone()),
        (*b"ICCP", b"icc-second".to_vec()),
        (*b"EXIF", first_exif.clone()),
        (*b"EXIF", b"II*\0second-exif".to_vec()),
        (*b"XMP ", first_xmp.clone()),
        (*b"XMP ", b"<x:xmpmeta>second</x:xmpmeta>".to_vec()),
        (*b"ALPH", find_chunk(&ca, b"ALPH").to_vec()),
        (*b"ALPH", find_chunk(&cb, b"ALPH").to_vec()),
        (*b"VP8 ", find_chunk(&ca, b"VP8 ").to_vec()),
        (*b"VP8 ", find_chunk(&cb, b"VP8 ").to_vec()),
        (*b"VP8X", vp8x_payload(512, 512, 0)),
    ]);
    data.extend(chunk_bytes(b"ICCP", b"icc-past-riff-end"));
    data.extend(chunk_bytes(b"VP8X", &vp8x_payload(999, 999, 0)));

    // 1. Metadata parity: WebPDecoder, ImageInfo, WebPDemuxer, metadata::*, detect::probe, zencodec::probe.
    let mut dec = WebPDecoder::new(&data).unwrap();
    assert_eq!(dec.dimensions(), (32, 24));
    assert!(dec.has_alpha());
    assert_eq!(dec.icc_profile().unwrap().as_deref(), Some(&first_icc[..]));
    assert_eq!(
        dec.exif_metadata().unwrap().as_deref(),
        Some(&first_exif[..])
    );
    assert_eq!(dec.xmp_metadata().unwrap().as_deref(), Some(&first_xmp[..]));

    let info = ImageInfo::from_webp(&data).unwrap();
    assert_eq!(info.icc_profile.as_deref(), Some(&first_icc[..]));
    assert_eq!(info.exif.as_deref(), Some(&first_exif[..]));
    assert_eq!(info.xmp.as_deref(), Some(&first_xmp[..]));

    let demux = WebPDemuxer::new(&data).unwrap();
    assert_eq!(demux.icc_profile(), Some(&first_icc[..]));
    assert_eq!(demux.exif(), Some(&first_exif[..]));
    assert_eq!(demux.xmp(), Some(&first_xmp[..]));
    assert_eq!(
        zenwebp::metadata::icc_profile(&data).unwrap().as_deref(),
        Some(&first_icc[..])
    );
    assert_eq!(
        zenwebp::metadata::exif(&data).unwrap().as_deref(),
        Some(&first_exif[..])
    );
    assert_eq!(
        zenwebp::metadata::xmp(&data).unwrap().as_deref(),
        Some(&first_xmp[..])
    );

    let probe = zenwebp::detect::probe(&data).unwrap();
    assert_eq!((probe.width, probe.height, probe.has_alpha), (32, 24, true));
    assert_eq!(probe.icc_profile.as_deref(), Some(&first_icc[..]));

    let zc_info = WebpDecoderConfig::new().job().probe(&data).unwrap();
    assert_eq!(
        zc_info.source_color.icc_profile.as_deref(),
        Some(&first_icc[..])
    );
    assert_eq!(
        zc_info.embedded_metadata.exif.as_deref(),
        Some(&first_exif[..])
    );
    assert_eq!(
        zc_info.embedded_metadata.xmp.as_deref(),
        Some(&first_xmp[..])
    );

    // 2. Pixel parity: every decode pipeline must decode FIRST VP8 + FIRST ALPH (`a`).
    let want_a = zenwebp::decoder::decode_rgba(&a)
        .unwrap()
        .into_vec::<u8>()
        .unwrap();
    let want_b = zenwebp::decoder::decode_rgba(&b)
        .unwrap()
        .into_vec::<u8>()
        .unwrap();
    assert_ne!(want_a, want_b);

    let got_oneshot = zenwebp::decoder::decode_rgba(&data)
        .unwrap()
        .into_vec::<u8>()
        .unwrap();
    let got_zc = WebpDecoderConfig::new()
        .decode(&data)
        .unwrap()
        .pixels()
        .to_contiguous_bytes()
        .unwrap()
        .into_owned();
    let got_stream = decode_via_streaming(&data);
    let got_push = decode_via_push(&data);

    assert_eq!(got_oneshot, want_a, "oneshot decode must match first chunk");
    assert_eq!(got_zc, want_a, "zencodec decode must match first chunk");
    assert_eq!(
        got_stream, want_a,
        "streaming decode must match first chunk"
    );
    assert_eq!(got_push, want_a, "push decode must match first chunk");
}

#[test]
fn detect_probe_empty_first_iccp_does_not_leak_duplicate_iccp() {
    let base = encode_lossy_rgb(16, 16, 5);
    let vp8 = find_chunk(&chunks_of(&base), b"VP8 ").to_vec();
    let data = riff(&[
        (*b"VP8X", vp8x_payload(16, 16, 0x20)),
        (*b"ICCP", vec![]),
        (*b"VP8 ", vp8),
        (*b"ICCP", b"second-icc-must-not-leak".to_vec()),
    ]);
    let probe = zenwebp::detect::probe(&data).unwrap();
    assert_eq!(probe.icc_profile, None);
    let demux = WebPDemuxer::new(&data).unwrap();
    assert_eq!(demux.icc_profile(), Some(&[][..]));
    let mut dec = WebPDecoder::new(&data).unwrap();
    assert_eq!(dec.icc_profile().unwrap().as_deref(), Some(&[][..]));
}
