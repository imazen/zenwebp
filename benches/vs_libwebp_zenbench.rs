#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
//! Authoritative apples-to-apples interleaved `zenbench` suite:
//! `zenwebp` vs C `libwebp` (via `webpx`, linking `libwebp 1.6.0`).
//!
//! Run WITHOUT `-C target-cpu=native` so both codecs exercise their shipped
//! runtime SIMD dispatch:
//!   cargo bench --bench vs_libwebp_zenbench
//!
//! Optional `ZENWEBP_BENCH_GROUP` filter (`lossy_decode`, `lossless_decode`,
//! `lossy_encode`, `lossless_encode`, or unset for all).
//!
//! Ground rules enforced here:
//! - Same encoded WebP bytes on both decode arms (encoded by libwebp),
//!   0-bit pixel-exact equality verified before timing.
//! - Same output pixel format (`RGBA8` / `RGB8`) on both decode arms,
//!   testing both caller-buffer (`_into`) and allocating paths.
//! - Single-threaded, default preset, default runtime SIMD dispatch.

use std::path::{Path, PathBuf};
use zenbench::{Throughput, black_box};

fn codec_corpus_dir() -> PathBuf {
    if let Ok(d) = std::env::var("CODEC_CORPUS_DIR") {
        let p = PathBuf::from(d);
        assert!(p.is_dir(), "CODEC_CORPUS_DIR not found: {}", p.display());
        return p;
    }
    let home = std::env::var("HOME").expect("HOME not set");
    for candidate in [
        PathBuf::from(&home).join("work/codec-corpus"),
        PathBuf::from(&home).join(".cache/codec-corpus/v1"),
    ] {
        if candidate.is_dir() {
            return candidate;
        }
    }
    if let Ok(corpus) = codec_corpus::Corpus::new()
        && let Ok(dir) = corpus.get("gb82-sc")
        && let Some(parent) = dir.parent()
    {
        return parent.to_path_buf();
    }
    panic!("codec-corpus not found; set CODEC_CORPUS_DIR");
}

fn load_png_rgb(path: &Path) -> (Vec<u8>, u32, u32) {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().expect("read_info");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("next_frame");
    buf.truncate(info.buffer_size());
    let rgb = match info.color_type {
        png::ColorType::Rgb => buf,
        png::ColorType::Rgba => buf
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g]).collect(),
        other => panic!("unsupported color type {other:?} in {}", path.display()),
    };
    (rgb, info.width, info.height)
}

fn load_png_rgba(path: &Path) -> (Vec<u8>, u32, u32) {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().expect("read_info");
    let mut buf = vec![0u8; reader.output_buffer_size().expect("buf size")];
    let info = reader.next_frame(&mut buf).expect("next_frame");
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        other => panic!("unsupported color type {other:?} in {}", path.display()),
    };
    (rgba, info.width, info.height)
}

struct Fixture {
    name: &'static str,
    rel_path: &'static str,
}

const DECODE_LOSSY_FIXTURES: &[Fixture] = &[
    // Screenshots (1K-4K)
    Fixture {
        name: "sc_4k_wiki",
        rel_path: "png-conformance/wm_upload_wikimedia_org_a23d1e831e128dff.png",
    },
    Fixture {
        name: "sc_3k_imac",
        rel_path: "gb82-sc/imac_g3.png",
    },
    Fixture {
        name: "sc_2k_wiki",
        rel_path: "gb82-sc/codec_wiki.png",
    },
    Fixture {
        name: "sc_2k_ui",
        rel_path: "png-conformance/wm_upload_wikimedia_org_c8a458b0cef3d942.png",
    },
    Fixture {
        name: "sc_1k_term",
        rel_path: "gb82-sc/terminal.png",
    },
    // CLIC2025 2K photos
    Fixture {
        name: "ph_2k_sq",
        rel_path: "clic2025/final-test/ebfd571f1c6824316047a29cb5f376eec15f56dd51821119c1842be068a8b950.png",
    },
    Fixture {
        name: "ph_2k_43",
        rel_path: "clic2025/final-test/937476dd72f98638f34299dda5e9c252621b5e809c364692fc2934e000583286.png",
    },
    Fixture {
        name: "ph_2k_32",
        rel_path: "clic2025/final-test/ff32adfa29d4b5de26293352f53cc983d12d3ededd71fe65ca0ef0d887be65c4.png",
    },
    Fixture {
        name: "ph_2k_uw",
        rel_path: "clic2025/final-test/86127fbdb368eb28c3039cf61aff1c4cfdc4ade24070c8f2389968d5ead681e1.png",
    },
    Fixture {
        name: "ph_2k_pt",
        rel_path: "clic2025/final-test/e0d8e29cadfc99663c7d1a4a5afe20c454ec54d0d873776ec397c59405c74790.png",
    },
    // Small photos (512-576px)
    Fixture {
        name: "ph_576_baby",
        rel_path: "gb82/baby-lossless.png",
    },
    Fixture {
        name: "ph_576_city",
        rel_path: "gb82/city-lossless.png",
    },
    Fixture {
        name: "ph_576_flowers",
        rel_path: "gb82/flowers-lossless.png",
    },
    Fixture {
        name: "ph_512_cid",
        rel_path: "CID22/CID22-512/validation/792079.png",
    },
];

const DECODE_LOSSLESS_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "ph_512_cid",
        rel_path: "CID22/CID22-512/validation/792079.png",
    },
    Fixture {
        name: "ph_2k_32",
        rel_path: "clic2025/final-test/ff32adfa29d4b5de26293352f53cc983d12d3ededd71fe65ca0ef0d887be65c4.png",
    },
    Fixture {
        name: "sc_1k_term",
        rel_path: "gb82-sc/terminal.png",
    },
    Fixture {
        name: "sc_2k_wiki",
        rel_path: "gb82-sc/codec_wiki.png",
    },
    Fixture {
        name: "sc_3k_imac",
        rel_path: "gb82-sc/imac_g3.png",
    },
    Fixture {
        name: "sc_4k_wiki",
        rel_path: "png-conformance/wm_upload_wikimedia_org_a23d1e831e128dff.png",
    },
];

const ENCODE_LOSSY_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "ph_512_cid",
        rel_path: "CID22/CID22-512/validation/792079.png",
    },
    Fixture {
        name: "ph_2k_32",
        rel_path: "clic2025/final-test/ff32adfa29d4b5de26293352f53cc983d12d3ededd71fe65ca0ef0d887be65c4.png",
    },
    Fixture {
        name: "sc_1k_term",
        rel_path: "gb82-sc/terminal.png",
    },
    Fixture {
        name: "sc_2k_wiki",
        rel_path: "gb82-sc/codec_wiki.png",
    },
];

const ENCODE_LOSSLESS_FIXTURES: &[Fixture] = &[
    // Photos (512px, 576px, 2K)
    Fixture {
        name: "ph_512_cid",
        rel_path: "CID22/CID22-512/validation/792079.png",
    },
    Fixture {
        name: "ph_576_flw",
        rel_path: "gb82/flowers-lossless.png",
    },
    Fixture {
        name: "ph_2k_32",
        rel_path: "clic2025/final-test/ff32adfa29d4b5de26293352f53cc983d12d3ededd71fe65ca0ef0d887be65c4.png",
    },
    // Screenshots (1K-3K, dark/light, alpha UI)
    Fixture {
        name: "sc_1k_term",
        rel_path: "gb82-sc/terminal.png",
    },
    Fixture {
        name: "sc_2k_wiki",
        rel_path: "gb82-sc/codec_wiki.png",
    },
    Fixture {
        name: "sc_imac_dk",
        rel_path: "gb82-sc/imac_dark.png",
    },
    Fixture {
        name: "sc_gui",
        rel_path: "gb82-sc/gui.png",
    },
    // Palette & alpha graphics/diagrams (14-color, 253-color alpha, 2K alpha UI)
    Fixture {
        name: "sc_win95",
        rel_path: "gb82-sc/windows95.png",
    },
    Fixture {
        name: "wm_ui_2k",
        rel_path: "png-conformance/wm_upload_wikimedia_org_c8a458b0cef3d942.png",
    },
    Fixture {
        name: "wm_diag_1",
        rel_path: "png-conformance/wm_upload_wikimedia_org_3a9fa5185de5c6c8.png",
    },
    Fixture {
        name: "wm_diag_2",
        rel_path: "png-conformance/wm_upload_wikimedia_org_45634e241d7821a3.png",
    },
];

fn want_group(name: &str) -> bool {
    match std::env::var("ZENWEBP_BENCH_GROUP") {
        Ok(v) if !v.is_empty() => v.split(',').any(|g| g.trim() == name),
        _ => true,
    }
}

fn bench_lossy_decode(suite: &mut zenbench::Suite) {
    if !want_group("lossy_decode") {
        return;
    }
    let root = codec_corpus_dir();
    let (maj, min, pat) = webpx::version();
    eprintln!(
        "=== lossy_decode: zenwebp {} vs libwebp {maj}.{min}.{pat} (RGBA8 _into + alloc) ===",
        env!("CARGO_PKG_VERSION")
    );

    for f in DECODE_LOSSY_FIXTURES {
        let (rgb, w, h) = load_png_rgb(&root.join(f.rel_path));
        // Encode once with libwebp Q75 m4 so both decoders consume identical bytes.
        let webp = webpx::EncoderConfig::with_preset(webpx::Preset::Default, 75.0)
            .method(4)
            .encode_rgb(&rgb, w, h, webpx::Unstoppable)
            .expect("libwebp encode")
            .to_vec();

        // 0-bit pixel-exact pre-check before timing.
        let mut zen_buf = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut lib_buf = vec![0u8; (w as usize) * (h as usize) * 4];
        let stride = (w as usize) * 4;
        let dcfg = zenwebp::DecodeConfig::default();
        let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
        let mut zen_view =
            zenpixels::PixelViewMut::from_bytes(&mut zen_buf, w, h, &fmt_rgba).unwrap();
        zenwebp::DecodeRequest::new(&dcfg, &webp)
            .decode_into(&mut zen_view)
            .expect("zen decode_into");
        webpx::decode_rgba_into(&webp, &mut lib_buf, stride as u32)
            .expect("libwebp decode_rgba_into");
        assert_eq!(zen_buf, lib_buf, "0-bit lossy decode diff on {}", f.name);

        let pixels = u64::from(w) * u64::from(h);
        eprintln!(
            "  {}: {}x{} ({:.2} MPix), {} bytes [0-bit exact]",
            f.name,
            w,
            h,
            pixels as f64 / 1e6,
            webp.len()
        );

        // Caller-buffer (_into) path — zero output alloc
        let webp_into = webp.clone();
        suite.compare(format!("lossy_decode_into_{}", f.name), |group| {
            group.throughput(Throughput::Elements(pixels));
            group.throughput_unit("pixels");

            let d1 = webp_into.clone();
            group.bench("zenwebp", move |b| {
                let mut out = vec![0u8; stride * (h as usize)];
                let cfg = zenwebp::DecodeConfig::default();
                let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
                let mut view =
                    zenpixels::PixelViewMut::from_bytes(&mut out, w, h, &fmt_rgba).unwrap();
                b.iter(|| {
                    zenwebp::DecodeRequest::new(&cfg, black_box(&d1))
                        .decode_into(black_box(&mut view))
                        .unwrap();
                });
            });

            let d2 = webp_into.clone();
            group.bench("libwebp", move |b| {
                let mut out = vec![0u8; stride * (h as usize)];
                b.iter(|| {
                    webpx::decode_rgba_into(black_box(&d2), black_box(&mut out), stride as u32)
                        .unwrap();
                });
            });
        });

        // Allocating path on representative sizes
        if matches!(
            f.name,
            "sc_4k_wiki" | "sc_2k_wiki" | "ph_2k_32" | "ph_512_cid"
        ) {
            let webp_alloc = webp.clone();
            suite.compare(format!("lossy_decode_alloc_{}", f.name), |group| {
                group.throughput(Throughput::Elements(pixels));
                group.throughput_unit("pixels");

                let d1 = webp_alloc.clone();
                group.bench("zenwebp", move |b| {
                    let cfg = zenwebp::DecodeConfig::default();
                    b.iter(|| {
                        black_box(
                            zenwebp::DecodeRequest::new(&cfg, black_box(&d1))
                                .decode_rgba()
                                .unwrap(),
                        )
                    });
                });

                let d2 = webp_alloc.clone();
                group.bench("libwebp", move |b| {
                    b.iter(|| black_box(webpx::decode_rgba(black_box(&d2)).unwrap()));
                });
            });
        }
    }
}

fn bench_lossless_decode(suite: &mut zenbench::Suite) {
    if !want_group("lossless_decode") {
        return;
    }
    let root = codec_corpus_dir();
    eprintln!("=== lossless_decode: zenwebp vs libwebp (RGBA8 _into + alloc) ===");

    for f in DECODE_LOSSLESS_FIXTURES {
        let (rgba, w, h) = load_png_rgba(&root.join(f.rel_path));
        // Encode once with libwebp lossless m4 so both decoders consume identical bytes.
        let webp = webpx::EncoderConfig::new_lossless()
            .method(4)
            .quality(75.0)
            .exact(true)
            .encode_rgba(&rgba, w, h, webpx::Unstoppable)
            .expect("libwebp lossless encode")
            .to_vec();

        let stride = (w as usize) * 4;
        let mut zen_buf = vec![0u8; stride * (h as usize)];
        let mut lib_buf = vec![0u8; stride * (h as usize)];
        let dcfg = zenwebp::DecodeConfig::default();
        let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
        let mut zen_view =
            zenpixels::PixelViewMut::from_bytes(&mut zen_buf, w, h, &fmt_rgba).unwrap();
        zenwebp::DecodeRequest::new(&dcfg, &webp)
            .decode_into(&mut zen_view)
            .expect("zen decode_into");
        webpx::decode_rgba_into(&webp, &mut lib_buf, stride as u32)
            .expect("libwebp decode_rgba_into");
        assert_eq!(zen_buf, rgba, "lossless roundtrip diff on {}", f.name);
        assert_eq!(zen_buf, lib_buf, "0-bit lossless decode diff on {}", f.name);

        let pixels = u64::from(w) * u64::from(h);
        eprintln!(
            "  {}: {}x{} ({:.2} MPix), {} bytes [0-bit exact]",
            f.name,
            w,
            h,
            pixels as f64 / 1e6,
            webp.len()
        );

        let webp_into = webp.clone();
        suite.compare(format!("lossless_decode_into_{}", f.name), |group| {
            group.throughput(Throughput::Elements(pixels));
            group.throughput_unit("pixels");

            let d1 = webp_into.clone();
            group.bench("zenwebp", move |b| {
                let mut out = vec![0u8; stride * (h as usize)];
                let cfg = zenwebp::DecodeConfig::default();
                let fmt_rgba = zenpixels::PixelFormat::RGBA8_SRGB;
                let mut view =
                    zenpixels::PixelViewMut::from_bytes(&mut out, w, h, &fmt_rgba).unwrap();
                b.iter(|| {
                    zenwebp::DecodeRequest::new(&cfg, black_box(&d1))
                        .decode_into(black_box(&mut view))
                        .unwrap();
                });
            });

            let d2 = webp_into.clone();
            group.bench("libwebp", move |b| {
                let mut out = vec![0u8; stride * (h as usize)];
                b.iter(|| {
                    webpx::decode_rgba_into(black_box(&d2), black_box(&mut out), stride as u32)
                        .unwrap();
                });
            });
        });

        if matches!(f.name, "ph_512_cid" | "sc_2k_wiki" | "sc_4k_wiki") {
            let webp_alloc = webp.clone();
            suite.compare(format!("lossless_decode_alloc_{}", f.name), |group| {
                group.throughput(Throughput::Elements(pixels));
                group.throughput_unit("pixels");

                let d1 = webp_alloc.clone();
                group.bench("zenwebp", move |b| {
                    let cfg = zenwebp::DecodeConfig::default();
                    b.iter(|| {
                        black_box(
                            zenwebp::DecodeRequest::new(&cfg, black_box(&d1))
                                .decode_rgba()
                                .unwrap(),
                        )
                    });
                });

                let d2 = webp_alloc.clone();
                group.bench("libwebp", move |b| {
                    b.iter(|| black_box(webpx::decode_rgba(black_box(&d2)).unwrap()));
                });
            });
        }
    }
}

fn bench_lossy_encode(suite: &mut zenbench::Suite) {
    if !want_group("lossy_encode") {
        return;
    }
    let root = codec_corpus_dir();
    eprintln!("=== lossy_encode: zenwebp vs libwebp (default preset, q75, m0/2/4/5/6) ===");

    for f in ENCODE_LOSSY_FIXTURES {
        let (rgb, w, h) = load_png_rgb(&root.join(f.rel_path));
        let pixels = u64::from(w) * u64::from(h);

        for &m in &[0u8, 2, 4, 5, 6] {
            let label = format!("lossy_enc_{}_m{m}", f.name);
            let d1 = rgb.clone();
            let d2 = rgb.clone();
            suite.compare(label, |group| {
                group.throughput(Throughput::Elements(pixels));
                group.throughput_unit("pixels");

                group.bench("zenwebp", move |b| {
                    let cfg = zenwebp::LossyConfig::new()
                        .with_quality(75.0)
                        .with_method(m);
                    b.iter(|| {
                        black_box(
                            zenwebp::EncodeRequest::lossy(
                                &cfg,
                                black_box(&d1),
                                zenwebp::PixelLayout::Rgb8,
                                w,
                                h,
                            )
                            .encode()
                            .unwrap(),
                        )
                    });
                });

                group.bench("libwebp", move |b| {
                    b.iter(|| {
                        black_box(
                            webpx::EncoderConfig::with_preset(webpx::Preset::Default, 75.0)
                                .method(m)
                                .encode_rgb(black_box(&d2), w, h, webpx::Unstoppable)
                                .unwrap(),
                        )
                    });
                });
            });
        }
    }
}

fn bench_lossless_encode(suite: &mut zenbench::Suite) {
    if !want_group("lossless_encode") {
        return;
    }
    let root = codec_corpus_dir();
    eprintln!("=== lossless_encode: zenwebp vs libwebp (q75, exact=true, m0/2/4/5/6) ===");

    let print_sizes = std::env::var_os("ZENWEBP_BENCH_SIZES").is_some();

    for f in ENCODE_LOSSLESS_FIXTURES {
        let (rgba, w, h) = load_png_rgba(&root.join(f.rel_path));
        let pixels = u64::from(w) * u64::from(h);

        for &m in &[0u8, 2, 4, 5, 6] {
            if print_sizes {
                let cfg_check = zenwebp::LosslessConfig::new()
                    .with_quality(75.0)
                    .with_method(m)
                    .with_exact(true);
                let zen_bytes = zenwebp::EncodeRequest::lossless(
                    &cfg_check,
                    &rgba,
                    zenwebp::PixelLayout::Rgba8,
                    w,
                    h,
                )
                .encode()
                .expect("zenwebp lossless encode")
                .len();
                let lib_bytes = webpx::EncoderConfig::new_lossless()
                    .quality(75.0)
                    .method(m)
                    .exact(true)
                    .encode_rgba(&rgba, w, h, webpx::Unstoppable)
                    .expect("libwebp lossless encode")
                    .len();
                let pct = (zen_bytes as f64 - lib_bytes as f64) / lib_bytes as f64 * 100.0;
                eprintln!(
                    "  {}_m{m}: {}x{} zen={zen_bytes}B lib={lib_bytes}B ({pct:+.2}%)",
                    f.name, w, h
                );
            }

            let label = format!("lossless_enc_{}_m{m}", f.name);
            let d1 = rgba.clone();
            let d2 = rgba.clone();
            suite.compare(label, |group| {
                group.throughput(Throughput::Elements(pixels));
                group.throughput_unit("pixels");

                group.bench("zenwebp", move |b| {
                    let cfg = zenwebp::LosslessConfig::new()
                        .with_quality(75.0)
                        .with_method(m)
                        .with_exact(true);
                    b.iter(|| {
                        black_box(
                            zenwebp::EncodeRequest::lossless(
                                &cfg,
                                black_box(&d1),
                                zenwebp::PixelLayout::Rgba8,
                                w,
                                h,
                            )
                            .encode()
                            .unwrap(),
                        )
                    });
                });

                group.bench("libwebp", move |b| {
                    b.iter(|| {
                        black_box(
                            webpx::EncoderConfig::new_lossless()
                                .quality(75.0)
                                .method(m)
                                .exact(true)
                                .encode_rgba(black_box(&d2), w, h, webpx::Unstoppable)
                                .unwrap(),
                        )
                    });
                });
            });
        }
    }
}

zenbench::main!(
    bench_lossy_decode,
    bench_lossless_decode,
    bench_lossy_encode,
    bench_lossless_encode
);
