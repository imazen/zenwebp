#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
//! Multi-metric rate-distortion & lossless compression sweep: zenwebp vs libwebp (webpx).
//!
//! Lossy mode evaluates every `(image, method, quality)` cell for both `zenwebp`
//! (default `CostModel::ZenwebpDefault`) and `libwebp` (via `webpx`, default preset),
//! scoring the decoded RGB8 reconstruction against the original with:
//!   - `fast-ssim2` (SSIMULACRA2, higher is better)
//!   - `butteraugli` 3-norm (`pnorm_3`) and max-norm (`score`) (lower is better, score-only)
//!   - `zensim-a` (adopted Revision-7 `ZensimProfile::A`, higher is better)
//!   - `zensim` 0.2.7 (`ZensimProfile::latest()`, higher is better)
//!
//! Lossless mode compares `zenwebp` vs `libwebp` (`exact=true`, default `q=75`) across
//! methods and verifies 0-bit pixel-exact roundtrip through BOTH decoders on every cell.
//!
//! Usage:
//!   cargo run --release --features target-zensim --example rd_multimetric -- \
//!     --mode lossy --corpus <dir> --methods 0,2,4,5,6 --qs 10,25,35,50,65,75,85,90,95 \
//!     --threads 12 --out <tsv>
//!
//!   cargo run --release --features target-zensim --example rd_multimetric -- \
//!     --mode lossless --corpus <dir> --methods 0,1,2,4,5,6 --q 75 \
//!     --threads 12 --out <tsv>

use std::io::Write as _;
use std::path::{Path, PathBuf};

use butteraugli::{ButteraugliParams, RGB8 as BaRgb8, butteraugli};
use fast_ssim2::{PixelDescriptor as SsimDesc, PixelSlice as SsimSlice, Ssimulacra2Reference};
use imgref::ImgRef;
use rayon::prelude::*;
use zenwebp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout};

struct LoadedImage {
    name: String,
    width: u32,
    height: u32,
    /// Tightly packed RGB8 or RGBA8 pixels.
    pixels: Vec<u8>,
    has_alpha: bool,
}

fn load_png(path: &Path, keep_alpha: bool) -> Option<LoadedImage> {
    let name = path.file_stem()?.to_string_lossy().into_owned();
    let file = std::fs::File::open(path).ok()?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());

    let (pixels, has_alpha) = match info.color_type {
        png::ColorType::Rgb => (buf, false),
        png::ColorType::Rgba => {
            if keep_alpha {
                (buf, true)
            } else {
                let rgb = buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[1], p[2]])
                    .collect();
                (rgb, false)
            }
        }
        png::ColorType::Grayscale => {
            let rgb = buf.iter().flat_map(|&g| [g, g, g]).collect();
            (rgb, false)
        }
        png::ColorType::GrayscaleAlpha => {
            if keep_alpha {
                let rgba = buf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[0], p[0], p[1]])
                    .collect();
                (rgba, true)
            } else {
                let rgb = buf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[0], p[0]])
                    .collect();
                (rgb, false)
            }
        }
        _ => return None,
    };

    Some(LoadedImage {
        name,
        width: info.width,
        height: info.height,
        pixels,
        has_alpha,
    })
}

fn arg_value(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1).cloned())
}

fn parse_u8_list(s: &str) -> Vec<u8> {
    s.split(',').filter_map(|v| v.trim().parse().ok()).collect()
}

fn collect_pngs(corpus: &str) -> Vec<PathBuf> {
    let mut images: Vec<PathBuf> = std::fs::read_dir(corpus)
        .unwrap_or_else(|e| panic!("failed to read corpus {corpus}: {e}"))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "png"))
        .collect();
    images.sort();
    assert!(!images.is_empty(), "no PNGs found in {corpus}");
    images
}

struct LossyRow {
    variant: &'static str,
    image: String,
    w: u32,
    h: u32,
    m: u8,
    q: u8,
    bytes: usize,
    ssim2: f64,
    ba_p3: f64,
    ba_max: f64,
    zensim_a: f64,
    zensim_02: f64,
}

fn run_lossy(
    images: &[PathBuf],
    methods: &[u8],
    qs: &[u8],
    out_path: &str,
    pool: &rayon::ThreadPool,
) {
    let mut tsv = std::fs::File::create(out_path).expect("create --out");
    writeln!(
        tsv,
        "variant\timage\tw\th\tm\tq\tbytes\tssim2\tba_p3\tba_max\tzensim_a\tzensim_02"
    )
    .unwrap();

    let za = zensim_a::Zensim::new(zensim_a::ZensimProfile::A);
    let z02 = zensim::Zensim::new(zensim::ZensimProfile::latest());
    let ba_params = ButteraugliParams::default();

    for path in images {
        let Some(img) = load_png(path, false) else {
            eprintln!("skip (load failed): {}", path.display());
            continue;
        };
        let (w, h) = (img.width, img.height);
        let (wu, hu) = (w as usize, h as usize);
        let stride = wu * 3;

        let src_ssim_slice =
            SsimSlice::new(&img.pixels, w, h, stride, SsimDesc::RGB8_SRGB).expect("ssim2 src");
        let ssim_ref = Ssimulacra2Reference::new(&src_ssim_slice).expect("ssim2 precompute");

        let src_rgb3: &[[u8; 3]] = bytemuck::cast_slice(&img.pixels);
        let src_za_slice = zensim_a::RgbSlice::new(src_rgb3, wu, hu);
        let za_ref = za
            .precompute_reference(&src_za_slice)
            .expect("zensim-a precompute");

        let src_z02_slice = zensim::RgbSlice::new(src_rgb3, wu, hu);
        let z02_ref = z02
            .precompute_reference(&src_z02_slice)
            .expect("zensim-02 precompute");

        let src_ba: Vec<BaRgb8> = src_rgb3
            .iter()
            .map(|p| BaRgb8::new(p[0], p[1], p[2]))
            .collect();

        let mut tasks: Vec<(&'static str, u8, u8)> = Vec::new();
        for &variant in &["zen", "libwebp"] {
            for &m in methods {
                for &q in qs {
                    tasks.push((variant, m, q));
                }
            }
        }

        let mut rows: Vec<LossyRow> = pool.install(|| {
            tasks
                .par_iter()
                .map(|&(variant, m, q)| {
                    let webp = if variant == "zen" {
                        let cfg = LossyConfig::new().with_quality(f32::from(q)).with_method(m);
                        EncodeRequest::lossy(&cfg, &img.pixels, PixelLayout::Rgb8, w, h)
                            .encode()
                            .expect("zenwebp encode")
                    } else {
                        webpx::EncoderConfig::with_preset(webpx::Preset::Default, f32::from(q))
                            .method(m)
                            .encode_rgb(&img.pixels, w, h, webpx::Unstoppable)
                            .expect("libwebp encode")
                            .to_vec()
                    };

                    let (dec, dw, dh) = zenwebp::oneshot::decode_rgb(&webp).expect("decode_rgb");
                    assert_eq!((dw, dh), (w, h));
                    let n = stride * hu;
                    let dec_rgb = &dec[..n];

                    let dec_ssim_slice = SsimSlice::new(dec_rgb, w, h, stride, SsimDesc::RGB8_SRGB)
                        .expect("ssim2 dec");
                    let ssim2 = ssim_ref.compare(&dec_ssim_slice).expect("ssim2 compare");

                    let dec_rgb3: &[[u8; 3]] = bytemuck::cast_slice(dec_rgb);
                    let dec_ba: Vec<BaRgb8> = dec_rgb3
                        .iter()
                        .map(|p| BaRgb8::new(p[0], p[1], p[2]))
                        .collect();
                    let ba_res = butteraugli(
                        ImgRef::new(&src_ba, wu, hu),
                        ImgRef::new(&dec_ba, wu, hu),
                        &ba_params,
                    )
                    .expect("butteraugli");

                    let dec_za_slice = zensim_a::RgbSlice::new(dec_rgb3, wu, hu);
                    let zensim_a_score = za
                        .compute_with_ref(&za_ref, &dec_za_slice)
                        .expect("zensim-a")
                        .score();

                    let dec_z02_slice = zensim::RgbSlice::new(dec_rgb3, wu, hu);
                    let zensim_02_score = z02
                        .compute_with_ref(&z02_ref, &dec_z02_slice)
                        .expect("zensim-02")
                        .score();

                    LossyRow {
                        variant,
                        image: img.name.clone(),
                        w,
                        h,
                        m,
                        q,
                        bytes: webp.len(),
                        ssim2,
                        ba_p3: ba_res.pnorm_3,
                        ba_max: ba_res.score,
                        zensim_a: zensim_a_score,
                        zensim_02: zensim_02_score,
                    }
                })
                .collect()
        });

        rows.sort_by(|a, b| {
            a.variant
                .cmp(b.variant)
                .then(a.m.cmp(&b.m))
                .then(a.q.cmp(&b.q))
        });

        for r in &rows {
            writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.5}\t{:.5}\t{:.4}\t{:.4}",
                r.variant,
                r.image,
                r.w,
                r.h,
                r.m,
                r.q,
                r.bytes,
                r.ssim2,
                r.ba_p3,
                r.ba_max,
                r.zensim_a,
                r.zensim_02,
            )
            .unwrap();
        }
        eprintln!("done (lossy): {} ({}x{})", img.name, w, h);
    }
    eprintln!("wrote {out_path}");
}

struct LosslessRow {
    variant: &'static str,
    image: String,
    w: u32,
    h: u32,
    channels: u8,
    m: u8,
    q: u8,
    bytes: usize,
}

fn run_lossless(
    images: &[PathBuf],
    methods: &[u8],
    q: u8,
    out_path: &str,
    pool: &rayon::ThreadPool,
) {
    let mut tsv = std::fs::File::create(out_path).expect("create --out");
    writeln!(tsv, "variant\timage\tw\th\tchannels\tm\tq\tbytes").unwrap();

    for path in images {
        let Some(img) = load_png(path, true) else {
            eprintln!("skip (load failed): {}", path.display());
            continue;
        };
        let (w, h) = (img.width, img.height);
        let channels = if img.has_alpha { 4u8 } else { 3u8 };
        let layout = if img.has_alpha {
            PixelLayout::Rgba8
        } else {
            PixelLayout::Rgb8
        };

        let mut tasks: Vec<(&'static str, u8)> = Vec::new();
        for &variant in &["zen", "libwebp"] {
            for &m in methods {
                tasks.push((variant, m));
            }
        }

        let mut rows: Vec<LosslessRow> = pool.install(|| {
            tasks
                .par_iter()
                .map(|&(variant, m)| {
                    let webp = if variant == "zen" {
                        let cfg = LosslessConfig::new()
                            .with_quality(f32::from(q))
                            .with_method(m)
                            .with_exact(true);
                        EncodeRequest::lossless(&cfg, &img.pixels, layout, w, h)
                            .encode()
                            .expect("zenwebp lossless encode")
                    } else {
                        let lc = webpx::EncoderConfig::new_lossless()
                            .quality(f32::from(q))
                            .method(m)
                            .exact(true);
                        if img.has_alpha {
                            lc.encode_rgba(&img.pixels, w, h, webpx::Unstoppable)
                                .expect("libwebp lossless rgba")
                                .to_vec()
                        } else {
                            lc.encode_rgb(&img.pixels, w, h, webpx::Unstoppable)
                                .expect("libwebp lossless rgb")
                                .to_vec()
                        }
                    };

                    // 0-bit pixel-exact roundtrip check through BOTH decoders for zenwebp,
                    // and through zenwebp decoder for libwebp output.
                    if img.has_alpha {
                        let (dec_zen, dw, dh) =
                            zenwebp::oneshot::decode_rgba(&webp).expect("zen decode_rgba");
                        assert_eq!((dw, dh), (w, h));
                        assert_eq!(
                            dec_zen, img.pixels,
                            "0-bit lossless mismatch ({variant} m{m} {} via zen decoder)",
                            img.name
                        );
                        if variant == "zen" {
                            let (dec_lib, lw, lh) =
                                webpx::decode_rgba(&webp).expect("libwebp decode_rgba");
                            assert_eq!((lw, lh), (w, h));
                            assert_eq!(
                                dec_lib, img.pixels,
                                "0-bit lossless mismatch (zen m{m} {} via libwebp decoder)",
                                img.name
                            );
                        }
                    } else {
                        let (dec_zen, dw, dh) =
                            zenwebp::oneshot::decode_rgb(&webp).expect("zen decode_rgb");
                        assert_eq!((dw, dh), (w, h));
                        assert_eq!(
                            dec_zen, img.pixels,
                            "0-bit lossless mismatch ({variant} m{m} {} via zen decoder)",
                            img.name
                        );
                        if variant == "zen" {
                            let (dec_lib, lw, lh) =
                                webpx::decode_rgb(&webp).expect("libwebp decode_rgb");
                            assert_eq!((lw, lh), (w, h));
                            assert_eq!(
                                dec_lib, img.pixels,
                                "0-bit lossless mismatch (zen m{m} {} via libwebp decoder)",
                                img.name
                            );
                        }
                    }

                    LosslessRow {
                        variant,
                        image: img.name.clone(),
                        w,
                        h,
                        channels,
                        m,
                        q,
                        bytes: webp.len(),
                    }
                })
                .collect()
        });

        rows.sort_by(|a, b| a.variant.cmp(b.variant).then(a.m.cmp(&b.m)));
        for r in &rows {
            writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                r.variant, r.image, r.w, r.h, r.channels, r.m, r.q, r.bytes
            )
            .unwrap();
        }
        eprintln!(
            "done (lossless): {} ({}x{}, {}ch)",
            img.name, w, h, channels
        );
    }
    eprintln!("wrote {out_path}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = arg_value(&args, "--mode").unwrap_or_else(|| "lossy".into());
    let corpus = arg_value(&args, "--corpus").expect("--corpus <dir> required");
    let out = arg_value(&args, "--out").expect("--out <tsv> required");
    let threads: usize = arg_value(&args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    let (maj, min, pat) = webpx::version();
    eprintln!(
        "rd_multimetric: zenwebp {} vs C libwebp {maj}.{min}.{pat} (webpx), mode={mode}, threads={threads}",
        env!("CARGO_PKG_VERSION")
    );

    let images = collect_pngs(&corpus);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("rayon pool");

    match mode.as_str() {
        "lossy" => {
            let methods =
                parse_u8_list(&arg_value(&args, "--methods").unwrap_or_else(|| "0,2,4,5,6".into()));
            let qs = parse_u8_list(
                &arg_value(&args, "--qs").unwrap_or_else(|| "10,25,35,50,65,75,85,90,95".into()),
            );
            run_lossy(&images, &methods, &qs, &out, &pool);
        }
        "lossless" => {
            let methods = parse_u8_list(
                &arg_value(&args, "--methods").unwrap_or_else(|| "0,1,2,4,5,6".into()),
            );
            let q: u8 = arg_value(&args, "--q")
                .and_then(|s| s.parse().ok())
                .unwrap_or(75);
            run_lossless(&images, &methods, q, &out, &pool);
        }
        other => panic!("unknown --mode {other} (expected lossy or lossless)"),
    }
}
