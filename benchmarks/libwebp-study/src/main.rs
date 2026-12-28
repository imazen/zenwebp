use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use butteraugli::ButteraugliMetric;
use cvvdp::display::DisplayPreset;
use cvvdp::zenpsy::CvvdpSpatial;
use fast_ssim2::zenpsy::Ssimulacra2;
use zensim::zenpsy::ZenpsyMetric;
use zensim::ZensimProfile;
use zenwebp::zenpsy_api::zenpixels::{formats, PixelView};
use zenwebp::zenpsy_api::{prepare_reference, EvalOpts, FrameView, PrepareReference};
use zenwebp::{EncodeRequest, LosslessConfig, LossyConfig, PixelLayout};

unsafe extern "C" {
    fn libwebp_encoder_version() -> i32;
    fn libwebp_decoder_version() -> i32;
    fn libwebp_encode_lossy_rgb(
        rgb: *const u8,
        width: i32,
        height: i32,
        method: i32,
        quality: f32,
        out_buf: *mut *mut u8,
        out_size: *mut usize,
    ) -> i32;
    fn libwebp_encode_lossless_rgb(
        rgb: *const u8,
        width: i32,
        height: i32,
        method: i32,
        quality: f32,
        out_buf: *mut *mut u8,
        out_size: *mut usize,
    ) -> i32;
    fn libwebp_decode_rgb_into(
        data: *const u8,
        size: usize,
        out_buf: *mut u8,
        out_size: usize,
        stride: i32,
    ) -> i32;
    fn libwebp_decode_rgba_into(
        data: *const u8,
        size: usize,
        out_buf: *mut u8,
        out_size: usize,
        stride: i32,
    ) -> i32;
    fn libwebp_decode_rgb_alloc(data: *const u8, size: usize, w: *mut i32, h: *mut i32) -> *mut u8;
    fn libwebp_decode_rgba_alloc(data: *const u8, size: usize, w: *mut i32, h: *mut i32)
        -> *mut u8;
    fn libwebp_free_buf(buf: *mut u8);
}

fn lib_encode_lossy(rgb: &[u8], w: u32, h: u32, method: u8, q: f32) -> Vec<u8> {
    let mut ptr: *mut u8 = std::ptr::null_mut();
    let mut size: usize = 0;
    let ok = unsafe {
        libwebp_encode_lossy_rgb(
            rgb.as_ptr(),
            w as i32,
            h as i32,
            method as i32,
            q,
            &mut ptr,
            &mut size,
        )
    };
    assert_ne!(ok, 0, "libwebp lossy encode failed");
    let v = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
    unsafe { libwebp_free_buf(ptr) };
    v
}

fn lib_encode_lossless(rgb: &[u8], w: u32, h: u32, method: u8, q: f32) -> Vec<u8> {
    let mut ptr: *mut u8 = std::ptr::null_mut();
    let mut size: usize = 0;
    let ok = unsafe {
        libwebp_encode_lossless_rgb(
            rgb.as_ptr(),
            w as i32,
            h as i32,
            method as i32,
            q,
            &mut ptr,
            &mut size,
        )
    };
    assert_ne!(ok, 0, "libwebp lossless encode failed");
    let v = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
    unsafe { libwebp_free_buf(ptr) };
    v
}

fn lib_decode_rgb_into(webp: &[u8], out: &mut [u8], w: u32) {
    let ok = unsafe {
        libwebp_decode_rgb_into(
            webp.as_ptr(),
            webp.len(),
            out.as_mut_ptr(),
            out.len(),
            (w * 3) as i32,
        )
    };
    assert_ne!(ok, 0, "libwebp decode_rgb_into failed");
}

fn lib_decode_rgba_into(webp: &[u8], out: &mut [u8], w: u32) {
    let ok = unsafe {
        libwebp_decode_rgba_into(
            webp.as_ptr(),
            webp.len(),
            out.as_mut_ptr(),
            out.len(),
            (w * 4) as i32,
        )
    };
    assert_ne!(ok, 0, "libwebp decode_rgba_into failed");
}

fn lib_decode_rgb_alloc(webp: &[u8]) -> usize {
    let (mut w, mut h) = (0i32, 0i32);
    let ptr = unsafe { libwebp_decode_rgb_alloc(webp.as_ptr(), webp.len(), &mut w, &mut h) };
    assert!(!ptr.is_null());
    let first = unsafe { *ptr } as usize;
    unsafe { libwebp_free_buf(ptr) };
    first + (w as usize) + (h as usize)
}

fn lib_decode_rgba_alloc(webp: &[u8]) -> usize {
    let (mut w, mut h) = (0i32, 0i32);
    let ptr = unsafe { libwebp_decode_rgba_alloc(webp.as_ptr(), webp.len(), &mut w, &mut h) };
    assert!(!ptr.is_null());
    let first = unsafe { *ptr } as usize;
    unsafe { libwebp_free_buf(ptr) };
    first + (w as usize) + (h as usize)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Interleaved paired timing returning `(zen_median_ms, lib_median_ms)`.
fn time_interleaved<FZ, FL>(
    warmups: usize,
    iters: usize,
    start_lib_first: bool,
    mut f_zen: FZ,
    mut f_lib: FL,
) -> (f64, f64)
where
    FZ: FnMut(),
    FL: FnMut(),
{
    for _ in 0..warmups {
        if start_lib_first {
            f_lib();
            f_zen();
        } else {
            f_zen();
            f_lib();
        }
    }
    let mut z_times = Vec::with_capacity(iters);
    let mut l_times = Vec::with_capacity(iters);
    for i in 0..iters {
        let zen_first = (i % 2 == 0) ^ start_lib_first;
        if zen_first {
            let t0 = Instant::now();
            f_zen();
            z_times.push(t0.elapsed().as_secs_f64() * 1000.0);
            let t1 = Instant::now();
            f_lib();
            l_times.push(t1.elapsed().as_secs_f64() * 1000.0);
        } else {
            let t1 = Instant::now();
            f_lib();
            l_times.push(t1.elapsed().as_secs_f64() * 1000.0);
            let t0 = Instant::now();
            f_zen();
            z_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    (median_f64(&mut z_times), median_f64(&mut l_times))
}

fn psnr_db(orig: &[u8], dec: &[u8]) -> f64 {
    let mut mse = 0.0f64;
    for (&a, &b) in orig.iter().zip(dec.iter()) {
        let d = (a as f64) - (b as f64);
        mse += d * d;
    }
    mse /= orig.len() as f64;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    }
}

/// Piecewise-linear log-rate BD-rate over the common quality overlap interval.
/// Negative values mean `test` (`zenwebp`) uses fewer bytes at equal quality.
fn bd_rate_pct(
    base: &[(f64, usize)],
    test: &[(f64, usize)],
    higher_is_better: bool,
) -> Option<f64> {
    let mut b: Vec<(f64, f64)> = base
        .iter()
        .map(|&(s, bytes)| (if higher_is_better { s } else { -s }, (bytes as f64).ln()))
        .collect();
    let mut t: Vec<(f64, f64)> = test
        .iter()
        .map(|&(s, bytes)| (if higher_is_better { s } else { -s }, (bytes as f64).ln()))
        .collect();
    b.sort_by(|x, y| x.0.total_cmp(&y.0));
    t.sort_by(|x, y| x.0.total_cmp(&y.0));
    let lo = b.first()?.0.max(t.first()?.0);
    let hi = b.last()?.0.min(t.last()?.0);
    if !(hi > lo + 1e-6) {
        return None;
    }
    let interp = |pts: &[(f64, f64)], x: f64| -> f64 {
        for w in pts.windows(2) {
            if x >= w[0].0 && x <= w[1].0 {
                let d = (w[1].0 - w[0].0).max(1e-12);
                let f = (x - w[0].0) / d;
                return w[0].1 + f * (w[1].1 - w[0].1);
            }
        }
        pts.last().unwrap().1
    };
    let steps = 200;
    let dx = (hi - lo) / (steps as f64);
    let mut sum_diff = 0.0;
    for i in 0..=steps {
        let x = lo + (i as f64) * dx;
        let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
        sum_diff += w * (interp(&t, x) - interp(&b, x));
    }
    let avg_log_diff = (sum_diff * dx) / (hi - lo);
    Some((avg_log_diff.exp() - 1.0) * 100.0)
}

fn sorted_pngs(dir: &Path, limit: Option<usize>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    out.sort();
    if let Some(n) = limit {
        out.truncate(n);
    }
    out
}

fn dataset_dir(rel: &str) -> PathBuf {
    if let Ok(root) = std::env::var("CODEC_CORPUS_DIR") {
        let p = PathBuf::from(root).join(rel);
        if p.is_dir() {
            return p;
        }
    }
    let corpus = codec_corpus::Corpus::new().expect("codec-corpus cache unavailable");
    corpus
        .get(rel)
        .unwrap_or_else(|e| panic!("failed to fetch codec-corpus dataset `{rel}`: {e}"))
}

struct Img {
    cat: &'static str,
    name: String,
    w: u32,
    h: u32,
    rgb: Vec<u8>,
}

fn load_corpus() -> Vec<Img> {
    let per_cat_cap: Option<usize> = std::env::var("LIMIT").ok().and_then(|v| v.parse().ok());
    let cap = |default: Option<usize>| match (default, per_cat_cap) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let sets: Vec<(&'static str, Vec<PathBuf>)> = vec![
        (
            "cid22",
            sorted_pngs(&dataset_dir("CID22/CID22-512/validation"), cap(None)),
        ),
        (
            "clic2k",
            sorted_pngs(&dataset_dir("clic2025/final-test"), cap(Some(12))),
        ),
        ("gb82", sorted_pngs(&dataset_dir("gb82"), cap(Some(12)))),
        ("sc", sorted_pngs(&dataset_dir("gb82-sc"), cap(None))),
    ];
    let mut imgs = Vec::new();
    for (cat, paths) in sets {
        for p in paths {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let img = image::open(&p).unwrap().to_rgb8();
            let (w, h) = img.dimensions();
            imgs.push(Img {
                cat,
                name,
                w,
                h,
                rgb: img.into_raw(),
            });
        }
    }
    imgs
}

fn summarize_speed(label: &str, rows: &[(&str, f64, f64, f64)]) {
    let total_z: f64 = rows.iter().map(|r| r.1).sum();
    let total_l: f64 = rows.iter().map(|r| r.2).sum();
    let total_mp: f64 = rows.iter().map(|r| r.3).sum();
    let geomean_speedup =
        (rows.iter().map(|r| (r.2 / r.1).ln()).sum::<f64>() / rows.len() as f64).exp();
    let faster_cnt = rows.iter().filter(|r| r.1 < r.2).count();
    let zen_mpix_s = total_mp / (total_z / 1000.0);
    let lib_mpix_s = total_mp / (total_l / 1000.0);
    println!(
        "{:<28} | {:7.1} ms ({:5.1} MP/s) | {:7.1} ms ({:5.1} MP/s) | {:5.2}x ({:5.2}x geo) | {}/{} ({:.0}%)",
        label,
        total_z,
        zen_mpix_s,
        total_l,
        lib_mpix_s,
        total_l / total_z,
        geomean_speedup,
        faster_cnt,
        rows.len(),
        100.0 * faster_cnt as f64 / rows.len() as f64
    );
    let mut by_cat: BTreeMap<&str, Vec<(f64, f64, f64)>> = BTreeMap::new();
    for &(cat, z, l, mp) in rows {
        by_cat.entry(cat).or_default().push((z, l, mp));
    }
    for (cat, v) in by_cat {
        let tz: f64 = v.iter().map(|x| x.0).sum();
        let tl: f64 = v.iter().map(|x| x.1).sum();
        let tmp: f64 = v.iter().map(|x| x.2).sum();
        let geo = (v.iter().map(|x| (x.1 / x.0).ln()).sum::<f64>() / v.len() as f64).exp();
        let fc = v.iter().filter(|x| x.0 < x.1).count();
        println!(
            "  cat={:<6} (n={:<2})            | {:7.1} ms ({:5.1} MP/s) | {:7.1} ms ({:5.1} MP/s) | {:5.2}x ({:5.2}x geo) | {}/{}",
            cat,
            v.len(),
            tz,
            tmp / (tz / 1000.0),
            tl,
            tmp / (tl / 1000.0),
            tl / tz,
            geo,
            fc,
            v.len()
        );
    }
}

fn run_speed_parts(imgs: &[Img]) {
    // PART 2: LOSSY ENCODE SPEED
    println!(
        "\n=== PART 2: LOSSY (VP8) ENCODE SPEED (n={}, q=75, interleaved median, >1.00x = zenwebp faster) ===",
        imgs.len()
    );
    println!(
        "{:<28} | {:>22} | {:>22} | {:>18} | Faster",
        "Method", "zenwebp", "libwebp", "lib/zen speedup"
    );
    for method in [0u8, 1, 2, 3, 4, 5, 6] {
        let mut rows = Vec::with_capacity(imgs.len());
        for (idx, img) in imgs.iter().enumerate() {
            let cfg = LossyConfig::new().with_quality(75.0).with_method(method);
            let mp = (img.w as f64 * img.h as f64) / 1_000_000.0;
            let (zm, lm) = time_interleaved(
                1,
                5,
                idx % 2 == 1,
                || {
                    let v = EncodeRequest::lossy(
                        &cfg,
                        black_box(&img.rgb),
                        PixelLayout::Rgb8,
                        img.w,
                        img.h,
                    )
                    .encode()
                    .unwrap();
                    black_box(v.len());
                },
                || {
                    let v = lib_encode_lossy(black_box(&img.rgb), img.w, img.h, method, 75.0);
                    black_box(v.len());
                },
            );
            rows.push((img.cat, zm, lm, mp));
        }
        summarize_speed(&format!("VP8 lossy m{method} q75"), &rows);
    }

    // PART 3: LOSSY DECODE SPEED (RGB8 & RGBA8, into & alloc, libwebp-encoded & zenwebp-encoded)
    println!(
        "\n=== PART 3: LOSSY (VP8) DECODE SPEED (n={}, q=75, interleaved median, >1.00x = zenwebp faster) ===",
        imgs.len()
    );
    println!(
        "{:<28} | {:>22} | {:>22} | {:>18} | Faster",
        "Decode Case", "zenwebp", "libwebp", "lib/zen speedup"
    );
    let lib_vp8: Vec<Vec<u8>> = imgs
        .iter()
        .map(|i| lib_encode_lossy(&i.rgb, i.w, i.h, 4, 75.0))
        .collect();
    let zen_vp8: Vec<Vec<u8>> = imgs
        .iter()
        .map(|i| {
            EncodeRequest::lossy(
                &LossyConfig::new().with_quality(75.0).with_method(4),
                &i.rgb,
                PixelLayout::Rgb8,
                i.w,
                i.h,
            )
            .encode()
            .unwrap()
        })
        .collect();

    let mut lossy_diffs = 0usize;
    for (idx, img) in imgs.iter().enumerate() {
        for bytes in [&lib_vp8[idx], &zen_vp8[idx]] {
            let mut z_out = vec![0u8; (img.w * img.h * 3) as usize];
            let mut l_out = vec![0u8; (img.w * img.h * 3) as usize];
            let fmt = zenpixels::PixelFormat::RGB8_SRGB;
            let mut zv =
                zenpixels::PixelViewMut::from_bytes(&mut z_out, img.w, img.h, &fmt).unwrap();
            zenwebp::decoder::decode_into(bytes, &mut zv).unwrap();
            lib_decode_rgb_into(bytes, &mut l_out, img.w);
            if z_out != l_out {
                lossy_diffs += 1;
            }
        }
    }
    assert_eq!(lossy_diffs, 0, "lossy decoder pixel mismatch vs libwebp!");
    println!(
        "  [verified: 0 pixel diffs across {} lossy bitstreams (both libwebp & zenwebp encoded)]",
        imgs.len() * 2
    );

    for (src_label, streams) in [("libwebp-enc", &lib_vp8), ("zenwebp-enc", &zen_vp8)] {
        let mut r_rgb_into = Vec::new();
        let mut r_rgba_into = Vec::new();
        let mut r_rgb_alloc = Vec::new();
        let mut r_rgba_alloc = Vec::new();
        for (idx, img) in imgs.iter().enumerate() {
            let wb = &streams[idx];
            let mp = (img.w as f64 * img.h as f64) / 1_000_000.0;
            let mut z_rgb = vec![0u8; (img.w * img.h * 3) as usize];
            let mut l_rgb = vec![0u8; (img.w * img.h * 3) as usize];
            let rgb_fmt = zenpixels::PixelFormat::RGB8_SRGB;
            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let mut zv =
                        zenpixels::PixelViewMut::from_bytes(&mut z_rgb, img.w, img.h, &rgb_fmt)
                            .unwrap();
                    zenwebp::decoder::decode_into(black_box(wb), &mut zv).unwrap();
                    black_box(z_rgb[0]);
                },
                || {
                    lib_decode_rgb_into(black_box(wb), &mut l_rgb, img.w);
                    black_box(l_rgb[0]);
                },
            );
            r_rgb_into.push((img.cat, zm, lm, mp));

            let mut z_rgba = vec![0u8; (img.w * img.h * 4) as usize];
            let mut l_rgba = vec![0u8; (img.w * img.h * 4) as usize];
            let rgba_fmt = zenpixels::PixelFormat::RGBA8_SRGB;
            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let mut zv =
                        zenpixels::PixelViewMut::from_bytes(&mut z_rgba, img.w, img.h, &rgba_fmt)
                            .unwrap();
                    zenwebp::decoder::decode_into(black_box(wb), &mut zv).unwrap();
                    black_box(z_rgba[0]);
                },
                || {
                    lib_decode_rgba_into(black_box(wb), &mut l_rgba, img.w);
                    black_box(l_rgba[0]);
                },
            );
            r_rgba_into.push((img.cat, zm, lm, mp));

            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let v = zenwebp::decoder::decode_rgb(black_box(wb)).unwrap();
                    black_box(v.as_contiguous_bytes().unwrap()[0]);
                },
                || {
                    black_box(lib_decode_rgb_alloc(black_box(wb)));
                },
            );
            r_rgb_alloc.push((img.cat, zm, lm, mp));

            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let v = zenwebp::decoder::decode_rgba(black_box(wb)).unwrap();
                    black_box(v.as_contiguous_bytes().unwrap()[0]);
                },
                || {
                    black_box(lib_decode_rgba_alloc(black_box(wb)));
                },
            );
            r_rgba_alloc.push((img.cat, zm, lm, mp));
        }
        summarize_speed(&format!("VP8 {src_label} RGB into"), &r_rgb_into);
        summarize_speed(&format!("VP8 {src_label} RGBA into"), &r_rgba_into);
        summarize_speed(&format!("VP8 {src_label} RGB alloc"), &r_rgb_alloc);
        summarize_speed(&format!("VP8 {src_label} RGBA alloc"), &r_rgba_alloc);
    }

    // VP8+ALPH lossy+alpha RGBA decode (directly exercises DispatchAlpha_SSE2 / apply_alpha SIMD RMW).
    let zen_vp8_alpha: Vec<Vec<u8>> = imgs
        .iter()
        .map(|img| {
            let mut rgba = Vec::with_capacity((img.w * img.h * 4) as usize);
            for (i, px) in img.rgb.chunks_exact(3).enumerate() {
                let x = i as u32 % img.w;
                let y = i as u32 / img.w;
                let a = ((x.wrapping_mul(3) ^ y.wrapping_mul(5)) & 0xff) as u8;
                rgba.extend_from_slice(&[px[0], px[1], px[2], a]);
            }
            let cfg = zenwebp::LossyConfig::new()
                .with_quality(75.0)
                .with_method(4);
            zenwebp::EncodeRequest::lossy(&cfg, &rgba, zenwebp::PixelLayout::Rgba8, img.w, img.h)
                .encode()
                .unwrap()
        })
        .collect();
    let mut alpha_diffs = 0usize;
    let mut r_alpha_into = Vec::new();
    let rgba_fmt = zenpixels::PixelFormat::RGBA8_SRGB;
    for (idx, img) in imgs.iter().enumerate() {
        let wb = &zen_vp8_alpha[idx];
        let mp = (img.w as f64 * img.h as f64) / 1_000_000.0;
        let mut z_rgba = vec![0u8; (img.w * img.h * 4) as usize];
        let mut l_rgba = vec![0u8; (img.w * img.h * 4) as usize];
        let (zm, lm) = time_interleaved(
            3,
            15,
            idx % 2 == 1,
            || {
                let mut zv =
                    zenpixels::PixelViewMut::from_bytes(&mut z_rgba, img.w, img.h, &rgba_fmt)
                        .unwrap();
                zenwebp::decoder::decode_into(black_box(wb), &mut zv).unwrap();
                black_box(z_rgba[0]);
            },
            || {
                lib_decode_rgba_into(black_box(wb), &mut l_rgba, img.w);
                black_box(l_rgba[0]);
            },
        );
        if z_rgba != l_rgba {
            alpha_diffs += 1;
        }
        r_alpha_into.push((img.cat, zm, lm, mp));
    }
    assert_eq!(
        alpha_diffs, 0,
        "lossy+alpha decoder pixel mismatch vs libwebp!"
    );
    summarize_speed("VP8+ALPH RGBA into", &r_alpha_into);
}

fn run_lossless_parts(imgs: &[Img]) {
    // PART 4: LOSSLESS (VP8L) ENCODE SPEED & SIZE
    println!(
        "\n=== PART 4: LOSSLESS (VP8L) ENCODE SPEED & SIZE (n={}, >1.00x speed = zen faster, <1.00x size = zen smaller) ===",
        imgs.len()
    );
    println!(
        "{:<24} | {:>9} | {:>9} | {:>16} | {:>10} | {:>10} | SizeRatio",
        "Method / Q", "zen ms", "lib ms", "lib/zen speed", "zen bytes", "lib bytes"
    );
    let mut lib_vp8l_m4 = Vec::with_capacity(imgs.len());
    let mut zen_vp8l_m4 = Vec::with_capacity(imgs.len());
    for &(method, q, iters) in &[
        (0u8, 75.0f32, 3usize),
        (1, 75.0, 3),
        (2, 75.0, 3),
        (3, 75.0, 3),
        (4, 75.0, 3),
        (5, 75.0, 3),
        (6, 75.0, 3),
        (6, 100.0, 1),
    ] {
        let mut s_rows = Vec::with_capacity(imgs.len());
        let mut z_total_b = 0usize;
        let mut l_total_b = 0usize;
        let mut by_cat_b: BTreeMap<&str, (usize, usize, f64, f64)> = BTreeMap::new();
        for (idx, img) in imgs.iter().enumerate() {
            let cfg = LosslessConfig::new().with_quality(q).with_method(method);
            let mut z_bytes = Vec::new();
            let mut l_bytes = Vec::new();
            let (zm, lm) = time_interleaved(
                1,
                iters,
                idx % 2 == 1,
                || {
                    z_bytes = EncodeRequest::lossless(
                        &cfg,
                        black_box(&img.rgb),
                        PixelLayout::Rgb8,
                        img.w,
                        img.h,
                    )
                    .encode()
                    .unwrap();
                    black_box(z_bytes.len());
                },
                || {
                    l_bytes = lib_encode_lossless(black_box(&img.rgb), img.w, img.h, method, q);
                    black_box(l_bytes.len());
                },
            );
            // Independent decode roundtrip verification via libwebp
            let mut check = vec![0u8; (img.w * img.h * 3) as usize];
            lib_decode_rgb_into(&z_bytes, &mut check, img.w);
            assert_eq!(
                check, img.rgb,
                "lossless roundtrip mismatch on {} m{} q{}",
                img.name, method, q
            );

            z_total_b += z_bytes.len();
            l_total_b += l_bytes.len();
            let e = by_cat_b.entry(img.cat).or_insert((0, 0, 0.0, 0.0));
            e.0 += z_bytes.len();
            e.1 += l_bytes.len();
            e.2 += zm;
            e.3 += lm;
            s_rows.push((img.cat, zm, lm));
            if method == 4 && (q - 75.0).abs() < 0.1 {
                lib_vp8l_m4.push(l_bytes);
                zen_vp8l_m4.push(z_bytes);
            }
        }
        let tz: f64 = s_rows.iter().map(|r| r.1).sum();
        let tl: f64 = s_rows.iter().map(|r| r.2).sum();
        let geo =
            (s_rows.iter().map(|r| (r.2 / r.1).ln()).sum::<f64>() / s_rows.len() as f64).exp();
        println!(
            "VP8L m{} q{:<3} ALL        | {:8.1} | {:8.1} | {:5.2}x ({:4.2}x geo) | {:10} | {:10} | {:6.4}x ({:+.2}%)",
            method,
            q as u32,
            tz,
            tl,
            tl / tz,
            geo,
            z_total_b,
            l_total_b,
            z_total_b as f64 / l_total_b as f64,
            ((z_total_b as f64 / l_total_b as f64) - 1.0) * 100.0
        );
        for (cat, (zb, lb, zm, lm)) in by_cat_b {
            println!(
                "  cat={:<6}             | {:8.1} | {:8.1} | {:5.2}x            | {:10} | {:10} | {:6.4}x ({:+.2}%)",
                cat,
                zm,
                lm,
                lm / zm,
                zb,
                lb,
                zb as f64 / lb as f64,
                ((zb as f64 / lb as f64) - 1.0) * 100.0
            );
        }
    }

    // PART 5: LOSSLESS (VP8L) DECODE SPEED
    println!(
        "\n=== PART 5: LOSSLESS (VP8L) DECODE SPEED (n={}, m4 q75 streams, >1.00x = zenwebp faster) ===",
        imgs.len()
    );
    println!(
        "{:<28} | {:>22} | {:>22} | {:>18} | Faster",
        "Decode Case", "zenwebp", "libwebp", "lib/zen speedup"
    );
    for (src_label, streams) in [("libwebp-enc", &lib_vp8l_m4), ("zenwebp-enc", &zen_vp8l_m4)] {
        let mut r_rgb_into = Vec::new();
        let mut r_rgba_into = Vec::new();
        let mut r_rgba_alloc = Vec::new();
        for (idx, img) in imgs.iter().enumerate() {
            let wb = &streams[idx];
            let mp = (img.w as f64 * img.h as f64) / 1_000_000.0;
            let mut z_rgb = vec![0u8; (img.w * img.h * 3) as usize];
            let mut l_rgb = vec![0u8; (img.w * img.h * 3) as usize];
            let rgb_fmt = zenpixels::PixelFormat::RGB8_SRGB;
            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let mut zv =
                        zenpixels::PixelViewMut::from_bytes(&mut z_rgb, img.w, img.h, &rgb_fmt)
                            .unwrap();
                    zenwebp::decoder::decode_into(black_box(wb), &mut zv).unwrap();
                    black_box(z_rgb[0]);
                },
                || {
                    lib_decode_rgb_into(black_box(wb), &mut l_rgb, img.w);
                    black_box(l_rgb[0]);
                },
            );
            assert_eq!(z_rgb, l_rgb, "VP8L decode mismatch on {}", img.name);
            r_rgb_into.push((img.cat, zm, lm, mp));

            let mut z_rgba = vec![0u8; (img.w * img.h * 4) as usize];
            let mut l_rgba = vec![0u8; (img.w * img.h * 4) as usize];
            let rgba_fmt = zenpixels::PixelFormat::RGBA8_SRGB;
            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let mut zv =
                        zenpixels::PixelViewMut::from_bytes(&mut z_rgba, img.w, img.h, &rgba_fmt)
                            .unwrap();
                    zenwebp::decoder::decode_into(black_box(wb), &mut zv).unwrap();
                    black_box(z_rgba[0]);
                },
                || {
                    lib_decode_rgba_into(black_box(wb), &mut l_rgba, img.w);
                    black_box(l_rgba[0]);
                },
            );
            r_rgba_into.push((img.cat, zm, lm, mp));

            let (zm, lm) = time_interleaved(
                3,
                15,
                idx % 2 == 1,
                || {
                    let v = zenwebp::decoder::decode_rgba(black_box(wb)).unwrap();
                    black_box(v.as_contiguous_bytes().unwrap()[0]);
                },
                || {
                    black_box(lib_decode_rgba_alloc(black_box(wb)));
                },
            );
            r_rgba_alloc.push((img.cat, zm, lm, mp));
        }
        summarize_speed(&format!("VP8L {src_label} RGB into"), &r_rgb_into);
        summarize_speed(&format!("VP8L {src_label} RGBA into"), &r_rgba_into);
        summarize_speed(&format!("VP8L {src_label} RGBA alloc"), &r_rgba_alloc);
    }
}

#[derive(Clone, Copy)]
struct Pt {
    bytes: usize,
    ssim2: f64,
    ba_p3: f64,
    ba_max: f64,
    cvvdp: f64,
    zen_b: f64,
    psnr: f64,
}

fn score_all(
    orig: &[u8],
    w: u32,
    h: u32,
    webp: &[u8],
    p_ssim2: &mut zenwebp::zenpsy_api::PreparedReference<
        <Ssimulacra2 as PrepareReference>::Prepared,
    >,
    p_ba: &mut zenwebp::zenpsy_api::PreparedReference<
        <ButteraugliMetric as PrepareReference>::Prepared,
    >,
    p_cvvdp: &mut zenwebp::zenpsy_api::PreparedReference<
        <CvvdpSpatial as PrepareReference>::Prepared,
    >,
    p_zenb: &mut zenwebp::zenpsy_api::PreparedReference<
        <ZenpsyMetric as PrepareReference>::Prepared,
    >,
) -> Pt {
    // Decode with libwebp as independent reference decoder for both encoders.
    let mut dec = vec![0u8; (w * h * 3) as usize];
    lib_decode_rgb_into(webp, &mut dec, w);
    let psnr = psnr_db(orig, &dec);
    let cand = FrameView::from(PixelView::from_bytes(&dec, w, h, &formats::RGB8_SRGB).unwrap());
    let opts = EvalOpts::new();
    let mut ssim2 = 0.0;
    p_ssim2
        .with_evaluation(&cand, opts, &mut |v| {
            ssim2 = v.score("ssimulacra2").unwrap().value;
            Ok(())
        })
        .unwrap();
    let mut ba_p3 = 0.0;
    let mut ba_max = 0.0;
    p_ba.with_evaluation(&cand, opts, &mut |v| {
        ba_p3 = v.score("butteraugli_pnorm3").unwrap().value;
        ba_max = v.score("butteraugli_max").unwrap().value;
        Ok(())
    })
    .unwrap();
    let mut cvvdp = 0.0;
    p_cvvdp
        .with_evaluation(&cand, opts, &mut |v| {
            cvvdp = v.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
    let mut zen_b = 0.0;
    p_zenb
        .with_evaluation(&cand, opts, &mut |v| {
            zen_b = v.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
    Pt {
        bytes: webp.len(),
        ssim2,
        ba_p3,
        ba_max,
        cvvdp,
        zen_b,
        psnr,
    }
}

fn run_quality_part(imgs: &[Img]) {
    let qs = [15.0f32, 25.0, 40.0, 55.0, 70.0, 82.0, 92.0];
    let methods = [0u8, 1, 2, 3, 4, 5, 6];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let mut per_img: Vec<Option<(BTreeMap<u8, Vec<Pt>>, BTreeMap<u8, Vec<Pt>>)>> =
        (0..imgs.len()).map(|_| None).collect();
    let results_mutex = std::sync::Mutex::new(&mut per_img);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let next_idx = &next_idx;
            let results_mutex = &results_mutex;
            s.spawn(move || {
                let m_ssim2 = Ssimulacra2;
                let m_ba = ButteraugliMetric::new();
                let m_cvvdp = CvvdpSpatial::new(DisplayPreset::StandardFhd);
                let m_zenb = ZenpsyMetric::new(ZensimProfile::B);
                loop {
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= imgs.len() {
                        break;
                    }
                    let img = &imgs[idx];
                    let rv = FrameView::from(
                        PixelView::from_bytes(&img.rgb, img.w, img.h, &formats::RGB8_SRGB).unwrap(),
                    );
                    let mut p_ssim2 = prepare_reference(&m_ssim2, &rv, EvalOpts::new()).unwrap();
                    let mut p_ba = prepare_reference(&m_ba, &rv, EvalOpts::new()).unwrap();
                    let mut p_cvvdp = prepare_reference(&m_cvvdp, &rv, EvalOpts::new()).unwrap();
                    let mut p_zenb = prepare_reference(&m_zenb, &rv, EvalOpts::new()).unwrap();

                    let mut lmap = BTreeMap::new();
                    let mut zmap = BTreeMap::new();
                    for &m in &methods {
                        let mut lpts = Vec::with_capacity(qs.len());
                        let mut zpts = Vec::with_capacity(qs.len());
                        for &q in &qs {
                            let wl = lib_encode_lossy(&img.rgb, img.w, img.h, m, q);
                            lpts.push(score_all(
                                &img.rgb,
                                img.w,
                                img.h,
                                &wl,
                                &mut p_ssim2,
                                &mut p_ba,
                                &mut p_cvvdp,
                                &mut p_zenb,
                            ));

                            let wz = EncodeRequest::lossy(
                                &LossyConfig::new().with_quality(q).with_method(m),
                                &img.rgb,
                                PixelLayout::Rgb8,
                                img.w,
                                img.h,
                            )
                            .encode()
                            .unwrap();
                            zpts.push(score_all(
                                &img.rgb,
                                img.w,
                                img.h,
                                &wz,
                                &mut p_ssim2,
                                &mut p_ba,
                                &mut p_cvvdp,
                                &mut p_zenb,
                            ));
                        }
                        lmap.insert(m, lpts);
                        zmap.insert(m, zpts);
                    }
                    results_mutex.lock().unwrap()[idx] = Some((lmap, zmap));
                }
            });
        }
    });

    let mut lib_curves: BTreeMap<u8, Vec<Vec<Pt>>> = BTreeMap::new();
    let mut zen_curves: BTreeMap<u8, Vec<Vec<Pt>>> = BTreeMap::new();
    for &m in &methods {
        lib_curves.insert(m, Vec::with_capacity(imgs.len()));
        zen_curves.insert(m, Vec::with_capacity(imgs.len()));
    }
    for slot in per_img {
        let (mut lmap, mut zmap) = slot.unwrap();
        for &m in &methods {
            lib_curves
                .get_mut(&m)
                .unwrap()
                .push(lmap.remove(&m).unwrap());
            zen_curves
                .get_mut(&m)
                .unwrap()
                .push(zmap.remove(&m).unwrap());
        }
    }

    println!(
        "\n=== PART 1: LOSSY (VP8) QUALITY & BD-RATE (n={}, 7 QPs: 15..92) | NEGATIVE BD-RATE = ZENWEBP SMALLER AT SAME QUALITY ===",
        imgs.len()
    );
    println!(
        "{:<22} |  SSIM2  |   BA3   |  BAmax  |  CVVDP  |  ZenB   | Mean5  |  PSNR  | Win5",
        "Comparison"
    );

    let comps = [
        ("zen m0 vs lib m0", 0u8, 0u8),
        ("zen m1 vs lib m1", 1, 1),
        ("zen m2 vs lib m2", 2, 2),
        ("zen m3 vs lib m3", 3, 3),
        ("zen m4 vs lib m4", 4, 4),
        ("zen m5 vs lib m5", 5, 5),
        ("zen m6 vs lib m6", 6, 6),
        ("zen m3 vs lib m4", 3, 4),
        ("zen m4 vs lib m6", 4, 6),
        ("zen m5 vs lib m6", 5, 6),
    ];

    for (label, zm, lm) in comps {
        let z_all = &zen_curves[&zm];
        let l_all = &lib_curves[&lm];
        let mut sums = [0.0f64; 6];
        let mut cnts = [0usize; 6];
        let mut wins_mean5 = 0usize;
        let mut cat_sums: BTreeMap<&str, ([f64; 6], [usize; 6], usize)> = BTreeMap::new();
        for (idx, img) in imgs.iter().enumerate() {
            let b = &l_all[idx];
            let t = &z_all[idx];
            let pairs = [
                (
                    b.iter().map(|p| (p.ssim2, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.ssim2, p.bytes)).collect::<Vec<_>>(),
                    true,
                ),
                (
                    b.iter().map(|p| (p.ba_p3, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.ba_p3, p.bytes)).collect::<Vec<_>>(),
                    false,
                ),
                (
                    b.iter().map(|p| (p.ba_max, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.ba_max, p.bytes)).collect::<Vec<_>>(),
                    false,
                ),
                (
                    b.iter().map(|p| (p.cvvdp, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.cvvdp, p.bytes)).collect::<Vec<_>>(),
                    true,
                ),
                (
                    b.iter().map(|p| (p.zen_b, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.zen_b, p.bytes)).collect::<Vec<_>>(),
                    true,
                ),
                (
                    b.iter().map(|p| (p.psnr, p.bytes)).collect::<Vec<_>>(),
                    t.iter().map(|p| (p.psnr, p.bytes)).collect::<Vec<_>>(),
                    true,
                ),
            ];
            let entry = cat_sums.entry(img.cat).or_insert(([0.0; 6], [0; 6], 0));
            let mut m5_sum = 0.0;
            let mut m5_cnt = 0usize;
            for (i, (bp, tp, hib)) in pairs.iter().enumerate() {
                if let Some(v) = bd_rate_pct(bp, tp, *hib) {
                    sums[i] += v;
                    cnts[i] += 1;
                    entry.0[i] += v;
                    entry.1[i] += 1;
                    if i < 5 {
                        m5_sum += v;
                        m5_cnt += 1;
                    }
                }
            }
            if m5_cnt > 0 && m5_sum < 0.0 {
                wins_mean5 += 1;
                entry.2 += 1;
            }
        }
        let f = |i: usize| sums[i] / cnts[i].max(1) as f64;
        let mean5 = (f(0) + f(1) + f(2) + f(3) + f(4)) / 5.0;
        println!(
            "{:<22} | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {}/{}",
            label,
            f(0),
            f(1),
            f(2),
            f(3),
            f(4),
            mean5,
            f(5),
            wins_mean5,
            imgs.len()
        );
        if zm == lm {
            for (cat, (cs, cc, cw)) in cat_sums {
                let cf = |i: usize| cs[i] / cc[i].max(1) as f64;
                let cm5 = (cf(0) + cf(1) + cf(2) + cf(3) + cf(4)) / 5.0;
                println!(
                    "  cat={:<6} (n={:<2})      | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {:+6.2}% | {}/{}",
                    cat,
                    cc[0],
                    cf(0),
                    cf(1),
                    cf(2),
                    cf(3),
                    cf(4),
                    cm5,
                    cf(5),
                    cw,
                    cc[0]
                );
            }
        }
    }

    // Same-Q size & score summary at q=70 (index 4)
    println!("\n=== SAME-QUALITY SNAPSHOT AT q=70 (n={}) ===", imgs.len());
    println!(
        "{:<12} | SizeRatio | dSSIM2 | dBA3   | dCVVDP | dZenB  | dPSNR",
        "Method"
    );
    for &m in &methods {
        let z_all = &zen_curves[&m];
        let l_all = &lib_curves[&m];
        let (mut zb, mut lb) = (0usize, 0usize);
        let (mut ds, mut db, mut dc, mut dz, mut dp) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for idx in 0..imgs.len() {
            let z = z_all[idx][4];
            let l = l_all[idx][4];
            zb += z.bytes;
            lb += l.bytes;
            ds += z.ssim2 - l.ssim2;
            db += z.ba_p3 - l.ba_p3;
            dc += z.cvvdp - l.cvvdp;
            dz += z.zen_b - l.zen_b;
            dp += z.psnr - l.psnr;
        }
        let n = imgs.len() as f64;
        println!(
            "VP8 m{} q70   | {:+7.2}%  | {:+6.2} | {:+6.3} | {:+6.3} | {:+6.2} | {:+5.2}",
            m,
            ((zb as f64 / lb as f64) - 1.0) * 100.0,
            ds / n,
            db / n,
            dc / n,
            dz / n,
            dp / n
        );
    }
}

fn main() {
    let enc_ver = unsafe { libwebp_encoder_version() };
    let dec_ver = unsafe { libwebp_decoder_version() };
    println!(
        "libwebp version: enc={}.{}.{} dec={}.{}.{}",
        (enc_ver >> 16) & 0xff,
        (enc_ver >> 8) & 0xff,
        enc_ver & 0xff,
        (dec_ver >> 16) & 0xff,
        (dec_ver >> 8) & 0xff,
        dec_ver & 0xff,
    );
    let imgs = load_corpus();
    let total_mp: f64 = imgs
        .iter()
        .map(|i| (i.w as f64 * i.h as f64) / 1_000_000.0)
        .sum();
    println!(
        "Loaded {} standard public corpus images ({:.1} MPix total: CID22 val + CLIC2025 final-test + gb82 + gb82-sc)",
        imgs.len(),
        total_mp
    );
    let part = std::env::var("PART").unwrap_or_else(|_| "all".into());
    if part == "all" || part == "quality" {
        run_quality_part(&imgs);
    }
    if part == "all" || part == "speed" || part == "lossy" {
        run_speed_parts(&imgs);
    }
    if part == "all" || part == "speed" || part == "lossless" {
        run_lossless_parts(&imgs);
    }
}
