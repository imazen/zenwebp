//! Find the FIRST EMITTED macroblock divergence vs libwebp (#38).
//!
//! Decodes zenwebp's (`StrictLibwebpParity`) and libwebp's encodes of the same
//! source and diffs reconstructed pixels per macroblock. The first differing MB
//! is the clean root to trace: everything before it is byte-identical, so its
//! prediction inputs and neighbour context are provably shared.
//!
//! Usage: move to examples/ or add an [[example]] entry, then:
//!   cargo run --release --example mbpixdiff -- \
//!       [image.png] [quality] [method] [sns] [filter] [segments]
//! Defaults: q40 m6 sns0 flt0 segs1.
//!
//! ## Why this exists (read before tracing #38 by hand)
//!
//! zenwebp calls `pick_best_intra16`/`pick_best_intra4` ~4x per macroblock (the
//! I16 candidate, the I4-bail's `i16_score` probe, `intra16_d`, ...), each with
//! DIFFERENT evolving state. So `MB_DEBUG` output MIXES emission and probe
//! calls, and a probe's numbers look exactly like a real divergence. On
//! 2026-07-15 that cost a long trace of mb(3,0) at q40/m6 which turned out to
//! be a probe — zen emits the same mode as libwebp there. The first real
//! emitted divergence was mb(11,8).
//!
//! So: run THIS first to get the MB, then point `MB_DEBUG` at that MB only.
//! Do not trust a per-MB debug print until this tool says the MB diverges.
//!
//! Caveat: a byte-parity failure with NO per-MB pixel difference means the
//! divergence is header/probability-only, not mode/coefficient — trace with
//! `dev/bitexact_diff.rs` instead.

use zenwebp::{CostModel, EncodeRequest, LossyConfig, PixelLayout};

/// Same generator as `dev/byteparity_sweep.rs` — `synth:WxH:SEED` image specs
/// reproduce the sweep's synthetic cells exactly. (#38)
fn synth(w: u32, h: u32, seed: u32) -> (Vec<u8>, u32, u32) {
    let mut px = Vec::with_capacity((w as usize) * (h as usize) * 3);
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    for y in 0..h {
        for x in 0..w {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let n = (s >> 24) as u8 / 8;
            let r = ((x * 255 / w.max(1)) as u8).wrapping_add(n);
            let g = ((y * 255 / h.max(1)) as u8).wrapping_add(n);
            let b = (((x + y) * 255 / (w + h).max(1)) as u8).wrapping_add(n);
            px.extend_from_slice(&[r, g, b]);
        }
    }
    (px, w, h)
}

/// Same loader as `dev/bitexact_diff.rs` (the `png` crate is the dev-dep; the
/// `image` crate is not available here). `synth:WxH:SEED` specs generate the
/// byteparity_sweep synthetic images instead of reading a file.
fn load(path: &str) -> (Vec<u8>, u32, u32) {
    if let Some(spec) = path.strip_prefix("synth:") {
        let (dims, seed) = spec.split_once(':').expect("synth:WxH:SEED");
        let (w, h) = dims.split_once('x').expect("synth:WxH:SEED");
        return synth(
            w.parse().unwrap(),
            h.parse().unwrap(),
            seed.parse().unwrap(),
        );
    }
    let file = std::fs::File::open(path).unwrap();
    let mut d = png::Decoder::new(std::io::BufReader::new(file));
    d.set_transformations(png::Transformations::normalize_to_color8());
    let mut r = d.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => buf,
        png::ColorType::Rgba => buf
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g]).collect(),
        _ => unreachable!(),
    };
    (rgb, info.width, info.height)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let img_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("/home/lilith/.cache/codec-corpus/v1/CID22/CID22-512/validation/382297.png");
    let q: u8 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    let m: u8 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);
    // The config axis matters as much as q/m: after the Cat5/Cat6 fix the sns=0
    // configs are ~98% byte-identical, and 201 of the 237 remaining failures
    // live in the SNS + filter + multi-segment cells (sns30/flt20/segs2 and
    // sns50/flt60/segs4). Those were untraceable while this was hardcoded.
    let sns: u8 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    let flt: u8 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
    let segs: u8 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(1);
    let sharp: u8 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0);
    let plim: Option<u8> = args.get(8).and_then(|s| s.parse().ok());

    let (rgb, w, h) = load(img_path);
    let (mb_w, mb_h) = (w.div_ceil(16) as usize, h.div_ceil(16) as usize);
    println!(
        "image: {img_path} {w}x{h} ({mb_w}x{mb_h} MBs) q{q} m{m} sns{sns} flt{flt} segs{segs}"
    );

    let cfg = LossyConfig::new()
        .with_quality(f32::from(q))
        .with_method(m)
        .with_segments(segs)
        .with_sns_strength(sns)
        .with_filter_strength(flt)
        .with_filter_sharpness(sharp)
        .with_cost_model(CostModel::StrictLibwebpParity);
    let cfg = if let Some(p) = plim {
        cfg.with_partition_limit(p)
    } else {
        cfg
    };
    let zen = EncodeRequest::lossy(&cfg, &rgb, PixelLayout::Rgb8, w, h)
        .encode()
        .unwrap();
    let lib = webpx::EncoderConfig::new()
        .quality(f32::from(q))
        .method(m)
        .segments(segs)
        .sns_strength(sns)
        .filter_strength(flt)
        .filter_sharpness(sharp)
        .partition_limit(plim.unwrap_or(0))
        .encode_rgb(&rgb, w, h, webpx::Unstoppable)
        .unwrap();
    println!(
        "bytes: zen={} lib={} {}",
        zen.len(),
        lib.len(),
        if zen == lib { "IDENTICAL" } else { "DIFFER" }
    );

    // zenwebp's decoder is bit-exact vs libwebp's for a GIVEN bitstream, so any
    // pixel difference here is the two ENCODERS disagreeing, not the decoders.
    let __zpix_buf = zenwebp::decoder::decode_rgba(&zen).unwrap();
    let (zw, zh) = (__zpix_buf.width(), __zpix_buf.height());
    let zpix = __zpix_buf.into_vec::<u8>().unwrap();
    let __lpix_buf = zenwebp::decoder::decode_rgba(&lib).unwrap();
    let (lw, lh) = (__lpix_buf.width(), __lpix_buf.height());
    let lpix = __lpix_buf.into_vec::<u8>().unwrap();
    assert_eq!((zw, zh), (lw, lh));
    let stride = (zw as usize) * 4;

    let mut first: Option<(usize, usize)> = None;
    let mut diffs: Vec<(usize, usize, i32)> = Vec::new();
    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let mut mbmax = 0i32;
            for dy in 0..16 {
                let py = mby * 16 + dy;
                if py >= zh as usize {
                    break;
                }
                for dx in 0..16 {
                    let px = mbx * 16 + dx;
                    if px >= zw as usize {
                        break;
                    }
                    let o = py * stride + px * 4;
                    for c in 0..3 {
                        let d = (i32::from(zpix[o + c]) - i32::from(lpix[o + c])).abs();
                        if d > mbmax {
                            mbmax = d;
                        }
                    }
                }
            }
            if mbmax > 0 {
                if first.is_none() {
                    first = Some((mbx, mby));
                }
                diffs.push((mbx, mby, mbmax));
            }
        }
    }

    match first {
        None => println!(
            "NO per-MB pixel difference — any byte divergence is header/probability-only; \
             use dev/bitexact_diff.rs"
        ),
        Some((fx, fy)) => {
            println!(
                "FIRST differing MB: mb({fx},{fy})   (total differing MBs: {})",
                diffs.len()
            );
            println!("trace THIS MB only:  MB_DEBUG={fx},{fy} cargo run --release --example ...");
            println!("first differing MBs (mbx,mby,maxdiff):");
            for (mbx, mby, d) in diffs.iter().take(12) {
                println!("   mb({mbx},{mby}) maxdiff={d}");
            }
        }
    }
}
