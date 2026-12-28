//! Lossless VP8L encoder roundtrip tests.
//!
//! Verifies that encode→decode produces pixel-identical output for various
//! synthetic images and VP8L configuration combinations.

use zenwebp::encoder::vp8l::{Vp8lConfig, encode_vp8l};

fn wrap_vp8l_in_riff(vp8l_data: &[u8]) -> Vec<u8> {
    let mut webp = Vec::new();
    webp.extend_from_slice(b"RIFF");
    let riff_size = 4 + 8 + vp8l_data.len() + (vp8l_data.len() % 2);
    webp.extend_from_slice(&(riff_size as u32).to_le_bytes());
    webp.extend_from_slice(b"WEBP");
    webp.extend_from_slice(b"VP8L");
    webp.extend_from_slice(&(vp8l_data.len() as u32).to_le_bytes());
    webp.extend_from_slice(vp8l_data);
    if !vp8l_data.len().is_multiple_of(2) {
        webp.push(0);
    }
    webp
}

/// Encode RGB pixels to VP8L, wrap in RIFF, decode, and verify pixel-identical roundtrip.
fn assert_lossless_roundtrip(rgb: &[u8], w: u32, h: u32, config: &Vp8lConfig) {
    let vp8l =
        encode_vp8l(rgb, w, h, false, config, &enough::Unstoppable).expect("VP8L encoding failed");
    let webp = wrap_vp8l_in_riff(&vp8l);
    let __decoded_buf = zenwebp::decoder::decode_rgba(&webp).expect("decode failed");
    let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
    let decoded = __decoded_buf.into_vec::<u8>().unwrap();
    assert_eq!(dw, w);
    assert_eq!(dh, h);
    let total = (w * h) as usize;
    let mut mismatches = 0;
    for i in 0..total {
        if decoded[i * 4] != rgb[i * 3]
            || decoded[i * 4 + 1] != rgb[i * 3 + 1]
            || decoded[i * 4 + 2] != rgb[i * 3 + 2]
        {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches}/{total} pixel mismatches");
}

/// Encode with the high-level API and verify lossless roundtrip.
fn assert_lossless_roundtrip_highlevel(rgb: &[u8], w: u32, h: u32) {
    let cfg = zenwebp::EncoderConfig::new_lossless();
    let webp = zenwebp::EncodeRequest::new(&cfg, rgb, zenwebp::PixelLayout::Rgb8, w, h)
        .encode()
        .expect("high-level encode failed");
    let __decoded_buf = zenwebp::decoder::decode_rgba(&webp).expect("decode failed");
    let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
    let decoded = __decoded_buf.into_vec::<u8>().unwrap();
    assert_eq!(dw, w);
    assert_eq!(dh, h);
    let total = (w * h) as usize;
    let mut mismatches = 0;
    for i in 0..total {
        if decoded[i * 4] != rgb[i * 3]
            || decoded[i * 4 + 1] != rgb[i * 3 + 1]
            || decoded[i * 4 + 2] != rgb[i * 3 + 2]
        {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches}/{total} pixel mismatches");
}

fn deterministic_noise(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    let mut seed = 42u64;
    for b in rgb.iter_mut() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *b = (seed >> 33) as u8;
    }
    rgb
}

fn horizontal_gradient(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for _y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[((x * 256 / w) & 0xFF) as u8, 100, 100]);
        }
    }
    rgb
}

fn vertical_gradient(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for _x in 0..w {
            rgb.extend_from_slice(&[100, ((y * 256 / h) & 0xFF) as u8, 100]);
        }
    }
    rgb
}

fn bidirectional_gradient(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[
                ((x * 256 / w) & 0xFF) as u8,
                ((y * 256 / h) & 0xFF) as u8,
                100,
            ]);
        }
    }
    rgb
}

// --- Two-color image ---

#[test]
fn two_color_no_transforms() {
    let (w, h) = (4, 4);
    let mut rgb = Vec::with_capacity(4 * 4 * 3);
    for i in 0..16u32 {
        if i % 2 == 0 {
            rgb.extend_from_slice(&[255, 0, 0]);
        } else {
            rgb.extend_from_slice(&[0, 0, 255]);
        }
    }
    let mut config = Vp8lConfig {
        use_predictor: false,
        use_subtract_green: false,
        use_palette: false,
        ..Default::default()
    };
    config.quality.quality = 0;
    assert_lossless_roundtrip(&rgb, w, h, &config);
}

// --- Gradient (16x16) ---

#[test]
fn gradient_16x16_no_transforms() {
    let rgb = bidirectional_gradient(16, 16);
    let config = Vp8lConfig {
        use_predictor: false,
        use_subtract_green: false,
        use_palette: false,
        ..Default::default()
    };
    assert_lossless_roundtrip(&rgb, 16, 16, &config);
}

// --- Noise roundtrip with various transform combos ---

#[test]
fn noise_512_no_transforms() {
    let rgb = deterministic_noise(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: false,
            use_subtract_green: false,
            use_palette: false,
            ..Default::default()
        },
    );
}

#[test]
fn noise_512_subtract_green_only() {
    let rgb = deterministic_noise(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: false,
            use_subtract_green: true,
            use_palette: false,
            ..Default::default()
        },
    );
}

#[test]
fn noise_512_predictor_bits9() {
    let rgb = deterministic_noise(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 9,
            ..Default::default()
        },
    );
}

#[test]
fn noise_512_predictor_bits4() {
    let rgb = deterministic_noise(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

#[test]
fn noise_smaller_sizes() {
    for sz in [64, 128, 256] {
        let rgb = deterministic_noise(sz, sz);
        assert_lossless_roundtrip(
            &rgb,
            sz,
            sz,
            &Vp8lConfig {
                use_predictor: true,
                use_subtract_green: false,
                use_palette: false,
                predictor_bits: 4,
                ..Default::default()
            },
        );
    }
}

// --- Predictor on 512x512 synthetic images ---

#[test]
fn pred_512_solid() {
    let rgb = [128u8, 128, 128].repeat(512 * 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

#[test]
fn pred_512_horizontal_gradient() {
    let rgb = horizontal_gradient(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

#[test]
fn pred_512_noise() {
    let rgb = deterministic_noise(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

#[test]
fn pred_512_two_halves() {
    let mut rgb = Vec::with_capacity(512 * 512 * 3);
    for y in 0..512u32 {
        for x in 0..512u32 {
            if y < 256 {
                rgb.extend_from_slice(&[(x / 2) as u8, 100, 100]);
            } else {
                rgb.extend_from_slice(&[100, (y / 2) as u8, 100]);
            }
        }
    }
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

#[test]
fn pred_512_bidirectional_gradient() {
    let rgb = bidirectional_gradient(512, 512);
    assert_lossless_roundtrip(
        &rgb,
        512,
        512,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 4,
            ..Default::default()
        },
    );
}

// --- Predictor mode forcing (32x32 images) ---

#[test]
fn pred_simple_single_horizontal_mode() {
    let rgb = horizontal_gradient(32, 32);
    assert_lossless_roundtrip(
        &rgb,
        32,
        32,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 3,
            ..Default::default()
        },
    );
}

#[test]
fn pred_simple_single_vertical_mode() {
    let rgb = vertical_gradient(32, 32);
    assert_lossless_roundtrip(
        &rgb,
        32,
        32,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 3,
            ..Default::default()
        },
    );
}

#[test]
fn pred_simple_two_modes() {
    let (w, h) = (32u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            if y < h / 2 {
                rgb.extend_from_slice(&[(x * 8) as u8, 100, 100]);
            } else {
                rgb.extend_from_slice(&[100, (y * 8) as u8, 100]);
            }
        }
    }
    assert_lossless_roundtrip(
        &rgb,
        w,
        h,
        &Vp8lConfig {
            use_predictor: true,
            use_subtract_green: false,
            use_palette: false,
            predictor_bits: 3,
            ..Default::default()
        },
    );
}

#[test]
fn pred_simple_three_modes() {
    let (w, h) = (32u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            if y < h / 2 && x < w / 2 {
                rgb.extend_from_slice(&[(x * 8) as u8, 100, 100]);
            } else if y < h / 2 {
                rgb.extend_from_slice(&[100, (y * 8) as u8, 100]);
            } else {
                rgb.extend_from_slice(&[200, 200, 200]);
            }
        }
    }
    for bits in [3, 4] {
        assert_lossless_roundtrip(
            &rgb,
            w,
            h,
            &Vp8lConfig {
                use_predictor: true,
                use_subtract_green: false,
                use_palette: false,
                predictor_bits: bits,
                ..Default::default()
            },
        );
    }
}

// --- Multi-quadrant predictor debug (32x32) ---

#[test]
fn pred_debug_multi_quadrant() {
    let (w, h) = (32u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            if x < 16 && y < 16 {
                rgb.extend_from_slice(&[(x * 16) as u8, 128, 64]);
            } else if x >= 16 && y < 16 {
                rgb.extend_from_slice(&[64, (y * 16) as u8, 128]);
            } else if x < 16 {
                rgb.extend_from_slice(&[200, 100, 50]);
            } else {
                let c = if (x + y) % 2 == 0 { 255u8 } else { 0 };
                rgb.extend_from_slice(&[c, c, c]);
            }
        }
    }
    for bits in 2..=5u8 {
        assert_lossless_roundtrip(
            &rgb,
            w,
            h,
            &Vp8lConfig {
                use_predictor: true,
                use_subtract_green: false,
                use_palette: false,
                predictor_bits: bits,
                ..Default::default()
            },
        );
    }
}

// --- Full 14 predictor modes: gradient + subtract green ---

#[test]
fn predictor_gradient_with_subtract_green() {
    let (w, h) = (64u32, 64u32);
    let rgb = bidirectional_gradient(w, h);
    let config = Vp8lConfig {
        use_predictor: true,
        use_subtract_green: true,
        use_palette: false,
        predictor_bits: 4,
        ..Default::default()
    };
    assert_lossless_roundtrip(&rgb, w, h, &config);

    // Also verify the file is smaller with predictor than without
    let vp8l_with = encode_vp8l(&rgb, w, h, false, &config, &enough::Unstoppable).unwrap();
    let config_no = Vp8lConfig {
        use_predictor: false,
        use_subtract_green: true,
        use_palette: false,
        ..Default::default()
    };
    let vp8l_without = encode_vp8l(&rgb, w, h, false, &config_no, &enough::Unstoppable).unwrap();
    assert!(
        vp8l_with.len() < vp8l_without.len(),
        "predictor should reduce size for gradient: {} vs {}",
        vp8l_with.len(),
        vp8l_without.len()
    );
}

// --- Method parameter affects backward references ---

#[test]
fn method_0_differs_from_method_4() {
    // Use an image with repeating patterns where color cache and TraceBackwards
    // produce meaningfully different backward references than greedy-only.
    // A gradient-like image with some repetition is ideal.
    let (w, h) = (128u32, 128u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    let mut seed = 7u64;
    for y in 0..h {
        for x in 0..w {
            // Mix of gradients and semi-random patterns to create LZ77 opportunities
            // that TraceBackwards can optimize
            let r = ((x.wrapping_mul(3).wrapping_add(y)) & 0xFF) as u8;
            let g = ((y.wrapping_mul(5).wrapping_add(x * 2)) & 0xFF) as u8;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = ((seed >> 40) as u8) & 0x3F | (((x + y) & 0xFF) as u8 & 0xC0);
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }

    let config_m0 = Vp8lConfig {
        quality: zenwebp::encoder::vp8l::Vp8lQuality {
            quality: 75,
            method: 0,
        },
        ..Default::default()
    };
    let config_m4 = Vp8lConfig {
        quality: zenwebp::encoder::vp8l::Vp8lQuality {
            quality: 75,
            method: 4,
        },
        ..Default::default()
    };

    let vp8l_m0 = encode_vp8l(&rgb, w, h, false, &config_m0, &enough::Unstoppable)
        .expect("method 0 encoding failed");
    let vp8l_m4 = encode_vp8l(&rgb, w, h, false, &config_m4, &enough::Unstoppable)
        .expect("method 4 encoding failed");

    // Method 0 skips TraceBackwards and color cache, so output should differ
    assert_ne!(
        vp8l_m0,
        vp8l_m4,
        "method 0 and method 4 should produce different VP8L output \
         (m0={} bytes, m4={} bytes)",
        vp8l_m0.len(),
        vp8l_m4.len(),
    );

    // Both must still roundtrip correctly
    assert_lossless_roundtrip(&rgb, w, h, &config_m0);
    assert_lossless_roundtrip(&rgb, w, h, &config_m4);
}

#[test]
fn all_methods_roundtrip_correctly() {
    let rgb = bidirectional_gradient(64, 64);
    let (w, h) = (64u32, 64u32);

    for method in 0..=6u8 {
        let config = Vp8lConfig {
            quality: zenwebp::encoder::vp8l::Vp8lQuality {
                quality: 75,
                method,
            },
            ..Default::default()
        };
        assert_lossless_roundtrip(&rgb, w, h, &config);
    }
}

// --- High-level API roundtrip ---

#[test]
fn highlevel_lossless_gradient() {
    let rgb = bidirectional_gradient(64, 64);
    assert_lossless_roundtrip_highlevel(&rgb, 64, 64);
}

#[test]
fn highlevel_lossless_noise() {
    let rgb = deterministic_noise(128, 128);
    assert_lossless_roundtrip_highlevel(&rgb, 128, 128);
}

// --- RGBA with semi-transparent pixels (issue #12) ---

fn assert_rgba_lossless_roundtrip(rgba: &[u8], w: u32, h: u32, config: &Vp8lConfig) {
    // Opt into exact=true: input has pixels with alpha=0, whose RGB the
    // default (libwebp-compatible) encoder would zero.
    let cfg = Vp8lConfig {
        exact: true,
        ..config.clone()
    };
    let vp8l =
        encode_vp8l(rgba, w, h, true, &cfg, &enough::Unstoppable).expect("VP8L encoding failed");
    let webp = wrap_vp8l_in_riff(&vp8l);
    let __decoded_buf = zenwebp::decoder::decode_rgba(&webp).expect("decode failed");
    let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
    let decoded = __decoded_buf.into_vec::<u8>().unwrap();
    assert_eq!(dw, w);
    assert_eq!(dh, h);
    let total = (w * h) as usize;
    let mut mismatches = 0;
    for i in 0..total {
        if decoded[i * 4..i * 4 + 4] != rgba[i * 4..i * 4 + 4] {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches}/{total} RGBA pixel mismatches");
}

fn assert_rgba_highlevel_roundtrip(rgba: &[u8], w: u32, h: u32) {
    // Opt into exact=true for the preservation-semantics test.
    let cfg = zenwebp::LosslessConfig::new().with_exact(true);
    let webp = zenwebp::EncodeRequest::lossless(&cfg, rgba, zenwebp::PixelLayout::Rgba8, w, h)
        .encode()
        .expect("high-level RGBA encode failed");
    let __decoded_buf = zenwebp::decoder::decode_rgba(&webp).expect("decode failed");
    let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
    let decoded = __decoded_buf.into_vec::<u8>().unwrap();
    assert_eq!(dw, w);
    assert_eq!(dh, h);
    let total = (w * h) as usize;
    let mut mismatches = 0;
    for i in 0..total {
        if decoded[i * 4..i * 4 + 4] != rgba[i * 4..i * 4 + 4] {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches}/{total} RGBA pixel mismatches");
}

fn radial_alpha_image(w: u32, h: u32) -> Vec<u8> {
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let r = (w.min(h) as f32) / 2.0;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut seed: u64 = 42;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            let alpha = ((r - d).clamp(0.0, 1.0) * 255.0) as u8;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let rv = ((seed >> 33) & 0xff) as u8;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let gv = ((seed >> 33) & 0xff) as u8;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bv = ((seed >> 33) & 0xff) as u8;
            rgba.extend_from_slice(&[rv, gv, bv, alpha]);
        }
    }
    rgba
}

#[test]
fn rgba_semitransparent_all_methods() {
    let rgba = radial_alpha_image(100, 100);
    for method in 0..=6u8 {
        let config = Vp8lConfig {
            quality: zenwebp::encoder::vp8l::Vp8lQuality {
                quality: 75,
                method,
            },
            ..Default::default()
        };
        assert_rgba_lossless_roundtrip(&rgba, 100, 100, &config);
    }
}

#[test]
fn rgba_semitransparent_highlevel() {
    let rgba = radial_alpha_image(100, 100);
    assert_rgba_highlevel_roundtrip(&rgba, 100, 100);
}

#[test]
fn rgba_gallery_images_roundtrip() {
    let paths = [
        "tests/images/gallery2/1_webp_a.webp",
        "tests/images/gallery2/2_webp_a.webp",
        "tests/images/gallery2/5_webp_a.webp",
    ];
    for path in &paths {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let __rgba_buf = zenwebp::decoder::decode_rgba(&data).expect("decode failed");
        let (w, h) = (__rgba_buf.width(), __rgba_buf.height());
        let rgba = __rgba_buf.into_vec::<u8>().unwrap();
        assert_rgba_highlevel_roundtrip(&rgba, w, h);
    }
}

// --- m5/m6 multi-sampling predictor search (deterministic cover for #79) ---

/// Smooth gradient plus low-amplitude grain: defeats the palette path, keeps
/// the predictor transform live, and is cheap enough at m6 to run in CI.
fn gradient_grain(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    let mut seed = 0x9E37_79B9u32;
    for y in 0..h {
        for x in 0..w {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let g = (seed >> 24) as u8 & 0x0F;
            rgb.extend_from_slice(&[
                ((x * 255 / w) as u8).wrapping_add(g),
                ((y * 255 / h) as u8).wrapping_add(g >> 1),
                (((x + y) * 128 / (w + h)) as u8) ^ g,
            ]);
        }
    }
    rgb
}

/// The m5/m6 predictor search over several tile samplings
/// (`VP8LResidualImage` range `[max_bits - 2*(m-4), max_bits]`) only engages
/// once the image has more than `MAX_HUFF_IMAGE_SIZE = 2600` 4 px tiles, i.e.
/// above ~41.6k pixels. The encode-roundtrip fuzz budget (#79) deliberately
/// caps m5/m6 below that (m6 noise is ~250x m0 per pixel; the farm timed
/// out), so this test is the deterministic cover for that path: 256x256 gives
/// 4096 tiles at bits=2, forcing histo_bits=3 and a [2, 3] search at both
/// methods. Exactness is checked against the ORIGINAL pixels.
#[test]
fn m5_m6_sampling_search_roundtrips_exactly() {
    let (w, h) = (256, 256);
    let rgb = gradient_grain(w, h);
    for method in [5u8, 6] {
        let cfg = zenwebp::EncoderConfig::Lossless(
            zenwebp::LosslessConfig::new()
                .with_method(method)
                .with_quality(100.0),
        );
        let webp = zenwebp::EncodeRequest::new(&cfg, &rgb, zenwebp::PixelLayout::Rgb8, w, h)
            .encode()
            .unwrap_or_else(|e| panic!("m{method} encode failed: {e}"));
        let __decoded_buf = zenwebp::decoder::decode_rgba(&webp).expect("decode failed");
        let (dw, dh) = (__decoded_buf.width(), __decoded_buf.height());
        let decoded = __decoded_buf.into_vec::<u8>().unwrap();
        assert_eq!((dw, dh), (w, h), "m{method} dimensions");
        let mismatches = decoded
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgb.as_chunks::<3>().0.iter())
            .filter(|(d, s)| d[..3] != s[..])
            .count();
        assert_eq!(mismatches, 0, "m{method}: {mismatches} pixel mismatches");
    }
}
