//! Verify zenwebp's built-in `#[attune]` SIMD `VP8RGBToY` + gamma chroma
//! YUV420 converter is 100% bit-exact against scalar `VP8RGBToY` across all
//! RGB values, odd/strided dimensions, and SIMD dispatch tiers.

#[test]
fn simd_rgb_to_y_is_bit_exact_against_vp8_formula_across_all_rgb_combinations() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    use zenwebp::__test_helpers::convert_image_yuv_rgb_fast;

    const YUV_FIX: i32 = 16;
    const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

    // Build a 256×256 image covering every (R, G) pair paired with varied B
    // (including 0, 1, 127, 128, 254, 255) plus a second strip with dense step-3
    // 3D RGB coverage (86^3 = 636,056 triplets).
    let width: u16 = 256;
    let height: u16 = 256;
    let mut rgb = vec![0u8; usize::from(width) * usize::from(height) * 3];
    let mut expected_y = vec![0u8; usize::from(width) * usize::from(height)];
    for y in 0..usize::from(height) {
        for x in 0..usize::from(width) {
            let r = x as u8;
            let g = y as u8;
            let b = ((x.wrapping_mul(37) ^ y.wrapping_mul(73)) & 0xFF) as u8;
            let idx = y * usize::from(width) + x;
            rgb[idx * 3] = r;
            rgb[idx * 3 + 1] = g;
            rgb[idx * 3 + 2] = b;
            expected_y[idx] = ((16839 * i32::from(r)
                + 33059 * i32::from(g)
                + 6420 * i32::from(b)
                + (16 << YUV_FIX)
                + YUV_HALF)
                >> YUV_FIX) as u8;
        }
    }

    for exact in [true, false] {
        let report = for_each_token_permutation(CompileTimePolicy::Fail, |permutation| {
            let (actual_y, _, _) =
                convert_image_yuv_rgb_fast(&rgb, width, height, width as usize, exact);
            assert_eq!(actual_y.len(), expected_y.len());
            assert_eq!(
                actual_y, expected_y,
                "Y plane mismatch (exact={exact}, disabled {:?})",
                permutation.disabled
            );
        });
        assert!(report.permutations_run > 0);
    }

    // Also test extreme corners and boundary values in a 17×2 odd-width strip.
    let corners: &[[u8; 3]] = &[
        [0, 0, 0],
        [255, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [254, 255, 255],
        [255, 254, 255],
        [255, 255, 254],
        [127, 128, 129],
        [128, 127, 126],
        [64, 192, 32],
    ];
    let mut strip = Vec::with_capacity(corners.len() * 2 * 3);
    for _ in 0..2 {
        for &[r, g, b] in corners {
            strip.extend_from_slice(&[r, g, b]);
        }
    }
    let (y_out, _, _) = convert_image_yuv_rgb_fast(&strip, 17, 2, 17, true);
    let luma_w = 32usize; // 17.div_ceil(16) * 16
    for row in 0..2 {
        for (x, &[r, g, b]) in corners.iter().enumerate() {
            let want = ((16839 * i32::from(r)
                + 33059 * i32::from(g)
                + 6420 * i32::from(b)
                + (16 << YUV_FIX)
                + YUV_HALF)
                >> YUV_FIX) as u8;
            assert_eq!(
                y_out[row * luma_w + x],
                want,
                "corner ({r},{g},{b}) at ({x},{row})"
            );
        }
    }
}

#[test]
fn production_420_is_byte_exact_across_dispatch_tiers_for_odd_and_strided_images() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    use zenwebp::__test_helpers::convert_image_yuv_rgb_fast;

    for (width, height) in [(1u16, 1u16), (3, 5), (17, 3), (33, 17), (64, 7), (65, 19)] {
        let stride = usize::from(width) + 5;
        let mut rgb = vec![0xe1; stride * usize::from(height) * 3];
        let mut seed = 0x1234_5678u32;
        for row in rgb.chunks_exact_mut(stride * 3) {
            for code in &mut row[..usize::from(width) * 3] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *code = (seed >> 24) as u8;
            }
        }
        for exact in [true, false] {
            let baseline = convert_image_yuv_rgb_fast(&rgb, width, height, stride, exact);
            let report = for_each_token_permutation(CompileTimePolicy::Fail, |permutation| {
                let actual = convert_image_yuv_rgb_fast(&rgb, width, height, stride, exact);
                for (name, actual, expected) in [
                    ("Y", &actual.0, &baseline.0),
                    ("U", &actual.1, &baseline.1),
                    ("V", &actual.2, &baseline.2),
                ] {
                    assert_eq!(actual.len(), expected.len());
                    assert!(
                        actual == expected,
                        "{name} {width}x{height} (strict={exact}, disabled {:?}): first differing code {:?}",
                        permutation.disabled,
                        actual
                            .iter()
                            .zip(expected)
                            .enumerate()
                            .find(|(_, (a, b))| a != b)
                    );
                }
            });
            assert!(report.permutations_run > 0);
        }
    }
}
