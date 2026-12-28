//! Fuzz crash regression suite.
//!
//! Runs every file in `fuzz/regression/` through every decoder entry point that
//! has a fuzz target. Each seed file is a previously-found crash that has been
//! fixed; this test ensures none of them re-introduce a panic.
//!
//! Reproduces what the `decode_still`, `decode_animated`, `decode_v2`,
//! `encode_lossless_roundtrip`, and `encode_lossy_roundtrip` fuzz targets do,
//! but as a regular `cargo test` — no nightly toolchain needed. Failures here
//! mean a regression of a previously-fixed bug.
//!
//! To add a new seed: drop the (preferably minimized) crash file into
//! `fuzz/regression/` with a `crash-<sha>` name, no other action required.

use std::fs;
use std::path::PathBuf;

// Encode-side targets (`encode_lossless_roundtrip` / `encode_lossy_roundtrip`)
// share their EXACT logic with the fuzz bins via include! — single source of
// truth, because a generator that drifted between the fuzzer and this replay
// harness would silently defuse every encode regression seed.
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/fuzz/fuzz_targets/encode_roundtrip_core.rs"
));

/// Cap the buffer the `still`/`animated` regression helpers allocate.
///
/// The `decode_still`/`decode_animated` fuzz targets cap at 1 GB, but this is a
/// plain `cargo test` (no instrumentation) that runs every seed on every entry
/// point — so we keep it tight (64 MB) to stay fast. The #68 decompression-bomb
/// seed declares a 210 MB canvas; the still/animated helpers skip it here, while
/// `bomb_seed_rejected_quickly` proves the `decode_v2` path rejects it in microseconds.
const MAX_PIXEL_BYTES: usize = 64 * 1024 * 1024;

fn regression_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fuzz/regression")
}

fn run_decode_still(input: &[u8]) {
    if let Ok(mut decoder) = zenwebp::WebPDecoder::new(input) {
        let (width, height) = decoder.dimensions();
        let bytes_per_pixel = if decoder.has_alpha() { 4 } else { 3 };
        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(bytes_per_pixel);
        if total_bytes <= MAX_PIXEL_BYTES {
            let mut data = vec![0u8; total_bytes];
            let _ = decoder.read_image(&mut data);
        }
    }
}

fn run_decode_animated(input: &[u8]) {
    if let Ok(mut decoder) = zenwebp::WebPDecoder::new(input) {
        let (width, height) = decoder.dimensions();
        let bytes_per_pixel = if decoder.has_alpha() { 4 } else { 3 };
        let total_bytes = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(bytes_per_pixel);
        if total_bytes <= MAX_PIXEL_BYTES && decoder.is_animated() {
            let mut data = vec![0u8; total_bytes];
            while let Ok(_delay) = decoder.read_frame(&mut data) {}
        }
    }
}

/// Restrictive limits for fuzzing — must match `fuzz/fuzz_targets/decode_v2.rs`.
///
/// The library's production default (`Limits::default()`, 120 MP / 1 GB) is the
/// right ceiling for real decoding, but a malformed header can declare a huge
/// canvas from a handful of bytes (a decompression bomb). Under libFuzzer's
/// sanitizer-coverage instrumentation, decoding tens of megapixels blows past the
/// 25s timeout even though the work is fully bounded and linear (issue #68: a
/// 104-byte input declaring 12801x4097 = 52 MP). The harness tightens the limits
/// so the fuzzer explores decode logic, not canvas size.
fn fuzz_config() -> zenwebp::DecodeConfig {
    let limits = zenwebp::Limits::default()
        .max_dimensions(4096, 4096)
        .max_total_pixels(4_000_000)
        .max_memory(64 * 1024 * 1024);
    zenwebp::DecodeConfig::default().limits(limits)
}

fn run_decode_v2(input: &[u8]) {
    let config = fuzz_config();
    let _ = zenwebp::DecodeRequest::new(&config, input).decode_rgba();
    let _ = zenwebp::DecodeRequest::new(&config, input).decode_rgb();
    if let Ok(mut decoder) = zenwebp::mux::AnimationDecoder::new_with_config(input, &config) {
        while let Ok(Some(_frame)) = decoder.next_frame() {}
    }
}

/// Container-level entry points. `run_decode_*` all go through `WebPDecoder`,
/// which walks VP8X chunks itself and never touches the demuxer — so the
/// `wasm32-chunkwalk-spin` seed would be inert without this. These three are
/// public API and reach `WebPDemuxer::parse_extended` directly.
///
/// On 64-bit this only asserts "does not panic"; the spin it guards against is
/// 32-bit-only, so a regression shows up as a hang under the wasm test job.
/// The cheap, legible gates for that arithmetic are the unit tests in
/// `src/slice_reader.rs` and `src/mux/demux.rs`.
fn run_demux(input: &[u8]) {
    if let Ok(demuxer) = zenwebp::mux::WebPDemuxer::new(input) {
        let _ = demuxer.num_frames();
        for _frame in demuxer.frames() {}
    }
    let _ = zenwebp::metadata::icc_profile(input);
    let _ = zenwebp::metadata::exif(input);
    let _ = zenwebp::metadata::xmp(input);
}

#[test]
fn fuzz_regression_seeds_do_not_panic() {
    let dir = regression_dir();
    let entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .collect();

    assert!(
        !entries.is_empty(),
        "fuzz/regression/ is empty — at least the consume_unchecked seeds should be present"
    );

    for entry in entries {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("<unnamed>");
        let input = fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));

        // Each entry point may return Err but must not panic. If any panics,
        // the test fails with the seed name in the unwind message.
        run_decode_still(&input);
        run_decode_animated(&input);
        run_decode_v2(&input);
        #[cfg(feature = "inventory")]
        {
            use zencodec::decode::{DecodeJob as _, DecoderConfig as _};
            let inventory = zenwebp::zencodec::WebpDecoderConfig::new()
                .job()
                .inventory(&input)
                .expect("bounded regression inventory");
            inventory.validate().expect("inventory covers the input");
        }
        run_demux(&input);
        // Encode-side seeds are parameter blobs, not WebP files; decode seeds
        // run through these too (they just exercise arbitrary encode cells).
        run_encode_lossless_roundtrip(&input);
        run_encode_lossy_roundtrip(&input);

        eprintln!("ok: {name} ({} bytes)", input.len());
    }
}

/// Regression for #68: a tiny input declaring a giant canvas (a decompression
/// bomb) must not be decoded under the fuzzing limits — it must be rejected at
/// the dimension/memory check, fast, before any per-pixel work or big allocation.
///
/// The seed is `crash-...-issue68-bomb-52mp` (104 bytes, declares 12801x4097 =
/// 52 MP / 210 MB). With `Limits::default()` the library decodes it correctly in
/// ~0.5s on bare metal (that is the production contract and is intentionally not
/// changed); under libFuzzer instrumentation that is ~21s, over the 25s timeout.
/// Under the harness `fuzz_config()` limits it returns `Err` in microseconds.
#[test]
fn bomb_seed_rejected_quickly() {
    let dir = regression_dir();
    // Find the #68 bomb seed by name suffix so a future rename of the sha prefix
    // (e.g. after `cargo fuzz tmin`) doesn't silently drop the assertion.
    let seed = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("issue68-bomb"))
                .unwrap_or(false)
        })
        .expect("issue #68 bomb regression seed must be present in fuzz/regression/");

    let input = fs::read(&seed).expect("read #68 bomb seed");

    let config = fuzz_config();
    let start = std::time::Instant::now();
    let result = zenwebp::DecodeRequest::new(&config, &input).decode_rgba();
    let elapsed = start.elapsed();

    // Must be rejected (oversized canvas) — not decoded into a 210 MB buffer.
    assert!(
        result.is_err(),
        "#68 bomb seed must be rejected under fuzzing limits, but it decoded"
    );

    // Must be fast. The rejection is a header check (~tens of µs on bare metal);
    // 2s is an enormous margin that still catches a regression to full decode
    // (which would be ~0.5s bare metal and far longer under instrumentation) or
    // any reintroduced unbounded loop.
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "#68 bomb seed rejection took {elapsed:?} — expected microseconds; \
         a bound regressed (full decode or unbounded work)"
    );
}

/// Regression for #79: the fuzz farm timed out on `encode_lossless_roundtrip`
/// with a 14-byte input decoding to 403x147 pure-noise RGBA at m6/q100. That
/// cell is 1.6 s bare metal (zenwebp is 0.72x of libwebp's wall on the same
/// pixels — inherent m6 cost on incompressible content, not a pathology) and
/// ~70 s under ASAN + sancov, past the farm's 25 s per-input timeout. The old
/// harness budget scaled linearly in method; the fix weights each method by
/// its measured per-pixel cost (`LOSSLESS_METHOD_COST`), which rejects this
/// cell before any pixel work.
///
/// Watched to FAIL against the old `w*h*(1+method) <= 700_000` budget
/// (1.58 s, over the 500 ms bound) before the weighted budget landed.
#[test]
fn issue79_m6_noise_seed_rejected_by_budget() {
    let dir = regression_dir();
    let seed = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.contains("issue79"))
                .unwrap_or(false)
        })
        .expect("issue #79 timeout regression seed must be present in fuzz/regression/");
    let input = fs::read(&seed).expect("read #79 seed");

    // Decode the parameter blob the same way the harness does and pin the
    // cell it names, so a generator/layout drift can't silently retarget it.
    let w = 1 + (u16::from_le_bytes([input[0], input[1]]) % 640) as usize;
    let h = 1 + (u16::from_le_bytes([input[2], input[3]]) % 640) as usize;
    let method = input[4] % 7;
    assert_eq!(
        (w, h, method),
        (403, 147, 6),
        "#79 seed no longer names the m6 cell"
    );
    assert!(
        !lossless_cell_within_budget(w, h, method),
        "403x147 @ m6 (~1.6 s bare metal, ~70 s instrumented) must be over the fuzz budget"
    );

    // And the harness must actually bail before doing the encode. A full m6
    // encode of this cell is > 1.5 s on the fastest hardware we have (and
    // libwebp needs 2.2 s), so 500 ms cleanly separates "rejected" from
    // "encoded" without being flaky on slow CI runners.
    let start = std::time::Instant::now();
    run_encode_lossless_roundtrip(&input);
    let elapsed = start.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "#79 seed took {elapsed:?} — the budget no longer rejects the m6 noise cell"
    );
}

/// Crafted VP8X(alpha=1) containing a valid VP8 chunk followed by a truncated
/// ALPH chunk declaring a huge size must return an error, never panic on slice
/// indexing (`api.rs::read_lossy_into_ctl`).
#[test]
fn truncated_vp8x_alph_chunk_does_not_panic() {
    let src_rgb = vec![128u8; 8 * 8 * 3];
    let cfg = zenwebp::LossyConfig::default().with_quality(75.0);
    let encoded = zenwebp::EncodeRequest::lossy(&cfg, &src_rgb, zenwebp::PixelLayout::Rgb8, 8, 8)
        .encode()
        .expect("encode 8x8 VP8");
    assert_eq!(&encoded[0..4], b"RIFF");
    assert_eq!(&encoded[8..12], b"WEBP");
    assert_eq!(&encoded[12..16], b"VP8 ");
    let vp8_chunk = &encoded[12..];

    let mut body = Vec::new();
    // VP8X chunk (10 bytes): alpha flag (0x10), 8x8 canvas (width-1=7, height-1=7).
    body.extend_from_slice(b"VP8X");
    body.extend_from_slice(&10u32.to_le_bytes());
    body.extend_from_slice(&[0x10, 0, 0, 0, 7, 0, 0, 7, 0, 0]);
    // Valid VP8 bitstream chunk.
    body.extend_from_slice(vp8_chunk);
    if body.len() % 2 == 1 {
        body.push(0);
    }
    // Truncated ALPH chunk declaring 256 MiB payload with only 2 trailing bytes.
    body.extend_from_slice(b"ALPH");
    body.extend_from_slice(&0x1000_0000u32.to_le_bytes());
    body.extend_from_slice(&[0u8; 2]);

    let mut webp = Vec::with_capacity(12 + body.len());
    webp.extend_from_slice(b"RIFF");
    webp.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
    webp.extend_from_slice(b"WEBP");
    webp.extend_from_slice(&body);

    assert!(zenwebp::decoder::decode_rgba(&webp).is_err());
    let mut out = vec![0u8; 8 * 8 * 4];
    let fmt = zenpixels::PixelFormat::RGBA8_SRGB;
    let mut view = zenpixels::PixelViewMut::from_bytes(&mut out, 8, 8, &fmt).unwrap();
    assert!(zenwebp::decoder::decode_into(&webp, &mut view).is_err());
    if let Ok(mut dec) = zenwebp::WebPDecoder::new(&webp) {
        assert!(dec.read_image(&mut out).is_err());
    }
}

/// A truncated VP8L stream declaring an entropy image with a huge meta-Huffman
/// group count must honor `Limits::max_memory` and reject cleanly without
/// pre-allocating megabytes for unread Huffman groups.
#[test]
fn vp8l_huge_huffman_groups_respects_memory_limit() {
    // Minimal bitstream writer (LSB-first, matching VP8L).
    struct BitWriter {
        bytes: Vec<u8>,
        acc: u64,
        nbits: u8,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                acc: 0,
                nbits: 0,
            }
        }
        fn put(&mut self, val: u32, n: u8) {
            self.acc |= (u64::from(val) & ((1u64 << n) - 1)) << self.nbits;
            self.nbits += n;
            while self.nbits >= 8 {
                self.bytes.push(self.acc as u8);
                self.acc >>= 8;
                self.nbits -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                self.bytes.push(self.acc as u8);
            }
            self.bytes
        }
    }

    let mut bw = BitWriter::new();
    bw.put(0x2f, 8); // VP8L signature
    bw.put(3, 14); // width = 4
    bw.put(3, 14); // height = 4
    bw.put(0, 1); // alpha_is_used = 0
    bw.put(0, 3); // version = 0
    bw.put(0, 1); // no transforms
    bw.put(0, 1); // no color cache
    bw.put(1, 1); // use meta-huffman (entropy image)
    bw.put(0, 3); // huffman_bits = 2 -> 1x1 entropy image
    // Sub-image (1x1): no color cache, 5 simple 1-symbol Huffman trees encoding
    // pixel (A=255, R=0x3F, G=0xFF, B=0) -> meta_huff_code = 0x3FFF (16383 -> 16384 groups).
    bw.put(0, 1); // sub-image no color cache
    for sym in [0xFFu32, 0x3F, 0x00, 0xFF, 0x00] {
        bw.put(1, 1); // simple code
        bw.put(0, 1); // 1 symbol
        bw.put(1, 1); // 8-bit first symbol
        bw.put(sym, 8);
    }
    // Emit ~150 simple single-symbol groups (enough to exceed a 64 KiB budget once
    // HuffmanCodeGroup + GroupMeta are accounted, without needing a huge input).
    for _ in 0..400 {
        for _ in 0..5 {
            bw.put(1, 1); // simple
            bw.put(0, 1); // 1 symbol
            bw.put(0, 1); // 1-bit symbol
            bw.put(0, 1); // symbol 0
        }
    }
    let vp8l = bw.finish();

    let mut webp = Vec::with_capacity(20 + vp8l.len());
    webp.extend_from_slice(b"RIFF");
    let padded = vp8l.len() + (vp8l.len() & 1);
    webp.extend_from_slice(&((12 + padded) as u32).to_le_bytes());
    webp.extend_from_slice(b"WEBP");
    webp.extend_from_slice(b"VP8L");
    webp.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
    webp.extend_from_slice(&vp8l);
    if vp8l.len() & 1 == 1 {
        webp.push(0);
    }

    let limits = zenwebp::Limits::default().max_memory(32 * 1024);
    let cfg = zenwebp::DecodeConfig::default().limits(limits);
    let err = zenwebp::DecodeRequest::new(&cfg, &webp)
        .decode_rgba()
        .expect_err("must reject 16384-group VP8L under 32 KiB memory limit");
    assert!(
        matches!(err.error(), zenwebp::DecodeError::MemoryLimitExceeded),
        "expected MemoryLimitExceeded before EOF, got: {err:?}"
    );
}
