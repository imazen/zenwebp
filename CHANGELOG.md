# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenwebp/latest?style=flat-square)](https://github.com/imazen/zenwebp/releases)

All notable changes to zenwebp are documented here. (Started 2026-06-10;
earlier history lives in git log and LOG.md.)

## [Unreleased]

- Use zenpixels 0.6 and zencodec 0.2 for the shared WebP adapter.
- Add zencodec effort, decode-complexity, and typed WebP parameter selection
  for still, row, and animation jobs. VP8 and VP8L expose their own operating
  points, including the VP8L exhaustive search and VP8 filter-off tiers. Resolved
  points report adjustments and can replay through erased encoders and CodecSet.

- Use zenpixels 0.5 and zencodec 0.2 for the shared WebP adapter.
  Honor orientation hints on composited animation frames and retain the ICC
  origin and source frame durations in all delivery forms.
- Keep rendered RGB ICC bytes verbatim through lossless still and animation
  encoding. PQ without an authored profile needs the `cms` ICC database.
  Scene HLG needs a rendering-qualified ICC profile. Run `just color-contract-check`
  to exercise both isolated feature configurations.

- Remove VP8L predictor SIMD call shims on x86 and reduce Wasm decoder code
  duplication in loop-filter edges and chroma row loads/stores.

- Upgrade `archmage` and `magetypes` minimums to `0.9.33`, advance `zenflate`, `zenanalyze`, and `zenresize` patches, refresh `zenwebp-recompress` lockfile and Rust 1.100 clippy loops while retaining the `zencodec`/`zenpixels` cohort.

- Bump core/dev dependency minimums (`enough`, `garb`, `linear-srgb`, `bytemuck`, `imgref`, `rgb`, `thiserror`, `rayon`, `hashbrown`, `butteraugli`, `zenutils-apidoc`), advance `zenflate` and `zenanalyze` patches, refresh root/fuzz/apidoc lockfiles while retaining the `zencodec`/`zenpixels` cohort, and pass `--security-opt seccomp=unconfined` on CI `i686` cross containers.

- Run the cross-built i686 allocation subprocess control on the native host
  when qualifying CI, retaining its refusal/abort assertions and cross builds.

- Make the gray-CICP exact-pixel control compile and run on WASM, retaining
  independent libwebp comparison on native targets.

- Preserve RGB/RGBA rows whose byte stride is not a whole number of pixels. The native adapter compacts those rows and retains zero-copy borrowing for whole-pixel strides.

- Gray CICP sources synthesize an RGB ICC for WebP's expanded RGB/RGBA output. The shared adapter accepts GrayA8, preserving its alpha. Exact pixels and the ICC color space are checked with libwebp.

### Fixed

- Keep EXIF/XMP on every measured zensim target probe. Refuse ICC-tagged targets with the existing unsupported pixel-format error instead of silently disabling targeting or scoring an unknown color space as sRGB.

- Preserve measured revision-7 A targeting on padded RGB/RGBA rows; reject invalid stride and short buffers before measurement.

- The i686 host allocation runner preserves Cargo-reported build/out executable
  paths as well as legacy deps paths; ELF and test-presence gates remain intact.
- Use allocator-zeroed storage for the VP8L u32 plane; verify valid-layout allocation refusal under a subprocess memory limit.

- Restore shared declared row encoding and preserve strided samples; validate canvas/strip protocol and retain AT_FINISH buffering. See `docs/declared-rows.md`.

- Source migration for the shared optional per-call Pulse contract: bounded whole-file decoding forwards `None` unchanged and retains job cancellation. Retained cancellation, supplied control polling and incremental parity controls pass against the paired core revision; see `docs/optional-pulse.md` for qualification scope (`3d9b2f93`, `fbd86320`).

### Fixed

- Reject lossy dimensions above 16383 before encoding instead of truncating the
  VP8 frame header (issue #121). Lossless dimensions up to 16384 remain valid.

### Changed

- Production `target-zensim` now measures adopted revision-7 zensim A through
  a pinned private dependency alias, using score-only APIs. Reported scores and
  target semantics change from the legacy 0.2.7 metric. Regression quality
  floors retain their original metric; historical starting-quality tables are
  seeds rather than revision-7 calibration. Nested recompression is unchanged.

- Accept the archmage and magetypes 0.9.31 stable release.

- Converge root, fuzz and recompress on the shared core/pixel revisions; preserve legacy metadata-setter coverage and the recompress Profile A calibration. Checked metadata retention remains unsupported. See [qualification](benchmarks/sibling_cohort_2026-11-05.pointer.md) (`47a99214`).

- Fresh zeroed allocation uses `bytemuck::allocation::try_zeroed_vec` for
  both allocation preferences, with error policy applied only on failure.
  Fallible allocation errors, infallible OOM handling and capacity-overflow
  panics are preserved. Resize, arbitrary-fill and capacity-only helpers
  retain their existing paths.
- Admit archmage/magetypes 0.9.31-beta.1 alongside compatible stable versions; use explicit-token aliases where needed. Formatting, strict library lint and library tests pass (`cd863180`).

### QUEUED BREAKING CHANGES

- The zencodec adapter uses zenpixels 0.5 `ImageSpec`, `PixelView` and
  `PixelBuf`. ICC bytes that describe the current pixels live in
  `ImageSpec::color`. Owned decoded buffers also retain their original color
  metadata through channel swizzling and orientation correction.

- zencodec 0.2 (operation Pulse): the jobs implement the required `with_pulse`, the animation calls take
  `Option<&dyn zencodec::Pulse>`, and the incremental decoder's `step` takes `Option<&dyn zencodec::Pulse>`. zenwebp requires
  zencodec `>=0.2.0` (`36ce59f3`, `97288e68`).

(PR #105's unreleased native `*_with_stop` methods became the `*_with_pulse` methods below.)

### Added

- how-far adoption: cancellation plus approximate progress through one `how_far::Pulse`. Native: `EncodeRequest::with_pulse` (percent, total 100), `DecodeRequest::pulse` / `WebPDecoder::set_pulse` (image rows; frames for `read_frame`), `AnimationDecoder::set_pulse` (frames), and per-call `WebPDecoder::read_frame_with_pulse`, `AnimationDecoder::decode_next_with_pulse`, `AnimationEncoder::add_frame_with_pulse` / `add_frame_advanced_with_pulse`. zencodec: `WebpDecodeJob::with_pulse` / `WebpEncodeJob::with_pulse` (required by zencodec 0.2, whose deprecated `with_stop` wraps its token in `StopOnly`) report rows / percent / frames to a pulse that can report. VP8 decode now checks cancellation once per macroblock row on every path (it used to check only at entry for still decodes). `Pulse`, `StopOnly` and `NoPulse` are re-exported. Units and cancellation pinned by `tests/how_far_pulse.rs`; mutation-checked (removing each reporting site or the VP8 row check fails 1-4 of its 7 tests).
- Incremental (sans-I/O) decode: `dyn_incremental_decoder` wraps
  `zencodec::helpers::WholeFileIncremental` with resource admission and `DecodeCapabilities::incremental`
  is declared, so the zencodec-io drivers (files, streams, async sources) serve
  WebP. The header is reported as soon as it probes; rows come from
  `push_decoder` once the whole file is offered (VP8 parsing and reconstruction
  are fused per macroblock and VP8L transforms run on the whole image, so
  neither resumes between inputs yet).

### Fixed

- A zencodec job given a pulse checked it twice per native poll: `with_pulse` stored the pulse and a `StopToken` wrapping it, and the native layer checks a pulse and a stop separately. The native layer now gets a pulse that can report as its pulse, and one that cannot (zencodec's deprecated `with_stop` adapter) as its stop, so legacy callers poll exactly where their token did. On the previous adapter `tests/pulse_polls.rs` measured a lossy decode at 11 polls against the legacy token's 6, three animation renders at 193 against 99, and a lossy encode at 56 against 24 (`97288e68`).
- A timeout raised at a VP8 macroblock-row or VP8L block cancellation check came back as `Cancelled`: the decoder's one-byte internal error dropped the stop's reason. It keeps `TimedOut` now (`3d25f66c`); `stop_reasons_survive_the_internal_error` and `tests/stop_reasons.rs` fail without it (`8c7320c2`).
- `WebPDemuxer` accepted an animated file whose image was a bare `VP8 `/`VP8L`/`ALPH` chunk instead of ANMF frames, reporting an animation with zero frames. It now refuses the layouts libwebp's `WebPDemux` refuses: an image chunk outside an ANMF in an animation or after ANIM, an ANMF before ANIM, and a file with no frame. The decoders already refused these files. `tests/container_walk.rs::demuxer_rejects_what_libwebp_demux_rejects` (libwebp oracle) fails without the fix; the 12,825-file scraped corpus still matches libwebp on every file.
- `decode_yuv420` on lossless (VP8L) input matched no libwebp version: it averaged chroma with zenwebp's tuned conversion (vs libwebp main: 18,739 chroma samples off by 1 on one 512x512 file; vs 1.6.0: up to 6). It now uses the encoder's libwebp-exact RGB->YUV import on the decoded RGB, which is what libwebp does since "Have lossless use ImportYUVAFromRGB" (bug 432241412, after 1.6.0): byte-exact with libwebp main on all 897 lossless files of a 3,197-file corpus, alpha included (alpha does not weight chroma). The lossless branch also decodes under the caller's `DecodeConfig` now instead of the defaults. `tests/lossless_yuv.rs` pins libwebp main's output (digests from `dev/lossless_yuv_oracle.rs`); 12 of its 15 cases fail with the old conversion.
- A single animation frame smaller than the canvas, or offset, was collapsed into a still of the frame's own size, losing the canvas and offset (a 2x2 frame at (2, 2) on a 6x4 canvas came out as a 2x2 image). `WebPMux::downgrade_single_frame_to_static` now applies only to a full-canvas frame at (0, 0), as libwebp's mux does. One full-canvas frame is still written as a still image by both `AnimationEncoder::finalize` and the zencodec animation encoder (#11), byte-identical to the still encoder (`tests/animation_libwebp_oracle.rs::single_frame_animation_encodes_as_still`). `single_subframe_animation_keeps_its_canvas` in `tests/mux_tests.rs` and `tests/animation_libwebp_oracle.rs` (libwebp reader) fails without the fix.
- `test_scraped_webp_corpus` (ignored; 12,825 real-world files on dev) compared animated files through libwebp's still API, which rejects them, so they counted as "lib fail" and were never checked. Animations are now compared frame by frame (pixels and durations) against `WebPAnimDecoder`, and the test also fails when only one side decodes a file. Run on dev before this change: 12,823/12,825 exact, the 2 skipped files were these animations.
- `inventory`: chunks of an incomplete VP8X file that `read_data` rejects with `ChunkMissing` were labelled "decoder rejects this file", but `probe()` still answers from the VP8X canvas header there and attaches `detect::probe`'s `WebPProbe`, which reads the ICCP, bitstream header and last VP8X. Those parts now name that reader. The both-directions overwrite harness had been failing with 108 such cases; it passes (20k inputs, and 100k each on two more seeds) and now runs in CI.
- Test gates that passed without testing: `v2_pixel_perfect`'s corpus roundtrip read Kodak, which codec-corpus no longer carries, and skipped itself silently in every run (CI included). It now roundtrips the 41 CID22-512 validation photos at q50/75/90 against libwebp (123 roundtrips, pixel-exact) and fails if the corpus is missing. The ignored corpus tools (`webp_conformance`, `codec_benchmark`, `edge_tile_ssim2_comparison`, `clic_benchmark`, `debug_encode`, `_corpus_tests`) also fail instead of skipping, use CID22/CLIC instead of Kodak or a local png-codec-eval checkout, and take dev-only corpora from env vars. `test_webp_invalid_robustness` tested an `invalid/` folder that does not exist; it now derives 19,420 truncated/corrupted inputs from the valid set (no panics).
- Container walk (#107, #108, #109), each checked against libwebp in `tests/container_walk.rs` (all 4 tests fail without the fix). The VP8X chunk walk stopped ten bytes past the RIFF end, so trailing data after a VP8X file failed the decode, or (zencodec lossy stills) silently dropped ICC/EXIF/XMP and alpha, and a chunk after the RIFF end was read as metadata; it now reads a chunk only when its header fits inside the RIFF size, as `WebPDemuxer` does. `read_frame` stepped to the next frame by the unpadded ANMF size and required the next chunk to be an ANMF, so an odd-sized ANMF or any other chunk between frames ended the animation; it now walks ANMF to ANMF the way `read_data` counts frames, and bounds ANMF sub-chunks by the padded ANMF size as libwebp does (an odd ANMF whose last sub-chunk uses the ANMF's pad byte failed at frame 1). The `inventory` model and its quirk tests now describe the fixed walk.
- A pre-stopped cancellation token now fails native lossy decodes: `DecodeRequest::decode_rgba`/`decode_rgb` (via `WebPDecoder::read_image`) and `WebPDecoder::read_frame` decoded VP8 content to completion because the VP8 context carries no stop token (568647d fixed only the zencodec adapter). Entry checks added; `tests/lossy_cancellation.rs` fails 2/3 without them. Found while backporting to 0.4.x.
- Test coverage from the 0.4.x backport: `tests/anmf_alph_dims_mismatch.rs` pins the 6c63e9e ALPH/ANMF dimension guard (panics without it); `h1_predictor_transform_allocation_rejected_with_alpha` pins the lossless sub-image memory gate, which the existing opaque H1 test does not (it passes with the gate removed); `committed_animations_match_libwebp` diffs the committed animated samples frame-by-frame against libwebp.

- Keep native animation timestamp arguments and decoded frame fields as u32.
  Wide checked arithmetic refuses unrepresentable cumulative time, including
  final-frame duration; decoder overflow stays terminal until reset. Public
  timestamp widening is not part of PR105 (`c8c170da`).

- Retain decoded ICC context and resolved color descriptors consistently across
  one-shot, scanline-batch and animation views; BGRA negotiation preserves
  color metadata and works by rows. Extraction denial still removes ICC bytes
  (`1467ccb8`, `a5c45dcc`).

- Reject a known oversized whole-file source before requesting input even when the offered window starts at a nonzero offset; preserve the typed limit cause and terminal error state.

- Keep native probe failures for complete malformed VP8X files; early canvas-header fallback applies only to incomplete RIFF input.

- Check whole-file input and memory caps before requesting a source prefix, retain typed limit causes, and validate complete animation limits after an early header. VP8X probing accepts its complete canvas header before an image chunk arrives.
- Extend the scanline-batch adapter to VP8L, first animation frames, and settings requiring a full decode, using a full-image batch. Native VP8 strips remain available. Still inputs can also be read through the animation entrypoint as one frame.
- Emit structured orientation through EXIF when no source tag exists, and report the quality actually selected for an unsupported fidelity target.

- f32 input is stored as 8-bit sRGB, but a caller's CICP calling it linear (transfer 8) was turned into a linear ICC profile next to the sRGB samples, so readers decoded them as linear. The transfer now moves to sRGB, keeping the primaries, before the profile is synthesized. Test: `a_linear_cicp_on_f32_input_is_written_as_srgb`.
- Streaming encode (`push_rows` + `finish`) of lossy RGB8 without sharp YUV
  now gives the bytes and pixels `encode` gives. It converted row pairs to
  YUV with its own converter at a fixed chroma precision, while `encode`
  picks libwebp-exact chroma at method >= 1, so their pixels differed
  (found by zencodecs' N x M transcode matrix: 6 RGB8-source cells,
  645-3459 differing samples). The streaming path now keeps rows in the
  encode layout and encodes them at `finish`. Rows held during push grow
  from 1.5 to 3 bytes per pixel; the peak at `finish` should be about the
  same (RGB rows plus padded YUV, versus YUV planes, a packed copy and a
  padded import), but that is reasoning, not a measurement.
  New test `push_rows_matches_one_shot_bytes` covers lossy m0-m6 and
  lossless, RGB8 and RGBA8, five sizes, five strip heights.
- Preserve typed unsupported-operation causes in encoder and decoder error chains, including erased animation-timing refusals.

### Dependency integration

- The zencodec 0.2 family at `e59b3803` in the root, fuzz and recompress graphs (`36ce59f3`). The root graph also keeps registry zencodec 0.1.26 for the zenpng 0.1.4 dev-dependency, which dev tools use only to decode PNG. The zensim git dependency points at imazen/zensimx, the renamed repository (`40927173`, from main `53fbe608`).

- Align the root codec, I/O driver and testkit source with zencodec `802952b7`; provide a reproducible rustdoc-JSON semver check for unpublished root patches.
- Align root, fuzz and recompress locks with the separate metadata-channel probes in zencodec `d327434b`; add locked standalone gates and an assertion that every shared-interface package uses that same source.

- Align temporary zencodec/zenmeta/testkit pins with the checked fidelity and operation-matrix contracts (`4fda4391`). Replace coordinated git pins with released versions before publication.


### Tests

- `tests/pulse_polls.rs` (builds against either zencodec): for a legacy token, a pulse that cannot report and one that can, every operation polls once per checkpoint, never loses cancellation, and a reporting pulse keeps its reports (`85740749`). `tests/pulse_calls.rs`: a call's pulse and the job's pulse each stop every animation call (`85740749`). `tests/stop_reasons.rs`: every native decode poll keeps a timeout's reason (`8c7320c2`).

- Exercise unchanged shared `check_all`, fixture pixels and structural header boundaries, slice/read-at/pull/first-frame parity with preferred formats, typed admission and exact-cap EOF, and independent libwebp readback of structured orientation.

- Exercise shared timing boundaries, rejected-frame state, policy admission and
  inventory limits/dispatch with the reusable codec testkit.


- Give the independent recompress workspace the shared zencodec patch it needs
  while 0.1.27 is unpublished; parent package patches are not inherited.

- Timing tests compare rational durations directly, retaining their existing
  exact expectations without the deprecated millisecond projection.

### Animation timing

- Add ordinary rational timing with cumulative millisecond rounding and explicit
  exact timing. Each ordinary push reports the duration actually encoded.
- Reject 24-bit duration overflow and cumulative timestamp overflow before
  accepting a frame, rather than failing during finalization or saturating time.
- Pin the coordinated unpublished zencodec contract from PR138. Existing
  millisecond entrypoints retain their signatures.
- CI targets macOS ARM64 only.

- Prefetch the WebP inventory corpus before i686 tests and mount its cache explicitly into the cross container; retain the existing conformance assertions.

- Inventory input-size failures now retain typed `LimitExceeded::InputSize`
  (approved expectation update); decode keeps its existing native error.

### Metadata inventory

- Default-off `inventory` reuses PR106 (`cd09b5bd`), preserves typed part causes,
  and returns typed unsupported when disabled. Existing metadata decoding does
  not require the walker. See docs/metadata-integration.md for scope and checks.
- Native/i686 inventory regressions, no_std, clippy, the fuzz target, and
  ExifTool container comparisons pass against the pinned contract (`c1c3292f`).
- The crates.io 0.4.4 API comparison retains the existing main-branch
  EncodeError::LimitExceeded tuple break; inventory itself was not published.


### Fixed

- **wasm32 SIMD128 lossy encoder produced different bytes than every other
  target** (174 of 336 lossy golden cases). Two kernels diverged from their
  scalar references: `tdisto_4x4_fused_wasm` transposed its two packed 4×4
  blocks with two interleave stages instead of three, so the spectral
  distortion mixed source and reconstruction columns (affects I4 / I16 / UV
  mode decisions at the RD methods); `sse_8x8_chroma_wasm` halved a stride
  that callers already pass as the chroma width, comparing predictions
  against the wrong source rows. The bitstreams were valid but encoded with
  worse mode decisions than on x86/ARM. Now byte-identical to x86_64 and
  aarch64 on all 510 golden cases.

### Added

- **Golden codec hashes** (`tests/golden/`): 510 synthetic full-coverage
  cases (11 patterns × 8 sizes from 1×1 to 130×66 × 5 alpha modes × 22
  lossy/preset/lossless configs, plus 6 animations) pin the encoded-bytes
  hash and a hash over every decode mode (RGBA/RGB/BGRA/BGR/ARGB, the three
  premultiplied layouts, RGB565, RGBA4444, YUV, no-fancy, dithering,
  animation). Asserted by a lib unit test on every CI target incl. wasm32
  (scalar and SIMD128), and by `tests/golden_codec.rs`, which also requires
  every decode digest to equal libwebp's. Re-bless with
  `ZENWEBP_GOLDEN_BLESS=1 cargo test --release --test golden_codec`.
- Randomized wasm-vs-scalar differential tests for the wasm quantize,
  residual-cost, distortion and SSE kernels (also run against the x86 tier
  to keep the input domain honest).

### Changed

- **Premultiplied, RGB565 and RGBA4444 decode output now match libwebp
  byte for byte.** `decode_{rgba,bgra,argb}_premultiplied` round down
  (`floor(C*A/255)`, libwebp `MODE_rgbA`/`bgrA`/`Argb`) instead of to
  nearest. `decode_rgb565` / `decode_rgba4444` truncate channels to 5/6/5 and
  4 bits instead of rounding, and store each pixel **high byte first**
  (libwebp's default `WEBP_SWAP_16BIT_CSP=0`) instead of little-endian u16.
  Callers that read the 16-bit formats as native little-endian `u16` must
  byte-swap. Values change by at most one quantization step.

### Fixed

- **wasm32 SIMD128 loop filter produced wrong pixels** on 3,339 of the
  8,722 lossy files in the parity corpus (38 %; every one had the loop
  filter on), near macroblock edges. `do_filter6` used `p0 - q0` instead of the VP8 base delta, and the
  base delta saturated `3*(q0 - p0)` before adding `p1 - q1`. The wasm
  filters now mirror libwebp's `DoFilter{2,4,6}_SSE2`; wasm (scalar and
  simd128) output is byte-identical to x86_64 and libwebp across the
  397,593-comparison parity corpus.

### Fixed

- **`UpsamplingMethod::Simple` (no-fancy upsampling) now works.** The setting
  was stored and never read, so every lossy decode used fancy upsampling.
  Point-sampled output is now byte-identical to libwebp's
  `no_fancy_upsampling` across `DecodeRequest`, `WebPDecoder` and
  `AnimationDecoder`; the zencodec streaming decoder falls back to the full
  decode for it. The `gallery1_nofancy` reference PNGs, which had been
  regenerated from the broken output, are restored to dwebp's. (6ca63e2)
- **Animation compositing is byte-identical to libwebp's `WebPAnimDecoder`.**
  Keyframes are copied instead of blended against the cleared canvas (which
  lost up to ~50 levels on translucent pixels and zeroed RGB under alpha 0);
  pixels inside a background-disposed previous frame are copied raw; the
  previous frame is disposed even when the current frame has no alpha (stale
  pixels survived before); the blend uses libwebp's `(dst_a*(256-src_a))>>8`. (6ca63e2)
- **Animations without frame alpha no longer lose transparency.** When a
  background dispose or an undersized first frame leaves transparent canvas
  pixels, `has_alpha()` / `AnimationInfo::has_alpha` now report alpha, so
  frames decode as RGBA instead of turning those pixels opaque black. (6ca63e2)

### Added

- `dev/decode_parity_sweep.rs`: wide-corpus decoder parity sweep vs libwebp
  (13,601 files, 43,414 comparisons, all exact —
  `benchmarks/decode_parity_2026-10-01.md`), and
  `tests/libwebp_decode_parity.rs` pinning the cases above. (6ca63e2)

### Changed

- **The classifier takes an `Offer`; the `&dyn FeatureProvider` path is gone.**
  `zenanalyze-api` cut `FeatureProvider` / `ProviderError` / `OwnedCatalog` before
  its 0.1.1 shipped — the contract is data, not behaviour, and the model is push
  (the host hands over an offer, the codec answers yes/no, and scans itself on
  "no"). Accordingly:
  - `classify_image_type_with_provider(&dyn FeatureProvider, …)` → removed. Use
    `classify_image_type_from_offer` / the new
    `classify_image_type_from_owned_offer` when a host already ran a pass.
  - `bundled_provider()` → removed.
  - `classify_image_type_rgb8` / `_diag` keep their signatures and now run their
    own pass via `zenanalyze::offer_for_request`.

  **Nothing published is affected.** crates.io serves zenwebp 0.4.4, which has no
  `analyzer` feature at all — this entire surface is unreleased, so no version
  bump is owed for the removal.

- **`analyzer-bundled` removed; `analyzer` now pulls `zenanalyze` too.** The
  second flag bought "analyzer without zenanalyze", a configuration nobody
  shipped. Its real cost was a split gate: the ubuntu `Clippy` job only ever ran
  `--features analyzer`, so the five `dev/` targets gated behind
  `analyzer-bundled` were **never linted** and had accumulated six clippy
  findings (`manual_clamp` ×3, `manual_is_multiple_of` ×2, `&PathBuf`→`&Path`),
  all fixed here. One flag, one configuration, one gate.

  The rule that actually matters is unchanged and independently checkable: no
  `zenanalyze` type appears in any public signature, so a host on a different
  `zenanalyze` version can still drive `classify_image_type_from_offer`.

**Next release from main is 0.5.0** — the picker removal (1adbec3) and the
`At<zencodec::CodecError>` Pattern-B migration (#69) below are already on
main; the manifest is pre-bumped so a publish from head cannot ship them
under a reused/lower version. **0.4.5 was published 2026-05-02 (`dbc43c4`)
and then yanked** (bundled a `zenpredict`-baked model via `include_bytes!`
for the picker feature — see `docs/RECOVERY_REGISTER_2026-05-08.md`); the
last currently-installable version is **0.4.4**. crates.io/cargo permanently
reserve a version number once published even if yanked, so 0.4.5 cannot be
reused — main has been accumulating unreleased changes on top of the yanked
0.4.5 point ever since, including the picker's full removal (this yank's
root cause) and multiple breaking changes. 0.5.0 covers all of it, matching
the re-release plan recorded in `docs/RECOVERY_REGISTER_2026-05-08.md`
("Tag as 0.5.0 (minor bump for API; 0.4.5 yanked)").

### Fixed

- **VP8L lossless encode now honours cancellation internally.** The lossless
  path polled `stop` only at top-level phase boundaries; the passes in between —
  hash-chain construction, the three backward-reference strategies,
  cache-size search, cache application, 2D-locality conversion,
  trace-backwards optimisation, predictor/cross-colour/near-lossless/palette
  transforms, per-tile histogram construction, entropy-bin/stochastic/greedy
  histogram clustering, and the final token-emission loop — each ran to
  completion uninterruptibly. On a 2048×2048 RGBA lossless encode that meant
  ~1.3 s with a single poll. All of those internals now take
  `&dyn enough::Stop` and return `Result<_, StopReason>`, checking every
  ~32K covered pixels/tokens (loops whose counters advance by whole match
  lengths poll on crossed boundaries instead). Measured worst inter-poll gap on
  that workload: ~12 ms. Encoded output is unchanged; no public API moved.

### Changed (2026-08-29, dependency version ranges)

- **Third-party dependency pass — 64 lockfile packages + `hashbrown` `"0.16"`
  → `"0.17.1"`.** The lockfile half was run as `cargo update -p …` naming each
  of the 209 third-party packages individually, with every zen-family crate
  excluded (`zencodec*`, `zenpixels*`, `zenpng`, `zensim`, `zenanalyze*`,
  `zenyuv`, `zenbench`, `zenblend`, `zenresize`, `zenquant`, `zenflate`,
  `archmage`, `magetypes`, `garb`, `linear-srgb`, `whereat`, `enough`,
  `butteraugli`, `fast-ssim2`, `codec-corpus`), so nothing in the sibling graph
  moved. Notable: **`yuv` 0.8.15 → 0.8.17** (the colour-conversion path),
  `bytemuck` 1.25.0 → 1.25.2, `thiserror` 2.0.18 → 2.0.20, `libc` 0.2.186 →
  0.2.189, `memchr` 2.8.2 → 2.8.3, `imgref` 1.12.2 → 1.12.3, `flate2` 1.1.9 →
  1.1.10, `crc32fast` 1.5.0 → 1.5.1, `cc` 1.2.64 → 1.4.4, `zune-core` 0.5.1 →
  0.5.3. `getrandom` 0.4.2 → 0.4.3 also drops the whole
  `wit-bindgen` / `wasm-encoder` / `wasmparser` / `wasip3` subtree it used to
  pull in — a transitive simplification, not a capability change.

  **`hashbrown` was the one requirement that actually blocked a newer
  release**, and it is a `no_std` core dependency, so it was checked rather
  than assumed. hashbrown is used in exactly one place — `chunks: HashMap<
  WebPRiffChunk, Range<u64>>` in `src/decoder/api.rs` — and only ever through
  `entry().or_insert()`, `contains_key()` and `get()`. It is **never iterated**,
  so hasher or iteration-order changes across the bump cannot reach any output
  byte. 0.17.1 still offers the `default-hasher` feature this crate selects and
  declares `rust-version = 1.85.0`, comfortably under the declared MSRV of 1.93.

  Verified against the refreshed graph: the **libwebp byte-parity gate passes
  8/8** (`cargo test --features __expert --test libwebp_byte_parity`), the
  **SIMD tier parity suite passes 5/5**, and the test suite is green across the
  feature matrix — 735 default, 602 `--no-default-features` (the no_std path
  that actually exercises hashbrown), 737 with
  `std,pixel-types,imgref,cms`, 0 failures anywhere. `cargo fmt --check` and
  `cargo hack check --rust-version` (MSRV 1.93) are clean.

  `cargo clippy --all-targets -- -D warnings` reports 16 errors on this
  aarch64 host — the documented arch-dependent lint baseline described under
  "CI: lint gates go in the `Clippy` job" in `CLAUDE.md` (x86-only SIMD macros
  in `loop_filter.rs` / `yuv.rs`, the `u8x32` import in
  `lossless_transform_simd.rs`, and friends; live on x86, cfg-shaped, not dead
  code). It reproduces identically on the *pre-update* lockfile and manifest,
  so it is not caused by this pass, and CI's `Clippy` job runs `ubuntu-latest`
  only.

  The three **nested** tracked lockfiles were refreshed under the same
  third-party-only constraint: `fuzz/Cargo.lock` (21 packages),
  `apidoc/Cargo.lock` (14), and `zenwebp-recompress/Cargo.lock` (27 —
  `anyhow` 1.0.104, `bytemuck` 1.25.2 and friends). `fuzz` and `apidoc` still
  `cargo check --all-targets` clean, and the nested recompress workspace —
  which path-depends on the `zensim` / `zenpixels` / `zenanalyze` siblings and
  has its own weekly `recompress.yml` — builds and passes its full suite
  (**41 tests, 0 failures**). Its sibling path-deps were left untouched, as
  zen-family deps are out of scope here.

- **`zencodec` / `zencodec-testkit` / `zenpixels` / `zenpixels-convert`
  requirements now span the published minor AND the next one**: `zencodec
  >=0.1.26, <0.3.0`, `zencodec-testkit >=0.1.0, <0.3.0`, `zenpixels >=0.2.11,
  <0.4.0`, `zenpixels-convert >=0.2.13, <0.4.0` (both the normal and dev-dep
  entries). For a `0.x` crate Cargo treats the minor as the major, so a plain
  `"0.1.26"` meant `^0.1.26` = `>=0.1.26, <0.2.0` and a `zencodec 0.2.0` release
  would have been invisible until this manifest was hand-edited — the
  coordinated wave the `zencodec 0.1.26` rollout cost every consumer repo. Floors
  are unchanged and nothing newer is published, so resolution is identical
  (`cargo metadata --all-features`: one copy of each). Caveat: the *published*
  `zencodec-testkit 0.1.0` still declares `zencodec ^0.1.26`, so it must
  republish with its own widened range before `zencodec 0.2.0` ships, or this
  dev-dep graph would carry two `zencodec` copies whose types do not unify.
  `zenwebp-recompress`'s `path =` / `workspace = true` bindings are untouched.
  The standing current-plus-next rule is documented in the zencodec repo's
  `CLAUDE.md`.

### Fixed (2026-08-29, `zenwebp-recompress` — 2.5 months of unseen drift)

- **`zenwebp-recompress` builds again: `ZensimProfile::A` was gated out from
  under it by a sibling.** zensim 0.3.0 deprecated generation-A and put it
  behind a new `deprecated-profiles` Cargo feature. That feature is ON in
  zensim's *own* default set, but this workspace takes
  `zensim = { default-features = false }`, so the variant simply vanished and
  `src/measure.rs:60` stopped compiling. The dep now names
  `deprecated-profiles` explicitly.
  **Scores are unchanged — this is deliberately NOT a migration to `B`.** The
  obvious-looking fix (follow the deprecation note to
  `ZensimProfile::B` / `codec_target()`) would have been a **score change
  wearing a rename's clothes**: zensim documents `B` vs `A` as a trade, not
  strict dominance, and every constant in
  `zenwebp-recompress/src/calibration/calib_tables.rs` is an absolute
  zensim-**A** score from a 248,501-cell A-scored sweep, as is the public
  `target_zensim_a` knob. Re-pointing the profile without re-fitting that
  table would have left every projection silently miscalibrated and made all
  previously recorded numbers incomparable. `A` stays pinned until a B-scored
  recalibration sweep lands. The profile is now a single `measure::PROFILE`
  constant guarded by `profile_is_pinned_to_zensim_a`, which was watched to
  fail (`left: "zensim-b"`) before landing.
- **Clippy's `chunks_exact_to_as_chunks` (new in the 1.98 toolchain) broke the
  lint gate.** A second, independent rot in the same dormant window, hidden
  behind the compile error above — CI never reached the clippy step to report
  it. Six sites in `src/vp8x/{edit,emit}.rs` test code converted to
  `as_chunks::<4>()`; semantics identical, transcoder unchanged.
- **`recompress.yml` now also runs on a weekly schedule + `workflow_dispatch`.**
  Root cause of both breaks above: the workflow fires only on a `paths:` filter
  over this repo, but what actually breaks it — the sibling `main`s it
  path-depends on (zensim / zenpixels / zenanalyze) and the `stable` toolchain
  — moves entirely outside those paths. Nothing matched the filter between
  2026-06-12 and 2026-08-29, so the workflow did not run for 2.5 months and
  two breaks accumulated unseen. A time trigger is the only one that can catch
  external drift; it bounds the blind window to a week. The push filter is kept
  (a 3-OS matrix on every unrelated commit is not worth it) and isolation is
  preserved — a red scheduled run still cannot block zenwebp's core CI.

### Fixed (2026-08-29, CI)

- **Pushes to `main` now cancel their superseded CI runs.** Both `ci.yml` and
  `recompress.yml` keyed their concurrency group on
  `${{ github.head_ref || github.run_id }}`. `github.head_ref` is populated
  only for `pull_request` events, so on a push it was empty and the group fell
  through to `github.run_id` — unique per run, so no two pushes ever shared a
  group and `cancel-in-progress` could never fire. Every push started a full
  six-platform matrix that ran to completion even when three commits landed
  seconds apart. Now keyed on `${{ github.ref }}`, which is set for both event
  types (`refs/heads/main` on push, `refs/pull/N/merge` on a PR), so PR
  cancellation is unchanged and consecutive pushes supersede each other.

### Changed

- **The `analyzer` feature now speaks the `zenanalyze-api` contract** — it takes
  an `Offer` or a `&dyn FeatureProvider`, so a host on any `zenanalyze` version
  can drive the classifier, and `analyzer` alone pulls in no `zenanalyze` (owner
  directive 2026-08-28, "zenanalyze-api should be the sole contract and
  intermediary so different zenanalyze versions can compile together", corrected
  the same day to "a direct dep is okay though, a reanalysis might be needed
  anyway if the upstream provided features are insufficient" — so
  `analyzer-bundled`'s direct dep is permitted and normal, not a leftover; see
  `docs/sole-contract.md` in imazen/zenanalyze).

  **This fixes a feature that had not compiled.** `src/encoder/analysis/
  classifier.rs` named `zenanalyze::feature::AnalysisFeature` variants directly
  while the manifest pinned published `zenanalyze 0.1.0`, so once
  `IndexedPaletteWidth` was replaced upstream by `PaletteLog2Size`,
  `cargo build --features analyzer` failed outright — the manifest said so and
  told local devs to hand-patch a sibling checkout, and CI never enabled the
  feature. `--features analyzer` now builds anywhere and is covered by CI.

  The classifier reads its ten signals by **bare name**
  (`zenanalyze_api::Select::Names`), so an upstream re-definition can no longer
  break it: thresholds, not fitted coefficients, so a code drift doesn't
  invalidate the rule. Every threshold and its numeric value is unchanged.

  New API (contract-only, `analyzer`): `CLASSIFIER_FEATURES`,
  `classifier_request()`, `diag_from_offer` / `diag_from_owned_offer`,
  `classify_image_type_from_offer`, `classify_image_type_with_provider`. The
  first two let an orchestrator unionize this classifier's ask with other
  codecs' and run ONE shared analysis pass.

  New feature `analyzer-bundled = ["analyzer", "dep:zenanalyze"]` supplies
  `zenanalyze::Analyzer` as a default provider, keeping the zero-argument
  `classify_image_type_rgb8` / `_rgb8_diag` entries and the encoder's internal
  Auto-preset + target-zensim paths working with no caller plumbing. This crate picks an
  analyzer version on the caller's behalf there; the `dev/` feature extractors
  ride on it too.

  CI: `--features analyzer` (tests) and `--features analyzer-bundled` (tests +
  a dev-example build) run in the cross-OS `Test` job; the analyzer **lint** gate
  runs in the ubuntu-only `Clippy` job. It cannot live in the `Test` job —
  zenwebp's lint baseline is clean only on x86, and the aarch64 legs carry eight
  pre-existing arch-gated dead-code findings (the x86 SIMD macros in
  `loop_filter`/`yuv`, the `u8x32` import, the scalar fallbacks) that fire under
  `-D warnings`.

  Tests for the contract path (`classifier::contract_tests`, gated on `analyzer`
  alone, so they run in exactly the configuration a consumer ships): every name
  in `CLASSIFIER_FEATURES` reaches the `ZenanalyzeDiag` field it feeds with its
  native type intact, a missing feature defaults instead of shifting its
  neighbours, and the offer entry preserves both the `Icon` carve-out and the
  flat-block `Drawing` rule. **Negative control run:** reintroducing the exact
  defect — reading `indexed_palette_width` instead of `palette_log2_size` —
  fails `every_classifier_feature_reaches_its_diag_field` (`left: 0, right: 7`)
  and passes once reverted. By-name lookup gives up the compiler's rename check;
  this is what replaces it.

  Migration: callers of `classify_image_type_rgb8` either enable
  `analyzer-bundled` (unchanged behaviour) or, better, pass a provider /
  shared offer. Since the old feature could not be built, no working caller
  can be affected.

### QUEUED BREAKING CHANGES

- `decode_yuv420` (free function and `DecodeRequest`) refuses animated files with `DecodeError::UnsupportedFeature`, as libwebp's `WebPDecode` does, instead of converting the first frame's composited canvas to YUV. The pixel decodes (RGB/RGBA/BGRA/…, `DecodeRequest::decode*`, `StreamingDecoder`, zencodec) still return the first frame. User decision 2026-10-25; `tests/animated_still_decode.rs` checks both against libwebp and `AnimationDecoder`.
- Published 0.4.4 comparison: nine codec-trait associated errors now use
  `At<CodecError>` instead of native errors (already in `6d4cec44`); see
  [metadata integration](docs/metadata-integration.md).
<!-- Not yet landed. Batch into a future 0.x minor once approved. -->
- Remove `MuxError::FrameOutOfBounds` — never constructed anywhere in the
  crate (#78-C). Public enum variant, so it waits for the next breaking
  batch.
- `LossyConfig::exact` (lossy `WebPCleanupTransparentArea` opt-out, the
  `cwebp -exact` equivalent) — a new public field on a `#[non_exhaustive]`
  struct is additive, but it changes the documented meaning of `exact`
  ("not applicable to lossy") and needs a decision on the default (#78-A).
- Demuxer/decoder duplicate-chunk policy: the demuxer is last-wins, the
  decoder first-wins (`or_insert`) for ICCP/EXIF/XMP/VP8L; pick one and
  align both (#78-C). Behaviour change for files with duplicated chunks.

### Changed (2026-08-27 issue sweep)
- **`zencodec` dependency moved to the published registry release `0.1.26`**
  (was `0.1.25` + a `[patch.crates-io]` git pin to pre-release rev
  `44ca7927`); `zencodec-testkit` dev-dep likewise moved from the same git
  rev to registry `0.1.0`, and `fuzz/Cargo.toml` dropped its mirror of the
  patch. No source changes were needed: the crate's `CategorizedError`
  impls (`Image`/`Request`/`Resource`/`Stopped`/`Io`) already used the
  0.1.26 names — the `Lifecycle` → `Stopped` rename between the pinned rev
  and the tag never appeared here. Full default test suite green against
  the registry build.
- **`chunks_exact(N)` → `as_chunks::<N>()`, slice 1 of #76 (31 of 78 sites):**
  the VP8L decoder's inverse-transform loops (predictors 5/7/10/11/12/13,
  scalar color transform, subtract-green, color-indexing) and the SSE2
  kernels' scalar tails. Measured, not assumed: pixel output byte-identical
  (checksums + the libwebp golden / roundtrip gates), `cargo asm` shows the
  same bounds-check count before and after on every dispatch symbol, and
  wall-clock is flat within before-vs-before drift — for these loops the
  lint fix is hygiene, not an optimization
  (`benchmarks/as_chunks_migration_2026-08-27.md`).
- **`chunks_exact(N)` → `as_chunks::<N>()`, slice 2 of #76 — migration
  complete, package-level `chunks_exact_to_as_chunks` allow dropped.** The
  remaining 24 lib sites (VP8L decoder color-cache insert + entropy image,
  animation canvas clear / composite, `iwht4x4`, the alpha-fallback
  lossless writer `encode_frame_lossless` and its run-length helpers, the
  `Bgr8`/`L8` → `Rgb8` expansion, `as_f32_slice`, the parity alpha-plane
  extraction, the unused `fill_rgba_row_simple_scalar`, the `target_zensim`
  luma plane, the `analyzer` RGBA→RGB helper, and the big-endian VP8L argb
  packing) plus ~100 test / dev / example / fuzz-target sites. Only
  runtime-width `chunks_exact(width * 4)` / `(stride)` / `(bpp)` iterators
  remain, which the lint does not cover. Gates (same doc, slice 2): the
  `dev/output_hash.rs` COMBINED hash is byte-identical
  (`b1309ba43b9b5e43` before and after, 8 images × both cost models),
  every decode/encode checksum in a 16-case harness is identical, the whole
  CI feature matrix + wasm (wasmtime) + SIMD tier parity pass locally, and
  `cargo asm` shows the same bounds-check count on every touched symbol
  (`iwht4x4` 0/0, `read_frame` 7/7, `decode_image_stream` 8/8,
  `encode_frame_lossless` 5/5, `composite_frame` 6/6). zenbench A/B
  (`decode_compare`, `decode_lossless_compare`, `encode_vs_libwebp` against
  `--save-baseline` runs of `main@origin`): every zen/libwebp ratio within
  the libwebp control's own jitter, encode 22/22 unchanged. The scratch
  harness's wall-clock is flat within drift on 15 of 16 cases; the 16th
  (1024² lossless m2 from `Bgra8`,
  +2.7% min-of-runs) bisects to `src/decoder/lossless.rs`, a file the
  lossless *encoder* never executes — a code-layout shift, recorded in the
  doc rather than hidden. Net: #76's "real optimization" hypothesis is
  falsified for the whole codebase; the migration is hygiene.

### Changed (2026-08-28, #71 probe)
- **VP8L histogram clustering walks libwebp's compact array (refs #71):
  the entropy-bin phase re-examines the slot a swap-with-last removal just
  filled, the stochastic RNG picks index that same compacted order, greedy
  pairs are formed/ordered by position, and remap ties + final group
  numbering follow it (`meta_huffman::Compact`).** Verified decision for
  decision against the instrumented libwebp: on `weather` m5 the phase
  counts now match (995 → 193 → 42 → 12 groups), the entropy-bin and
  queue-push sequences agree until a tile whose histogram differs, and
  under libwebp's hash-chain accounting (`Vp8lConfig::parity`) the file
  is 1.0004 of libwebp (was 1.0012). Default mode on the 11-file m4/m5
  set: −0.010 % vs the previous state, zen/libwebp **1.0001** (from 1.0016
  before the #71 work). What remains on `weather` (1.0057 tuned vs 1.0004
  parity) is the deliberate tuned hash-chain accounting, not clustering —
  re-measured with `issue71_probe --parity`: libwebp's accounting would
  cost +1 740 B on the set (+0.006 %), so the tuned default stands.
  Byte-parity sweep unchanged (3080/3080, alpha 192/192);
  `dev/output_hash.rs` COMBINED `4ecf20dac54d177f` → `31a62d4d81dc3de4`.
- **VP8L entropy binning uses libwebp's quartile bin function (refs #71).**
  `get_bin_id_for_entropy` cut the dominant-cost range in thirds
  (`(NUM_PARTITIONS − 1)·delta/range`); libwebp's `GetBinIdForEntropy` is
  `(int)((NUM_PARTITIONS − 1e-6)·delta/range)` in double — quartiles. Found
  with the new instrumented-libwebp differential
  (`dev/libwebp-histo-trace/`: `build.sh` + `instrument.py` + `main.c`,
  paired with `HISTDBG=1` on the `mode_debug` probe), which also shows the
  pair costs are identical on both sides. Measured a wash on the 11-file
  set (+0.007 %): CID22 photos now land on libwebp's group counts exactly
  and shrink, `weather` m5 1.0058 → 1.0012, `archives` m5 1.0022 → 1.0014,
  three screens grow ~0.1 %. The stochastic stop condition also now matches
  (`size >= target` keeps merging; zero byte effect). The harness also dumps
  both encoders' backward-reference streams (`LREF` / `ZREF`): the residual
  #71 gap starts at one TraceBackwards choice (libwebp `M d=1 l=8` +
  literal vs zenwebp `M d=5 l=9` at token 888/966 of `weather` m5),
  recorded in the doc as the next chunk. Byte-parity sweep
  unchanged; `dev/output_hash.rs` COMBINED `4ab15c58a26f87e0` →
  `4ecf20dac54d177f`.
- **VP8L stochastic clustering ports two `HistogramCombineStochastic`
  details (refs #71): −0.023 % more on the 11-file m4/m5 set, zen/libwebp
  1.0004 → 1.0002.** The push threshold is tightened inside the sampling
  loop (`best_cost = curr_cost` after every better pair, so the 9-slot
  queue only fills with pairs better than the running best) and a pair is
  ordered by compact position so the merge keeps the lower slot and the
  compaction / later RNG picks match libwebp's. Group counts now track
  libwebp's (archives m5 17 → 21 vs 25, weather m5 11 → 13 vs 12).
  Cumulative #71 effect on the set: 1.0016 → 1.0002; weather m5 1.0083 →
  1.0058, archives m5 1.0058 → 1.0022. Byte-parity sweep unchanged;
  `dev/output_hash.rs` COMBINED → `4ab15c58a26f87e0`.
- **VP8L entropy-bin clustering ports libwebp's `try_combine` gate (refs
  #71): −0.116 % lossless bytes on the 11-file m4/m5 set, zen/libwebp
  1.0016 → 1.0004.** `HistogramCombineEntropyBin` only merges a same-bin
  pair that passes the cost test if the combined histogram keeps trivial
  red/blue/alpha symbols or both candidates are already non-trivial there;
  otherwise it counts a per-bin failure (merging regardless after 32).
  zenwebp merged on the cost test alone and lost the single-symbol codes,
  ending with fewer Huffman groups than libwebp on every cell
  (`benchmarks/issue71_probe_2026-08-28.md` §3b: `nasa__voyager` −11.3 KB,
  85 → 93 groups; `weather` m5 1.0083 → 1.0068; CID22 photos unchanged).
  Byte-parity sweep unchanged (3080/3080, alpha 192/192);
  `dev/output_hash.rs` COMBINED → `430d62a5b59b819d`.
- **VP8L histogram clustering drops empty tile histograms before
  clustering, like libwebp's `HistogramCopyAndAnalyze`** (refs #71). Tiles
  fully covered by LZ77 copies from earlier tiles (27 % of the 16px tiles on
  the `weather` screenshot) used to stay active through the entropy-bin,
  stochastic and greedy phases, skewing the bin ranges, the iteration /
  sample counts and the RNG-driven pair picks; they are now inactive from
  the start and get the previous tile's symbol on remap
  (`Histogram::is_empty`). Measured neutral: −210 B over the 22-cell
  11-file m4/m5 set (−0.001 %), no group count changed, byte-parity sweep
  unchanged (3080/3080 base, alpha 192/192). `dev/output_hash.rs` COMBINED
  moves `b1309ba43b9b5e43` → `5bd48ee3963f2783` (lossless + lossy-alpha
  sections).
- **Added `dev/issue71_probe.rs` + `decoder::vp8l_transform_dump`
  (`mode_debug`)**: parses both zenwebp's and libwebp's lossless streams
  with our decoder and splits the size gap into transform sub-images,
  Huffman tables, pixel data and the main image's literal / cache / copy
  token mix. Finding
  (`benchmarks/issue71_probe_2026-08-28.md`): the predictor mode maps and
  cross-color tiles are **identical tile for tile** to libwebp's at m4 and
  m5 on both #71 files — suspects (1) mode-image coding and (3) greedy
  tie-breaking are falsified — and the whole gap is the main image's
  histogram clustering ending with fewer Huffman groups than libwebp on all
  22 cells (e.g. 10 vs 12, 17 vs 25) while the token streams agree to
  0.1–0.3 %, plus a small cross-color sub-image coding difference (≤273 B).

### Fixed (2026-08-27 issue sweep)
- **#78 review backlog, encoder-config subset (refs #78; the issue was
  auto-closed by 2dc3853's `fixes` trailer with ~23 items still open):**
  - `target_zensim` probes now carry the request's `stop` / `progress`
    callbacks — cancellation was ignored for the whole closed loop.
  - `EncodeRequest::encode_with_stats` honors `target_zensim` like
    `encode()` does (it single-passed silently); the returned stats are the
    winning pass's. `LossyConfig::encode_pixels_with_metrics` (crate) now
    yields `(bytes, EncodeStats, metrics)`.
  - `AnimationEncoder::add_frame*` refuse a lossy config with
    `target_zensim` set (`EncodeError::UnsupportedOperation(AnimationEncode)`)
    instead of silently single-passing every frame.
  - `EncoderConfig::with_lossless` now preserves `alpha_quality` and
    `target_size` in both directions, as its doc promised.
  - `LossyConfig::validate` checks `alpha_effort` (new
    `ValidationError::AlphaEffortOutOfRange`, range `0..=6`;
    `ValidationError` is `#[non_exhaustive]`).
  - Animation frames use the still path's content-based ALPH gate: an
    opaque RGBA/BGRA frame no longer carries a redundant all-255 ALPH chunk.
  - The literal-only VP8L writer behind `encode_frame_lossless`'s
    `implicit_dimensions` flag was unreachable (both callers passed `false`)
    and is removed along with its helpers and the never-read
    `EncoderParams::use_predictor_transform`; output is byte-identical
    (`dev/output_hash.rs` COMBINED `b1309ba43b9b5e43`, byte-parity gate).
  - Docs: `LosslessConfig::{alpha_quality,target_size}` state that the
    lossless encoder does not use them; `WebPDecoder::set_memory_limit`
    now documents that it bounds metadata-chunk copies, not image buffers
    (`Limits::max_memory` does).
  - Tests: `tests/review_backlog_78.rs` — each watched to FAIL against its
    defect (gate removed / callback dropped / bypass restored).
- **#78 review backlog, decoder/mux subset (refs #78):**
  - `AnimationDecoder::decode_all` enforces `Limits::max_memory` on the
    RETAINED total (working canvas + every frame copy) and fails with
    `MemoryLimitExceeded` before the next copy; the per-frame check inside
    `read_frame` never saw the accumulation. `next_frame` streaming under
    the same budget is unaffected.
  - `Limits::max_file_size` is now enforced on the native decode path
    (`WebPDecoder` construction) and on `StreamingDecoder::append`'s
    buffered total — `check_file_size` had no caller outside the zencodec
    adapter, so the documented 100 MB default of `Limits::default()` was
    never applied natively. **Behaviour change:** native decodes of inputs
    above the configured `max_file_size` now return
    `DecodeError::InvalidParameter` instead of proceeding.
  - `StreamingDecoder::append` retries the header parse only once the
    buffer has doubled since the last failed attempt (and always once the
    stream is complete): `WebPDecoder::new` walks every chunk, so the old
    retry-on-every-append was O(n²) in the number of pieces. `info()` is
    still available at `HeaderReady` and always by `Complete`.
  - `WebPDemuxer::new` validates every recorded ANMF frame up front and
    rejects the file (`MuxError::InvalidFormat`) if one is malformed:
    `frames()` used to stop at the first unparseable frame while
    `num_frames()` / `ExactSizeIterator::len()` still counted it.
  - `WebPMux::push_frame` rejects `duration_ms > 16 777 215` with the new
    `MuxError::FrameDurationTooLarge { duration_ms }` (`MuxError` is
    `#[non_exhaustive]`; categorized as `Request(Invalid(Parameters))`)
    instead of truncating on write.
  - Tests in `tests/review_backlog_78.rs::decode_mux`, each watched to
    FAIL with its check removed.
- **#78 review backlog, VP8L emit-guard subset (refs #78):**
  - Two more emit-time invariants next to the #72 one (debug builds — run
    by `cargo test` and cargo-fuzz): the backward-reference stream must
    cover exactly `enc_width × enc_height` pixels, the entropy image must
    have one symbol per `subsample_size(w,h,histo_bits)` tile, and every
    histogram's green/length/cache alphabet must equal
    `literal_alphabet_size(cache_bits)`.
  - `build_meta_huffman`'s `cluster_to_final[cluster].unwrap_or(0)` is now
    an `expect`: `referenced` is derived from the same `mapping`, so a
    `None` there is exactly the #72 shape (a tile pointing at a
    remap-stranded cluster) and silently emitting group 0 would be a
    valid-but-wrong stream.
  - The bit-writer's `debug_assert!`s stay debug-only: the proposed
    release-build mask was **measured and rejected** — +3.7% wall on the
    1024² lossless-with-alpha encode (578–581 ms → 604–608 ms, 3×3
    interleaved runs on an Apple M4 Pro; flat on RGB8/L8) for a guard
    against a caller bug the asserts already catch.
- **`prefer_fallible_allocations` now reaches the encoder (#63, encoder
  half).** The zencodec `WebpEncodeJob` dropped
  `ResourceLimits::prefer_fallible_allocations` on the floor (only pixel /
  dimension caps were lowered into the encoder's `Limits`); it is now carried
  as `EncoderParams::alloc_pref` and honored by the encoder's top-level
  O(pixels) buffers — the layout-expansion copies in `encode_frame_lossless`
  / `convert_to_contiguous`, the VP8L ARGB plane
  (`encode_vp8l_with_alloc`, crate-internal; the public `encode_vp8l` is
  unchanged), the lossy `Argb8` → RGBA fix-up, and both ALPH alpha planes.
  Encoder sites default to **infallible** (input is caller-sized and the
  memory budget is already pre-flighted against `heuristics::estimate_encode`),
  so `CodecDefault` / native API behaviour is byte-for-byte unchanged
  (`dev/output_hash.rs` COMBINED `b1309ba43b9b5e43`, libwebp byte-parity
  gate green); under `Fallible` an allocation failure returns
  `EncodeError::LimitExceeded(LimitKind::Memory, ..)` instead of aborting.
  The deeper per-pixel working set (YUV planes, hash chains, backward refs,
  histograms, token buffers) stays infallible and is documented as such in
  `decoder::alloc_util`. Tests: `tests/alloc_pref_encode.rs` (three-mode
  byte identity on lossless RGB/RGBA/BGRA/GRAY and lossy RGB/RGBA/BGRA with
  real transparency — watched to FAIL when the fallible helper is stubbed to
  `Err`), `codec::tests::encode_job_lowers_alloc_preference_into_encoder_params`
  (watched to FAIL with the lowering removed), `alloc_util::alloc_filled`
  unit tests.
- **Decode-side allocation audit closed (#63, decoder half):** the last
  unrouted full-image conversion buffers — `decode_bgr`, `decode_rgb565`,
  `decode_rgba4444`, and `decode_yuv420`'s lossless/animated fallback
  planes — now go through `alloc_util` (fallible by default like the RGBA
  buffer they convert). Every remaining plain `vec!` on the decode path is
  input-bounded (VP8 partitions are size-checked against the remaining input
  before allocation) or width-bounded scratch (Huffman tables ≤ 2^15
  entries, color cache ≤ 2^11, per-MB-row context, per-row transform
  scratch, dither/loop-filter test fixtures).
- **Lossless decoder errors now carry their origin `file:line` (#60,
  remaining half).** `LosslessDecoder`'s header / transform-list /
  Huffman-code / color-cache paths and the transform entry points returned a
  bare `InternalDecodeError` that only picked up a location at the caller's
  `?` (or none at all — the `From<E> for At<E>` bridge records no frame), so
  a corrupt VP8L file reported `BitStreamError` with no hint which of ~20
  checks failed. Those cold paths now return `At<InternalDecodeError>` with
  every origin tagged (`traced()` lifts the hot-path `BitReader` /
  `read_symbol` results at their call sites); `decode_frame` returns
  `At<DecodeError>` and keeps the trace. The per-pixel loop
  (`decode_image_data` + helpers) deliberately keeps the 2-byte error and is
  tagged once at its call boundary; the per-predictor bounds validators are
  tagged at the `apply_predictor_transform` entry.
  `tests/whereat_lossless_origins.rs` asserts the FIRST frame of three
  crafted failures is in `src/decoder/lossless.rs` (watched to fail with an
  untraced origin).
- **Decode allocations that bypassed `AllocPreference` (#63, #78-B) — 8 more
  sites routed through `alloc_util`:** the RGBA↔RGB conversion buffers of
  `decode_rgb` / `decode_rgba` / the lossy fast path (native and zencodec),
  the animation canvas in `WebPDecoder::read_frame`, the zencodec
  animation frame buffer (initial + the re-allocation after an owned frame
  is taken), the streaming-decoder alpha plane, and the `decode_yuv420`
  plane buffers (new `alloc_util::alloc_with_capacity`). All are
  fallible-by-default and honour `Fallible` / `Infallible` overrides.
  `DecodeRequest::decode_yuv420` also now applies the request's `Limits`
  (it previously called the config-less free function, so dimension /
  pixel caps were dead on that path). Remaining un-audited: the encoder side
  has no fallible allocation at all (0 `try_reserve` sites) — still tracked
  in #63.
- **#78 review-backlog, pure-bug subset (7 of ~30 items; the rest still
  tracked there):**
  - **Near-lossless corrupted palette images (#78-A, V).** Once #89 plumbed
    `near_lossless`, `PaletteAndSpatial` ran residual quantization on the
    palette-INDEX plane (index ± 1 is an unrelated color). The index plane
    now always gets strength 100, as libwebp does for palette images;
    `tests/near_lossless_roundtrip.rs::near_lossless_is_exact_on_palette_images`
    decodes every palette-transform encode and demands exactness (max error
    255 with the guard removed).
  - **`reset_animation` / `AnimationDecoder::reset` composited onto a stale
    canvas (#78-B).** The rewind kept the last pass's canvas and
    previous-frame rectangle, so frame 1 of the next pass only disposed the
    LAST frame's rectangle — `decode_all()` twice returned different first
    frames. The canvas and rectangle now reset too (`tests/anim_reset.rs`).
  - **`Limits::max_frame_count(n)` rejected the n-th frame (#78-B).** The
    gate ran `>=` on the post-increment count; `max_frame_count(3)` refused
    every 3-frame animation and the default 10,000 admitted 9,999. Exactly
    `n` frames are admitted now.
  - **`WebPMux::push_frame` offset overflow (#78-C).** `x_offset + width`
    was summed in u32, so an offset near `u32::MAX` wrapped under the canvas
    and the frame was accepted; the check is done in u64.
  - **`WebPMux::assemble` on a zero canvas underflowed VP8X (#78-C)** —
    panic in debug, a 16 MP canvas in release; now `InvalidDimensions`.
  - **Demuxer: VP8L animation frames reported `has_alpha: true`
    unconditionally (#78-C)**; they now read the header's alpha_is_used bit
    like the still path, so an RGB lossless animation demuxes as opaque.
  - **`build_meta_huffman` re-clamped `histo_bits` to 8 (#78-D)**, undoing
    the caller's `MAX_HUFF_IMAGE_SIZE` choice of 9 (a 16383² palette m0
    image got 4x the intended tiles). Clamps to the VP8L range `[2, 9]`.
  - Doc drift: `Vp8lConfig::{predictor,cross_color}_bits` are clamped to
    `[2, 9]`, not 2-8; dead `frame_chunk_tag` in `assemble.rs` removed.
  Every fix above was watched to fail its new test with the fix reverted.
- **Fuzz: `encode_lossless_roundtrip` farm timeout (#79).** The harness
  budget `w*h*(1+method) <= 700_000` modeled encode cost as linear in method
  and let m6 run 100k pixels; the timeout seed (403x147 pure noise, m6/q100)
  is 1.6 s bare metal (zenwebp 0.72x of libwebp on the same pixels — inherent
  m6 cost on incompressible content, not a zenwebp pathology) and ~70 s under
  ASAN + sancov, past the farm's 25 s limit. Measured per-pixel cost is
  m0 0.11 / m3 1.25 / m4-m5 3.8 / m6 26.5 µs (~250x m0, not 7x); the budget
  now weights each method by that table (`LOSSLESS_METHOD_COST`, worst case
  ~130 ms bare metal). The m5/m6 multi-sampling predictor search this puts
  out of the fuzzer's reach is covered deterministically by
  `tests/lossless_roundtrip.rs::m5_m6_sampling_search_roundtrips_exactly`;
  the seed replays in `tests/fuzz_regression.rs` with a rejected-before-work
  gate (watched to fail against the old budget).
- **VP8L palette color-cache ceiling differed between 32- and 64-bit
  builds (#77).** Auto-detect computed libwebp's `BitsLog2Floor(palette) + 1`
  as `31 - leading_zeros()` on a `usize`; on 64-bit that saturated to 0 and
  pinned the search ceiling at 1 bit, so a palette image encoded to
  different bytes on i686 vs x86_64. Measured before unifying (90 real
  png-8 corpus images × m0/m3/m4/m5/m6, `benchmarks/palette_cache_ceiling_2026-08-27.md`):
  the libwebp ceiling is +1.06 % bytes (191 cells worse / 36 better), and
  ceilings 0 / 2 / 3 are +1.57 % / +0.02 % / +0.51 %, so the 64-bit
  behaviour (1) is now the explicit, pinned tuned default
  (`PALETTE_CACHE_BITS_CEILING`, test `palette_cache_bits_ceiling_is_pinned`)
  — zero byte change on 64-bit, i686 output now matches.

### Fixed (2026-08-26 ultracode sweep, #89)
- **`LosslessConfig::with_near_lossless` was a complete no-op.** The public
  config carried the value, but when it was lowered to the VP8L config
  (`encoder/api.rs`) `..Vp8lConfig::default()` silently reset it to 100, so
  every near-lossless quality from 80 down to 0 produced bytes identical to
  exact lossless — for months, at every method. Found by the new
  decode-and-bound test on its first run (the only prior coverage was the
  byte-identity SIMD tier grid, which cannot see a deterministic no-op). Now
  plumbed through `EncoderParams::near_lossless`; measured per-channel error
  is exactly `max_quantization/2` (1, 2, 4, 8, 16 at nl 80/60/40/20/0) and
  files shrink accordingly (noise m6: 27.7 KB → 12.4 KB at nl 0).
- Removed the dead `encoder::cost::record_coeffs()` (and its re-export): its
  stats traversal stopped recording node-0 events after the first zero
  coefficient, diverging from the live emitter (`record_coeff_tokens`) and
  from libwebp's `VP8RecordCoeffs`, with a comment asserting the wrong
  invariant. Nothing called it; deleting beats inviting a miscalibrated
  stats pass.
- ARM builds: the five x86-only loop-filter helper macros are now
  `cfg(target_arch = "x86_64")`-gated (they tripped `unused_macros` under
  `-D warnings` on aarch64).

### Added (2026-08-26)
- `tests/near_lossless_roundtrip.rs`: decodes near-lossless output at nl
  80/60/40/20/0 × m0/m3/m6 × 3 fixtures with the crate decoder and asserts
  per-channel error ≤ `max_quantization`, plus liveness (m≥1 must alter
  noise) and an nl=100 exactness control.
- `docs/public-api/*` snapshots regenerated (stale since 2026-07-13; format
  bump of zenutils-apidoc + the i32→i16 test-helper signatures).

### Fixed (2026-08-21 review pass)
- **VP8L max-dimension (16384) images no longer wrap to 0 pixels.** Both the
  demuxer and decoder parsed VP8L dimensions as `(1 + header) & 0x3FFF`
  instead of `(header & 0x3FFF) + 1`; a legal 16384-px dimension masked to 0,
  and the decoder then rejected the valid file with `BitStreamError`. Gate:
  `tests/vp8l_max_dimensions.rs`.
- **`DecodeConfig::limits(...)` dimension/pixel/frame caps are now enforced.**
  They were applied via `set_limits` *after* `read_data` had already run the
  container gates against the defaults, so a caller tightening the caps was
  silently ignored on every entry point. Gate:
  `tests/decode_limits_enforced.rs`.
- **Out-of-range encoder quality clamps instead of panicking.**
  `LossyConfig::with_preset` / the `EncoderConfig` enum `with_quality` +
  the config→params `roundf(q) as u8` boundary let `quality > 100` reach a
  `panic!` (and `> 255` wrap to a low quality). Gate:
  `tests/encode_quality_no_panic.rs`.
- **Mux/demux untrusted-input hardening:** a 38-byte VP8X+ANIM file panicked
  `WebPDemuxer::new` out of bounds (fixed + fuzz seed); ANMF sub-chunk
  bitstreams were clamped to the whole file instead of the frame's own
  payload end (O(N·filesize) amplification through `WebPMux`); and
  `SliceReader::take_slice`/`peek_slice`/`read_exact` + `StreamingDecoder`
  size arithmetic wrapped on 32-bit for file-declared sizes.
- **VP8L #72 emit-time invariant** (`debug_assert`, runs in test + fuzz
  builds): trees written must equal the entropy image's max symbol + 1, the
  exact invariant #72 violated. Catches the class at emit time — including
  content the roundtrip gate cannot (non-stranding inputs).

### Added (2026-08-21 review pass)
- **`StreamingDecoder` test suite** (`tests/streaming_decoder.rs`) — the API
  had zero executed tests.
- **Encode/mux fuzz targets:** `demux_container` (container + metadata entry
  points the `WebPDecoder` targets never reach).

### Changed (2026-08-21 review pass)
- **Removed ~1900 lines of dead v1 decoder diagnostics** (`decoder::vp8`
  BlockDiagnostic/DiagnosticFrame/TreeNode + the dead tree-reading fns,
  `vp8v2/animation.rs`, the disabled `i4_diagnostic_harness`).
- **`EncoderConfig` enum builder setters now clamp** to the same ranges as
  the concrete `LossyConfig`/`LosslessConfig` setters (closes a `validate()`
  contract hole); `LossyConfig` `Debug` now prints all fields.

### Removed (BREAKING)
- **Removed the feature-gated v0.1 zenwebp picker** (1adbec3): the `picker`
  cargo feature and the `pub mod encoder::picker` surface
  (`PickError`/`TuningPick`/`pick_tuning`/`pick_tuning_from_features`/
  `encoder::picker::spec::{CellSpec, PickerConstraints, CELLS, FEAT_COLS,
  N_CELLS, N_FEAT_COLS, N_OUTPUTS, SCHEMA_HASH, SCHEMA_VERSION_TAG,
  cell_to_method_segments, ...}`). This was an off-by-default research spike —
  a zenpredict-baked MLP (ZNPR v2, `zenwebp_picker_v0.1.bin`) trained pre-A on
  the 2026-04-30 sweep that overrode the `Preset::Auto` (sns, filter,
  sharpness, segments) tuple. The A-era picker re-train refused zenwebp at the
  feature ceiling, so there is no A replacement; production encodes already
  fell back to the heuristic bucket table (`analysis::content_type_to_tuning`)
  on any picker error, and default builds never enabled the feature. Also
  dropped the now-unused `zenpredict` optional dependency and the 3 picker
  research dev examples (`zenwebp_picker_sweep`/`picker_ab_eval`/
  `picker_v0_3_holdout_ab`) plus their baked models. `analyzer`/`__expert` are
  unaffected. `docs/public-api/` snapshots regenerated to drop the removed
  symbols.

### Changed (BREAKING)
- **zencodec trait impls now return `At<zencodec::CodecError>` (the envelope,
  Pattern B) instead of the native `At<EncodeError>` / `At<DecodeError>`** (#69).
  Every `zencodec::{encode,decode}` trait `type Error` on the WebP adapters
  (`WebpEncoderConfig`/`WebpEncodeJob`/`WebpEncoder`/`WebpAnimationFrameEncoder`,
  `WebpDecoderConfig`/`WebpDecodeJob`/`WebpDecoder`/`WebpStreamingDecoder`/
  `WebpAnimationFrameDecoder`) plus the inherent `WebpDecoderConfig::probe_header`
  / `decode` convenience methods now surface `At<zencodec::CodecError>`. This lets
  a generic consumer recover the `ErrorCategory` **and** the codec name
  (`Some("zenwebp")`) **through `Dyn*` dispatch** — once a result is erased to a
  `BoxedError` the native error is no longer downcastable, so Pattern A lost both.
  The five native error types (`DecodeError`, `EncodeError`, `MuxError`,
  `ValidationError`, `ProbeError`) keep their `CategorizedError` impls and remain
  the envelope's *detail* + category source (reachable via
  `CodecErrorExt`/`find_cause::<DecodeError>()`); the native `EncodeRequest` /
  `DecodeRequest` / `oneshot` APIs are unchanged. Corrects a prior Pattern A
  surfacing (the envelope was always the intent).
- `mux::AnimationDecoder`'s fallible methods (`new`, `next_frame`, `decode_next`,
  `decode_all`, `reset`, `set_background_color`, `icc_profile`, `exif_metadata`,
  `xmp_metadata`) and its `Iterator::Item` now carry `whereat::At<DecodeError>`
  instead of bare `DecodeError`, so animation-decode errors keep their `file:line`
  source location (the one-shot decode path already returned `At<DecodeError>` —
  this brings the animation API in line). The trace was previously stripped via
  `From<At<DecodeError>> for DecodeError`. Get the inner error with `e.error()` /
  `e.decompose().0`.
- `WebPDecoder::build` now returns `Result<Self, whereat::At<DecodeError>>`
  (previously `Result<Self, DecodeError>`), so two-phase-decode header-parse
  errors keep their `file:line` trace — matching `WebPDecoder::new`, which
  already returned `At<DecodeError>`. `build` no longer silently strips the trace
  through the removed `From<At<DecodeError>> for DecodeError` dropper. Get the
  inner error with `e.error()` / `e.decompose().0`.
- **`WebpEncoderConfig::with_sharp_yuv` is gated behind the `__expert` cargo
  feature** (59842d9, 2026-05-02 — part of the `expert`→`__expert` rename
  bundled into the never-published 0.4.5 manifest bump, `dbc43c4`). It was
  unconditionally public in the last actually-published release (0.4.4).
  Confirmed via `cargo semver-checks check-release` against a locally-built
  0.4.4 rustdoc-JSON baseline (`inherent_method_missing`: `with_sharp_yuv` no
  longer reachable under the crate's default+all-additive-feature set — the
  one real failure out of 196 checks). Enable `--features __expert` to keep
  calling it directly, or use `LossyConfig`/`InternalParams`.
- **`EncodeError::LimitExceeded` now carries the real `zencodec::LimitKind`**:
  `LimitExceeded(String)` → `LimitExceeded(zencodec::LimitKind, String)`. Its
  `CategorizedError::category()` reports the actual kind exceeded
  (`Width`/`Height`/`Pixels` from `check_dimensions`, `Memory` from
  `check_memory`, `OutputSize` from `check_output_size`) instead of the
  hardcoded `Memory` stand-in it returned before — the decode side
  (`ImageTooLarge`→`Pixels`, `MemoryLimitExceeded`→`Memory`) already had this
  precision; the encode side now matches. The four construction sites
  (`src/codec.rs`) already held the typed `zencodec::LimitExceeded` cause, so
  the rewire reads `e.kind()` at each call site. Resolves the item that was
  queued in `QUEUED BREAKING CHANGES` since the PR #103 taxonomy adoption.

### Fixed
- **io::Seek `End`/`Current` arms no longer narrow offsets before checked
  math** — completing PR #74's u64-before-narrow sweep one function below
  the fix: on a 32-bit target `seek(Current(2^32))` succeeded at the SAME
  position (a no-progress loop for callers advancing by file-declared
  sizes) and `seek(End(2^32))` succeeded at the end instead of erroring.
  Gated by `io_seek_end_current_do_not_truncate` (executes on 32-bit in the
  i686 CI job).
- **The m6 alpha operating point is now a named, unit-pinned decision**
  (`alpha::alpha_vp8l_quality`): both of PR #75's end-to-end tests stay
  green with the q100 escalation reverted (alpha is bit-exact either way),
  so the 40x cliff was one `&& parity` revert from silently returning.
  `alpha_vp8l_operating_point_pinned` is the gate.
- **CI restored to green** (red since 2026-08-01): cargo fmt drift across 6
  files + 3 `clippy::doc_lazy_continuation` errors from a doc block split
  around `#[inline]` in `cost/distortion.rs`.
- **The fuzz workflow's regression step no longer hides harness failures**
  behind `|| echo` — a failing `tests/fuzz_regression.rs` looked green.

- **32-bit (wasm32) container parsing could spin forever at 100% CPU on a
  malformed WebP.** Two independent `u64 → usize` narrowings, both required
  to reproduce: `SliceReader::seek_from_start` cast the seek target to
  `usize` *before* the range check, so on a 32-bit target
  `seek_from_start(30 + 2^32)` truncated to `30`, passed `30 > len`, and
  silently rewound the cursor instead of erroring; and
  `WebPDemuxer::parse_extended`'s chunk walk computed
  `chunk_start + 8 + rounded` in `usize`, which wraps back onto
  `chunk_start` for a chunk declaring `size == 0xFFFF_FFF8`. Together the
  walk re-read the same chunk header forever. A 70-byte VP8X file was
  enough; `mux::WebPDemuxer::new` and `metadata::{icc_profile,exif,xmp}`
  hung, and via `parse_extended` so would `WebPMux::from_data`,
  `decode_lossy_internal`, `DecoderContext::decode_animation`, and the
  zencodec `VP8X` branch. **64-bit targets were never affected** — no
  narrowing, so the seek correctly errored. Present since `f5fef9b`
  (2026-02-03) and invisible because CI never executed a 32-bit target.
  Both narrowings are fixed at the source (range-check in `u64`, advance
  via `next_chunk_pos() -> u64`), along with the same class in the
  previously-unreachable `SliceReader::set_position` and its `std::io::Seek`
  impl. Gated by pure-arithmetic unit tests that fail cleanly (rather than
  time the job out) on any 32-bit target, plus the
  `crash-…-wasm32-chunkwalk-spin` fuzz seed and new demuxer/metadata
  coverage in `tests/fuzz_regression.rs`.

- **Lossy RGBA at m6 was ~40x slower than m4 — the tuned default no longer
  escalates the alpha plane's VP8L to quality 100.** Since `b97a29b` (tuned
  default adopts the libwebp alpha pipeline) every lossy-alpha encode at
  `method = 6` with the default `alpha_quality = 100` hit libwebp's
  `EncodeLossless` escape branch (`use_quality_100 && effort == 6` →
  VP8L quality 100), running the q100/m6 cruncher (predictor transform-bits
  sweep, dual refs, TraceBackwards) once per filter trial. Found as the
  debug-wedge "75x alpha slowdown" on a wasm32 CDN edge deployment; the
  operating point is libwebp-faithful (native libwebp pays 223ms on the same
  150x150 RGBA q80 m6 input) but wrong for the tuned default. Measured
  (native, 150x150 logo-alpha, q80 m6): 558ms → 13.7ms; 570x570:
  1890ms → 45ms; ALPH grows ~25% (a few % of total file). The tuned default
  now always codes alpha at `quality = 8·effort`; `StrictLibwebpParity`
  keeps the escalation (byte parity unchanged, suite green). Guarded by
  `tests/lossy_alpha_effort.rs` (alpha stays bit-exact at
  `alpha_quality = 100`).

### Added
- **Encode-side fuzz targets with an exact roundtrip oracle**
  (`encode_lossless_roundtrip`, `encode_lossy_roundtrip`): fuzz bytes drive
  a structured content generator over the method×quality grid; decoded
  pixels must equal the source exactly (lossless / alpha plane). This is
  the guard for the "encoder emits a valid-but-wrong stream" class (#72)
  that decode-only fuzzing structurally cannot see. Logic is shared
  verbatim with `tests/fuzz_regression.rs` via include! so regression
  seeds replay identically on stable; both targets joined the nightly
  fuzz matrix.
- **`docs/BUG_RETROSPECTIVE_2026-08.md`** — full PR/issue bug inventory,
  the seven recurring bug classes, the practice that allowed each, and the
  binding review policy (negative-control regression tests, differential
  tests landing with ports, executed-tier coverage, u64-before-narrow,
  named operating points). CLAUDE.md carries the short form.
- **`LossyConfig::with_alpha_effort(0..=6)`** — decouples the alpha plane's
  effort from `method` (default `None` = follow `method`). The alpha plane
  is coded with VP8L at `quality = 8·effort`; lowering it trades ALPH bytes
  for encode time without touching the VP8 image plane. Threaded through
  `EncoderParams` into both the still and animation (mux) alpha paths.

### Changed
- **zencodec encode memory pre-flight now gates on the calibrated peak
  estimate (12a2fd6e).** With `ResourceLimits::max_memory_bytes` set, the
  encode pre-flight compares the budget against
  `heuristics::estimate_encode(..)`'s `peak_memory_bytes` (the
  VmHWM-calibrated safe-upper-bound working set from the 2026-06-23 sweep:
  lossy 8.5 MB + 3.4 B/px, lossless 18 MB + 24 B/px) plus the held input
  buffer — the same convention `estimate_encode_resources` reports — instead
  of just the `w*h*bpp` input buffer (1024×1024 RGB8 lossy: 3 MiB claimed vs
  ~15 MiB modeled peak). Encodes near a tight budget that previously slipped
  through now fail up front with `Resource(Limits(Memory))`; raise
  `max_memory_bytes` if the honest estimate rejects a budget you know is
  sufficient. Also removes the dead `max_memory` forwarding in
  `build_inner_config`: `crate::Limits` is the decoder's allocation-budget
  type and the native encode path never reads its `max_memory`, so the
  adapter was storing a limit nothing checked — the `do_encode` pre-flight
  is now the single encode-side memory enforcement point (dimension/pixel
  caps stay forwarded; the native encode genuinely validates those). Encode
  is single-threaded, so there is no thread-memory axis to cap.
- **VP8 profile bit matches libwebp** (#38): frame-tag version is now 2
  when the loop filter is disabled (was always 0), matching
  `webp_enc.c`'s profile deduction. Decode-identical.
- **Segment quantizer/filter values written as absolute** (#38): the
  segment header now uses `segment_feature_mode=1` with absolute
  per-segment values like libwebp ("we always use absolute values"),
  instead of deltas. Decode-identical; ~2 bytes/file larger, and the
  header field values now compare equal against libwebp's.
- **`zencodec` is now a required, always-on dependency — the codec-trait
  integration is no longer behind the optional `zencodec` cargo feature**
  (#69). `zencodec` is `#![no_std] + alloc`, so the `EncoderConfig` /
  `DecoderConfig` adapters, the `StreamingDecode` / animation-frame jobs, the
  color-emit (ICC-synthesis) path, and the `CategorizedError` impls on
  `DecodeError` / `EncodeError` / `mux::MuxError` / `ValidationError` /
  `detect::ProbeError` now build unconditionally. Removed the `zencodec` cargo
  feature; `self_cell` and `zenpixels-convert` (kept `default-features = false`)
  became unconditional dependencies. `cms` now enables
  `zenpixels-convert/icc-db` directly (was the weak `zenpixels-convert?/icc-db`
  passthrough). no_std and wasm32 builds are unaffected — the integration is
  no_std-clean; the only `std`-genuine arm (`DecodeError::IoError`) stays gated
  on `feature = "std"`. Also dropped the now-redundant `zencodec` dev-dependency
  (the EXIF-parity unit test reaches it through the regular dep).
- **deps: migrate to published `zencodec 0.1.24` estimate API; drop the temporary
  git-rev patch.** Removed the `[patch.crates-io]` zencodec git-rev pin (0f71295)
  now that `zencodec 0.1.24` is on crates.io. Updated the
  `estimate_encode_resources` mapping for the refined `ResourceEstimate`:
  `new(peak, wall_ms: u64)` (was `f32`), `with_peak_max(max)` (the `min` arg is
  gone), and dropped the removed `with_output_bytes`.
- Decoder `Limits::default()` raises `max_total_pixels` from 100 MP to 120 MP so
  common ~108 MP camera photos decode under the default policy.
- **docs: README overhaul + split crates.io README.** Refreshed the README
  (focused Quick start, current decode/encode/limits/cancellation API, libwebp
  feature comparison + performance tables wrapped behind `crates.io:skip`),
  re-rendered the crosslink footer, and split a badge-free `README.crates.md`
  for crates.io (`readme = "README.crates.md"`; the full badge row stays on the
  GitHub `README.md`). Added `benchmarks/README.md` documenting the
  fair-benchmark methodology and exact repro. No code or public-API change.

### Changed

- **Tuned default: mid-row level-cost refresh at m3/m4 — closes the
  document-scans pocket** (#38 RD round 3): libwebp rebuilds its
  level-cost tables alongside the mid-pass probability refresh; the
  tuned default now does the same at the non-trellis RD tiers. Measured
  −0.17%/−0.15% matched-zsim on the 15-image corpus and 1.024 → 1.002
  vs libwebp on scanned documents at m4 (whose stationary token
  statistics are exactly where image-adapted cost tables pay — found
  via the per-MB decision probe after mode counts proved identical).
  m5/m6 keep pass-start tables: the refresh also feeds the trellis DP
  and measured a broad loss there (+0.44%, 10/15 images; their output
  verified bit-identical under the gate). Anchor after rounds 1-3:
  m0 0.908 / m2 1.005 / m4 0.992 / m6 0.984 vs libwebp at matched
  zensim. `benchmarks/rd_round3_2026-07-16.md`.

- **Tuned default: libwebp-exact chroma conversion at m1+** (#38 RD
  round 3, `d32e99d6`): the gamma-corrected byte-rounded chroma measured
  as a matched-quality loss on real content at every method (m2 −0.30%,
  m4 −0.24% bytes at equal zensim; 15-image corpus). The tuned default
  now uses libwebp's exact YUV_FIX+2 chroma at method ≥ 1; m0 keeps the
  byte-rounded path (neutral there, and it holds the synthetic-gradient
  low-q floor). m0 output is bit-unchanged. With this, the tuned default
  sits at m0 0.908 / m2 1.005 / m4 0.993 / m6 0.984 vs libwebp at
  matched zensim. Also measured and rejected: truncate-exact segment
  quant (null) and an m2 UV-RD pick (null at +25% time). Analysis:
  `benchmarks/rd_pareto_review_2026-07-16.md` +
  `benchmarks/rd_round3_2026-07-16.md`.

- **Encoder speed session 2: m4 instruction AND wall parity with libwebp,
  m2 beats it — zero byte changes** (#38 speed, 2026-07-16, chunks
  `bd407b11`/`ff5c90f6`/`82606477`/`c1f33ce2`/`db06ba7b`): the i16
  coefficient port is complete — DCT block carriers, the fused
  quantize+dequantize family on every SIMD tier (input packs + output
  sign-extend unpacks deleted), i16 IDCT/ftransform/add-residue encoder
  variants, and `trellis_quantize_block` i16 in/out, all matching
  libwebp's `int16_t` pipeline; the analysis TM/DC predictions lost
  hundreds of per-pixel bounds checks (fixed-window pattern); the I16 RD
  winner's reconstruction + levels now carry into the final pass at
  m3/m4 (completing the I4/UV/I16 winner-carry set); the segment
  quantization matrices are plain fields (11 hot-loop Option unwraps
  gone); and ~700 lines of unused legacy record paths were deleted.
  Result (512² q75 vs libwebp): m4 instructions 183.5M → **171.2M vs
  libwebp's 170.7M = 1.003x**, wall **1.015x diagnostic / ~1.16x
  default** (was 1.25x); m2 default **0.97x — faster than libwebp**;
  m6 392→374M (the residue is trellis-DP codegen density, measured and
  documented). Byte gate `958f376a6c8b118f` unchanged across every
  slice; suites green on x86-64 + i686 + wasm32.
  `benchmarks/speed_parity_2026-07-16.md` has the full breakdown.

- **Encoder speed: m2 at/above libwebp, m4 −14% instructions — zero
  byte changes** (#38 speed, 2026-07-16, six chunks `0dc9f7c3` through
  `dc84d0a9`): the final coding pass now uses the fused SIMD primitives
  (was per-coefficient scalar); reconstruction levels feed the token
  recorder directly (the raw DCT input was being re-quantized a second
  time); bordered prediction workspaces are shared across mode loops;
  the residual-cost walkers run one arcane region per MB instead of one
  dispatch per block; the trellis DP lost its Option-branches and
  per-position table indexing; and the I4 + UV RD winners' full
  reconstructions and levels carry into the final pass instead of being
  recomputed (I4: non-trellis SIMD paths; UV: diffusion-contract-gated,
  the final pass replays only the error store). Wall ratios vs libwebp
  (512² q75): m0 2.41→~1.9x, m2 1.24→**1.00x** (diagnostic **0.88x —
  faster than libwebp**), m4 1.47→**~1.26x** (instructions 1.075x),
  m6 1.57→~1.55x. Every slice verified byte-identical over the
  `dev/output_hash.rs` grid (both cost models, alpha, sharp, lossless)
  plus full test suites on x86-64 AND i686 (the 32-bit lane caught two
  real breaks in arch-gated arms). Analysis + next levers (i16
  coefficient migration for m6's trellis and the I1 footprint; I16
  winner carry): `benchmarks/speed_parity_2026-07-16.md`.

- **Lossy `exact` is now implemented: transparent areas are cleaned up by
  default** (#38, 2026-07-16): the long-documented `EncoderConfig::exact`
  flag (default `false`, matching libwebp) previously did nothing on the
  lossy path — RGB under fully-transparent pixels was encoded verbatim.
  The port of libwebp's `WebPCleanupTransparentArea` (YUV flavor) now
  runs after conversion for RGBA/BGRA/La8 input: mixed-alpha 8×8 blocks
  get their invisible lumas averaged from the visible ones, fully
  transparent blocks flatten to the run's first pixel — the checker-alpha
  probe's VP8 layer shrank 1554 → 1058 B with identical visible pixels.
  `exact(true)` preserves RGB under alpha=0 exactly as before.
- **VP8L Huffman ties now break exactly like libwebp** (#38, 2026-07-16):
  the length-limited Huffman builder is now an exact port of libwebp's
  `GenerateOptimalTree` sorted-array merge; the previous BinaryHeap left
  the order of equal-count internal nodes to heap sift order. Same-cost
  trees (identical length multisets), so sizes move only via tree-storage
  RLE by ±bytes; A/B corpus lossless ratio vs libwebp: 1.0011× (m4) /
  0.9999× (m6). Also: `red_and_blue_always_zero` (computed since the
  entropy-analysis port but never consumed) now skips the cross-color
  transform exactly like libwebp — images whose R/B channels are
  constant-zero for the chosen mode (alpha planes, pure-gray content in
  subtract-green modes) no longer spend a transform image on it.

- **`.sharp_yuv(true)` now runs the libwebp SharpYUV port** (#38,
  2026-07-16): measured +1.0..+1.8 zensim over standard conversion on the
  15-image A/B corpus (zenyuv's Newton converter: +0.18..+0.32) at the
  technique-inherent +2-5% bytes; the scalar port also benches 1.5× faster
  than libwebp's SSE2 build (44 vs 28 Mpix/s). Opt-in path only — default
  encodes (sharp off) are byte-unchanged, and `sharp_yuv_config(custom)`
  still selects zenyuv's converter. Below 4 px either dimension, sharp
  falls back to standard conversion (libwebp's
  `kMinDimensionIterativeConversion`). Analysis + data:
  `benchmarks/sharpyuv_port_2026-07-16.md`.

### Added

- **Alpha (RGBA) byte-parity axis complete: 192/192** (#38, 2026-07-16):
  whole lossy+alpha files under `StrictLibwebpParity` are byte-identical
  to libwebp across the sweep's alpha grid (opaque/gradient/checker ×
  64×64/33×17 × q5-90 × m0-6 × aq100/90) — the byteparity sweep is now
  100% on EVERY axis (base 4004/4004 + six permutation axes). Landed
  across this and the entries above: the Huffman tie-break port, the
  `red_and_blue_always_zero` cross-color skip, transparent-area cleanup
  (+ post-cleanup MB re-pad), alpha-WEIGHTED chroma averaging for
  mixed-alpha 2×2 blocks (`WebPAccumulateRGBA`, parity precision), and
  libwebp's hash-chain iteration accounting (heuristics consume
  iterations, pre-decrement walk, no stall budget) behind
  `Vp8lConfig::parity` — the tuned lossless keeps zenwebp's stall-budget
  variant (measured better at m0 on smooth gradients). New CI anchor
  `transparent_rgba_matches_libwebp`; diagnostics: `img=`-tagged TREE
  dumps, `ZBIT/LBIT STREAM` markers, `REFDBG` backward-ref dumps,
  `ALPHADUMP`, `corpus_test` lossless mode.

- **SharpYUV port — `sharp_yuv` byte-exact under `StrictLibwebpParity`**
  (#38, 2026-07-16): `src/encoder/sharpyuv.rs` is an exact Rust port of
  libwebp's SharpYUV converter (`sharpyuv/*.c`, 8-bit path): 10-bit
  fixed-point W/(R−W,G−W,B−W) iteration with linear-light targets (baked
  16-bit sRGB↔linear tables dumped from libwebp, immune to libm `pow`
  drift), the decoder-matched 9-3-3-1 upsampling filter, ≤4 gradient
  passes with the padded-dims `3·w·h` exit threshold, and the
  `kSharpYuvMatrixWebp` 16.16 final conversion. Verified byte-identical to
  `SharpYuvConvert` on 17 shapes (1×1…1023×7) and to the full
  webpx-flow encoder planes on real images; the byteparity sweep's
  sharp_yuv axis went 0/96 → **96/96 byte-identical** with the base grid
  unchanged at 4004/4004. Parity encodes route RGB/BGR input through the
  port when `sharp_yuv` is on (falling back to standard conversion below
  libwebp's 4-pixel `kMinDimensionIterativeConversion`, like libwebp);
  the tuned default keeps zenyuv's sharp converter. New anchor test
  `sharp_yuv_matches_libwebp`; diagnostics: `dev/sharpyuv_selftest.rs`,
  `__expert::sharpyuv_convert_rgb`, `bitexact_diff` arg 9, `ZYUVDUMP`
  plane dump (mode_debug).

- **Alpha-plane pipeline + full-VP8L payloads; tuned ALPH 2-3.5× smaller**
  (#38, 2026-07-16): `src/encoder/alpha.rs` ports libwebp's whole
  `EncodeAlpha` pipeline (QuantizeLevels k-means, h/v/gradient filters,
  `WebPEstimateBestFilter`, `GetFilterMap` trial loop, raw fallback, header
  byte). Root of the old 6-10× payload gap: zen's ALPH payloads used a
  literal-only VP8L fallback — never the full pipeline. New
  `Vp8lConfig::omit_headers` provides the ALPH stream framing (libwebp
  writes signature/dimensions/version only in `VP8LEncodeImage`); parity
  AND the tuned default now route alpha through the full VP8L coder
  (palette/predictors/LZ77/meta-huffman). Tuned ALPH payloads shrink
  2-3.5× (54→26, 109→32 B probes) with bit-identical decoded pixels
  (tuned keeps its level-quantizer mapping). Parity payloads land within
  0-3 bytes of libwebp with all pipeline decisions matching (`VP8LDBG`/
  `ZVP8LDBG` dumps agree on palette/histo-bits/entropy-mode/sorting);
  remaining bit-level divergence in the entropy-coded region is the next
  chunk. `dev/alphadiff.rs` (new) isolates the divergence layer.
- **Sharp-YUV dig: libwebp's SharpYUV substantially outperforms zenyuv's
  sharp** (2026-07-16): measured on the 15-image corpus
  (`dev/sharpyuv_compare.rs`, new), libwebp's SharpYUV delivers +0.95 to
  +1.78 zsim over standard conversion where zenyuv's sharp delivers only
  +0.23 to +0.32 — a genuine ~+0.6-1.0 zsim algorithmic advantage at
  mid-high quality even after discounting its 2-5% byte spend. zenyuv's
  redesign claim ("2 Newton iterations beat 4 gradient iterations") does
  not hold up end-to-end. Queued: exact SharpYUV port inside zenwebp
  (closes the sharp_yuv parity axis AND becomes a quality-mode candidate).
  Full analysis: `benchmarks/sharpyuv_dig_2026-07-16.md` + TSV.
- **`StrictLibwebpParity` validated across every shared setting axis; six
  more roots closed** (#38, 2026-07-16): `dev/byteparity_sweep.rs` gained a
  phase-2 permutation sweep (filter_sharpness 1-7, segments 3 + sns/filter
  extremes incl. sns>0/segs1, quality edges q0/q1/q99/q100, pinned
  partition_limit, sharp_yuv, RGBA alpha) — all knob axes now 100%:
  sharpness 1960/1960, extremes 1120/1120, q-edges 1456/1456,
  partition_limit 252/252. Roots: libwebp's `SetupFilterStrength`
  read-before-assign (strength derived with the PREVIOUS call's sharpness);
  UV-DC quant index unclipped at 117 in the single-segment init (**both
  models** — a real encoder/decoder mismatch at q0); error diffusion active
  above libwebp's q≤98 gate; `StoreMaxDelta` gating on raw instead of
  flat-latch-doubled D; a zenwebp-only pl²-scaled I4 seed plus plim100 path
  reroutes leaking into parity; missing uv_alpha-derived UV quant deltas on
  the single-segment path. **Opaque RGBA now encodes as a bare `VP8 ` file**
  (**both models**, like libwebp's `WebPPictureHasTransparency`) — drops a
  wasted VP8X+ALPH wrapper (~80 B on a 64×64). Follow-on documented:
  non-opaque alpha (needs libwebp's alpha-plane coder port; 128 sweep cells)
  and sharp_yuv (zenyuv's own algorithm, out of parity scope by design). CI
  gate extended with permutation + opaque-RGBA anchors; trace tools gained
  sharpness/partition_limit args and new dump hooks. Scope:
  `benchmarks/byteparity_scope_2026-07-14.md`.
- **Tuned default adopts the trellis-derived skip at m5/m6** (#38 follow-up,
  2026-07-16): the tuned trellis path decided the per-MB skip with a separate
  simple-quant test while emission recorded trellis levels — on borderline
  MBs the encoder reconstructed (and predicted from) a coefficient the
  decoder never received. The skip now derives from the recorded levels,
  matching the parity arm. Measured on the 15-image A/B corpus
  (`dev/tuned_ab_sweep.rs`, new): m5 +0.011% size / **+0.104 zsim**, m6
  +0.015% / **+0.097**, m4 control exactly 0; gain largest at low q (+0.156
  at q25). `check_all_coeffs_zero` removed. Provenance:
  `benchmarks/tuned_candidates_2026-07-16.md` + companion TSV.
- **`StrictLibwebpParity` byte-exact across the FULL 4004-cell grid —
  100%** (#38, 2026-07-16): 99.75% → **4004/4004**. The last 10 cells (all
  real photos, q80+) were one root: exact I4 RD-score ties broken toward
  different modes. zenwebp's `B_*` mode constants use the VP8 spec order
  (`LD=4, RD=5, VR=6`) while libwebp's internal enum permutes them
  (`RD=4, VR=5, LD=6`), and libwebp keeps the first minimum iterating ITS
  order — so an exact LD-vs-VR tie (382297 q80 m3 mb(26,16) blk3: both score
  145452) picked different winners and cascaded 264 MBs. Parity now iterates
  `LIBWEBP_I4_ORDER` (libwebp's visit order in zen indices) in all three I4
  evaluator paths. The CI gate gains regression anchors for the four
  2026-07-16 roots (skip-proba, trellis-skip, libm-pow, tie-break order:
  two SNS configs × q5/q20/q80 × m0-m6 + the 33x17 pow-boundary cell). The
  proven claim is byte-exactness across the committed grid — 13 images
  (CID22 photos + tiny/odd synthetics) × q5-95 × 4 (sns,flt,segs) configs ×
  m0-m6; unswept axes (sharpness≠0, partitions>1, alpha, target_size) need
  sweep extension before claim extension. Tuned default byte-unchanged
  throughout. Scope: `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exactness at 99.75% of the grid; all
  synthetics closed** (#38, 2026-07-16): 99.6% → **99.75% (3994/4004)**, +5.
  The synth_33x17 q90 sns50/segs4 cluster (m2-m6) was one root:
  `compute_segment_quant` evaluated libwebp's
  `pow(QualityToCompression(Q), expn)` with the fast polynomial `pow`/`cbrt`
  approximations, and the ~1e-10 error flipped the truncated
  `(int)(127*(1-c))` quant index at an integer boundary (seg1 12 vs
  libwebp's 11, skewing seg_lf and downstream mode decisions). Parity now
  uses `compute_segment_quant_libm`/`quality_to_compression_libm` — the
  exact libm chain, including the base `pow(linear_c, 1./3.)` (libwebp never
  calls cbrt); the segs1-only `quality_to_quant_index_trunc` routes through
  it too. Tuned default keeps the fast path, bytes unchanged.
  `mbpixdiff`/`bitexact_diff` accept `synth:WxH:SEED` image specs
  reproducing the sweep's synthetic cells. Remaining 10 cells: real photos
  q80+ in 5 clusters. Scope: `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exactness at 99.6% of the grid; m5/m6 trellis
  residue closed** (#38, 2026-07-16): 97.9% → **99.6% (3989/4004)**, +67
  cells (m5 39→4, m6 35→3). zen decided the per-MB skip with
  `check_all_coeffs_zero` — a SIMPLE re-quantization of the raw DCT — but at
  m5/m6 libwebp skips on `rd->nz == 0`, the nz of the FINAL trellis
  quantization; the trellis keeps borderline coefficients the simple bias
  drops (neutral-bias level0 + sharpen + RD), so zen skipped MBs libwebp
  coded. The parity trellis path now records the actual levels and derives
  the skip from them, and fires `StoreMaxDelta` before the skip test
  (libwebp stores it at the end of `PickBestIntra16`). Remaining 15 cells
  are all q80+. Also adds diffable diagnosis hooks (`REFRESHDBG2`,
  `LEVFINAL`, `TRELDBG`; `mode_debug`-gated) format-matched to the
  instrumented libwebp tree. Tuned default byte-unchanged (its simple-quant
  skip test is retained; switching is a measured-adoption candidate — it
  fixes an encoder-side reference mismatch where a skipped MB's encoder
  reconstruction keeps a coefficient the decoder never sees). Scope:
  `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exactness at 97.9% of the grid; m0-m2 closed**
  (#38, 2026-07-15): the committed byteparity grid (13 images × q5-95 × 4
  configs × m0-6 = 4004 cells) went 89.4% → 94.1% (Cat5/Cat6 stat-node,
  `9b16d63`) → 95.6% (StoreMaxDelta from the I16 candidate, `2959218`) →
  **97.9% (3922/4004)** with the **m0-m2 skip-proba fix** (+93 cells, closing
  the entire m0-m2 axis, 94 → 1). Parity had forced `use_skip_proba = 0` for
  every method, but libwebp's assert only covers the m3-m6 token loop; m0-m2
  run `VP8EncLoop`, whose StatLoop finalizes the flag. Reproduced exactly:
  `nb_skip` counted over the stats subset (m0 `fast_probe`: first
  `total>200 ? total>>2 : 50` MBs, frozen via `fast_probe_skip_count`;
  m1/m2 full frame), full-frame denominator with truncated unclamped
  `CalcSkipProba`, `use_skip = skip_proba < 250`, and the `size_p0 == 0`
  StatLoop bailout (single effective segment → finalize never runs → flag
  stays 0). Remaining 82: m5/m6 trellis residue (39/35), m3/m4 stragglers
  (4/3), one m2 synth cell. Parity-gated; tuned default byte-unchanged; full
  suite + `libwebp_byte_parity` gate + clippy (default & `__expert`) green.
  Scope + SKIPDBG evidence: `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exactness generalized to 87.1% of the grid** (#38,
  2026-07-15): five parity-gated fixes took the broad byteparity grid (13 images ×
  q5–95 × 4 configs × m0–6 = 4004 cells) from **24% → 87.1%**. The latest two:
  (4) **skip-proba forced off** — instrumented libwebp always writes
  `use_skip_proba = 0` (unconditional `assert(use_skip_proba == 0)` at
  `VP8EncTokenLoop` entry), so parity forces `macroblock_no_skip_coeff = None`
  (+256 low-q cells). (5) **I16-AC-trellis nz-context seed** — at m6
  (RD_OPT_TRELLIS_ALL) zen's `pick_best_intra16` seeded the AC-trellis per-block nz
  context all-false, but libwebp's `ReconstructIntra16` calls `VP8IteratorNzToBytes`
  first so its trellis uses the REAL neighbour nz; for MBs whose neighbours carry
  coefficients this flipped an I16 sub-mode (H vs DC) and cascaded to I4-vs-I16.
  Seeding from `top_complexity`/`left_complexity` (parity-gated) fixed it (+81
  cells; first emitted divergence at mb(11,8) traced byte-identical). All
  parity-gated; tuned default byte-unchanged; q75 still 14/14; full test suite
  green (689 passed). Scope: `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exactness generalized to 78.7% of the grid** (#38,
  2026-07-15, `29c69e29`/`2b00b5e4`/`6de0bd11`): three parity-gated fixes took the
  broad byteparity grid (13 images × q5–95 × 4 configs × m0–6) from **32% → 78.7%**.
  (1) **Base quant truncates** — `setup_encoding` rounded `127*(1-c)` where libwebp
  `(int)`-truncates, diverging at q10/30/50/80. (2) **Segmentation disabled on
  collapse** — libwebp writes `segmentation_enabled = (num_segments > 1)` after
  `SimplifySegments`; at sns=0 all segments are uniform and collapse to 1, so
  libwebp turns segmentation OFF, but zen emitted a full 4-segment header (the whole
  sns0/segs>1 config went 0% → 78% identical). (3) **Trailing segment slots** — the
  4-slot segment header's unused `[config..4]` slots use libwebp's base/seg0 values,
  not seg1's. All parity-gated; tuned default byte-unchanged; q75 still 14/14.
  Remaining ~21% is a common low-q (skip-proba/StatLoop #25+#27), high-q (token
  proba + I4 sub-mode), and m6 (mode-RD) tail. Scope + next steps:
  `benchmarks/byteparity_scope_2026-07-14.md`.
- **`StrictLibwebpParity` byte-exact at the traced operating point** (#38,
  `70b9314`/`c7660fb`/`7b67df6`+`9e73aa7`/`98b41c3`): all 14 (method × config)
  cells are byte-identical to libwebp **at q75 on CID22 382297** — m0–m6 at
  (SNS=0, filter=0, segs1) and (SNS=50, filter=60, segs4), verified by
  `methodcmp`. Closes the residual m3-6 cascade at that point: I4 flatness
  penalty in the running total, I16 flat-source latch, I4 trellis static
  context, chroma-DC double-correction, StoreMaxDelta blocky-nz from the
  mode-selection quant state, and container even-padding inside the VP8 chunk.
  **Scope caveat — bit-exactness is NOT yet general:** a broad sweep (13 images,
  q5–95, 4 configs, m0–6 = 4004 cells) is only 972/4004 (24%) byte-identical;
  two configs (SNS=0/segs4, SNS=30/filter=20/segs2) never match and identity
  oscillates 12–34% across q. The fixes were traced at q75/382297 and don't
  generalize; #38 stays open. Full investigation:
  `benchmarks/bitexact_parity_2026-07-14.md`;
  scope: `benchmarks/byteparity_scope_2026-07-14.md`.
- **Tuned default adopts two parity-gated wins** (#38-D): measured on CID22 +
  imazen-26 and adopted into `ZenwebpDefault` — (1) `max_i4_header_bits` now
  uses libwebp's `partition_limit`-derived value (65536 at the default) instead
  of the historical 16384 I4-suppression band-aid, −0.16% size / +0.014 zsim at
  m4/m6 (`cf39c18`); (2) UV modes are RD-scored on the diffused reconstruction
  at m3-6 (matching what emission produces), −0.22% size / +0.107 zsim
  (`70b9314`). FastMBAnalyze-alpha (+4.25% bytes), the I4 flatness penalty
  (wash), and a mid-row level_costs refresh (regression) were measured and
  rejected. Provenance: `benchmarks/tuned_candidates_2026-07-14.md` +
  `benchmarks/maxi4_header_bits_2026-07-14.md`.
- **Byte-exact chroma downsampling under `StrictLibwebpParity`** (#38): the
  gamma-corrected 2×2 chroma downsampling now offers libwebp's YUV_FIX+2 (×4)
  precision path (`ChromaPrec::LibwebpExact`), byte-identical to
  `WebPPictureARGBToYUVA` (U/V: 0/65536 pixels differ on CID22 382297; UV mode
  agreement at m0 96.2% → 100%). The tuned default keeps the byte-rounded path
  (`ChromaPrec::TunedByteRound`), which scores measurably higher on synthetic
  low-q gradient/noise. Both share one SIMD kernel (a 16384-entry LUT selects
  the mode); the precision is chosen from `cost_model` in
  `prepare_input_for_encoding`. Also fixes a latent U/V cast-wrap at
  out-of-range colors (now clamped) and the odd×odd corner (now gamma-averaged
  like libwebp, was a bare per-pixel convert). Forward-DCT bit-exactness vs
  libwebp `FTransform_C` is locked by new differential tests in
  `src/common/transform.rs`. See `benchmarks/bitexact_parity_2026-07-14.md`.
- **m3-6 RD-path parity fixes under `StrictLibwebpParity`** (#38): four root
  causes of the m3+ RD divergence, closing much of the gap on 382297 q75 segs1
  (y_same 89.7→92.0%, uv_same 80.6→84.5%, I4 count 914→888 vs lib 874, bytes
  51632→51582 vs lib 51386; m0-2 remain byte-identical). (1) **Zigzag cost
  order** (67e84ba, unconditional): the I16/UV RD coefficient cost
  (`get_cost_luma16`/`get_cost_uv`) now walks coefficients in zigzag scan order
  like libwebp, instead of natural (raster) order — the natural-order walk used
  the wrong per-position bands and `last`, systematically under-costing and
  flipping mode picks (the I4 path already zigzagged). (2) **Chroma DC error
  diffusion in UV RD scoring** (8d57223, parity-gated): `pick_best_uv` now
  applies `CorrectDCValues` per candidate mode like libwebp's `ReconstructUV`,
  via a shared `diffuse_chroma_dc_inplace`. (3) **I16/UV mode tie-break order**
  (1eac5fa, parity-gated): ties now resolve to the lowest libwebp mode number
  (eval order DC,TM,V,H) so edge TM/H ties pick the same mode. (4) tlambda
  `CheckLambdaValue(>=1)` clamp documented (d157422) — correct parity value but
  left off pending an I4 sub-block ctx0 fix it regresses without. Residual gap
  is cascade-dominated (I4 sub-block context + downstream reconstruction).
- **Lossless m5/m6 predictor transform-bits search** (#70, e2dee08):
  VP8LResidualImage parity — methods above 4 search every predictor
  sampling in `[max_bits − 2·(m−4), max_bits]` by mode-usage + residual
  entropy, and the winning mode image is coarsened via OptimizeSampling
  (now also applied to the cross-color multiplier image). Photos vs
  libwebp: m5 1.0086× → 1.0011×, m6 1.0078× → 1.0003× (the m3–m6 ladder
  was byte-flat before). `benchmarks/msweep_post70_2026-07-14.tsv`.
- **Independent no-cache dual refs at m5+ q≥75** (#70, 298c4f3):
  libwebp `do_no_cache` parity — the cache-free token stream gets its own
  LZ77-type selection, TraceBackwards, and full encode trial, replacing
  the strip-based cache trial (which measurably never won).
- **`dev/bitexact_diff.rs`** (#38): three-level bitstream diff harness vs
  libwebp (frame-header fields, per-MB keyframe mode streams, agreement
  percentages) with a self-contained RFC 6386 boolean decoder.
- **True low-effort lossless m0 tier** matching libwebp's `low_effort`
  shortcuts: skip entropy analysis (palette else SubtractGreen+Predictor),
  fixed Select predictor for all tiles, no cross-color, single plain-LZ77
  pass, 4-bin unconditional histogram merging without stochastic/greedy.
  Photo 512²: 71 ms → 29 ms (−59%), instructions −71%. m1+ output
  byte-identical. The old m0 operating point was a near-duplicate of m1
  (same pipeline, coarser clustering tiles) and remains reachable via m1.
  Measurements: `benchmarks/lossless_fast_tier_2026-07-14.{md,tsv}`.
- **m0 speed/size round 2**: dedicated fixed-Select residual pass (31M → ~3M
  instructions on photo 512²; forward-streaming, no per-pixel mode dispatch);
  hash-chain hot loop reworked to instruction parity with libwebp's
  VP8LHashChainFill (4-pixel-compare `vector_mismatch`, fold-checked quick
  reject, boxed `[i32; HASH_SIZE]` head table); row-above match heuristic
  kept ON at m0 (dice −7% bytes); fixed-bits color cache at m0 with a single
  A/B histogram-cost accept check instead of the 0..=10 search (photo −6.4%,
  dice −11%, frymire −9% bytes; declined automatically where it loses).
  Net: m0 is now smaller than libwebp m0 on the whole benchmark grid
  (−5% to −19%) at ~1.0–1.2× its wall time. An m0 chain-iteration cap was
  measured and rejected (+8.5% to +75% on smooth gradients).
- **m0 chain-walk no-progress pruning** (d311e53): walks are abandoned after
  24 consecutive non-improving candidates instead of a flat iteration cap —
  productive deep walks keep their budget. Photo −0.7% bytes and ~20% less
  wall, frymire −30% wall (+0.45%), real-content sizes within ±0.5%; the
  synthetic diagonal-gradient stress case pays +5.3%. m1+ byte-identical.
- **Wire the `zencodec-testkit` `check_decode_truncation_series` EOF/truncation
  conformance check** into `tests/decode_truncation_series.rs` — truncates a
  known-good WebP at a deterministic prefix series and asserts every dyn-erased
  decode failure categorizes as incomplete-input (never panic/OOM/`Internal`).
  Bumps the `zencodec` git patch (root + `fuzz/`) to rev `c3220d51` (zencodec PR
  #112), which carries the testkit; the testkit dev-dep is pinned to the same rev.
- **Adopt the `zencodec` `CategorizedError` taxonomy (PR #103).** The public
  encode/decode error types — `DecodeError`, `EncodeError`, `mux::MuxError`,
  `ValidationError`, and `detect::ProbeError` — now `impl
  zencodec::CategorizedError` with
  `codec_name() = Some("zenwebp")` and a `category()` mapping every variant to one
  coarse `ErrorCategory`, so consumers route on the category (HTTP status,
  retry policy, logging) without naming the concrete enum. Bitstream errors map
  to `MalformedImage`; `NotEnoughInitData`/`NoMoreFrames`→`UnexpectedEof`;
  `UnsupportedFeature`→`UnsupportedImageFeature`;
  `IccSynthesisUnavailable`→`CmsRequired`; `InvalidBufferSize`→`InvalidBuffer`;
  validation/dimension/layout errors→`InvalidParameters`. Limit variants map to
  the closest `LimitKind` (`ImageTooLarge`→`Pixels`,
  `MemoryLimitExceeded`→`Memory`, `Partition0Overflow`→`OutputSize`); the
  `Cancelled`/`UnsupportedOperation` arms delegate to the zencodec cause types
  (`StopReason`/`UnsupportedOperation`), preserving timeout-vs-cancel; `MuxError`
  delegates its wrapped `EncodeError`/`DecodeError`. The `At<E>` blanket impl
  forwards both category and codec name. Additive (opt-in trait on
  `#[non_exhaustive]` enums; no public-API break). Behind a **temporary
  `[patch.crates-io]` pin** to the unreleased `cancellation-classification-99`
  branch — remove the patch and bump the `zencodec` dependency once
  `zencodec 0.1.26` ships. At this point `EncodeError::LimitExceeded(String)`
  was stringly and mapped to a representative `Memory` kind; see the reshape
  entry below for the follow-up that gives it the exact `LimitKind`.
- **Reshape `ErrorCategory` to the origin-first two-level taxonomy (zencodec
  PR #116)**: `ErrorCategory` becomes `Image(ImageError)` /
  `Request(RequestError)` / `Resource(ResourceError)` / `Policy(PolicyKind)` /
  `Lifecycle(enough::StopReason)` / `Io(CodecIoKind)` /
  `Internal(InternalKind)`, replacing the flat 17-variant enum above — the
  origin split (image-bytes vs caller-request) makes ambiguous cases
  structurally unambiguous instead of conflating them under one flat
  "unsupported"/"invalid" axis. `ErrorCategory` was never published, so this
  is not a break of any released API. Bumps the `zencodec`/`zencodec-testkit`
  git patch (root + `fuzz/`) from rev `c3220d51` to `2427387f`. All five
  `category()` maps (`DecodeError`, `EncodeError`, `MuxError`,
  `ValidationError`, `ProbeError`) rewritten to the new shape;
  `decode_truncation_series` conformance still passes. Two mapping bugs fixed
  in the same pass (found by a 13-codec ripgrep audit,
  `errorcategory-audit-2026-07-13.md`):
  - `TargetZensimUnsupportedLayout` now maps to
    `Request(Unsupported(PixelFormat))` (was `InvalidParameters`) — it's a
    well-formed request for a pixel layout the closed-loop iteration doesn't
    support yet, not a bad parameter value.
  - `NoMoreFrames` now maps to `Request(Invalid(State))` (was
    `Image(UnexpectedEof)`) — reading one frame past `num_frames()` via the
    low-level `WebPDecoder::read_frame` is a normal end-of-animation signal
    the caller could check for ahead of time (the high-level
    `mux::AnimationDecoder::next_frame`/`decode_next` wrapper already turns it
    into a clean `Ok(None)` before it ever reaches `category()`), not
    truncated/incomplete image bytes. The old mapping would also have made it
    silently pass the truncation-conformance check's incomplete-input
    tolerance (`is_incomplete_input_category` accepts the whole `Image(_)`
    arm), which was wrong — this has nothing to do with a truncated
    bitstream. See "Changed (BREAKING)" for the `EncodeError::LimitExceeded`
    kind-carrying follow-up landed in the same pass.
- **Honor `zencodec::AllocPreference` (3-mode, per-site) at untrusted decode
  allocations**: the big buffers sized from decoded header
  dimensions — the final RGB/RGBA output, the VP8 row cache, the streaming
  strip buffer, the lossless ARGB plane / RGBA-expansion scratch, and the
  animation canvas — now route through a per-site fallibility policy
  (`src/decoder/alloc_util.rs`). The zencodec adapter sets it from
  `ResourceLimits::prefer_fallible_allocations` at the decode boundary:
  `CodecDefault` keeps each site's default (big header-sized sites fallible
  `try_reserve` → graceful `MemoryLimitExceeded`; bounded per-row/scratch stay
  infallible `vec!`); `Fallible`/`Infallible` force one path everywhere. The
  native decode API is unchanged (always `CodecDefault`). Added `checked_mul`
  guards on the streaming strip-buffer size. No public API change.

- **`estimate_decode_resources` override on `WebpDecoderConfig`**: implements
  zencodec's unified
  `DecoderConfig::estimate_decode_resources` via the existing
  `heuristics::estimate_decode` model — peak = output buffer + VP8 working set
  (decoder state + ~12 B/px for the row cache, reconstruction buffer and
  loop-filter accumulator), reported as `ThreadingInformation::SERIAL`
  (zenwebp decode is single-threaded). Returns a
  `zencodec::estimate::ResourceEstimate`.

- **`estimate_encode_resources` override on `WebpEncoderConfig`**: implements
  zencodec's unified `EncoderConfig::estimate_encode_resources`
  via the existing `heuristics::estimate_encode` model, returning a
  `zencodec::estimate::ResourceEstimate` (typical/max peak memory, wall time).
  WebP encode is single-threaded, so threading is reported as
  `ThreadingInformation::SERIAL`. Requires published zencodec `0.1.24`.

- **`scalar_dense` + compute-budget sweep controls** (`__expert` sweep
  planner; VARIANT_GENERATION patterns 17–18 — trained-scalar-head &
  compute-budget): `SweepAxes::scalar_dense()` (plus per-mode
  `LossyAxes`/`LosslessAxes::scalar_dense()`) pins every categorical axis to
  its production default and gives each CONTINUOUS knob a dense isolated
  ladder — the full `method` 0–6 ladder (filling the m0/m1/m3/m5 that
  `modes_full` skips), and 0,10,…,100 `sns_strength`/`filter_strength` plus
  0–7 `filter_sharpness` (no-preset defaults left unspelled to avoid
  byte-aliasing `None`). `compute_tier(&SweepVariant) -> u8` exposes the
  per-encode CPU ordinal (the `method` level, for both VP8 and VP8L).
  `SweepBuilder::with_compute_limit(max_tier)` drops cells above the tier
  (reported in the new `SweepPlan::compute_tier_skipped`, never silently),
  and `with_max_deviations(max)` keeps main-effects-only cells (1 = one
  isolated ladder per knob). All additive, behind `__expert`; 3 new tests.

- **SCALAR sweep-axis ladders** (`__expert` sweep planner; dense-sweep program
  / `zenpicker-train --scalar-axes`, zenmetrics `docs/PLAN_SWEEPS.md` §5
  gaps): sns_strength mid-ladder {25, 80} (Drawing/Photo preset constants;
  effective {0, 25, 50, 80, 100}), filter_strength mid-ladder {30, 10, 100}
  (effective {0, 10, 30, 60, 100}), and a NEW `filter_sharpness` axis
  {3, 6, 7} via the additive `-shp<v>` id token (effective {0, 3, 6, 7};
  fingerprint-hashed; ladder sheds it first). No-preset defaults stay
  unspelled (Some(default) would byte-alias None). Harness re-run ALL HARD
  CHECKS PASSED, every step live
  (`benchmarks/sweep_validate_webp_2026-06-12.tsv`).

- Re-export the cancellation types from `enough` (`Stop`, `StopReason`,
  `Unstoppable`) at the crate root so callers can reach them as
  `zenwebp::Stop` / `zenwebp::StopReason` / `zenwebp::Unstoppable` — the token
  named by `DecodeRequest::stop` / `EncodeRequest::with_stop` and the error in
  `DecodeError::Cancelled` / `EncodeError::Cancelled` — without adding `enough`
  to their own `Cargo.toml` (#65).

### Changed
- **Lossy m2 uses libwebp's full `RefineUsingDistortion` decimation**
  (try_both + refine_uv): SSE-scored I16/I4 picks with the accumulate-and-
  bail against the I16 score (`i4_penalty = 1000·q_i4²`, header bits capped
  by `mb_header_limit`), SSE-scored UV refine; m1 also adopts the SSE UV
  refine (libwebp `refine_uv_mode = m ≥ 1`). zenbench: **m2 9.6 → 4.1 ms
  (3.0× → 1.30× of libwebp)**, m1 ~1.45×; m2 bytes/PSNR shift to libwebp-
  m2-like RD points (photo 12,772 B/36.91 dB; +12.8% bytes vs libwebp m2,
  within all matrix gates). The SSE I4 pick loop runs in a single
  `#[arcane]` region (266dabe recipe, bit-exact). m3+ RD paths unchanged.
- **Lossy m0/m1 mode decimation is SSE-scored** (libwebp
  `RefineUsingDistortion` shape): I16-hint macroblocks pick among all four
  modes by SSE + fixed cost (was DC-only), I4-hint macroblocks pick each
  sub-block's mode from all ten candidates by SSE with a single winner-only
  quantize (was a 3-mode full-RD loop). Wall-neutral on zenbench; photo-512
  bytes −2.7%, imazen-26 screenshot corpus −2.2% bytes at equal PSNR. Two
  synthetic zensim-floor cells re-baked for the new mode decisions
  (sub-point deltas). m2+ unchanged.

### Fixed

- **wasm32 SIMD128 decoded every lossy WebP to solid green** (shipped since
  v0.4.2, `9a786cb`). In `yuv_fused::wasm_fused::fused_row_2uv_wasm`, the Y/U/V
  widening emulated libwebp's `_mm_unpacklo_epi8(zero, x)` with
  `i8x16_shuffle::<8, 0, 9, 1, ...>(zero, x_half)` — every index is < 16, so all
  sixteen lanes came from `zero` and the samples were discarded. With Y=U=V=0 the
  transform yields R=`sat((0-14234)>>6)`=0, G=`8708>>6`=136, B=0: RGB (0, 136, 0)
  for ~98% of pixels. Replaced with `u16x8_shl(u16x8_extend_low_u8x16(x), 8)`.
  wasm+simd128 decode is now byte-identical to x86_64. Only the YUV→RGB stage was
  affected — decoded YUV planes were always correct. Gated by
  `fused_row_2uv_matches_scalar_reference` (`src/decoder/yuv_fused.rs`, the file's
  first test), verified to fail against the reintroduced defect, plus a CI job
  that runs the lib suite under wasmtime with `-C target-feature=+simd128`. The
  previous `wasm` CI job was `cargo check` only: it never executed wasm and
  `--no-default-features` without `+simd128` never even compiled the kernel.

- **StrictLibwebpParity: ALL 14 of 14 method×segment cells now byte-identical
  to libwebp** (#38, 8256bec / 8b60a62 / c96f767 / c7660fb). Four more
  parity-gated fixes (tuned default unchanged) closed the last three cells
  (m4-segs4, m5-segs1, m5-segs4): (1) **I16 flat-source penalty as a latch** —
  libwebp refines a single `is_flat` flag in DC→TM→V→H order and doubles a
  mode's D/SD only while it holds (`quant_enc.c:1044`); zen checked each mode's
  coeff-flatness independently and over-doubled (closed m4-segs4). (2)
  **I4 trellis static context at m5** — libwebp's `SimpleQuantize`/
  `ReconstructIntra4` reads the trellis rate context from the inter-MB neighbour
  nz and never updates it between sub-blocks (its m6 path updates per sub-block
  in `PickBestIntra4`); zen updated per sub-block, so at m5 it used the wrong
  context. (3) **m5 chroma DC double-correction** — m5 reconstructs chroma
  twice (`PickBestUV` then `SimpleQuantize`), and the second `CorrectDCValues`
  reads the errors `StoreDiffusionErrors` just wrote (this MB's own), so the
  final coded chroma DC uses the self errors, not the neighbour errors (closed
  m5-segs1). (4) **m5 blocky-I16 filter delta from mode-selection nz** —
  `StoreMaxDelta`'s all-Y1-AC-zero test uses the non-trellis PickBestIntra16 nz;
  zen used the m5 trellis quant (which zeros more AC), inflating `seg_lf`
  (closed m5-segs4). Byte-identical to libwebp on 382297 for **all** of
  segs1 m0-m6 and segs4 m0-m6. Full inventory:
  `benchmarks/bitexact_parity_2026-07-14.md` (part 14).
- **StrictLibwebpParity: 11 of 14 method×segment cells now byte-identical to
  libwebp** (#38, 44b6a38 / a899036 / 4d41a33 / defebc5 / 00113e0). Six
  parity-gated fixes (tuned default unchanged): (1) pad the VP8 bitstream to
  even *inside* the `VP8 ` chunk like libwebp's `VP8EncWrite` instead of a RIFF
  pad after it (differed on every odd-length stream); (2) finalize method-0
  probabilities from libwebp's `fast_probe` MB subset (`nb_mbs>>2`) via a
  `proba_stats` snapshot; (3) clamp `tlambda` to ≥1 (`CheckLambdaValue`) +
  (4) fold the I4 `FLATNESS_PENALTY` into the I4-vs-I16 running total + (5) use
  libwebp's `max_i4_header_bits = 256·16·16·(100−partition_limit)²/100²` (was
  hardcoded 16384) and rebuild `level_costs` mid-pass alongside the proba
  refresh (`VP8CalculateLevelCosts`); (6) break I4 sub-block mode ties toward
  the lower index (libwebp iterates 0..9; zen presorted by SSE). Byte-identical
  to libwebp on 382297: **segs1 m0/m1/m2/m3/m4/m6; segs4 m0/m1/m2/m3/m6** (all
  but m5 both + m4-segs4). The part-11 "coefficient-proba recording bug"
  hypothesis was **falsified** — the stat histogram is byte-exact (0/1056 cells
  differ where modes match); that count gap was `fast_probe` + the RD mode
  cascade, not recording. Remaining: m5 (trellis, Task 3) and m4-segs4 (a
  `VP8TDisto` spectral-distortion precision cascade, only visible at the large
  `tlambda` of m4/sns>0). Full inventory:
  `benchmarks/bitexact_parity_2026-07-14.md` (parts 11-13).
- **Lossy m0-m2 emitted the wrong Intra4 mode for LD/RD/VR sub-blocks**
  (ce10262, #38): the m0-m2 I4 mode pick indexed a mode-lookup array in
  libwebp's internal B-mode numbering while scoring in zenwebp's IntraMode
  order, so a winning LD/RD/VR *prediction* was emitted and reconstructed as a
  different mode. Every affected sub-block got a worse prediction and larger
  residual. Fix: derive the mode from the winning index via `IntraMode::from_i8`.
  Equal-PSNR lossy corpus: **m0 −2.14%, m1 −2.14%, m2 −7.88%** bytes; m3-m6
  unaffected (already correct). `benchmarks/bitexact_parity_2026-07-14.md`.
- **Forward Walsh-Hadamard transform rounded incorrectly** (53cf14a, #38):
  `wht4x4` (I16 Y2 DC transform) finalized with `(x + (x>0?1:0))/2` instead of
  the VP8/libwebp arithmetic `x >> 1` (floor), diverging on every odd
  intermediate and occasionally flipping a Y2 DC coefficient across a
  quantization boundary. Fixed to `>> 1`; quality- and size-neutral on the
  corpus (±0.02%), spec-correct.
- **VP8 lossy m0/m1 single-segment collapsed every macroblock to I16-DC**
  (5e29cd5, #38): FastMBAnalyze mode hints were only populated when
  `num_segments > 1`; with one segment the encoder never explored V/H/TM/I4.
  Fix restores full mode selection — decode PSNR at m0 matches libwebp's.
- **VP8L encoder wrote Huffman tree groups for clusters unreferenced by the
  entropy image**: histogram remap can strand a cluster with zero tiles, and
  `build_final_histograms` still emitted its (empty) trees — but decoders
  size the group list from the entropy image's max symbol, so an
  unreferenced trailing cluster shifted the rest of the bitstream (silent
  whole-image corruption on decode). Latent for any method; easiest to hit
  with the new m0 clustering. Final groups are now compacted to referenced
  clusters with dense renumbering; regression coverage in
  `tests/lossless_fast_tier.rs` and `tests/lossless_stranded_cluster.rs`
  (#72). **Shipped broken in 0.4.4 at default settings** — 84% of pixels wrong
  on one 512x320 rendition, `BitStreamError` on others; the stream is
  well-formed so decoders returned garbage rather than erroring. The gate
  sweeps m4/m5/m6 across the quality axis on content verified to strand a
  cluster (a 511x320 crop, seed 42, fails at m4/q25 with the compaction
  reverted — matching the reported renditions), plus two unit tests pinning
  the compaction itself in `meta_huffman.rs`. All four were confirmed to fail
  against a deliberately reintroduced defect, so they gate rather than merely
  pass.
- **VP8L decoder rejected valid deep-Huffman-tree streams** (a39084ee): the
  pixel-loop bit-window refills were under-budgeted — a literal's
  GREEN+RED+BLUE+ALPHA codes can need 60 bits but `fill()` guarantees 56 and
  the mid-literal refill only guarded 15; the backref path similarly lacked
  headroom for DIST symbol + 18 distance extra bits (33). Valid libwebp
  `-m 0 -lossless` files (literal-heavy, near-max-depth trees) failed with a
  spurious `BitStreamError` mid-stream. Both refills now use worst-case
  budgets; differential regression test vs libwebp in
  `tests/vp8l_deep_tree_decode.rs`.
- **Restore the `wasm32`/`i686`, `no_std`-test, and default-feature clippy
  builds** (pre-existing on `main`, unrelated to the taxonomy work; CI red since
  2026-06-23, run `28284349117`). Three independent breakages, fixed as one
  clearly-labeled fix-forward commit so this PR's CI can be green: (1)
  `predictor_avg_body_wide` in `src/decoder/lossless_transform_simd.rs` was
  missing the `#[cfg(target_arch = "x86_64")]` gate its sibling
  `predictor_add_body_wide` carries, so its x86_64-only `chunk32`/`chunk32_ref`
  helpers fell out of scope on `wasm32`/`i686` (`E0425 cannot find function
  chunk32_ref`); (2) the `src/decoder/extended.rs` `#[cfg(test)]` module used the
  `vec!` macro without `use alloc::vec;`, breaking
  `cargo test --no-default-features --lib`; (3) `AllocPreference::{Fallible,
  Infallible}` (`src/decoder/alloc_util.rs`) are only constructed via the
  `zencodec` adapter, so the default-feature clippy build flagged them
  `dead_code` under `-D warnings` — now `allow`ed only when `zencodec` is off.

- **Fuzz timeout in the `decode_v2` target on a decompression-bomb input**
  (closes #68) — a 104-byte WebP declaring a 12801×4097 (52 MP / 210 MB) VP8L
  canvas decoded correctly but, under libFuzzer's sanitizer-coverage
  instrumentation (~40× slower than release), the fully-bounded linear decode
  (~0.5s on bare metal) crossed the 25s libFuzzer timeout (measured 21.6s). The
  decoder is correct and bounded — the library's production `Limits::default()`
  (120 MP / 1 GB) is intentionally unchanged, and a 52 MP image still decodes —
  so the fix is in the harness, not the library: `decode_v2` now routes all three
  decode paths (`decode_rgba`, `decode_rgb`, animation) through a `DecodeRequest`
  /`AnimationDecoder::new_with_config` carrying restrictive fuzzing limits
  (4 MP / 64 MB, mirroring zengif's `fuzz_decode` convention), so oversized
  canvases are rejected at the dimension/memory check in ~26 ms under
  instrumentation instead of looping over millions of pixels. Regression seed
  `fuzz/regression/crash-…-issue68-bomb-52mp` + `bomb_seed_rejected_quickly`
  test gate added.

- **whereat error traces were silently dropped across zenwebp's internal
  decode/encode/mux boundaries** (0ea292fc) — five `From<At<X>> for Y` impls (in
  `decoder/api.rs`, `encoder/api.rs`, and `mux/error.rs`) plus several explicit
  `.decompose().0` calls discarded the `file:line` trace on every error that
  crossed an internal type boundary, so a decode/encode failure surfaced with an
  empty trace (`frame_count() == 0`). Removed all five droppers and converted the
  internal propagation functions to return `At<_>` so dependency traces propagate
  through a plain `?`: decode side (`WebpDecoder::do_decode` / `do_decode_lossy` /
  `do_decode_general` and the public `WebPDecoder::build`), encode side
  (`WebPEncoder::encode` / `encode_with_diagnostics`, `do_encode`,
  vp8l `encode_argb` / `encode_argb_single_config`, vp8 `encode_image` and the
  quality/psnr/partition-retry search helpers), the `target-zensim` metrics chain
  (`iteration::run`, `encode_at_with_diagnostics`, `measure_*`,
  `encode_single_pass`, `encode_pixels_with_metrics`), and mux
  (`encode_frame_data` / `push_encoded_frame` now use `.map_err_at(...)` at the
  `EncodeError`/`MuxError` boundary). Cross-type boundaries preserve the trace via
  `whereat::ResultAtExt::map_err_at`; variant matches inspect the inner error via
  `At::error()` instead of consuming the `At`. Regression test
  `tests/whereat_trace_propagation.rs` asserts a dependency-originated decode
  error keeps `frame_count() >= 1` through the converted path. See the
  `WebPDecoder::build` note under QUEUED BREAKING CHANGES for the one
  externally-visible signature change.

- **docs(readme): document the memory-limits + cancellation APIs (advertised
  but previously un-exampled) and `read_image` output format** — server-safety
  gaps found by an insulated-developer usability test. The feature tables
  advertised "Memory limits" and "Cancellation without thread killing" — the
  exact knobs a server needs for untrusted input — but the README showed no
  callable API for either. Added: a server-grade two-phase decode snippet using
  `WebPDecoder::set_limits`/`DecodeConfig::default().limits(Limits { … })` with
  real fields; a cancellation snippet wiring an `AtomicBool`-backed
  `enough::Stop` token through `DecodeRequest::stop` and
  `EncodeRequest::with_stop`; an explicit statement that `read_image` writes the
  native format (packed RGBA8 when `has_alpha`, else packed RGB8, exactly
  `output_buffer_size()` bytes); and the full list of `PixelLayout` variants
  lossy encode accepts. The two advertised table rows now link to their
  examples.

- **GRAY8/L8 lossless encode hit a literal-only compression cliff** (#57):
  the full VP8L pipeline (LZ77 / palette / meta-huffman / transforms) was
  gated on `is_color`, so `L8`/`La8` main-image lossless encodes fell to the
  weak literal-only encoder while the identical content fed as RGB took the
  full pipeline — honestly-declared grayscale was punished (a 128×96
  gradient+checkerboard measured 2844 B as L8 vs 140 B as gray→RGB, ~20×).
  The gate is now `!implicit_dimensions`; `convert_to_contiguous` already
  widens `L8`→RGB and `La8`→RGBA, so grayscale gets the same treatment as
  color. The literal-only fallback is now reached solely by the alpha plane
  of a lossy+alpha encode (`implicit_dimensions`), where the explicit-
  dimension VP8L header must be omitted. New `gray8_input` regression guards
  pin `L8`/`La8` lossless size at-or-below the gray-expanded equivalent.

- **Lossy one-shot decode ignored the stop token.** `do_decode_lossy` never
  wired the job's stop into the native `DecodeRequest`, the native lossy
  path (`decode_lossy_internal`) had no cancellation check, and `do_decode`
  swallowed any lossy-path error by retrying the general path — so a
  pre-stopped token decoded successfully instead of returning
  `Cancelled`. Now: entry checks in `do_decode` and
  `decode_lossy_internal`, stop wired through the lossy `DecodeRequest`,
  and cancellation from the lossy path propagates instead of falling
  through. Surfaced by zencodecs' `stop_decode_webp` (zenpipe#38 CI work).

### Added

- **Parity differential test for the local EXIF-orientation parser** (#58):
  `src/exif_orientation.rs` stays deliberately local — it runs in the core
  decoder path and delegating to `zencodec::helpers::parse_exif_orientation`
  would make zencodec (with its zenpixels/ICC-table weight) a required
  dependency of every build. Drift protection instead:
  `parity_with_zencodec_helper` pins the local parser against the canonical
  helper across every orientation value × byte order × prefixed/raw ×
  truncation, with zencodec added as a dev-dependency only. The module
  header documents the retention rationale (the old comment pointed at the
  long-closed zencodec#5); `hint_bakes` is annotated to delegate to
  `OrientationHint::bakes()` once zencodec ≥ 0.1.22 ships it.

- `sweep` module (`__expert`): variant-generation playbook adoption
  (patterns 1, 4, 5, 7) — mode-discriminated `SweepVariant`
  (lossy VP8 / lossless VP8L share no knob space structurally), labelled
  internal-params probe registry (def/parity/mpass/smooth/plim50),
  budgeted main-effects-first planner with fingerprint dedup and the
  one-value-at-a-time ladder, and the self-describing cell-id grammar +
  `variant_from_cell_id` parser with grammar-totality roundtrip test.
  Curated-axes exclusions documented in module docs (closed-loop
  targets, preset macro-knob, alpha/exact class-conditional,
  near_lossless metric-class — the lossless space stays 100% trial-class).
- `examples/sweep_validate.rs` (patterns 6/14/15): first run ALL HARD
  CHECKS PASSED across 41 dev≤1 cells × 7 images — every curated step
  live, every cell decode-verified, every lossless cell exact-roundtrip,
  partial-macroblock 509×381 corpus leg. Results committed at
  `benchmarks/sweep_validate_webp_2026-06-11.tsv`; adoption doc at
  `docs/VARIANT_GENERATION.md`.

### Added
- zencodec `OrientationHint` is now honored by the decode adapter. `Preserve`
  (default, unchanged) returns stored-orientation pixels + reports the stored
  (coded) dims and intrinsic EXIF `Orientation` tag; `Correct` /
  `CorrectAndTransform` / `ExactTransform` bake the resolved orientation into the
  decoded pixels (via `zenpixels-convert` `apply_orientation`) and report the
  display dims + `Orientation::Identity`. `probe`/`output_info` report
  consistently with `decode`. Native (non-zencodec) API unchanged; adapter-only,
  mirroring the heic fix. Requires `zenpixels-convert` 0.2.13 (unreleased).
  Tests: `tests/orientation.rs` (d7c54ec4).
- `cms` feature: ICC synthesis for the zencodec color-emit path via
  `zenpixels-convert/icc-db` (a bundled LZ4 profile blob + pure-Rust lz4_flex
  decoder — **no moxcms**), weak passthrough — takes effect with `zencodec`,
  covering the full ITU-T H.273 grid incl PQ/HLG. Failing to synthesize a
  needed (off-grid) ICC is an encode **error**
  (`EncodeError::IccSynthesisUnavailable`), not a silent skip: WebP has no
  CICP carrier, so an embedded ICC is the only way the color survives.
  Requires `zenpixels-convert` 0.2.13 (unreleased — adds the `icc-db`
  feature). CI tests `--features zencodec,cms`; tests
  `cicp_pq_without_cms_is_an_encode_error` / `cicp_pq_with_cms_synthesizes_icc`.
- zencodec 0.1.21 color-emit integration: the encode path reconciles ICC vs
  CICP via `resolve_color_emit` under the caller's `ColorEmitPolicy`. WebP has
  no CICP carrier, so a CICP-only source synthesizes an embedded ICC (via
  zenpixels-convert `synthesize_icc_for_cicp`, transfer-aware) instead of
  silently emitting an untagged sRGB-assumed file. Metadata retention now
  flows through `with_metadata_policy` / `Metadata::filtered`. Deps bumped to
  published zencodec 0.1.21 / zenpixels 0.2.11 / zenpixels-convert 0.2.12
  (5bf26a5c).

### Changed

- Public-API snapshots migrated to the `zenutils-apidoc` 0.1.0 runner package
  at `apidoc/` (self-contained, CI-free): three snapshot files under
  `docs/public-api/`, regenerated via `just api-doc`. Replaces the in-crate
  `tests/public_api_doc.rs` copy, its `serde_json` dev-dep, and every
  `ZEN_API_DOC` / cargo-public-api trace in CI. The nested
  `zenwebp-recompress/` workspace is unaffected.

### Known issues
- dev-dependency `webpx = "0.1.4"` is yanked on crates.io. Builds resolve via
  the committed `Cargo.lock`; a fresh `cargo update` fails until the webpx dep
  is migrated to a current release (0.3.4 at time of writing).
