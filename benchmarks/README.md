# zenwebp benchmarks

How the numbers and charts in the [README](../README.md#performance) and
[`docs/PERFORMANCE.md`](../docs/PERFORMANCE.md) are produced and reproduced.

## Reports

- **Primary release baseline (`libwebp 1.6.0`):**
  [`vs_libwebp_2026-12-27.md`](vs_libwebp_2026-12-27.md) — `zenwebp 0.6.0` vs
  CMake Release `libwebp v1.6.0` (`4fa2191`) across 75 public images (78.1 MPix),
  all lossy `m0`–`m6`, all lossless `m0`–`m6` + `m6 q100`, and all decode paths
  (`VP8`, `VP8+ALPH`, `VP8L`).
- **Commit-specific upstream `main` comparison:**
  [`vs_libwebp_main_2026-12-27.md`](vs_libwebp_main_2026-12-27.md) —
  `zenwebp 0.6.0` vs `libwebp` `main` (`7dbad401`).

## Ground rules

- **Upstream CMake Release `libwebp`:** `libwebp-study/run.sh` clones upstream
  `libwebp` and compiles with `cmake -DCMAKE_BUILD_TYPE=Release` (full runtime
  SSE2/SSE4.1/AVX2/NEON dispatch), avoiding the default `libwebp-sys` flags that
  omit SSE4.1/AVX2.
- **No `-C target-cpu=native`:** Both `zenwebp` and `libwebp` are built with
  default release settings using shipped runtime SIMD dispatch.
- **Single-threaded on both sides:** `thread_level = 0` in `libwebp`,
  single-threaded in `zenwebp`.
- **Interleaved paired timing:** Warmup passes followed by alternating
  `zenwebp` / `libwebp` invocations (flipping order per iteration and image),
  reporting per-image medians summed across the corpus plus geometric means.
- **Independent correctness verification:** Every lossy decode bitstream is
  verified for 0 pixel differences against `libwebp`; every lossless encode
  output is decoded back through `libwebp` and asserted 100% pixel-exact.
- **Public corpus:** 75 uncurated images (78.1 MPix) auto-fetched from
  [`imazen/codec-corpus`](https://github.com/imazen/codec-corpus) v1.1.0
  (41 CID22 validation + 12 CLIC2025 2K + 12 `gb82` + 10 `gb82-sc`).

## Reproduce

```sh
# Full 75-image comparative study vs official libwebp v1.6.0:
./benchmarks/libwebp-study/run.sh

# Compare against a specific libwebp commit (e.g. main 7dbad401):
LIBWEBP_COMMIT=7dbad401 ./benchmarks/libwebp-study/run.sh

# Run a single part (quality | speed | lossless) or quick smoke test:
PART=speed ./benchmarks/libwebp-study/run.sh
LIMIT=2 ./benchmarks/libwebp-study/run.sh
```

Microbenchmarks built on [`zenbench`](https://github.com/imazen/zenbench) live
in [`../benches/`](../benches/) (e.g. `cargo bench --bench vs_libwebp_zenbench`).

## Charts

Theme-matched light/dark homepage SVGs live in `charts/` and are parsed
directly from `vs_libwebp_2026-12-27.md` (no duplicate hardcoded tables):

```sh
python3 benchmarks/render_charts.py
```

- `charts/encode_{light,dark}.svg` — Lossy (`m0`–`m6`, speedup + 5-metric BD-rate) and lossless (`m0`–`m6` + `m6 q100`, speedup + size delta) vs `libwebp 1.6.0`.
- `charts/decode_{light,dark}.svg` — Decode throughput (MP/s + speedup) across `VP8`, `VP8+ALPH`, and `VP8L` (0 pixel diffs).
