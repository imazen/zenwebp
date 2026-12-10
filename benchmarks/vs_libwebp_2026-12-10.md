# zenwebp 0.5.0 vs C libwebp 1.6.0 — Full Re-benchmark (2026-12-10)

Single-commit benchmark sweep covering all four pipelines (lossy decode,
lossless decode, lossy encode speed + multi-metric RD, lossless encode speed +
compression) against C `libwebp 1.6.0` on identical inputs and output formats.

## Provenance & Ground Rules

- **zenwebp:** `0.5.0` at `248c3a24fdaec93a947d2920272be10838a25feb` (`main`, post-PR `#141`, `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, default features).
- **Peer:** C `libwebp 1.6.0` via `webpx 0.4.1` (`libwebp-sys 0.14.5`, SSE2/SSE4.1 VP8 DSP, AVX2 VP8L DSP).
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `[profile.release]` (`lto = true`, `codegen-units = 1`), **no `-C target-cpu=native`** (shipped runtime SIMD dispatch on both sides).
- **Host:** AMD Ryzen 9 5900XT (16C/32T, Zen 3, AVX2+FMA+BMI2), Linux x86_64.
- **Metrics (score-only, no diffmaps):**
  - `fast-ssim2 0.9.1` (SSIMULACRA2, higher is better)
  - `butteraugli 0.9.3` 3-norm (`pnorm_3`) and max-norm (`score`) (lower is better)
  - `zensim-a` (`zensim 0.3.0` rev `f6ce89fd`, adopted Revision-7 `ZensimProfile::A`, higher is better)
- **Correctness:** 0-bit pixel-exact equality verified against C `libwebp 1.6.0` before timing on all 20 decode fixtures, and 0-bit pixel-exact roundtrip verified through **both** `zenwebp` and `libwebp` decoders on all 62 × 6 = 372 lossless encodes.
- **Timing harness:** `benches/vs_libwebp_zenbench.rs` (`zenbench 0.1.12`, interleaved A/B paired rounds, single-threaded both sides).
- **RD & lossless sweep harness:** `dev/rd_multimetric.rs` (peak RSS: `9.26 GiB` lossy RD across 56 images / 5,040 cells; `0.82 GiB` lossless across 62 images / 744 cells; `0.51 GiB` `zenbench` speed suites).

---

## 1. Lossy Rate-Distortion (Multi-Metric BD-Rate vs C libwebp 1.6.0)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/lossy_rd_metrics_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/lossy_rd_metrics_light.svg">
  <img alt="Three-panel lossy BD-rate delta vs C libwebp 1.6.0 across fast-ssim2, butteraugli 3-norm, and zensim-a" src="charts/lossy_rd_metrics_light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/encode_pareto_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/encode_pareto_light.svg">
  <img alt="Lossy encoder effort frontier comparing encode time against SSIMULACRA2 BD-rate across m0 through m6" src="charts/encode_pareto_light.svg">
</picture>

Swept across `q ∈ {10, 25, 35, 50, 65, 75, 85, 90, 95}` (default preset both
sides; `CostModel::ZenwebpDefault` for `zenwebp`). Values are geometric means
of per-image piecewise-linear Bjøntegaard-Delta bitrate ratios
(`zenwebp / libwebp`) integrated over the overlapping quality range
(**`< 1.000` = zenwebp produces smaller files at equal perceptual quality**).
Parentheses show per-image win count (`ratio < 1.0`).

### CID22-512 validation photos (41 images, 512×512)

| Method | `fast-ssim2` | `butteraugli` 3-norm | `butteraugli` max | `zensim-a` | Same-q bytes |
|---|---:|---:|---:|---:|---:|
| `m0` | **0.9033** (40/41) | **0.8651** (39/41) | **0.8706** (36/41) | **0.8995** (40/41) | 0.8887 |
| `m2` | 1.0158 (4/41) | **0.9955** (26/41) | 1.0100 (14/41) | **0.9998** (20/41) | 1.0025 |
| `m4` | **0.9933** (33/41) | **0.9994** (19/41) | **0.9988** (23/41) | **0.9958** (31/41) | 0.9984 |
| `m5` | **0.9886** (37/41) | **0.9861** (32/41) | **0.9890** (21/41) | **0.9884** (35/41) | 0.9882 |
| `m6` | **0.9900** (37/41) | **0.9961** (25/41) | **0.9995** (19/41) | **0.9933** (33/41) | 0.9913 |

### CLIC2025 2K professional photos (5 images, 2.0–4.2 MP)

| Method | `fast-ssim2` | `butteraugli` 3-norm | `butteraugli` max | `zensim-a` | Same-q bytes |
|---|---:|---:|---:|---:|---:|
| `m0` | **0.9761** (3/5) | **0.9139** (4/5) | **0.8959** (4/5) | **0.9721** (4/5) | 0.9723 |
| `m2` | 1.0282 (0/5) | **0.9958** (3/5) | 1.0110 (0/5) | 1.0035 (2/5) | 1.0011 |
| `m4` | **0.9842** (4/5) | **0.9998** (3/5) | 1.0120 (3/5) | **0.9916** (4/5) | 0.9964 |
| `m5` | **0.9836** (5/5) | **0.9888** (5/5) | 1.0172 (1/5) | **0.9886** (3/5) | 0.9805 |
| `m6` | **0.9830** (4/5) | **0.9908** (4/5) | **0.9455** (5/5) | **0.9934** (3/5) | 0.9834 |

### `gb82-sc` UI & text screenshots (10 images, 640×480 to 2940×1912)

| Method | `fast-ssim2` | `butteraugli` 3-norm | `butteraugli` max | `zensim-a` | Same-q bytes |
|---|---:|---:|---:|---:|---:|
| `m0` | **0.9525** (9/10) | **0.9237** (9/10) | **0.9281** (9/10) | **0.9524** (9/10) | 0.9256 |
| `m2` | 1.0417 (0/10) | 1.0049 (4/10) | 1.0175 (3/10) | 1.0339 (0/10) | 1.0080 |
| `m4` | **0.9969** (6/10) | **0.9953** (6/10) | **0.9877** (6/10) | **0.9976** (6/10) | 0.9962 |
| `m5` | **0.9765** (10/10) | **0.9743** (7/10) | **0.9564** (8/10) | **0.9769** (10/10) | 0.9796 |
| `m6` | **0.9810** (9/10) | **0.9764** (7/10) | **0.9642** (9/10) | **0.9871** (7/10) | 0.9867 |

### Key RD takeaways

- **Metric-independent wins:** The compression advantages are not a single-metric artifact — `zenwebp` beats `libwebp 1.6.0` on `m0`, `m4`, `m5`, and `m6` across `fast-ssim2`, `butteraugli` 3-norm, and `zensim-a` simultaneously.
- **`m5` is a standout operating point:** Across all 56 images, `zenwebp m5` saves **1.1–2.4%** on SSIMULACRA2, **1.1–2.6%** on Butteraugli 3-norm, and **1.1–2.3%** on zensim-a while running at `1.11–1.15x` `libwebp m5` wall time. On `gb82-sc` screenshots, `zenwebp m5` matches or beats `libwebp m6` (`0.9953x` SSIMULACRA2, `1.0000x` Butteraugli 3-norm) while encoding faster than `libwebp m6`.
- **`m2` draft tier trade-off:** `m2` sits near `libwebp m2` wall speed (`1.03–1.04x`) and Butteraugli 3-norm parity (`0.996–1.005x`), but trails by `+1.6%` to `+4.2%` on SSIMULACRA2 because perceptual RD extensions only engage at `m3+`.

---

## 2. Lossless Compression (`q75`, `exact=true`, 0-Bit Roundtrip Verified)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/lossless_encode_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/lossless_encode_light.svg">
  <img alt="Lossless VP8L output size delta and relative encode time vs C libwebp 1.6.0 across 62 images" src="charts/lossless_encode_light.svg">
</picture>

Aggregate output size ratios (`zenwebp / libwebp`, `< 1.000` = zenwebp smaller),
62 images across 4 corpora. Every output roundtripped 0-bit pixel-exact through
both `zenwebp` and `libwebp` decoders.

| Method | CID22-512 (41) | CLIC2025 2K (5) | `gb82-sc` (10) | Web/Wikimedia RGBA (6) |
|---|---:|---:|---:|---:|
| `m0` | **0.9838** (-1.6%) | **0.9782** (-2.2%) | **0.4816** (-51.8%) | **0.6223** (-37.8%) |
| `m1` | 1.0005 (+0.1%) | 1.0001 (+0.0%) | 1.0192 (+1.9%) | 1.0003 (+0.0%) |
| `m2` | 1.0003 (+0.0%) | **0.9999** (-0.0%) | 1.0192 (+1.9%) | 1.0003 (+0.0%) |
| `m4` | 1.0003 (+0.0%) | **0.9999** (-0.0%) | 1.0174 (+1.7%) | 1.0003 (+0.0%) |
| `m5` | 1.0001 (+0.0%) | 1.0000 (+0.0%) | 1.0008 (+0.1%) | **0.9996** (-0.0%) |
| `m6` | **0.9983** (-0.2%) | **0.9732** (-2.7%) | **0.9978** (-0.2%) | **0.9996** (-0.0%) |

- **`m0` fast tier:** Smaller on 55/62 images (10/10 `gb82-sc`, 6/6 web RGBA, 5/5 CLIC2025, 34/41 CID22-512) thanks to keeping the row-above match seed, fixed-bits color cache trial, and `P=24` stalled-walk pruning.
- **`m5`/`m6`:** Within `0.0–0.2%` of `libwebp` (or smaller — e.g. `codec_wiki` `-6.5%`, CLIC2025 `m6` `-2.7%`).

---

## 3. Lossy Decode Speed (`zenbench`, 12 Interleaved Rounds)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/decode_speed_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="charts/decode_speed_light.svg">
  <img alt="Decode throughput horizontal bar chart comparing zenwebp 0.5.0 against C libwebp 1.6.0 across 14 lossy and 6 lossless images" src="charts/decode_speed_light.svg">
</picture>

Same `libwebp Q75 m4` WebP bytes decoded into pre-allocated `RGBA8` caller
buffer (`decode_rgba_into` vs `webpx::decode_rgba_into`), 0-bit verified before
timing. **zenwebp is faster on 14/14 images.**

| Image | Dims | `zenwebp` | `libwebp` | `zen/lib` | Delta |
|---|---|---:|---:|---:|---:|
| `sc_4k_wiki` | 3508×2480 | **35.51 ms** (245 MP/s) | 39.05 ms (223 MP/s) | **0.91x** | **-9.1%** |
| `sc_3k_imac` | 2940×1912 | **19.58 ms** (287 MP/s) | 22.92 ms (245 MP/s) | **0.85x** | **-14.6%** |
| `sc_2k_wiki` | 2560×1664 | **8.17 ms** (522 MP/s) | 9.22 ms (462 MP/s) | **0.89x** | **-11.4%** |
| `sc_2k_ui` | 1920×1920 | **6.22 ms** (593 MP/s) | 7.00 ms (527 MP/s) | **0.89x** | **-11.1%** |
| `sc_1k_term` | 1646×1062 | **4.90 ms** (357 MP/s) | 5.67 ms (308 MP/s) | **0.86x** | **-13.6%** |
| `ph_2k_sq` | 2048×2048 | **16.03 ms** (262 MP/s) | 18.53 ms (226 MP/s) | **0.87x** | **-13.5%** |
| `ph_2k_43` | 2048×1536 | **49.37 ms** (64 MP/s) | 58.25 ms (54 MP/s) | **0.85x** | **-15.2%** |
| `ph_2k_32` | 2048×1360 | **13.98 ms** (199 MP/s) | 15.78 ms (177 MP/s) | **0.89x** | **-11.4%** |
| `ph_2k_uw` | 2048×976 | **16.35 ms** (122 MP/s) | 18.93 ms (106 MP/s) | **0.86x** | **-13.6%** |
| `ph_2k_pt` | 1360×2048 | **9.81 ms** (284 MP/s) | 11.14 ms (250 MP/s) | **0.88x** | **-11.9%** |
| `ph_576_baby` | 576×576 | **1.22 ms** (272 MP/s) | 1.33 ms (250 MP/s) | **0.92x** | **-8.3%** |
| `ph_576_city` | 576×576 | **2.47 ms** (134 MP/s) | 2.82 ms (118 MP/s) | **0.88x** | **-12.4%** |
| `ph_576_flowers` | 576×576 | **2.98 ms** (111 MP/s) | 3.41 ms (97 MP/s) | **0.87x** | **-12.6%** |
| `ph_512_cid` | 512×512 | **0.93 ms** (281 MP/s) | 1.00 ms (263 MP/s) | **0.94x** | **-6.4%** |

Allocating `decode_rgba` vs `webpx::decode_rgba` (`sc_4k_wiki` 35.97 vs 59.75 ms,
`sc_2k_wiki` 8.46 vs 10.44 ms, `ph_2k_32` 14.15 vs 16.36 ms, `ph_512_cid` 0.95 vs
1.03 ms) shows an additional `-7.4%` to `-39.8%` advantage because `zenwebp`
decodes straight into its output `Vec<u8>` without an FFI-to-Rust buffer handoff.
The `_into` table above is the apples-to-apples headline.

---

## 4. Lossless Decode Speed (`zenbench`, 16 Interleaved Rounds)

Same `libwebp lossless m4` WebP bytes decoded into pre-allocated `RGBA8` caller
buffer (`decode_rgba_into` vs `webpx::decode_rgba_into`), 0-bit verified before
timing. **zenwebp is faster on 6/6 images.**

| Image | Dims | `zenwebp` | `libwebp` | `zen/lib` | Delta |
|---|---|---:|---:|---:|---:|
| `ph_512_cid` | 512×512 | **2.39 ms** (110 MP/s) | 2.48 ms (106 MP/s) | **0.96x** | **-3.6%** |
| `ph_2k_32` | 2048×1360 | **22.60 ms** (123 MP/s) | 34.57 ms (81 MP/s) | **0.65x** | **-34.6%** |
| `sc_1k_term` | 1646×1062 | **1.42 ms** (1.23 GP/s) | 1.76 ms (994 MP/s) | **0.81x** | **-19.3%** |
| `sc_2k_wiki` | 2560×1664 | **7.63 ms** (558 MP/s) | 8.48 ms (503 MP/s) | **0.90x** | **-10.0%** |
| `sc_3k_imac` | 2940×1912 | **12.77 ms** (440 MP/s) | 15.29 ms (368 MP/s) | **0.84x** | **-16.5%** |
| `sc_4k_wiki` | 3508×2480 | **30.18 ms** (288 MP/s) | 33.50 ms (260 MP/s) | **0.90x** | **-9.9%** |

Allocating `decode_rgba` vs `webpx::decode_rgba`: `ph_512_cid` 2.40 vs 2.51 ms
(`-4.4%`), `sc_2k_wiki` 7.99 vs 9.25 ms (`-13.6%`), `sc_4k_wiki` 32.71 vs
52.54 ms (`-37.7%`).

---

## 5. Lossy Encode Speed (`zenbench`, 12 Interleaved Rounds, Q75 Default Preset)

| Method | `ph_512_cid` (512²) | `ph_2k_32` (2048×1360) | `sc_1k_term` (1646×1062) | `sc_2k_wiki` (2560×1664) |
|---|---:|---:|---:|---:|
| `m0` | 5.59 / 2.99 ms (**1.87x**) | 66.25 / 37.31 ms (**1.78x**) | 31.16 / 17.29 ms (**1.80x**) | 65.81 / 34.38 ms (**1.91x**) |
| `m2` | 4.81 / 4.62 ms (**1.04x**) | 66.64 / 64.63 ms (**1.03x**) | 27.07 / 26.30 ms (**1.03x**) | 55.55 / 53.32 ms (**1.04x**) |
| `m4` | 13.28 / 11.58 ms (**1.15x**) | 169.0 / 151.6 ms (**1.12x**) | 68.22 / 60.89 ms (**1.12x**) | 146.1 / 127.6 ms (**1.15x**) |
| `m5` | 14.10 / 12.36 ms (**1.14x**) | 185.8 / 167.0 ms (**1.11x**) | 76.80 / 68.18 ms (**1.13x**) | 160.1 / 139.2 ms (**1.15x**) |
| `m6` | 24.81 / 17.76 ms (**1.40x**) | 380.0 / 287.4 ms (**1.32x**) | 136.1 / 100.1 ms (**1.36x**) | 248.5 / 173.5 ms (**1.43x**) |

*(Format: `zenwebp / libwebp` wall time and `zen/lib` ratio.)*

---

## 6. Lossless Encode Speed (`zenbench`, Interleaved Rounds, Q75 `exact=true`)

| Method | `ph_512_cid` (512²) | `sc_1k_term` (1646×1062) | `sc_2k_wiki` (2560×1664) |
|---|---:|---:|---:|
| `m0` | **24.47 / 29.60 ms (0.83x)** | 21.44 / 17.30 ms (1.24x) | 69.68 / 56.18 ms (1.24x) |
| `m2` | 128.5 / 97.1 ms (1.32x) | 78.41 / 63.05 ms (1.24x) | 818.6 / 381.7 ms (2.14x) |
| `m4` | 143.7 / 113.2 ms (1.27x) | 77.37 / 63.25 ms (1.22x) | 961.4 / 522.9 ms (1.84x) |
| `m5` | 488.2 / 408.0 ms (1.20x) | 103.6 / 78.7 ms (1.32x) | 1,030 / 809 ms (1.27x) |
| `m6` | 491.8 / 393.9 ms (1.25x) | 103.2 / 60.1 ms (1.72x) | 1,040 / 768 ms (1.35x) |

*(Note: earlier March 2026 docs reported lossless `m6` as `2.6x faster` at `1.01x`
bytes — that was skipped work fixed in issue `#70` on 2026-07-14 when
predictor transform-bits search and independent `do_no_cache` dual-refs were
ported. `m5`/`m6` now match or beat `libwebp` in size at `1.20–1.72x` wall.)*

---

## Reproduce

```sh
# 1. Interleaved speed suites (no -C target-cpu=native)
cargo bench --bench vs_libwebp_zenbench -- --format=llm --rounds=12

# 2. Multi-metric lossy RD sweep (fast-ssim2, butteraugli, zensim 0.2;
#    zensim-a scores above were recorded at 248c3a24 before deferring
#    `target-zensim` out of 0.5.0 pending crates.io zensim 0.3.0)
cargo run --release --example rd_multimetric -- \
  --mode lossy --corpus <png_dir> --methods 0,2,4,5,6 \
  --qs 10,25,35,50,65,75,85,90,95 --out lossy.tsv

# 3. 0-bit verified lossless compression sweep
cargo run --release --example rd_multimetric -- \
  --mode lossless --corpus <png_dir> --methods 0,1,2,4,5,6 --q 75 --out lossless.tsv
```
