#!/usr/bin/env python3
"""Render light & dark SVG benchmark charts for zenwebp 0.5.0 vs C libwebp 1.6.0.

Data provenance:
  - Commit: 248c3a24fdaec93a947d2920272be10838a25feb (zenwebp 0.5.0)
  - Peer:   C libwebp 1.6.0 via webpx 0.4.1 (libwebp-sys 0.14.5)
  - Host:   AMD Ryzen 9 5900XT (Zen 3, AVX2+FMA+BMI2), rustc 1.100.1
  - Build:  default release target, runtime SIMD dispatch (no -C target-cpu=native)
  - Tables: benchmarks/vs_libwebp_2026-12-10.md

Outputs (theme-matched pairs for GitHub <picture> light/dark embedding):
  benchmarks/charts/decode_speed_{light,dark}.svg
  benchmarks/charts/lossy_rd_metrics_{light,dark}.svg
  benchmarks/charts/encode_pareto_{light,dark}.svg
  benchmarks/charts/lossless_encode_{light,dark}.svg
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent / "charts"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f8fafc",
        "border": "#d0d7de",
        "grid": "#e2e8f0",
        "axis": "#94a3b8",
        "fg": "#0f172a",
        "fg2": "#475569",
        "fg3": "#64748b",
        "zen": "#0f766e",       # Viridian teal
        "zen_ink": "#ffffff",   # Ink on top of zen bar
        "lib": "#94a3b8",       # Neutral slate
        "lib_line": "#64748b",
        "ssim2": "#0f766e",     # Viridian teal
        "ba_p3": "#d97706",     # Warm amber
        "zensim": "#4f46e5",    # Indigo
        "win_bg": "#ecfdf5",
        "win_fg": "#047857",
        "loss_fg": "#b45309",
    },
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#161b22",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#484f58",
        "fg": "#e6edf3",
        "fg2": "#9ca3af",
        "fg3": "#8b949e",
        "zen": "#2dd4bf",       # Bright Viridian teal
        "zen_ink": "#042f2e",   # Deep teal ink on bright teal bar
        "lib": "#64748b",       # Muted slate
        "lib_line": "#94a3b8",
        "ssim2": "#2dd4bf",     # Bright teal
        "ba_p3": "#fbbf24",     # Bright amber
        "zensim": "#818cf8",    # Bright indigo
        "win_bg": "#0b2924",
        "win_fg": "#34d399",
        "loss_fg": "#fbbf24",
    },
}

FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, "Liberation Sans", "DejaVu Sans", sans-serif'


def svg_header(w: int, h: int, t: dict[str, str], title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
        "<style>",
        f"  text {{ font-family: {FONT}; }}",
        f"  .title {{ font-size: 16px; font-weight: 700; fill: {t['fg']}; }}",
        f"  .sub {{ font-size: 11px; fill: {t['fg2']}; }}",
        f"  .panel-title {{ font-size: 12.5px; font-weight: 600; fill: {t['fg']}; }}",
        f"  .lbl {{ font-size: 11px; fill: {t['fg']}; }}",
        f"  .lbl-muted {{ font-size: 10.5px; fill: {t['fg2']}; }}",
        f"  .tick {{ font-size: 10px; fill: {t['fg3']}; }}",
        f"  .val {{ font-size: 10px; font-weight: 600; fill: {t['fg']}; }}",
        f"  .win {{ font-size: 10px; font-weight: 700; fill: {t['win_fg']}; }}",
        f"  .loss {{ font-size: 10px; font-weight: 600; fill: {t['loss_fg']}; }}",
        f"  .foot {{ font-size: 9.5px; fill: {t['fg3']}; }}",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="{t["bg"]}" rx="8" stroke="{t["border"]}" stroke-width="1"/>',
        f'<text x="20" y="28" class="title">{escape(title)}</text>',
        f'<text x="20" y="45" class="sub">{escape(subtitle)}</text>',
    ]


# ---------------------------------------------------------------------------
# Chart 1: Decode Speed (Lossy 14/14 + Lossless 6/6, horizontal paired bars)
# ---------------------------------------------------------------------------
LOSSY_DECODE = [
    ("sc_2k_ui (1920²)", 592.8, 526.6, -11.1),
    ("sc_2k_wiki (2560×1664)", 521.6, 462.2, -11.4),
    ("sc_1k_term (1646×1062)", 356.7, 308.5, -13.6),
    ("sc_3k_imac (2940×1912)", 287.0, 245.3, -14.6),
    ("ph_2k_pt (1360×2048)", 283.8, 250.0, -11.9),
    ("ph_512_cid (512²)", 280.7, 262.8, -6.4),
    ("ph_576_baby (576²)", 271.8, 250.0, -8.3),
    ("ph_2k_sq (2048²)", 261.7, 226.4, -13.5),
    ("sc_4k_wiki (3508×2480)", 245.0, 222.8, -9.1),
    ("ph_2k_32 (2048×1360)", 199.2, 176.6, -11.4),
    ("ph_576_city (576²)", 134.2, 117.8, -12.4),
    ("ph_2k_uw (2048×976)", 122.3, 105.6, -13.6),
    ("ph_576_flowers (576²)", 111.3, 97.2, -12.6),
    ("ph_2k_43 (2048×1536)", 63.7, 54.0, -15.2),
]

LOSSLESS_DECODE = [
    ("sc_1k_term (1646×1062)", 1230.0, 994.5, -19.3),
    ("sc_2k_wiki (2560×1664)", 558.0, 502.6, -10.0),
    ("sc_3k_imac (2940×1912)", 440.4, 367.7, -16.5),
    ("sc_4k_wiki (3508×2480)", 288.2, 259.7, -9.9),
    ("ph_2k_32 (2048×1360)", 123.2, 80.6, -34.6),
    ("ph_512_cid (512²)", 109.9, 105.7, -3.6),
]


def render_decode_speed(theme: str) -> str:
    t = THEMES[theme]
    w, h = 920, 542
    out = svg_header(
        w,
        h,
        t,
        "Decode Throughput: zenwebp 0.5.0 vs C libwebp 1.6.0",
        "Single-threaded decode_rgba_into (identical bytes, 0-bit pixel-exact, runtime SIMD dispatch) · higher MPix/s is faster",
    )

    out += [
        f'<rect x="652" y="18" width="12" height="12" rx="2" fill="{t["zen"]}"/>',
        f'<text x="669" y="28" class="lbl" font-weight="600">zenwebp 0.5.0</text>',
        f'<rect x="774" y="18" width="12" height="12" rx="2" fill="{t["lib"]}"/>',
        f'<text x="791" y="28" class="lbl-muted">libwebp 1.6.0 (C)</text>',
    ]

    # Left panel: Lossy VP8 (14 images)
    lx, ly, lw, lh = 20, 62, 475, 450
    out.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
    )
    out.append(
        f'<text x="{lx+14}" y="{ly+22}" class="panel-title">Lossy VP8 Decode (Q75 m4) — 14/14 faster (-6% to -15% time)</text>'
    )

    bar_x0 = lx + 148
    bar_w = 246
    max_mp_lossy = 650.0
    row_h = 26.5
    top_y = ly + 36
    axis_y = top_y + len(LOSSY_DECODE) * row_h

    for tick in [0, 200, 400, 600]:
        gx = bar_x0 + (tick / max_mp_lossy) * bar_w
        out.append(
            f'<line x1="{gx:.1f}" y1="{top_y-4}" x2="{gx:.1f}" y2="{axis_y:.1f}" stroke="{t["grid"]}" stroke-width="0.8"/>'
        )
        out.append(
            f'<text x="{gx:.1f}" y="{axis_y + 13:.1f}" text-anchor="middle" class="tick">{tick}</text>'
        )
    out.append(
        f'<text x="{bar_x0 + bar_w/2:.1f}" y="{axis_y + 29:.1f}" text-anchor="middle" class="tick">Throughput (MPix/s)</text>'
    )

    for i, (name, z_mp, l_mp, delta) in enumerate(LOSSY_DECODE):
        ry = top_y + i * row_h
        zw = (z_mp / max_mp_lossy) * bar_w
        lw_bar = (l_mp / max_mp_lossy) * bar_w
        out.append(
            f'<text x="{bar_x0-8}" y="{ry+14:.1f}" text-anchor="end" class="lbl" font-size="10">{escape(name)}</text>'
        )
        out.append(
            f'<rect x="{bar_x0}" y="{ry+2:.1f}" width="{zw:.1f}" height="8.5" rx="2" fill="{t["zen"]}"/>'
        )
        out.append(
            f'<rect x="{bar_x0}" y="{ry+11.5:.1f}" width="{lw_bar:.1f}" height="7.5" rx="2" fill="{t["lib"]}"/>'
        )
        out.append(
            f'<text x="{bar_x0 + zw + 5:.1f}" y="{ry+10.5:.1f}" class="val">{z_mp:.0f}</text>'
        )
        out.append(
            f'<text x="{lx + lw - 12}" y="{ry+13.5:.1f}" text-anchor="end" class="win">{delta:.1f}%</text>'
        )

    # Right panel: Lossless VP8L (6 images)
    rx, ry0, rw, rh = 510, 62, 390, 450
    out.append(
        f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
    )
    out.append(
        f'<text x="{rx+14}" y="{ry0+22}" class="panel-title">Lossless VP8L Decode (m4) — 6/6 faster</text>'
    )

    rbar_x0 = rx + 142
    rbar_w = 172
    max_mp_ll = 1350.0
    r_row_h = 47.0
    r_top_y = ry0 + 44
    r_axis_y = r_top_y + len(LOSSLESS_DECODE) * r_row_h - 6

    for tick in [0, 400, 800, 1200]:
        gx = rbar_x0 + (tick / max_mp_ll) * rbar_w
        out.append(
            f'<line x1="{gx:.1f}" y1="{r_top_y-6}" x2="{gx:.1f}" y2="{r_axis_y:.1f}" stroke="{t["grid"]}" stroke-width="0.8"/>'
        )
        lbl = f"{tick/1000:.1f}G" if tick >= 1000 else str(tick)
        out.append(
            f'<text x="{gx:.1f}" y="{r_axis_y + 14:.1f}" text-anchor="middle" class="tick">{lbl}</text>'
        )
    out.append(
        f'<text x="{rbar_x0 + rbar_w/2:.1f}" y="{r_axis_y + 30:.1f}" text-anchor="middle" class="tick">Throughput (MPix/s)</text>'
    )

    for i, (name, z_mp, l_mp, delta) in enumerate(LOSSLESS_DECODE):
        y = r_top_y + i * r_row_h
        zw = (z_mp / max_mp_ll) * rbar_w
        lw_bar = (l_mp / max_mp_ll) * rbar_w
        out.append(
            f'<text x="{rbar_x0-8}" y="{y+17:.1f}" text-anchor="end" class="lbl" font-size="10">{escape(name)}</text>'
        )
        out.append(
            f'<rect x="{rbar_x0}" y="{y+2:.1f}" width="{zw:.1f}" height="12" rx="2" fill="{t["zen"]}"/>'
        )
        out.append(
            f'<rect x="{rbar_x0}" y="{y+16:.1f}" width="{lw_bar:.1f}" height="10" rx="2" fill="{t["lib"]}"/>'
        )
        z_str = f"{z_mp/1000:.2f}G" if z_mp >= 1000 else f"{z_mp:.0f}"
        out.append(
            f'<text x="{rbar_x0 + zw + 5:.1f}" y="{y+12:.1f}" class="val">{z_str}</text>'
        )
        out.append(
            f'<text x="{rx + rw - 12}" y="{y+23:.1f}" text-anchor="end" class="win">{delta:.1f}%</text>'
        )

    bx, by, bw, bh = rx + 14, ry0 + rh - 82, rw - 28, 68
    out.append(
        f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="5" fill="{t["win_bg"]}" stroke="{t["zen"]}" stroke-width="0.7" stroke-opacity="0.5"/>'
    )
    out.append(
        f'<text x="{bx+12}" y="{by+20}" class="win" font-size="11">20 / 20 fixtures faster than C libwebp 1.6.0</text>'
    )
    out.append(
        f'<text x="{bx+12}" y="{by+37}" class="lbl-muted" font-size="10">Lossy: -6.4% to -15.2% time · Lossless: -3.6% to -34.6%</text>'
    )
    out.append(
        f'<text x="{bx+12}" y="{by+53}" class="lbl-muted" font-size="10">Streaming push_decoder peak RAM: 1.5 MB (vs 34 MB full frame)</text>'
    )

    out.append(
        f'<text x="20" y="{h-11}" class="foot">zenwebp 0.5.0 (248c3a24) · AMD Ryzen 9 5900XT · zenbench interleaved (12 lossy / 16 lossless rounds) · % = wall-time delta vs libwebp</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 2: Multi-Metric Lossy BD-Rate (3 panels: CID22, CLIC2025, gb82-sc)
# ---------------------------------------------------------------------------
LOSSY_BD_PANELS = [
    (
        "CID22-512 Photos (41)",
        [
            ("m0", -9.67, -13.49, -10.05),
            ("m2", +1.58, -0.45, -0.02),
            ("m4", -0.67, -0.06, -0.42),
            ("m5", -1.14, -1.39, -1.16),
            ("m6", -1.00, -0.39, -0.67),
        ],
    ),
    (
        "CLIC2025 2K Photos (5)",
        [
            ("m0", -2.39, -8.61, -2.79),
            ("m2", +2.82, -0.42, +0.35),
            ("m4", -1.58, -0.02, -0.84),
            ("m5", -1.64, -1.12, -1.14),
            ("m6", -1.70, -0.92, -0.66),
        ],
    ),
    (
        "gb82-sc Screenshots (10)",
        [
            ("m0", -4.75, -7.63, -4.76),
            ("m2", +4.17, +0.49, +3.39),
            ("m4", -0.31, -0.47, -0.24),
            ("m5", -2.35, -2.57, -2.31),
            ("m6", -1.90, -2.36, -1.29),
        ],
    ),
]


def render_lossy_rd_metrics(theme: str) -> str:
    t = THEMES[theme]
    w, h = 920, 434
    out = svg_header(
        w,
        h,
        t,
        "Lossy Compression vs C libwebp 1.6.0 — Three Independent Metrics",
        "BD-rate bitrate delta across q = 10..95 (negative = zenwebp produces smaller files at equal perceptual quality)",
    )

    # Dedicated legend row cleanly below subtitle (zero title collision)
    leg = [
        (20, t["ssim2"], "fast-ssim2 (SSIMULACRA2)"),
        (195, t["ba_p3"], "butteraugli 3-norm (pnorm_3)"),
        (385, t["zensim"], "zensim-a (Revision-7 Profile A)"),
    ]
    for lx, col, name in leg:
        out.append(f'<rect x="{lx}" y="57" width="11" height="11" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx+16}" y="66.5" class="lbl" font-size="10.5">{escape(name)}</text>')

    pw = 284
    gap = 14
    py0 = 82
    ph = 318
    xmin, xmax = -15.5, 6.8

    for pi, (ptitle, rows) in enumerate(LOSSY_BD_PANELS):
        px = 20 + pi * (pw + gap)
        out.append(
            f'<rect x="{px}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
        )
        out.append(f'<text x="{px+12}" y="{py0+22}" class="panel-title">{escape(ptitle)}</text>')

        plot_x0 = px + 36
        plot_w = pw - 48
        top_y = py0 + 40
        group_h = 49.0

        def map_x(val: float) -> float:
            return plot_x0 + ((val - xmin) / (xmax - xmin)) * plot_w

        x_zero = map_x(0.0)

        out.append(
            f'<rect x="{plot_x0:.1f}" y="{top_y-4}" width="{x_zero - plot_x0:.1f}" height="{len(rows)*group_h - 4:.1f}" fill="{t["win_bg"]}" opacity="0.45"/>'
        )

        for tick in [-15, -10, -5, 0, 5]:
            gx = map_x(tick)
            is_zero = tick == 0
            stroke = t["axis"] if is_zero else t["grid"]
            sw = "1.3" if is_zero else "0.8"
            dash = ' stroke-dasharray="3,2"' if is_zero else ""
            out.append(
                f'<line x1="{gx:.1f}" y1="{top_y-4}" x2="{gx:.1f}" y2="{top_y + len(rows)*group_h - 4:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            lbl = "0%" if is_zero else f"{tick:+d}%"
            out.append(
                f'<text x="{gx:.1f}" y="{top_y + len(rows)*group_h + 11:.1f}" text-anchor="middle" class="tick">{lbl}</text>'
            )

        out.append(
            f'<text x="{(plot_x0 + x_zero)/2:.1f}" y="{py0+ph-8}" text-anchor="middle" class="win" font-size="9.5">&lt;- zenwebp smaller</text>'
        )
        out.append(
            f'<text x="{(x_zero + plot_x0 + plot_w)/2:.1f}" y="{py0+ph-8}" text-anchor="middle" class="loss" font-size="9.5">larger -&gt;</text>'
        )

        for gi, (m_lbl, ssim2, ba_p3, za) in enumerate(rows):
            gy = top_y + gi * group_h
            if gi > 0:
                out.append(
                    f'<line x1="{px+8}" y1="{gy-4:.1f}" x2="{px+pw-8}" y2="{gy-4:.1f}" stroke="{t["grid"]}" stroke-width="0.6"/>'
                )
            weight = "700" if m_lbl in ("m4", "m5") else "500"
            out.append(
                f'<text x="{plot_x0-7}" y="{gy+22:.1f}" text-anchor="end" class="lbl" font-weight="{weight}">{m_lbl}</text>'
            )

            bars = [(ssim2, t["ssim2"]), (ba_p3, t["ba_p3"]), (za, t["zensim"])]
            for bi, (val, col) in enumerate(bars):
                by = gy + bi * 12.5 + 2
                xv = map_x(val)
                bx = min(x_zero, xv)
                bw = max(1.5, abs(xv - x_zero))
                out.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9.5" rx="1.5" fill="{col}"/>'
                )
                txt = f"{val:+.1f}%"
                if val <= -10.5:
                    out.append(
                        f'<text x="{x_zero + 4:.1f}" y="{by+8.2:.1f}" text-anchor="start" class="win" font-size="9">{txt}</text>'
                    )
                elif val < 0:
                    out.append(
                        f'<text x="{bx - 3.5:.1f}" y="{by+8.2:.1f}" text-anchor="end" class="lbl-muted" font-size="9">{txt}</text>'
                    )
                else:
                    out.append(
                        f'<text x="{bx + bw + 3.5:.1f}" y="{by+8.2:.1f}" text-anchor="start" class="loss" font-size="9">{txt}</text>'
                    )

    out.append(
        f'<text x="20" y="{h-11}" class="foot">zenwebp 0.5.0 (248c3a24) vs C libwebp 1.6.0 · score-only metrics: fast-ssim2 0.9.1, butteraugli 0.9.3 (pnorm_3), zensim-a (Rev-7 Profile A)</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 3: Lossy Encoder Effort Frontier (Time vs BD-rate vs libwebp m4)
# ---------------------------------------------------------------------------
PARETO_PANELS = [
    (
        "Lossy Photos (CID22-512, 41 images)",
        [
            ("m0", 0.459, +18.74),
            ("m2", 0.427, +5.66),
            ("m4", 1.131, -0.67),
            ("m5", 1.222, -2.76),
            ("m6", 2.318, -4.88),
        ],
        [
            ("m0", 0.252, +31.30),
            ("m2", 0.412, +4.00),
            ("m4", 1.000, 0.00),
            ("m5", 1.084, -1.63),
            ("m6", 1.705, -3.92),
        ],
        # Hand-verified zero-overlap (dx, dy, anchor, draw_leader)
        {
            ("zen", "m0"): (9, 3, "start", False),
            ("zen", "m2"): (9, -5, "start", False),
            ("zen", "m4"): (12, -16, "start", True),
            ("zen", "m5"): (-12, 22, "end", True),
            ("zen", "m6"): (8, -16, "end", True),
            ("lib", "m0"): (9, 4, "start", False),
            ("lib", "m2"): (-9, 11, "end", False),
            ("lib", "m4"): (-9, 10, "end", False),
            ("lib", "m5"): (-12, -16, "end", True),
            ("lib", "m6"): (0, 15, "middle", False),
        },
        (-9.0, 35.0),
    ),
    (
        "Lossy Screenshots (gb82-sc, 10 images)",
        [
            ("m0", 0.514, +28.93),
            ("m2", 0.440, +7.53),
            ("m4", 1.133, -0.31),
            ("m5", 1.258, -2.20),
            ("m6", 2.087, -3.62),
        ],
        [
            ("m0", 0.277, +34.92),
            ("m2", 0.425, +3.59),
            ("m4", 1.000, 0.00),
            ("m5", 1.105, +0.17),
            ("m6", 1.495, -1.68),
        ],
        {
            ("zen", "m0"): (9, 3, "start", False),
            ("zen", "m2"): (9, -4, "start", False),
            ("zen", "m4"): (14, -16, "start", True),
            ("zen", "m5"): (-8, 22, "end", True),
            ("zen", "m6"): (8, -16, "end", True),
            ("lib", "m0"): (9, 4, "start", False),
            ("lib", "m2"): (-9, 11, "end", False),
            ("lib", "m4"): (-9, 11, "end", False),
            ("lib", "m5"): (-10, -16, "end", True),
            ("lib", "m6"): (0, 15, "middle", False),
        },
        (-8.0, 38.0),
    ),
]


def render_encode_pareto(theme: str) -> str:
    t = THEMES[theme]
    w, h = 920, 400
    out = svg_header(
        w,
        h,
        t,
        "Lossy Encoder Effort Frontier: Time vs Compression (m0 to m6)",
        "Relative to C libwebp 1.6.0 m4 = (1.0x time, 0% size) · lower-left is better · zenwebp m6 extends WebP Pareto frontier",
    )

    out += [
        f'<line x1="635" y1="24" x2="657" y2="24" stroke="{t["zen"]}" stroke-width="2.5"/>',
        f'<circle cx="646" cy="24" r="4" fill="{t["zen"]}"/>',
        f'<text x="664" y="28" class="lbl" font-weight="600">zenwebp 0.5.0</text>',
        f'<line x1="766" y1="24" x2="788" y2="24" stroke="{t["lib_line"]}" stroke-width="2" stroke-dasharray="4,3"/>',
        f'<rect x="773.5" y="20.5" width="7" height="7" fill="{t["lib_line"]}"/>',
        f'<text x="795" y="28" class="lbl-muted">libwebp 1.6.0</text>',
    ]

    pw = 432
    gap = 16
    py0 = 62
    ph = 304

    for pi, (ptitle, zen_pts, lib_pts, offsets, (ymin, ymax)) in enumerate(PARETO_PANELS):
        px = 20 + pi * (pw + gap)
        out.append(
            f'<rect x="{px}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
        )
        out.append(f'<text x="{px+14}" y="{py0+22}" class="panel-title">{escape(ptitle)}</text>')

        x0, x1 = px + 56, px + pw - 22
        y0, y1 = py0 + 36, py0 + ph - 40
        log_min, log_max = math.log(0.20), math.log(2.85)

        def mx(v: float) -> float:
            return x0 + ((math.log(v) - log_min) / (log_max - log_min)) * (x1 - x0)

        def my(v: float) -> float:
            return y1 - ((v - ymin) / (ymax - ymin)) * (y1 - y0)

        for yv in [-5, 0, 5, 10, 15, 20, 25, 30, 35]:
            if ymin <= yv <= ymax:
                yy = my(yv)
                is_zero = yv == 0
                stroke = t["axis"] if is_zero else t["grid"]
                sw = "1.2" if is_zero else "0.7"
                dash = ' stroke-dasharray="3,2"' if is_zero else ""
                out.append(
                    f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
                )
                lbl = "0%" if is_zero else f"{yv:+d}%"
                out.append(
                    f'<text x="{x0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{lbl}</text>'
                )

        for xv in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]:
            xx = mx(xv)
            is_one = abs(xv - 1.0) < 1e-6
            stroke = t["axis"] if is_one else t["grid"]
            sw = "1.2" if is_one else "0.7"
            dash = ' stroke-dasharray="3,2"' if is_one else ""
            out.append(
                f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            lbl = "1x" if is_one else f"{xv:g}x"
            out.append(
                f'<text x="{xx:.1f}" y="{y1+14}" text-anchor="middle" class="tick">{lbl}</text>'
            )

        out.append(
            f'<text x="{(x0+x1)/2:.1f}" y="{py0+ph-8}" text-anchor="middle" class="lbl-muted" font-size="10">Relative encode time vs libwebp m4 (log scale)</text>'
        )
        out.append(
            f'<text transform="rotate(-90)" x="{-(y0+y1)/2:.1f}" y="{px+15}" text-anchor="middle" class="lbl-muted" font-size="10">SSIMULACRA2 BD-rate vs libwebp m4</text>'
        )

        lcoords = [(mx(rt), my(bd)) for _, rt, bd in lib_pts]
        out.append(
            f'<polyline fill="none" stroke="{t["lib_line"]}" stroke-width="1.8" stroke-dasharray="5,3" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in lcoords)
            + '"/>'
        )
        zcoords = [(mx(rt), my(bd)) for _, rt, bd in zen_pts]
        out.append(
            f'<polyline fill="none" stroke="{t["zen"]}" stroke-width="2.4" points="'
            + " ".join(f"{x:.1f},{y:.1f}" for x, y in zcoords)
            + '"/>'
        )

        for (m, _, _), (cx, cy) in zip(lib_pts, lcoords):
            out.append(
                f'<rect x="{cx-3.5:.1f}" y="{cy-3.5:.1f}" width="7" height="7" fill="{t["lib_line"]}" stroke="{t["panel_bg"]}" stroke-width="1"/>'
            )
            dx, dy, anc, leader = offsets[("lib", m)]
            if leader:
                out.append(
                    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+dx*0.7:.1f}" y2="{cy+dy*0.7:.1f}" stroke="{t["lib_line"]}" stroke-width="0.7" opacity="0.7"/>'
                )
            out.append(
                f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" class="lbl-muted" font-size="9.5">{m}</text>'
            )

        for (m, _, bd), (cx, cy) in zip(zen_pts, zcoords):
            out.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{t["zen"]}" stroke="{t["panel_bg"]}" stroke-width="1.2"/>'
            )
            dx, dy, anc, leader = offsets[("zen", m)]
            if leader:
                out.append(
                    f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+dx*0.7:.1f}" y2="{cy+dy*0.7:.1f}" stroke="{t["zen"]}" stroke-width="0.8" opacity="0.7"/>'
                )
            txt = f"{m} ({bd:+.1f}%)" if m in ("m5", "m6") else m
            out.append(
                f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" class="win" font-size="10">{txt}</text>'
            )

    out.append(
        f'<text x="20" y="{h-11}" class="foot">Takeaway: on lossy, m2 dominates m0 in both speed and size; m5-m6 extend the frontier past libwebp m6 (especially on screenshots).</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Chart 4: Lossless Compression vs libwebp (4 corpora, m0 / m4 / m6 + speed)
# ---------------------------------------------------------------------------
LOSSLESS_DATA = [
    ("gb82-sc screenshots (10)", -51.84, +1.74, +0.08, -0.22),
    ("Web/Wikimedia RGBA (6)", -37.77, +0.03, -0.04, -0.04),
    ("CLIC2025 2K photos (5)", -2.18, -0.01, +0.00, -2.68),
    ("CID22-512 photos (41)", -1.62, +0.03, +0.01, -0.17),
]

LOSSLESS_SPEED = [
    ("ph_512 m0 (fast)", 24.5, 29.6, 0.83),
    ("sc_1k m0 (fast)", 21.4, 17.3, 1.24),
    ("sc_2k m0 (fast)", 69.7, 56.2, 1.24),
    ("ph_512 m4 (default)", 143.7, 113.2, 1.27),
    ("sc_1k m4 (default)", 77.4, 63.3, 1.22),
    ("ph_512 m5", 488.2, 408.0, 1.20),
    ("ph_512 m6 (best)", 491.8, 393.9, 1.25),
    ("sc_2k m6 (best)", 1040.0, 767.7, 1.35),
]


def render_lossless_encode(theme: str) -> str:
    t = THEMES[theme]
    w, h = 920, 360
    out = svg_header(
        w,
        h,
        t,
        "Lossless VP8L Encode: Compression & Speed vs C libwebp 1.6.0",
        "62 images verified 0-bit pixel-exact through both decoders (q75, exact=true) · m0 cuts screenshot size by 38-52%",
    )

    lx, ly, lw, lh = 20, 62, 465, 264
    out.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
    )
    out.append(
        f'<text x="{lx+14}" y="{ly+22}" class="panel-title">Output Size Delta vs libwebp (% — negative is smaller)</text>'
    )

    out += [
        f'<rect x="{lx+14}" y="{ly+32}" width="10" height="10" rx="2" fill="{t["zen"]}"/>',
        f'<text x="{lx+28}" y="{ly+40.5}" class="lbl" font-size="10">m0 (fast)</text>',
        f'<rect x="{lx+94}" y="{ly+32}" width="10" height="10" rx="2" fill="{t["ba_p3"]}"/>',
        f'<text x="{lx+108}" y="{ly+40.5}" class="lbl" font-size="10">m4 (default)</text>',
        f'<rect x="{lx+190}" y="{ly+32}" width="10" height="10" rx="2" fill="{t["zensim"]}"/>',
        f'<text x="{lx+204}" y="{ly+40.5}" class="lbl" font-size="10">m6 (best)</text>',
    ]

    px0 = lx + 162
    pw = 285
    xmin, xmax = -58.0, 8.0
    top_y = ly + 56
    grp_h = 46.0

    def map_x(val: float) -> float:
        return px0 + ((val - xmin) / (xmax - xmin)) * pw

    xz = map_x(0.0)
    out.append(
        f'<rect x="{px0:.1f}" y="{top_y-4}" width="{xz - px0:.1f}" height="{len(LOSSLESS_DATA)*grp_h - 4:.1f}" fill="{t["win_bg"]}" opacity="0.45"/>'
    )

    for tick in [-50, -40, -30, -20, -10, 0]:
        gx = map_x(tick)
        is_z = tick == 0
        out.append(
            f'<line x1="{gx:.1f}" y1="{top_y-4}" x2="{gx:.1f}" y2="{top_y + len(LOSSLESS_DATA)*grp_h - 4:.1f}" stroke="{t["axis"] if is_z else t["grid"]}" stroke-width="{"1.2" if is_z else "0.7"}"{" stroke-dasharray=\"3,2\"" if is_z else ""}/>'
        )
        out.append(
            f'<text x="{gx:.1f}" y="{top_y + len(LOSSLESS_DATA)*grp_h + 10:.1f}" text-anchor="middle" class="tick">{"0%" if is_z else f"{tick}%"}</text>'
        )

    for i, (cname, m0, m4, _m5, m6) in enumerate(LOSSLESS_DATA):
        gy = top_y + i * grp_h
        if i > 0:
            out.append(
                f'<line x1="{lx+10}" y1="{gy-4:.1f}" x2="{lx+lw-10}" y2="{gy-4:.1f}" stroke="{t["grid"]}" stroke-width="0.6"/>'
            )
        out.append(
            f'<text x="{px0-8}" y="{gy+21:.1f}" text-anchor="end" class="lbl" font-size="10">{escape(cname)}</text>'
        )
        for bi, (val, col) in enumerate([(m0, t["zen"]), (m4, t["ba_p3"]), (m6, t["zensim"])]):
            by = gy + bi * 12.0 + 1
            xv = map_x(val)
            bx = min(xz, xv)
            bw = max(1.8, abs(xv - xz))
            out.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="9" rx="1.5" fill="{col}"/>'
            )
            txt = f"{val:+.1f}%" if abs(val) >= 0.05 else "0.0%"
            if val <= -25.0:
                out.append(
                    f'<text x="{bx + 5:.1f}" y="{by+7.8:.1f}" text-anchor="start" fill="{t["zen_ink"]}" font-size="9" font-weight="700">{txt}</text>'
                )
            elif val < -0.05:
                out.append(
                    f'<text x="{bx - 4:.1f}" y="{by+7.8:.1f}" text-anchor="end" class="win" font-size="9">{txt}</text>'
                )
            else:
                cls = "loss" if val >= 0.5 else "lbl-muted"
                out.append(
                    f'<text x="{bx + bw + 4:.1f}" y="{by+7.8:.1f}" text-anchor="start" class="{cls}" font-size="9">{txt}</text>'
                )

    rx, ry0, rw, rh = 500, 62, 400, 264
    out.append(
        f'<rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>'
    )
    out.append(
        f'<text x="{rx+14}" y="{ry0+22}" class="panel-title">Encode Wall Ratio vs libwebp (1.0x = parity)</text>'
    )

    rpx0 = rx + 132
    rpw = 220
    rmax = 1.60
    rtop = ry0 + 40
    rstep = 25.0

    def rmx(v: float) -> float:
        return rpx0 + (v / rmax) * rpw

    x1 = rmx(1.0)
    out.append(
        f'<rect x="{rpx0:.1f}" y="{rtop-4}" width="{x1 - rpx0:.1f}" height="{len(LOSSLESS_SPEED)*rstep - 2:.1f}" fill="{t["win_bg"]}" opacity="0.45"/>'
    )
    for tick in [0.0, 0.5, 1.0, 1.5]:
        gx = rmx(tick)
        is_one = abs(tick - 1.0) < 1e-6
        out.append(
            f'<line x1="{gx:.1f}" y1="{rtop-4}" x2="{gx:.1f}" y2="{rtop + len(LOSSLESS_SPEED)*rstep - 2:.1f}" stroke="{t["axis"] if is_one else t["grid"]}" stroke-width="{"1.2" if is_one else "0.7"}"{" stroke-dasharray=\"3,2\"" if is_one else ""}/>'
        )
        out.append(
            f'<text x="{gx:.1f}" y="{rtop + len(LOSSLESS_SPEED)*rstep + 11:.1f}" text-anchor="middle" class="tick">{tick:g}x</text>'
        )

    for i, (lbl, _z_ms, _l_ms, ratio) in enumerate(LOSSLESS_SPEED):
        y = rtop + i * rstep
        bw = (ratio / rmax) * rpw
        col = t["zen"] if ratio <= 1.0 else t["lib"]
        out.append(
            f'<text x="{rpx0-8}" y="{y+12:.1f}" text-anchor="end" class="lbl" font-size="10">{escape(lbl)}</text>'
        )
        out.append(
            f'<rect x="{rpx0}" y="{y+2:.1f}" width="{bw:.1f}" height="13" rx="2" fill="{col}"/>'
        )
        cls = "win" if ratio <= 1.0 else "val"
        out.append(
            f'<text x="{rpx0 + bw + 5:.1f}" y="{y+12:.1f}" class="{cls}" font-size="10">{ratio:.2f}x</text>'
        )

    out.append(
        f'<text x="20" y="{h-11}" class="foot">zenwebp 0.5.0 (248c3a24) · Note: sc_2k_wiki m2/m4 are 2.14x/1.84x (full table in benchmarks/vs_libwebp_2026-12-10.md); m5/m6 match or beat size at 1.20-1.72x.</text>'
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    charts = [
        ("decode_speed", render_decode_speed),
        ("lossy_rd_metrics", render_lossy_rd_metrics),
        ("encode_pareto", render_encode_pareto),
        ("lossless_encode", render_lossless_encode),
    ]
    for name, fn in charts:
        for theme in ("light", "dark"):
            path = OUT_DIR / f"{name}_{theme}.svg"
            svg = fn(theme)
            path.write_text(svg, encoding="utf-8")
            print(f"wrote {path} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
