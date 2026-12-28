#!/usr/bin/env python3
"""Render light & dark SVG homepage charts from benchmarks/vs_libwebp_2026-12-27.md.

Data is parsed directly from the markdown tables in benchmarks/vs_libwebp_2026-12-27.md
so there are no duplicate hardcoded arrays to drift out of sync. Re-run after
updating the study report:

    ./benchmarks/libwebp-study/run.sh
    python3 benchmarks/render_charts.py

Outputs (theme-matched pairs for GitHub <picture> light/dark embedding):
    benchmarks/charts/encode_{light,dark}.svg
    benchmarks/charts/decode_{light,dark}.svg
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
STUDY_MD = ROOT / "vs_libwebp_2026-12-27.md"
OUT_DIR = ROOT / "charts"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "panel_bg": "#f8fafc",
        "border": "#d0d7de",
        "grid": "#e2e8f0",
        "axis": "#94a3b8",
        "baseline": "#475569",
        "fg": "#0f172a",
        "fg2": "#475569",
        "fg3": "#64748b",
        "zen": "#0f766e",       # Viridian teal
        "zen_soft": "#ccfbf1",
        "lib": "#94a3b8",       # Neutral slate
        "pill_bg": "#ecfdf5",
        "pill_border": "#a7f3d0",
        "win_fg": "#047857",
        "callout_bg": "#f0fdfa",
        "callout_border": "#99f6e4",
        "section_bg": "#f1f5f9",
    },
    "dark": {
        "bg": "#0d1117",
        "panel_bg": "#161b22",
        "border": "#30363d",
        "grid": "#21262d",
        "axis": "#484f58",
        "baseline": "#8b949e",
        "fg": "#e6edf3",
        "fg2": "#9ca3af",
        "fg3": "#8b949e",
        "zen": "#2dd4bf",       # Bright Viridian teal
        "zen_soft": "#134e4a",
        "lib": "#64748b",       # Muted slate
        "pill_bg": "#0b2924",
        "pill_border": "#115e59",
        "win_fg": "#34d399",
        "callout_bg": "#0b2924",
        "callout_border": "#115e59",
        "section_bg": "#1c2128",
    },
}

FONT = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, '
    '"Liberation Sans", "DejaVu Sans", sans-serif'
)


def strip_md(cell: str) -> str:
    return cell.strip().replace("**", "").replace("`", "").strip()


def parse_study(md_path: Path) -> dict:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    lossy_rows: list[dict] = []
    lossless_rows: list[dict] = []
    decode_rows: list[dict] = []
    m5_vs_m4_speedup = None
    m5_vs_m6_speedup = None
    m5_vs_m6_bdrate = None

    section = None
    for line in lines:
        if line.startswith("## Part 1 & 2:"):
            section = "lossy"
            continue
        if line.startswith("### Same-Quality"):
            section = "sameq"
            continue
        if line.startswith("## Part 3 & 5:"):
            section = "decode"
            continue
        if line.startswith("## Part 4:"):
            section = "lossless"
            continue
        if line.startswith("## "):
            section = None
            continue

        m = re.search(
            r"`zen m5`.*?(\d+\.\d+)× faster than `lib m4`.*?(\d+\.\d+)× faster than `lib m6`.*?by \*\*([+-]?\d+\.\d+%)",
            line,
        )
        if m:
            m5_vs_m4_speedup = float(m.group(1))
            m5_vs_m6_speedup = float(m.group(2))
            m5_vs_m6_bdrate = m.group(3)

        if not line.startswith("|") or line.startswith("|---"):
            continue
        cells = [strip_md(c) for c in line.strip().strip("|").split("|")]

        if section == "lossy" and len(cells) >= 13 and cells[0].startswith("m"):
            # Method | zenwebp | libwebp 1.6.0 | Speedup | Faster | SSIM2 | BA3 | BAmax | CVVDP | ZenB | Mean5 | PSNR | Win5
            sp = float(re.search(r"(\d+\.\d+)×", cells[3]).group(1))
            zen_ms = float(re.search(r"(\d+\.\d+)\s*ms", cells[1]).group(1))
            lib_ms = float(re.search(r"(\d+\.\d+)\s*ms", cells[2]).group(1))
            lossy_rows.append(
                {
                    "method": cells[0],
                    "zen_ms": zen_ms,
                    "lib_ms": lib_ms,
                    "speedup": sp,
                    "faster": cells[4],
                    "mean5": cells[10],
                    "ssim2": cells[5],
                    "win5": cells[12],
                }
            )
        elif section == "lossless" and len(cells) >= 7 and cells[0].startswith("VP8L "):
            # Method / Q | zenwebp | libwebp 1.6.0 | Speedup | zen bytes | lib bytes | Size Delta
            sp = float(re.search(r"(\d+\.\d+)×", cells[3]).group(1))
            size_delta = re.search(r"([+-]?\d+\.\d+%)", cells[6]).group(1)
            label = cells[0].replace("VP8L ", "")
            lossless_rows.append(
                {
                    "label": label,
                    "speedup": sp,
                    "size_delta": size_delta,
                }
            )
        elif section == "decode" and len(cells) >= 5 and cells[0].startswith("VP8"):
            # Decode Case | zenwebp | libwebp 1.6.0 | Speedup | Faster
            zm = re.search(r"(\d+\.\d+)\s*MP/s", cells[1])
            lm = re.search(r"(\d+\.\d+)\s*MP/s", cells[2])
            sm = re.search(r"(\d+\.\d+)×", cells[3])
            if zm and lm and sm:
                decode_rows.append(
                    {
                        "case": cells[0],
                        "zen_mps": float(zm.group(1)),
                        "lib_mps": float(lm.group(1)),
                        "speedup": float(sm.group(1)),
                        "faster": cells[4],
                    }
                )

    assert len(lossy_rows) == 7, f"expected 7 lossy rows, got {len(lossy_rows)}"
    assert len(lossless_rows) == 8, f"expected 8 lossless rows, got {len(lossless_rows)}"
    assert len(decode_rows) >= 9, f"expected >=9 decode rows, got {len(decode_rows)}"
    assert m5_vs_m4_speedup is not None and m5_vs_m6_speedup is not None and m5_vs_m6_bdrate is not None

    return {
        "lossy": lossy_rows,
        "lossless": lossless_rows,
        "decode": decode_rows,
        "m5_vs_m4_speedup": m5_vs_m4_speedup,
        "m5_vs_m6_speedup": m5_vs_m6_speedup,
        "m5_vs_m6_bdrate": m5_vs_m6_bdrate,
    }


def svg_header(w: int, h: int, t: dict[str, str], title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{escape(title)}">',
        "<style>",
        f"  text {{ font-family: {FONT}; }}",
        f"  .title {{ font-size: 16px; font-weight: 700; fill: {t['fg']}; }}",
        f"  .sub {{ font-size: 11px; fill: {t['fg2']}; }}",
        f"  .panel-title {{ font-size: 12.5px; font-weight: 700; fill: {t['fg']}; }}",
        f"  .panel-sub {{ font-size: 10px; fill: {t['fg3']}; }}",
        f"  .sec {{ font-size: 10px; font-weight: 700; letter-spacing: 0.4px; fill: {t['fg2']}; }}",
        f"  .lbl {{ font-size: 11px; font-weight: 500; fill: {t['fg']}; }}",
        f"  .lbl-bold {{ font-size: 11px; font-weight: 700; fill: {t['fg']}; }}",
        f"  .tick {{ font-size: 9.5px; fill: {t['fg3']}; }}",
        f"  .val {{ font-size: 10px; font-weight: 600; fill: {t['fg']}; }}",
        f"  .val-muted {{ font-size: 10px; fill: {t['fg2']}; }}",
        f"  .win {{ font-size: 10px; font-weight: 700; fill: {t['win_fg']}; }}",
        f"  .callout {{ font-size: 10.5px; font-weight: 600; fill: {t['fg']}; }}",
        f"  .foot {{ font-size: 9.5px; fill: {t['fg3']}; }}",
        "</style>",
        f'<rect width="{w}" height="{h}" fill="{t["bg"]}" rx="8" stroke="{t["border"]}" stroke-width="1"/>',
        f'<text x="20" y="28" class="title">{escape(title)}</text>',
        f'<text x="20" y="45" class="sub">{escape(subtitle)}</text>',
    ]


def render_encode(theme: str, data: dict) -> str:
    t = THEMES[theme]
    w, h = 940, 444
    out = svg_header(
        w,
        h,
        t,
        "WebP Encode Speed & Quality: zenwebp 0.6.0 vs libwebp 1.6.0",
        "75 public images (78.1 MPix) · single-threaded · shipped runtime SIMD · bars > 1.0× = zenwebp faster",
    )

    # Legend (top-right)
    out.append(f'<rect x="650" y="16" width="12" height="10" rx="2" fill="{t["zen"]}"/>')
    out.append('<text x="667" y="25" class="val">zenwebp 0.6.0</text>')
    out.append(
        f'<line x1="762" y1="15" x2="762" y2="27" stroke="{t["baseline"]}" '
        f'stroke-width="1.5" stroke-dasharray="3,2"/>'
    )
    out.append('<text x="770" y="25" class="val-muted">libwebp 1.6.0 (1.0×)</text>')

    # Two side-by-side panels
    panels = [
        {
            "x": 20,
            "w": 442,
            "title": "Lossy (VP8) Encode — m0 to m6",
            "sub": "q=75 speedup (75/75 faster at every mode) · 7-QP Mean5 BD-rate",
            "max_x": 1.65,
            "ticks": [0.0, 0.5, 1.0, 1.5],
            "kind": "lossy",
        },
        {
            "x": 478,
            "w": 442,
            "title": "Lossless (VP8L) Encode — m0 to m6 + q100",
            "sub": "100% pixel-exact via libwebp decode · total size delta",
            "max_x": 2.50,
            "ticks": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
            "kind": "lossless",
        },
    ]

    panel_y = 62
    panel_h = 312

    for p in panels:
        px, pw = p["x"], p["w"]
        out.append(
            f'<rect x="{px}" y="{panel_y}" width="{pw}" height="{panel_h}" '
            f'rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
        )
        out.append(f'<text x="{px + 14}" y="{panel_y + 22}" class="panel-title">{escape(p["title"])}</text>')
        out.append(f'<text x="{px + 14}" y="{panel_y + 37}" class="panel-sub">{escape(p["sub"])}</text>')

        label_w = 88 if p["kind"] == "lossy" else 74
        right_pad = 128 if p["kind"] == "lossy" else 118
        bx0 = px + 14 + label_w
        bw = pw - 14 - label_w - right_pad
        by_top = panel_y + 52
        by_bot = panel_y + panel_h - 26

        # Grid lines + ticks
        for tk in p["ticks"]:
            tx = bx0 + (tk / p["max_x"]) * bw
            is_one = abs(tk - 1.0) < 1e-6
            stroke = t["baseline"] if is_one else t["grid"]
            sw = "1.5" if is_one else "1"
            dash = ' stroke-dasharray="4,3"' if is_one else ""
            out.append(
                f'<line x1="{tx:.1f}" y1="{by_top}" x2="{tx:.1f}" y2="{by_bot}" '
                f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            lbl = "1.0×" if is_one else (f"{tk:.1f}×" if tk > 0 else "0×")
            out.append(f'<text x="{tx:.1f}" y="{by_bot + 14}" text-anchor="middle" class="tick">{lbl}</text>')

        if p["kind"] == "lossy":
            rows = data["lossy"]
            row_h = (by_bot - by_top) / len(rows)
            bar_h = 18
            for i, r in enumerate(rows):
                cy = by_top + (i + 0.5) * row_h
                bar_y = cy - bar_h / 2
                is_def = "(default)" in r["method"]
                m_lbl = r["method"].replace(" (best)", "")
                cls = "lbl-bold" if is_def else "lbl"
                out.append(
                    f'<text x="{bx0 - 8}" y="{cy + 4:.1f}" text-anchor="end" class="{cls}">{escape(m_lbl)}</text>'
                )
                bar_w = (r["speedup"] / p["max_x"]) * bw
                out.append(
                    f'<rect x="{bx0:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h}" '
                    f'rx="3" fill="{t["zen"]}" opacity="{"1.0" if is_def else "0.88"}"/>'
                )
                # Right-aligned speedup + BD-rate badge
                pill_x = bx0 + bw + 8
                pill_w = right_pad - 18
                out.append(
                    f'<rect x="{pill_x:.1f}" y="{bar_y:.1f}" width="{pill_w:.1f}" height="{bar_h}" '
                    f'rx="4" fill="{t["pill_bg"]}" stroke="{t["pill_border"]}" stroke-width="1"/>'
                )
                txt = f"{r['speedup']:.2f}×  ·  {r['mean5']}"
                out.append(
                    f'<text x="{pill_x + pill_w / 2:.1f}" y="{cy + 3.5:.1f}" '
                    f'text-anchor="middle" class="win">{escape(txt)}</text>'
                )
        else:
            rows = data["lossless"]
            row_h = (by_bot - by_top) / len(rows)
            bar_h = 16
            for i, r in enumerate(rows):
                cy = by_top + (i + 0.5) * row_h
                bar_y = cy - bar_h / 2
                is_def = r["label"] == "m4 q75"
                lbl = "m4 (def)" if is_def else r["label"]
                cls = "lbl-bold" if is_def else "lbl"
                out.append(
                    f'<text x="{bx0 - 8}" y="{cy + 4:.1f}" text-anchor="end" class="{cls}">{escape(lbl)}</text>'
                )
                bar_w = (r["speedup"] / p["max_x"]) * bw
                out.append(
                    f'<rect x="{bx0:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h}" '
                    f'rx="3" fill="{t["zen"]}" opacity="{"1.0" if is_def else "0.88"}"/>'
                )
                pill_x = bx0 + bw + 8
                pill_w = right_pad - 18
                out.append(
                    f'<rect x="{pill_x:.1f}" y="{bar_y:.1f}" width="{pill_w:.1f}" height="{bar_h}" '
                    f'rx="4" fill="{t["pill_bg"]}" stroke="{t["pill_border"]}" stroke-width="1"/>'
                )
                txt = f"{r['speedup']:.2f}×  ·  {r['size_delta']}"
                out.append(
                    f'<text x="{pill_x + pill_w / 2:.1f}" y="{cy + 3.5:.1f}" '
                    f'text-anchor="middle" class="win">{escape(txt)}</text>'
                )

    # Bottom highlight callout bar
    cy = 386
    out.append(
        f'<rect x="20" y="{cy}" width="900" height="28" rx="6" '
        f'fill="{t["callout_bg"]}" stroke="{t["callout_border"]}" stroke-width="1"/>'
    )
    callout = (
        f"Cross-method highlight: zenwebp m5 beats libwebp 1.6.0 m6 quality "
        f"({data['m5_vs_m6_bdrate']} Mean5 BD-rate) at {data['m5_vs_m6_speedup']:.2f}× speed "
        f"— and runs {data['m5_vs_m4_speedup']:.2f}× faster than libwebp m4."
    )
    out.append(f'<text x="470" y="{cy + 18}" text-anchor="middle" class="callout">{escape(callout)}</text>')

    out.append(
        '<text x="20" y="432" class="foot">'
        "Source: benchmarks/vs_libwebp_2026-12-27.md · CMake Release libwebp v1.6.0 (4fa2191) · "
        "Reproduce: ./benchmarks/libwebp-study/run.sh"
        "</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_decode(theme: str, data: dict) -> str:
    t = THEMES[theme]
    # Select the 9 clean non-redundant decode rows (into paths across VP8, VP8+ALPH, VP8L)
    wanted = [
        ("VP8", "VP8 libwebp-enc RGB into", "VP8 RGB (libwebp-enc)"),
        ("VP8", "VP8 libwebp-enc RGBA into", "VP8 RGBA (libwebp-enc)"),
        ("VP8", "VP8 zenwebp-enc RGB into", "VP8 RGB (zenwebp-enc)"),
        ("VP8", "VP8 zenwebp-enc RGBA into", "VP8 RGBA (zenwebp-enc)"),
        ("ALPHA", "VP8+ALPH RGBA into", "VP8+ALPH RGBA (lossy + alpha)"),
        ("VP8L", "VP8L libwebp-enc RGB into", "VP8L RGB (libwebp-enc)"),
        ("VP8L", "VP8L libwebp-enc RGBA into", "VP8L RGBA (libwebp-enc)"),
        ("VP8L", "VP8L zenwebp-enc RGB into", "VP8L RGB (zenwebp-enc)"),
        ("VP8L", "VP8L zenwebp-enc RGBA into", "VP8L RGBA (zenwebp-enc)"),
    ]
    by_case = {r["case"]: r for r in data["decode"]}
    rows = []
    for grp, key, label in wanted:
        r = by_case[key]
        rows.append((grp, label, r["zen_mps"], r["lib_mps"], r["speedup"], r["faster"]))

    w, h = 940, 444
    out = svg_header(
        w,
        h,
        t,
        "WebP Decode Throughput: zenwebp 0.6.0 vs libwebp 1.6.0",
        "75 public images (78.1 MPix) · single-threaded · shipped runtime SIMD · 0 pixel diffs across all 300 streams",
    )

    # Legend
    out.append(f'<rect x="688" y="16" width="12" height="10" rx="2" fill="{t["zen"]}"/>')
    out.append('<text x="705" y="25" class="val">zenwebp 0.6.0</text>')
    out.append(f'<rect x="802" y="16" width="12" height="10" rx="2" fill="{t["lib"]}"/>')
    out.append('<text x="819" y="25" class="val-muted">libwebp 1.6.0</text>')

    panel_x, panel_y, panel_w, panel_h = 20, 62, 900, 344
    out.append(
        f'<rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" '
        f'rx="6" fill="{t["panel_bg"]}" stroke="{t["border"]}" stroke-width="1"/>'
    )

    bx0 = 236
    bw = 540
    max_mps = 350.0
    ticks = [0, 50, 100, 150, 200, 250, 300, 350]
    y_top = panel_y + 18
    y_bot = panel_y + panel_h - 26

    # Grid lines
    for tk in ticks:
        tx = bx0 + (tk / max_mps) * bw
        out.append(
            f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{tx:.1f}" y="{y_bot + 15}" text-anchor="middle" class="tick">{tk} MP/s</text>'
        )

    # Layout rows with subtle group spacing
    cur_y = y_top + 6
    row_step = 30
    group_gap = 12
    prev_grp = None
    pill_x = bx0 + bw + 56
    pill_w = 72

    for grp, label, zen_mps, lib_mps, speedup, faster in rows:
        if prev_grp is not None and grp != prev_grp:
            sep_y = cur_y + 1
            out.append(
                f'<line x1="{panel_x + 14}" y1="{sep_y:.1f}" x2="{panel_x + panel_w - 14}" '
                f'y2="{sep_y:.1f}" stroke="{t["border"]}" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            cur_y += group_gap
        prev_grp = grp

        is_alpha = grp == "ALPHA"
        lbl_cls = "lbl-bold" if is_alpha else "lbl"
        out.append(
            f'<text x="{bx0 - 12}" y="{cur_y + 13:.1f}" text-anchor="end" class="{lbl_cls}">{escape(label)}</text>'
        )

        zen_w = (zen_mps / max_mps) * bw
        lib_w = (lib_mps / max_mps) * bw
        # Top bar: zenwebp
        out.append(
            f'<rect x="{bx0}" y="{cur_y:.1f}" width="{zen_w:.1f}" height="10" rx="2" fill="{t["zen"]}"/>'
        )
        out.append(
            f'<text x="{bx0 + zen_w + 6:.1f}" y="{cur_y + 8.5:.1f}" class="val">{zen_mps:.0f}</text>'
        )
        # Bottom bar: libwebp
        out.append(
            f'<rect x="{bx0}" y="{cur_y + 12:.1f}" width="{lib_w:.1f}" height="9" rx="2" fill="{t["lib"]}"/>'
        )
        out.append(
            f'<text x="{bx0 + lib_w + 6:.1f}" y="{cur_y + 20:.1f}" class="val-muted">{lib_mps:.0f}</text>'
        )

        # Speedup badge
        out.append(
            f'<rect x="{pill_x}" y="{cur_y + 1.5:.1f}" width="{pill_w}" height="18" '
            f'rx="4" fill="{t["pill_bg"]}" stroke="{t["pill_border"]}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{pill_x + pill_w / 2:.1f}" y="{cur_y + 14:.1f}" '
            f'text-anchor="middle" class="win">{speedup:.2f}×</text>'
        )

        cur_y += row_step

    out.append(
        '<text x="20" y="428" class="foot">'
        "Source: benchmarks/vs_libwebp_2026-12-27.md · Throughput in MP/s (higher = faster) · "
        "Reproduce: ./benchmarks/libwebp-study/run.sh"
        "</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = parse_study(STUDY_MD)
    for name, fn in [("encode", render_encode), ("decode", render_decode)]:
        for theme in ("light", "dark"):
            svg = fn(theme, data)
            path = OUT_DIR / f"{name}_{theme}.svg"
            path.write_text(svg, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT.parent)} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
