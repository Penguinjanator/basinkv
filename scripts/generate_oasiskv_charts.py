#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures for OasisKV using Python stdlib only.

All numbers are strictly grounded in `docs/summaries/benchmark-track-a-oasiskv.md`
(sections 8.5, 8.8, 8.11, 8.13, 8.14, 8.15, 8.16, and 8.17). Zero external dependencies.

Usage:
    python3 scripts/generate_oasiskv_charts.py
    python3 scripts/generate_oasiskv_charts.py --out-dir docs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape


# Colorblind-safe Okabe-Ito / publication palette on light background
PALETTE = {
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
    "grid": "#E2E8F0",
    "axis": "#94A3B8",
    "ink": "#0F172A",
    "muted": "#475569",
    "subtle": "#64748B",
    "bf16": "#64748B",      # Unmodified Stock / BF16 KV (slate)
    "fp8": "#94A3B8",       # Unmodified FP8 KV (light slate)
    "v2": "#0072B2",        # OasisKV INT8 / v2 (deep blue)
    "v2_mtp": "#009E73",    # OasisKV v2 + MTP (emerald teal)
    "wht_v3": "#D55E00",    # OasisKV WHT-INT4 / v3 + MTP (vermilion highlight)
    "ram": "#009E73",       # RAM tier
    "nvme_int8": "#0072B2", # NVMe INT8
    "nvme_wht": "#D55E00",  # NVMe WHT-INT4
    "oom": "#B91C1C",       # OOM / ceiling alert red
    "badge_bg": "#FFF7ED",
    "badge_bd": "#FDBA74",
    "teal_bg": "#ECFDF5",
    "teal_bd": "#6EE7B7",
}

FONT_SANS = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "Helvetica, Arial, sans-serif"
)
FONT_MONO = "'JetBrains Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace"


def _t(
    x: float,
    y: float,
    text: str,
    *,
    size: float = 12,
    weight: str = "400",
    fill: str = PALETTE["ink"],
    anchor: str = "start",
    font: str = FONT_SANS,
    rotate: float | None = None,
) -> str:
    tr = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{escape(font)}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}"{tr}>{escape(text)}</text>'
    )


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = "none",
    stroke: str = "none",
    stroke_width: float = 1.0,
    rx: float = 0.0,
    dash: str | None = None,
    opacity: float | None = None,
) -> str:
    parts = [
        f'x="{x:.1f}"',
        f'y="{y:.1f}"',
        f'width="{max(0.0, w):.1f}"',
        f'height="{max(0.0, h):.1f}"',
        f'fill="{fill}"',
    ]
    if stroke != "none":
        parts.append(f'stroke="{stroke}" stroke-width="{stroke_width}"')
    if rx > 0:
        parts.append(f'rx="{rx:.1f}"')
    if dash:
        parts.append(f'stroke-dasharray="{dash}"')
    if opacity is not None:
        parts.append(f'fill-opacity="{opacity:.2f}"')
    return f"<rect {' '.join(parts)} />"


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = PALETTE["axis"],
    stroke_width: float = 1.0,
    dash: str | None = None,
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}"{d} />'
    )


def _svg_wrap(width: int, height: int, title: str, body: Sequence[str]) -> str:
    inner = "\n  ".join(body)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">\n'
        f"  <title>{escape(title)}</title>\n"
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{PALETTE["bg"]}" />\n'
        f"  {inner}\n"
        f"</svg>\n"
    )


# =============================================================================
# Figure 1: SGLang Multi-User Throughput on Qwen3.8-27B BF16 (A100-80GB)
# =============================================================================
def build_fig1_sglang_throughput() -> str:
    W, H = 1080, 520
    el: list[str] = []

    # Title & subtitle
    el.append(_t(36, 36, "SGLang Multi-User Serving Throughput on Qwen3.8-27B BF16 (1× A100-80GB)", size=18, weight="700"))
    el.append(
        _t(
            36,
            56,
            "64K context/request, CUDA Graphs ON, W=2048, C=8, 100% passkey retrieval (16/16 at 1.024M active tokens)",
            size=12,
            fill=PALETTE["muted"],
        )
    )

    # Legend strip
    legend_items = [
        ("Unmodified BF16 KV", PALETTE["bf16"]),
        ("Unmodified FP8 KV", PALETTE["fp8"]),
        ("BasinKV v2 (No MTP)", PALETTE["v2"]),
        ("BasinKV v2 + MTP", PALETTE["v2_mtp"]),
        ("BasinKV v3 + MTP (All 4 Fast-Paths)", PALETTE["wht_v3"]),
    ]
    lx = 36.0
    ly = 74.0
    for label, color in legend_items:
        el.append(_rect(lx, ly, 12, 12, fill=color, rx=2))
        el.append(_t(lx + 17, ly + 10.5, label, size=11.5, weight="500", fill=PALETTE["ink"]))
        lx += 17 + len(label) * 6.5 + 18

    # Panel A (Left): Multi-User Scaling across B=1, 4, 8, 16 x 64K (consistent no-MTP unmodified baselines!)
    px, py, pw, ph = 78.0, 114.0, 610.0, 326.0
    el.append(_rect(px, py, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
    el.append(_t(px + 12, py - 10, "A. Aggregate Decode Throughput vs. Concurrent Batch (64K/req, no-MTP baselines)", size=12.5, weight="700"))

    ymax = 640.0
    yticks = [0, 100, 200, 300, 400, 500, 600]
    for tick in yticks:
        y = py + ph - (tick / ymax) * ph
        el.append(_line(px, y, px + pw, y, stroke=PALETTE["grid"], stroke_width=1))
        el.append(_t(px - 10, y + 4, f"{tick}", size=11, fill=PALETTE["muted"], anchor="end"))
    el.append(_t(24, py + ph / 2, "Aggregate Throughput (tok/s)", size=12, weight="600", fill=PALETTE["muted"], anchor="middle", rotate=-90))

    # Data strictly from §8.5B/§8.5D, §8.8 (B=1..8 & B=16 no-MTP baseline caps), and §8.14 (B=16 v3+MTP)
    groups = [
        ("B=1 × 64K", "64K active", [
            ("bf16", 27.5, False),
            ("fp8", 28.1, False),
            ("v2", 28.2, False),
            ("v2_mtp", 46.4, False),
        ]),
        ("B=4 × 64K", "256K active", [
            ("bf16", 50.2, False),
            ("fp8", 97.0, False),
            ("v2", 99.2, False),
            ("v2_mtp", 170.0, False),
        ]),
        ("B=8 × 64K", "512K active", [
            ("bf16", 65.5, False),
            ("fp8", 96.6, False),
            ("v2", 181.9, False),
            ("v2_mtp", 323.5, False),
        ]),
        ("B=16 × 64K", "1.024M active", [
            ("bf16", 65.5, True),   # No-MTP BF16 cap (~65 t/s, Table 6)
            ("fp8", 97.0, True),    # No-MTP FP8 cap (~97 t/s, Table 6)
            ("v2", 299.2, False),
            ("v2_mtp", 359.8, False),
            ("wht_v3", 581.4, False),
        ]),
    ]

    group_w = pw / len(groups)
    for gi, (glabel, gsub, bars) in enumerate(groups):
        gx0 = px + gi * group_w
        if gi > 0:
            el.append(_line(gx0, py, gx0, py + ph, stroke=PALETTE["grid"], dash="3,3"))
        n = len(bars)
        bar_w = 22.0
        gap = 5.0
        total_w = n * bar_w + (n - 1) * gap
        bx0 = gx0 + (group_w - total_w) / 2.0

        for bi, (key, val, is_oom) in enumerate(bars):
            bx = bx0 + bi * (bar_w + gap)
            bh = (val / ymax) * ph
            by = py + ph - bh
            if is_oom:
                el.append(
                    _rect(
                        bx, by, bar_w, bh,
                        fill=PALETTE[key], stroke=PALETTE["oom"], stroke_width=1.4,
                        rx=2, dash="3,2", opacity=0.45,
                    )
                )
                # Cap marker tag
                el.append(_t(bx + bar_w / 2, by - 5, "cap", size=8.5, weight="700", fill=PALETTE["oom"], anchor="middle"))
            else:
                el.append(_rect(bx, by, bar_w, bh, fill=PALETTE[key], rx=2.5))
                # Value label on top (stagger cleanly for tiny B=1 bars)
                lbl = f"{val:.1f}" if val >= 100 or key in ("wht_v3", "v2_mtp") else f"{val:.0f}"
                if gi == 0 and bi in (0, 2):
                    ly_off = by - 5
                elif gi == 0 and bi == 1:
                    ly_off = by - 16
                else:
                    ly_off = by - 5
                el.append(
                    _t(
                        bx + bar_w / 2,
                        ly_off,
                        lbl,
                        size=9.5 if key != "wht_v3" else 10.5,
                        weight="700" if key == "wht_v3" else "600",
                        fill=PALETTE["wht_v3"] if key == "wht_v3" else PALETTE["ink"],
                        anchor="middle",
                    )
                )

        # Highlight badge on 581.4 peak (consistent with Panel A no-MTP FP8 cap 97.0 -> 6.0x)
        if gi == 3:
            peak_x = bx0 + 4 * (bar_w + gap) + bar_w / 2
            peak_y = py + ph - (581.4 / ymax) * ph
            el.append(_rect(peak_x - 152, peak_y - 22, 128, 22, fill=PALETTE["badge_bg"], stroke=PALETTE["badge_bd"], rx=4))
            el.append(_t(peak_x - 88, peak_y - 7.5, "6.0× FP8 cap / +61.6%", size=9.2, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))

        # X-axis labels
        el.append(_t(gx0 + group_w / 2, py + ph + 19, glabel, size=11.5, weight="700", anchor="middle"))
        el.append(_t(gx0 + group_w / 2, py + ph + 34, gsub, size=10, fill=PALETTE["subtle"], anchor="middle"))

    el.append(_line(px, py + ph, px + pw, py + ph, stroke=PALETTE["axis"], stroke_width=1.2))

    # Panel B (Right): 1.024M Active Token Breakdown vs MTP-Enabled OOM Ceilings (§8.14)
    rx, ry, rw, rh = 724.0, 114.0, 322.0, 186.0
    el.append(_rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
    el.append(_t(rx + 12, ry - 10, "B. 1.024M Tokens vs. Stock MTP, lower load", size=12.5, weight="700"))

    b_rows = [
        ("BF16+MTP (low load)", 38.1, PALETTE["bf16"], "38.1 t/s (cap. 15.3×)", True),
        ("FP8+MTP (low load)", 64.6, PALETTE["fp8"], "64.6 t/s (cap. 9.0×)", True),
        ("BasinKV v2", 299.2, PALETTE["v2"], "299.2 t/s", False),
        ("BasinKV v2 + MTP", 359.8, PALETTE["v2_mtp"], "359.8 t/s", False),
        ("BasinKV v3 + MTP", 581.4, PALETTE["wht_v3"], "581.4 t/s", False),
    ]
    bar_x0 = rx + 132
    bar_max_w = 118.0
    row_h = 31.0
    for idx, (label, val, col, vtxt, oom) in enumerate(b_rows):
        by = ry + 18 + idx * row_h
        bw = (val / 600.0) * bar_max_w
        el.append(_t(bar_x0 - 8, by + 13, label, size=9.8, weight="700" if idx == 4 else "500", fill=PALETTE["ink"], anchor="end"))
        if oom:
            el.append(_rect(bar_x0, by + 2, bw, 16, fill=col, stroke=PALETTE["oom"], stroke_width=1.2, dash="3,2", rx=2, opacity=0.45))
        else:
            el.append(_rect(bar_x0, by + 2, bw, 16, fill=col, rx=2.5))
        el.append(
            _t(
                bar_x0 + bw + 6,
                by + 13.5,
                vtxt,
                size=10,
                weight="700" if idx == 4 else "600",
                fill=PALETTE["oom"] if oom else (PALETTE["wht_v3"] if idx == 4 else PALETTE["ink"]),
            )
        )

    # Panel C (Bottom-Right): Bounded-KV Single-Request v3+MTP Sweep (32K -> 128K)
    cx, cy, cw, ch = 724.0, 326.0, 322.0, 114.0
    el.append(_rect(cx, cy, cw, ch, fill=PALETTE["teal_bg"], stroke=PALETTE["teal_bd"], rx=6))
    el.append(_t(cx + 12, cy + 20, "C. BasinKV v3 + MTP, single user, 32K to 128K", size=12, weight="700", fill="#065F46"))
    el.append(_t(cx + 12, cy + 37, "Runs 128K + MTP where stock and v2+MTP OOM:", size=10.5, fill="#047857"))

    cols_c = [
        ("32K", "51.3 t/s", "5/5 RULER", "18.1 GB free"),
        ("64K", "50.8 t/s", "4/5 RULER", "18.1 GB free"),
        ("128K", "49.6 t/s", "5/5 RULER", "19.8 GB free"),
    ]
    for ci, (clen, cspd, crul, cvram) in enumerate(cols_c):
        bx = cx + 12 + ci * 102
        el.append(_rect(bx, cy + 47, 94, 56, fill="#FFFFFF", stroke=PALETTE["teal_bd"], rx=4))
        el.append(_t(bx + 47, cy + 62, clen, size=10.5, weight="700", fill="#065F46", anchor="middle"))
        el.append(_t(bx + 47, cy + 78, cspd, size=12.5, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))
        el.append(_t(bx + 47, cy + 93, f"{crul} · {cvram.split()[0]}G", size=9, fill=PALETTE["muted"], anchor="middle"))

    # Footer caption
    el.append(
        _t(
            36,
            H - 16,
            "SGLang (commit a3f0bff5), Qwen3.8-27B BF16, 1x A100-80GB. v3 = Draft Ring + Lazy Slabs + Streaming Prefill + SphereIndex INT4.",
            size=9.5,
            fill=PALETTE["subtle"],
        )
    )
    return _svg_wrap(W, H, "SGLang Multi-User Throughput on Qwen3.8-27B BF16 A100", el)


# =============================================================================
# Figure 2: llama.cpp Decode Scaling 0..256K Across 3 Models
# =============================================================================
def build_fig2_llamacpp_scaling() -> str:
    W, H = 1120, 440
    el: list[str] = []

    el.append(_t(36, 36, "llama.cpp Decode Throughput vs. Context Depth, Pure & Hybrid Models (A100-80GB PCIe, -fa 1)", size=18, weight="700"))
    el.append(
        _t(
            36,
            56,
            "tg128 decode throughput vs. prompt depth (0 to 256K). BasinKV INT8 and WHT-INT4 decode within 0.5% of each other.",
            size=12,
            fill=PALETTE["muted"],
        )
    )

    # Legend
    legend_items = [
        ("Stock llama.cpp (FA=1)", PALETTE["bf16"], "6,4"),
        ("BasinKV INT8 (SphereIndex)", PALETTE["v2"], None),
        ("BasinKV WHT-INT4 (SphereIndex, 1.94× smaller host KV)", PALETTE["wht_v3"], None),
    ]
    lx = 36.0
    ly = 74.0
    for label, col, dash in legend_items:
        el.append(_line(lx, ly + 6, lx + 24, ly + 6, stroke=col, stroke_width=2.6, dash=dash))
        el.append(f'<circle cx="{lx + 12:.1f}" cy="{ly + 6:.1f}" r="3.5" fill="{col}" />')
        el.append(_t(lx + 30, ly + 10.5, label, size=11.5, weight="500"))
        lx += 30 + len(label) * 6.3 + 22

    # 3 Panels strictly grounded in §8.16C and §8.17D (A100-80GB PCIe); process VRAM from §8.11C / §8.12
    panels = [
        {
            "title": "Qwen3-8B (Q4_K_M, Pure 36L)",
            "subtitle": "W=2048, C=4 · 15,015 -> 5,741 MiB (64K)",
            "x_vals": [0, 64, 128],
            "x_labels": ["0", "64K", "128K"],
            "ymax": 170.0,
            "yticks": [0, 40, 80, 120, 160],
            "stock": [150.15, 79.88, 54.28],
            "int8": [136.58, 128.00, 124.21],
            "wht4": [136.54, 128.65, 124.29],
            "badge": "2.29× @ 128K",
            "host_note": "Host KV @ 128K: 4.78 GiB (WHT-INT4) vs 9.28 GiB (INT8)",
        },
        {
            "title": "Qwen3.6-35B-A3B (Q4_K_M, Hybrid MoE)",
            "subtitle": "W=2048, C=8 · 31,526 -> 22,400 MiB (256K)",
            "x_vals": [0, 64, 128, 256],
            "x_labels": ["0", "64K", "128K", "256K"],
            "ymax": 170.0,
            "yticks": [0, 40, 80, 120, 160],
            "stock": [150.16, 129.91, 115.89, 95.01],
            "int8": [145.73, 145.86, 145.19, 141.44],
            "wht4": [145.75, 145.84, 144.58, 141.12],
            "badge": "1.49× @ 256K",
            "host_note": "Verified on 24 GB L4 @ 256K: 67.1 t/s (stock OOMs)",
        },
        {
            "title": "Qwen3.8-27B (Q4_K_M, Hybrid Dense)",
            "subtitle": "W=2048, C=8 · nearly flat to 128K",
            "x_vals": [0, 64, 128],
            "x_labels": ["0", "64K", "128K"],
            "ymax": 65.0,
            "yticks": [0, 15, 30, 45, 60],
            "stock": [51.68, 45.54, 40.97],
            "int8": [50.91, 50.55, 50.14],
            "wht4": [50.96, 50.50, 50.08],
            "badge": "1.22× @ 128K",
            "host_note": "WHT-INT4 vs INT8 at 128K: 50.08 vs 50.14 t/s",
        },
    ]

    pw = 308.0
    ph = 232.0
    py = 132.0
    gap_x = 56.0
    start_x = 64.0

    for pi, p in enumerate(panels):
        px = start_x + pi * (pw + gap_x)
        el.append(_rect(px, py, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
        el.append(_t(px + pw / 2, py - 22, p["title"], size=12.5, weight="700", anchor="middle"))
        el.append(_t(px + pw / 2, py - 7, p["subtitle"], size=10.5, fill=PALETTE["muted"], anchor="middle"))

        ymax = p["ymax"]
        for tk in p["yticks"]:
            y = py + ph - (tk / ymax) * ph
            el.append(_line(px, y, px + pw, y, stroke=PALETTE["grid"], stroke_width=1))
            el.append(_t(px - 8, y + 4, f"{tk}", size=10.5, fill=PALETTE["muted"], anchor="end"))

        if pi == 0:
            el.append(_t(20, py + ph / 2, "Decode Speed (tok/s)", size=12, weight="600", fill=PALETTE["muted"], anchor="middle", rotate=-90))

        xmax = float(p["x_vals"][-1])
        pad_l, pad_r = 22.0, 26.0

        def map_x(xv: float) -> float:
            return px + pad_l + (xv / xmax) * (pw - pad_l - pad_r)

        def map_y(yv: float) -> float:
            return py + ph - (yv / ymax) * ph

        # X ticks
        for xv, xl in zip(p["x_vals"], p["x_labels"]):
            xx = map_x(xv)
            el.append(_line(xx, py, xx, py + ph, stroke=PALETTE["grid"], dash="2,3"))
            el.append(_t(xx, py + ph + 17, xl, size=10.5, weight="600", fill=PALETTE["muted"], anchor="middle"))

        # Plot series: Stock, INT8 (slightly thicker halo behind WHT-INT4), WHT-INT4
        series_spec = [
            ("stock", PALETTE["bf16"], "6,4", 2.4, 4.0),
            ("int8", PALETTE["v2"], None, 4.0, 5.2),
            ("wht4", PALETTE["wht_v3"], None, 2.2, 3.3),
        ]
        for skey, col, dash, sw, r in series_spec:
            vals = p[skey]
            pts = [(map_x(x), map_y(y)) for x, y in zip(p["x_vals"], vals)]
            path_d = " ".join(f"{'M' if i == 0 else 'L'} {x:.1f} {y:.1f}" for i, (x, y) in enumerate(pts))
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            el.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} />')
            for x, y in pts:
                el.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="#FFFFFF" stroke-width="0.9" />')

        # Endpoint value labels (carefully separated to prevent any overlap)
        x_end = map_x(p["x_vals"][-1])
        y_stock_end = map_y(p["stock"][-1])
        y_wht_end = map_y(p["wht4"][-1])
        el.append(_t(x_end - 4, y_stock_end + 16, f"{p['stock'][-1]:.1f}", size=10.5, weight="700", fill=PALETTE["bf16"], anchor="end"))
        el.append(_t(x_end - 4, y_wht_end - 10, f"{p['wht4'][-1]:.1f} t/s", size=11, weight="700", fill=PALETTE["wht_v3"], anchor="end"))

        # Start labels (d=0)
        x_start = map_x(0)
        y_stock_0 = map_y(p["stock"][0])
        y_wht_0 = map_y(p["wht4"][0])
        el.append(_t(x_start + 6, y_stock_0 - 7, f"{p['stock'][0]:.1f}", size=9.5, weight="600", fill=PALETTE["bf16"]))
        el.append(_t(x_start + 6, y_wht_0 + 14, f"{p['wht4'][0]:.1f}", size=9.5, weight="600", fill=PALETTE["wht_v3"]))

        # Speedup badge placed cleanly between the diverging curves
        mid_y = (y_wht_end + y_stock_end) / 2.0
        bx = x_end - 96
        by = mid_y - 11
        if abs(y_stock_end - y_wht_end) < 34:
            by = py + ph - 42
        el.append(_rect(bx, by, 92, 21, fill=PALETTE["badge_bg"], stroke=PALETTE["badge_bd"], rx=4))
        el.append(_t(bx + 46, by + 14, p["badge"], size=10, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))

        # Bottom axis & note
        el.append(_line(px, py + ph, px + pw, py + ph, stroke=PALETTE["axis"], stroke_width=1.2))
        el.append(_t(px + pw / 2, py + ph + 34, p["host_note"], size=9.8, fill=PALETTE["subtle"], anchor="middle"))

    el.append(
        _t(
            36,
            H - 14,
            "llama.cpp (commit ca123ba76), bare-metal A100-80GB PCIe, unlimited UVA, SphereIndex INT4 WHT; whole-process VRAM from llama-server.",
            size=10,
            fill=PALETTE["subtle"],
        )
    )
    return _svg_wrap(W, H, "llama.cpp Decode Throughput vs. Context Depth Across Three Models", el)


# =============================================================================
# Figure 3: Quality vs. Memory Footprint Pareto (WHT-INT4 vs INT8 vs Stock)
# =============================================================================
def build_fig3_quality_memory_pareto() -> str:
    W, H = 1120, 510
    el: list[str] = []

    el.append(_t(36, 36, "Quality Preservation vs. Host & Disk KV Footprint Compression", size=18, weight="700"))
    el.append(
        _t(
            36,
            56,
            "WHT-INT4 within 0.3–0.6 pts of INT8 on RULER. Coding vs Stock: +2 turns (8B), -1 (35B: 16/18 vs 17/18), +1 (27B); all p >= 0.625.",
            size=12,
            fill=PALETTE["muted"],
        )
    )

    # Legend
    legend_items = [
        ("Stock F16 KV (Panel B: BF16 ref)", PALETTE["bf16"]),
        ("BasinKV INT8", PALETTE["v2"]),
        ("BasinKV WHT-INT4", PALETTE["wht_v3"]),
    ]
    lx = 36.0
    ly = 74.0
    for label, col in legend_items:
        el.append(_rect(lx, ly, 12, 12, fill=col, rx=2))
        el.append(_t(lx + 17, ly + 10.5, label, size=11.5, weight="500"))
        lx += 17 + len(label) * 6.5 + 24

    # Panel A (Left): Accuracy across 64K/128K RULER + 3-Turn Iterative Coding (§8.16D, §8.17B, §8.17C)
    px, py, pw, ph = 64.0, 118.0, 610.0, 314.0
    el.append(_rect(px, py, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
    el.append(_t(px + 10, py - 10, "A. Accuracy: 64K–128K RULER & 3-Turn Iterative Coding (%)", size=13, weight="700"))

    ymax_a = 115.0
    for tk in [0, 20, 40, 60, 80, 100]:
        y = py + ph - (tk / ymax_a) * ph
        el.append(_line(px, y, px + pw, y, stroke=PALETTE["grid"], stroke_width=1))
        el.append(_t(px - 8, y + 4, f"{tk}%", size=10.5, fill=PALETTE["muted"], anchor="end"))

    # Strictly grounded groups
    acc_groups = [
        ("35B-A3B", "5-Retr", "64/128K", 100.0, 100.0, 100.0),
        ("35B-A3B", "7-Task", "RULER", 98.2, 94.6, 94.3),
        ("27B", "5-Retr", "64/128K", 100.0, 100.0, 100.0),
        ("27B", "7-Task", "RULER", 99.6, 95.4, 94.8),
        ("8B", "3-Turn", "Coding", 77.8, 72.2, 88.9),
        ("35B-A3B", "3-Turn", "Coding", 94.4, 88.9, 88.9),
        ("27B", "3-Turn", "Coding", 88.9, 100.0, 94.4),
    ]

    gw = pw / len(acc_groups)
    bw = 20.0
    bgap = 3.5
    for gi, (mname, t1, t2, s_v, i_v, w_v) in enumerate(acc_groups):
        gx0 = px + gi * gw
        if gi == 4:
            # Visual divider between RULER and 3-Turn Coding
            el.append(_line(gx0, py, gx0, py + ph, stroke=PALETTE["axis"], dash="4,3"))
        elif gi > 0:
            el.append(_line(gx0, py, gx0, py + ph, stroke=PALETTE["grid"], dash="2,3"))
        tot = 3 * bw + 2 * bgap
        bx0 = gx0 + (gw - tot) / 2.0
        vals = [(s_v, PALETTE["bf16"]), (i_v, PALETTE["v2"]), (w_v, PALETTE["wht_v3"])]
        for bi, (val, col) in enumerate(vals):
            bx = bx0 + bi * (bw + bgap)
            bh = (val / ymax_a) * ph
            by = py + ph - bh
            el.append(_rect(bx, by, bw, bh, fill=col, rx=2))
            # Show concise value label on WHT-INT4 bar (and Stock when noticeably different)
            if bi == 2:
                el.append(_t(bx + bw / 2, by - 4, f"{val:.1f}" if val < 100 else "100", size=8.8, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))
            elif bi == 0 and abs(val - w_v) >= 4.0:
                el.append(_t(bx + bw / 2, by - 4, f"{val:.1f}" if val < 100 else "100", size=8.3, weight="600", fill=PALETTE["bf16"], anchor="middle"))

        cx = gx0 + gw / 2
        el.append(_t(cx, py + ph + 16, mname, size=10.5, weight="700", anchor="middle"))
        el.append(_t(cx, py + ph + 29, f"{t1} {t2}", size=9.5, fill=PALETTE["muted"], anchor="middle"))

    el.append(_line(px, py + ph, px + pw, py + ph, stroke=PALETTE["axis"], stroke_width=1.2))
    el.append(_t(px + 2 * gw, py + 15, "64K + 128K RULER (28 paired samples/arm)", size=10, weight="600", fill=PALETTE["muted"], anchor="middle"))
    el.append(_t(px + 5.5 * gw, py + 15, "3-Turn Coding (hidden pytest)", size=10, weight="600", fill=PALETTE["muted"], anchor="middle"))

    # Panel B (Right): Host / Disk KV Footprint Compression (§8.16A, §8.16B, §8.16C)
    rx, ry, rw, rh = 708.0, 118.0, 380.0, 314.0
    el.append(_rect(rx, ry, rw, rh, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
    el.append(_t(rx + 10, ry - 10, "B. Host / NVMe KV Footprint (% of BF16 Baseline)", size=13, weight="700"))

    # 3 workloads with BF16 -> INT8 -> WHT-INT4 normalized to BF16=100% + exact GiB labels
    mem_rows = [
        ("Qwen3-8B @ 128K (Host KV)", 18.00, 9.28, 4.78, "GiB", "3.77×", "BF16"),
        ("Qwen3.8-27B @ 64K (OKVP1)", 4.00, 2.064, 1.064, "GiB", "3.76×", "BF16 (theory)"),
        ("Qwen3.6-35B @ 64K (OKVP1)", 1.25, 0.645, 0.333, "GiB", "3.75×", "BF16 (theory)"),
    ]

    bar_x0 = rx + 20.0
    bar_max_w = 208.0
    block_h = 84.0
    for mi, (title, bf16_v, int8_v, wht_v, unit, ratio, bf16_lbl) in enumerate(mem_rows):
        y0 = ry + 18 + mi * block_h
        el.append(_t(bar_x0, y0 + 10, title, size=11, weight="700", fill=PALETTE["ink"]))
        el.append(_rect(rx + rw - 66, y0 - 2, 54, 17, fill=PALETTE["badge_bg"], stroke=PALETTE["badge_bd"], rx=3))
        el.append(_t(rx + rw - 39, y0 + 10, ratio, size=9.5, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))

        sub_bars = [
            (bf16_lbl, bf16_v, PALETTE["bf16"]),
            ("INT8", int8_v, PALETTE["v2"]),
            ("WHT-INT4", wht_v, PALETTE["wht_v3"]),
        ]
        for si, (slbl, sval, scol) in enumerate(sub_bars):
            sy = y0 + 18 + si * 19
            frac = sval / bf16_v
            sw = frac * bar_max_w
            el.append(_rect(bar_x0, sy, sw, 14, fill=scol, rx=2))
            fmt = f"{sval:.2f} {unit}" if sval >= 1.0 else f"{sval:.3f} {unit}"
            el.append(_t(bar_x0 + sw + 6, sy + 10.5, f"{slbl}: {fmt}", size=9.8, weight="700" if si == 2 else "500", fill=scol if si == 2 else PALETTE["ink"]))

    # Callout strip at bottom of Panel B for SphereIndex + SGLang 28.8K NVMe
    el.append(_rect(rx + 14, ry + rh - 44, rw - 28, 34, fill="#FFFFFF", stroke=PALETTE["grid"], rx=4))
    el.append(_t(rx + 22, ry + rh - 29, "SGLang 28.8K NVMe: 2,125 MiB (INT8) -> 1,112 MiB (WHT-INT4, 1.91×)", size=9.2, weight="600", fill=PALETTE["ink"]))
    el.append(_t(rx + 22, ry + rh - 16, "SphereIndex INT4 WHT: 7.53× smaller GPU index (136 B/blk @ D=256)", size=9.2, fill=PALETTE["muted"]))

    el.append(
        _t(
            36,
            H - 14,
            "Paired A100 evaluation. Coding: 18 turns from 6 sessions/arm. At 128K most of the RULER gap is cwe (both INT8 and WHT-INT4).",
            size=10,
            fill=PALETTE["subtle"],
        )
    )
    return _svg_wrap(W, H, "Quality vs. Memory Compression Pareto", el)


# =============================================================================
# Figure 4: Tiered RAM/NVMe Prefix Cache Speedup (4-Panel Dashboard)
# =============================================================================
def build_fig4_prefix_cache_speedup() -> str:
    W, H = 1120, 580
    el: list[str] = []

    el.append(_t(36, 36, "Tiered DDR5 RAM & NVMe Prefix Cache Speedups (OKVP1 / OKVS1)", size=18, weight="700"))
    el.append(
        _t(
            36,
            56,
            "Metrics differ by panel: A = SGLang request wall; B = llama-server prompt processing; C = file read vs. prefill TTFT; D = save overhead.",
            size=12,
            fill=PALETTE["muted"],
        )
    )

    def draw_hbar_panel(
        px: float,
        py: float,
        pw: float,
        ph: float,
        title: str,
        subtitle: str,
        rows: list[tuple[str, float, str, str, str]],
        xmax: float,
        unit: str = "ms",
    ) -> None:
        el.append(_rect(px, py, pw, ph, fill=PALETTE["panel"], stroke=PALETTE["grid"], rx=6))
        el.append(_t(px + 14, py + 22, title, size=12.5, weight="700"))
        el.append(_t(px + 14, py + 38, subtitle, size=10.5, fill=PALETTE["muted"]))

        lbl_x = px + 198.0
        bar_max_w = pw - 308.0
        y_start = py + 56.0
        row_step = (ph - 70.0) / max(1, len(rows))

        for i, (lbl, val, col, val_text, badge) in enumerate(rows):
            ry = y_start + i * row_step
            bh = min(22.0, row_step - 10.0)
            bw = max(4.0, (val / xmax) * bar_max_w)
            el.append(_t(lbl_x - 10, ry + bh / 2 + 4, lbl, size=10.5, weight="600" if i == len(rows) - 1 else "500", fill=PALETTE["ink"], anchor="end"))
            el.append(_rect(lbl_x, ry, bw, bh, fill=col, rx=3))
            txt_x = lbl_x + bw + 7
            el.append(_t(txt_x, ry + bh / 2 + 4, val_text, size=10.2, weight="700" if badge else "600", fill=col if badge else PALETTE["ink"]))
            if badge:
                badge_x = px + pw - 74.0
                el.append(_rect(badge_x, ry + 1, 62, bh - 2, fill=PALETTE["badge_bg"], stroke=PALETTE["badge_bd"], rx=3))
                el.append(_t(badge_x + 31, ry + bh / 2 + 3.5, badge, size=9.8, weight="700", fill=PALETTE["wht_v3"], anchor="middle"))

    pw = 512.0
    ph = 216.0
    gap_x = 24.0
    gap_y = 24.0
    x0, y0 = 36.0, 82.0

    # Panel A: SGLang 28.8K Prefix Cache (§8.16B) — paired cold denominator stated per row
    draw_hbar_panel(
        x0,
        y0,
        pw,
        ph,
        "A. SGLang Live 28.8K Prefix Cache (Qwen3-8B BF16, A100)",
        "Request wall time · 99.97% hit · badges vs. each mode's own cold request",
        [
            ("Cold Prefill (RAM mode)", 5596.1, PALETTE["bf16"], "5,596 ms", ""),
            ("NVMe INT8 (2,125 MiB, /10.1s)", 2434.2, PALETTE["nvme_int8"], "2,434 ms", "4.13×"),
            ("NVMe WHT4 (1,112 MiB, /7.1s)", 1558.8, PALETTE["nvme_wht"], "1,559 ms", "4.57×"),
            ("RAM WHT4 (0 disk, /5.6s)", 622.4, PALETTE["ram"], "622 ms", "9.0×"),
        ],
        xmax=6000.0,
    )

    # Panel B: llama.cpp 6.3K Prompt Cache (§8.16C) — paired cold denominator stated per row
    draw_hbar_panel(
        x0 + pw + gap_x,
        y0,
        pw,
        ph,
        "B. llama.cpp Live 6.3K Prompt Cache (Qwen3-8B-Q4_K_M, A100)",
        "Prompt-processing time (prompt_ms) · badges vs. own cold prefill",
        [
            ("Cold Prefill (WHT-INT4 run)", 1770.2, PALETTE["bf16"], "1,770 ms", ""),
            ("NVMe INT8 (469M, /1.81s)", 54.3, PALETTE["nvme_int8"], "54.3 ms", "33.3×"),
            ("RAM INT8 (0 disk, /1.82s)", 53.8, PALETTE["ram"], "53.8 ms", "33.8×"),
            ("NVMe WHT4 (245M, /1.77s)", 35.8, PALETTE["nvme_wht"], "35.8 ms", "49.4×"),
        ],
        xmax=1900.0,
    )

    # Panel C: Qwen3.8-27B 64K Cold NVMe vs A100 Prefill (§8.16A, §8.14)
    draw_hbar_panel(
        x0,
        y0 + ph + gap_y,
        pw,
        ph,
        "C. Qwen3.8-27B 64K Cold NVMe Restore vs. A100 Prefill TTFT",
        "Cold NVMe file read vs. prefill TTFT (not request latency)",
        [
            ("Live A100 BF16 Prefill TTFT", 18110.0, PALETTE["bf16"], "18,110 ms", "1.0×"),
            ("Cold NVMe Read (INT8)", 1550.0, PALETTE["nvme_int8"], "1,550 ms", "11.7×"),
            ("Cold NVMe Read (WHT-INT4)", 805.0, PALETTE["nvme_wht"], "805 ms", "22.5×"),
        ],
        xmax=26000.0,
    )

    # Panel D: llama.cpp O(1) Fast-Save (§8.17A)
    draw_hbar_panel(
        x0 + pw + gap_x,
        y0 + ph + gap_y,
        pw,
        ph,
        "D. llama.cpp OKVS1 Save Overhead (Qwen3.6-35B-A3B, 15.3K)",
        "Save overhead after removing double export · pre-opt time approx.",
        [
            ("Pre-Opt Double Export", 3500.0, PALETTE["bf16"], "~3,500 ms", "1.0×"),
            ("Fast-Save NVMe (INT8, 218M)", 665.0, PALETTE["nvme_int8"], "665 ms", "5.3×"),
            ("Fast-Save NVMe (WHT4, 143M)", 408.0, PALETTE["nvme_wht"], "408 ms", "~9×"),
            ("Fast-Save RAM (WHT-INT4)", 233.0, PALETTE["ram"], "233 ms", "15.0×"),
        ],
        xmax=5000.0,
    )

    el.append(
        _t(
            36,
            H - 14,
            "SGLang NVMe ratios use each mode's cold+save request (10,065 ms INT8 / 7,117 ms WHT-INT4).",
            size=10,
            fill=PALETTE["subtle"],
        )
    )
    return _svg_wrap(W, H, "Tiered RAM/NVMe Prefix Cache Speedup", el)


CHARTS = {
    "fig1_sglang_throughput.svg": build_fig1_sglang_throughput,
    "fig2_llamacpp_scaling.svg": build_fig2_llamacpp_scaling,
    "fig3_quality_memory_pareto.svg": build_fig3_quality_memory_pareto,
    "fig4_prefix_cache_speedup.svg": build_fig4_prefix_cache_speedup,
}


def generate_all(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, builder in CHARTS.items():
        target = out_dir / filename
        svg_text = builder()
        target.write_text(svg_text, encoding="utf-8")
        written.append(target)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate OasisKV publication SVG charts (stdlib only).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "docs" / "figures",
        help="Destination directory for SVG figures (default: docs/figures)",
    )
    args = parser.parse_args(argv)
    paths = generate_all(args.out_dir)
    for p in paths:
        print(f"Wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
