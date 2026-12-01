#!/usr/bin/env python3
"""Generate publication-grade high-DPI PNG figures styled for Zellige (zellige.ai/research).

Matches Zellige's clean Tufte-style visual language (white canvas, open top/right spines,
muted teal #2a6f77 and terracotta #c45d3e accents, warm slate baselines, zero clutter).

All numbers are strictly grounded in `docs/summaries/benchmark-track-a-oasiskv.md`
(§8.17D, §8.18, §8.19, and §8.20).

Usage:
    uv run --with matplotlib python scripts/generate_zellige_charts.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Zellige visual identity palette (matched to public/research/tessera-27b-b-cjk-rl-release/fig1_ratio_by_update.png)
TEAL = "#2a6f77"
TEAL_LIGHT = "#6aa4ab"
TERRA = "#c45d3e"
TERRA_LIGHT = "#de9279"
SLATE = "#64748b"
SLATE_LIGHT = "#cbd5e1"
CHARCOAL = "#1e293b"
MUTED = "#475569"
GRID = "#e2e8f0"
RED_WALL = "#b91c1c"


def _style_ax(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=CHARCOAL, labelsize=9.5)
    ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _setup_rc() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Inter", "Helvetica", "Arial"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
        "legend.frameon": False,
    })


def fig1_h100_fp8_roofline(out_dir: Path) -> Path:
    """Two-panel H100 FP8 serving comparison: 27B (full KV exceeds HBM at B=16) vs 35B-A3B (full KV fits)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=220)
    batches = ["B=1", "B=4", "B=8", "B=16"]
    x = np.arange(len(batches))
    w = 0.21

    # Left: Qwen3.8-27B-FP8 (H100 80GB, ~64K prompts, §8.19A)
    bf16_27 = [39.7, 166.1, 266.8, 33.9]
    fp8_27 = [28.1, 130.6, 252.2, 358.0]
    wht_27 = [38.4, 176.0, 302.8, 470.4]
    mtp_27 = [54.6, 185.4, 332.2, 447.8]

    _style_ax(ax1)
    ax1.bar(x - 1.5 * w, bf16_27, w, label="Stock, BF16 KV", color=SLATE, zorder=3)
    ax1.bar(x - 0.5 * w, fp8_27, w, label="Stock, FP8 KV", color=SLATE_LIGHT, edgecolor=SLATE, linewidth=0.6, zorder=3)
    ax1.bar(x + 0.5 * w, wht_27, w, label="BasinKV WHT-INT4", color=TEAL, zorder=3)
    ax1.bar(x + 1.5 * w, mtp_27, w, label="BasinKV WHT-INT4 + MTP", color=TERRA, zorder=3)

    ax1.text(3 - 1.5 * w, 33.9 + 10, "33.9", ha="center", fontsize=7.8, color=RED_WALL, fontweight="bold")
    ax1.text(3 + 0.5 * w, 470.4 + 10, "470.4", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
    ax1.text(
        0.02, 0.64,
        "B=16: stock BF16 KV exceeds the\nKV pool (33.9 tok/s) but finishes first.\n\n"
        "B=16 batch wall time\n"
        "Stock BF16 KV   115.2 s\n"
        "Stock FP8 KV    264.8 s\n"
        "WHT-INT4        130.3 s\n"
        "WHT-INT4 + MTP  132.2 s",
        transform=ax1.transAxes, fontsize=7.4, color=CHARCOAL, va="top", family="DejaVu Sans Mono",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(batches)
    ax1.set_ylabel("Aggregate decode throughput (tok/s)")
    ax1.set_ylim(0, 680)
    ax1.set_title("Qwen3.8-27B-FP8: BF16 KV exceeds KV pool at B=16", loc="left", pad=10, color=CHARCOAL, fontsize=10.3)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Right: Qwen3.6-35B-A3B-FP8 (H100 80GB, ~64K prompts, §8.19A): stock leads while KV fits
    bf16_35 = [196.5, 575.4, 867.4, 1141.2]
    fp8_35 = [84.4, 324.7, 612.2, 1054.3]
    wht_35 = [156.5, 479.2, 662.0, 950.2]
    mtp_35 = [79.1, 268.9, 438.0, 669.3]

    _style_ax(ax2)
    ax2.bar(x - 1.5 * w, bf16_35, w, color=SLATE, zorder=3)
    ax2.bar(x - 0.5 * w, fp8_35, w, color=SLATE_LIGHT, edgecolor=SLATE, linewidth=0.6, zorder=3)
    ax2.bar(x + 0.5 * w, wht_35, w, color=TEAL, zorder=3)
    ax2.bar(x + 1.5 * w, mtp_35, w, color=TERRA, zorder=3)
    ax2.text(3 - 1.5 * w, 1141.2 + 22, "1,141.2", ha="center", fontsize=7.5, color=SLATE, fontweight="bold")
    ax2.text(3 + 0.5 * w, 950.2 + 22, "950.2", ha="center", fontsize=7.5, color=TEAL, fontweight="bold")
    ax2.text(
        0.02, 0.97,
        "All 20 GiB of B=16 KV fits in HBM.\nStock decodes 20.1% faster\n(BasinKV 16.7% slower).\nB=16 wall: 24.5 s stock vs 35.8 s.",
        transform=ax2.transAxes, fontsize=8.0, color=MUTED, va="top",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(batches)
    ax2.set_ylim(0, 1320)
    ax2.set_title("Qwen3.6-35B-A3B-FP8: full KV fits in HBM", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)

    fig.tight_layout(w_pad=2.2)
    path = out_dir / "fig1_h100_fp8_roofline.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig2_context_decode_flat(out_dir: Path) -> Path:
    """Decode throughput vs. context depth in llama.cpp, three separately paired experiments."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=220)
    ctx = [0, 64, 128, 256]
    labels = ["0", "64K", "128K", "256K"]

    # Panel 1: paired Table 9 / §8.17D, Qwen3.6-35B-A3B Q4_K_M, A100 PCIe, UVA
    stock = [150.16, 129.91, 115.89, 95.01]
    wht = [145.75, 145.84, 144.58, 141.12]
    _style_ax(ax1)
    ax1.plot(ctx, stock, marker="o", color=SLATE, lw=1.8, linestyle="--", label="Stock F16 KV")
    ax1.plot(ctx, wht, marker="s", color=TEAL, lw=2.2, label="BasinKV WHT-INT4")
    ax1.annotate("141.1 tok/s\n(1.49x stock)", xy=(256, 141.12), xytext=(178, 118), fontsize=8.2, color=TEAL,
                 fontweight="semibold", arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
    ax1.text(250, 86, "95.0", fontsize=8.2, color=SLATE, ha="center")
    ax1.set_xticks(ctx)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Context depth (tokens)")
    ax1.set_ylabel("Decode throughput (tok/s)")
    ax1.set_ylim(70, 170)
    ax1.set_title("A. Qwen3.6-35B-A3B, A100 PCIe (paired)", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax1.legend(loc="lower left", fontsize=8.2)

    # Panel 2: separate §8.18A experiment, async non-UVA fallback with its own UVA control
    uva = [141.13, 143.21, 141.72, 137.73]
    non_uva = [112.49, 101.38, 101.20, 97.18]
    _style_ax(ax2)
    ax2.plot(ctx, uva, marker="s", color=TEAL, lw=2.2, label="UVA control (same run)")
    ax2.plot(ctx, non_uva, marker="^", color=TERRA, lw=1.9, linestyle=":", label="Async non-UVA staging")
    ax2.text(250, 128, "137.7", fontsize=8.2, color=TEAL, ha="center")
    ax2.text(250, 87, "97.2", fontsize=8.2, color=TERRA, ha="center")
    ax2.set_xticks(ctx)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Context depth (tokens)")
    ax2.set_ylim(70, 170)
    ax2.set_title("B. Non-UVA fallback (35B-A3B), A100 (separate run)", loc="left", pad=10, color=CHARCOAL, fontsize=10.2)
    ax2.legend(loc="lower left", fontsize=8.2)

    # Panel 3: non-Qwen Mamba2 hybrids on H100 (§8.19B)
    ctx_h = [0, 32, 64, 128]
    gran_stock = [151.20, 148.67, 144.12, 134.47]
    gran_wht = [160.43, 153.40, 153.28, 150.96]
    nemo_stock = [238.12, 223.62, 212.07, 192.65]
    nemo_wht = [234.45, 230.61, 229.45, 228.15]
    _style_ax(ax3)
    ax3.plot(ctx_h, nemo_stock, marker="o", color=SLATE, lw=1.6, linestyle="--", label="Nemotron-Nano-9B, stock")
    ax3.plot(ctx_h, nemo_wht, marker="s", color=TEAL, lw=2.2, label="Nemotron-Nano-9B, WHT-INT4")
    ax3.plot(ctx_h, gran_stock, marker="o", color=SLATE_LIGHT, markeredgecolor=SLATE, lw=1.6, linestyle="--", label="Granite-4.0-H-Small, stock")
    ax3.plot(ctx_h, gran_wht, marker="D", color=TERRA, lw=2.2, label="Granite-4.0-H-Small, WHT-INT4")
    ax3.text(124, 236, "228.2 (1.18x)", fontsize=8.0, color=TEAL, ha="right", fontweight="semibold")
    ax3.text(124, 180, "192.7", fontsize=8.0, color=SLATE, ha="right")
    ax3.text(124, 158, "151.0 (1.12x)", fontsize=8.0, color=TERRA, ha="right", fontweight="semibold")
    ax3.text(124, 124, "134.5", fontsize=8.0, color=SLATE, ha="right")
    ax3.set_xticks(ctx_h)
    ax3.set_xticklabels(["0", "32K", "64K", "128K"])
    ax3.set_xlabel("Context depth (tokens)")
    ax3.set_ylim(60, 260)
    ax3.set_title("C. Mamba2 hybrids, H100 (paired)", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax3.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    path = out_dir / "fig2_context_decode_flat.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig3_paired_quality(out_dir: Path) -> Path:
    """Paired quality checks: LongBench v2 with intervals, Granite RULER, sparse-prefill quality config."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)

    # Left: stratified LongBench v2 (n=80, Qwen3.6-35B-A3B, §8.18D)
    groups = ["Overall\n(n=80)", "Short\n(n=29)", "Medium\n(n=34)", "Long\n(n=17)", "Hard\n(n=49)"]
    lb_stock = [42.5, 48.3, 41.2, 35.3, 34.7]
    lb_int8 = [43.8, 51.7, 41.2, 35.3, 36.7]
    lb_wht4 = [45.0, 48.3, 47.1, 35.3, 38.8]
    x = np.arange(len(groups))
    w = 0.25

    _style_ax(ax1)
    ax1.bar(x - w, lb_stock, w, label="Stock F16 KV", color=SLATE, zorder=3)
    ax1.bar(x, lb_int8, w, label="BasinKV INT8", color=TEAL, zorder=3)
    ax1.bar(x + w, lb_wht4, w, label="BasinKV WHT-INT4", color=TERRA, zorder=3)
    # 95% Wilson intervals on the overall bars
    ax1.errorbar(
        [0 - w, 0, 0 + w],
        [42.5, 43.8, 45.0],
        yerr=[[42.5 - 32.3, 43.8 - 33.4, 45.0 - 34.6], [53.4 - 42.5, 54.7 - 43.8, 55.9 - 45.0]],
        fmt="none", ecolor=CHARCOAL, elinewidth=1.0, capsize=3, zorder=4,
    )
    ax1.text(3, 39.5, "6/17 each", ha="center", fontsize=7.8, color=CHARCOAL)
    ax1.text(
        0.99, 0.98,
        "WHT-INT4 vs stock: +2.5 pts,\npaired 95% CI [-3.8, +8.8];\ndoes not clear the -2 pt margin",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0, color=MUTED,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.6)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 80)
    ax1.set_title("LongBench v2, stratified subset (n=80)", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Right: Granite (pure NoPE, WHT-INT4 vs stock) and sparse-prefill QUALITY configuration (§8.19B, §8.19C)
    cats = [
        "Granite\noverall\n(n=28)",
        "Granite\n128K only",
        "Sparse prefill\nretrieval +\nmulti-hop (24)",
        "Sparse prefill\n7-task mean\n(n=28)",
        "Sparse prefill\ncwe",
    ]
    base_vals = [54.9, 48.2, 100.0, 95.5, 68.7]
    oasis_vals = [56.6, 45.2, 100.0, 93.9, 57.5]
    x2 = np.arange(len(cats))
    w2 = 0.36

    _style_ax(ax2)
    ax2.bar(x2 - w2 / 2, base_vals, w2, label="Stock / dense prefill", color=SLATE, zorder=3)
    ax2.bar(x2 + w2 / 2, oasis_vals, w2, label="BasinKV WHT-INT4 / sparse prefill", color=TEAL, zorder=3)
    for i, (bv, ov) in enumerate(zip(base_vals, oasis_vals)):
        ax2.text(x2[i] - w2 / 2, bv + 1.8, f"{bv:.1f}", ha="center", fontsize=7.4, color=MUTED)
        ax2.text(x2[i] + w2 / 2, ov + 1.8, f"{ov:.1f}", ha="center", fontsize=7.4, color=TEAL, fontweight="bold")
    ax2.axvline(1.5, color=GRID, lw=1.0)
    ax2.text(3.0, 115, "Qwen3.8-27B-FP8 quality config:\n2 dense layers, sink 64, local 8K,\ntop-k 8K, union_topk 16K (cap 24,640)",
             ha="center", fontsize=7.3, color=MUTED)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("Paired 64K + 128K RULER", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    path = out_dir / "fig3_paired_quality.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig4_cold_sparse_prefill_ttft(out_dir: Path) -> Path:
    """Live H100 cold-prefill mean TTFT (timing config) + standalone Triton microbenchmark."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=220)

    # Left: live H100 Qwen3.8-27B-FP8 mean TTFT, 2 paired cold trials per length (§8.20C)
    toks_k = [61.5, 123.1, 184.6, 240.4]
    dense = [7.28, 17.59, 30.04, 43.88]
    sparse = [8.32, 16.81, 25.21, 33.38]

    _style_ax(ax1)
    ax1.plot(toks_k, dense, marker="o", color=SLATE, lw=2.0, linestyle="--", label="Dense streaming prefill")
    ax1.plot(toks_k, sparse, marker="s", color=TEAL, lw=2.4, label="Fused Triton block-sparse prefill")
    for i, (tx, dv, sv) in enumerate(zip(toks_k, dense, sparse)):
        if i == 0:
            ax1.text(tx, dv - 3.6, f"{dv:.2f}s", ha="center", fontsize=7.8, color=SLATE)
            ax1.text(tx, sv + 1.8, f"{sv:.2f}s", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
        else:
            ax1.text(tx - 4.0, dv + 1.7, f"{dv:.2f}s", ha="right", fontsize=7.8, color=SLATE)
            ax1.text(tx + 2.0, sv - 3.8, f"{sv:.2f}s", ha="center", fontsize=7.8, color=TEAL, fontweight="bold")
    ax1.text(
        0.02, 0.98,
        "First measured win at 123,091 tok.\n-10.50 s mean TTFT at 240,391 tok.\nSlower at 61,541 tok.\n"
        "2 cold trials x 5 fields per length\n(40 field checks/arm, all passed).\n"
        "Timing config: 1 dense layer, sink 256,\nlocal 2,048, top-k 4,096,\nunion_topk 8,192 (cap 10,496).",
        transform=ax1.transAxes, fontsize=7.4, color=CHARCOAL, va="top",
    )
    ax1.set_xticks(toks_k)
    ax1.set_xticklabels(["61.5K", "123.1K", "184.6K", "240.4K"])
    ax1.set_xlabel("Cold prompt length (tokens)")
    ax1.set_ylabel("Mean TTFT (seconds)")
    ax1.set_ylim(0, 58)
    ax1.set_title("Live cold prefill, H100 (Qwen3.8-27B-FP8)", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.2)

    # Right: standalone tile microbenchmark (Triton vs PyTorch FP32 reference, §8.20A)
    dens = ["15%", "25%", "50%", "100%"]
    tri_ms = [2.324, 3.322, 5.351, 6.633]
    ref_ms = [38.056, 38.166, 37.780, 37.407]
    x2 = np.arange(len(dens))
    w2 = 0.34

    _style_ax(ax2)
    ax2.bar(x2 - w2 / 2, ref_ms, w2, label="PyTorch FP32 reference", color=SLATE_LIGHT, edgecolor=SLATE, lw=0.6, zorder=3)
    ax2.bar(x2 + w2 / 2, tri_ms, w2, label="Fused Triton (BF16)", color=TERRA, zorder=3)
    for i, (r, t) in enumerate(zip(ref_ms, tri_ms)):
        ax2.text(x2[i] - w2 / 2, r + 0.8, f"{r:.1f}", ha="center", fontsize=7.3, color=MUTED)
        ax2.text(x2[i] + w2 / 2, t + 1.0, f"{t:.2f} ms\n({r/t:.1f}x)", ha="center", fontsize=7.8, color=TERRA, fontweight="semibold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(dens)
    ax2.set_xlabel("Active key-block density (e=8192, T_tile=4096, D=256)")
    ax2.set_ylabel("Tile attention latency (ms)")
    ax2.set_ylim(0, 50)
    ax2.set_title("Kernel microbenchmark vs. FP32 reference (H100)", loc="left", pad=10, color=CHARCOAL, fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout(w_pad=2.2)
    path = out_dir / "fig4_cold_sparse_prefill_ttft.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig5_vllm_prefix_cache(out_dir: Path) -> Path:
    """Live vLLM V1 zero-fork Mode 1 prefix cache hit latency and NVMe footprint (§8.18C)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Hit vs Cold latency (ms)
    modes = ["Off\n(repeat, no cache)", "RAM\nWHT-INT4", "NVMe\nINT8", "NVMe\nWHT-INT4", "NVMe\nCold restart"]
    cold_ms = [987.0, 1883.0, 2316.6, 1719.7, 1719.7]
    hit_ms = [961.4, 456.5, 953.8, 702.4, 728.4]
    x = np.arange(len(modes))
    w = 0.34

    _style_ax(ax1)
    ax1.bar(x - w / 2, cold_ms, w, label="Cold request (+ save when caching)", color=SLATE_LIGHT, edgecolor=SLATE, lw=0.6, zorder=3)
    ax1.bar(x + w / 2, hit_ms, w, label="Second request (cache hit when enabled)", color=TEAL, zorder=3)
    for i, (c, h) in enumerate(zip(cold_ms, hit_ms)):
        cx = x[i] - w / 2 - (0.04 if i == 0 else 0.0)
        hx = x[i] + w / 2 + (0.05 if i == 0 else 0.0)
        ax1.text(cx, c + 48, f"{c:,.0f}", ha="center", fontsize=7.2, color=MUTED)
        tag = f"{h:.1f}" if i == 0 else f"{h:.1f} ms\n({c/h:.2f}x)"
        ax1.text(hx, h + 55, tag, ha="center", fontsize=7.6, color=TEAL if i > 0 else MUTED, fontweight="semibold" if i > 0 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=8.5)
    ax1.set_ylabel("Request wall time (ms)")
    ax1.set_ylim(0, 3100)
    ax1.set_title("Live vLLM serve Mode 1 (Qwen3-8B, 6,753 tok, A100)", loc="left", pad=10, color=CHARCOAL)
    ax1.legend(loc="upper right")

    # Right: NVMe file footprint comparison (WHT-INT4 vs INT8, 1.94x smaller)
    q_labels = ["NVMe INT8\n(.okvp1)", "NVMe WHT-INT4\n(.okvp1)"]
    sizes = [489.6, 252.2]
    x2 = np.arange(len(q_labels))
    _style_ax(ax2)
    bars = ax2.bar(x2, sizes, 0.48, color=[SLATE, TERRA], zorder=3)
    ax2.text(0, 489.6 + 14, "489.6 MiB", ha="center", fontsize=8.8, color=MUTED)
    ax2.text(1, 252.2 + 14, "252.2 MiB\n(1.94x smaller,\n1.36x faster hit)", ha="center", fontsize=8.5, color=TERRA, fontweight="semibold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q_labels, fontsize=9.0)
    ax2.set_ylabel("On-disk cache size (MiB)")
    ax2.set_ylim(0, 580)
    ax2.set_title("Prefix snapshot footprint", loc="left", pad=10, color=CHARCOAL)

    fig.tight_layout(w_pad=2.2)
    path = out_dir / "fig5_vllm_prefix_cache.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def fig6_l4_24gb_256k(out_dir: Path) -> Path:
    """Real 24 GB GPU verification: NVIDIA L4 (23,034 MiB total / 22,614 MiB usable), Qwen3.6-35B-A3B Q4_K_M."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)

    # Left: llama-bench decode throughput vs context depth (Stock OOMs from 64K onward)
    ctx_labels = ["0", "64K", "128K", "256K"]
    x = np.arange(len(ctx_labels))
    w = 0.34
    basin_tps = [69.86, 69.49, 68.93, 67.12]

    _style_ax(ax1)
    ax1.bar(x[0] - w / 2, 71.22, w, label="Stock F16 KV (llama.cpp)", color=SLATE, zorder=3)
    ax1.bar(x + w / 2, basin_tps, w, label="BasinKV WHT-INT4 + SphereIndex", color=TEAL, zorder=3)
    ax1.text(x[0] - w / 2, 71.22 + 1.4, "71.2", ha="center", fontsize=8.0, color=MUTED, fontweight="semibold")
    for xi, val in zip(x, basin_tps):
        ax1.text(xi + w / 2, val + 1.4, f"{val:.1f}", ha="center", fontsize=8.0, color=TEAL, fontweight="bold")
    for xi in x[1:]:
        ax1.bar(xi - w / 2, 16.0, w, color="#fee2e2", edgecolor=RED_WALL, linewidth=0.9, linestyle="--", zorder=3)
        ax1.text(xi - w / 2, 8.0, "OOM", ha="center", va="center", fontsize=8.0, color=RED_WALL, fontweight="bold")

    ax1.text(
        0.02, 0.97,
        "20.60 GiB weights on 24 GB NVIDIA L4\n(23,034 MiB total, full UVA + CUDA graphs).\nStock F16 KV OOMs from 64K onward.",
        transform=ax1.transAxes, fontsize=7.6, color=CHARCOAL, va="top",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_xlabel("Context depth (tokens)")
    ax1.set_ylabel("Decode throughput (tok/s, tg128)")
    ax1.set_ylim(0, 106)
    ax1.set_title("A. Real 24 GB GPU decode (Qwen3.6-35B-A3B, L4)", loc="left", pad=10, color=CHARCOAL, fontsize=10.3)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Right: 256K VRAM budget in live llama-server (Stock 5,120 MiB KV OOM vs BasinKV 84.75 MiB KV+Idx)
    cats = ["Stock F16 KV\n(256K, OOM)", "BasinKV idle\n(-c 262144)", "BasinKV peak\n(64K passkey)", "BasinKV peak\n(203K passkey)"]
    # Stock: 21,109 weights + 5,120 KV = 26,229 MiB minimum (exceeds 23,034 MiB)
    vals = [26229, 21163, 21327, 21885]
    colors = ["#fecaca", TEAL_LIGHT, TEAL, TERRA]
    edges = [RED_WALL, TEAL, TEAL, TERRA]
    x2 = np.arange(len(cats))

    _style_ax(ax2)
    for i, (v, c, ec) in enumerate(zip(vals, colors, edges)):
        ax2.bar(
            x2[i], v / 1024.0, 0.56, color=c, edgecolor=ec,
            linewidth=1.1 if i == 0 else 0.6, linestyle="--" if i == 0 else "-", zorder=3,
        )
    ax2.axhline(23034 / 1024.0, color=RED_WALL, lw=1.4, linestyle=":", zorder=4)
    ax2.text(3.38, 23034 / 1024.0 + 0.55, "L4 total VRAM: 22.5 GiB (23,034 MiB)", ha="right", fontsize=8.0, color=RED_WALL, fontweight="bold")
    ax2.text(0, 26229 / 1024.0 + 0.45, ">25.6 GiB\n(OOM)", ha="center", fontsize=8.0, color=RED_WALL, fontweight="bold")
    ax2.text(1, 18.0, "20.7 GiB\n85 MiB\nKV + idx", ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")
    ax2.text(2, 18.0, "20.8 GiB\nPASS\n59.5 t/s", ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")
    ax2.text(3, 18.0, "21.4 GiB\nPASS\n60.4 t/s", ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("GPU VRAM (GiB)")
    ax2.set_ylim(0, 30.5)
    ax2.set_title("B. Live llama-server VRAM at 256K (-b 1024)", loc="left", pad=10, color=CHARCOAL, fontsize=10.3)

    fig.tight_layout(w_pad=2.2)
    path = out_dir / "fig6_l4_24gb_256k.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("docs/zellige/figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _setup_rc()
    paths = [
        fig1_h100_fp8_roofline(args.out_dir),
        fig2_context_decode_flat(args.out_dir),
        fig3_paired_quality(args.out_dir),
        fig4_cold_sparse_prefill_ttft(args.out_dir),
        fig5_vllm_prefix_cache(args.out_dir),
        fig6_l4_24gb_256k(args.out_dir),
    ]
    for p in paths:
        print(f"Generated {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
