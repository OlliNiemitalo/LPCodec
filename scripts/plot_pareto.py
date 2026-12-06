#!/usr/bin/env python3
"""Render Pareto (speed vs. compression ratio) and leave-one-out feature trade-off plots
from docs/experiments/pareto_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path("docs/experiments/pareto_results.json")
OUT_DIR = Path("docs/images/pareto")


def load_points() -> dict[str, dict[str, Any]]:
    with DATA_PATH.open("r", encoding="utf-8") as f:
        arr = json.load(f)
    return {p["id"]: p for p in arr}


def pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """Upper-right Pareto envelope (higher speed x AND higher ratio y are better)."""
    pts = sorted(zip(xs, ys), key=lambda t: (-t[0], -t[1]))
    front: list[tuple[float, float]] = []
    best_y = -1e18
    for x, y in pts:
        if y > best_y + 1e-9:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda t: t[0])
    return [p[0] for p in front], [p[1] for p in front]


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.45, color="#999999")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25, color="#bbbbbb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_vs_baselines(pts: dict[str, dict[str, Any]]) -> Path:
    """Plot 1: LPCodec vs External Baselines on the shared 27-dataset Pcodec-supported corpus."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)
    fig.suptitle(
        "Compression Ratio vs. Single-Threaded Throughput (27 Shared Datasets, 150.7 MB, Bit-Exact Verified)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    selected = [
        # (id, short_label, color, marker, size, (dx_enc, dy_enc), (dx_dec, dy_dec))
        ("zstd3", "Zstd-3", "#64748b", "s", 65, (7, -11), (-46, -12)),
        ("zstd9", "Zstd-9", "#94a3b8", "s", 55, (7, -12), (8, -4)),
        ("bitshuf_zstd3", "BitShuf+Zstd-3", "#8b5cf6", "^", 70, (-88, 6), (8, -4)),
        ("byteshuf_zstd3", "ByteShuf+Zstd-3", "#0ea5e9", "^", 75, (8, 4), (-96, -12)),
        ("byteshuf_zstd9", "ByteShuf+Zstd-9", "#0284c7", "^", 65, (-95, -4), (8, -4)),
        ("pco0", "Pcodec-0", "#f59e0b", "D", 70, (-62, 6), (-64, 6)),
        ("pco8", "Pcodec-8", "#d97706", "D", 90, (9, 4), (-64, 9)),
        ("ladder_0_min", "LPCodec1 Minimal", "#9ca3af", "o", 65, (8, -12), (9, -4)),
        ("effort_fast", "LPCodec1 Fast (no TileK)", "#10b981", "o", 85, (10, -10), (14, -14)),
        ("ladder_7_tilek", "LPCodec1 Default (+TileK)", "#047857", "*", 190, (-12, 13), (12, 8)),
        ("alt_kalman_ma1", "LPCodec0 Kalman MA1", "#ef4444", "X", 85, (8, -16), (-62, -18)),
    ]

    panels = [
        (axes[0, 0], "pco27_enc_mb_s", "pco27_weighted_ratio", "Encode Speed (MB/s, log scale)", "Weighted Compression Ratio (x)", "Encode Speed vs. Weighted Ratio", 0),
        (axes[0, 1], "pco27_dec_mb_s", "pco27_weighted_ratio", "Decode Speed (MB/s, log scale)", "Weighted Compression Ratio (x)", "Decode Speed vs. Weighted Ratio", 1),
        (axes[1, 0], "pco27_enc_mb_s", "pco27_geomean_ratio", "Encode Speed (MB/s, log scale)", "Geomean Compression Ratio (x)", "Encode Speed vs. Geomean Ratio", 0),
        (axes[1, 1], "pco27_dec_mb_s", "pco27_geomean_ratio", "Decode Speed (MB/s, log scale)", "Geomean Compression Ratio (x)", "Decode Speed vs. Geomean Ratio", 1),
    ]

    for ax, xk, yk, xlabel, ylabel, title, side in panels:
        style_axes(ax)
        ax.set_xscale("log")
        xs_all, ys_all = [], []
        for pid, lbl, color, marker, sz, off_enc, off_dec in selected:
            p = pts[pid]
            x, y = p[xk], p[yk]
            xs_all.append(x)
            ys_all.append(y)
            ax.scatter(x, y, c=color, marker=marker, s=sz, zorder=5, edgecolors="white", linewidths=0.7)
            dx, dy = off_enc if side == 0 else off_dec
            if "geomean" in yk and pid == "bitshuf_zstd3" and side == 0:
                dx, dy = (-88, 7)
            if "geomean" in yk and pid == "zstd9" and side == 0:
                dx, dy = (7, -12)
            weight = "bold" if pid in ("ladder_7_tilek", "pco8", "byteshuf_zstd3") else "normal"
            ax.annotate(
                lbl,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                fontweight=weight,
                color="#1f2937",
                arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.7, shrinkA=0, shrinkB=5)
                if (abs(dx) > 12 or abs(dy) > 12)
                else None,
            )

        fx, fy = pareto_frontier(xs_all, ys_all)
        ax.plot(fx, fy, linestyle="--", linewidth=1.4, color="#0f766e", alpha=0.7, zorder=3, label="Pareto frontier")

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xlim(min(xs_all) * 0.48, max(xs_all) * 1.95)
        yr = max(ys_all) - min(ys_all)
        ax.set_ylim(min(ys_all) - 0.12 * yr, max(ys_all) + 0.16 * yr)
        ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.88)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = OUT_DIR / "pareto_vs_baselines.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_feature_ablations(pts: dict[str, dict[str, Any]]) -> Path:
    """Plot 2: Zoomed LPCodec Feature Ladder, Effort, Sub-Chunk Sweep, and Rejected Alternatives (all 30 datasets)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=180)
    fig.suptitle(
        "LPCodec Feature Ablation & Design-Space Pareto View (All 30 Datasets, 162.5 MB, Single-Threaded)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ladder_ids = [
        ("ladder_0_min", "0. Minimal"),
        ("ladder_1_order", "1. +Order"),
        ("ladder_2_dec", "2. +DecFloat"),
        ("ladder_3_sparse", "3. +Sparse/Bg"),
        ("ladder_4_corrsc", "4. +CorrSC"),
        ("ladder_5_slicek", "5. +SliceK"),
        ("ladder_6_rice", "6. +Rice16"),
        ("ladder_7_tilek", "7. +TileK(64)"),
    ]
    sc_ids = [
        ("sc_4096", "sc=4k"),
        ("sc_8192", "sc=8k"),
        ("ladder_7_tilek", "sc=16k"),
        ("sc_32768", "sc=32k"),
        ("sc_65536", "sc=64k"),
    ]
    effort_ids = [
        ("effort_fast", "Fast (no TileK)"),
        ("effort_fast_tilek", "Fast+TileK"),
        ("effort_best", "Best (Exh.)"),
    ]
    loo_extra = [
        ("loo_no_slicek", "TileK only (-SliceK)"),
    ]
    rejected_ids = [
        ("alt_q8", "LPCodec0 Q8"),
        ("alt_freerun_kalman", "LPCodec0 FreeRunKalm"),
        ("alt_kalman_ma1", "LPCodec0 Kalman MA1"),
    ]

    # Per-panel hand-tuned label offsets `(dx, dy)` in points to ensure zero text collisions.
    offsets: dict[str, dict[str, tuple[int, int]]] = {
        "enc_wgt": {
            "ladder_0_min": (-68, 6),
            "ladder_1_order": (8, -6),
            "ladder_2_dec": (8, -6),
            "ladder_3_sparse": (-76, -3),
            "ladder_4_corrsc": (8, -3),
            "ladder_5_slicek": (10, -14),
            "ladder_6_rice": (14, -14),
            "ladder_7_tilek": (-54, 15),
            "sc_4096": (-34, -17),
            "sc_8192": (-46, -15),
            "sc_32768": (-36, 13),
            "sc_65536": (-38, 11),
            "effort_fast": (8, -11),
            "effort_fast_tilek": (8, 13),
            "effort_best": (-28, -16),
            "loo_no_slicek": (10, 10),
            "alt_q8": (-44, -15),
            "alt_freerun_kalman": (-106, 6),
            "alt_kalman_ma1": (8, -3),
        },
        "dec_wgt": {
            "ladder_0_min": (-32, 9),
            "ladder_1_order": (9, -5),
            "ladder_2_dec": (-68, -4),
            "ladder_3_sparse": (8, -8),
            "ladder_4_corrsc": (8, -6),
            "ladder_5_slicek": (-64, 5),
            "ladder_6_rice": (-42, -26),
            "ladder_7_tilek": (-32, 15),
            "sc_4096": (-12, -16),
            "sc_8192": (9, 10),
            "sc_32768": (-40, 11),
            "sc_65536": (-38, 10),
            "effort_fast": (-84, -22),
            "effort_fast_tilek": (-62, -17),
            "effort_best": (8, 14),
            "loo_no_slicek": (-98, -4),
            "alt_q8": (-36, 9),
            "alt_freerun_kalman": (-26, -16),
            "alt_kalman_ma1": (-10, 10),
        },
        "enc_geo": {
            "ladder_0_min": (-68, 6),
            "ladder_1_order": (8, -5),
            "ladder_2_dec": (8, -5),
            "ladder_3_sparse": (-76, -3),
            "ladder_4_corrsc": (8, -3),
            "ladder_5_slicek": (10, -13),
            "ladder_6_rice": (14, -14),
            "ladder_7_tilek": (-72, 15),
            "sc_4096": (-12, 17),
            "sc_8192": (-38, -17),
            "sc_32768": (-34, 15),
            "sc_65536": (-40, 14),
            "effort_fast": (8, -8),
            "effort_fast_tilek": (14, 15),
            "effort_best": (-28, -16),
            "loo_no_slicek": (10, 7),
            "alt_q8": (-46, -15),
            "alt_freerun_kalman": (-106, 6),
            "alt_kalman_ma1": (8, -3),
        },
        "dec_geo": {
            "ladder_0_min": (-32, 9),
            "ladder_1_order": (9, -5),
            "ladder_2_dec": (-68, -4),
            "ladder_3_sparse": (8, -8),
            "ladder_4_corrsc": (8, -6),
            "ladder_5_slicek": (-62, -12),
            "ladder_6_rice": (-42, -25),
            "ladder_7_tilek": (-58, 15),
            "sc_4096": (-8, 12),
            "sc_8192": (-16, -17),
            "sc_32768": (-18, 15),
            "sc_65536": (-36, 10),
            "effort_fast": (-82, -20),
            "effort_fast_tilek": (-64, -19),
            "effort_best": (10, 14),
            "loo_no_slicek": (-98, 9),
            "alt_q8": (-36, 9),
            "alt_freerun_kalman": (-26, -16),
            "alt_kalman_ma1": (-10, 10),
        },
    }

    panels = [
        (axes[0, 0], "enc_mb_s", "weighted_ratio", "enc_wgt", "Encode Speed (MB/s)", "Weighted Compression Ratio (x)", "Encode Speed vs. Weighted Ratio"),
        (axes[0, 1], "dec_mb_s", "weighted_ratio", "dec_wgt", "Decode Speed (MB/s)", "Weighted Compression Ratio (x)", "Decode Speed vs. Weighted Ratio"),
        (axes[1, 0], "enc_mb_s", "geomean_ratio", "enc_geo", "Encode Speed (MB/s)", "Geomean Compression Ratio (x)", "Encode Speed vs. Geomean Ratio"),
        (axes[1, 1], "dec_mb_s", "geomean_ratio", "dec_geo", "Decode Speed (MB/s)", "Geomean Compression Ratio (x)", "Decode Speed vs. Geomean Ratio"),
    ]

    for ax, xk, yk, okey, xlabel, ylabel, title in panels:
        style_axes(ax)
        off = offsets[okey]

        # 1. Cumulative feature ladder line + arrows.
        lx = [pts[pid][xk] for pid, _ in ladder_ids]
        ly = [pts[pid][yk] for pid, _ in ladder_ids]
        ax.plot(lx, ly, color="#2563eb", linewidth=1.8, alpha=0.75, zorder=3, label="Feature build-up ladder (0 -> 7)")
        for i in range(len(lx) - 1):
            ax.annotate(
                "",
                xy=(lx[i + 1], ly[i + 1]),
                xytext=(lx[i], ly[i]),
                arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2, alpha=0.65, shrinkA=5, shrinkB=6),
                zorder=3,
            )
        for pid, lbl in ladder_ids:
            x, y = pts[pid][xk], pts[pid][yk]
            is_def = pid == "ladder_7_tilek"
            ax.scatter(
                x, y,
                c="#047857" if is_def else "#2563eb",
                marker="*" if is_def else "o",
                s=190 if is_def else 65,
                zorder=6,
                edgecolors="white",
                linewidths=0.8,
            )
            dx, dy = off[pid]
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.9, fontweight="bold" if is_def else "normal",
                color="#1e3a8a" if not is_def else "#064e3b",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=0, shrinkB=4)
                if (abs(dx) > 16 or abs(dy) > 12)
                else None,
            )

        # 2. Sub-chunk size sweep curve.
        sx = [pts[pid][xk] for pid, _ in sc_ids]
        sy = [pts[pid][yk] for pid, _ in sc_ids]
        ax.plot(sx, sy, color="#0d9488", linestyle="--", linewidth=1.3, alpha=0.75, zorder=2, label="Sub-chunk size sweep (4k..64k)")
        for pid, lbl in sc_ids:
            if pid == "ladder_7_tilek":
                continue
            x, y = pts[pid][xk], pts[pid][yk]
            ax.scatter(x, y, c="#0d9488", marker="s", s=50, zorder=5, edgecolors="white", linewidths=0.7)
            dx, dy = off[pid]
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#115e59",
                arrowprops=dict(arrowstyle="-", color="#5eead4", lw=0.6, shrinkA=0, shrinkB=4)
                if (abs(dx) > 16 or abs(dy) > 12)
                else None,
            )

        # 3. Effort presets & TileK-only point.
        for idx, (pid, lbl) in enumerate(effort_ids):
            x, y = pts[pid][xk], pts[pid][yk]
            ax.scatter(
                x, y, c="#d97706", marker="D", s=65, zorder=5, edgecolors="white", linewidths=0.7,
                label="Effort presets (Fast / Best)" if idx == 0 else None,
            )
            dx, dy = off[pid]
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.7, color="#92400e",
                arrowprops=dict(arrowstyle="-", color="#fcd34d", lw=0.6, shrinkA=0, shrinkB=4)
                if (abs(dx) > 16 or abs(dy) > 12)
                else None,
            )

        for idx, (pid, lbl) in enumerate(loo_extra):
            x, y = pts[pid][xk], pts[pid][yk]
            ax.scatter(
                x, y, c="#7c3aed", marker="^", s=75, zorder=5, edgecolors="white", linewidths=0.7,
                label="TileK(64) without SliceK" if idx == 0 else None,
            )
            dx, dy = off[pid]
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.7, color="#5b21b6",
                arrowprops=dict(arrowstyle="-", color="#c4b5fd", lw=0.6, shrinkA=0, shrinkB=4)
                if (abs(dx) > 16 or abs(dy) > 12)
                else None,
            )

        # 4. Rejected LPCodec0 alternatives.
        for idx, (pid, lbl) in enumerate(rejected_ids):
            x, y = pts[pid][xk], pts[pid][yk]
            ax.scatter(
                x, y, c="#dc2626", marker="X", s=75, zorder=5, edgecolors="white", linewidths=0.7,
                label="Rejected LPCodec0 alternatives" if idx == 0 else None,
            )
            dx, dy = off[pid]
            ax.annotate(
                lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.7, color="#991b1b",
                arrowprops=dict(arrowstyle="-", color="#fca5a5", lw=0.6, shrinkA=0, shrinkB=4)
                if (abs(dx) > 16 or abs(dy) > 12)
                else None,
            )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        # Add generous top & horizontal headroom so top-frontier labels never clip or crowd.
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.03 * (ymax - ymin), ymax + 0.13 * (ymax - ymin))
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin - 0.03 * (xmax - xmin), xmax + 0.08 * (xmax - xmin))
        ax.legend(loc="lower left", fontsize=7.9, frameon=True, framealpha=0.90)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = OUT_DIR / "pareto_ablations.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_feature_tradeoffs(pts: dict[str, dict[str, Any]]) -> Path:
    """Plot 3: Leave-One-Out marginal impact of each feature on bytes saved, encode speed, and decode speed."""
    base = pts["ladder_7_tilek"]

    # Each entry: (label, bytes_saved_wgt_pct, bytes_saved_geo_pct, enc_speed_delta_pct, dec_speed_delta_pct)
    # For LOO features: turning feature ON moves from `loo` -> `base`.
    rows = []
    loo_specs = [
        ("DecimalScale float", "loo_no_dec"),
        ("Auto axis order\n(vs C-order)", "loo_no_order"),
        ("Rice(k)+Esc16 hybrid\n(vs Subexp only)", "loo_no_rice"),
        ("SparseZero + DomBg", "loo_no_sparse"),
        ("Corr-aware sub-chunk", "loo_no_corrsc"),
        ("TileK(64) sub-tiles", "loo_no_tilek"),
        ("SliceK (First/Last)", "loo_no_slicek"),
    ]
    for label, loo_id in loo_specs:
        loo = pts[loo_id]
        # Positive = feature saves bytes!
        wgt_saved = (1.0 - base["enc_bytes"] / loo["enc_bytes"]) * 100.0
        geo_saved = (1.0 - loo["geomean_ratio"] / base["geomean_ratio"]) * 100.0
        enc_delta = (base["enc_mb_s"] / loo["enc_mb_s"] - 1.0) * 100.0
        dec_delta = (base["dec_mb_s"] / loo["dec_mb_s"] - 1.0) * 100.0
        rows.append((label, wgt_saved, geo_saved, enc_delta, dec_delta))

    # Also add rejected Kalman MA1 (measured relative to LPCodec0 baseline `ladder_5_slicek` equivalent or LPCodec0 Q4).
    # Note: compare alt_kalman_ma1 vs alt_freerun_kalman/LPCodec0 baseline via ratio relative to ladder_5_slicek.
    lpcodec0_q4 = pts["alt_q8"]  # Q8 was 2.211x vs Q4 2.212x; better: compare MA1 against LPCodec0 SliceK (2.212x)!
    ma1 = pts["alt_kalman_ma1"]
    l5 = pts["ladder_5_slicek"]
    rows.append((
        "Kalman MA1 (Q4)\n[rejected vs Subexp]",
        (1.0 - ma1["enc_bytes"] / l5["enc_bytes"]) * 100.0,
        (1.0 - l5["geomean_ratio"] / ma1["geomean_ratio"]) * 100.0,
        (ma1["enc_mb_s"] / l5["enc_mb_s"] - 1.0) * 100.0,
        (ma1["dec_mb_s"] / l5["dec_mb_s"] - 1.0) * 100.0,
    ))

    y = np.arange(len(rows))[::-1]
    labels = [r[0] for r in rows]
    wgt_s = [r[1] for r in rows]
    geo_s = [r[2] for r in rows]
    enc_d = [r[3] for r in rows]
    dec_d = [r[4] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.8), dpi=180, sharey=True)
    fig.suptitle(
        "Marginal Feature Trade-Offs (Leave-One-Out Impact vs. LPCodec1 Default, 30 Datasets, 162.5 MB)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Bytes saved (%).
    ax = axes[0]
    style_axes(ax)
    h = 0.34
    ax.barh(y + h / 2, wgt_s, height=h, color="#2563eb", alpha=0.9, label="Weighted bytes saved (%)")
    ax.barh(y - h / 2, geo_s, height=h, color="#0ea5e9", alpha=0.85, label="Geomean size reduction (%)")
    ax.axvline(0, color="#374151", lw=0.9)
    for yi, ws, gs in zip(y, wgt_s, geo_s):
        ax.text(ws + 0.08, yi + h / 2, f"+{ws:.2f}%", va="center", ha="left", fontsize=8.0, color="#1e3a8a", fontweight="bold")
        ax.text(gs + 0.08, yi - h / 2, f"+{gs:.2f}%", va="center", ha="left", fontsize=8.0, color="#0369a1")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_xlabel("Compression Benefit (% smaller, higher = better)", fontsize=9.2)
    ax.set_title("1. Compression Benefit", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(max(wgt_s), max(geo_s)) * 1.26)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel 2: Encode throughput impact (%).
    ax = axes[1]
    style_axes(ax)
    colors_enc = ["#10b981" if v >= 0 else "#ef4444" for v in enc_d]
    ax.barh(y, enc_d, height=0.52, color=colors_enc, alpha=0.88)
    ax.axvline(0, color="#374151", lw=0.9)
    for yi, v in zip(y, enc_d):
        ha = "left" if v >= 0 else "right"
        pad = 1.5 if v >= 0 else -1.5
        ax.text(v + pad, yi, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.3, fontweight="bold",
                color="#065f46" if v >= 0 else "#991b1b")
    ax.set_xlabel("Encode Speed Change (%, right = faster)", fontsize=9.2)
    ax.set_title("2. Encode Speed Impact", fontsize=11, fontweight="bold")
    ax.set_xlim(min(enc_d) * 1.24, max(max(enc_d) * 1.6, 20))

    # Panel 3: Decode throughput impact (%).
    ax = axes[2]
    style_axes(ax)
    colors_dec = ["#10b981" if v >= 0 else "#ef4444" for v in dec_d]
    ax.barh(y, dec_d, height=0.52, color=colors_dec, alpha=0.88)
    ax.axvline(0, color="#374151", lw=0.9)
    for yi, v in zip(y, dec_d):
        ha = "left" if v >= 0 else "right"
        pad = 0.45 if v >= 0 else -0.45
        ax.text(v + pad, yi, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.3, fontweight="bold",
                color="#065f46" if v >= 0 else "#991b1b")
    ax.set_xlabel("Decode Speed Change (%, right = faster)", fontsize=9.2)
    ax.set_title("3. Decode Speed Impact", fontsize=11, fontweight="bold")
    ax.set_xlim(min(dec_d) * 1.38, max(dec_d) * 1.38)

    # Subtle separator line above rejected Kalman row.
    for a in axes:
        a.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=1.0)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "feature_loo_tradeoffs.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pts = load_points()
    p1 = plot_vs_baselines(pts)
    p2 = plot_feature_ablations(pts)
    p3 = plot_feature_tradeoffs(pts)
    print("Generated plots:")
    for p in (p1, p2, p3):
        print(f"  {p}")


if __name__ == "__main__":
    main()
