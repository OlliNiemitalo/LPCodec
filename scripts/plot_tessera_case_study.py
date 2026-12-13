#!/usr/bin/env python3
"""Render publication figure for the TESSERA v2 holistic Zarr v3 case study:
  - `paper/fig_tessera_case_study.pdf` (vector PDF for `paper/main.tex`)
  - `docs/images/tessera_v2_case_study.png` (180 DPI PNG for `docs/experiments/tessera_v2_case_study.md`)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
OUT_PDF = ROOT / "paper" / "fig_tessera_case_study.pdf"
OUT_PNG = ROOT / "docs" / "images" / "tessera_v2_case_study.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
})


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def main() -> None:
    d = json.loads(JSON_PATH.read_text())
    m = d["methods"]
    extra = d["cross_revisit_and_spatial_stats"]["codecs"]
    uk = d["cambridge_uk_2023"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.08, wspace=0.23, hspace=0.31)
    fig.suptitle(
        "TESSERA v2 Earth-Embedding Case Study — Sparsity, Rate–Utility Frontier, Subtractive Dithering & Partial-Read I/O",
        fontsize=11.8,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel (a): TESSERA v2 RGB Embedding Map (CA Delta 2020, 512x512 @ 10m)
    #            + 128x128 Zarr chunk grid showing 3-tier water sparsity
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    z20_path = CACHE_DIR / "ca_delta_2020_raw_and_emb.npz"
    if z20_path.exists():
        z20 = np.load(z20_path)
        emb20 = z20["emb_large"].astype(np.float32)
        cdl20 = z20["cdl"]
        water = cdl20 == 111
        # Map first 3 Matryoshka dims [0, 1, 2] over land via 2nd..98th percentile contrast stretch
        rgb = np.zeros((512, 512, 3), dtype=np.float32)
        for ch in range(3):
            vals = emb20[:, :, ch][~water]
            lo, hi = np.percentile(vals, [2.0, 98.0])
            rgb[:, :, ch] = np.clip((emb20[:, :, ch] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        # Render open water in clean dark slate-blue so NaN water chunks & shoreline stand out
        rgb[water] = np.array([0.09, 0.22, 0.38], dtype=np.float32)
        ax_a.imshow(rgb, interpolation="nearest")
        # Draw 128x128 Zarr chunk boundaries and highlight the 100%-water unwritten chunk (0 B)
        for g in (128, 256, 384):
            ax_a.axhline(g - 0.5, color="#e2e8f0", lw=0.8, ls="--", alpha=0.75)
            ax_a.axvline(g - 0.5, color="#e2e8f0", lw=0.8, ls="--", alpha=0.75)
        for br in range(0, 512, 128):
            for bc in range(0, 512, 128):
                wf = float(water[br : br + 128, bc : bc + 128].mean())
                if wf == 1.0:
                    rect = mpatches.Rectangle(
                        (bc - 0.5, br - 0.5), 128, 128,
                        linewidth=2.0, edgecolor="#38bdf8", facecolor="none",
                    )
                    ax_a.add_patch(rect)
                    ax_a.text(
                        bc + 64, br + 64, "Unwritten\nZarr chunk\n(0 B)",
                        color="#f8fafc", fontsize=7.5, fontweight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#38bdf8", alpha=0.86),
                    )
        # Highlight one coastal 64x64 all-water sub-chunk (SC_MODE_ALL_NODATA = 1 B)
        found_sc = False
        for br in range(0, 512, 128):
            for bc in range(0, 512, 128):
                if float(water[br : br + 128, bc : bc + 128].mean()) == 1.0:
                    continue
                for sr in (0, 64):
                    for sc in (0, 64):
                        if not found_sc and float(water[br + sr : br + sr + 64, bc + sc : bc + sc + 64].mean()) == 1.0:
                            r2 = mpatches.Rectangle(
                                (bc + sc - 0.5, br + sr - 0.5), 64, 64,
                                linewidth=1.6, edgecolor="#fbbf24", facecolor="none", linestyle="-",
                            )
                            ax_a.add_patch(r2)
                            ax_a.text(
                                bc + sc + 32, br + sr + 32, "0x00\n(1 B)",
                                color="#fef3c7", fontsize=6.8, fontweight="bold",
                                ha="center", va="center",
                                bbox=dict(boxstyle="round,pad=0.18", fc="#1e293b", ec="#fbbf24", alpha=0.86),
                            )
                            found_sc = True
        ax_a.set_xticks([0, 128, 256, 384, 511])
        ax_a.set_xticklabels(["0", "1.28", "2.56", "3.84", "5.12 km"])
        ax_a.set_yticks([0, 128, 256, 384, 511])
        ax_a.set_yticklabels(["0", "1.28", "2.56", "3.84", "5.12 km"])
    ax_a.set_title("(a) TESSERA v2 RGB [0:3] & 3-Tier Water Sparsity (CA Delta 2020)", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): Storage Bytes / Valid Land Pixel vs. Downstream K=16 Recall@10
    #            & Cross-Revisit Satellite Retrieval Precision@10
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    style_ax(ax_b)

    # LPCodec1 SubDith curve across tolerances
    lp_curve_keys = [
        "LP1-MatchedRMSE-SubDith(0.015)",
        "LP1-MatchInt8-SubDith(0.025)",
        "LP1-0.5sig-SubDith(0.0408)",
        "LP1-1.0sig-SubDith(0.0816)",
        "LP1-1.5sig-SubDith(0.1224)",
    ]
    xs_lp = [m[k]["land_bytes_per_px"] for k in lp_curve_keys]
    ys_lp_k128 = [m[k]["prefixes"]["K128"]["recall_at_10"] for k in lp_curve_keys]
    ys_lp_k16 = [m[k]["prefixes"]["K16"]["recall_at_10"] for k in lp_curve_keys]

    ax_b.plot(xs_lp, ys_lp_k128, "-o", color="#059669", lw=2.0, ms=6, label="Holistic LPCodec1 + SubDith (K=128 R@10)")
    ax_b.plot(xs_lp, ys_lp_k16, "--s", color="#10b981", lw=1.6, ms=5, label="Holistic LPCodec1 + SubDith (K=16 R@10)")

    pts = [
        ("TESSERA NPY\n(194 B/px, 2 arr)", m["TESSERA-NPY-Int8+Scale"], "#475569", "D", (-38, -42)),
        ("PreCast F16+B2\n(205 B/px)", m["PreCast-F16+B2Shf"], "#9333ea", "^", (-52, 10)),
        ("PreCast BF16+B2\n(164 B/px)", m["PreCast-BF16+B2Shf"], "#7c3aed", "v", (-36, -34)),
        ("dClimate v1.1\n(110 B/px, 2 arr)", m["dClimate-v1.1-Int8+Scale"], "#dc2626", "P", (8, -24)),
        ("ADR-031 v2 Zstd1\n(103 B/px, 2 arr)", m["dClimate-ADR031-v2-Zstd1"], "#ea580c", "X", (6, 9)),
        ("Int8+Scale + LP1\nLossless (68.6 B)", m["TESSERA-Int8+Scale-LP1"], "#0284c7", "p", (-58, 12)),
    ]
    for lbl, entry, col, mk, (dx, dy) in pts:
        bx = entry["land_bytes_per_px"]
        by = entry["prefixes"]["K128"]["recall_at_10"]
        ax_b.scatter([bx], [by], color=col, marker=mk, s=68, zorder=5)
        ax_b.annotate(
            lbl, (bx, by), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.9, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65),
        )

    # Highlight Matryoshka-Graded at K=16!
    mg = m["LP1/LP2-Matryoshka-Graded"]
    ax_b.scatter([mg["land_bytes_per_px"]], [mg["prefixes"]["K16"]["recall_at_10"]], color="#d97706", marker="*", s=145, zorder=6, label="LP1/LP2 Matryoshka-Graded (K=16: +3.8% R@10!)")
    ax_b.annotate(
        "Matryoshka-Graded\n(44.3 B/px, 1 arr,\nK=16 R@10=0.919,\ncross-view=FP32!)",
        (mg["land_bytes_per_px"], mg["prefixes"]["K16"]["recall_at_10"]),
        xytext=(24, -46), textcoords="offset points",
        fontsize=6.9, fontweight="bold", color="#b45309",
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0),
    )

    ax_b.annotate(
        r"$0.5\sigma_{\mathrm{obs}}$" + "\n(47.9 B)",
        (m["LP1-0.5sig-SubDith(0.0408)"]["land_bytes_per_px"], m["LP1-0.5sig-SubDith(0.0408)"]["prefixes"]["K128"]["recall_at_10"]),
        xytext=(-34, 14), textcoords="offset points", fontsize=6.9, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.7, alpha=0.65),
    )
    ax_b.annotate(
        r"$1.0\sigma_{\mathrm{obs}}$" + "\n(37.2 B)",
        (m["LP1-1.0sig-SubDith(0.0816)"]["land_bytes_per_px"], m["LP1-1.0sig-SubDith(0.0816)"]["prefixes"]["K128"]["recall_at_10"]),
        xytext=(-34, 10), textcoords="offset points", fontsize=6.9, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.7, alpha=0.65),
    )

    ax_b.set_xlim(18, 235)
    ax_b.set_ylim(0.63, 1.045)
    ax_b.set_xlabel("Compressed Archive Cost per Valid Land Pixel (B / pixel; raw float32 = 512 B)")
    ax_b.set_ylabel("Cosine k-NN Retrieval Recall@10 vs. Exact FP32")
    ax_b.set_title("(b) Storage vs. Semantic Retrieval Frontier (Cross-View Prec@10 ≈ 0.384 Across All ≤1σ!)", fontweight="bold")
    ax_b.legend(loc="lower right", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Zero-Gradient Embedding Terracing (Undithered vs. Subtractive RPDF)
    #            + Cross-Revisit Satellite Retrieval Precision@10 Stability
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    style_ax(ax_c)
    cats = [
        "PreCast\nBF16",
        "Int8 +\nScale",
        "LP1 0.5σ\nUndith",
        "LP1 0.5σ\nSubDith",
        "LP1 1.0σ\nUndith",
        "LP1 1.0σ\nSubDith",
        "Matryoshka\nGraded",
    ]
    keys_c = [
        "PreCast-BF16",
        "Int8+Scale",
        "LP1-0.5sig-Undith",
        "LP1-0.5sig-SubDith",
        "LP1-1.0sig-Undith",
        "LP1-1.0sig-SubDith",
        "LP1/LP2-Matryoshka-Graded",
    ]
    terr = [extra[k]["terracing_pct"] for k in keys_c]
    colors_c = ["#7c3aed", "#dc2626", "#94a3b8", "#059669", "#64748b", "#047857", "#d97706"]
    xpos = np.arange(len(cats))
    bars = ax_c.bar(xpos, terr, width=0.58, color=colors_c, edgecolor="#1e293b", linewidth=0.6)
    for rect, val in zip(bars, terr):
        lbl = f"{val:.1f}%" if val >= 1.0 else f"{val:.3f}%"
        ax_c.text(rect.get_x() + rect.get_width() / 2.0, val + 1.0, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax_c2 = ax_c.twinx()
    cv_p10 = [extra[k]["K128"]["cross_view_class_prec10"] * 100.0 for k in keys_c]
    fp32_cv = extra["FP32-GroundTruth"]["K128"]["cross_view_class_prec10"] * 100.0
    ax_c2.axhline(fp32_cv, color="#0284c7", ls=":", lw=1.4, label=f"Uncompressed FP32 Cross-Revisit Prec@10 ({fp32_cv:.1f}%)")
    ax_c2.plot(xpos, cv_p10, "-D", color="#0284c7", lw=1.7, ms=5.5, label="Compressed Cross-Revisit Prec@10 (odd→even S1/S2)")
    ax_c2.set_ylim(30.0, 43.0)
    ax_c2.set_ylabel("True Cross-Revisit Class Precision@10 (%)", color="#0369a1")
    ax_c2.tick_params(axis="y", labelcolor="#0369a1")
    ax_c2.spines["top"].set_visible(False)

    ax_c.set_xticks(xpos)
    ax_c.set_xticklabels(cats)
    ax_c.set_ylim(0, 56)
    ax_c.set_ylabel("Spatial Zero-Gradient Terracing (%) ↓")
    ax_c.set_title("(c) Embedding Plateau Terracing (47.8% → 0.01%) & Cross-Revisit Stability", fontweight="bold")
    ax_c2.legend(loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): Cloud Partial-Read I/O Byte Budgets (Log-Scale KB)
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    style_ax(ax_d)
    io_methods = [
        ("dClimate v1.1\n(band-last + scale)", "dClimate-v1.1-Int8+Scale", "#dc2626"),
        ("dClimate ADR-031\n(sharded v2 + scale)", "dClimate-ADR031-v2-Zstd1", "#ea580c"),
        ("PreCast BF16\n(Blosc2-Shf)", "PreCast-BF16+B2Shf", "#7c3aed"),
        ("Holistic LPCodec1\n(0.5σ SubDith, 1 arr)", "LP1-0.5sig-SubDith(0.0408)", "#059669"),
        ("LP1/LP2 Graded\n(Matryoshka, 1 arr)", "LP1/LP2-Matryoshka-Graded", "#d97706"),
    ]
    q_labels = ["Full 3-Yr 4D Cube\n(3×512×512×128)", "1-Yr K=16 Prefix\n(Scene Map)", "64×64 Parcel Box\n(1-Yr, K=32)"]
    gx = np.arange(len(q_labels))
    width = 0.155
    for idx, (m_lbl, m_key, col) in enumerate(io_methods):
        entry = m[m_key]
        vals_kb = [
            entry["compressed_bytes"] / 1000.0,
            entry["k16_1yr_bytes"] / 1000.0,
            entry["roi64_k32_bytes"] / 1000.0,
        ]
        offs = gx + (idx - 2) * width
        rects = ax_d.bar(offs, vals_kb, width=width, color=col, label=m_lbl, edgecolor="#1e293b", linewidth=0.5)
        for r, v in zip(rects, vals_kb):
            txt = f"{v/1000:.1f}M" if v >= 1000 else f"{v:.0f}K"
            ax_d.text(r.get_x() + r.get_width() / 2.0, v * 1.08, txt, ha="center", va="bottom", fontsize=6.3, rotation=90, fontweight="bold")

    ax_d.set_yscale("log")
    ax_d.set_ylim(20, 260000)
    ax_d.set_xticks(gx)
    ax_d.set_xticklabels(q_labels)
    ax_d.set_ylabel("Transferred Store Bytes (KB, log scale) ↓")
    ax_d.set_title("(d) Cloud Zarr v3 Transfer Budgets (16× Less K=16 I/O; 8.7×–31× Less Parcel I/O)", fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=6.9, ncol=1, framealpha=0.92)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
