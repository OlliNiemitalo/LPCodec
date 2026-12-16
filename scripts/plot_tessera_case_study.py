#!/usr/bin/env python3
"""Render publication figures for the TESSERA v2 holistic Zarr v3 case study:
  1. Overview & selective-access figure:
     - `paper/fig_tessera_case_study.pdf`
     - `docs/images/tessera_v2_case_study.png`
  2. Lossy LPCodec1 vs. Vector Quantization crossover figure:
     - `paper/fig_tessera_vq_crossover.pdf`
     - `docs/images/tessera_vq_crossover.png`
All numerical values and annotations are loaded dynamically from
`docs/experiments/tessera_v2_case_study.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
OUT_PDF = ROOT / "paper" / "fig_tessera_case_study.pdf"
OUT_PNG = ROOT / "docs" / "images" / "tessera_v2_case_study.png"
OUT_XO_PDF = ROOT / "paper" / "fig_tessera_vq_crossover.pdf"
OUT_XO_PNG = ROOT / "docs" / "images" / "tessera_vq_crossover.png"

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


def resolve_method(methods: dict, aliases: dict, key: str) -> dict:
    if key in methods:
        return methods[key]
    if key in aliases and aliases[key] in methods:
        return methods[aliases[key]]
    matches = [v for k, v in methods.items() if k.startswith(key + "(")]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Could not resolve method key {key!r}")


def render_rgb_tile(emb: np.ndarray, water: np.ndarray) -> np.ndarray:
    H, W, _ = emb.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    valid = ~water
    for ch in range(3):
        vals = emb[:, :, ch][valid]
        lo, hi = np.percentile(vals, [2.0, 98.0])
        rgb[:, :, ch] = np.clip((emb[:, :, ch] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    if np.any(water):
        rgb[water] = np.array([0.09, 0.22, 0.38], dtype=np.float32)
    return rgb


def fmt_bpx(val: float) -> str:
    return f"{val:.0f} B" if val >= 99.5 else f"{val:.1f} B"


def main() -> None:
    d = json.loads(JSON_PATH.read_text())
    ca_ds = d["dataset"]
    ca_aliases = d.get("key_aliases", {})
    m_ca = d["methods"]
    extra_ca = d["cross_revisit_and_spatial_stats"]["codecs"]

    has_wi = "wi_driftless" in d
    if has_wi:
        wi = d["wi_driftless"]
        wi_ds = wi["dataset"]
        wi_aliases = wi.get("key_aliases", {})
        m_wi = wi["methods"]
        extra_wi = wi["cross_revisit_and_spatial_stats"]["codecs"]
    else:
        wi_ds, wi_aliases, m_wi, extra_wi = ca_ds, ca_aliases, m_ca, extra_ca

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 10.2), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.92, bottom=0.08, wspace=0.23, hspace=0.32)
    fig.suptitle(
        "TESSERA v2: Wisconsin (WI) and California (CA)",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel (a): Side-by-side RGB [0:3] maps — Continental Inland (WI Driftless)
    #            vs. Coastal/Estuarine (CA Delta)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    ax_a.axis("off")
    wi20_path = CACHE_DIR / "wi_driftless_2020_raw_and_emb.npz"
    ca20_path = CACHE_DIR / "ca_delta_2020_raw_and_emb.npz"

    sub_left = ax_a.inset_axes([0.0, 0.04, 0.48, 0.88])
    sub_right = ax_a.inset_axes([0.52, 0.04, 0.48, 0.88])

    if wi20_path.exists():
        zw20 = np.load(wi20_path)
        w_emb = zw20["emb_large"].astype(np.float32)
        w_water = zw20["cdl"] == 111
        sub_left.imshow(render_rgb_tile(w_emb, w_water), interpolation="nearest")
        for g in (128, 256, 384):
            sub_left.axhline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
            sub_left.axvline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
        wi_land_pct = 100.0 * (1.0 - float(wi_ds.get("water_fraction", 0.0)))
        sub_left.set_title(f"WI Driftless ({wi_land_pct:.0f}% Land, 0% Water)", fontsize=8.2, fontweight="bold")
        sub_left.set_xticks([0, 256, 511])
        sub_left.set_xticklabels(["0", "2.56", "5.12"], fontsize=7.0)
        sub_left.set_xlabel("Distance (km)")
        sub_left.set_yticks([0, 256, 511])
        sub_left.set_yticklabels(["0", "2.56", "5.12 km"], fontsize=7.0)

    if ca20_path.exists():
        zc20 = np.load(ca20_path)
        c_emb = zc20["emb_large"].astype(np.float32)
        c_water = zc20["cdl"] == 111
        sub_right.imshow(render_rgb_tile(c_emb, c_water), interpolation="nearest")
        for g in (128, 256, 384):
            sub_right.axhline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
            sub_right.axvline(g - 0.5, color="#e2e8f0", lw=0.65, ls="--", alpha=0.65)
        for br in range(0, 512, 128):
            for bc in range(0, 512, 128):
                if float(c_water[br : br + 128, bc : bc + 128].mean()) == 1.0:
                    rect = mpatches.Rectangle(
                        (bc - 0.5, br - 0.5), 128, 128,
                        linewidth=1.7, edgecolor="#38bdf8", facecolor="none",
                    )
                    sub_right.add_patch(rect)
                    sub_right.text(
                        bc + 64, br + 64, "Unwritten\nchunk (0 B)",
                        color="#f8fafc", fontsize=6.4, fontweight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#38bdf8", alpha=0.86),
                    )
        found_sc = False
        for br in range(0, 512, 128):
            for bc in range(0, 512, 128):
                if float(c_water[br : br + 128, bc : bc + 128].mean()) == 1.0:
                    continue
                for sr in (0, 64):
                    for sc in (0, 64):
                        if not found_sc and float(c_water[br + sr : br + sr + 64, bc + sc : bc + sc + 64].mean()) == 1.0:
                            r2 = mpatches.Rectangle(
                                (bc + sc - 0.5, br + sr - 0.5), 64, 64,
                                linewidth=1.4, edgecolor="#fbbf24", facecolor="none",
                            )
                            sub_right.add_patch(r2)
                            sub_right.text(
                                bc + sc + 32, br + sr + 32, "0x00 (1 B)",
                                color="#fef3c7", fontsize=5.8, fontweight="bold",
                                ha="center", va="center",
                                bbox=dict(boxstyle="round,pad=0.14", fc="#1e293b", ec="#fbbf24", alpha=0.86),
                            )
                            found_sc = True
        ca_water_pct = 100.0 * float(ca_ds.get("ca_delta_water_fraction", ca_ds.get("water_fraction", 0.0)))
        sub_right.set_title(f"CA Delta ({ca_water_pct:.1f}% Estuarine Water)", fontsize=8.2, fontweight="bold")
        sub_right.set_xticks([0, 256, 511])
        sub_right.set_xticklabels(["0", "2.56", "5.12"], fontsize=7.0)
        sub_right.set_xlabel("Distance (km)")
        sub_right.set_yticks([])

    ax_a.set_title("(a) First three embedding components (2020)", fontweight="bold", pad=8)

    # ------------------------------------------------------------------
    # Panel (b): Archive & Zarr Bounded-Error Frontier (24..225 B/px, single clean y-axis)
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    style_ax(ax_b)

    curve_canon = [
        "LP1-MatchedRMSE-SubDith(0.015)",
        "LP1-MatchInt8-SubDith(0.025)",
        "LP1-0.5sig-SubDith",
        "LP1-1.0sig-SubDith",
        "LP1-1.5sig-SubDith",
    ]
    xs_wi = [resolve_method(m_wi, wi_aliases, k)["land_bytes_per_px"] for k in curve_canon]
    ys_wi = [resolve_method(m_wi, wi_aliases, k)["prefixes"]["K128"]["recall_at_10"] for k in curve_canon]
    xs_ca = [resolve_method(m_ca, ca_aliases, k)["land_bytes_per_px"] for k in curve_canon]
    ys_ca = [resolve_method(m_ca, ca_aliases, k)["prefixes"]["K128"]["recall_at_10"] for k in curve_canon]

    ax_b.plot(xs_wi, ys_wi, "-o", color="#059669", lw=2.1, ms=5.8, label="LPCodec1 + SubDith — WI (K=128)")
    if has_wi:
        ax_b.plot(
            xs_ca, ys_ca, "--o", color="#0d9488", lw=1.5, ms=5.0, mfc="white", mew=1.3,
            label="LPCodec1 + SubDith — CA (K=128)",
        )
    if "lp2_research_curves" in d:
        wi_rc_top = d["lp2_research_curves"]["wi_driftless"]
        u_src = wi_rc_top.get("lp2_zf_white") or wi_rc_top["lp2_unbiased_white"]
        lp2_wi_u = [p for p in sorted(u_src, key=lambda x: x["land_bytes_per_px"]) if p["recall_k128"] >= 0.64]
        ax_b.plot(
            [p["land_bytes_per_px"] for p in lp2_wi_u],
            [p["recall_k128"] for p in lp2_wi_u],
            "-d", color="#047857", lw=2.0, ms=5.0, alpha=0.5,
            label="LPCodec2 proto (ZF-White, AC₁=0) — WI",
        )
        if "ca_delta" in d["lp2_research_curves"]:
            ca_rc_top = d["lp2_research_curves"]["ca_delta"]
            ca_src = ca_rc_top.get("lp2_zf_white") or ca_rc_top["lp2_unbiased_white"]
            lp2_ca_u = [p for p in sorted(ca_src, key=lambda x: x["land_bytes_per_px"]) if p["recall_k128"] >= 0.64]
            ax_b.plot(
                [p["land_bytes_per_px"] for p in lp2_ca_u],
                [p["recall_k128"] for p in lp2_ca_u],
                "--d", color="#0f766e", lw=1.5, ms=4.5, mfc="white", alpha=0.5,
                label="LPCodec2 proto (ZF-White, AC₁=0) — CA",
            )

    baseline_specs = [
        ("Raw NPY", "TESSERA-NPY-Int8+Scale", "#475569", "D", (-12, -28)),
        ("PreCast F16+B2", "PreCast-F16+B2Shf", "#9333ea", "^", (-48, 10)),
        ("PreCast BF16+B2", "PreCast-BF16+B2Shf", "#7c3aed", "v", (-36, -24)),
        ("dClimate v1.1", "dClimate-v1.1-Int8+Scale", "#dc2626", "P", (-44, -26)),
        ("ADR-031 v2", "dClimate-ADR031-v2-Zstd1", "#ea580c", "X", (-28, 13)),
        ("Int8+Scale + LP1", "TESSERA-Int8+Scale-LP1", "#0284c7", "p", (-54, 13)),
    ]
    for short_lbl, m_key, col, mk, (dx, dy) in baseline_specs:
        e_wi = m_wi[m_key]
        bx_w = e_wi["land_bytes_per_px"]
        by_w = e_wi["prefixes"]["K128"]["recall_at_10"]
        ax_b.scatter([bx_w], [by_w], color=col, marker=mk, s=62, zorder=5)
        if has_wi:
            e_ca = m_ca[m_key]
            bx_c = e_ca["land_bytes_per_px"]
            by_c = e_ca["prefixes"]["K128"]["recall_at_10"]
            ax_b.scatter([bx_c], [by_c], edgecolors=col, facecolors="white", marker=mk, s=48, linewidths=1.2, zorder=4)
            ax_b.plot([bx_w, bx_c], [by_w, by_c], ":", color=col, lw=0.85, alpha=0.6)
        ax_b.annotate(
            short_lbl, (bx_w, by_w), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65),
        )

    mg_wi = m_wi["LP1/LP2-Matryoshka-Graded"]
    lp05_wi = resolve_method(m_wi, wi_aliases, "LP1-0.5sig-SubDith")
    lp10_wi = resolve_method(m_wi, wi_aliases, "LP1-1.0sig-SubDith")
    graded = (mg_wi["land_bytes_per_px"], mg_wi["prefixes"]["K128"]["recall_at_10"])
    ax_b.scatter(*graded, color="#d97706", marker="*", s=135, zorder=6)
    ax_b.annotate(
        f"Graded WI\n({graded[0]:.1f} B, {graded[1]:.3f})",
        graded, xytext=(14, -22), textcoords="offset points",
        fontsize=7.2, color="#92400e", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#d97706", lw=0.7),
    )

    ax_b.annotate(
        r"$0.5\sigma_{\mathrm{obs}}$" + f"\n({fmt_bpx(lp05_wi['land_bytes_per_px'])})",
        (lp05_wi["land_bytes_per_px"], lp05_wi["prefixes"]["K128"]["recall_at_10"]),
        xytext=(12, 4), textcoords="offset points", fontsize=7.1, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.6, alpha=0.65),
    )
    ax_b.annotate(
        r"$1.0\sigma_{\mathrm{obs}}$" + f"\n({fmt_bpx(lp10_wi['land_bytes_per_px'])})",
        (lp10_wi["land_bytes_per_px"], lp10_wi["prefixes"]["K128"]["recall_at_10"]),
        xytext=(12, -16), textcoords="offset points", fontsize=7.1, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.6, alpha=0.65),
    )

    ax_b.set_xlim(11.0, 224.0)
    ax_b.set_ylim(0.68, 1.045)
    ax_b.set_xlabel("Bytes per land pixel-year")
    ax_b.set_ylabel("Cosine k-NN Retrieval Recall@10 vs. Exact FP32")
    ax_b.set_title("(b) Archive frontier at K=128: WI (filled), CA (open)", fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=6.9, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Zero-Gradient Embedding Terracing & Cross-Revisit Stability
    #            across both WI Driftless (100% Land) and CA Delta (Coastal)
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
        "LP1\nGraded",
        "Tessera-VQ\n(p=512)",
    ]
    keys_c = [
        "PreCast-BF16",
        "Int8+Scale",
        "LP1-0.5sig-Undith",
        "LP1-0.5sig-SubDith",
        "LP1-1.0sig-Undith",
        "LP1-1.0sig-SubDith",
        "LP1/LP2-Matryoshka-Graded",
        "Tessera-VQ-RVQ-p512",
    ]
    terr_wi = [extra_wi[k]["terracing_pct"] for k in keys_c]
    terr_ca = [extra_ca[k]["terracing_pct"] for k in keys_c]
    xpos = np.arange(len(cats))
    bw = 0.34
    bars_wi = ax_c.bar(xpos - bw / 2, terr_wi, width=bw, color="#059669", edgecolor="#064e3b", linewidth=0.6, label="Terracing % — WI 100% Land")
    bars_ca = ax_c.bar(xpos + bw / 2, terr_ca, width=bw, color="#94a3b8", edgecolor="#334155", linewidth=0.6, label="Terracing % — CA Coastal")
    for x, value in zip(xpos, terr_wi):
        lbl = f"{value:.1f}%" if value >= 1.0 else f"{value:.3f}%"
        ax_c.text(x - bw / 2, value + 0.9, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")

    ax_c2 = ax_c.twinx()
    cv_wi = [extra_wi[k]["K128"]["cross_view_class_prec10"] * 100.0 for k in keys_c]
    fp32_cv_wi = extra_wi["FP32-GroundTruth"]["K128"]["cross_view_class_prec10"] * 100.0
    cv_ca = [extra_ca[k]["K128"]["cross_view_class_prec10"] * 100.0 for k in keys_c]
    ax_c2.axhline(fp32_cv_wi, color="#0284c7", ls=":", lw=1.2)
    ax_c2.plot(xpos, cv_wi, "-D", color="#0284c7", lw=1.6, ms=5.0, label=f"Cross-Revisit Prec@10 — WI (FP32 {fp32_cv_wi:.1f}%)")
    if has_wi:
        fp32_cv_ca = extra_ca["FP32-GroundTruth"]["K128"]["cross_view_class_prec10"] * 100.0
        ax_c2.plot(xpos, cv_ca, "--s", color="#ea580c", lw=1.4, ms=4.5, mfc="white", label=f"Cross-Revisit Prec@10 — CA (FP32 {fp32_cv_ca:.1f}%)")
    all_cv = cv_wi + cv_ca
    ax_c2.set_ylim(max(0.0, min(all_cv) - 8.0), min(100.0, max(all_cv) + 10.0))
    ax_c2.set_ylabel("True Cross-Revisit Class Precision@10 (%)", color="#0369a1")
    ax_c2.tick_params(axis="y", labelcolor="#0369a1")
    ax_c2.spines["top"].set_visible(False)

    peak_undith = max(max(terr_wi), max(terr_ca))
    ax_c.set_xticks(xpos)
    ax_c.set_xticklabels(cats)
    ax_c.set_ylim(0, peak_undith * 1.40)
    ax_c.set_ylabel("Spatial Zero-Gradient Terracing (%) ↓")
    ax_c.set_title("(c) Terracing (bars, left) and class precision (lines, right)", fontweight="bold")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): Unconfounded 100%-Land Cloud Zarr v3 Transfer Budgets (Log-Scale KB)
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    style_ax(ax_d)
    io_methods = [
        ("dClimate v1.1\n(band-last + scale)", "dClimate-v1.1-Int8+Scale", "#dc2626"),
        ("dClimate ADR-031\n(sharded v2 + scale)", "dClimate-ADR031-v2-Zstd1", "#ea580c"),
        ("PreCast BF16\n(Blosc2-Shf)", "PreCast-BF16+B2Shf", "#7c3aed"),
        ("Holistic LPCodec1\n(0.5σ SubDith, 1 arr)", "LP1-0.5sig-SubDith", "#059669"),
        ("LP1 Graded\n(Matryoshka, 1 arr)", "LP1/LP2-Matryoshka-Graded", "#0369a1"),
        ("Tessera-VQ (p=512)\n(2 idx + 2 cb, NPZ)", "Tessera-VQ-RVQ-p512", "#b45309"),
    ]
    q_labels = ["Full 3-Yr 4D Cube\n(100% Land, 3×512²×128)", "1-Yr K=16 Prefix\n(Scene Map)", "64×64 Parcel Box\n(1-Yr, K=32)"]
    gx = np.arange(len(q_labels))
    width = 0.132
    max_kb = 1.0
    n_io = len(io_methods)
    for idx, (m_lbl, m_key, col) in enumerate(io_methods):
        entry = resolve_method(m_wi, wi_aliases, m_key)
        vals_kb = [
            entry["compressed_bytes"] / 1000.0,
            entry["k16_1yr_bytes"] / 1000.0,
            entry["roi64_k32_bytes"] / 1000.0,
        ]
        max_kb = max(max_kb, max(vals_kb))
        offs = gx + (idx - (n_io - 1) / 2.0) * width
        rects = ax_d.bar(offs, vals_kb, width=width * 0.94, color=col, label=m_lbl, edgecolor="#1e293b", linewidth=0.5)
        for r, v in zip(rects, vals_kb):
            txt = f"{v/1000:.1f} MB" if v >= 1000 else f"{v:.0f} kB"
            ax_d.text(r.get_x() + r.get_width() / 2.0, v * 1.08, txt, ha="center", va="bottom", fontsize=6.7, rotation=90, fontweight="bold")

    ax_d.set_yscale("log")
    ax_d.set_ylim(20, max_kb * 18)
    ax_d.set_xticks(gx)
    ax_d.set_xticklabels(q_labels)
    ax_d.set_ylabel("Transferred data (decimal kB, log scale)")
    ax_d.set_title("(d) WI transfer volume by query", fontweight="bold")
    ax_d.legend(loc="upper right", fontsize=6.8, ncol=2, framealpha=0.92)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")

    if "vq_crossover" in d:
        render_crossover_figure(d, m_wi)


def render_crossover_figure(d: dict, m_wi: dict) -> None:
    xo_wi = d["vq_crossover"]["wi_driftless"]
    xo_ca = d["vq_crossover"].get("ca_delta")
    c_wi = xo_wi["crossovers"]
    grvq = d.get("georvq_benchmark")
    grvq_wi = sorted(grvq["wi_driftless_v11"]["georvq_rungs"], key=lambda x: x["payload_bytes_per_px"]) if grvq else []
    grvq_ca = sorted(grvq["ca_delta_v11"]["georvq_rungs"], key=lambda x: x["payload_bytes_per_px"]) if (grvq and "ca_delta_v11" in grvq) else []
    lp2_rc = d.get("lp2_research_curves", {}).get("wi_driftless", {})
    lp2_u = sorted(lp2_rc.get("lp2_zf_white") or lp2_rc.get("lp2_unbiased_white", []), key=lambda x: x["land_bytes_per_px"])
    lp2_w = sorted(lp2_rc.get("lp2_parcel_wf") or lp2_rc.get("lp2_waterfill_pca", []), key=lambda x: x["land_bytes_per_px"])

    lp_sub = sorted(xo_wi["lp1_subdith"], key=lambda x: x["land_bytes_per_px"])
    lp_und = sorted(xo_wi["lp1_undith"], key=lambda x: x["land_bytes_per_px"])
    lp_pfx = sorted(xo_wi["lp1_matryoshka_prefix"], key=lambda x: x["land_bytes_per_px"])
    vq_2s = sorted(xo_wi["vq_2stage_tile_sweep"], key=lambda x: x["land_bytes_per_px"])
    pq_sw = sorted(xo_wi["pq_subspace_sweep"], key=lambda x: x["land_bytes_per_px"])
    rvq_sw = sorted(xo_wi["rvq_multistage_sweep"], key=lambda x: x["land_bytes_per_px"])

    def xy(pts: list[dict], key: str) -> tuple[list[float], list[float]]:
        return [p["land_bytes_per_px"] for p in pts], [p[key] for p in pts]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.8), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.915, bottom=0.08, wspace=0.25, hspace=0.31)
    fig.suptitle(
        "Lossy LPCodec1 vs. Vector Quantization (Tessera-VQ, PQ, RVQ, GeoRVQ) Across 0.04–85 B/px",
        fontsize=11.2,
        fontweight="bold",
        y=0.972,
    )

    x_ticks = [0.05, 0.2, 0.5, 1, 2, 5, 10, 20, 40, 80]
    x_tick_lbls = ["0.05", "0.2", "0.5", "1", "2", "5", "10", "20", "40", "80"]

    def cfg_logx(ax: plt.Axes) -> None:
        style_ax(ax)
        ax.set_xscale("log")
        ax.set_xlim(0.036, 96.0)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_tick_lbls)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    # ------------------------------------------------------------------
    # Panel (a): Normalized full-vector RMSE / σ_comp vs. Bytes / land pixel-year
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    cfg_logx(ax_a)
    ax_a.set_yscale("log")

    ax_a.plot(*xy(lp_sub, "rmse"), "-o", color="#059669", lw=2.0, ms=4.8, label="LPCodec1 + SubDith (128-d)")
    ax_a.plot(*xy(lp_und, "rmse"), "--^", color="#0d9488", lw=1.6, ms=4.4, mfc="white", mew=1.1, label="LPCodec1, no dither (128-d)")
    if lp2_u:
        ax_a.plot(*xy(lp2_u, "rmse"), "-d", color="#047857", lw=2.1, ms=5.0, alpha=0.5, label="LPCodec2 proto — ZF-White (AC₁=0, 1.00× parcel)")
    if lp2_w:
        ax_a.plot(*xy(lp2_w, "rmse"), "--d", color="#0284c7", lw=2.0, ms=4.6, mfc="white", alpha=0.5, label="LPCodec2 proto — Parcel-WF (16×16 LP anchors)")
    ax_a.plot(*xy(vq_2s, "rmse"), "-s", color="#b45309", lw=1.8, ms=4.8, label="2-stage Tessera-VQ (p=512→32)")
    ax_a.plot(*xy(pq_sw, "rmse"), "-v", color="#7c3aed", lw=1.6, ms=4.6, label="Subspace PQ (M=2..64, k=256)")
    ax_a.plot(*xy(rvq_sw, "rmse"), "-P", color="#dc2626", lw=1.8, ms=5.0, label="Multi-stage RVQ (S=1..68, p=512)")
    if grvq_wi:
        ax_a.plot(*xy(grvq_wi, "rmse_over_rms"), "-H", color="#1d4ed8", lw=1.9, ms=4.8, label="GeoRVQ (v1.1, 42 rungs)")
        g_top = grvq_wi[-1]
        ax_a.annotate(
            f"GeoRVQ v1.1 ceiling\n({g_top['payload_bytes_per_px']:.2f} B, {g_top['rmse_over_rms']:.3f})",
            (g_top["payload_bytes_per_px"], g_top["rmse_over_rms"]),
            xytext=(-98, -34), textcoords="offset points",
            fontsize=6.8, color="#1e40af", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.75),
        )

    int8_rmse = float(m_wi["dClimate-ADR031-v2-Zstd1"]["rmse"])
    ax_a.axhline(int8_rmse, color="#64748b", ls=":", lw=1.0)
    ax_a.text(0.045, int8_rmse * 1.12, f"Int8 + scale RMSE ({int8_rmse:.4f})", fontsize=6.8, color="#475569")

    xo_vq_sub = c_wi.get("vq2stage_vs_lp1_subdith_rmse")
    xo_rvq_sub = c_wi.get("rvq_multistage_vs_lp1_subdith_rmse")
    if xo_vq_sub:
        xb, yr = xo_vq_sub["land_bytes_per_px"], xo_vq_sub["rmse"]
        ax_a.scatter([xb], [yr], s=85, facecolors="none", edgecolors="#b45309", linewidths=1.8, zorder=7)
        ax_a.annotate(
            f"2-stage VQ / PQ crossover\n({xb:.1f} B/px, RMSE {yr:.3f})",
            (xb, yr), xytext=(-142, -22), textcoords="offset points",
            fontsize=6.8, color="#92400e", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.8),
        )
    if xo_rvq_sub:
        xb, yr = xo_rvq_sub["land_bytes_per_px"], xo_rvq_sub["rmse"]
        ax_a.scatter([xb], [yr], s=85, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=7)
        ax_a.annotate(
            f"Deep RVQ crossover\n({xb:.1f} B/px, RMSE {yr:.3f})",
            (xb, yr), xytext=(-126, -24), textcoords="offset points",
            fontsize=6.8, color="#991b1b", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8),
        )

    ax_a.set_ylim(0.0038, 1.05)
    ax_a.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax_a.set_yticklabels(["0.005", "0.01", "0.02", "0.05", "0.10", "0.20", "0.50"])
    ax_a.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_a.set_xlabel("Bytes per land pixel-year (log scale)")
    ax_a.set_ylabel("Normalized RMSE / σ_comp (log scale) ↓")
    ax_a.set_title("(a) Full-vector error (WI, σ_comp = 1 on v2)", fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=6.3, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Full-vector K=128 Recall@10 (WI solid + CA coastal dashed)
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    cfg_logx(ax_b)

    ax_b.plot(*xy(lp_sub, "recall_k128"), "-o", color="#059669", lw=2.0, ms=4.8, label="LPCodec1 + SubDith (WI)")
    ax_b.plot(*xy(lp_und, "recall_k128"), "--^", color="#0d9488", lw=1.5, ms=4.2, mfc="white", mew=1.1, label="LPCodec1, no dither (WI)")
    if lp2_u:
        ax_b.plot(*xy(lp2_u, "recall_k128"), "-d", color="#047857", lw=2.1, ms=5.0, alpha=0.5, label="LPCodec2 proto — ZF-White (WI)")
    if lp2_w:
        ax_b.plot(*xy(lp2_w, "recall_k128"), "--d", color="#0284c7", lw=2.0, ms=4.6, mfc="white", alpha=0.5, label="LPCodec2 proto — Parcel-WF (WI)")
    ax_b.plot(*xy(vq_2s, "recall_k128"), "-s", color="#b45309", lw=1.8, ms=4.8, label="2-stage Tessera-VQ (WI)")
    ax_b.plot(*xy(pq_sw, "recall_k128"), "-v", color="#7c3aed", lw=1.6, ms=4.5, label="Subspace PQ (WI)")
    ax_b.plot(*xy(rvq_sw, "recall_k128"), "-P", color="#dc2626", lw=1.8, ms=5.0, label="Multi-stage RVQ (WI)")
    if grvq_wi:
        ax_b.plot(*xy(grvq_wi, "recall_k128"), "-H", color="#1d4ed8", lw=1.9, ms=4.8, label="GeoRVQ (v1.1 WI)")
        g_top = grvq_wi[-1]
        ax_b.annotate(
            f"GeoRVQ v1.1\n({g_top['payload_bytes_per_px']:.2f} B, {g_top['recall_k128']:.2f})",
            (g_top["payload_bytes_per_px"], g_top["recall_k128"]),
            xytext=(-78, 8), textcoords="offset points",
            fontsize=6.8, color="#1e40af", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.75),
        )
    if grvq_ca:
        ax_b.plot(*xy(grvq_ca, "recall_k128"), ":H", color="#1d4ed8", lw=1.2, ms=3.8, mfc="white", alpha=0.8, label="GeoRVQ (v1.1 CA)")

    if xo_ca is not None:
        ca_sub = sorted(xo_ca["lp1_subdith"], key=lambda x: x["land_bytes_per_px"])
        ca_rvq = sorted(xo_ca["rvq_multistage_sweep"], key=lambda x: x["land_bytes_per_px"])
        ax_b.plot(*xy(ca_sub, "recall_k128"), ":o", color="#059669", lw=1.2, ms=3.8, mfc="white", alpha=0.8, label="LPCodec1 + SubDith (CA)")
        ax_b.plot(*xy(ca_rvq, "recall_k128"), ":P", color="#dc2626", lw=1.2, ms=4.0, mfc="white", alpha=0.8, label="Multi-stage RVQ (CA)")

    xo_vq_r = c_wi.get("vq2stage_vs_lp1_subdith_recall128")
    xo_vq_u = c_wi.get("vq2stage_vs_lp1_undith_recall128")
    xo_rvq_r = c_wi.get("rvq_multistage_vs_lp1_subdith_recall128")
    if xo_vq_u:
        xb, yr = xo_vq_u["land_bytes_per_px"], xo_vq_u["recall_k128"]
        ax_b.scatter([xb], [yr], s=75, facecolors="none", edgecolors="#0d9488", linewidths=1.7, zorder=7)
        ax_b.annotate(
            f"Undith vs. 2-stg VQ\n({xb:.1f} B, {yr:.2f})",
            (xb, yr), xytext=(-2, -40), textcoords="offset points",
            fontsize=6.9, color="#0f766e", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#0d9488", lw=0.75),
        )
    if xo_vq_r:
        xb, yr = xo_vq_r["land_bytes_per_px"], xo_vq_r["recall_k128"]
        ax_b.scatter([xb], [yr], s=75, facecolors="none", edgecolors="#b45309", linewidths=1.7, zorder=7)
        ax_b.annotate(
            f"SubDith vs. 2-stg VQ\n({xb:.1f} B, {yr:.2f})",
            (xb, yr), xytext=(14, -22), textcoords="offset points",
            fontsize=6.9, color="#92400e", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.75),
        )
    if xo_rvq_r:
        xb, yr = xo_rvq_r["land_bytes_per_px"], xo_rvq_r["recall_k128"]
        ax_b.scatter([xb], [yr], s=80, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=7)
        ax_b.annotate(
            f"Deep RVQ crossover\n({xb:.1f} B, {yr:.2f})",
            (xb, yr), xytext=(-104, 7), textcoords="offset points",
            fontsize=7.0, color="#991b1b", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8),
        )

    ax_b.set_ylim(-0.02, 1.04)
    ax_b.set_xlabel("Bytes per land pixel-year (log scale)")
    ax_b.set_ylabel("Non-local cosine Recall@10 (K=128) ↑")
    ax_b.set_title("(b) Full-vector neighbor retrieval (WI and CA)", fontweight="bold")
    ax_b.legend(loc="upper left", fontsize=6.4, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (c): Prefix retrieval (K=16 Recall@10) & Linear-probe Macro-F1
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    cfg_logx(ax_c)

    ax_c.plot(*xy(lp_sub, "recall_k16"), "-o", color="#059669", lw=1.9, ms=4.5, label="LPCodec1 + SubDith — K=16 Recall@10")
    if lp2_u:
        ax_c.plot(*xy(lp2_u, "recall_k16"), "-d", color="#047857", lw=2.0, ms=4.6, alpha=0.5, label="LPCodec2 proto — ZF-White K=16")
    if lp2_w:
        ax_c.plot(*xy(lp2_w, "recall_k16"), "--d", color="#0284c7", lw=1.8, ms=4.3, mfc="white", alpha=0.5, label="LPCodec2 proto — Parcel-WF K=16")
    pfx_1sig = sorted([p for p in lp_pfx if "1.0sig" in p["label"]], key=lambda x: x["land_bytes_per_px"])
    pfx_05sig = sorted([p for p in lp_pfx if "0.5sig" in p["label"]], key=lambda x: x["land_bytes_per_px"])
    if pfx_05sig:
        ax_c.plot(*xy(pfx_05sig, "recall_k16"), "-D", color="#0284c7", lw=1.9, ms=5.2, label="LPCodec1 prefix (K=16,32,64 @ 0.5σ)")
    if pfx_1sig:
        ax_c.plot(*xy(pfx_1sig, "recall_k16"), "--D", color="#0369a1", lw=1.4, ms=4.5, mfc="white", label="LPCodec1 prefix (K=16,32,64 @ 1.0σ)")

    mg = m_wi["LP1/LP2-Matryoshka-Graded"]
    ax_c.scatter([mg["land_bytes_per_px"]], [mg["prefixes"]["K16"]["recall_at_10"]], color="#d97706", marker="*", s=130, zorder=6, label="LPCodec1 graded — K=16 Recall@10")

    ax_c.plot(*xy(vq_2s, "recall_k16"), "-s", color="#b45309", lw=1.7, ms=4.5, label="2-stage Tessera-VQ — K=16 Recall@10")
    ax_c.plot(*xy(rvq_sw, "recall_k16"), "-P", color="#dc2626", lw=1.7, ms=4.8, label="Multi-stage RVQ — K=16 Recall@10")

    # Overlay spatially blocked Linear Macro-F1 (shows saturation down to ~0.1–1 B/px)
    ax_c.plot(*xy(lp_sub, "linear_f1"), ":", color="#065f46", lw=1.6, label="Linear probe Macro-F1 (LPCodec1 / RVQ)")
    ax_c.plot(*xy(rvq_sw, "linear_f1"), ":", color="#991b1b", lw=1.6)
    if grvq_wi:
        ax_c.plot(*xy(grvq_wi, "linear_f1"), "--H", color="#1d4ed8", lw=1.5, ms=4.0, mfc="white", label="GeoRVQ (v1.1) — Linear Macro-F1")
        g_mid = grvq_wi[6]  # 20-13-3
        ax_c.annotate(
            f"GeoRVQ Lin F1 = {g_mid['linear_f1']:.2f}\n({g_mid['payload_bytes_per_px']:.2f} B/px)",
            (g_mid["payload_bytes_per_px"], g_mid["linear_f1"]),
            xytext=(-78, 12), textcoords="offset points",
            fontsize=6.8, color="#1e40af", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.75),
        )

    if pfx_05sig:
        k16_pt = pfx_05sig[0]
        ax_c.annotate(
            f"Prefix K=16\n({k16_pt['land_bytes_per_px']:.1f} B, {k16_pt['recall_k16']:.2f})",
            (k16_pt["land_bytes_per_px"], k16_pt["recall_k16"]),
            xytext=(-22, 10), textcoords="offset points",
            fontsize=6.9, color="#0369a1", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.75),
        )
    vq512_pt = vq_2s[0]
    ax_c.annotate(
        f"Tessera-VQ Lin F1 = {vq512_pt['linear_f1']:.2f}\n({vq512_pt['land_bytes_per_px']:.2f} B/px)",
        (vq512_pt["land_bytes_per_px"], vq512_pt["linear_f1"]),
        xytext=(12, 9), textcoords="offset points",
        fontsize=6.8, color="#7f1d1d", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.7),
    )

    ax_c.set_ylim(-0.02, 1.04)
    ax_c.set_xlabel("Bytes per land pixel-year (log scale)")
    ax_c.set_ylabel("K=16 Recall@10 / Linear Macro-F1 ↑")
    ax_c.set_title("(c) Prefix retrieval (K=16) and linear classification (WI)", fontweight="bold")
    ax_c.legend(loc="lower right", fontsize=6.1, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (d): Worst-case component error (max |e|) & CPU encode speed (MB/s)
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    cfg_logx(ax_d)
    ax_d.set_yscale("log")

    ax_d.plot(*xy(lp_sub, "max_abs_err"), "-o", color="#059669", lw=2.0, ms=4.6, label="max |x̂ − x|/σ — LPCodec1 (strict bound)")
    if lp2_u:
        ax_d.plot(*xy(lp2_u, "max_abs_err"), "-d", color="#047857", lw=1.9, ms=4.5, alpha=0.5, label="max |x̂ − x|/σ — LPCodec2 proto (ZF-White)")
    ax_d.plot(*xy(vq_2s, "max_abs_err"), "-s", color="#b45309", lw=1.7, ms=4.4, label="max |x̂ − x|/σ — 2-stage Tessera-VQ")
    ax_d.plot(*xy(pq_sw, "max_abs_err"), "-v", color="#7c3aed", lw=1.5, ms=4.3, label="max |x̂ − x|/σ — Subspace PQ")
    ax_d.plot(*xy(rvq_sw, "max_abs_err"), "-P", color="#dc2626", lw=1.8, ms=4.8, label="max |x̂ − x|/σ — Multi-stage RVQ")
    if grvq_wi:
        ax_d.plot(*xy(grvq_wi, "max_over_rms"), "-H", color="#1d4ed8", lw=1.8, ms=4.5, label="max |x̂ − x|/σ — GeoRVQ (v1.1)")

    ax_d.set_ylim(0.006, 8.0)
    ax_d.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    ax_d.set_yticklabels(["0.01", "0.03", "0.10", "0.30", "1.0", "3.0"])
    ax_d.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_d.set_xlabel("Bytes per land pixel-year (log scale)")
    ax_d.set_ylabel("Worst-case component error max |x̂ − x| / σ_comp ↓")

    ax_d2 = ax_d.twinx()
    ax_d2.set_yscale("log")
    ax_d2.plot(*xy(lp_sub, "enc_mb_s"), "--o", color="#0284c7", lw=1.5, ms=4.0, mfc="white", label="CPU Enc MB/s — LPCodec1")
    ax_d2.plot(*xy(rvq_sw, "enc_mb_s"), "--P", color="#be123c", lw=1.5, ms=4.2, mfc="white", label="CPU Enc MB/s — Multi-stage RVQ")
    if grvq_wi:
        ax_d2.plot(
            *xy(grvq_wi, "cpu_dec_mb_s"), ":H", color="#1d4ed8", lw=1.4, ms=3.8, mfc="white",
            label=f"CPU Dec MB/s — GeoRVQ (GPU Enc {grvq_wi[-1]['gpu_enc_mb_s']:.0f})",
        )
    ax_d2.set_ylim(1.1, 2600.0)
    ax_d2.set_yticks([2, 10, 50, 250, 1500])
    ax_d2.set_yticklabels(["2", "10", "50", "250", "1500"])
    ax_d2.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_d2.set_ylabel("CPU throughput (MB/s, dashed/dotted) ↑", color="#0369a1")
    ax_d2.tick_params(axis="y", labelcolor="#0369a1")
    ax_d2.spines["top"].set_visible(False)

    ax_d.set_title("(d) Worst-case error (solid) and encode speed (dashed, WI)", fontweight="bold")
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=5.9, framealpha=0.92)

    OUT_XO_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_XO_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_XO_PDF, bbox_inches="tight")
    fig.savefig(OUT_XO_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_XO_PDF} and {OUT_XO_PNG}")


if __name__ == "__main__":
    main()
