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

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.0), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.92, bottom=0.08, wspace=0.23, hspace=0.32)
    fig.suptitle(
        "TESSERA v2 Earth-Embedding Case Study — Inland (100% Land) vs. Coastal Cubes, Rate–Utility, Dithering & Cloud I/O",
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
        sub_left.set_xticklabels(["0", "2.56", "5.12 km"], fontsize=7.0)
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
        sub_right.set_xticklabels(["0", "2.56", "5.12 km"], fontsize=7.0)
        sub_right.set_yticks([])

    ax_a.set_title("(a) TESSERA v2 RGB [0:3]: Inland Pure-Land vs. Coastal Sparsity", fontweight="bold", pad=8)

    # ------------------------------------------------------------------
    # Panel (b): Storage Bytes / Valid Land Pixel vs. K=128 Recall@10
    #            comparing 100%-Land WI Driftless (solid) & Coastal CA Delta (dashed)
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

    ax_b.plot(xs_wi, ys_wi, "-o", color="#059669", lw=2.1, ms=6.0, label="Holistic LPCodec1 + SubDith — WI 100% Land (K=128)")
    if has_wi:
        ax_b.plot(
            xs_ca, ys_ca, "--o", color="#0d9488", lw=1.6, ms=5.2, mfc="white", mew=1.4,
            label="Holistic LPCodec1 + SubDith — CA Coastal (K=128)",
        )

    baseline_specs = [
        ("Raw NPY", "TESSERA-NPY-Int8+Scale", "#475569", "D", (2, -52)),
        ("PreCast F16+B2", "PreCast-F16+B2Shf", "#9333ea", "^", (-54, 10)),
        ("PreCast BF16+B2", "PreCast-BF16+B2Shf", "#7c3aed", "v", (-18, -34)),
        ("dClimate v1.1", "dClimate-v1.1-Int8+Scale", "#dc2626", "P", (-36, -34)),
        ("ADR-031 v2", "dClimate-ADR031-v2-Zstd1", "#ea580c", "X", (-14, 13)),
        ("Int8+Scale + LP1", "TESSERA-Int8+Scale-LP1", "#0284c7", "p", (-58, 13)),
    ]
    for short_lbl, m_key, col, mk, (dx, dy) in baseline_specs:
        e_wi = m_wi[m_key]
        bx_w = e_wi["land_bytes_per_px"]
        by_w = e_wi["prefixes"]["K128"]["recall_at_10"]
        ax_b.scatter([bx_w], [by_w], color=col, marker=mk, s=68, zorder=5)
        if has_wi:
            e_ca = m_ca[m_key]
            bx_c = e_ca["land_bytes_per_px"]
            by_c = e_ca["prefixes"]["K128"]["recall_at_10"]
            ax_b.scatter([bx_c], [by_c], edgecolors=col, facecolors="white", marker=mk, s=52, linewidths=1.3, zorder=4)
            ax_b.plot([bx_w, bx_c], [by_w, by_c], ":", color=col, lw=0.85, alpha=0.6)
            lbl_txt = f"{short_lbl}\n({fmt_bpx(bx_w)} land / {fmt_bpx(bx_c)} coast)"
        else:
            lbl_txt = f"{short_lbl}\n({fmt_bpx(bx_w)}/px)"
        ax_b.annotate(
            lbl_txt, (bx_w, by_w), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.6, color=col, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65),
        )

    mg_wi = m_wi["LP1/LP2-Matryoshka-Graded"]
    lp05_wi = resolve_method(m_wi, wi_aliases, "LP1-0.5sig-SubDith")
    lp10_wi = resolve_method(m_wi, wi_aliases, "LP1-1.0sig-SubDith")
    mg_gain_k16 = 100.0 * (mg_wi["prefixes"]["K16"]["recall_at_10"] - lp05_wi["prefixes"]["K16"]["recall_at_10"])
    ax_b.scatter(
        [mg_wi["land_bytes_per_px"]], [mg_wi["prefixes"]["K16"]["recall_at_10"]],
        color="#d97706", marker="*", s=145, zorder=6,
        label=f"Matryoshka-Graded K=16 ({mg_gain_k16:+.1f}% vs flat 0.5σ)",
    )
    ax_b.annotate(
        f"Matryoshka-Graded K=16\n({fmt_bpx(mg_wi['land_bytes_per_px'])}/px, R@10={mg_wi['prefixes']['K16']['recall_at_10']:.3f})",
        (mg_wi["land_bytes_per_px"], mg_wi["prefixes"]["K16"]["recall_at_10"]),
        xytext=(16, -42), textcoords="offset points",
        fontsize=6.7, fontweight="bold", color="#b45309",
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=0.95),
    )

    ax_b.annotate(
        r"$0.5\sigma_{\mathrm{obs}}$" + f"\n({fmt_bpx(lp05_wi['land_bytes_per_px'])})",
        (lp05_wi["land_bytes_per_px"], lp05_wi["prefixes"]["K128"]["recall_at_10"]),
        xytext=(-32, 16), textcoords="offset points", fontsize=6.7, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.65, alpha=0.65),
    )
    ax_b.annotate(
        r"$1.0\sigma_{\mathrm{obs}}$" + f"\n({fmt_bpx(lp10_wi['land_bytes_per_px'])})",
        (lp10_wi["land_bytes_per_px"], lp10_wi["prefixes"]["K128"]["recall_at_10"]),
        xytext=(12, -16), textcoords="offset points", fontsize=6.7, color="#065f46", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#059669", lw=0.65, alpha=0.65),
    )

    ax_b.set_xlim(18, 242)
    ax_b.set_ylim(0.57, 1.055)
    ax_b.set_xlabel("Compressed Archive Cost per Valid Land Pixel (B / pixel; raw float32 = 512 B)")
    ax_b.set_ylabel("Cosine k-NN Retrieval Recall@10 vs. Exact FP32")
    ax_b.set_title("(b) Rate–Retrieval Frontier: 100%-Land Inland (Solid) vs. Coastal (Hollow)", fontweight="bold")
    ax_b.legend(loc="lower right", fontsize=6.8, framealpha=0.92)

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
    terr_wi = [extra_wi[k]["terracing_pct"] for k in keys_c]
    terr_ca = [extra_ca[k]["terracing_pct"] for k in keys_c]
    xpos = np.arange(len(cats))
    bw = 0.34
    bars_wi = ax_c.bar(xpos - bw / 2, terr_wi, width=bw, color="#059669", edgecolor="#064e3b", linewidth=0.6, label="Terracing % — WI 100% Land")
    bars_ca = ax_c.bar(xpos + bw / 2, terr_ca, width=bw, color="#94a3b8", edgecolor="#334155", linewidth=0.6, label="Terracing % — CA Coastal")
    for idx_b in range(len(cats)):
        vmax = max(terr_wi[idx_b], terr_ca[idx_b])
        lbl = f"{terr_wi[idx_b]:.1f}%" if terr_wi[idx_b] >= 1.0 else f"{terr_wi[idx_b]:.2f}%"
        ax_c.text(xpos[idx_b], vmax + 0.9, lbl, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0f172a")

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
    sub_10_max = max(extra_wi["LP1-1.0sig-SubDith"]["terracing_pct"], extra_ca["LP1-1.0sig-SubDith"]["terracing_pct"])
    ax_c.set_xticks(xpos)
    ax_c.set_xticklabels(cats)
    ax_c.set_ylim(0, peak_undith * 1.24)
    ax_c.set_ylabel("Spatial Zero-Gradient Terracing (%) ↓")
    ax_c.set_title(f"(c) Plateau Terracing ({peak_undith:.1f}% → {sub_10_max:.2f}%) & Cross-Revisit Stability", fontweight="bold")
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
        ("LP1/LP2 Graded\n(Matryoshka, 1 arr)", "LP1/LP2-Matryoshka-Graded", "#d97706"),
    ]
    q_labels = ["Full 3-Yr 4D Cube\n(100% Land, 3×512²×128)", "1-Yr K=16 Prefix\n(Scene Map)", "64×64 Parcel Box\n(1-Yr, K=32)"]
    gx = np.arange(len(q_labels))
    width = 0.155
    max_kb = 1.0
    for idx, (m_lbl, m_key, col) in enumerate(io_methods):
        entry = resolve_method(m_wi, wi_aliases, m_key)
        vals_kb = [
            entry["compressed_bytes"] / 1000.0,
            entry["k16_1yr_bytes"] / 1000.0,
            entry["roi64_k32_bytes"] / 1000.0,
        ]
        max_kb = max(max_kb, max(vals_kb))
        offs = gx + (idx - 2) * width
        rects = ax_d.bar(offs, vals_kb, width=width, color=col, label=m_lbl, edgecolor="#1e293b", linewidth=0.5)
        for r, v in zip(rects, vals_kb):
            txt = f"{v/1000:.1f}M" if v >= 1000 else f"{v:.0f}K"
            ax_d.text(r.get_x() + r.get_width() / 2.0, v * 1.08, txt, ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold")

    e_v1_wi = resolve_method(m_wi, wi_aliases, "dClimate-v1.1-Int8+Scale")
    e_adr_wi = resolve_method(m_wi, wi_aliases, "dClimate-ADR031-v2-Zstd1")
    e_lp05_wi = resolve_method(m_wi, wi_aliases, "LP1-0.5sig-SubDith")
    k16_ratio_v1 = e_v1_wi["k16_1yr_bytes"] / e_lp05_wi["k16_1yr_bytes"]
    roi_ratio_adr = e_adr_wi["roi64_k32_bytes"] / e_lp05_wi["roi64_k32_bytes"]
    roi_ratio_v1 = e_v1_wi["roi64_k32_bytes"] / e_lp05_wi["roi64_k32_bytes"]

    ax_d.set_yscale("log")
    ax_d.set_ylim(20, max_kb * 3.8)
    ax_d.set_xticks(gx)
    ax_d.set_xticklabels(q_labels)
    ax_d.set_ylabel("Transferred Store Bytes (KB, log scale) ↓")
    ax_d.set_title(
        f"(d) 100%-Land Zarr v3 I/O ({k16_ratio_v1:.0f}× Less K=16 I/O vs v1.1; {roi_ratio_adr:.1f}×–{roi_ratio_v1:.0f}× Less Parcel I/O)",
        fontweight="bold",
    )
    ax_d.legend(loc="upper right", fontsize=6.7, ncol=1, framealpha=0.92)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
