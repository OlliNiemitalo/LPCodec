#!/usr/bin/env python3
"""Render publication-quality held-out evaluation charts from docs/experiments/heldout_results.json."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IN_JSON = pathlib.Path("docs/experiments/heldout_results.json")
OUT_DIR = pathlib.Path("docs/images/heldout")

COLORS = {
    "lpcodec1": "#0b6e4f",
    "ccsds123": "#8c2d19",
    "flac": "#d95f02",
    "png": "#e7298a",
    "zfp_rev": "#0284c7",
    "pcodec": "#386cb0",
    "blosc2_shf": "#7570b3",
    "blosc2_bit": "#a6761d",
    "zstd3": "#666666",
}


def agg(subset: list[dict], key: str) -> tuple[float, float, float] | None:
    if any(x["codecs"].get(key) is None for x in subset):
        return None
    orig = sum(x["nbytes"] for x in subset)
    comp = sum(x["codecs"][key]["bytes"] for x in subset)
    enc_s = sum(x["codecs"][key]["enc_s"] for x in subset)
    dec_s = sum(x["codecs"][key]["dec_s"] for x in subset)
    return orig / comp, (orig / 1e6) / enc_s, (orig / 1e6) / dec_s


def sub_mb_str(subset: list[dict], decimals: int = 0) -> str:
    mb = sum(x["nbytes"] for x in subset) / 1e6
    return f"{mb:.{decimals}f}M" if decimals == 0 else f"{mb:.{decimals}f} MB"


def plot_domain_bars(ds: list[dict]) -> None:
    by_name = {x["name"]: x for x in ds}
    primary = [x for x in ds if x.get("is_primary", True)]
    hsi_sub = [x for x in primary if x["origin_codec"] == "CCSDS123"]
    med_sub = [x for x in primary if x["origin_codec"] == "Zstd"]
    era_sub = [x for x in primary if x["origin_codec"] == "Blosc2"]
    air_raw = [x for x in primary if x["origin_codec"] == "PCodec"]
    air_cf = [by_name[n] for n in ("pco_airq_timestamp_cf_1d", "pco_airq_kafkats_cf_1d", "pco_airq_pm25_1d", "pco_airq_p03_cf_1d")]
    aud_sub = [x for x in primary if x["origin_codec"] == "FLAC"]
    lc_sub = [x for x in primary if x["origin_codec"] == "Categorical"]
    groups = [
        (f"HSI 3D Cubes\n(from CCSDS suite, {sub_mb_str(hsi_sub)})", hsi_sub),
        (f"Medical 2D/3D\n(from Silesia suite, {sub_mb_str(med_sub)})", med_sub),
        (f"ERA5 3D Float32\n(from Blosc2 suite, {sub_mb_str(era_sub)})", era_sub),
        (f"Air Quality 1D\n(raw Parquet, {sub_mb_str(air_raw)})", air_raw),
        (f"Air Quality 1D\n(CF unit-scaled, {sub_mb_str(air_cf)})", air_cf),
        (f"Audio 1D/2D PCM\n(from Xiph/FLAC, {sub_mb_str(aud_sub)})", aud_sub),
        (f"Land Cover 2D\n(ESA WorldCover, {sub_mb_str(lc_sub)})", lc_sub),
        (f"All {len(primary)} Held-Out\n(primary corpus, {sub_mb_str(primary)})", primary),
    ]

    series = [
        ("LPCodec1 (Default)", "lpcodec1_default_1t", COLORS["lpcodec1"]),
        ("PCodec-8", "pcodec_8_1t", COLORS["pcodec"]),
        ("Blosc2-Zstd (ByteShf)", "blosc2_zstd3_shf_1t", COLORS["blosc2_shf"]),
        ("Zstd-3", "zstd_3_1t", COLORS["zstd3"]),
        ("ZFP-Rev (f32/i64)", "zfp_rev_1t", COLORS["zfp_rev"]),
        ("FLAC (16-bit PCM)", "flac_1t", COLORS["flac"]),
        ("CCSDS 123.0-B-2", "ccsds123_1t", COLORS["ccsds123"]),
        ("PNG (level 6, 2D)", "png_6_1t", COLORS["png"]),
    ]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(14.4, 5.9),
        dpi=180,
        gridspec_kw={"height_ratios": [1.0, 2.35], "hspace": 0.07},
    )
    x = np.arange(len(groups))
    width = 0.125
    y_bot_max = 7.35
    y_top_min, y_top_max = 15.0, 30.5

    labeled = set()
    for g_idx, (_, subset) in enumerate(groups):
        present = []
        for label, key, color in series:
            res = agg(subset, key)
            if res is not None:
                present.append((label, key, color, res[0]))
        m = len(present)
        for j, (label, key, color, bv) in enumerate(present):
            bx = x[g_idx] + (j - (m - 1) / 2) * width
            bar_label = label if key not in labeled else None
            labeled.add(key)
            ax_bot.bar([bx], [bv], width=width * 0.90, color=color, edgecolor="white", linewidth=0.5)
            ax_top.bar([bx], [bv], width=width * 0.90, label=bar_label, color=color, edgecolor="white", linewidth=0.5)
            lbl_txt = f"{bv:.2f}x" if bv < 10 else f"{bv:.1f}x"
            fw = "bold" if key == "lpcodec1_default_1t" else "normal"
            if bv <= y_bot_max:
                ax_bot.text(
                    bx,
                    bv + 0.12,
                    lbl_txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    rotation=90,
                    color="#222222",
                    fontweight=fw,
                )
            else:
                ax_top.text(
                    bx,
                    bv + 0.45,
                    lbl_txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    rotation=90,
                    color="#222222",
                    fontweight=fw,
                )

    ax_top.set_ylim(y_top_min, y_top_max)
    ax_bot.set_ylim(0.0, y_bot_max)
    ax_top.set_yticks([16, 20, 24, 28])
    ax_bot.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    fig.supylabel("Compression Ratio (linear scale, split y-axis; higher is better)", fontsize=9.8, x=0.012)
    ax_top.set_title(
        "Held-Out Lossless Evaluation Across 6 Domains + CF-Prepared Air Quality",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    for a in (ax_top, ax_bot):
        a.grid(axis="y", linestyle="--", alpha=0.3)
        a.set_axisbelow(True)
        a.spines["right"].set_visible(False)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Diagonal break marks (`//`) on the left y-axis spine
    d = 0.008
    kwargs_top = dict(transform=ax_top.transAxes, color="#333333", clip_on=False, linewidth=1.1)
    ax_top.plot((-d, +d), (-d * 2.35, +d * 2.35), **kwargs_top)
    kwargs_bot = dict(transform=ax_bot.transAxes, color="#333333", clip_on=False, linewidth=1.1)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), **kwargs_bot)

    airq_i64 = [x for x in air_raw if x["dtype"] == "int64"]
    zfp_airq_r = agg(airq_i64, "zfp_rev_1t")[0]
    xray_ds = by_name["silesia_xray_2d"]
    png_xray_r = xray_ds["nbytes"] / xray_ds["codecs"]["png_6_1t"]["bytes"]
    ax_top.legend(loc="upper left", ncol=4, frameon=True, framealpha=0.94, fontsize=8.0)
    ax_top.text(
        0.77,
        0.88,
        f"ZFP-Rev, FLAC, CCSDS 123 & PNG shown where\nformat-applicable (ZFP {zfp_airq_r:.2f}x AirQ i64; PNG {png_xray_r:.2f}x X-ray)",
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )

    fig.subplots_adjust(left=0.055, right=0.99, top=0.91, bottom=0.11, hspace=0.07)
    out = OUT_DIR / "heldout_ratios_by_domain.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_pareto(ds: list[dict]) -> None:
    ds = [x for x in ds if x.get("is_primary", True)]
    imaging = [x for x in ds if x["codecs"]["ccsds123_1t"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=180)

    # Panel A: All 15 held-out arrays (Decode MB/s vs Weighted Ratio)
    ax = axes[0]
    pts_all = [
        ("LPCodec1 Default (1T)", "lpcodec1_default_1t", COLORS["lpcodec1"], "s", (10, -26)),
        ("LPCodec1 Best (1T)", "lpcodec1_best_1t", COLORS["lpcodec1"], "^", (10, 12)),
        ("LPCodec1 Default (MT)", "lpcodec1_default_mt", COLORS["lpcodec1"], "D", (10, 6)),
        ("PCodec-8 (1T)", "pcodec_8_1t", COLORS["pcodec"], "P", (10, 4)),
        ("Blosc2-Zstd Shf (1T)", "blosc2_zstd3_shf_1t", COLORS["blosc2_shf"], "v", (-85, 10)),
        ("Blosc2-Zstd Shf (MT)", "blosc2_zstd3_shf_mt", COLORS["blosc2_shf"], "D", (-82, 12)),
        ("Blosc2-Zstd Bit (1T)", "blosc2_zstd3_bit_1t", COLORS["blosc2_bit"], "v", (8, -10)),
        ("Zstd-3 (1T)", "zstd_3_1t", COLORS["zstd3"], "X", (-54, -14)),
        ("Zstd-9 (1T)", "zstd_9_1t", COLORS["zstd3"], "o", (-54, 6)),
    ]
    for label, key, color, marker, offset in pts_all:
        ratio, enc_mbs, dec_mbs = agg(ds, key)
        ax.scatter([dec_mbs], [ratio], s=72, color=color, marker=marker, edgecolors="white", linewidth=0.7, zorder=4)
        ax.annotate(
            f"{label}\n({ratio:.2f}x)",
            (dec_mbs, ratio),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3,
            color=color,
            fontweight="bold" if "LPCodec1 Default" in label else "normal",
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.45, lw=0.7) if abs(offset[1]) >= 12 else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(110, 18000)
    ax.set_ylim(1.52, 2.62)
    ax.set_xlabel("Decode Throughput (MB/s, log scale)", fontsize=9.5)
    ax.set_ylabel("Weighted Compression Ratio", fontsize=9.5)
    ax.set_title(f"A. All {len(ds)} Held-Out Arrays ({sub_mb_str(ds, 1)}, 1D–3D)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: 2D/3D 16-bit Imaging Arrays (HSI + Silesia Medical) including CCSDS 123.0-B-2 & FLAC
    ax = axes[1]
    pts_img = [
        ("CCSDS 123.0-B-2 (1T)", "ccsds123_1t", COLORS["ccsds123"], "*", (8, -28)),
        ("LPCodec1 Default (1T)", "lpcodec1_default_1t", COLORS["lpcodec1"], "s", (-45, -36)),
        ("LPCodec1 Best (1T)", "lpcodec1_best_1t", COLORS["lpcodec1"], "^", (-38, 16)),
        ("LPCodec1 Default (MT)", "lpcodec1_default_mt", COLORS["lpcodec1"], "D", (12, -26)),
        ("LPCodec1 Best (MT)", "lpcodec1_best_mt", COLORS["lpcodec1"], "^", (12, 12)),
        ("PCodec-8 (1T)", "pcodec_8_1t", COLORS["pcodec"], "P", (10, 6)),
        ("FLAC (1T)", "flac_1t", COLORS["flac"], "o", (8, -6)),
        ("Blosc2-Zstd Shf (1T)", "blosc2_zstd3_shf_1t", COLORS["blosc2_shf"], "v", (-78, -24)),
        ("Blosc2-Zstd Shf (MT)", "blosc2_zstd3_shf_mt", COLORS["blosc2_shf"], "D", (-80, 12)),
        ("Zstd-3 (1T)", "zstd_3_1t", COLORS["zstd3"], "X", (-54, -12)),
    ]
    for label, key, color, marker, offset in pts_img:
        ratio, enc_mbs, dec_mbs = agg(imaging, key)
        size = 115 if marker == "*" else 72
        ax.scatter([dec_mbs], [ratio], s=size, color=color, marker=marker, edgecolors="white", linewidth=0.7, zorder=4)
        ax.annotate(
            f"{label}\n({ratio:.2f}x)",
            (dec_mbs, ratio),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.3,
            color=color,
            fontweight="bold" if ("LPCodec1 Default" in label or "CCSDS" in label) else "normal",
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.45, lw=0.7) if abs(offset[1]) >= 12 else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(10, 18000)
    ax.set_ylim(1.45, 3.04)
    ax.set_xlabel("Decode Throughput (MB/s, log scale)", fontsize=9.5)
    ax.set_ylabel("Weighted Compression Ratio", fontsize=9.5)
    ax.set_title(f"B. {len(imaging)} 2D/3D 16-bit Imaging Arrays ({sub_mb_str(imaging, 1)}, incl. CCSDS 123 & FLAC)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Held-Out Compression Ratio vs. Decode Throughput Pareto Frontier", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    out = OUT_DIR / "heldout_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(IN_JSON.read_text())
    ds = data["datasets"]
    plot_domain_bars(ds)
    plot_pareto(ds)


if __name__ == "__main__":
    main()
