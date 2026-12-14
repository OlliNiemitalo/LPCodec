#!/usr/bin/env python3
"""Generate all publication-grade vector PDF figures for `paper/main.tex` (and companion
PNGs under `docs/images/`) from checked-in JSON experiment artifacts and benchmark arrays.

Outputs:
  - `paper/fig_corpus_gallery.pdf` (+ `docs/images/corpus_gallery.png`)
  - `paper/fig_pareto_dev.pdf`
  - `paper/fig_heldout.pdf`
  - `paper/fig_lossy_vs_bitdepth.pdf`
  - `paper/fig_noise_moments_psd.pdf`
  - `paper/fig_dither_practical.pdf` (+ `docs/images/dither_practical_sst.png`)
  - `paper/fig_micro_sensor.pdf`
"""

from __future__ import annotations

import json
import pathlib

import lpcodec
from lpcodec import Dither, Tolerance
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PAPER_DIR = pathlib.Path("paper")
EXP_DIR = pathlib.Path("docs/experiments")
IMG_DIR = pathlib.Path("docs/images")
DEV_DIR = pathlib.Path("tmp/sample_data")
HELDOUT_DIR = pathlib.Path("tmp/heldout_data")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.38, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def pareto_frontier(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    pts = sorted(zip(xs, ys), key=lambda t: (-t[0], -t[1]))
    front = []
    best_y = -1e18
    for x, y in pts:
        if y > best_y + 1e-9:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda t: t[0])
    return [p[0] for p in front], [p[1] for p in front]


def build_fig_pareto_dev() -> None:
    pts = {p["id"]: p for p in json.loads((EXP_DIR / "pareto_results.json").read_text())}
    pco_ds = [d for d in pts["pco8"]["datasets"] if d.get("enc_bytes", 0) > 0]
    n_pco = len(pco_ds)
    pco_mb = sum(d["raw_bytes"] for d in pco_ds) / 1e6
    n_all = pts["ladder_7_signmag"]["n_datasets"]
    all_mb = pts["ladder_7_signmag"]["raw_bytes"] / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # Panel A: Decode throughput vs Compression Ratio on 33 shared Pcodec-supported datasets
    ax = axes[0]
    style_ax(ax)
    ax.set_xscale("log")
    selected = [
        ("zstd3", "Zstd-3", "#64748b", "s", 52, (-42, -13)),
        ("zstd9", "Zstd-9", "#94a3b8", "s", 46, (7, -4)),
        ("bitshuf_zstd3", "BitShuf+Zstd-3", "#8b5cf6", "^", 58, (7, -4)),
        ("byteshuf_zstd3", "ByteShuf+Zstd-3", "#0284c7", "^", 62, (-88, -11)),
        ("pco0", "PCodec-0", "#f59e0b", "D", 55, (-54, 5)),
        ("pco8", "PCodec-8", "#d97706", "D", 72, (-56, 8)),
        ("ladder_0_min", "LPCodec1 Min (1T)", "#9ca3af", "o", 50, (7, -9)),
        ("effort_fast", "LPCodec1 Fast (1T)", "#34d399", "o", 60, (-86, -12)),
        ("ladder_7_signmag", "LPCodec1 Default (1T)", "#059669", "*", 145, (-52, 11)),
        ("effort_fast_mt", "LPCodec1 Fast (MT)", "#14b8a6", "P", 75, (-88, -13)),
        ("default_mt", "LPCodec1 Default (MT)", "#047857", "*", 165, (-62, 12)),
    ]
    st_ids = {"zstd3", "zstd9", "bitshuf_zstd3", "byteshuf_zstd3", "pco0", "pco8", "ladder_0_min", "effort_fast", "ladder_7_signmag"}
    xs_all, ys_all, xs_1t, ys_1t = [], [], [], []
    for pid, lbl, color, marker, sz, (dx, dy) in selected:
        x, y = pts[pid]["pco27_dec_mb_s"], pts[pid]["pco27_weighted_ratio"]
        xs_all.append(x)
        ys_all.append(y)
        if pid in st_ids:
            xs_1t.append(x)
            ys_1t.append(y)
        ax.scatter(x, y, c=color, marker=marker, s=sz, zorder=5, edgecolors="white", linewidths=0.6)
        ax.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if "Default" in lbl or pid == "pco8" else "normal",
            color="#1e293b",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6) if (abs(dx) > 14 or abs(dy) > 10) else None,
        )
    fx1, fy1 = pareto_frontier(xs_1t, ys_1t)
    fxm, fym = pareto_frontier(xs_all, ys_all)
    ax.plot(fx1, fy1, "--", lw=1.2, color="#0f766e", alpha=0.7, label="1T Pareto frontier")
    ax.plot(fxm, fym, ":", lw=1.35, color="#047857", alpha=0.9, label="Overall frontier (+MT)")
    ax.set_xlim(75, 4200)
    ax.set_ylim(1.04, 2.34)
    ax.set_xlabel("Decode Throughput (MB/s, log scale)")
    ax.set_ylabel("Compression Ratio (uncompressed / compressed)")
    ax.set_title(f"(a) Development Suite vs. Baselines ({n_pco} Shared Arrays, {pco_mb:.1f} MB)", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel B: Feature build-up ladder & rejected alternatives on all 36 scalar datasets (1T)
    ax = axes[1]
    style_ax(ax)
    ladder = [
        ("ladder_0_min", "0. Minimal", (-48, 6)),
        ("ladder_1_order", "1. +Order", (-50, -9)),
        ("ladder_2_dec", "2. +DecFloat", (-58, -4)),
        ("ladder_3_sparse", "3. +Sparse/Bg", (7, -5)),
        ("ladder_4_corrsc", "4. +CorrSC", (-56, -4)),
        ("ladder_5_slicek", "5. +SliceK", (-50, 6)),
        ("ladder_6_rice", "6. +Rice16", (8, -9)),
        ("ladder_7_signmag", "7. +SignMag [Default]", (-68, 16)),
    ]
    lx = [pts[i]["dec_mb_s"] for i, _, _ in ladder]
    ly = [pts[i]["weighted_ratio"] for i, _, _ in ladder]
    ax.plot(lx, ly, color="#2563eb", lw=1.6, alpha=0.8, label="Accepted feature ladder (0 -> 7)")
    for i in range(len(lx) - 1):
        ax.annotate("", xy=(lx[i + 1], ly[i + 1]), xytext=(lx[i], ly[i]),
                    arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0, shrinkA=4, shrinkB=5))
    for pid, lbl, (dx, dy) in ladder:
        is_def = pid == "ladder_7_signmag"
        ax.scatter(
            pts[pid]["dec_mb_s"], pts[pid]["weighted_ratio"],
            c="#047857" if is_def else "#2563eb", marker="*" if is_def else "o",
            s=155 if is_def else 50, zorder=6, edgecolors="white", linewidths=0.7,
        )
        ax.annotate(
            lbl, (pts[pid]["dec_mb_s"], pts[pid]["weighted_ratio"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, fontweight="bold" if is_def else "normal",
            color="#064e3b" if is_def else "#1e3a8a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.55) if abs(dy) > 10 else None,
        )
    rejected = [
        ("alt_q8", "LPCodec0 Q8", (7, -10)),
        ("alt_freerun_kalman", "FreeRunKalman", (7, 2)),
        ("alt_kalman_ma1", "Kalman MA1", (7, 7)),
    ]
    for idx, (pid, lbl, (dx, dy)) in enumerate(rejected):
        ax.scatter(
            pts[pid]["dec_mb_s"], pts[pid]["weighted_ratio"],
            c="#dc2626", marker="X", s=62, zorder=5, edgecolors="white", linewidths=0.6,
            label="Rejected LPCodec0 designs" if idx == 0 else None,
        )
        ax.annotate(lbl, (pts[pid]["dec_mb_s"], pts[pid]["weighted_ratio"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.2, color="#991b1b")
    ax.set_xlim(94, 206)
    ax.set_ylim(1.90, 2.135)
    ax.set_xlabel("Single-Thread Decode Throughput (MB/s)")
    ax.set_ylabel(f"Compression Ratio ({n_all} Scalar Arrays, {all_mb:.1f} MB)")
    ax.set_title("(b) Feature Ablation Ladder & Rejected Designs (1T)", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_pareto_dev.pdf")
    plt.close(fig)


def build_fig_heldout() -> None:
    data = json.loads((EXP_DIR / "heldout_results.json").read_text())
    ds = data["datasets"]
    by_name = {x["name"]: x for x in ds}
    primary = [x for x in ds if x.get("is_primary", True)]

    def agg(subset: list[dict], key: str):
        if any(x["codecs"].get(key) is None for x in subset):
            return None
        orig = sum(x["nbytes"] for x in subset)
        comp = sum(x["codecs"][key]["bytes"] for x in subset)
        dec_s = sum(x["codecs"][key]["dec_s"] for x in subset)
        return orig / comp, (orig / 1e6) / dec_s

    fig = plt.figure(figsize=(12.4, 4.75))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.58, 1.0], wspace=0.22)
    left_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[1.0, 2.35], hspace=0.08
    )
    ax0_top = fig.add_subplot(left_gs[0])
    ax0_bot = fig.add_subplot(left_gs[1], sharex=ax0_top)
    ax1 = fig.add_subplot(outer[1])

    # Panel A: Domain bar chart on linear compression-ratio scale with split y-axis for Land Cover 2D
    def mb_tag(sub: list[dict], unit: str = "M", dec: int = 0) -> str:
        v = sum(x["nbytes"] for x in sub) / 1e6
        return f"{v:.{dec}f}{unit}"

    hsi_s = [x for x in primary if x["origin_codec"] == "CCSDS123"]
    med_s = [x for x in primary if x["origin_codec"] == "Zstd"]
    era_s = [x for x in primary if x["origin_codec"] == "Blosc2"]
    aq_raw = [x for x in primary if x["origin_codec"] == "PCodec"]
    aq_cf = [by_name[n] for n in ("pco_airq_timestamp_cf_1d", "pco_airq_kafkats_cf_1d", "pco_airq_pm25_1d", "pco_airq_p03_cf_1d")]
    aud_s = [x for x in primary if x["origin_codec"] == "FLAC"]
    lc_s = [x for x in primary if x["origin_codec"] == "Categorical"]
    groups = [
        (f"HSI 3D\n(CCSDS, {mb_tag(hsi_s)})", hsi_s),
        (f"Medical\n(Silesia, {mb_tag(med_s)})", med_s),
        (f"ERA5 f32\n(Blosc2, {mb_tag(era_s)})", era_s),
        (f"AirQ Raw\n(Parquet, {mb_tag(aq_raw)})", aq_raw),
        (f"AirQ CF\n(scaled, {mb_tag(aq_cf)})", aq_cf),
        (f"Audio\n(Xiph, {mb_tag(aud_s)})", aud_s),
        (f"LandCov\n(ESA u8, {mb_tag(lc_s)})", lc_s),
        (f"All {len(primary)}\n({mb_tag(primary, ' MB')})", primary),
    ]
    series = [
        ("LPCodec1", "lpcodec1_default_1t", "#0b6e4f"),
        ("PCodec-8", "pcodec_8_1t", "#386cb0"),
        ("Blosc2-Shf", "blosc2_zstd3_shf_1t", "#7570b3"),
        ("Zstd-3", "zstd_3_1t", "#666666"),
        ("ZFP-Rev", "zfp_rev_1t", "#0284c7"),
        ("FLAC", "flac_1t", "#d95f02"),
        ("CCSDS 123", "ccsds123_1t", "#8c2d19"),
        ("PNG-6", "png_6_1t", "#e7298a"),
    ]
    x = np.arange(len(groups))
    width = 0.13
    y_bot_max = 7.35
    y_top_min, y_top_max = 15.0, 30.5
    labeled = set()
    for g_idx, (_, subset) in enumerate(groups):
        present = []
        for lbl, key, col in series:
            r = agg(subset, key)
            if r is not None:
                present.append((lbl, key, col, r[0]))
        m = len(present)
        for j, (lbl, key, col, bv) in enumerate(present):
            bx = x[g_idx] + (j - (m - 1) / 2) * width
            bl = lbl if key not in labeled else None
            labeled.add(key)
            ax0_bot.bar([bx], [bv], width=width * 0.90, color=col, edgecolor="white", linewidth=0.45)
            ax0_top.bar([bx], [bv], width=width * 0.90, label=bl, color=col, edgecolor="white", linewidth=0.45)
            txt = f"{bv:.2f}x" if bv < 10 else f"{bv:.1f}x"
            fw = "bold" if key == "lpcodec1_default_1t" else "normal"
            if bv <= y_bot_max:
                ax0_bot.text(bx, bv + 0.13, txt, ha="center", va="bottom", fontsize=5.9, rotation=90, fontweight=fw)
            else:
                ax0_top.text(bx, bv + 0.45, txt, ha="center", va="bottom", fontsize=5.9, rotation=90, fontweight=fw)

    for a in (ax0_top, ax0_bot):
        style_ax(a)
    ax0_top.spines["bottom"].set_visible(False)
    ax0_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax0_top.set_ylim(y_top_min, y_top_max)
    ax0_bot.set_ylim(0.0, y_bot_max)
    ax0_top.set_yticks([16, 20, 24, 28])
    ax0_bot.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax0_bot.set_xticks(x)
    ax0_bot.set_xticklabels([g[0] for g in groups], fontsize=7.3)
    ax0_bot.set_ylabel("Compression Ratio (linear, split y)")
    ax0_top.set_title("(a) Unseen Held-Out Suites + CF Air Quality", fontweight="bold")
    ax0_top.legend(loc="upper left", ncol=4, frameon=True, framealpha=0.94, fontsize=7.0)

    # Diagonal break marks (`//`) on left spine
    d_brk = 0.011
    ax0_top.plot((-d_brk, +d_brk), (-d_brk * 2.35, +d_brk * 2.35), transform=ax0_top.transAxes, color="#334155", clip_on=False, lw=1.0)
    ax0_bot.plot((-d_brk, +d_brk), (1 - d_brk, 1 + d_brk), transform=ax0_bot.transAxes, color="#334155", clip_on=False, lw=1.0)

    # Panel B: 5 2D/3D 16-bit Imaging Arrays (114.9 MB) Ratio vs Decode Speed
    style_ax(ax1)
    ax1.set_xscale("log")
    imaging = [x for x in primary if x["codecs"]["ccsds123_1t"] is not None]
    pts_img = [
        ("CCSDS 123.0-B-2 (1T)", "ccsds123_1t", "#8c2d19", "*", (7, -24)),
        ("LPCodec1 Default (1T)", "lpcodec1_default_1t", "#0b6e4f", "s", (-46, -30)),
        ("LPCodec1 Best (1T)", "lpcodec1_best_1t", "#0b6e4f", "^", (-40, 14)),
        ("LPCodec1 Default (MT)", "lpcodec1_default_mt", "#0b6e4f", "D", (8, -24)),
        ("LPCodec1 Best (MT)", "lpcodec1_best_mt", "#0b6e4f", "^", (8, 10)),
        ("PCodec-8 (1T)", "pcodec_8_1t", "#386cb0", "P", (8, 5)),
        ("FLAC (1T)", "flac_1t", "#d95f02", "o", (8, -5)),
        ("Blosc2-Shf (1T)", "blosc2_zstd3_shf_1t", "#7570b3", "v", (-70, -22)),
        ("Blosc2-Shf (MT)", "blosc2_zstd3_shf_mt", "#7570b3", "D", (-72, 10)),
        ("Zstd-3 (1T)", "Zstd" if False else "zstd_3_1t", "#666666", "X", (-46, -12)),
    ]
    for lbl, key, col, mk, (dx, dy) in pts_img:
        ratio, dec_mbs = agg(imaging, key)
        ax1.scatter([dec_mbs], [ratio], s=110 if mk == "*" else 62, color=col, marker=mk, edgecolors="white", lw=0.6, zorder=4)
        ax1.annotate(
            f"{lbl}\n({ratio:.2f}x)", (dec_mbs, ratio), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.8, color=col, fontweight="bold" if ("Default" in lbl or "CCSDS" in lbl) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.6) if abs(dy) >= 12 else None,
        )
    ax1.set_xlim(10, 18000)
    ax1.set_ylim(1.45, 3.04)
    ax1.set_xlabel("Decode Throughput (MB/s, log scale)")
    ax1.set_ylabel("Compression Ratio")
    ax1.set_title(f"(b) 16-bit 2D/3D Imaging ({mb_tag(imaging, ' MB', 1)}, incl. CCSDS 123)", fontweight="bold")

    fig.subplots_adjust(left=0.055, right=0.99, top=0.91, bottom=0.13)
    fig.savefig(PAPER_DIR / "fig_heldout.pdf")
    plt.close(fig)


def build_fig_lossy_vs_bitdepth() -> None:
    d = json.loads((EXP_DIR / "lossy_vs_bitdepth.json").read_text())
    eb = json.loads((EXP_DIR / "error_bounded_codecs.json").read_text())
    eb_rd = eb.get("rd_curves", {})
    by_name = {r["name"]: r for r in d["comparisons"]}
    rd = d["rd_curves"]
    f16d = {r["name"]: r for r in d["f16_dither_study"]["datasets"]}

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.3))

    # Panel A: Matched 10-bit mantissa precision (`f32 -> f16` vs `LPCodec1 f32 Rel(10)`) on 6 valid in-range datasets
    ax = axes[0, 0]
    style_ax(ax)
    in_range = [
        ("cmip6_ocean_thetao_4d", "CMIP6\nthetao"),
        ("cris_fs_lwir_4d", "CrIS\nLWIR"),
        ("jwst_smacs0723_nircam_3d", "JWST\nNIRCam"),
        ("era5_u10_wind_3d", "ERA5\nu10"),
        ("cris_fs_swir_4d", "CrIS\nSWIR"),
        ("sdo_hmi_bvec_4d", "SDO\nHMI B"),
    ]
    x = np.arange(len(in_range))
    w = 0.25
    b2_f16 = [by_name[n]["precast_f16"]["blosc2_shf_ratio"] for n, _ in in_range]
    lp_f16 = [by_name[n]["precast_f16"]["lpcodec1_f16_ratio"] for n, _ in in_range]
    lp_r10 = [by_name[n]["lpcodec1_rel10"]["ratio"] for n, _ in in_range]

    ax.bar(x - w, b2_f16, width=w * 0.92, color="#7570b3", label="Pre-cast f16 + Blosc2-Shf")
    ax.bar(x, lp_f16, width=w * 0.92, color="#94a3b8", label="Pre-cast f16 + LPCodec1")
    ax.bar(x + w, lp_r10, width=w * 0.92, color="#0b6e4f", label="f32 + LPCodec1 Rel(10)")
    for xi, v1, v2, v3 in zip(x, b2_f16, lp_f16, lp_r10):
        ax.text(xi - w, v1 + 0.22, f"{v1:.1f}x", ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.text(xi, v2 + 0.22, f"{v2:.1f}x", ha="center", va="bottom", fontsize=6.2, rotation=90)
        ax.text(xi + w, v3 + 0.22, f"{v3:.1f}x", ha="center", va="bottom", fontsize=6.2, rotation=90, fontweight="bold", color="#064e3b")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in in_range], fontsize=7.6)
    ax.set_ylim(0, 16.5)
    ax.set_ylabel("Compression Ratio vs. f32 Original")
    ax.set_title("(a) Matched 10-bit Mantissa (Undithered In-Range f32)", fontweight="bold")
    mslp_ovf = 100.0 * by_name["era5_mslp_3d"]["precast_f16"]["overflow_frac"]
    ligo_und = 100.0 * by_name["ligo_gw150914_strain_1d"]["precast_f16"]["underflow_zero_frac"]
    lidar_p99 = 100.0 * by_name["cloudnet_lidar_beta_2d"]["precast_f16"]["p99_rel_err"]
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)
    ax.text(
        0.98, 0.60,
        f"Out-of-range f16 failures:\n• ERA5 MSLP: {mslp_ovf:.0f}% +Inf\n• LIGO strain: {ligo_und:.0f}% 0.0\n• Lidar beta: {lidar_p99:.0f}% p99 rel err",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.7, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    # Panel B: User `f16` (undithered / +RPDF / +TPDF) vs `LPCodec1` Subtractive Dither on ERA5 SST
    ax = axes[0, 1]
    style_ax(ax)
    sst_d = f16d["era5_sst_canon_3d"]
    methods = [
        ("f16 Undith\n+ Blosc2", sst_d["f16_undithered"]["blosc2_shf_ratio"], sst_d["f16_undithered"]["max_abs_err"], sst_d["f16_undithered"]["terracing_pct"], "#7570b3"),
        ("f16 + RPDF\n+ Blosc2", sst_d["f16_add_rpdf"]["blosc2_shf_ratio"], sst_d["f16_add_rpdf"]["max_abs_err"], sst_d["f16_add_rpdf"]["terracing_pct"], "#d97706"),
        ("f16 + TPDF\n+ Blosc2", sst_d["f16_add_tpdf"]["blosc2_shf_ratio"], sst_d["f16_add_tpdf"]["max_abs_err"], sst_d["f16_add_tpdf"]["terracing_pct"], "#dc2626"),
        ("f16 + TPDF\n+ LPCodec1", sst_d["f16_add_tpdf"]["lpcodec1_f16_ratio"], sst_d["f16_add_tpdf"]["max_abs_err"], sst_d["f16_add_tpdf"]["terracing_pct"], "#f59e0b"),
        ("f32 LP Rel10\n+ SubDith", sst_d["lpcodec1_rel10_subtractive_dither"]["ratio"], sst_d["lpcodec1_rel10_subtractive_dither"]["max_abs_err"], sst_d["lpcodec1_rel10_subtractive_dither"]["terracing_pct"], "#10b981"),
        ("f32 LP Abs\n+ SubDith", sst_d["lpcodec1_abs_subtractive_dither"]["ratio"], sst_d["lpcodec1_abs_subtractive_dither"]["max_abs_err"], sst_d["lpcodec1_abs_subtractive_dither"]["terracing_pct"], "#0b6e4f"),
    ]
    xm = np.arange(len(methods))
    ratios_m = [m[1] for m in methods]
    cols_m = [m[4] for m in methods]
    ax.bar(xm, ratios_m, width=0.58, color=cols_m, edgecolor="white", lw=0.5)
    for xi, (_, r_v, mx_v, tr_v, col_v) in enumerate(methods):
        terr_lbl = f"{tr_v:.0f}% terr" if tr_v >= 1.0 else f"{tr_v:.2f}% terr"
        ax.text(
            xi, r_v + 0.7,
            f"{r_v:.1f}x\nMax {mx_v:.3f}K\n({terr_lbl})",
            ha="center", va="bottom", fontsize=6.3,
            fontweight="bold" if xi >= 4 else "normal",
            color="#064e3b" if xi >= 4 else ("#991b1b" if mx_v > 0.13 else "#334155"),
        )
    rpdf_mx = sst_d["f16_add_rpdf"]["max_abs_err"]
    tpdf_mx = sst_d["f16_add_tpdf"]["max_abs_err"]
    tpdf_tr = sst_d["f16_add_tpdf"]["terracing_pct"]
    rpdf_tr = sst_d["f16_add_rpdf"]["terracing_pct"]
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in methods], fontsize=7.1)
    ax.set_ylim(0, 41.5)
    ax.set_ylabel("Compression Ratio vs. f32 Original")
    ax.set_title("(b) ERA5 SST: User f16 (±Dither) vs. LPCodec1 SubDith", fontweight="bold")
    ax.text(
        0.02, 0.96,
        f"Additive dither before f16 2×–3×s MaxErr ({rpdf_mx:.2f}–{tpdf_mx:.2f} K)\nand STILL leaves {tpdf_tr:.0f}–{rpdf_tr:.0f}% 0.25 K lattice terracing!",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )

    # Panel C & D: Rate-Distortion (`Max Abs Error` vs `Ratio`) on `era5_u10_wind_3d` and `cris_fs_swir_4d`
    for ax, ds_key, title_str, unit in [
        (axes[1, 0], "era5_u10_wind_3d", "(c) ERA5 10m Wind (-28..+28 m/s)", "m/s"),
        (axes[1, 1], "cris_fs_swir_4d", "(d) CrIS SWIR Radiance (Zero-Cross)", "mW/(m²·sr·cm⁻¹)"),
    ]:
        style_ax(ax)
        ax.set_xscale("log")
        cur = rd[ds_key]
        abs_c = cur["abs_curve"]
        rel_c = cur["rel_curve"]
        f16_p = cur["precast_f16"]
        bf16_p = cur["precast_bf16"]

        ax.plot(
            [p["max_abs_err"] for p in abs_c], [p["ratio"] for p in abs_c],
            "-o", color="#0b6e4f", lw=1.9, ms=5.0, label="LPCodec1 Absolute", zorder=6,
        )
        ax.plot(
            [p["max_abs_err"] for p in rel_c], [p["ratio"] for p in rel_c],
            "--s", color="#2563eb", lw=1.35, ms=4.2, label="LPCodec1 Relative", zorder=5,
        )
        if ds_key in eb_rd:
            ec = eb_rd[ds_key]
            ax.plot([p["eb"] for p in ec["sz3_abs"]], [p["ratio"] for p in ec["sz3_abs"]], "-^", color="#ea580c", lw=1.35, ms=4.2, label="SZ3 3.4 ABS", zorder=4)
            ax.plot([p["eb"] for p in ec["sz2_abs"]], [p["ratio"] for p in ec["sz2_abs"]], ":d", color="#9333ea", lw=1.35, ms=4.2, label="SZ2 2.1 ABS", zorder=4)
            ax.plot([p["eb"] for p in ec["mgard_abs"]], [p["ratio"] for p in ec["mgard_abs"]], "-.P", color="#0284c7", lw=1.25, ms=4.5, label="MGARD 1.7 ABS", zorder=3)
            ax.plot([p["eb"] for p in ec["zfp_abs"]], [p["ratio"] for p in ec["zfp_abs"]], ":x", color="#64748b", lw=1.25, ms=4.5, label="ZFP 1.0 ABS", zorder=3)
        ax.scatter([f16_p["max_abs_err"]], [f16_p["blosc2_shf_ratio"]], c="#7570b3", marker="^", s=62, zorder=7, label="f16 + Blosc2-Shf")
        ax.scatter([bf16_p["max_abs_err"]], [bf16_p["blosc2_shf_ratio"]], c="#dc2626", marker="v", s=62, zorder=7, label="bf16 + Blosc2-Shf")
        ax.set_xlabel(f"Error Bound / Max |x̂ − x| ({unit}, log)")
        ax.set_ylabel("Compression Ratio")
        ax.set_title(title_str, fontweight="bold")
        ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2)

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_lossy_vs_bitdepth.pdf")
    plt.close(fig)


def build_fig_noise_moments_psd() -> None:
    d = json.loads((EXP_DIR / "noise_moments_psd.json").read_text())
    eb_pde = json.loads((EXP_DIR / "error_bounded_codecs.json").read_text())["pde_2d_study"]
    cond = d["conditional_moments"]
    pde = d["pde_2d"]
    f = np.array(cond["f_grid"])

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2))

    # (a) Conditional 2nd moment E[e^2 | f] / (Delta^2 / 12)
    ax = axes[0, 0]
    style_ax(ax)
    ax.plot(f, cond["undithered"]["mse_norm"], "-", color="#dc2626", lw=1.7, label="Undithered staircase")
    ax.plot(f, cond["nonsub_rpdf"]["mse_norm"], "--", color="#d97706", lw=1.5, label="Non-subtractive RPDF")
    ax.plot(f, cond["nonsub_tpdf"]["mse_norm"], ":", color="#7c3aed", lw=1.7, label="Non-subtractive TPDF (3× MSE)")
    ax.plot(f, cond["subtractive_rpdf"]["mse_norm"], "-", color="#0b6e4f", lw=2.2, label="LPCodec1 Subtractive RPDF")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.15, 3.45)
    ax.set_xlabel("Fractional Grid Phase  f = (x / Δ) mod 1")
    ax.set_ylabel("Conditional E[e² | f] / (Δ² / 12)")
    ax.set_title("(a) 2nd-Moment Signal Dependence (Heteroskedasticity)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # (b) Conditional 4th moment E[e^4 | f] / (Delta^4 / 80)
    ax = axes[0, 1]
    style_ax(ax)
    ax.plot(f, cond["undithered"]["m4_norm"], "-", color="#dc2626", lw=1.6, label="Undithered staircase")
    ax.plot(f, cond["nonsub_rpdf"]["m4_norm"], "--", color="#d97706", lw=1.5, label="Non-subtractive RPDF")
    ax.plot(f, cond["nonsub_tpdf"]["m4_norm"], ":", color="#7c3aed", lw=1.7, label="Non-subtractive TPDF (5×..20×)")
    ax.plot(f, cond["subtractive_rpdf"]["m4_norm"], "-", color="#0b6e4f", lw=2.2, label="LPCodec1 Subtractive RPDF (≈1.00)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, 22.0)
    ax.set_xlabel("Fractional Grid Phase  f = (x / Δ) mod 1")
    ax.set_ylabel("Conditional E[e⁴ | f] / (Δ⁴ / 80)")
    ax.set_title("(b) 4th-Moment Modulation (Even TPDF Couples to x)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # (c) Normalized 1D Wavenumber Error PSD S_ee(k) / mean(S_ee) (mean = 1.0)
    ax = axes[1, 0]
    style_ax(ax)
    ax.set_yscale("log")
    wn = np.arange(1, 65) * 4
    def norm_p(seq: list[float]) -> np.ndarray:
        a = np.array(seq, dtype=np.float64)
        return a / np.mean(a)
    ax.plot(wn, norm_p(eb_pde["sz3_abs"]["psd64"]), "-.", color="#ea580c", lw=1.4, label=f"SZ3 3.4 (RMSE={eb_pde['sz3_abs']['rmse']*1e3:.2f}mK, AC1={eb_pde['sz3_abs']['ac1']:+.2f})")
    ax.plot(wn, norm_p(eb_pde["mgard_abs"]["psd64"]), "--", color="#0284c7", lw=1.35, label=f"MGARD 1.7 (RMSE={eb_pde['mgard_abs']['rmse']*1e3:.2f}mK, AC1={eb_pde['mgard_abs']['ac1']:+.2f})")
    ax.plot(wn, norm_p(eb_pde["zfp_abs"]["psd64"]), ":", color="#64748b", lw=1.35, label=f"ZFP 1.0 (RMSE={eb_pde['zfp_abs']['rmse']*1e3:.2f}mK, 4×4 seams)")
    ax.plot(wn, norm_p(pde["undithered"]["psd64"]), "-", color="#dc2626", lw=1.5, label=f"LP1 Undith (RMSE={pde['undithered']['rmse']*1e3:.2f}mK, AC1={pde['undithered']['ac1']:+.2f})")
    ax.plot(wn, norm_p(pde["subtractive_rpdf"]["psd64"]), "-", color="#0b6e4f", lw=2.1, label=f"LP1 SubDith (RMSE={pde['subtractive_rpdf']['rmse']*1e3:.2f}mK, AC1={pde['subtractive_rpdf']['ac1']:+.3f})")
    ax.axhline(1.0, color="#334155", linestyle="--", lw=1.0, label="Unit-Mean White Reference (≡ 1.0)")
    ax.set_ylim(2e-3, 2.5e3)
    ax.set_xlabel("Spatial Wavenumber Bin k (cycles / 512 px)")
    ax.set_ylabel("Normalized Error PSD  S_ee(k) / S̄_ee  (log)")
    ax.set_title("(c) Normalized Error Spectrum (mean = 1.0)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.3)

    # (d) Normalized Multi-scale Regional Box-Averaging Error RMSE(M) / RMSE(1) vs 1 / sqrt(M)
    ax = axes[1, 1]
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    m_vals = np.array(pde["box_M"], dtype=np.float64)
    def norm_b(seq: list[float]) -> np.ndarray:
        a = np.array(seq, dtype=np.float64)
        return a / a[0]
    und_b = norm_b(pde["undithered"]["box_rmse"])
    und_exc64 = float(und_b[-1] * np.sqrt(m_vals[-1]))
    ax.plot(m_vals, norm_b(eb_pde["sz3_abs"]["box_rmse"]), "-.^", color="#ea580c", lw=1.45, ms=4.5, label=f"SZ3 3.4 ABS ({eb_pde['sz3_abs']['box64_over_own_white']:.0f}× excess at 64²)")
    ax.plot(m_vals, norm_b(eb_pde["zfp_abs"]["box_rmse"]), ":x", color="#64748b", lw=1.4, ms=4.8, label=f"ZFP 1.0 ABS ({eb_pde['zfp_abs']['box64_over_own_white']:.0f}× excess at 64²)")
    ax.plot(m_vals, norm_b(eb_pde["mgard_abs"]["box_rmse"]), "--P", color="#0284c7", lw=1.4, ms=4.5, label=f"MGARD 1.7 ABS ({eb_pde['mgard_abs']['box64_over_own_white']:.0f}× excess at 64²)")
    ax.plot(m_vals, und_b, "-s", color="#dc2626", lw=1.55, ms=4.5, label=f"LP1 Undithered ({und_exc64:.1f}× excess)")
    ax.plot(m_vals, norm_b(pde["subtractive_rpdf"]["box_rmse"]), "-o", color="#0b6e4f", lw=2.1, ms=5.0, label="LP1 Subtractive RPDF (exact 1/√M)")
    ax.plot(m_vals, 1.0 / np.sqrt(m_vals), "--", color="#334155", lw=1.15, label="Unbiased Theory  1 / √M")
    ax.set_xlabel("Averaging Window Sample Count  M = b²  (log)")
    ax.set_ylabel("Normalized Box-Mean  RMSE(M) / RMSE(1)")
    ax.set_title("(d) Regional-Mean Averaging vs. 1/√M", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_noise_moments_psd.pdf")
    plt.close(fig)


def build_fig_micro_sensor() -> None:
    d = json.loads((EXP_DIR / "lpcodec_micro_results.json").read_text())
    streams = [s for s in d["streams"] if s["int_step"] == 1]
    fp = d["riscv32imac_footprints"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.65), gridspec_kw={"width_ratios": [1.42, 1.0]})

    # (a) Packet-level compression ratios across 5 lossless sensor streams
    style_ax(ax0)
    short_names = [
        "PMS5003 AirQ\n(128×12 i16)",
        "Jason-3 Orbit\n(256×1 i32)",
        "Jason-3 Range\n(256×1 i32)",
        "GOES-18 4-ch\n(48×4 i16)",
        "Stereo Audio\n(256×2 i16)",
    ]
    x = np.arange(len(streams))
    w = 0.15
    bars_spec = [
        ("LPCodec-Micro (Muxed Zarr)", "micro_muxed_zarr_ratio", "#0b6e4f"),
        ("Full Cloud LPCodec1", "full_lpcodec1_ratio", "#10b981"),
        ("Sprintz (8-smp bitpack)", "sprintz_pkt_ratio", "#386cb0"),
        ("WSN LEC (prefix delta)", "lec_wsn_pkt_ratio", "#d95f02"),
        ("ByteShuf+Zstd-3 (pkt)", "byteshuf_zstd3_pkt_ratio", "#7570b3"),
    ]
    for idx, (lbl, key, col) in enumerate(bars_spec):
        vals = [s[key] for s in streams]
        bx = x + (idx - 2) * w
        ax0.bar(bx, vals, width=w * 0.90, color=col, label=lbl, edgecolor="white", lw=0.45)
        for xi, v in zip(bx, vals):
            ax0.text(
                xi, v + 0.18, f"{v:.2f}x" if v < 10 else f"{v:.1f}x",
                ha="center", va="bottom", fontsize=6.2, rotation=90,
                fontweight="bold" if idx == 0 else "normal",
            )
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_names, fontsize=7.8)
    ax0.set_ylim(0, 13.6)
    ax0.set_ylabel("Lossless Compression Ratio")
    ax0.set_title("(a) Sensor Packet Compression & Zero-Transcode Zarr Mux", fontweight="bold")
    ax0.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    # (b) ESP32-C6 (RV32IMAC) Memory Budget vs 16 KiB Deep-Sleep LP SRAM
    style_ax(ax1)
    profiles = [
        ("LP-SRAM Sensor Profile\n(I16 Delta1, 64×12 batch)", fp["lpsram_i16_delta1"]["text_bytes"] / 1024.0, (64 * 12 * 4 + 224) / 1024.0, (1 + 64 * 12 * 2) / 1024.0),
        ("LP-SRAM Sensor Profile\n(I16 Delta1, 128×4 batch)", fp["lpsram_i16_delta1"]["text_bytes"] / 1024.0, (128 * 4 * 4 + 224) / 1024.0, (1 + 128 * 4 * 2) / 1024.0),
        ("Full Multi-Dtype AR(2)\n(I8..U32 + Mux, 128×12)", fp["full_all_dtypes_ar2"]["text_bytes"] / 1024.0, (128 * 12 * 4 + 224) / 1024.0, (1 + 128 * 12 * 2) / 1024.0),
    ]
    yp = np.arange(len(profiles))[::-1]
    code_kb = [p[1] for p in profiles]
    work_kb = [p[2] for p in profiles]
    out_kb = [p[3] for p in profiles]

    ax1.barh(yp, code_kb, height=0.46, color="#0b6e4f", label="RV32IMAC .text Code (KiB)")
    ax1.barh(yp, work_kb, left=code_kb, height=0.46, color="#3b82f6", label="Working i32 Slice + Stack (KiB)")
    ax1.barh(yp, out_kb, left=np.array(code_kb) + np.array(work_kb), height=0.46, color="#93c5fd", label="Max MTU Output Buffer (KiB)")
    ax1.axvline(16.0, color="#dc2626", linestyle="--", lw=1.4, label="ESP32-C6 LP SRAM Limit (16 KiB)")
    for yi, c, w_k, o_k in zip(yp, code_kb, work_kb, out_kb):
        tot = c + w_k + o_k
        ax1.text(tot + 0.35, yi, f"{tot:.1f} KiB\n(code {c:.1f}K)", va="center", ha="left", fontsize=7.2, fontweight="bold")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([p[0] for p in profiles], fontsize=7.6)
    ax1.set_xlim(0, 25.5)
    ax1.set_ylim(-0.65, 2.65)
    ax1.set_xlabel("Total Code + Working + Output Memory (KiB, 0 Heap)")
    ax1.set_title("(b) ESP32-C6 (RV32IMAC) Footprint (0 FPU, 0 div64)", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.46, -0.22), ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_micro_sensor.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig_corpus_gallery() -> None:
    """Render a 6-panel multi-domain gallery of real benchmark arrays with attribution labels."""
    ho_by = {x["name"]: x for x in json.loads((EXP_DIR / "heldout_results.json").read_text())["datasets"]}
    mc_by = {
        s["name"]: s
        for s in json.loads((EXP_DIR / "lpcodec_micro_results.json").read_text())["streams"]
        if s["int_step"] == 1
    }
    hs_by = {
        x["name"]: x
        for x in json.loads((EXP_DIR / "heteroscedastic_seams_and_v2.json").read_text())["observatory_datasets"]
    }

    def ho_ratio(ds_name: str, codec_key: str) -> float:
        ent = ho_by[ds_name]
        return ent["nbytes"] / ent["codecs"][codec_key]["bytes"]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.9))

    # (a) ROSIS PaviaU 3D Hyperspectral Cube (`103 x 610 x 340` uint16)
    ax = axes[0, 0]
    pavia = np.load(HELDOUT_DIR / "hsi_paviau_3d.npy")  # (103, 610, 340)
    rgb_p = np.stack([pavia[55], pavia[30], pavia[10]], axis=-1).astype(np.float32)
    p99 = np.percentile(rgb_p, 99.2)
    rgb_p = np.clip(rgb_p / max(1.0, p99), 0.0, 1.0) ** 0.82
    ax.imshow(rgb_p[:320, :340], aspect="auto", interpolation="nearest", rasterized=True)
    ax.set_title("(a) 3D Hyperspectral: ROSIS PaviaU (u16)", fontweight="bold", fontsize=8.9)
    ax.set_xlabel(f"x ({pavia.shape[2]} px) × y crop ({pavia.shape[0]} bands, LP1 {ho_ratio('hsi_paviau_3d', 'lpcodec1_default_1t'):.2f}x)", fontsize=7.6)
    ax.set_xticks([])
    ax.set_yticks([])

    # (b) Silesia 3D Cranial MRI (`19 x 512 x 512` uint16)
    ax = axes[0, 1]
    mr = np.load(HELDOUT_DIR / "silesia_mr_3d.npy")
    sl = mr[9].astype(np.float32)
    vmax_mr = float(np.percentile(sl, 99.5))
    ax.imshow(sl, cmap="bone", vmin=0.0, vmax=vmax_mr, interpolation="nearest", rasterized=True)
    ax.set_title("(b) 3D Medical MRI: Silesia mr (u16)", fontweight="bold", fontsize=8.9)
    ax.set_xlabel(f"{mr.shape[0]} × {mr.shape[1]} × {mr.shape[2]} (dominant air bg, LP1 {ho_ratio('silesia_mr_3d', 'lpcodec1_default_1t'):.2f}x)", fontsize=7.6)
    ax.set_xticks([])
    ax.set_yticks([])

    # (c) ARCO-ERA5 Global Sea-Surface Temperature (`32 x 512 x 256` float32, land NaNs)
    ax = axes[0, 2]
    sst = np.load(HELDOUT_DIR / "era5_sst_3d.npy")
    sst_map = sst[0].T  # (lat=256, lon=512)
    sst_nan_pct = 100.0 * float(np.isnan(sst).mean())
    sst_canon_ratio = sst.nbytes / len(lpcodec.encode(np.where(np.isnan(sst), np.float32(np.nan), sst), nodata=np.nan))
    cmap_sst = plt.get_cmap("Spectral_r").copy()
    cmap_sst.set_bad("#e2e8f0")
    im_c = ax.imshow(sst_map, cmap=cmap_sst, vmin=271.5, vmax=303.5, aspect="auto", interpolation="nearest", rasterized=True)
    cb_c = fig.colorbar(im_c, ax=ax, fraction=0.042, pad=0.02)
    cb_c.ax.tick_params(labelsize=6.8)
    cb_c.set_label("K", fontsize=7.2)
    ax.set_title("(c) 3D Climate Grid: ERA5 SST (f32 + NaN)", fontweight="bold", fontsize=8.9)
    ax.set_xlabel(f"{sst_nan_pct:.1f}% land -NaN (LP1 {sst_canon_ratio:.2f}x w/ sentinel)", fontsize=7.6)
    ax.set_xticks([])
    ax.set_yticks([])

    # (d) JWST SMACS 0723 NIRCam 3-Filter Deep Field (`3 x 512 x 512` float32)
    ax = axes[1, 0]
    jwst = np.load(DEV_DIR / "jwst_smacs0723_nircam_3d.npy")  # (3, 512, 512)
    chans = []
    for c in [2, 1, 0]:
        b = jwst[c].astype(np.float64)
        med = float(np.nanmedian(b))
        mad = max(1e-6, float(np.nanmedian(np.abs(b - med))))
        b_clean = np.where(np.isfinite(b), b, med)
        s = np.arcsinh(np.clip((b_clean - med) / (3.0 * mad), -1.0, 250.0)) / np.arcsinh(250.0)
        chans.append(np.clip((s + 0.12) / 1.12, 0.0, 1.0))
    ax.imshow(np.stack(chans, axis=-1), interpolation="nearest", rasterized=True)
    jwst_05_ratio = hs_by["jwst_smacs0723_nircam_3d"]["lp1_subchunk_subdith"]["ratio"]
    ax.set_title("(d) 3D Astrophysics: JWST SMACS 0723 (f32)", fontweight="bold", fontsize=8.9)
    ax.set_xlabel(f"{jwst.shape[0]} × {jwst.shape[1]} × {jwst.shape[2]} (sky + 10⁴× stars, 0.5σ_i: {jwst_05_ratio:.1f}x)", fontsize=7.6)
    ax.set_xticks([])
    ax.set_yticks([])

    # (e) ESA WorldCover 2021 10m Categorical Land Cover (`4096 x 4096` uint8, 512x512 crop)
    ax = axes[1, 1]
    wc = np.load(HELDOUT_DIR / "esa_worldcover_2d.npy")[1400:1912, 1800:2312]
    wc_palette = {
        10: ("Tree", "#006400"),
        20: ("Shrub", "#ffbb22"),
        30: ("Grass", "#ffff4c"),
        40: ("Crop", "#f096ff"),
        50: ("Built", "#fa0000"),
        60: ("Bare", "#b4b4b4"),
        80: ("Water", "#0064c8"),
        90: ("Wetland", "#0096a0"),
        95: ("Mangrove", "#00cf75"),
        100: ("Moss", "#fae6a0"),
    }
    rgb_wc = np.zeros((wc.shape[0], wc.shape[1], 3), dtype=np.float32)
    for code, (_, hex_col) in wc_palette.items():
        rgb_wc[wc == code] = mcolors.to_rgb(hex_col)
    ax.imshow(rgb_wc, interpolation="nearest", rasterized=True)
    patches = [mpatches.Patch(color=wc_palette[k][1], label=f"{k}:{wc_palette[k][0]}") for k in (10, 40, 30, 50, 80)]
    ax.legend(handles=patches, loc="lower right", fontsize=6.1, frameon=True, framealpha=0.92, ncol=2)
    ax.set_title("(e) 2D Nominal Classes: ESA WorldCover (u8)", fontweight="bold", fontsize=8.9)
    ax.set_xlabel(
        f"Unordered IDs (PCodec {ho_ratio('esa_worldcover_2d', 'pcodec_8_1t'):.1f}x, "
        f"PNG {ho_ratio('esa_worldcover_2d', 'png_6_1t'):.1f}x, "
        f"LP1 {ho_ratio('esa_worldcover_2d', 'lpcodec1_default_1t'):.1f}x)",
        fontsize=7.4,
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # (f) Plantower PMS5003 12-Channel Sensor Stream (`823,743 x 12` int16)
    ax = axes[1, 2]
    style_ax(ax)
    airq = np.load(HELDOUT_DIR / "pco_airq_sensors_cf_2d.npy")  # (823743, 12)
    sl_t = slice(120_000, 124_000)
    hrs = np.arange(4000) * 0.8708 / 3600.0
    ax.plot(hrs, airq[sl_t, 0], color="#0b6e4f", lw=1.1, label="PM1.0 (µg/m³)")
    ax.plot(hrs, airq[sl_t, 1], color="#2563eb", lw=1.2, label="PM2.5 (µg/m³)")
    ax.plot(hrs, airq[sl_t, 2], color="#dc2626", lw=1.1, label="PM10 (µg/m³)")
    ax.set_xlim(0, hrs[-1])
    ax.set_ylabel("Concentration (µg/m³)", fontsize=8.0)
    ax.set_xlabel(
        f"Elapsed Sensor Time (hours; 2D LP1 {ho_ratio('pco_airq_sensors_cf_2d', 'lpcodec1_default_1t'):.2f}x, "
        f"Micro {mc_by['pms5003_airq_12ch']['micro_muxed_zarr_ratio']:.2f}x)",
        fontsize=7.4,
    )
    ax.set_title("(f) 2D Edge Sensor Stream: PMS5003 AirQ (i16)", fontweight="bold", fontsize=8.9)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_DIR / "fig_corpus_gallery.pdf")
    fig.savefig(IMG_DIR / "corpus_gallery.png", dpi=180)
    plt.close(fig)


def build_fig_dither_practical() -> None:
    """Practical real-data demonstration of subtractive dithering on ERA5 SST across
    illustrative error tolerances (`±0.25 K` down to `±0.01 K`) vs. user `float16` (±TPDF).
    """
    d = json.loads((EXP_DIR / "lossy_vs_bitdepth.json").read_text())
    ladder = d["f16_dither_study"]["sst_tolerance_ladder"]

    sst_raw = np.load(HELDOUT_DIR / "era5_sst_3d.npy")  # (32, 512, 256) = (time, lon, lat)
    sst = np.where(np.isnan(sst_raw), np.float32(np.nan), sst_raw)

    # Reconstruct full 3D cubes under:
    # 1. Undithered float16
    f16_u = sst.astype(np.float16).astype(np.float32)
    # 2. User float16 + additive TPDF
    rng = np.random.default_rng(20261210)
    x64 = sst.astype(np.float64)
    fin = np.isfinite(x64)
    ulp = np.zeros_like(x64)
    ulp[fin] = np.ldexp(
        1.0,
        np.maximum(np.floor(np.log2(np.maximum(np.abs(x64[fin]), 2.0**-24))).astype(np.int32), -14) - 10,
    )
    tpdf = (rng.uniform(-0.5, 0.5, size=x64.shape) + rng.uniform(-0.5, 0.5, size=x64.shape)) * ulp
    f16_tpdf = np.where(fin, x64 + tpdf, np.nan).astype(np.float16).astype(np.float32)
    # 3. LPCodec1 Abs(0.125 K) + Subtractive RPDF (`31.8x`) and Abs(0.05 K) + Subtractive RPDF (`28.5x`)
    seed_abs = Dither.seeded([0x12345678, 0x9ABCDEF0, 0x13579BDF, 0x2468ACE0])
    lp_0125_sub = lpcodec.decode(lpcodec.encode(sst, nodata=np.nan, tolerance=Tolerance.absolute(0.125), dither=seed_abs))
    lp_005_sub = lpcodec.decode(lpcodec.encode(sst, nodata=np.nan, tolerance=Tolerance.absolute(0.05), dither=seed_abs))

    # Clean 100%-ocean central Pacific window: lon_idx 236..316 (~166E..222E), lat_idx 92..136 (~25N..6S)
    lon_s = slice(236, 316)
    lat_s = slice(92, 136)
    ref_mean = np.mean(sst[:, lon_s, lat_s], axis=0).T        # (lat=44, lon=80)
    err_f16_mean = np.mean(f16_u[:, lon_s, lat_s] - sst[:, lon_s, lat_s], axis=0).T
    err_tpdf_mean = np.mean(f16_tpdf[:, lon_s, lat_s] - sst[:, lon_s, lat_s], axis=0).T
    err_sub_mean = np.mean(lp_0125_sub[:, lon_s, lat_s] - sst[:, lon_s, lat_s], axis=0).T

    fig = plt.figure(figsize=(12.6, 6.95))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.0], hspace=0.34)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.16)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], wspace=0.26)

    # (a) Reference 8-day (32-step) mean SST + 0.25 K float16 grid contours
    ax = fig.add_subplot(top_gs[0])
    im0 = ax.imshow(ref_mean, cmap="Spectral_r", aspect="auto", interpolation="nearest", rasterized=True)
    levels_25 = np.arange(np.floor(ref_mean.min() * 4) / 4, np.ceil(ref_mean.max() * 4) / 4 + 0.01, 0.25)
    ax.contour(ref_mean, levels=levels_25[::2], colors="black", linewidths=0.45, alpha=0.45)
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.03)
    cb0.ax.tick_params(labelsize=6.5)
    cb0.set_label("K", fontsize=7.0)
    ax.set_title("(a) Reference f32 Mean SST\n(Pacific 44×80, 0.5K contours)", fontweight="bold", fontsize=8.4)
    ax.set_xlabel("Longitude bins (166°E–222°E)", fontsize=7.3)
    ax.set_ylabel("Latitude bins", fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])

    sst_d = next(r for r in d["f16_dither_study"]["datasets"] if r["name"] == "era5_sst_canon_3d")
    u_info = sst_d["f16_undithered"]
    t_info = sst_d["f16_add_tpdf"]
    s_info = sst_d["lpcodec1_abs_subtractive_dither"]
    rmse32_sub = float(np.sqrt(np.mean(err_sub_mean.astype(np.float64) ** 2)))
    err_panels = [
        (
            top_gs[1],
            err_f16_mean,
            f"(b) Undithered f16 (B2 {u_info['blosc2_shf_ratio']:.1f}x)\n8-Day Mean Err: Contour Bias!",
            f"Max {u_info['max_abs_err']:.3f}K | {u_info['terracing_pct']:.1f}% terr",
        ),
        (
            top_gs[2],
            err_tpdf_mean,
            f"(c) User f16 + TPDF (B2 {t_info['blosc2_shf_ratio']:.1f}x)\n3× MaxErr ({t_info['max_abs_err']:.3f}K) & {t_info['terracing_pct']:.0f}% Terr",
            f"Max {t_info['max_abs_err']:.3f}K | {t_info['terracing_pct']:.1f}% terr",
        ),
        (
            top_gs[3],
            err_sub_mean,
            f"(d) LPCodec1 ±0.125K + SubDith\n{s_info['ratio']:.1f}x: Zero Rings, {s_info['terracing_pct']:.3f}% Terr",
            f"Max {u_info['max_abs_err']:.3f}K | RMSE₃₂ {rmse32_sub:.3f}K",
        ),
    ]
    im_err = None
    for idx_e, (sp, emap, ttl, x_lbl) in enumerate(err_panels):
        ax_e = fig.add_subplot(sp)
        im_err = ax_e.imshow(emap, cmap="RdBu_r", vmin=-0.09, vmax=0.09, aspect="auto", interpolation="nearest", rasterized=True)
        ax_e.contour(ref_mean, levels=levels_25[::2], colors="black", linewidths=0.35, alpha=0.25)
        ax_e.set_title(ttl, fontweight="bold", fontsize=8.3)
        ax_e.set_xlabel(x_lbl, fontsize=7.3, fontweight="bold" if idx_e == 2 else "normal")
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        if idx_e == 2:
            cb_e = fig.colorbar(im_err, ax=ax_e, fraction=0.046, pad=0.03)
            cb_e.ax.tick_params(labelsize=6.5)
            cb_e.set_label("Mean Err (K)", fontsize=6.9)

    # (e) Instantaneous 1D latitudinal ocean transect (t=0, lon_idx=270, lat_idx=96..126)
    ax_p = fig.add_subplot(bot_gs[0])
    style_ax(ax_p)
    lat_prof = slice(95, 123)
    lon_col = 272
    px = np.arange(lat_prof.stop - lat_prof.start) * 0.703
    ax_p.plot(px, sst[0, lon_col, lat_prof], "-", color="#0f172a", lw=1.9, label="True f32 profile (t=0)", zorder=5)
    ax_p.step(px, f16_u[0, lon_col, lat_prof], where="mid", color="#dc2626", lw=1.4, label="Undithered f16 (0.25K stairs)", zorder=4)
    ax_p.plot(px, f16_tpdf[0, lon_col, lat_prof], ":", color="#d97706", lw=1.25, label="f16 + TPDF (±0.37K jumps)", zorder=3)
    ax_p.plot(px, np.mean(lp_0125_sub[:8, lon_col, lat_prof], axis=0), "--", color="#10b981", lw=1.5, label="LP1 ±0.125K SubDith (2-day avg)", zorder=6)
    ax_p.plot(px, lp_005_sub[0, lon_col, lat_prof], "-", color="#2563eb", lw=1.1, alpha=0.85, label="LP1 ±0.05K SubDith (single t=0)", zorder=4)
    ax_p.set_xlabel("Meridional Distance Along Transect (deg)")
    ax_p.set_ylabel("Sea-Surface Temperature (K)")
    ax_p.set_title("(e) 1D Ocean Slope: Staircase vs. SubDith", fontweight="bold", fontsize=8.8)
    ax_p.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # (f) Illustrative Tolerance Ladder: Terracing % + LPCodec1 SubDith Compression Ratio
    ax_t = fig.add_subplot(bot_gs[1])
    style_ax(ax_t)
    tols = [f"±{r['max_error_k']:g}K" + ("\n(f16)" if r["max_error_k"] == 0.125 else "") for r in ladder]
    xt = np.arange(len(ladder))
    u_terr = [r["undithered_terracing_pct"] for r in ladder]
    d_terr = [r["subtractive_dither_terracing_pct"] for r in ladder]
    d_rat = [r["subtractive_dither_ratio"] for r in ladder]
    ax_t.bar(xt - 0.17, u_terr, width=0.32, color="#dc2626", label="Undithered Terracing (%)")
    ax_t.bar(xt + 0.17, d_terr, width=0.32, color="#0b6e4f", label="LPCodec1 SubDith Terracing (%)")
    for xi, ut, dt, dr in zip(xt, u_terr, d_terr, d_rat):
        ax_t.text(xi - 0.17, ut + 1.0, f"{ut:.1f}%", ha="center", va="bottom", fontsize=6.4, color="#991b1b")
        ax_t.text(xi + 0.17, dt + 1.0, f"{dt:.2f}%\n({dr:.1f}x)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#064e3b")
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels(tols, fontsize=7.4)
    ax_t.set_ylim(0, 56.0)
    ax_t.set_xlabel("Pointwise Error Tolerance |T̂ − T|_max")
    ax_t.set_ylabel("Zero-Gradient Terracing (% of ocean pairs)")
    ax_t.set_title("(f) Terracing & Ratio Across Tolerances", fontweight="bold", fontsize=8.8)
    ax_t.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    # (g) 8-Day (32-Step) Temporal-Mean SST Error Across Tolerances
    ax_m = fig.add_subplot(bot_gs[2])
    style_ax(ax_m)
    ax_m.set_xscale("log")
    ax_m.set_yscale("log")
    tol_vals = [r["max_error_k"] for r in ladder]
    u_r32 = [r["undithered_rmse32_k"] for r in ladder]
    d_r32 = [r["subtractive_dither_rmse32_k"] for r in ladder]
    th_r32 = [(2.0 * e) / np.sqrt(12.0 * 32.0) for e in tol_vals]
    gain_32 = [u / dv for u, dv in zip(u_r32, d_r32)]
    ax_m.plot(tol_vals, u_r32, "-s", color="#dc2626", lw=1.7, ms=5.2, label="Undithered (persistent contour bias)")
    ax_m.plot(tol_vals, d_r32, "-o", color="#0b6e4f", lw=1.9, ms=5.2, label=f"LPCodec1 SubDith ({min(gain_32):.1f}×–{max(gain_32):.1f}× lower)")
    ax_m.plot(tol_vals, th_r32, "--", color="#334155", lw=1.1, label="Unbiased Theory  Δ / √(12 · 32)")
    ax_m.set_xlabel("Pointwise Error Tolerance e_max (K, log)")
    ax_m.set_ylabel("8-Day (32-Step) Mean SST RMSE (K, log)")
    ax_m.set_title("(g) Multi-Day Mean SST Accuracy vs. Tolerance", fontweight="bold", fontsize=8.8)
    ax_m.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.subplots_adjust(left=0.055, right=0.96, top=0.92, bottom=0.09)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_DIR / "fig_dither_practical.pdf")
    fig.savefig(IMG_DIR / "dither_practical_sst.png", dpi=180)
    plt.close(fig)


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    build_fig_corpus_gallery()
    build_fig_pareto_dev()
    build_fig_heldout()
    build_fig_lossy_vs_bitdepth()
    build_fig_noise_moments_psd()
    build_fig_dither_practical()
    build_fig_micro_sensor()
    print("Generated all 7 data PDF figures in paper/ and companion PNGs in docs/images/")


if __name__ == "__main__":
    main()
