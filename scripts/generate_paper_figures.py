#!/usr/bin/env python3
"""Generate all publication-grade vector PDF figures for `paper/main.tex` from checked-in
JSON experiment artifacts under `docs/experiments/`.

Outputs:
  - `paper/fig_pareto_dev.pdf`
  - `paper/fig_heldout.pdf`
  - `paper/fig_lossy_vs_bitdepth.pdf`
  - `paper/fig_noise_moments_psd.pdf`
  - `paper/fig_micro_sensor.pdf`
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PAPER_DIR = pathlib.Path("paper")
EXP_DIR = pathlib.Path("docs/experiments")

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
    ax.set_title("(a) Development Suite vs. Baselines (33 Shared Arrays, 188.9 MB)", fontweight="bold")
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
    ax.set_ylabel("Compression Ratio (36 Scalar Arrays, 200.6 MB)")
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

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: Domain bar chart
    style_ax(ax0)
    groups = [
        ("HSI 3D\n(CCSDS, 96M)", [x for x in primary if x["origin_codec"] == "CCSDS123"]),
        ("Medical\n(Silesia, 18M)", [x for x in primary if x["origin_codec"] == "Zstd"]),
        ("ERA5 f32\n(Blosc2, 67M)", [x for x in primary if x["origin_codec"] == "Blosc2"]),
        ("AirQ Raw\n(Parquet, 16M)", [x for x in primary if x["origin_codec"] == "PCodec"]),
        ("AirQ CF\n(scaled, 16M)", [by_name[n] for n in ("pco_airq_timestamp_cf_1d", "pco_airq_kafkats_cf_1d", "pco_airq_pm25_1d", "pco_airq_p03_cf_1d")]),
        ("Audio\n(Xiph, 17M)", [x for x in primary if x["origin_codec"] == "FLAC"]),
        ("LandCov\n(ESA u8, 17M)", [x for x in primary if x["origin_codec"] == "Categorical"]),
        ("All 16\n(233 MB)", primary),
    ]
    series = [
        ("LPCodec1", "lpcodec1_default_1t", "#0b6e4f"),
        ("PCodec-8", "pcodec_8_1t", "#386cb0"),
        ("Blosc2-Shf", "blosc2_zstd3_shf_1t", "#7570b3"),
        ("Zstd-3", "zstd_3_1t", "#666666"),
        ("FLAC", "flac_1t", "#d95f02"),
        ("CCSDS 123", "ccsds123_1t", "#8c2d19"),
        ("PNG-6", "png_6_1t", "#e7298a"),
    ]
    x = np.arange(len(groups))
    width = 0.13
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
            ax0.bar([bx], [bv], width=width * 0.90, label=bl, color=col, edgecolor="white", linewidth=0.45)
            ax0.text(
                bx, bv * 1.045, f"{bv:.2f}x" if bv < 10 else f"{bv:.1f}x",
                ha="center", va="bottom", fontsize=6.1, rotation=90,
                fontweight="bold" if key == "lpcodec1_default_1t" else "normal",
            )
    ax0.set_yscale("log")
    ax0.set_ylim(1.0, 52.0)
    ax0.set_yticks([1, 2, 3, 5, 10, 20, 30])
    ax0.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax0.set_xticks(x)
    ax0.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax0.set_ylabel("Compression Ratio (log scale)")
    ax0.set_title("(a) Unseen Held-Out Suites + CF Air Quality", fontweight="bold")
    ax0.legend(loc="upper left", ncol=4, frameon=True, framealpha=0.92, fontsize=7.2)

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
        ("Zstd-3 (1T)", "zstd_3_1t", "#666666", "X", (-46, -12)),
    ]
    for lbl, key, col, mk, (dx, dy) in pts_img:
        ratio, dec_mbs = agg(imaging, key)
        ax1.scatter([dec_mbs], [ratio], s=110 if mk == "*" else 62, color=col, marker=mk, edgecolors="white", lw=0.6, zorder=4)
        ax1.annotate(
            f"{lbl}\n({ratio:.2f}x)", (dec_mbs, ratio), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.9, color=col, fontweight="bold" if ("Default" in lbl or "CCSDS" in lbl) else "normal",
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.6) if abs(dy) >= 12 else None,
        )
    ax1.set_xlim(10, 18000)
    ax1.set_ylim(1.45, 3.04)
    ax1.set_xlabel("Decode Throughput (MB/s, log scale)")
    ax1.set_ylabel("Compression Ratio")
    ax1.set_title("(b) 16-bit 2D/3D Imaging (114.9 MB, incl. CCSDS 123)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_heldout.pdf")
    plt.close(fig)


def build_fig_lossy_vs_bitdepth() -> None:
    d = json.loads((EXP_DIR / "lossy_vs_bitdepth.json").read_text())
    by_name = {r["name"]: r for r in d["comparisons"]}
    rd = d["rd_curves"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.15))

    # Panel A: Matched 10-bit mantissa precision (`f32 -> f16` vs `LPCodec1 f32 Rel(10)`) on 6 valid in-range datasets
    ax = axes[0]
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
    ax.set_title("(a) Matched 10-bit Mantissa (In-Range f32)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)
    ax.text(
        0.98, 0.62,
        "Out-of-range f16 failures:\n• ERA5 MSLP: 100% +Inf\n• LIGO strain: 100% 0.0\n• Lidar beta: 30% p99 rel err",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    # Panel B & C: Rate-Distortion (`Max Abs Error` vs `Ratio`) on `era5_u10_wind_3d` and `cris_fs_swir_4d`
    for ax, ds_key, title_str, unit in [
        (axes[1], "era5_u10_wind_3d", "(b) ERA5 10m Wind (-28..+28 m/s)", "m/s"),
        (axes[2], "cris_fs_swir_4d", "(c) CrIS SWIR Radiance (Zero-Cross)", "mW/(m²·sr·cm⁻¹)"),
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
            "-o", color="#0b6e4f", lw=1.8, ms=5.2, label="LPCodec1 Absolute(max_err)", zorder=5,
        )
        ax.plot(
            [p["max_abs_err"] for p in rel_c], [p["ratio"] for p in rel_c],
            "--s", color="#2563eb", lw=1.4, ms=4.5, label="LPCodec1 Relative(keepbits)", zorder=4,
        )
        ax.scatter([f16_p["max_abs_err"]], [f16_p["blosc2_shf_ratio"]], c="#7570b3", marker="^", s=68, zorder=6, label="f16 + Blosc2-Shf")
        ax.scatter([f16_p["max_abs_err"]], [f16_p["lpcodec1_f16_ratio"]], c="#d97706", marker="D", s=62, zorder=6, label="f16 + LPCodec1")
        ax.scatter([bf16_p["max_abs_err"]], [bf16_p["blosc2_shf_ratio"]], c="#dc2626", marker="v", s=68, zorder=6, label="bf16 + Blosc2-Shf")
        ax.invert_xaxis()  # Tighter accuracy (smaller error) to the right, or standard error on x: keep standard left=tight, right=coarse?
        ax.invert_xaxis()  # Revert so left = smaller error, right = larger tolerance (intuitive!)
        ax.set_xlabel(f"Worst-Case Error |x̂ − x|_max ({unit}, log)")
        ax.set_ylabel("Compression Ratio")
        ax.set_title(title_str, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=6.9)

    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_lossy_vs_bitdepth.pdf")
    plt.close(fig)


def build_fig_noise_moments_psd() -> None:
    d = json.loads((EXP_DIR / "noise_moments_psd.json").read_text())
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

    # (c) 1D Wavenumber Error PSD S_ee(k) on 512x512 smooth PDE field
    ax = axes[1, 0]
    style_ax(ax)
    ax.set_yscale("log")
    wn = np.arange(1, 65) * 4
    ideal_psd = (pde["delta"] ** 2) / 12.0
    ax.plot(wn, pde["undithered"]["psd64"], "-", color="#dc2626", lw=1.5, label=f"Undithered (AC1={pde['undithered']['ac1']:+.2f}, terr=93.5%)")
    ax.plot(wn, pde["nonsub_tpdf_bound_safe"]["psd64"], ":", color="#7c3aed", lw=1.5, label="Bound-safe Non-Sub TPDF (Δ/3)")
    ax.plot(wn, pde["subtractive_rpdf"]["psd64"], "-", color="#0b6e4f", lw=2.0, label=f"LPCodec1 Subtractive RPDF (AC1={pde['subtractive_rpdf']['ac1']:+.3f})")
    ax.axhline(ideal_psd, color="#334155", linestyle="--", lw=1.0, label="White Uniform Floor Δ²/12")
    ax.set_xlabel("Spatial Wavenumber Bin k (cycles / 512 px)")
    ax.set_ylabel("Error Power Spectral Density  S_ee(k)  (log)")
    ax.set_title("(c) Error Spectrum Whitening (2D Smooth Geophysical Field)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    # (d) Multi-scale Regional Box-Averaging Error RMSE vs M = b^2
    ax = axes[1, 1]
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    m_vals = pde["box_M"]
    ax.plot(m_vals, pde["undithered"]["box_rmse"], "-s", color="#dc2626", lw=1.7, ms=5, label="Undithered staircase (O(Δ) bias floor)")
    ax.plot(m_vals, pde["subtractive_rpdf"]["box_rmse"], "-o", color="#0b6e4f", lw=2.0, ms=5, label="LPCodec1 Subtractive RPDF")
    ax.plot(m_vals, pde["ideal_box_rmse"], "--", color="#334155", lw=1.2, label="Unbiased Theory  Δ / √(12 M)")
    ax.set_xlabel("Averaging Window Sample Count  M = b²  (log)")
    ax.set_ylabel("Regional-Mean Error RMSE (K, log)")
    ax.set_title("(d) Unbiased 1/√M Regional & Temporal Averaging", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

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


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    build_fig_pareto_dev()
    build_fig_heldout()
    build_fig_lossy_vs_bitdepth()
    build_fig_noise_moments_psd()
    build_fig_micro_sensor()
    print("Generated all 5 data PDF figures in paper/")


if __name__ == "__main__":
    main()
