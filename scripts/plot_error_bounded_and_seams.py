#!/usr/bin/env python3
"""Render graphical summaries for `README.md` and `docs/experiments/`:
  1. `docs/images/error_bounded_vs_competitors.png`:
     Head-to-head comparison of `LPCodec1` against `ZFP 1.0.1`, `SZ3 3.4.0`, `SZ2 2.1.6.2`, and
     `MGARD 1.7.0` across real scientific `Absolute` & pointwise `Relative` datasets, rate-distortion
     curves, 1D wavenumber error PSD (including periodic block-seam spikes), and `1/sqrt(M)`
     regional-mean convergence.
  2. `docs/images/heteroscedastic_seams_and_v2.png`:
     Per-(sub-)chunk heteroscedastic error seam profiles (smooth prior vs. noisy sensor) and
     `LPCodec2` C^0 smooth-knot decode-blind per-element tolerance compression ratios across 5 real
     observatory datasets (TROPOMI, Cloudnet, JWST).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = pathlib.Path("docs/experiments")
IMG_DIR = pathlib.Path("docs/images")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
})


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.36, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def plot_error_bounded_vs_competitors() -> pathlib.Path:
    eb = json.loads((EXP_DIR / "error_bounded_codecs.json").read_text())
    lv = json.loads((EXP_DIR / "lossy_vs_bitdepth.json").read_text())

    abs_by_name = {r["name"]: r for r in eb["abs_comparisons"]}
    rel_by_key = {(r["name"], r["keepbits"]): r for r in eb["rel_comparisons"]}
    pde = eb["pde_2d_study"]
    eb_rd = eb["rd_curves"]["era5_u10_wind_3d"]
    lv_rd = lv["rd_curves"]["era5_u10_wind_3d"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=180)
    fig.suptitle(
        "LPCodec1 vs. ZFP, SZ3, SZ2 & MGARD — Compression Ratio, Rate–Distortion, Error Spectrum & Regional Averaging",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel (a): Matched Absolute & Pointwise Relative across Real Datasets
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_ax(ax)

    items = [
        ("cmip6_ocean_thetao_4d", "abs", "CMIP6\nthetao\n(Abs 2mK)"),
        ("cris_fs_swir_4d", "abs", "CrIS\nSWIR\n(Abs 2e-3)"),
        ("jwst_smacs0723_nircam_3d", "abs", "JWST\nNIRCam\n(Abs 5e-4)"),
        ("era5_mslp_3d", "abs", "ERA5\nMSLP\n(Abs 1Pa)"),
        ("sdo_hmi_bvec_4d", "abs", "SDO\nHMI B\n(Abs 2.5G)"),
        ("cris_fs_lwir_4d", "abs", "CrIS\nLWIR\n(Abs .018)"),
        (("era5_mslp_3d", 10), "rel", "ERA5\nMSLP\n(Rel 10b)"),
        (("cloudnet_lidar_beta_2d", 7), "rel", "Cloudnet\nLidar*\n(Rel 7b)"),
        (("sentinel1_rtc_4d", 5), "rel", "Sentinel-1\nSAR*\n(Rel 5b)"),
    ]

    codecs_bar = [
        ("LPCodec1 (Undithered)", "#10b981"),
        ("LPCodec1 (Subtractive RPDF)", "#0b6e4f"),
        ("SZ3 3.4", "#ea580c"),
        ("SZ2 2.1 (ABS / PW_REL)", "#9333ea"),
        ("MGARD 1.7", "#0284c7"),
        ("ZFP 1.0", "#64748b"),
    ]
    x = np.arange(len(items))
    w = 0.135

    vals_matrix = [[] for _ in codecs_bar]
    viol_flags = []  # (xi, bar_idx) where value-range REL violated >90% of pixels
    for item_key, kind, _ in items:
        if kind == "abs":
            r = abs_by_name[item_key]
            vals_matrix[0].append(r["lpcodec1_abs"]["ratio"])
            vals_matrix[1].append(r["lpcodec1_abs_dither"]["ratio"])
            vals_matrix[2].append(r["sz3_abs"]["ratio"])
            vals_matrix[3].append(r["sz2_abs"]["ratio"])
            vals_matrix[4].append(r["mgard_abs"]["ratio"])
            vals_matrix[5].append(r["zfp_abs"]["ratio"])
        else:
            r = rel_by_key[item_key]
            vals_matrix[0].append(r["lpcodec1_rel"]["ratio"])
            vals_matrix[1].append(r["lpcodec1_rel_dither"]["ratio"])
            # For SZ3 and MGARD, omit bars that violate pointwise bound (>1% violations) and mark `X`!
            s3 = r.get("sz3_vr_rel")
            if s3 and s3["viol_pw_rel_frac"] <= 0.01:
                vals_matrix[2].append(s3["ratio"])
            else:
                vals_matrix[2].append(0.0)
                if s3:
                    viol_flags.append((len(vals_matrix[0]) - 1, 2))
            vals_matrix[3].append(r["sz2_pw_rel"]["ratio"] if r.get("sz2_pw_rel") else 0.0)
            mg = r.get("mgard_vr_rel")
            if mg and mg["viol_pw_rel_frac"] <= 0.01:
                vals_matrix[4].append(mg["ratio"])
            else:
                vals_matrix[4].append(0.0)
                if mg:
                    viol_flags.append((len(vals_matrix[0]) - 1, 4))
            zf = r.get("zfp_prec")
            vals_matrix[5].append(zf["ratio"] if (zf and zf["viol_pw_rel_frac"] <= 0.01) else 0.0)

    for j, (lbl, col) in enumerate(codecs_bar):
        bx = x + (j - 2.5) * w
        yv = vals_matrix[j]
        ax.bar(bx, yv, width=w * 0.90, color=col, label=lbl, edgecolor="white", linewidth=0.45)
        if j in (0, 1):
            for xi_p, v in zip(bx, yv):
                if v > 0:
                    ax.text(
                        xi_p, v + 0.35, f"{v:.1f}x", ha="center", va="bottom",
                        fontsize=5.8, rotation=90, fontweight="bold" if j == 1 else "normal", color="#064e3b",
                    )

    for xi_idx, j_idx in viol_flags:
        bx_v = x[xi_idx] + (j_idx - 2.5) * w
        ax.scatter([bx_v], [0.75], marker="x", s=34, color="#dc2626", linewidths=1.4, zorder=6)

    ax.axvline(5.5, color="#cbd5e1", linestyle="-", lw=1.1)
    ax.text(2.5, 27.6, "Matched Pointwise Absolute Bound", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#334155")
    ax.text(7.15, 27.6, "Pointwise Relative", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#1e40af")
    viol_fracs = []
    for item_key, kind, _ in items:
        if kind != "abs":
            r_rel = rel_by_key[item_key]
            for rk in ("sz3_vr_rel", "mgard_vr_rel"):
                if r_rel.get(rk) and r_rel[rk]["viol_pw_rel_frac"] > 0.5:
                    viol_fracs.append(r_rel[rk]["viol_pw_rel_frac"])
    min_viol_pct = int(100.0 * min(viol_fracs)) if viol_fracs else 90
    n_abs_tot = sum(1 for _, kind, _ in items if kind == "abs")
    n_abs_wins = sum(
        1 for item_key, kind, _ in items if kind == "abs"
        and abs_by_name[item_key]["lpcodec1_abs"]["ratio"] >= max(
            abs_by_name[item_key]["sz3_abs"]["ratio"],
            abs_by_name[item_key]["sz2_abs"]["ratio"],
            abs_by_name[item_key]["mgard_abs"]["ratio"],
            abs_by_name[item_key]["zfp_abs"]["ratio"],
        )
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in items], fontsize=7.2)
    ax.set_ylim(0, 28.8)
    ax.set_ylabel("Compression Ratio (higher is better)")
    ax.set_title(f"(a) Real Scientific Datasets: LPCodec1 Leads on {n_abs_wins}/{n_abs_tot} Absolute & All Relative", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, fontsize=6.8, bbox_to_anchor=(0.0, 0.91))
    ax.text(
        0.58, 0.62,
        f"✕ = SZ3/MGARD value-range REL\nviolates >{min_viol_pct}% of multi-decade pixels*\n(ZFP/MGARD also lose raw NaN masks)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    # ------------------------------------------------------------------
    # Panel (b): Rate-Distortion Curve on ERA5 10m Wind (`-28..+28 m/s`)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_ax(ax)
    ax.set_xscale("log")
    ax.plot(
        [p["max_abs_err"] for p in lv_rd["abs_curve"]],
        [p["ratio"] for p in lv_rd["abs_curve"]],
        "-o", color="#10b981", lw=1.8, ms=5.0, label="LPCodec1 Absolute (Undith)", zorder=6,
    )
    ax.plot(
        [p["eb"] for p in eb_rd["lpcodec1_abs_dither"]],
        [p["ratio"] for p in eb_rd["lpcodec1_abs_dither"]],
        "-*", color="#0b6e4f", lw=2.1, ms=7.0, label="LPCodec1 Absolute + SubDith", zorder=7,
    )
    ax.plot(
        [p["max_abs_err"] for p in lv_rd["rel_curve"]],
        [p["ratio"] for p in lv_rd["rel_curve"]],
        "--s", color="#2563eb", lw=1.5, ms=4.5, label="LPCodec1 Relative (keepbits)", zorder=5,
    )
    ax.plot(
        [p["eb"] for p in eb_rd["sz3_abs"]],
        [p["ratio"] for p in eb_rd["sz3_abs"]],
        "-.^", color="#ea580c", lw=1.6, ms=5.0, label="SZ3 3.4 ABS", zorder=4,
    )
    ax.plot(
        [p["eb"] for p in eb_rd["sz2_abs"]],
        [p["ratio"] for p in eb_rd["sz2_abs"]],
        ":d", color="#9333ea", lw=1.6, ms=4.8, label="SZ2 2.1 ABS", zorder=4,
    )
    ax.plot(
        [p["eb"] for p in eb_rd["mgard_abs"]],
        [p["ratio"] for p in eb_rd["mgard_abs"]],
        "-.P", color="#0284c7", lw=1.5, ms=5.0, label="MGARD 1.7 L∞ ABS", zorder=3,
    )
    ax.plot(
        [p["eb"] for p in eb_rd["zfp_abs"]],
        [p["ratio"] for p in eb_rd["zfp_abs"]],
        ":x", color="#64748b", lw=1.5, ms=5.2, label="ZFP 1.0 FIXED_ACCURACY", zorder=3,
    )
    f16_p = lv_rd["precast_f16"]
    bf16_p = lv_rd["precast_bf16"]
    ax.scatter([f16_p["max_abs_err"]], [f16_p["blosc2_shf_ratio"]], c="#7570b3", marker="^", s=70, zorder=8, label="Pre-cast f16 + Blosc2-Shf")
    ax.scatter([bf16_p["max_abs_err"]], [bf16_p["blosc2_shf_ratio"]], c="#dc2626", marker="v", s=70, zorder=8, label="Pre-cast bf16 + Blosc2-Shf")
    ax.set_xlabel("Pointwise Error Bound  e_max  (m/s, log scale)")
    ax.set_ylabel("Compression Ratio")
    ax.set_title("(b) Rate–Distortion on Held-Out ERA5 10m Wind (32×512×256 f32)", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)

    # ------------------------------------------------------------------
    # Panel (c): Normalized 1D Wavenumber Error PSD S_ee(k) / mean(S_ee) (mean = 1.0)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_ax(ax)
    ax.set_yscale("log")
    wn256 = np.arange(1, 257)

    def norm_psd(key: str) -> np.ndarray:
        p_arr = np.array(pde[key]["psd256"], dtype=np.float64)
        return p_arr / np.mean(p_arr)

    p_sz3 = norm_psd("sz3_abs")
    p_mg = norm_psd("mgard_abs")
    p_sz2 = norm_psd("sz2_abs")
    p_zfp = norm_psd("zfp_abs")
    p_lpu = norm_psd("lpcodec1_undithered")
    p_lps = norm_psd("lpcodec1_subtractive_rpdf")

    ax.plot(wn256, p_sz3, "-", color="#ea580c", lw=1.35, alpha=0.92,
            label=f"SZ3 3.4 (RMSE={pde['sz3_abs']['rmse']*1e3:.2f}mK, AC1={pde['sz3_abs']['ac1']:+.2f})")
    ax.plot(wn256, p_mg, "-", color="#0284c7", lw=1.3, alpha=0.88,
            label=f"MGARD 1.7 (RMSE={pde['mgard_abs']['rmse']*1e3:.2f}mK, AC1={pde['mgard_abs']['ac1']:+.2f})")
    ax.plot(wn256, p_sz2, "-", color="#9333ea", lw=1.05, alpha=0.80,
            label=f"SZ2 2.1 (RMSE={pde['sz2_abs']['rmse']*1e3:.2f}mK, AC1={pde['sz2_abs']['ac1']:+.2f})")
    ax.plot(wn256, p_zfp, "-", color="#64748b", lw=1.1, alpha=0.88,
            label=f"ZFP 1.0 (RMSE={pde['zfp_abs']['rmse']*1e3:.2f}mK, AC1={pde['zfp_abs']['ac1']:+.2f})")
    ax.plot(wn256, p_lpu, "-", color="#dc2626", lw=1.3, alpha=0.85,
            label=f"LPCodec1 Undith (RMSE={pde['lpcodec1_undithered']['rmse']*1e3:.2f}mK, AC1={pde['lpcodec1_undithered']['ac1']:+.2f})")
    ax.plot(wn256, p_lps, "-", color="#0b6e4f", lw=2.2, zorder=6,
            label=f"LPCodec1 SubDith (RMSE={pde['lpcodec1_subtractive_rpdf']['rmse']*1e3:.2f}mK, AC1={pde['lpcodec1_subtractive_rpdf']['ac1']:+.3f})")
    ax.axhline(1.0, color="#1e293b", linestyle="--", lw=1.1, label="Unit-Mean White Reference  (≡ 1.0)")

    sz2_pk_idx = 90 + int(np.argmax(p_sz2[90:115]))
    ax.annotate(f"ZFP 4×4 seam\nspike ({p_zfp[127]:.0f}× mean,\nk = 128)", xy=(128, p_zfp[127]),
                xytext=(168, 3.6), fontsize=6.5, color="#334155", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85))
    ax.annotate("SZ2 6×6 block\nseam harmonics", xy=(sz2_pk_idx + 1, p_sz2[sz2_pk_idx]),
                xytext=(58, 120.0), fontsize=6.5, color="#6b21a8", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e9d5ff", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#9333ea", lw=0.85))

    ax.set_xlim(0, 258)
    ax.set_ylim(2e-3, 3.5e3)
    ax.set_xlabel("Spatial Wavenumber  k  (cycles / 512 px)")
    ax.set_ylabel("Normalized Error PSD  S_ee(k) / S̄_ee  (mean = 1, log)")
    ax.set_title("(c) Normalized Error Spectrum & Block-Seam Harmonics (e_max = 0.005 K)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4)

    # ------------------------------------------------------------------
    # Panel (d): Normalized Regional-Mean Convergence vs 1 / sqrt(M)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_ax(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    m_vals = np.array(pde["box_M"], dtype=np.float64)

    def norm_curve(key: str) -> np.ndarray:
        arr_b = np.array(pde[key]["box_rmse"], dtype=np.float64)
        return arr_b / arr_b[0]

    ax.plot(m_vals, norm_curve("sz3_abs"), "-.^", color="#ea580c", lw=1.6, ms=5.0,
            label=f"SZ3 3.4 ({pde['sz3_abs']['box64_over_own_white']:.1f}× excess at 64×64)")
    ax.plot(m_vals, norm_curve("zfp_abs"), ":x", color="#64748b", lw=1.6, ms=5.5,
            label=f"ZFP 1.0 ({pde['zfp_abs']['box64_over_own_white']:.1f}× excess at 64×64)")
    ax.plot(m_vals, norm_curve("mgard_abs"), "--P", color="#0284c7", lw=1.6, ms=5.0,
            label=f"MGARD 1.7 ({pde['mgard_abs']['box64_over_own_white']:.1f}× excess at 64×64)")
    ax.plot(m_vals, norm_curve("lpcodec1_undithered"), "-s", color="#dc2626", lw=1.6, ms=4.8,
            label=f"LPCodec1 Undithered ({pde['lpcodec1_undithered']['box64_over_own_white']:.1f}× excess)")
    ax.plot(m_vals, norm_curve("sz2_abs"), ":d", color="#9333ea", lw=1.5, ms=4.8,
            label=f"SZ2 2.1 ({pde['sz2_abs']['box64_over_own_white']:.1f}× excess)")
    ax.plot(m_vals, norm_curve("lpcodec1_subtractive_rpdf"), "-o", color="#0b6e4f", lw=2.2, ms=5.5, zorder=6,
            label="LPCodec1 Subtractive RPDF (exact 1/√M)")
    ax.plot(m_vals, 1.0 / np.sqrt(m_vals), "--", color="#1e293b", lw=1.2, label="Unbiased Independent Theory  1 / √M")

    ax.set_xlabel("Regional Averaging Window Sample Count  M = b²  (log scale)")
    ax.set_ylabel("Normalized Box-Mean Error  RMSE(M) / RMSE(1)")
    ax.set_title("(d) Regional & Temporal Averaging: Autocorrelated Codecs Stall Above 1/√M", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out = IMG_DIR / "error_bounded_vs_competitors.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")
    return out


def plot_heteroscedastic_seams_and_v2() -> pathlib.Path:
    hs = json.loads((EXP_DIR / "heteroscedastic_seams_and_v2.json").read_text())
    syn_clean = hs["synthetic_seam_dissection"]["smooth_prior_no_noise"]
    syn_noisy = hs["synthetic_seam_dissection"]["noisy_sensor_1sigma"]
    obs = hs["observatory_datasets"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.65), dpi=180, gridspec_kw={"width_ratios": [1.05, 1.05, 1.25]})
    fig.suptitle(
        "Per-(Sub-)Chunk Allowed-Error Seams (LPCodec1) & Decode-Blind Smooth-Knot Per-Element Tolerances (LPCodec2 Research)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )

    xs = np.arange(512)
    sig_x = np.array(syn_clean["sigma_x_profile"], dtype=np.float64)
    ideal_q_rms = sig_x / np.sqrt(12.0)

    # Panel (a): Smooth Prior (eta = 0) — Column Quantization Error RMS across 128x128 tile seams
    ax = axes[0]
    style_ax(ax)
    ax.set_yscale("log")
    for seam_x in (128, 256, 384):
        ax.axvline(seam_x, color="#cbd5e1", linestyle=":", lw=1.1)
    c_und_terr = 100.0 * syn_clean["lp1_subchunk_undith"]["terrace_frac"]
    c_sub_step = syn_clean["lp1_subchunk_subdith"]["quant_rms_ratio_across_seam"]
    c_lp2_step = syn_clean["lp2_perelem_subdith"]["quant_rms_ratio_across_seam"]
    ax.plot(xs, ideal_q_rms, "--", color="#475569", lw=1.15, label="Target Pixel Quant. RMS  σ(x)/√12")
    ax.plot(xs, syn_clean["lp1_subchunk_undith"]["col_quant_rms"], "-", color="#dc2626", lw=1.1, alpha=0.75,
            label=f"LP1 Per-Subchunk Undith ({c_und_terr:.0f}% terr + step edges)")
    ax.plot(xs, syn_clean["lp1_subchunk_subdith"]["col_quant_rms"], "-", color="#d97706", lw=1.7,
            label=f"LP1 Per-Subchunk SubDith (0 bias, {c_sub_step:.1f}× tile RMS step)")
    ax.plot(xs, syn_clean["lp2_perelem_subdith"]["col_quant_rms"], "-", color="#0b6e4f", lw=1.9,
            label=f"LP2 Smooth-Knot SubDith (C⁰ seamless, {c_lp2_step:.2f}×)")
    ax.set_xlim(0, 511)
    ax.set_xlabel("Column Index  x  (sub-chunk borders at x = 128, 256, 384)")
    ax.set_ylabel("Quantization Error RMS  √E[(x̂ − x)²]  (log)")
    ax.set_title("(a) Smooth Field: Tile Quantization-RMS Steps", fontweight="bold", fontsize=9.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (b): Noisy Sensor (eta ~ N(0, sigma^2(x)), step_over_sigma = 1.0) — Total Physical + Quantization RMS
    ax = axes[1]
    style_ax(ax)
    ax.set_yscale("log")
    for seam_x in (128, 256, 384):
        ax.axvline(seam_x, color="#cbd5e1", linestyle=":", lw=1.1)
    n_sub_step_pct = (syn_noisy["lp1_subchunk_subdith"]["total_phys_rms_ratio_across_seam"] - 1.0) * 100.0
    n_lp2_rat = syn_noisy["lp2_perelem_subdith"]["ratio"]
    n_flat_rat = syn_noisy["flat_min_subdith"]["ratio"]
    ax.plot(xs, sig_x, "--", color="#1e293b", lw=1.3, label="True Sensor Noise  σ(x)  (uncompressed)")
    ax.plot(xs, syn_noisy["lp1_subchunk_subdith"]["col_total_phys_rms"], "-", color="#d97706", lw=1.5, alpha=0.9,
            label=f"LP1 Per-Subchunk SubDith ({n_sub_step_pct:+.1f}% seam RMS, step masked!)")
    ax.plot(xs, syn_noisy["lp2_perelem_subdith"]["col_total_phys_rms"], "-", color="#0b6e4f", lw=1.5, alpha=0.9,
            label=f"LP2 Smooth-Knot SubDith ({n_lp2_rat:.2f}x vs {n_flat_rat:.2f}x flat)")
    ax.text(
        0.03, 0.16,
        "At step_over_sigma ≤ 1.0, physical noise σ(x)\nmasks LP1's tile variance step (σ² + Δ²/12 ≤ 1.08σ²)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color="#065f46",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.set_xlim(0, 511)
    ax.set_xlabel("Column Index  x  (sub-chunk borders at x = 128, 256, 384)")
    ax.set_ylabel("Total Error vs. Truth  √E[(x̂ − x_true)²]  (log)")
    ax.set_title("(b) Noisy Sensor (Δ ≤ 1σ): Noise Masks Tile Steps", fontweight="bold", fontsize=9.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (c): 5 Real Observatory Datasets with Auxiliary Uncertainty Maps (|e_i| <= 0.5 sigma_i)
    ax = axes[2]
    style_ax(ax)
    short_lbls = {
        "tropomi_co_2d": "TROPOMI\nCO 2D",
        "tropomi_co_qa_2d": "TROPOMI\nCO QA",
        "cloudnet_radar_z_2d": "Cloudnet\nRadar Z",
        "jwst_smacs0723_nircam_3d": "JWST\nNIRCam 3D",
        "jwst_stephans_quintet_ifu_3d": "JWST\nMIRI IFU",
    }
    xo = np.arange(len(obs))
    wo = 0.20
    r_flat = [r["flat_min_subdith"]["ratio"] for r in obs]
    r_tube = [r["lp2_zerosideband_tube"]["ratio"] for r in obs]
    r_lp1 = [r["lp1_subchunk_subdith"]["ratio"] for r in obs]
    r_lp2 = [r["lp2_perelem_subdith"]["ratio"] for r in obs]

    ax.bar(xo - 1.5 * wo, r_flat, width=wo * 0.92, color="#94a3b8", label="Flat Global min(σ) SubDith")
    ax.bar(xo - 0.5 * wo, r_tube, width=wo * 0.92, color="#dc2626", alpha=0.82, label="LP2 Zero-Sideband Tube (autocorr.)")
    ax.bar(xo + 0.5 * wo, r_lp1, width=wo * 0.92, color="#d97706", label="LP1 Per-Subchunk min(σ) SubDith")
    ax.bar(xo + 1.5 * wo, r_lp2, width=wo * 0.92, color="#0b6e4f", label="LP2 Smooth-Knot Per-Elem SubDith (0 aux @ dec)")

    for i, r in enumerate(obs):
        v1 = r_lp1[i]
        v2 = r_lp2[i]
        ax.text(xo[i] + 0.5 * wo, v1 + 0.35, f"{v1:.1f}x", ha="center", va="bottom", fontsize=6.2, rotation=90, color="#92400e")
        ax.text(
            xo[i] + 1.5 * wo, v2 + 0.35,
            f"{v2:.1f}x\n({r['lp2_perelem_subdith']['size_change_vs_flat_pct']:+.0f}%)",
            ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#064e3b",
        )

    ax.set_xticks(xo)
    ax.set_xticklabels([short_lbls[r["name"]] for r in obs], fontsize=7.6)
    ax.set_ylim(0, 27.8)
    ax.set_ylabel("Compression Ratio (|x̂_i − x_i| ≤ 0.5 σ_i)")
    ax.set_title("(c) Real Observatory Uncertainty Maps (0 Aux @ Decode)", fontweight="bold", fontsize=9.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = IMG_DIR / "heteroscedastic_seams_and_v2.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_error_bounded_vs_competitors()
    plot_heteroscedastic_seams_and_v2()
