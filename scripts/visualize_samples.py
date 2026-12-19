#!/usr/bin/env python3
"""Generate visual analysis figures for all 30 LPCodec sample datasets.

Reads ./tmp/sample_data/manifest.json and the corresponding .npy arrays,
renders one tailored 3-panel PNG per dataset plus a corpus overview chart into
./docs/images/samples/, and prints/saves computed per-dataset diagnostics.

Run with:
    uv run --with matplotlib --with numpy python3 scripts/visualize_samples.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


# Missing / nodata values are left blank (white) in 2D plots.
NODATA_COLOR = "white"

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.titlesize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 125,
    }
)


def make_cmap(name: str, bad_color: str = NODATA_COLOR):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad(color=bad_color)
    return cmap


def get_valid_mask(arr: np.ndarray, nodata: Any) -> np.ndarray:
    if nodata == "NaN":
        return ~np.isnan(arr)
    if nodata is not None:
        return arr != nodata
    return np.ones(arr.shape, dtype=bool)


def compute_axis_rhos(arr: np.ndarray, valid_mask: np.ndarray) -> List[float]:
    rhos: List[float] = []
    is_complex = np.issubdtype(arr.dtype, np.complexfloating)
    for ax in range(arr.ndim):
        if arr.shape[ax] < 2:
            rhos.append(float("nan"))
            continue
        sl0 = [slice(None)] * arr.ndim
        sl1 = [slice(None)] * arr.ndim
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        m = valid_mask[tuple(sl0)] & valid_mask[tuple(sl1)]
        if int(np.sum(m)) < 10:
            rhos.append(float("nan"))
            continue
        a_raw = arr[tuple(sl0)][m]
        b_raw = arr[tuple(sl1)][m]
        a = (a_raw.real if is_complex else a_raw).astype(np.float64)
        b = (b_raw.real if is_complex else b_raw).astype(np.float64)
        if a.size > 250_000:
            step = a.size // 250_000
            a, b = a[::step], b[::step]
        sa, sb = float(a.std()), float(b.std())
        if sa == 0.0 or sb == 0.0:
            rhos.append(float("nan"))
        else:
            rhos.append(float(np.corrcoef(a, b)[0, 1]))
    return rhos


def compute_complex_axis_metrics(
    arr: np.ndarray, valid_mask: np.ndarray
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
    """Compute (rho_im, rho_abs, |rho_C|, angle_deg) per axis for complex arrays."""
    rhos_im: List[Optional[float]] = []
    rhos_abs: List[Optional[float]] = []
    rhos_c_abs: List[Optional[float]] = []
    rhos_c_deg: List[Optional[float]] = []
    for ax in range(arr.ndim):
        if arr.shape[ax] < 2:
            rhos_im.append(None)
            rhos_abs.append(None)
            rhos_c_abs.append(None)
            rhos_c_deg.append(None)
            continue
        sl0 = [slice(None)] * arr.ndim
        sl1 = [slice(None)] * arr.ndim
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        m = valid_mask[tuple(sl0)] & valid_mask[tuple(sl1)]
        if int(np.sum(m)) < 10:
            rhos_im.append(None)
            rhos_abs.append(None)
            rhos_c_abs.append(None)
            rhos_c_deg.append(None)
            continue
        a = arr[tuple(sl0)][m].astype(np.complex128)
        b = arr[tuple(sl1)][m].astype(np.complex128)
        if a.size > 250_000:
            step = a.size // 250_000
            a, b = a[::step], b[::step]
        ai, bi = a.imag, b.imag
        rhos_im.append(
            None if ai.std() == 0 or bi.std() == 0 else round(float(np.corrcoef(ai, bi)[0, 1]), 4)
        )
        aa, ba = np.abs(a), np.abs(b)
        rhos_abs.append(
            None if aa.std() == 0 or ba.std() == 0 else round(float(np.corrcoef(aa, ba)[0, 1]), 4)
        )
        a0 = a - a.mean()
        b0 = b - b.mean()
        denom = float(np.sqrt(np.real(np.vdot(a0, a0)) * np.real(np.vdot(b0, b0))))
        if denom == 0.0:
            rhos_c_abs.append(None)
            rhos_c_deg.append(None)
        else:
            cc = np.vdot(b0, a0) / denom
            rhos_c_abs.append(round(float(abs(cc)), 4))
            rhos_c_deg.append(round(float(np.degrees(np.angle(cc))), 1))
    return rhos_im, rhos_abs, rhos_c_abs, rhos_c_deg


def compute_stats(arr: np.ndarray, meta: Dict[str, Any]) -> Dict[str, Any]:
    valid_mask = get_valid_mask(arr, meta["nodata"])
    vals = arr[valid_mask]
    n_tot = arr.size
    n_val = vals.size
    nd_pct = 100.0 * (1.0 - n_val / n_tot)
    zero_pct = 100.0 * float(np.sum(vals == 0)) / n_tot if n_val > 0 else 0.0
    is_complex = np.issubdtype(arr.dtype, np.complexfloating)
    if n_val > 0:
        fvals = np.abs(vals).astype(np.float64) if is_complex else vals.astype(np.float64)
        qs = [float(x) for x in np.percentile(fvals, [0, 1, 5, 50, 95, 99, 100])]
        sample = vals if n_val <= 250_000 else vals[:: max(1, n_val // 250_000)]
        nuniq = int(len(np.unique(sample)))
    else:
        qs = [0.0] * 7
        nuniq = 0
    rhos = compute_axis_rhos(arr, valid_mask)
    rhos_im: Optional[List[Optional[float]]] = None
    rhos_abs: Optional[List[Optional[float]]] = None
    rhos_c_abs: Optional[List[Optional[float]]] = None
    rhos_c_deg: Optional[List[Optional[float]]] = None
    if is_complex:
        rhos_im, rhos_abs, rhos_c_abs, rhos_c_deg = compute_complex_axis_metrics(arr, valid_mask)

    min_tz: Optional[int] = None
    if arr.dtype in (np.float32, np.complex64) and n_val > 0:
        bits = vals.view(np.uint32)
        nz = bits[(bits & np.uint32(0x7FFF_FFFF)) != 0]
        if nz.size > 0:
            or_all = int(np.bitwise_or.reduce(nz))
            min_tz = (or_all & -or_all).bit_length() - 1 if or_all else 32
    elif arr.dtype in (np.float64, np.complex128) and n_val > 0:
        bits = vals.view(np.uint64)
        nz = bits[(bits & np.uint64(0x7FFF_FFFF_FFFF_FFFF)) != 0]
        if nz.size > 0:
            or_all = int(np.bitwise_or.reduce(nz))
            min_tz = (or_all & -or_all).bit_length() - 1 if or_all else 64

    return {
        "name": meta["name"],
        "group": meta["group"],
        "domain": meta["domain"],
        "ndim": meta["ndim"],
        "shape": meta["shape"],
        "axes": meta["axes"],
        "dtype": meta["dtype"],
        "is_complex": bool(is_complex),
        "nodata": meta["nodata"],
        "nodata_pct": round(nd_pct, 2),
        "zero_pct": round(zero_pct, 2),
        "nbytes": meta["nbytes"],
        "unique_approx": nuniq,
        "p0": qs[0],
        "p1": qs[1],
        "p5": qs[2],
        "p50": qs[3],
        "p95": qs[4],
        "p99": qs[5],
        "p100": qs[6],
        "rhos": [None if np.isnan(r) else round(r, 4) for r in rhos],
        "rhos_im": rhos_im,
        "rhos_abs": rhos_abs,
        "rhos_complex_abs": rhos_c_abs,
        "rhos_complex_deg": rhos_c_deg,
        "min_tz": min_tz,
        "description": meta["description"],
        "source_name": meta["source_name"],
        "regime_tags": meta.get("regime_tags", []),
    }


def mask_to_float(slice_arr: np.ndarray, nodata: Any) -> np.ndarray:
    out = slice_arr.astype(np.float64, copy=True)
    if nodata == "NaN":
        return out
    if nodata is not None:
        out[slice_arr == nodata] = np.nan
    return out


def robust_vmin_vmax(
    data: np.ndarray,
    symmetric_zero: bool = False,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> Tuple[float, float]:
    fin = data[np.isfinite(data)]
    if fin.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.percentile(fin, p_low)), float(np.percentile(fin, p_high))
    if symmetric_zero:
        m = max(abs(lo), abs(hi), 1e-12)
        return -m, m
    if hi <= lo:
        lo, hi = float(fin.min()), float(fin.max())
        if hi <= lo:
            return lo - 1.0, hi + 1.0
    return lo, hi


def plot_dist_and_rho(
    ax_hist: plt.Axes,
    arr: np.ndarray,
    valid_mask: np.ndarray,
    stats: Dict[str, Any],
    *,
    log_x: bool = False,
    per_channel: bool = False,
    channel_axis: int = 1,
    channel_labels: Optional[List[str]] = None,
) -> None:
    """Right-hand panel: valid value distribution + inset/bottom bar of per-axis lag-1 rho."""
    # Split ax_hist vertically: top 62% histogram, bottom 30% lag-1 correlation bars
    pos = ax_hist.get_position()
    ax_hist.set_visible(False)
    fig = ax_hist.figure

    ax_top = fig.add_axes([pos.x0, pos.y0 + pos.height * 0.45, pos.width, pos.height * 0.55])
    ax_bot = fig.add_axes([pos.x0, pos.y0, pos.width, pos.height * 0.27])

    vals = arr[valid_mask]
    if vals.size > 300_000:
        vals = vals[:: max(1, vals.size // 300_000)]

    if per_channel and arr.shape[channel_axis] <= 4:
        colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]
        for c in range(arr.shape[channel_axis]):
            c_arr = np.take(arr, c, axis=channel_axis)
            c_m = np.take(valid_mask, c, axis=channel_axis)
            cv = c_arr[c_m].astype(np.float64)
            if cv.size > 100_000:
                cv = cv[:: max(1, cv.size // 100_000)]
            if cv.size == 0:
                continue
            lo, hi = np.percentile(cv, [0.5, 99.5])
            lbl = channel_labels[c] if channel_labels else f"ch {c}"
            ax_top.hist(
                cv[(cv >= lo) & (cv <= hi)],
                bins=45,
                alpha=0.55,
                color=colors[c % len(colors)],
                label=lbl,
                density=True,
            )
        ax_top.legend(frameon=False, loc="upper right")
    elif vals.size > 0:
        fvals = vals.astype(np.float64)
        if log_x:
            pos_vals = fvals[fvals > 0]
            if pos_vals.size > 0:
                lv = np.log10(pos_vals)
                ax_top.hist(lv, bins=50, color="#3b6ea5", alpha=0.85, edgecolor="none")
                ax_top.set_xlabel("log10(valid value)", fontsize=7.5)
        else:
            lo, hi = np.percentile(fvals, [0.5, 99.5])
            if hi <= lo:
                lo, hi = float(fvals.min()), float(fvals.max())
            clipped = fvals[(fvals >= lo) & (fvals <= hi)]
            nuniq = stats["unique_approx"]
            bins = min(50, max(12, nuniq)) if nuniq < 50 else 50
            ax_top.hist(clipped, bins=bins, color="#3b6ea5", alpha=0.85, edgecolor="none")
            ax_top.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))

    ax_top.set_yticks([])
    title_bits = []
    if stats["nodata_pct"] > 0.0:
        title_bits.append(f"nodata {stats['nodata_pct']:.1f}%")
    if stats["zero_pct"] >= 1.0:
        title_bits.append(f"exact 0: {stats['zero_pct']:.1f}%")
    if stats["min_tz"] is not None and stats["min_tz"] >= 4:
        title_bits.append(f"min_tz={stats['min_tz']}")
    suffix = f" ({', '.join(title_bits)})" if title_bits else ""
    ax_top.set_title(f"Value distribution{suffix}", fontsize=8.5, pad=3)

    # Bottom: lag-1 autocorrelation per axis
    axes_names = stats["axes"]
    rhos = [0.0 if r is None else r for r in stats["rhos"]]
    y_pos = np.arange(len(axes_names))
    ax_bot.barh(y_pos, rhos, color="#4c78a8", height=0.62)
    ax_bot.axvline(0.0, color="#444444", linewidth=0.7)
    ax_bot.set_xlim(-0.35, 1.15)
    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels(axes_names, fontsize=7.5)
    ax_bot.invert_yaxis()
    ax_bot.set_xlabel("Lag-1 autocorrelation (ρ)", fontsize=7.5)
    for idx, r in enumerate(stats["rhos"]):
        if r is None:
            continue
        x_txt = max(r, 0.0) + 0.02
        ax_bot.text(x_txt, idx, f"{r:.2f}", va="center", ha="left", fontsize=7.0, color="#222222")


def add_header(fig: plt.Figure, stats: Dict[str, Any]) -> None:
    shape_str = " × ".join(f"{n}" for n in stats["shape"])
    axes_str = ", ".join(stats["axes"])
    mb = stats["nbytes"] / (1024 * 1024)
    size_str = f"{mb:.2f} MB" if mb >= 0.5 else f"{stats['nbytes'] / 1024:.0f} KB"
    nd_str = f"nodata={stats['nodata']}" if stats["nodata"] is not None else "no nodata"
    fig.suptitle(
        f"{stats['name']}  |  {stats['ndim']}D ({shape_str}) [{axes_str}]  |  {stats['dtype']} ({size_str})  |  {nd_str}",
        fontweight="bold",
        y=0.985,
    )


def plot_1d(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    name = meta["name"]
    valid = get_valid_mask(arr, meta["nodata"])
    y = mask_to_float(arr, meta["nodata"])
    x = np.arange(arr.shape[0])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.84, wspace=0.28)

    if name == "ligo_gw150914_strain_1d":
        fs = 16384.0
        t_sec = x / fs
        axes[0].plot(t_sec[::16], y[::16], linewidth=0.65, color="#1f77b4")
        axes[0].set_title("32 s Hanford H1 strain around GW150914")
        axes[0].set_xlabel("time (s, 16,384 Hz)")
        axes[0].set_ylabel("strain h(t)")
        axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))

        # Log-log amplitude spectral density via windowed Welch segments
        nperseg = 16384
        win = np.hanning(nperseg)
        w_norm = float(np.sum(win * win)) * fs
        n_seg = arr.shape[0] // nperseg
        psd = np.zeros(nperseg // 2 + 1, dtype=np.float64)
        for s_i in range(n_seg):
            seg = arr[s_i * nperseg : (s_i + 1) * nperseg].astype(np.float64)
            ft = np.fft.rfft((seg - seg.mean()) * win)
            psd += (np.abs(ft) ** 2) * (2.0 / w_norm)
        psd /= max(n_seg, 1)
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
        axes[1].loglog(freqs[10:], np.sqrt(psd[10:]), linewidth=0.75, color="#d62728")
        axes[1].set_xlim(10, fs / 2)
        axes[1].set_title("Amplitude spectral density √S_h(f)")
        axes[1].set_xlabel("frequency (Hz)")
        axes[1].set_ylabel("strain / √Hz")

        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name == "wmap_cmb_healpix_1d":
        # Decode first base HEALPix NESTED face (Nside=512 -> 262,144 pixels) via Morton Z-order bit-deinterleaving
        nside = 512
        npix_face = nside * nside
        idx = np.arange(npix_face, dtype=np.uint32)
        ix = np.zeros_like(idx)
        iy = np.zeros_like(idx)
        for bit in range(9):
            ix |= ((idx >> (2 * bit)) & 1) << bit
            iy |= ((idx >> (2 * bit + 1)) & 1) << bit
        face = np.empty((nside, nside), dtype=np.float32)
        face[iy, ix] = arr[:npix_face]
        vmin, vmax = robust_vmin_vmax(face, symmetric_zero=True)
        im = axes[0].imshow(face, origin="lower", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
        axes[0].set_title("HEALPix NESTED base tile 0 (mK, Morton unpacked)")
        axes[0].set_xlabel("x_face (0–511)")
        axes[0].set_ylabel("y_face (0–511)")

        s0 = 131072
        axes[1].plot(np.arange(s0, s0 + 512), y[s0 : s0 + 512], linewidth=0.85, color="#1f77b4")
        axes[1].axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        axes[1].set_title("Zoomed 1D NESTED Z-order trace [131072:131584]")
        axes[1].set_xlabel("healpix_nested index")
        axes[1].set_ylabel("ΔT (mK)")

        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name == "tess_wasp18b_lc_1d":
        cad_days = x * (2.0 / 1440.0)
        axes[0].plot(cad_days, y, linewidth=0.55, color="#1f77b4")
        axes[0].set_title("TESS 2-min light curve of WASP-18 (Sector 1)")
        axes[0].set_xlabel("elapsed time (days)")
        axes[0].set_ylabel("PDCSAP flux (e⁻/s)")

        period_d = 0.941452
        fin_idx = np.where(valid)[0]
        min_i = int(fin_idx[np.argmin(y[fin_idx])])
        t0_d = cad_days[min_i]
        phase = ((cad_days - t0_d + 0.5 * period_d) % period_d) / period_d - 0.5
        in_tr = valid & (np.abs(phase) <= 0.14)
        order = np.argsort(phase[in_tr])
        axes[1].scatter(phase[in_tr][order] * 24.0, y[in_tr][order], s=2.5, alpha=0.45, color="#1f77b4", label="2-min cadences")
        sig_rel = (meta.get("standard_error") or {}).get("sigma_file")
        if sig_rel:
            sp = out_path.resolve().parents[3] / "tmp" / "sample_data" / sig_rel
            if sp.exists():
                med_s = float(np.nanmedian(np.load(sp)))
                med_f = float(np.nanmedian(y))
                axes[1].axhspan(med_f - med_s, med_f + med_s, color="#dc2626", alpha=0.18, label=f"±1σ ({med_s:.1f} e⁻/s)")
        axes[1].set_title("Phase-folded WASP-18b transit (P = 0.9415 d)")
        axes[1].set_xlabel("time from mid-transit (hours)")
        axes[1].set_ylabel("flux (e⁻/s)")
        axes[1].legend(frameon=False, loc="lower right")
        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name == "mbari_hydrophone_1d":
        fs = 256_000.0
        t_sec = x / fs
        dc = float(np.mean(y))
        y_ac = y - dc
        axes[0].plot(t_sec[::64], y_ac[::64], linewidth=0.55, color="#0f766e")
        axes[0].set_title(f"MBARI MARS deep-sea hydrophone (DC={dc:.0f} removed)")
        axes[0].set_xlabel("time (s, 256 kHz)")
        axes[0].set_ylabel("AC pressure (24-bit counts)")

        nperseg = 16384
        win = np.hanning(nperseg)
        w_norm = float(np.sum(win * win)) * fs
        n_seg = arr.shape[0] // nperseg
        psd = np.zeros(nperseg // 2 + 1, dtype=np.float64)
        for s_i in range(n_seg):
            seg = y_ac[s_i * nperseg : (s_i + 1) * nperseg]
            ft = np.fft.rfft((seg - seg.mean()) * win)
            psd += (np.abs(ft) ** 2) * (2.0 / w_norm)
        psd /= max(n_seg, 1)
        freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
        axes[1].loglog(freqs[2:], np.sqrt(psd[2:]), linewidth=0.75, color="#d97706")
        axes[1].set_xlim(20, fs / 2)
        axes[1].set_title("Ocean acoustic amplitude spectrum (20 Hz–128 kHz)")
        axes[1].set_xlabel("frequency (Hz)")
        axes[1].set_ylabel("counts / √Hz")
        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name == "xiph_ed_audio_mono_1d":
        fs = 48_000.0
        t_sec = x / fs
        axes[0].plot(t_sec[::120], y[::120], linewidth=0.5, color="#1f77b4")
        axes[0].set_title("60 s mono soundtrack waveform (48 kHz)")
        axes[0].set_xlabel("time (s)")
        axes[0].set_ylabel("amplitude (int16)")

        s0 = 960_000
        axes[1].plot((np.arange(960) / fs) * 1000.0, y[s0 : s0 + 960], linewidth=0.9, color="#d62728")
        axes[1].set_title("Zoomed 20 ms waveform (t = 20.00 s)")
        axes[1].set_xlabel("elapsed time (ms)")
        axes[1].set_ylabel("amplitude (int16)")
        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name in ("pco_airq_timestamp_1d", "pco_airq_kafkats_1d"):
        t_hr = (arr.astype(np.float64) - float(arr[0])) / 3.6e12
        axes[0].plot(x[::200], t_hr[::200], linewidth=1.0, color="#1f77b4")
        axes[0].set_title("Cumulative elapsed clock over 823,743 events")
        axes[0].set_xlabel("row index")
        axes[0].set_ylabel("elapsed time (hours)")

        dt_ms = np.diff(arr[:4000]) / 1.0e6
        axes[1].plot(np.arange(len(dt_ms)), dt_ms, linewidth=0.75, color="#059669")
        axes[1].set_title(
            "Inter-event Δt (ms, exact 1 µs multiples)"
            if name == "pco_airq_timestamp_1d"
            else "Broker Δt (ms, exact 1 ms multiples, trimodal)"
        )
        axes[1].set_xlabel("row index (first 4,000)")
        axes[1].set_ylabel("Δt (ms)")
        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    if name in ("pco_airq_pm25_1d", "pco_airq_p03_1d"):
        axes[0].plot(x[::150], y[::150], linewidth=0.6, color="#1f77b4")
        axes[0].set_title(
            "PM2.5 concentration across 823,743 rows"
            if name == "pco_airq_pm25_1d"
            else "0.3 µm particle count (exact multiples of 3)"
        )
        axes[0].set_xlabel("row index")
        axes[0].set_ylabel("µg/m³" if name == "pco_airq_pm25_1d" else "count / 0.1 L")

        s0 = 150_000
        axes[1].step(np.arange(s0, s0 + 1200), y[s0 : s0 + 1200], where="mid", linewidth=0.85, color="#d97706")
        axes[1].set_title(f"Zoomed sensor staircase [{s0}:{s0 + 1200}]")
        axes[1].set_xlabel("row index")
        axes[1].set_ylabel("stored int16 value")
        plot_dist_and_rho(axes[2], arr, valid, stats)
        add_header(fig, stats)
        fig.savefig(out_path)
        plt.close(fig)
        return

    # Panel 1: full series (nodata breaks the line naturally)
    ax = axes[0]
    ax.plot(x, y, linewidth=0.9, color="#1f77b4")
    ax.set_title("Full along-track series")
    ax.set_xlabel("along_track index")
    ax.set_ylabel("value (raw int32)")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))

    # Panel 2: Zoom + 1st & 2nd difference on a representative window
    ax = axes[1]
    if meta["name"] == "jason3_range_ocean_1d":
        win_start, win_end = 1000, 1900
        best_s = win_start
        best_score = -1.0
        for s in range(0, len(arr) - 900, 300):
            frac = 1.0 - float(valid[s : s + 900].mean())
            transitions = int(np.sum(np.abs(np.diff(valid[s : s + 900].astype(np.int8)))))
            score = transitions if 0.10 <= frac <= 0.50 else 0.0
            if score > best_score:
                best_score = score
                best_s = s
        win_start, win_end = best_s, best_s + 900
        xw = x[win_start:win_end]
        yw = y[win_start:win_end]
        ax.plot(xw, yw, linewidth=1.0, color="#1f77b4")
        ax.set_title(f"Zoomed window [{win_start}:{win_end}]")
        ax.set_xlabel("along_track index")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
    else:
        d1 = np.diff(arr.astype(np.float64))
        d2 = np.diff(d1)
        ax.plot(d1, linewidth=0.9, color="#2ca02c", label="1st diff Δx")
        ax2 = ax.twinx()
        ax2.plot(d2[::10], linewidth=0.6, color="#d62728", alpha=0.75, label="2nd diff Δ²x")
        ax2.spines["top"].set_visible(False)
        ax.set_title("1st & 2nd differences")
        ax.set_xlabel("along_track index")
        ax.set_ylabel("Δx", color="#2ca02c")
        ax2.set_ylabel("Δ²x", color="#d62728")
        ax2.set_xticks(ax.get_xticks())

    plot_dist_and_rho(axes[2], arr, valid, stats)
    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_2d(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    name = meta["name"]
    valid = get_valid_mask(arr, meta["nodata"])
    f = mask_to_float(arr, meta["nodata"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.84, wspace=0.28)

    ax0, ax1, ax2 = axes
    if name == "cloudnet_lidar_beta_2d":
        img = np.log10(np.where(f > 0, f, np.nan)).T  # height on y-axis, time on x-axis
        vmin, vmax = robust_vmin_vmax(img)
        im = ax0.imshow(img, origin="lower", aspect="auto", cmap=make_cmap("viridis"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="log10(β)")
        ax0.set_title("Time × height curtain")
        ax0.set_xlabel("time (30 s steps)")
        ax0.set_ylabel("height bin")
        cov = valid.mean(axis=1)
        ts = np.linspace(100, arr.shape[0] - 100, 4, dtype=int)
        for t in ts:
            if cov[t] < 0.05:
                t = int(np.argmax(cov[max(0, t - 200) : min(arr.shape[0], t + 200)]) + max(0, t - 200))
            ax1.plot(img[:, t], np.arange(arr.shape[1]), linewidth=0.9, alpha=0.85, label=f"t={t}")
        ax1.set_title("Vertical log10(β) profiles")
        ax1.set_xlabel("log10(β)")
        ax1.set_ylabel("height bin")
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats, log_x=True)

    elif name == "cloudnet_radar_z_2d":
        img = f.T
        vmin, vmax = robust_vmin_vmax(img, symmetric_zero=True)
        im = ax0.imshow(img, origin="lower", aspect="auto", cmap=make_cmap("coolwarm"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="dBZ")
        ax0.set_title("Time × height radar reflectivity")
        ax0.set_xlabel("time (30 s steps)")
        ax0.set_ylabel("height bin")
        cov = valid.mean(axis=1)
        for t in np.linspace(200, arr.shape[0] - 200, 4, dtype=int):
            t_best = int(np.argmax(cov[max(0, t - 250) : min(arr.shape[0], t + 250)]) + max(0, t - 250))
            ax1.plot(img[:, t_best], np.arange(arr.shape[1]), linewidth=0.9, alpha=0.85, label=f"t={t_best}")
        ax1.axvline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title("Vertical dBZ profiles")
        ax1.set_xlabel("dBZ")
        ax1.set_ylabel("height bin")
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "jason3_waveforms_2d":
        img = np.log10(np.maximum(f, 0.0) + 1.0).T  # range_gate on y, shot on x
        vmin, vmax = robust_vmin_vmax(img, p_low=1.0, p_high=99.5)
        im = ax0.imshow(img, origin="lower", aspect="auto", cmap=make_cmap("magma"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="log10(count+1)")
        ax0.set_title("Shot × range_gate echogram")
        ax0.set_xlabel("shot index")
        ax0.set_ylabel("range_gate (0–103)")
        for s in [200, 1200, 2400, 3600]:
            ax1.plot(np.arange(arr.shape[1]), f[s], linewidth=1.0, alpha=0.85, label=f"shot {s}")
        ax1.set_title("Individual radar return waveforms")
        ax1.set_xlabel("range_gate")
        ax1.set_ylabel("power count")
        ax1.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats, log_x=True)

    elif name == "chime_frb_waterfall_2d":
        # Coarsen frequency 16x ONLY for clean visual rendering of the 8192-channel waterfall (preserving NaN bands)
        blk = f.reshape(arr.shape[0] // 16, 16, arr.shape[1])
        cnt = np.sum(np.isfinite(blk), axis=1)
        img = np.where(cnt > 0, np.nansum(blk, axis=1) / np.maximum(cnt, 1), np.nan)
        vmin, vmax = robust_vmin_vmax(img, p_low=5.0, p_high=95.0, symmetric_zero=True)
        im = ax0.imshow(img, origin="lower", aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Dynamic spectrum (Jy·ms, RFI NaN = white)")
        ax0.set_xlabel("time bin (0–95)")
        ax0.set_ylabel("coarse freq group (500–700 MHz)")

        # Inverse-variance weighted band average (standard radiometer S/N profile, suppressing RFI-edge channels)
        ch_ok = np.any(np.isfinite(f), axis=1)
        f_ok = f[ch_ok]
        ch_sig = 1.4826 * np.nanmedian(np.abs(f_ok - np.nanmedian(f_ok, axis=1, keepdims=True)), axis=1)
        w = np.where(ch_sig > 0, 1.0 / (ch_sig ** 2), 0.0)[:, None]
        w_valid = np.where(np.isfinite(f_ok), w, 0.0)
        ts_prof = np.sum(np.nan_to_num(f_ok) * w_valid, axis=0) / np.maximum(np.sum(w_valid, axis=0), 1e-12)
        ax1.plot(np.arange(arr.shape[1]), ts_prof, linewidth=1.1, color="#d62728")
        ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title("Inverse-variance band-averaged FRB20180911A pulse")
        ax1.set_xlabel("time bin")
        ax1.set_ylabel("weighted flux (Jy·ms)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in ("argo_socean_temp_2d", "argo_socean_psal_2d"):
        is_temp = name == "argo_socean_temp_2d"
        sec = f.T  # (pressure_level=396, profile=304)
        vmin, vmax = robust_vmin_vmax(sec, p_low=1.0, p_high=99.0)
        cmap_n = "coolwarm" if is_temp else "viridis"
        im = ax0.imshow(sec, origin="upper", aspect="auto", cmap=make_cmap(cmap_n), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="°C" if is_temp else "PSU")
        ax0.set_title("Argo Southern Ocean section (depth × profile)")
        ax0.set_xlabel("float cycle profile (0–303)")
        ax0.set_ylabel("pressure level (0=surface)")

        lv = np.arange(arr.shape[1])
        for p_i in [20, 100, 190, 275]:
            ax1.plot(f[p_i], lv, linewidth=1.0, label=f"prof {p_i}")
        ax1.invert_yaxis()
        ax1.set_title("Vertical water-column casts")
        ax1.set_xlabel("temperature (°C)" if is_temp else "salinity (PSU)")
        ax1.set_ylabel("pressure level")
        ax1.legend(frameon=False, loc="lower right")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "desi_galaxy_spectra_2d":
        vmin, vmax = robust_vmin_vmax(f, p_low=3.0, p_high=97.0, symmetric_zero=True)
        im = ax0.imshow(f, aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("DESI 750 targets × 2,751 blue-arm wavelengths")
        ax0.set_xlabel("wavelength bin (3600–5800 Å)")
        ax0.set_ylabel("fiber target (0–749)")

        wl = np.linspace(3600.0, 5800.0, arr.shape[1])
        cov = valid.mean(axis=1)
        cand_rows = np.where(cov > 0.95)[0]
        p99s = [float(np.nanpercentile(f[r], 99.5)) for r in cand_rows]
        hi_r = int(cand_rows[int(np.argmax(p99s))])
        med_r = int(cand_rows[len(cand_rows) // 2])
        ax1.plot(wl, f[hi_r], linewidth=0.75, color="#1d4ed8", label=f"emission target {hi_r}")
        ax1.plot(wl, f[med_r], linewidth=0.75, color="#059669", alpha=0.85, label=f"continuum target {med_r}")
        ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title("Example galaxy/quasar blue-channel spectra")
        ax1.set_xlabel("wavelength (Å)")
        ax1.set_ylabel("flux (10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹)")
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "esa_worldcover_2d":
        # Official ESA WorldCover nominal class codes -> categorical palette
        wc_codes = [10, 20, 30, 40, 50, 60, 80, 90, 95]
        wc_hex = ["#006400", "#ffbb22", "#ffff4c", "#f096ff", "#fa0000", "#b4b4b4", "#0064c8", "#0096a0", "#00cf75"]
        lut = np.zeros((256, 3), dtype=np.float32)
        for code, hx in zip(wc_codes, wc_hex):
            lut[code] = mcolors.to_rgb(hx)
        rgb_overview = lut[arr[::4, ::4]]
        ax0.imshow(rgb_overview)
        ax0.set_title("ESA WorldCover 10 m southern Finland (41 × 41 km)")
        ax0.set_xlabel("x (downsampled 4×)")
        ax0.set_ylabel("y (downsampled 4×)")

        zoom = lut[arr[1800:2056, 1800:2056]]
        ax1.imshow(zoom)
        ax1.set_title("2.56 × 2.56 km zoom (forest / crop / built-up / water)")
        ax1.set_xlabel("x offset (10 m px)")
        ax1.set_ylabel("y offset (10 m px)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "silesia_xray_2d":
        vmin, vmax = robust_vmin_vmax(f, p_low=1.0, p_high=99.5)
        im = ax0.imshow(f, cmap="gray", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Full 16-bit medical X-ray (2230 × 1900)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        r0, c0 = arr.shape[0] // 2 - 160, arr.shape[1] // 2 - 160
        ax1.imshow(f[r0 : r0 + 320, c0 : c0 + 320], cmap="gray", vmin=vmin, vmax=vmax)
        ax1.set_title(f"320 × 320 anatomical detail [{r0}:{r0+320}, {c0}:{c0+320}]")
        ax1.set_xlabel("x offset")
        ax1.set_ylabel("y offset")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "porotomo_das_2d":
        # (time=4096 @ 1 kHz, channel=384 borehole depth)
        vmin, vmax = robust_vmin_vmax(f, p_low=2.0, p_high=98.0, symmetric_zero=True)
        im = ax0.imshow(f.T, aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Borehole fiber-optic DAS wavefield (channel × time)")
        ax0.set_xlabel("time sample (0–4.096 s @ 1 kHz)")
        ax0.set_ylabel("borehole fiber channel (0–383)")

        t_s = np.arange(arr.shape[0]) / 1000.0
        for ch_i in [32, 128, 224, 320]:
            ax1.plot(t_s[:1000], f[:1000, ch_i], linewidth=0.8, alpha=0.85, label=f"ch {ch_i}")
        ax1.set_title("First 1.0 s seismic strain-rate traces")
        ax1.set_xlabel("time (s)")
        ax1.set_ylabel("strain rate")
        ax1.legend(frameon=False, loc="upper right", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "xiph_ed_audio_stereo_2d":
        fs = 48_000.0
        t_s = np.arange(0, arr.shape[0], 240) / fs
        ax0.plot(t_s, f[::240, 0], linewidth=0.5, alpha=0.85, label="Left", color="#1f77b4")
        ax0.plot(t_s, f[::240, 1], linewidth=0.5, alpha=0.75, label="Right", color="#d62728")
        ax0.set_title("60 s stereo soundtrack (2,880,000 × 2)")
        ax0.set_xlabel("time (s)")
        ax0.set_ylabel("amplitude (int16)")
        ax0.legend(frameon=False, loc="upper right")

        s0 = 960_000
        t_ms = (np.arange(720) / fs) * 1000.0
        ax1.plot(t_ms, f[s0 : s0 + 720, 0], linewidth=0.9, label="L", color="#1f77b4")
        ax1.plot(t_ms, f[s0 : s0 + 720, 1], linewidth=0.9, label="R", color="#d62728")
        ax1.plot(t_ms, f[s0 : s0 + 720, 0] - f[s0 : s0 + 720, 1], linewidth=0.75, linestyle="--", label="L − R", color="#059669")
        ax1.set_title("15 ms stereo zoom & side difference (L − R)")
        ax1.set_xlabel("elapsed time (ms)")
        ax1.set_ylabel("amplitude (int16)")
        ax1.legend(frameon=False, loc="upper right", ncol=3)
        plot_dist_and_rho(ax2, arr, valid, stats)

    else:  # tropomi_co_2d, tropomi_co_qa_2d
        vmin, vmax = robust_vmin_vmax(f)
        im = ax0.imshow(f, origin="upper", aspect="auto", cmap=make_cmap("plasma"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="mol/m²")
        ax0.set_title("Scanline × ground_pixel swath")
        ax0.set_xlabel("ground_pixel")
        ax0.set_ylabel("scanline")
        col_best = int(np.argmax(valid.mean(axis=0)))
        row_best = int(np.argmax(valid.mean(axis=1)))
        ax1.plot(np.arange(arr.shape[0]), f[:, col_best], linewidth=0.9, label=f"along-track (px={col_best})", color="#1f77b4")
        ax1.plot(np.arange(arr.shape[1]), f[row_best, :], linewidth=0.9, label=f"across-track (line={row_best})", color="#d62728", alpha=0.85)
        ax1.set_title("Along-track vs across-track 1D cuts")
        ax1.set_xlabel("index")
        ax1.set_ylabel("CO column (mol/m²)")
        ax1.legend(frameon=False, loc="best")
        plot_dist_and_rho(ax2, arr, valid, stats)

    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_3d(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    name = meta["name"]
    valid = get_valid_mask(arr, meta["nodata"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.84, wspace=0.28)
    ax0, ax1, ax2 = axes

    if name == "aviris_cuprite_3d":
        band_cov = valid.mean(axis=(0, 1))
        b_show = 40 if band_cov[40] > 0.9 else int(np.argmax(band_cov))
        sl = mask_to_float(arr[:, :, b_show], meta["nodata"])
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, cmap=make_cmap("terrain"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Spatial slice y × x (band {b_show})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        wl = np.arange(arr.shape[2])
        for yy, xx in [(20, 20), (48, 80), (90, 40), (105, 105)]:
            sp = mask_to_float(arr[yy, xx, :], meta["nodata"])
            ax1.plot(wl, sp, linewidth=0.9, alpha=0.85, label=f"({yy},{xx})")
        ax1.set_title("Pixel spectra (224 bands)")
        ax1.set_xlabel("wavelength band")
        ax1.set_ylabel("radiance (int16)")
        ax1.legend(frameon=False, loc="upper right", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "goes18_abi_limb_3d":
        t_mid = arr.shape[0] // 2
        sl = mask_to_float(arr[t_mid], meta["nodata"])
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, cmap=make_cmap("inferno"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Spatial slice y × x (t={t_mid})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        hov = mask_to_float(arr[:, arr.shape[1] // 2, :], meta["nodata"])
        ax1.imshow(hov, aspect="auto", cmap=make_cmap("inferno"), vmin=vmin, vmax=vmax)
        ax1.set_title(f"Time × x slice (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("time step")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "goes18_abi_rrqpe_3d":
        nz_counts = (arr > 0).sum(axis=(1, 2))
        t_best = int(np.argmax(nz_counts))
        sl = np.log10(arr[t_best].astype(np.float64) + 1.0)
        vmin, vmax = 0.0, float(np.percentile(sl[sl > 0], 99.0)) if np.any(sl > 0) else 1.0
        im = ax0.imshow(sl, cmap=make_cmap("YlGnBu"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="log10(val+1)")
        ax0.set_title(f"Spatial slice y × x (t={t_best})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        y_best = int(np.argmax((arr > 0).sum(axis=(0, 2))))
        hov = np.log10(arr[:, y_best, :].astype(np.float64) + 1.0)
        ax1.imshow(hov, aspect="auto", cmap=make_cmap("YlGnBu"), vmin=vmin, vmax=vmax)
        ax1.set_title(f"Time × x slice (y={y_best})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("time step")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "hls_s30_fmask_3d":
        t_best = int(np.argmax(valid.mean(axis=(1, 2))))
        sl = mask_to_float(arr[t_best], meta["nodata"])
        im = ax0.imshow(sl, cmap=make_cmap("tab20"), vmin=64, vmax=228)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="Fmask code")
        ax0.set_title(f"Spatial slice y × x (t={t_best})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        hov = mask_to_float(arr[:, arr.shape[1] // 2, :], meta["nodata"])
        ax1.imshow(hov, aspect="auto", cmap=make_cmap("tab20"), vmin=64, vmax=228)
        ax1.set_title(f"Time × x slice (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("date index (0–31)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "janelia_fibsem_3d":
        sl_yx = arr[arr.shape[0] // 2].astype(np.float64)
        sl_zx = arr[:, arr.shape[1] // 2, :].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl_yx)
        im = ax0.imshow(sl_yx, cmap="gray", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Axial slice y × x (z={arr.shape[0] // 2})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        ax1.imshow(sl_zx, cmap="gray", vmin=vmin, vmax=vmax)
        ax1.set_title(f"Orthogonal slice z × x (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("z")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "noaa_ssh_sla_3d":
        t_mid = arr.shape[0] // 2
        sl = arr[t_mid]
        vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=True)
        im = ax0.imshow(sl, origin="lower", aspect="auto", cmap=make_cmap("coolwarm"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="SLA (m)")
        ax0.set_title(f"Spatial slice lat × lon (t={t_mid})")
        ax0.set_xlabel("lon")
        ax0.set_ylabel("lat")
        t_idx = np.arange(arr.shape[0])
        pts = [(15, 25), (30, 60), (45, 95), (20, 105)]
        for yy, xx in pts:
            if valid[:, yy, xx].mean() > 0.8:
                ax1.plot(t_idx, arr[:, yy, xx], linewidth=1.0, label=f"({yy},{xx})")
        ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title("Daily time series at 4 grid points")
        ax1.set_xlabel("day (0–60)")
        ax1.set_ylabel("SLA (m)")
        ax1.legend(frameon=False, loc="best", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "openneuro_mri_t1w_3d":
        sl_yx = mask_to_float(arr[arr.shape[0] // 2], meta["nodata"])
        sl_zx = mask_to_float(arr[:, arr.shape[1] // 2, :], meta["nodata"])
        vmin, vmax = robust_vmin_vmax(sl_yx, p_low=1.0, p_high=99.5)
        im = ax0.imshow(sl_yx, cmap=make_cmap("gray"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Slice y × x (z={arr.shape[0] // 2})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        ax1.imshow(sl_zx, origin="lower", cmap=make_cmap("gray"), vmin=vmin, vmax=vmax)
        ax1.set_title(f"Orthogonal slice z × x (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("z")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "tessera_scales_3d":
        sl = arr[arr.shape[0] // 2]
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap("viridis"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Spatial slice y × x (year=2021)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        yrs = np.arange(2017, 2017 + arr.shape[0])
        for yy, xx in [(10, 20), (25, 60), (45, 90), (55, 110)]:
            ax1.plot(yrs, arr[:, yy, xx], marker="o", markersize=3, linewidth=1.0, label=f"({yy},{xx})")
        ax1.set_title("Per-pixel scales across 9 years")
        ax1.set_xlabel("year")
        ax1.set_ylabel("scale (float32)")
        ax1.legend(frameon=False, loc="best", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "jwst_smacs0723_nircam_3d":
        # (filter=[F277W, F356W, F444W], y=512, x=512) -> asinh color composite (R=F444W, G=F356W, B=F277W)
        chans = []
        for b_i in [2, 1, 0]:
            band = np.nan_to_num(arr[b_i].astype(np.float64), nan=0.0)
            sky = float(np.median(band))
            sig = float(1.4826 * np.median(np.abs(band - sky)))
            scaled = np.arcsinh(np.maximum(band - sky + 0.5 * sig, 0.0) / max(3.0 * sig, 1e-6))
            hi = float(np.percentile(scaled, 99.85))
            chans.append(np.clip(scaled / max(hi, 1e-6), 0.0, 1.0))
        rgb = np.stack(chans, axis=-1)
        ax0.imshow(rgb, origin="lower")
        ax0.set_title("SMACS 0723 asinh RGB (F444W / F356W / F277W)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        # 1D cut across brightest star row showing >10^5:1 dynamic range over sky background
        peak_y, _peak_x = np.unravel_index(int(np.nanargmax(arr[0])), arr[0].shape)
        for b_i, lbl in enumerate(["F277W", "F356W", "F444W"]):
            ax1.semilogy(np.arange(arr.shape[2]), np.maximum(arr[b_i, peak_y, :], 1e-3), linewidth=0.9, label=lbl)
        ax1.set_title(f"Row y={peak_y} flux cut (sky floor + PSF spike)")
        ax1.set_xlabel("x")
        ax1.set_ylabel("MJy/sr (log)")
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats, log_x=True)

    elif name == "jwst_stephans_quintet_ifu_3d":
        # (wavelength=1050, y=43, x=47)
        any_valid = np.any(valid, axis=0)
        med_map = np.full(arr.shape[1:], np.nan, dtype=np.float64)
        med_map[any_valid] = np.nanpercentile(np.where(valid[:, any_valid], arr[:, any_valid], np.nan), 95, axis=0)
        vmin, vmax = robust_vmin_vmax(med_map, p_low=2.0, p_high=99.0)
        im = ax0.imshow(med_map, origin="lower", cmap=make_cmap("inferno"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("95th-pct map (MJy/sr, NaN = white)")
        ax0.set_xlabel("x spaxel")
        ax0.set_ylabel("y spaxel")

        wl = np.arange(arr.shape[0])
        py, px = np.unravel_index(int(np.nanargmax(med_map)), med_map.shape)
        for yy, xx, lbl in [(py, px, f"AGN ({py},{px})"), (21, 23, "core (21,23)"), (15, 18, "halo (15,18)")]:
            if valid[:, yy, xx].mean() > 0.5:
                ax1.plot(wl, arr[:, yy, xx], linewidth=0.8, alpha=0.85, label=lbl)
        ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title("MIRI MRS spectra (1,050 channels)")
        ax1.set_xlabel("wavelength channel")
        ax1.set_ylabel("MJy/sr")
        ax1.legend(frameon=False, loc="upper right")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in ("hsi_indian_pines_3d", "hsi_salinas_3d", "hsi_paviau_3d"):
        # (band, y, x)
        b_show = min(35, arr.shape[0] // 3)
        sl = arr[b_show].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap("terrain"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Spatial scene y × x (band {b_show})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        b_idx = np.arange(arr.shape[0])
        ny, nx = arr.shape[1], arr.shape[2]
        for qy, qx in [(ny // 5, nx // 5), (2 * ny // 5, 3 * nx // 5), (3 * ny // 5, 2 * nx // 5), (4 * ny // 5, 4 * nx // 5)]:
            ax1.plot(b_idx, arr[:, qy, qx], linewidth=0.85, alpha=0.85, label=f"({qy},{qx})")
        ax1.set_title(f"Pixel reflectance spectra ({arr.shape[0]} bands)")
        ax1.set_xlabel("spectral band")
        ax1.set_ylabel("sensor DN")
        ax1.legend(frameon=False, loc="upper right", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in ("era5_mslp_3d", "era5_u10_wind_3d", "era5_precip_6hr_3d", "era5_sst_3d"):
        # (time=32, lon=512, lat=256) -> transpose to lat x lon
        t_mid = arr.shape[0] // 2
        raw_sl = mask_to_float(arr[t_mid], meta["nodata"]).T
        if name == "era5_precip_6hr_3d":
            sl = np.where(np.isfinite(raw_sl), np.log10(np.maximum(raw_sl, 0.0) + 1e-5), np.nan)
            vmin, vmax = -5.0, float(np.nanpercentile(sl, 99.5))
            cmap_n, lbl = "YlGnBu", "log10(m + 10⁻⁵)"
        elif name == "era5_u10_wind_3d":
            sl = raw_sl
            vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=True)
            cmap_n, lbl = "RdBu_r", "m/s"
        elif name == "era5_sst_3d":
            sl = raw_sl - 273.15
            vmin, vmax = robust_vmin_vmax(sl)
            cmap_n, lbl = "turbo", "°C"
        else:
            sl = raw_sl / 100.0
            vmin, vmax = robust_vmin_vmax(sl)
            cmap_n, lbl = "coolwarm", "hPa"
        im = ax0.imshow(sl, origin="lower", aspect="auto", cmap=make_cmap(cmap_n), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label=lbl)
        ax0.set_title(f"Global ERA5 field lat × lon (t={t_mid})")
        ax0.set_xlabel("longitude (0–360°)")
        ax0.set_ylabel("latitude (−90°..+90°)")

        lat_mid = (2 * arr.shape[2]) // 3  # ~30°N mid-latitude storm track
        hov = mask_to_float(arr[:, :, lat_mid], meta["nodata"])
        if name == "era5_precip_6hr_3d":
            hov = np.where(np.isfinite(hov), np.log10(np.maximum(hov, 0.0) + 1e-5), np.nan)
        elif name == "era5_sst_3d":
            hov = hov - 273.15
        elif name == "era5_mslp_3d":
            hov = hov / 100.0
        ax1.imshow(hov, aspect="auto", cmap=make_cmap(cmap_n), vmin=vmin, vmax=vmax)
        ax1.set_title(f"6-hourly Hovmöller time × lon (lat_idx={lat_mid})")
        ax1.set_xlabel("longitude index")
        ax1.set_ylabel("6-hr step (0–31)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "itslive_glacier_vel_3d":
        # (observation=512, y=30, x=30)
        cov = valid.mean(axis=(1, 2))
        obs_best = int(np.argmax(cov))
        sl = mask_to_float(arr[obs_best], meta["nodata"])
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, cmap=make_cmap("plasma"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="m/yr")
        ax0.set_title(f"Jakobshavn ice speed y × x (pair={obs_best})")
        ax0.set_xlabel("x (30 px)")
        ax0.set_ylabel("y (30 px)")

        med_map = np.nanmedian(mask_to_float(arr, meta["nodata"]), axis=0)
        fast_y, fast_x = np.unravel_index(int(np.nanargmax(med_map)), med_map.shape)
        slow_y, slow_x = np.unravel_index(int(np.nanargmin(med_map)), med_map.shape)
        o_idx = np.arange(arr.shape[0])
        ax1.scatter(o_idx, mask_to_float(arr[:, fast_y, fast_x], meta["nodata"]), s=5, alpha=0.7, color="#dc2626", label=f"fast ({fast_y},{fast_x})")
        ax1.scatter(o_idx, mask_to_float(arr[:, slow_y, slow_x], meta["nodata"]), s=5, alpha=0.7, color="#1d4ed8", label=f"margin ({slow_y},{slow_x})")
        ax1.set_title("Ice-flow speed across 512 image pairs")
        ax1.set_xlabel("satellite pair index")
        ax1.set_ylabel("speed (m/yr)")
        ax1.legend(frameon=False, loc="best")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "noaa_oisst_3d":
        # (day=16, lat=360, lon=720) in 0.01 C
        sl = mask_to_float(arr[0], meta["nodata"]) * 0.01
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, origin="lower", aspect="auto", cmap=make_cmap("turbo"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="°C")
        ax0.set_title("Daily OISST v2.1 global ocean (day 0, land=white)")
        ax0.set_xlabel("longitude (0.5° grid)")
        ax0.set_ylabel("latitude (−90°..+90°)")

        sig_rel = (meta.get("standard_error") or {}).get("sigma_file")
        sp_oisst = out_path.resolve().parents[3] / "tmp" / "sample_data" / sig_rel if sig_rel else None
        if sp_oisst is not None and sp_oisst.exists():
            sig_map = np.load(sp_oisst)[0] * 0.01
            svmin, svmax = robust_vmin_vmax(sig_map, p_low=1.0, p_high=99.0)
            im1 = ax1.imshow(sig_map, origin="lower", aspect="auto", cmap=make_cmap("magma"), vmin=svmin, vmax=svmax)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="σ (°C)")
            ax1.set_title("Companion analysis error σ (°C)")
            ax1.set_xlabel("longitude (0.5° grid)")
            ax1.set_ylabel("latitude")
        else:
            diff_sl = (mask_to_float(arr[-1], meta["nodata"]) - mask_to_float(arr[0], meta["nodata"])) * 0.01
            im1 = ax1.imshow(diff_sl, origin="lower", aspect="auto", cmap=make_cmap("RdBu_r"), vmin=-2.5, vmax=2.5)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="ΔT (°C)")
            ax1.set_title("15-day SST change (day 15 − day 0)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "emdb_cryoem_map_3d":
        z_mid = arr.shape[0] // 2
        sl = arr[z_mid].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl, p_low=0.5, p_high=99.7, symmetric_zero=True)
        im = ax0.imshow(sl, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Cryo-EM EMD-17000 density slice (z={z_mid})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        sig_rel = (meta.get("standard_error") or {}).get("sigma_file")
        sp_em = out_path.resolve().parents[3] / "tmp" / "sample_data" / sig_rel if sig_rel else None
        if sp_em is not None and sp_em.exists():
            sig_sl = np.load(sp_em)[z_mid]
            svmin, svmax = robust_vmin_vmax(sig_sl, p_low=1.0, p_high=99.5)
            im1 = ax1.imshow(sig_sl, cmap="magma", vmin=svmin, vmax=svmax)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
            ax1.set_title(f"Half-map local error σ (z={z_mid})")
        else:
            ax1.imshow(arr[:, arr.shape[1] // 2, :], cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax1.set_title("Orthogonal slice z × x")
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "silesia_mr_3d":
        z_mid = arr.shape[0] // 2
        sl = arr[z_mid].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl[sl > 0], p_low=1.0, p_high=99.5)
        im = ax0.imshow(sl, cmap="gray", vmin=0.0, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Head MRI slice y × x (z={z_mid}, 28.1% exact 0 air)")
        ax0.set_xlabel("x (0–511)")
        ax0.set_ylabel("y (0–511)")

        ax1.plot(np.arange(arr.shape[2]), sl[arr.shape[1] // 2, :], linewidth=0.9, color="#1f77b4")
        ax1.set_title(f"Mid-row intensity profile (y={arr.shape[1] // 2}, exact-0 air rails)")
        ax1.set_xlabel("x")
        ax1.set_ylabel("uint16 intensity")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "medical_ct_abdo_3d":
        z_mid = arr.shape[0] // 2
        sl_yx = mask_to_float(arr[z_mid], meta["nodata"])
        im = ax0.imshow(sl_yx, cmap=make_cmap("gray"), vmin=-160.0, vmax=240.0)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Axial CT (z={z_mid}, [-160, +240] HU)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        sl_zx = mask_to_float(arr[:, arr.shape[1] // 2, :], meta["nodata"])
        ax1.imshow(sl_zx, origin="lower", aspect="auto", cmap=make_cmap("gray"), vmin=-160.0, vmax=240.0)
        ax1.set_title(f"Coronal CT reformat z × x (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("z slice")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "nyx_baryon_density_3d":
        z_mid = arr.shape[0] // 2
        lrho = np.log10(np.maximum(arr[z_mid].astype(np.float64), 1e-6))
        vmin, vmax = robust_vmin_vmax(lrho, p_low=0.5, p_high=99.8)
        im = ax0.imshow(lrho, cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="log10(ρ_b)")
        ax0.set_title(f"NYX cosmic-web baryon density (z={z_mid}, 512 × 512)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        py, px = np.unravel_index(int(np.argmax(arr[z_mid])), arr[z_mid].shape)
        r0 = int(np.clip(py - 64, 0, arr.shape[1] - 128))
        c0 = int(np.clip(px - 64, 0, arr.shape[2] - 128))
        im1 = ax1.imshow(lrho[r0 : r0 + 128, c0 : c0 + 128], cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="log10(ρ_b)")
        ax1.set_title(f"128 × 128 halo & filament zoom [{r0}:{r0+128}, {c0}:{c0+128}]")
        ax1.set_xlabel("x offset")
        ax1.set_ylabel("y offset")
        plot_dist_and_rho(ax2, arr, valid, stats, log_x=True)

    elif name == "miranda_density_3d":
        z_mid = arr.shape[0] // 2
        sl = arr[z_mid]
        im = ax0.imshow(sl, cmap="RdYlBu_r", vmin=1.0, vmax=3.0)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="ρ")
        ax0.set_title(f"Miranda Rayleigh–Taylor mixing plane (z={z_mid})")
        ax0.set_xlabel("x (0–383)")
        ax0.set_ylabel("y (0–383)")

        for zz in [0, arr.shape[0] // 2, arr.shape[0] - 1]:
            ax1.plot(np.arange(arr.shape[2]), arr[zz, arr.shape[1] // 2, :], linewidth=0.95, label=f"z={zz}")
        ax1.set_title(f"Fluid density transects across plumes (y={arr.shape[1] // 2})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("density (float64)")
        ax1.legend(frameon=False, loc="best")
        plot_dist_and_rho(ax2, arr, valid, stats)

    else:  # tropomi_co_ak_3d: (scanline, ground_pixel, layer)
        sl = arr[:, :, 10]
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap("cividis"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Scanline × ground_pixel (layer=10)")
        ax0.set_xlabel("ground_pixel")
        ax0.set_ylabel("scanline")
        layers = np.arange(arr.shape[2])
        for s_i, p_i in [(20, 40), (50, 100), (80, 150), (110, 180)]:
            if valid[s_i, p_i, :].mean() > 0.5:
                ax1.plot(arr[s_i, p_i, :], layers, linewidth=1.0, label=f"({s_i},{p_i})")
        ax1.set_title("Vertical averaging-kernel profiles")
        ax1.set_xlabel("averaging kernel")
        ax1.set_ylabel("pressure layer")
        ax1.legend(frameon=False, loc="best")
        plot_dist_and_rho(ax2, arr, valid, stats)

    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_4d(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    name = meta["name"]
    valid = get_valid_mask(arr, meta["nodata"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.84, wspace=0.28)
    ax0, ax1, ax2 = axes

    if name == "cells3d_confocal_4d":
        # (z=60, ch=2, y=128, x=128) -> RGB composite (ch0 magenta/green, ch1 cyan/red)
        z_mid = arr.shape[0] // 2
        c0 = arr[z_mid, 0].astype(np.float64)
        c1 = arr[z_mid, 1].astype(np.float64)
        n0 = np.clip((c0 - np.percentile(c0, 1)) / max(np.percentile(c0, 99.5) - np.percentile(c0, 1), 1.0), 0, 1)
        n1 = np.clip((c1 - np.percentile(c1, 1)) / max(np.percentile(c1, 99.5) - np.percentile(c1, 1), 1.0), 0, 1)
        rgb = np.stack([n1, n0, n1], axis=-1)  # green=membrane, magenta=nuclei
        ax0.imshow(rgb)
        ax0.set_title(f"Mid-z={z_mid} composite (green=ch0, magenta=ch1)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        # Orthogonal z × x composite
        y_mid = arr.shape[2] // 2
        cz0 = arr[:, 0, y_mid, :].astype(np.float64)
        cz1 = arr[:, 1, y_mid, :].astype(np.float64)
        nz0 = np.clip((cz0 - np.percentile(c0, 1)) / max(np.percentile(c0, 99.5) - np.percentile(c0, 1), 1.0), 0, 1)
        nz1 = np.clip((cz1 - np.percentile(c1, 1)) / max(np.percentile(c1, 99.5) - np.percentile(c1, 1), 1.0), 0, 1)
        ax1.imshow(np.stack([nz1, nz0, nz1], axis=-1), aspect="auto")
        ax1.set_title(f"Orthogonal z × x (y={y_mid})")
        ax1.set_xlabel("x")
        ax1.set_ylabel("z (60 planes)")
        plot_dist_and_rho(ax2, arr, valid, stats, per_channel=True, channel_axis=1, channel_labels=["ch0 membrane", "ch1 nuclei"])

    elif name in ("cmip6_ocean_thetao_4d", "cmip6_ocean_thetao_bitround_4d"):
        t_mid = arr.shape[0] // 2
        sl = arr[t_mid, 0]
        vmin, vmax = robust_vmin_vmax(arr[t_mid])
        im = ax0.imshow(sl, origin="lower", aspect="auto", cmap=make_cmap("turbo"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="°C")
        ax0.set_title(f"Surface slice lat × lon (t={t_mid}, depth=0)")
        ax0.set_xlabel("lon")
        ax0.set_ylabel("lat")
        if name == "cmip6_ocean_thetao_4d":
            lat_mid = arr.shape[2] // 2
            sec = arr[t_mid, :, lat_mid, :]
            ax1.imshow(sec, origin="upper", aspect="auto", cmap=make_cmap("turbo"), vmin=vmin, vmax=vmax)
            ax1.set_title(f"Depth × lon section (lat={lat_mid})")
            ax1.set_xlabel("lon")
            ax1.set_ylabel("depth level (0=surface)")
        else:
            bits = arr[valid].view(np.uint32)
            bit_fracs = np.array([float(((bits >> b) & 1).mean()) for b in range(32)])
            ax1.bar(np.arange(32), bit_fracs, color="#4c78a8", width=0.8)
            ax1.set_ylim(0, 1.05)
            ax1.set_xlim(-0.5, 31.5)
            ax1.set_title("IEEE 754 bit-plane 1-bit fraction")
            ax1.set_xlabel("float32 bit index (0=LSB, 31=sign)")
            ax1.set_ylabel("P(bit = 1)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in ("cris_fs_lwir_4d", "cris_fs_swir_4d"):
        # (scan=16, for=30, fov=9, channel=717/637)
        ch_mid = arr.shape[3] // 3
        sl = arr[:, :, 4, ch_mid]
        sym = name == "cris_fs_swir_4d"
        vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=sym)
        cmap_name = "RdBu_r" if sym else "inferno"
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap(cmap_name), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Scan × FOR map (fov=4, ch={ch_mid})")
        ax0.set_xlabel("FOR (0–29)")
        ax0.set_ylabel("scan (0–15)")
        chs = np.arange(arr.shape[3])
        for sc, fo in [(2, 5), (6, 15), (10, 22), (14, 27)]:
            ax1.plot(chs, arr[sc, fo, 4, :], linewidth=0.75, alpha=0.85, label=f"({sc},{fo})")
        if sym:
            ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title(f"IR radiance spectra ({arr.shape[3]} channels)")
        ax1.set_xlabel("spectral channel")
        ax1.set_ylabel("radiance")
        ax1.legend(frameon=False, loc="best", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in (
        "goes18_abi_radm_4d",
        "hls_s30_ard_4d",
        "hls_s30_sits_4d",
        "hls_s30_sits_clear_4d",
        "sentinel1_rtc_4d",
        "sentinel2_l2a_4d",
    ):
        # (time, band/pol, y, x)
        # Pick a representative timestep (partial coverage when dataset has nodata)
        t_cov = valid.mean(axis=(1, 2, 3))
        if stats["nodata_pct"] > 5.0:
            # Prefer a frame with 45%-85% valid pixels so both scene and nodata geometry are visible
            partial = np.where((t_cov >= 0.45) & (t_cov <= 0.85))[0]
            t_best = int(partial[len(partial) // 2]) if partial.size > 0 else int(np.argmax(t_cov))
        else:
            t_best = int(np.argmax(t_cov))
        b_show = 0
        sl = mask_to_float(arr[t_best, b_show], meta["nodata"])
        if name == "sentinel1_rtc_4d":
            sl_plot = 10.0 * np.log10(np.maximum(sl, 1e-6))
            vmin, vmax = robust_vmin_vmax(sl_plot)
            im = ax0.imshow(sl_plot, cmap=make_cmap("gray"), vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="dB")
            ax0.set_title(f"SAR backscatter t={t_best}, pol=0 (dB)")
        else:
            vmin, vmax = robust_vmin_vmax(sl)
            im = ax0.imshow(sl, cmap=make_cmap("viridis"), vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
            ax0.set_title(f"Spatial slice y × x (t={t_best}, band={b_show})")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        # Panel 2: Temporal trajectory across all dates for each band (patch mean or pixel)
        t_idx = np.arange(arr.shape[0])
        # Pick a pixel with high valid count so trace is informative
        pix_cov = valid[:, 0, :, :].mean(axis=0)
        py, px = np.unravel_index(int(np.argmax(pix_cov)), pix_cov.shape)
        n_bands = arr.shape[1]
        for b in range(n_bands):
            tr = mask_to_float(arr[:, b, py, px], meta["nodata"])
            if name == "sentinel1_rtc_4d":
                tr = 10.0 * np.log10(np.maximum(tr, 1e-6))
            ax1.plot(t_idx, tr, marker=".", markersize=3, linewidth=0.95, alpha=0.85, label=f"b{b}")
        ax1.set_title(f"Pixel ({py},{px}) across time ({arr.shape[0]} steps)")
        ax1.set_xlabel("time index")
        ax1.set_ylabel("dB" if name == "sentinel1_rtc_4d" else "value")
        ax1.legend(frameon=False, loc="best", ncol=min(3, n_bands))
        plot_dist_and_rho(ax2, arr, valid, stats, log_x=(name == "sentinel1_rtc_4d"))

    elif name == "openneuro_fmri_bold_4d":
        # (time=121, z=32, y=48, x=40)
        z_mid = arr.shape[1] // 2
        sl = mask_to_float(arr[0, z_mid], meta["nodata"])
        vmin, vmax = robust_vmin_vmax(sl)
        im = ax0.imshow(sl, origin="lower", cmap=make_cmap("gray"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Axial brain slice t=0, z={z_mid}")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        # 4 bright brain voxels over 121 volumes
        t_idx = np.arange(arr.shape[0])
        brain_pts = [(16, 24, 20), (16, 20, 15), (16, 28, 25), (12, 24, 20)]
        for zz, yy, xx in brain_pts:
            ax1.plot(t_idx, arr[:, zz, yy, xx], linewidth=0.9, label=f"({zz},{yy},{xx})")
        ax1.set_title("BOLD voxel time series (121 volumes)")
        ax1.set_xlabel("volume (time)")
        ax1.set_ylabel("BOLD signal")
        ax1.legend(frameon=False, loc="best", ncol=2)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "sdo_hmi_bvec_4d":
        # (time=15, component=3 [Bx, By, Bz], y=256, x=256)
        t_mid = arr.shape[0] // 2
        bz_sl = mask_to_float(arr[t_mid, 2], meta["nodata"])
        lim = float(np.nanpercentile(np.abs(bz_sl), 99.2))
        im = ax0.imshow(bz_sl, origin="lower", cmap=make_cmap("RdBu_r"), vmin=-lim, vmax=lim)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title(f"Solar Bz magnetogram (t={t_mid}, Gauss, limb=white)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        med_abs_bz = np.median(np.abs(arr[:, 2]), axis=0)
        py, px = np.unravel_index(int(np.argmax(med_abs_bz)), med_abs_bz.shape)
        t_min = np.arange(arr.shape[0]) * 12
        for c_i, clbl in enumerate(["Bx", "By", "Bz"]):
            ax1.plot(t_min, arr[:, c_i, py, px], marker="o", markersize=3, linewidth=1.0, label=clbl)
        ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        ax1.set_title(f"Vector B(t) in active sunspot ({py},{px})")
        ax1.set_xlabel("elapsed time (minutes)")
        ax1.set_ylabel("B (Gauss)")
        ax1.legend(frameon=False, loc="best", ncol=3)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name in ("tessera_v2_matryoshka_4d", "tessera_v2_matryoshka_int8_4d"):
        # (year=4, band=128, y=64, x=64)
        sl = arr[arr.shape[0] // 2, 0, :, :].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=True)
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Spatial map y × x (year=2023, band=0)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")

        ch_rms = np.sqrt(np.nanmean(np.square(arr.astype(np.float64)), axis=(0, 2, 3)))
        ch_std = np.nanstd(arr.astype(np.float64), axis=(0, 2, 3))
        b_idx = np.arange(arr.shape[1])
        ax1.plot(b_idx, ch_rms, color="#1d4ed8", linewidth=1.1, label="channel RMS")
        ax1.plot(b_idx, ch_std, color="#059669", linewidth=1.0, label="spatial std")
        se_meta = meta.get("standard_error", {})
        sig_rel = se_meta.get("sigma_file")
        if sig_rel:
            sig_path = out_path.resolve().parents[3] / "tmp" / "sample_data" / sig_rel
            if sig_path.exists():
                sig_b = np.load(sig_path).reshape(-1)
                scale_mult = 10.0 if name == "tessera_v2_matryoshka_4d" else 5.0
                ax1.plot(b_idx, scale_mult * sig_b, color="#dc2626", linewidth=1.3, linestyle="--", label=f"{int(scale_mult)}× σ_Matryoshka")
        for kd in (4, 16, 32, 64):
            ax1.axvline(kd - 0.5, color="#6b7280", linestyle=":", linewidth=0.8)
        ax1.set_title("Matryoshka shells {4,16,32,64,128} & σ_b")
        ax1.set_xlabel("Matryoshka band (0–127)")
        ax1.set_ylabel("amplitude")
        ax1.legend(frameon=False, loc="upper right", fontsize=7.5)
        plot_dist_and_rho(ax2, arr, valid, stats)

    elif name == "exafel_diffraction_4d":
        # (event=4, panel=32, y=185, x=388) -> tile 8x4 mosaic of all 32 CSPAD detector panels for event 0
        ev0 = arr[0].astype(np.float64)
        mosaic = ev0.reshape(8, 4, arr.shape[2], arr.shape[3]).transpose(0, 2, 1, 3).reshape(8 * arr.shape[2], 4 * arr.shape[3])
        vmin, vmax = robust_vmin_vmax(ev0, p_low=2.0, p_high=99.0)
        im = ax0.imshow(mosaic[::4, ::4], aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03, label="ADU")
        ax0.set_title("LCLS CXI 32-panel CSPAD mosaic (event 0)")
        ax0.set_xlabel("tiled panel columns")
        ax0.set_ylabel("tiled panel rows")

        pe, pp, py, px = np.unravel_index(int(np.argmax(arr)), arr.shape)
        r0 = int(np.clip(py - 24, 0, arr.shape[2] - 48))
        c0 = int(np.clip(px - 24, 0, arr.shape[3] - 48))
        patch = np.log10(np.maximum(arr[pe, pp, r0 : r0 + 48, c0 : c0 + 48].astype(np.float64), 1.0))
        im1 = ax1.imshow(patch, cmap="magma")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="log10(ADU)")
        ax1.set_title(f"Bragg diffraction peak zoom (ev={pe}, panel={pp})")
        ax1.set_xlabel("col offset")
        ax1.set_ylabel("row offset")
        plot_dist_and_rho(ax2, arr, valid, stats)

    else:  # tessera_embeddings_4d: (year=9, y=64, x=128, channel=128)
        sl = arr[arr.shape[0] // 2, :, :, 0].astype(np.float64)
        vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=True)
        im = ax0.imshow(sl, aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
        ax0.set_title("Spatial map y × x (year=2021, ch=0)")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        # Year × channel heatmap at one pixel showing temporal continuity vs uncorrelated channels
        yc = arr[:, arr.shape[1] // 2, arr.shape[2] // 2, :].astype(np.float64)
        ax1.imshow(yc, aspect="auto", cmap=make_cmap("RdBu_r"), vmin=-127, vmax=127)
        ax1.set_title("Year × channel at center pixel")
        ax1.set_xlabel("embedding channel (0–127)")
        ax1.set_ylabel("year (2017–2025)")
        plot_dist_and_rho(ax2, arr, valid, stats)

    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_5d(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    # wb2_ifs_ens_5d: (init_time=4, member=8, lead_time=32, lon=64, lat=32)
    valid = get_valid_mask(arr, meta["nodata"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.14, top=0.84, wspace=0.28)
    ax0, ax1, ax2 = axes

    sl = arr[0, 0, 0].T  # lat × lon
    vmin, vmax = robust_vmin_vmax(sl, symmetric_zero=True)
    im = ax0.imshow(sl, origin="lower", aspect="auto", cmap=make_cmap("RdBu_r"), vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.03)
    ax0.set_title("Spatial field (init=0, member=0, lead=0)")
    ax0.set_xlabel("lon")
    ax0.set_ylabel("lat")

    # Ensemble plume across 32 lead times (6h steps = 8 days) for all 8 members
    leads = np.arange(arr.shape[2]) * 6
    lo_i, la_i = arr.shape[3] // 2, arr.shape[4] // 2
    for m in range(arr.shape[1]):
        ax1.plot(leads, arr[0, m, :, lo_i, la_i], linewidth=0.95, alpha=0.8)
    ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
    ax1.set_title("8-member ensemble plume over lead time (init=0)")
    ax1.set_xlabel("lead time (hours)")
    ax1.set_ylabel("value (float32)")

    plot_dist_and_rho(ax2, arr, valid, stats)
    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_complex(arr: np.ndarray, meta: Dict[str, Any], stats: Dict[str, Any], out_path: Path) -> None:
    """Tailored 3-panel figure for complex64 / complex128 SAR & MRI datasets."""
    name = meta["name"]
    valid = get_valid_mask(arr, meta["nodata"])

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))
    fig.subplots_adjust(left=0.05, right=0.985, bottom=0.13, top=0.84, wspace=0.28)
    ax0, ax1, ax2 = axes

    if name == "umbra_sar_slc_2d":
        mag_db = 20.0 * np.log10(np.maximum(np.abs(arr), 1e-6))
        vmin, vmax = robust_vmin_vmax(mag_db, p_low=2.0, p_high=99.5)
        im0 = ax0.imshow(mag_db, cmap=make_cmap("gray"), vmin=vmin, vmax=vmax, aspect="auto")
        ax0.set_title("Amplitude 20·log₁₀|z| (dB)")
        ax0.set_xlabel("range")
        ax0.set_ylabel("azimuth")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

        # Zoom 128x128 phase patch so coherent phase & speckle are visible
        patch = arr[192:320, 448:576]
        im1 = ax1.imshow(np.angle(patch), cmap="twilight", vmin=-np.pi, vmax=np.pi, aspect="equal")
        ax1.set_title("Phase arg(z) zoom [192:320, 448:576]")
        ax1.set_xlabel("range offset")
        ax1.set_ylabel("azimuth offset")
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_ticks([-np.pi, 0.0, np.pi])
        cbar1.set_ticklabels(["-π", "0", "+π"])
    elif name == "mri_kspace_complex_3d":
        sl = arr[0]  # coil 0: (kx=320, ky_line=256)
        log_mag = np.log10(np.maximum(np.abs(sl), 1e-12))
        vmin, vmax = robust_vmin_vmax(log_mag, p_low=1.0, p_high=99.8)
        im0 = ax0.imshow(log_mag, cmap=make_cmap("magma"), vmin=vmin, vmax=vmax, aspect="auto")
        ax0.set_title("Coil 0 log₁₀|k| (centered on DC)")
        ax0.set_xlabel("ky_line")
        ax0.set_ylabel("kx (readout)")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

        # Zoom 96x96 around DC peak to expose the ~107 deg/step kx linear phase fringes
        r_mid, c_mid = sl.shape[0] // 2, sl.shape[1] // 2
        patch = sl[r_mid - 48 : r_mid + 48, c_mid - 48 : c_mid + 48]
        im1 = ax1.imshow(np.angle(patch), cmap="twilight", vmin=-np.pi, vmax=np.pi, aspect="equal")
        ax1.set_title("Coil 0 phase arg(k) zoom near DC")
        ax1.set_xlabel("ky_line offset")
        ax1.set_ylabel("kx offset")
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_ticks([-np.pi, 0.0, np.pi])
        cbar1.set_ticklabels(["-π", "0", "+π"])
    elif name == "alma_antennae_vis_4d":
        # (time=70, baseline=86, freq=96, pol=2)
        t_mid = arr.shape[0] // 2
        sl_bf = arr[t_mid, :, :, 0]
        mag_bf = np.where(np.isfinite(sl_bf.real), np.abs(sl_bf), np.nan)
        vmin, vmax = robust_vmin_vmax(mag_bf, p_low=2.0, p_high=99.0)
        im0 = ax0.imshow(mag_bf, origin="lower", cmap=make_cmap("viridis"), vmin=vmin, vmax=vmax, aspect="auto")
        ax0.set_title(f"Baseline × freq |V| (Jy, t={t_mid}, pol=0, NaN=white)")
        ax0.set_xlabel("frequency channel (CO 3–2)")
        ax0.set_ylabel("baseline index (0–85)")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

        # Pick baseline with highest valid fraction and show time × freq phase fringes
        bl_cov = np.isfinite(arr[:, :, :, 0].real).mean(axis=(0, 2))
        bl_best = int(np.argmax(bl_cov))
        tf_slice = arr[:, bl_best, :, 0]
        phs_tf = np.where(np.isfinite(tf_slice.real), np.angle(tf_slice), np.nan)
        im1 = ax1.imshow(phs_tf, origin="lower", cmap=make_cmap("twilight"), vmin=-np.pi, vmax=np.pi, aspect="auto")
        ax1.set_title(f"Time × freq phase arg(V) (baseline={bl_best})")
        ax1.set_xlabel("frequency channel")
        ax1.set_ylabel("time integration (0–69)")
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_ticks([-np.pi, 0.0, np.pi])
        cbar1.set_ticklabels(["-π", "0", "+π"])
    else:
        # Spatial complex 3D MRI (openneuro_mri_t2star_complex_3d): mid-z magnitude & phase
        z_mid = arr.shape[0] // 2
        sl = arr[z_mid]
        mag = np.abs(sl).astype(np.float64)
        mag_masked = np.where(mag == 0.0, np.nan, mag)
        vmin, vmax = robust_vmin_vmax(mag_masked, p_low=1.0, p_high=99.5)
        im0 = ax0.imshow(mag_masked, cmap=make_cmap("gray"), vmin=vmin, vmax=vmax, aspect="equal")
        ax0.set_title(f"Mid-slice z={z_mid} magnitude |z|")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

        phs = np.where(mag == 0.0, np.nan, np.angle(sl))
        im1 = ax1.imshow(phs, cmap=make_cmap("twilight"), vmin=-np.pi, vmax=np.pi, aspect="equal")
        ax1.set_title(f"Mid-slice z={z_mid} phase arg(z)")
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_ticks([-np.pi, 0.0, np.pi])
        cbar1.set_ticklabels(["-π", "0", "+π"])

    # Right-hand panel: top = log10|z| distribution, bottom = grouped Re / |ρ_C| / |z| lag-1 bars
    pos = ax2.get_position()
    ax2.set_visible(False)
    ax_top = fig.add_axes([pos.x0, pos.y0 + pos.height * 0.60, pos.width, pos.height * 0.40])
    ax_bot = fig.add_axes([pos.x0, pos.y0, pos.width, pos.height * 0.31])

    vals = arr[valid]
    if vals.size > 300_000:
        vals = vals[:: max(1, vals.size // 300_000)]
    mags = np.abs(vals)
    pos_mags = mags[mags > 0]
    if pos_mags.size > 0:
        ax_top.hist(np.log10(pos_mags), bins=50, color="#3b6ea5", alpha=0.85, edgecolor="none")
        ax_top.set_xlabel("log₁₀|z|", fontsize=7.5, labelpad=1)
    ax_top.set_yticks([])
    title_bits = []
    if stats["nodata_pct"] > 0.0:
        title_bits.append(f"nodata {stats['nodata_pct']:.1f}%")
    if stats["zero_pct"] >= 1.0:
        title_bits.append(f"exact 0: {stats['zero_pct']:.1f}%")
    if stats["min_tz"] is not None and stats["min_tz"] >= 4:
        title_bits.append(f"min_tz={stats['min_tz']}")
    suffix = f" ({', '.join(title_bits)})" if title_bits else ""
    ax_top.set_title(f"Magnitude distribution{suffix}", fontsize=8.5, pad=3)

    axes_names = stats["axes"]
    y_pos = np.arange(len(axes_names))
    h = 0.25
    r_re = [0.0 if r is None else r for r in stats["rhos"]]
    r_ca = [0.0 if r is None else r for r in (stats["rhos_complex_abs"] or [])]
    r_ab = [0.0 if r is None else r for r in (stats["rhos_abs"] or [])]
    degs = stats["rhos_complex_deg"] or [None] * len(axes_names)

    ax_bot.barh(y_pos - h, r_re, color="#4c78a8", height=h, label="ρ(Re)")
    ax_bot.barh(y_pos, r_ca, color="#f58518", height=h, label="|ρ_C|")
    ax_bot.barh(y_pos + h, r_ab, color="#54a24b", height=h, label="ρ(|z|)")
    ax_bot.axvline(0.0, color="#444444", linewidth=0.7)
    ax_bot.set_xlim(-0.30, 1.52)
    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels(axes_names, fontsize=7.5)
    ax_bot.invert_yaxis()
    ax_bot.set_xlabel("Lag-1 correlation", fontsize=7.5)
    ax_bot.legend(frameon=False, loc="lower center", fontsize=7.0, ncol=3, bbox_to_anchor=(0.5, 1.02))
    for idx, (ca, dg) in enumerate(zip(r_ca, degs)):
        ang_txt = f" ({dg:+.0f}°)" if dg is not None else ""
        ax_bot.text(max(ca, 0.0) + 0.02, idx, f"{ca:.2f}{ang_txt}", va="center", ha="left", fontsize=6.6, color="#a64d00")

    add_header(fig, stats)
    fig.savefig(out_path)
    plt.close(fig)


def plot_overview(all_stats: List[Dict[str, Any]], out_path: Path) -> None:
    """Create a corpus-wide overview figure: sparsity (nodata + exact 0) and axis autocorrelation range."""
    # Sort by domain order matching sample_datasets.md Sections 1..10, then ndim, then name
    domain_order = {
        "eo": 0,
        "sits": 1,
        "embeddings": 2,
        "microscopy": 3,
        "medical": 4,
        "astrophysics": 5,
        "geophysics": 6,
        "simulation": 7,
        "tabular": 8,
        "audio": 9,
    }
    ordered = sorted(all_stats, key=lambda s: (domain_order.get(s["domain"], 99), s["ndim"], s["name"]))

    names = [f"[{s['domain'].upper()}] {s['name']} ({s['ndim']}D {s['dtype']})" for s in ordered]
    nd_pcts = np.array([s["nodata_pct"] for s in ordered])
    z0_pcts = np.array([s["zero_pct"] for s in ordered])
    valid_nz = np.maximum(0.0, 100.0 - nd_pcts - z0_pcts)

    y = np.arange(len(ordered))
    fig_h = max(8.8, 0.245 * len(ordered) + 1.2)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.0, fig_h), sharey=True)
    fig.subplots_adjust(left=0.31, right=0.985, bottom=0.055, top=0.955, wspace=0.07)

    # Left: stacked composition bar (valid non-zero / exact zero / nodata)
    ax0.barh(y, valid_nz, color="#4c78a8", height=0.72, label="Valid non-zero")
    ax0.barh(y, z0_pcts, left=valid_nz, color="#f58518", height=0.72, label="Valid exact 0")
    ax0.barh(y, nd_pcts, left=valid_nz + z0_pcts, color="#b279a2", height=0.72, label="Nodata / NaN")
    ax0.set_xlim(0, 100)
    ax0.set_ylim(-0.7, len(ordered) - 0.3)
    ax0.set_yticks(y)
    ax0.set_yticklabels(names, fontsize=7.6)
    ax0.invert_yaxis()
    ax0.set_xlabel("Percentage of elements (%)")
    ax0.set_title("Sparsity & nodata composition")
    ax0.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.048), ncol=3)

    # Right: per-axis lag-1 autocorrelation dot plot (min..max span + individual axes)
    ax1.axvline(0.0, color="#666666", linewidth=0.8, linestyle="--")
    for idx, s in enumerate(ordered):
        vals = [r for r in s["rhos"] if r is not None]
        if not vals:
            continue
        if len(vals) > 1:
            ax1.plot([min(vals), max(vals)], [idx, idx], color="#999999", linewidth=1.6, zorder=1)
        ax1.scatter(vals, [idx] * len(vals), color="#1f77b4", s=22, zorder=2)
        cvals = [r for r in (s.get("rhos_complex_abs") or []) if r is not None]
        if cvals:
            ax1.scatter(cvals, [idx] * len(cvals), color="#f58518", marker="D", s=20, zorder=3)
        best_i = int(np.argmax(vals))
        valid_axes = [ax for ax, r in zip(s["axes"], s["rhos"]) if r is not None]
        worst_i = int(np.argmin(vals))
        if cvals:
            c_best_i = int(np.argmax(cvals))
            lbl = f"Re:{valid_axes[best_i]}({vals[best_i]:.2f}), |ρ_C|max:{valid_axes[c_best_i]}({cvals[c_best_i]:.2f})"
        elif len(vals) == 1:
            lbl = f"{valid_axes[0]}={vals[0]:.2f}"
        else:
            lbl = f"max:{valid_axes[best_i]}({vals[best_i]:.2f}), min:{valid_axes[worst_i]}({vals[worst_i]:.2f})"
        ax1.text(1.03, idx, lbl, va="center", ha="left", fontsize=6.9, color="#333333")

    ax1.set_xlim(-0.30, 2.25)
    ax1.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel("Lag-1 autocorrelation (ρ) across axes (orange ◆ = complex |ρ_C|)")
    ax1.set_title("Directional predictability (each dot = one axis)")

    fig.suptitle(
        f"LPCodecD {len(all_stats)}-Dataset Development Corpus — Sparsity & Directional Correlation Overview",
        fontweight="bold",
        y=0.982,
    )
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize LPCodec sample datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("tmp/sample_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/images/samples"))
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset name substrings to render.")
    parser.add_argument("--missing-only", action="store_true", help="Only render per-dataset PNGs that do not exist yet.")
    parser.add_argument("--overview-only", action="store_true", help="Only compute stats and render corpus_overview.png.")
    parser.add_argument("--stats-json", type=Path, default=None, help="Optional path to write computed stats JSON.")
    args = parser.parse_args()

    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    only_filters = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else []

    all_stats: List[Dict[str, Any]] = []
    for meta in manifest["datasets"]:
        name = meta["name"]
        if only_filters and not any(f in name for f in only_filters):
            continue
        arr = np.load(args.data_dir / meta["file"])
        stats = compute_stats(arr, meta)
        stats["standard_error"] = meta.get("standard_error")
        stats["global_volume"] = meta.get("global_volume")
        stats["source_url"] = meta.get("source_url")
        stats["license_or_origin"] = meta.get("license_or_origin")
        all_stats.append(stats)

        out_png = args.out_dir / f"{name}.png"
        if args.overview_only or (args.missing_only and out_png.exists()):
            continue

        ndim = meta["ndim"]
        if stats["is_complex"]:
            plot_complex(arr, meta, stats, out_png)
        elif ndim == 1:
            plot_1d(arr, meta, stats, out_png)
        elif ndim == 2:
            plot_2d(arr, meta, stats, out_png)
        elif ndim == 3:
            plot_3d(arr, meta, stats, out_png)
        elif ndim == 4:
            plot_4d(arr, meta, stats, out_png)
        elif ndim == 5:
            plot_5d(arr, meta, stats, out_png)
        else:
            raise ValueError(f"Unsupported ndim {ndim} for {name}")
        print(f"wrote {out_png} ({out_png.stat().st_size // 1024} KB)")

    if not only_filters:
        overview_png = args.out_dir / "corpus_overview.png"
        plot_overview(all_stats, overview_png)
        print(f"wrote {overview_png} ({overview_png.stat().st_size // 1024} KB)")

    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.stats_json}")


if __name__ == "__main__":
    main()
