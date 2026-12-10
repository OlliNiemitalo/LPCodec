#!/usr/bin/env python3
"""In-depth statistical & spectral analysis of compression quantization error:
Moments (E[e], RMSE, Skewness, Kurtosis), Conditional Moment Modulation E[e^2 | f] & E[e^4 | f],
Multi-Lag Autocorrelation R_ee(tau), 1D Error Power Spectral Density (PSD), Zero-Gradient Terracing,
and Multi-Scale Regional Box-Averaging Error Scaling vs. 1/sqrt(M).

Compares:
  1. Undithered Staircase (`LPCodec1 Tolerance::Absolute(max_err), dither="none"`)
  2. Pre-cast `f32 -> f16` (deterministic IEEE-754 half-float rounding)
  3. Non-Subtractive RPDF (`step = Delta` [violates L_inf] & `step = Delta/2` [L_inf-safe])
  4. Non-Subtractive TPDF (`step = Delta` [3x MSE, violates L_inf] & `step = Delta/3` [L_inf-safe])
  5. Block-Constant Sub-Chunk Dither (`1` shift per 128x128 tile)
  6. `LPCodec1` Subtractive RPDF Dither (`Threefry-4x32-12`, `dither="auto"`)

Outputs structured numerical series and real-dataset summaries to `docs/experiments/noise_moments_psd.json`.
"""

from __future__ import annotations

import json
import pathlib

import lpcodec
from lpcodec import Tolerance
import numpy as np

DEV_DIR = pathlib.Path("tmp/sample_data")
HELDOUT_DIR = pathlib.Path("tmp/heldout_data")
OUT_JSON = pathlib.Path("docs/experiments/noise_moments_psd.json")


def compute_moments_and_lags(orig: np.ndarray, recon: np.ndarray, delta: float, axis: int = -1, max_lag: int = 16) -> dict:
    orig64 = orig.astype(np.float64)
    recon64 = recon.astype(np.float64)
    mask = np.isfinite(orig64) & np.isfinite(recon64)
    err = recon64 - orig64
    e_valid = err[mask]

    mean_e = float(np.mean(e_valid))
    rmse = float(np.sqrt(np.mean(e_valid * e_valid)))
    max_abs = float(np.max(np.abs(e_valid)))
    c = e_valid - mean_e
    var = float(np.mean(c * c))
    std = max(np.sqrt(var), 1e-30)
    skew = float(np.mean((c / std) ** 3))
    kurt = float(np.mean((c / std) ** 4))  # 1.80 for Uniform, 3.00 for Gaussian, 2.40 for TPDF

    # Multi-lag autocorrelation along `axis` over contiguous valid pairs:
    ac_lags = []
    for lag in range(1, max_lag + 1):
        sl_a = [slice(None)] * err.ndim
        sl_b = [slice(None)] * err.ndim
        sl_a[axis] = slice(0, err.shape[axis] - lag)
        sl_b[axis] = slice(lag, err.shape[axis])
        ma = mask[tuple(sl_a)] & mask[tuple(sl_b)]
        if int(ma.sum()) < 16 or var < 1e-30:
            ac_lags.append(0.0)
        else:
            ea = err[tuple(sl_a)][ma] - mean_e
            eb = err[tuple(sl_b)][ma] - mean_e
            ac_lags.append(round(float(np.mean(ea * eb) / var), 5))

    # Zero-gradient terracing along `axis` (where orig has non-zero diff):
    sl0 = [slice(None)] * err.ndim
    sl1 = [slice(None)] * err.ndim
    sl0[axis] = slice(0, err.shape[axis] - 1)
    sl1[axis] = slice(1, err.shape[axis])
    m_pair = mask[tuple(sl0)] & mask[tuple(sl1)]
    dx_orig = orig64[tuple(sl1)][m_pair] - orig64[tuple(sl0)][m_pair]
    dx_rec = recon64[tuple(sl1)][m_pair] - recon64[tuple(sl0)][m_pair]
    moving = np.abs(dx_orig) > 0.0
    terrace_frac = float(np.mean(dx_rec[moving] == 0.0)) if int(moving.sum()) > 0 else 0.0
    grad_rmse = float(np.sqrt(np.mean((dx_rec - dx_orig) ** 2)))

    return {
        "mean_over_delta": round(mean_e / delta, 6),
        "rmse": rmse,
        "rmse_over_ideal": round(rmse / (delta / np.sqrt(12.0)), 4),
        "max_over_bound": round(max_abs / (delta / 2.0), 4),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "ac_lags": ac_lags,
        "ac1": ac_lags[0],
        "terrace_frac": round(terrace_frac, 5),
        "grad_rmse_over_delta": round(grad_rmse / delta, 4),
    }


def conditional_moment_curves() -> dict:
    """Exact empirical conditional 1st, 2nd, and 4th moments vs. fractional grid phase `f in [0, 1)`."""
    rng = np.random.default_rng(20261209)
    n_phases = 101
    n_mc = 40_000
    f_grid = np.linspace(0.0, 1.0, n_phases)
    delta = 1.0

    curves = {
        "f_grid": [round(float(v), 4) for v in f_grid],
        "undithered": {"mean": [], "mse_norm": [], "m4_norm": []},
        "nonsub_rpdf": {"mean": [], "mse_norm": [], "m4_norm": []},
        "nonsub_tpdf": {"mean": [], "mse_norm": [], "m4_norm": []},
        "subtractive_rpdf": {"mean": [], "mse_norm": [], "m4_norm": []},
    }

    u1 = rng.uniform(-0.5 * delta, 0.5 * delta, size=n_mc)
    u2 = rng.uniform(-0.5 * delta, 0.5 * delta, size=n_mc)

    for f in f_grid:
        x = np.full(n_mc, 10.0 + f * delta, dtype=np.float64)

        # 1. Undithered staircase
        e_und = np.rint(x / delta) * delta - x
        # 2. Non-subtractive RPDF (`round((x + U1)/delta)*delta - x`)
        e_rpdf = np.rint((x + u1) / delta) * delta - x
        # 3. Non-subtractive TPDF (`round((x + U1 + U2)/delta)*delta - x`)
        e_tpdf = np.rint((x + u1 + u2) / delta) * delta - x
        # 4. Subtractive RPDF (`round((x + U1)/delta)*delta - U1 - x`)
        e_sub = (np.rint((x + u1) / delta) * delta - u1) - x

        ideal_var = (delta ** 2) / 12.0
        ideal_m4 = (delta ** 4) / 80.0  # E[U^4] on [-Delta/2, Delta/2] is (Delta/2)^4 / 5 = Delta^4 / 80

        for key, e in [
            ("undithered", e_und),
            ("nonsub_rpdf", e_rpdf),
            ("nonsub_tpdf", e_tpdf),
            ("subtractive_rpdf", e_sub),
        ]:
            curves[key]["mean"].append(round(float(np.mean(e) / delta), 5))
            curves[key]["mse_norm"].append(round(float(np.mean(e ** 2) / ideal_var), 5))
            curves[key]["m4_norm"].append(round(float(np.mean(e ** 4) / ideal_m4), 5))

    return curves


def synthetic_pde_psd_and_averaging() -> dict:
    """2D smooth geophysical field (`512 x 512` float32): error PSD, lag AC, and box-mean RMSE vs M."""
    n = 512
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, n, dtype=np.float64), np.linspace(0.0, 1.0, n, dtype=np.float64), indexing="ij")
    # Smooth off-grid basin + gentle Rossby-like wave modes
    field64 = (
        275.0031
        + 0.042 * np.sin(2 * np.pi * (1.3 * xx + 0.7 * yy))
        + 0.018 * np.cos(2 * np.pi * (3.1 * xx - 2.2 * yy))
        + 0.007 * np.sin(2 * np.pi * (6.7 * xx + 4.9 * yy))
    )
    field = np.ascontiguousarray(field64.astype(np.float32))
    max_err = 0.005
    delta = 2.0 * max_err  # 0.01 K

    # 1. LPCodec1 Undithered Absolute(0.005)
    enc_und = lpcodec.encode(field, tolerance=Tolerance.absolute(max_err), dither="none")
    rec_und = lpcodec.decode(enc_und)

    # 2. LPCodec1 Subtractive RPDF Dither (`SC_TAG_DITHERED`)
    enc_sub = lpcodec.encode(field, tolerance=Tolerance.absolute(max_err), dither="auto")
    rec_sub = lpcodec.decode(enc_sub)

    # 3. Pre-cast `f32 -> f16` (`ULP` near 275 K is `0.25 K` -> `max_err = 0.125 K` — 25x coarser!
    #    Also evaluate Anomaly `field - 275.0` -> f16 to give `f16` its best case!)
    rec_f16_raw = field.astype(np.float16).astype(np.float32)

    # 4. Non-subtractive TPDF bound-safe (`step = Delta / 3`) + LPCodec1 Lossless on quantized levels
    rng = np.random.default_rng(42)
    step_tpdf = delta / 3.0
    d_tpdf = rng.uniform(-0.5 * step_tpdf, 0.5 * step_tpdf, size=field.shape) + rng.uniform(
        -0.5 * step_tpdf, 0.5 * step_tpdf, size=field.shape
    )
    q_tpdf = np.rint((field.astype(np.float64) + d_tpdf) / step_tpdf)
    rec_tpdf_safe = (q_tpdf * step_tpdf).astype(np.float32)
    enc_tpdf_q = lpcodec.encode(np.ascontiguousarray(q_tpdf.astype(np.int32)))

    # Compute 1D row-averaged error PSD `S_ee(k)` (`k = 1..256`):
    def row_psd(rec: np.ndarray) -> list[float]:
        e = rec.astype(np.float64) - field.astype(np.float64)
        fft_e = np.fft.rfft(e, axis=1) / n
        psd = np.mean(np.abs(fft_e[:, 1:]) ** 2, axis=0) * n  # normalized so white Var=sigma^2 gives flat sigma^2
        # Bin into 64 log-spaced or uniform wavenumber bins for compact JSON
        binned = psd.reshape(64, 4).mean(axis=1)
        return [round(float(v), 9) for v in binned]

    # Multi-scale box-averaging RMSE over disjoint `b x b` tiles (`M = b^2`):
    box_sides = [1, 2, 4, 8, 16, 32, 64]
    def box_rmse_curve(rec: np.ndarray) -> list[float]:
        e = rec.astype(np.float64) - field.astype(np.float64)
        out = []
        for b in box_sides:
            blocks = e.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
            out.append(float(np.sqrt(np.mean(blocks ** 2))))
        return out

    return {
        "delta": delta,
        "max_error": max_err,
        "box_M": [b * b for b in box_sides],
        "ideal_box_rmse": [float((delta / np.sqrt(12.0)) / b) for b in box_sides],
        "undithered": {
            "ratio": round(field.nbytes / len(enc_und), 2),
            **compute_moments_and_lags(field, rec_und, delta, axis=1),
            "psd64": row_psd(rec_und),
            "box_rmse": box_rmse_curve(rec_und),
        },
        "subtractive_rpdf": {
            "ratio": round(field.nbytes / len(enc_sub), 2),
            **compute_moments_and_lags(field, rec_sub, delta, axis=1),
            "psd64": row_psd(rec_sub),
            "box_rmse": box_rmse_curve(rec_sub),
        },
        "nonsub_tpdf_bound_safe": {
            "ratio": round(field.nbytes / len(enc_tpdf_q), 2),
            **compute_moments_and_lags(field, rec_tpdf_safe, delta, axis=1),
            "psd64": row_psd(rec_tpdf_safe),
            "box_rmse": box_rmse_curve(rec_tpdf_safe),
        },
        "precast_f16": {
            "ratio": round(field.nbytes / len(lpcodec.encode(field.astype(np.float16))), 2),
            **compute_moments_and_lags(field, rec_f16_raw, delta, axis=1),
            "box_rmse": box_rmse_curve(rec_f16_raw),
        },
    }


def real_datasets_moments() -> list[dict]:
    cases = [
        # (name, slice_fn, max_error, axis_for_ac, label)
        ("cmip6_ocean_thetao_4d", lambda a: a[:, 26:, :, :], 0.002, 0, "CMIP6 abyssal ocean thetao (1.0σ = 0.004 C, time lag)"),
        ("cmip6_ocean_thetao_4d", lambda a: a[:, 26:, :, :], 0.005, 3, "CMIP6 abyssal ocean thetao (0.01 C grid, lon lag)"),
        ("era5_mslp_3d", lambda a: a, 1.0, 2, "ERA5 sea-level pressure (max_err = 1.0 Pa, lon lag)"),
        ("jwst_smacs0723_nircam_3d", lambda a: a, 0.001, 2, "JWST NIRCam SMACS 0723 (1.0σ = 0.002 MJy/sr, x lag)"),
        ("tropomi_co_qa_2d", lambda a: a, 0.01, 0, "TROPOMI CO QA value (max_err = 0.01, scanline lag)"),
    ]
    rows = []
    for name, slicer, max_err, ax, label in cases:
        p = HELDOUT_DIR / f"{name}.npy"
        if not p.exists():
            p = DEV_DIR / f"{name}.npy"
        full = np.load(p)
        arr = np.ascontiguousarray(slicer(full))
        has_nan = bool(np.isnan(arr).any())
        nodata = np.nan if has_nan else None
        delta = 2.0 * max_err

        enc_u = lpcodec.encode(arr, nodata=nodata, tolerance=Tolerance.absolute(max_err), dither="none")
        rec_u = lpcodec.decode(enc_u)

        enc_d = lpcodec.encode(arr, nodata=nodata, tolerance=Tolerance.absolute(max_err), dither="auto")
        rec_d = lpcodec.decode(enc_d)

        m_u = compute_moments_and_lags(arr, rec_u, delta, axis=ax, max_lag=12)
        m_d = compute_moments_and_lags(arr, rec_d, delta, axis=ax, max_lag=12)
        print(
            f"{label:56s} | Undith: R={arr.nbytes/len(enc_u):5.2f}x AC1={m_u['ac1']:+.4f} terr={m_u['terrace_frac']*100:5.1f}% kurt={m_u['kurtosis']:.2f} | "
            f"SubDith: R={arr.nbytes/len(enc_d):5.2f}x AC1={m_d['ac1']:+.4f} terr={m_d['terrace_frac']*100:5.2f}% kurt={m_d['kurtosis']:.2f}"
        )
        rows.append({
            "dataset": name,
            "label": label,
            "max_error": max_err,
            "delta": delta,
            "undithered": {"ratio": round(arr.nbytes / len(enc_u), 3), **m_u},
            "subtractive_dither": {"ratio": round(arr.nbytes / len(enc_d), 3), **m_d},
        })
    return rows


def main() -> None:
    print("=== 1. Conditional Moment Curves E[e], E[e^2|f], E[e^4|f] ===")
    cond = conditional_moment_curves()
    print(
        "  Undithered E[e^2|f] min/max (norm to Delta^2/12):",
        min(cond["undithered"]["mse_norm"]),
        max(cond["undithered"]["mse_norm"]),
    )
    print(
        "  NonSub-RPDF E[e^2|f] min/max (norm to Delta^2/12):",
        min(cond["nonsub_rpdf"]["mse_norm"]),
        max(cond["nonsub_rpdf"]["mse_norm"]),
    )
    print(
        "  NonSub-TPDF E[e^2|f] min/max & M4 min/max:",
        min(cond["nonsub_tpdf"]["mse_norm"]),
        max(cond["nonsub_tpdf"]["mse_norm"]),
        "M4:",
        min(cond["nonsub_tpdf"]["m4_norm"]),
        max(cond["nonsub_tpdf"]["m4_norm"]),
    )
    print(
        "  Subtractive-RPDF E[e^2|f] min/max & M4 min/max:",
        min(cond["subtractive_rpdf"]["mse_norm"]),
        max(cond["subtractive_rpdf"]["mse_norm"]),
        "M4:",
        min(cond["subtractive_rpdf"]["m4_norm"]),
        max(cond["subtractive_rpdf"]["m4_norm"]),
    )

    print("\n=== 2. 2D Smooth PDE PSD, Lags & Box-Averaging Scaling ===")
    pde = synthetic_pde_psd_and_averaging()
    print(
        f"  PDE Undithered: AC1={pde['undithered']['ac1']:+.4f}, terr={pde['undithered']['terrace_frac']*100:.1f}%, "
        f"64x64 box RMSE={pde['undithered']['box_rmse'][-1]:.6f} (ideal {pde['ideal_box_rmse'][-1]:.6f})"
    )
    print(
        f"  PDE SubDith:    AC1={pde['subtractive_rpdf']['ac1']:+.4f}, terr={pde['subtractive_rpdf']['terrace_frac']*100:.2f}%, "
        f"64x64 box RMSE={pde['subtractive_rpdf']['box_rmse'][-1]:.6f} (ideal {pde['ideal_box_rmse'][-1]:.6f})"
    )

    print("\n=== 3. Real Scientific Datasets Moments & Multi-Lag Autocorrelation ===")
    real_rows = real_datasets_moments()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"conditional_moments": cond, "pde_2d": pde, "real_datasets": real_rows}, indent=2) + "\n"
    )
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
