#!/usr/bin/env python3
"""In-depth study: LPCodec1 bounded-error (`Tolerance`) vs. user pre-casting to lower bit depths
(`f32 -> f16`, `f32 -> bf16`, `f64 -> f32`) followed by lossless compression.

Evaluates three distinct phenomena across real development and held-out scientific datasets:
  1. Dynamic-range overflow & subnormal underflow hazards of `f32 -> f16` (`max = 65,504`,
     `min_normal = 6.10e-5`, `min_subnormal = 5.96e-8`).
  2. Head-to-head at matched mantissa precision on in-range physical fields:
     `f32 -> f16` + {Zstd-3, Blosc2-ByteShf, PCodec-8, LPCodec1-f16-Lossless}
     vs. keeping `f32` schema with `LPCodec1 Relative(keepbits=10)` (undithered & dithered),
     and similarly `f32 -> bf16` vs. `LPCodec1 Relative(keepbits=7)`.
  3. Rate–distortion (`Ratio` vs. `MaxErr` and `RMSE`) on additive-noise / zero-crossing fields:
     why `LPCodec1 Absolute(max_error)` achieves 2x-5x higher compression at the same `MaxErr`
     or `RMSE` than `f32 -> f16` / `bf16` (which waste exponent bits near 0.0 while suffering
     coarse ULPs at peak amplitude).

Outputs structured results to `docs/experiments/lossy_vs_bitdepth.json`.
"""

from __future__ import annotations

import json
import pathlib
import time

import blosc2
import lpcodec
from lpcodec import Tolerance
import numpy as np
import pcodec
import zstandard as zstd

DEV_DIR = pathlib.Path("tmp/sample_data")
HELDOUT_DIR = pathlib.Path("tmp/heldout_data")
OUT_JSON = pathlib.Path("docs/experiments/lossy_vs_bitdepth.json")


def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even `float32` -> `bfloat16` (returned as `<u2` bit patterns)."""
    u = arr_f32.view(np.uint32)
    is_nan = (u & 0x7F80_0000) == 0x7F80_0000
    nan_mask = is_nan & ((u & 0x007F_FFFF) != 0)
    lsb = (u >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = (u + rounding_bias) >> 16
    out = rounded.astype(np.uint16)
    # Preserve quiet NaN payload if NaN
    out = np.where(nan_mask, np.uint16(0x7FC0) | ((u >> 16).astype(np.uint16) & np.uint16(0x8000)), out)
    return np.ascontiguousarray(out)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def err_metrics(orig: np.ndarray, recon: np.ndarray) -> dict:
    orig64 = orig.astype(np.float64)
    recon64 = recon.astype(np.float64)
    orig_fin = np.isfinite(orig64)
    recon_fin = np.isfinite(recon64)
    n_valid = int(orig_fin.sum())
    if n_valid == 0:
        return {"n_valid": 0}

    overflow_cnt = int((orig_fin & np.isinf(recon64)).sum())
    nonzero_orig = orig_fin & (orig64 != 0.0)
    underflow_zero_cnt = int((nonzero_orig & (recon64 == 0.0)).sum())

    both_fin = orig_fin & recon_fin
    if int(both_fin.sum()) == 0:
        return {
            "n_valid": n_valid,
            "overflow_frac": round(overflow_cnt / n_valid, 6),
            "underflow_zero_frac": round(underflow_zero_cnt / max(1, int(nonzero_orig.sum())), 6),
            "rmse": float("inf"),
            "max_abs_err": float("inf"),
        }

    diff = recon64[both_fin] - orig64[both_fin]
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    mean_bias = float(np.mean(diff))
    nz_both = both_fin & (np.abs(orig64) > 0.0)
    max_rel = float(np.max(np.abs(recon64[nz_both] - orig64[nz_both]) / np.abs(orig64[nz_both]))) if int(nz_both.sum()) > 0 else 0.0
    p99_rel = float(np.percentile(np.abs(recon64[nz_both] - orig64[nz_both]) / np.abs(orig64[nz_both]), 99)) if int(nz_both.sum()) > 0 else 0.0
    return {
        "n_valid": n_valid,
        "overflow_frac": round(overflow_cnt / n_valid, 6),
        "underflow_zero_frac": round(underflow_zero_cnt / max(1, int(nonzero_orig.sum())), 6),
        "rmse": rmse,
        "max_abs_err": max_abs,
        "max_rel_err": round(max_rel, 6),
        "p99_rel_err": round(p99_rel, 6),
        "mean_bias": mean_bias,
    }


def eval_precast_f16(arr: np.ndarray, has_nan: bool) -> dict:
    orig_bytes = int(arr.nbytes)
    with np.errstate(over="ignore", invalid="ignore"):
        arr16 = np.ascontiguousarray(arr.astype(np.float16))
    recon = arr16.astype(arr.dtype)
    m = err_metrics(arr, recon)

    raw16 = arr16.tobytes()
    z3 = len(zstd.ZstdCompressor(level=3).compress(raw16))
    b2 = len(blosc2.compress2(raw16, typesize=2, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD))
    pco = len(pcodec.standalone.simple_compress(np.ascontiguousarray(arr16.ravel()), pcodec.ChunkConfig(compression_level=8)))
    t0 = time.perf_counter()
    lp_enc = lpcodec.encode(arr16, nodata=(np.nan if has_nan else None))
    t1 = time.perf_counter()
    _ = lpcodec.decode(lp_enc)
    t2 = time.perf_counter()

    return {
        **m,
        "raw_cast_ratio": round(orig_bytes / len(raw16), 3),
        "zstd3_ratio": round(orig_bytes / z3, 3),
        "blosc2_shf_ratio": round(orig_bytes / b2, 3),
        "pcodec8_ratio": round(orig_bytes / pco, 3),
        "lpcodec1_f16_ratio": round(orig_bytes / len(lp_enc), 3),
        "lpcodec1_f16_bytes": len(lp_enc),
        "lpcodec1_f16_dec_mbs": round(orig_bytes / 1e6 / (t2 - t1), 1),
        "lpcodec1_f16_enc_mbs": round(orig_bytes / 1e6 / (t1 - t0), 1),
    }


def eval_precast_bf16(arr_f32: np.ndarray, has_nan: bool) -> dict:
    orig_bytes = int(arr_f32.nbytes)
    u16 = f32_to_bf16_u16(arr_f32)
    recon = bf16_u16_to_f32(u16)
    m = err_metrics(arr_f32, recon)

    raw16 = u16.tobytes()
    z3 = len(zstd.ZstdCompressor(level=3).compress(raw16))
    b2 = len(blosc2.compress2(raw16, typesize=2, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD))

    # Encode native BF16 in LPCodec1 via ml_dtypes if available, else via lpcodec BF16 support:
    import ml_dtypes
    arr_bf16 = u16.view(ml_dtypes.bfloat16)
    t0 = time.perf_counter()
    lp_enc = lpcodec.encode(arr_bf16, nodata=(np.nan if has_nan else None))
    t1 = time.perf_counter()
    _ = lpcodec.decode(lp_enc)
    t2 = time.perf_counter()

    return {
        **m,
        "raw_cast_ratio": round(orig_bytes / len(raw16), 3),
        "zstd3_ratio": round(orig_bytes / z3, 3),
        "blosc2_shf_ratio": round(orig_bytes / b2, 3),
        "lpcodec1_bf16_ratio": round(orig_bytes / len(lp_enc), 3),
        "lpcodec1_bf16_bytes": len(lp_enc),
        "lpcodec1_bf16_dec_mbs": round(orig_bytes / 1e6 / (t2 - t1), 1),
        "lpcodec1_bf16_enc_mbs": round(orig_bytes / 1e6 / (t1 - t0), 1),
    }


def eval_lpcodec_tol(arr: np.ndarray, has_nan: bool, tol: Tolerance, dither: str = "none") -> dict:
    orig_bytes = int(arr.nbytes)
    nodata = np.nan if has_nan else None
    t0 = time.perf_counter()
    enc = lpcodec.encode(arr, nodata=nodata, tolerance=tol, dither=dither)
    t1 = time.perf_counter()
    dec = lpcodec.decode(enc)
    t2 = time.perf_counter()
    m = err_metrics(arr, dec)
    return {
        **m,
        "ratio": round(orig_bytes / len(enc), 3),
        "bytes": len(enc),
        "enc_mbs": round(orig_bytes / 1e6 / (t1 - t0), 1),
        "dec_mbs": round(orig_bytes / 1e6 / (t2 - t1), 1),
    }


def load_ds(name: str) -> tuple[np.ndarray, bool]:
    p_h = HELDOUT_DIR / f"{name}.npy"
    p_d = DEV_DIR / f"{name}.npy"
    arr = np.load(p_h if p_h.exists() else p_d)
    has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
    return arr, has_nan


def main() -> None:
    # 1. Dynamic-range & matched-mantissa comparison across 10 diverse float datasets
    datasets_spec = [
        ("era5_mslp_3d", "Pressure ~101.3 kPa (> f16::MAX 65,504)", 1.0),
        ("cloudnet_lidar_beta_2d", "Backscatter 1e-11..1e-3 (< f16 normal 6.1e-5)", None),
        ("ligo_gw150914_strain_1d", "Strain ~1e-21 (f64; 100% 0 in f16)", 3.5e-23),
        ("era5_sst_3d", "Sea-surface temp 271..305 K (in f16 normal range)", 0.01),
        ("cmip6_ocean_thetao_4d", "Ocean temp -2..35 C (crosses 0, smooth PDE)", 0.002),
        ("era5_u10_wind_3d", "10m wind -28..+28 m/s (zero-crossing additive)", 0.02),
        ("cris_fs_lwir_4d", "Hyperspectral LWIR radiance 3..160 (positive)", 0.018),
        ("cris_fs_swir_4d", "Hyperspectral SWIR -0.1..+10 (zero-crossing)", 0.0021),
        ("jwst_smacs0723_nircam_3d", "JWST NIRCam sky+stars (high dynamic range)", 0.0005),
        ("sdo_hmi_bvec_4d", "Solar vector B-field -3500..+3500 G (zero-crossing)", 2.5),
    ]

    comparison_rows = []
    print("=== Part 1 & 2: Pre-Cast f16/bf16 vs. LPCodec1 Relative(10/7) & Calibrated Absolute ===")
    for name, desc, abs_err in datasets_spec:
        arr, has_nan = load_ds(name)
        lossless = eval_lpcodec_tol(arr, has_nan, Tolerance.lossless())
        f16_res = eval_precast_f16(arr, has_nan)
        rel10_res = eval_lpcodec_tol(arr, has_nan, Tolerance.relative_keepbits(10), "none")
        rel10_dith = eval_lpcodec_tol(arr, has_nan, Tolerance.relative_keepbits(10), "auto_with_relative")
        rel7_res = eval_lpcodec_tol(arr, has_nan, Tolerance.relative_keepbits(7), "none")
        bf16_res = eval_precast_bf16(arr, has_nan) if arr.dtype == np.float32 else None
        abs_res = eval_lpcodec_tol(arr, has_nan, Tolerance.absolute(abs_err), "none") if abs_err is not None else None
        abs_dith = eval_lpcodec_tol(arr, has_nan, Tolerance.absolute(abs_err), "auto") if abs_err is not None else None

        f32_cast = None
        if arr.dtype == np.float64:
            arr32 = np.ascontiguousarray(arr.astype(np.float32))
            m32 = err_metrics(arr, arr32.astype(np.float64))
            lp32 = lpcodec.encode(arr32, nodata=(np.nan if has_nan else None))
            b2_32 = blosc2.compress2(arr32.tobytes(), typesize=4, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD)
            f32_cast = {
                **m32,
                "blosc2_shf_ratio": round(arr.nbytes / len(b2_32), 3),
                "lpcodec1_f32_ratio": round(arr.nbytes / len(lp32), 3),
            }

        abs_str = f"{abs_res['ratio']:5.2f}x" if abs_res else "  N/A"
        print(
            f"{name:26s} | f16: ovf={f16_res['overflow_frac']*100:5.1f}% udf={f16_res['underflow_zero_frac']*100:5.1f}% "
            f"B2={f16_res['blosc2_shf_ratio']:5.2f}x LP(f16)={f16_res['lpcodec1_f16_ratio']:5.2f}x | "
            f"LP(Rel10)={rel10_res['ratio']:5.2f}x | "
            f"LP(Abs)={abs_str}"
        )

        comparison_rows.append({
            "name": name,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "nbytes": int(arr.nbytes),
            "description": desc,
            "lpcodec1_lossless": lossless,
            "precast_f16": f16_res,
            "precast_bf16": bf16_res,
            "precast_f32": f32_cast,
            "lpcodec1_rel10": rel10_res,
            "lpcodec1_rel10_dither": rel10_dith,
            "lpcodec1_rel7": rel7_res,
            "abs_max_error_param": abs_err,
            "lpcodec1_abs": abs_res,
            "lpcodec1_abs_dither": abs_dith,
        })

    # 3. Rate-distortion curves (`Ratio` vs `RMSE` and `MaxErr`) on 3 representative fields:
    #    - `era5_u10_wind_3d` (zero-crossing additive wind, [-28, +28] m/s)
    #    - `cris_fs_swir_4d` (zero-crossing additive SWIR radiance)
    #    - `cmip6_ocean_thetao_4d` (smooth ocean temperature [-2, 35] C)
    rd_curves = {}
    rd_configs = [
        ("era5_u10_wind_3d", [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002], [4, 6, 7, 9, 10, 12, 14]),
        ("cris_fs_swir_4d", [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005], [4, 6, 7, 9, 10, 12, 14]),
        ("cmip6_ocean_thetao_4d", [0.05, 0.02, 0.01, 0.005, 0.002, 0.001], [5, 7, 9, 10, 12, 14]),
    ]
    print("\n=== Part 3: Rate-Distortion Curves (Absolute vs Relative vs f16/bf16 Pre-Cast) ===")
    for ds_name, abs_grid, rel_grid in rd_configs:
        arr, has_nan = load_ds(ds_name)
        abs_pts = []
        for me in abs_grid:
            r = eval_lpcodec_tol(arr, has_nan, Tolerance.absolute(me), "none")
            abs_pts.append({"max_error": me, **r})
        rel_pts = []
        for kb in rel_grid:
            r = eval_lpcodec_tol(arr, has_nan, Tolerance.relative_keepbits(kb), "none")
            rel_pts.append({"keepbits": kb, **r})
        f16_pt = eval_precast_f16(arr, has_nan)
        bf16_pt = eval_precast_bf16(arr, has_nan)
        rd_curves[ds_name] = {
            "abs_curve": abs_pts,
            "rel_curve": rel_pts,
            "precast_f16": f16_pt,
            "precast_bf16": bf16_pt,
        }
        print(
            f"  {ds_name}: f16 LP={f16_pt['lpcodec1_f16_ratio']:.2f}x (B2={f16_pt['blosc2_shf_ratio']:.2f}x, "
            f"RMSE={f16_pt['rmse']:.4g}, Max={f16_pt['max_abs_err']:.4g}) | "
            f"Abs sweep ratios={[p['ratio'] for p in abs_pts]}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"comparisons": comparison_rows, "rd_curves": rd_curves}, indent=2) + "\n")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
