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

    # 4. Direct head-to-head: User `f32 -> f16` (undithered, additive RPDF, additive TPDF)
    #    vs. `LPCodec1` dithered lossy modes (`Relative(10) + SeededWithRelative` & `Absolute + Seeded`).
    print("\n=== Part 4: User float16 Rounding (Undithered / +RPDF / +TPDF) vs. LPCodec1 Subtractive Dither ===")
    f16_dither_study = run_f16_dither_study()

    # 5. Zarr `scale_offset` vs. `[FixedScaleOffset + LPCodec1]` vs. CF integer vs. native `LPCodec1`.
    print("\n=== Part 5: Zarr scale_offset vs. FixedScaleOffset vs. CF vs. Native LPCodec1 ===")
    scale_offset_study = run_scale_offset_study()

    # 6. Multi-run (5-trial) throughput mean & standard deviation across all 16 held-out datasets.
    print("\n=== Part 6: Held-Out 5-Trial Throughput Mean & SD ===")
    heldout_stability = run_heldout_stability()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "comparisons": comparison_rows,
                "rd_curves": rd_curves,
                "f16_dither_study": f16_dither_study,
                "scale_offset_study": scale_offset_study,
                "heldout_stability": heldout_stability,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWrote {OUT_JSON}")


def _spatial_err_stats(orig: np.ndarray, recon: np.ndarray) -> dict:
    """Compute RMSE, MaxErr, MaxRelErr, lag-1 error AC1, zero-gradient terracing %, and 64-sample box RMSE."""
    orig64 = orig.astype(np.float64)
    recon64 = recon.astype(np.float64)
    fin = np.isfinite(orig64) & np.isfinite(recon64)
    diff_valid = recon64[fin] - orig64[fin]
    rmse = float(np.sqrt(np.mean(diff_valid * diff_valid)))
    max_abs = float(np.max(np.abs(diff_valid)))
    nz = fin & (np.abs(orig64) > 0.0)
    max_rel = float(np.max(np.abs(recon64[nz] - orig64[nz]) / np.abs(orig64[nz])))

    # Lag-1 autocorrelation & terracing along last axis over valid adjacent pairs
    o_2d = orig64.reshape(-1, orig64.shape[-1])
    r_2d = recon64.reshape(-1, recon64.shape[-1])
    f_2d = fin.reshape(-1, fin.shape[-1])
    pair_ok = f_2d[:, :-1] & f_2d[:, 1:]
    e0 = (r_2d[:, :-1] - o_2d[:, :-1])[pair_ok]
    e1 = (r_2d[:, 1:] - o_2d[:, 1:])[pair_ok]
    e0c = e0 - np.mean(e0)
    e1c = e1 - np.mean(e1)
    denom = float(np.sqrt(np.sum(e0c * e0c) * np.sum(e1c * e1c)))
    ac1 = float(np.sum(e0c * e1c) / denom) if denom > 0 else 0.0

    changing = pair_ok & (o_2d[:, :-1] != o_2d[:, 1:])
    terraced = changing & (r_2d[:, :-1] == r_2d[:, 1:])
    terr_pct = float(100.0 * terraced.sum() / max(1, int(changing.sum())))

    # Non-overlapping 64-sample contiguous valid block-mean error RMSE
    n_blocks = (diff_valid.size // 64)
    blk_means = np.mean(diff_valid[: n_blocks * 64].reshape(n_blocks, 64), axis=1)
    box64_rmse = float(np.sqrt(np.mean(blk_means * blk_means)))

    return {
        "rmse": rmse,
        "max_abs_err": max_abs,
        "max_rel_err": round(max_rel, 6),
        "ac1": round(ac1, 4),
        "terracing_pct": round(terr_pct, 3),
        "box64_rmse": box64_rmse,
        "box64_excess_vs_unbiased": round(box64_rmse / max(1e-30, rmse / 8.0), 3),
    }


def _ulp_f16(x64: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 binary16 ULP spacing `2^(max(floor(log2(|x|)), -14) - 10)` for finite inputs."""
    abs_x = np.maximum(np.abs(x64), 2.0**-24)
    exp2 = np.maximum(np.floor(np.log2(abs_x)).astype(np.int32), -14)
    return np.ldexp(1.0, exp2 - 10)


def _eval_f16_variant(arr_f32: np.ndarray, has_nan: bool, mode: str, rng: np.random.Generator) -> dict:
    orig_bytes = int(arr_f32.nbytes)
    x64 = arr_f32.astype(np.float64)
    fin = np.isfinite(x64)
    ulp = np.zeros_like(x64)
    ulp[fin] = _ulp_f16(x64[fin])
    if mode == "undithered":
        noisy = x64
    elif mode == "add_rpdf":
        u1 = rng.uniform(-0.5, 0.5, size=x64.shape)
        noisy = np.where(fin, x64 + u1 * ulp, x64)
    elif mode == "add_tpdf":
        u1 = rng.uniform(-0.5, 0.5, size=x64.shape)
        u2 = rng.uniform(-0.5, 0.5, size=x64.shape)
        noisy = np.where(fin, x64 + (u1 + u2) * ulp, x64)
    else:
        raise ValueError(mode)
    with np.errstate(over="ignore", invalid="ignore"):
        arr16 = np.ascontiguousarray(noisy.astype(np.float16))
    recon = arr16.astype(np.float32)
    stats = _spatial_err_stats(arr_f32, recon)
    raw16 = arr16.tobytes()
    b2 = len(blosc2.compress2(raw16, typesize=2, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD))
    lp = len(lpcodec.encode(arr16, nodata=(np.nan if has_nan else None)))
    return {
        **stats,
        "blosc2_shf_ratio": round(orig_bytes / b2, 3),
        "lpcodec1_f16_ratio": round(orig_bytes / lp, 3),
    }


def _eval_lpcodec_dither_variant(
    arr_f32: np.ndarray, has_nan: bool, tol: Tolerance, dither: object
) -> dict:
    orig_bytes = int(arr_f32.nbytes)
    enc = lpcodec.encode(arr_f32, nodata=(np.nan if has_nan else None), tolerance=tol, dither=dither)
    dec = lpcodec.decode(enc)
    stats = _spatial_err_stats(arr_f32, dec)
    return {
        **stats,
        "ratio": round(orig_bytes / len(enc), 3),
        "bytes": len(enc),
    }


def run_f16_dither_study() -> dict:
    from lpcodec import Dither

    rng = np.random.default_rng(20261210)
    seed_rel = Dither.seeded_with_relative([0x12345678, 0x9ABCDEF0, 0x13579BDF, 0x2468ACE0])
    seed_abs = Dither.seeded([0x12345678, 0x9ABCDEF0, 0x13579BDF, 0x2468ACE0])

    # Canonicalize ERA5 SST land -NaN (`0xFFC00000`) -> `np.nan` so f16 and LPCodec1 compare on
    # the exact same valid ocean values + 1-bit land mask (`ULP_f16 = 0.25 K` across [271, 305] K).
    sst_raw, _ = load_ds("era5_sst_3d")
    sst = np.where(np.isnan(sst_raw), np.float32(np.nan), sst_raw)

    cmip, _ = load_ds("cmip6_ocean_thetao_4d")
    u10, _ = load_ds("era5_u10_wind_3d")
    hmi, _ = load_ds("sdo_hmi_bvec_4d")

    cases = [
        ("era5_sst_canon_3d", sst, True, 0.125, "ERA5 SST 271..305 K (ULP_f16 = 0.25 K)"),
        ("cmip6_ocean_thetao_4d", cmip, True, 0.015625, "CMIP6 4D ocean temp -2..35 C"),
        ("era5_u10_wind_3d", u10, False, 0.0078125, "ERA5 10m wind -28..+28 m/s"),
        ("sdo_hmi_bvec_4d", hmi, False, 1.0, "SDO/HMI solar vector B -3500..+3500 G"),
    ]
    rows = []
    for name, arr, has_nan, abs_match, label in cases:
        f16_undith = _eval_f16_variant(arr, has_nan, "undithered", rng)
        f16_rpdf = _eval_f16_variant(arr, has_nan, "add_rpdf", rng)
        f16_tpdf = _eval_f16_variant(arr, has_nan, "add_tpdf", rng)
        lp_rel10_undith = _eval_lpcodec_dither_variant(arr, has_nan, Tolerance.relative_keepbits(10), "none")
        lp_rel10_sub = _eval_lpcodec_dither_variant(arr, has_nan, Tolerance.relative_keepbits(10), seed_rel)
        lp_abs_sub = _eval_lpcodec_dither_variant(arr, has_nan, Tolerance.absolute(abs_match), seed_abs)
        print(
            f"  {name:24s} | "
            f"f16 undith: B2={f16_undith['blosc2_shf_ratio']:5.2f}x LP={f16_undith['lpcodec1_f16_ratio']:5.2f}x "
            f"RMSE={f16_undith['rmse']:.4g} Max={f16_undith['max_abs_err']:.4g} AC1={f16_undith['ac1']:+.3f} terr={f16_undith['terracing_pct']:5.1f}% | "
            f"f16+TPDF: B2={f16_tpdf['blosc2_shf_ratio']:5.2f}x LP={f16_tpdf['lpcodec1_f16_ratio']:5.2f}x "
            f"RMSE={f16_tpdf['rmse']:.4g} Max={f16_tpdf['max_abs_err']:.4g} | "
            f"LP Rel10+Sub: {lp_rel10_sub['ratio']:5.2f}x RMSE={lp_rel10_sub['rmse']:.4g} Max={lp_rel10_sub['max_abs_err']:.4g} AC1={lp_rel10_sub['ac1']:+.3f} terr={lp_rel10_sub['terracing_pct']:5.2f}% | "
            f"LP Abs+Sub: {lp_abs_sub['ratio']:5.2f}x"
        )
        rows.append({
            "name": name,
            "label": label,
            "abs_match_param": abs_match,
            "f16_undithered": f16_undith,
            "f16_add_rpdf": f16_rpdf,
            "f16_add_tpdf": f16_tpdf,
            "lpcodec1_rel10_undithered": lp_rel10_undith,
            "lpcodec1_rel10_subtractive_dither": lp_rel10_sub,
            "lpcodec1_abs_subtractive_dither": lp_abs_sub,
        })

    # Tolerance ladder on canonicalized ERA5 SST (`±0.25 K` down to `±0.01 K`)
    ladder = []
    tmean_orig = np.mean(sst, axis=0)
    v2 = np.isfinite(tmean_orig)
    pair = np.isfinite(sst[:, :, :-1]) & np.isfinite(sst[:, :, 1:]) & (sst[:, :, :-1] != sst[:, :, 1:])
    for tol_k in [0.25, 0.125, 0.05, 0.02, 0.01]:
        e_u = lpcodec.encode(sst, nodata=np.nan, tolerance=Tolerance.absolute(tol_k), dither="none")
        d_u = lpcodec.decode(e_u)
        e_d = lpcodec.encode(sst, nodata=np.nan, tolerance=Tolerance.absolute(tol_k), dither=seed_abs)
        d_d = lpcodec.decode(e_d)
        tmean_u = np.mean(d_u, axis=0)
        tmean_d = np.mean(d_d, axis=0)
        rmse32_u = float(np.sqrt(np.mean((tmean_u[v2] - tmean_orig[v2]) ** 2)))
        rmse32_d = float(np.sqrt(np.mean((tmean_d[v2] - tmean_orig[v2]) ** 2)))
        terr_u = 100.0 * float(((d_u[:, :, :-1] == d_u[:, :, 1:]) & pair).sum() / pair.sum())
        terr_d = 100.0 * float(((d_d[:, :, :-1] == d_d[:, :, 1:]) & pair).sum() / pair.sum())
        ladder.append({
            "max_error_k": tol_k,
            "undithered_ratio": round(sst.nbytes / len(e_u), 2),
            "subtractive_dither_ratio": round(sst.nbytes / len(e_d), 2),
            "undithered_terracing_pct": round(terr_u, 2),
            "subtractive_dither_terracing_pct": round(terr_d, 4),
            "undithered_rmse32_k": round(rmse32_u, 5),
            "subtractive_dither_rmse32_k": round(rmse32_d, 5),
        })
    return {"datasets": rows, "sst_tolerance_ladder": ladder}


def run_scale_offset_study() -> dict:
    """Empirical comparison of Zarr `scale_offset` vs `FixedScaleOffset` vs native `LPCodec1`."""
    ssh, _ = load_ds("noaa_ssh_sla_3d")  # float64 decimal 1e-4 m with NaNs
    fin = np.isfinite(ssh)
    orig_bytes = int(ssh.nbytes)

    # 1. Native LPCodec1 lossless (`DecimalScale`, 100% bit-exact)
    enc_native = lpcodec.encode(ssh, nodata=np.nan)
    dec_native = lpcodec.decode(enc_native)
    assert np.array_equal(dec_native.view(np.uint64), ssh.view(np.uint64))

    # 2. Zarr `scale_offset` alone (`scale = 10000.0`, stays float64 without integer cast!)
    scaled_f64 = np.where(fin, (ssh - 0.0) * 10000.0, np.nan)
    enc_so_float = lpcodec.encode(scaled_f64, nodata=np.nan)
    dec_so_float = lpcodec.decode(enc_so_float) / 10000.0
    ulp_diffs_so = int(np.sum(dec_so_float[fin] != ssh[fin]))

    # 3. `[scale_offset(scale=10000) + cast_value(int16, NaN->-32768)]` + LPCodec1 lossless
    packed_i16 = np.where(fin, np.round(ssh * 10000.0), -32768.0).astype(np.int16)
    enc_cast_i16 = lpcodec.encode(packed_i16, nodata=np.int16(-32768))
    dec_cast_f64 = np.where(packed_i16 == -32768, np.nan, packed_i16.astype(np.float64) / 10000.0)
    ulp_diffs_cast = int(np.sum(dec_cast_f64[fin] != ssh[fin]))

    res = {
        "dataset": "noaa_ssh_sla_3d",
        "orig_bytes": orig_bytes,
        "n_valid": int(fin.sum()),
        "native_lpcodec1_decimal_scale": {
            "bytes": len(enc_native),
            "ratio": round(orig_bytes / len(enc_native), 3),
            "bit_exact": True,
            "ulp_diffs": 0,
        },
        "zarr_scale_offset_without_cast": {
            "bytes": len(enc_so_float),
            "ratio": round(orig_bytes / len(enc_so_float), 3),
            "bit_exact": ulp_diffs_so == 0,
            "ulp_diffs": ulp_diffs_so,
            "ulp_diff_frac": round(ulp_diffs_so / int(fin.sum()), 4),
        },
        "zarr_scale_offset_plus_cast_i16_lpcodec1": {
            "bytes": len(enc_cast_i16),
            "ratio": round(orig_bytes / len(enc_cast_i16), 3),
            "bit_exact": ulp_diffs_cast == 0,
            "ulp_diffs": ulp_diffs_cast,
            "max_abs_err": float(np.max(np.abs(dec_cast_f64[fin] - ssh[fin]))),
        },
    }
    print(f"  noaa_ssh_sla_3d: native={res['native_lpcodec1_decimal_scale']['ratio']:.2f}x (bit-exact) | "
          f"scale_offset-only={res['zarr_scale_offset_without_cast']['ratio']:.2f}x ({ulp_diffs_so} ULP diffs) | "
          f"scale_offset+cast(i16)+LP={res['zarr_scale_offset_plus_cast_i16_lpcodec1']['ratio']:.2f}x ({ulp_diffs_cast} ULP diffs)")
    return res


def run_heldout_stability() -> dict:
    """5-trial aggregate throughput mean & sample SD across the 16 primary held-out datasets."""
    heldout_meta = json.loads(pathlib.Path("docs/experiments/heldout_results.json").read_text())
    primary = [d for d in heldout_meta["datasets"] if d.get("is_primary", True)]
    arrays = []
    total_bytes = 0
    for d in primary:
        arr = np.load(HELDOUT_DIR / f"{d['name']}.npy")
        has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
        nodata = np.nan if has_nan else d.get("nodata")
        enc_1t = lpcodec.encode(arr, nodata=nodata, num_threads=1)
        arrays.append((arr, nodata, enc_1t))
        total_bytes += int(arr.nbytes)

    dec_1t_runs, dec_mt_runs, enc_1t_runs, enc_mt_runs = [], [], [], []
    for trial in range(5):
        t0 = time.perf_counter()
        for _, _, enc in arrays:
            _ = lpcodec.decode(enc, num_threads=1)
        dec_1t_runs.append((total_bytes / 1e6) / (time.perf_counter() - t0))

        t0 = time.perf_counter()
        for _, _, enc in arrays:
            _ = lpcodec.decode(enc, num_threads=0)
        dec_mt_runs.append((total_bytes / 1e6) / (time.perf_counter() - t0))

        t0 = time.perf_counter()
        for arr, nodata, _ in arrays:
            _ = lpcodec.encode(arr, nodata=nodata, num_threads=1)
        enc_1t_runs.append((total_bytes / 1e6) / (time.perf_counter() - t0))

        t0 = time.perf_counter()
        for arr, nodata, _ in arrays:
            _ = lpcodec.encode(arr, nodata=nodata, num_threads=0)
        enc_mt_runs.append((total_bytes / 1e6) / (time.perf_counter() - t0))

    def _stat(vals: list[float]) -> dict:
        a = np.array(vals, dtype=np.float64)
        mean = float(np.mean(a))
        sd = float(np.std(a, ddof=1))
        return {
            "trials_mbs": [round(float(v), 1) for v in vals],
            "mean_mbs": round(mean, 1),
            "sd_mbs": round(sd, 2),
            "cv_pct": round(100.0 * sd / mean, 2),
        }

    res = {
        "n_trials": 5,
        "total_bytes": total_bytes,
        "lpcodec1_default_enc_1t": _stat(enc_1t_runs),
        "lpcodec1_default_dec_1t": _stat(dec_1t_runs),
        "lpcodec1_default_enc_mt": _stat(enc_mt_runs),
        "lpcodec1_default_dec_mt": _stat(dec_mt_runs),
    }
    print(
        f"  5-trial 16-dataset stability: "
        f"1T enc={res['lpcodec1_default_enc_1t']['mean_mbs']}±{res['lpcodec1_default_enc_1t']['sd_mbs']} MB/s, "
        f"1T dec={res['lpcodec1_default_dec_1t']['mean_mbs']}±{res['lpcodec1_default_dec_1t']['sd_mbs']} MB/s | "
        f"MT enc={res['lpcodec1_default_enc_mt']['mean_mbs']}±{res['lpcodec1_default_enc_mt']['sd_mbs']} MB/s, "
        f"MT dec={res['lpcodec1_default_dec_mt']['mean_mbs']}±{res['lpcodec1_default_dec_mt']['sd_mbs']} MB/s"
    )
    return res


if __name__ == "__main__":
    main()
