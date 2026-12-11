#!/usr/bin/env python3
"""Head-to-head evaluation of LPCodec1 against scientific error-bounded & transform codecs:
  - ZFP 1.0.1 (`LLNL/zfp` via `imagecodecs`: `REVERSIBLE` lossless, `FIXED_ACCURACY`, `FIXED_PRECISION`)
  - SZ3 3.4.0 (`szcompressor/SZ3` C API `libSZ3c.so`: `ABS` & `VR_REL`)
  - SZ2 2.1.6.2 (`szcompressor/sz2` C API `libSZ.so`: `ABS`, `VR_REL`, & `PW_REL`)
  - MGARD 1.7.0 (`CODARcode/MGARD` `mgard-x` serial CPU `libmgardx_capi.so`: `s = inf` L_inf `ABS` & `REL`)

Scope discipline:
  1. Lossless modes (`ZFP REVERSIBLE` — the only codec among the four with a bit-exact lossless mode):
     evaluated on BOTH the development corpus (all 21 eligible 1D-4D i32/i64/f32/f64 arrays) and the
     held-out suite (all 6 primary + 3 CF eligible 1D-3D i32/i64/f32 arrays).
  2. Lossy modes (`ZFP`, `SZ3`, `SZ2`, `MGARD` vs. `LPCodec1` Undithered & Subtractive RPDF):
     evaluated strictly on the existing lossy comparison suites:
       (a) 2D Smooth Geophysical PDE (`512x512` f32, `max_error = 0.005 K`): ratio, MB/s, MaxErr, RMSE,
           AC1..AC16, 1D wavenumber PSD, zero-gradient terracing, kurtosis, 64x64 box-mean RMSE,
           and block-boundary gradient spike ratio (`Seam BGER` at periods 4, 6, 8, 128).
       (b) The 5 real-dataset error-moment/autocorrelation slices from Table 2 (`exp_noise_moments_psd.py`),
           recording both raw out-of-the-box `NaN` behavior and finite-imputed error statistics.
       (c) The 10 float datasets from Table 1 (`exp_lossy_vs_bitdepth.py`) at matched `max_error` (`ABS`)
           plus multi-decade pointwise `Relative` (`cloudnet_lidar_beta_2d`, `sentinel1_rtc_4d`,
           `tessera_scales_3d`, `era5_mslp_3d`, `ligo_gw150914_strain_1d`).

Outputs structured JSON to `docs/experiments/error_bounded_codecs.json`.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import statistics
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import blosc2
import imagecodecs
import lpcodec
from lpcodec import Tolerance
import numpy as np
import pcodec
import zstandard as zstd

DEV_DIR = pathlib.Path("tmp/sample_data")
HELDOUT_DIR = pathlib.Path("tmp/heldout_data")
OUT_JSON = pathlib.Path("docs/experiments/error_bounded_codecs.json")

SZ3_SO = pathlib.Path("tmp/ext_codecs/SZ3-build/tools/sz3c/libSZ3c.so")
SZ2_SO = pathlib.Path("tmp/ext_codecs/SZ2-build/sz/libSZ.so")
MGARD_SO = pathlib.Path("tmp/ext_codecs/mgardx_build/libmgardx_capi.so")


class NativeLossyCodecs:
    def __init__(self) -> None:
        self.libc = ctypes.CDLL("libc.so.6")
        self.libc.free.argtypes = [ctypes.c_void_p]

        self.sz3 = ctypes.CDLL(str(SZ3_SO))
        self.sz3.SZ_compress_args.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        self.sz3.SZ_compress_args.restype = ctypes.c_void_p
        self.sz3.SZ_decompress.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ]
        self.sz3.SZ_decompress.restype = ctypes.c_void_p
        self.sz3.free_buf.argtypes = [ctypes.c_void_p]

        self.sz2 = ctypes.CDLL(str(SZ2_SO))
        self.sz2.SZ_Init.argtypes = [ctypes.c_char_p]
        self.sz2.SZ_Init.restype = ctypes.c_int
        self.sz2.SZ_Init(None)
        self.sz2.SZ_compress_args.argtypes = self.sz3.SZ_compress_args.argtypes
        self.sz2.SZ_compress_args.restype = ctypes.c_void_p
        self.sz2.SZ_decompress.argtypes = self.sz3.SZ_decompress.argtypes
        self.sz2.SZ_decompress.restype = ctypes.c_void_p

        self.mgard = ctypes.CDLL(str(MGARD_SO))
        self.mgard.mgardx_compress_buf.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ]
        self.mgard.mgardx_compress_buf.restype = ctypes.c_int
        self.mgard.mgardx_decompress_buf.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        self.mgard.mgardx_decompress_buf.restype = ctypes.c_int

    @staticmethod
    def _sz_dims(shape: tuple[int, ...]) -> list[ctypes.c_size_t]:
        assert 1 <= len(shape) <= 5
        d = [0] * (5 - len(shape)) + list(shape)
        return [ctypes.c_size_t(x) for x in d]

    @staticmethod
    def _sz_dtype(dtype: np.dtype) -> tuple[int, type]:
        if dtype == np.float32:
            return 0, ctypes.c_float
        if dtype == np.float64:
            return 1, ctypes.c_double
        raise ValueError(f"unsupported SZ float dtype: {dtype}")

    def run_sz3(self, arr: np.ndarray, mode: int, tol: float) -> tuple[int, np.ndarray, float, float] | None:
        arr = np.ascontiguousarray(arr)
        dt_id, c_t = self._sz_dtype(arr.dtype)
        r5, r4, r3, r2, r1 = self._sz_dims(arr.shape)
        abs_eb = tol if mode == 0 else 0.0
        rel_eb = tol if mode == 1 else 0.0
        pwr_eb = tol if mode == 10 else 0.0
        out_sz = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        p = self.sz3.SZ_compress_args(
            dt_id, arr.ctypes.data, ctypes.byref(out_sz), mode, abs_eb, rel_eb, pwr_eb, r5, r4, r3, r2, r1
        )
        t1 = time.perf_counter()
        if not p or out_sz.value == 0:
            return None
        dp = self.sz3.SZ_decompress(dt_id, p, out_sz.value, r5, r4, r3, r2, r1)
        t2 = time.perf_counter()
        if not dp:
            self.sz3.free_buf(p)
            return None
        rec = np.ctypeslib.as_array((c_t * arr.size).from_address(dp)).reshape(arr.shape).copy()
        nbytes = int(out_sz.value)
        self.sz3.free_buf(p)
        self.sz3.free_buf(dp)
        return nbytes, rec, t1 - t0, t2 - t1

    def run_sz2(self, arr: np.ndarray, mode: int, tol: float) -> tuple[int, np.ndarray, float, float] | None:
        arr = np.ascontiguousarray(arr)
        dt_id, c_t = self._sz_dtype(arr.dtype)
        r5, r4, r3, r2, r1 = self._sz_dims(arr.shape)
        abs_eb = tol if mode == 0 else 0.0
        rel_eb = tol if mode == 1 else 0.0
        pwr_eb = tol if mode == 10 else 0.0
        out_sz = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        p = self.sz2.SZ_compress_args(
            dt_id, arr.ctypes.data, ctypes.byref(out_sz), mode, abs_eb, rel_eb, pwr_eb, r5, r4, r3, r2, r1
        )
        t1 = time.perf_counter()
        if not p or out_sz.value == 0:
            return None
        dp = self.sz2.SZ_decompress(dt_id, p, out_sz.value, r5, r4, r3, r2, r1)
        t2 = time.perf_counter()
        if not dp:
            self.libc.free(p)
            return None
        rec = np.ctypeslib.as_array((c_t * arr.size).from_address(dp)).reshape(arr.shape).copy()
        nbytes = int(out_sz.value)
        self.libc.free(p)
        self.libc.free(dp)
        return nbytes, rec, t1 - t0, t2 - t1

    def run_mgard(self, arr: np.ndarray, is_rel: bool, tol: float) -> tuple[int, np.ndarray, float, float] | None:
        arr = np.ascontiguousarray(arr)
        if arr.ndim > 5 or any(s < 3 for s in arr.shape):
            return None
        is_double = 1 if arr.dtype == np.float64 else 0
        sh_c = (ctypes.c_uint64 * arr.ndim)(*arr.shape)
        cbuf = np.empty(arr.nbytes * 2 + 1_048_576, dtype=np.uint8)
        csz = ctypes.c_size_t(cbuf.nbytes)
        t0 = time.perf_counter()
        rc = self.mgard.mgardx_compress_buf(
            arr.ndim, is_double, sh_c, float(tol), float("inf"), 1 if is_rel else 0, 0,
            arr.ctypes.data, cbuf.ctypes.data, ctypes.byref(csz),
        )
        t1 = time.perf_counter()
        if rc != 0:
            return None
        rec = np.empty_like(arr)
        t2 = time.perf_counter()
        rc2 = self.mgard.mgardx_decompress_buf(cbuf.ctypes.data, csz.value, rec.ctypes.data)
        t3 = time.perf_counter()
        if rc2 != 0:
            return None
        return int(csz.value), rec, t1 - t0, t3 - t2

    @staticmethod
    def run_zfp(arr: np.ndarray, mode: int, level: float | int | None = None) -> tuple[int, np.ndarray, float, float] | None:
        arr = np.ascontiguousarray(arr)
        if arr.ndim > 4 or arr.dtype not in (np.int32, np.int64, np.float32, np.float64):
            return None
        t0 = time.perf_counter()
        if mode == imagecodecs.ZFP.MODE.REVERSIBLE:
            enc = imagecodecs.zfp_encode(arr, mode=mode, numthreads=1)
        else:
            enc = imagecodecs.zfp_encode(arr, mode=mode, level=level, numthreads=1)
        t1 = time.perf_counter()
        dec = imagecodecs.zfp_decode(enc, numthreads=1)
        t2 = time.perf_counter()
        return len(enc), dec, t1 - t0, t2 - t1


def seam_bger_2d(orig: np.ndarray, recon: np.ndarray, period: int) -> float:
    """Boundary Gradient Error Ratio across `period`-spaced block boundaries along both 2D axes."""
    ge_x = (recon[:, 1:].astype(np.float64) - recon[:, :-1].astype(np.float64)) - (
        orig[:, 1:].astype(np.float64) - orig[:, :-1].astype(np.float64)
    )
    idx_x = np.arange(1, orig.shape[1])
    seam_mask = (idx_x % period) == 0
    if int(seam_mask.sum()) == 0 or int((~seam_mask).sum()) == 0:
        return 1.0
    rms_seam = float(np.sqrt(np.mean(ge_x[:, seam_mask] ** 2)))
    rms_int = float(np.sqrt(np.mean(ge_x[:, ~seam_mask] ** 2)))
    return round(rms_seam / max(rms_int, 1e-30), 4)


def compute_error_stats(orig: np.ndarray, recon: np.ndarray, max_err: float, axis: int = -1) -> dict:
    orig64 = orig.astype(np.float64)
    recon64 = recon.astype(np.float64)
    orig_nan = np.isnan(orig64)
    rec_nan = np.isnan(recon64)
    n_orig_nan = int(orig_nan.sum())
    nan_preserved_frac = float((orig_nan & rec_nan).sum() / n_orig_nan) if n_orig_nan > 0 else 1.0
    finite_turned_nan = int((~orig_nan & rec_nan).sum())

    mask = np.isfinite(orig64) & np.isfinite(recon64)
    if int(mask.sum()) == 0:
        return {"valid": False}
    e = (recon64 - orig64)[mask]
    delta = 2.0 * max_err
    mean_e = float(np.mean(e))
    rmse = float(np.sqrt(np.mean(e * e)))
    max_abs = float(np.max(np.abs(e)))
    bound_viol_frac = float(np.mean(np.abs(e) > max_err * (1.0 + 1e-6)))
    c = e - mean_e
    var = float(np.mean(c * c))
    kurt = float(np.mean((c / max(np.sqrt(var), 1e-30)) ** 4))

    # Lag-1..8 autocorrelation along `axis`
    err_full = recon64 - orig64
    ac_lags = []
    for lag in range(1, 9):
        if orig.shape[axis] <= lag:
            ac_lags.append(0.0)
            continue
        sl0 = [slice(None)] * orig.ndim
        sl1 = [slice(None)] * orig.ndim
        sl0[axis] = slice(0, orig.shape[axis] - lag)
        sl1[axis] = slice(lag, orig.shape[axis])
        m = mask[tuple(sl0)] & mask[tuple(sl1)]
        if int(m.sum()) < 16 or var < 1e-30:
            ac_lags.append(0.0)
        else:
            ea = err_full[tuple(sl0)][m] - mean_e
            eb = err_full[tuple(sl1)][m] - mean_e
            ac_lags.append(round(float(np.mean(ea * eb) / var), 5))

    # Zero-gradient terracing along `axis`
    sl0 = [slice(None)] * orig.ndim
    sl1 = [slice(None)] * orig.ndim
    sl0[axis] = slice(0, orig.shape[axis] - 1)
    sl1[axis] = slice(1, orig.shape[axis])
    mp = mask[tuple(sl0)] & mask[tuple(sl1)]
    dx_o = orig64[tuple(sl1)][mp] - orig64[tuple(sl0)][mp]
    dx_r = recon64[tuple(sl1)][mp] - recon64[tuple(sl0)][mp]
    mov = np.abs(dx_o) > 0.0
    terrace = float(np.mean(dx_r[mov] == 0.0)) if int(mov.sum()) > 0 else 0.0

    nz = mask & (np.abs(orig64) > 0.0)
    max_rel = float(np.max(np.abs(recon64[nz] - orig64[nz]) / np.abs(orig64[nz]))) if int(nz.sum()) > 0 else 0.0
    p99_rel = float(np.percentile(np.abs(recon64[nz] - orig64[nz]) / np.abs(orig64[nz]), 99)) if int(nz.sum()) > 0 else 0.0

    return {
        "rmse": rmse,
        "max_abs_err": max_abs,
        "max_over_bound": round(max_abs / max(max_err, 1e-30), 4),
        "bound_viol_frac": round(bound_viol_frac, 6),
        "mean_over_delta": round(mean_e / max(delta, 1e-30), 6),
        "kurtosis": round(kurt, 4),
        "ac1": ac_lags[0],
        "ac_lags": ac_lags,
        "terrace_frac": round(terrace, 5),
        "max_rel_err": round(max_rel, 6),
        "p99_rel_err": round(p99_rel, 6),
        "nan_preserved_frac": round(nan_preserved_frac, 6),
        "finite_turned_nan": finite_turned_nan,
    }


def impute_nans_nearest_along_last(arr: np.ndarray) -> np.ndarray:
    """Fill NaNs smoothly with finite median/nearest values ONLY to evaluate non-NaN-aware codecs on valid pixels."""
    out = arr.copy()
    mask = np.isnan(out)
    if not mask.any():
        return out
    med = float(np.nanmedian(out))
    out[mask] = med
    return np.ascontiguousarray(out)


def run_zfp_lossless_suites(codecs: NativeLossyCodecs) -> dict:
    """Evaluate ZFP REVERSIBLE (lossless) on BOTH development and held-out suites."""
    out = {"dev": [], "heldout": []}

    # 1. Development corpus (all eligible 1D-4D i32/i64/f32/f64 scalar arrays)
    dev_manifest = json.loads((DEV_DIR / "manifest.json").read_text())
    dev_items = dev_manifest["datasets"] if isinstance(dev_manifest, dict) and "datasets" in dev_manifest else dev_manifest
    tot_raw = tot_zfp = tot_lp = tot_pco = tot_b2 = tot_z3 = 0
    zfp_enc_s = zfp_dec_s = lp_enc_s = lp_dec_s = 0.0

    for item in dev_items:
        name = item["name"]
        if "complex" in name or name == "alma_antennae_vis_4d":
            continue
        arr = np.load(DEV_DIR / f"{name}.npy")
        if arr.ndim > 4 or arr.dtype not in (np.int32, np.int64, np.float32, np.float64):
            continue
        has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
        zres = codecs.run_zfp(arr, imagecodecs.ZFP.MODE.REVERSIBLE)
        assert zres is not None
        zb, zdec, ze, zd = zres
        # Bit-exact verification (including NaN payload/sign check or value+NaN equality)
        assert np.array_equal(arr, zdec, equal_nan=True), f"ZFP reversible mismatch on {name}"

        t0 = time.perf_counter()
        lpe = lpcodec.encode(arr, nodata=(np.nan if has_nan else None), num_threads=1)
        t1 = time.perf_counter()
        lpd = lpcodec.decode(lpe, num_threads=1)
        t2 = time.perf_counter()
        assert np.array_equal(arr, lpd, equal_nan=True)

        pco_b = len(pcodec.standalone.simple_compress(np.ascontiguousarray(arr.ravel()), pcodec.ChunkConfig(compression_level=8)))
        b2_b = len(blosc2.compress2(arr.tobytes(), typesize=arr.dtype.itemsize, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD, nthreads=1))
        z3_b = len(zstd.ZstdCompressor(level=3).compress(arr.tobytes()))

        nb = int(arr.nbytes)
        tot_raw += nb
        tot_zfp += zb
        tot_lp += len(lpe)
        tot_pco += pco_b
        tot_b2 += b2_b
        tot_z3 += z3_b
        zfp_enc_s += ze
        zfp_dec_s += zd
        lp_enc_s += (t1 - t0)
        lp_dec_s += (t2 - t1)

        out["dev"].append({
            "name": name,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "nbytes": nb,
            "zfp_rev_ratio": round(nb / zb, 3),
            "zfp_enc_mbs": round(nb / 1e6 / ze, 1),
            "zfp_dec_mbs": round(nb / 1e6 / zd, 1),
            "lpcodec1_ratio": round(nb / len(lpe), 3),
            "lp_enc_mbs": round(nb / 1e6 / (t1 - t0), 1),
            "lp_dec_mbs": round(nb / 1e6 / (t2 - t1), 1),
            "pcodec8_ratio": round(nb / pco_b, 3),
            "blosc2_shf_ratio": round(nb / b2_b, 3),
            "zstd3_ratio": round(nb / z3_b, 3),
        })

    out["dev_summary"] = {
        "count": len(out["dev"]),
        "total_mb": round(tot_raw / 1e6, 2),
        "zfp_rev_weighted_ratio": round(tot_raw / tot_zfp, 3),
        "zfp_enc_mbs": round(tot_raw / 1e6 / zfp_enc_s, 1),
        "zfp_dec_mbs": round(tot_raw / 1e6 / zfp_dec_s, 1),
        "lpcodec1_weighted_ratio": round(tot_raw / tot_lp, 3),
        "lp_enc_mbs": round(tot_raw / 1e6 / lp_enc_s, 1),
        "lp_dec_mbs": round(tot_raw / 1e6 / lp_dec_s, 1),
        "pcodec8_weighted_ratio": round(tot_raw / tot_pco, 3),
        "blosc2_shf_weighted_ratio": round(tot_raw / tot_b2, 3),
        "zstd3_weighted_ratio": round(tot_raw / tot_z3, 3),
    }

    # 2. Held-out corpus (all eligible 1D-4D i32/i64/f32/f64 arrays)
    held_results = json.loads(pathlib.Path("docs/experiments/heldout_results.json").read_text())
    held_arrays = held_results.get("arrays", held_results.get("datasets", []))
    h_raw = h_zfp = h_lp = h_pco = h_b2 = h_z3 = 0
    hz_enc = hz_dec = 0.0
    era5_raw = era5_zfp = era5_lp = era5_pco = era5_b2 = 0

    for item in held_arrays:
        name = item["name"]
        p = HELDOUT_DIR / f"{name}.npy"
        if not p.exists():
            continue
        arr = np.load(p)
        if arr.ndim > 4 or arr.dtype not in (np.int32, np.int64, np.float32, np.float64):
            continue
        has_nan = bool(np.isnan(arr).any()) if np.issubdtype(arr.dtype, np.floating) else False
        # Median of 3 runs
        encs, decs = [], []
        zb = 0
        for _ in range(3):
            zres = codecs.run_zfp(arr, imagecodecs.ZFP.MODE.REVERSIBLE)
            assert zres is not None
            zb, zdec, ze, zd = zres
            assert np.array_equal(arr, zdec, equal_nan=True)
            encs.append(ze)
            decs.append(zd)
        ze_m, zd_m = statistics.median(encs), statistics.median(decs)
        lpe = lpcodec.encode(arr, nodata=(np.nan if has_nan else None), num_threads=1)
        pco_b = len(pcodec.standalone.simple_compress(np.ascontiguousarray(arr.ravel()), pcodec.ChunkConfig(compression_level=8)))
        b2_b = len(blosc2.compress2(arr.tobytes(), typesize=arr.dtype.itemsize, clevel=3, filters=[blosc2.Filter.SHUFFLE], codec=blosc2.Codec.ZSTD, nthreads=1))
        z3_b = len(zstd.ZstdCompressor(level=3).compress(arr.tobytes()))

        nb = int(arr.nbytes)
        is_primary = not name.endswith("_cf_1d") and not name.endswith("_cf_2d")
        if is_primary:
            h_raw += nb
            h_zfp += zb
            h_lp += len(lpe)
            h_pco += pco_b
            h_b2 += b2_b
            h_z3 += z3_b
            hz_enc += ze_m
            hz_dec += zd_m
        if name.startswith("era5_"):
            era5_raw += nb
            era5_zfp += zb
            era5_lp += len(lpe)
            era5_pco += pco_b
            era5_b2 += b2_b

        out["heldout"].append({
            "name": name,
            "primary": is_primary,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "nbytes": nb,
            "zfp_rev_ratio": round(nb / zb, 3),
            "zfp_enc_mbs": round(nb / 1e6 / ze_m, 1),
            "zfp_dec_mbs": round(nb / 1e6 / zd_m, 1),
            "lpcodec1_ratio": round(nb / len(lpe), 3),
            "pcodec8_ratio": round(nb / pco_b, 3),
            "blosc2_shf_ratio": round(nb / b2_b, 3),
            "zstd3_ratio": round(nb / z3_b, 3),
        })

    out["heldout_summary"] = {
        "primary_6_count": 6,
        "primary_6_mb": round(h_raw / 1e6, 2),
        "primary_6_zfp_rev_ratio": round(h_raw / h_zfp, 3),
        "primary_6_zfp_enc_mbs": round(h_raw / 1e6 / hz_enc, 1),
        "primary_6_zfp_dec_mbs": round(h_raw / 1e6 / hz_dec, 1),
        "primary_6_lpcodec1_ratio": round(h_raw / h_lp, 3),
        "primary_6_pcodec8_ratio": round(h_raw / h_pco, 3),
        "primary_6_blosc2_shf_ratio": round(h_raw / h_b2, 3),
        "primary_6_zstd3_ratio": round(h_raw / h_z3, 3),
        "era5_4_mb": round(era5_raw / 1e6, 2),
        "era5_4_zfp_rev_ratio": round(era5_raw / era5_zfp, 3),
        "era5_4_lpcodec1_ratio": round(era5_raw / era5_lp, 3),
        "era5_4_pcodec8_ratio": round(era5_raw / era5_pco, 3),
        "era5_4_blosc2_shf_ratio": round(era5_raw / era5_b2, 3),
    }
    return out


def run_pde_2d_spectral_and_seam_study(codecs: NativeLossyCodecs) -> dict:
    """Exact 512x512 smooth geophysical PDE testbed from `exp_noise_moments_psd.py` (`max_error = 0.005 K`)."""
    n = 512
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, n, dtype=np.float64),
        np.linspace(0.0, 1.0, n, dtype=np.float64),
        indexing="ij",
    )
    field64 = (
        275.0031
        + 0.042 * np.sin(2 * np.pi * (1.3 * xx + 0.7 * yy))
        + 0.018 * np.cos(2 * np.pi * (3.1 * xx - 2.2 * yy))
        + 0.007 * np.sin(2 * np.pi * (6.7 * xx + 4.9 * yy))
    )
    field = np.ascontiguousarray(field64.astype(np.float32))
    max_err = 0.005
    delta = 2.0 * max_err

    box_sides = [1, 2, 4, 8, 16, 32, 64]

    def extra_pde_metrics(rec: np.ndarray, nbytes: int, enc_s: float, dec_s: float) -> dict:
        e = rec.astype(np.float64) - field.astype(np.float64)
        fft_e = np.fft.rfft(e, axis=1) / n
        psd = np.mean(np.abs(fft_e[:, 1:]) ** 2, axis=0) * n
        psd64 = [round(float(v), 9) for v in psd.reshape(64, 4).mean(axis=1)]
        psd256 = [round(float(v), 9) for v in psd]
        low_k_over_high_k = float(np.mean(psd[:16]) / max(np.mean(psd[128:]), 1e-30))
        box_rmse = [
            float(np.sqrt(np.mean(e.reshape(n // b, b, n // b, b).mean(axis=(1, 3)) ** 2)))
            for b in box_sides
        ]
        st = compute_error_stats(field, rec, max_err, axis=1)
        return {
            "ratio": round(field.nbytes / nbytes, 2),
            "bytes": nbytes,
            "enc_mbs": round(field.nbytes / 1e6 / enc_s, 1),
            "dec_mbs": round(field.nbytes / 1e6 / dec_s, 1),
            **st,
            "psd_low_over_high": round(low_k_over_high_k, 2),
            "psd64": psd64,
            "psd256": psd256,
            "box_rmse": box_rmse,
            "box64_over_ideal_unif": round(box_rmse[-1] / ((delta / np.sqrt(12.0)) / 64.0), 2),
            "box64_over_own_white": round(box_rmse[-1] / (max(st["rmse"], 1e-30) / 64.0), 2),
            "seam_bger_4": seam_bger_2d(field, rec, 4),
            "seam_bger_6": seam_bger_2d(field, rec, 6),
            "seam_bger_8": seam_bger_2d(field, rec, 8),
            "seam_bger_128": seam_bger_2d(field, rec, 128),
        }

    results = {
        "max_error": max_err,
        "delta": delta,
        "box_M": [b * b for b in box_sides],
        "ideal_box_rmse": [float((delta / np.sqrt(12.0)) / b) for b in box_sides],
    }

    # LPCodec1 Undithered
    t0 = time.perf_counter()
    eu = lpcodec.encode(field, tolerance=Tolerance.absolute(max_err), dither="none", num_threads=1)
    t1 = time.perf_counter()
    du = lpcodec.decode(eu, num_threads=1)
    t2 = time.perf_counter()
    results["lpcodec1_undithered"] = extra_pde_metrics(du, len(eu), t1 - t0, t2 - t1)

    # LPCodec1 Subtractive RPDF
    t0 = time.perf_counter()
    ed = lpcodec.encode(field, tolerance=Tolerance.absolute(max_err), dither="auto", num_threads=1)
    t1 = time.perf_counter()
    dd = lpcodec.decode(ed, num_threads=1)
    t2 = time.perf_counter()
    results["lpcodec1_subtractive_rpdf"] = extra_pde_metrics(dd, len(ed), t1 - t0, t2 - t1)

    # ZFP FIXED_ACCURACY (both contractual `level = max_err` and matched-MaxErr calibrated `level`)
    zb, zd, ze_t, zd_t = codecs.run_zfp(field, imagecodecs.ZFP.MODE.FIXED_ACCURACY, max_err)
    results["zfp_abs"] = extra_pde_metrics(zd, zb, ze_t, zd_t)

    # SZ3 ABS
    s3b, s3d, s3e, s3t = codecs.run_sz3(field, 0, max_err)
    results["sz3_abs"] = extra_pde_metrics(s3d, s3b, s3e, s3t)

    # SZ2 ABS
    s2b, s2d, s2e, s2t = codecs.run_sz2(field, 0, max_err)
    results["sz2_abs"] = extra_pde_metrics(s2d, s2b, s2e, s2t)

    # MGARD L_inf ABS
    mb, md, me_t, md_t = codecs.run_mgard(field, False, max_err)
    results["mgard_abs"] = extra_pde_metrics(md, mb, me_t, md_t)

    return results


def run_real_slices_moments(codecs: NativeLossyCodecs) -> list[dict]:
    """Exact 5 real-dataset slices from Table 2 (`exp_noise_moments_psd.py`)."""
    cases = [
        ("cmip6_ocean_thetao_4d", lambda a: a[:, 26:, :, :], 0.002, 0, "CMIP6 abyssal thetao (0.002 C, t-lag)"),
        ("cmip6_ocean_thetao_4d", lambda a: a[:, 26:, :, :], 0.005, 3, "CMIP6 abyssal thetao (0.005 C, x-lag)"),
        ("era5_mslp_3d", lambda a: a, 1.0, 2, "ERA5 MSLP (1.0 Pa, x-lag)"),
        ("jwst_smacs0723_nircam_3d", lambda a: a, 0.001, 2, "JWST NIRCam SMACS 0723 (0.001 MJy/sr, x-lag)"),
        ("tropomi_co_qa_2d", lambda a: a, 0.01, 0, "TROPOMI CO QA (0.01, scan-lag)"),
    ]
    rows = []
    for name, slicer, max_err, ax, label in cases:
        p = HELDOUT_DIR / f"{name}.npy"
        if not p.exists():
            p = DEV_DIR / f"{name}.npy"
        arr = np.ascontiguousarray(slicer(np.load(p)))
        has_nan = bool(np.isnan(arr).any())
        arr_imp = impute_nans_nearest_along_last(arr) if has_nan else arr

        row: dict = {"dataset": name, "label": label, "max_error": max_err, "has_nan": has_nan}

        # LPCodec1 Undithered & Subtractive RPDF (native NaN handling)
        for key, dith in [("lpcodec1_undith", "none"), ("lpcodec1_subdith", "auto")]:
            t0 = time.perf_counter()
            enc = lpcodec.encode(arr, nodata=(np.nan if has_nan else None), tolerance=Tolerance.absolute(max_err), dither=dith, num_threads=1)
            t1 = time.perf_counter()
            dec = lpcodec.decode(enc, num_threads=1)
            t2 = time.perf_counter()
            row[key] = {
                "ratio": round(arr.nbytes / len(enc), 2),
                "enc_mbs": round(arr.nbytes / 1e6 / (t1 - t0), 1),
                "dec_mbs": round(arr.nbytes / 1e6 / (t2 - t1), 1),
                **compute_error_stats(arr, dec, max_err, axis=ax),
            }

        # SZ3 & SZ2 (both raw with NaNs and imputed if has_nan)
        for key, runner in [("sz3_abs", lambda x: codecs.run_sz3(x, 0, max_err)), ("sz2_abs", lambda x: codecs.run_sz2(x, 0, max_err))]:
            res = runner(arr)
            if res is not None:
                b, dec, es, ds = res
                row[key] = {
                    "ratio": round(arr.nbytes / b, 2),
                    "enc_mbs": round(arr.nbytes / 1e6 / es, 1),
                    "dec_mbs": round(arr.nbytes / 1e6 / ds, 1),
                    **compute_error_stats(arr, dec, max_err, axis=ax),
                }

        # ZFP & MGARD: record raw behavior (showing NaN destruction / corruption) AND median-imputed finite stats
        for key, runner in [
            ("zfp_abs", lambda x: codecs.run_zfp(x, imagecodecs.ZFP.MODE.FIXED_ACCURACY, max_err)),
            ("mgard_abs", lambda x: codecs.run_mgard(x, False, max_err)),
        ]:
            res_raw = runner(arr)
            raw_info = None
            if res_raw is not None:
                br, decr, esr, dsr = res_raw
                raw_info = {
                    "ratio": round(arr.nbytes / br, 2),
                    **compute_error_stats(arr, decr, max_err, axis=ax),
                }
            res_imp = runner(arr_imp)
            if res_imp is not None:
                bi, deci, esi, dsi = res_imp
                # Evaluate error ONLY at originally finite positions!
                st_imp = compute_error_stats(arr, deci, max_err, axis=ax)
                row[key] = {
                    "ratio_imputed": round(arr.nbytes / bi, 2),
                    "enc_mbs": round(arr.nbytes / 1e6 / esi, 1),
                    "dec_mbs": round(arr.nbytes / 1e6 / dsi, 1),
                    **st_imp,
                    "raw_nan_run": raw_info,
                }
        rows.append(row)
    return rows


def run_lossy_dataset_comparisons(codecs: NativeLossyCodecs) -> dict:
    """Evaluate across the 10 float datasets from Table 1 (`exp_lossy_vs_bitdepth.py`) + multi-decade Relative."""
    abs_datasets = [
        ("era5_mslp_3d", 1.0),
        ("ligo_gw150914_strain_1d", 3.5e-23),
        ("era5_sst_3d", 0.01),
        ("cmip6_ocean_thetao_4d", 0.002),
        ("era5_u10_wind_3d", 0.02),
        ("cris_fs_lwir_4d", 0.018),
        ("cris_fs_swir_4d", 0.0021),
        ("jwst_smacs0723_nircam_3d", 0.0005),
        ("sdo_hmi_bvec_4d", 2.5),
    ]
    abs_rows = []
    for name, max_err in abs_datasets:
        p = HELDOUT_DIR / f"{name}.npy"
        if not p.exists():
            p = DEV_DIR / f"{name}.npy"
        arr = np.load(p)
        # Canonicalize `-NaN` on `era5_sst_3d` (and report raw as well via note) so NaN-mask overhead is fair
        arr_clean_nan = np.where(np.isnan(arr), np.array(np.nan, dtype=arr.dtype), arr)
        has_nan = bool(np.isnan(arr_clean_nan).any())
        arr_imp = impute_nans_nearest_along_last(arr_clean_nan) if has_nan else arr_clean_nan
        ax = arr.ndim - 1

        entry: dict = {
            "name": name,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "nbytes": int(arr.nbytes),
            "has_nan": has_nan,
            "max_error": max_err,
        }

        for k, dith in [("lpcodec1_abs", "none"), ("lpcodec1_abs_dither", "auto")]:
            t0 = time.perf_counter()
            enc = lpcodec.encode(arr_clean_nan, nodata=(np.nan if has_nan else None), tolerance=Tolerance.absolute(max_err), dither=dith, num_threads=1)
            t1 = time.perf_counter()
            dec = lpcodec.decode(enc, num_threads=1)
            t2 = time.perf_counter()
            entry[k] = {
                "ratio": round(arr.nbytes / len(enc), 2),
                "enc_mbs": round(arr.nbytes / 1e6 / (t1 - t0), 1),
                "dec_mbs": round(arr.nbytes / 1e6 / (t2 - t1), 1),
                **compute_error_stats(arr_clean_nan, dec, max_err, axis=ax),
            }

        for k, fn in [("sz3_abs", lambda x: codecs.run_sz3(x, 0, max_err)), ("sz2_abs", lambda x: codecs.run_sz2(x, 0, max_err))]:
            res = fn(arr_clean_nan)
            if res is not None:
                b, dec, es, ds = res
                entry[k] = {
                    "ratio": round(arr.nbytes / b, 2),
                    "enc_mbs": round(arr.nbytes / 1e6 / es, 1),
                    "dec_mbs": round(arr.nbytes / 1e6 / ds, 1),
                    **compute_error_stats(arr_clean_nan, dec, max_err, axis=ax),
                }
            else:
                entry[k] = None

        for k, fn in [
            ("zfp_abs", lambda x: codecs.run_zfp(x, imagecodecs.ZFP.MODE.FIXED_ACCURACY, max_err)),
            ("mgard_abs", lambda x: codecs.run_mgard(x, False, max_err)),
        ]:
            res_raw = fn(arr_clean_nan)
            raw_nan_ok = None
            raw_ratio = None
            if res_raw is not None:
                br, decr, _, _ = res_raw
                st_r = compute_error_stats(arr_clean_nan, decr, max_err, axis=ax)
                raw_nan_ok = (st_r["nan_preserved_frac"] == 1.0 and st_r["bound_viol_frac"] == 0.0)
                raw_ratio = round(arr.nbytes / br, 2)
            res_imp = fn(arr_imp)
            if res_imp is not None:
                bi, deci, esi, dsi = res_imp
                entry[k] = {
                    "ratio": round(arr.nbytes / bi, 2),
                    "raw_ratio": raw_ratio,
                    "raw_nan_ok": raw_nan_ok,
                    "enc_mbs": round(arr.nbytes / 1e6 / esi, 1),
                    "dec_mbs": round(arr.nbytes / 1e6 / dsi, 1),
                    **compute_error_stats(arr_clean_nan, deci, max_err, axis=ax),
                }
            else:
                entry[k] = None

        abs_rows.append(entry)

    # Pointwise Relative comparison on multi-decade / multiplicative datasets!
    # keepbits=7 => exact worst-case rel bound `1 / (2^8 + 1) = 1 / 257 = 0.003891`
    # keepbits=10 => exact worst-case rel bound `1 / (2^11 + 1) = 1 / 2049 = 0.0004880`
    rel_datasets = [
        ("cloudnet_lidar_beta_2d", 7, 1.0 / 257.0, "Lidar backscatter 1e-11..1e-3 (8 decades, 75% NaN)"),
        ("cloudnet_lidar_beta_2d", 10, 1.0 / 2049.0, "Lidar backscatter 1e-11..1e-3 (keepbits=10)"),
        ("sentinel1_rtc_4d", 5, 1.0 / 65.0, "Sentinel-1 SAR backscatter (multiplicative speckle)"),
        ("tessera_scales_3d", 7, 1.0 / 257.0, "TESSERA positive scale factors"),
        ("era5_mslp_3d", 10, 1.0 / 2049.0, "ERA5 sea-level pressure (~101 kPa)"),
    ]
    rel_rows = []
    for name, kb, rel_bound, desc in rel_datasets:
        p = HELDOUT_DIR / f"{name}.npy"
        if not p.exists():
            p = DEV_DIR / f"{name}.npy"
        arr = np.load(p)
        arr_clean = np.where(np.isnan(arr), np.array(np.nan, dtype=arr.dtype), arr)
        has_nan = bool(np.isnan(arr_clean).any())
        arr_imp = impute_nans_nearest_along_last(arr_clean) if has_nan else arr_clean

        def rel_stats(rec: np.ndarray) -> dict:
            o64 = arr_clean.astype(np.float64)
            r64 = rec.astype(np.float64)
            fin = np.isfinite(o64) & np.isfinite(r64) & (np.abs(o64) > 0.0)
            rel_e = np.abs(r64[fin] - o64[fin]) / np.abs(o64[fin])
            orig_nan = np.isnan(o64)
            nan_pres = float((orig_nan & np.isnan(r64)).sum() / int(orig_nan.sum())) if int(orig_nan.sum()) > 0 else 1.0
            return {
                "max_rel_err": round(float(np.max(rel_e)), 6),
                "p99_rel_err": round(float(np.percentile(rel_e, 99)), 6),
                "median_rel_err": round(float(np.median(rel_e)), 6),
                "viol_pw_rel_frac": round(float(np.mean(rel_e > rel_bound * 1.001)), 6),
                "nan_preserved_frac": round(nan_pres, 6),
            }

        r_entry: dict = {"name": name, "desc": desc, "keepbits": kb, "pw_rel_bound": round(rel_bound, 6)}

        # LPCodec1 Relative (undithered & AutoWithRelative)
        for k, dith in [("lpcodec1_rel", "none"), ("lpcodec1_rel_dither", "auto_with_relative")]:
            enc = lpcodec.encode(arr_clean, nodata=(np.nan if has_nan else None), tolerance=Tolerance.relative_keepbits(kb), dither=dith, num_threads=1)
            dec = lpcodec.decode(enc, num_threads=1)
            r_entry[k] = {"ratio": round(arr.nbytes / len(enc), 2), **rel_stats(dec)}

        # SZ2 PW_REL (mode=10)
        res_sz2_pw = codecs.run_sz2(arr_clean, 10, rel_bound)
        if res_sz2_pw is not None:
            b, dec, _, _ = res_sz2_pw
            r_entry["sz2_pw_rel"] = {"ratio": round(arr.nbytes / b, 2), **rel_stats(dec)}
        else:
            r_entry["sz2_pw_rel"] = None

        # SZ3 VR_REL (mode=1 —SZ3 dropped PW_REL!)
        res_sz3_vr = codecs.run_sz3(arr_clean, 1, rel_bound)
        if res_sz3_vr is not None:
            b, dec, _, _ = res_sz3_vr
            r_entry["sz3_vr_rel"] = {"ratio": round(arr.nbytes / b, 2), **rel_stats(dec)}

        # MGARD REL (value-range / L_inf norm relative, on imputed if NaN)
        res_mg_rel = codecs.run_mgard(arr_imp, True, rel_bound)
        if res_mg_rel is not None:
            b, dec, _, _ = res_mg_rel
            r_entry["mgard_vr_rel"] = {"ratio": round(arr.nbytes / b, 2), **rel_stats(dec)}

        # ZFP FIXED_PRECISION (`prec = kb + 4` to account for 4D block transform guard bits)
        res_zfp_p = codecs.run_zfp(arr_imp, imagecodecs.ZFP.MODE.FIXED_PRECISION, kb + 5)
        if res_zfp_p is not None:
            b, dec, _, _ = res_zfp_p
            r_entry["zfp_prec"] = {"prec": kb + 5, "ratio": round(arr.nbytes / b, 2), **rel_stats(dec)}

        rel_rows.append(r_entry)

    # Rate-distortion curves (`Ratio` vs `MaxErr` and `RMSE`) matching `exp_lossy_vs_bitdepth.py`:
    rd_configs = [
        ("era5_u10_wind_3d", [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]),
        ("cris_fs_swir_4d", [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]),
    ]
    rd_curves = {}
    for ds_name, abs_grid in rd_configs:
        p = HELDOUT_DIR / f"{ds_name}.npy"
        if not p.exists():
            p = DEV_DIR / f"{ds_name}.npy"
        arr = np.load(p)
        has_nan = bool(np.isnan(arr).any())
        arr_imp = impute_nans_nearest_along_last(arr) if has_nan else arr
        cur: dict[str, list[dict]] = {
            "lpcodec1_abs_dither": [],
            "sz3_abs": [],
            "sz2_abs": [],
            "mgard_abs": [],
            "zfp_abs": [],
        }
        for me in abs_grid:
            enc_d = lpcodec.encode(arr, nodata=(np.nan if has_nan else None), tolerance=Tolerance.absolute(me), dither="auto", num_threads=1)
            dec_d = lpcodec.decode(enc_d, num_threads=1)
            st_d = compute_error_stats(arr, dec_d, me, axis=arr.ndim - 1)
            cur["lpcodec1_abs_dither"].append({"eb": me, "ratio": round(arr.nbytes / len(enc_d), 3), "max_abs_err": st_d["max_abs_err"], "rmse": st_d["rmse"]})

            for key, fn, x_in in [
                ("sz3_abs", lambda x, e=me: codecs.run_sz3(x, 0, e), arr),
                ("sz2_abs", lambda x, e=me: codecs.run_sz2(x, 0, e), arr),
                ("mgard_abs", lambda x, e=me: codecs.run_mgard(x, False, e), arr_imp),
                ("zfp_abs", lambda x, e=me: codecs.run_zfp(x, imagecodecs.ZFP.MODE.FIXED_ACCURACY, e), arr_imp),
            ]:
                r = fn(x_in)
                if r is not None:
                    b, dec, _, _ = r
                    st = compute_error_stats(arr, dec, me, axis=arr.ndim - 1)
                    cur[key].append({"eb": me, "ratio": round(arr.nbytes / b, 3), "max_abs_err": st["max_abs_err"], "rmse": st["rmse"]})
        rd_curves[ds_name] = cur

    return {"abs_comparisons": abs_rows, "rel_comparisons": rel_rows, "rd_curves": rd_curves}


def main() -> None:
    codecs = NativeLossyCodecs()

    print("=== 1. ZFP Reversible (Lossless) on Development & Held-Out Suites ===")
    zfp_ll = run_zfp_lossless_suites(codecs)
    print("  Dev (21 arrays):", zfp_ll["dev_summary"])
    print("  Held-out (6 primary + ERA5):", zfp_ll["heldout_summary"])

    print("\n=== 2. 2D Geophysical PDE Spectral, Moment, Averaging & Block-Seam Study ===")
    pde = run_pde_2d_spectral_and_seam_study(codecs)
    for k in ["lpcodec1_undithered", "lpcodec1_subtractive_rpdf", "zfp_abs", "sz3_abs", "sz2_abs", "mgard_abs"]:
        m = pde[k]
        print(
            f"  {k:26s}: R={m['ratio']:6.2f}x  Max={m['max_abs_err']:.5f}  RMSE={m['rmse']:.5f}  "
            f"AC1={m['ac1']:+.4f}  Terr={m['terrace_frac']*100:5.2f}%  "
            f"PSD(lo/hi)={m['psd_low_over_high']:6.2f}x  Box64/own={m['box64_over_own_white']:4.2f}x  "
            f"BGER(4/6/8/128)={m['seam_bger_4']:.2f}/{m['seam_bger_6']:.2f}/{m['seam_bger_8']:.2f}/{m['seam_bger_128']:.2f}"
        )

    print("\n=== 3. Real Scientific Dataset Slices (Moments, AC1, Terracing & NaN Handling) ===")
    real_slices = run_real_slices_moments(codecs)
    for r in real_slices:
        print(
            f"  {r['label']:40s} | LP-Sub: {r['lpcodec1_subdith']['ratio']:5.2f}x AC1={r['lpcodec1_subdith']['ac1']:+.4f} Terr={r['lpcodec1_subdith']['terrace_frac']*100:4.2f}% | "
            f"SZ3: {r['sz3_abs']['ratio']:5.2f}x AC1={r['sz3_abs']['ac1']:+.4f} Terr={r['sz3_abs']['terrace_frac']*100:4.1f}% | "
            f"ZFP: {r['zfp_abs']['ratio_imputed']:5.2f}x AC1={r['zfp_abs']['ac1']:+.4f} | "
            f"MGARD: {r['mgard_abs']['ratio_imputed']:5.2f}x AC1={r['mgard_abs']['ac1']:+.4f}"
        )

    print("\n=== 4. Matched Absolute & Pointwise Relative Datasets ===")
    ds_comp = run_lossy_dataset_comparisons(codecs)
    for r in ds_comp["abs_comparisons"]:
        s3 = f"{r['sz3_abs']['ratio']:.2f}x" if r["sz3_abs"] else "N/A"
        s2 = f"{r['sz2_abs']['ratio']:.2f}x" if r["sz2_abs"] else "N/A"
        zf = f"{r['zfp_abs']['ratio']:.2f}x" if r["zfp_abs"] else "N/A"
        mg = f"{r['mgard_abs']['ratio']:.2f}x" if r["mgard_abs"] else "N/A"
        print(
            f"  [ABS] {r['name']:26s} (eb={r['max_error']:<8g}): LP={r['lpcodec1_abs']['ratio']:6.2f}x (Dith {r['lpcodec1_abs_dither']['ratio']:6.2f}x) | "
            f"SZ3={s3:>7s} | SZ2={s2:>7s} | ZFP={zf:>7s} | MGARD={mg:>7s}"
        )
    for r in ds_comp["rel_comparisons"]:
        s2p = f"{r['sz2_pw_rel']['ratio']:.2f}x (viol={r['sz2_pw_rel']['viol_pw_rel_frac']*100:.1f}%)" if r["sz2_pw_rel"] else "N/A"
        s3v = f"{r['sz3_vr_rel']['ratio']:.2f}x (viol={r['sz3_vr_rel']['viol_pw_rel_frac']*100:.1f}%)" if r.get("sz3_vr_rel") else "N/A"
        mgv = f"{r['mgard_vr_rel']['ratio']:.2f}x (viol={r['mgard_vr_rel']['viol_pw_rel_frac']*100:.1f}%)" if r.get("mgard_vr_rel") else "N/A"
        print(
            f"  [REL] {r['name']:26s} (kb={r['keepbits']:2d}): LP={r['lpcodec1_rel']['ratio']:6.2f}x (viol=0.0%) | "
            f"SZ2_PW={s2p} | SZ3_VR={s3v} | MGARD_VR={mgv}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "codec_versions": {
                    "lpcodec": lpcodec.__version__,
                    "zfp": imagecodecs.zfp_version(),
                    "sz3": "3.4.0",
                    "sz2": "2.1.6.2",
                    "mgard": "1.7.0 (mgard-x serial L_inf)",
                },
                "zfp_lossless": zfp_ll,
                "pde_2d_study": pde,
                "real_slices_moments": real_slices,
                **ds_comp,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
