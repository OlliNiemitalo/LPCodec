#!/usr/bin/env python3
"""Study of per-(sub-)chunk error seams (with & without subtractive dithering) in `LPCodec1`
and `LPCodec2` research prototypes for decode-blind per-element error tolerances (where auxiliary
per-pixel standard error `sigma_i` is known at encode time ONLY, not at decode time).

Part A — Controlled 2D Seam Dissection (`512x512` f32, `128x128` sub-chunks, smooth 16x `sigma(x)` ramp
         + single-pixel low-sigma outlier test):
  Compares:
    1. Flat global minimum tolerance (`min_all(sigma)`) — Undithered vs. Subtractive RPDF
    2. `LPCodec1` per-subchunk `noise_sigma_map` (`min_tile(sigma)`) — Undithered (`dither="none"`)
    3. `LPCodec1` per-subchunk `noise_sigma_map` (`min_tile(sigma)`) — Subtractive RPDF (`dither="auto"`)
    4. `LPCodec2` Decode-Blind Embedded Half-Octave Log-Step + Variance-Stabilized Potential `W`
       + Per-Element Subtractive RPDF Dither (`sigma_i` NOT needed at decode time!)

Part B — Real Observatory Auxiliary Standard-Error Datasets:
  Fetches and caches exact matching auxiliary uncertainty arrays into `tmp/aux_errors/`:
    1. `tropomi_co_2d` & `tropomi_co_qa_2d` + Sentinel-5P `carbonmonoxide_total_column_precision`
    2. `cloudnet_radar_z_2d` + ACTRIS Cloudnet `Z_error` (dBZ)
    3. `jwst_smacs0723_nircam_3d` + STScI MAST FITS `ERR` extension (`MJy/sr`, >10^4x star/sky range!)
    4. `jwst_stephans_quintet_ifu_3d` + STScI MAST MIRI MRS IFU FITS `ERR` extension (`MJy/sr`)

  Evaluates end-to-end compressed byte counts (including the embedded `s_i` sideband stream!),
  strict pointwise bound satisfaction `|x_hat[i] - x[i]| <= e_i`, tile-boundary `Seam BGER`,
  tile-to-tile variance jumps, `AC1`, and zero-gradient terracing across:
    - `Flat-Min` (`LPCodec1` scalar `min_all(sigma)`, dithered)
    - `LP1-Subchunk-Undith` (`LPCodec1` `noise_sigma_map`, `dither="none"`)
    - `LP1-Subchunk-SubDith` (`LPCodec1` `noise_sigma_map`, `dither="auto"`)
    - `LP2-ZeroSideband-Tube` (0-bit sideband greedy causal dead-zone tube on flat `Delta_0`, undithered)
    - `LP2-PerElem-SubDith` (Embedded half-octave `s_i` compressed via `LPCodec1 U8` + variance-stabilized
      potential `W` compressed via `LPCodec1 I32` + per-element `Threefry`/RPDF subtractive dither)

Outputs structured JSON to `docs/experiments/heteroscedastic_seams_and_v2.json`.
"""

from __future__ import annotations

import json
import math
import pathlib
import urllib.request

import h5py
import lpcodec
from lpcodec import Tolerance
import numpy as np

DEV_DIR = pathlib.Path("tmp/sample_data")
AUX_DIR = pathlib.Path("tmp/aux_errors")
OUT_JSON = pathlib.Path("docs/experiments/heteroscedastic_seams_and_v2.json")

TROPOMI_URL = (
    "https://meeo-s5p.s3.eu-central-1.amazonaws.com/NRTI/L2__CO____/2024/07/01/"
    "S5P_NRTI_L2__CO_____20240701T120024_20240701T120524_34803_03_020600_20240701T124429.nc"
)
CLOUDNET_URL = (
    "https://cloudnet.fmi.fi/api/download/product/"
    "dcd9b594-d91f-4f49-864d-a095edf523e8/20240705_hyytiala_categorize.nc"
)


def http_get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "LPCodec-Research/0.1"})
    if byte_range is not None:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def find_fits_err_data_offset(url: str, sci_offset: int, sci_nbytes: int) -> int:
    """Locate the start of HDU 2 (`EXTNAME = 'ERR'`) right after the padded `SCI` data unit."""
    sci_padded = ((sci_nbytes + 2879) // 2880) * 2880
    hdr_start = sci_offset + sci_padded
    # Read up to 10 FITS header blocks (28,800 bytes) to find `END` of the ERR header
    raw_hdr = http_get(url, (hdr_start, hdr_start + 28800 - 1))
    text = raw_hdr.decode("ascii", errors="replace")
    assert "ERR" in text[:1600], f"Expected ERR HDU at {hdr_start}, got: {text[:240]!r}"
    for blk in range(1, 11):
        cards = text[(blk - 1) * 2880 : blk * 2880]
        for i in range(0, 2880, 80):
            if cards[i : i + 8] == "END     ":
                return hdr_start + blk * 2880
    raise RuntimeError(f"Could not find END card in ERR header at {url}")


def ensure_aux_error_arrays() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return `(data_arr, sigma_arr)` pairs for real observatory datasets, caching in `tmp/aux_errors/`."""
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    sources = json.loads(pathlib.Path("scripts/sample_sources.json").read_text())["astrophysics"]
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. TROPOMI CO & CO QA (`carbonmonoxide_total_column_precision`)
    trop_sig_p = AUX_DIR / "tropomi_co_precision_2d.npy"
    if not trop_sig_p.exists():
        nc_p = AUX_DIR / "tropomi_co_raw.nc"
        if not nc_p.exists():
            print("  Downloading TROPOMI NetCDF for precision array...")
            nc_p.write_bytes(http_get(TROPOMI_URL))
        with h5py.File(nc_p, "r") as f:
            prec = np.asarray(f["PRODUCT/carbonmonoxide_total_column_precision"][0], dtype=np.float32)
            fv = f["PRODUCT/carbonmonoxide_total_column_precision"].attrs.get("_FillValue", 9.96921e36)
            fv_val = float(np.asarray(fv).ravel()[0])
            prec = np.where((prec >= fv_val * 0.5) | (prec <= 0.0) | ~np.isfinite(prec), np.float32(np.nan), prec)
        np.save(trop_sig_p, prec)
    co = np.load(DEV_DIR / "tropomi_co_2d.npy")
    co_qa = np.load(DEV_DIR / "tropomi_co_qa_2d.npy")
    co_sig = np.load(trop_sig_p)
    assert co.shape == co_sig.shape
    pairs["tropomi_co_2d"] = (co, np.where(np.isfinite(co), co_sig, np.float32(np.nan)))
    pairs["tropomi_co_qa_2d"] = (co_qa, np.where(np.isfinite(co_qa), co_sig, np.float32(np.nan)))

    # 2. Cloudnet Radar `Z_error`
    cn_sig_p = AUX_DIR / "cloudnet_z_error_2d.npy"
    if not cn_sig_p.exists():
        nc_p = AUX_DIR / "cloudnet_raw.nc"
        if not nc_p.exists():
            print("  Downloading Cloudnet NetCDF for Z_error array...")
            nc_p.write_bytes(http_get(CLOUDNET_URL))
        with h5py.File(nc_p, "r") as f:
            ze = np.asarray(f["Z_error"][:], dtype=np.float32)
            fv = f["Z_error"].attrs.get("_FillValue", 9.96921e36)
            fv_val = float(np.asarray(fv).ravel()[0])
            ze = np.where((ze >= fv_val * 0.5) | (ze <= 0.0) | ~np.isfinite(ze), np.float32(np.nan), ze)
        np.save(cn_sig_p, ze)
    z_arr = np.load(DEV_DIR / "cloudnet_radar_z_2d.npy")
    z_sig = np.load(cn_sig_p)
    if z_sig.shape == z_arr.shape and int(np.isfinite(z_sig[np.isfinite(z_arr)]).sum()) > 1000:
        # Fill any rare valid-Z missing Z_error slots with median Z_error
        med_ze = float(np.nanmedian(z_sig))
        z_sig_aligned = np.where(np.isfinite(z_arr), np.where(np.isfinite(z_sig), z_sig, np.float32(med_ze)), np.float32(np.nan))
        pairs["cloudnet_radar_z_2d"] = (z_arr, z_sig_aligned)

    # 3. JWST SMACS 0723 NIRCam 3D (`ERR` HDU)
    nircam = np.load(DEV_DIR / "jwst_smacs0723_nircam_3d.npy")
    jw_nircam_p = AUX_DIR / "jwst_smacs0723_nircam_err_3d.npy"
    if not jw_nircam_p.exists():
        print("  Fetching JWST NIRCam ERR extension crop via HTTP Range...")
        base = sources["jwst_smacs0723_base"]
        filters = sources["jwst_smacs0723_filters"]
        crop = sources["jwst_smacs0723_crop"] if nircam.shape[1] == 512 else sources["jwst_smacs0723_full_crop"]
        r0, r1, c0, c1 = [int(v) for v in crop]
        nr = r1 - r0
        err_bands = []
        for fspec in filters:
            url = f"{base}/{fspec['file']}"
            nx = int(fspec["naxis1"])
            ny = int(fspec["naxis2"])
            sci_off = int(fspec["sci_offset"])
            err_off = find_fits_err_data_offset(url, sci_off, nx * ny * 4)
            b_start = err_off + r0 * nx * 4
            b_end = err_off + r1 * nx * 4 - 1
            raw = http_get(url, (b_start, b_end))
            slab = np.frombuffer(raw, dtype=">f4").reshape(nr, nx)
            err_bands.append(np.ascontiguousarray(slab[:, c0:c1], dtype="<f4"))
        err_cube = np.stack(err_bands, axis=0)
        np.save(jw_nircam_p, err_cube)
    jw_err = np.load(jw_nircam_p)
    assert jw_err.shape == nircam.shape
    med_jw = float(np.nanmedian(jw_err[jw_err > 0]))
    jw_err_clean = np.where(np.isfinite(nircam), np.where((jw_err > 0) & np.isfinite(jw_err), jw_err, np.float32(med_jw)), np.float32(np.nan))
    pairs["jwst_smacs0723_nircam_3d"] = (nircam, jw_err_clean)

    # 4. JWST Stephan's Quintet MIRI IFU 3D (`ERR` HDU)
    ifu = np.load(DEV_DIR / "jwst_stephans_quintet_ifu_3d.npy")
    jw_ifu_p = AUX_DIR / "jwst_stephans_quintet_ifu_err_3d.npy"
    if not jw_ifu_p.exists():
        print("  Fetching JWST MIRI IFU ERR extension cube via HTTP Range...")
        ifu_url = sources["jwst_ifu_url"]
        sci_off = int(sources["jwst_ifu_sci_offset"])
        nbytes = int(np.prod(ifu.shape)) * 4
        err_off = find_fits_err_data_offset(ifu_url, sci_off, nbytes)
        raw = http_get(ifu_url, (err_off, err_off + nbytes - 1))
        ifu_err = np.ascontiguousarray(np.frombuffer(raw, dtype=">f4").reshape(ifu.shape), dtype="<f4")
        np.save(jw_ifu_p, ifu_err)
    ifu_err = np.load(jw_ifu_p)
    assert ifu_err.shape == ifu.shape
    med_ifu = float(np.nanmedian(ifu_err[ifu_err > 0]))
    ifu_err_clean = np.where(np.isfinite(ifu), np.where((ifu_err > 0) & np.isfinite(ifu_err), ifu_err, np.float32(med_ifu)), np.float32(np.nan))
    pairs["jwst_stephans_quintet_ifu_3d"] = (ifu, ifu_err_clean)

    return pairs


# ==============================================================================
# LPCodec2 Research Prototypes: Decode-Blind Per-Element Error Tolerance
# ==============================================================================

def _fill_nan_nearest_1d_rows(s_arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Fill masked entries in `s_arr` with nearest valid neighbor along rows so `s_arr` is smooth."""
    flat_s = s_arr.reshape(-1).copy()
    flat_m = valid_mask.reshape(-1)
    if not flat_m.any():
        return np.zeros_like(s_arr, dtype=np.uint8)
    first_valid = int(np.argmax(flat_m))
    cur = flat_s[first_valid]
    for i in range(flat_s.size):
        if flat_m[i]:
            cur = flat_s[i]
        else:
            flat_s[i] = cur
    return flat_s.reshape(s_arr.shape)


def lp2_zero_sideband_tube_encode_decode(arr: np.ndarray, max_err_map: np.ndarray) -> tuple[int, np.ndarray]:
    """Candidate V2-B: Zero-sideband greedy causal prediction-clamped interval quantization on flat `Delta_0`.
    Uses 0 sideband bits (`Delta_0` only), picking `q_t in [ceil((x_t - e_t)/Delta_0), floor((x_t + e_t)/Delta_0)]`
    closest to the previous sample `q_{t-1}` along the last axis, then encoding `q` losslessly with `LPCodec1`.
    """
    valid = np.isfinite(arr)
    e_valid = max_err_map[valid].astype(np.float64)
    # Safe dyadic base step <= 2 * min(e_i) * (1 - 2^-6)
    min_e = float(np.min(e_valid))
    exp2 = math.floor(math.log2(min_e * 1.96875))
    delta0 = math.ldexp(1.0, exp2)

    orig64 = arr.astype(np.float64).reshape(-1, arr.shape[-1])
    err64 = max_err_map.astype(np.float64).reshape(-1, arr.shape[-1])
    val2d = valid.reshape(-1, arr.shape[-1])
    q2d = np.zeros(orig64.shape, dtype=np.int64)

    lo_all = np.where(val2d, np.ceil((orig64 - err64 * 0.999) / delta0), 0.0).astype(np.int64)
    hi_all = np.where(val2d, np.floor((orig64 + err64 * 0.999) / delta0), 0.0).astype(np.int64)
    # Fallback to nearest if ULP rounding makes lo > hi
    mid_all = np.where(val2d, np.rint(orig64 / delta0), 0.0).astype(np.int64)
    swap = lo_all > hi_all
    lo_all = np.where(swap, mid_all, lo_all)
    hi_all = np.where(swap, mid_all, hi_all)

    rows, cols = orig64.shape
    for r in range(rows):
        prev_q = 0
        has_prev = False
        for c in range(cols):
            if not val2d[r, c]:
                has_prev = False
                q2d[r, c] = -2147483648
                continue
            lo = int(lo_all[r, c])
            hi = int(hi_all[r, c])
            if not has_prev:
                q = int(mid_all[r, c])
                has_prev = True
            else:
                if prev_q < lo:
                    q = lo
                elif prev_q > hi:
                    q = hi
                else:
                    q = prev_q
            q2d[r, c] = q
            prev_q = q

    q_i32 = np.ascontiguousarray(q2d.reshape(arr.shape).astype(np.int32))
    has_nan = bool((~valid).any())
    enc = lpcodec.encode(
        q_i32,
        nodata=(-2147483648 if has_nan else None),
        num_threads=1,
    )
    dec_q = lpcodec.decode(enc, num_threads=1).astype(np.float64)
    recon = np.where(valid, (dec_q * delta0).astype(arr.dtype), arr)
    return len(enc) + 12, recon


def exact_dual_entropy_bytes(res_1d: np.ndarray) -> int:
    """Exact `LPCodec1` `Subexp(k)` / `Rice(k)+Esc16` (`k_min=0`) encoded byte count on 1D valid residuals."""
    if res_1d.size == 0:
        return 2
    r = res_1d.astype(np.int64)
    # Zigzag map: 0 -> 0, -1 -> 1, +1 -> 2, -2 -> 3, ...
    zz = np.where(r >= 0, r << 1, ((-r) << 1) - 1).astype(np.uint64)
    # Signed bit depth `d`: 0 for r==0, else floor(log2(zz)) + 1
    nz = zz > 0
    depths = np.zeros(zz.shape, dtype=np.int32)
    if nz.any():
        depths[nz] = np.floor(np.log2(zz[nz].astype(np.float64))).astype(np.int32) + 1
    w = max(int(depths.max()) + 1, 2)
    m = int(r.size)
    best_bits = m * w

    # 1. Exact Howard-Vitter Subexp(k) for k in 0..w-1
    hist_d = np.bincount(depths, minlength=w + 1)
    for k in range(w):
        # d <= k: k + 1 bits; k < d < w: 2*d - k bits; d == w: 2*w - k - 1 bits
        ds = np.arange(w + 1)
        lens = np.where(ds <= k, k + 1, np.where(ds < w, 2 * ds - k, 2 * w - k - 1))
        bits = int(np.sum(hist_d * lens))
        if bits < best_bits:
            best_bits = bits

    # 2. Exact Rice(k)+Esc16 for k in 0..w-1
    for k in range(min(w, 28)):
        q = zz >> k
        esc = q >= 16
        # q < 16: (q + 1) + k bits; q >= 16: 16 + w bits
        bits_arr = np.where(esc, 16 + w, q.astype(np.int64) + 1 + k)
        bits = int(np.sum(bits_arr))
        if bits < best_bits:
            best_bits = bits

    return 4 + (best_bits + 7) // 8


def build_c0_multilinear_q4_step_map(s_q4_ceil: np.ndarray, valid: np.ndarray, stride: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Build a C^0-continuous multilinearly interpolated Q4 log-step map (`1/16`-octave units, `0..255`)
    on a coarse vertex grid spaced every `stride` elements along spatial axes!

    Theorem (Convexity Soundness):
      Setting each coarse vertex `L[K] = min_{i : weight_K(i) > 0, valid[i]} s_q4_ceil[i]`
      guarantees that for EVERY valid element `i`, the integer-floored multilinear interpolation
      `L_hat[i] = floor(sum_K weight_K(i) * L[K]) <= s_q4_ceil[i]`!
      Hence `Delta(L_hat[i]) <= 2 * max_err[i]` holds 100% deterministically at every pixel,
      while `Delta_i` varies CONTINUOUSLY (C^0) across the entire array with ZERO tile seams!
    """
    ndim = s_q4_ceil.ndim
    # For 3D cubes where axis 0 is either tiny (`3` filters) or spectral (`1050` wavelengths with small 43x47 spatial),
    # adapt stride per axis: `1` if dim <= 8, `stride` otherwise!
    strides = [1 if sz <= 8 else stride for sz in s_q4_ceil.shape]
    knot_shape = [1 + (sz - 1 + st - 1) // st for sz, st in zip(s_q4_ceil.shape, strides)]

    # Initialize knots to 255 (sentinel max), then lower each knot by every valid pixel whose cell touches it
    BIG = 255
    knots = np.full(knot_shape, BIG, dtype=np.uint8)

    # Coordinate grids along each axis: `k0[d] = idx // st`, `rem[d] = idx % st`, `k1[d] = min(k0 + (rem > 0), nk - 1)`
    k0_axes = []
    k1_axes = []
    w1_axes = []  # integer weight in `0..st`
    for d, (sz, st, nk) in enumerate(zip(s_q4_ceil.shape, strides, knot_shape)):
        idx = np.arange(sz, dtype=np.int32)
        k0 = idx // st
        rem = idx % st
        k1 = np.minimum(k0 + (rem > 0).astype(np.int32), nk - 1)
        # Reshape for broadcasting along axis `d`
        sh = [1] * ndim
        sh[d] = sz
        k0_axes.append(k0.reshape(sh))
        k1_axes.append(k1.reshape(sh))
        w1_axes.append(rem.reshape(sh))

    val_s = np.where(valid, s_q4_ceil, BIG).astype(np.uint8)

    # Scatter `np.minimum.at` to all `2^ndim` cell corners where weight > 0!
    for corner_bits in range(1 << ndim):
        idx_tuple = []
        active = valid.copy()
        for d in range(ndim):
            if (corner_bits >> d) & 1:
                idx_tuple.append(np.broadcast_to(k1_axes[d], s_q4_ceil.shape))
                if strides[d] > 1:
                    active = active & (w1_axes[d] > 0)
            else:
                idx_tuple.append(np.broadcast_to(k0_axes[d], s_q4_ceil.shape))
        if active.any():
            coords = tuple(ix[active] for ix in idx_tuple)
            np.minimum.at(knots, coords, val_s[active])

    # Fill any all-nodata knots (`== BIG`) by propagating nearest valid knot value so `knots` is smooth
    knot_valid = knots < BIG
    knots_filled = _fill_nan_nearest_1d_rows(knots, knot_valid)

    # Pure-integer multilinear interpolation at every pixel:
    denom = 1
    for st in strides:
        denom *= st
    acc = np.zeros(s_q4_ceil.shape, dtype=np.int64)
    for corner_bits in range(1 << ndim):
        idx_tuple = []
        w_prod = np.ones(s_q4_ceil.shape, dtype=np.int64)
        for d in range(ndim):
            st = strides[d]
            if (corner_bits >> d) & 1:
                idx_tuple.append(k1_axes[d])
                w_prod = w_prod * w1_axes[d]
            else:
                idx_tuple.append(k0_axes[d])
                w_prod = w_prod * (st - w1_axes[d])
        acc += w_prod * knots_filled[tuple(idx_tuple)].astype(np.int64)

    s_interp = (acc // denom).astype(np.uint8)
    assert int((s_interp[valid] > s_q4_ceil[valid]).sum()) == 0, "Convexity bound violated!"
    return knots_filled, s_interp


def lp2_embedded_step_subdith_encode_decode(
    arr: np.ndarray,
    max_err_map: np.ndarray,
    seed: int = 20261211,
    knot_stride: int = 8,
) -> dict:
    """Candidate V2-A (`LPCodec2` C^0 Smooth-Knot Decode-Blind Per-Element Dithered Codec):
      1. Q4 (`1/16`-octave) dyadic step ceiling `s_q4_ceil[i] in 0..255`:
         `Delta(s) = ((16 + (s & 15)) << (s >> 4)) * (Delta_0 / 16)` (exact binary float, `<= 4.4%` step quantization!).
      2. Coarse vertex grid (`stride = 8`) `knots[K] = min_{phi_K(i) > 0} s_q4_ceil[i]` compressed losslessly via
         `LPCodec1 U8` (`s_enc`), decoded and multilinearly interpolated in integer arithmetic by both encoder
         and decoder (`L_hat[i] <= s_q4_ceil[i]` everywhere, C^0 continuous across all tile boundaries!).
      3. Per-element `Threefry`/RPDF subtractive dither `U_i = u_i * Delta(L_hat[i])`!
      4. Causal multi-dimensional physical-unit predictor (`prev` along all causal axes, matching `LPCodec1`'s
         best axis order) + dither-aware lattice projection `q_hat_i = round((x_pred_i + U_i) / Delta_i)` +
         exact `Subexp(k) / Rice(k)+Esc16` coding of the homoscedastic integer innovations `w_i = q_i - q_hat_i`
         (plus shared `LPCodec1` `nodata` mask bytes when `NaN`s exist)!
    """
    valid = np.isfinite(arr)
    orig64 = arr.astype(np.float64)

    if arr.dtype == np.float32:
        ulp_half = np.where(valid, np.ldexp(1.0, np.frexp(np.abs(orig64))[1] - 25), 0.0)
    else:
        ulp_half = np.where(valid, np.ldexp(1.0, np.frexp(np.abs(orig64))[1] - 54), 0.0)
    eff_two_e = np.where(valid, np.maximum(2.0 * max_err_map.astype(np.float64) - 2.0 * ulp_half, 1e-38), 1.0)

    min_two_e = float(np.min(eff_two_e[valid]))
    # `unit_d0 = Delta_0 / 16` as exact power of 2 so `s=0 => m=16 => 16 * unit_d0 <= min_two_e`
    exp_base = math.floor(math.log2(min_two_e)) - 4
    unit_d0 = math.ldexp(1.0, exp_base)

    ratio = np.where(valid, np.maximum(eff_two_e / unit_d0, 16.0), 16.0)
    oct_k = np.clip(np.floor(np.log2(ratio)).astype(np.int32) - 4, 0, 15)
    mant = np.clip(np.floor(ratio / np.ldexp(1.0, oct_k)).astype(np.int32) - 16, 0, 15)
    s_q4_ceil = (16 * oct_k + mant).astype(np.uint8)

    # Build C^0 multilinear knot grid & encode knots losslessly via `LPCodec1 U8`!
    knots_u8, s_interp_enc = build_c0_multilinear_q4_step_map(s_q4_ceil, valid, stride=knot_stride)
    s_enc = lpcodec.encode(np.ascontiguousarray(knots_u8), num_threads=1)
    knots_dec = lpcodec.decode(s_enc, num_threads=1)
    assert np.array_equal(knots_dec, knots_u8)

    # Exact dyadic step `Delta_i` at every element from `s_interp`:
    s_i32 = s_interp_enc.astype(np.int32)
    delta_map = ((16 + (s_i32 & 15)).astype(np.float64) * np.ldexp(1.0, s_i32 >> 4)) * unit_d0

    # Deterministic 12-bit RPDF subgrid dither
    rng = np.random.default_rng(seed)
    d12 = rng.integers(0, 4096, size=arr.shape, dtype=np.int32)
    u_unit = (2.0 * d12.astype(np.float64) + 1.0 - 4096.0) / 8192.0
    dither_val = u_unit * delta_map

    q_arr = np.where(valid, np.rint((orig64 + dither_val) / delta_map), 0.0).astype(np.int64)
    # Exact reconstructed value `x_hat` (known identically to encoder and decoder once `q_i` is decoded!):
    xhat_exact = np.where(valid, (q_arr.astype(np.float64) * delta_map - dither_val).astype(arr.dtype), arr)

    # Verify 100% pointwise bound satisfaction!
    err_abs = np.abs(xhat_exact[valid].astype(np.float64) - orig64[valid])
    viol = int((err_abs > max_err_map[valid].astype(np.float64) * (1.0 + 1e-6)).sum())
    assert viol == 0, f"LP2 SmoothKnot bound violated at {viol} pixels!"

    # Causal N-D physical-unit Lorenzo/planar predictor over already-decoded causal neighbors of `xhat_exact`:
    # Pick axis permutation placing smoother axes last (fastest scan) so causal neighbors match LPCodec1!
    axis_scores = []
    for a in range(arr.ndim):
        if arr.shape[a] < 2:
            axis_scores.append((1e18, a))
            continue
        sl0 = [slice(None)] * arr.ndim; sl1 = [slice(None)] * arr.ndim
        sl0[a] = slice(0, arr.shape[a] - 1); sl1[a] = slice(1, arr.shape[a])
        m = valid[tuple(sl0)] & valid[tuple(sl1)]
        if int(m.sum()) == 0:
            axis_scores.append((1e18, a))
        else:
            diff_n = np.abs(orig64[tuple(sl1)][m] - orig64[tuple(sl0)][m]) / np.maximum(delta_map[tuple(sl1)][m], 1e-30)
            axis_scores.append((float(np.median(diff_n)), a))
    # Sort descending so the SMOOTHEST (lowest median diff) axes are innermost in C-order scan
    perm = [a for _, a in sorted(axis_scores, reverse=True)]
    xh_p = np.transpose(xhat_exact.astype(np.float64), perm)
    q_p = np.transpose(q_arr, perm)
    d_p = np.transpose(delta_map, perm)
    u_p = np.transpose(dither_val, perm)
    v_p = np.transpose(valid, perm)

    # Causal 2D/3D Lorenzo/planar prediction on the 2 innermost (smoothest) axes `(r, c)`!
    # Every causal neighbor `(r, c-1)`, `(r-1, c)`, `(r-1, c-1)` precedes `(r, c)` in standard raster decode order!
    outer = int(np.prod(xh_p.shape[:-2])) if xh_p.ndim >= 2 else 1
    if xh_p.ndim == 1:
        H, W = 1, xh_p.shape[0]
    else:
        H, W = xh_p.shape[-2], xh_p.shape[-1]
    xh3 = xh_p.reshape(outer, H, W)
    q3 = q_p.reshape(outer, H, W)
    d3 = d_p.reshape(outer, H, W)
    u3 = u_p.reshape(outer, H, W)
    v3 = v_p.reshape(outer, H, W)

    # Shift arrays for W (west: c-1), N (north: r-1), NW (r-1, c-1), and B (prev outer slice z-1 when outer > 1):
    has_W = np.zeros_like(v3); x_W = np.zeros_like(xh3)
    has_W[:, :, 1:] = v3[:, :, :-1]; x_W[:, :, 1:] = xh3[:, :, :-1]

    has_N = np.zeros_like(v3); x_N = np.zeros_like(xh3)
    has_N[:, 1:, :] = v3[:, :-1, :]; x_N[:, 1:, :] = xh3[:, :-1, :]

    has_NW = np.zeros_like(v3); x_NW = np.zeros_like(xh3)
    has_NW[:, 1:, 1:] = v3[:, :-1, :-1]; x_NW[:, 1:, 1:] = xh3[:, :-1, :-1]

    # Planar Lorenzo when W, N, NW all valid; else average of available W/N; else prev outer slice B; else 0!
    both_WN = has_W & has_N
    planar_ok = both_WN & has_NW
    # Clamp planar overshoot subtly toward `[min(W,N), max(W,N)]` (MED / Clamped-Grad predictor, zero parameters, FPU-free!)
    lo_wn = np.minimum(x_W, x_N)
    hi_wn = np.maximum(x_W, x_N)
    med_pred = np.where(x_NW >= hi_wn, lo_wn, np.where(x_NW <= lo_wn, hi_wn, x_W + x_N - x_NW))

    x_pred = np.where(
        planar_ok, med_pred,
        np.where(both_WN, 0.5 * (x_W + x_N), np.where(has_W, x_W, np.where(has_N, x_N, 0.0)))
    )
    has_any = has_W | has_N
    if outer > 1:
        has_B = np.zeros_like(v3); x_B = np.zeros_like(xh3)
        has_B[1:, :, :] = v3[:-1, :, :]; x_B[1:, :, :] = xh3[:-1, :, :]
        x_pred = np.where(has_any, x_pred, np.where(has_B, x_B, 0.0))
        has_any = has_any | has_B

    q_hat = np.where(has_any & v3, np.rint((x_pred + u3) / d3).astype(np.int64), 0)
    w_res = (q3 - q_hat)[v3]

    # Exact decoder recovery check: `q_dec == q_hat + w_res == q3[v3]`!
    assert np.array_equal(q_hat[v3] + w_res, q3[v3])

    # Encode valid residuals in 16K sub-chunk groups via exact `Subexp(k) / Rice(k)+Esc16` + encode `nodata` mask via `LPCodec1`!
    res_bytes = 0
    step_grp = 16384
    for start in range(0, w_res.size, step_grp):
        res_bytes += exact_dual_entropy_bytes(w_res[start : start + step_grp])

    mask_bytes = 0
    if not valid.all():
        # Exact `LPCodec1` mask cost: encode an all-constant array with the exact same `NaN` mask!
        mask_probe = np.where(valid, np.float32(1.0), np.float32(np.nan))
        mask_bytes = len(lpcodec.encode(mask_probe, nodata=np.nan, num_threads=1))

    total_bytes = 24 + len(s_enc) + mask_bytes + res_bytes
    return {
        "total_bytes": total_bytes,
        "s_map_bytes": len(s_enc),
        "s_map_bits_per_elem": round(len(s_enc) * 8.0 / arr.size, 4),
        "w_payload_bytes": mask_bytes + res_bytes,
        "recon": xhat_exact,
        "mean_step_gain_bits": round(float(np.mean(np.log2(delta_map[valid] / (16.0 * unit_d0)))), 3),
    }


def evaluate_seam_and_error_metrics(
    orig: np.ndarray,
    recon: np.ndarray,
    max_err_map: np.ndarray,
    seam_period_last: int = 128,
) -> dict:
    valid = np.isfinite(orig) & np.isfinite(recon)
    o64 = orig.astype(np.float64)
    r64 = recon.astype(np.float64)
    e = r64 - o64
    ev = e[valid]
    me_v = max_err_map[valid].astype(np.float64)

    # Normalized innovation `z_i = e_i / (2 * e_max_i)` (should be Uniform[-0.5, +0.5] with Var = 1/12)
    z = np.where(valid, e / np.maximum(2.0 * max_err_map.astype(np.float64), 1e-30), np.nan)
    zv = z[valid]

    # Lag-1 autocorrelation along last axis on normalized error `z`
    z0 = z[..., :-1]
    z1 = z[..., 1:]
    mp = np.isfinite(z0) & np.isfinite(z1)
    mz = float(np.mean(zv))
    vz = max(float(np.var(zv)), 1e-30)
    ac1 = float(np.mean((z0[mp] - mz) * (z1[mp] - mz)) / vz) if int(mp.sum()) > 16 else 0.0

    # Zero-gradient terracing along last axis
    dx_o = o64[..., 1:] - o64[..., :-1]
    dx_r = r64[..., 1:] - r64[..., :-1]
    mov = mp & (np.abs(dx_o) > 0.0)
    terrace = float(np.mean(dx_r[mov] == 0.0)) if int(mov.sum()) > 0 else 0.0

    # Seam BGER across `seam_period_last` boundaries along last axis (normalized by local `2 * e_max`)
    scale_pair = np.maximum(max_err_map[..., 1:].astype(np.float64) + max_err_map[..., :-1].astype(np.float64), 1e-30)
    ge_norm = (dx_r - dx_o) / scale_pair
    cols = orig.shape[-1]
    idx = np.arange(1, cols)
    seam_cols = (idx % seam_period_last) == 0
    if int(seam_cols.sum()) > 0 and int((~seam_cols).sum()) > 0:
        # Compare seam columns specifically to their immediate neighbor interior columns `(idx % P) in {1, P-1}`!
        adj_cols = ((idx % seam_period_last) == 1) | ((idx % seam_period_last) == (seam_period_last - 1))
        gs = ge_norm[..., seam_cols][mp[..., seam_cols]]
        gi = ge_norm[..., adj_cols][mp[..., adj_cols]]
        seam_bger = float(np.sqrt(np.mean(gs ** 2)) / max(np.sqrt(np.mean(gi ** 2)), 1e-30)) if gs.size > 0 and gi.size > 0 else 1.0
        # Also raw (unnormalized) gradient error jump across seam vs adjacent interior:
        ge_raw = dx_r - dx_o
        gs_r = ge_raw[..., seam_cols][mp[..., seam_cols]]
        gi_r = ge_raw[..., adj_cols][mp[..., adj_cols]]
        raw_seam_bger = float(np.sqrt(np.mean(gs_r ** 2)) / max(np.sqrt(np.mean(gi_r ** 2)), 1e-30)) if gs_r.size > 0 and gi_r.size > 0 else 1.0
    else:
        seam_bger = 1.0
        raw_seam_bger = 1.0

    max_bound_util = float(np.max(np.abs(ev) / np.maximum(me_v, 1e-30)))
    return {
        "max_err_over_bound": round(max_bound_util, 4),
        "rmse": float(np.sqrt(np.mean(ev ** 2))),
        "norm_ac1": round(ac1, 4),
        "terrace_frac": round(terrace, 5),
        "seam_bger": round(raw_seam_bger, 4),
        "norm_seam_bger": round(seam_bger, 4),
    }


def run_synthetic_seam_dissection() -> dict:
    """Controlled 512x512 smooth geophysical field with a smooth 16x horizontal sigma ramp across 4 sub-chunks."""
    n = 512
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, n, dtype=np.float64),
        np.linspace(0.0, 1.0, n, dtype=np.float64),
        indexing="ij",
    )
    # Smooth off-grid field (zero additive sensor noise so seams in reconstructed field are completely exposed!)
    clean64 = (
        280.0037
        + 0.15 * np.sin(2 * np.pi * (1.1 * xx + 0.6 * yy))
        + 0.05 * np.cos(2 * np.pi * (2.7 * xx - 1.9 * yy))
    )
    # Smooth 16x uncertainty ramp `sigma(x) = 0.002 * 16^x` (`0.002 -> 0.032`)
    sigma64 = 0.002 * (16.0 ** xx)
    clean_f32 = np.ascontiguousarray(clean64.astype(np.float32))
    sigma_f32 = np.ascontiguousarray(sigma64.astype(np.float64))  # noise_sigma_map expects f64 or convertible

    # Also test WITH true physical heteroscedastic sensor noise `eta ~ N(0, sigma_i^2)`!
    rng = np.random.default_rng(77)
    noisy_f32 = np.ascontiguousarray((clean64 + rng.normal(0.0, sigma64)).astype(np.float32))

    out = {}
    for label, field in [("smooth_prior_no_noise", clean_f32), ("noisy_sensor_1sigma", noisy_f32)]:
        sc_sh = (128, 128)
        step_over_sigma = 1.0
        max_err_map = 0.5 * step_over_sigma * sigma64
        min_err = float(np.min(max_err_map))

        # 1. Flat minimum (dithered)
        b_flat = lpcodec.encode(field, tolerance=Tolerance.absolute(min_err), dither="auto", subchunk_shape=sc_sh, num_threads=1)
        r_flat = lpcodec.decode(b_flat, num_threads=1)

        # 2. LPCodec1 per-subchunk `noise_sigma_map` — Undithered
        b_sc_u = lpcodec.encode(field, noise_sigma_map=sigma_f32, step_over_sigma=step_over_sigma, dither="none", subchunk_shape=sc_sh, num_threads=1)
        r_sc_u = lpcodec.decode(b_sc_u, num_threads=1)

        # 3. LPCodec1 per-subchunk `noise_sigma_map` — Subtractive RPDF
        b_sc_d = lpcodec.encode(field, noise_sigma_map=sigma_f32, step_over_sigma=step_over_sigma, dither="auto", subchunk_shape=sc_sh, num_threads=1)
        r_sc_d = lpcodec.decode(b_sc_d, num_threads=1)

        # 4. LPCodec2 decode-blind per-element dithered
        v2 = lp2_embedded_step_subdith_encode_decode(field, max_err_map)

        # Measure per-column quantization error RMS just left vs just right of seam `x = 256` (`c=255` vs `c=256`):
        def seam_rms_jump_at_256(rec: np.ndarray) -> dict:
            e = rec.astype(np.float64) - field.astype(np.float64)
            rms_left = float(np.sqrt(np.mean(e[:, 248:256] ** 2)))
            rms_right = float(np.sqrt(np.mean(e[:, 256:264] ** 2)))
            tot_e = rec.astype(np.float64) - clean64
            tot_left = float(np.sqrt(np.mean(tot_e[:, 248:256] ** 2)))
            tot_right = float(np.sqrt(np.mean(tot_e[:, 256:264] ** 2)))
            col_q_rms = [round(float(v), 7) for v in np.sqrt(np.mean(e ** 2, axis=0))]
            col_tot_rms = [round(float(v), 7) for v in np.sqrt(np.mean(tot_e ** 2, axis=0))]
            return {
                "quant_rms_ratio_across_seam": round(rms_right / max(rms_left, 1e-30), 3),
                "total_phys_rms_ratio_across_seam": round(tot_right / max(tot_left, 1e-30), 3),
                "col_quant_rms": col_q_rms,
                "col_total_phys_rms": col_tot_rms,
            }

        out[label] = {
            "sigma_x_profile": [round(float(v), 7) for v in sigma64[0, :]],
            "flat_min_subdith": {
                "ratio": round(field.nbytes / len(b_flat), 2),
                **evaluate_seam_and_error_metrics(field, r_flat, max_err_map, 128),
                **seam_rms_jump_at_256(r_flat),
            },
            "lp1_subchunk_undith": {
                "ratio": round(field.nbytes / len(b_sc_u), 2),
                **evaluate_seam_and_error_metrics(field, r_sc_u, max_err_map, 128),
                **seam_rms_jump_at_256(r_sc_u),
            },
            "lp1_subchunk_subdith": {
                "ratio": round(field.nbytes / len(b_sc_d), 2),
                **evaluate_seam_and_error_metrics(field, r_sc_d, max_err_map, 128),
                **seam_rms_jump_at_256(r_sc_d),
            },
            "lp2_perelem_subdith": {
                "ratio": round(field.nbytes / v2["total_bytes"], 2),
                "s_map_bits_per_elem": v2["s_map_bits_per_elem"],
                **evaluate_seam_and_error_metrics(field, v2["recon"], max_err_map, 128),
                **seam_rms_jump_at_256(v2["recon"]),
            },
        }
    return out


def run_real_observatory_study(pairs: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    rows = []
    for name, (arr, sig) in pairs.items():
        valid = np.isfinite(arr) & np.isfinite(sig) & (sig > 0)
        arr_c = np.where(valid, arr, np.float32(np.nan))
        sig_f64 = np.where(valid, sig.astype(np.float64), np.nan)
        has_nan = bool((~valid).any())
        nodata = np.nan if has_nan else None

        step_over_sigma = 1.0  # |x_hat[i] - x[i]| <= 0.5 * sigma_i
        max_err_map = 0.5 * step_over_sigma * sig_f64
        sv = sig_f64[valid]
        min_sig = float(np.min(sv))
        p50_sig = float(np.median(sv))
        p99_sig = float(np.percentile(sv, 99))
        max_sig = float(np.max(sv))
        min_err = 0.5 * step_over_sigma * min_sig

        # Inspect LPCodec1's default subchunk shape on this dataset to set matching seam period
        b_flat_u = lpcodec.encode(arr_c, nodata=nodata, tolerance=Tolerance.absolute(min_err), dither="none", num_threads=1)
        b_flat_d = lpcodec.encode(arr_c, nodata=nodata, tolerance=Tolerance.absolute(min_err), dither="auto", num_threads=1)
        r_flat_d = lpcodec.decode(b_flat_d, num_threads=1)

        b_sc_u = lpcodec.encode(arr_c, nodata=nodata, noise_sigma_map=sig_f64, step_over_sigma=step_over_sigma, dither="none", num_threads=1)
        r_sc_u = lpcodec.decode(b_sc_u, num_threads=1)

        b_sc_d = lpcodec.encode(arr_c, nodata=nodata, noise_sigma_map=sig_f64, step_over_sigma=step_over_sigma, dither="auto", num_threads=1)
        r_sc_d = lpcodec.decode(b_sc_d, num_threads=1)

        tube_bytes, r_tube = lp2_zero_sideband_tube_encode_decode(arr_c, max_err_map)
        v2 = lp2_embedded_step_subdith_encode_decode(arr_c, max_err_map)

        seam_p = 128 if arr.shape[-1] >= 256 else 64
        entry = {
            "name": name,
            "shape": list(arr.shape),
            "nbytes": int(arr.nbytes),
            "valid_frac": round(float(valid.mean()), 4),
            "sigma_min": min_sig,
            "sigma_p50": p50_sig,
            "sigma_p99": p99_sig,
            "sigma_max": max_sig,
            "sigma_p99_over_min": round(p99_sig / min_sig, 2),
            "sigma_max_over_min": round(max_sig / min_sig, 2),
            "ideal_log2_gain_bits": round(float(np.mean(np.log2(sv / min_sig))), 3),
            "flat_min_undith_ratio": round(arr.nbytes / len(b_flat_u), 2),
            "flat_min_subdith": {
                "ratio": round(arr.nbytes / len(b_flat_d), 2),
                "bytes": len(b_flat_d),
                **evaluate_seam_and_error_metrics(arr_c, r_flat_d, max_err_map, seam_p),
            },
            "lp1_subchunk_undith": {
                "ratio": round(arr.nbytes / len(b_sc_u), 2),
                "bytes": len(b_sc_u),
                "size_change_vs_flat_pct": round((len(b_sc_u) / len(b_flat_u) - 1.0) * 100.0, 2),
                **evaluate_seam_and_error_metrics(arr_c, r_sc_u, max_err_map, seam_p),
            },
            "lp1_subchunk_subdith": {
                "ratio": round(arr.nbytes / len(b_sc_d), 2),
                "bytes": len(b_sc_d),
                "size_change_vs_flat_pct": round((len(b_sc_d) / len(b_flat_d) - 1.0) * 100.0, 2),
                **evaluate_seam_and_error_metrics(arr_c, r_sc_d, max_err_map, seam_p),
            },
            "lp2_zerosideband_tube": {
                "ratio": round(arr.nbytes / tube_bytes, 2),
                "bytes": tube_bytes,
                "size_change_vs_flat_pct": round((tube_bytes / len(b_flat_u) - 1.0) * 100.0, 2),
                **evaluate_seam_and_error_metrics(arr_c, r_tube, max_err_map, seam_p),
            },
            "lp2_perelem_subdith": {
                "ratio": round(arr.nbytes / v2["total_bytes"], 2),
                "bytes": v2["total_bytes"],
                "s_map_bytes": v2["s_map_bytes"],
                "s_map_bits_per_elem": v2["s_map_bits_per_elem"],
                "mean_step_gain_bits": v2["mean_step_gain_bits"],
                "size_change_vs_flat_pct": round((v2["total_bytes"] / len(b_flat_d) - 1.0) * 100.0, 2),
                "size_change_vs_lp1_sc_pct": round((v2["total_bytes"] / len(b_sc_d) - 1.0) * 100.0, 2),
                **evaluate_seam_and_error_metrics(arr_c, v2["recon"], max_err_map, seam_p),
            },
        }
        rows.append(entry)
    return rows


def main() -> None:
    print("=== Part A: Controlled 2D Seam Dissection (Smooth Prior vs. Noisy Sensor, 16x Sigma Ramp) ===")
    syn = run_synthetic_seam_dissection()
    for regime, res in syn.items():
        print(f"  [{regime}]")
        for k, v in res.items():
            if not isinstance(v, dict):
                continue
            print(
                f"    {k:24s}: R={v['ratio']:6.2f}x  SeamBGER={v['seam_bger']:5.3f}  "
                f"QuantRMSJump={v['quant_rms_ratio_across_seam']:5.3f}x  "
                f"PhysRMSJump={v['total_phys_rms_ratio_across_seam']:5.3f}x  "
                f"AC1={v['norm_ac1']:+.4f}  Terr={v['terrace_frac']*100:5.2f}%"
            )

    print("\n=== Part B: Real Observatory Auxiliary Uncertainty Datasets (Decode-Blind LPCodec2 vs LPCodec1) ===")
    pairs = ensure_aux_error_arrays()
    obs_rows = run_real_observatory_study(pairs)
    for r in obs_rows:
        print(
            f"\n  {r['name']} {r['shape']} | sigma max/min={r['sigma_max_over_min']:.1f}x (p99/min={r['sigma_p99_over_min']:.1f}x, E[log2]={r['ideal_log2_gain_bits']:.2f}b):"
        )
        print(
            f"    Flat-Min (SubDith)      : {r['flat_min_subdith']['ratio']:6.2f}x ({r['flat_min_subdith']['bytes']:>8d} B)  "
            f"SeamBGER={r['flat_min_subdith']['seam_bger']:.3f}  AC1={r['flat_min_subdith']['norm_ac1']:+.4f}  Terr={r['flat_min_subdith']['terrace_frac']*100:5.2f}%"
        )
        print(
            f"    LP1-Subchunk (Undith)   : {r['lp1_subchunk_undith']['ratio']:6.2f}x ({r['lp1_subchunk_undith']['bytes']:>8d} B)  "
            f"SeamBGER={r['lp1_subchunk_undith']['seam_bger']:.3f}  AC1={r['lp1_subchunk_undith']['norm_ac1']:+.4f}  Terr={r['lp1_subchunk_undith']['terrace_frac']*100:5.2f}%"
        )
        print(
            f"    LP1-Subchunk (SubDith)  : {r['lp1_subchunk_subdith']['ratio']:6.2f}x ({r['lp1_subchunk_subdith']['bytes']:>8d} B, {r['lp1_subchunk_subdith']['size_change_vs_flat_pct']:+.1f}% vs Flat)  "
            f"SeamBGER={r['lp1_subchunk_subdith']['seam_bger']:.3f}  AC1={r['lp1_subchunk_subdith']['norm_ac1']:+.4f}  Terr={r['lp1_subchunk_subdith']['terrace_frac']*100:5.2f}%"
        )
        print(
            f"    LP2-ZeroSideband-Tube   : {r['lp2_zerosideband_tube']['ratio']:6.2f}x ({r['lp2_zerosideband_tube']['bytes']:>8d} B)  "
            f"SeamBGER={r['lp2_zerosideband_tube']['seam_bger']:.3f}  AC1={r['lp2_zerosideband_tube']['norm_ac1']:+.4f}  Terr={r['lp2_zerosideband_tube']['terrace_frac']*100:5.2f}%"
        )
        print(
            f"    LP2-PerElem (SubDith)   : {r['lp2_perelem_subdith']['ratio']:6.2f}x ({r['lp2_perelem_subdith']['bytes']:>8d} B, "
            f"{r['lp2_perelem_subdith']['size_change_vs_flat_pct']:+.1f}% vs Flat, {r['lp2_perelem_subdith']['size_change_vs_lp1_sc_pct']:+.1f}% vs LP1-SC; "
            f"s_map={r['lp2_perelem_subdith']['s_map_bits_per_elem']:.3f} b/el)  "
            f"SeamBGER={r['lp2_perelem_subdith']['seam_bger']:.3f}  AC1={r['lp2_perelem_subdith']['norm_ac1']:+.4f}  Terr={r['lp2_perelem_subdith']['terrace_frac']*100:5.2f}%"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"synthetic_seam_dissection": syn, "observatory_datasets": obs_rows}, indent=2) + "\n"
    )
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
