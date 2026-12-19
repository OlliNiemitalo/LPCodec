#!/usr/bin/env python3
"""Standard-error packaging and good-practice noise estimation for the LPCodec corpus.

Every dataset in `tmp/sample_data/manifest.json` receives a `standard_error` metadata
dictionary describing the physical or empirical 1-sigma measurement standard error
`sigma` in stored array units, enabling benchmarks to target calibrated tolerances
such as `max_error = 0.25 * sigma` (step `Delta = 0.50 * sigma`, adding ~1.0% to total
root-mean-square noise), `0.50 * sigma`, and `1.00 * sigma`:

1. `companion_array`: Official per-element or broadcastable standard-error array from
   the upstream scientific archive (e.g., FITS `ERR` / `1/sqrt(IVAR)`, NetCDF
   `*_error` / `*_precision` / `ES_NEdN*`, WMAP `sigma_0 / sqrt(N_obs)`, or Cryo-EM
   gold-standard half-map local difference root-mean-square), stored in
   `tmp/sample_data/sigma/<name>_sigma.npy`.
2. `metadata_multiplicative`: Official scalar relative/decibel standard error from
   archive metadata (e.g., Cloudnet lidar `beta_error` in dB).
3. `empirical_per_slice`: Good-practice per-band / per-channel noise vector saved to
   `tmp/sample_data/sigma/<name>_sigma.npy` for multi-band cubes lacking an `ERR`
   array, using spatial-spectral cross-difference MAD on hyperspectral cubes
   (cf. Roger & Arnold 1996) and homogeneous-patch 2D Immerkaer Laplacian MAD per
   channel on multispectral / multi-channel volumes (Immerkaer 1996; Pence et al. 2009).
4. `empirical_scalar` / `empirical_multiplicative`: Good-practice scalar additive or
   relative noise floor from homogeneous-patch 2D Immerkaer Laplacian MAD, temporal
   or spectral second-difference MAD (Donoho & Johnstone 1994), outer k-space corner
   thermal MAD (Henkelman 1985), pre-echo altimeter gate MAD, or median-corrected
   Welch power spectral density in the detector sensitivity band (Abbott et al. 2020).
5. `exact_discrete`: Categorical class maps, bitmasks, exact event timestamps, and
   already bit-rounded or `int8`-quantized arrays (`sigma_scalar = 0.0`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Gaussian 75th-percentile inverse CDF: E_N(0,1)[median(|Z|)] = Phi^-1(0.75)
PHI_INV_75: float = 0.6744897501960817

EXACT_DISCRETE_DATASETS = {
    "esa_worldcover_2d": "Unordered nominal land-cover class IDs; requires exact lossless coding.",
    "hls_s30_fmask_3d": "Discrete QA/cloud bitmask flags; requires exact lossless coding.",
    "pco_airq_timestamp_1d": "Exact sensor event timestamps (`int64` ns); kept lossless.",
    "pco_airq_kafkats_1d": "Exact broker ingestion timestamps (`int64` ns); kept lossless.",
    "cmip6_ocean_thetao_bitround_4d": "Already bit-groomed to 11 mantissa bits (`min_tz = 12`).",
    "tessera_embeddings_4d": "Already quantized to `int8` feature codes (`[-127, +127]`).",
}


def _array_data_sha256(arr: np.ndarray) -> str:
    le_dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    le_arr = np.ascontiguousarray(arr, dtype=le_dt)
    return hashlib.sha256(memoryview(le_arr).cast("B")).hexdigest()


def _file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            sha.update(chunk)
    return sha.hexdigest()


def valid_mask_for(arr: np.ndarray, nodata: Any) -> np.ndarray:
    if np.issubdtype(arr.dtype, np.complexfloating):
        return np.isfinite(arr.real) & np.isfinite(arr.imag)
    if nodata == "NaN":
        return np.isfinite(arr)
    if nodata is not None:
        if np.issubdtype(arr.dtype, np.floating):
            return np.isfinite(arr) & (arr != nodata)
        return arr != nodata
    if np.issubdtype(arr.dtype, np.floating):
        return np.isfinite(arr)
    return np.ones(arr.shape, dtype=bool)


def save_sigma_array(out_dir: Path, name: str, sigma_arr: np.ndarray) -> Dict[str, Any]:
    """Save `<out_dir>/sigma/<name>_sigma.npy` as little-endian float32 and compute checksums."""
    sig_f32 = np.ascontiguousarray(sigma_arr, dtype="<f4")
    sigma_dir = out_dir / "sigma"
    sigma_dir.mkdir(parents=True, exist_ok=True)
    rel_file = f"sigma/{name}_sigma.npy"
    out_path = out_dir / rel_file
    tmp_path = out_path.with_suffix(".tmp.npy")
    np.save(tmp_path, sig_f32, allow_pickle=False)
    tmp_path.replace(out_path)

    pos = sig_f32[np.isfinite(sig_f32) & (sig_f32 > 0)]
    med = float(np.median(pos)) if pos.size else 0.0
    p10 = float(np.percentile(pos, 10)) if pos.size else 0.0
    p90 = float(np.percentile(pos, 90)) if pos.size else 0.0
    return {
        "sigma_file": rel_file,
        "sigma_dtype": "float32",
        "sigma_shape": [int(s) for s in sig_f32.shape],
        "sigma_nbytes": int(sig_f32.nbytes),
        "sigma_scalar": round(med, 8) if med >= 1e-4 else float(f"{med:.6g}"),
        "sigma_p10": round(p10, 8) if p10 >= 1e-4 else float(f"{p10:.6g}"),
        "sigma_p90": round(p90, 8) if p90 >= 1e-4 else float(f"{p90:.6g}"),
        "data_sha256": _array_data_sha256(sig_f32),
        "npy_sha256": _file_sha256(out_path),
    }


def build_companion_standard_error(
    out_dir: Path,
    *,
    name: str,
    data_arr: np.ndarray,
    nodata: Any,
    sigma_arr: np.ndarray,
    method: str,
    units_note: str,
    fill_missing_valid_with_median: bool = False,
) -> Dict[str, Any]:
    """Align, sanitize, and save an archive-provided companion standard-error array."""
    sig = np.asarray(sigma_arr, dtype=np.float32)
    bad_sig = (~np.isfinite(sig)) | (sig <= 0.0)
    sig_clean = np.where(bad_sig, np.float32(np.nan), sig)

    if sig_clean.shape == data_arr.shape:
        vm = valid_mask_for(data_arr, nodata)
        if fill_missing_valid_with_median:
            pos = sig_clean[vm & np.isfinite(sig_clean)]
            if pos.size > 0:
                med = np.float32(np.median(pos))
                sig_clean = np.where(vm & ~np.isfinite(sig_clean), med, sig_clean)
        sig_clean = np.where(vm, sig_clean, np.float32(np.nan))

    saved = save_sigma_array(out_dir, name, sig_clean)
    base_se = {
        "kind": "companion_array",
        "error_model": "additive",
        "method": method,
        "units_note": units_note,
        **saved,
    }
    return attach_vq_crossover_threshold(base_se, name=name, arr=data_arr, nodata=nodata)


def build_matryoshka_standard_error(
    out_dir: Path,
    *,
    name: str,
    data_arr: np.ndarray,
    f32_band_first: np.ndarray,
    nodata: Any,
    sigma_obs: float,
    prefix_depths: Sequence[int] = (4, 16, 32, 64, 128),
    unit_scale: float = 1.0,
    units_note: str = "LayerNorm(128) Matryoshka embedding units",
) -> Dict[str, Any]:
    """Construct an RMS-preserving Lagrangian Matryoshka-weighted per-band `sigma` map (`shape = (D, 1, 1)`).

    For nested Matryoshka prefixes `K in prefix_depths` (e.g. `{4, 16, 32, 64, 128}` in TESSERA v2 /
    `geoemb:depths`), minimizing total bitrate subject to equal-weight relative prefix squared error
    `sum_K (1 / E_K) * sum_{b < K} Delta_b^2 / 12` yields coordinate importance
    `mu_b = mean_{K > b}(1 / E_K)` and optimal error weights `m_b = (1 / sqrt(mu_b)) / RMS(1 / sqrt(mu))`
    normalized so `mean_b(m_b^2) == 1.0` (preserving the exact full-128-D RMS noise budget `sigma_obs`
    while tightening error bounds on heavily reused inner prefixes `0:4`, `4:16`, `16:32`, and `32:64`).
    """
    d_dim = int(f32_band_first.shape[1])
    depths = sorted(int(k) for k in prefix_depths if 1 <= int(k) <= d_dim)
    if not depths or depths[-1] != d_dim:
        depths.append(d_dim)

    # Empirical squared prefix norms `E_K = E[||x_{0:K}||_2^2]` across valid finite pixels (`[T, D, Y, X]`).
    sq = np.square(f32_band_first.astype(np.float64))
    valid_px = np.all(np.isfinite(sq), axis=1)
    prefix_energy: Dict[int, float] = {}
    for k in depths:
        if np.any(valid_px):
            ek = float(np.mean(np.sum(sq[:, :k, :, :], axis=1)[valid_px]))
        else:
            ek = float(k)
        prefix_energy[k] = max(ek, 1e-12)

    mu = np.zeros((d_dim,), dtype=np.float64)
    for b in range(d_dim):
        mu[b] = sum(1.0 / prefix_energy[k] for k in depths if k > b) / float(len(depths))

    inv_sqrt_mu = 1.0 / np.sqrt(np.maximum(mu, 1e-30))
    rms_norm = float(np.sqrt(np.mean(np.square(inv_sqrt_mu))))
    weights = inv_sqrt_mu / rms_norm  # exact `mean(weights**2) == 1.0`

    base_sigma_units = float(sigma_obs) / float(unit_scale)
    band_sigma = (weights * base_sigma_units).astype(np.float32)
    sig_3d = band_sigma[:, None, None]  # broadcasts onto `[time, band, y, x]`
    saved = save_sigma_array(out_dir, name, sig_3d)

    shells: List[Dict[str, Any]] = []
    prev_k = 0
    for k in depths:
        w_shell = float(np.mean(weights[prev_k:k]))
        s_shell = float(np.mean(band_sigma[prev_k:k]))
        shells.append(
            {
                "channels": f"{prev_k}:{k}",
                "prefix_k": k,
                "prefix_mean_sq_norm": round(prefix_energy[k], 4),
                "weight_vs_rms": round(w_shell, 4),
                "sigma": _fmt_scalar(s_shell),
            }
        )
        prev_k = k

    base_se: Dict[str, Any] = {
        "kind": "matryoshka_weighted",
        "error_model": "additive",
        "method": (
            f"RMS-preserving Lagrangian Matryoshka prefix weighting across K={list(depths)} "
            f"(mu_b = mean_{{K>b}}(1/E_K), sigma_b = m_b * sigma_obs with split-half revisit sigma_obs={sigma_obs:.4f})."
        ),
        "units_note": units_note,
        "sigma_rms_unweighted": _fmt_scalar(base_sigma_units),
        "matryoshka_shells": shells,
        **saved,
    }
    return attach_vq_crossover_threshold(base_se, name=name, arr=data_arr, nodata=nodata)


def immerkaer_patch_mad_2d(
    slice2d: np.ndarray,
    valid2d: np.ndarray,
    *,
    block: int = 16,
    quantile: float = 20.0,
) -> Optional[float]:
    """Immerkaer (1996) 3x3 separable 2D Laplacian MAD over homogeneous blocks (Pence et al. 2009)."""
    if slice2d.shape[0] < 3 or slice2d.shape[1] < 3:
        return None
    v = valid2d.astype(np.uint8)
    v9 = (
        v[:-2, :-2] & v[:-2, 1:-1] & v[:-2, 2:]
        & v[1:-1, :-2] & v[1:-1, 1:-1] & v[1:-1, 2:]
        & v[2:, :-2] & v[2:, 1:-1] & v[2:, 2:]
    ).astype(bool)
    if int(v9.sum()) < 16:
        return None

    x = np.where(valid2d, slice2d.astype(np.float64), 0.0)
    resp = (
        x[:-2, :-2] - 2.0 * x[:-2, 1:-1] + x[:-2, 2:]
        - 2.0 * x[1:-1, :-2] + 4.0 * x[1:-1, 1:-1] - 2.0 * x[1:-1, 2:]
        + x[2:, :-2] - 2.0 * x[2:, 1:-1] + x[2:, 2:]
    )
    denom = 6.0 * PHI_INV_75
    h, w = resp.shape
    block_sigs: List[float] = []
    for y0 in range(0, h, block):
        for x0 in range(0, w, block):
            bm = v9[y0 : y0 + block, x0 : x0 + block]
            if int(bm.sum()) < 16:
                continue
            raw_patch = x[y0 + 1 : y0 + 1 + bm.shape[0], x0 + 1 : x0 + 1 + bm.shape[1]][bm]
            if float(np.ptp(raw_patch)) == 0.0:
                continue
            bvals = np.abs(resp[y0 : y0 + block, x0 : x0 + block][bm])
            bs = float(np.median(bvals)) / denom
            if bs > 0.0:
                block_sigs.append(bs)

    if block_sigs:
        return float(np.percentile(block_sigs, quantile))
    all_vals = np.abs(resp[v9])
    nz = all_vals[all_vals > 0.0]
    if nz.size == 0:
        return None
    return float(np.median(all_vals)) / denom


def _estimate_stack_immerkaer(
    arr: np.ndarray, valid: np.ndarray, ax_y: int, ax_x: int, *, quantile: float = 20.0
) -> float:
    perm = [i for i in range(arr.ndim) if i not in (ax_y, ax_x)] + [ax_y, ax_x]
    st = arr.transpose(perm).reshape(-1, arr.shape[ax_y], arr.shape[ax_x])
    mv = valid.transpose(perm).reshape(-1, arr.shape[ax_y], arr.shape[ax_x])
    step = max(1, len(st) // 32)
    vals: List[float] = []
    for k in range(0, len(st), step):
        est = immerkaer_patch_mad_2d(st[k], mv[k], quantile=quantile)
        if est is not None and est > 0.0:
            vals.append(est)
    return float(np.median(vals)) if vals else 0.0


def _diff_window_mad_1d(
    x1d: np.ndarray, valid1d: np.ndarray, *, window: int = 256, quantile: float = 25.0
) -> float:
    """1D 2nd/3rd-order finite-difference MAD over homogeneous windows (Rice 1984; Donoho & Johnstone 1994)."""
    x = np.where(valid1d, x1d.astype(np.float64), 0.0)
    m2 = valid1d[:-2] & valid1d[1:-1] & valid1d[2:]
    m3 = valid1d[:-3] & valid1d[1:-2] & valid1d[2:-1] & valid1d[3:]
    if int(m2.sum()) < 8:
        return 0.0
    d2 = np.abs(x[2:] - 2.0 * x[1:-1] + x[:-2])
    d3 = np.abs(x[3:] - 3.0 * x[2:-1] + 3.0 * x[1:-2] - x[:-3])

    win_sigs: List[float] = []
    for i0 in range(0, len(d3), window):
        wm3 = m3[i0 : i0 + window]
        wm2 = m2[i0 : i0 + window]
        if int(wm3.sum()) < 16:
            continue
        raw_seg = x[i0 : i0 + window + 3][valid1d[i0 : i0 + window + 3]]
        if raw_seg.size < 16 or float(np.ptp(raw_seg)) == 0.0:
            continue
        s2 = float(np.median(d2[i0 : i0 + window][wm2])) / (np.sqrt(6.0) * PHI_INV_75)
        s3 = float(np.median(d3[i0 : i0 + window][wm3])) / (np.sqrt(20.0) * PHI_INV_75)
        cand = min(s2, s3) if (s2 > 0.0 and s3 > 0.0) else max(s2, s3)
        if cand > 0.0:
            win_sigs.append(cand)

    if win_sigs:
        return float(np.percentile(win_sigs, quantile))
    s2_all = float(np.median(d2[m2])) / (np.sqrt(6.0) * PHI_INV_75)
    s3_all = float(np.median(d3[m3])) / (np.sqrt(20.0) * PHI_INV_75) if int(m3.sum()) >= 8 else s2_all
    return min(s2_all, s3_all) if (s2_all > 0.0 and s3_all > 0.0) else max(s2_all, s3_all)


def _fmt_scalar(v: float) -> float:
    return round(v, 8) if v >= 1e-4 else float(f"{v:.6g}")


def estimate_standard_error_good_practice(
    out_dir: Path,
    *,
    name: str,
    arr: np.ndarray,
    axes: Sequence[str],
    nodata: Any,
) -> Dict[str, Any]:
    """Estimate `sigma` using best-practice literature estimators when no archive standard error exists."""
    se = _estimate_standard_error_inner(
        out_dir,
        name=name,
        arr=arr,
        axes=axes,
        nodata=nodata,
    )
    return attach_vq_crossover_threshold(se, name=name, arr=arr, nodata=nodata)


def _estimate_standard_error_inner(
    out_dir: Path,
    *,
    name: str,
    arr: np.ndarray,
    axes: Sequence[str],
    nodata: Any,
) -> Dict[str, Any]:
    """Estimate `standard_error` using domain-appropriate statistical good practice."""
    if name in EXACT_DISCRETE_DATASETS:
        return {
            "kind": "exact_discrete",
            "error_model": "exact",
            "method": EXACT_DISCRETE_DATASETS[name],
            "sigma_scalar": 0.0,
            "units_note": "exact discrete / pre-quantized values",
        }

    vm = valid_mask_for(arr, nodata)

    # 1. Complex-valued arrays (`complex64`, `complex128`): per-component (Re/Im) thermal noise
    if np.issubdtype(arr.dtype, np.complexfloating):
        if name == "mri_kspace_complex_3d":
            outer = np.concatenate([arr[:, :24, :24].ravel(), arr[:, -24:, -24:].ravel()])
            ov = np.isfinite(outer.real) & np.isfinite(outer.imag)
            s_re = float(np.median(np.abs(outer.real[ov]))) / PHI_INV_75
            s_im = float(np.median(np.abs(outer.imag[ov]))) / PHI_INV_75
            sig = 0.5 * (s_re + s_im)
            return {
                "kind": "empirical_scalar",
                "error_model": "additive",
                "method": "Outer high-frequency (kx, ky) corner thermal-noise MAD per component (Henkelman 1985).",
                "sigma_scalar": _fmt_scalar(sig),
                "units_note": "per Re/Im k-space component",
            }
        if name == "alma_antennae_vis_4d":
            cont = np.concatenate([arr[:, :, :25, :], arr[:, :, 70:, :]], axis=2)
            cvm = np.isfinite(cont.real) & np.isfinite(cont.imag)
            m3 = cvm[:, :, 2:, :] & cvm[:, :, 1:-1, :] & cvm[:, :, :-2, :]
            d2_re = np.abs(cont[:, :, 2:, :].real - 2.0 * cont[:, :, 1:-1, :].real + cont[:, :, :-2, :].real)[m3]
            d2_im = np.abs(cont[:, :, 2:, :].imag - 2.0 * cont[:, :, 1:-1, :].imag + cont[:, :, :-2, :].imag)[m3]
            sig = 0.5 * (float(np.median(d2_re)) + float(np.median(d2_im))) / (np.sqrt(6.0) * PHI_INV_75)
            return {
                "kind": "empirical_scalar",
                "error_model": "additive",
                "method": "Line-free continuum spectral 2nd-difference MAD per visibility component.",
                "sigma_scalar": _fmt_scalar(sig),
                "units_note": "Jy per Re/Im visibility component",
            }
        sig_re = _estimate_stack_immerkaer(arr.real, vm, arr.ndim - 2, arr.ndim - 1, quantile=15.0)
        sig_im = _estimate_stack_immerkaer(arr.imag, vm, arr.ndim - 2, arr.ndim - 1, quantile=15.0)
        sig = 0.5 * (sig_re + sig_im)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Homogeneous-patch (16x16 p15) 2D Immerkaer Laplacian MAD per Re/Im component.",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "per Re/Im component",
        }

    # 2. Multiplicative speckle / positive scale / cosmic overdensity arrays (`sigma_i = sigma_rel * |x_i|`)
    if name in ("sentinel1_rtc_4d", "tessera_scales_3d", "nyx_baryon_density_3d"):
        pos_mask = vm & (arr > 0)
        log_arr = np.where(pos_mask, np.log(np.maximum(arr.astype(np.float64), 1e-30)), 0.0)
        sig_ln = _estimate_stack_immerkaer(log_arr, pos_mask, arr.ndim - 2, arr.ndim - 1, quantile=20.0)
        sig_rel = float(np.expm1(sig_ln))
        return {
            "kind": "empirical_multiplicative",
            "error_model": "multiplicative",
            "method": "Log-intensity homogeneous-patch (16x16 p20) 2D Immerkaer MAD (Oliver & Quegan 2004).",
            "sigma_scalar": _fmt_scalar(sig_rel),
            "units_note": "dimensionless fractional 1-sigma relative standard error",
        }

    # 3. Hyperspectral cubes (>16 narrow bands): spatial-spectral cross-difference MAD per band
    if name in ("aviris_cuprite_3d", "hsi_indian_pines_3d", "hsi_salinas_3d", "hsi_paviau_3d"):
        band_ax = 2 if name == "aviris_cuprite_3d" else 0
        bsq = np.moveaxis(arr, band_ax, 0).astype(np.float64)
        v_bsq = np.moveaxis(vm, band_ax, 0)
        dx = bsq[:, :, 1:] - bsq[:, :, :-1]
        vx = v_bsq[:, :, 1:] & v_bsq[:, :, :-1]
        cross = dx[1:] - dx[:-1]
        vc = vx[1:] & vx[:-1]
        nb = bsq.shape[0]
        pair_sig = np.zeros(nb - 1, dtype=np.float64)
        for b in range(nb - 1):
            cb = np.abs(cross[b][vc[b]])
            if cb.size >= 16:
                pair_sig[b] = float(np.median(cb)) / (2.0 * PHI_INV_75)
        sig_b = np.zeros(nb, dtype=np.float32)
        sig_b[0] = pair_sig[0]
        sig_b[-1] = pair_sig[-1]
        for b in range(1, nb - 1):
            p_lo, p_hi = pair_sig[b - 1], pair_sig[b]
            sig_b[b] = min(p_lo, p_hi) if (p_lo > 0 and p_hi > 0) else max(p_lo, p_hi)
        pos_b = sig_b[sig_b > 0]
        if pos_b.size > 0:
            sig_b = np.where(sig_b > 0, sig_b, np.float32(np.median(pos_b)))
        bcast_shape = [1] * arr.ndim
        bcast_shape[band_ax] = nb
        saved = save_sigma_array(out_dir, name, sig_b.reshape(bcast_shape))
        return {
            "kind": "empirical_per_slice",
            "error_model": "additive",
            "method": "Per-band spatial-spectral cross-difference MAD `(Delta_band x Delta_x)` (cf. Roger & Arnold 1996).",
            "units_note": "sensor DN per spectral band (broadcast along spatial axes)",
            **saved,
        }

    # 4. Multi-channel / multispectral cubes (2..16 channels + spatial y, x): per-channel patch Immerkaer MAD
    if name in (
        "goes18_abi_radm_4d",
        "sentinel2_l2a_4d",
        "hls_s30_ard_4d",
        "hls_s30_sits_4d",
        "hls_s30_sits_clear_4d",
        "cells3d_confocal_4d",
        "sdo_hmi_bvec_4d",
    ):
        ch_ax = 1
        nch = arr.shape[ch_ax]
        q_use = 10.0 if name in ("cells3d_confocal_4d", "sdo_hmi_bvec_4d") else 20.0
        sig_c = np.zeros(nch, dtype=np.float32)
        for c in range(nch):
            sub = np.take(arr, c, axis=ch_ax)
            vsub = np.take(vm, c, axis=ch_ax)
            sig_c[c] = _estimate_stack_immerkaer(sub, vsub, sub.ndim - 2, sub.ndim - 1, quantile=q_use)
        bcast_shape = [1] * arr.ndim
        bcast_shape[ch_ax] = nch
        saved = save_sigma_array(out_dir, name, sig_c.reshape(bcast_shape))
        return {
            "kind": "empirical_per_slice",
            "error_model": "additive",
            "method": f"Per-channel homogeneous-patch (16x16 p{int(q_use)}) 2D Immerkaer Laplacian MAD (Immerkaer 1996; Pence et al. 2009).",
            "units_note": "stored array units per channel/band",
            **saved,
        }

    # 5. Special physical structures: 3D magnitude MRI Rayleigh air background, 4D fMRI time series, LIGO strain ASD, radar pre-echo gates, stereo audio
    if name in ("silesia_mr_3d", "openneuro_mri_t1w_3d"):
        pos = arr[vm & (arr > 0)]
        p75 = float(np.percentile(pos, 75.0))
        air = pos[pos < 0.15 * p75].astype(np.float64)
        sig = float(np.median(air)) / float(np.sqrt(2.0 * np.log(2.0)))
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Unmasked air-background Rayleigh median (`median(r_air) / sqrt(2 ln 2)`, Gudbjartsson & Patz 1995, resilient to k-space zero-fill).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "scanner magnitude intensity units",
        }

    if name == "openneuro_fmri_bold_4d":
        med_vol = np.median(arr.astype(np.float64), axis=0)
        brain = med_vol > np.percentile(med_vol, 55.0)
        d2t = arr[2:, brain].astype(np.float64) - 2.0 * arr[1:-1, brain].astype(np.float64) + arr[:-2, brain].astype(np.float64)
        vox_sigs = np.median(np.abs(d2t), axis=0) / (np.sqrt(6.0) * PHI_INV_75)
        sig = float(np.median(vox_sigs[vox_sigs > 0]))
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "In-brain voxel temporal 2nd-difference MAD along BOLD TR axis (Donoho & Johnstone 1994).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "NIfTI int16 intensity units",
        }

    if name == "ligo_gw150914_strain_1d":
        fs = 16384.0
        nfft = 4096
        win = np.hanning(nfft)
        norm = float(np.sum(win ** 2))
        x = arr.astype(np.float64)
        psds = []
        for i0 in range(0, len(x) - nfft + 1, nfft // 2):
            seg = x[i0 : i0 + nfft]
            spec = np.fft.rfft((seg - np.mean(seg)) * win)
            psds.append((np.abs(spec) ** 2) * 2.0 / (fs * norm))
        med_psd = np.median(psds, axis=0) / np.log(2.0)
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        in_band = (freqs >= 50.0) & (freqs <= 400.0)
        floor_psd = np.minimum(med_psd[in_band], np.percentile(med_psd[in_band], 25.0))
        df = freqs[1] - freqs[0]
        sig = float(np.sqrt(np.sum(floor_psd) * df))
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Median-corrected Welch PSD integrated over the 50-400 Hz gravitational-wave sensitivity bucket (Abbott et al. 2020).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "dimensionless strain h",
        }

    if name == "jason3_waveforms_2d":
        pre = arr[:, :18]
        vpre = vm[:, :18]
        m2 = vpre[:, 2:] & vpre[:, 1:-1] & vpre[:, :-2]
        d2 = np.abs(pre[:, 2:].astype(np.float64) - 2.0 * pre[:, 1:-1].astype(np.float64) + pre[:, :-2].astype(np.float64))[m2]
        nz = d2[d2 > 0]
        sig = (float(np.median(d2)) if float(np.median(d2)) > 0 else float(np.percentile(nz, 15))) / (np.sqrt(6.0) * PHI_INV_75)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Pre-leading-edge thermal noise floor (gates 0..17) 2nd-difference MAD (Brown 1977).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "scaled waveform power counts",
        }

    if name == "xiph_ed_audio_stereo_2d":
        s_l = _diff_window_mad_1d(arr[:, 0], vm[:, 0], window=512, quantile=15.0)
        s_r = _diff_window_mad_1d(arr[:, 1], vm[:, 1], window=512, quantile=15.0)
        sig = 0.5 * (s_l + s_r)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Quiet-frame (p15 512-sample window) 3rd-order temporal finite-difference MAD per stereo channel.",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "16-bit PCM amplitude units",
        }

    if arr.ndim == 1:
        q1d = 15.0 if name == "xiph_ed_audio_mono_1d" else 25.0
        sig = _diff_window_mad_1d(arr, vm, window=512 if len(arr) > 100_000 else 128, quantile=q1d)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": f"Homogeneous-window (p{int(q1d)}) 1D 2nd/3rd-order finite-difference MAD (Rice 1984; Donoho & Johnstone 1994).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "stored array units",
        }

    # 6. Zero-inflated / rail-clamped grids: restrict Immerkaer 3x3 mask strictly to active interior cells
    if name in ("goes18_abi_rrqpe_3d", "era5_precip_6hr_3d"):
        wet_vm = vm & (arr > 0)
        sig = _estimate_stack_immerkaer(arr, wet_vm, arr.ndim - 2, arr.ndim - 1, quantile=20.0)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Positive wet-cell (`x > 0`) homogeneous-patch (16x16 p20) 2D Immerkaer Laplacian MAD.",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "stored precipitation units on active rain cells",
        }

    if name == "medical_ct_abdo_3d":
        # Clinical CT soft-tissue kernels low-pass filter 1-px Nyquist differences; estimate true quantum noise
        # from homogeneous 8x8 soft-tissue ROIs in [-20, +100] HU (Christianson et al., Med. Phys. 42(9), 2015).
        stds: List[float] = []
        for z in range(0, arr.shape[0], 2):
            sl = arr[z]
            v_sl = vm[z] & (sl >= -20) & (sl <= 100)
            for y0 in range(0, sl.shape[0] - 8, 8):
                for x0 in range(0, sl.shape[1] - 8, 8):
                    if np.all(v_sl[y0 : y0 + 8, x0 : x0 + 8]):
                        stds.append(float(np.std(sl[y0 : y0 + 8, x0 : x0 + 8].astype(np.float64), ddof=1)))
        sig = float(np.percentile(stds, 20.0)) if stds else _estimate_stack_immerkaer(arr, vm, 1, 2, quantile=20.0)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Homogeneous 8x8 soft-tissue ROI ([-20, +100] HU, p20) sample standard deviation (Christianson et al., Med. Phys. 2015).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "Hounsfield units (HU)",
        }

    if name == "miranda_density_3d":
        # Exclude unmixed pure-fluid slabs (`rho == 1.0` or `3.0`) so active turbulent boundary layers set mesh truncation scale.
        mix_vm = vm & (arr > 1.005) & (arr < 2.995)
        sig = _estimate_stack_immerkaer(arr, mix_vm, arr.ndim - 2, arr.ndim - 1, quantile=25.0)
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Active Rayleigh-Taylor mixing-layer (`1.005 < rho < 2.995`) homogeneous-patch 2D Immerkaer truncation MAD.",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "dimensionless fluid density",
        }

    # 7. General 2D-5D continuous spatial grids (including ECMWF 5D ensemble at analysis time):
    if name == "wb2_ifs_ens_5d":
        # Empirical ensemble analysis standard deviation across the 8 IFS ensemble members at lead=0
        ens_std_l0 = np.std(arr[:, :, 0, :, :].astype(np.float64), axis=1, ddof=1)
        sig = float(np.median(ens_std_l0))
        return {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Initial-time (`lead = 0`) unbiased sample standard deviation across the 8 ECMWF IFS ensemble members.",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "m/s (10m eastward wind analysis spread)",
        }

    sig = _estimate_stack_immerkaer(arr, vm, arr.ndim - 2, arr.ndim - 1, quantile=20.0)
    return attach_vq_crossover_threshold(
        {
            "kind": "empirical_scalar",
            "error_model": "additive",
            "method": "Homogeneous-patch (16x16 p20) 2D Immerkaer Laplacian MAD (Immerkaer 1996; Pence et al. 2009).",
            "sigma_scalar": _fmt_scalar(sig),
            "units_note": "stored array units",
        },
        name=name,
        arr=arr,
        nodata=nodata,
    )


def attach_vq_crossover_threshold(
    se: Dict[str, Any],
    *,
    name: str,
    arr: np.ndarray,
    nodata: Any,
) -> Dict[str, Any]:
    """Attach `innovation_sigma`, `vq_crossover_max_error`, and `vq_crossover_sigma_mult` (`~1 bit/el` VQ-LPCodec crossover).

    By Zamir & Feder (1992), subtractively dithered predictive coding reaches the `~0.7-1.1 bits/element`
    rate-distortion crossover with vector quantization when quantization step `Delta = 2 * e_max`
    is roughly `3 * sigma_innov` (`e_max = max(2.0 * sigma_noise, 1.5 * sigma_innov)`), while
    discrete categorical class maps and exact server timestamps remain strictly lossless (`0.0`).
    """
    out = dict(se)
    if name in ("esa_worldcover_2d", "hls_s30_fmask_3d", "pco_airq_timestamp_1d", "pco_airq_kafkats_1d"):
        out["innovation_sigma"] = 0.0
        out["vq_crossover_max_error"] = 0.0
        out["vq_crossover_sigma_mult"] = 0.0
        return out

    vm = valid_mask_for(arr, nodata)
    sig_n = float(out.get("sigma_scalar", 0.0) or 0.0)

    if np.issubdtype(arr.dtype, np.complexfloating):
        best_innov = float("inf")
        for ax in range(arr.ndim):
            if arr.shape[ax] < 2:
                continue
            s0 = [slice(None)] * arr.ndim
            s1 = [slice(None)] * arr.ndim
            s0[ax] = slice(0, -1)
            s1[ax] = slice(1, None)
            m = vm[tuple(s0)] & vm[tuple(s1)]
            if int(m.sum()) < 16:
                continue
            dre = np.abs(arr.real[tuple(s1)][m].astype(np.float64) - arr.real[tuple(s0)][m].astype(np.float64))
            dim = np.abs(arr.imag[tuple(s1)][m].astype(np.float64) - arr.imag[tuple(s0)][m].astype(np.float64))
            st = max(1, dre.size // 200_000)
            s_i = 0.5 * (float(np.median(dre[::st])) + float(np.median(dim[::st]))) / PHI_INV_75
            if s_i > 0.0:
                best_innov = min(best_innov, s_i)
        innov = best_innov if np.isfinite(best_innov) else sig_n
        vq_e = max(2.0 * sig_n, 1.5 * innov)
        out["innovation_sigma"] = _fmt_scalar(innov)
        out["vq_crossover_max_error"] = _fmt_scalar(vq_e)
        out["vq_crossover_sigma_mult"] = round(vq_e / sig_n, 4) if sig_n > 0.0 else 0.0
        return out

    if out.get("error_model") == "multiplicative":
        pos_m = vm & (arr > 0)
        best_ln = float("inf")
        for ax in range(arr.ndim):
            if arr.shape[ax] < 2:
                continue
            s0 = [slice(None)] * arr.ndim
            s1 = [slice(None)] * arr.ndim
            s0[ax] = slice(0, -1)
            s1[ax] = slice(1, None)
            m = pos_m[tuple(s0)] & pos_m[tuple(s1)]
            if int(m.sum()) < 16:
                continue
            dl = np.abs(np.log(arr[tuple(s1)][m].astype(np.float64)) - np.log(arr[tuple(s0)][m].astype(np.float64)))
            st = max(1, dl.size // 200_000)
            s_l = float(np.median(dl[::st])) / PHI_INV_75
            if s_l > 0.0:
                best_ln = min(best_ln, s_l)
        ln_innov = best_ln if np.isfinite(best_ln) else sig_n
        vq_rel = min(0.45, max(2.0 * sig_n, float(np.expm1(1.5 * ln_innov))))
        out["innovation_sigma"] = _fmt_scalar(float(np.expm1(ln_innov)))
        out["vq_crossover_max_error"] = _fmt_scalar(vq_rel)
        out["vq_crossover_sigma_mult"] = round(vq_rel / sig_n, 4) if sig_n > 0.0 else 0.0
        return out

    vals_all = arr[vm]
    if vals_all.size > 0 and float(vals_all.min()) >= 0.0 and float((vals_all == 0).mean()) >= 0.08:
        vm_fg = vm & (arr != 0)
    else:
        vm_fg = vm

    best_innov = float("inf")
    for ax in range(arr.ndim):
        if arr.shape[ax] < 2:
            continue
        s0 = [slice(None)] * arr.ndim
        s1 = [slice(None)] * arr.ndim
        s0[ax] = slice(0, -1)
        s1[ax] = slice(1, None)
        m = vm_fg[tuple(s0)] & vm_fg[tuple(s1)]
        if int(m.sum()) < 16:
            continue
        df = np.abs(arr[tuple(s1)][m].astype(np.float64) - arr[tuple(s0)][m].astype(np.float64))
        st = max(1, df.size // 200_000)
        sub = df[::st]
        med_d = float(np.median(sub))
        if med_d == 0.0:
            med_d = float(np.percentile(sub, 75)) * 0.5887
        s_i = med_d / PHI_INV_75
        if s_i > 0.0:
            best_innov = min(best_innov, s_i)

    for ax in range(arr.ndim):
        if arr.shape[ax] < 3:
            continue
        s0 = [slice(None)] * arr.ndim
        s1 = [slice(None)] * arr.ndim
        s2 = [slice(None)] * arr.ndim
        s0[ax] = slice(0, -2)
        s1[ax] = slice(1, -1)
        s2[ax] = slice(2, None)
        m = vm_fg[tuple(s0)] & vm_fg[tuple(s1)] & vm_fg[tuple(s2)]
        if int(m.sum()) < 16:
            continue
        d2 = np.abs(
            arr[tuple(s2)][m].astype(np.float64)
            - 2.0 * arr[tuple(s1)][m].astype(np.float64)
            + arr[tuple(s0)][m].astype(np.float64)
        )
        st = max(1, d2.size // 200_000)
        sub2 = d2[::st]
        med2 = float(np.median(sub2))
        if med2 == 0.0:
            med2 = float(np.percentile(sub2, 75)) * 0.5887
        s_i2 = med2 / PHI_INV_75
        if s_i2 > 0.0:
            best_innov = min(best_innov, s_i2)

    innov = best_innov if np.isfinite(best_innov) else sig_n
    vq_e = max(2.0 * sig_n, 1.5 * innov)
    out["innovation_sigma"] = _fmt_scalar(innov)
    out["vq_crossover_max_error"] = _fmt_scalar(vq_e)
    out["vq_crossover_sigma_mult"] = round(vq_e / sig_n, 4) if sig_n > 0.0 else 0.0
    return out
