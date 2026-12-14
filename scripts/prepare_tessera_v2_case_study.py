#!/usr/bin/env python3
"""Fetch real Sentinel-2 L2A + Sentinel-1 RTC + USDA CDL stacks and compute
exact native float32 TESSERA v2 embeddings (plus split-half observation-noise
calibration) on GPU for the LPCodec TESSERA v2 case study.

Sites:
1. `wi_driftless` (2019, 2020, 2021; 512x512 @ 10m in EPSG:32615 inside MGRS T15TXJ):
   - 100.0% continental-interior land (0 open-water pixels across all 786,432
     pixel-years), spanning unglaciated Driftless Area deciduous/mixed forest
     ridges, dairy pastures, contour strip-cropped corn/soy/alfalfa/oats/hay,
     and the town/roads of Viroqua, WI, with real 2019->2020->2021 crop rotations.
2. `ca_delta` (2019, 2020, 2021; 512x512 @ 10m in EPSG:32610 inside MGRS T10SFH):
   - 31.9% open estuarine water (1 full 128x128 all-water chunk + 13 coastal
     partial-water chunks + 2 pure interior land chunks).
   - 16 well-populated USDA Cropland Data Layer (CDL) crop, orchard, wetland,
     pasture, and developed classes with real 2019->2020->2021 crop rotations.
   - Full ascending + descending Sentinel-1A/1B RTC + Sentinel-2 L2A stacks.
3. `cambridge_uk` (2023; 256x256 @ 10m in EPSG:32631 inside grid_0.15_52.25):
   - 100.0% land (0% water) maritime cloudy UK agricultural/urban mosaic matching
     LPCodec's dev corpus location, exercising spatially varying clear-observation
     counts (`n_s2`).

Outputs are cached under `tmp/tessera_case_study/` (outside git).
"""

from __future__ import annotations

import datetime
import json
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent.parent
STUDENT_DIR = ROOT / "tmp" / "tessera_v2" / "student"
sys.path.insert(0, str(STUDENT_DIR))

from infer import BIN_EDGES, _build_source_indices, _vec_get_bin_size, encode_tile  # type: ignore
from model import (  # type: ignore
    S1A_BAND_MEAN,
    S1A_BAND_STD,
    S1D_BAND_MEAN,
    S1D_BAND_STD,
    S2_BAND_MEAN,
    S2_BAND_ORDER,
    S2_BAND_STD,
    load_model,
)

STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_BASE_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token"
SCL_INVALID = np.array([0, 1, 2, 3, 8, 9], dtype=np.uint8)
BASELINE_CUTOFF = datetime.date(2022, 1, 25)
OUT_DIR = ROOT / "tmp" / "tessera_case_study"


def get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def stac_search(collection: str, bbox_ll: tuple[float, float, float, float], dt_range: str, extra_query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "collections": [collection],
        "bbox": list(bbox_ll),
        "datetime": dt_range,
        "limit": 250,
    }
    if extra_query:
        payload["query"] = extra_query
    feats: list[dict[str, Any]] = []
    next_url: str | None = STAC_SEARCH_URL
    next_body: bytes | None = json.dumps(payload).encode("utf-8")
    method = "POST"
    while next_url:
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    next_url,
                    data=next_body if method == "POST" else None,
                    headers={"Content-Type": "application/json"} if method == "POST" else {},
                    method=method,
                )
                with urllib.request.urlopen(req, timeout=45.0) as r:
                    res = json.loads(r.read().decode("utf-8"))
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        feats.extend(res.get("features", []))
        next_link = next((lk for lk in res.get("links", []) if lk.get("rel") == "next"), None)
        if next_link and len(feats) < 500:
            next_url = next_link["href"]
            method = next_link.get("method", "GET").upper()
            next_body = json.dumps(next_link["body"]).encode("utf-8") if method == "POST" and "body" in next_link else None
        else:
            next_url = None
    return feats


def s1_rtc_to_tessera_int16(arr: np.ndarray) -> np.ndarray:
    """Exact s1_fast_processor.py::amplitude_to_db conversion on MPC sentinel-1-rtc."""
    out = np.zeros(arr.shape, dtype=np.int16)
    valid = np.isfinite(arr) & (arr > 0.0)
    if np.any(valid):
        vals = arr[valid].astype(np.float32)
        scaled = (20.0 * np.log10(vals) + 50.0) * 200.0
        out[valid] = np.clip(scaled, 0.0, 32767.0).astype(np.int16)
    return out


def fetch_s2_year(
    crs: str,
    bounds_proj: tuple[float, float, float, float],
    height: int,
    width: int,
    year: int,
    mgrs_tile_filter: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fetch annual Sentinel-2 L2A stack (bands_i16, masks_u8, doys_i16, scl_water_frac)."""
    bbox_ll = transform_bounds(crs, "EPSG:4326", *bounds_proj, densify_pts=11)
    feats = stac_search(
        "sentinel-2-l2a",
        bbox_ll,
        f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z",
        {"eo:cloud_cover": {"lt": 90}},
    )
    if mgrs_tile_filter:
        feats = [f for f in feats if mgrs_tile_filter in f["id"]]
    tok = get_json(f"{SAS_BASE_URL}/sentinel-2-l2a")["token"]

    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in feats:
        by_date[f["properties"]["datetime"][:10]].append(f)
    dates_sorted = sorted(by_date.keys())
    dst_tr = from_origin(bounds_proj[0], bounds_proj[3], 10.0, 10.0)

    def read_s2_band(href: str, dtype: Any) -> np.ndarray:
        url = f"{href}?{tok}"
        for attempt in range(4):
            try:
                with rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    GDAL_HTTP_MAX_RETRY="4",
                    GDAL_HTTP_RETRY_DELAY="1",
                ):
                    with rasterio.open(url) as src:
                        if str(src.crs).upper() == crs.upper() and abs(abs(src.transform.a) - 10.0) < 1e-3:
                            win = from_bounds(*bounds_proj, transform=src.transform)
                            return src.read(1, window=win, out_shape=(height, width), resampling=Resampling.nearest).astype(dtype)
                        if str(src.crs).upper() == crs.upper() and abs(abs(src.transform.a) - 20.0) < 1e-3:
                            win = from_bounds(*bounds_proj, transform=src.transform)
                            return src.read(1, window=win, out_shape=(height, width), resampling=Resampling.nearest).astype(dtype)
                        out = np.zeros((height, width), dtype=dtype)
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=out,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=dst_tr,
                            dst_crs=crs,
                            resampling=Resampling.nearest,
                        )
                        return out
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def fetch_one_date(date_str: str) -> tuple[str, int, np.ndarray, np.ndarray, np.ndarray] | None:
        # Pick the highest-baseline / latest-processed item for this date on the MGRS tile
        items = sorted(by_date[date_str], key=lambda x: x["id"], reverse=True)
        for it in items:
            try:
                scl = read_s2_band(it["assets"]["SCL"]["href"], np.uint8)
                valid = (~np.isin(scl, SCL_INVALID)) & (scl > 0)
                if valid.mean() < 0.05:
                    return None
                d_obj = datetime.date.fromisoformat(date_str)
                doy = d_obj.timetuple().tm_yday
                apply_offset = d_obj > BASELINE_CUTOFF
                bands = np.empty((height, width, 10), dtype=np.int16)
                for bi, bname in enumerate(S2_BAND_ORDER):
                    raw = read_s2_band(it["assets"][bname]["href"], np.int32)
                    if apply_offset:
                        raw = np.where(raw >= 1000, raw - 1000, raw)
                    bands[:, :, bi] = np.clip(raw, 0, 32767).astype(np.int16)
                water_obs = (scl == 6)
                return (date_str, doy, bands, valid.astype(np.uint8), water_obs)
            except Exception as exc:
                print(f"    [S2 {date_str}] item {it['id']} read error ({exc}); trying fallback if any")
                continue
        return None

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=20) as pool:
        results = [r for r in pool.map(fetch_one_date, dates_sorted) if r is not None]
    results.sort(key=lambda r: r[0])
    if not results:
        raise RuntimeError(f"No valid S2 dates found for {year}")
    s2_bands = np.stack([r[2] for r in results], axis=0)
    s2_masks = np.stack([r[3] for r in results], axis=0)
    s2_doys = np.array([r[1] for r in results], dtype=np.int16)
    # Empirical SCL water frequency over clear observations (useful where CDL isn't present)
    clear_cnt = np.maximum(s2_masks.sum(axis=0), 1)
    water_cnt = np.sum(np.stack([r[4] for r in results], axis=0), axis=0)
    scl_water_frac = (water_cnt / clear_cnt).astype(np.float32)
    print(f"  [S2 {year}] {len(results)}/{len(dates_sorted)} valid dates fetched in {time.perf_counter()-t0:.1f}s "
          f"(median clear obs/px={np.median(s2_masks.sum(axis=0)):.0f})")
    return s2_bands, s2_masks, s2_doys, scl_water_frac


def fetch_s1_year(
    crs: str,
    bounds_proj: tuple[float, float, float, float],
    height: int,
    width: int,
    year: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fetch annual Sentinel-1 RTC ascending & descending stacks in exact TESSERA int16 dB units."""
    bbox_ll = transform_bounds(crs, "EPSG:4326", *bounds_proj, densify_pts=11)
    feats = stac_search("sentinel-1-rtc", bbox_ll, f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z")
    tok = get_json(f"{SAS_BASE_URL}/sentinel-1-rtc")["token"]
    dst_tr = from_origin(bounds_proj[0], bounds_proj[3], 10.0, 10.0)

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for f in feats:
        orbit = f["properties"].get("sat:orbit_state", "unknown")
        if orbit in ("ascending", "descending") and "vv" in f["assets"] and "vh" in f["assets"]:
            by_key[(f["properties"]["datetime"][:10], orbit)].append(f)
    keys_sorted = sorted(by_key.keys())

    def read_vrt_band(href: str) -> np.ndarray:
        url = f"{href}?{tok}"
        for attempt in range(4):
            try:
                with rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    GDAL_HTTP_MAX_RETRY="4",
                    GDAL_HTTP_RETRY_DELAY="1",
                ):
                    with rasterio.open(url) as src:
                        with WarpedVRT(src, crs=crs, transform=dst_tr, width=width, height=height, resampling=Resampling.bilinear) as vrt:
                            return vrt.read(1)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def fetch_one_s1(key: tuple[str, str]) -> tuple[str, str, int, np.ndarray] | None:
        date_str, orbit = key
        vv_acc = np.zeros((height, width), dtype=np.float32)
        vh_acc = np.zeros((height, width), dtype=np.float32)
        for it in by_key[key]:
            try:
                vv = read_vrt_band(it["assets"]["vv"]["href"])
                vh = read_vrt_band(it["assets"]["vh"]["href"])
            except Exception as exc:
                print(f"    [S1 {date_str} {orbit}] item {it['id']} read error ({exc}); skipping item")
                continue
            m_vv = np.isfinite(vv) & (vv > 0) & (vv_acc == 0)
            m_vh = np.isfinite(vh) & (vh > 0) & (vh_acc == 0)
            vv_acc[m_vv] = vv[m_vv]
            vh_acc[m_vh] = vh[m_vh]
        cov = float(np.mean((vv_acc > 0) & (vh_acc > 0)))
        if cov < 0.10:
            return None
        doy = datetime.date.fromisoformat(date_str).timetuple().tm_yday
        pair = np.stack([s1_rtc_to_tessera_int16(vv_acc), s1_rtc_to_tessera_int16(vh_acc)], axis=-1)
        return (date_str, orbit, doy, pair)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=20) as pool:
        results = [r for r in pool.map(fetch_one_s1, keys_sorted) if r is not None]
    asc = [r for r in results if r[1] == "ascending"]
    desc = [r for r in results if r[1] == "descending"]
    s1a_b = np.stack([r[3] for r in asc], axis=0) if asc else np.zeros((0, height, width, 2), dtype=np.int16)
    s1a_d = np.array([r[2] for r in asc], dtype=np.int16)
    s1d_b = np.stack([r[3] for r in desc], axis=0) if desc else np.zeros((0, height, width, 2), dtype=np.int16)
    s1d_d = np.array([r[2] for r in desc], dtype=np.int16)
    print(f"  [S1 {year}] asc={len(asc)}, desc={len(desc)} valid date-orbits fetched in {time.perf_counter()-t0:.1f}s")
    return s1a_b, s1a_d, s1d_b, s1d_d


def fetch_cdl_year(crs: str, bounds_proj: tuple[float, float, float, float], height: int, width: int, year: int) -> np.ndarray:
    bbox_ll = transform_bounds(crs, "EPSG:4326", *bounds_proj, densify_pts=11)
    feats = stac_search("usda-cdl", bbox_ll, f"{year}-01-01/{year}-12-31")
    tok = get_json(f"{SAS_BASE_URL}/usda-cdl")["token"]
    dst_tr = from_origin(bounds_proj[0], bounds_proj[3], 10.0, 10.0)
    out = np.zeros((height, width), dtype=np.uint8)
    for cf in feats:
        if "cropland" not in cf["assets"]:
            continue
        url = f"{cf['assets']['cropland']['href']}?{tok}"
        with rasterio.open(url) as src:
            tmp = np.zeros((height, width), dtype=np.uint8)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_tr,
                dst_crs=crs,
                resampling=Resampling.nearest,
            )
            out = np.where(tmp > 0, tmp, out)
    return out


@torch.no_grad()
def gpu_encode_tile(
    model: torch.nn.Module,
    s2_bands: np.ndarray,
    s2_doys: np.ndarray,
    s2_masks: np.ndarray,
    s1a_bands: np.ndarray,
    s1a_doys: np.ndarray,
    s1d_bands: np.ndarray,
    s1d_doys: np.ndarray,
    device: torch.device,
    batch_pixels: int = 8192,
) -> np.ndarray:
    """eGPU-friendly exact TESSERA v2 inference: uploads raw int16 stacks once to VRAM
    and performs bin-gathering, standardization, and student forward pass on GPU."""
    T_s2, H, W, _ = s2_bands.shape
    N = H * W
    s2_v = s2_masks.transpose(1, 2, 0).reshape(N, T_s2).astype(bool)

    Ta = s1a_bands.shape[0]
    Td = s1d_bands.shape[0]
    s1a_flat = s1a_bands.transpose(1, 2, 0, 3).reshape(N, Ta, 2) if Ta > 0 else np.zeros((N, 0, 2), dtype=np.int16)
    s1d_flat = s1d_bands.transpose(1, 2, 0, 3).reshape(N, Td, 2) if Td > 0 else np.zeros((N, 0, 2), dtype=np.int16)
    s1a_v = np.any(s1a_flat != 0, axis=-1)
    s1d_v = np.any(s1d_flat != 0, axis=-1)
    s1_v = np.concatenate([s1a_v, s1d_v], axis=1)
    T_s1 = Ta + Td

    # Upload compact int16 stacks & stats ONCE over PCIe to VRAM
    s2_raw_g = torch.from_numpy(s2_bands.transpose(1, 2, 0, 3).reshape(N, T_s2, 10)).to(device)
    s2_doys_g = torch.from_numpy(s2_doys.astype(np.float32)).to(device)
    s2_mean_g = torch.from_numpy(S2_BAND_MEAN).to(device)
    s2_std_g = torch.from_numpy(S2_BAND_STD + 1e-9).to(device)

    if T_s1 > 0:
        parts_g = []
        doy_parts = []
        if Ta > 0:
            a_g = torch.from_numpy(s1a_flat).to(device=device, dtype=torch.float32)
            a_g = (a_g - torch.from_numpy(S1A_BAND_MEAN).to(device)) / torch.from_numpy(S1A_BAND_STD + 1e-9).to(device)
            parts_g.append(a_g)
            doy_parts.append(torch.from_numpy(s1a_doys.astype(np.float32)).to(device))
        if Td > 0:
            d_g = torch.from_numpy(s1d_flat).to(device=device, dtype=torch.float32)
            d_g = (d_g - torch.from_numpy(S1D_BAND_MEAN).to(device)) / torch.from_numpy(S1D_BAND_STD + 1e-9).to(device)
            parts_g.append(d_g)
            doy_parts.append(torch.from_numpy(s1d_doys.astype(np.float32)).to(device))
        s1_merged_g = torch.cat(parts_g, dim=1)
        s1_doys_g = torch.cat(doy_parts, dim=0)
    else:
        s1_merged_g = torch.zeros((N, 0, 2), device=device, dtype=torch.float32)
        s1_doys_g = torch.zeros((0,), device=device, dtype=torch.float32)

    out_g = torch.zeros((N, model.repr_dim), device=device, dtype=torch.float32)

    n_s2 = s2_v.sum(axis=1)
    n_s1 = s1_v.sum(axis=1)
    s2_bin = _vec_get_bin_size(n_s2).astype(np.int32)
    s1_bin = _vec_get_bin_size(n_s1).astype(np.int32)
    keys = s2_bin * 1000 + s1_bin
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    for ki, key in enumerate(unique_keys):
        s2_b_size = int(key // 1000)
        s1_b_size = int(key % 1000)
        if s2_b_size == 0 and s1_b_size == 0:
            continue
        idxs = np.where(inverse == ki)[0]
        s2_B = max(s2_b_size, 1)
        s1_B = max(s1_b_size, 1)
        max_seq = max(s2_B, s1_B)
        eff_batch = min(batch_pixels, max(512, (2048 * 64 * 64) // (max_seq * max_seq)))
        for s in range(0, idxs.size, eff_batch):
            chunk = idxs[s : s + eff_batch]
            G = len(chunk)
            chunk_g = torch.from_numpy(chunk).to(device=device, dtype=torch.long)

            s2_in = torch.zeros((G, s2_B, 11), device=device, dtype=torch.float32)
            if s2_b_size > 0:
                src_s2 = torch.from_numpy(_build_source_indices(s2_v[chunk], s2_B)).to(device=device, dtype=torch.long)
                pix_s2 = s2_raw_g.index_select(0, chunk_g)
                gath_s2 = torch.gather(pix_s2, 1, src_s2.unsqueeze(-1).expand(-1, -1, 10)).float()
                s2_in[:, :, :10] = (gath_s2 - s2_mean_g) / s2_std_g
                s2_in[:, :, 10] = s2_doys_g[src_s2]

            s1_in = torch.zeros((G, s1_B, 3), device=device, dtype=torch.float32)
            if s1_b_size > 0:
                src_s1 = torch.from_numpy(_build_source_indices(s1_v[chunk], s1_B)).to(device=device, dtype=torch.long)
                pix_s1 = s1_merged_g.index_select(0, chunk_g)
                s1_in[:, :, :2] = torch.gather(pix_s1, 1, src_s1.unsqueeze(-1).expand(-1, -1, 2))
                s1_in[:, :, 2] = s1_doys_g[src_s1]

            out_g.index_copy_(0, chunk_g, model.encode(s2_in, s1_in).float())

    torch.cuda.synchronize(device)
    return out_g.cpu().numpy().reshape(H, W, model.repr_dim)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    # Disable TF32 matmul rounding so GPU float32 matches IEEE float32 reference tightly
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print("Loading TESSERA v2 Large (43.8M) and Medium (21.0M) student models onto", torch.cuda.get_device_name(0))
    model_large = load_model(str(STUDENT_DIR / "checkpoints" / "student_large.pt"), device)
    model_medium = load_model(str(STUDENT_DIR / "checkpoints" / "student_medium.pt"), device)

    # ------------------------------------------------------------------
    # Site 1: Sacramento-San Joaquin Delta, CA (2019, 2020, 2021; 512x512 @ 10m)
    # Strictly inside MGRS T10SFH (EPSG:32610, x=[616960, 622080], y=[4210160, 4215280])
    # ------------------------------------------------------------------
    ca_crs = "EPSG:32610"
    ca_bounds = (616960.0, 4210160.0, 622080.0, 4215280.0)
    ca_H, ca_W = 512, 512
    ca_years = [2019, 2020, 2021]

    ca_emb_years = []
    ca_cdl_years = []
    ca_s2_obs_years = []
    ca_s1_obs_years = []
    ca_splithalf_2020 = None

    for yr in ca_years:
        cache_npz = OUT_DIR / f"ca_delta_{yr}_raw_and_emb.npz"
        if cache_npz.exists():
            print(f"[CA Delta {yr}] Loading cached stack & embeddings from {cache_npz}")
            z = np.load(cache_npz)
            emb_l = z["emb_large"]
            cdl = z["cdl"]
            n_s2 = z["n_s2"]
            n_s1 = z["n_s1"]
            if yr == 2020:
                ca_splithalf_2020 = (z["emb_odd"], z["emb_even"])
        else:
            sat_cache = OUT_DIR / f"ca_delta_{yr}_sat.npz"
            if sat_cache.exists():
                print(f"[CA Delta {yr}] Loading cached raw satellite stack from {sat_cache}")
                zs = np.load(sat_cache)
                s2_b, s2_m, s2_d = zs["s2_b"], zs["s2_m"], zs["s2_d"]
                s1a_b, s1a_d, s1d_b, s1d_d = zs["s1a_b"], zs["s1a_d"], zs["s1d_b"], zs["s1d_d"]
                cdl = zs["cdl"]
            else:
                print(f"[CA Delta {yr}] Fetching Sentinel-2 L2A, Sentinel-1 RTC, and USDA CDL...")
                s2_b, s2_m, s2_d, _ = fetch_s2_year(ca_crs, ca_bounds, ca_H, ca_W, yr, mgrs_tile_filter="T10SFH")
                s1a_b, s1a_d, s1d_b, s1d_d = fetch_s1_year(ca_crs, ca_bounds, ca_H, ca_W, yr)
                cdl = fetch_cdl_year(ca_crs, ca_bounds, ca_H, ca_W, yr)
                np.savez(sat_cache, s2_b=s2_b, s2_m=s2_m, s2_d=s2_d, s1a_b=s1a_b, s1a_d=s1a_d, s1d_b=s1d_b, s1d_d=s1d_d, cdl=cdl)

            if yr == 2019:
                # Verify 1:1 numerical equivalence between gpu_encode_tile and upstream encode_tile on a 32x32 patch!
                ref_32 = encode_tile(
                    model_large,
                    s2_b[:, :32, :32, :], s2_d, s2_masks=s2_m[:, :32, :32],
                    s1_asc_bands=s1a_b[:, :32, :32, :], s1_asc_doys=s1a_d,
                    s1_desc_bands=s1d_b[:, :32, :32, :], s1_desc_doys=s1d_d,
                    batch_pixels=1024, device=device,
                )
                gpu_32 = gpu_encode_tile(
                    model_large,
                    s2_b[:, :32, :32, :], s2_d, s2_m[:, :32, :32],
                    s1a_b[:, :32, :32, :], s1a_d, s1d_b[:, :32, :32, :], s1d_d,
                    device=device, batch_pixels=1024,
                )
                max_diff = float(np.max(np.abs(ref_32 - gpu_32)))
                print(f"  [Equivalence check] max |gpu_encode_tile - upstream encode_tile| = {max_diff:.3e}")
                assert max_diff < 1e-5, f"Equivalence mismatch: {max_diff}"

            t0 = time.perf_counter()
            emb_l = gpu_encode_tile(model_large, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
            print(f"  [CA Delta {yr}] TESSERA-v2-Large (512x512) inferred in {time.perf_counter()-t0:.2f}s")

            n_s2 = s2_m.sum(axis=0).astype(np.uint16)
            n_s1 = (np.any(s1a_b != 0, axis=-1).sum(axis=0) + np.any(s1d_b != 0, axis=-1).sum(axis=0)).astype(np.uint16)

            save_dict: dict[str, Any] = {
                "emb_large": emb_l,
                "cdl": cdl,
                "n_s2": n_s2,
                "n_s1": n_s1,
            }
            if yr == 2020:
                # Split-half observation-noise floor calibration (odd vs even satellite acquisitions)
                emb_odd = gpu_encode_tile(
                    model_large,
                    s2_b[0::2], s2_d[0::2], s2_m[0::2],
                    s1a_b[0::2], s1a_d[0::2], s1d_b[0::2], s1d_d[0::2],
                    device=device,
                )
                emb_even = gpu_encode_tile(
                    model_large,
                    s2_b[1::2], s2_d[1::2], s2_m[1::2],
                    s1a_b[1::2], s1a_d[1::2], s1d_b[1::2], s1d_d[1::2],
                    device=device,
                )
                emb_med = gpu_encode_tile(model_medium, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
                save_dict["emb_odd"] = emb_odd
                save_dict["emb_even"] = emb_even
                save_dict["emb_medium"] = emb_med
                ca_splithalf_2020 = (emb_odd, emb_even)

            np.savez(cache_npz, **save_dict)

        ca_emb_years.append(emb_l)
        ca_cdl_years.append(cdl)
        ca_s2_obs_years.append(n_s2)
        ca_s1_obs_years.append(n_s1)

    # ------------------------------------------------------------------
    # Site 2: Cambridge, UK (2023; 256x256 @ 10m inside grid_0.15_52.25, EPSG:32631)
    # lon ~ 0.12..0.16, lat ~ 52.21..52.24 (MGRS T31UDQ)
    # ------------------------------------------------------------------
    uk_cache = OUT_DIR / "cambridge_uk_2023_raw_and_emb.npz"
    if uk_cache.exists():
        print(f"[Cambridge UK 2023] Loading cached embeddings from {uk_cache}")
        zuk = np.load(uk_cache)
    else:
        uk_crs = "EPSG:32631"
        minx, miny, _, _ = transform_bounds("EPSG:4326", uk_crs, 0.11, 52.20, 0.18, 52.25)
        uk_x0 = float(int(minx // 100) * 100)
        uk_y0 = float(int(miny // 100) * 100)
        uk_bounds = (uk_x0, uk_y0, uk_x0 + 2560.0, uk_y0 + 2560.0)
        print(f"[Cambridge UK 2023] Fetching S2 + S1 for bounds {uk_bounds} ({uk_crs})...")
        s2_b, s2_m, s2_d, scl_w = fetch_s2_year(uk_crs, uk_bounds, 256, 256, 2023, mgrs_tile_filter=None)
        s1a_b, s1a_d, s1d_b, s1d_d = fetch_s1_year(uk_crs, uk_bounds, 256, 256, 2023)
        t0 = time.perf_counter()
        uk_emb_l = gpu_encode_tile(model_large, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
        uk_emb_m = gpu_encode_tile(model_medium, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
        uk_odd = gpu_encode_tile(
            model_large, s2_b[0::2], s2_d[0::2], s2_m[0::2],
            s1a_b[0::2], s1a_d[0::2], s1d_b[0::2], s1d_d[0::2], device=device,
        )
        uk_even = gpu_encode_tile(
            model_large, s2_b[1::2], s2_d[1::2], s2_m[1::2],
            s1a_b[1::2], s1a_d[1::2], s1d_b[1::2], s1d_d[1::2], device=device,
        )
        print(f"  [Cambridge UK 2023] Inferred Large+Medium+SplitHalf in {time.perf_counter()-t0:.2f}s")
        np.savez(
            uk_cache,
            emb_large=uk_emb_l,
            emb_medium=uk_emb_m,
            emb_odd=uk_odd,
            emb_even=uk_even,
            n_s2=s2_m.sum(axis=0).astype(np.uint16),
            n_s1=(np.any(s1a_b != 0, axis=-1).sum(axis=0) + np.any(s1d_b != 0, axis=-1).sum(axis=0)).astype(np.uint16),
            scl_water_frac=scl_w,
        )
        zuk = np.load(uk_cache)

    # ------------------------------------------------------------------
    # Site 3: Viroqua, WI — Continental-Interior Driftless Area (100.0% Land, 0% Water)
    # (2019, 2020, 2021; 512x512 @ 10m inside MGRS T15TXJ, EPSG:32615)
    # ------------------------------------------------------------------
    wi_crs = "EPSG:32615"
    wi_bounds = (670000.0, 4824000.0, 675120.0, 4829120.0)
    wi_H, wi_W = 512, 512
    wi_years = [2019, 2020, 2021]

    wi_emb_years = []
    wi_cdl_years = []
    wi_splithalf_2020 = None

    for yr in wi_years:
        cache_npz = OUT_DIR / f"wi_driftless_{yr}_raw_and_emb.npz"
        if cache_npz.exists():
            print(f"[WI Driftless {yr}] Loading cached stack & embeddings from {cache_npz}")
            zw = np.load(cache_npz)
            emb_l = zw["emb_large"]
            cdl = zw["cdl"]
            if yr == 2020:
                wi_splithalf_2020 = (zw["emb_odd"], zw["emb_even"])
        else:
            sat_cache = OUT_DIR / f"wi_driftless_{yr}_sat.npz"
            if sat_cache.exists():
                print(f"[WI Driftless {yr}] Loading cached raw satellite stack from {sat_cache}")
                zs = np.load(sat_cache)
                s2_b, s2_m, s2_d = zs["s2_b"], zs["s2_m"], zs["s2_d"]
                s1a_b, s1a_d, s1d_b, s1d_d = zs["s1a_b"], zs["s1a_d"], zs["s1d_b"], zs["s1d_d"]
                cdl = zs["cdl"]
            else:
                s2_cache = OUT_DIR / f"wi_driftless_{yr}_s2_tmp.npz"
                if s2_cache.exists():
                    zs2 = np.load(s2_cache)
                    s2_b, s2_m, s2_d = zs2["s2_b"], zs2["s2_m"], zs2["s2_d"]
                else:
                    print(f"[WI Driftless {yr}] Fetching Sentinel-2 L2A...")
                    s2_b, s2_m, s2_d, _ = fetch_s2_year(wi_crs, wi_bounds, wi_H, wi_W, yr, mgrs_tile_filter="T15TXJ")
                    np.savez(s2_cache, s2_b=s2_b, s2_m=s2_m, s2_d=s2_d)
                print(f"[WI Driftless {yr}] Fetching Sentinel-1 RTC and USDA CDL...")
                s1a_b, s1a_d, s1d_b, s1d_d = fetch_s1_year(wi_crs, wi_bounds, wi_H, wi_W, yr)
                cdl = fetch_cdl_year(wi_crs, wi_bounds, wi_H, wi_W, yr)
                np.savez(sat_cache, s2_b=s2_b, s2_m=s2_m, s2_d=s2_d, s1a_b=s1a_b, s1a_d=s1a_d, s1d_b=s1d_b, s1d_d=s1d_d, cdl=cdl)
                if s2_cache.exists():
                    s2_cache.unlink()

            assert int((cdl == 111).sum()) == 0, f"Expected 0 water pixels in WI Driftless {yr}"
            t0 = time.perf_counter()
            emb_l = gpu_encode_tile(model_large, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
            print(f"  [WI Driftless {yr}] TESSERA-v2-Large (512x512) inferred in {time.perf_counter()-t0:.2f}s")

            n_s2 = s2_m.sum(axis=0).astype(np.uint16)
            n_s1 = (np.any(s1a_b != 0, axis=-1).sum(axis=0) + np.any(s1d_b != 0, axis=-1).sum(axis=0)).astype(np.uint16)
            save_dict_wi: dict[str, Any] = {
                "emb_large": emb_l,
                "cdl": cdl,
                "n_s2": n_s2,
                "n_s1": n_s1,
            }
            if yr == 2020:
                emb_odd = gpu_encode_tile(
                    model_large,
                    s2_b[0::2], s2_d[0::2], s2_m[0::2],
                    s1a_b[0::2], s1a_d[0::2], s1d_b[0::2], s1d_d[0::2],
                    device=device,
                )
                emb_even = gpu_encode_tile(
                    model_large,
                    s2_b[1::2], s2_d[1::2], s2_m[1::2],
                    s1a_b[1::2], s1a_d[1::2], s1d_b[1::2], s1d_d[1::2],
                    device=device,
                )
                emb_med = gpu_encode_tile(model_medium, s2_b, s2_d, s2_m, s1a_b, s1a_d, s1d_b, s1d_d, device=device)
                save_dict_wi["emb_odd"] = emb_odd
                save_dict_wi["emb_even"] = emb_even
                save_dict_wi["emb_medium"] = emb_med
                wi_splithalf_2020 = (emb_odd, emb_even)

            np.savez(cache_npz, **save_dict_wi)

        wi_emb_years.append(emb_l)
        wi_cdl_years.append(cdl)

    # Print quick summary of observation noise floors!
    assert ca_splithalf_2020 is not None
    assert wi_splithalf_2020 is not None
    odd_ca, even_ca = ca_splithalf_2020
    odd_wi, even_wi = wi_splithalf_2020
    land_2020 = ca_cdl_years[1] != 111
    # Note: if full-year emb is average of two independent half-year streams, full-year SD ~ |odd - even| / 2
    diff_ca = (odd_ca[land_2020] - even_ca[land_2020]) * 0.5
    cos_ca = 1.0 - np.sum(odd_ca[land_2020] * even_ca[land_2020], axis=-1) / 128.0
    diff_wi = (odd_wi - even_wi) * 0.5
    cos_wi = 1.0 - np.sum(odd_wi * even_wi, axis=-1) / 128.0
    diff_uk = (zuk["emb_odd"] - zuk["emb_even"]) * 0.5
    cos_uk = 1.0 - np.sum(zuk["emb_odd"] * zuk["emb_even"], axis=-1) / 128.0
    print("\n=== TESSERA v2 Native Float32 Cube Summary ===")
    print(f"WI Driftless 4D (2019-2021): shape=(3, 512, 512, 128) float32 ({3*512*512*128*4/1024**2:.1f} MiB), "
          f"water={(wi_cdl_years[1]==111).mean()*100:.2f}%, split-half sigma_obs={np.sqrt(np.mean(diff_wi**2)):.4f}, "
          f"median split-half d_cos={np.median(cos_wi):.5f}")
    print(f"CA Delta 4D     (2019-2021): shape=(3, 512, 512, 128) float32 ({3*512*512*128*4/1024**2:.1f} MiB), "
          f"water={(ca_cdl_years[1]==111).mean()*100:.1f}%, split-half sigma_obs={np.sqrt(np.mean(diff_ca**2)):.4f}, "
          f"median split-half d_cos={np.median(cos_ca):.5f}")
    print(f"Cambridge UK 3D (2023)     : shape=(256, 256, 128) float32 ({256*256*128*4/1024**2:.1f} MiB), "
          f"n_s2 range=[{zuk['n_s2'].min()}..{zuk['n_s2'].max()}] (median {np.median(zuk['n_s2']):.0f}), "
          f"split-half sigma_obs={np.sqrt(np.mean(diff_uk**2)):.4f}, median split-half d_cos={np.median(cos_uk):.5f}")


if __name__ == "__main__":
    main()
