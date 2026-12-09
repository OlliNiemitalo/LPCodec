#!/usr/bin/env python3
"""Prepare the 15-array held-out publication/repository benchmark corpus.

All 15 arrays are strictly disjoint from the 40-array LPCodec development
corpus (scripts/download_samples.py) and are drawn directly from the
repositories and canonical benchmark suites of the five compared codecs:

- CCSDS 123.0-B-2: AVIRIS Indian Pines, AVIRIS Salinas, ROSIS PaviaU (HSI 3D)
- Zstd:            Silesia Corpus `mr` (3D MRI) & `x-ray` (2D X-ray)
- Blosc2:          ARCO-ERA5 3D climate grids (mslp, u10_wind, precip_6hr, sst)
- PCodec:          Devin Smith Air Quality Parquet (timestamp, KafkaTimestamp, pm_2_5, p_0_3)
- FLAC:            Xiph.org Elephants Dream CC-BY 48 kHz 16-bit PCM (stereo & mono)

Outputs little-endian C-contiguous `.npy` arrays plus `manifest.json` into
`tmp/heldout_data/` (gitignored).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request
import zipfile

import blosc2
import numpy as np
import pyarrow.parquet as pq
import scipy.io
import soundfile as sf
import tifffile

RAW_DIR = pathlib.Path("tmp/heldout_raw")
OUT_DIR = pathlib.Path("tmp/heldout_data")

RAW_URLS = {
    "indian_pines_corrected.mat": (
        "https://raw.githubusercontent.com/mhaut/HSI-datasets/master/Classification/indian_pines_corrected.mat"
    ),
    "salinas_corrected.mat": (
        "https://raw.githubusercontent.com/mhaut/HSI-datasets/master/Classification/salinas_corrected.mat"
    ),
    "paviaU.mat": (
        "https://raw.githubusercontent.com/mhaut/HSI-datasets/master/Classification/paviaU.mat"
    ),
    "air_quality.parquet": (
        "https://pcodec-public.s3.amazonaws.com/devinrsmith-air-quality.20220714.zstd.parquet"
    ),
    "ED-CM-St-16bit.flac": (
        "https://media.xiph.org/ED/ED-CM-St-16bit.flac"
    ),
    "silesia.zip": (
        "https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip"
    ),
    "ESA_WorldCover_10m_2021_v200_N60E024_Map.tif": (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N60E024_Map.tif"
    ),
}

ERA5_BASE = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
    "1959-2022-6h-512x256_equiangular_conservative.zarr"
)

ERA5_VARS = [
    ("era5_mslp_3d", "mean_sea_level_pressure", "ERA5 mean sea-level pressure (Blosc2 benchmark variable)"),
    ("era5_u10_wind_3d", "10m_u_component_of_wind", "ERA5 10m eastward wind (Blosc2 benchmark variable, zero-crossing)"),
    ("era5_precip_6hr_3d", "total_precipitation_6hr", "ERA5 6-hr precipitation (Blosc2 benchmark variable, sparse-zero)"),
    ("era5_sst_3d", "sea_surface_temperature", "ERA5 sea-surface temperature (Blosc2/Zarr float32 with land NaNs)"),
]


def ensure_raw(name: str) -> pathlib.Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / name
    if not path.exists():
        url = RAW_URLS[name]
        print(f"Downloading {name} from {url} ...")
        urllib.request.urlretrieve(url, path)
    return path


def fetch_era5_slab(var_name: str, n_chunks: int = 4) -> np.ndarray:
    """Fetch `n_chunks` time chunks (each 8x512x256 float32, Blosc1/LZ4) from ARCO-ERA5."""
    chunks = []
    for c in range(n_chunks):
        cache_path = RAW_DIR / f"era5_{var_name}_{c}.0.0.blosc"
        if not cache_path.exists():
            url = f"{ERA5_BASE}/{var_name}/{c}.0.0"
            urllib.request.urlretrieve(url, cache_path)
        raw = blosc2.decompress(cache_path.read_bytes())
        arr = np.frombuffer(raw, dtype="<f4").reshape(8, 512, 256)
        chunks.append(arr)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def save_array(
    name: str,
    arr: np.ndarray,
    *,
    origin_codec: str,
    source_desc: str,
    nodata: str | None = None,
    ccsds_eligible: bool = False,
    flac_eligible: bool = False,
    png_eligible: bool = False,
    ccsds_bit_depth: int | None = None,
    is_primary: bool = True,
) -> dict:
    # Ensure little-endian C-contiguous
    dt = arr.dtype.newbyteorder("<")
    arr = np.ascontiguousarray(arr, dtype=dt)
    out_path = OUT_DIR / f"{name}.npy"
    np.save(out_path, arr)
    data_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
    npy_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    nan_frac = float(np.isnan(arr).mean()) if np.issubdtype(arr.dtype, np.floating) else 0.0
    zero_frac = float((arr == 0).mean())
    entry = {
        "name": name,
        "origin_codec": origin_codec,
        "source": source_desc,
        "file": f"{name}.npy",
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "nbytes": int(arr.nbytes),
        "nodata": nodata,
        "nan_frac": round(nan_frac, 4),
        "zero_frac": round(zero_frac, 4),
        "ccsds_eligible": ccsds_eligible,
        "ccsds_bit_depth": ccsds_bit_depth,
        "flac_eligible": flac_eligible,
        "png_eligible": png_eligible,
        "is_primary": is_primary,
        "data_sha256": data_sha256,
        "npy_sha256": npy_sha256,
    }
    print(
        f"  {name:26s} [{origin_codec:10s}] {str(tuple(arr.shape)):18s} "
        f"{str(arr.dtype):8s} {arr.nbytes/1e6:6.2f} MB  nan={nan_frac*100:4.1f}%  zero={zero_frac*100:4.1f}%"
    )
    return entry


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = []

    print("Preparing 16 held-out publication/repository arrays...")

    # 1-3. CCSDS 123.0-B-2 / Hyperspectral 3D cubes (BSQ: [bands, lines, samples])
    m = scipy.io.loadmat(ensure_raw("indian_pines_corrected.mat"))["indian_pines_corrected"]
    entries.append(save_array(
        "hsi_indian_pines_3d",
        np.transpose(m, (2, 0, 1)),  # (200, 145, 145) uint16
        origin_codec="CCSDS123",
        source_desc="AVIRIS Indian Pines (mhaut/HSI-datasets, BSQ uint16, 14-bit range)",
        ccsds_eligible=True,
        ccsds_bit_depth=16,
        flac_eligible=True,
    ))

    m = scipy.io.loadmat(ensure_raw("salinas_corrected.mat"))["salinas_corrected"]
    entries.append(save_array(
        "hsi_salinas_3d",
        np.transpose(m, (2, 0, 1)),  # (204, 512, 217) int16
        origin_codec="CCSDS123",
        source_desc="AVIRIS Salinas Valley (mhaut/HSI-datasets, BSQ int16, 14-bit range)",
        ccsds_eligible=True,
        ccsds_bit_depth=16,
        flac_eligible=True,
    ))

    m = scipy.io.loadmat(ensure_raw("paviaU.mat"))["paviaU"]
    entries.append(save_array(
        "hsi_paviau_3d",
        np.transpose(m, (2, 0, 1)),  # (103, 610, 340) uint16
        origin_codec="CCSDS123",
        source_desc="ROSIS-03 Pavia University (mhaut/HSI-datasets, BSQ uint16, 13-bit range)",
        ccsds_eligible=True,
        ccsds_bit_depth=16,
        flac_eligible=True,
    ))

    # 4-5. Zstd / Silesia Corpus scientific 16-bit medical arrays
    with zipfile.ZipFile(ensure_raw("silesia.zip")) as zf:
        mr_raw = zf.read("mr")
        mr_idx = mr_raw.find(b"\xe0\x7f\x10\x00")
        assert mr_idx >= 0
        mr_arr = np.frombuffer(mr_raw[mr_idx + 8 :], dtype="<u2").reshape(19, 512, 512)
        entries.append(save_array(
            "silesia_mr_3d",
            mr_arr,
            origin_codec="Zstd",
            source_desc="Silesia Corpus `mr` DICOM 16-bit MRI volume (19x512x512 uint16)",
            ccsds_eligible=True,
            ccsds_bit_depth=16,
            flac_eligible=True,
        ))

        xr_raw = zf.read("x-ray")
        xr_arr = np.frombuffer(xr_raw[240 : 240 + 2230 * 1900 * 2], dtype="<u2").reshape(2230, 1900)
        entries.append(save_array(
            "silesia_xray_2d",
            xr_arr,
            origin_codec="Zstd",
            source_desc="Silesia Corpus `x-ray` 16-bit medical X-ray (2230x1900 uint16)",
            ccsds_eligible=True,
            ccsds_bit_depth=16,
            flac_eligible=True,
            png_eligible=True,
        ))

    # 6-9. Blosc2 / ARCO-ERA5 3D float32 climate grids
    for ds_name, var_name, desc in ERA5_VARS:
        arr = fetch_era5_slab(var_name, n_chunks=4)
        has_nan = bool(np.isnan(arr).any())
        entries.append(save_array(
            ds_name,
            arr,
            origin_codec="Blosc2",
            source_desc=desc,
            nodata="NaN" if has_nan else None,
        ))

    # 10-13. PCodec / Devin Smith Air Quality Parquet (pcodec/pcodec arXiv:2502.06112)
    table = pq.read_table(ensure_raw("air_quality.parquet"))
    for ds_name, col_name, flac_ok in [
        ("pco_airq_timestamp_1d", "timestamp", False),
        ("pco_airq_kafkats_1d", "KafkaTimestamp", False),
        ("pco_airq_pm25_1d", "pm_2_5", True),
        ("pco_airq_p03_1d", "p_0_3", True),
    ]:
        arr = table.column(col_name).to_numpy()
        if np.issubdtype(arr.dtype, np.datetime64):
            arr = arr.view("<i8")
        entries.append(save_array(
            ds_name,
            arr,
            origin_codec="PCodec",
            source_desc=f"PCodec Air Quality Parquet `{col_name}` (823,743 rows)",
            flac_eligible=flac_ok,
        ))

    # 14-15. FLAC / Xiph.org Elephants Dream CC-BY 48 kHz 16-bit PCM (t = 120s..180s)
    flac_path = ensure_raw("ED-CM-St-16bit.flac")
    sr = 48000
    start_frame = 120 * sr
    n_frames = 60 * sr  # 2,880,000 frames
    audio, got_sr = sf.read(flac_path, start=start_frame, stop=start_frame + n_frames, dtype="int16")
    assert got_sr == sr and audio.shape == (n_frames, 2)
    entries.append(save_array(
        "xiph_ed_audio_stereo_2d",
        audio,
        origin_codec="FLAC",
        source_desc="Xiph.org Elephants Dream CC-BY 60s 48kHz 16-bit stereo PCM (2880000x2)",
        flac_eligible=True,
    ))
    entries.append(save_array(
        "xiph_ed_audio_mono_1d",
        audio[:, 0],
        origin_codec="FLAC",
        source_desc="Xiph.org Elephants Dream CC-BY 60s 48kHz 16-bit left-ch PCM (2880000)",
        flac_eligible=True,
    ))

    # 16. Categorical 2D land-cover classification (ESA WorldCover 10m 2021 v200, unordered uint8 class IDs)
    wc_path = ensure_raw("ESA_WorldCover_10m_2021_v200_N60E024_Map.tif")
    with tifffile.TiffFile(wc_path) as tf:
        wc_crop = np.ascontiguousarray(tf.pages[0].asarray()[24576:28672, 8192:12288])
    entries.append(save_array(
        "esa_worldcover_2d",
        wc_crop,
        origin_codec="Categorical",
        source_desc="ESA WorldCover 10m 2021 v200 N60E024 (4096x4096 uint8, 9 unordered land-cover classes)",
        png_eligible=True,
    ))

    # 17-21. CF-Conventions lossless preparations of PCodec Air Quality Parquet (verified exact inverse)
    ts_raw = table.column("timestamp").to_numpy().view("<i8")
    kts_raw = table.column("KafkaTimestamp").to_numpy().view("<i8")
    p03_raw = table.column("p_0_3").to_numpy()

    kts_ms = kts_raw // 1_000_000
    assert np.array_equal(kts_ms * 1_000_000, kts_raw), "KafkaTimestamp not exact ms"
    entries.append(save_array(
        "pco_airq_kafkats_cf_1d",
        kts_ms,
        origin_codec="PCodec_CF",
        source_desc="Air Quality `KafkaTimestamp` in CF native ms (`units='milliseconds since 1970-01-01T00:00:00Z'`)",
        is_primary=False,
    ))

    ts_us = ts_raw // 1_000
    assert np.array_equal(ts_us * 1_000, ts_raw), "timestamp not exact us"
    entries.append(save_array(
        "pco_airq_timestamp_cf_1d",
        ts_us,
        origin_codec="PCodec_CF",
        source_desc="Air Quality `timestamp` in CF native us (`units='microseconds since 1970-01-01T00:00:00Z'`)",
        is_primary=False,
    ))

    lag_us = (kts_raw // 1_000 - ts_us).astype("<i4")
    assert np.array_equal((kts_ms * 1_000 - lag_us.astype("<i8")) * 1_000, ts_raw), "ingest lag inverse mismatch"
    entries.append(save_array(
        "pco_airq_ingest_lag_cf_1d",
        lag_us,
        origin_codec="PCodec_CF",
        source_desc="Air Quality Kafka ingestion latency `(KafkaTimestamp - timestamp) // 1000` (CF `units='microseconds'`, i32)",
        is_primary=False,
    ))

    p03_div3 = (p03_raw // 3).astype("<i2")
    assert np.array_equal(p03_div3.astype("<i4") * 3, p03_raw), "p_0_3 not exact multiple of 3"
    entries.append(save_array(
        "pco_airq_p03_cf_1d",
        p03_div3,
        origin_codec="PCodec_CF",
        source_desc="Air Quality `p_0_3` unscaled count (`p_0_3 // 3`, CF `scale_factor=3, add_offset=0`)",
        flac_eligible=True,
        is_primary=False,
    ))

    sensor_cols = [
        "pm_1", "pm_2_5", "pm_10",
        "pm_1_atmosphere", "pm_2_5_atmosphere", "pm_10_atmosphere",
        "p_0_3", "p_0_5", "p_1_0", "p_2_5", "p_5_0", "p_10",
    ]
    sensors_2d = np.ascontiguousarray(np.stack([table.column(c).to_numpy() for c in sensor_cols], axis=1))
    sensors_2d[:, 6] //= 3
    entries.append(save_array(
        "pco_airq_sensors_cf_2d",
        sensors_2d,
        origin_codec="PCodec_CF",
        source_desc="Air Quality all 12 correlated PMS5003 channels as 2D (823743x12 int16, `p_0_3` CF `scale_factor=3`)",
        is_primary=False,
    ))

    total_mb = sum(e["nbytes"] for e in entries) / 1e6
    manifest = {
        "corpus": "lpcodec_heldout_v1",
        "num_arrays": len(entries),
        "total_bytes": sum(e["nbytes"] for e in entries),
        "arrays": entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nDone: {len(entries)} arrays, {total_mb:.2f} MB -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
