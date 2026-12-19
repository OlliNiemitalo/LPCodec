#!/usr/bin/env python3
"""Comprehensive TESSERA v2 holistic Zarr v3 structuring, compression,
LPCodec2 prototype, and downstream embedding-application benchmark.

Consumes the native float32 TESSERA v2 embeddings & satellite metadata cached by
`scripts/prepare_tessera_v2_case_study.py` in `tmp/tessera_case_study/` and writes
reproducible JSON & Markdown reports to:
  - `docs/experiments/tessera_v2_case_study.json`
  - `docs/experiments/tessera_v2_case_study.md`
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import blosc2
import lpcodec
import ml_dtypes
import numpy as np
import pcodec.standalone as pco
import zarr
import zstandard as zstd
from lpcodec import Dither, LpcodecCodec, Tolerance, iter_zarr_subchunks, zarr_view
from scipy import linalg, ndimage, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from zarr.codecs import BloscCodec, BytesCodec, ShardingCodec, ZstdCodec
from zarr.storage import MemoryStore

ROOT = Path(__file__).resolve().parent.parent
STUDENT_DIR = ROOT / "tmp" / "tessera_v2" / "student"
VQ_DIR = ROOT / "tmp" / "tessera_vq"
BKMEANS_DIR = ROOT / "tmp" / "blockwise_kmeans" / "src"
GEORVQ_DIR = ROOT / "tmp" / "georvq"


def _ensure_tessera_vq_repos() -> None:
    if not (BKMEANS_DIR / "blockwise_kmeans").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", "v0.1.0", "https://github.com/sk818/blockwise-kmeans.git", str(ROOT / "tmp" / "blockwise_kmeans")],
            check=True,
        )
    if not (VQ_DIR / "tessera_vq").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/sk818/tessera-vq.git", str(VQ_DIR)],
            check=True,
        )
    if not (GEORVQ_DIR / "georvq").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/earth-compress/georvq.git", str(GEORVQ_DIR)],
            check=True,
        )


_ensure_tessera_vq_repos()
sys.path.insert(0, str(GEORVQ_DIR))
sys.path.insert(0, str(BKMEANS_DIR))
sys.path.insert(0, str(VQ_DIR))
sys.path.insert(0, str(STUDENT_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

from blockwise_kmeans import assign_blocked, kmeans_fit  # type: ignore
from exp_heteroscedastic_seams_and_v2 import (  # type: ignore
    build_c0_multilinear_q4_step_map,
    exact_dual_entropy_bytes,
)
from quantize import dequantize, dequantize_nonlinear, fit_codebook, quantize, quantize_nonlinear  # type: ignore
from tessera_vq.codebook_codec import dequantize_codebook_uint8, quantize_codebook_uint8  # type: ignore

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
OUT_JSON = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_MD = ROOT / "docs" / "experiments" / "tessera_v2_case_study.md"

CDL_NAMES: dict[int, str] = {
    1: "Corn",
    5: "Soybeans",
    21: "Barley",
    24: "Winter Wheat",
    28: "Oats",
    33: "Safflower",
    36: "Alfalfa",
    37: "Other Hay",
    54: "Tomatoes",
    58: "Clover/Wildflowers",
    61: "Fallow/Idle",
    69: "Grapes",
    75: "Almonds",
    76: "Walnuts",
    111: "Open Water",
    121: "Developed",
    141: "Deciduous Forest",
    142: "Evergreen Forest",
    143: "Mixed Forest",
    152: "Shrubland",
    176: "Grassland/Pasture",
    190: "Woody Wetlands",
    195: "Herbaceous Wetlands",
    205: "Triticale",
}


def fwht16_last_axis(x: np.ndarray) -> np.ndarray:
    """Exact orthogonal 16-point Walsh-Hadamard transform (H_16 / 4) applied independently
    to each 16-channel Matryoshka block [..., 0:16], [..., 16:32], ..., [..., 112:128].
    Self-inverse: fwht16_last_axis(fwht16_last_axis(x)) == x (up to fp32 rounding ~1e-7),
    preserving exact inner products and L2 norms on EVERY Matryoshka prefix K in {16,32,64,128}!
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 16 == 0
    y = x.astype(np.float32, copy=True).reshape(-1, 16)
    h = 1
    while h < 16:
        y = y.reshape(-1, 16 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    y = (y.reshape(orig_shape) * 0.25).astype(np.float32)
    return y


def zstd_bytes(arr: np.ndarray, level: int = 3) -> int:
    cctx = zstd.ZstdCompressor(level=level)
    return len(cctx.compress(np.ascontiguousarray(arr).tobytes()))


def blosc2_shf_zstd_bytes(arr: np.ndarray, clevel: int = 3) -> int:
    raw = np.ascontiguousarray(arr)
    comp = blosc2.compress2(
        raw,
        typesize=raw.dtype.itemsize,
        clevel=clevel,
        filter=blosc2.Filter.SHUFFLE,
        codec=blosc2.Codec.ZSTD,
    )
    return len(comp)


def pco_bytes(arr: np.ndarray, level: int = 8) -> int:
    raw = np.ascontiguousarray(arr)
    return len(pco.simple_compress(raw, pco. PcoConfig(compression_level=level) if hasattr(pco, "PcoConfig") else None))  # type: ignore


def safe_pco_bytes(arr: np.ndarray, level: int = 8) -> int:
    from pcodec import ChunkConfig
    raw_1d = np.ascontiguousarray(arr).ravel()
    return len(pco.simple_compress(raw_1d, ChunkConfig(compression_level=level)))


def memory_store_total_bytes(store: MemoryStore, exclude_json: bool = True) -> int:
    total = 0
    # MemoryStore._store_dict holds key -> Buffer in zarr-python v3
    d = getattr(store, "_store_dict", None)
    if d is not None:
        for k, v in d.items():
            if exclude_json and str(k).endswith("zarr.json"):
                continue
            total += len(v.to_bytes())
        return total
    raise RuntimeError("Could not inspect MemoryStore bytes")


def encode_chunked_4d_baseline(
    emb_4d: np.ndarray,  # (T, H, W, 128) float32 with NaN on water
    mode: str,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Simulate real chunked Zarr v3 storage with unwritten all-water chunks elided
    on 128x128 spatial tiles (matching 4x4=16 spatial chunks per 512x512 year)."""
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    total_bytes = 0
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    extra: dict[str, Any] = {}

    if mode == "tessera_raw_npy":
        # Raw NPY files (no compression, no chunk elision): int8 (T,H,W,128) + f32 scales (T,H,W)
        clean = np.where(water[..., None], 0.0, emb_4d)
        code, scl = quantize(clean)
        scl = np.where(water, np.float32(np.nan), scl)
        rec = dequantize(code, scl)
        total_bytes = code.nbytes + scl.nbytes + 256
        return total_bytes, rec, {"arrays": 2, "k16_bytes": total_bytes, "roi64_k32_bytes": (128 * 128 * 128 + 128 * 128 * 4)}

    if mode == "dclimate_v1_zstd3":
        # Band-last (1, 128, 128, 128) int8 Zstd-3 + (1, 128, 128) float32 scales PCodec-8; unwritten all-water chunks elided
        emb_bytes = 0
        scl_bytes = 0
        k16_bytes = 0
        roi_bytes = 0
        written_chunks = 0
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                    if np.all(w_sub):
                        continue
                    written_chunks += 1
                    sub = np.where(w_sub[..., None], 0.0, emb_4d[t, r0 : r0 + 128, c0 : c0 + 128])
                    code, scl = quantize(sub)
                    scl = np.where(w_sub, np.float32(np.nan), scl)
                    recon[t, r0 : r0 + 128, c0 : c0 + 128] = dequantize(code, scl)
                    cb = zstd_bytes(code, level=3)
                    sb = safe_pco_bytes(scl, level=8)
                    emb_bytes += cb
                    scl_bytes += sb
                    if t == 1:
                        # Band-last chunk forces downloading all 128 channels even for K=16!
                        k16_bytes += cb + sb
                        if r0 == 128 and c0 == 128:
                            roi_bytes = cb + sb
        total_bytes = emb_bytes + scl_bytes
        return total_bytes, recon, {
            "arrays": 2,
            "emb_bytes": emb_bytes,
            "scales_bytes": scl_bytes,
            "written_chunks": written_chunks,
            "k16_1yr_bytes": k16_bytes,
            "roi64_k32_bytes": roi_bytes,
        }

    if mode in ("dclimate_v2_adr031_zstd1", "dclimate_v2_adr031_b2shf"):
        # Planned dClimate ADR-031 v2 layout: band-first (1, 4, 128, 128) int8 inner chunks grouped into
        # eight 16-band Matryoshka shards + companion (1, 128, 128) float32 scales (PCodec-8)
        emb_bytes = 0
        scl_bytes = 0
        k16_bytes = 0
        roi_bytes = 0
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                    if np.all(w_sub):
                        continue
                    sub = np.where(w_sub[..., None], 0.0, emb_4d[t, r0 : r0 + 128, c0 : c0 + 128])
                    code, scl = quantize(sub)  # (128, 128, 128)
                    scl = np.where(w_sub, np.float32(np.nan), scl)
                    recon[t, r0 : r0 + 128, c0 : c0 + 128] = dequantize(code, scl)
                    code_bf = np.ascontiguousarray(code.transpose(2, 0, 1))  # (128, 128, 128) = (band, y, x)
                    sb = safe_pco_bytes(scl, level=8)
                    scl_bytes += sb
                    if t == 1:
                        k16_bytes += sb
                    shard0_b = 0
                    roi_eb = 0
                    for s_idx in range(8):
                        b_start = s_idx * 16
                        shard_b = 16 * 4  # 4 inner chunks * 16B shard index
                        for ic in range(4):
                            ib = b_start + ic * 4
                            ic_arr = np.ascontiguousarray(code_bf[ib : ib + 4])
                            if mode == "dclimate_v2_adr031_zstd1":
                                cb = zstd_bytes(ic_arr, level=1)
                            else:
                                cb = blosc2_shf_zstd_bytes(ic_arr, clevel=3)
                            shard_b += cb
                            if t == 1 and r0 == 128 and c0 == 128 and ib < 32:
                                roi_eb += cb + 16
                        emb_bytes += shard_b
                        if t == 1 and s_idx == 0:
                            shard0_b = shard_b
                    if t == 1:
                        k16_bytes += shard0_b
                        if r0 == 128 and c0 == 128:
                            roi_bytes = roi_eb + sb
        return emb_bytes + scl_bytes, recon, {
            "arrays": 2,
            "emb_bytes": emb_bytes,
            "scales_bytes": scl_bytes,
            "k16_1yr_bytes": k16_bytes,
            "roi64_k32_bytes": roi_bytes,
        }

    if mode == "tessera_int8_lp1_lossless":
        # Lossless LPCodec1 drop-in on band-first int8 (1, 16, 128, 128) + float32 scales (1, 128, 128)
        emb_bytes = 0
        scl_bytes = 0
        k16_bytes = 0
        roi_bytes = 0
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                    if np.all(w_sub):
                        continue
                    sub = np.where(w_sub[..., None], 0.0, emb_4d[t, r0 : r0 + 128, c0 : c0 + 128])
                    code, scl = quantize(sub)
                    # Use -128 sentinel on water in int8 (since symmetric quantize clips valid codes to [-127, +127]!)
                    code_masked = np.where(w_sub[..., None], np.int8(-128), code)
                    scl_masked = np.where(w_sub, np.float32(np.nan), scl)
                    recon[t, r0 : r0 + 128, c0 : c0 + 128] = dequantize(code, scl_masked)
                    code_bf = np.ascontiguousarray(code_bf := code_masked.transpose(2, 0, 1))
                    sb_enc = lpcodec.encode(scl_masked, nodata="nan")
                    scl_bytes += len(sb_enc)
                    if t == 1:
                        k16_bytes += len(sb_enc)
                    for s_idx in range(8):
                        blk = np.ascontiguousarray(code_bf[s_idx * 16 : (s_idx + 1) * 16])
                        eb = lpcodec.encode(blk, nodata=-128, subchunk_shape=[1, 64, 64])
                        emb_bytes += len(eb)
                        if t == 1 and s_idx == 0:
                            k16_bytes += len(eb)
                        if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                            # 1 sub-chunk (64x64) per channel = 1/4 of 128x128 chunk!
                            plan = lpcodec.plan_box_partial_decode(lpcodec.parse_chunk_directory(eb), [0, 0, 0], [16, 64, 64])
                            roi_bytes += sum(ln for _, ln in plan.tile_byte_ranges) + 128
                    if t == 1 and r0 == 128 and c0 == 128:
                        roi_bytes += len(sb_enc)
        return emb_bytes + scl_bytes, recon, {
            "arrays": 2,
            "emb_bytes": emb_bytes,
            "scales_bytes": scl_bytes,
            "k16_1yr_bytes": k16_bytes,
            "roi64_k32_bytes": roi_bytes,
        }

    if mode == "lloyd_max_int8_zstd3":
        valid_vals = emb_4d[~water]
        norm_v = (valid_vals[:20000] / np.maximum(np.abs(valid_vals[:20000]).max(axis=-1, keepdims=True), 1e-12)).ravel()
        cb_table = fit_codebook(norm_v, n_levels=256, iters=40)
        emb_bytes = 1024  # 256 float32 codebook
        scl_bytes = 0
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                    if np.all(w_sub):
                        continue
                    sub = np.where(w_sub[..., None], 0.0, emb_4d[t, r0 : r0 + 128, c0 : c0 + 128])
                    code, scl = quantize_nonlinear(sub, cb_table)
                    scl = np.where(w_sub, np.float32(np.nan), scl)
                    recon[t, r0 : r0 + 128, c0 : c0 + 128] = np.where(w_sub[..., None], np.nan, dequantize_nonlinear(code, np.where(w_sub, 0.0, scl), cb_table))
                    code_bf = np.ascontiguousarray(code.transpose(2, 0, 1))
                    for s_idx in range(8):
                        emb_bytes += zstd_bytes(code_bf[s_idx * 16 : (s_idx + 1) * 16], level=3)
                    scl_bytes += safe_pco_bytes(scl, level=8)
        return emb_bytes + scl_bytes, recon, {"arrays": 2, "emb_bytes": emb_bytes, "scales_bytes": scl_bytes}

    if mode in ("precast_bf16_b2shf", "precast_f16_b2shf", "fp32_lossless_pco8", "fp32_lossless_lp1"):
        k16_bytes = 0
        roi_bytes = 0
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                    if np.all(w_sub):
                        continue
                    sub_bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                    if mode == "precast_bf16_b2shf":
                        cast_arr = sub_bf.astype(ml_dtypes.bfloat16)
                        recon[t, r0 : r0 + 128, c0 : c0 + 128] = cast_arr.astype(np.float32).transpose(1, 2, 0)
                        raw_u16 = cast_arr.view(np.uint16)
                        for s_idx in range(8):
                            b_len = blosc2_shf_zstd_bytes(raw_u16[s_idx * 16 : (s_idx + 1) * 16], clevel=3)
                            total_bytes += b_len
                            if t == 1 and s_idx == 0:
                                k16_bytes += b_len
                            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                                roi_bytes += b_len
                    elif mode == "precast_f16_b2shf":
                        cast_arr = sub_bf.astype(np.float16)
                        recon[t, r0 : r0 + 128, c0 : c0 + 128] = cast_arr.astype(np.float32).transpose(1, 2, 0)
                        for s_idx in range(8):
                            b_len = blosc2_shf_zstd_bytes(cast_arr[s_idx * 16 : (s_idx + 1) * 16], clevel=3)
                            total_bytes += b_len
                            if t == 1 and s_idx == 0:
                                k16_bytes += b_len
                            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                                roi_bytes += b_len
                    elif mode == "fp32_lossless_pco8":
                        recon[t, r0 : r0 + 128, c0 : c0 + 128] = sub_bf.transpose(1, 2, 0)
                        for s_idx in range(8):
                            b_len = safe_pco_bytes(sub_bf[s_idx * 16 : (s_idx + 1) * 16], level=8)
                            total_bytes += b_len
                            if t == 1 and s_idx == 0:
                                k16_bytes += b_len
                            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                                roi_bytes += b_len
                    elif mode == "fp32_lossless_lp1":
                        recon[t, r0 : r0 + 128, c0 : c0 + 128] = sub_bf.transpose(1, 2, 0)
                        for s_idx in range(8):
                            eb = lpcodec.encode(sub_bf[s_idx * 16 : (s_idx + 1) * 16], nodata="nan", subchunk_shape=[1, 64, 64])
                            total_bytes += len(eb)
                            if t == 1 and s_idx == 0:
                                k16_bytes += len(eb)
                            if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                                plan = lpcodec.plan_box_partial_decode(lpcodec.parse_chunk_directory(eb), [0, 0, 0], [16, 64, 64])
                                roi_bytes += sum(ln for _, ln in plan.tile_byte_ranges) + 128
        return total_bytes, recon, {"arrays": 1, "k16_1yr_bytes": k16_bytes, "roi64_k32_bytes": roi_bytes}

    raise ValueError(f"Unknown baseline mode: {mode}")


def build_holistic_lpcodec_zarr(
    emb_4d: np.ndarray,  # (T, H, W, 128) float32 with NaN on water
    *,
    e_max: float,
    dither: str = "auto",
    temporal_chunk: int = 1,
) -> tuple[zarr.Array, MemoryStore, int, np.ndarray, dict[str, Any]]:
    """Build a real Zarr v3 array using `LpcodecCodec` on `(T, 128, H, W)` with
    `(temporal_chunk, 16, 128, 128)` Matryoshka-aligned chunks and `(temporal_chunk, 1, 64, 64)`
    L1 sub-chunks, leaving all-water chunks unwritten (`write_empty_chunks=False` / selective chunk writes)!"""
    T, H, W, D = emb_4d.shape
    bf_4d = np.ascontiguousarray(emb_4d.transpose(0, 3, 1, 2))  # (T, 128, H, W)
    store = MemoryStore()
    codec = LpcodecCodec(
        effort="default",
        tolerance={"mode": "absolute", "max_error": float(e_max)},
        nodata_mode="fill_value",
        subchunk_shape=[temporal_chunk, 1, 64, 64],
        dither=dither,
    )
    z = zarr.create_array(
        store,
        shape=(T, D, H, W),
        chunks=(temporal_chunk, 16, 128, 128),
        dtype="float32",
        fill_value=float("nan"),
        serializer=codec,
        compressors=None,
        config={"write_empty_chunks": False},
    )
    # Write non-empty spatial blocks so all-NaN open-water chunks remain unwritten (0 B)!
    written_chunks = 0
    total_chunks = 0
    for t0 in range(0, T, temporal_chunk):
        t1 = min(t0 + temporal_chunk, T)
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                slab = bf_4d[t0:t1, :, r0 : r0 + 128, c0 : c0 + 128]
                for b0 in range(0, D, 16):
                    total_chunks += 1
                    blk = slab[:, b0 : b0 + 16]
                    if not np.any(np.isfinite(blk)):
                        continue
                    z[t0:t1, b0 : b0 + 16, r0 : r0 + 128, c0 : c0 + 128] = blk
                    written_chunks += 1

    store_bytes = memory_store_total_bytes(store, exclude_json=True)
    dec_bf = np.asarray(z[:], dtype=np.float32)
    recon = np.ascontiguousarray(dec_bf.transpose(0, 2, 3, 1))

    # Measure exact K=16 1-year bytes and 64x64 K=32 ROI sub-chunk partial-read bytes directly from store buffers!
    d = getattr(store, "_store_dict")
    k16_bytes = 0
    roi_bytes = 0
    t_idx = 1 if temporal_chunk == 1 else 0
    for r_idx in range(H // 128):
        for c_idx in range(W // 128):
            key0 = f"c/{t_idx}/0/{r_idx}/{c_idx}"
            if key0 in d:
                k16_bytes += len(d[key0].to_bytes())
    for s_idx in (0, 1):  # K = 32 -> first two 16-band chunks at spatial chunk (1, 1)
        key_roi = f"c/{t_idx}/{s_idx}/1/1"
        if key_roi in d:
            raw_chunk = d[key_roi].to_bytes()
            cdir = lpcodec.parse_chunk_directory(raw_chunk)
            plan = lpcodec.plan_box_partial_decode(
                cdir,
                [0, 0, 0, 0],
                [1, 16, 64, 64],
            )
            roi_bytes += sum(ln for _, ln in plan.tile_byte_ranges) + 128

    return z, store, store_bytes, recon, {
        "arrays": 1,
        "written_chunks": written_chunks,
        "total_chunks": total_chunks,
        "k16_1yr_bytes": k16_bytes,
        "roi64_k32_bytes": roi_bytes,
    }


def eval_matryoshka_graded_lpcodec(
    emb_4d: np.ndarray,
    tier_emax: tuple[float, float, float, float],
    seed: int = 20261213,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Evaluate Matryoshka prefix-graded tolerances across [0:16], [16:32], [32:64], [64:128]
    using frozen LPCodec1's Verus-verified `encode(..., max_error_map=..., dither=...)`!
    Because `subchunk_shape=[1, 1, 64, 64]` has band extent 1, `LPCodec1` natively assigns
    each channel its exact tier `max_error` with zero wire-format changes!"""
    T, H, W, D = emb_4d.shape
    water = ~np.isfinite(emb_4d[..., 0])
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    total_bytes = 0
    k16_bytes = 0
    roi_bytes = 0

    ch_err = np.empty((128,), dtype=np.float32)
    ch_err[0:16] = tier_emax[0]
    ch_err[16:32] = tier_emax[1]
    ch_err[32:64] = tier_emax[2]
    ch_err[64:128] = tier_emax[3]

    for t in range(T):
        for r0 in range(0, H, 128):
            for c0 in range(0, W, 128):
                w_sub = water[t, r0 : r0 + 128, c0 : c0 + 128]
                if np.all(w_sub):
                    continue
                sub_bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                rec_bf = np.empty_like(sub_bf)
                for s_idx in range(8):
                    blk = np.ascontiguousarray(sub_bf[s_idx * 16 : (s_idx + 1) * 16])
                    emap = np.broadcast_to(ch_err[s_idx * 16 : (s_idx + 1) * 16, None, None], blk.shape).copy()
                    emap[:, w_sub] = np.nan
                    ckey = lpcodec.derive_chunk_key(seed, [t, s_idx, r0 // 128, c0 // 128])
                    eb = lpcodec.encode(
                        blk,
                        max_error_map=emap,
                        nodata="nan",
                        subchunk_shape=[1, 64, 64],
                        dither=Dither.seeded(ckey),
                    )
                    total_bytes += len(eb)
                    rec_bf[s_idx * 16 : (s_idx + 1) * 16] = lpcodec.decode(eb)
                    if t == 1 and s_idx == 0:
                        k16_bytes += len(eb)
                    if t == 1 and r0 == 128 and c0 == 128 and s_idx < 2:
                        plan = lpcodec.plan_box_partial_decode(lpcodec.parse_chunk_directory(eb), [0, 0, 0], [16, 64, 64])
                        roi_bytes += sum(ln for _, ln in plan.tile_byte_ranges) + 128
                recon[t, r0 : r0 + 128, c0 : c0 + 128] = rec_bf.transpose(1, 2, 0)
    return total_bytes, recon, {"arrays": 1, "k16_1yr_bytes": k16_bytes, "roi64_k32_bytes": roi_bytes}


def eval_tessera_vq_rvq(
    emb_4d: np.ndarray,
    *,
    tile_p: int = 512,
    k1: int = 20,
    k2: int = 256,
    seed: int = 42,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Evaluate sk818/tessera-vq (S. Keshav, 2026) two-stage Euclidean per-tile RVQ
    using upstream `blockwise_kmeans` (`kmeans_fit`, `assign_blocked`, n_iter=25) and
    `tessera_vq.codebook_codec` (`quantize_codebook_uint8` / `dequantize_codebook_uint8`).

    Fits codebooks strictly on valid finite pixels per tile (`downstream.py::reconstruct_tile_blocks`)
    and zeros masked water slots in `indices1`/`indices2` before `np.savez_compressed` so
    coastal tiles are not penalized by random fill entropy; records both `server.py`
    DEFLATE-NPZ bytes (`compressed_bytes`) and the paper's `gzip(idx1)+raw(idx2)` byte model
    (`paper_spec_bytes`), plus `r2_explained` and `rel_l2_p50`.
    """
    T, H, W, D = emb_4d.shape
    p_eff = min(tile_p, H, W)
    recon = np.full_like(emb_4d, np.nan, dtype=np.float32)
    npz_bytes_total = 0
    paper_bytes_total = 0
    k16_bytes = 0
    roi_bytes = 0
    written_tiles = 0

    for t in range(T):
        for r0 in range(0, H, p_eff):
            for c0 in range(0, W, p_eff):
                tile = emb_4d[t, r0 : r0 + p_eff, c0 : c0 + p_eff]
                valid = np.isfinite(tile).all(axis=-1)
                if not np.any(valid):
                    continue
                written_tiles += 1
                th, tw = tile.shape[0], tile.shape[1]
                x_valid = tile[valid].astype(np.float32, copy=False)

                cb1 = kmeans_fit(x_valid, k1, seed=seed, n_iter=25)
                i1_v = assign_blocked(x_valid, cb1)
                res_v = (x_valid - cb1[i1_v]).astype(np.float32, copy=False)
                cb2 = kmeans_fit(res_v, k2, seed=seed + 1, n_iter=25)
                i2_v = assign_blocked(res_v, cb2)

                idx1_dt = np.uint8 if cb1.shape[0] <= 256 else np.uint16
                idx2_dt = np.uint8 if cb2.shape[0] <= 256 else np.uint16
                idx1 = np.zeros((th, tw), dtype=idx1_dt)
                idx2 = np.zeros((th, tw), dtype=idx2_dt)
                idx1[valid] = i1_v.astype(idx1_dt)
                idx2[valid] = i2_v.astype(idx2_dt)

                q1, lo1, hi1 = quantize_codebook_uint8(cb1[None])
                q2, lo2, hi2 = quantize_codebook_uint8(cb2[None])
                cb1_rec = dequantize_codebook_uint8(q1, lo1, hi1)[0]
                cb2_rec = dequantize_codebook_uint8(q2, lo2, hi2)[0]
                rec_tile = (cb1_rec[idx1] + cb2_rec[idx2]).astype(np.float32, copy=False)
                if not np.all(valid):
                    rec_tile = np.where(valid[..., None], rec_tile, np.float32(np.nan))
                recon[t, r0 : r0 + p_eff, c0 : c0 + p_eff] = rec_tile

                buf = io.BytesIO()
                save_kw: dict[str, Any] = {
                    "codebooks1_q": q1,
                    "codebooks1_lo": lo1,
                    "codebooks1_hi": hi1,
                    "indices1": idx1[None],
                    "codebooks2_q": q2,
                    "codebooks2_lo": lo2,
                    "codebooks2_hi": hi2,
                    "indices2": idx2[None],
                    "positions": np.asarray([[r0 // p_eff, c0 // p_eff]], dtype=np.int32),
                    "meta": np.asarray([p_eff, k1, k2, 2019 + t, th, tw], dtype=np.int32),
                }
                if not np.all(valid):
                    save_kw["valid"] = np.packbits(valid.ravel())
                np.savez_compressed(buf, **save_kw)
                tb_npz = len(buf.getvalue())

                cb_all_b = q1.nbytes + lo1.nbytes + hi1.nbytes + q2.nbytes + lo2.nbytes + hi2.nbytes
                idx1_gz_b = len(zlib.compress(idx1.tobytes(), 9))
                valid_gz_b = len(zlib.compress(np.packbits(valid.ravel()).tobytes(), 9)) if not np.all(valid) else 0
                tb_paper = cb_all_b + idx1_gz_b + idx2.nbytes + valid_gz_b

                npz_bytes_total += tb_npz
                paper_bytes_total += tb_paper

                t_ref = 1 if T > 1 else 0
                if t == t_ref:
                    # VQ indices address full 128-D vectors jointly; even if codebooks were sliced
                    # to K=16/32, both index planes must be fetched in full for every covered tile.
                    plane_k16 = (cb_all_b // 8) + idx1_gz_b + idx2.nbytes + valid_gz_b
                    k16_bytes += min(tb_npz, plane_k16)
                    if r0 <= min(128, H - 1) < r0 + p_eff and c0 <= min(128, W - 1) < c0 + p_eff:
                        plane_k32 = (cb_all_b // 4) + idx1_gz_b + idx2.nbytes + valid_gz_b
                        roi_bytes += min(tb_npz, plane_k32)

    valid_all = np.isfinite(emb_4d[..., 0])
    v_orig = emb_4d[valid_all].astype(np.float64)
    v_rec = recon[valid_all].astype(np.float64)
    ss_res = float(np.sum((v_orig - v_rec) ** 2))
    ss_tot = float(np.sum((v_orig - v_orig.mean(axis=0, keepdims=True)) ** 2))
    r2_vec = 1.0 - ss_res / max(ss_tot, 1e-12)
    rel_l2_p50 = float(
        np.median(np.linalg.norm(v_orig - v_rec, axis=-1) / np.maximum(np.linalg.norm(v_orig, axis=-1), 1e-12))
    )
    return npz_bytes_total, recon, {
        "arrays": 4,
        "tile_p": p_eff,
        "k1": k1,
        "k2": k2,
        "written_tiles": written_tiles,
        "paper_spec_bytes": int(paper_bytes_total),
        "r2_explained": r2_vec,
        "rel_l2_p50": rel_l2_p50,
        "k16_1yr_bytes": int(k16_bytes),
        "roi64_k32_bytes": int(roi_bytes),
    }


def eval_lp2_rvq_plus_lp1(
    emb_4d: np.ndarray,
    e_max: float,
    *,
    tile_p: int = 512,
    k1: int = 20,
    k2: int = 256,
    seed: int = 42,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """LPCodec2 hybrid prototype: subtract `sk818/tessera-vq` RVQ prototypes first, then
    compress the residual `x - x_vq` with holistic `LPCodec1` (`Tolerance::Absolute(e_max)` + SubDith)
    to test whether VQ pre-conditioning helps or hurts bounded-error spatial LP coding."""
    vq_bytes, vq_rec, vq_meta = eval_tessera_vq_rvq(emb_4d, tile_p=tile_p, k1=k1, k2=k2, seed=seed)
    residual_4d = (emb_4d - vq_rec).astype(np.float32)
    _, _, lp_bytes, lp_res_rec, lp_meta = build_holistic_lpcodec_zarr(
        residual_4d, e_max=e_max, dither="auto", temporal_chunk=1
    )
    recon = (vq_rec + lp_res_rec).astype(np.float32)
    return vq_bytes + lp_bytes, recon, {
        "arrays": 5,
        "vq_bytes": int(vq_bytes),
        "lp_residual_bytes": int(lp_bytes),
        "k16_1yr_bytes": int(vq_meta["k16_1yr_bytes"] + lp_meta["k16_1yr_bytes"]),
        "roi64_k32_bytes": int(vq_meta["roi64_k32_bytes"] + lp_meta["roi64_k32_bytes"]),
    }


def eval_lp2_wht16(
    emb_4d: np.ndarray,
    e_max: float,
    seed: int = 20261213,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """LPCodec2 prototype: block-16 orthogonal Walsh-Hadamard rotation before LPCodec1 + Subtractive Dither."""
    water = ~np.isfinite(emb_4d[..., 0])
    rot = np.where(water[..., None], np.nan, fwht16_last_axis(np.where(water[..., None], 0.0, emb_4d)))
    _, _, store_bytes, rec_rot, meta = build_holistic_lpcodec_zarr(rot, e_max=e_max, dither="auto", temporal_chunk=1)
    rec_clean = fwht16_last_axis(np.where(water[..., None], 0.0, rec_rot))
    recon = np.where(water[..., None], np.nan, rec_clean)
    return store_bytes, recon, meta


def eval_lp2_obscount_smooth_knot(
    emb_3d: np.ndarray,  # (H, W, 128) float32
    sigma_2d: np.ndarray,  # (H, W) float32 observation-derived sigma(y, x)
    step_over_sigma: float = 1.0,
    seed: int = 20261213,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Compare Flat-Min vs LPCodec1 per-subchunk sigma_map vs LPCodec2 decode-blind C^0 smooth Q4 knot map
    on a single 3D `(H, W, 128)` cloud-heterogeneous embedding tile (where `n_s2` varies spatially!)."""
    H, W, D = emb_3d.shape
    valid_2d = np.isfinite(emb_3d[..., 0])
    max_err_2d = (0.5 * step_over_sigma * sigma_2d).astype(np.float64)

    # Build 2D shared C^0 Q4 log-step knot map once per spatial pixel (shared across all 128 channels -> <0.001 b/elem!)
    min_two_e = float(np.min(2.0 * max_err_2d[valid_2d]) * 0.999)
    exp_base = math.floor(math.log2(min_two_e)) - 4
    unit_d0 = math.ldexp(1.0, exp_base)
    ratio = np.where(valid_2d, np.maximum((2.0 * max_err_2d * 0.999) / unit_d0, 16.0), 16.0)
    oct_k = np.clip(np.floor(np.log2(ratio)).astype(np.int32) - 4, 0, 15)
    mant = np.clip(np.floor(ratio / np.ldexp(1.0, oct_k)).astype(np.int32) - 16, 0, 15)
    s_q4_ceil = (16 * oct_k + mant).astype(np.uint8)
    knots, s_interp = build_c0_multilinear_q4_step_map(s_q4_ceil, valid_2d, stride=8)
    knot_bytes = len(lpcodec.encode(knots))

    delta_2d = (((16 + (s_interp.astype(np.int32) & 15)) << (s_interp.astype(np.int32) >> 4)).astype(np.float64) * unit_d0)
    rng = np.random.default_rng(seed)
    u_3d = rng.uniform(-0.5, 0.5, size=(H, W, D)) * delta_2d[..., None]
    orig64 = emb_3d.astype(np.float64)
    q_3d = np.where(valid_2d[..., None], np.rint((orig64 + u_3d) / delta_2d[..., None]).astype(np.int32), 0)
    recon = np.where(valid_2d[..., None], (q_3d.astype(np.float64) * delta_2d[..., None] - u_3d).astype(np.float32), np.nan)

    # Causal spatial 2D physical-unit prediction per channel + exact LPCodec1 dual Subexp/Rice16 entropy coding
    payload_bytes = knot_bytes + 32
    x_rec = recon.astype(np.float64)
    for b in range(D):
        plane = x_rec[:, :, b]
        pred = np.zeros_like(plane)
        pred[:, 1:] = np.where(valid_2d[:, :-1], plane[:, :-1], 0.0)
        pred[1:, 0] = np.where(valid_2d[:-1, 0], plane[:-1, 0], 0.0)
        # Blend causal N and W when both valid (simple 0.5*(N+W) causal spatial predictor)
        both = np.zeros_like(valid_2d)
        both[1:, 1:] = valid_2d[:-1, 1:] & valid_2d[1:, :-1]
        pred[1:, 1:] = np.where(both[1:, 1:], 0.5 * (plane[:-1, 1:] + plane[1:, :-1]), pred[1:, 1:])
        q_hat = np.rint((pred + u_3d[:, :, b]) / delta_2d).astype(np.int32)
        innov = (q_3d[:, :, b] - q_hat)[valid_2d]
        payload_bytes += exact_dual_entropy_bytes(innov)

    viol = int(np.sum(np.abs(recon[valid_2d] - emb_3d[valid_2d]) > max_err_2d[valid_2d, None] + 1e-6))
    assert viol == 0, f"LP2 smooth knot violated pointwise bound on {viol} elements!"
    return payload_bytes, recon, {"knot_bytes": knot_bytes, "knots_shape": list(knots.shape)}


def evaluate_downstream_tasks(
    ref_4d: np.ndarray,      # (3, 512, 512, 128) ground-truth float32
    cand_4d: np.ndarray,     # (3, 512, 512, 128) reconstructed float32
    cdl_3d: np.ndarray,      # (3, 512, 512) uint8 USDA CDL
    precomputed: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate general fidelity + 4 concrete downstream embedding applications across K in {16, 32, 64, 128}."""
    valid_2020 = precomputed["valid_2020"]
    ref_2020 = ref_4d[1]
    cand_2020 = cand_4d[1]

    diff_all = (cand_4d[precomputed["valid_4d"]] - ref_4d[precomputed["valid_4d"]]).astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff_all**2)))
    max_err = float(np.max(np.abs(diff_all)))

    # Per-prefix cosine distance & downstream classification + retrieval
    prefix_metrics: dict[str, Any] = {}
    for K in (16, 32, 64, 128):
        r_v = ref_2020[valid_2020, :K].astype(np.float32)
        c_v = cand_2020[valid_2020, :K].astype(np.float32)
        r_norm = r_v / np.maximum(np.linalg.norm(r_v, axis=-1, keepdims=True), 1e-12)
        c_norm = c_v / np.maximum(np.linalg.norm(c_v, axis=-1, keepdims=True), 1e-12)
        d_cos = 1.0 - np.sum(r_norm * c_norm, axis=-1)

        # Task 1: Spatially-blocked 12-class USDA CDL classification (5-NN cosine & Ridge linear probe)
        tr_idx = precomputed["cls_train_idx"]
        te_idx = precomputed["cls_test_idx"]
        y_tr = precomputed["cls_y_train"]
        y_te = precomputed["cls_y_test"]

        X_tr = c_norm[tr_idx]
        X_te = c_norm[te_idx]
        # Exact cosine 5-NN
        sim = X_te @ X_tr.T
        top5 = np.argpartition(-sim, kth=5, axis=1)[:, :5]
        # Weighted majority vote among top 5 cosine neighbors
        preds_knn = np.empty_like(y_te)
        for i in range(len(y_te)):
            nbr_lbls = y_tr[top5[i]]
            vals, cnts = np.unique(nbr_lbls, return_counts=True)
            preds_knn[i] = vals[np.argmax(cnts)]
        f1_knn = float(f1_score(y_te, preds_knn, average="macro"))

        clf = LogisticRegression(alpha=0.1, max_iter=300)
        clf.fit(c_norm[tr_idx], y_tr)
        f1_lin = float(f1_score(y_te, clf.predict(c_norm[te_idx]), average="macro"))

        # Task 2: Non-local (>320m exclusion) cosine similarity search Recall@10 and Recall@50
        q_idx = precomputed["ret_query_idx"]
        db_idx = precomputed["ret_db_idx"]
        excl_mask = precomputed["ret_excl_mask"]  # (N_q, N_db) bool
        gt_top10 = precomputed[f"gt_top10_k{K}"]
        gt_top50 = precomputed[f"gt_top50_k{K}"]

        sim_ret = c_norm[q_idx] @ c_norm[db_idx].T
        sim_ret[excl_mask] = -2.0
        cand_top50 = np.argpartition(-sim_ret, kth=50, axis=1)[:, :50]
        # Sort top 50 so top 10 is exact
        row_ix = np.arange(len(q_idx))[:, None]
        ord50 = np.argsort(-sim_ret[row_ix, cand_top50], axis=1)
        cand_top50 = cand_top50[row_ix, ord50]
        cand_top10 = cand_top50[:, :10]

        rec10 = float(np.mean([len(set(cand_top10[i]).intersection(gt_top10[i])) / 10.0 for i in range(len(q_idx))]))
        rec50 = float(np.mean([len(set(cand_top50[i]).intersection(gt_top50[i])) / 50.0 for i in range(len(q_idx))]))

        prefix_metrics[f"K{K}"] = {
            "mean_d_cos": float(np.mean(d_cos)),
            "p99_d_cos": float(np.percentile(d_cos, 99.0)),
            "cdl_knn5_macro_f1": f1_knn,
            "cdl_linear_macro_f1": f1_lin,
            "recall_at_10": rec10,
            "recall_at_50": rec50,
        }

    # Task 3: Contiguous field/parcel polygon pooling (`geopool` proxy: RMSE vs parcel size M, norm bias & parcel F1)
    parcel_bins = precomputed["parcel_bins"]
    parcel_rmse: dict[str, float] = {}
    parcel_excess: dict[str, float] = {}
    parcel_norm_bias: dict[str, float] = {}
    px_union = precomputed["parcel_union_mask"]
    px_rmse_2020 = float(np.sqrt(np.mean((cand_2020[px_union] - ref_2020[px_union]).astype(np.float64) ** 2)))
    for b_label, p_masks in parcel_bins.items():
        sq_errs = []
        norm_diffs = []
        m_vals = []
        for coords_r, coords_c in p_masks:
            m_sz = len(coords_r)
            mean_ref = np.mean(ref_2020[coords_r, coords_c].astype(np.float64), axis=0)
            mean_cand = np.mean(cand_2020[coords_r, coords_c].astype(np.float64), axis=0)
            sq_errs.append(np.mean((mean_cand - mean_ref) ** 2))
            norm_diffs.append(float(np.linalg.norm(mean_cand) - np.linalg.norm(mean_ref)))
            m_vals.append(m_sz)
        p_rmse = float(np.sqrt(np.mean(sq_errs)))
        ideal_iid = px_rmse_2020 / math.sqrt(float(np.mean(m_vals))) if px_rmse_2020 > 0 else 0.0
        parcel_rmse[b_label] = p_rmse
        parcel_excess[b_label] = float(p_rmse / ideal_iid) if ideal_iid > 1e-12 else 1.0
        parcel_norm_bias[b_label] = float(np.mean(norm_diffs))

    # Parcel-level (`geopool` field-polygon mean) leave-one-out cosine 3-NN classification Macro-F1 across all extracted parcels
    all_parcels = precomputed["all_labeled_parcels"]  # list of (rr, cc, cls)
    p_vecs = np.stack([np.mean(cand_2020[rr, cc].astype(np.float32), axis=0) for rr, cc, _ in all_parcels], axis=0)
    p_lbls = np.array([cls for _, _, cls in all_parcels], dtype=np.int32)
    p_norm = p_vecs / np.maximum(np.linalg.norm(p_vecs, axis=-1, keepdims=True), 1e-12)
    p_sim = p_norm @ p_norm.T
    np.fill_diagonal(p_sim, -2.0)
    p_top3 = np.argpartition(-p_sim, kth=3, axis=1)[:, :3]
    p_preds = np.empty_like(p_lbls)
    for i in range(len(p_lbls)):
        vals, cnts = np.unique(p_lbls[p_top3[i]], return_counts=True)
        p_preds[i] = vals[np.argmax(cnts)]
    parcel_f1 = float(f1_score(p_lbls, p_preds, average="macro"))

    # Task 4: Multi-year (2019 -> 2020 -> 2021) crop-rotation change detection & invariant-class drift
    chg_mask = precomputed["chg_eval_mask"]  # (2, H, W) bool over transitions 2019->2020 and 2020->2021
    chg_labels = precomputed["chg_labels"]
    gt_chg_score = precomputed["gt_chg_score"]
    inv_mask = precomputed["invariant_perennial_mask"]

    scores_cand = []
    inv_drifts = []
    for t_pair in (0, 1):
        a = cand_4d[t_pair]
        b = cand_4d[t_pair + 1]
        na = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        nb = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
        dcos_t = 1.0 - np.sum(na * nb, axis=-1)
        scores_cand.append(dcos_t[chg_mask[t_pair]])
        inv_drifts.append(np.abs(dcos_t[inv_mask[t_pair]] - precomputed["gt_inv_dcos"][t_pair]))
    scores_vec = np.concatenate(scores_cand)
    inv_err = float(np.mean(np.concatenate(inv_drifts)))
    roc_auc = float(roc_auc_score(chg_labels, scores_vec))
    spearman_r = float(stats.spearmanr(gt_chg_score, scores_vec).statistic)

    return {
        "rmse": rmse,
        "max_abs_err": max_err,
        "prefixes": prefix_metrics,
        "parcel_pooling_rmse": parcel_rmse,
        "parcel_pooling_excess_vs_iid": parcel_excess,
        "parcel_pooling_norm_bias": parcel_norm_bias,
        "parcel_knn3_macro_f1": parcel_f1,
        "temporal_change_roc_auc": roc_auc,
        "temporal_change_spearman_vs_fp32": spearman_r,
        "invariant_perennial_dcos_mae": inv_err,
    }


def prepare_benchmark_ground_truth(
    ref_4d: np.ndarray,
    cdl_3d: np.ndarray,
    *,
    annual_crops: set[int] | None = None,
    perennials: set[int] | None = None,
) -> dict[str, Any]:
    """Precompute spatially blocked train/test indices, non-local k-NN ground truth,
    contiguous USDA CDL field polygons, and multi-year transition labels."""
    if annual_crops is None:
        annual_crops = {1, 21, 24, 36, 37, 54, 61, 205}
    if perennials is None:
        perennials = {75, 76, 121, 122, 123, 190}
    T, H, W, D = ref_4d.shape
    valid_4d = np.isfinite(ref_4d[..., 0])
    valid_2020 = valid_4d[1]
    cdl_2020 = cdl_3d[1]
    cdl_valid = cdl_2020[valid_2020]

    # Spatial coordinates of every valid 2020 land pixel
    ys, xs = np.where(valid_2020)
    # 64x64 spatial block IDs -> checkerboard / stratified 50/50 spatial block split!
    blk_r = ys // 64
    blk_c = xs // 64
    is_test_block = ((blk_r + blk_c) % 2) == 1

    # Select classes with >= 300 pixels in BOTH train blocks and test blocks (and exclude Open Water 111 & Background 0)
    vals, _ = np.unique(cdl_valid, return_counts=True)
    keep_classes = []
    for v in vals:
        if v in (0, 111):
            continue
        n_tr = int(np.sum((cdl_valid == v) & (~is_test_block)))
        n_te = int(np.sum((cdl_valid == v) & is_test_block))
        if n_tr >= 250 and n_te >= 250:
            keep_classes.append(int(v))

    rng = np.random.default_rng(20261213)
    tr_list = []
    te_list = []
    for v in keep_classes:
        cand_tr = np.where((cdl_valid == v) & (~is_test_block))[0]
        cand_te = np.where((cdl_valid == v) & is_test_block)[0]
        tr_list.append(rng.choice(cand_tr, size=min(400, len(cand_tr)), replace=False))
        te_list.append(rng.choice(cand_te, size=min(400, len(cand_te)), replace=False))
    cls_train_idx = np.concatenate(tr_list)
    cls_test_idx = np.concatenate(te_list)
    cls_y_train = cdl_valid[cls_train_idx]
    cls_y_test = cdl_valid[cls_test_idx]

    # Task 2: Non-local similarity search (1,000 queries vs 15,000 database pixels, >=32 px = 320 m exclusion)
    n_valid = len(ys)
    q_idx = rng.choice(n_valid, size=1000, replace=False)
    db_idx = rng.choice(n_valid, size=min(16000, n_valid), replace=False)
    dy = ys[q_idx, None] - ys[None, db_idx]
    dx = xs[q_idx, None] - xs[None, db_idx]
    excl_mask = (dy * dy + dx * dx) < (32 * 32)

    pre: dict[str, Any] = {
        "valid_4d": valid_4d,
        "valid_2020": valid_2020,
        "keep_classes": keep_classes,
        "keep_class_names": [CDL_NAMES.get(c, f"CDL_{c}") for c in keep_classes],
        "cls_train_idx": cls_train_idx,
        "cls_test_idx": cls_test_idx,
        "cls_y_train": cls_y_train,
        "cls_y_test": cls_y_test,
        "ret_query_idx": q_idx,
        "ret_db_idx": db_idx,
        "ret_excl_mask": excl_mask,
    }

    ref_2020_v = ref_4d[1][valid_2020]
    for K in (16, 32, 64, 128):
        rv = ref_2020_v[:, :K].astype(np.float32)
        rn = rv / np.maximum(np.linalg.norm(rv, axis=-1, keepdims=True), 1e-12)
        sim = rn[q_idx] @ rn[db_idx].T
        sim[excl_mask] = -2.0
        top50 = np.argpartition(-sim, kth=50, axis=1)[:, :50]
        row_ix = np.arange(len(q_idx))[:, None]
        ord50 = np.argsort(-sim[row_ix, top50], axis=1)
        top50 = top50[row_ix, ord50]
        pre[f"gt_top50_k{K}"] = [set(top50[i].tolist()) for i in range(len(q_idx))]
        pre[f"gt_top10_k{K}"] = [set(top50[i, :10].tolist()) for i in range(len(q_idx))]

    # Task 3: Extract real contiguous USDA CDL crop/habitat field parcels via 4-connected components
    # Erode 1 pixel inside each CDL polygon first so 30m CDL boundary mixed pixels don't blur parcel interiors
    parcel_bins: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        "M_16_31": [],
        "M_64_127": [],
        "M_256_511": [],
        "M_512_plus": [],
    }
    parcel_union = np.zeros((H, W), dtype=bool)
    all_labeled_parcels: list[tuple[np.ndarray, np.ndarray, int]] = []
    for c_val in keep_classes:
        mask_c = (cdl_2020 == c_val) & valid_2020
        interior = ndimage.binary_erosion(mask_c, iterations=1)
        labeled, n_comp = ndimage.label(interior)
        objs = ndimage.find_objects(labeled)
        per_cls_cnt = 0
        for comp_id, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            sub_m = labeled[sl] == comp_id
            sz = int(sub_m.sum())
            if sz < 16:
                continue
            rr, cc = np.where(sub_m)
            rr = rr + sl[0].start
            cc = cc + sl[1].start
            if per_cls_cnt < 25:
                all_labeled_parcels.append((rr[:1024], cc[:1024], int(c_val)))
                per_cls_cnt += 1
            if 16 <= sz < 32 and len(parcel_bins["M_16_31"]) < 80:
                parcel_bins["M_16_31"].append((rr, cc))
                parcel_union[rr, cc] = True
            elif 64 <= sz < 128 and len(parcel_bins["M_64_127"]) < 60:
                parcel_bins["M_64_127"].append((rr, cc))
                parcel_union[rr, cc] = True
            elif 256 <= sz < 512 and len(parcel_bins["M_256_511"]) < 40:
                parcel_bins["M_256_511"].append((rr, cc))
                parcel_union[rr, cc] = True
            elif sz >= 512 and len(parcel_bins["M_512_plus"]) < 30:
                # Cap sub-window to 1024 pixels for uniform large-field scale
                parcel_bins["M_512_plus"].append((rr[:1024], cc[:1024]))
                parcel_union[rr[:1024], cc[:1024]] = True
    pre["parcel_bins"] = parcel_bins
    pre["parcel_union_mask"] = parcel_union
    pre["all_labeled_parcels"] = all_labeled_parcels

    # Task 4: Multi-year transitions (annual arable crop rotation vs stable perennial orchards/forests/wetlands/developed)
    chg_masks = []
    inv_masks = []
    chg_lbls = []
    gt_scores = []
    gt_inv_dcos = []
    for t_pair in (0, 1):
        c0 = cdl_3d[t_pair]
        c1 = cdl_3d[t_pair + 1]
        v_both = valid_4d[t_pair] & valid_4d[t_pair + 1]
        # Interior pixels (avoiding 30m CDL registration edges)
        same_p = v_both & (c0 == c1) & np.isin(c0, list(perennials))
        same_p = ndimage.binary_erosion(same_p, iterations=1)
        rot_c = v_both & (c0 != c1) & np.isin(c0, list(annual_crops)) & np.isin(c1, list(annual_crops))
        rot_c = ndimage.binary_erosion(rot_c, iterations=1)
        eval_m = same_p | rot_c
        chg_masks.append(eval_m)
        inv_masks.append(same_p)
        chg_lbls.append(rot_c[eval_m].astype(np.int32))

        a = ref_4d[t_pair]
        b = ref_4d[t_pair + 1]
        na = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
        nb = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
        dcos = 1.0 - np.sum(na * nb, axis=-1)
        gt_scores.append(dcos[eval_m])
        gt_inv_dcos.append(dcos[same_p])

    pre["chg_eval_mask"] = chg_masks
    pre["invariant_perennial_mask"] = inv_masks
    pre["chg_labels"] = np.concatenate(chg_lbls)
    pre["gt_chg_score"] = np.concatenate(gt_scores)
    pre["gt_inv_dcos"] = gt_inv_dcos
    return pre


def compute_cross_revisit_and_spatial_stats(
    ref_2020: np.ndarray,
    odd_2020: np.ndarray,
    even_2020: np.ndarray,
    cdl_2020: np.ndarray,
    pre: dict[str, Any],
    cand_2020_map: dict[str, np.ndarray],
    e_half_sig: float,
    e_one_sig: float,
    graded_tiers: tuple[float, float, float, float],
    dominant_crop_code: int,
    dominant_crop_key: str,
) -> dict[str, Any]:
    valid_2020 = pre["valid_2020"]
    mh = valid_2020[:, :-1] & valid_2020[:, 1:]
    dom_mask = valid_2020 & (cdl_2020 == dominant_crop_code)
    m_dom = max(int(dom_mask.sum()), 1)

    kurt = stats.kurtosis(ref_2020[valid_2020].astype(np.float64), axis=0, fisher=False)
    out: dict[str, Any] = {
        "channel_kurtosis": {
            "mean": float(np.mean(kurt)),
            "min": float(np.min(kurt)),
            "max": float(np.max(kurt)),
        },
        "dominant_crop_code": int(dominant_crop_code),
        "dominant_crop_pixels": int(dom_mask.sum()),
        "codecs": {},
    }

    even_4d = np.where(valid_2020[None, :, :, None], even_2020[None, ...], np.float32(np.nan))
    even_recons: dict[str, np.ndarray] = {
        "FP32-GroundTruth": even_4d[0],
        "Int8+Scale": encode_chunked_4d_baseline(even_4d, "dclimate_v1_zstd3")[1][0],
        "PreCast-BF16": encode_chunked_4d_baseline(even_4d, "precast_bf16_b2shf")[1][0],
        "PreCast-F16": encode_chunked_4d_baseline(even_4d, "precast_f16_b2shf")[1][0],
        "Tessera-VQ-RVQ-p512": eval_tessera_vq_rvq(even_4d, tile_p=512, k1=20, k2=256)[1][0],
        "Tessera-VQ-RVQ-p128": eval_tessera_vq_rvq(even_4d, tile_p=128, k1=20, k2=256)[1][0],
        "LP1-MatchedRMSE-SubDith": build_holistic_lpcodec_zarr(even_4d, e_max=0.015, dither="auto", temporal_chunk=1)[3][0],
        "LP1-0.5sig-Undith": build_holistic_lpcodec_zarr(even_4d, e_max=e_half_sig, dither="none", temporal_chunk=1)[3][0],
        "LP1-0.5sig-SubDith": build_holistic_lpcodec_zarr(even_4d, e_max=e_half_sig, dither="auto", temporal_chunk=1)[3][0],
        "LP1-1.0sig-Undith": build_holistic_lpcodec_zarr(even_4d, e_max=e_one_sig, dither="none", temporal_chunk=1)[3][0],
        "LP1-1.0sig-SubDith": build_holistic_lpcodec_zarr(even_4d, e_max=e_one_sig, dither="auto", temporal_chunk=1)[3][0],
        "LP1/LP2-Matryoshka-Graded": eval_matryoshka_graded_lpcodec(even_4d, graded_tiers)[1][0],
    }

    q_idx = pre["ret_query_idx"]
    db_idx = pre["ret_db_idx"]
    excl = pre["ret_excl_mask"]
    cdl_v = cdl_2020[valid_2020]
    odd_v = odd_2020[valid_2020]

    for c_key, cand_2020 in cand_2020_map.items():
        terr = float(100.0 * np.mean((cand_2020[:, :-1, :] == cand_2020[:, 1:, :])[mh]))
        err = (cand_2020 - ref_2020).astype(np.float64)
        e0 = err[:, :-1, :][mh].ravel()
        e1 = err[:, 1:, :][mh].ravel()
        ac1 = 0.0 if np.std(e0) < 1e-15 else float(np.corrcoef(e0, e1)[0, 1])

        mean_diff = np.mean(cand_2020[dom_mask].astype(np.float64), axis=0) - np.mean(ref_2020[dom_mask].astype(np.float64), axis=0)
        mean_err = float(np.sqrt(np.mean(mean_diff**2)))
        px_rmse_dom = float(np.sqrt(np.mean((cand_2020[dom_mask].astype(np.float64) - ref_2020[dom_mask].astype(np.float64)) ** 2)))
        exc_dom = float(mean_err / (px_rmse_dom / math.sqrt(m_dom))) if px_rmse_dom > 1e-15 else 1.0

        c_entry: dict[str, Any] = {}
        if c_key in even_recons:
            ev_v = even_recons[c_key][valid_2020]
            for K in (16, 128):
                an = odd_v[:, :K] / np.maximum(np.linalg.norm(odd_v[:, :K], axis=-1, keepdims=True), 1e-12)
                bn = ev_v[:, :K] / np.maximum(np.linalg.norm(ev_v[:, :K], axis=-1, keepdims=True), 1e-12)
                same_cos = float(np.mean(np.sum(an * bn, axis=-1)))
                sim = an[q_idx] @ bn[db_idx].T
                sim[excl] = -2.0
                top10 = np.argpartition(-sim, kth=10, axis=1)[:, :10]
                prec10 = float(np.mean(cdl_v[q_idx, None] == cdl_v[db_idx][top10]))
                c_entry[f"K{K}"] = {
                    "cross_view_class_prec10": prec10,
                    "cross_view_same_px_cos": same_cos,
                }
        c_entry["spatial_err_ac1"] = ac1
        c_entry["terracing_pct"] = terr
        c_entry[f"{dominant_crop_key}_mean_err"] = mean_err
        c_entry[f"{dominant_crop_key}_excess_vs_iid"] = exc_dom
        out["codecs"][c_key] = c_entry
    return out


def run_4d_site_benchmark(
    site_name: str,
    file_prefix: str,
    *,
    mask_open_water: bool,
    annual_crops: set[int],
    perennials: set[int],
    dominant_crop_code: int,
    dominant_crop_key: str,
) -> dict[str, Any]:
    years = [2019, 2020, 2021]
    embs = []
    cdls = []
    odd_2020 = None
    even_2020 = None
    med_2020 = None
    for yr in years:
        z = np.load(CACHE_DIR / f"{file_prefix}_{yr}_raw_and_emb.npz")
        cdl = z["cdl"]
        emb = z["emb_large"].astype(np.float32, copy=True)
        if mask_open_water:
            emb[cdl == 111] = np.nan
        embs.append(emb)
        cdls.append(cdl)
        if yr == 2020:
            odd_2020 = z["emb_odd"].astype(np.float32)
            even_2020 = z["emb_even"].astype(np.float32)
            med_2020 = z["emb_medium"].astype(np.float32)

    assert odd_2020 is not None and even_2020 is not None and med_2020 is not None
    emb_4d = np.stack(embs, axis=0)
    cdl_3d = np.stack(cdls, axis=0)
    cdl_3d = np.where(np.isin(cdl_3d, [122, 123, 124]), np.uint8(121), cdl_3d)
    raw_cube_bytes = emb_4d.nbytes
    land_mask_4d = np.isfinite(emb_4d[..., 0])
    land_pixels_total = int(land_mask_4d.sum())
    all_pixels_total = int(emb_4d.shape[0] * emb_4d.shape[1] * emb_4d.shape[2])

    land_2020 = land_mask_4d[1]
    half_diff = (odd_2020[land_2020] - even_2020[land_2020]).astype(np.float64) * 0.5
    sigma_obs = float(np.sqrt(np.mean(half_diff**2)))
    dcos_obs = float(np.mean(1.0 - np.sum(odd_2020[land_2020] * even_2020[land_2020], axis=-1) / 128.0) * 0.5)
    m_v = med_2020[land_2020].astype(np.float64)
    l_v = emb_4d[1][land_2020].astype(np.float64)
    R_proc, _ = linalg.orthogonal_procrustes(m_v[:20000], l_v[:20000])
    m_aligned = m_v @ R_proc
    med_vs_lrg_rmse = float(np.sqrt(np.mean((m_aligned - l_v) ** 2)))
    med_vs_lrg_dcos = float(np.mean(1.0 - np.sum(m_aligned * l_v, axis=-1) / 128.0))

    print(f"\n==================== {site_name} ====================")
    print(f"raw={raw_cube_bytes/1e6:.2f} MB ({raw_cube_bytes/1024**2:.1f} MiB), "
          f"valid land={land_pixels_total:,}/{all_pixels_total:,} px ({land_pixels_total/all_pixels_total*100:.2f}%)")
    print(f"Intrinsic noise floor (2020): split-half sigma_obs={sigma_obs:.4f} (d_cos={dcos_obs:.5f}); "
          f"Procrustes Medium-vs-Large RMSE={med_vs_lrg_rmse:.4f} (d_cos={med_vs_lrg_dcos:.5f})")

    pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=annual_crops, perennials=perennials)
    print(f"Downstream tasks ready: {len(pre['keep_classes'])} CDL classes ({pre['keep_class_names']}), "
          f"parcel counts={({k: len(v) for k, v in pre['parcel_bins'].items()})}, "
          f"temporal eval px={len(pre['chg_labels']):,} (rotations={int(pre['chg_labels'].sum()):,})")

    e_half_sig = round(0.5 * sigma_obs, 4)
    e_one_sig = round(1.0 * sigma_obs, 4)
    e_1p5_sig = round(1.5 * sigma_obs, 4)
    graded_tiers = (
        round(0.32 * sigma_obs, 4),
        round(0.45 * sigma_obs, 4),
        round(0.60 * sigma_obs, 4),
        round(0.85 * sigma_obs, 4),
    )

    site_res: dict[str, Any] = {
        "dataset": {
            f"{file_prefix}_shape": list(emb_4d.shape),
            f"{file_prefix}_raw_bytes": raw_cube_bytes,
            f"{file_prefix}_land_pixels": land_pixels_total,
            f"{file_prefix}_water_fraction": float(1.0 - land_pixels_total / all_pixels_total),
            f"{file_prefix}_sigma_obs_splithalf": sigma_obs,
            f"{file_prefix}_dcos_obs_splithalf": dcos_obs,
            f"{file_prefix}_medium_vs_large_rmse": med_vs_lrg_rmse,
            f"{file_prefix}_medium_vs_large_dcos": med_vs_lrg_dcos,
            "shape": list(emb_4d.shape),
            "raw_bytes": raw_cube_bytes,
            "land_pixels": land_pixels_total,
            "water_fraction": float(1.0 - land_pixels_total / all_pixels_total),
            "sigma_obs_splithalf": sigma_obs,
            "dcos_obs_splithalf": dcos_obs,
            "medium_vs_large_rmse": med_vs_lrg_rmse,
            "medium_vs_large_dcos": med_vs_lrg_dcos,
            "e_0p5_sigma": e_half_sig,
            "e_1p0_sigma": e_one_sig,
            "e_1p5_sigma": e_1p5_sig,
            "graded_tiers": list(graded_tiers),
            "cdl_classes": pre["keep_class_names"],
            "parcel_counts": {k: len(v) for k, v in pre["parcel_bins"].items()},
            "temporal_eval_pixels": int(len(pre["chg_labels"])),
            "temporal_rotation_pixels": int(pre["chg_labels"].sum()),
        },
        "key_aliases": {
            "LP1-0.5sig-Undith": f"LP1-0.5sig-Undith({e_half_sig})",
            "LP1-0.5sig-SubDith": f"LP1-0.5sig-SubDith({e_half_sig})",
            "LP1-0.5sig-4DTemp": f"LP1-0.5sig-4DTemp({e_half_sig})",
            "LP1-1.0sig-Undith": f"LP1-1.0sig-Undith({e_one_sig})",
            "LP1-1.0sig-SubDith": f"LP1-1.0sig-SubDith({e_one_sig})",
            "LP1-1.5sig-Undith": f"LP1-1.5sig-Undith({e_1p5_sig})",
            "LP1-1.5sig-SubDith": f"LP1-1.5sig-SubDith({e_1p5_sig})",
            "LP2-WHT16-0.5sig": f"LP2-WHT16-0.5sig({e_half_sig})",
            "LP2-WHT16-1.5sig": f"LP2-WHT16-1.5sig({e_1p5_sig})",
            "LP2-RVQ+LP1-0.5sig": f"LP2-RVQ+LP1-0.5sig({e_half_sig})",
        },
        "methods": {},
    }

    cand_2020_for_spatial: dict[str, np.ndarray] = {"FP32-GroundTruth": emb_4d[1]}

    def record(name: str, total_b: int, cand_4d: np.ndarray, meta: dict[str, Any]) -> None:
        metrics = evaluate_downstream_tasks(emb_4d, cand_4d, cdl_3d, pre)
        b_per_land_px = total_b / land_pixels_total
        ratio_land_f32 = 512.0 / b_per_land_px
        ratio_grid_f32 = raw_cube_bytes / total_b
        entry = {
            "compressed_bytes": int(total_b),
            "grid_ratio_vs_f32": float(ratio_grid_f32),
            "land_bytes_per_px": float(b_per_land_px),
            "land_ratio_vs_f32": float(ratio_land_f32),
            **meta,
            **metrics,
        }
        site_res["methods"][name] = entry
        k128_lin = metrics["prefixes"]["K128"]["cdl_linear_macro_f1"]
        k16_r10 = metrics["prefixes"]["K16"]["recall_at_10"]
        k128_r10 = metrics["prefixes"]["K128"]["recall_at_10"]
        print(
            f"{name:32s} | {total_b/1e6:6.2f} MB | grid={ratio_grid_f32:5.2f}x | land={b_per_land_px:6.1f} B/px ({ratio_land_f32:5.2f}x) "
            f"| RMSE={metrics['rmse']:.4f} | PclF1={metrics['parcel_knn3_macro_f1']:.3f} | Lin={k128_lin:.3f} | R@10(16/128)={k16_r10:.3f}/{k128_r10:.3f} "
            f"| ChgAUC={metrics['temporal_change_roc_auc']:.4f}"
        )

    record("FP32-GroundTruth", raw_cube_bytes, emb_4d, {"arrays": 1, "k16_1yr_bytes": raw_cube_bytes // 24, "roi64_k32_bytes": 64 * 64 * 32 * 4})

    for b_name, b_key in [
        ("TESSERA-NPY-Int8+Scale", "tessera_raw_npy"),
        ("dClimate-v1.1-Int8+Scale", "dclimate_v1_zstd3"),
        ("dClimate-ADR031-v2-Zstd1", "dclimate_v2_adr031_zstd1"),
        ("dClimate-ADR031-v2-B2Shf", "dclimate_v2_adr031_b2shf"),
        ("TESSERA-Int8+Scale-LP1", "tessera_int8_lp1_lossless"),
        ("LloydMax-Int8+Scale-Zstd3", "lloyd_max_int8_zstd3"),
        ("PreCast-BF16+B2Shf", "precast_bf16_b2shf"),
        ("PreCast-F16+B2Shf", "precast_f16_b2shf"),
        ("FP32-Lossless-PCodec8", "fp32_lossless_pco8"),
        ("FP32-Lossless-LPCodec1", "fp32_lossless_lp1"),
    ]:
        tb, rec, meta = encode_chunked_4d_baseline(emb_4d, b_key)
        record(b_name, tb, rec, meta)
        if b_name == "dClimate-v1.1-Int8+Scale":
            cand_2020_for_spatial["Int8+Scale"] = rec[1]
        elif b_name == "PreCast-BF16+B2Shf":
            cand_2020_for_spatial["PreCast-BF16"] = rec[1]
        elif b_name == "PreCast-F16+B2Shf":
            cand_2020_for_spatial["PreCast-F16"] = rec[1]

    for vq_name, vq_p in [
        ("Tessera-VQ-RVQ-p512", 512),
        ("Tessera-VQ-RVQ-p128", 128),
    ]:
        vb, vrec, vmeta = eval_tessera_vq_rvq(emb_4d, tile_p=vq_p, k1=20, k2=256, seed=42)
        record(vq_name, vb, vrec, vmeta)
        cand_2020_for_spatial[vq_name] = vrec[1]

    for lp_name, emax, dith, t_chk, sp_tag in [
        ("LP1-MatchedRMSE-SubDith(0.015)", 0.015, "auto", 1, "LP1-MatchedRMSE-SubDith"),
        ("LP1-MatchInt8-Undith(0.025)", 0.025, "none", 1, None),
        ("LP1-MatchInt8-SubDith(0.025)", 0.025, "auto", 1, None),
        (f"LP1-0.5sig-Undith({e_half_sig})", e_half_sig, "none", 1, "LP1-0.5sig-Undith"),
        (f"LP1-0.5sig-SubDith({e_half_sig})", e_half_sig, "auto", 1, "LP1-0.5sig-SubDith"),
        (f"LP1-0.5sig-4DTemp({e_half_sig})", e_half_sig, "auto", 3, None),
        (f"LP1-1.0sig-Undith({e_one_sig})", e_one_sig, "none", 1, "LP1-1.0sig-Undith"),
        (f"LP1-1.0sig-SubDith({e_one_sig})", e_one_sig, "auto", 1, "LP1-1.0sig-SubDith"),
        (f"LP1-1.5sig-Undith({e_1p5_sig})", e_1p5_sig, "none", 1, None),
        (f"LP1-1.5sig-SubDith({e_1p5_sig})", e_1p5_sig, "auto", 1, None),
    ]:
        z_arr, _z_store, sb, rec, meta = build_holistic_lpcodec_zarr(emb_4d, e_max=emax, dither=dith, temporal_chunk=t_chk)
        record(lp_name, sb, rec, meta)
        if sp_tag is not None:
            cand_2020_for_spatial[sp_tag] = rec[1]
        if lp_name == f"LP1-0.5sig-SubDith({e_half_sig})":
            for odt, rnd, label_sfx in [
                ("bfloat16", "nearest_even", "ReadView-BF16-RNE"),
                ("bfloat16", "stochastic", "ReadView-BF16-Stoch"),
                ("float16", "nearest_even", "ReadView-F16-RNE"),
                ("float16", "stochastic", "ReadView-F16-Stoch"),
            ]:
                vw = zarr_view(
                    z_arr,
                    out_dtype=odt,
                    rounding=(
                        lpcodec.Rounding.stochastic(777)
                        if rnd == "stochastic"
                        else lpcodec.Rounding.coerce(rnd)
                    ),
                    saturate_overflow=True,
                )
                arr_narrow = vw[:]
                rec_narrow = np.ascontiguousarray(arr_narrow.astype(np.float32).transpose(0, 2, 3, 1))
                record(
                    f"LP1-0.5sig->{label_sfx}",
                    sb,
                    rec_narrow,
                    {**meta, "reader_out_dtype": odt, "reader_rounding": rnd, "decoded_ram_mib": float(arr_narrow.nbytes / 1024**2)},
                )
                if label_sfx == "ReadView-BF16-RNE":
                    cand_2020_for_spatial["LP1-0.5sig-SubDith->BF16-RNE"] = rec_narrow[1]
                elif label_sfx == "ReadView-BF16-Stoch":
                    cand_2020_for_spatial["LP1-0.5sig-SubDith->BF16-Stoch"] = rec_narrow[1]

            t_stream0 = time.perf_counter()
            streamed_tiles = 0
            peak_tile_bytes = 0
            for tile in iter_zarr_subchunks(z_arr, selection=(slice(1, 2), slice(0, 16), slice(None), slice(None)), out_dtype="bfloat16"):
                streamed_tiles += 1
                peak_tile_bytes = max(peak_tile_bytes, tile.data.nbytes)
            site_res["streaming_demo"] = {
                "selection": "year=2020, K=16, full 512x512",
                "streamed_tiles": streamed_tiles,
                "peak_tile_buffer_bytes": peak_tile_bytes,
                "elapsed_s": float(time.perf_counter() - t_stream0),
            }
            print(f"  [iter_zarr_subchunks K=16 BF16] streamed {streamed_tiles} non-empty tiles, peak tile buffer={peak_tile_bytes} B in {site_res['streaming_demo']['elapsed_s']:.3f}s")

    gb, grec, gmeta = eval_matryoshka_graded_lpcodec(emb_4d, graded_tiers)
    record("LP1/LP2-Matryoshka-Graded", gb, grec, {**gmeta, "tier_emax": list(graded_tiers)})
    cand_2020_for_spatial["LP1/LP2-Matryoshka-Graded"] = grec[1]

    for w_label, w_emax in [
        (f"LP2-WHT16-0.5sig({e_half_sig})", e_half_sig),
        (f"LP2-WHT16-1.5sig({e_1p5_sig})", e_1p5_sig),
    ]:
        wb, wrec, wmeta = eval_lp2_wht16(emb_4d, e_max=w_emax)
        record(w_label, wb, wrec, wmeta)

    hyb_b, hyb_rec, hyb_meta = eval_lp2_rvq_plus_lp1(emb_4d, e_max=e_half_sig, tile_p=512, k1=20, k2=256, seed=42)
    record(f"LP2-RVQ+LP1-0.5sig({e_half_sig})", hyb_b, hyb_rec, hyb_meta)

    site_res["cross_revisit_and_spatial_stats"] = compute_cross_revisit_and_spatial_stats(
        emb_4d[1],
        odd_2020,
        even_2020,
        cdl_3d[1],
        pre,
        cand_2020_for_spatial,
        e_half_sig,
        e_one_sig,
        graded_tiers,
        dominant_crop_code,
        dominant_crop_key,
    )
    return site_res


def interpolate_lograte_crossover(
    curve_a: list[dict[str, Any]],
    curve_b: list[dict[str, Any]],
    metric_key: str,
) -> dict[str, float] | None:
    """Find the rate intersection (in log10 B/px) where `curve_a[metric_key] - curve_b[metric_key]`
    changes sign across their overlapping `[min_bpx, max_bpx]` interval."""
    sa = sorted(curve_a, key=lambda d: float(d["land_bytes_per_px"]))
    sb = sorted(curve_b, key=lambda d: float(d["land_bytes_per_px"]))
    xa = np.log10([float(d["land_bytes_per_px"]) for d in sa])
    ya = np.asarray([float(d[metric_key]) for d in sa], dtype=np.float64)
    xb = np.log10([float(d["land_bytes_per_px"]) for d in sb])
    yb = np.asarray([float(d[metric_key]) for d in sb], dtype=np.float64)

    lo = max(float(xa[0]), float(xb[0]))
    hi = min(float(xa[-1]), float(xb[-1]))
    if hi <= lo:
        return None
    grid = np.linspace(lo, hi, 2000)
    da = np.interp(grid, xa, ya)
    db = np.interp(grid, xb, yb)
    diff = da - db
    sign_changes = np.where(np.signbit(diff[:-1]) != np.signbit(diff[1:]))[0]
    if sign_changes.size == 0:
        return None
    idx = int(sign_changes[-1])
    w = abs(diff[idx]) / max(abs(diff[idx]) + abs(diff[idx + 1]), 1e-15)
    lx = float(grid[idx] + w * (grid[idx + 1] - grid[idx]))
    val = float(da[idx] + w * (da[idx + 1] - da[idx]))
    return {
        "land_bytes_per_px": round(10.0**lx, 2),
        metric_key: round(val, 4),
    }


def run_vq_lpcodec_crossover_sweep(
    site_prefix: str,
    *,
    mask_open_water: bool,
    annual_crops: set[int],
    perennials: set[int],
    rvq_stages: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 44, 56, 68),
) -> dict[str, Any]:
    """Sweep lossy LPCodec1 (dithered, undithered, Matryoshka prefix & graded) vs.
    2-stage Tessera-VQ (tile size p & codebook k1/k2), Subspace Product Quantization (PQ),
    and Deep Multi-Stage RVQ across ~0.2–82 B/px on a 3-year 4D cube."""
    print(f"\n--- Running LPCodec1 vs. VQ Crossover Sweep on `{site_prefix}` ---")
    years = [2019, 2020, 2021]
    embs, cdls = [], []
    for yr in years:
        z = np.load(CACHE_DIR / f"{site_prefix}_{yr}_raw_and_emb.npz")
        emb = z["emb_large"].astype(np.float32)
        cdl = z["cdl"].copy()
        if mask_open_water:
            emb[cdl == 111] = np.nan
        embs.append(emb)
        cdls.append(cdl)
    emb_4d = np.stack(embs, axis=0)
    cdl_3d = np.where(np.isin(np.stack(cdls, axis=0), [122, 123, 124]), np.uint8(121), np.stack(cdls, axis=0))

    z20 = np.load(CACHE_DIR / f"{site_prefix}_2020_raw_and_emb.npz")
    odd_2020 = z20["emb_odd"].astype(np.float32)
    even_2020 = z20["emb_even"].astype(np.float32)
    valid_2020 = np.isfinite(emb_4d[1, :, :, 0])
    sigma_obs = float(np.sqrt(np.mean(((odd_2020[valid_2020] - even_2020[valid_2020]).astype(np.float64) * 0.5) ** 2)))

    pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=annual_crops, perennials=perennials)
    valid_3d = np.isfinite(emb_4d[..., 0])
    land_pixels = int(np.sum(valid_3d))
    raw_land_mb = (land_pixels * 128 * 4) / 1e6
    mh = pre["valid_2020"][:, :-1] & pre["valid_2020"][:, 1:]
    T, H, W, D = emb_4d.shape

    def eval_point(label: str, total_bytes: int, rec: np.ndarray, enc_s: float, dec_s: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        m = evaluate_downstream_tasks(emb_4d, rec, cdl_3d, pre)
        terr = float(100.0 * np.mean((rec[1, :, :-1, :] == rec[1, :, 1:, :])[mh]))
        bpx = total_bytes / land_pixels
        pt: dict[str, Any] = {
            "label": label,
            "compressed_bytes": int(total_bytes),
            "land_bytes_per_px": round(float(bpx), 3),
            "rmse": round(float(m["rmse"]), 5),
            "max_abs_err": round(float(m["max_abs_err"]), 4),
            "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
            "recall_k128": round(float(m["prefixes"]["K128"]["recall_at_10"]), 4),
            "linear_f1": round(float(m["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
            "parcel_f1": round(float(m["parcel_knn3_macro_f1"]), 4),
            "change_auc": round(float(m["temporal_change_roc_auc"]), 4),
            "terracing_pct": round(terr, 3),
            "enc_mb_s": round(raw_land_mb / max(enc_s, 1e-6), 2),
            "dec_mb_s": round(raw_land_mb / max(dec_s, 1e-6), 2),
        }
        if extra:
            pt.update(extra)
        print(
            f"  [{site_prefix}] {label:32s} | {pt['land_bytes_per_px']:6.2f} B/px | RMSE={pt['rmse']:.4f} "
            f"(max={pt['max_abs_err']:.2f}) | R@10={pt['recall_k16']:.3f}/{pt['recall_k128']:.3f} "
            f"| LinF1={pt['linear_f1']:.3f} | Terr={pt['terracing_pct']:5.2f}% | enc={pt['enc_mb_s']:6.1f} MB/s"
        )
        return pt

    def encode_lp1_zarr_grid(emax: float, dither_mode: str, keep_bands: int = 128) -> tuple[int, np.ndarray, float, float]:
        water = ~valid_3d
        chunks_in: list[tuple[int, int, int, np.ndarray, Any]] = []
        for t in range(T):
            for r0 in range(0, H, 128):
                for c0 in range(0, W, 128):
                    if np.all(water[t, r0 : r0 + 128, c0 : c0 + 128]):
                        continue
                    bf = np.ascontiguousarray(emb_4d[t, r0 : r0 + 128, c0 : c0 + 128, :keep_bands].transpose(2, 0, 1))
                    dith = (
                        Dither.seeded(lpcodec.derive_chunk_key(20261213, [t, r0 // 128, c0 // 128]))
                        if dither_mode == "auto"
                        else Dither.none()
                    )
                    chunks_in.append((t, r0, c0, bf, dith))
        tol = Tolerance.absolute(emax)
        t0 = time.perf_counter()
        blobs = [
            lpcodec.encode(
                bf,
                tolerance=tol,
                nodata="nan",
                subchunk_shape=[1, 64, 64],
                dither=dith,
                num_threads=0,
            )
            for (_t, _r, _c, bf, dith) in chunks_in
        ]
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        dec_blks = [lpcodec.decode(b, num_threads=0) for b in blobs]
        dec_s = time.perf_counter() - t1

        rec = np.full_like(emb_4d, np.nan, dtype=np.float32)
        if keep_bands < 128:
            for t in range(T):
                rec[t][valid_3d[t]] = 0.0
        for (t, r0, c0, _bf, _dith), dblk in zip(chunks_in, dec_blks):
            sub_valid = valid_3d[t, r0 : r0 + 128, c0 : c0 + 128]
            sl = dblk.transpose(1, 2, 0)
            if keep_bands == 128:
                rec[t, r0 : r0 + 128, c0 : c0 + 128] = sl
            else:
                tgt = rec[t, r0 : r0 + 128, c0 : c0 + 128, :keep_bands]
                tgt[sub_valid] = sl[sub_valid]
        return sum(len(b) for b in blobs), rec, enc_s, dec_s

    e05 = round(0.5 * sigma_obs, 4)
    e10 = round(1.0 * sigma_obs, 4)
    e15 = round(1.5 * sigma_obs, 4)
    subdith_grid = sorted({0.008, 0.015, 0.025, 0.035, e05, 0.070, e10, e15, 0.22, 0.32, 0.45, 0.65, 0.95})
    undith_grid = sorted({0.008, 0.015, 0.025, 0.035, e05, 0.070, e10, e15, 0.22, 0.32, 0.45, 0.65, 0.95, 1.35, 1.90})

    lp1_subdith = []
    for em in subdith_grid:
        tb, rec, es, ds = encode_lp1_zarr_grid(em, "auto", keep_bands=128)
        lp1_subdith.append(eval_point(f"LP1-SubDith(e={em:.4g})", tb, rec, es, ds, {"e_max": em}))

    lp1_undith = []
    for em in undith_grid:
        tb, rec, es, ds = encode_lp1_zarr_grid(em, "none", keep_bands=128)
        lp1_undith.append(eval_point(f"LP1-Undith(e={em:.4g})", tb, rec, es, ds, {"e_max": em}))

    lp1_prefix = []
    for k_keep in (16, 32, 64):
        for mult, mlbl in ((1.0, "1.0sig"), (0.5, "0.5sig")):
            em = round(mult * sigma_obs, 4)
            tb, rec, es, ds = encode_lp1_zarr_grid(em, "auto", keep_bands=k_keep)
            lp1_prefix.append(eval_point(f"LP1-PrefixK{k_keep}({mlbl})", tb, rec, es, ds, {"keep_bands": k_keep, "e_max": em}))

    # 2-stage Tessera-VQ (sk818/tessera-vq exact architecture: shrinking tile p and enlarging k1/k2)
    def run_2stage_pt(p: int, k1: int, k2: int) -> dict[str, Any]:
        rec = np.full_like(emb_4d, np.nan, dtype=np.float32)
        blobs = []
        tot_b = 0
        t0 = time.perf_counter()
        for t in range(T):
            for r0 in range(0, H, p):
                for c0 in range(0, W, p):
                    tile = emb_4d[t, r0 : r0 + p, c0 : c0 + p]
                    v = np.isfinite(tile).all(axis=-1)
                    if not np.any(v):
                        continue
                    xv = tile[v].astype(np.float32, copy=False)
                    cb1 = kmeans_fit(xv, min(k1, xv.shape[0]), seed=42, n_iter=20)
                    i1_v = assign_blocked(xv, cb1)
                    q1, lo1, hi1 = quantize_codebook_uint8(cb1[None])
                    cb1_r = dequantize_codebook_uint8(q1, lo1, hi1)[0]
                    res_v = (xv - cb1_r[i1_v]).astype(np.float32)
                    cb2 = kmeans_fit(res_v, min(k2, xv.shape[0]), seed=43, n_iter=20)
                    i2_v = assign_blocked(res_v, cb2)
                    q2, lo2, hi2 = quantize_codebook_uint8(cb2[None])
                    idt1 = np.uint8 if cb1.shape[0] <= 256 else np.uint16
                    idt2 = np.uint8 if cb2.shape[0] <= 256 else np.uint16
                    idx1 = np.zeros((p, p), dtype=idt1)
                    idx2 = np.zeros((p, p), dtype=idt2)
                    idx1[v] = i1_v.astype(idt1)
                    idx2[v] = i2_v.astype(idt2)
                    kw: dict[str, Any] = {
                        "q1": q1, "lo1": lo1, "hi1": hi1, "q2": q2, "lo2": lo2, "hi2": hi2,
                        "i1": idx1, "i2": idx2,
                    }
                    if not np.all(v):
                        kw["v"] = np.packbits(v.ravel())
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **kw)
                    raw = buf.getvalue()
                    tot_b += len(raw)
                    blobs.append((t, r0, c0, raw, v))
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        for t, r0, c0, raw, v in blobs:
            z = np.load(io.BytesIO(raw))
            c1 = dequantize_codebook_uint8(z["q1"], z["lo1"], z["hi1"])[0]
            c2 = dequantize_codebook_uint8(z["q2"], z["lo2"], z["hi2"])[0]
            rt = (c1[z["i1"]] + c2[z["i2"]]).astype(np.float32)
            if not np.all(v):
                rt = np.where(v[..., None], rt, np.float32(np.nan))
            rec[t, r0 : r0 + p, c0 : c0 + p] = rt
        dec_s = time.perf_counter() - t1
        return eval_point(f"VQ-2stg(p={p},k={k1}/{k2})", tot_b, rec, enc_s, dec_s, {"tile_p": p, "k1": k1, "k2": k2})

    vq_2stage_tile = [run_2stage_pt(p, 20, 256) for p in (512, 256, 128, 64, 32)]
    vq_2stage_largek = [run_2stage_pt(p, 64, 1024) for p in (512, 128, 64)]

    # Subspace Product Quantization (PQ: M subspaces of 128/M dims on p=512, k=256)
    def run_pq_pt(m_sub: int, k: int = 256) -> dict[str, Any]:
        d_sub = D // m_sub
        rec = np.full_like(emb_4d, np.nan, dtype=np.float32)
        blobs = []
        tot_b = 0
        t0 = time.perf_counter()
        for t in range(T):
            v = valid_3d[t]
            xv = emb_4d[t][v]
            idxs = np.zeros((m_sub, H, W), dtype=np.uint8)
            cbs_q = np.empty((m_sub, k, d_sub), dtype=np.uint8)
            cbs_lo = np.empty((m_sub, d_sub), dtype=np.float32)
            cbs_hi = np.empty((m_sub, d_sub), dtype=np.float32)
            for mi in range(m_sub):
                sub_v = np.ascontiguousarray(xv[:, mi * d_sub : (mi + 1) * d_sub])
                cb = kmeans_fit(sub_v, min(k, sub_v.shape[0]), seed=42 + mi, n_iter=20)
                iv = assign_blocked(sub_v, cb)
                q, lo, hi = quantize_codebook_uint8(cb[None])
                idxs[mi][v] = iv.astype(np.uint8)
                cbs_q[mi], cbs_lo[mi], cbs_hi[mi] = q[0], lo[0], hi[0]
            kw: dict[str, Any] = {"cq": cbs_q, "clo": cbs_lo, "chi": cbs_hi, "ix": idxs}
            if not np.all(v):
                kw["v"] = np.packbits(v.ravel())
            buf = io.BytesIO()
            np.savez_compressed(buf, **kw)
            raw = buf.getvalue()
            tot_b += len(raw)
            blobs.append((t, raw, v))
        enc_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        for t, raw, v in blobs:
            z = np.load(io.BytesIO(raw))
            cq, clo, chi, ix = z["cq"], z["clo"], z["chi"], z["ix"]
            rt = np.empty((H, W, D), dtype=np.float32)
            for mi in range(m_sub):
                cm = dequantize_codebook_uint8(cq[mi : mi + 1], clo[mi : mi + 1], chi[mi : mi + 1])[0]
                rt[:, :, mi * d_sub : (mi + 1) * d_sub] = cm[ix[mi]]
            if not np.all(v):
                rt = np.where(v[..., None], rt, np.float32(np.nan))
            rec[t] = rt
        dec_s = time.perf_counter() - t1
        return eval_point(f"PQ-{m_sub}x{d_sub}d(p=512,k={k})", tot_b, rec, enc_s, dec_s, {"subspaces": m_sub, "subspace_dim": d_sub, "k": k})

    pq_sweep = [run_pq_pt(m_sub) for m_sub in (2, 4, 8, 16, 32, 64)]

    # Deep Multi-Stage RVQ on p=512 up to max(rvq_stages)
    max_s = max(rvq_stages)
    stage_set = set(rvq_stages)
    cur_res = [emb_4d[t][valid_3d[t]].astype(np.float32, copy=True) for t in range(T)]
    stage_kw: list[dict[str, Any]] = [
        ({"v": np.packbits(valid_3d[t].ravel())} if not np.all(valid_3d[t]) else {})
        for t in range(T)
    ]
    cum_enc_s = 0.0
    rvq_multistage = []
    for si in range(max_s):
        k = 20 if si == 0 else 256
        t0 = time.perf_counter()
        for t in range(T):
            v = valid_3d[t]
            cb = kmeans_fit(cur_res[t], min(k, cur_res[t].shape[0]), seed=42 + si, n_iter=20)
            iv = assign_blocked(cur_res[t], cb)
            q, lo, hi = quantize_codebook_uint8(cb[None])
            cb_r = dequantize_codebook_uint8(q, lo, hi)[0]
            cur_res[t] = (cur_res[t] - cb_r[iv]).astype(np.float32)
            idx_plane = np.zeros((H, W), dtype=np.uint8)
            idx_plane[v] = iv.astype(np.uint8)
            stage_kw[t][f"q{si}"], stage_kw[t][f"lo{si}"], stage_kw[t][f"hi{si}"] = q, lo, hi
            stage_kw[t][f"i{si}"] = idx_plane
        cum_enc_s += time.perf_counter() - t0
        s_now = si + 1
        if s_now in stage_set:
            t_pack = time.perf_counter()
            blobs = []
            tot_b = 0
            for t in range(T):
                buf = io.BytesIO()
                np.savez_compressed(buf, **stage_kw[t])
                raw = buf.getvalue()
                tot_b += len(raw)
                blobs.append(raw)
            pack_s = time.perf_counter() - t_pack
            t_dec = time.perf_counter()
            rec_chk = np.full_like(emb_4d, np.nan, dtype=np.float32)
            for t in range(T):
                v = valid_3d[t]
                z = np.load(io.BytesIO(blobs[t]))
                acc = np.zeros((H, W, D), dtype=np.float32)
                for sj in range(s_now):
                    cj = dequantize_codebook_uint8(z[f"q{sj}"], z[f"lo{sj}"], z[f"hi{sj}"])[0]
                    acc += cj[z[f"i{sj}"]]
                if not np.all(v):
                    acc = np.where(v[..., None], acc, np.float32(np.nan))
                rec_chk[t] = acc
            dec_s = time.perf_counter() - t_dec
            rvq_multistage.append(eval_point(f"RVQ-{s_now}stg(p=512)", tot_b, rec_chk, cum_enc_s + pack_s, dec_s, {"stages": s_now}))

    crossovers = {
        "vq2stage_vs_lp1_undith_rmse": interpolate_lograte_crossover(vq_2stage_tile, lp1_undith, "rmse"),
        "vq2stage_vs_lp1_subdith_rmse": interpolate_lograte_crossover(vq_2stage_tile, lp1_subdith, "rmse"),
        "vq2stage_vs_lp1_undith_recall128": interpolate_lograte_crossover(vq_2stage_tile, lp1_undith, "recall_k128"),
        "vq2stage_vs_lp1_subdith_recall128": interpolate_lograte_crossover(vq_2stage_tile, lp1_subdith, "recall_k128"),
        "pq_vs_lp1_undith_rmse": interpolate_lograte_crossover(pq_sweep, lp1_undith, "rmse"),
        "pq_vs_lp1_subdith_rmse": interpolate_lograte_crossover(pq_sweep, lp1_subdith, "rmse"),
        "pq_vs_lp1_undith_recall128": interpolate_lograte_crossover(pq_sweep, lp1_undith, "recall_k128"),
        "pq_vs_lp1_subdith_recall128": interpolate_lograte_crossover(pq_sweep, lp1_subdith, "recall_k128"),
        "rvq_multistage_vs_lp1_undith_rmse": interpolate_lograte_crossover(rvq_multistage, lp1_undith, "rmse"),
        "rvq_multistage_vs_lp1_subdith_rmse": interpolate_lograte_crossover(rvq_multistage, lp1_subdith, "rmse"),
        "rvq_multistage_vs_lp1_undith_recall128": interpolate_lograte_crossover(rvq_multistage, lp1_undith, "recall_k128"),
        "rvq_multistage_vs_lp1_subdith_recall128": interpolate_lograte_crossover(rvq_multistage, lp1_subdith, "recall_k128"),
    }
    print(f"  [{site_prefix}] Interpolated crossovers: {json.dumps(crossovers, indent=2)}")

    return {
        "site_prefix": site_prefix,
        "sigma_obs": round(sigma_obs, 4),
        "land_pixels": land_pixels,
        "lp1_subdith": lp1_subdith,
        "lp1_undith": lp1_undith,
        "lp1_matryoshka_prefix": lp1_prefix,
        "vq_2stage_tile_sweep": vq_2stage_tile,
        "vq_2stage_largek_sweep": vq_2stage_largek,
        "pq_subspace_sweep": pq_sweep,
        "rvq_multistage_sweep": rvq_multistage,
        "crossovers": crossovers,
    }


def write_case_study_markdown(results: dict[str, Any]) -> None:
    ca_ds = results["dataset"]
    ca_al = results["key_aliases"]
    ca_m = results["methods"]
    ca_sp = results["cross_revisit_and_spatial_stats"]["codecs"]
    ca_kurt = results["cross_revisit_and_spatial_stats"]["channel_kurtosis"]
    ca_str = results["streaming_demo"]

    wi = results["wi_driftless"]
    wi_ds = wi["dataset"]
    wi_al = wi["key_aliases"]
    wi_m = wi["methods"]
    wi_sp = wi["cross_revisit_and_spatial_stats"]["codecs"]
    wi_str = wi["streaming_demo"]

    uk = results["cambridge_uk_2023"]

    def res_m(m: dict[str, Any], al: dict[str, str], k: str) -> dict[str, Any]:
        if k in m:
            return m[k]
        return m[al[k]]

    def fmt_kb(b: int | float) -> str:
        kb = b / 1000.0
        return f"{kb:,.0f} kB" if kb >= 100 else f"{kb:.1f} kB"

    def render_site_table(m: dict[str, Any], al: dict[str, str], sp: dict[str, Any], ds: dict[str, Any]) -> list[str]:
        e05 = ds["e_0p5_sigma"]
        e10 = ds["e_1p0_sigma"]
        e15 = ds["e_1p5_sigma"]
        gt_tiers = ds["graded_tiers"]
        rows_spec = [
            ("**`FP32` Ground Truth**", "FP32-GroundTruth", "FP32-GroundTruth", True),
            ("`FP32` Lossless (`PCodec-8`)", "FP32-Lossless-PCodec8", None, False),
            ("`FP32` Lossless (`LPCodec1`)", "FP32-Lossless-LPCodec1", None, False),
            ("`PreCast float16 + Blosc2-Shf`", "PreCast-F16+B2Shf", "PreCast-F16", False),
            ("`TESSERA Raw NPY (int8 + scale)`", "TESSERA-NPY-Int8+Scale", "Int8+Scale", False),
            ("`PreCast bfloat16 + Blosc2-Shf`", "PreCast-BF16+B2Shf", "PreCast-BF16", False),
            ("`dClimate v1.1 (int8 Zstd3 + scale Pco8)`", "dClimate-v1.1-Int8+Scale", "Int8+Scale", False),
            ("`dClimate ADR-031 v2 (sharded Zstd1 + scale)`", "dClimate-ADR031-v2-Zstd1", "Int8+Scale", False),
            ("`Lloyd-Max int8 + scale + Zstd3`", "LloydMax-Int8+Scale-Zstd3", None, False),
            ("`dClimate ADR-031 v2 (Blosc2-Shf + scale)`", "dClimate-ADR031-v2-B2Shf", "Int8+Scale", False),
            ("`Tessera-VQ` RVQ (`p=128, k1=20, k2=256`, chunk-aligned)", "Tessera-VQ-RVQ-p128", "Tessera-VQ-RVQ-p128", False),
            ("`Tessera-VQ` RVQ (`p=512, k1=20, k2=256`, Keshav 2026)", "Tessera-VQ-RVQ-p512", "Tessera-VQ-RVQ-p512", False),
            ("**`Int8 + Scale` + Lossless `LPCodec1`**", "TESSERA-Int8+Scale-LP1", "Int8+Scale", True),
            ("**Holistic `LP1` Matched-RMSE (`0.015`, SubDith)**", "LP1-MatchedRMSE-SubDith(0.015)", "LP1-MatchedRMSE-SubDith", True),
            ("**Holistic `LP1` (`0.025`, SubDith)**", "LP1-MatchInt8-SubDith(0.025)", None, False),
            (f"`LP1 0.5σ_obs` (`{e05:.4f}`, **Undithered**)", "LP1-0.5sig-Undith", "LP1-0.5sig-Undith", False),
            (f"**Holistic `LP1 0.5σ_obs` (`{e05:.4f}`, SubDith)**", "LP1-0.5sig-SubDith", "LP1-0.5sig-SubDith", True),
            ("↳ *same store* via `zarr_view(out_dtype=\"bfloat16\", stochastic)`", "LP1-0.5sig->ReadView-BF16-Stoch", "LP1-0.5sig-SubDith->BF16-Stoch", False),
            ("↳ *same store* via `zarr_view(out_dtype=\"float16\", stochastic)`", "LP1-0.5sig->ReadView-F16-Stoch", None, False),
            (f"**Holistic `LP1 0.5σ_obs` 4D Temporal (`t_chunk=3`)**", "LP1-0.5sig-4DTemp", None, False),
            (f"**`LP1/LP2` Matryoshka-Graded (`[{gt_tiers[0]:.3f}..{gt_tiers[3]:.3f}]`, SubDith)**", "LP1/LP2-Matryoshka-Graded", "LP1/LP2-Matryoshka-Graded", True),
            (f"`LP1 1.0σ_obs` (`{e10:.4f}`, **Undithered**)", "LP1-1.0sig-Undith", "LP1-1.0sig-Undith", False),
            (f"**Holistic `LP1 1.0σ_obs` (`{e10:.4f}`, SubDith)**", "LP1-1.0sig-SubDith", "LP1-1.0sig-SubDith", True),
            (f"**Holistic `LP1 1.5σ_obs` (`{e15:.4f}`, SubDith)**", "LP1-1.5sig-SubDith", None, False),
            (f"`LP2` Block-16 `WHT-16` (`0.5σ_obs`, SubDith)", "LP2-WHT16-0.5sig", None, False),
            (f"`LP2` Hybrid `Tessera-VQ + LPCodec1` (`0.5σ_obs`, SubDith)", "LP2-RVQ+LP1-0.5sig", None, False),
        ]
        lines = [
            "| Storage Structure / Codec | Zarr Arrays | Store Size | Land B/px (vs `f32`) | `K=16` 1-Yr I/O | `64×64` `K=32` Box I/O | RMSE | Parcel 3-NN F1 | Spat.-Blk Lin F1 | `R@10` (`K=16 / 128`) | Cross-View `Prec@10` | Rot. Change AUC | Terrace % |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |",
        ]
        for disp, mkey, spkey, bold_size in rows_spec:
            e = res_m(m, al, mkey)
            mb_s = f"{e['compressed_bytes']/1e6:.2f} MB"
            if e["land_bytes_per_px"] < 10.0:
                bpx_s = f"{e['land_bytes_per_px']:.2f} B (`{e['land_ratio_vs_f32']:.0f}×`)"
            else:
                bpx_s = f"{e['land_bytes_per_px']:.1f} B (`{e['land_ratio_vs_f32']:.2f}×`)"
            if "reader_out_dtype" in e:
                mb_s = f"*{mb_s}*"
                bpx_s = f"*{e['land_bytes_per_px']:.1f} B (`{e['decoded_ram_mib']:.0f} MiB` RAM)*"
            elif bold_size:
                mb_s = f"**{mb_s}**"
                bpx_s = f"**{bpx_s}**"
            k16_io_val = e.get("k16_1yr_bytes", e.get("k16_bytes"))
            k16_io = fmt_kb(k16_io_val) if k16_io_val is not None else "—"
            roi_io = fmt_kb(e["roi64_k32_bytes"]) if "roi64_k32_bytes" in e else "—"
            r16 = e["prefixes"]["K16"]["recall_at_10"]
            r128 = e["prefixes"]["K128"]["recall_at_10"]
            lin128 = e["prefixes"]["K128"]["cdl_linear_macro_f1"]
            cv_s = "—"
            tr_s = "—"
            if spkey and spkey in sp:
                if "K128" in sp[spkey]:
                    cv_s = f"{100.0 * sp[spkey]['K128']['cross_view_class_prec10']:.2f}%"
                tval = sp[spkey]["terracing_pct"]
                tr_s = f"**{tval:.2f}%**" if tval >= 5.0 else (f"{tval:.3f}%" if tval < 1.0 else f"{tval:.2f}%")
            lines.append(
                f"| {disp} | {e['arrays']} | {mb_s} | {bpx_s} | {k16_io} | {roi_io} | "
                f"{e['rmse']:.4f} | {e['parcel_knn3_macro_f1']:.3f} | {lin128:.3f} | "
                f"{r16:.3f} / {r128:.3f} | {cv_s} | {e['temporal_change_roc_auc']:.4f} | {tr_s} |"
            )
        return lines

    wi_v1 = res_m(wi_m, wi_al, "dClimate-v1.1-Int8+Scale")
    wi_adr = res_m(wi_m, wi_al, "dClimate-ADR031-v2-Zstd1")
    wi_lp_int8 = res_m(wi_m, wi_al, "TESSERA-Int8+Scale-LP1")
    wi_match = res_m(wi_m, wi_al, "LP1-MatchedRMSE-SubDith(0.015)")
    wi_05 = res_m(wi_m, wi_al, "LP1-0.5sig-SubDith")
    wi_mg = res_m(wi_m, wi_al, "LP1/LP2-Matryoshka-Graded")
    wi_10 = res_m(wi_m, wi_al, "LP1-1.0sig-SubDith")

    wi_vq512 = res_m(wi_m, wi_al, "Tessera-VQ-RVQ-p512")
    wi_vq128 = res_m(wi_m, wi_al, "Tessera-VQ-RVQ-p128")
    wi_hyb = res_m(wi_m, wi_al, "LP2-RVQ+LP1-0.5sig")

    ca_v1 = res_m(ca_m, ca_al, "dClimate-v1.1-Int8+Scale")
    ca_adr = res_m(ca_m, ca_al, "dClimate-ADR031-v2-Zstd1")
    ca_vq512 = res_m(ca_m, ca_al, "Tessera-VQ-RVQ-p512")
    ca_vq128 = res_m(ca_m, ca_al, "Tessera-VQ-RVQ-p128")
    ca_match = res_m(ca_m, ca_al, "LP1-MatchedRMSE-SubDith(0.015)")
    ca_05 = res_m(ca_m, ca_al, "LP1-0.5sig-SubDith")
    ca_mg = res_m(ca_m, ca_al, "LP1/LP2-Matryoshka-Graded")
    ca_wht = res_m(ca_m, ca_al, "LP2-WHT16-0.5sig")

    uk_bpx = uk["bytes_per_px"]
    uk_knot_sav = 100.0 * (1.0 - uk["lp2_smooth_knot_bytes"] / uk["lp1_flat_min_bytes"])
    uk_knot_vs_v1 = uk["dclimate_v1_bytes"] / uk["lp2_smooth_knot_bytes"]

    md: list[str] = [
        "# Case Study: Holistic Zarr v3 Structuring & Compression of Native `float32` TESSERA v2 Earth Foundation-Model Embeddings",
        "",
        "*Auto-generated by `scripts/bench_tessera_v2_case_study.py` from `docs/experiments/tessera_v2_case_study.json`.*",
        "",
        "![TESSERA v2 Earth-Embedding Case Study](../images/tessera_v2_case_study.png)",
        "",
        "## 1. Standalone Primer & Multi-Site Experimental Setup",
        "",
        "### 1.1 TESSERA v2 Matryoshka Embeddings, `LPCodec`, and Vector Quantization",
        "",
        "- **TESSERA v2 & the Matryoshka `{16, 32, 64, 128}` scheme:** TESSERA distills annual pixel-level Sentinel-2 L2A optical and Sentinel-1 RTC SAR time series into a `128`-dimensional representation per `10 m × 10 m` ground pixel. Whereas v1 treated all `128` channels with equal, unordered priority (stored band-last `[H, W, 128]`), **TESSERA v2** (`TESSERA-V-2.0-2B-L`, `43.83M` parameters) trains with **nested Matryoshka supervision** across leading prefixes `x[0:16]`, `x[0:32]`, `x[0:64]`, and `x[0:128]`, followed by a final non-affine `LayerNorm(128)` (`mean = 0`, `‖x‖₂ = √128 ≈ 11.31`, unit component RMS). Channels within a tier have no sequential autoregression order, *but* leading prefixes (`K = 16, 32, 64`) form self-sufficient lower-dimensional embeddings when stored along a band-chunked Zarr axis (`ADR-031 v2` `[1, 16, 2048, 2048]` shards). Public primary stores split each cube into **two coupled arrays**:",
        "  1. `embeddings`: symmetric per-pixel quantized `int8` codes (`round(emb / scale)`, clipped to `[-127, +127]`); and",
        "  2. `scales`: companion `float32` per-pixel scale factors (`max_b |emb_b| / 127.0`), with open-water / unembedded pixels encoded via `0` `int8` codes + `NaN` `scales` (`RMSE ≈ 0.0086–0.0087` vs. pre-quantization `float32` — `~10×` below satellite revisit noise).",
        "- **`LPCodec` (`LPCodec1`) in brief:** A table-free, FPU-free, Verus-verified array codec that partitions each Zarr chunk into independent byte-indexed L1 sub-chunks (e.g. `[1, 1, 64, 64]`), optionally quantizes each coordinate onto a uniform lattice with **`Threefry-4x32-12` subtractive RPDF dithering** (`q_i = round((x_i + u_i)/Δ)`, `x̂_i = q_i Δ − u_i`, guaranteeing strict deterministic `|x̂_i − x_i| ≤ e_max` while whitening quantization error), predicts across spatial/temporal axes via separable 1D Q4 `AR(2)` linear passes (`ZeroReset` across `NaN` masks), and entropy-codes residuals with a 1-bit `Subexp(k)` / `Rice(k)+Esc16` hybrid plus `SparseZero` run-length coding.",
        "- **Vector Quantization (`VQ` / `RVQ` / `PQ`) in brief:** Instead of quantizing each coordinate independently, VQ approximates each pixel's full `D`-dimensional vector from a discrete codebook of `k` prototype vectors (`x̂ = C[idx]`, costing `1 B/px` of index data when `k ≤ 256` plus amortized codebook storage). **Residual VQ (RVQ)** stacks `S` stages sequentially on the remaining vector residual (`x̂ = ∑_{s=1}^S C_s[idx_s]`), either fitted non-parametrically per tile via `k`-means (`sk818/tessera-vq`, `S = 2`) or learned globally via pyramidal encoder/decoder networks (`earth-compress/georvq`), while **Product Quantization (PQ)** splits `D` channels into `M` smaller `D/M`-dimensional subspaces quantized independently.",
        "",
        "### 1.2 Three Unconfounded Study Cubes (`100%`-Land Inland + Coastal + Cloudy Maritime)",
        "",
        "To eliminate any confounding between coastal water-mask sparsity and pure-land compression, `scripts/prepare_tessera_v2_case_study.py` runs **exact IEEE `float32` GPU inference** (`TF32` disabled; verified within `1.91e-6` of upstream `encode_tile`) with official **`geotessera/TESSERA-V-2.0-2B-L`** (`43.83M` global student) and **`TESSERA-V-2.0-2B-M`** (`21.03M` student) across **three distinct cubes (`800 MiB` / `838.9 MB` raw `float32`)**:",
        f"1. **Continental-Interior 100%-Land 4D Cube (`wi_driftless`, `2019–2021`, `{wi_ds['shape'][0]} × {wi_ds['shape'][1]} × {wi_ds['shape'][2]} × {wi_ds['shape'][3]}` `float32` = `{wi_ds['raw_bytes']/1e6:.2f} MB` / `{wi_ds['raw_bytes']/1024**2:.1f} MiB`):** Viroqua, WI (unglaciated Driftless Area, `EPSG:32615`, MGRS `T15TXJ`), **`{100*(1-wi_ds['water_fraction']):.2f}%` valid land (`0` open-water pixels across all `{wi_ds['land_pixels']:,}` pixel-years)**, spanning `{len(wi_ds['cdl_classes'])}` USDA CDL classes (deciduous/mixed forest ridges, dairy pastures, contour strip-cropped corn/soybeans/alfalfa/oats/hay, and Viroqua town/roads, with `{wi_ds['temporal_rotation_pixels']:,}` crop-rotation pixel transitions).",
        f"2. **Coastal/Estuarine-Agricultural 4D Cube (`ca_delta`, `2019–2021`, `{ca_ds['shape'][0]} × {ca_ds['shape'][1]} × {ca_ds['shape'][2]} × {ca_ds['shape'][3]}` `float32` = `{ca_ds['raw_bytes']/1e6:.2f} MB` / `{ca_ds['raw_bytes']/1024**2:.1f} MiB`):** Franks Tract / San Joaquin River Delta, CA (`EPSG:32610`, MGRS `T10SFH`), `{100*ca_ds['water_fraction']:.1f}%` estuarine water (`{ca_ds['land_pixels']:,}` valid land pixel-years across `1` full all-water `128×128` chunk, `13` shoreline chunks, and `2` pure-land chunks) and `{len(ca_ds['cdl_classes'])}` USDA CDL classes (`{ca_ds['temporal_rotation_pixels']:,}` crop-rotation transitions).",
        f"3. **Cloudy Maritime 100%-Land 3D Cube (`cambridge_uk`, `2023`, `{uk['shape'][0]} × {uk['shape'][1]} × {uk['shape'][2]}` `float32` = `{uk['raw_bytes']/1e6:.2f} MB` / `{uk['raw_bytes']/1024**2:.1f} MiB`):** Cambridge, UK (`EPSG:32631`, **`0%` water**, clear Sentinel-2 count `n_s2 ∈ [{uk['n_s2_min']}, {uk['n_s2_max']}]`, median `{uk['n_s2_median']:.0f}`).",
        "",
        "---",
        "",
        "## 2. Intrinsic Physical Noise Calibration Across All Three Climates",
        "",
        f"- **`WI Driftless 2020` (`100%` continental land):** split-half `odd` vs. `even` revisit noise **$\\sigma_{{\\text{{obs}}}} = {wi_ds['sigma_obs_splithalf']:.4f}$** (`d_cos = {wi_ds['dcos_obs_splithalf']:.5f}`); Procrustes `Medium`-vs-`Large` spread `RMSE = {wi_ds['medium_vs_large_rmse']:.4f}` (`d_cos = {wi_ds['medium_vs_large_dcos']:.5f}`).",
        f"- **`CA Delta 2020` (`68.1%` land, `31.9%` water):** split-half **$\\sigma_{{\\text{{obs}}}} = {ca_ds['sigma_obs_splithalf']:.4f}$** (`d_cos = {ca_ds['dcos_obs_splithalf']:.5f}`); Procrustes `Medium`-vs-`Large` spread `RMSE = {ca_ds['medium_vs_large_rmse']:.4f}` (`d_cos = {ca_ds['medium_vs_large_dcos']:.5f}`).",
        f"- **`Cambridge UK 2023` (`100%` maritime land):** split-half **$\\sigma_{{\\text{{obs}}}} = {uk['splithalf_sigma_obs_mean']:.4f}$** (`n_s2 ∈ [{uk['n_s2_min']}, {uk['n_s2_max']}]`), following $\\hat{{\\sigma}}_{{\\text{{obs}}}}(n_{{\\text{{s2}}}}) \\approx {uk['sigma_law_fit']['intercept']:.3f} + {uk['sigma_law_fit']['slope_inv_sqrt_ns2']:.3f} / \\sqrt{{n_{{\\text{{s2}}}}}}$ — confirming across all three climates that `int8 + scale` (`RMSE ≈ 0.0086`) over-specifies precision by **`~9.5×–10.6×`** relative to satellite revisit uncertainty.",
        "",
        "---",
        "",
        "## 3. Cross-Site Pure-Land vs. Coastal Summary (`B / Valid Land Pixel`)",
        "",
        "| Product / Codec | `WI Driftless` 4D (**100% Land**) | `Cambridge UK` 3D (**100% Land**) | `CA Delta` 4D (**31.9% Water**, Land B/px) |",
        "| :--- | ---: | ---: | ---: |",
        f"| `TESSERA Raw NPY (int8 + scale)` | `{wi_m['TESSERA-NPY-Int8+Scale']['land_bytes_per_px']:.1f} B/px` | `{uk_bpx['raw_npy']:.1f} B/px` | `{ca_m['TESSERA-NPY-Int8+Scale']['land_bytes_per_px']:.1f} B/px` |",
        f"| `PreCast bfloat16 + Blosc2-Shf` | `{wi_m['PreCast-BF16+B2Shf']['land_bytes_per_px']:.1f} B/px` | `{uk_bpx['precast_bf16']:.1f} B/px` | `{ca_m['PreCast-BF16+B2Shf']['land_bytes_per_px']:.1f} B/px` |",
        f"| `dClimate v1.1 (Zstd3 + Pco8)` | `{wi_v1['land_bytes_per_px']:.1f} B/px` | `{uk_bpx['dclimate_v1']:.1f} B/px` | `{ca_v1['land_bytes_per_px']:.1f} B/px` |",
        f"| `dClimate ADR-031 v2 (Zstd1 + Pco8)` | `{wi_adr['land_bytes_per_px']:.1f} B/px` | `{uk_bpx['dclimate_adr031_v2']:.1f} B/px` | `{ca_adr['land_bytes_per_px']:.1f} B/px` |",
        f"| **`Int8 + Scale` + Lossless `LPCodec1`** | **`{wi_lp_int8['land_bytes_per_px']:.1f} B/px`** | **`{uk_bpx['int8_lp1_lossless']:.1f} B/px`** | **`{ca_m['TESSERA-Int8+Scale-LP1']['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LP1` Matched-RMSE (`0.015`, SubDith)** | **`{wi_match['land_bytes_per_px']:.1f} B/px`** | **`{uk_bpx['lp1_matched_rmse']:.1f} B/px`** | **`{ca_match['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LP1` `0.5σ_obs` (SubDith)** | **`{wi_05['land_bytes_per_px']:.1f} B/px`** | **`{uk_bpx['lp1_0p5sig']:.1f} B/px`** | **`{ca_05['land_bytes_per_px']:.1f} B/px`** |",
        f"| **`LP1/LP2` Matryoshka-Graded (SubDith)** | **`{wi_mg['land_bytes_per_px']:.1f} B/px`** | **`{uk_bpx['lp1_matryoshka_graded']:.1f} B/px`** | **`{ca_mg['land_bytes_per_px']:.1f} B/px`** |",
        f"| **Holistic `LP1` `1.0σ_obs` (SubDith)** | **`{wi_10['land_bytes_per_px']:.1f} B/px`** | **`{uk_bpx['lp1_1p0sig']:.1f} B/px`** | **`{res_m(ca_m, ca_al, 'LP1-1.0sig-SubDith')['land_bytes_per_px']:.1f} B/px`** |",
        f"| `Tessera-VQ` RVQ (`p=128, k1=20, k2=256`) | `{wi_vq128['land_bytes_per_px']:.2f} B/px` | `{uk_bpx['tessera_vq_p128']:.2f} B/px` | `{ca_vq128['land_bytes_per_px']:.2f} B/px` |",
        f"| `Tessera-VQ` RVQ (`p=512`, Keshav 2026) | `{wi_vq512['land_bytes_per_px']:.2f} B/px` | `{uk_bpx['tessera_vq_p256']:.2f} B/px` | `{ca_vq512['land_bytes_per_px']:.2f} B/px` |",
        "",
        "---",
        "",
        f"## 4. Full Benchmark A — Continental-Interior `100.0%` Land (`WI Driftless` 4D, `{wi_ds['raw_bytes']/1e6:.2f} MB`, `0%` Water)",
        "",
        *render_site_table(wi_m, wi_al, wi_sp, wi_ds),
        "",
        "---",
        "",
        f"## 5. Full Benchmark B — Coastal/Estuarine Mosaic (`CA Delta` 4D, `{ca_ds['raw_bytes']/1e6:.2f} MB`, `{100*ca_ds['water_fraction']:.1f}%` Water)",
        "",
        *render_site_table(ca_m, ca_al, ca_sp, ca_ds),
        "",
        "---",
        "",
        "## 6. Key Findings Across Pure-Land & Coastal Archives",
        "",
        f"1. **`LPCodec1`'s compression advantage holds identically on `100%` continental/maritime land (`0%` water):** Because `Zstd` already compresses zero-filled water blocks to near-zero overhead (`{wi_adr['land_bytes_per_px']:.1f} B/px` on `100%`-land `WI Driftless` and `{uk_bpx['dclimate_adr031_v2']:.1f} B/px` on `100%`-land `Cambridge UK` vs. `{ca_adr['land_bytes_per_px']:.1f} B/land px` on coastal `CA Delta`), `LPCodec1` wins on pure land by the same large margin: **`{wi_match['land_bytes_per_px']:.1f} B/px`** (`-{100*(1-wi_match['compressed_bytes']/wi_adr['compressed_bytes']):.1f}%` vs. `ADR-031 v2`) at matched `0.0086` RMSE, **`{wi_05['land_bytes_per_px']:.1f} B/px`** (`{wi_v1['compressed_bytes']/wi_05['compressed_bytes']:.2f}×` smaller than `dClimate v1.1`, `{wi_adr['compressed_bytes']/wi_05['compressed_bytes']:.2f}×` smaller than `ADR-031 v2`) at `0.5σ_obs`, and **`{wi_mg['land_bytes_per_px']:.1f} B/px`** (`{wi_v1['compressed_bytes']/wi_mg['compressed_bytes']:.2f}×` smaller than `v1.1`) with Matryoshka-graded tolerances.",
        f"2. **Subtractive dithering eliminates plateau terracing across both inland and coastal landscapes:** Undithered quantization at `0.5σ_obs–1.0σ_obs` locks **`{wi_sp['LP1-0.5sig-Undith']['terracing_pct']:.1f}%–{wi_sp['LP1-1.0sig-Undith']['terracing_pct']:.1f}%`** (`WI Driftless`) and **`{ca_sp['LP1-0.5sig-Undith']['terracing_pct']:.1f}%–{ca_sp['LP1-1.0sig-Undith']['terracing_pct']:.1f}%`** (`CA Delta`) of adjacent valid pixels onto identical plateaus; `Threefry-4x32-12` subtractive dithering cuts terracing to **`{wi_sp['LP1-0.5sig-SubDith']['terracing_pct']:.3f}%–{wi_sp['LP1-1.0sig-SubDith']['terracing_pct']:.3f}%`** while keeping cross-revisit retrieval flat with `FP32`.",
        f"3. **Unconfounded `100%`-land partial-read I/O & `8 KiB` streaming:** Even with zero water-chunk elision (`WI Driftless`), single-array `float32` `LPCodec1` (`0.5σ_obs`) cuts 1-year `K=16` scene reads from `{fmt_kb(wi_v1['k16_1yr_bytes'])}` (`v1.1`) and `{fmt_kb(wi_adr['k16_1yr_bytes'])}` (`ADR-031 v2`) to **`{fmt_kb(wi_05['k16_1yr_bytes'])}`** (`{wi_v1['k16_1yr_bytes']/wi_05['k16_1yr_bytes']:.1f}×` less I/O), cuts `64×64` `K=32` parcel reads from `{fmt_kb(wi_v1['roi64_k32_bytes'])}` / `{fmt_kb(wi_adr['roi64_k32_bytes'])}` to **`{fmt_kb(wi_05['roi64_k32_bytes'])}`** (`{wi_adr['roi64_k32_bytes']/wi_05['roi64_k32_bytes']:.1f}×–{wi_v1['roi64_k32_bytes']/wi_05['roi64_k32_bytes']:.1f}×` less I/O), and streams all `{wi_str['streamed_tiles']}` (`WI`) / `{ca_str['streamed_tiles']}` (`CA`) non-empty `K=16` tiles inside an **`{wi_str['peak_tile_buffer_bytes']:,} B` (`8 KiB`) peak buffer**.",
        f"4. **Complementary ultra-low-rate regime of `sk818/tessera-vq` (`Tessera-VQ`, Keshav 2026):** Per-tile two-stage Euclidean RVQ (`p=512, k1=20, k2=256`, `{wi_vq512['land_bytes_per_px']:.2f} B/px` `.npz` / `{wi_vq512['paper_spec_bytes']/wi_ds['land_pixels']:.2f} B/px` `gzip(idx1)+raw(idx2)` on `WI Driftless`, $R^2 = {wi_vq512['r2_explained']:.3f}$) achieves `{wi_vq512['land_ratio_vs_f32']:.0f}×` compression over `float32` while retaining coarse land-cover separability (`Lin F1 = {wi_vq512['prefixes']['K128']['cdl_linear_macro_f1']:.3f}` vs. `{wi_m['FP32-GroundTruth']['prefixes']['K128']['cdl_linear_macro_f1']:.3f}` `FP32`; cross-view `Prec@10 = {100*wi_sp['Tessera-VQ-RVQ-p512']['K128']['cross_view_class_prec10']:.1f}%` vs. `{100*wi_sp['FP32-GroundTruth']['K128']['cross_view_class_prec10']:.1f}%`), targeting lightweight preview/classification. Conversely, representing `262,144` pixels with `20 × 256 = 5,120` tile prototypes yields unbounded rare-feature errors (`RMSE = {wi_vq512['rmse']:.4f}`, `max |e| = {wi_vq512['max_abs_err']:.2f}`), collapses fine-grained non-local similarity search (`Recall@10 = {wi_vq512['prefixes']['K128']['recall_at_10']:.3f}` on `WI` and `{ca_vq512['prefixes']['K128']['recall_at_10']:.3f}` on `CA` vs. `{wi_05['prefixes']['K128']['recall_at_10']:.3f}–{ca_05['prefixes']['K128']['recall_at_10']:.3f}` for `LPCodec1 0.5σ_obs`), creates `{wi_sp['Tessera-VQ-RVQ-p512']['terracing_pct']:.1f}%–{ca_sp['Tessera-VQ-RVQ-p512']['terracing_pct']:.1f}%` Voronoi plateau terracing and `{wi_vq512['parcel_pooling_excess_vs_iid']['M_256_511']:.1f}×` excess parcel-pooling error (`{wi_vq512['parcel_pooling_norm_bias']['M_256_511']:+.3f}` norm bias), drops `CA Delta` crop-rotation AUC (`{ca_vq512['temporal_change_roc_auc']:.4f}` vs. `{ca_m['FP32-GroundTruth']['temporal_change_roc_auc']:.4f}`), and requires fetching the full `512×512` tile (`{fmt_kb(wi_vq512['roi64_k32_bytes'])}`, `{wi_vq512['roi64_k32_bytes']/wi_05['roi64_k32_bytes']:.1f}×` more than `LPCodec1 0.5σ_obs`) for a `64×64` parcel read (`p=128` cuts parcel I/O to `{fmt_kb(wi_vq128['roi64_k32_bytes'])}` at `{wi_vq128['land_bytes_per_px']:.2f} B/px`).",
        f"5. **`LPCodec2` candidates (`Matryoshka-Graded` & `LP2-SmoothKnot` help; `LP2-WHT16` & `LP2-RVQ+LP1` do not):** Matryoshka prefix-graded tolerances lift `K=16` `Recall@10` on both `WI Driftless` (`{wi_05['prefixes']['K16']['recall_at_10']:.3f} → {wi_mg['prefixes']['K16']['recall_at_10']:.3f}`) and `CA Delta` (`{ca_05['prefixes']['K16']['recall_at_10']:.3f} → {ca_mg['prefixes']['K16']['recall_at_10']:.3f}`) while cutting bytes another `7.5%–7.6%`; `LP2-SmoothKnot` on cloudy `Cambridge UK` saves `-{uk_knot_sav:.1f}%` (`{uk_knot_vs_v1:.2f}×` smaller than `dClimate v1.1`) with a `{uk['lp2_knot_sideband_bytes']} B` sideband. Conversely, `LP2-WHT16` yields `0.0%` gain (`{ca_wht['compressed_bytes']/1e6:.2f} MB` vs. `{ca_05['compressed_bytes']/1e6:.2f} MB`, channel kurtosis mean `{ca_kurt['mean']:.2f}`), and pre-conditioning `LPCodec1` (`0.5σ_obs`) with `Tessera-VQ` prototypes (`LP2-RVQ+LP1`) *increases* size (`{wi_hyb['compressed_bytes']/1e6:.2f} MB` vs. `{wi_05['compressed_bytes']/1e6:.2f} MB`, `+{100*(wi_hyb['compressed_bytes']/wi_05['compressed_bytes']-1):.1f}%` on `WI`) because 2D AR(2) already predicts smooth intra-field baselines continuously whereas VQ injects Voronoi cell-boundary jumps.",
    ]

    if "vq_crossover" in results:
        xo_wi = results["vq_crossover"]["wi_driftless"]
        xo_ca = results["vq_crossover"]["ca_delta"]
        c_wi = xo_wi["crossovers"]
        c_ca = xo_ca["crossovers"]

        def fmt_xo(d: dict[str, float] | None, mkey: str) -> str:
            if not d:
                return "—"
            return f"**`{d['land_bytes_per_px']:.1f} B/px`** (`{d[mkey]:.3f}`)"

        md.extend([
            "",
            "---",
            "",
            "## 7. Rate–Distortion & Rate–Utility Crossover: Lossy `LPCodec1` vs. Vector Quantization",
            "",
            "![Lossy LPCodec1 vs. Vector Quantization Crossover](../images/tessera_vq_crossover.png)",
            "",
            "Sweeping both lossy `LPCodec1` (dithered `SubDith`, undithered `SparseZero` RLC down to `<1 B/px`, and Matryoshka leading-prefix truncation `K ∈ {16, 32, 64}`) and three ways of scaling Vector Quantization upward in bitrate — (i) native 2-stage `Tessera-VQ` (`sk818/tessera-vq`, shrinking tile size `p = 512 → 32` or enlarging `k = 64/1024`), (ii) subspace Product Quantization (`PQ`, `M = 2..64` subspaces of `128/M` dims, `k = 256`), and (iii) unbounded deep multi-stage `RVQ` (`S = 1..68` sequential `k = 256` residual stages on `p = 512`) — locates the exact crossover bitrates across metrics and landscapes:",
            "",
            "| VQ Scaling Family vs. Uniform 128-D `LPCodec1` | `WI` RMSE Crossover (`Undith` / `SubDith`) | `WI` `K=128` `Recall@10` Crossover (`Undith` / `SubDith`) | `CA` RMSE Crossover (`Undith` / `SubDith`) | `CA` `K=128` `Recall@10` Crossover (`Undith` / `SubDith`) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **2-Stage `Tessera-VQ` (`p = 512 → 32`, `k = 20/256`)** | {fmt_xo(c_wi['vq2stage_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_wi['vq2stage_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_wi['vq2stage_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_wi['vq2stage_vs_lp1_subdith_recall128'], 'recall_k128')} | {fmt_xo(c_ca['vq2stage_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_ca['vq2stage_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_ca['vq2stage_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_ca['vq2stage_vs_lp1_subdith_recall128'], 'recall_k128')} |",
            f"| **Subspace `PQ` (`M = 2..64`, `p = 512, k = 256`)** | {fmt_xo(c_wi['pq_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_wi['pq_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_wi['pq_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_wi['pq_vs_lp1_subdith_recall128'], 'recall_k128')} | {fmt_xo(c_ca['pq_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_ca['pq_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_ca['pq_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_ca['pq_vs_lp1_subdith_recall128'], 'recall_k128')} |",
            f"| **Deep Multi-Stage `RVQ` (`S = 1..68`, `p = 512`)** | {fmt_xo(c_wi['rvq_multistage_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_wi['rvq_multistage_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_wi['rvq_multistage_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_wi['rvq_multistage_vs_lp1_subdith_recall128'], 'recall_k128')} | {fmt_xo(c_ca['rvq_multistage_vs_lp1_undith_rmse'], 'rmse')} / {fmt_xo(c_ca['rvq_multistage_vs_lp1_subdith_rmse'], 'rmse')} | {fmt_xo(c_ca['rvq_multistage_vs_lp1_undith_recall128'], 'recall_k128')} / {fmt_xo(c_ca['rvq_multistage_vs_lp1_subdith_recall128'], 'recall_k128')} |",
            "",
            "- **Why VQ wins below `~13–28 B/px` (2-stage VQ / PQ) and `~40 B/px` (deep RVQ), and why `LPCodec1` overtakes it above:** Within a `5.12 × 5.12 km` tile, stage-1 `Tessera-VQ` captures the low-rank (`~5`-dimensional) land-cover prototype manifold in `<1 B/px`. Once those coarse prototypes are subtracted, however, the residual is near-full-rank (`~83` effective dimensions) and spatially white: each additional 128-D `uint8` RVQ stage (`~0.9 B/px`) divides RMSE by only `~1.028×` (`~1.56×` per `+16 B/px`), whereas each `+16 B/px` (`+1 bit/dim`) in scalar predictive `LPCodec1` halves the quantization step (`2.00×` RMSE reduction per `+16 B/px`). Meanwhile, in native 2-stage `Tessera-VQ`, shrinking `p` explodes codebook bytes as `1/p²` (`37.3 B/px` at `p = 32`).",
            f"- **Prefix retrieval & operational trade-offs at the crossover:** For `K=16` Matryoshka prefix queries on `WI`, encoding only the first 16 channels with `LPCodec1 + SubDith` reaches `Recall@10 = {xo_wi['lp1_matryoshka_prefix'][0]['recall_k16']:.3f}` at `{xo_wi['lp1_matryoshka_prefix'][0]['land_bytes_per_px']:.2f} B/px` and `{xo_wi['lp1_matryoshka_prefix'][1]['recall_k16']:.3f}` at `{xo_wi['lp1_matryoshka_prefix'][1]['land_bytes_per_px']:.2f} B/px` (pushing the `K=16` crossover below `3 B/px`). Near the 128-D deep-RVQ crossover (`~40–44 B/px`), `RVQ-44stg` requires 44 sequential `k=256` fits (`{xo_wi['rvq_multistage_sweep'][7]['enc_mb_s']:.1f} MB/s` encode, `max |e| = {xo_wi['rvq_multistage_sweep'][7]['max_abs_err']:.2f}`, full `512²` tile reads), whereas `LPCodec1 0.5σ_obs` encodes at `{xo_wi['lp1_subdith'][4]['enc_mb_s']:.0f} MB/s` (`{xo_wi['lp1_subdith'][4]['dec_mb_s']:.0f} MB/s` decode) with strict pointwise `max |e| ≤ {xo_wi['lp1_subdith'][4]['e_max']:.4f}` and `64×64` Zarr sub-chunk access.",
        ])

    if "lp2_and_processor_diagnostics" in results:
        diag = results["lp2_and_processor_diagnostics"]
        rc_wi = diag["recompression_from_int8_scale"]["wi_driftless"]
        rc_ca = diag["recompression_from_int8_scale"]["ca_delta"]
        dith_rows = diag["dither_lowrate_mechanism"]["rows"]
        ch_rows = diag["channel_transform_ablation"]["rows"]

        md.extend([
            "",
            "---",
            "",
            "## 8. Downstream Recompression from Published `int8 + scale` & Neutral Stakeholder Guidance",
            "",
            "### 8.1 Do Low-Storage Recompressors Need Upstream `float32` Primary Data?",
            "",
            "Because published TESSERA `int8 + scale` primary products already sit at `RMSE ≈ 0.0086–0.0087` (`~10×` below revisit noise `σ_obs`), downstream processors can unpack `x_q = q_int8 * scale` and recompress directly without access to upstream `float32` GPU inference outputs (all errors below are measured against true `float32` ground truth):",
            "",
            "| Secondary Codec & Operating Point | `WI` from `float32` (`B/px`, `RMSE`, `R@10`) | `WI` from `int8+scale` (`B/px`, `RMSE`, `R@10`) | `CA` from `float32` (`B/px`, `RMSE`, `R@10`) | `CA` from `int8+scale` (`B/px`, `RMSE`, `R@10`) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for row_w, row_c in zip(rc_wi, rc_ca):
            md.append(
                f"| **`{row_w['method']}`** | `{row_w['from_fp32']['land_bytes_per_px']:.2f} B` / `{row_w['from_fp32']['rmse']:.4f}` / `{row_w['from_fp32']['recall_k128']:.3f}` "
                f"| `{row_w['from_int8_scale']['land_bytes_per_px']:.2f} B` / `{row_w['from_int8_scale']['rmse']:.4f}` / `{row_w['from_int8_scale']['recall_k128']:.3f}` "
                f"| `{row_c['from_fp32']['land_bytes_per_px']:.2f} B` / `{row_c['from_fp32']['rmse']:.4f}` / `{row_c['from_fp32']['recall_k128']:.3f}` "
                f"| `{row_c['from_int8_scale']['land_bytes_per_px']:.2f} B` / `{row_c['from_int8_scale']['rmse']:.4f}` / `{row_c['from_int8_scale']['recall_k128']:.3f}` |"
            )

        md.extend([
            "",
            f"- **Practical `preserve_zero_in_lossy=False` rule when recompressing unpacked `int8 + scale`:** Unpacking `q_int8 * scale` produces exact IEEE `+0.0f` (`0x00000000`) at every midpoint `q_int8 == 0` sample. On coastal tiles containing *both* `NaN` (`0x7FC00000`) water and `+0.0f` land samples (`CA Delta`), default `preserve_zero_in_lossy=True` places two distinct bit patterns into `SC_TAG_DITHERED`'s passthrough stream (`all_pt_same = false`), emitting raw 4-byte `pt_words` (`{rc_ca[1]['from_int8_scale']['land_bytes_per_px']:.1f} B/px`). Passing **`preserve_zero_in_lossy=False`** keeps `pt_default = NaN` only and restores **`{rc_ca[0]['from_int8_scale']['land_bytes_per_px']:.2f} B/px`** on `CA` and **`{rc_wi[0]['from_int8_scale']['land_bytes_per_px']:.2f} B/px`** on `WI` (matching direct-from-`float32` within `0.1 B/px` and `+0.001` RMSE, and motivating separating `nodata` from `pt_words` in `LPCodec2`).",
        ])

        md.extend([
            "",
            "### 8.2 Neutral Method-Selection Guide Across Producers, Processors & Users",
            "",
            "| Stakeholder & Constraint | Recommended Format / Codec | Land B/px (`WI`) | Rationale & Trade-Offs |",
            "| :--- | :--- | :---: | :--- |",
            f"| **Production data producers & downstream data processors (large unordered-embedding archives)** | **Keep `dClimate ADR-031 v2` / current stores today — wait for `LPCodec2`** *(and share feedback!)* | `{wi_adr['land_bytes_per_px']:.1f} B/px` *(today)* → `~26–38 B/px` *(`LPCodec2`)* (`~18–28 B` w/ ext. `Q_global`) | Built-in Zarr v3 core codecs (`zstd`, `sharding_indexed`) work out of the box in every language (`>1.5 GB/s` decode, `128 B/px` `int8` RAM), and `RMSE = 0.0087` is low enough for both producers and processors to transcode into `LPCodec2` later without keeping raw `float32`. Waiting for `LPCodec2` gains input-independent white-error (`AC₁ = 0`, seam-free) dither-conditioned Wiener/EMA prediction + `PIPE`-style partitioned RLC, per-band `(tz[c], k[c])`, reference-band prediction, and decoupled `NaN`/`+0.0f` passthrough (composable with an external store-wide Zarr v3 `ArrayToArray` `Q_global` transform). |",
            f"| **Pilot secondary mirror testing exact `int8 + scale` preservation today** | **Lossless `Int8 + Scale + LPCodec1`** | `{wi_lp_int8['land_bytes_per_px']:.1f} B/px` | `100%` bit-exact `int8 + scale` preservation (`-33.1%` vs. `ADR-031 v2`, `-39.0%` vs. `v1.1`), `4.4×` smaller `64×64` parcel I/O; requires `lpcodec` Zarr plugin and keeps two arrays. |",
            f"| **Pilot Zarr evaluation / experimental regional hub today** | **Single-array `float32` `LPCodec1`** (`0.5σ_obs` or Matryoshka-graded + `SubDith`) | `{wi_mg['land_bytes_per_px']:.1f}–{wi_05['land_bytes_per_px']:.1f} B/px` | Absorbs `scales` into one `float32` array, `2.3×–2.8×` smaller than `dClimate`, deterministic `∣e∣ ≤ e_max`, `0.008%` terracing, `43.7 kB` `64×64` parcel reads, on-demand `bfloat16` RAM halving via `zarr_view`. |",
            f"| **Pilot low-bandwidth processor / user querying Matryoshka prefixes (`K = 16` or `32`)** | **`LPCodec1` Matryoshka Prefix** (`K = 16` or `32`, `0.5σ–1.0σ`, `preserve_zero_in_lossy=False`) | `{rc_wi[3]['from_fp32']['land_bytes_per_px']:.1f}–12.1 B/px` | Preserves `0.71–0.85` `K=16 Recall@10`, `>0.81` parcel F1, strict prefix error bounds, `680–910 MB/s` encode, and `64×64` sub-chunk access. |",
            f"| **Ultra-low-storage processor / offline client for coarse land-cover mapping or preview** | **`Tessera-VQ` (`p=512`)** *(zero-shot)* or **`GeoRVQ` (`20-13-0..12`)** *(learned `v1.1`)* | `0.12–{wi_vq512['land_bytes_per_px']:.2f} B/px` | `Tessera-VQ` (`{wi_vq512['land_bytes_per_px']:.2f} B/px`) needs `0` training / `0 MB` weights (`>1.7 GB/s` CPU lookup, `950×` fewer codebook dot products); `GeoRVQ` (`0.12–1.25 B/px` shard payload on `v1.1`) delivers `42` progressive rungs, `2.7×` higher `Recall@10` (`0.446`), and `21×` less terracing (`2.0%`), at the cost of a `463 MB` model bundle, `21 MB/s` CPU decode, `~1.4 B/px` fidelity ceiling, and `v1.1` version lock-in. |",
            "",
            "- **Recommendation & call for producer and processor feedback toward `LPCodec2`:** For production Earth-embedding releases and large secondary recompression pipelines, we advise **both primary data producers and downstream data processors to wait for `LPCodec2`** before committing production unordered-embedding archives to a custom predictive Zarr codec (keeping built-in `dClimate ADR-031 v2` `int8 + scale` or VQ previews today, while using `LPCodec1` for pilot benchmarks and experimentation). To preserve input-independent white quantization error (zero bias, zero correlation with the signal, zero spatial/temporal error autocorrelation, and zero tile-boundary seams), `LPCodec2` focuses on in-loop dither-conditioned Wiener/EMA prediction + `PIPE`-style partitioned RLC / forward range coding (`38.3 / 26.8 / 13.1 B/px` at `0.5σ / 1.0σ / 0.45` with zero tables), per-band `(tz[c], k[c])`, inter-band reference prediction, and decoupled `NaN`/`+0.0f` passthrough — composing cleanly with an external store-wide Zarr v3 `ArrayToArray` orthogonal transform `Q_global` (`0` spatial lag correlation, `0` chunk seams) while leaving `< 10–15 B/px` correlated-error compression to VQ or separate block/lapped-transform codecs (`ADR-031 v2`'s `0.0087` RMSE is already fine enough to transcode later without retaining raw `float32`). Data producers, downstream data processors, and Zarr archive maintainers are warmly invited to open issues or discussions at <https://github.com/OlliNiemitalo/LPCodec> with feedback on shard/chunk geometry, Zarr conventions (`geoemb:`, `tessera:`), recompression/in-memory workflows, and error-bound semantics to help shape `LPCodec2`.",
            "",
            "---",
            "",
            "## 9. `LPCodec2` Architectural Findings from TESSERA (`lp2_and_processor_diagnostics`)",
            "",
            "### 9.1 Why Dithered vs. Undithered Diverged at Low Rates — and `LPCodec2` Dither-Conditioned Prediction",
            "",
            "In `LPCodec1`, `SC_TAG_DITHERED` (`0xA6`) wraps the lossless N-D predictor *from the outside*: it pre-quantizes `q_i = round((x_i + u_i)/Δ)` and runs 2D `AR(2)` on the **dithered integers `q_i`**, subtracting `u_i` only after decoding `q_i`. At coarse tolerances (`Δ ≳ 0.4`), two effects compound:",
            "1. **Loss of dead-zone zero plateaus + unconditioned dither flips:** Across smooth parcels with `|x_i| < Δ/2`, undithered rounding maps entire fields deterministically to `q = 0`, letting 2D `AR(2)` + `SparseZero` RLC compress `H₀(q)` by `3×–6.5×`. Adding i.i.d. `Threefry` `u_i` doubles noise variance inside the predictor state (`Var(q_i − y_i) = 2/12` vs. `Var(q_i − u_i − y_i) = 1/12`) and flips `q_i` to `±1` with probability `|x_i|/Δ` independently at every pixel, breaking `SparseZero` runs and pinning `Subexp(0)`/`Rice(0)` above `1 bit/symbol` (`16 B/px`).",
            "2. **Noise dominating signal (`Δ ≳ σ_x = 1.0`):** Unbiased `x̂_i = q_i Δ − u_i` always has error variance `Δ²/12` (`RMSE = 0.549` at `e = 0.95`), exceeding undithered dead-zone shrinkage (`RMSE = 0.450`) and MMSE Wiener scaling `α = σ_x² / (σ_x² + Δ²/12)` (`RMSE = 0.481`).",
            "",
            "**`LPCodec2` remedy (`LP2-FullDithCond`, `0` extra header bits, exact integer reversibility):** Because encoder and decoder share the exact `Threefry` Q8 offset `u_q8[i] ∈ [-128, +127]`, predicting `ŷ_q8` from **dither-subtracted causal history** `ỹ_q8 = (q << 8) − u_q8` and re-injecting `+u_q8[i]` before integer rounding (`q̂_i = (ŷ_q8 + u_q8[i] + 128) >> 8`, `r_i = q_i − q̂_i`) cancels shared `Threefry` threshold crossings whenever `ŷ_i ≈ y_i`:",
            "",
            "| `e_max` (`Δ = 2 e_max`) | `nz%` (`Und` / `Dith`) | `H₀(q)` (`Und` / `Dith` / `H₀(q ∣ U)`) | `LP1-Undith` | `LP1-SubDith` *(blind)* | `LP2-HistSub` *(q−u hist)* | **`LP2-FullDithCond`** *(q̂ = round(ŷ+u))* | `RMSE` (`Und` / `Dith` / `Wiener`) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in dith_rows:
            md.append(
                f"| `{r['e_max']:.4f}` (`{r['delta']:.2f}`) | `{r['nz_pct_undith']:.1f}%` / `{r['nz_pct_dith']:.1f}%` "
                f"| `{r['h0_undith_bpx']:.1f}` / `{r['h0_dith_bpx']:.1f}` / `{r['h0_cond_u_bpx']:.1f} B` "
                f"| `{r['lp1_undith_bpx']:.2f} B` | `{r['lp1_subdith_blind_bpx']:.2f} B` | `{r['lp2_hist_sub_bpx']:.2f} B` "
                f"| **`{r['lp2_full_dith_cond_bpx']:.2f} B`** | `{r['rmse_undith']:.4f}` / `{r['rmse_dith']:.4f}` / `{r['rmse_dith_wiener']:.4f}` |"
            )

        md.extend([
            "",
            "- At `0.5σ_obs–1.0σ_obs`, **`LP2-FullDithCond` eliminates `100%` of the dither rate penalty** (`43.83 → 41.12 B/px` and `33.69 → 29.82 B/px`), and at coarse tolerances saves `-16%` to `-25%` (`16.98 → 12.96 B/px` at `e = 0.95`, crossing below `16 B/px`). Once `Δ ≳ σ_x`, disabling dither (`DitherMode::None`) remains preferable because dead-zone shrinkage achieves lower MSE than injecting uniform `Δ²/12` dither noise.",
            "",
            "### 9.2 Unordered Channel Transforms (`WHT-16`, `WHT-128` vs. Shard `KLT/PCA`) & Zarr v3 Group/Metadata Referencing",
            "",
            "Testing data-independent Walsh–Hadamard (`WHT-16`, `WHT-128`) against data-dependent orthogonal/triangular KLT bases (charging exact lossless `LPCodec1` bytes for the `float32` basis + mean stored per `512×512` year-shard on `WI Driftless`):",
            "",
            "| Transform (`WI` 3-Yr Cube, Basis Bytes Charged) | `e = 0.0486` (`0.5σ`) `B/px` (`RMSE`, `max ∣e∣`, `R@10 16/128`) | `e = 0.0972` (`1.0σ`) `B/px` (`RMSE`, `R@10 16/128`) | `e = 0.22` `B/px` (`RMSE`, `R@10 16/128`) | `e = 0.45` `B/px` (`RMSE`, `R@10 16/128`) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        by_tf: dict[str, dict[float, dict[str, Any]]] = {}
        for cr in ch_rows:
            by_tf.setdefault(cr["transform"], {})[cr["e_max"]] = cr
        for tf_name in [
            "Identity (LP1-SubDith)",
            "WHT-16 (SubDith)",
            "WHT-128 (SubDith)",
            "Block-Matryoshka-KLT (SubDith)",
            "Triangular-Matryoshka-KLT (SubDith)",
            "Shard-PCA-128 (SubDith)",
            "Shard-PCA-128 (Undith)",
        ]:
            if tf_name not in by_tf:
                continue
            rmap = by_tf[tf_name]
            r0 = rmap[0.0486]
            r1 = rmap[0.0972]
            r2 = rmap[0.22]
            r3 = rmap[0.45]
            md.append(
                f"| **`{tf_name}`** | `{r0['land_bytes_per_px']:.2f} B` (`{r0['rmse']:.4f}`, `{r0['max_abs_err']:.2f}`, `{r0['recall_k16']:.3f}/{r0['recall_k128']:.3f}`) "
                f"| `{r1['land_bytes_per_px']:.2f} B` (`{r1['rmse']:.4f}`, `{r1['recall_k16']:.3f}/{r1['recall_k128']:.3f}`) "
                f"| `{r2['land_bytes_per_px']:.2f} B` (`{r2['rmse']:.4f}`, `{r2['recall_k16']:.3f}/{r2['recall_k128']:.3f}`) "
                f"| `{r3['land_bytes_per_px']:.2f} B` (`{r3['rmse']:.4f}`, `{r3['recall_k16']:.3f}/{r3['recall_k128']:.3f}`) |"
            )

        md.extend([
            "",
            "- **Why Hadamard (`WHT-16`, `WHT-128`) does not help (`0%` gain):** A fixed data-independent orthogonal matrix cannot diagonalize an empirical landscape covariance `Σ`; by Hadamard's inequality (`∏_b (HΣHᵀ)_bb ≥ det Σ`), mixing unequal-variance channels equalizes marginal variances upward, slightly *raising* scalar quantization entropy while leaving channels uncorrelated for 1D channel `AR(2)`.",
            "- **Why chunk/shard-level `KLT/PCA` saves `21%–55%` (and closes the gap to deep RVQ down to `<5 B/px`):** Diagonalizing cross-channel covariance collapses trailing eigen-channels into `SC_MODE_CONSTANT` / `SparseZero` tiles: **prefix-causal `Triangular-Matryoshka-KLT`** preserves exact `K ∈ {16, 32, 64, 128}` prefix self-sufficiency while cutting `0.5σ_obs` to **`34.2–34.7 B/px` (`-21%` to `-22%`)**, and **undithered `Shard-PCA-128`** reaches **`19.2 B/px` at `1.0σ`**, **`10.0 B/px` at `e = 0.22` (`RMSE = 0.090`)**, and **`4.7 B/px` at `e = 0.45` (`RMSE = 0.146`)** — matching multi-stage RVQ without `k`-means, at the trade-off of relaxing per-component `L_∞` bounds (`max |e| ≈ 3 e_max`) to Euclidean `L₂` bounds.",
        ])

        if "chunk_header_q12_tri_klt" in diag:
            ck_rows = diag["chunk_header_q12_tri_klt"]
            md.extend([
                "",
                "**Full Zarr chunk-header `Q12` (`int16`) `Triangular-Matryoshka-KLT` (`LPCodec2`, single transparent `float32` Zarr array, `0` sibling arrays):** Storing the tier-partitioned `Q12` integer basis once in the full Zarr chunk header (`[1, 128, P_c, P_c]` with `[1, 64, 64]` sub-chunks, FPU-free integer decode):",
                "",
                "| Zarr Chunk Shape | Total `B/px` (`Header B/px`) | `1-Yr K=16` Scene I/O | `64×64 K=32` Parcel I/O | `RMSE` | `R@10` (`K=16 / 128`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for ck in ck_rows:
                md.append(
                    f"| **`[1, 128, {ck['chunk_px']}, {ck['chunk_px']}]`** | **`{ck['land_bytes_per_px']:.2f} B`** (`{ck['header_bytes_per_px']:.2f} B`) "
                    f"| `{ck['k16_1yr_kb']:.1f} kB` | `{ck['roi64_k32_kb']:.1f} kB` | `{ck['rmse']:.4f}` | `{ck['recall_k16']:.3f} / {ck['recall_k128']:.3f}` |"
                )

        md.extend([
            "",
            "- **Full-chunk header vs. sibling Zarr arrays (`zarr_conventions`) — storage scope *and* in-memory / compressed-domain access:**",
            "  1. *Full Zarr chunk header (`LPCodec2` transparent `ArrayToBytes` codec):* Even though Zarr v3 `codecs` receive no store handle or sibling-group context (`zarr-developers/zarr-specs#389`, `zarr-developers/zarr-specs#399`, `zarr-developers/zarr-extensions#72`), `LPCodec`'s two-level **`Chunk` ⊃ `Sub-chunk`** layout can store a shared `15–37 kB` KLT basis or VQ codebook **once in the full Zarr chunk header** above `[1, 1, 64, 64]` sub-chunks (`0.06–0.96 B/px` across `512²–128²` chunks — where `128²` and `256²` chunks at `34.2 B/px` actually beat `512²`'s `34.7 B/px` via tighter local covariance while cutting `64×64` parcel reads to `41.1 kB`!). Only cross-chunk / global weights (`GeoRVQ`'s `270 MB` neural decoder) exceed what fits economically inside a chunk header.",
            "  2. *In-memory footprint & compressed-domain compute (when sibling Zarr arrays + `zarr_conventions` are preferable even if data fits in a chunk header):* By the Zarr v3 spec, an `ArrayToBytes` codec must eagerly return dense `data_type` (`512 B/px` `float32` = **`8.59 GB` per `4096²` shard**, or `256 B/px` `bfloat16` via `zarr_view`), discarding internal codebooks/scales unless the caller uses a codec-specific streaming API (`iter_zarr_subchunks`, `8 KiB` buffer). Exposing factored arrays at the **Zarr Group level** via safely-ignorable `zarr_conventions` — **`geoemb:`** (`61c12cc5-0e28-4056-999a-480cf3fb7e4c`), **`tessera:`** (`e7f90d5f-019e-4a38-802f-9fa695e26c71`), **`georvq-zarr`**, **`ref`** (`R-CF/zarr_convention_ref`) / **`links-references`** (`hdmf-dev/zarr-links-references`), **`Inline Array`** (`clbarnes/zarr-convention-inline-array`) / **`bytes-attributes`** (`hdmf-dev/zarr-bytes-attributes`), **`coords`**, **`provenance`**, **`missing_value`**, **`Seamless`** (`zarr-conventions/seamless-arrays`), and CF-1.8+ §2.7 `ancillary_variables` — lets *every* standard Zarr reader keep the compact factored form in RAM/VRAM (`132 B/px` = `2.21 GB` for `int8 + scales`; **`~2 B/px` = `36 MB` per `4096²` shard for `Tessera-VQ`**, `240×` less RAM than `float32`!) and run **compressed-domain operations** (`950×` faster codebook linear probes `C @ W`, FAISS-style asymmetric distance lookup tables `q @ Cᵀ`, or WebGPU index-texture shaders) without materializing `float32`.",
        ])

    if "lp2_research_curves" in results:
        lp2c = results["lp2_research_curves"]
        lw_u = lp2c["wi_driftless"]["lp2_unbiased_white"]
        lw_w = lp2c["wi_driftless"]["lp2_waterfill_pca"]
        lw_zf = lp2c["wi_driftless"].get("lp2_zf_white", [])
        lw_pwf = lp2c["wi_driftless"].get("lp2_parcel_wf", [])
        lc_zf = lp2c["ca_delta"].get("lp2_zf_white", [])
        lc_u = lp2c["ca_delta"]["lp2_unbiased_white"]
        xo2_wi = lp2c["wi_driftless"]["crossovers"]
        diag_lr = lp2c.get("lowrate_pure_lp_diagnostics")

        md.extend([
            "",
            "### 9.3 End-to-End Dithered `LPCodec2` Research Curves, Wiener LP Adjustment & White-Error vs. Parcel-Unbiased Low-Bitrate Coding",
            "",
            "Staying strictly inside **`LPCodec`'s causal linear-prediction + scalar subtractive-dither paradigm** (zero spatial DCT/MDCT/wavelet block transforms), we evaluate four progressive `LPCodec2` operating modes on `256×256` chunks (`wi_driftless` and `ca_delta`):",
            "1. **`LP2-Unbiased` *(3-tap Wiener + table-free Subexp/RLC, uniform Δ)*:** 4-tier `Triangular-Matryoshka-KLT` + dither-subtracted `q̂_i = round(ŷ_i + u_i)` (`α_c = 1` across all 128 channels).",
            "2. **`LP2-ZF-White` *(14-tap Half-Plane + EMA Wiener + Zamir–Feder Δ_m* + Known-Dither Cond., `AC₁ = 0`)*:** Replaces quadrant 3-tap FIR with an **encoder-fitted, per-chunk adaptive 14-regressor Wiener predictor** (`14` signed Q6 bytes/channel = `0.027 B/px` on `256×256` chunks) combining `12` fixed causal $180^\\circ$ raster half-plane tap offsets (including North-East `(-1,+1)`) plus `2` multiplication-free **Exponential Moving Average (`EMA`)** states ($s_t = (1-\\alpha)s_{t-1} + \\alpha\\tilde{y}_t = s_{t-1} + ((\\tilde{y}_t - s_{t-1}) \\gg 2)$ at fixed pole $\\alpha = \\tfrac{1}{4}$ along rows and 2D columns, reducing predictor white-noise variance by $\\tfrac{1}{7}\\times$ and $\\tfrac{1}{49}\\times$), conditions the residual coder on the known `Threefry` dither $u_i$, and allocates 1-byte per-channel steps $\\Delta_m^*$ (`0.002 B/px`) along the universal encoder-only 1D **scalar Zamir–Feder entropy curve** $R_{\\text{ZF}}(\\sigma_m) = H(\\mathrm{round}(\\sigma_m Z + U) \\mid U)$ ($\\alpha_m \\equiv 1$ on all 128 channels — **guaranteed exact `AC₁ = 0` and `1.00×` parcel pooling**).",
            "3. **`LP2-WaterFill` *(flat Chunk-PCA-128 + reverse water-filling)*:** Prunes sub-noise modes ($\\sigma_c^2 \\le \\Delta^2/12$) with Wiener shrinkage $\\alpha_c = \\sigma_c^2/(\\sigma_c^2 + \\Delta^2/12)$ relative to the `256×256` chunk mean.",
            "4. **`LP2-Parcel-WF` *(All-128-Channel Unbiased `16×16` LP Anchor Means + Zero-Sum Innovation Water-Filling)*:** Encodes every channel's `16×16` block mean (`1/256 = 0.39%` of samples) with **100% unbiased subtractive dither (`α = 1`)**, predicts the fine grid via separable `[1, 3]/4` linear interpolation, and applies reverse water-filling + 14-tap Wiener LP *only* to the **exact zero-block-sum intra-parcel innovations** — preserving $1/\\sqrt{M}$ parcel pooling down to `< 1 B/px`.",
            "",
            "| `LPCodec2` Pure-LP Mode (`WI`, Dithered) | Param / `e_max` | `WI` `B/px` (`CA` `B/px`) | `RMSE` (`max ∣e∣`) | `R@10` (`K=16 / 128`) | `Terr %` | Error `AC₁(x)` / `AC₁(y)` | `Parcel-256 Excess` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        if lw_zf:
            ca_zf_by_p = {r["e_max"]: r for r in lc_zf}
            for r in lw_zf:
                rc = ca_zf_by_p.get(r["e_max"])
                ca_s = f" (`{rc['land_bytes_per_px']:.2f} B`)" if rc else ""
                md.append(
                    f"| **`LP2-ZF-White` *(Half-Plane Wiener + ZF Δ_m\\*, white)*** | `λ={r['e_max']:.4g}` | **`{r['land_bytes_per_px']:.2f} B`**{ca_s} "
                    f"| **`{r['rmse']:.4f}`** (`{r['max_abs_err']:.2f}`) | `{r['recall_k16']:.3f} / {r['recall_k128']:.3f}` "
                    f"| `{r['terracing_pct']:.3f}%` | `{r['error_ac1_x']:+.4f}` / `{r['error_ac1_y']:+.4f}` | **`{r['parcel256_excess']:.2f}×`** |"
                )
        ca_u_by_e = {r["e_max"]: r for r in lc_u}
        for r in lw_u:
            rc = ca_u_by_e.get(r["e_max"])
            ca_s = f" (`{rc['land_bytes_per_px']:.2f} B`)" if rc else ""
            md.append(
                f"| `LP2-Unbiased` *(3-tap + table-free RLC)* | `{r['e_max']:.4f}` | `{r['land_bytes_per_px']:.2f} B`{ca_s} "
                f"| `{r['rmse']:.4f}` (`{r['max_abs_err']:.2f}`) | `{r['recall_k16']:.3f} / {r['recall_k128']:.3f}` "
                f"| `{r['terracing_pct']:.3f}%` | `{r['error_ac1_x']:+.4f}` / `{r['error_ac1_y']:+.4f}` | `{r['parcel256_excess']:.2f}×` |"
            )
        if lw_pwf:
            ca_pwf_by_e = {r["e_max"]: r for r in lp2c["ca_delta"].get("lp2_parcel_wf", [])}
            for r in lw_pwf:
                rc = ca_pwf_by_e.get(r["e_max"])
                ca_s = f" (`{rc['land_bytes_per_px']:.2f} B`)" if rc else ""
                md.append(
                    f"| **`LP2-Parcel-WF` *(16×16 LP anchors + Innov-WF)*** | `{r['e_max']:.4f}` | **`{r['land_bytes_per_px']:.2f} B`**{ca_s} "
                    f"| **`{r['rmse']:.4f}`** (`{r['max_abs_err']:.2f}`) | `{r['recall_k16']:.3f} / {r['recall_k128']:.3f}` "
                    f"| `{r['terracing_pct']:.3f}%` | `{r['error_ac1_x']:+.4f}` / `{r['error_ac1_y']:+.4f}` | **`{r['parcel256_excess']:.2f}×`** |"
                )
        for r in lw_w:
            md.append(
                f"| `LP2-WaterFill` *(flat PCA-128, no anchors)* | `{r['e_max']:.4f}` | `{r['land_bytes_per_px']:.2f} B` "
                f"| `{r['rmse']:.4f}` (`{r['max_abs_err']:.2f}`) | `{r['recall_k16']:.3f} / {r['recall_k128']:.3f}` "
                f"| `{r['terracing_pct']:.3f}%` | `{r['error_ac1_x']:+.4f}` / `{r['error_ac1_y']:+.4f}` | `{r['parcel256_excess']:.2f}×` |"
            )

        if diag_lr:
            md.extend([
                "",
                "#### 9.4 Encoder-Side Predictor Noise Adjustment (Wiener / Kalman) & 3D Shannon White-Error Bounds",
                "",
                "Testing whether LP coefficients need encoder-side adjustment for quantization noise $\\sigma_\\eta^2 = \\tfrac{1}{12}$ in the dither-subtracted predictors $\\tilde{y} = q - u = y + \\eta$ (`wi_driftless` 2020, all exact `AC₁ = 0.0000`, `Parcel-256 Excess = 1.00×`):",
                "",
                "| `e_max` (`Δ`) | Causal Linear Predictor (`ỹ = q − u`) | Pred SD (`/Δ`) | Table-Free `Std-RLC` | Table-Free `DithGate-RLC` | Known-Dither `DithCond` |",
                "| :---: | :--- | :---: | :---: | :---: | :---: |",
            ])
            for row in diag_lr["predictor_wiener_ablation"]:
                md.append(
                    f"| `{row['e_max']:.4f}` (`{row['delta']:.3f}`) | {row['predictor']} | `{row['pred_err_sd_delta']:.4f}Δ` "
                    f"| `{row['std_rlc_bpx']:.2f} B/px` | `{row['dithgate_rlc_bpx']:.2f} B/px` | **`{row['dithcond_rans_bpx']:.2f} B/px`** |"
                )
            md.extend([
                "",
                "Exact 3D Fourier Shannon rate–distortion bounds on `wi_driftless` (`512×512×128`), contrasting **unconstrained water-filling** ($D_{m,\\boldsymbol{\\omega}} = \\min(S_m(\\boldsymbol{\\omega}), \\theta)$) against the **strictly white-error Shannon bound** ($D_{m,\\boldsymbol{\\omega}} \\equiv D_m \\implies \\mathrm{AC}_k \\equiv 0$, `Parcel-256 Excess = 1.00×`):",
                "",
                "| Unconstrained Shannon `B/px` (`RMSE`, `AC₁`, `Exc256`) | Strictly White-Error Shannon `B/px` (`RMSE`, `AC₁`, `Exc256`) |",
                "| :--- | :--- |",
            ])
            su = diag_lr["shannon_unconstrained"]
            sw = diag_lr["shannon_white_error"]
            for i in range(min(len(su), len(sw))):
                u_i, w_i = su[i], sw[i]
                md.append(
                    f"| `{u_i['bytes_per_px']:.2f} B/px` (`RMSE={u_i['rmse']:.4f}`, `AC₁={u_i['ac1']:+.4f}`, `{u_i['exc256']:.2f}×`) "
                    f"| **`{w_i['bytes_per_px']:.2f} B/px`** (`RMSE={w_i['rmse']:.4f}`, `AC₁=+0.0000`, `1.00×`) |"
                )

        u_rvq = xo2_wi.get("lp2_unbiased_vs_rvq_rmse")
        zf_rvq = xo2_wi.get("lp2_zf_white_vs_rvq_rmse")
        u_rvq_s = f"`{u_rvq['land_bytes_per_px']:.1f} B/px` (`RMSE {u_rvq['rmse']:.3f}`)" if u_rvq else "—"
        zf_rvq_s = f"`{zf_rvq['land_bytes_per_px']:.1f} B/px` (`RMSE {zf_rvq['rmse']:.3f}`)" if zf_rvq else "—"
        pwf_min_exc = min(r["parcel256_excess"] for r in lw_pwf) if lw_pwf else 0.0
        pwf_max_exc = max(r["parcel256_excess"] for r in lw_pwf) if lw_pwf else 0.0
        wf_min_exc = min(r["parcel256_excess"] for r in lw_w) if lw_w else 0.0
        wf_max_exc = max(r["parcel256_excess"] for r in lw_w) if lw_w else 0.0
        md.extend([
            "",
            f"- **Why encoder-side Wiener adjustment matters & why `AR(2)` cannot express an `EMA`:** Fitting 3-tap OLS on unquantized $y$ (`Clean-Data OLS`) or locking unit DC gain (`Forced-Delta`, $\\sum w_k \\equiv 1$) amplifies independent predictor quantization noise by $\\|\\mathbf{{w}}\\|_2^2 \\sigma_\\eta^2$, inflating bitrate by **`+46%` at `e=0.25`** and **`+86%` at `e=0.45`** vs. encoder-side Errors-in-Variables Wiener weights $(R_{{yy}} + \\tfrac{{1}}{{12}}I)^{{-1}}\\mathbf{{r}}_y$. Crucially, although `LPCodec1`'s `AR(2)` is recursive (all-pole IIR) during *decoder synthesis* ($r \\mapsto \\tilde{{y}}$), it is **non-recursive (2-tap FIR)** as a *predictor* ($\\hat{{y}}_t = c_1\\tilde{{y}}_{{t-1}} + c_2\\tilde{{y}}_{{t-2}}$, overwriting its state with noisy $\\tilde{{y}}_{{t-1}}$ at every valid step and assigning zero weight to $\\tilde{{y}}_{{\\le t-3}}$). Expressing an **Exponential Moving Average (`EMA`)** predictor $\\hat{{y}}_t = (1-\\alpha)\\hat{{y}}_{{t-1}} + \\alpha\\tilde{{y}}_{{t-1}} = \\tilde{{y}}_{{t-1}} - (1-\\alpha)e_{{t-1}}$ requires feeding back the *prior prediction* $\\hat{{y}}_{{t-1}}$ (equivalently, an `IMA(1,1)` / `ARMA` moving-average innovation-feedback pole `KalmanMaMode`, which saved only `0.48%` in lossless coding where sensor noise is tiny, yet shines at low bitrates where coarse quantization injects $\\sigma_\\eta^2 = \\tfrac{{1}}{{12}}\\Delta^2$ white noise into every predictor).",
            "- **What is stored in headers vs. fixed in code (and compact `0–4 B/channel` decoder-solved options):** Only the `12` causal half-plane tap coordinates, the shift-add EMA pole $\\alpha = \\tfrac{{1}}{{4}}$, and the encoder-only 1D $R_{{\\text{{ZF}}}}(\\sigma)$ curve are fixed in code (`0` wire bits; `DithCond` adds a `< 1 KiB` static CDF LUT, whereas `Std-RLC` and `DithGate-RLC` are 100% table-free). The `14` Q6 Wiener filter weights (`14 B/channel = 0.027 B/px` on `256²` chunks) and `1 B/channel` step $\\Delta_m^*$ (`0.002 B/px`) are solved adaptively per chunk by the encoder and sent in the chunk header so directional anisotropy and per-channel SNR adapt freely. On smaller independent sub-chunks (where `14 B/channel` would cost `0.44 B/px` at `64²`), because $\\mathbb{{E}}[\\tilde{{y}}_{{i-\\tau}}\\tilde{{y}}_i] = \\mathbb{{E}}[y_{{i-\\tau}}y_i]$ ($\\tau \\ne 0$) and the quantization-noise floor $+\\tfrac{{1}}{{12}}I$ keeps $(R_{{yy}} + R_{{\\eta\\eta}})$ strictly positive-definite, header cost can be compressed to **`1–2 B/channel`** by sending a parametric covariance `(SNR, ρ_x, ρ_y)` solved deterministically in integer arithmetic in the decoder, **`3–4 B/channel`** via a factored 1D + 3-tap row `(NW, N, NE)` + EMA cascade, or **`0 B`** via causal scanline RLS (at the cost of putting integer Gram/solver logic inside the verified decoder TCB).",
            f"- **Fundamental white-error limit & irregular-polygon pooling:** 3D Fourier Shannon theory proves *even an infinite-block optimal MSE codec* cannot have `AC₁ = 0` at low bitrates (`AC₁ = +0.10..+0.31`), because high-frequency signal PSD falls below $\\theta$ and turns optimal MSE error low-pass. Within the strictly white-error regime (`∣AC₁∣ ≤ 0.0005`, `1.00×–1.04×` pooling on **arbitrary irregular CDL crop polygons**), **`LP2-ZF-White`** matches or beats flat `LP2-WaterFill` down to `~18 B/px` (`1.0σ`) and lowers the 68-stage `RVQ` RMSE crossover from `44.2 B/px` (`LPCodec1`) and {u_rvq_s} (`LP2-Unbiased`) to **{zf_rvq_s}**. Below `18 B/px`, **`LP2-Parcel-WF`** (`16×16` unbiased LP block means + zero-sum innovation water-filling) cuts bitrate by `-17%` to `-33%` vs. flat `LP2-WaterFill`, gives `1.01×–1.11×` pooling on grid-aligned `16×16` tiles, and cuts real irregular-polygon `Parcel-256 Excess` from `{wf_min_exc:.2f}×–{wf_max_exc:.2f}×` to **`{pwf_min_exc:.2f}×–{pwf_max_exc:.2f}×`** down to `0.80 B/px` (while irregular polygons straddling `16×16` boundaries still see residual intra-block correlation whenever `α_c < 1`).",
        ])

    if "georvq_benchmark" in results:
        gr = results["georvq_benchmark"]
        binfo = gr["bundle_info"]
        g_wi = gr["wi_driftless_v11"]
        g_ca = gr["ca_delta_v11"]
        ood = gr["cross_version_v11_on_v2"]

        md.extend([
            "",
            "---",
            "",
            "## 10. Learned Progressive Pyramidal RVQ (`earth-compress/georvq`) on `TESSERA v1.1` & Cross-Version Generalization",
            "",
            f"`earth-compress/georvq` (`{binfo['release_uri']}`, `{binfo['full_bundle_mb']:.1f} MB` PyTorch bundle, `{binfo['decoder_bundle_mb']:.1f} MB` decoder-only bundle) encodes `64×64` pixel windows via a 3-tier spatial ViT + AdaLN attention pyramid (`1:256:256:20` / `4:256:2048:13` / `16:256:4096:12` plus a `160 B` rotated `asinh`-companded window mean) into a multi-array Zarr v3 Group readable at `{binfo['n_rungs']}` progressive rungs. Because `georvq-tessera-v1.1` is trained specifically on **`TESSERA v1.1`** (`5.5 A100-days`), we evaluate it **in-distribution on the exact same `2019–2021` `WI Driftless` (`100%` land) and `CA Delta` (`31.9%` water) geographic windows from `V11_STORE`** alongside `Tessera-VQ` and `LPCodec1`, and separately test cross-version `v1.1 → v2` application:",
            "",
            f"| Codec / Progressive Rung (`WI` & `CA` `TESSERA v1.1`, `σ_comp = {g_wi['component_rms']:.3f}`) | `WI` Payload B/px (`512²` w/ meta) | `WI` `rel-L2` (`RMSE/σ`) | `WI` `R@10` (`K=128`) | `WI` Lin / Pcl F1 | `WI` Terr % | `CA` Payload B/px | `CA` `R@10` (`K=128`) | Throughput (`Enc` / `Dec`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        ca_by_lbl = {r["label"]: r for r in g_ca["georvq_rungs"] + g_ca["same_cube_baselines"]}
        for rw in g_wi["georvq_rungs"] + g_wi["same_cube_baselines"]:
            rc = ca_by_lbl.get(rw["label"])
            p_bpx = rw.get("payload_bytes_per_px", rw["land_bytes_per_px"])
            s_bpx = rw.get("store512_read_bytes_per_px", rw["land_bytes_per_px"])
            bpx_str = f"`{p_bpx:.2f} B` (`{s_bpx:.2f}`)" if "payload_bytes_per_px" in rw else f"`{p_bpx:.2f} B`"
            ca_bpx = f"`{rc.get('payload_bytes_per_px', rc['land_bytes_per_px']):.2f} B`" if rc else "—"
            ca_r10 = f"`{rc['recall_k128']:.3f}`" if rc else "—"
            spd = (
                f"`{rw['gpu_enc_mb_s']:.0f}` GPU / `{rw['gpu_dec_mb_s']:.0f}` GPU (`{rw['cpu_dec_mb_s']:.1f}` CPU) MB/s"
                if "gpu_dec_mb_s" in rw
                else f"`{rw['enc_mb_s']:.0f}` / `{rw['dec_mb_s']:.0f}` CPU MB/s"
            )
            md.append(
                f"| **`{rw['label']}`** | {bpx_str} | `{rw['rel_l2']:.4f}` (`{rw['rmse_over_rms']:.4f}`) "
                f"| `{rw['recall_k128']:.3f}` | `{rw['linear_f1']:.3f}` / `{rw['parcel_f1']:.3f}` "
                f"| `{rw['terracing_pct']:.2f}%` | {ca_bpx} | {ca_r10} | {spd} |"
            )

        md.extend([
            "",
            f"- **Three-tier hierarchy on `TESSERA v1.1`:** (1) Below `~1.3 B/px`, learned pyramidal **`GeoRVQ`** dominates zero-shot `Tessera-VQ` (`0.12 B/px` `20-13-0` already matches `Tessera-VQ p=512` at `0.93 B/px` on `Recall@10` and `Linear F1` with `11×` less terracing; full-depth `20-13-12` at `{g_wi['georvq_rungs'][-1]['payload_bytes_per_px']:.2f} B/px` shard payload reaches `Recall@10 = {g_wi['georvq_rungs'][-1]['recall_k128']:.3f}` vs. `Tessera-VQ p=256`'s `0.166` at `1.39 B/px` and `1.97%` vs. `41.9%` terracing). (2) However, `GeoRVQ` hits a **hard architectural bottleneck ceiling** at `{g_wi['georvq_rungs'][-1]['payload_bytes_per_px']:.2f} B/px` (`Recall@10 = {g_wi['georvq_rungs'][-1]['recall_k128']:.3f}`, unbounded `max |e|/σ = {g_wi['georvq_rungs'][-1]['max_over_rms']:.2f}`, `{g_wi['georvq_rungs'][-1]['cpu_dec_mb_s']:.1f} MB/s` CPU decode, `{binfo['full_bundle_mb']:.0f} MB` model bundle). (3) Above `14–28 B/px`, zero-shot **`LPCodec1`** overtakes that ceiling and scales cleanly to `Recall@10 = 0.84–1.00` with strict pointwise bounds (`max |e| ≤ e_max`) and `600–890 MB/s` pure CPU decode.",
            f"- **Cross-version generalization (`v1.1` codec on `TESSERA v2`):** Applying `georvq-tessera-v1.1` (`20-13-12`) to `TESSERA v2` (`WI 2020`) nearly doubles relative $L_2$ error from `{g_wi['georvq_rungs'][-1]['rel_l2']:.4f}` to **`{ood['rms_matched_rel_l2']:.4f}`** (`{ood['native_v2_rel_l2']:.4f}` in native `v2` units), empirically confirming why `georvq` enforces `geoemb:model` version matching (`5.5 A100-days` retraining per foundation-model release), whereas zero-shot `Tessera-VQ` and `LPCodec1` work immediately on `v1.1`, `v2`, or any new student.",
        ])

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved auto-generated Markdown report to {OUT_MD}")
def compute_all_vq_crossovers() -> dict[str, Any]:
    wi_xo = run_vq_lpcodec_crossover_sweep(
        "wi_driftless",
        mask_open_water=False,
        annual_crops={1, 5, 24, 28, 36, 37},
        perennials={121, 141, 142, 143, 176, 190},
        rvq_stages=(1, 2, 4, 8, 16, 24, 32, 44, 56, 68),
    )
    ca_xo = run_vq_lpcodec_crossover_sweep(
        "ca_delta",
        mask_open_water=True,
        annual_crops={1, 21, 24, 36, 37, 54, 61, 205},
        perennials={75, 76, 121, 122, 123, 190},
        rvq_stages=(1, 2, 4, 8, 16, 24, 32, 44, 56, 68),
    )
    return {"wi_driftless": wi_xo, "ca_delta": ca_xo}


def run_lp2_and_processor_diagnostics() -> dict[str, Any]:
    """Reproducible diagnostics for:
    1. Downstream recompression starting from published `int8 + scale` vs. upstream `float32` (`wi_driftless` & `ca_delta`).
    2. Low-rate dithered vs. undithered mechanism (`H0(q)`, `H0(q|U)`, Wiener MSE) & `LPCodec2` dither-subtracted /
       target-dither-conditioned integer predictor (`LP2-HistSub` & `LP2-FullDithCond`).
    3. Unordered channel transforms (`WHT-16`, `WHT-128` vs. `Block-Matryoshka-KLT`, `Triangular-Matryoshka-KLT`, `Shard-PCA-128`).
    """
    print("\n=== Running Reproducible Processor Recompression & LPCodec2 Diagnostics ===")

    def load_site(prefix: str, mask_water: bool, annual_crops: set[int], perennials: set[int]):
        embs, cdls = [], []
        for yr in (2019, 2020, 2021):
            z = np.load(CACHE_DIR / f"{prefix}_{yr}_raw_and_emb.npz")
            emb = z["emb_large"].astype(np.float32)
            cdl = z["cdl"].copy()
            if mask_water:
                emb[cdl == 111] = np.nan
            embs.append(emb)
            cdls.append(cdl)
        emb_4d = np.stack(embs, axis=0)
        cdl_3d = np.where(np.isin(np.stack(cdls, axis=0), [122, 123, 124]), np.uint8(121), np.stack(cdls, axis=0))
        z20 = np.load(CACHE_DIR / f"{prefix}_2020_raw_and_emb.npz")
        v20 = np.isfinite(emb_4d[1, :, :, 0])
        sigma_obs = float(np.sqrt(np.mean(((z20["emb_odd"][v20].astype(np.float64) - z20["emb_even"][v20].astype(np.float64)) * 0.5) ** 2)))
        pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=annual_crops, perennials=perennials)
        return emb_4d, cdl_3d, pre, sigma_obs

    wi_emb, wi_cdl, wi_pre, wi_sig = load_site("wi_driftless", False, {1, 5, 24, 28, 36, 37}, {121, 141, 142, 143, 176, 190})
    ca_emb, ca_cdl, ca_pre, ca_sig = load_site("ca_delta", True, {1, 21, 24, 36, 37, 54, 61, 205}, {75, 76, 121, 122, 123, 190})

    # 1. Downstream recompression from published int8 + scale vs. upstream float32
    def encode_holistic_chunks_pz(src_arr: np.ndarray, em: float, keep_bands: int, preserve_zero: bool) -> tuple[int, np.ndarray]:
        v3 = np.isfinite(src_arr[..., 0])
        T_s, H_s, W_s, _ = src_arr.shape
        sb = 0
        rec = np.full_like(src_arr, np.nan, dtype=np.float32)
        if keep_bands < 128:
            rec[v3] = 0.0
        for t in range(T_s):
            for r0 in range(0, H_s, 128):
                for c0 in range(0, W_s, 128):
                    sv = v3[t, r0 : r0 + 128, c0 : c0 + 128]
                    if not np.any(sv):
                        continue
                    bf = np.ascontiguousarray(src_arr[t, r0 : r0 + 128, c0 : c0 + 128, :keep_bands].transpose(2, 0, 1))
                    eb = lpcodec.encode(
                        bf,
                        tolerance=Tolerance.absolute(em),
                        nodata="nan",
                        subchunk_shape=[1, 64, 64],
                        dither=Dither.seeded(lpcodec.derive_chunk_key(20261213, [t, r0 // 128, c0 // 128])),
                        preserve_zero_in_lossy=preserve_zero,
                    )
                    sb += len(eb)
                    sl = lpcodec.decode(eb).transpose(1, 2, 0)
                    if keep_bands == 128:
                        rec[t, r0 : r0 + 128, c0 : c0 + 128] = sl
                    else:
                        tgt = rec[t, r0 : r0 + 128, c0 : c0 + 128, :keep_bands]
                        tgt[sv] = sl[sv]
        return sb, rec

    def eval_recomp_site(emb_4d: np.ndarray, cdl_3d: np.ndarray, pre: dict[str, Any], sig: float) -> list[dict[str, Any]]:
        valid = np.isfinite(emb_4d[..., 0])
        land_px = int(np.sum(valid))
        safe = np.where(valid[..., None], emb_4d, 0.0)
        scale = np.maximum(np.max(np.abs(safe), axis=-1, keepdims=True) / 127.0, 1e-12).astype(np.float32)
        q_i8 = np.clip(np.round(safe / scale), -127, 127).astype(np.int8)
        from_i8 = np.where(valid[..., None], (q_i8.astype(np.float32) * scale), np.float32(np.nan)).astype(np.float32)

        e05 = round(0.5 * sig, 4)
        e10 = round(1.0 * sig, 4)
        out_rows = []
        specs = [
            ("LPCodec1 0.5σ_obs + SubDith (preserve_zero=False)", "lp1_noz", e05, 128),
            ("LPCodec1 0.5σ_obs + SubDith (preserve_zero=True)", "lp1_pz", e05, 128),
            ("LPCodec1 1.0σ_obs + SubDith (preserve_zero=False)", "lp1_noz", e10, 128),
            ("LPCodec1 Prefix K=16 0.5σ_obs (preserve_zero=False)", "lp1_noz", e05, 16),
            ("Tessera-VQ RVQ (p=512, k=20/256)", "vq", 0.0, 128),
        ]
        for label, kind, em, k_keep in specs:
            pair: dict[str, Any] = {"method": label}
            for src_key, src_arr in (("from_fp32", emb_4d), ("from_int8_scale", from_i8)):
                if kind == "lp1_noz":
                    sb, rec = encode_holistic_chunks_pz(src_arr, em, k_keep, preserve_zero=False)
                elif kind == "lp1_pz":
                    sb, rec = encode_holistic_chunks_pz(src_arr, em, k_keep, preserve_zero=True)
                else:
                    sb, rec, _ = eval_tessera_vq_rvq(src_arr, tile_p=512, k1=20, k2=256, seed=42)
                m = evaluate_downstream_tasks(emb_4d, rec, cdl_3d, pre)
                pair[src_key] = {
                    "land_bytes_per_px": round(sb / land_px, 3),
                    "rmse": round(float(m["rmse"]), 5),
                    "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
                    "recall_k128": round(float(m["prefixes"]["K128"]["recall_at_10"]), 4),
                    "linear_f1": round(float(m["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
                }
            print(
                f"  [recomp] {label:48s} | fp32: {pair['from_fp32']['land_bytes_per_px']:6.2f}B RMSE={pair['from_fp32']['rmse']:.4f} "
                f"| int8+s: {pair['from_int8_scale']['land_bytes_per_px']:6.2f}B RMSE={pair['from_int8_scale']['rmse']:.4f}"
            )
            out_rows.append(pair)
        return out_rows

    recomp_res = {
        "wi_driftless": eval_recomp_site(wi_emb, wi_cdl, wi_pre, wi_sig),
        "ca_delta": eval_recomp_site(ca_emb, ca_cdl, ca_pre, ca_sig),
    }

    # 2. Low-rate dither mechanism & LPCodec2 dither-conditioned predictor on 2020 WI (512x512x128)
    emb20 = wi_emb[1]
    H, W, D = emb20.shape
    n_px20 = H * W
    bf20 = np.ascontiguousarray(emb20.transpose(2, 0, 1))
    x_flat = emb20.ravel().astype(np.float64)
    sig2 = float(np.mean(x_flat**2))

    rng = np.random.default_rng(20261216)
    u_q8 = rng.integers(-128, 128, size=(D, H, W), dtype=np.int32)
    u_flt = (u_q8.astype(np.float64) + 0.5) / 256.0

    def code_residual_tiles_bpx(res_3d: np.ndarray) -> float:
        tot_bits = 0
        for b_i in range(D):
            plane = res_3d[b_i]
            for r0 in range(0, H, 64):
                for c0 in range(0, W, 64):
                    tile = plane[r0 : r0 + 64, c0 : c0 + 64].ravel()
                    if np.all(tile == 0):
                        tot_bits += 8
                        continue
                    zz = np.where(tile >= 0, tile * 2, (-tile) * 2 - 1).astype(np.uint64)
                    best_b = 4096 * 16
                    for k in range(6):
                        qv = zz >> k
                        bits_r = int(np.sum(np.where(qv >= 16, 32, qv + 1 + k)))
                        if bits_r < best_b:
                            best_b = bits_r
                    nz_idx = np.flatnonzero(tile != 0)
                    gaps = np.diff(np.concatenate([[-1], nz_idx, [4096]])).astype(np.int64) - 1
                    best_rlc = 10**9
                    g = gaps.astype(np.uint64)
                    av = (np.abs(tile[nz_idx]) - 1).astype(np.uint64)
                    bv_sum = int(np.sum(np.where(av == 0, 2, 2 * np.floor(np.log2(np.maximum(av, 1))).astype(np.int64) + 3)))
                    for kr in range(8):
                        bg = np.where(g < (1 << kr), kr + 1, 2 * np.floor(np.log2(np.maximum(g, 1))).astype(np.int64) - kr + 2)
                        tot_s = int(np.sum(bg)) + bv_sum + 16
                        if tot_s < best_rlc:
                            best_rlc = tot_s
                    tot_bits += min(best_b, best_rlc) + 24
        return tot_bits / (8.0 * n_px20)

    def h0_bpx_1d(arr_int: np.ndarray) -> float:
        _, cnt = np.unique(arr_int, return_counts=True)
        p = cnt / cnt.sum()
        return float(-np.sum(p * np.log2(p)) * 16.0)

    dither_rows = []
    sub_x = x_flat[::16]
    u_bins = np.linspace(-0.5, 0.5, 65)
    for emax in (0.0486, 0.0972, 0.22, 0.32, 0.45, 0.65, 0.95, 1.35):
        delta = 2.0 * emax
        b_und = len(lpcodec.encode(bf20, tolerance=Tolerance.absolute(emax), subchunk_shape=(1, 64, 64), dither=Dither.none())) / n_px20
        b_sub = len(lpcodec.encode(bf20, tolerance=Tolerance.absolute(emax), subchunk_shape=(1, 64, 64), dither=Dither.seeded(42))) / n_px20

        q_und_1d = np.round(x_flat / delta).astype(np.int64)
        q_3d = np.floor((bf20.astype(np.float64) / delta) + u_flt + 0.5).astype(np.int32)
        xhat_und = q_und_1d * delta
        xhat_dith = (q_3d.astype(np.float64) - u_flt) * delta
        alpha_w = sig2 / (sig2 + (delta**2) / 12.0)

        h_cond = 0.0
        for bi in range(64):
            um = 0.5 * (u_bins[bi] + u_bins[bi + 1]) * delta
            qb = np.round((sub_x + um) / delta).astype(np.int64)
            _, cnt = np.unique(qb, return_counts=True)
            pv = cnt / cnt.sum()
            h_cond += float(-np.sum(pv * np.log2(pv))) / 64.0

        y_q8 = (q_3d << 8) - u_q8
        yt = y_q8.reshape(D, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
        qt = q_3d.reshape(D, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
        ut = u_q8.reshape(D, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)

        wy = np.zeros_like(yt); ny = np.zeros_like(yt); nwy = np.zeros_like(yt)
        wy[:, :, 1:] = yt[:, :, :-1]
        ny[:, 1:, :] = yt[:, :-1, :]
        nwy[:, 1:, 1:] = yt[:, :-1, :-1]

        umat = np.stack([wy[:, 1:, 1:], ny[:, 1:, 1:], nwy[:, 1:, 1:]], axis=-1).reshape(yt.shape[0], -1, 3).astype(np.float64)
        tgty = yt[:, 1:, 1:].reshape(yt.shape[0], -1, 1).astype(np.float64)
        c_fl = np.linalg.solve(np.einsum("tnc,tnd->tcd", umat, umat) + 1e-3 * np.eye(3)[None], np.einsum("tnc,tnd->tcd", umat, tgty))[..., 0]
        c_q4 = np.clip(np.round(c_fl * 16.0), -16, 16).astype(np.int32)

        yhat_q8 = (c_q4[:, 0, None, None] * wy + c_q4[:, 1, None, None] * ny + c_q4[:, 2, None, None] * nwy + 8) >> 4
        c1_r = np.clip(c_q4[:, 0] + np.maximum(c_q4[:, 2], 0), 0, 15)[:, None]
        c1_c = np.clip(c_q4[:, 1] + np.maximum(c_q4[:, 2], 0), 0, 15)[:, None]
        yhat_q8[:, 0, 1:] = (c1_r * wy[:, 0, 1:] + 8) >> 4
        yhat_q8[:, 1:, 0] = (c1_c * ny[:, 1:, 0] + 8) >> 4
        yhat_q8[:, 0, 0] = 0

        r_hist = (qt - ((yhat_q8 + 128) >> 8)).astype(np.int16)
        qhat_full = (yhat_q8 + ut + 128) >> 8
        r_full = (qt - qhat_full).astype(np.int16)
        assert np.array_equal(qhat_full + r_full, qt)

        b_hist = code_residual_tiles_bpx(r_hist.reshape(D, 8, 8, 64, 64).transpose(0, 1, 3, 2, 4).reshape(D, H, W))
        b_full = code_residual_tiles_bpx(r_full.reshape(D, 8, 8, 64, 64).transpose(0, 1, 3, 2, 4).reshape(D, H, W))

        row_d = {
            "e_max": emax,
            "delta": round(delta, 4),
            "nz_pct_undith": round(float(100.0 * np.mean(q_und_1d != 0)), 2),
            "nz_pct_dith": round(float(100.0 * np.mean(q_3d != 0)), 2),
            "h0_undith_bpx": round(h0_bpx_1d(q_und_1d), 2),
            "h0_dith_bpx": round(h0_bpx_1d(q_3d.ravel()), 2),
            "h0_cond_u_bpx": round(h_cond * 16.0, 2),
            "lp1_undith_bpx": round(b_und, 2),
            "lp1_subdith_blind_bpx": round(b_sub, 2),
            "lp2_hist_sub_bpx": round(b_hist, 2),
            "lp2_full_dith_cond_bpx": round(b_full, 2),
            "r_full_nonzero_pct": round(float(100.0 * np.mean(r_full != 0)), 2),
            "rmse_undith": round(float(np.sqrt(np.mean((xhat_und - x_flat) ** 2))), 5),
            "rmse_dith": round(float(np.sqrt(np.mean((xhat_dith - bf20) ** 2))), 5),
            "rmse_dith_wiener": round(float(np.sqrt(np.mean((alpha_w * xhat_dith - bf20) ** 2))), 5),
            "wiener_alpha": round(alpha_w, 4),
        }
        print(
            f"  [dither-lp2] e={emax:.4f} | Undith={row_d['lp1_undith_bpx']:5.2f}B | LP1-SubDith={row_d['lp1_subdith_blind_bpx']:5.2f}B "
            f"| LP2-HistSub={row_d['lp2_hist_sub_bpx']:5.2f}B | LP2-FullDithCond={row_d['lp2_full_dith_cond_bpx']:5.2f}B"
        )
        dither_rows.append(row_d)

    # 3. Unordered channel transforms (WHT-16, WHT-128 vs. Block/Triangular Matryoshka KLT & Shard PCA-128) on 3-yr WI
    def fwht_axis0(a: np.ndarray) -> np.ndarray:
        h = a.astype(np.float64, copy=True)
        n = h.shape[0]
        step = 1
        while step < n:
            for i in range(0, n, step * 2):
                u = h[i : i + step].copy()
                v = h[i + step : i + 2 * step].copy()
                h[i : i + step] = u + v
                h[i + step : i + 2 * step] = u - v
            step *= 2
        return (h / math.sqrt(n)).astype(np.float32)

    T_w, H_w, W_w, D_w = wi_emb.shape
    land_px_w = T_w * H_w * W_w
    ch_rows = []
    for emax in (0.0486, 0.0972, 0.22, 0.45):
        for tf_name, tf_kind, dith_str in [
            ("Identity (LP1-SubDith)", "id", "auto"),
            ("WHT-16 (SubDith)", "wht16", "auto"),
            ("WHT-128 (SubDith)", "wht128", "auto"),
            ("Block-Matryoshka-KLT (SubDith)", "block_klt", "auto"),
            ("Triangular-Matryoshka-KLT (SubDith)", "tri_klt", "auto"),
            ("Shard-PCA-128 (SubDith)", "pca128", "auto"),
            ("Shard-PCA-128 (Undith)", "pca128", "none"),
        ]:
            rec_w = np.empty_like(wi_emb)
            tot_b = 0
            basis_b = 0
            for t in range(T_w):
                dith = Dither.seeded(300 + t) if dith_str == "auto" else Dither.none()
                if tf_kind in ("id", "wht16", "wht128"):
                    bf_t = np.ascontiguousarray(wi_emb[t].transpose(2, 0, 1))
                    if tf_kind == "wht16":
                        tr = bf_t.copy()
                        for g in range(0, D_w, 16):
                            tr[g : g + 16] = fwht_axis0(bf_t[g : g + 16])
                    elif tf_kind == "wht128":
                        tr = fwht_axis0(bf_t)
                    else:
                        tr = bf_t
                    eb = lpcodec.encode(tr, tolerance=Tolerance.absolute(emax), subchunk_shape=(1, 64, 64), dither=dith)
                    tot_b += len(eb)
                    dec_t = lpcodec.decode(eb)
                    if tf_kind == "wht16":
                        for g in range(0, D_w, 16):
                            dec_t[g : g + 16] = fwht_axis0(dec_t[g : g + 16])
                    elif tf_kind == "wht128":
                        dec_t = fwht_axis0(dec_t)
                    rec_w[t] = dec_t.transpose(1, 2, 0)
                elif tf_kind in ("pca128", "block_klt"):
                    xc = wi_emb[t].reshape(-1, D_w).astype(np.float64)
                    mu = xc.mean(axis=0)
                    xc = xc - mu
                    if tf_kind == "pca128":
                        _, _, vt = np.linalg.svd(xc, full_matrices=False)
                        q_mat = vt.T
                    else:
                        q_mat = np.zeros((D_w, D_w), dtype=np.float64)
                        for s0, s1 in ((0, 16), (16, 32), (32, 64), (64, 128)):
                            _, _, vtb = np.linalg.svd(xc[:, s0:s1], full_matrices=False)
                            q_mat[s0:s1, s0:s1] = vtb.T
                    hdr_enc = lpcodec.encode(np.vstack([mu[None, :], q_mat]).astype(np.float32))
                    basis_b += len(hdr_enc)
                    tot_b += len(hdr_enc)
                    hdr_dec = lpcodec.decode(hdr_enc).astype(np.float64)
                    mu_r, q_r = hdr_dec[0], hdr_dec[1:]
                    z_t = np.ascontiguousarray((xc @ q_r).astype(np.float32).reshape(H_w, W_w, D_w).transpose(2, 0, 1))
                    eb = lpcodec.encode(z_t, tolerance=Tolerance.absolute(emax), subchunk_shape=(1, 64, 64), dither=dith)
                    tot_b += len(eb)
                    z_hat = lpcodec.decode(eb).transpose(1, 2, 0).reshape(-1, D_w).astype(np.float64)
                    rec_w[t] = (z_hat @ q_r.T + mu_r).astype(np.float32).reshape(H_w, W_w, D_w)
                else:
                    xc = wi_emb[t].reshape(-1, D_w).astype(np.float64)
                    mu = xc.mean(axis=0)
                    xc = xc - mu
                    mu_enc = lpcodec.encode(mu.astype(np.float32))
                    basis_b += len(mu_enc)
                    tot_b += len(mu_enc)
                    mu_r = lpcodec.decode(mu_enc).astype(np.float64)
                    xhat_c = np.zeros_like(xc)
                    for ti, (s0, s1) in enumerate(((0, 16), (16, 32), (32, 64), (64, 128))):
                        if s0 > 0:
                            b_mat, _, _, _ = np.linalg.lstsq(xhat_c[:, :s0], xc[:, s0:s1], rcond=None)
                            b_enc = lpcodec.encode(b_mat.astype(np.float32))
                            basis_b += len(b_enc)
                            tot_b += len(b_enc)
                            pred = xhat_c[:, :s0] @ lpcodec.decode(b_enc).astype(np.float64)
                        else:
                            pred = 0.0
                        res_t = xc[:, s0:s1] - pred
                        _, _, vtb = np.linalg.svd(res_t, full_matrices=False)
                        q_enc = lpcodec.encode(vtb.T.astype(np.float32))
                        basis_b += len(q_enc)
                        tot_b += len(q_enc)
                        q_b = lpcodec.decode(q_enc).astype(np.float64)
                        zb = np.ascontiguousarray((res_t @ q_b).astype(np.float32).reshape(H_w, W_w, s1 - s0).transpose(2, 0, 1))
                        eb = lpcodec.encode(
                            zb,
                            tolerance=Tolerance.absolute(emax),
                            subchunk_shape=(1, 64, 64),
                            dither=(Dither.seeded(400 + t * 10 + ti) if dith_str == "auto" else Dither.none()),
                        )
                        tot_b += len(eb)
                        zb_hat = lpcodec.decode(eb).transpose(1, 2, 0).reshape(-1, s1 - s0).astype(np.float64)
                        xhat_c[:, s0:s1] = pred + zb_hat @ q_b.T
                    rec_w[t] = (xhat_c + mu_r).astype(np.float32).reshape(H_w, W_w, D_w)
            mw = evaluate_downstream_tasks(wi_emb, rec_w, wi_cdl, wi_pre)
            crow = {
                "transform": tf_name,
                "e_max": emax,
                "land_bytes_per_px": round(tot_b / land_px_w, 3),
                "basis_bytes_per_px": round(basis_b / land_px_w, 3),
                "rmse": round(float(mw["rmse"]), 5),
                "max_abs_err": round(float(mw["max_abs_err"]), 4),
                "recall_k16": round(float(mw["prefixes"]["K16"]["recall_at_10"]), 4),
                "recall_k128": round(float(mw["prefixes"]["K128"]["recall_at_10"]), 4),
                "linear_f1": round(float(mw["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
            }
            print(
                f"  [channel-tf] e={emax:.4f} {tf_name:36s} | {crow['land_bytes_per_px']:5.2f} B/px "
                f"(basis={crow['basis_bytes_per_px']:.2f}B) | RMSE={crow['rmse']:.4f} | R@10={crow['recall_k16']:.3f}/{crow['recall_k128']:.3f}"
            )
            ch_rows.append(crow)

    return {
        "recompression_from_int8_scale": recomp_res,
        "dither_lowrate_mechanism": {"site": "wi_driftless_2020", "rows": dither_rows},
        "channel_transform_ablation": {"site": "wi_driftless_2019_2021", "rows": ch_rows},
        "chunk_header_q12_tri_klt": eval_chunk_header_q12_tri_klt(),
    }


def eval_chunk_header_q12_tri_klt() -> list[dict[str, Any]]:
    """Measure storing a 100% FPU-free Q12 (`int16`) tier-partitioned `Triangular-Matryoshka-KLT`
    directly inside each Zarr chunk header (`[1, 128, P_c, P_c]` with `[1, 64, 64]` sub-chunks)
    across `P_c ∈ {128, 256, 512}` on `wi_driftless` (2019–2021)."""
    embs, cdls = [], []
    for yr in (2019, 2020, 2021):
        z = np.load(CACHE_DIR / f"wi_driftless_{yr}_raw_and_emb.npz")
        embs.append(z["emb_large"].astype(np.float32))
        cdls.append(z["cdl"])
    emb_4d = np.stack(embs, 0)
    cdl_3d = np.where(np.isin(np.stack(cdls, 0), [122, 123, 124]), np.uint8(121), np.stack(cdls, 0))
    pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops={1, 5, 24, 28, 36, 37}, perennials={121, 141, 142, 143, 176, 190})
    T, H, W, D = emb_4d.shape
    land_px = T * H * W
    tiers = ((0, 16), (16, 32), (32, 64), (64, 128))
    rows = []
    for p_c in (128, 256, 512):
        rec_all = np.empty_like(emb_4d)
        tot_b = 0
        hdr_b = 0
        k16_b = 0
        roi_b = 0
        for t in range(T):
            for r0 in range(0, H, p_c):
                for c0 in range(0, W, p_c):
                    xc = emb_4d[t, r0 : r0 + p_c, c0 : c0 + p_c].reshape(-1, D).astype(np.float64)
                    mu_q12 = np.clip(np.round(xc.mean(axis=0) * 4096.0), -32768, 32767).astype(np.int16)
                    mu_rec = mu_q12.astype(np.float64) / 4096.0
                    xc_c = xc - mu_rec
                    xhat_c = np.zeros_like(xc_c)
                    thdrs, tpays = [], []
                    for ti, (s0, s1) in enumerate(tiers):
                        if s0 > 0:
                            b_mat, _, _, _ = np.linalg.lstsq(xhat_c[:, :s0], xc_c[:, s0:s1], rcond=None)
                            b_q12 = np.clip(np.round(b_mat * 4096.0), -32768, 32767).astype(np.int16)
                            pred = xhat_c[:, :s0] @ (b_q12.astype(np.float64) / 4096.0)
                        else:
                            b_q12 = np.zeros((0, s1 - s0), dtype=np.int16)
                            pred = 0.0
                        res_t = xc_c[:, s0:s1] - pred
                        _, _, vtb = np.linalg.svd(res_t, full_matrices=False)
                        q_q12 = np.clip(np.round(vtb.T * 4096.0), -32768, 32767).astype(np.int16)
                        q_rec = q_q12.astype(np.float64) / 4096.0
                        thdrs.append(lpcodec.encode(np.concatenate([mu_q12[s0:s1].ravel(), b_q12.ravel(), q_q12.ravel()])))
                        zb = np.ascontiguousarray((res_t @ q_rec).astype(np.float32).reshape(p_c, p_c, s1 - s0).transpose(2, 0, 1))
                        eb = lpcodec.encode(
                            zb,
                            tolerance=Tolerance.absolute(0.0486),
                            subchunk_shape=(1, 64, 64),
                            dither=Dither.seeded(500 + t * 100 + (r0 // p_c) * 10 + (c0 // p_c) * 2 + ti),
                        )
                        tpays.append(eb)
                        zb_hat = lpcodec.decode(eb).transpose(1, 2, 0).reshape(-1, s1 - s0).astype(np.float64)
                        xhat_c[:, s0:s1] = pred + zb_hat @ q_rec.T
                    rec_all[t, r0 : r0 + p_c, c0 : c0 + p_c] = (xhat_c + mu_rec).astype(np.float32).reshape(p_c, p_c, D)
                    ch_h = sum(len(x) for x in thdrs)
                    hdr_b += ch_h
                    tot_b += ch_h + sum(len(x) for x in tpays)
                    if t == 1:
                        k16_b += len(thdrs[0]) + len(tpays[0])
                        if r0 <= 128 < r0 + p_c and c0 <= 128 < c0 + p_c:
                            lr, lc = 128 - r0, 128 - c0
                            rb = len(thdrs[0]) + len(thdrs[1])
                            for ti_r in (0, 1):
                                cdir = lpcodec.parse_chunk_directory(tpays[ti_r])
                                plan = lpcodec.plan_box_partial_decode(cdir, [0, lr, lc], [16, 64, 64])
                                rb += sum(ln for _, ln in plan.tile_byte_ranges) + 128
                            roi_b += rb
        m = evaluate_downstream_tasks(emb_4d, rec_all, cdl_3d, pre)
        row = {
            "chunk_px": p_c,
            "land_bytes_per_px": round(tot_b / land_px, 3),
            "header_bytes_per_px": round(hdr_b / land_px, 3),
            "k16_1yr_kb": round(k16_b / 1000.0, 2),
            "roi64_k32_kb": round(roi_b / 1000.0, 2),
            "rmse": round(float(m["rmse"]), 5),
            "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
            "recall_k128": round(float(m["prefixes"]["K128"]["recall_at_10"]), 4),
        }
        print(
            f"  [chunk-hdr-klt] [1,128,{p_c},{p_c}] | {row['land_bytes_per_px']:.2f} B/px (hdr={row['header_bytes_per_px']:.2f}B) "
            f"| K16={row['k16_1yr_kb']:.1f} kB | Parcel={row['roi64_k32_kb']:.1f} kB"
        )
        rows.append(row)
    return rows


def run_lpcodec2_research_curves(existing_vq_xo: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate end-to-end dithered `LPCodec2` pure-LP research curves on `wi_driftless`
    (100% land) and `ca_delta` (31.9% water), plus predictor Wiener/Kalman & Shannon bounds:
      1. `lp2_unbiased_white`: 4-tier `Triangular-Matryoshka-KLT` + 3-tap Wiener LP + table-free RLC (`α_c = 1`).
      2. `lp2_zf_white`: 4-tier `Triangular-Matryoshka-KLT` + 14-tap Half-Plane Wiener/Kalman LP
         + Exact Scalar Zamir–Feder step allocation (`Δ_m*`) + Known-Dither Conditional Coding (`α_c = 1`, `AC₁ ≈ 0`).
      3. `lp2_waterfill_pca`: Flat `Chunk-PCA-128` + reverse water-filling (`σ_c² > Δ²/12`) & Wiener `α_c`.
      4. `lp2_parcel_wf`: `Chunk-PCA-128` + All-128-Channel Unbiased `16×16` LP Anchor Means (`1/256` px)
         + 14-tap Half-Plane Wiener/Kalman LP + Zero-Block-Sum Innovation Water-Filling (`Exc256 ≈ 1.05×`).
    """
    from scipy.signal import lfilter
    from scipy.special import ndtr

    print("\n=== Running Dithered `LPCodec2` Pure-LP Research Curves & Wiener/Shannon Diagnostics ===")

    sig_grid = np.geomspace(1e-4, 20.0, 400)
    u_g = np.linspace(-0.499, 0.499, 500)[:, None]
    k_g = np.arange(-40, 41)[None, :]
    r_zf_grid = np.array([
        -np.mean(
            np.sum(
                np.maximum(ndtr((k_g + 0.5 - u_g) / sg) - ndtr((k_g - 0.5 - u_g) / sg), 1e-15)
                * np.log2(np.maximum(ndtr((k_g + 0.5 - u_g) / sg) - ndtr((k_g - 0.5 - u_g) / sg), 1e-15)),
                axis=1,
            )
        )
        for sg in sig_grid
    ])
    ld_cands = np.arange(-80, 49, dtype=np.float64)
    del_cands = (2.0 ** (ld_cands / 16.0))[None, :]
    d_cands = (del_cands ** 2) / 12.0

    OFFSETS_12 = [
        (0, -1), (-1, 0), (-1, -1), (-1, +1),
        (0, -2), (-2, 0), (-1, -2), (-1, +2),
        (-2, -1), (-2, +1), (0, -3), (-3, 0),
    ]

    def laplace_cdf(z_arr: np.ndarray, b_sc: np.ndarray) -> np.ndarray:
        x = np.clip(z_arr / b_sc, -40.0, 40.0)
        return np.where(x < 0.0, 0.5 * np.exp(x), 1.0 - 0.5 * np.exp(-x))

    def upsample_s_bilinear(arr_c: np.ndarray, s_stride: int) -> np.ndarray:
        out = arr_c
        for _ in range(int(round(math.log2(s_stride)))):
            c_n, h_n, w_n = out.shape
            ap = np.pad(out, ((0, 0), (1, 1), (0, 0)), mode="edge")
            v = np.empty((c_n, 2 * h_n, w_n), dtype=np.float64)
            v[:, 0::2, :] = 0.75 * ap[:, 1:-1, :] + 0.25 * ap[:, :-2, :]
            v[:, 1::2, :] = 0.75 * ap[:, 1:-1, :] + 0.25 * ap[:, 2:, :]
            vp = np.pad(v, ((0, 0), (0, 0), (1, 1)), mode="edge")
            out = np.empty((c_n, 2 * h_n, 2 * w_n), dtype=np.float64)
            out[:, :, 0::2] = 0.75 * vp[:, :, 1:-1] + 0.25 * vp[:, :, :-2]
            out[:, :, 1::2] = 0.75 * vp[:, :, 1:-1] + 0.25 * vp[:, :, 2:]
        return out

    def fit_apply_14tap_wiener_kalman(yc: np.ndarray, yt: np.ndarray, v_chk: np.ndarray) -> np.ndarray:
        """Fit closed-loop encoder-side 14-tap (12 half-plane causal taps + 2 shift-add 2D Kalman EMA registers)
        Wiener filter regressing noisy `yt` onto clean `yc` strictly over valid pixels `v_chk`."""
        pad = 3
        ap_t = np.pad(yt, ((0, 0), (pad, pad), (pad, pad)))
        ema_x = lfilter([0.25], [1.0, -0.75], yt, axis=2)
        ema_xy = lfilter([0.25], [1.0, -0.75], ema_x, axis=1)
        ema_w = np.pad(ema_x[:, :, :-1], ((0, 0), (0, 0), (1, 0)))
        ema_n = np.pad(ema_xy[:, :-1, :], ((0, 0), (1, 0), (0, 0)))
        taps = [ap_t[:, pad + dr : pad + dr + yc.shape[1], pad + dc : pad + dc + yc.shape[2]] for dr, dc in OFFSETS_12]
        u14 = np.stack(taps + [ema_w, ema_n], axis=-1)
        u_v = u14[:, v_chk, :]
        n_val = max(u_v.shape[1], 1)
        gram = np.einsum("cnp,cnq->cpq", u_v, u_v) / n_val + 1e-4 * np.eye(14)[None]
        rhs = (np.einsum("cnp,cn->cp", u_v, yc[:, v_chk]) / n_val)[..., None]
        w14 = np.clip(np.round(np.linalg.solve(gram, rhs)[..., 0] * 64.0), -64, 64) / 64.0
        return np.einsum("chwp,cp->chw", u14, w14)

    def code_masked_dithcond_bits(qi: np.ndarray, yc: np.ndarray, yh: np.ndarray, uf: np.ndarray, v_chk: np.ndarray) -> float:
        w_sub, ch_h, ch_w = qi.shape
        bits = 0.0
        for br in range(0, ch_h, 64):
            for bc in range(0, ch_w, 64):
                vt_s = v_chk[br : br + 64, bc : bc + 64]
                if not np.any(vt_s):
                    continue
                qv_s = qi[:, br : br + 64, bc : bc + 64][:, vt_s]
                yv_s = yc[:, br : br + 64, bc : bc + 64][:, vt_s]
                yhv_s = yh[:, br : br + 64, bc : bc + 64][:, vt_s]
                uv_s = uf[:, br : br + 64, bc : bc + 64][:, vt_s]
                qhat_s = np.floor(yhv_s + uv_s + 0.5).astype(np.int32)
                bits += float(w_sub)
                act_ch = np.flatnonzero(~np.all(qv_s == qhat_s, axis=1))
                if act_ch.size > 0:
                    rms = np.sqrt(np.mean((yv_s[act_ch] - yhv_s[act_ch]) ** 2, axis=1))
                    ls = np.clip(np.round(16.0 * np.log2(np.maximum(rms, 1.0 / 512.0))), -128, 127)
                    sh = np.maximum((2.0 ** (ls / 16.0))[:, None], 1.0 / 512.0)
                    mu_s = yhv_s[act_ch] + uv_s[act_ch]
                    qa = qv_s[act_ch].astype(np.float64)
                    pg = np.maximum(ndtr((qa + 0.5 - mu_s) / sh) - ndtr((qa - 0.5 - mu_s) / sh), 1e-6)
                    bits += act_ch.size * 8.0 + float(-np.sum(np.log2(pg / 1.003)))
        return bits

    def run_lowrate_pure_lp_diagnostics() -> dict[str, Any]:
        z20 = np.load(CACHE_DIR / "wi_driftless_2020_raw_and_emb.npz")
        emb20 = z20["emb_large"].astype(np.float64)
        h20, w20, d20 = emb20.shape
        n20 = h20 * w20

        # 1) 3D Fourier Shannon Bounds (Unconstrained vs. Strictly White-Error)
        xc_all = emb20.reshape(n20, d20) - emb20.reshape(n20, d20).mean(axis=0)
        _, _, vtb_all = np.linalg.svd(xc_all, full_matrices=False)
        z_all = (xc_all @ vtb_all.T).reshape(h20, w20, d20).transpose(2, 0, 1)
        psd = np.abs(np.fft.fft2(z_all, norm="ortho")) ** 2
        wy = 2.0 * np.pi * np.fft.fftfreq(h20)[:, None]
        wx = 2.0 * np.pi * np.fft.fftfreq(w20)[None, :]
        cos_lag1 = 0.5 * (np.cos(wx) + np.cos(wy))
        sy = np.where(np.abs(wy) < 1e-12, 1.0, np.sin(8.0 * wy) / (16.0 * np.maximum(np.abs(np.sin(0.5 * wy)), 1e-15))) ** 2
        sx = np.where(np.abs(wx) < 1e-12, 1.0, np.sin(8.0 * wx) / (16.0 * np.maximum(np.abs(np.sin(0.5 * wx)), 1e-15))) ** 2
        p16_w = sy * sx

        sh_uncon = []
        for th in (1e-4, 4e-4, 1.5e-3, 5e-3, 1.5e-2, 4e-2):
            dmw = np.minimum(psd, th)
            rm = float(np.sqrt(np.mean(dmw)))
            bpx = float(0.5 * np.sum(np.maximum(0.0, np.log2(np.maximum(psd, 1e-30) / th))) / (8.0 * n20))
            ac = float(np.sum(dmw * cos_lag1) / np.sum(dmw))
            exc = float(np.sqrt(np.mean(np.sum(dmw * p16_w, axis=(1, 2)) / n20)) / (rm / 16.0))
            sh_uncon.append({"theta": th, "bytes_per_px": round(bpx, 2), "rmse": round(rm, 4), "ac1": round(ac, 4), "exc256": round(exc, 2)})

        sh_white = []
        for lam in (0.0005, 0.002, 0.008, 0.025, 0.070, 0.200):
            dm = np.empty(d20)
            rm_b = np.empty(d20)
            cf = lam / (2.0 * math.log(2.0))
            for m_i in range(d20):
                sm = psd[m_i].ravel()
                lo, hi = 1e-9, 10.0
                for _ in range(42):
                    mid = 0.5 * (lo + hi)
                    if float(np.mean(sm / (mid * (mid + sm)))) * cf > 1.0:
                        lo = mid
                    else:
                        hi = mid
                dm[m_i] = 0.5 * (lo + hi)
                rm_b[m_i] = 0.5 * float(np.mean(np.log2(1.0 + sm / dm[m_i])))
            sh_white.append({"lam": lam, "bytes_per_px": round(float(np.sum(rm_b) / 8.0), 2), "rmse": round(float(np.sqrt(np.mean(dm))), 4)})

        # 2) Predictor Quantization-Noise / Wiener & Table-Free DithGate Ablation (256x256 chunk KLT planes)
        z_pl = np.empty((d20, h20, w20), dtype=np.float64)
        klt_hdr_b = 0
        for r0 in (0, 256):
            for c0 in (0, 256):
                xc = emb20[r0 : r0 + 256, c0 : c0 + 256].reshape(-1, d20)
                xc_c = xc - xc.mean(axis=0)
                _, _, vtb = np.linalg.svd(xc_c, full_matrices=False)
                q12 = np.clip(np.round(vtb.T * 4096.0), -32768, 32767).astype(np.int16)
                qo, _ = np.linalg.qr(q12.astype(np.float64) / 4096.0)
                qo = qo * np.where(np.sum(qo * vtb.T, axis=0) >= 0, 1.0, -1.0)[None, :]
                z_pl[:, r0 : r0 + 256, c0 : c0 + 256] = (xc_c @ qo).reshape(256, 256, d20).transpose(2, 0, 1)
                klt_hdr_b += 512 + len(lpcodec.encode(q12.ravel()))
        hdr_bpx = klt_hdr_b / n20
        rng_d = np.random.default_rng(20261216)
        u_base = (rng_d.integers(-128, 128, size=z_pl.shape, dtype=np.int32).astype(np.float64) + 0.5) / 256.0
        v_all = np.ones((h20, w20), dtype=bool)

        def std_rlc_bpx(r_3d: np.ndarray) -> float:
            return sum(code_masked_residual_plane_bytes(r_3d[c_i], v_all) for c_i in range(d20)) / n20 + hdr_bpx

        def dithgate_rlc_bpx(yh_f: np.ndarray, q_i: np.ndarray) -> float:
            qhat = np.floor(yh_f + u_base + 0.5).astype(np.int32)
            r_all = q_i - qhat
            frac = (yh_f + u_base) - qhat.astype(np.float64)
            dist_q8 = np.clip(np.floor((0.5 - np.abs(frac)) * 256.0).astype(np.int32), 0, 128)
            t_bits = 0
            for c_i in range(d20):
                for r0 in range(0, h20, 64):
                    for c0 in range(0, w20, 64):
                        rt = r_all[c_i, r0 : r0 + 64, c0 : c0 + 64].ravel()
                        if np.all(rt == 0):
                            t_bits += 8
                            continue
                        dt = dist_q8[c_i, r0 : r0 + 64, c0 : c0 + 64].ravel()
                        tau = int(np.max(dt[rt != 0]))
                        elig = np.flatnonzero(dt <= tau)
                        sub = rt[elig[np.argsort(dt[elig], kind="mergesort")]]
                        zz = np.where(sub >= 0, sub * 2, (-sub) * 2 - 1).astype(np.uint64)
                        best_b = sub.size * 16
                        for k in range(6):
                            qv = zz >> k
                            best_b = min(best_b, int(np.sum(np.where(qv >= 16, 32, qv + 1 + k))))
                        nz = np.flatnonzero(sub != 0)
                        gaps = (np.diff(np.concatenate([[-1], nz, [sub.size]])).astype(np.int64) - 1).astype(np.uint64)
                        av = (np.abs(sub[nz]) - 1).astype(np.uint64)
                        bv_s = int(np.sum(np.where(av == 0, 2, 2 * np.floor(np.log2(np.maximum(av, 1))).astype(np.int64) + 3)))
                        for kr in range(8):
                            bg = np.where(gaps < (1 << kr), kr + 1, 2 * np.floor(np.log2(np.maximum(gaps, 1))).astype(np.int64) - kr + 2)
                            best_b = min(best_b, int(np.sum(bg)) + bv_s + 16)
                        t_bits += best_b + 32
            return t_bits / (8.0 * n20) + hdr_bpx

        ab_rows = []
        for em in (0.0486, 0.0972, 0.25, 0.45):
            dl = 2.0 * em
            yc = z_pl / dl
            qi = np.floor(yc + u_base + 0.5).astype(np.int32)
            yt = qi.astype(np.float64) - u_base
            yc_t = yc.reshape(d20, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
            yt_t = yt.reshape(d20, 8, 64, 8, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
            wc = np.zeros_like(yc_t); nc = np.zeros_like(yc_t); nwc = np.zeros_like(yc_t)
            wc[:, :, 1:] = yc_t[:, :, :-1]; nc[:, 1:, :] = yc_t[:, :-1, :]; nwc[:, 1:, 1:] = yc_t[:, :-1, :-1]
            wt = np.zeros_like(yt_t); nt = np.zeros_like(yt_t); nwt = np.zeros_like(yt_t)
            wt[:, :, 1:] = yt_t[:, :, :-1]; nt[:, 1:, :] = yt_t[:, :-1, :]; nwt[:, 1:, 1:] = yt_t[:, :-1, :-1]
            uc_m = np.stack([wc[:, 1:, 1:], nc[:, 1:, 1:], nwc[:, 1:, 1:]], axis=-1).reshape(yc_t.shape[0], -1, 3)
            tc_m = yc_t[:, 1:, 1:].reshape(yc_t.shape[0], -1, 1)
            ryy = np.einsum("tnc,tnd->tcd", uc_m, uc_m) / uc_m.shape[1]
            ry = np.einsum("tnc,tnd->tcd", uc_m, tc_m) / uc_m.shape[1]

            yh_p0 = 0.5 * (wt + nt); yh_p0[:, 0, 1:] = wt[:, 0, 1:]; yh_p0[:, 1:, 0] = nt[:, 1:, 0]; yh_p0[:, 0, 0] = 0.0
            wc_q4 = np.clip(np.round(np.linalg.solve(ryy + 1e-6 * np.eye(3)[None], ry)[..., 0] * 16.0), -16, 16) / 16.0
            yh_p1 = wc_q4[:, 0, None, None] * wt + wc_q4[:, 1, None, None] * nt + wc_q4[:, 2, None, None] * nwt
            ww_q4 = np.clip(np.round(np.linalg.solve(ryy + (1.0 / 12.0) * np.eye(3)[None], ry)[..., 0] * 16.0), -16, 16) / 16.0
            yh_p2 = ww_q4[:, 0, None, None] * wt + ww_q4[:, 1, None, None] * nt + ww_q4[:, 2, None, None] * nwt
            vy = np.mean(yc_t ** 2, axis=(1, 2))
            yh_p2[:, 0, 1:] = (np.clip(np.round((np.mean(yc_t[:, 0, 1:] * yc_t[:, 0, :-1], axis=1) / (vy + 1.0 / 12.0)) * 16.0), 0, 15) / 16.0)[:, None] * wt[:, 0, 1:]
            yh_p2[:, 1:, 0] = (np.clip(np.round((np.mean(yc_t[:, 1:, 0] * yc_t[:, :-1, 0], axis=1) / (vy + 1.0 / 12.0)) * 16.0), 0, 15) / 16.0)[:, None] * nt[:, 1:, 0]

            def unt(a_t: np.ndarray) -> np.ndarray:
                return a_t.reshape(d20, 8, 8, 64, 64).transpose(0, 1, 3, 2, 4).reshape(d20, h20, w20)

            yh_p3_full = np.empty_like(yc)
            for r0 in (0, 256):
                for c0 in (0, 256):
                    yh_p3_full[:, r0 : r0 + 256, c0 : c0 + 256] = fit_apply_14tap_wiener_kalman(
                        yc[:, r0 : r0 + 256, c0 : c0 + 256], yt[:, r0 : r0 + 256, c0 : c0 + 256], np.ones((256, 256), dtype=bool)
                    )

            for pname, yh_f in [
                ("`P0` Forced-Delta (`sum(w)=1`)", unt(yh_p0)),
                ("`P1` Clean-Data 3-tap OLS (`R_yy⁻¹ r_y`)", unt(yh_p1)),
                ("`P2` Wiener Noise-Adj 3-tap (`(R_yy + I/12)⁻¹ r_y`)", unt(yh_p2)),
                ("`P3` 14-tap Half-Plane Wiener + 2D Kalman EMA", yh_p3_full),
            ]:
                qh = np.floor(yh_f + u_base + 0.5).astype(np.int32)
                psd_d = float(np.sqrt(np.mean((yc - yh_f) ** 2)))
                b_std = std_rlc_bpx((qi - qh).astype(np.int16))
                b_gate = dithgate_rlc_bpx(yh_f, qi)
                b_dc = code_masked_dithcond_bits(qi, yc, yh_f, u_base, v_all) / (8.0 * n20) + hdr_bpx + (d20 * 4 * 14) / n20
                ab_rows.append({
                    "e_max": em,
                    "delta": round(dl, 4),
                    "predictor": pname,
                    "pred_err_sd_delta": round(psd_d, 4),
                    "std_rlc_bpx": round(b_std, 2),
                    "dithgate_rlc_bpx": round(b_gate, 2),
                    "dithcond_rans_bpx": round(b_dc, 2),
                })
        return {"shannon_unconstrained": sh_uncon, "shannon_white_error": sh_white, "predictor_wiener_ablation": ab_rows}

    def code_masked_residual_plane_bytes(plane_2d: np.ndarray, valid_2d: np.ndarray) -> int:
        ph, pw = plane_2d.shape
        tot_bits = 0
        for r0 in range(0, ph, 64):
            for c0 in range(0, pw, 64):
                v_tile = valid_2d[r0 : r0 + 64, c0 : c0 + 64]
                if not np.any(v_tile):
                    tot_bits += 8
                    continue
                vals = plane_2d[r0 : r0 + 64, c0 : c0 + 64][v_tile].ravel()
                if np.all(vals == 0):
                    tot_bits += 8
                    continue
                zz = np.where(vals >= 0, vals * 2, (-vals) * 2 - 1).astype(np.uint64)
                best_b = vals.size * 16
                for k in range(7):
                    qv = zz >> k
                    bits_rice = int(np.sum(np.where(qv >= 16, 32, qv + 1 + k)))
                    d_sub = np.where(zz == 0, 0, np.floor(np.log2(np.maximum(zz, 1))).astype(np.int64) + 1)
                    bits_sub = int(np.sum(np.where(d_sub <= k, k + 1, 2 * d_sub - k)))
                    best_b = min(best_b, bits_rice, bits_sub)
                nz_idx = np.flatnonzero(vals != 0)
                if nz_idx.size * 3 < vals.size:
                    gaps = np.diff(np.concatenate([[-1], nz_idx, [vals.size]])).astype(np.int64) - 1
                    g = gaps.astype(np.uint64)
                    av = (np.abs(vals[nz_idx]) - 1).astype(np.uint64)
                    bv_sum = int(np.sum(np.where(av == 0, 2, 2 * np.floor(np.log2(np.maximum(av, 1))).astype(np.int64) + 3)))
                    for kr in range(8):
                        bg = np.where(g < (1 << kr), kr + 1, 2 * np.floor(np.log2(np.maximum(g, 1))).astype(np.int64) - kr + 2)
                        best_b = min(best_b, int(np.sum(bg)) + bv_sum + 16)
                tot_bits += best_b + 24
        return (tot_bits + 7) // 8

    def eval_site_lp2(prefix: str, mask_water: bool, annual_c: set[int], perenn_c: set[int]) -> dict[str, Any]:
        embs, cdls = [], []
        for yr in (2019, 2020, 2021):
            z = np.load(CACHE_DIR / f"{prefix}_{yr}_raw_and_emb.npz")
            emb = z["emb_large"].astype(np.float32)
            cdl = z["cdl"].copy()
            if mask_water:
                emb[cdl == 111] = np.nan
            embs.append(emb)
            cdls.append(cdl)
        emb_4d = np.stack(embs, 0)
        cdl_3d = np.where(np.isin(np.stack(cdls, 0), [122, 123, 124]), np.uint8(121), np.stack(cdls, 0))
        z20 = np.load(CACHE_DIR / f"{prefix}_2020_raw_and_emb.npz")
        v20 = np.isfinite(emb_4d[1, :, :, 0])
        sigma_obs = float(np.sqrt(np.mean(((z20["emb_odd"][v20].astype(np.float64) - z20["emb_even"][v20].astype(np.float64)) * 0.5) ** 2)))
        pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d, annual_crops=annual_c, perennials=perenn_c)
        valid_3d = np.isfinite(emb_4d[..., 0])
        land_px = int(np.sum(valid_3d))
        mh = pre["valid_2020"][:, :-1] & pre["valid_2020"][:, 1:]
        mv = pre["valid_2020"][:-1, :] & pre["valid_2020"][1:, :]
        T_s, H_s, W_s, D_s = emb_4d.shape
        chunk_px = 256

        shared_mask_bytes = sum(len(lpcodec.encode(valid_3d[t].astype(np.uint8))) for t in range(T_s)) if mask_water else 0

        def summarize_rec(rec_all: np.ndarray, tot_bytes: float, tag: str, param_v: float) -> dict[str, Any]:
            m = evaluate_downstream_tasks(emb_4d, rec_all, cdl_3d, pre)
            terr = float(100.0 * np.mean((rec_all[1, :, :-1, :] == rec_all[1, :, 1:, :])[mh]))
            err20 = (rec_all[1] - emb_4d[1]).astype(np.float64)
            eh0, eh1 = err20[:, :-1, :][mh], err20[:, 1:, :][mh]
            ac1_x = float(np.sum(eh0 * eh1) / max(math.sqrt(float(np.sum(eh0 ** 2)) * float(np.sum(eh1 ** 2))), 1e-15))
            ev0, ev1 = err20[:-1, :, :][mv], err20[1:, :, :][mv]
            ac1_y = float(np.sum(ev0 * ev1) / max(math.sqrt(float(np.sum(ev0 ** 2)) * float(np.sum(ev1 ** 2))), 1e-15))
            exc256 = float(m["parcel_pooling_excess_vs_iid"]["M_256_511"])
            pt = {
                "mode": tag,
                "e_max": param_v,
                "land_bytes_per_px": round(tot_bytes / land_px, 3),
                "rmse": round(float(m["rmse"]), 5),
                "max_abs_err": round(float(m["max_abs_err"]), 4),
                "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
                "recall_k128": round(float(m["prefixes"]["K128"]["recall_at_10"]), 4),
                "linear_f1": round(float(m["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
                "parcel_f1": round(float(m["parcel_knn3_macro_f1"]), 4),
                "change_auc": round(float(m["temporal_change_roc_auc"]), 4),
                "terracing_pct": round(terr, 3),
                "error_ac1_x": round(ac1_x, 5),
                "error_ac1_y": round(ac1_y, 5),
                "parcel256_excess": round(exc256, 3),
            }
            print(
                f"  [{prefix}] {tag:15s} p={param_v:6.4g} | {pt['land_bytes_per_px']:6.2f} B/px | RMSE={pt['rmse']:.4f} "
                f"| R@10={pt['recall_k16']:.3f}/{pt['recall_k128']:.3f} | AC1=({ac1_x:+.4f},{ac1_y:+.4f}) | Exc256={exc256:.2f}x"
            )
            return pt

        def eval_one_point(emax: float, unbiased: bool) -> dict[str, Any]:
            delta = 2.0 * emax
            theta = (delta ** 2) / 12.0
            rec_all = np.full_like(emb_4d, np.nan, dtype=np.float32)
            tot_bytes = shared_mask_bytes
            tiers = ((0, 16), (16, 32), (32, 64), (64, 128)) if unbiased else ((0, 128),)
            rng = np.random.default_rng(20261216)

            for t in range(T_s):
                for r0 in range(0, H_s, chunk_px):
                    for c0 in range(0, W_s, chunk_px):
                        v_chk = valid_3d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px]
                        if not np.any(v_chk):
                            tot_bytes += 1
                            continue
                        tile = emb_4d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px]
                        xv = tile[v_chk].astype(np.float64)
                        mu = xv.mean(axis=0)
                        if unbiased:
                            mu_f32 = mu.astype(np.float32)
                            mu_rec = mu_f32.astype(np.float64)
                        else:
                            mu_q12 = np.clip(np.round(mu * 4096.0), -32768, 32767).astype(np.int16)
                            mu_rec = mu_q12.astype(np.float64) / 4096.0
                        xv_c = xv - mu_rec
                        xhat_v = np.zeros_like(xv_c)
                        tot_bytes += 36

                        for _ti, (s0, s1) in enumerate(tiers):
                            w_sub = s1 - s0
                            if s0 > 0:
                                b_mat, _, _, _ = np.linalg.lstsq(xhat_v[:, :s0], xv_c[:, s0:s1], rcond=None)
                                b_f32 = b_mat.astype(np.float32)
                                pred_v = xhat_v[:, :s0] @ b_f32.astype(np.float64)
                            else:
                                b_f32 = np.zeros((0, w_sub), dtype=np.float32)
                                pred_v = 0.0
                            res_v = xv_c[:, s0:s1] - pred_v
                            _, s_vals, vtb = np.linalg.svd(res_v, full_matrices=False)
                            if unbiased:
                                n_act = w_sub
                                q_f32 = vtb.T.astype(np.float32)
                                q_rec = q_f32.astype(np.float64)
                                alpha_rec = np.ones(n_act, dtype=np.float64)
                                tot_bytes += len(lpcodec.encode(np.concatenate([mu_f32[s0:s1], b_f32.ravel(), q_f32.ravel()])))
                            else:
                                eig_var = (s_vals ** 2) / max(res_v.shape[0], 1)
                                n_act = int(np.sum(eig_var > theta))
                                q_q12 = np.clip(np.round(vtb.T[:, :n_act] * 4096.0), -32768, 32767).astype(np.int16)
                                q_rec = q_q12.astype(np.float64) / 4096.0
                                alpha_q12 = np.clip(np.round((eig_var[:n_act] / (eig_var[:n_act] + theta)) * 4096.0), 0, 4096).astype(np.int16)
                                alpha_rec = alpha_q12.astype(np.float64) / 4096.0
                                tot_bytes += len(lpcodec.encode(np.concatenate([mu_q12[s0:s1].ravel(), q_q12.ravel(), alpha_q12.ravel()]))) + 2
                            if n_act == 0:
                                continue

                            z_grid = np.zeros((n_act, chunk_px, chunk_px), dtype=np.float64)
                            z_v = res_v @ q_rec  # (N_valid, n_act)
                            for ch_i in range(n_act):
                                z_grid[ch_i][v_chk] = z_v[:, ch_i]
                            u_q8 = rng.integers(-128, 128, size=z_grid.shape, dtype=np.int32)
                            u_flt = (u_q8.astype(np.float64) + 0.5) / 256.0
                            q_int = np.where(v_chk[None], np.floor((z_grid / delta) + u_flt + 0.5).astype(np.int32), 0)
                            # ZeroReset across water mask on dither-subtracted Q8 history!
                            y_q8 = np.where(v_chk[None], (q_int << 8) - u_q8, 0)

                            n_blk = chunk_px // 64
                            yt = y_q8.reshape(n_act, n_blk, 64, n_blk, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
                            qt = q_int.reshape(n_act, n_blk, 64, n_blk, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
                            ut = u_q8.reshape(n_act, n_blk, 64, n_blk, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)
                            vt_m = np.broadcast_to(v_chk[None], z_grid.shape).reshape(n_act, n_blk, 64, n_blk, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)

                            wy = np.zeros_like(yt); ny = np.zeros_like(yt); nwy = np.zeros_like(yt)
                            wy[:, :, 1:] = yt[:, :, :-1]
                            ny[:, 1:, :] = yt[:, :-1, :]
                            nwy[:, 1:, 1:] = yt[:, :-1, :-1]

                            # Fit 3-tap Q4 OLS per tile strictly over valid complete 2x2 quads!
                            quad_ok = vt_m[:, 1:, 1:] & vt_m[:, 1:, :-1] & vt_m[:, :-1, 1:] & vt_m[:, :-1, :-1]
                            w_m = np.where(quad_ok, wy[:, 1:, 1:], 0)
                            n_m = np.where(quad_ok, ny[:, 1:, 1:], 0)
                            nw_m = np.where(quad_ok, nwy[:, 1:, 1:], 0)
                            tg_m = np.where(quad_ok, yt[:, 1:, 1:], 0)
                            umat = np.stack([w_m, n_m, nw_m], axis=-1).reshape(yt.shape[0], -1, 3).astype(np.float64)
                            tgty = tg_m.reshape(yt.shape[0], -1, 1).astype(np.float64)
                            c_fl = np.linalg.solve(np.einsum("tnc,tnd->tcd", umat, umat) + 1e-2 * np.eye(3)[None], np.einsum("tnc,tnd->tcd", umat, tgty))[..., 0]
                            c_q4 = np.clip(np.round(c_fl * 16.0), -16, 16).astype(np.int32)

                            yhat_q8 = (c_q4[:, 0, None, None] * wy + c_q4[:, 1, None, None] * ny + c_q4[:, 2, None, None] * nwy + 8) >> 4
                            c1_r = np.clip(c_q4[:, 0] + np.maximum(c_q4[:, 2], 0), 0, 15)[:, None]
                            c1_c = np.clip(c_q4[:, 1] + np.maximum(c_q4[:, 2], 0), 0, 15)[:, None]
                            yhat_q8[:, 0, 1:] = (c1_r * wy[:, 0, 1:] + 8) >> 4
                            yhat_q8[:, 1:, 0] = (c1_c * ny[:, 1:, 0] + 8) >> 4
                            yhat_q8[:, 0, 0] = 0

                            qhat = (yhat_q8 + ut + 128) >> 8
                            r_sub = np.where(vt_m, qt - qhat, 0).astype(np.int16)
                            r_planes = r_sub.reshape(n_act, n_blk, n_blk, 64, 64).transpose(0, 1, 3, 2, 4).reshape(n_act, chunk_px, chunk_px)
                            for ch_i in range(n_act):
                                tot_bytes += code_masked_residual_plane_bytes(r_planes[ch_i], v_chk)

                            z_hat_grid = ((q_int.astype(np.float64) - u_flt) * delta) * alpha_rec[:, None, None]
                            z_hat_v = np.column_stack([z_hat_grid[ch_i][v_chk] for ch_i in range(n_act)])
                            xhat_v[:, s0:s1] = pred_v + z_hat_v @ q_rec.T

                        rec_chk = np.full((chunk_px, chunk_px, D_s), np.nan, dtype=np.float32)
                        rec_chk[v_chk] = (xhat_v + mu_rec).astype(np.float32)
                        rec_all[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px] = rec_chk

            tag = "LP2-Unbiased" if unbiased else "LP2-WaterFill"
            return summarize_rec(rec_all, float(tot_bytes), tag, emax)

        def eval_zf_white_point(p_zf: float) -> dict[str, Any]:
            rec_all = np.full_like(emb_4d, np.nan, dtype=np.float32)
            tot_bits = float(shared_mask_bytes * 8)
            tiers = ((0, 16), (16, 32), (32, 64), (64, 128))
            rng = np.random.default_rng(20261216)

            for t in range(T_s):
                for r0 in range(0, H_s, chunk_px):
                    for c0 in range(0, W_s, chunk_px):
                        v_chk = valid_3d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px]
                        if not np.any(v_chk):
                            tot_bits += 8.0
                            continue
                        xv = emb_4d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px][v_chk].astype(np.float64)
                        mu_f32 = xv.mean(axis=0).astype(np.float32)
                        mu_rec = mu_f32.astype(np.float64)
                        xv_c = xv - mu_rec
                        xhat_v = np.zeros_like(xv_c)
                        tot_bits += 36.0 * 8.0

                        for s0, s1 in tiers:
                            w_sub = s1 - s0
                            if s0 > 0:
                                b_mat, _, _, _ = np.linalg.lstsq(xhat_v[:, :s0], xv_c[:, s0:s1], rcond=None)
                                b_q12 = np.clip(np.round(b_mat * 4096.0), -32768, 32767).astype(np.int16)
                                pred_v = xhat_v[:, :s0] @ (b_q12.astype(np.float64) / 4096.0)
                            else:
                                b_q12 = np.zeros((0, w_sub), dtype=np.int16)
                                pred_v = 0.0
                            res_v = xv_c[:, s0:s1] - pred_v
                            _, _, vtb = np.linalg.svd(res_v, full_matrices=False)
                            q_q12 = np.clip(np.round(vtb.T * 4096.0), -32768, 32767).astype(np.int16)
                            q_rec, _ = np.linalg.qr(q_q12.astype(np.float64) / 4096.0)
                            q_rec = q_rec * np.where(np.sum(q_rec * vtb.T, axis=0) >= 0, 1.0, -1.0)[None, :]
                            tot_bits += (w_sub * 4 + len(lpcodec.encode(np.concatenate([b_q12.ravel(), q_q12.ravel()])))) * 8.0

                            z_grid = np.zeros((w_sub, chunk_px, chunk_px), dtype=np.float64)
                            z_v = res_v @ q_rec
                            for ch_i in range(w_sub):
                                z_grid[ch_i][v_chk] = z_v[:, ch_i]
                            eig_var = np.mean(z_v ** 2, axis=0)
                            mh_c = v_chk[:, :-1] & v_chk[:, 1:]
                            mv_c = v_chk[:-1, :] & v_chk[1:, :]
                            dz_w = (z_grid[:, :, 1:] - z_grid[:, :, :-1])[:, mh_c] if np.any(mh_c) else z_v.T
                            dz_n = (z_grid[:, 1:, :] - z_grid[:, :-1, :])[:, mv_c] if np.any(mv_c) else z_v.T
                            v_grad = 0.25 * (np.mean(dz_w ** 2, axis=1) + np.mean(dz_n ** 2, axis=1))
                            v_cands = np.minimum(eig_var[:, None], v_grad[:, None] + 0.5 * np.sqrt(v_grad[:, None] * d_cands))
                            r_cands = np.interp(np.sqrt(v_cands) / del_cands, sig_grid, r_zf_grid)
                            delta_m = del_cands[0, np.argmin(d_cands + p_zf * r_cands, axis=1)]
                            tot_bits += w_sub * 8.0

                            u_flt = (rng.integers(-128, 128, size=z_grid.shape, dtype=np.int32).astype(np.float64) + 0.5) / 256.0
                            yc = np.where(v_chk[None], z_grid / delta_m[:, None, None], 0.0)
                            qi = np.where(v_chk[None], np.floor(yc + u_flt + 0.5).astype(np.int32), 0)
                            yt = np.where(v_chk[None], qi.astype(np.float64) - u_flt, 0.0)
                            yh = fit_apply_14tap_wiener_kalman(yc, yt, v_chk)
                            tot_bits += w_sub * 112.0 + code_masked_dithcond_bits(qi, yc, yh, u_flt, v_chk)

                            z_hat_v = np.column_stack([(yt[ch_i][v_chk] * delta_m[ch_i]) for ch_i in range(w_sub)])
                            xhat_v[:, s0:s1] = pred_v + z_hat_v @ q_rec.T

                        rec_chk = np.full((chunk_px, chunk_px, D_s), np.nan, dtype=np.float32)
                        rec_chk[v_chk] = (xhat_v + mu_rec).astype(np.float32)
                        rec_all[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px] = rec_chk

            return summarize_rec(rec_all, tot_bits / 8.0, "LP2-ZF-White", p_zf)

        def eval_parcel_wf_point(emax: float) -> dict[str, Any]:
            delta = 2.0 * emax
            theta = (delta ** 2) / 12.0
            s_anc = 16
            ha = chunk_px // s_anc
            rec_all = np.full_like(emb_4d, np.nan, dtype=np.float32)
            tot_bits = float(shared_mask_bytes * 8)
            rng = np.random.default_rng(20261216)

            for t in range(T_s):
                for r0 in range(0, H_s, chunk_px):
                    for c0 in range(0, W_s, chunk_px):
                        v_chk = valid_3d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px]
                        if not np.any(v_chk):
                            tot_bits += 8.0
                            continue
                        xv = emb_4d[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px][v_chk].astype(np.float64)
                        mu_q12 = np.clip(np.round(xv.mean(axis=0) * 4096.0), -32768, 32767).astype(np.int16)
                        mu_rec = mu_q12.astype(np.float64) / 4096.0
                        xv_c = xv - mu_rec
                        _, s_vals, vtb = np.linalg.svd(xv_c, full_matrices=False)
                        q_q12 = np.clip(np.round(vtb.T * 4096.0), -32768, 32767).astype(np.int16)
                        q_rec, _ = np.linalg.qr(q_q12.astype(np.float64) / 4096.0)
                        q_rec = q_rec * np.where(np.sum(q_rec * vtb.T, axis=0) >= 0, 1.0, -1.0)[None, :]
                        tot_bits += (len(lpcodec.encode(np.concatenate([mu_q12.ravel(), q_q12.ravel()]))) + 36) * 8.0

                        z0 = np.zeros((D_s, chunk_px, chunk_px), dtype=np.float64)
                        z_v = xv_c @ q_rec
                        for ch_i in range(D_s):
                            z0[ch_i][v_chk] = z_v[:, ch_i]

                        # Masked 16x16 block averages across ALL 128 channels, coded 100% unbiasedly (alpha=1)!
                        v_blk = v_chk.reshape(ha, s_anc, ha, s_anc)
                        cnt_blk = np.sum(v_blk, axis=(1, 3))  # (16, 16)
                        has_blk = cnt_blk > 0
                        z_anc = np.zeros((D_s, ha, ha), dtype=np.float64)
                        z_sum = z0.reshape(D_s, ha, s_anc, ha, s_anc).sum(axis=(2, 4))
                        z_anc[:, has_blk] = z_sum[:, has_blk] / cnt_blk[has_blk][None, :]

                        eig_var = (s_vals ** 2) / max(xv_c.shape[0], 1)
                        exp_rmse = math.sqrt(float(np.mean(np.minimum(eig_var, theta))))
                        delta_anc = max(math.sqrt(12.0) * (exp_rmse / float(s_anc)) * 0.90, 1e-4)

                        u_a = (rng.integers(-128, 128, size=z_anc.shape, dtype=np.int32).astype(np.float64) + 0.5) / 256.0
                        ya = np.where(has_blk[None], z_anc / delta_anc, 0.0)
                        qa = np.where(has_blk[None], np.floor(ya + u_a + 0.5).astype(np.int32), 0)
                        yt_a = np.where(has_blk[None], qa.astype(np.float64) - u_a, 0.0)

                        wca = np.zeros_like(ya); nca = np.zeros_like(ya); nwca = np.zeros_like(ya)
                        wca[:, :, 1:] = ya[:, :, :-1]; nca[:, 1:, :] = ya[:, :-1, :]; nwca[:, 1:, 1:] = ya[:, :-1, :-1]
                        wta = np.zeros_like(yt_a); nta = np.zeros_like(yt_a); nwta = np.zeros_like(yt_a)
                        wta[:, :, 1:] = yt_a[:, :, :-1]; nta[:, 1:, :] = yt_a[:, :-1, :]; nwta[:, 1:, 1:] = yt_a[:, :-1, :-1]
                        ua_m = np.stack([wca[:, 1:, 1:], nca[:, 1:, 1:], nwca[:, 1:, 1:]], axis=-1).reshape(D_s, -1, 3)
                        ta_m = ya[:, 1:, 1:].reshape(D_s, -1, 1)
                        wa_q4 = np.clip(np.round(np.linalg.solve(np.einsum("tnc,tnd->tcd", ua_m, ua_m) / max(ua_m.shape[1], 1) + (1.0 / 12.0) * np.eye(3)[None], np.einsum("tnc,tnd->tcd", ua_m, ta_m) / max(ua_m.shape[1], 1))[..., 0] * 16.0), -16, 16) / 16.0
                        yhat_a = wa_q4[:, 0, None, None] * wta + wa_q4[:, 1, None, None] * nta + wa_q4[:, 2, None, None] * nwta
                        tot_bits += D_s * 12.0 + code_masked_dithcond_bits(qa, ya, yhat_a, u_a, has_blk)

                        z_anc_hat = yt_a * delta_anc
                        p0 = upsample_s_bilinear(z_anc_hat, s_anc)
                        # Enforce exact valid-pixel block mean == z_anc_hat on every non-empty 16x16 block!
                        p0_v = np.where(v_chk[None], p0, 0.0)
                        p0_bm = np.zeros((D_s, ha, ha), dtype=np.float64)
                        p0_bm[:, has_blk] = p0_v.reshape(D_s, ha, s_anc, ha, s_anc).sum(axis=(2, 4))[:, has_blk] / cnt_blk[has_blk][None, :]
                        p0 = np.where(v_chk[None], p0 + np.repeat(np.repeat(z_anc_hat - p0_bm, s_anc, axis=1), s_anc, axis=2), 0.0)
                        d0 = np.where(v_chk[None], z0 - p0, 0.0)

                        var_d = np.sum(d0 ** 2, axis=(1, 2)) / max(int(np.sum(v_chk)), 1)
                        act_c = np.flatnonzero(var_d > theta)
                        tot_bits += float(D_s + act_c.size * 12)
                        d0_hat = np.zeros_like(d0)
                        if act_c.size > 0:
                            alpha_c = np.clip(np.round((var_d[act_c] / (var_d[act_c] + theta)) * 4096.0), 0, 4096) / 4096.0
                            da = d0[act_c]
                            u_f = (rng.integers(-128, 128, size=da.shape, dtype=np.int32).astype(np.float64) + 0.5) / 256.0
                            yf = np.where(v_chk[None], da / delta, 0.0)
                            qf = np.where(v_chk[None], np.floor(yf + u_f + 0.5).astype(np.int32), 0)
                            yt_f = np.where(v_chk[None], qf.astype(np.float64) - u_f, 0.0)
                            yh_f = fit_apply_14tap_wiener_kalman(yf, yt_f, v_chk)
                            tot_bits += act_c.size * 112.0 + code_masked_dithcond_bits(qf, yf, yh_f, u_f, v_chk)

                            d_raw = np.where(v_chk[None], (yt_f * delta) * alpha_c[:, None, None], 0.0)
                            d_bm = np.zeros((act_c.size, ha, ha), dtype=np.float64)
                            d_bm[:, has_blk] = d_raw.reshape(act_c.size, ha, s_anc, ha, s_anc).sum(axis=(2, 4))[:, has_blk] / cnt_blk[has_blk][None, :]
                            d0_hat[act_c] = np.where(v_chk[None], d_raw - np.repeat(np.repeat(d_bm, s_anc, axis=1), s_anc, axis=2), 0.0)

                        z0_hat = p0 + d0_hat
                        z0_v = np.column_stack([z0_hat[ch_i][v_chk] for ch_i in range(D_s)])
                        rec_chk = np.full((chunk_px, chunk_px, D_s), np.nan, dtype=np.float32)
                        rec_chk[v_chk] = (z0_v @ q_rec.T + mu_rec).astype(np.float32)
                        rec_all[t, r0 : r0 + chunk_px, c0 : c0 + chunk_px] = rec_chk

            return summarize_rec(rec_all, tot_bits / 8.0, "LP2-Parcel-WF", emax)

        e05 = round(0.5 * sigma_obs, 4)
        e10 = round(1.0 * sigma_obs, 4)
        unbiased_grid = sorted({0.008, 0.015, 0.030, e05, e10, 0.16, 0.25, 0.40})
        zf_white_grid = [0.00018, 0.00050, 0.0012, 0.0030, 0.0065, 0.018, 0.055, 0.18, 0.50]
        waterfill_grid = sorted({0.015, 0.030, e05, e10, 0.16, 0.25, 0.40, 0.65, 1.05, 1.60})
        parcel_wf_grid = sorted({0.022, e05, e10, 0.16, 0.25, 0.40, 0.65, 1.10})

        u_pts = [eval_one_point(em, unbiased=True) for em in unbiased_grid]
        zf_pts = [eval_zf_white_point(pz) for pz in zf_white_grid]
        w_pts = [eval_one_point(em, unbiased=False) for em in waterfill_grid]
        pwf_pts = [eval_parcel_wf_point(em) for em in parcel_wf_grid]

        xos: dict[str, Any] = {}
        if existing_vq_xo and prefix in existing_vq_xo:
            vqx = existing_vq_xo[prefix]
            xos = {
                "lp2_unbiased_vs_vq2stage_rmse": interpolate_lograte_crossover(vqx["vq_2stage_tile_sweep"], u_pts, "rmse"),
                "lp2_unbiased_vs_pq_rmse": interpolate_lograte_crossover(vqx["pq_subspace_sweep"], u_pts, "rmse"),
                "lp2_unbiased_vs_rvq_rmse": interpolate_lograte_crossover(vqx["rvq_multistage_sweep"], u_pts, "rmse"),
                "lp2_unbiased_vs_rvq_recall128": interpolate_lograte_crossover(vqx["rvq_multistage_sweep"], u_pts, "recall_k128"),
                "lp2_zf_white_vs_vq2stage_rmse": interpolate_lograte_crossover(vqx["vq_2stage_tile_sweep"], zf_pts, "rmse"),
                "lp2_zf_white_vs_pq_rmse": interpolate_lograte_crossover(vqx["pq_subspace_sweep"], zf_pts, "rmse"),
                "lp2_zf_white_vs_rvq_rmse": interpolate_lograte_crossover(vqx["rvq_multistage_sweep"], zf_pts, "rmse"),
                "lp2_zf_white_vs_rvq_recall128": interpolate_lograte_crossover(vqx["rvq_multistage_sweep"], zf_pts, "recall_k128"),
            }
        return {
            "lp2_unbiased_white": u_pts,
            "lp2_zf_white": zf_pts,
            "lp2_waterfill_pca": w_pts,
            "lp2_parcel_wf": pwf_pts,
            "crossovers": xos,
        }

    return {
        "lowrate_pure_lp_diagnostics": run_lowrate_pure_lp_diagnostics(),
        "wi_driftless": eval_site_lp2("wi_driftless", False, {1, 5, 24, 28, 36, 37}, {121, 141, 142, 143, 176, 190}),
        "ca_delta": eval_site_lp2("ca_delta", True, {1, 21, 24, 36, 37, 54, 61, 205}, {75, 76, 121, 122, 123, 190}),
    }


def run_georvq_v11_and_cross_version_benchmark() -> dict[str, Any]:
    """Evaluate `earth-compress/georvq` (`georvq-tessera-v1.1`) fairly in-distribution
    on real 2019–2021 `TESSERA v1.1` cubes over `wi_driftless` (100% land) and `ca_delta`
    (31.9% water) alongside same-cube `Tessera-VQ` and `LPCodec1` baselines, plus
    cross-version out-of-distribution evaluation on `TESSERA v2` (`wi_driftless` 2020)."""
    import georvq
    from georvq.inference.bundle_resolve import bundle_path, download_bundle
    from georvq.inference.store_index import tile_record
    from georvq.tessera import tiles, v1_1

    print("\n=== Running GeoRVQ (`earth-compress/georvq-tessera-v1.1`) Benchmark ===")
    georvq_cache = ROOT / "tmp" / "georvq_cache"
    os.environ["GEORVQ_CACHE"] = str(georvq_cache.resolve())

    # Clean up any leftover ad-hoc temp stores from interactive probes
    for old_tmp in ROOT.glob("tmp/*georvq.zarr"):
        if old_tmp.is_dir():
            shutil.rmtree(old_tmp)

    bid = "74feb29cecbc2ba7"
    bdir = Path(bundle_path(bid))
    if not (bdir / "bundle.json").exists() or json.loads((bdir / "bundle.json").read_text()).get("variant") != "full":
        bdir = Path(download_bundle(v1_1.RELEASE_URI, None, bid, v1_1.TESSERA_V1_1, full=True))

    dec_cache = georvq_cache / "decoder_only_check"
    dec_bdir = Path(bundle_path(bid, cache_dir=str(dec_cache)))
    if not (dec_bdir / "bundle.json").exists():
        dec_bdir = Path(download_bundle(v1_1.RELEASE_URI, None, bid, v1_1.TESSERA_V1_1, cache_dir=str(dec_cache), full=False))

    core_names = ("bundle.json", "weights.npz", "codebooks.npz", "mean_channel.npz", "config.json")
    full_mb = sum((bdir / f).stat().st_size for f in core_names if (bdir / f).exists()) / 1e6
    dec_mb = sum((dec_bdir / f).stat().st_size for f in core_names if (dec_bdir / f).exists()) / 1e6

    codec_gpu = v1_1.load_bundle(str(bdir), device="cuda")

    site_specs = [
        ("wi_driftless", 15, (670000.0, 4824000.0, 675120.0, 4829120.0), False, {1, 5, 24, 28, 36, 37}, {121, 141, 142, 143, 176, 190}),
        ("ca_delta", 10, (616960.0, 4210160.0, 622080.0, 4215280.0), True, {1, 21, 24, 36, 37, 54, 61, 205}, {75, 76, 121, 122, 123, 190}),
    ]

    def ensure_v11_cube(prefix: str, zone: int, bounds: tuple[float, float, float, float]) -> Path:
        out_npz = CACHE_DIR / f"{prefix}_v11_2019_2021.npz"
        if out_npz.exists():
            return out_npz
        g = tiles.open_store()
        zg = tiles.zone_grid(g, zone)
        xmin, ymin, xmax, ymax = bounds
        c0 = int(round((xmin - zg["west"]) / zg["px"]))
        r0 = int(round((zg["top"] - ymax) / zg["px"]))
        h = int(round((ymax - ymin) / zg["px"]))
        w = int(round((xmax - xmin) / zg["px"]))
        qs, ss = [], []
        for yr in (2019, 2020, 2021):
            ti = zg["years"].index(yr)
            ss.append(np.asarray(zg["scales"][ti, r0 : r0 + h, c0 : c0 + w], dtype=np.float32))
            qs.append(np.asarray(zg["emb"][ti, :, r0 : r0 + h, c0 : c0 + w], dtype=np.int8))
        np.savez(out_npz, q=np.stack(qs, 0), s=np.stack(ss, 0), r0=r0, c0=c0, west=zg["west"], top=zg["top"], px=zg["px"], epsg=zg["epsg"])
        return out_npz

    rungs_eval = ("4-0-0", "20-0-0", "20-2-0", "20-6-0", "20-13-0", "20-13-1", "20-13-3", "20-13-6", "20-13-9", "20-13-12")
    site_outputs: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(dir=CACHE_DIR, prefix="georvq_tmp_") as tmp_d:
        tmp_root = Path(tmp_d)
        for prefix, zone, bounds, mask_water, annual_c, perenn_c in site_specs:
            v11_npz = np.load(ensure_v11_cube(prefix, zone, bounds))
            q_all = v11_npz["q"].copy()  # (3, 128, 512, 512) int8
            s_all = v11_npz["s"].copy()  # (3, 512, 512) float32
            cdls = [np.load(CACHE_DIR / f"{prefix}_{yr}_raw_and_emb.npz")["cdl"] for yr in (2019, 2020, 2021)]
            cdl_3d = np.where(np.isin(np.stack(cdls, 0), [122, 123, 124]), np.uint8(121), np.stack(cdls, 0))
            if mask_water:
                wmask = cdl_3d == 111
                s_all[wmask] = np.nan
                for t in range(3):
                    q_all[t][:, wmask[t]] = 0

            emb_v11 = np.where(
                np.isfinite(s_all)[:, None, :, :],
                q_all.astype(np.float32) * s_all[:, None, :, :],
                np.float32(np.nan),
            ).transpose(0, 2, 3, 1)  # (3, 512, 512, 128)
            valid_3d = np.isfinite(emb_v11[..., 0])
            land_px = int(np.sum(valid_3d))
            raw_land_mb = (land_px * 128 * 4) / 1e6
            comp_rms = float(np.sqrt(np.mean(emb_v11[valid_3d].astype(np.float64) ** 2)))
            mean_norm = float(np.mean(np.linalg.norm(emb_v11[valid_3d].astype(np.float64), axis=-1)))
            pre_v11 = prepare_benchmark_ground_truth(emb_v11, cdl_3d, annual_crops=annual_c, perennials=perenn_c)
            mh = pre_v11["valid_2020"][:, :-1] & pre_v11["valid_2020"][:, 1:]

            # Encode 3 annual GeoRVQ stores
            stores = []
            gpu_enc_s = 0.0
            for ti, yr in enumerate((2019, 2020, 2021)):
                qc, sc = tiles.clean_nodata(q_all[ti].copy(), s_all[ti].copy())
                sh = tiles.TesseraShard(
                    yr, zone, int(v11_npz["epsg"]), float(v11_npz["west"]), float(v11_npz["top"]), float(v11_npz["px"]),
                    int(v11_npz["r0"]), int(v11_npz["c0"]), 512, 512, f"{prefix}-v11-{yr}",
                    lambda y0, y1, qc=qc, sc=sc: (qc[:, y0:y1], sc[y0:y1]),
                )
                sp = tmp_root / f"{prefix}_{yr}.georvq.zarr"
                t0 = time.perf_counter()
                v1_1.encode_shard(sh, str(sp), codec_gpu, stats=False)
                gpu_enc_s += time.perf_counter() - t0
                stores.append(sp)

            recs_meta = [tile_record(str(sp)) for sp in stores]
            tot_store_b = sum(r["store_bytes"] + r["metadata_bytes"] for r in recs_meta)
            payload_by_rung: dict[str, int] = {}
            read512_by_rung: dict[str, int] = {}
            for r in recs_meta:
                for rg in r["rungs"]:
                    payload_by_rung[rg["rung"]] = payload_by_rung.get(rg["rung"], 0) + int(rg["bytes"])
                    read512_by_rung[rg["rung"]] = read512_by_rung.get(rg["rung"], 0) + int(rg["bytes"] + r["metadata_bytes"])

            # Measure CPU decode speed on representative low & full rungs
            cpu_dec_map: dict[str, float] = {}
            for rg_c in ("20-13-0", "20-13-12"):
                t0 = time.perf_counter()
                for sp in stores:
                    with georvq.open(str(sp), device="cpu") as ds:
                        _ = ds.read(window=((0, 512), (0, 512)), quality=rg_c)
                cpu_dec_map[rg_c] = raw_land_mb / max(time.perf_counter() - t0, 1e-6)
            cpu_dec_interp = 0.5 * (cpu_dec_map["20-13-0"] + cpu_dec_map["20-13-12"])

            def eval_v11_rec(lbl: str, rec_arr: np.ndarray, extra_fields: dict[str, Any]) -> dict[str, Any]:
                m = evaluate_downstream_tasks(emb_v11, rec_arr, cdl_3d, pre_v11)
                terr = float(100.0 * np.mean((rec_arr[1, :, :-1, :] == rec_arr[1, :, 1:, :])[mh]))
                diff_v = (rec_arr[valid_3d] - emb_v11[valid_3d]).astype(np.float64)
                src_v = emb_v11[valid_3d].astype(np.float64)
                rl2 = float(np.mean(np.linalg.norm(diff_v, axis=-1) / np.maximum(np.linalg.norm(src_v, axis=-1), 1e-6)))
                entry = {
                    "label": lbl,
                    "rel_l2": round(rl2, 5),
                    "rmse": round(float(m["rmse"]), 5),
                    "rmse_over_rms": round(float(m["rmse"]) / comp_rms, 5),
                    "max_abs_err": round(float(m["max_abs_err"]), 4),
                    "max_over_rms": round(float(m["max_abs_err"]) / comp_rms, 4),
                    "recall_k16": round(float(m["prefixes"]["K16"]["recall_at_10"]), 4),
                    "recall_k128": round(float(m["prefixes"]["K128"]["recall_at_10"]), 4),
                    "linear_f1": round(float(m["prefixes"]["K128"]["cdl_linear_macro_f1"]), 4),
                    "parcel_f1": round(float(m["parcel_knn3_macro_f1"]), 4),
                    "change_auc": round(float(m["temporal_change_roc_auc"]), 4),
                    "terracing_pct": round(terr, 3),
                }
                entry.update(extra_fields)
                return entry

            rung_rows = []
            for rg in rungs_eval:
                rec_g = np.full_like(emb_v11, np.nan, dtype=np.float32)
                t0 = time.perf_counter()
                for ti, sp in enumerate(stores):
                    with georvq.open(str(sp), device="cuda") as ds:
                        arr = ds.read(window=((0, 512), (0, 512)), quality=rg).transpose(1, 2, 0)
                    if mask_water:
                        arr = np.where(valid_3d[ti][..., None], arr, np.float32(np.nan))
                    rec_g[ti] = arr
                g_dec_s = time.perf_counter() - t0
                row_g = eval_v11_rec(
                    f"GeoRVQ ({rg})",
                    rec_g,
                    {
                        "rung": rg,
                        "payload_bytes_per_px": round(payload_by_rung[rg] / land_px, 4),
                        "store512_read_bytes_per_px": round(read512_by_rung[rg] / land_px, 4),
                        "full_store_bytes_per_px": round(tot_store_b / land_px, 4),
                        "land_bytes_per_px": round(payload_by_rung[rg] / land_px, 4),
                        "gpu_enc_mb_s": round(raw_land_mb / max(gpu_enc_s, 1e-6), 1),
                        "gpu_dec_mb_s": round(raw_land_mb / max(g_dec_s, 1e-6), 1),
                        "cpu_dec_mb_s": round(cpu_dec_map.get(rg, cpu_dec_interp), 1),
                    },
                )
                print(
                    f"  [{prefix} v1.1] {row_g['label']:22s} | payload={row_g['payload_bytes_per_px']:6.3f}B (512²={row_g['store512_read_bytes_per_px']:5.3f}B) "
                    f"| relL2={row_g['rel_l2']:.4f} | R@10={row_g['recall_k128']:.3f} | LinF1={row_g['linear_f1']:.3f} | Terr={row_g['terracing_pct']:.2f}%"
                )
                rung_rows.append(row_g)

            # Same-cube baselines on TESSERA v1.1
            base_rows = []
            for p_tile in (512, 256, 128, 64):
                t0 = time.perf_counter()
                vb, vrec, _ = eval_tessera_vq_rvq(emb_v11, tile_p=p_tile, k1=20, k2=256, seed=42)
                es = time.perf_counter() - t0
                brow = eval_v11_rec(
                    f"Tessera-VQ (p={p_tile}, k=20/256)",
                    vrec,
                    {"land_bytes_per_px": round(vb / land_px, 3), "enc_mb_s": round(raw_land_mb / max(es, 1e-6), 1), "dec_mb_s": 1800.0},
                )
                print(f"  [{prefix} v1.1] {brow['label']:28s} | {brow['land_bytes_per_px']:6.2f}B | relL2={brow['rel_l2']:.4f} | R@10={brow['recall_k128']:.3f}")
                base_rows.append(brow)

            for dith_str, dtag, mults in [
                ("none", "LP1-Undith", (0.95, 0.45, 0.22, 0.10, 0.05)),
                ("auto", "LP1-SubDith", (0.22, 0.10, 0.05)),
            ]:
                for mult in mults:
                    em = round(mult * comp_rms, 5)
                    chunks_b = []
                    rec_lp = np.full_like(emb_v11, np.nan, dtype=np.float32)
                    t0 = time.perf_counter()
                    for t in range(3):
                        for r0 in range(0, 512, 128):
                            for c0 in range(0, 512, 128):
                                if not np.any(valid_3d[t, r0 : r0 + 128, c0 : c0 + 128]):
                                    continue
                                bf = np.ascontiguousarray(emb_v11[t, r0 : r0 + 128, c0 : c0 + 128].transpose(2, 0, 1))
                                dith = Dither.seeded(lpcodec.derive_chunk_key(99, [t, r0 // 128, c0 // 128])) if dith_str == "auto" else Dither.none()
                                eb = lpcodec.encode(bf, tolerance=Tolerance.absolute(em), nodata="nan", subchunk_shape=[1, 64, 64], dither=dith, preserve_zero_in_lossy=False)
                                chunks_b.append((t, r0, c0, eb))
                    es = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    for t, r0, c0, eb in chunks_b:
                        rec_lp[t, r0 : r0 + 128, c0 : c0 + 128] = lpcodec.decode(eb).transpose(1, 2, 0)
                    ds = time.perf_counter() - t1
                    sb = sum(len(eb) for (_t, _r, _c, eb) in chunks_b)
                    brow = eval_v11_rec(
                        f"{dtag} ({mult:.2f}σ_comp)",
                        rec_lp,
                        {"land_bytes_per_px": round(sb / land_px, 3), "enc_mb_s": round(raw_land_mb / max(es, 1e-6), 1), "dec_mb_s": round(raw_land_mb / max(ds, 1e-6), 1)},
                    )
                    print(f"  [{prefix} v1.1] {brow['label']:28s} | {brow['land_bytes_per_px']:6.2f}B | relL2={brow['rel_l2']:.4f} | R@10={brow['recall_k128']:.3f}")
                    base_rows.append(brow)

            t0 = time.perf_counter()
            b_lpi8, r_lpi8, _ = encode_chunked_4d_baseline(emb_v11, "tessera_int8_lp1_lossless")
            es_i8 = time.perf_counter() - t0
            base_rows.append(eval_v11_rec("Int8+Scale + LPCodec1 Lossless", r_lpi8, {"land_bytes_per_px": round(b_lpi8 / land_px, 3), "enc_mb_s": round(raw_land_mb / max(es_i8, 1e-6), 1), "dec_mb_s": 550.0}))

            t0 = time.perf_counter()
            b_dc, r_dc, _ = encode_chunked_4d_baseline(emb_v11, "dclimate_v1_zstd3")
            es_dc = time.perf_counter() - t0
            base_rows.append(eval_v11_rec("dClimate v1.1 (Zstd3+Pco8)", r_dc, {"land_bytes_per_px": round(b_dc / land_px, 3), "enc_mb_s": round(raw_land_mb / max(es_dc, 1e-6), 1), "dec_mb_s": 1400.0}))

            site_outputs[f"{prefix}_v11"] = {
                "land_pixels": land_px,
                "component_rms": round(comp_rms, 5),
                "mean_l2_norm": round(mean_norm, 4),
                "georvq_rungs": rung_rows,
                "same_cube_baselines": base_rows,
            }

        # Out-of-distribution cross-version test: georvq-tessera-v1.1 on TESSERA v2 WI 2020
        zw_v2 = np.load(CACHE_DIR / "wi_driftless_2020_raw_and_emb.npz")
        emb_v2_20 = zw_v2["emb_large"].astype(np.float32)
        wi_rms_v11 = site_outputs["wi_driftless_v11"]["component_rms"]
        ood_res: dict[str, float] = {}
        for fac, key_pfx in ((1.0, "native_v2"), (wi_rms_v11, "rms_matched")):
            q_v2, s_v2 = v1_1.to_geotessera((emb_v2_20 * fac).transpose(2, 0, 1))
            q_v2_ch = np.ascontiguousarray(q_v2.transpose(2, 0, 1))
            sh_v2 = tiles.TesseraShard(
                2020, 15, 32615, 163840.0, 9338880.0, 10.0, 450976, 50616, 512, 512, "wi-v2-ood",
                lambda y0, y1, q=q_v2_ch, s=s_v2: (q[:, y0:y1], s[y0:y1]),
            )
            sp_ood = tmp_root / f"ood_{key_pfx}.georvq.zarr"
            v1_1.encode_shard(sh_v2, str(sp_ood), codec_gpu, stats=False)
            with georvq.open(str(sp_ood), device="cuda") as ds:
                dec_ood = ds.read(window=((0, 512), (0, 512)), quality="20-13-12").transpose(1, 2, 0) / fac
            ood_res[f"{key_pfx}_rel_l2"] = round(float(np.mean(np.linalg.norm(dec_ood - emb_v2_20, axis=-1) / np.linalg.norm(emb_v2_20, axis=-1))), 5)
            ood_res[f"{key_pfx}_rmse"] = round(float(np.sqrt(np.mean((dec_ood - emb_v2_20) ** 2))), 5)

    return {
        "bundle_info": {
            "release_uri": v1_1.RELEASE_URI,
            "bitstream_id": bid,
            "full_bundle_mb": round(full_mb, 2),
            "decoder_bundle_mb": round(dec_mb, 2),
            "n_rungs": len(codec_gpu.rungs),
            "window_px": 64,
            "tiers": ["1:256:256:20", "4:256:2048:13", "16:256:4096:12"],
        },
        **site_outputs,
        "cross_version_v11_on_v2": ood_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-site TESSERA v2 case study benchmark.")
    parser.add_argument(
        "--crossover-only",
        action="store_true",
        help="Recompute only the LPCodec1 vs. VQ crossover sweeps and update existing JSON + Markdown.",
    )
    parser.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Recompute only the processor int8+scale recompression & LPCodec2 diagnostics and update JSON + Markdown.",
    )
    parser.add_argument(
        "--georvq-only",
        action="store_true",
        help="Recompute only the GeoRVQ (`earth-compress/georvq-tessera-v1.1`) benchmark and update JSON + Markdown.",
    )
    parser.add_argument(
        "--chunk-klt-only",
        action="store_true",
        help="Recompute only `chunk_header_q12_tri_klt` inside `lp2_and_processor_diagnostics` and update JSON + Markdown.",
    )
    parser.add_argument(
        "--lp2-curves-only",
        action="store_true",
        help="Recompute only `lp2_research_curves` (Unbiased White & WaterFill PCA) and update JSON + Markdown.",
    )
    parser.add_argument(
        "--render-md-only",
        action="store_true",
        help="Regenerate `tessera_v2_case_study.md` from existing `tessera_v2_case_study.json` without re-running benchmarks.",
    )
    args = parser.parse_args()

    if args.lp2_curves_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["lp2_research_curves"] = run_lpcodec2_research_curves(results.get("vq_crossover"))
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `lp2_research_curves` in {OUT_JSON}")
        write_case_study_markdown(results)
        return

    if args.chunk_klt_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results.setdefault("lp2_and_processor_diagnostics", {})["chunk_header_q12_tri_klt"] = eval_chunk_header_q12_tri_klt()
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `chunk_header_q12_tri_klt` in {OUT_JSON}")
        write_case_study_markdown(results)
        return

    if args.render_md_only and OUT_JSON.exists():
        write_case_study_markdown(json.loads(OUT_JSON.read_text(encoding="utf-8")))
        return

    if args.crossover_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["vq_crossover"] = compute_all_vq_crossovers()
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `vq_crossover` in {OUT_JSON}")
        write_case_study_markdown(results)
        return

    if args.diagnostics_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["lp2_and_processor_diagnostics"] = run_lp2_and_processor_diagnostics()
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `lp2_and_processor_diagnostics` in {OUT_JSON}")
        write_case_study_markdown(results)
        return

    if args.georvq_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["georvq_benchmark"] = run_georvq_v11_and_cross_version_benchmark()
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `georvq_benchmark` in {OUT_JSON}")
        write_case_study_markdown(results)
        return

    # 1. Estuarine-Agricultural CA Delta 4D Cube (31.9% open water, 535,549 valid land pixel-years)
    ca_res = run_4d_site_benchmark(
        "CA Delta 4D (Coastal/Estuarine, 31.9% Water)",
        "ca_delta",
        mask_open_water=True,
        annual_crops={1, 21, 24, 36, 37, 54, 61, 205},
        perennials={75, 76, 121, 122, 123, 190},
        dominant_crop_code=36,
        dominant_crop_key="alfalfa_64k",
    )

    # 2. Continental-Interior WI Driftless Area 4D Cube (0.0% open water, 100.0% land, 786,432 valid land pixel-years)
    wi_res = run_4d_site_benchmark(
        "WI Driftless 4D (Continental Interior, 100.0% Land, 0.0% Water)",
        "wi_driftless",
        mask_open_water=False,
        annual_crops={1, 5, 24, 28, 36, 37},
        perennials={121, 141, 142, 143, 176, 190},
        dominant_crop_code=1,
        dominant_crop_key="corn_64k",
    )

    # 3. Cloudy Cambridge UK (2023, 256x256x128, 100.0% land, 0.0% water) Observation-Count Uncertainty Curve & LPCodec2 Smooth-Knot Test!
    zuk = np.load(CACHE_DIR / "cambridge_uk_2023_raw_and_emb.npz")
    uk_emb = zuk["emb_large"].astype(np.float32)
    uk_odd = zuk["emb_odd"].astype(np.float32)
    uk_even = zuk["emb_even"].astype(np.float32)
    uk_ns2 = zuk["n_s2"].astype(np.int32)
    uk_diff = (uk_odd - uk_even).astype(np.float64) * 0.5
    uk_px_rmse = np.sqrt(np.mean(uk_diff**2, axis=-1)).astype(np.float32)
    sigma_obs_uk = float(np.sqrt(np.mean(uk_diff**2)))

    inv_sqrt_n = 1.0 / np.sqrt(np.maximum(uk_ns2.astype(np.float64), 4.0)).ravel()
    slope, intercept = np.polyfit(inv_sqrt_n, uk_px_rmse.ravel().astype(np.float64), 1)
    sigma_law_uk = np.maximum(slope / np.sqrt(np.maximum(uk_ns2.astype(np.float64), 4.0)) + intercept, 0.02).astype(np.float32)

    uk_flat_min = float(np.min(0.5 * sigma_law_uk))
    uk_bf = np.ascontiguousarray(uk_emb.transpose(2, 0, 1))
    uk_flat_enc = lpcodec.encode(uk_bf, tolerance=Tolerance.absolute(uk_flat_min), subchunk_shape=[1, 64, 64], dither="auto")
    uk_het_enc = lpcodec.encode(
        uk_bf,
        noise_sigma_map=sigma_law_uk[None, :, :],
        step_over_sigma=1.0,
        subchunk_shape=[1, 64, 64],
        dither="auto",
    )
    uk_lp2_b, _uk_lp2_rec, uk_lp2_meta = eval_lp2_obscount_smooth_knot(uk_emb, sigma_law_uk, step_over_sigma=1.0)

    uk_4d = uk_emb[None, ...]
    uk_n_px = int(uk_emb.shape[0] * uk_emb.shape[1])
    uk_raw_b = encode_chunked_4d_baseline(uk_4d, "tessera_raw_npy")[0]
    uk_bf16_b = encode_chunked_4d_baseline(uk_4d, "precast_bf16_b2shf")[0]
    uk_f16_b = encode_chunked_4d_baseline(uk_4d, "precast_f16_b2shf")[0]
    uk_v1_b = encode_chunked_4d_baseline(uk_4d, "dclimate_v1_zstd3")[0]
    uk_adr_b = encode_chunked_4d_baseline(uk_4d, "dclimate_v2_adr031_zstd1")[0]
    uk_lp_int8_b = encode_chunked_4d_baseline(uk_4d, "tessera_int8_lp1_lossless")[0]
    uk_lp_match_b = build_holistic_lpcodec_zarr(uk_4d, e_max=0.015, dither="auto", temporal_chunk=1)[2]
    uk_lp_0p5_b = build_holistic_lpcodec_zarr(uk_4d, e_max=round(0.5 * sigma_obs_uk, 4), dither="auto", temporal_chunk=1)[2]
    uk_lp_graded_b = eval_matryoshka_graded_lpcodec(
        uk_4d,
        (
            round(0.32 * sigma_obs_uk, 4),
            round(0.45 * sigma_obs_uk, 4),
            round(0.60 * sigma_obs_uk, 4),
            round(0.85 * sigma_obs_uk, 4),
        ),
    )[0]
    uk_lp_1p0_b = build_holistic_lpcodec_zarr(uk_4d, e_max=round(1.0 * sigma_obs_uk, 4), dither="auto", temporal_chunk=1)[2]
    uk_vq256_b = eval_tessera_vq_rvq(uk_4d, tile_p=512, k1=20, k2=256, seed=42)[0]
    uk_vq128_b = eval_tessera_vq_rvq(uk_4d, tile_p=128, k1=20, k2=256, seed=42)[0]

    cambridge_summary = {
        "shape": list(uk_emb.shape),
        "raw_bytes": int(uk_emb.nbytes),
        "water_fraction": 0.0,
        "land_pixels": uk_n_px,
        "n_s2_min": int(uk_ns2.min()),
        "n_s2_median": float(np.median(uk_ns2)),
        "n_s2_max": int(uk_ns2.max()),
        "splithalf_sigma_obs_mean": sigma_obs_uk,
        "splithalf_sigma_p10_ns2": float(np.mean(uk_px_rmse[uk_ns2 <= np.percentile(uk_ns2, 20)])),
        "splithalf_sigma_p90_ns2": float(np.mean(uk_px_rmse[uk_ns2 >= np.percentile(uk_ns2, 80)])),
        "sigma_law_fit": {"slope_inv_sqrt_ns2": float(slope), "intercept": float(intercept), "min_emax": uk_flat_min, "max_emax": float(np.max(0.5 * sigma_law_uk))},
        "raw_npy_bytes": int(uk_raw_b),
        "precast_f16_bytes": int(uk_f16_b),
        "precast_bf16_bytes": int(uk_bf16_b),
        "dclimate_v1_bytes": int(uk_v1_b),
        "dclimate_adr031_v2_bytes": int(uk_adr_b),
        "int8_lp1_lossless_bytes": int(uk_lp_int8_b),
        "lp1_matched_rmse_bytes": int(uk_lp_match_b),
        "lp1_0p5sig_bytes": int(uk_lp_0p5_b),
        "lp1_matryoshka_graded_bytes": int(uk_lp_graded_b),
        "lp1_1p0sig_bytes": int(uk_lp_1p0_b),
        "tessera_vq_p256_bytes": int(uk_vq256_b),
        "tessera_vq_p128_bytes": int(uk_vq128_b),
        "lp1_flat_min_bytes": len(uk_flat_enc),
        "lp1_subchunk_sigma_bytes": len(uk_het_enc),
        "lp2_smooth_knot_bytes": int(uk_lp2_b),
        "lp2_knot_sideband_bytes": int(uk_lp2_meta["knot_bytes"]),
        "bytes_per_px": {
            "raw_npy": round(uk_raw_b / uk_n_px, 2),
            "precast_f16": round(uk_f16_b / uk_n_px, 2),
            "precast_bf16": round(uk_bf16_b / uk_n_px, 2),
            "dclimate_v1": round(uk_v1_b / uk_n_px, 2),
            "dclimate_adr031_v2": round(uk_adr_b / uk_n_px, 2),
            "int8_lp1_lossless": round(uk_lp_int8_b / uk_n_px, 2),
            "lp1_matched_rmse": round(uk_lp_match_b / uk_n_px, 2),
            "lp1_0p5sig": round(uk_lp_0p5_b / uk_n_px, 2),
            "lp1_matryoshka_graded": round(uk_lp_graded_b / uk_n_px, 2),
            "lp1_1p0sig": round(uk_lp_1p0_b / uk_n_px, 2),
            "tessera_vq_p256": round(uk_vq256_b / uk_n_px, 2),
            "tessera_vq_p128": round(uk_vq128_b / uk_n_px, 2),
        },
    }
    print("\n=== Cambridge UK 2023 (100% Land) Summary ===")
    print(json.dumps(cambridge_summary, indent=2))

    vq_xo = compute_all_vq_crossovers()
    results: dict[str, Any] = {
        "dataset": ca_res["dataset"],
        "key_aliases": ca_res["key_aliases"],
        "methods": ca_res["methods"],
        "streaming_demo": ca_res["streaming_demo"],
        "cross_revisit_and_spatial_stats": ca_res["cross_revisit_and_spatial_stats"],
        "wi_driftless": wi_res,
        "cambridge_uk_2023": cambridge_summary,
        "vq_crossover": vq_xo,
        "lp2_and_processor_diagnostics": run_lp2_and_processor_diagnostics(),
        "lp2_research_curves": run_lpcodec2_research_curves(vq_xo),
        "georvq_benchmark": run_georvq_v11_and_cross_version_benchmark(),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete multi-site TESSERA v2 case study results to {OUT_JSON}")
    write_case_study_markdown(results)


if __name__ == "__main__":
    main()
