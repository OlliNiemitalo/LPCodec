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
import subprocess
import sys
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


_ensure_tessera_vq_repos()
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
        "## 1. Motivation & Multi-Site Experimental Setup (100%-Land Inland + Coastal + Cloudy Maritime)",
        "",
        "Global 10 m geospatial foundation-model embeddings — specifically **TESSERA** (`ucam-eo/tessera`, `geotessera`, and dClimate's global Icechunk/Zarr stores on AWS Open Data `s3://tessera-embeddings/`) — split each logical `(time, y, x, 128)` `float32` embedding cube into **two coupled arrays**:",
        "1. `embeddings`: symmetric per-pixel quantized `int8` codes (`round(emb / scale)`, clipped to `[-127, +127]`); and",
        "2. `scales`: companion `float32` per-pixel scale factors (`max_b |emb_b| / 127.0`), with open-water / unembedded pixels encoded via `0` `int8` codes + `NaN` `scales` (in both the published `v1.1` store and the `ADR-031` `v2` store layout of `16`-band shards / `4`-band `Zstd-1` chunks + `PCodec` `scales` currently backfilling `s3://tessera-embeddings/v2/dclimate.icechunk`).",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-site TESSERA v2 case study benchmark.")
    parser.add_argument(
        "--crossover-only",
        action="store_true",
        help="Recompute only the LPCodec1 vs. VQ crossover sweeps and update existing JSON + Markdown.",
    )
    args = parser.parse_args()

    if args.crossover_only and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        results["vq_crossover"] = compute_all_vq_crossovers()
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated `vq_crossover` in {OUT_JSON}")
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

    results: dict[str, Any] = {
        "dataset": ca_res["dataset"],
        "key_aliases": ca_res["key_aliases"],
        "methods": ca_res["methods"],
        "streaming_demo": ca_res["streaming_demo"],
        "cross_revisit_and_spatial_stats": ca_res["cross_revisit_and_spatial_stats"],
        "wi_driftless": wi_res,
        "cambridge_uk_2023": cambridge_summary,
        "vq_crossover": compute_all_vq_crossovers(),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete multi-site TESSERA v2 case study results to {OUT_JSON}")
    write_case_study_markdown(results)


if __name__ == "__main__":
    main()
