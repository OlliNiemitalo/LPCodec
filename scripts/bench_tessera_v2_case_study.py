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

import json
import math
import sys
import time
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
sys.path.insert(0, str(STUDENT_DIR))
sys.path.insert(0, str(ROOT / "scripts"))

from exp_heteroscedastic_seams_and_v2 import (  # type: ignore
    build_c0_multilinear_q4_step_map,
    exact_dual_entropy_bytes,
)
from quantize import dequantize, dequantize_nonlinear, fit_codebook, quantize, quantize_nonlinear  # type: ignore

CACHE_DIR = ROOT / "tmp" / "tessera_case_study"
OUT_JSON = ROOT / "docs" / "experiments" / "tessera_v2_case_study.json"
OUT_MD = ROOT / "docs" / "experiments" / "tessera_v2_case_study.md"

CDL_NAMES: dict[int, str] = {
    1: "Corn",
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


def prepare_benchmark_ground_truth(ref_4d: np.ndarray, cdl_3d: np.ndarray) -> dict[str, Any]:
    """Precompute spatially blocked train/test indices, non-local k-NN ground truth,
    contiguous USDA CDL field polygons, and multi-year transition labels."""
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

    # Task 4: Multi-year transitions (annual arable crop rotation vs stable perennial orchards/wetlands/developed)
    annual_crops = {1, 21, 24, 36, 37, 54, 61, 205}
    perennials = {75, 76, 121, 122, 123, 190}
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


def main() -> None:
    ca_years = [2019, 2020, 2021]
    ca_embs = []
    ca_cdls = []
    ca_ns2 = []
    for yr in ca_years:
        z = np.load(CACHE_DIR / f"ca_delta_{yr}_raw_and_emb.npz")
        cdl = z["cdl"]
        emb = z["emb_large"].astype(np.float32, copy=True)
        # Mask open water (CDL == 111) as canonical NaN across all 128 channels
        emb[cdl == 111] = np.nan
        ca_embs.append(emb)
        ca_cdls.append(cdl)
        ca_ns2.append(z["n_s2"])
        if yr == 2020:
            ca_odd = z["emb_odd"].astype(np.float32)
            ca_even = z["emb_even"].astype(np.float32)
            ca_med = z["emb_medium"].astype(np.float32)

    emb_4d = np.stack(ca_embs, axis=0)  # (3, 512, 512, 128) float32 = 384 MiB
    cdl_3d = np.stack(ca_cdls, axis=0)
    ns2_3d = np.stack(ca_ns2, axis=0)
    # Merge USDA CDL artificial imperviousness sub-bins (122,123,124 -> 121 Developed) for biophysical land-cover classes
    cdl_3d = np.where(np.isin(cdl_3d, [122, 123, 124]), np.uint8(121), cdl_3d)
    raw_cube_bytes = emb_4d.nbytes  # 402,653,184 B (384.0 MiB)
    land_mask_4d = np.isfinite(emb_4d[..., 0])
    land_pixels_total = int(land_mask_4d.sum())
    all_pixels_total = int(emb_4d.shape[0] * emb_4d.shape[1] * emb_4d.shape[2])

    # Measure empirical TESSERA v2 observation-sampling noise floor (split-half & Procrustes-aligned Medium-vs-Large)
    land_2020 = land_mask_4d[1]
    half_diff_ca = (ca_odd[land_2020] - ca_even[land_2020]).astype(np.float64) * 0.5
    sigma_obs_ca = float(np.sqrt(np.mean(half_diff_ca**2)))
    dcos_obs_ca = float(np.mean(1.0 - np.sum(ca_odd[land_2020] * ca_even[land_2020], axis=-1) / 128.0) * 0.5)
    # Orthogonal Procrustes alignment between Medium and Large 128-d latent bases
    m_v = ca_med[land_2020].astype(np.float64)
    l_v = emb_4d[1][land_2020].astype(np.float64)
    R_proc, _ = linalg.orthogonal_procrustes(m_v[:20000], l_v[:20000])
    m_aligned = m_v @ R_proc
    med_vs_lrg_rmse = float(np.sqrt(np.mean((m_aligned - l_v) ** 2)))
    med_vs_lrg_dcos = float(np.mean(1.0 - np.sum(m_aligned * l_v, axis=-1) / 128.0))

    print(f"CA Delta 4D: raw={raw_cube_bytes/1e6:.2f} MB ({raw_cube_bytes/1024**2:.1f} MiB), "
          f"valid land={land_pixels_total:,}/{all_pixels_total:,} px ({land_pixels_total/all_pixels_total*100:.1f}%)")
    print(f"Intrinsic noise floor (CA 2020): split-half sigma_obs={sigma_obs_ca:.4f} (d_cos={dcos_obs_ca:.5f}); "
          f"Procrustes Medium-vs-Large RMSE={med_vs_lrg_rmse:.4f} (d_cos={med_vs_lrg_dcos:.5f})")

    pre = prepare_benchmark_ground_truth(emb_4d, cdl_3d)
    print(f"Downstream tasks ready: {len(pre['keep_classes'])} CDL classes ({pre['keep_class_names']}), "
          f"parcel counts={({k: len(v) for k, v in pre['parcel_bins'].items()})}, "
          f"temporal eval px={len(pre['chg_labels']):,} (rotations={int(pre['chg_labels'].sum()):,})")

    results: dict[str, Any] = {
        "dataset": {
            "ca_delta_shape": list(emb_4d.shape),
            "ca_delta_raw_bytes": raw_cube_bytes,
            "ca_delta_land_pixels": land_pixels_total,
            "ca_delta_water_fraction": float(1.0 - land_pixels_total / all_pixels_total),
            "ca_sigma_obs_splithalf": sigma_obs_ca,
            "ca_dcos_obs_splithalf": dcos_obs_ca,
            "ca_medium_vs_large_rmse": med_vs_lrg_rmse,
            "ca_medium_vs_large_dcos": med_vs_lrg_dcos,
            "cdl_classes": pre["keep_class_names"],
            "parcel_counts": {k: len(v) for k, v in pre["parcel_bins"].items()},
            "temporal_eval_pixels": int(len(pre["chg_labels"])),
            "temporal_rotation_pixels": int(pre["chg_labels"].sum()),
        },
        "methods": {},
    }

    def record(name: str, total_b: int, cand_4d: np.ndarray, meta: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        metrics = evaluate_downstream_tasks(emb_4d, cand_4d, cdl_3d, pre)
        # Report BOTH logical archive ratio (402.65 MB / compressed_bytes, including unwritten water chunks)
        # AND per-valid-land-pixel bytes (compressed_bytes / land_pixels_total, vs 512 B/px raw float32)!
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
        results["methods"][name] = entry
        k16_f1 = metrics["prefixes"]["K16"]["cdl_knn5_macro_f1"]
        k128_f1 = metrics["prefixes"]["K128"]["cdl_knn5_macro_f1"]
        k128_lin = metrics["prefixes"]["K128"]["cdl_linear_macro_f1"]
        k16_r10 = metrics["prefixes"]["K16"]["recall_at_10"]
        k128_r10 = metrics["prefixes"]["K128"]["recall_at_10"]
        exc_big = metrics["parcel_pooling_excess_vs_iid"]["M_256_511"]
        print(
            f"{name:30s} | {total_b/1e6:6.2f} MB | grid={ratio_grid_f32:5.2f}x | land={b_per_land_px:6.1f} B/px ({ratio_land_f32:5.2f}x) "
            f"| RMSE={metrics['rmse']:.4f} | PclF1={metrics['parcel_knn3_macro_f1']:.3f} | Lin={k128_lin:.3f} | R@10(16/128)={k16_r10:.3f}/{k128_r10:.3f} "
            f"| PclBias={metrics['parcel_pooling_norm_bias']['M_256_511']:+.4f} | ChgAUC={metrics['temporal_change_roc_auc']:.4f}"
        )

    # 1. Exact float32 ground truth
    record("FP32-GroundTruth", raw_cube_bytes, emb_4d, {"arrays": 1, "k16_1yr_bytes": raw_cube_bytes // 24, "roi64_k32_bytes": 64 * 64 * 32 * 4})

    # 2. Current & Planned TESSERA dissemination formats + baselines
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

    # 3. Holistic LPCodec1 (v0.3.0) on native float32 Zarr v3
    e_half_sig = round(0.5 * sigma_obs_ca, 4)
    e_one_sig = round(1.0 * sigma_obs_ca, 4)
    e_1p5_sig = round(1.5 * sigma_obs_ca, 4)

    for lp_name, emax, dith, t_chk in [
        ("LP1-MatchedRMSE-SubDith(0.015)", 0.015, "auto", 1),
        ("LP1-MatchInt8-Undith(0.025)", 0.025, "none", 1),
        ("LP1-MatchInt8-SubDith(0.025)", 0.025, "auto", 1),
        (f"LP1-0.5sig-Undith({e_half_sig})", e_half_sig, "none", 1),
        (f"LP1-0.5sig-SubDith({e_half_sig})", e_half_sig, "auto", 1),
        (f"LP1-0.5sig-4DTemp({e_half_sig})", e_half_sig, "auto", 3),
        (f"LP1-1.0sig-Undith({e_one_sig})", e_one_sig, "none", 1),
        (f"LP1-1.0sig-SubDith({e_one_sig})", e_one_sig, "auto", 1),
        (f"LP1-1.5sig-Undith({e_1p5_sig})", e_1p5_sig, "none", 1),
        (f"LP1-1.5sig-SubDith({e_1p5_sig})", e_1p5_sig, "auto", 1),
    ]:
        z_arr, z_store, sb, rec, meta = build_holistic_lpcodec_zarr(emb_4d, e_max=emax, dither=dith, temporal_chunk=t_chk)
        record(lp_name, sb, rec, meta)
        if lp_name == f"LP1-0.5sig-SubDith({e_half_sig})":
            # Reader-side out_dtype views on the EXACT SAME stored Zarr v3 archive (0 extra storage bytes!)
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
                arr_narrow = vw[:]  # (T, 128, H, W) in BF16 or F16 (2 B/elem in RAM!)
                rec_narrow = np.ascontiguousarray(arr_narrow.astype(np.float32).transpose(0, 2, 3, 1))
                record(
                    f"LP1-0.5sig->{label_sfx}",
                    sb,
                    rec_narrow,
                    {**meta, "reader_out_dtype": odt, "reader_rounding": rnd, "decoded_ram_mib": float(arr_narrow.nbytes / 1024**2)},
                )

            # Verify zero-materialization L1 sub-chunk streaming search via `iter_zarr_subchunks`!
            t_stream0 = time.perf_counter()
            streamed_tiles = 0
            peak_tile_bytes = 0
            for tile in iter_zarr_subchunks(z_arr, selection=(slice(1, 2), slice(0, 16), slice(None), slice(None)), out_dtype="bfloat16"):
                streamed_tiles += 1
                peak_tile_bytes = max(peak_tile_bytes, tile.data.nbytes)
            results["streaming_demo"] = {
                "selection": "year=2020, K=16, full 512x512 (unwritten water chunk auto-skipped)",
                "streamed_tiles": streamed_tiles,
                "peak_tile_buffer_bytes": peak_tile_bytes,
                "elapsed_s": float(time.perf_counter() - t_stream0),
            }
            print(f"  [iter_zarr_subchunks K=16 BF16] streamed {streamed_tiles} non-empty tiles, peak tile buffer={peak_tile_bytes} B in {results['streaming_demo']['elapsed_s']:.3f}s")

    # 4. Matryoshka Prefix-Graded Tolerance (works in frozen LPCodec1 today & motivates native channel-table in LPCodec2!)
    graded_tiers = (round(0.32 * sigma_obs_ca, 4), round(0.45 * sigma_obs_ca, 4), round(0.60 * sigma_obs_ca, 4), round(0.85 * sigma_obs_ca, 4))
    gb, grec, gmeta = eval_matryoshka_graded_lpcodec(emb_4d, graded_tiers)
    record("LP1/LP2-Matryoshka-Graded", gb, grec, {**gmeta, "tier_emax": list(graded_tiers)})

    # 5. LPCodec2 Block-16 Orthogonal Walsh-Hadamard Transform + Subtractive Dither
    for w_label, w_emax in [
        (f"LP2-WHT16-0.5sig({e_half_sig})", e_half_sig),
        (f"LP2-WHT16-1.5sig({e_1p5_sig})", e_1p5_sig),
    ]:
        wb, wrec, wmeta = eval_lp2_wht16(emb_4d, e_max=w_emax)
        record(w_label, wb, wrec, wmeta)

    # 6. Cloudy Cambridge UK (2023, 256x256x128) Observation-Count Uncertainty Curve & LPCodec2 Smooth-Knot Test!
    zuk = np.load(CACHE_DIR / "cambridge_uk_2023_raw_and_emb.npz")
    uk_emb = zuk["emb_large"].astype(np.float32)
    uk_odd = zuk["emb_odd"].astype(np.float32)
    uk_even = zuk["emb_even"].astype(np.float32)
    uk_ns2 = zuk["n_s2"].astype(np.int32)
    uk_diff = (uk_odd - uk_even).astype(np.float64) * 0.5
    uk_px_rmse = np.sqrt(np.mean(uk_diff**2, axis=-1)).astype(np.float32)

    # Fit smooth empirical observation-noise law sigma_hat(n_s2) = a / sqrt(max(n_s2, 4)) + b
    inv_sqrt_n = 1.0 / np.sqrt(np.maximum(uk_ns2.astype(np.float64), 4.0)).ravel()
    slope, intercept = np.polyfit(inv_sqrt_n, uk_px_rmse.ravel().astype(np.float64), 1)
    sigma_law_uk = np.maximum(slope / np.sqrt(np.maximum(uk_ns2.astype(np.float64), 4.0)) + intercept, 0.02).astype(np.float32)

    # Also measure across CA Delta + UK combined n_s2 quantiles
    uk_flat_min = float(np.min(0.5 * sigma_law_uk))
    uk_bf = np.ascontiguousarray(uk_emb.transpose(2, 0, 1))
    uk_flat_enc = lpcodec.encode(uk_bf, tolerance=Tolerance.absolute(uk_flat_min), subchunk_shape=[1, 64, 64], dither="auto")
    uk_het_enc = lpcodec.encode(
        uk_bf,
        noise_sigma_map=np.broadcast_to(sigma_law_uk[None, :, :], uk_bf.shape),
        step_over_sigma=1.0,
        subchunk_shape=[1, 64, 64],
        dither="auto",
    )
    uk_lp2_b, uk_lp2_rec, uk_lp2_meta = eval_lp2_obscount_smooth_knot(uk_emb, sigma_law_uk, step_over_sigma=1.0)
    uk_dclim_code, uk_dclim_scl = quantize(uk_emb)
    uk_dclim_b = zstd_bytes(uk_dclim_code, level=3) + safe_pco_bytes(uk_dclim_scl, level=8)

    results["cambridge_uk_2023"] = {
        "shape": list(uk_emb.shape),
        "raw_bytes": int(uk_emb.nbytes),
        "n_s2_min": int(uk_ns2.min()),
        "n_s2_median": float(np.median(uk_ns2)),
        "n_s2_max": int(uk_ns2.max()),
        "splithalf_sigma_obs_mean": float(np.sqrt(np.mean(uk_diff**2))),
        "splithalf_sigma_p10_ns2": float(np.mean(uk_px_rmse[uk_ns2 <= np.percentile(uk_ns2, 20)])),
        "splithalf_sigma_p90_ns2": float(np.mean(uk_px_rmse[uk_ns2 >= np.percentile(uk_ns2, 80)])),
        "sigma_law_fit": {"slope_inv_sqrt_ns2": float(slope), "intercept": float(intercept), "min_emax": uk_flat_min, "max_emax": float(np.max(0.5 * sigma_law_uk))},
        "dclimate_v1_bytes": int(uk_dclim_b),
        "lp1_flat_min_bytes": len(uk_flat_enc),
        "lp1_subchunk_sigma_bytes": len(uk_het_enc),
        "lp2_smooth_knot_bytes": int(uk_lp2_b),
        "lp2_knot_sideband_bytes": int(uk_lp2_meta["knot_bytes"]),
    }
    print("\n=== Cambridge UK 2023 Observation-Uncertainty Heteroscedastic Summary ===")
    print(json.dumps(results["cambridge_uk_2023"], indent=2))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete TESSERA v2 case study results to {OUT_JSON}")


if __name__ == "__main__":
    main()
