#!/usr/bin/env python3
"""Download a diverse, anonymous 1D-5D scientific ND sample dataset suite into ./tmp/sample_data.

All datasets come from anonymous public archives (no Earthdata, Copernicus, or API
credentials required) and are extracted into standardized little-endian C-contiguous
NumPy `.npy` files alongside `manifest.json` (describing shapes, axes, dtypes, nodata
semantics, and provenance) and verified against committed repo checksums in
`scripts/sample_checksums.json`.

Every product that is naturally a time series is fetched with a `time` (or `year`) axis
so benchmarks can compare compressing across time vs. compressing independent snapshots.

Downloads are incremental and interruption-safe: `manifest.json` is atomically updated
after each completed group, and each group records a deterministic `recipe_hash` so
amendments or newly added groups are automatically fetched on re-run without repeating
unchanged work.

Dependencies: Python 3.9+ stdlib, numpy, netCDF4.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import netCDF4
import numpy as np

USER_AGENT = "lpcomp-sample-downloader/1.1 (+https://github.com/OlliNiemitalo/lpcomp)"
DEFAULT_CHECKSUMS_PATH = Path(__file__).resolve().parent / "sample_checksums.json"


@dataclass
class DatasetSpec:
    """Metadata and builder for one logical download group (yielding 1+ .npy arrays)."""

    group: str
    domain: str
    description: str
    source_name: str
    license_or_origin: str
    approx_download_mb: float
    recipe_inputs: Dict[str, Any]
    outputs: List[Dict[str, Any]]
    builder: Callable[["DownloadContext", bool], List[Dict[str, Any]]]

    def recipe_hash(self, full: bool) -> str:
        payload = {
            "group": self.group,
            "full": bool(full),
            "outputs": [o["name"] for o in self.outputs],
            "recipe": self.recipe_inputs,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class DownloadContext:
    out_dir: Path
    raw_dir: Path
    keep_raw: bool
    force: bool
    timeout: float
    full: bool
    created_files: List[Path] = field(default_factory=list)


# ---------------------------------------------------------------------------
# HTTP / binary format helpers (zero extra dependencies beyond stdlib + numpy)
# ---------------------------------------------------------------------------

def http_request(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    data: Optional[bytes] = None,
    timeout: float = 60.0,
    retries: int = 3,
) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                backoff = min(2.0 ** attempt, 10.0)
                print(
                    f"    retry {attempt}/{retries - 1} after error ({exc}); waiting {backoff:.0f}s...",
                    file=sys.stderr,
                )
                time.sleep(backoff)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def download_to_file(
    url: str,
    dest: Path,
    *,
    timeout: float = 90.0,
    retries: int = 3,
) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req_headers = {"User-Agent": USER_AGENT}
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 256)
            tmp_path.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt < retries:
                backoff = min(2.0 ** attempt, 10.0)
                print(
                    f"    retry {attempt}/{retries - 1} downloading {dest.name} ({exc}); waiting {backoff:.0f}s...",
                    file=sys.stderr,
                )
                time.sleep(backoff)
    raise RuntimeError(f"Failed to download {url}: {last_err}") from last_err


def _parse_classic_tiff_ifd(
    url_or_bytes: Any, *, timeout: float = 45.0
) -> Tuple[str, Dict[int, Tuple[int, int, int]], bytes, Callable[[int], Tuple[int, ...]]]:
    """Parse first IFD of a classic TIFF from either an HTTP URL (Range) or local bytes."""
    is_url = isinstance(url_or_bytes, str)
    if is_url:
        hdr = http_request(url_or_bytes, headers={"Range": "bytes=0-65535"}, timeout=timeout)
    else:
        hdr = url_or_bytes
    if len(hdr) < 8 or hdr[:2] not in (b"II", b"MM"):
        raise RuntimeError(f"Not a classic TIFF header (got {hdr[:16]!r})")
    endian = "<" if hdr[:2] == b"II" else ">"
    magic, ifd_off = struct.unpack_from(endian + "HI", hdr, 2)
    if magic != 42:
        raise RuntimeError(f"Unsupported TIFF magic {magic} (BigTIFF not supported here)")
    if is_url and ifd_off + 2 > len(hdr):
        hdr = http_request(url_or_bytes, headers={"Range": f"bytes=0-{ifd_off + 65535}"}, timeout=timeout)
    (n_entries,) = struct.unpack_from(endian + "H", hdr, ifd_off)
    tags: Dict[int, Tuple[int, int, int]] = {}
    for i in range(n_entries):
        tag, typ, cnt, val = struct.unpack_from(endian + "HHII", hdr, ifd_off + 2 + i * 12)
        tags[tag] = (typ, cnt, val)

    def read_int_array(tag_id: int) -> Tuple[int, ...]:
        typ, cnt, val = tags[tag_id]
        if cnt == 1:
            return (val,)
        elem_size = 4 if typ == 4 else 2
        fmt_ch = "I" if typ == 4 else "H"
        end_byte = val + cnt * elem_size
        buf = hdr
        if is_url and end_byte > len(hdr):
            buf = http_request(url_or_bytes, headers={"Range": f"bytes=0-{end_byte - 1}"}, timeout=timeout)
        return struct.unpack_from(f"{endian}{cnt}{fmt_ch}", buf, val)

    return endian, tags, hdr, read_int_array


def _decode_tiff_tile_bytes(
    raw: bytes, *, endian: str, sample_fmt: int, bits: int, predictor: int, tile_h: int, tile_w: int
) -> np.ndarray:
    dtype_map = {
        (1, 8): np.dtype(endian + "u1"),
        (2, 8): np.dtype(endian + "i1"),
        (1, 16): np.dtype(endian + "u2"),
        (2, 16): np.dtype(endian + "i2"),
        (1, 32): np.dtype(endian + "u4"),
        (2, 32): np.dtype(endian + "i4"),
        (3, 32): np.dtype(endian + "f4"),
    }
    dt = dtype_map[(sample_fmt, bits)]
    if predictor == 3:
        # TIFF floating-point horizontal differencing: bytes are split into MSB..LSB byte planes per row.
        nbytes_elem = bits // 8
        b = np.frombuffer(raw, dtype=np.uint8).reshape(tile_h, nbytes_elem * tile_w).copy()
        np.cumsum(b, axis=1, dtype=np.uint8, out=b)
        b = b.reshape(tile_h, nbytes_elem, tile_w).transpose(0, 2, 1)
        if endian == "<":
            b = b[:, :, ::-1]
        tile = np.ascontiguousarray(b).view(dt).reshape(tile_h, tile_w).copy()
        return tile
    tile = np.frombuffer(raw, dtype=dt).reshape(tile_h, tile_w).copy()
    if predictor == 2:
        tile = np.cumsum(tile, axis=1, dtype=dt)
    elif predictor != 1:
        raise RuntimeError(f"Unsupported TIFF predictor {predictor}")
    return np.ascontiguousarray(tile)


def read_cog_tile(url: str, tile_index: int, *, timeout: float = 45.0) -> Tuple[np.ndarray, Dict[int, Any]]:
    """Fetch and decode a single DEFLATE-compressed tile from a Cloud-Optimized GeoTIFF via HTTP Range."""
    endian, tags, _hdr, read_int_array = _parse_classic_tiff_ifd(url, timeout=timeout)
    bits = tags[258][2]
    compression = tags[259][2]
    predictor = tags.get(317, (3, 1, 1))[2]
    tile_w = tags[322][2]
    tile_h = tags[323][2]
    sample_fmt = tags.get(339, (3, 1, 1))[2]  # 1=uint, 2=int, 3=float
    if compression != 8:
        raise RuntimeError(f"Unsupported TIFF compression {compression} (expected 8/DEFLATE)")

    offsets = read_int_array(324)
    byte_counts = read_int_array(325)
    off = offsets[tile_index]
    cnt = byte_counts[tile_index]
    tile_bytes = http_request(url, headers={"Range": f"bytes={off}-{off + cnt - 1}"}, timeout=timeout)
    raw = zlib.decompress(tile_bytes)
    tile = _decode_tiff_tile_bytes(
        raw, endian=endian, sample_fmt=sample_fmt, bits=bits, predictor=predictor, tile_h=tile_h, tile_w=tile_w
    )
    return tile, tags


def read_cog_window(
    url: str, row0: int, col0: int, height: int, width: int, *, timeout: float = 45.0
) -> np.ndarray:
    """Fetch an arbitrary pixel window [row0:row0+height, col0:col0+width] from a tiled DEFLATE COG."""
    endian, tags, _hdr, read_int_array = _parse_classic_tiff_ifd(url, timeout=timeout)
    img_w = tags[256][2]
    img_h = tags[257][2]
    bits = tags[258][2]
    compression = tags[259][2]
    predictor = tags.get(317, (3, 1, 1))[2]
    tile_w = tags[322][2]
    tile_h = tags[323][2]
    sample_fmt = tags.get(339, (3, 1, 1))[2]
    if compression != 8:
        raise RuntimeError(f"Unsupported TIFF compression {compression} (expected 8/DEFLATE)")
    if row0 < 0 or col0 < 0 or row0 + height > img_h or col0 + width > img_w:
        raise RuntimeError(f"Window ({row0}:{row0+height}, {col0}:{col0+width}) out of bounds ({img_h}, {img_w})")

    offsets = read_int_array(324)
    byte_counts = read_int_array(325)
    tiles_across = (img_w + tile_w - 1) // tile_w
    ty0, ty1 = row0 // tile_h, (row0 + height - 1) // tile_h
    tx0, tx1 = col0 // tile_w, (col0 + width - 1) // tile_w

    out: Optional[np.ndarray] = None
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            ti = ty * tiles_across + tx
            off, cnt = offsets[ti], byte_counts[ti]
            tb = http_request(url, headers={"Range": f"bytes={off}-{off + cnt - 1}"}, timeout=timeout)
            tile = _decode_tiff_tile_bytes(
                zlib.decompress(tb),
                endian=endian,
                sample_fmt=sample_fmt,
                bits=bits,
                predictor=predictor,
                tile_h=tile_h,
                tile_w=tile_w,
            )
            if out is None:
                out = np.empty((height, width), dtype=tile.dtype)
            r_start = max(row0, ty * tile_h)
            r_end = min(row0 + height, (ty + 1) * tile_h)
            c_start = max(col0, tx * tile_w)
            c_end = min(col0 + width, (tx + 1) * tile_w)
            out[r_start - row0 : r_end - row0, c_start - col0 : c_end - col0] = tile[
                r_start - ty * tile_h : r_end - ty * tile_h, c_start - tx * tile_w : c_end - tx * tile_w
            ]
    assert out is not None
    return np.ascontiguousarray(out)


def read_multipage_strip_tiff(path: Path) -> np.ndarray:
    """Pure-Python multi-page classic strip TIFF reader (uncompressed or DEFLATE)."""
    data = path.read_bytes()
    endian = "<" if data[:2] == b"II" else ">"
    magic, ifd_off = struct.unpack_from(endian + "HI", data, 2)
    if magic != 42:
        raise RuntimeError(f"Unsupported TIFF magic {magic} in {path}")
    frames: List[np.ndarray] = []
    while ifd_off != 0:
        (n_ent,) = struct.unpack_from(endian + "H", data, ifd_off)
        tags: Dict[int, Tuple[int, int, int]] = {}
        for i in range(n_ent):
            tag, typ, cnt, val = struct.unpack_from(endian + "HHII", data, ifd_off + 2 + i * 12)
            tags[tag] = (typ, cnt, val)
        (ifd_off,) = struct.unpack_from(endian + "I", data, ifd_off + 2 + n_ent * 12)

        w, h = tags[256][2], tags[257][2]
        bits = tags[258][2]
        comp = tags.get(259, (3, 1, 1))[2]
        pred = tags.get(317, (3, 1, 1))[2]
        sfmt = tags.get(339, (3, 1, 1))[2]

        def arr_tag(tid: int) -> Tuple[int, ...]:
            typ, cnt, val = tags[tid]
            if cnt == 1:
                return (val,)
            fmt = "I" if typ == 4 else "H"
            return struct.unpack_from(f"{endian}{cnt}{fmt}", data, val)

        s_offs = arr_tag(273)
        s_cnts = arr_tag(279)
        chunks = []
        for o, c in zip(s_offs, s_cnts):
            chunk = data[o : o + c]
            if comp == 8:
                chunk = zlib.decompress(chunk)
            elif comp != 1:
                raise RuntimeError(f"Unsupported TIFF compression {comp} in {path}")
            chunks.append(chunk)
        frame = _decode_tiff_tile_bytes(
            b"".join(chunks), endian=endian, sample_fmt=sfmt, bits=bits, predictor=pred, tile_h=h, tile_w=w
        )
        frames.append(frame)
    return np.stack(frames, axis=0)


def read_nifti_gz(path: Path) -> np.ndarray:
    """Pure-Python NIfTI-1 (.nii.gz) reader returning a C-contiguous array ordered (..., z, y, x)."""
    raw = gzip.decompress(path.read_bytes())
    (sizeof_hdr,) = struct.unpack_from("<i", raw, 0)
    endian = "<" if sizeof_hdr == 348 else ">"
    dims = struct.unpack_from(endian + "8h", raw, 40)
    datatype, _bitpix = struct.unpack_from(endian + "2h", raw, 70)
    (vox_offset,) = struct.unpack_from(endian + "f", raw, 108)
    ndim = dims[0]
    shape = tuple(int(d) for d in dims[1 : 1 + ndim])
    dt_map = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 256: "i1", 512: "u2", 768: "u4"}
    if datatype not in dt_map:
        raise RuntimeError(f"Unsupported NIfTI datatype code {datatype} in {path}")
    dt = np.dtype(endian + dt_map[datatype])
    arr = np.frombuffer(raw, dtype=dt, offset=int(vox_offset), count=int(np.prod(shape))).reshape(shape, order="F")
    return np.ascontiguousarray(arr.T)


def read_npy_row_slab(url: str, row_start: int, num_rows: int, *, timeout: float = 60.0) -> np.ndarray:
    """Fetch rows [row_start:row_start+num_rows] of a remote uncompressed C-order .npy via HTTP Range."""
    hdr = http_request(url, headers={"Range": "bytes=0-255"}, timeout=timeout)
    if hdr[:6] != b"\x93NUMPY":
        raise RuntimeError(f"Not a .npy file at {url}")
    major = hdr[6]
    if major == 1:
        (hlen,) = struct.unpack_from("<H", hdr, 8)
        data_off = 10 + hlen
        meta = ast.literal_eval(hdr[10:data_off].decode("latin1").strip())
    elif major == 2:
        (hlen,) = struct.unpack_from("<I", hdr, 8)
        data_off = 12 + hlen
        meta = ast.literal_eval(hdr[12:data_off].decode("latin1").strip())
    else:
        raise RuntimeError(f"Unsupported .npy version {major} at {url}")
    if meta["fortran_order"]:
        raise RuntimeError(f"Fortran-order .npy not supported for row slicing: {url}")
    dt = np.dtype(meta["descr"])
    shape = tuple(int(s) for s in meta["shape"])
    row_elems = int(np.prod(shape[1:]))
    row_bytes = row_elems * dt.itemsize
    b0 = data_off + row_start * row_bytes
    b1 = b0 + num_rows * row_bytes - 1
    payload = http_request(url, headers={"Range": f"bytes={b0}-{b1}"}, timeout=timeout)
    return np.ascontiguousarray(np.frombuffer(payload, dtype=dt).reshape((num_rows,) + shape[1:]))


def bitround_float32(arr: np.ndarray, keepbits: int) -> np.ndarray:
    """Deterministic IEEE-754 half-to-even BitRound on float32 mantissas, preserving NaN/Inf/zeros."""
    if not (0 <= keepbits <= 23):
        raise ValueError(f"keepbits must be in [0, 23], got {keepbits}")
    shift = 23 - keepbits
    if shift == 0:
        return arr.astype(np.float32, copy=True)
    out = np.ascontiguousarray(arr, dtype=np.float32).copy()
    bits = out.view(np.uint32)
    finite_nz = np.isfinite(out) & ((bits & np.uint32(0x7FFFFFFF)) != 0)
    u = bits[finite_nz]
    # Half-to-even rounding: add half-ULP - 1 + LSB of kept bit, then clear bottom `shift` bits.
    half_minus_1 = np.uint32((1 << (shift - 1)) - 1)
    lsb = (u >> np.uint32(shift)) & np.uint32(1)
    rounded = (u + half_minus_1 + lsb) & np.uint32(~((1 << shift) - 1) & 0xFFFFFFFF)
    bits[finite_nz] = rounded
    return out


def lz4_decompress_block(src: bytes) -> bytes:
    """Pure-Python LZ4 raw block decoder (for WeatherBench2 Blosc/LZ4 Zarr chunks)."""
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit_len = token >> 4
        if lit_len == 15:
            while True:
                b = src[i]
                i += 1
                lit_len += b
                if b != 255:
                    break
        out.extend(src[i : i + lit_len])
        i += lit_len
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        match_len = (token & 0x0F) + 4
        if match_len == 19:
            while True:
                b = src[i]
                i += 1
                match_len += b
                if b != 255:
                    break
        start = len(out) - offset
        if offset >= match_len:
            out.extend(out[start : start + match_len])
        else:
            for j in range(match_len):
                out.append(out[start + j])
    return bytes(out)


def blosc_lz4_decompress(buf: bytes) -> bytes:
    """Pure-Python Blosc1 + LZ4 (+ byte-shuffle) decoder."""
    _version, _versionlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack_from("<BBBBIII", buf, 0)
    if flags & 0x02:  # BLOSC_MEMCPYED
        return buf[16 : 16 + nbytes]
    shuffled = bool(flags & 0x01)
    nblocks = (nbytes + blocksize - 1) // blocksize
    offsets = struct.unpack_from(f"<{nblocks}i", buf, 16)
    out = bytearray(nbytes)
    for b in range(nblocks):
        bsize = min(blocksize, nbytes - b * blocksize)
        pos = offsets[b]
        end = offsets[b + 1] if b + 1 < nblocks else cbytes
        (csize0,) = struct.unpack_from("<i", buf, pos)
        if pos + 4 + csize0 == end:
            blk = buf[pos + 4 : pos + 4 + csize0] if csize0 == bsize else lz4_decompress_block(buf[pos + 4 : pos + 4 + csize0])
        else:
            parts = []
            p = pos
            ssize = bsize // typesize
            for _ in range(typesize):
                (cs,) = struct.unpack_from("<i", buf, p)
                p += 4
                parts.append(buf[p : p + cs] if cs == ssize else lz4_decompress_block(buf[p : p + cs]))
                p += cs
            blk = b"".join(parts)
        if len(blk) != bsize:
            raise RuntimeError(f"Blosc block {b} size mismatch: {len(blk)} != {bsize}")
        if shuffled and typesize > 1:
            blk = np.frombuffer(blk, dtype=np.uint8).reshape(typesize, bsize // typesize).T.tobytes()
        out[b * blocksize : b * blocksize + bsize] = blk
    return bytes(out)


def array_data_sha256(arr: np.ndarray) -> str:
    """Source-agnostic SHA-256 of an array's little-endian C-contiguous raw bytes."""
    le_dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    le_arr = np.ascontiguousarray(arr, dtype=le_dt)
    return hashlib.sha256(memoryview(le_arr).cast("B")).hexdigest()


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            sha.update(chunk)
    return sha.hexdigest()


def save_sample_array(
    ctx: DownloadContext,
    *,
    name: str,
    arr: np.ndarray,
    axes: List[str],
    nodata: Any,
    source_name: str,
    source_url: str,
    license_or_origin: str,
    description: str,
    regime_tags: List[str],
) -> Dict[str, Any]:
    # Normalize multi-byte dtypes to little-endian C-contiguous for deterministic cross-platform checksums.
    le_dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    arr = np.ascontiguousarray(arr, dtype=le_dt)
    out_path = ctx.out_dir / f"{name}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npy")
    np.save(tmp_path, arr, allow_pickle=False)
    tmp_path.replace(out_path)
    ctx.created_files.append(out_path)

    return compute_array_metadata(
        out_path=out_path,
        arr=arr,
        name=name,
        axes=axes,
        nodata=nodata,
        source_name=source_name,
        source_url=source_url,
        license_or_origin=license_or_origin,
        description=description,
        regime_tags=regime_tags,
    )


def compute_array_metadata(
    *,
    out_path: Path,
    arr: np.ndarray,
    name: str,
    axes: List[str],
    nodata: Any,
    source_name: str,
    source_url: str,
    license_or_origin: str,
    description: str,
    regime_tags: List[str],
) -> Dict[str, Any]:
    if nodata == "NaN":
        mask = np.isnan(arr)
    elif nodata is not None:
        mask = arr == nodata
    else:
        mask = np.zeros(arr.shape, dtype=bool)
    nodata_fraction = float(mask.mean()) if arr.size else 0.0
    valid = arr[~mask]
    if np.issubdtype(arr.dtype, np.floating):
        valid = valid[np.isfinite(valid)]
    vmin = float(valid.min()) if valid.size else None
    vmax = float(valid.max()) if valid.size else None

    npy_hash = file_sha256(out_path)
    data_hash = array_data_sha256(arr)

    return {
        "name": name,
        "file": out_path.name,
        "ndim": int(arr.ndim),
        "shape": [int(s) for s in arr.shape],
        "axes": axes,
        "dtype": str(arr.dtype),
        "nodata": nodata,
        "nodata_fraction": round(nodata_fraction, 6),
        "valid_min": vmin,
        "valid_max": vmax,
        "nbytes": int(arr.nbytes),
        "source_name": source_name,
        "source_url": source_url,
        "license_or_origin": license_or_origin,
        "description": description,
        "regime_tags": regime_tags,
        "data_sha256": data_hash,
        "npy_sha256": npy_hash,
        "sha256": npy_hash,
    }


def maybe_cleanup_raw(ctx: DownloadContext, paths: List[Path]) -> None:
    if not ctx.keep_raw:
        for p in paths:
            if p.exists():
                p.unlink()


# ---------------------------------------------------------------------------
# Dataset builders (10 diverse anonymous groups -> 15 ND arrays across 1D-5D)
# ---------------------------------------------------------------------------

JASON3_SGDR_URL = (
    "https://www.ncei.noaa.gov/data/oceans/jason3/gdr_f/s_gdr/cycle300/"
    "JA3_GPS_2PfP300_159_20220425_103806_20220425_113418.nc"
)


def build_jason3(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_nc = ctx.raw_dir / "JA3_GPS_2PfP300_159_20220425_103806_20220425_113418.nc"
    download_to_file(JASON3_SGDR_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
    entries = []
    try:
        ds = netCDF4.Dataset(raw_nc)
        ds.set_auto_maskandscale(False)
        g20 = ds.groups["data_20"]
        ku = g20.groups["ku"]

        alt = np.asarray(g20.variables["altitude"][:], dtype=np.int32)
        rng = np.asarray(ku.variables["range_ocean_mle3"][:], dtype=np.int32)
        wvf_all = np.asarray(ku.variables["power_waveform"][:], dtype=np.int32)
        wvf = wvf_all if full else wvf_all[:4096, :]
        ds.close()

        entries.append(
            save_sample_array(
                ctx,
                name="jason3_altitude_1d",
                arr=alt,
                axes=["along_track"],
                nodata=2147483647,
                source_name="NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159)",
                source_url=JASON3_SGDR_URL,
                license_or_origin="NOAA / CNES / NASA / EUMETSAT Public Domain",
                description="1D 20 Hz along-track orbital altitude (scaled int32, strong 2nd-order curvature).",
                regime_tags=["1d", "int32", "smooth_trajectory", "no_nodata"],
            )
        )
        entries.append(
            save_sample_array(
                ctx,
                name="jason3_range_ocean_1d",
                arr=rng,
                axes=["along_track"],
                nodata=2147483647,
                source_name="NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159)",
                source_url=JASON3_SGDR_URL,
                license_or_origin="NOAA / CNES / NASA / EUMETSAT Public Domain",
                description="1D 20 Hz Ku-band ocean altimeter range (int32) with ~24% land/ice/coastal fill gaps.",
                regime_tags=["1d", "int32", "altimetry", "1d_gaps"],
            )
        )
        entries.append(
            save_sample_array(
                ctx,
                name="jason3_waveforms_2d",
                arr=wvf,
                axes=["shot", "range_gate"],
                nodata=2147483647,
                source_name="NOAA NCEI Jason-3 GDR-F SGDR (Cycle 300, Pass 159)",
                source_url=JASON3_SGDR_URL,
                license_or_origin="NOAA / CNES / NASA / EUMETSAT Public Domain",
                description="2D 20 Hz Ku-band radar altimeter return waveforms (shot x 104 gates, 21-bit int32 pulses).",
                regime_tags=["2d", "int32", "waveforms", "no_nodata"],
            )
        )
    finally:
        maybe_cleanup_raw(ctx, [raw_nc])
    return entries


CLOUDNET_URL = (
    "https://cloudnet.fmi.fi/api/download/product/"
    "dcd9b594-d91f-4f49-864d-a095edf523e8/20240705_hyytiala_categorize.nc"
)


def build_cloudnet(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_nc = ctx.raw_dir / "20240705_hyytiala_categorize.nc"
    download_to_file(CLOUDNET_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
    entries = []
    try:
        ds = netCDF4.Dataset(raw_nc)
        z_var = ds.variables["Z"][:]
        beta_var = ds.variables["beta"][:]
        z_arr = np.asarray(z_var.filled(np.nan) if np.ma.isMaskedArray(z_var) else z_var, dtype=np.float32)
        beta_arr = np.asarray(beta_var.filled(np.nan) if np.ma.isMaskedArray(beta_var) else beta_var, dtype=np.float32)
        ds.close()

        entries.append(
            save_sample_array(
                ctx,
                name="cloudnet_radar_z_2d",
                arr=z_arr,
                axes=["time", "height"],
                nodata="NaN",
                source_name="FMI / ACTRIS Cloudnet Hyytiala Categorize (2024-07-05)",
                source_url=CLOUDNET_URL,
                license_or_origin="ACTRIS / FMI CC BY 4.0",
                description="2D vertical cloud radar reflectivity curtain (dBZ, zero-crossing float32, ~78% clear-sky NaN).",
                regime_tags=["2d", "float32", "zero_crossing", "vertical_curtain", "heavy_nodata"],
            )
        )
        entries.append(
            save_sample_array(
                ctx,
                name="cloudnet_lidar_beta_2d",
                arr=beta_arr,
                axes=["time", "height"],
                nodata="NaN",
                source_name="FMI / ACTRIS Cloudnet Hyytiala Categorize (2024-07-05)",
                source_url=CLOUDNET_URL,
                license_or_origin="ACTRIS / FMI CC BY 4.0",
                description="2D vertical lidar attenuated backscatter curtain (positive multi-decade float32, ~75% NaN).",
                regime_tags=["2d", "float32", "positive_multidecade", "vertical_curtain", "heavy_nodata"],
            )
        )
    finally:
        maybe_cleanup_raw(ctx, [raw_nc])
    return entries


GOES18_RADF_BASE = "https://noaa-goes18.s3.amazonaws.com/"
GOES18_RADF_C08_KEYS = [
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801800215_e20241801809523_c20241801809579.nc",
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801810215_e20241801819523_c20241801819574.nc",
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801820215_e20241801829523_c20241801829581.nc",
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801830215_e20241801839523_c20241801839585.nc",
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801840215_e20241801849523_c20241801849577.nc",
    "ABI-L1b-RadF/2024/180/18/OR_ABI-L1b-RadF-M6C08_G18_s20241801850215_e20241801859523_c20241801859581.nc",
]


def build_goes18_limb(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    tasks = [(ti, key, ctx.raw_dir / "goes18_limb" / key.split("/")[-1]) for ti, key in enumerate(GOES18_RADF_C08_KEYS)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_RADF_BASE + t[1], t[2], timeout=max(ctx.timeout, 90.0)), tasks))
        frames = []
        fv = 4095
        for _ti, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            rad = ds.variables["Rad"]
            fv = int(rad._FillValue)
            arr = np.asarray(rad[:], dtype=np.int16)
            ds.close()
            # Full disk is 5424x5424 with 21.7% outer-space fill; crop across NW circular horizon.
            frames.append(arr if full else arr[400:912, 920:1432])
        cube = np.stack(frames, axis=0)
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_limb_3d",
                arr=cube,
                axes=["time", "y", "x"],
                nodata=fv,
                source_name="NOAA GOES-18 AWS Open Data ABI-L1b-RadF Band C08 (6 x 10-min, 2024-06-28 18:00-18:50Z)",
                source_url=GOES18_RADF_BASE + GOES18_RADF_C08_KEYS[0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description="3D 10-minute geostationary 12-bit IR time series (int16) crossing Earth's circular outer-space limb.",
                regime_tags=["3d", "int16", "12bit_counts", "circular_limb_nodata", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


GOES18_RRQPE_KEYS = [
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801800215_e20241801809523_c20241801810011.nc",
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801810215_e20241801819523_c20241801820010.nc",
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801820215_e20241801829523_c20241801830014.nc",
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801830215_e20241801839523_c20241801840006.nc",
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801840215_e20241801849523_c20241801850012.nc",
    "ABI-L2-RRQPEF/2024/180/18/OR_ABI-L2-RRQPEF-M6_G18_s20241801850215_e20241801859523_c20241801900008.nc",
]


def build_goes18_rrqpe(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    tasks = [(ti, key, ctx.raw_dir / "goes18_rrqpe" / key.split("/")[-1]) for ti, key in enumerate(GOES18_RRQPE_KEYS)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_RADF_BASE + t[1], t[2], timeout=ctx.timeout), tasks))
        frames = []
        fv = 65535
        for _ti, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            v = ds.variables["RRQPE"]
            fv = int(v._FillValue)
            arr = np.asarray(v[:], dtype=np.uint16)
            ds.close()
            # Crop over active convective rainstorm near W horizon (~75% exact 0, ~6% space fill, ~19% rain cores).
            frames.append(arr if full else arr[2816:3328, 0:512])
        cube = np.stack(frames, axis=0)
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_rrqpe_3d",
                arr=cube,
                axes=["time", "y", "x"],
                nodata=fv,
                source_name="NOAA GOES-18 AWS Open Data ABI-L2-RRQPEF (6 x 10-min, 2024-06-28 18:00-18:50Z)",
                source_url=GOES18_RADF_BASE + GOES18_RRQPE_KEYS[0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description="3D 10-minute sparse-zero precipitation time series (uint16, ~75% exact 0 dry air + rain cores + limb fill).",
                regime_tags=["3d", "uint16", "sparse_zero", "circular_limb_nodata", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


SENTINEL2_COG_ROOT = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
SENTINEL2_SCENES = [
    "34/V/FM/2024/6/S2A_34VFM_20240627_0_L2A",
    "34/V/FM/2024/7/S2A_34VFM_20240710_0_L2A",
    "34/V/FM/2024/7/S2A_34VFM_20240720_0_L2A",
    "34/V/FM/2024/7/S2B_34VFM_20240722_0_L2A",
    "34/V/FM/2024/7/S2A_34VFM_20240730_0_L2A",
    "34/V/FM/2024/8/S2A_34VFM_20240806_0_L2A",
    "34/V/FM/2024/8/S2B_34VFM_20240814_0_L2A",
    "34/V/FM/2024/8/S2B_34VFM_20240821_0_L2A",
]
SENTINEL2_BANDS = ["B02", "B03", "B04", "B08"]


def build_sentinel2_uint16(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # 10980x10980 with 1024x1024 tiles -> 11x11 tiles; tile (1, 7) = index 18 is land/vegetation (strong B04->B08 red edge).
    tile_index = 1 * 11 + 7
    side = 512 if full else 256
    jobs = [(ti, bi, f"{SENTINEL2_COG_ROOT}{scene}/{band}.tif") for ti, scene in enumerate(SENTINEL2_SCENES) for bi, band in enumerate(SENTINEL2_BANDS)]

    def fetch_one(job: Tuple[int, int, str]) -> Tuple[int, int, np.ndarray]:
        ti, bi, url = job
        tile, _ = read_cog_tile(url, tile_index, timeout=ctx.timeout)
        return ti, bi, tile[:side, :side]

    cube = np.empty((len(SENTINEL2_SCENES), len(SENTINEL2_BANDS), side, side), dtype=np.uint16)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ti, bi, sub in pool.map(fetch_one, jobs):
            cube[ti, bi] = sub
    return [
        save_sample_array(
            ctx,
            name="sentinel2_l2a_4d",
            arr=cube,
            axes=["time", "band", "y", "x"],
            nodata=0,
            source_name="Element84 Sentinel-2 L2A COGs (AWS Open Data, Tile 34VFM, 8 dates Jun-Aug 2024)",
            source_url=f"{SENTINEL2_COG_ROOT}{SENTINEL2_SCENES[0]}/B02.tif",
            license_or_origin="Copernicus Sentinel Data (Open Access)",
            description="4D 10m multispectral time series (8 dates x B02,B03,B04,B08) in native uint16 via COG HTTP Range reads.",
            regime_tags=["4d", "uint16", "multispectral", "heterogeneous_bands", "time_series"],
        )
    ]


NOAA_SSH_ERDDAP_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.nc?"
    "sla[(2024-07-01T00:00:00Z):1:(2024-07-08T00:00:00Z)][(20.0):1:(52.0)][(-85.0):1:(-21.0)]"
)


def build_noaa_ssh(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_nc = ctx.raw_dir / "nesdisSSH1day_20240701_20240708.nc"
    download_to_file(NOAA_SSH_ERDDAP_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
    try:
        ds = netCDF4.Dataset(raw_nc)
        v = ds.variables["sla"][:]
        arr = np.asarray(v.filled(np.nan) if np.ma.isMaskedArray(v) else v, dtype=np.float64)
        ds.close()
        return [
            save_sample_array(
                ctx,
                name="noaa_ssh_sla_3d",
                arr=arr,
                axes=["time", "lat", "lon"],
                nodata="NaN",
                source_name="NOAA CoastWatch ERDDAP Multi-Satellite Altimetry SLA (nesdisSSH1day, Jul 2024)",
                source_url=NOAA_SSH_ERDDAP_URL,
                license_or_origin="NOAA CoastWatch / NESDIS Public Domain",
                description="3D satellite altimetry sea-level anomaly in float64 with Western Atlantic coastal/land NaN mask.",
                regime_tags=["3d", "float64", "zero_crossing", "coastal_nodata", "altimetry"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_nc])


AVIRIS_CUPRITE_URL = "https://huggingface.co/datasets/danaroth/cuprite/resolve/main/Cuprite_S1_F224.img"


def build_aviris_cuprite(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_img = ctx.raw_dir / "Cuprite_S1_F224.img"
    download_to_file(AVIRIS_CUPRITE_URL, raw_img, timeout=max(ctx.timeout, 90.0))
    try:
        # ENVI BSQ header: bands=224, lines=250, samples=190, int16 little-endian
        bsq = np.fromfile(raw_img, dtype="<i2").reshape(224, 250, 190)
        # Store as (y, x, wavelength) to match EMIT/EnMAP spectral-innermost layout
        cube = np.transpose(bsq, (1, 2, 0))
        if not full:
            cube = cube[61:189, 31:159, :]  # (128, 128, 224), keeping all 224 spectral bands
        return [
            save_sample_array(
                ctx,
                name="aviris_cuprite_3d",
                arr=cube,
                axes=["y", "x", "wavelength"],
                nodata=0,
                source_name="NASA AVIRIS Cuprite 224-Band Hyperspectral Cube (via HuggingFace danaroth/cuprite)",
                source_url=AVIRIS_CUPRITE_URL,
                license_or_origin="NASA JPL AVIRIS Public Data (HuggingFace mirror)",
                description="3D 224-band contiguous hyperspectral cube (int16) with atmospheric H2O absorption dead bands (0).",
                regime_tags=["3d", "int16", "hyperspectral", "dead_spectral_bands"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_img])


GOES18_RADM_BASE = "https://noaa-goes18.s3.amazonaws.com/"
GOES18_RADM_KEYS: Dict[str, List[str]] = {
    "C07": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801800559_e20241801801028_c20241801801062.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801801559_e20241801802029_c20241801802059.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801802559_e20241801803028_c20241801803068.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801803559_e20241801804029_c20241801804071.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801804559_e20241801805028_c20241801805066.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C07_G18_s20241801805559_e20241801806029_c20241801806066.nc",
    ],
    "C08": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801800559_e20241801801016_c20241801801065.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801801559_e20241801802016_c20241801802066.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801802559_e20241801803016_c20241801803076.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801803559_e20241801804016_c20241801804076.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801804559_e20241801805016_c20241801805073.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C08_G18_s20241801805559_e20241801806016_c20241801806073.nc",
    ],
    "C11": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801800559_e20241801801016_c20241801801071.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801801559_e20241801802016_c20241801802064.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801802559_e20241801803016_c20241801803069.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801803559_e20241801804016_c20241801804078.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801804559_e20241801805016_c20241801805059.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C11_G18_s20241801805559_e20241801806016_c20241801806073.nc",
    ],
    "C13": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801800559_e20241801801029_c20241801801064.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801801559_e20241801802029_c20241801802071.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801802559_e20241801803028_c20241801803066.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801803559_e20241801804030_c20241801804082.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801804559_e20241801805029_c20241801805076.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C13_G18_s20241801805559_e20241801806028_c20241801806061.nc",
    ],
    "C14": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801800559_e20241801801016_c20241801801066.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801801559_e20241801802017_c20241801802060.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801802559_e20241801803016_c20241801803075.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801803559_e20241801804017_c20241801804070.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801804559_e20241801805017_c20241801805062.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C14_G18_s20241801805559_e20241801806016_c20241801806068.nc",
    ],
    "C15": [
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801800559_e20241801801023_c20241801801061.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801801559_e20241801802023_c20241801802068.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801802559_e20241801803022_c20241801803060.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801803559_e20241801804023_c20241801804073.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801804559_e20241801805023_c20241801805070.nc",
        "ABI-L1b-RadM/2024/180/18/OR_ABI-L1b-RadM1-M6C15_G18_s20241801805559_e20241801806023_c20241801806064.nc",
    ],
}


def build_goes18_radm_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    bands = list(GOES18_RADM_KEYS.keys())
    n_t = 6
    side = 500 if full else 256
    tasks = [
        (ti, bi, key, ctx.raw_dir / "goes18_radm" / key.split("/")[-1])
        for bi, band in enumerate(bands)
        for ti, key in enumerate(GOES18_RADM_KEYS[band])
    ]
    raw_files = [t[3] for t in tasks]
    cube = np.empty((n_t, len(bands), side, side), dtype=np.int16)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_RADM_BASE + t[2], t[3], timeout=ctx.timeout), tasks))
        for ti, bi, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            arr = np.asarray(ds.variables["Rad"][:], dtype=np.int16)
            ds.close()
            cube[ti, bi] = arr if full else arr[122:378, 122:378]
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_radm_4d",
                arr=cube,
                axes=["time", "band", "y", "x"],
                nodata=4095,
                source_name="NOAA GOES-18 AWS Open Data ABI-L1b-RadM1 (6 min x 6 IR bands, 2024-06-28 18:00-18:05Z)",
                source_url=GOES18_RADM_BASE + GOES18_RADM_KEYS["C13"][0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description="4D 1-minute geostationary mesoscale IR cube (C07,C08,C11,C13,C14,C15) in 12/14-bit int16 counts.",
                regime_tags=["4d", "int16", "12bit_counts", "geostationary", "spatiotemporal"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


HLS_PC_ITEM_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30/items/"
HLS_PC_SAS_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/hls2-s30"
HLS_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
HLS_T35VLG_ITEMS = [
    "HLS.S30.T35VLG.2024184T093549.v2.0",
    "HLS.S30.T35VLG.2024190T095549.v2.0",
    "HLS.S30.T35VLG.2024192T095031.v2.0",
    "HLS.S30.T35VLG.2024194T093549.v2.0",
    "HLS.S30.T35VLG.2024195T100031.v2.0",
    "HLS.S30.T35VLG.2024197T094549.v2.0",
]


def _fetch_pc_items(item_base: str, item_ids: Sequence[str], *, timeout: float) -> List[Dict[str, Any]]:
    def get_one(iid: str) -> Dict[str, Any]:
        return json.loads(http_request(item_base + iid, timeout=timeout))

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(get_one, item_ids))


def build_hls_s30_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    feats = _fetch_pc_items(HLS_PC_ITEM_BASE, HLS_T35VLG_ITEMS, timeout=ctx.timeout)
    sas_token = json.loads(http_request(HLS_PC_SAS_TOKEN, timeout=ctx.timeout))["token"]
    # Tile 14 (row 0, col 14 of 15x15 256x256 COG grid) captures real diagonal orbit swath edges (-9999).
    tile_indices = [13, 14, 28, 29] if full else [14]

    def fetch_window(href: str) -> np.ndarray:
        signed = f"{href}?{sas_token}"
        if not full:
            tile, _ = read_cog_tile(signed, 14, timeout=ctx.timeout)
            return tile
        t00, _ = read_cog_tile(signed, tile_indices[0], timeout=ctx.timeout)
        t01, _ = read_cog_tile(signed, tile_indices[1], timeout=ctx.timeout)
        t10, _ = read_cog_tile(signed, tile_indices[2], timeout=ctx.timeout)
        t11, _ = read_cog_tile(signed, tile_indices[3], timeout=ctx.timeout)
        return np.block([[t00, t01], [t10, t11]])

    side = 512 if full else 256
    refl = np.empty((len(feats), len(HLS_BANDS), side, side), dtype=np.int16)
    fmask = np.empty((len(feats), side, side), dtype=np.uint8)
    band_jobs = [(ti, bi, feat["assets"][band]["href"]) for ti, feat in enumerate(feats) for bi, band in enumerate(HLS_BANDS)]
    fmask_jobs = [(ti, feat["assets"]["Fmask"]["href"]) for ti, feat in enumerate(feats)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        band_results = list(pool.map(lambda j: (j[0], j[1], fetch_window(j[2])), band_jobs))
        fmask_results = list(pool.map(lambda j: (j[0], fetch_window(j[1])), fmask_jobs))
    for ti, bi, tile in band_results:
        refl[ti, bi] = tile.astype(np.int16, copy=False)
    for ti, tile in fmask_results:
        fmask[ti] = tile.astype(np.uint8, copy=False)

    item_ids = ", ".join(HLS_T35VLG_ITEMS)
    return [
        save_sample_array(
            ctx,
            name="hls_s30_ard_4d",
            arr=refl,
            axes=["time", "band", "y", "x"],
            nodata=-9999,
            source_name=f"NASA HLS S30 v2.0 via Microsoft Planetary Computer (MGRS T35VLG, {len(feats)} dates)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description=f"4D multispectral ARD stack ({','.join(HLS_BANDS)}) in int16 with diagonal -9999 swath edges ({item_ids}).",
            regime_tags=["4d", "int16", "multispectral", "swath_edge_nodata", "spatiotemporal", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="hls_s30_fmask_3d",
            arr=fmask,
            axes=["time", "y", "x"],
            nodata=255,
            source_name=f"NASA HLS S30 v2.0 Fmask via Microsoft Planetary Computer (MGRS T35VLG, {len(feats)} dates)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description="3D uint8 cloud/shadow/water/swath QA bitmask companion to hls_s30_ard_4d (nodata=255).",
            regime_tags=["3d", "uint8", "bitmask", "swath_edge_nodata", "time_series"],
        ),
    ]


HLS_SITS_BANDS = ["B02", "B03", "B04", "B8A"]
HLS_T29SQB_SITS_ITEMS = [
    "HLS.S30.T29SQB.2024086T110701.v2.0",
    "HLS.S30.T29SQB.2024096T110621.v2.0",
    "HLS.S30.T29SQB.2024101T110619.v2.0",
    "HLS.S30.T29SQB.2024106T110621.v2.0",
    "HLS.S30.T29SQB.2024111T110619.v2.0",
    "HLS.S30.T29SQB.2024116T110621.v2.0",
    "HLS.S30.T29SQB.2024121T110619.v2.0",
    "HLS.S30.T29SQB.2024126T110621.v2.0",
    "HLS.S30.T29SQB.2024131T110619.v2.0",
    "HLS.S30.T29SQB.2024136T110621.v2.0",
    "HLS.S30.T29SQB.2024141T110619.v2.0",
    "HLS.S30.T29SQB.2024146T110621.v2.0",
    "HLS.S30.T29SQB.2024151T110619.v2.0",
    "HLS.S30.T29SQB.2024156T110621.v2.0",
    "HLS.S30.T29SQB.2024166T110621.v2.0",
    "HLS.S30.T29SQB.2024171T110619.v2.0",
    "HLS.S30.T29SQB.2024176T110641.v2.0",
    "HLS.S30.T29SQB.2024186T110621.v2.0",
    "HLS.S30.T29SQB.2024191T110619.v2.0",
    "HLS.S30.T29SQB.2024196T110621.v2.0",
]


def build_hls_s30_sits_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    feats = _fetch_pc_items(HLS_PC_ITEM_BASE, HLS_T29SQB_SITS_ITEMS, timeout=ctx.timeout)
    sas_token = json.loads(http_request(HLS_PC_SAS_TOKEN, timeout=ctx.timeout))["token"]
    side = 256 if full else 128
    tile_index = 112  # Center 256x256 COG tile of 15x15 MGRS T29SQB grid (Southern Spain agriculture)

    def fetch_tile(href: str) -> np.ndarray:
        tile, _ = read_cog_tile(f"{href}?{sas_token}", tile_index, timeout=ctx.timeout)
        return tile[:side, :side]

    band_jobs = [(ti, bi, f["assets"][band]["href"]) for ti, f in enumerate(feats) for bi, band in enumerate(HLS_SITS_BANDS)]
    fmask_jobs = [(ti, f["assets"]["Fmask"]["href"]) for ti, f in enumerate(feats)]
    raw_cube = np.empty((len(feats), len(HLS_SITS_BANDS), side, side), dtype=np.int16)
    fmask = np.empty((len(feats), side, side), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as pool:
        band_res = list(pool.map(lambda j: (j[0], j[1], fetch_tile(j[2])), band_jobs))
        fmask_res = list(pool.map(lambda j: (j[0], fetch_tile(j[1])), fmask_jobs))
    for ti, bi, sub in band_res:
        raw_cube[ti, bi] = sub.astype(np.int16, copy=False)
    for ti, sub in fmask_res:
        fmask[ti] = sub.astype(np.uint8, copy=False)

    # HLS Fmask bits: bit1=cloud(2), bit2=adjacent-cloud(4), bit3=cloud-shadow(8)
    cloud_mask = ((fmask & np.uint8(2 | 4 | 8)) != 0)[:, None, :, :]
    clear_cube = np.where(cloud_mask, np.int16(-9999), raw_cube)

    return [
        save_sample_array(
            ctx,
            name="hls_s30_sits_4d",
            arr=raw_cube,
            axes=["time", "band", "y", "x"],
            nodata=-9999,
            source_name="NASA HLS S30 v2.0 Seasonal SITS via Planetary Computer (MGRS T29SQB, 20 dates Mar-Jul 2024)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description="4D 20-date all-weather seasonal Satellite Image Time Series (B02,B03,B04,B8A) in int16 with intermittent clouds.",
            regime_tags=["4d", "int16", "sits", "multispectral", "spatiotemporal", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="hls_s30_sits_clear_4d",
            arr=clear_cube,
            axes=["time", "band", "y", "x"],
            nodata=-9999,
            source_name="NASA HLS S30 v2.0 Cloud-Masked Seasonal SITS via Planetary Computer (MGRS T29SQB, 20 dates)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description="4D 20-date Fmask cloud/shadow-masked SITS (int16, ~39% dynamic 3D cloud-hole -9999 + smooth crop phenology).",
            regime_tags=["4d", "int16", "sits", "dynamic_cloud_nodata", "spatiotemporal", "time_series"],
        ),
    ]


S1_PC_ITEM_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/"
S1_PC_SAS_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
S1_RTC_ITEMS = [
    "S1A_IW_GRDH_1SDV_20240527T043419_20240527T043444_054052_069268_rtc",
    "S1A_IW_GRDH_1SDV_20240608T043419_20240608T043444_054227_069879_rtc",
    "S1A_IW_GRDH_1SDV_20240620T043418_20240620T043443_054402_069E84_rtc",
    "S1A_IW_GRDH_1SDV_20240702T043418_20240702T043443_054577_06A49A_rtc",
    "S1A_IW_GRDH_1SDV_20240714T043417_20240714T043442_054752_06AAA8_rtc",
    "S1A_IW_GRDH_1SDV_20240726T043417_20240726T043442_054927_06B0C4_rtc",
]
S1_POLS = ["vv", "vh"]
# Fixed EPSG:32635 ground origin so all 6 repeat-pass scenes align pixel-for-pixel across time.
S1_TARGET_UTM_X = 400000.0
S1_TARGET_UTM_Y = 6680000.0


def build_sentinel1_rtc_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    feats = _fetch_pc_items(S1_PC_ITEM_BASE, S1_RTC_ITEMS, timeout=ctx.timeout)
    sas_token = json.loads(http_request(S1_PC_SAS_TOKEN, timeout=ctx.timeout))["token"]
    side = 512 if full else 256

    jobs = []
    for ti, feat in enumerate(feats):
        tf = feat["properties"]["proj:transform"]
        x_orig, y_orig = float(tf[2]), float(tf[5])
        col0 = int(round((S1_TARGET_UTM_X - x_orig) / 10.0))
        row0 = int(round((y_orig - S1_TARGET_UTM_Y) / 10.0))
        for pi, pol in enumerate(S1_POLS):
            jobs.append((ti, pi, f"{feat['assets'][pol]['href']}?{sas_token}", row0, col0))

    cube = np.empty((len(feats), len(S1_POLS), side, side), dtype=np.float32)

    def fetch_one(job: Tuple[int, int, str, int, int]) -> Tuple[int, int, np.ndarray]:
        ti, pi, url, r0, c0 = job
        return ti, pi, read_cog_window(url, r0, c0, side, side, timeout=ctx.timeout)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for ti, pi, win in pool.map(fetch_one, jobs):
            cube[ti, pi] = win.astype(np.float32, copy=False)

    return [
        save_sample_array(
            ctx,
            name="sentinel1_rtc_4d",
            arr=cube,
            axes=["time", "pol", "y", "x"],
            nodata="NaN",
            source_name="Copernicus Sentinel-1 RTC (Orbit 80, 6 x 12-day passes May-Jul 2024, Planetary Computer)",
            source_url="https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc",
            license_or_origin="Copernicus Sentinel-1 Open Data (via Planetary Computer)",
            description="4D UTM-aligned dual-pol (VV, VH) SAR RTC backscatter time series (float32, multiplicative speckle stress test).",
            regime_tags=["4d", "float32", "sar_speckle", "high_entropy", "time_series"],
        )
    ]


CRIS_FS_SDR_URL = (
    "https://noaa-nesdis-n20-pds.s3.amazonaws.com/CrIS-FS-SDR/2024/07/01/"
    "SCRIF_j01_d20240701_t0000189_e0000487_b34286_c20240701002149738000_oebc_ops.h5"
)


def build_cris_fs_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_h5 = ctx.raw_dir / "SCRIF_j01_d20240701_t0000189.h5"
    download_to_file(CRIS_FS_SDR_URL, raw_h5, timeout=max(ctx.timeout, 90.0))
    try:
        ds = netCDF4.Dataset(raw_h5)
        grp = ds.groups["All_Data"].groups["CrIS-FS-SDR_All"]
        lwir = np.asarray(grp.variables["ES_RealLW"][:], dtype=np.float32)
        swir = np.asarray(grp.variables["ES_RealSW"][:], dtype=np.float32)
        ds.close()
        return [
            save_sample_array(
                ctx,
                name="cris_fs_lwir_4d",
                arr=lwir,
                axes=["scan", "for", "fov", "channel"],
                nodata=None,
                source_name="NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 2024-07-01 00:00Z)",
                source_url=CRIS_FS_SDR_URL,
                license_or_origin="NOAA JPSS Public Domain (AWS Open Data)",
                description="4D hyperspectral LWIR sounder radiances (717 channels, strictly positive float32).",
                regime_tags=["4d", "float32", "positive_only", "hyperspectral_ir", "no_nodata"],
            ),
            save_sample_array(
                ctx,
                name="cris_fs_swir_4d",
                arr=swir,
                axes=["scan", "for", "fov", "channel"],
                nodata=None,
                source_name="NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 2024-07-01 00:00Z)",
                source_url=CRIS_FS_SDR_URL,
                license_or_origin="NOAA JPSS Public Domain (AWS Open Data)",
                description="4D hyperspectral SWIR sounder radiances (637 channels, zero-crossing float32 near thermal floor).",
                regime_tags=["4d", "float32", "zero_crossing", "hyperspectral_ir", "no_nodata"],
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_h5])


TROPOMI_CO_URL = (
    "https://meeo-s5p.s3.eu-central-1.amazonaws.com/NRTI/L2__CO____/2024/07/01/"
    "S5P_NRTI_L2__CO_____20240701T120024_20240701T120524_34803_03_020600_20240701T124429.nc"
)


def build_tropomi_co(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_nc = ctx.raw_dir / "S5P_NRTI_L2__CO_____20240701T120024.nc"
    download_to_file(TROPOMI_CO_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
    try:
        ds = netCDF4.Dataset(raw_nc)
        prod = ds.groups["PRODUCT"]
        co_v = prod.variables["carbonmonoxide_total_column"][:]
        co = np.asarray(co_v.filled(np.nan) if np.ma.isMaskedArray(co_v) else co_v, dtype=np.float32).squeeze(0)
        qa_v = prod.variables["qa_value"][:]
        qa = np.asarray(qa_v.filled(0.0) if np.ma.isMaskedArray(qa_v) else qa_v, dtype=np.float32).squeeze(0)
        co_qa = np.where(qa >= 0.5, co, np.float32(np.nan))

        ak_v = prod.groups["SUPPORT_DATA"].groups["DETAILED_RESULTS"].variables["column_averaging_kernel"][:]
        ak = np.asarray(ak_v.filled(np.nan) if np.ma.isMaskedArray(ak_v) else ak_v, dtype=np.float32).squeeze(0)
        if not full:
            ak = ak[122:250, :, :]  # (128, 215, 50)
        ds.close()

        return [
            save_sample_array(
                ctx,
                name="tropomi_co_2d",
                arr=co,
                axes=["scanline", "ground_pixel"],
                nodata="NaN",
                source_name="ESA Sentinel-5P TROPOMI NRTI L2__CO (AWS Open Data meeo-s5p, 2024-07-01 12:00Z)",
                source_url=TROPOMI_CO_URL,
                license_or_origin="Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)",
                description="2D TROPOMI carbon monoxide total column (float32, ~36% peppered cloud/retrieval NaNs).",
                regime_tags=["2d", "float32", "peppered_nodata", "trace_gas"],
            ),
            save_sample_array(
                ctx,
                name="tropomi_co_qa_2d",
                arr=co_qa,
                axes=["scanline", "ground_pixel"],
                nodata="NaN",
                source_name="ESA Sentinel-5P TROPOMI NRTI L2__CO qa>=0.5 (AWS Open Data meeo-s5p, 2024-07-01 12:00Z)",
                source_url=TROPOMI_CO_URL,
                license_or_origin="Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)",
                description="2D QA-filtered (qa_value>=0.5) TROPOMI CO column (float32, ~51% heavily speckled NaNs, mean run ~5).",
                regime_tags=["2d", "float32", "peppered_nodata", "heavy_speckle", "trace_gas"],
            ),
            save_sample_array(
                ctx,
                name="tropomi_co_ak_3d",
                arr=ak,
                axes=["scanline", "ground_pixel", "layer"],
                nodata="NaN",
                source_name="ESA Sentinel-5P TROPOMI NRTI L2__CO Averaging Kernel (AWS Open Data meeo-s5p, 2024-07-01 12:00Z)",
                source_url=TROPOMI_CO_URL,
                license_or_origin="Copernicus Sentinel-5P Open Data (via MEEO AWS Open Data)",
                description="3D TROPOMI CO column averaging kernel across 50 vertical layers with peppered column-wise NaNs.",
                regime_tags=["3d", "float32", "peppered_nodata", "vertical_profile", "trace_gas"],
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_nc])


CMIP6_OCEAN_BASE = (
    "https://cmip6-pds.s3.us-west-2.amazonaws.com/"
    "CMIP6/CMIP/NASA-GISS/GISS-E2-1-G/historical/r1i1p1f1/Omon/thetao/gn/v20180827/thetao"
)


def build_cmip6_ocean_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw = http_request(f"{CMIP6_OCEAN_BASE}/0.0.0.0", timeout=max(ctx.timeout, 90.0))
    arr = np.frombuffer(blosc_lz4_decompress(raw), dtype="<f4").reshape(6, 40, 180, 288).copy()
    # Chunk fill_value is 1e20 (or NaN); normalize non-physical fills to canonical NaN.
    arr = np.where(np.abs(arr) > 1e10, np.float32(np.nan), arr)
    out = arr if full else arr[:, :, 76:140, 144:272]  # (6, 40, 64, 128) covering North Atlantic shelf->abyss
    groomed = bitround_float32(out, keepbits=11)  # 12 trailing zero mantissa bits (min_tz = 12)
    return [
        save_sample_array(
            ctx,
            name="cmip6_ocean_thetao_4d",
            arr=out,
            axes=["time", "depth", "lat", "lon"],
            nodata="NaN",
            source_name="CMIP6 NASA-GISS GISS-E2-1-G Ocean Potential Temperature (AWS Open Data cmip6-pds)",
            source_url=f"{CMIP6_OCEAN_BASE}/0.0.0.0",
            license_or_origin="CMIP6 CC BY 4.0 (AWS Open Data)",
            description="4D monthly ocean potential temperature (float32, zero-crossing) with depth-varying bathymetry NaN mask.",
            regime_tags=["4d", "float32", "zero_crossing", "bathymetry_nodata", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="cmip6_ocean_thetao_bitround_4d",
            arr=groomed,
            axes=["time", "depth", "lat", "lon"],
            nodata="NaN",
            source_name="CMIP6 NASA-GISS GISS-E2-1-G Ocean Temperature BitRound(keepbits=11)",
            source_url=f"{CMIP6_OCEAN_BASE}/0.0.0.0",
            license_or_origin="CMIP6 CC BY 4.0 (derived via IEEE-754 half-to-even BitRound)",
            description="Bit-groomed (keepbits=11, min_tz=12) companion to cmip6_ocean_thetao_4d for trailing-zero stripping tests.",
            regime_tags=["4d", "float32", "bit_groomed", "trailing_zeros", "bathymetry_nodata", "time_series"],
        ),
    ]


TESSERA_BASE = "https://data.source.coop/tessera/tessera/npy/v1"
TESSERA_GRID = "grid_0.15_52.25"  # Cambridge, UK (10m pixel-level 128-D embeddings)
TESSERA_YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]


def build_tessera_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    row_start = 400
    n_rows = 128 if full else 64
    col_start = 200
    n_cols = 256 if full else 128

    def fetch_year(year: int) -> Tuple[np.ndarray, np.ndarray]:
        u_emb = f"{TESSERA_BASE}/{year}/{TESSERA_GRID}/{TESSERA_GRID}.npy"
        u_scl = f"{TESSERA_BASE}/{year}/{TESSERA_GRID}/{TESSERA_GRID}_scales.npy"
        emb_slab = read_npy_row_slab(u_emb, row_start, n_rows, timeout=max(ctx.timeout, 90.0))
        scl_slab = read_npy_row_slab(u_scl, row_start, n_rows, timeout=ctx.timeout)
        return (
            emb_slab[:, col_start : col_start + n_cols, :].astype(np.int8, copy=False),
            scl_slab[:, col_start : col_start + n_cols].astype(np.float32, copy=False),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_year, TESSERA_YEARS))
    emb_4d = np.stack([r[0] for r in results], axis=0)  # (year, y, x, channel)
    scl_3d = np.stack([r[1] for r in results], axis=0)  # (year, y, x)
    return [
        save_sample_array(
            ctx,
            name="tessera_embeddings_4d",
            arr=emb_4d,
            axes=["year", "y", "x", "channel"],
            nodata=None,
            source_name=f"Cambridge TESSERA v1 Annual Embeddings ({TESSERA_GRID}, {TESSERA_YEARS[0]}-{TESSERA_YEARS[-1]}, source.coop)",
            source_url=f"{TESSERA_BASE}/{TESSERA_YEARS[-1]}/{TESSERA_GRID}/{TESSERA_GRID}.npy",
            license_or_origin="TESSERA Open Data (University of Cambridge / Source Cooperative)",
            description="4D annual 10m foundation-model embedding time series (int8, 128 orthogonal channels, strong spatial+temporal corr).",
            regime_tags=["4d", "int8", "embeddings", "uncorrelated_channel_axis", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="tessera_scales_3d",
            arr=scl_3d,
            axes=["year", "y", "x"],
            nodata=0.0,
            source_name=f"Cambridge TESSERA v1 Per-Pixel Dequantization Scales ({TESSERA_GRID}, {TESSERA_YEARS[0]}-{TESSERA_YEARS[-1]})",
            source_url=f"{TESSERA_BASE}/{TESSERA_YEARS[-1]}/{TESSERA_GRID}/{TESSERA_GRID}_scales.npy",
            license_or_origin="TESSERA Open Data (University of Cambridge / Source Cooperative)",
            description="3D annual per-pixel float32 scale factors companion to tessera_embeddings_4d.",
            regime_tags=["3d", "float32", "positive_only", "embeddings", "time_series"],
        ),
    ]


JANELIA_FIBSEM_S2_BASE = (
    "https://janelia-cosem-datasets.s3.amazonaws.com/"
    "jrc_hela-2/jrc_hela-2.zarr/recon-1/em/fibsem-uint8/s2"
)
CELLS3D_TIF_URL = "https://gitlab.com/scikit-image/data/-/raw/master/cells3d.tif"


def build_microscopy(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # 1. Janelia OpenOrganelle HeLa-2 FIB-SEM 3D volume EM (uint8, 2x2x2 block of 64^3 Blosc+LZ4 chunks -> 128^3)
    coords = [(z, y, x) for z in (12, 13) for y in (3, 4) for x in (23, 24)]

    def fetch_em_chunk(zyx: Tuple[int, int, int]) -> Tuple[Tuple[int, int, int], np.ndarray]:
        z, y, x = zyx
        raw = http_request(f"{JANELIA_FIBSEM_S2_BASE}/{z}/{y}/{x}", timeout=ctx.timeout)
        return zyx, np.frombuffer(blosc_lz4_decompress(raw), dtype=np.uint8).reshape(64, 64, 64)

    em_vol = np.empty((128, 128, 128), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (z, y, x), blk in pool.map(fetch_em_chunk, coords):
            oz, oy, ox = (z - 12) * 64, (y - 3) * 64, (x - 23) * 64
            em_vol[oz : oz + 64, oy : oy + 64, ox : ox + 64] = blk

    # 2. Allen Institute for Cell Science 4D confocal fluorescence (60 Z-slices x 2 channels x Y x X, uint16)
    raw_tif = ctx.raw_dir / "cells3d.tif"
    download_to_file(CELLS3D_TIF_URL, raw_tif, timeout=max(ctx.timeout, 90.0))
    try:
        frames = read_multipage_strip_tiff(raw_tif)  # (120, 256, 256) uint16
        confocal = frames.reshape(60, 2, 256, 256)
        if not full:
            confocal = confocal[:, :, 64:192, 64:192]  # (60, 2, 128, 128)
        return [
            save_sample_array(
                ctx,
                name="janelia_fibsem_3d",
                arr=em_vol,
                axes=["z", "y", "x"],
                nodata=None,
                source_name="HHMI Janelia OpenOrganelle jrc_hela-2 FIB-SEM s2 (AWS Open Data OME-Zarr)",
                source_url=f"{JANELIA_FIBSEM_S2_BASE}/12/3/23",
                license_or_origin="CC BY 4.0 (HHMI Janelia OpenOrganelle)",
                description="3D isotropic volume Electron Microscopy of a HeLa cell in continuous uint8.",
                regime_tags=["3d", "uint8", "microscopy", "electron_microscopy", "no_nodata"],
            ),
            save_sample_array(
                ctx,
                name="cells3d_confocal_4d",
                arr=confocal,
                axes=["z", "channel", "y", "x"],
                nodata=None,
                source_name="Allen Institute for Cell Science cells3d (via scikit-image data repository)",
                source_url=CELLS3D_TIF_URL,
                license_or_origin="CC0 / Allen Institute for Cell Science",
                description="4D 2-channel confocal fluorescence microscopy (membrane + nuclei, anti-correlated channels, uint16 shot noise).",
                regime_tags=["4d", "uint16", "microscopy", "fluorescence", "heterogeneous_bands", "no_nodata"],
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_tif])


OPENNEURO_T1W_URL = "https://s3.amazonaws.com/openneuro.org/ds000001/sub-01/anat/sub-01_T1w.nii.gz"
OPENNEURO_BOLD_URL = "https://s3.amazonaws.com/openneuro.org/ds000105/sub-1/func/sub-1_task-objectviewing_run-01_bold.nii.gz"


def build_medical_mri(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_t1 = ctx.raw_dir / "openneuro_ds000001_sub01_T1w.nii.gz"
    raw_bold = ctx.raw_dir / "openneuro_ds000105_sub1_bold.nii.gz"
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(download_to_file, OPENNEURO_T1W_URL, raw_t1, timeout=max(ctx.timeout, 90.0))
            f2 = pool.submit(download_to_file, OPENNEURO_BOLD_URL, raw_bold, timeout=max(ctx.timeout, 120.0))
            f1.result()
            f2.result()

        t1w = read_nifti_gz(raw_t1).astype(np.int16, copy=False)  # (192, 192, 160)
        if not full:
            t1w = t1w[32:160, 16:176, :]  # (128, 160, 160)

        bold = read_nifti_gz(raw_bold).astype(np.int16, copy=False)  # (121, 64, 64, 40)
        if not full:
            bold = bold[:24, :, :, :]  # (24, 64, 64, 40)

        return [
            save_sample_array(
                ctx,
                name="openneuro_mri_t1w_3d",
                arr=t1w,
                axes=["z", "y", "x"],
                nodata=0,
                source_name="OpenNeuro ds000001 sub-01 T1w Structural Brain MRI (AWS Open Data)",
                source_url=OPENNEURO_T1W_URL,
                license_or_origin="CC0 / PDDL (OpenNeuro)",
                description="3D structural T1-weighted brain MRI volume (int16, smooth anatomy + air background).",
                regime_tags=["3d", "int16", "medical_imaging", "mri"],
            ),
            save_sample_array(
                ctx,
                name="openneuro_fmri_bold_4d",
                arr=bold,
                axes=["time", "z", "y", "x"],
                nodata=0,
                source_name="OpenNeuro ds000105 sub-1 Functional BOLD Brain MRI (AWS Open Data)",
                source_url=OPENNEURO_BOLD_URL,
                license_or_origin="CC0 / PDDL (OpenNeuro)",
                description="4D functional BOLD brain MRI volume time series (24 TRs x 64x64x40, int16, rho_t=0.999).",
                regime_tags=["4d", "int16", "medical_imaging", "fmri", "time_series"],
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_t1, raw_bold])


WB2_IFS_ENS_BASE = (
    "https://storage.googleapis.com/weatherbench2/datasets/ifs_ens/"
    "2018-2022-64x32_equiangular_conservative.zarr/10m_u_component_of_wind"
)


def build_wb2_ifs_ens_5d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # Zarr chunk shape is (init_time=4, member=50, lead_time=1, lon=64, lat=32), Blosc/LZ4 float32.
    # Concatenate consecutive lead times (0..3 or 0..5) into a 5D tensor.
    n_leads = 6 if full else 4
    n_members = 50 if full else 16

    def fetch_lead(lead: int) -> np.ndarray:
        url = f"{WB2_IFS_ENS_BASE}/0.0.{lead}.0.0"
        raw = http_request(url, timeout=ctx.timeout)
        arr = np.frombuffer(blosc_lz4_decompress(raw), dtype="<f4").reshape(4, 50, 1, 64, 32)
        return arr[:, :n_members, :, :, :]

    with ThreadPoolExecutor(max_workers=4) as pool:
        chunks = list(pool.map(fetch_lead, range(n_leads)))
    tensor = np.concatenate(chunks, axis=2)  # (init_time=4, member=16|50, lead_time=4|6, lon=64, lat=32)
    return [
        save_sample_array(
            ctx,
            name="wb2_ifs_ens_5d",
            arr=tensor,
            axes=["init_time", "member", "lead_time", "lon", "lat"],
            nodata="NaN",
            source_name="Google Cloud WeatherBench2 ECMWF IFS Ensemble (10m_u_component_of_wind)",
            source_url=f"{WB2_IFS_ENS_BASE}/0.0.0.0.0",
            license_or_origin="ECMWF / WeatherBench2 CC BY 4.0 (Google Cloud Public Data)",
            description="5D ensemble weather forecast tensor (init_time, member, lead_time, lon, lat) in zero-crossing float32.",
            regime_tags=["5d", "float32", "zero_crossing", "ensemble_forecast", "no_nodata"],
        )
    ]


DATASET_SPECS: List[DatasetSpec] = [
    DatasetSpec(
        group="jason3",
        domain="eo",
        description="1D along-track altimetry (altitude + gapped ocean range) & 2D Ku-band radar waveforms",
        source_name="NOAA NCEI Jason-3 SGDR",
        license_or_origin="Public Domain",
        approx_download_mb=18.5,
        recipe_inputs={"url": JASON3_SGDR_URL, "wvf_rows": 4096},
        outputs=[
            {"name": "jason3_altitude_1d", "ndim": 1, "dtype": "int32"},
            {"name": "jason3_range_ocean_1d", "ndim": 1, "dtype": "int32"},
            {"name": "jason3_waveforms_2d", "ndim": 2, "dtype": "int32"},
        ],
        builder=build_jason3,
    ),
    DatasetSpec(
        group="cloudnet",
        domain="eo",
        description="2D vertical cloud radar reflectivity & lidar backscatter time-height curtains (>74% clear-sky NaN)",
        source_name="FMI / ACTRIS Cloudnet (Finland)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=10.0,
        recipe_inputs={"url": CLOUDNET_URL},
        outputs=[
            {"name": "cloudnet_radar_z_2d", "ndim": 2, "dtype": "float32"},
            {"name": "cloudnet_lidar_beta_2d", "ndim": 2, "dtype": "float32"},
        ],
        builder=build_cloudnet,
    ),
    DatasetSpec(
        group="goes18_limb",
        domain="eo",
        description="3D GOES-18 10-min geostationary 12-bit IR time series crossing Earth's circular outer-space limb",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=93.6,
        recipe_inputs={"keys": GOES18_RADF_C08_KEYS, "crop": [400, 912, 920, 1432]},
        outputs=[
            {"name": "goes18_abi_limb_3d", "ndim": 3, "dtype": "int16"},
        ],
        builder=build_goes18_limb,
    ),
    DatasetSpec(
        group="goes18_rrqpe",
        domain="eo",
        description="3D GOES-18 10-min sparse-zero precipitation time series (~75% exact 0 + rain cores + limb fill)",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=7.2,
        recipe_inputs={"keys": GOES18_RRQPE_KEYS, "crop": [2816, 3328, 0, 512]},
        outputs=[
            {"name": "goes18_abi_rrqpe_3d", "ndim": 3, "dtype": "uint16"},
        ],
        builder=build_goes18_rrqpe,
    ),
    DatasetSpec(
        group="sentinel2",
        domain="sits",
        description="4D Sentinel-2 L2A 10m multispectral time series (8 dates x 4 bands, native uint16, COG Range reads)",
        source_name="Element84 sentinel-cogs (AWS Open Data)",
        license_or_origin="Copernicus Open Access",
        approx_download_mb=16.0,
        recipe_inputs={"scenes": SENTINEL2_SCENES, "bands": SENTINEL2_BANDS, "tile": 18, "side": 256},
        outputs=[
            {"name": "sentinel2_l2a_4d", "ndim": 4, "dtype": "uint16"},
        ],
        builder=build_sentinel2_uint16,
    ),
    DatasetSpec(
        group="noaa_ssh",
        domain="eo",
        description="3D multi-satellite altimetry Sea Level Anomaly time series (float64, Western Atlantic coastal NaN)",
        source_name="NOAA CoastWatch ERDDAP",
        license_or_origin="Public Domain",
        approx_download_mb=2.0,
        recipe_inputs={"url": NOAA_SSH_ERDDAP_URL},
        outputs=[
            {"name": "noaa_ssh_sla_3d", "ndim": 3, "dtype": "float64"},
        ],
        builder=build_noaa_ssh,
    ),
    DatasetSpec(
        group="aviris_cuprite",
        domain="eo",
        description="3D NASA AVIRIS 224-band hyperspectral cube (int16, atmospheric H2O absorption dead bands)",
        source_name="HuggingFace danaroth/cuprite (NASA JPL AVIRIS)",
        license_or_origin="Public Data",
        approx_download_mb=20.3,
        recipe_inputs={"url": AVIRIS_CUPRITE_URL, "crop": [61, 189, 31, 159]},
        outputs=[
            {"name": "aviris_cuprite_3d", "ndim": 3, "dtype": "int16"},
        ],
        builder=build_aviris_cuprite,
    ),
    DatasetSpec(
        group="goes18_radm",
        domain="eo",
        description="4D GOES-18 1-minute mesoscale IR time series (time, band, y, x; 12/14-bit int16)",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=12.6,
        recipe_inputs={"keys": GOES18_RADM_KEYS, "crop": [122, 378, 122, 378]},
        outputs=[
            {"name": "goes18_abi_radm_4d", "ndim": 4, "dtype": "int16"},
        ],
        builder=build_goes18_radm_4d,
    ),
    DatasetSpec(
        group="hls_s30",
        domain="sits",
        description="4D NASA HLS S30 ARD time series (int16, diagonal -9999 swath edges) + 3D uint8 Fmask",
        source_name="Microsoft Planetary Computer (NASA HLS)",
        license_or_origin="Public Data",
        approx_download_mb=2.2,
        recipe_inputs={"items": HLS_T35VLG_ITEMS, "bands": HLS_BANDS, "tile": 14},
        outputs=[
            {"name": "hls_s30_ard_4d", "ndim": 4, "dtype": "int16"},
            {"name": "hls_s30_fmask_3d", "ndim": 3, "dtype": "uint8"},
        ],
        builder=build_hls_s30_4d,
    ),
    DatasetSpec(
        group="hls_s30_sits",
        domain="sits",
        description="4D 20-date seasonal Satellite Image Time Series (all-weather & Fmask cloud-masked, int16)",
        source_name="Microsoft Planetary Computer (NASA HLS)",
        license_or_origin="Public Data",
        approx_download_mb=4.5,
        recipe_inputs={"items": HLS_T29SQB_SITS_ITEMS, "bands": HLS_SITS_BANDS, "tile": 112, "side": 128},
        outputs=[
            {"name": "hls_s30_sits_4d", "ndim": 4, "dtype": "int16"},
            {"name": "hls_s30_sits_clear_4d", "ndim": 4, "dtype": "int16"},
        ],
        builder=build_hls_s30_sits_4d,
    ),
    DatasetSpec(
        group="sentinel1_rtc",
        domain="sits",
        description="4D UTM-aligned dual-pol Sentinel-1 SAR RTC time series (6 passes x VV/VH, float32 speckle)",
        source_name="Microsoft Planetary Computer (Sentinel-1 RTC)",
        license_or_origin="Copernicus Open Data",
        approx_download_mb=9.5,
        recipe_inputs={"items": S1_RTC_ITEMS, "pols": S1_POLS, "utm": [S1_TARGET_UTM_X, S1_TARGET_UTM_Y], "side": 256},
        outputs=[
            {"name": "sentinel1_rtc_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_sentinel1_rtc_4d,
    ),
    DatasetSpec(
        group="cris_fs",
        domain="eo",
        description="4D NOAA-20 JPSS CrIS hyperspectral IR sounder (LWIR positive + SWIR zero-crossing float32)",
        source_name="NOAA-20 JPSS (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=15.3,
        recipe_inputs={"url": CRIS_FS_SDR_URL},
        outputs=[
            {"name": "cris_fs_lwir_4d", "ndim": 4, "dtype": "float32"},
            {"name": "cris_fs_swir_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_cris_fs_4d,
    ),
    DatasetSpec(
        group="tropomi_co",
        domain="eo",
        description="2D/3D Sentinel-5P TROPOMI L2 CO column (raw & qa>=0.5 heavily peppered NaN) + 3D averaging kernel",
        source_name="ESA Sentinel-5P TROPOMI (AWS Open Data meeo-s5p)",
        license_or_origin="Copernicus Open Data",
        approx_download_mb=23.8,
        recipe_inputs={"url": TROPOMI_CO_URL, "ak_slice": [122, 250]},
        outputs=[
            {"name": "tropomi_co_2d", "ndim": 2, "dtype": "float32"},
            {"name": "tropomi_co_qa_2d", "ndim": 2, "dtype": "float32"},
            {"name": "tropomi_co_ak_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_tropomi_co,
    ),
    DatasetSpec(
        group="cmip6_ocean",
        domain="eo",
        description="4D CMIP6 ocean potential temperature (depth-varying bathymetry NaNs) + BitRound(11) companion",
        source_name="CMIP6 NASA-GISS (AWS Open Data cmip6-pds)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=21.7,
        recipe_inputs={"base": CMIP6_OCEAN_BASE, "crop": [76, 140, 144, 272], "keepbits": 11},
        outputs=[
            {"name": "cmip6_ocean_thetao_4d", "ndim": 4, "dtype": "float32"},
            {"name": "cmip6_ocean_thetao_bitround_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_cmip6_ocean_4d,
    ),
    DatasetSpec(
        group="wb2_ifs_ens",
        domain="eo",
        description="5D WeatherBench2 ECMWF IFS ensemble 10m U-wind (init_time, member, lead, lon, lat; float32)",
        source_name="Google Cloud WeatherBench2 (Zarr)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=5.4,
        recipe_inputs={"base": WB2_IFS_ENS_BASE, "leads": 4, "members": 16},
        outputs=[
            {"name": "wb2_ifs_ens_5d", "ndim": 5, "dtype": "float32"},
        ],
        builder=build_wb2_ifs_ens_5d,
    ),
    DatasetSpec(
        group="tessera",
        domain="embeddings",
        description="4D TESSERA annual 128-D foundation-model embeddings (8 yrs, int8) + 3D float32 scales",
        source_name="Cambridge TESSERA v1 (Source Cooperative)",
        license_or_origin="Open Data",
        approx_download_mb=46.0,
        recipe_inputs={"base": TESSERA_BASE, "grid": TESSERA_GRID, "years": TESSERA_YEARS, "crop": [400, 64, 200, 128]},
        outputs=[
            {"name": "tessera_embeddings_4d", "ndim": 4, "dtype": "int8"},
            {"name": "tessera_scales_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_tessera_4d,
    ),
    DatasetSpec(
        group="microscopy",
        domain="microscopy",
        description="3D Janelia FIB-SEM volume EM (uint8) + 4D Allen Cell 2-ch confocal fluorescence (uint16)",
        source_name="HHMI Janelia OpenOrganelle & Allen Cell",
        license_or_origin="CC BY 4.0 / CC0",
        approx_download_mb=13.0,
        recipe_inputs={"fibsem": JANELIA_FIBSEM_S2_BASE, "cells3d": CELLS3D_TIF_URL, "crop": [64, 192, 64, 192]},
        outputs=[
            {"name": "janelia_fibsem_3d", "ndim": 3, "dtype": "uint8"},
            {"name": "cells3d_confocal_4d", "ndim": 4, "dtype": "uint16"},
        ],
        builder=build_microscopy,
    ),
    DatasetSpec(
        group="medical_mri",
        domain="medical",
        description="3D OpenNeuro T1w structural brain MRI + 4D BOLD functional brain MRI time series (int16)",
        source_name="OpenNeuro (AWS Open Data)",
        license_or_origin="CC0 / PDDL",
        approx_download_mb=29.9,
        recipe_inputs={"t1w": OPENNEURO_T1W_URL, "bold": OPENNEURO_BOLD_URL, "t1_crop": [32, 160, 16, 176], "bold_t": 24},
        outputs=[
            {"name": "openneuro_mri_t1w_3d", "ndim": 3, "dtype": "int16"},
            {"name": "openneuro_fmri_bold_4d", "ndim": 4, "dtype": "int16"},
        ],
        builder=build_medical_mri,
    ),
]


def load_existing_manifest(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {entry["name"]: entry for entry in data.get("datasets", [])}
    except Exception:
        return {}


def write_manifest_atomic(manifest_path: Path, entries: Dict[str, Dict[str, Any]], *, out_dir: Path, full: bool) -> Dict[str, Any]:
    ordered = sorted(
        [v for v in entries.values() if (out_dir / v["file"]).exists()],
        key=lambda e: (e["ndim"], e["name"]),
    )
    manifest = {
        "schema_version": 2,
        "generated_by": "scripts/download_samples.py",
        "full_mode": bool(full),
        "total_datasets": len(ordered),
        "total_nbytes": sum(e["nbytes"] for e in ordered),
        "datasets": ordered,
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest


def load_checksums(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("arrays", {}))


def write_checksums(path: Path, arrays: Dict[str, Dict[str, Any]]) -> None:
    ordered = {k: arrays[k] for k in sorted(arrays)}
    payload = {
        "schema_version": 1,
        "description": (
            "Expected SHA-256 checksums for default-mode sample arrays produced by scripts/download_samples.py. "
            "`data_sha256` hashes raw little-endian C-contiguous array bytes (source- and container-agnostic); "
            "`npy_sha256` hashes the saved .npy file."
        ),
        "arrays": ordered,
    }
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def verify_npy_file(path: Path, expected: Dict[str, Any]) -> Tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    arr = np.load(path, allow_pickle=False)
    if list(arr.shape) != expected["shape"]:
        return False, f"shape mismatch: got {list(arr.shape)}, expected {expected['shape']}"
    if str(arr.dtype) != expected["dtype"]:
        return False, f"dtype mismatch: got {arr.dtype}, expected {expected['dtype']}"
    data_hash = array_data_sha256(arr)
    if data_hash != expected["data_sha256"]:
        return False, f"data_sha256 mismatch: got {data_hash[:16]}..., expected {expected['data_sha256'][:16]}..."
    if "npy_sha256" in expected:
        npy_hash = file_sha256(path)
        if npy_hash != expected["npy_sha256"]:
            return False, f"npy_sha256 mismatch (data bytes match, .npy header differs): got {npy_hash[:16]}..."
    return True, "ok"


def print_dataset_table() -> None:
    print(f"{'GROUP':<15} {'DOMAIN':<10} {'DIM':<6} {'DTYPE':<11} {'DL MB':>6}  OUTPUTS & DESCRIPTION")
    print("-" * 106)
    total_mb = 0.0
    for spec in DATASET_SPECS:
        total_mb += spec.approx_download_mb
        dims = ",".join(sorted({f"{o['ndim']}D" for o in spec.outputs}))
        dtypes = ",".join(sorted({o["dtype"] for o in spec.outputs}))
        names = ", ".join(o["name"] for o in spec.outputs)
        print(f"{spec.group:<15} {spec.domain:<10} {dims:<6} {dtypes:<11} {spec.approx_download_mb:>6.1f}  {names}")
        print(f"{'':<53}  [{spec.source_name}] {spec.description}")
    print("-" * 106)
    print(f"Total groups: {len(DATASET_SPECS)}, total arrays: {sum(len(s.outputs) for s in DATASET_SPECS)}, approx download: {total_mb:.1f} MB")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally download and verify diverse anonymous 1D-5D ND evaluation datasets into ./tmp/sample_data."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tmp/sample_data"),
        help="Output directory for extracted .npy files and manifest.json (default: tmp/sample_data).",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=DEFAULT_CHECKSUMS_PATH,
        help=f"Path to committed expected checksums JSON (default: {DEFAULT_CHECKSUMS_PATH}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available dataset groups and exit without downloading.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify local .npy files in --out-dir against --checksums without downloading.",
    )
    parser.add_argument(
        "--update-checksums",
        action="store_true",
        help="Write/update --checksums from the local default-mode arrays after downloading (maintainer use).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip checksum verification against --checksums during download.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="GROUP",
        help="Select only the specified dataset group(s) (see --list).",
    )
    parser.add_argument(
        "--domain",
        nargs="+",
        choices=["eo", "sits", "embeddings", "microscopy", "medical"],
        help="Select only dataset groups in the specified domain(s).",
    )
    parser.add_argument(
        "--ndim",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Select only dataset groups producing arrays of the specified dimensionality.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Extract larger uncropped/fuller slices where applicable (skips default checksum verification).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing .npy outputs.",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw downloaded .nc/.h5/.img/.tif/.nii.gz files under <out-dir>/raw/.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds (default: 60).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.list:
        print_dataset_table()
        return 0

    selected = DATASET_SPECS
    if args.only:
        valid_groups = {s.group for s in DATASET_SPECS}
        unknown = [g for g in args.only if g not in valid_groups]
        if unknown:
            print(f"Error: unknown group(s): {', '.join(unknown)}. Valid: {', '.join(sorted(valid_groups))}", file=sys.stderr)
            return 2
        selected = [s for s in selected if s.group in set(args.only)]
    if args.domain:
        wanted_domains = set(args.domain)
        selected = [s for s in selected if s.domain in wanted_domains]
    if args.ndim:
        wanted_dims = set(args.ndim)
        selected = [s for s in selected if any(o["ndim"] in wanted_dims for o in s.outputs)]

    out_dir: Path = args.out_dir
    checksums = load_checksums(args.checksums)

    if args.verify:
        if not checksums:
            print(f"Error: no checksums found at {args.checksums}", file=sys.stderr)
            return 2
        wanted_names = [o["name"] for s in selected for o in s.outputs]
        ok_cnt = miss_cnt = bad_cnt = 0
        for name in wanted_names:
            exp = checksums.get(name)
            if exp is None:
                print(f"  NO_CHECKSUM {name}")
                continue
            ok, msg = verify_npy_file(out_dir / f"{name}.npy", exp)
            if ok:
                ok_cnt += 1
                print(f"  OK          {name}.npy  (data={exp['data_sha256'][:12]}...)")
            elif msg == "missing":
                miss_cnt += 1
                print(f"  MISSING     {name}.npy")
            else:
                bad_cnt += 1
                print(f"  MISMATCH    {name}.npy: {msg}", file=sys.stderr)
        print(f"\nVerification summary: {ok_cnt} ok, {miss_cnt} missing, {bad_cnt} mismatched.")
        return 1 if bad_cnt > 0 else 0

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    manifest_path = out_dir / "manifest.json"
    manifest_entries: Dict[str, Dict[str, Any]] = load_existing_manifest(manifest_path)

    ctx = DownloadContext(
        out_dir=out_dir,
        raw_dir=raw_dir,
        keep_raw=args.keep_raw,
        force=args.force,
        timeout=args.timeout,
        full=args.full,
    )

    verify_enabled = (not args.no_verify) and (not args.full) and (not args.update_checksums) and bool(checksums)
    failures: List[Tuple[str, str]] = []
    completed_this_run = 0
    skipped_this_run = 0

    def is_group_up_to_date(spec: DatasetSpec, rhash: str) -> Tuple[bool, str]:
        if args.force:
            return False, "forced"
        for o in spec.outputs:
            name = o["name"]
            p = out_dir / f"{name}.npy"
            if not p.exists():
                return False, f"missing {p.name}"
            entry = manifest_entries.get(name)
            if entry is None:
                return False, f"{name} missing from manifest"
            if entry.get("recipe_hash") != rhash:
                return False, f"recipe amended for {name}"
            if verify_enabled and name in checksums:
                exp = checksums[name]
                if entry.get("data_sha256") != exp["data_sha256"]:
                    return False, f"expected checksum changed for {name}"
                # Fast check: verify file still matches manifest size & checksum on disk
                ok, reason = verify_npy_file(p, exp)
                if not ok:
                    return False, f"local file invalid ({reason})"
        return True, "up-to-date"

    try:
        for idx, spec in enumerate(selected, 1):
            rhash = spec.recipe_hash(args.full)
            up_to_date, reason = is_group_up_to_date(spec, rhash)
            if up_to_date:
                skipped_this_run += 1
                print(f"[{idx}/{len(selected)}] {spec.group}: up-to-date & verified, skipping")
                continue

            print(f"[{idx}/{len(selected)}] {spec.group} ({reason}, ~{spec.approx_download_mb:.1f} MB) <- {spec.source_name}...")
            t0 = time.monotonic()
            try:
                entries = spec.builder(ctx, args.full)
                dt = time.monotonic() - t0
                group_ok = True
                for e in entries:
                    e["group"] = spec.group
                    e["domain"] = spec.domain
                    e["recipe_hash"] = rhash
                    if verify_enabled and e["name"] in checksums:
                        ok, msg = verify_npy_file(out_dir / e["file"], checksums[e["name"]])
                        if not ok:
                            print(f"    CHECKSUM MISMATCH for {e['file']}: {msg}", file=sys.stderr)
                            group_ok = False
                            failures.append((spec.group, f"{e['file']}: {msg}"))
                    manifest_entries[e["name"]] = e
                    mb = e["nbytes"] / (1024 * 1024)
                    print(
                        f"    saved {e['file']}  shape={tuple(e['shape'])}  dtype={e['dtype']}  "
                        f"nodata={e['nodata']} ({e['nodata_fraction']:.1%})  size={mb:.2f} MB  "
                        f"data={e['data_sha256'][:12]}..."
                    )
                if group_ok:
                    completed_this_run += 1
                # Incremental atomic manifest commit after EVERY group so interruptions lose no progress.
                write_manifest_atomic(manifest_path, manifest_entries, out_dir=out_dir, full=args.full)
                print(f"    committed in {dt:.1f}s")
            except Exception as exc:
                print(f"    ERROR in {spec.group}: {exc}", file=sys.stderr)
                failures.append((spec.group, str(exc)))
    except KeyboardInterrupt:
        print(
            f"\nInterrupted! {completed_this_run} group(s) committed and {skipped_this_run} already up-to-date "
            f"in {manifest_path}. Re-run the same command to resume incrementally.",
            file=sys.stderr,
        )
        write_manifest_atomic(manifest_path, manifest_entries, out_dir=out_dir, full=args.full)
        return 130

    if not args.keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir, ignore_errors=True)

    manifest = write_manifest_atomic(manifest_path, manifest_entries, out_dir=out_dir, full=args.full)
    total_mb = manifest["total_nbytes"] / (1024 * 1024)
    print(f"\nManifest committed to {manifest_path} ({manifest['total_datasets']} arrays, {total_mb:.2f} MB uncompressed).")

    if args.update_checksums:
        if args.full:
            print("Error: --update-checksums is only for default mode (omit --full).", file=sys.stderr)
            return 2
        updated = dict(checksums)
        for e in manifest["datasets"]:
            updated[e["name"]] = {
                "group": e.get("group"),
                "shape": e["shape"],
                "dtype": e["dtype"],
                "data_sha256": e["data_sha256"],
                "npy_sha256": e["npy_sha256"],
            }
        write_checksums(args.checksums, updated)
        print(f"Checksums updated at {args.checksums} ({len(updated)} arrays).")

    if failures:
        print("\nFailed groups:", file=sys.stderr)
        for grp, msg in failures:
            print(f"  - {grp}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
