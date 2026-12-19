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
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import netCDF4  # type: ignore[import-not-found]
except ImportError:
    netCDF4 = None  # type: ignore[assignment]
try:
    import h5py  # type: ignore[import-not-found]
except ImportError:
    h5py = None  # type: ignore[assignment]
import numpy as np

from noise_estimation import (
    attach_vq_crossover_threshold,
    build_companion_standard_error,
    build_matryoshka_standard_error,
    estimate_standard_error_good_practice,
    save_sigma_array,
)
from volume_weights import attach_normalized_volume_weights

USER_AGENT = "lpcodec-sample-downloader/1.2 (+https://github.com/OlliNiemitalo/lpcodec)"
DEFAULT_CHECKSUMS_PATH = Path(__file__).resolve().parent / "sample_checksums.json"
DEFAULT_SOURCES_PATH = Path(__file__).resolve().parent / "sample_sources.json"
PINNED_SOURCES: Dict[str, Any] = json.loads(DEFAULT_SOURCES_PATH.read_text(encoding="utf-8"))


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


def zstd_decompress(raw: bytes) -> bytes:
    """Decompress a Zstandard frame via stdlib (Python 3.14+), zstandard, or zstd CLI."""
    try:
        from compression import zstd as _py_zstd  # type: ignore[attr-defined]

        return _py_zstd.decompress(raw)
    except ImportError:
        pass
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdDecompressor().decompress(raw, max_output_size=128 * 1024 * 1024)
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        res = subprocess.run([zstd_bin, "-d", "-q", "-c"], input=raw, capture_output=True, check=True)
        return res.stdout
    raise RuntimeError("Zstd decompression requires Python 3.14+, `pip install zstandard`, or `zstd` in PATH")


def blosc_zstd_decompress(buf: bytes) -> bytes:
    """Pure-Python Blosc1 + Zstd (+ byte-shuffle or bit-shuffle) decoder."""
    _version, _versionlz, flags, typesize, nbytes, blocksize, _cbytes = struct.unpack_from("<BBBBIII", buf, 0)
    if flags & 0x02:  # BLOSC_MEMCPYED
        return buf[16 : 16 + nbytes]
    byte_shuffled = bool(flags & 0x01)
    bit_shuffled = bool(flags & 0x04)
    nblocks = (nbytes + blocksize - 1) // blocksize
    offsets = struct.unpack_from(f"<{nblocks}i", buf, 16)
    out = bytearray(nbytes)
    for b in range(nblocks):
        bsize = min(blocksize, nbytes - b * blocksize)
        pos = offsets[b]
        (csize0,) = struct.unpack_from("<i", buf, pos)
        blk = buf[pos + 4 : pos + 4 + csize0] if csize0 == bsize else zstd_decompress(buf[pos + 4 : pos + 4 + csize0])
        if len(blk) != bsize:
            raise RuntimeError(f"Blosc/Zstd block {b} size mismatch: {len(blk)} != {bsize}")
        if byte_shuffled and typesize > 1:
            blk = np.frombuffer(blk, dtype=np.uint8).reshape(typesize, bsize // typesize).T.tobytes()
        elif bit_shuffled:
            ne = bsize // typesize
            full8 = ne & ~7
            nbits = typesize * 8
            pb = full8 // 8
            planes = np.frombuffer(blk, dtype=np.uint8, count=nbits * pb).reshape(nbits, pb)
            bits = np.unpackbits(planes, axis=1, bitorder="little")
            packed = np.packbits(bits.T, axis=1, bitorder="little").tobytes()
            blk = packed + blk[nbits * pb :]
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
    standard_error: Optional[Dict[str, Any]] = None,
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

    if standard_error is None:
        standard_error = estimate_standard_error_good_practice(
            ctx.out_dir,
            name=name,
            arr=arr,
            axes=axes,
            nodata=nodata,
        )
    if "vq_crossover_max_error" not in standard_error:
        standard_error = attach_vq_crossover_threshold(
            standard_error,
            name=name,
            arr=arr,
            nodata=nodata,
        )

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
        standard_error=standard_error,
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
    standard_error: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if nodata == "NaN":
        mask = np.isnan(arr)
    elif nodata is not None:
        mask = arr == nodata
    else:
        mask = np.zeros(arr.shape, dtype=bool)
    nodata_fraction = float(mask.mean()) if arr.size else 0.0
    valid = arr[~mask]
    if np.issubdtype(arr.dtype, np.complexfloating):
        valid = valid[np.isfinite(valid)]
        mags = np.abs(valid)
        vmin = float(mags.min()) if mags.size else None
        vmax = float(mags.max()) if mags.size else None
    else:
        if np.issubdtype(arr.dtype, np.floating):
            valid = valid[np.isfinite(valid)]
        vmin = float(valid.min()) if valid.size else None
        vmax = float(valid.max()) if valid.size else None

    npy_hash = file_sha256(out_path)
    data_hash = array_data_sha256(arr)

    meta: Dict[str, Any] = {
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
    if standard_error is not None:
        meta["standard_error"] = standard_error
    return meta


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
    cached_j3 = Path("tmp/checks/j3_test.nc")
    if not ctx.force and cached_j3.exists() and cached_j3.stat().st_size > 0:
        raw_nc = cached_j3
        cleanup_j3 = False
    else:
        raw_nc = ctx.raw_dir / "JA3_GPS_2PfP300_159_20220425_103806_20220425_113418.nc"
        download_to_file(JASON3_SGDR_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
        cleanup_j3 = True
    entries = []
    try:
        if netCDF4 is not None:
            ds = netCDF4.Dataset(raw_nc)
            ds.set_auto_maskandscale(False)
            g20 = ds.groups["data_20"]
            ku = g20.groups["ku"]
            alt = np.asarray(g20.variables["altitude"][:], dtype=np.int32)
            rng = np.asarray(ku.variables["range_ocean_mle3"][:], dtype=np.int32)
            wvf_all = np.asarray(ku.variables["power_waveform"][:], dtype=np.int32)
            idx1 = np.asarray(g20.variables["index_1hz_measurement"][:], dtype=np.int32)
            rms1 = np.asarray(ds.groups["data_01"].groups["ku"].variables["range_ocean_mle3_rms"][:], dtype=np.int32)
            ds.close()
        elif h5py is not None:
            with h5py.File(raw_nc, "r") as f:
                alt = np.asarray(f["data_20/altitude"][:], dtype=np.int32)
                rng = np.asarray(f["data_20/ku/range_ocean_mle3"][:], dtype=np.int32)
                wvf_all = np.asarray(f["data_20/ku/power_waveform"][:], dtype=np.int32)
                idx1 = np.asarray(f["data_20/index_1hz_measurement"][:], dtype=np.int32)
                rms1 = np.asarray(f["data_01/ku/range_ocean_mle3_rms"][:], dtype=np.int32)
        else:
            raise RuntimeError("Reading Jason-3 NetCDF4 requires `netCDF4` or `h5py`.")

        wvf = wvf_all if full else wvf_all[:4096, :]
        rms20 = np.where((idx1 >= 0) & (idx1 < len(rms1)), rms1[np.clip(idx1, 0, len(rms1) - 1)], 32767)
        rng_sigma = np.where((rms20 > 0) & (rms20 < 32767), rms20.astype(np.float32), np.float32(np.nan))
        rng_se = build_companion_standard_error(
            ctx.out_dir,
            name="jason3_range_ocean_1d",
            data_arr=rng,
            nodata=2147483647,
            sigma_arr=rng_sigma,
            method="Official in-file 1-Hz Ku-band range scatter (`data_01/ku/range_ocean_mle3_rms`, mapped via `index_1hz_measurement`).",
            units_note="0.1 mm scaled int32 range units (`scale_factor = 1e-4 m`)",
            fill_missing_valid_with_median=True,
        )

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
                regime_tags=["1d", "int32", "altimetry", "1d_gaps", "native_sigma"],
                standard_error=rng_se,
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
        if cleanup_j3:
            maybe_cleanup_raw(ctx, [raw_nc])
    return entries


CLOUDNET_URL = (
    "https://cloudnet.fmi.fi/api/download/product/"
    "dcd9b594-d91f-4f49-864d-a095edf523e8/20240705_hyytiala_categorize.nc"
)


def build_cloudnet(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    cached_cn = Path("tmp/aux_errors/cloudnet_raw.nc")
    if not ctx.force and cached_cn.exists() and cached_cn.stat().st_size > 0:
        raw_nc = cached_cn
        cleanup_cn = False
    else:
        raw_nc = ctx.raw_dir / "20240705_hyytiala_categorize.nc"
        download_to_file(CLOUDNET_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
        cleanup_cn = True
    entries = []
    try:
        if netCDF4 is not None:
            ds = netCDF4.Dataset(raw_nc)
            z_var = ds.variables["Z"][:]
            beta_var = ds.variables["beta"][:]
            ze_var = ds.variables["Z_error"][:]
            beta_err_db = float(np.asarray(ds.variables["beta_error"][:]))
            z_arr = np.asarray(z_var.filled(np.nan) if np.ma.isMaskedArray(z_var) else z_var, dtype=np.float32)
            beta_arr = np.asarray(beta_var.filled(np.nan) if np.ma.isMaskedArray(beta_var) else beta_var, dtype=np.float32)
            ze_arr = np.asarray(ze_var.filled(np.nan) if np.ma.isMaskedArray(ze_var) else ze_var, dtype=np.float32)
            ds.close()
        elif h5py is not None:
            with h5py.File(raw_nc, "r") as f:
                def _rd_cn(vname: str) -> np.ndarray:
                    raw_v = np.asarray(f[vname][:], dtype=np.float32)
                    fv = float(np.asarray(f[vname].attrs.get("_FillValue", 9.96921e36)).ravel()[0])
                    return np.where((raw_v >= fv * 0.5) | ~np.isfinite(raw_v), np.float32(np.nan), raw_v)
                z_arr = _rd_cn("Z")
                beta_arr = _rd_cn("beta")
                ze_arr = _rd_cn("Z_error")
                beta_err_db = float(np.asarray(f["beta_error"][()]))
        else:
            raise RuntimeError("Reading Cloudnet NetCDF4 requires `netCDF4` or `h5py`.")

        z_se = build_companion_standard_error(
            ctx.out_dir,
            name="cloudnet_radar_z_2d",
            data_arr=z_arr,
            nodata="NaN",
            sigma_arr=ze_arr,
            method="Official in-file ACTRIS Cloudnet radar reflectivity standard error (`Z_error`, dBZ).",
            units_note="dBZ",
            fill_missing_valid_with_median=True,
        )
        beta_sigma_rel = float(10.0 ** (beta_err_db / 10.0) - 1.0)
        beta_se = {
            "kind": "metadata_multiplicative",
            "error_model": "multiplicative",
            "method": f"Official in-file ACTRIS Cloudnet `beta_error = {beta_err_db:.2f} dB` scalar uncertainty variable.",
            "sigma_scalar": round(beta_sigma_rel, 6),
            "sigma_db": round(beta_err_db, 4),
            "units_note": "dimensionless fractional 1-sigma relative error (`10^(dB/10) - 1`)",
        }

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
                regime_tags=["2d", "float32", "zero_crossing", "vertical_curtain", "heavy_nodata", "native_sigma"],
                standard_error=z_se,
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
                regime_tags=["2d", "float32", "positive_multidecade", "vertical_curtain", "heavy_nodata", "native_sigma"],
                standard_error=beta_se,
            )
        )
    finally:
        if cleanup_cn:
            maybe_cleanup_raw(ctx, [raw_nc])
    return entries


GOES18_BASE = "https://noaa-goes18.s3.amazonaws.com/"
GOES18_ACHAF_KEYS: List[str] = PINNED_SOURCES["goes18_achaf_keys"]


def build_goes18_limb(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    tasks = [(ti, key, ctx.raw_dir / "goes18_limb" / key.split("/")[-1]) for ti, key in enumerate(GOES18_ACHAF_KEYS)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_BASE + t[1], t[2], timeout=max(ctx.timeout, 90.0)), tasks))
        frames = []
        fv = 65535
        for _ti, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            ht = ds.variables["HT"]
            fv = int(ht._FillValue)
            arr = np.asarray(ht[:], dtype=np.uint16)
            ds.close()
            # Full disk 1086x1086 (10 km) with ~40% space+clear-sky fill; crop across NW circular horizon.
            frames.append(arr if full else arr[80:336, 180:436])
        cube = np.stack(frames, axis=0)
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_limb_3d",
                arr=cube,
                axes=["time", "y", "x"],
                nodata=fv,
                source_name="NOAA GOES-18 AWS Open Data ABI-L2-ACHAF Cloud-Top Height (36 x 10-min, 2024-06-28 12:00-17:50Z)",
                source_url=GOES18_BASE + GOES18_ACHAF_KEYS[0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description="3D 6-hour (36 x 10-min) geostationary cloud-top height time series (uint16) crossing Earth's circular outer-space limb.",
                regime_tags=["3d", "uint16", "circular_limb_nodata", "cloud_mask", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


GOES18_RRQPE_KEYS: List[str] = PINNED_SOURCES["goes18_rrqpe_keys"]


def build_goes18_rrqpe(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    tasks = [(ti, key, ctx.raw_dir / "goes18_rrqpe" / key.split("/")[-1]) for ti, key in enumerate(GOES18_RRQPE_KEYS)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_BASE + t[1], t[2], timeout=ctx.timeout), tasks))
        frames = []
        fv = 65535
        for _ti, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            v = ds.variables["RRQPE"]
            fv = int(v._FillValue)
            arr = np.asarray(v[:], dtype=np.uint16)
            ds.close()
            # Crop over active convective rainstorm near W horizon (~75% exact 0 + moving rain cores + limb fill).
            frames.append(arr if full else arr[2944:3200, 64:320])
        cube = np.stack(frames, axis=0)
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_rrqpe_3d",
                arr=cube,
                axes=["time", "y", "x"],
                nodata=fv,
                source_name="NOAA GOES-18 AWS Open Data ABI-L2-RRQPEF (36 x 10-min, 2024-06-28 15:00-20:50Z)",
                source_url=GOES18_BASE + GOES18_RRQPE_KEYS[0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description="3D 6-hour (36 x 10-min) sparse-zero precipitation time series (uint16, ~75% exact 0 dry air + convective rain cores).",
                regime_tags=["3d", "uint16", "sparse_zero", "circular_limb_nodata", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


SENTINEL2_COG_ROOT = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
SENTINEL2_SCENES: List[str] = PINNED_SOURCES["sentinel2_34vfm_scenes"]
SENTINEL2_BANDS = ["B02", "B03", "B04", "B08"]


def build_sentinel2_uint16(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # 10980x10980 with 1024x1024 tiles -> 11x11 tiles; tile (1, 7) = index 18 is land/vegetation (strong B04->B08 red edge).
    tile_index = 1 * 11 + 7
    side = 256 if full else 128
    jobs = [(ti, bi, f"{SENTINEL2_COG_ROOT}{scene}/{band}.tif") for ti, scene in enumerate(SENTINEL2_SCENES) for bi, band in enumerate(SENTINEL2_BANDS)]

    def fetch_one(job: Tuple[int, int, str]) -> Tuple[int, int, np.ndarray]:
        ti, bi, url = job
        tile, _ = read_cog_tile(url, tile_index, timeout=ctx.timeout)
        return ti, bi, tile[:side, :side]

    cube = np.empty((len(SENTINEL2_SCENES), len(SENTINEL2_BANDS), side, side), dtype=np.uint16)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for ti, bi, sub in pool.map(fetch_one, jobs):
            cube[ti, bi] = sub
    return [
        save_sample_array(
            ctx,
            name="sentinel2_l2a_4d",
            arr=cube,
            axes=["time", "band", "y", "x"],
            nodata=0,
            source_name="Element84 Sentinel-2 L2A COGs (AWS Open Data, Tile 34VFM, 32 dates May-Jul 2024)",
            source_url=f"{SENTINEL2_COG_ROOT}{SENTINEL2_SCENES[0]}/B02.tif",
            license_or_origin="Copernicus Sentinel Data (Open Access)",
            description="4D 32-date 10m multispectral time series (B02,B03,B04,B08) in native uint16 via COG HTTP Range reads.",
            regime_tags=["4d", "uint16", "multispectral", "heterogeneous_bands", "time_series"],
        )
    ]


NOAA_SSH_ERDDAP_URL = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.nc?"
    "sla[(2024-05-01T00:00:00Z):1:(2024-07-03T00:00:00Z)][(24.0):1:(40.0)][(-82.0):1:(-50.0)]"
)


def build_noaa_ssh(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_nc = ctx.raw_dir / "nesdisSSH1day_20240501_20240703.nc"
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
                source_name="NOAA CoastWatch ERDDAP Multi-Satellite Altimetry SLA (nesdisSSH1day, 64 days May-Jul 2024)",
                source_url=NOAA_SSH_ERDDAP_URL,
                license_or_origin="NOAA CoastWatch / NESDIS Public Domain",
                description="3D 64-day satellite altimetry sea-level anomaly time series in float64 with Western Atlantic coastal NaN mask.",
                regime_tags=["3d", "float64", "zero_crossing", "coastal_nodata", "altimetry", "time_series"],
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


GOES18_RADM_KEYS: Dict[str, List[str]] = PINNED_SOURCES["goes18_radm_keys"]


def build_goes18_radm_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    bands = list(GOES18_RADM_KEYS.keys())
    n_t = len(GOES18_RADM_KEYS[bands[0]])
    side = 256 if full else 128
    c0 = (500 - side) // 2
    tasks = [
        (ti, bi, key, ctx.raw_dir / "goes18_radm" / key.split("/")[-1])
        for bi, band in enumerate(bands)
        for ti, key in enumerate(GOES18_RADM_KEYS[band])
    ]
    raw_files = [t[3] for t in tasks]
    cube = np.empty((n_t, len(bands), side, side), dtype=np.int16)
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(lambda t: download_to_file(GOES18_BASE + t[2], t[3], timeout=ctx.timeout), tasks))
        for ti, bi, _key, p in tasks:
            ds = netCDF4.Dataset(p)
            ds.set_auto_maskandscale(False)
            arr = np.asarray(ds.variables["Rad"][:], dtype=np.int16)
            ds.close()
            cube[ti, bi] = arr[c0 : c0 + side, c0 : c0 + side]
        return [
            save_sample_array(
                ctx,
                name="goes18_abi_radm_4d",
                arr=cube,
                axes=["time", "band", "y", "x"],
                nodata=4095,
                source_name=f"NOAA GOES-18 AWS Open Data ABI-L1b-RadM1 ({n_t} min x {len(bands)} IR bands, 2024-06-28 18:00-18:47Z)",
                source_url=GOES18_BASE + GOES18_RADM_KEYS["C13"][0],
                license_or_origin="NOAA Public Domain (AWS Open Data)",
                description=f"4D {n_t}-minute geostationary mesoscale IR time series ({','.join(bands)}) in 12/14-bit int16 counts.",
                regime_tags=["4d", "int16", "12bit_counts", "geostationary", "spatiotemporal", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


HLS_PC_ITEM_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/hls2-s30/items/"
HLS_PC_SAS_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/hls2-s30"
HLS_BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
HLS_T35VLG_ITEMS: List[str] = PINNED_SOURCES["hls_t35vlg_items"]


def _fetch_pc_items(item_base: str, item_ids: Sequence[str], *, timeout: float) -> List[Dict[str, Any]]:
    def get_one(iid: str) -> Dict[str, Any]:
        return json.loads(http_request(item_base + iid, timeout=timeout))

    with ThreadPoolExecutor(max_workers=10) as pool:
        return list(pool.map(get_one, item_ids))


def build_hls_s30_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    feats = _fetch_pc_items(HLS_PC_ITEM_BASE, HLS_T35VLG_ITEMS, timeout=ctx.timeout)
    sas_token = json.loads(http_request(HLS_PC_SAS_TOKEN, timeout=ctx.timeout))["token"]
    # Tile 4 (row 0, col 4 of 15x15 256x256 COG grid) is strictly interior and cuts diagonally across the orbit swath edge (-9999).
    side = 256 if full else 128

    def fetch_window(href: str) -> np.ndarray:
        tile, _ = read_cog_tile(f"{href}?{sas_token}", 4, timeout=ctx.timeout)
        return tile if full else tile[:128, 128:]

    refl = np.empty((len(feats), len(HLS_BANDS), side, side), dtype=np.int16)
    fmask = np.empty((len(feats), side, side), dtype=np.uint8)
    band_jobs = [(ti, bi, feat["assets"][band]["href"]) for ti, feat in enumerate(feats) for bi, band in enumerate(HLS_BANDS)]
    fmask_jobs = [(ti, feat["assets"]["Fmask"]["href"]) for ti, feat in enumerate(feats)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        band_results = list(pool.map(lambda j: (j[0], j[1], fetch_window(j[2])), band_jobs))
        fmask_results = list(pool.map(lambda j: (j[0], fetch_window(j[1])), fmask_jobs))
    for ti, bi, tile in band_results:
        refl[ti, bi] = tile.astype(np.int16, copy=False)
    for ti, tile in fmask_results:
        fmask[ti] = tile.astype(np.uint8, copy=False)

    return [
        save_sample_array(
            ctx,
            name="hls_s30_ard_4d",
            arr=refl,
            axes=["time", "band", "y", "x"],
            nodata=-9999,
            source_name=f"NASA HLS S30 v2.0 via Microsoft Planetary Computer (MGRS T35VLG, {len(feats)} dates Apr-Jul 2024)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description=f"4D {len(feats)}-date multispectral ARD time series ({','.join(HLS_BANDS)}) in int16 with diagonal -9999 swath edges.",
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
            description=f"3D {len(feats)}-date uint8 cloud/shadow/water/swath QA bitmask companion to hls_s30_ard_4d (nodata=255).",
            regime_tags=["3d", "uint8", "bitmask", "swath_edge_nodata", "time_series"],
        ),
    ]


HLS_SITS_BANDS = ["B02", "B03", "B04", "B8A"]
HLS_T29SQB_SITS_ITEMS: List[str] = PINNED_SOURCES["hls_t29sqb_sits_items"]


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
    with ThreadPoolExecutor(max_workers=12) as pool:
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
            source_name=f"NASA HLS S30 v2.0 Seasonal SITS via Planetary Computer (MGRS T29SQB, {len(feats)} dates Aug 2023-Aug 2024)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description=f"4D {len(feats)}-date (full annual cycle) all-weather Satellite Image Time Series (B02,B03,B04,B8A) in int16.",
            regime_tags=["4d", "int16", "sits", "multispectral", "spatiotemporal", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="hls_s30_sits_clear_4d",
            arr=clear_cube,
            axes=["time", "band", "y", "x"],
            nodata=-9999,
            source_name=f"NASA HLS S30 v2.0 Cloud-Masked Seasonal SITS via Planetary Computer (MGRS T29SQB, {len(feats)} dates)",
            source_url="https://planetarycomputer.microsoft.com/dataset/hls2-s30",
            license_or_origin="NASA / USGS / ESA Public Data (via Planetary Computer)",
            description=f"4D {len(feats)}-date Fmask cloud/shadow-masked SITS (int16, dynamic 3D cloud-hole -9999 + annual crop phenology).",
            regime_tags=["4d", "int16", "sits", "dynamic_cloud_nodata", "spatiotemporal", "time_series"],
        ),
    ]


S1_PC_ITEM_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/"
S1_PC_SAS_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
S1_RTC_ITEMS: List[str] = PINNED_SOURCES["sentinel1_rtc_orb80_items"]
S1_POLS = ["vv", "vh"]
# Fixed EPSG:32635 ground origin so all 32 repeat-pass scenes align pixel-for-pixel across time.
S1_TARGET_UTM_X = 400000.0
S1_TARGET_UTM_Y = 6680000.0


def build_sentinel1_rtc_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    feats = _fetch_pc_items(S1_PC_ITEM_BASE, S1_RTC_ITEMS, timeout=ctx.timeout)
    sas_token = json.loads(http_request(S1_PC_SAS_TOKEN, timeout=ctx.timeout))["token"]
    side = 256 if full else 128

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

    with ThreadPoolExecutor(max_workers=10) as pool:
        for ti, pi, win in pool.map(fetch_one, jobs):
            cube[ti, pi] = win.astype(np.float32, copy=False)

    return [
        save_sample_array(
            ctx,
            name="sentinel1_rtc_4d",
            arr=cube,
            axes=["time", "pol", "y", "x"],
            nodata="NaN",
            source_name=f"Copernicus Sentinel-1 RTC (Orbit 80, {len(feats)} x 12-day passes Aug 2023-Sep 2024, Planetary Computer)",
            source_url="https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc",
            license_or_origin="Copernicus Sentinel-1 Open Data (via Planetary Computer)",
            description=f"4D {len(feats)}-pass UTM-aligned dual-pol (VV, VH) SAR RTC backscatter time series (float32, speckle vs temporal stability).",
            regime_tags=["4d", "float32", "sar_speckle", "high_entropy", "time_series"],
        )
    ]


CRIS_FS_BASE = "https://noaa-nesdis-n20-pds.s3.amazonaws.com/"
CRIS_FS_KEYS: List[str] = PINNED_SOURCES["cris_fs_keys"]


def build_cris_fs_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    tasks = [(i, key, ctx.raw_dir / "cris_fs" / key.split("/")[-1]) for i, key in enumerate(CRIS_FS_KEYS)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda t: download_to_file(CRIS_FS_BASE + t[1], t[2], timeout=max(ctx.timeout, 90.0)), tasks))
        lw_list, sw_list, lw_nedn_list, sw_nedn_list = [], [], [], []
        for _i, _key, p in tasks:
            if netCDF4 is not None:
                ds = netCDF4.Dataset(p)
                grp = ds.groups["All_Data"].groups["CrIS-FS-SDR_All"]
                lw_list.append(np.asarray(grp.variables["ES_RealLW"][:], dtype=np.float32))
                sw_list.append(np.asarray(grp.variables["ES_RealSW"][:], dtype=np.float32))
                lw_nedn_list.append(np.asarray(grp.variables["ES_NEdNLW"][:], dtype=np.float32))
                sw_nedn_list.append(np.asarray(grp.variables["ES_NEdNSW"][:], dtype=np.float32))
                ds.close()
            elif h5py is not None:
                with h5py.File(p, "r") as f:
                    grp = f["All_Data/CrIS-FS-SDR_All"]
                    lw_list.append(np.asarray(grp["ES_RealLW"][:], dtype=np.float32))
                    sw_list.append(np.asarray(grp["ES_RealSW"][:], dtype=np.float32))
                    lw_nedn_list.append(np.asarray(grp["ES_NEdNLW"][:], dtype=np.float32))
                    sw_nedn_list.append(np.asarray(grp["ES_NEdNSW"][:], dtype=np.float32))
            else:
                raise RuntimeError("Reading CrIS NetCDF4 requires `netCDF4` or `h5py`.")
        lwir = np.concatenate(lw_list, axis=0)  # (16, 30, 9, 717)
        swir = np.concatenate(sw_list, axis=0)  # (16, 30, 9, 637)
        lw_nedn = np.concatenate(lw_nedn_list, axis=0)
        sw_nedn = np.concatenate(sw_nedn_list, axis=0)
        lw_nedn = np.where((lw_nedn > 0) & (lw_nedn < 1e3) & np.isfinite(lw_nedn), lw_nedn, np.float32(np.nan))
        sw_nedn = np.where((sw_nedn > 0) & (sw_nedn < 1e3) & np.isfinite(sw_nedn), sw_nedn, np.float32(np.nan))

        lw_se = build_companion_standard_error(
            ctx.out_dir,
            name="cris_fs_lwir_4d",
            data_arr=lwir,
            nodata=None,
            sigma_arr=lw_nedn,
            method="Official in-file NOAA-20 CrIS Noise-Equivalent Differential Radiance (`ES_NEdNLW`, 4D per scan/FOR/FOV/channel).",
            units_note="mW/(m^2 sr cm^-1)",
            fill_missing_valid_with_median=True,
        )
        sw_se = build_companion_standard_error(
            ctx.out_dir,
            name="cris_fs_swir_4d",
            data_arr=swir,
            nodata=None,
            sigma_arr=sw_nedn,
            method="Official in-file NOAA-20 CrIS Noise-Equivalent Differential Radiance (`ES_NEdNSW`, 4D per scan/FOR/FOV/channel).",
            units_note="mW/(m^2 sr cm^-1)",
            fill_missing_valid_with_median=True,
        )
        return [
            save_sample_array(
                ctx,
                name="cris_fs_lwir_4d",
                arr=lwir,
                axes=["scan", "for", "fov", "channel"],
                nodata=None,
                source_name="NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 4 consecutive granules / 16 scans, 2024-07-01)",
                source_url=CRIS_FS_BASE + CRIS_FS_KEYS[0],
                license_or_origin="NOAA JPSS Public Domain (AWS Open Data)",
                description="4D hyperspectral LWIR sounder radiances (16 scans x 30 FOR x 9 FOV x 717 ch, strictly positive float32).",
                regime_tags=["4d", "float32", "positive_only", "hyperspectral_ir", "no_nodata", "time_series", "native_sigma"],
                standard_error=lw_se,
            ),
            save_sample_array(
                ctx,
                name="cris_fs_swir_4d",
                arr=swir,
                axes=["scan", "for", "fov", "channel"],
                nodata=None,
                source_name="NOAA-20 JPSS CrIS-FS-SDR (AWS Open Data, 4 consecutive granules / 16 scans, 2024-07-01)",
                source_url=CRIS_FS_BASE + CRIS_FS_KEYS[0],
                license_or_origin="NOAA JPSS Public Domain (AWS Open Data)",
                description="4D hyperspectral SWIR sounder radiances (16 scans x 30 FOR x 9 FOV x 637 ch, zero-crossing float32).",
                regime_tags=["4d", "float32", "zero_crossing", "hyperspectral_ir", "no_nodata", "time_series", "native_sigma"],
                standard_error=sw_se,
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


TROPOMI_CO_URL = (
    "https://meeo-s5p.s3.eu-central-1.amazonaws.com/NRTI/L2__CO____/2024/07/01/"
    "S5P_NRTI_L2__CO_____20240701T120024_20240701T120524_34803_03_020600_20240701T124429.nc"
)


def build_tropomi_co(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    cached_tr = Path("tmp/aux_errors/tropomi_co_raw.nc")
    if not ctx.force and cached_tr.exists() and cached_tr.stat().st_size > 0:
        raw_nc = cached_tr
        cleanup_tr = False
    else:
        raw_nc = ctx.raw_dir / "S5P_NRTI_L2__CO_____20240701T120024.nc"
        download_to_file(TROPOMI_CO_URL, raw_nc, timeout=max(ctx.timeout, 90.0))
        cleanup_tr = True
    try:
        if netCDF4 is not None:
            ds = netCDF4.Dataset(raw_nc)
            prod = ds.groups["PRODUCT"]
            co_v = prod.variables["carbonmonoxide_total_column"][:]
            co = np.asarray(co_v.filled(np.nan) if np.ma.isMaskedArray(co_v) else co_v, dtype=np.float32).squeeze(0)
            prec_v = prod.variables["carbonmonoxide_total_column_precision"][:]
            co_prec = np.asarray(prec_v.filled(np.nan) if np.ma.isMaskedArray(prec_v) else prec_v, dtype=np.float32).squeeze(0)
            qa_v = prod.variables["qa_value"][:]
            qa = np.asarray(qa_v.filled(0.0) if np.ma.isMaskedArray(qa_v) else qa_v, dtype=np.float32).squeeze(0)
            ak_v = prod.groups["SUPPORT_DATA"].groups["DETAILED_RESULTS"].variables["column_averaging_kernel"][:]
            ak = np.asarray(ak_v.filled(np.nan) if np.ma.isMaskedArray(ak_v) else ak_v, dtype=np.float32).squeeze(0)
            ds.close()
        elif h5py is not None:
            with h5py.File(raw_nc, "r") as f:
                def _rd_tr(path_s: str, fill_default: float = np.nan) -> np.ndarray:
                    dset = f[path_s]
                    arr_v = np.asarray(dset[:], dtype=np.float32)
                    fv = float(np.asarray(dset.attrs.get("_FillValue", 9.96921e36)).ravel()[0])
                    sf = float(np.asarray(dset.attrs.get("scale_factor", 1.0)).ravel()[0])
                    ao = float(np.asarray(dset.attrs.get("add_offset", 0.0)).ravel()[0])
                    bad = (arr_v >= fv * 0.5) | ~np.isfinite(arr_v)
                    out_v = arr_v * np.float32(sf) + np.float32(ao)
                    return np.where(bad, np.float32(fill_default), out_v)
                co = _rd_tr("PRODUCT/carbonmonoxide_total_column").squeeze(0)
                co_prec = _rd_tr("PRODUCT/carbonmonoxide_total_column_precision").squeeze(0)
                qa = _rd_tr("PRODUCT/qa_value", fill_default=0.0).squeeze(0)
                ak = _rd_tr("PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/column_averaging_kernel").squeeze(0)
        else:
            raise RuntimeError("Reading TROPOMI NetCDF4 requires `netCDF4` or `h5py`.")

        co_qa = np.where(qa >= 0.5, co, np.float32(np.nan))
        if not full:
            ak = ak[122:250, :, :]  # (128, 215, 50)

        co_se = build_companion_standard_error(
            ctx.out_dir,
            name="tropomi_co_2d",
            data_arr=co,
            nodata="NaN",
            sigma_arr=co_prec,
            method="Official in-file Sentinel-5P `PRODUCT/carbonmonoxide_total_column_precision` (CF `standard_error`).",
            units_note="mol/m^2",
            fill_missing_valid_with_median=True,
        )
        co_qa_se = build_companion_standard_error(
            ctx.out_dir,
            name="tropomi_co_qa_2d",
            data_arr=co_qa,
            nodata="NaN",
            sigma_arr=co_prec,
            method="Official in-file Sentinel-5P `PRODUCT/carbonmonoxide_total_column_precision` restricted to `qa_value >= 0.5`.",
            units_note="mol/m^2",
            fill_missing_valid_with_median=True,
        )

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
                regime_tags=["2d", "float32", "peppered_nodata", "trace_gas", "native_sigma"],
                standard_error=co_se,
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
                regime_tags=["2d", "float32", "peppered_nodata", "heavy_speckle", "trace_gas", "native_sigma"],
                standard_error=co_qa_se,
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
        if cleanup_tr:
            maybe_cleanup_raw(ctx, [raw_nc])


CMIP6_OCEAN_BASE = (
    "https://cmip6-pds.s3.us-west-2.amazonaws.com/"
    "CMIP6/CMIP/NASA-GISS/GISS-E2-1-G/historical/r1i1p1f1/Omon/thetao/gn/v20180827/thetao"
)


def build_cmip6_ocean_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # Each chunk holds 6 months; 6 chunks -> 36 consecutive months (3 full seasonal cycles).
    n_chunks = 6

    def fetch_chunk(ci: int) -> np.ndarray:
        raw = http_request(f"{CMIP6_OCEAN_BASE}/{ci}.0.0.0", timeout=max(ctx.timeout, 90.0))
        arr = np.frombuffer(blosc_lz4_decompress(raw), dtype="<f4").reshape(6, 40, 180, 288)
        sub = arr if full else arr[:, :, 92:124, 176:224]  # (6, 40, 32, 48) North Atlantic shelf->abyss
        return np.where(np.abs(sub) > 1e10, np.float32(np.nan), sub)

    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(fetch_chunk, range(n_chunks)))
    out = np.concatenate(parts, axis=0)  # (36, 40, 32, 48)
    groomed = bitround_float32(out, keepbits=11)  # 12 trailing zero mantissa bits (min_tz = 12)
    return [
        save_sample_array(
            ctx,
            name="cmip6_ocean_thetao_4d",
            arr=out,
            axes=["time", "depth", "lat", "lon"],
            nodata="NaN",
            source_name="CMIP6 NASA-GISS GISS-E2-1-G Ocean Potential Temperature (36 months, AWS Open Data cmip6-pds)",
            source_url=f"{CMIP6_OCEAN_BASE}/0.0.0.0",
            license_or_origin="CMIP6 CC BY 4.0 (AWS Open Data)",
            description="4D 36-month (3-year) ocean potential temperature (float32, zero-crossing) with depth-varying bathymetry NaNs.",
            regime_tags=["4d", "float32", "zero_crossing", "bathymetry_nodata", "time_series"],
        ),
        save_sample_array(
            ctx,
            name="cmip6_ocean_thetao_bitround_4d",
            arr=groomed,
            axes=["time", "depth", "lat", "lon"],
            nodata="NaN",
            source_name="CMIP6 NASA-GISS GISS-E2-1-G Ocean Temperature BitRound(keepbits=11) (36 months)",
            source_url=f"{CMIP6_OCEAN_BASE}/0.0.0.0",
            license_or_origin="CMIP6 CC BY 4.0 (derived via IEEE-754 half-to-even BitRound)",
            description="Bit-groomed (keepbits=11, min_tz=12) 36-month companion to cmip6_ocean_thetao_4d for trailing-zero stripping tests.",
            regime_tags=["4d", "float32", "bit_groomed", "trailing_zeros", "bathymetry_nodata", "time_series"],
        ),
    ]


TESSERA_BASE = "https://data.source.coop/tessera/tessera/npy/v1"
TESSERA_GRID = "grid_0.15_52.25"  # Cambridge, UK (10m pixel-level 128-D embeddings)
TESSERA_YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]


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


TESSERA_V2_BASE = "https://data.source.coop/tessera/tessera/npy/v2-2B-L~beta1"
TESSERA_V2_YEARS = [2021, 2022, 2023, 2024]
TESSERA_V2_SIGMA_OBS = 0.0912  # Split-half Sentinel-1/2 revisit uncertainty on Cambridge UK (`grid_0.15_52.25`)


def build_tessera_v2_matryoshka_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    row_start = 400
    n_rows = 128 if full else 64
    col_start = 200
    n_cols = 128 if full else 64

    def fetch_v2_year(year: int) -> Tuple[np.ndarray, np.ndarray]:
        u_emb = f"{TESSERA_V2_BASE}/{year}/{TESSERA_GRID}/{TESSERA_GRID}.npy"
        u_scl = f"{TESSERA_V2_BASE}/{year}/{TESSERA_GRID}/{TESSERA_GRID}_scales.npy"
        emb_slab = read_npy_row_slab(u_emb, row_start, n_rows, timeout=max(ctx.timeout, 90.0))
        scl_slab = read_npy_row_slab(u_scl, row_start, n_rows, timeout=ctx.timeout)
        return (
            emb_slab[:, col_start : col_start + n_cols, :].astype(np.int8, copy=False),
            scl_slab[:, col_start : col_start + n_cols].astype(np.float32, copy=False),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_v2_year, TESSERA_V2_YEARS))

    # Store in ADR-031 v2 Zarr v3 band-first order `[year, band, y, x]` so Matryoshka prefixes
    # `band[0:K]` (`K in {4, 16, 32, 64, 128}`) are contiguous leading slices along axis 1.
    emb_yxc = np.stack([r[0] for r in results], axis=0)  # (T, Y, X, 128) int8
    scl_yx = np.stack([r[1] for r in results], axis=0)   # (T, Y, X) float32
    valid_px = np.isfinite(scl_yx) & (scl_yx > 0.0)

    emb_int8 = np.ascontiguousarray(np.transpose(emb_yxc, (0, 3, 1, 2)))  # (T, 128, Y, X) int8
    f32_raw = emb_yxc.astype(np.float32) * scl_yx[..., None]
    f32_raw = np.where(valid_px[..., None], f32_raw, np.float32(np.nan))
    emb_f32 = np.ascontiguousarray(np.transpose(f32_raw, (0, 3, 1, 2)))   # (T, 128, Y, X) float32

    med_scale = float(np.median(scl_yx[valid_px]))
    se_f32 = build_matryoshka_standard_error(
        ctx.out_dir,
        name="tessera_v2_matryoshka_4d",
        data_arr=emb_f32,
        f32_band_first=emb_f32,
        nodata="NaN",
        sigma_obs=TESSERA_V2_SIGMA_OBS,
        prefix_depths=(4, 16, 32, 64, 128),
        unit_scale=1.0,
        units_note="LayerNorm(128) float32 Matryoshka embedding units",
    )
    se_int8 = build_matryoshka_standard_error(
        ctx.out_dir,
        name="tessera_v2_matryoshka_int8_4d",
        data_arr=emb_int8,
        f32_band_first=emb_f32,
        nodata=None,
        sigma_obs=TESSERA_V2_SIGMA_OBS,
        prefix_depths=(4, 16, 32, 64, 128),
        unit_scale=med_scale,
        units_note=f"quantized int8 Matryoshka codes (median scale = {med_scale:.5f})",
    )

    return [
        save_sample_array(
            ctx,
            name="tessera_v2_matryoshka_4d",
            arr=emb_f32,
            axes=["year", "band", "y", "x"],
            nodata="NaN",
            source_name=(
                f"TESSERA v2 Large (`TESSERA-V-2.0-2B-L`) Matryoshka Embeddings "
                f"({TESSERA_GRID}, {TESSERA_V2_YEARS[0]}-{TESSERA_V2_YEARS[-1]}, Source Cooperative)"
            ),
            source_url=f"{TESSERA_V2_BASE}/{TESSERA_V2_YEARS[-1]}/{TESSERA_GRID}/{TESSERA_GRID}.npy",
            license_or_origin="CC0-1.0 Public Domain (University of Cambridge / geotessera)",
            description=(
                "4D annual 10m TESSERA v2 Matryoshka float32 embeddings (`[year, band, y, x]`, "
                "nested prefixes K in {4, 16, 32, 64, 128}) paired with RMS-preserving Matryoshka-weighted sigma map."
            ),
            regime_tags=["4d", "float32", "embeddings", "matryoshka_hierarchy", "heteroscedastic_sigma", "time_series"],
            standard_error=se_f32,
        ),
        save_sample_array(
            ctx,
            name="tessera_v2_matryoshka_int8_4d",
            arr=emb_int8,
            axes=["year", "band", "y", "x"],
            nodata=None,
            source_name=(
                f"TESSERA v2 Large (`TESSERA-V-2.0-2B-L`) Quantized int8 Matryoshka Codes "
                f"({TESSERA_GRID}, {TESSERA_V2_YEARS[0]}-{TESSERA_V2_YEARS[-1]}, Source Cooperative)"
            ),
            source_url=f"{TESSERA_V2_BASE}/{TESSERA_V2_YEARS[-1]}/{TESSERA_GRID}/{TESSERA_GRID}.npy",
            license_or_origin="CC0-1.0 Public Domain (University of Cambridge / geotessera)",
            description=(
                "4D annual 10m TESSERA v2 ADR-031 int8 Matryoshka codes (`[year, band, y, x]`) "
                "paired with Matryoshka-weighted int8 sigma map (mixed lossless inner prefixes + graded outer shells)."
            ),
            regime_tags=["4d", "int8", "embeddings", "matryoshka_hierarchy", "heteroscedastic_sigma", "time_series"],
            standard_error=se_int8,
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
            bold = bold[:, 16:48, 8:56, :]  # All 121 TRs x (32, 48, 40) center brain crop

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
                description="4D functional BOLD brain MRI volume time series (all 121 TRs x 32x48x40, int16, rho_t=0.999).",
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
    # Concatenate 32 consecutive 6-hourly lead times (8 days) into a 5D tensor with a long lead_time axis.
    n_leads = 48 if full else 32
    n_members = 24 if full else 8

    def fetch_lead(lead: int) -> np.ndarray:
        url = f"{WB2_IFS_ENS_BASE}/0.0.{lead}.0.0"
        raw = http_request(url, timeout=ctx.timeout)
        arr = np.frombuffer(blosc_lz4_decompress(raw), dtype="<f4").reshape(4, 50, 1, 64, 32)
        return arr[:, :n_members, :, :, :]

    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(fetch_lead, range(n_leads)))
    tensor = np.concatenate(chunks, axis=2)  # (init_time=4, member=8|24, lead_time=32|48, lon=64, lat=32)
    return [
        save_sample_array(
            ctx,
            name="wb2_ifs_ens_5d",
            arr=tensor,
            axes=["init_time", "member", "lead_time", "lon", "lat"],
            nodata="NaN",
            source_name=f"Google Cloud WeatherBench2 ECMWF IFS Ensemble (10m_u_component_of_wind, {n_leads} x 6h leads)",
            source_url=f"{WB2_IFS_ENS_BASE}/0.0.0.0.0",
            license_or_origin="ECMWF / WeatherBench2 CC BY 4.0 (Google Cloud Public Data)",
            description=f"5D ensemble forecast tensor (init=4, member={n_members}, lead={n_leads} x 6h, lon=64, lat=32) in zero-crossing float32.",
            regime_tags=["5d", "float32", "zero_crossing", "ensemble_forecast", "no_nodata", "time_series"],
        )
    ]


UMBRA_SAR_SLC_SRC = PINNED_SOURCES["umbra_sar_slc"]
COMPLEX_MRI_SRC = PINNED_SOURCES["complex_mri"]


def build_umbra_sar_slc(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    bucket = UMBRA_SAR_SLC_SRC["bucket"]
    key = UMBRA_SAR_SLC_SRC["key"]
    ncols = int(UMBRA_SAR_SLC_SRC["num_cols"])
    data_offset = int(UMBRA_SAR_SLC_SRC["data_offset"])
    r0 = int(UMBRA_SAR_SLC_SRC["row_start"])
    nr = 1024 if full else int(UMBRA_SAR_SLC_SRC["row_count"])
    c0 = int(UMBRA_SAR_SLC_SRC["col_start"])
    nc = 2048 if full else int(UMBRA_SAR_SLC_SRC["col_count"])

    url = f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key, safe='/')}"
    start = data_offset + r0 * ncols * 8
    end = start + nr * ncols * 8 - 1
    raw = http_request(url, headers={"Range": f"bytes={start}-{end}"}, timeout=max(ctx.timeout, 120.0))
    slc = np.frombuffer(raw, dtype=">c8").reshape(nr, ncols)[:, c0 : c0 + nc].astype("<c8")

    return [
        save_sample_array(
            ctx,
            name="umbra_sar_slc_2d",
            arr=slc,
            axes=["azimuth", "range"],
            nodata="NaN",
            source_name="Umbra Open Data X-band Spotlight SAR SICD (Melbourne, Australia, VV, AWS Open Data)",
            source_url=url,
            license_or_origin="CC BY 4.0 (Umbra Space Open Data)",
            description=(
                f"2D X-band Spotlight SAR Single-Look Complex ({nr}x{nc}, native RE32F_IM32F complex64): "
                "coherent speckled radar with urban point scatterers spanning 5+ decades and non-zero carrier phase offset."
            ),
            regime_tags=["2d", "complex64", "sar", "slc", "speckle", "complex_valued"],
        )
    ]


def build_complex_mri(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    kspace_url = COMPLEX_MRI_SRC["zenodo_kspace_url"]
    mag_url = COMPLEX_MRI_SRC["openneuro_t2star_mag_url"]
    phase_url = COMPLEX_MRI_SRC["openneuro_t2star_phase_url"]

    raw_kspace = ctx.raw_dir / "zenodo_19086853_demo_breast_data.h5"
    raw_mag = ctx.raw_dir / "openneuro_ds003990_sub01_ses01_part-mag_T2starw.nii.gz"
    raw_phase = ctx.raw_dir / "openneuro_ds003990_sub01_ses01_part-phase_T2starw.nii.gz"
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(download_to_file, kspace_url, raw_kspace, timeout=max(ctx.timeout, 180.0))
            f2 = pool.submit(download_to_file, mag_url, raw_mag, timeout=max(ctx.timeout, 120.0))
            f3 = pool.submit(download_to_file, phase_url, raw_phase, timeout=max(ctx.timeout, 120.0))
            f1.result()
            f2.result()
            f3.result()

        with netCDF4.Dataset(raw_kspace, "r") as ds:
            ks_raw = ds.variables["kspace"][:]
            ks_full = (ks_raw["r"] + 1j * ks_raw["i"]).reshape(24, 320, 532)
        if full:
            ks = ks_full.astype("<c16", copy=False)
        else:
            n_coils = int(COMPLEX_MRI_SRC["kspace_coils"])
            l0 = int(COMPLEX_MRI_SRC["kspace_line_start"])
            l1 = int(COMPLEX_MRI_SRC["kspace_line_end"])
            ks = ks_full[:n_coils, :, l0:l1].astype("<c16", copy=False)

        mag = read_nifti_gz(raw_mag).astype(np.float32, copy=False)  # (28, 768, 768)
        phase = read_nifti_gz(raw_phase).astype(np.float32, copy=False)
        if not full:
            y0, y1, x0, x1 = [int(v) for v in COMPLEX_MRI_SRC["t2star_crop"]]
            mag = mag[:, y0:y1, x0:x1]
            phase = phase[:, y0:y1, x0:x1]
        # Combine native magnitude and radians phase into spatial-domain complex64 MRI volume.
        phase_f64 = phase.astype(np.float64)
        t2star_complex = (mag.astype(np.float64) * np.exp(1j * phase_f64)).astype("<c8")

        return [
            save_sample_array(
                ctx,
                name="mri_kspace_complex_3d",
                arr=ks,
                axes=["coil", "kx", "ky_line"],
                nodata="NaN",
                source_name="Zenodo 19086853 Multi-Coil Free-Breathing Breast MRI k-space (Isaieva et al., MRM 2023)",
                source_url=kspace_url,
                license_or_origin="CC BY 4.0 (Zenodo)",
                description=(
                    f"3D raw multi-coil MRI k-space ({ks.shape[0]}x{ks.shape[1]}x{ks.shape[2]}, native complex128): "
                    "centered on k=0 DC peak with strong cross-component linear phase rotation (angle ~107 deg along kx)."
                ),
                regime_tags=["3d", "complex128", "medical_imaging", "mri", "kspace", "complex_valued"],
            ),
            save_sample_array(
                ctx,
                name="openneuro_mri_t2star_complex_3d",
                arr=t2star_complex,
                axes=["z", "y", "x"],
                nodata="NaN",
                source_name="OpenNeuro ds003990 sub-01 7T T2*w Complex Brain MRI (part-mag + part-phase, AWS Open Data)",
                source_url=mag_url,
                license_or_origin="CC0 (OpenNeuro)",
                description=(
                    f"3D 7-Tesla T2*-weighted spatial-domain complex brain MRI ({t2star_complex.shape[0]}x"
                    f"{t2star_complex.shape[1]}x{t2star_complex.shape[2]}, complex64): smooth anatomical magnitude, "
                    "susceptibility phase wraps, and ~6% exact 0+0j air background."
                ),
                regime_tags=["3d", "complex64", "medical_imaging", "mri", "spatial_complex", "complex_valued"],
            ),
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_kspace, raw_mag, raw_phase])


ASTRO_SRC = PINNED_SOURCES["astrophysics"]


def build_ligo_gwosc(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = ASTRO_SRC["ligo_gw150914_h1_url"]
    raw_h5 = ctx.raw_dir / "H-H1_GWOSC_16KHZ_R1-1126259447-32.hdf5"
    download_to_file(url, raw_h5, timeout=max(ctx.timeout, 90.0))
    try:
        with netCDF4.Dataset(raw_h5, "r") as ds:
            strain = np.ma.filled(ds.groups["strain"].variables["Strain"][:], np.nan).astype("<f8", copy=False)
        return [
            save_sample_array(
                ctx,
                name="ligo_gw150914_strain_1d",
                arr=strain,
                axes=["time"],
                nodata=None,
                source_name="LIGO/Virgo GWOSC GW150914 Hanford H1 16 kHz Strain (GWTC-1 v3)",
                source_url=url,
                license_or_origin="CC BY 4.0 (Gravitational Wave Open Science Center)",
                description=(
                    f"1D 32-second 16,384 Hz LIGO Hanford gravitational-wave strain ({strain.shape[0]} float64 samples) "
                    "around binary black hole merger GW150914: steep colored seismic noise wall, 60 Hz power harmonics, "
                    "and suspension violin-mode spectral lines."
                ),
                regime_tags=["1d", "float64", "astrophysics", "gravitational_waves", "zero_crossing", "time_series"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_h5])


def build_wmap_healpix(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = ASTRO_SRC["wmap_9yr_w_url"]
    off = int(ASTRO_SRC["wmap_table_offset"])
    npix = int(ASTRO_SRC["wmap_full_pixels"] if full else ASTRO_SRC["wmap_default_pixels"])
    raw = http_request(
        url,
        headers={"Range": f"bytes={off}-{off + npix * 8 - 1}"},
        timeout=max(ctx.timeout, 120.0),
    )
    tbl = np.frombuffer(raw, dtype=[("T", ">f4"), ("N_OBS", ">f4")])
    temp_mk = np.ascontiguousarray(tbl["T"], dtype="<f4")
    n_obs = np.ascontiguousarray(tbl["N_OBS"], dtype="<f4")
    # Official WMAP DR5 W-band white-noise radiometer sensitivity: sigma_0 = 6.549 mK / sqrt(N_OBS).
    wmap_sigma = np.where((n_obs > 0) & np.isfinite(n_obs), np.float32(6.549) / np.sqrt(np.maximum(n_obs, np.float32(1e-12))), np.float32(np.nan))
    wmap_se = build_companion_standard_error(
        ctx.out_dir,
        name="wmap_cmb_healpix_1d",
        data_arr=temp_mk,
        nodata="NaN",
        sigma_arr=wmap_sigma,
        method="Official WMAP DR5 radiometer noise formula `sigma_0 / sqrt(N_OBS)` (`sigma_0 = 6.549 mK`, in-file `N_OBS` column).",
        units_note="mK thermodynamic temperature",
        fill_missing_valid_with_median=True,
    )
    return [
        save_sample_array(
            ctx,
            name="wmap_cmb_healpix_1d",
            arr=temp_mk,
            axes=["healpix_nested"],
            nodata="NaN",
            source_name="NASA LAMBDA WMAP DR5 9-Year W-Band (94 GHz) Sky Map (HEALPix r9 Nside=512 NESTED)",
            source_url=url,
            license_or_origin="Public Domain (NASA GSFC LAMBDA)",
            description=(
                f"1D HEALPix NESTED (Morton Z-order quadtree) spherical sky map ({npix} float32 pixels in mK, Nside=512): "
                "zero-crossing Cosmic Microwave Background fluctuations plus Galactic synchrotron/dust and point sources "
                "folded from 2D sphere neighborhoods into multiscale 1D jumps."
            ),
            regime_tags=["1d", "float32", "astrophysics", "cmb", "healpix_nested", "zero_crossing", "native_sigma"],
            standard_error=wmap_se,
        )
    ]


def build_chime_frb(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = ASTRO_SRC["chime_frb_url"]
    raw_h5 = ctx.raw_dir / "FRB20180911A_waterfall.h5"
    download_to_file(url, raw_h5, timeout=max(ctx.timeout, 120.0))
    try:
        with netCDF4.Dataset(raw_h5, "r") as ds:
            wfall = np.ma.filled(ds.groups["frb"].variables["calibrated_wfall"][:], np.nan).astype("<f8", copy=False)
        if not full:
            f0, f1 = [int(v) for v in ASTRO_SRC["chime_freq_slice"]]
            wfall = wfall[f0:f1, :]
        return [
            save_sample_array(
                ctx,
                name="chime_frb_waterfall_2d",
                arr=wfall,
                axes=["frequency", "time"],
                nodata="NaN",
                source_name="CHIME/FRB Catalog 1 FRB20180911A Calibrated Dynamic Spectrum (CANFAR DOI 10.11570/21.0007)",
                source_url=url,
                license_or_origin="CHIME/FRB Public Data Release (CANFAR Data Citation DOI 10.11570/21.0007)",
                description=(
                    f"2D radio astronomy time-frequency dynamic spectrum ({wfall.shape[0]}x{wfall.shape[1]}, float64 Jy-ms): "
                    "~60% horizontal NaN-masked terrestrial RFI bands across 400-800 MHz, zero-mean radiometer noise, "
                    "and a de-dispersed extragalactic Fast Radio Burst pulse."
                ),
                regime_tags=["2d", "float64", "astrophysics", "radio_transient", "rfi_masked", "zero_crossing"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_h5])


def _find_fits_next_hdu_data_offset(url: str, after_byte: int, timeout: float) -> int:
    """Locate the binary payload start of the FITS extension header starting at `ceil_2880(after_byte)`."""
    hdr_start = ((after_byte + 2879) // 2880) * 2880
    probe = http_request(
        url,
        headers={"Range": f"bytes={hdr_start}-{hdr_start + 2880 * 8 - 1}"},
        timeout=timeout,
    )
    for blk in range(0, len(probe), 2880):
        chunk = probe[blk : blk + 2880]
        for c0 in range(0, len(chunk), 80):
            card = chunk[c0 : c0 + 80]
            if card[:8] == b"END     ":
                return hdr_start + blk + 2880
    raise RuntimeError(f"Could not locate FITS extension END card after {hdr_start} in {url}")


def build_jwst(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    base = ASTRO_SRC["jwst_smacs0723_base"]
    filters = ASTRO_SRC["jwst_smacs0723_filters"]
    r0, r1, c0, c1 = [int(v) for v in (ASTRO_SRC["jwst_smacs0723_full_crop"] if full else ASTRO_SRC["jwst_smacs0723_crop"])]
    nr = r1 - r0

    cached_nc_sci = ctx.out_dir / "jwst_smacs0723_nircam_3d.npy"
    cached_nc_err = Path("tmp/aux_errors/jwst_nircam_err_3d.npy")
    cached_ifu_sci = ctx.out_dir / "jwst_stephans_quintet_ifu_3d.npy"
    cached_ifu_err = Path("tmp/aux_errors/jwst_ifu_err_3d.npy")

    def fetch_nircam_band_and_err(fspec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        url = f"{base}/{fspec['file']}"
        nx = int(fspec["naxis1"])
        ny = int(fspec["naxis2"])
        sci_off = int(fspec["sci_offset"])
        b_start = sci_off + r0 * nx * 4
        b_end = sci_off + r1 * nx * 4 - 1
        raw_sci = http_request(url, headers={"Range": f"bytes={b_start}-{b_end}"}, timeout=max(ctx.timeout, 120.0))
        slab_sci = np.ascontiguousarray(np.frombuffer(raw_sci, dtype=">f4").reshape(nr, nx)[:, c0:c1], dtype="<f4")

        err_off = _find_fits_next_hdu_data_offset(url, sci_off + nx * ny * 4, timeout=max(ctx.timeout, 120.0))
        e_start = err_off + r0 * nx * 4
        e_end = err_off + r1 * nx * 4 - 1
        raw_err = http_request(url, headers={"Range": f"bytes={e_start}-{e_end}"}, timeout=max(ctx.timeout, 120.0))
        slab_err = np.ascontiguousarray(np.frombuffer(raw_err, dtype=">f4").reshape(nr, nx)[:, c0:c1], dtype="<f4")
        return slab_sci, slab_err

    ifu_url = ASTRO_SRC["jwst_ifu_url"]
    ifu_off = int(ASTRO_SRC["jwst_ifu_sci_offset"])
    ifu_shape = tuple(int(v) for v in ASTRO_SRC["jwst_ifu_shape"])
    ifu_nbytes = int(np.prod(ifu_shape)) * 4

    if (not ctx.force) and (not full) and cached_nc_sci.exists() and cached_nc_err.exists() and cached_ifu_sci.exists() and cached_ifu_err.exists():
        nircam_cube = np.load(cached_nc_sci, allow_pickle=False)
        nircam_err = np.load(cached_nc_err, allow_pickle=False)
        ifu_cube = np.load(cached_ifu_sci, allow_pickle=False)
        ifu_err = np.load(cached_ifu_err, allow_pickle=False)
    else:
        def fetch_ifu_sci_and_err() -> Tuple[np.ndarray, np.ndarray]:
            raw_sci = http_request(
                ifu_url,
                headers={"Range": f"bytes={ifu_off}-{ifu_off + ifu_nbytes - 1}"},
                timeout=max(ctx.timeout, 120.0),
            )
            sci_arr = np.ascontiguousarray(np.frombuffer(raw_sci, dtype=">f4").reshape(ifu_shape), dtype="<f4")
            err_off = _find_fits_next_hdu_data_offset(ifu_url, ifu_off + ifu_nbytes, timeout=max(ctx.timeout, 120.0))
            raw_err = http_request(
                ifu_url,
                headers={"Range": f"bytes={err_off}-{err_off + ifu_nbytes - 1}"},
                timeout=max(ctx.timeout, 120.0),
            )
            err_arr = np.ascontiguousarray(np.frombuffer(raw_err, dtype=">f4").reshape(ifu_shape), dtype="<f4")
            return sci_arr, err_arr

        with ThreadPoolExecutor(max_workers=4) as pool:
            band_futs = [pool.submit(fetch_nircam_band_and_err, f) for f in filters]
            ifu_fut = pool.submit(fetch_ifu_sci_and_err)
            band_pairs = [fut.result() for fut in band_futs]
            nircam_cube = np.stack([p[0] for p in band_pairs], axis=0)
            nircam_err = np.stack([p[1] for p in band_pairs], axis=0)
            ifu_cube, ifu_err = ifu_fut.result()

    nircam_se = build_companion_standard_error(
        ctx.out_dir,
        name="jwst_smacs0723_nircam_3d",
        data_arr=nircam_cube,
        nodata="NaN",
        sigma_arr=nircam_err,
        method="Official STScI JWST calibration pipeline FITS HDU 2 `ERR` 1-sigma uncertainty cube (readout + photon Poisson noise).",
        units_note="MJy/sr",
        fill_missing_valid_with_median=True,
    )
    ifu_se = build_companion_standard_error(
        ctx.out_dir,
        name="jwst_stephans_quintet_ifu_3d",
        data_arr=ifu_cube,
        nodata="NaN",
        sigma_arr=ifu_err,
        method="Official STScI JWST calibration pipeline FITS HDU 2 `ERR` 1-sigma uncertainty cube (3D drizzled MIRI IFU spaxel error).",
        units_note="MJy/sr",
        fill_missing_valid_with_median=True,
    )

    return [
        save_sample_array(
            ctx,
            name="jwst_smacs0723_nircam_3d",
            arr=nircam_cube,
            axes=["filter", "y", "x"],
            nodata="NaN",
            source_name="STScI MAST JWST ERO jw02736 SMACS J0723.3-7327 NIRCam L3 (F277W/F356W/F444W, AWS Open Data)",
            source_url=f"{base}/{filters[0]['file']}",
            license_or_origin="Public Domain (NASA / ESA / CSA / STScI MAST)",
            description=(
                f"3D JWST First Deep Field multi-filter NIRCam cutout ({nircam_cube.shape[0]}x{nircam_cube.shape[1]}x"
                f"{nircam_cube.shape[2]}, float32 MJy/sr): background-limited sky noise floor punctuated by >10^5:1 "
                "6-point diffraction-spiked stars, galaxy cluster members, and gravitationally lensed arcs."
            ),
            regime_tags=["3d", "float32", "astrophysics", "space_telescope", "heavy_tailed_psf", "native_sigma"],
            standard_error=nircam_se,
        ),
        save_sample_array(
            ctx,
            name="jwst_stephans_quintet_ifu_3d",
            arr=ifu_cube,
            axes=["wavelength", "y", "x"],
            nodata="NaN",
            source_name="STScI MAST JWST ERO jw02732 Stephan's Quintet MIRI MRS CH1-short IFU Cube (AWS Open Data)",
            source_url=ifu_url,
            license_or_origin="Public Domain (NASA / ESA / CSA / STScI MAST)",
            description=(
                f"3D 1,050-channel JWST MIRI Integral-Field-Unit spectral cube ({ifu_cube.shape[0]}x{ifu_cube.shape[1]}x"
                f"{ifu_cube.shape[2]}, float32 MJy/sr): ~45% rotated IFU field-of-view NaN borders, zero-crossing sky "
                "readout noise, and Doppler-broadened AGN emission lines in NGC 7319."
            ),
            regime_tags=["3d", "float32", "astrophysics", "ifu_spectral_cube", "zero_crossing", "native_sigma"],
            standard_error=ifu_se,
        ),
    ]


def build_sdo_hmi(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    base = ASTRO_SRC["sdo_hmi_base"]
    chunk_id = ASTRO_SRC["sdo_hmi_chunk"]
    comps = ASTRO_SRC["sdo_hmi_components"]
    cshape = tuple(int(v) for v in ASTRO_SRC["sdo_hmi_chunk_shape"])

    def fetch_comp(comp: str) -> np.ndarray:
        raw = http_request(f"{base}/{comp}/{chunk_id}", timeout=max(ctx.timeout, 90.0))
        arr = np.frombuffer(blosc_zstd_decompress(raw), dtype="<f4").reshape(cshape)
        if not full:
            y0, y1, x0, x1 = [int(v) for v in ASTRO_SRC["sdo_hmi_crop"]]
            arr = arr[:, y0:y1, x0:x1]
        return np.ascontiguousarray(arr)

    with ThreadPoolExecutor(max_workers=3) as pool:
        planes = list(pool.map(fetch_comp, comps))
    bvec = np.stack(planes, axis=1)  # (time=15, component=3, y, x)

    return [
        save_sample_array(
            ctx,
            name="sdo_hmi_bvec_4d",
            arr=bvec,
            axes=["time", "component", "y", "x"],
            nodata=0.0,
            source_name="NASA HelioCloud SDOML v2 SDO/HMI Photospheric Vector Magnetogram (2014 Solar Max, AWS Open Data)",
            source_url=f"{base}/Bz/{chunk_id}",
            license_or_origin="CC BY 4.0 / NASA SDO & FDL SDOML v2",
            description=(
                f"4D solar vector magnetic field time series ({bvec.shape[0]}x{bvec.shape[1]}x{bvec.shape[2]}x"
                f"{bvec.shape[3]}, [time, Bx/By/Bz, y, x], float32 Gauss): bipolar +-2367 G active sunspot regions "
                "on a zero-crossing quiet-Sun photosphere with circular off-limb 0.0 space."
            ),
            regime_tags=["4d", "float32", "astrophysics", "heliophysics", "magnetogram", "zero_crossing", "time_series"],
        )
    ]


def build_alma_msv4(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = ASTRO_SRC["alma_antennae_url"]
    prefix = ASTRO_SRC["alma_antennae_prefix"]
    vshape = tuple(int(v) for v in ASTRO_SRC["alma_antennae_shape"])
    raw_zip_bytes = http_request(
        url,
        headers={"User-Agent": "Wget/1.16 (linux-gnu)"},
        timeout=max(ctx.timeout, 120.0),
    )
    with zipfile.ZipFile(io.BytesIO(raw_zip_bytes)) as zf:
        vis_raw = zstd_decompress(zf.read(f"{prefix}/VISIBILITY/0.0.0.0"))
        flg_raw = zstd_decompress(zf.read(f"{prefix}/FLAG/0.0.0.0"))
    vis = np.frombuffer(vis_raw, dtype="<c8").reshape(vshape).copy()
    flg = np.frombuffer(flg_raw, dtype=bool).reshape(vshape)
    vis[flg] = np.complex64(np.nan + 1j * np.nan)
    if not full:
        f0, f1 = [int(v) for v in ASTRO_SRC["alma_antennae_freq_slice"]]
        vis = vis[:, :, f0:f1, :]

    return [
        save_sample_array(
            ctx,
            name="alma_antennae_vis_4d",
            arr=vis,
            axes=["time", "baseline", "frequency", "polarization"],
            nodata="NaN",
            source_name="NRAO XRADIO MeasurementSet v4 ALMA Band 7 Antennae Galaxies CO(3-2) Visibilities (ps.zarr)",
            source_url=url,
            license_or_origin="ALMA / NRAO Public Test Archive (XRADIO MSv4)",
            description=(
                f"4D radio interferometry complex visibilities ({vis.shape[0]}x{vis.shape[1]}x{vis.shape[2]}x"
                f"{vis.shape[3]}, [time, baseline, freq, pol], complex64): ~41% NaN-flagged antennas/RFI, "
                "unstructured baseline pair index, dual polarization, and bright CO(3-2) line emission."
            ),
            regime_tags=["4d", "complex64", "astrophysics", "radio_interferometry", "msv4_zarr", "complex_valued"],
        )
    ]


# ---------------------------------------------------------------------------
# Former LPCodec1 held-out datasets (now folded into LPCodec2 dev corpus)
# ---------------------------------------------------------------------------

V1_HOLDOUT_SRC = PINNED_SOURCES["v1_holdout_folded"]
LEGACY_HELDOUT_RAW_DIR = Path("tmp/heldout_raw")


def read_mat5_array(data: bytes, var_name: str) -> np.ndarray:
    """Pure-Python MATLAB Level 5 (.mat) numeric array reader (supports zlib miCOMPRESSED)."""
    if len(data) < 128:
        raise RuntimeError("Truncated MATLAB v5 header")
    endian = "<" if data[126:128] == b"IM" else ">"
    pos = 128
    dt_map = {
        1: "i1", 2: "u1", 3: "i2", 4: "u2",
        5: "i4", 6: "u4", 7: "f4", 9: "f8",
        12: "i8", 13: "u8",
    }
    while pos < len(data):
        dtype_tag, nbytes = struct.unpack_from(endian + "II", data, pos)
        if dtype_tag & 0xFFFF0000:
            nbytes = dtype_tag >> 16
            dtype_tag &= 0xFFFF
            payload = data[pos + 4 : pos + 4 + nbytes]
            pos += 8
        else:
            payload = data[pos + 8 : pos + 8 + nbytes]
            pos += 8 + ((nbytes + 7) & ~7)
        if dtype_tag == 15:  # miCOMPRESSED
            payload = zlib.decompress(payload)
            dtype_tag, mb = struct.unpack_from(endian + "II", payload, 0)
            payload = payload[8 : 8 + mb]
        if dtype_tag != 14:  # miMATRIX
            continue
        sub = 0
        subs: List[Tuple[int, bytes]] = []
        while sub < len(payload):
            st, sb = struct.unpack_from(endian + "II", payload, sub)
            if st & 0xFFFF0000:
                sb = st >> 16
                st &= 0xFFFF
                sp = payload[sub + 4 : sub + 4 + sb]
                sub += 8
            else:
                sp = payload[sub + 8 : sub + 8 + sb]
                sub += 8 + ((sb + 7) & ~7)
            subs.append((st, sp))
        if len(subs) < 4:
            continue
        name = subs[2][1].decode("ascii", errors="ignore").rstrip("\x00")
        if name != var_name:
            continue
        dims = struct.unpack(f"{endian}{len(subs[1][1]) // 4}i", subs[1][1])
        dt_tag, raw_arr = subs[3]
        if dt_tag not in dt_map:
            raise RuntimeError(f"Unsupported MATLAB v5 element type {dt_tag} for {var_name}")
        return np.frombuffer(raw_arr, dtype=np.dtype(endian + dt_map[dt_tag])).reshape(dims, order="F")
    raise KeyError(f"Variable {var_name!r} not found in MATLAB v5 file")


def read_parquet_plain_zstd_col(
    chunk: bytes, phys_dtype: str, out_dtype: str, expected_rows: int
) -> np.ndarray:
    """Pure-Python reader for single-column ZSTD-compressed PLAIN Parquet v1 data pages."""
    pos = 0
    parts: List[np.ndarray] = []
    zstd_magic = b"\x28\xb5\x2f\xfd"
    itemsize = np.dtype(phys_dtype).itemsize

    def r_varint(p: int) -> Tuple[int, int]:
        s = 0
        r = 0
        while True:
            b = chunk[p]
            p += 1
            r |= (b & 0x7F) << s
            if not (b & 0x80):
                return r, p
            s += 7

    def zz(n: int) -> int:
        return (n >> 1) ^ -(n & 1)

    while pos < len(chunk):
        if chunk[pos] != 0x15:
            raise RuntimeError(f"Unexpected Parquet PageHeader byte 0x{chunk[pos]:02x} at {pos}")
        ptype_zz, p = r_varint(pos + 1)
        if zz(ptype_zz) != 0:
            raise RuntimeError(f"Unsupported Parquet page type {zz(ptype_zz)}")
        uncomp_zz, p = r_varint(p + 1)
        uncomp_sz = zz(uncomp_zz)
        comp_zz, p = r_varint(p + 1)
        comp_sz = zz(comp_zz)
        if chunk[p] == 0x15:  # optional page crc
            _, p = r_varint(p + 1)
        if chunk[p] not in (0x1C, 0x2C):
            raise RuntimeError(f"Unexpected Parquet DataPageHeader tag 0x{chunk[p]:02x}")
        p += 1
        if chunk[p] != 0x15:
            raise RuntimeError(f"Unexpected Parquet num_values tag 0x{chunk[p]:02x}")
        nval_zz, p = r_varint(p + 1)
        nvals = zz(nval_zz)
        zpos = chunk.find(zstd_magic, p, p + 64)
        if zpos < 0:
            raise RuntimeError("Could not locate Zstd frame magic after Parquet PageHeader")
        raw_page = zstd_decompress(chunk[zpos : zpos + comp_sz])
        if len(raw_page) != uncomp_sz:
            raise RuntimeError(f"Parquet page size mismatch: {len(raw_page)} != {uncomp_sz}")
        val_bytes = nvals * itemsize
        parts.append(np.frombuffer(raw_page[uncomp_sz - val_bytes :], dtype=phys_dtype))
        pos = zpos + comp_sz

    arr = np.concatenate(parts)
    if arr.shape != (expected_rows,):
        raise RuntimeError(f"Parquet row count mismatch: got {arr.shape}, expected ({expected_rows},)")
    return np.ascontiguousarray(arr, dtype=out_dtype)


def decode_flac_int16_stereo(flac_bytes: bytes, total_frames_needed: int) -> np.ndarray:
    """Decode a 16-bit stereo FLAC byte buffer using soundfile, system libsndfile, flac, or ffmpeg."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        audio, _sr = sf.read(io.BytesIO(flac_bytes), frames=total_frames_needed, dtype="int16")
        return np.ascontiguousarray(audio, dtype="<i2")
    except ImportError:
        pass

    import ctypes
    import ctypes.util
    import tempfile

    libname = ctypes.util.find_library("sndfile")
    if libname:
        class _SfInfo(ctypes.Structure):
            _fields_ = [
                ("frames", ctypes.c_int64),
                ("samplerate", ctypes.c_int),
                ("channels", ctypes.c_int),
                ("format", ctypes.c_int),
                ("sections", ctypes.c_int),
                ("seekable", ctypes.c_int),
            ]

        lib = ctypes.CDLL(libname)
        lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_SfInfo)]
        lib.sf_open.restype = ctypes.c_void_p
        lib.sf_readf_short.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_int64]
        lib.sf_readf_short.restype = ctypes.c_int64
        lib.sf_close.argtypes = [ctypes.c_void_p]
        with tempfile.NamedTemporaryFile(suffix=".flac") as tf:
            tf.write(flac_bytes)
            tf.flush()
            info = _SfInfo()
            snd = lib.sf_open(tf.name.encode("utf-8"), 0x10, ctypes.byref(info))
            if not snd:
                raise RuntimeError("libsndfile sf_open failed on FLAC buffer")
            try:
                buf = np.empty((total_frames_needed, 2), dtype="<i2")
                got = lib.sf_readf_short(
                    snd,
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    total_frames_needed,
                )
                if got != total_frames_needed:
                    raise RuntimeError(f"libsndfile short read: got {got}, expected {total_frames_needed}")
                return buf
            finally:
                lib.sf_close(snd)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", "pipe:0", "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"],
            input=flac_bytes,
            capture_output=True,
            check=True,
        )
        raw_pcm = res.stdout[: total_frames_needed * 4]
        return np.ascontiguousarray(np.frombuffer(raw_pcm, dtype="<i2").reshape(total_frames_needed, 2))

    flac_bin = shutil.which("flac")
    if flac_bin:
        res = subprocess.run(
            [flac_bin, "-d", "-s", "-c", "--force-raw-format", "--endian=little", "--sign=signed", "-"],
            input=flac_bytes,
            capture_output=True,
            check=True,
        )
        raw_pcm = res.stdout[: total_frames_needed * 4]
        return np.ascontiguousarray(np.frombuffer(raw_pcm, dtype="<i2").reshape(total_frames_needed, 2))

    raise RuntimeError(
        "Decoding Xiph FLAC audio requires `pip install soundfile`, system `libsndfile`, `ffmpeg`, or `flac`."
    )


def _load_or_download_raw(ctx: DownloadContext, filename: str, url: str, *, timeout: float) -> Tuple[Path, bool]:
    """Return `(path, should_cleanup)` reusing `tmp/heldout_raw/<filename>` if cached locally."""
    legacy = LEGACY_HELDOUT_RAW_DIR / filename
    if not ctx.force and legacy.exists() and legacy.stat().st_size > 0:
        return legacy, False
    dest = ctx.raw_dir / filename
    download_to_file(url, dest, timeout=timeout)
    return dest, True


def build_hsi_benchmark(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    specs = [
        (
            "hsi_indian_pines_3d",
            "indian_pines_corrected.mat",
            "indian_pines_corrected",
            V1_HOLDOUT_SRC["hsi_indian_pines_url"],
            "AVIRIS Indian Pines (Purdue / mhaut HSI-datasets, BSQ uint16, 14-bit range)",
            "Public Research Benchmark (NASA JPL AVIRIS / Purdue)",
            "3D AVIRIS Indian Pines hyperspectral cube (200x145x145, BSQ uint16, 200 water-absorption-filtered bands).",
            ["3d", "uint16", "hyperspectral", "bsq", "ccsds123_suite", "v1_holdout"],
        ),
        (
            "hsi_salinas_3d",
            "salinas_corrected.mat",
            "salinas_corrected",
            V1_HOLDOUT_SRC["hsi_salinas_url"],
            "AVIRIS Salinas Valley (mhaut HSI-datasets, BSQ int16, 14-bit range)",
            "Public Research Benchmark (NASA JPL AVIRIS)",
            "3D AVIRIS Salinas Valley agricultural hyperspectral cube (204x512x217, BSQ int16, 3.7 m spatial resolution).",
            ["3d", "int16", "hyperspectral", "bsq", "ccsds123_suite", "v1_holdout"],
        ),
        (
            "hsi_paviau_3d",
            "paviaU.mat",
            "paviaU",
            V1_HOLDOUT_SRC["hsi_paviau_url"],
            "ROSIS-03 Pavia University (Prof. P. Gamba / mhaut HSI-datasets, BSQ uint16, 13-bit range)",
            "Academic Research Benchmark (University of Pavia)",
            "3D ROSIS-03 Pavia University urban hyperspectral cube (103x610x340, BSQ uint16, 1.3 m resolution).",
            ["3d", "uint16", "hyperspectral", "bsq", "ccsds123_suite", "v1_holdout"],
        ),
    ]
    cleanup_paths: List[Path] = []
    out: List[Dict[str, Any]] = []
    try:
        for name, fn, var_name, url, sname, lic, desc, tags in specs:
            p, clean = _load_or_download_raw(ctx, fn, url, timeout=max(ctx.timeout, 120.0))
            if clean:
                cleanup_paths.append(p)
            mat = read_mat5_array(p.read_bytes(), var_name)
            cube = np.transpose(mat, (2, 0, 1))
            out.append(
                save_sample_array(
                    ctx,
                    name=name,
                    arr=cube,
                    axes=["band", "y", "x"],
                    nodata=None,
                    source_name=sname,
                    source_url=url,
                    license_or_origin=lic,
                    description=desc,
                    regime_tags=tags,
                )
            )
        return out
    finally:
        maybe_cleanup_raw(ctx, cleanup_paths)


def build_silesia_medical(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = V1_HOLDOUT_SRC["silesia_zip_url"]
    zip_path, clean = _load_or_download_raw(ctx, "silesia.zip", url, timeout=max(ctx.timeout, 180.0))
    try:
        with zipfile.ZipFile(zip_path) as zf:
            mr_raw = zf.read("mr")
            mr_idx = mr_raw.find(b"\xe0\x7f\x10\x00")
            if mr_idx < 0:
                raise RuntimeError("DICOM pixel tag not found in Silesia `mr`")
            mr_arr = np.frombuffer(mr_raw[mr_idx + 8 :], dtype="<u2").reshape(19, 512, 512)

            xr_raw = zf.read("x-ray")
            xr_arr = np.frombuffer(xr_raw[240 : 240 + 2230 * 1900 * 2], dtype="<u2").reshape(2230, 1900)

        return [
            save_sample_array(
                ctx,
                name="silesia_mr_3d",
                arr=mr_arr,
                axes=["z", "y", "x"],
                nodata=None,
                source_name="Silesia Compression Corpus `mr` DICOM 16-bit Cranial MRI (S. Deorowicz)",
                source_url=url,
                license_or_origin="Public Compression Benchmark Corpus (Silesia Corpus)",
                description=(
                    "3D DICOM 16-bit cranial MRI volume (19x512x512, uint16): ~28.1% exact-zero air background "
                    "surrounding smooth anatomical tissue."
                ),
                regime_tags=["3d", "uint16", "medical_imaging", "mri", "dominant_zero_bg", "silesia_suite", "v1_holdout"],
            ),
            save_sample_array(
                ctx,
                name="silesia_xray_2d",
                arr=xr_arr,
                axes=["y", "x"],
                nodata=None,
                source_name="Silesia Compression Corpus `x-ray` 16-bit Medical X-Ray (S. Deorowicz)",
                source_url=url,
                license_or_origin="Public Compression Benchmark Corpus (Silesia Corpus)",
                description="2D high-resolution 16-bit medical X-ray radiograph (2230x1900, uint16, 12-bit dynamic range).",
                regime_tags=["2d", "uint16", "medical_imaging", "xray", "silesia_suite", "v1_holdout"],
            ),
        ]
    finally:
        if clean:
            maybe_cleanup_raw(ctx, [zip_path])


def build_arco_era5(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    base = V1_HOLDOUT_SRC["arco_era5_base"]
    n_chunks = int(V1_HOLDOUT_SRC["arco_era5_n_chunks"])
    descriptions = {
        "era5_mslp_3d": (
            "3D ARCO-ERA5 global mean sea-level pressure (32x512x256, 6-hourly float32 Pa): "
            "smooth synoptic pressure field inside a narrow binary exponent band.",
            ["3d", "float32", "reanalysis", "pressure", "blosc2_suite", "v1_holdout"],
        ),
        "era5_u10_wind_3d": (
            "3D ARCO-ERA5 global 10 m eastward wind component (32x512x256, 6-hourly float32 m/s): "
            "turbulent zero-crossing atmospheric velocity field.",
            ["3d", "float32", "reanalysis", "zero_crossing", "blosc2_suite", "v1_holdout"],
        ),
        "era5_precip_6hr_3d": (
            "3D ARCO-ERA5 global 6-hour total precipitation (32x512x256, float32 m): "
            "6.25% NaN plus 8.1% exact-0.0f dry cells alongside skewed convective rain bands.",
            ["3d", "float32", "reanalysis", "precipitation", "sparse_zero_float", "blosc2_suite", "v1_holdout"],
        ),
        "era5_sst_3d": (
            "3D ARCO-ERA5 global sea-surface temperature (32x512x256, 6-hourly float32 K): "
            "30.55% continental land NaNs with non-canonical negative-NaN sign bit (0xffc00000).",
            ["3d", "float32", "reanalysis", "sst", "noncanonical_nan", "blosc2_suite", "v1_holdout"],
        ),
    }
    out: List[Dict[str, Any]] = []
    for spec in V1_HOLDOUT_SRC["arco_era5_vars"]:
        ds_name = spec["name"]
        var_name = spec["var"]
        nodata = spec["nodata"]
        slabs: List[np.ndarray] = []
        for c in range(n_chunks):
            legacy_chunk = LEGACY_HELDOUT_RAW_DIR / f"era5_{var_name}_{c}.0.0.blosc"
            if not ctx.force and legacy_chunk.exists() and legacy_chunk.stat().st_size > 0:
                comp_bytes = legacy_chunk.read_bytes()
            else:
                comp_bytes = http_request(f"{base}/{var_name}/{c}.0.0", timeout=max(ctx.timeout, 90.0))
            raw = blosc_lz4_decompress(comp_bytes)
            slabs.append(np.frombuffer(raw, dtype="<f4").reshape(8, 512, 256))
        arr = np.ascontiguousarray(np.concatenate(slabs, axis=0), dtype="<f4")
        desc, tags = descriptions[ds_name]
        out.append(
            save_sample_array(
                ctx,
                name=ds_name,
                arr=arr,
                axes=["time", "lon", "lat"],
                nodata=nodata,
                source_name=f"Copernicus C3S / Google ARCO-ERA5 `{var_name}` (Blosc2 Zarr benchmark)",
                source_url=f"{base}/{var_name}/0.0.0",
                license_or_origin="Copernicus C3S License (ECMWF ERA5 / Google Public Data)",
                description=desc,
                regime_tags=tags,
            )
        )
    return out


def build_pco_air_quality(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = V1_HOLDOUT_SRC["pco_air_quality_url"]
    nrows = int(V1_HOLDOUT_SRC["pco_air_quality_rows"])
    legacy_pq = LEGACY_HELDOUT_RAW_DIR / "air_quality.parquet"
    pq_full: Optional[bytes] = None
    if not ctx.force and legacy_pq.exists() and legacy_pq.stat().st_size > 0:
        pq_full = legacy_pq.read_bytes()

    col_notes = {
        "pco_airq_timestamp_1d": (
            "1D Plantower PMS5003 sensor event timestamp column (823,743 int64 ns; exact 1,000-ns microsecond multiples).",
            ["1d", "int64", "tabular", "timestamps", "gcd_scaled", "pcodec_suite", "v1_holdout"],
        ),
        "pco_airq_kafkats_1d": (
            "1D Kafka broker ingestion timestamp column (823,743 int64 ns; exact 1,000,000-ns millisecond multiples, trimodal ~871 ms cadence).",
            ["1d", "int64", "tabular", "timestamps", "gcd_scaled", "multimodal_delta", "pcodec_suite", "v1_holdout"],
        ),
        "pco_airq_pm25_1d": (
            "1D Plantower PMS5003 PM2.5 particulate concentration time series (823,743 int16 ug/m^3; 12% exact zero).",
            ["1d", "int16", "tabular", "iot_sensor", "time_series", "pcodec_suite", "v1_holdout"],
        ),
        "pco_airq_p03_1d": (
            "1D Plantower PMS5003 >=0.3 um particle count time series (823,743 int16 counts/0.1L; exact multiples of 3).",
            ["1d", "int16", "tabular", "iot_sensor", "gcd_scaled", "pcodec_suite", "v1_holdout"],
        ),
    }
    out: List[Dict[str, Any]] = []
    for cspec in V1_HOLDOUT_SRC["pco_air_quality_cols"]:
        off = int(cspec["offset"])
        ln = int(cspec["length"])
        if pq_full is not None:
            chunk = pq_full[off : off + ln]
        else:
            chunk = http_request(
                url,
                headers={"Range": f"bytes={off}-{off + ln - 1}"},
                timeout=max(ctx.timeout, 90.0),
            )
        arr = read_parquet_plain_zstd_col(chunk, cspec["phys_dtype"], cspec["out_dtype"], nrows)
        desc, tags = col_notes[cspec["name"]]
        out.append(
            save_sample_array(
                ctx,
                name=cspec["name"],
                arr=arr,
                axes=["row"],
                nodata=None,
                source_name=f"Devin R. Smith / PCodec Air Quality Parquet `{cspec['col']}`",
                source_url=url,
                license_or_origin="Public Benchmark Dataset (pcodec/pcodec, arXiv:2502.06112)",
                description=desc,
                regime_tags=tags,
            )
        )
    return out


def build_xiph_audio(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = V1_HOLDOUT_SRC["xiph_ed_flac_url"]
    hdr_end = int(V1_HOLDOUT_SRC["xiph_ed_flac_header_end"])
    f0, f1 = [int(v) for v in V1_HOLDOUT_SRC["xiph_ed_flac_frame_range"]]
    seek_smp = int(V1_HOLDOUT_SRC["xiph_ed_flac_seek_sample"])
    start_smp = int(V1_HOLDOUT_SRC["xiph_ed_flac_start_sample"])
    num_smp = int(V1_HOLDOUT_SRC["xiph_ed_flac_num_samples"])

    legacy_flac = LEGACY_HELDOUT_RAW_DIR / "ED-CM-St-16bit.flac"
    if not ctx.force and legacy_flac.exists() and legacy_flac.stat().st_size >= f1:
        with open(legacy_flac, "rb") as f:
            hdr_bytes = f.read(hdr_end)
            f.seek(f0)
            frame_bytes = f.read(f1 - f0)
    else:
        hdr_bytes = http_request(url, headers={"Range": f"bytes=0-{hdr_end - 1}"}, timeout=max(ctx.timeout, 60.0))
        frame_bytes = http_request(url, headers={"Range": f"bytes={f0}-{f1 - 1}"}, timeout=max(ctx.timeout, 120.0))

    si = bytearray(hdr_bytes[8:42])
    si[13] &= 0xF0
    si[14:34] = b"\x00" * 20
    mini_flac = b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(si) + frame_bytes

    skip = start_smp - seek_smp
    decoded = decode_flac_int16_stereo(mini_flac, skip + num_smp)
    stereo = np.ascontiguousarray(decoded[skip : skip + num_smp], dtype="<i2")
    mono = np.ascontiguousarray(stereo[:, 0], dtype="<i2")

    return [
        save_sample_array(
            ctx,
            name="xiph_ed_audio_stereo_2d",
            arr=stereo,
            axes=["sample", "channel"],
            nodata=None,
            source_name="Xiph.org Elephants Dream 48 kHz 16-bit Stereo PCM (`t = 120s..180s`)",
            source_url=url,
            license_or_origin="CC BY 2.5 (Blender Foundation / Xiph.org Test Media)",
            description="2D 60-second 48 kHz 16-bit stereo PCM audio soundtrack (2,880,000x2, int16).",
            regime_tags=["2d", "int16", "audio", "pcm_48khz", "stereo", "flac_suite", "v1_holdout"],
        ),
        save_sample_array(
            ctx,
            name="xiph_ed_audio_mono_1d",
            arr=mono,
            axes=["sample"],
            nodata=None,
            source_name="Xiph.org Elephants Dream 48 kHz 16-bit Left-Channel Mono PCM (`t = 120s..180s`)",
            source_url=url,
            license_or_origin="CC BY 2.5 (Blender Foundation / Xiph.org Test Media)",
            description="1D 60-second 48 kHz 16-bit mono PCM audio waveform (2,880,000 int16 samples).",
            regime_tags=["1d", "int16", "audio", "pcm_48khz", "mono", "flac_suite", "v1_holdout"],
        ),
    ]


def build_esa_worldcover(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = V1_HOLDOUT_SRC["esa_worldcover_url"]
    row0, col0, height, width = [int(v) for v in V1_HOLDOUT_SRC["esa_worldcover_window"]]
    legacy_tif = LEGACY_HELDOUT_RAW_DIR / "ESA_WorldCover_10m_2021_v200_N60E024_Map.tif"
    if not ctx.force and legacy_tif.exists() and legacy_tif.stat().st_size > 0:
        wc_bytes = legacy_tif.read_bytes()
        endian, tags, _hdr, read_int_array = _parse_classic_tiff_ifd(wc_bytes)
        offsets = read_int_array(324)
        counts = read_int_array(325)
        img_w = tags[256][2]
        tile_w = tags[322][2]
        tile_h = tags[323][2]
        pred = tags.get(317, (3, 1, 1))[2]
        tiles_across = (img_w + tile_w - 1) // tile_w
        crop = np.empty((height, width), dtype=np.uint8)
        for ty in range(row0 // tile_h, (row0 + height - 1) // tile_h + 1):
            for tx in range(col0 // tile_w, (col0 + width - 1) // tile_w + 1):
                ti = ty * tiles_across + tx
                tile = _decode_tiff_tile_bytes(
                    zlib.decompress(wc_bytes[offsets[ti] : offsets[ti] + counts[ti]]),
                    endian=endian,
                    sample_fmt=1,
                    bits=8,
                    predictor=pred,
                    tile_h=tile_h,
                    tile_w=tile_w,
                )
                crop[(ty * tile_h - row0) : (ty + 1) * tile_h - row0, (tx * tile_w - col0) : (tx + 1) * tile_w - col0] = tile
    else:
        crop = read_cog_window(url, row0, col0, height, width, timeout=max(ctx.timeout, 90.0))

    return [
        save_sample_array(
            ctx,
            name="esa_worldcover_2d",
            arr=crop,
            axes=["y", "x"],
            nodata=None,
            source_name="ESA WorldCover 10 m 2021 v200 Land Cover Classification (`N60E024`, Southern Finland)",
            source_url=url,
            license_or_origin="CC BY 4.0 (ESA WorldCover 2021 / Modified Copernicus Sentinel data)",
            description=(
                f"2D 10 m categorical land-cover map ({height}x{width}, uint8): 9 unordered nominal class codes "
                "(10 tree cover, 40 cropland, 30 grassland, 50 built-up, 80 water, 90 wetland, shrub/bare/moss)."
            ),
            regime_tags=["2d", "uint8", "categorical", "land_cover", "nominal_classes", "v1_holdout"],
        )
    ]


# ---------------------------------------------------------------------------
# Native-standard-error corpus expansion (`native_sigma_expansion`)
# ---------------------------------------------------------------------------

SIGMA_EXP_SRC = PINNED_SOURCES["native_sigma_expansion"]


def _parse_netcdf3_classic_vars(buf: bytes, wanted_names: Sequence[str]) -> Dict[str, np.ndarray]:
    """Minimal zero-dependency parser for non-record variables in NetCDF-3 classic (`CDF\\x01`) files."""
    if buf[:4] != b"CDF\x01":
        raise RuntimeError(f"Expected NetCDF-3 classic `CDF\\x01` header, got {buf[:4]!r}")
    pos = 4
    numrecs = struct.unpack_from(">I", buf, pos)[0]
    pos += 4

    tag = struct.unpack_from(">I", buf, pos)[0]
    pos += 4
    dims: List[Tuple[str, int]] = []
    if tag == 10:  # NC_DIMENSION
        ndims = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        for _ in range(ndims):
            nlen = struct.unpack_from(">I", buf, pos)[0]
            pos += 4
            dname = buf[pos : pos + nlen].decode("utf-8", "replace")
            pos += (nlen + 3) & ~3
            dlen = struct.unpack_from(">I", buf, pos)[0]
            pos += 4
            dims.append((dname, dlen))
    else:
        pos += 4

    def _skip_att_array(p: int) -> int:
        atag = struct.unpack_from(">I", buf, p)[0]
        p += 4
        if atag != 12:
            return p + 4
        natts = struct.unpack_from(">I", buf, p)[0]
        p += 4
        elem_sz = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
        for _ in range(natts):
            nl = struct.unpack_from(">I", buf, p)[0]
            p += 4 + ((nl + 3) & ~3)
            nc_type, nelems = struct.unpack_from(">II", buf, p)
            p += 8
            nbytes = nelems * elem_sz[nc_type]
            p += (nbytes + 3) & ~3
        return p

    pos = _skip_att_array(pos)
    vtag = struct.unpack_from(">I", buf, pos)[0]
    pos += 4
    if vtag != 11:
        raise RuntimeError(f"Expected NetCDF-3 NC_VARIABLE tag (11), got {vtag}")
    nvars = struct.unpack_from(">I", buf, pos)[0]
    pos += 4

    dtype_map = {1: ">i1", 2: "S1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8"}
    wanted_set = set(wanted_names)
    out: Dict[str, np.ndarray] = {}
    for _ in range(nvars):
        nl = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        vname = buf[pos : pos + nl].decode("utf-8", "replace")
        pos += (nl + 3) & ~3
        vndims = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        dimids = struct.unpack_from(f">{vndims}I", buf, pos) if vndims else ()
        pos += 4 * vndims
        pos = _skip_att_array(pos)
        nc_type, vsize, begin = struct.unpack_from(">III", buf, pos)
        pos += 12
        if vname in wanted_set:
            dt = np.dtype(dtype_map[nc_type])
            shape = tuple((numrecs if dims[d][1] == 0 else dims[d][1]) for d in dimids)
            if any(dims[d][1] == 0 for d in dimids):
                raise RuntimeError(f"Record variable {vname} unsupported in non-record NetCDF-3 reader")
            nelems = int(np.prod(shape)) if shape else 1
            raw_v = np.frombuffer(buf, dtype=dt, count=nelems, offset=begin)
            out[vname] = raw_v.reshape(shape)
    missing = wanted_set - set(out)
    if missing:
        raise RuntimeError(f"Missing NetCDF-3 variables: {sorted(missing)}")
    return out


def _blosc1_zlib_decompress(buf: bytes) -> bytes:
    """Pure-Python Blosc1 + zlib block decompressor supporting both single-stream and split multi-stream blocks."""
    version, _versionlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack_from("<BBBBIII", buf, 0)
    if version > 2:
        raise RuntimeError(f"Unsupported Blosc1 version {version}")
    if cbytes == nbytes + 16 or (flags & 0x2):
        return buf[16 : 16 + nbytes]

    nblocks = (nbytes + blocksize - 1) // blocksize if blocksize > 0 else 0
    out = bytearray(nbytes)
    block_bstarts = list(struct.unpack_from(f"<{nblocks}I", buf, 16))

    for bi, bstart in enumerate(block_bstarts):
        bsize = min(blocksize, nbytes - bi * blocksize)
        s_off = bstart
        parts: List[bytes] = []
        got_total = 0
        while got_total < bsize:
            csz = struct.unpack_from("<I", buf, s_off)[0]
            s_off += 4
            if csz == 0:
                continue
            dec = zlib.decompress(buf[s_off : s_off + csz])
            s_off += csz
            parts.append(dec)
            got_total += len(dec)
        if got_total != bsize:
            raise RuntimeError(f"Blosc1+zlib block length mismatch: got {got_total}, expected {bsize}")
        block_raw = b"".join(parts)
        if flags & 0x1 and typesize > 1 and bsize >= typesize and bsize % typesize == 0:
            arr_shuf = np.frombuffer(block_raw, dtype=np.uint8).reshape(typesize, bsize // typesize)
            block_bytes = arr_shuf.T.tobytes()
        else:
            block_bytes = block_raw
        out[bi * blocksize : bi * blocksize + bsize] = block_bytes
    return bytes(out)


def _boxcar_mean_3d(vol: np.ndarray, width: int = 5) -> np.ndarray:
    """Exact separable 3D boxcar mean with edge replication (`scipy`-free, float64 accumulation)."""
    pad = width // 2
    acc = np.asarray(vol, dtype=np.float64)
    for ax in range(3):
        padded = np.pad(acc, [(pad, pad) if i == ax else (0, 0) for i in range(3)], mode="edge")
        zero_shape = list(padded.shape)
        zero_shape[ax] = 1
        csum = np.concatenate([np.zeros(zero_shape, dtype=np.float64), np.cumsum(padded, axis=ax)], axis=ax)
        hi = [slice(None)] * 3
        lo = [slice(None)] * 3
        hi[ax] = slice(width, None)
        lo[ax] = slice(0, -width)
        acc = (csum[tuple(hi)] - csum[tuple(lo)]) / float(width)
    return acc


def build_tess_lightcurve(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = SIGMA_EXP_SRC["tess_wasp18b_lc_url"]
    off = int(SIGMA_EXP_SRC["tess_hdu1_data_offset"])
    nrows = int(SIGMA_EXP_SRC["tess_nrows"])
    row_bytes = int(SIGMA_EXP_SRC["tess_row_bytes"])
    raw = http_request(
        url,
        headers={"Range": f"bytes={off}-{off + nrows * row_bytes - 1}"},
        timeout=max(ctx.timeout, 90.0),
    )
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, row_bytes)
    flux = np.ascontiguousarray(np.frombuffer(rows[:, 32:36].tobytes(), dtype=">f4"), dtype="<f4")
    flux_err = np.ascontiguousarray(np.frombuffer(rows[:, 36:40].tobytes(), dtype=">f4"), dtype="<f4")

    se = build_companion_standard_error(
        ctx.out_dir,
        name="tess_wasp18b_lc_1d",
        data_arr=flux,
        nodata="NaN",
        sigma_arr=flux_err,
        method="Official NASA/MIT TESS SPOC pipeline `PDCSAP_FLUX_ERR` 1-sigma photometric uncertainty column (HDU 1 BINTABLE).",
        units_note="e-/s",
        fill_missing_valid_with_median=True,
    )
    return [
        save_sample_array(
            ctx,
            name="tess_wasp18b_lc_1d",
            arr=flux,
            axes=["cadence"],
            nodata="NaN",
            source_name="NASA MAST TESS Sector 1 TIC 25155310 (WASP-18b) 2-min Light Curve (`stpubdata` AWS Open Data)",
            source_url=url,
            license_or_origin="Public Domain (NASA / MIT / STScI MAST)",
            description=(
                f"1D 2-minute cadence TESS exoplanet transit light curve ({nrows} float32 e-/s samples): "
                "periodic ultra-short-period hot-Jupiter primary transits and secondary eclipses of WASP-18b, "
                "~9.4% momentum-dump/orbit-gap NaNs, and photon-counting shot noise."
            ),
            regime_tags=["1d", "float32", "astrophysics", "exoplanet_transit", "time_series", "1d_gaps", "native_sigma"],
            standard_error=se,
        )
    ]


def build_argo_profiles(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = SIGMA_EXP_SRC["argo_5905023_prof_url"]
    raw_nc, clean = _load_or_download_raw(ctx, "5905023_prof.nc", url, timeout=max(ctx.timeout, 120.0))
    try:
        vmap = _parse_netcdf3_classic_vars(
            raw_nc.read_bytes(),
            ["TEMP_ADJUSTED", "TEMP_ADJUSTED_ERROR", "PSAL_ADJUSTED", "PSAL_ADJUSTED_ERROR"],
        )

        def _clean_argo(a: np.ndarray) -> np.ndarray:
            f = np.ascontiguousarray(a, dtype="<f4")
            return np.where((f >= np.float32(90000.0)) | ~np.isfinite(f), np.float32(np.nan), f)

        temp = _clean_argo(vmap["TEMP_ADJUSTED"])
        temp_err = _clean_argo(vmap["TEMP_ADJUSTED_ERROR"])
        psal = _clean_argo(vmap["PSAL_ADJUSTED"])
        psal_err = _clean_argo(vmap["PSAL_ADJUSTED_ERROR"])

        temp_se = build_companion_standard_error(
            ctx.out_dir,
            name="argo_socean_temp_2d",
            data_arr=temp,
            nodata="NaN",
            sigma_arr=temp_err,
            method="Official delayed-mode Argo QC `TEMP_ADJUSTED_ERROR` per-sample temperature uncertainty array.",
            units_note="degC (ITS-90)",
            fill_missing_valid_with_median=True,
        )
        psal_se = build_companion_standard_error(
            ctx.out_dir,
            name="argo_socean_psal_2d",
            data_arr=psal,
            nodata="NaN",
            sigma_arr=psal_err,
            method="Official delayed-mode Argo QC `PSAL_ADJUSTED_ERROR` per-sample practical salinity uncertainty array.",
            units_note="PSU (PSS-78)",
            fill_missing_valid_with_median=True,
        )
        return [
            save_sample_array(
                ctx,
                name="argo_socean_temp_2d",
                arr=temp,
                axes=["profile", "pressure_level"],
                nodata="NaN",
                source_name="Argo GDAC / CSIRO Delayed-Mode Southern Ocean Float WMO 5905023 (`5905023_prof.nc`)",
                source_url=url,
                license_or_origin="CC BY 4.0 (International Argo Program / CSIRO)",
                description=(
                    f"2D delayed-mode Southern Ocean Argo vertical temperature section ({temp.shape[0]} profiles x "
                    f"{temp.shape[1]} pressure levels, float32 degC, ~28% bottom/depth-padding NaNs)."
                ),
                regime_tags=["2d", "float32", "ocean_profiles", "vertical_curtain", "native_sigma"],
                standard_error=temp_se,
            ),
            save_sample_array(
                ctx,
                name="argo_socean_psal_2d",
                arr=psal,
                axes=["profile", "pressure_level"],
                nodata="NaN",
                source_name="Argo GDAC / CSIRO Delayed-Mode Southern Ocean Float WMO 5905023 (`5905023_prof.nc`)",
                source_url=url,
                license_or_origin="CC BY 4.0 (International Argo Program / CSIRO)",
                description=(
                    f"2D delayed-mode Southern Ocean Argo vertical practical salinity section ({psal.shape[0]} profiles x "
                    f"{psal.shape[1]} pressure levels, float32 PSU, ~28% bottom/depth-padding NaNs)."
                ),
                regime_tags=["2d", "float32", "ocean_profiles", "vertical_curtain", "native_sigma"],
                standard_error=psal_se,
            ),
        ]
    finally:
        if clean:
            maybe_cleanup_raw(ctx, [raw_nc])


def build_desi_spectra(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    url = SIGMA_EXP_SRC["desi_edr_25909_url"]
    shape = tuple(int(v) for v in SIGMA_EXP_SRC["desi_edr_25909_shape"])
    nbytes = int(np.prod(shape)) * 4
    flux_off = int(SIGMA_EXP_SRC["desi_edr_25909_flux_offset"])
    ivar_off = int(SIGMA_EXP_SRC["desi_edr_25909_ivar_offset"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_flux = pool.submit(
            http_request,
            url,
            headers={"Range": f"bytes={flux_off}-{flux_off + nbytes - 1}"},
            timeout=max(ctx.timeout, 120.0),
        )
        f_ivar = pool.submit(
            http_request,
            url,
            headers={"Range": f"bytes={ivar_off}-{ivar_off + nbytes - 1}"},
            timeout=max(ctx.timeout, 120.0),
        )
        flux = np.ascontiguousarray(np.frombuffer(f_flux.result(), dtype=">f4").reshape(shape), dtype="<f4")
        ivar = np.ascontiguousarray(np.frombuffer(f_ivar.result(), dtype=">f4").reshape(shape), dtype="<f4")

    valid_obs = (ivar > 0.0) & np.isfinite(ivar) & np.isfinite(flux)
    flux = np.where(valid_obs, flux, np.float32(np.nan))
    sigma = np.where(
        valid_obs,
        np.float32(1.0) / np.sqrt(np.maximum(ivar, np.float32(1e-30))),
        np.float32(np.nan),
    )
    se = build_companion_standard_error(
        ctx.out_dir,
        name="desi_galaxy_spectra_2d",
        data_arr=flux,
        nodata="NaN",
        sigma_arr=sigma,
        method=(
            "Official DESI Early Data Release inverse-variance HDU `B_IVAR`: `sigma = 1 / sqrt(B_IVAR)` "
            "(unobserved fibers and masked cosmic-ray pixels with `B_IVAR == 0` mapped to `NaN`)."
        ),
        units_note="10^-17 erg / (s cm^2 Angstrom)",
        fill_missing_valid_with_median=False,
    )
    return [
        save_sample_array(
            ctx,
            name="desi_galaxy_spectra_2d",
            arr=flux,
            axes=["target", "wavelength"],
            nodata="NaN",
            source_name="DESI Early Data Release SV3 Dark Tile 25909 Blue Coadd Spectra (`coadd-sv3-dark-25909.fits`)",
            source_url=url,
            license_or_origin="CC BY 4.0 (DESI Collaboration / NOIRLab / NERSC)",
            description=(
                f"2D spectroscopic galaxy/quasar blue-arm coadd matrix ({shape[0]} targets x {shape[1]} 0.8-A wavelength bins, "
                "float32): continuum + redshifted emission/absorption lines + sky-subtraction noise spikes."
            ),
            regime_tags=["2d", "float32", "astrophysics", "spectroscopy", "zero_crossing", "native_sigma"],
            standard_error=se,
        )
    ]


def build_noaa_oisst(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    base = SIGMA_EXP_SRC["noaa_oisst_base"]
    dates: List[str] = SIGMA_EXP_SRC["noaa_oisst_dates"]
    stride = 1 if full else int(SIGMA_EXP_SRC["noaa_oisst_spatial_stride"])
    tasks = [(i, d, ctx.raw_dir / "noaa_oisst" / f"oisst-avhrr-v02r01.{d}.nc") for i, d in enumerate(dates)]
    raw_files = [t[2] for t in tasks]
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda t: download_to_file(f"{base}/oisst-avhrr-v02r01.{t[1]}.nc", t[2], timeout=max(ctx.timeout, 90.0)), tasks))

        sst_days: List[np.ndarray] = []
        err_days: List[np.ndarray] = []
        for _i, _d, p in tasks:
            if netCDF4 is not None:
                ds = netCDF4.Dataset(p)
                ds.set_auto_maskandscale(False)
                sst_v = np.asarray(ds.variables["sst"][0, 0, ::stride, ::stride], dtype=np.int16)
                err_v = np.asarray(ds.variables["err"][0, 0, ::stride, ::stride], dtype=np.int16)
                ds.close()
            elif h5py is not None:
                with h5py.File(p, "r") as f:
                    sst_v = np.asarray(f["sst"][0, 0, ::stride, ::stride], dtype=np.int16)
                    err_v = np.asarray(f["err"][0, 0, ::stride, ::stride], dtype=np.int16)
            else:
                raise RuntimeError("Reading NOAA OISST v2.1 NetCDF4 requires `netCDF4` or `h5py`.")
            sst_days.append(sst_v)
            err_days.append(err_v)

        sst_cube = np.stack(sst_days, axis=0)
        err_raw = np.stack(err_days, axis=0)
        err_sigma = np.where((sst_cube != -999) & (err_raw > 0), err_raw.astype(np.float32), np.float32(np.nan))
        se = build_companion_standard_error(
            ctx.out_dir,
            name="noaa_oisst_3d",
            data_arr=sst_cube,
            nodata=-999,
            sigma_arr=err_sigma,
            method="Official NOAA OISST v2.1 optimum-interpolation analysis standard error (`err` variable in matching `0.01 degC` units).",
            units_note="0.01 degC scaled int16 units (`scale_factor = 0.01`)",
            fill_missing_valid_with_median=True,
        )
        return [
            save_sample_array(
                ctx,
                name="noaa_oisst_3d",
                arr=sst_cube,
                axes=["day", "lat", "lon"],
                nodata=-999,
                source_name="NOAA NCEI Daily Optimum Interpolation Sea Surface Temperature v2.1 (2024-07-01..16, AWS Open Data)",
                source_url=f"{base}/oisst-avhrr-v02r01.{dates[0]}.nc",
                license_or_origin="Public Domain (NOAA NCEI)",
                description=(
                    f"3D 16-day global ocean sea surface temperature analysis ({sst_cube.shape[0]}x{sst_cube.shape[1]}x"
                    f"{sst_cube.shape[2]}, scaled int16 in 0.01 degC, ~33.6% continental land-mask `-999` fill)."
                ),
                regime_tags=["3d", "int16", "ocean_sst", "land_mask", "time_series", "native_sigma"],
                standard_error=se,
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, raw_files)


def build_itslive_glacier(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    base = SIGMA_EXP_SRC["itslive_jakobshavn_base"]
    cys = [int(v) for v in SIGMA_EXP_SRC["itslive_chunk_y"]]
    cxs = [int(v) for v in SIGMA_EXP_SRC["itslive_chunk_x"]]
    cshape = tuple(int(v) for v in SIGMA_EXP_SRC["itslive_chunk_shape"])
    nt_keep = int(SIGMA_EXP_SRC["itslive_time_steps"])

    coords = [(iy, cy, ix, cx) for iy, cy in enumerate(cys) for ix, cx in enumerate(cxs)]

    def fetch_tile(item: Tuple[int, int, int, int]) -> Tuple[int, int, np.ndarray, np.ndarray]:
        iy, cy, ix, cx = item
        raw_v = http_request(f"{base}/v/0.{cy}.{cx}", timeout=max(ctx.timeout, 120.0))
        raw_e = http_request(f"{base}/v_error/0.{cy}.{cx}", timeout=max(ctx.timeout, 120.0))
        v_tile = np.frombuffer(_blosc1_zlib_decompress(raw_v), dtype="<i2").reshape(cshape)
        e_tile = np.frombuffer(_blosc1_zlib_decompress(raw_e), dtype="<i2").reshape(cshape)
        return iy, ix, v_tile, e_tile

    with ThreadPoolExecutor(max_workers=6) as pool:
        tiles = list(pool.map(fetch_tile, coords))

    ny = len(cys) * cshape[1]
    nx = len(cxs) * cshape[2]
    v_full = np.empty((cshape[0], ny, nx), dtype="<i2")
    e_full = np.empty((cshape[0], ny, nx), dtype="<i2")
    for iy, ix, vt, et in tiles:
        ys = slice(iy * cshape[1], (iy + 1) * cshape[1])
        xs = slice(ix * cshape[2], (ix + 1) * cshape[2])
        v_full[:, ys, xs] = vt
        e_full[:, ys, xs] = et

    if not full:
        valid_counts = (v_full != -32767).sum(axis=(1, 2))
        top_idx = np.sort(np.argsort(-valid_counts, kind="stable")[:nt_keep])
        v_cube = np.ascontiguousarray(v_full[top_idx])
        e_cube = np.ascontiguousarray(e_full[top_idx])
    else:
        v_cube = np.ascontiguousarray(v_full[:2048])
        e_cube = np.ascontiguousarray(e_full[:2048])

    e_sigma = np.where((v_cube != -32767) & (e_cube > 0) & (e_cube != -32767), e_cube.astype(np.float32), np.float32(np.nan))
    se = build_companion_standard_error(
        ctx.out_dir,
        name="itslive_glacier_vel_3d",
        data_arr=v_cube,
        nodata=-32767,
        sigma_arr=e_sigma,
        method="Official NASA MEaSUREs ITS_LIVE v2 per-pair image-correlation velocity uncertainty (`v_error`, m/yr).",
        units_note="m/yr integer ice-surface speed",
        fill_missing_valid_with_median=True,
    )
    return [
        save_sample_array(
            ctx,
            name="itslive_glacier_vel_3d",
            arr=v_cube,
            axes=["observation", "y", "x"],
            nodata=-32767,
            source_name="NASA MEaSUREs ITS_LIVE v2 Jakobshavn Isbrae Ice Velocity Cube (`X-250000_Y-2250000.zarr`, AWS Open Data)",
            source_url=f"{base}/.zmetadata",
            license_or_origin="Public Domain (NASA JPL MEaSUREs ITS_LIVE)",
            description=(
                f"3D multi-sensor Greenland outlet-glacier ice-velocity stack ({v_cube.shape[0]} scenes x "
                f"{v_cube.shape[1]}x{v_cube.shape[2]} 120-m pixels, int16 m/yr, ~4.2% correlation-drop `-32767` gaps)."
            ),
            regime_tags=["3d", "int16", "cryosphere", "glacier_velocity", "irregular_time_series", "native_sigma"],
            standard_error=se,
        )
    ]


def build_cryoem_emdb(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    u1 = SIGMA_EXP_SRC["emdb_17000_half1_url"]
    u2 = SIGMA_EXP_SRC["emdb_17000_half2_url"]
    p1, clean1 = _load_or_download_raw(ctx, "emd_17000_half_map_1.map.gz", u1, timeout=max(ctx.timeout, 180.0))
    p2, clean2 = _load_or_download_raw(ctx, "emd_17000_half_map_2.map.gz", u2, timeout=max(ctx.timeout, 180.0))
    try:
        def _read_mrc_gz(p: Path) -> np.ndarray:
            with gzip.open(p, "rb") as gf:
                hdr = gf.read(1024)
                nx, ny, nz, mode = struct.unpack_from("<iiii", hdr, 0)
                if mode != 2:
                    raise RuntimeError(f"Expected MRC mode 2 (float32), got {mode}")
                nsymbt = struct.unpack_from("<i", hdr, 92)[0]
                if nsymbt > 0:
                    gf.read(nsymbt)
                vol_bytes = gf.read(nx * ny * nz * 4)
            return np.frombuffer(vol_bytes, dtype="<f4").reshape(nz, ny, nx)

        h1 = _read_mrc_gz(p1)
        h2 = _read_mrc_gz(p2)
        if not full:
            crop_bounds = [int(v) for v in SIGMA_EXP_SRC["emdb_17000_crop"]]
            if len(crop_bounds) == 2:
                c0, c1 = crop_bounds
                h1 = h1[c0:c1, c0:c1, c0:c1]
                h2 = h2[c0:c1, c0:c1, c0:c1]
            else:
                z0, z1, y0, y1, x0, x1 = crop_bounds
                h1 = h1[z0:z1, y0:y1, x0:x1]
                h2 = h2[z0:z1, y0:y1, x0:x1]

        coadd = np.ascontiguousarray(0.5 * (h1 + h2), dtype="<f4")
        half_diff_sq = (0.5 * (h1.astype(np.float64) - h2.astype(np.float64))) ** 2
        local_sigma = np.sqrt(np.maximum(_boxcar_mean_3d(half_diff_sq, width=5), 1e-30)).astype("<f4")

        se = build_companion_standard_error(
            ctx.out_dir,
            name="emdb_cryoem_map_3d",
            data_arr=coadd,
            nodata=None,
            sigma_arr=local_sigma,
            method=(
                "Gold-standard independent cryo-EM half-map difference variance: "
                "`sigma(r) = sqrt(mean_{5x5x5}((0.5 * (H1 - H2))^2))` for `M = 0.5 * (H1 + H2)`."
            ),
            units_note="cryo-EM electrostatic potential density units",
            fill_missing_valid_with_median=True,
        )
        return [
            save_sample_array(
                ctx,
                name="emdb_cryoem_map_3d",
                arr=coadd,
                axes=["z", "y", "x"],
                nodata=None,
                source_name="EMDB EMD-17000 Cryo-EM Gold-Standard Half-Map Reconstruction (`files.wwpdb.org`, CC0)",
                source_url=u1,
                license_or_origin="CC0 1.0 Public Domain (EMDB / wwPDB)",
                description=(
                    f"3D cryo-electron microscopy gold-standard coadded density volume ({coadd.shape[0]}x{coadd.shape[1]}x"
                    f"{coadd.shape[2]}, float32): high-contrast macromolecular core surrounded by solvent/vitreous-ice shot noise."
                ),
                regime_tags=["3d", "float32", "cryo_em", "structural_biology", "zero_crossing", "no_nodata", "native_sigma"],
                standard_error=se,
            )
        ]
    finally:
        cleanup = [p for p, c in [(p1, clean1), (p2, clean2)] if c]
        maybe_cleanup_raw(ctx, cleanup)


MEDICAL_CT_ABDO_URL = "https://raw.githubusercontent.com/niivue/niivue-demo-images/main/CT_Abdo.nii.gz"
POROTOMO_DASV_URL = "https://nrel-pds-porotomo.s3.amazonaws.com/DAS/H5/DASV/20160321/PoroTomo_iDAS025_160321000017.h5"
MBARI_MARS_WAV_URL = "https://pacific-sound-256khz-2022.s3.amazonaws.com/01/MARS_20220101_000507.wav"
SDRBENCH_NYX_URL = "https://huggingface.co/datasets/sdrbench/nyx/resolve/main/512x512x512/baryon_density.f32"
SDRBENCH_MIRANDA_URL = "https://huggingface.co/datasets/sdrbench/miranda/resolve/main/256x384x384/density.d64"
SDRBENCH_EXAFEL_RAW_URL = "https://huggingface.co/datasets/sdrbench/exafel/resolve/main/10x32x185x388/smd-cxif5315-r169-raw.u16"
SDRBENCH_EXAFEL_DARK_URL = "https://huggingface.co/datasets/sdrbench/exafel/resolve/main/10x32x185x388/smd-cxif5315-r129-dark.u16"


def build_medical_ct_3d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    raw_gz = ctx.raw_dir / "CT_Abdo.nii.gz"
    download_to_file(MEDICAL_CT_ABDO_URL, raw_gz, timeout=max(ctx.timeout, 90.0))
    try:
        nii_bytes = gzip.decompress(raw_gz.read_bytes())
        dims = struct.unpack_from("<8h", nii_bytes, 40)
        datatype, _ = struct.unpack_from("<hh", nii_bytes, 70)
        vox_offset = int(struct.unpack_from("<f", nii_bytes, 108)[0])
        if datatype != 4:
            raise RuntimeError(f"Expected int16 NIfTI datatype=4 in CT_Abdo.nii.gz, got {datatype}")
        nx, ny, nz = int(dims[1]), int(dims[2]), int(dims[3])
        n_vox = nx * ny * nz
        ct_arr = np.frombuffer(nii_bytes, dtype="<i2", count=n_vox, offset=vox_offset).reshape((nz, ny, nx)).copy()
        if not full:
            ct_arr = np.ascontiguousarray(ct_arr)
        return [
            save_sample_array(
                ctx,
                name="medical_ct_abdo_3d",
                arr=ct_arr,
                axes=["z", "y", "x"],
                nodata=-1024,
                source_name="Clinical Abdominal X-Ray Computed Tomography (`CT_Abdo.nii.gz`, NiiVue / TCIA Open Data)",
                source_url=MEDICAL_CT_ABDO_URL,
                license_or_origin="BSD-2-Clause / Open Clinical Demo (niivue-demo-images)",
                description=(
                    f"3D clinical abdominal X-ray CT volume ({nz}x{ny}x{nx}, int16 Hounsfield units [-1024, +3302]): "
                    "out-of-FOV -1024 padding, -1000 HU lung/bowel air, 0..+80 HU soft tissue, and dense vertebral bone."
                ),
                regime_tags=["3d", "int16", "medical", "ct_hounsfield", "sentinel_nodata"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_gz])


def build_porotomo_das_2d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    import netCDF4

    raw_h5 = ctx.raw_dir / "PoroTomo_iDAS025_160321000017.h5"
    download_to_file(POROTOMO_DASV_URL, raw_h5, timeout=max(ctx.timeout, 120.0))
    try:
        with netCDF4.Dataset(str(raw_h5), "r") as ds:
            n_t = 16384 if full else 4096
            das = np.ascontiguousarray(ds.variables["das"][:n_t, :], dtype=np.float32)  # (time, channel)
        return [
            save_sample_array(
                ctx,
                name="porotomo_das_2d",
                arr=das,
                axes=["time", "channel"],
                nodata=None,
                source_name="DOE OEDI PoroTomo Natural Laboratory Borehole Fiber-Optic DAS (`iDAS025`, Brady Hot Springs NV)",
                source_url=POROTOMO_DASV_URL,
                license_or_origin="CC BY 4.0 / US DOE Open Energy Data Initiative (AWS Open Data)",
                description=(
                    f"2D vertical borehole fiber-optic Distributed Acoustic Sensing strain-rate array ({das.shape[0]}x{das.shape[1]}, "
                    "float32, 1 kHz x 384 channels): propagating seismic waves + optical phase noise."
                ),
                regime_tags=["2d", "float32", "geophysics", "fiber_optic_das", "zero_crossing"],
            )
        ]
    finally:
        maybe_cleanup_raw(ctx, [raw_h5])


def build_mbari_acoustics_1d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    n_samples = 4_194_304 if full else 2_097_152  # 8.192 s @ 256 kHz (exact 24-bit signed PCM)
    data_offset = 344
    n_bytes = n_samples * 3
    pcm24 = http_request(
        MBARI_MARS_WAV_URL,
        headers={"Range": f"bytes={data_offset}-{data_offset + n_bytes - 1}"},
        timeout=max(ctx.timeout, 90.0),
    )
    if len(pcm24) != n_bytes:
        raise RuntimeError(f"Expected {n_bytes} bytes from MBARI WAV Range request, got {len(pcm24)}")
    u24 = np.frombuffer(pcm24, dtype=np.uint8).reshape((n_samples, 3))
    s24 = (
        u24[:, 0].astype(np.int32)
        | (u24[:, 1].astype(np.int32) << 8)
        | (u24[:, 2].astype(np.int32) << 16)
    )
    s24 = np.ascontiguousarray(np.where(s24 >= (1 << 23), s24 - (1 << 24), s24).astype(np.int32))
    return [
        save_sample_array(
            ctx,
            name="mbari_hydrophone_1d",
            arr=s24,
            axes=["sample"],
            nodata=None,
            source_name="MBARI MARS Deep-Ocean Cabled Observatory 256 kHz Passive Acoustic Hydrophone (AWS Open Data)",
            source_url=MBARI_MARS_WAV_URL,
            license_or_origin="CC BY 4.0 (Monterey Bay Aquarium Research Institute)",
            description=(
                f"1D 256 kHz 24-bit deep-sea cabled-observatory passive acoustic waveform ({n_samples} samples, int32): "
                "Monterey Canyon ambient ocean acoustics, marine-mammal vocalizations, and transducer DC offset."
            ),
            regime_tags=["1d", "int32", "geophysics", "ocean_acoustics", "24bit_in_int32"],
        )
    ]


def build_sdrbench_hydro_dns(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    # 1. LBNL NYX AMR cosmological hydrodynamics baryon overdensity (`512^3` float32, z=250..258 slab)
    nz_nyx = 16 if full else 8
    nyx_off = 250 * 512 * 512 * 4
    nyx_len = nz_nyx * 512 * 512 * 4
    nyx_bytes = http_request(
        SDRBENCH_NYX_URL,
        headers={"Range": f"bytes={nyx_off}-{nyx_off + nyx_len - 1}"},
        timeout=max(ctx.timeout, 90.0),
    )
    if len(nyx_bytes) != nyx_len:
        raise RuntimeError(f"Expected {nyx_len} bytes for NYX slab, got {len(nyx_bytes)}")
    nyx_arr = np.frombuffer(nyx_bytes, dtype="<f4").reshape((nz_nyx, 512, 512)).copy()

    # 2. LLNL Miranda Rayleigh-Taylor compressible hydrodynamics density (`256x384x384` float64, z=122..134 mixing zone)
    nz_mir = 24 if full else 12
    mir_off = 122 * 384 * 384 * 8
    mir_len = nz_mir * 384 * 384 * 8
    mir_bytes = http_request(
        SDRBENCH_MIRANDA_URL,
        headers={"Range": f"bytes={mir_off}-{mir_off + mir_len - 1}"},
        timeout=max(ctx.timeout, 90.0),
    )
    if len(mir_bytes) != mir_len:
        raise RuntimeError(f"Expected {mir_len} bytes for Miranda slab, got {len(mir_bytes)}")
    mir_arr = np.frombuffer(mir_bytes, dtype="<f8").reshape((nz_mir, 384, 384)).copy()

    return [
        save_sample_array(
            ctx,
            name="nyx_baryon_density_3d",
            arr=nyx_arr,
            axes=["z", "y", "x"],
            nodata=None,
            source_name="DOE SDRBench LBNL NYX Cosmological Hydrodynamics (`baryon_density`, 512^3 AMR)",
            source_url=SDRBENCH_NYX_URL,
            license_or_origin="SDRBench Open Scientific Benchmark (LBNL / ANL)",
            description=(
                f"3D cosmological hydrodynamics baryon overdensity slab ({nz_nyx}x512x512, float32): "
                "smooth cosmic voids (0.14) and filamentary sheets punctuated by 14,000x dense halo cores."
            ),
            regime_tags=["3d", "float32", "simulation", "cosmology_hydro", "positive_only", "high_dynamic_range"],
        ),
        save_sample_array(
            ctx,
            name="miranda_density_3d",
            arr=mir_arr,
            axes=["z", "y", "x"],
            nodata=None,
            source_name="DOE SDRBench LLNL Miranda Rayleigh-Taylor Instability DNS (`density`, float64)",
            source_url=SDRBENCH_MIRANDA_URL,
            license_or_origin="SDRBench Open Scientific Benchmark (LLNL / ANL)",
            description=(
                f"3D double-precision Rayleigh-Taylor turbulent mixing-zone fluid density ({nz_mir}x384x384, float64): "
                "multi-scale Kelvin-Helmholtz roll-ups between rho=1.0 and rho=3.0 fluids."
            ),
            regime_tags=["3d", "float64", "simulation", "turbulence_dns", "smooth_pde"],
        ),
    ]


def build_exafel_detector_4d(ctx: DownloadContext, full: bool) -> List[Dict[str, Any]]:
    n_ev = 8 if full else 4
    ev_elems = 32 * 185 * 388
    raw_len = n_ev * ev_elems * 2
    dark_len = 10 * ev_elems * 2

    raw_bytes = http_request(
        SDRBENCH_EXAFEL_RAW_URL,
        headers={"Range": f"bytes=0-{raw_len - 1}"},
        timeout=max(ctx.timeout, 120.0),
    )
    dark_bytes = http_request(
        SDRBENCH_EXAFEL_DARK_URL,
        headers={"Range": f"bytes=0-{dark_len - 1}"},
        timeout=max(ctx.timeout, 120.0),
    )
    if len(raw_bytes) != raw_len or len(dark_bytes) != dark_len:
        raise RuntimeError(f"Unexpected ExaFEL byte lengths: raw={len(raw_bytes)}, dark={len(dark_bytes)}")

    exa_arr = np.frombuffer(raw_bytes, dtype="<u2").reshape((n_ev, 32, 185, 388)).copy()
    dark_arr = np.frombuffer(dark_bytes, dtype="<u2").reshape((10, 32, 185, 388))
    dark_sigma = np.std(dark_arr.astype(np.float64), axis=0, ddof=1).astype(np.float32)

    se = build_companion_standard_error(
        ctx.out_dir,
        name="exafel_diffraction_4d",
        data_arr=exa_arr,
        nodata=None,
        sigma_arr=dark_sigma,
        method=(
            "Per-pixel sample standard deviation across the 10-event SLAC LCLS CXI CSPAD dark-pedestal calibration run "
            "(`smd-cxif5315-r129-dark.u16`, shape 32x185x388)."
        ),
        units_note="detector ADU counts",
        fill_missing_valid_with_median=True,
    )
    return [
        save_sample_array(
            ctx,
            name="exafel_diffraction_4d",
            arr=exa_arr,
            axes=["event", "panel", "y", "x"],
            nodata=None,
            source_name="SLAC LCLS CXI 32-Panel CSPAD X-Ray Free-Electron Laser Diffraction (`cxif5315`, SDRBench)",
            source_url=SDRBENCH_EXAFEL_RAW_URL,
            license_or_origin="SDRBench Open Scientific Benchmark (SLAC LCLS / ANL)",
            description=(
                f"4D X-ray free-electron laser serial femtosecond crystallography detector frames ({n_ev}x32x185x388, uint16) "
                "paired with per-pixel dark-pedestal detector noise map (`sigma/exafel_diffraction_4d_sigma.npy`)."
            ),
            regime_tags=["4d", "uint16", "microscopy", "xfel_diffraction", "spiky_peaks", "native_sigma"],
            standard_error=se,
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
        recipe_inputs={"url": JASON3_SGDR_URL, "wvf_rows": 4096, "with_native_sigma": True},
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
        recipe_inputs={"url": CLOUDNET_URL, "with_native_sigma": True},
        outputs=[
            {"name": "cloudnet_radar_z_2d", "ndim": 2, "dtype": "float32"},
            {"name": "cloudnet_lidar_beta_2d", "ndim": 2, "dtype": "float32"},
        ],
        builder=build_cloudnet,
    ),
    DatasetSpec(
        group="goes18_limb",
        domain="eo",
        description="3D GOES-18 6-hr (36 x 10-min) cloud-top height time series crossing Earth's circular outer-space limb",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=52.5,
        recipe_inputs={"keys": GOES18_ACHAF_KEYS, "crop": [80, 336, 180, 436]},
        outputs=[
            {"name": "goes18_abi_limb_3d", "ndim": 3, "dtype": "uint16"},
        ],
        builder=build_goes18_limb,
    ),
    DatasetSpec(
        group="goes18_rrqpe",
        domain="eo",
        description="3D GOES-18 6-hr (36 x 10-min) sparse-zero precipitation time series (~75% exact 0 + moving rain cores)",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=43.0,
        recipe_inputs={"keys": GOES18_RRQPE_KEYS, "crop": [2944, 3200, 64, 320]},
        outputs=[
            {"name": "goes18_abi_rrqpe_3d", "ndim": 3, "dtype": "uint16"},
        ],
        builder=build_goes18_rrqpe,
    ),
    DatasetSpec(
        group="sentinel2",
        domain="sits",
        description="4D Sentinel-2 L2A 10m multispectral time series (32 dates x 4 bands, native uint16, COG Range reads)",
        source_name="Element84 sentinel-cogs (AWS Open Data)",
        license_or_origin="Copernicus Open Access",
        approx_download_mb=45.0,
        recipe_inputs={"scenes": SENTINEL2_SCENES, "bands": SENTINEL2_BANDS, "tile": 18, "side": 128},
        outputs=[
            {"name": "sentinel2_l2a_4d", "ndim": 4, "dtype": "uint16"},
        ],
        builder=build_sentinel2_uint16,
    ),
    DatasetSpec(
        group="noaa_ssh",
        domain="eo",
        description="3D 64-day multi-satellite altimetry Sea Level Anomaly time series (float64, Western Atlantic coastal NaN)",
        source_name="NOAA CoastWatch ERDDAP",
        license_or_origin="Public Domain",
        approx_download_mb=3.9,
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
        description="4D GOES-18 48-minute mesoscale IR time series (48 x 4 bands x 128x128; 12/14-bit int16)",
        source_name="NOAA GOES-18 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=66.0,
        recipe_inputs={"keys": GOES18_RADM_KEYS, "side": 128},
        outputs=[
            {"name": "goes18_abi_radm_4d", "ndim": 4, "dtype": "int16"},
        ],
        builder=build_goes18_radm_4d,
    ),
    DatasetSpec(
        group="hls_s30",
        domain="sits",
        description="4D 32-date NASA HLS S30 ARD time series (int16, diagonal -9999 swath edges) + 3D uint8 Fmask",
        source_name="Microsoft Planetary Computer (NASA HLS)",
        license_or_origin="Public Data",
        approx_download_mb=9.0,
        recipe_inputs={"items": HLS_T35VLG_ITEMS, "bands": HLS_BANDS, "tile": 4, "crop": [0, 128, 128, 256]},
        outputs=[
            {"name": "hls_s30_ard_4d", "ndim": 4, "dtype": "int16"},
            {"name": "hls_s30_fmask_3d", "ndim": 3, "dtype": "uint8"},
        ],
        builder=build_hls_s30_4d,
    ),
    DatasetSpec(
        group="hls_s30_sits",
        domain="sits",
        description="4D 64-date (1-year) seasonal Satellite Image Time Series (all-weather & Fmask cloud-masked, int16)",
        source_name="Microsoft Planetary Computer (NASA HLS)",
        license_or_origin="Public Data",
        approx_download_mb=13.0,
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
        description="4D 32-pass (1+ yr) UTM-aligned dual-pol Sentinel-1 SAR RTC time series (VV/VH, float32 speckle)",
        source_name="Microsoft Planetary Computer (Sentinel-1 RTC)",
        license_or_origin="Copernicus Open Data",
        approx_download_mb=32.0,
        recipe_inputs={"items": S1_RTC_ITEMS, "pols": S1_POLS, "utm": [S1_TARGET_UTM_X, S1_TARGET_UTM_Y], "side": 128},
        outputs=[
            {"name": "sentinel1_rtc_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_sentinel1_rtc_4d,
    ),
    DatasetSpec(
        group="cris_fs",
        domain="eo",
        description="4D NOAA-20 JPSS CrIS hyperspectral IR sounder (16 scans, LWIR positive + SWIR zero-crossing float32)",
        source_name="NOAA-20 JPSS (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=61.1,
        recipe_inputs={"keys": CRIS_FS_KEYS, "with_native_sigma": True},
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
        recipe_inputs={"url": TROPOMI_CO_URL, "ak_slice": [122, 250], "with_native_sigma": True},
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
        description="4D 36-month CMIP6 ocean potential temperature (depth-varying bathymetry NaNs) + BitRound(11) companion",
        source_name="CMIP6 NASA-GISS (AWS Open Data cmip6-pds)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=130.0,
        recipe_inputs={"base": CMIP6_OCEAN_BASE, "n_chunks": 6, "crop": [92, 124, 176, 224], "keepbits": 11},
        outputs=[
            {"name": "cmip6_ocean_thetao_4d", "ndim": 4, "dtype": "float32"},
            {"name": "cmip6_ocean_thetao_bitround_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_cmip6_ocean_4d,
    ),
    DatasetSpec(
        group="wb2_ifs_ens",
        domain="eo",
        description="5D WeatherBench2 ECMWF IFS ensemble 10m U-wind (init=4, member=8, lead=32 x 6h, lon=64, lat=32; float32)",
        source_name="Google Cloud WeatherBench2 (Zarr)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=43.0,
        recipe_inputs={"base": WB2_IFS_ENS_BASE, "leads": 32, "members": 8},
        outputs=[
            {"name": "wb2_ifs_ens_5d", "ndim": 5, "dtype": "float32"},
        ],
        builder=build_wb2_ifs_ens_5d,
    ),
    DatasetSpec(
        group="tessera",
        domain="embeddings",
        description="4D TESSERA annual 128-D foundation-model embeddings (all 9 yrs 2017-2025, int8) + 3D float32 scales",
        source_name="Cambridge TESSERA v1 (Source Cooperative)",
        license_or_origin="Open Data",
        approx_download_mb=51.8,
        recipe_inputs={"base": TESSERA_BASE, "grid": TESSERA_GRID, "years": TESSERA_YEARS, "crop": [400, 64, 200, 128]},
        outputs=[
            {"name": "tessera_embeddings_4d", "ndim": 4, "dtype": "int8"},
            {"name": "tessera_scales_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_tessera_4d,
    ),
    DatasetSpec(
        group="tessera_v2",
        domain="embeddings",
        description="4D TESSERA v2-2B-L Matryoshka embeddings (float32 + ADR-031 int8, [year, band, y, x]) with Matryoshka-weighted sigma maps",
        source_name="Cambridge TESSERA v2-2B-L (Source Cooperative)",
        license_or_origin="CC0-1.0",
        approx_download_mb=24.0,
        recipe_inputs={
            "base": TESSERA_V2_BASE,
            "grid": TESSERA_GRID,
            "years": TESSERA_V2_YEARS,
            "crop": [400, 64, 200, 64],
            "sigma_obs": TESSERA_V2_SIGMA_OBS,
            "matryoshka_depths": [4, 16, 32, 64, 128],
        },
        outputs=[
            {"name": "tessera_v2_matryoshka_4d", "ndim": 4, "dtype": "float32"},
            {"name": "tessera_v2_matryoshka_int8_4d", "ndim": 4, "dtype": "int8"},
        ],
        builder=build_tessera_v2_matryoshka_4d,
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
        description="3D OpenNeuro T1w structural brain MRI + 4D 121-TR BOLD functional brain MRI time series (int16)",
        source_name="OpenNeuro (AWS Open Data)",
        license_or_origin="CC0 / PDDL",
        approx_download_mb=29.9,
        recipe_inputs={"t1w": OPENNEURO_T1W_URL, "bold": OPENNEURO_BOLD_URL, "t1_crop": [32, 160, 16, 176], "bold_crop": [16, 48, 8, 56]},
        outputs=[
            {"name": "openneuro_mri_t1w_3d", "ndim": 3, "dtype": "int16"},
            {"name": "openneuro_fmri_bold_4d", "ndim": 4, "dtype": "int16"},
        ],
        builder=build_medical_mri,
    ),
    DatasetSpec(
        group="umbra_sar_slc",
        domain="eo",
        description="2D Umbra X-band Spotlight SAR Single-Look Complex (Melbourne, native RE32F_IM32F complex64)",
        source_name="Umbra Space Open Data (AWS Open Data)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=41.3,
        recipe_inputs=UMBRA_SAR_SLC_SRC,
        outputs=[
            {"name": "umbra_sar_slc_2d", "ndim": 2, "dtype": "complex64"},
        ],
        builder=build_umbra_sar_slc,
    ),
    DatasetSpec(
        group="complex_mri",
        domain="medical",
        description="3D multi-coil raw MRI k-space (Zenodo 19086853, complex128) + 3D 7T T2*w complex brain MRI (OpenNeuro ds003990, complex64)",
        source_name="Zenodo 19086853 & OpenNeuro ds003990",
        license_or_origin="CC BY 4.0 / CC0",
        approx_download_mb=103.0,
        recipe_inputs=COMPLEX_MRI_SRC,
        outputs=[
            {"name": "mri_kspace_complex_3d", "ndim": 3, "dtype": "complex128"},
            {"name": "openneuro_mri_t2star_complex_3d", "ndim": 3, "dtype": "complex64"},
        ],
        builder=build_complex_mri,
    ),
    DatasetSpec(
        group="ligo_gwosc",
        domain="astrophysics",
        description="1D 32s 16 kHz LIGO Hanford gravitational-wave strain around GW150914 (float64 colored noise + lines)",
        source_name="LIGO/Virgo GWOSC",
        license_or_origin="CC BY 4.0",
        approx_download_mb=4.1,
        recipe_inputs={"url": ASTRO_SRC["ligo_gw150914_h1_url"]},
        outputs=[
            {"name": "ligo_gw150914_strain_1d", "ndim": 1, "dtype": "float64"},
        ],
        builder=build_ligo_gwosc,
    ),
    DatasetSpec(
        group="wmap_healpix",
        domain="astrophysics",
        description="1D WMAP 9-yr W-band CMB temperature map in NESTED HEALPix Morton Z-order (Nside=512, float32)",
        source_name="NASA GSFC LAMBDA (WMAP DR5)",
        license_or_origin="Public Domain",
        approx_download_mb=8.4,
        recipe_inputs={
            "url": ASTRO_SRC["wmap_9yr_w_url"],
            "offset": ASTRO_SRC["wmap_table_offset"],
            "npix": ASTRO_SRC["wmap_default_pixels"],
            "with_native_sigma": True,
        },
        outputs=[
            {"name": "wmap_cmb_healpix_1d", "ndim": 1, "dtype": "float32"},
        ],
        builder=build_wmap_healpix,
    ),
    DatasetSpec(
        group="chime_frb",
        domain="astrophysics",
        description="2D CHIME/FRB Catalog 1 FRB20180911A dynamic spectrum (~60% NaN RFI bands + burst pulse, float64)",
        source_name="CHIME/FRB Open Data (CANFAR DOI 10.11570/21.0007)",
        license_or_origin="Public Data",
        approx_download_mb=17.1,
        recipe_inputs={"url": ASTRO_SRC["chime_frb_url"], "freq_slice": ASTRO_SRC["chime_freq_slice"]},
        outputs=[
            {"name": "chime_frb_waterfall_2d", "ndim": 2, "dtype": "float64"},
        ],
        builder=build_chime_frb,
    ),
    DatasetSpec(
        group="jwst",
        domain="astrophysics",
        description="3D JWST SMACS 0723 Deep Field NIRCam (3 bands, >10^5:1 PSF spikes) + 3D Stephan's Quintet MIRI IFU cube",
        source_name="STScI MAST JWST ERO (AWS Open Data stpubdata)",
        license_or_origin="Public Domain",
        approx_download_mb=79.0,
        recipe_inputs={
            "nircam_base": ASTRO_SRC["jwst_smacs0723_base"],
            "filters": ASTRO_SRC["jwst_smacs0723_filters"],
            "crop": ASTRO_SRC["jwst_smacs0723_crop"],
            "ifu_url": ASTRO_SRC["jwst_ifu_url"],
            "ifu_offset": ASTRO_SRC["jwst_ifu_sci_offset"],
            "ifu_shape": ASTRO_SRC["jwst_ifu_shape"],
            "with_native_sigma": True,
        },
        outputs=[
            {"name": "jwst_smacs0723_nircam_3d", "ndim": 3, "dtype": "float32"},
            {"name": "jwst_stephans_quintet_ifu_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_jwst,
    ),
    DatasetSpec(
        group="sdo_hmi",
        domain="astrophysics",
        description="4D SDO/HMI solar photospheric vector magnetogram Zarr (15x12min x Bx/By/Bz, +-2367 G + limb 0.0, float32)",
        source_name="NASA HelioCloud SDOML v2 (AWS Open Data)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=21.5,
        recipe_inputs={
            "base": ASTRO_SRC["sdo_hmi_base"],
            "chunk": ASTRO_SRC["sdo_hmi_chunk"],
            "components": ASTRO_SRC["sdo_hmi_components"],
            "crop": ASTRO_SRC["sdo_hmi_crop"],
        },
        outputs=[
            {"name": "sdo_hmi_bvec_4d", "ndim": 4, "dtype": "float32"},
        ],
        builder=build_sdo_hmi,
    ),
    DatasetSpec(
        group="alma_msv4",
        domain="astrophysics",
        description="4D NRAO XRADIO MSv4 ALMA Band 7 Antennae CO(3-2) visibilities ([time, baseline, freq, pol], complex64)",
        source_name="NRAO XRADIO Public Archive (ALMA MSv4 Zarr)",
        license_or_origin="Public Data",
        approx_download_mb=9.4,
        recipe_inputs={
            "url": ASTRO_SRC["alma_antennae_url"],
            "prefix": ASTRO_SRC["alma_antennae_prefix"],
            "freq_slice": ASTRO_SRC["alma_antennae_freq_slice"],
        },
        outputs=[
            {"name": "alma_antennae_vis_4d", "ndim": 4, "dtype": "complex64"},
        ],
        builder=build_alma_msv4,
    ),
    DatasetSpec(
        group="hsi_benchmark",
        domain="eo",
        description="3D CCSDS 123.0-B-2 hyperspectral cubes: AVIRIS Indian Pines (u16), Salinas (i16) & ROSIS PaviaU (u16)",
        source_name="mhaut/HSI-datasets (NASA AVIRIS & ROSIS-03)",
        license_or_origin="Public Research Benchmarks",
        approx_download_mb=67.3,
        recipe_inputs={
            "indian_pines": V1_HOLDOUT_SRC["hsi_indian_pines_url"],
            "salinas": V1_HOLDOUT_SRC["hsi_salinas_url"],
            "paviau": V1_HOLDOUT_SRC["hsi_paviau_url"],
        },
        outputs=[
            {"name": "hsi_indian_pines_3d", "ndim": 3, "dtype": "uint16"},
            {"name": "hsi_salinas_3d", "ndim": 3, "dtype": "int16"},
            {"name": "hsi_paviau_3d", "ndim": 3, "dtype": "uint16"},
        ],
        builder=build_hsi_benchmark,
    ),
    DatasetSpec(
        group="silesia_medical",
        domain="medical",
        description="Silesia Corpus 16-bit medical arrays: 3D DICOM cranial MRI (`mr`, u16) & 2D X-ray (`x-ray`, u16)",
        source_name="Silesia Compression Corpus (S. Deorowicz)",
        license_or_origin="Public Benchmark Corpus",
        approx_download_mb=68.2,
        recipe_inputs={"url": V1_HOLDOUT_SRC["silesia_zip_url"]},
        outputs=[
            {"name": "silesia_mr_3d", "ndim": 3, "dtype": "uint16"},
            {"name": "silesia_xray_2d", "ndim": 2, "dtype": "uint16"},
        ],
        builder=build_silesia_medical,
    ),
    DatasetSpec(
        group="arco_era5",
        domain="eo",
        description="3D ARCO-ERA5 6-hourly climate slabs (32x512x256 float32: mslp, u10_wind, precip_6hr, sst)",
        source_name="Copernicus C3S / Google ARCO-ERA5 (Blosc2 suite)",
        license_or_origin="Copernicus C3S License",
        approx_download_mb=43.2,
        recipe_inputs={
            "base": V1_HOLDOUT_SRC["arco_era5_base"],
            "n_chunks": V1_HOLDOUT_SRC["arco_era5_n_chunks"],
            "vars": [v["var"] for v in V1_HOLDOUT_SRC["arco_era5_vars"]],
        },
        outputs=[
            {"name": "era5_mslp_3d", "ndim": 3, "dtype": "float32"},
            {"name": "era5_u10_wind_3d", "ndim": 3, "dtype": "float32"},
            {"name": "era5_precip_6hr_3d", "ndim": 3, "dtype": "float32"},
            {"name": "era5_sst_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_arco_era5,
    ),
    DatasetSpec(
        group="pco_air_quality",
        domain="tabular",
        description="1D PCodec Air Quality Parquet columns (823,743 rows: timestamp i64, KafkaTimestamp i64, pm_2_5 i16, p_0_3 i16)",
        source_name="Devin R. Smith / PCodec Air Quality Parquet",
        license_or_origin="Public Benchmark Dataset",
        approx_download_mb=11.3,
        recipe_inputs={
            "url": V1_HOLDOUT_SRC["pco_air_quality_url"],
            "rows": V1_HOLDOUT_SRC["pco_air_quality_rows"],
            "cols": [c["col"] for c in V1_HOLDOUT_SRC["pco_air_quality_cols"]],
        },
        outputs=[
            {"name": "pco_airq_timestamp_1d", "ndim": 1, "dtype": "int64"},
            {"name": "pco_airq_kafkats_1d", "ndim": 1, "dtype": "int64"},
            {"name": "pco_airq_pm25_1d", "ndim": 1, "dtype": "int16"},
            {"name": "pco_airq_p03_1d", "ndim": 1, "dtype": "int16"},
        ],
        builder=build_pco_air_quality,
    ),
    DatasetSpec(
        group="xiph_audio",
        domain="audio",
        description="60s Xiph.org Elephants Dream 48 kHz 16-bit PCM audio (`t=120s..180s`, 2D stereo & 1D mono int16)",
        source_name="Xiph.org / Blender Foundation Elephants Dream",
        license_or_origin="CC BY 2.5",
        approx_download_mb=7.4,
        recipe_inputs={
            "url": V1_HOLDOUT_SRC["xiph_ed_flac_url"],
            "frame_range": V1_HOLDOUT_SRC["xiph_ed_flac_frame_range"],
            "start_sample": V1_HOLDOUT_SRC["xiph_ed_flac_start_sample"],
            "num_samples": V1_HOLDOUT_SRC["xiph_ed_flac_num_samples"],
        },
        outputs=[
            {"name": "xiph_ed_audio_stereo_2d", "ndim": 2, "dtype": "int16"},
            {"name": "xiph_ed_audio_mono_1d", "ndim": 1, "dtype": "int16"},
        ],
        builder=build_xiph_audio,
    ),
    DatasetSpec(
        group="esa_worldcover",
        domain="eo",
        description="2D ESA WorldCover 10 m categorical land-cover classification crop (`N60E024`, 4096x4096 uint8, 9 classes)",
        source_name="ESA WorldCover 2021 v200 (AWS Open Data)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=0.7,
        recipe_inputs={
            "url": V1_HOLDOUT_SRC["esa_worldcover_url"],
            "window": V1_HOLDOUT_SRC["esa_worldcover_window"],
        },
        outputs=[
            {"name": "esa_worldcover_2d", "ndim": 2, "dtype": "uint8"},
        ],
        builder=build_esa_worldcover,
    ),
    DatasetSpec(
        group="tess_lightcurve",
        domain="astrophysics",
        description="1D TESS Sector 1 WASP-18b 2-min exoplanet transit light curve (float32 + native PDCSAP_FLUX_ERR)",
        source_name="NASA MAST TESS (AWS Open Data stpubdata)",
        license_or_origin="Public Domain",
        approx_download_mb=2.0,
        recipe_inputs={
            "url": SIGMA_EXP_SRC["tess_wasp18b_lc_url"],
            "offset": SIGMA_EXP_SRC["tess_hdu1_data_offset"],
            "nrows": SIGMA_EXP_SRC["tess_nrows"],
        },
        outputs=[
            {"name": "tess_wasp18b_lc_1d", "ndim": 1, "dtype": "float32"},
        ],
        builder=build_tess_lightcurve,
    ),
    DatasetSpec(
        group="argo_profiles",
        domain="eo",
        description="2D delayed-mode Southern Ocean Argo float temperature & salinity vertical sections (float32 + native QC errors)",
        source_name="Argo GDAC / CSIRO Float 5905023",
        license_or_origin="CC BY 4.0",
        approx_download_mb=6.0,
        recipe_inputs={"url": SIGMA_EXP_SRC["argo_5905023_prof_url"]},
        outputs=[
            {"name": "argo_socean_temp_2d", "ndim": 2, "dtype": "float32"},
            {"name": "argo_socean_psal_2d", "ndim": 2, "dtype": "float32"},
        ],
        builder=build_argo_profiles,
    ),
    DatasetSpec(
        group="desi_spectra",
        domain="astrophysics",
        description="2D DESI EDR galaxy/quasar blue-arm coadd spectra (750x2751 float32 + native B_IVAR inverse variance)",
        source_name="DESI Early Data Release (NERSC)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=16.5,
        recipe_inputs={
            "url": SIGMA_EXP_SRC["desi_edr_25909_url"],
            "flux_offset": SIGMA_EXP_SRC["desi_edr_25909_flux_offset"],
            "ivar_offset": SIGMA_EXP_SRC["desi_edr_25909_ivar_offset"],
            "shape": SIGMA_EXP_SRC["desi_edr_25909_shape"],
            "ivar_zero_is_nan": True,
        },
        outputs=[
            {"name": "desi_galaxy_spectra_2d", "ndim": 2, "dtype": "float32"},
        ],
        builder=build_desi_spectra,
    ),
    DatasetSpec(
        group="noaa_oisst",
        domain="eo",
        description="3D 16-day NOAA OISST v2.1 global sea surface temperature analysis (int16 0.01 degC + native OI err)",
        source_name="NOAA NCEI OISST v2.1 (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=24.0,
        recipe_inputs={
            "base": SIGMA_EXP_SRC["noaa_oisst_base"],
            "dates": SIGMA_EXP_SRC["noaa_oisst_dates"],
            "stride": SIGMA_EXP_SRC["noaa_oisst_spatial_stride"],
        },
        outputs=[
            {"name": "noaa_oisst_3d", "ndim": 3, "dtype": "int16"},
        ],
        builder=build_noaa_oisst,
    ),
    DatasetSpec(
        group="itslive_glacier",
        domain="eo",
        description="3D NASA MEaSUREs ITS_LIVE v2 Jakobshavn outlet-glacier velocity stack (512x30x30 int16 + native v_error)",
        source_name="NASA JPL ITS_LIVE v2 Zarr (AWS Open Data)",
        license_or_origin="Public Domain",
        approx_download_mb=24.0,
        recipe_inputs={
            "base": SIGMA_EXP_SRC["itslive_jakobshavn_base"],
            "ys": SIGMA_EXP_SRC["itslive_chunk_y"],
            "xs": SIGMA_EXP_SRC["itslive_chunk_x"],
            "steps": SIGMA_EXP_SRC["itslive_time_steps"],
        },
        outputs=[
            {"name": "itslive_glacier_vel_3d", "ndim": 3, "dtype": "int16"},
        ],
        builder=build_itslive_glacier,
    ),
    DatasetSpec(
        group="cryoem_emdb",
        domain="microscopy",
        description="3D EMDB EMD-17000 cryo-EM density map (128^3 float32 + native gold-standard half-map difference sigma)",
        source_name="EMDB / wwPDB (EMD-17000)",
        license_or_origin="CC0 1.0",
        approx_download_mb=41.4,
        recipe_inputs={
            "half1": SIGMA_EXP_SRC["emdb_17000_half1_url"],
            "half2": SIGMA_EXP_SRC["emdb_17000_half2_url"],
            "crop": SIGMA_EXP_SRC["emdb_17000_crop"],
        },
        outputs=[
            {"name": "emdb_cryoem_map_3d", "ndim": 3, "dtype": "float32"},
        ],
        builder=build_cryoem_emdb,
    ),
    DatasetSpec(
        group="medical_ct",
        domain="medical",
        description="3D clinical abdominal X-ray Computed Tomography volume in calibrated int16 Hounsfield units ([-1024, +3302])",
        source_name="NiiVue / Clinical CT Open Demo",
        license_or_origin="BSD-2-Clause",
        approx_download_mb=7.8,
        recipe_inputs={"url": MEDICAL_CT_ABDO_URL},
        outputs=[
            {"name": "medical_ct_abdo_3d", "ndim": 3, "dtype": "int16"},
        ],
        builder=build_medical_ct_3d,
    ),
    DatasetSpec(
        group="porotomo_das",
        domain="geophysics",
        description="2D vertical borehole fiber-optic Distributed Acoustic Sensing (DAS) 1 kHz x 384-channel strain-rate array",
        source_name="DOE OEDI PoroTomo Natural Laboratory (AWS Open Data)",
        license_or_origin="CC BY 4.0 / US DOE",
        approx_download_mb=46.6,
        recipe_inputs={"url": POROTOMO_DASV_URL, "n_t": 4096},
        outputs=[
            {"name": "porotomo_das_2d", "ndim": 2, "dtype": "float32"},
        ],
        builder=build_porotomo_das_2d,
    ),
    DatasetSpec(
        group="mbari_acoustics",
        domain="geophysics",
        description="1D 256 kHz 24-bit deep-sea cabled-observatory passive acoustic hydrophone waveform (int32)",
        source_name="MBARI MARS Pacific Sound (AWS Open Data)",
        license_or_origin="CC BY 4.0",
        approx_download_mb=6.3,
        recipe_inputs={"url": MBARI_MARS_WAV_URL, "offset": 344, "samples": 2_097_152},
        outputs=[
            {"name": "mbari_hydrophone_1d", "ndim": 1, "dtype": "int32"},
        ],
        builder=build_mbari_acoustics_1d,
    ),
    DatasetSpec(
        group="sdrbench_hydro_dns",
        domain="simulation",
        description="3D HPC simulations: LBNL NYX cosmology baryon density (float32) + LLNL Miranda Rayleigh-Taylor turbulence (float64)",
        source_name="DOE SDRBench (LBNL NYX & LLNL Miranda)",
        license_or_origin="SDRBench Open Benchmark",
        approx_download_mb=22.6,
        recipe_inputs={
            "nyx_url": SDRBENCH_NYX_URL,
            "nyx_z": [250, 8],
            "miranda_url": SDRBENCH_MIRANDA_URL,
            "miranda_z": [122, 12],
        },
        outputs=[
            {"name": "nyx_baryon_density_3d", "ndim": 3, "dtype": "float32"},
            {"name": "miranda_density_3d", "ndim": 3, "dtype": "float64"},
        ],
        builder=build_sdrbench_hydro_dns,
    ),
    DatasetSpec(
        group="exafel_detector",
        domain="microscopy",
        description="4D SLAC LCLS CXI 32-panel X-ray Free-Electron Laser diffraction frames (uint16) + dark-run detector sigma map",
        source_name="SLAC LCLS CXI / DOE SDRBench",
        license_or_origin="SDRBench Open Benchmark",
        approx_download_mb=64.3,
        recipe_inputs={
            "raw_url": SDRBENCH_EXAFEL_RAW_URL,
            "dark_url": SDRBENCH_EXAFEL_DARK_URL,
            "events": 4,
        },
        outputs=[
            {"name": "exafel_diffraction_4d", "ndim": 4, "dtype": "uint16"},
        ],
        builder=build_exafel_detector_4d,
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
    volume_strata = attach_normalized_volume_weights(ordered)
    sigma_nbytes = sum(int(e.get("standard_error", {}).get("sigma_nbytes", 0)) for e in ordered)
    manifest = {
        "schema_version": 4,
        "generated_by": "scripts/download_samples.py",
        "full_mode": bool(full),
        "total_datasets": len(ordered),
        "total_nbytes": sum(e["nbytes"] for e in ordered),
        "total_sigma_nbytes": sigma_nbytes,
        "volume_strata": volume_strata,
        "datasets": ordered,
    }
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest


def load_checksums(path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    if not path.exists():
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("arrays", {})), dict(data.get("sigma_arrays", {}))


def write_checksums(
    path: Path,
    arrays: Dict[str, Dict[str, Any]],
    sigma_arrays: Dict[str, Dict[str, Any]],
) -> None:
    ordered = {k: arrays[k] for k in sorted(arrays)}
    ordered_sigma = {k: sigma_arrays[k] for k in sorted(sigma_arrays)}
    payload = {
        "schema_version": 2,
        "description": (
            "Expected SHA-256 checksums for default-mode sample arrays and companion standard-error (`sigma/`) "
            "arrays produced by scripts/download_samples.py. `data_sha256` hashes raw little-endian C-contiguous "
            "array bytes (source- and container-agnostic); `npy_sha256` hashes the saved .npy file."
        ),
        "arrays": ordered,
        "sigma_arrays": ordered_sigma,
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
        choices=["eo", "sits", "embeddings", "microscopy", "medical", "astrophysics", "tabular", "audio"],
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
    checksums, sigma_checksums = load_checksums(args.checksums)

    if args.verify:
        if not checksums:
            print(f"Error: no checksums found at {args.checksums}", file=sys.stderr)
            return 2
        wanted_names = [o["name"] for s in selected for o in s.outputs]
        ok_cnt = miss_cnt = bad_cnt = 0
        sigma_ok = sigma_miss = sigma_bad = 0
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

            sig_exp = sigma_checksums.get(name)
            if sig_exp is not None:
                rel_sig = sig_exp.get("file", f"sigma/{name}_sigma.npy")
                sok, smsg = verify_npy_file(out_dir / rel_sig, sig_exp)
                if sok:
                    sigma_ok += 1
                    print(f"  OK_SIGMA    {rel_sig}  (data={sig_exp['data_sha256'][:12]}...)")
                elif smsg == "missing":
                    sigma_miss += 1
                    print(f"  MISS_SIGMA  {rel_sig}")
                else:
                    sigma_bad += 1
                    print(f"  BAD_SIGMA   {rel_sig}: {smsg}", file=sys.stderr)
        print(
            f"\nVerification summary: {ok_cnt} primary ok ({miss_cnt} missing, {bad_cnt} mismatched); "
            f"{sigma_ok} sigma arrays ok ({sigma_miss} missing, {sigma_bad} mismatched)."
        )
        return 1 if (bad_cnt > 0 or sigma_bad > 0) else 0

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
            if verify_enabled and name in sigma_checksums:
                sexp = sigma_checksums[name]
                sp = out_dir / sexp.get("file", f"sigma/{name}_sigma.npy")
                sok, sreason = verify_npy_file(sp, sexp)
                if not sok:
                    return False, f"local sigma file invalid ({sreason})"
        return True, "up-to-date"

    try:
        for idx, spec in enumerate(selected, 1):
            rhash = spec.recipe_hash(args.full)
            up_to_date, reason = is_group_up_to_date(spec, rhash)
            if up_to_date:
                amended_local_se = False
                for o in spec.outputs:
                    name = o["name"]
                    entry = manifest_entries[name]
                    se = entry.get("standard_error")
                    sig_rel = se.get("sigma_file") if isinstance(se, dict) else None
                    if se is None or (sig_rel is not None and not (out_dir / sig_rel).exists()):
                        arr_local = np.load(out_dir / entry["file"], allow_pickle=False)
                        se_new = estimate_standard_error_good_practice(
                            out_dir,
                            name=name,
                            arr=arr_local,
                            axes=entry.get("axes", []),
                            nodata=entry.get("nodata"),
                        )
                        entry["standard_error"] = attach_vq_crossover_threshold(
                            se_new,
                            name=name,
                            arr=arr_local,
                            nodata=entry.get("nodata"),
                        )
                        amended_local_se = True
                    elif isinstance(se, dict) and "vq_crossover_max_error" not in se:
                        arr_local = np.load(out_dir / entry["file"], allow_pickle=False)
                        entry["standard_error"] = attach_vq_crossover_threshold(
                            se,
                            name=name,
                            arr=arr_local,
                            nodata=entry.get("nodata"),
                        )
                        amended_local_se = True
                if amended_local_se:
                    write_manifest_atomic(manifest_path, manifest_entries, out_dir=out_dir, full=args.full)
                skipped_this_run += 1
                suffix = " (populated standard_error)" if amended_local_se else ""
                print(f"[{idx}/{len(selected)}] {spec.group}: up-to-date & verified, skipping{suffix}")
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
                    if verify_enabled and e["name"] in sigma_checksums:
                        sexp = sigma_checksums[e["name"]]
                        sok, smsg = verify_npy_file(out_dir / sexp.get("file", f"sigma/{e['name']}_sigma.npy"), sexp)
                        if not sok:
                            print(f"    SIGMA CHECKSUM MISMATCH for {e['name']}: {smsg}", file=sys.stderr)
                            group_ok = False
                            failures.append((spec.group, f"sigma/{e['name']}: {smsg}"))
                    manifest_entries[e["name"]] = e
                    mb = e["nbytes"] / (1024 * 1024)
                    se_kind = e.get("standard_error", {}).get("kind", "none")
                    print(
                        f"    saved {e['file']}  shape={tuple(e['shape'])}  dtype={e['dtype']}  "
                        f"nodata={e['nodata']} ({e['nodata_fraction']:.1%})  sigma={se_kind}  size={mb:.2f} MB  "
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
    sigma_mb = manifest["total_sigma_nbytes"] / (1024 * 1024)
    print(
        f"\nManifest committed to {manifest_path} ({manifest['total_datasets']} arrays, "
        f"{total_mb:.2f} MB primary + {sigma_mb:.2f} MB companion sigma)."
    )

    if args.update_checksums:
        if args.full:
            print("Error: --update-checksums is only for default mode (omit --full).", file=sys.stderr)
            return 2
        updated = dict(checksums)
        updated_sigma = dict(sigma_checksums)
        for e in manifest["datasets"]:
            updated[e["name"]] = {
                "group": e.get("group"),
                "shape": e["shape"],
                "dtype": e["dtype"],
                "data_sha256": e["data_sha256"],
                "npy_sha256": e["npy_sha256"],
            }
            se = e.get("standard_error", {})
            if isinstance(se, dict) and se.get("sigma_file"):
                updated_sigma[e["name"]] = {
                    "group": e.get("group"),
                    "file": se["sigma_file"],
                    "kind": se["kind"],
                    "shape": se["sigma_shape"],
                    "dtype": se["sigma_dtype"],
                    "data_sha256": se["data_sha256"],
                    "npy_sha256": se["npy_sha256"],
                }
            elif e["name"] in updated_sigma:
                del updated_sigma[e["name"]]
        write_checksums(args.checksums, updated, updated_sigma)
        print(
            f"Checksums updated at {args.checksums} "
            f"({len(updated)} primary arrays, {len(updated_sigma)} sigma arrays)."
        )

    if failures:
        print("\nFailed groups:", file=sys.stderr)
        for grp, msg in failures:
            print(f"  - {grp}: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
