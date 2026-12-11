"""Zarr v3 `ArrayBytesCodec` + partial-decode adapter for `LPCodec1`.

Matches `crates/lpcodec-zarrs` metadata and semantics 1-to-1:
- Codec name: `"lpcodec"` (URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`).
- Configuration keys: `effort`, `tolerance`, `nodata_mode`, `subchunk_target_elems`,
  optional `subchunk_shape` and `dim_order`.
- Implements `ArrayBytesCodecPartialDecodeMixin` so subset reads fetch and decode only the
  intersecting ND sub-chunks via `lpcodec`'s Verus-verified `parse_chunk_directory_prefix`,
  `plan_partial_decode`, and `gather_partial_decode`.

Note for Zarr-Python v3 users:
Because LPCodec is a self-compressing array-to-bytes codec, pass `compressors=None` when calling
`zarr.create_array(..., serializer=LpcodecCodec(), compressors=None)` to avoid double-compressing
with Zarr's default Zstd compressor (which also disables sub-chunk partial decoding).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np
from zarr.abc.codec import ArrayBytesCodec, ArrayBytesCodecPartialDecodeMixin
from zarr.abc.store import ByteGetter, OffsetByteRequest, RangeByteRequest
from zarr.core.array_spec import ArraySpec
from zarr.core.buffer import Buffer, NDBuffer
from zarr.core.common import JSON
from zarr.core.dtype import ZDType
from zarr.registry import register_codec
from zarr.storage import StorePath

from ._lpcodec import (
    LPCODEC_V3_NAME,
    LPCODEC_V3_URI,
    MAX_PARTIAL_DECODE_REQS,
    BoxPartialDecodePlan,
    ChunkDirectory,
    PartialDecodePlan,
    TruncatedInputError,
    decode_bytes,
    encode_bytes,
    py_gather_box_partial_decode,
    py_gather_partial_decode,
    py_parse_chunk_directory_prefix,
    py_plan_box_partial_decode,
    py_plan_partial_decode,
)
from ._types import (
    Dither,
    Tolerance,
    array_to_le_bytes,
    le_bytes_to_array,
    lpcodec_dtype_to_numpy,
    map_fill_value_to_nodata_args,
    numpy_dtype_to_lpcodec,
    validate_bool_flag,
    validate_dim_order,
    validate_effort,
    validate_exact_special_bits,
    validate_nodata_mode,
    validate_num_threads,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)

_ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "effort",
        "tolerance",
        "nodata_mode",
        "subchunk_target_elems",
        "subchunk_shape",
        "dim_order",
        "dither",
        "preserve_signed_zero",
        "preserve_zero_in_lossy",
        "exact_special_bits",
    }
)

_INITIAL_PREFIX_BYTES: int = 16_384
_MAX_PREFIX_BYTES: int = 64 * 1024 * 1024

_THREAD_BUDGET_LOCK = threading.Lock()
_RESERVED_WORKER_THREADS: int = 0


@contextlib.contextmanager
def _claim_zarr_threads(explicit_num_threads: int | None) -> Iterator[int]:
    """Bound concurrent inner `par::run` worker threads across parallel Zarr chunk tasks.

    Single-chunk calls claim up to `os.cpu_count()` threads; concurrent `asyncio.to_thread`
    chunk tasks share the remaining core budget (`>= 1`) without O(P^2) oversubscription.
    """
    global _RESERVED_WORKER_THREADS
    if explicit_num_threads is not None:
        yield explicit_num_threads
        return
    cpus = max(1, os.cpu_count() or 1)
    with _THREAD_BUDGET_LOCK:
        avail = cpus - _RESERVED_WORKER_THREADS
        claimed = avail if avail >= 1 else 1
        _RESERVED_WORKER_THREADS += claimed
    try:
        yield claimed
    finally:
        with _THREAD_BUDGET_LOCK:
            _RESERVED_WORKER_THREADS -= claimed


def _zdtype_to_lpcodec_ext(zdtype: ZDType[Any, Any]) -> tuple[str, bool]:
    """Resolve a Zarr v3 ZDType to `(lpcodec_dtype, is_complex)`."""
    native = np.dtype(zdtype.to_native_dtype())
    if native.name == "complex64":
        return ("float32", True)
    if native.name == "complex128":
        return ("float64", True)
    return (numpy_dtype_to_lpcodec(native), False)


def _map_complex_fill_value(lp_dtype: str, fill_value: Any, nodata_mode: str) -> tuple[str, int]:
    if nodata_mode == "none":
        return ("none", 0)
    if nodata_mode == "nan_only" or fill_value is None:
        return ("float_nan", 0) if nodata_mode == "nan_only" else ("none", 0)
    if nodata_mode != "fill_value":
        validate_nodata_mode(nodata_mode)
    c_dt = np.dtype("<c8") if lp_dtype == "float32" else np.dtype("<c16")
    f_dt = np.dtype("<f4") if lp_dtype == "float32" else np.dtype("<f8")
    comp = np.asarray(fill_value, dtype=c_dt).reshape(1).view(f_dt)
    if np.isnan(comp[0]) or np.isnan(comp[1]):
        return ("float_nan", 0)
    re_bits = int.from_bytes(comp[0:1].tobytes(), "little")
    im_bits = int.from_bytes(comp[1:2].tobytes(), "little")
    if re_bits == im_bits:
        return ("bits", re_bits)
    return ("none", 0)


def _is_full_chunk_selection(selection: Any, chunk_shape: tuple[int, ...]) -> bool:
    """Return True iff `selection` selects every element of `chunk_shape` in canonical order."""
    ndim = len(chunk_shape)
    if ndim == 0:
        return selection == () or selection == (slice(None),) or selection is Ellipsis
    if not isinstance(selection, tuple):
        if selection is Ellipsis:
            return True
        if ndim == 1 and isinstance(selection, slice):
            return selection.indices(chunk_shape[0]) == (0, chunk_shape[0], 1)
        return False
    if len(selection) != ndim:
        return False
    for sel, dim_len in zip(selection, chunk_shape, strict=True):
        if not isinstance(sel, slice):
            return False
        if sel.indices(dim_len) != (0, dim_len, 1):
            return False
    return True


def _normalize_selection_tuple(
    selection: Any, ndim: int
) -> tuple[Any, ...] | None:
    """Normalize a Zarr selection into an `ndim`-element tuple (expanding `...` and trailing `:`s)."""
    if not isinstance(selection, tuple):
        selection = (selection,)

    if any(s is Ellipsis for s in selection):
        ellipsis_count = sum(1 for s in selection if s is Ellipsis)
        if ellipsis_count > 1:
            return None
        idx = selection.index(Ellipsis)
        missing = ndim - (len(selection) - 1)
        if missing < 0:
            return None
        selection = selection[:idx] + (slice(None),) * missing + selection[idx + 1 :]

    if len(selection) < ndim:
        selection = selection + (slice(None),) * (ndim - len(selection))
    elif len(selection) > ndim:
        return None
    return selection


def _selection_to_box_and_shape(
    selection: Any, chunk_shape: tuple[int, ...]
) -> tuple[list[int], list[int], tuple[int, ...], int] | None:
    """Fast path for unit-step slice / integer selections: return `(box_start, box_shape, out_shape, total)`.

    Returns `None` when `selection` contains non-unit slice steps (`[::2]`, `[::-1]`) or array/mask
    indexers, allowing the caller to fall back to `_selection_to_coords_and_shape`.
    """
    ndim = len(chunk_shape)
    norm = _normalize_selection_tuple(selection, ndim)
    if norm is None:
        return None
    if not all(isinstance(s, (slice, int, np.integer)) and not isinstance(s, bool) for s in norm):
        return None

    box_start: list[int] = []
    box_shape: list[int] = []
    out_shape_list: list[int] = []
    total = 1
    for sel, dim_len in zip(norm, chunk_shape, strict=True):
        if isinstance(sel, slice):
            start, stop, step = sel.indices(dim_len)
            if step != 1:
                return None
            length = stop - start if stop > start else 0
            box_start.append(start if length > 0 else 0)
            box_shape.append(length)
            out_shape_list.append(length)
            total *= length
        else:
            iv = int(sel)
            if iv < 0:
                iv += dim_len
            if iv < 0 or iv >= dim_len:
                raise IndexError(f"index {sel} out of bounds for axis with size {dim_len}")
            box_start.append(iv)
            box_shape.append(1)

    return box_start, box_shape, tuple(out_shape_list), total


def _selection_to_coords_and_shape(
    selection: Any, chunk_shape: tuple[int, ...]
) -> tuple[np.ndarray[Any, Any], tuple[int, ...]] | None:
    """Convert a Zarr chunk `selection` into `(coords_u64_2d, out_shape)`.

    Returns `None` if `selection` uses an exotic mix not handled directly (caller falls back to
    full-chunk decode + NumPy indexing). Never allocates a full `chunk_shape` array.
    """
    ndim = len(chunk_shape)
    norm = _normalize_selection_tuple(selection, ndim)
    if norm is None:
        return None
    selection = norm

    # Case 1: Basic indexing (only slices and ints) — covers strided / negative-step slices.
    if all(isinstance(s, (slice, int, np.integer)) and not isinstance(s, bool) for s in selection):
        axis_coords: list[np.ndarray[Any, Any]] = []
        out_shape_list: list[int] = []
        for sel, dim_len in zip(selection, chunk_shape, strict=True):
            if isinstance(sel, slice):
                start, stop, step = sel.indices(dim_len)
                vec = np.arange(start, stop, step, dtype=np.uint64)
                axis_coords.append(vec)
                out_shape_list.append(int(vec.shape[0]))
            else:
                iv = int(sel)
                if iv < 0:
                    iv += dim_len
                if iv < 0 or iv >= dim_len:
                    raise IndexError(f"index {sel} out of bounds for axis with size {dim_len}")
                axis_coords.append(np.array([iv], dtype=np.uint64))

        out_shape = tuple(out_shape_list)
        total = int(np.prod(out_shape, dtype=np.int64)) if out_shape else 1
        if total == 0:
            return np.empty((0, ndim), dtype=np.uint64), out_shape

        coords = np.empty((total, ndim), dtype=np.uint64)
        # Fill each column via broadcast/repeat with exact C-order semantics.
        after = total
        for d, (sel, vec) in enumerate(zip(selection, axis_coords, strict=True)):
            if isinstance(sel, slice):
                k = int(vec.shape[0])
                after //= k
                before = total // (k * after)
                view = coords[:, d].reshape(before, k, after)
                view[:] = vec[None, :, None]
            else:
                coords[:, d] = vec[0]
        return coords, out_shape

    # Case 2: Fancy / orthogonal / coordinate / mask selections emitted by Zarr's indexers:
    # tuple of broadcastable integer ndarrays and/or ints (already normalized by Zarr!).
    if all(
        (isinstance(s, (int, np.integer)) and not isinstance(s, bool))
        or (isinstance(s, np.ndarray) and np.issubdtype(s.dtype, np.integer))
        for s in selection
    ):
        norm_arrays: list[np.ndarray[Any, Any]] = []
        for sel, dim_len in zip(selection, chunk_shape, strict=True):
            arr = np.asarray(sel, dtype=np.int64)
            if arr.size > 0:
                neg = arr < 0
                if np.any(neg):
                    arr = np.where(neg, arr + dim_len, arr)
                if np.any((arr < 0) | (arr >= dim_len)):
                    raise IndexError(f"index out of bounds for axis with size {dim_len}")
            norm_arrays.append(arr.astype(np.uint64, copy=False))
        bcast = np.broadcast_arrays(*norm_arrays)
        out_shape = tuple(int(s) for s in bcast[0].shape)
        total = int(bcast[0].size)
        if total == 0:
            return np.empty((0, ndim), dtype=np.uint64), out_shape
        coords = np.empty((total, ndim), dtype=np.uint64)
        for d, a in enumerate(bcast):
            coords[:, d] = a.reshape(-1)
        return coords, out_shape

    return None


@dataclass(frozen=True)
class LpcodecCodec(ArrayBytesCodec, ArrayBytesCodecPartialDecodeMixin):
    """Zarr v3 `ArrayBytesCodec` wrapping the Verus-verified `LPCodec1` engine.

    Cross-chunk dithering in Zarr v3:
        - With `dither="auto"` (the default), the Rust encoder generates each Zarr chunk's 128-bit
          base key via `Threefry-4x32-12` over a per-process OS CSPRNG key, a strictly monotonic
          atomic `CHUNK_NONCE`, and a fast input digest, then derives per-subchunk keys via
          `derive_subchunk_key(chunk_key, tile_id)` stored in the `SC_TAG_DITHERED` (`0xA6`) header.
          Every encoded chunk — even two byte-identical constant chunks — receives a statistically
          independent keystream, preventing cross-chunk error correlation in regional/temporal means.
        - Because Zarr-Python v3's `ArrayBytesCodec._encode_sync(chunk_array, chunk_spec)` signature
          does not pass chunk grid coordinates to codecs, deterministic coordinate-indexed seeding
          uses `lpcodec.derive_chunk_key(dataset_seed, chunk_coords)` when encoding chunks directly
          with `lpcodec.encode(..., dither=Dither.seeded(key))`.
    """

    is_fixed_size: bool = False

    effort: str = "default"
    tolerance: Tolerance = Tolerance()
    nodata_mode: str = "fill_value"
    subchunk_target_elems: int = 16_384
    subchunk_shape: tuple[int, ...] | None = None
    dim_order: tuple[int, ...] | None = None
    dither: Dither = Dither()
    preserve_signed_zero: bool = True
    preserve_zero_in_lossy: bool = True
    exact_special_bits: int | None = None
    num_threads: int | None = field(default=None, compare=False)

    def __init__(
        self,
        *,
        effort: str = "default",
        tolerance: Tolerance | dict[str, Any] | None = None,
        nodata_mode: str = "fill_value",
        subchunk_target_elems: int = 16_384,
        subchunk_shape: Sequence[int] | None = None,
        dim_order: Sequence[int] | None = None,
        dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
        preserve_signed_zero: bool = True,
        preserve_zero_in_lossy: bool = True,
        exact_special_bits: int | None = None,
        num_threads: int | None = None,
    ) -> None:
        eff = validate_effort(effort)
        tol = Tolerance.from_dict(tolerance)
        nm = validate_nodata_mode(nodata_mode)
        target = validate_subchunk_target_elems(subchunk_target_elems)
        sc = validate_subchunk_shape(subchunk_shape)
        order = validate_dim_order(dim_order)
        dith = Dither.coerce(dither)
        psz = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
        pzl = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
        esb = validate_exact_special_bits(exact_special_bits)
        nth = None if num_threads is None else validate_num_threads(num_threads)
        object.__setattr__(self, "effort", eff)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "nodata_mode", nm)
        object.__setattr__(self, "subchunk_target_elems", target)
        object.__setattr__(self, "subchunk_shape", sc)
        object.__setattr__(self, "dim_order", order)
        object.__setattr__(self, "dither", dith)
        object.__setattr__(self, "preserve_signed_zero", psz)
        object.__setattr__(self, "preserve_zero_in_lossy", pzl)
        object.__setattr__(self, "exact_special_bits", esb)
        object.__setattr__(self, "num_threads", nth)

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        if not isinstance(data, dict):
            raise TypeError(f"Expected dict for LpcodecCodec metadata, got {type(data).__name__}")
        name = data.get("name")
        if name not in (LPCODEC_V3_NAME, LPCODEC_V3_URI):
            raise ValueError(
                f"Expected codec name {LPCODEC_V3_NAME!r} or {LPCODEC_V3_URI!r}, got {name!r}"
            )
        unknown_top = set(data.keys()) - {"name", "configuration"}
        if unknown_top:
            raise ValueError(f"Unknown top-level codec metadata fields: {sorted(unknown_top)}")
        cfg = data.get("configuration")
        if cfg is None:
            return cls()
        if not isinstance(cfg, dict):
            raise TypeError(
                f"Expected dict for LpcodecCodec 'configuration', got {type(cfg).__name__}"
            )
        unknown_cfg = set(cfg.keys()) - _ALLOWED_CONFIG_KEYS
        if unknown_cfg:
            raise ValueError(
                f"Unknown LpcodecCodec configuration fields: {sorted(unknown_cfg)}"
            )
        return cls(
            effort=cfg.get("effort", "default"),  # type: ignore[arg-type]
            tolerance=cfg.get("tolerance"),  # type: ignore[arg-type]
            nodata_mode=cfg.get("nodata_mode", "fill_value"),  # type: ignore[arg-type]
            subchunk_target_elems=cfg.get("subchunk_target_elems", 16_384),  # type: ignore[arg-type]
            subchunk_shape=cfg.get("subchunk_shape"),  # type: ignore[arg-type]
            dim_order=cfg.get("dim_order"),  # type: ignore[arg-type]
            dither=cfg.get("dither", "auto"),  # type: ignore[arg-type]
            preserve_signed_zero=cfg.get("preserve_signed_zero", True),  # type: ignore[arg-type]
            preserve_zero_in_lossy=cfg.get("preserve_zero_in_lossy", True),  # type: ignore[arg-type]
            exact_special_bits=cfg.get("exact_special_bits"),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, JSON]:
        cfg: dict[str, JSON] = {
            "effort": self.effort,
            "tolerance": self.tolerance.to_dict(),
            "nodata_mode": self.nodata_mode,
            "subchunk_target_elems": self.subchunk_target_elems,
        }
        if self.subchunk_shape is not None:
            cfg["subchunk_shape"] = list(self.subchunk_shape)
        if self.dim_order is not None:
            cfg["dim_order"] = list(self.dim_order)
        if not self.dither.is_default():
            cfg["dither"] = self.dither.to_dict()
        if not self.preserve_signed_zero:
            cfg["preserve_signed_zero"] = False
        if not self.preserve_zero_in_lossy:
            cfg["preserve_zero_in_lossy"] = False
        if self.exact_special_bits is not None:
            cfg["exact_special_bits"] = self.exact_special_bits
        return {
            "name": LPCODEC_V3_NAME,
            "configuration": cfg,
        }

    def validate(
        self,
        *,
        shape: tuple[int, ...],
        dtype: ZDType[Any, Any],
        chunk_grid: Any,
    ) -> None:
        _lp_dt, is_complex = _zdtype_to_lpcodec_ext(dtype)
        ndim = len(shape)
        max_ndim = 14 if is_complex else 15
        if ndim > max_ndim:
            raise ValueError(f"LPCodec supports at most {max_ndim} dimensions for {dtype}, got {ndim}")
        if self.subchunk_shape is not None and len(self.subchunk_shape) not in (
            (ndim, ndim + 1) if is_complex else (ndim,)
        ):
            raise ValueError(
                f"subchunk_shape length {len(self.subchunk_shape)} != array ndim {ndim}"
            )
        if self.dim_order is not None and len(self.dim_order) not in (
            (ndim, ndim + 1) if is_complex else (ndim,)
        ):
            raise ValueError(
                f"dim_order length {len(self.dim_order)} != array ndim {ndim}"
            )

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        raise NotImplementedError("LPCodec has variable-size encoded output")

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        arr = np.asarray(chunk_array.as_ndarray_like())
        expected_dtype, is_complex = _zdtype_to_lpcodec_ext(chunk_spec.dtype)
        expected_shape = tuple(int(s) for s in chunk_spec.shape)
        if is_complex:
            le_c_dt = np.dtype("<c8") if expected_dtype == "float32" else np.dtype("<c16")
            le_f_dt = np.dtype("<f4") if expected_dtype == "float32" else np.dtype("<f8")
            arr_c = np.ascontiguousarray(arr, dtype=le_c_dt)
            if arr_c.shape != expected_shape:
                expected_elems = int(np.prod(expected_shape, dtype=np.int64)) if expected_shape else 1
                if arr_c.ndim == 1 and arr_c.shape[0] == expected_elems:
                    arr_c = arr_c.reshape(expected_shape)
                else:
                    raise ValueError(
                        f"Chunk array shape {arr_c.shape} != chunk_spec shape {chunk_spec.shape}"
                    )
            comp_shape = (*expected_shape, 2)
            le_raw = arr_c.view(le_f_dt).reshape(-1).view(np.uint8).data
            lp_dtype = expected_dtype
            shape = comp_shape
            nodata_kind, nodata_bits = _map_complex_fill_value(
                lp_dtype, chunk_spec.fill_value, self.nodata_mode
            )
            sc_list = (
                [*self.subchunk_shape, 2]
                if (self.subchunk_shape is not None and len(self.subchunk_shape) == len(expected_shape))
                else (list(self.subchunk_shape) if self.subchunk_shape is not None else None)
            )
            order_list = (
                [*self.dim_order, len(expected_shape)]
                if (self.dim_order is not None and len(self.dim_order) == len(expected_shape))
                else (list(self.dim_order) if self.dim_order is not None else None)
            )
            target_elems = self.subchunk_target_elems * 2
        else:
            le_raw, lp_dtype, shape = array_to_le_bytes(arr)
            if lp_dtype != expected_dtype:
                raise ValueError(
                    f"Chunk array dtype {lp_dtype!r} != chunk_spec dtype {expected_dtype!r}"
                )
            if shape != expected_shape:
                expected_elems = int(np.prod(expected_shape, dtype=np.int64)) if expected_shape else 1
                if len(shape) == 1 and shape[0] == expected_elems:
                    shape = expected_shape
                else:
                    raise ValueError(
                        f"Chunk array shape {shape} != chunk_spec shape {chunk_spec.shape}"
                    )
            nodata_kind, nodata_bits = map_fill_value_to_nodata_args(
                lp_dtype, chunk_spec.fill_value, self.nodata_mode
            )
            sc_list = list(self.subchunk_shape) if self.subchunk_shape is not None else None
            order_list = list(self.dim_order) if self.dim_order is not None else None
            target_elems = self.subchunk_target_elems

        tol_mode, tol_a, tol_b, tol_kb = self.tolerance.to_rust_args()
        dith_mode, dith_key = self.dither.to_rust_args()
        with _claim_zarr_threads(self.num_threads) as threads:
            encoded, _stats = encode_bytes(
                le_raw,
                lp_dtype,
                list(shape),
                effort=self.effort,
                tolerance_mode=tol_mode,
                tolerance_param_a=tol_a,
                tolerance_param_b=tol_b,
                tolerance_keepbits=tol_kb,
                nodata_kind=nodata_kind,
                nodata_bits=nodata_bits,
                subchunk_target_elems=target_elems,
                subchunk_shape=sc_list,
                dim_order=order_list,
                dither_mode=dith_mode,
                dither_key=dith_key,
                preserve_signed_zero=self.preserve_signed_zero,
                preserve_zero_in_lossy=self.preserve_zero_in_lossy,
                exact_special_bits=self.exact_special_bits,
                num_threads=threads,
            )
        return chunk_spec.prototype.buffer.from_bytes(encoded)

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        expected_dtype, is_complex = _zdtype_to_lpcodec_ext(chunk_spec.dtype)
        logical_shape = tuple(int(s) for s in chunk_spec.shape)
        expected_shape = (*logical_shape, 2) if is_complex else logical_shape
        expected_elems = int(np.prod(expected_shape, dtype=np.int64)) if expected_shape else 1
        raw_encoded = chunk_bytes.to_bytes()
        with _claim_zarr_threads(self.num_threads) as threads:
            decoded_dtype, decoded_shape, raw_le = decode_bytes(
                raw_encoded, expected_elems, num_threads=threads
            )
        if decoded_dtype != expected_dtype:
            raise ValueError(
                f"lpcodec dtype mismatch: chunk has {decoded_dtype!r}, "
                f"Zarr metadata expects {expected_dtype!r}"
            )
        if tuple(decoded_shape) != expected_shape:
            raise ValueError(
                f"lpcodec shape mismatch: chunk has {tuple(decoded_shape)}, "
                f"Zarr metadata expects {expected_shape}"
            )
        target_dt = chunk_spec.dtype.to_native_dtype()
        if is_complex:
            le_c_dt = np.dtype("<c8") if expected_dtype == "float32" else np.dtype("<c16")
            arr_c = np.frombuffer(raw_le, dtype=le_c_dt).reshape(logical_shape)
            arr = arr_c.astype(target_dt, copy=True) if arr_c.dtype != target_dt else arr_c.copy()
        else:
            arr = le_bytes_to_array(raw_le, decoded_dtype, expected_shape, target_dtype=target_dt)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(arr)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        return await asyncio.to_thread(self._encode_sync, chunk_array, chunk_spec)

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_bytes, chunk_spec)

    async def _fetch_directory_prefix(
        self,
        byte_getter: ByteGetter,
        chunk_spec: ArraySpec,
        expected_elems: int,
        expected_dtype: str,
        expected_shape: tuple[int, ...],
    ) -> tuple[ChunkDirectory, bytes, int] | None:
        """Fetch and parse only the LPCodec1 header + sub-chunk directory via bounded prefix reads."""
        prefix_len = _INITIAL_PREFIX_BYTES
        while True:
            buf = await byte_getter.get(
                chunk_spec.prototype,
                RangeByteRequest(0, prefix_len),
            )
            if buf is None:
                return None
            prefix = buf.to_bytes()
            try:
                directory = py_parse_chunk_directory_prefix(prefix, expected_elems)
                break
            except TruncatedInputError:
                if len(prefix) == prefix_len and prefix_len < _MAX_PREFIX_BYTES:
                    prefix_len = min(prefix_len * 4, _MAX_PREFIX_BYTES)
                    continue
                raise

        if directory.dtype != expected_dtype:
            raise ValueError(
                f"lpcodec dtype mismatch: chunk has {directory.dtype!r}, "
                f"expected {expected_dtype!r}"
            )
        if tuple(directory.shape) != expected_shape:
            raise ValueError(
                f"lpcodec shape mismatch: chunk has {tuple(directory.shape)}, "
                f"expected {expected_shape}"
            )
        return directory, prefix, prefix_len

    def _gather_box_sync(
        self,
        directory: ChunkDirectory,
        plan: BoxPartialDecodePlan,
        tile_bytes_list: list[bytes],
    ) -> bytearray:
        with _claim_zarr_threads(self.num_threads) as threads:
            return py_gather_box_partial_decode(
                directory, plan, tile_bytes_list, num_threads=threads
            )

    def _gather_coords_sync(
        self,
        directory: ChunkDirectory,
        plan: PartialDecodePlan,
        tile_bytes_list: list[bytes],
    ) -> bytearray:
        with _claim_zarr_threads(self.num_threads) as threads:
            return py_gather_partial_decode(
                directory, plan, tile_bytes_list, num_threads=threads
            )

    async def _decode_partial_single(
        self,
        byte_getter: ByteGetter,
        selection: Any,
        chunk_spec: ArraySpec,
    ) -> NDBuffer | None:
        expected_dtype, is_complex = _zdtype_to_lpcodec_ext(chunk_spec.dtype)
        logical_shape = tuple(int(s) for s in chunk_spec.shape)
        comp_shape = (*logical_shape, 2) if is_complex else logical_shape
        expected_elems = int(np.prod(comp_shape, dtype=np.int64)) if comp_shape else 1
        target_dt = chunk_spec.dtype.to_native_dtype()

        # Fast path: full-chunk selection -> single read + full decode (no directory overhead).
        if _is_full_chunk_selection(selection, logical_shape):
            buf = await byte_getter.get(chunk_spec.prototype)
            if buf is None:
                return None
            return await asyncio.to_thread(self._decode_sync, buf, chunk_spec)

        # Fast path: unit-step slice / scalar box selection (`O(num_intersecting_tiles)` planning
        # + contiguous row-segment gathering, zero per-element coordinate allocation or sorting).
        box_info = _selection_to_box_and_shape(selection, logical_shape)
        coords_and_shape: tuple[np.ndarray[Any, Any], tuple[int, ...]] | None = None
        if box_info is not None:
            box_start, box_shape, out_shape, logical_reqs = box_info
            if is_complex:
                box_start = [*box_start, 0]
                box_shape = [*box_shape, 2]
            num_reqs = logical_reqs * (2 if is_complex else 1)
        else:
            coords_and_shape = _selection_to_coords_and_shape(selection, logical_shape)
            if coords_and_shape is None:
                # Exotic selection fallback: decode full chunk and apply NumPy indexing.
                buf = await byte_getter.get(chunk_spec.prototype)
                if buf is None:
                    return None
                full = await asyncio.to_thread(self._decode_sync, buf, chunk_spec)
                sliced = np.asarray(full.as_ndarray_like())[selection]
                return chunk_spec.prototype.nd_buffer.from_ndarray_like(
                    np.ascontiguousarray(sliced)
                )
            coords, out_shape = coords_and_shape
            if is_complex and coords.shape[0] > 0:
                n_log = coords.shape[0]
                c_exp = np.empty((n_log * 2, coords.shape[1] + 1), dtype=np.uint64)
                c_exp[0::2, :-1] = coords
                c_exp[0::2, -1] = 0
                c_exp[1::2, :-1] = coords
                c_exp[1::2, -1] = 1
                coords_and_shape = (c_exp, out_shape)
            num_reqs = int(coords_and_shape[0].shape[0])

        # Fall back to full decode if request exceeds planner cap (still preserves exact semantics).
        if num_reqs > MAX_PARTIAL_DECODE_REQS:
            buf = await byte_getter.get(chunk_spec.prototype)
            if buf is None:
                return None
            full = await asyncio.to_thread(self._decode_sync, buf, chunk_spec)
            sliced = np.asarray(full.as_ndarray_like())[selection]
            return chunk_spec.prototype.nd_buffer.from_ndarray_like(np.ascontiguousarray(sliced))

        dir_res = await self._fetch_directory_prefix(
            byte_getter, chunk_spec, expected_elems, expected_dtype, comp_shape
        )
        if dir_res is None:
            return None
        directory, prefix, prefix_len = dir_res

        if num_reqs == 0:
            empty = np.empty(out_shape, dtype=target_dt)
            return chunk_spec.prototype.nd_buffer.from_ndarray_like(empty)

        box_plan: BoxPartialDecodePlan | None = None
        coord_plan: PartialDecodePlan | None = None
        if box_info is not None:
            box_plan = await asyncio.to_thread(
                py_plan_box_partial_decode, directory, box_start, box_shape
            )
            ranges = box_plan.tile_byte_ranges
        else:
            assert coords_and_shape is not None
            coords_le = np.ascontiguousarray(coords_and_shape[0], dtype="<u8")
            coord_plan = await asyncio.to_thread(
                py_plan_partial_decode,
                directory,
                num_reqs,
                coords_le.reshape(-1).view(np.uint8).data,
            )
            ranges = coord_plan.tile_byte_ranges

        # Satisfy any sub-chunks already captured inside the initial prefix window directly,
        # and fetch only the remaining intersecting sub-chunks from storage!
        prefix_is_whole_chunk = len(prefix) < prefix_len
        fetched_tiles: list[bytes | None] = [None] * len(ranges)
        missing_indices: list[int] = []
        missing_requests: list[RangeByteRequest | OffsetByteRequest] = []

        for idx, (off, length) in enumerate(ranges):
            if length is None:
                if prefix_is_whole_chunk and off <= len(prefix):
                    fetched_tiles[idx] = prefix[off:]
                else:
                    missing_indices.append(idx)
                    missing_requests.append(OffsetByteRequest(off))
            else:
                end = off + length
                if end <= len(prefix):
                    fetched_tiles[idx] = prefix[off:end]
                else:
                    missing_indices.append(idx)
                    missing_requests.append(RangeByteRequest(off, end))

        if missing_indices:
            can_coalesce = isinstance(byte_getter, StorePath) and all(
                isinstance(r, RangeByteRequest) for r in missing_requests
            )
            if can_coalesce:
                assert isinstance(byte_getter, StorePath)
                range_reqs: list[RangeByteRequest] = [
                    r for r in missing_requests if isinstance(r, RangeByteRequest)
                ]
                try:
                    async for group in byte_getter.store.get_ranges(
                        byte_getter.path,
                        range_reqs,
                        prototype=chunk_spec.prototype,
                        max_gap_bytes=chunk_spec.config.sharding_coalesce_max_gap_bytes,
                        max_coalesced_bytes=chunk_spec.config.sharding_coalesce_max_bytes,
                    ):
                        for req_pos, buf in group:
                            if buf is None:
                                return None
                            fetched_tiles[missing_indices[req_pos]] = buf.to_bytes()
                except BaseExceptionGroup as eg:
                    _, rest = eg.split(FileNotFoundError)
                    if rest is not None:
                        raise rest from None
                    return None
            else:
                results = await asyncio.gather(
                    *(
                        byte_getter.get(chunk_spec.prototype, req)
                        for req in missing_requests
                    )
                )
                for req_pos, buf in enumerate(results):
                    if buf is None:
                        return None
                    fetched_tiles[missing_indices[req_pos]] = buf.to_bytes()

        if any(t is None for t in fetched_tiles):
            return None
        tile_bytes_list: list[bytes] = [t for t in fetched_tiles if t is not None]

        if box_plan is not None:
            out_le = await asyncio.to_thread(
                self._gather_box_sync, directory, box_plan, tile_bytes_list
            )
        else:
            assert coord_plan is not None
            out_le = await asyncio.to_thread(
                self._gather_coords_sync, directory, coord_plan, tile_bytes_list
            )
        if is_complex:
            le_c_dt = np.dtype("<c8") if expected_dtype == "float32" else np.dtype("<c16")
            arr_c = np.frombuffer(out_le, dtype=le_c_dt).reshape(out_shape)
            arr = arr_c.astype(target_dt, copy=True) if arr_c.dtype != target_dt else arr_c
        else:
            arr = le_bytes_to_array(out_le, expected_dtype, out_shape, target_dtype=target_dt)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(arr)


# Register immediately on import in addition to pyproject.toml entry points so interactive
# imports work even without package metadata reload.
register_codec(LPCODEC_V3_NAME, LpcodecCodec)
register_codec(LPCODEC_V3_URI, LpcodecCodec)

__all__ = [
    "LPCODEC_V3_NAME",
    "LPCODEC_V3_URI",
    "LpcodecCodec",
]
