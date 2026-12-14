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
from itertools import product
from typing import Any, Self

import numpy as np
from zarr.abc.codec import ArrayBytesCodec, ArrayBytesCodecPartialDecodeMixin
from zarr.abc.store import ByteGetter, ByteRequest, OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.codecs.sharding import ShardingCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import Buffer, BufferPrototype, NDBuffer, default_buffer_prototype
from zarr.core.common import JSON
from zarr.core.config import config as zarr_config
from zarr.core.dtype import ZDType
from zarr.core.dtype.npy.int import UInt64
from zarr.core.sync import sync as zarr_sync
from zarr.registry import get_pipeline_class, register_codec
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
    py_cast_raw_element,
    py_decode_box_slot_batch,
    py_derive_chunk_key,
    py_gather_box_partial_decode,
    py_gather_partial_decode,
    py_parse_chunk_directory_prefix,
    py_plan_box_partial_decode,
    py_plan_partial_decode,
)
from ._types import (
    DecodedSubchunk,
    Dither,
    Rounding,
    Tolerance,
    _is_broadcast_compatible,
    array_to_le_bytes,
    error_map_to_f64_le_bytes,
    is_float_nan_bits,
    le_bytes_to_array,
    lpcodec_dtype_to_numpy,
    map_fill_value_to_nodata_args,
    max_subchunk_shape_to_rust,
    normalize_decode_options,
    numpy_dtype_to_lpcodec,
    scalar_to_nodata_args,
    u128_to_key4,
    validate_bool_flag,
    validate_dim_order,
    validate_effort,
    validate_exact_special_bits,
    validate_max_subchunk_shape,
    validate_nan_sigma_policy,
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
        "max_subchunk_shape",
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
    max_subchunk_shape: tuple[int | None, ...] | None = None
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
        max_subchunk_shape: Sequence[int | None] | None = None,
        dim_order: Sequence[int] | None = None,
        dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
        preserve_signed_zero: bool = True,
        preserve_zero_in_lossy: bool = True,
        exact_special_bits: int | None = None,
        num_threads: int | None = None,
        _allow_unknown_encoder_modes: bool = False,
    ) -> None:
        eff = validate_effort(effort)
        tol = Tolerance.from_dict(tolerance, allow_unknown_mode=_allow_unknown_encoder_modes)
        nm = validate_nodata_mode(nodata_mode)
        target = validate_subchunk_target_elems(subchunk_target_elems)
        sc = validate_subchunk_shape(subchunk_shape)
        msc = validate_max_subchunk_shape(max_subchunk_shape)
        order = validate_dim_order(dim_order)
        dith = Dither.coerce(dither, allow_unknown_mode=_allow_unknown_encoder_modes)
        psz = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
        pzl = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
        esb = validate_exact_special_bits(exact_special_bits)
        nth = None if num_threads is None else validate_num_threads(num_threads)
        object.__setattr__(self, "effort", eff)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "nodata_mode", nm)
        object.__setattr__(self, "subchunk_target_elems", target)
        object.__setattr__(self, "subchunk_shape", sc)
        object.__setattr__(self, "max_subchunk_shape", msc)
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
            max_subchunk_shape=cfg.get("max_subchunk_shape"),  # type: ignore[arg-type]
            dim_order=cfg.get("dim_order"),  # type: ignore[arg-type]
            dither=cfg.get("dither", "auto"),  # type: ignore[arg-type]
            preserve_signed_zero=cfg.get("preserve_signed_zero", True),  # type: ignore[arg-type]
            preserve_zero_in_lossy=cfg.get("preserve_zero_in_lossy", True),  # type: ignore[arg-type]
            exact_special_bits=cfg.get("exact_special_bits"),  # type: ignore[arg-type]
            _allow_unknown_encoder_modes=True,
        )

    def to_dict(self) -> dict[str, JSON]:
        cfg: dict[str, JSON] = {
            "effort": self.effort,
            "tolerance": self.tolerance.to_dict(),
            "nodata_mode": self.nodata_mode,
            "subchunk_target_elems": self.subchunk_target_elems,
            "dither": self.dither.to_dict(),
            "preserve_signed_zero": self.preserve_signed_zero,
            "preserve_zero_in_lossy": self.preserve_zero_in_lossy,
        }
        if self.subchunk_shape is not None:
            cfg["subchunk_shape"] = list(self.subchunk_shape)
        if self.max_subchunk_shape is not None:
            cfg["max_subchunk_shape"] = list(self.max_subchunk_shape)
        if self.dim_order is not None:
            cfg["dim_order"] = list(self.dim_order)
        if self.exact_special_bits is not None:
            cfg["exact_special_bits"] = self.exact_special_bits
        return {
            "name": LPCODEC_V3_NAME,
            "configuration": cfg,
        }

    @property
    def configuration(self) -> dict[str, JSON]:
        """Return the complete `zarr.json` codec `configuration` dictionary."""
        res = self.to_dict()["configuration"]
        assert isinstance(res, dict)
        return res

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
        if self.max_subchunk_shape is not None and len(self.max_subchunk_shape) not in (
            (ndim, ndim + 1) if is_complex else (ndim,)
        ):
            raise ValueError(
                f"max_subchunk_shape length {len(self.max_subchunk_shape)} != array ndim {ndim}"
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

        per_axis_pair = self.tolerance.per_axis_map_for_shape(expected_shape, is_complex=is_complex)
        err_map_bytes, err_map_shape = per_axis_pair if per_axis_pair is not None else (None, None)
        msc_list = max_subchunk_shape_to_rust(
            self.max_subchunk_shape,
            is_complex=is_complex,
            logical_ndim=len(expected_shape),
        )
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
                max_subchunk_shape=msc_list,
                dim_order=order_list,
                dither_mode=dith_mode,
                dither_key=dith_key,
                preserve_signed_zero=self.preserve_signed_zero,
                preserve_zero_in_lossy=self.preserve_zero_in_lossy,
                exact_special_bits=self.exact_special_bits,
                num_threads=threads,
                max_error_map_f64_le=err_map_bytes,
                max_error_map_shape=err_map_shape,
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
            _dt, raw = py_gather_box_partial_decode(
                directory, plan, tile_bytes_list, num_threads=threads
            )
            return raw

    def _gather_coords_sync(
        self,
        directory: ChunkDirectory,
        plan: PartialDecodePlan,
        tile_bytes_list: list[bytes],
    ) -> bytearray:
        with _claim_zarr_threads(self.num_threads) as threads:
            _dt, raw = py_gather_partial_decode(
                directory, plan, tile_bytes_list, num_threads=threads
            )
            return raw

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


@dataclass(frozen=True)
class _SubrangeByteGetter(ByteGetter):
    """View a `[base_start, base_stop)` inner-chunk byte slice inside a Zarr v3 shard object."""

    store_path: StorePath
    base_start: int
    base_stop: int

    async def get(
        self, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        if self.base_stop <= self.base_start:
            return prototype.buffer.create_zero_length()
        if byte_range is None:
            req = RangeByteRequest(self.base_start, self.base_stop)
        elif isinstance(byte_range, RangeByteRequest):
            s = self.base_start + byte_range.start
            e = min(self.base_start + byte_range.end, self.base_stop)
            if s >= e:
                return prototype.buffer.create_zero_length()
            req = RangeByteRequest(s, e)
        elif isinstance(byte_range, OffsetByteRequest):
            s = self.base_start + byte_range.offset
            if s >= self.base_stop:
                return prototype.buffer.create_zero_length()
            req = RangeByteRequest(s, self.base_stop)
        elif isinstance(byte_range, SuffixByteRequest):
            s = max(self.base_start, self.base_stop - byte_range.suffix)
            req = RangeByteRequest(s, self.base_stop)
        else:
            raise TypeError(f"Unsupported byte_range request: {byte_range!r}")
        return await self.store_path.get(prototype, req)


_SHARD_EMPTY_SENTINEL: int = (1 << 64) - 1


def _inspect_lpcodec_zarr_array(
    zarr_array: Any,
) -> tuple[Any, LpcodecCodec, ShardingCodec | None, str, bool, tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]:
    """Validate that `zarr_array` is a Zarr v3 array backed by `LpcodecCodec` (unsharded or sharded)."""
    aa = getattr(zarr_array, "async_array", zarr_array)
    metadata = getattr(aa, "metadata", None)
    if metadata is None or not hasattr(metadata, "codecs") or not hasattr(aa, "store_path"):
        raise TypeError(
            "Expected a Zarr v3 zarr.Array or zarr.AsyncArray backed by LpcodecCodec, "
            f"got {type(zarr_array).__name__}"
        )
    codecs = tuple(metadata.codecs)
    lp_codec: LpcodecCodec | None = None
    shard_codec: ShardingCodec | None = None
    if len(codecs) == 1 and isinstance(codecs[0], LpcodecCodec):
        lp_codec = codecs[0]
    elif len(codecs) == 1 and isinstance(codecs[0], ShardingCodec):
        sc = codecs[0]
        inner = tuple(sc.codecs)
        if len(inner) == 1 and isinstance(inner[0], LpcodecCodec):
            shard_codec = sc
            lp_codec = inner[0]
    if lp_codec is None:
        raise ValueError(
            "zarr_array must use LpcodecCodec directly (compressors=None) or as the sole inner "
            f"codec of ShardingCodec; found codecs={codecs!r}"
        )
    stored_dtype, is_complex = _zdtype_to_lpcodec_ext(metadata.data_type)
    arr_shape = tuple(int(s) for s in aa.shape)
    chunk_shape = tuple(int(s) for s in aa.chunks)
    shard_shape = tuple(int(s) for s in aa.shards) if aa.shards is not None else None
    return aa, lp_codec, shard_codec, stored_dtype, is_complex, arr_shape, chunk_shape, shard_shape


async def _load_shard_index_table(
    aa: Any,
    shard_codec: ShardingCodec,
    chunks_per_shard: tuple[int, ...],
    shard_coords: tuple[int, ...],
    prototype: BufferPrototype,
) -> np.ndarray[Any, Any] | None:
    """Decode one Zarr v3 `sharding_indexed` `(..., 2)` `uint64` index table via public Zarr APIs."""
    shard_key = aa.metadata.encode_chunk_key(shard_coords)
    shard_sp: StorePath = aa.store_path / shard_key
    index_shape = (*chunks_per_shard, 2)
    index_spec = ArraySpec(
        shape=index_shape,
        dtype=UInt64(),
        fill_value=_SHARD_EMPTY_SENTINEL,
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=prototype,
    )
    index_pipeline = get_pipeline_class().from_codecs(shard_codec.index_codecs)
    raw_idx_bytes = int(np.prod(index_shape, dtype=np.int64)) * 8
    idx_nbytes = index_pipeline.compute_encoded_size(raw_idx_bytes, index_spec)
    req: ByteRequest = (
        RangeByteRequest(0, idx_nbytes)
        if shard_codec.index_location == "start"
        else SuffixByteRequest(idx_nbytes)
    )
    idx_buf = await shard_sp.get(prototype, req)
    if idx_buf is None:
        return None
    decoded_batch = await index_pipeline.decode([(idx_buf, index_spec)])
    first = next(iter(decoded_batch), None)
    if first is None:
        return None
    return np.asarray(first.as_ndarray_like(), dtype=np.uint64).reshape(index_shape)


async def _prefetch_shard_indices(
    aa: Any,
    shard_codec: ShardingCodec | None,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_coords_list: Sequence[tuple[int, ...]],
    prototype: BufferPrototype,
) -> dict[tuple[int, ...], np.ndarray[Any, Any] | None]:
    """Fetch all distinct intersecting shard index footers/headers concurrently."""
    if shard_codec is None or shard_shape is None or not chunk_coords_list:
        return {}
    chunks_per_shard = tuple(s // c for s, c in zip(shard_shape, chunk_shape, strict=True))
    unique_shards = sorted(
        {
            tuple(cc // cps for cc, cps in zip(chunk_coords, chunks_per_shard, strict=True))
            for chunk_coords in chunk_coords_list
        }
    )
    sem = asyncio.Semaphore(max(1, int(zarr_config.get("async.concurrency", 10) or 10)))

    async def _one(sc: tuple[int, ...]) -> tuple[tuple[int, ...], np.ndarray[Any, Any] | None]:
        async with sem:
            tbl = await _load_shard_index_table(aa, shard_codec, chunks_per_shard, sc, prototype)
            return sc, tbl

    pairs = await asyncio.gather(*(_one(sc) for sc in unique_shards))
    return dict(pairs)


def _resolve_chunk_byte_getter_from_cache(
    aa: Any,
    shard_codec: ShardingCodec | None,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...] | None,
    chunk_coords: tuple[int, ...],
    shard_index_cache: dict[tuple[int, ...], np.ndarray[Any, Any] | None],
) -> ByteGetter | None:
    """Return a `ByteGetter` for `chunk_coords` using pre-fetched `shard_index_cache`."""
    if shard_codec is None:
        key = aa.metadata.encode_chunk_key(chunk_coords)
        return aa.store_path / key

    assert shard_shape is not None
    chunks_per_shard = tuple(s // c for s, c in zip(shard_shape, chunk_shape, strict=True))
    shard_coords = tuple(cc // cps for cc, cps in zip(chunk_coords, chunks_per_shard, strict=True))
    inner_coords = tuple(cc % cps for cc, cps in zip(chunk_coords, chunks_per_shard, strict=True))
    tbl = shard_index_cache.get(shard_coords)
    if tbl is None:
        return None
    offset_u64, nbytes_u64 = tbl[inner_coords]
    offset = int(offset_u64)
    nbytes = int(nbytes_u64)
    if offset == _SHARD_EMPTY_SENTINEL and nbytes == _SHARD_EMPTY_SENTINEL:
        return None
    shard_key = aa.metadata.encode_chunk_key(shard_coords)
    shard_sp: StorePath = aa.store_path / shard_key
    return _SubrangeByteGetter(shard_sp, offset, offset + nbytes)


async def _fetch_tile_ranges_from_getter(
    byte_getter: ByteGetter,
    prototype: BufferPrototype,
    prefix: bytes,
    prefix_len: int,
    ranges: Sequence[tuple[int, int | None]],
) -> list[bytes] | None:
    """Fetch any sub-chunk byte ranges not already covered by `prefix`."""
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
        store_path: StorePath | None = None
        base_offset = 0
        if isinstance(byte_getter, StorePath):
            store_path = byte_getter
        elif isinstance(byte_getter, _SubrangeByteGetter):
            store_path = byte_getter.store_path
            base_offset = byte_getter.base_start

        if store_path is not None and all(isinstance(r, RangeByteRequest) for r in missing_requests):
            range_reqs: list[RangeByteRequest] = [
                RangeByteRequest(base_offset + r.start, base_offset + r.end)
                for r in missing_requests
                if isinstance(r, RangeByteRequest)
            ]
            try:
                async for group in store_path.store.get_ranges(
                    store_path.path,
                    range_reqs,
                    prototype=prototype,
                    max_gap_bytes=zarr_config.get("array.sharding_coalesce_max_gap_bytes", 65536),
                    max_coalesced_bytes=zarr_config.get("array.sharding_coalesce_max_bytes", 1048576),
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
                *(byte_getter.get(prototype, req) for req in missing_requests)
            )
            for req_pos, buf in enumerate(results):
                if buf is None:
                    return None
                fetched_tiles[missing_indices[req_pos]] = buf.to_bytes()

    if any(t is None for t in fetched_tiles):
        return None
    return [t for t in fetched_tiles if t is not None]


async def _fetch_chunk_directory(
    byte_getter: ByteGetter,
    prototype: BufferPrototype,
    expected_elems: int,
    expected_dtype: str,
    expected_shape: tuple[int, ...],
) -> tuple[ChunkDirectory, bytes, int] | None:
    prefix_len = _INITIAL_PREFIX_BYTES
    while True:
        buf = await byte_getter.get(prototype, RangeByteRequest(0, prefix_len))
        if buf is None:
            return None
        prefix = buf.to_bytes()
        if len(prefix) == 0:
            return None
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
            f"lpcodec dtype mismatch: chunk has {directory.dtype!r}, expected {expected_dtype!r}"
        )
    if tuple(directory.shape) != expected_shape:
        raise ValueError(
            f"lpcodec shape mismatch: chunk has {tuple(directory.shape)}, expected {expected_shape}"
        )
    return directory, prefix, prefix_len


def _compute_cast_fill_scalar(
    stored_dtype: str,
    is_complex: bool,
    fill_value: Any,
    nodata_mode: str,
    eff_lp_out_dtype: str,
    out_np_dtype: np.dtype[Any],
    rounding: str,
    rounding_seed: int | None,
    saturate_overflow: bool,
    nodata_to_nan: bool,
    bfloat16_as_uint16: bool,
) -> np.ndarray[Any, Any]:
    """Compute a 1-element NumPy array holding the converted `fill_value` for missing Zarr chunks."""
    if is_complex:
        if fill_value is None:
            return np.zeros((1,), dtype=out_np_dtype)
        c_src = np.dtype("<c8") if stored_dtype == "float32" else np.dtype("<c16")
        f_src = np.dtype("<f4") if stored_dtype == "float32" else np.dtype("<f8")
        nd_kind, nd_bits = _map_complex_fill_value(stored_dtype, fill_value, nodata_mode)
        comp = np.asarray(fill_value, dtype=c_src).reshape(1).view(f_src)
        re_raw = int.from_bytes(comp[0:1].tobytes(), "little")
        im_raw = int.from_bytes(comp[1:2].tobytes(), "little")
        re_cast = py_cast_raw_element(
            re_raw,
            stored_dtype,
            nodata_kind=nd_kind,
            nodata_bits=nd_bits,
            out_dtype=eff_lp_out_dtype,
            rounding=rounding,
            rounding_seed=rounding_seed,
            saturate_overflow=saturate_overflow,
            nodata_to_nan=nodata_to_nan,
        )
        im_cast = py_cast_raw_element(
            im_raw,
            stored_dtype,
            nodata_kind=nd_kind,
            nodata_bits=nd_bits,
            out_dtype=eff_lp_out_dtype,
            rounding=rounding,
            rounding_seed=rounding_seed,
            saturate_overflow=saturate_overflow,
            nodata_to_nan=nodata_to_nan,
        )
        bw = 4 if eff_lp_out_dtype == "float32" else 8
        raw_pair = re_cast.to_bytes(bw, "little") + im_cast.to_bytes(bw, "little")
        le_c = np.dtype("<c8") if bw == 4 else np.dtype("<c16")
        return np.frombuffer(raw_pair, dtype=le_c).astype(out_np_dtype, copy=True)

    nd_kind, nd_bits = map_fill_value_to_nodata_args(stored_dtype, fill_value, nodata_mode)
    if fill_value is None:
        raw_bits = 0
    else:
        _, raw_bits = scalar_to_nodata_args(stored_dtype, fill_value)
        if nd_kind == "float_nan" and raw_bits == 0:
            # Canonical quiet NaN raw bits in stored_dtype
            raw_bits = {
                "float16": 0x7E00,
                "bfloat16": 0x7FC0,
                "float32": 0x7FC0_0000,
                "float64": 0x7FF8_0000_0000_0000,
            }[stored_dtype]
    cast_bits = py_cast_raw_element(
        raw_bits,
        stored_dtype,
        nodata_kind=nd_kind,
        nodata_bits=nd_bits,
        out_dtype=eff_lp_out_dtype,
        rounding=rounding,
        rounding_seed=rounding_seed,
        saturate_overflow=saturate_overflow,
        nodata_to_nan=nodata_to_nan,
    )
    bw = {
        "int8": 1,
        "uint8": 1,
        "int16": 2,
        "uint16": 2,
        "float16": 2,
        "bfloat16": 2,
        "int32": 4,
        "uint32": 4,
        "float32": 4,
        "int64": 8,
        "uint64": 8,
        "float64": 8,
    }[eff_lp_out_dtype]
    raw_le = cast_bits.to_bytes(bw, "little")
    return le_bytes_to_array(
        raw_le,
        eff_lp_out_dtype,
        (1,),
        target_dtype=out_np_dtype,
        bfloat16_as_uint16=bfloat16_as_uint16,
    )


def _iter_intersecting_chunks(
    box_start: Sequence[int],
    box_shape: Sequence[int],
    chunk_shape: Sequence[int],
) -> Iterator[tuple[tuple[int, ...], list[int], list[int], list[int]]]:
    """Yield `(chunk_coords, local_start, local_shape, box_offset)` for every intersecting chunk."""
    if any(s == 0 for s in box_shape):
        return
    axis_ranges: list[range] = []
    for bs, bl, cs in zip(box_start, box_shape, chunk_shape, strict=True):
        c_first = bs // cs
        c_last = (bs + bl - 1) // cs
        axis_ranges.append(range(c_first, c_last + 1))
    for chunk_coords in product(*axis_ranges):
        local_start: list[int] = []
        local_shape: list[int] = []
        box_off: list[int] = []
        for d, cc in enumerate(chunk_coords):
            origin = cc * chunk_shape[d]
            lo = max(origin, box_start[d])
            hi = min(origin + chunk_shape[d], box_start[d] + box_shape[d])
            local_start.append(lo - origin)
            local_shape.append(hi - lo)
            box_off.append(lo - box_start[d])
        yield chunk_coords, local_start, local_shape, box_off


class LpcodecZarrView:
    """Lazy reader-side `out_dtype` view over a Zarr v3 `zarr.Array` (analogous to `h5py`'s `dset.astype(...)`).

    Supports both unsharded `LpcodecCodec` arrays and `ShardingCodec(..., codecs=[LpcodecCodec()])`
    arrays on any Zarr v3 store (local filesystem, memory, HTTP/S3, or Icechunk `session.store`),
    exposing `.shape`, `.ndim`, `.dtype`, `.chunks`, `__getitem__`, and `__array__` for NumPy,
    `dask.array.from_array`, and `xarray` compatibility while converting inside L1/L3 sub-chunk
    scratch without allocating full-chunk source-dtype buffers.

    For custom per-subchunk reductions or shape/ndim-changing user code, use `iter_zarr_subchunks`.
    """

    def __init__(
        self,
        zarr_array: Any,
        *,
        out_dtype: Any = None,
        rounding: Rounding | str | dict[str, Any] | None = "nearest_even",
        saturate_overflow: bool = False,
        nodata_to_nan: bool = False,
        bfloat16_as_uint16: bool = False,
        num_threads: int | None = None,
    ) -> None:
        (
            aa,
            lp_codec,
            shard_codec,
            stored_dtype,
            is_complex,
            arr_shape,
            chunk_shape,
            shard_shape,
        ) = _inspect_lpcodec_zarr_array(zarr_array)
        nth = None if num_threads is None else validate_num_threads(num_threads)
        lp_out_dt, rnd, rnd_seed, sat, nd_nan, bf16_u16, _implied_complex = normalize_decode_options(
            out_dtype=out_dtype,
            rounding=rounding,
            saturate_overflow=saturate_overflow,
            nodata_to_nan=nodata_to_nan,
            bfloat16_as_uint16=bfloat16_as_uint16,
            allow_complex=is_complex,
            ensure_stochastic_seed=True,
        )
        if is_complex and bf16_u16:
            raise ValueError("bfloat16_as_uint16 is not applicable to complex Zarr arrays")
        eff_lp_dt = lp_out_dt if lp_out_dt is not None else stored_dtype
        if is_complex and eff_lp_dt not in ("float32", "float64"):
            raise ValueError(
                f"Complex Zarr array only supports complex64/float32 or complex128/float64 out_dtype, got {out_dtype!r}"
            )
        # Validate conversion pair eagerly via a 0-cost scalar check so unsupported casts
        # (such as Float -> Int) fail immediately on `zarr_view(...)` construction!
        py_cast_raw_element(
            0,
            stored_dtype,
            out_dtype=eff_lp_dt,
            rounding=rnd,
            rounding_seed=rnd_seed,
            saturate_overflow=sat,
            nodata_to_nan=nd_nan,
        )

        if is_complex:
            exposed_dt = np.dtype(np.complex64 if eff_lp_dt == "float32" else np.complex128)
        elif eff_lp_dt == "bfloat16" and bf16_u16:
            exposed_dt = np.dtype(np.uint16)
        else:
            exposed_dt = lpcodec_dtype_to_numpy(eff_lp_dt)

        self._zarr_array = zarr_array
        self._aa = aa
        self._lp_codec = lp_codec
        self._shard_codec = shard_codec
        self._stored_dtype = stored_dtype
        self._is_complex = is_complex
        self._shape = arr_shape
        self._chunks = chunk_shape
        self._shards = shard_shape
        self._eff_lp_out_dtype = eff_lp_dt
        self._rounding = rnd
        self._rounding_seed = rnd_seed
        self._saturate_overflow = sat
        self._nodata_to_nan = nd_nan
        self._bfloat16_as_uint16 = bf16_u16
        self._dtype = exposed_dt
        self._num_threads = nth

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return int(np.prod(self._shape, dtype=np.int64)) if self._shape else 1

    @property
    def chunks(self) -> tuple[int, ...]:
        return self._chunks

    @property
    def shards(self) -> tuple[int, ...] | None:
        return self._shards

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._dtype

    @property
    def attrs(self) -> Any:
        return self._zarr_array.attrs

    @property
    def codec(self) -> LpcodecCodec:
        """Return the underlying `LpcodecCodec` configured in `zarr.json` (unsharded or sharded)."""
        return self._lp_codec

    @property
    def codec_config(self) -> dict[str, Any]:
        """Return the `LpcodecCodec` compression options dictionary stored in `zarr.json`."""
        return dict(self._lp_codec.configuration)

    @property
    def name(self) -> Any:
        return getattr(self._zarr_array, "name", None)

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("len() of unsized 0D LpcodecZarrView")
        return self._shape[0]

    def __repr__(self) -> str:
        return (
            f"LpcodecZarrView(shape={self._shape}, chunks={self._chunks}, "
            f"stored_dtype={self._stored_dtype!r}, dtype={self._dtype!r}, rounding={self._rounding!r})"
        )

    def __array__(
        self, dtype: Any = None, copy: bool | None = None
    ) -> np.ndarray[Any, Any]:
        arr = self[...]
        if dtype is not None and arr.dtype != np.dtype(dtype):
            return arr.astype(dtype)
        if copy:
            return arr.copy()
        return arr

    async def _read_box_async(
        self,
        box_start: list[int],
        box_shape: list[int],
        squeeze_axes: tuple[bool, ...],
    ) -> np.ndarray[Any, Any]:
        prototype = default_buffer_prototype()
        total = int(np.prod(box_shape, dtype=np.int64)) if box_shape else 1
        out_squeezed_shape = tuple(
            length for length, sq in zip(box_shape, squeeze_axes, strict=True) if not sq
        )
        if total == 0:
            return np.empty(out_squeezed_shape, dtype=self._dtype)

        fill_scalar = _compute_cast_fill_scalar(
            self._stored_dtype,
            self._is_complex,
            self._aa.metadata.fill_value,
            self._lp_codec.nodata_mode,
            self._eff_lp_out_dtype,
            self._dtype,
            self._rounding,
            self._rounding_seed,
            self._saturate_overflow,
            self._nodata_to_nan,
            self._bfloat16_as_uint16,
        )
        out_full = np.empty(tuple(box_shape), dtype=self._dtype)
        out_full[...] = fill_scalar[0]

        chunk_specs = list(_iter_intersecting_chunks(box_start, box_shape, self._chunks))
        if not chunk_specs:
            return out_full

        shard_index_cache = await _prefetch_shard_indices(
            self._aa,
            self._shard_codec,
            self._chunks,
            self._shards,
            [cc for cc, *_ in chunk_specs],
            prototype,
        )
        comp_chunk_shape = (*self._chunks, 2) if self._is_complex else self._chunks
        expected_chunk_elems = int(np.prod(comp_chunk_shape, dtype=np.int64)) if comp_chunk_shape else 1
        sem = asyncio.Semaphore(max(1, int(zarr_config.get("async.concurrency", 10) or 10)))

        def _decode_full_chunk_sync(raw_encoded: bytes) -> tuple[str, list[int], bytearray]:
            with _claim_zarr_threads(self._num_threads) as threads:
                return decode_bytes(
                    raw_encoded,
                    expected_chunk_elems,
                    threads,
                    self._eff_lp_out_dtype,
                    self._rounding,
                    self._rounding_seed,
                    self._saturate_overflow,
                    self._nodata_to_nan,
                )

        def _gather_box_cast_sync(
            directory: ChunkDirectory,
            box_plan: BoxPartialDecodePlan,
            tile_bytes_list: list[bytes],
        ) -> tuple[str, bytearray]:
            with _claim_zarr_threads(self._num_threads) as threads:
                return py_gather_box_partial_decode(
                    directory,
                    box_plan,
                    tile_bytes_list,
                    num_threads=threads,
                    out_dtype=self._eff_lp_out_dtype,
                    rounding=self._rounding,
                    rounding_seed=self._rounding_seed,
                    saturate_overflow=self._saturate_overflow,
                    nodata_to_nan=self._nodata_to_nan,
                )

        async def _load_one_chunk(
            chunk_coords: tuple[int, ...],
            local_start: list[int],
            local_shape: list[int],
            box_off: list[int],
        ) -> None:
            async with sem:
                getter = _resolve_chunk_byte_getter_from_cache(
                    self._aa,
                    self._shard_codec,
                    self._chunks,
                    self._shards,
                    chunk_coords,
                    shard_index_cache,
                )
                if getter is None:
                    return

                is_full_chunk = (
                    local_start == [0] * len(self._chunks)
                    and local_shape == list(self._chunks)
                )
                dst_slices = tuple(
                    slice(bo, bo + ls) for bo, ls in zip(box_off, local_shape, strict=True)
                )

                if is_full_chunk:
                    buf = await getter.get(prototype)
                    if buf is None:
                        return
                    raw_encoded = buf.to_bytes()
                    if len(raw_encoded) == 0:
                        return
                    dec_dt, dec_shape, raw_le = await asyncio.to_thread(
                        _decode_full_chunk_sync, raw_encoded
                    )
                    if tuple(dec_shape) != comp_chunk_shape:
                        raise ValueError(
                            f"lpcodec shape mismatch: chunk has {tuple(dec_shape)}, expected {comp_chunk_shape}"
                        )
                    if self._is_complex:
                        le_c = np.dtype("<c8") if dec_dt == "float32" else np.dtype("<c16")
                        chunk_arr = np.frombuffer(raw_le, dtype=le_c).reshape(self._chunks)
                        if chunk_arr.dtype != self._dtype:
                            chunk_arr = chunk_arr.astype(self._dtype, copy=False)
                    else:
                        chunk_arr = le_bytes_to_array(
                            raw_le,
                            dec_dt,
                            self._chunks,
                            target_dtype=self._dtype,
                            bfloat16_as_uint16=self._bfloat16_as_uint16,
                        )
                    out_full[dst_slices] = chunk_arr
                    return

                dir_res = await _fetch_chunk_directory(
                    getter, prototype, expected_chunk_elems, self._stored_dtype, comp_chunk_shape
                )
                if dir_res is None:
                    return
                directory, prefix, prefix_len = dir_res

                comp_start = [*local_start, 0] if self._is_complex else local_start
                comp_shape = [*local_shape, 2] if self._is_complex else local_shape
                box_plan = await asyncio.to_thread(
                    py_plan_box_partial_decode, directory, comp_start, comp_shape
                )
                tile_bytes_list = await _fetch_tile_ranges_from_getter(
                    getter, prototype, prefix, prefix_len, box_plan.tile_byte_ranges
                )
                if tile_bytes_list is None:
                    return

                dec_dt, raw_le = await asyncio.to_thread(
                    _gather_box_cast_sync, directory, box_plan, tile_bytes_list
                )
                if self._is_complex:
                    le_c = np.dtype("<c8") if dec_dt == "float32" else np.dtype("<c16")
                    part_arr = np.frombuffer(raw_le, dtype=le_c).reshape(tuple(local_shape))
                    if part_arr.dtype != self._dtype:
                        part_arr = part_arr.astype(self._dtype, copy=False)
                else:
                    part_arr = le_bytes_to_array(
                        raw_le,
                        dec_dt,
                        tuple(local_shape),
                        target_dtype=self._dtype,
                        bfloat16_as_uint16=self._bfloat16_as_uint16,
                    )
                out_full[dst_slices] = part_arr

        await asyncio.gather(
            *(_load_one_chunk(cc, ls, lsh, bo) for cc, ls, lsh, bo in chunk_specs)
        )

        if any(squeeze_axes):
            idx = tuple(0 if sq else slice(None) for sq in squeeze_axes)
            res = out_full[idx]
            return np.asarray(res) if res.ndim > 0 else np.array(res, dtype=out_full.dtype)
        return out_full

    def __getitem__(self, selection: Any) -> np.ndarray[Any, Any]:
        box_info = _selection_to_box_and_shape(selection, self._shape)
        if box_info is not None:
            box_start, box_shape, _out_shape, _total = box_info
            norm = _normalize_selection_tuple(selection, self.ndim)
            assert norm is not None
            squeeze_axes = tuple(not isinstance(s, slice) for s in norm)
            return zarr_sync(self._read_box_async(box_start, box_shape, squeeze_axes))

        # Non-unit-step slice or coordinate/mask indexing: compute minimal bounding box across
        # selected indices along each axis, read only that bounding box in `out_dtype`, and slice!
        coords_and_shape = _selection_to_coords_and_shape(selection, self._shape)
        if coords_and_shape is not None:
            coords, out_shape = coords_and_shape
            if coords.shape[0] == 0:
                return np.empty(out_shape, dtype=self._dtype)
            mins = coords.min(axis=0).astype(np.int64)
            maxs = coords.max(axis=0).astype(np.int64)
            b_start = [int(lo) for lo in mins]
            b_shape = [int(hi - lo + 1) for lo, hi in zip(mins, maxs, strict=True)]
            bbox_arr = zarr_sync(
                self._read_box_async(b_start, b_shape, (False,) * self.ndim)
            )
            rel = tuple((coords[:, d] - np.uint64(b_start[d])).astype(np.intp) for d in range(self.ndim))
            gathered = bbox_arr[rel] if self.ndim > 0 else bbox_arr.reshape(1)[0:1]
            return gathered.reshape(out_shape)

        full = zarr_sync(
            self._read_box_async([0] * self.ndim, list(self._shape), (False,) * self.ndim)
        )
        return np.ascontiguousarray(full[selection])


def get_zarr_codec(zarr_array: Any) -> LpcodecCodec:
    """Return the `LpcodecCodec` configured on `zarr_array` (unwrapping `ShardingCodec` automatically)."""
    _, lp_codec, *_ = _inspect_lpcodec_zarr_array(zarr_array)
    return lp_codec


def zarr_codec_config(zarr_array: Any) -> dict[str, Any]:
    """Read back the complete `LpcodecCodec` compression options dictionary stored in `zarr.json`."""
    return dict(get_zarr_codec(zarr_array).configuration)


def zarr_view(
    zarr_array: Any,
    *,
    out_dtype: Any = None,
    rounding: Rounding | str | dict[str, Any] | None = "nearest_even",
    saturate_overflow: bool = False,
    nodata_to_nan: bool = False,
    bfloat16_as_uint16: bool = False,
    num_threads: int | None = None,
) -> LpcodecZarrView:
    """Return a lazy `LpcodecZarrView` over a Zarr v3 `zarr.Array` (unsharded or sharded)."""
    return LpcodecZarrView(
        zarr_array,
        out_dtype=out_dtype,
        rounding=rounding,
        saturate_overflow=saturate_overflow,
        nodata_to_nan=nodata_to_nan,
        bfloat16_as_uint16=bfloat16_as_uint16,
        num_threads=num_threads,
    )


def iter_zarr_subchunks(
    zarr_array: Any,
    selection: Any = Ellipsis,
    *,
    out_dtype: Any = None,
    rounding: Rounding | str | dict[str, Any] | None = "nearest_even",
    saturate_overflow: bool = False,
    nodata_to_nan: bool = False,
    bfloat16_as_uint16: bool = False,
    batch_tiles: int = 16,
    num_threads: int = 0,
) -> Iterator[DecodedSubchunk]:
    """Stream decoded `DecodedSubchunk` tiles intersecting `selection` from a Zarr v3 `zarr.Array`.

    Fetches only the intersecting shard indices and `LPCodec1` sub-chunk byte ranges and decodes +
    casts each batch without holding the GIL, keeping peak memory bounded to `batch_tiles` sub-chunks.
    Each yielded `sc` exposes `sc.slices` (`sc.selection_slices`) relative to `selection`, plus
    `sc.array_slices` and `sc.chunk_slices`.
    """
    (
        aa,
        _lp_codec,
        shard_codec,
        stored_dtype,
        is_complex,
        arr_shape,
        chunk_shape,
        shard_shape,
    ) = _inspect_lpcodec_zarr_array(zarr_array)
    if is_complex:
        raise ValueError("iter_zarr_subchunks currently requires a scalar/real Zarr array")
    if isinstance(batch_tiles, bool) or not isinstance(batch_tiles, int) or batch_tiles < 1:
        raise ValueError(f"batch_tiles must be an integer >= 1, got {batch_tiles!r}")
    threads = validate_num_threads(num_threads)
    lp_out_dt, rnd, rnd_seed, sat, nd_nan, bf16_u16, _ = normalize_decode_options(
        out_dtype=out_dtype,
        rounding=rounding,
        saturate_overflow=saturate_overflow,
        nodata_to_nan=nodata_to_nan,
        bfloat16_as_uint16=bfloat16_as_uint16,
        ensure_stochastic_seed=True,
    )
    eff_lp_dt = lp_out_dt if lp_out_dt is not None else stored_dtype
    py_cast_raw_element(
        0,
        stored_dtype,
        out_dtype=eff_lp_dt,
        rounding=rnd,
        rounding_seed=rnd_seed,
        saturate_overflow=sat,
        nodata_to_nan=nd_nan,
    )

    if selection is None:
        selection = Ellipsis
    box_info = _selection_to_box_and_shape(selection, arr_shape)
    if box_info is None:
        raise ValueError(
            "iter_zarr_subchunks requires a unit-step slice / bounding-box selection "
            f"(e.g. `...` or `(slice(y0, y1), slice(x0, x1))`), got {selection!r}"
        )
    box_start, box_shape, _out_shape, total = box_info
    if total == 0:
        return
    box_start_t = tuple(int(s) for s in box_start)

    prototype = default_buffer_prototype()
    chunk_specs = list(_iter_intersecting_chunks(box_start, box_shape, chunk_shape))
    if not chunk_specs:
        return
    shard_index_cache = zarr_sync(
        _prefetch_shard_indices(
            aa, shard_codec, chunk_shape, shard_shape, [cc for cc, *_ in chunk_specs], prototype
        )
    )
    expected_chunk_elems = int(np.prod(chunk_shape, dtype=np.int64)) if chunk_shape else 1

    async def _fetch_chunk_plan_and_tiles(
        chunk_coords: tuple[int, ...],
        local_start: list[int],
        local_shape: list[int],
    ) -> tuple[ChunkDirectory, BoxPartialDecodePlan, list[bytes]] | None:
        getter = _resolve_chunk_byte_getter_from_cache(
            aa, shard_codec, chunk_shape, shard_shape, chunk_coords, shard_index_cache
        )
        if getter is None:
            return None
        dir_res = await _fetch_chunk_directory(
            getter, prototype, expected_chunk_elems, stored_dtype, chunk_shape
        )
        if dir_res is None:
            return None
        directory, prefix, prefix_len = dir_res
        plan = await asyncio.to_thread(
            py_plan_box_partial_decode, directory, local_start, local_shape
        )
        tiles = await _fetch_tile_ranges_from_getter(
            getter, prototype, prefix, prefix_len, plan.tile_byte_ranges
        )
        if tiles is None:
            return None
        return directory, plan, tiles

    for chunk_coords, local_start, local_shape, _box_off in chunk_specs:
        fetched = zarr_sync(_fetch_chunk_plan_and_tiles(chunk_coords, local_start, local_shape))
        if fetched is None:
            continue
        directory, box_plan, tile_bytes_list = fetched
        chunk_origin = tuple(cc * cs for cc, cs in zip(chunk_coords, chunk_shape, strict=True))
        num_slots = len(tile_bytes_list)
        for start_slot in range(0, num_slots, batch_tiles):
            batch = tile_bytes_list[start_slot : start_slot + batch_tiles]
            dec_dt, items = py_decode_box_slot_batch(
                directory,
                box_plan,
                batch,
                start_slot,
                out_dtype=eff_lp_dt,
                rounding=rnd,
                rounding_seed=rnd_seed,
                saturate_overflow=sat,
                nodata_to_nan=nd_nan,
                num_threads=threads,
            )
            for tid, tcoords, cstart, oshape, dkey, raw_le in items:
                shp_t = tuple(int(x) for x in oshape)
                cstart_t = tuple(int(x) for x in cstart)
                tile_arr = le_bytes_to_array(
                    raw_le,
                    dec_dt,
                    shp_t,
                    bfloat16_as_uint16=bf16_u16,
                )
                arr_off = tuple(
                    co + cs for co, cs in zip(chunk_origin, cstart_t, strict=True)
                )
                sel_off = tuple(
                    ao - bs for ao, bs in zip(arr_off, box_start_t, strict=True)
                )
                yield DecodedSubchunk(
                    tile_id=int(tid),
                    tile_coords=tuple(int(x) for x in tcoords),
                    chunk_offset=cstart_t,
                    shape=shp_t,
                    data=tile_arr,
                    dither_key=dkey,
                    chunk_coords=chunk_coords,
                    array_offset=arr_off,
                    selection_offset=sel_off,
                )


def _is_all_fill_chunk(
    chunk_arr: np.ndarray[Any, Any],
    fill_value: Any,
    lp_dtype: str,
    is_complex: bool,
    nodata_mode: str,
    exact_special_bits: int | None,
) -> bool:
    if fill_value is None:
        return False
    if is_complex:
        c_dt = np.dtype("<c8") if lp_dtype == "float32" else np.dtype("<c16")
        u_dt = np.dtype("<u4") if lp_dtype == "float32" else np.dtype("<u8")
        fv_c = np.asarray(fill_value, dtype=c_dt).reshape(1)
        fv_u = fv_c.view(u_dt).reshape(2)
        arr_c = np.ascontiguousarray(chunk_arr, dtype=c_dt)
        arr_u = arr_c.view(u_dt).reshape(-1, 2)
        nd_kind, _ = _map_complex_fill_value(lp_dtype, fill_value, nodata_mode)
        for comp_idx, comp_val in enumerate((fv_c.real[0], fv_c.imag[0])):
            col_u = arr_u[:, comp_idx]
            if nd_kind == "float_nan" and np.isnan(comp_val):
                comp_f = arr_c.real if comp_idx == 0 else arr_c.imag
                if not bool(np.isnan(comp_f).all()):
                    return False
                if exact_special_bits is not None and exact_special_bits != int(fv_u[comp_idx]):
                    if bool(np.any(col_u == exact_special_bits)):
                        return False
            else:
                if not bool(np.all(col_u == fv_u[comp_idx])):
                    return False
        return True

    le_dt = lpcodec_dtype_to_numpy(lp_dtype, little_endian=True)
    u_dt = np.dtype(f"<u{le_dt.itemsize}") if le_dt.itemsize > 1 else np.dtype("|u1")
    fv_arr = np.asarray(fill_value, dtype=le_dt).reshape(1)
    fv_u = fv_arr.view(u_dt)[0]
    fv_bits = int(fv_u)
    arr_le = np.ascontiguousarray(chunk_arr, dtype=le_dt)
    raw_u = arr_le.view(u_dt)
    nd_kind, _ = map_fill_value_to_nodata_args(lp_dtype, fill_value, nodata_mode)
    if nd_kind == "float_nan" and is_float_nan_bits(lp_dtype, fv_bits):
        if lp_dtype == "bfloat16":
            all_nan = bool(np.all(((raw_u & 0x7F80) == 0x7F80) & ((raw_u & 0x007F) != 0)))
        else:
            all_nan = bool(np.isnan(arr_le).all())
        if not all_nan:
            return False
        if exact_special_bits is not None and exact_special_bits != fv_bits:
            if bool(np.any(raw_u == exact_special_bits)):
                return False
        return True
    return bool(np.all(raw_u == fv_u))


def sharded_codec(
    chunk_shape: Sequence[int],
    *,
    index_location: str = "start",
    index_codecs: Sequence[Any] | None = None,
    **lpcodec_kwargs: Any,
) -> ShardingCodec:
    """Construct a cloud-friendly Zarr v3 `ShardingCodec` wrapping `LpcodecCodec` with `index_location="start"`.

    Why `index_location="start"` defaults here:
        Zarr-Python's `zarr.create_array(..., chunks=inner, shards=outer, serializer=LpcodecCodec())`
        defaults `ShardingCodec.index_location` to `"end"`, which issues HTTP suffix range requests
        (`Range: bytes=-N`) that Azure Blob Storage and several HTTP proxies ignore or turn into
        full-blob downloads. Placing the shard index at `"start"` enables single-prefix / forward
        HTTP `Range` reads across AWS S3, GCS, Azure Blob Storage, and browser `zarrita` viewers.

    Usage with `zarr.create_array`:
        Pass the **outer shard shape** as `chunks=shard_shape`, `shards=None`, and `compressors=None`:

        ```python
        z = zarr.create_array(
            store,
            shape=(3035, 600, 900),
            chunks=(16, 600, 900),  # outer shard shape
            dtype="float32",
            fill_value=np.nan,
            serializer=lpcodec.sharded_codec(
                chunk_shape=(16, 200, 225),  # inner LPCodec chunk shape
                tolerance=lpcodec.Tolerance.heteroscedastic_noise_sigma(
                    step_over_sigma=1.0, ancillary_variable="ch4_uncertainty"
                ),
                dither=lpcodec.Dither.dataset_seeded(20260101),
            ),
            compressors=None,
        )
        ```
    """
    inner = validate_subchunk_shape(chunk_shape)
    if inner is None or len(inner) == 0:
        raise ValueError("sharded_codec requires a non-empty positive integer chunk_shape")
    if index_location not in ("start", "end"):
        raise ValueError(
            f"index_location must be 'start' or 'end', got {index_location!r}"
        )
    lp_codec = LpcodecCodec(**lpcodec_kwargs)
    kwargs: dict[str, Any] = {
        "chunk_shape": inner,
        "codecs": [lp_codec],
        "index_location": index_location,
    }
    if index_codecs is not None:
        kwargs["index_codecs"] = list(index_codecs)
    return ShardingCodec(**kwargs)


def write_zarr(
    zarr_array: Any,
    data: Any,
    *,
    selection: Any = Ellipsis,
    max_error_map: Any = None,
    noise_sigma_map: Any = None,
    step_over_sigma: float | None = None,
    nan_sigma_policy: str | None = None,
    dataset_seed: int | None = None,
    elide_fill_chunks: bool = True,
    max_concurrency: int | None = None,
    num_threads: int | None = None,
) -> int:
    """Write a chunk-aligned (or shard-aligned on `ShardingCodec` arrays) array region into Zarr v3.

    Supports:
        - Zero-expansion broadcasted `max_error_map` or `noise_sigma_map` (any shape broadcastable
          to `data.shape`, such as `(128,)`, `(H, W, 1)`, or `()`), where `0.0` forces 100% lossless
          passthrough on that sub-chunk,
        - Declarative `LpcodecCodec(tolerance=Tolerance.heteroscedastic_noise_sigma(..., nan_sigma_policy=...))`,
          `Tolerance.heteroscedastic_max_error(..., nan_sigma_policy=...)`, and `Dither.dataset_seeded(seed)`
          (inheriting `step_over_sigma`, `nan_sigma_policy`, and `dataset_seed` automatically from `zarr.json`
          and rejecting conflicting write-time overrides so `zarr.json` stays 100% truthful),
        - Declarative `LpcodecCodec(tolerance=Tolerance.per_axis_absolute(...))` when no map is passed,
        - Automatic `0 B` elision of all-`fill_value`/`NaN` chunks, inner shard slots, and empty shards.

    Returns the total number of compressed bytes written to the Zarr store.
    """
    if max_error_map is not None and noise_sigma_map is not None:
        raise ValueError("Specify at most one of 'max_error_map' or 'noise_sigma_map'")
    explicit_policy = (
        validate_nan_sigma_policy(nan_sigma_policy) if nan_sigma_policy is not None else None
    )
    if step_over_sigma is not None:
        if isinstance(step_over_sigma, bool) or not isinstance(step_over_sigma, (int, float)):
            raise TypeError(f"step_over_sigma must be a real number, got {type(step_over_sigma).__name__}")
        if not np.isfinite(float(step_over_sigma)) or float(step_over_sigma) < 0.0:
            raise ValueError(f"step_over_sigma must be finite and >= 0, got {step_over_sigma!r}")
    if dataset_seed is not None:
        if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int) or dataset_seed < 0 or dataset_seed >= (1 << 128):
            raise ValueError(f"dataset_seed must be an integer in 0..2^128, got {dataset_seed!r}")
    elide_f = validate_bool_flag(elide_fill_chunks, "elide_fill_chunks")
    nth = None if num_threads is None else validate_num_threads(num_threads)
    if max_concurrency is not None and (isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1):
        raise ValueError(f"max_concurrency must be a positive int or None, got {max_concurrency!r}")

    (
        aa,
        lp_codec,
        shard_codec,
        stored_dtype,
        is_complex,
        arr_shape,
        chunk_shape,
        shard_shape,
    ) = _inspect_lpcodec_zarr_array(zarr_array)

    # Enforce truthful `zarr.json` declarative metadata before writing any chunks:
    cfg_seed = lp_codec.dither.dataset_seed_u128
    if dataset_seed is not None:
        if cfg_seed is None:
            raise ValueError(
                f"write_zarr received dataset_seed={dataset_seed}, but array LpcodecCodec metadata "
                f"declares dither={lp_codec.dither.to_dict()!r}; configure LpcodecCodec("
                "dither=Dither.dataset_seeded(seed)) so zarr.json truthfully records the seed"
            )
        if dataset_seed != cfg_seed:
            raise ValueError(
                f"write_zarr dataset_seed={dataset_seed} conflicts with codec metadata dataset_seed={cfg_seed}"
            )
    eff_dataset_seed = cfg_seed

    if noise_sigma_map is not None:
        if lp_codec.tolerance.mode != "heteroscedastic_noise_sigma":
            raise ValueError(
                f"write_zarr received noise_sigma_map, but array LpcodecCodec metadata declares "
                f"tolerance={lp_codec.tolerance.to_dict()!r}; configure LpcodecCodec("
                "tolerance=Tolerance.heteroscedastic_noise_sigma(...)) so zarr.json truthfully "
                "records bounded-error compression"
            )
        assert lp_codec.tolerance.factor is not None
        cfg_step = float(lp_codec.tolerance.factor)
        if step_over_sigma is not None and float(step_over_sigma) != cfg_step:
            raise ValueError(
                f"write_zarr step_over_sigma={float(step_over_sigma)!r} conflicts with codec metadata "
                f"step_over_sigma={cfg_step!r}"
            )
        eff_step_ratio = cfg_step
        cfg_policy = lp_codec.tolerance.nan_sigma_policy or "error"
        if explicit_policy is not None and explicit_policy != cfg_policy:
            raise ValueError(
                f"write_zarr nan_sigma_policy={explicit_policy!r} conflicts with codec metadata "
                f"nan_sigma_policy={cfg_policy!r}; configure Tolerance.heteroscedastic_noise_sigma("
                f"..., nan_sigma_policy={explicit_policy!r})"
            )
        map_policy = cfg_policy
    elif max_error_map is not None:
        if lp_codec.tolerance.mode != "heteroscedastic_max_error":
            raise ValueError(
                f"write_zarr received max_error_map, but array LpcodecCodec metadata declares "
                f"tolerance={lp_codec.tolerance.to_dict()!r}; configure LpcodecCodec("
                "tolerance=Tolerance.heteroscedastic_max_error(...)) so zarr.json truthfully "
                "records bounded-error compression"
            )
        if step_over_sigma is not None:
            raise ValueError("step_over_sigma is only valid with noise_sigma_map")
        eff_step_ratio = 1.0
        cfg_policy = lp_codec.tolerance.nan_sigma_policy or "error"
        if explicit_policy is not None and explicit_policy != cfg_policy:
            raise ValueError(
                f"write_zarr nan_sigma_policy={explicit_policy!r} conflicts with codec metadata "
                f"nan_sigma_policy={cfg_policy!r}; configure Tolerance.heteroscedastic_max_error("
                f"..., nan_sigma_policy={explicit_policy!r})"
            )
        map_policy = cfg_policy
    else:
        if lp_codec.tolerance.mode in (
            "heteroscedastic_noise_sigma",
            "heteroscedastic_max_error",
        ):
            raise ValueError(
                f"Array configures tolerance mode {lp_codec.tolerance.mode!r}; pass "
                f"{'noise_sigma_map' if lp_codec.tolerance.mode == 'heteroscedastic_noise_sigma' else 'max_error_map'} "
                "to write_zarr"
            )
        if step_over_sigma is not None:
            raise ValueError("step_over_sigma requires noise_sigma_map")
        if explicit_policy is not None:
            raise ValueError("nan_sigma_policy requires noise_sigma_map or max_error_map")
        eff_step_ratio = 1.0
        map_policy = "error"

    if selection is None:
        selection = Ellipsis
    box_info = _selection_to_box_and_shape(selection, arr_shape)
    if box_info is None:
        raise ValueError(
            "write_zarr requires a unit-step slice selection aligned to chunk/shard boundaries, "
            f"got {selection!r}"
        )
    box_start, box_shape, out_shape, total = box_info
    if len(out_shape) != len(arr_shape):
        raise ValueError(
            "write_zarr selection must preserve array dimensionality (use length-1 slices like `t:t+1` instead of integer indexing)"
        )

    native_dt = aa.metadata.data_type.to_native_dtype()
    arr_data = np.asarray(data, dtype=native_dt)
    if arr_data.shape != out_shape:
        raise ValueError(
            f"write_zarr data shape {arr_data.shape} does not match selection shape {out_shape}"
        )

    unit_shape = shard_shape if shard_codec is not None else chunk_shape
    assert unit_shape is not None
    unit_label = "shard" if shard_codec is not None else "chunk"
    if total > 0:
        for d, (bs, bl, us, full_s) in enumerate(
            zip(box_start, box_shape, unit_shape, arr_shape, strict=True)
        ):
            end = bs + bl
            if bs % us != 0 or (end % us != 0 and end != full_s):
                raise ValueError(
                    f"write_zarr selection on axis {d} ({bs}..{end}) must be aligned to {unit_label} extent {us} (array extent {full_s})"
                )

    bcast_map: np.ndarray[Any, Any] | None = None
    is_sigma_map = noise_sigma_map is not None
    raw_map_arg = noise_sigma_map if is_sigma_map else max_error_map
    map_label = "noise_sigma_map" if is_sigma_map else "max_error_map"
    if raw_map_arg is not None:
        m_arr = np.asarray(raw_map_arg)
        if m_arr.dtype == np.bool_ or np.iscomplexobj(m_arr) or not (
            np.issubdtype(m_arr.dtype, np.floating) or np.issubdtype(m_arr.dtype, np.integer)
        ):
            raise TypeError(f"{map_label} must be a real numeric array, got dtype {m_arr.dtype!r}")
        m_shape = tuple(int(s) for s in m_arr.shape)
        if not _is_broadcast_compatible(m_shape, out_shape):
            raise ValueError(
                f"{map_label} shape {m_shape} is not broadcast-compatible with data shape {out_shape}"
            )
        if total > 0:
            # Zero-copy stride-0 broadcast view!
            bcast_map = np.broadcast_to(m_arr, out_shape)

    has_hetero_map = raw_map_arg is not None
    if not has_hetero_map and lp_codec.tolerance.mode in (
        "heteroscedastic_noise_sigma",
        "heteroscedastic_max_error",
    ):
        raise ValueError(
            f"Array configures tolerance mode {lp_codec.tolerance.mode!r}; pass noise_sigma_map or max_error_map to write_zarr"
        )
    if total == 0:
        return 0

    fill_value = aa.metadata.fill_value
    comp_chunk_shape = (*chunk_shape, 2) if is_complex else chunk_shape
    msc_list = max_subchunk_shape_to_rust(
        lp_codec.max_subchunk_shape,
        is_complex=is_complex,
        logical_ndim=len(chunk_shape),
    )
    if is_complex:
        nodata_kind, nodata_bits = _map_complex_fill_value(
            stored_dtype, fill_value, lp_codec.nodata_mode
        )
        sc_list = (
            [*lp_codec.subchunk_shape, 2]
            if (lp_codec.subchunk_shape is not None and len(lp_codec.subchunk_shape) == len(chunk_shape))
            else (list(lp_codec.subchunk_shape) if lp_codec.subchunk_shape is not None else None)
        )
        order_list = (
            [*lp_codec.dim_order, len(chunk_shape)]
            if (lp_codec.dim_order is not None and len(lp_codec.dim_order) == len(chunk_shape))
            else (list(lp_codec.dim_order) if lp_codec.dim_order is not None else None)
        )
        target_elems = lp_codec.subchunk_target_elems * 2
    else:
        nodata_kind, nodata_bits = map_fill_value_to_nodata_args(
            stored_dtype, fill_value, lp_codec.nodata_mode
        )
        sc_list = list(lp_codec.subchunk_shape) if lp_codec.subchunk_shape is not None else None
        order_list = list(lp_codec.dim_order) if lp_codec.dim_order is not None else None
        target_elems = lp_codec.subchunk_target_elems

    tol_mode, tol_a, tol_b, tol_kb = lp_codec.tolerance.to_rust_args(
        allow_hetero_placeholder=has_hetero_map
    )
    per_axis_default = (
        lp_codec.tolerance.per_axis_map_for_shape(chunk_shape, is_complex=is_complex)
        if bcast_map is None
        else None
    )
    eff_codec_threads = nth if nth is not None else lp_codec.num_threads

    def _dither_for_chunk(chunk_coords: tuple[int, ...]) -> tuple[str, list[int] | None]:
        if eff_dataset_seed is None:
            return lp_codec.dither.to_rust_args()
        if lp_codec.dither.unknown_fields is not None:
            return lp_codec.dither.to_rust_args()
        if lp_codec.dither.mode == "none":
            return ("none", None)
        ck = py_derive_chunk_key(eff_dataset_seed, list(chunk_coords))
        key4 = list(u128_to_key4(ck))
        if lp_codec.dither.mode in (
            "auto_with_relative",
            "seeded_with_relative",
            "dataset_seeded_with_relative",
        ):
            return ("seeded_with_relative", key4)
        return ("seeded", key4)

    def _encode_chunk_sync(
        chunk_coords: tuple[int, ...],
        rel_slices: tuple[slice, ...],
        valid_shape: tuple[int, ...],
    ) -> bytes | None:
        sub_view = arr_data[rel_slices]
        if valid_shape == chunk_shape:
            chunk_arr = sub_view
        else:
            chunk_arr = np.empty(chunk_shape, dtype=native_dt)
            if fill_value is not None:
                chunk_arr[...] = fill_value
            else:
                chunk_arr.fill(0)
            pad_slices = tuple(slice(0, vs) for vs in valid_shape)
            chunk_arr[pad_slices] = sub_view

        if elide_f and _is_all_fill_chunk(
            chunk_arr,
            fill_value,
            stored_dtype,
            is_complex,
            lp_codec.nodata_mode,
            lp_codec.exact_special_bits,
        ):
            return None

        if is_complex:
            le_c_dt = np.dtype("<c8") if stored_dtype == "float32" else np.dtype("<c16")
            le_f_dt = np.dtype("<f4") if stored_dtype == "float32" else np.dtype("<f8")
            arr_c = np.ascontiguousarray(chunk_arr, dtype=le_c_dt)
            le_raw = arr_c.view(le_f_dt).reshape(-1).view(np.uint8).data
        else:
            le_raw, _, _ = array_to_le_bytes(chunk_arr)

        err_mv: memoryview | None = None
        err_sh: list[int] | None = None
        sig_mv: memoryview | None = None
        sig_sh: list[int] | None = None
        if bcast_map is not None:
            m_sub = bcast_map[rel_slices]
            # Collapse stride-0 broadcast axes first so edge padding only touches non-broadcast axes!
            if m_sub.ndim > 0:
                collapse = tuple(
                    slice(0, 1) if (sz > 1 and st == 0) else slice(None)
                    for sz, st in zip(m_sub.shape, m_sub.strides, strict=True)
                )
                m_sub = m_sub[collapse]
            if valid_shape != chunk_shape and m_sub.ndim > 0:
                pad_widths = []
                needs_pad = False
                for m_ext, v_ext, c_ext in zip(m_sub.shape, valid_shape, chunk_shape, strict=True):
                    if m_ext == 1 or v_ext == c_ext:
                        pad_widths.append((0, 0))
                    else:
                        pad_widths.append((0, c_ext - v_ext))
                        needs_pad = True
                if needs_pad:
                    m_sub = np.pad(m_sub, pad_widths, mode="edge")
            mv, m_shape = error_map_to_f64_le_bytes(
                m_sub, comp_chunk_shape, map_label, is_complex=is_complex
            )
            if is_sigma_map:
                sig_mv, sig_sh = mv, m_shape
            else:
                err_mv, err_sh = mv, m_shape
        elif per_axis_default is not None:
            err_mv, err_sh = per_axis_default

        dith_mode, dith_key = _dither_for_chunk(chunk_coords)
        with _claim_zarr_threads(eff_codec_threads) as threads:
            encoded, _ = encode_bytes(
                le_raw,
                stored_dtype,
                list(comp_chunk_shape),
                effort=lp_codec.effort,
                tolerance_mode=tol_mode,
                tolerance_param_a=tol_a,
                tolerance_param_b=tol_b,
                tolerance_keepbits=tol_kb,
                nodata_kind=nodata_kind,
                nodata_bits=nodata_bits,
                subchunk_target_elems=target_elems,
                subchunk_shape=sc_list,
                max_subchunk_shape=msc_list,
                dim_order=order_list,
                dither_mode=dith_mode,
                dither_key=dith_key,
                preserve_signed_zero=lp_codec.preserve_signed_zero,
                preserve_zero_in_lossy=lp_codec.preserve_zero_in_lossy,
                exact_special_bits=lp_codec.exact_special_bits,
                num_threads=threads,
                max_error_map_f64_le=err_mv,
                max_error_map_shape=err_sh,
                noise_sigma_map_f64_le=sig_mv,
                noise_sigma_map_shape=sig_sh,
                noise_sigma_step_over_sigma=eff_step_ratio if sig_mv is not None else None,
                nan_sigma_policy=map_policy,
            )
        return encoded

    conc = max_concurrency if max_concurrency is not None else max(
        1, int(zarr_config.get("async.concurrency", 10) or 10)
    )

    async def _run_write() -> int:
        prototype = default_buffer_prototype()
        sem = asyncio.Semaphore(conc)

        if shard_codec is None:
            chunk_specs = list(_iter_intersecting_chunks(box_start, box_shape, chunk_shape))

            async def _write_one_chunk(
                chunk_coords: tuple[int, ...],
                local_shape: list[int],
                box_off: list[int],
            ) -> int:
                async with sem:
                    rel_slices = tuple(
                        slice(bo, bo + ls) for bo, ls in zip(box_off, local_shape, strict=True)
                    )
                    encoded = await asyncio.to_thread(
                        _encode_chunk_sync, chunk_coords, rel_slices, tuple(local_shape)
                    )
                    key = aa.metadata.encode_chunk_key(chunk_coords)
                    sp: StorePath = aa.store_path / key
                    if encoded is None:
                        with contextlib.suppress(FileNotFoundError, KeyError, NotImplementedError):
                            await sp.delete()
                        return 0
                    await sp.set(prototype.buffer.from_bytes(encoded))
                    return len(encoded)

            sizes = await asyncio.gather(
                *(_write_one_chunk(cc, lsh, bo) for cc, _ls, lsh, bo in chunk_specs)
            )
            return int(sum(sizes))

        assert shard_shape is not None
        chunks_per_shard = tuple(s // c for s, c in zip(shard_shape, chunk_shape, strict=True))
        index_shape = (*chunks_per_shard, 2)
        index_spec = ArraySpec(
            shape=index_shape,
            dtype=UInt64(),
            fill_value=_SHARD_EMPTY_SENTINEL,
            config=ArrayConfig(order="C", write_empty_chunks=True),
            prototype=prototype,
        )
        index_pipeline = get_pipeline_class().from_codecs(shard_codec.index_codecs)
        raw_idx_bytes = int(np.prod(index_shape, dtype=np.int64)) * 8
        idx_prefix_bytes = (
            index_pipeline.compute_encoded_size(raw_idx_bytes, index_spec)
            if shard_codec.index_location == "start"
            else 0
        )
        shard_specs = list(_iter_intersecting_chunks(box_start, box_shape, shard_shape))

        def _encode_shard_payload_sync(
            shard_coords: tuple[int, ...],
        ) -> tuple[np.ndarray[Any, Any], bytes] | None:
            shard_origin = tuple(sc * ss for sc, ss in zip(shard_coords, shard_shape, strict=True))
            index_tbl = np.full(index_shape, _SHARD_EMPTY_SENTINEL, dtype=np.uint64)
            parts: list[bytes] = []
            cur_off = idx_prefix_bytes
            any_present = False
            sel_end = tuple(bs + bl for bs, bl in zip(box_start, box_shape, strict=True))

            for inner_local in product(*(range(g) for g in chunks_per_shard)):
                ic_coords = tuple(
                    sc * cps + il
                    for sc, cps, il in zip(shard_coords, chunks_per_shard, inner_local, strict=True)
                )
                ic_origin = tuple(
                    so + il * cs
                    for so, il, cs in zip(shard_origin, inner_local, chunk_shape, strict=True)
                )
                if any(io >= se for io, se in zip(ic_origin, sel_end, strict=True)):
                    if not elide_f:
                        # Out-of-bounds inner chunk inside edge shard when elide_fill_chunks=False:
                        empty_rel = tuple(slice(0, 0) for _ in chunk_shape)
                        enc = _encode_chunk_sync(ic_coords, empty_rel, (0,) * len(chunk_shape))
                        if enc is not None:
                            index_tbl[inner_local] = (cur_off, len(enc))
                            parts.append(enc)
                            cur_off += len(enc)
                            any_present = True
                    continue

                rel_slices = tuple(
                    slice(io - bs, min(io + cs, se) - bs)
                    for io, cs, bs, se in zip(
                        ic_origin, chunk_shape, box_start, sel_end, strict=True
                    )
                )
                v_shape = tuple(
                    min(io + cs, se) - io
                    for io, cs, se in zip(ic_origin, chunk_shape, sel_end, strict=True)
                )
                enc = _encode_chunk_sync(ic_coords, rel_slices, v_shape)
                if enc is not None:
                    index_tbl[inner_local] = (cur_off, len(enc))
                    parts.append(enc)
                    cur_off += len(enc)
                    any_present = True

            if not any_present and elide_f:
                return None
            return index_tbl, b"".join(parts)

        async def _write_one_shard(shard_coords: tuple[int, ...]) -> int:
            async with sem:
                built = await asyncio.to_thread(_encode_shard_payload_sync, shard_coords)
                shard_key = aa.metadata.encode_chunk_key(shard_coords)
                shard_sp: StorePath = aa.store_path / shard_key
                if built is None:
                    with contextlib.suppress(FileNotFoundError, KeyError, NotImplementedError):
                        await shard_sp.delete()
                    return 0
                index_tbl, payload = built
                encoded_idx_iter = await index_pipeline.encode(
                    [(prototype.nd_buffer.from_ndarray_like(index_tbl), index_spec)]
                )
                idx_buf = next(iter(encoded_idx_iter), None)
                assert idx_buf is not None
                idx_bytes = idx_buf.to_bytes()
                shard_bytes = (
                    idx_bytes + payload
                    if shard_codec.index_location == "start"
                    else payload + idx_bytes
                )
                await shard_sp.set(prototype.buffer.from_bytes(shard_bytes))
                return len(shard_bytes)

        sizes = await asyncio.gather(
            *(_write_one_shard(sc) for sc, *_ in shard_specs)
        )
        return int(sum(sizes))

    return zarr_sync(_run_write())


# Register immediately on import in addition to pyproject.toml entry points so interactive
# imports work even without package metadata reload.
register_codec(LPCODEC_V3_NAME, LpcodecCodec)
register_codec(LPCODEC_V3_URI, LpcodecCodec)

__all__ = [
    "LPCODEC_V3_NAME",
    "LPCODEC_V3_URI",
    "LpcodecCodec",
    "LpcodecZarrView",
    "iter_zarr_subchunks",
    "sharded_codec",
    "write_zarr",
    "zarr_view",
]
