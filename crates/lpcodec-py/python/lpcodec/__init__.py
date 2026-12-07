"""Python, `numcodecs`, and Zarr v3 bindings for LPCodec (draft `LPCodecD`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._lpcodec import (
    LPCODEC_V3_NAME,
    LPCODEC_V3_URI,
    MAGIC,
    MAX_PARTIAL_DECODE_REQS,
    ChunkDirectory,
    EncodeStats,
    PartialDecodePlan,
    TruncatedInputError,
    decode_bytes,
    encode_bytes,
    py_decode_one_subchunk,
    py_gather_partial_decode,
    py_parse_chunk_directory,
    py_parse_chunk_directory_prefix,
    py_plan_partial_decode,
)
from ._types import (
    SUPPORTED_DTYPES,
    Tolerance,
    array_to_le_bytes,
    le_bytes_to_array,
    scalar_to_nodata_args,
    validate_dim_order,
    validate_effort,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)


def encode_with_stats(
    array: np.ndarray[Any, Any],
    *,
    effort: str = "default",
    tolerance: Tolerance | dict[str, Any] | None = None,
    nodata: Any = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
) -> tuple[bytes, EncodeStats]:
    """Encode an ND NumPy array into a self-describing `LPCodecD` chunk plus `EncodeStats`."""
    arr = np.asarray(array)
    le_raw, lp_dtype, shape = array_to_le_bytes(arr)
    eff = validate_effort(effort)
    tol = Tolerance.from_dict(tolerance)
    target = validate_subchunk_target_elems(subchunk_target_elems)
    sc = validate_subchunk_shape(subchunk_shape)
    order = validate_dim_order(dim_order)
    nodata_kind, nodata_bits = scalar_to_nodata_args(lp_dtype, nodata)
    tol_mode, tol_a, tol_b, tol_kb = tol.to_rust_args()
    return encode_bytes(
        le_raw,
        lp_dtype,
        list(shape),
        effort=eff,
        tolerance_mode=tol_mode,
        tolerance_param_a=tol_a,
        tolerance_param_b=tol_b,
        tolerance_keepbits=tol_kb,
        nodata_kind=nodata_kind,
        nodata_bits=nodata_bits,
        subchunk_target_elems=target,
        subchunk_shape=list(sc) if sc is not None else None,
        dim_order=list(order) if order is not None else None,
    )


def encode(
    array: np.ndarray[Any, Any],
    *,
    effort: str = "default",
    tolerance: Tolerance | dict[str, Any] | None = None,
    nodata: Any = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
) -> bytes:
    """Encode an ND NumPy array into a self-describing `LPCodecD` chunk."""
    encoded, _stats = encode_with_stats(
        array,
        effort=effort,
        tolerance=tolerance,
        nodata=nodata,
        subchunk_target_elems=subchunk_target_elems,
        subchunk_shape=subchunk_shape,
        dim_order=dim_order,
    )
    return encoded


def decode(
    encoded: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
) -> np.ndarray[Any, Any]:
    """Decode an `LPCodecD` chunk buffer into a NumPy ndarray."""
    if max_elements is None:
        lp_dtype, shape, raw_le = decode_bytes(encoded)
    else:
        lp_dtype, shape, raw_le = decode_bytes(encoded, max_elements)
    return le_bytes_to_array(raw_le, lp_dtype, tuple(shape))


def parse_chunk_directory(
    encoded: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
) -> ChunkDirectory:
    """Parse and validate a full `LPCodecD` chunk header and sub-chunk directory."""
    if max_elements is None:
        return py_parse_chunk_directory(encoded)
    return py_parse_chunk_directory(encoded, max_elements)


def parse_chunk_directory_prefix(
    prefix: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
) -> ChunkDirectory:
    """Parse an `LPCodecD` chunk header and sub-chunk directory from a byte prefix."""
    if max_elements is None:
        return py_parse_chunk_directory_prefix(prefix)
    return py_parse_chunk_directory_prefix(prefix, max_elements)


def plan_partial_decode(
    directory: ChunkDirectory,
    coords: np.ndarray[Any, Any] | Sequence[Sequence[int]],
) -> PartialDecodePlan:
    """Plan minimal intersecting sub-chunk byte ranges for a `(num_reqs, ndim)` coordinate array."""
    ndim = len(directory.shape)
    arr = np.asarray(coords, dtype="<u8")
    if arr.ndim != 2 or arr.shape[1] != ndim:
        raise ValueError(f"coords must have shape (num_reqs, {ndim}), got {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype="<u8")
    return py_plan_partial_decode(directory, int(arr.shape[0]), arr.tobytes())


def gather_partial_decode(
    directory: ChunkDirectory,
    plan: PartialDecodePlan,
    fetched_tiles: Sequence[bytes | bytearray | memoryview],
) -> np.ndarray[Any, Any]:
    """Decode fetched sub-chunks and gather the 1D array of requested elements."""
    raw_le = py_gather_partial_decode(directory, plan, list(fetched_tiles))
    return le_bytes_to_array(raw_le, directory.dtype, (plan.num_reqs,))


def decode_one_subchunk(
    sc_bytes: bytes | bytearray | memoryview,
    clipped_shape: Sequence[int],
    directory: ChunkDirectory,
) -> np.ndarray[Any, Any]:
    """Decode one standalone sub-chunk byte slice into an ND NumPy array."""
    clipped = tuple(int(s) for s in clipped_shape)
    raw_le = py_decode_one_subchunk(sc_bytes, list(clipped), directory)
    return le_bytes_to_array(raw_le, directory.dtype, clipped)


__all__ = [
    "ChunkDirectory",
    "EncodeStats",
    "LPCODEC_V3_NAME",
    "LPCODEC_V3_URI",
    "MAGIC",
    "MAX_PARTIAL_DECODE_REQS",
    "PartialDecodePlan",
    "SUPPORTED_DTYPES",
    "Tolerance",
    "TruncatedInputError",
    "decode",
    "decode_one_subchunk",
    "encode",
    "encode_with_stats",
    "gather_partial_decode",
    "parse_chunk_directory",
    "parse_chunk_directory_prefix",
    "plan_partial_decode",
]

try:
    from .zarr3 import LpcodecCodec as LpcodecCodec

    __all__.append("LpcodecCodec")
except ModuleNotFoundError as _exc:
    if _exc.name != "zarr":
        raise

try:
    from .numcodecs import LPCodec as LPCodec

    __all__.append("LPCodec")
except ModuleNotFoundError as _exc:
    if _exc.name != "numcodecs":
        raise
