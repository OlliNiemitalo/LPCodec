"""Python, `numcodecs`, and Zarr v3 bindings for `LPCodec1`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__version__ = "0.1.0"

from ._lpcodec import (
    LPCODEC_V3_NAME,
    LPCODEC_V3_URI,
    MAGIC,
    MAX_PARTIAL_DECODE_REQS,
    BoxPartialDecodePlan,
    ChunkDirectory,
    EncodeStats,
    PartialDecodePlan,
    TruncatedInputError,
    decode_bytes,
    encode_bytes,
    py_decode_one_subchunk,
    py_derive_chunk_key,
    py_gather_box_partial_decode,
    py_gather_partial_decode,
    py_parse_chunk_directory,
    py_parse_chunk_directory_prefix,
    py_plan_box_partial_decode,
    py_plan_partial_decode,
    py_reencode_bytes,
)
from ._types import (
    SUPPORTED_DTYPES,
    Dither,
    Tolerance,
    array_to_le_bytes,
    error_map_to_f64_le_bytes,
    le_bytes_to_array,
    resolve_exact_special_bits,
    scalar_to_nodata_args,
    validate_bool_flag,
    validate_dim_order,
    validate_effort,
    validate_num_threads,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)


def derive_chunk_key(dataset_seed: int, chunk_coords: Sequence[int]) -> int:
    """Derive a deterministic 128-bit Zarr chunk dither key from `(dataset_seed, chunk_coords)`."""
    if isinstance(dataset_seed, bool) or not isinstance(dataset_seed, int) or dataset_seed < 0 or dataset_seed >= (1 << 128):
        raise ValueError(f"dataset_seed must be an integer in 0..2^128, got {dataset_seed!r}")
    coords = [int(c) for c in chunk_coords]
    if any(isinstance(c, bool) or c < 0 or c > 0xFFFF_FFFF_FFFF_FFFF for c in chunk_coords):
        raise ValueError(f"chunk_coords entries must be integers in 0..=2^64-1, got {chunk_coords!r}")
    return py_derive_chunk_key(dataset_seed, coords)


def encode_with_stats(
    array: np.ndarray[Any, Any],
    *,
    effort: str = "default",
    tolerance: Tolerance | dict[str, Any] | None = None,
    max_error_map: np.ndarray[Any, Any] | None = None,
    noise_sigma_map: np.ndarray[Any, Any] | None = None,
    step_over_sigma: float = 1.0,
    nodata: Any = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
    dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
    preserve_signed_zero: bool = True,
    preserve_zero_in_lossy: bool = True,
    exact_value: Any = None,
    exact_special_bits: int | None = None,
    num_threads: int = 0,
) -> tuple[bytes, EncodeStats]:
    """Encode an ND NumPy array into a self-describing `LPCodec1` chunk plus `EncodeStats`.

    Heteroscedastic per-subchunk bounded-error options (zero wire-format change; decoded by
    standard `lpcodec.decode` and Zarr v3 decoders):
        - `max_error_map`: real array of shape `array.shape` specifying per-element `max_error[i]`
          (`NaN` allowed at `nodata` / non-finite positions). Each sub-chunk uses
          `min_{valid i in subchunk} max_error[i]`, guaranteeing `|x_hat[i] - x[i]| <= max_error[i]`.
        - `noise_sigma_map` + `step_over_sigma` (default `1.0`): real array of shape `array.shape`
          specifying per-element standard uncertainty `sigma[i]`. Sets quantization step
          `Δ_i = step_over_sigma * sigma[i]`, guaranteeing `|x_hat[i] - x[i]| <= 0.5 * step_over_sigma * sigma[i]`.
    """
    if max_error_map is not None and noise_sigma_map is not None:
        raise ValueError("Specify at most one of 'max_error_map' or 'noise_sigma_map'")
    if (max_error_map is not None or noise_sigma_map is not None) and tolerance is not None:
        raise ValueError(
            "Specify either 'tolerance' or heteroscedastic 'max_error_map'/'noise_sigma_map', not both"
        )
    arr = np.asarray(array)
    if arr.dtype == np.complex64 or arr.dtype == np.dtype("<c8") or arr.dtype == np.dtype(">c8"):
        arr_c = np.ascontiguousarray(arr, dtype="<c8")
        logical_shape = tuple(int(s) for s in arr_c.shape)
        if len(logical_shape) > 14:
            raise ValueError("complex64 arrays support at most 14 logical dimensions")
        arr = arr_c.view("<f4").reshape((*logical_shape, 2))
        if subchunk_shape is not None and len(subchunk_shape) == len(logical_shape):
            subchunk_shape = (*tuple(int(x) for x in subchunk_shape), 2)
        if dim_order is not None and len(dim_order) == len(logical_shape):
            dim_order = (*tuple(int(x) for x in dim_order), len(logical_shape))
        if nodata is not None and isinstance(nodata, (complex, np.complexfloating)):
            nodata = "nan" if ( np.isnan(nodata.real) or np.isnan(nodata.imag) ) else (
                float(nodata.real) if nodata.real == nodata.imag else None
            )
    elif arr.dtype == np.complex128 or arr.dtype == np.dtype("<c16") or arr.dtype == np.dtype(">c16"):
        arr_c = np.ascontiguousarray(arr, dtype="<c16")
        logical_shape = tuple(int(s) for s in arr_c.shape)
        if len(logical_shape) > 14:
            raise ValueError("complex128 arrays support at most 14 logical dimensions")
        arr = arr_c.view("<f8").reshape((*logical_shape, 2))
        if subchunk_shape is not None and len(subchunk_shape) == len(logical_shape):
            subchunk_shape = (*tuple(int(x) for x in subchunk_shape), 2)
        if dim_order is not None and len(dim_order) == len(logical_shape):
            dim_order = (*tuple(int(x) for x in dim_order), len(logical_shape))
        if nodata is not None and isinstance(nodata, (complex, np.complexfloating)):
            nodata = "nan" if ( np.isnan(nodata.real) or np.isnan(nodata.imag) ) else (
                float(nodata.real) if nodata.real == nodata.imag else None
            )
    le_raw, lp_dtype, shape = array_to_le_bytes(arr)
    err_map_bytes = (
        error_map_to_f64_le_bytes(max_error_map, shape, "max_error_map")
        if max_error_map is not None
        else None
    )
    sig_map_bytes = (
        error_map_to_f64_le_bytes(noise_sigma_map, shape, "noise_sigma_map")
        if noise_sigma_map is not None
        else None
    )
    if isinstance(step_over_sigma, bool) or not isinstance(step_over_sigma, (int, float)):
        raise TypeError(f"step_over_sigma must be a real number, got {type(step_over_sigma).__name__}")
    step_ratio = float(step_over_sigma)
    eff = validate_effort(effort)
    tol = Tolerance.from_dict(tolerance)
    dith = Dither.coerce(dither)
    psz = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
    pzl = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
    spec_bits = resolve_exact_special_bits(lp_dtype, exact_value, exact_special_bits)
    target = validate_subchunk_target_elems(subchunk_target_elems)
    sc = validate_subchunk_shape(subchunk_shape)
    order = validate_dim_order(dim_order)
    threads = validate_num_threads(num_threads)
    nodata_kind, nodata_bits = scalar_to_nodata_args(lp_dtype, nodata)
    tol_mode, tol_a, tol_b, tol_kb = tol.to_rust_args()
    dith_mode, dith_key = dith.to_rust_args()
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
        dither_mode=dith_mode,
        dither_key=dith_key,
        preserve_signed_zero=psz,
        preserve_zero_in_lossy=pzl,
        exact_special_bits=spec_bits,
        num_threads=threads,
        max_error_map_f64_le=err_map_bytes,
        noise_sigma_map_f64_le=sig_map_bytes,
        noise_sigma_step_over_sigma=step_ratio if sig_map_bytes is not None else None,
    )


def encode(
    array: np.ndarray[Any, Any],
    *,
    effort: str = "default",
    tolerance: Tolerance | dict[str, Any] | None = None,
    max_error_map: np.ndarray[Any, Any] | None = None,
    noise_sigma_map: np.ndarray[Any, Any] | None = None,
    step_over_sigma: float = 1.0,
    nodata: Any = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
    dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
    preserve_signed_zero: bool = True,
    preserve_zero_in_lossy: bool = True,
    exact_value: Any = None,
    exact_special_bits: int | None = None,
    num_threads: int = 0,
) -> bytes:
    """Encode an ND NumPy array into a self-describing `LPCodec1` chunk."""
    encoded, _stats = encode_with_stats(
        array,
        effort=effort,
        tolerance=tolerance,
        max_error_map=max_error_map,
        noise_sigma_map=noise_sigma_map,
        step_over_sigma=step_over_sigma,
        nodata=nodata,
        subchunk_target_elems=subchunk_target_elems,
        subchunk_shape=subchunk_shape,
        dim_order=dim_order,
        dither=dither,
        preserve_signed_zero=preserve_signed_zero,
        preserve_zero_in_lossy=preserve_zero_in_lossy,
        exact_value=exact_value,
        exact_special_bits=exact_special_bits,
        num_threads=num_threads,
    )
    return encoded


def decode(
    encoded: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
    num_threads: int = 0,
    as_complex: bool = False,
) -> np.ndarray[Any, Any]:
    """Decode an `LPCodec1` chunk buffer into a NumPy ndarray.

    Pass `as_complex=True` when decoding a trailing `(..., 2)` `float32`/`float64` chunk as
    `complex64`/`complex128`.
    """
    threads = validate_num_threads(num_threads)
    eff_max = max_elements * 2 if (as_complex and max_elements is not None) else max_elements
    if eff_max is None:
        lp_dtype, shape, raw_le = decode_bytes(encoded, num_threads=threads)
    else:
        lp_dtype, shape, raw_le = decode_bytes(encoded, eff_max, num_threads=threads)
    out = le_bytes_to_array(raw_le, lp_dtype, tuple(shape))
    if as_complex:
        if len(shape) == 0 or shape[-1] != 2 or lp_dtype not in ("float32", "float64"):
            raise ValueError(
                f"as_complex=True requires a trailing (..., 2) float32/float64 chunk, got {lp_dtype} {tuple(shape)}"
            )
        cplx_dt = np.complex64 if lp_dtype == "float32" else np.complex128
        return np.ascontiguousarray(out).view(cplx_dt).reshape(tuple(shape[:-1]))
    return out


def parse_chunk_directory(
    encoded: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
) -> ChunkDirectory:
    """Parse and validate a full `LPCodec1` chunk header and sub-chunk directory."""
    if max_elements is None:
        return py_parse_chunk_directory(encoded)
    return py_parse_chunk_directory(encoded, max_elements)


def parse_chunk_directory_prefix(
    prefix: bytes | bytearray | memoryview,
    *,
    max_elements: int | None = None,
) -> ChunkDirectory:
    """Parse an `LPCodec1` chunk header and sub-chunk directory from a byte prefix."""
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
    return py_plan_partial_decode(directory, int(arr.shape[0]), arr.reshape(-1).view(np.uint8).data)


def gather_partial_decode(
    directory: ChunkDirectory,
    plan: PartialDecodePlan,
    fetched_tiles: Sequence[bytes | bytearray | memoryview],
    *,
    num_threads: int = 0,
) -> np.ndarray[Any, Any]:
    """Decode fetched sub-chunks and gather the 1D array of requested elements."""
    threads = validate_num_threads(num_threads)
    raw_le = py_gather_partial_decode(
        directory, plan, list(fetched_tiles), num_threads=threads
    )
    return le_bytes_to_array(raw_le, directory.dtype, (plan.num_reqs,))


def plan_box_partial_decode(
    directory: ChunkDirectory,
    box_start: Sequence[int],
    box_shape: Sequence[int],
) -> BoxPartialDecodePlan:
    """Plan minimal intersecting sub-chunk byte ranges for an axis-aligned `[box_start..+box_shape)` slice."""
    start = [int(s) for s in box_start]
    shape = [int(s) for s in box_shape]
    if any(isinstance(s, bool) or s < 0 for s in box_start):
        raise ValueError(f"box_start entries must be non-negative integers, got {box_start!r}")
    if any(isinstance(s, bool) or s < 0 for s in box_shape):
        raise ValueError(f"box_shape entries must be non-negative integers, got {box_shape!r}")
    return py_plan_box_partial_decode(directory, start, shape)


def gather_box_partial_decode(
    directory: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    fetched_tiles: Sequence[bytes | bytearray | memoryview],
    *,
    num_threads: int = 0,
) -> np.ndarray[Any, Any]:
    """Decode fetched sub-chunks and gather the ND array of `[box_start..+box_shape)`."""
    threads = validate_num_threads(num_threads)
    raw_le = py_gather_box_partial_decode(
        directory, plan, list(fetched_tiles), num_threads=threads
    )
    return le_bytes_to_array(raw_le, directory.dtype, tuple(plan.box_shape))


def reencode_with_stats(
    encoded: bytes | bytearray | memoryview,
    *,
    effort: str = "best",
    tolerance: Tolerance | dict[str, Any] | None = None,
    max_elements: int | None = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
    preserve_signed_zero: bool = True,
    preserve_zero_in_lossy: bool = True,
    exact_value: Any = None,
    exact_special_bits: int | None = None,
    num_threads: int = 0,
) -> tuple[bytes, EncodeStats]:
    """Re-encode an `LPCodec1` chunk (e.g. `Fast -> Best` or `LPCodec-Micro` gateway streams)
    while preserving per-subchunk dither keys and avoiding multi-generation error accumulation."""
    eff = validate_effort(effort)
    tol = Tolerance.from_dict(tolerance)
    psz = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
    pzl = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
    target = validate_subchunk_target_elems(subchunk_target_elems)
    sc = validate_subchunk_shape(subchunk_shape)
    order = validate_dim_order(dim_order)
    threads = validate_num_threads(num_threads)
    dir_hdr = parse_chunk_directory(encoded) if max_elements is None else parse_chunk_directory(encoded, max_elements=max_elements)
    spec_bits = resolve_exact_special_bits(dir_hdr.dtype, exact_value, exact_special_bits)
    tol_mode, tol_a, tol_b, tol_kb = tol.to_rust_args()
    kwargs: dict[str, Any] = {
        "effort": eff,
        "tolerance_mode": tol_mode,
        "tolerance_param_a": tol_a,
        "tolerance_param_b": tol_b,
        "tolerance_keepbits": tol_kb,
        "subchunk_target_elems": target,
        "subchunk_shape": sc,
        "dim_order": order,
        "preserve_signed_zero": psz,
        "preserve_zero_in_lossy": pzl,
        "exact_special_bits": spec_bits,
        "num_threads": threads,
    }
    if max_elements is not None:
        kwargs["max_elements"] = int(max_elements)
    return py_reencode_bytes(encoded, **kwargs)


def reencode(
    encoded: bytes | bytearray | memoryview,
    *,
    effort: str = "best",
    tolerance: Tolerance | dict[str, Any] | None = None,
    max_elements: int | None = None,
    subchunk_target_elems: int = 16_384,
    subchunk_shape: Sequence[int] | None = None,
    dim_order: Sequence[int] | None = None,
    preserve_signed_zero: bool = True,
    preserve_zero_in_lossy: bool = True,
    exact_value: Any = None,
    exact_special_bits: int | None = None,
    num_threads: int = 0,
) -> bytes:
    """Re-encode an `LPCodec1` chunk preserving dither keys (`decode(reencoded) == decode(encoded)`)."""
    reencoded, _ = reencode_with_stats(
        encoded,
        effort=effort,
        tolerance=tolerance,
        max_elements=max_elements,
        subchunk_target_elems=subchunk_target_elems,
        subchunk_shape=subchunk_shape,
        dim_order=dim_order,
        preserve_signed_zero=preserve_signed_zero,
        preserve_zero_in_lossy=preserve_zero_in_lossy,
        exact_value=exact_value,
        exact_special_bits=exact_special_bits,
        num_threads=num_threads,
    )
    return reencoded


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
    "__version__",
    "BoxPartialDecodePlan",
    "ChunkDirectory",
    "Dither",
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
    "derive_chunk_key",
    "encode",
    "encode_with_stats",
    "gather_box_partial_decode",
    "gather_partial_decode",
    "parse_chunk_directory",
    "parse_chunk_directory_prefix",
    "plan_box_partial_decode",
    "plan_partial_decode",
    "reencode",
    "reencode_with_stats",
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
