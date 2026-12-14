"""`numcodecs` Codec adapter for `LPCodec1`, compatible with Zarr v2 and direct buffers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numcodecs.abc import Codec
from numcodecs.compat import ensure_bytes, ndarray_copy
from numcodecs.registry import register_codec

from ._lpcodec import LPCODEC_V3_NAME, decode_bytes, encode_bytes, py_parse_chunk_directory
from ._types import (
    Dither,
    Tolerance,
    array_to_le_bytes,
    le_bytes_to_array,
    max_subchunk_shape_to_rust,
    normalize_decode_options,
    numpy_dtype_to_lpcodec,
    resolve_exact_special_bits,
    scalar_to_nodata_args,
    validate_bool_flag,
    validate_dim_order,
    validate_effort,
    validate_exact_special_bits,
    validate_max_subchunk_shape,
    validate_num_threads,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)


class LPCodec(Codec):
    """`numcodecs` codec wrapping the Verus-verified `LPCodec1` engine.

    Preserves the ND shape and dtype of any NumPy array passed to `encode(buf)` (including Zarr v2
    chunks). Raw byte-buffer inputs (`bytes`, `bytearray`, `memoryview`) are encoded as 1D `uint8`.
    """

    codec_id = LPCODEC_V3_NAME

    def __init__(
        self,
        *,
        effort: str = "default",
        tolerance: Tolerance | dict[str, Any] | None = None,
        nodata: Any = None,
        subchunk_target_elems: int = 16_384,
        subchunk_shape: Sequence[int] | None = None,
        max_subchunk_shape: Sequence[int | None] | None = None,
        dim_order: Sequence[int] | None = None,
        dither: Dither | dict[str, Any] | int | str | bool | None = "auto",
        preserve_signed_zero: bool = True,
        preserve_zero_in_lossy: bool = True,
        exact_value: Any = None,
        exact_special_bits: int | None = None,
        num_threads: int = 0,
    ) -> None:
        self.effort = validate_effort(effort)
        self._tolerance = Tolerance.from_dict(tolerance)
        self.tolerance = self._tolerance.to_dict()
        self.nodata = nodata
        self.subchunk_target_elems = validate_subchunk_target_elems(subchunk_target_elems)
        sc = validate_subchunk_shape(subchunk_shape)
        self.subchunk_shape = list(sc) if sc is not None else None
        msc = validate_max_subchunk_shape(max_subchunk_shape)
        self.max_subchunk_shape = list(msc) if msc is not None else None
        order = validate_dim_order(dim_order)
        self.dim_order = list(order) if order is not None else None
        self._dither = Dither.coerce(dither)
        self.dither = self._dither.to_dict()
        self.preserve_signed_zero = validate_bool_flag(preserve_signed_zero, "preserve_signed_zero")
        self.preserve_zero_in_lossy = validate_bool_flag(preserve_zero_in_lossy, "preserve_zero_in_lossy")
        if exact_value is not None and exact_special_bits is not None:
            raise ValueError("Specify at most one of 'exact_value' or 'exact_special_bits'")
        self.exact_value = exact_value
        self.exact_special_bits = validate_exact_special_bits(exact_special_bits)
        self.num_threads = validate_num_threads(num_threads)

    def encode(self, buf: Any) -> bytes:
        if isinstance(buf, np.ndarray):
            le_raw, lp_dtype, shape = array_to_le_bytes(buf)
        else:
            raw = ensure_bytes(buf)
            le_raw = raw
            lp_dtype = "uint8"
            shape = (len(raw),)

        per_axis_pair = self._tolerance.per_axis_map_for_shape(shape)
        err_map_bytes, err_map_shape = per_axis_pair if per_axis_pair is not None else (None, None)
        nodata_kind, nodata_bits = scalar_to_nodata_args(lp_dtype, self.nodata)
        tol_mode, tol_a, tol_b, tol_kb = self._tolerance.to_rust_args()
        dith_mode, dith_key = self._dither.to_rust_args()
        spec_bits = resolve_exact_special_bits(lp_dtype, self.exact_value, self.exact_special_bits)
        msc_rust = max_subchunk_shape_to_rust(
            tuple(self.max_subchunk_shape) if self.max_subchunk_shape is not None else None
        )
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
            subchunk_target_elems=self.subchunk_target_elems,
            subchunk_shape=self.subchunk_shape,
            max_subchunk_shape=msc_rust,
            dim_order=self.dim_order,
            dither_mode=dith_mode,
            dither_key=dith_key,
            preserve_signed_zero=self.preserve_signed_zero,
            preserve_zero_in_lossy=self.preserve_zero_in_lossy,
            exact_special_bits=spec_bits,
            num_threads=self.num_threads,
            max_error_map_f64_le=err_map_bytes,
            max_error_map_shape=err_map_shape,
        )
        return encoded

    def decode(
        self,
        buf: Any,
        out: Any = None,
        *,
        out_dtype: Any = None,
        rounding: Any = "nearest_even",
        saturate_overflow: bool = False,
        nodata_to_nan: bool = False,
    ) -> Any:
        raw_encoded = ensure_bytes(buf)
        eff_out_dtype, rnd, rnd_seed, sat, nd_nan, _, _ = normalize_decode_options(
            out_dtype=out_dtype,
            rounding=rounding,
            saturate_overflow=saturate_overflow,
            nodata_to_nan=nodata_to_nan,
        )
        if eff_out_dtype is None and isinstance(out, np.ndarray) and out.dtype != object and out.dtype.kind != "V":
            try:
                cand_dt = numpy_dtype_to_lpcodec(out.dtype)
            except ValueError:
                cand_dt = None
            if cand_dt is not None:
                dir_hdr = py_parse_chunk_directory(raw_encoded)
                # Only infer target dtype when `out` is element-shaped (`size == num_elems`),
                # never when Zarr v2 passes a flat raw-byte `uint8` destination (`size == num_elems * bw`).
                if out.size == dir_hdr.num_elems and cand_dt != dir_hdr.dtype:
                    eff_out_dtype = cand_dt
        lp_dtype, shape, raw_le = decode_bytes(
            raw_encoded,
            num_threads=self.num_threads,
            out_dtype=eff_out_dtype,
            rounding=rnd,
            rounding_seed=rnd_seed,
            saturate_overflow=sat,
            nodata_to_nan=nd_nan,
        )
        arr = le_bytes_to_array(raw_le, lp_dtype, tuple(shape))
        if out is not None:
            return ndarray_copy(arr, out)
        return arr

    def get_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "id": self.codec_id,
            "effort": self.effort,
            "tolerance": self._tolerance.to_dict(),
            "nodata": self.nodata,
            "subchunk_target_elems": self.subchunk_target_elems,
        }
        if self.subchunk_shape is not None:
            cfg["subchunk_shape"] = list(self.subchunk_shape)
        if self.max_subchunk_shape is not None:
            cfg["max_subchunk_shape"] = list(self.max_subchunk_shape)
        if self.dim_order is not None:
            cfg["dim_order"] = list(self.dim_order)
        if not self._dither.is_default():
            cfg["dither"] = self._dither.to_dict()
        if not self.preserve_signed_zero:
            cfg["preserve_signed_zero"] = False
        if not self.preserve_zero_in_lossy:
            cfg["preserve_zero_in_lossy"] = False
        if self.exact_value is not None:
            cfg["exact_value"] = self.exact_value
        if self.exact_special_bits is not None:
            cfg["exact_special_bits"] = self.exact_special_bits
        if self.num_threads != 0:
            cfg["num_threads"] = self.num_threads
        return cfg

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LPCodec:
        cfg = dict(config)
        cfg.pop("id", None)
        return cls(**cfg)


register_codec(LPCodec)

__all__ = ["LPCodec"]
