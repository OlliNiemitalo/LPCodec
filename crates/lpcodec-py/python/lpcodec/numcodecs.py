"""`numcodecs` Codec adapter for `LPCodecD` (draft), compatible with Zarr v2 and direct buffers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numcodecs.abc import Codec
from numcodecs.compat import ensure_bytes, ndarray_copy
from numcodecs.registry import register_codec

from ._lpcodec import LPCODEC_V3_NAME, decode_bytes, encode_bytes
from ._types import (
    Tolerance,
    array_to_le_bytes,
    le_bytes_to_array,
    scalar_to_nodata_args,
    validate_dim_order,
    validate_effort,
    validate_subchunk_shape,
    validate_subchunk_target_elems,
)


class LPCodec(Codec):
    """`numcodecs` codec wrapping the Verus-verified `LPCodecD` (draft) engine.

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
        dim_order: Sequence[int] | None = None,
    ) -> None:
        self.effort = validate_effort(effort)
        self._tolerance = Tolerance.from_dict(tolerance)
        self.tolerance = self._tolerance.to_dict()
        self.nodata = nodata
        self.subchunk_target_elems = validate_subchunk_target_elems(subchunk_target_elems)
        sc = validate_subchunk_shape(subchunk_shape)
        self.subchunk_shape = list(sc) if sc is not None else None
        order = validate_dim_order(dim_order)
        self.dim_order = list(order) if order is not None else None

    def encode(self, buf: Any) -> bytes:
        if isinstance(buf, np.ndarray):
            le_raw, lp_dtype, shape = array_to_le_bytes(buf)
        else:
            raw = ensure_bytes(buf)
            le_raw = raw
            lp_dtype = "uint8"
            shape = (len(raw),)

        nodata_kind, nodata_bits = scalar_to_nodata_args(lp_dtype, self.nodata)
        tol_mode, tol_a, tol_b, tol_kb = self._tolerance.to_rust_args()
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
            dim_order=self.dim_order,
        )
        return encoded

    def decode(self, buf: Any, out: Any = None) -> Any:
        raw_encoded = ensure_bytes(buf)
        lp_dtype, shape, raw_le = decode_bytes(raw_encoded)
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
        if self.dim_order is not None:
            cfg["dim_order"] = list(self.dim_order)
        return cfg

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> LPCodec:
        cfg = dict(config)
        cfg.pop("id", None)
        return cls(**cfg)


register_codec(LPCodec)

__all__ = ["LPCodec"]
