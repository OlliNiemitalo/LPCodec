"""Shared dtype, tolerance, and nodata normalization matching `crates/lpcodec-zarrs`."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._lpcodec import (
    LPCODEC_V3_NAME,
    LPCODEC_V3_URI,
    MAGIC,
    py_effective_max_rel_error,
    py_resolved_keepbits,
    py_validate_dim_order,
)

SUPPORTED_DTYPES: tuple[str, ...] = (
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
)

FLOAT_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32", "float64"})

VALID_EFFORTS: frozenset[str] = frozenset({"fast", "default", "best"})
VALID_NODATA_MODES: frozenset[str] = frozenset({"fill_value", "nan_only", "none"})
VALID_ROUNDING_MODES: frozenset[str] = frozenset({"nearest_even", "truncate", "stochastic"})
VALID_NAN_SIGMA_POLICIES: frozenset[str] = frozenset({"error", "lossless"})
VALID_TOLERANCE_MODES: frozenset[str] = frozenset(
    {
        "lossless",
        "absolute",
        "per_axis_absolute",
        "heteroscedastic_noise_sigma",
        "heteroscedastic_max_error",
        "relative_keepbits",
        "relative_max_error",
        "relative_db",
        "cf_physical_error",
        "scale_offset_error",
        "noise_sigma",
    }
)

_NUMPY_TO_LPCODEC_DTYPE: dict[str, str] = {
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float16": "float16",
    "bfloat16": "bfloat16",
    "float32": "float32",
    "float64": "float64",
}

_LPCODEC_TO_LE_NUMPY_STR: dict[str, str] = {
    "int8": "|i1",
    "uint8": "|u1",
    "int16": "<i2",
    "uint16": "<u2",
    "int32": "<i4",
    "uint32": "<u4",
    "int64": "<i8",
    "uint64": "<u8",
    "float16": "<f2",
    "float32": "<f4",
    "float64": "<f8",
}

_LPCODEC_TO_NATIVE_NUMPY: dict[str, np.dtype[Any]] = {
    "int8": np.dtype(np.int8),
    "uint8": np.dtype(np.uint8),
    "int16": np.dtype(np.int16),
    "uint16": np.dtype(np.uint16),
    "int32": np.dtype(np.int32),
    "uint32": np.dtype(np.uint32),
    "int64": np.dtype(np.int64),
    "uint64": np.dtype(np.uint64),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
}


def _get_bfloat16_dtype() -> np.dtype[Any]:
    try:
        import ml_dtypes  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Decoding or constructing 'bfloat16' NumPy arrays requires the 'ml-dtypes' package "
            "(pip install ml-dtypes)."
        ) from exc
    return np.dtype(ml_dtypes.bfloat16)


def numpy_dtype_to_lpcodec(dtype: np.dtype[Any]) -> str:
    """Convert a NumPy (or ml_dtypes) dtype to its canonical LPCodec dtype string."""
    dt = np.dtype(dtype)
    name = dt.name
    mapped = _NUMPY_TO_LPCODEC_DTYPE.get(name)
    if mapped is None:
        raise ValueError(
            f"Unsupported dtype {dt!r} for LPCodec; supported dtypes are {SUPPORTED_DTYPES}"
        )
    return mapped


def lpcodec_dtype_to_numpy(name: str, *, little_endian: bool = False) -> np.dtype[Any]:
    """Convert a canonical LPCodec dtype string to a NumPy dtype."""
    if name == "bfloat16":
        dt = _get_bfloat16_dtype()
        return dt.newbyteorder("<") if little_endian else dt
    if little_endian:
        s = _LPCODEC_TO_LE_NUMPY_STR.get(name)
        if s is None:
            raise ValueError(f"Unsupported LPCodec dtype: {name!r}")
        return np.dtype(s)
    dt_opt = _LPCODEC_TO_NATIVE_NUMPY.get(name)
    if dt_opt is None:
        raise ValueError(f"Unsupported LPCodec dtype: {name!r}")
    return dt_opt


def array_to_le_bytes(
    arr: np.ndarray[Any, Any],
) -> tuple[memoryview, str, tuple[int, ...]]:
    """Return `(le_contiguous_memoryview, lpcodec_dtype, shape)` for a NumPy array without `tobytes()`."""
    lp_dtype = numpy_dtype_to_lpcodec(arr.dtype)
    le_dt = lpcodec_dtype_to_numpy(lp_dtype, little_endian=True)
    if arr.dtype != le_dt or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=le_dt)
    # Use `reshape(-1).view(np.uint8).data` so 0D scalars and custom dtypes (`bfloat16`)
    # always expose a contiguous `'B'` memoryview without allocating a Python `bytes` copy.
    return arr.reshape(-1).view(np.uint8).data, lp_dtype, tuple(int(s) for s in arr.shape)


def le_bytes_to_array(
    raw_le: bytes | bytearray,
    lp_dtype: str,
    shape: tuple[int, ...],
    *,
    target_dtype: np.dtype[Any] | None = None,
    bfloat16_as_uint16: bool = False,
) -> np.ndarray[Any, Any]:
    """Reinterpret little-endian decoded bytes as a NumPy ndarray in native (or target) dtype."""
    if lp_dtype == "bfloat16" and bfloat16_as_uint16:
        arr_u16 = np.frombuffer(raw_le, dtype=np.dtype("<u2")).reshape(shape)
        out_u16 = target_dtype if target_dtype is not None else np.dtype(np.uint16)
        if arr_u16.dtype != out_u16:
            return arr_u16.astype(out_u16, copy=True)
        if isinstance(raw_le, bytearray):
            return arr_u16
        return arr_u16.copy()
    le_dt = lpcodec_dtype_to_numpy(lp_dtype, little_endian=True)
    arr = np.frombuffer(raw_le, dtype=le_dt).reshape(shape)
    out_dt = target_dtype if target_dtype is not None else lpcodec_dtype_to_numpy(lp_dtype)
    if arr.dtype != out_dt:
        return arr.astype(out_dt, copy=True)
    # `bytearray` from Rust is already exclusively owned and writable — avoid a redundant copy!
    if isinstance(raw_le, bytearray):
        return arr
    # Return a writable copy for immutable `bytes` so callers (and Zarr buffers) can mutate safely.
    return arr.copy()


def is_float_nan_bits(lp_dtype: str, raw_le_u64: int) -> bool:
    """Bit-exact check matching `lpcodec::NodataValue::FloatNaN::is_nodata_raw`."""
    if lp_dtype == "float16":
        return (raw_le_u64 & 0x7C00) == 0x7C00 and (raw_le_u64 & 0x03FF) != 0
    if lp_dtype == "bfloat16":
        return (raw_le_u64 & 0x7F80) == 0x7F80 and (raw_le_u64 & 0x007F) != 0
    if lp_dtype == "float32":
        return (raw_le_u64 & 0x7F80_0000) == 0x7F80_0000 and (raw_le_u64 & 0x007F_FFFF) != 0
    if lp_dtype == "float64":
        return (
            (raw_le_u64 & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
            and (raw_le_u64 & 0x000F_FFFF_FFFF_FFFF) != 0
        )
    return False


def scalar_to_nodata_args(
    lp_dtype: str,
    nodata: Any,
) -> tuple[str, int]:
    """Convert a Python/NumPy scalar (or `None` / `'nan'`) into `(nodata_kind, nodata_bits)`."""
    if nodata is None:
        return ("none", 0)
    if isinstance(nodata, str):
        if nodata.lower() == "nan":
            if lp_dtype not in FLOAT_DTYPES:
                raise ValueError(f"NaN nodata is only valid for float dtypes, got {lp_dtype!r}")
            return ("float_nan", 0)
        raise ValueError(f"Unsupported string nodata value: {nodata!r}")

    le_dt = lpcodec_dtype_to_numpy(lp_dtype, little_endian=True)
    if isinstance(nodata, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(nodata)
        if len(raw_bytes) != le_dt.itemsize:
            raise ValueError(
                f"nodata byte length {len(raw_bytes)} != dtype byte width {le_dt.itemsize}"
            )
    else:
        scalar_arr = np.asarray(nodata, dtype=le_dt)
        if scalar_arr.ndim != 0:
            raise ValueError(f"nodata value must be a scalar, got shape {scalar_arr.shape}")
        raw_bytes = scalar_arr.tobytes()

    raw_le = int.from_bytes(raw_bytes, byteorder="little", signed=False)
    if lp_dtype in FLOAT_DTYPES and is_float_nan_bits(lp_dtype, raw_le):
        return ("float_nan", 0)
    return ("bits", raw_le)


def map_fill_value_to_nodata_args(
    lp_dtype: str,
    fill_value: Any,
    nodata_mode: str,
) -> tuple[str, int]:
    """Match `crates/lpcodec-zarrs::map_fill_value_to_nodata` exactly."""
    if nodata_mode == "none":
        return ("none", 0)
    if nodata_mode == "nan_only":
        return ("float_nan", 0) if lp_dtype in FLOAT_DTYPES else ("none", 0)
    if nodata_mode == "fill_value":
        if fill_value is None:
            return ("none", 0)
        return scalar_to_nodata_args(lp_dtype, fill_value)
    raise ValueError(
        f"Invalid nodata_mode {nodata_mode!r}; expected one of {sorted(VALID_NODATA_MODES)}"
    )


def _check_finite_nonneg(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _check_finite_pos(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _check_finite_nonzero(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f == 0.0:
        raise ValueError(f"{name} must be finite and non-zero, got {val!r}")
    return f


@dataclass(frozen=True)
class Tolerance:
    """Immutable, hashable accuracy / bounded-error tolerance matching `LpcodecToleranceConfig`."""

    mode: str = "lossless"
    max_error: float | None = None
    axis: int | None = None
    max_errors: tuple[float, ...] | None = None
    keepbits: int | None = None
    max_rel_error: float | None = None
    max_error_db: float | None = None
    phys_max_error: float | None = None
    scale_factor: float | None = None
    scale: float | None = None
    noise_sigma: float | None = None
    factor: float | None = None
    ancillary_variable: str | None = None
    nan_sigma_policy: str | None = None
    unknown_fields: tuple[tuple[str, Any], ...] | None = None

    def __post_init__(self) -> None:
        if self.unknown_fields is not None:
            if not isinstance(self.mode, str) or not self.mode:
                raise ValueError("tolerance mode must be a non-empty string")
            return
        if self.mode not in VALID_TOLERANCE_MODES:
            raise ValueError(
                f"Invalid tolerance mode {self.mode!r}; expected one of {sorted(VALID_TOLERANCE_MODES)}"
            )
        if self.ancillary_variable is not None and not isinstance(self.ancillary_variable, str):
            raise TypeError(
                f"ancillary_variable must be a str or None, got {type(self.ancillary_variable).__name__}"
            )
        if self.mode not in ("heteroscedastic_noise_sigma", "heteroscedastic_max_error"):
            if self.ancillary_variable is not None:
                raise ValueError(f"{self.mode} tolerance does not accept 'ancillary_variable'")
            if self.nan_sigma_policy is not None:
                raise ValueError(f"{self.mode} tolerance does not accept 'nan_sigma_policy'")
        else:
            pol = validate_nan_sigma_policy(
                self.nan_sigma_policy if self.nan_sigma_policy is not None else "error"
            )
            object.__setattr__(self, "nan_sigma_policy", pol)
        if self.mode == "lossless":
            for fld in (
                "max_error",
                "axis",
                "max_errors",
                "keepbits",
                "max_rel_error",
                "max_error_db",
                "phys_max_error",
                "scale_factor",
                "scale",
                "noise_sigma",
                "factor",
            ):
                if getattr(self, fld) is not None:
                    raise ValueError(f"lossless tolerance does not accept {fld!r}")
        elif self.mode == "absolute":
            if self.max_error is None:
                raise ValueError("absolute tolerance requires 'max_error'")
            object.__setattr__(self, "max_error", _check_finite_nonneg(self.max_error, "max_error"))
        elif self.mode == "per_axis_absolute":
            if self.axis is None or isinstance(self.axis, bool) or not isinstance(self.axis, int) or self.axis < 0:
                raise ValueError(f"per_axis_absolute requires non-negative integer 'axis', got {self.axis!r}")
            if self.max_errors is None:
                raise ValueError("per_axis_absolute requires 'max_errors'")
            arr_1d = np.asarray(self.max_errors)
            if arr_1d.ndim != 1 or arr_1d.size == 0:
                raise ValueError("per_axis_absolute 'max_errors' must be a non-empty 1D sequence")
            checked = tuple(_check_finite_nonneg(float(v), "max_errors") for v in arr_1d.tolist())
            object.__setattr__(self, "max_errors", checked)
        elif self.mode == "heteroscedastic_noise_sigma":
            if self.factor is None:
                raise ValueError("heteroscedastic_noise_sigma tolerance requires 'step_over_sigma'")
            object.__setattr__(
                self, "factor", _check_finite_nonneg(self.factor, "step_over_sigma")
            )
        elif self.mode == "heteroscedastic_max_error":
            for fld in (
                "max_error",
                "axis",
                "max_errors",
                "keepbits",
                "max_rel_error",
                "max_error_db",
                "phys_max_error",
                "scale_factor",
                "scale",
                "noise_sigma",
                "factor",
            ):
                if getattr(self, fld) is not None:
                    raise ValueError(f"heteroscedastic_max_error tolerance does not accept {fld!r}")
        elif self.mode == "relative_keepbits":
            if self.keepbits is None or isinstance(self.keepbits, bool) or not isinstance(self.keepbits, int):
                raise ValueError("relative_keepbits tolerance requires integer 'keepbits'")
            if self.keepbits < 0 or self.keepbits > 0xFFFF_FFFF:
                raise ValueError(f"keepbits must be in 0..=2^32-1, got {self.keepbits!r}")
        elif self.mode == "relative_max_error":
            if self.max_rel_error is None:
                raise ValueError("relative_max_error tolerance requires 'max_rel_error'")
            object.__setattr__(
                self, "max_rel_error", _check_finite_pos(self.max_rel_error, "max_rel_error")
            )
        elif self.mode == "relative_db":
            if self.max_error_db is None:
                raise ValueError("relative_db tolerance requires 'max_error_db'")
            object.__setattr__(
                self, "max_error_db", _check_finite_pos(self.max_error_db, "max_error_db")
            )
        elif self.mode == "cf_physical_error":
            if self.phys_max_error is None or self.scale_factor is None:
                raise ValueError(
                    "cf_physical_error tolerance requires 'phys_max_error' and 'scale_factor'"
                )
            object.__setattr__(
                self, "phys_max_error", _check_finite_nonneg(self.phys_max_error, "phys_max_error")
            )
            object.__setattr__(
                self, "scale_factor", _check_finite_nonzero(self.scale_factor, "scale_factor")
            )
        elif self.mode == "scale_offset_error":
            if self.phys_max_error is None or self.scale is None:
                raise ValueError(
                    "scale_offset_error tolerance requires 'phys_max_error' and 'scale'"
                )
            object.__setattr__(
                self, "phys_max_error", _check_finite_nonneg(self.phys_max_error, "phys_max_error")
            )
            object.__setattr__(self, "scale", _check_finite_nonzero(self.scale, "scale"))
        elif self.mode == "noise_sigma":
            if self.noise_sigma is None or self.factor is None:
                raise ValueError("noise_sigma tolerance requires 'noise_sigma' and 'factor'")
            object.__setattr__(
                self, "noise_sigma", _check_finite_nonneg(self.noise_sigma, "noise_sigma")
            )
            object.__setattr__(self, "factor", _check_finite_nonneg(self.factor, "factor"))

    @classmethod
    def lossless(cls) -> Tolerance:
        return cls(mode="lossless")

    @classmethod
    def absolute(cls, max_error: float) -> Tolerance:
        return cls(mode="absolute", max_error=max_error)

    @classmethod
    def per_axis_absolute(cls, axis: int, max_errors: Any) -> Tolerance:
        """Per-axis absolute bound `|x_hat[..., c, ...] - x[..., c, ...]| <= max_errors[c]` along `axis`."""
        arr_1d = np.asarray(max_errors)
        if arr_1d.ndim != 1 or arr_1d.size == 0:
            raise ValueError("per_axis_absolute 'max_errors' must be a non-empty 1D sequence")
        vals = tuple(_check_finite_nonneg(float(v), "max_errors") for v in arr_1d.tolist())
        return cls(mode="per_axis_absolute", axis=axis, max_errors=vals)

    @classmethod
    def heteroscedastic_noise_sigma(
        cls,
        step_over_sigma: float = 1.0,
        *,
        ancillary_variable: str | None = None,
        nan_sigma_policy: str = "error",
    ) -> Tolerance:
        """Declarative Zarr v3 metadata for spatially varying per-element uncertainty (`Δ_i = step_over_sigma * σ_i`).

        Records truthful bounded-error metadata (including `step_over_sigma` and `nan_sigma_policy`)
        in `zarr.json` and supplies those settings directly to `lpcodec.write_zarr`. Direct chunk
        writes without `noise_sigma_map` (or conflicting write-time overrides) raise `ValueError`.
        """
        return cls(
            mode="heteroscedastic_noise_sigma",
            factor=step_over_sigma,
            ancillary_variable=ancillary_variable,
            nan_sigma_policy=nan_sigma_policy,
        )

    @classmethod
    def heteroscedastic_max_error(
        cls,
        *,
        ancillary_variable: str | None = None,
        nan_sigma_policy: str = "error",
    ) -> Tolerance:
        """Declarative Zarr v3 metadata for spatially varying per-element `max_error` (`|x_hat_i - x_i| <= max_error_i`)."""
        return cls(
            mode="heteroscedastic_max_error",
            ancillary_variable=ancillary_variable,
            nan_sigma_policy=nan_sigma_policy,
        )

    @classmethod
    def relative_keepbits(cls, keepbits: int) -> Tolerance:
        return cls(mode="relative_keepbits", keepbits=keepbits)

    @classmethod
    def relative_max_error(cls, max_rel_error: float) -> Tolerance:
        return cls(mode="relative_max_error", max_rel_error=max_rel_error)

    @classmethod
    def relative_db(cls, max_error_db: float) -> Tolerance:
        return cls(mode="relative_db", max_error_db=max_error_db)

    @classmethod
    def from_cf_physical_error(cls, phys_max_error: float, scale_factor: float) -> Tolerance:
        """CF Conventions physical-unit bound (`x_phys = q * scale_factor + add_offset`)."""
        return cls(
            mode="cf_physical_error",
            phys_max_error=phys_max_error,
            scale_factor=scale_factor,
        )

    @classmethod
    def from_scale_offset_error(cls, phys_max_error: float, scale: float) -> Tolerance:
        """Zarr `scale_offset` physical-unit bound (`out = (in - offset) * scale`; reciprocal of CF `scale_factor`)."""
        return cls(
            mode="scale_offset_error",
            phys_max_error=phys_max_error,
            scale=scale,
        )

    @property
    def step_over_sigma(self) -> float | None:
        """Quantization step ratio `Δ / σ` for `mode == 'noise_sigma'` (alias for `factor`)."""
        return self.factor

    @classmethod
    def from_noise_sigma(
        cls,
        noise_sigma: float,
        step_over_sigma: float | None = None,
        *,
        factor: float | None = None,
    ) -> Tolerance:
        """Derive an absolute tolerance from additive noise standard deviation `noise_sigma`.

        Sets quantization step `Δ = step_over_sigma * noise_sigma`, giving the deductively
        verified worst-case pointwise bound:

            max_error = floor_f64(0.5 * step_over_sigma * noise_sigma)
            |x_hat - x| <= 0.5 * step_over_sigma * noise_sigma

        Examples:
            - `Tolerance.from_noise_sigma(sigma, 1.0)` -> `Δ = 1.0 * σ`, `|x_hat - x| <= 0.50 * σ`
            - `Tolerance.from_noise_sigma(sigma, 0.5)` -> `Δ = 0.5 * σ`, `|x_hat - x| <= 0.25 * σ`

        (`factor` is accepted as a backward-compatible keyword alias for `step_over_sigma`.)
        """
        if step_over_sigma is not None and factor is not None:
            raise ValueError("Specify at most one of 'step_over_sigma' or 'factor'")
        chosen = step_over_sigma if step_over_sigma is not None else factor
        if chosen is None:
            raise ValueError(
                "Tolerance.from_noise_sigma requires 'step_over_sigma' (e.g. 1.0 for |err| <= 0.5*sigma)"
            )
        return cls(mode="noise_sigma", noise_sigma=noise_sigma, factor=chosen)

    @classmethod
    def from_dict(
        cls,
        data: Tolerance | dict[str, Any] | None,
        *,
        allow_unknown_mode: bool = False,
    ) -> Tolerance:
        if data is None:
            return cls.lossless()
        if isinstance(data, Tolerance):
            return data
        if not isinstance(data, dict):
            raise TypeError(f"tolerance must be a Tolerance or dict, got {type(data).__name__}")
        if "mode" not in data or not isinstance(data["mode"], str):
            raise ValueError("tolerance dictionary must include string 'mode'")
        mode = data["mode"]
        extra_keys = set(data.keys()) - {"mode"}
        if mode == "lossless":
            if extra_keys:
                raise ValueError(f"Unknown fields for lossless tolerance: {sorted(extra_keys)}")
            return cls.lossless()
        if mode == "absolute":
            if extra_keys != {"max_error"}:
                raise ValueError(f"absolute tolerance requires exactly {{'max_error'}}, got {sorted(extra_keys)}")
            return cls.absolute(data["max_error"])
        if mode == "per_axis_absolute":
            if extra_keys != {"axis", "max_errors"}:
                raise ValueError(
                    f"per_axis_absolute tolerance requires exactly {{'axis', 'max_errors'}}, got {sorted(extra_keys)}"
                )
            return cls.per_axis_absolute(data["axis"], data["max_errors"])
        if mode == "heteroscedastic_noise_sigma":
            allowed = extra_keys - {"ancillary_variable", "nan_sigma_policy"}
            if allowed == {"step_over_sigma"}:
                return cls.heteroscedastic_noise_sigma(
                    data["step_over_sigma"],
                    ancillary_variable=data.get("ancillary_variable"),
                    nan_sigma_policy=data.get("nan_sigma_policy", "error"),
                )
            if allowed == {"factor"}:
                return cls.heteroscedastic_noise_sigma(
                    data["factor"],
                    ancillary_variable=data.get("ancillary_variable"),
                    nan_sigma_policy=data.get("nan_sigma_policy", "error"),
                )
            raise ValueError(
                "heteroscedastic_noise_sigma tolerance requires 'step_over_sigma' (or 'factor') "
                "and optional 'ancillary_variable' / 'nan_sigma_policy', "
                f"got {sorted(extra_keys)}"
            )
        if mode == "heteroscedastic_max_error":
            if not extra_keys.issubset({"ancillary_variable", "nan_sigma_policy"}):
                raise ValueError(
                    "heteroscedastic_max_error tolerance accepts at most "
                    f"{{'ancillary_variable', 'nan_sigma_policy'}}, got {sorted(extra_keys)}"
                )
            return cls.heteroscedastic_max_error(
                ancillary_variable=data.get("ancillary_variable"),
                nan_sigma_policy=data.get("nan_sigma_policy", "error"),
            )
        if mode == "relative_keepbits":
            if extra_keys != {"keepbits"}:
                raise ValueError(
                    f"relative_keepbits tolerance requires exactly {{'keepbits'}}, got {sorted(extra_keys)}"
                )
            return cls.relative_keepbits(data["keepbits"])
        if mode == "relative_max_error":
            if extra_keys != {"max_rel_error"}:
                raise ValueError(
                    f"relative_max_error tolerance requires exactly {{'max_rel_error'}}, got {sorted(extra_keys)}"
                )
            return cls.relative_max_error(data["max_rel_error"])
        if mode == "relative_db":
            if extra_keys != {"max_error_db"}:
                raise ValueError(
                    f"relative_db tolerance requires exactly {{'max_error_db'}}, got {sorted(extra_keys)}"
                )
            return cls.relative_db(data["max_error_db"])
        if mode == "cf_physical_error":
            if extra_keys != {"phys_max_error", "scale_factor"}:
                raise ValueError(
                    f"cf_physical_error tolerance requires exactly {{'phys_max_error', 'scale_factor'}}, got {sorted(extra_keys)}"
                )
            return cls.from_cf_physical_error(data["phys_max_error"], data["scale_factor"])
        if mode == "scale_offset_error":
            if extra_keys != {"phys_max_error", "scale"}:
                raise ValueError(
                    f"scale_offset_error tolerance requires exactly {{'phys_max_error', 'scale'}}, got {sorted(extra_keys)}"
                )
            return cls.from_scale_offset_error(data["phys_max_error"], data["scale"])
        if mode == "noise_sigma":
            if extra_keys == {"noise_sigma", "factor"}:
                return cls.from_noise_sigma(data["noise_sigma"], data["factor"])
            if extra_keys == {"noise_sigma", "step_over_sigma"}:
                return cls.from_noise_sigma(data["noise_sigma"], data["step_over_sigma"])
            raise ValueError(
                "noise_sigma tolerance requires {'noise_sigma', 'factor'} "
                f"(or 'step_over_sigma'), got {sorted(extra_keys)}"
            )
        if allow_unknown_mode:
            extra_items = tuple((k, data[k]) for k in sorted(extra_keys))
            return cls(mode=mode, unknown_fields=extra_items)
        raise ValueError(
            f"Invalid tolerance mode {mode!r}; expected one of {sorted(VALID_TOLERANCE_MODES)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON matching `crates/lpcodec-zarrs::LpcodecToleranceConfig`."""
        if self.unknown_fields is not None:
            out: dict[str, Any] = {"mode": self.mode}
            for k, v in self.unknown_fields:
                out[k] = v
            return out
        if self.mode == "lossless":
            return {"mode": "lossless"}
        if self.mode == "absolute":
            return {"mode": "absolute", "max_error": self.max_error}
        if self.mode == "per_axis_absolute":
            assert self.max_errors is not None
            return {
                "mode": "per_axis_absolute",
                "axis": self.axis,
                "max_errors": list(self.max_errors),
            }
        if self.mode == "heteroscedastic_noise_sigma":
            res: dict[str, Any] = {
                "mode": "heteroscedastic_noise_sigma",
                "step_over_sigma": self.factor,
                "nan_sigma_policy": self.nan_sigma_policy or "error",
            }
            if self.ancillary_variable is not None:
                res["ancillary_variable"] = self.ancillary_variable
            return res
        if self.mode == "heteroscedastic_max_error":
            res_m: dict[str, Any] = {
                "mode": "heteroscedastic_max_error",
                "nan_sigma_policy": self.nan_sigma_policy or "error",
            }
            if self.ancillary_variable is not None:
                res_m["ancillary_variable"] = self.ancillary_variable
            return res_m
        if self.mode == "relative_keepbits":
            return {"mode": "relative_keepbits", "keepbits": self.keepbits}
        if self.mode == "relative_max_error":
            return {"mode": "relative_max_error", "max_rel_error": self.max_rel_error}
        if self.mode == "relative_db":
            return {"mode": "relative_db", "max_error_db": self.max_error_db}
        if self.mode == "cf_physical_error":
            return {
                "mode": "cf_physical_error",
                "phys_max_error": self.phys_max_error,
                "scale_factor": self.scale_factor,
            }
        if self.mode == "scale_offset_error":
            return {
                "mode": "scale_offset_error",
                "phys_max_error": self.phys_max_error,
                "scale": self.scale,
            }
        if self.mode == "noise_sigma":
            return {
                "mode": "noise_sigma",
                "noise_sigma": self.noise_sigma,
                "factor": self.factor,
            }
        raise ValueError(f"Unknown tolerance mode: {self.mode!r}")

    def to_rust_args(
        self, *, allow_hetero_placeholder: bool = False
    ) -> tuple[str, float | None, float | None, int | None]:
        """Convert to `(mode, param_a, param_b, keepbits)` for `_lpcodec.encode_bytes`."""
        if self.unknown_fields is not None:
            raise ValueError(
                f"Unrecognized future LPCodec tolerance mode {self.mode!r} cannot be used for encoding"
            )
        if self.mode == "lossless":
            return ("lossless", None, None, None)
        if self.mode in ("heteroscedastic_noise_sigma", "heteroscedastic_max_error"):
            if allow_hetero_placeholder:
                return ("lossless", None, None, None)
            raise ValueError(
                f"{self.mode} tolerance requires supplying noise_sigma_map or max_error_map via lpcodec.write_zarr(...) or lpcodec.encode(...)"
            )
        if self.mode == "per_axis_absolute":
            # Handled via `encode_array_heteroscedastic` using `per_axis_map_for_shape`; pass lossless placeholder for `cfg.tolerance`.
            return ("lossless", None, None, None)
        if self.mode == "absolute":
            return ("absolute", self.max_error, None, None)
        if self.mode == "relative_keepbits":
            return ("relative_keepbits", None, None, self.keepbits)
        if self.mode == "relative_max_error":
            return ("relative_max_error", self.max_rel_error, None, None)
        if self.mode == "relative_db":
            return ("relative_db", self.max_error_db, None, None)
        if self.mode == "cf_physical_error":
            return ("cf_physical_error", self.phys_max_error, self.scale_factor, None)
        if self.mode == "scale_offset_error":
            return ("scale_offset_error", self.phys_max_error, self.scale, None)
        if self.mode == "noise_sigma":
            return ("noise_sigma", self.noise_sigma, self.factor, None)
        raise ValueError(f"Unknown tolerance mode: {self.mode!r}")

    def resolved_keepbits(self, dtype: Any) -> int | None:
        """Return the resolved mantissa `keepbits` (`0..=m`) for `dtype` when this tolerance is `Relative*`, else `None`.

        For example, `Tolerance.relative_max_error(0.01).resolved_keepbits("float32") == 6`.
        """
        lp_dt, _ = coerce_out_dtype(dtype)
        if lp_dt is None:
            raise ValueError(f"Expected a scalar LPCodec dtype, got {dtype!r}")
        if self.mode in ("per_axis_absolute", "heteroscedastic_noise_sigma", "heteroscedastic_max_error"):
            return None
        mode, pa, pb, kb = self.to_rust_args()
        res = py_resolved_keepbits(lp_dt, mode, pa, pb, kb)
        return int(res) if res is not None else None

    def effective_max_rel_error(self, dtype: Any) -> float | None:
        """Return a conservative `float64` ceiling on `1 / (2^(p + 1) + 1)` (`0.0` at full precision `p == m`) for `Relative*` tolerances on `dtype`, else `None`.

        For example, `Tolerance.relative_max_error(0.01).effective_max_rel_error("float32") ≈ 1 / 129 ≈ 0.007751938`.
        """
        lp_dt, _ = coerce_out_dtype(dtype)
        if lp_dt is None:
            raise ValueError(f"Expected a scalar LPCodec dtype, got {dtype!r}")
        if self.mode in ("per_axis_absolute", "heteroscedastic_noise_sigma", "heteroscedastic_max_error"):
            return None
        mode, pa, pb, kb = self.to_rust_args()
        return py_effective_max_rel_error(lp_dt, mode, pa, pb, kb)

    def per_axis_map_for_shape(
        self,
        logical_shape: tuple[int, ...],
        *,
        is_complex: bool = False,
    ) -> tuple[memoryview, list[int]] | None:
        """Return `(f64_le_memoryview, broadcast_map_shape)` when `mode == 'per_axis_absolute'`."""
        if self.mode != "per_axis_absolute":
            return None
        assert self.axis is not None and self.max_errors is not None
        ndim = len(logical_shape)
        if self.axis >= ndim:
            raise ValueError(
                f"per_axis_absolute axis {self.axis} out of bounds for dimensionality {ndim}"
            )
        if logical_shape[self.axis] != len(self.max_errors):
            raise ValueError(
                f"per_axis_absolute max_errors length {len(self.max_errors)} != extent "
                f"{logical_shape[self.axis]} along axis {self.axis}"
            )
        arr = np.asarray(self.max_errors, dtype=np.dtype("<f8"))
        raw_ndim = ndim + (1 if is_complex else 0)
        map_shape = [len(self.max_errors)] + [1] * (raw_ndim - self.axis - 1)
        return arr.reshape(-1).view(np.uint8).data, map_shape


def validate_effort(effort: str) -> str:
    if effort not in VALID_EFFORTS:
        raise ValueError(
            f"Invalid effort {effort!r}; expected one of {sorted(VALID_EFFORTS)}"
        )
    return effort


def validate_nodata_mode(nodata_mode: str) -> str:
    if nodata_mode == "nan":
        return "nan_only"
    if nodata_mode not in VALID_NODATA_MODES:
        raise ValueError(
            f"Invalid nodata_mode {nodata_mode!r}; expected one of {sorted(VALID_NODATA_MODES)} (or alias 'nan')"
        )
    return nodata_mode


def validate_subchunk_target_elems(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"subchunk_target_elems must be an integer >= 1, got {value!r}")
    return value


def validate_subchunk_shape(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    out = tuple(int(x) for x in value)
    if any(isinstance(x, bool) or x < 1 for x in value):
        raise ValueError(f"subchunk_shape entries must be integers >= 1, got {value!r}")
    return out


def validate_max_subchunk_shape(value: Any) -> tuple[int | None, ...] | None:
    """Validate an optional per-axis upper bound sequence (`None` or `0` leaves that axis uncapped)."""
    if value is None:
        return None
    out: list[int | None] = []
    for x in value:
        if x is None:
            out.append(None)
        elif isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise ValueError(
                f"max_subchunk_shape entries must be positive integers or None, got {value!r}"
            )
        else:
            iv = int(x)
            if iv < 0:
                raise ValueError(
                    f"max_subchunk_shape entries must be >= 1 or None (or 0 for uncapped), got {value!r}"
                )
            out.append(None if iv == 0 else iv)
    return tuple(out)


def max_subchunk_shape_to_rust(
    value: tuple[int | None, ...] | None,
    *,
    is_complex: bool = False,
    logical_ndim: int | None = None,
) -> list[int] | None:
    if value is None:
        return None
    raw = [0 if x is None else int(x) for x in value]
    if is_complex and logical_ndim is not None and len(raw) == logical_ndim:
        raw.append(2)
    return raw


def validate_nan_sigma_policy(policy: str) -> str:
    if not isinstance(policy, str) or policy not in VALID_NAN_SIGMA_POLICIES:
        raise ValueError(
            f"Invalid nan_sigma_policy {policy!r}; expected one of {sorted(VALID_NAN_SIGMA_POLICIES)}"
        )
    return policy


def validate_num_threads(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"num_threads must be a non-negative integer, got {value!r}")
    return value


def u128_to_key4(seed: int) -> tuple[int, int, int, int]:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (1 << 128):
        raise ValueError(f"dither seed must be an integer in 0..2^128, got {seed!r}")
    return (
        seed & 0xFFFF_FFFF,
        (seed >> 32) & 0xFFFF_FFFF,
        (seed >> 64) & 0xFFFF_FFFF,
        (seed >> 96) & 0xFFFF_FFFF,
    )


def _validate_key4(key: Any) -> tuple[int, int, int, int]:
    if not isinstance(key, (list, tuple)) or len(key) != 4:
        raise ValueError(f"dither key must be a 4-element u32 sequence, got {key!r}")
    out: list[int] = []
    for x in key:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0 or x > 0xFFFF_FFFF:
            raise ValueError(f"dither key words must be integers in 0..=2^32-1, got {x!r}")
        out.append(int(x))
    return (out[0], out[1], out[2], out[3])


@dataclass(frozen=True)
class Dither:
    """Immutable `Threefry-4x32-12` subtractive dithering configuration matching `LpcodecDitherConfig`.

    Notes on tolerance modes:
        - `Dither.auto()` (`dither="auto"`, the default) enables subtractive RPDF dithering on
          uniform/step tolerances (`Tolerance.absolute`, `from_noise_sigma`, `from_cf_physical_error`,
          `from_scale_offset_error`), while keeping `Relative*` tolerances (`relative_keepbits`,
          `relative_max_error`, `relative_db`) undithered so trailing mantissa zeros compress cleanly.
        - Pass `Dither.auto_with_relative()` (`dither="auto_with_relative"`),
          `Dither.seeded_with_relative(seed)`, or `Dither.dataset_seeded_with_relative(seed)` to also
          dither `Relative*` tolerances (recommended for positive-scale fields such as uncertainty maps
          when whitening spatial error correlation).
        - Use `Dither.dataset_seeded(seed)` (or `dataset_seeded_with_relative(seed)`) in `LpcodecCodec`
          Zarr v3 metadata to record coordinate-deterministic `derive_chunk_key(seed, chunk_coords)`
          seeding in `zarr.json` and automatically supply `dataset_seed` to `lpcodec.write_zarr`.
    """

    mode: str = "auto"
    key: tuple[int, int, int, int] | None = None
    seed: tuple[int, int, int, int] | None = None
    unknown_fields: tuple[tuple[str, Any], ...] | None = None

    def __post_init__(self) -> None:
        if self.unknown_fields is not None:
            if not isinstance(self.mode, str) or not self.mode:
                raise ValueError("dither mode must be a non-empty string")
            return
        valid = {
            "none",
            "auto",
            "auto_with_relative",
            "seeded",
            "seeded_with_relative",
            "dataset_seeded",
            "dataset_seeded_with_relative",
        }
        if self.mode not in valid:
            raise ValueError(f"Invalid dither mode {self.mode!r}; expected one of {sorted(valid)}")
        if self.mode in ("seeded", "seeded_with_relative"):
            if self.key is None or self.seed is not None:
                raise ValueError(f"{self.mode} dither requires a 4-word u32 'key'")
            object.__setattr__(self, "key", _validate_key4(self.key))
        elif self.mode in ("dataset_seeded", "dataset_seeded_with_relative"):
            if self.seed is None or self.key is not None:
                raise ValueError(f"{self.mode} dither requires a 4-word u32 'seed'")
            object.__setattr__(self, "seed", _validate_key4(self.seed))
        elif self.key is not None or self.seed is not None:
            raise ValueError(f"{self.mode} dither does not accept 'key' or 'seed'")

    @classmethod
    def none(cls) -> Dither:
        return cls(mode="none")

    @classmethod
    def auto(cls) -> Dither:
        return cls(mode="auto")

    @classmethod
    def auto_with_relative(cls) -> Dither:
        return cls(mode="auto_with_relative")

    @classmethod
    def seeded(cls, seed_or_key: int | list[int] | tuple[int, ...]) -> Dither:
        if isinstance(seed_or_key, (list, tuple)):
            return cls(mode="seeded", key=_validate_key4(seed_or_key))
        return cls(mode="seeded", key=u128_to_key4(seed_or_key))

    @classmethod
    def seeded_with_relative(cls, seed_or_key: int | list[int] | tuple[int, ...]) -> Dither:
        if isinstance(seed_or_key, (list, tuple)):
            return cls(mode="seeded_with_relative", key=_validate_key4(seed_or_key))
        return cls(mode="seeded_with_relative", key=u128_to_key4(seed_or_key))

    @classmethod
    def dataset_seeded(cls, seed_or_key: int | list[int] | tuple[int, ...]) -> Dither:
        """Coordinate-deterministic Zarr v3 dataset seed (`derive_chunk_key(seed, chunk_coords)`)."""
        if isinstance(seed_or_key, (list, tuple)):
            return cls(mode="dataset_seeded", seed=_validate_key4(seed_or_key))
        return cls(mode="dataset_seeded", seed=u128_to_key4(seed_or_key))

    @classmethod
    def dataset_seeded_with_relative(cls, seed_or_key: int | list[int] | tuple[int, ...]) -> Dither:
        """Coordinate-deterministic Zarr v3 dataset seed on both `Absolute` and `Relative*` tolerances."""
        if isinstance(seed_or_key, (list, tuple)):
            return cls(mode="dataset_seeded_with_relative", seed=_validate_key4(seed_or_key))
        return cls(mode="dataset_seeded_with_relative", seed=u128_to_key4(seed_or_key))

    @property
    def dataset_seed_u128(self) -> int | None:
        """Return the packed 128-bit integer seed when `mode` is `dataset_seeded*`, else `None`."""
        if self.seed is None:
            return None
        s0, s1, s2, s3 = self.seed
        return int(s0) | (int(s1) << 32) | (int(s2) << 64) | (int(s3) << 96)

    @classmethod
    def coerce(cls, value: Any, *, allow_unknown_mode: bool = False) -> Dither:
        if value is None or value == "auto" or value is True:
            return cls.auto()
        if value is False or value == "none":
            return cls.none()
        if isinstance(value, Dither):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return cls.seeded(value)
        if isinstance(value, str):
            return cls(mode=value)
        if isinstance(value, dict):
            if "mode" not in value or not isinstance(value["mode"], str):
                raise ValueError("dither dict must include string 'mode'")
            m = value["mode"]
            extra = set(value.keys()) - {"mode"}
            if m in ("none", "auto", "auto_with_relative"):
                if extra:
                    raise ValueError(f"Unexpected keys for dither {m!r}: {sorted(extra)}")
                return cls(mode=m)
            if m in ("seeded", "seeded_with_relative"):
                if extra != {"key"}:
                    raise ValueError(f"dither {m!r} requires exactly {{'key'}}, got {sorted(extra)}")
                return cls(mode=m, key=_validate_key4(value["key"]))
            if m in ("dataset_seeded", "dataset_seeded_with_relative"):
                if extra != {"seed"}:
                    raise ValueError(f"dither {m!r} requires exactly {{'seed'}}, got {sorted(extra)}")
                return cls(mode=m, seed=_validate_key4(value["seed"]))
            if allow_unknown_mode:
                extra_items = tuple((k, value[k]) for k in sorted(extra))
                return cls(mode=m, unknown_fields=extra_items)
            raise ValueError(f"Invalid dither mode {m!r}")
        raise TypeError(f"Invalid dither specification: {value!r}")

    def is_default(self) -> bool:
        return self.mode == "auto" and self.unknown_fields is None

    def to_dict(self) -> dict[str, Any]:
        if self.unknown_fields is not None:
            out: dict[str, Any] = {"mode": self.mode}
            for k, v in self.unknown_fields:
                out[k] = v
            return out
        if self.key is not None:
            return {"mode": self.mode, "key": list(self.key)}
        if self.seed is not None:
            return {"mode": self.mode, "seed": list(self.seed)}
        return {"mode": self.mode}

    def to_rust_args(self) -> tuple[str, list[int] | None]:
        if self.unknown_fields is not None:
            raise ValueError(
                f"Unrecognized future LPCodec dither mode {self.mode!r} cannot be used for encoding"
            )
        if self.mode in ("dataset_seeded", "dataset_seeded_with_relative"):
            raise ValueError(
                f"{self.mode} dither requires chunk coordinates via lpcodec.write_zarr(...)"
            )
        return (self.mode, list(self.key) if self.key is not None else None)


def validate_bool_flag(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def validate_exact_special_bits(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"exact_special_bits must be an integer in 0..=2^64-1, got {value!r}")
    return int(value)


def resolve_exact_special_bits(
    lp_dtype: str,
    exact_value: Any,
    exact_special_bits: int | None,
) -> int | None:
    if exact_value is not None and exact_special_bits is not None:
        raise ValueError("Specify at most one of 'exact_value' or 'exact_special_bits'")
    if exact_special_bits is not None:
        return validate_exact_special_bits(exact_special_bits)
    if exact_value is None:
        return None
    kind, bits = scalar_to_nodata_args(lp_dtype, exact_value)
    if kind == "float_nan":
        raise ValueError("exact_value cannot be generic NaN; pass nodata='nan' or exact_special_bits")
    return bits


def validate_dim_order(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in value):
        raise ValueError(f"dim_order entries must be non-negative integers, got {value!r}")
    out = tuple(int(x) for x in value)
    py_validate_dim_order(list(out))
    return out


@dataclass(frozen=True)
class Rounding:
    """Immutable reader-side `out_dtype` rounding configuration (`nearest_even`, `truncate`, `stochastic`)."""

    mode: str = "nearest_even"
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VALID_ROUNDING_MODES:
            raise ValueError(
                f"Invalid rounding mode {self.mode!r}; expected one of {sorted(VALID_ROUNDING_MODES)}"
            )
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError(f"rounding seed must be an int or None, got {type(self.seed).__name__}")
            if self.seed < 0 or self.seed >= (1 << 128):
                raise ValueError(f"rounding seed must be in 0..2^128, got {self.seed!r}")
            if self.mode != "stochastic":
                raise ValueError("rounding seed is only valid when mode='stochastic'")
            object.__setattr__(self, "seed", int(self.seed))

    @classmethod
    def nearest_even(cls) -> Rounding:
        return cls(mode="nearest_even")

    @classmethod
    def truncate(cls) -> Rounding:
        return cls(mode="truncate")

    @classmethod
    def stochastic(cls, seed: int | None = None) -> Rounding:
        return cls(mode="stochastic", seed=seed)

    @classmethod
    def coerce(cls, value: Any) -> Rounding:
        if value is None:
            return cls.nearest_even()
        if isinstance(value, Rounding):
            return value
        if isinstance(value, str):
            return cls(mode=value)
        if isinstance(value, dict):
            if "mode" not in value:
                raise ValueError("rounding dict must include 'mode'")
            extra = set(value.keys()) - {"mode", "seed"}
            if extra:
                raise ValueError(f"Unexpected keys for rounding dict: {sorted(extra)}")
            return cls(mode=value["mode"], seed=value.get("seed"))
        raise TypeError(f"Invalid rounding specification: {value!r}")

    def to_dict(self) -> dict[str, Any]:
        if self.seed is not None:
            return {"mode": self.mode, "seed": self.seed}
        return {"mode": self.mode}


def _is_broadcast_compatible(map_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
    if len(map_shape) > len(target_shape):
        return False
    pad = len(target_shape) - len(map_shape)
    for d, ts in enumerate(target_shape):
        ms = 1 if d < pad else map_shape[d - pad]
        if ms != ts and ms != 1:
            return False
    return True


def error_map_to_f64_le_bytes(
    map_array: Any,
    target_shape: tuple[int, ...],
    name: str,
    *,
    is_complex: bool = False,
) -> tuple[memoryview, list[int]]:
    """Validate a NumPy-broadcastable real error/sigma array against `target_shape` without `8 * N` expansion.

    Automatically collapses any stride-0 axes (e.g. from `np.broadcast_to`) back to extent `1`
    before converting the compact buffer to `<f8`.
    """
    arr = np.asarray(map_array)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be a real numeric array, got dtype {arr.dtype!r}")

    # Collapse any stride-0 broadcasted axes (`size > 1 and stride == 0`) to extent 1 before copying!
    if arr.ndim > 0 and any(sz > 1 and st == 0 for sz, st in zip(arr.shape, arr.strides, strict=True)):
        collapse_idx = tuple(
            slice(0, 1) if (sz > 1 and st == 0) else slice(None)
            for sz, st in zip(arr.shape, arr.strides, strict=True)
        )
        arr = arr[collapse_idx]

    map_shape = tuple(int(s) for s in arr.shape)
    if is_complex:
        logical_shape = target_shape[:-1]
        if _is_broadcast_compatible(map_shape, logical_shape):
            map_shape = (*map_shape, 1)
        elif not _is_broadcast_compatible(map_shape, target_shape):
            raise ValueError(
                f"{name} shape {tuple(int(s) for s in arr.shape)} is not broadcast-compatible with shape {logical_shape}"
            )
    elif not _is_broadcast_compatible(map_shape, target_shape):
        raise ValueError(
            f"{name} shape {map_shape} is not broadcast-compatible with input array shape {target_shape}"
        )

    le_f64 = np.dtype("<f8")
    if arr.dtype != le_f64 or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=le_f64)
    return arr.reshape(-1).view(np.uint8).data, list(map_shape)


_DTYPE_ALIASES: dict[str, str] = {
    "int8": "int8",
    "i8": "int8",
    "i1": "int8",
    "uint8": "uint8",
    "u8": "uint8",
    "u1": "uint8",
    "int16": "int16",
    "i16": "int16",
    "i2": "int16",
    "uint16": "uint16",
    "u16": "uint16",
    "u2": "uint16",
    "int32": "int32",
    "i32": "int32",
    "i4": "int32",
    "uint32": "uint32",
    "u32": "uint32",
    "u4": "uint32",
    "int64": "int64",
    "i64": "int64",
    "i8_le": "int64",
    "uint64": "uint64",
    "u64": "uint64",
    "float16": "float16",
    "f16": "float16",
    "f2": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "f32": "float32",
    "f4": "float32",
    "float64": "float64",
    "f64": "float64",
    "f8": "float64",
}


def coerce_out_dtype(
    out_dtype: Any,
    *,
    allow_complex: bool = False,
) -> tuple[str | None, bool]:
    """Normalize an `out_dtype` argument into `(lpcodec_dtype_or_none, implied_as_complex)`."""
    if out_dtype is None:
        return None, False
    if isinstance(out_dtype, str):
        key = out_dtype.strip().lower()
        if key in ("bfloat16", "bf16"):
            return "bfloat16", False
        if allow_complex and key in ("complex64", "c64", "<c8", ">c8", "c8"):
            return "float32", True
        if allow_complex and key in ("complex128", "c128", "<c16", ">c16", "c16"):
            return "float64", True
        if key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key], False
    dt = np.dtype(out_dtype)
    if allow_complex and dt.name == "complex64":
        return "float32", True
    if allow_complex and dt.name == "complex128":
        return "float64", True
    return numpy_dtype_to_lpcodec(dt), False


def normalize_decode_options(
    *,
    out_dtype: Any = None,
    rounding: Rounding | str | dict[str, Any] | None = "nearest_even",
    saturate_overflow: bool = False,
    nodata_to_nan: bool = False,
    bfloat16_as_uint16: bool = False,
    out: np.ndarray[Any, Any] | None = None,
    allow_complex: bool = False,
    ensure_stochastic_seed: bool = False,
) -> tuple[str | None, str, int | None, bool, bool, bool, bool]:
    """Validate and normalize reader-side decode/casting options.

    Returns `(lp_out_dtype, rounding_mode, rounding_seed, saturate_overflow, nodata_to_nan, bfloat16_as_uint16, implied_complex)`.
    """
    rnd_obj = Rounding.coerce(rounding)
    sat = validate_bool_flag(saturate_overflow, "saturate_overflow")
    nd_nan = validate_bool_flag(nodata_to_nan, "nodata_to_nan")
    bf16_u16 = validate_bool_flag(bfloat16_as_uint16, "bfloat16_as_uint16")

    seed_val: int | None = rnd_obj.seed
    if seed_val is None and ensure_stochastic_seed and rnd_obj.mode == "stochastic":
        seed_val = int.from_bytes(os.urandom(16), "little")

    if out is not None and not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy.ndarray or None, got {type(out).__name__}")

    lp_dt, implied_complex = coerce_out_dtype(out_dtype, allow_complex=allow_complex)
    if out is not None and lp_dt is None:
        if bf16_u16 and out.dtype == np.dtype(np.uint16):
            lp_dt = "bfloat16"
        else:
            lp_dt, implied_complex = coerce_out_dtype(out.dtype, allow_complex=allow_complex)

    return lp_dt, rnd_obj.mode, seed_val, sat, nd_nan, bf16_u16, implied_complex


def copy_into_out_array(
    decoded: np.ndarray[Any, Any],
    out: np.ndarray[Any, Any] | None,
) -> np.ndarray[Any, Any]:
    """Validate shape & dtype of `out` when provided, copy `decoded` into `out`, and return `out`."""
    if out is None:
        return decoded
    if out.shape != decoded.shape:
        raise ValueError(
            f"out array shape {out.shape} does not match decoded shape {decoded.shape}"
        )
    if out.dtype != decoded.dtype:
        # Allow endianness-only difference of the exact same scalar type (e.g. `>f4` vs `<f4`).
        if out.dtype.newbyteorder("=") != decoded.dtype.newbyteorder("="):
            raise ValueError(
                f"out array dtype {out.dtype!r} does not match decoded dtype {decoded.dtype!r}"
            )
    np.copyto(out, decoded, casting="equiv")
    return out


@dataclass(frozen=True, slots=True)
class DecodedSubchunk:
    """One decoded ND sub-chunk yielded by `iter_subchunks` or `iter_zarr_subchunks`.

    Attributes:
        tile_id: Linear sub-chunk index (`0 .. num_subchunks - 1`) within its chunk.
        tile_coords: ND grid coordinates of the sub-chunk within its chunk.
        chunk_offset: Starting element coordinates within the containing chunk.
        shape: Shape of `data` (clipped to chunk/array/selection bounds).
        data: Decoded NumPy ndarray for this sub-chunk (in `out_dtype` when requested).
        dither_key: 128-bit `Threefry-4x32-12` key if encoded with `0xA6` subtractive dithering, else `None`.
        chunk_coords: ND Zarr chunk grid coordinates (or `(0, ...)` for standalone chunks).
        array_offset: Starting element coordinates in the full Zarr array (or `chunk_offset` for standalone chunks).
        selection_offset: Starting element coordinates relative to the requested `box` / `selection` window.
    """

    tile_id: int
    tile_coords: tuple[int, ...]
    chunk_offset: tuple[int, ...]
    shape: tuple[int, ...]
    data: np.ndarray[Any, Any]
    dither_key: int | None
    chunk_coords: tuple[int, ...] | None = None
    array_offset: tuple[int, ...] | None = None
    selection_offset: tuple[int, ...] | None = None

    @property
    def chunk_slices(self) -> tuple[slice, ...]:
        """Tuple of `slice`s locating this sub-chunk within its containing chunk."""
        return tuple(
            slice(o, o + s) for o, s in zip(self.chunk_offset, self.shape, strict=True)
        )

    @property
    def array_slices(self) -> tuple[slice, ...]:
        """Tuple of `slice`s locating this sub-chunk within the full array."""
        base = self.array_offset if self.array_offset is not None else self.chunk_offset
        return tuple(slice(o, o + s) for o, s in zip(base, self.shape, strict=True))

    @property
    def selection_slices(self) -> tuple[slice, ...]:
        """Tuple of `slice`s locating this sub-chunk within the requested `box` / `selection`."""
        base = (
            self.selection_offset
            if self.selection_offset is not None
            else (self.array_offset if self.array_offset is not None else self.chunk_offset)
        )
        return tuple(slice(o, o + s) for o, s in zip(base, self.shape, strict=True))

    @property
    def slices(self) -> tuple[slice, ...]:
        """Alias for `selection_slices` (`out[sc.slices] = ...` works for full, `box`, and Zarr window reads)."""
        return self.selection_slices


__all__ = [
    "DecodedSubchunk",
    "Dither",
    "FLOAT_DTYPES",
    "LPCODEC_V3_NAME",
    "LPCODEC_V3_URI",
    "MAGIC",
    "SUPPORTED_DTYPES",
    "Tolerance",
    "VALID_EFFORTS",
    "VALID_NODATA_MODES",
    "VALID_ROUNDING_MODES",
    "VALID_TOLERANCE_MODES",
    "array_to_le_bytes",
    "coerce_out_dtype",
    "copy_into_out_array",
    "error_map_to_f64_le_bytes",
    "normalize_decode_options",
    "is_float_nan_bits",
    "le_bytes_to_array",
    "lpcodec_dtype_to_numpy",
    "map_fill_value_to_nodata_args",
    "max_subchunk_shape_to_rust",
    "numpy_dtype_to_lpcodec",
    "scalar_to_nodata_args",
    "validate_dim_order",
    "validate_effort",
    "validate_max_subchunk_shape",
    "validate_nan_sigma_policy",
    "validate_nodata_mode",
    "validate_subchunk_shape",
    "validate_subchunk_target_elems",
]
