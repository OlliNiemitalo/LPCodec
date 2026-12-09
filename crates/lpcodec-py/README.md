# lpcodec

Zero-`unsafe` Python, NumPy, `numcodecs`, and Zarr v3 bindings for **`LPCodec1`** — a formally verified, FPU-free multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data.

## Highlights

- **Direct NumPy `encode` / `decode` (`0D`–`15D`):** Supports `int8`..`uint64`, `float16`, `bfloat16` (via `ml-dtypes`), `float32`, `float64`, `complex64`, and `complex128` with GIL-released multithreading.
- **Zarr v3 (`zarr>=3.0`) & `numcodecs` (`"lpcodec"`) plugins:** Auto-registered via Python entry points and 100% wire-compatible with Rust [`lpcodec-zarrs`](https://crates.io/crates/lpcodec-zarrs), including sub-chunk partial reads that fetch and decode only intersecting ND sub-chunks.
- **Lossless + calibrated bounded-error + subtractive dithering:** Bit-exact lossless mode alongside `Tolerance.absolute`, `Tolerance.relative_keepbits`, `Tolerance.relative_max_error`, `Tolerance.relative_db`, and `Tolerance.noise_sigma`, with optional `Threefry-4x32-12` subtractive dithering (`Dither`).
- **Formally verified core:** Backed by the Verus-verified `lpcodec` Rust core (`2,750 verified, 0 errors`, zero `unsafe`, proved crash-free and sound on untrusted inputs).

## Installation

```sh
pip install lpcodec
# With optional Zarr v3, numcodecs, or bfloat16 extras:
pip install "lpcodec[zarr,numcodecs,bfloat16]"
```

## Quick Start

```python
import numpy as np
import zarr
import lpcodec
from lpcodec import LpcodecCodec, Tolerance

# 1. Direct NumPy encode / decode
data = np.linspace(270.0, 310.0, 32 * 64 * 64, dtype=np.float32).reshape(32, 64, 64)
data[0, :8, :8] = np.nan

buf = lpcodec.encode(data, nodata=np.nan)
restored = lpcodec.decode(buf)
assert np.array_equal(restored, data, equal_nan=True)

# 2. Zarr v3 array with sub-chunk partial reads
store = zarr.storage.MemoryStore()
arr = zarr.create_array(
    store=store,
    shape=data.shape,
    chunks=data.shape,
    dtype="float32",
    fill_value=np.nan,
    serializer=LpcodecCodec(tolerance=Tolerance.absolute(0.01)),
    compressors=None,
)
arr[:] = data
sub = zarr.open_array(store=store, mode="r")[4:8, 16:32, 16:32]
```

## Links

- **Repository & benchmarks:** <https://github.com/OlliNiemitalo/LPCodec>
- **Wire specification (`LPCodec1`):** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md>
- **Formal verification & TCB:** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/verification.md>

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
