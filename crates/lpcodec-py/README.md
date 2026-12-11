# lpcodec

Zero-`unsafe` Python, NumPy, `numcodecs`, and Zarr v3 bindings for **`LPCodec1`** — a formally verified, FPU-free multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data.

## Highlights

- **Direct NumPy `encode` / `decode` (`0D`–`15D`):** Supports all 12 scalar dtypes (`int8`..`uint64`, `float16`, `bfloat16` via `ml-dtypes`, `float32`, `float64`; `complex64`/`complex128` via trailing `(..., 2)` `.view(float32/float64)`) with GIL-released multithreading.
- **Zarr v3 (`zarr>=3.0`), `numcodecs` (`"lpcodec"`), & Browser (`lpcodec-wasm` / `zarrita`) interop:** Auto-registered via Python entry points and 100% wire-compatible with Rust [`lpcodec-zarrs`](https://crates.io/crates/lpcodec-zarrs) and WebAssembly `lpcodec-wasm`, including sub-chunk partial reads that fetch and decode only intersecting ND sub-chunks.
- **Lossless + calibrated & heteroscedastic bounded-error + subtractive dithering:** Bit-exact lossless mode alongside `Tolerance.absolute`, `Tolerance.relative_keepbits`, `Tolerance.relative_max_error`, `Tolerance.relative_db`, `Tolerance.from_cf_physical_error`, `Tolerance.from_scale_offset_error`, `Tolerance.from_noise_sigma`, and per-pixel heteroscedastic `noise_sigma_map` / `max_error_map` — with optional `Threefry-4x32-12` subtractive dithering (`Dither`).
- **Formally verified core:** Backed by the Verus-verified `lpcodec` Rust core (zero `unsafe`, proved crash-free, sound, and error-bound-preserving on untrusted inputs).

## Installation

### From PyPI (prebuilt `cp311-abi3` wheels for Python 3.11–3.14+ on Linux, macOS & Windows)

```sh
pip install lpcodec
# With optional Zarr v3, numcodecs, or bfloat16 extras:
pip install "lpcodec[zarr,numcodecs,bfloat16]"
```

### Building from Git / Source

Building from source requires a Rust toolchain with **`rustc >= 1.88`** (`edition = "2024"`, plus MSVC build tools on Windows):

```sh
# Install directly from the repository subdirectory:
pip install "git+https://github.com/OlliNiemitalo/LPCodec.git#subdirectory=crates/lpcodec-py"

# Or build a redistributable wheel locally from a checkout:
pip install maturin
maturin build --release --manifest-path crates/lpcodec-py/Cargo.toml --out dist
pip install dist/lpcodec-*.whl
```

## Quick Start

```python
import numpy as np
import zarr
import lpcodec
from lpcodec import Dither, LpcodecCodec, Tolerance

# 1. Direct NumPy encode / decode
data = np.linspace(270.0, 310.0, 32 * 64 * 64, dtype=np.float32).reshape(32, 64, 64)
data[0, :8, :8] = np.nan

buf = lpcodec.encode(data, nodata=np.nan)
restored = lpcodec.decode(buf)
assert np.array_equal(restored, data, equal_nan=True)

# 2. Pointwise Relative error (safe drop-in alternative to float16/bfloat16 casting, or for multi-decade/SAR data)
rel_buf = lpcodec.encode(
    data,
    nodata=np.nan,
    tolerance=Tolerance.relative_max_error(5e-4),  # or Tolerance.relative_keepbits(10) / Tolerance.relative_db(0.05)
    dither=Dither.auto_with_relative(),
)

# 3. Zarr v3 array with sub-chunk partial reads (supports all 12 scalar dtypes + complex64/complex128)
store = zarr.storage.MemoryStore()
arr = zarr.create_array(
    store=store,
    shape=data.shape,
    chunks=data.shape,
    dtype="float32",
    fill_value=np.nan,
    serializer=LpcodecCodec(tolerance=Tolerance.from_noise_sigma(0.04, step_over_sigma=1.0)),
    compressors=None,
)
arr[:] = data
sub = zarr.open_array(store=store, mode="r")[4:8, 16:32, 16:32]
```

## Calibration, Scaling Conventions, Heteroscedastic Seams & Dither Notes

### 1. Choosing Between `Relative`, `Absolute` / `from_noise_sigma`, and CF / Zarr `scale_offset`

- **`Tolerance.relative_keepbits(10)` / `relative_max_error(eps)` / `relative_db(db)`:** Best for multiplicative noise (SAR speckle, photon counts), multi-decade positive fields (lidar backscatter $10^{-11}\dots 10^{-3}$), or as an overflow/underflow-proof replacement for casting `float32` to `float16` (`keepbits=10` matches `float16 + LPCodec1` within `0.1%` size while preserving `float32`'s full $10^{\pm 38}$ range and adapting precision smoothly per sample with **zero** sub-chunk variance steps).
- **Zero-touch scaling & offsets:** Leave `float32`/`float64` arrays untouched without Zarr `scale_offset` (native `DecimalScale` handles decimal-scaled floats bit-exact); on CF-packed integer grids (`x = q * scale_factor + add_offset`), keep the stored integers and pass **`Tolerance.from_cf_physical_error(phys_err, scale_factor)`** (`or Tolerance.from_scale_offset_error(inc_err, scale)` behind `[scale_offset, cast_value]`, where `scale = 1 / scale_factor`).

### 2. `Tolerance.from_noise_sigma(noise_sigma, step_over_sigma)` Semantics

`step_over_sigma` (also accepted as keyword alias `factor`) sets the uniform quantization step $`\Delta = \text{step\_over\_sigma} \cdot \sigma`$, giving the deductively proved worst-case pointwise bound:

```math
\text{max\_error} = \lfloor 0.5 \cdot \text{step\_over\_sigma} \cdot \sigma \rfloor_{\text{f64}}, \qquad |\hat{x} - x| \le 0.5 \cdot \text{step\_over\_sigma} \cdot \sigma.
```

- `Tolerance.from_noise_sigma(sigma, 1.0)` $\implies \Delta = 1.0\sigma$, worst-case $|\hat{x} - x| \le 0.50\sigma$ ($`\approx +4.1\%`$ RMS total uncertainty inflation).
- `Tolerance.from_noise_sigma(sigma, 0.5)` $\implies \Delta = 0.5\sigma$, worst-case $|\hat{x} - x| \le 0.25\sigma$ ($`\approx +1.0\%`$ RMS total uncertainty inflation).

### 3. Heteroscedastic Per-Subchunk Uncertainty (`noise_sigma_map` / `max_error_map`) & Seam Guidance

When additive per-pixel retrieval uncertainty $\sigma_i$ varies across a swath or season, passing `noise_sigma_map` (or `max_error_map`) derives each sub-chunk's quantization step from $\min_{i \in \text{subchunk}} \sigma_i$ (ignoring `NaN`/`nodata` pixels) with **zero wire-format or decoder changes**:

```python
# Guarantees |ch4_hat[i] - ch4[i]| <= 0.5 * ch4_sigma[i] at every valid pixel i:
chunk_bytes = lpcodec.encode(
    ch4,
    nodata=np.nan,
    noise_sigma_map=ch4_sigma,
    step_over_sigma=1.0,  # keep dither="auto" (default) and step_over_sigma <= 1.0!
)
```

**Seam guidance:** Without subtractive dithering (`dither="none"`), adjacent sub-chunks with different steps $\Delta_A \neq \Delta_B$ snap to incommensurate lattices and create coherent rectangular step edges up to $\frac{1}{2}(\Delta_A + \Delta_B)$. Keeping **`dither="auto"`** eliminates all first-order value and gradient-bias seams; keeping **`step_over_sigma <= 0.5..1.0`** ensures the remaining second-order tile quantization-variance step ($\le +1\%\text{–}4\%$ RMS) stays submerged beneath the physical instrument noise $\sigma_i$. (When $\sigma_i \propto |x_i|$, prefer `Tolerance.relative_max_error(...)` + `dither="auto_with_relative"` instead of a spatial map so precision varies continuously per pixel.)

*(In Zarr v3, `ArrayBytesCodec` encodes one array variable at a time without seeing companion arrays; to store heteroscedastic chunks in a Zarr v3 store, initialize the array with `serializer=LpcodecCodec()` and `compressors=None`, then write `chunk_bytes` directly to the store's chunk keys such as `"c/0/0/0"`.)*

### 4. `dither="auto"` vs. `dither="auto_with_relative"`

- **`dither="auto"` (default):** Enables `Threefry-4x32-12` subtractive RPDF dithering on step-based tolerances (`Tolerance.absolute`, `from_noise_sigma`, `from_cf_physical_error`, `from_scale_offset_error`, and `max_error_map`/`noise_sigma_map`), while keeping `Relative*` tolerances (`relative_keepbits`, `relative_max_error`, `relative_db`) undithered so trailing mantissa zeros strip cleanly.
- **`dither="auto_with_relative"` (`Dither.auto_with_relative()`):** Also enables subtractive dithering on `Relative*` tolerances — recommended when compressing positive-scale variables (such as uncertainty fields with `Tolerance.relative_max_error(...)`) where whitening spatial error autocorrelation matters.

### 5. Cross-Chunk Dither Seeding in Zarr v3 (`LpcodecCodec`)

Even though Zarr-Python v3's `ArrayBytesCodec._encode_sync(chunk_array, chunk_spec)` interface does not pass chunk grid coordinates into codecs, **`Dither.auto()` never reuses a fixed seed or pure content hash**: the Rust encoder mixes a per-process 128-bit OS CSPRNG key, a strictly monotonic atomic `CHUNK_NONCE`, and an input digest through `Threefry-4x32-12` (storing each sub-chunk's derived 128-bit `sc_key` in the `0xA6` `SC_TAG_DITHERED` header). Every encoded Zarr chunk — even two identical constant chunks — receives an independent keystream, so spatial/temporal averages across chunks remain unbiased and uncorrelated. For bit-reproducible coordinate-indexed chunk pipelines, compute `key = lpcodec.derive_chunk_key(dataset_seed, chunk_coords)` and pass `dither=Dither.seeded(key)` to `lpcodec.encode`.

## Links

- **Repository & benchmarks:** <https://github.com/OlliNiemitalo/LPCodec>
- **Wire specification (`LPCodec1`):** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md>
- **Formal verification & TCB:** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/verification.md>

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
