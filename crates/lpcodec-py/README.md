# lpcodec

Zero-`unsafe` Python, NumPy, `numcodecs`, and Zarr v3 bindings for **`LPCodec1`** — a formally verified, FPU-free multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data.

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Highlights

- **Reader-side `out_dtype` rounding & bounded-memory sub-chunk streaming:** Decode stored `float64`/`float32`/`int16` chunks directly into `float32`/`float16`/`bfloat16` (including `bfloat16_as_uint16=True` for zero-copy PyTorch `torch.bfloat16` views without `ml-dtypes`) using FPU-free `nearest_even`, `truncate`, or `Threefry-4x32-12` `stochastic` rounding, `saturate_overflow`, and `nodata_to_nan=True` inside L1/L3 sub-chunk scratch — via `lpcodec.decode`, `lpcodec.zarr_view` (supporting unsharded and `ShardingCodec` Zarr v3 arrays), `lpcodec.iter_subchunks`, and `lpcodec.iter_zarr_subchunks`.
- **Zarr v3 (`zarr>=3.0`), `numcodecs` (`"lpcodec"`), & Browser (`lpcodec-wasm` / `zarrita`) interop:** Auto-registered via Python entry points and 100% wire-compatible with Rust [`lpcodec-zarrs`](https://crates.io/crates/lpcodec-zarrs) and WebAssembly `lpcodec-wasm`, including sub-chunk partial reads that fetch and decode only intersecting ND sub-chunks.
- **Lossless + calibrated, per-axis & broadcast heteroscedastic bounded-error + subtractive dithering:** Bit-exact lossless mode alongside `Tolerance.absolute`, `Tolerance.per_axis_absolute` (e.g., Matryoshka-graded embedding channels), `Tolerance.relative_keepbits`, `Tolerance.relative_max_error`, `Tolerance.relative_db`, `Tolerance.from_cf_physical_error`, `Tolerance.from_scale_offset_error`, `Tolerance.from_noise_sigma`, and zero-expansion NumPy-broadcastable `noise_sigma_map` / `max_error_map` (via `lpcodec.encode` and `lpcodec.write_zarr`) — with optional `Threefry-4x32-12` subtractive dithering (`Dither`).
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

# 4. Reader-side `out_dtype` view on a Zarr v3 array (unsharded or ShardingCodec, `0` metadata changes)
f16_view = lpcodec.zarr_view(
    zarr.open_array(store=store, mode="r"),
    out_dtype="float16",
    saturate_overflow=True,
)
sub_f16 = f16_view[4:8, 16:32, 16:32]  # decoded directly to float16 in L1 scratch

# 5. Bounded-memory sub-chunk streaming for caller-side kernels in O(batch_tiles) RAM
z_ro = zarr.open_array(store=store, mode="r")
band_means = np.zeros((4,), dtype=np.float64)
band_counts = np.zeros((4,), dtype=np.int64)
for sc in lpcodec.iter_zarr_subchunks(z_ro, (slice(4, 8), slice(0, 64), slice(0, 64))):
    valid = ~np.isnan(sc.data)
    band_means[sc.slices[0]] += np.where(valid, sc.data, 0.0).sum(axis=(1, 2))
    band_counts[sc.slices[0]] += valid.sum(axis=(1, 2))
band_means /= np.maximum(band_counts, 1)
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

When additive per-pixel retrieval uncertainty $\sigma_i$ or per-channel tolerance varies across an array, passing any NumPy-broadcastable `noise_sigma_map` or `max_error_map` (such as `(128,)` channel weights, `(H, W, 1)` spatial maps, or `()` scalars — evaluated directly without `8 × N` expansion) derives each sub-chunk's quantization step from $\min_{i \in \text{subchunk}} \sigma_i$ (ignoring `NaN`/`nodata` pixels) with **zero wire-format or decoder changes**:

```python
# Guarantees |ch4_hat[i] - ch4[i]| <= 0.5 * ch4_sigma[i] at every valid pixel i:
chunk_bytes = lpcodec.encode(
    ch4,
    nodata=np.nan,
    noise_sigma_map=ch4_sigma,  # any shape broadcastable to ch4.shape; 0.0 -> lossless sub-chunk!
    step_over_sigma=1.0,        # keep dither="auto" (default) and step_over_sigma <= 1.0!
    nan_sigma_policy="lossless",  # valid pixels with NaN/<=0 sigma -> lossless sub-chunk (zero copy!)
)

# For cloud Zarr v3 stores, declare heteroscedastic + dataset-seeded metadata directly on the codec
# (via `lpcodec.sharded_codec`, which defaults to `index_location="start"` for S3/GCS/Azure):
sharded_z = zarr.create_array(
    store,
    shape=(3035, 600, 900),
    chunks=(16, 600, 900),  # outer shard shape (pass shards=None, compressors=None!)
    dtype="float32",
    fill_value=np.nan,
    serializer=lpcodec.sharded_codec(
        chunk_shape=(16, 200, 225),  # inner LPCodec chunk shape
        max_subchunk_shape=(4, None, None),  # optional: cap time extent for fast 1-day range reads
        tolerance=Tolerance.heteroscedastic_noise_sigma(
            step_over_sigma=1.0,
            ancillary_variable="ch4_uncertainty",
            nan_sigma_policy="lossless",
        ),
        dither=Dither.dataset_seeded(42),
    ),
    compressors=None,
)
# Write one 16-day shard at a time. The final batch spans days [3024, 3035).
t0 = 0  # First day of this batch; advance by 16 for each subsequent shard.
lpcodec.write_zarr(
    sharded_z,
    ch4_batch,
    selection=np.s_[t0 : t0 + len(ch4_batch), :, :],
    noise_sigma_map=ch4_sigma_batch,  # Step, missing-value policy, and seed come from zarr.json.
)

# Any reader can inspect the complete compression options stored in `zarr.json` (sharded or unsharded):
cfg = lpcodec.zarr_codec_config(sharded_z)
```

- **Complete, truthful `zarr.json` metadata & read-back (`lpcodec.zarr_codec_config` / `lpcodec.get_zarr_codec`):** `LpcodecCodec` always writes its full active configuration (`effort`, `tolerance` including `nan_sigma_policy`, `dither`, `nodata_mode`, `subchunk_target_elems`, `preserve_signed_zero`, `preserve_zero_in_lossy`, plus any `subchunk_shape` / `max_subchunk_shape` / `dim_order` / `exact_special_bits`) into `zarr.json`. `lpcodec.write_zarr` enforces that write-time maps, `step_over_sigma`, `nan_sigma_policy`, and `dataset_seed` match `zarr.json` (raising `ValueError` on any conflict), and `lpcodec.zarr_codec_config(arr)` reads those options back from both unsharded and `ShardingCodec` arrays.
- **Missing or zero uncertainty (`sigma = 0.0` & `nan_sigma_policy`):** Setting `sigma = 0.0` (or `max_error = 0.0`) cleanly forces 100% lossless passthrough on that sub-chunk. Passing `nan_sigma_policy="lossless"` promotes any sub-chunk containing a valid finite data pixel with `NaN`, `±Inf`, or `< 0` in `noise_sigma_map` to lossless in Rust without allocating a sanitized copy in Python.

**Seam guidance:** Without subtractive dithering (`dither="none"`), adjacent sub-chunks with different steps $\Delta_A \neq \Delta_B$ snap to incommensurate lattices and create coherent rectangular step edges up to $\frac{1}{2}(\Delta_A + \Delta_B)$. Keeping **`dither="auto"`** eliminates all first-order value and gradient-bias seams; keeping **`step_over_sigma <= 0.5..1.0`** ensures the remaining second-order tile quantization-variance step ($\le +1\%\text{–}4\%$ RMS) stays submerged beneath the physical instrument noise $\sigma_i$. (When $\sigma_i \propto |x_i|$, prefer `Tolerance.relative_max_error(...)` + `dither="auto_with_relative"` instead of a spatial map so precision varies continuously per pixel; inspect resolved mantissa precision upfront via `tol.resolved_keepbits("float32")` and `tol.effective_max_rel_error("float32")`.)

For fixed per-channel or per-level tolerances (e.g., Matryoshka-graded embedding dimensions), configure **`Tolerance.per_axis_absolute(axis, max_errors)`** directly on `LpcodecCodec` (`nodata_mode="nan"` is also accepted as a shorthand alias for `"nan_only"`).

### 4. Cloud Sharding (`lpcodec.sharded_codec`), `max_subchunk_shape`, and Partial-Read I/O Paths

- **Avoiding Zarr-Python's `index_location="end"` cloud footgun:** Calling `zarr.create_array(..., chunks=inner, shards=outer, serializer=LpcodecCodec())` creates a `ShardingCodec` with `index_location="end"`, which issues HTTP suffix range requests (`Range: bytes=-N`) that Azure Blob Storage and several HTTP proxies ignore or turn into full-shard downloads. Use `serializer=lpcodec.sharded_codec(chunk_shape=inner, ...)` with `chunks=outer, shards=None, compressors=None` to default to `index_location="start"`.
- **Balancing temporal prediction vs. single-timestep range reads (`max_subchunk_shape`):** Correlation-aware sub-chunking keeps strongly correlated axes (such as a 16-day time axis on `(16, 200, 225)` chunks) intact inside each sub-chunk for higher compression. When low-latency `[1, y0:y1, x0:x1]` single-timestep reads are prioritized, set `max_subchunk_shape=(1, None, None)` or `(4, None, None)` on `LpcodecCodec` / `lpcodec.sharded_codec` so axis 0 splits into smaller sub-chunk tiles while spatial axes still auto-size.
- **Standard `zarr` / `xr.open_zarr` (with and without Dask) vs. `lpcodec.zarr_view`:**
  - **Direct `zarr_arr[t, y0:y1, x0:x1]` and unchunked `xr.open_zarr(store, chunks=None)` on unsharded `LpcodecCodec` arrays:** Forward sub-chunk slice selections directly to `LpcodecCodec._decode_partial_single`, performing **both sub-chunk HTTP `Range` I/O and sub-chunk CPU decode**.
  - **Dask-backed `xr.open_zarr(store)`:** Dask can push a simple slice into the underlying Zarr read, even when Dask blocks span whole Zarr chunks. Whether the codec receives that slice or a larger block depends on chunking, graph optimization, and intervening operations. Use `chunks=None` to bypass Dask for direct indexing.
  - **`ShardingCodec(codecs=[LpcodecCodec()])` arrays:** Zarr-Python's `ShardingCodec` fetches whole inner chunks (typically `10–60 KB`) even when LPCodec decodes only the selected sub-chunks in memory. For **sub-chunk HTTP `Range` I/O** inside shards, use `lpcodec.zarr_view(zarr_arr)` or `lpcodec.iter_zarr_subchunks` to read byte ranges directly.

### 5. `dither="auto"` vs. `dither="auto_with_relative"`

- **`dither="auto"` (default):** Enables `Threefry-4x32-12` subtractive RPDF dithering on step-based tolerances (`Tolerance.absolute`, `from_noise_sigma`, `from_cf_physical_error`, `from_scale_offset_error`, and `max_error_map`/`noise_sigma_map`), while keeping `Relative*` tolerances (`relative_keepbits`, `relative_max_error`, `relative_db`) undithered so trailing mantissa zeros strip cleanly.
- **`dither="auto_with_relative"` (`Dither.auto_with_relative()`):** Also enables subtractive dithering on `Relative*` tolerances — recommended when compressing positive-scale variables (such as uncertainty fields with `Tolerance.relative_max_error(...)`) where whitening spatial error autocorrelation matters.

### 6. Cross-Chunk Dither Seeding in Zarr v3 (`LpcodecCodec`)

Even though Zarr-Python v3's `ArrayBytesCodec._encode_sync(chunk_array, chunk_spec)` interface does not pass chunk grid coordinates into codecs, **`Dither.auto()` never reuses a fixed seed or pure content hash**: the Rust encoder mixes a per-process 128-bit OS CSPRNG key, a strictly monotonic atomic `CHUNK_NONCE`, and an input digest through `Threefry-4x32-12` (storing each sub-chunk's derived 128-bit `sc_key` in the `0xA6` `SC_TAG_DITHERED` header). Every encoded Zarr chunk — even two identical constant chunks — receives an independent keystream, so spatial/temporal averages across chunks remain unbiased and uncorrelated. For bit-reproducible coordinate-indexed chunk pipelines, configure `dither=Dither.dataset_seeded(dataset_seed)` with `lpcodec.write_zarr` (or compute `key = lpcodec.derive_chunk_key(dataset_seed, chunk_coords)` and pass `dither=Dither.seeded(key)` to `lpcodec.encode`).

### 7. Reader-Side `out_dtype` Rounding vs. Sub-Chunk Streaming (`zarr_view` & `iter_subchunks`)

Whereas **encode-time `Tolerance`** shrinks on-disk/network size while keeping one canonical archive `dtype` (e.g. `float32` or CF `int16`) in `zarr.json`, **reader-side `out_dtype` and streaming** let each consumer choose its own in-memory representation at read time without allocating full-chunk source-dtype intermediates:

- **Choosing `rounding` and safety flags:**
  - `rounding="nearest_even"` *(default)*: IEEE 754 round-ties-to-even (lowest per-element MSE; matches PyTorch `.to(torch.bfloat16)` / `.to(torch.float16)`).
  - `Rounding.stochastic(seed=...)` (or `rounding="stochastic"`): Unbiased $\mathbb{E}[\hat{y} \mid x] = x$ via per-subchunk `Threefry-4x32-12` — recommended when narrowing `float32 → bfloat16/float16` prior to spatial/temporal averaging (e.g. parcel pooling, pyramid coarsening) or ML gradient accumulation so rounding bias cancels at $1/\sqrt{M}$.
  - `rounding="truncate"`: Rounds toward zero (never promotes finite inputs to `±Inf`).
  - `saturate_overflow=True`: Clamps finite float overflow (such as `> 65,504` when narrowing `float32 → float16`) to `±MAX_FINITE` while keeping *true* stored `±Inf` and `NaN` intact — essential when `+Inf` is used as a status sentinel.
  - `nodata_to_nan=True`: Maps stored integer/bit sentinels (e.g. `int16` `-9999`) directly to canonical quiet `NaN` during `Int → Float` decoding (`Float → Int` is intentionally rejected; integer-to-integer narrowing always saturates).
  - `bfloat16_as_uint16=True`: Returns raw 16-bit `BF16` words as `np.uint16` (`torch.from_numpy(u16).view(torch.bfloat16)`) when `ml-dtypes` is not installed.
- **Choosing between `decode`, `zarr_view`, and `iter_subchunks` / `iter_zarr_subchunks`:**
  - **`lpcodec.decode(..., out_dtype=...)` / `lpcodec.zarr_view(arr, out_dtype=...)`:** Best when you want a dense NumPy/Dask/xarray-compatible array in a narrower or float-promoted dtype (`zarr_view` acts like `h5py`'s `dset.astype(dtype)`, fetching only intersecting shards, chunks, and `LPCodec1` sub-chunks concurrently).
  - **`lpcodec.iter_subchunks(buf, box=...)` / `lpcodec.iter_zarr_subchunks(arr, selection=...)`:** Best for bounded-memory sub-chunk streaming into caller-side kernels — custom `FP8`/`int4` block quantization, non-linear spatial pooling, or zero-materialization dot-product search (`scores[sc.slices[:-1]] = sc.data @ query`) — decoding batches of `batch_tiles` sub-chunks in parallel in Rust with the GIL released and yielding `DecodedSubchunk` tiles (`sc.data`, `sc.slices`, `sc.array_slices`, `sc.chunk_slices`).

## Links

- **Repository & benchmarks:** <https://github.com/OlliNiemitalo/LPCodec>
- **Wire specification (`LPCodec1`):** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md>
- **Formal verification & TCB:** <https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/verification.md>

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
