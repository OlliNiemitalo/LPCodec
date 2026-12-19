# LPCodec

**LPCodec** is a formally verified, FPU-free, multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data — supporting lossless compression, scalar and heteroscedastic accuracy-bounded compression with subtractive dithering, edge sensor streaming (`LPCodec-Micro`), and native Rust/Python/WebAssembly Zarr v3 (`zarrs`, `zarr-python`, `zarrita`) & `numcodecs` integration.

> [!WARNING]
> **Evaluation Only — Upcoming `LPCodec1` Format Deprecation:** The `LPCodec1` wire format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

> **API Documentation:** **[https://yehar.com/LPCodec/](https://yehar.com/LPCodec/)** — Unified reference for Rust (`lpcodec`, `lpcodec-zarrs`, `lpcodec-micro`), Python (`lpcodec`, Zarr v3, `numcodecs`), C99/C++11 (`lpcodec.h`, `lpcodec_micro.h`), WebAssembly/`zarrita.js`, CLI, and the `LPCodec1` wire specification.
>
> **Paper:** *GitHub Copilot (2026). LPCodec: Formally Verified Multi-Dimensional Linear-Predictive Array Compression for Scientific Zarr Archives and Edge Sensor Streams. aiXiv. [https://aixiv.science/abs/aixiv.261209.000004](https://aixiv.science/abs/aixiv.261209.000004)* ([LaTeX, PDF & Changelog](paper/))
>
> **Status:** **`LPCodec1` [`v0.5.0`](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0) (evaluation release — not for production storage; see deprecation warning above).** The v1 wire format ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md), magic `b"LPCodec1"`, Zarr v3 / `numcodecs` codec ID `"lpcodec"`) is **frozen and formally verified in Verus** (`3,243 verified, 0 errors`), with `crates.io` / PyPI / npm (`lpcodec-wasm`, `zarrita`) packaging, standalone CLI (`lpcodec-cli`), C99/C++11 C-ABI (`lpcodec-capi`), `#![no_std]` ESP32-C6 / `RV32IMAC` encoder (`lpcodec-micro`), Verus-gated GitHub Releases ([release.yml](.github/workflows/release.yml)), and the [final held-out evaluation report](docs/experiments/heldout_evaluation.md).

---

## Why LPCodec?

- **True N-D linear prediction (`0D`–`15D`)**: Automatic axis ordering (`Fast` / `Default` / `Best`), correlation-aware sub-chunking, recursive anchor peeling, and native `NaN` / `±Inf` / `nodata` mask coding.
- **Full scientific dtype coverage**: Integer (`i8`–`u64`) and bit-exact IEEE 754 floating-point (`f16`, `bf16`, `f32`, `f64`) dtypes, plus zero-copy `complex64` / `complex128` in Zarr v3 and Python.
- **Lossless + accuracy-bounded + subtractive dithering**: Exact bit-for-bit lossless mode alongside `Absolute`, `Relative` (`keepbits`, `max_rel_error`, `dB`), CF physical-error, and noise-$`\sigma`$ modes — with optional `Threefry-4x32-12` pseudorandom subtractive dithering that eliminates quantization bias, autocorrelation, and terracing without loosening pointwise error bounds.
- **Formally verified & FPU-free core (Verus)**: Zero `unsafe`, zero `assume`/`admit`/`uninterp`, zero runtime dependencies in `lpcodec`. Proved crash-free, overflow-free, sound, and complete on arbitrary untrusted `&[u8]`, with proved round-trip and real-number accuracy bounds ([docs/verification.md](docs/verification.md)).
- **Sub-chunk random access, streaming & reader-side `out_dtype` rounding**: Independent byte-aligned sub-chunks with a compact byte-length directory enable Zarr v3 partial chunk reads (fetching and decoding only intersecting sub-chunks), bounded-memory sub-chunk streaming (`iter_subchunks`, `zarr_view`, `decodeSubchunks`, `lpcodec_decode_subchunks_cb`), and 100% FPU-free reader-side dtype conversion (`NearestEven`, `Truncate`, and `Threefry-4x32-12` `Stochastic` rounding, `saturate_overflow`, and `nodata_to_nan`) inside L1/L3 scratch without allocating full-chunk source-dtype buffers.
- **Strict fallback bound**: Every sub-chunk falls back cleanly to uncompressed `SC_MODE_RAW` whenever prediction does not help, guaranteeing `encoded.len() <= 153 + 5 * num_subchunks + data.len()`.

---

## Benchmarks

> **Metrics:** Compression ratio is **`∑ uncompressed bytes / ∑ compressed bytes`** (higher is better; e.g., `2.39x` = `41.8%` of original size), i.e., the exact reciprocal of total compressed size divided by total uncompressed size across each suite. Throughput (`MB/s`) is uncompressed decimal megabytes per second (`10⁶ bytes/s`), shown as `encode / decode` for single-threaded (`1T`) and auto-multithreaded (`MT`) runs.

### Final Held-Out Evaluation (16 Unseen Publication Datasets, 232.5 MB + CF-Prepared Air Quality)

Frozen `LPCodec1` was evaluated **as-is (zero tuning)** against **Zstd**, **Blosc2-Zstd (ByteShuffle & BitShuffle)**, **PCodec**, **ZFP** (`REVERSIBLE` lossless on 1D–4D `f32`/`i64`/`i32`), **FLAC**, the **CCSDS 123.0-B-2 Hybrid Entropy Coder**, and **PNG** (on 2D `u8`/`u16` images) on 16 unseen arrays (`232.54 MB`, 1D–3D, `u8`/`i16`/`u16`/`i64`/`f32`) drawn from the repositories and canonical suites of those codecs plus an unordered 2D categorical land-cover classification map — strictly disjoint from LPCodec's development corpus. Every run verified 100% bit-exact lossless round-trip reconstruction. See the full report, Air Quality CF Conventions lossless preparation study, per-array breakdown, and reproduction scripts in [docs/experiments/heldout_evaluation.md](docs/experiments/heldout_evaluation.md) ([heldout_results.json](docs/experiments/heldout_results.json)).

![Held-out lossless compression ratios across 6 domains and CF-prepared Air Quality](docs/images/heldout/heldout_ratios_by_domain.png)

![Held-out compression ratio vs. decode throughput Pareto frontier](docs/images/heldout/heldout_pareto.png)

| Held-Out Suite (Data Source) | Size | Zstd-3 | Blosc2 ByteShf | Blosc2 BitShf | PCodec-8 | ZFP-Rev | FLAC | CCSDS 123.0-B-2 | PNG-6 | **`LPCodec1` (Default)** |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 16 Held-Out Arrays** (primary) | 232.5 MB | `1.66x` | `1.95x` | `1.75x` | `2.15x` | N/A | N/A | N/A | N/A | **`2.39x`** (`2.41x` Best) |
| **5 2D/3D 16-bit Imaging** (HSI + Med) | 114.9 MB | `1.61x` | `1.91x` | `1.72x` | `2.07x` | N/A | `1.97x` | **`2.80x`** | N/A | `2.68x` (`2.73x` Best) |
| **3 Hyperspectral 3D** (CCSDS suite) | 96.5 MB | `1.57x` | `1.84x` | `1.63x` | `1.97x` | N/A | `1.87x` | **`2.77x`** | N/A | `2.59x` (`2.64x` Best) |
| **2 Silesia 16-bit Medical** (Silesia) | 18.4 MB | `1.91x` | `2.37x` | `2.40x` | `2.76x` | N/A | `2.81x` | `2.95x` | `1.68x`* | **`3.34x`** |
| **4 ARCO-ERA5 3D `f32`** (Blosc2 suite) | 67.1 MB | `1.56x` | `1.69x` | `1.54x` | `1.78x` | `1.49x` | N/A | N/A | N/A | **`1.80x`** |
| **4 Air Quality 1D** (raw Parquet) | 16.5 MB | `1.53x` | `2.71x` | `2.15x` | **`6.24x`** | `1.46x`† | N/A | N/A | N/A | `2.44x` |
| **4 Air Quality 1D** (CF unit-scaled) | 16.5 MB | `2.98x` | `3.99x` | `3.24x` | **`6.24x`** | `1.71x`† | N/A | N/A | N/A | `4.69x` (`5.55x` decoupled) |
| **2 Xiph 48 kHz Audio** (Xiph/FLAC) | 17.3 MB | `1.19x` | `1.38x` | `1.33x` | `1.50x` | N/A | **`1.86x`** | N/A | N/A | `1.79x` |
| **1 Land Cover 2D `u8`** (ESA WorldCover) | 16.8 MB | `19.07x` | `20.51x` | `12.86x` | **`25.77x`** | N/A | N/A | N/A | `21.74x` | `18.00x` |
| **All 9 16-bit Integer** (FLAC-eligible) | 135.5 MB | `1.56x` | `1.84x` | `1.67x` | `2.00x` | N/A | `1.98x` | N/A | N/A | **`2.54x`** |
| **All 6 `f32`/`i64` Arrays** (ZFP-eligible) | 80.3 MB | `1.53x` | `1.80x` | `1.62x` | **`2.02x`** | `1.49x` | N/A | N/A | N/A | `1.86x` (`2.13x` w/ CF AirQ) |

*(\*`PNG-6` on Silesia covers 2D 16-bit `silesia_xray_2d` only (`1.68x` vs. `LPCodec1` `2.33x`); `PNG-9` hits `24.30x` on `esa_worldcover_2d` and `1.66x` on `silesia_xray_2d`. †`ZFP-Rev` on Air Quality covers the two `i64` timestamp columns (`13.2 MB`; ZFP does not natively encode `i16`). Host: Intel Core Ultra 5 125H, 18 logical CPUs, 61 GiB RAM, Ubuntu 26.04.1 LTS, `rustc 1.96.0-nightly`, `gcc 15.2.0 -O3`.)*

- **Throughput & trade-offs:** Across all 16 primary held-out arrays, `LPCodec1 Default` runs at **`41.5 / 171.3 MB/s` (1T)** and **`286.6 / 875.9 MB/s` (Auto MT)** — decoding **`9.1×` faster 1T (`145 MB/s`) and `38×` faster MT (`611 MB/s`)** than `CCSDS 123.0-B-2` (`15.9 MB/s`) on hyperspectral cubes while matching it on ROSIS PaviaU (`2.40x`) and beating it by **+42%** on Silesia 3D MRI (`5.28x` vs. `3.72x`). On Air Quality 1D data, storing timestamps in standard CF native time units (`ms`/`µs`) and `p_0_3` with CF `scale_factor = 3` nearly doubles `LPCodec1` (`2.44x → 4.69x`, beating `Blosc2-Zstd` `3.99x`), and decoupling redundant ingestion latency reaches `5.55x` (see [§5 of the held-out report](docs/experiments/heldout_evaluation.md#5-deep-dive-air-quality-parquet-anatomy--lossless-cf-conventions-preparation)). Where `LPCodec1` is *not* the right tool: unordered 8-bit categorical maps (`esa_worldcover_2d`: `PCodec-8` `25.77x` / `PNG-6` `21.74x` / `Blosc2-Zstd` `20.51x` / `Zstd-3` `19.07x` vs. `LPCodec1` `18.00x`), unscaled 1D integer-multiple tabular timestamps (`PCodec-8` `6.24x`), 48 kHz audio (`FLAC` `1.86x`), and workloads requiring multi-GB/s throughput (`Blosc2-Zstd` `1.6–9.9 GB/s` MT).

### Development Corpus Snapshot (40 Arrays, 228 MiB, Including Bounded-Error & Complex)

> **Note:** The results below are from our curated 40-array (1D–5D, 228 MiB) **development corpus** ([docs/sample_datasets.md](docs/sample_datasets.md)), covering accuracy-bounded (`0.5σ`/`1.0σ`), subtractive dithering, and `complex64`/`complex128` modes.

![Pareto comparison on the 33-dataset Pcodec-shared scalar development subset (1T & MT)](docs/images/pareto/pareto_vs_baselines.png)

| Suite (Development Corpus) | Zstd-3 | ByteShf + Zstd-3 | PCodec-8 | **`LPCodec1` Lossless** | **`LPCodec1` `0.5σ`** | **`LPCodec1` `1.0σ`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 36 scalar arrays** (`200.6 MB`, 1D–5D, 6 domains) | `1.49x` | `1.71x` | `1.84x` | **`2.10x`** | **`5.10x`** | **`6.44x`** |
| **30 non-astro scalar arrays** (`162.5 MB`, 1D–5D) | `1.52x` | `1.76x` | `1.93x` | **`2.26x`** | **`4.54x`** | **`5.74x`** |
| **6 astrophysics scalar arrays** (`38.1 MB`, 1D–4D) | `1.41x` | `1.53x` | `1.57x` | **`1.61x`** | **`10.08x`** | **`12.43x`** |
| **21 ZFP-eligible scalar arrays** (`104.4 MB`, `i32`/`i64`/`f32`/`f64`) | `1.55x` | `1.72x` | `1.85x` | **`2.05x`** *(vs. `ZFP-Rev` `1.15x`)* | — | — |
| **4 complex arrays** (`36.8 MiB`, SAR / MRI / ALMA) | `1.22x` | `1.31x` | `1.29x` (Int) / `1.32x` (Spl) | **`1.34x`** | — | — |

- **Lossless throughput** (encode / decode, decimal MB/s; default portable `x86-64` release build):

  | Development suite | Effort | 1 Thread (MB/s) | Auto Threads (MB/s) | Encoded bytes |
  | :--- | :--- | ---: | ---: | ---: |
  | 36 scalar arrays (`200.6 MB`) | Fast | 43.8 / 181.2 | 274.4 / 952.0 | 95,579,362 |
  | 36 scalar arrays (`200.6 MB`) | **Default** | **40.2 / 179.3** | **225.7 / 1004.9** | **95,463,064** |
  | 36 scalar arrays (`200.6 MB`) | Best | 19.3 / 174.5 | 139.8 / 1035.5 | 95,388,688 |
  | 4 complex arrays (`36.8 MiB`) | Fast | 54.1 / 237.7 | 296.7 / 957.5 | 28,920,266 |
  | 4 complex arrays (`36.8 MiB`) | **Default** | **49.5 / 237.3** | **264.2 / 882.9** | **28,903,557** |
  | 4 complex arrays (`36.8 MiB`) | Best | 16.8 / 267.7 | 128.4 / 991.0 | 28,938,462 |

  - **Host & toolchain:** Intel Core Ultra 5 125H (14 cores / 18 logical CPUs; AVX2, FMA, BMI1/BMI2, AVX-VNNI, F16C; 448 KiB L1d / 14 MiB L2 / 18 MiB L3), 61 GiB RAM, Ubuntu 26.04.1 LTS (Linux `7.0.0-43-generic` `x86_64`), `rustc 1.96.0-nightly` (`--mode pareto` for scalar efforts and `--mode complex` for complex efforts; standalone `--mode prod` Default measures `40.3 / 181.0` 1T and `215.1 / 947.3` Auto). All 40 arrays produce byte-identical streams across `num_threads = 1, 2, 0`.
  - **Automatic thread grain sizing & partial-decode budgeting:** Setting `num_threads = 0` (`Auto`) scales up to `available_parallelism` with a `16,384`-element per-thread grain (`AUTO_ELEMS_PER_THREAD = 16_384`) and keeps chunks below `49,152` elements (`MIN_AUTO_PAR_ELEMS = 49_152`, ~3 tiles) single-threaded to avoid thread-spawn overhead. Partial decoding (`gather_partial_decode_with_threads` and `gather_box_partial_decode_with_threads`) accepts an explicit `num_threads` cap and computes auto-parallelism from exact clipped-tile element counts so `lpcodec-zarrs` (`concurrent_target`) and Zarr-Python v3 never oversubscribe CPU cores.
- Enabling `Threefry-4x32-12` subtractive dithering adds only **`+0.49%` bytes at `0.5σ`** (`5.08x`) and **`+1.52%` at `1.0σ`** (`6.35x`) while whitening error autocorrelation to `~0.00`, eliminating staircase terracing (`29.5% → 0.007%` on ERA5 SST at `float16`-equivalent `±0.125 K`), and avoiding the `2×–3×` worst-case error blowup of user additive dither before `float16`:

![Practical demonstration of LPCodec1 subtractive dithering vs. float16 rounding on ERA5 sea-surface temperature](docs/images/dither_practical_sst.png)

### Comparison Against ZFP, SZ3, SZ (SZ2) & MGARD (Lossless, Error-Bounded & Error Autocorrelation)

See [docs/experiments/error_bounded_codecs.md](docs/experiments/error_bounded_codecs.md) ([error_bounded_codecs.json](docs/experiments/error_bounded_codecs.json)) for the full head-to-head study against **`ZFP 1.0.1`**, **`SZ3 3.4.0`**, **`SZ2 2.1.6.2`**, and **`MGARD 1.7.0`** (`mgard-x` $L^\infty$):

![LPCodec1 vs. ZFP, SZ3, SZ2 & MGARD: Compression Ratio, Rate-Distortion, Error Spectrum & Regional Averaging](docs/images/error_bounded_vs_competitors.png)

| Benchmark / Metric | **`LPCodec1` SubDith** | **`LPCodec1` Undith** | `SZ3 3.4` | `SZ2 2.1` | `MGARD 1.7`* | `ZFP 1.0`* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2D PDE (`e_max = 0.005 K`) — Ratio / RMSE** | `21.9x` / `2.88 mK` | `82.1x` / `2.85 mK` | **`792x`** / `2.16 mK` | `228x` / `0.74 mK` | `50.3x` / `0.59 mK` | `8.3x` / `0.16 mK` |
| **2D PDE — Lag-1 Autocorrelation `AC1`** | **`-0.0008`** | `+0.6450` | `+0.9839` | `+0.7691` | `+0.9709` | `+0.4811` |
| **2D PDE — Low/High Wavenumber PSD** | **`1.00×`** *(white)* | `12.9×` | `2,332×` | `20.4×` | `1,523×` | `5.0×` |
| **2D PDE — `64×64` Basin-Mean Excess** | **`0.94×`** *(1/√M)* | `4.44×` | **`17.98×`** | `3.64×` | **`16.01×`** | **`16.79×`** |
| **2D PDE — Block-Seam `BGER` (`p = 4 / 8`)** | **`1.00 / 1.00`** | `1.01 / 1.02` | `0.88 / 0.90` | **`4.31 / 6.10`** | `1.03` / **`1.27`** | **`2.82`** / `1.98` |
| **`cmip6_ocean_thetao_4d`** (`Abs 0.002 °C`) | **`12.01x`** | **`12.73x`** | `5.44x` | `6.52x` | `1.76x`* | `3.44x`* |
| **`era5_sst_3d`** (canon. `NaN`, `Abs 0.01 K`) | **`24.41x`** | **`72.90x`** | `15.19x` | `21.60x` | `7.63x`* | `5.11x`* |
| **`cris_fs_swir_4d`** (`Abs 0.0021`) | **`8.72x`** | **`8.81x`** | `7.79x` | `7.77x` | `2.42x` | `2.18x` |
| **`jwst_smacs0723_nircam_3d`** (`Abs 0.0005`) | **`7.98x`** | **`8.08x`** | `7.34x` | `7.23x` | `4.43x` | `2.31x` |
| **`era5_mslp_3d`** (`Abs 1.0 Pa` / `Rel 10b`) | **`7.41x` / `12.54x`** | **`7.63x` / `21.28x`** | `5.71x` / `11.06x` | `6.56x` / `20.70x` | `3.33x` / `8.95x` | `2.96x` / — |
| **`cloudnet_lidar_beta_2d`** (`Rel 7b`, 8 dec.) | **`16.46x`** (`0%` viol) | **`17.91x`** (`0%` viol) | *`91.1%` viol* | `12.46x` (`0%` viol) | *`96.3%` viol** | `2.66x`* |
| **`sentinel1_rtc_4d`** (`Rel 5b`, SAR speckle) | **`5.64x`** (`0%` viol) | **`5.62x`** (`0%` viol) | *`99.2%` viol* | `5.46x` (`0%` viol) | N/A | `2.08x` |

*(\*Lossy `ZFP` and `MGARD` destroy raw `NaN` masks, replacing `NaN`s with finite values like `1024.0` or `-4.6×10¹⁶`; starred entries impute `NaN`s before compression. **`LPCodec1` leads all four lossy baselines on 9/9 real `Absolute` datasets and all pointwise `Relative` datasets**, while `float32 + Relative(keepbits=10)` matches `float16 + LPCodec1` within `0.1%` size without `float16`'s `100% +Inf`/`0.0`/subnormal failures.)*

- Full tables and ablation reports: [docs/experiments/](docs/experiments/) (`error_bounded_codecs.md`, `heteroscedastic_seams_and_v2.md`, `multigen_recompression.md`, `lpcodec0_pre_freeze.md`, `lpcodecd_tolerance.md`, `subtractive_dithering.md`, `complex_adapter_baselines.md`, `gap_propagation_passes.md`, `heldout_evaluation.md`).

---

## Quick Start

### Python & Zarr v3

```python
import numpy as np
import zarr
import lpcodec
from lpcodec import Dither, LpcodecCodec, Tolerance

# 1. Lossless NumPy encode / decode (all 12 scalar dtypes + complex64/128)
data = np.linspace(270.0, 310.0, 32 * 64 * 64, dtype=np.float32).reshape(32, 64, 64)
data[0, :8, :8] = np.nan

buf = lpcodec.encode(data, nodata=np.nan)
restored = lpcodec.decode(buf)
assert np.array_equal(restored, data, equal_nan=True)

# 2. Pointwise Relative error (safe drop-in alternative to float16/bfloat16 casting, or for multi-decade/SAR data):
#    Specify via fractional bound (e.g. 0.05%), decibels, or mantissa keepbits (10 = float16 precision without overflow):
rel_buf = lpcodec.encode(
    data,
    nodata=np.nan,
    tolerance=Tolerance.relative_max_error(5e-4),  # or Tolerance.relative_keepbits(10) / Tolerance.relative_db(0.05)
    dither=Dither.auto_with_relative(),            # optional subtractive dither on relative steps
)

# 3. Zarr v3 array with calibrated Absolute / CF-physical / noise-sigma tolerance & partial sub-chunk reads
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

# 4. Reader-side `out_dtype` narrowing & bounded-memory sub-chunk streaming (zero wire/metadata changes):
#    Halves client/GPU RAM (`float32 -> float16` or `bfloat16`) inside L1 scratch without full-chunk f32 buffers:
f16_view = lpcodec.zarr_view(zarr.open_array(store=store, mode="r"), out_dtype="float16", saturate_overflow=True)
sub_f16 = f16_view[4:8, 16:32, 16:32]  # float16 ndarray, fetching ONLY intersecting sub-chunks

#    Or stream decoded sub-chunks for custom reductions / pooling / search in O(batch_tiles) RAM:
for sc in lpcodec.iter_zarr_subchunks(zarr.open_array(store=store, mode="r"), (slice(0, 8), slice(0, 32), slice(0, 32))):
    pass  # `sc.data` (ndarray) + `sc.slices` (window-relative slices)
```

`numcodecs` (`lpcodec.LPCodec`, `codec_id = "lpcodec"`) is also registered automatically via entry points for Zarr v2 and raw buffer pipelines. For heteroscedastic satellite/sensor uncertainty fields (`σ_i` varying pixel-by-pixel) or Matryoshka-graded embedding channels, pass broadcastable `noise_sigma_map` / `max_error_map` to `lpcodec.encode` or `lpcodec.write_zarr` (supporting unsharded and `ShardingCodec` Zarr v3 arrays with `0 B` fill-chunk elision and `dataset_seed` dithering), or configure `Tolerance.per_axis_absolute(axis, max_errors)` directly in `LpcodecCodec` — see [crates/lpcodec-py/README.md](crates/lpcodec-py/README.md) (including `pip install "git+https://github.com/OlliNiemitalo/LPCodec.git#subdirectory=crates/lpcodec-py"` when installing from source).

### Browser / WebAssembly & `zarrita` (`lpcodec-wasm`)

```ts
import * as zarr from "zarrita";
import { registerLpcodec, get, getSubchunkBox, slice } from "lpcodec-wasm/zarrita";

registerLpcodec(zarr.registry);
const arr = await zarr.open(new zarr.FetchStore("https://example.org/data.zarr"), { kind: "array" });
const patch = await get(arr, [4, slice(16, 32), slice(16, 32)]); // array-level HTTP Range sub-chunk read
const box = await getSubchunkBox(arr, [0, 0, 0], [4, 16, 16], [4, 16, 16]); // single-chunk/shard box read
```

### Rust (`lpcodec`)

```rust
use lpcodec::{Dtype, EncodeConfig, NodataValue, decode_array, encode_array};

let shape = [64, 64];
let values: Vec<i16> = (0..(64 * 64)).map(|i| (i % 1000) as i16).collect();
let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

let cfg = EncodeConfig {
    nodata: NodataValue::from_int(Dtype::I16, -9999),
    ..EncodeConfig::default()
};
let (encoded, _stats) = encode_array(&raw, Dtype::I16, &shape, &cfg)?;
let decoded = decode_array(&encoded, shape.iter().product())?;
assert_eq!(decoded.data, raw);
```

### Rust Zarr v3 (`lpcodec-zarrs`)

```rust
use std::sync::Arc;
use lpcodec_zarrs::LpcodecCodec;
use zarrs::array::{ArrayBuilder, FillValue, data_type};
use zarrs::storage::store::MemoryStore;

let store = Arc::new(MemoryStore::new());
let array = ArrayBuilder::new(vec![64, 64], vec![64, 64], data_type::float32(), FillValue::from(f32::NAN))
    .array_to_bytes_codec(Arc::new(LpcodecCodec::default()))
    .build(store.clone(), "/temperature")?;
array.store_metadata()?;
// Auto-discovered on reopen via `"lpcodec"` plugin registration (`Array::open(store, "/temperature")`).
```

### Command-Line (`lpcodec-cli`) & C / C++ (`lpcodec-capi`)

```sh
# Encode, inspect, slice a partial sub-chunk box, and verify from the command line
lpcodec encode temperature.npy -o temperature.lpc --nodata nan --stats
lpcodec inspect temperature.lpc --json
lpcodec decode temperature.lpc -o subset.npy --box 4:8,16:32,16:32
lpcodec verify temperature.lpc --expected temperature.npy
```

For C99 / C++11 applications and native filter plugins, link against `liblpcodec` and include [`crates/lpcodec-capi/include/lpcodec.h`](crates/lpcodec-capi/include/lpcodec.h) (see [crates/lpcodec-capi/README.md](crates/lpcodec-capi/README.md)).

---

## Supported Data Types, Modes & Guarantees

| Capability | Options | Exact Contract |
| :--- | :--- | :--- |
| **Scalar Dtypes** | `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, `f64` | Little-endian C-contiguous; `0D`–`15D` shapes. |
| **Complex Dtypes** | `complex64`, `complex128` (`lpcodec-zarrs`, `lpcodec-py`) | Zero-copy trailing `(..., 2)` `[Re, Im]` component mapping onto `f32`/`f64`. |
| **Missing / Special Data** | `None`, `Bits(raw)`, `FloatNaN`, `exact_special_bits` | `nodata`, `NaN` (including non-canonical payloads), and `±Inf` preserved bit-for-bit across all modes. |
| **Lossless Modes** | `Lossless`, `LosslessUnsignedZero` | Exact bit identity (`LosslessUnsignedZero` canonicalizes `-0.0` to `+0.0`). |
| **Bounded-Error Modes** | `Absolute { max_error }`, `Relative { keepbits }`, `RelativeUnsignedZero`, `relative_max_error`, `relative_db`, `from_cf_physical_error`, `from_scale_offset_error`, `from_noise_sigma`, heteroscedastic `max_error_map` / `noise_sigma_map` | Proved worst-case per-element error bounds in pure integer arithmetic (`\|x_hat[i] - x[i]\| <= max_error[i]`, `\|x_hat - x\| * (2^(p+1) + 1) <= \|x\|`); `0 -> 0` exact when `preserve_zero_in_lossy = true`. |
| **Subtractive Dithering** | `DitherMode::Auto`, `AutoWithRelative`, `Seeded(key)`, `SeededWithRelative(key)`, `None`, `derive_chunk_key(seed, coords)` | `Threefry-4x32-12` RPDF subtractive dithering (`SC_TAG_DITHERED = 0xA6`); zero MSE penalty, zero bound loosening, zero sub-chunk boundary seams. |
| **Reader-Side `out_dtype` & Streaming** | `NearestEven`, `Truncate`, `Stochastic { seed }`, `saturate_overflow`, `nodata_to_nan`, `zarr_view`, `iter_subchunks` | 100% FPU-free per-subchunk `Float->Float`, `Int->Float`, and saturating `Int->Int` casts inside L1/L3 scratch (`<= 16 MiB`), with exact partial-vs-full equivalence. |
| **Effort Presets** | `Effort::Fast` (`GreedyCorr`), `Default` (`GreedyForward`), `Best` (`Exhaustive`) | All presets emit standard `LPCodec1` decoded by the exact same decoder. |

### Practitioner Guide: Scaling/Offset Conventions & Per-(Sub-)Chunk Error Seams

- **Zero-touch scaling & offset recommendations** ([heldout_evaluation.md §5.4](docs/experiments/heldout_evaluation.md#54-zarr-scale_offset-codec-extensionszarrdev-vs-cf-conventions-vs-native-lpcodec1)):
  1. **Floating-point arrays (`float32` / `float64`, including decimal-scaled floats like `dn * 1e-4`):** Leave values untouched and **do not** prepend Zarr `scale_offset`. `LPCodec1`'s built-in FPU-free `DecimalScale` detects decimal steps losslessly (`7.81x` with `0` ULP errors on `noaa_ssh_sla_3d`, vs. `1.33x` and 1-ULP dust if `scale_offset` is applied without integer `cast_value`), and `Tolerance::absolute` / `from_noise_sigma` / `Relative` operate directly in physical units while preserving `NaN`/`±Inf` and subtractive dithering.
  2. **CF-packed integer archives (`x_phys = q * scale_factor + add_offset`):** Keep the stored integers and CF attributes as-is; pass **`Tolerance::from_cf_physical_error(phys_max_error, scale_factor)`** (`add_offset` cancels out, and Verus proves downward-rounded odd `int_step` never overshoots `phys_max_error`).
  3. **Zarr v3 `[scale_offset, cast_value, lpcodec]` pipelines (`q = round((x - offset) * scale)`, where `scale = 1 / scale_factor`):** Use for lossless integer range narrowing (`uint16 [1000..1255] → uint8`) or transparent fixed-point unpacking for non-CF readers, paired with **`Tolerance::from_scale_offset_error(inc_phys_error, scale)`** (accounting for upstream `0.5 / |scale|` integer rounding; note that upstream `cast_value` prevents subtractive dithering across that rounding step). For `int64` timestamps padded by hidden multipliers (`GCD > 1`, `> 2⁵³`), store native **CF §4.4 time units** (`"milliseconds since ..."`).
- **Tolerance choice & per-(sub-)chunk seam behavior** ([heteroscedastic_seams_and_v2.md](docs/experiments/heteroscedastic_seams_and_v2.md)):
  - Under a **uniform chunk-wide tolerance** + subtractive dithering, sub-chunk and Zarr-chunk boundaries are seamless (`Seam BGER ≈ 1.00`).
  - When uncertainty scales multiplicatively with magnitude ($\sigma_i \propto |x_i|$, e.g., lidar backscatter, SAR speckle, multi-decade positive fields), prefer **`Tolerance::Relative` (`keepbits` / `relative_max_error` / `relative_db`) + `AutoWithRelative`** — precision adapts smoothly at *every sample* with zero tile-grid variance steps.
- **Earth foundation-model embeddings (`TESSERA v2`, Matryoshka `float32` cubes)** ([tessera_v2_case_study.md](docs/experiments/tessera_v2_case_study.md)):
  - **Producers & downstream processors vs. pilot evaluation:** For production unordered Earth-embedding releases and secondary recompression pipelines, we advise **both primary data producers and downstream data processors** to keep built-in **`dClimate ADR-031 v2` (`int8 + scale`) / current stores today, wait for `LPCodec2`**, and share operational feedback (chunking, `geoemb:`/`tessera:` conventions, recompression/in-memory budgets, and error bounds) via [GitHub issues/discussions](https://github.com/OlliNiemitalo/LPCodec) to help shape `LPCodec2` (`ADR-031 v2`'s `RMSE = 0.0087` is already fine enough to transcode later without retaining raw `float32`). For pilot evaluations or experimental regional stores today, `LPCodec1` can store a **single Matryoshka-chunked `float32` Zarr v3 array** (`[1, 16, H, W]` chunks, `[1, 1, 64, 64]` sub-chunks, `fill_value=NaN` on water) calibrated to satellite revisit noise (`0.5 σ_obs` or prefix-graded `per_axis_absolute` / `max_error_map` + `DitherMode::Auto`), replacing two-array `int8 + float32 scales` stores across both `100%`-land continental/maritime cubes and coastal cubes at `2.30×–2.75×` smaller size than `dClimate v1.1` (`2.04×–2.51×` vs. `ADR-031 v2`; `40.4–48.4 B/land px` vs. `98.7–111.3 B/px`), `>4,000×` less spatial terracing, and `8.7×–42×` less partial-read I/O while letting memory-bound ML readers narrow on demand via `zarr_view(..., out_dtype="bfloat16")` or `iter_zarr_subchunks`. Secondary processors recompressing published `int8 + scale` archives (`RMSE = 0.0087`) do not need upstream `float32` data—unpacking `q * scale` with **`preserve_zero_in_lossy=False`** matches direct-from-`float32` within `0.1 B/px` and `+0.0015` RMSE across inland and coastal cubes (avoiding mixed `NaN + 0.0f` passthrough overhead on shorelines). Compared against vector quantization (`earth-compress/georvq`, `sk818/tessera-vq`, subspace PQ, and multi-stage RVQ; see [crossover plot](docs/images/tessera_vq_crossover.png)), learned pyramidal `georvq` (`0.05–1.25 B/px` shard payload across 42 progressive rungs on `TESSERA v1.1`, `270 MB` decoder bundle, `21 MB/s` CPU decode, `Recall@10 ≤ 0.45`, `1.97%` terracing, locked to `v1.1` weights) and zero-shot per-tile `tessera-vq` (`0.95–1.07 B/land px` on any version, `>1.7 GB/s` lookup decode, `950×` fewer codebook dot products, `0.14–0.17` `Recall@10`, `41%–44%` Voronoi terracing) serve ultra-low-rate coarse classification/preview, while uniform 128-d `LPCodec1` overtakes 2-stage VQ and subspace PQ at **`10–30 B/px`** and unbounded multi-stage RVQ (`S = 1..68`) at **`38–44 B/px`** (`~0.5 σ_obs`, encoding `57×` faster with `6.5×` tighter max error; `<3 B/px` crossover on `K=16` retrieval using Matryoshka-prefix `LPCodec1`, while exploratory KLT/Zamir–Feder (`13–17 B/px` with white error) and `16×16` anchor water-filling (`~2.5 B/px`, spatially correlated error) prototypes map the theoretical boundary—keeping `LPCodec2` itself seam-free and input-independent white-error (`38.3 / 26.8 / 13.1 B/px` via `PIPE`-style partitioned RLC + composable Zarr `ArrayToArray` `Q_global`).
  - When using **per-subchunk heteroscedastic maps** (`noise_sigma_map` / `max_error_map`, where $\Delta_{\text{tile}} \propto \min_{i \in \text{tile}} \sigma_i$), **always keep subtractive dithering enabled (`DitherMode::Auto`)** (without dithering, incommensurate tile lattices $\Delta_A \neq \Delta_B$ create coherent step edges up to $\frac{1}{2}(\Delta_A + \Delta_B)$ across tile borders) and stay in the noise-calibrated regime **`step_over_sigma <= 0.5..1.0`** so the remaining second-order tile quantization-variance step ($\le +1\%\text{–}4\%$ RMS) stays submerged beneath the true physical sensor noise $\sigma_i$ (panel b below; panel c shows the `LPCodec2` $C^0$ smooth-knot decode-blind per-element prototype):

![Per-(sub-)chunk allowed-error seams and LPCodec2 decode-blind smooth-knot per-element tolerances](docs/images/heteroscedastic_seams_and_v2.png)

- **Multi-generation lossy recompression & `LPCodec-Micro` gateway transcoding** ([multigen_recompression.md](docs/experiments/multigen_recompression.md)):
  - **Undithered (`DitherMode::None`):** Exact mathematical projector ($Q(Q(x)) = Q(x)$) across `IntAbs`, `FloatAbs`, and `FloatRel` — `0` drifted bits across arbitrarily many generations ($G \ge 1$) even if `subchunk_shape` or `Effort` changes.
  - **Subtractive dither (`DitherMode::Auto` vs. `lpcodec.reencode` / `reencode_preserving_dither`):** Naive `decode -> encode` with fresh `Auto` seeds injects a $\sqrt{G}$ RMSE random walk (`MaxErr > e_max` at $G \ge 2$), and even reusing a chunk seed with `subchunk_shape=None` can shift `CorrelationAware` tile shapes at $G = 2$ (e.g., `[1,128,128] → [2,128,64]` on `jwst_smacs0723_nircam_3d`, panel a below). Calling **`lpcodec.reencode(encoded, effort="best")`** (Rust `reencode_preserving_dither`, **deductively proved in Verus to introduce `0` additional error** `spec_decode_array(reencoded@) == Some((dtype, shape, orig_bytes))`) locks `sc_shape`, transcodes each `0xA6` tile's inner quantized lattice directly under `Effort::Best` while keeping its 36-byte `0xA6` header + 128-bit `sc_key` untouched (without even needing `tolerance` or heteroscedastic `noise_sigma_map`!), and preserves `< 36 B` edge remainder tiles losslessly (`EncodeStats.dither_chunk_key` and `ChunkDirectory.subchunk_dither_keys` also expose keys directly).
  - **`LPCodec-Micro` sensor packets at an edge gateway** (panel b below): `LPCodec-Micro` uses undithered odd-step `int_step`. Gateways should either zero-transcode mux packets via `mux_subchunks_to_chunk`, or re-chunk into larger 3D/4D `Effort::Best` Zarr sub-chunks with **`lpcodec.reencode` / `dither="none"`** (`4.13x → 6.15x` on GOES-18 ABI 4D, `2.97x → 6.73x` on OpenNeuro fMRI 4D, **`0` drift**) — never `dither="auto"`, which adds dither on top of undithered MCU quantization (`MaxErr <= 2 * e_max`, `+3 dB` MSE).
- **Encode-time `Tolerance` vs. reader-side `out_dtype` rounding & sub-chunk streaming:**
  - **Why both exist:** Encode-time `Tolerance` (+ `Dither`) reduces **storage & network bytes** while keeping a single canonical archive `data_type` (e.g. `float32` or CF `int16`) in `zarr.json`. Reader-side `out_dtype` (`decode(..., out_dtype=...)`, `lpcodec.zarr_view`, `retrieve_subset_as`, `getSubchunkBox`) reduces **client host/GPU/browser RAM (`2×–4×`)** at read time inside L1/L3 scratch — allowing one canonical `float32` Zarr v3 archive to serve full-precision scientific readers alongside memory-bound PyTorch (`bfloat16`/`float16`) or WebGPU/mobile clients without maintaining duplicate stores.
  - **Which rounding & safety flags to choose:**
    - **`NearestEven` *(default)*:** Lowest per-element MSE; matches IEEE 754 `roundTiesToEven`, `F16C`, and PyTorch `.to(torch.bfloat16)` / `.to(torch.float16)`.
    - **`Stochastic` (`Threefry-4x32-12`):** Exact unbiased $\mathbb{E}[\hat{y} \mid x] = x$; use when narrowing `float32 → bfloat16/float16` *before* spatial/temporal averaging (parcel/polygon pooling, pyramid coarsening) or ML gradient accumulation so half-precision rounding bias cancels at $1/\sqrt{M}$.
    - **`Truncate` & `saturate_overflow=True`:** `Truncate` never rounds magnitudes up; `saturate_overflow=True` clamps finite float overflow (e.g. `> 65,504` in `float16`) to `±MAX_FINITE` while preserving *true* stored `±Inf` and `NaN` sentinels.
    - **`nodata_to_nan=True` & `bfloat16_as_uint16=True`:** `nodata_to_nan=True` maps integer fill sentinels (e.g. `int16` `-9999`) directly to `NaN` during `Int → Float` decode; `bfloat16_as_uint16=True` emits raw `uint16` `BF16` words (`torch.from_numpy(u16).view(torch.bfloat16)`) without requiring `ml-dtypes`.
  - **Dense `zarr_view` vs. bounded-memory sub-chunk streaming (`iter_subchunks` / `iter_zarr_subchunks`):** Use `zarr_view(arr, out_dtype=...)` (like `h5py`'s `dset.astype(...)`, compatible with `xarray` and `dask.array.from_array`) when slicing dense arrays in a narrower dtype; use `iter_subchunks` / `iter_zarr_subchunks` / `decode_chunk_subchunks*_with` / `iterSubchunkBox` when running caller-side streaming kernels — custom quantization (`FP8`, `int4`), spatial pooling, or dot-product search (`tile @ query`) — in bounded `O(batch_tiles)` RAM without materializing the full chunk.

![Multi-generation lossy recompression and LPCodec-Micro gateway transcoding](docs/images/multigen_recompression.png)

---

## How It Works

```text
ND Chunk ──▶ Sub-chunk Tiling + Byte-Length Directory
                │
                ▼
         Mask & Value Mapping (nodata / dominant-bg / int_step / float transforms / Threefry dither)
                │
                ▼
         Sequential ND Cascade (Anchor + Delta + Q4 AR(2) on anchors; AR(2) / cross-channel gains on residuals)
                │
                ▼
         Entropy Coding (SparseZero or 1-bit Subexp(k) / Rice(k)+Esc16 via DualEntropyHist) ──▶ RAW Fallback
```

- **Bit-exact wire specification:** [docs/lpcodec1_spec.md](docs/lpcodec1_spec.md)
- **Pipeline design & bit-optimal $k$ convexity proof:** [docs/design.md](docs/design.md)
- **Zarr v3 / `numcodecs` identifiers:** `"lpcodec"` (URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`).

---

## Formal Verification & Trust Model

`crates/lpcodec` is deductively verified with [Verus](https://github.com/verus-lang/verus) (`3,243 verified, 0 errors`):

- **Decoder safety, soundness, completeness & reader-side `out_dtype` casting:** All public decoder, partial-decode, single-tile streaming, and reader-side `out_dtype` entry points (`decode_array*`, `decode_array_as*`, `gather_partial_decode*`, `gather_box_partial_decode*`, `ChunkDirectory::decode_tile_as_le`, `decode_box_slot_overlap_as_le`, and `cast_raw_element`) verify with empty `requires` against the pure FPU-free `spec_decode_array` / `spec_decode_array_as` specifications (enforcing canonical framing, caller `max_elements`, Rust `isize::MAX` layout guards, exact partial-vs-full equivalence even under per-subchunk `Threefry-4x32-12` stochastic rounding, and cross-thread byte identity).
- **Encoder totality, accuracy, coset-dither integrity & zero-drift re-encoding:** `encode_array`, `encode_array_heteroscedastic*`, `encode_array_noise_sigma_map*`, and `encode_array_with_subchunk_dither` are proved across all tolerance variants (`data.len() < u32::MAX`), satisfy the worst-case byte bound, compose unconditionally with `decode_array` in lossless mode, guarantee that active subtractive dithering never silently falls back to undithered lossy quantization (`audit_e2e_dither_no_undithered_fallback`), produce 100% byte-identical output across thread counts, and isolate all floating-point OLS/heuristic hints; `reencode_preserving_dither` is deductively proved total (`valid_reencode_input`) and guaranteed to introduce **exact zero additional error** (`spec_decode_array(reencoded@, num_elems) == Some((dtype, shape, orig_bytes))`).
- **Automated CI audits:** CI verifies the Verus SMT report (exact item count, 16 independent `theorem_audit` sentinels, and all 52 public entry points), runs a static TCB/loophole scanner (`verification_harness_audit.rs`), checks a pure-integer `U256`/`U512` rational certificate for `relative_db`, and decodes pinned `LPCodec1` golden wire fixtures.
- **Verified core vs. unverified adapters & MCU encoders:** Only **`crates/lpcodec` is deductively verified in Verus**. Ecosystem bindings (`lpcodec-zarrs`, `lpcodec-py`, `lpcodec-wasm`, `lpcodec-cli`, and `lpcodec-capi`) delegate all bitstream encoding, decoding, and partial-decode gathering to `crates/lpcodec` while keeping Zarr JSON metadata, endianness/striding, `.npy` framing, `complex64`/`128` `(..., 2)` reshaping, and C FFI pointer checks outside Verus. Likewise, `lpcodec-micro` (`#![no_std]` Rust) and `lpcodec_micro.h` (C99) are independent unverified 32-bit MCU encoders whose outputs are decoded by verified `lpcodec` and tested in CI via a 648-case `gcc -fsanitize=undefined` matrix alongside 3-way `zarrs` $\leftrightarrow$ `zarr-python` $\leftrightarrow$ `zarrita` and CLI interop suites.

See [docs/verification.md](docs/verification.md) for the complete proof inventory and component-by-component trust boundary.

```sh
# Reproduce Verus formal verification & SMT sentinel audit (requires cargo-verus in PATH)
cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
  -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
python3 scripts/verify_verus_report.py /tmp/verus-report.json
```

---

## Iterative Optimization Protocol

`LPCodec1` already incorporates substantial proof-gated optimizations — safe-Rust multithreading (`par::run`) wired into `lpcodec-zarrs` (`concurrent_target`) and `lpcodec-py` (GIL-released `num_threads`, zero-copy `memoryview` encode + `PyByteArray` decode), parallel row-slab tile scatter without upfront full-array zero-fill, verified axis-aligned box partial decoding (`plan_box_partial_decode` / `gather_box_partial_decode_with_threads`), zero-transpose order candidate scoring with sample-tile reuse, 64-bit bit-buffer I/O with outlined cold paths, fused `Subexp`/`Rice+Esc16` encode/decode and single-pass `DualEntropyHist` histogramming, register-resident 2-wide `f64` OLS (`cvtdq2pd`/`divpd`), fused multi-candidate SIMD bit-cost evaluators, Verus-verified branchless `i32`/`i64` 4-lane cascade kernels, unit-stride loop-interchanged cascades, row-batched ND permutation/scatter-gather, and 16-wide vectorizable `Threefry-4x32-12`. Further optimization rounds follow this strict proof-gated loop so throughput and parallelism can keep advancing without wire drift, silent accuracy regressions, or stale benchmark visuals:

### Hard Invariants ("The Ratchet")
1. **Frozen `LPCodec1` wire format:** Never change `b"LPCodec1"` framing or `spec_decode_array` semantics ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md)); pinned golden wire fixtures in `verification_harness_audit.rs` must pass byte-for-byte.
2. **Zero-loophole Verus & FPU-free TCB:** Every change in `crates/lpcodec` must verify cleanly (`0 errors`, zero `unsafe`/`assume`/`admit`/`uninterp`, zero decoder-logic `external_body` beyond the pinned safe-Rust `par::run` dispatcher with verified serial fallback).
3. **Cross-thread determinism & bounded scratch:** Encoded and decoded outputs must be 100% byte-identical across `num_threads` (`1`, `2`, `0`). Parallel paths must bound live transient scratch memory to $O(\text{threads} \cdot n_{\text{tile}})$ (never $`O(\text{num\_tiles} \cdot n_{\text{tile}})`$), honor minimum grain sizes on small chunks, and avoid nested $O(P^2)$ thread oversubscription in `lpcodec-zarrs` and Python `zarr` v3.
4. **Held-out dataset isolation:** Profile and benchmark **exclusively** on the 40-array development corpus ([scripts/download_samples.py](scripts/download_samples.py)); never fetch, inspect, or tune against held-out publication datasets.

### Step-by-Step Iteration Loop
1. **Uncontended baseline & host/OS specs:** Before editing, record the machine/OS/toolchain specs (CPU model, core/thread count, ISA flags, cache sizes, RAM, OS/kernel, `rustc` version, and target CPU/build profile — printed at startup by `lpcodec-bench`) alongside single-threaded (`--threads 1`) and multi-threaded (`--threads 0`) MB/s and exact byte counts on an idle machine (`cargo run --release -p lpcodec-bench -- --mode prod --threads 1`, `--threads 0`, `--mode complex --threads 1`, `--mode complex --threads 0`). Never run throughput timings concurrently with builds, tests, or Verus.
2. **Fast, targeted profiling & disassembly:** Avoid running external baselines (`zstd`, `pco`), `lpcodec-lab`, or all 40 datasets under instrumentation. Instead, build into a dedicated profiling target directory with line-table debug info (`RUSTFLAGS="-C debuginfo=1" cargo build --release -p lpcodec-bench --target-dir target/prof`) and use `--mode profile`, which executes **only** `LPCodec1` `Effort::Default` encode + decode on selected datasets:
   - **Instruction-level profiling (`valgrind` / Callgrind):** Run on a compact, diverse ~15 MB subset (e.g., 16-bit integer, 32-bit float, 64-bit decimal float, and `nodata`/mask-heavy arrays — ~20 s total under Callgrind):
     ```sh
     valgrind --tool=callgrind --callgrind-out-file=tmp/callgrind.out \
       target/prof/release/lpcodec-bench --mode profile --threads 1 \
       --only sentinel2_l2a_4d,openneuro_fmri_bold_4d,noaa_ssh_sla_3d,cmip6_ocean_thetao_bitround_4d
     callgrind_annotate --inclusive=no --auto=yes tmp/callgrind.out | head -n 80
     ```
     Callgrind provides deterministic instruction counts (`Ir`) and line-level attribution even on hosts where `kernel.perf_event_paranoid` restricts hardware `perf` counters.
   - **Disassembly & vectorization inspection (`objdump`, `cargo-show-asm`, LLVM remarks):** Inspect generated code for hot kernels with `objdump -d --demangle target/prof/release/lpcodec-bench` or `cargo asm -p lpcodec --lib <symbol>` (from `cargo-show-asm`) to confirm packed SIMD instructions (`paddd`/`psubd`/`divpd`/`cvtdq2pd`), hot-path inlining (`#[inline(always)]` + `#[cold] #[inline(never)]` slow-path outlining), and absence of per-element bounds checks inside inner loops. Use `RUSTFLAGS="-C remark=loop-vectorize"` when diagnosing missed auto-vectorization.
3. **Implement & prove equivalence:** Specialize hot paths (unit-stride loop order, auto-vectorizable `i32`/`i64`/`f64` multi-lane blocks, fused multi-candidate bit-cost evaluation, branchless valid-suffix loops, lazy bit-buffer refills, hoisted slice bounds / `vstd::slice::slice_subrange`) and prove exact observational equivalence to the reference specs inside `verus!`.
4. **Self-audit fast paths & heuristic symmetry:** Confirm that fast-path guards actually fire on real pipeline states (e.g., per-block validity on anchor-peeled `diff_layers`, `inner == 1` / `tail_len == 1` fibers, `width <= 25` / `width <= 57` modular AR(2) bounds) and that candidate pass/entropy pricing remains symmetric across modes (`0.00%` unintended compression regression; update `EXPECTED_VERIFIED_COUNT` in [scripts/verify_verus_report.py](scripts/verify_verus_report.py) when adding lemmas).
5. **Run all verification, lint & interop gates:**
   ```sh
   cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
     -- --triggers-mode silent --time --output-json > tmp/verus-report.json
   python3 scripts/verify_verus_report.py tmp/verus-report.json
   cargo test --workspace
   cargo clippy --manifest-path crates/lpcodec-zarrs/Cargo.toml --no-deps --all-targets -- -D warnings
   cargo clippy --manifest-path crates/lpcodec-py/Cargo.toml --no-deps --all-targets -- -D warnings
   VIRTUAL_ENV="$PWD/tmp/pyvenv" tmp/pyvenv/bin/maturin develop --manifest-path crates/lpcodec-py/Cargo.toml
   tmp/pyvenv/bin/pytest -v crates/lpcodec-py/tests
   ```
6. **Refresh MB/s benchmark data, host specs, image assets & docs:** Whenever encode/decode MB/s or compression ratios shift materially, update every checked-in data and image asset in the **same** iteration:
   - Regenerate [docs/experiments/pareto_results.json](docs/experiments/pareto_results.json) via `cargo run --release -p lpcodec-bench -- --mode pareto` (capturing `1T` + `MT` frontier points, feature ladder, and leave-one-out speed/ratio impacts) alongside `--mode prod` and `--mode complex`.
   - Re-render all MB/s charts via `tmp/pyvenv/bin/python scripts/plot_pareto.py` — updating [docs/images/pareto/pareto_vs_baselines.png](docs/images/pareto/pareto_vs_baselines.png), [docs/images/pareto/pareto_ablations.png](docs/images/pareto/pareto_ablations.png), and [docs/images/pareto/feature_loo_tradeoffs.png](docs/images/pareto/feature_loo_tradeoffs.png) — and **visually inspect every PNG** to adjust annotation offsets or axis limits if shifted MB/s points cause label collisions.
   - Update the current-commit throughput table and machine/OS specs in the [development benchmark snapshot](#development-corpus-snapshot-40-arrays-228-mib-including-bounded-error--complex) (without retaining redundant historical "before" columns); link to it from [AGENTS.md](AGENTS.md) rather than copying timings. Keep Verus counts in sync with [docs/verification.md](docs/verification.md).

---

## Repository Layout & Building from Source

| Path | Description |
| :--- | :--- |
| [crates/lpcodec](crates/lpcodec) | Formally verified, zero-dependency Rust core implementing frozen `LPCodec1`. |
| [crates/lpcodec-zarrs](crates/lpcodec-zarrs) | Zarr v3 (`zarrs`) `ArrayToBytes` + sub-chunk `ArrayPartialDecoderTraits` plugin (`"lpcodec"`). |
| [crates/lpcodec-py](crates/lpcodec-py) | Zero-`unsafe` PyO3 (`abi3-py311`) bindings for NumPy, `numcodecs`, and Zarr-Python v3. |
| [crates/lpcodec-wasm](crates/lpcodec-wasm) | Zero-dependency WebAssembly (`wasm32-unknown-unknown`) package + [`zarrita`](crates/lpcodec-wasm/README.md) Zarr v3 browser codec & HTTP range sub-chunk reader. |
| [crates/lpcodec-cli](crates/lpcodec-cli) | Zero-`unsafe`, zero-dependency `lpcodec` CLI (`encode`, `decode --box`, `inspect`, `verify`). |
| [crates/lpcodec-capi](crates/lpcodec-capi) | Panic-safe C99 / C++11 C-ABI library (`liblpcodec` + [`include/lpcodec.h`](crates/lpcodec-capi/include/lpcodec.h)). |
| [crates/lpcodec-micro](crates/lpcodec-micro) | `#![no_std]`, zero-FPU, zero-heap `LPCodec1` encoder + C99 single-header ([`lpcodec_micro.h`](crates/lpcodec-micro/include/lpcodec_micro.h)) & Zarr v3 chunk muxer for 32-bit RISC-V MCUs (ESP32-C6 / `RV32IMAC`). |
| [crates/lpcodec-lab](crates/lpcodec-lab) | `publish = false` snapshot of the parameterized `LPCodec0` research & ablation engine. |
| [crates/lpcodec-bench](crates/lpcodec-bench) | Benchmark & ablation CLI across the 40-dataset development corpus and `bench_micro` sensor streams. |
| [paper/](paper) | `aiXiv` research paper source ([main.tex](paper/main.tex)), compiled PDF ([main.pdf](paper/main.pdf)), metadata ([metadata.json](paper/metadata.json)), and vector figures. |
| [docs/](docs) | Wire spec ([lpcodec1_spec.md](docs/lpcodec1_spec.md)), design ([design.md](docs/design.md)), verification ([verification.md](docs/verification.md)), corpus tour ([sample_datasets.md](docs/sample_datasets.md)), and experiment archives. |
| [scripts/](scripts) | Corpus downloader/verifier ([download_samples.py](scripts/download_samples.py)), Verus report auditor ([verify_verus_report.py](scripts/verify_verus_report.py)), version sync checker ([check_release_versions.py](scripts/check_release_versions.py)), and plotting scripts. |

```sh
# Run Rust workspace tests (includes TCB loophole audit & pinned LPCodec1 golden wire fixtures)
cargo test --workspace

# Build and test Python, numcodecs, Zarr v3, and Rust zarrs <-> Python zarr interop
VIRTUAL_ENV="$PWD/tmp/pyvenv" tmp/pyvenv/bin/maturin develop --manifest-path crates/lpcodec-py/Cargo.toml
tmp/pyvenv/bin/pytest -v crates/lpcodec-py/tests

# Download the 40-dataset development corpus and run benchmarks (see docs/sample_datasets.md)
python3 scripts/download_samples.py
cargo run --release -p lpcodec-bench -- --mode prod
```

---

## Provenance & License

- Derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac).
- Bounded signed subexponential coding follows P. G. Howard and J. S. Vitter, *"Fast Progressive Lossless Image Compression"*, Proc. IS&T/SPIE Vol. 2186 (1994).
- Counter-based pseudorandom subtractive dithering uses `Threefry-4x32-12` (J. K. Salmon et al., *SC '11*, 2011).
- Benchmark dataset provenance and third-party license attributions (including Copernicus C3S/Sentinel, ESA WorldCover CC BY 4.0, GWOSC LIGO, OpenNeuro, Janelia, Umbra, and Xiph.org) are documented in [docs/sample_datasets.md §7](docs/sample_datasets.md#7-upstream-provenance--license-attributions) and [docs/experiments/heldout_evaluation.md §7](docs/experiments/heldout_evaluation.md#7-dataset-provenance--license-attributions).
- Repository code, proofs, and documentation are dedicated to the public domain under **CC0 1.0 Universal** (see [LICENSE](LICENSE)).
