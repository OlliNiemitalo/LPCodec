# LPCodec (`lpcodec2` Development Branch)

**LPCodec** is a multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data — targeting lossless compression, evidence-grade accuracy-bounded compression with subtractive dithering, edge sensor streaming, and native Rust/Python/WebAssembly/C99 Zarr v3 integration backed by a floating-point-unit-free (FPU-free), deductively verified decoder.

> [!IMPORTANT]
> **Active Development Format (`"LPCodecD"`):**
> - This branch (`lpcodec2`) develops the living pre-freeze format identified on the wire as **`"LPCodecD"`** (`b"LPCodecD"`, Zarr v3 / Python development codec ID `"lpcodec-dev"`).
> - The next frozen format identifier is **strictly reserved** and will **not** be used in bitstreams or APIs until the specification freezes and passes full deductive Verus verification.
> - At format freeze, **`LPCodec1` (`b"LPCodec1"`) format support will be deprecated and removed** from the implementation. For an evaluation-only implementation supporting `LPCodec1` (not for production storage), see the final `LPCodec1` commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `main` (release tag [`v0.5.0`](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0)).

---

## Core Design Goals & Statistical Guarantees

1. **Multi-dimensional predictive compression (`0D`–`15D`):**
   Byte-aligned L1-sized N-D sub-chunks indexed by a compact byte-length directory, correlation-aware sub-chunk shaping and axis ordering, differentiate-at-most-once stabilized `Q4` `AR(2)` cascades with division-free 1-lag Levinson–Durbin boundary startup, inter-band reference prediction, adaptive `NaN` / `±Inf` / `nodata` and background masks, binary-`GCD` integer scaling, nominal `Palette` / causal neighbor-match coding, and single-pass `Subexp(k)` / `Rice(k)+Esc16` entropy coding (`DualEntropyHist`).
2. **Evidence-grade lossy error integrity (input-independent white error):**
   Under accuracy-bounded compression with chunk-global **`Threefry-4x32-12` subtractive rectangular-dither quantization (`ECDQ`)** and closed-loop dither-conditioned prediction:
   - **Deterministic worst-case bound:** $|\hat{x}_i - x_i| \le e_{\max,i}$ holds on every valid finite sample across all PRNG draws.
   - **Zero signal correlation & zero bias:** $\mathbb{E}[g(\mathbf{X})\,(\hat{X}_i - X_i)] = 0$ for every linear or nonlinear function $g(\mathbf{X})$ of the source (avoiding the systematic peak damping and low-SNR shrinkage of centroid/Wiener/VQ codecs).
   - **Zero spatial/temporal autocorrelation & $1/\sqrt{M}$ regional averaging:** Reconstruction errors are mutually uncorrelated across space, time, and channels, eliminating plateau terracing and sub-chunk boundary gradient seams while preserving $1/\sqrt{M}$ noise reduction under parcel, basin, and temporal pooling.
3. **Asymmetric FPU policy & deductive formal verification (Verus):**
   The wire specification (`spec_decode`), decoder, recursive predictor state, and accuracy-bound checks are **100% integer-only** (immune to host FPU control-register state, `libm` ULP drift, and `NaN` payload non-determinism, and directly verifiable in Verus/Z3 with zero `unsafe`, `assume`, or `admit`), while workstation/cloud encoder heuristics freely use hardware `f64` SIMD behind verified integer sanitizers.
4. **Random-access partial reads, bounded-memory streaming & reader-side `out_dtype` casts:**
   Byte-addressed sub-chunks support HTTP `Range` box/coordinate reads, `O(batch_tiles)` streaming visitors, chunk-global zero-drift re-tiling across arbitrary `subchunk_shape` and `dim_order`, and FPU-free reader-side narrowing/promotion (`NearestEven`, `Truncate`, and `Threefry` `Stochastic` rounding).

---

## Development Corpus (`56` Arrays, `471.7 MB` / `449.9 MiB`, 8 Domains)

All `LPCodecD` empirical research, ablation benchmarking, and profiling on `lpcodec2` run over the checksum-verified **56-array (`32`-group, 1D–5D) development corpus** in [scripts/download_samples.py](scripts/download_samples.py) ([docs/sample_datasets.md](docs/sample_datasets.md)) — uniting the 40-array v1 development suite with all 16 primary arrays from `LPCodec1`'s former holdout set (`hsi_indian_pines_3d`, `hsi_salinas_3d`, `hsi_paviau_3d`, `silesia_mr_3d`, `silesia_xray_2d`, `era5_mslp_3d`, `era5_u10_wind_3d`, `era5_precip_6hr_3d`, `era5_sst_3d`, `pco_airq_*_1d`, `xiph_ed_audio_*`, and `esa_worldcover_2d`). A separate, strictly untouched held-out benchmark will be assembled only for post-freeze evaluation.

| Domain (`--domain`) | Arrays | Uncompressed Size | Representative Modalities & Dtypes |
| :--- | ---: | ---: | :--- |
| `eo` | 27 | `277.8 MB` | 1D–5D altimetry, Cloudnet lidar/radar, GOES-18 ABI, AVIRIS/ROSIS/CrIS HSI, TROPOMI, CMIP6, ERA5, WeatherBench2, Umbra SAR SLC (`c64`), ESA WorldCover (`u8`) |
| `medical` | 6 | `65.0 MB` | OpenNeuro 3D T1w & 4D fMRI (`i16`), Silesia 3D MRI & 2D X-ray (`u16`), 3D breast k-space (`c128`) & 7T T2\*w (`c64`) |
| `astrophysics` | 7 | `47.4 MB` | LIGO `GW150914` (`f64`), WMAP HEALPix (`f32`), CHIME/FRB (`f64`), JWST NIRCam & MIRI IFU (`f32`), SDO/HMI (`f32`), ALMA MSv4 (`c64`) |
| `sits` | 6 | `32.0 MB` | 4D Sentinel-2 L2A (`u16`), NASA HLS S30 ARD/SITS (`i16`) & Fmask (`u8`), Sentinel-1 RTC SAR (`f32`) |
| `audio` | 2 | `17.3 MB` | Xiph.org *Elephants Dream* 48 kHz 16-bit stereo (`2D`) & mono (`1D`) PCM (`i16`) |
| `tabular` | 4 | `16.5 MB` | 1D Plantower PMS5003 / Kafka Parquet timestamps (`i64`, `GCD = 10³ / 10⁶`) & particulate counts (`i16`) |
| `embeddings` | 2 | `9.7 MB` | 4D TESSERA 9-year 128-D Earth embeddings (`i8`) & 3D pixel scales (`f32`) |
| `microscopy` | 2 | `6.0 MB` | 3D Janelia FIB-SEM volume EM (`u8`) & 4D Allen Cell 2-channel confocal (`u16`) |
| **Total (`52` scalar + `4` complex)** | **56** | **`471.7 MB` (`449.9 MiB`)** | **`i8`, `u8`, `i16`, `u16`, `i32`, `i64`, `f32`, `f64`, `complex64`, `complex128`** |

```sh
# List all 32 dataset groups, download into ./tmp/sample_data/, and verify SHA-256 checksums
python3 scripts/download_samples.py --list
python3 scripts/download_samples.py
python3 scripts/download_samples.py --verify
```

---

## Workspace Layout & Development Commands

During Phase-1 exploration on `lpcodec2`, **`crates/lpcodec-lab`** implements the living **`LPCodecD`** (`b"LPCodecD"`) engine, while **`crates/lpcodec`** temporarily retains the verified `LPCodec1` baseline as a byte- and throughput-exact reference anchor for `lpcodec-bench` until `LPCodecD` converges and moves into `crates/lpcodec`.

| Path | Role on `lpcodec2` |
| :--- | :--- |
| [crates/lpcodec-lab](crates/lpcodec-lab) | Living **`LPCodecD`** (`b"LPCodecD"`) development & ablation engine (`publish = false`). |
| [crates/lpcodec-bench](crates/lpcodec-bench) | Benchmark & ablation CLI across the 56-array development corpus (`LPCodecD` vs. `LPCodec1` & external baselines). |
| [crates/lpcodec](crates/lpcodec) | Core zero-dependency crate (temporarily holding the `LPCodec1` baseline; target for verified v2 at freeze). |
| [crates/lpcodec-zarrs](crates/lpcodec-zarrs) | Rust `zarrs` Zarr v3 `ArrayToBytes` & sub-chunk partial-decode adapter. |
| [crates/lpcodec-py](crates/lpcodec-py) | Zero-`unsafe` PyO3 (`abi3-py311`) bindings for NumPy, `numcodecs`, and Zarr-Python v3. |
| [crates/lpcodec-wasm](crates/lpcodec-wasm) | Zero-dependency `wasm32-unknown-unknown` package & `zarrita.js` Zarr v3 browser adapter. |
| [crates/lpcodec-cli](crates/lpcodec-cli) & [crates/lpcodec-capi](crates/lpcodec-capi) | Standalone `lpcodec` CLI & panic-safe C99/C++11 FFI (`liblpcodec` + `include/lpcodec.h`). |
| [crates/lpcodec-micro](crates/lpcodec-micro) | `#![no_std]`, zero-FPU, zero-heap Rust & single-header C99 encoder for 32-bit `RV32IMAC` sensor nodes. |
| [docs/](docs) | Architectural guidance ([lpcodec2_guidance.md](docs/lpcodec2_guidance.md)), pipeline overview ([design.md](docs/design.md)), 56-array corpus tour ([sample_datasets.md](docs/sample_datasets.md)), and experiment archives. |
| [paper/](paper) | Standalone from-scratch technical paper draft ([main.tex](paper/main.tex), [main.pdf](paper/main.pdf), [metadata.json](paper/metadata.json), [CHANGELOG.md](paper/CHANGELOG.md)). |
| [AGENTS.md](AGENTS.md) | Mathematical invariants, naming rules, verification architecture, and research guardrails for contributors and agents. |

```sh
# Run workspace tests & version checks
python3 scripts/check_release_versions.py
cargo test --workspace --locked

# Run LPCodecD vs. LPCodec1 & external baselines on the 56-array development corpus
cargo run --release -p lpcodec-bench -- --mode prod
cargo run --release -p lpcodec-bench -- --mode lp2

# Compile and audit the standalone paper draft
./scripts/build-paper
python3 scripts/check-paper
```

---

## Documentation & Standalone Paper

- **Architectural & Research Guidance:** [docs/lpcodec2_guidance.md](docs/lpcodec2_guidance.md)
- **Pipeline & Mathematical Overview:** [docs/design.md](docs/design.md)
- **56-Array Development Corpus Reference:** [docs/sample_datasets.md](docs/sample_datasets.md)
- **Standalone Paper Draft:** [paper/main.tex](paper/main.tex) ([paper/CHANGELOG.md](paper/CHANGELOG.md)) — authored from scratch on `lpcodec2` as a self-contained work with zero exposition dependencies on the earlier `LPCodec1` paper (`aixiv.261209.000004 v1.7`).

---

## Provenance & License

- Derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac); bounded signed subexponential coding follows P. G. Howard and J. S. Vitter, *Proc. IS&T/SPIE Vol. 2186* (1994); counter-based subtractive dithering uses `Threefry-4x32-12` (J. K. Salmon et al., *SC '11*, 2011).
- Benchmark dataset provenance and third-party license attributions are documented in [docs/sample_datasets.md](docs/sample_datasets.md).
- Repository code, proofs, and documentation are dedicated to the public domain under **CC0 1.0 Universal** ([LICENSE](LICENSE)).
