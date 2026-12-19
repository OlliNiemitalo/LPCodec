# LPCodec (`lpcodec2` Development Branch)

**LPCodec** is a compressor and decompressor (codec) for multi-dimensional numerical arrays — from 1D sensor time series and 2D images up to 3D, 4D, and 5D scientific data cubes stored in chunked formats such as [Zarr v3](https://zarr.dev/) or NumPy. It is designed for multidisciplinary scientific and engineering data across Earth observation, weather and climate modeling, oceanography, astronomy, medical and biological imaging, audio/telemetry streams, and machine-learning representations.

LPCodec supports both **exact lossless compression** (recovering every bit of the original integers or IEEE 754 floating-point numbers) and **error-bounded lossy compression**, where every reconstructed value is guaranteed to stay within a user-specified accuracy tolerance while the compression error behaves like clean, independent measurement noise rather than artificial smoothing or blocky artifacts.

> [!IMPORTANT]
> **Active Development Status (`"LPCodecD"`):**
> - This branch (`lpcodec2`) develops the living, in-development wire format identified by the 8-byte header **`"LPCodecD"`** (`b"LPCodecD"`, experimental Zarr v3 / Python codec name `"lpcodec-dev"`).
> - The final next-generation format name is **reserved** and will **not** be used in files or APIs until the format specification is frozen and its implementation is mathematically verified.
> - At format freeze, support for the earlier **`LPCodec1` (`b"LPCodec1"`)** format will be deprecated and removed. If you need an implementation of `LPCodec1` for evaluation or benchmarking (not recommended for production storage), use the final `LPCodec1` commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) on `main` (release [`v0.5.0`](https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0)).

---

## Core Design Principles

![LPCodec 1D lossless and closed-loop subtractively dithered lossy signal flow](docs/images/lpcodec_signal_flow.png)

1. **Multi-dimensional prediction with fast partial reads (`0D`–`15D`):**
   Cloud storage chunks are often megabytes in size, which is convenient for object storage but too coarse when a user only needs a small geographic region, time window, or subset of wavelengths. LPCodec divides each chunk into small, independently addressable multi-dimensional tiles (*sub-chunks*, typically a few kilobytes each) listed in a compact byte-length directory. Within each tile, values are predicted from nearby neighbors along space, time, and spectral bands—taking differences at most once along each path so random measurement noise is not amplified—and only the small remaining prediction errors are stored using compact variable-length bit codes. Missing values (`NaN` or fill values), constant backgrounds, unordered categorical labels (such as land-cover class maps), and integer columns scaled by a constant factor (such as millisecond timestamps stored as nanoseconds) are handled directly without external lookup tables.

2. **Honest, unbiased errors in lossy mode (subtractive dithering):**
   Scientific arrays are rarely just viewed as pictures: downstream workflows take spatial or temporal derivatives (for example, computing ocean currents from sea-surface height), average over fields, river basins, or multi-year stacks to extract faint signals (relying on independent errors shrinking as $1/\sqrt{M}$ across $M$ samples), and search for subtle anomalies. Many lossy compressors minimize average squared error by smoothing noisy regions toward a model or snapping groups of values to a fixed table of patterns; that damps real peaks, correlates errors with the signal and across neighboring pixels, and creates step artifacts at tile boundaries.
   LPCodec instead uses **subtractive dithering**: before rounding each value to a coarser step, the encoder adds a tiny, reproducible pseudorandom offset between minus half a step and plus half a step, and the decoder subtracts that exact same offset back out. Because both encoder and decoder know the offset sequence, prediction and bit coding take it into account so no storage space is wasted on artificial noise, while Reconstruction satisfies four simultaneous guarantees:
   - **Strict per-sample bound:** Every valid finite sample satisfies $|\hat{x}_i - x_i| \le e_{\max,i}$ deterministically.
   - **Zero bias and zero correlation with the signal:** Faint features and sharp peaks are neither damped nor distorted on average.
   - **Uncorrelated ("white") error across space, time, and channels:** Errors at neighboring points are statistically independent, eliminating flat stair-step plateaus (*terracing*) and preserving $1/\sqrt{M}$ error reduction when averaging over any region.
   - **Seamless tile boundaries:** Indexing the random offsets by global position within the chunk eliminates noise jumps at tile edges and allows compressed chunks to be re-tiled later without adding further lossy error.

3. **Bit-identical decoding everywhere & machine-checked correctness proofs:**
   Hardware floating-point instructions can round slightly differently depending on CPU settings, operating-system math libraries, or calling threads, and small low-power sensor microcontrollers often lack floating-point hardware altogether. LPCodec's file format, predictor, and decoder therefore use **only exact integer arithmetic**, guaranteeing bit-for-bit identical output across servers, laptops, web browsers, and embedded devices. At format freeze, the core Rust crate is proved correct for **all possible inputs** (not merely tested on sample files) using [Verus](https://github.com/verus-lang/verus), an automated mathematical verification tool that checks memory safety, absence of crashes or integer overflows on corrupted files, lossless round-trip exactness, and lossy error bounds. Meanwhile, workstation and cloud encoders remain free to use fast hardware floating-point calculations when choosing compression settings, because every setting is checked by verified integer bounds before data is written.

4. **Streaming and on-the-fly number-format conversion:**
   Readers can fetch and decode only the tiles overlapping a query (for example, via HTTP byte-range requests from object storage), process tiles one by one in a few kilobytes of memory, and optionally convert values during decoding into smaller number formats (such as 16-bit floating-point numbers for machine-learning accelerators, with optional unbiased randomized rounding) without storing duplicate copies of an archive.

---

## Development Dataset Corpus (`65` Arrays, `509.1 MB`, 8 Domains + Standard-Error & Matryoshka Maps)

All algorithm design, tuning, and speed benchmarking on `lpcodec2` use an open, checksum-verified **65-array development corpus** (`509.1 MB` / `485.5 MiB` across 1D–5D integer, real floating-point, and complex floating-point arrays, paired with `29` per-sample, per-band, or Matryoshka-weighted standard-error arrays under `sigma/`) managed by [scripts/download_samples.py](scripts/download_samples.py) and documented in [docs/sample_datasets.md](docs/sample_datasets.md). Seventeen datasets carry official per-sample or in-file instrument standard errors ($\sigma$), two **TESSERA v2 Matryoshka** embedding cubes (`float32` and `int8`) carry nested-prefix-weighted channel tolerances across $K \in \{4, 16, 32, 64, 128\}$, forty datasets missing archive error arrays have $\sigma$ estimated via outlier-resistant statistical noise estimators ([scripts/noise_estimation.py](scripts/noise_estimation.py)), and six discrete/categorical arrays stay strictly lossless at sensor-noise tiers—allowing lossy modes to be benchmarked both at native error fractions such as **`±0.25σ`** (`+1.04%` root-mean-square noise) and at **`VQ-Xovr`**, the approximate `~1 bit/value` cross-over point ($\max(2\sigma, 1.5\sigma_{\text{innov}})$) where element-wise predictive coding meets dictionary-based vector quantization. A brand-new, unseen held-out dataset suite will be kept strictly separate for final evaluation after the format is frozen.

| Domain (`--domain` flag) | Arrays (`native σ`) | Uncompressed Size | Plain-Language Overview of Included Data |
| :--- | ---: | ---: | :--- |
| **Earth Observation** (`eo`) | 31 (`11`) | `288.0 MB` | Radar altimetry, ocean profiling floats, daily sea-surface temperature, glacier ice-flow speed, vertical cloud radar and laser (*lidar*) curtains, global weather/climate grids, hyperspectral imagery, complex radar images, and categorical land-cover maps |
| **Medical Imaging** (`medical`) | 6 (`0`) | `65.0 MB` | 3D structural and 4D functional brain magnetic resonance (*MRI*) scans, 2D medical X-rays, and raw complex-valued scanner measurements |
| **Astrophysics** (`astrophysics`) | 9 (`5`) | `55.7 MB` | Exoplanet transit light curves, galaxy redshift spectra, gravitational-wave strain, cosmic microwave background sky maps, radio-burst spectra, space-telescope images and 3D spectral cubes, solar magnetic fields, and radio-interferometer visibilities |
| **Satellite Time Series** (`sits`) | 6 (`0`) | `32.0 MB` | Multi-season optical and radar satellite image stacks tracking land surfaces through cloud cover and swath edges |
| **Learned Embeddings** (`embeddings`) | 4 (`0`) | `20.2 MB` | Multi-year 128-channel `TESSERA v2` nested-prefix (*Matryoshka*) `float32` and `int8` feature cubes (with prefix-weighted error maps), `TESSERA v1` `int8` features, and `float32` per-pixel scale factors |
| **Audio** (`audio`) | 2 (`0`) | `17.3 MB` | 48 kHz 16-bit stereo (`2D`) and mono (`1D`) digital audio waveforms |
| **Tabular Sensor Logs** (`tabular`) | 4 (`0`) | `16.5 MB` | Long 1D air-quality sensor columns: event and server timestamps (`64`-bit integers) and particle-count series (`16`-bit integers) |
| **Microscopy & Cryo-EM** (`microscopy`) | 3 (`1`) | `14.4 MB` | 3D cryo-electron microscopy macromolecular density maps (with half-map standard error), 3D electron microscopy (`8`-bit), and 4D fluorescence cell microscopy (`16`-bit) |
| **Total (`61` real + `4` complex)** | **65 (`17`)** | **`509.1 MB` (`485.5 MiB`)** | **Signed/unsigned `8`–`64`-bit integers, `32`/`64`-bit floats, and `64`/`128`-bit complex numbers** |

```sh
# List all 39 dataset groups, download into ./tmp/sample_data/, and verify SHA-256 checksums
python3 scripts/download_samples.py --list
python3 scripts/download_samples.py
python3 scripts/download_samples.py --verify
```

---

## Repository Structure & Development Commands

During active exploration on `lpcodec2`, **[crates/lpcodec-lab](crates/lpcodec-lab)** implements the evolving **`LPCodecD`** (`b"LPCodecD"`) engine, while **[crates/lpcodec](crates/lpcodec)** temporarily keeps the verified `LPCodec1` implementation so **[crates/lpcodec-bench](crates/lpcodec-bench)** can measure exact compression-ratio and speed changes side by side until `LPCodecD` is ready to replace it.

| Path | Purpose |
| :--- | :--- |
| [crates/lpcodec-lab](crates/lpcodec-lab) | Living **`LPCodecD`** (`b"LPCodecD"`) research and prototype engine. |
| [crates/lpcodec-bench](crates/lpcodec-bench) | Command-line benchmark runner comparing `LPCodecD`, `LPCodec1`, and external codecs across the 65-array corpus (`Lossless`, `±0.25σ`/`±0.50σ`/`±1.00σ`, Matryoshka-weighted prefix tiers, and the `VQ-Xovr` vector-quantization cross-over threshold). |
| [crates/lpcodec](crates/lpcodec) | Zero-dependency core Rust crate (currently holding the `LPCodec1` baseline; target for verified v2 at format freeze). |
| [crates/lpcodec-zarrs](crates/lpcodec-zarrs) | Plugin for the Rust `zarrs` Zarr v3 library, including partial tile reads. |
| [crates/lpcodec-py](crates/lpcodec-py) | Python bindings for NumPy, Zarr v3, and `numcodecs`. |
| [crates/lpcodec-wasm](crates/lpcodec-wasm) | WebAssembly package and JavaScript/TypeScript `zarrita.js` Zarr v3 browser plugin. |
| [crates/lpcodec-cli](crates/lpcodec-cli) & [crates/lpcodec-capi](crates/lpcodec-capi) | Standalone `lpcodec` command-line tool and C99/C++11 shared/static library (`include/lpcodec.h`). |
| [crates/lpcodec-micro](crates/lpcodec-micro) | Small, zero-allocation Rust and single-header C99 encoder for low-power 32-bit microcontrollers without floating-point hardware. |
| [docs/](docs) | Design overview ([design.md](docs/design.md)), research roadmap ([lpcodec2_guidance.md](docs/lpcodec2_guidance.md)), 65-dataset visual guide ([sample_datasets.md](docs/sample_datasets.md)), and experiment reports. |
| [paper/](paper) | Standalone technical paper draft ([main.tex](paper/main.tex), [main.pdf](paper/main.pdf), [metadata.json](paper/metadata.json), [CHANGELOG.md](paper/CHANGELOG.md)), written from scratch for a multidisciplinary audience. |
| [AGENTS.md](AGENTS.md) | Contributor and AI-agent guide covering naming rules, plain-language documentation standards, mathematical invariants, and verification workflow. |

```sh
# Run version checks and the full Rust test suite
python3 scripts/check_release_versions.py
cargo test --workspace --locked

# Benchmark LPCodecD / LPCodec1 lossless & standard-error-calibrated (±0.25σ, ±0.50σ, ±1.00σ) modes
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode prod
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode tolerance
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode lp2

# Build and check the standalone paper PDF
./scripts/build-paper
python3 scripts/check-paper
```

---

## Documentation & Standalone Paper

- **How LPCodec Works (Accessible Overview):** [docs/design.md](docs/design.md)
- **Research Roadmap & Design Trade-Offs:** [docs/lpcodec2_guidance.md](docs/lpcodec2_guidance.md)
- **65-Dataset Corpus Guide & Visual Tour:** [docs/sample_datasets.md](docs/sample_datasets.md)
- **Standalone Technical Paper Draft:** [paper/main.tex](paper/main.tex) ([paper/CHANGELOG.md](paper/CHANGELOG.md)) — written from scratch on `lpcodec2` for a broad scientific and engineering readership, with zero exposition dependencies on the earlier `LPCodec1` report (`aixiv.261209.000004 v1.7`).

---

## Provenance & License

- Evolved from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac); variable-length subexponential bit coding builds on P. G. Howard and J. S. Vitter, *Proc. IS&T/SPIE Vol. 2186* (1994); reproducible counter-based random offsets use `Threefry-4x32-12` (J. K. Salmon et al., *SC '11*, 2011).
- Dataset sources and third-party data licenses are credited in [docs/sample_datasets.md](docs/sample_datasets.md).
- All repository code, formal proofs, and documentation are dedicated to the public domain under **CC0 1.0 Universal** ([LICENSE](LICENSE)).
