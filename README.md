# LPCodec

**LPCodec** is a formally verified, FPU-free, multi-dimensional linear-predictive array chunk codec for scientific, remote-sensing, medical, and astronomical data — supporting lossless compression, accuracy-bounded compression with subtractive dithering, and native Zarr v3 & Python/`numcodecs` integration.

> **Status:** The **`LPCodec1`** v1 wire format ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md), magic `b"LPCodec1"`, Zarr v3 / `numcodecs` codec ID `"lpcodec"`) is **frozen, throughput-optimized, and formally verified in Verus** (`2,232 verified, 0 errors`). Release packaging and the final held-out benchmark report are next (see [Remaining TODOs](#remaining-todos)).

---

## Why LPCodec?

- **True N-D linear prediction (`0D`–`15D`)**: Automatic axis ordering (`Fast` / `Default` / `Best`), correlation-aware sub-chunking, recursive anchor peeling, and native `NaN` / `±Inf` / `nodata` mask coding.
- **Full scientific dtype coverage**: Integer (`i8`–`u64`) and bit-exact IEEE 754 floating-point (`f16`, `bf16`, `f32`, `f64`) dtypes, plus zero-copy `complex64` / `complex128` in Zarr v3 and Python.
- **Lossless + accuracy-bounded + subtractive dithering**: Exact bit-for-bit lossless mode alongside `Absolute`, `Relative` (`keepbits`, `max_rel_error`, `dB`), CF physical-error, and noise-$\sigma$ modes — with optional `Threefry-4x32-12` pseudorandom subtractive dithering that eliminates quantization bias, autocorrelation, and terracing without loosening pointwise error bounds.
- **Formally verified & FPU-free core (Verus)**: Zero `unsafe`, zero `assume`/`admit`/`uninterp`, zero runtime dependencies in `lpcodec`. Proved crash-free, overflow-free, sound, and complete on arbitrary untrusted `&[u8]`, with proved round-trip and real-number accuracy bounds ([docs/verification.md](docs/verification.md)).
- **Sub-chunk random access**: Independent byte-aligned sub-chunks with a compact byte-length directory enable Zarr v3 partial chunk reads (fetching and decoding only intersecting sub-chunks) and parallel chunk execution.
- **Strict fallback bound**: Every sub-chunk falls back cleanly to uncompressed `SC_MODE_RAW` whenever prediction does not help, guaranteeing `encoded.len() <= 153 + 5 * num_subchunks + data.len()`.

---

## Benchmarks (Development Corpus Snapshot)

> **Note:** The results below are from our curated 40-array (1D–5D, 228 MiB) **development corpus** ([docs/sample_datasets.md](docs/sample_datasets.md)). The final held-out evaluation against Zstd, Blosc-Zstd, PCodec, FLAC, and CCSDS 123.0-B-2 on unseen publication datasets will replace this section once the report is complete.

![Pareto comparison on the 33-dataset Pcodec-shared scalar development subset (1T & MT)](docs/images/pareto/pareto_vs_baselines.png)

| Suite (Development Corpus) | Metric | Zstd-3 | ByteShf + Zstd-3 | PCodec-8 | **`LPCodec1` Lossless** | **`LPCodec1` `0.5σ`** | **`LPCodec1` `1.0σ`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 36 scalar arrays** (`200.6 MB`, 1D–5D, 6 domains) | Weighted / Geomean | `1.49x` / `1.77x` | `1.71x` / `1.99x` | `1.84x` / `2.20x` | **`2.10x` / `2.61x`** | **`5.10x` / `6.99x`** | **`6.44x` / `8.55x`** |
| **30 non-astro scalar arrays** (`162.5 MB`, 1D–5D) | Weighted / Geomean | `1.52x` / `1.85x` | `1.76x` / `2.09x` | `1.93x` / `2.36x` | **`2.26x` / `2.86x`** | **`4.54x` / `6.34x`** | **`5.74x` / `7.70x`** |
| **6 astrophysics scalar arrays** (`38.1 MB`, 1D–4D) | Weighted / Geomean | `1.41x` / `1.40x` | `1.53x` / `1.55x` | `1.57x` / `1.59x` | **`1.61x` / `1.63x`** | **`10.08x` / `11.50x`** | **`12.43x` / `14.55x`** |
| **4 complex arrays** (`36.8 MiB`, SAR / MRI / ALMA) | Weighted | `1.22x` | `1.31x` | `1.29x` (Int) / `1.32x` (Spl) | **`1.34x`** | — | — |

- **Lossless throughput** on an Intel Core Ultra 5 125H (encode / decode, decimal MB/s):

  | Development suite | Threads | Before (`0a0b981`) | After | Default encoded bytes |
  | :--- | :--- | ---: | ---: | ---: |
  | 36 scalar arrays | 1 | 26.0 / 141.4 | **28.2 / 145.2** | 95,463,064 |
  | 36 scalar arrays | Auto | 155.3 / 574.3 | **164.2 / 592.6** | 95,463,064 |
  | 4 complex arrays | 1 | 36.7 / 194.3 | **37.8 / 202.2** | 28,903,557 |
  | 4 complex arrays | Auto | 215.2 / 583.7 | **215.5 / 585.4** | 28,903,557 |

  Both columns used the updated benchmark harness at Default effort (`--mode prod` and `--mode complex`). “Before” used the codec from `0a0b981`, not its harness, which ignored `--threads` in complex mode. On the scalar suite, Fast reached `32.0 / 145.1` (1T) and `213.3 / 588.4` (Auto); Best reached `13.9 / 144.1` and `103.9 / 589.8`. All 40 arrays produced byte-identical streams to the baseline at Fast, Default, and Best with `num_threads = 1, 2, 0`.
- Enabling `Threefry-4x32-12` subtractive dithering adds only **`+0.49%` bytes at `0.5σ`** (`5.08x`) and **`+1.52%` at `1.0σ`** (`6.35x`) while whitening error autocorrelation to `~0.00` and eliminating sub-chunk boundary seams.
- Full tables and ablation reports: [docs/experiments/](docs/experiments/) (`lpcodec0_pre_freeze.md`, `lpcodecd_tolerance.md`, `subtractive_dithering.md`, `complex_adapter_baselines.md`).

---

## Quick Start

### Python & Zarr v3

```python
import numpy as np
import zarr
import lpcodec
from lpcodec import LpcodecCodec, Tolerance

# 1. Direct NumPy encode / decode (all 12 scalar dtypes + complex64/128)
data = np.linspace(270.0, 310.0, 32 * 64 * 64, dtype=np.float32).reshape(32, 64, 64)
data[0, :8, :8] = np.nan

buf = lpcodec.encode(data, nodata=np.nan)
restored = lpcodec.decode(buf)
assert np.array_equal(restored, data, equal_nan=True)

# 2. Zarr v3 array with automatic entry-point discovery and partial sub-chunk reads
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

`numcodecs` (`lpcodec.LPCodec`, `codec_id = "lpcodec"`) is also registered automatically via entry points for Zarr v2 and raw buffer pipelines.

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

---

## Supported Data Types, Modes & Guarantees

| Capability | Options | Exact Contract |
| :--- | :--- | :--- |
| **Scalar Dtypes** | `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`, `u64`, `f16`, `bf16`, `f32`, `f64` | Little-endian C-contiguous; `0D`–`15D` shapes. |
| **Complex Dtypes** | `complex64`, `complex128` (`lpcodec-zarrs`, `lpcodec-py`) | Zero-copy trailing `(..., 2)` `[Re, Im]` component mapping onto `f32`/`f64`. |
| **Missing / Special Data** | `None`, `Bits(raw)`, `FloatNaN`, `exact_special_bits` | `nodata`, `NaN` (including non-canonical payloads), and `±Inf` preserved bit-for-bit across all modes. |
| **Lossless Modes** | `Lossless`, `LosslessUnsignedZero` | Exact bit identity (`LosslessUnsignedZero` canonicalizes `-0.0` to `+0.0`). |
| **Bounded-Error Modes** | `Absolute { max_error }`, `Relative { keepbits }`, `RelativeUnsignedZero`, `relative_max_error`, `relative_db`, `from_cf_physical_error`, `from_noise_sigma` | Proved worst-case per-element error bounds in pure integer arithmetic (`\|x_hat - x\| <= max_error`, `\|x_hat - x\| * (2^(p+1) + 1) <= \|x\|`); `0 -> 0` exact when `preserve_zero_in_lossy = true`. |
| **Subtractive Dithering** | `DitherMode::Auto`, `AutoWithRelative`, `Seeded(key)`, `SeededWithRelative(key)`, `None`, `derive_chunk_key(seed, coords)` | `Threefry-4x32-12` RPDF subtractive dithering (`SC_TAG_DITHERED = 0xA6`); zero MSE penalty, zero bound loosening, zero sub-chunk boundary seams. |
| **Effort Presets** | `Effort::Fast` (`GreedyCorr`), `Default` (`GreedyForward`), `Best` (`Exhaustive`) | All presets emit standard `LPCodec1` decoded by the exact same decoder. |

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

`crates/lpcodec` is deductively verified with [Verus](https://github.com/verus-lang/verus) (`2,232 verified, 0 errors`):

- **Decoder safety, soundness & completeness:** All 7 public decoder/partial-decode entry points (including `decode_array_with_threads`) verify with empty `requires` against the pure FPU-free `spec_decode_array` (enforcing canonical framing, caller `max_elements`, and Rust `isize::MAX` layout guards).
- **Encoder totality & accuracy:** `encode_array` is proved total for all 5 tolerance variants (`data.len() < u32::MAX`), satisfies the worst-case byte bound, composes unconditionally with `decode_array` in lossless mode, produces 100% byte-identical output across thread counts, and isolates all floating-point OLS/heuristic hints so accuracy bounds never trust FPU heuristics.
- **Automated CI audits:** CI verifies the Verus SMT report (exact item count, 10 independent `theorem_audit` sentinels, and all 22 public entry points), runs a static TCB/loophole scanner (`verification_harness_audit.rs`), checks a pure-integer `U256`/`U512` rational certificate for `relative_db`, and decodes pinned `LPCodec1` golden wire fixtures.

See [docs/verification.md](docs/verification.md) for the complete proof inventory and TCB boundary.

```sh
# Reproduce Verus formal verification & SMT sentinel audit (requires cargo-verus in PATH)
cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
  -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
python3 scripts/verify_verus_report.py /tmp/verus-report.json
```

---

## Iterative Optimization Protocol

All performance work on `LPCodec1` follows a strict proof-gated iteration loop so throughput and parallelism can be pushed aggressively without wire drift, silent accuracy regressions, or stale benchmark visuals:

### Hard Invariants ("The Ratchet")
1. **Frozen `LPCodec1` wire format:** Never change `b"LPCodec1"` framing or `spec_decode_array` semantics ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md)); pinned golden wire fixtures in `verification_harness_audit.rs` must pass byte-for-byte.
2. **Zero-loophole Verus & FPU-free TCB:** Every change in `crates/lpcodec` must verify cleanly (`0 errors`, zero `unsafe`/`assume`/`admit`/`uninterp`, zero decoder-logic `external_body` beyond the pinned safe-Rust `par::run` dispatcher with verified serial fallback).
3. **Cross-thread determinism & bounded scratch:** Encoded and decoded outputs must be 100% byte-identical across `num_threads` (`1`, `2`, `0`). Parallel paths must bound live transient scratch memory to $O(\text{threads} \cdot n_{\text{tile}})$ (never $O(\text{num\_tiles} \cdot n_{\text{tile}})$), honor minimum grain sizes on small chunks, and avoid nested $O(P^2)$ thread oversubscription in `lpcodec-zarrs` and Python `zarr` v3.
4. **Held-out dataset isolation:** Profile and benchmark **exclusively** on the 40-array development corpus ([scripts/download_samples.py](scripts/download_samples.py)); never fetch, inspect, or tune against held-out publication datasets.

### Step-by-Step Iteration Loop
1. **Uncontended baseline:** Before editing, record single-threaded (`--threads 1`) and multi-threaded (`--threads 0`) MB/s and exact byte counts on an idle machine (`cargo run --release -p lpcodec-bench -- --mode prod --threads 1`, `--threads 0`, `--mode efforts`, `--mode complex`). Never run throughput timings concurrently with builds, tests, or Verus.
2. **Implement & prove equivalence:** Specialize hot paths (unit-stride loop order, 4-wide/16-wide SIMD-vectorizable blocks, branchless valid-suffix loops, lazy bit-buffer refills, stack tile coordinates) and prove exact observational equivalence to the reference specs inside `verus!`.
3. **Self-audit fast paths & heuristic symmetry:** Confirm that fast-path guards actually fire on real pipeline states (e.g., per-block validity on anchor-peeled `diff_layers`, `inner == 1` / `tail_len == 1` fibers) and that candidate pass/entropy pricing remains symmetric across modes (`0.00%` unintended compression regression; update `EXPECTED_VERIFIED_COUNT` in [scripts/verify_verus_report.py](scripts/verify_verus_report.py) when adding lemmas).
4. **Run all verification, lint & interop gates:**
   ```sh
   cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
     -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
   python3 scripts/verify_verus_report.py /tmp/verus-report.json
   cargo test --workspace
   cargo clippy --manifest-path crates/lpcodec-zarrs/Cargo.toml --all-targets -- -D warnings
   cargo clippy --manifest-path crates/lpcodec-py/Cargo.toml --all-targets -- -D warnings
   VIRTUAL_ENV="$PWD/tmp/pyvenv" tmp/pyvenv/bin/maturin develop --manifest-path crates/lpcodec-py/Cargo.toml
   tmp/pyvenv/bin/pytest -v crates/lpcodec-py/tests
   ```
5. **Refresh MB/s benchmark data, image assets & docs:** Whenever encode/decode MB/s or compression ratios shift materially, update every checked-in data and image asset in the **same** iteration:
   - Regenerate [docs/experiments/pareto_results.json](docs/experiments/pareto_results.json) via `cargo run --release -p lpcodec-bench -- --mode pareto` (capturing `1T` + `MT` frontier points, feature ladder, and leave-one-out speed/ratio impacts) alongside `--mode prod` and `--mode complex`.
   - Re-render all MB/s charts via `tmp/pyvenv/bin/python scripts/plot_pareto.py` — updating [docs/images/pareto/pareto_vs_baselines.png](docs/images/pareto/pareto_vs_baselines.png), [docs/images/pareto/pareto_ablations.png](docs/images/pareto/pareto_ablations.png), and [docs/images/pareto/feature_loo_tradeoffs.png](docs/images/pareto/feature_loo_tradeoffs.png) — and **visually inspect every PNG** to adjust annotation offsets or axis limits if shifted MB/s points cause label collisions.
   - Keep headline throughput and ratios in the [development benchmark snapshot](#benchmarks-development-corpus-snapshot); link to it from [AGENTS.md](AGENTS.md) rather than copying timings. Keep Verus counts in sync with [docs/verification.md](docs/verification.md).

---

## Remaining TODOs

- [x] **Throughput & parallelism optimization (under the Verus proof ratchet):**
  - Multithreaded sub-chunk encode/decode via safe-Rust `std::thread::scope` (`par::run`) with byte-identical output across thread counts, wired into `lpcodec-zarrs` (`concurrent_target`) and `lpcodec-py` (GIL-released `num_threads`).
  - Wide 64-bit word I/O in `bitstream.rs`, fused symbol encode/decode loops, 64-bit predictor fast paths, unit-stride loop-interchanged cascades, row-batched ND permutation/scatter-gather, and 16-wide vectorizable `Threefry-4x32-12` & 4-wide unit-stride OLS hot loops.
- [ ] **Packaging & releases:**
  - Polish crates.io / PyPI package metadata, add optional `lpcodec-cli` / `lpcodec-capi` crates, and set up Verus-gated GitHub Releases (`.github/workflows/release.yml` with checksums and benchmark summaries).
- [ ] **Final held-out evaluation & report:**
  - Benchmark frozen `LPCodec1` against **Zstd**, **Blosc-Zstd (byte/bit shuffle)**, **PCodec**, **FLAC**, and the **CCSDS 123.0-B-2 Hybrid Entropy Coder** on held-out publication datasets (kept strictly unseen during development), then update the benchmark section above.

---

## Repository Layout & Building from Source

| Path | Description |
| :--- | :--- |
| [crates/lpcodec](crates/lpcodec) | Formally verified, zero-dependency Rust core implementing frozen `LPCodec1`. |
| [crates/lpcodec-zarrs](crates/lpcodec-zarrs) | Zarr v3 (`zarrs`) `ArrayToBytes` + sub-chunk `ArrayPartialDecoderTraits` plugin (`"lpcodec"`). |
| [crates/lpcodec-py](crates/lpcodec-py) | Zero-`unsafe` PyO3 (`abi3-py311`) bindings for NumPy, `numcodecs`, and Zarr-Python v3. |
| [crates/lpcodec-lab](crates/lpcodec-lab) | `publish = false` snapshot of the parameterized `LPCodec0` research & ablation engine. |
| [crates/lpcodec-bench](crates/lpcodec-bench) | Benchmark & ablation CLI across the 40-dataset development corpus. |
| [docs/](docs) | Wire spec ([lpcodec1_spec.md](docs/lpcodec1_spec.md)), design ([design.md](docs/design.md)), verification ([verification.md](docs/verification.md)), corpus tour ([sample_datasets.md](docs/sample_datasets.md)), and experiment archives. |
| [scripts/](scripts) | Corpus downloader/verifier ([download_samples.py](scripts/download_samples.py)), Verus report auditor ([verify_verus_report.py](scripts/verify_verus_report.py)), and plotting scripts. |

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
- Licensed under **CC0 1.0 Universal** (see [LICENSE](LICENSE)).
