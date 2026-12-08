# LPCodec

> **Status: `LPCodec1` bitstream frozen & formally verified (Verus).** The v1 wire format ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md), magic `b"LPCodec1"`, Zarr v3 / `numcodecs` codec ID `"lpcodec"`) is frozen and proved sound, complete, and FPU-free in Verus (`1,963 verified, 0 errors`). Format-compatible encoder/throughput optimizations and final held-out report benchmarks are ongoing.

LPCodec is a linear-predictive array chunk codec targeting multidimensional scientific, remote-sensing, and medical datasets (such as Zarr chunks). Each array chunk is compressed into a self-describing, variable-size byte buffer with a strict uncompressed fallback bound. It is derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac).

The repository contains:
- **[crates/lpcodec](crates/lpcodec)** — Verus-verified Rust codec (`1,963 verified, 0 errors`, zero `assume`/`admit`/`unsafe`/`uninterp`, 100% of `pub fn` and `pub const fn` items inside `verus!` with zero erased `requires`, 100% FPU-free decoding and parameter conversion, and untrusted-hint-isolated encoding; zero runtime third-party codec dependencies; build-time `vstd` macros erase cleanly under `rustc`) implementing the frozen **`LPCodec1`** bitstream ([docs/lpcodec1_spec.md](docs/lpcodec1_spec.md)) across arbitrary $n$-D shapes, integer (`i8`–`u64`) and bit-exact floating-point (`f16`, `bf16`, `f32`, `f64`) dtypes, `NaN`/`±Inf`/`nodata` masks, byte-aligned independent sub-chunks with length directory and verified partial-decode planner/gatherer, effort presets (`Fast` / `Default` / `Best`), verified `Tolerance` (`Lossless`, `LosslessUnsignedZero`, `Absolute`, `Relative`, `RelativeUnsignedZero`, plus verified `relative_max_error`, `relative_db`, `from_cf_physical_error`, and `from_noise_sigma` converters), verified `Threefry-4x32-12` pseudorandom subtractive dithering (`DitherMode`, `derive_chunk_key`), signed-zero / special-value preservation (`preserve_signed_zero`, `exact_special_bits`), and Cauchy/unit-sphere outlier-robust OLS;
- **[crates/lpcodec-zarrs](crates/lpcodec-zarrs)** — Zarr v3 (`zarrs 0.23`) `ArrayToBytes` codec adapter (`"lpcodec"`, URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`) with automatic plugin registration (`Array::open`), all 12 scalar dtypes plus `complex64`/`complex128` via a zero-copy trailing `(..., 2)` component mapping, `fill_value` $\leftrightarrow$ `NodataValue` mapping, JSON tolerance configuration, and sub-chunk `ArrayPartialDecoderTraits` (`partial_decode` probes the header/directory with a 16 KiB initial prefix read — falling back cleanly to a cached full-chunk read on strict `ByteRange` stores when a chunk is `< 16 KiB` — and then delegates tile planning, intersecting sub-chunk decoding, and gathering to `lpcodec`'s Verus-verified `plan_partial_decode` and `gather_partial_decode`);
- **[crates/lpcodec-py](crates/lpcodec-py)** — zero-`unsafe` PyO3 (`abi3-py311`) Python, `numcodecs` (`LPCodec`, `codec_id = "lpcodec"`), and Zarr-Python v3 (`LpcodecCodec`, `ArrayBytesCodec` + `ArrayBytesCodecPartialDecodeMixin`) bindings with entry-point auto-discovery (`zarr.codecs` & `numcodecs.codecs`), GIL-released encode/decode/partial-decode, all 12 scalar dtypes (`bfloat16` via `ml_dtypes`) plus `complex64`/`complex128`, and bidirectional Rust `zarrs` $\leftrightarrow$ Python `zarr` v3 interoperability tests;
- **[crates/lpcodec-lab](crates/lpcodec-lab)** — `publish = false` snapshot of the parameterized `LPCodec0` research & ablation engine (preserved outside `lpcodec`'s TCB for reproducible ablations and further experiments);
- **[crates/lpcodec-bench](crates/lpcodec-bench)** — benchmark and ablation CLI over the 36-dataset 1D–5D scalar development suite (`200.6 MB`) and 4-dataset complex SAR/MRI/ALMA suite (`36.8 MiB`) across 6 domains including `astrophysics` (`--mode prod` for `LPCodec1` vs. `LPCodec0` & external baselines, plus `--mode efforts|baselines|order|flatten|ablations|kalman|headers|entropy|pairs|partition|pareto|tolerance|complex|signmag`);
- **[src/](src)** — frozen 2D `int16` C++/C prototype baseline.

## Roadmap

- ✅ Lossless variable-size 2D `int16` C++ prototype with stabilized 2nd-order LP and cross-column prediction (frozen baseline)
- ✅ Curated 1D–5D development evaluation corpus and SHA-256 checksum suite (40 arrays across EO, SITS, embeddings, microscopy, medical imaging, and astrophysics) covering integer, float, and complex dtypes and diverse `nodata`/`NaN` regimes ([scripts/download_samples.py](scripts/download_samples.py))
- ✅ **Rust workspace & benchmark harness**: Zero-dependency, Verus-friendly core crate ([crates/lpcodec](crates/lpcodec)), ablation crate ([crates/lpcodec-lab](crates/lpcodec-lab)), and benchmark/ablation CLI ([crates/lpcodec-bench](crates/lpcodec-bench)) comparing compression ratio and throughput across all 40 datasets against Zstd, ByteShuffle+Zstd, BitShuffle+Zstd, and Pcodec
- ✅ **Algorithmic research, ND generalization & draft format (`LPCodecD`)**: Prototyped, ablated, and tuned format-level design choices across the development corpus (`2.09x` weighted / `2.59x` geomean lossless across all 36 scalar datasets vs. `1.84x` / `2.20x` for `Pcodec-8` — `2.25x` / `2.84x` on the initial 30-dataset non-astrophysics subset and `1.61x` / `1.63x` vs. `Pcodec-8`'s `1.57x` / `1.59x` out-of-the-box on the 6 astrophysics datasets; **`1.33x` weighted lossless** across all 4 complex SAR/MRI/ALMA datasets beating `PcoInt` `1.29x` and `PcoSpl` `1.32x`; and **`5.10x` / `6.99x` at `0.5σ`** and **`6.44x` / `8.55x` at `1.0σ`** calibrated noise-floor tolerances across all 36 scalar datasets — `10.08x` / `11.50x` at `0.5σ` on astrophysics; archived in [docs/experiments/lpcodec0_pre_freeze.md](docs/experiments/lpcodec0_pre_freeze.md), [docs/experiments/lpcodecd_tolerance.md](docs/experiments/lpcodecd_tolerance.md), [docs/experiments/subtractive_dithering.md](docs/experiments/subtractive_dithering.md), [docs/experiments/complex_adapter_baselines.md](docs/experiments/complex_adapter_baselines.md), and [docs/images/pareto/](docs/images/pareto)):
  - Correlation-aware ND sub-chunking with byte-aligned sub-chunks and compact sub-chunk byte-length directory, recursive anchor-peeling cascade, greedy (`GreedyCorr`/`GreedyForward`) & exhaustive dimension-order selection, flattened-dimension ablations, cross-channel gains, and delta-coded `FirstAxis`/`LastAxis` per-slice $k$
  - Arbitrary-width integers (`i8`–`u64`) and bit-exact FPU-free floating-point (`f16`/`bf16`/`f32`/`f64`: `totalOrder` + `tz` + $E_{\min}$ squeeze, `soft_ieee_mul_i64` decimal scale, and `SignSplitCenteredMag` sign-plane + median-centered magnitude coding for zero-crossing / complex data), plus outer `BitRound` / uniform $\Delta$ helpers
  - `NaN`/`nodata` mask coding (`Raw`/`RLC`/`XOR-RLC`), `ZeroReset` vs. Kalman gap/ARMA(2,$q$) ablations, and table-free sparse-zero & dominant-background modes
  - Entropy coding ablations (`Subexp(k)`, `EG(k)`, `Rice(k)+Esc`, `Golomb(m)+Esc`, `DepthHuff`, `DepthH0` bound, pair coding, and partitioned-$k$ `TileK`), adopting the 1-bit `Subexp`/`Rice+Esc16` hybrid with exact single-pass `(exponent, 3-bit mantissa)` `DualEntropyHist`
- ✅ **Formal verification (Verus), `numcodecs`/Zarr v3 integration & `LPCodec1` format freeze**:
  - ✅ **Verus formal verification & regression audit suite (`1,963 verified, 0 errors`, zero `assume`/`admit`/`unsafe`/`uninterp`, 100% of `pub fn` / `pub const fn` inside `verus!` with zero erased `requires`)**:
    - **Sealed & 100% Verus-covered public Rust API**: Internal modules are `pub(crate)`, `DimPlan`, `ChunkDirectory`, and `PartialDecodePlan` fields are private with validated read-only getters, `decode_one_subchunk` validates `DimPlan` at runtime and derives `default_nodata_bits` internally, and **every `pub fn` and `pub const fn` across the entire crate** (including `Tolerance::relative_max_error`, `Tolerance::relative_db`, `Tolerance::from_cf_physical_error`, `Tolerance::from_noise_sigma`, `NodataValue::from_int`, `NodataValue::from_f64`, `Dtype::from_numpy_name`, `DitherMode::*`, `EncodeConfig::with_effort`, `DimPlan::contiguous_flattenings`, and `DimPlan::label`) lives inside `verus!` with empty `requires`.
    - **Canonical framing & arbitrary / corrupt-input crash-freedom, termination, soundness & completeness**: Pure, total, FPU-free `spec_decode_one_subchunk_seq` and `spec_decode_array` enforce strict canonical framing matching [docs/lpcodec1_spec.md](docs/lpcodec1_spec.md) 1-to-1 (zero alignment padding bits in chunk headers, directories, and all sub-chunk modes; exact `0x02` mode byte for `SC_MODE_RAW`; exact end-of-slice consumption for every sub-chunk; exact total chunk byte length with zero trailing bytes; and non-zero `sc_shape` for non-empty chunks) and are proved **strictly sound and complete** (`Ok(arr) ==> spec_decode_array == Some(...)` and `Err(_) ==> spec_decode_array.is_none()`, with zero error escape hatches, zero decoder `external_body`, and verified `decreases` on every loop) against 100% FPU-free `decode_array`. Because all six public decoder entry points (`decode_array`, `parse_chunk_directory`, `parse_chunk_directory_prefix`, `decode_one_subchunk`, `plan_partial_decode`, `gather_partial_decode`) verify with `requires: true` (pinned by `audit_corrupt_input_decoder_no_panic`), arbitrary/corrupt inputs cannot panic, overflow, divide by zero, shift out of range, index out of bounds, or loop infinitely. Enforces caller-bounded output element count (`out.len() <= max_elements * bw`) and Rust's `isize::MAX` layout limit on output, per-subchunk, and partial-decode buffers (`total_bytes <= isize::MAX`, `n_tile <= isize::MAX / 8`, `num_reqs <= isize::MAX / 24`); heap `Vec` allocations follow `vstd`'s standard model (process OOM aborts via Rust's global allocator rather than returning `Result`, and transient per-tile cascade buffers are $O(n_{\text{tile}})$).
    - **Verified partial-decode core & prefix agreement**: `parse_chunk_directory_prefix` is proved sound and complete against `parse_chunk_header_prefix_spec` (precomputing sub-chunk byte prefix sums once); `lemma_prefix_dir_agrees_with_full_chunk` proves that any parsed byte prefix of a valid chunk agrees with the full chunk's metadata, `data_offset`, and sub-chunk byte slices (`sc_lens == [0]` sentinel for single-subchunk chunks); and `plan_partial_decode` ($O(N \log N)$ verified merge-sort-and-group without quadratic tile fallback, proved **both sound and complete** for all in-bounds, layout-valid requests) + `gather_partial_decode` + `lemma_partial_decode_matches_full_decode` prove that planning, fetching, and decoding only the intersecting sub-chunk byte ranges succeeds unconditionally and produces strictly deduplicated sorted tile IDs plus elements bit-for-bit identical to indexing `spec_decode_array(encoded, max_elements)` at the requested coordinates (pinned end-to-end with `.unwrap()` on both planner and gatherer in `audit_e2e_partial_decode`).
    - **All-mode encoder totality, size bound & bit-exact lossless round-trip**: `encode_array` is proved **total across all five tolerance variants** (`Lossless`, `LosslessUnsignedZero`, `Relative`, `RelativeUnsignedZero`, `Absolute`) on `valid_encode_input` (every well-shaped array with `data.len() < u32::MAX` — i.e., up to `u32::MAX - 1` bytes — on 64-bit across all 12 dtypes, 0D–15D shapes, all `Effort`/`OrderStrategy` settings, and auto/explicit `subchunk_shape`), satisfies the proved worst-case compressed size bound `encoded.len() <= 153 + 5 * num_subchunks + data.len()` (`<= 154 + data.len()` for single sub-chunk, `<= 153` for empty; 153 bytes is tight for an empty 15-D `U64` chunk with explicit 64-bit nodata), and under `Tolerance::Lossless` composes unconditionally with `decode_array` (`lemma_encode_decode_lossless_roundtrip` proves `dec_res.is_ok()` and exact bit-for-bit recovery).
    - **Verified bounded-error modes & FPU-free parameter conversions (`Tolerance` & `NodataValue`)**: While the production encoder calls floating-point heuristics (`ols.rs`, axis/scale selection) to propose candidate parameters, all proposals are treated as untrusted hints (`ensures: true`) and validated/reconstructed in verified integer arithmetic so **accuracy and bitstream validity never depend on trusting floating-point heuristics**. Proves exact scaled-integer relative bound `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` across `F16`/`BF16`/`F32`/`F64` normals and subnormals up to `MAX_FINITE`, exact real-number absolute bounds tied directly to `max_error`'s IEEE-754 bits (`f64::to_bits`) (`|x_hat - x| <= max_error` in `2^(-1074)` dyadic units across `F16`/`BF16`/`F32`/`F64`, and `|v_hat - v| <= int_step / 2 <= max_error` plus `0 -> 0` exact across `I8..U64`), and exact FPU-free user-parameter conversions (`Tolerance::relative_max_error` proving `|x_hat - x| <= max_rel_error * |x|`, `Tolerance::relative_db` using an exact 1-ULP IEEE-754 ceiling table certified by pure-integer `U256` alternating-Taylor brackets, and downward-rounded `Tolerance::from_cf_physical_error` / `Tolerance::from_noise_sigma` proving `|x_hat - x| * |scale_factor| <= phys_max_error` and `2 * |x_hat - x| <= sigma * step_over_sigma` without rounding overshoot). *(Phase 2 allocator decision: `decode_array` / `decode_one_subchunk` enforce caller-bounded element counts and Rust's `isize::MAX` layout guards while keeping ordinary `Vec` allocation rather than adding an unconditional `Err(AllocationFailed)` escape hatch that would weaken decoder completeness; process OOM aborts via Rust's global allocator.)*
    - **Regression & TCB audit checks** (enforced in [.github/workflows/ci.yml](.github/workflows/ci.yml) when held fixed in CI/review): (1) [crates/lpcodec/src/theorem_audit.rs](crates/lpcodec/src/theorem_audit.rs) checks 10 sentinels using self-contained local `audit_*` domain and error-inequality definitions (covering `Lossless`, `LosslessUnsignedZero`, `Relative`, `RelativeUnsignedZero`, integer & float `Absolute`, end-to-end `relative_max_error` / `relative_db`, end-to-end `from_cf_physical_error` / `from_noise_sigma` across all 12 dtypes, prefix/partial-decode equivalence, and zero-`requires` corrupt-input decoding across all 6 public decoder entry points), with [scripts/verify_verus_report.py](scripts/verify_verus_report.py) verifying in CI from Verus's `--time --output-json` report the exact verified item count (`1,963`) and that all 10 sentinels plus 21 public API entry points ran and succeeded in SMT; (2) [crates/lpcodec/tests/verification_harness_audit.rs](crates/lpcodec/tests/verification_harness_audit.rs) checks source files for forbidden bypass primitives and attributes (`assume`, `admit`, `unsafe`, `uninterp`, `axiom`, `cfg!`, all syntactic forms of `verifier::external` / `verifier(external)` and `not(verus_only)`), **zero `pub fn` / `pub const fn` outside `verus!`** and zero `requires` on public APIs, exact `external_type_specification` and `external_body` allowlists (pinning `f64_to_bits_exec` and `f64_from_bits_exec`), `U256` rational verification of all 53 `rel_db_ceil_f64_bits` constants, adversarial scanner self-tests, and runtime corrupt-input fuzzing; and (3) pinned `LPCodec1` golden wire fixtures (`U8`/`U16`/`I16` `int_step`, multi-subchunk directory, `F32`/`F64` `TzSqueeze` (`0` prefix), prefix-coded `F64` `DecimalScale` + ULP residuals (`10` prefix), `F32` `SignSplitCenteredMag` (`11` prefix), `SC_MODE_RAW`, and `SC_TAG_DITHERED` (`0xA6`)) detect wire-format drift.
  - ✅ **Zarr v3 (`zarrs 0.23`) integration ([crates/lpcodec-zarrs](crates/lpcodec-zarrs))**: Full `ArrayToBytesCodecTraits` + `inventory` V3 plugin (`"lpcodec"`, URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`), all 12 scalar dtypes plus `complex64`/`complex128`, automatic `fill_value` $\leftrightarrow$ `NodataValue` mapping, JSON tolerance settings (`Lossless`, `Absolute`, `RelativeKeepbits`, `RelativeMaxError`, `RelativeDb`, `NoiseSigma`), and thin `LpcodecPartialDecoder` I/O adapter (probing the chunk directory via a 16 KiB initial prefix read — widening if needed, and falling back to a single cached full-chunk read on strict `ByteRange` stores when a chunk is `< 16 KiB` — before delegating tile planning, intersecting-subchunk decoding, and gathering to `lpcodec`'s verified `plan_partial_decode` and `gather_partial_decode`; `zarrs` I/O traits and endianness conversion sit outside Verus)
  - ✅ **Python / `numcodecs` / Zarr-Python v3 integration ([crates/lpcodec-py](crates/lpcodec-py))**: Zero-`unsafe` PyO3 (`abi3-py311`) extension exposing NumPy `encode`/`decode`/partial-decode APIs across all 12 scalar dtypes plus `complex64`/`complex128`, `numcodecs` `LPCodec` (Zarr v2 & direct buffers, `numcodecs.codecs` entry point `"lpcodec"`), and Zarr-Python v3 `LpcodecCodec` (`ArrayBytesCodec` + `ArrayBytesCodecPartialDecodeMixin` with `zarr.codecs` entry-point auto-discovery and coalesced sub-chunk range reads), verified with bidirectional Rust `zarrs` $\leftrightarrow$ Python `zarr` v3 interoperability tests
  - ✅ **Frozen `LPCodec1` bitstream**: Audited [docs/lpcodec1_spec.md](docs/lpcodec1_spec.md) 1-to-1 against the Verus specification, promoted magic `b"LPCodecD"` $\to$ `b"LPCodec1"`, and promoted Zarr v3 / `numcodecs` identifier `"lpcodec.draft"` $\to$ `"lpcodec"` (`#lpcodec-v1`)
- ⬜ **Throughput & encoder optimization (under the proof ratchet)**: Optimize speed and format-compatible encoder heuristics (wide 64-bit bit-buffer refills, SIMD, multithreaded sub-chunk execution via `par::run`, Zarr partial chunk reads via the sub-chunk directory) while keeping all Verus proofs green
- ⬜ **Final held-out report evaluation & GitHub Releases**: Compare frozen `LPCodec1` against **Zstd**, **Blosc Zstd (byte/bit shuffle)**, **PCodec**, **FLAC**, and the **CCSDS 123.0-B-2 Hybrid Entropy Coder** on held-out example datasets from publications/repositories for those codecs (never tuned against during development), and ship Verus-gated GitHub Releases with prebuilt CLI/C-ABI artifacts, checksums, and benchmark summaries

## Compression Method

### Multi-Dimensional Rust Codec (`crates/lpcodec`, frozen `LPCodec1`)

1. **Byte-aligned L1-sized ND sub-chunking & axis ordering**:
   - Each array chunk is partitioned into independent, byte-aligned ND rectangular sub-chunks (targeting `16,384` elements via correlation-aware sizing) indexed by a compact `u16`/`u32` sub-chunk byte-length directory when `num_subchunks > 1`, enabling parallel encode/decode, Zarr partial chunk reads, and local parameter adaptivity.
   - Sub-chunks traverse axes in a configurable or automatically selected permutation (`GreedyCorr`, `GreedyForward`, or `Exhaustive`), ranking smooth spatial/temporal/spectral axes ahead of short or uncorrelated axes.
2. **`NaN` / `nodata` separation, dominant-background pre-masking & float mapping**:
   - All-`nodata` and constant sub-chunks short-circuit into compact headers; partial `nodata` masks and optional dominant-background (`>50%` majority value) masks are coded with adaptive raw bits, run-length coding, or stride-XOR run-length coding.
   - Valid values are mapped deterministically into signed integers (including `uW` sign-bit shift, bit-exact IEEE 754 `totalOrder` + trailing-zero stripping + exponent dead-zone squeeze, FPU-free bit-exact decimal-scale decomposition `soft_ieee_mul(q, scale_bits) + ulp_err`, and FPU-free `SignSplitCenteredMag` sign-mask + median-centered magnitude coding across `f16`/`bf16`/`f32`/`f64`, with optional bounded-error helpers kept outside the bit-exact core).
3. **Sequential dimension cascade**:
   - Undifferentiated anchor slices are peeled once per fiber using **Anchor + wrapping first-order delta + stabilized Q4 2nd-order LP** (including exact 2nd-order difference support), recursively compressing faces and edges down to a single scalar corner.
   - Already-differentiated residual layers pass through causal 1D **AR(2)** predictors (or per-slice cross-channel gains on short trailing axes) fitted via complete-tuple ordinary least squares (OLS) and clamped inside the discrete fixed-point stability triangle, using division-free `ZeroReset` across `nodata` gaps.
4. **1-bit `Subexp(k)` / `Rice(k)+Esc16` hybrid entropy coding, sparse-zero mode & exact raw fallback**:
   - Each dense layer selects between a bounded signed two's-complement **Howard & Vitter subexponential code** (*Fast Progressive Lossless Image Compression*, IS&T/SPIE Vol. 2186, 1994, Section 4, Table 2) and an escape-bounded signed **Golomb–Rice code** (`RICE_ESCAPE_CAP = 16 = 2^4`) using a single-pass `(exponent, 3-bit mantissa)` histogram (`DualEntropyHist`) that yields exact global optimal $k \in \{0, \dots, W - 1\}$ for *both* coders in $O(W)$ with zero second scan, alongside delta-coded `FirstAxis`/`LastAxis` per-slice $k$ and table-free sparse-zero mask coding.
   - Any sub-chunk whose encoded byte length exceeds uncompressed storage (`1 + N * (W/8)` bytes) falls back to `SC_MODE_RAW`.

### Legacy 2D `int16` C++ Baseline (`src/`)

Each input chunk is a C-contiguous `int16` buffer of shape $(N, C)$ (`num_rows`, `num_cols`) with elements $s[i, c]$ for $0 \le i < N$, $0 \le c < C$ ($N, C \le 2^{32}-1$). Encoding runs in a single pass over the chunk:

1. **Anchor + first-order delta transform (along axis 0)**: Each column $c$ stores its initial anchor $s[0, c]$ separately from the LP and computes wrapping 16-bit first differences:
   - $x[k, c] = (s[k+1, c] - s[k, c]) \bmod 2^{16}$ for $0 \le k < N - 1$

2. **Chained 2nd-order linear prediction**:
   - Column $0$ is predicted independently from its two previous deltas along axis 0:
     $$\hat{x}[k, 0] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,0} x[k-1, 0] + c_{2,0} x[k-2, 0] + 8}{16} \right\rfloor\right)$$
   - Each subsequent column $c \ge 1$ is predicted from its two previous deltas along axis 0 and the current-row delta of column $c - 1$ (axis 1):
     $$\hat{x}[k, c] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,c} x[k-1, c] + c_{2,c} x[k-2, c] + d_{0,c} x[k, c-1] + 8}{16} \right\rfloor\right)$$
   - Correlation sums over $0 \le j < N - 3$ are accumulated in 64-bit integer arithmetic and the resulting $2 \times 2$ (column $0$) and $3 \times 3$ (columns $c \ge 1$) normal equations are solved in `double` precision.
   - Each recursive predictor pair $(c_{1,c}, c_{2,c})$ is stabilized by reciprocating any poles outside the unit circle (following [arXiv:2502.12300v1, Appendix A1](https://arxiv.org/html/2502.12300v1#A1)) before quantizing to Q4 fixed-point integers (`COEF_DIVISOR = 16`).

3. **Residual entropy coding**:
   - Wrapping 16-bit residuals $r[k, c] = (x[k, c] - \hat{x}[k, c]) \bmod 2^{16}$ ($2 \le k < N - 1$) are coded with a bounded signed subexponential code ("Exp-Golomb-like" in `src/lpcodec-core.hpp`, matching Howard & Vitter 1994) parameterized by a per-column base bit depth $k_c \in \{7, \dots, 15\}$.
   - For each column, the exact bit-optimal $k_c$ is selected from its residual bit-depth histogram.
   - Per-column anchors ($s[0, c]$) and warmup deltas ($x[0, c], x[1, c]$) are coded with $k = 14$, and biased quantized coefficients ($c_{1,c} - 4$, $c_{2,c} + 8$, and $d_{0,c} - 8$ for $c \ge 1$) are coded with $k = 3$.

4. **Raw fallback**:
   - If the linear-prediction encoding is larger than uncompressed `int16` elements (or when $C = 0$ or $N \le 3$), the encoder emits the raw C-contiguous `int16` elements instead.
   - This guarantees a strict upper bound on encoded buffer size of $\lceil (65 + 16NC) / 8 \rceil = 9 + 2NC$ bytes.

Decoding reverses the bitstream, prediction, and cumulative delta sum in $O(C)$ working memory (independent of $N$).

## Derivation of Bit-Optimal $k$ Selection

Let $M$ be the number of residuals in a coded group (e.g., a layer, slice, or column) at effective signed word width $W \in \{1, \dots, 64\}$, and let $k_{\min} \in \{0, \dots, W - 1\}$ be the minimum allowed subexponential parameter ($W = 16, k_{\min} = 7$ in the legacy C++ baseline; $k_{\min} = 0$ in the Rust codec). Define each residual's exact signed two's-complement bit depth $b \in \{0, \dots, W\}$ by:
- $b = 0 \iff r = 0$,
- $b = 1 \iff r = -1$,
- for $b \ge 2$, the smallest $b \le W$ such that $r \in [-2^{b-1}, 2^{b-1} - 1]$ (computed directly via leading-zero count in `lpcodec::subexp::signed_bit_depth`).

Let $n_b$ be the histogram count of residuals with bit depth $b$, so $\sum_{b=0}^{W} n_b = M$. (Clamping $b$ below by $k_{\min}$ during histogramming, as in the legacy C++ baseline, is strictly equivalent because the downward recurrence below stops at $k = k_{\min}$; keeping unclamped counts $n_0, \dots, n_W$ lets one histogram evaluate any $k_{\min}$ and lets sparse-zero modes omit $n_0$ without re-scanning.)

For a base parameter $k \in \{k_{\min}, \dots, W - 1\}$, the bounded signed subexponential code length $\ell(b, k)$ of a residual of bit depth $b$ is:

$$\ell(b, k) = \begin{cases} k + 1, & b \le k, \\ 2b - k, & k < b < W, \\ 2W - k - 1, & b = W, \end{cases}$$

where the $b = W$ case omits the terminating `0` bit of the unary prefix because $W$ is the maximum bit depth. In particular, at $k = W - 1$, $\ell(b, W - 1) = W$ for all $b$, giving total residual bits $B(W - 1) = W M$.

Stepping $k$ down by $1$ (from $k$ to $k - 1$, for $k \in \{k_{\min} + 1, \dots, W - 1\}$) changes the code length of each symbol by:

$$\ell(b, k - 1) - \ell(b, k) = \begin{cases} -1, & b < k, \\ 0, & b = k, \\ +1, & b > k, \end{cases}$$

which holds unchanged down to $k = 1 \to 0$ (since $\ell(0, 0) = 1$, $\ell(1, 0) = 2$, and $\ell(0, 1) = \ell(1, 1) = 2$).

Define the upper tail count $A_k = \sum_{b=k+1}^{W} n_b$ (the number of residuals with bit depth strictly greater than $k$), so $A_{k-1} = A_k + n_k$ and the number of residuals with $b < k$ is $M - A_{k-1}$. Summing the length change over all $M$ residuals yields the recurrence:

$$B(k - 1) - B(k) = A_k - (M - A_{k-1}) = A_k + A_{k-1} - M.$$

Because $n_b \ge 0$, the tail counts $A_k$ are monotonically non-decreasing as $k$ decreases, so the first difference $\Delta(k) = B(k - 1) - B(k)$ is itself monotonically non-decreasing:

$$\Delta(k - 1) - \Delta(k) = A_{k-2} - A_k = n_{k-1} + n_k \ge 0.$$

Thus $B(k)$ is discretely convex in $k$. Starting from $B(W - 1) = W M$ and $A_{W - 1} = n_W$ and stepping $k$ downward via $B(k - 1) = B(k) + A_k + A_{k-1} - M$, the first $k$ where $B(k - 1) > B(k)$ (equivalently $A_k + A_{k-1} > M$) is guaranteed to be a global minimizer of $B(k)$, allowing immediate early termination in $O(W - k_{\min})$ additions without multiplications (implemented for general $W \in \{1, \dots, 64\}$ and $k_{\min} \ge 0$ in `lpcodec::subexp::best_signed_subexp_k` — and reused for unsigned run-length $k_{\text{run}}$ in `lpcodec::mask` — with the legacy $W = 16, k_{\min} = 7$ specialization in `bestExpGolombLikeParameter16`).

Because the Rust codec stores $k \in \{k_{\min}, \dots, W - 1\}$ in a fixed $\lceil \log_2(W - k_{\min}) \rceil$ header bits (`k_header_bits`) independent of $k$, minimizing $B(k)$ minimizes exact **total** bits (header + residuals) with zero discrepancy, whereas the legacy C++ baseline's reverse-unary $k_c$ header (`1..8` bits) varied by $1$ bit per step and was excluded from the residual-only objective.

## Encoded Chunk Format (Legacy 2D `int16` Baseline)

Bits are packed MSB-first into bytes, with zero-padding in any unused trailing bits of the final byte:

1. `num_rows` (32 bits, unsigned big-endian): chunk length $N$ along axis 0.
2. `num_cols` (32 bits, unsigned big-endian): chunk width / channel count $C$ along axis 1.
3. `mode` (1 bit):
   - `0` (`MODE_LP`):
     - For each column $c = 0, \dots, C-1$: anchor `s[0, c]` and warmup deltas `x[0, c]`, `x[1, c]` (Exp-Golomb-like, $k = 14$)
     - For each column $c = 0, \dots, C-1$:
       - Residual parameter $k_c \in \{7, \dots, 15\}$ (reverse-unary, 1–8 bits)
       - Coefficients `c1_c - 4`, `c2_c + 8` (Exp-Golomb-like, $k = 3$), plus `d0_c - 8` (Exp-Golomb-like, $k = 3$) for $c \ge 1$
     - For $k = 2, \dots, N-2$: C-contiguous row of residuals `r[k, 0], ..., r[k, C-1]` (each with parameter $k_c$)
   - `1` (`MODE_RAW`):
     - For $i = 0, \dots, N-1$ and $c = 0, \dots, C-1$: raw 16-bit `s[i, c]`

## API

- **Rust (`crates/lpcodec`)**:
  - `lpcodec::encode_array(data, dtype, shape, &config)` — encodes a C-contiguous little-endian ND array buffer into `(Vec<u8>, EncodeStats)`
  - `lpcodec::decode_array(encoded, max_elements)` — decodes an encoded chunk buffer into `DecodedArray { dtype, shape, data }`, enforcing `max_elements` before allocation
- **Python (`crates/lpcodec-py`)**:
  - `lpcodec.encode(array, ...)` / `lpcodec.decode(buf, max_elements=...)` — ND NumPy array compression across all 12 scalar dtypes (including `ml_dtypes.bfloat16`) plus `complex64`/`complex128`
  - `lpcodec.LpcodecCodec` — Zarr-Python v3 `ArrayBytesCodec` + `ArrayBytesCodecPartialDecodeMixin` (`zarr.create_array(..., serializer=LpcodecCodec(), compressors=None)`; auto-discovered via `zarr.codecs` entry points)
  - `lpcodec.LPCodec` — `numcodecs` codec (`codec_id = "lpcodec"`; compatible with Zarr v2 and direct buffers)
- **C++ (legacy 2D `int16` header-only baseline)**: Include `src/lpcodec-core.hpp` (`namespace lpcodec`):
  - `maxEncodedBytes(numRows, numCols)` — maximum encoded buffer size in bytes
  - `decodedShape(src, srcBytes, numRows, numCols)` — reads chunk shape `(numRows, numCols)` from an encoded buffer
  - `LPCodecEncoder::encode(src, numRows, numCols, dst, numBitsWritten = nullptr)` — returns encoded byte count
  - `LPCodecDecoder::decode(src, srcBytes, dst, dstCapacity, numRows, numCols)` — returns `true` on success
- **C wrapper (legacy 2D `int16` baseline)**: Compile `liblpcodec-encoder.o` and `liblpcodec-decoder.o` and include `src/liblpcodec-encoder.h` and `src/liblpcodec-decoder.h` (`lpcodec_max_encoded_bytes`, `lpcodec_encode`, `lpcodec_decoded_shape`, `lpcodec_decode`).

## Building and Testing

### Rust Workspace & Benchmarks

```sh
# Run unit and round-trip tests
cargo test --workspace

# Build and test Python, numcodecs, Zarr v3, and Rust zarrs <-> Python zarr interop
VIRTUAL_ENV="$PWD/tmp/pyvenv" tmp/pyvenv/bin/maturin develop --manifest-path crates/lpcodec-py/Cargo.toml
tmp/pyvenv/bin/pytest -v crates/lpcodec-py/tests

# Run Verus formal verification on crates/lpcodec (requires cargo-verus in PATH)
cargo verus verify --manifest-path crates/lpcodec/Cargo.toml -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
python3 scripts/verify_verus_report.py /tmp/verus-report.json

# Build and run frozen LPCodec1 benchmarks and LPCodec0 research ablations over ./tmp/sample_data/
cargo run --release -p lpcodec-bench -- --mode prod
cargo run --release -p lpcodec-bench -- --mode efforts
cargo run --release -p lpcodec-bench -- --mode baselines
cargo run --release -p lpcodec-bench -- --mode order
cargo run --release -p lpcodec-bench -- --mode flatten
cargo run --release -p lpcodec-bench -- --mode ablations
cargo run --release -p lpcodec-bench -- --mode kalman
cargo run --release -p lpcodec-bench -- --mode headers
cargo run --release -p lpcodec-bench -- --mode entropy
cargo run --release -p lpcodec-bench -- --mode pairs
cargo run --release -p lpcodec-bench -- --mode partition
cargo run --release -p lpcodec-bench -- --mode pareto
cargo run --release -p lpcodec-bench -- --mode tolerance
cargo run --release -p lpcodec-bench -- --mode dither
cargo run --release -p lpcodec-bench -- --mode dither-rng
cargo run --release -p lpcodec-bench -- --mode complex
cargo run --release -p lpcodec-bench -- --mode signmag
```

### Legacy C++ 2D `int16` Baseline

```sh
make test
```

## Repository & Release Architecture

To preserve reproducible compression research and ablations without bloating the verified production codec:

- **During active pre-freeze research**: Format-level ablations live directly in [crates/lpcodec](crates/lpcodec) (`LPCodec0` experimental bitstream) and [crates/lpcodec-bench](crates/lpcodec-bench).
- **At v1 format freeze**:
  - `crates/lpcodec` (`publish = true`, zero dependencies) is slimmed down to the frozen v1 bitstream (`LPCodec1`), Verus `spec.rs` proofs, hardcoded winning format constants, and format-compatible encoder effort presets (`GreedyCorr` / `GreedyForward` / `Exhaustive`).
  - `crates/lpcodec-lab` (`publish = false`) snapshots the parameterized `LPCodec0` research engine so historical ablations remain runnable and future v2 experiments stay outside the verified Trusted Computing Base.
  - `crates/lpcodec-bench` (`publish = false`) benchmarks both production `lpcodec` and `lpcodec-lab` against external baselines, with key results archived under `docs/experiments/`.
  - `crates/lpcodec-zarrs` (`publish = true`) provides the thin `zarrs` adapter, and optional `lpcodec-cli` / `lpcodec-capi` crates produce prebuilt binaries and C-ABI libraries for tagged GitHub Releases (gated on tests + `cargo verus verify`, with `SHA256SUMS.txt` and corpus benchmark summaries in release notes).

## Evaluation Sample Data & Final Benchmark Protocol

To support compression research, chunking studies (time-series vs. per-snapshot compression), and benchmarking across **1D–5D**, integer, floating-point, and complex dtypes (`int8`, `uint8`, `int16`, `uint16`, `int32`, `float32`, `float64`, `complex64`, `complex128`), and diverse `nodata`/`NaN` geometries without requiring Earthdata or Copernicus logins, [scripts/download_samples.py](scripts/download_samples.py) incrementally downloads a curated suite of anonymous public **development** datasets into `./tmp/sample_data/` (ignored by git) as little-endian C-contiguous NumPy `.npy` arrays plus a self-describing `manifest.json`.

> **Final Held-Out Report Evaluation (Do Not Tune During Development):** At report-writing time (after `LPCodec1` is frozen), we will conduct a final held-out evaluation comparing `LPCodec` against **Zstd**, **Blosc Zstd** (with byte/bit shuffle), **PCodec**, **FLAC**, and the **CCSDS 123.0-B-2 Hybrid Entropy Coder**, using example datasets drawn from publications and repositories for those codecs. **Do not optimize or tune LPCodec for those held-out datasets during research and development** — keep them strictly unseen until final evaluation.

Every product that is naturally a time series is fetched with a `time` (or `year`) axis so benchmarks can compare ND temporal chunking against independent per-timestep snapshots. See [docs/sample_datasets.md](docs/sample_datasets.md) for visual plots of all 40 datasets (slices, profiles, value distributions, sparsity, and per-axis lag-1 autocorrelation) and [docs/experiments/complex_adapter_baselines.md](docs/experiments/complex_adapter_baselines.md) for adapter-based complex SAR/MRI/ALMA compression baselines and complex-pole diagnostics.

```sh
# Inspect available dataset groups, domains, dimensionalities, dtypes, and download sizes
python3 scripts/download_samples.py --list

# Incrementally download and verify the full 1D-5D suite (26 groups, 40 arrays, ~228 MB uncompressed)
python3 scripts/download_samples.py

# Or fetch a subset by group, domain (eo/sits/embeddings/microscopy/medical/astrophysics), or dimensionality
python3 scripts/download_samples.py --domain sits embeddings microscopy medical astrophysics
python3 scripts/download_samples.py --only cloudnet tropomi_co aviris_cuprite jwst alma_msv4
python3 scripts/download_samples.py --ndim 3 4 5

# Verify downloaded arrays (or data obtained from alternate mirrors) against repo checksums
python3 scripts/download_samples.py --verify
```

**Incremental & verifiable design:**
- `manifest.json` is atomically committed after each completed group, so interrupted runs resume cleanly by re-running the same command.
- Each group records a `recipe_hash`; newly added or amended groups are automatically downloaded on re-run without re-fetching unchanged groups.
- Pinned upstream object keys and STAC item IDs live in [scripts/sample_sources.json](scripts/sample_sources.json), and [scripts/sample_checksums.json](scripts/sample_checksums.json) stores expected `shape`, `dtype`, `.npy` file SHA-256 (`npy_sha256`), and source/container-agnostic raw little-endian byte SHA-256 (`data_sha256`) so users who switch to alternate mirrors can still verify bit-exact data identity.

Dependencies: Python 3.9+ standard library, `numpy`, and `netCDF4`.

### Diversity Coverage

| Domain | Dim | Array(s) | Dtype | `nodata` / Structural Regime | Anonymous Source |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **EO** | 1D | `jason3_altitude_1d`, `jason3_range_ocean_1d` | `int32` | `0%` smooth orbit & `24%` choppy 1D gaps (`35,167` shots) | NOAA NCEI Jason-3 SGDR |
| **EO** | 2D | `jason3_waveforms_2d` | `int32` | `0%` (21-bit radar return pulses, `4096 × 104`) | NOAA NCEI Jason-3 SGDR |
| **EO** | 2D | `cloudnet_radar_z_2d`, `cloudnet_lidar_beta_2d` | `float32` | `75–78%` clear-sky `NaN` (`T=2880` time-height curtain) | FMI / ACTRIS Cloudnet (Finland) |
| **EO** | 2D/3D | `tropomi_co_2d`, `tropomi_co_qa_2d`, `tropomi_co_ak_3d` | `float32` | `36%`/`51%` heavily peppered `NaN` (mean run ~5–11) + `28%` column-invariant 3D | ESA Sentinel-5P TROPOMI (`meeo-s5p`, AWS Open Data) |
| **EO** | 2D | `umbra_sar_slc_2d` | `complex64` | `0%` X-band Spotlight SAR SLC (urban point scatterers, 48% zero-crossings) | Umbra Space Open Data (AWS Open Data, CC BY 4.0) |
| **EO** | 3D | `goes18_abi_limb_3d` | `uint16` | `19%` circular outer-space limb + clear-sky fill, `T=36` (6h × 10-min) | NOAA GOES-18 (AWS Open Data) |
| **EO** | 3D | `goes18_abi_rrqpe_3d` | `uint16` | `69%` exact `0` sparse precipitation + rain cores, `T=36` (6h × 10-min) | NOAA GOES-18 (AWS Open Data) |
| **EO** | 3D | `noaa_ssh_sla_3d` | `float64` | `10%` complex coastline `NaN`, `T=61` daily zero-crossing series | NOAA CoastWatch ERDDAP |
| **EO** | 3D | `aviris_cuprite_3d` | `int16` | `8%` dead $\text{H}_2\text{O}$ absorption bands (`0`, 224 bands) | NASA AVIRIS via HuggingFace (`danaroth/cuprite`) |
| **EO** | 4D | `goes18_abi_radm_4d` | `int16` | `0%` (`T=48` 1-min scans × 4 IR bands, 12/14-bit counts) | NOAA GOES-18 (AWS Open Data) |
| **EO** | 4D | `cris_fs_lwir_4d`, `cris_fs_swir_4d` | `float32` | `0%` (`16` scans × 637–717 ch, positive LWIR & zero-crossing SWIR) | NOAA-20 JPSS CrIS (AWS Open Data) |
| **EO** | 4D | `cmip6_ocean_thetao_4d`, `cmip6_ocean_thetao_bitround_4d` | `float32` | `T=36` mo (3 yrs), `33%` bathymetry `NaN` + `BitRound(11)` (`min_tz=12`) | CMIP6 NASA-GISS (`cmip6-pds`, AWS Open Data) |
| **EO** | 5D | `wb2_ifs_ens_5d` | `float32` | `0%` (`init=4, member=8, lead=32 × 6h, 64 × 32`, zero-crossing) | Google Cloud WeatherBench2 (Zarr) |
| **SITS** | 3D/4D | `hls_s30_ard_4d`, `hls_s30_fmask_3d` | `int16`/`uint8` | `T=32` dates, `37–39%` diagonal swath edges (`-9999` / `255`) | NASA HLS S30 (Microsoft Planetary Computer) |
| **SITS** | 4D | `hls_s30_sits_4d`, `hls_s30_sits_clear_4d` | `int16` | `T=64` (1-yr cycle): raw all-weather & `44%` dynamic cloud holes ($\rho_t=0.989$) | NASA HLS S30 (Microsoft Planetary Computer) |
| **SITS** | 4D | `sentinel2_l2a_4d` | `uint16` | `0%` `T=32` dates × 4 bands (10m multispectral series) | Element84 `sentinel-cogs` (AWS Open Data) |
| **SITS** | 4D | `sentinel1_rtc_4d` | `float32` | `0%` `T=32` passes (1+ yr) UTM-aligned dual-pol SAR ($\rho_t=0.89$, $\rho_{xy}\approx 0.74$) | Copernicus Sentinel-1 RTC (Planetary Computer) |
| **Embeddings** | 3D/4D | `tessera_embeddings_4d`, `tessera_scales_3d` | `int8`/`float32` | All `9` yrs (2017–2025) 128-D embeddings ($\rho_{xy}\approx 0.94$, $\rho_t=0.69$, $\rho_c=0.03$) | Cambridge TESSERA v1 (Source Cooperative) |
| **Microscopy** | 3D/4D | `janelia_fibsem_3d`, `cells3d_confocal_4d` | `uint8`/`uint16` | Isotropic 3D volume EM & 4D 2-ch confocal fluorescence ($\rho_c=-0.21$) | HHMI Janelia OpenOrganelle & Allen Cell |
| **Medical** | 3D | `openneuro_mri_t1w_3d` | `int16` | 3D structural brain MRI (`12.2%` air `0`) | OpenNeuro (AWS Open Data) |
| **Medical** | 3D | `mri_kspace_complex_3d` | `complex128` | Raw multi-coil breast MRI k-space (6-decade DC peak, $+107^\circ$ `kx` phase ramp) | Zenodo `19086853` (Isaieva et al., MRM 2023, CC BY 4.0) |
| **Medical** | 3D | `openneuro_mri_t2star_complex_3d` | `complex64` | 7T spatial-domain complex brain MRI (smooth anatomy, $2\pi$ phase wraps, `6%` air `0+0j`) | OpenNeuro `ds003990` (AWS Open Data, CC0) |
| **Medical** | 4D | `openneuro_fmri_bold_4d` | `int16` | 4D `T=121` BOLD fMRI series ($\rho_t=1.000$) | OpenNeuro (AWS Open Data) |
| **Astrophysics** | 1D | `ligo_gw150914_strain_1d` | `float64` | 32 s `16,384 Hz` gravitational-wave strain (`GW150914`, colored $f^{-4}$ seismic + violin lines) | LIGO/Virgo GWOSC (`GWTC-1 v3`, CC BY 4.0) |
| **Astrophysics** | 1D | `wmap_cmb_healpix_1d` | `float32` | 9-yr W-band CMB sky map in **1D `NESTED` HEALPix** (`Nside=512` Z-order spherical indexing) | NASA GSFC LAMBDA (`WMAP DR5`, Public Domain) |
| **Astrophysics** | 2D | `chime_frb_waterfall_2d` | `float64` | `55.4% NaN` horizontal RFI-excised bands + zero-mean radiometer noise + FRB pulse | CHIME/FRB Catalog 1 (CANFAR DOI `10.11570/21.0007`) |
| **Astrophysics** | 3D | `jwst_smacs0723_nircam_3d` | `float32` | JWST First Deep Field (`F277W/F356W/F444W`, $>1.7\times 10^5 \sigma_{\text{sky}}$ 6-point PSF spikes) | STScI MAST JWST ERO (AWS Open Data, Public Domain) |
| **Astrophysics** | 3D | `jwst_stephans_quintet_ifu_3d` | `float32` | 1,050-ch MIRI MRS IFU cube (`44.8% NaN` rotated footprint + AGN emission lines) | STScI MAST JWST ERO (AWS Open Data, Public Domain) |
| **Astrophysics** | 4D | `sdo_hmi_bvec_4d` | `float32` | Solar vector magnetogram Zarr (`15×12-min` `[Bx,By,Bz]`, `±2367 G` sunspots + `14.3%` limb `0.0`) | NASA HelioCloud `SDOML v2` (AWS Open Data, CC BY 4.0) |
| **Astrophysics** | 4D | `alma_antennae_vis_4d` | `complex64` | `XRADIO` MSv4 interferometric visibilities (`[time, baseline, freq, pol]`, `34.9% NaN` flags) | NRAO `XRADIO` Public Archive (ALMA Band 7 Zarr) |

## License

CC0 1.0 Universal (see [LICENSE](LICENSE)).
