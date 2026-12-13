# Formal Verification & Trust Model

The core production crate ([crates/lpcodec](../crates/lpcodec)) is formally verified with [Verus](https://github.com/verus-lang/verus) (Z3 SMT) while compiling cleanly under stable `rustc` with zero runtime dependencies (build-time `vstd` proof annotations erase completely).

Current verification baseline: **`3,090 verified, 0 errors`**, zero `assume`, `admit`, `unsafe`, `uninterp`, or `axiom`, zero decoder-logic `external_body` (only the minimal safe-Rust `par::run` `std::thread::scope` dispatcher is pinned in the TCB), and **100% of `pub fn` and `pub const fn` items inside `verus!` with empty `requires`**.

The [residual width primitives](../crates/lpcodec/src/subexp.rs) prove equivalence to the original two's-complement specifications for all `i64` values and widths `1..=64` (`zigzag(x) | 1` is always safe to bit-scan, its unsigned depth needs a correction only for `x == 0`, and sign extension at width 64 is a shift by zero). Similarly, [predictor.rs](../crates/lpcodec/src/predictor.rs) and [cascade_exec.rs](../crates/lpcodec/src/cascade_exec.rs) prove bit-exact observational equivalence of branchless `i32` (`width <= 25`) and `i64` (`width <= 57`) 4-lane SIMD-vectorizable AR(2) and Delta-AR(2) cascade row kernels to the reference `predict_ar2` / `wrap_add` / `wrap_sub` specifications. The decoder specification is unchanged.

---

## 1. What Is Proved

### 1.1 Sealed & 100% Verus-Covered Public Rust API
- All internal modules of `crates/lpcodec` are `pub(crate)`.
- `DimPlan`, `ChunkDirectory`, `PartialDecodePlan`, and `BoxPartialDecodePlan` fields are private with validated read-only getters.
- `decode_one_subchunk` validates `DimPlan` at runtime and derives `default_nodata_bits` internally.
- Every `pub fn` and `pub const fn` across the entire crate — including parameter converters (`Tolerance::relative_max_error`, `Tolerance::relative_db`, `Tolerance::from_cf_physical_error`, `Tolerance::from_scale_offset_error`, `Tolerance::from_noise_sigma`, `NodataValue::from_int`, `NodataValue::from_f64`, `Dtype::from_numpy_name`, `DitherMode::*`, `EncodeConfig::with_effort`, `DimPlan::contiguous_flattenings`, and `DimPlan::label`) — lives inside `verus!` with empty `requires`, so arbitrary Rust callers cannot violate erased preconditions.

### 1.2 Canonical Framing, Crash-Freedom, Termination, Soundness & Completeness
- Pure, total, 100% FPU-free mathematical specifications (`spec_decode_one_subchunk_seq` and `spec_decode_array`) define the frozen `LPCodec1` bitstream 1-to-1 with [docs/lpcodec1_spec.md](./lpcodec1_spec.md):
  - Zero alignment padding bits in chunk headers, directories, and all sub-chunk modes (`align_zero_padded_spec` / `finish_exact_spec`).
  - Exact `0x02` mode byte for `SC_MODE_RAW` and exact `0xA6` outer tag for `SC_TAG_DITHERED`.
  - Exact end-of-slice consumption for every sub-chunk and exact total chunk byte length with zero trailing bytes.
  - Non-zero `sc_shape` for non-empty chunks.
- `decode_array` and `decode_array_with_threads` are proved **strictly sound and complete** against `spec_decode_array`:
  - `Ok(arr) ==> spec_decode_array == Some(...)`
  - `Err(_) ==> spec_decode_array.is_none()`
  - Zero error escape hatches and verified `decreases` termination measures on every loop.
- All public decoder, partial-decode, single-tile streaming, and reader-side `out_dtype` conversion entry points (`decode_array`, `decode_array_with_threads`, `decode_array_as`, `decode_array_as_with_threads`, `parse_chunk_directory`, `parse_chunk_directory_prefix`, `decode_one_subchunk`, `plan_partial_decode`, `gather_partial_decode`, `gather_partial_decode_with_threads`, `gather_partial_decode_as`, `gather_partial_decode_as_with_threads`, `plan_box_partial_decode`, `gather_box_partial_decode`, `gather_box_partial_decode_with_threads`, `gather_box_partial_decode_as`, `gather_box_partial_decode_as_with_threads`, `ChunkDirectory::{tile_meta, decode_tile_le, decode_tile_as_le, decode_box_slot_overlap_as_le}`, `BoxPartialDecodePlan::{tile_clipped_shapes, tile_overlap}`, and `cast_raw_element`) verify with `requires: true` (pinned by `audit_corrupt_input_decoder_no_panic` and `audit_e2e_decode_as_and_tile_decode`). Arbitrary or malicious `&[u8]` inputs cannot panic, overflow, divide by zero, shift out of range, index out of bounds, or loop infinitely.
- **Verified FPU-free reader-side `out_dtype` conversion & sub-chunk streaming (`cast.rs`, `decode_as.rs`):** Proves 100% FPU-free integer conversions (`Float -> Float`, `Int -> Float`, `Int -> Int`) across `NearestEven` (exact guard/round/sticky IEEE 754 round-to-nearest-even across normals and subnormals), `Truncate` (never promoting finite inputs to `±Inf`), and `Stochastic` (per-subchunk `Threefry-4x32-12` key derivation `derive_subchunk_key(seed, tile_id)` + `dither_u64_at` / 16-lane `dither_u64_x16`), alongside `saturate_overflow`, `nodata_to_nan`, widen-then-narrow exact identity (`lemma_widen_narrow_float_exact_roundtrip`), strip-mined L3 scratch bounds (`<= 16 MiB` regardless of stored vs. output dtype), and bit-exact partial-vs-full equivalence (`lemma_partial_decode_as_matches_full_decode_as` and `lemma_box_partial_decode_as_matches_full_decode_as`) across arbitrary thread counts.
- **Allocation, layout & parallel row-slab scatter:** Enforces caller-bounded output element count (`out.len() <= max_elements * bw`) and Rust's `isize::MAX` layout limit on output, per-subchunk, and partial-decode buffers (`total_bytes <= isize::MAX`, `n_tile <= isize::MAX / 8`, `num_reqs <= isize::MAX / 24`, `box_elems <= isize::MAX / 8`) before allocating. Heap `Vec` allocations follow `vstd`'s standard model rather than adding an unconditional `Err(AllocationFailed)` escape hatch that would weaken decoder completeness; process OOM aborts via Rust's global allocator, transient per-tile cascade buffers are $O(n_{\text{tile}})$, and parallel sub-chunk decoding processes bounded L3-resident compact-byte batches (`MAX_PAR_DECODE_BATCH_BYTES = 16_777_216`, $\le 16\text{ MiB}$ live packed bytes). When an entire multi-tile chunk fits within that 16 MiB packed-byte cap, `assemble_packed_tiles_parallel` (or `concat_axis0_packed_tiles` on axis-0 slabs) assembles disjoint row slabs in parallel directly from the packed tile bytes without upfront `make_u8_zeros(total_bytes)` zero-initialization.

### 1.3 Verified Partial-Decode Core (Arbitrary Coordinates & Axis-Aligned Boxes) & Prefix Agreement
- `parse_chunk_directory_prefix` is proved sound and complete against `parse_chunk_header_prefix_spec` (precomputing sub-chunk byte prefix sums once).
- `lemma_prefix_dir_agrees_with_full_chunk` proves that any parsed byte prefix of a valid chunk agrees with the full chunk's metadata, `data_offset`, and sub-chunk byte slices (`sc_lens == [0]` sentinel for single-subchunk chunks).
- **Arbitrary coordinate lists:** `plan_partial_decode` ($O(N \log N)$ verified merge-sort-and-group without quadratic tile fallback, proved both sound and complete for all in-bounds, layout-valid requests), `gather_partial_decode` / `gather_partial_decode_with_threads`, and `lemma_partial_decode_matches_full_decode` prove that planning, fetching, and decoding only the intersecting sub-chunk byte ranges succeeds unconditionally and produces strictly deduplicated sorted tile IDs plus elements bit-for-bit identical to indexing `spec_decode_array(encoded, max_elements)` at the requested coordinates (pinned end-to-end with `.unwrap()` on both planner and gatherer in `audit_e2e_partial_decode`).
- **Axis-aligned hyperslab boxes:** `plan_box_partial_decode` ($O(\text{intersecting tiles})$ direct odometer enumeration without per-element request sorting), `gather_box_partial_decode` / `gather_box_partial_decode_with_threads` (parallel tile decode into packed bytes + contiguous row-segment `extend_from_slice` gather), and `lemma_box_partial_decode_matches_full_decode` prove soundness, completeness, and exact C-order box element agreement with `spec_decode_array` across arbitrary thread counts (pinned end-to-end in `audit_e2e_box_partial_decode`).

### 1.4 All-Mode Encoder Totality, Worst-Case Size Bound & Lossless Round-Trip
- `encode_array` is proved **total across all five tolerance variants** (`Lossless`, `LosslessUnsignedZero`, `Relative`, `RelativeUnsignedZero`, `Absolute`) on `valid_encode_input` (every well-shaped array with `data.len() < u32::MAX` — up to `u32::MAX - 1` bytes — on 64-bit across all 12 dtypes, 0D–15D shapes, all `Effort`/`OrderStrategy` settings, and auto/explicit `subchunk_shape`).
- Proved worst-case compressed size bound:

  $`\displaystyle \text{encoded.len()} \le 153 + 5 \cdot \text{num\_subchunks} + \text{data.len()}`$

  ($\le 154 + \text{data.len()}$ for a single sub-chunk; $\le 153$ for an empty chunk, tight for an empty 15-D `U64` chunk with explicit 64-bit `nodata`).
- Under `Tolerance::Lossless`, `lemma_encode_decode_lossless_roundtrip` composes unconditionally with `decode_array`, proving `dec_res.is_ok()` and exact bit-for-bit recovery across all integer and IEEE 754 float bit patterns (including `-0.0`, `±Inf`, and non-canonical `NaN` payloads).

### 1.5 Verified Bounded-Error Modes, Subtractive Dithering & Parameter Converters
- While the encoder invokes floating-point heuristics (`ols.rs`, axis/scale selection) to propose candidate parameters, all proposals are isolated as untrusted hints (`ensures: true`) and validated/reconstructed in verified integer arithmetic. **Accuracy bounds and bitstream validity never depend on trusting floating-point heuristics.**
- **Relative error (`Tolerance::Relative` / `RelativeUnsignedZero`):** Proves exact scaled-integer relative bound $|\hat{x} - x| \cdot (2^{\text{keepbits}+1} + 1) \le |x|$ across `F16`, `BF16`, `F32`, and `F64` normals and subnormals up to `MAX_FINITE`.
- **Absolute error (`Tolerance::Absolute`) & heteroscedastic per-element maps (`encode_array_heteroscedastic`, `encode_array_noise_sigma_map`):** Proves exact real-number bounds tied directly to `max_error`'s IEEE 754 bits (`f64::to_bits`): $`|\hat{x} - x| \le \text{max\_error}`$ in $2^{-1074}$ dyadic units across `F16`/`BF16`/`F32`/`F64`, and $`|\hat{v} - v| \le \lfloor \text{int\_step}/2 \rfloor \le \text{max\_error}`$ with exact `0 -> 0` preservation across `I8`–`U64`. For spatially/temporally varying uncertainty fields, `encode_array_heteroscedastic` and `encode_array_noise_sigma_map` derive each sub-chunk's quantization step from the minimum over valid finite elements in that sub-chunk (allowing `NaN` uncertainty at masked `nodata` / non-finite slots) and deductively prove $`|\hat{x}_i - x_i| \le \text{max\_error}_i`$ and $`2|\hat{x}_i - x_i| \le \sigma_i \cdot \text{step\_over\_sigma}`$ for every valid finite element $i$ with zero wire-format changes.
- **Subtractive dithering (`SC_TAG_DITHERED = 0xA6`) & deductively verified zero-additional-error recompression (`reencode_preserving_dither`, `encode_array_with_subchunk_dither`, `ChunkDirectory::subchunk_dither_keys`):** Proves `Threefry-4x32-12`, key derivation, sub-chunk `0xA6` key extraction, and all three FPU-free dither reconstruction paths (`IntAbs`, `FloatAbs`, `FloatRel`) total, sound, complete, and pointwise error-bound-preserving regardless of keystream value. `reencode_preserving_dither` transcodes `0xA6` inner quantized lattices directly under the new `Effort`/`OrderStrategy` (even on heteroscedastic chunks without `Tolerance` or `sigma`) and proves **exact zero additional error** (`spec_decode_array(reencoded@, num_elems) == Some((dtype, shape_seq, orig_bytes))`, pinned with `.unwrap()` on both `reencode_preserving_dither` and `decode_array` in `audit_e2e_reencode_zero_additional_error`).
- **FPU-free user parameter converters:**
  - `Tolerance::relative_max_error`: proves $`|\hat{x} - x| \le \text{max\_rel\_error} \cdot |x|`$.
  - `Tolerance::relative_db`: uses an exact 1-ULP IEEE 754 ceiling lookup table (`rel_db_ceil_f64_bits(0..=52)`) certified by pure-integer `U256`/`U512` alternating-Taylor brackets.
  - `Tolerance::from_cf_physical_error`, `Tolerance::from_scale_offset_error`, and `Tolerance::from_noise_sigma`: downward-rounded pure-integer arithmetic proving $`|\hat{x} - x| \cdot |\text{scale\_factor}| \le \text{phys\_max\_error}`$, $`|\hat{x} - x| \le \text{phys\_max\_error} \cdot |\text{scale}|`$, and $`2|\hat{x} - x| \le \sigma \cdot \text{step\_over\_sigma}`$ without rounding overshoot.

---

## 2. Trusted Computing Base (TCB) & Regression Audits

The verified core's TCB consists solely of:
- Verus / Z3, `vstd`, and `rustc` / LLVM;
- The two 1-expression bit-reinterpretation wrappers `f64_to_bits_exec` (`x.to_bits()`) and `f64_from_bits_exec` (`f64::from_bits(b)`) plus `ExTolerance` / `ExDitherMode` type specifications;
- The minimal safe-Rust (`zero unsafe`) `std::thread::scope` parallel map `par::run` (using non-panicking `Builder::new().spawn_scoped` and returning `Vec<Option<T>>` with verified serial fallback on `None`, guaranteeing byte-identical output across thread counts; its exact signature, contract, and body are pinned verbatim in `verification_harness_audit.rs`);
- The pure specification `spec_decode_array` (audited 1-to-1 against [docs/lpcodec1_spec.md](./lpcodec1_spec.md)).

### 2.1 Verified Core vs. Externally Integrated Adapters & Edge Encoders

Only `crates/lpcodec` is deductively verified in Verus; all surrounding language bindings, Zarr plugins, CLI/FFI wrappers, and microcontroller encoders sit **outside** the Verus proof boundary and are validated through automated cross-implementation interoperability tests:

| Component | Verification Status | What Is Inside vs. Outside Verus | Validation & Interop Coverage in CI |
| :--- | :--- | :--- | :--- |
| **[crates/lpcodec](../crates/lpcodec)** | **Deductively verified in Verus (`3,090 verified, 0 errors`)** | **100% verified:** chunk/sub-chunk decoder, reader-side `out_dtype` rounding & single-tile streaming, encoder, partial-decode planners & gatherers, `Threefry-4x32-12` ditherer, zero-drift `reencode_preserving_dither`, and FPU-free parameter converters (`zero unsafe`). | Verus SMT gate (`verify_verus_report.py`), 15 `theorem_audit` sentinels, static TCB scanner, `U256` dB certificate, golden wire fixtures. |
| **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)** | Unverified safe Rust (`zero unsafe`) | Delegates all bitstream & partial-decode work to `lpcodec`; Zarr v3 JSON config parsing, endianness conversion, and `complex64`/`complex128` `(..., 2)` reshaping are unverified. | `zarrs_roundtrip.rs` + bidirectional Zarr v3 store interop with Python `zarr` (`test_zarrs_interop.py`, including `complex64`/`128` & partial slices). |
| **[crates/lpcodec-py](../crates/lpcodec-py)** | Unverified safe Rust (`PyO3` `zero unsafe`) + Python | Delegates all bitstream & partial-decode work to `lpcodec`; NumPy striding/endianness, `numcodecs`, and `zarr-python` v3 glue are unverified. | `pytest` suite (`53` tests) + bidirectional Zarr v3 interop with both Rust `zarrs` and WebAssembly `zarrita`, plus CLI `.lpc` interop. |
| **[crates/lpcodec-wasm](../crates/lpcodec-wasm)** | Unverified WASM ABI + JavaScript | Compiles verified `lpcodec` to `wasm32-unknown-unknown`; JS TypedArray packing, HTTP range reader, and `zarrita` Zarr v3 plugin are unverified. | Node + `zarrita` Zarr v3 full/range-box tests + bidirectional Zarr v3 store interop with Python `zarr` (`test_wasm_zarrita.mjs`). |
| **[crates/lpcodec-cli](../crates/lpcodec-cli)** | Unverified safe Rust (`zero unsafe`) | Delegates all encode/decode/box-slice work to `lpcodec`; `.npy` header parser/writer and CLI argument handling are unverified. | `cli_integration.rs` + cross-tool `.lpc` / `--box` verification against Python `lpcodec` (`test_zarrs_interop.py`). |
| **[crates/lpcodec-capi](../crates/lpcodec-capi)** | Unverified `extern "C"` FFI (`catch_unwind`) | Delegates to `lpcodec`; raw C pointer/length checks and `lpcodec_buffer_t` lifecycle sit at an `unsafe extern "C"` boundary. | Unit null/bounds tests + `gcc -std=c99` smoke & partial-box integration (`c_smoke.rs`). |
| **[crates/lpcodec-micro](../crates/lpcodec-micro)** & **[lpcodec_micro.h](../crates/lpcodec-micro/include/lpcodec_micro.h)** | **Unverified independent encoders** (`#![no_std]` Rust & C99) | Separate 32-bit `RV32IMAC` encoders + Zarr muxer written from scratch without Verus; **decoding** of emitted streams in the cloud still runs through verified `lpcodec`. | Rust & `gcc -std=c99 -fsanitize=undefined` 648-case matrix across all 6 dtypes, 3 predictors, rail extremes, and Mersenne `int_step`s decoded by verified `lpcodec::decode_array` (`interop_and_riscv.rs`). |

### 2.2 Continuous Regression Layers in CI

CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) enforces four independent regression layers:

1. **Independent Theorem Sentinels & SMT Report Gate**:
   - [crates/lpcodec/src/theorem_audit.rs](../crates/lpcodec/src/theorem_audit.rs) checks 15 standalone sentinels using self-contained local `audit_*` domain and error-inequality definitions (covering `Lossless`, `LosslessUnsignedZero`, `Relative`, `RelativeUnsignedZero`, integer & float `Absolute`, end-to-end `relative_max_error` / `relative_db`, end-to-end `from_cf_physical_error` / `from_noise_sigma` / `from_scale_offset_error` and heteroscedastic `encode_array_heteroscedastic` / `encode_array_noise_sigma_map` across all 12 dtypes, zero-additional-error `reencode_preserving_dither`, coordinate-list and box-slice partial-decode equivalence, reader-side `decode_array_as` / partial-decode-as / tile-decode equivalence, and zero-`requires` corrupt-input decoding across all public decoder entry points).
   - [scripts/verify_verus_report.py](../scripts/verify_verus_report.py) inspects Verus's `--time --output-json` report to verify the exact verified item count (`3,090`), zero errors, and that all 15 sentinels plus all 46 public API entry points ran and succeeded in SMT.
2. **Static TCB & Loophole Scanner (`verification_harness_audit.rs`)**:
   - [crates/lpcodec/tests/verification_harness_audit.rs](../crates/lpcodec/tests/verification_harness_audit.rs) strips comments/strings/chars across `crates/lpcodec/src/` and asserts:
     - Zero `assume`, `admit`, `assume_specification`, `external_fn_specification`, `external_trait_specification`, `external_derive`, `exec_allows_no_decreases_clause`, `inline_air_stmt`, `unsafe`, `uninterp`, `axiom`, `verus_keep_ghost`, `cfg!(...)`, or unauthorized `external` / `cfg` / `not(verus_only)` attributes.
     - Exact `external_type_specification` (`ExTolerance`, `ExDitherMode`) and `external_body` allowlists (11 postcondition-free encoder heuristic / thread-count hints + `f64_to_bits_exec`, `f64_from_bits_exec`, and `par::run` with pinned signatures, contracts, and bodies).
     - Zero `pub mod` in `lib.rs`, **zero `pub fn` / `pub const fn` outside `verus!`**, and zero `requires` on any public API.
     - Pure-integer `U256`/`U512` rational certificate checking all 53 `rel_db_ceil_f64_bits` constants, adversarial scanner self-tests, and runtime corrupt-input fuzzing.
3. **Pinned `LPCodec1` Golden Wire Fixtures**:
   - Relational round-trip proofs (`decode(encode(x))`) cannot detect simultaneous wire drift in `spec_decode` and `encode`. `lpcodec1_golden_wire_compatibility` pins exact byte streams and decoded outputs across `U8`/`U16`/`I16` `int_step`, multi-subchunk directory (`ALL_NODATA`/`CONSTANT`/`LP`), `F32`/`F64` `TotalOrderTzSqueeze`, `F64` `DecimalScale` + signed ULP residuals, `F32` `SignSplitCenteredMag`, `SC_MODE_RAW`, all three `0xA6` `SC_TAG_DITHERED` modes (`IntAbs`, `FloatAbs` with passthrough words, `FloatRel`), and rejection of pre-freeze `LPCodecD` magic.

---

## 3. Reproducing Locally

```sh
# 1. Run deductive Verus verification and SMT sentinel report check (requires cargo-verus in PATH)
cargo verus verify --manifest-path crates/lpcodec/Cargo.toml \
  -- --triggers-mode silent --time --output-json > /tmp/verus-report.json
python3 scripts/verify_verus_report.py /tmp/verus-report.json

# 2. Run static TCB loophole audit, U256 certificate, golden wire fixtures, and fuzz tests
cargo test -p lpcodec --test verification_harness_audit
```
