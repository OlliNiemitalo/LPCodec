# lpcodec

Formally verified, FPU-free, zero-dependency Rust core implementing the frozen **`LPCodec1`** multi-dimensional linear-predictive array chunk codec.

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Features

- **True N-D linear prediction (`0D`–`15D`):** Automatic axis ordering (`Effort::Fast`, `Default`, `Best`), correlation-aware sub-chunking, recursive anchor peeling, and native `NaN` / `±Inf` / `nodata` mask coding.
- **12 scalar scientific dtypes:** `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `F16`, `BF16`, `F32`, `F64`.
- **Lossless, accuracy-bounded & zero-degradation recompression modes:** Bit-exact `Lossless`, `Absolute`, `Relative` (`keepbits`, `relative_max_error`, `relative_db`), `from_cf_physical_error`, `from_scale_offset_error`, `from_noise_sigma`, heteroscedastic per-element maps (`encode_array_heteroscedastic`, `encode_array_noise_sigma_map`), and wire-compatible dither-seed replay (`reencode_preserving_dither`, `encode_array_with_subchunk_dither`, `ChunkDirectory::subchunk_dither_keys`).
- **Sub-chunk partial decoding, tile streaming & reader-side `out_dtype` rounding:** Byte-aligned sub-chunks with a compact byte-length directory enable coordinate-list (`plan_partial_decode` / `gather_partial_decode*_as*`), axis-aligned box (`plan_box_partial_decode` / `gather_box_partial_decode*_as*`), single-tile streaming (`ChunkDirectory::{tile_meta, decode_tile_as_le, decode_box_slot_overlap_as_le}`), and FPU-free reader-side `DecodeOutputSpec` conversion (`NearestEven`, `Truncate`, and `Threefry-4x32-12` `Stochastic` rounding, `saturate_overflow`, and `nodata_to_nan`) inside L1/L3 scratch without allocating full-chunk source-dtype buffers.
- **Deductively verified in Verus (`3,243 verified, 0 errors`):** Zero `unsafe`, zero `assume`/`admit`, zero runtime dependencies (`vstd` proof annotations erase completely under standard `rustc`). Proved crash-free, overflow-free, sound, and complete on arbitrary untrusted `&[u8]`.

## Quick Start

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

// Reader-side `out_dtype` conversion inside L1/L3 scratch (`int16` -> `float32` with `-9999 -> NaN`):
use lpcodec::{DecodeOutputSpec, decode_array_as};
let f32_spec = DecodeOutputSpec::new(Dtype::F32).with_nodata_to_nan(true);
let decoded_f32 = decode_array_as(&encoded, shape.iter().product(), f32_spec)?;
assert_eq!(decoded_f32.dtype, Dtype::F32);
```

### When to Use `DecodeOutputSpec` & Tile Streaming
- **`decode_array_as*` / `gather_*_partial_decode_as*`:** Shrinks client RAM (`F64/F32 -> BF16/F16`) or promotes `Int -> Float` (`with_nodata_to_nan(true)`) per sub-chunk without allocating a full-chunk source-dtype buffer. Choose `RoundingMode::NearestEven` (default) for lowest MSE, `RoundingMode::Stochastic { seed }` when averaging downstream so rounding bias cancels, and `with_saturate_overflow(true)` when narrowing to `F16` alongside semantic `±Inf` sentinels.
- **`ChunkDirectory::{tile_meta, decode_tile_as_le, decode_box_slot_overlap_as_le}`:** Verified zero-precondition primitives for streaming individual L1-sized sub-chunks into custom user reductions or quantizers.

## Ecosystem & Specifications

- **Zarr v3 (`zarrs`) plugin:** [`lpcodec-zarrs`](https://crates.io/crates/lpcodec-zarrs)
- **Python / NumPy / `numcodecs` / Zarr-Python v3:** [`lpcodec` on PyPI](https://pypi.org/project/lpcodec/)
- **Wire specification:** [`docs/lpcodec1_spec.md`](https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md)
- **Verification & TCB documentation:** [`docs/verification.md`](https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/verification.md)

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
