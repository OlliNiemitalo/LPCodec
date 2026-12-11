# lpcodec

Formally verified, FPU-free, zero-dependency Rust core implementing the frozen **`LPCodec1`** multi-dimensional linear-predictive array chunk codec.

## Features

- **True N-D linear prediction (`0D`–`15D`):** Automatic axis ordering (`Effort::Fast`, `Default`, `Best`), correlation-aware sub-chunking, recursive anchor peeling, and native `NaN` / `±Inf` / `nodata` mask coding.
- **12 scalar scientific dtypes:** `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `F16`, `BF16`, `F32`, `F64`.
- **Lossless, accuracy-bounded & zero-degradation recompression modes:** Bit-exact `Lossless`, `Absolute`, `Relative` (`keepbits`, `relative_max_error`, `relative_db`), `from_cf_physical_error`, `from_scale_offset_error`, `from_noise_sigma`, heteroscedastic per-element maps (`encode_array_heteroscedastic`, `encode_array_noise_sigma_map`), and wire-compatible dither-seed replay (`reencode_preserving_dither`, `encode_array_with_subchunk_dither`, `ChunkDirectory::subchunk_dither_keys`).
- **Sub-chunk partial decoding & deterministic parallelism:** Byte-aligned sub-chunks with a compact byte-length directory enable coordinate-list (`plan_partial_decode` / `gather_partial_decode_with_threads`) and axis-aligned box (`plan_box_partial_decode` / `gather_box_partial_decode_with_threads`) partial chunk reads, with byte-identical output across thread counts.
- **Deductively verified in Verus (`2,876 verified, 0 errors`):** Zero `unsafe`, zero `assume`/`admit`, zero runtime dependencies (`vstd` proof annotations erase completely under standard `rustc`). Proved crash-free, overflow-free, sound, and complete on arbitrary untrusted `&[u8]`.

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
```

## Ecosystem & Specifications

- **Zarr v3 (`zarrs`) plugin:** [`lpcodec-zarrs`](https://crates.io/crates/lpcodec-zarrs)
- **Python / NumPy / `numcodecs` / Zarr-Python v3:** [`lpcodec` on PyPI](https://pypi.org/project/lpcodec/)
- **Wire specification:** [`docs/lpcodec1_spec.md`](https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md)
- **Verification & TCB documentation:** [`docs/verification.md`](https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/verification.md)

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
