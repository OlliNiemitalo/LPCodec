# lpcodec-zarrs

Zarr v3 ([`zarrs`](https://crates.io/crates/zarrs)) `ArrayToBytes` and sub-chunk partial-decode codec adapter for the formally verified **`LPCodec1`** array codec ([`lpcodec`](https://crates.io/crates/lpcodec)).

## Features

- **Automatic `zarrs` plugin registration:** Registers `"lpcodec"` (and URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`) via `inventory`, so `Array::open` automatically resolves `LPCodec1`-encoded Zarr v3 arrays — fully interoperable with the Python `lpcodec` Zarr v3 codec.
- **All 12 scalar dtypes + complex arrays:** `int8`..`uint64`, `float16`, `bfloat16`, `float32`, `float64`, plus zero-copy `complex64` and `complex128` via trailing `(..., 2)` `[Re, Im]` mapping.
- **Lossless, bounded-error & subtractive dithering:** Full JSON metadata support for `lossless`, `absolute`, `relative_keepbits`, `relative_max_error`, `relative_db`, and `noise_sigma` tolerances alongside `Threefry-4x32-12` subtractive dithering (`auto`, `seeded`, etc.) and `fill_value` `nodata` mapping.
- **Sub-chunk partial reads:** Implements `ArrayPartialDecoderTraits` (`partial_read: true`, `partial_decode: true`), reading a compact header prefix and fetching/decoding only the ND sub-chunks intersecting a requested slice or coordinate subset.

## Quick Start

```rust
use std::sync::Arc;
use lpcodec_zarrs::LpcodecCodec;
use zarrs::array::{ArrayBuilder, FillValue, data_type};
use zarrs::storage::store::MemoryStore;

let store = Arc::new(MemoryStore::new());
let array = ArrayBuilder::new(
    vec![64, 64],
    vec![64, 64],
    data_type::float32(),
    FillValue::from(f32::NAN),
)
.array_to_bytes_codec(Arc::new(LpcodecCodec::default()))
.build(store.clone(), "/temperature")?;
array.store_metadata()?;
```

## Links

- **Core crate:** [`lpcodec`](https://crates.io/crates/lpcodec)
- **Python / Zarr-Python v3 bindings:** [`lpcodec` on PyPI](https://pypi.org/project/lpcodec/)
- **Wire specification:** [`docs/lpcodec1_spec.md`](https://github.com/OlliNiemitalo/LPCodec/blob/main/docs/lpcodec1_spec.md)

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
