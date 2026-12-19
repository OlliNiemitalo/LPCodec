# lpcodec-capi

Panic-safe C99 / C++11 C-ABI bindings (`liblpcodec` + [`include/lpcodec.h`](./include/lpcodec.h)) backed by the Verus-verified **`LPCodec1`** Rust core (`crates/lpcodec`).

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Artifacts Built

Building `lpcodec-capi` (`cargo build --release -p lpcodec-capi`) produces:

- **Header:** `crates/lpcodec-capi/include/lpcodec.h`
- **Linux:** `target/release/liblpcodec.so` and `target/release/liblpcodec.a`
- **macOS:** `target/release/liblpcodec.dylib` and `target/release/liblpcodec.a`
- **Windows (MSVC):** `target/release/lpcodec.dll`, `target/release/lpcodec.dll.lib`, and `target/release/lpcodec.lib`

Prebuilt cross-platform archives (`liblpcodec` + `lpcodec.h` + `lpcodec` CLI) are published on [GitHub Releases](https://github.com/OlliNiemitalo/LPCodec/releases).

## Minimal C99 Example

```c
#include "lpcodec.h"
#include <assert.h>
#include <stdint.h>

int main(void) {
    int16_t samples[64 * 64];
    for (int i = 0; i < 64 * 64; ++i) samples[i] = (int16_t)(i % 500);
    size_t shape[2] = {64, 64};

    lpcodec_encode_config_t cfg;
    lpcodec_encode_config_init(&cfg);

    lpcodec_buffer_t encoded = {0};
    assert(lpcodec_encode(samples, sizeof(samples), LPCODEC_DTYPE_I16,
                          shape, 2, &cfg, &encoded, NULL) == LPCODEC_OK);

    int16_t restored[64 * 64];
    lpcodec_chunk_info_t info;
    assert(lpcodec_decode_into(encoded.data, encoded.len, 64 * 64, 0,
                               restored, sizeof(restored), &info) == LPCODEC_OK);

    /* Reader-side out_dtype conversion (e.g. int16 -> float32 with nodata -> NaN)
       and bounded-memory sub-chunk streaming are available via lpcodec_decode_ex,
       lpcodec_decode_into_ex, lpcodec_box_gather_ex, and lpcodec_decode_subchunks_ex_cb. */
    lpcodec_buffer_free(&encoded);
    return 0;
}
```

## Reader-Side `out_dtype` Rounding & Sub-Chunk Visitor Guide

- **`lpcodec_decode_ex` / `lpcodec_decode_into_ex` / `lpcodec_box_gather_ex`:** Initialize `lpcodec_decode_options_t` via `lpcodec_decode_options_init(&opts)` and set `opts.has_out_dtype = true` to convert decoded sub-chunks inside L1/L3 scratch without allocating a full-chunk source-dtype buffer:
  - `LPCODEC_ROUND_NEAREST_EVEN` *(default)*: IEEE-754 `roundTiesToEven` (lowest MSE).
  - `LPCODEC_ROUND_STOCHASTIC`: Unbiased `Threefry-4x32-12` rounding (`opts.rounding_seed[4]`), recommended when narrowing `F64/F32 -> BF16/F16` prior to spatial/temporal averaging.
  - `LPCODEC_ROUND_TRUNCATE` / `opts.saturate_overflow = true`: Prevents finite float values from overflowing to `±Inf` (protecting semantic `±Inf` sentinels on `F16`).
  - `opts.nodata_to_nan = true`: Maps integer/bit `nodata` sentinels directly to canonical quiet `NaN` on floating-point `out_dtype`.
- **`lpcodec_decode_subchunks_cb` / `lpcodec_decode_subchunks_ex_cb`:** Streams each decoded L1 sub-chunk `(tile_idx, ndim, origin, shape, data_ptr, data_len, user_ctx)` sequentially in `tile_idx` order (while decoding tiles in parallel when `num_threads != 1`) for bounded-memory reductions, GPU staging, or custom block quantization; returning non-zero aborts immediately with `LPCODEC_ERR_CALLBACK_ABORTED`.

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
