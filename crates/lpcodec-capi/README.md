# lpcodec-capi

Panic-safe C99 / C++11 C-ABI bindings (`liblpcodec` + [`include/lpcodec.h`](./include/lpcodec.h)) backed by the Verus-verified **`LPCodec1`** Rust core (`crates/lpcodec`).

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

    lpcodec_buffer_free(&encoded);
    return 0;
}
```

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
