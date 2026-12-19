# `lpcodec-micro` — ESP32-C6 (`RV32IMAC`) & Sensor-Node `LPCodec1` Encoder

`lpcodec-micro` is a `#![no_std]`, `#![forbid(unsafe_code)]`, zero-heap, **zero-FPU** encoder (with a companion single-header C99 implementation in [`include/lpcodec_micro.h`](include/lpcodec_micro.h) for ESP-IDF / Arduino) that emits **100% standard `LPCodec1` sub-chunks and chunks**.

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Target Hardware & Properties

- **Designed for 32-bit RISC-V MCUs without hardware FPU** (such as **Espressif ESP32-C6**, `riscv32imac-unknown-none-elf`, including its 20 MHz LP RISC-V core with 16 KB LP SRAM):
  - **Zero floating-point operations** (`0` soft-float symbols in `.text`).
  - **Zero 64-bit or 128-bit software division helpers** (`0` `__divdi3` / `__udivdi3` calls — every division compiles to a single 32-bit `RV32IMAC` hardware `div` / `divu` instruction).
  - **Zero heap allocation**: uses `< 256 bytes` of stack above the caller's `steps * channels` `i32` working slice.
  - **Strict radio-MTU upper bound**: `encode_subchunk` guarantees `1 <= len <= 1 + N * elem_bytes` via automatic `SC_MODE_RAW` (`0x02`) fallback.
- **Zero-Transcode Cloud Zarr v3 Ingestion**:
  - Each compressed radio packet emitted by `encode_subchunk` is already a canonical byte-aligned `LPCodec1` sub-chunk.
  - An edge gateway or cloud ingester calls `mux_subchunks_to_chunk` to prepend the `LPCodec1` chunk header and `u16` byte-length directory to $K$ packets **without decompressing or re-encoding**, producing a random-access Zarr v3 chunk verified by `lpcodec::decode_array`.

## Lossy Mode (`int_step`) & Gateway Re-Encoding

- `lpcodec-micro` supports odd-step uniform integer quantization (`MicroConfig::int_step = 2 * max_err + 1` across `I8`–`U32`, guaranteeing `|x_hat - x| <= max_err` with exact `0 -> 0` preservation and automatic Mersenne-step avoidance), omitting floating-point types and `0xA6` subtractive dithering to keep the `RV32IMAC` binary in `3.8–9.9 KiB`.
- **Avoiding incremental gateway error:**
  - **Zero-transcode muxing (`mux_subchunks_to_chunk`):** `0` incremental error, `0` transcode CPU.
  - **Re-chunking into larger 3D/4D Zarr sub-chunks (`lpcodec::reencode_preserving_dither` or `DitherMode::None`):** Because MCU reconstructions already sit on the exact odd lattice `clamp(q * s)`, re-encoding at the same `max_error` with `reencode_preserving_dither` (which automatically detects zero `0xA6` headers and forces `DitherMode::None`) or explicit `DitherMode::None` (`dither="none"` in Python) boosts compression ratio (`+49%` on GOES-18 ABI 4D, `+127%` on OpenNeuro fMRI 4D) with **`0` incremental error**. Do **not** re-encode decoded lossy MCU streams with `DitherMode::Auto`, which adds subtractive dither around already-quantized levels (`MaxErr <= 2 * max_err`, `+3 dB` MSE).

