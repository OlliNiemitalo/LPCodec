# `lpcodec-micro` — ESP32-C6 (`RV32IMAC`) & Sensor-Node `LPCodec1` Encoder

`lpcodec-micro` is a `#![no_std]`, `#![forbid(unsafe_code)]`, zero-heap, **zero-FPU** encoder (with a companion single-header C99 implementation in [`include/lpcodec_micro.h`](include/lpcodec_micro.h) for ESP-IDF / Arduino) that emits **100% standard `LPCodec1` sub-chunks and chunks**.

## Target Hardware & Properties

- **Designed for 32-bit RISC-V MCUs without hardware FPU** (such as **Espressif ESP32-C6**, `riscv32imac-unknown-none-elf`, including its 20 MHz LP RISC-V core with 16 KB LP SRAM):
  - **Zero floating-point operations** (`0` soft-float symbols in `.text`).
  - **Zero 64-bit or 128-bit software division helpers** (`0` `__divdi3` / `__udivdi3` calls — every division compiles to a single 32-bit `RV32IMAC` hardware `div` / `divu` instruction).
  - **Zero heap allocation**: uses `< 256 bytes` of stack above the caller's `steps * channels` `i32` working slice.
  - **Strict radio-MTU upper bound**: `encode_subchunk` guarantees `1 <= len <= 1 + N * elem_bytes` via automatic `SC_MODE_RAW` (`0x02`) fallback.
- **Zero-Transcode Cloud Zarr v3 Ingestion**:
  - Each compressed radio packet emitted by `encode_subchunk` is already a canonical byte-aligned `LPCodec1` sub-chunk.
  - An edge gateway or cloud ingester calls `mux_subchunks_to_chunk` to prepend the `LPCodec1` chunk header and `u16` byte-length directory to $K$ packets **without decompressing or re-encoding**, producing a random-access Zarr v3 chunk verified by `lpcodec::decode_array`.
