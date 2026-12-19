# lpcodec-cli

Zero-`unsafe`, zero-external-dependency command-line interface (`lpcodec`) for encoding, decoding, partial-box slicing, inspecting, and verifying **`LPCodec1`** multi-dimensional array chunks.

> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.

## Installation

```sh
cargo install --path crates/lpcodec-cli
```

Prebuilt standalone binaries for Linux, macOS, and Windows are also attached to [GitHub Releases](https://github.com/OlliNiemitalo/LPCodec/releases).

## Usage

```sh
# Lossless .npy -> .lpc compression and decompression
lpcodec encode temperature.npy -o temperature.lpc --nodata nan --stats
lpcodec decode temperature.lpc -o restored.npy

# Accuracy-bounded compression (Absolute, Relative fractional/dB/keepbits, or CF physical error)
lpcodec encode radiance.npy -o radiance.lpc --abs-error 0.01 --dither auto
lpcodec encode lidar_beta.npy -o lidar_beta.lpc --nodata nan --rel-error 1e-3 --dither auto-with-relative
lpcodec encode pressure.npy -o pressure.lpc --keepbits 10

# Fast header/directory inspection without decoding payload bytes
lpcodec inspect temperature.lpc --json

# Sub-chunk partial box read + reader-side dtype conversion (L1/L3 scratch, zero full-chunk f64 buffer)
lpcodec decode temperature.lpc -o subset_f16.npy --box 0:4,16:48,16:48 --out-dtype bf16 --rounding stochastic
lpcodec decode dem_i16.lpc -o dem_f32.npy --out-dtype f32 --nodata-to-nan

# Raw little-endian binary stream pipeline
lpcodec encode raw.bin -o - --dtype i16 --shape 64,128,128 | lpcodec decode - -o out.raw --format raw

# Bit-exact verification against a reference file
lpcodec verify temperature.lpc --expected temperature.npy
```

## Reader-Side `--out-dtype` & `--rounding` Guidance

Encode-time flags (`--abs-error`, `--rel-error`, `--keepbits`) shrink compressed `.lpc` size, whereas `lpcodec decode --out-dtype <DTYPE>` converts inside L1/L3 sub-chunk scratch (`<= 16 MiB` live packed bytes, zero full-chunk source-dtype buffer) to shrink output file/memory footprint:
- `--rounding nearest-even` *(default)*: IEEE-754 `roundTiesToEven` (lowest pointwise MSE).
- `--rounding stochastic[:HEX128]`: Unbiased `Threefry-4x32-12` rounding — use before spatial/temporal averaging so `bf16`/`f16` rounding bias cancels.
- `--rounding truncate` & `--saturate-overflow`: Clamp finite overflow (e.g. `> 65504` on `f16`) to `±MAX_FINITE` while preserving stored `±Inf` and `NaN`.
- `--nodata-to-nan`: Maps stored integer/bit `nodata` sentinels directly to `NaN` when `--out-dtype` is `f16`, `bf16`, `f32`, or `f64`.

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
