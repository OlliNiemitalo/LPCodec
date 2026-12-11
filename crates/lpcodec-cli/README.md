# lpcodec-cli

Zero-`unsafe`, zero-external-dependency command-line interface (`lpcodec`) for encoding, decoding, partial-box slicing, inspecting, and verifying **`LPCodec1`** multi-dimensional array chunks.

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

# Sub-chunk partial box read (seeks and decodes only intersecting sub-chunks)
lpcodec decode temperature.lpc -o subset.npy --box 0:4,16:48,16:48

# Raw little-endian binary stream pipeline
lpcodec encode raw.bin -o - --dtype i16 --shape 64,128,128 | lpcodec decode - -o out.raw --format raw

# Bit-exact verification against a reference file
lpcodec verify temperature.lpc --expected temperature.npy
```

## License

Licensed under [CC0 1.0 Universal](https://github.com/OlliNiemitalo/LPCodec/blob/main/LICENSE).
