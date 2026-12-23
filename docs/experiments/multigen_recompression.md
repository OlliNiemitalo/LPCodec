# Multi-Generation Lossy Recompression & `LPCodec-Micro` Gateway Study

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/multigen_recompression.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/multigen_recompression.md)

- **Git base commit:** `c55adb4`
- **Scope:** Curated development corpus only (`tmp/sample_data/*`, zero held-out arrays).

## 1. Summary of Findings

1. **Undithered quantization (`DitherMode::None`) is an exact mathematical projector ($Q(Q(x)) = Q(x)$):**
   Across all 10 generations ($G = 1\dots 10$), `0` bits drift (`hat_x^(G) == hat_x^(1)`) on `IntAbs`, `FloatAbs`, and `FloatRel`, even when `subchunk_shape`, `dim_order`, or `Effort` changes between generations.
2. **Naive multi-generation subtractive dithering (`DitherMode::Auto` `decode -> encode`) causes a $\sqrt{G}$ random walk:**
   Fresh dither seeds inject independent uniform innovations $\varepsilon^{(g)} \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ at every generation, inflating $\mathrm{RMSE}(G) \approx \sqrt{G}\,\mathrm{RMSE}(1)$ (`3.16x` at $G=10$) and violating the pointwise ceiling $e_{\max}$ already at $G = 2$.
3. **Seed reuse is 100% bit-exact idempotent across integers AND IEEE 754 floats — iff `(sc_key, sc_shape)` stay locked:**
   - Leaving `subchunk_shape=None` (`CorrelationAware` auto-shaping) allows Gen 1 quantization to alter lag-1 MAD correlation ratios and pick a different `sc_shape` at $G = 2$, shifting `(tile_id, i_local)` and doubling `MaxErr` even when the chunk seed is identical.
   - Tiny `< 36 B` edge remainder sub-chunks omit the 36-byte `0xA6` header to honor `max_encoded_bytes` (`1 + N * bw`), so re-encoding them with `dither='none'` instead of lossless passthrough can shift off-lattice remainder samples.
   - `reencode_preserving_dither` (`lpcodec.reencode`) solves both without changing the frozen `LPCodec1` wire format: it locks `sc_shape = dir.sc_shape()`, replays each `0xA6` tile's 128-bit `sc_key`, and applies `SubchunkDither::LosslessPassthrough` on non-`0xA6` remainder/fallback tiles — achieving **`0` drifted bits across $G = 1\dots 10$** while upgrading `Effort::Fast -> Effort::Best`.
4. **`LPCodec-Micro` sensor-to-gateway lossy workflows:**
   `LPCodec-Micro` implements undithered odd-step integer quantization (`int_step = 2 * max_err + 1`). At an edge gateway:
   - **Path A (`mux_subchunks_to_chunk`):** zero-transcode framing of MCU packets into a valid `LPCodec1` Zarr chunk (`0` CPU, `0` incremental error).
   - **Path B (`reencode_preserving_dither` or `dither='none'` into 3D/4D Zarr sub-chunks):** merges small `(32, C)` MCU packets into full 3D/4D `Effort::Best` sub-chunks, substantially increasing compression ratio with **`0` incremental error**.
   - **Path C (Trap — naive `encode(..., dither='auto')`):** adds subtractive dither around undithered MCU reconstructions, jumping immediately to `MaxErr <= 2 * e_max` and `+3.0 dB` MSE (`sqrt(2)x` RMSE); `reencode_preserving_dither` automatically detects the absence of `0xA6` headers and forces `DitherMode::None`.

## 2. Multi-Generation Results ($G = 1, 2, 5, 10$)

| Dataset (`Tolerance`) | Mode | $G=1$ Ratio | $G=2$ (`Best`) Ratio | $G=1$ RMSE / MaxErr | $G=2$ RMSE / MaxErr | $G=10$ RMSE / MaxErr | Drifted elems ($G=10$ vs $1$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cmip6_ocean_thetao_4d` (`0.005` abs) | `Dither=None` | `8.52x` | `8.71x` | `0.002869` / `0.00498` | `0.002869` / `0.00498` | `0.002869` / `0.00498` | `0` |
| `cmip6_ocean_thetao_4d` (`0.005` abs) | Naive `Dither=Auto` | `8.28x` | `8.28x` | `0.002871` / `0.00498` | `0.004069` / `0.009869` | `0.009175` / `0.03697` | `24,294` |
| `cmip6_ocean_thetao_4d` (`0.005` abs) | `Seeded` + locked `sc_shape` | `8.26x` | `8.39x` | `0.002871` / `0.00498` | `0.002871` / `0.00498` | `0.002871` / `0.00498` | `0` |
| `cmip6_ocean_thetao_4d` (`0.005` abs) | `lpcodec.reencode` (`Auto`, `Fast->Best`) | `8.25x` | `8.42x` | `0.00289` / `0.00498` | `0.00289` / `0.00498` | `0.00289` / `0.00498` | `0` |
| `noaa_ssh_sla_3d` (`0.0005` abs) | `Dither=None` | `12.31x` | `12.31x` | `0.0002869` / `0.0004977` | `0.0002869` / `0.0004977` | `0.0002869` / `0.0004977` | `0` |
| `noaa_ssh_sla_3d` (`0.0005` abs) | Naive `Dither=Auto` | `10.21x` | `10.20x` | `0.0002868` / `0.000498` | `0.000405` / `0.000991` | `0.0009075` / `0.003564` | `60,493` |
| `noaa_ssh_sla_3d` (`0.0005` abs) | `Seeded` + locked `sc_shape` | `10.21x` | `10.21x` | `0.0002867` / `0.000498` | `0.0002867` / `0.000498` | `0.0002867` / `0.000498` | `0` |
| `noaa_ssh_sla_3d` (`0.0005` abs) | `lpcodec.reencode` (`Auto`, `Fast->Best`) | `10.21x` | `10.21x` | `0.0002873` / `0.000498` | `0.0002873` / `0.000498` | `0.0002873` / `0.000498` | `0` |
| `cloudnet_lidar_beta_2d` (`0.00389105` rel) | `Dither=None` | `10.68x` | `10.68x` | `0.00164` / `0.003867` | `0.00164` / `0.003867` | `0.00164` / `0.003867` | `0` |
| `cloudnet_lidar_beta_2d` (`0.00389105` rel) | Naive `Dither=Auto` | `10.58x` | `10.58x` | `0.00163` / `0.003867` | `0.001631` / `0.003867` | `0.001636` / `0.004845` | `366` |
| `cloudnet_lidar_beta_2d` (`0.00389105` rel) | `Seeded` + locked `sc_shape` | `9.80x` | `9.80x` | `0.001404` / `0.003867` | `0.001404` / `0.003867` | `0.001404` / `0.003867` | `0` |
| `cloudnet_lidar_beta_2d` (`0.00389105` rel) | `lpcodec.reencode` (`Auto`, `Fast->Best`) | `10.58x` | `10.58x` | `0.00163` / `0.003867` | `0.00163` / `0.003867` | `0.00163` / `0.003867` | `0` |
| `goes18_abi_radm_4d` (`3` abs) | `Dither=None` | `6.14x` | `6.14x` | `1.998` / `3` | `1.998` / `3` | `1.998` / `3` | `0` |
| `goes18_abi_radm_4d` (`3` abs) | Naive `Dither=Auto` | `5.70x` | `5.48x` | `2.001` / `3` | `2.83` / `6` | `6.327` / `26` | `245,064` |
| `goes18_abi_radm_4d` (`3` abs) | `Seeded` + locked `sc_shape` | `5.68x` | `5.68x` | `2` / `3` | `2` / `3` | `2` / `3` | `0` |
| `goes18_abi_radm_4d` (`3` abs) | `lpcodec.reencode` (`Auto`, `Fast->Best`) | `5.70x` | `5.70x` | `2` / `3` | `2` / `3` | `2` / `3` | `0` |

### Auto-`subchunk_shape` Drift on Real `jwst_smacs0723_nircam_3d` (`[6, 256, 512]` `float32`, `Seeded(777)`, `max_error = 0.05`)

- **Same seed, `subchunk_shape=None`:** Gen 1 chose `sc_shape = [1, 128, 128]` (`MaxErr = 0.0498`), while Gen 2 chose `sc_shape = [2, 128, 64]` (`MaxErr = 0.0995`, `786,001 / 786,432` pixels shifted; `G=10 MaxErr = 0.1481`).
- **`lpcodec.reencode` (`Fast -> Best`):** `0 / 786,432` pixels shifted across all 10 generations (`MaxErr = 0.0498 <= 0.05`).

## 3. `LPCodec-Micro` Sensor Packet $\to$ Gateway Zarr Results

| Dataset (`int16`) | $e_{\max}$ (`int_step`) | Path A: Zero-transcode 2D Mux | Path B1: `reencode` 2D Merged | Path B2: 4D `Best` (`dither=none`) | Path C (Trap): Naive 4D `dither=auto` ($G=2$ / $G=5$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `goes18_abi_radm_4d` | `3` (`7`) | `4.13x` (`RMSE=2.00`, `|e|<=3`, `0` drift) | `5.27x` (`0` drift) | **`6.15x`** (`RMSE=2.00`, `|e|<=3`, **`0` drift**) | `6.10x` (`RMSE=2.82`, **`|e|<=6`**; $G=5$: `|e|<=15`) |
| `openneuro_fmri_bold_4d` | `5` (`11`) | `2.97x` (`RMSE=3.03`, `|e|<=5`, `0` drift) | `3.06x` (`0` drift) | **`6.73x`** (`RMSE=3.03`, `|e|<=5`, **`0` drift**) | `6.87x` (`RMSE=4.28`, **`|e|<=10`**; $G=5$: `|e|<=25`) |
