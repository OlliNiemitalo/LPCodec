# `LPCodecD` Noise-Floor Calibrated `Tolerance` Benchmark Summary

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/lpcodecd_tolerance.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/lpcodecd_tolerance.md)

Archived bounded-error evaluation of draft **`LPCodecD`** ([crates/lpcodec](../../crates/lpcodec), commit `e3af401`) across all **30 development datasets (162.5 MB uncompressed, ~60M elements, 1D–5D, `int8`–`float64`)** pinned in [scripts/sample_checksums.json](../../scripts/sample_checksums.json).

Reproduce with:
```sh
cargo run --release -p lpcodec-bench -- --mode tolerance
```

---

## 1. Tolerance Modes & Calibration Methodology

All bounded-error modes reuse `LPCodecD`'s **100% FPU-free, deterministic integer decoder** and strictly preserve every `nodata`, `NaN` (including non-canonical payloads), and `±Inf` element bit-for-bit:

- **`Tolerance::Lossless`**: 100% bit-exact (`decode(encode(x)) == Ok(x)`). Overhead of the integer `has_int_step` wire hook in lossless mode is `1 bit` per integer sub-chunk (`~0.0005%`).
- **`Tolerance::Absolute { max_error }`** (`|x_hat - x| <= max_error` in stored array units):
  - **Integers (`I8..U64`)**: native odd integer step `int_step = 2 * floor(max_error) + 1` (exact pigeonhole maximum on $\mathbb{Z}$, dropping $\log_2(2k+1)$ bits/sample, preserving `0 -> 0` exact, decoded via pure-integer `int_quant_inverse`).
  - **Floats (`F16`/`BF16`/`F32`/`F64`)**: routes directly through existing FPU-free `DecimalScale` (`soft_ieee_mul_i64(q, scale_bits)`, `0` new wire bits), enforcing `scale + ulp(max_abs_x) <= 2 * max_error` so finite midpoints have **zero** 1-ULP cracks (`all_ulp_zero = true`).
- **`Tolerance::Relative { keepbits }`** (floats `F16`/`BF16`/`F32`/`F64`, `0` new wire bits):
  - Rounds mantissas via subnormal-safe `bitround_raw` (anchored to the leading `1`-bit on subnormals), guaranteeing exact worst-case relative error $\varepsilon_{\max}(p) = \frac{1}{2^{p+1} + 1}$ down to `keepbits = 0` (`33.3%`), with `LPCodecD`'s `tz` stripping automatically dropping the `M - keepbits` zeroed bits.

Each dataset's tolerance is calibrated to its primary-source physical / instrument noise standard deviation $\sigma$ (or in-file uncertainty variable such as CrIS `ES_NEdNLW`/`ES_NEdNSW`, Cloudnet `Z_error`/`beta_error`, TROPOMI `carbonmonoxide_total_column_precision`, CF `scale_factor`, or NIfTI coil noise):

- **Conservative (`0.5σ` step):** quantization step $\Delta = 0.5\sigma$ (`max_error = 0.25σ`), adding $\Delta^2 / 12 = \sigma^2 / 48$ ($`\approx +1.0\%`$ to RMS noise). Categorical masks (`hls_s30_fmask_3d`), already noise-matched arrays (`jason3_altitude_1d`, `goes18_abi_radm_4d`), already bit-groomed arrays (`cmip6_ocean_thetao_bitround_4d`), and pre-quantized `int8` embeddings (`tessera_embeddings_4d`) stay **`Tolerance::Lossless`** at `0.5σ`.
- **Moderate (`1.0σ` step):** quantization step $\Delta = 1.0\sigma$ (`max_error = 0.50σ`), adding $\Delta^2 / 12 = \sigma^2 / 12$ ($`\approx +4.1\%`$ to RMS noise).

Every single element of all 30 decoded arrays is verified in `--mode tolerance` against exact `nodata`/`NaN`/`±Inf` identity and `|x_hat - x| <= bound`.

---

## 2. Aggregate Summary (30 Datasets, 162.5 MB Uncompressed)

| Operating Point | Compressed Size | Weighted Ratio | Geomean Ratio | vs. Lossless | Single-Thread Enc | Single-Thread Dec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tolerance::Lossless` (bit-exact)** | `72.7 MB` | `2.24x` | `2.83x` | `1.00x` | `26.1 MB/s` | `104.3 MB/s` |
| **Calibrated `0.5σ` (`+1%` RMS noise)** | **`35.8 MB`** | **`4.54x`** | **`6.34x`** | **`2.03x` smaller** | `22.0 MB/s` | `95.6 MB/s` |
| **Calibrated `1.0σ` (`+4%` RMS noise)** | **`28.3 MB`** | **`5.74x`** | **`7.70x`** | **`2.57x` smaller** | `21.9 MB/s` | `95.0 MB/s` |

---

## 3. Complete Per-Dataset Tested Tolerance Levels & Results

| Dataset | Dtype | Noise Regime & Source Basis | Tested `0.5σ` Parameter | Tested `1.0σ` Parameter | `Lossless` | **`0.5σ`** | **`1.0σ`** | `BR(7)` | `0.5σ` Enc (MB/s) | `0.5σ` Dec (MB/s) | `0.5σ` Verified RMSE |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jason3_altitude_1d` | `int32` | Matched (`σ=0.6`, POD `<0.1 mm`) | `Lossless` | `Lossless` | 13.07x | **13.07x** | **13.07x** | n/a | 82.1 | 242.1 | `0.00e0` |
| `jason3_range_ocean_1d` | `int32` | Additive (`σ=3829`, `0.38 m` Ku-band) | `Abs(957.25)` (`step=1915`) | `Abs(1914.5)` (`step=3829`) | 2.47x | **6.75x** | **7.93x** | n/a | 53.6 | 201.0 | `5.50e2` |
| `cloudnet_lidar_beta_2d` | `float32` | Multiplicative (`beta_error=0.5 dB`, 8 dec) | `Rel(keepbits=7)` | `Rel(keepbits=5)` | 5.48x | **17.80x** | **24.21x** | 17.80x | 90.4 | 438.9 | `4.65e-8` |
| `cloudnet_radar_z_2d` | `float32` | Additive (`Z_error=0.15 dBZ`) | `Abs(0.0375)` | `Abs(0.075)` | 6.40x | **22.62x** | **26.59x** | 22.51x | 66.9 | 303.4 | `2.17e-2` |
| `jason3_waveforms_2d` | `int32` | Additive floor (`σ=15` pre-gate thermal) | `Abs(3.75)` (`step=7`) | `Abs(7.5)` (`step=15`) | 2.14x | **2.63x** | **2.88x** | n/a | 35.2 | 159.4 | `1.91e0` |
| `tropomi_co_2d` | `float32` | Additive (`CO_precision=9.8e-4 mol/m²`) | `Abs(2.45e-4)` | `Abs(4.9e-4)` | 2.26x | **11.15x** | **14.05x** | 8.19x | 13.6 | 161.7 | `1.42e-4` |
| `tropomi_co_qa_2d` | `float32` | Additive (`0.01` QA discretization) | `Abs(0.005)` | `Abs(0.01)` | 2.86x | **40.93x** | **37.36x** | 9.79x | 9.8 | 271.7 | `2.53e-3` |
| `aviris_cuprite_3d` | `int16` | Additive (`σ=14.5 DN`, SNR ~500) | `Abs(3.625)` (`step=7`) | `Abs(7.25)` (`step=15`) | 2.35x | **3.73x** | **4.73x** | n/a | 17.8 | 81.3 | `1.99e0` |
| `goes18_abi_limb_3d` | `uint16` | Additive (`σ=258`, ACHA HT `79 m`) | `Abs(64.5)` (`step=129`) | `Abs(129.0)` (`step=259`) | 1.62x | **3.73x** | **4.52x** | n/a | 14.8 | 69.1 | `3.71e1` |
| `goes18_abi_rrqpe_3d` | `uint16` | Additive (`σ=65`, QPE `0.1 mm/h`) | `Abs(16.25)` (`step=33`) | `Abs(32.5)` (`step=65`) | 3.63x | **6.08x** | **6.96x** | n/a | 16.5 | 109.1 | `4.72e0` |
| `hls_s30_fmask_3d` | `uint8` | Categorical bitmask (exact required) | `Lossless` | `Lossless` | 10.23x | **10.23x** | **10.23x** | n/a | 9.3 | 72.3 | `0.00e0` |
| `janelia_fibsem_3d` | `uint8` | Additive (`σ=3.6 DN` EM noise) | `Abs(1.0)` (`step=3`) | `Abs(2.0)` (`step=5`) | 1.70x | **2.48x** | **3.03x** | n/a | 10.4 | 37.8 | `8.17e-1` |
| `noaa_ssh_sla_3d` | `float64` | Additive (`σ=0.008 m`, `1e-4 m` grid) | `Abs(0.002)` | `Abs(0.004)` | 7.82x | **18.45x** | **23.64x** | 8.05x | 48.8 | 268.3 | `1.16e-3` |
| `openneuro_mri_t1w_3d` | `int16` | Additive (`σ=8.5 DN` coil thermal) | `Abs(2.125)` (`step=5`) | `Abs(4.25)` (`step=9`) | 2.91x | **4.51x** | **5.62x** | n/a | 18.9 | 86.8 | `1.42e0` |
| `tessera_scales_3d` | `float32` | Multiplicative (positive scale factors) | `Rel(keepbits=10)` | `Rel(keepbits=7)` | 1.44x | **3.48x** | **5.18x** | 5.18x | 14.8 | 174.3 | `1.16e-5` |
| `tropomi_co_ak_3d` | `float32` | Additive (`σ=0.005` averaging kernel) | `Abs(0.00125)` | `Abs(0.0025)` | 2.76x | **15.34x** | **17.15x** | 17.25x | 32.2 | 146.8 | `7.22e-4` |
| `cells3d_confocal_4d` | `uint16` | Shot-noise floor (`σ_0=133` low-signal) | `Abs(33.25)` (`step=67`) | `Abs(66.5)` (`step=133`) | 1.41x | **3.00x** | **3.66x** | n/a | 20.6 | 75.4 | `1.93e1` |
| `cmip6_ocean_thetao_4d` | `float32` | Additive (`σ=0.004 °C` ocean temp) | `Abs(0.001)` | `Abs(0.002)` | 3.11x | **10.76x** | **12.43x** | 21.78x | 33.1 | 145.2 | `5.77e-4` |
| `cmip6_ocean_thetao_bitround_4d` | `float32` | Pre-groomed `BitRound(11)` | `Lossless` | `Rel(keepbits=9)` | 11.17x | **11.17x** | **15.07x** | 21.78x | 39.8 | 183.7 | `0.00e0` |
| `cris_fs_lwir_4d` | `float32` | Additive (`ES_NEdNLW=0.072`) | `Abs(0.018)` | `Abs(0.036)` | 1.74x | **6.81x** | **8.54x** | 11.85x | 25.8 | 112.4 | `1.04e-2` |
| `cris_fs_swir_4d` | `float32` | Additive (`ES_NEdNSW=0.0084`, 0-cross) | `Abs(0.0021)` | `Abs(0.0042)` | 1.36x | **8.80x** | **11.70x** | 4.22x | 28.0 | 116.9 | `1.21e-3` |
| `goes18_abi_radm_4d` | `int16` | Additive (`σ=1.8 DN`, 12-bit NEdT) | `Lossless` | `Abs(1.0)` (`step=3`) | 3.38x | **3.38x** | **4.75x** | n/a | 20.2 | 80.1 | `0.00e0` |
| `hls_s30_ard_4d` | `int16` | Additive (`σ=15 DN`, CF `scale=1e-4`) | `Abs(3.75)` (`step=7`) | `Abs(7.5)` (`step=15`) | 2.85x | **4.15x** | **5.03x** | n/a | 32.2 | 107.5 | `2.00e0` |
| `hls_s30_sits_4d` | `int16` | Additive (`σ=15 DN`, CF `scale=1e-4`) | `Abs(3.75)` (`step=7`) | `Abs(7.5)` (`step=15`) | 1.89x | **2.83x** | **3.47x** | n/a | 16.7 | 68.2 | `2.00e0` |
| `hls_s30_sits_clear_4d` | `int16` | Additive (`σ=15 DN`, CF `scale=1e-4`) | `Abs(3.75)` (`step=7`) | `Abs(7.5)` (`step=15`) | 3.64x | **5.64x** | **7.04x** | n/a | 22.0 | 106.9 | `2.00e0` |
| `openneuro_fmri_bold_4d` | `int16` | Additive (`σ=8.5 DN` coil/physio) | `Abs(2.125)` (`step=5`) | `Abs(4.25)` (`step=9`) | 2.84x | **4.60x** | **5.71x** | n/a | 18.4 | 79.8 | `1.41e0` |
| `sentinel1_rtc_4d` | `float32` | Multiplicative (SAR speckle `1.5 dB`) | `Rel(keepbits=5)` | `Rel(keepbits=4)` | 1.35x | **5.62x** | **6.79x** | 4.16x | 38.3 | 146.4 | `8.78e-3` |
| `sentinel2_l2a_4d` | `uint16` | Additive (`σ=15 DN`, CF `scale=1e-4`) | `Abs(3.75)` (`step=7`) | `Abs(7.5)` (`step=15`) | 1.97x | **3.00x** | **3.73x** | n/a | 15.7 | 78.5 | `2.00e0` |
| `tessera_embeddings_4d` | `int8` | Already quantized `int8` embeddings | `Lossless` | `Abs(1.0)` (`step=3`) | 1.37x | **1.37x** | **1.88x** | n/a | 11.6 | 44.1 | `0.00e0` |
| `wb2_ifs_ens_5d` | `float32` | Additive (`σ=0.1 m/s` `u10`, 0-cross) | `Abs(0.025)` | `Abs(0.05)` | 1.25x | **5.44x** | **6.52x** | 3.34x | 24.6 | 106.8 | `1.44e-2` |

---

## 4. Key Findings for Reporting

1. **Both `Absolute` and `Relative` are required across scientific modalities:**
   - On zero-crossing additive `float32`/`float64` datasets (`cris_fs_swir_4d`, `wb2_ifs_ens_5d`, `tropomi_co_2d`, `noaa_ssh_sla_3d`), native `Absolute` via `DecimalScale` outperforms `BitRound(7)` by **`1.4×` to `2.3×`** while respecting the exact physical detector floor near zero.
   - On multi-decade multiplicative fields (`cloudnet_lidar_beta_2d` spanning $10^{-11}\dots 10^{-3}$, `sentinel1_rtc_4d` SAR speckle), `Relative` (`BitRound` + `tz`) preserves constant-dB relative accuracy across all decades (`17.80x–24.21x` on lidar at `439 MB/s` decode; `5.62x–6.79x` on SAR).
2. **Native 1-bit `int_step` unlocks `1.5×–3.2×` extra compression on over-scaled CF integers:**
   - Archives storing noisy measurements on fine CF integer grids (`jason3_range_ocean_1d` `2.47x -> 6.75x/7.93x`, `goes18_abi_limb_3d` `1.62x -> 3.73x/4.52x`, `cells3d_confocal_4d` `1.41x -> 3.00x/3.66x`, `openneuro_*` `2.84x -> 4.60x/5.71x`, `hls_s30_*` `+45–95%`) drop wasted sensor-noise LSBs without altering array dtype or introducing FPU operations in the decoder.
3. **1-ULP midpoint-crack elimination is critical for `DecimalScale` float quantization:**
   - Accounting for `ulp(max_abs_x)` when selecting `scale_bits` (`scale + ulp(max_abs_x) <= 2 * max_error`) eliminated `6,098` midpoint misses on `noaa_ssh_sla_3d` (`10.00x -> 18.45x` at `0.5σ`, `14.84x -> 23.64x` at `1.0σ`) and `82` misses across five `float32` datasets.
4. **Empirical RMSE matches uniform quantization theory ($\Delta / \sqrt{12} \approx 0.144\sigma$ at `0.5σ`):**
   - E.g. `jason3_range_ocean_1d` (`550 / 3829 = 0.144`), `cris_fs_swir_4d` (`1.21e-3 / 0.0084 = 0.144`), `noaa_ssh_sla_3d` (`1.16e-3 / 0.008 = 0.145`), `wb2_ifs_ens_5d` (`0.0144 / 0.1 = 0.144`), confirming minimal ~`1%` RMS noise inflation at `2.03×` total size reduction.

---

## 5. Addendum: Astrophysics Modality Expansion (`--domain astrophysics` & Full 36-Dataset Corpus, `200.6 MB`)

Expanding the scalar corpus with 6 native observatory datasets (`38.1 MB`) across gravitational waves (`LIGO`), spherical `NESTED` HEALPix CMB (`WMAP`), RFI-masked radio dynamic spectra (`CHIME/FRB`), multi-filter space-telescope sky+PSF imaging and IFU spectroscopy (`JWST`), and solar photospheric vector magnetograms (`SDO/HMI` Zarr):

### 5.1 Lossless & `fpack`-Style Physical Noise-Floor Tolerance on Astrophysics (`38.1 MB`)

| Dataset | Dtype | Primary-Source Noise $\sigma$ | `Zstd3` | `BShf+Z` | `Pco8` | **`LPCodecD` Lossless** | **`0.5σ` (`q=2`)** | **`1.0σ` (`q=1`)** | `BR(7)` | `0.5σ` RMSE |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ligo_gw150914_strain_1d` | `float64` | `1.4e-22` (30–300 Hz bucket ASD) | 1.04x | 1.18x | **1.21x** | **1.21x** | **6.35x** | **7.05x** | 8.34x | `2.02e-23` |
| `wmap_cmb_healpix_1d` | `float32` | `0.061 mK` ($\sigma_0 / \sqrt{N_{\text{obs}}}$) | 1.08x | 1.18x | **1.21x** | **1.21x** | **9.05x** | **12.25x** | 3.07x | `8.81e-3` |
| `chime_frb_waterfall_2d` | `float64` | `10.4 Jy·ms` (off-pulse radiometer) | 2.42x | **2.64x** | 2.61x | 2.61x | **42.92x** | **59.97x** | 13.04x | `1.49e0` |
| `jwst_smacs0723_nircam_3d` | `float32` | `0.0020 MJy/sr` (in-file `ERR`) | 1.17x | 1.43x | 1.58x | **1.59x** | **7.20x** | **8.91x** | 7.75x | `2.88e-4` |
| `jwst_stephans_quintet_ifu_3d` | `float32` | `12.2 MJy/sr` (in-file `ERR`) | 1.90x | 1.95x | 2.03x | **2.19x** | **17.50x** | **22.55x** | 5.51x | `1.76e0` |
| `sdo_hmi_bvec_4d` | `float32` | `10.0 G` (HMI Zeeman photon floor) | 1.25x | 1.33x | 1.34x | **1.39x** | **7.43x** | **9.11x** | 3.41x | `1.44e0` |
| **Astrophysics Total (`38.1 MB`)** | | **Weighted / Geomean** | 1.41x / 1.40x | 1.53x / 1.55x | 1.57x / 1.59x | **`1.61x` / `1.63x`** | **`10.08x` / `11.50x`** | **`12.43x` / `14.55x`** | — | — |
| **All 36 Scalar Datasets (`200.6 MB`)** | | **Weighted / Geomean** | 1.49x / 1.77x | 1.71x / 1.99x | 1.84x / 2.20x | **`2.09x` / `2.59x`** | **`5.10x` / `6.99x`** | **`6.44x` / `8.55x`** | — | — |

- **Zero-tuning generalization:** Without changing a single parameter or heuristic of `LPCodecD`, `SignSplitCenteredMag` automatically lifted zero-crossing astrophysics arrays over `TotalOrderTzSqueeze` (`wmap_cmb_healpix_1d` `1.12x -> 1.21x`, `sdo_hmi_bvec_4d` `1.28x -> 1.39x`, `chime_frb_waterfall_2d` `2.50x -> 2.61x`), beating `Pcodec-8` (`1.61x vs 1.57x` weighted) at `193.2 MB/s` single-threaded decode.
- **Connection to astronomical `fpack` quantization (Pence et al., PASP 2009/2010):** On zero-crossing sky-background / magnetogram / IFU / CMB arrays (`wmap`, `chime_frb`, `jwst_stephans_quintet_ifu_3d`, `sdo_hmi_bvec_4d`), `Tolerance::Absolute` at `0.5σ` (`q = 2` in `fpack` notation, adding only `+1%` to sky RMS noise while preserving $>10^5:1$ star cores) compresses **`2.2×` to `3.3×` smaller than `BitRound(7)`** (`10.08x` weighted = `6.27×` smaller than lossless!).

