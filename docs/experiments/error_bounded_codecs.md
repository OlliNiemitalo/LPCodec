# Comparison Against ZFP, SZ3, SZ (SZ2) & MGARD: Lossless, Error-Bounded Rate–Distortion, Autocorrelation & `NaN` Safety

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/error_bounded_codecs.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/error_bounded_codecs.md)

Reproducible evaluation of frozen **`LPCodec1`** (`crates/lpcodec` `0.1.0`) against four canonical scientific array compressors:
- **`ZFP 1.0.1`** (`LLNL/zfp` via `imagecodecs`: `REVERSIBLE` lossless, `FIXED_ACCURACY`, and `FIXED_PRECISION`),
- **`SZ3 3.4.0`** (`szcompressor/SZ3` `libSZ3c.so`: cubic-spline / Lorenzo interpolation + uniform quantization + Huffman + Zstd; `ABS` and `VR_REL`),
- **`SZ2 2.1.6.2`** (`szcompressor/sz2` `libSZ.so`: block linear regression / Lorenzo + uniform quantization + Huffman + Zstd; `ABS`, `VR_REL`, and logarithmic `PW_REL`),
- **`MGARD 1.7.0`** (`CODARcode/MGARD` `mgard-x` serial CPU `libmgardx_capi.so`: $L^2$-projected multigrid hierarchical finite-element decomposition with $s = \infty$ pointwise $L^\infty$ bounds + Huffman + Zstd; `ABS` and `REL`).

All runs are single-threaded (`OMP_NUM_THREADS=1`, `num_threads=1`) in memory on the reference Intel Core Ultra 5 125H Linux x86-64 host (`rustc 1.96.0-nightly`, `gcc/g++ 15.2.0 -O3`). Raw measurements are stored in [error_bounded_codecs.json](./error_bounded_codecs.json) and reproduced by [scripts/exp_error_bounded_codecs.py](../../scripts/exp_error_bounded_codecs.py) and [scripts/plot_error_bounded_and_seams.py](../../scripts/plot_error_bounded_and_seams.py).

![LPCodec1 vs. ZFP, SZ3, SZ2 & MGARD](../images/error_bounded_vs_competitors.png)

---

## 1. Lossless Mode (`ZFP Reversible`) on Development & Held-Out Suites

Among `ZFP`, `SZ3`, `SZ2`, and `MGARD`, **only `ZFP` provides a bit-exact lossless mode** (`ZFP_MODE_REVERSIBLE`, supporting 1D–4D `int32`, `int64`, `float32`, and `float64`; `SZ3`, `SZ2`, and `MGARD` require strictly positive error bounds `eb > 0`). Every decoded array was verified 100% bit-exact (including `NaN` payloads):

| Suite (All Natively Eligible 1D–4D `i32`/`i64`/`f32`/`f64` Arrays) | Arrays | Raw Size | `ZFP 1.0.1` Reversible | `Zstd-3` | `Blosc2 ByteShf` | `PCodec-8` | **`LPCodec1` Default** |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **Development Corpus Subset** | 21 | 104.44 MB | `1.15x` (`140 / 72 MB/s`) | `1.55x` | `1.72x` | `1.85x` | **`2.05x`** (`55 / 266 MB/s`) |
| **Held-Out Primary Subset** (`ERA5` + `AirQ i64`) | 6 | 80.29 MB | `1.49x` (`155 / 211 MB/s`) | `1.53x` | `1.80x` | **`2.02x`** | `1.86x` (`64 / 285 MB/s`) |
| **Held-Out ARCO-ERA5 3D `float32`** | 4 | 67.11 MB | `1.49x` | `1.56x` | `1.69x` | `1.78x` | **`1.80x`** (`260 MB/s` dec) |

`ZFP Reversible` underperforms on arrays containing `NaN`s (`tropomi_co_qa_2d` `0.94x`, `cloudnet_lidar_beta_2d` `1.04x`, `era5_sst_3d` `1.73x` vs. `LPCodec1` `2.78x`) or wide exponent variations within $4^d$ blocks, because a single `NaN` (`exp = 255`) or high-exponent sample forces the shared block exponent of all $4^d$ values to its maximum.

---

## 2. Error Autocorrelation, Wavenumber PSD, Regional Averaging & Block Seams

### 2.1 2D Smooth Geophysical PDE Testbed (`512 × 512` `float32`, `max_error = 0.005 K`, `Δ = 0.01 K`)

Evaluating all six lossy configurations at the exact same pointwise bound $|\hat{x}_i - x_i| \le 0.005\,\text{K}$ exposes fundamental statistical differences in their reconstruction errors $e = \hat{x} - x$:

| Codec (`max_error = 0.005 K`) | Ratio | Achieved MaxErr | RMSE | Lag-1 `AC1` | Terrace (`∇x̂=0`) | PSD Low/High | `64×64` Box-Mean Excess | Block Seam `BGER` (`p = 4 / 8`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`LPCodec1` Subtractive RPDF** | `21.87x` | `0.00497` | `0.00288` | **`+0.0007`** | **`0.28%`** | **`1.00×`** | **`1.15×`** *(white $1/\sqrt{M}$)* | **`1.00 / 0.99`** |
| `LPCodec1` Undithered | `82.14x` | `0.00497` | `0.00285` | `+0.6450` | `93.48%` | `12.92×` | `4.44×` | `1.01 / 1.02` |
| `ZFP 1.0.1` (`FIXED_ACCURACY`) | `8.30x` | `0.00073`* | `0.00016` | **`+0.4811`** | `8.41%` | `5.01×` | **`16.79×`** | **`2.82`** / `1.98` |
| `SZ3 3.4.0` (`ABS`) | **`791.98x`** | `0.00497` | `0.00216` | **`+0.9839`** | `1.29%` | **`2,331.99×`** | **`17.98×`** | `0.88 / 0.90` |
| `SZ2 2.1.6.2` (`ABS`) | `228.40x` | `0.00436` | `0.00074` | **`+0.7691`** | `1.00%` | `20.37×` | `3.64×` | **`4.31 / 6.10`** |
| `MGARD 1.7.0` ($L^\infty$ `ABS`) | `50.28x` | `0.00180` | `0.00059` | **`+0.9709`** | `6.11%` | **`1,522.81×`** | **`16.01×`** | `1.03` / **`1.27`** |

*(\*`ZFP FIXED_ACCURACY` conservatively truncates bitplanes to guarantee worst-case $L^\infty$ bounds across $4^d$ orthogonal basis vectors, yielding ~7× smaller empirical max error at `8.30x`.)*

Key physical takeaways:
1. **Why spline (`SZ3`), multigrid FE (`MGARD`), block-regression (`SZ2`), and block-transform (`ZFP`) errors are strongly autocorrelated:**
   - **`SZ3`** achieves `792x` on noiseless analytic waves by fitting global cubic splines that approximate smooth wave modes within $\pm e_{\max}$ — making the residual error $e(y, x)$ a smooth low-wavenumber wave (`AC1 = +0.9839`, **`2,332×` more power in low wavenumbers than high wavenumbers**), so averaging over a $64\times 64$ basin ($M = 4,096$) leaves **`17.98×` higher error** than independent noise ($\text{RMSE}/\sqrt{M}$).
   - **`MGARD`** quantizes nodal coefficients of hierarchical tent basis functions spanning $2^\ell$ grid intervals, concentrating error into tent-correlated low wavenumbers (`AC1 = +0.9709`, `1,523×` low/high PSD excess, `16.01×` box-averaging penalty).
   - **`SZ2`** (`6×6` block linear planes) and **`ZFP`** (`4×4` orthogonal transform blocks) inject both positive intra-block correlation (`AC1 = +0.769` and `+0.481`) and **sharp periodic block-boundary gradient spikes** (`Seam BGER = 2.82×` at `ZFP`'s `4×4` borders and `4.31×–6.10×` at `SZ2` block borders).
   - **`LPCodec1` Subtractive RPDF** is the **only** method with flat white error PSD (`1.00×`), zero lag-1 autocorrelation (`+0.0007`), near-zero terracing (`0.28%`), $1/\sqrt{M}$ basin averaging, and zero block-boundary gradient spikes (`BGER = 1.00`).

### 2.2 Real Observational & Reanalysis Dataset Slices (Lag-1 `AC1` & `NaN` Mask Safety)

| Dataset Slice (`max_error`) | `LPCodec1` SubDith (`Ratio` / `AC1`) | `SZ3` `ABS` (`Ratio` / `AC1`) | `ZFP` `ABS`* (`Ratio` / `AC1`) | `MGARD` `ABS`* (`Ratio` / `AC1`) |
| :--- | :---: | :---: | :---: | :---: |
| **CMIP6 abyssal `thetao`** (`0.002 °C`, $t$-lag) | **`30.02x`** / **`+0.0009`** | `8.51x` / `+0.1454` | `4.55x`* / `+0.1446` | `2.96x`* / `+0.3151` |
| **CMIP6 abyssal `thetao`** (`0.005 °C`, $x$-lag) | **`35.73x`** / **`-0.0003`** | `9.59x` / `+0.3619` | `5.05x`* / `+0.1395` | `3.40x`* / `+0.3239` |
| **ERA5 MSLP** (`1.0 Pa`, $x$-lag) | **`7.41x`** / **`+0.0007`** | `5.71x` / `-0.0002` | `2.96x` / `+0.1063` | `3.33x` / **`+0.4449`** |
| **JWST NIRCam SMACS 0723** (`0.001`, $x$-lag) | **`10.07x`** / **`-0.0001`** | `9.48x` / `-0.0001` | `2.56x` / `+0.1215` | `5.21x` / **`+0.2396`** |
| **TROPOMI CO QA** (`0.01`, scan-lag) | **`24.26x`** / **`+0.0052`** | `5.34x` / **`+0.6822`** | `10.28x`* / `+0.1196` | `15.75x`* / **`+0.5914`** |

*(\*Raw `NaN` hazard: passing `NaN`-masked arrays directly to `ZFP FIXED_ACCURACY` or `MGARD` **destroys 100% of the `NaN` mask**, replacing `NaN`s with finite numbers such as `1024.0` or `-4.6×10¹⁶` and corrupting neighbor values on speckled masks; starred `ZFP`/`MGARD` entries therefore impute `NaN`s before compression and evaluate errors on valid pixels, whereas `LPCodec1`, `SZ3`, and `SZ2` operate directly on the raw `NaN`-masked arrays.)*

Notice that **even on white-noise-dominated `era5_mslp_3d` and `jwst_smacs0723_nircam_3d`** — where undithered `LPCodec1` and `SZ3` are naturally self-dithered (`AC1 ≈ 0.000`) — **`ZFP` (`+0.11..+0.12`) and `MGARD` (`+0.24..+0.44`) still inject strong spatial error autocorrelation** because multi-pixel basis truncation couples errors across adjacent grid points.

---

## 3. Matched `Absolute` & Pointwise `Relative` Compression Across Real Datasets

### 3.1 Matched `Absolute` (`max_error`) Across All 9 Evaluated Real Float Datasets

| Dataset | Shape & Dtype | `max_error` | **`LPCodec1` Undith** | **`LPCodec1` SubDith** | `SZ3 3.4` | `SZ2 2.1` | `ZFP 1.0`* | `MGARD 1.7`* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `era5_mslp_3d` | `32×512×256` `f32` | `1.0 Pa` | **`7.63x`** | `7.41x` | `5.71x` | `6.56x` | `2.96x` | `3.33x` |
| `ligo_gw150914_strain_1d` | `1048576` `f64` | `3.5e-23` | **`6.35x`** | `6.34x` | `6.29x` | `6.10x` | `3.65x` | `4.43x` |
| `era5_sst_3d` (canon. `NaN`) | `32×512×256` `f32` | `0.01 K` | **`72.90x`** | **`24.43x`** | `15.19x` | `21.60x` | `5.11x`* | `7.63x`* |
| `cmip6_ocean_thetao_4d` | `4×40×180×360` `f32` | `0.002 °C` | **`12.73x`** | **`12.00x`** | `5.44x` | `6.52x` | `3.44x`* | `1.76x`* |
| `era5_u10_wind_3d` | `32×512×256` `f32` | `0.02 m/s` | **`6.57x`** | `6.47x` | `5.43x` | `5.36x` | `2.91x` | `3.65x` |
| `cris_fs_lwir_4d` | `3×9×30×717` `f32` | `0.018` | **`6.83x`** | `6.79x` | `4.13x` | `5.75x` | `1.70x` | `1.22x` |
| `cris_fs_swir_4d` | `3×9×30×637` `f32` | `0.0021` | **`8.81x`** | `8.72x` | `7.79x` | `7.77x` | `2.18x` | `2.42x` |
| `jwst_smacs0723_nircam_3d` | `3×512×512` `f32` | `0.0005` | **`8.08x`** | `7.98x` | `7.34x` | `7.23x` | `2.31x` | `4.43x` |
| `sdo_hmi_bvec_4d` | `3×15×256×256` `f32` | `2.5 G` | **`7.45x`** | `7.43x` | `6.22x` | `5.34x` | `2.05x` | `2.48x` |

**`LPCodec1` (both undithered and subtractive-dithered) achieves the highest compression ratio on all 9/9 real observational and reanalysis datasets** while also providing FPU-free cross-platform determinism, Verus-proved bounds, `NaN` preservation, and sub-chunk random access.

### 3.2 Pointwise `Relative` Error vs. Value-Range `REL` (`SZ3` / `MGARD`)

`SZ3 3.4.0` removed `SZ2`'s logarithmic pointwise `PW_REL` mode (`errBoundMode 10 not supported`); both `SZ3` `REL` and `MGARD` `REL` bound error relative to the **global array range** (`eb * (max - min)` or `eb * ||x||_∞`), which collapses to a uniform absolute step and **destroys small-amplitude signals in multi-decade fields**:

| Dataset | `keepbits` (`pw_rel` Bound) | **`LPCodec1` Relative** (`Viol%`) | `SZ2` `PW_REL` (`Viol%`) | `SZ3` `VR_REL` (`Viol%`) | `MGARD` `REL` (`Viol%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cloudnet_lidar_beta_2d` ($10^{-11}\dots 10^{-3}$) | `7` (`0.389%`) | **`17.91x`** (`0.0%`) | `12.46x` (`0.0%`) | *`28.26x` (**`91.1%` viol**)* | *`42.67x`* (**`96.3%` viol**) |
| `cloudnet_lidar_beta_2d` ($10^{-11}\dots 10^{-3}$) | `10` (`0.049%`) | **`12.59x`** (`0.0%`) | `9.20x` (`0.0%`) | *`23.44x` (**`91.9%` viol**)* | *`23.54x`* (**`96.2%` viol**) |
| `sentinel1_rtc_4d` (SAR speckle) | `5` (`1.538%`) | **`5.62x`** (`0.0%`) | `5.46x` (`0.0%`) | *`2023x` (**`99.2%` viol**)* | N/A |
| `tessera_scales_3d` (positive scales) | `7` (`0.389%`) | **`5.18x`** (`0.0%`) | `4.81x` (`0.0%`) | *`5.50x` (**`2.5%` viol**)* | *`3.73x` (`0.1%` viol)* |
| `era5_mslp_3d` (`94–105 kPa`) | `10` (`0.049%`) | **`21.28x`** (`0.0%`) | `20.70x` (`0.0%`) | `11.06x` (`0.0%`) | `8.95x` (`0.0%`) |
