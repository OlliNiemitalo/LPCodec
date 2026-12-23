# `LPCodec0` Pre-Freeze Benchmark & Ablation Summary

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/lpcodec0_pre_freeze.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/lpcodec0_pre_freeze.md)

Archived empirical baseline of the experimental `LPCodec0` Rust codec ([crates/lpcodec](../../crates/lpcodec)) across all **30 datasets (162.5 MB uncompressed, 1D–5D, `int8`–`float64`, 100% bit-exact round-trip verified)** pinned in [scripts/sample_checksums.json](../../scripts/sample_checksums.json).

Reproduce with:
```sh
cargo run --release -p lpcodec-bench -- --mode baselines
cargo run --release -p lpcodec-bench -- --mode headers
cargo run --release -p lpcodec-bench -- --mode order
cargo run --release -p lpcodec-bench -- --mode flatten
cargo run --release -p lpcodec-bench -- --mode ablations
cargo run --release -p lpcodec-bench -- --mode kalman
```

---

## 1. Aggregate Baselines (30 Datasets, 162.5 MB, Bit-Exact Verified)

Default `LPCodec0` configuration: `Q4` (`coef_shift = 4`), `k_min = 0`, `ShadowMode::ZeroReset`, `KalmanMaMode::Off`, `SubchunkPolicy::CorrelationAware` (`target = 16384`), `OrderStrategy::GreedyForward`, `DeltaPolicy::Auto` (with exact 2nd-order difference), `ChannelMode::Auto` (cross-channel `d0` up to 16, delta-coded `FirstAxis`/`LastAxis` `per_slice_k` up to 256), `MaskCoding::Auto`, `sparse_zero = true`, `dominant_bg = true`, `FloatMode::TotalOrderDecimal`.

| Metric | Zstd-3 | BitShuf (8 KiB MSB) + Zstd-3 | ByteShuf + Zstd-3 | Pcodec-8 (`pco`) | **LPCodec (`LPCodec0`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weighted total ratio** | `1.52x` | `1.67x` | `1.76x` | `1.93x` | **`2.21x`** (`+14.5%` vs. Pco8) |
| **Geometric mean ratio** | `1.85x` | `1.93x` | `2.09x` | `2.36x` | **`2.79x`** (`+18.2%` vs. Pco8) |
| **Single-threaded throughput** | — | — | — | — | `24.4` enc / `93.4` dec MB/s |

### Per-Dataset Bit-Exact Ratios

| Dataset | Dtype | Raw KB | Zstd3 | BShf+Z | BitS+Z | Pco8 | **LPCodec** | b/el | Dec MB/s | Plan |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `jason3_altitude_1d` | `int32` | 137.4 | 1.08x | 2.18x | 2.48x | 14.82x | **12.33x** | 2.59 | 271.0 | `(0)` |
| `jason3_range_ocean_1d` | `int32` | 137.4 | 1.38x | 1.85x | 1.76x | 2.07x | **2.47x** | 12.95 | 217.1 | `(0)` |
| `cloudnet_lidar_beta_2d` | `float32` | 4162.5 | 4.21x | 4.48x | 3.57x | 4.41x | **5.46x** | 5.86 | 423.4 | `(0,1)` |
| `cloudnet_radar_z_2d` | `float32` | 4162.5 | 4.76x | 5.10x | 3.90x | 5.26x | **6.38x** | 5.02 | 354.2 | `(1,0)` |
| `jason3_waveforms_2d` | `int32` | 1664.0 | 2.20x | 2.24x | 2.17x | 2.40x | **2.14x** | 14.93 | 178.9 | `(1,0)` |
| `tropomi_co_2d` | `float32` | 312.4 | 1.72x | 1.81x | 1.57x | 2.08x | **2.25x** | 14.24 | 198.4 | `(0,1)` |
| `tropomi_co_qa_2d` | `float32` | 312.4 | 2.13x | 2.10x | 1.71x | 2.65x | **2.85x** | 11.22 | 190.9 | `(0,1)` |
| `aviris_cuprite_3d` | `int16` | 7168.0 | 1.31x | 1.76x | 1.55x | 1.91x | **2.30x** | 6.95 | 72.0 | `(2,1,0)` |
| `goes18_abi_limb_3d` | `uint16` | 4608.0 | 1.26x | 1.34x | 1.23x | 1.39x | **1.61x** | 9.93 | 74.1 | `(0,2,1)` |
| `goes18_abi_rrqpe_3d` | `uint16` | 4608.0 | 4.00x | 3.46x | 2.47x | 3.56x | **3.63x** | 4.41 | 111.8 | `(1,0,2)` |
| `hls_s30_fmask_3d` | `uint8` | 512.0 | 18.27x | 18.27x | 17.33x | n/a | **10.25x** | 0.78 | 75.4 | `(2,0,1)` |
| `janelia_fibsem_3d` | `uint8` | 2048.0 | 1.48x | 1.48x | 1.22x | n/a | **1.65x** | 4.85 | 32.2 | `(1,2,0)` |
| `noaa_ssh_sla_3d` | `float64` | 3996.0 | 3.47x | 1.25x | 1.16x | 5.92x | **7.71x** | 8.30 | 237.8 | `(0,1,2)` |
| `openneuro_mri_t1w_3d` | `int16` | 6400.0 | 2.00x | 2.33x | 2.40x | 2.54x | **2.85x** | 5.62 | 86.6 | `(0,1,2)` |
| `tessera_scales_3d` | `float32` | 288.0 | 1.19x | 1.39x | 1.35x | 1.43x | **1.43x** | 22.35 | 146.6 | `(2,1,0)` |
| `tropomi_co_ak_3d` | `float32` | 5375.0 | 1.64x | 2.27x | 1.92x | 2.25x | **2.76x** | 11.61 | 174.8 | `(2,0,1)` |
| `cells3d_confocal_4d` | `uint16` | 3840.0 | 1.29x | 1.42x | 1.26x | 1.44x | **1.39x** | 11.53 | 73.6 | `(2,0,1,3)` |
| `cmip6_ocean_thetao_4d` | `float32` | 8640.0 | 1.71x | 2.16x | 1.88x | 2.15x | **3.11x** | 10.28 | 162.6 | `(3,0,2,1)` |
| `cmip6_ocean_thetao_bitround_4d` | `float32` | 8640.0 | 3.20x | 5.01x | 4.71x | 5.03x | **11.03x** | 2.90 | 166.8 | `(3,0,2,1)` |
| `cris_fs_lwir_4d` | `float32` | 12099.4 | 1.14x | 1.46x | 1.47x | 1.50x | **1.73x** | 18.50 | 133.8 | `(3,2,1,0)` |
| `cris_fs_swir_4d` | `float32` | 10749.4 | 1.12x | 1.27x | 1.27x | 1.30x | **1.35x** | 23.66 | 132.9 | `(2,3,0,1)` |
| `goes18_abi_radm_4d` | `int16` | 6144.0 | 1.48x | 1.81x | 2.01x | 2.00x | **3.30x** | 4.85 | 67.5 | `(0,3,2,1)` |
| `hls_s30_ard_4d` | `int16` | 6144.0 | 1.99x | 2.36x | 2.15x | 2.27x | **2.84x** | 5.64 | 107.4 | `(2,1,3,0)` |
| `hls_s30_sits_4d` | `int16` | 8192.0 | 1.26x | 1.53x | 1.46x | 1.66x | **1.87x** | 8.54 | 62.4 | `(2,3,1,0)` |
| `hls_s30_sits_clear_4d` | `int16` | 8192.0 | 2.25x | 2.67x | 2.53x | 2.54x | **3.59x** | 4.45 | 95.4 | `(0,3,2,1)` |
| `openneuro_fmri_bold_4d` | `int16` | 14520.0 | 1.36x | 1.88x | 1.88x | 1.72x | **2.77x** | 5.78 | 72.3 | `(0,1,2,3)` |
| `sentinel1_rtc_4d` | `float32` | 4096.0 | 1.11x | 1.25x | 1.23x | 1.32x | **1.34x** | 23.82 | 124.8 | `(3,2,0,1)` |
| `sentinel2_l2a_4d` | `uint16` | 4096.0 | 1.40x | 1.70x | 1.66x | 1.84x | **1.94x** | 8.23 | 79.4 | `(2,3,0,1)` |
| `tessera_embeddings_4d` | `int8` | 9216.0 | 1.05x | 1.05x | 1.06x | n/a | **1.34x** | 5.95 | 40.7 | `(2,1,3,0)` |
| `wb2_ifs_ens_5d` | `float32` | 8192.0 | 1.08x | 1.19x | 1.14x | 1.20x | **1.25x** | 25.59 | 134.5 | `(2,1,4,0,3)` |

---

## 2. Header Bit-Budget Audit (`--mode headers`)

| Sub-chunk target | Chunk hdr | Mode + Bg | Float meta | Pass coefs | Corner `U_m` | `k` hdrs (delta) | **Total non-payload headers** | **% of compressed bytes** | Mask % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `16384` elems (default) | 1.1 KB | 3.0 KB | 3.5 KB | 44.0 KB | 10.7 KB | 41.8 KB | **101.85 KB** | **`0.14%`** | `0.35%` |
| `4096` elems (`4×` finer) | 1.1 KB | 11.5 KB | 13.1 KB | 161.9 KB | 39.8 KB | 109.7 KB | **329.26 KB** | **`0.46%`** | `0.35%` |

---

## 3. Key Format-Decision Ablations

- **Dimension ordering (`--mode order`, 28 ND datasets):** Mean overhead vs. $O(n!)$ `Exhaustive`: C-order **`+6.79%`**, $O(n)$ `GreedyCorr` **`+0.09%`**, $O(n^2)$ `GreedyForward` **`+0.13%`**.
- **Minimum $k$:** `k_min = 0` vs. legacy C++ `k_min = 7` lifts weighted ratio from `1.966x` $\to$ `2.189x` (`2.421x` $\to$ `2.762x` geomean).
- **Coefficient precision:** `Q4` (`COEF_DIVISOR = 16`) matches or edges `Q5`, `Q6`, and `Q8` across all 30 datasets (`2.189x` vs. `2.186x`).
- **Missing-data gap propagation (`ShadowMode`):** `ZeroReset` matches or beats `FreeRunDamped` and `FreeRunKalman` on 17/18 `nodata` datasets (`+8%` decode speed, zero `i128` divisions).
- **Steady-state Kalman / ARMA(2,$`q`$) (`--mode kalman`):** `MA1(Q4)` saves `-0.48%` weighted bytes (`2.196x` $\to$ `2.206x`) at `3×` slower encode (`24.1` $\to$ `8.1 MB/s`), and `MA2(Q4)` adds `0.00%` over `MA1(Q4)`. Closed for `LPCodec1`.
- **Float modes:** `TotalOrderTz` lifts `BitRound(11)` ocean temperature `2.95x` $\to$ `10.99x`; `E_min` squeeze lifts zero-crossing `wb2_ifs_ens_5d` `1.16x` $\to$ `1.24x`; FPU-free `TotalOrderDecimal` (`soft_ieee_mul_i64`) lifts `noaa_ssh_sla_3d` `1.32x` $\to$ `7.71x` bit-exactly.
- **Sparse-zero & dominant-background (`sparse_zero` + `dominant_bg`):** Lifts `goes18_abi_rrqpe_3d` `2.29x` $\to$ `3.63x` and `hls_s30_fmask_3d` `4.91x` $\to$ `10.25x` (`0.78` b/el) without backward V2V tables.
