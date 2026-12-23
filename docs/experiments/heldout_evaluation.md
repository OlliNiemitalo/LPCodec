# Final Held-Out Evaluation Report: Frozen `LPCodec1` vs. Zstd, Blosc2-Zstd, PCodec, FLAC & CCSDS 123.0-B-2

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/heldout_evaluation.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/heldout_evaluation.md)

## 1. Evaluation Protocol & Anti-Overfitting Guarantee

To evaluate **`LPCodec1`** without development-corpus overfitting, all 16 benchmark arrays in this report (`232.54 MB` uncompressed, 1D–3D, `uint8`/`int16`/`uint16`/`int64`/`float32`) were kept **strictly unseen during development** and are **100% disjoint** from LPCodec's 40-array development corpus ([docs/sample_datasets.md](../sample_datasets.md)). Five groups are drawn directly from the repositories or canonical benchmark suites of the five compared codecs, plus a sixth unordered categorical land-cover classification map to test a modality outside LPCodec's ordinal-signal design target:

- **CCSDS 123.0-B-2 (3D Hyperspectral):** AVIRIS Indian Pines (`200 × 145 × 145` `uint16`), AVIRIS Salinas Valley (`204 × 512 × 217` `int16`), and ROSIS-03 Pavia University (`103 × 610 × 340` `uint16`) in standard BSQ order (`mhaut/HSI-datasets`).
- **Zstd (Silesia Corpus 16-bit Medical):** Silesia `mr` DICOM 3D MRI volume (`19 × 512 × 512` `uint16`) and Silesia `x-ray` 2D medical X-ray (`2230 × 1900` `uint16`).
- **Blosc2 (ARCO-ERA5 3D `float32`):** 32-step (`32 × 512 × 256` `float32`) slabs of four ERA5 variables used in `Blosc/python-blosc2`'s benchmark suite: `mean_sea_level_pressure`, `10m_u_component_of_wind` (zero-crossing), `total_precipitation_6hr` (sparse-zero + 6.2% `NaN`), and `sea_surface_temperature` (30.5% land `NaN`).
- **PCodec (`pcodec/pcodec`, arXiv:2502.06112):** Four primary numeric columns (`823,743` rows, zero nulls) from Devin Smith's Air Quality Parquet (`timestamp` `int64`, `KafkaTimestamp` `int64`, `pm_2_5` `int16`, `p_0_3` `int16`).
- **FLAC (Xiph.org CC-BY 48 kHz 16-bit PCM):** 60 seconds (`t = 120s..180s`) of Xiph.org's Elephants Dream 48 kHz 16-bit audio as both stereo 2D (`2,880,000 × 2` `int16`) and left-channel mono 1D (`2,880,000` `int16`).
- **Categorical 2D Land Cover (ESA WorldCover 2021 v200):** A `4096 × 4096` `uint8` (`16.78 MB`) 10 m land-cover classification crop (`N60E024`, southern Finland) containing 9 unordered nominal class IDs (`10` tree cover `63.6%`, `40` cropland `24.9%`, `30` grassland `5.5%`, `50` built-up `3.7%`, `80` water `1.4%`, `90` wetland `0.5%`, plus shrub/bare/moss).

Frozen `LPCodec1` (`b"LPCodec1"`, Verus-verified `3,243 verified, 0 errors`; see [docs/verification.md](../verification.md)) was evaluated **as-is with zero code or heuristic changes**. Every codec run verified **100% bit-exact lossless round-trip reconstruction** before recording size and timing (median of 3 uncontended runs; single run when `encode + decode > 1.5s`; across 5 independent full-suite repetitions, `LPCodec1 Default` runs at `41.6 ± 0.3 / 172.2 ± 1.4 MB/s` 1T and `282.8 ± 5.6 / 943.1 ± 55.8 MB/s` MT).

### Host, Toolchain & Baseline Versions

- **Host:** Intel Core Ultra 5 125H (`18` logical CPUs, `61.0 GiB` RAM), Ubuntu 26.04.1 LTS (Linux `7.0.0-43-generic`, `x86_64`)
- **Compilers:** `rustc 1.96.0-nightly (23903d01c 2026-03-26)`, `gcc 15.2.0` (`-O3`)
- **Codec implementations:**
  - **`LPCodec1`**: `lpcodec 0.1.0` (`--release` portable `x86-64`, `Effort::Fast`/`Default`/`Best`, `num_threads=1` and `num_threads=0` Auto MT)
  - **`Zstd`**: `zstandard 0.26.0` (C `libzstd`, levels `3` and `9`, 1T)
  - **`Blosc2-Zstd`**: `blosc2 4.17.0` (C-Blosc2, `Codec.ZSTD` level `3`, `filters=[Filter.SHUFFLE]` and `filters=[Filter.BITSHUFFLE]`, 1T and 18T)
  - **`PCodec`**: `pcodec 1.1.0` (Rust `pco` v1, level `8` default, 1T)
  - **`FLAC`**: `soundfile 0.14.0` (`libsndfile 1.2.2` / `libFLAC`, default compression, 1T; evaluated on all 9 16-bit integer arrays, with bijective `^ 0x8000` mapping for `uint16` outside the timer)
  - **`CCSDS 123.0-B-2`**: `Daniel-BG/CCSDS-123.0-B-2` C reference (`gcc -O3`, lossless defaults `P=3`, `WIDE_NEIGHBOR_ORIENTED`, full prediction, Hybrid Entropy Coder, `depth=16`, 1T; evaluated on all 5 2D/3D 16-bit imaging arrays; note that this reference omits the ~16-byte Issue 2 file header, slightly favoring CCSDS 123.0-B-2 by `<0.001%`)
  - **`PNG`**: `imagecodecs 2026.11.11` (`libpng`, levels `6` default and `9`, 1T; evaluated on all natively applicable 2D `uint8`/`uint16` grayscale images: `esa_worldcover_2d` 8-bit and `silesia_xray_2d` 16-bit)
  - **`ZFP`**: `imagecodecs 2026.11.11` (`zfp 1.0.1`, `ZFP_MODE_REVERSIBLE` lossless, 1T; evaluated on all natively applicable 1D–4D `int32`/`int64`/`float32`/`float64` arrays)

Full raw measurements and host metadata are archived in [heldout_results.json](./heldout_results.json) and can be reproduced with [scripts/prepare_heldout.py](../../scripts/prepare_heldout.py), [scripts/bench_heldout.py](../../scripts/bench_heldout.py), and [scripts/plot_heldout.py](../../scripts/plot_heldout.py).

---

## 2. Visual Summary

![Held-out lossless compression ratios across 5 codec publication domains](../images/heldout/heldout_ratios_by_domain.png)

![Held-out compression ratio vs. decode throughput Pareto frontier](../images/heldout/heldout_pareto.png)

---

## 3. Aggregate Results by Suite

> **Metrics:** Compression ratio is **`∑ uncompressed bytes / ∑ compressed bytes`** (higher is better; e.g., `2.39x` = `41.8%` of original size), i.e., the exact reciprocal of total compressed bytes divided by total uncompressed bytes across the suite. Throughput (`MB/s`) is uncompressed decimal megabytes per second (`10⁶ bytes/s`), `∑ uncompressed / (10⁶ · ∑ elapsed_s)`, reported for 1 thread (`1T`) and multi-threaded (`MT`).

### 3.1 All 16 Held-Out Arrays (`232.54 MB`, 1D–3D, `u8`/`i16`/`u16`/`i64`/`f32`)

| Codec | Threads | Ratio | Enc MB/s | Dec MB/s | Compressed MB |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **`LPCodec1` (Best)** | 1T / MT | **`2.41x`** | 37.4 / 263.5 | 170.4 / 875.2 | **96.64** |
| **`LPCodec1` (Default)** | 1T / MT | **`2.39x`** | 41.9 / 284.4 | 171.3 / 873.3 | **97.36** |
| **`LPCodec1` (Fast)** | 1T / MT | `2.38x` | 41.1 / 292.0 | 168.4 / 852.4 | 97.91 |
| **PCodec-8** | 1T | `2.15x` | 158.4 | 1,417.3 | 108.12 |
| **Blosc2-Zstd-3 (ByteShf)** | 1T / MT | `1.95x` | 214.6 / 1,532.1 | 1,604.2 / 9,634.5 | 119.26 |
| **Blosc2-Zstd-3 (BitShf)** | 1T / MT | `1.75x` | 390.5 / 2,301.3 | 1,447.3 / 9,180.5 | 132.53 |
| **Zstd-9** | 1T | `1.72x` | 86.5 | 1,096.9 | 135.07 |
| **Zstd-3** | 1T | `1.66x` | 334.9 | 1,098.1 | 140.36 |

### 3.2 Domain-by-Domain Summary (Compression Ratio & Decode MB/s)

| Held-Out Domain (Data Source) | Size | Zstd-3 | Blosc2 ByteShf | Blosc2 BitShf | PCodec-8 | ZFP-Rev | FLAC | CCSDS 123.0-B-2 | **`LPCodec1` (Default)** |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3 Hyperspectral 3D** (CCSDS suite) | 96.5 MB | `1.57x` | `1.84x` | `1.63x` | `1.97x` | N/A | `1.87x` | **`2.77x`** (`15.9 MB/s`) | `2.59x` (`145` / `611 MB/s`) |
| **2 Silesia 16-bit Medical** (Silesia) | 18.4 MB | `1.91x` | `2.37x` | `2.40x` | `2.76x` | N/A | `2.81x` | `2.95x` (`17.7 MB/s`) | **`3.34x`** (`189` / `989 MB/s`) |
| **5 2D/3D 16-bit Imaging** (HSI + Med) | 114.9 MB | `1.61x` | `1.91x` | `1.72x` | `2.07x` | N/A | `1.97x` | **`2.80x`** (`16.2 MB/s`) | `2.68x` (`151` / `651 MB/s`) |
| **4 ARCO-ERA5 3D `f32`** (Blosc2 suite) | 67.1 MB | `1.56x` | `1.69x` | `1.54x` | `1.78x` | `1.49x` (`203 MB/s`) | N/A | N/A | **`1.80x`** (`260` / `1,304 MB/s`) |
| **4 Air Quality 1D** (raw Parquet) | 16.5 MB | `1.53x` | `2.71x` | `2.15x` | **`6.24x`** | `1.46x`† | N/A | N/A | `2.44x` (`357` / `1,687 MB/s`) |
| **2 Xiph 48 kHz Audio** (Xiph/FLAC) | 17.3 MB | `1.19x` | `1.38x` | `1.33x` | `1.50x` | N/A | **`1.86x`** (`241 MB/s`) | N/A | `1.79x` (`153` / `1,246 MB/s`) |
| **1 Land Cover 2D `u8`** (ESA WorldCover) | 16.8 MB | `19.07x` (`2,295 MB/s`) | `20.51x` (`2,001 MB/s`) | `12.86x` | **`25.77x`** (`671 MB/s`) | N/A | N/A | N/A | `18.00x` (`95` / `676 MB/s`) |
| **2 PNG-Applicable 2D Images** (`u8`+`u16`) | 25.3 MB | `3.63x` | `4.58x` | `4.21x` | **`5.74x`** | N/A | N/A | N/A | `5.53x` (`PNG6`: `4.34x`) |
| **4 Air Quality 1D** (CF unit-scaled) | 16.5 MB | `2.98x` | `3.99x` | `3.24x` | **`6.24x`** | `1.71x`† | N/A | N/A | `4.69x` (`366` / `1,875 MB/s`) |
| **All 9 16-bit Integer** (FLAC-eligible) | 135.5 MB | `1.56x` | `1.84x` | `1.67x` | `2.00x` | N/A | `1.98x` (`231 MB/s`) | N/A | **`2.54x`** (`152` / `700 MB/s`) |
| **All 6 `f32`/`i64` Arrays** (ZFP-eligible) | 80.3 MB | `1.53x` | `1.80x` | `1.62x` | **`2.02x`** | `1.49x` (`212 MB/s`) | N/A | N/A | `1.86x` (`285 MB/s` 1T) |

*(Note: `LPCodec1` `Effort::Best` further lifts the 3 hyperspectral cubes to `2.64x` and the 5 imaging arrays to `2.73x`. †`ZFP-Rev` on Air Quality covers the two `i64` timestamp columns (`13.2 MB`).)*

---

## 4. Per-Array Breakdown (16 Primary Held-Out + 5 CF-Prepared Air Quality Arrays)

| Dataset | Group | Shape | Dtype | Size | **`LPCodec1`** | Zstd-3 | B2 ByteShf | B2 BitShf | PCodec-8 | ZFP-Rev | FLAC | CCSDS 123 | PNG-6 | `LP1` 1T E/D (MB/s) | `LP1` MT E/D (MB/s) |
| :--- | :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `hsi_indian_pines_3d` | CCSDS123 | `200×145×145` | `u16` | 8.41 MB | `2.26x` | `1.52x` | `1.75x` | `1.65x` | `1.97x` | N/A | `1.97x` | **`2.46x`** | N/A | 43.4 / 136.1 | 307.5 / 782.4 |
| `hsi_salinas_3d` | CCSDS123 | `204×512×217` | `i16` | 45.33 MB | `2.87x` | `2.11x` | `2.36x` | `1.89x` | `2.51x` | N/A | `2.18x` | **`3.34x`** | N/A | 38.5 / 139.6 | 285.9 / 651.1 |
| `hsi_paviau_3d` | CCSDS123 | `103×610×340` | `u16` | 42.72 MB | **`2.40x`** | `1.24x` | `1.50x` | `1.42x` | `1.61x` | N/A | `1.60x` | **`2.40x`** | N/A | 41.8 / 152.8 | 271.7 / 622.3 |
| `silesia_mr_3d` | Silesia | `19×512×512` | `u16` | 9.96 MB | **`5.28x`** | `2.81x` | `3.22x` | `3.34x` | `3.39x` | N/A | `3.54x` | `3.72x` | N/A | 56.2 / 217.3 | 381.4 / 1053.0 |
| `silesia_xray_2d` | Silesia | `2230×1900` | `u16` | 8.47 MB | `2.33x` | `1.39x` | `1.80x` | `1.81x` | `2.26x` | N/A | `2.26x` | **`2.38x`** | `1.68x` | 55.0 / 168.1 | 378.9 / 1050.5 |
| `era5_mslp_3d` | Blosc2 | `32×512×256` | `f32` | 16.78 MB | **`2.72x`** | `1.30x` | `1.91x` | `1.81x` | `2.20x` | `1.93x` | N/A | N/A | N/A | 73.2 / 258.3 | 410.8 / 1262.9 |
| `era5_u10_wind_3d` | Blosc2 | `32×512×256` | `f32` | 16.78 MB | **`1.37x`** | `1.08x` | `1.24x` | `1.14x` | `1.28x` | `1.11x` | N/A | N/A | N/A | 36.2 / 230.0 | 234.5 / 1341.4 |
| `era5_precip_6hr_3d` | Blosc2 | `32×512×256` | `f32` | 16.78 MB | `1.32x` | `1.36x` | `1.45x` | `1.30x` | **`1.49x`** | `1.10x` | N/A | N/A | N/A | 41.0 / 269.0 | 227.4 / 1197.1 |
| `era5_sst_3d` | Blosc2 | `32×512×256` | `f32` | 16.78 MB | `2.78x` | **`8.23x`** | `2.89x` | `2.48x` | `2.92x` | `2.84x` | N/A | N/A | N/A | 64.3 / 286.3 | 389.5 / 1592.8 |
| `pco_airq_timestamp_1d` | PCodec | `823743` | `i64` | 6.59 MB | `2.22x` | `1.26x` | `2.40x` | `1.88x` | **`4.27x`** | `1.40x` | N/A | N/A | N/A | 181.2 / 463.2 | 923.5 / 2325.2 |
| `pco_airq_kafkats_1d` | PCodec | `823743` | `i64` | 6.59 MB | `2.25x` | `1.48x` | `2.89x` | `2.13x` | **`14.91x`** | `1.51x` | N/A | N/A | N/A | 191.0 / 482.3 | 839.2 / 2297.8 |
| `pco_airq_pm25_1d` | PCodec | `823743` | `i16` | 1.65 MB | `11.25x` | `6.84x` | `9.06x` | `8.13x` | **`12.33x`** | N/A | `10.46x` | N/A | N/A | 53.4 / 169.7 | 404.3 / 1054.1 |
| `pco_airq_p03_1d` | PCodec | `823743` | `i16` | 1.65 MB | `2.33x` | `1.94x` | `1.90x` | `1.88x` | **`3.15x`** | N/A | `2.33x` | N/A | N/A | 92.5 / 191.4 | 497.2 / 1025.8 |
| `xiph_ed_audio_stereo_2d` | Xiph/FLAC | `2880000×2` | `i16` | 11.52 MB | `1.82x` | `1.19x` | `1.36x` | `1.33x` | `1.45x` | N/A | **`1.89x`** | N/A | N/A | 49.2 / 139.3 | 331.0 / 1138.5 |
| `xiph_ed_audio_mono_1d` | Xiph/FLAC | `2880000` | `i16` | 5.76 MB | `1.74x` | `1.19x` | `1.41x` | `1.32x` | `1.61x` | N/A | **`1.81x`** | N/A | N/A | 81.9 / 192.5 | 541.2 / 1294.0 |
| `esa_worldcover_2d` | Land Cover | `4096×4096` | `u8` | 16.78 MB | `18.00x` | `19.07x` | `20.51x` | `12.86x` | **`25.77x`** | N/A | N/A | N/A | `21.74x` | 15.3 / 94.4 | 136.7 / 666.7 |
| `pco_airq_kafkats_cf_1d`* | AirQ CF | `823743` | `i64` | 6.59 MB | `7.49x` | `3.82x` | `6.41x` | `4.17x` | **`14.91x`** | `1.91x` | N/A | N/A | N/A | 192.8 / 509.5 | 1114.1 / 2432.5 |
| `pco_airq_timestamp_cf_1d`* | AirQ CF | `823743` | `i64` | 6.59 MB | `3.39x` | `2.42x` | `3.12x` | `2.55x` | **`4.27x`** | `1.55x` | N/A | N/A | N/A | 191.4 / 481.5 | 1017.2 / 2306.8 |
| `pco_airq_ingest_lag_cf_1d`* | AirQ CF | `823743` | `i32` | 3.29 MB | `2.36x` | `1.90x` | `2.46x` | `2.13x` | **`2.50x`** | `1.56x` | N/A | N/A | N/A | 170.0 / 343.8 | 807.1 / 1731.2 |
| `pco_airq_p03_cf_1d`* | AirQ CF | `823743` | `i16` | 1.65 MB | `3.02x` | `1.97x` | `2.03x` | `2.31x` | **`3.15x`** | N/A | `3.01x` | N/A | N/A | 91.9 / 190.0 | 487.0 / 994.1 |
| `pco_airq_sensors_cf_2d`* | AirQ CF | `823743×12` | `i16` | 19.77 MB | **`8.21x`** | `4.49x` | `5.62x` | `4.96x` | `3.87x` | N/A | N/A | N/A | N/A | 39.5 / 196.5 | 329.9 / 1002.2 |

*(\* = lossless CF-prepared Air Quality variants; excluded from the primary 16-array aggregate in §3.1 so Air Quality is not double-counted. `PNG-9` achieves `24.30x` on `esa_worldcover_2d` and `1.66x` on `silesia_xray_2d`.)*

---

## 5. Deep Dive: Air Quality Parquet Anatomy & Lossless CF Conventions Preparation

On the raw Air Quality Parquet columns (`16.47 MB`), `PCodec-8` (`6.24x`) substantially outperformed `LPCodec1` (`2.44x`), `Blosc2-Zstd ByteShuffle` (`2.71x`), and `Zstd-3` (`1.53x`). Inspecting all 16 columns of `devinrsmith-air-quality.20220714.zstd.parquet` reveals **four specific physical and encoding artifacts** of this dataset — and shows how standard **CF (Climate and Forecast) Conventions** metadata in Zarr/NetCDF losslessly eliminates most of the penalty without modifying the codec:

### 5.1 What Is Inside the Air Quality Parquet File?

All `823,743` rows come from a single Plantower PMS5003/7003 particulate matter sensor streaming into one Kafka partition (`KafkaPartition == 0`, `KafkaOffset == 0..823742`) over 22.6 days:

1. **Hidden non-unit integer scaling (`GCD > 1`) in three columns:**
   - `KafkaTimestamp` (`int64`, Parquet `timestamp[ns]`): **100% of values are exact multiples of `1,000,000`** (`gcd = 10⁶`). Kafka records millisecond timestamps, so storing them as nanoseconds pads every sample with $\log_2(10^6) \approx 19.93$ redundant low-order bits.
   - `timestamp` (`int64`, Parquet `timestamp[ns]`): **100% of values are exact multiples of `1,000`** (`gcd = 10³`, native microsecond resolution), wasting $\log_2(10^3) \approx 9.97$ bits/sample.
   - `p_0_3` (`int16`, count of particles $`\ge 0.3\,\mu\text{m}`$): **100% of values are exact multiples of `3`** (`gcd = 3`), wasting $\log_2(3) \approx 1.58$ bits/sample.
   - **All other 11 sensor columns** (`pm_1`, `pm_2_5`, `pm_10`, `pm_1_atmosphere`, `pm_2_5_atmosphere`, `pm_10_atmosphere`, `p_0_5`, `p_1_0`, `p_2_5`, `p_5_0`, `p_10`) have both `gcd(x) = 1` and `gcd(Δx) = 1` — no constant multiplier exists even with an additive offset.
2. **Trimodal `~870 ms` sensor sub-tick cadence:**
   - First differences of `KafkaTimestamp` cluster tightly around three multiples of the PMS5003's internal `~870.8 ms` measurement cycle: **`79.1%`** at 3 ticks (`~2,612 ms`), **`10.3%`** at 1 tick (`~848–918 ms`), and **`9.8%`** at 2 ticks (`~1,694–1,765 ms`, with pairs summing to `847 + 1765 = 2,612 ms`). In fast-change mode, the sensor emits an early 1-tick report followed by the remaining 2-tick interval.
   - Because `LPCodec1` already uses exact 2nd-order differencing `(c1 = 16, c2 = 0)` on both timestamp columns, those sudden `2612 → 848 → 1777 → 2612 ms` switches inject `±1,764 ms` jumps into `d2`, whereas `PCodec-8`'s multi-modal tANS binning places narrow bins around *all three* `d1` modes simultaneously.
3. **Two redundant clocks for the same event (`KafkaTimestamp - timestamp ≈ 15.2 ms`):**
   - `KafkaTimestamp` and `timestamp` track the exact same sensor readings offset only by local Kafka ingestion latency (`98%` within `[7.6 ms, 19.8 ms]`, median `15.22 ms`). Storing both as independent `int64` timestamps duplicates the trimodal `~870 ms` jitter.
4. **Twelve strongly correlated sensor channels:**
   - The 12 `int16` particulate-matter columns (`pm_*` and `p_*`) measure nested size bins of the exact same air sample at every timestamp.

### 5.2 Lossless Preparation Using Standard CF Conventions

In Zarr/NetCDF scientific workflows, **CF Conventions** natively represent every one of these properties via self-describing array metadata — keeping the transformation **100% bit-exact reversible** with standard tools (`xarray`, `netCDF4`, `cf-xarray`):

| CF Convention Mechanism | Applied Transformation (Exact Inverse) | CF Metadata Attributes |
| :--- | :--- | :--- |
| **CF §4.4 Time Coordinate Units** | `kafkats_cf = KafkaTimestamp // 1_000_000` (`int64`, ms)<br>`timestamp_cf = timestamp // 1_000` (`int64`, µs) | `units = "milliseconds since 1970-01-01T00:00:00Z"`<br>`units = "microseconds since 1970-01-01T00:00:00Z"` *(or relative to `t0` in `int32` for `kafkats`)* |
| **CF §8.1 Packed Data (`scale_factor`)** | `p03_cf = p_0_3 // 3` (`int16`) | `scale_factor = 3`, `add_offset = 0`, `units = "count (0.1 L)-1"` |
| **Derived CF Offset Variable** | Replace redundant `timestamp` with `ingest_lag_cf = (KafkaTimestamp - timestamp) // 1_000` (`int32`, µs) | `long_name = "Kafka ingestion latency (KafkaTimestamp - timestamp)"`, `units = "microseconds"` |
| **2D Multivariate Channel Array** | Stack all 12 correlated `int16` PMS5003 channels into `(823743, 12)` `int16` with `p_0_3 // 3` | Dimensions `(time, channel)` with per-channel `scale_factor` / `standard_name` coordinates |

### 5.3 Measured Impact of CF Preparation (All Ratios vs. Original Uncompressed Bytes)

| Representation (Same Underlying Information) | Orig Bytes | `LPCodec1` | `PCodec-8` | `Blosc2 ByteShf` | `Zstd-3` |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **4 columns — Raw Parquet** (`timestamp`, `KafkaTimestamp`, `pm_2_5`, `p_0_3`) | 16.47 MB | `2.44x` (6.75 MB) | **`6.24x`** (2.64 MB) | `2.71x` (6.07 MB) | `1.53x` (10.80 MB) |
| **4 columns — CF Unit-Scaled** (`ms`, `µs`, `scale_factor=3`) | 16.47 MB | **`4.69x`** (3.51 MB) | **`6.24x`** (2.64 MB) | `3.99x` (4.13 MB) | `2.98x` (5.52 MB) |
| **4 columns — CF Unit-Scaled + Decoupled `ingest_lag`** (`ms` + `lag_us`) | 16.47 MB | **`5.55x`** (2.97 MB) | **`6.82x`** (2.42 MB) | `4.90x` (3.36 MB) | `3.63x` (4.53 MB) |
| **All 12 sensor channels — 1D column-by-column** (`p_0_3` CF `scale_factor=3`) | 19.77 MB | `8.09x` (2.44 MB) | **`8.60x`** (2.30 MB) | `5.88x` (3.36 MB) | — |
| **All 12 sensor channels — 2D `(823743, 12)`** (`pco_airq_sensors_cf_2d`) | 19.77 MB | **`8.21x`** (2.41 MB) | `3.87x` (5.11 MB)* | `5.62x` (3.52 MB) | `4.49x` (4.41 MB) |

*(\*Interleaving 12 distinct channels into a single 1D stream penalizes 1D `PCodec-8`; when stored channel-major `(12, 823743)` so channels stay contiguous, `PCodec-8` reaches `8.50x` (`2.33 MB`) while `LPCodec1` reaches `8.21x` (`2.41 MB`) in either axis order.)*

**Takeaway:** Simply expressing timestamps in their true CF time units (`ms`/`µs`) and `p_0_3` with CF `scale_factor = 3` **nearly doubles `LPCodec1`'s ratio (`2.44x → 4.69x`)** — flipping `LPCodec1` ahead of `Blosc2-Zstd ByteShuffle` (`3.99x`) and `Zstd-3` (`2.98x`), while lifting `p_0_3` (`3.02x`, matching `FLAC` `3.01x` and within 4% of `PCodec-8` `3.15x`) and `KafkaTimestamp` (`2.25x → 7.49x` at `1.11 / 2.43 GB/s` MT). Decoupling the redundant second clock into `kafka_ingest_latency` pushes `LPCodec1` further to **`5.55x`** (`2.97 MB`). The remaining gap to `PCodec-8` on `KafkaTimestamp` (`7.49x` vs. `14.91x`) comes purely from the sensor's trimodal `{848, 1765, 2612} ms` reporting cadence, where multi-modal tANS binning outperforms unimodal linear prediction.

### 5.4 Zarr `scale_offset` Codec (`extensions.zarr.dev`) vs. CF Conventions vs. Native `LPCodec1`

In addition to CF `scale_factor` / `add_offset` array attributes, the Zarr v3 extension [`scale_offset`](https://extensions.zarr.dev/codecs/scale_offset/) (superseding legacy `numcodecs.fixedscaleoffset` when paired with `cast_value`) defines an `array -> array` codec inside the Zarr v3 `codecs` pipeline:

| Mechanism | Encoding (`in → stored`) | Decoding (`stored → out`) | `LPCodec` Physical-Error Helper |
| :--- | :--- | :--- | :--- |
| **CF Conventions (`attributes`)** | $`q = \mathrm{round}((x - \text{add\_offset}) / \text{scale\_factor})`$ | $`x = q \cdot \text{scale\_factor} + \text{add\_offset}`$ | `Tolerance::from_cf_physical_error(err, scale_factor)` |
| **Zarr `scale_offset` (`codecs`)** | $q = (x - \text{offset}) \cdot \text{scale}$ *(+ `cast_value`)* | $x = q / \text{scale} + \text{offset}$ | `Tolerance::from_scale_offset_error(err, scale)` |
| **Native `LPCodec1` (`lpcodec`)** | FPU-free `DecimalScale` or `Tolerance::Absolute` | `soft_ieee_mul_i64` (+ ULP fixup or `SC_TAG_DITHERED`) | `Tolerance::absolute(err)` / `from_noise_sigma` |

Four practical rules govern when to use Zarr `scale_offset` vs. CF attributes or native `LPCodec1`:
1. **Reciprocal `scale` convention:** Zarr `scale_offset` multiplies by `scale` on encode (`scale = 1 / CF scale_factor`; e.g., `0.01 K` resolution uses CF `scale_factor = 0.01` vs. Zarr `scale = 100.0`). Both `lpcodec-zarrs` and Python `lpcodec` expose `cf_physical_error` and `scale_offset_error` with FPU-free downward-rounded Verus bounds so neither convention ever overshoots `phys_max_error`.
2. **Never place `scale_offset` *without* `cast_value` in front of `"lpcodec"` on floats:** Because `scale_offset` computes in the input `data_type`, applying `scale = 10000.0` to decimal-scaled `noaa_ssh_sla_3d` (`float64`, `10⁻⁴ m`) without casting to an integer leaves IEEE 754 fractional mantissa dust, dropping `LPCodec1` from **`7.81x` (`0` ULP errors, 100% bit-exact via native `DecimalScale`)** to **`1.33x` (`52,525` 1-ULP round-trip errors)**; even `[scale_offset(10000) + cast_value(int16) + lpcodec]` (`7.82x`) incurs `144,931` 1-ULP differences (`31.3%` of ocean pixels) because hardware `q / 10000.0` differs by 1 ULP from `q * 1e-4`.
3. **Integer-divisor & 53-bit `int64` timestamp limit:** `scale_offset` restricts `scale` and `offset` to the input `data_type`. On `int64` Air Quality `KafkaTimestamp` (`gcd = 10⁶`, `~1.66 × 10¹⁸ ns > 2⁵³`) or `p_0_3` (`gcd = 3`), `scale = 10⁻⁶` or `1/3` cannot be represented in integer `scale_offset`, and promoting Unix nanosecond timestamps through `float64` loses ~8 LSBs (`~256 ns`). Use integer CF time units (`"milliseconds since ..."`) or CF `scale_factor = 3` instead (whereas `scale_offset` + `cast_value` excels at lossless integer offset narrowing such as `uint16 [1000, 1255] → uint8`, or transparent fixed-point unpacking for non-CF Zarr readers).
4. **Dithering and sentinel preservation:** Once an upstream `cast_value` or `numcodecs.fixedscaleoffset` stage deterministically rounds floats to integers (or wraps out-of-range spikes via `out_of_range: "wrap"`), downstream `"lpcodec"` can no longer apply subtractive dithering across that quantization step. Keeping `float32` + `"lpcodec"` (`Tolerance::Absolute` + `DitherMode::Auto`) preserves full dynamic range, `NaN`/`±Inf` masks, sub-chunk partial reads, and unbiased `Threefry-4x32-12` subtractive dithering in one stage.

---

## 6. Key Findings & Architectural Trade-offs

1. **Strongest overall general-purpose weighted ratio (`2.39x`–`2.41x` across all 16 arrays):** Without any tuning to these unseen datasets, `LPCodec1` delivers `9.9%` smaller files than `PCodec-8` (`97.36 MB` vs. `108.12 MB`), `18.4%` smaller than `Blosc2-Zstd ByteShuffle` (`119.26 MB`), `26.5%` smaller than `Blosc2-Zstd BitShuffle` (`132.53 MB`), and `30.6%` smaller than `Zstd-3` (`140.36 MB`), while scaling cleanly to `284 / 873 MB/s` multi-threaded (`42 / 171 MB/s` single-threaded).
2. **Near-CCSDS 123.0-B-2 ratios on hyperspectral cubes at `9–38×` higher decode speed — and +42% higher ratio on masked 3D MRI:**
   - On the 3 hyperspectral cubes (`96.5 MB`), `CCSDS 123.0-B-2` leads in weighted ratio (`2.77x` vs. `LPCodec1` `2.59x` Default / `2.64x` Best; exact tie `2.40x` on ROSIS PaviaU) thanks to its adaptive per-sample spectral LMS weights and 16-table V2V hybrid entropy coder, but runs at only `15.4 / 15.9 MB/s`, requires backward full-image decoding, and supports neither random access nor floating-point / `NaN` data. `LPCodec1` decodes **`9.1×` faster on 1 thread (`145 MB/s`) and `38×` faster multi-threaded (`611 MB/s`)** with sub-chunk partial reads.
   - On `silesia_mr_3d` (which has `28.1%` exact-zero background around the head), `LPCodec1` (`5.28x`) outperforms `CCSDS 123.0-B-2` (`3.72x`) by **+42%** because `dominant_bg` + `sparse_zero` isolates the zero background instead of letting air-to-tissue step edges corrupt LMS weights.
3. **Competitive with FLAC on audio (`1.79x` vs. `1.86x`) and +28% ahead across all 16-bit arrays:** Using only order-2 AR prediction plus a 2D channel pass, `LPCodec1` comes within `3.8%` of `FLAC`'s audio-specialized order-8–12 LPC + mid/side coding on Elephants Dream stereo/mono PCM, while outperforming `FLAC` by **+28%** (`2.54x` vs. `1.98x`) across all 9 16-bit integer arrays.
4. **Honest weaknesses where specialized baselines win:**
   - **1D integer-multiple tabular columns (`PCodec` domain):** `PCodec-8` dominates 1D Air Quality Parquet columns (`6.24x` vs. `LPCodec1` `2.44x`), especially `KafkaTimestamp` (`14.91x`, where millisecond timestamps stored as nanoseconds are exact multiples of `10^6`, captured by PCodec's `IntMult` mode) and `timestamp` (`4.27x`). For 1D columnar tables without multi-dimensional spatial/spectral structure, `PCodec` remains both smaller and faster.
   - **Exact cross-frame byte repetition (`era5_sst_3d`):** Raw `Zstd-3` reaches `8.23x` on `era5_sst_3d` because `85.2%` of ocean pixels are bit-for-bit identical across consecutive 6-hour steps (ERA5 SST updates daily across most basins), allowing Zstd's multi-MB LZ77 window to match entire unchanged scanlines verbatim, whereas local block/page codecs (`LPCodec1` `2.78x`, `Blosc2-Shf` `2.89x`, `PCodec-8` `2.92x`) do not perform multi-megabyte cross-frame LZ matching. On the other three ARCO-ERA5 3D `float32` fields (`mslp`, `u10_wind`, `precip_6hr`) and on aggregate ERA5 weighted ratio (`1.80x`), `LPCodec1` leads all codecs.
   - **Unordered categorical / classification maps & PNG on 2D images (`esa_worldcover_2d`, `silesia_xray_2d`):** On nominal `uint8` class labels (`10, 30, 40, 50, 80, 90, …`) where numerical differences have no ordinal meaning, linear prediction cannot exploit class transitions — only `dominant_bg` and `sparse_zero` RLC help. `LPCodec1` (`18.00x`, `15.3 / 94.4 MB/s` 1T) trails `Zstd-3` (`19.07x`), `Blosc2-Zstd ByteShuffle` (`20.51x`), `PNG-6` (`21.74x`, `119 / 536 MB/s`), `PNG-9` (`24.30x`), `Zstd-9` (`24.78x`), and `PCodec-8` (`25.77x`). Conversely, on the 16-bit medical X-ray (`silesia_xray_2d`), native 16-bit grayscale `PNG-6` reaches only **`1.68x`** (`1.66x` at `PNG-9`) vs. `LPCodec1`'s **`2.33x`** (+39% better) because PNG's RFC 2083 scanline filters operate independently per byte (mod 256) with no carry/borrow between low and high bytes. Across both PNG-applicable 2D images combined (`25.25 MB`), `LPCodec1` (`5.53x`) beats `PNG-6` (`4.34x`) and `PNG-9` (`4.37x`).
   - **Raw multi-GB/s throughput (`Blosc2-Zstd`):** When storage bandwidth is cheap and CPU time dominates, `Blosc2-Zstd` (`1.5–9.6 GB/s` MT) remains the fastest option at lower compression ratios (`1.75x`–`1.95x`).

---

## 7. Dataset Provenance & License Attributions

Raw benchmark arrays are fetched on demand into gitignored `tmp/heldout_data/` by [scripts/prepare_heldout.py](../../scripts/prepare_heldout.py) and are not redistributed in this repository. Figures and metrics derived from these datasets carry the following attributions per upstream data licenses:

- **ESA WorldCover 2021 v200 (`esa_worldcover_2d`):** © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium (Zanaga et al., 2022, Zenodo DOI `10.5281/zenodo.7254221`, licensed under **CC BY 4.0**).
- **Copernicus Climate Change Service ERA5 (`era5_mslp_3d`, `era5_u10_wind_3d`, `era5_precip_6hr_3d`, `era5_sst_3d`):** Hersbach et al. (2020), Copernicus Climate Change Service (C3S) Climate Data Store (CDS), accessed via Google Cloud Public Datasets `gcp-public-data-arco-era5` (Carver & Merose, 2023). *Contains modified Copernicus Climate Change Service information (1959–2022); neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.*
- **Hyperspectral Imaging (`hsi_indian_pines_3d`, `hsi_salinas_3d`, `hsi_paviau_3d`):** AVIRIS Indian Pines and Salinas Valley scenes courtesy of NASA/JPL-Caltech and Purdue University MultiSpec (L. Biehl & D. Landgrebe, U.S. Government public domain); ROSIS-03 Pavia University scene courtesy of Prof. Paolo Gamba (Telecommunications and Remote Sensing Laboratory, Pavia University, Italy) via the `mhaut/HSI-datasets` benchmark mirror.
- **Silesia Compression Corpus (`silesia_mr_3d`, `silesia_xray_2d`):** Curated by Sebastian Deorowicz, Silesian University of Technology (`https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia`).
- **Xiph.org *Elephants Dream* Audio (`xiph_ed_audio_stereo_2d`, `xiph_ed_audio_mono_1d`):** © 2006 Blender Foundation / Netherlands Media Art Institute (`www.elephantsdream.org`), licensed under **CC BY 2.5**, distributed via Xiph.org Test Media.
- **Air Quality Parquet (`pco_airq_*`):** Plantower PMS5003 particulate sensor dataset contributed by Devin R. Smith and distributed in the PCodec public benchmark archive (`pcodec/pcodec`, M. Loncaric, Apache-2.0 / MIT).
