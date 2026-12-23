# Complex SAR, MRI & Radio Interferometry Adapter-Based Compression Baselines

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/complex_adapter_baselines.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/complex_adapter_baselines.md)

This report records empirical compression ratio, throughput, and prediction-model diagnostics on the four complex-valued datasets in LPCodec's evaluation corpus (`36.82 MiB` / `38.61 MB` uncompressed across `complex64` and `complex128`, 2D–4D, SAR SLC + MRI raw k-space + spatial 7T MRI + ALMA `XRADIO` MSv4 visibilities), guiding how `LPCodec1` and its Zarr v3 adapters handle complex data types (`complex64`, `complex128`).

All LPCodecD, `lpcodec-lab` prototype, and external baseline numbers are reproducible via:

```sh
python3 scripts/download_samples.py --only umbra_sar_slc complex_mri alma_msv4
cargo run --release -p lpcodec-bench -- --mode complex
cargo run --release -p lpcodec-bench -- --mode signmag
```

---

## 1. Complex Dataset Physics & Correlation Summary

The four arrays span four distinct complex-valued physical regimes (see visual panels in [../sample_datasets.md](../sample_datasets.md)):

| Dataset | Domain | Shape & Axes | Dtype | Raw Size | Zero-Cross / `NaN` | Exponent `p[0,1,50,99,100]` | Per-axis `ρ(Re)` vs. `|ρ_C| (angle)` vs. `ρ(|z|)` |
| :--- | :---: | :--- | :---: | ---: | :---: | :--- | :--- |
| `umbra_sar_slc_2d` | EO SAR | `512 × 1024` `[azimuth, range]` | `complex64` | 4.00 MiB | 47.6% ZC, `0% NaN` | `[101, 114, 120, 124, 131]` | `az: Re=0.25, |ρ_C|=0.24 (-8°), |z|=0.60`; `rg: Re=0.19, |ρ_C|=0.32 (-14°), |z|=0.75` |
| `mri_kspace_complex_3d` | Medical MRI (k-space) | `8 × 320 × 256` `[coil, kx, ky_line]` | `complex128` | 10.00 MiB | 48.2% ZC, `0% NaN` | `[985, 999, 1005, 1009, 1015]` | `coil: |ρ_C|=0.18 (+55°)`; `kx: Re=-0.17, |ρ_C|=0.53 (+107°), |z|=0.94`; `ky: Re=0.32, |ρ_C|=0.51 (+50°), |z|=0.94` |
| `openneuro_mri_t2star_complex_3d` | Medical MRI (spatial 7T) | `28 × 256 × 256` `[z, y, x]` | `complex64` | 14.00 MiB | 10.8% ZC, `0% NaN` | `[113, 127, 135, 138, 138]` | `z: |ρ_C|=0.82 (+4°)`; `y: |ρ_C|=0.98 (-1°)`; `x: |ρ_C|=0.98 (-0°)` (`6.0%` exact `0+0j`) |
| `alma_antennae_vis_4d` | Astrophysics (`XRADIO` MSv4) | `70 × 86 × 96 × 2` `[time, baseline, freq, pol]` | `complex64` | 8.82 MiB | **`34.9% NaN`** | `[116, 123, 126, 129, 130]` | `time: |ρ_C|=0.54, |z|=0.80`; `bl: |ρ_C|=0.55, |z|=0.82`; `freq: |ρ_C|=0.41`; `pol: |ρ_C|=0.54` |

---

## 2. Bit-Exact Lossless Adapter Baselines (`LPCodecD` vs. External Codecs)

All `LPCodecD` variants are **100% bit-exact round-trip verified** (`decode(encode(x)) == x`) using zero changes to the `LPCodecD` core bitstream:
- **`LPC-F` / `LPC-D` / `LPC-B`**: Zero-copy trailing axis `(..., 2)` of `F32`/`F64` (`Effort::Fast` / `Default` / `Best`).
- **`Planar`**: Transposed leading axis `(2, ...)` (`Effort::Default`).
- **`Split`**: Two independent `LPCodecD` chunks (`Re` + `Im`, `Effort::Default`, summed bytes).
- **`SpFrst`**: Trailing `(..., 2)` with fixed `dim_order = [0, ..., ndim - 1, ndim]` (spatial first, Re/Im component last).
- **External baselines**: `Zstd3` (raw bytes), `BShfC` (`ByteShuffle` at float component width `4B`/`8B` + `Zstd3`), `BShfE` (`ByteShuffle` at complex element width `8B`/`16B` + `Zstd3`), `BitSC` (8 KiB MSB `BitShuffle` at component width + `Zstd3`), `PcoInt` (`Pcodec-8` on interleaved `[Re0, Im0, ...]`), `PcoSpl` (`Pcodec-8` on split planar `Re` + `Im`).

| Dataset | Dtype | Raw MiB | `Zstd3` | `BShfC` | `BShfE` | `BitSC` | `PcoInt` | `PcoSpl` | `LPC-F` | `LPC-D` | `LPC-B` | `Planar` | `Split` | `SpFrst` | `LPC-D` Enc/Dec (MB/s) | `LPC-D` Plan |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `umbra_sar_slc_2d` | `c64` | 4.00 | 1.07x | 1.16x | 1.17x | 1.14x | 1.18x | 1.18x | **1.19x** | **1.19x** | **1.19x** | **1.19x** | **1.19x** | **1.19x** | 29.2 / 157.4 | `[1, 0, 2]` |
| `mri_kspace_complex_3d` | `c128` | 10.00 | 1.04x | 1.13x | 1.13x | 1.13x | 1.14x | 1.14x | **1.15x** | **1.15x** | **1.15x** | **1.15x** | **1.15x** | **1.15x** | 52.2 / 261.0 | `[1, 2, 3, 0]` |
| `openneuro_mri_t2star_complex_3d` | `c64` | 14.00 | 1.21x | 1.27x | 1.27x | 1.23x | 1.24x | **1.30x** | **1.30x** | **1.30x** | **1.30x** | **1.30x** | **1.30x** | 1.28x | 24.8 / 120.6 | `[1, 2, 3, 0]` |
| `alma_antennae_vis_4d` | `c64` | 8.82 | 1.65x | 1.79x | 1.79x | 1.75x | 1.75x | 1.75x | **1.83x** | **1.83x** | **1.84x** | **1.83x** | **1.83x** | **1.83x** | 34.0 / 165.2 | `[2, 1, 0, 3, 4]` |
| **Weighted Total** | | **36.82** | **1.22x** | **1.31x** | **1.31x** | **1.28x** | **1.29x** | **1.32x** | **1.33x** | **1.33x** | **1.33x** | **1.33x** | **1.33x** | **1.32x** | **32.0 / 157.9** | |

### Key lossless observations & root-cause dissection (`Pcodec` vs. `TotalOrderTzSqueeze`)

1. **Adapter layout barely affects bit-exact ratio:** Trailing `(..., 2)`, planar `(2, ...)`, and `Split Re+Im` all achieve **`1.22–1.23x` weighted** (`1.19x` / `1.15x` / `1.30x` with `SignSplitCenteredMag`; `1.10x` / `1.10x` / `1.28x` = `1.18x` prior to `SignSplitCenteredMag`). The zero-copy `(..., 2)` adapter needs no transpose buffer, fits inside a single chunk, and supports Zarr v3 sub-chunk partial decoding directly.

2. **Why `PcoInt` and `PcoSpl` tie each other on SAR & k-space (`DeltaEncoding::NoOp`):**
   Inspecting the compressed `ChunkMeta` emitted by `Pcodec-8` reveals that `pco` disables delta/prediction completely on speckled and frequency-domain complex data:

   | Dataset | `Pco` Variant | `Mode` | `DeltaEncoding` | Bins (`ans_log`) | `E[ans] + E[offset]` | Ratio |
   | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
   | `umbra_sar_slc_2d` (`c64`) | `PcoInt` & `PcoSpl` | `Classic` | **`NoOp`** | `29–41` (`8`) | `4.3b + 22.7b = 27.01 b/c` | **`1.185x`** |
   | `mri_kspace_complex_3d` (`c128`) | `PcoInt` & `PcoSpl` | `Classic` | **`NoOp`** | `31–36` (`8`) | `4.3b + 51.7b = 56.01 b/c` | **`1.143x`** |
   | `openneuro_mri_t2star_complex_3d` (`c64`) | `PcoInt` | `Classic` | **`NoOp`** | `30–34` (`10`) | `4.2b + 22.4b = 25.78 b/c` | `1.241x` |
   | `openneuro_mri_t2star_complex_3d` (`c64`) | `PcoSpl` | `Classic` | **`Consecutive(1)`** | `41–50` (`8–10`) | `4.8b + 19.9b = 24.70 b/c` | **`1.296x`** |

   For circularly symmetric zero-mean complex data $z = x + i y$ with $x, y \sim \mathcal{N}(0, \sigma^2)$, `H(sign) = 1.000` bit, the $M$-bit mantissa (`23` or `52` bits) is uniform noise, and nearly all lossless compressibility sits in the narrow ~5-octave exponent distribution (`H(exp) = 2.963b` out of `8b` on `umbra`; `3.008b` out of `11b` on `mri_kspace`). That puts the **zero-prediction i.i.d. `(sign, exp)` + raw-mantissa Shannon bound** at **`26.963 b/c` (`1.187x`)** on `umbra_sar_slc_2d` and **`56.008 b/c` (`1.143x`)** on `mri_kspace_complex_3d` — explaining why `PcoInt` == `PcoSpl` and why `ByteShuffle + Zstd3` (`1.17x` / `1.13x`) is right behind them.

3. **Why `TotalOrderTzSqueeze` + `Subexp/Rice` loses `~2.1` bits/component (and why tANS on bit-depths only recovers half of it):**
   Although $p(x)$ is unimodal around $x = 0$ in physical space, IEEE 754 ULP spacing shrinks exponentially near zero ($\mathrm{ULP}(x) \propto 2^e \approx |x|$). Under the integer `totalOrder` bijection $u = \pm((e - e_{\min})2^M + m)$, the probability **per representable float bit-pattern** is:

   $$P(u) = p(x(u)) \cdot \mathrm{ULP}(x(u)) \propto |x| \thinspace e^{-x^2 / (2\sigma^2)}$$

   which **vanishes at $u = 0$** and peaks in **two detached lobes** at $|x| \approx \sigma$, i.e. $u \approx \pm(e_{\text{typ}} - e_{\min})2^M$ (`±14·2^M` on 16K sub-chunks of `umbra` and `mri_kspace`, leaving `[-10·2^M, +10·2^M]` >99% empty). Evaluating alternative entropy coders on the **exact** `LPCodecD` residuals isolates two distinct ~1.05 b/c penalties:

   | Coder / Float Mapping | `umbra_sar_slc_2d` (`f32`) | `mri_kspace_complex_3d` (`f64`) | Mechanism |
   | :--- | :---: | :---: | :--- |
   | `TotalOrder+e_min` + LP + `Subexp/Rice16` (`LPCodecD`) | `29.20 b/c` (`1.096x`) | `58.12 b/c` (`1.101x`) | Zero-centered monotonic code must pick $k \approx 27\text{–}28$ ($56\text{–}57$), assigning shortest codewords to the empty crater around `0`. |
   | Same residuals + `DepthHuff` (with table header) | `28.55 b/c` (`1.121x`) | `57.45 b/c` (`1.114x`) | Concentrates prefix weight on $`d \in \{27, 28, 29\}`$ (`{56, 57, 58}`), saving `~0.65 b/c`. |
   | Same residuals + **`DepthH0`** (0-hdr tANS bound on depths) | `28.15 b/c` (`1.137x`) | `57.06 b/c` (`1.122x`) | **Still `~1.1 b/c` worse than `Pcodec`:** zero-anchored bucket $d = 28$ (`[8·2^M, 16·2^M)`) emits a fixed `27`-bit (`56`-bit) suffix spanning 8 octaves for a ~2–3-octave lobe. |
   | `Pcodec-8` (`Bin { lower, offset_bits, weight }` + tANS) | `27.01 b/c` (`1.185x`) | `56.01 b/c` (`1.143x`) | Arbitrary non-zero `lower` places `2^22–2^23`-wide bins directly on the two lobes and `0` weight on the empty chasm. |
   | **`Sign` (`mask.rs`) + `(mag_s - mag_median)` + ND LP + `Subexp/Rice16`** | **`26.84 b/c` (`1.192x`)** | **`55.79 b/c` (`1.147x`)** | **Monotone probability rearrangement + envelope LP:** centers $`\lvert x \rvert \approx \sigma`$ at `0` and predicts smooth log-magnitude `mag_s`, beating both `Pcodec` and the i.i.d. bound with zero tANS tables. |

---

## 3. Bounded-Error `Tolerance` Adapter Baselines (`LPCodecD`)

Noise floor $\hat{\sigma}$ is estimated per dataset as the mean of Re/Im 2nd-difference MAD estimators along the last spatial axis. All modes use `Effort::Default` on the zero-copy `(..., 2)` adapter (plus `Spl 1.0s` = `Split Re+Im` at `1.0σ` for comparison):

| Dataset | Est. $\hat{\sigma}$ (comp.) | Lossless | `Keep11` | `Keep7` | `0.1 dB` | `0.5 dB` | `Abs 0.5σ` | `Abs 1.0σ` | `Split 1.0σ` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `umbra_sar_slc_2d` (`c64`) | `1.295e-2` | **1.19x** | **2.16x** | **2.95x** | **3.62x** | **4.67x** | **8.38x** | **11.01x** | 10.84x |
| `mri_kspace_complex_3d` (`c128`) | `6.146e-6` | **1.15x** | **4.33x** | **5.93x** | **7.28x** | **9.43x** | **18.16x** | **24.57x** | 24.32x |
| `openneuro_mri_t2star_complex_3d` (`c64`) | `3.372e+1` | **1.30x** | **2.46x** | **3.49x** | **4.41x** | **5.86x** | **8.38x** | **10.49x** | 10.34x |
| `alma_antennae_vis_4d` (`c64`) | `2.658e-1` | **1.83x** | **3.30x** | **4.52x** | **5.54x** | **7.14x** | **12.36x** | **16.07x** | **16.81x** |

- At `Abs 0.5σ` / `1.0σ` (where `DecimalScale` quantizes into uniform linear integer space, eliminating the float zero-crossing exponent chasm), the zero-copy `(..., 2)` adapter achieves **`8.4x–24.6x`** and slightly **beats** `Split Re+Im` (`11.01x vs 10.85x`, `24.56x vs 24.25x`).
- Note on tolerance semantics for complex Zarr arrays: component-wise `|Re(ẑ) - Re(z)| <= ε, |Im(ẑ) - Im(z)| <= ε` implies complex-modulus bound `|ẑ - z| <= √2 · ε` (so guaranteeing `|ẑ - z| <= max_error` in modulus simply passes `max_error / √2` to the real-component encoder).

---

## 4. Predictor Ablation: Real AR(2) vs. Single-Complex-Pole AR(1)

To test replacing LPCodec's 2-parameter real AR(2) predictor $(c_1, c_2) \in \mathbb{R}^2$ with a **2-parameter single-complex-pole AR(1)** predictor $`\hat{z}_k = c \cdot z_{k-1}`$ where $c = a + i b \in \mathbb{C}$ (same parameter count, trivial disk stability $a^2 + b^2 < D^2$, 1×1 scalar complex normal equation, optional delta pass), we ran two controlled evaluations across all 3 complex datasets:

### 4.1 Sub-Chunked Linear-Space Cascade (Q4 Fixed-Point, Exact Best of `Subexp`/`Rice+Esc16`)

Sub-chunk tiles matched to ~16K real components (`128 × 128` for SAR, `8 × 64 × 64` for k-space, `14 × 32 × 32` for 7T MRI):

| Dataset | Quant. Step | Real AR(2) (best of $\Delta$ on/off) | Complex Pole (no $\Delta$) | Complex Pole ($\Delta$ on Pass 0) | Complex Pole vs. Real AR(2) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `umbra_sar_slc_2d` | `0.5σ` | 3.036 b/c (10.54x) | **3.000 b/c (10.67x)** | 3.336 b/c (9.59x) | **-1.20%** |
| `umbra_sar_slc_2d` | `0.1σ` | 5.213 b/c (6.14x) | 5.213 b/c (6.14x) | 5.548 b/c (5.77x) | 0.00% |
| `mri_kspace_complex_3d` | `0.5σ` | 2.797 b/c (22.88x) | **2.733 b/c (23.42x)** | 3.039 b/c (21.06x) | **-2.28%** |
| `mri_kspace_complex_3d` | `0.1σ` | 5.054 b/c (12.66x) | **4.984 b/c (12.84x)** | 5.246 b/c (12.20x) | **-1.38%** |
| `openneuro_mri_t2star_complex_3d` | `0.5σ` | **3.258 b/c (9.82x)** | 3.388 b/c (9.45x) | 3.427 b/c (9.34x) | **+3.92%** (worse) |
| `openneuro_mri_t2star_complex_3d` | `0.1σ` | **5.253 b/c (6.09x)** | 5.502 b/c (5.82x) | 5.522 b/c (5.79x) | **+4.64%** (worse) |

### 4.2 Unquantized Sub-Chunked Float Residual Variance (`0.5 * log2(var_CPole / var_RealAR2)`)

| Dataset | Single-Complex-Pole vs. Real AR(2) | Winner | Physical Reason |
| :--- | ---: | :---: | :--- |
| `umbra_sar_slc_2d` | `+0.103` b/comp | Real AR(2) | Modest carrier phase (`-8°..-14°`); 2nd lag captures Spotlight PSF roll-off (`c2 < 0`). |
| `mri_kspace_complex_3d` | **`-0.109` b/comp** | **Complex Pole** | Off-center FOV induces strong linear phase rotation (`+107°` in `kx`, `+50°` in `ky_line`). |
| `openneuro_mri_t2star_complex_3d` | `+0.139` b/comp | Real AR(2) | Smooth anatomical ramps (`c1 ≈ +1.45, c2 ≈ -0.45`, angle `≈ 0°`) need 2 real poles on both `x` and `y`. |

### 4.3 Architectural Takeaway on Complex-Pole Prediction
- Replacing Real AR(2) unconditionally with a single complex pole is a modest win on quantized frequency-domain k-space (`-1.4%` to `-2.3%` bytes) and quantized SAR SLC (`-1.2%`), **but regresses by `+3.9%` to `+4.6%` on smooth spatial complex MRI** (`openneuro_mri_t2star_complex_3d`) where 2nd-order real smoothness dominates over phase rotation — and requires linear arithmetic rather than log-domain floats. If explored in a future `LPCodec2` track, it should remain an optional per-axis/per-subchunk mode alongside Real AR(2).

---

## 5. `lpcodec-lab` Prototype: Per-Subchunk `SignSplitCenteredMag` (`--mode complex`, `--mode signmag`)

To solve the zero-crossing float ULP crater without introducing tANS/Huffman tables, FPU instructions, or complex-specific wire types, we prototyped **`FloatEncodingKind::SignSplitCenteredMag`** (`kind_id = 3` in `crates/lpcodec-lab/src/float_map.rs`, paired with `LPCodecD`-parity 1-bit `Subexp/Rice+Esc16` in `crates/lpcodec-lab/src/subexp.rs`):

1. **Bit-exact, FPU-free forward/inverse bijection:**
   - Strip common trailing mantissa zeros `tz` over valid elements (`eff_width = W - 1 - tz`, in `8..=31` for `f32` and `11..=63` for `f64`).
   - Emit the valid-element sign bitplane via `mask.rs` (`encode_mask` / `decode_mask` over `eff_shape` when dense, or `&[num_valid]` when partial `nodata`/`dominant_bg` is active): spends `1.000` bit/sample (`Raw`) on 50/50 random signs and run-length-codes coherent sign regions automatically.
   - Select `mag_ref` in $O(N)$ via `select_nth_unstable(n_valid / 2)` (median shifted magnitude `mag_s = (raw & mag_mask) >> tz`), emit `mag_ref` (`eff_width` header bits), and pass `d_mag = sign_extend(mag_s.wrapping_sub(mag_ref), eff_width)` directly into the **unchanged ND AR(2) cascade + `Subexp/Rice+Esc16`**.
   - Reconstruct branchlessly with zero FPU operations and zero overflow branches:
     `mag_s = ((val as u64).wrapping_add(mag_ref)) & ((1u64 << eff_width) - 1)`, `raw = (sign << (W - 1)) | (mag_s << tz)` — preserving `+0.0`, `-0.0`, subnormals, `±Inf`, and canonical/non-canonical `NaN`s bit-for-bit.
2. **Fast $O(N)$ adaptive gate (`FloatMode::AdaptiveSignMagFast`):**
   - Single-sign sub-chunks (`n_neg == 0` or `n_pos == 0` with `< 10` octaves span) run **only** `TotalOrderTzSqueeze` (1 pass).
   - High-zero-crossing sub-chunks (`min(n_neg, n_pos) >= 12.5%` and `> 20%` adjacent sign flips, e.g. SAR & k-space) run **only** `SignSplitCenteredMag` (1 pass).
   - Mixed zero-crossing sub-chunks (`<= 20%` sign flips, e.g. 7T spatial MRI & atmospheric wind fields) evaluate both and emit the smaller bitstream (`FloatMode::AdaptiveSignMag` evaluates both on every non-decimal float sub-chunk as an exact upper bound).

### 5.1 Complex Corpus Results (`36.82 MiB`, `(..., 2)` Zero-Copy Adapter, 100% Bit-Exact Verified)

| Dataset | `BShfE` | `PcoInt` | `PcoSpl` | `LabBase` (no SignMag) | `SignMag` (1-pass) | **`LPC-D` (Verus)** | **`AdpExct`** | `AdpF+MP` | `LPC-D` Enc/Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `umbra_sar_slc_2d` (`c64`) | `1.17x` | `1.185x` | `1.184x` | `1.096x` | **`1.192x`** | **`1.192x`** | **`1.192x`** | `1.192x` | `29 / 157` |
| `mri_kspace_complex_3d` (`c128`) | `1.13x` | `1.143x` | `1.142x` | `1.101x` | **`1.147x`** | **`1.147x`** | **`1.147x`** | `1.147x` | `52 / 261` |
| `openneuro_mri_t2star_complex_3d` (`c64`) | `1.27x` | `1.241x` | `1.296x` | `1.284x` | `1.300x` | **`1.303x`** | **`1.306x`** | `1.301x` | `25 / 121` |
| `alma_antennae_vis_4d` (`c64`, `34.9% NaN`) | `1.79x` | `1.752x` | `1.751x` | `1.703x` | **`1.837x`** | **`1.828x`** | **`1.837x`** | `1.837x` | `34 / 165` |
| **Weighted Total (`36.82 MiB`)** | **`1.31x`** | **`1.295x`** | **`1.316x`** | **`1.278x`** | **`1.332x`** | **`1.332x`** | **`1.334x`** | **`1.332x`** | **`32 / 158`** |

- **Beats both `PcoInt` and `PcoSpl` on all 4/4 complex datasets individually and in aggregate** (`1.192x vs 1.185x`, `1.147x vs 1.143x`, `1.303x vs 1.296x`, and **`1.828x vs 1.752x` (`+4.4%`)** on 4D `NaN`-masked ALMA `XRADIO` MSv4 visibilities), using the zero-copy `(..., 2)` single-chunk adapter at `~158 MB/s` single-threaded decode.
- Even on `umbra_sar_slc_2d` (`26.84 b/c` vs `26.96 b/c` i.i.d. bound) and `mri_kspace_complex_3d` (`55.79 b/c` vs `56.01 b/c` i.i.d. bound), `SignSplitCenteredMag` compresses **below** the zero-prediction i.i.d. Shannon bound because LPCodec's ND AR(2) cascade predicts the spatially smooth log-magnitude envelope `mag_s` across phase rotations.
- `mag_corr_probe` (`+MP`) is unnecessary: keeping standard signed correlation sub-chunking (`sc_shape = [14, 32, 32, 1]` on `openneuro_mri_t2star_complex_3d`) allows `TotalOrderTzSqueeze` to win single-sign interior sub-chunks while `SignSplitCenteredMag` wins noisy/zero-crossing sub-chunks (`1.302–1.306x` vs `1.301x`).

### 5.2 Non-Complex 30-Dataset Corpus Validation (`162.5 MB`, 100% Bit-Exact Verified)

Running `cargo run --release -p lpcodec-bench -- --mode signmag` across all 30 non-complex datasets (`162.5 MB`, 13 float + 17 integer arrays):

| Configuration | 30-DS Weighted | 30-DS Geomean | `wb2_ifs_ens_5d` | `cris_fs_swir_4d` | `noaa_ssh_sla_3d` | `cmip6_bitround_4d` | Enc / Dec (MB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LabBase` (`TotalOrderDecimal` + `Rice16`) | `2.236x` | `2.826x` | `1.251x` | `1.357x` | `7.816x` | `11.183x` | `22.2 / 99.6` |
| **`AdpFast` (`AdaptiveSignMagFast` + `Rice16`)** | **`2.243x`** | **`2.829x`** | **`1.282x`** (`124/128`) | **`1.368x`** (`110/256`) | **`7.816x`** (`0/64`) | **`11.183x`** (`0/256`) | **`21.0 / 100.6`** |
| `AdpExct` (`AdaptiveSignMag` + `Rice16`) | **`2.244x`** | **`2.829x`** | **`1.282x`** | **`1.368x`** | **`7.816x`** | **`11.183x`** | `18.0 / 100.2` |

- **Zero regressions across all 30/30 datasets**, while lifting zero-crossing real float datasets (`wb2_ifs_ens_5d` `+2.5%` ratio / `-2.4%` bytes; `cris_fs_swir_4d` `+0.8%` ratio) and slightly **increasing** aggregate decode throughput (`99.6 -> 100.6 MB/s`) at `< 6%` encode overhead (`22.2 -> 21.0 MB/s`).
- **Status — promoted & Verus-verified in `crates/lpcodec` (`1,646` verified items at milestone promotion; current baseline `3,243 verified, 0 errors` in [docs/verification.md](../verification.md)):** `SignSplitCenteredMag` (prefix `11` in `FloatTransformMeta`, `lemma_sign_mag_elem_roundtrip` across `F16`/`BF16`/`F32`/`F64`, zero FPU, zero lookup tables) is now active in the verified `LPCodecD` codec (`crates/lpcodec`), lifting both lossless complex compression (`1.185x -> 1.227x` weighted) and relative-tolerance complex compression (`Keep11`: `1.86x -> 2.16x` on SAR, `3.74x -> 4.33x` on k-space) while keeping the zero-copy `(..., 2)` adapter for `complex64`/`complex128` in `lpcodec-zarrs` and `lpcodec-py`.
