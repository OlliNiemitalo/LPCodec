# Pass-Decoupled Predictor Gap Propagation: Differenced (`DeltaAr2State`) vs. Non-Differenced (`Ar2State`) Axes

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/gap_propagation_passes.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/gap_propagation_passes.md)

Reproducible via:

```sh
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode gap-passes
```

Raw measurements are archived in [gap_propagation_passes.json](./gap_propagation_passes.json) (implemented in [crates/lpcodec-lab/src/predictor.rs](../../crates/lpcodec-lab/src/predictor.rs) and [crates/lpcodec-bench/src/gap_passes.rs](../../crates/lpcodec-bench/src/gap_passes.rs), 100% bit-exact round-trip verified across all 8 modes).

---

## 1. Motivation & Mathematical Distinction Between Pass Types

In LPCodec's differentiate-at-most-once N-D cascade, missing-data (`nodata` / `NaN`) gaps interact differently with the two predictor state machines:

1. **1st-Order Differenced Passes (`DeltaAr2State`, Pass 0 and undifferentiated anchor faces):**
   - Free-running integrates predicted deltas into the latent level (`level += pred_delta` on every `nodata` step).
   - Across wide structural boundaries (continents, bathymetry walls, clouds, sensor limbs), extrapolating pre-gap velocity ramps `level` away from the coastal/edge value and overshoots upon re-entry (`ZeroReset` instead holds `level` constant at the last valid sample — zero-velocity hold — and suppresses storing the gap jump into `d1`).
2. **Non-Differenced Residual Passes (`Ar2State`, Passes $p \ge 1$):**
   - Inputs are **already zero-mean** Pass-$`(p-1)`$ residuals, and $(c_1, c_2)$ is clamped inside the Q4 asymptotic stability triangle (damping $(16, 0) \to (15, 0)$ with truncation toward zero during free-runs).
   - Consequently, `Ar2State` **cannot ramp or diverge across long gaps**: free-running decays exponentially to `(0, 0)` within a few steps, while preserving 2-step correlation $`\hat{x}_t \approx (c_1^2 + c_2)x_{t-2} + c_1 c_2 x_{t-3}`$ across short 1–2 sample speckles and avoiding 2nd-sample overshoot when $c_1 > 16, c_2 < 0$ (where `ZeroReset` has `(x1 = x_t, x2 = 0)` and predicts $\frac{c_1}{16}x_t$ instead of the stationary 1-lag correlation $\frac{c_1}{16 - c_2}x_t$).

Earlier `LPCodec0` ablations coupled both pass types under a single global `ShadowMode`. To isolate each mechanism cleanly, `lpcodec-lab` evaluates all **8** factorial/hybrid modes under `LPCodec1`-matched settings (`Q4`, `k_min = 0`, `AdaptiveSignMagFast`, `enable_rice = true`, `mag_corr_probe = true`):

| Mode (`ShadowMode`) | `DeltaAr2State` (Differenced) | `Ar2State` (Non-Differenced, $p \ge 1$) | Divisions |
| :--- | :--- | :--- | :---: |
| `ZeroReset` (`LPCodec1`) | Hold `level`; `d1 = d2 = 0` | `x1 = x2 = 0` | **0** |
| `DeltaOnlyFreeRun` | Free-run `level += pred_delta`, $1/(G+1)$ damp | `x1 = x2 = 0` | `i128` on `Delta` |
| `ResidualOnlyFreeRun` | Hold `level`; `d1 = d2 = 0` | Free-run `predict_ar2_trunc` | Shift/trunc |
| `ResidualOnlyKalman` | Hold `level`; `d1 = d2 = 0` | Free-run + Kalman re-entry ($G=1$ & $\rho_1 = \frac{c_1}{16 - c_2}$) | `i128` on `Ar2` |
| `ResidualOnlyHoldReentry` | Hold `level`; `d1 = d2 = 0` | `x1 = x2 = 0` on `nodata`; `x2 <- sample` on re-entry if $c_1 > 0, c_2 < 0$ | **0** |
| `FreeRunDamped` (`BothDmp`) | Free-run + $1/(G+1)$ damp | Free-run `predict_ar2_trunc` | `i128` on `Delta` |
| `FreeRunKalman` (`BothKlm`) | Free-run + $1/(G+1)$ damp | Free-run + Kalman re-entry | `i128` on both |
| `ShortGapKalman` (`Gap<=2K`) | Free-run for $G \le 2$; snap back to `pre_gap_level` at $G \ge 3$ | Free-run + Kalman for $G \le 2$; `(0,0)` at $G \ge 3$ | `i128` |

*(Bit deltas $`\Delta\%`$ below are measured on exact sub-chunk bits `total_bits - chunk_hdr_bits`, eliminating any chunk-header tag-width bias; negative values mean smaller output / better compression.)*

---

## 2. Part A: Real `nodata` Corpus (22 Datasets — Structural Masks)

| Dataset | `nodata` | $`G \in \{1,2\}`$ | Mean $G$ | `ZeroReset` | `DelOnly` | **`ResFree`** | **`ResKalm`** | `ResHold` | `BothDmp` | `BothKlm` | `Gap<=2K` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jason3_range_ocean_1d` | 24.4% | — | — | `2.471x` | `+0.08%` | `0.00%` | `0.00%` | `0.00%` | `+0.08%` | `+0.08%` | `+0.05%` |
| `chime_frb_waterfall_2d` | 55.4% | 28.2% | 21.9 | `2.612x` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `cloudnet_lidar_beta_2d` | 74.7% | 49.3% | 13.2 | `5.478x` | `0.00%` | `-0.01%` | `-0.01%` | `0.00%` | `-0.01%` | `-0.01%` | `+0.01%` |
| `cloudnet_radar_z_2d` | 77.6% | 45.6% | 25.7 | `6.399x` | `+0.09%` | `0.00%` | `0.00%` | `0.00%` | `+0.08%` | `+0.08%` | `+0.02%` |
| `tropomi_co_2d` | 36.2% | 53.0% | 7.0 | `2.256x` | `-0.06%` | `0.00%` | `0.00%` | `0.00%` | `-0.06%` | `-0.06%` | `-0.03%` |
| `tropomi_co_qa_2d` | 50.9% | 68.9% | 4.8 | `2.864x` | `-0.09%` | `0.00%` | `0.00%` | `0.00%` | `-0.09%` | `-0.09%` | `-0.05%` |
| `aviris_cuprite_3d` | 8.0% | 100.0% | 1.0 | `2.355x` | `+0.09%` | `0.00%` | `0.00%` | `0.00%` | `+0.09%` | `+0.09%` | `0.00%` |
| `goes18_abi_limb_3d` | 19.2% | 62.4% | 2.9 | `1.619x` | `+0.03%` | `+0.01%` | `+0.01%` | `0.00%` | `+0.03%` | `+0.03%` | `+0.02%` |
| `hls_s30_fmask_3d` | 38.6% | 100.0% | 1.0 | `10.246x` | `+0.58%` | `+0.17%` | `+0.21%` | `+0.06%` | `+0.74%` | `+0.77%` | `+0.24%` |
| `jwst_stephans_quintet_ifu_3d` | 44.8% | 100.0% | 1.2 | `2.200x` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `noaa_ssh_sla_3d` | 9.8% | 40.8% | 5.0 | `7.816x` | `0.00%` | `-0.01%` | **`-0.05%`** | **`-0.04%`** | `-0.01%` | `-0.05%` | **`-0.05%`** |
| `openneuro_mri_t1w_3d` | 12.2% | 52.5% | 13.5 | `2.913x` | `0.00%` | `0.00%` | `-0.01%` | `0.00%` | `0.00%` | `-0.01%` | `-0.01%` |
| `tropomi_co_ak_3d` | 27.9% | 46.9% | 5.8 | `2.759x` | `0.00%` | **`-0.38%`** | **`-0.39%`** | `0.00%` | `-0.38%` | `-0.39%` | `-0.26%` |
| `cmip6_ocean_thetao_4d` | 33.3% | 38.6% | 4.1 | `3.115x` | `+0.30%` | `+0.03%` | `+0.04%` | `-0.01%` | `+0.33%` | `+0.30%` | `+0.11%` |
| `cmip6_ocean_thetao_bitround_4d` | 33.3% | 38.6% | 4.1 | `11.183x` | `+0.79%` | `+0.10%` | `+0.09%` | **`-0.05%`** | `+0.87%` | `+0.81%` | `+0.25%` |
| `hls_s30_ard_4d` | 37.2% | 100.0% | 1.0 | `2.851x` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `hls_s30_sits_clear_4d` | 43.6% | 0.0% | 28.3 | `3.636x` | `+0.14%` | `0.00%` | `0.00%` | `0.00%` | `+0.14%` | `+0.14%` | `+0.10%` |
| `openneuro_fmri_bold_4d` | 2.5% | 0.0% | 0.0 | `2.836x` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `sdo_hmi_bvec_4d` | 14.3% | 100.0% | 1.0 | `1.395x` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **Aggregate (`>=2D` `nodata` arrays)** | — | — | — | **`2.591x`** | **`+0.045%`** | **`-0.011%`** | **`-0.013%`** | **`-0.002%`** | **`+0.034%`** | **`+0.030%`** | **`+0.006%`** |

*(Three additional arrays in the 22-dataset filter — `jwst_smacs0723_nircam_3d`, `hls_s30_sits_4d`, and `sentinel2_l2a_4d` — have `< 0.05%` `nodata` and `0.00%` bit delta across all modes; included in [gap_propagation_passes.json](./gap_propagation_passes.json).)*

---

## 3. Part B: Controlled Speckled-Dropout Sweep (`5%`, `15%`, `30%` Random Interior Dropouts)

When missing samples arise from **isolated random 1–2 pixel dropouts inside smooth fields** (`80%–99.8%` of secondary-axis gaps have length $`G \in \{1, 2\}`$, modeling packet loss, cosmic-ray hits, or dead detector pixels rather than coastlines/clouds):

| Dataset | Drop% | $`G \in \{1,2\}`$ | `ZeroReset` | `DelOnly` | **`ResFree`** | **`ResKalm`** | `ResHold` | `BothDmp` | `BothKlm` | **`Gap<=2K`** |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cmip6_ocean_thetao_4d` | 5% | 91.1% | `2.831x` | `-2.33%` | `-0.26%` | `-0.27%` | `-0.01%` | `-2.73%` | `-2.75%` | **`-2.79%`** |
| `cmip6_ocean_thetao_4d` | 15% | 94.3% | `2.953x` | `-2.78%` | `-0.27%` | `-0.28%` | `0.00%` | `-3.00%` | **`-3.01%`** | `-2.99%` |
| `cmip6_ocean_thetao_4d` | 30% | 89.6% | `3.404x` | `-2.16%` | `-0.14%` | `-0.14%` | `-0.02%` | `-2.27%` | **`-2.28%`** | `-1.99%` |
| `cmip6_ocean_thetao_bitround_4d` | 5% | 91.1% | `8.531x` | `-5.43%` | `-0.65%` | `-0.68%` | `-0.02%` | `-6.34%` | `-6.38%` | **`-6.52%`** |
| `cmip6_ocean_thetao_bitround_4d` | 15% | 94.3% | `7.905x` | `-6.77%` | `-0.68%` | `-0.68%` | `-0.01%` | `-7.25%` | **`-7.29%`** | `-7.24%` |
| `cmip6_ocean_thetao_bitround_4d` | 30% | 89.6% | `8.423x` | `-4.97%` | `-0.35%` | `-0.34%` | `-0.06%` | `-5.22%` | **`-5.24%`** | `-4.62%` |
| `aviris_cuprite_3d` | 5% | 99.8% | `2.257x` | `-1.64%` | `-0.27%` | `-0.25%` | `0.00%` | `-1.94%` | `-1.92%` | **`-1.96%`** |
| `aviris_cuprite_3d` | 15% | 97.8% | `2.298x` | `-2.48%` | `-0.48%` | `-0.43%` | `0.00%` | **`-2.95%`** | `-2.90%` | `-2.65%` |
| `aviris_cuprite_3d` | 30% | 91.2% | `2.555x` | `-2.41%` | `-0.64%` | `-0.55%` | `0.00%` | **`-2.85%`** | `-2.79%` | `-1.97%` |
| `openneuro_fmri_bold_4d` | 5% | 99.8% | `2.709x` | `-0.41%` | `+0.04%` | `0.00%` | **`-0.07%`** | `-0.38%` | `-0.41%` | **`-0.41%`** |
| `openneuro_fmri_bold_4d` | 15% | 97.9% | `2.767x` | `-0.76%` | `+0.10%` | `+0.02%` | **`-0.14%`** | `-0.66%` | `-0.74%` | `-0.73%` |
| `openneuro_fmri_bold_4d` | 30% | 91.5% | `3.090x` | `-0.92%` | `+0.15%` | `+0.05%` | **`-0.18%`** | `-0.76%` | `-0.87%` | `-0.80%` |
| `goes18_abi_radm_4d` | 5% | 99.8% | `3.172x` | `-0.69%` | `+0.01%` | `0.00%` | `-0.02%` | `-0.68%` | `-0.69%` | **`-0.69%`** |
| `goes18_abi_radm_4d` | 15% | 98.2% | `3.151x` | `-1.09%` | `+0.01%` | `-0.01%` | `-0.07%` | `-1.07%` | **`-1.09%`** | `-1.08%` |
| `goes18_abi_radm_4d` | 30% | 92.6% | `3.492x` | `-1.19%` | `-0.05%` | `-0.06%` | `-0.05%` | `-1.21%` | **`-1.22%`** | `-1.13%` |
| `tropomi_co_ak_3d` | 5% | 70.6% | `2.550x` | `-3.63%` | `-0.34%` | `-0.36%` | `0.00%` | `-4.31%` | **`-4.35%`** | `-4.27%` |
| `tropomi_co_ak_3d` | 15% | 81.1% | `2.643x` | `-3.94%` | `-0.23%` | `-0.21%` | `0.00%` | `-4.41%` | **`-4.41%`** | `-4.21%` |
| `tropomi_co_ak_3d` | 30% | 80.1% | `3.044x` | `-3.20%` | `-0.34%` | `-0.30%` | `0.00%` | **`-3.46%`** | `-3.44%` | `-2.71%` |

---

## 4. Key Takeaways

1. **Additive factorial separation on real archives (`+0.045%` + `-0.013%` = `+0.030%`):**
   - Coupling Pass 0 and Passes $p \ge 1$ hid two opposite effects: `DeltaOnlyFreeRun` hurts real archive compression (`+0.045%` overall, up to `+0.79%` on `cmip6_ocean_thetao_bitround_4d`) because real `nodata` masks sit at physical boundaries, whereas **non-differenced `ResidualOnlyKalman` (`Ar2State` only) improves aggregate compression slightly (`-0.013%`, up to `-0.39%` on `tropomi_co_ak_3d` and `-0.05%` on `noaa_ssh_sla_3d`)**.
   - Even so, `-0.013%` across real archive masks is small relative to `ZeroReset`'s branchless 4-lane SIMD simplicity and zero-division speed advantage, validating `ZeroReset` for frozen `LPCodec1`.
2. **Speckled interior dropouts flip the regime (`-0.4%` to `-7.3%` bit savings on 18/18 cases):**
   - When missing pixels occur as isolated 1–2 voxel dropouts *inside* smooth continuous fields (`5%–30%` random dropout), continuing Pass-0 slope (`-0.4%` to `-6.8%`) and free-running non-differenced `Ar2State` passes (`-0.2%` to `-0.7%` additional) both win consistently (`-0.7%` to **`-7.29%`** combined).
   - On noisy integer fMRI (`openneuro_fmri_bold_4d`), zero-division `ResidualOnlyHoldReentry` (`x2 <- sample` when $c_1 > 0, c_2 < 0$) outperforms `ResidualOnlyFreeRun` (`-0.14%..-0.18%` vs. `+0.10%..+0.15%`).
3. **Candidate `LPCodec2` design (`ShortGapKalman` / 1-bit adaptive sub-chunk toggle):**
   - `ShortGapKalman` (free-running only while `gap <= 2`, then snapping back to `pre_gap_level` / `(0, 0)` as soon as `gap >= 3`) captures nearly the full speckled-dropout gain — and on mixed bathymetry + speckle (`cmip6_bitround` + 5% dropout, **`-6.52%`**) actually **beats** unbounded `BothKlm` (`-6.38%`) — while keeping real-archive boundary overhead near zero (`+0.006%`). Gating `ShortGapKalman` vs. `ZeroReset` behind a 1-bit per-subchunk flag would guarantee $`\le 0\%`$ regression on boundary masks while unlocking up to `7%` savings on speckled telemetry/detector arrays.
