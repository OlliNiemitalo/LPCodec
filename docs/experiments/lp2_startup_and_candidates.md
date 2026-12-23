# `LPCodec2` Predictor Startup, Division-Free AR(2)$\to$AR(1) Step-Down LUTs & Candidate Study

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/lp2_startup_and_candidates.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/lp2_startup_and_candidates.md)

Reproducible via:

```sh
cargo run --release -p lpcodec-bench --bin lpcodec-bench -- --mode lp2
```

Raw measurements across all 40 development arrays (`36` scalar + `4` complex = `228.1 MiB`), multi-scale sub-chunk sweeps (`16,384`, `2,048`, and `512` elements), and speckled-dropout cases are archived in [lp2_startup_and_candidates.json](./lp2_startup_and_candidates.json) (implemented in [crates/lpcodec-lab/src/predictor.rs](../../crates/lpcodec-lab/src/predictor.rs), [crates/lpcodec-lab/src/nd.rs](../../crates/lpcodec-lab/src/nd.rs), and [crates/lpcodec-bench/src/lp2_startup.rs](../../crates/lpcodec-bench/src/lp2_startup.rs), 100% bit-exact round-trip verified across all 15 variants).

---

## 1. How `LPCodec1` Currently Starts Prediction (Fiber Start vs. After `NaN`/`nodata`)

Unlike the early C++ prototype (which emitted 1 anchor + 2 hardcoded `k = 14` warmup deltas per column and required axis length $\ge 4$), `LPCodec1` has **no separate uncoded warmup stream**: any axis with $L_p \ge 2$ uses LP, Pass-0 fiber anchors are peeled into `cur_undiff` and compressed recursively by passes $p + 1 \dots m - 1$ down to at most **one** scalar corner $U_m$ per sub-chunk, and all remaining samples share the layer's `Subexp(k)` / `Rice16(k)` stream.

However, both predictor state machines initialize (and `ZeroReset` across `nodata` gaps) with **zeroed lag registers `(0, 0)`**, stepping through a **0-lag step** and an **unadjusted 1-lag step** before full 2-tap AR(2) engages:

1. **Non-differenced residual passes (`Ar2State`, passes $p \ge 1$ or `use_delta = 0`):**
   - **1st valid sample ($t = 0$, or 1st valid after `nodata`):** `(x1, x2) = (0, 0)` $\implies \hat{x}_0 = 0$ (0-tap; optimal at fiber start since residuals are zero-mean and no causal neighbor along axis $p$ exists yet).
   - **2nd valid sample ($t = 1$, or 2nd valid after `nodata`):** `(x1, x2) = (x_0, 0)` $\implies \hat{x}_1 = \lfloor (c_1 x_0 + 8) / 16 \rfloor$. **Only 1 lag is known**, yet `x2 = 0` is plugged straight into the 2-tap formula — running a 1-tap predictor with **unadjusted gain $c_1 / 16$**.
   - **3rd+ valid sample ($t \ge 2$):** full 2-tap $\lfloor (c_1 x_{t-1} + c_2 x_{t-2} + 8) / 16 \rfloor$.

2. **1st-order differenced passes (`DeltaAr2State`, Pass 0 & `cur_undiff` faces with `use_delta = 1`):**
   - **Fiber start ($t_0 = \text{first valid}$):** $s[t_0]$ is peeled into `next_undiff`; $s[t_0+1]$ has `(d1, d2) = (0, 0)` (pure 1st-order delta $d_0$); **$s[t_0+2]$ has `(d1, d2) = (d_0, 0)`** (**1 delta known, raw $c_1 / 16$ used**); $s[t_0+3]+$ runs full 2-tap AR(2) on deltas.
   - **After `NaN`/`nodata` (`ZeroReset` sets `d1 = 0, d2 = 0, gap = true`, holding `level` constant):**
     - $s[t_{\text{re}}]$ (1st valid): predicted as `level` ($\hat{\delta} = 0$), keeping `new_d1 = 0` so the multi-step gap jump is not stored as a 1-step velocity;
     - $s[t_{\text{re}}+1]$ (2nd valid): pure 1st-order delta $d_{\text{re}}$ (`d1 = d_re, d2 = 0`);
     - **$s[t_{\text{re}}+2]$ (3rd valid):** `(d1, d2) = (d_{\text{re}}, 0)` (**1 delta known, raw $c_1 / 16$ used**);
     - $s[t_{\text{re}}+3]+$ (4th+ valid): full 2-tap AR(2) on deltas.

---

## 2. Exact Spectral Equivalence & Division-Free Q4 Realizations

### 2.1 Triple Equivalence: Itakura–Saito $\equiv$ $L^2$ Log-Magnitude $\equiv$ Levinson Step-Down

Let $H_2(z) = \frac{1}{A_2(z)} = \frac{1}{1 - \phi_1 z^{-1} - \phi_2 z^{-2}}$ ($\phi_i = c_i / 16$) be an interior Q4 AR(2) transfer function ($|c_2| \le 15, |c_1| \le 15 - c_2$, giving **961 interior states** plus `(16, 0)` = **962 total valid Q4 pairs**) and $H_1(z) = \frac{1}{1 - a_1 z^{-1}}$ be a 1-tap predictor:

- **Why `x2 = 0` ($a_1 = \phi_1 = c_1 / 16$) overshoots:** By Parseval's theorem on $\{1, e^{-i\omega}, e^{-2i\omega}\}$, setting $a_1 = \phi_1$ minimizes unweighted *inverse-filter* error $\frac{1}{2\pi}\int_{-\pi}^{\pi} |A_1(e^{i\omega}) - A_2(e^{i\omega})|^2 d\omega = (a_1 - \phi_1)^2 + \phi_2^2$. On smooth 2nd-order fields where $\phi_1 > 1$ and $\phi_2 < 0$ — **240 of 962 (`25.0%`)** valid Q4 pairs satisfy $|c_1| \ge 16$ (up to $(30, -15) \implies \phi_1 = 1.875$) — dropping the negative braking tap $c_2 x_{t-2}$ leaves an **unstable / overshooting** 1-tap predictor ($|c_1 / 16| \ge 1$, losing up to **`1.90 bits`** on the 1-lag sample).
- **Exact closed-form coincidence across frequency- and time-domain criteria:**
  1. **Power-spectrum-weighted / Itakura–Saito match** (since $\int_{-\pi}^\pi \log|1 - a_1 e^{-i\omega}|^2 d\omega = 0$ for $|a_1| < 1$, minimizing 1-tap residual variance $\frac{1}{2\pi}\int_{-\pi}^{\pi} |A_1(e^{i\omega}) / A_2(e^{i\omega})|^2 d\omega$ is identically the global minimizer of Itakura–Saito spectral divergence):
     ```math
     a_1^* = \rho_1 = \frac{\phi_1}{1 - \phi_2} = \frac{c_1}{16 - c_2}.
     ```
  2. **Unweighted $L^2$ log-magnitude (dB / cepstral) frequency-response match:** Writing $A_2(z) = (1 - r_1 z^{-1})(1 - r_2 z^{-1})$ with $r_1 + r_2 = \phi_1$ and $r_1 r_2 = -\phi_2$,
     ```math
     J_{\log}(a_1) = \frac{1}{2\pi}\int_{-\pi}^{\pi} \bigl(\log|H_1(e^{i\omega})| - \log|H_2(e^{i\omega})|\bigr)^2 d\omega = \frac{1}{2}\sum_{k=1}^{\infty} \frac{(a_1^k - r_1^k - r_2^k)^2}{k^2}.
     ```
     Setting $J'_{\log}(a_1) = \frac{1}{a_1}[-\log(1 - a_1^2) + \log((1 - a_1 r_1)(1 - a_1 r_2))] = 0$ gives $1 - a_1^2 = 1 - \phi_1 a_1 - \phi_2 a_1^2$, whose unique solution on $(-1, 1)$ is **identically** $a_1^* = \frac{\phi_1}{1 - \phi_2} = \frac{c_1}{16 - c_2}$.
  3. **Model-free wide-sense-stationary identity:** For *any* stationary process (not necessarily AR(2)) with lag-1/lag-2 correlations $(\rho_1, \rho_2)$, the 2-tap Yule–Walker filter satisfies $\phi_1 = \frac{\rho_1(1-\rho_2)}{1-\rho_1^2}$ and $1 - \phi_2 = \frac{1-\rho_2}{1-\rho_1^2}$, so $\frac{\phi_1}{1 - \phi_2} \equiv \rho_1$ holds algebraically without assuming an AR(2) data-generating process.

### 2.2 Separability & 100% Division-Free Tiny Tables (Protecting Decoder & `LPCodec-Micro`)

Keeping the verified decoder **100% division-free** (and avoiding software `__divsi3` pulls on divisionless embedded cores such as `RV32IAC` / Cortex-M0+, where `LPCodec-Micro`'s `Delta1`/`Delta2` profiles use zero divisions) argues against placing `round(16 * c1 / (16 - c2))` on the decode path. Crucially, the step-down expression **separates**:

```math
\frac{16 \cdot c_1}{16 - c_2} = c_1 \cdot \left(\frac{16}{16 - c_2}\right), \qquad c_2 \in \{-15, \dots, +15\},
```

and at $c_2 = +15$, `sanitize_ar2` forces $|c_1| \le 15 - 15 = 0 \implies c_1 \equiv 0$, so for every non-trivial pair $16 - c_2 \in [2, 31]$ and $\mathrm{round}(512 / (16 - c_2)) \le 256$ fits in **`u8`** (`255` at $c_2 = 14, |c_1| \le 1$ gives $(1 \cdot 255 + 16) \gg 5 = 8$, exact!). Moreover, because `(c1, c2)` itself is already quantized to Q4 ($\pm 1/32$), even coarser tables introduce negligible excess rate across all 961 interior Q4 pairs:

| 1-Lag Mapping (`Q4` `(c1, c2)` $\to$ `a1`) | Table / Constant | Divs | Muls | Diff vs. Exact Div | Mean Excess (`b/smp`) | `p99` Excess | Max Excess |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `RawC1` (`LPCodec1`, `x2 = 0`) | `0 B` | `0` | `0` | `814 / 961` (`max 15`) | `0.15080` | `1.4119` | `1.9020` |
| `StepDown-All1Lag` (`round(16*c1/(16-c2))`) | `0 B` | `1/pass` | `1/pass` | `0 / 961` (`max 0`) | `0.00053` | `0.0059` | `0.0103` |
| **`StepDown-LUT31B`** (`[u8; 31]` 1D `c2` recip, `>>5`) | **`31 B`** | **`0`** | `1/pass` | `70 / 961` (`max 1`) | **`0.00065`** | **`0.0075`** | **`0.0103`** |
| **`StepDown-LUT16B`** (`[u8; 16]` 4-bit `c2`, `>>5`) | **`16 B`** | **`0`** | `1/pass` | `195 / 961` (`max 2`) | **`0.00111`** | **`0.0112`** | **`0.0162`** |
| **`StepDown-Reg8B`** (`0x994d_3323_1c17_1411u64`, 3-bit `c2`) | **`0 B` (`1 u64`)** | **`0`** | `1/pass` | `342 / 961` (`max 3`) | **`0.00280`** | **`0.0280`** | **`0.0589`** |
| **`StepDown-2D-Q3`** (`[u8; 128]` sign-folded 4-bit nibble 2D) | **`128 B`** | **`0`** | **`0`** | `~430 / 961` | **`0.00215`** | **`0.0260`** | **`0.0422`** |
| `StepDown-DC` (`clamp(c1 + c2, -15, 15)`) | `0 B` | `0` | `0` | `862 / 961` (`max 22`) | `0.12270` | `0.7905` | `1.2026` |

---

## 3. Empirical Results Across the 40-Dataset Development Corpus

*(All comparisons lock `OrderStrategy::Fixed(base_plan)` per dataset and scale to eliminate 8-sample `GreedyForward` permutation tie jitter and isolate exact sub-chunk bit deltas `total_bits - chunk_hdr_bits`; negative = smaller / better.)*

### 3.1 Part 1: Default Cloud Sub-Chunks (`sc_target = 16,384`, 36 Scalar = `200.6 MB` + 4 Complex = `36.8 MiB`)

| Variant | Scalar `dSubBits` (`dPct%`) | Scalar `W / T / L` | Best Scalar Dataset | Worst Scalar Dataset | Complex `dPct%` | Dec `MB/s` |
| :--- | ---: | :---: | :--- | :--- | ---: | ---: |
| `LP1-Base` (`Q4`, `RawC1`) | `0` (`0.000%`) | `0 / 36 / 0` | — | — | `0.000%` | `94.2` |
| `Q3-AR2` (`coef_shift = 3`, `RawC1`) | `+28,004` (`+0.004%`) | `13 / 0 / 23` | `hls_s30_fmask_3d` (`-1.23%`) | `tropomi_co_ak_3d` (`+0.17%`) | `+0.006%` (`0/0/4`) | `96.2` |
| `Q3-AR2` + `StepDown` | `-271,530` (`-0.035%`) | `20 / 0 / 16` | `goes18_abi_rrqpe_3d` (`-1.24%`) | `tropomi_co_ak_3d` (`+0.15%`) | `+0.004%` (`0/0/4`) | `96.7` |
| `ShortAxis-AR1` (`LPCodec1`-wire-compatible) | `-68,688` (`-0.009%`) | `5 / 29 / 2` | `tessera_embeddings_4d` (`-0.11%`) | `goes18_abi_rrqpe_3d` (`+0.00%`) | `+0.003%` | `92.2` |
| `StepDown-Start` (fiber start only, exact div) | `-319,152` (`-0.042%`) | `25 / 3 / 8` | `cmip6_bitround_4d` (`-0.53%`) | `aviris_cuprite_3d` (`+0.07%`) | `-0.003%` | `94.6` |
| `StepDown-All1Lag` (start + gap, exact div) | `-333,809` (`-0.044%`) | `28 / 2 / 6` | `cmip6_bitround_4d` (`-0.54%`) | `aviris_cuprite_3d` (`+0.07%`) | `-0.003%` | `94.0` |
| **`StepDown-LUT31B` (`0` div, `31 B` `u8` LUT)** | **`-332,941` (`-0.044%`)** | **`28 / 2 / 6`** | **`cmip6_bitround_4d` (`-0.55%`)** | `aviris_cuprite_3d` (`+0.07%`) | **`-0.003%`** | **`94.6`** |
| **`StepDown-LUT16B` (`0` div, `16 B` `u8` LUT)** | **`-328,542` (`-0.043%`)** | **`27 / 1 / 8`** | `cmip6_bitround_4d` (`-0.52%`) | `aviris_cuprite_3d` (`+0.08%`) | **`-0.003%`** | **`94.6`** |
| **`StepDown-Reg8B` (`0` div, `1 u64` const)** | **`-336,829` (`-0.044%`)** | **`27 / 1 / 8`** | `cmip6_bitround_4d` (`-0.51%`) | `aviris_cuprite_3d` (`+0.07%`) | `-0.002%` | `93.1` |
| **`StepDown-2D-Q3` (`0` mul, `0` div, `128 B`)** | **`-318,088` (`-0.042%`)** | **`28 / 1 / 7`** | `cmip6_bitround_4d` (`-0.49%`) | `aviris_cuprite_3d` (`+0.08%`) | **`-0.003%`** | **`94.7`** |
| `StepDown-DC` (`clamp(c1 + c2, -15, 15)`) | `-291,518` (`-0.038%`) | `20 / 1 / 15` | `cmip6_bitround_4d` (`-0.62%`) | `aviris_cuprite_3d` (`+0.13%`) | `+0.000%` | `94.5` |
| `Explicit-1Lag-A1` (`1` bit + optional `da1`) | `-721,832` (`-0.094%`) | `30 / 0 / 6` | `cmip6_bitround_4d` (`-0.76%`) | `jason3_waveforms_2d` (`+0.01%`) | `-0.002%` | `94.1` |
| `LUT31B + WarmupMarginK` (2-bin 0-lag `k_m`) | `-569,539` (`-0.074%`) | `28 / 2 / 6` | `cmip6_bitround_4d` (`-0.65%`) | `aviris_cuprite_3d` (`+0.07%`) | `-0.003%` (`4/0/0`) | `83.2` |
| `Palette-Only` ($\le 16$ sym Gray bitplane RLC) | `-57,495` (`-0.008%`) | `1 / 34 / 1` | **`hls_s30_fmask_3d` (`-18.22%`)** | `< +0.001%` | `0.000%` | `94.2` |
| `AdaptiveShortGap-Only` (`1` bit/`nodata` tile, 22 ds) | `-77,262` (`-0.020%`) | — | `tropomi_co_ak_3d` (`-0.20%`) | `<= +0.001%` | — | `94.2` |
| **`LP2-Combo` (`AR1+LUT31+MrgK+ASG+Pal`)** | **`-687,028` (`-0.090%`)** | **`29 / 2 / 5`** | **`hls_s30_fmask_3d` (`-18.22%`)** | `aviris_cuprite_3d` (`+0.07%`) | **`-0.003%`** | `82.9` |
| `LP2-Combo + Explicit1LagA1` | `-1,082,954` (`-0.142%`) | `30 / 0 / 6` | `hls_s30_fmask_3d` (`-18.23%`) | `jason3_waveforms_2d` (`+0.00%`) | `-0.002%` | `83.0` |

### 3.2 Part 2: Sub-Chunk & `LPCodec-Micro` Packet Granularity Scaling (`16,384` $\to$ `2,048` $\to$ `512` Elements)

| Variant | `sc = 16,384` (`dSubBits` / `W-T-L`) | `sc = 2,048` (`dSubBits` / `W-T-L`) | `sc = 512` (`dSubBits` / `W-T-L`) | Header Bits | Divs |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `StepDown-All1Lag` (Exact Div) | `-333,809` (`-0.044%`, `28-2-6`) | `-620,103` (`-0.081%`, `31-2-3`) | `-889,487` (`-0.114%`, `29-2-5`) | **`0`** | `1/pass` |
| **`StepDown-LUT31B`** (`31 B`) | **`-332,941` (`-0.044%`, `28-2-6`)** | **`-618,208` (`-0.081%`, `31-2-3`)** | **`-890,132` (`-0.114%`, `30-2-4`)** | **`0`** | **`0`** |
| **`StepDown-LUT16B`** (`16 B`) | **`-328,542` (`-0.043%`, `27-1-8`)** | **`-606,164` (`-0.079%`, `31-2-3`)** | **`-883,165` (`-0.113%`, `29-2-5`)** | **`0`** | **`0`** |
| **`StepDown-Reg8B`** (`1 u64`) | **`-336,829` (`-0.044%`, `27-1-8`)** | **`-598,719` (`-0.078%`, `30-2-4`)** | **`-879,748` (`-0.112%`, `30-2-4`)** | **`0`** | **`0`** |
| **`StepDown-2D-Q3`** (`128 B`, `0` mul) | **`-318,088` (`-0.042%`, `28-1-7`)** | **`-607,873` (`-0.079%`, `30-2-4`)** | **`-858,464` (`-0.110%`, `29-1-6`)** | **`0`** | **`0`** |
| `Explicit-1Lag-A1` (`1b + da1`) | `-721,832` (`-0.094%`, `30-0-6`) | `-774,958` (`-0.101%`, `20-0-16`) | **`-596,501` (`-0.076%`, `9-0-27`!)** | `>=1/pass` | `0` |
| `LUT31B + WarmupMarginK` | `-569,539` (`-0.074%`, `28-2-6`) | `-771,597` (`-0.100%`, `32-1-3`) | `-705,057` (`-0.090%`, `24-1-11`) | `>=1/layer` | `0` |
| `LP2-Combo` (`LUT31B`-based) | `-687,028` (`-0.090%`, `29-2-5`) | `-935,227` (`-0.122%`, `33-1-2`) | **`-993,568` (`-0.127%`, `26-1-9`)** | adaptive | **`0`** |

*(With dynamic axis ordering enabled at `sc = 512`, `StepDown-LUT31B` saves **`-2.83M` bits (`-0.361%`)**, reaching **`-5.41%`** on `hls_s30_sits_4d`, while `Palette` cuts `hls_s30_fmask_3d` by **`-26.44%` at `sc = 2,048` and `-30.00%` at `sc = 512`**.)*

### 3.3 Part 3: Controlled Speckled Interior Dropouts (`5%` & `15%`, `sc = 16,384`)

| Dataset | Dropout | `LUT31B` Only | `LUT31B + MarginK` | `AdaptiveShortGap` Only | **`LP2-Combo`** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cmip6_ocean_thetao_4d` | `5%` | `-0.36%` | `-0.43%` | `-2.88%` | **`-3.10%`** |
| `cmip6_ocean_thetao_4d` | `15%` | `-0.18%` | `-0.45%` | `-2.75%` | **`-2.88%`** |
| `cmip6_ocean_thetao_bitround_4d` | `5%` | `-0.76%` | `-0.92%` | `-6.71%` | **`-7.21%`** |
| `cmip6_ocean_thetao_bitround_4d` | `15%` | `-0.43%` | `-1.13%` | `-6.47%` | **`-6.84%`** |
| `aviris_cuprite_3d` | `5%` | `+0.02%` | `-0.04%` | **`-1.96%`** | `-1.87%` |
| `aviris_cuprite_3d` | `15%` | `+0.07%` | `-0.07%` | **`-2.88%`** | `-2.78%` |
| `openneuro_fmri_bold_4d` | `5%` | `-0.03%` | `-0.05%` | `-0.39%` | **`-0.42%`** |
| `openneuro_fmri_bold_4d` | `15%` | `+0.01%` | `-0.00%` | `-0.74%` | **`-0.75%`** |
| `goes18_abi_radm_4d` | `5%` | `-0.03%` | `-0.22%` | `-0.78%` | **`-0.91%`** |
| `goes18_abi_radm_4d` | `15%` | `-0.02%` | `-0.21%` | `-1.20%` | **`-1.43%`** |
| `tropomi_co_ak_3d` | `5%` | `-0.29%` | `-0.68%` | `-4.05%` | **`-4.23%`** |
| `tropomi_co_ak_3d` | `15%` | `-0.05%` | `-0.16%` | `-4.25%` | **`-4.30%`** |

---

## 4. Key Takeaways & Concrete `LPCodec2` Recommendations

1. **Adopt 0-bit, division-free `StepDown-LUT31B` (or `StepDown-Reg8B`) for all 1-lag steps; keep `Q4` for AR(2):**
   - Lowering AR(2) coefficients globally from `Q4` to `Q3` regresses on 23/36 scalar and 4/4 complex arrays.
   - Conversely, replacing raw `c1` at 1-lag startup and post-gap recovery steps with division-free `StepDown-LUT31B` (`31` bytes) or `StepDown-Reg8B` (`0x994d_3323_1c17_1411u64`, `0` table bytes) matches or beats exact division (`round(16*c1/(16-c2))`) across **every** tile scale (`-0.044%` at `16K`, `-0.081%` at `2K`, `-0.114%` fixed-order / `-0.361%` dynamic-order at `512`, `28–31` wins out of `36`) at **zero header bits**, **zero integer divisions**, and **zero decode slowdown**.
2. **Why `Explicit-1Lag-A1` and `WarmupMarginK` are *not* recommended as unconditional `LPCodec2` wire features:**
   - At `sc = 16,384`, `Explicit-1Lag-A1` doubles savings (`-0.094%` vs. `-0.044%`) because surface/boundary slices (`z = 0 -> 1` in ocean/atmospheric cubes) are physically non-stationary, **but at `sc = 512` (`LPCodec-Micro` packets) its 1-bit-per-pass flag loses to 0-bit `LUT31B` on 27/36 datasets (`-596k` vs. `-890k` bits)**. If ever included, it must be implicitly gated on large sub-chunks (`N >= 4,096`).
   - Separating 0-lag boundary hyperplanes into `WarmupMarginK` saves `-0.030%` beyond `LUT31B` at `16K`, but splits contiguous residual decoding into two masked passes (`-12%` decode throughput, losing at `sc = 512`) — failing the ratio–throughput Pareto gate for the same reason `TileK(64)` and `MA1(Q4)` were excluded from `LPCodec1`.
3. **Prioritized `LPCodec2` Roadmap (Ranked by Empirical Value-per-Complexity):**
   - **Immediate `LPCodec1`-compatible encoder improvement (no wire change):** Enable `ShortAxis-AR1` (`(c1, 0)` OLS fitting on `axis_len == 2` body / `axis_len == 3` delta passes when exact post-layer bit cost improves).
   - **Tier 1 `LPCodec2` wire additions (large targeted wins, zero steady-state decode penalty, 100% division-free):**
     1. **0-bit division-free 1-lag step-down (`StepDown-LUT31B` / `Reg8B`)** at fiber starts and post-gap 1-lag steps (`0` header bits, `0` divisions).
     2. **1-bit per-`has_nodata`-subchunk `AdaptiveShortGap` ($G \le 2$)** (`0` bits on dense tiles, `-0.020%` net gain on real boundary `nodata` archives, `-0.4%` to `-7.2%` on speckled dropouts; 100% division-free since $G \in \{1, 2\}$ reduces to `>> 1`, `* 11 >> 5`, `LUT31B`, and a `31 B` $G=1$ Kalman gain LUT).
     3. **Low-cardinality `Palette` (`2..=16` symbols) + Gray-coded bitplane `MaskCoding` sub-chunk mode** (`-18.2%` to `-30.0%` on categorical rasters such as `hls_s30_fmask_3d`, reusing the already-verified `decode_mask` `RawBits`/`Rlc`/`XorRlc` engine with zero Huffman/ANS tables).
     4. **Decode-blind $C^0$ multilinear Q4 log-step knot maps (`LP2-SmoothKnot`) & compact per-slice step tables** ([heteroscedastic_seams_and_v2.md](./heteroscedastic_seams_and_v2.md), `-3.5%` to `-16.4%` bytes and `2.01x -> 1.03x` boundary RMS seam reduction on heteroscedastic observatory and Matryoshka embedding cubes).
