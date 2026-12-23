# Per-(Sub-)Chunk Error Seams & `LPCodec2` Decode-Blind Per-Element Tolerance Study

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/heteroscedastic_seams_and_v2.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/heteroscedastic_seams_and_v2.md)

Empirical and mathematical investigation of:
1. **Boundary seams induced by spatially varying per-(sub-)chunk tolerances** (`encode_array_heteroscedastic` / `encode_array_noise_sigma_map` in frozen `LPCodec1`), both **without** and **with** `Threefry-4x32-12` subtractive RPDF dithering, and how this governs practitioner recommendations;
2. **`LPCodec2` format candidates for decode-blind per-element error tolerances** — utilizing auxiliary per-pixel standard-error data (e.g. Sentinel-5P TROPOMI `carbonmonoxide_total_column_precision`, ACTRIS Cloudnet `Z_error`, STScI JWST `ERR` extensions) **known only at encode time** (`0` auxiliary inputs at decode time) to simultaneously **reduce compressed size** and **eliminate rectangular sub-chunk variance seams**.

Reproduce all experiments and JSON/PNG outputs ([heteroscedastic_seams_and_v2.json](./heteroscedastic_seams_and_v2.json)) via:
```sh
tmp/heldout_venv/bin/python scripts/exp_heteroscedastic_seams_and_v2.py
tmp/heldout_venv/bin/python scripts/plot_error_bounded_and_seams.py
```

![Per-(sub-)chunk error seams and LPCodec2 decode-blind smooth-knot per-element tolerances](../images/heteroscedastic_seams_and_v2.png)

---

## 1. Do Per-(Sub-)Chunk Allowed Error Settings Create Seams in `LPCodec1`?

When a single scalar tolerance (`Tolerance::Absolute` or `Tolerance::Relative`) is used across a chunk, `LPCodec1` has **zero predictor seams** (the N-D cascade is lossless on quantized integers $q$) and **zero quantizer seams** (`scale_bits` is purely a function of `(dtype, max_error)`, `SC_TAG_DITHERED` still subtracts dither on constant-$q$ tiles, and `preserve_zero_in_lossy` is chunk-wide; [subtractive_dithering.md §6](./subtractive_dithering.md)).

When the **allowed error itself varies across sub-chunks** (`Δ_A != Δ_B` across adjacent tiles $A, B$, as in `encode_array_heteroscedastic` / `encode_array_noise_sigma_map` where $\Delta_{\text{tile}} \propto \min_{i \in \text{tile}} \sigma_i$), two distinct orders of boundary effects arise:

| Regime (`512×512` `f32`, `128×128` tiles, smooth `16×` $\sigma(x)$ ramp) | Ratio | Seam `BGER` | Quantization RMS Jump (`x=256`) | Total Physical+Quant RMS Jump | Lag-1 `AC1` | Zero-Grad Terracing |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Smooth prior ($\eta = 0$) — Flat-Min SubDith** | `18.34x` | `1.001` | `1.013×` | `1.013×` | `-0.0027` | `0.60%` |
| **Smooth prior ($\eta = 0$) — `LP1` Per-Subchunk Undithered** | `34.03x` | **`1.153`** | **`2.002×`** | **`2.002×`** | **`+0.1717`** | **`66.96%`** |
| **Smooth prior ($\eta = 0$) — `LP1` Per-Subchunk SubDith** | `20.26x` | `0.921` | **`2.013×`** | **`2.013×`** | **`+0.0016`** | **`0.38%`** |
| **Smooth prior ($\eta = 0$) — `LP2` Smooth-Knot SubDith** | **`22.63x`** | `0.741` | **`1.034×`** | **`1.034×`** | **`-0.0006`** | **`0.34%`** |
| **Noisy sensor ($\eta \sim \mathcal{N}(0,\sigma^2)$) — Flat-Min SubDith** | `7.10x` | `0.990` | `1.009×` | `1.054×` | `+0.0028` | `0.14%` |
| **Noisy sensor ($\eta \sim \mathcal{N}(0,\sigma^2)$) — `LP1` Per-Subchunk SubDith** | `10.44x` | `0.905` | `1.991×` | **`1.079×`** | `-0.0007` | `0.14%` |
| **Noisy sensor ($\eta \sim \mathcal{N}(0,\sigma^2)$) — `LP2` Smooth-Knot SubDith** | **`10.99x`** | `0.723` | **`1.034×`** | **`1.062×`** | `+0.0017` | `0.14%` |

1. **Without subtractive dithering (`dither="none"`): First-order *value & gradient* seams.**
   Tile $A$ rounds deterministically onto $\Delta_A \mathbb{Z}$ while tile $B$ rounds onto an incommensurate lattice $\Delta_B \mathbb{Z}$, creating a coherent rectangular step discontinuity up to $\frac{1}{2}(\Delta_A + \Delta_B)$ at the sub-chunk boundary (`Seam BGER = 1.153` on the smooth prior, `1.206` on Cloudnet, `1.120` on TROPOMI CO) alongside `67.0%` zero-gradient terracing.
2. **With subtractive dithering (`dither="auto"`): Eliminates value/gradient-bias seams, leaving only a second-order *variance* step.**
   Because $\mathbb{E}[\hat{x}_i \mid \mathbf{x}] = x_i$ and $\mathrm{Cov}(e_i, e_j) = 0$ on both sides, all coherent step edges and gradient biases vanish (`AC1 = +0.0016`, terracing `0.38%`). However, conditional quantization error RMS still steps from $\Delta_A/\sqrt{12}$ to $\Delta_B/\sqrt{12}$ (`2.013×` across $x=256$):
   - **When $\sigma_i$ reflects true additive instrument noise already present in $x_i$** and `step_over_sigma <= 0.5..1.0`, total pixel variance is $\sigma_i^2 + \Delta_{\text{tile}}^2/12 \in [1.02\sigma_i^2, 1.08\sigma_i^2]$ (`+1%` to `+4%` RMS), so the quantization variance step is submerged beneath the physical noise (`Total RMS Jump = 1.079×` vs. true physical `1.054×`).
   - **When the field is smooth/denoised** (or `step_over_sigma > 1`), rectangular sub-chunk tiles show visible grain steps (`2.013×` RMS jump), and a single low-$\sigma$ pixel inside a $128\times 128$ tile forces $\min_{i \in \text{tile}}\sigma_i$ down across the entire tile.
3. **Resulting `LPCodec1` practitioner recommendations:**
   - Use **`Tolerance::Relative` (+ `AutoWithRelative`)** whenever uncertainty scales multiplicatively with $|x_i|$ (lidar, SAR speckle, high-count photon noise): precision adapts continuously at *every sample* with **zero** tile variance steps.
   - Use **`noise_sigma_map` / `max_error_map` with `DitherMode::Auto` and `step_over_sigma <= 1.0`** when additive detector/retrieval noise $\sigma_i$ varies across swaths or seasons (`-5.6%` to `-13.2%` smaller than flat-minimum tolerance in Table 2 with physical noise masking the `≤4%` RMS tile step). Avoid `dither="none"` or aggressive `step_over_sigma > 1.5` on smooth fields.

---

## 2. `LPCodec2` Research: Decode-Blind Per-Element Error Tolerances via $C^0$ Convex-Bounded Knot Maps

### 2.1 Why Naive Decode-Blind Approaches Fail

1. **Zero-sideband greedy causal tube clamping (`LP2-ZeroSideband-Tube`):** Using a single flat grid $\Delta_0$ (`0` sideband bits) and clamping $q_t \in [\lceil(x_t - e_t)/\Delta_0\rceil, \lfloor(x_t + e_t)/\Delta_0\rfloor]$ closest to $\hat{q}_{t-1}$ **loses in compressed size on 5/5 real datasets** (`+12%` to `+20%` larger than `LP1-Subchunk`) because any step change emits fine-grid $\Delta_0$ bits, while clamping toward $\hat{q}_{t-1}$ injects severe "worm" autocorrelation (`AC1 = +0.553` on Cloudnet, `+0.273` on JWST NIRCam) and `8%–35%` terracing, and prevents pixel-scale subtractive dithering.
2. **Unfiltered pixel-resolution `s_i` sideband:** Because empirical standard-error products (`tropomi_co_precision`, `jwst_ifu` `ERR`) are themselves noisy estimates, coding raw per-pixel half-octave indices spends `0.40–0.89 bits/element` encoding threshold jitter in $\sigma_i$.

### 2.2 $C^0$-Continuous Multilinear Q4 Log-Step Knot Map (`LP2-SmoothKnot-SubDith`)

Define exact FPU-free Q4 (`1/16`-octave, `~4.4%` resolution) dyadic steps for $s \in \{0, \dots, 255\}$:

```math
\Delta(s) = \bigl(16 + (s \bmod 16)\bigr)\cdot 2^{\lfloor s / 16 \rfloor} \cdot \frac{\Delta_0}{16},
```

and let $s_{\text{ceil}}(i) = \max\{s : \Delta(s) + \mathrm{ulp}(|x_i|) \le 2 e_i\}$. Place coarse vertices $K$ every $M = 8$ samples along axes of length $> 8$ (storing 1 `u8` per $8^2 = 64$ pixels in 2D or $8^3 = 512$ voxels in 3D, compressed losslessly via `LPCodec1` `U8`), and set each vertex to the minimum over its support:

```math
L_K = \min_{\substack{i \text{ valid} \\ \phi_K(i) > 0}} s_{\text{ceil}}(i), \qquad \hat{L}(i) = \left\lfloor \sum_{K} \phi_K(i)\, L_K \right\rfloor.
```

- **Convexity Soundness Theorem (Verus-ready, zero auxiliary data at decode):** Because multilinear tent weights satisfy $\phi_K(i) \ge 0$ and $\sum_K \phi_K(i) = 1$ (exact power-of-two denominator $8^d$, pure integer shifts), $L_K \le s_{\text{ceil}}(i)$ for all $\phi_K(i) > 0$ implies $\hat{L}(i) \le \sum_K \phi_K(i) s_{\text{ceil}}(i) = s_{\text{ceil}}(i)$, guaranteeing $|\hat{x}_i - x_i| \le \Delta(\hat{L}(i))/2 \le e_i$ deterministically at **every** pixel $i$.
- **Simultaneous Variance-Seam Elimination & Variance-Stabilized Prediction:** Because $\hat{L}(i)$ is **$C^0$ piecewise-multilinear** across shared grid vertices (cutting quantization RMS boundary steps from `2.013×` down to `1.034×`), per-element `Threefry-4x32-12` subtractive dither $U_i = u_i \Delta(\hat{L}(i))$ yields mutually independent zero-mean errors whose variance tracks $\sigma_i^2$ smoothly without rectangular tile boundaries. Predicting $\hat{x}_i^{\text{pred}}$ causally in physical units and projecting $\hat{q}_i = \mathrm{round}((\hat{x}_i^{\text{pred}} + U_i)/\Delta_i)$ produces **homoscedastic** $\mathcal{O}(1)$ integer innovations $w_i = q_i - \hat{q}_i$ coded directly by `Subexp(k) / Rice(k)+Esc16`.

### 2.3 Validation Across 5 Real Observatory Datasets (`step_over_sigma = 1.0`, $|e_i| \le 0.5\sigma_i$)

| Observatory Dataset + Auxiliary $\sigma_i$ | $\sigma_{\max}/\sigma_{\min}$ ($p_{99}/\min$) | `Flat-Min` SubDith | `LP1-Subchunk` SubDith | `LP2-ZeroSideband` Tube | **`LP2` Smooth-Knot SubDith** (`vs Flat` / `vs LP1-SC`) | Knot Sideband |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tropomi_co_2d`** (`372×215`) | `18.4×` (`12.5×`) | `9.30x` | `10.45x` (`-11.0%`) | `9.52x` (`AC1=-0.18`) | **`10.68x`** (**`-13.0%` / `-2.2%`**) | `0.068 b/el` |
| **`tropomi_co_qa_2d`** (`372×215`) | `16.0×` (`11.8×`) | `11.06x` | `12.31x` (`-10.2%`) | `11.23x` (`AC1=-0.15`) | **`12.39x`** (**`-10.7%` / `-0.6%`**) | `0.069 b/el` |
| **`cloudnet_radar_z_2d`** (`2880×370`) | `545.1×` (`193.1×`) | `15.74x` | `18.14x` (`-13.2%`) | `15.13x` (`AC1=+0.55`) | **`18.82x`** (**`-16.4%` / `-3.6%`**) | `0.027 b/el` |
| **`jwst_smacs0723_nircam_3d`** (`3×512×512`) | `1,396×` (`4.0×`) | `9.71x` | `10.29x` (`-5.6%`) | `8.83x` (`AC1=+0.27`) | **`10.85x`** (**`-10.5%` / `-5.2%`**) | `0.020 b/el` |
| **`jwst_stephans_quintet_ifu_3d`** (`1050×43×47`) | `12.7×` (`4.6×`) | `18.20x` | `18.81x` (`-3.2%`) | `15.78x` (`AC1=+0.20`) | **`19.24x`** (**`-5.4%` / `-2.3%`**) | `0.006 b/el` |

Across **all 5/5 real observatory datasets**, `LP2-SmoothKnot-SubDith` (requiring **zero** auxiliary $\sigma_i$ at decode time and only `0.006–0.069 bits/element` for the embedded knot map) beats **both** `Flat-Min` (`-5.4%` to `-16.4%` bytes) **and** `LPCodec1` per-subchunk `min` (`-0.6%` to `-5.2%` bytes, largest on `jwst_smacs0723_nircam_3d` where bright stars and faint sky coexist inside $128\times 128$ tiles), while maintaining `|AC1| <= 0.0075`, `0.00%–0.01%` terracing, and $C^0$-continuous quantization variance.
