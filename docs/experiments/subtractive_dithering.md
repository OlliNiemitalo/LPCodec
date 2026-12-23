# Subtractive Dithering in Bounded-Error (`Tolerance`) Mode: Theory, Empirical Study & `LPCodec1` Blueprint

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/experiments/subtractive_dithering.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/experiments/subtractive_dithering.md)

Archived theoretical and empirical investigation of pseudorandom subtractive dithering for `LPCodecD` bounded-error (`Tolerance::Absolute` and `Tolerance::Relative`) compression across synthetic analytical benchmarks and all **36 scalar development datasets (`200.6 MB` uncompressed, 6 domains, 1D–5D, `int8`–`float64`)** pinned in [scripts/sample_checksums.json](../../scripts/sample_checksums.json).

Reproduce all tables and element-level bound checks with:
```sh
cargo run --release -p lpcodec-bench -- --mode dither
cargo run --release -p lpcodec-bench -- --mode dither-rng
```

---

## 1. Problem Statement & Signal-Processing Diagnosis

`LPCodecD` implements lossy compression (`Tolerance::Absolute` and `Tolerance::Relative`) as **pointwise scalar pre-quantization** followed by its **100% lossless** multi-dimensional AR(2) + `Subexp`/`Rice16` cascade ([crates/lpcodec/src/quant.rs](../../crates/lpcodec/src/quant.rs), [crates/lpcodec/src/float_map.rs](../../crates/lpcodec/src/float_map.rs)). Because quantization is outside the prediction loop, `LPCodecD` never suffers from IIR DPCM limit cycles or slope overload.

**However, applying a deterministic staircase $Q_\Delta(\cdot)$ to a spatially, temporally, or spectrally correlated field $x_t$ still introduces severe analytical artifacts** whenever local sample-to-sample innovations fall near or below the quantization step $\Delta$:

1. **Autocorrelated quantization error ($`\mathrm{Cov}(e_t, e_{t+\tau}) \neq 0`$):**
   Expanding the deterministic uniform rounding error $e_t = Q_\Delta(x_t) - x_t$ in its Fourier sawtooth series (Widrow 1961; Gray 1990), lag-$`\tau`$ error covariance is governed by the joint characteristic function $\Phi_{x_t, x_{t+\tau}}(2\pi m_1/\Delta, -2\pi m_2/\Delta)$.
   - When the input already contains **additive i.i.d. white** thermal noise of standard deviation $\sigma_n$ with $\Delta \le 1.0\sigma_n$, the physical noise self-dithers the quantizer ($\exp(-2\pi^2 \sigma_n^2 / \Delta^2) \approx 5\times 10^{-35}$ at $\Delta = 0.5\sigma_n$ and $2.7\times 10^{-9}$ at $\Delta = 1.0\sigma_n$).
   - **Where self-dithering fails in scientific data:** PDE solver / reanalysis / assimilated grids (`cmip6_ocean_thetao_4d`, `noaa_ssh_sla_3d`, `wb2_ifs_ens_5d`, `tropomi_co_ak_3d`, `tropomi_co_qa_2d`), PSF-smoothed or apodized instruments, pre-gate floors (`jason3_waveforms_2d`), bit-groomed inputs, and coarser tolerances ($\Delta \ge 1.5\sigma_n$). In CMIP6 abyssal ocean (`z = 26..39`), even conservative `0.5σ` (`0.001 °C`) produces temporal error autocorrelation **`AC1(t) = +0.090`**, rising to **`+0.153` at `1.0σ`** and **`+0.454` at `0.01 K`**.
2. **Zero-gradient terracing (`∇x_hat == 0`):**
   Gentle physical slopes collapse into flat constant plateaus separated by $\pm\Delta$ jumps (`22.3%` of deep-ocean horizontal gradients zeroed at `0.5σ`, `38.1%` at `1.0σ`, `77.2%` at `0.01 K`; `30.0%` of JWST NIRCam sky gradients zeroed at `1.0σ`), corrupting geostrophic currents ($\propto \nabla\eta$), buoyancy frequency ($N^2 \propto \partial\theta/\partial z$), and front detection.
3. **Non-vanishing regional / temporal / stacking bias & Dirac comb histograms:**
   Over a smooth basin or multi-exposure stack of $M$ samples sitting off-grid at $(k + f)\Delta$, deterministic rounding locks onto $k\Delta$, leaving an $O(\Delta)$ bias that does **not** average down as $1/\sqrt{M}$ (the exact "quantization bias" discovered for astronomical FITS images by Pence, White & Seaman 2009, 2010), while collapsing continuous PDFs into discrete comb spikes.

---

## 2. Subtractive vs. Non-Subtractive Dithering & Noise Shaping

### 2.1 Why Non-Subtractive Dither + Noise Shaping (Audio Paradigm) Hurts Here

In one-way mastering channels such as 16-bit audio (cf. Lipshitz, Wannamaker & Vanderkooy 1991; Wannamaker et al. 2000; [Niemitalo, DSP.SE #47196](https://dsp.stackexchange.com/a/47196/15347)), the receiver does not subtract the dither:
- **Noise-floor & $L_\infty$ bound penalty:** Non-subtractive RPDF decouples only the 1st error moment while doubling MSE ($2\times \frac{\Delta^2}{12}$, $+3.0\text{ dB}$) and doubling worst-case error ($\Delta$). Non-subtractive TPDF decouples the 1st and 2nd moments (higher moments remain signal-dependent) while **tripling MSE** ($3\times \frac{\Delta^2}{12} = \frac{\Delta^2}{4}$, **$+4.77\text{ dB}$**) and **tripling worst-case error** ($1.5\Delta$). Respecting a strict pointwise `Tolerance::Absolute { max_error }` bound with TPDF therefore requires shrinking $\Delta \to \Delta/3$, costing $+\log_2 3 \approx \mathbf{+1.585\text{ bits/sample}}$ (`+43%–47%` file size in Table 1).
- **Noise shaping ($`H(z) = 1 - H_{\text{Filter}}(z)`$) creates autocorrelation:** By Bode's sensitivity integral ($`\frac{1}{2\pi}\int_{-\pi}^\pi \ln|H(e^{j\omega})|\,d\omega = 0`$ for monic causal $H$), suppressing quantization noise in one frequency band pushes amplified, **autocorrelated** noise into another band (typically high wavenumbers), which is psychoacoustically inaudible above 18 kHz in audio but directly corrupts scientific finite-difference gradients $\nabla\hat{x}$ and high-wavenumber power spectra.

### 2.2 Subtractive RPDF Dither = Randomly Shifted Quantization Lattice

In data compression, **both encoder and decoder can share a deterministic pseudorandom generator** seeded from the chunk header (Roberts 1962; Schuchman 1964). Drawing i.i.d. rectangular dither $U_i \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$:

```math
q_i = \mathrm{round}\!\left(\frac{x_i + U_i}{\Delta}\right), \qquad \hat{x}_i = q_i \Delta - U_i
```

is algebraically identical to quantizing $x_i$ onto the randomly shifted lattice $\Delta\mathbb{Z} - U_i$. By **Schuchman's theorem (1964)**, for **any** fixed deterministic input array $\mathbf{x} = (x_1, \dots, x_N)$:

1. **Exact full-distribution independence with single RPDF (not TPDF):** Conditional on $\mathbf{x}$, the error vector $\boldsymbol{\varepsilon} = \hat{\mathbf{x}} - \mathbf{x}$ is **mutually independent i.i.d. $\mathrm{Uniform}[-\Delta/2, +\Delta/2)$** — **all** moments and all lag-$`\tau`$ joint distributions are independent of $\mathbf{x}$.
2. **Zero MSE inflation (`0.00 dB`):** $\mathbb{E}[\varepsilon_i \mid \mathbf{x}] = 0$ and $\mathrm{Var}(\varepsilon_i \mid \mathbf{x}) = \frac{\Delta^2}{12}$.
3. **Zero $L_\infty$ bound loosening (PRNG-agnostic soundness):** Because $+U_i$ is subtracted back out, $`|\hat{x}_i - x_i| = |\Delta\mathrm{round}((x_i + U_i)/\Delta) - (x_i + U_i)| \le \frac{\Delta}{2} = \text{max\_error}`$ holds **deterministically for every $x_i$ and every $U_i$**, independent of PRNG quality.
4. **Unbiased autocovariances, cross-covariances & $1/\sqrt{M}$ averaging:**
   - $R_{\hat{x}\hat{x}}(\tau) = R_{xx}(\tau)$ for **every non-zero lag $\tau \neq \mathbf{0}$** (without even needing to know $\Delta$).
   - Regional / temporal / aperture means over $M$ samples have zero bias and RMSE $\frac{\Delta}{\sqrt{12 M}}$.
   - Cross-covariances $R_{\hat{x}\hat{y}}(\mathbf{0})$ (e.g., eddy fluxes $\overline{u'v'}, \overline{v'\theta'}$) are unbiased even at lag $\mathbf{0}$ **iff** independent chunks/variables use distinct `dither_seed`s (reusing a hardcoded constant seed across `u` and `v` injects up to $+\Delta^2/12$ spurious lag-0 covariance; verified in `--mode dither`).

---

## 3. Information-Theoretic Rate Cost & Dither-Aware Prediction (ECDQ)

By **Zamir & Feder (1992, 1996)** (*Entropy-Constrained Dithered Quantization*), the minimum lossless bitrate of $\mathbf{q}$ given shared dither $\mathbf{U}$ is the additive uniform-noise channel mutual information:

```math
\frac{1}{N} H(\mathbf{q} \mid \mathbf{U}) = \frac{1}{N} I(\mathbf{X}; \mathbf{X} + \mathbf{Z}), \qquad Z_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}[-\Delta/2, +\Delta/2).
```

Comparing **dither-blind coding** ($H(\mathbf{q})$ via unmodified `LPCodecD`) vs. **dither-aware coding** (approximating $`H(\mathbf{q} \mid \mathbf{U})`$):

- **Noise-calibrated regime ($\Delta \le 1.0\sigma_{\text{innov}}$, i.e., `0.5σ` and `1.0σ`):** Signal+noise innovation variance $\sigma_r^2 \ge \Delta^2$ already dominates the extra $\Delta^2/12$ dither term inside $q_i$, costing $\Delta R \approx \frac{1}{2}\log_2(1 + \frac{c_{\text{LP}}/12}{\sigma_r^2 + c_{\text{LP}}/12}) \approx \mathbf{0.01\text{–}0.08\text{ bits/sample}}$ (`+0.5%` to `+1.5%` corpus size) with **zero changes to `LPCodecD`'s inner cascade**.
- **Ultra-smooth PDE regime ($\sigma_{\text{innov}} \ll \Delta$):** To represent an off-grid plateau $x_t \equiv (k + f)\Delta$ unbiasedly, $q_t$ must toggle between $k$ and $k + \mathrm{sign}(f)$ with duty cycle $|f|$ at the exact indices where $U_t$ crosses $(\frac{1}{2} - f)\Delta$. A dither-blind predictor sees uncompressible Bernoulli($|f|$) chatter ($\sim 1.0\text{–}1.5\text{ b/smp}$), whereas a **causal EMA smoother on the dither-cleaned state $`\tilde{x}_\tau = q_\tau - u_\tau`$** (`SubDith-Pass0EMA`, a 1-shift integer Local-Level Kalman filter predicting $`\hat{q}_t = \mathrm{round}(\hat{\mu}_t + u_t)`$) predicts the exact chatter transitions from the known $u_t$ (`1.46 -> 1.09 b/smp` on smooth PDE `S1`, and `+1.52% -> +0.23%` across the 36-dataset corpus at `1.0σ`).
- **Why correlated / block-constant dither (`TileShift`) does not substitute:** Making $U_t$ spatially smooth (or constant per sub-chunk) eliminates bitrate overhead (`0.41 b/smp` on `S1`) and removes cross-chunk bias, **but leaves within-chunk error autocorrelation (`+0.713`) and zero-gradient terracing (`93.2%`) untouched**.

---

## 4. Empirical Results (`lpcodec-bench --mode dither`)

### 4.1 Controlled Synthetic Analytic Benchmarks (`256×256` `float32`, `max_error = 0.005`, `Δ = 0.01`)

| Scenario & Method | Ratio | `b/smp` | RMSE | MaxErr | `AC1(x)` | `AC1(y)` | Zero-Grad Terracing | `32×32` Basin RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S1: Smooth PDE (`σ_n = 0`) — Undithered** | `78.84x` | `0.41` | `0.00289` | `0.00500` | **`+0.637`** | **`+0.722`** | **`93.3%`** | **`0.000274`** |
| S1 — `NonSub-TPDF (step = Δ)` *(violates bound)* | `19.59x` | `1.63` | **`0.00500`** | **`0.01464`** | `+0.005` | `-0.002` | `54.9%` | `0.000130` |
| S1 — `NonSub-TPDF (step = Δ/3)` *(bound-safe)* | `18.38x` | `1.74` | `0.00167` | `0.00495` | `+0.003` | `+0.000` | `52.3%` | `0.000047` |
| S1 — `SubDith-TileShift` *(1 shift / tile)* | `77.81x` | `0.41` | `0.00288` | `0.00500` | `+0.635` | `+0.713` | `93.2%` | `0.000268` |
| **S1 — `SubDith-Outer` (i.i.d. RPDF)** | `21.94x` | `1.46` | **`0.00289`** | **`0.00500`** | **`-0.007`** | **`+0.001`** | **`0.0%`** | **`0.000083`** |
| **S1 — `SubDith-Pass0EMA` (dither-aware)** | **`29.43x`** | **`1.09`** | **`0.00289`** | **`0.00500`** | **`-0.007`** | **`+0.001`** | **`0.0%`** | **`0.000083`** |
| **S2: White sensor noise (`σ_n = 2Δ`, `0.5σ`) — Undith** | `9.28x` | `3.45` | `0.00289` | `0.00500` | `+0.005` | `+0.002` | `13.8%` | `0.000107` |
| S2 — `NonSub-TPDF (step = Δ/3)` *(bound-safe)* | `6.47x` | `4.95` | `0.00167` | `0.00491` | `-0.000` | `-0.004` | `4.5%` | `0.000051` |
| **S2 — `SubDith-Outer` / `Pass0EMA`** | **`9.23x`** | **`3.47`** | **`0.00288`** | **`0.00500`** | **`+0.003`** | **`+0.001`** | **`0.0%`** | **`0.000098`** |
| **S3: Correlated 5×5 PSF noise (`σ_n = 1Δ`) — Undith** | `19.46x` | `1.64` | `0.00289` | `0.00500` | `+0.004` | `+0.008` | **`52.1%`** | `0.000095` |
| **S3 — `SubDith-Pass0EMA`** | **`17.44x`** | **`1.83`** | **`0.00289`** | **`0.00500`** | **`-0.002`** | **`-0.002`** | **`0.0%`** | **`0.000076`** |

### 4.2 Domain Spotlights on Real Scientific Arrays

1. **CMIP6 Abyssal Ocean (`cmip6_ocean_thetao_4d`, deep layers `z = 26..39`, 2000–5500 m):**
   - `0.5σ (0.001 °C)`: `AC1(t)` `+0.090 -> -0.002`, zero-gradient terracing `22.3% -> 0.01%` (`10.73x -> 10.42x`).
   - `1.0σ (0.002 °C)`: `AC1(t)` `+0.153 -> +0.002`, zero-gradient terracing `38.1% -> 0.01%` (`12.45x -> 11.94x`).
   - `2.5σ (0.005 °C)`: `AC1(x)` `+0.117 -> -0.003`, `AC1(t)` `+0.303 -> -0.002`, terracing `62.8% -> 0.02%`.
   - `5.0σ (0.010 °C, standard CF 0.01 K)`: `AC1(x)` `+0.302 -> +0.000`, `AC1(t)` `+0.454 -> -0.002`, terracing `77.2% -> 0.02%`, and **layer-mean ocean heat content error drops `2.6×` (`6.32e-4 -> 2.42e-4 °C`)**.
2. **JWST SMACS 0723 NIRCam Deep Field (`jwst_smacs0723_nircam_3d`, FITS `fpack` `SUBTRACTIVE_DITHER_2` regime):**
   - Eliminates `15.9%` (`0.5σ`), `30.0%` (`1.0σ`), and `50.0%` (`2.0σ`) sky-background terracing; with `Pass0EMA` at `1.0σ`–`2.0σ`, compression **improves over undithered `LPCodecD`** (`8.91x -> 9.72x` at `1.0σ`, `11.05x -> 12.18x` at `2.0σ`) because causal EMA smoothing avoids doubling 1-step sky read-noise variance!
3. **Unsigned Zero-Rail Clamp (`goes18_abi_rrqpe_3d`, `uint16`, `69%` exact `0` rain-free pixels):**
   - Naive `SUBTRACTIVE_DITHER_1` clamps `0 - d` to `0` whenever `d > 0` while keeping `-d > 0` whenever `d < 0`, creating **`+4.12 DN` spurious rainfall bias** and **`+0.061` spatial error autocorrelation** across dry regions!
   - Background-preserving `SUBTRACTIVE_DITHER_2` (`dominant_bg = 0`) keeps exact `0 -> 0` (`+0.00 DN` bias), eliminates the undithered rain-edge error correlation (`AC1 +0.078 -> -0.000`), and preserves ratio (`6.08x -> 6.03x`).

### 4.3 Corpus-Wide Summary Across All 36 Scalar Datasets (`200.6 MB` Uncompressed)

| Operating Point | Undithered (`LPCodecD`) | **`SubDith-2` (Outer)** | **`SubDith-Pass0EMA`** | Byte Overhead (`SubDith-2` / `EMA`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Tolerance::Lossless`** | `2.09x` wgt / `2.59x` geo (`95.98 MB`) | `2.09x` / `2.59x` | `2.09x` / `2.59x` | `0.00%` / `0.00%` |
| **Calibrated `0.5σ`** | `5.10x` wgt / `6.99x` geo (`39.31 MB`) | **`5.08x` / `6.90x` (`39.50 MB`)** | **`5.08x` / `6.91x`** | **`+0.49%` / `+0.46%`** |
| **Calibrated `1.0σ`** | `6.44x` wgt / `8.55x` geo (`31.13 MB`) | **`6.35x` / `8.40x` (`31.60 MB`)** | **`6.43x` / `8.47x`** | **`+1.52%` / `+0.23%`** |

Every single element across all 36 datasets is verified for exact `nodata`/`NaN`/`±Inf` preservation and strict `|x_hat - x| <= max_error` (or `<= |x| / (2^(keepbits + 1) + 1) < 2^(-keepbits - 1) |x|` for `Relative`). Strongest `1.0σ` error-autocorrelation reductions: `tropomi_co_qa_2d` (`+0.578 -> +0.003`), `jason3_waveforms_2d` (`+0.084 -> -0.001`), `cmip6_ocean_thetao_bitround_4d` (`+0.048 -> -0.001`), `goes18_abi_limb_3d` (`+0.039 -> +0.000`), `goes18_abi_rrqpe_3d` (`+0.039 -> +0.001`), and `cmip6_ocean_thetao_4d` (`+0.039` whole-cube / `+0.153` abyssal -> `+0.001`).

---

## 5. Counter-Based RNG Choice & Hierarchical Key/Counter Splitting (`--mode dither-rng`)

### 5.1 Why Unkeyed 64-Bit Bijections (`SplitMix64`) Fail at Terabyte / Multi-Tile Scale

Any single unkeyed 64-bit bijection $f(s_m + i\gamma \bmod 2^{64})$ (such as `SplitMix64` / `StaffordMix13`) defines **one single cycle of length $2^{64}$** (Salmon et al., SC 2011). Each sub-chunk key $s_m$ merely selects a starting offset along that same global sequence:

1. **Window-overlap birthday bound:** Across $M$ sub-chunks of length $L = 2^{14}$ (`16,384` elements), the expected number of sub-chunk pairs with overlapping dither windows is $\binom{M}{2}\frac{2L}{2^{64}} \approx \frac{M^2 L}{2^{64}}$. At **1 TB** of `float32` ($M = 2^{24}$ sub-chunks), window-overlap probability already reaches **`22.1%`** (`~25` colliding sub-chunk pairs in 10 TB).
2. **Additive / bit-field collision traps:** Packing `(tile_id, row_id, elem_id)` into a single 64-bit integer forces narrow bit-fields that overflow on large 64-bit arrays, while `key_B = key_A + k * gamma` produces an exact $k$-shifted copy of stream $A$.
3. **Chunk-header birthday bound at petabyte scale:** In a 1 PB Zarr store ($C \approx 2^{30}$ 1-MB chunks), a 64-bit chunk seed has a $`1 - \exp(-2^{60}/2^{65}) \approx \mathbf{3.1\%}`$ probability that two entire Zarr chunks share identical dither streams; widening the chunk header key to **128 bits (`16 bytes` per Zarr chunk, `< 0.001%` overhead)** lowers this to **$2^{-69} \approx 1.7 \times 10^{-21}$**.

### 5.2 Head-to-Head CBRNG Benchmark (`64M` 16-bit Dither Samples, Official Random123 KAT Verified)

| Generator | Throughput (`MSmp/s`) | `ns / elem` | Multiplies | Block Width | Key × Counter Space | 1 TB Window-Overlap / Notes |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `SplitMix64` (`1 call / elem`) | `718` | `1.39` | `2× u64` | `64 b` | `2^64` (1 cycle) | **`22.1%` (unsafe at TB scale)** |
| `SplitMix64` (`4× u16 / call`) | `2,180` | `0.46` | `2× u64` | `64 b` | `2^64` (1 cycle) | `6.1%` (single permutation) |
| `Philox-4x32-10` (`8× u16 / blk`) | `1,814` | `0.55` | `20× u32` | `128 b` | `2^64 × 2^128` | `0` intra-chunk; widening `mulhi` |
| `Threefry-2x64-13` (`8× u16 / blk`) | `1,719` | `0.58` | **ZERO** | `128 b` | `2^128 × 2^128` | `0` intra-chunk; 64-bit ARX |
| **`Threefry-4x32-12` (scalar)** | **`2,388`** | **`0.42`** | **ZERO** | **`128 b`** | **`2^128 × 2^128`** | **`0` intra-chunk; fastest scalar** |
| **`Threefry-4x32-12` (`x8` SIMD)** | **`2,931`** | **`0.34`** | **ZERO** | **`1024 b`** | **`2^128 × 2^128`** | **Bit-exact `==` scalar (`11.7 GB/s` F32)** |
| `Threefry-4x32-20` (scalar) | `1,380` | `0.72` | **ZERO** | `128 b` | `2^128 × 2^128` | Full 20-round Random123 margin |
| `ChaCha8` (`32× u16 / 512b blk`) | `948` | `1.05` | **ZERO** | `512 b` | `2^128 × 2^128` | CSPRNG grade; wide 64 B block |

- **Winning generator — `Threefry-4x32-12` (Salmon et al., SC 2011):**
  - **Zero multiplications** (pure 32-bit `wrapping_add`, `rotate_left`, `^`): auto-vectorizes cleanly in safe Rust (`threefry4x32_12_x8` reaches **`2.93 billion samples/s` = `0.34 ns/elem`** across AVX2 / NEON / WASM SIMD128 while producing **bit-for-bit identical** output to scalar), and avoids nonlinear `u64 * u64 -> u128` bitvector blowup in Verus/Z3.
  - **Compact 4-register `128-bit` block (`8 × u16` or `2 × u64`):** low random-access latency (`~3.3 ns/block`) without wasting 31/32 outputs on sparse foreground masks like 512-bit `ChaCha8`.
  - **Empirical cross-stream independence (`4.19M` pairs):** `|r| <= 0.0005` across adjacent elements, 1-bit `tile_id` flips (`tile ^ 1`), adjacent rows (`+128`), and 1-bit `chunk_key` flips (`key ^ 1`).
- **Branchless, division-free integer odd-step sampler (`dither_int_mulhi64`):**
  Replacing `u64 % step` rejection loops (`705 MSmp/s`, unbounded loop in Verus) with Lemire's fixed-point map `((r64 as u128 * s as u128) >> 64) as i64 - (s / 2) as i64` reaches **`1,056 MSmp/s`** with **zero `div` instructions**, **zero loops** (trivial Verus termination), exact deterministic range `[-k, +k]`, and total variation distance $\Delta_{\text{TV}} \le s / 2^{64} < 3.6 \times 10^{-15}$ for all $s \le 65,535$ (using 128-bit `r128` when $s > 2^{32}$ so $\Delta_{\text{TV}} \le 2^{-64}$).

### 5.3 Four-Level Parallel Key & Counter Hierarchy (Down to Intra-Subchunk Threads & SIMD)

1. **Zarr Chunk Key (`dither_key: [u32; 4]`, 16 bytes in chunk header, 0 bytes per sub-chunk):**
   - Because Zarr v3 `ArrayToBytesCodec::encode(bytes, shape, ...)` is stateless and receives **no chunk grid coordinates**, **never** derive `dither_key` from `hash(bytes)` alone: two constant/calm chunks (e.g. `u10` and `v10`, or consecutive abyssal-ocean timesteps with identical bytes) collide with **`+1.0000` error correlation** (`Demo C`).
   - Default `DitherSeed::Auto` combines a per-process 128-bit OS CSPRNG base key (`RandomState`, zero external crates) with a lock-free `AtomicU64::fetch_add(1, Relaxed)` nonce + fast input digest — guaranteeing distinct keys even when 128 threads encode identical chunks concurrently, while `spec_decode_array` remains **100% pure and deterministic** from the header's `dither_key`.
   - Optional `DitherSeed::Deterministic(u128)` mixes caller-supplied dataset/variable salt + chunk digest (or explicit chunk coordinates in direct API calls) for bit-reproducible pipelines.
2. **Sub-Chunk Address (`c2 = tile_id as u32, c3 = (tile_id >> 32) as u32`):**
   - Uses `LPCodecD`'s canonical 0-based `tile_id` (`si` in `decode_array` and `plan.tile_ids[ti]` in `gather_partial_decode`), preserving 100% sub-chunk independence (`par::run`) and bit-identical Zarr partial reads (`lemma_partial_decode_matches_full_decode`).
3. **Intra-Subchunk Address (`c0 = blk_id as u32, c1 = (blk_id >> 32) as u32`, `blk_id = i_local >> 3`, lane `i_local & 7`) in *Unpermuted* Local Order `i_local in 0..N`:**
   - Indexing dither in **unpermuted** sub-chunk raster order `i_local` (before `permute_u64` on encode; after `unpermute_u64` on decode) gives three major wins over permuted `eff_shape` indexing:
     1. **Zero post-selection bias under `Effort::Best` (`Exhaustive` $n!$ search):** `q_orig` is quantized once before testing candidate axis permutations, so the encoder cannot cherry-pick a permutation whose dither assignment happens to cancel signal remainders.
     2. **Effort/order invariance & `SC_MODE_RAW` consistency:** `Fast`, `Default`, and `Best` produce **bit-for-bit identical** decoded arrays $\hat{x}$ for the same `(dither_key, sc_shape)`.
     3. **Unit-stride intra-subchunk multithreading & SIMD:** Any large sub-chunk (`N` elements) partitions at arbitrary multiples of 8 (or 64 for `x8` SIMD) across worker threads or fibers with $O(1)$ counter seek and zero carried RNG state (verified bit-exact in `threefry_and_chacha8_parallel_partition_and_partial_tile_equivalence`).

---

## 6. Chunk & Sub-Chunk Boundary Effects Audit (`--mode dither-rng`)

### 6.1 Why Outer Pre-Quantization Has Zero *Predictor* Boundary Seams

In `LPCodecD` + outer subtractive dither, every ND cascade operation (`ZeroReset` at sub-chunk faces, per-subchunk Q4 `(c1, c2)` OLS weights, axis `perm`, and `Subexp`/`Rice16` coding — as well as integer `Pass0EMA`) is **100% bit-exact lossless on the integer lattice array $q$**. Therefore, predictor resets at sub-chunk and Zarr-chunk boundaries affect **only local bitrate** (`< 0.5%` anchor warmup), and inject **zero error discontinuities** into $\hat{x}_g = \text{dequant}(q_g, U_g)$.

### 6.2 Four Subtle *Quantizer* Boundary Seams Identified & Eliminated

Auditing all 36 real datasets (`--mode dither-rng`) exposed four quantizer-level boundary seams — two already present in undithered `LPCodecD`, and two specific to naive dithering:

1. **Per-subchunk `ulp(max_abs_x)` scale drift & bright-star sky halos (`Scl = 2..9` on `14/14` real float `Absolute` datasets!):**
   - `LPCodecD`'s `quantize_float_absolute` currently computes `target_scale = 2 * max_error - ulp(tile_max_abs_x)` per sub-chunk. Every single float `Absolute` dataset in the corpus spans multiple `max_abs_x` octaves across sub-chunks (`jwst_smacs0723_nircam_3d` has **`9` distinct scales**, `chime_frb` `6`, `cris_fs_swir` `6`, `sdo_hmi_bvec` `6`, `cmip6_ocean_thetao` `5`).
   - In `Demo A0` (`0.05 MJy/sr` faint sky with a single `1200.0` bright star inside the right sub-chunk at `max_error = 1e-4`), per-tile `ulp(1200) = 1.22e-4` shrinks $\Delta$ across all 16,383 faint sky pixels of that tile, creating a **`2.55×` rectangular sky-RMSE halo** (`5.74e-5` vs `2.25e-5`) and a **`3.44×` boundary gradient spike (`Seam BGER = 3.439`)**!
   - **Fix:** Choose `scale_bits` as a **pure data-independent function of `(dtype, max_error)`** (e.g. `2 * max_error * (1 - 2^-8)`), making $\Delta$ **100% identical across all sub-chunks AND all Zarr chunks** (`1.00×` sky RMSE, `Seam BGER = 1.006`), and let `DecimalScale`'s existing verified `ulp_errs` side-stream emit `±1` ULP corrections on rare extreme-magnitude star pixels where `ulp(x) > 2 * max_error - scale`.
2. **Per-subchunk lossless fallback (`b_bytes <= ll_bytes`) & on-grid `SC_MODE_CONSTANT` variance cliffs (`Demo A`):**
   - When an adjacent sub-chunk falls back to lossless (`RMSE = 0`) or emits undithered `SC_MODE_CONSTANT` on an on-grid plateau ($x \equiv k\Delta \implies q_i \equiv k$ for all $U_i \in (-\Delta/2, +\Delta/2)$!), local error variance jumps discontinuously from `0` to $\Delta^2 / 12$ across the tile edge (`TileCVU = 0.059`, `BGER_Un = 1.126`, `SeamACU = +0.170` on `tropomi_co_qa_2d`; `TileCVU = 0.050`, `BGER_Un = 1.049` on `jason3_waveforms_2d`).
   - **Fix:** When `has_dither = 1`, constant-$`q`$ sub-chunks still subtract $U_i$ on decode (`SC_MODE_LP` with 2-bit `all_zero` layers costs only ~12 bytes/tile!), reducing `TileCV` **`8.4×–16×`** (`0.059 -> 0.006` on `tropomi_co_qa_2d`, `0.050 -> 0.003` on `jason3_waveforms_2d`, `0.049 -> 0.010` on `cmip6_ocean_thetao_4d`, `0.025 -> 0.005` on `sdo_hmi_bvec_4d`) and holding `BGER = 0.999–1.002` across 3D/4D seams.
3. **51%-vs-49% `dominant_bg` sub-chunk majority-vote seam (`Demo B`):**
   - Skipping dither only when a sub-chunk crosses `find_dominant_background`'s `>50%` threshold leaves `0` pixels exact in a `51%`-zero tile (`+0.00 DN`) while dithering and clamping `0` in an adjacent `49%`-zero `U16` tile (**`+4.19 DN` rectangular tile step** at `step = 33`).
   - **Fix:** Gate `SUBTRACTIVE_DITHER_2` by a **chunk-wide value predicate** (`x == 0`, matching `fpack`), never by per-subchunk majority frequency (`+0.00 DN` on both tiles, `SeamAC` `+0.058 -> -0.001` on `goes18_abi_rrqpe_3d`).
4. **Cross-Zarr-chunk boundaries (`ZarrAC_D`):**
   - With data-independent `(dtype, max_error)` `scale_bits`, chunk-invariant zero preservation, and distinct 128-bit `dither_key`s per Zarr chunk, cross-chunk boundary error correlation is indistinguishable from zero across all 3D–5D datasets (`|ZarrAC_D| <= 0.007` on `jwst`, `cmip6`, `cris`, `goes18`, `hls`, `openneuro`, `sdo_hmi`, `sentinel1/2`, `tessera`, `wb2`).

---

## 7. Consolidated FPU-Free, Verus-Verifiable Blueprint for `LPCodec1`

1. **Chunk Header (`16 bytes` when `has_dither = 1`, `0 bytes` per sub-chunk):**
   - 1-bit `has_dither` flag + 128-bit `dither_key: [u32; 4]`; CBRNG is `threefry4x32_12(dither_key, [blk_lo, blk_hi, tile_lo, tile_hi])` indexed by `blk = i_local >> 3`, `lane = i_local & 7` in **unpermuted** sub-chunk order `i_local in 0..N`.
2. **Chunk- & Sub-Chunk-Invariant Value Reconstruction (zero FPU, PRNG-agnostic Verus soundness):**
   - **Exact-zero / unsigned-rail protection (`SUBTRACTIVE_DITHER_2`):** Value-predicate invariant (`raw == 0` when `preserve_zero = 1` in chunk header; plus skipping dither within `k = floor(s/2)` of unsigned `[0, U_max]` rails). Always subtract dither even on constant-$`q`$ sub-chunks.
   - **Integer `Tolerance::Absolute` (`int_step = s = 2k + 1`):** `d_i = dither_int_mulhi64(r64, s) in [-k, +k]`; `|q_i * s - (x_i + d_i)| <= s / 2 <= max_error` holds deterministically for every `r64: u64` (`eff_width` uses `H + 2*(s/2)` when `has_dither = 1`).
   - **Float `Tolerance::Absolute` (`DecimalScale`):** Choose data-independent `scale_bits` from `(dtype, max_error)`, extract $B \le 12$ bits `d_i` (`u_i = 2*d_i + 1 - 2^B`), reconstruct via single-round `soft_ieee_mul_i64((q_i << (B + 1)) - u_i, scale_sub_bits, dtype)` + existing `ulp_errs` on extreme outliers.
   - **Float `Tolerance::Relative { keepbits: p }` (opt-in):** Linear-significand dither `(s_0 + d_i) >> (M - p)` (`tz` strips zeroed wire bits; 1-octave normalization on decode).

> **Status — Implemented & Verified in `LPCodec1` (`crates/lpcodec/src/dither.rs`, [docs/lpcodec1_spec.md](../lpcodec1_spec.md) §8):** Promoted and formally verified in Verus using the self-contained 36-byte `SC_TAG_DITHERED` (`0xA6`) outer sub-chunk envelope (`sc_key = derive_subchunk_key(chunk_key, tile_id)`, counter `[blk_lo, blk_hi, 0, 0]` over unpermuted `blk = i_local >> 1` yielding two 64-bit words $r_i$ per block, and `pt_mode` passthrough words), adding **zero** header bits to undithered chunks or sub-chunks while preserving every boundary and accuracy property above.
