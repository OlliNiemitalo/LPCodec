# `LPCodec2` Architectural & Research Guidance

This document synthesizes the design principles, mathematical derivations, candidate mechanisms, research methodology, and ruled-out negative results toward **`LPCodec2`**. While `main` continues to ship the frozen, Verus-verified **`LPCodec1`** format ([lpcodec1_spec.md](./lpcodec1_spec.md), magic `b"LPCodec1"`), **`LPCodec2` begins with a disciplined empirical research phase** before any v2 wire format is frozen—using this document both as an architectural map and as practical guidance on **what and how to research** on a dedicated development branch.

---

## 1. Development Conventions, Branch Plan & Terminology

- **Repository branch, crate & CI lifecycle (`main` vs. dedicated `lpcodec2` branch):**
  - **`main` branch (frozen `LPCodec1` production line):** Continues to ship frozen `b"LPCodec1"` (`v0.5.x`), gated by full deductive Verus verification (`3,243 verified, 0 errors` in `.github/workflows/ci.yml`), live GitHub Pages API docs (`.github/workflows/docs.yml`, triggered on `main`), `v0.x` releases (`.github/workflows/release.yml`), and the `LPCodec1` paper (`aixiv.261209.000004`). Zero breaking wire changes happen on `main`.
  - **`lpcodec2` branch — Phase 1 (non-frozen `b"LPCodecD"` research, blank-page docs & fast CI):**
    1. *Crate separation & `LPCodec1` benchmark anchor:* Develop the non-frozen `b"LPCodecD"` prototype in Rust while keeping frozen `LPCodec1` available as a pinned baseline in `lpcodec-bench` (either keeping `crates/lpcodec` on `LPCodec1` during Track A–E exploration while prototyping `b"LPCodecD"` in a dedicated workspace crate / `lpcodec-lab`, or pulling published `lpcodec = "0.5"` as a dev/bench dependency once `crates/lpcodec` transitions to v2) so every experiment measures exact byte and `MB/s` deltas against `LPCodec1`.
    2. *CI & release guardrails while fluid:* During Phase 1, run fast stable-Rust round-trip, untrusted-input fuzz, and error-bound property tests in branch CI **without** blocking wire iteration on Verus proofs. Do **not** push `v*` git tags from the `lpcodec2` branch (`release.yml` publishes `v*` tags to crates.io, PyPI, and npm; `docs.yml` already deploys Pages strictly from `main`).
    3. *Interactive blank-page `README.md` & `paper/` co-authoring:* Reset `README.md` and `paper/` (`paper/main.tex`, `paper/CHANGELOG.md`) on the `lpcodec2` branch and **draft them interactively section-by-section with the human author** rather than patching v1 text or dumping autonomous agent-written prose walls. The `LPCodec2` manuscript is a **new standalone paper** — never submit or overwrite against `LPCodec1`'s `aixiv.261209.000004` identifier.
  - **`lpcodec2` branch — Phase 2 (`b"LPCodec2"` freeze, Verus verification & `lpcodec_heldout_v2`):**
    Once Tracks A–E converge on the minimal winning design, freeze `docs/lpcodec2_spec.md`, switch magic `b"LPCodecD"` $\to$ `b"LPCodec2"`, complete zero-loophole deductive Verus proofs in `crates/lpcodec` alongside ecosystem adapters (`lpcodec-zarrs`, `lpcodec-py`, `lpcodec-wasm`, `lpcodec-cli`, `lpcodec-capi`, `lpcodec-micro`, deciding explicitly whether adapters retain a `b"LPCodec1"` decode dispatch path), restore the full Verus + golden-fixture CI gate, and run the single one-shot evaluation on `lpcodec_heldout_v2` before merging to `main` (`v2.0.0`).
- **Development magic identifier (`b"LPCodecD"`):**
  All non-frozen development bitstreams use the 8-byte aligned ASCII magic **`b"LPCodecD"`** (`D` = Development; already guaranteed rejected by `LPCodec1` decoders). No numbered prototype magics are needed while the wire format is fluid. The final magic **`b"LPCodec2"`** stays strictly reserved until the research phase concludes and the chosen format freezes and passes full deductive Verus verification. When registering a development codec alongside v1 in Zarr v3 or Python, use `"lpcodec-dev"` so `"lpcodec"` continues to refer unambiguously to frozen `LPCodec1`.
- **Held-out anti-overfitting boundary:**
  Because `LPCodec1`'s 16-array held-out benchmark ([heldout_evaluation.md](./experiments/heldout_evaluation.md)) has now been inspected in detail, treat `lpcodec_heldout_v1` strictly as historical diagnostic context. Conduct all `LPCodec2` research and tuning exclusively on the 40-array development corpus ([sample_datasets.md](./sample_datasets.md)), cached auxiliary uncertainty/embedding testbeds, and synthetic unit generators, and evaluate frozen `LPCodec2` once on a **new, untouched held-out benchmark (`lpcodec_heldout_v2`)**.
- **Forensic statistical integrity, source-uncorrelated distortion & clean scope boundary (non-negotiable `LPCodec` invariant):**
  - **Why standard MSE codecs correlate error with the original (Wiegand & Schwarz, *Source Coding*, 2011):** Any centroid / MSE-optimal quantizer (`VQ`, Lloyd–Max, or Wiener water-filling $\alpha < 1$) enforces $\hat{\mathbf{X}} = \mathbb{E}[\mathbf{X} \mid Q(\mathbf{X})]$, making error orthogonal to the *reconstruction* ($\mathbb{E}[\hat{\mathbf{X}}(\hat{\mathbf{X}} - \mathbf{X})^\top] = \mathbf{0}$) and therefore **systematically negatively correlated with the *original* signal**: $\mathbb{E}[\mathbf{X}(\hat{\mathbf{X}} - \mathbf{X})^\top] = -\mathbf{K}_E \ne \mathbf{0}$.
  - **Uncorrelated Distortion (`UD`, $R^\perp(D)$) vs. Full Conditional Independence (Crypto-Lemma):**
    - Derpich, Østergaard & Goodwin (*"The Quadratic Gaussian Rate-Distortion Function for Source Uncorrelated Distortions"*, [arXiv:0801.1703](https://arxiv.org/abs/0801.1703), DCC 2008) prove that combining subtractively dithered quantization with Perfect Reconstruction (`PR`) linear processing ($q_i = \hat{q}_i + r_i$ or orthogonal $\mathbf{T}\tilde{\mathbf{T}} = \mathbf{I}$) guarantees $\mathbb{E}[\mathbf{X}(\hat{\mathbf{X}} - \mathbf{X})^\top] = \mathbf{0}$, and establish the fundamental rate bound $R^\perp(D) > R(D)$ ($R^\perp(D) \to 0 \iff D \to \infty$, with per-mode error variance $D_k^\star = \frac{1}{2}(\sqrt{\lambda_k^2 + \alpha\lambda_k} - \lambda_k)$). Notably, `UD` *alone* still permits a spatially colored error spectrum $S_E^\star(\omega)$ (Theorem 2 Eq. 15 of `arXiv:0801.1703`).
    - Under uniform `Tolerance::Absolute` + `DitherMode::Auto`, `LPCodec` enforces an **even stronger property** via **Schuchman's theorem (1964) / Zamir's *Crypto-Lemma* (*Lattice Coding for Signals and Networks*, CUP 2014, Ch. 4)**: **pointwise conditional independence** $P(\mathbf{E} \mid \mathbf{X} = \mathbf{x}) = \prod_{i=1}^N \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ for *every* fixed deterministic forensic array $\mathbf{x}$ — guaranteeing $\mathbb{E}[g(\mathbf{X})\,E_i] = 0$ for **all linear and nonlinear functions $g(\mathbf{X})$** of the original, **exact spatial/temporal whiteness** ($\mathrm{AC}_{\mathbf{k}} = 0\;\forall\,\mathbf{k} \ne \mathbf{0}$, giving $1/\sqrt{M}$ error decay over arbitrary polygons), **zero sub-chunk/chunk boundary seams (`Seam BGER = 1.00`)**, and **strict deterministic component-wise bounds ($|\hat{x}_i - x_i| \le e_{\max}$)**.
  - **Exact discrete & mode boundaries to document transparently:** (i) *Discrete $B$-bit dither grid:* `IntAbs` is exact over integer inputs (up to $< \text{step}/2^{64}$ `mulhi` remainder); `FloatAbs` uses $2^B$ odd dyadic midpoints ($B \in 1..12$ in v1, leaving a tiny sub-lattice residual $\le \Delta / 2^{B+1}$ + `1 ULP`, tighten to $B = 12\text{–}16$ in v2); (ii) *Type rails:* native `[T_min, T_max]` clamping biases samples within $\Delta/2$ of hard rails (`0u8`, `±MAX_FINITE`), eliminated across all `[T_min, T_max]` when decoding into a wider `out_dtype` (§2.4); (iii) *`Tolerance::Relative` & heteroscedastic $\sigma_i$:* conditional **mean** stays zero ($\mathbb{E}[E_i \mid \mathbf{X}] \approx 0 \implies \mathbb{E}[g(\mathbf{X})\,E_i] = 0$, zero systematic correlation with the original), while error *variance* $\mathbb{E}[E_i^2 \mid x_i] \propto x_i^2$ (or $\sigma_i^2$) intentionally scales with magnitude; and (iv) *PRNG seed independence:* requires `Threefry-4x32-12` seeded independently of $\mathbf{x}$ (`DitherMode::Auto` CSPRNG + nonce, or variable-salted `derive_chunk_key` — never `seed = hash(x)`).
  - **Scope rule:** Never introduce prior-driven output shrinkage ($\alpha < 1$), chunk-varying basis rotations, backwards-decoded `rANS` tables, or lattice/VQ bloat to brute-force `LPCodec2` into the ultra-low-rate (`< 10–15 B/px`) correlated-error gap between white-error scalar coding and VQ — that regime belongs to VQ or a separate clean-slate block/lapped-transform codec (and, when store-wide channel rotation is desired, a composable external Zarr v3 `ArrayToArray` filter). However, **out-of-scope mechanisms that are cheap to prototype should still be benchmarked in `lpcodec-lab` / research scripts** (§7 Rule 5 & Track F) so our research empirically charts the rate–distortion and statistical boundaries across codec families.
- **Fixed-point (`Qn`) & predictor terminology (spell out on first use in docs/papers):**
  - **`Qn` notation:** An integer implicitly scaled by $2^{-n}$ ($n$ fractional binary bits): **`Q4`** divides by $2^4 = 16$ (`(c * x + 8) >> 4`), `Q6` by $64$, `Q8` by $256$, and `Q12` by $4096$ (`Q4` applied to $\log_2 \Delta$ means $\frac{1}{16}$-octave log-steps). Keep **`Q4` hardcoded** for core `AR(2)` coefficients rather than putting a variable `coef_shift` in the chunk header (sweeps across `Q3..Q8` showed `< 0.03%` upside for `Q5..Q8` while stealing SIMD overflow headroom and breaking `31 B` / `8 B` startup LUTs, whereas `Q3` regressed on 23/36 arrays).
  - **`AR(2)` vs. Exponential Moving Average (`EMA`):** Although `AR(2)` is recursive (all-pole IIR) during *decoder synthesis* ($r_t \mapsto \tilde{y}_t$), as a *predictor* ($\tilde{y}_{<t} \mapsto \hat{y}_t = c_1 \tilde{y}_{t-1} + c_2 \tilde{y}_{t-2}$) it is a **non-recursive 2-tap FIR filter** that averages at most two noisy lags. An **Exponential Moving Average (`EMA`)** state $s_t = (1 - \alpha)s_{t-1} + \alpha \tilde{y}_t$ (at dyadic $\alpha = 2^{-m}$, a multiplication-free shift-add `s + ((yt - s) >> m)`) feeds back its own prior state—equivalent to an `IMA(1,1)` / `ARMA` moving-average innovation-feedback pole ($\hat{y}_t = \tilde{y}_{t-1} - (1 - \alpha)e_{t-1}$)—averaging white predictor quantization noise over $\sim 1/\alpha$ samples.
- **Asymmetric FPU policy (integer-only wire/decoder boundary vs. free `f64` encoder heuristics):**
  Rust RFC 3514 (`float_semantics`) guarantees IEEE 754-2008 `roundTiesToEven` without silent FMA contraction or subnormal flushing on non-`NaN` primitive `f32`/`f64` operations across modern 64-bit targets, *provided* the thread's CPU floating-point control register is unaltered. However, five practical boundaries still require keeping the **decoder, wire specification (`spec_decode`), recursive predictor state, and Verus bound checks 100% integer-only**:
  1. *Host-thread `MXCSR`/`FPCR` pollution (`FTZ`/`DAZ`, rounding modes):* `rustc` never resets FPU control registers on FFI/Python entry; a 1-ULP or subnormal flush inside a recursive predictor would desynchronize encoder and decoder state.
  2. *Verus / Z3 tractability:* `vstd::float` leaves `+`, `-`, `*`, `/` uninterpreted, whereas integer/dyadic `u64`/`u128` specs (`soft_ieee_mul_i64`, `cast_raw_element`) verify in seconds.
  3. *OS-dependent `libm` transcendentals (`log2`, `exp`, `powf`) & `F16`/`BF16`:* `libm` varies by `1–3 ULPs` across platforms, and `BF16`/`F16` require integer bit manipulation regardless.
  4. *Non-deterministic `NaN` signs & payloads:* RFC 3514 leaves `NaN` output signs (and `wasm32` non-canonical `NaN` payloads) non-deterministic across runs and `const` vs. runtime.
  5. *FPU-less edge MCUs (`RV32IMAC`) & legacy 32-bit x87/ARMv7 NEON targets.*

  Conversely, **workstation/cloud encoder heuristics** (OLS, Wiener `(R + I/12)⁻¹ r`, correlation probing, and mode pricing) should **use hardware `f64` SIMD freely** behind the untrusted-oracle $\to$ verified-integer-sanitizer boundary, reserving integer-only encoder heuristics for `lpcodec-micro` (and, only if desired, an opt-in bit-reproducible encoder flag).

---

## 2. Pillar 1 — Chunk-Global Framing, Parallel Dither & Stronger Verus Theorems

Several desirable theorems cannot be proved for `LPCodec1` because its wire format makes them genuinely false ([verification.md §0.3](./verification.md)). Small framing changes make all of them true and provable while simplifying sub-chunks:

1. **Chunk-header 128-bit `chunk_key` + chunk-global `Threefry-4x32-12` coordinates:**
   - Move the 128-bit dither key out of the 36-byte per-subchunk `0xA6` envelope and store a single `chunk_key` once in the chunk header (`0` key bytes per sub-chunk, so even 1-element edge remainder tiles stay dithered).
   - Address `Threefry-4x32-12` by each element's **chunk-global flat raster index** $I_{\text{global}} = \sum_{d=0}^{n-1} g_d \cdot \text{stride}_d$ (`blk = I_global >> 1`, `lane = I_global & 1`), which depends **only on `shape`**, never on `subchunk_shape` or `dim_order`.
   - **Full parallelism preserved:** Because `Threefry` is a stateless counter-based cipher, every worker thread (and every Zarr partial sub-chunk read) jumps directly to its tile's `origin` in $O(n)$ integer operations with zero sequential dependency on earlier tiles. Along each sub-chunk's innermost axis, $I_{\text{global}} = I_{\text{row}} + j$ still increments by `+1` across every row; peeling at most 1 scalar element when $I_{\text{row}}$ is odd aligns the rest of the row to the 8-lane SIMD kernel (`16` outputs/call).
   - **New provable theorem:** Zero-additional-error `reencode` holds across **arbitrary changes in `subchunk_shape` and `dim_order`**.

2. **Decoupling `nodata` from finite passthrough outliers (`pt_words`):**
   - Keep `nodata` / `NaN` handled exclusively by the sub-chunk validity mask, reserving `pt_words` strictly for finite outlier samples (e.g., isolated lossless pixels or extreme float ULP spikes). This eliminates the coastal `NaN + 0.0f` interaction observed when recompressing unpacked `int8 + scale` embeddings with `preserve_zero_in_lossy = true` ([tessera_v2_case_study.md §8.1](./experiments/tessera_v2_case_study.md)).

3. **Chunk-level `CHUNK_MODE_RAW` bypass:**
   - A 1-bit chunk-header raw flag omits the sub-chunk byte-length directory and per-tile tags when raw bytes beat tiled compression, tightening worst-case expansion to `H_min + data.len()` independent of `num_subchunks`.

4. **Unclipped rail dither stencil & optional integer-deterministic encoder profile:**
   - Widening the internal dithered lattice by 1 code beyond finite integer/float rails avoids premature quantizer clamping so Verus can prove exact rational conditional unbiasedness ($\frac{1}{2^B}\sum_{u=0}^{2^B-1} \hat{x}(x, u) = x$) **(a) across the interior $[T_{\min} + \Delta/2,\; T_{\max} - \Delta/2]$ when decoding into native `dtype`**, and **(b) across *all* finite inputs `[T_min, T_max]` when decoding into a wider `out_dtype` via `decode_array_as`** (whereas clamping directly into native `[0, 255]` `u8` at `x = 0` cannot be unbiased with non-zero variance).
   - An optional integer-only Gram + LUT encoder profile inside `verus!` allows bit-identical encoding across x86-64, ARM64, WebAssembly, and 32-bit `RV32IMAC`.

---

## 3. Pillar 2 — Mixed Precision, Companded Shot Noise & Smooth Spatial Tolerances

Real heteroscedastic datasets fall into **three distinct physical regimes** ([heteroscedastic_seams_and_v2.md](./experiments/heteroscedastic_seams_and_v2.md)), subject to strict sub-chunk seam hygiene:
1. **Per-slice heterogeneous axes & sparse fine/lossless ROIs (`< 15%–40%` picky pixels in a coarse background)** — addressed masklessly by separable entropy shifts + fractional-escape coding (§3.1–3.2; note that per-slice `(tz[c], k[c])` has **zero** spatial tile seams, whereas changing spatial $P$ across adjacent tiles on a smooth denoised field creates `2×` variance steps unless $\sigma_i$ reflects physical sensor noise);
2. **Magnitude-dependent read + shot noise (`max(abs_err, rel_err * |x|)` on `jwst` NIRCam/IFU, lidar, photon counts, where `90%` of pixels are faint sky needing the *finest* step)** — addressed with `0` sideband bits and **exact zero sub-chunk boundary seams** (step depends purely on $|x_i|$) by `E_floor`-clamped relative / piecewise-dyadic companding (§3.3);
3. **Smoothly varying 2D/3D spatial uncertainty maps (`tropomi_co`, `cloudnet_radar_z`, cloudy revisit density)** — where coarse $2^P$ (`6 dB`) octaves leave `+0.5–0.8 b/el` and `2×` tile variance steps compared to $C^0$ `8^d` `Q4` (`1/16`-octave) multilinear **`LP2-SmoothKnot`** (`0.006–0.069 b/el` sideband, `1.03×` RMS continuity across shared chunk vertices; see Research Track A in §7).

### 3.1 Shift Equivariance & Separable Histogram Solving

In zig-zag space $z = \mathrm{zigzag}(r) \in [0, 2^W)$ (with symmetric truncation `unzigzag(z >> s)` so `signed_bit_depth` equals `unsigned_bit_depth(z)` everywhere), **both** bounded Howard–Vitter `Subexp` and escape-bounded `Rice+Esc16` satisfy the exact shift identity:

```math
\ell(z \gg s,\; k - s,\; W - s) \;=\; \ell(z,\; k,\; W) - s \qquad \forall\, z \in [0, 2^W),\; \forall\, 0 \le s \le k < W.
```

Because both codes determine their unary prefix strictly from bits above $k$ and emit bits below $k$ as raw 1-for-1 suffix bits, dropping $s$ LSBs while lowering $k$ by $s$ leaves the prefix bit-for-bit unchanged and strips exactly $s$ suffix bits. Summing over $N$ residuals gives an **exact rank-1 separable cost** with zero cross-term between residual magnitude $b_i$ and precision shift $s_i$ (for $k \ge s_{\max}$):

```math
\sum_{i=1}^{N} \ell(z_i \gg s_i,\; k - s_i,\; W - s_i) \;=\; \sum_{i=1}^{N} \ell(z_i,\; k,\; W) - \sum_{i=1}^{N} s_i.
```

Consequently, the encoder does **not** need a $P \times M$ 2D histogram: the existing `1 × M` `DualEntropyHist` plus `4` tier counters `tier_count[0..4]` (and optional `tier_depth_sum[0..4]`, `64 bytes` total covering the top 4 power-of-two precision tiers) suffices to solve for the sub-chunk's regular precision shift $P$ and regular entropy parameter `k_reg` in a single pass.

### 3.2 Non-Leaking Regular-Grid Cascade & Fractional-Escape Coding

Suppose a sub-chunk's regular precision step is $2^P \delta$ (`bottom P bits == 0`), while a minority of picky pixels require finer steps $2^{s_i}\delta$ ($0 \le s_i < P$):

1. **Regular-grid-aligned prediction (zero neighbor contagion, zero drift):**
   In every pass of the N-D cascade, round the integer prediction to an exact multiple of $2^P$ before subtracting/adding (`round_to_2P(pred)` on residual passes; `round_to_2P(level + pred_delta)` on delta passes). Because predictions depend only on decoded causal history and are multiples of $2^P$, every coordinate across an arbitrary 1D–15D cascade satisfies:
   ```math
   R_{\text{final}}[\mathbf{i}] \;\equiv\; \tilde{X}[\mathbf{i}] \pmod{2^P}.
   ```
   Fine low bits on picky pixels never leak into neighboring regular pixels, and no rounding error ever accumulates along rows or columns.

2. **One entropy code parameterized for the sub-chunk's regular precision (`k_reg`):**
   Split each residual into $q = R \gg P$ and $\text{rem} = R \mathbin{\&} (2^P - 1)$:
   - **Regular pixels (`rem == 0`):** Emit `Subexp(q, k_reg)` or `Rice(q, k_reg)` directly (`k_reg + 1` bits — short bit strings, zero mask bits).
   - **Rare picky pixels (`rem != 0`):** Reserve one unary escape prefix at depth $E$ (e.g. $E = 3$ or $4$, stealing only $2^{-(E+1)}$ Kraft weight from far-tail buckets so `< E` regular buckets pay `0` extra bits), followed by `Subexp(q, k_reg)` / `Rice(q, k_reg)` for the coarse quotient $q$ and the non-zero remainder `rem` ($\le P$ bits). Because high bits of picky pixels are still linearly predicted at `k_reg`, this stays profitable up to ~`15%–40%` picky pixels in a tile; above that threshold, the separable solver automatically steps $P$ down so the finer octave becomes the tile's regular precision.
   - **Tier tagging vs. self-tagging cosets for subtractive dither (important lattice-spacing subtlety):** Note that odd-shifted cosets $2^s(2\mathbb{Z} + 1)\delta$ have point spacing **$2^{s+1}\delta$** (not $2^s\delta$): $s = P - 1$ has the same $2^P\delta$ spacing as the regular grid (`+1` wasted bit on every picky dithered pixel), and at $\delta = 1, s = 0$, $2\mathbb{Z} + 1$ contains **only odd integers** (unable to represent exact `0`-error lossless **even** integers `2, 4, ...`). Benchmark two clean fixes in Research Track A: (i) carrying an explicit compact tier index $s_i \in \{0, \dots, P-1\}$ inside the rare escape codeword (allowing full $2^s\mathbb{Z}\delta$ lattices including lossless $\delta\mathbb{Z}$ while saving `+1` bit on picky pixels), or (ii) shifting the internal lattice by 1 bit so `s = 0` reserves an undithered (`U = 0`) exact-integer coset.
   - **Per-slice `(tz[c], k[c])` on heterogeneous axes (`sc_shape[band] > 1`):** For spectral bands, pressure levels, or Matryoshka embedding channels (`FirstAxis` / `LastAxis`), pair delta-coded per-slice shifts `tz[c]` directly with delta-coded `k[c]` inside a single multi-band sub-chunk — lifting `LPCodec1`'s `sc_shape[band] = 1` restriction on `per_axis_absolute` tolerances.

### 3.3 Coverage Across Ints, Floats & Combined Error Models

- **Integers (`i8`–`u64`) + `Absolute`:** Base unit $\delta$ (`int_step` or `1`); when $\delta = 1$, exact `0`-error lossless pixels coexist with lossy regular pixels inside the same sub-chunk without dropping the whole tile to lossless.
- **Floats (`f16`, `bf16`, `f32`, `f64`) + `Absolute`:** FPU-free `DecimalScale` (`soft_ieee_mul_i64`) maps finite floats onto the same integer lattice $\tilde{X}_i$.
- **Floats + `Relative` (`keepbits`):** In `TotalOrderTzSqueeze` and `SignSplitCenteredMag`, low bits *are* the IEEE 754 significand bits, so each step in $s_i$ corresponds directly to `keepbits ± 1` (`6.02 dB`).
- **Combined read-noise + shot-noise (`max(abs_err, rel_err * |x|)` on floats & ints):** Clamping the exponent dead-zone floor at $E_{\text{floor}} \approx \log_2(\text{abs\_err} / \varepsilon_{\text{rel}})$ (and adding integer piecewise-dyadic companding) avoids `Relative`'s 32-bit zero-crossing cliff while respecting constant-SNR shot noise at bright peaks.

---

## 4. Pillar 3 — Quantization-Aware Subtractive Dithering (`LP2-FullDithCond`) & Wiener LP

In `LPCodec1`, wrapping lossless LP around dithered integers $q_i$ from the outside doubles predictor-state noise variance and turns smooth off-grid plateaus into Bernoulli chatter at coarse tolerances ([subtractive_dithering.md §3](./experiments/subtractive_dithering.md), [tessera_v2_case_study.md §9.1](./experiments/tessera_v2_case_study.md)). Conditioning prediction on the shared `Threefry` stream eliminates **100%** of the dither rate overhead at `0.5σ–1.0σ` and saves `16%–25%` at coarse steps at **zero header bits**, governed by three exact rules:

1. **Pass-0 / anchor dither conditioning vs. single-rounding N-D product stencil:**
   - *Multi-pass cascade option:* When decoding runs passes in reverse (`m - 1` down to `0`), Passes `1 .. m - 1` decode *before* $\tilde{X}$ is reconstructed, so dither subtraction ($\tilde{y}_{t-1} = \tilde{X}_{t-1} - U_{t-1}$) and $+U_t$ re-injection execute in Pass 0 and `cur_undiff` anchor passes.
   - *Important nonlinearity pitfall & single-rounding alternative (`Research Track B`):* Because `round(· + u_i)` is nonlinear, rounding to integers after 1D Pass 0 discards fractional `Q8` state before Pass 1 runs, costing **`+2.7%` (`0.5σ`) to `+11.3%` (`e = 0.45`)** on 2D fields vs. combining spatial neighbors in `Q8` *before* rounding with $+u_i$ once. Benchmark **Single-Pass Lexicographic N-D Product Stencil** — transmitting the same $2m$ BIBO-stable `Q4` axis parameters `(c1[d], c2[d])`, evaluating $1 - \prod_{d=0}^{m-1}(1 - A_d(z_d^{-1}))$ in `Q8` in a single raster pass over $\tilde{y}_{\text{Q8}}$, and rounding with $+u_{\text{Q8}}$ **once** per element (`1` buffer pass on decode instead of `m`, and naturally compatible with `NE = (-1,+1)` and shift-add `EMA` poles) — while explicitly measuring Rust decode `MB/s` against the multi-pass 1D cascade, since a 1-pass lexicographic stencil introduces a sequential lag-1 dependency along the innermost row axis (requiring cross-slice/channel SIMD or diagonal wavefronts rather than horizontal within-row SIMD).
2. **No pre-decode circularity on mixed-precision pixels:**
   Before reading $R_i$, both encoder and decoder compute `pred_aligned_i` using the **regular** dither offset $U_i^{\text{reg}}(\text{r64}[i])$ rounded to a multiple of $2^P$:
   ```math
   \text{pred\_aligned}_i \;=\; 2^P \cdot \mathrm{round}\!\left(\frac{\hat{y}_i + U_i^{\text{reg}}/\delta}{2^P}\right).
   ```
   This cancels dither chatter on all regular pixels while remaining an exact multiple of $2^P$ on rare picky pixels; once $R_i$ (and any escape tier $s_i$) is decoded, $\tilde{X}_i$ selects the exact dither $U_i^{(s_i)}$ for output reconstruction and future causal history $\tilde{y}_i$.
3. **Exact-zero protection (`preserve_zero_in_lossy`):**
   When `preserve_zero_in_lossy = true`, exact `0` / `0.0f` is carried by the decoupled `bg = 0` background mask.
4. **Encoder-side Wiener/EMA fitting, compact decoder-derived weights & zero-artifact guarantee (`0` extra wire bits):**
   - **Why in-loop Wiener/EMA prediction has zero edge/statistical artifacts:** Inside the lossless integer loop ($q_i = \hat{q}_i + r_i$), the Wiener/EMA filter only shapes the prediction $\hat{q}_i$; adding back the exact residual $r_i$ recovers $q_i$ bit-for-bit at every pixel (including sub-chunk and `nodata` borders), so decoded outputs $\hat{x}_i = (q_i - u_i)\Delta$ stay **100% seam-free (`Seam BGER = 1.00`), strictly bounded ($|\hat{x}_i - x_i| \le \Delta/2$), unbiased, and spatially white (`AC₁ = 0`)**.
   - **Decoder-derived Wiener weights from unattenuated `Q4` `(c1, c2)` + `k`/`log_s` (`0` extra weight bytes):** Clean `(c1, c2)` is scale-invariant, so paired with the already-transmitted residual scale `k` (or `log_s`), both encoder and decoder can deterministically compute the identical attenuated Wiener/EMA weights in integer arithmetic without storing attenuated taps (whereas trying to invert raw noisy OLS $(\tilde{c}_1, \tilde{c}_2)$ back to clean `(c1, c2)` divides by $\alpha \ll 1$ at low SNR and amplifies `Q4` rounding error).
   - **Stage 1 — Continuous initializer:** Compare (A) realized-regressor cross-Gram $\mathbf{G} = \sum \tilde{\mathbf{u}}_t \tilde{\mathbf{u}}_t^\top$, $\mathbf{b} = \sum \tilde{\mathbf{u}}_t y_t$ vs. (B) clean-data OLS + analytical $+\frac{1}{12}\Delta_{\text{reg}}^2 \mathbf{I}$ Wiener ridge (including optional fixed shift-add `EMA` state registers at coarse $\Delta$, where `AR(2)`'s 2-tap FIR prediction is noise-starved; [tessera_v2_case_study.md §9.4](./experiments/tessera_v2_case_study.md)).
   - **Stage 2 — Discrete bit-count polishing over realized integer residuals (*MSE is not the full truth*):**
     Continuous $L_2$ MSE over-weights sharp edges/outliers and ignores `±0.5` integer rounding thresholds that unlock `sparse_zero` RLC or `k = 0` buckets. Scoring a local stencil of `Q4` neighbors (`(c1 ± 1, c2 ± 1)` plus `(0, 0)`) directly on **exact encoded bits** over realized `q_t - pred_aligned_t` optimizes true compressed size at zero wire cost and **zero dither bias** ($q_t, U_t$ are fixed before `(c1, c2)` is chosen).
5. **Table-free Sign-Oriented + 3-Band Boundary-Stratified `SparseZero` RLC (`0` LUTs, `0` ANS, `AC_k = 0` — PIPE-style probability partitioning):**
   - Closely related in spirit to Wiegand & Schwarz's *probability-interval-partitioning* (`PIPE`, 2011 §3.5, routing symbols into a small number of probability bands coded by simple run-length/prefix codes): from $f_i = (\hat{y}_i + u_i) - \mathrm{round}(\hat{y}_i + u_i) \in [-\frac{1}{2}, +\frac{1}{2})$, both encoder and decoder already know: (i) **which sign lies across the nearest $\pm\frac{1}{2}$ rounding threshold** — orienting $r_i$ by $\mathrm{sign}(f_i)$ (`3` bitwise instructions, `0` header bits) maps `>95%` of small flips to `+1` (`1` bit in RLC instead of `2`); and (ii) **boundary distance** $d_i = \lfloor(\frac{1}{2} - |f_i|)\cdot 256\rfloor \in [0, 128]$ — a 1-byte ceiling $\tau = \max_{r_i \ne 0} d_i$ skips all $d_i > \tau$ pixels with **`0` bits**, and up to 3 fixed dyadic bands (`[0..8]`, `[9..32]`, `[33..τ]`) separate dense boundary flips from sparse interior flips using existing `Subexp/Rice16 + SparseZero` RLC.
   - On `wi_driftless` (pure spatial `FullDithCond`, zero KLT, zero ANS, `AC_k = 0`, `Seam BGER = 1.00`), this reaches **`38.28 B/px` at `0.5σ`** (within `2.0%` of Gaussian-CDF `rANS`'s `37.50 B/px`), **`26.79 B/px` at `1.0σ`** (`-20.5%` vs. `LPCodec1`), and **`13.05 B/px` at `e = 0.45`** (`-40.7%` vs. `LPCodec1`, breaking the `16 B/px` 1-bit/symbol floor cleanly).
6. **Non-adjacent `1-Ref ChannelRef` inside `LPCodec2` + composable Zarr v3 `ArrayToArray` $Q_{\text{global}}$ outside (`0` long-lag error correlation):**
   - **Inside `LPCodec2`:** Generalize `LPCodec1`'s 1-tap `BodyPass::Channel` (`slice[c] - g[c] * slice[c - 1]`) so each slice selects **any earlier reference slice `ref_c < c`** (`slice[c] - g[c] * slice[ref_c]`, `1` index + `1` `Q4` gain). Because it acts inside the lossless integer loop, $\mathrm{Cov}(e_{c_1,\mathbf{i}}, e_{c_2,\mathbf{j}}) = 0$ holds across **all** spatial/temporal distances and channels with strict component-wise bounds.
   - **Outside `LPCodec2` (for dense unordered embeddings):** Keep `KLT` matrices out of `LPCodec2`. In Zarr v3's `[ArrayToArray -> ArrayToBytes]` chain, an external store-wide orthogonal rotation $Q_{\text{global}}$ stored once in `zarr.json` acts purely pointwise per pixel ($\mathbb{E}[\mathbf{e}_{\mathbf{i}}\mathbf{e}_{\mathbf{j}}^\top] = Q_{\text{global}}\mathbf{0}Q_{\text{global}}^\top = \mathbf{0}$ for **all** $\mathbf{i} \ne \mathbf{j}$, short- or long-lag, with `0` chunk-border seams; rotating $L_\infty$ bounds to $L_2$ balls and making same-pixel cross-channel covariance anisotropic only when $\Delta_0 \ne \Delta_{D-1}$).

---

## 5. Pillar 4 — Division-Free Predictor Startup & Short-Gap Bridging

From the 40-array multi-scale study in [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md) and [gap_propagation_passes.md](./experiments/gap_propagation_passes.md):

1. **0-bit, division-free 1-lag Levinson step-down (`StepDown-LUT31B` / `StepDown-Reg8B`):**
   - At fiber starts and post-`nodata` 1-lag recovery steps, `LPCodec1` plugs `x2 = 0` into `c1 * x1 + c2 * x2`, overshooting whenever $c_1 \ge 16, c_2 < 0$ (25% of valid Q4 pairs). Itakura–Saito spectral matching, $L^2$ log-magnitude matching, and Yule–Walker step-down all give $a_1^* = \frac{c_1}{16 - c_2} = c_1 \cdot \frac{16}{16 - c_2}$.
   - Replacing raw `c1` on 1-lag steps with a `31 B` `[u8; 31]` reciprocal table (`(c1 * R[c2 + 15] + 16) >> 5`) or single `u64` constant (`0x994d_3323_1c17_1411`) costs **0 header bits, 0 integer divisions, and 0 decode slowdown**, winning 28–31 of 36 scalar arrays across `16K`, `2K`, and `512`-element tiles (up to `-5.4%` on `512`-element tiles).
2. **1-bit per-masked-tile `AdaptiveShortGap` ($G \le 2$):**
   - On sub-chunks with `has_nodata = 1` (`0` bits on dense tiles), a 1-bit flag selects between `ZeroReset` (boundary masks) and division-free `ShortGapKalman` coasting across 1–2 sample interior speckles ($G \le 2$, snapping back to `ZeroReset` at $G \ge 3$), saving **`0.4%–7.2%`** across speckled telemetry/detector dropouts with zero regression on coastal/cloud boundaries.

---

## 6. Pillar 5 — Categorical, Tabular & Semi-Sparse Float Gap Closers

Dissecting `LPCodec1`'s remaining gaps against specialized baselines ([heldout_evaluation.md §5–6](./experiments/heldout_evaluation.md)) motivates three compact, table-free additions:

1. **Lossless `IntMult` (`x = base + q * mult` via binary GCD):**
   - Detects constant integer multipliers over valid sub-chunk samples via shift-only Stein binary GCD (`trailing_zeros`, zero divisions during scan; 1 multiply + 1 add on decode, shrinking $W_{\text{eff}}$ automatically) so uncurated tabular integers (e.g., millisecond timestamps stored as `int64` nanoseconds) do not spray rounding dust across low bits during Q4 prediction.
2. **Categorical `Palette` & Unified `Multi-Center + Residual` ($v_i = C[\text{idx}_i] + r_i$):**
   - Compare Gray-bitplane `Palette` (`idx_i` coded as Gray bitplanes via `mask.rs`) against **Causal `(W, N)` Neighbor-Rank + `mask.rs` RLC** (1 RLC mask for `idx_i == idx_W`, 1 bit if a transition matches `idx_N`, compact fallback otherwise, supporting $K \le 32$ + escape; reaches **`25.78×`** vs. Gray bitplanes' `21.91×` — `-15.0%` smaller — on 36-symbol `hls_s30_fmask_3d` by avoiding splitting class edges across 4–5 bitplanes), unified with an optional `Subexp/Rice16` residual stream $r_i$:
     - **$K = 1$ (`0` index bits):** Constant drift / DC offset $C_0$ on deltas (`d1[t] - C_0`), avoiding variance-doubling 2nd differencing `(16, 0)` on steady noisy clocks and ramps.
     - **$K \ge 2$ with `all_zero` residuals ($r_i \equiv 0$):** Exact `Palette` mode for unordered nominal categorical maps (`esa_worldcover`, `fmask`).
     - **$K \ge 2$ with active residuals:** Captures discrete multi-tick sensor cadences and multimodal deltas without ANS or Huffman state tables.
3. **Sub-50% exact-`0.0f` pre-masking on positive floats:**
   - Allow the encoder heuristic to select `has_bg = 1, bg_raw = 0.0f` even when exact zeros are `< 50%` of a float sub-chunk (e.g., `2%–50%` dry pixels in precipitation fields) whenever isolating `0.0f` unlocks a large `e_min` exponent dead-zone squeeze on the positive values.

---

## 7. Guidance for Conducting the `LPCodec2` Research Phase

Before freezing `b"LPCodec2"` or investing Verus proof effort into complex wire extensions, run a structured Phase-1 research cycle on the `lpcodec2` branch (`b"LPCodecD"`, keeping frozen `LPCodec1` as a pinned baseline in `lpcodec-bench`) following four rules:

1. **Derive information-theoretic & algebraic bounds first ($R(D)$, $R^\perp(D)$, $R_{\text{white}}(D)$, and Zamir–Feder ECDQ):**
   Compare unconstrained Shannon $R(D)$, source-uncorrelated $R^\perp(D)$ ([arXiv:0801.1703](https://arxiv.org/abs/0801.1703)), strictly white-error $R_{\text{white}}(D)$, and scalar Zamir–Feder $H(\mathbf{q} \mid \mathbf{U})$ on representative arrays before designing heuristics ($R(D) < R^\perp(D) \le R_{\text{white}}(D)$ proves *no* codec can achieve `AC_k = 0` or $\mathbb{E}[\mathbf{X}\mathbf{E}^\top] = \mathbf{0}$ below those respective bounds, and `DualEntropyHist` shift equivariance proves 2D histograms are unnecessary).
2. **Test across multiple tile scales & modalities on the dev corpus only:**
   Evaluate every candidate at **`16,384`, `2,048`, and `512`-element sub-chunks** (to catch header bloat and `LPCodec-Micro` regressions early) across the 40-array dev suite (`36` scalar + `4` complex), the 5 observatory `(data, sigma)` pairs, speckled-dropout generators, and `TESSERA v2` embeddings — never touching `lpcodec_heldout_v1` or `lpcodec_heldout_v2`.
3. **Gate promotion on hard forensic invariants + a multi-metric Pareto checklist:**
   Every lossy candidate under `DitherMode::Auto` must **pass as hard invariants** $\mathrm{AC}_{\mathbf{k}} \approx 0$ ($\mathbf{k} \ne \mathbf{0}$), `1.00×` ($1/\sqrt{M}$) polygon pooling, `Seam BGER ≈ 1.00` on uniform/smooth fields, and deterministic $|\hat{x}_i - x_i| \le e_{\max,i}$, and report: (i) weighted & geomean ratio + per-array win/loss count; (ii) 1T and MT encode/decode `MB/s` on an idle host; (iii) worst-case incompressible expansion; (iv) `RV32IMAC` code/RAM impact; and (v) estimated lines of `spec_decode` and Verus proof obligations.
4. **Log negative and superseded experiments permanently:**
   Check reproducible scripts and JSON/Markdown summaries into `docs/experiments/` and append rejected ideas to Section 8 so future contributors never re-investigate dead ends.
5. **Quantify out-of-scope & ruled-out mechanisms when implementation effort is modest (regime charting):**
   Even when a mechanism is excluded from frozen `LPCodec2` by forensic invariants (`AC₁ > 0`, block seams, $L_\infty \to L_2$ relaxation) or architectural scope (e.g., block/lapped cosine transforms, `KLT`, MMSE/`KalmanPosterior` water-filling, `D_4`/`E_8` lattice dither, or `rANS`), measure its compression ratio, error `AC₁`, `Seam BGER`, and `max |e|` across the dev corpus whenever prototyping effort in `lpcodec-lab` or benchmark scripts is reasonable. Empirical curves across excluded mechanisms establish **where each codec family (white-error predictive, transform/water-filling, lattice, VQ) genuinely belongs**.

### Open Head-to-Head Research Matrix for `LPCodec2`

| Track | Competing Candidates to Prototype & Benchmark | Key Decision Question |
| :--- | :--- | :--- |
| **A. Heteroscedastic & Mixed Precision** | (1) `Fractional-Escape` (explicit escape tier tag $s_i$ vs. shifted coset) + per-slice `(tz[c], k[c])`; (2) seam-free `E_floor`-clamped `max(abs_err, rel_err * ∣x∣)` companding; (3) $C^0$ `8^d` `Q4` multilinear `LP2-SmoothKnot`. | Does `Fractional-Escape` + seam-free `max(abs, rel*∣x∣)` cover core workflows without spatial tile variance jumps, or do smooth spatial $\sigma_i$ maps justify optional chunk-wide $C^0$ `LP2-SmoothKnot`? |
| **B. Multi-D `FullDithCond` & In-Loop Wiener/EMA** | (1) Pass-0-only `FullDithCond` + reverse integer cascade vs. **Single-Pass Lexicographic N-D Product Stencil** (1 `Q8` rounding/px, cross-slice/wavefront SIMD); (2) fixed shift-add `EMA` (`α = 1/4`) in coarse lossy mode; (3) 0-byte decoder-derived Wiener taps from unattenuated `Q4` `(c1, c2)` + `k`; (4) Stage 2 discrete bit-count `Q4` stencil polishing. | Which combination maximizes byte savings (`+2.7%–11.3%` single-rounding, coarse-step `EMA`, bit-count polishing) while preserving full Rust SIMD decode `MB/s` and `0` header bloat? |
| **C. Dither-Conditioned Residual Coding (`0 B` vs. `0.6 KiB` LUT)** | (1) Baseline `Subexp/Rice16 + SparseZero`; (2) 1-byte ceiling `DithGate-RLC`; (3) 0-table **Sign-Oriented + 3-Band Boundary-Stratified RLC**; (4) **`0.625 KiB`-LUT Forward Range-Coded `DithCond`** (3 scalar registers, forward-streaming, gated to sub-step $\hat{\sigma} < \Delta$ layers). | How much extra coarse-step compression (`-23%` to `-32%` on `wi_driftless`) does `0.625 KiB` Forward Range-Coded `DithCond` buy across the 40-array corpus vs. 0-table 3-Band RLC, and at what Rust `MB/s`, `RV32IMAC` code, and Verus spec cost? |
| **D. Non-Adjacent `ChannelRef` & External Zarr Pre-Filter** | (1) In-loop `1-Ref BodyPass::ChannelRef` (`slice[c] - g[c] * slice[ref_c]`, `ref_c < c`) + per-slice `(tz[c], k[c])`; (2) external store-wide Zarr v3 `ArrayToArray` $Q_{\text{global}}$ composition test on embeddings. | How much do multispectral/multi-variable arrays gain from `ref_c < c` vs. `c - 1` (`0` bloat inside `LPCodec2`), while keeping dense `O(D^2)` rotations modular in Zarr `ArrayToArray`? |
| **E. Categorical, Tabular & Float-Zero Closers** | (1) **Causal `(W, N)` Neighbor-Rank + RLC** vs. Gray-bitplane `Palette` + optional residual ($K = 1\dots 32$); (2) binary-GCD `IntMult`; (3) sub-50% `0.0f` float pre-masking. | Does Causal Neighbor-Rank + `K = 1` drift subsume Gray bitplanes across all categorical (`worldcover`, `fmask`) and multi-tick tabular arrays? |
| **F. Cross-Paradigm Regime Charting *(Out-of-Scope Baselines)*** | (1) Algebraic `D_4`/`E_8` lattice subtractive dither (`L_2` vs. `L_∞` packing gap); (2) `8×8` DCT / lapped MDCT + water-filling; (3) chunk/global `KLT`; (4) `KalmanPosterior` / `16×16` anchor water-filling. | Quantify across the dev corpus the exact rate–distortion crossover and `AC₁` / `Seam BGER` / `max ∣e∣` cost separating forensic white-error `LPCodec2`, block/lapped transforms, lattice quantizers, and VQ. |

---

## 8. Features Ruled Out of Frozen `LPCodec2` (and Corpus Measurement Status)

Candidates below are excluded from frozen `LPCodec2` either because full-corpus ablations already proved them suboptimal (§8.1) or because they cross `LPCodec`'s forensic/architectural boundary (§8.2 — still worth quantifying across the dev corpus under Track F where noted):

### 8.1 Empirically Dominated Across the Full Dev Corpus (Already Quantified)

| Ruled-Out Candidate | Measured Outcome & Reason for Exclusion | Reference |
| :--- | :--- | :--- |
| **Global `Q3` AR(2) (`coef_shift = 3`)** | Regresses on 23/36 scalar and 4/4 complex arrays vs. `Q4` (`40` arrays at `16K/2K/512`). | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md) |
| **Variable `coef_shift = N` (`Q5..Q8`) in header** | `Q4` beats `Q5..Q8` overall (`2.189×` vs. `2.186×`; `< 0.03%` even on orbital `jason3_altitude_1d`, `36` arrays). | [lpcodec0_pre_freeze.md](./experiments/lpcodec0_pre_freeze.md), `pareto_results.json` |
| **2-pass `WarmupMarginK` & `TileK(64)`** | Breaks contiguous inner decode loops (`-12%` decode speed for `-0.03%` bits; `-0.45%` for `TileK(64)`, `36–40` arrays). | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md), [AGENTS.md §8.6](../AGENTS.md) |
| **Unconditional 1-bit `Explicit-1Lag-A1`** | Helps at `16K` (`-0.094%`) but loses on 27/36 arrays at `sc = 512` due to per-pass flag bits (`40` arrays). | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md) |
| **Iterative Gauss–Newton `ARMA(2,1)` for lossless** | Saves `-0.48%` lossless bytes at `3×` slower encode (`MA2` adds `0.00%`, `36` arrays); test only fixed shift-add `EMA` in coarse lossy mode (Track B). | [lpcodec0_pre_freeze.md](./experiments/lpcodec0_pre_freeze.md) |
| **Walsh–Hadamard (`WHT-16` / `WHT-128`)** | `0.0%` gain on `LayerNorm` embeddings (equalizes unequal channel variances upward). | [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md) |
| **`VQ + LP` hybrid pre-conditioning** | `+2.1%` to `+5.2%` larger than pure `LPCodec` due to Voronoi cell-boundary jumps. | [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md) |
| **Zero-sideband greedy causal tube clamping** | `+12%–20%` larger than per-subchunk steps on 5/5 observatory arrays with severe `AC1 = +0.20..+0.55` worm artifacts. | [heteroscedastic_seams_and_v2.md](./experiments/heteroscedastic_seams_and_v2.md) |

### 8.2 Excluded from Core `LPCodec2` by Forensic / Scope Boundaries (Quantify in Track F for Regime Charting)

| Out-of-Scope Mechanism | Bundle `.rodata` | Why Excluded from Core `LPCodec2` & What to Measure in Research | Reference |
| :--- | :---: | :--- | :--- |
| **Backwards-decoded `rANS` / CCSDS `V2V` tables** | `0.6 KiB` (`rANS`) / `32–64 KiB` (`V2V`) | Backwards decoding breaks MCU forward streaming (whereas forward Range-Coded `DithCond` at `0.625 KiB` stays eligible in Track C). | Section 4.5, Track C |
| **Algebraic `D_4` / `E_8` lattice & `TCQ` quantizers** | `0 KiB` | Relaxes strict component-wise `∣x̂_i − x_i∣ ≤ e_max` to $L_2$/Voronoi cells; measure in Track F across dev arrays to quantify exact cubic-vs-sphere packing loss. | Track F |
| **Post-decode MMSE / `KalmanPosterior` & `LP2-Parcel-WF` water-filling** | `0 KiB` | Injects `AC₁ = +0.10..+0.58` and prior-driven bias ("forensic hallucination"); measured on `TESSERA` and extendable to 2D/3D dev arrays in Track F. | [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md), Track F |
| **In-codec `KLT` / `PCA` chunk headers** | `0 KiB` *(16–32 KiB/chunk wire)* | Per-chunk header bloat & chunk-border covariance jumps under unequal $\Delta_m$; benchmark as external Zarr `ArrayToArray` $Q_{\text{global}}$ (Track D) and regime baseline (Track F). | Section 4.6, Tracks D & F |
| **Block / lapped cosine transforms (`DCT` / `MDCT`)** | `0 KiB` | Separate codec paradigm (`AC₁ > 0` water-filling, block/overlap state); benchmark in Track F to map the `< 15 B/px` gap between white-error `LPCodec2` and VQ. | Track F |
