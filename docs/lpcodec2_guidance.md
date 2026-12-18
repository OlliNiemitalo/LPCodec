# `LPCodec2` Architectural & Research Guidance

This document synthesizes the design ideas, mathematical derivations, and negative results collected toward **`LPCodec2`**. While `main` continues to ship the frozen, Verus-verified **`LPCodec1`** format ([lpcodec1_spec.md](./lpcodec1_spec.md), magic `b"LPCodec1"`), this guide serves as the blueprint for prototyping `LPCodec2` on a dedicated development branch.

---

## 1. Development Conventions & Workflow

- **Development magic identifier (`b"LPCodecD"`):**
  All non-frozen development bitstreams use the 8-byte aligned ASCII magic **`b"LPCodecD"`** (`D` = Development; already guaranteed rejected by `LPCodec1` decoders). No numbered prototype magics are needed while the wire format is fluid. The final magic **`b"LPCodec2"`** stays strictly reserved until the format freezes and passes full deductive Verus verification. When registering a development codec alongside v1 in Zarr v3 or Python, use `"lpcodec-dev"` so `"lpcodec"` continues to refer unambiguously to frozen `LPCodec1`.
- **Co-written README & paper from a blank page:**
  On the `LPCodec2` branch, `README.md` and `paper/main.tex` should be written interactively from scratch with the human author rather than incrementally patched onto v1's text, keeping the narrative, equations, and practitioner guidance clear and readable.
- **Held-out anti-overfitting boundary:**
  Because `LPCodec1`'s 16-array held-out benchmark ([heldout_evaluation.md](./experiments/heldout_evaluation.md)) has now been inspected in detail, treat `lpcodec_heldout_v1` strictly as historical diagnostic context. Develop and tune `LPCodec2` exclusively on the 40-array development corpus ([sample_datasets.md](./sample_datasets.md)) plus synthetic unit generators, and evaluate frozen `LPCodec2` once on a **new, untouched held-out benchmark (`lpcodec_heldout_v2`)**.
- **Asymmetric FPU policy (integer-only wire/decoder boundary vs. free `f64` encoder heuristics):**
  Rust RFC 3514 (`float_semantics`) guarantees IEEE 754-2008 `roundTiesToEven` without silent FMA contraction or subnormal flushing on non-`NaN` primitive `f32`/`f64` operations across modern 64-bit targets, *provided* the thread's CPU floating-point control register is unaltered. However, five practical boundaries still require keeping the **decoder, wire specification (`spec_decode`), recursive predictor state, and Verus bound checks 100% integer-only**:
  1. *Host-thread `MXCSR`/`FPCR` pollution (`FTZ`/`DAZ`, rounding modes):* `rustc` never resets FPU control registers on FFI/Python entry; a 1-ULP or subnormal flush inside a recursive predictor would desynchronize encoder and decoder state.
  2. *Verus / Z3 tractability:* `vstd::float` leaves `+`, `-`, `*`, `/` uninterpreted, whereas integer/dyadic `u64`/`u128` specs (`soft_ieee_mul_i64`, `cast_raw_element`) verify in seconds.
  3. *OS-dependent `libm` transcendentals (`log2`, `exp`, `powf`) & `F16`/`BF16`:* `libm` varies by `1–3 ULPs` across platforms, and `BF16`/`F16` require integer bit manipulation regardless.
  4. *Non-deterministic `NaN` signs & payloads:* RFC 3514 leaves `NaN` output signs (and `wasm32` non-canonical `NaN` payloads) non-deterministic across runs and `const` vs. runtime.
  5. *FPU-less edge MCUs (`RV32IMAC`) & legacy 32-bit x87/ARMv7 NEON targets.*

  Conversely, **workstation/cloud encoder heuristics** (OLS, Wiener `(R + I/12)⁻¹ r`, correlation probing, mode pricing, and optional KLT) should **use hardware `f64` SIMD freely** behind the untrusted-oracle $\to$ verified-integer-sanitizer boundary, reserving integer-only encoder heuristics for `lpcodec-micro` (and, only if desired, an opt-in bit-reproducible encoder flag).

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
   - Widening the dither reconstruction range by 1 bit near finite integer/float rails removes boundary clamping so Verus can prove exact rational conditional unbiasedness ($\frac{1}{2^B}\sum_{u=0}^{2^B-1} \hat{x}(x, u) = x$) for every finite input.
   - An optional integer-only Gram + LUT encoder profile inside `verus!` allows bit-identical encoding across x86-64, ARM64, WebAssembly, and 32-bit `RV32IMAC`.

---

## 3. Pillar 2 — Single-Code Mixed Precision via Separable Entropy Shifts

*(Replaces the multi-dimensional log-step knot map prototype from [heteroscedastic_seams_and_v2.md](./experiments/heteroscedastic_seams_and_v2.md) with a maskless, cascade-native design.)*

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

Suppose a sub-chunk's regular precision step is $2^P \delta$ (`bottom P bits == 0`), while a minority of picky pixels require finer steps $2^{s_i + 1}\delta$ ($0 \le s_i < P$):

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
   - **Self-tagging cosets for subtractive dither:** Placing level-$s$ picky pixels on odd-shifted cosets $2^s(2\mathbb{Z} + 1)$ guarantees $\text{rem} \neq 0$ and lets $s_i = \mathrm{trailing\_zeros}(\tilde{X}_i)$ tell the decoder the exact dither step to subtract without any spatial mask.
   - **Per-slice `(tz[c], k[c])` on heterogeneous axes:** For spectral bands, pressure levels, or Matryoshka embedding channels (`FirstAxis` / `LastAxis`), pair delta-coded per-slice shifts `tz[c]` directly with delta-coded `k[c]` inside a single sub-chunk.

### 3.3 Coverage Across Ints, Floats & Combined Error Models

- **Integers (`i8`–`u64`) + `Absolute`:** Base unit $\delta$ (`int_step` or `1`); when $\delta = 1$, exact `0`-error lossless pixels coexist with lossy regular pixels inside the same sub-chunk without dropping the whole tile to lossless.
- **Floats (`f16`, `bf16`, `f32`, `f64`) + `Absolute`:** FPU-free `DecimalScale` (`soft_ieee_mul_i64`) maps finite floats onto the same integer lattice $\tilde{X}_i$.
- **Floats + `Relative` (`keepbits`):** In `TotalOrderTzSqueeze` and `SignSplitCenteredMag`, low bits *are* the IEEE 754 significand bits, so each step in $s_i$ corresponds directly to `keepbits ± 1` (`6.02 dB`).
- **Combined read-noise + shot-noise (`max(abs_err, rel_err * |x|)` on floats & ints):** Clamping the exponent dead-zone floor at $E_{\text{floor}} \approx \log_2(\text{abs\_err} / \varepsilon_{\text{rel}})$ (and adding integer piecewise-dyadic companding) avoids `Relative`'s 32-bit zero-crossing cliff while respecting constant-SNR shot noise at bright peaks.

---

## 4. Pillar 3 — Quantization-Aware Subtractive Dithering (`LP2-FullDithCond`) & Wiener LP

In `LPCodec1`, wrapping lossless LP around dithered integers $q_i$ from the outside doubles predictor-state noise variance and turns smooth off-grid plateaus into Bernoulli chatter at coarse tolerances ([subtractive_dithering.md §3](./experiments/subtractive_dithering.md), [tessera_v2_case_study.md §9.1](./experiments/tessera_v2_case_study.md)). Conditioning prediction on the shared `Threefry` stream eliminates **100%** of the dither rate overhead at `0.5σ–1.0σ` and saves `16%–25%` at coarse steps at **zero header bits**, governed by three exact rules:

1. **Pass-0 / anchor dither conditioning (reverse-cascade symmetry):**
   Because decoding runs passes in reverse (`m - 1` down to `0`), Passes `1 .. m - 1` decode *before* $\tilde{X}$ is reconstructed. Dither subtraction on causal history ($\tilde{y}_{t-1} = \tilde{X}_{t-1} - U_{t-1}$) and target dither re-injection therefore execute specifically in **Pass 0 and `cur_undiff` anchor passes**, cancelling `Threefry` chatter at the first differentiation while Passes `1 .. m - 1` apply `round_to_2P(pred)` to the already dither-cancelled differences.
2. **No pre-decode circularity with self-tagged cosets:**
   Before reading $R_i$, both encoder and decoder compute `pred_aligned_i` using the **regular** dither offset $U_i^{\text{reg}}(\text{r64}[i])$ rounded to a multiple of $2^P$:
   ```math
   \text{pred\_aligned}_i \;=\; 2^P \cdot \mathrm{round}\!\left(\frac{\hat{y}_i + U_i^{\text{reg}}/\delta}{2^P}\right).
   ```
   This cancels dither chatter on all regular pixels while remaining an exact multiple of $2^P$ on rare picky pixels. Once $R_i$ is decoded and $\tilde{X}_i = \text{pred\_aligned}_i + R_i$ is formed, `trailing_zeros(\tilde{X}_i)` reveals $s_i$, selecting the exact dither $U_i^{(s_i)}$ for output reconstruction and future causal history $\tilde{y}_i$.
3. **Exact-zero protection (`preserve_zero_in_lossy`):**
   When `preserve_zero_in_lossy = true`, exact `0` / `0.0f` is carried by the decoupled `bg = 0` background mask rather than `trailing_zeros` (which shares `tz >= P` with the regular coset).
4. **Encoder-side predictor fitting — MSE initializers vs. true bit-count polishing (`0` wire bits, outside Verus TCB):**
   - **Stage 1 — Single-pass continuous initializer (two alternatives to benchmark):**
     - *Alternative A — Realized-regressor cross-Gram:* Because pre-quantization $q_t$ runs before Pass 0, both clean $y_t = x_t / \Delta$ and realized $\tilde{y}_t = q_t - u_t = y_t + \eta_t$ are already in L1 cache. Solving $\mathbf{G} = \sum_t \tilde{\mathbf{u}}_t \tilde{\mathbf{u}}_t^\top$, $\mathbf{b} = \sum_t \tilde{\mathbf{u}}_t y_t$ (with $\tilde{\mathbf{u}}_t = [\tilde{y}_{t-1}, \tilde{y}_{t-2}]^\top$; or realized $q_t$ on the RHS when `DitherMode::None` creates dead-zone `q_t == 0` plateaus) automatically reflects the *exact* realized noise variance across rail clamps, masked zeros, and mixed-precision pixels while avoiding $\sum \tilde{\mathbf{u}}_t \eta_t$ target jitter.
     - *Alternative B — Clean-data OLS + analytical $+\frac{1}{12}\Delta_{\text{reg}}^2 \mathbf{I}$ Wiener ridge:* Depends purely on $y_t$ without touching the `Threefry` realization, avoiding any finite-sample regressor realization variance on very small tiles (`sc = 512`).
   - **Stage 2 — Discrete bit-count polishing over realized integer residuals (*MSE is not the full truth*):**
     Continuous $L_2$ MSE is only a proxy for compressed byte count: (i) sharp edges or star spikes pull quadratic MSE weights hard to save `< 1` logarithmic `Subexp` bit on an outlier while injecting `±1` rounding error across thousands of quiet samples; (ii) shifting predictions across the `±0.5` integer rounding threshold (`q_t - pred_aligned_t`) can flip whole plateaus from `±1` to **exact `0`**, unlocking `sparse_zero` RLC or `k = 0` buckets that smooth MSE cannot see; and (iii) Q4 half-up rounding (`+ 8 >> 4`) introduces discrete deadbands. Scoring a small stencil of Q4 neighbors (`(c1 ± 1, c2 ± 1)` plus `(0, 0)`) directly on **exact encoded bits** (`DualEntropyHist` + `sparse_zero` over realized `q_t - pred_aligned_t`, e.g. via fused multi-candidate SIMD histograms in `Effort::Best` or sampled tiles) optimizes true compressed size at zero wire cost and **zero dither bias** (because $q_t$ and $U_t$ are fixed before `(c1, c2)` is chosen).

*(Optional multi-channel / $L_2$ research extensions from [tessera_v2_case_study.md §9.2–9.4](./experiments/tessera_v2_case_study.md) — chunk-header Q12 `Triangular-Matryoshka-KLT`, Zamir–Feder channel step allocation, known-dither residual entropy coding, and `16×16` unbiased LP block-mean anchors for ultra-low-rate $L_2$ coding — should be evaluated modularly on the dev branch so they only enter `LPCodec2` if their gain justifies the added surface.)*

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
2. **Unified `Multi-Center + Residual` ($v_i = C[\text{idx}_i] + r_i$, $1 \le K \le 16$):**
   - Generalizes low-cardinality `Palette` coding (`idx_i` coded as Gray bitplanes via `mask.rs` `RawBits` / `Rlc` / `XorRlc`) by allowing an optional `Subexp/Rice16` residual stream $r_i$:
     - **$K = 1$ (`0` index bitplanes):** Constant drift / DC offset $C_0$ on deltas (`d1[t] - C_0`), avoiding variance-doubling 2nd differencing `(16, 0)` on steady noisy clocks and ramps.
     - **$K = 2\dots 16$ with `all_zero` residuals ($r_i \equiv 0$):** Exact `Palette` mode for unordered nominal categorical maps (`-18.2%` to `-30.0%` on `hls_s30_fmask_3d`).
     - **$K = 2\dots 16$ with active residuals:** Captures discrete multi-tick sensor cadences and multimodal deltas without ANS or Huffman state tables.
3. **Sub-50% exact-`0.0f` pre-masking on positive floats:**
   - Allow the encoder heuristic to select `has_bg = 1, bg_raw = 0.0f` even when exact zeros are `< 50%` of a float sub-chunk (e.g., `2%–50%` dry pixels in precipitation fields) whenever isolating `0.0f` unlocks a large `e_min` exponent dead-zone squeeze on the positive values.

---

## 7. Tested Ideas Deliberately Ruled Out

To keep `LPCodec2` fast, compact, and verifiable, the following candidates were evaluated empirically and **should not be re-introduced**:

| Ruled-Out Candidate | Measured Outcome & Reason for Exclusion | Reference |
| :--- | :--- | :--- |
| **Global `Q3` AR(2) (`coef_shift = 3`)** | Regresses on 23/36 scalar and 4/4 complex arrays vs. `Q4`. | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md) |
| **2-pass `WarmupMarginK` & `TileK(64)`** | Breaks contiguous inner decode loops (`-12%` decode speed for `-0.03%` bits; `-0.45%` for `TileK(64)`). | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md), [AGENTS.md §8.6](../AGENTS.md) |
| **Unconditional 1-bit `Explicit-1Lag-A1`** | Helps at `16K` (`-0.094%`) but loses on 27/36 arrays at `sc = 512` due to per-pass flag bits. | [lp2_startup_and_candidates.md](./experiments/lp2_startup_and_candidates.md) |
| **Steady-state `ARMA(2,1)` / `MA1(Q4)`** | Saves `-0.48%` lossless bytes at `3×` slower encode (`MA2` adds `0.00%`). | [lpcodec0_pre_freeze.md](./experiments/lpcodec0_pre_freeze.md) |
| **Walsh–Hadamard (`WHT-16` / `WHT-128`)** | `0.0%` gain on `LayerNorm` embeddings (equalizes unequal channel variances upward). | [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md) |
| **`VQ + LP` hybrid pre-conditioning** | `+2.1%` larger than pure `LPCodec` due to Voronoi cell-boundary jumps. | [tessera_v2_case_study.md](./experiments/tessera_v2_case_study.md) |
| **Zero-sideband greedy causal tube clamping** | `+12%–20%` larger than per-subchunk steps with severe `AC1 = +0.20..+0.55` worm artifacts. | [heteroscedastic_seams_and_v2.md](./experiments/heteroscedastic_seams_and_v2.md) |
| **2D/3D multilinear log-step knot map (`LP2-SmoothKnot`)** | Superseded by Pillar 2's single-code mixed-precision escape, which avoids knot-grid parsers, tent interpolation, and custom physical-space predictors. | Section 3 above |
