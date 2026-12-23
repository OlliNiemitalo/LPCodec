# `LPCodec1` Compression Design & Mathematical Notes

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`docs/design.md`](https://github.com/hamk-uas/LPCodec/blob/main/docs/design.md)

This document summarizes the compression pipeline of frozen **`LPCodec1`** ([crates/lpcodec](../crates/lpcodec), wire specification in [docs/lpcodec1_spec.md](./lpcodec1_spec.md)), derives the exact $O(W)$ bit-optimal subexponential parameter selection algorithm, and explains the workspace crate architecture.

---

## 1. Multi-Dimensional Compression Pipeline

Each array chunk (`0D`–`15D`, C-contiguous little-endian) is compressed into a self-describing byte buffer through four stages:

1. **Byte-aligned L1-sized ND sub-chunking & axis ordering**:
   - The chunk is partitioned into independent, byte-aligned ND rectangular sub-chunks (default target `16,384` elements via robust correlation-aware axis shaping) indexed by a compact `u16`/`u32` sub-chunk byte-length directory whenever `num_subchunks > 1`. This enables independent parallel execution, Zarr v3 partial chunk reads, and local parameter adaptivity.
   - Axes are traversed in an automatically chosen or caller-specified permutation (`Effort::Fast` uses $O(n)$ `GreedyCorr`, `Effort::Default` uses $O(n^2)$ sequential residual `GreedyForward`, and `Effort::Best` uses exhaustive search up to 6D), placing strongly correlated spatial/temporal/spectral axes first.

2. **`NaN` / `nodata` separation, dominant-background pre-masking & value mapping**:
   - All-`nodata` (`SC_MODE_ALL_NODATA`) and constant (`SC_MODE_CONSTANT`) sub-chunks short-circuit into compact headers.
   - Partial `nodata` masks and optional dominant-background (`>50%` majority value via Boyer–Moore vote) masks are coded with adaptive raw bits, run-length coding (`Rlc`), or stride-XOR run-length coding (`XorRlc`).
   - Valid values are mapped deterministically into signed integers without hardware FPU instructions in the decoder:
     - **Integers (`i8`–`u64`)**: sign-bit shift for unsigned integers, plus optional odd integer quantization step (`int_step = 2k + 1`, preserving `0 -> 0` exact) under `Tolerance::Absolute`.
     - **Floats (`f16`, `bf16`, `f32`, `f64`)**: prefix-coded selection between `TotalOrderTzSqueeze` (IEEE 754 `totalOrder` + trailing-zero stripping + $E_{\min}$ exponent dead-zone squeeze), `DecimalScale` (FPU-free `soft_ieee_mul_i64(q, scale_bits)` + optional signed ULP residuals), and `SignSplitCenteredMag` (separate sign mask + median-centered log-magnitude prediction for zero-crossing and complex data).
     - **Subtractive dithering (`SC_TAG_DITHERED = 0xA6`)**: optional outer `Threefry-4x32-12` RPDF subtractive dithering envelope (Schuchman 1964) across `IntAbs`, `FloatAbs`, and `FloatRel`, eliminating quantization error autocorrelation, zero-gradient terracing, and sub-chunk boundary seams while preserving exact pointwise error bounds and zero MSE penalty.

3. **Sequential dimension cascade**:
   - Undifferentiated anchor slices are peeled once per fiber using **Anchor + wrapping first-order delta + stabilized Q4 2nd-order LP** (including exact 2nd-order differencing `(16, 0)`), recursively compressing faces and edges down to at most one unpredicted scalar corner per sub-chunk.
   - Already-differentiated residual layers pass through causal 1D **AR(2)** predictors (or per-slice cross-channel gains `d0[c]` on short trailing axes `<= 16`), fitted via complete-tuple ordinary least squares (OLS) with Cauchy/unit-sphere outlier robustness and clamped strictly inside the discrete Q4 stability triangle.
   - Missing (`nodata`) gaps reset lag history (`ZeroReset`), keeping inner loops division-free and preventing overshoot across coastlines, clouds, or swath edges.

4. **1-bit `Subexp(k)` / `Rice(k)+Esc16` hybrid entropy coding, sparse-zero mode & exact raw fallback**:
   - Each dense residual layer selects between a bounded signed two's-complement **Howard & Vitter subexponential code** (*Fast Progressive Lossless Image Compression*, Proc. IS&T/SPIE Vol. 2186, 1994, Section 4, Table 2) and an escape-bounded signed **Golomb–Rice code** (`RICE_ESCAPE_CAP = 16 = 2^4`).
   - Because `q = zigzag(r) >> k < 16` depends solely on the top 4 bits of `zigzag(r)` (leading `1` + 3-bit mantissa) and `signed_bit_depth(r) == unsigned_bit_depth(zigzag(r))`, a single-pass `(exponent, 3-bit mantissa)` histogram (`DualEntropyHist`) yields the **exact global optimal $`k \in \{0, \dots, W - 1\}`$ for both coders** in $O(W)$ with zero second scan.
   - Layers may also select delta-coded `FirstAxis`/`LastAxis` per-slice $k$ (up to 256 slices) or table-free sparse-zero mask coding (`all_zero` or `nz_mask` + shifted non-zero residuals).
   - Any sub-chunk whose encoded byte length exceeds uncompressed storage (`1 + N * (W / 8)` bytes) falls back cleanly to `SC_MODE_RAW`.

---

## 2. Derivation of Bit-Optimal Subexponential $k$ Selection

Let $M$ be the number of residuals in a coded group (layer or slice) at effective signed word width $`W \in \{1, \dots, 64\}`$, and let $`k_{\min} \in \{0, \dots, W - 1\}`$ be the minimum allowed subexponential parameter ($k_{\min} = 0$ in `LPCodec1`). Define each residual's exact signed two's-complement bit depth $`b \in \{0, \dots, W\}`$ by:
- $b = 0 \iff r = 0$,
- $b = 1 \iff r = -1$,
- for $b \ge 2$, the smallest $b \le W$ such that $r \in [-2^{b-1}, 2^{b-1} - 1]$ (computed directly via leading-zero count in `lpcodec::subexp::signed_bit_depth`).

Let $n_b$ be the histogram count of residuals with bit depth $b$, so $\sum_{b=0}^{W} n_b = M$. Keeping unclamped counts $n_0, \dots, n_W$ lets one histogram evaluate any $k_{\min}$ and lets sparse-zero modes omit $n_0$ without re-scanning.

For a base parameter $`k \in \{k_{\min}, \dots, W - 1\}`$, the bounded signed subexponential code length $\ell(b, k)$ of a residual of bit depth $b$ is:

```math
\ell(b, k) = \begin{cases} k + 1, & b \le k, \\ 2b - k, & k < b < W, \\ 2W - k - 1, & b = W, \end{cases}
```

where the $b = W$ case omits the terminating `0` bit of the unary prefix because $W$ is the maximum bit depth. In particular, at $k = W - 1$, $\ell(b, W - 1) = W$ for all $b$, giving total residual bits $B(W - 1) = W M$.

Stepping $k$ down by $1$ (from $k$ to $k - 1$, for $`k \in \{k_{\min} + 1, \dots, W - 1\}`$) changes the code length of each symbol by:

```math
\ell(b, k - 1) - \ell(b, k) = \begin{cases} -1, & b < k, \\ 0, & b = k, \\ +1, & b > k, \end{cases}
```

which holds unchanged down to $k = 1 \to 0$ (since $\ell(0, 0) = 1$, $\ell(1, 0) = 2$, and $\ell(0, 1) = \ell(1, 1) = 2$).

Define the upper tail count $A_k = \sum_{b=k+1}^{W} n_b$ (the number of residuals with bit depth strictly greater than $k$), so $A_{k-1} = A_k + n_k$ and the number of residuals with $b < k$ is $M - A_{k-1}$. Summing the length change over all $M$ residuals yields the recurrence:

$$B(k - 1) - B(k) = A_k - (M - A_{k-1}) = A_k + A_{k-1} - M.$$

Because $n_b \ge 0$, the tail counts $A_k$ are monotonically non-decreasing as $k$ decreases, so the first difference $\Delta(k) = B(k - 1) - B(k)$ is itself monotonically non-decreasing:

$$\Delta(k - 1) - \Delta(k) = A_{k-2} - A_k = n_{k-1} + n_k \ge 0.$$

Thus $B(k)$ is discretely convex in $k$. Starting from $B(W - 1) = W M$ and $A_{W - 1} = n_W$ and stepping $k$ downward via $B(k - 1) = B(k) + A_k + A_{k-1} - M$, the first $k$ where $B(k - 1) > B(k)$ (equivalently $A_k + A_{k-1} > M$) is guaranteed to be a global minimizer of $B(k)$, allowing immediate early termination in $O(W - k_{\min})$ additions without multiplications (implemented in `lpcodec::subexp::best_signed_subexp_k` and reused for unsigned mask run-length $k_{\text{run}}$ in `lpcodec::mask`).

Because `LPCodec1` stores $`k \in \{0, \dots, W - 1\}`$ in a fixed $\lceil \log_2 W \rceil$ header bits (`k_header_bits`) independent of $k$, minimizing $B(k)$ minimizes exact **total** bits (header + residuals) with zero discrepancy.

---

## 3. Workspace & Research Architecture

To keep reproducible compression ablations alongside a minimal, formally verified production codec:

- **[crates/lpcodec](../crates/lpcodec)** (`publish = true`, zero runtime dependencies): Implements only the frozen `LPCodec1` bitstream, Verus specifications/proofs, and format-compatible encoder effort presets (`Fast`, `Default`, `Best`).
- **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)** (`publish = true`): Thin Zarr v3 (`zarrs`) `ArrayToBytes` + `ArrayPartialDecoderTraits` adapter (`"lpcodec"`).
- **[crates/lpcodec-py](../crates/lpcodec-py)** (`publish = false` in Cargo / Python wheel via `maturin`): Zero-`unsafe` PyO3 (`abi3-py311`) bindings for NumPy, `numcodecs`, and Zarr-Python v3.
- **[crates/lpcodec-lab](../crates/lpcodec-lab)** (`publish = false`): Snapshot of the parameterized `LPCodec0` research engine preserving historical ablation knobs (`coef_shift`, `k_min`, Kalman gap / ARMA(2,$`q`$) modes, `TileK`, entropy coder comparisons) outside `lpcodec`'s TCB.
- **[crates/lpcodec-bench](../crates/lpcodec-bench)** (`publish = false`): Benchmark and ablation runner over the 40-dataset development corpus (`cargo run --release -p lpcodec-bench -- --mode <mode>`, supporting `prod`, `efforts`, `baselines`, `order`, `flatten`, `ablations`, `kalman`, `headers`, `entropy`, `pairs`, `partition`, `pareto`, `tolerance`, `dither`, `dither-rng`, `complex`, and `signmag`, plus `--domain`, `--only`, and `--ndim` filters). Archived study reports live in [docs/experiments/](./experiments/):
  - [lpcodec0_pre_freeze.md](./experiments/lpcodec0_pre_freeze.md) — pre-freeze ablation ladder and baseline comparisons
  - [lpcodecd_tolerance.md](./experiments/lpcodecd_tolerance.md) — noise-floor calibrated bounded-error results
  - [subtractive_dithering.md](./experiments/subtractive_dithering.md) — subtractive dithering, CBRNG selection & boundary seam audit
  - [complex_adapter_baselines.md](./experiments/complex_adapter_baselines.md) — complex SAR/MRI/ALMA adapters and `SignSplitCenteredMag`
  - [docs/images/pareto/](./images/pareto/) — ratio vs. throughput Pareto charts and leave-one-out feature trade-offs
