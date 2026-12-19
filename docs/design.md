# `LPCodecD` Architecture & Mathematical Overview

> **Branch status (`lpcodec2`):** This document describes the architecture and core mathematical foundations of **LPCodec** on the `lpcodec2` development branch. Active development uses the living format identifier **`"LPCodecD"` (`b"LPCodecD"`)**; the frozen next-generation identifier is reserved strictly until format freeze and formal Verus verification. At freeze, `LPCodec1` format support will be deprecated/removed — refer to commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) for the final `LPCodec1` reference implementation.

---

## 1. Multi-Dimensional Compression Pipeline

Each chunk (`0D`–`15D`, C-contiguous little-endian) is compressed into a self-describing byte stream through four deterministic integer stages (with a 100% floating-point-unit-free wire format and decoder):

1. **Chunk framing, global dither addressing & L1-sized N-D sub-chunking:**
   - A chunk header records shape, scalar dtype (`i8`–`u64`, `f16`, `bf16`, `f32`, `f64`), `nodata` specification, sub-chunk tile shape, axis traversal order, and (when subtractive dithering is active) a single 128-bit `chunk_key` indexing `Threefry-4x32-12` by chunk-global raster coordinates (preserving both thread/SIMD parallelism and tile-geometry-invariant reconstruction).
   - Non-raw chunks partition the grid into independent byte-aligned N-D sub-chunks indexed by a compact `u16`/`u32` byte-length directory, enabling multithreaded execution, HTTP `Range` partial reads, and bounded-memory streaming.

2. **Validity / background masks & deterministic integer lattice mapping:**
   - All-`nodata` and constant sub-chunks short-circuit into compact headers; incompressible sub-chunks (or whole chunks) fall back to raw bytes.
   - Partial `nodata` masks and exact-background masks use adaptive raw bits, run-length coding (`Rlc`), stride-XOR run-length coding (`XorRlc`), or low-cardinality `Palette` / causal neighbor-match coding on nominal categorical rasters.
   - Valid samples map onto signed integer lattices without decoder FPU operations:
     - **Integers (`i8`–`u64`):** unsigned sign-bit shift, binary-`GCD` common-factor scaling (`IntMult`), and odd/dyadic accuracy-bounded quantization steps.
     - **IEEE 754 floats (`f16`, `bf16`, `f32`, `f64`, plus `complex64`/`complex128` via trailing `[Re, Im]`):** selection across trailing-zero-stripped + $E_{\min}$-squeezed `totalOrder`, integer-emulated `DecimalScale` (`soft_ieee_mul_i64`), `SignSplitCenteredMag` (sign mask + median-centered log-magnitude), and `max(abs_err, rel_err * |x|)` companding.
     - **Subtractive RPDF dithering (`ECDQ`):** `Threefry-4x32-12` pseudorandom uniform dithering ($q_i = \mathrm{round}((x_i + U_i)/\Delta)$, $\hat{x}_i = q_i\Delta - U_i$) guarantees input-independent white reconstruction error ($\mathbb{E}[g(\mathbf{X})E_i] = 0$, zero spatial/temporal autocorrelation, zero tile seams) while holding $|\hat{x}_i - x_i| \le e_{\max,i}$ deterministically.

3. **Differentiate-at-most-once N-D linear-prediction cascade:**
   - Undifferentiated anchor slices peel once per fiber using **Anchor + wrapping first-order delta + stabilized Q4 2nd-order LP**, recursively compressing faces and edges down to a single scalar corner per sub-chunk.
   - Differentiated residual layers pass through causal **Q4 AR(2)** / Wiener-attenuated / shift-add **EMA** predictors (with division-free 1-lag Levinson–Durbin step-down $a_1^* = c_1 \cdot \frac{16}{16 - c_2}$ at boundaries, inter-band reference prediction `ref_c < c` on channel axes, and closed-loop dither subtraction/re-injection when dithered).
   - Missing-data (`nodata`) gaps choose per masked sub-chunk between boundary `ZeroReset` and 1–2-pixel `ShortGapKalman` interpolation.

4. **Separable `Subexp(k)` / `Rice(k)+Esc16` entropy coding, `PIPE` RLC & mixed-precision escapes:**
   - Dense residual layers select in one pass via `DualEntropyHist` between bounded signed two's-complement **Howard & Vitter (1994) subexponential coding** and escape-bounded **Golomb–Rice coding** (`RICE_ESCAPE_CAP = 16`), with optional delta-coded per-slice `(tz[c], k[c])`, bit-plane refinement escapes for sparse fine-precision ROI samples, and distance-partitioned (`PIPE`) zero-run coding on coarse dithered layers.

---

## 2. Discrete Convexity & Shift Equivariance of `DualEntropyHist`

Let $M$ be the number of residuals in a coded group at effective signed word width $`W \in \{1, \dots, 64\}`$. Define each residual's exact signed two's-complement bit depth $`b \in \{0, \dots, W\}`$ by $b = 0 \iff r = 0$, $b = 1 \iff r = -1$, and for $b \ge 2$ the smallest $b \le W$ with $r \in [-2^{b-1}, 2^{b-1} - 1]$ (`signed_bit_depth(r) == unsigned_bit_depth(zigzag(r))`). With histogram counts $n_b$ ($\sum_{b=0}^W n_b = M$), the bounded signed subexponential codeword length for $`k \in \{0, \dots, W - 1\}`$ is:

```math
\ell(b, k) = \begin{cases} k + 1, & b \le k, \\ 2b - k, & k < b < W, \\ 2W - k - 1, & b = W. \end{cases}
```

Stepping $k \to k - 1$ changes each symbol's length by $\ell(b, k - 1) - \ell(b, k) \in \{-1, 0, +1\}$. Defining upper tail counts $A_k = \sum_{b=k+1}^W n_b$ ($A_{k-1} = A_k + n_k$) gives:

$$B(k - 1) - B(k) = A_k + A_{k-1} - M, \qquad \big(B(k - 1) - B(k)\big) - \big(B(k) - B(k + 1)\big) = n_k + n_{k+1} \ge 0.$$

Thus $B(k)$ is discretely convex and minimized globally in $O(W)$ additions starting from $B(W - 1) = W M$. Furthermore, in zig-zag space $z = \mathrm{zigzag}(r)$, both `Subexp` and `Rice+Esc16` satisfy exact shift equivariance for all $0 \le s \le k < W$:

$$\ell(z \gg s,\; k - s,\; W - s) = \ell(z,\; k,\; W) - s,$$

allowing a single `(exponent, 3-bit mantissa)` `DualEntropyHist` pass to solve jointly for base precision shifts and optimal $k$ without 2D histograms or second passes.

---

## 3. Workspace Roles on `lpcodec2`

- **[crates/lpcodec-lab](../crates/lpcodec-lab)**: Living **`LPCodecD`** (`b"LPCodecD"`) research and prototype engine used during Phase-1 wire & algorithmic exploration ([docs/lpcodec2_guidance.md](./lpcodec2_guidance.md)).
- **[crates/lpcodec](../crates/lpcodec)**: Temporarily retains the frozen, Verus-verified `LPCodec1` baseline (`3,243 verified, 0 errors`) as a byte-exact benchmark anchor until `LPCodecD` converges and moves into `crates/lpcodec` for formal verification (`LPCodec1` support will then be deprecated/removed).
- **[crates/lpcodec-bench](../crates/lpcodec-bench)**: Unified benchmark and ablation suite over the **56-array (`471.7 MB` / `449.9 MiB`) development corpus** ([docs/sample_datasets.md](./sample_datasets.md)).
- **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)**, **[crates/lpcodec-py](../crates/lpcodec-py)**, **[crates/lpcodec-wasm](../crates/lpcodec-wasm)**, **[crates/lpcodec-cli](../crates/lpcodec-cli)**, **[crates/lpcodec-capi](../crates/lpcodec-capi)**, **[crates/lpcodec-micro](../crates/lpcodec-micro)**: Ecosystem Zarr v3, Python, WebAssembly, CLI, C99 FFI, and `RV32IMAC` embedded sensor crates.

