# Research & Architectural Notes for Agents

> [!WARNING]
> **Repository Archived & `LPCodec1` Retired — Active Development Moved to [`hamk-uas/LPCodec`](https://github.com/hamk-uas/LPCodec) (`v2.0.0+` / `LPCodec2`).** Current version: [`AGENTS.md`](https://github.com/hamk-uas/LPCodec/blob/main/AGENTS.md)

This document captures mathematical derivations, literature connections, invariants, and architectural trade-offs to inform agents working on LPCodec (see [README.md](./README.md)).

**How to use this document:** Treat this as shared research context and a map of mathematical properties and pitfalls — **not** a rigid specification. Prefer simple, clean designs and validate choices empirically on representative data.

---

## 1. Entropy Code: Literature Identity & Properties

The `"Exp-Golomb-like"` code from the original C++ prototype (`src/lpcodec-core.hpp` in git history, now `crates/lpcodec/src/subexp.rs`) is a **bounded, signed two's-complement variant of Howard & Vitter's subexponential code**:

- **Primary citation:** Paul G. Howard and Jeffrey S. Vitter, *"Fast Progressive Lossless Image Compression"*, Proc. IS&T/SPIE Symposium on Electronic Imaging: Image and Video Compression, Vol. 2186 (1994) / Duke University Technical Report CS-1994-14, Section 4, Table 2. *(Note: their earlier 1993 DCC FELICS paper used only Rice and Golomb codes; the subexponential code was introduced in this 1994 follow-up, and is also covered under that name in Salomon's "Data Compression: The Complete Reference".)*

### 1.1 Exact 1:1 Correspondence with Howard & Vitter (1994)

Howard & Vitter define the unsigned subexponential code with parameter $k \ge 0$ for an integer $n \ge 0$ via:

```math
b_{\text{HV}} = \begin{cases} k, & n < 2^k, \\ \lfloor \log_2 n \rfloor, & n \ge 2^k, \end{cases} \qquad u = \begin{cases} 0, & n < 2^k, \\ b_{\text{HV}} - k + 1, & n \ge 2^k, \end{cases}
```

emitting $u$ in unary ($u$ ones followed by `0`, i.e., $u + 1$ bits) followed by the low-order $b_{\text{HV}}$ bits of $n$, yielding codeword length:

```math
\ell_{\text{HV}}(n, k) = u + b_{\text{HV}} + 1 = \begin{cases} k + 1, & n < 2^k, \\ 2\lfloor \log_2 n \rfloor - k + 2, & n \ge 2^k. \end{cases}
```

In the original 16-bit prototype (`bitDepth16(x, k)`), and in `crates/lpcodec/src/subexp.rs`, `signed_bit_depth` computes the smallest signed two's-complement bit depth $d \ge k$ such that $x \in [-2^{d-1}, 2^{d-1}-1]$:
- **Base bucket ($d = k$, $x \in [-2^{k-1}, 2^{k-1}-1]$, $2^k$ values):** emits `0` + the $k$ LSBs of $x$, length **$k + 1$** (matches $n \in [0, 2^k - 1]$).
- **Higher buckets ($k < d < W$, $x \in [-2^{d-1}, -2^{d-2}-1] \cup [2^{d-2}, 2^{d-1}-1]$, $2^{d-1}$ values):** setting $b_{\text{HV}} = d - 1$ gives $u = d - k$ ones + `0` + $(d - 1)$ LSBs of $x$, length **$2d - k$** (matches $n \in [2^{d-1}, 2^d - 1]$).

For $d < W$, the codewords match Table 2 of Howard & Vitter (1994) **bit-for-bit** under the bijection:

```math
n(x) = \begin{cases} x \bmod 2^k, & d \le k, \\ 2^{d-1} + (x \bmod 2^{d-1}), & d > k. \end{cases}
```

LPCodec incorporates two adaptations over the unbounded unsigned paper version:
1. **Direct two's-complement suffix (no zig-zag transform):** Whenever $x$ has exact signed bit depth $d \ge 2$, its sign bit satisfies $`\text{bit}_{d-1}(x) = \lnot\text{bit}_{d-2}(x)`$ (otherwise $x$ would fit in $d - 1$ signed bits). Dropping $`\text{bit}_{d-1}`$ and transmitting the low $d - 1$ two's-complement bits saves the exact same 1 bit as dropping the leading `1` of unsigned $n$, and lets the decoder recover the sign directly from $`\text{bit}_{d-2}`$ without zig-zag shifts/XORs.
2. **Truncated unary prefix at word width $W$ (`maxBitDepth`):** Because $d \le W$, the $d = W$ bucket omits the terminating `0` bit of the unary prefix (length $2W - k - 1$, e.g. $31 - k$ for $W = 16$). This makes the prefix code complete over $W$-bit integers so that $k = W - 1$ degenerates cleanly to fixed $W$-bit raw widths.

### 1.2 Relationship to Golomb–Rice and Exp-Golomb ($\text{EG}_k$)

Ignoring the finite $W$ cap, bucket cardinalities and codeword lengths compare as follows (mapped to unsigned $z \ge 0$):

| Code family | Bucket sizes (symbol counts) | Codeword lengths | Cumulative bucket boundaries |
| :--- | :--- | :--- | :--- |
| **Rice($k$)** | $2^k,\ 2^k,\ 2^k,\ 2^k,\ \dots$ | $k+1,\ k+2,\ k+3,\ k+4,\ \dots$ | $2^k,\ 2\cdot 2^k,\ 3\cdot 2^k,\ 4\cdot 2^k,\ \dots$ |
| **Subexponential($k$)** | $2^k,\ 2^k,\ 2^{k+1},\ 2^{k+2},\ \dots$ | $k+1,\ k+2,\ k+4,\ k+6,\ \dots$ | $2^k,\ 2^{k+1},\ 2^{k+2},\ 2^{k+3},\ \dots$ |
| **Exp-Golomb $\text{EG}_{k-1}$** | $2^{k-1},\ 2^k,\ 2^{k+1},\ 2^{k+2},\ \dots$ | $k,\ k+2,\ k+4,\ k+6,\ \dots$ | $2^{k-1},\ 3\cdot 2^{k-1},\ 7\cdot 2^{k-1},\ \dots$ |
| **Exp-Golomb $\text{EG}_k$** | $2^k,\ 2^{k+1},\ 2^{k+2},\ 2^{k+3},\ \dots$ | $k+1,\ k+3,\ k+5,\ k+7,\ \dots$ | $2^k,\ 3\cdot 2^k,\ 7\cdot 2^k,\ \dots$ |

Key structural consequences:
- **Split-root $`\text{EG}_{k-1}`$:** Splitting each of $`\text{EG}_{k-1}`$'s $2^{k-1}$ root codewords (length $k$) into two codewords of length $k + 1$ yields Subexponential($k$). Every higher bucket has the exact same size and length as $`\text{EG}_{k-1}`$, while the root bucket matches $`\text{EG}_k`$.
- **Laplacian core + heavy-tail safety:** On the first two buckets ($x \in [-2^k, 2^k - 1]$, holding ~75% of probability mass of a Laplace/two-sided geometric distribution at optimal $k$), codeword lengths ($k + 1$ and $k + 2$) are **identical to Rice($k$)**. Redundancy on a pure geometric distribution is only ~0.12 bits/sample above Rice($k$) (~0.2 bits/sample above entropy), while sharp edges, glints, or non-stationary outliers grow logarithmically ($2d - k$) instead of linearly ($`O(|x|/2^k)`$), avoiding Rice escape cliffs.
- **$k$-independent power-of-two bucket boundaries & discrete convexity:** In standard Teuhola $`\text{EG}_k`$, cumulative boundaries $(2^{j+1}-1)2^k$ shift relative to powers of two as $k$ changes, preventing exact bit-count evaluation across $k$ from a single bit-depth histogram. In Subexponential($k$), cumulative boundaries are exact powers of two $2^d$ independent of $k$, and $`\ell(d, k - 1) - \ell(d, k) \in \{-1, 0, +1\}`$ (the same property Howard & Vitter used to prove $O(\sqrt{N})$ online regret). This yields discrete convexity of total block bits $B(k)$ and exact $`O(W - k_{\min})`$ multiplication-free optimization (`bestExpGolombLikeParameter16`).

---

## 2. Natural / Remote-Sensing Data & Lessons from CCSDS 123.0-B-2

### 2.1 Bit-Reader Width vs. Minimum Parameter $k_{\min}$

In the initial 16-bit C++ prototype, `RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER = 7` imposes a floor of $k_{\min} + 1 = 8\text{ bits/sample}$. That constraint exists only because `BitStreamReader::readExpGolombLike` loads 4 bytes into a 32-bit `bitBuf` ($32 - 7 = 25$ guaranteed unaligned bits, requiring $31 - k \le 25 \iff k \ge 6$).

Natural and multispectral/hyperspectral satellite imagery (often 10-, 12-, or 14-bit sensor DN stored in `int16`, or smooth 16-bit bands) routinely yields residuals of 2–6 bits/sample. Using a 64-bit bit-buffer (`uint64_t`, providing $64 - 7 = 57$ unaligned bits per refill) removes this bottleneck and supports lowering $k_{\min}$ all the way to `0` or `1`:
- For $k \ge 1$, the base bucket $d = k$ covers $x \in [-2^{k-1}, 2^{k-1}-1]$ ($2^k$ values, codeword length $k + 1$).
- At $k = 0$, assigning $d = 0$ exclusively to $x = 0$ (`0`, 1 bit) and $d = 1$ exclusively to $x = -1$ (`10`, 2 bits, 0 suffix bits), with $d \ge 2$ covering $2^{d-1}$ values (`1...10` + $(d-1)$ LSBs, $2d$ bits), matches the $k = 0$ column of Howard & Vitter's Table 2 (`1, 1, 2, 4, 8, ...` bucket sizes) using the exact same `expGolombLikeEncode` formulas.
- **Implementation pitfall (`CLZ` on `0` and `-1`):** In the original C++ prototype (`src/lpcodec-core.hpp` in git history), `bitDepth16`'s `__ARM_FEATURE_CLZ` path computed `value32 ^ 0xffffffff` for negative inputs and called `__builtin_clz((uint32_t)value32)`. For both `value16 == 0` and `value16 == -1`, `value32` is `0`, which is **undefined behavior** for C/C++ `__builtin_clz(0)` and (even with well-defined Rust `u32::leading_zeros() == 32`) returns `33 - 32 = 1` for both `0` and `-1`. Handling `x == 0` (`d = 0`) vs. `x != 0` via well-defined `leading_zeros(x ^ (x >> (W - 1)))` avoids UB and cleanly separates $d = 0$ (`0`) from $d = 1$ (`-1`) when $k_{\min} = 0$.

### 2.2 Comparison with CCSDS 123.0-B-2

Inspection of the CCSDS 123.0-B-2 multispectral/hyperspectral compression standard highlights important architectural trade-offs:
- **Entropy coding (< 1 bit/sample vs. streaming):** Any symbol-by-symbol prefix code has a floor of $\ge 1\text{ bit/sample}$. CCSDS 123.0-B-2 addresses $< 1\text{ bit/sample}$ regions with its *Hybrid Entropy Coder*, which routes low-entropy samples into 16 variable-to-variable-length (V2V) prefix state tables (~15k lines of precomputed tables). **Catch:** interleaving bands into shared V2V state machines requires flushing state codes and accumulators at the *end* of the bitstream and **decoding strictly backwards from the end of the stream to the beginning**, forcing the decoder to allocate and buffer the entire image's decoded symbols before reconstructing sample 0. LPCodec should preserve forward streaming and table-free simplicity; sub-1-bit/sample regions in scientific arrays come predominantly from `NaN`/`nodata` spans or constant blocks, which are better handled directly via mask run-lengths or constant/all-zero block modes.
- **Block OLS vs. Sign-LMS:** CCSDS adapts predictor weights sample-by-sample via sign-LMS (zero header bits for weights, but sequential per-sample feedback dependency in both encoder and decoder). Furthermore, CCSDS has no `nodata` concept: transitions into and out of fill values (e.g., `-9999` or `0` swath borders) inject huge prediction errors that corrupt both the LMS weights and the adaptive entropy accumulators across valid scene boundaries. Block-level OLS over valid-only tuples avoids both the inner-loop feedback dependency and boundary weight corruption.

---

## 3. `NaN` / `nodata` Handling: Latent Prediction & Identification

### 3.1 Open-Loop Prediction Through `nodata` ("Shadow State")

To preserve sharp predictions on valid samples immediately *after* a `nodata` gap while guaranteeing exact `nodata` output everywhere input was `nodata`, separate:
1. **The decoded output** (emitting `nodata` / `NaN` at masked positions), and
2. **A latent ("shadow") predictor state** that continues running recursively through masked positions with zero innovation (`residual = 0`).

Under a linear state-space / AR model, advancing the predictor with zero innovation is the exact open-loop Kalman / MMSE state propagation ($x_{t+1 \mid t} = G x_{t \mid t}$ when Kalman gain $K_t = 0$).

### 3.2 Predictor & Fixed-Point Subtleties Across Gaps

1. **Avoiding the "re-entry velocity shock" after a gap:**
   - Suppose a delta-domain predictor coasts across a gap of $G > 0$ missing samples with latent level $\tilde{s}$, and valid data resumes at step $t$ with $s[t]$, followed by $s[t + 1]$.
   - The level correction $\delta_{\text{jump}} = s[t] \ominus \tilde{s}[t - 1]$ is the **accumulated drift over $G + 1$ steps**, *not* the 1-step velocity $s[t] - s[t - 1]$.
   - Storing $\delta_{\text{jump}}$ directly into the lag-1 delta register `dm1` causes `predict` at $t + 1$ to multiply the $(G + 1)$-step jump by $c_1$, creating a large artificial residual spike on the second valid sample after every gap.
   - **Mitigation:** When exiting a gap ($G > 0$), reconstruct the level losslessly via $s[t] = \tilde{s}[t - 1] \oplus (\hat{\delta} \oplus r)$, but update the lag-1 velocity state `dm1` conservatively (e.g., keeping the 1-step predicted velocity $\hat{\delta}$ or scaling the innovation by $`1 / (G + 1)`$).

2. **Causal Kalman back-smoothing on the 2nd valid sample after a gap (for non-delta AR(2)):**
   - For a zero-mean AR(2) process $r_t = c_1 r_{t-1} + c_2 r_{t-2} + w_t$ where $r_{t-1}$ was `nodata` (predicted as $\hat{r}_{t-1}$) and $r_t$ is valid with innovation $v_t = r_t - \hat{r}_t$:
   - Naive free-running predicts $r_{t+1}$ from $`[r_t, \hat{r}_{t-1}]`$, leaving the missing slot at its pre-observation prior $`\hat{r}_{t-1}`$.
   - Exact AR(2) Kalman filtering (`K * v_t` on the unmeasured lag, cf. `hamk-uas/dlm-js`) causally updates the missing lag before predicting $r_{t+1}$:
     - After a 1-sample gap ($G = 1$): $`\tilde{r}_{t-1} \leftarrow \hat{r}_{t-1} + \frac{c_1}{1 + c_1^2}\, v_t`$.
     - After a long gap ($G \gg 1$): prior covariance approaches stationary AR(2) covariance with lag-1 correlation $\rho_1 = \frac{c_1}{1 - c_2}$, giving $`\tilde{r}_{t-1} \leftarrow \rho_1 r_t`$ and $`\hat{r}_{t+1} = c_1 r_t + c_2 \rho_1 r_t = \frac{c_1}{1 - c_2} r_t`$ — automatically switching to the exact 1-lag AR(1) predictor for the single step after re-entry, then resuming full AR(2) at $t + 2$. Both factors depend only on $(c_1, c_2)$ and require zero bitstream bits.

3. **Strict discrete-time pole stability & rounding deadbands during long free-runs:**
   - Pole reciprocation in `double` (`stabilize2ndOrderPredictor`) enforces $|p_i| \le 1$ *before* rounding to fixed-point integers (`COEF_DIVISOR = 16`). Rounding can land *on* or *outside* the discrete stability triangle $|c_2| < D,\ c_1 \pm c_2 < D$ (e.g. $p_0 = 1, p_1 = -1/32$ gives $c_1 = 0.96875, c_2 = 0.03125$, which rounds in Q4 to `c1 = 16, c2 = 1` with $c_1 + c_2 = 17 > 16$, growing exponentially!). Even $c_1 + c_2 = 16$ acts as a unit root in deltas, ramping $\tilde{s}$ linearly across gaps. Quantized `(c1, c2)` should be clamped strictly inside the integer stability triangle.
   - Symmetric `+ (1 << (SHIFT - 1)) >> SHIFT` rounding creates small non-zero limit cycles (e.g., `(1 * 8 + 8) >> 4 == 1` forever for $c_1 = 0.5$), drifting $\tilde{s}$ indefinitely during long gaps. Rounding free-run predictions toward zero (and saturating $\tilde{s}$ rather than wrapping on `nodata` steps, while keeping wrapping $\oplus / \ominus$ on valid steps) guarantees the latent delta/residual state decays to exact `(0, 0)` within a small bounded number of steps — after which arbitrarily long `nodata` runs become $O(1)$ state no-ops.

### 3.3 AR Model Identification with Missing Data

- **PSD trap with pairwise available-case covariances:** Do **not** estimate Toeplitz/autocovariance entries over *different* subsets of valid pairs ($`\hat{r}_k = \frac{1}{N_k}\sum y_t y_{t-k}`$), and do **not** apply full-column sliding-window endpoint shortcuts (`x1x1 = x0x0 - d[0]^2 + d[limit]^2`) when `nodata` gaps exist inside the sequence. Pairwise available-case covariance matrices can violate Cauchy–Schwarz and lose positive semi-definiteness when missingness correlates with signal amplitude (e.g., `[10, 10, NaN, 0, NaN, 0, NaN, 0]` has $\hat{r}_0 = 40 < \hat{r}_1 = 100 \implies \det < 0$ and $\hat{c}_1 = 2.5$).
- **Complete-tuple outer-product Gram matrix:** Accumulate $`\mathbf{G} = \sum_{t \in \mathcal{T}_{\text{complete}}} \mathbf{u}_t \mathbf{u}_t^\top`$ and $`\mathbf{b} = \sum_{t \in \mathcal{T}_{\text{complete}}} \mathbf{u}_t y_t`$ strictly over indices $t$ where **all** regressors in $\mathbf{u}_t$ and target $y_t$ are valid (from contiguous valid steps). $\mathbf{G}$ is a sum of outer products and therefore **guaranteed symmetric PSD** for any mask pattern (optionally adding a tiny ridge $\lambda \mathbf{I}$ when valid tuple counts are very small).
- **OLS vs. iterative Kalman MLE / EM:** For noiseless observations ($V^2 = 0$), the exact Kalman Gaussian innovation log-likelihood inside contiguous valid runs is **identical** to complete-tuple OLS; Kalman MLE/EM differs only at gap-bridging transitions, which are rare in contiguous masks (swath wedges, clouds) and carry negligible Fisher information across wide gaps. Iterative MLE/EM is unwarranted for encoding; at most, if heavily speckled dropout (>50% isolated missing pixels) starves complete triples, simple 1-step linear interpolation across 1–2-sample gaps prior to Gram accumulation recovers lag-2 support cheaply.

### 3.4 Efficient `nodata` Mask Representation

- Preserving an uncompressed `MODE_RAW` fallback guarantees a strict upper bound on compressed size even for adversarial checkerboard `nodata` masks.
- In `MODE_LP`, separating validity from the valid-only residual stream avoids reserving/shifting residual `0` and costs **1 bit per block** (`has_nodata = 0`) when no `nodata` is present, and a tiny constant header when `all_nodata = 1` (e.g., empty tiles outside a sensor swath).
- For partial `nodata` blocks, run-length coding of the binary mask (coding $L - 1 \ge 0$ with an unsigned subexponential code of optimal $k_{\text{run}}$, optionally choosing between direct raster RLC and previous-row/slice XOR RLC) compresses contiguous swaths and clouds to negligible bitrates while enabling fast inner loops whenever `runRemaining >= fiberLength`.
- **Floating-point `NaN` semantics:** IEEE 754 floats admit multiple `NaN` bit patterns (quiet vs. signaling, sign, payload). Decide explicitly whether the codec canonicalizes all `NaN`s to quiet `NaN` (standard for Zarr v3 `fill_value: "NaN"` scientific arrays, allowing a pure 1-bit validity mask) or offers an exact bit-pattern mode (recording non-canonical `NaN` payloads or treating non-canonical `NaN`s separately).

---

## 4. Unified Multi-Dimensional (ND) Architecture & Sub-Chunking

### 4.1 Zarr Chunks vs. L1-Sized ND Sub-Chunks

Zarr chunks are sized for storage/network I/O (often $1\text{–}64\text{ MB}$), over which a single stationary predictor and single entropy parameter $k$ underperform on heterogeneous scenes. Partitioning each Zarr chunk into smaller ND rectangular **sub-chunks** (e.g., $2\text{–}32\text{ KB}$, fitting comfortably in L1 cache) gives:
- Local spatial/temporal/spectral adaptivity of LP coefficients and $k$ without sample-by-sample LMS dependencies;
- Independent sub-chunks for SIMD/multithreaded encode & decode within a Zarr chunk;
- Cache-resident striding in **any** axis permutation $(\pi_0, \dots, \pi_{n-1})$ inside a sub-chunk without main-memory transpose/TLB penalties.

Configuration naturally splits across two levels:
- **Zarr codec config / Zarr-chunk header ("file level"):** `ndim`, `dtype`, `nodata` configuration, sub-chunk block shape, axis modes, and default `dim_order` (plus sub-chunk compressed byte lengths if parallel/partial sub-chunk decoding is desired).
- **Sub-chunk header:** `mode` (`ALL_NODATA` / `RAW` / `LP`), validity mask (if partial `nodata`), LP coefficients, and subexponential $k$ parameter(s). *(If per-subchunk adaptive axis ordering is ever desired, a permutation of $`n`$ axes takes only $`\lceil \log_2(n!) \rceil`$ bits: 1 bit in 2D, 3 bits in 3D, 5 bits in 4D — though a fixed dataset/Zarr-level `dim_order` is typically sufficient.)*

### 4.2 Sequential Dimension Cascade ("Predicting Residuals of Previous Dimensions")

Processing an $n$-D sub-chunk as a cascade of 1D passes along ordered axes $\pi_0 \to \pi_1 \to \dots \to \pi_{n-1}$ — where Pass $d$ predicts along axis $\pi_d$ the residuals emitted by Pass $d - 1$ — has three major mathematical advantages:
1. **Implicit $3^n - 1$ causal neighborhood from $2n$ parameters:** Cascading $(1 - c_{1,0} z_0^{-1} - c_{2,0} z_0^{-2})(1 - c_{1,1} z_1^{-1} - c_{2,1} z_1^{-2})\cdots$ automatically generates diagonal/mixed taps (such as $+c_{1,0} c_{1,1} z_0^{-1} z_1^{-1}$, i.e., $NW$ in 2D and $3 \times 3 \times 3$ in 3D).
2. **Guaranteed $n$-D stability & $2 \times 2$ normal equations:** General non-separable multidimensional IIR filters lack a simple pole-reciprocation theorem. Factoring into 1D causal AR(2) passes means **every axis** uses the exact same $2 \times 2$ normal equations and 2-pole `stabilize2ndOrderPredictor`, guaranteeing $n$-D BIBO stability for arbitrary dimensionality $n$.
3. **Recursive compression of boundary anchors:** In small ND sub-chunks (e.g., $16^3$), leaving Pass 0's anchor/warmup face uncompressed would waste $1/16\text{–}3/16$ of the block. Passing Pass 0's $(n-1)$-D anchor face through Passes $1 \dots n-1$ recursively compresses every face and edge, leaving **at most one unpredicted scalar corner** per sub-chunk.

### 4.3 Critical Rule: Differentiate (Delta) at Most *Once* Along Each Path

- **Pass 0 (and undifferentiated anchor slices)** operate on raw signal levels $s$, which carry DC offsets and low-frequency trends; anchor + first-order delta $(1 - z^{-1})$ is strongly beneficial there.
- **Residual body in Passes $d \ge 1$** is *already* differentiated once along an earlier axis and is therefore already zero-mean. Applying unconditional fixed deltas $(1 - z_d^{-1})$ again on subsequent axes amplifies uncorrelated sensor read-noise variance by $2\times$ per axis ($2^n\times$ across $n$ axes) whenever residual correlation along axis $\pi_d$ is $< 0.5$, and a 2-tap FIR-on-deltas predictor cannot fully invert a forced unit zero.
- **Clean in-place geometry:** In the original 2D prototype, separating the per-column anchor $s[0, c]$ from the pure deltas $x[k, c] = (s[k+1, c] - s[k, c]) \bmod 2^{16}$ already made the LP strictly DC-invariant. Extending that cleanly to $n$-D: apply **Anchor + Delta + AR(2)** only on the undifferentiated anchor subspace ($n$-D $\to (n-1)$-D $\to \dots \to 0$-D scalar corner), and **pure AR(2) without delta** (initialized from zero history `(0, 0)` at index `0`, needing zero warmup split so even short axes $D_d = 2, 3$ work) on the already-differentiated residual body — or control subsequent deltas via a 1-bit per-axis `use_delta` toggle. *(Even in Pass 0, `x[0, c]` and `x[1, c]` are already zero-mean deltas rather than raw levels like `s[0, c]`; predicting them from zero initial delta history `(0, 0)` lets them be coded as ordinary residuals with $`k`$ rather than hardcoded $`k = 14`$, and reduces minimum LP axis length from $`4`$ to $`2`$.)*

### 4.4 Shadow Residuals & Axis Ordering with `nodata`

In a multi-pass cascade, once the validity mask $`M[\mathbf{i}] \in \{0, 1\}`$ is known to both encoder and decoder:
- Each 1D pass emits residuals only at $M = 1$ and advances its 1D predictor state across $M = 0$ using zero innovation ($\tilde{r}^{(d-1)} = \hat{r}^{(d-1)}$). Decoding inverts Passes $n - 1 \to 0$ in reverse order, reproducing identical shadow predictions at $M = 0$.
- In Pass 0 (delta pass), projecting each fiber's *first valid sample* $s[i_{\text{first}}, \dots]$ into the $(n-1)$-D anchor slice aligns swath-entry values across adjacent fibers even when a swath or cloud boundary cuts diagonally across the grid.
- Because Pass $d$ completes over the sub-chunk before Pass $d + 1$ runs, placing **long, smooth spatial/temporal axes first** allows spatial neighbors within the same channel to bridge isolated single-channel dropouts, whereas for **all-channel `nodata`** (clouds, swath edges), re-entry jumps align at the exact same spatial coordinate across channels and cancel in a trailing channel pass.

### 4.5 Homogeneous Axes vs. Heterogeneous ("Channel") Axes

Treating all dimensions identically works directly when an axis is **homogeneous and dense** (spatial $z, y, x$, uniform time $t$, or $100+$ narrow hyperspectral bands): sharing one `(c1, c2)` and one $k$ across all fibers of that axis maximizes OLS sample count and minimizes header bits.

A **few-band multispectral or multi-variable** axis ($C \approx 2\text{–}13$, e.g., `[Blue, Green, Red, NIR]`) differs in two ways:
1. **Index non-stationarity:** Cross-band gain (e.g., `Green <- Blue` vs. `NIR <- Red` across the vegetation red edge) and residual dynamic range ($k_c$) vary substantially from band to band.
2. **Short length / independent variables:** Small $C$ offers few lags along $c$, and physically unrelated variables belong in separate Zarr arrays or sub-chunks of size `1` along that axis.

A unified ND engine can accommodate both cleanly by supporting two per-axis parameter modes (configured in Zarr options or selected automatically for short axes):
- **Homogeneous axis mode:** shared `(c1, c2)` and shared $k$ across the sub-chunk.
- **Per-slice ("channel") axis mode** (typically placed last in `dim_order`): per-slice cross-step gain `d0[c]` ($c \ge 1$, no forced unit delta) and per-slice entropy parameter `k[c]` (and optionally per-slice spatial coefficients).

---

## 5. Generalizing Across Integer & Floating-Point Dtypes

### 5.1 Arbitrary-Width Integers (`u8/i8`, `u16/i16`, `u32/i32`, `u64/i64`)

- **Unsigned vs. signed integers:** First-order wrapping differences $(s[k+1] - s[k]) \bmod 2^W$ are identical for unsigned `uW` and two's-complement `iW`. Unsigned `uW` can also be mapped isometrically to `iW` on entry/exit by XORing the sign bit `1 << (W - 1)`.
- **OLS accumulator & bitstream width scaling:**
  - In the original 16-bit prototype, OLS correlation sums (`x0x0 += xj0 * xj0`) used `int64_t`, which is exact for $W \le 16$ ($2^{30} \cdot N \ll 2^{63}$) but overflows on a single sample for $`W \in \{32, 64\}`$. Accumulate in `i128` or `f64` for $W = 32$, and `f64` for $W = 64$.
  - For $`W \in \{32, 64\}`$, worst-case subexponential codeword length $2W - k - 1$ can exceed a single 64-bit bit-buffer refill at small $k$ (up to $63$ bits for $W = 32$, $127$ bits for $W = 64$). Emitting/reading the unary prefix separately from the $(d - 1)$-bit binary suffix supports all $W \le 64$ and $k \ge 0$ with standard 64-bit integer operations.

### 5.2 Floating-Point (`f32`, `f64`): Bit-Exact vs. Bounded-Error Targets

Floating-point prediction must never execute hardware floating-point arithmetic inside the predictor/reconstruction loop (FMA contraction, rounding modes, subnormal flushing, and `NaN` propagation would break cross-platform `decode(encode(x))` determinism). Both **bit-exact** (`decode(encode(x)).to_bits() == x.to_bits()`) and **bounded-error** ("lossless up to rounding") targets are very reasonably achievable by mapping floats into deterministic integer pipelines, and it is worth evaluating both empirically because their compression ratios differ sharply depending on how the floats were generated:

| Aspect | Bit-Exact Lossless (`to_bits()` exact) | Bounded-Error: Relative (`keepbits` / ULP) | Bounded-Error: Absolute ($\pm \Delta / 2$ scale) |
| :--- | :--- | :--- | :--- |
| **Reconstruction guarantee** | Exact IEEE 754 bit identity on all inputs | $`\lvert \hat{x} - x \rvert \le 2^{-p-1}\lvert x \rvert`$ (`NaN`/`±Inf` exact) | $`\lvert \hat{x} - x \rvert \le \Delta / 2 + \frac{1}{2}\text{ULP}`$ |
| **User configuration** | Zero parameters needed | Precision `keepbits` $p$ | Step size $\Delta$ (or sensor scale) |
| **Un-groomed float data** (e.g. `dn * 1e-4f`, `f64` casts) | Capped by pseudo-random LSB rounding dust (~12–20 bpp on `f32`, ~36–48 bpp on `f64`) | Strips noisy LSBs; typically $2\text{–}8\times$ smaller than bit-exact | Strips noisy LSBs; typically $2\text{–}8\times$ smaller than bit-exact |
| **Bit-groomed / binary-scaled floats** | Matches bounded-error **if** trailing zero mantissa bits are stripped per sub-chunk | Identical to bit-exact after mantissa rounding | Slightly higher or comparable |
| **Behavior across `0.0` & exponents** | Needs dead-zone squeeze or emulated linear $\hat{b}$ (see below) | Same as bit-exact | Smooth linear arithmetic everywhere |
| **Formal verification target** | Exact bitvector identity `decode(encode(b)) == b` | Exact bitvector identity on rounded bits | Exact integer codec + error bound |

### 5.3 Making Bit-Exact Floating-Point Work Well

Bit-exact `f32`/`f64` compression is surprisingly clean if three specific IEEE 754 phenomena are addressed:

1. **Bijective integer ordering + `NaN` / `±Inf` handling:**
   - The branchless sign-magnitude $\leftrightarrow$ two's-complement involution `b ^ (((b as iW >> (W - 1)) as uW) >> 1)` is a self-inverse bijection on **all** $2^W$ IEEE 754 bit patterns matching `totalOrder` (`-0.0` maps to `-1`, `+0.0` maps to `0`, and within each binary exponent $[2^e, 2^{e+1})$ the mapping is **exact linear fixed-point**, while across octaves it approximates $2^M \log_2 |x|$).
   - Standard canonical quiet `NaN`s (and optionally `±Inf` if treated as nodata/special) can use the 1-bit `nodata` mask when `all_nans_canonical = 1` (1 header bit); if a sub-chunk contains non-canonical `NaN` payloads/signs or `±Inf`, either record those raw words in a small side stream (`all_nans_canonical = 0`) or let `MODE_RAW` handle rare pathological blocks — preserving strict `to_bits()` identity across all $2^W$ inputs.

2. **Stripping common trailing mantissa zeros (`tz`) per sub-chunk:**
   - Many scientific Zarr pipelines pre-filter floats with `BitRound` (zeroing the bottom `tz` mantissa bits), or store integers/fixed-point values promoted to `f32`/`f64`.
   - **Pitfall:** If `tz`-zeroed floats are mapped to integers and fed directly into Q4 LP, `(c1 * u[k-1] + ...) >> 4` introduces non-zero bits into the bottom `tz` bit positions of $\hat{u}$, filling the residual's bottom `tz` bits with rounding noise and wasting `tz` bits/sample!
   - **Fix:** Compute `tz = min trailing_zeros(b & mag_mask)` over valid finite samples in the sub-chunk (5 header bits for `f32`, 6 bits for `f64`), right-shift `(b & mag_mask) >> tz` *before* sign-mapping and LP (reducing effective word width to $W - \text{tz}$), and shift left `<< tz` before restoring the sign bit on decode (`-0.0` vs. `+0.0` remains lossless).
   - **Bonus:** With `tz` stripping built into the bit-exact engine, **relative-error bounded compression (`keepbits`) reduces to rounding mantissas to `keepbits` on input and calling the exact same bit-exact encoder**.

3. **Taming the zero-crossing exponent chasm (and octave kinks):**
   - For positive-only physical fields spanning a few octaves (e.g., Kelvin temperature `250..310 K`, pressure `950..1040 hPa`, radiance), almost all samples sit inside 1–2 binary exponents where `totalOrder` integer space is already linear.
   - **Pitfall on signed fields:** For fields that cross zero (e.g., wind components `-0.01f -> +0.01f`), raw `totalOrder` places ~120 octaves of unused tiny/subnormal exponents between `-0.01f` and `+0.01f` ($\approx 2 \times 10^9$ integer codes in `f32`), creating a 31-bit cliff on every zero crossing!
   - **Two clean remedies (both 100% bit-exact):**
     - *Sub-chunk $`E_{\min}`$ dead-zone squeeze:* Record the minimum non-zero biased exponent $E_{\min}$ present in the sub-chunk (8 bits for `f32`, 11 bits for `f64`) and bijectively subtract the unused `[0, E_min)` exponent range from non-zero magnitudes before sign-mapping, collapsing the empty chasm around zero.
     - *Integer-emulated linear prediction $`\hat{b}`$:* Convert causal neighbor float bits into software fixed-point integers (using integer shifts relative to the local exponent — zero FPU instructions), evaluate the linear predictor in true physical linear space, convert the predicted value back to its nearest IEEE 754 bit pattern $\hat{b}$ in integer code, and emit the wrapping residual in compact `mapped(b) - mapped(b_hat)` ULP-index space — eliminating $2\times$ octave-boundary slope kinks as well.

### 5.4 Uniform Absolute Bounded-Error Mode ($\pm \Delta / 2$)

When un-groomed `f32`/`f64` arrays contain decimal scaling noise (e.g., `int16` sensor values multiplied by `0.0001`) and a physical error tolerance $\Delta$ is known (similar to Zarr's `FixedScaleOffset` / quantization codecs), quantizing finite values to integers $q = \mathrm{round}((x - x_0) / \Delta)$ feeds directly into the **exact integer ND codec** with zero exponent kinks and zero-crossing cliffs, often yielding $2\text{–}8\times$ higher compression than bit-exact float coding while remaining lossless up to the rounding step $\Delta$. Comparing:
1. **Bit-exact float** (with `tz` stripping and zero-chasm handling),
2. **Relative mantissa-bounded float** (`BitRound` + bit-exact float), and
3. **Uniform scale-quantized float** ($\Delta \to$ integer LPCodec)

on the [scripts/download_samples.py](./scripts/download_samples.py) benchmark suite (which specifically includes `BitRound`-groomed `cmip6_ocean_thetao_bitround_4d`, zero-crossing `noaa_ssh_sla_3d` / `cris_fs_swir_4d`, positive `cris_fs_lwir_4d`, and 8-decade `cloudnet_lidar_beta_2d`) is a high-value experiment before freezing the float modes.

---

## 6. Rust Implementation & Formal Verification Architecture

Two verified DEFLATE implementations provide complementary blueprints for implementing and formally verifying LPCodec in Rust:
- **[`verilith-zlib`](https://docs.rs/verilith-zlib/latest/verilith_zlib/)** (Rust + [Verus](https://github.com/verus-lang/verus) / Z3 SMT): demonstrates how to ship an ordinary, fast, dependency-free stable-Rust crate (`edition = "2024"`) where all `spec fn`, `proof fn`, `Ghost<...>`, `requires`/`ensures`, and loop `invariant`/`decreases` annotations are **erased at compile time** under normal `cargo build` and checked in CI via `cargo verus verify`.
- **[`kim-em/lean-zip`](https://github.com/kim-em/lean-zip)** (Lean 4): demonstrates *"the proof is the ratchet"* — proving round-trip correctness against a clean reference specification first, proving fast bit-packed/table-driven code observationally equivalent to the reference, and using the unbroken round-trip theorem as a hard CI gate so agents can aggressively optimize ratio and throughput against benchmarks ([scripts/download_samples.py](./scripts/download_samples.py)) without risking silent data corruption.

### 6.1 Why Verus (Unbounded Deductive Verification) Fits Better Than Kani or FFI

- **Native Rust for `zarrs`:** Unlike verifying in Lean 4 and bridging via C FFI + runtime, a Verus-verified crate compiles directly with stable `rustc` into `zarrs` with zero FFI glue and zero runtime dependencies.
- **Unbounded arrays & dimensions:** Bounded model checkers (e.g., Kani) unwind loops to a fixed small bound and struggle past tiny `4×3` arrays. Verus proves loop invariants inductively over **arbitrary** `ndim`, **arbitrary** chunk/sub-chunk shapes, and **arbitrary** `&[u8]` / `&[T]` lengths, while still discharging fixed-width bit-twiddling (`u8`/`u16`/`u32`/`u64` shifts, masks, wrapping arithmetic, and IEEE 754 `totalOrder` bijections) automatically via Z3's bitvector solver (`by (bit_vector)`).

### 6.2 Five Architectural Patterns Worth Adopting

1. **Decompressor-defined specification (`spec.rs` as the sole format authority):**
   - Following `verilith-zlib/src/spec.rs`, specify **only decompression** as pure, total mathematical functions over `Seq<u8>` (returning `Option<Array>`). Never put encoder heuristics into the trusted specification.
   - Prove two theorems against that single `spec_decode`:
     - **Decoder soundness, completeness & safety:** `exec_decode(bytes, max_elems)` never panics, overflows, or reads out of bounds on *any* untrusted `&[u8]`, enforces `max_elems` before allocating (preventing `ALL_NODATA` / RLC zip-bombs), and returns `Ok(arr)` iff `spec_decode(bytes) == Some(arr)`.
     - **Encoder round-trip:** for every input array `x`, `spec_decode(exec_encode(x)@) == Some(x@)`. Composing both gives `exec_decode(exec_encode(x)) == Ok(x)` with a minimal, auditable Trusted Computing Base (TCB).

2. **Never verify floating-point heuristics — isolate OLS as an untrusted oracle + verified integer clamp:**
   - Just as `verilith-zlib` does not prove optimality of its LZ77 hash chains or `huff_lens` tree heuristic (instead validating outputs before emission), LPCodec's `f64` Gram accumulation, $2 \times 2$ / $3 \times 3$ linear solves, `stabilize2ndOrderPredictor` (`sqrt`), and `bestExpGolombLikeParameter` **only choose header parameters** `(c1, c2, d0, k)`.
   - Isolate parameter estimation in unverified Rust (`#[verifier::external_body]`), and pass its output through a **verified integer sanitizer** that clamps `k` into `k_min..=W-1` and `(c1, c2, d0)` into both the encodable range and the discrete Q4 stability triangle. This eliminates **all** floating-point reasoning from the formal proof while guaranteeing that even singular/NaN OLS edge cases cannot violate `decode(encode(x)) == x`.

3. **Shared deterministic `PredictorState` + group tautology (`(u ⊖ û) ⊕ û == u`):**
   - Share one integer `PredictorState` transition module between encoder and decoder (`predict(&self) -> Word`, `on_valid(&mut self, u, pred)`, `on_nodata(&mut self)`).
   - Because `(u.wrapping_sub(pred)).wrapping_add(pred) == u` is an immediate `by (bit_vector)` identity for all `u, pred`, inductive state equality (`state_dec == state_enc`) holds across arbitrary causal histories, saturated predictions, `nodata` gap damping, and multi-pass ND cascades.
   - Keep optional **bounded-error float modes** (`keepbits` mantissa rounding or uniform $\Delta$ quantization) factored cleanly as a pre-/post-quantizer outside the verified bit-exact core `decode(encode(q)) == q` (optionally proving the per-element quantization error bound separately).

4. **Ghost bit-sequence `BitWriter` (`Ghost<Seq<bool>>`) & LSB-first / 64-bit word I/O:**
   - Following `verilith-zlib/src/bitwriter.rs`, maintain `w: Ghost<Seq<bool>>` on `BitWriter` with an invariant tying the 64-bit accumulator `acc` (`nacc < 8`) and `Vec<u8>` buffer to `w`. Every `put64(v, n)` simply appends `bits_of(v, n)` in ghost state, so subexponential prefix-freeness (`decode_bits(w0 + encode_bits(r, k) + tail) == (r, len)`) is proved purely on bit sequences and bridged to bytes once at byte-alignment (`lemma_written`).
   - *(Format note: before freezing the Rust bitstream, consider LSB-first bit packing with unaligned little-endian `u64` refills/appends — or MSB-first `u64::from_be_bytes` with an 8-byte spare buffer tail — so 64-bit refills/writes compile to a handful of instructions on little-endian CPUs.)*

5. **Verified fallback combinator (`try_lp` + `emit_raw`) & 25-line parallel TCB (`par::run`):**
   - Following `verilith-zlib`'s `try_dynamic` / `emit_stored` and `lean-zip`'s `inflate_pickSmaller`, prove `emit_all_nodata`, `emit_lp`, and `emit_raw` independently round-trip. Have the top-level sub-chunk encoder run `emit_lp` and, if its output byte length exceeds `emit_raw`, emit `MODE_RAW` instead — proving both `decode(encode(x)) == x` and the strict `max_encoded_bytes` bound without needing to verify the encoder's bit-count estimator.
   - Because ND sub-chunks inside a Zarr chunk are **completely independent** (even simpler than `verilith-zlib/src/par.rs`, which had to carry 32 KiB preset dictionaries across chunks), multithreaded Zarr chunk compression and decompression only need `par.rs`'s ~25-line safe-Rust `std::thread::scope` dispatcher in the TCB (falling back serially if any slot is `None`, and producing **byte-identical** output regardless of thread count).

---

## 7. Repository & Release Architecture: Research Ablations vs. Verified Production Codec

Keeping reproducible experiments alongside a fast, formally verified production codec requires separating **format-level ablation knobs** from **production v1 code**:

### 7.1 Post-Freeze Workspace Layout (`LPCodec1`)

- `crates/lpcodec` (`publish = true`, zero external dependencies): Implements **only** the frozen v1 bitstream (`LPCodec1`, [docs/lpcodec1_spec.md](./docs/lpcodec1_spec.md)) and Verus proofs (`3,243 verified, 0 errors`, [docs/verification.md](./docs/verification.md)). Hardcodes winning format constants (`k_min = 0`, Q4 LP coefficients, `ZeroReset` gaps, `Subexp`/`Rice+Esc16` hybrid, `SC_TAG_DITHERED`) so hot loops have zero ablation branches and the verified Trusted Computing Base (TCB) stays minimal. Retains only **format-compatible encoder heuristics** (effort presets selecting `GreedyCorr`, `GreedyForward`, or `Exhaustive` ordering, correlation-aware sub-chunk sizing, optional axis flattening, heteroscedastic per-subchunk `max_error` / `sigma` maps, and zero-drift `0xA6` inner-lattice transcoding `reencode_preserving_dither`) — all targeting the exact same verified decoder.
- `crates/lpcodec-zarrs` (`publish = true`): Thin Zarr v3 / `zarrs` `ArrayToBytes` + `ArrayPartialDecoderTraits` adapter (`"lpcodec"`).
- `crates/lpcodec-py` (`publish = false` in Cargo / Python wheel via `maturin`): Zero-`unsafe` PyO3 (`abi3-py311`) bindings for NumPy, `numcodecs` (`"lpcodec"`), and Zarr-Python v3.
- `crates/lpcodec-wasm` (`publish = false` in Cargo / npm `.tgz` tarball): Zero-dependency WebAssembly (`wasm32-unknown-unknown`) bindings and `zarrita` Zarr v3 browser codec with HTTP range-request sub-chunk partial reads.
- `crates/lpcodec-lab` (`publish = false`): Snapshot of the parameterized `LPCodec0` research engine preserving every historical ablation knob (`coef_shift`, `k_min`, `ShadowMode`, `MaskCoding`, `DeltaPolicy`, `ChannelMode`, experimental float/flattening modes) and serving as the sandbox for future v2 research without touching `lpcodec`'s TCB.
- `crates/lpcodec-bench` (`publish = false`): Depends on both `lpcodec` and `lpcodec-lab` plus external baselines (`zstd`, `pco`), supporting `--mode prod` (verified `LPCodec1` ratio & throughput), `--mode release-summary` (Markdown table for GitHub Releases), `--mode profile` (fast `LPCodec1`-only Default encode/decode for Callgrind/disassembly), and `--mode efforts|baselines|order|flatten|ablations|kalman|gap-passes|headers|entropy|pairs|partition|pareto|tolerance|dither|dither-rng|complex|signmag`.
- `crates/lpcodec-cli` & `crates/lpcodec-capi`: Zero-`unsafe`, zero-dependency standalone `lpcodec` CLI and panic-safe C99/C++11 C-ABI (`liblpcodec` + `include/lpcodec.h`) backed by the verified Rust core.
- `docs/experiments/`: Checked-in Markdown/JSON summaries of key ablation runs tagged with git SHA and [scripts/sample_checksums.json](./scripts/sample_checksums.json) hashes for permanent reproducibility.

See the [development benchmark snapshot](./README.md#development-corpus-snapshot-40-arrays-228-mib-including-bounded-error--complex) for current throughput and byte-for-byte comparisons across efforts and thread counts, and [docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md) §1 for the `main` (`LPCodec1`) vs. dedicated `lpcodec2` (`b"LPCodecD"` $\to$ `b"LPCodec2"`) branch, CI, and blank-page documentation plan.

### 7.2 CI & GitHub Releases

- **PR CI ([.github/workflows/ci.yml](./.github/workflows/ci.yml)):** Run `scripts/check_release_versions.py`, `cargo verus verify` (on `crates/lpcodec`), `cargo test --workspace --locked`, `cargo clippy` (`lpcodec-zarrs`, `lpcodec-cli`, `lpcodec-capi`, & `lpcodec-py`), `cargo package` verification, and Python/Zarr v3 interop `pytest`.
- **Tagged GitHub Releases (`v*`, [.github/workflows/release.yml](./.github/workflows/release.yml)):**
  1. Gate release builds on version synchronization (`scripts/check_release_versions.py`), the full test suite, and `cargo verus verify`.
  2. Cross-compile and attach prebuilt release artifacts (`lpcodec` CLI binary + `liblpcodec` C-ABI library & `lpcodec.h` for Linux/macOS/Windows, plus `cp311-abi3` Python wheels & `sdist`) with `SHA256SUMS.txt`.
  3. Render the held-out benchmark summary table directly from checked-in [heldout_results.json](./docs/experiments/heldout_results.json) in the GitHub Release notes (no external dataset downloads during CI/release).
  4. Publish only production crates (`lpcodec`, `lpcodec-zarrs`) to crates.io (and wheels/`sdist` to PyPI when Trusted Publishing is enabled); keep `lpcodec-lab` and `lpcodec-bench` as `publish = false`.

---

## 8. Audit & Empirical Findings on the `LPCodec0` Rust Prototype

Corpus-wide runs of [crates/lpcodec](./crates/lpcodec) across all 30 datasets (162.5 MB, 1D–5D, 100% bit-exact verified) progressed from `2.10x` weighted / `2.51x` geomean to **`2.21x` weighted / `2.79x` geomean** (vs. `1.93x` / `2.36x` for Pcodec level 8, `1.76x` / `2.09x` for ByteShuffle+Zstd3, `1.67x` / `1.93x` for 8 KiB MSB BitShuffle+Zstd3, and `1.52x` / `1.85x` for raw Zstd3; single-threaded `24.4` MB/s encode, `93.4` MB/s decode; full tables archived in [docs/experiments/lpcodec0_pre_freeze.md](./docs/experiments/lpcodec0_pre_freeze.md)).

### 8.1 Bugs, Untrusted-Input Safety & Verus-Readiness Gaps

1. **Zero-dimension stride overflow & tile-allocation DoS on untrusted headers — ✅ fixed in `LPCodec0`:**
   - `dtype::checked_num_elements` short-circuits any zero dimension immediately; `encode_array` and `decode_array` short-circuit `num_elems == 0` before computing strides; and `SubchunkGrid` steps ND tiles lazily with clamped `sc_shape[d] = sc_shape[d].max(1).min(shape[d])` (no eager tile `Vec` allocation). Covered by regression tests in `crates/lpcodec/tests/roundtrip.rs`.
2. **`BitRound` exponent overflow near `MAX` finite floats (`float_map::bitround_raw`) — ✅ fixed in `LPCodec0`:**
   - Finite mantissa-rounding carries that reach `exp == exp_mask` are clamped back to the maximum rounded finite bit pattern (never promoting finite values to `±Inf`).
3. **`DeltaPolicy::Auto` anchor mis-pricing & `SC_MODE_CONSTANT` in bounded-error modes — ✅ fixed in `LPCodec0`:**
   - `DeltaPolicy::Auto` estimates `next_u`'s future bit cost after first-order differentiation along Pass `p + 1`, and `SC_MODE_CONSTANT` checks post-mapped valid values so flat `BitRound` / `UniformQuant` blocks emit constant headers.
4. **Verus-readiness idioms & FPU-free TCB — ✅ completed in `LPCodec1`:**
   - Non-recursive `nbits > 56` splits (`write_bits_le56` / `read_bits_le56`), explicit `while` loops with verified `decreases` across all core decode/encode paths, and 100% FPU-free verified integer/float accuracy bounds and parameter converters (`3,243 verified, 0 errors`; see [docs/verification.md](./docs/verification.md)).

### 8.2 Algorithmic & Format Ablations on Corpus Outliers

1. **Bit-exact, FPU-free decimal / scale-factor float sub-mode (`FloatMode::TotalOrderDecimal`) — ✅ implemented & validated:**
   - Implemented pure-integer `float_map::soft_ieee_mul_i64` (exact IEEE 754 round-to-nearest-even in `u64`/`u128`, verified bit-for-bit against hardware `f32`/`f64` across 64,016 test pairs) with `totalOrder` ULP residual coding (0 ULP bits when `all_ulp_zero = true`).
   - **Critical detection guard:** Require `>= 90%` exact `0`-ULP probe hits and strict width reduction vs. `TotalOrderTz` (`q_bits + 6 < w - tz`); without this, coarse `f32` ULPs (`~1.2e-7` near `1.0`) or `BitRound`-groomed floats (`tz = 12`) false-trigger `DecimalScale` and pay extra ULP bits.
   - **Result:** Lifts `noaa_ssh_sla_3d` (`float64`, `1e-4` scale) from `1.32x` $\to$ **`7.71x`** (+30% over Pcodec-8's `5.92x`, 100% bit-exact, zero FPU) with zero regression on non-decimal float arrays (`cmip6_ocean_thetao_bitround_4d` `11.05x`, `tessera_scales_3d` `1.43x`, `cris_fs_lwir_4d` `1.69x`).
2. **Robust correlation-aware sub-chunk shaping (`SubchunkPolicy::CorrelationAware`) — ✅ implemented & validated:**
   - Replaced Pearson `probe_axis_correlations` with a robust 60th-percentile / MAD lag-1 ratio estimator ($`\hat{\rho}_d = 1 - \frac{1}{2}(\Delta_{0.6}/\text{MAD})^2`$) immune to unmasked cloud dates and sharp absorption lines, shrinking uncorrelated axes ($\lvert\rho_d\rvert < 0.15$) toward `1` while keeping high-$`\rho`$ axes longer and protecting short correlated channel axes ($\le 8$, $\lvert\rho_d\rvert \ge 0.20$).
   - **Result:** Lifts `openneuro_fmri_bold_4d` (14.5 MB) `2.60x` $\to$ **`2.77x`**, `cris_fs_lwir_4d` `1.69x` $\to$ **`1.73x`**, `goes18_abi_radm_4d` `3.23x` $\to$ **`3.30x`**, and `cloudnet_lidar_beta_2d` `5.33x` $\to$ **`5.46x`**.
3. **Table-free sparse-zero & dominant-background coding (`sparse_zero`, `dominant_bg`) — ✅ implemented & validated:**
   - Per-layer `sparse_zero` reuses `mask.rs` (`Rlc` / `XorRlc`) + `best_signed_subexp_k` + bijective `v > 0 -> v - 1` shift (plus a 2-bit all-zero layer shortcut); sub-chunk `dominant_bg` uses $O(n)$, $O(1)$-memory Boyer-Moore majority vote to pre-mask $`>50\%`$ background values before LP, preventing LP ringing across `0 -> core` boundaries.
   - **Result:** Lifts `goes18_abi_rrqpe_3d` (`69%` exact `0`) from `2.29x` $\to$ **`3.63x`** (beating ByteShuffle+Zstd `3.46x` and Pcodec-8 `3.56x`) and `hls_s30_fmask_3d` from `4.91x` $\to$ **`10.25x`** (`0.78` bits/element — breaking the 1 bit/sample floor without V2V tables).
4. **Extended delta-coded per-slice $k$ (`FirstAxis` & `LastAxis`, `MAX_PER_SLICE_K = 256`) — ✅ implemented & validated:**
   - Allowing per-slice `k[c]` on either the layer's trailing axis (`LastAxis`) or leading axis (`FirstAxis`) up to 256 slices — with `k[c] - k[c - 1]` delta-coded via `subexp(k = 1)` — captures heterogeneous variance along spectral/vertical/range-gate axes placed first by `GreedyForward` without inflating header overhead.
   - **Result:** Lifts `tropomi_co_ak_3d` `2.65x` $\to$ **`2.76x`**, `aviris_cuprite_3d` `2.23x` $\to$ **`2.30x`**, `jason3_waveforms_2d` `2.06x` $\to$ **`2.14x`**, and `sentinel2_l2a_4d` `1.92x` $\to$ **`1.94x`**.
5. **Header entropy-coding audit (`lpcodec-bench --mode headers`) — ✅ verified tight:**
   - Across all 30 datasets (162.5 MB uncompressed, ~71.7 MB compressed), **all non-payload headers combined total `101.85 KB` (`0.14%` of compressed size)** at `sc = 16384` (Chunk `1.1 KB`, Mode/Bg `3.0 KB`, Float `3.5 KB`, Corner `10.7 KB`, delta-coded `KHdr` `41.8 KB`, subexp `Pass` coefs `44.0 KB`), and only `0.46%` even at `4×` smaller `sc = 4096`. Further header entropy coding (e.g., varint chunk shapes or biased Q4 tables) would save $`< 0.03\%`$ while complicating `spec.rs` and Verus proofs; the main `LPCodec1` header simplification is simply dropping `LPCodec0`'s 17 research-flag bits.
6. **Benchmark harness fidelity (`lpcodec-bench/src/baselines.rs`) — ✅ fixed:**
   - Updated `bit_shuffle` to standard Blosc/Zarr 8 KiB-blocked MSB-first bitplanes and added round-trip-verified `bit_unshuffle` to decode timing.

### 8.3 Pre-Freeze Simplifications Confirmed by Ablation Data

- **`coef_shift = Q4` (`COEF_DIVISOR = 16`) is now the default** and consistently outperforms `Q5`, `Q6`, and `Q8` (`2.189x` / `2.762x` vs. `2.186x` / `2.756x` at `Q8`) while keeping fixed-point products narrower and coefficient headers smaller.
- **`ShadowMode::ZeroReset` is now the default**: across all 18 `nodata` datasets it matches or outperforms `FreeRunDamped` and `FreeRunKalman` on 17/18 arrays (`hls_s30_fmask_3d` `10.13x` vs `10.05x`, `cmip6_ocean_thetao_bitround_4d` `11.05x`, `hls_s30_sits_clear_4d` `3.61x` vs `3.60x`) while eliminating `i128` divisions in `DeltaAr2State` / `Ar2State` and lifting aggregate decode throughput from `84.1` $\to$ `91.1 MB/s`.

### 8.4 Kalman Filter Track — Closed for `LPCodec1` (Reproducible in `LPCodec0` / `lpcodec-lab`)

Both Kalman state-space extensions were implemented, bit-exact verified across all 30 datasets (162.5 MB), and evaluated via `lpcodec-bench --mode ablations` and `lpcodec-bench --mode kalman` (preserved in `LPCodec0` / future `lpcodec-lab` for tech-report reproducibility):

1. **Missing-data / gap Kalman (`ShadowMode`, `--mode gap-passes`, [docs/experiments/gap_propagation_passes.md](./docs/experiments/gap_propagation_passes.md)):**
   - Open-loop state propagation ($K_t = 0$) through `nodata` gaps, gap-scaled delta re-entry damping (`residual / (gap + 1)`), and closed-form causal AR(2) Kalman back-smoothing on `Ar2State` (`gap == 1` and stationary $\rho_1 = c_1 / (D - c_2)$ for `gap >= 2`), plus pass-decoupled `DeltaOnlyFreeRun`, `ResidualOnlyFreeRun`, `ResidualOnlyKalman`, `ResidualOnlyHoldReentry`, and `ShortGapKalman` (`gap <= 2`).
   - **Outcome:** On real archive `nodata` masks, decoupling passes reveals opposite signs (`DeltaOnlyFreeRun` `+0.045%` worse from boundary slope overshoot vs. non-differenced `ResidualOnlyKalman` **`-0.013%` better**, up to `-0.39%` on `tropomi_co_ak_3d`), confirming `ZeroReset` (`+8%` faster decode, zero `i128` divisions) for frozen `LPCodec1`. Conversely, on interior 1–2 pixel speckled dropouts (`5%–30%`), `FreeRunKalman` and `ShortGapKalman` save **`-0.7%` to `-7.3%`** across 18/18 cases (`-6.52%` for `ShortGapKalman` vs. `-6.38%` `BothKlm` on mixed bathymetry + 5% speckle).
2. **Steady-state Kalman / ARMA(2,$`q`$) innovation feedback for observation noise ($V > 0$, `KalmanMaMode::Ma1` / `Ma2`):**
   - Exact algebraic equivalence in fixed-point integer arithmetic: adding moving-average innovation feedback $\theta_1 r_{t-1} + \theta_2 r_{t-2}$ (clamped strictly inside the invertibility triangle via `predictor::sanitize_ma2`) encompasses exact **Local-Level Kalman** (random walk + white noise, $c_1 = c_2 = 0, \theta_1 = -(1 - K)D$), **Local-Linear-Trend Kalman** (IMA(2,2)), and general **AR(2) + white noise** (ARMA(2,2)) while preserving exact `(u ⊖ û) ⊕ û == u` reversibility.
   - Fitted via Hannan–Rissanen (Levinson–Durbin AR(8) innovation proxy) + 3 damped Gauss–Newton iterations with MA-filtered sensitivities (`ols::fit_arma2_fibers`) plus a 7-point Local-Level Kalman gain grid, accepting MA terms only when exact encoded bits (including header bits) beat pure AR(2). Verified on synthetic noisy random walks (`steady_state_kalman_arma_beats_ar2_on_noisy_random_walk`).
   - **Outcome on the 30-dataset corpus (162.5 MB):**
     - `AR2(Q4)` baseline: `2.196x` weighted / `2.774x` geomean (`24.1` enc / `89.9` dec MB/s).
     - `MA1(Q4)`: `2.206x` weighted (**`-0.48%` bytes**) / `2.793x` geomean (`8.1` enc / `87.2` dec MB/s). Zero regressions across all 30 arrays; clearest gains where i.i.d. quantization/thermal noise sits on a smooth field (`hls_s30_fmask_3d` `-8.21%`, `cmip6_ocean_thetao_bitround_4d` `-1.87%`, `aviris_cuprite_3d` `-1.56%`, `openneuro_mri_t1w_3d` `-1.49%`, `openneuro_fmri_bold_4d` `-1.03%`, `goes18_abi_radm_4d` `-0.86%`, `janelia_fibsem_3d` `-0.72%`), negligible on noisy SAR (`sentinel1_rtc_4d` `-0.07%`) and confocal (`cells3d_confocal_4d` `-0.30%`).
     - `MA2(Q4)`: `2.206x` weighted (**`0.00%`** incremental gain over `MA1(Q4)`). `MA1(Q6)`: `2.204x` (slightly worse than `Q4`).
   - **Decision:** Close the Kalman track for `LPCodec1`. Because the multi-dimensional cascade already exploits neighboring axes and Q4 AR(2) on deltas captures most short-lag spectral roll-off, `-0.48%` total size savings does not justify the `3×` encoder slowdown and extra wire/inner-loop state in `LPCodec1`. Keep `LPCodec1` on pure Q4 `AR(2)` + `ZeroReset`, and retain `KalmanMaMode` + `--mode kalman` in `LPCodec0` / `lpcodec-lab` for reproducibility and tech-report evaluation.

### 8.5 Entropy Coder Ablation (`lpcodec-bench --mode entropy`, 58.1M Residuals Across 30 Datasets)

Evaluated 7 entropy coders and information-theoretic bounds on the **exact** residual groups produced by LPCodec across all 30 datasets (162.5 MB) in `crates/lpcodec-lab/src/entropy_eval.rs`:

| Entropy Coder | Weighted Ratio | Geomean Ratio | Bytes vs. `Subexp` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Teuhola `EG(k)` (zig-zag) | `2.182x` | `2.764x` | `+1.39%` | Strictly worse than `Subexp` on 27/30 datasets |
| Howard–Vitter `Subexp(k)` | `2.212x` | `2.795x` | `0.00%` | Wins by `2–5%` over Rice on heavy-tailed/spiky arrays (`fmask`, `waveforms`, `rrqpe`, `wb2`) |
| Bit-depth Canonical Huffman (`DHuff`) | `2.219x` | `2.810x` | `-0.29%` | Includes compact table header; barely beats `Subexp` |
| `Rice(k)+Esc` (`cap = 32`) | `2.225x` | `2.796x` | `-0.57%` | Wins by `1.5–2.9%` on Gaussian/Laplacian sensor noise (`fMRI`, `MRI`, `EM`, `AVIRIS`, `GOES`, `TESSERA`) |
| `Golomb(m)+Esc` | `2.231x` | `2.807x` | `-0.85%` | Requires per-symbol integer division `z / m` |
| **1-bit `Subexp` / `Rice+Esc` hybrid** | **`2.237x`** | **`2.825x`** | **`-1.11%`** | **Table-free, division-free, beats both `Subexp` and `Rice+Esc` on 30/30 datasets** |
| 1-bit `Subexp` / `Golomb+Esc` hybrid | `2.240x` | `2.829x` | `-1.24%` | Only `-0.13%` over `Subexp`/`Rice+Esc` at division cost |
| `DepthH0` (tANS-on-depths bound, 0 hdr) | `2.251x` | `2.871x` | `-1.74%` | Zero-overhead theoretical limit of bit-depth + raw-suffix coders |

*(Note: naive plug-in `FullH0` over small float32 groups suffers severe finite-sample bias when $`M \ll 2^{24}`$; on well-sampled integer datasets such as `janelia_fibsem_3d`, `tessera_embeddings_4d`, `openneuro_fmri_bold_4d`, `openneuro_mri_t1w_3d`, `goes18_abi_radm_4d`, and `cmip6_bitround`, the 1-bit `Subexp`/`Rice+Esc` hybrid sits within `0.07–0.25` bits/sample of theoretical zero-order Shannon entropy $`H_0`$.)*

- **Decision:** Adopted the **1-bit per-layer `Subexp(k)` / `Rice(k)+Esc` (`RICE_ESCAPE_CAP = 16 = 2^4`) hybrid** in `LPCodec1` (`crates/lpcodec`). Because `q = z >> k < 16` depends **solely on the top 4 bits** of `z` (leading `1` + 3-bit mantissa) and `signed_bit_depth(x) == unsigned_bit_depth(zigzag(x))`, a single floating-point-binned `(exponent, 3-bit mantissa)` histogram (`DualEntropyHist`: 48 bins for 8-bit, 112 for 16-bit, 240 for 32-bit, 496 for 64-bit, bounded by `max_bin`) yields **100% exact global optimal `k` for both `Subexp(k)` and `Rice(k)+Esc` in a single sample pass** (`O(max_d)` solve, zero second scan). Verified across all 30 datasets (162.5 MB, 100% bit-exact): lifts `LPCodec1` to **`2.24x` weighted / `2.83x` geomean** (`2.33x` / `2.82x` on the 27 Pco-shared datasets, `jason3_altitude_1d` `13.09x`, 30/30 equal or better than `LPCodec0`, zero lookup tables, zero divisions) while lifting throughput to **`25.8–28.3` enc / `105.7` dec MB/s** (`+8%` faster decode than `Subexp`-only!).

### 8.6 Pair-Coding & Partitioned-$`k`$ (`TileK`) Ablations — Closed for `LPCodec1` (Archived in `lpcodec-lab` & Pareto Plots)

1. **Pairwise entropy coding of adjacent residuals (`--mode pairs`, synthetic Gaussian/Laplace + 58.1M corpus residuals):**
   - Pure marginal discretization savings over `LPCodec1` are small on typical continuous-scale scientific residuals ($\sigma \ge 2$): table-free half-bit pair-packed Rice saves `-0.16%`, $L_1$-diamond pair-sum Rice `-0.07%`, Morton 2D `Subexp` `-0.00%`, and even a zero-header 2D pair Huffman trained on $P(q_0)P(q_1)$ saves only `-0.63%` (`-0.25%` beyond 1D `Q1D_Huff`). Only sub-1-bit regimes ($\sigma \le 0.7$) show large pair gains, where `sparse_zero` RLC already covers sparse layers.
   - Adjacent-pair mutual information (`Q2D_Joint - Q1D_H0 = -0.91%`, Miller–Madow bias-corrected) reflects local variance clustering rather than marginal discretization.
2. **Partitioned-$`k`$ / ND `TileK(64)` (`--mode partition`, `--mode pareto`, `docs/images/pareto/*.png`):**
   - Evaluated 1D flat `BlockK` (`-0.16%`), slice-nested `BlockK` (`-0.30%`), and ND spatial sub-sub-tiles `TileK(64)` (`-0.45%` weighted, `2.237x -> 2.246x`, `2.826x -> 2.848x`, up to `-4.2%` on patchy scenes like `jason3_waveforms_2d` and `goes18_abi_rrqpe_3d`) alongside an end-to-end 32-point Pareto sweep ([pareto_results.json](./docs/experiments/pareto_results.json), [scripts/plot_pareto.py](./scripts/plot_pareto.py)).
   - **Decision:** Dropped `TileK(64)` from draft `LPCodecD` (retained in `lpcodec-lab` `--mode partition` and Pareto archive for tech-report comparison). Keeping `LPCodecD` on `Single`/`FirstAxis`/`LastAxis` preserves strictly contiguous inner decode loops, faster single-threaded throughput (`28.3` enc / `104.8` dec MB/s at `Fast`, `25.8` enc / `105.7` dec MB/s at `Default`, `15.8` enc / `105.7` dec MB/s at `Best`), and a smaller Verus proof surface.

### 8.7 Frozen Format (`LPCodec1`), Byte-Aligned Sub-Chunk Directory & `F16`/`BF16`

- **Format freeze (`b"LPCodec1"`):** Following complete Verus formal verification (`1,963` verified items at the initial format freeze, 100% public-API Verus coverage; current baseline `3,243 verified, 0 errors`) and bidirectional Rust `zarrs` $\leftrightarrow$ Python `zarr` v3 / `numcodecs` integration, the working `LPCodecD` draft was audited and frozen as **`LPCodec1`** ([docs/lpcodec1_spec.md](./docs/lpcodec1_spec.md), magic `b"LPCodec1"`, Zarr v3 & `numcodecs` identifier `"lpcodec"`, URI alias `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`, clean break from pre-freeze `LPCodecD`). **Do not alter the `LPCodec1` wire format**; all subsequent encoder and throughput work must remain strictly compatible with the frozen `LPCodec1` specification and golden fixtures.
- **Byte-aligned sub-chunks & compact length directory (`num_subchunks > 1`):** Each sub-chunk is now encoded as an isolated byte-aligned slice indexed by a `u16`/`u32` LE length directory (1-bit `sc_len_u32` flag in chunk header; 0 directory bytes when `num_subchunks == 1`), with exact byte-level `SC_MODE_RAW` fallback (`<= 1 + N * (W/8)` bytes). Overhead is `< 0.01%` while single-threaded throughput actually rose to **`26.5` enc / `106.0` dec MB/s** (`2.24x` wgt / `2.83x` geo), unlocking multithreaded `par::run`, Zarr `decode_partial`, and modular Verus `spec_decode_subchunk`.
- **`F16` (`dtype_id = 10`) & `BF16` (`dtype_id = 11`):** Pure-integer, FPU-free decoder support added across `dtype.rs`, `float_map.rs`, and `quant.rs`, exhaustively verified 100% bit-exact across **all 65,536 `F16` and all 65,536 `BF16` bit patterns** (`f16_and_bf16_exhaustive_all_65536_bit_patterns_and_directory_safety`).
- **Native FPU-free `Tolerance` (`Lossless`, `Absolute`, `Relative`) & `int_step`:** Added 1-bit `has_int_step` + optional unsigned subexp `int_step - 2` on integer `SC_MODE_LP` sub-chunks (`int_step = 2 * floor(max_error) + 1`, pure-integer `int_quant_inverse`, `0 -> 0` exact) and routed float `Tolerance::Absolute` through existing FPU-free `DecimalScale` (`scale + ulp(max_abs_x) <= 2 * max_error`, zero finite midpoint cracks) and `Tolerance::Relative` through subnormal-safe `bitround_raw` + `tz` (`eps_max(p) = 1 / (2^(p+1) + 1)` down to `keepbits = 0`). Full 30-dataset calibration table, verified RMSEs, and throughputs are archived in [docs/experiments/lpcodecd_tolerance.md](./docs/experiments/lpcodecd_tolerance.md) (`--mode tolerance`, 162.5 MB, every element within bound + bit-exact `nodata`/`NaN`/`±Inf`): **`2.24x` wgt / `2.83x` geo (`Lossless`) $\to$ `4.54x` / `6.34x` at `0.5σ` (`2.03x` smaller, `95.6 MB/s` dec) $\to$ `5.74x` / `7.70x` at `1.0σ` (`2.57x` smaller, `95.0 MB/s` dec)** — e.g., `noaa_ssh_sla_3d` `7.82x -> 18.45x / 23.64x`, `cris_fs_swir_4d` `1.36x -> 8.80x / 11.70x`, `jason3_range_ocean_1d` `2.47x -> 6.75x / 7.93x`, `cloudnet_lidar_beta_2d` `5.48x -> 17.80x / 24.21x`.

### 8.8 Complex SAR/MRI Dissection & `SignSplitCenteredMag` (`crates/lpcodec` & `lpcodec-lab`, `--mode complex`, `--mode signmag`)

- **Why `PcoInt` and `PcoSpl` beat `TotalOrderTzSqueeze` on lossless zero-mean complex data (and why tANS on bit-depths is not the fix):**
  - Inspecting `Pcodec-8` `ChunkMeta` shows `pco` uses `Mode::Classic` + **`DeltaEncoding::NoOp`** (zero prediction) on `umbra_sar_slc_2d` (`1.185x`) and `mri_kspace_complex_3d` (`1.143x`), saturating the i.i.d. `(sign, exp)` + raw-mantissa Shannon bound (`26.963 b/c = 1.187x` and `56.008 b/c = 1.143x`) with ~32 arbitrary-`lower` interval bins.
  - Under signed IEEE 754 `totalOrder`, exponential ULP shrinkage near `0.0` ($\mathrm{ULP}(x) \propto |x|$) transforms any smooth zero-mean density $p(x)$ into a **hollow, bimodal** ULP-index distribution $P(u) = p(x(u))\mathrm{ULP}(x(u)) \propto |x|p(x)$ that vanishes at $u = 0$ and peaks at $\pm(e_{\text{typ}} - e_{\min})2^M$. Even replacing `Subexp/Rice16` with an **ideal 0-header tANS coder over bit-depths (`DepthH0`)** only lifts `1.096x -> 1.137x` (`umbra`) and `1.101x -> 1.122x` (`mri_kspace`), still losing `~1.1 b/c` because zero-anchored power-of-2 buckets emit wide $(d-1)$-bit suffixes across the empty crater.
- **`SignSplitCenteredMag` — promoted & Verus-verified in `crates/lpcodec` (`1,646` verified items at milestone promotion, prefix `11` in `FloatTransformMeta`):**
  - Prefix-codes float metadata (`0` = `TotalOrderTzSqueeze`, `10` = `DecimalScale`, `11` = `SignSplitCenteredMag`), emits `float_signs` via `mask.rs` (`Raw` `1.000 b/c` on random signs, `Rlc`/`XorRlc` on coherent sign domains), and centers shifted unsigned magnitudes around their $O(N)$ median `mag_ref` (`wrap_sub(mag_s, mag_ref, W - 1 - tz)`), performing monotone probability rearrangement around $|x| \approx \sigma$ while letting the unchanged ND AR(2) cascade predict the smooth log-magnitude envelope across phase rotations (100% FPU-free, branchless `wrap_add` inverse proved via `lemma_sign_mag_elem_roundtrip` across `F16`/`BF16`/`F32`/`F64`, zero lookup tables).
  - **Complex corpus (`28.00 MiB`, `(..., 2)` zero-copy adapter, 100% bit-exact verified in `crates/lpcodec`):** `umbra_sar_slc_2d` **`1.192x`** (vs `PcoInt` `1.185x`), `mri_kspace_complex_3d` **`1.147x`** (vs `PcoInt` `1.143x`), and `openneuro_mri_t2star_complex_3d` **`1.303x`** (vs `PcoInt` `1.241x`, `PcoSpl` `1.296x`) — **`1.227x` (`1.23x`) weighted** at `31.5 MB/s` enc / `161.5 MB/s` dec, beating both `PcoInt` (`1.196x`) and `PcoSpl` (`1.221x`) on **all 3/3 datasets** and beating the i.i.d. marginal bound on SAR & k-space.
  - **30-dataset non-complex corpus (`162.5 MB`, 100% bit-exact verified in `crates/lpcodec`):** **zero regressions on 30/30 datasets**, lifting production `LPCodecD` to **`2.25x` weighted / `2.84x` geomean** (`wb2_ifs_ens_5d` `1.25x -> 1.28x`, `cris_fs_swir_4d` `1.35x -> 1.37x`). Full derivations and tables are archived in [docs/experiments/complex_adapter_baselines.md](./docs/experiments/complex_adapter_baselines.md).

### 8.9 Astrophysics Modality Expansion (`--domain astrophysics`, 7 Arrays, `47.4 MB`)

- Added 6 public observatory groups (`7` arrays: `ligo_gw150914_strain_1d`, `wmap_cmb_healpix_1d`, `chime_frb_waterfall_2d`, `jwst_smacs0723_nircam_3d`, `jwst_stephans_quintet_ifu_3d`, `sdo_hmi_bvec_4d`, and `alma_antennae_vis_4d`) to [scripts/download_samples.py](./scripts/download_samples.py) (bringing the full development corpus to **40 arrays / `228.1 MiB`** across 6 domains, with zero overlap with held-out benchmark suites).
- **Zero-tuning validation of `LPCodecD`:**
  - **6 scalar astrophysics arrays (`38.1 MB`, `--mode prod --domain astrophysics`):** `LPCodecD` achieves **`1.61x` weighted / `1.63x` geomean** at `41.4` enc / `193.2 MB/s` dec — beating `Pcodec-8` (`1.57x` / `1.59x`), `ByteShuffle+Zstd3` (`1.53x` / `1.55x`), and `Zstd3` (`1.41x` / `1.40x`), with `SignSplitCenteredMag` automatically lifting `wmap_cmb_healpix_1d` (`1.12x -> 1.21x`), `sdo_hmi_bvec_4d` (`1.28x -> 1.39x`), and `chime_frb_waterfall_2d` (`2.50x -> 2.61x`). Across all 36 scalar datasets (`200.6 MB`), `LPCodecD` reaches **`2.09x` weighted / `2.59x` geomean** (vs. `Pcodec-8` `1.84x` / `2.20x`).
  - **4D `XRADIO` MSv4 ALMA visibilities (`alma_antennae_vis_4d`, `8.82 MiB` `complex64`, `34.9% NaN`):** `LPCodecD` achieves **`1.83x`** (`165.2 MB/s` dec) vs. `PcoInt` / `PcoSpl` `1.75x` (`+4.4%`), lifting the 4-dataset complex corpus (`36.82 MiB`) to **`1.33x` weighted** (beating `PcoInt` `1.295x` and `PcoSpl` `1.316x` on all 4/4 datasets).
  - **`fpack`-style calibrated noise-floor `Tolerance` (`--mode tolerance --domain astrophysics`):** `1.61x` (`Lossless`) $\to$ **`10.08x` weighted / `11.50x` geomean at `0.5σ` (`6.27x` smaller!)** $\to$ **`12.43x` / `14.55x` at `1.0σ`**, lifting the 36-dataset corpus to **`5.10x` / `6.99x` at `0.5σ`** and **`6.44x` / `8.55x` at `1.0σ`** ([docs/experiments/lpcodecd_tolerance.md](./docs/experiments/lpcodecd_tolerance.md)).

### 8.10 Subtractive Dithering, CBRNG Selection & Boundary Audit (`--mode dither`, `--mode dither-rng`)

- Studied pseudorandom subtractive RPDF dithering ($q_i = \mathrm{round}((x_i + U_i)/\Delta)$, $\hat{x}_i = q_i\Delta - U_i$) across synthetic analytical fields and all 36 scalar datasets (`200.6 MB`, [docs/experiments/subtractive_dithering.md](./docs/experiments/subtractive_dithering.md)):
  - **Analytical benefits:** Decouples **all** error moments using single RPDF (Schuchman 1964) with **zero MSE penalty** ($\Delta^2/12$, vs. $3\times$ MSE / $+4.77\text{ dB}$ for non-subtractive TPDF) and **zero loosening of pointwise `max_error`** ($|\hat{x}_i - x_i| \le \Delta/2$ holds deterministically for *every* $U_i$, enabling PRNG-agnostic Verus soundness proofs and FPU-free reconstruction via branchless `dither_int_mulhi64` on odd `int_step = 2k+1` and single-round `soft_ieee_mul_i64((q_i << (B+1)) - u_i, scale_sub_bits)`). Eliminates temporal/spatial error autocorrelation and zero-gradient terracing in smooth model/sky fields (e.g. CMIP6 abyssal ocean `AC1(t)` `+0.090 -> -0.002` at `0.5σ`, `+0.153 -> +0.002` at `1.0σ`, `+0.454 -> -0.002` and `77.2% -> 0.02%` terracing with `2.6×` lower basin-mean heat-content error at `0.01 K`; `tropomi_co_qa_2d` `AC1` `+0.578 -> +0.003`).
  - **CBRNG & parallel key/counter splitting (`--mode dither-rng`, `crates/lpcodec/src/dither.rs`):** Unkeyed 64-bit bijections (`SplitMix64`) share a single $2^{64}$ cycle with a `22.1%` sub-chunk window-overlap birthday probability at `1 TB`. **`Threefry-4x32-12`** (Salmon et al. SC 2011; Random123 KAT-verified, pure 32-bit ARX, **zero multiplications**) reaches **`2.39 GSmp/s` scalar (`2.93 GSmp/s` `x8` SIMD)** in the 16-bit `--mode dither-rng` benchmark with `0` intra-chunk collisions, `< 2^-69` cross-chunk collision at `1 PB`, bit-exact intra-subchunk thread/SIMD slicing, and zero post-selection bias under `Effort::Best`. In frozen `LPCodec1` ([docs/lpcodec1_spec.md](./docs/lpcodec1_spec.md) §8), `SC_TAG_DITHERED` (`0xA6`) stores a derived 128-bit `sc_key = derive_subchunk_key(chunk_key, tile_id)` in the 36-byte dithered sub-chunk header (0 bytes overhead on undithered chunks/sub-chunks) and evaluates `Threefry-4x32-12(sc_key, [blk_lo, blk_hi, 0, 0])` over **unpermuted** local index `blk = i_local >> 1` (`2` 64-bit words $r_i$ per block). Default Zarr `encode` mixes OS CSPRNG + atomic chunk nonce (never content-hash `H(bytes)` alone, which locks identical chunks at `corr = +1.0000`).
  - **Chunk & sub-chunk boundary audit & rate cost:** Outer pre-quantization has **zero predictor boundary seams** (the ND cascade is lossless on $q$), but auditing all 36 datasets uncovered 4 quantizer seams, all resolved in production `crates/lpcodec` (`1,795` verified items at milestone promotion): (1) data-independent `(dtype, max_error)` `scale_bits` + passthrough/`ulp_errs` outlier fixup eliminates bright-star sky-RMSE halos (`2.55× -> 1.00×`, `Seam BGER = 3.439 -> 1.006`); (2) `SC_TAG_DITHERED` (`0xA6`) subtracts `Threefry-4x32-12` $U_i$ across constant-$`q`$ tiles and encodes dithered `eff_raw_orig` on tiny remainder raw-fallback tiles; (3) `SUBTRACTIVE_DITHER_2` zero-preservation is a stateless chunk-wide predicate (`preserve_zero_in_lossy`); and (4) `DitherMode::Auto` mixes OS CSPRNG + atomic chunk nonce while `derive_chunk_key(dataset_seed, chunk_coords)` provides deterministic coordinate-based Zarr chunk seeding. Also added Verus-verified `±Inf` isolation under `FloatNaN` (plus `!all_ulp_zero` / `pt_words` under `None`), `LosslessUnsignedZero` / `RelativeUnsignedZero` / `preserve_signed_zero`, `exact_special_bits`, and Cauchy/unit-sphere outlier-robust OLS across `lpcodec`, `lpcodec-zarrs`, and `lpcodec-py`. Across all 36 scalar datasets, `SubDith-2` adds only **`+0.49%` bytes at `0.5σ` (`5.10x -> 5.08x`)** and **`+1.52%` bytes at `1.0σ` (`6.44x -> 6.35x`, `+0.23%` with `Pass0EMA`)**.

### 8.11 `LPCodec2` Predictor Startup, Division-Free Step-Down LUTs & Candidate Ablations (`--mode lp2`)

- Audited `LPCodec1`'s 0-lag/1-lag predictor startup and post-`nodata` recovery across all 40 development arrays (`228.1 MiB`), sub-chunk scales (`16,384`, `2,048`, `512`), and speckled dropouts ([docs/experiments/lp2_startup_and_candidates.md](./docs/experiments/lp2_startup_and_candidates.md)); see **[docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md)** for the consolidated `LPCodec2` architectural blueprint (using `b"LPCodecD"` for development streams, chunk-global parallel `Threefry` dither addressing, separable single-code mixed-precision escape coding, quantization-aware subtractive dithering, `IntMult`, `Multi-Center + Residual`, and ruled-out negative results):
  - **Triple spectral equivalence & separability:** Both Itakura–Saito spectral matching ($\min \int |A_1/A_2|^2 d\omega$) and unweighted $L^2$ log-magnitude frequency-response matching ($\min \int (\log|H_1|-\log|H_2|)^2 d\omega$) equal the exact Levinson–Durbin step-down $a_1^* = \frac{c_1}{16 - c_2}$, which separates as $c_1 \cdot \frac{16}{16 - c_2}$ (`c2 == 15 => c1 == 0`).
  - **Division-free tiny LUTs match/beat exact division:** Across all scales (`-0.044%` / `28W-6L` at `16K`, `-0.081%` / `31W-3L` at `2K`, `-0.114%` fixed-order / `-0.361%` dynamic-order at `512`), a **31-byte `[u8; 31]` 1D `c2`-reciprocal LUT** (`(c1 * R[c2+15] + 16) >> 5`), a **16-byte `[u8; 16]` 4-bit-`c2` LUT**, and an **8-byte `u64` register constant** (`0x994d_3323_1c17_1411`, `0` RAM loads, `0` divisions) match or slightly beat exact division (`round(16*c1/(16-c2))`) at **0 header bits** and **0 decode slowdown** (plus a `128 B` sign-folded Q3 2D nibble LUT with `0` multiplies and `0` divisions). Global `Q3` AR(2) (`coef_shift = 3`) regresses, `WarmupMarginK` costs `-12%` decode speed for `-0.03%` bits, and unconditional `Explicit-1Lag-A1` (`1b+da1`) helps at `16K` (`-0.094%`) but loses at `sc = 512` (`9W-27L`) due to per-pass flag bits, whereas **`Palette` ($\le 16$-symbol Gray bitplane `MaskCoding`, `-18.2%` to `-30.0%` on `hls_s30_fmask_3d`)** and **1-bit per-`has_nodata`-tile `AdaptiveShortGap`** (`-0.020%` on real boundary `nodata` archives, `-0.4%` to `-7.2%` on speckled dropouts) compose cleanly.

---

## 9. Final Held-Out Evaluation Protocol (Strict Anti-Overfitting Rule)

The frozen `LPCodec1` held-out evaluation ([docs/experiments/heldout_evaluation.md](./docs/experiments/heldout_evaluation.md), `lpcodec_heldout_v1`) compared `LPCodec1` against **Zstd**, **Blosc2-Zstd** (byte/bit shuffle), **PCodec**, **ZFP**, **FLAC**, **CCSDS 123.0-B-2 Hybrid Entropy Coder**, and **PNG** on 16 unseen datasets drawn from publications and repositories for those codecs.

**Strict development rule for all agents (`LPCodec1` maintenance & `LPCodec2` research):**
- **For `LPCodec1` (`main`):** Never tune `LPCodec1` encoder heuristics against `lpcodec_heldout_v1`; keep all benchmarking and profiling strictly on the 40-array development corpus ([scripts/download_samples.py](./scripts/download_samples.py)).
- **For `LPCodec2` (dedicated `lpcodec2` branch — see [docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md)):** Because `lpcodec_heldout_v1` has now been inspected, treat `lpcodec_heldout_v1` strictly as historical v1 diagnostic context and **never** fetch, inspect, benchmark, or tune `b"LPCodecD"` / `LPCodec2` against either `lpcodec_heldout_v1` or any candidate datasets for the new **`lpcodec_heldout_v2`** suite prior to freezing `b"LPCodec2"`.
