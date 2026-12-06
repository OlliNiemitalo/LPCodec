# LPComp

> **Status: Experimental / Work in progress.** The compression method, encoded chunk format, and API are under active development and are not yet frozen. Data encoded with one revision may not decode with another.

LPComp is a lossless codec for C-contiguous `int16` array chunks of arbitrary 2D shape `(num_rows, num_cols)` (with 1D arrays as `num_cols = 1`, and interleaved multi-channel data as `num_cols = num_channels`). It encodes each chunk into a self-describing, variable-size byte buffer. It is derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac).

## Roadmap

- ✅ Lossless variable-size 2D `int16` C++ prototype with stabilized 2nd-order LP and cross-column prediction
- ⬜ Generalize the compression method to multi-dimensional integer and floating-point (lossless up to rounding) dtypes, including `NaN`/nodata handling
- ⬜ Port the codec to Rust
- ⬜ Formally verify lossless reversibility (`decode(encode(x)) == x`)
- ⬜ Package as a codec usable in [zarrs](https://github.com/zarrs/zarrs) (Zarr v3 / numcodecs)

## Compression Method

Each input chunk is a C-contiguous `int16` buffer of shape $(N, C) = (\text{num\_rows}, \text{num\_cols})$ with elements $s[i, c]$ for $0 \le i < N$, $0 \le c < C$ ($N, C \le 2^{32}-1$). Encoding runs in a single pass over the chunk:

1. **Anchor + first-order delta transform (along axis 0)**: Each column $c$ stores its initial anchor $s[0, c]$ separately from the LP and computes wrapping 16-bit first differences:
   - $x[k, c] = (s[k+1, c] - s[k, c]) \bmod 2^{16}$ for $0 \le k < N - 1$

2. **Chained 2nd-order linear prediction**:
   - Column $0$ is predicted independently from its two previous deltas along axis 0:
     $$\hat{x}[k, 0] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,0} x[k-1, 0] + c_{2,0} x[k-2, 0] + 8}{16} \right\rfloor\right)$$
   - Each subsequent column $c \ge 1$ is predicted from its two previous deltas along axis 0 and the current-row delta of column $c - 1$ (axis 1):
     $$\hat{x}[k, c] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,c} x[k-1, c] + c_{2,c} x[k-2, c] + d_{0,c} x[k, c-1] + 8}{16} \right\rfloor\right)$$
   - Correlation sums over $0 \le j < N - 3$ are accumulated in 64-bit integer arithmetic and the resulting $2 \times 2$ (column $0$) and $3 \times 3$ (columns $c \ge 1$) normal equations are solved in `double` precision.
   - Each recursive predictor pair $(c_{1,c}, c_{2,c})$ is stabilized by reciprocating any poles outside the unit circle (following [arXiv:2502.12300v1, Appendix A1](https://arxiv.org/html/2502.12300v1#A1)) before quantizing to Q4 fixed-point integers (`COEF_DIVISOR = 16`).

3. **Residual entropy coding**:
   - Wrapping 16-bit residuals $r[k, c] = (x[k, c] - \hat{x}[k, c]) \bmod 2^{16}$ ($2 \le k < N - 1$) are coded with a signed Exp-Golomb-like code parameterized by a per-column base bit depth $k_c \in \{7, \dots, 15\}$.
   - For each column, the exact bit-optimal $k_c$ is selected from its residual bit-depth histogram.
   - Per-column anchors ($s[0, c]$) and warmup deltas ($x[0, c], x[1, c]$) are coded with $k = 14$, and biased quantized coefficients ($c_{1,c} - 4$, $c_{2,c} + 8$, and $d_{0,c} - 8$ for $c \ge 1$) are coded with $k = 3$.

4. **Raw fallback**:
   - If the linear-prediction encoding is larger than uncompressed `int16` elements (or when $C = 0$ or $N \le 3$), the encoder emits the raw C-contiguous `int16` elements instead.
   - This guarantees a strict upper bound on encoded buffer size of $\lceil (65 + 16NC) / 8 \rceil = 9 + 2NC$ bytes.

Decoding reverses the bitstream, prediction, and cumulative delta sum in $O(C)$ working memory (independent of $N$).

## Derivation of Bit-Optimal $k$ Selection

Let $M = N - 3$ be the number of residuals in a column, and let $b \in \{k_{\min}, \dots, 16\}$ with $k_{\min} = 7$ be each residual's clamped signed bit depth (the smallest $b \ge k_{\min}$ such that the residual lies in $[-2^{b-1}, 2^{b-1}-1]$). Let $n_b$ be the histogram count of residuals with clamped bit depth $b$, so $\sum_{b=k_{\min}}^{16} n_b = M$.

For a base parameter $k \in \{k_{\min}, \dots, 15\}$, the Exp-Golomb-like code length $\ell(b, k)$ of a residual of bit depth $b$ is:

$$\ell(b, k) = \begin{cases} k + 1, & b \le k, \\ 2b - k, & k < b < 16, \\ 31 - k, & b = 16, \end{cases}$$

where the $b = 16$ case omits the terminating `0` bit of the unary prefix because 16 is the maximum bit depth. In particular, at $k = 15$, $\ell(b, 15) = 16$ for all $b$, giving total residual bits $B(15) = 16M$.

Stepping $k$ down by $1$ (from $k$ to $k - 1$, for $k \in \{k_{\min} + 1, \dots, 15\}$) changes the code length of each symbol by:

$$\ell(b, k - 1) - \ell(b, k) = \begin{cases} -1, & b < k, \\ 0, & b = k, \\ +1, & b > k. \end{cases}$$

Define the upper tail count $A_k = \sum_{b=k+1}^{16} n_b$ (the number of residuals with bit depth strictly greater than $k$), so $A_{k-1} = A_k + n_k$ and the number of residuals with $b < k$ is $M - A_{k-1}$. Summing the length change over all $M$ residuals yields the recurrence:

$$B(k - 1) - B(k) = A_k - (M - A_{k-1}) = A_k + A_{k-1} - M.$$

Because $n_b \ge 0$, the tail counts $A_k$ are monotonically non-decreasing as $k$ decreases, so the first difference $\Delta(k) = B(k - 1) - B(k)$ is itself monotonically non-decreasing:

$$\Delta(k - 1) - \Delta(k) = A_{k-2} - A_k = n_{k-1} + n_k \ge 0.$$

Thus $B(k)$ is discretely convex in $k$. Starting from $B(15) = 16M$ and $A_{15} = n_{16}$ and stepping $k$ downward via $B(k - 1) = B(k) + A_k + A_{k-1} - M$, the first $k$ where $B(k - 1) > B(k)$ (equivalently $A_k + A_{k-1} > M$) is guaranteed to be a global minimizer of $B(k)$, allowing immediate early termination in $O(16 - k_{\min})$ additions without multiplications (implemented in `bestExpGolombLikeParameter16`).

## Encoded Chunk Format

Bits are packed MSB-first into bytes, with zero-padding in any unused trailing bits of the final byte:

1. `num_rows` (32 bits, unsigned big-endian): chunk length $N$ along axis 0.
2. `num_cols` (32 bits, unsigned big-endian): chunk width / channel count $C$ along axis 1.
3. `mode` (1 bit):
   - `0` (`MODE_LP`):
     - For each column $c = 0, \dots, C-1$: anchor `s[0, c]` and warmup deltas `x[0, c]`, `x[1, c]` (Exp-Golomb-like, $k = 14$)
     - For each column $c = 0, \dots, C-1$:
       - Residual parameter $k_c \in \{7, \dots, 15\}$ (reverse-unary, 1–8 bits)
       - Coefficients `c1_c - 4`, `c2_c + 8` (Exp-Golomb-like, $k = 3$), plus `d0_c - 8` (Exp-Golomb-like, $k = 3$) for $c \ge 1$
     - For $k = 2, \dots, N-2$: C-contiguous row of residuals `r[k, 0], ..., r[k, C-1]` (each with parameter $k_c$)
   - `1` (`MODE_RAW`):
     - For $i = 0, \dots, N-1$ and $c = 0, \dots, C-1$: raw 16-bit `s[i, c]`

## API

- **C++ (header-only)**: Include `src/lpcomp-core.hpp` (`namespace lpcomp`):
  - `maxEncodedBytes(numRows, numCols)` — maximum encoded buffer size in bytes
  - `decodedShape(src, srcBytes, numRows, numCols)` — reads chunk shape `(numRows, numCols)` from an encoded buffer
  - `LPCompEncoder::encode(src, numRows, numCols, dst, numBitsWritten = nullptr)` — returns encoded byte count
  - `LPCompDecoder::decode(src, srcBytes, dst, dstCapacity, numRows, numCols)` — returns `true` on success
- **C wrapper**: Compile `liblpcomp-encoder.o` and `liblpcomp-decoder.o` and include `src/liblpcomp-encoder.h` and `src/liblpcomp-decoder.h` (`lpcomp_max_encoded_bytes`, `lpcomp_encode`, `lpcomp_decoded_shape`, `lpcomp_decode`).

## Building and Testing

```sh
make test
```

## License

CC0 1.0 Universal (see [LICENSE](LICENSE)).
