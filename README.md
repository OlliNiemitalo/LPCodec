# LPComp

LPComp is a lossless 16-bit stereo block codec that compresses a caller-specified number of interleaved stereo sample pairs into a self-describing, variable-size compressed block. It is derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac).

## Compression Method

Each input block consists of $N$ interleaved 16-bit signed stereo sample pairs $(L[i], R[i])$ for $0 \le i < N$ ($N \le 2^{32}-1$). Encoding runs in a single pass over the block:

1. **First-order delta transform**: Both channels are differentiated using wrapping 16-bit two's-complement arithmetic:
   - $x[0] = L[0]$, $x[i] = (L[i] - L[i-1]) \bmod 2^{16}$ for $i \ge 1$
   - $y[0] = R[0]$, $y[i] = (R[i] - R[i-1]) \bmod 2^{16}$ for $i \ge 1$

2. **Coupled 2nd-order linear prediction**:
   - The left channel is predicted from its two previous delta samples:
     $$\hat{x}[i] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{x1} x[i-1] + c_{x2} x[i-2] + 8}{16} \right\rfloor\right)$$
   - The right channel is predicted from its two previous delta samples and the current left-channel delta sample:
     $$\hat{y}[i] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{y1} y[i-1] + c_{y2} y[i-2] + d_0 x[i] + 8}{16} \right\rfloor\right)$$
   - Correlation sums over $0 \le j < N - 2$ are accumulated in 64-bit integer arithmetic and the resulting $2 \times 2$ and $3 \times 3$ normal equations are solved in `double` precision.
   - The recursive predictor pairs $(c_{x1}, c_{x2})$ and $(c_{y1}, c_{y2})$ are stabilized by reciprocating any poles outside the unit circle (following [arXiv:2502.12300v1, Appendix A1](https://arxiv.org/html/2502.12300v1#A1)) before quantizing to Q4 fixed-point integers (`COEF_DIVISOR = 16`).

3. **Residual entropy coding**:
   - Wrapping 16-bit residuals $r_x[i] = (x[i] - \hat{x}[i]) \bmod 2^{16}$ and $r_y[i] = (y[i] - \hat{y}[i]) \bmod 2^{16}$ are coded with a signed Exp-Golomb-like code parameterized by a base bit depth $k \in \{7, \dots, 15\}$.
   - For each channel, the exact bit-optimal $k$ is selected from the block's residual bit-depth histogram.
   - Warmup values ($x[0], x[1], y[0], y[1]$) are coded with $k = 14$, and biased quantized coefficients ($c_1 - 4$, $c_2 + 8$, $d_0 - 8$) are coded with $k = 3$.

4. **Raw PCM fallback**:
   - If the linear-prediction encoding is larger than uncompressed 16-bit stereo PCM (or when $N \le 2$), the encoder emits raw 16-bit stereo PCM instead.
   - This guarantees a strict upper bound on compressed block size of $\lceil (33 + 32N) / 8 \rceil = 5 + 4N$ bytes.

Decoding reverses the bitstream, prediction, and wrapping delta steps in $O(1)$ working memory without heap allocation.

## Derivation of Bit-Optimal $k$ Selection

Let $M = N - 2$ be the number of residuals in a channel, and let $b \in \{k_{\min}, \dots, 16\}$ with $k_{\min} = 7$ be each residual's clamped signed bit depth (the smallest $b \ge k_{\min}$ such that the residual lies in $[-2^{b-1}, 2^{b-1}-1]$). Let $n_b$ be the histogram count of residuals with clamped bit depth $b$, so $\sum_{b=k_{\min}}^{16} n_b = M$.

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

## Block Bitstream Format

Bits are packed MSB-first into bytes, with zero-padding in any unused trailing bits of the final byte:

1. `numSampleTuples` (32 bits, unsigned big-endian): number of stereo sample pairs $N$ in the block.
2. `mode` (1 bit):
   - `0` (`MODE_LP`):
     - Warmup samples `x[0]`, `x[1]`, `y[0]`, `y[1]` (Exp-Golomb-like, $k = 14$)
     - Left residual parameter $k_x \in \{7, \dots, 15\}$ (reverse-unary, 1–8 bits)
     - Left coefficients `xc1 - 4`, `xc2 + 8` (Exp-Golomb-like, $k = 3$)
     - Right residual parameter $k_y \in \{7, \dots, 15\}$ (reverse-unary, 1–8 bits)
     - Right coefficients `yc1 - 4`, `yc2 + 8`, `yd0 - 8` (Exp-Golomb-like, $k = 3$)
     - For $i = 2, \dots, N-1$: interleaved residuals `xr[i]` ($k = k_x$) and `ydr[i]` ($k = k_y$)
   - `1` (`MODE_RAW_PCM`):
     - For $i = 0, \dots, N-1$: raw 16-bit `L[i]` followed by raw 16-bit `R[i]`

## API

- **C++ (header-only)**: Include `src/lpcomp-core.hpp` (`namespace lpcomp`):
  - `maxEncodedBytes(numSampleTuples)` — maximum output buffer size in bytes
  - `decodedNumSampleTuples(input, inputNumBytes, numSampleTuples)` — reads $N$ from a block header
  - `LPCompEncoder::encode(input, numSampleTuples, output, numBitsWritten = nullptr)` — returns bytes written
  - `LPCompDecoder::decode(input, inputNumBytes, output, maxNumSampleTuples, numSampleTuplesRead)` — returns `true` on success
- **C wrapper**: Compile `liblpcomp-encoder.o` and `liblpcomp-decoder.o` and include `src/liblpcomp-encoder.h` and `src/liblpcomp-decoder.h`.

## Building and Testing

```sh
make test
```

## License

CC0 1.0 Universal (see [LICENSE](LICENSE)).
