# LPComp

LPComp is a lossless multi-channel 16-bit block codec that compresses a caller-specified number of interleaved multi-channel sample tuples into a self-describing, variable-size compressed block. It is derived from the lossless mode of [MLAC](https://github.com/OlliNiemitalo/mlac).

## Compression Method

Each input block consists of $N$ interleaved 16-bit signed $C$-channel sample tuples $s_c[i]$ for $0 \le i < N$, $0 \le c < C$ ($N, C \le 2^{32}-1$). Encoding runs in a single pass over the block:

1. **First-order delta transform**: Each channel $c$ is differentiated using wrapping 16-bit two's-complement arithmetic:
   - $x_c[0] = s_c[0]$, $x_c[i] = (s_c[i] - s_c[i-1]) \bmod 2^{16}$ for $i \ge 1$

2. **Chained 2nd-order linear prediction**:
   - Channel $0$ is predicted independently from its two previous delta samples:
     $$\hat{x}_0[i] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,0} x_0[i-1] + c_{2,0} x_0[i-2] + 8}{16} \right\rfloor\right)$$
   - Each subsequent channel $c \ge 1$ is predicted from its two previous delta samples and the current delta sample of channel $c - 1$:
     $$\hat{x}_c[i] = \operatorname{sat}_{16}\!\left(\left\lfloor \frac{c_{1,c} x_c[i-1] + c_{2,c} x_c[i-2] + d_{0,c} x_{c-1}[i] + 8}{16} \right\rfloor\right)$$
   - Correlation sums over $0 \le j < N - 2$ are accumulated in 64-bit integer arithmetic and the resulting $2 \times 2$ (channel $0$) and $3 \times 3$ (channels $c \ge 1$) normal equations are solved in `double` precision.
   - Each recursive predictor pair $(c_{1,c}, c_{2,c})$ is stabilized by reciprocating any poles outside the unit circle (following [arXiv:2502.12300v1, Appendix A1](https://arxiv.org/html/2502.12300v1#A1)) before quantizing to Q4 fixed-point integers (`COEF_DIVISOR = 16`).

3. **Residual entropy coding**:
   - Wrapping 16-bit residuals $r_c[i] = (x_c[i] - \hat{x}_c[i]) \bmod 2^{16}$ are coded with a signed Exp-Golomb-like code parameterized by a base bit depth $k_c \in \{7, \dots, 15\}$.
   - For each channel, the exact bit-optimal $k_c$ is selected from the block's residual bit-depth histogram.
   - Warmup values ($x_c[0], x_c[1]$ for each channel) are coded with $k = 14$, and biased quantized coefficients ($c_{1,c} - 4$, $c_{2,c} + 8$, and $d_{0,c} - 8$ for $c \ge 1$) are coded with $k = 3$.

4. **Raw fallback**:
   - If the linear-prediction encoding is larger than uncompressed 16-bit samples (or when $C = 0$ or $N \le 2$), the encoder emits raw 16-bit interleaved samples instead.
   - This guarantees a strict upper bound on compressed block size of $\lceil (65 + 16NC) / 8 \rceil = 9 + 2NC$ bytes.

Decoding reverses the bitstream, prediction, and wrapping delta steps in $O(C)$ working memory (independent of $N$).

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

1. `numSampleTuples` (32 bits, unsigned big-endian): number of sample tuples $N$ in the block.
2. `numChannels` (32 bits, unsigned big-endian): number of channels $C$ per sample tuple.
3. `mode` (1 bit):
   - `0` (`MODE_LP`):
     - For each channel $c = 0, \dots, C-1$: warmup samples `x_c[0]`, `x_c[1]` (Exp-Golomb-like, $k = 14$)
     - For each channel $c = 0, \dots, C-1$:
       - Residual parameter $k_c \in \{7, \dots, 15\}$ (reverse-unary, 1–8 bits)
       - Coefficients `c1_c - 4`, `c2_c + 8` (Exp-Golomb-like, $k = 3$), plus `d0_c - 8` (Exp-Golomb-like, $k = 3$) for $c \ge 1$
     - For $i = 2, \dots, N-1$: interleaved residuals `r_0[i], ..., r_{C-1}[i]` (each with parameter $k_c$)
   - `1` (`MODE_RAW`):
     - For $i = 0, \dots, N-1$ and $c = 0, \dots, C-1$: raw 16-bit `s_c[i]`

## API

- **C++ (header-only)**: Include `src/lpcomp-core.hpp` (`namespace lpcomp`):
  - `maxEncodedBytes(numSampleTuples, numChannels)` — maximum output buffer size in bytes
  - `decodedHeader(input, inputNumBytes, numSampleTuples, numChannels)` — reads $(N, C)$ from a block header
  - `LPCompEncoder::encode(input, numSampleTuples, numChannels, output, numBitsWritten = nullptr)` — returns bytes written
  - `LPCompDecoder::decode(input, inputNumBytes, output, maxNumSamples, numSampleTuplesRead, numChannelsRead)` — returns `true` on success
- **C wrapper**: Compile `liblpcomp-encoder.o` and `liblpcomp-decoder.o` and include `src/liblpcomp-encoder.h` and `src/liblpcomp-decoder.h`.

## Building and Testing

```sh
make test
```

## License

CC0 1.0 Universal (see [LICENSE](LICENSE)).
