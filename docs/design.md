# How `LPCodecD` Works: Mathematical Exposition, Signal Flow & Worked Examples

> **Branch status (`lpcodec2`):** This document gives a self-contained mathematical and visual introduction to **LPCodec** on the `lpcodec2` development branch, starting from concrete 1D and 2D examples and building up to general $n$-dimensional arrays without assuming prior expertise in data compression, digital signal processing, or formal verification. Active development uses the living format identifier **`"LPCodecD"` (`b"LPCodecD"`)**; the final next-generation identifier is reserved until specification freeze and formal verification. At freeze, `LPCodec1` format support will be deprecated and removed — see commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) for the final evaluation-only `LPCodec1` implementation.

---

## 1. Array Notation & Compression Guarantees

**Definition 1 ($n$-Dimensional Array and Flat Index).** An $n$-dimensional array $X$ of shape $(L_0, L_1, \dots, L_{n-1})$ ($0 \le n \le 15$) contains $N = \prod_{m=0}^{n-1} L_m$ elements indexed by integer coordinates $\mathbf{i} = (i_0, \dots, i_{n-1})$ with $0 \le i_m < L_m$. In standard row-major memory order, coordinate $\mathbf{i}$ sits at flat linear index

$$I(\mathbf{i}) = \sum_{m=0}^{n-1} i_m \prod_{\ell=m+1}^{n-1} L_\ell \in \{0, \dots, N - 1\}.$$

Each element is either a **valid value** (an integer or finite IEEE 754 floating-point number) or a **missing-data marker** (`nodata`, such as `NaN` — "Not-a-Number" — over land in an ocean grid, or an integer fill value such as `-9999`).

**Definition 2 (Lossless vs. Error-Bounded White-Error Reconstruction).** Given an input array $X$, a compressor maps $X$ to a byte sequence, and the decoder reconstructs an array $\hat{X}$ of identical shape and data type:
1. **Lossless mode:** Every element of $\hat{X}$ has the **exact same binary bit pattern** as $X$ (including `-0.0` vs. `+0.0`, `±Inf`, and `NaN` payloads).
2. **Error-bounded lossy mode with unbiased white error:** Given a per-element maximum allowed error $e_{\max,\mathbf{i}} > 0$ (corresponding to quantization step size $\Delta_{\mathbf{i}} = 2 e_{\max,\mathbf{i}}$), missing-data positions are preserved exactly, and at every valid finite coordinate $\mathbf{i}$ the reconstruction error $E[\mathbf{i}] = \hat{X}[\mathbf{i}] - X[\mathbf{i}]$ satisfies:
   - **Deterministic per-sample bound:** $|E[\mathbf{i}]| \le e_{\max,\mathbf{i}}$ holds for *every* sample (never merely on average);
   - **Zero bias and zero signal correlation:** $\mathbb{E}[E[\mathbf{i}] \mid X] = 0$, which implies $\mathbb{E}[g(X)\,E[\mathbf{i}]] = 0$ for *every* linear or nonlinear function $g(X)$ of the true array; and
   - **Uncorrelated ("white") spatial/temporal error:** $\mathrm{Cov}(E[\mathbf{i}],\, E[\mathbf{j}] \mid X) = 0$ whenever $\mathbf{i} \ne \mathbf{j}$, so averaging over any region $\mathcal{R}$ of $M$ elements reduces root-mean-square compression error as $1/\sqrt{M}$.

---

## 2. Starting in 1D: Lossless Integer Prediction & Signal Flow

![LPCodec 1D lossless and closed-loop subtractively dithered lossy signal flow](images/lpcodec_signal_flow.png)

Before considering 2D images or 4D climate cubes, Figure 1(a) traces how LPCodec compresses a **1D sequence** of $W$-bit signed integers $x[0], x[1], \dots, x[L-1]$ using **only exact integer arithmetic**.

**Definition 3 ($W$-Bit Wrapping Integer Arithmetic).** Let $\mathcal{I}_W = [-2^{W-1},\, 2^{W-1} - 1]$ denote signed $W$-bit two's-complement integers ($W \in \{1, \dots, 64\}$). For any $a, b \in \mathcal{I}_W$, define **wrapping addition** $a \oplus_W b \in \mathcal{I}_W$ and **wrapping subtraction** $a \ominus_W b \in \mathcal{I}_W$ as the unique values in $\mathcal{I}_W$ congruent to $a + b$ and $a - b \pmod{2^W}$. By modular arithmetic, every pair $(u, \hat{u}) \in \mathcal{I}_W^2$ satisfies the exact cancellation identity:

$$(u \ominus_W \hat{u}) \oplus_W \hat{u} = u.$$

### Step-by-Step 1D Signal Flow (Figure 1a)
1. **Anchor & first difference:** Store the initial value (*anchor*) $a = x[0]$, and form first differences $d[t] = x[t] \ominus_W x[t-1]$ for $t = 1, \dots, L - 1$. Taking one difference removes any large constant offset (such as `1000` or `101325 Pa`).
2. **2-step integer linear prediction:** Predict each difference $d[t]$ from the two preceding differences $d[t-1]$ and $d[t-2]$ (with $d[0] = d[-1] = 0$) using two integer weights $(c_1, c_2)$ expressed in sixteenths (fixed-point denominator $16 = 2^4$, written `Q4`):
   $$\hat{d}[t] = \left\lfloor \frac{c_1\, d[t-1] + c_2\, d[t-2] + 8}{16} \right\rfloor.$$
   Adding $8$ rounds to the nearest sixteenth, and dividing by $16$ is a single 4-bit arithmetic right shift (`>> 4`) — requiring zero floating-point operations. The encoder emits the small **prediction residual** $r[t] = d[t] \ominus_W \hat{d}[t]$.
3. **Exact mirror decoding:** The decoder reads $(a, c_1, c_2)$ and the residuals $r[t]$. Because $d[t-1]$ and $d[t-2]$ have already been reconstructed, the decoder evaluates the **exact same integer formula** $\hat{d}[t]$, recovers $d[t] = \hat{d}[t] \oplus_W r[t]$ without any rounding loss, and accumulates $x[t] = x[t-1] \oplus_W d[t]$ starting from $x[0] = a$.

### Concrete 1D Worked Example
Suppose a 16-bit sensor records $L = 6$ smoothly rising readings $x = [1000,\, 1012,\, 1025,\, 1037,\, 1050,\, 1062]$ ($W = 16$), and the encoder chooses $(c_1, c_2) = (16, 0)$, so $\hat{d}[t] = d[t-1]$:

| Index $t$ | `0` | `1` | `2` | `3` | `4` | `5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Input $x[t]$** | `1000` *(anchor $a$)* | `1012` | `1025` | `1037` | `1050` | `1062` |
| **1st difference $d[t] = x[t] \ominus_{16} x[t-1]$** | — | `12` | `13` | `12` | `13` | `12` |
| **Integer prediction $\hat{d}[t] = d[t-1]$** | — | `0` | `12` | `13` | `12` | `13` |
| **Encoded residual $r[t] = d[t] \ominus_{16} \hat{d}[t]$** | — | **`12`** | **`+1`** | **`-1`** | **`+1`** | **`-1`** |
| **Decoded $d[t] = \hat{d}[t] \oplus_{16} r[t]$** | — | `12` | `13` | `12` | `13` | `12` |
| **Reconstructed $x[t] = x[t-1] \oplus_{16} d[t]$** | **`1000`** | **`1012`** | **`1025`** | **`1037`** | **`1050`** | **`1062`** |

Four of the five differences collapse to `±1`, and the decoder recovers every integer bit-for-bit.

*(Boundary startup detail:* When $t = 2$ — or immediately after a missing-data gap — only **one** past value is available while the second lag is zero. If $c_1 \ge 16$ and $c_2 < 0$, $c_2$ normally acts as a braking term, so setting the second lag to zero would overshoot. Stepping down on that single step to the matching 1-step weight $a_1^* = \mathrm{round}(16 c_1 / (16 - c_2))$ via a tiny 16- or 31-byte lookup table prevents overshoot with zero integer divisions and zero extra header bits.)*

---

## 3. Moving to 2D Grids & $n$-D Sub-Chunks: Taking Differences at Most Once

![Two-pass 2D prediction cascade and sub-chunk byte-range partial reads](images/lpcodec_2d_cascade.png)

Flattening a 2D image into a 1D row scan throws away vertical continuity between row $y$ and row $y - 1$. Instead, LPCodec processes a 2D tile through **two sequential 1D passes** — first across rows ($x$), then down columns ($y$) — while obeying one crucial rule illustrated in Figure 2(a): **take differences at most once along every path**.

### Concrete $4 \times 4$ 2D Worked Example
Consider a $4 \times 4$ temperature or elevation tile $X[y, x] = 200 + 10y + 4x + \varepsilon_{y,x}$ with small sensor fluctuations $\varepsilon_{y,x} \in \{-1, 0, +1\}$:

$$X = \begin{bmatrix} 200 & 204 & 209 & 212 \\ 210 & 214 & 218 & 223 \\ 221 & 225 & 229 & 233 \\ 230 & 234 & 238 & 242 \end{bmatrix} \;\xrightarrow{\text{Pass 0 (rows } x,\ c_1=16,c_2=0\text{)}}\; A = \begin{bmatrix} 200 \\ 210 \\ 221 \\ 230 \end{bmatrix},\quad R^{(0)} = \begin{bmatrix} 4 & +1 & -1 \\ 4 & 0 & +1 \\ 4 & 0 & -1 \\ 4 & 0 & 0 \end{bmatrix}.$$

Now **Pass 1** runs vertically along columns $y$:
1. **Left anchor column $A[0..3]$ (still raw signal levels):** Pass 1 keeps the single top-left corner $X[0, 0] = 200$, takes first differences $d^A = [10, 11, 9]^\top$, and predicts vertically ($c_1 = 16, c_2 = 0$), leaving edge residuals $r^A = [10, +1, -2]^\top$.
2. **Interior body $R^{(0)}[0..3, 1..3]$ (already zero-centered from Pass 0):** Notice that column $x = 1$ of $R^{(0)}$ is `[4, 4, 4, 4]` (the constant horizontal slope `4` at the left edge!). Predicting $R^{(0)}[y, x]$ from $R^{(0)}[y-1, x]$ with $c_1 = 15, c_2 = 0$ (**without** taking a second difference) reduces $R^{(0)}$ to:

$$R^{(1)} = \begin{bmatrix} 4 & +1 & -1 \\ 0 & -1 & +2 \\ 0 & 0 & -2 \\ 0 & 0 & +1 \end{bmatrix}.$$

Out of 16 pixels, only **one** raw corner value (`200`) remains unpredicted; every smooth horizontal and vertical slope has canceled out!

### Why Not Take First Differences Along *Every* Axis?
Suppose $X[y, x] = \mu + w[y, x]$ is a flat background plus independent measurement noise $w[y, x]$ of variance $\sigma_w^2$:
- Taking **one** horizontal difference produces $w[y, x] - w[y, x-1]$, which has variance $2\sigma_w^2$.
- If Pass 1 blindly took a **second** difference vertically, it would form $(w[y,x] - w[y,x-1]) - (w[y-1,x] - w[y-1,x-1])$, doubling variance again to **$4\sigma_w^2$** — and to **$2^n \sigma_w^2$** across an $n$-dimensional cube!
- By predicting $R^{(0)}$ with fitted weights $(c_1, c_2) \in [-31, 31] \times [-15, 15]$ *without* forced differencing, the encoder automatically picks $(c_1, c_2) \approx (0, 0)$ when residuals are uncorrelated noise (zero amplification), while on smooth 2D surfaces cascading $(1 - A_x)(1 - A_y) = 1 - A_x - A_y + A_x A_y$ automatically supplies diagonal neighbor coupling (such as $X[y-1, x-1]$) — extending to a $3^n - 1$ causal neighborhood in $n$ dimensions using only $2n$ integer weights and leaving **at most one scalar corner** per sub-chunk.

As Figure 2(b) shows, dividing a large chunk into byte-aligned sub-chunks (`~2–32 KiB`) with a header byte-length table (`ℓ_0, ..., ℓ_{K-1}`) lets readers fetch and decode only the tiles overlapping a spatial/spectral box while parallelizing across CPU cores.

---

## 4. Closed-Loop Subtractive Dithering: Unbiased White Error in Lossy Mode

Suppose a scientist allows a maximum pointwise error $e_{\max} = \Delta / 2$ (step size $\Delta = 2 e_{\max}$). Why not simply round every number to the nearest multiple of $\Delta$, $\hat{x}_{\text{round}}[i] = \Delta \cdot \mathrm{round}(x[i]/\Delta)$?

On a gentle slope $x[t] = 10.00 + 0.25\,t$ with $\Delta = 1.0$ ($e_{\max} = 0.5$), ordinary rounding flattens three consecutive samples `[10.00, 10.25, 10.50, 10.75, 11.00]` onto `[10, 10, 10, 11, 11]` — turning real physical gradients into flat stair-steps (*terracing*) and locking errors deterministically to the signal so averaging repeated or neighboring pixels cannot reduce bias.

### Exact Mathematical Mechanism (Figure 1b)
Let $U[i] \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ be a pseudorandom offset generated deterministically from a 128-bit `chunk_key` (chosen independently of the data) and the element's chunk-global flat index $I(\mathbf{i})$ via the counter-based `Threefry-4x32-12` cipher. **Subtractive dithering** rounds the shifted value and subtracts the exact same offset during decoding:

$$q[i] = \mathrm{round}\!\left(\frac{x[i] + U[i]}{\Delta}\right), \qquad \hat{x}[i] = q[i]\Delta - U[i].$$

**Why this guarantees bounded, unbiased, input-independent white error (Schuchman 1964; Zamir & Feder 1992):**
1. **Strict deterministic bound:** Because $\mathrm{round}(z)$ differs from $z$ by at most $1/2$, we have
   $$|\hat{x}[i] - x[i]| = \Delta \left| \mathrm{round}\!\left(\frac{x[i] + U[i]}{\Delta}\right) - \frac{x[i] + U[i]}{\Delta} \right| \le \frac{\Delta}{2} = e_{\max}$$
   for **every** value of $U[i]$ — the worst-case bound never loosens!
2. **Exact uniform error independent of $x$:** Fix *any* real number $x[i]$. As $U[i]$ sweeps uniformly across an interval $[x[i] - \Delta/2,\, x[i] + \Delta/2)$ of width $\Delta$, the rounding remainder $(x[i] + U[i]) - q[i]\Delta$ wrap once around $[-\Delta/2, +\Delta/2)$ with constant density $1/\Delta$. Thus $E[i] = \hat{x}[i] - x[i] \sim \mathrm{Uniform}[-\Delta/2, +\Delta/2)$ independently of $x[i]$, giving $\mathbb{E}[E[i] \mid X] = 0$, $\mathrm{Var}(E[i] \mid X) = \Delta^2 / 12$ (the exact same mean-square error as ordinary rounding!), and $\mathrm{Cov}(E[i], E[j] \mid X) = 0$ for $i \ne j$.
3. **Closed-loop dither-conditioned prediction (Figure 1b):** If a linear predictor ran blindly on the dithered integers $q[i]$, random dither nudges would flip $q[i]$ back and forth by $\pm 1$. Because **both encoder and decoder know $U[i]$**, both subtract $U[<i]$ from past values to predict $\hat{y}[i]$ from clean history $\hat{x}[<i]$, then add the *current* known $+U[i]$ before rounding to form the integer guess $\hat{q}[i] = \mathrm{round}((\hat{y}[i] + U[i])/\Delta)$ and transmit $r[i] = q[i] - \hat{q}[i]$.

### Concrete 1D Lossy Worked Example ($\Delta = 1.0$, $e_{\max} = 0.5$, Linear Predictor $\hat{y}[t] = 2\hat{x}[t-1] - \hat{x}[t-2]$)

| Sample $t$ | `0` | `1` | `2` | `3` | `4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **True ramp $x[t]$** | `10.00` | `10.25` | `10.50` | `10.75` | `11.00` |
| **Undithered $\mathrm{round}(x[t])$** *(terraced!)* | `10.00` | `10.00` | `10.00` | `11.00` | `11.00` |
| **Shared dither $u[t] \in [-0.5, +0.5)$** | `+0.10` | `-0.35` | `+0.30` | `-0.20` | `+0.15` |
| **Quantized integer $q[t] = \mathrm{round}(x[t] + u[t])$** | `10` | `10` | `11` | `11` | `11` |
| **Reconstructed $\hat{x}[t] = q[t] - u[t]$** *(error $\le 0.5$)* | **`9.90`** | **`10.35`** | **`10.70`** | **`11.20`** | **`10.85`** |
| **Dither-aware guess $\hat{q}[t] = \mathrm{round}(\hat{y}[t] + u[t])$** | — | — | `11` | `11` | `12` |
| **Transmitted residual $r[t] = q[t] - \hat{q}[t]$** | — | — | **`0`** | **`0`** | **`-1`** |

Notice at $t = 2$: even though $u[2] = +0.30$ flipped $q[2]$ up from `10` to `11`, the dither-aware predictor *knew* $u[2] = +0.30$ and also guessed $\hat{q}[2] = 11$, emitting residual **`r[2] = 0`** while reconstructing $\hat{x}[2] = 11 - 0.30 = 10.70$!

### Breaking Below 1 Bit/Sample & Adapting Locally Without Lookup Tables (Phase 1B)
Four integer mechanisms in `LPCodecD` push dithered and multi-band compression further without altering reconstructed values or adding lookup tables:
1. **Dither-distance partitioning & boundary-sign prediction (`PIPE`):** Both encoder and decoder know how close $(\hat{y}[i] + u[i])/\Delta$ landed to the nearest half-integer rounding line ($d_{\text{bound}}[i] \in [0, 128]$ in `1/256`-step units). A 1-byte cutoff $\tau = \max_{r[i] \ne 0} d_{\text{bound}}[i]$ skips all safe bin-center samples ($d_{\text{bound}}[i] > \tau$) in **`0` bits**, flips residual signs toward the nearest boundary (`>95%` of small boundary crossings map to `+1`), and codes the remaining boundary-adjacent samples across three forward-streaming distance bands (`[0..8]`, `[9..32]`, `[33..τ]`) using run-length subexponential coding — breaking well below `1 bit/sample` on smooth fields without arithmetic-coding tables.
2. **Shift-add exponential smoothing (`EMA`):** At coarse error tolerances where two noisy history samples carry substantial quantization variance, each axis can select a 1-register shift-add running average $\hat{y}_t = s_{t-1}$, $s_t = s_{t-1} + ((\tilde{y}_t - s_{t-1}) \gg m)$ ($m \in \{1, 2, 3\}$, averaging `3–15` samples with zero multiplications).
3. **`64`-element local error micro-blocks & per-epoch step maps:** When an observatory `σ` map varies across space or between satellite acquisition epochs within a tile, `LPCodecD` adapts step sizes across `64`-sample micro-blocks (in `~√2` half-octave float steps or mixed exact-lossless `step = 1` + odd dyadic integer steps, centered in common physical units) and per-slice step maps, preventing a few quiet pixels from forcing fine steps across an entire `16,384`-element tile.
4. **Reference-band prediction (`ChannelRef`):** On multispectral and multi-variable cubes, each channel $c$ can predict from its best-correlated earlier band $0 \le \text{ref}_c < c$ rather than only $c - 1$.

### Physical Domain Bounds (`[min, max]`, Non-Negative `≥ 0`, and Strictly Positive `> 0`)
Many quantities have physical range limits — rainfall, chemical concentrations, and photon counts cannot be negative ($\ge 0$); absolute temperatures in kelvin and matter densities are strictly positive ($> 0$); and surface albedo or cloud fraction lies in $[0, 1]$. Under additive subtractive dithering $\tilde{x}[i] = q[i]\Delta - U[i]$, a sample within $\Delta/2$ of a lower limit $x_{\min}$ can receive a positive random draw $U[i] > x[i] - x_{\min}$ and reconstruct slightly below $x_{\min}$.

`LPCodecD` supports optional chunk-level domain bounds (`ValidRange`: `NonNegative`, `StrictlyPositive`, or `[x_min, x_max]`) in a **single pass with zero compression reruns and zero per-pixel escape bits**:
- A 1-bit lossy chunk-header flag optionally stores `x_min` and/or `x_max` as exact integer or IEEE 754 total-order bit patterns (`0` floating-point instructions on decode; `-0.0` canonicalized to `+0.0` when $x_{\min} = +0.0$).
- Both encoder lattice selection and decoder reconstruction clamp valid finite values via $\hat{x}[i] = \min(x_{\max},\, \max(x_{\min},\, \tilde{x}[i]))$ while leaving `nodata` sentinels and `±Inf` untouched.
- **Contractive error bound & interior white error:** Whenever $x[i] \in [x_{\min}, x_{\max}]$, clamping onto $[x_{\min}, x_{\max}]$ never increases distance to $x[i]$ ($|\hat{x}[i] - x[i]| \le |\tilde{x}[i] - x[i]| \le e_{\max,i}$), leaves every interior point $x[i] \in [x_{\min} + \Delta/2,\, x_{\max} - \Delta/2]$ with **100% unchanged uniform white error**, and preserves **zero-additional-error re-tiling** (`reencode_preserving_dither`) even on clamped boundary pixels. *(Statistical note:* Inside the thin $\Delta/2$ boundary strip $[x_{\min}, x_{\min} + \Delta/2)$, forbidding errors below $x_{\min} - x[i]$ necessarily introduces a small upward truncation bias $\le \Delta/8$; datasets such as sky-subtracted astronomy images where regional averages around `0` must stay strictly unbiased should leave range clamping off.)*

---

## 5. Variable-Length Bit Coding: Concrete Example & Single-Pass Scale Selection

After prediction, most residuals $r$ are small signed integers near `0`, with occasional larger jumps at physical edges.

**Definition 4 (Signed Bit Depth & Bounded Subexponential Code).** For a $W$-bit signed integer $r \in \mathcal{I}_W$, define its **signed bit depth** $b(r) \in \{0, \dots, W\}$ as $b(0) = 0$, $b(-1) = 1$, and for $r \notin \{0, -1\}$ the smallest $b \ge 2$ such that $r \in [-2^{b-1}, 2^{b-1} - 1]$. Given a scale parameter $k \in \{0, \dots, W - 1\}$:
- **Small bucket ($b(r) \le k$):** write a single `0` bit followed by the low $k$ two's-complement bits of $r$ (**$k + 1$ bits** total).
- **Larger buckets ($k < b(r) < W$):** write $b(r) - k$ ones followed by a `0` stop bit, then the low $b(r) - 1$ two's-complement bits of $r$ (**$2b(r) - k$ bits** total; bit $b - 2$ already determines the sign because $r$ did not fit in $b - 1$ bits).
- **Maximum width ($b(r) = W$):** write $W - k$ ones (no stop `0` needed) plus the low $W - 1$ bits (**$2W - k - 1$ bits**, so $k = W - 1$ takes exactly $W$ bits for every symbol).

### Worked Bit-Coding Example ($W = 8$, $k = 2$ on `r = [0, -1, 2, -19]`)

| Residual $r$ | 8-bit two's complement | Bit depth $b(r)$ | Prefix + suffix ($k = 2$) | Length |
| :---: | :---: | :---: | :---: | :---: |
| `0` | `00000000` | `0` ($\le 2$) | `0` + `00` | `3` bits |
| `-1` | `11111111` | `1` ($\le 2$) | `0` + `11` | `3` bits |
| `+2` | `00000010` | `3` ($> 2$) | `10` + `10` *(bit 1 = `1` $\implies$ sign bit 2 = `0`)* | `4` bits |
| `-19` | `11101101` | `6` ($> 2$) | `11110` + `01101` *(bit 4 = `0` $\implies$ negative bit 5 = `1`)* | `10` bits |

*(Sign-recovery check:* For $b \ge 2$, minimal two's-complement width means bit $b - 1$ is always the exact opposite of bit $b - 2$: for `+2 = 0...010` ($b = 3$), bit $1 = 1 \implies$ sign bit $2 = 0$; for `-19 = 1...101101` ($b = 6$), bit $4 = 0 \implies$ sign bit $5 = 1$. Thus dropping bit $b - 1$ loses zero information!)*

Each layer also compares this subexponential code (Howard & Vitter, 1994) against **escape-bounded Golomb–Rice coding** — which maps $0, -1, +1, -2, +2, \dots \mapsto 0, 1, 2, 3, 4, \dots$ ($z(r) = 2r$ for $r \ge 0$, $-2r - 1$ for $r < 0$) and divides $z(r)$ by $2^k$ for quotients $< 16$, saving `1.5%–2.9%` on pure bell-curve sensor noise — and picks the smaller with a 1-bit header flag.

### Finding the Exact Optimal $k$ in One Pass
Let $n_b$ be the count of residuals with bit depth $b$ ($\sum_{b=0}^W n_b = M$) and $A_k = \sum_{b=k+1}^W n_b$ be the tail count above $k$. Lowering $k$ to $k - 1$ saves $1$ bit on the $M - A_{k-1}$ residuals with $b < k$ and adds $1$ bit on the $A_k$ residuals with $b > k$:

$$B(k - 1) - B(k) = A_k + A_{k-1} - M.$$

Because $A_k$ increases monotonically as $k$ decreases, $B(k - 1) - B(k)$ is non-decreasing (`discrete convexity`), so stepping $k$ down from $W - 1$ in $O(W)$ integer additions finds the global minimum immediately. Moreover, shifting magnitudes right by $s$ bits for coarser precision tiers shifts optimal $k$ down by $s$ and subtracts $s$ bits from every codeword ($\ell(z \gg s, k - s, W - s) = \ell(z, k, W) - s$), allowing one compact histogram (`DualEntropyHist`) to optimize both precision tiers and $k$ in a single pass.

---

## 6. Arbitrary Small Bit-Depth Integers (`1`–`64` Bits), IEEE 754 Floats & Verification

- **Arbitrary `1`–`64`-bit packed integers (`int1..int64`, `uint1..uint64`):** Beyond standard byte-width integers (`int8`–`uint64`), `LPCodecD` natively encodes and decodes signed and unsigned integers of **any bit width $W \in \{1, \dots, 64\}$** (`Dtype::IntBits(W)` / `Dtype::UintBits(W)`) packed least-significant-bit-first into $\lceil N W / 8 \rceil$ bytes (`4`-bit escape tag + `6`-bit width in the chunk header; `0` extra header bits on standard `8/16/32/64`-bit types). This covers **machine-learning low-bitwidth quantized arrays** (`int4`/`uint4` 4-bit weights and foundation-model embeddings, `int2`/`uint2` 2-bit and ternary representations, `int3`/`int6`, and 1-bit `uint1` masks) as well as **non-byte scientific sensor bit depths** (`10`-, `12`-, and `14`-bit camera, satellite, and CT converters and `24`-bit acoustic/seismic streams), competing $W$-bit wrapping prediction against low-cardinality `Palette` coding while bounding worst-case raw fallback against the true packed size $\lceil N W / 8 \rceil$.
- **Integer-only handling of floating-point arrays:** An IEEE 754 floating-point number packs `(1 sign bit, exponent bits, significand/mantissa bits)`. Rather than running floating-point hardware inside the predictor (which can round differently across CPU settings, math libraries, and microcontrollers without floating-point units), LPCodec maps floats reversibly onto signed integers by stripping shared trailing zero mantissa bits, collapsing unused exponent ranges near zero, emulating decimal scale factors (`0.0001`, `0.01`) in pure 64/128-bit integer arithmetic (`soft_ieee_mul_i64`), or splitting signs from median-centered log-magnitudes on zero-crossing oscillatory waves.
- **Encoder speed/compression presets (`Effort::Fast`, `Effort::Default`, `Effort::Best`) & multi-core byte determinism:** All three encoder presets produce the **exact same wire format** (so `decode_array` runs at the same high speed regardless of how a file was compressed — `~160 MB/s` on 1 thread and `~755 MB/s` across 18 threads losslessly, or `~76 MB/s` on 1 thread and `~418 MB/s` across 18 threads in `±0.25σ` lossy mode on a laptop CPU), and compressing on 1 thread or 18 threads produces **byte-for-byte identical output**.
- **Deductive verification in Verus (proving all inputs, not just test cases):** Ordinary software tests check a finite list of arrays. At format freeze, LPCodec defines the byte-to-array decoder as a pure mathematical function (`spec_decode_array`) in [Verus](https://github.com/verus-lang/verus) and proves via automated theorem proving that for **every** possible byte slice and **every** valid array, the Rust implementation never panics, overflows, or reads out of bounds, recovers lossless inputs bit-for-bit, and satisfies $|\hat{x}_i - x_i| \le e_{\max,i}$ on every lossy sample — while fast floating-point encoder heuristics remain untrusted hints checked by verified integer bounds.
- **Workspace crates on `lpcodec2`:**
  - **[crates/lpcodec-lab](../crates/lpcodec-lab)**: Living **`LPCodecD`** (`b"LPCodecD"`) prototype engine ([docs/lpcodec2_guidance.md](./lpcodec2_guidance.md)).
  - **[crates/lpcodec](../crates/lpcodec)**: Temporarily holds the verified `LPCodec1` baseline (`3,243 verified, 0 errors`) for side-by-side benchmarking until `LPCodecD` freezes (`LPCodec1` support will then be removed).
  - **[crates/lpcodec-bench](../crates/lpcodec-bench)**: Benchmark runner across the **71-array (`587.9 MB`, 10-domain) development corpus** ([docs/sample_datasets.md](./sample_datasets.md)), including standard-error-calibrated `±0.25σ`, `±0.50σ`, `±1.00σ`, `VQ-Xovr`, and 12-stratum `GLOBAL-VOL` benchmarks.
  - **[crates/lpcodec-zarrs](../crates/lpcodec-zarrs)**, **[crates/lpcodec-py](../crates/lpcodec-py)**, **[crates/lpcodec-wasm](../crates/lpcodec-wasm)**, **[crates/lpcodec-cli](../crates/lpcodec-cli)**, **[crates/lpcodec-capi](../crates/lpcodec-capi)**, **[crates/lpcodec-micro](../crates/lpcodec-micro)**: Zarr v3, Python, WebAssembly, CLI, C99, and 32-bit microcontroller packages.

