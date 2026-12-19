# Research, Architectural & Branch Guidance for Agents (`lpcodec2`)

This document captures the branch rules, mathematical invariants, verification architecture, and empirical guardrails for agents working on **LPCodec** on the **`lpcodec2`** branch (see [README.md](./README.md) and [docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md)).

---

## 1. Branch Charter, Format Identifiers & Documentation Policy

1. **Living development format identifier (`"LPCodecD"` — never `"LPCodec2"` until freeze):**
   - All in-development bitstreams, 8-byte magic headers (`b"LPCodecD"`), CLI inspection labels, and experimental Zarr/Python registrations (`"lpcodec-dev"`) MUST use **`"LPCodecD"`**.
   - **Never** emit, register, or expose `"LPCodec2"` (`b"LPCodec2"`) as a format identifier until the specification is explicitly frozen and deductively verified.
2. **`LPCodec1` deprecation & reference commit:**
   - During Phase-1 prototyping, `crates/lpcodec-lab` implements the living `b"LPCodecD"` engine while `crates/lpcodec` temporarily retains the verified `LPCodec1` baseline (`3,243 verified, 0 errors`) as a byte- and `MB/s`-exact benchmark anchor in `lpcodec-bench`.
   - At format freeze, **`LPCodec1` format support will be deprecated and removed** rather than carried forward as dual-format code. Documentation refers users requiring an `LPCodec1` implementation (evaluation-only, not for production storage) to the final `LPCodec1` commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f) (`main` / `v0.5.0`).
   - Do **not** push `v*` git tags from `lpcodec2` while the format is `"LPCodecD"` (`.github/workflows/release.yml` publishes `v*` tags; `.github/workflows/docs.yml` deploys GitHub Pages strictly from `main`).
3. **Ground-up, plain-language documentation & standalone paper (`paper/`) for a multidisciplinary audience:**
   - All documentation (`README.md`, `docs/`, `AGENTS.md`) and the technical paper (`paper/main.tex`, `paper/metadata.json`, `paper/CHANGELOG.md`) on `lpcodec2` are authored **from scratch** rather than patching `LPCodec1` text.
   - **Audience & plain-language rule (mandatory):** Write for a **multidisciplinary audience**. Do **not** assume that a reader is simultaneously a domain specialist in every data-intensive field (Earth observation, climate, oceanography, astronomy, medical imaging, microscopy, audio, tabular telemetry, machine learning) **and** a specialist in data compression, information theory, digital signal processing, IEEE 754 computer arithmetic, or formal verification:
     - Avoid "expert" prose packed with undefined jargon, insider shorthand, or unexplained abbreviations (whether compression/signal-processing/verification terms like `ECDQ`, `RPDF`, `PIPE`, `RLC`, `VQ`, `KLT`, `AR(2)`, `EMA`, `OLS`, `Qn`, `FPU`, `ULP`, `TCB`, `SMT`, or domain acronyms like `EO`, `SITS`, `HSI`, `SAR SLC`, `IFU`, `BOLD fMRI`, `k-space`, `CF`, `PCM`).
     - Prefer everyday descriptive words wherever possible; whenever a technical term, abbreviation, or mathematical symbol is genuinely useful, **explain what it means in plain language on first use** and motivate *why* it matters before giving formulas or code identifiers.
     - **Pedagogical mathematical structure (definitions + signal-flow diagrams + 1D/2D worked examples):** Build mathematical expositions around explicit definitions, encoder/decoder signal-flow block diagrams (e.g., `scripts/render_exposition_diagrams.py`), and concrete worked numerical examples starting with **1D sequences and 2D grids** before generalizing to $n$ dimensions (see [docs/design.md](./docs/design.md) and [paper/main.tex](./paper/main.tex)).
   - **Zero exposition dependencies:** The paper is a **self-contained standalone work** where every concept, algorithm, verification guarantee, dataset, and experiment is understandable without reading the earlier `LPCodec1` manuscript.
   - The new manuscript **may use the same aiXiv ID (`aixiv.261209.000004`) as a new paper version** (e.g., `v2.0`) and **may cite the earlier `LPCodec1` aiXiv version** (`aixiv.261209.000004 v1.7`) for historical comparison, provided no exposition depends on it. Keep `\paperdrafttrue` set and `python3 scripts/check-paper` green during active development; do not submit to aiXiv unless explicitly requested.
4. **Expanded 56-array development corpus & new held-out rule:**
   - All 16 primary arrays from `LPCodec1`'s former holdout set (`lpcodec_heldout_v1`) are now integrated into the **56-array (`471.7 MB` / `449.9 MiB`, `52` scalar + `4` complex, 8-domain) development corpus** managed by [scripts/download_samples.py](./scripts/download_samples.py) and checksum-pinned in [scripts/sample_checksums.json](./scripts/sample_checksums.json).
   - Benchmark, profile, and tune `LPCodecD` freely across all 56 development arrays (plus cached `TESSERA v2` and observatory uncertainty testbeds). **Never** fetch, inspect, or tune against any candidate datasets reserved for the future unseen **`lpcodec_heldout_v2`** post-freeze evaluation suite.

---

## 2. Core Design Invariants (With Plain-Language Definitions)

*Note: Code symbols and specialist terms below map directly to modules in `crates/lpcodec-lab` and `crates/lpcodec`, paired with the plain-language definitions to use when explaining them in documentation or the paper.*

### 2.1 Variable-Length Bit Coding: Subexponential & Escape-Bounded Golomb–Rice

- **What these codes do:** After neighbor prediction, most remaining errors (*residuals*) are small integers near `0` with occasional large jumps at sharp physical edges.
  - **Howard–Vitter subexponential code (`subexp.rs`):** A table-free prefix code parameterized by $k$ (the number of raw low-order bits), matching Table 2 of P. G. Howard and J. S. Vitter, *"Fast Progressive Lossless Image Compression"*, Proc. IS&T/SPIE Vol. 2186 (1994). Small residuals use $k + 1$ bits, while large spikes grow logarithmically ($\approx 2\log_2|r| - k$ bits) so outliers never cause size blowups. LPCodec adapts it to signed $W$-bit two's-complement integers via: (1) direct $(d - 1)$-bit suffixes without zig-zag XORs (since $\text{bit}_{d-1}(r) = \lnot\text{bit}_{d-2}(r)$ for bit depth $d \ge 2$, with $d = 0 \iff r = 0$ and $d = 1 \iff r = -1$ at $k = 0$), and (2) omitting the stop `0` bit at maximum width $d = W$ so $k = W - 1$ reduces to exact $W$-bit raw storage ($B(W - 1) = W M$).
  - **Escape-bounded Golomb–Rice code (`Rice(k)+Esc16`):** Divides unsigned zig-zag magnitude by $2^k$, writing quotients $< 16$ in unary and capping larger quotients with an explicit bit-depth escape (`RICE_ESCAPE_CAP = 16`). Saves `1.5%–2.9%` over subexponential coding on smooth Gaussian or Laplace sensor noise.
- **Single-pass selection (`DualEntropyHist`) & shift equivariance:**
  - Whether `zigzag(r) >> k < 16` holds depends only on the top 4 bits of `zigzag(r)` (its bit depth plus 3 next-highest bits). Recording a single compact `(bit_depth, 3-bit_mantissa)` histogram (`DualEntropyHist`) lets the encoder find the exact bit-minimal $k \in \{0, \dots, W - 1\}$ for **both** coders in one $O(W)$ pass.
  - Dropping $s$ low-order bits when a channel or sample uses a coarser step size $2^s$ shifts optimal $k$ down by $s$ and reduces code length by exactly $s$ bits ($\ell(z \gg s,\; k - s,\; W - s) = \ell(z,\; k,\; W) - s$ for $0 \le s \le k < W$), so mixed-precision bit shifts need no 2D histograms.

### 2.2 Multi-Dimensional Prediction, Boundary Startup & Missing Data (`nodata`)

- **Small multi-dimensional tiles (*sub-chunks*, `0D`–`15D`):** Dividing each large Zarr chunk into byte-aligned `~2–32 KiB` sub-chunks (shaped using outlier-resistant 60th-percentile / median-absolute-deviation correlation probes so uncorrelated axes shrink toward `1`) provides local predictor adaptation, multi-core parallelism, and HTTP byte-range partial reads—avoiding both sample-by-sample feedback loops and backwards-decoded state tables (unlike CCSDS 123.0-B-2).
- **Critical rule — take differences at most *once* along each path:**
  - Apply **Anchor + wrapping first-order difference $(1 - z^{-1})$ + 2-step linear prediction** only on initial undifferentiated boundary ("anchor") slices ($n\text{-D} \to (n-1)\text{-D} \to \dots \to 0\text{-D}$ corner).
  - Apply **non-differenced 2-step prediction** (or per-slice reference-band scaling `slice[c] - g[c] * slice[ref_c]` for an earlier band `0 <= ref_c < c`) on already-differentiated interior residuals; taking differences a second time doubles uncorrelated sensor noise variance per axis.
- **Fixed-point `Q4` predictor weights (`COEF_DIVISOR = 16`):** Representing 2-step predictor weights `(c1, c2)` as integers divided by $16$ (`(c1 * x1 + c2 * x2 + 8) >> 4`), clamped strictly inside the discrete stability triangle (`|c2| < 16`, `c1 +- c2 < 16`, plus `(16, 0)` for 2nd-order differences), prevents exponential blowup during decoding. Note the distinction between **2-step autoregressive (`AR(2)`) prediction** (which predicts from only the last two noisy samples) and an **exponential moving average (`EMA`)** state $s_t = s_{t-1} + ((\tilde{y}_t - s_{t-1}) \gg m)$ (which feeds back its own smoothed estimate to average predictor quantization noise over $\sim 2^m$ samples at coarse lossy tolerances).
- **Division-free 1-sample row-start adjustment (`0` header bits):** On the second sample of a row (or right after a missing-data gap), only one past sample $x_1$ is available; plugging $x_2 = 0$ into `c1 * x1 + c2 * x2` overshoots whenever $c_1 \ge 16$ and $c_2 < 0$. Stepping down to the matching 1-step weight $a_1^* = c_1 \cdot \frac{16}{16 - c_2}$ uses a tiny `16`–`31` byte lookup table (or `8`-byte `u64` constant `0x994d_3323_1c17_1411`) with zero integer divisions.
- **Complete-tuple covariance sums & short-gap handling:**
  - When fitting predictor weights on data with missing values, accumulate sums of products strictly over **complete valid tuples** (computing pairwise correlations over mismatched subsets of non-missing samples can produce invalid, non-positive-semidefinite matrices when missingness depends on signal level).
  - On tiles containing `nodata`, a 1-bit flag selects between resetting predictor history to zero (`ZeroReset`, best at physical coastlines/clouds) and bridging isolated 1–2 pixel detector dropouts (`ShortGapKalman` for gaps $\le 2$, reverting to `ZeroReset` for gaps $\ge 3$).

### 2.3 Lossy Error Integrity: Subtractive Dithering & Unbiased White Error

- **Why uncorrelated, unbiased error matters:** Scientific users differentiate fields, average over regions/time expecting error to fall as $1/\sqrt{M}$, compute cross-variable covariances, and inspect rare anomalies. Minimum-mean-square-error quantizers (vector quantization, Lloyd–Max, or post-decoding smoothing/shrinkage) replace noisy detail with conditional averages $\hat{\mathbf{X}} = \mathbb{E}[\mathbf{X} \mid Q(\mathbf{X})]$, which systematically damps peaks and faint signals ($\mathbb{E}[\mathbf{X}(\hat{\mathbf{X}} - \mathbf{X})^\top] = -\mathbf{K}_E \ne \mathbf{0}$) or correlates errors across space.
- **Chunk-global `Threefry-4x32-12` subtractive dithering:**
  - Storing one 128-bit random seed (`chunk_key`, chosen independently of the data — never `hash(data)`) in the chunk header and indexing the counter-based `Threefry-4x32-12` generator by each element's **chunk-global flat index** $I_{\text{global}}$ adds $U_i \in [-\Delta/2, +\Delta/2)$ before rounding and subtracts $U_i$ on decode (Schuchman 1964; Zamir & Feder 1992/1996). Every sample deterministically obeys $|\hat{x}_i - x_i| \le e_{\max,i}$, errors are independent $\mathrm{Uniform}[-\Delta/2, +\Delta/2)$ with zero bias and zero spatial correlation, tile borders have no seams, and re-encoding across **any change in tile shape or axis order** adds zero extra error.
  - **Closed-loop dither-conditioned prediction:** Because both encoder and decoder know $U_i$, subtracting $U_{<i}$ from past samples, attenuating noisy predictor weights inside the exact integer residual loop, and partitioning residuals by how close `prediction + dither` landed to a rounding boundary (`PIPE` 3-band zero-run coding, or gated `0.625 KiB` forward range coding) removes the bitrate cost of dithering without changing $\hat{x}_i$.
  - **Scope boundary:** Keep `LPCodecD` focused on fast, verifiable white-error compression rather than embedding `16–32 KiB` per-chunk rotation (`KLT`) matrices, post-decoding shrinkage, or block cosine transforms; keep optional dataset-wide channel rotations modular as Zarr v3 `ArrayToArray` pre-filters and benchmark out-of-scope paradigms separately in `lpcodec-lab` / scripts ([docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md) Track F).

### 2.4 Integer-Only Decoding vs. Hardware Floating-Point Encoding

- **Why the wire format, decoder, and proofs use only integers:** Calling threads in Python/C applications can alter CPU floating-point rounding or subnormal-flushing flags, math library functions (`log2`, `exp`) vary by a few rounding units across operating systems, `NaN` sign/payload bits are non-deterministic in hardware floats, embedded `RV32IMAC` microcontrollers lack floating-point units, and SMT solvers verify integer bit-vectors far more tractably than IEEE 754 float ops. Conversely, workstation/cloud encoders freely use fast hardware `f64` vector instructions for parameter estimation behind verified integer bounds checks.
- **Integer & IEEE 754 floating-point pre-transforms:**
  - **Integers (`i8`–`u64`):** Unsigned sign-bit shift, division-free binary greatest-common-divisor scaling (`IntMult`, `x = base + q * mult`), low-cardinality lookup `Palette` + left/above neighbor-match coding for nominal classes, and unclipped boundary dither stencils.
  - **Floats (`f16`, `bf16`, `f32`, `f64`, plus `complex64`/`128` `[Re, Im]`):** Selection across trailing-zero stripping + unused-exponent squeezing (with optional `<50%` exact-`0.0f` masking), integer-emulated decimal scaling (`soft_ieee_mul_i64`), and sign-split median-centered log-magnitudes (`SignSplitCenteredMag`), plus seam-free `max(abs_err, rel_err * |x|)` read-plus-shot-noise step scaling and finite-only outlier passthrough (`pt_words` separated from `nodata`).

---

## 3. Formal Verification Architecture (Verus)

When `LPCodecD` freezes and moves into `crates/lpcodec` (Phase 2), maintain five verification patterns ([docs/verification.md](./docs/verification.md)):
1. **Decompressor-defined specification (`spec_decode` as sole format authority):** Specify only decoding as pure, total, integer-only functions over `Seq<u8>` with upfront `max_elements` and `isize::MAX` memory guards; prove biconditional decoder soundness/completeness (`Ok(arr) <=> spec_decode == Some(arr)`) and encoder round-trip/error bounds with zero `unsafe`, `assume`, or `admit`.
2. **Untrusted floating-point hints + verified integer sanitizers:** Isolate `f64` least-squares and search heuristics in postcondition-free hints whose outputs pass through verified integer clamps (`sanitize_ar2`, dyadic step/error-bound checks).
3. **Shared integer predictor + modular wrap identity:** `(u.wrapping_sub(pred)).wrapping_add(pred) == u` (`by (bit_vector)`) proves encoder and decoder predictor states stay identical across arbitrary dimension cascades, coarse-grid-aligned `round_to_2P` mixed-precision steps, and dither conditioning.
4. **Ghost bit-sequence writer (`Ghost<Seq<bool>>`) & 64-bit LSB-first I/O:** Prove variable-length code prefix-freeness on abstract bit sequences and connect to bytes once at zero-padded byte alignment.
5. **Verified raw fallback (`CHUNK_MODE_RAW` & `SC_MODE_RAW`) + 25-line `par::run` thread helper:** Guarantee worst-case output size (`H_min + data.len()`) and byte-identical results regardless of CPU thread count.

---

## 4. Empirical Evaluation & Anti-Overfitting Protocol

1. **Benchmark against theoretical rate–distortion limits:** Compare lossy candidates against unconstrained Shannon rate–distortion $R(D)$, source-uncorrelated $R^\perp(D)$ (Derpich et al., DCC 2008), white-error $R_{\text{white}}(D)$, and scalar dither-conditioned entropy $H(\mathbf{Q}\mid\mathbf{U})$ (Zamir & Feder 1992).
2. **Multi-scale & statistical-integrity gates on the 56-array dev corpus:** Evaluate candidates across **`16,384`, `2,048`, and `512`-element sub-chunks** on the 56-array dev corpus (`scripts/download_samples.py`), checking zero source-error correlation, near-zero neighbor error correlation (`|AC₁| ≈ 0`), seamless tile borders, and strict `|x̂_i - x_i| <= e_max,i` alongside 1-thread and multi-thread `MB/s` on an idle machine (recording CPU/OS/compiler specs), worst-case noise expansion, embedded code size, and proof simplicity.
3. **Targeted profiling:** Build with `RUSTFLAGS="-C debuginfo=1" cargo build --release -p lpcodec-bench --target-dir target/prof` and profile representative subsets under Callgrind (`--mode profile --threads 1 --only ...`) or inspect assembly (`objdump -d --demangle`) before full-corpus timing runs.
4. **Strict `lpcodec_heldout_v2` isolation:** Because all 16 primary `lpcodec_heldout_v1` datasets are now part of the 56-array development corpus, final post-freeze evaluation will use a **new, strictly unseen `lpcodec_heldout_v2` benchmark** — never inspect or tune against `lpcodec_heldout_v2` candidates prior to format freeze.
