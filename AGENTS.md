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
3. **Ground-up documentation & standalone paper (`paper/`):**
   - All documentation (`README.md`, `docs/`, `AGENTS.md`) and the technical paper (`paper/main.tex`, `paper/metadata.json`, `paper/CHANGELOG.md`) on `lpcodec2` are authored **from scratch** rather than patching `LPCodec1` text.
   - The paper is a **self-contained standalone work with zero exposition dependencies** on the earlier `LPCodec1` paper: every definition, algorithm, theorem boundary, and experiment must be understandable without reading the earlier manuscript.
   - The new manuscript **may use the same aiXiv ID (`aixiv.261209.000004`) as a new paper version** (e.g., `v2.0`) and **may cite the earlier `LPCodec1` aiXiv version** (`aixiv.261209.000004 v1.7`) for historical comparison, provided no exposition depends on it. Keep `\paperdrafttrue` set and `python3 scripts/check-paper` green during active development; do not submit to aiXiv unless explicitly requested.
4. **Expanded 56-array development corpus & new held-out rule:**
   - All 16 primary arrays from `LPCodec1`'s former holdout set (`lpcodec_heldout_v1`) are now integrated into the **56-array (`471.7 MB` / `449.9 MiB`, `52` scalar + `4` complex, 8-domain) development corpus** managed by [scripts/download_samples.py](./scripts/download_samples.py) and checksum-pinned in [scripts/sample_checksums.json](./scripts/sample_checksums.json).
   - Benchmark, profile, and tune `LPCodecD` freely across all 56 development arrays (plus cached `TESSERA v2` and observatory uncertainty testbeds). **Never** fetch, inspect, or tune against any candidate datasets reserved for the future unseen **`lpcodec_heldout_v2`** post-freeze evaluation suite.

---

## 2. Core Mathematical Foundations & Design Invariants

### 2.1 Entropy Coding: Howard–Vitter `Subexp(k)`, `Rice(k)+Esc16` & Shift Equivariance

- **Literature correspondence:** LPCodec's bounded signed subexponential code (`subexp.rs`) is the direct signed two's-complement realization of Table 2 in P. G. Howard and J. S. Vitter, *"Fast Progressive Lossless Image Compression"*, Proc. IS&T/SPIE Vol. 2186 (1994), using:
  1. **Direct two's-complement suffixes:** For exact signed bit depth $d \ge 2$ (`signed_bit_depth(r) == unsigned_bit_depth(zigzag(r))`), $\text{bit}_{d-1}(r) = \lnot\text{bit}_{d-2}(r)$, so transmitting the low $d - 1$ bits recovers the sign directly without zig-zag XORs (with $d = 0 \iff r = 0$ and $d = 1 \iff r = -1$ at $k = 0$, avoiding `CLZ(0)` pitfalls via `leading_zeros(r ^ (r >> 63))` or `leading_zeros(zigzag(r) | 1)`).
  2. **Truncated unary prefix at word width $W$:** At $d = W$, omitting the terminating `0` bit gives length $2W - k - 1$ so $k = W - 1$ degenerates to exact $W$-bit raw symbols ($B(W - 1) = W M$).
- **1-bit `Subexp(k)` / `Rice(k)+Esc16` hybrid & `DualEntropyHist`:**
  - `Subexp(k)` wins on heavy-tailed/spiky layers ($O(\log|r|)$ tail growth), whereas `Rice(k)+Esc16` (`RICE_ESCAPE_CAP = 16 = 2^4`) wins by `1.5%–2.9%` on Gaussian/Laplacian sensor noise.
  - Because `zigzag(r) >> k < 16` depends solely on the top 4 bits of `zigzag(r)` (leading `1` + 3-bit mantissa), a single `(exponent, 3-bit mantissa)` histogram (`DualEntropyHist`) solves the exact global optimum $k \in \{0, \dots, W - 1\}$ for **both** coders in a single $O(W)$ pass.
- **Exact shift equivariance for mixed-precision tiers:**
  In zig-zag space $z \in [0, 2^W)$, both `Subexp` and `Rice+Esc16` satisfy $\ell(z \gg s,\; k - s,\; W - s) = \ell(z,\; k,\; W) - s$ for all $0 \le s \le k < W$, yielding a rank-1 separable cost across per-sample or per-band precision shifts $s_i$ without 2D histograms.

### 2.2 Multi-Dimensional Prediction Cascade, Startup & Missing Data (`nodata`)

- **L1-sized N-D sub-chunking (`0D`–`15D`):** Partitioning Zarr chunks into byte-aligned N-D sub-chunks (`~2–32 KiB`, correlation-aware axis shaping via robust 60th-percentile/MAD lag-1 probing) enables local `(c1, c2, k)` adaptation, multithreaded SIMD execution, and HTTP `Range` partial reads without sample-by-sample LMS feedback or backwards V2V state-table flushing (cf. CCSDS 123.0-B-2).
- **Critical rule — differentiate at most *once* along each path:**
  - Apply **Anchor + wrapping first-order delta $(1 - z^{-1})$ + stabilized `Q4` AR(2)** only on undifferentiated anchor slices ($n\text{-D} \to (n-1)\text{-D} \to \dots \to 0\text{-D}$ scalar corner).
  - Apply **non-differenced `Q4` AR(2)** (or per-slice reference-band gains `slice[c] - g[c] * slice[ref_c]` for `0 <= ref_c < c`) on already-differentiated residual bodies; re-differentiating zero-mean residuals amplifies uncorrelated noise variance by $2\times$ per axis.
- **Keep `Q4` (`COEF_DIVISOR = 16`) hardcoded for core `AR(2)` taps:** Clamp `(c1, c2)` strictly inside the discrete stability triangle (`|c2| < 16`, `c1 +- c2 < 16`, plus exact `(16, 0)` 2nd-order differencing on delta passes). Note that `AR(2)` is IIR during reconstruction ($r_t \mapsto \tilde{y}_t$) but a 2-tap FIR predictor on noisy history ($\tilde{y}_{<t} \mapsto \hat{y}_t$), whereas shift-add `EMA` ($s_t = s_{t-1} + ((\tilde{y}_t - s_{t-1}) \gg m)$) is an `IMA(1,1)` innovation-feedback pole that averages predictor quantization noise over $\sim 2^m$ samples at coarse lossy steps.
- **Division-free 1-lag Levinson–Durbin boundary startup (`0` header bits):** On 1-lag fiber starts (and gap re-entry), plugging $x_2 = 0$ into `c1 * x1 + c2 * x2` overshoots when $c_1 \ge 16, c_2 < 0$. The exact Levinson–Durbin / Itakura–Saito / $L^2$-log-spectral step-down $a_1^* = \frac{c_1}{16 - c_2} = c_1 \cdot \frac{16}{16 - c_2}$ is realized with `0` divisions via a `31 B` `[u8; 31]` / `16 B` `[u8; 16]` reciprocal LUT or `8 B` `u64` register constant (`0x994d_3323_1c17_1411`).
- **Complete-tuple PSD Gram matrices & adaptive short-gap interpolation:**
  - Never estimate autocovariances over mismatched pairwise valid subsets (which can lose positive semi-definiteness when missingness correlates with amplitude); accumulate outer products $\mathbf{G} = \sum \mathbf{u}_t \mathbf{u}_t^\top$ strictly over complete valid tuples.
  - Across `nodata` masks, a 1-bit per-masked-tile toggle selects between `ZeroReset` (coastlines, clouds, swaths) and `ShortGapKalman` ($G \le 2$ isolated detector speckles, reverting to `ZeroReset` at $G \ge 3$).

### 2.3 Evidence-Grade Lossy Compression (`ECDQ` & White-Error Invariants)

- **Why input-independent white error is mandatory:** Downstream scientific workflows differentiate grids, average across parcels/basins/time at $1/\sqrt{M}$, compute cross-variable covariances, and search for rare anomalies. Centroid/minimum-MSE quantizers (`VQ`, Lloyd–Max, post-decoding Wiener shrinkage) set $\hat{\mathbf{X}} = \mathbb{E}[\mathbf{X} \mid Q(\mathbf{X})]$, forcing $\mathbb{E}[\mathbf{X}(\hat{\mathbf{X}} - \mathbf{X})^\top] = -\mathbf{K}_E \ne \mathbf{0}$ (systematically damping peaks and faint signals) or coloring spatial error spectra ($\mathrm{AC}_1 > 0$).
- **Chunk-global `Threefry-4x32-12` subtractive dithering & Crypto-Lemma:**
  - Keying `Threefry-4x32-12` once in the chunk header (`chunk_key`, seeded independently of data via CSPRNG + nonce or `derive_chunk_key(dataset_seed, coords)` — never `hash(data)`) and indexing by **chunk-global raster index** $I_{\text{global}}$ realizes entropy-constrained subtractively dithered quantization (`ECDQ`; Schuchman 1964, Zamir & Feder 1992/1996): pointwise error is i.i.d. $\mathrm{Uniform}[-\Delta/2, +\Delta/2)$ independent of $\mathbf{x}$, deterministic $|\hat{x}_i - x_i| \le e_{\max,i}$ holds for every $U_i$, tile boundaries are seam-free, and zero-additional-error `reencode` holds across **arbitrary `subchunk_shape` and `dim_order` changes**.
  - **Closed-loop dither-conditioned prediction ($H(\mathbf{Q}\mid\mathbf{U})$):** Because encoder and decoder share $U_i$, subtracting $U_{<i}$ from causal history, attenuating predictor weights via in-loop Wiener/EMA filtering, and conditioning residual coding (`PIPE` 3-band distance RLC + boundary-sign prediction, or gated `0.625 KiB` forward range coding) eliminates dither chatter without altering decoded values $\hat{x}_i$.
  - **Scope boundary:** Do not bloat `LPCodecD` with `16–32 KiB` per-chunk `KLT` matrices, post-decoding shrinkage, or `DCT`/`MDCT` water-filling that violate white-error guarantees; keep store-wide channel rotations modular in Zarr v3 `ArrayToArray` pre-filters and benchmark out-of-scope paradigms separately in `lpcodec-lab` / scripts (Track F in [docs/lpcodec2_guidance.md](./docs/lpcodec2_guidance.md)).

### 2.4 Asymmetric FPU Policy & Integer/Float Pre-Transforms

- **100% integer-only wire, `spec_decode`, recursive predictor & Verus bounds vs. free `f64` encoder heuristics:**
  Host threads can pollute CPU `MXCSR`/`FPCR` (`FTZ`/`DAZ`, rounding modes), `libm` varies across OSes, `NaN` payloads/signs are non-deterministic in hardware floats, `RV32IMAC` MCUs lack FPUs, and `vstd::float` arithmetic is uninterpreted in Z3. Keep all decoding, reconstruction, and bound verification strictly integer-only, while using fast hardware `f64` SIMD freely in untrusted encoder heuristics behind verified integer sanitizers.
- **Integer & IEEE 754 float transforms:**
  - **Integers (`i8`–`u64`):** Unsigned sign-bit XOR, shift-only Stein binary `GCD` scaling (`IntMult`, `x = base + q * mult`), nominal `Palette` / causal neighbor-match (`copy-left`/`copy-above`) + RLC, and unclipped rail dither stencils.
  - **Floats (`f16`, `bf16`, `f32`, `f64`, plus `complex64`/`128` `(..., 2)`):** Prefix-coded selection between `TotalOrderTzSqueeze` (`tz` stripping + $E_{\min}$ squeeze + optional sub-50% `0.0f` pre-masking), FPU-free `DecimalScale` (`soft_ieee_mul_i64`), and `SignSplitCenteredMag` (sign mask + median-centered log-magnitude), plus seam-free `max(abs_err, rel_err * |x|)` shot-noise companding and finite-only outlier passthrough (`pt_words` decoupled from `nodata`).

---

## 3. Deductive Formal Verification Architecture (Verus)

When `LPCodecD` converges and moves into `crates/lpcodec` for format freeze (Phase 2), maintain LPCodec's five Verus patterns ([docs/verification.md](./docs/verification.md)):
1. **Decompressor-defined specification (`spec_decode` as sole wire authority):** Pure, total, FPU-free spec over `Seq<u8>` with `max_elements` & `isize::MAX` guards; prove biconditional decoder soundness/completeness (`Ok(arr) <=> spec_decode == Some(arr)`) and encoder round-trip/accuracy bounds (`zero unsafe`, `zero assume/admit/uninterp`).
2. **Untrusted heuristic oracle + verified integer sanitizer:** Keep `f64` OLS, Wiener/correlation probes, and parameter search in postcondition-free hints whose outputs pass through verified integer clamps (`sanitize_ar2`, dyadic step/bound checks).
3. **Shared deterministic integer predictor + modular group identity:** `(u.wrapping_sub(pred)).wrapping_add(pred) == u` (`by (bit_vector)`) discharges inductive encoder/decoder state equality across arbitrary N-D cascades, coarse-grid-aligned `round_to_2P` mixed-precision steps, and dither conditioning.
4. **Ghost bit-sequence `BitWriter` (`Ghost<Seq<bool>>`) & 64-bit LSB-first I/O:** Prove prefix-freeness on `Seq<bool>` and bridge to bytes once at zero-padded alignment (`align_zero_padded_spec`, `finish_exact_spec`).
5. **Verified raw fallback (`CHUNK_MODE_RAW` & `SC_MODE_RAW`) + 25-line `par::run` TCB:** Guarantee chunk-size-bounded worst-case expansion (`H_min + data.len()`) and thread-count-independent byte identity.

---

## 4. Empirical Evaluation & Anti-Overfitting Protocol

1. **Compare against information-theoretic bounds:** Measure candidate lossy mechanisms against unconstrained $R(D)$, source-uncorrelated $R^\perp(D)$ (Derpich et al., DCC 2008), white-error $R_{\text{white}}(D)$, and scalar conditional $H(\mathbf{Q}\mid\mathbf{U})$ (Zamir & Feder 1992).
2. **Multi-scale & multi-metric gates on the 56-array dev corpus:** Test candidates across **`16,384`, `2,048`, and `512`-element sub-chunks** on the 56-array dev corpus (`scripts/download_samples.py`), enforcing hard statistical gates (`|AC₁| ≈ 0`, zero source-error correlation, seam `BGER ≈ 1.00`, deterministic `|x̂_i - x_i| <= e_max,i`) alongside 1T/MT `MB/s` on an idle host (recording CPU/OS/toolchain specs), worst-case expansion, `RV32IMAC` footprint, and Verus spec complexity.
3. **Profiling workflow:** Build with `RUSTFLAGS="-C debuginfo=1" cargo build --release -p lpcodec-bench --target-dir target/prof` and run targeted subsets under Callgrind (`--mode profile --threads 1 --only ...`) or inspect assembly (`objdump -d --demangle`) before full-corpus timing runs.
4. **Strict `lpcodec_heldout_v2` isolation:** Because all 16 primary `lpcodec_heldout_v1` datasets are now part of the 56-array development corpus, final post-freeze evaluation will use a **new, strictly unseen `lpcodec_heldout_v2` benchmark** — never inspect or tune against `lpcodec_heldout_v2` candidates prior to format freeze.
