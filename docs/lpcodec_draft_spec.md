# `LPCodecD` Bitstream Specification (Draft — Subject to Change)

> **Status: Draft / Not yet frozen.** `LPCodecD` is the current working draft bitstream under active development and verification. It is intentionally **not** named `LPCodec1` yet because Verus formal verification and `numcodecs` / Zarr v3 integration (including how accuracy/bounded-error settings are expressed for Zarr use cases) may still motivate adjustments before freezing `LPCodec1`.

`LPCodecD` is a self-describing, bit-exact, FPU-free lossless multi-dimensional array chunk format. All multi-bit fields are packed **LSB-first** into bytes (with zero-padding in unused MSBs at byte alignment).

## 1. Fixed Format Constants

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `MAGIC` | `b"LPCodecD"` (`0x4c 0x50 0x43 0x6f 0x64 0x65 0x63 0x44`) | 8-byte draft format identifier (will become `b"LPCodec1"` at v1 freeze) |
| `COEF_SHIFT` | `4` (`COEF_DIVISOR = 16`) | Q4 fixed-point LP coefficient denominator |
| `K_MIN` | `0` | Minimum bounded signed/unsigned subexponential parameter |
| `MAX_CHANNEL_SLICES` | `16` | Maximum trailing axis length for per-slice cross-channel gains `d0[c]` |
| `MAX_PER_SLICE_K` | `256` | Maximum leading/trailing axis length for delta-coded per-slice `k[c]` |
| `RICE_ESCAPE_CAP` | `16` | Truncated unary escape cap for bounded signed Golomb-Rice (`2^4`, enables exact 3-bit mantissa histogram $k$-selection) |
| `RUN_WIDTH` | `32` | Maximum run-length bit width in mask RLC |
| Gap reset policy | `ZeroReset` | Reset lag history `(d1, d2)` / `(x1, x2)` to `(0, 0)` across `nodata` |

## 2. Chunk Header & Sub-Chunk Directory

1. `magic` (8 aligned bytes): `b"LPCodecD"`.
2. `dtype_id` (4 bits):
   - `0=I8, 1=U8, 2=I16, 3=U16, 4=I32, 5=U32, 6=I64, 7=U64` (integers)
   - `8=F32, 9=F64, 10=F16 (binary16), 11=BF16 (bfloat16)` (bit-exact IEEE floats)
   - Word width $W \in \{8, 16, 32, 64\}$; `12..=15` reserved.
3. `ndim` (4 bits): number of dimensions $n \in \{0, \dots, 15\}$.
4. `nodata_kind` (2 bits):
   - `0`: `None`
   - `1`: `Bits` followed by $W$ bits (`nodata_bits`)
   - `2`: `FloatNaN` (any IEEE 754 `NaN`; valid only when `dtype` is a float dtype)
5. `shape[0..n]`: $n$ unsigned 32-bit axis lengths. (Decoder checks `checked_num_elements(shape) <= max_elements` before allocating output.)
6. `sc_shape[0..n]`: $n$ unsigned 32-bit sub-chunk tile lengths (non-zero whenever `num_elems > 0`; clamped per axis to `1..=shape[d]`).
7. `perm[0..n]`: $n$ 4-bit axis indices forming a valid permutation of `0..n`.
8. `num_groups` (4 bits), followed by `groups[0..num_groups]` (4 bits each): positive integers summing to $n$ (or `0` when $n = 0$).

If `num_elems == 0`, the remaining `0..7` bits in the final header byte MUST be `0` (`align_zero_padded_spec`), and the chunk MUST end at that exact byte offset (zero trailing bytes); decoding then returns an empty buffer.

Otherwise, let `num_subchunks` be the total tile count $\prod_d \lceil s_d / \min(t_d, s_d) \rceil$ (where $s_d$ is `shape[d]` and $t_d$ is `sc_shape[d]`):
9. If `num_subchunks > 1`: `sc_len_u32` (1 bit: `0` = little-endian `u16` byte lengths, `1` = little-endian `u32` byte lengths).
10. **Strict byte alignment**: the `0..7` padding bits up to the next byte boundary MUST be `0` (`align_zero_padded_spec`); non-zero alignment bits are rejected.
11. **Sub-chunk byte-length directory** (present iff `num_subchunks > 1`): `num_subchunks` little-endian `u16` (`2` bytes each) or `u32` (`4` bytes each) byte lengths `sc_len[0..num_subchunks]`. Every entry must be `> 0`, and for a complete chunk $\sum_i \ell_i$ (the sum of `sc_len[i]`) MUST equal the exact number of remaining input bytes (zero trailing bytes; validated before allocating output memory).

This framing makes every sub-chunk an independently addressable byte slice, enabling parallel multithreaded encode/decode (`par::run`), Zarr v3 partial chunk reads (`decode_partial`), exact byte-level `SC_MODE_RAW` size bounds, and modular per-subchunk Verus verification.

## 3. Sub-Chunk Framing

Sub-chunks are stored sequentially as independent byte-aligned slices (`sc_len[i]` bytes each when `num_subchunks > 1`, or the remainder of the buffer when `num_subchunks == 1`), visited in row-major ND tile order with clipped tile shape `clipped[d] = min(sc_shape[d], shape[d] - origin[d])`, permuted by `perm` and grouped by `groups` into effective shape `eff_shape = [L_0, ..., L_{m-1}]` with $N = \prod L_p$ elements.

Every sub-chunk MUST end cleanly on its final byte (`finish_exact_spec`): any unused `0..7` high padding bits in the final byte MUST be `0`, and there MUST be zero trailing bytes beyond the final byte of the mode payload.

Each sub-chunk begins with a 2-bit `sc_mode`:

- **`0` (`SC_MODE_ALL_NODATA`)**: All $N$ elements are `nodata`.
  - If `dtype` is float and `nodata == FloatNaN`: 1 bit `all_nans_canonical`; if `0`, $N$ raw $W$-bit `NaN` payloads in permuted raster order.
- **`1` (`SC_MODE_CONSTANT`)**: All valid elements share one raw $W$-bit value.
  - `has_nodata` (1 bit); if `1`, boolean validity mask (`decode_mask`, length $N$, shape `eff_shape`).
  - If float, `has_nodata`, and `nodata == FloatNaN`: `all_nans_canonical` (1 bit) + optional raw $W$-bit payloads for invalid positions.
  - `val_raw` ($W$ bits): exact raw little-endian bits of every valid element.
- **`2` (`SC_MODE_RAW`)**: 1 exact mode/alignment byte (`0x02`, upper 6 padding bits MUST be `0`) followed by exactly $N \cdot (W/8)$ uncompressed raw little-endian bytes in unpermuted sub-chunk raster order (exact length `1 + N * (W/8)` bytes, zero trailing bytes).
- **`0xA6` (`SC_TAG_DITHERED`, low 2 bits `== 2`)**: 36-byte outer FPU-free `Threefry-4x32-12` subtractive-dithering envelope followed by optional passthrough raw words and an inner core (`ALL_NODATA`/`CONSTANT`/`RAW`/`LP`) sub-chunk (Section 8). Any other byte with low 2 bits `== 2` is rejected.
- **`3` (`SC_MODE_LP`)**: Predictive ND cascade sub-chunk (Section 4).

## 4. `SC_MODE_LP` Body

1. **Validity & dominant-background masks**:
   - `has_nodata` (1 bit); if `1`, `nodata_valid = decode_mask(N, eff_shape)`, else all `true`.
   - `has_bg` (1 bit); if `1`, `bg_raw` ($W$ bits) followed by foreground mask `valid = decode_mask(N, eff_shape)` (must satisfy `valid[i] => nodata_valid[i]`). Otherwise `valid = nodata_valid`.
2. **Value transform metadata**:
   - **When `dtype` is float (`F16`, `BF16`, `F32`, `F64`)**:
     - Prefix-coded float mapping mode (`is_ext` 1 bit, followed by `ext_kind` 1 bit when `is_ext == 1`):
       - `0` (`TotalOrderTzSqueeze`): `tz` (`4` bits for `F16`, `3` bits for `BF16`, `5` bits for `F32`, `6` bits for `F64`, $\le M$), `e_min` (`5` bits for `F16`, `8` bits for `BF16`/`F32`, `11` bits for `F64`); effective width $W_{\text{eff}} = W - \text{tz}$. Used both for lossless floats and `Tolerance::Relative { keepbits }`.
       - `10` (`DecimalScale`): `scale_bits` ($W$ bits), `eff_width - 1` (6 bits, $W_{\text{eff}} \in 1..=64$), `all_ulp_zero` (1 bit). Used both for bit-exact decimal-scaled floats and `Tolerance::Absolute { max_error }`.
       - `11` (`SignSplitCenteredMag`): `tz` (`4` bits for `F16`, `3` bits for `BF16`, `5` bits for `F32`, `6` bits for `F64`, $\le M$), effective width $W_{\text{eff}} = W - 1 - \text{tz} \in \{5, \dots, 63\}$, `mag_ref` ($W_{\text{eff}}$ bits). Separates the IEEE 754 sign bit from the shifted unsigned magnitude `mag_s = (raw & ((1 << (W - 1)) - 1)) >> tz` and centers `mag_s` modulo $2^{W_{\text{eff}}}$ around `mag_ref`. Used both for lossless zero-crossing floats (e.g., complex SAR/MRI) and `Tolerance::Relative { keepbits }`.
     - If `has_nodata && nodata == FloatNaN`: `all_nans_canonical` (1 bit); if `0`, raw $W$-bit payloads for each `!nodata_valid[i]`.
     - If `DecimalScale && !all_ulp_zero`: `k_ulp` ($\lceil \log_2 W \rceil$ bits, $< W$), followed by signed subexponential ULP corrections `ulp_err[i]` (width $W$, param `k_ulp`) for each `valid[i]`.
     - If `SignSplitCenteredMag`: `float_signs = decode_mask(N, eff_shape)` ($N$-element boolean sign mask over `eff_shape`; positions with `!valid[i]` are ignored during value reconstruction).
   - **When `dtype` is integer (`I8`..`U64`)**:
     - `has_int_step` (1 bit):
       - `0`: lossless (`int_step = 1`, $W_{\text{eff}} = W$).
       - `1`: read `int_step_m2` via unsigned subexponential (`width = W`, `k = min(2, W - 1)`), setting `int_step = int_step_m2 + 2` ($\ge 2$, rejecting overflow), and deterministically derive $W_{\text{eff}} \in \{1, \dots, W\}$ via `int_quant_eff_width(dtype, int_step)`:
         - **Signed (`I8`..`I64`)**: let $H = 2^{W-1}$, $q_{\max}^{-} = \lfloor (H + \lfloor s/2 \rfloor) / s \rfloor$, $q_{\max}^{+} = \lfloor (H - 1 + \lfloor s/2 \rfloor) / s \rfloor$ (where $s = \text{int\_step}$), setting $W_{\text{eff}} = 1$ if $q_{\max}^{-} = 0$, else $\max(\text{ubd}(q_{\max}^{-} - 1) + 1,\ \text{if } q_{\max}^{+} = 0 \text{ then } 1 \text{ else } \text{ubd}(q_{\max}^{+}) + 1)$ clamped to $1..=W$. Decode reconstructs $\operatorname{clamp}(q \cdot s,\ -H,\ H - 1)$ (`0 -> 0` exact).
         - **Unsigned (`U8`..`U64`)**: let $U_{\max} = 2^W - 1$, $q_{\max} = \lfloor (U_{\max} + \lfloor s/2 \rfloor) / s \rfloor$, and $m = \lfloor q_{\max} / 2 \rfloor$, setting $W_{\text{eff}} = \max(1, \text{ubd}(q_{\max}))$ clamped to $1..=W$. Decode reconstructs $q_u = \operatorname{clamp}(q + m,\ 0,\ q_{\max})$ and $\min(q_u \cdot s,\ U_{\max})$ (`0 -> 0` exact). *(Encoder note: whenever an odd step $s_0$ would yield a Mersenne $q_{\max} = 2^b - 1$, the encoder steps down to the largest odd $s \le s_0$ with $q_{\max}(s) \ge 2^b$ so $q = q_u - m \in [-m, q_{\max} - m] \subseteq [-2^{W_{\text{eff}}-1}, 2^{W_{\text{eff}}-1}-1]$ never overflows two's complement while preserving backward compatibility with `LPCodecD`'s $m = \lfloor q_{\max} / 2 \rfloor$ wire centering.)*
3. **Pass headers (`p = 0..m`)**:
   Maintain deterministic undifferentiated validity `cur_undiff_valid` (initially `Some(valid)`) and list `diff_layers`. For each pass `p` with `L_p >= 2`:
   - If `p + 1 == m && L_p <= 16 && !diff_layers.is_empty()`: `is_channel` (1 bit).
   - If `cur_undiff_valid.is_some()`: `use_delta` (1 bit).
   - If `!diff_layers.is_empty()`:
     - If `is_channel`: for each `c in 1..L_p`, `has_d0` (1 bit); if `1`, signed subexp `d0[c]` (`k = 4, width = 7`).
     - Else: `has_body_coefs` (1 bit); if `1`, signed subexp `c1` (`k = 3, width = 6`) and `c2` (`k = 3, width = 5`), clamped via `sanitize_ar2`.
   - If `cur_undiff_valid.is_some()`: `has_undiff_coefs` (1 bit) + optional `(c1, c2)`, then:
     - If `use_delta`: peel first valid element of each fiber along axis `p` into `next_valid` (shape `eff_shape[p+1..]`), and record remaining valid elements as a new layer in `diff_layers` (`start_axis = p`).
     - Else: move `cur_undiff_valid` into `diff_layers` and set `cur_undiff_valid = None`.
4. **Corner scalar `U_m`**:
   - If `cur_undiff_valid` is `Some(u_valid)` with `u_valid[0] == true`, read $W_{\text{eff}}$ bits (sign-extended).
5. **Layer residuals (for each layer in `diff_layers` with $\ge 1$ valid element)**:
   - `is_sparse` (1 bit):
     - If `1`: `all_zero` (1 bit). If `1`, all valid elements in this layer are `0`. Else decode `nz_mask = decode_mask(len, layer_shape)`, read `k_nz` ($\lceil \log_2 W_{\text{eff}} \rceil$ bits), and for each `nz_mask[i]` read signed subexp `u` (mapping `u >= 0 -> u + 1`, `u < 0 -> u`; rejecting `u == max_signed` or `!layer.valid[i]`).
     - If `0`: read `use_rice` (1 bit: `0` = bounded signed Howard & Vitter subexponential, `1` = escape-bounded signed Golomb–Rice with `RICE_ESCAPE_CAP = 16`), then read `slice_mode` (2 bits if both `first_len, last_len in 2..=256` and `layer_shape.len() >= 2`; 1 bit if only one qualifies; 0 bits otherwise):
       - `Single`: `k` ($\lceil \log_2 W_{\text{eff}} \rceil$ bits) + coded residuals for valid elements.
       - `LastAxis` / `FirstAxis`: per non-empty slice, first active slice reads `k` in $\lceil \log_2 W_{\text{eff}} \rceil$ bits, subsequent active slices read delta `dk = k - prev_k` via signed subexp (`k = 1`, width `max(2, k_hdr_bits + 1)`), followed by that slice's coded valid residuals.
6. **Inverse cascade (`p = m - 1` down to `0`)** & **FPU-free value reconstruction**:
   - Invert Anchor + Delta + Q4 AR(2) (`DeltaAr2State`, `ZeroReset`) or pure Q4 AR(2) (`Ar2State`, `ZeroReset`) and cross-channel gains `d0[c]`.
   - Map integers back to raw LE bits via `int_signed_to_raw`, or floats via pure-integer `float_inverse` (`totalOrder` + `offset_s` + `<< tz`, `soft_ieee_mul_i64(q, scale_bits) + ulp_err` in `totalOrder` space, or `(float_signs[i] << (W - 1)) | (((q + mag_ref) & ((1 << W_eff) - 1)) << tz)` for `SignSplitCenteredMag`), filling `!valid && nodata_valid` with `bg_raw` and `!nodata_valid` with `nodata_bits` / `nan_payloads`.

## 5. Mask Coding (`decode_mask`)

2-bit `mask_mode`:
- `0` (`RawBits`): $N$ raw bits.
- `1` (`Rlc`): `first_bit` (1 bit), `k_run` (5 bits, `< 32`), sequence of unsigned subexp (`width = 32, param = k_run`) values `run_len - 1` alternating `!cur` until exact total length $N$.
- `2` (`XorRlc`): `stride_idx` (3 bits, indexing suffix strides `prod(shape[a+1..])` where `shape[a] > 1 && suffix > 1`, capped at 8), followed by `Rlc`, then `bits[i] ^= bits[i - stride]` for `i = stride..N`.

## 6. Bounded Subexponential Codes

For width $W \in \{1, \dots, 64\}$ and parameter $k \in \{0, \dots, W - 1\}$:
- Read truncated unary prefix `u = read_unary_ones_capped(W - k)` (up to $W - k$ ones; if $< W - k$ ones, consumes terminating `0`; if $W - k$ ones, no terminating `0`).
- **Signed**: if `u == 0`, return `0` when `k == 0`, else `sign_extend(read_bits(k), k)`. If `u >= 1`, let $d = k + u$; if $d = 1$ return `-1`; else read `suffix = read_bits(d - 1)`, set `sign_bit = ((suffix >> (d - 2)) & 1) ^ 1`, return `sign_extend(suffix | (sign_bit << (d - 1)), d)`.
- **Unsigned**: if `u == 0`, return `read_bits(k)`. If `u >= 1`, let $d = k + u$, return `(1 << (d - 1)) | read_bits(d - 1)`.

## 7. Escape-Bounded Signed Golomb–Rice Code (`use_rice = 1`)

For width $W \in \{1, \dots, 64\}$, parameter $k \in \{0, \dots, W - 1\}$, and `RICE_ESCAPE_CAP = 16`:
- Bijective zig-zag map: $z(x) = ((x \ll 1) \oplus (x \gg 63))$ as `u64` (maps $[-2^{W-1}, 2^{W-1}-1] \leftrightarrow [0, 2^W - 1]$); inverse $x(z) = (z \gg 1) \oplus -(z \mathbin{\&} 1)$.
- Read truncated unary prefix `u = read_unary_ones_capped(16)`:
  - If `u < 16`: read `rem = read_bits(k)`, set $z = (u \ll k) \mid \text{rem}$ (rejecting $z \ge 2^W$ when $W < 64$), return $x(z)$.
  - If `u == 16`: read raw `z = read_bits(W)` (escape — no terminating `0` bit), return $x(z)$.

## 8. `SC_TAG_DITHERED` (`0xA6`) Outer Sub-Chunk Envelope & `Threefry-4x32-12`

When `sc_bytes[0] == 0xA6` (`SC_TAG_DITHERED`), the sub-chunk has length $\ge 37$ bytes and begins with a fixed 36-byte little-endian header:

1. `tag` (`1` byte): `0xA6`.
2. `kind` (`1` byte): `0 = DITHER_KIND_INT_ABS`, `1 = DITHER_KIND_FLOAT_ABS`, `2 = DITHER_KIND_FLOAT_REL`.
3. `aux` (`1` byte):
   - `kind == 0`: `q_id` (`0=I8, 1=I16, 2=I32, 3=I64`).
   - `kind == 1`: `(q_id << 4) | b_bits` (`q_id <= 3`, $1 \le b_{\text{bits}} \le 12$).
   - `kind == 2`: `drop_dith` ($1 \le \text{drop\_dith} < M$).
4. `pt_mode` (`1` byte): `0` = single shared passthrough word `pt_hdr`, `1` = explicit passthrough slice of `pt_hdr` raw $W$-bit words immediately following byte `36` (`pt_mode == 0` required for `kind == 2`).
5. `sc_key[0..4]` (`16` bytes, four little-endian `u32` words): 128-bit sub-chunk `Threefry-4x32-12` key (derived by the encoder via `derive_subchunk_key(chunk_key, tile_id)`).
6. `param_u64` (`8` bytes, little-endian `u64`): odd `int_step >= 3` (`kind == 0`), normal positive `scale_sub_bits` (`kind == 1`), or `0` (`kind == 2`).
7. `pt_hdr` (`8` bytes, little-endian `u64`): width-masked `pt_default` (`pt_mode == 0`) or exact passthrough word count $P \le N$ (`pt_mode == 1`).

For each **unpermuted** sub-chunk index $i \in \{0, \dots, N - 1\}$, let $r_i \in [0, 2^{64})$ be the 64-bit word from `Threefry-4x32-12(sc_key, [i >> 1, (i >> 1) >> 32, 0, 0])` (`out[0..2]` for even $i$, `out[2..4]` for odd $i$):
- **`kind == 0` (`IntAbs`) & `kind == 1` (`FloatAbs`)**: decode the inner core sub-chunk as `q_dtype` with sentinel `nodata = Bits(-2^(W_q - 1))`. Where `q_raw[i] == sentinel`, emit `pt_default` (`pt_mode == 0`) or the next word from `pt_slice` (`pt_mode == 1`; exact consumption of all $P$ words required). Otherwise:
  - `kind == 0`: let $d_i = \lfloor (r_i \cdot \text{step}) / 2^{64} \rfloor - \lfloor \text{step}/2 \rfloor \in [-k, +k]$ (`dither_int_mulhi64`), reconstructing $\operatorname{clamp}(q_i \cdot \text{step} - d_i)$ (centered by $m = \lfloor q_{\max}/2 \rfloor$ on unsigned integers).
  - `kind == 1`: let $u_i = 2(r_i \mathbin{\&} (2^B - 1)) + 1 - 2^B \in [-(2^B - 1), +(2^B - 1)]$, reconstructing `soft_ieee_mul_i64((clamp(q_i) << (B + 1)) - u_i, scale_sub_bits, dtype)` (100% FPU-free single IEEE 754 rounding).
- **`kind == 2` (`FloatRel`)**: decode the inner core sub-chunk as `dtype` (`nodata`), passing through `nodata` and exponents $e < 2$ or $e + 1 \ge e_{\max}$, and otherwise subtracting the centered mantissa dither $(r_i \mathbin{\&} (2^{\text{drop}} - 1)) + ((r_i \gg 56) \mathbin{\&} 1) - 2^{\text{drop}-1}$ in pure integer arithmetic with exact octave-underflow/overflow normalization.

*(Encoder note on `±Inf` under `nodata == FloatNaN`)*: In both `Lossless` and bounded-error modes, when `nodata == FloatNaN` the encoder masks all non-finite values (`NaN` and `±Inf`) in `nodata_valid` and records exact `±Inf` / non-canonical `NaN` bit patterns in `nan_payloads` (`all_nans_canonical = 0`), coasting the predictor across `±Inf` singularities with `ZeroReset` velocity while preserving `+Inf` and `-Inf` bit-for-bit with zero decoder format changes.

