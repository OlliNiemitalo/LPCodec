# `LPCodec1` Bitstream Specification (Frozen v1)

> **Branch Note (`lpcodec2`):** On the `lpcodec2` branch, this file temporarily documents the pinned `LPCodec1` baseline retained in `crates/lpcodec` for benchmark comparison while `LPCodecD` (`b"LPCodecD"`) is developed. At v2 format freeze, `LPCodec1` format support will be deprecated and removed; for long-term `LPCodec1` evaluation support, refer to commit [`7d9fe95fb8fd2be2cdaf255e55f33503fce1348f`](https://github.com/OlliNiemitalo/LPCodec/commit/7d9fe95fb8fd2be2cdaf255e55f33503fce1348f).
>
> **Warning — Evaluation Only (Upcoming Format Deprecation):** The `LPCodec1` format (`b"LPCodec1"`) will be **deprecated in a future implementation version** due to projected significant lossy-mode improvements in a near-term **`LPCodec2`** format. `LPCodec1` can be used in **evaluation and benchmarking**, but **should not be used in production**.
>
> **Status: Frozen (v1).** `LPCodec1` is the frozen, formally verified v1 bitstream format implemented by [crates/lpcodec](../crates/lpcodec). Every decoder rule below corresponds 1-to-1 to the pure, total, FPU-free Verus specification (`spec_decode_array` / `spec_decode_one_subchunk_seq` in `crates/lpcodec/src/`). Backward-incompatible wire changes require a new magic identifier (`LPCodec2`, etc.).

`LPCodec1` is a self-describing, bit-exact, FPU-free multi-dimensional array chunk format supporting lossless compression and decoder-agnostic bounded-error compression (including pseudorandom subtractive dithering). All multi-bit fields in bitstreams are packed **LSB-first** into bytes (with mandatory zero-padding in unused MSBs at byte alignment).

## 1. Fixed Format Constants

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `MAGIC` | `b"LPCodec1"` (`0x4c 0x50 0x43 0x6f 0x64 0x65 0x63 0x31`) | 8-byte frozen v1 format identifier |
| `COEF_SHIFT` | `4` (`COEF_DIVISOR = 16`, `COEF_HALF = 8`) | Q4 fixed-point LP coefficient denominator |
| `K_MIN` | `0` | Minimum bounded signed/unsigned subexponential parameter |
| `MAX_CHANNEL_SLICES` | `16` | Maximum trailing axis length for per-slice cross-channel gains `d0[c]` |
| `MAX_PER_SLICE_K` | `256` | Maximum leading/trailing axis length for delta-coded per-slice `k[c]` |
| `RICE_ESCAPE_CAP` | `16` | Truncated unary escape cap for bounded signed Golomb–Rice (`2^4`) |
| `RUN_WIDTH` | `32` | Maximum run-length bit width in mask RLC |
| `SC_TAG_DITHERED` | `0xA6` (`(0x29 << 2) \| 2`) | Outer byte tag for `Threefry-4x32-12` subtractive-dithering sub-chunk envelope |
| Gap reset policy | `ZeroReset` | Reset lag history `(d1, d2)` / `(x1, x2)` to `(0, 0)` across `nodata` |

## 2. Chunk Header & Sub-Chunk Directory

1. `magic` (8 aligned bytes): `b"LPCodec1"`.
2. `dtype_id` (4 bits):
   - `0=I8, 1=U8, 2=I16, 3=U16, 4=I32, 5=U32, 6=I64, 7=U64` (integers)
   - `8=F32, 9=F64, 10=F16 (binary16), 11=BF16 (bfloat16)` (bit-exact IEEE 754 floats)
   - Word width $`W \in \{8, 16, 32, 64\}`$; `12..=15` are invalid/reserved and MUST be rejected.
3. `ndim` (4 bits): number of dimensions $`n \in \{0, \dots, 15\}`$.
4. `nodata_kind` (2 bits):
   - `0`: `None`
   - `1`: `Bits` followed by $W$ bits (`nodata_bits`)
   - `2`: `FloatNaN` (any IEEE 754 `NaN`; valid only when `dtype` is a float dtype)
   - `3`: invalid/reserved (MUST be rejected).
5. `shape[0..n]`: $n$ unsigned 32-bit axis lengths. (Decoder checks `checked_num_elements(shape) <= max_elements` before allocating output.)
6. `sc_shape[0..n]`: $n$ unsigned 32-bit sub-chunk tile lengths (non-zero whenever `num_elems > 0`; clamped per axis to `1..=shape[d]`).
7. `perm[0..n]`: $n$ 4-bit axis indices forming a valid permutation of `0..n`.
8. `num_groups` (4 bits), followed by `groups[0..num_groups]` (4 bits each): when $n = 0$, `num_groups` MUST be `0`; when $n > 0$, `1 <= num_groups <= n` and `groups` are positive integers summing to $n$.

If `num_elems == 0`, the remaining `0..7` bits in the final header byte MUST be `0` (`align_zero_padded_spec`), and the chunk MUST end at that exact byte offset (zero trailing bytes); decoding then returns an empty buffer.

Otherwise, let `num_subchunks` be the total tile count $\prod_d \lceil s_d / \min(t_d, s_d) \rceil$ (where $s_d$ is `shape[d]` and $t_d$ is `sc_shape[d]`):
9. If `num_subchunks > 1`: `sc_len_u32` (1 bit: `0` = little-endian `u16` byte lengths, `1` = little-endian `u32` byte lengths).
10. **Strict byte alignment**: the `0..7` padding bits up to the next byte boundary MUST be `0` (`align_zero_padded_spec`); non-zero alignment bits are rejected.
11. **Sub-chunk byte-length directory** (present iff `num_subchunks > 1`): `num_subchunks` little-endian `u16` (`2` bytes each) or `u32` (`4` bytes each) byte lengths `sc_len[0..num_subchunks]`. Every entry MUST be `> 0`, and for a complete chunk $\sum_i \ell_i$ (the sum of `sc_len[i]`) MUST equal the exact number of remaining input bytes (zero trailing bytes; validated before allocating output memory).

This framing makes every sub-chunk an independently addressable byte slice, enabling parallel multithreaded encode/decode, Zarr v3 partial chunk reads (`parse_chunk_directory_prefix` + `plan_partial_decode` + `gather_partial_decode`), exact byte-level `SC_MODE_RAW` size bounds (`<= 153 + 5 * num_subchunks + data.len()`), and modular per-subchunk Verus verification.

## 3. Sub-Chunk Framing

Sub-chunks are stored sequentially as independent byte-aligned slices (`sc_len[i]` bytes each when `num_subchunks > 1`, or the remainder of the buffer when `num_subchunks == 1`), visited in row-major ND tile order with clipped tile shape `clipped[d] = min(sc_shape[d], shape[d] - origin[d])`, permuted by `perm` and grouped by `groups` into effective shape `eff_shape = [L_0, ..., L_{m-1}]` with $N = \prod L_p$ elements.

Every sub-chunk MUST end cleanly on its final byte (`finish_exact_spec`): any unused `0..7` high padding bits in the final byte MUST be `0`, and there MUST be zero trailing bytes beyond the final byte of the mode payload.

Each sub-chunk begins with a 2-bit `sc_mode` (low 2 bits of byte `0`):

- **`0` (`SC_MODE_ALL_NODATA`)**: All $N$ elements are `nodata`.
  - If `dtype` is float and `nodata == FloatNaN`: 1 bit `all_nans_canonical`; if `1`, every element is the canonical quiet `NaN` (`0x7E00` for `F16`, `0x7FC0` for `BF16`, `0x7FC0_0000` for `F32`, `0x7FF8_0000_0000_0000` for `F64`); if `0`, $N$ raw $W$-bit payloads in permuted raster order.
- **`1` (`SC_MODE_CONSTANT`)**: All valid elements share one raw $W$-bit value.
  - `has_nodata` (1 bit); if `1`, boolean validity mask (`decode_mask`, length $N$, shape `eff_shape`).
  - If float, `has_nodata`, and `nodata == FloatNaN`: `all_nans_canonical` (1 bit) + optional raw $W$-bit payloads for invalid positions (`!nodata_valid[i]`).
  - `val_raw` ($W$ bits): exact raw little-endian bits of every valid element.
- **`2` (`SC_MODE_RAW`)**: 1 exact mode/alignment byte (`0x02`, upper 6 padding bits MUST be `0`) followed by exactly $N \cdot (W/8)$ uncompressed raw little-endian bytes in unpermuted sub-chunk raster order (exact length `1 + N * (W/8)` bytes, zero trailing bytes).
- **`0xA6` (`SC_TAG_DITHERED`, low 2 bits `== 2`)**: 36-byte outer FPU-free `Threefry-4x32-12` subtractive-dithering envelope followed by optional passthrough raw words and an inner core (`ALL_NODATA`/`CONSTANT`/`RAW`/`LP`) sub-chunk (Section 8). Any other first byte with low 2 bits `== 2` (neither `0x02` nor `0xA6`) is rejected.
- **`3` (`SC_MODE_LP`)**: Predictive ND cascade sub-chunk (Section 4).

## 4. `SC_MODE_LP` Body

1. **Validity & dominant-background masks**:
   - `has_nodata` (1 bit); if `1`, `nodata_valid = decode_mask(N, eff_shape)`, else all `true`.
   - `has_bg` (1 bit); if `1`, `bg_raw` ($W$ bits) followed by foreground mask `valid = decode_mask(N, eff_shape)` (MUST satisfy `valid[i] => nodata_valid[i]`). Otherwise `valid = nodata_valid`.
2. **Value transform metadata**:
   - **When `dtype` is float (`F16`, `BF16`, `F32`, `F64`)**:
     - Prefix-coded float mapping mode (`is_ext` 1 bit, followed by `ext_kind` 1 bit when `is_ext == 1`):
       - `0` (`TotalOrderTzSqueeze`): `tz` (`4` bits for `F16`, `3` bits for `BF16`, `5` bits for `F32`, `6` bits for `F64`, MUST be $\le M$), `e_min` (`5` bits for `F16`, `8` bits for `BF16`/`F32`, `11` bits for `F64`); effective width $W_{\text{eff}} = W - \text{tz}$. Used both for lossless floats and `Tolerance::Relative { keepbits }`.
       - `10` (`DecimalScale`): `scale_bits` ($W$ bits), `eff_width - 1` (6 bits, $W_{\text{eff}} \in 1..=64$), `all_ulp_zero` (1 bit). Used both for bit-exact decimal-scaled floats and `Tolerance::Absolute { max_error }`.
       - `11` (`SignSplitCenteredMag`): `tz` (`4` bits for `F16`, `3` bits for `BF16`, `5` bits for `F32`, `6` bits for `F64`, MUST be $\le M$), effective width $`W_{\text{eff}} = W - 1 - \text{tz} \in \{5, \dots, 63\}`$, `mag_ref` ($W_{\text{eff}}$ bits). Separates the IEEE 754 sign bit from the shifted unsigned magnitude `mag_s = (raw & ((1 << (W - 1)) - 1)) >> tz` and centers `mag_s` modulo $2^{W_{\text{eff}}}$ around `mag_ref`. Used both for lossless zero-crossing floats (e.g., complex SAR/MRI) and `Tolerance::Relative { keepbits }`.
     - Immediately following the mode fields above, if `has_nodata && nodata == FloatNaN`: `all_nans_canonical` (1 bit); if `0`, raw $W$-bit payloads for each `!nodata_valid[i]` in permuted raster order.
     - If `DecimalScale && !all_ulp_zero`: `k_ulp` ($\lceil \log_2 W \rceil$ bits, $< W$), followed by signed subexponential ULP corrections `ulp_err[i]` (width $W$, param `k_ulp`) for each `valid[i]`.
     - If `SignSplitCenteredMag`: `float_signs = decode_mask(N, eff_shape)` ($N$-element boolean sign mask over `eff_shape`; positions with `!valid[i]` are ignored during value reconstruction).
   - **When `dtype` is integer (`I8`..`U64`)**:
     - `has_int_step` (1 bit):
       - `0`: lossless (`int_step = 1`, $W_{\text{eff}} = W$).
       - `1`: read `int_step_m2` via unsigned subexponential (`width = W`, `k = min(2, W - 1)`), setting `int_step = int_step_m2 + 2` ($\ge 2$, rejecting `u64` overflow), and deterministically derive $`W_{\text{eff}} \in \{1, \dots, W\}`$ via `int_quant_eff_width(dtype, int_step)`:
         - **Signed (`I8`..`I64`)**: let $H = 2^{W-1}$, $q_{\max}^{-} = \lfloor (H + \lfloor s/2 \rfloor) / s \rfloor$, $q_{\max}^{+} = \lfloor (H - 1 + \lfloor s/2 \rfloor) / s \rfloor$ (where $`s = \text{int\_step}`$), setting $W_{\text{eff}} = 1$ if $q_{\max}^{-} = 0$, else $\max(\text{ubd}(q_{\max}^{-} - 1) + 1,\ \text{if } q_{\max}^{+} = 0 \text{ then } 1 \text{ else } \text{ubd}(q_{\max}^{+}) + 1)$ clamped to $1..=W$. Decode reconstructs $`\mathrm{clamp}(q \cdot s,\ -H,\ H - 1)`$ (`0 -> 0` exact).
         - **Unsigned (`U8`..`U64`)**: let $U_{\max} = 2^W - 1$, $q_{\max} = \lfloor (U_{\max} + \lfloor s/2 \rfloor) / s \rfloor$, and $m = \lfloor q_{\max} / 2 \rfloor$, setting $W_{\text{eff}} = \max(1, \text{ubd}(q_{\max}))$ clamped to $1..=W$. Decode reconstructs $`q_u = \mathrm{clamp}(q + m,\ 0,\ q_{\max})`$ and $\min(q_u \cdot s,\ U_{\max})$ (`0 -> 0` exact). *(Encoder note: whenever an odd step $`s_0`$ would yield a Mersenne $`q_{\max} = 2^b - 1`$, the encoder steps down to the largest odd $`s \le s_0`$ with $`q_{\max}(s) \ge 2^b`$ so $`q = q_u - m \in [-m, q_{\max} - m] \subseteq [-2^{W_{\text{eff}}-1}, 2^{W_{\text{eff}}-1}-1]`$ never overflows two's complement.)*
3. **Pass headers (`p = 0..m`)**:
   Maintain deterministic undifferentiated validity `cur_undiff_valid` (initially `Some(valid)`) and list `diff_layers`. For each pass `p` with `L_p >= 2` (passes with `L_p <= 1` emit 0 bits):
   - If `p + 1 == m && L_p <= 16 && !diff_layers.is_empty()`: `is_channel` (1 bit).
   - If `cur_undiff_valid.is_some()`: `use_delta` (1 bit).
   - If `!diff_layers.is_empty()`:
     - If `is_channel`: for each `c in 1..L_p`, `has_d0` (1 bit); if `1`, signed subexp `d0[c]` (`k = 4, width = 7`, clamped to `[-64, 63]` by width `7`).
     - Else: `has_body_coefs` (1 bit); if `1`, signed subexp `c1` (`k = 3, width = 6`) and `c2` (`k = 3, width = 5`), sanitized via `sanitize_ar2(c1, c2)` (`(16, 0)` allowed as exact 2nd-order difference; otherwise `c2` clamped to `[-15, 15]` and `c1` clamped to `[-(15 - c2), +(15 - c2)]`).
   - If `cur_undiff_valid.is_some()`: `has_undiff_coefs` (1 bit) + optional `(c1, c2)` (same encoding and `sanitize_ar2` clamp), then:
     - If `use_delta`: peel first valid element of each fiber along axis `p` into `next_valid` (shape `eff_shape[p+1..]`), and record remaining valid elements as a new layer in `diff_layers` (`start_axis = p`).
     - Else: move `cur_undiff_valid` into `diff_layers` (`start_axis = p`) and set `cur_undiff_valid = None`.
4. **Corner scalar `U_m`**:
   - If `cur_undiff_valid` is `Some(u_valid)` with `u_valid[0] == true`, read $W_{\text{eff}}$ bits (sign-extended).
5. **Layer residuals (for each layer in `diff_layers`, in forward pass-creation order, skipping layers with 0 valid elements)**:
   - `is_sparse` (1 bit):
     - If `1`: `all_zero` (1 bit). If `1`, all valid elements in this layer are `0`. Else decode `nz_mask = decode_mask(len, layer_shape)`, read `k_nz` ($\lceil \log_2 W_{\text{eff}} \rceil$ bits, `< W_eff`), and for each `nz_mask[i]` read signed subexp `u` (mapping `u >= 0 -> u + 1`, `u < 0 -> u`; rejecting `u == max_signed(W_eff)` or `!layer.valid[i]`).
     - If `0`: read `use_rice` (1 bit: `0` = bounded signed Howard & Vitter subexponential, `1` = escape-bounded signed Golomb–Rice with `RICE_ESCAPE_CAP = 16`). Let `can_last = (last_len in 2..=256)` and `can_first = (layer_shape.len() >= 2 && first_len in 2..=256)`. Read `slice_mode`:
       - If `can_last && can_first`: 2 bits (`0` = `Single`, `1` = `LastAxis`, `2` = `FirstAxis`; `3` rejected).
       - Else if `can_last`: 1 bit (`0` = `Single`, `1` = `LastAxis`).
       - Else if `can_first`: 1 bit (`0` = `Single`, `1` = `FirstAxis`).
       - Else: 0 bits (`Single`).
       - `Single`: `k` ($\lceil \log_2 W_{\text{eff}} \rceil$ bits, `< W_eff`) + coded residuals for valid elements in raster order.
       - `LastAxis` / `FirstAxis`: per non-empty slice (skipping slices with 0 valid elements), the first active slice reads `k` in $\lceil \log_2 W_{\text{eff}} \rceil$ bits, and each subsequent active slice reads `dk = k - prev_k` via signed subexp (`width = max(2, k_hdr_bits + 1)`, `param = min(1, width - 1)`, rejecting out-of-range `k`), followed by that slice's coded valid residuals.
6. **Inverse cascade (`p = m - 1` down to `0`)** & **FPU-free value reconstruction**:
   - Fixed-point Q4 prediction uses half-up shift with saturation to signed $W_{\text{eff}}$-bit range:
     - `predict_ar2(d1, d2, (c1, c2), W_eff) = sat_signed((c1 * d1 + c2 * d2 + 8) >> 4, W_eff)`
     - `predict_gain(prev, d0, W_eff) = sat_signed((d0 * prev + 8) >> 4, W_eff)`
   - Invert Anchor + Delta + Q4 AR(2) (`DeltaAr2State`, `ZeroReset`) or pure Q4 AR(2) (`Ar2State`, `ZeroReset`) and cross-channel gains `d0[c]` using wrapping $W_{\text{eff}}$-bit signed addition (`wrap_add`).
   - Map integers back to raw LE bits via `int_quant_inverse` / `int_signed_to_raw`, or floats via pure-integer `float_inverse` (`totalOrder` + `offset_s = (e_min > 0) ? ((e_min << (M - tz)) - 1) : 0` + `<< tz`, `soft_ieee_mul_i64(q, scale_bits) + ulp_err` in `totalOrder` space, or `(float_signs[i] << (W - 1)) | (((q + mag_ref) & ((1 << W_eff) - 1)) << tz)` for `SignSplitCenteredMag`), filling `!valid && nodata_valid` with `bg_raw` and `!nodata_valid` with `nodata_bits` (or canonical quiet `NaN` / `nan_payloads` when `nodata == FloatNaN`).

## 5. Mask Coding (`decode_mask`)

2-bit `mask_mode` (`3` rejected):
- `0` (`RawBits`): $N$ raw bits.
- `1` (`Rlc`): `first_bit` (1 bit), `k_run` (5 bits, `< 32`), sequence of unsigned subexp (`width = 32, param = k_run`) values `run_len - 1` alternating `!cur` until exact total length $N$ (any run exceeding remaining length is rejected).
- `2` (`XorRlc`): `stride_idx` (3 bits), indexing candidate suffix strides collected by scanning axes right-to-left (`a = shape.len() - 1` down to `0`) and appending `suffix = prod(shape[a+1..])` whenever `shape[a] > 1 && suffix > 1` (up to 8 entries; out-of-bounds `stride_idx` rejected), followed by `Rlc`, then `bits[i] ^= bits[i - stride]` for `i = stride..N`.

## 6. Bounded Subexponential Codes

For width $`W \in \{1, \dots, 64\}`$ and parameter $`k \in \{0, \dots, W - 1\}`$:
- Read truncated unary prefix `u = read_unary_ones_capped(W - k)` (up to $W - k$ ones; if $< W - k$ ones, consumes terminating `0`; if $W - k$ ones, no terminating `0`).
- **Signed**: if `u == 0`, return `0` when `k == 0`, else `sign_extend(read_bits(k), k)`. If `u >= 1`, let $d = k + u$; if $d = 1$ return `-1`; else read `suffix = read_bits(d - 1)`, set `sign_bit = ((suffix >> (d - 2)) & 1) ^ 1`, return `sign_extend(suffix | (sign_bit << (d - 1)), d)`.
- **Unsigned**: if `u == 0`, return `read_bits(k)`. If `u >= 1`, let $d = k + u$, return `(1 << (d - 1)) | read_bits(d - 1)`.

## 7. Escape-Bounded Signed Golomb–Rice Code (`use_rice = 1`)

For width $`W \in \{1, \dots, 64\}`$, parameter $`k \in \{0, \dots, W - 1\}`$, and `RICE_ESCAPE_CAP = 16`:
- Bijective zig-zag map: $z(x) = ((x \ll 1) \oplus (x \gg 63))$ as `u64` (maps $[-2^{W-1}, 2^{W-1}-1] \leftrightarrow [0, 2^W - 1]$); inverse $`x(z) = (z \gg 1) \oplus -(z \mathbin{\&} 1)`$.
- Read truncated unary prefix `u = read_unary_ones_capped(16)`:
  - If `u < 16`: read `rem = read_bits(k)`, set $z = (u \ll k) \mid \text{rem}$ (rejecting $z \ge 2^W$ when $W < 64$), return $x(z)$.
  - If `u == 16`: read raw `z = read_bits(W)` (escape — no terminating `0` bit), return $x(z)$.

## 8. `SC_TAG_DITHERED` (`0xA6`) Outer Sub-Chunk Envelope & `Threefry-4x32-12`

When `sc_bytes[0] == 0xA6` (`SC_TAG_DITHERED`), the sub-chunk has length $\ge 37$ bytes and begins with a fixed 36-byte little-endian header:

1. `tag` (`1` byte): `0xA6`.
2. `kind` (`1` byte): `0 = DITHER_KIND_INT_ABS`, `1 = DITHER_KIND_FLOAT_ABS`, `2 = DITHER_KIND_FLOAT_REL` (other values rejected).
3. `aux` (`1` byte):
   - `kind == 0`: `q_id` (`0=I8, 1=I16, 2=I32, 3=I64`). Requires integer `dtype`.
   - `kind == 1`: `(q_id << 4) | b_bits` (`q_id <= 3`, $1 \le b_{\text{bits}} \le 12$). Requires float `dtype`.
   - `kind == 2`: `drop_dith` ($`1 \le \text{drop\_dith} < M`$). Requires float `dtype`.
4. `pt_mode` (`1` byte): `0` = single shared passthrough word `pt_hdr`, `1` = explicit passthrough slice of `pt_hdr` raw $W$-bit words immediately following byte `36` (`pt_mode == 0` required for `kind == 2`; `pt_mode > 1` rejected).
5. `sc_key[0..4]` (`16` bytes, four little-endian `u32` words): 128-bit sub-chunk `Threefry-4x32-12` key.
6. `param_u64` (`8` bytes, little-endian `u64`):
   - `kind == 0`: odd `int_step` with `3 <= int_step <= width_mask(dtype)`.
   - `kind == 1`: positive normal IEEE 754 `scale_sub_bits` (sign bit `0`, width-masked, `1 <= exp < exp_mask`).
   - `kind == 2`: MUST be `0`.
7. `pt_hdr` (`8` bytes, little-endian `u64`):
   - `kind == 2`: MUST be `0`.
   - `kind in {0, 1}` with `pt_mode == 0`: width-masked `pt_default` (`(pt_hdr & width_mask(dtype)) == pt_hdr`).
   - `kind in {0, 1}` with `pt_mode == 1`: exact passthrough word count $P \le N$ such that `36 + P * (W/8) < sc_bytes.len()` (non-empty inner core slice required).

### `Threefry-4x32-12` Keystream

For each **unpermuted** sub-chunk index $`i \in \{0, \dots, N - 1\}`$, compute `[out0, out1, out2, out3] = Threefry-4x32-12(sc_key, [blk_lo, blk_hi, 0, 0])` where `blk = i >> 1` (`blk_lo = blk as u32`, `blk_hi = (blk >> 32) as u32`), using Random123 parity constant `ks4 = ks0 ^ ks1 ^ ks2 ^ ks3 ^ 0x1BD1_1BDA` and standard 12-round `Threefry-4x32` rotation schedule `[(10,26), (11,21), (13,27), (23,5)]`, `[(6,20), (17,11), (25,10), (18,20)]`, `[(10,26), (11,21), (13,27), (23,5)]` with key injections after rounds 0, 4, 8, and 12 (Salmon et al., SC 2011). The 64-bit word $r_i$ is `out0 | (out1 << 32)` for even $i$ and `out2 | (out3 << 32)` for odd $i$.

### Reconstruction

- **`kind == 0` (`IntAbs`) & `kind == 1` (`FloatAbs`)**: decode the inner core sub-chunk (`sc_bytes[36 + pt_bytes_len..]`, using core modes `0..=3` only — nested `0xA6` is invalid) as `q_dtype` with sentinel `nodata = Bits(-2^(W_q - 1))`. Where `q_raw[i] == sentinel`, emit `pt_default` (`pt_mode == 0`) or the next little-endian $W$-bit word from `pt_slice` (`pt_mode == 1`; exact consumption of all $P$ words is required). Otherwise let $q_i$ be the signed `q_dtype` integer:
  - `kind == 0`: let $d_i = \lfloor (r_i \cdot \text{step}) / 2^{64} \rfloor - \lfloor \text{step}/2 \rfloor \in [-\lfloor\text{step}/2\rfloor, +\lfloor\text{step}/2\rfloor]$ (`dither_int_mulhi64`). Reconstruct $\mathrm{clamp}(q_i \cdot \text{step} - d_i)$ (with $q_i$ clamped to $\pm(\lfloor 2^{W-1}/\text{step}\rfloor + 2)$ for signed integers, or centered by $m = \lfloor q_{\max}/2 \rfloor$ and $q_u = q_i + m$ clamped to $[-2, q_{\max} + 2]$ for unsigned integers).
  - `kind == 1`: clamp $q_i$ to $[-2^{48}, +2^{48}]$, let $`u_i = 2(r_i \mathbin{\&} (2^B - 1)) + 1 - 2^B \in [-(2^B - 1), +(2^B - 1)]`$, and reconstruct `soft_ieee_mul_i64((qc << (B + 1)) - u_i, scale_sub_bits, dtype)` (100% FPU-free single IEEE 754 round-to-nearest-even).
- **`kind == 2` (`FloatRel`)**: decode the inner core sub-chunk (`sc_bytes[36..]`) as `dtype` (`nodata`), passing through `nodata` and exponents $e < 2$ or $e + 1 \ge e_{\max}$, and otherwise computing $`s_{\text{hat}} = (2^M + \text{mant}) + 2^{\text{drop}-1} - ((r_i \mathbin{\&} (2^{\text{drop}} - 1)) + ((r_i \gg 56) \mathbin{\&} 1))`$ in pure integer arithmetic with exact octave-underflow (`s_hat < 2^M -> exp - 1, (s_hat << 1) & mant_mask`) and octave-overflow (`s_hat >= 2^(M+1) -> exp + 1, (s_hat >> 1) & mant_mask`) normalization.

*(Encoder note on `±Inf` under `nodata == FloatNaN`)*: In both `Lossless` and bounded-error modes, when `nodata == FloatNaN` the encoder masks all non-finite values (`NaN` and `±Inf`) in `nodata_valid` and records exact `±Inf` / non-canonical `NaN` bit patterns in `nan_payloads` (`all_nans_canonical = 0`), coasting the predictor across `±Inf` singularities with `ZeroReset` velocity while preserving `+Inf` and `-Inf` bit-for-bit.

## 9. Zarr v3 & `numcodecs` Identifiers

- **Zarr v3 `ArrayToBytes` codec name**: `"lpcodec"`
- **Zarr v3 URI alias**: `"https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"`
- **`numcodecs` `codec_id`**: `"lpcodec"`
- **Complex data mapping (Zarr v3 & Python adapters)**: `complex64` and `complex128` arrays of shape `(d_0, ..., d_{n-1})` are mapped zero-copy to `float32` / `float64` arrays of shape `(d_0, ..., d_{n-1}, 2)` (interleaved `[Re, Im]` on the trailing axis) without modifying the core `LPCodec1` wire format.
