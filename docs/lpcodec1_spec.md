# `LPCodec1` Candidate Bitstream Specification (Draft — Not Yet Frozen)

> **Status: Draft / Subject to change.** `LPCodec1` is the current v1 candidate specification under active pre-freeze evaluation and is not yet frozen.

`LPCodec1` is a self-describing, bit-exact, FPU-free lossless multi-dimensional array chunk format. All multi-bit fields are packed **LSB-first** into bytes (with zero-padding in unused MSBs of the final byte or before byte-aligned raw payloads).

## 1. Fixed Format Constants

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `MAGIC` | `b"LPCodec1"` (`0x4c 0x50 0x43 0x6f 0x64 0x65 0x63 0x31`) | 8-byte format identifier |
| `COEF_SHIFT` | `4` (`COEF_DIVISOR = 16`) | Q4 fixed-point LP coefficient denominator |
| `K_MIN` | `0` | Minimum bounded signed/unsigned subexponential parameter |
| `MAX_CHANNEL_SLICES` | `16` | Maximum trailing axis length for per-slice cross-channel gains `d0[c]` |
| `MAX_PER_SLICE_K` | `256` | Maximum leading/trailing axis length for delta-coded per-slice `k[c]` |
| `RICE_ESCAPE_CAP` | `16` | Truncated unary escape cap for bounded signed Golomb-Rice (`2^4`, enables exact 3-bit mantissa histogram $k$-selection) |
| `RUN_WIDTH` | `32` | Maximum run-length bit width in mask RLC |
| Gap reset policy | `ZeroReset` | Reset lag history `(d1, d2)` / `(x1, x2)` to `(0, 0)` across `nodata` |

## 2. Chunk Header

1. `magic` (8 aligned bytes): `b"LPCodec1"`.
2. `dtype_id` (4 bits): `0=I8, 1=U8, 2=I16, 3=U16, 4=I32, 5=U32, 6=I64, 7=U64, 8=F32, 9=F64` (word width $W \in \{8, 16, 32, 64\}$).
3. `ndim` (4 bits): number of dimensions $n \in \{0, \dots, 15\}$.
4. `nodata_kind` (2 bits):
   - `0`: `None`
   - `1`: `Bits` followed by $W$ bits (`nodata_bits`)
   - `2`: `FloatNaN` (any IEEE 754 `NaN` for `F32`/`F64`)
5. `shape[0..n]`: $n$ unsigned 32-bit axis lengths. (Decoder checks `checked_num_elements(shape) <= max_elements` before allocating output.)
6. `sc_shape[0..n]`: $n$ unsigned 32-bit sub-chunk tile lengths (non-zero whenever `num_elems > 0`; clamped per axis to `1..=shape[d]`).
7. `perm[0..n]`: $n$ 4-bit axis indices forming a valid permutation of `0..n`.
8. `num_groups` (4 bits), followed by `groups[0..num_groups]` (4 bits each): positive integers summing to $n$ (or `0` when $n = 0$).

If `num_elems == 0`, decoding terminates immediately with an empty buffer.

## 3. Sub-Chunk Framing

Sub-chunks are visited in row-major ND tile order with clipped tile shape `clipped[d] = min(sc_shape[d], shape[d] - origin[d])`, permuted by `perm` and grouped by `groups` into effective shape `eff_shape = [L_0, ..., L_{m-1}]` with $N = \prod L_p$ elements.

Each sub-chunk begins with a 2-bit `sc_mode`:

- **`0` (`SC_MODE_ALL_NODATA`)**: All $N$ elements are `nodata`.
  - If `dtype` is float and `nodata == FloatNaN`: 1 bit `all_nans_canonical`; if `0`, $N$ raw $W$-bit `NaN` payloads in permuted raster order.
- **`1` (`SC_MODE_CONSTANT`)**: All valid elements share one raw $W$-bit value.
  - `has_nodata` (1 bit); if `1`, boolean validity mask (`decode_mask`, length $N$, shape `eff_shape`).
  - If float, `has_nodata`, and `nodata == FloatNaN`: `all_nans_canonical` (1 bit) + optional raw $W$-bit payloads for invalid positions.
  - `val_raw` ($W$ bits): exact raw little-endian bits of every valid element.
- **`2` (`SC_MODE_RAW`)**: Byte-aligned uncompressed raw elements ($N \cdot (W/8)$ bytes) in unpermuted sub-chunk raster order.
- **`3` (`SC_MODE_LP`)**: Predictive ND cascade sub-chunk (Section 4).

## 4. `SC_MODE_LP` Body

1. **Validity & dominant-background masks**:
   - `has_nodata` (1 bit); if `1`, `nodata_valid = decode_mask(N, eff_shape)`, else all `true`.
   - `has_bg` (1 bit); if `1`, `bg_raw` ($W$ bits) followed by foreground mask `valid = decode_mask(N, eff_shape)` (must satisfy `valid[i] => nodata_valid[i]`). Otherwise `valid = nodata_valid`.
2. **Float transform metadata (only when `dtype` is `F32` or `F64`)**:
   - `is_decimal_scale` (1 bit):
     - `0` (`TotalOrderTzSqueeze`): `tz` (5 bits for `F32`, 6 bits for `F64`, $\le M$), `e_min` (8 bits for `F32`, 11 bits for `F64`); effective width $W_{\text{eff}} = W - \text{tz}$.
     - `1` (`DecimalScale`): `scale_bits` ($W$ bits), `eff_width - 1` (6 bits, $W_{\text{eff}} \in 1..=64$), `all_ulp_zero` (1 bit).
   - If `has_nodata && nodata == FloatNaN`: `all_nans_canonical` (1 bit); if `0`, raw $W$-bit payloads for each `!nodata_valid[i]`.
   - If `is_decimal_scale && !all_ulp_zero`: `k_ulp` ($\lceil \log_2 W \rceil$ bits, $< W$), followed by signed subexponential ULP corrections `ulp_err[i]` (width $W$, param `k_ulp`) for each `valid[i]`.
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
   - Map integers back to raw LE bits via `int_signed_to_raw`, or floats via pure-integer `float_inverse` (`totalOrder` + `offset_s` + `<< tz`, or `soft_ieee_mul_i64(q, scale_bits) + ulp_err` in `totalOrder` space), filling `!valid && nodata_valid` with `bg_raw` and `!nodata_valid` with `nodata_bits` / `nan_payloads`.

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
