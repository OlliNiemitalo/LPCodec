use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcompError;

/// Sign-extend the low `width` (1..=64) bits of `raw` to `i64`.
#[inline]
pub fn sign_extend(raw: u64, width: u32) -> i64 {
    debug_assert!((1..=64).contains(&width));
    if width == 64 {
        raw as i64
    } else {
        let shift = 64 - width;
        ((raw << shift) as i64) >> shift
    }
}

/// Wrapping addition in `width`-bit signed two's complement, sign-extended to `i64`.
#[inline]
pub fn wrap_add(a: i64, b: i64, width: u32) -> i64 {
    sign_extend((a as u64).wrapping_add(b as u64), width)
}

/// Wrapping subtraction in `width`-bit signed two's complement, sign-extended to `i64`.
#[inline]
pub fn wrap_sub(a: i64, b: i64, width: u32) -> i64 {
    sign_extend((a as u64).wrapping_sub(b as u64), width)
}

/// Minimum signed two's-complement bit depth `d` in `0..=64` for a sign-extended `i64`:
/// - `0` => `0`
/// - `-1` => `1`
/// - `x` in `[-2^(d-1), 2^(d-1) - 1]` for `d >= 2`.
#[inline]
pub fn signed_bit_depth(x: i64) -> u32 {
    if x == 0 {
        0
    } else if x == -1 {
        1
    } else {
        let folded = (x ^ (x >> 63)) as u64;
        65 - folded.leading_zeros()
    }
}

/// Codeword length in bits for a signed `width`-bit value with bit depth `d` and parameter `k`.
#[inline]
pub fn signed_subexp_len(d: u32, k: u32, width: u32) -> u32 {
    debug_assert!(width >= 1 && width <= 64);
    debug_assert!(k < width);
    debug_assert!(d <= width);
    if d <= k {
        k + 1
    } else if d == width {
        2 * width - k - 1
    } else {
        2 * d - k
    }
}

/// Encode a `width`-bit signed integer using bounded signed Howard & Vitter subexponential code.
#[inline]
pub fn write_signed_subexp(writer: &mut BitWriter, value: i64, k: u32, width: u32) {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let d = signed_bit_depth(value).min(width);
    if d <= k {
        writer.write_bit(false);
        writer.write_bits(value as u64, k);
    } else if d == width {
        // Truncated unary prefix (no terminating 0 bit).
        writer.write_ones(width - k);
        writer.write_bits(value as u64, width - 1);
    } else {
        writer.write_ones(d - k);
        writer.write_bit(false);
        writer.write_bits(value as u64, d - 1);
    }
}

/// Decode a `width`-bit signed integer encoded with `write_signed_subexp`.
#[inline]
pub fn read_signed_subexp(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcompError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let max_ones = width - k;
    let u = reader.read_unary_ones_capped(max_ones)?;
    if u == 0 {
        if k == 0 {
            return Ok(0);
        }
        let raw = reader.read_bits(k)?;
        Ok(sign_extend(raw, k))
    } else {
        let d = k + u;
        if d == 1 {
            return Ok(-1);
        }
        let suffix = reader.read_bits(d - 1)?;
        let sign_bit = ((suffix >> (d - 2)) & 1) ^ 1;
        let full = suffix | (sign_bit << (d - 1));
        Ok(sign_extend(full, d))
    }
}

/// Exact O(width - k_min) convex minimization for optimal signed subexponential parameter `k`.
///
/// `counts` must have length `>= (width + 1) as usize`, where `counts[d]` is the count of
/// symbols with exact `signed_bit_depth(x).min(width) == d`.
/// Returns `(best_k, best_total_bits)`.
pub fn best_signed_subexp_k(counts: &[u64], width: u32, k_min: u32) -> (u32, u64) {
    debug_assert!((1..=64).contains(&width));
    let k_min = k_min.min(width - 1);
    let mut total: u64 = 0;
    let mut d = 0usize;
    while d <= width as usize {
        total += counts[d];
        d += 1;
    }
    if total == 0 {
        return (k_min, 0);
    }

    // Start at k = width - 1, where every symbol takes `width` bits.
    let mut k = width - 1;
    let mut cur_bits = (width as u64) * total;
    let mut best_k = k;
    let mut best_bits = cur_bits;
    // tail_above = sum_{b = k + 1}^{width} counts[b]
    let mut tail_above = counts[width as usize];

    while k > k_min {
        // Recurrence: B(k - 1) - B(k) = A_k + A_{k-1} - M, where A_{k-1} = A_k + counts[k].
        let a_prev = tail_above + counts[k as usize];
        let next_bits = (cur_bits as i128 + tail_above as i128 + a_prev as i128 - total as i128) as u64;
        if next_bits <= best_bits {
            best_bits = next_bits;
            best_k = k - 1;
        } else {
            break;
        }
        cur_bits = next_bits;
        tail_above = a_prev;
        k -= 1;
    }

    (best_k, best_bits)
}

/// Bit depth of unsigned `n`: `0` for `n == 0`, else `64 - n.leading_zeros()` (in `1..=64`).
#[inline]
pub fn unsigned_bit_depth(n: u64) -> u32 {
    if n == 0 {
        0
    } else {
        64 - n.leading_zeros()
    }
}

/// Encode an unsigned `width`-bit integer (0 <= n < 2^width, `1 <= width <= 64`)
/// with Howard & Vitter subexponential parameter `k` (`0 <= k < width`).
#[inline]
pub fn write_unsigned_subexp(writer: &mut BitWriter, n: u64, k: u32, width: u32) {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let d = unsigned_bit_depth(n).min(width);
    if d <= k {
        writer.write_bit(false);
        writer.write_bits(n, k);
    } else if d == width {
        writer.write_ones(width - k);
        writer.write_bits(n, width - 1);
    } else {
        writer.write_ones(d - k);
        writer.write_bit(false);
        writer.write_bits(n, d - 1);
    }
}

/// Decode an unsigned `width`-bit integer encoded with `write_unsigned_subexp`.
#[inline]
pub fn read_unsigned_subexp(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<u64, LpcompError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let max_ones = width - k;
    let u = reader.read_unary_ones_capped(max_ones)?;
    if u == 0 {
        reader.read_bits(k)
    } else {
        let d = k + u;
        let low = reader.read_bits(d - 1)?;
        Ok((1u64 << (d - 1)) | low)
    }
}

/// Optimal parameter `k` for unsigned subexponential code (same convex recurrence).
pub fn best_unsigned_subexp_k(counts: &[u64], width: u32, k_min: u32) -> (u32, u64) {
    best_signed_subexp_k(counts, width, k_min)
}

/// Number of bits required to code `k` in `k_min..width` as fixed-width unsigned integer.
#[inline]
pub fn k_header_bits(width: u32, k_min: u32) -> u32 {
    let range = width.saturating_sub(k_min);
    if range <= 1 {
        0
    } else {
        32 - (range - 1).leading_zeros()
    }
}

/// Unary escape cap for bounded signed Golomb-Rice coding (`LPC1`).
pub const RICE_ESCAPE_CAP: u32 = 24;

/// Bijective signed -> unsigned zig-zag map on `W`-bit sign-extended `i64` (`1 <= W <= 64`):
/// `0->0, -1->1, 1->2, -2->3, ..., -2^(W-1) -> 2^W - 1`.
#[inline]
pub const fn zigzag_encode(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

/// Inverse of `zigzag_encode`.
#[inline]
pub const fn zigzag_decode(z: u64) -> i64 {
    ((z >> 1) as i64) ^ (-((z & 1) as i64))
}

/// Encode a `width`-bit signed integer with escape-bounded Golomb-Rice (`k in 0..width`).
///
/// If quotient `q = z >> k < RICE_ESCAPE_CAP`, emits `q` ones + `0` + `k` LSBs of `z`.
/// Otherwise emits truncated `RICE_ESCAPE_CAP` ones (no terminating `0`) + raw `width` bits of `z`.
#[inline]
pub fn write_rice_esc(writer: &mut BitWriter, value: i64, k: u32, width: u32) {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let z = zigzag_encode(value);
    let q = z >> k;
    if q < RICE_ESCAPE_CAP as u64 {
        let q32 = q as u32;
        if q32 > 0 {
            writer.write_ones(q32);
        }
        writer.write_bit(false);
        writer.write_bits(z, k);
    } else {
        writer.write_ones(RICE_ESCAPE_CAP);
        writer.write_bits(z, width);
    }
}

/// Decode a `width`-bit signed integer encoded with `write_rice_esc`.
#[inline]
pub fn read_rice_esc(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcompError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let u = reader.read_unary_ones_capped(RICE_ESCAPE_CAP)?;
    let z = if u < RICE_ESCAPE_CAP {
        let rem = reader.read_bits(k)?;
        let z = ((u as u64) << k) | rem;
        if width < 64 && z >= (1u64 << width) {
            return Err(LpcompError::InvalidHeader("rice value exceeds width"));
        }
        z
    } else {
        reader.read_bits(width)?
    };
    Ok(zigzag_decode(z))
}

/// Exact bit length of `write_rice_esc(value, k, width)`.
#[inline]
pub const fn rice_esc_len(value: i64, k: u32, width: u32) -> u64 {
    let q = zigzag_encode(value) >> k;
    if q < RICE_ESCAPE_CAP as u64 {
        q + 1 + k as u64
    } else {
        RICE_ESCAPE_CAP as u64 + width as u64
    }
}

/// Fast near-optimal Rice parameter search centered around `k_hint` (`k_subexp`).
///
/// Evaluates `k` in `[k_hint.saturating_sub(2)..=(k_hint + 1).min(width - 1)]` in a single pass
/// over `vals` (at most 4 shift-add accumulators, zero heap allocations).
pub fn best_rice_esc_k(
    vals: &[i64],
    valid: &[bool],
    width: u32,
    k_hint: u32,
) -> (u32, u64) {
    let k_lo = k_hint.saturating_sub(2);
    let k_hi = (k_hint + 1).min(width - 1);
    let n_cands = (k_hi - k_lo + 1) as usize;
    let mut totals = [0u64; 4];
    let esc_len = RICE_ESCAPE_CAP as u64 + width as u64;
    let cap = RICE_ESCAPE_CAP as u64;

    let mut i = 0;
    while i < vals.len() {
        if valid[i] {
            let z = zigzag_encode(vals[i]);
            let mut c = 0;
            while c < n_cands {
                let k = k_lo + c as u32;
                let q = z >> k;
                totals[c] += if q < cap { q + 1 + k as u64 } else { esc_len };
                c += 1;
            }
        }
        i += 1;
    }

    let mut best_k = k_lo;
    let mut best_bits = totals[0];
    let mut c = 1;
    while c < n_cands {
        if totals[c] < best_bits {
            best_bits = totals[c];
            best_k = k_lo + c as u32;
        }
        c += 1;
    }
    (best_k, best_bits)
}
