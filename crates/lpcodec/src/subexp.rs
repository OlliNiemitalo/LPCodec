use crate::bitstream::{BitReader, BitWriter};
use crate::error::LpcodecError;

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
) -> Result<i64, LpcodecError> {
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
) -> Result<u64, LpcodecError> {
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

/// Unary escape cap for bounded signed Golomb-Rice coding (`LPCodec1`).
///
/// Using `cap = 16 = 2^4` enables **100% bit-exact** single-pass Rice `k`-selection for all
/// `k in 0..W` from a compact `(exponent, 3-bit mantissa)` histogram (`<= 496` bins for 64-bit,
/// `112` bins for 16-bit) alongside exact `Subexp(k)` selection — zero second scan over residuals.
pub const RICE_ESCAPE_CAP: u32 = 16;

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
) -> Result<i64, LpcodecError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let u = reader.read_unary_ones_capped(RICE_ESCAPE_CAP)?;
    let z = if u < RICE_ESCAPE_CAP {
        let rem = reader.read_bits(k)?;
        let z = ((u as u64) << k) | rem;
        if width < 64 && z >= (1u64 << width) {
            return Err(LpcodecError::InvalidHeader("rice value exceeds width"));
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

/// Maximum bin count of the exact `(exponent, 3-bit mantissa)` histogram (`W <= 64`: `8 + 61*8 = 496`).
pub const MANTISSA_HIST_MAX_BINS: usize = 496;

/// Active bin count for effective word width `width` (`1..=64`).
#[inline]
pub const fn mantissa_hist_len(width: u32) -> usize {
    if width <= 3 {
        1usize << width
    } else {
        (width as usize - 2) << 3
    }
}

/// Map unsigned `z` (`0 <= z < 2^W`) to its exact `(exponent, 3-bit mantissa)` bin index:
/// - `z < 8` => `z`
/// - `z >= 8` (`b = floor(log2(z)) >= 3`) => `((b - 2) << 3) | ((z >> (b - 3)) & 7)`.
#[inline]
pub const fn mantissa_bin(z: u64) -> usize {
    if z < 8 {
        z as usize
    } else {
        let b = 63 - z.leading_zeros();
        let m = ((z >> (b - 3)) & 7) as usize;
        ((b as usize - 2) << 3) | m
    }
}

/// Unified single-pass `(exponent, 3-bit mantissa)` histogram yielding **100% exact** optimal `k`
/// and exact total bit counts for **both** `Subexp(k)` and `Rice(k)+Esc` (`cap = 16`) across all
/// `k in 0..width`, with zero second pass over the residual array.
pub struct DualEntropyHist {
    bins: [u64; MANTISSA_HIST_MAX_BINS],
    active_len: usize,
    max_bin: usize,
    width: u32,
    total: u64,
}

impl DualEntropyHist {
    #[inline]
    pub fn new(width: u32) -> Self {
        Self {
            bins: [0u64; MANTISSA_HIST_MAX_BINS],
            active_len: mantissa_hist_len(width),
            max_bin: 0,
            width,
            total: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, width: u32) {
        let mut i = 0;
        let end = self.max_bin;
        while i <= end {
            self.bins[i] = 0;
            i += 1;
        }
        self.active_len = mantissa_hist_len(width);
        self.max_bin = 0;
        self.width = width;
        self.total = 0;
    }

    #[inline]
    pub fn push(&mut self, value: i64) {
        let z = zigzag_encode(value);
        let bin = mantissa_bin(z);
        debug_assert!(bin < self.active_len);
        self.bins[bin] += 1;
        if bin > self.max_bin {
            self.max_bin = bin;
        }
        self.total += 1;
    }

    #[inline]
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Compute exact `((subexp_k, subexp_bits), (rice_k, rice_bits))` over all `k in 0..width`
    /// purely from the accumulated histogram (O(max_d) time, independent of sample count).
    pub fn solve_both(&self) -> ((u32, u64), (u32, u64)) {
        let w = self.width;
        let m = self.total;
        if m == 0 || w == 0 {
            return ((0, 0), (0, 0));
        }

        let wu = w as usize;
        let max_d = if self.max_bin == 0 {
            0usize
        } else if self.max_bin == 1 {
            1
        } else if self.max_bin < 4 {
            2
        } else if self.max_bin < 8 {
            3
        } else {
            ((self.max_bin >> 3) + 3).min(wu)
        };

        // 1. Collapse sub-bins up to `max_d` into exact bit-depth counts `dcounts` and
        //    weighted quotient sums `s2, s4, s8` for O(1)-per-k Rice evaluation.
        let mut dcounts = [0u64; 65];
        let mut s2 = [0u64; 64];
        let mut s4 = [0u64; 64];
        let mut s8 = [0u64; 64];

        dcounts[0] = self.bins[0];
        if max_d >= 1 {
            dcounts[1] = self.bins[1];
        }
        if max_d >= 2 {
            dcounts[2] = self.bins[2] + self.bins[3];
            s2[1] = 2 * self.bins[2] + 3 * self.bins[3];
        }
        if max_d >= 3 {
            let c4 = self.bins[4];
            let c5 = self.bins[5];
            let c6 = self.bins[6];
            let c7 = self.bins[7];
            dcounts[3] = c4 + c5 + c6 + c7;
            s2[2] = 2 * (c4 + c5) + 3 * (c6 + c7);
            s4[2] = 4 * c4 + 5 * c5 + 6 * c6 + 7 * c7;
        }
        let mut b = 3usize;
        while b < max_d {
            let base = (b - 2) << 3;
            let c0 = self.bins[base];
            let c1 = self.bins[base + 1];
            let c2 = self.bins[base + 2];
            let c3 = self.bins[base + 3];
            let c4 = self.bins[base + 4];
            let c5 = self.bins[base + 5];
            let c6 = self.bins[base + 6];
            let c7 = self.bins[base + 7];
            let lo4 = c0 + c1 + c2 + c3;
            let hi4 = c4 + c5 + c6 + c7;
            dcounts[b + 1] = lo4 + hi4;
            s2[b] = 2 * lo4 + 3 * hi4;
            s4[b] = 4 * (c0 + c1) + 5 * (c2 + c3) + 6 * (c4 + c5) + 7 * (c6 + c7);
            s8[b] = 8 * c0 + 9 * c1 + 10 * c2 + 11 * c3 + 12 * c4 + 13 * c5 + 14 * c6 + 15 * c7;
            b += 1;
        }

        // Exact O(W) convex Subexp(k) minimization.
        let sub_res = best_signed_subexp_k(&dcounts, w, 0);

        // 2. Prefix sums over bit depths up to `max_d` for O(1) below/above counts in Rice(k)+Esc.
        let mut pref = [0u64; 66];
        let mut d = 0usize;
        while d <= max_d {
            pref[d + 1] = pref[d] + dcounts[d];
            d += 1;
        }
        // For k >= max_d, every sample has z < 2^k (q = 0) so cost = m*(1+k) strictly increases.
        let k_limit = if max_d < wu { max_d + 1 } else { wu };

        let esc_len = RICE_ESCAPE_CAP as u64 + w as u64;
        let mut best_rk = 0u32;
        let mut best_rbits = u64::MAX;

        let mut k = 0usize;
        while k < k_limit {
            let mut sum_q = dcounts[k + 1];
            if k + 1 < max_d {
                sum_q += s2[k + 1];
            }
            if k + 2 < max_d {
                sum_q += s4[k + 2];
            }
            if k + 3 < max_d {
                sum_q += s8[k + 3];
            }
            let non_esc_idx = if k + 4 <= max_d { k + 4 } else { max_d };
            let n_non_esc = pref[non_esc_idx + 1];
            let n_esc = m - n_non_esc;
            let bits = sum_q + n_non_esc * ((k as u64) + 1) + n_esc * esc_len;
            if bits < best_rbits {
                best_rbits = bits;
                best_rk = k as u32;
            }
            k += 1;
        }

        (sub_res, (best_rk, best_rbits))
    }
}
