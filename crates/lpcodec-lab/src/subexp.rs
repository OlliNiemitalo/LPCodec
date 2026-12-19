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
#[inline(always)]
pub fn write_signed_subexp(writer: &mut BitWriter, value: i64, k: u32, width: u32) {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let d = signed_bit_depth(value).min(width);
    if d <= k {
        if k < 63 {
            let v_mask = if k == 0 { 0 } else { (value as u64) & ((1u64 << k) - 1) };
            writer.write_bits(v_mask << 1, k + 1);
        } else {
            writer.write_bit(false);
            writer.write_bits(value as u64, k);
        }
    } else if d == width {
        let tot = 2 * width - k - 1;
        let u = width - k;
        if tot <= 64 && u < 64 {
            let ones = (1u64 << u) - 1;
            let suf = if width == 1 {
                0
            } else {
                (value as u64) & ((1u64 << (width - 1)) - 1)
            };
            writer.write_bits(ones | (suf << u), tot);
        } else {
            writer.write_ones(u);
            writer.write_bits(value as u64, width - 1);
        }
    } else {
        let tot = 2 * d - k;
        let u = d - k;
        if tot <= 64 && u < 63 {
            let ones = (1u64 << u) - 1;
            let suf = if d == 1 {
                0
            } else {
                (value as u64) & ((1u64 << (d - 1)) - 1)
            };
            writer.write_bits(ones | (suf << (u + 1)), tot);
        } else {
            writer.write_ones(u);
            writer.write_bit(false);
            writer.write_bits(value as u64, d - 1);
        }
    }
}

#[cold]
#[inline(never)]
fn read_signed_subexp_slow(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcodecError> {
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

/// Decode a `width`-bit signed integer encoded with `write_signed_subexp`.
#[inline(always)]
pub fn read_signed_subexp(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcodecError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    if k < 28 {
        reader.ensure_refill_min(32);
        let acc = reader.peek_acc();
        let avail = reader.avail_bits();
        let u_fast = acc.trailing_ones();
        if u_fast == 0 {
            if k + 1 <= avail {
                reader.consume_avail(k + 1);
                if k == 0 {
                    return Ok(0);
                }
                let raw = (acc >> 1) & ((1u64 << k) - 1);
                return Ok(sign_extend(raw, k));
            }
        } else {
            let max_ones = width - k;
            if u_fast < max_ones {
                let d = k + u_fast;
                let tot = u_fast + d;
                if tot <= avail {
                    reader.consume_avail(tot);
                    if d == 1 {
                        return Ok(-1);
                    }
                    let suf_bits = d - 1;
                    let suffix = (acc >> (u_fast + 1)) & ((1u64 << suf_bits) - 1);
                    let sign_bit = ((suffix >> (d - 2)) & 1) ^ 1;
                    let full = suffix | (sign_bit << (d - 1));
                    return Ok(sign_extend(full, d));
                }
            }
        }
    }
    read_signed_subexp_slow(reader, k, width)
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

/// Unary escape cap for bounded signed Golomb-Rice coding (`LPCodec1` parity).
pub const RICE_ESCAPE_CAP: u32 = 16;

/// Bijective signed -> unsigned zig-zag map on `W`-bit sign-extended `i64`.
#[inline]
pub const fn zigzag_encode(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

/// Inverse of `zigzag_encode`.
#[inline]
pub const fn zigzag_decode(z: u64) -> i64 {
    ((z >> 1) as i64) ^ -((z & 1) as i64)
}

/// Encode a `width`-bit signed integer with escape-bounded Golomb-Rice (`k in 0..width`).
#[inline(always)]
pub fn write_rice_esc(writer: &mut BitWriter, value: i64, k: u32, width: u32) {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    let z = zigzag_encode(value);
    let q = z >> k;
    if q < RICE_ESCAPE_CAP as u64 {
        let q32 = q as u32;
        let tot = q32 + 1 + k;
        if tot <= 64 {
            let ones = (1u64 << q32) - 1;
            let rem = if k == 0 { 0 } else { z & ((1u64 << k) - 1) };
            writer.write_bits(ones | (rem << (q32 + 1)), tot);
        } else {
            if q32 > 0 {
                writer.write_ones(q32);
            }
            writer.write_bit(false);
            writer.write_bits(z, k);
        }
    } else if RICE_ESCAPE_CAP + width <= 64 {
        let ones = (1u64 << RICE_ESCAPE_CAP) - 1;
        let zm = if width == 64 { z } else { z & ((1u64 << width) - 1) };
        writer.write_bits(ones | (zm << RICE_ESCAPE_CAP), RICE_ESCAPE_CAP + width);
    } else {
        writer.write_ones(RICE_ESCAPE_CAP);
        writer.write_bits(z, width);
    }
}

#[cold]
#[inline(never)]
fn read_rice_esc_slow(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcodecError> {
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

/// Decode a `width`-bit signed integer encoded with `write_rice_esc`.
#[inline(always)]
pub fn read_rice_esc(
    reader: &mut BitReader<'_>,
    k: u32,
    width: u32,
) -> Result<i64, LpcodecError> {
    debug_assert!((1..=64).contains(&width));
    debug_assert!(k < width);
    if k <= 15 {
        reader.ensure_refill_min(32);
        let acc = reader.peek_acc();
        let avail = reader.avail_bits();
        let u_fast = acc.trailing_ones();
        if u_fast < RICE_ESCAPE_CAP {
            let tot = u_fast + 1 + k;
            if tot <= avail {
                let rem = if k == 0 {
                    0
                } else {
                    (acc >> (u_fast + 1)) & ((1u64 << k) - 1)
                };
                let z = ((u_fast as u64) << k) | rem;
                if width == 64 || z < (1u64 << width) {
                    reader.consume_avail(tot);
                    return Ok(zigzag_decode(z));
                }
            }
        }
    }
    read_rice_esc_slow(reader, k, width)
}

/// Maximum bin count of the exact `(exponent, 3-bit mantissa)` histogram (`W <= 64`: `8 + 61*8 = 496`).
pub const MANTISSA_HIST_MAX_BINS: usize = 496;

#[inline]
pub const fn mantissa_hist_len(width: u32) -> usize {
    if width <= 3 {
        1usize << width
    } else {
        (width as usize - 2) << 3
    }
}

#[inline(always)]
pub const fn mantissa_bin(z: u64) -> usize {
    let s = 60 - (z | 8).leading_zeros();
    ((s as usize) << 3) + ((z >> s) as usize)
}

#[derive(Clone)]
enum HistBins {
    Inline([u64; 64]),
    Heap(Vec<u64>),
}

impl HistBins {
    #[inline(always)]
    fn new(active_len: usize) -> Self {
        if active_len <= 64 {
            Self::Inline([0u64; 64])
        } else {
            Self::Heap(vec![0u64; active_len])
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::Inline(a) => a,
            Self::Heap(v) => v,
        }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(a) => a,
            Self::Heap(v) => v,
        }
    }
}

/// Single-pass `(exponent, 3-bit mantissa)` histogram yielding exact optimal `k` and bit counts
/// for both `Subexp(k)` and `Rice(k)+Esc16` across `k in k_min..width`.
#[derive(Clone)]
pub struct DualEntropyHist {
    bins: HistBins,
    active_len: usize,
    width: u32,
    total: u64,
}

impl DualEntropyHist {
    #[inline]
    pub fn new(width: u32) -> Self {
        let active_len = mantissa_hist_len(width);
        Self {
            bins: HistBins::new(active_len),
            active_len,
            width,
            total: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, width: u32) {
        let new_len = mantissa_hist_len(width);
        match &mut self.bins {
            HistBins::Inline(a) => {
                if new_len <= 64 {
                    a[..self.active_len.max(new_len).min(64)].fill(0);
                } else {
                    self.bins = HistBins::Heap(vec![0u64; new_len]);
                }
            }
            HistBins::Heap(v) => {
                if new_len > v.len() {
                    v.fill(0);
                    v.resize(new_len, 0);
                } else {
                    v[..self.active_len.max(new_len)].fill(0);
                }
            }
        }
        self.active_len = new_len;
        self.width = width;
        self.total = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, value: i64) {
        let z = zigzag_encode(value);
        let bin = mantissa_bin(z).min(self.active_len.saturating_sub(1));
        self.bins.as_mut_slice()[bin] += 1;
        self.total += 1;
    }

    #[inline]
    pub fn push_slice(&mut self, vals: &[i64]) {
        let max_idx = self.active_len.saturating_sub(1);
        let slice = self.bins.as_mut_slice();
        for &v in vals {
            let z = zigzag_encode(v);
            let bin = mantissa_bin(z).min(max_idx);
            slice[bin] += 1;
        }
        self.total += vals.len() as u64;
    }

    #[inline]
    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn solve_both(&self, k_min: u32) -> ((u32, u64), (u32, u64)) {
        let w = self.width;
        let k_min_eff = k_min.min(w.saturating_sub(1));
        let m = self.total;
        if m == 0 || w == 0 {
            return ((k_min_eff, 0), (k_min_eff, 0));
        }

        let bins = &self.bins.as_slice()[..self.active_len];
        let max_bin = bins.iter().rposition(|&c| c != 0).unwrap_or(0);
        let wu = w as usize;
        let max_d = if max_bin == 0 {
            0usize
        } else if max_bin == 1 {
            1
        } else if max_bin < 4 {
            2
        } else if max_bin < 8 {
            3
        } else {
            ((max_bin >> 3) + 3).min(wu)
        };

        let mut dcounts = [0u64; 65];
        let mut s2 = [0u64; 64];
        let mut s4 = [0u64; 64];
        let mut s8 = [0u64; 64];

        dcounts[0] = bins[0];
        if max_d >= 1 {
            dcounts[1] = bins[1];
        }
        if max_d >= 2 {
            dcounts[2] = bins[2] + bins[3];
            s2[1] = 2 * bins[2] + 3 * bins[3];
        }
        if max_d >= 3 {
            let c4 = bins[4];
            let c5 = bins[5];
            let c6 = bins[6];
            let c7 = bins[7];
            dcounts[3] = c4 + c5 + c6 + c7;
            s2[2] = 2 * (c4 + c5) + 3 * (c6 + c7);
            s4[2] = 4 * c4 + 5 * c5 + 6 * c6 + 7 * c7;
        }
        let mut b = 3usize;
        while b < max_d {
            let base = (b - 2) << 3;
            let c0 = bins[base];
            let c1 = bins[base + 1];
            let c2 = bins[base + 2];
            let c3 = bins[base + 3];
            let c4 = bins[base + 4];
            let c5 = bins[base + 5];
            let c6 = bins[base + 6];
            let c7 = bins[base + 7];
            let lo4 = c0 + c1 + c2 + c3;
            let hi4 = c4 + c5 + c6 + c7;
            dcounts[b + 1] = lo4 + hi4;
            s2[b] = 2 * lo4 + 3 * hi4;
            s4[b] = 4 * (c0 + c1) + 5 * (c2 + c3) + 6 * (c4 + c5) + 7 * (c6 + c7);
            s8[b] = 8 * c0 + 9 * c1 + 10 * c2 + 11 * c3 + 12 * c4 + 13 * c5 + 14 * c6 + 15 * c7;
            b += 1;
        }

        let sub_res = best_signed_subexp_k(&dcounts, w, k_min_eff);

        let mut pref = [0u64; 66];
        for d in 0..=max_d {
            pref[d + 1] = pref[d] + dcounts[d];
        }
        let k_start = k_min_eff as usize;
        let k_limit = (if max_d < wu { max_d + 1 } else { wu }).max(k_start + 1).min(wu);

        let esc_len = RICE_ESCAPE_CAP as u64 + w as u64;
        let mut best_rk = k_min_eff;
        let mut best_rbits = u64::MAX;

        for k in k_start..k_limit {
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
            let non_esc_idx = (k + 4).min(max_d);
            let n_non_esc = pref[non_esc_idx + 1];
            let n_esc = m - n_non_esc;
            let bits = sum_q + n_non_esc * ((k as u64) + 1) + n_esc * esc_len;
            if bits < best_rbits {
                best_rbits = bits;
                best_rk = k as u32;
            }
        }

        (sub_res, (best_rk, best_rbits))
    }
}
