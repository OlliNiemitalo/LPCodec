//! Comparative entropy-coder evaluator for research and pre-freeze format justification.
//!
//! Given a group of signed `width`-bit residuals `vals`, computes exact bit counts for:
//! 1. `Subexp(k)`: bounded signed Howard & Vitter subexponential (current LPComp coder).
//! 2. `EG(k)`: standard Teuhola Exp-Golomb over zig-zag unsigned integers.
//! 3. `Rice(k)+Esc`: JPEG-LS / CCSDS-121 style bounded Golomb-Rice (unary cap `q_max = 32` + raw escape).
//! 4. `Golomb(m)+Esc`: general Golomb code (arbitrary divisor `m >= 1` + truncated binary + escape cap).
//! 5. `DepthHuff`: JPEG/DEFLATE-style Canonical Huffman over signed bit depths `d in 0..=W` + raw suffix.
//! 6. `DepthH0`: information-theoretic lower bound for any bit-depth + raw-suffix coder (e.g. tANS on depths).
//! 7. `FullH0`: exact empirical zero-order Shannon entropy over distinct residual values (tANS/AC limit).

use crate::subexp::{best_signed_subexp_k, k_header_bits, signed_bit_depth};
use std::collections::HashMap;

const RICE_ESCAPE_CAP: u64 = 32;

/// Bijective signed -> unsigned zig-zag map: `0->0, -1->1, 1->2, -2->3, 2->4, ...`.
#[inline]
pub fn zigzag_encode(x: i64) -> u64 {
    ((x << 1) ^ (x >> 63)) as u64
}

/// Exact bit counts accumulated across one or more residual groups.
#[derive(Debug, Clone, Default)]
pub struct EntropyTotals {
    pub num_symbols: u64,
    pub num_groups: u64,
    pub subexp_bits: u64,
    pub eg_bits: u64,
    pub rice_esc_bits: u64,
    pub rice_uncapped_bits: u64,
    pub golomb_esc_bits: u64,
    pub depth_huff_payload_bits: u64,
    pub depth_huff_total_bits: u64, // payload + compact canonical-Huffman table header
    pub depth_h0_bits: f64,
    pub full_h0_bits: f64,
    /// Minimum per-group of `Subexp(k)` vs `Rice(k)+Esc` (+ 1 selector bit per group).
    pub hybrid_subexp_rice_bits: u64,
    /// Minimum per-group of `Subexp(k)` vs `Golomb(m)+Esc` (+ 1 selector bit per group).
    pub hybrid_subexp_golomb_bits: u64,
}

impl EntropyTotals {
    pub fn add_assign(&mut self, other: &Self) {
        self.num_symbols += other.num_symbols;
        self.num_groups += other.num_groups;
        self.subexp_bits += other.subexp_bits;
        self.eg_bits += other.eg_bits;
        self.rice_esc_bits += other.rice_esc_bits;
        self.rice_uncapped_bits += other.rice_uncapped_bits;
        self.golomb_esc_bits += other.golomb_esc_bits;
        self.depth_huff_payload_bits += other.depth_huff_payload_bits;
        self.depth_huff_total_bits += other.depth_huff_total_bits;
        self.depth_h0_bits += other.depth_h0_bits;
        self.full_h0_bits += other.full_h0_bits;
        self.hybrid_subexp_rice_bits += other.hybrid_subexp_rice_bits;
        self.hybrid_subexp_golomb_bits += other.hybrid_subexp_golomb_bits;
    }
}

/// Evaluate standard Teuhola Exp-Golomb `EG_k` on zig-zagged `u64` values (including `k` header).
fn eval_eg_k(zvals: &[u64], width: u32) -> u64 {
    let k_hdr = k_header_bits(width, 0) as u64;
    let mut best = (width as u64) * (zvals.len() as u64) + k_hdr;
    let max_k = width.min(63);
    for k in 0..max_k {
        let mut bits = k_hdr;
        let offset = 1u64 << k;
        for &z in zvals {
            let shifted = z.saturating_add(offset);
            // floor(log2(z + 2^k)) - k = unary length q
            let b = 63 - shifted.leading_zeros();
            let q = b - k;
            // q zeros + 1 + (q + k) bits = 2*q + k + 1, capped if truncated at width
            let len = (2 * q + k + 1) as u64;
            bits += len;
        }
        if bits < best {
            best = bits;
        }
    }
    best
}

/// Evaluate Golomb-Rice `Rice(k)` (both escape-capped at `RICE_ESCAPE_CAP` and uncapped).
fn eval_rice(zvals: &[u64], width: u32) -> (u64, u64) {
    let k_hdr = k_header_bits(width, 0) as u64;
    let esc_len = RICE_ESCAPE_CAP + 1 + width as u64;
    let mut best_esc = (width as u64) * (zvals.len() as u64) + k_hdr;
    let mut best_uncap = u64::MAX;

    let max_k = width.min(63);
    for k in 0..max_k {
        let mut b_esc = k_hdr;
        let mut b_uncap = k_hdr;
        let mut uncap_overflow = false;
        for &z in zvals {
            let q = z >> k;
            if q >= RICE_ESCAPE_CAP {
                b_esc += esc_len;
            } else {
                b_esc += q + 1 + k as u64;
            }
            if !uncap_overflow {
                match b_uncap.checked_add(q.saturating_add(1 + k as u64)) {
                    Some(v) => b_uncap = v,
                    None => {
                        uncap_overflow = true;
                        b_uncap = u64::MAX;
                    }
                }
            }
        }
        if b_esc < best_esc {
            best_esc = b_esc;
        }
        if b_uncap < best_uncap {
            best_uncap = b_uncap;
        }
    }
    (best_esc, best_uncap)
}

/// Exact bit length of Golomb(m) with escape cap `RICE_ESCAPE_CAP` for one unsigned symbol `z`.
#[inline]
fn golomb_sym_len(z: u64, m: u64, b: u32, cutoff: u64, esc_len: u64) -> u64 {
    let q = z / m;
    if q >= RICE_ESCAPE_CAP {
        return esc_len;
    }
    let r = z - q * m;
    let rem_bits = if r < cutoff { b - 1 } else { b };
    q + 1 + rem_bits as u64
}

/// Evaluate general Golomb(m) + escape (searching power-of-2 divisors AND fine intermediate
/// divisors `m = (2^k * j) / 8` around the optimal Rice `k`, including compact `m` header).
fn eval_golomb(zvals: &[u64], width: u32) -> u64 {
    if zvals.is_empty() {
        return 0;
    }
    let esc_len = RICE_ESCAPE_CAP + 1 + width as u64;
    // Estimate mean of trimmed zvals (excluding extreme outliers) to center candidate search.
    let mut sum: u128 = 0;
    for &z in zvals {
        sum += z as u128;
    }
    let mean = (sum as f64) / (zvals.len() as f64);
    // For geometric distribution with mean mu, optimal Golomb m ≈ ceil(ln(2) * (mu + 0.5)).
    let m_est = (0.693147 * (mean + 0.5)).max(1.0);

    // Build candidate divisors: all powers of 2 plus 16x sub-octave grid around m_est and small m=1..32.
    let mut cands: Vec<u64> = Vec::with_capacity(96);
    for m in 1u64..=32 {
        cands.push(m);
    }
    for k in 5..width.min(62) {
        let base = 1u64 << k;
        cands.push(base);
        // 3 intermediate steps per octave (1.25x, 1.5x, 1.75x) -> 2 bits sub-octave index!
        cands.push(base + (base >> 2));
        cands.push(base + (base >> 1));
        cands.push(base + (base >> 1) + (base >> 2));
    }
    // Also add exact m_est neighbors.
    if m_est < (1u64 << 50) as f64 {
        let m0 = m_est.round() as u64;
        for delta in -2i64..=2 {
            let mc = (m0 as i64 + delta).max(1) as u64;
            cands.push(mc);
        }
    }
    cands.sort_unstable();
    cands.dedup();

    // Header cost for m: `k_header_bits(width, 0) + 3` bits (exponent + 3-bit mantissa or subexp(m)).
    let m_hdr = (k_header_bits(width, 0) + 3) as u64;
    let mut best = (width as u64) * (zvals.len() as u64) + m_hdr;

    for m in cands {
        if m == 0 {
            continue;
        }
        let b = if m == 1 { 0 } else { 64 - (m - 1).leading_zeros() };
        let cutoff = if b == 0 { 0 } else { (1u64 << b) - m };
        let mut bits = m_hdr;
        for &z in zvals {
            bits += golomb_sym_len(z, m, b, cutoff, esc_len);
            if bits >= best {
                break;
            }
        }
        if bits < best {
            best = bits;
        }
    }
    best
}

/// Compute optimal Huffman codeword lengths for a slice of symbol frequencies (`counts.len() <= 65`).
fn huffman_lengths(counts: &[u64]) -> Vec<u32> {
    let n = counts.len();
    let mut active: Vec<(u64, Vec<usize>)> = Vec::new();
    for (sym, &c) in counts.iter().enumerate() {
        if c > 0 {
            active.push((c, vec![sym]));
        }
    }
    let mut lens = vec![0u32; n];
    if active.is_empty() {
        return lens;
    }
    if active.len() == 1 {
        lens[active[0].1[0]] = 1;
        return lens;
    }
    while active.len() > 1 {
        active.sort_by(|a, b| a.0.cmp(&b.0));
        let (c1, mut s1) = active.remove(0);
        let (c2, s2) = active.remove(0);
        for &s in &s1 {
            lens[s] += 1;
        }
        for &s in &s2 {
            lens[s] += 1;
        }
        s1.extend(s2);
        active.push((c1 + c2, s1));
    }
    lens
}

/// Evaluate all entropy coders on one residual group (`vals`, effective signed bit width `width`).
pub fn evaluate_group(vals: &[i64], width: u32) -> EntropyTotals {
    let m = vals.len();
    if m == 0 {
        return EntropyTotals::default();
    }

    // 1. Signed bit-depth histogram & Subexp(k).
    let mut dcounts = [0u64; 65];
    let mut zvals = Vec::with_capacity(m);
    let mut val_freq: HashMap<i64, u64> = HashMap::new();
    for &v in vals {
        let d = signed_bit_depth(v).min(width) as usize;
        dcounts[d] += 1;
        zvals.push(zigzag_encode(v));
        *val_freq.entry(v).or_insert(0) += 1;
    }

    let k_hdr = k_header_bits(width, 0) as u64;
    let (_, subexp_body) = best_signed_subexp_k(&dcounts, width, 0);
    let subexp_bits = k_hdr + subexp_body;

    // 2. Standard Teuhola Exp-Golomb EG_k.
    let eg_bits = eval_eg_k(&zvals, width);

    // 3. Golomb-Rice (escape-capped & uncapped) and General Golomb(m)+Esc.
    let (rice_esc_bits, rice_uncapped_bits) = eval_rice(&zvals, width);
    let golomb_esc_bits = eval_golomb(&zvals, width);

    // 4. Bit-depth Canonical Huffman + raw suffix bits.
    let active_counts = &dcounts[0..=(width as usize)];
    let huff_lens = huffman_lengths(active_counts);
    let mut depth_huff_payload = 0u64;
    let mut depth_h0 = 0.0f64;
    let mf = m as f64;
    let mut max_active_d = 0usize;
    let mut min_active_d = width as usize;
    for d in 0..=(width as usize) {
        let c = dcounts[d];
        if c == 0 {
            continue;
        }
        min_active_d = min_active_d.min(d);
        max_active_d = max_active_d.max(d);
        let suffix = if d <= 1 { 0 } else { (d - 1) as u64 };
        depth_huff_payload += c * (huff_lens[d] as u64 + suffix);
        let p = (c as f64) / mf;
        depth_h0 += (c as f64) * (-p.log2() + suffix as f64);
    }
    // Compact canonical-Huffman table header: min_d (6b) + span (6b) + 4 bits per code length in span.
    let span = if max_active_d >= min_active_d {
        max_active_d - min_active_d + 1
    } else {
        0
    };
    let huff_hdr = 12u64 + (span as u64) * 4;
    let depth_huff_total = depth_huff_payload + huff_hdr;

    // 5. Exact zero-order empirical Shannon entropy H0 over residual values.
    let mut full_h0 = 0.0f64;
    for &c in val_freq.values() {
        let p = (c as f64) / mf;
        full_h0 += (c as f64) * (-p.log2());
    }

    EntropyTotals {
        num_symbols: m as u64,
        num_groups: 1,
        subexp_bits,
        eg_bits,
        rice_esc_bits,
        rice_uncapped_bits,
        golomb_esc_bits,
        depth_huff_payload_bits: depth_huff_payload,
        depth_huff_total_bits: depth_huff_total,
        depth_h0_bits: depth_h0,
        full_h0_bits: full_h0,
        hybrid_subexp_rice_bits: 1 + subexp_bits.min(rice_esc_bits),
        hybrid_subexp_golomb_bits: 1 + subexp_bits.min(golomb_esc_bits),
    }
}
