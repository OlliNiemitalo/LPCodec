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

/// Unified accumulator for either 1D entropy-coder or 2D pair-coding evaluations.
#[derive(Debug, Clone)]
pub enum EvalAcc {
    Entropy(EntropyTotals),
    Pairs(PairTotals),
}

impl EvalAcc {
    pub fn empty_like(&self) -> Self {
        match self {
            EvalAcc::Entropy(_) => EvalAcc::Entropy(EntropyTotals::default()),
            EvalAcc::Pairs(_) => EvalAcc::Pairs(PairTotals::default()),
        }
    }

    pub fn record_group(&mut self, vals: &[i64], width: u32) {
        match self {
            EvalAcc::Entropy(t) => t.add_assign(&evaluate_group(vals, width)),
            EvalAcc::Pairs(t) => t.add_assign(&evaluate_pair_group(vals, width)),
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        match (self, other) {
            (EvalAcc::Entropy(a), EvalAcc::Entropy(b)) => a.add_assign(b),
            (EvalAcc::Pairs(a), EvalAcc::Pairs(b)) => a.add_assign(b),
            _ => {}
        }
    }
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

/// Escape cap matching draft `LPC1` (`RICE_ESCAPE_CAP = 16`).
const PAIR_RICE_CAP: u64 = 16;

/// Truncated-binary codeword bit length for `r in 0..alphabet`.
#[inline]
fn trunc_bin_len(r: u64, alphabet: u64) -> u64 {
    if alphabet <= 1 {
        return 0;
    }
    let b = 64 - (alphabet - 1).leading_zeros() as u64;
    let cutoff = (1u64 << b) - alphabet;
    if r < cutoff { b - 1 } else { b }
}

/// Pair-coding ablation & information-theoretic decomposition totals.
#[derive(Debug, Clone, Default)]
pub struct PairTotals {
    pub num_symbols: u64,
    pub num_groups: u64,
    /// Exact draft `LPC1` baseline: `1 + min(Subexp(k), Rice(k)+Esc16)` (incl. headers).
    pub lpc1_hybrid_bits: u64,
    /// Pure `Subexp(k)` (incl. `k` header).
    pub subexp_bits: u64,
    /// Pure `Rice(k)+Esc16` (incl. `k` header).
    pub rice16_bits: u64,
    /// Concrete table-free: half-bit pair-packed Golomb-Rice (`m = 2^k` or `round(sqrt(2)*2^k)`), incl. `k+1` hdr.
    pub pair_half_rice_bits: u64,
    /// Concrete table-free: 1-bit hybrid of `Subexp(k)` vs `PairHalfRice`.
    pub hybrid_pair_half_bits: u64,
    /// Concrete table-free: L1-diamond pair sum `S = q0 + q1` (unary or Rice(1)) + `trunc_bin(q0, S+1)` + `2k`, incl. `k+1` hdr.
    pub pair_sum_rice_bits: u64,
    /// Concrete table-free: best per-group of `Subexp`, `Rice16`, `PairSumRice` (+ 2-bit selector).
    pub hybrid_pair_sum_bits: u64,
    /// Concrete table-free: 2D bit-interleaved Morton `Subexp(k_2d)` (shared `max(d0, d1)` + half-bit `k`), incl. hdr.
    pub pair_morton_subexp_bits: u64,
    /// Concrete table-free: best per-group of `Subexp`, `Rice16`, `PairMortonSubexp` (+ 2-bit selector).
    pub hybrid_pair_morton_bits: u64,
    /// 1D Huffman on single quotient `q in 0..=16` (+ remainders/escapes, 0 header).
    pub q1d_huff_bits: u64,
    /// 1D Shannon entropy `H(q) + k` (+ escapes, 0 header) — exact limit of 1D fractional-bit / rANS on `q`.
    pub q1d_h0_bits: f64,
    /// 2D Huffman on pairs `(q0, q1)` trained ONLY on product marginal `P(q0)*P(q1)` (0 header):
    /// isolates pure marginal discretization reduction (no correlation).
    pub q2d_indep_huff_bits: u64,
    /// 2D Huffman on empirical pairs `(q0, q1)` (0 header, payload only): discretization + pairwise dependence.
    pub q2d_joint_huff_bits: u64,
    /// 2D joint Shannon entropy `0.5 * H(q0, q1) + k` with Miller-Madow finite-sample bias correction (0 header).
    pub q2d_joint_h0_mm_bits: f64,
    /// 1D bit-depth Shannon entropy `H(d) + suffix` (0 header).
    pub depth1d_h0_bits: f64,
    /// 2D joint bit-depth Shannon entropy `0.5 * H(d0, d1) + suffixes` with Miller-Madow correction (0 header).
    pub depth2d_joint_h0_mm_bits: f64,
}

impl PairTotals {
    pub fn add_assign(&mut self, other: &Self) {
        self.num_symbols += other.num_symbols;
        self.num_groups += other.num_groups;
        self.lpc1_hybrid_bits += other.lpc1_hybrid_bits;
        self.subexp_bits += other.subexp_bits;
        self.rice16_bits += other.rice16_bits;
        self.pair_half_rice_bits += other.pair_half_rice_bits;
        self.hybrid_pair_half_bits += other.hybrid_pair_half_bits;
        self.pair_sum_rice_bits += other.pair_sum_rice_bits;
        self.hybrid_pair_sum_bits += other.hybrid_pair_sum_bits;
        self.pair_morton_subexp_bits += other.pair_morton_subexp_bits;
        self.hybrid_pair_morton_bits += other.hybrid_pair_morton_bits;
        self.q1d_huff_bits += other.q1d_huff_bits;
        self.q1d_h0_bits += other.q1d_h0_bits;
        self.q2d_indep_huff_bits += other.q2d_indep_huff_bits;
        self.q2d_joint_huff_bits += other.q2d_joint_huff_bits;
        self.q2d_joint_h0_mm_bits += other.q2d_joint_h0_mm_bits;
        self.depth1d_h0_bits += other.depth1d_h0_bits;
        self.depth2d_joint_h0_mm_bits += other.depth2d_joint_h0_mm_bits;
    }
}

/// Exact `Rice(k)+Esc16` body + `k` header bits, returning `(best_k, total_bits)`.
fn eval_rice16(zvals: &[u64], width: u32) -> (u32, u64) {
    let k_hdr = k_header_bits(width, 0) as u64;
    let esc_len = PAIR_RICE_CAP + width as u64;
    let mut best_k = width.saturating_sub(1);
    let mut best_bits = k_hdr + (width as u64) * (zvals.len() as u64);
    for k in 0..width {
        let mut bits = k_hdr;
        let base = 1 + k as u64;
        for &z in zvals {
            let q = z >> k;
            if q >= PAIR_RICE_CAP {
                bits += esc_len;
            } else {
                bits += q + base;
            }
        }
        if bits < best_bits {
            best_bits = bits;
            best_k = k;
        }
    }
    (best_k, best_bits)
}

/// Half-bit pair-packed Golomb-Rice: evaluates integer `2^k` AND half-octave `m = round(sqrt(2)*2^k)`
/// (packing each non-escaping pair's remainders `(r0, r1)` into `r0 * m + r1` over `[0, m^2)`).
fn eval_pair_half_rice(zvals: &[u64], width: u32, hint_k: u32) -> u64 {
    let hdr = k_header_bits(width, 0) as u64 + 1; // +1 bit for half-step flag
    let esc_len = PAIR_RICE_CAP + width as u64;
    let mut best = hdr + (width as u64) * (zvals.len() as u64);

    // Search integer k around hint_k AND half-step divisors m = round(sqrt(2) * 2^k).
    let k_lo = hint_k.saturating_sub(2);
    let k_hi = (hint_k + 2).min(width.saturating_sub(1));

    // Candidate divisors: exact powers of 2 and half-powers round(sqrt(2) * 2^k).
    let mut cands: Vec<u64> = Vec::with_capacity(12);
    for k in k_lo..=k_hi {
        cands.push(1u64 << k);
        if k < 31 {
            // round(sqrt(2) * 2^k): for k=0 -> 1 (dup), k=1 -> 3, k=2 -> 6, k=3 -> 11, k=4 -> 23, ...
            let m_half = ((1u64 << k) as f64 * std::f64::consts::SQRT_2).round() as u64;
            if m_half > 1 && m_half < (1u64 << 31) {
                cands.push(m_half);
            }
        }
    }
    cands.sort_unstable();
    cands.dedup();

    let n = zvals.len();
    let npairs = n / 2;
    let has_odd = (n & 1) == 1;

    for m in cands {
        let m2 = (m as u128) * (m as u128);
        if m2 >= (1u128 << 63) {
            continue;
        }
        let m2_u64 = m2 as u64;
        let b1 = if m <= 1 { 0 } else { 64 - (m - 1).leading_zeros() as u64 };
        let cut1 = if b1 == 0 { 0 } else { (1u64 << b1) - m };
        let b2 = if m2_u64 <= 1 { 0 } else { 64 - (m2_u64 - 1).leading_zeros() as u64 };
        let cut2 = if b2 == 0 { 0 } else { (1u64 << b2) - m2_u64 };

        let mut bits = hdr;
        let mut i = 0usize;
        while i < npairs {
            let z0 = zvals[2 * i];
            let z1 = zvals[2 * i + 1];
            let q0 = z0 / m;
            let q1 = z1 / m;
            if q0 < PAIR_RICE_CAP && q1 < PAIR_RICE_CAP {
                let r0 = z0 - q0 * m;
                let r1 = z1 - q1 * m;
                let rpair = r0 * m + r1;
                let rem_bits = if rpair < cut2 { b2 - 1 } else { b2 };
                bits += q0 + 1 + q1 + 1 + rem_bits;
            } else {
                bits += if q0 >= PAIR_RICE_CAP {
                    esc_len
                } else {
                    let r0 = z0 - q0 * m;
                    q0 + 1 + if r0 < cut1 { b1 - 1 } else { b1 }
                };
                bits += if q1 >= PAIR_RICE_CAP {
                    esc_len
                } else {
                    let r1 = z1 - q1 * m;
                    q1 + 1 + if r1 < cut1 { b1 - 1 } else { b1 }
                };
            }
            if bits >= best {
                break;
            }
            i += 1;
        }
        if has_odd && bits < best {
            let z = zvals[n - 1];
            let q = z / m;
            bits += if q >= PAIR_RICE_CAP {
                esc_len
            } else {
                let r = z - q * m;
                q + 1 + if r < cut1 { b1 - 1 } else { b1 }
            };
        }
        if bits < best {
            best = bits;
        }
    }
    best
}

/// L1-diamond pair Rice: codes `S = q0 + q1` using either unary (`slope 1`) or `Rice(1)` (`slope 0.5`)
/// + truncated binary `q0 in 0..=S` + `2*k` remainder bits (escape if `S >= 32`).
fn eval_pair_sum_rice(zvals: &[u64], width: u32, hint_k: u32) -> u64 {
    const SUM_CAP: u64 = 32;
    let hdr = k_header_bits(width, 0) as u64 + 1; // +1 bit for slope-1 vs slope-0.5 on S
    let esc_pair_len = SUM_CAP + 2 * width as u64; // slope-1 escape: 32 ones + raw pair
    let esc_pair_half_len = (SUM_CAP / 2) + 2 * width as u64; // slope-0.5 escape: 16 ones + raw pair
    let esc_single_len = PAIR_RICE_CAP + width as u64;

    let n = zvals.len();
    let npairs = n / 2;
    let has_odd = (n & 1) == 1;
    let mut best = hdr + (width as u64) * (n as u64);

    let k_lo = hint_k.saturating_sub(2);
    let k_hi = (hint_k + 2).min(width.saturating_sub(1));

    for k in k_lo..=k_hi {
        let mut b_unary = hdr;
        let mut b_half = hdr;
        let two_k = 2 * k as u64;
        let mut i = 0usize;
        while i < npairs {
            let q0 = zvals[2 * i] >> k;
            let q1 = zvals[2 * i + 1] >> k;
            let s = q0.saturating_add(q1);
            if s >= SUM_CAP {
                b_unary += esc_pair_len;
                b_half += esc_pair_half_len;
            } else {
                let idx_bits = trunc_bin_len(q0, s + 1);
                b_unary += (s + 1) + idx_bits + two_k;
                b_half += ((s >> 1) + 2) + idx_bits + two_k;
            }
            i += 1;
        }
        if has_odd {
            let q = zvals[n - 1] >> k;
            let single = if q >= PAIR_RICE_CAP {
                esc_single_len
            } else {
                q + 1 + k as u64
            };
            b_unary += single;
            b_half += single;
        }
        best = best.min(b_unary).min(b_half);
    }
    best
}

/// 2D bit-interleaved Morton `Subexp(k_2d)` on adjacent pairs `(z0, z1)`:
/// exact bit-depth of `morton(z0, z1)` is `0` if both `0`, `2*d0 - 1` if `d0 > d1`, else `2*d1`.
fn eval_pair_morton_subexp(depths: &[u32], width: u32) -> u64 {
    let n = depths.len();
    let npairs = n / 2;
    let w2 = (2 * width).min(128) as usize;
    let mut counts = vec![0u64; w2 + 1];
    let mut i = 0usize;
    while i < npairs {
        let d0 = depths[2 * i];
        let d1 = depths[2 * i + 1];
        let d2 = if d0 == 0 && d1 == 0 {
            0
        } else if d0 > d1 {
            2 * d0 - 1
        } else {
            2 * d1
        } as usize;
        counts[d2.min(w2)] += 1;
        i += 1;
    }
    // Exact O(2W) convex downward Subexp optimization over 0..w2!
    let m = npairs as u64;
    let mut best_body = (w2 as u64) * m;
    if m > 0 && w2 >= 2 {
        let mut k = w2 - 1;
        let mut bits = (w2 as u64) * m;
        let mut a = counts[w2];
        while k > 0 {
            let a_next = a + counts[k];
            let next_bits = bits + a + a_next - m;
            if next_bits <= bits {
                bits = next_bits;
                a = a_next;
                k -= 1;
            } else {
                break;
            }
        }
        best_body = bits;
    }
    let hdr = k_header_bits(w2 as u32, 0) as u64;
    let odd_bits = if (n & 1) == 1 { width as u64 } else { 0 };
    hdr + best_body + odd_bits
}

/// Evaluate pair-coding schemes & exact 1D/2D information-theoretic decomposition on one group.
pub fn evaluate_pair_group(vals: &[i64], width: u32) -> PairTotals {
    let n = vals.len();
    if n == 0 {
        return PairTotals::default();
    }

    let mut dcounts = [0u64; 65];
    let mut depths = Vec::with_capacity(n);
    let mut zvals = Vec::with_capacity(n);
    for &v in vals {
        let d = signed_bit_depth(v).min(width);
        dcounts[d as usize] += 1;
        depths.push(d);
        zvals.push(zigzag_encode(v));
    }

    let k_hdr = k_header_bits(width, 0) as u64;
    let (_, subexp_body) = best_signed_subexp_k(&dcounts, width, 0);
    let subexp_bits = k_hdr + subexp_body;
    let (rice_k, rice16_bits) = eval_rice16(&zvals, width);
    let lpc1_hybrid_bits = 1 + subexp_bits.min(rice16_bits);

    // Concrete table-free pair codes.
    let pair_half_rice_bits = eval_pair_half_rice(&zvals, width, rice_k);
    let hybrid_pair_half_bits = 1 + subexp_bits.min(pair_half_rice_bits);
    let pair_sum_rice_bits = eval_pair_sum_rice(&zvals, width, rice_k);
    let hybrid_pair_sum_bits = 2 + subexp_bits.min(rice16_bits).min(pair_sum_rice_bits);
    let pair_morton_subexp_bits = eval_pair_morton_subexp(&depths, width);
    let hybrid_pair_morton_bits = 2 + subexp_bits.min(rice16_bits).min(pair_morton_subexp_bits);

    // Information-theoretic 1D vs 2D decomposition on quotients q in 0..=16 at optimal k around rice_k.
    const QN: usize = PAIR_RICE_CAP as usize + 1; // 17 states: 0..15 + 16=escape
    const QN2: usize = QN * QN; // 289 pair states
    let npairs = n / 2;
    let has_odd = (n & 1) == 1;

    let mut best_q1d_h0 = f64::INFINITY;
    let mut best_q1d_huff = u64::MAX;
    let mut best_q2d_indep_huff = u64::MAX;
    let mut best_q2d_joint_huff = u64::MAX;
    let mut best_q2d_joint_h0_mm = f64::INFINITY;

    let k_lo = rice_k.saturating_sub(2);
    let k_hi = (rice_k + 2).min(width.saturating_sub(1));
    let mut q_seq = vec![0usize; n];

    for k in k_lo..=k_hi {
        let mut q1 = [0u64; QN];
        let mut rem_esc_bits = 0u64;
        for (idx, &z) in zvals.iter().enumerate() {
            let q = z >> k;
            if q >= PAIR_RICE_CAP {
                q_seq[idx] = QN - 1;
                q1[QN - 1] += 1;
                rem_esc_bits += width as u64;
            } else {
                q_seq[idx] = q as usize;
                q1[q as usize] += 1;
                rem_esc_bits += k as u64;
            }
        }

        // 1D Shannon entropy H(q) + remainders/escapes.
        let nf = n as f64;
        let mut h1 = 0.0f64;
        for &c in &q1 {
            if c > 0 {
                let p = (c as f64) / nf;
                h1 += (c as f64) * (-p.log2());
            }
        }
        let q1d_h0 = h1 + rem_esc_bits as f64;
        if q1d_h0 < best_q1d_h0 {
            best_q1d_h0 = q1d_h0;
        }

        // 1D Huffman on q.
        let l1 = huffman_lengths(&q1);
        let mut huff1 = rem_esc_bits;
        for s in 0..QN {
            huff1 += q1[s] * (l1[s] as u64);
        }
        if huff1 < best_q1d_huff {
            best_q1d_huff = huff1;
        }

        if npairs == 0 {
            best_q2d_indep_huff = best_q2d_indep_huff.min(huff1);
            best_q2d_joint_huff = best_q2d_joint_huff.min(huff1);
            best_q2d_joint_h0_mm = best_q2d_joint_h0_mm.min(q1d_h0);
            continue;
        }

        // Actual adjacent pair histogram (q0, q1).
        let mut q2 = [0u64; QN2];
        let mut i = 0usize;
        while i < npairs {
            q2[q_seq[2 * i] * QN + q_seq[2 * i + 1]] += 1;
            i += 1;
        }

        // Odd trailing symbol coded with 1D Huffman / H0.
        let odd_huff = if has_odd { l1[q_seq[n - 1]] as u64 } else { 0 };
        let odd_h0 = if has_odd {
            let p = (q1[q_seq[n - 1]] as f64) / nf;
            -p.log2()
        } else {
            0.0
        };

        // 2D Huffman trained ONLY on independent product distribution P(q0)*P(q1) (pure discretization!).
        let mut prod_weights = [0u64; QN2];
        for a in 0..QN {
            if q1[a] == 0 {
                continue;
            }
            for b in 0..QN {
                if q1[b] == 0 {
                    continue;
                }
                // Scale safely to avoid overflow while preserving exact rank ratios.
                prod_weights[a * QN + b] = q1[a].saturating_mul(q1[b]).max(1);
            }
        }
        let l2_indep = huffman_lengths(&prod_weights);
        let mut huff2_indep = rem_esc_bits + odd_huff;
        for s in 0..QN2 {
            if q2[s] > 0 {
                huff2_indep += q2[s] * (l2_indep[s] as u64);
            }
        }
        if huff2_indep < best_q2d_indep_huff {
            best_q2d_indep_huff = huff2_indep;
        }

        // 2D Huffman trained on empirical joint pairs (q0, q1).
        let l2_joint = huffman_lengths(&q2);
        let mut huff2_joint = rem_esc_bits + odd_huff;
        for s in 0..QN2 {
            if q2[s] > 0 {
                huff2_joint += q2[s] * (l2_joint[s] as u64);
            }
        }
        if huff2_joint < best_q2d_joint_huff {
            best_q2d_joint_huff = huff2_joint;
        }

        // 2D joint Shannon entropy with Miller-Madow finite-sample bias correction:
        // H_true >= H_hat + (K_obs - 1) / (2 * N_pairs * ln 2) -> total bits add (K_obs - 1) / (2 * ln 2).
        let npf = npairs as f64;
        let mut h2 = 0.0f64;
        let mut k_obs = 0u64;
        for &c in &q2 {
            if c > 0 {
                k_obs += 1;
                let p = (c as f64) / npf;
                h2 += (c as f64) * (-p.log2());
            }
        }
        let mm_corr = if k_obs > 1 {
            ((k_obs - 1) as f64) / (2.0 * std::f64::consts::LN_2)
        } else {
            0.0
        };
        let q2d_h0_mm = (h2 + mm_corr) + odd_h0 + rem_esc_bits as f64;
        // True joint entropy cannot exceed 2 * H_1D (clamp Miller-Madow overshoot on tiny groups).
        let q2d_h0_mm = q2d_h0_mm.min(q1d_h0);
        if q2d_h0_mm < best_q2d_joint_h0_mm {
            best_q2d_joint_h0_mm = q2d_h0_mm;
        }
    }

    // 1D vs 2D bit-depth entropy decomposition (with Miller-Madow correction).
    let nf = n as f64;
    let mut depth1d_h0 = 0.0f64;
    let mut suffix_bits = 0u64;
    for d in 0..=(width as usize) {
        let c = dcounts[d];
        if c > 0 {
            let p = (c as f64) / nf;
            let suf = if d <= 1 { 0 } else { (d - 1) as u64 };
            suffix_bits += c * suf;
            depth1d_h0 += (c as f64) * (-p.log2() + suf as f64);
        }
    }
    let depth2d_joint_h0_mm = if npairs == 0 {
        depth1d_h0
    } else {
        let mut d2_map: HashMap<u32, u64> = HashMap::new();
        let mut i = 0usize;
        while i < npairs {
            let key = (depths[2 * i] << 8) | depths[2 * i + 1];
            *d2_map.entry(key).or_insert(0) += 1;
            i += 1;
        }
        let npf = npairs as f64;
        let mut h2 = 0.0f64;
        for &c in d2_map.values() {
            let p = (c as f64) / npf;
            h2 += (c as f64) * (-p.log2());
        }
        let k_obs = d2_map.len() as u64;
        let mm_corr = if k_obs > 1 {
            ((k_obs - 1) as f64) / (2.0 * std::f64::consts::LN_2)
        } else {
            0.0
        };
        let odd_d = if has_odd {
            let p = (dcounts[depths[n - 1] as usize] as f64) / nf;
            -p.log2()
        } else {
            0.0
        };
        (h2 + mm_corr + odd_d + suffix_bits as f64).min(depth1d_h0)
    };

    PairTotals {
        num_symbols: n as u64,
        num_groups: 1,
        lpc1_hybrid_bits,
        subexp_bits,
        rice16_bits,
        pair_half_rice_bits,
        hybrid_pair_half_bits,
        pair_sum_rice_bits,
        hybrid_pair_sum_bits,
        pair_morton_subexp_bits,
        hybrid_pair_morton_bits,
        q1d_huff_bits: best_q1d_huff,
        q1d_h0_bits: best_q1d_h0,
        q2d_indep_huff_bits: best_q2d_indep_huff,
        q2d_joint_huff_bits: best_q2d_joint_huff,
        q2d_joint_h0_mm_bits: best_q2d_joint_h0_mm,
        depth1d_h0_bits: depth1d_h0,
        depth2d_joint_h0_mm_bits: depth2d_joint_h0_mm,
    }
}

