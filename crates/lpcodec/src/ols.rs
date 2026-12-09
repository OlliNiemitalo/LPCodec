//! Isolated floating-point OLS parameter estimation oracle for `LPCodec1`.
//!
//! All functions in this module are pure encoder heuristics whose outputs pass through
//! deterministic integer sanitizers (`sanitize_ar2` / clamping) before affecting the bitstream.
//! In Verus verification, this module sits behind `#[verifier::external_body]`.

use crate::predictor::{Ar2Coefs, COEF_DIVISOR, sanitize_ar2};

/// Complete-tuple Gram accumulator for 2nd-order linear prediction `y[t] ≈ c1*y[t-1] + c2*y[t-2]`.
///
/// Tracks both standard unweighted L2 outer products (`g*`, `b*`) and unit-sphere / Cauchy-normalized
/// outer products (`rg*`, `rb*`, bounding per-triple leverage to `<= 1.0` so a single `10^8` cosmic ray
/// or sharp step discontinuity cannot hijack `(c1, c2)` across the entire sub-chunk).
#[derive(Debug, Clone, Default)]
pub(crate) struct Ar2Gram {
    g11: f64,
    g12: f64,
    g22: f64,
    b1: f64,
    b2: f64,
    rg11: f64,
    rg12: f64,
    rg22: f64,
    rb1: f64,
    rb2: f64,
    count: u64,
}

impl Ar2Gram {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Accumulate a single complete valid triple `(y_t2, y_t1, y_t)`.
    #[inline]
    pub(crate) fn push(&mut self, y_t2: i64, y_t1: i64, y_t: i64) {
        let x1 = y_t1 as f64;
        let x2 = y_t2 as f64;
        let y = y_t as f64;
        let x1_sq = x1 * x1;
        let x2_sq = x2 * x2;
        let y_sq = y * y;
        self.g11 += x1_sq;
        self.g12 += x1 * x2;
        self.g22 += x2_sq;
        self.b1 += x1 * y;
        self.b2 += x2 * y;
        // Streaming directional / Cauchy weight: bounds any extreme spike's outer product to <= 1.0!
        let w = 1.0 / (1.0 + x1_sq + x2_sq + y_sq);
        if w.is_finite() {
            self.rg11 += w * x1_sq;
            self.rg12 += w * (x1 * x2);
            self.rg22 += w * x2_sq;
            self.rb1 += w * (x1 * y);
            self.rb2 += w * (x2 * y);
        }
        self.count += 1;
    }

    #[inline(always)]
    fn merge_pair(
        &mut self,
        g11: [f64; 2],
        g12: [f64; 2],
        g22: [f64; 2],
        b1: [f64; 2],
        b2: [f64; 2],
        rg11: [f64; 2],
        rg12: [f64; 2],
        rg22: [f64; 2],
        rb1: [f64; 2],
        rb2: [f64; 2],
        vec_cnt: u64,
    ) {
        self.g11 += g11[0] + g11[1];
        self.g12 += g12[0] + g12[1];
        self.g22 += g22[0] + g22[1];
        self.b1 += b1[0] + b1[1];
        self.b2 += b2[0] + b2[1];
        for l in 0..2 {
            if rg11[l].is_finite()
                && rg12[l].is_finite()
                && rg22[l].is_finite()
                && rb1[l].is_finite()
                && rb2[l].is_finite()
            {
                self.rg11 += rg11[l];
                self.rg12 += rg12[l];
                self.rg22 += rg22[l];
                self.rb1 += rb1[l];
                self.rb2 += rb2[l];
            }
        }
        self.count += vec_cnt;
    }

    /// Unit-stride, register-resident 2-wide SIMD (`mulpd`/`addpd`/`divpd`, `cvtdq2pd` for `width <= 32`)
    /// Gram accumulation for an `all_valid` block (`vals[base .. base + axis_len * inner]`).
    pub(crate) fn push_block_all_valid(
        &mut self,
        vals: &[i64],
        base: usize,
        axis_len: usize,
        inner: usize,
        width: u32,
    ) {
        if axis_len < 3 || inner == 0 {
            return;
        }
        let mut g11 = [0.0f64; 2];
        let mut g12 = [0.0f64; 2];
        let mut g22 = [0.0f64; 2];
        let mut b1 = [0.0f64; 2];
        let mut b2 = [0.0f64; 2];
        let mut rg11 = [0.0f64; 2];
        let mut rg12 = [0.0f64; 2];
        let mut rg22 = [0.0f64; 2];
        let mut rb1 = [0.0f64; 2];
        let mut rb2 = [0.0f64; 2];
        let mut vec_cnt = 0u64;

        macro_rules! acc2 {
            ($x2:expr, $x1:expr, $y:expr) => {{
                let x2: [f64; 2] = $x2;
                let x1: [f64; 2] = $x1;
                let y: [f64; 2] = $y;
                let x1_sq = [x1[0] * x1[0], x1[1] * x1[1]];
                let x2_sq = [x2[0] * x2[0], x2[1] * x2[1]];
                let y_sq = [y[0] * y[0], y[1] * y[1]];
                let x1x2 = [x1[0] * x2[0], x1[1] * x2[1]];
                let x1y = [x1[0] * y[0], x1[1] * y[1]];
                let x2y = [x2[0] * y[0], x2[1] * y[1]];
                let den = [
                    1.0 + x1_sq[0] + x2_sq[0] + y_sq[0],
                    1.0 + x1_sq[1] + x2_sq[1] + y_sq[1],
                ];
                let w = [1.0 / den[0], 1.0 / den[1]];
                for l in 0..2 {
                    g11[l] += x1_sq[l];
                    g12[l] += x1x2[l];
                    g22[l] += x2_sq[l];
                    b1[l] += x1y[l];
                    b2[l] += x2y[l];
                    rg11[l] += w[l] * x1_sq[l];
                    rg12[l] += w[l] * x1x2[l];
                    rg22[l] += w[l] * x2_sq[l];
                    rb1[l] += w[l] * x1y[l];
                    rb2[l] += w[l] * x2y[l];
                }
            }};
        }

        if inner == 1 {
            let slice = &vals[base..base + axis_len];
            let n = axis_len - 2;
            let pairs = n & !1;
            if pairs > 0 {
                let s2 = &slice[..pairs];
                let s1 = &slice[1..1 + pairs];
                let s0 = &slice[2..2 + pairs];
                if width <= 32 {
                    for ((a2, a1), a0) in s2.chunks_exact(2).zip(s1.chunks_exact(2)).zip(s0.chunks_exact(2)) {
                        acc2!(
                            [(a2[0] as i32) as f64, (a2[1] as i32) as f64],
                            [(a1[0] as i32) as f64, (a1[1] as i32) as f64],
                            [(a0[0] as i32) as f64, (a0[1] as i32) as f64]
                        );
                    }
                } else {
                    for ((a2, a1), a0) in s2.chunks_exact(2).zip(s1.chunks_exact(2)).zip(s0.chunks_exact(2)) {
                        acc2!(
                            [a2[0] as f64, a2[1] as f64],
                            [a1[0] as f64, a1[1] as f64],
                            [a0[0] as f64, a0[1] as f64]
                        );
                    }
                }
                vec_cnt = pairs as u64;
            }
            self.merge_pair(g11, g12, g22, b1, b2, rg11, rg12, rg22, rb1, rb2, vec_cnt);
            if pairs < n {
                self.push(slice[pairs], slice[pairs + 1], slice[pairs + 2]);
            }
            return;
        }

        let pairs = inner & !1;
        let has_tail = pairs < inner;
        if width <= 32 {
            let mut t = 2usize;
            while t < axis_len {
                let r2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
                let r1 = &vals[base + (t - 1) * inner..base + t * inner];
                let r0 = &vals[base + t * inner..base + (t + 1) * inner];
                for ((a2, a1), a0) in r2[..pairs]
                    .chunks_exact(2)
                    .zip(r1[..pairs].chunks_exact(2))
                    .zip(r0[..pairs].chunks_exact(2))
                {
                    acc2!(
                        [(a2[0] as i32) as f64, (a2[1] as i32) as f64],
                        [(a1[0] as i32) as f64, (a1[1] as i32) as f64],
                        [(a0[0] as i32) as f64, (a0[1] as i32) as f64]
                    );
                }
                vec_cnt += pairs as u64;
                if has_tail {
                    self.push(r2[pairs], r1[pairs], r0[pairs]);
                }
                t += 1;
            }
        } else {
            let mut t = 2usize;
            while t < axis_len {
                let r2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
                let r1 = &vals[base + (t - 1) * inner..base + t * inner];
                let r0 = &vals[base + t * inner..base + (t + 1) * inner];
                for ((a2, a1), a0) in r2[..pairs]
                    .chunks_exact(2)
                    .zip(r1[..pairs].chunks_exact(2))
                    .zip(r0[..pairs].chunks_exact(2))
                {
                    acc2!(
                        [a2[0] as f64, a2[1] as f64],
                        [a1[0] as f64, a1[1] as f64],
                        [a0[0] as f64, a0[1] as f64]
                    );
                }
                vec_cnt += pairs as u64;
                if has_tail {
                    self.push(r2[pairs], r1[pairs], r0[pairs]);
                }
                t += 1;
            }
        }
        self.merge_pair(g11, g12, g22, b1, b2, rg11, rg12, rg22, rb1, rb2, vec_cnt);
    }

    /// Unit-stride, register-resident 2-wide SIMD delta Gram accumulation for an `all_valid` undiff layer.
    pub(crate) fn push_delta_block_all_valid(
        &mut self,
        vals: &[i64],
        axis_len: usize,
        tail_len: usize,
        width: u32,
    ) {
        if axis_len < 4 || tail_len == 0 {
            return;
        }
        let mut g11 = [0.0f64; 2];
        let mut g12 = [0.0f64; 2];
        let mut g22 = [0.0f64; 2];
        let mut b1 = [0.0f64; 2];
        let mut b2 = [0.0f64; 2];
        let mut rg11 = [0.0f64; 2];
        let mut rg12 = [0.0f64; 2];
        let mut rg22 = [0.0f64; 2];
        let mut rb1 = [0.0f64; 2];
        let mut rb2 = [0.0f64; 2];
        let mut vec_cnt = 0u64;

        macro_rules! acc2 {
            ($x2:expr, $x1:expr, $y:expr) => {{
                let x2: [f64; 2] = $x2;
                let x1: [f64; 2] = $x1;
                let y: [f64; 2] = $y;
                let x1_sq = [x1[0] * x1[0], x1[1] * x1[1]];
                let x2_sq = [x2[0] * x2[0], x2[1] * x2[1]];
                let y_sq = [y[0] * y[0], y[1] * y[1]];
                let x1x2 = [x1[0] * x2[0], x1[1] * x2[1]];
                let x1y = [x1[0] * y[0], x1[1] * y[1]];
                let x2y = [x2[0] * y[0], x2[1] * y[1]];
                let den = [
                    1.0 + x1_sq[0] + x2_sq[0] + y_sq[0],
                    1.0 + x1_sq[1] + x2_sq[1] + y_sq[1],
                ];
                let w = [1.0 / den[0], 1.0 / den[1]];
                for l in 0..2 {
                    g11[l] += x1_sq[l];
                    g12[l] += x1x2[l];
                    g22[l] += x2_sq[l];
                    b1[l] += x1y[l];
                    b2[l] += x2y[l];
                    rg11[l] += w[l] * x1_sq[l];
                    rg12[l] += w[l] * x1x2[l];
                    rg22[l] += w[l] * x2_sq[l];
                    rb1[l] += w[l] * x1y[l];
                    rb2[l] += w[l] * x2y[l];
                }
            }};
        }

        if tail_len == 1 {
            let n = axis_len - 3;
            let pairs = n & !1;
            if pairs > 0 {
                let s3 = &vals[..pairs];
                let s2 = &vals[1..1 + pairs];
                let s1 = &vals[2..2 + pairs];
                let s0 = &vals[3..3 + pairs];
                if width <= 32 {
                    let sh32 = 32 - width;
                    for (((a3, a2), a1), a0) in s3
                        .chunks_exact(2)
                        .zip(s2.chunks_exact(2))
                        .zip(s1.chunks_exact(2))
                        .zip(s0.chunks_exact(2))
                    {
                        let x2 = [
                            (((a2[0] as i32).wrapping_sub(a3[0] as i32) << sh32) >> sh32) as f64,
                            (((a2[1] as i32).wrapping_sub(a3[1] as i32) << sh32) >> sh32) as f64,
                        ];
                        let x1 = [
                            (((a1[0] as i32).wrapping_sub(a2[0] as i32) << sh32) >> sh32) as f64,
                            (((a1[1] as i32).wrapping_sub(a2[1] as i32) << sh32) >> sh32) as f64,
                        ];
                        let y = [
                            (((a0[0] as i32).wrapping_sub(a1[0] as i32) << sh32) >> sh32) as f64,
                            (((a0[1] as i32).wrapping_sub(a1[1] as i32) << sh32) >> sh32) as f64,
                        ];
                        acc2!(x2, x1, y);
                    }
                } else {
                    let sh64 = 64 - width;
                    for (((a3, a2), a1), a0) in s3
                        .chunks_exact(2)
                        .zip(s2.chunks_exact(2))
                        .zip(s1.chunks_exact(2))
                        .zip(s0.chunks_exact(2))
                    {
                        let x2 = [
                            ((a2[0].wrapping_sub(a3[0]) << sh64) >> sh64) as f64,
                            ((a2[1].wrapping_sub(a3[1]) << sh64) >> sh64) as f64,
                        ];
                        let x1 = [
                            ((a1[0].wrapping_sub(a2[0]) << sh64) >> sh64) as f64,
                            ((a1[1].wrapping_sub(a2[1]) << sh64) >> sh64) as f64,
                        ];
                        let y = [
                            ((a0[0].wrapping_sub(a1[0]) << sh64) >> sh64) as f64,
                            ((a0[1].wrapping_sub(a1[1]) << sh64) >> sh64) as f64,
                        ];
                        acc2!(x2, x1, y);
                    }
                }
                vec_cnt = pairs as u64;
            }
            self.merge_pair(g11, g12, g22, b1, b2, rg11, rg12, rg22, rb1, rb2, vec_cnt);
            if pairs < n {
                let d2 = crate::subexp::wrap_sub(vals[pairs + 1], vals[pairs], width);
                let d1 = crate::subexp::wrap_sub(vals[pairs + 2], vals[pairs + 1], width);
                let d0 = crate::subexp::wrap_sub(vals[pairs + 3], vals[pairs + 2], width);
                self.push(d2, d1, d0);
            }
            return;
        }

        let pairs = tail_len & !1;
        let has_tail = pairs < tail_len;
        if width <= 32 {
            let sh32 = 32 - width;
            let mut t = 3usize;
            while t < axis_len {
                let r3 = &vals[(t - 3) * tail_len..(t - 2) * tail_len];
                let r2 = &vals[(t - 2) * tail_len..(t - 1) * tail_len];
                let r1 = &vals[(t - 1) * tail_len..t * tail_len];
                let r0 = &vals[t * tail_len..(t + 1) * tail_len];
                for (((a3, a2), a1), a0) in r3[..pairs]
                    .chunks_exact(2)
                    .zip(r2[..pairs].chunks_exact(2))
                    .zip(r1[..pairs].chunks_exact(2))
                    .zip(r0[..pairs].chunks_exact(2))
                {
                    let x2 = [
                        (((a2[0] as i32).wrapping_sub(a3[0] as i32) << sh32) >> sh32) as f64,
                        (((a2[1] as i32).wrapping_sub(a3[1] as i32) << sh32) >> sh32) as f64,
                    ];
                    let x1 = [
                        (((a1[0] as i32).wrapping_sub(a2[0] as i32) << sh32) >> sh32) as f64,
                        (((a1[1] as i32).wrapping_sub(a2[1] as i32) << sh32) >> sh32) as f64,
                    ];
                    let y = [
                        (((a0[0] as i32).wrapping_sub(a1[0] as i32) << sh32) >> sh32) as f64,
                        (((a0[1] as i32).wrapping_sub(a1[1] as i32) << sh32) >> sh32) as f64,
                    ];
                    acc2!(x2, x1, y);
                }
                vec_cnt += pairs as u64;
                if has_tail {
                    let d2 = crate::subexp::wrap_sub(r2[pairs], r3[pairs], width);
                    let d1 = crate::subexp::wrap_sub(r1[pairs], r2[pairs], width);
                    let d0 = crate::subexp::wrap_sub(r0[pairs], r1[pairs], width);
                    self.push(d2, d1, d0);
                }
                t += 1;
            }
        } else {
            let sh64 = 64 - width;
            let mut t = 3usize;
            while t < axis_len {
                let r3 = &vals[(t - 3) * tail_len..(t - 2) * tail_len];
                let r2 = &vals[(t - 2) * tail_len..(t - 1) * tail_len];
                let r1 = &vals[(t - 1) * tail_len..t * tail_len];
                let r0 = &vals[t * tail_len..(t + 1) * tail_len];
                for (((a3, a2), a1), a0) in r3[..pairs]
                    .chunks_exact(2)
                    .zip(r2[..pairs].chunks_exact(2))
                    .zip(r1[..pairs].chunks_exact(2))
                    .zip(r0[..pairs].chunks_exact(2))
                {
                    let x2 = [
                        ((a2[0].wrapping_sub(a3[0]) << sh64) >> sh64) as f64,
                        ((a2[1].wrapping_sub(a3[1]) << sh64) >> sh64) as f64,
                    ];
                    let x1 = [
                        ((a1[0].wrapping_sub(a2[0]) << sh64) >> sh64) as f64,
                        ((a1[1].wrapping_sub(a2[1]) << sh64) >> sh64) as f64,
                    ];
                    let y = [
                        ((a0[0].wrapping_sub(a1[0]) << sh64) >> sh64) as f64,
                        ((a0[1].wrapping_sub(a1[1]) << sh64) >> sh64) as f64,
                    ];
                    acc2!(x2, x1, y);
                }
                vec_cnt += pairs as u64;
                if has_tail {
                    let d2 = crate::subexp::wrap_sub(r2[pairs], r3[pairs], width);
                    let d1 = crate::subexp::wrap_sub(r1[pairs], r2[pairs], width);
                    let d0 = crate::subexp::wrap_sub(r0[pairs], r1[pairs], width);
                    self.push(d2, d1, d0);
                }
                t += 1;
            }
        }
        self.merge_pair(g11, g12, g22, b1, b2, rg11, rg12, rg22, rb1, rb2, vec_cnt);
    }

    /// Accumulate valid triples from a 1D fiber with validity mask.
    ///
    /// When `interp_1gap` is true and a single isolated invalid sample sits between two valid
    /// samples, uses their midpoint strictly for Gram accumulation (helps heavily peppered masks).
    pub(crate) fn push_fiber(&mut self, vals: &[i64], valid: &[bool], interp_1gap: bool) {
        let n = vals.len();
        if n < 3 {
            return;
        }
        if !interp_1gap {
            for t in 2..n {
                if valid[t - 2] && valid[t - 1] && valid[t] {
                    self.push(vals[t - 2], vals[t - 1], vals[t]);
                }
            }
            return;
        }
        // Build lightweight local effective view filling only isolated 1-sample interior gaps.
        let eff_val = |i: usize| -> Option<i64> {
            if valid[i] {
                Some(vals[i])
            } else if i > 0 && i + 1 < n && valid[i - 1] && valid[i + 1] {
                Some(((vals[i - 1] as i128 + vals[i + 1] as i128) / 2) as i64)
            } else {
                None
            }
        };
        for t in 2..n {
            if let (Some(a), Some(b), Some(c)) = (eff_val(t - 2), eff_val(t - 1), eff_val(t)) {
                self.push(a, b, c);
            }
        }
    }

    /// Accumulate first-order wrapping deltas along a fiber (for Anchor + Delta + AR(2) pass).
    pub(crate) fn push_delta_fiber(
        &mut self,
        vals: &[i64],
        valid: &[bool],
        width: u32,
        interp_1gap: bool,
    ) {
        let n = vals.len();
        if n < 4 {
            return;
        }
        // Compute deltas between consecutive valid samples.
        let mut prev_d2: Option<i64> = None;
        let mut prev_d1: Option<i64> = None;
        let mut prev_v: Option<(usize, i64)> = None;
        for i in 0..n {
            if valid[i] {
                if let Some((pi, pv)) = prev_v {
                    if i == pi + 1 {
                        let d = crate::subexp::wrap_sub(vals[i], pv, width);
                        if let (Some(d2), Some(d1)) = (prev_d2, prev_d1) {
                            self.push(d2, d1, d);
                        }
                        prev_d2 = prev_d1;
                        prev_d1 = Some(d);
                    } else if interp_1gap && i == pi + 2 {
                        // Single missing sample: approximate each of the 2 steps by half the jump.
                        let half = crate::subexp::wrap_sub(vals[i], pv, width) / 2;
                        if let (Some(d2), Some(d1)) = (prev_d2, prev_d1) {
                            self.push(d2, d1, half);
                        }
                        prev_d2 = prev_d1;
                        prev_d1 = Some(half);
                        if let (Some(d2), Some(d1)) = (prev_d2, prev_d1) {
                            self.push(d2, d1, half);
                        }
                        prev_d2 = prev_d1;
                        prev_d1 = Some(half);
                    } else {
                        prev_d2 = None;
                        prev_d1 = None;
                    }
                }
                prev_v = Some((i, vals[i]));
            }
        }
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Solve stabilized Q4 AR(2) coefficients and clamp inside the discrete stability triangle.
    pub(crate) fn solve(&self) -> Ar2Coefs {
        solve_gram_2x2(self.g11, self.g12, self.g22, self.b1, self.b2, self.count)
    }

    /// Outlier-robust Cauchy/unit-sphere Q4 AR(2) coefficients (immune to extreme finite spikes).
    pub(crate) fn solve_robust(&self) -> Ar2Coefs {
        solve_gram_2x2(
            self.rg11,
            self.rg12,
            self.rg22,
            self.rb1,
            self.rb2,
            self.count,
        )
    }
}

fn solve_gram_2x2(
    g11: f64,
    g12: f64,
    g22: f64,
    b1: f64,
    b2: f64,
    count: u64,
) -> Ar2Coefs {
    if count < 2 {
        return Ar2Coefs::default();
    }
    let trace = g11 + g22;
    if !(trace > 0.0) || !trace.is_finite() {
        return Ar2Coefs::default();
    }
    let ridge = if count < 16 {
        trace * 1e-3 + 1e-9
    } else {
        trace * 1e-6
    };
    let a11 = g11 + ridge;
    let a22 = g22 + ridge;
    let a12 = g12;
    let det = a11 * a22 - a12 * a12;
    let (mut c1, mut c2) = if det.abs() > 1e-18 && det.is_finite() {
        (
            (a22 * b1 - a12 * b2) / det,
            (a11 * b2 - a12 * b1) / det,
        )
    } else if a11 > 0.0 {
        (b1 / a11, 0.0)
    } else {
        (0.0, 0.0)
    };

    stabilize_ar2_f64(&mut c1, &mut c2);

    let scale = COEF_DIVISOR as f64;
    let q1 = quantize_i32(c1 * scale);
    let q2 = quantize_i32(c2 * scale);
    sanitize_ar2(q1, q2)
}

/// Stabilize 2nd-order recursive predictor by reciprocating poles outside the unit circle.
pub(crate) fn stabilize_ar2_f64(c1: &mut f64, c2: &mut f64) {
    if !c1.is_finite() || !c2.is_finite() {
        *c1 = 0.0;
        *c2 = 0.0;
        return;
    }
    let disc = (*c1) * (*c1) + 4.0 * (*c2);
    if !disc.is_finite() {
        *c1 = 0.0;
        *c2 = 0.0;
        return;
    }
    if disc < 0.0 {
        if *c2 < -1.0 {
            *c1 = -(*c1) / (*c2);
            *c2 = 1.0 / (*c2);
        }
    } else {
        let s = disc.sqrt() * 0.5;
        let (mut p0, mut p1) = if *c1 >= 0.0 {
            let p0 = (*c1) * 0.5 + s;
            let p1 = if p0 != 0.0 { -(*c2) / p0 } else { 0.0 };
            (p0, p1)
        } else {
            let p1 = (*c1) * 0.5 - s;
            let p0 = if p1 != 0.0 { -(*c2) / p1 } else { 0.0 };
            (p0, p1)
        };
        if p0.abs() > 1.0 {
            p0 = 1.0 / p0;
        }
        if p1.abs() > 1.0 {
            p1 = 1.0 / p1;
        }
        *c1 = p0 + p1;
        *c2 = -p0 * p1;
    }
}

#[inline]
fn quantize_i32(v: f64) -> i32 {
    if !v.is_finite() {
        0
    } else {
        v.round().clamp(-32768.0, 32767.0) as i32
    }
}

/// Fit 1-tap Q4 cross-slice gain `cur ≈ (d0 / 16) * prev` over jointly valid pairs.
pub(crate) fn fit_cross_gain(
    prev: &[i64],
    prev_valid: &[bool],
    cur: &[i64],
    cur_valid: &[bool],
) -> i32 {
    let mut xx = 0.0f64;
    let mut xy = 0.0f64;
    let mut cnt = 0u64;
    let n = prev.len().min(cur.len());
    let mut i = 0;
    while i < n {
        if prev_valid[i] && cur_valid[i] {
            let x = prev[i] as f64;
            let y = cur[i] as f64;
            xx += x * x;
            xy += x * y;
            cnt += 1;
        }
        i += 1;
    }
    if cnt < 2 || !(xx > 0.0) || !xx.is_finite() {
        return 0;
    }
    let scale = COEF_DIVISOR as f64;
    let max_g = (COEF_DIVISOR * 4) - 1; // +/- 63 (up to +/- 4x gain)
    quantize_i32((xy / xx) * scale).clamp(-max_g, max_g)
}

/// Outlier-robust Q4 cross-slice gain `cur ≈ (d0 / 16) * prev` using unit-sphere pair weights.
pub(crate) fn fit_cross_gain_robust(
    prev: &[i64],
    prev_valid: &[bool],
    cur: &[i64],
    cur_valid: &[bool],
) -> i32 {
    let mut xx = 0.0f64;
    let mut xy = 0.0f64;
    let mut cnt = 0u64;
    let n = prev.len().min(cur.len());
    let mut i = 0;
    while i < n {
        if prev_valid[i] && cur_valid[i] {
            let x = prev[i] as f64;
            let y = cur[i] as f64;
            let w = 1.0 / (1.0 + x * x + y * y);
            if w.is_finite() {
                xx += w * x * x;
                xy += w * x * y;
                cnt += 1;
            }
        }
        i += 1;
    }
    if cnt < 2 || !(xx > 0.0) || !xx.is_finite() {
        return 0;
    }
    let scale = COEF_DIVISOR as f64;
    let max_g = (COEF_DIVISOR * 4) - 1;
    quantize_i32((xy / xx) * scale).clamp(-max_g, max_g)
}
