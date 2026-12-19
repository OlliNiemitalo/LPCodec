//! Isolated floating-point OLS parameter estimation oracle.
//!
//! All functions in this module are pure encoder heuristics whose outputs are passed through
//! deterministic integer sanitizers (`sanitize_ar2` / clamping) before affecting the bitstream.
//! In Verus verification, this module sits behind `#[verifier::external_body]`.

use crate::predictor::{Ar2Coefs, Ma2Coefs, sanitize_ar2, sanitize_ma2};

/// Complete-tuple Gram accumulator for 2nd-order linear prediction `y[t] ≈ c1*y[t-1] + c2*y[t-2]`.
#[derive(Debug, Clone, Default)]
pub struct Ar2Gram {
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
    pub fn new() -> Self {
        Self::default()
    }

    /// Accumulate a single complete valid triple `(y_t2, y_t1, y_t)` without robust division.
    #[inline(always)]
    pub fn push_unweighted(&mut self, y_t2: i64, y_t1: i64, y_t: i64) {
        let x1 = y_t1 as f64;
        let x2 = y_t2 as f64;
        let y = y_t as f64;
        self.g11 += x1 * x1;
        self.g12 += x1 * x2;
        self.g22 += x2 * x2;
        self.b1 += x1 * y;
        self.b2 += x2 * y;
        self.count += 1;
    }

    /// Accumulate a single complete valid triple `(y_t2, y_t1, y_t)` (with Cauchy robust weight).
    #[inline(always)]
    pub fn push(&mut self, y_t2: i64, y_t1: i64, y_t: i64) {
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

    /// Unit-stride `all_valid` block Gram accumulation over `vals[base .. base + axis_len * inner]`.
    pub fn push_block_all_valid(
        &mut self,
        vals: &[i64],
        base: usize,
        axis_len: usize,
        inner: usize,
        calc_robust: bool,
    ) {
        if axis_len < 3 || inner == 0 {
            return;
        }
        for t in 2..axis_len {
            let r2 = &vals[base + (t - 2) * inner..base + (t - 1) * inner];
            let r1 = &vals[base + (t - 1) * inner..base + t * inner];
            let r0 = &vals[base + t * inner..base + (t + 1) * inner];
            if calc_robust {
                for j in 0..inner {
                    self.push(r2[j], r1[j], r0[j]);
                }
            } else {
                for j in 0..inner {
                    self.push_unweighted(r2[j], r1[j], r0[j]);
                }
            }
        }
    }

    /// Unit-stride `all_valid` delta-block Gram accumulation over `vals[0 .. axis_len * tail_len]`.
    pub fn push_delta_block_all_valid(
        &mut self,
        vals: &[i64],
        axis_len: usize,
        tail_len: usize,
        width: u32,
        calc_robust: bool,
    ) {
        if axis_len < 4 || tail_len == 0 {
            return;
        }
        for t in 3..axis_len {
            let v3 = &vals[(t - 3) * tail_len..(t - 2) * tail_len];
            let v2 = &vals[(t - 2) * tail_len..(t - 1) * tail_len];
            let v1 = &vals[(t - 1) * tail_len..t * tail_len];
            let v0 = &vals[t * tail_len..(t + 1) * tail_len];
            if calc_robust {
                for j in 0..tail_len {
                    let d2 = crate::subexp::wrap_sub(v2[j], v3[j], width);
                    let d1 = crate::subexp::wrap_sub(v1[j], v2[j], width);
                    let d0 = crate::subexp::wrap_sub(v0[j], v1[j], width);
                    self.push(d2, d1, d0);
                }
            } else {
                for j in 0..tail_len {
                    let d2 = crate::subexp::wrap_sub(v2[j], v3[j], width);
                    let d1 = crate::subexp::wrap_sub(v1[j], v2[j], width);
                    let d0 = crate::subexp::wrap_sub(v0[j], v1[j], width);
                    self.push_unweighted(d2, d1, d0);
                }
            }
        }
    }

    /// Accumulate valid triples from a 1D fiber with validity mask.
    ///
    /// When `interp_1gap` is true and a single isolated invalid sample sits between two valid
    /// samples, uses their midpoint strictly for Gram accumulation (helps heavily peppered masks).
    pub fn push_fiber(&mut self, vals: &[i64], valid: &[bool], interp_1gap: bool) {
        let n = vals.len();
        if n < 3 {
            return;
        }
        if !interp_1gap || valid.iter().all(|&v| v) {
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
    pub fn push_delta_fiber(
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

    pub fn count(&self) -> u64 {
        self.count
    }

    /// Solve stabilized AR(2) coefficients and quantize + clamp strictly inside the stability triangle.
    pub fn solve(&self, shift: u32) -> Ar2Coefs {
        if self.count < 2 {
            return Ar2Coefs::default();
        }
        // Tiny relative ridge prevents blowup on collinear or near-zero inputs.
        let trace = self.g11 + self.g22;
        if !(trace > 0.0) || !trace.is_finite() {
            return Ar2Coefs::default();
        }
        let ridge = if self.count < 16 {
            trace * 1e-3 + 1.0
        } else {
            trace * 1e-6
        };
        let a11 = self.g11 + ridge;
        let a22 = self.g22 + ridge;
        let a12 = self.g12;
        let det = a11 * a22 - a12 * a12;
        let (mut c1, mut c2) = if det.abs() > 1e-18 && det.is_finite() {
            (
                (a22 * self.b1 - a12 * self.b2) / det,
                (a11 * self.b2 - a12 * self.b1) / det,
            )
        } else if a11 > 0.0 {
            (self.b1 / a11, 0.0)
        } else {
            (0.0, 0.0)
        };

        stabilize_ar2_f64(&mut c1, &mut c2);

        let scale = (1u32 << shift) as f64;
        let q1 = quantize_i32(c1 * scale);
        let q2 = quantize_i32(c2 * scale);
        sanitize_ar2(q1, q2, shift)
    }

    /// Solve Cauchy/directional outlier-robust AR(2) coefficients.
    pub fn solve_robust(&self, shift: u32) -> Ar2Coefs {
        if self.count < 2 {
            return Ar2Coefs::default();
        }
        let trace = self.rg11 + self.rg22;
        if !(trace > 0.0) || !trace.is_finite() {
            return Ar2Coefs::default();
        }
        let ridge = if self.count < 16 {
            trace * 1e-3 + 1e-6
        } else {
            trace * 1e-6
        };
        let a11 = self.rg11 + ridge;
        let a22 = self.rg22 + ridge;
        let a12 = self.rg12;
        let det = a11 * a22 - a12 * a12;
        let (mut c1, mut c2) = if det.abs() > 1e-18 && det.is_finite() {
            (
                (a22 * self.rb1 - a12 * self.rb2) / det,
                (a11 * self.rb2 - a12 * self.rb1) / det,
            )
        } else if a11 > 0.0 {
            (self.rb1 / a11, 0.0)
        } else {
            (0.0, 0.0)
        };
        stabilize_ar2_f64(&mut c1, &mut c2);
        let scale = (1u32 << shift) as f64;
        let q1 = quantize_i32(c1 * scale);
        let q2 = quantize_i32(c2 * scale);
        sanitize_ar2(q1, q2, shift)
    }
}

/// Complete-pair Gram accumulator for 1-tap AR(1) prediction `y[t] ≈ a1 * y[t-1]`
/// (used for short axes `axis_len == 2` / `3` and explicit 1-lag startup/re-entry fitting).
#[derive(Debug, Clone, Default)]
pub struct Ar1Gram {
    xx: f64,
    xy: f64,
    rxx: f64,
    rxy: f64,
    count: u64,
}

impl Ar1Gram {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn push(&mut self, y_t1: i64, y_t: i64) {
        let x = y_t1 as f64;
        let y = y_t as f64;
        let x2 = x * x;
        let y2 = y * y;
        self.xx += x2;
        self.xy += x * y;
        let w = 1.0 / (1.0 + x2 + y2);
        if w.is_finite() {
            self.rxx += w * x2;
            self.rxy += w * (x * y);
        }
        self.count += 1;
    }

    /// Accumulate all contiguous valid pairs `(vals[t-1], vals[t])` along a fiber.
    pub fn push_fiber_all_pairs(&mut self, vals: &[i64], valid: &[bool]) {
        for t in 1..vals.len() {
            if valid[t - 1] && valid[t] {
                self.push(vals[t - 1], vals[t]);
            }
        }
    }

    /// Accumulate strictly 1-lag transitions (`t == 1` or 2nd valid sample after an invalid gap).
    pub fn push_fiber_1lag_only(&mut self, vals: &[i64], valid: &[bool]) {
        let mut lags = 0u8;
        let mut x1 = 0i64;
        for t in 0..vals.len() {
            if valid[t] {
                if lags == 1 {
                    self.push(x1, vals[t]);
                }
                x1 = vals[t];
                lags = (lags + 1).min(2);
            } else {
                lags = 0;
            }
        }
    }

    /// Accumulate all contiguous valid delta pairs `(d[t-1], d[t])` along an undifferentiated fiber.
    pub fn push_delta_fiber_all_pairs(&mut self, vals: &[i64], valid: &[bool], width: u32) {
        let mut prev_d: Option<i64> = None;
        let mut prev_v: Option<(usize, i64)> = None;
        for i in 0..vals.len() {
            if valid[i] {
                if let Some((pi, pv)) = prev_v {
                    if i == pi + 1 {
                        let d = crate::subexp::wrap_sub(vals[i], pv, width);
                        if let Some(d1) = prev_d {
                            self.push(d1, d);
                        }
                        prev_d = Some(d);
                    } else {
                        prev_d = None;
                    }
                }
                prev_v = Some((i, vals[i]));
            }
        }
    }

    /// Accumulate strictly 1-lag delta transitions (2nd delta after anchor or after `ZeroReset` gap).
    pub fn push_delta_fiber_1lag_only(&mut self, vals: &[i64], valid: &[bool], width: u32) {
        let first_t = valid.iter().position(|&v| v);
        let Some(t0) = first_t else {
            return;
        };
        let mut level = vals[t0];
        let mut d1 = 0i64;
        let mut delta_lags = 0u8;
        let mut gap = false;
        for i in (t0 + 1)..vals.len() {
            if valid[i] {
                if gap {
                    level = vals[i];
                    d1 = 0;
                    delta_lags = 0;
                    gap = false;
                } else {
                    let d = crate::subexp::wrap_sub(vals[i], level, width);
                    if delta_lags == 1 {
                        self.push(d1, d);
                    }
                    d1 = d;
                    level = vals[i];
                    delta_lags = (delta_lags + 1).min(2);
                }
            } else {
                gap = true;
                d1 = 0;
                delta_lags = 0;
            }
        }
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn solve(&self, shift: u32, allow_unit_root: bool) -> i32 {
        if self.count < 2 || !(self.xx > 0.0) || !self.xx.is_finite() {
            return 0;
        }
        let d = 1i32 << shift;
        let scale = d as f64;
        let ridge = if self.count < 16 {
            self.xx * 1e-3 + 1.0
        } else {
            self.xx * 1e-6
        };
        let a = self.xy / (self.xx + ridge);
        let hi = if allow_unit_root { d } else { d - 1 };
        quantize_i32(a * scale).clamp(-(d - 1), hi)
    }

    pub fn solve_robust(&self, shift: u32, allow_unit_root: bool) -> i32 {
        if self.count < 2 || !(self.rxx > 0.0) || !self.rxx.is_finite() {
            return 0;
        }
        let d = 1i32 << shift;
        let scale = d as f64;
        let ridge = if self.count < 16 {
            self.rxx * 1e-3 + 1e-6
        } else {
            self.rxx * 1e-6
        };
        let a = self.rxy / (self.rxx + ridge);
        let hi = if allow_unit_root { d } else { d - 1 };
        quantize_i32(a * scale).clamp(-(d - 1), hi)
    }
}

/// Stabilize 2nd-order recursive predictor by reciprocating poles outside the unit circle.
pub fn stabilize_ar2_f64(c1: &mut f64, c2: &mut f64) {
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

/// Fit 1-tap cross-slice gain `cur ≈ (d0 / 2^shift) * prev` over jointly valid pairs,
/// returning `(quantized_gain, r_squared)`.
pub fn fit_cross_gain_and_r2(
    prev: &[i64],
    prev_valid: &[bool],
    cur: &[i64],
    cur_valid: &[bool],
    shift: u32,
) -> (i32, f64) {
    let mut xx = 0.0f64;
    let mut xy = 0.0f64;
    let mut yy = 0.0f64;
    let mut cnt = 0u64;
    for i in 0..prev.len().min(cur.len()) {
        if prev_valid[i] && cur_valid[i] {
            let x = prev[i] as f64;
            let y = cur[i] as f64;
            xx += x * x;
            xy += x * y;
            yy += y * y;
            cnt += 1;
        }
    }
    if cnt < 2 || !(xx > 0.0) || !xx.is_finite() {
        return (0, 0.0);
    }
    let scale = (1u32 << shift) as f64;
    let max_g = (1i32 << (shift + 2)) - 1; // up to +/- 4x gain
    let g = quantize_i32((xy / xx) * scale).clamp(-max_g, max_g);
    let r2 = if yy > 0.0 && yy.is_finite() {
        ((xy * xy) / (xx * yy)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (g, r2)
}

/// Fit 1-tap cross-slice gain `cur ≈ (d0 / 2^shift) * prev` over jointly valid pairs.
pub fn fit_cross_gain(
    prev: &[i64],
    prev_valid: &[bool],
    cur: &[i64],
    cur_valid: &[bool],
    shift: u32,
) -> i32 {
    fit_cross_gain_and_r2(prev, prev_valid, cur, cur_valid, shift).0
}

/// Solve a small symmetric positive-definite linear system `A x = b` (`dim <= 4`) with ridge.
fn solve_spd<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N], dim: usize) -> [f64; N] {
    let mut trace = 0.0f64;
    for i in 0..dim {
        trace += a[i][i].abs();
    }
    if !(trace > 0.0) || !trace.is_finite() {
        return [0.0; N];
    }
    let ridge = trace * 1e-6 + 1e-9;
    for i in 0..dim {
        a[i][i] += ridge;
    }
    // Gaussian elimination with partial pivoting.
    for k in 0..dim {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for i in (k + 1)..dim {
            if a[i][k].abs() > best {
                best = a[i][k].abs();
                piv = i;
            }
        }
        if best < 1e-18 || !best.is_finite() {
            return [0.0; N];
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv = 1.0 / a[k][k];
        for i in (k + 1)..dim {
            let f = a[i][k] * inv;
            for j in k..dim {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = [0.0; N];
    for i in (0..dim).rev() {
        let mut s = b[i];
        for j in (i + 1)..dim {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
        if !x[i].is_finite() {
            return [0.0; N];
        }
    }
    x
}

/// Stabilize an MA(2) polynomial `1 + t1 z^-1 + t2 z^-2` strictly inside the invertibility
/// triangle (slightly shrunk by `0.95` during continuous iterations for clean convergence).
fn stabilize_ma2_f64(t1: &mut f64, t2: &mut f64, ma_order: usize) {
    if ma_order == 1 {
        *t2 = 0.0;
        *t1 = if t1.is_finite() {
            t1.clamp(-0.95, 0.95)
        } else {
            0.0
        };
        return;
    }
    let mut c1 = -(*t1);
    let mut c2 = -(*t2);
    stabilize_ar2_f64(&mut c1, &mut c2);
    // Shrink poles slightly inside unit circle so IIR innovation filter stays well-damped.
    let rho = 0.96;
    *t1 = -(c1 * rho);
    *t2 = -(c2 * rho * rho);
}

/// Fit steady-state Kalman / ARMA(2, `ma_order`) (`ma_order` in `1..=2`) over a slice of 1D fibers
/// (each fiber is `(values, valid)` of arbitrary length) using Hannan–Rissanen (AR(8) proxy via
/// Levinson–Durbin) followed by damped Gauss–Newton innovation refinement.
///
/// Also supports fixed-AR Local-Linear-Trend Kalman (`fixed_ar = Some((c1, c2))`) or free AR(2).
pub fn fit_arma2_fibers(
    fibers: &[(Vec<i64>, Vec<bool>)],
    ma_order: usize,
    shift: u32,
) -> (Ar2Coefs, Ma2Coefs) {
    debug_assert!(ma_order == 1 || ma_order == 2);
    const P_LONG: usize = 8;

    // 1. Accumulate unbiased lag 0..=8 autocovariances over contiguous valid pairs.
    let mut acf = [0.0f64; P_LONG + 1];
    let mut acnt = [0u64; P_LONG + 1];
    for (vals, valid) in fibers {
        let n = vals.len();
        for t in 0..n {
            if !valid[t] {
                continue;
            }
            let xt = vals[t] as f64;
            acf[0] += xt * xt;
            acnt[0] += 1;
            let max_lag = P_LONG.min(t);
            for lag in 1..=max_lag {
                if !valid[t - lag] {
                    break;
                }
                acf[lag] += xt * (vals[t - lag] as f64);
                acnt[lag] += 1;
            }
        }
    }
    if acnt[0] < 16 || !(acf[0] > 0.0) || !acf[0].is_finite() {
        return (Ar2Coefs::default(), Ma2Coefs::default());
    }
    let r0 = acf[0] / (acnt[0] as f64);
    let mut r = [0.0f64; P_LONG + 1];
    r[0] = r0 * (1.0 + 1e-6);
    for lag in 1..=P_LONG {
        if acnt[lag] > 0 {
            // Biased tapering (`acnt[0]` denominator) guarantees Toeplitz PSD!
            r[lag] = acf[lag] / (acnt[0] as f64);
        }
    }

    // Levinson–Durbin recursion for AR(P_LONG) innovation proxy.
    let mut ar_long = [0.0f64; P_LONG];
    let mut err = r[0];
    for m in 0..P_LONG {
        let mut acc = r[m + 1];
        for j in 0..m {
            acc -= ar_long[j] * r[m - j];
        }
        if err <= 1e-18 {
            break;
        }
        let k = (acc / err).clamp(-0.98, 0.98);
        let prev = ar_long;
        ar_long[m] = k;
        for j in 0..m {
            ar_long[j] = prev[j] - k * prev[m - 1 - j];
        }
        err *= 1.0 - k * k;
    }

    // 2. Hannan–Rissanen Stage 2: compute AR(8) proxy innovations and solve 3x3 / 4x4 OLS.
    let dim = 2 + ma_order;
    let mut g = [[0.0f64; 4]; 4];
    let mut rhs = [0.0f64; 4];
    let mut hr_cnt = 0u64;
    for (vals, valid) in fibers {
        let n = vals.len();
        if n < 4 {
            continue;
        }
        let mut e = vec![0.0f64; n];
        let mut run = 0usize;
        for t in 0..n {
            if !valid[t] {
                run = 0;
                continue;
            }
            let xt = vals[t] as f64;
            let mut pred = 0.0f64;
            let p_use = run.min(P_LONG);
            for lag in 0..p_use {
                pred += ar_long[lag] * (vals[t - 1 - lag] as f64);
            }
            e[t] = xt - pred;
            if run >= 2 {
                let u = [
                    vals[t - 1] as f64,
                    vals[t - 2] as f64,
                    e[t - 1],
                    e[t - 2],
                ];
                for i in 0..dim {
                    rhs[i] += u[i] * xt;
                    for j in 0..dim {
                        g[i][j] += u[i] * u[j];
                    }
                }
                hr_cnt += 1;
            }
            run += 1;
        }
    }
    if hr_cnt < 8 {
        return (Ar2Coefs::default(), Ma2Coefs::default());
    }

    let sol = solve_spd(g, rhs, dim);
    let mut c1 = sol[0];
    let mut c2 = sol[1];
    let mut t1 = sol[2];
    let mut t2 = if ma_order == 2 { sol[3] } else { 0.0 };
    stabilize_ar2_f64(&mut c1, &mut c2);
    stabilize_ma2_f64(&mut t1, &mut t2, ma_order);

    // Helper to evaluate exact recursive SSE of `(c1, c2, t1, t2)`.
    let eval_sse = |c1: f64, c2: f64, t1: f64, t2: f64| -> f64 {
        let mut sse = 0.0f64;
        for (vals, valid) in fibers {
            let mut x1 = 0.0f64;
            let mut x2 = 0.0f64;
            let mut r1 = 0.0f64;
            let mut r2 = 0.0f64;
            for (&vi, &ok) in vals.iter().zip(valid.iter()) {
                if !ok {
                    x1 = 0.0;
                    x2 = 0.0;
                    r1 = 0.0;
                    r2 = 0.0;
                    continue;
                }
                let x = vi as f64;
                let res = x - (c1 * x1 + c2 * x2 + t1 * r1 + t2 * r2);
                sse += res * res;
                x2 = x1;
                x1 = x;
                r2 = r1;
                r1 = res;
            }
        }
        sse
    };

    let mut best_params = (c1, c2, t1, t2);
    let mut best_sse = eval_sse(c1, c2, t1, t2);

    // 3. Exact Gauss–Newton refinement (3 iterations) using MA-filtered sensitivities:
    //    `d(res_t)/d(c_k) = -xf[t-k]`, `d(res_t)/d(t_k) = -rf[t-k]` where
    //    `xf[t] = x[t] - t1*xf[t-1] - t2*xf[t-2]`, `rf[t] = r[t] - t1*rf[t-1] - t2*rf[t-2]`.
    for _ in 0..3 {
        let (cc1, cc2, ct1, ct2) = best_params;
        let mut jtj = [[0.0f64; 4]; 4];
        let mut jtr = [0.0f64; 4];
        for (vals, valid) in fibers {
            let (mut x1, mut x2, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0);
            let (mut xf1, mut xf2, mut rf1, mut rf2) = (0.0, 0.0, 0.0, 0.0);
            for (&vi, &ok) in vals.iter().zip(valid.iter()) {
                if !ok {
                    x1 = 0.0;
                    x2 = 0.0;
                    r1 = 0.0;
                    r2 = 0.0;
                    xf1 = 0.0;
                    xf2 = 0.0;
                    rf1 = 0.0;
                    rf2 = 0.0;
                    continue;
                }
                let x = vi as f64;
                let res = x - (cc1 * x1 + cc2 * x2 + ct1 * r1 + ct2 * r2);
                let jac = [xf1, xf2, rf1, rf2];
                for i in 0..dim {
                    jtr[i] += jac[i] * res;
                    for j in 0..dim {
                        jtj[i][j] += jac[i] * jac[j];
                    }
                }
                let xf0 = x - ct1 * xf1 - ct2 * xf2;
                let rf0 = res - ct1 * rf1 - ct2 * rf2;
                x2 = x1;
                x1 = x;
                r2 = r1;
                r1 = res;
                xf2 = xf1;
                xf1 = xf0;
                rf2 = rf1;
                rf1 = rf0;
            }
        }
        let step = solve_spd(jtj, jtr, dim);
        // Backtracking line search (1.0, 0.5, 0.25).
        let mut improved = false;
        for &alpha in &[1.0f64, 0.5, 0.25] {
            let mut nc1 = cc1 + alpha * step[0];
            let mut nc2 = cc2 + alpha * step[1];
            let mut nt1 = ct1 + alpha * step[2];
            let mut nt2 = if ma_order == 2 {
                ct2 + alpha * step[3]
            } else {
                0.0
            };
            stabilize_ar2_f64(&mut nc1, &mut nc2);
            stabilize_ma2_f64(&mut nt1, &mut nt2, ma_order);
            let nsse = eval_sse(nc1, nc2, nt1, nt2);
            if nsse < best_sse * (1.0 - 1e-5) {
                best_sse = nsse;
                best_params = (nc1, nc2, nt1, nt2);
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }

    let (fc1, fc2, ft1, ft2) = best_params;
    let scale = (1u32 << shift) as f64;
    let ar = sanitize_ar2(quantize_i32(fc1 * scale), quantize_i32(fc2 * scale), shift);
    let ma = sanitize_ma2(
        quantize_i32(ft1 * scale),
        if ma_order == 2 {
            quantize_i32(ft2 * scale)
        } else {
            0
        },
        shift,
    );
    (ar, ma)
}
