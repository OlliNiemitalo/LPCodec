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
