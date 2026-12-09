use crate::subexp::{wrap_add, wrap_sub};
#[cfg(verus_only)]
use crate::subexp::{in_signed_width, lemma_wrap_add_sub_inverse, sign_extend_spec, wrap_add_spec, wrap_sub_spec};
use vstd::prelude::*;

verus! {

/// Fixed-point shift for LP coefficients in `LPCodec1`: Q4 (`COEF_DIVISOR = 16`).
pub const COEF_SHIFT: u32 = 4;
pub const COEF_DIVISOR: i32 = 16;
pub const COEF_HALF: i128 = 8;

/// Fixed-point Q4 AR(2) coefficients scaled by `16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ar2Coefs {
    pub c1: i32,
    pub c2: i32,
}

impl Ar2Coefs {
    #[inline]
    pub const fn is_zero(self) -> (res: bool)
        ensures
            res == (self.c1 == 0 && self.c2 == 0),
    {
        self.c1 == 0 && self.c2 == 0
    }

    pub open spec fn is_valid_q4(self) -> bool {
        (self.c1 == COEF_DIVISOR && self.c2 == 0)
            || (-(COEF_DIVISOR - 1) <= self.c2 <= COEF_DIVISOR - 1
                && -(COEF_DIVISOR - self.c2 - 1) <= self.c1 <= (COEF_DIVISOR - self.c2 - 1))
    }
}

/// Pure spec of `sanitize_ar2(c1, c2)`.
pub open spec fn sanitize_ar2_spec(c1: i32, c2: i32) -> Ar2Coefs {
    if c1 == COEF_DIVISOR && c2 == 0 {
        Ar2Coefs { c1: COEF_DIVISOR, c2: 0 }
    } else {
        let c2_lo: int = -(COEF_DIVISOR - 1);
        let c2_hi: int = COEF_DIVISOR - 1;
        let c2_c: int = if c2 < c2_lo { c2_lo } else if c2 > c2_hi { c2_hi } else { c2 as int };
        let max_c1: int = COEF_DIVISOR - c2_c - 1;
        let c1_c: int = if c1 < -max_c1 { -max_c1 } else if c1 > max_c1 { max_c1 } else { c1 as int };
        Ar2Coefs { c1: c1_c as i32, c2: c2_c as i32 }
    }
}

/// Clamp `(c1, c2)` inside the discrete-time Q4 stability triangle (`|c2| < 16` and
/// `|c1| < 16 - c2`), allowing the exact 2nd-order difference unit root `(c1 = 16, c2 = 0)`.
#[inline]
pub fn sanitize_ar2(c1: i32, c2: i32) -> (res: Ar2Coefs)
    ensures
        res == sanitize_ar2_spec(c1, c2),
        res.is_valid_q4(),
        -31 <= res.c1 <= 31,
        -15 <= res.c2 <= 15,
{
    if c1 == COEF_DIVISOR && c2 == 0 {
        return Ar2Coefs {
            c1: COEF_DIVISOR,
            c2: 0,
        };
    }
    let c2_lo = -(COEF_DIVISOR - 1);
    let c2_hi = COEF_DIVISOR - 1;
    let c2_c = if c2 < c2_lo {
        c2_lo
    } else if c2 > c2_hi {
        c2_hi
    } else {
        c2
    };
    let max_c1 = COEF_DIVISOR - c2_c - 1;
    let c1_c = if c1 < -max_c1 {
        -max_c1
    } else if c1 > max_c1 {
        max_c1
    } else {
        c1
    };
    Ar2Coefs { c1: c1_c, c2: c2_c }
}

pub open spec fn sat_signed_spec(v: i128, width: u32) -> i64 {
    if width == 64 {
        if v < i64::MIN as i128 {
            i64::MIN
        } else if v > i64::MAX as i128 {
            i64::MAX
        } else {
            v as i64
        }
    } else {
        let half: i128 = 1i128 << ((width - 1) as u32);
        let lo: i128 = (-half) as i128;
        let hi: i128 = (half - 1) as i128;
        if v < lo {
            lo as i64
        } else if v > hi {
            hi as i64
        } else {
            v as i64
        }
    }
}

/// Saturate an `i128` value to the signed `width`-bit range `[-2^(width-1), 2^(width-1) - 1]`.
#[inline]
pub fn sat_signed(v: i128, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
    ensures
        in_signed_width(res, width),
        res == sat_signed_spec(v, width),
{
    if width == 64 {
        let min64: i128 = i64::MIN as i128;
        let max64: i128 = i64::MAX as i128;
        let res = if v < min64 {
            i64::MIN
        } else if v > max64 {
            i64::MAX
        } else {
            v as i64
        };
        proof {
            assert(((res as u64) as i64) == res) by (bit_vector);
        }
        res
    } else {
        let shift: u32 = width - 1;
        let half: i128 = 1i128 << shift;
        proof {
            assert(1i128 <= (1i128 << shift) && (1i128 << shift) <= 0x4000_0000_0000_0000i128)
                by (bit_vector)
                requires 0 <= shift <= 62;
        }
        let lo: i128 = -half;
        let hi: i128 = half - 1;
        let clamped: i128 = if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        };
        let res: i64 = clamped as i64;
        proof {
            let wshift: u32 = (64 - width) as u32;
            assert(
                (-(1i128 << shift) <= clamped && clamped <= (1i128 << shift) - 1)
                ==> (((((clamped as i64) as u64) << wshift) as i64) >> wshift) == (clamped as i64)
            ) by (bit_vector)
                requires 0 <= shift <= 62, 1 <= wshift <= 63, shift + wshift == 63;
        }
        res
    }
}

/// Pure spec of fixed-point Q4 AR(2) prediction.
pub open spec fn predict_ar2_spec(d1: i64, d2: i64, coefs: Ar2Coefs, width: u32) -> i64 {
    let num: i128 = ((coefs.c1 as i128) * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128) + COEF_HALF) as i128;
    sat_signed_spec(num >> (COEF_SHIFT as i128), width)
}

/// Fixed-point Q4 AR(2) prediction (rounding half-up, zero divisions).
/// Uses pure 64-bit arithmetic whenever `width <= 53` and lags fit in 54 signed bits.
#[inline]
pub fn predict_ar2(d1: i64, d2: i64, coefs: Ar2Coefs, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
        -128 <= coefs.c1 <= 128,
        -128 <= coefs.c2 <= 128,
    ensures
        in_signed_width(res, width),
        res == predict_ar2_spec(d1, d2, coefs, width),
{
    if width <= 52 {
        if -0x0010_0000_0000_0000i64 <= d1
            && d1 < 0x0010_0000_0000_0000i64
            && -0x0010_0000_0000_0000i64 <= d2
            && d2 < 0x0010_0000_0000_0000i64
        {
            proof {
                assert(
                    -0x0800_0000_0000_0000i64 <= (coefs.c1 as int) * (d1 as int)
                    && (coefs.c1 as int) * (d1 as int) <= 0x0800_0000_0000_0000i64
                    && -0x0800_0000_0000_0000i64 <= (coefs.c2 as int) * (d2 as int)
                    && (coefs.c2 as int) * (d2 as int) <= 0x0800_0000_0000_0000i64
                ) by (nonlinear_arith)
                    requires
                        -128 <= coefs.c1 <= 128,
                        -128 <= coefs.c2 <= 128,
                        -0x0010_0000_0000_0000i64 <= d1 && d1 < 0x0010_0000_0000_0000i64,
                        -0x0010_0000_0000_0000i64 <= d2 && d2 < 0x0010_0000_0000_0000i64;
            }
            let num64: i64 = (coefs.c1 as i64) * d1 + (coefs.c2 as i64) * d2 + 8i64;
            let shifted64: i64 = num64 >> 4;
            let shift: u32 = width - 1;
            let half64: i64 = 1i64 << shift;
            proof {
                assert(1i64 <= (1i64 << shift) && (1i64 << shift) <= 0x0008_0000_0000_0000i64
                    && ((1i64 << shift) as i128) == (1i128 << shift))
                    by (bit_vector)
                    requires 0 <= shift <= 51;
                assert((num64 >> 4u32) as i128 == ((num64 as i128) >> 4i128))
                    by (bit_vector);
            }
            let lo64: i64 = -half64;
            let hi64: i64 = half64 - 1;
            let res: i64 = if shifted64 < lo64 {
                lo64
            } else if shifted64 > hi64 {
                hi64
            } else {
                shifted64
            };
            proof {
                let wshift: u32 = (64 - width) as u32;
                assert(
                    (-(1i64 << shift) <= res && res <= (1i64 << shift) - 1)
                    ==> ((((res as u64) << wshift) as i64) >> wshift) == res
                ) by (bit_vector)
                    requires 0 <= shift <= 51, 12 <= wshift <= 63, shift + wshift == 63;
            }
            return res;
        }
    }
    proof {
        assert(
            -0x1_0000_0000_0000_0000_0000i128 <= (coefs.c1 as i128) * (d1 as i128)
                && (coefs.c1 as i128) * (d1 as i128) <= 0x1_0000_0000_0000_0000_0000i128
                && -0x1_0000_0000_0000_0000_0000i128 <= (coefs.c2 as i128) * (d2 as i128)
                && (coefs.c2 as i128) * (d2 as i128) <= 0x1_0000_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires -128 <= coefs.c1 <= 128, -128 <= coefs.c2 <= 128, i64::MIN <= d1 <= i64::MAX, i64::MIN <= d2 <= i64::MAX;
    }
    let t1: i128 = (coefs.c1 as i128) * (d1 as i128);
    let t2: i128 = (coefs.c2 as i128) * (d2 as i128);
    let num: i128 = t1 + t2 + COEF_HALF;
    sat_signed(num >> COEF_SHIFT, width)
}

/// Pure spec of fixed-point Q4 1-tap cross-slice prediction.
pub open spec fn predict_gain_spec(prev: i64, d0: i32, width: u32) -> i64 {
    let num: i128 = ((d0 as i128) * (prev as i128) + COEF_HALF) as i128;
    sat_signed_spec(num >> (COEF_SHIFT as i128), width)
}

/// Fixed-point Q4 1-tap cross-slice prediction.
#[inline]
pub fn predict_gain(prev: i64, d0: i32, width: u32) -> (res: i64)
    requires
        1 <= width <= 64,
        -1024 <= d0 <= 1024,
    ensures
        in_signed_width(res, width),
        res == predict_gain_spec(prev, d0, width),
{
    if width <= 50 {
        if -0x0004_0000_0000_0000i64 <= prev && prev < 0x0004_0000_0000_0000i64 {
            proof {
                assert(
                    -0x4000_0000_0000_0000i64 <= (d0 as int) * (prev as int)
                    && (d0 as int) * (prev as int) <= 0x4000_0000_0000_0000i64
                ) by (nonlinear_arith)
                    requires
                        -1024 <= d0 <= 1024,
                        -0x0004_0000_0000_0000i64 <= prev && prev < 0x0004_0000_0000_0000i64;
            }
            let num64: i64 = (d0 as i64) * prev + 8i64;
            let shifted64: i64 = num64 >> 4;
            let shift: u32 = width - 1;
            let half64: i64 = 1i64 << shift;
            proof {
                assert(1i64 <= (1i64 << shift) && (1i64 << shift) <= 0x0002_0000_0000_0000i64
                    && ((1i64 << shift) as i128) == (1i128 << shift))
                    by (bit_vector)
                    requires 0 <= shift <= 49;
                assert((num64 >> 4u32) as i128 == ((num64 as i128) >> 4i128))
                    by (bit_vector);
            }
            let lo64: i64 = -half64;
            let hi64: i64 = half64 - 1;
            let res: i64 = if shifted64 < lo64 {
                lo64
            } else if shifted64 > hi64 {
                hi64
            } else {
                shifted64
            };
            proof {
                let wshift: u32 = (64 - width) as u32;
                assert(
                    (-(1i64 << shift) <= res && res <= (1i64 << shift) - 1)
                    ==> ((((res as u64) << wshift) as i64) >> wshift) == res
                ) by (bit_vector)
                    requires 0 <= shift <= 49, 14 <= wshift <= 63, shift + wshift == 63;
            }
            return res;
        }
    }
    proof {
        assert(
            -0x1_0000_0000_0000_0000_0000i128 <= (d0 as i128) * (prev as i128)
                && (d0 as i128) * (prev as i128) <= 0x1_0000_0000_0000_0000_0000i128
        ) by (nonlinear_arith)
            requires -1024 <= d0 <= 1024, i64::MIN <= prev <= i64::MAX;
    }
    let num: i128 = (d0 as i128) * (prev as i128) + COEF_HALF;
    sat_signed(num >> COEF_SHIFT, width)
}

/// Pure mod-`2^width` identity for unit-stride `DeltaAr2State` reconstruction:
/// `wrap_sub(wrap_add(wrap_add(level, pred_delta), residual), level) == wrap_add(pred_delta, residual)`.
pub proof fn lemma_delta_ar2_d1_eq_wrap_sub(
    level: i64,
    pred_delta: i64,
    residual: i64,
    width: u32,
)
    requires
        1 <= width <= 64,
    ensures
        wrap_sub_spec(
            wrap_add_spec(wrap_add_spec(level, pred_delta, width), residual, width),
            level,
            width,
        ) == wrap_add_spec(pred_delta, residual, width),
{
    if width == 64 {
        let l = level as u64;
        let pd = pred_delta as u64;
        let r = residual as u64;
        assert(
            (sub((((add((((add(l, pd) as i64) as u64)), r) as i64) as u64)), l) as i64)
            == (add(pd, r) as i64)
        ) by (bit_vector);
    } else {
        let shift: u32 = (64 - width) as u32;
        let l = level as u64;
        let pd = pred_delta as u64;
        let r = residual as u64;
        let s1 = (((add(l, pd) << shift) as i64) >> shift) as u64;
        let s2 = (((add(s1, r) << shift) as i64) >> shift) as u64;
        let t1 = add(l, pd);
        let t2 = add(t1, r);
        assert((s1 << shift) == (t1 << shift)) by (bit_vector)
            requires 1 <= shift <= 63, s1 == ((((t1 << shift) as i64) >> shift) as u64);
        assert((add(s1, r) << shift) == (add(t1, r) << shift)) by (bit_vector)
            requires 1 <= shift <= 63, (s1 << shift) == (t1 << shift);
        assert((s2 << shift) == (t2 << shift)) by (bit_vector)
            requires 1 <= shift <= 63, s2 == ((((add(s1, r) << shift) as i64) >> shift) as u64),
                     (add(s1, r) << shift) == (t2 << shift);
        assert((sub(s2, l) << shift) == (sub(t2, l) << shift)) by (bit_vector)
            requires 1 <= shift <= 63, (s2 << shift) == (t2 << shift);
        assert(sub(t2, l) == add(pd, r)) by (bit_vector) requires t1 == add(l, pd), t2 == add(t1, r);
        assert(wrap_add_spec(level, pred_delta, width) as u64 == s1);
        assert(wrap_add_spec(wrap_add_spec(level, pred_delta, width), residual, width) as u64 == s2);
        assert(wrap_sub_spec(wrap_add_spec(wrap_add_spec(level, pred_delta, width), residual, width), level, width)
            == (((sub(s2, l) << shift) as i64) >> shift));
        assert(wrap_add_spec(pred_delta, residual, width) == (((add(pd, r) << shift) as i64) >> shift));
    }
}

/// Shared deterministic state for Anchor + Delta + Q4 AR(2) (`ZeroReset` across `nodata` gaps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaAr2State {
    pub level: i64,
    pub d1: i64,
    pub d2: i64,
    pub gap: bool,
    pub coefs: Ar2Coefs,
    pub width: u32,
}

impl DeltaAr2State {
    pub open spec fn wf(self) -> bool {
        1 <= self.width <= 64
            && -128 <= self.coefs.c1 <= 128
            && -128 <= self.coefs.c2 <= 128
    }

    pub open spec fn width_spec(self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn new(anchor: i64, coefs: Ar2Coefs, width: u32) -> (res: Self)
        requires
            1 <= width <= 64,
            -128 <= coefs.c1 <= 128,
            -128 <= coefs.c2 <= 128,
        ensures
            res.wf(),
            res.width_spec() == width,
            res == (DeltaAr2State { level: anchor, d1: 0, d2: 0, gap: false, coefs, width }),
    {
        Self {
            level: anchor,
            d1: 0,
            d2: 0,
            gap: false,
            coefs,
            width,
        }
    }

    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> (residual: i64)
        requires
            old(self).wf(),
            in_signed_width(sample, old(self).width_spec()),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            in_signed_width(residual, old(self).width_spec()),
            ({
                let pred_delta = predict_ar2_spec(old(self).d1, old(self).d2, old(self).coefs, old(self).width);
                let pred_level = wrap_add_spec(old(self).level, pred_delta, old(self).width);
                residual == wrap_sub_spec(sample, pred_level, old(self).width)
                    && final(self).d2 == old(self).d1
                    && final(self).d1 == (if old(self).gap { 0 } else { wrap_add_spec(pred_delta, residual, old(self).width) })
                    && final(self).level == sample
                    && !final(self).gap
                    && final(self).coefs == old(self).coefs
                    && final(self).width == old(self).width
            }),
    {
        let pred_delta = predict_ar2(self.d1, self.d2, self.coefs, self.width);
        let pred_level = wrap_add(self.level, pred_delta, self.width);
        let residual = wrap_sub(sample, pred_level, self.width);
        let new_d1 = if self.gap {
            0
        } else {
            wrap_add(pred_delta, residual, self.width)
        };
        self.d2 = self.d1;
        self.d1 = new_d1;
        self.level = sample;
        self.gap = false;
        residual
    }

    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> (sample: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            in_signed_width(sample, old(self).width_spec()),
            ({
                let pred_delta = predict_ar2_spec(old(self).d1, old(self).d2, old(self).coefs, old(self).width);
                let pred_level = wrap_add_spec(old(self).level, pred_delta, old(self).width);
                sample == wrap_add_spec(pred_level, residual, old(self).width)
                    && final(self).d2 == old(self).d1
                    && final(self).d1 == (if old(self).gap { 0 } else { wrap_add_spec(pred_delta, residual, old(self).width) })
                    && final(self).level == sample
                    && !final(self).gap
                    && final(self).coefs == old(self).coefs
                    && final(self).width == old(self).width
            }),
    {
        let pred_delta = predict_ar2(self.d1, self.d2, self.coefs, self.width);
        let pred_level = wrap_add(self.level, pred_delta, self.width);
        let sample = wrap_add(pred_level, residual, self.width);
        let new_d1 = if self.gap {
            0
        } else {
            wrap_add(pred_delta, residual, self.width)
        };
        self.d2 = self.d1;
        self.d1 = new_d1;
        self.level = sample;
        self.gap = false;
        sample
    }

    #[inline]
    pub fn on_nodata(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            final(self).level == old(self).level,
            final(self).d1 == 0,
            final(self).d2 == 0,
            final(self).gap,
            final(self).coefs == old(self).coefs,
            final(self).width == old(self).width,
    {
        self.d1 = 0;
        self.d2 = 0;
        self.gap = true;
    }
}

/// Exact step-by-step round-trip theorem for `DeltaAr2State`:
/// if encoder and decoder share state `st`, then encoding `sample` and decoding the residual
/// recovers `sample` bit-for-bit and transitions both states identically.
pub proof fn lemma_delta_ar2_step_roundtrip(st: DeltaAr2State, sample: i64)
    requires
        st.wf(),
        in_signed_width(sample, st.width),
    ensures
        ({
            let pred_delta = predict_ar2_spec(st.d1, st.d2, st.coefs, st.width);
            let pred_level = wrap_add_spec(st.level, pred_delta, st.width);
            let residual = wrap_sub_spec(sample, pred_level, st.width);
            wrap_add_spec(pred_level, residual, st.width) == sample
        }),
{
    let pred_delta = predict_ar2_spec(st.d1, st.d2, st.coefs, st.width);
    let pred_level = wrap_add_spec(st.level, pred_delta, st.width);
    lemma_wrap_add_sub_inverse(sample, pred_level, st.width);
}

/// Shared deterministic state for pure Q4 AR(2) (no delta, `ZeroReset` across `nodata` gaps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ar2State {
    pub x1: i64,
    pub x2: i64,
    pub coefs: Ar2Coefs,
    pub width: u32,
}

impl Ar2State {
    pub open spec fn wf(self) -> bool {
        1 <= self.width <= 64
            && -128 <= self.coefs.c1 <= 128
            && -128 <= self.coefs.c2 <= 128
    }

    pub open spec fn width_spec(self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn new(coefs: Ar2Coefs, width: u32) -> (res: Self)
        requires
            1 <= width <= 64,
            -128 <= coefs.c1 <= 128,
            -128 <= coefs.c2 <= 128,
        ensures
            res.wf(),
            res.width_spec() == width,
            res == (Ar2State { x1: 0, x2: 0, coefs, width }),
    {
        Self {
            x1: 0,
            x2: 0,
            coefs,
            width,
        }
    }

    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> (residual: i64)
        requires
            old(self).wf(),
            in_signed_width(sample, old(self).width_spec()),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            in_signed_width(residual, old(self).width_spec()),
            ({
                let pred = predict_ar2_spec(old(self).x1, old(self).x2, old(self).coefs, old(self).width);
                residual == wrap_sub_spec(sample, pred, old(self).width)
                    && final(self).x2 == old(self).x1
                    && final(self).x1 == sample
                    && final(self).coefs == old(self).coefs
                    && final(self).width == old(self).width
            }),
    {
        let pred = predict_ar2(self.x1, self.x2, self.coefs, self.width);
        let residual = wrap_sub(sample, pred, self.width);
        self.x2 = self.x1;
        self.x1 = sample;
        residual
    }

    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> (sample: i64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            in_signed_width(sample, old(self).width_spec()),
            ({
                let pred = predict_ar2_spec(old(self).x1, old(self).x2, old(self).coefs, old(self).width);
                sample == wrap_add_spec(pred, residual, old(self).width)
                    && final(self).x2 == old(self).x1
                    && final(self).x1 == sample
                    && final(self).coefs == old(self).coefs
                    && final(self).width == old(self).width
            }),
    {
        let pred = predict_ar2(self.x1, self.x2, self.coefs, self.width);
        let sample = wrap_add(pred, residual, self.width);
        self.x2 = self.x1;
        self.x1 = sample;
        sample
    }

    #[inline]
    pub fn on_nodata(&mut self)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).width_spec() == old(self).width_spec(),
            final(self).x1 == 0,
            final(self).x2 == 0,
            final(self).coefs == old(self).coefs,
            final(self).width == old(self).width,
    {
        self.x1 = 0;
        self.x2 = 0;
    }
}

/// Exact step-by-step round-trip theorem for `Ar2State`.
pub proof fn lemma_ar2_step_roundtrip(st: Ar2State, sample: i64)
    requires
        st.wf(),
        in_signed_width(sample, st.width),
    ensures
        ({
            let pred = predict_ar2_spec(st.x1, st.x2, st.coefs, st.width);
            let residual = wrap_sub_spec(sample, pred, st.width);
            wrap_add_spec(pred, residual, st.width) == sample
        }),
{
    let pred = predict_ar2_spec(st.x1, st.x2, st.coefs, st.width);
    lemma_wrap_add_sub_inverse(sample, pred, st.width);
}

} // verus!
