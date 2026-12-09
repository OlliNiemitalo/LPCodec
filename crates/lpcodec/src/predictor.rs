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

/// Pure bit-exact equivalence of branchless `i32` AR(2) step for `1 <= width <= 25`.
pub proof fn lemma_ar2_i32_step_equiv(
    d1: i64,
    d2: i64,
    cur: i64,
    coefs: Ar2Coefs,
    width: u32,
)
    requires
        1 <= width <= 25,
        coefs.is_valid_q4(),
        in_signed_width(d1, width),
        in_signed_width(d2, width),
    ensures
        ({
            let sh32: u32 = (32 - width) as u32;
            let half32: i32 = 1i32 << ((width - 1) as u32);
            let lo32: i32 = (0i32 - half32) as i32;
            let hi32: i32 = (half32 - 1i32) as i32;
            let x1: i32 = d1 as i32;
            let x2: i32 = d2 as i32;
            let c1: i32 = coefs.c1;
            let c2: i32 = coefs.c2;
            let num: i32 = add(add(mul(c1, x1), mul(c2, x2)), 8i32);
            let sh: i32 = num >> 4u32;
            let p: i32 = if sh < lo32 { lo32 } else if sh > hi32 { hi32 } else { sh };
            let v_add: i64 = ((add(p, cur as i32) << sh32) >> sh32) as i64;
            let v_sub: i64 = ((sub(cur as i32, p) << sh32) >> sh32) as i64;
            p as i64 == predict_ar2_spec(d1, d2, coefs, width)
                && v_add == wrap_add_spec(predict_ar2_spec(d1, d2, coefs, width), cur, width)
                && v_sub == wrap_sub_spec(sign_extend_spec(cur as u64, width), predict_ar2_spec(d1, d2, coefs, width), width)
                && in_signed_width(v_add, width)
                && in_signed_width(v_sub, width)
        }),
{
    let wshift: u32 = (64 - width) as u32;
    let sh32: u32 = (32 - width) as u32;
    let shift: u32 = (width - 1) as u32;
    let half32: i32 = 1i32 << shift;
    let lo32: i32 = (0i32 - half32) as i32;
    let hi32: i32 = (half32 - 1i32) as i32;
    let x1: i32 = d1 as i32;
    let x2: i32 = d2 as i32;
    let c1: i32 = coefs.c1;
    let c2: i32 = coefs.c2;
    assert(
        x1 as i64 == d1 && x2 as i64 == d2
        && -16_777_216i32 <= x1 && x1 <= 16_777_215i32
        && -16_777_216i32 <= x2 && x2 <= 16_777_215i32
        && 1i32 <= half32 && half32 <= 16_777_216i32
        && (lo32 as i128) == -(1i128 << shift)
        && (hi32 as i128) == (1i128 << shift) - 1i128
    ) by (bit_vector)
        requires
            1 <= width <= 25,
            wshift == (64 - width) as u32,
            shift == (width - 1) as u32,
            half32 == (1i32 << shift),
            lo32 == sub(0i32, half32),
            hi32 == sub(half32, 1i32),
            ((((d1 as u64) << wshift) as i64) >> wshift) == d1,
            ((((d2 as u64) << wshift) as i64) >> wshift) == d2,
            x1 == d1 as i32,
            x2 == d2 as i32;
    let t1_int: int = (c1 as int) * (x1 as int);
    let t2_int: int = (c2 as int) * (x2 as int);
    assert(
        -536_870_912 <= t1_int && t1_int <= 536_870_912
        && -268_435_456 <= t2_int && t2_int <= 268_435_456
    ) by (nonlinear_arith)
        requires
            -31 <= c1 <= 31,
            -15 <= c2 <= 15,
            -16_777_216 <= x1 <= 16_777_215,
            -16_777_216 <= x2 <= 16_777_215,
            t1_int == (c1 as int) * (x1 as int),
            t2_int == (c2 as int) * (x2 as int);
    let num: i32 = add(add(mul(c1, x1), mul(c2, x2)), 8i32);
    assert(num as i128 == (c1 as i128) * (d1 as i128) + (c2 as i128) * (d2 as i128) + 8i128) by {
        assert(mul(c1, x1) as int == t1_int && mul(c2, x2) as int == t2_int);
        assert(num as int == t1_int + t2_int + 8);
    };
    let sh: i32 = num >> 4u32;
    assert((sh as i128) == ((num as i128) >> 4i128)) by (bit_vector)
        requires sh == (num >> 4u32);
    let p: i32 = if sh < lo32 { lo32 } else if sh > hi32 { hi32 } else { sh };
    assert(p as i64 == predict_ar2_spec(d1, d2, coefs, width));
    let v_add: i64 = ((add(p, cur as i32) << sh32) >> sh32) as i64;
    let v_sub: i64 = ((sub(cur as i32, p) << sh32) >> sh32) as i64;
    assert(
        v_add == (((add(p as i64 as u64, cur as u64) << wshift) as i64) >> wshift)
        && v_sub == (((sub((((cur as u64) << wshift) as i64 >> wshift) as u64, p as i64 as u64) << wshift) as i64) >> wshift)
        && ((((v_add as u64) << wshift) as i64) >> wshift) == v_add
        && ((((v_sub as u64) << wshift) as i64) >> wshift) == v_sub
    ) by (bit_vector)
        requires
            1 <= width <= 25,
            wshift == (64 - width) as u32,
            sh32 == (32 - width) as u32,
            v_add == ((add(p, cur as i32) << sh32) >> sh32) as i64,
            v_sub == ((sub(cur as i32, p) << sh32) >> sh32) as i64;
}

/// Pure bit-exact equivalence of branchless `i64` AR(2) step for `1 <= width <= 57`.
pub proof fn lemma_ar2_i64_step_equiv(
    d1: i64,
    d2: i64,
    cur: i64,
    coefs: Ar2Coefs,
    width: u32,
)
    requires
        1 <= width <= 57,
        coefs.is_valid_q4(),
        in_signed_width(d1, width),
        in_signed_width(d2, width),
    ensures
        ({
            let sh64: u32 = (64 - width) as u32;
            let half64: i64 = 1i64 << ((width - 1) as u32);
            let lo64: i64 = (0i64 - half64) as i64;
            let hi64: i64 = (half64 - 1i64) as i64;
            let c1: i64 = coefs.c1 as i64;
            let c2: i64 = coefs.c2 as i64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let p: i64 = if sh < lo64 { lo64 } else if sh > hi64 { hi64 } else { sh };
            let v_add: i64 = (p.wrapping_add(cur) << sh64) >> sh64;
            let v_sub: i64 = (cur.wrapping_sub(p) << sh64) >> sh64;
            p == predict_ar2_spec(d1, d2, coefs, width)
                && v_add == wrap_add_spec(predict_ar2_spec(d1, d2, coefs, width), cur, width)
                && v_sub == wrap_sub_spec(sign_extend_spec(cur as u64, width), predict_ar2_spec(d1, d2, coefs, width), width)
                && in_signed_width(v_add, width)
                && in_signed_width(v_sub, width)
        }),
{
    let sh64: u32 = (64 - width) as u32;
    let shift: u32 = (width - 1) as u32;
    let half64: i64 = 1i64 << shift;
    let lo64: i64 = (0i64 - half64) as i64;
    let hi64: i64 = (half64 - 1i64) as i64;
    let c1: i64 = coefs.c1 as i64;
    let c2: i64 = coefs.c2 as i64;
    assert(
        -0x0100_0000_0000_0000i64 <= d1 && d1 <= 0x00FF_FFFF_FFFF_FFFFi64
        && -0x0100_0000_0000_0000i64 <= d2 && d2 <= 0x00FF_FFFF_FFFF_FFFFi64
        && 1i64 <= half64 && half64 <= 0x0100_0000_0000_0000i64
        && (lo64 as i128) == -(1i128 << shift)
        && (hi64 as i128) == (1i128 << shift) - 1i128
    ) by (bit_vector)
        requires
            1 <= width <= 57,
            sh64 == (64 - width) as u32,
            shift == (width - 1) as u32,
            half64 == (1i64 << shift),
            lo64 == sub(0i64, half64),
            hi64 == sub(half64, 1i64),
            ((((d1 as u64) << sh64) as i64) >> sh64) == d1,
            ((((d2 as u64) << sh64) as i64) >> sh64) == d2;
    let t1_int: int = (c1 as int) * (d1 as int);
    let t2_int: int = (c2 as int) * (d2 as int);
    assert(
        -0x2000_0000_0000_0000 <= t1_int && t1_int <= 0x2000_0000_0000_0000
        && -0x1000_0000_0000_0000 <= t2_int && t2_int <= 0x1000_0000_0000_0000
    ) by (nonlinear_arith)
        requires
            -31 <= c1 <= 31,
            -15 <= c2 <= 15,
            -0x0100_0000_0000_0000 <= d1 <= 0x00FF_FFFF_FFFF_FFFF,
            -0x0100_0000_0000_0000 <= d2 <= 0x00FF_FFFF_FFFF_FFFF,
            t1_int == (c1 as int) * (d1 as int),
            t2_int == (c2 as int) * (d2 as int);
    let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
    assert(num as i128 == (c1 as i128) * (d1 as i128) + (c2 as i128) * (d2 as i128) + 8i128) by {
        assert(c1.wrapping_mul(d1) as int == t1_int && c2.wrapping_mul(d2) as int == t2_int);
        assert(num as int == t1_int + t2_int + 8);
    };
    let sh: i64 = num >> 4u32;
    assert((sh as i128) == ((num as i128) >> 4i128)) by (bit_vector)
        requires sh == (num >> 4u32);
    let p: i64 = if sh < lo64 { lo64 } else if sh > hi64 { hi64 } else { sh };
    assert(p == predict_ar2_spec(d1, d2, coefs, width));
    let pa: i64 = p.wrapping_add(cur);
    let ps: i64 = cur.wrapping_sub(p);
    assert(pa == add(p, cur) && ps == sub(cur, p)) by (bit_vector)
        requires pa == p.wrapping_add(cur), ps == cur.wrapping_sub(p);
    let v_add: i64 = (pa << sh64) >> sh64;
    let v_sub: i64 = (ps << sh64) >> sh64;
    assert(
        v_add == (((add(p as u64, cur as u64) << sh64) as i64) >> sh64)
        && ((((v_add as u64) << sh64) as i64) >> sh64) == v_add
    ) by (bit_vector)
        requires
            1 <= width <= 57,
            sh64 == (64 - width) as u32,
            pa == add(p, cur),
            v_add == ((pa << sh64) >> sh64);
    assert(
        v_sub == (((sub((((cur as u64) << sh64) as i64 >> sh64) as u64, p as u64) << sh64) as i64) >> sh64)
        && ((((v_sub as u64) << sh64) as i64) >> sh64) == v_sub
    ) by (bit_vector)
        requires
            1 <= width <= 57,
            sh64 == (64 - width) as u32,
            ps == sub(cur, p),
            v_sub == ((ps << sh64) >> sh64);
}

/// Pure bit-exact equivalence of branchless `i32` Delta-AR(2) step (`peel_undiff`) for `1 <= width <= 25`.
pub proof fn lemma_delta_ar2_i32_step_equiv(
    rm3: i64,
    rm2: i64,
    rm1: i64,
    rt: i64,
    coefs: Ar2Coefs,
    width: u32,
)
    requires
        1 <= width <= 25,
        coefs.is_valid_q4(),
    ensures
        ({
            let sh32: u32 = (32 - width) as u32;
            let half32: i32 = 1i32 << ((width - 1) as u32);
            let lo32: i32 = (0i32 - half32) as i32;
            let hi32: i32 = (half32 - 1i32) as i32;
            let v3: i32 = rm3 as i32;
            let v2: i32 = rm2 as i32;
            let v1: i32 = rm1 as i32;
            let v0: i32 = rt as i32;
            let d2: i32 = (sub(v2, v3) << sh32) >> sh32;
            let d1: i32 = (sub(v1, v2) << sh32) >> sh32;
            let num: i32 = add(add(mul(coefs.c1, d1), mul(coefs.c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo32 { lo32 } else if sh > hi32 { hi32 } else { sh };
            let v_inv: i64 = ((add(add(v1, pd), v0) << sh32) >> sh32) as i64;
            let v_fwd: i64 = ((sub(sub(v0, v1), pd) << sh32) >> sh32) as i64;
            let d1_s = wrap_sub_spec(rm1, rm2, width);
            let d2_s = wrap_sub_spec(rm2, rm3, width);
            let pd_s = predict_ar2_spec(d1_s, d2_s, coefs, width);
            let pl_s = wrap_add_spec(rm1, pd_s, width);
            d1 as i64 == d1_s
                && d2 as i64 == d2_s
                && pd as i64 == pd_s
                && v_inv == wrap_add_spec(pl_s, rt, width)
                && v_fwd == wrap_sub_spec(sign_extend_spec(rt as u64, width), pl_s, width)
                && in_signed_width(v_inv, width)
                && in_signed_width(v_fwd, width)
        }),
{
    let wshift: u32 = (64 - width) as u32;
    let sh32: u32 = (32 - width) as u32;
    let v3: i32 = rm3 as i32;
    let v2: i32 = rm2 as i32;
    let v1: i32 = rm1 as i32;
    let v0: i32 = rt as i32;
    let d2: i32 = (sub(v2, v3) << sh32) >> sh32;
    let d1: i32 = (sub(v1, v2) << sh32) >> sh32;
    assert(
        d1 as i64 == (((sub(rm1 as u64, rm2 as u64) << wshift) as i64) >> wshift)
        && d2 as i64 == (((sub(rm2 as u64, rm3 as u64) << wshift) as i64) >> wshift)
        && ((((d1 as i64 as u64) << wshift) as i64) >> wshift) == d1 as i64
        && ((((d2 as i64 as u64) << wshift) as i64) >> wshift) == d2 as i64
    ) by (bit_vector)
        requires
            1 <= width <= 25,
            wshift == (64 - width) as u32,
            sh32 == (32 - width) as u32,
            v3 == rm3 as i32,
            v2 == rm2 as i32,
            v1 == rm1 as i32,
            d2 == ((sub(v2, v3) << sh32) >> sh32),
            d1 == ((sub(v1, v2) << sh32) >> sh32);
    lemma_ar2_i32_step_equiv(d1 as i64, d2 as i64, 0, coefs, width);
    let half32: i32 = 1i32 << ((width - 1) as u32);
    let lo32: i32 = (0i32 - half32) as i32;
    let hi32: i32 = (half32 - 1i32) as i32;
    let num: i32 = add(add(mul(coefs.c1, d1), mul(coefs.c2, d2)), 8i32);
    let sh: i32 = num >> 4u32;
    let pd: i32 = if sh < lo32 { lo32 } else if sh > hi32 { hi32 } else { sh };
    let v_inv: i64 = ((add(add(v1, pd), v0) << sh32) >> sh32) as i64;
    let v_fwd: i64 = ((sub(sub(v0, v1), pd) << sh32) >> sh32) as i64;
    assert(
        v_inv == (((add((((add(rm1 as u64, pd as i64 as u64) << wshift) as i64) >> wshift) as u64, rt as u64) << wshift) as i64) >> wshift)
        && ((((v_inv as u64) << wshift) as i64) >> wshift) == v_inv
    ) by (bit_vector)
        requires
            1 <= width <= 25,
            wshift == (64 - width) as u32,
            sh32 == (32 - width) as u32,
            v1 == rm1 as i32,
            v0 == rt as i32,
            v_inv == ((add(add(v1, pd), v0) << sh32) >> sh32) as i64;
    assert(
        v_fwd == (((sub((((rt as u64) << wshift) as i64 >> wshift) as u64, (((add(rm1 as u64, pd as i64 as u64) << wshift) as i64) >> wshift) as u64) << wshift) as i64) >> wshift)
        && ((((v_fwd as u64) << wshift) as i64) >> wshift) == v_fwd
    ) by (bit_vector)
        requires
            1 <= width <= 25,
            wshift == (64 - width) as u32,
            sh32 == (32 - width) as u32,
            v1 == rm1 as i32,
            v0 == rt as i32,
            v_fwd == ((sub(sub(v0, v1), pd) << sh32) >> sh32) as i64;
}

/// Pure bit-exact equivalence of branchless `i64` Delta-AR(2) step (`peel_undiff`) for `1 <= width <= 57`.
pub proof fn lemma_delta_ar2_i64_step_equiv(
    rm3: i64,
    rm2: i64,
    rm1: i64,
    rt: i64,
    coefs: Ar2Coefs,
    width: u32,
)
    requires
        1 <= width <= 57,
        coefs.is_valid_q4(),
    ensures
        ({
            let sh64: u32 = (64 - width) as u32;
            let half64: i64 = 1i64 << ((width - 1) as u32);
            let lo64: i64 = (0i64 - half64) as i64;
            let hi64: i64 = (half64 - 1i64) as i64;
            let d2: i64 = (rm2.wrapping_sub(rm3) << sh64) >> sh64;
            let d1: i64 = (rm1.wrapping_sub(rm2) << sh64) >> sh64;
            let c1: i64 = coefs.c1 as i64;
            let c2: i64 = coefs.c2 as i64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let pd: i64 = if sh < lo64 { lo64 } else if sh > hi64 { hi64 } else { sh };
            let v_inv: i64 = (rm1.wrapping_add(pd).wrapping_add(rt) << sh64) >> sh64;
            let v_fwd: i64 = (rt.wrapping_sub(rm1).wrapping_sub(pd) << sh64) >> sh64;
            let d1_s = wrap_sub_spec(rm1, rm2, width);
            let d2_s = wrap_sub_spec(rm2, rm3, width);
            let pd_s = predict_ar2_spec(d1_s, d2_s, coefs, width);
            let pl_s = wrap_add_spec(rm1, pd_s, width);
            d1 == d1_s
                && d2 == d2_s
                && pd == pd_s
                && v_inv == wrap_add_spec(pl_s, rt, width)
                && v_fwd == wrap_sub_spec(sign_extend_spec(rt as u64, width), pl_s, width)
                && in_signed_width(v_inv, width)
                && in_signed_width(v_fwd, width)
        }),
{
    let sh64: u32 = (64 - width) as u32;
    let raw_d2 = rm2.wrapping_sub(rm3);
    let raw_d1 = rm1.wrapping_sub(rm2);
    assert(raw_d2 == sub(rm2, rm3) && raw_d1 == sub(rm1, rm2)) by (bit_vector)
        requires raw_d2 == rm2.wrapping_sub(rm3), raw_d1 == rm1.wrapping_sub(rm2);
    let d2: i64 = (raw_d2 << sh64) >> sh64;
    let d1: i64 = (raw_d1 << sh64) >> sh64;
    assert(
        d1 == (((sub(rm1 as u64, rm2 as u64) << sh64) as i64) >> sh64)
        && d2 == (((sub(rm2 as u64, rm3 as u64) << sh64) as i64) >> sh64)
        && ((((d1 as u64) << sh64) as i64) >> sh64) == d1
        && ((((d2 as u64) << sh64) as i64) >> sh64) == d2
    ) by (bit_vector)
        requires
            1 <= width <= 57,
            sh64 == (64 - width) as u32,
            d2 == ((sub(rm2, rm3) << sh64) >> sh64),
            d1 == ((sub(rm1, rm2) << sh64) >> sh64);
    lemma_ar2_i64_step_equiv(d1, d2, 0, coefs, width);
    let half64: i64 = 1i64 << ((width - 1) as u32);
    let lo64: i64 = (0i64 - half64) as i64;
    let hi64: i64 = (half64 - 1i64) as i64;
    let c1: i64 = coefs.c1 as i64;
    let c2: i64 = coefs.c2 as i64;
    let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
    let sh: i64 = num >> 4u32;
    let pd: i64 = if sh < lo64 { lo64 } else if sh > hi64 { hi64 } else { sh };
    let sum = rm1.wrapping_add(pd).wrapping_add(rt);
    let diff = rt.wrapping_sub(rm1).wrapping_sub(pd);
    assert(sum == add(add(rm1, pd), rt) && diff == sub(sub(rt, rm1), pd)) by (bit_vector)
        requires sum == rm1.wrapping_add(pd).wrapping_add(rt), diff == rt.wrapping_sub(rm1).wrapping_sub(pd);
    let v_inv: i64 = (sum << sh64) >> sh64;
    let v_fwd: i64 = (diff << sh64) >> sh64;
    let pl: i64 = ((add(rm1 as u64, pd as u64) << sh64) as i64) >> sh64;
    let se_rt: i64 = ((rt as u64) << sh64) as i64 >> sh64;
    let ap: u64 = add(rm1 as u64, pd as u64);
    assert(
        ((pl as u64) << sh64) == (ap << sh64)
        && ((se_rt as u64) << sh64) == ((rt as u64) << sh64)
    ) by (bit_vector)
        requires
            sh64 <= 63u32,
            pl == (((ap << sh64) as i64) >> sh64),
            se_rt == (((rt as u64) << sh64) as i64 >> sh64);
    assert((add(pl as u64, rt as u64) << sh64) == (add(ap, rt as u64) << sh64)) by (bit_vector)
        requires
            sh64 <= 63u32,
            ((pl as u64) << sh64) == (ap << sh64);
    assert((sub(se_rt as u64, pl as u64) << sh64) == (sub(rt as u64, ap) << sh64)) by (bit_vector)
        requires
            sh64 <= 63u32,
            ((pl as u64) << sh64) == (ap << sh64),
            ((se_rt as u64) << sh64) == ((rt as u64) << sh64);
    assert(
        (sum as u64) == add(ap, rt as u64)
        && (diff as u64) == sub(rt as u64, ap)
    ) by (bit_vector)
        requires
            ap == add(rm1 as u64, pd as u64),
            sum == add(add(rm1, pd), rt),
            diff == sub(sub(rt, rm1), pd);
    assert(
        v_inv == (((add(pl as u64, rt as u64) << sh64) as i64) >> sh64)
        && v_fwd == (((sub(se_rt as u64, pl as u64) << sh64) as i64) >> sh64)
        && ((((v_inv as u64) << sh64) as i64) >> sh64) == v_inv
        && ((((v_fwd as u64) << sh64) as i64) >> sh64) == v_fwd
    ) by (bit_vector)
        requires
            sh64 <= 63u32,
            (add(pl as u64, rt as u64) << sh64) == ((sum as u64) << sh64),
            (sub(se_rt as u64, pl as u64) << sh64) == ((diff as u64) << sh64),
            v_inv == ((sum << sh64) >> sh64),
            v_fwd == ((diff << sh64) >> sh64);
}

#[inline(always)]
pub(crate) fn ar2_inv_lane_i32(m2: i32, m1: i32, rt: i32, c1: i32, c2: i32, lo: i32, hi: i32, sh32: u32) -> (out: i64)
    requires
        sh32 <= 31,
    ensures
        ({
            let num: i32 = add(add(mul(c1, m1), mul(c2, m2)), 8i32);
            let sh: i32 = num >> 4u32;
            let p: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == ((add(p, rt) << sh32) >> sh32) as i64
        }),
{
    let t1 = c1.wrapping_mul(m1);
    let t2 = c2.wrapping_mul(m2);
    let num = t1.wrapping_add(t2).wrapping_add(8);
    let sh = num >> 4;
    let p = if sh < lo { lo } else if sh > hi { hi } else { sh };
    let sum = p.wrapping_add(rt);
    let o = (sum << sh32) >> sh32;
    proof {
        assert(c1.wrapping_mul(m1) == mul(c1, m1) && c2.wrapping_mul(m2) == mul(c2, m2)) by (bit_vector);
        assert(t1.wrapping_add(t2).wrapping_add(8i32) == add(add(t1, t2), 8i32)) by (bit_vector);
        assert(p.wrapping_add(rt) == add(p, rt)) by (bit_vector);
    }
    o as i64
}

#[inline(always)]
pub(crate) fn ar2_fwd_lane_i32(m2: i32, m1: i32, rt: i32, c1: i32, c2: i32, lo: i32, hi: i32, sh32: u32) -> (out: i64)
    requires
        sh32 <= 31,
    ensures
        ({
            let num: i32 = add(add(mul(c1, m1), mul(c2, m2)), 8i32);
            let sh: i32 = num >> 4u32;
            let p: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == ((sub(rt, p) << sh32) >> sh32) as i64
        }),
{
    let t1 = c1.wrapping_mul(m1);
    let t2 = c2.wrapping_mul(m2);
    let num = t1.wrapping_add(t2).wrapping_add(8);
    let sh = num >> 4;
    let p = if sh < lo { lo } else if sh > hi { hi } else { sh };
    let diff = rt.wrapping_sub(p);
    let o = (diff << sh32) >> sh32;
    proof {
        assert(c1.wrapping_mul(m1) == mul(c1, m1) && c2.wrapping_mul(m2) == mul(c2, m2)) by (bit_vector);
        assert(t1.wrapping_add(t2).wrapping_add(8i32) == add(add(t1, t2), 8i32)) by (bit_vector);
        assert(rt.wrapping_sub(p) == sub(rt, p)) by (bit_vector);
    }
    o as i64
}

#[inline(always)]
pub(crate) fn ar2_inv_lane_i64(m2: i64, m1: i64, rt: i64, c1: i64, c2: i64, lo: i64, hi: i64, sh64: u32) -> (out: i64)
    requires
        sh64 <= 63,
    ensures
        ({
            let num: i64 = c1.wrapping_mul(m1).wrapping_add(c2.wrapping_mul(m2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let p: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == (p.wrapping_add(rt) << sh64) >> sh64
        }),
{
    let num = c1.wrapping_mul(m1).wrapping_add(c2.wrapping_mul(m2)).wrapping_add(8);
    let sh = num >> 4;
    let p = if sh < lo { lo } else if sh > hi { hi } else { sh };
    (p.wrapping_add(rt) << sh64) >> sh64
}

#[inline(always)]
pub(crate) fn ar2_fwd_lane_i64(m2: i64, m1: i64, rt: i64, c1: i64, c2: i64, lo: i64, hi: i64, sh64: u32) -> (out: i64)
    requires
        sh64 <= 63,
    ensures
        ({
            let num: i64 = c1.wrapping_mul(m1).wrapping_add(c2.wrapping_mul(m2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let p: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == (rt.wrapping_sub(p) << sh64) >> sh64
        }),
{
    let num = c1.wrapping_mul(m1).wrapping_add(c2.wrapping_mul(m2)).wrapping_add(8);
    let sh = num >> 4;
    let p = if sh < lo { lo } else if sh > hi { hi } else { sh };
    (rt.wrapping_sub(p) << sh64) >> sh64
}

#[inline(always)]
fn delta_ar2_inv_lane_i32(m3: i32, m2: i32, m1: i32, rt: i32, c1: i32, c2: i32, lo: i32, hi: i32, sh32: u32) -> (out: i64)
    requires
        sh32 <= 31,
    ensures
        ({
            let d2: i32 = (sub(m2, m3) << sh32) >> sh32;
            let d1: i32 = (sub(m1, m2) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == ((add(add(m1, pd), rt) << sh32) >> sh32) as i64
        }),
{
    let raw_d2 = m2.wrapping_sub(m3);
    let raw_d1 = m1.wrapping_sub(m2);
    let d2 = (raw_d2 << sh32) >> sh32;
    let d1 = (raw_d1 << sh32) >> sh32;
    let t1 = c1.wrapping_mul(d1);
    let t2 = c2.wrapping_mul(d2);
    let num = t1.wrapping_add(t2).wrapping_add(8);
    let sh = num >> 4;
    let pd = if sh < lo { lo } else if sh > hi { hi } else { sh };
    let sum = m1.wrapping_add(pd).wrapping_add(rt);
    let o = (sum << sh32) >> sh32;
    proof {
        assert(m2.wrapping_sub(m3) == sub(m2, m3) && m1.wrapping_sub(m2) == sub(m1, m2)) by (bit_vector);
        assert(c1.wrapping_mul(d1) == mul(c1, d1) && c2.wrapping_mul(d2) == mul(c2, d2)) by (bit_vector);
        assert(t1.wrapping_add(t2).wrapping_add(8i32) == add(add(t1, t2), 8i32)) by (bit_vector);
        assert(m1.wrapping_add(pd).wrapping_add(rt) == add(add(m1, pd), rt)) by (bit_vector);
    }
    o as i64
}

#[inline(always)]
fn delta_ar2_fwd_lane_i32(m3: i32, m2: i32, m1: i32, rt: i32, c1: i32, c2: i32, lo: i32, hi: i32, sh32: u32) -> (out: i64)
    requires
        sh32 <= 31,
    ensures
        ({
            let d2: i32 = (sub(m2, m3) << sh32) >> sh32;
            let d1: i32 = (sub(m1, m2) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == ((sub(sub(rt, m1), pd) << sh32) >> sh32) as i64
        }),
{
    let raw_d2 = m2.wrapping_sub(m3);
    let raw_d1 = m1.wrapping_sub(m2);
    let d2 = (raw_d2 << sh32) >> sh32;
    let d1 = (raw_d1 << sh32) >> sh32;
    let t1 = c1.wrapping_mul(d1);
    let t2 = c2.wrapping_mul(d2);
    let num = t1.wrapping_add(t2).wrapping_add(8);
    let sh = num >> 4;
    let pd = if sh < lo { lo } else if sh > hi { hi } else { sh };
    let diff = rt.wrapping_sub(m1).wrapping_sub(pd);
    let o = (diff << sh32) >> sh32;
    proof {
        assert(m2.wrapping_sub(m3) == sub(m2, m3) && m1.wrapping_sub(m2) == sub(m1, m2)) by (bit_vector);
        assert(c1.wrapping_mul(d1) == mul(c1, d1) && c2.wrapping_mul(d2) == mul(c2, d2)) by (bit_vector);
        assert(t1.wrapping_add(t2).wrapping_add(8i32) == add(add(t1, t2), 8i32)) by (bit_vector);
        assert(rt.wrapping_sub(m1).wrapping_sub(pd) == sub(sub(rt, m1), pd)) by (bit_vector);
    }
    o as i64
}

#[inline(always)]
fn delta_ar2_inv_lane_i64(m3: i64, m2: i64, m1: i64, rt: i64, c1: i64, c2: i64, lo: i64, hi: i64, sh64: u32) -> (out: i64)
    requires
        sh64 <= 63,
    ensures
        ({
            let d2: i64 = (m2.wrapping_sub(m3) << sh64) >> sh64;
            let d1: i64 = (m1.wrapping_sub(m2) << sh64) >> sh64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let pd: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == (m1.wrapping_add(pd).wrapping_add(rt) << sh64) >> sh64
        }),
{
    let d2 = (m2.wrapping_sub(m3) << sh64) >> sh64;
    let d1 = (m1.wrapping_sub(m2) << sh64) >> sh64;
    let num = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8);
    let sh = num >> 4;
    let pd = if sh < lo { lo } else if sh > hi { hi } else { sh };
    (m1.wrapping_add(pd).wrapping_add(rt) << sh64) >> sh64
}

#[inline(always)]
fn delta_ar2_fwd_lane_i64(m3: i64, m2: i64, m1: i64, rt: i64, c1: i64, c2: i64, lo: i64, hi: i64, sh64: u32) -> (out: i64)
    requires
        sh64 <= 63,
    ensures
        ({
            let d2: i64 = (m2.wrapping_sub(m3) << sh64) >> sh64;
            let d1: i64 = (m1.wrapping_sub(m2) << sh64) >> sh64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let pd: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out == (rt.wrapping_sub(m1).wrapping_sub(pd) << sh64) >> sh64
        }),
{
    let d2 = (m2.wrapping_sub(m3) << sh64) >> sh64;
    let d1 = (m1.wrapping_sub(m2) << sh64) >> sh64;
    let num = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8);
    let sh = num >> 4;
    let pd = if sh < lo { lo } else if sh > hi { hi } else { sh };
    (rt.wrapping_sub(m1).wrapping_sub(pd) << sh64) >> sh64
}

#[inline(always)]
pub(crate) fn ar2_inv_4_i32(
    m2: [i32; 4],
    m1: [i32; 4],
    rt: [i32; 4],
    c1: i32,
    c2: i32,
    lo: i32,
    hi: i32,
    sh32: u32,
) -> (out: [i64; 4])
    requires
        sh32 <= 31,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let num: i32 = add(add(mul(c1, m1[k]), mul(c2, m2[k])), 8i32);
            let sh: i32 = num >> 4u32;
            let p: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == ((add(p, rt[k]) << sh32) >> sh32) as i64
        }),
{
    [
        ar2_inv_lane_i32(m2[0], m1[0], rt[0], c1, c2, lo, hi, sh32),
        ar2_inv_lane_i32(m2[1], m1[1], rt[1], c1, c2, lo, hi, sh32),
        ar2_inv_lane_i32(m2[2], m1[2], rt[2], c1, c2, lo, hi, sh32),
        ar2_inv_lane_i32(m2[3], m1[3], rt[3], c1, c2, lo, hi, sh32),
    ]
}

#[inline(always)]
pub(crate) fn ar2_fwd_4_i32(
    m2: [i32; 4],
    m1: [i32; 4],
    rt: [i32; 4],
    c1: i32,
    c2: i32,
    lo: i32,
    hi: i32,
    sh32: u32,
) -> (out: [i64; 4])
    requires
        sh32 <= 31,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let num: i32 = add(add(mul(c1, m1[k]), mul(c2, m2[k])), 8i32);
            let sh: i32 = num >> 4u32;
            let p: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == ((sub(rt[k], p) << sh32) >> sh32) as i64
        }),
{
    [
        ar2_fwd_lane_i32(m2[0], m1[0], rt[0], c1, c2, lo, hi, sh32),
        ar2_fwd_lane_i32(m2[1], m1[1], rt[1], c1, c2, lo, hi, sh32),
        ar2_fwd_lane_i32(m2[2], m1[2], rt[2], c1, c2, lo, hi, sh32),
        ar2_fwd_lane_i32(m2[3], m1[3], rt[3], c1, c2, lo, hi, sh32),
    ]
}

#[inline(always)]
pub(crate) fn ar2_inv_4_i64(
    m2: [i64; 4],
    m1: [i64; 4],
    rt: [i64; 4],
    c1: i64,
    c2: i64,
    lo: i64,
    hi: i64,
    sh64: u32,
) -> (out: [i64; 4])
    requires
        sh64 <= 63,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let num: i64 = c1.wrapping_mul(m1[k]).wrapping_add(c2.wrapping_mul(m2[k])).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let p: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == (p.wrapping_add(rt[k]) << sh64) >> sh64
        }),
{
    [
        ar2_inv_lane_i64(m2[0], m1[0], rt[0], c1, c2, lo, hi, sh64),
        ar2_inv_lane_i64(m2[1], m1[1], rt[1], c1, c2, lo, hi, sh64),
        ar2_inv_lane_i64(m2[2], m1[2], rt[2], c1, c2, lo, hi, sh64),
        ar2_inv_lane_i64(m2[3], m1[3], rt[3], c1, c2, lo, hi, sh64),
    ]
}

#[inline(always)]
pub(crate) fn ar2_fwd_4_i64(
    m2: [i64; 4],
    m1: [i64; 4],
    rt: [i64; 4],
    c1: i64,
    c2: i64,
    lo: i64,
    hi: i64,
    sh64: u32,
) -> (out: [i64; 4])
    requires
        sh64 <= 63,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let num: i64 = c1.wrapping_mul(m1[k]).wrapping_add(c2.wrapping_mul(m2[k])).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let p: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == (rt[k].wrapping_sub(p) << sh64) >> sh64
        }),
{
    [
        ar2_fwd_lane_i64(m2[0], m1[0], rt[0], c1, c2, lo, hi, sh64),
        ar2_fwd_lane_i64(m2[1], m1[1], rt[1], c1, c2, lo, hi, sh64),
        ar2_fwd_lane_i64(m2[2], m1[2], rt[2], c1, c2, lo, hi, sh64),
        ar2_fwd_lane_i64(m2[3], m1[3], rt[3], c1, c2, lo, hi, sh64),
    ]
}

proof fn lemma_i32_wrap_ops(a: i32, b: i32)
    ensures
        a.wrapping_add(b) == add(a, b),
        a.wrapping_sub(b) == sub(a, b),
        a.wrapping_mul(b) == mul(a, b),
{
    assert(
        a.wrapping_add(b) == add(a, b)
        && a.wrapping_sub(b) == sub(a, b)
        && a.wrapping_mul(b) == mul(a, b)
    ) by (bit_vector);
}

#[inline(always)]
pub(crate) fn delta_ar2_inv_4_i32(
    m3: [i32; 4],
    m2: [i32; 4],
    m1: [i32; 4],
    rt: [i32; 4],
    c1: i32,
    c2: i32,
    lo: i32,
    hi: i32,
    sh32: u32,
) -> (out: [i64; 4])
    requires
        sh32 <= 31,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let d2: i32 = (sub(m2[k], m3[k]) << sh32) >> sh32;
            let d1: i32 = (sub(m1[k], m2[k]) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == ((add(add(m1[k], pd), rt[k]) << sh32) >> sh32) as i64
        }),
{
    let d2_0 = (m2[0].wrapping_sub(m3[0]) << sh32) >> sh32;
    let d2_1 = (m2[1].wrapping_sub(m3[1]) << sh32) >> sh32;
    let d2_2 = (m2[2].wrapping_sub(m3[2]) << sh32) >> sh32;
    let d2_3 = (m2[3].wrapping_sub(m3[3]) << sh32) >> sh32;
    let d1_0 = (m1[0].wrapping_sub(m2[0]) << sh32) >> sh32;
    let d1_1 = (m1[1].wrapping_sub(m2[1]) << sh32) >> sh32;
    let d1_2 = (m1[2].wrapping_sub(m2[2]) << sh32) >> sh32;
    let d1_3 = (m1[3].wrapping_sub(m2[3]) << sh32) >> sh32;
    let n0 = c1.wrapping_mul(d1_0).wrapping_add(c2.wrapping_mul(d2_0)).wrapping_add(8) >> 4;
    let n1 = c1.wrapping_mul(d1_1).wrapping_add(c2.wrapping_mul(d2_1)).wrapping_add(8) >> 4;
    let n2 = c1.wrapping_mul(d1_2).wrapping_add(c2.wrapping_mul(d2_2)).wrapping_add(8) >> 4;
    let n3 = c1.wrapping_mul(d1_3).wrapping_add(c2.wrapping_mul(d2_3)).wrapping_add(8) >> 4;
    let p0 = if n0 < lo { lo } else if n0 > hi { hi } else { n0 };
    let p1 = if n1 < lo { lo } else if n1 > hi { hi } else { n1 };
    let p2 = if n2 < lo { lo } else if n2 > hi { hi } else { n2 };
    let p3 = if n3 < lo { lo } else if n3 > hi { hi } else { n3 };
    let o0 = (m1[0].wrapping_add(p0).wrapping_add(rt[0]) << sh32) >> sh32;
    let o1 = (m1[1].wrapping_add(p1).wrapping_add(rt[1]) << sh32) >> sh32;
    let o2 = (m1[2].wrapping_add(p2).wrapping_add(rt[2]) << sh32) >> sh32;
    let o3 = (m1[3].wrapping_add(p3).wrapping_add(rt[3]) << sh32) >> sh32;
    proof {
        let d2s = [d2_0, d2_1, d2_2, d2_3];
        let d1s = [d1_0, d1_1, d1_2, d1_3];
        let ps = [p0, p1, p2, p3];
        assert forall|k: int| #![trigger d2s[k]] 0 <= k < 4 implies ({
            let d2: i32 = (sub(m2[k], m3[k]) << sh32) >> sh32;
            let d1: i32 = (sub(m1[k], m2[k]) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            d2s[k] == d2 && d1s[k] == d1 && ps[k] == pd
                && m1[k].wrapping_add(ps[k]).wrapping_add(rt[k]) == add(add(m1[k], pd), rt[k])
        }) by {
            lemma_i32_wrap_ops(m2[k], m3[k]);
            lemma_i32_wrap_ops(m1[k], m2[k]);
            lemma_i32_wrap_ops(c1, d1s[k]);
            lemma_i32_wrap_ops(c2, d2s[k]);
            lemma_i32_wrap_ops(c1.wrapping_mul(d1s[k]), c2.wrapping_mul(d2s[k]));
            lemma_i32_wrap_ops(c1.wrapping_mul(d1s[k]).wrapping_add(c2.wrapping_mul(d2s[k])), 8i32);
            lemma_i32_wrap_ops(m1[k], ps[k]);
            lemma_i32_wrap_ops(m1[k].wrapping_add(ps[k]), rt[k]);
        };
    }
    [o0 as i64, o1 as i64, o2 as i64, o3 as i64]
}

#[inline(always)]
pub(crate) fn delta_ar2_fwd_4_i32(
    m3: [i32; 4],
    m2: [i32; 4],
    m1: [i32; 4],
    rt: [i32; 4],
    c1: i32,
    c2: i32,
    lo: i32,
    hi: i32,
    sh32: u32,
) -> (out: [i64; 4])
    requires
        sh32 <= 31,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let d2: i32 = (sub(m2[k], m3[k]) << sh32) >> sh32;
            let d1: i32 = (sub(m1[k], m2[k]) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == ((sub(sub(rt[k], m1[k]), pd) << sh32) >> sh32) as i64
        }),
{
    let d2_0 = (m2[0].wrapping_sub(m3[0]) << sh32) >> sh32;
    let d2_1 = (m2[1].wrapping_sub(m3[1]) << sh32) >> sh32;
    let d2_2 = (m2[2].wrapping_sub(m3[2]) << sh32) >> sh32;
    let d2_3 = (m2[3].wrapping_sub(m3[3]) << sh32) >> sh32;
    let d1_0 = (m1[0].wrapping_sub(m2[0]) << sh32) >> sh32;
    let d1_1 = (m1[1].wrapping_sub(m2[1]) << sh32) >> sh32;
    let d1_2 = (m1[2].wrapping_sub(m2[2]) << sh32) >> sh32;
    let d1_3 = (m1[3].wrapping_sub(m2[3]) << sh32) >> sh32;
    let n0 = c1.wrapping_mul(d1_0).wrapping_add(c2.wrapping_mul(d2_0)).wrapping_add(8) >> 4;
    let n1 = c1.wrapping_mul(d1_1).wrapping_add(c2.wrapping_mul(d2_1)).wrapping_add(8) >> 4;
    let n2 = c1.wrapping_mul(d1_2).wrapping_add(c2.wrapping_mul(d2_2)).wrapping_add(8) >> 4;
    let n3 = c1.wrapping_mul(d1_3).wrapping_add(c2.wrapping_mul(d2_3)).wrapping_add(8) >> 4;
    let p0 = if n0 < lo { lo } else if n0 > hi { hi } else { n0 };
    let p1 = if n1 < lo { lo } else if n1 > hi { hi } else { n1 };
    let p2 = if n2 < lo { lo } else if n2 > hi { hi } else { n2 };
    let p3 = if n3 < lo { lo } else if n3 > hi { hi } else { n3 };
    let o0 = (rt[0].wrapping_sub(m1[0]).wrapping_sub(p0) << sh32) >> sh32;
    let o1 = (rt[1].wrapping_sub(m1[1]).wrapping_sub(p1) << sh32) >> sh32;
    let o2 = (rt[2].wrapping_sub(m1[2]).wrapping_sub(p2) << sh32) >> sh32;
    let o3 = (rt[3].wrapping_sub(m1[3]).wrapping_sub(p3) << sh32) >> sh32;
    proof {
        let d2s = [d2_0, d2_1, d2_2, d2_3];
        let d1s = [d1_0, d1_1, d1_2, d1_3];
        let ps = [p0, p1, p2, p3];
        assert forall|k: int| #![trigger d2s[k]] 0 <= k < 4 implies ({
            let d2: i32 = (sub(m2[k], m3[k]) << sh32) >> sh32;
            let d1: i32 = (sub(m1[k], m2[k]) << sh32) >> sh32;
            let num: i32 = add(add(mul(c1, d1), mul(c2, d2)), 8i32);
            let sh: i32 = num >> 4u32;
            let pd: i32 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            d2s[k] == d2 && d1s[k] == d1 && ps[k] == pd
                && rt[k].wrapping_sub(m1[k]).wrapping_sub(ps[k]) == sub(sub(rt[k], m1[k]), pd)
        }) by {
            lemma_i32_wrap_ops(m2[k], m3[k]);
            lemma_i32_wrap_ops(m1[k], m2[k]);
            lemma_i32_wrap_ops(c1, d1s[k]);
            lemma_i32_wrap_ops(c2, d2s[k]);
            lemma_i32_wrap_ops(c1.wrapping_mul(d1s[k]), c2.wrapping_mul(d2s[k]));
            lemma_i32_wrap_ops(c1.wrapping_mul(d1s[k]).wrapping_add(c2.wrapping_mul(d2s[k])), 8i32);
            lemma_i32_wrap_ops(rt[k], m1[k]);
            lemma_i32_wrap_ops(rt[k].wrapping_sub(m1[k]), ps[k]);
        };
    }
    [o0 as i64, o1 as i64, o2 as i64, o3 as i64]
}

#[inline(always)]
pub(crate) fn delta_ar2_inv_4_i64(
    m3: [i64; 4],
    m2: [i64; 4],
    m1: [i64; 4],
    rt: [i64; 4],
    c1: i64,
    c2: i64,
    lo: i64,
    hi: i64,
    sh64: u32,
) -> (out: [i64; 4])
    requires
        sh64 <= 63,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let d2: i64 = (m2[k].wrapping_sub(m3[k]) << sh64) >> sh64;
            let d1: i64 = (m1[k].wrapping_sub(m2[k]) << sh64) >> sh64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let pd: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == (m1[k].wrapping_add(pd).wrapping_add(rt[k]) << sh64) >> sh64
        }),
{
    [
        delta_ar2_inv_lane_i64(m3[0], m2[0], m1[0], rt[0], c1, c2, lo, hi, sh64),
        delta_ar2_inv_lane_i64(m3[1], m2[1], m1[1], rt[1], c1, c2, lo, hi, sh64),
        delta_ar2_inv_lane_i64(m3[2], m2[2], m1[2], rt[2], c1, c2, lo, hi, sh64),
        delta_ar2_inv_lane_i64(m3[3], m2[3], m1[3], rt[3], c1, c2, lo, hi, sh64),
    ]
}

#[inline(always)]
pub(crate) fn delta_ar2_fwd_4_i64(
    m3: [i64; 4],
    m2: [i64; 4],
    m1: [i64; 4],
    rt: [i64; 4],
    c1: i64,
    c2: i64,
    lo: i64,
    hi: i64,
    sh64: u32,
) -> (out: [i64; 4])
    requires
        sh64 <= 63,
    ensures
        forall|k: int| #![trigger out[k]] 0 <= k < 4 ==> ({
            let d2: i64 = (m2[k].wrapping_sub(m3[k]) << sh64) >> sh64;
            let d1: i64 = (m1[k].wrapping_sub(m2[k]) << sh64) >> sh64;
            let num: i64 = c1.wrapping_mul(d1).wrapping_add(c2.wrapping_mul(d2)).wrapping_add(8i64);
            let sh: i64 = num >> 4u32;
            let pd: i64 = if sh < lo { lo } else if sh > hi { hi } else { sh };
            out[k] == (rt[k].wrapping_sub(m1[k]).wrapping_sub(pd) << sh64) >> sh64
        }),
{
    [
        delta_ar2_fwd_lane_i64(m3[0], m2[0], m1[0], rt[0], c1, c2, lo, hi, sh64),
        delta_ar2_fwd_lane_i64(m3[1], m2[1], m1[1], rt[1], c1, c2, lo, hi, sh64),
        delta_ar2_fwd_lane_i64(m3[2], m2[2], m1[2], rt[2], c1, c2, lo, hi, sh64),
        delta_ar2_fwd_lane_i64(m3[3], m2[3], m1[3], rt[3], c1, c2, lo, hi, sh64),
    ]
}

} // verus!
