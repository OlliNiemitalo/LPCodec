use crate::subexp::{wrap_add, wrap_sub};

/// Fixed-point shift for LP coefficients in the `LPCodec1` candidate: Q4 (`COEF_DIVISOR = 16`).
pub const COEF_SHIFT: u32 = 4;
pub const COEF_DIVISOR: i32 = 1 << COEF_SHIFT;
pub const COEF_HALF: i128 = 1i128 << (COEF_SHIFT - 1);

/// Fixed-point Q4 AR(2) coefficients scaled by `16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ar2Coefs {
    pub c1: i32,
    pub c2: i32,
}

impl Ar2Coefs {
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.c1 == 0 && self.c2 == 0
    }
}

/// Clamp `(c1, c2)` inside the discrete-time Q4 stability triangle (`|c2| < 16` and
/// `|c1| < 16 - c2`), allowing the exact 2nd-order difference unit root `(c1 = 16, c2 = 0)`.
#[inline]
pub fn sanitize_ar2(c1: i32, c2: i32) -> Ar2Coefs {
    if c1 == COEF_DIVISOR && c2 == 0 {
        return Ar2Coefs {
            c1: COEF_DIVISOR,
            c2: 0,
        };
    }
    let c2 = c2.clamp(-(COEF_DIVISOR - 1), COEF_DIVISOR - 1);
    let max_c1 = (COEF_DIVISOR - c2 - 1).max(0);
    let c1 = c1.clamp(-max_c1, max_c1);
    Ar2Coefs { c1, c2 }
}

/// Saturate an `i128` value to the signed `width`-bit range `[-2^(width-1), 2^(width-1) - 1]`.
#[inline]
pub fn sat_signed(v: i128, width: u32) -> i64 {
    debug_assert!((1..=64).contains(&width));
    if width == 64 {
        v.clamp(i64::MIN as i128, i64::MAX as i128) as i64
    } else {
        let lo = -(1i128 << (width - 1));
        let hi = (1i128 << (width - 1)) - 1;
        v.clamp(lo, hi) as i64
    }
}

/// Fixed-point Q4 AR(2) prediction (rounding half-up, zero divisions).
#[inline]
pub fn predict_ar2(d1: i64, d2: i64, coefs: Ar2Coefs, width: u32) -> i64 {
    let num = (coefs.c1 as i128) * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128) + COEF_HALF;
    sat_signed(num >> COEF_SHIFT, width)
}

/// Fixed-point Q4 1-tap cross-slice prediction.
#[inline]
pub fn predict_gain(prev: i64, d0: i32, width: u32) -> i64 {
    let num = (d0 as i128) * (prev as i128) + COEF_HALF;
    sat_signed(num >> COEF_SHIFT, width)
}

/// Shared deterministic state for Anchor + Delta + Q4 AR(2) (`ZeroReset` across `nodata` gaps).
#[derive(Debug, Clone, Copy)]
pub struct DeltaAr2State {
    level: i64,
    d1: i64,
    d2: i64,
    gap: bool,
    coefs: Ar2Coefs,
    width: u32,
}

impl DeltaAr2State {
    #[inline]
    pub const fn new(anchor: i64, coefs: Ar2Coefs, width: u32) -> Self {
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
    pub fn encode_valid(&mut self, sample: i64) -> i64 {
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
    pub fn decode_valid(&mut self, residual: i64) -> i64 {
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
    pub fn on_nodata(&mut self) {
        self.d1 = 0;
        self.d2 = 0;
        self.gap = true;
    }
}

/// Shared deterministic state for pure Q4 AR(2) (no delta, `ZeroReset` across `nodata` gaps).
#[derive(Debug, Clone, Copy)]
pub struct Ar2State {
    x1: i64,
    x2: i64,
    coefs: Ar2Coefs,
    width: u32,
}

impl Ar2State {
    #[inline]
    pub const fn new(coefs: Ar2Coefs, width: u32) -> Self {
        Self {
            x1: 0,
            x2: 0,
            coefs,
            width,
        }
    }

    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> i64 {
        let pred = predict_ar2(self.x1, self.x2, self.coefs, self.width);
        let residual = wrap_sub(sample, pred, self.width);
        self.x2 = self.x1;
        self.x1 = sample;
        residual
    }

    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> i64 {
        let pred = predict_ar2(self.x1, self.x2, self.coefs, self.width);
        let sample = wrap_add(pred, residual, self.width);
        self.x2 = self.x1;
        self.x1 = sample;
        sample
    }

    #[inline]
    pub fn on_nodata(&mut self) {
        self.x1 = 0;
        self.x2 = 0;
    }
}
