use crate::subexp::{wrap_add, wrap_sub};

/// How the predictor state propagates across `nodata` gaps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowMode {
    /// Reset lag history to zero across any gap on all passes (`LPCodec1` production behavior).
    ZeroReset,
    /// Open-loop shadow propagation with rounding-toward-zero and delta gap re-entry damping on all passes.
    FreeRunDamped,
    /// `FreeRunDamped` plus causal AR(2) Kalman back-smoothing on pure-AR(2) gap re-entry.
    FreeRunKalman,
    /// Free-run only on 1st-order differenced (`DeltaAr2State`) passes; `ZeroReset` on non-differenced `Ar2State` passes.
    DeltaOnlyFreeRun,
    /// `ZeroReset` on 1st-order differenced (`DeltaAr2State`) passes; `FreeRunDamped` on non-differenced `Ar2State` passes.
    ResidualOnlyFreeRun,
    /// `ZeroReset` on 1st-order differenced (`DeltaAr2State`) passes; `FreeRunKalman` on non-differenced `Ar2State` passes.
    ResidualOnlyKalman,
    /// `ZeroReset` on all `nodata` steps (zero free-run, zero divisions), with 1-tap `x2 <- sample`
    /// re-entry hold on `Ar2State` when `c1 > 0 && c2 < 0` to prevent 2nd-sample overshoot.
    ResidualOnlyHoldReentry,
    /// Adaptive short-gap Kalman: free-run + Kalman back-smooth across 1-2 sample interior speckles
    /// (`gap <= 2`), and snap back to `ZeroReset` (`level = pre_gap_level`, lags = 0) once `gap >= 3`
    /// (structural boundaries such as clouds, continents, and limbs).
    ShortGapKalman,
}

impl ShadowMode {
    pub const fn to_id(self) -> u64 {
        match self {
            Self::ZeroReset => 0,
            Self::FreeRunDamped => 1,
            Self::FreeRunKalman => 2,
            Self::DeltaOnlyFreeRun => 3,
            Self::ResidualOnlyFreeRun => 4,
            Self::ResidualOnlyKalman => 5,
            Self::ResidualOnlyHoldReentry => 6,
            Self::ShortGapKalman => 7,
        }
    }

    pub const fn from_id(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::ZeroReset),
            1 => Some(Self::FreeRunDamped),
            2 => Some(Self::FreeRunKalman),
            3 => Some(Self::DeltaOnlyFreeRun),
            4 => Some(Self::ResidualOnlyFreeRun),
            5 => Some(Self::ResidualOnlyKalman),
            6 => Some(Self::ResidualOnlyHoldReentry),
            7 => Some(Self::ShortGapKalman),
            _ => None,
        }
    }

    #[inline]
    pub const fn delta_free_runs(self) -> bool {
        matches!(
            self,
            Self::FreeRunDamped
                | Self::FreeRunKalman
                | Self::DeltaOnlyFreeRun
                | Self::ShortGapKalman
        )
    }

    #[inline]
    pub const fn residual_free_runs(self) -> bool {
        matches!(
            self,
            Self::FreeRunDamped
                | Self::FreeRunKalman
                | Self::ResidualOnlyFreeRun
                | Self::ResidualOnlyKalman
                | Self::ShortGapKalman
        )
    }

    #[inline]
    pub const fn residual_uses_kalman(self) -> bool {
        matches!(
            self,
            Self::FreeRunKalman | Self::ResidualOnlyKalman | Self::ShortGapKalman
        )
    }
}

/// Fixed-point AR(2) coefficients scaled by `2^shift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ar2Coefs {
    pub c1: i32,
    pub c2: i32,
}

/// Fixed-point steady-state Kalman / MA(2) innovation-feedback coefficients scaled by `2^shift`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ma2Coefs {
    pub t1: i32,
    pub t2: i32,
}

impl Ma2Coefs {
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.t1 == 0 && self.t2 == 0
    }
}

/// Clamp MA(2) coefficients `(t1, t2)` strictly inside the invertibility triangle
/// (all roots of `1 + (t1/D) z^-1 + (t2/D) z^-2` strictly inside the unit circle).
#[inline]
pub fn sanitize_ma2(t1: i32, t2: i32, shift: u32) -> Ma2Coefs {
    debug_assert!((1..=12).contains(&shift));
    let d = 1i32 << shift;
    let nt2 = (-t2).clamp(-(d - 1), d - 1);
    let max_nt1 = (d - nt2 - 1).max(0);
    let nt1 = (-t1).clamp(-max_nt1, max_nt1);
    Ma2Coefs { t1: -nt1, t2: -nt2 }
}

/// Clamp `(c1, c2)` inside the discrete-time stability triangle for denominator `D = 2^shift`:
/// `|c2| < D` and `|c1| < D - c2`, with one explicit exception: the exact 2nd-order difference
/// unit root `(c1 = D, c2 = 0)` (safe on valid steps; damped during `nodata` free-runs).
#[inline]
pub fn sanitize_ar2(c1: i32, c2: i32, shift: u32) -> Ar2Coefs {
    debug_assert!((1..=12).contains(&shift));
    let d = 1i32 << shift;
    if c1 == d && c2 == 0 {
        return Ar2Coefs { c1: d, c2: 0 };
    }
    let c2 = c2.clamp(-(d - 1), d - 1);
    let max_c1 = (d - c2 - 1).max(0);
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

/// Saturating addition within signed `width`-bit range (used for latent level during nodata runs).
#[inline]
fn sat_add(a: i64, b: i64, width: u32) -> i64 {
    sat_signed(a as i128 + b as i128, width)
}

/// Fixed-point AR(2) prediction (rounding half-up) for valid samples.
#[inline]
pub fn predict_ar2(d1: i64, d2: i64, coefs: Ar2Coefs, shift: u32, width: u32) -> i64 {
    let half = 1i128 << (shift - 1);
    let num = (coefs.c1 as i128) * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128) + half;
    sat_signed(num >> shift, width)
}

/// Fixed-point steady-state Kalman / ARMA(2,2) prediction (rounding half-up) for valid samples.
#[inline]
pub fn predict_arma22(
    x1: i64,
    x2: i64,
    r1: i64,
    r2: i64,
    ar: Ar2Coefs,
    ma: Ma2Coefs,
    shift: u32,
    width: u32,
) -> i64 {
    let half = 1i128 << (shift - 1);
    let num = (ar.c1 as i128) * (x1 as i128)
        + (ar.c2 as i128) * (x2 as i128)
        + (ma.t1 as i128) * (r1 as i128)
        + (ma.t2 as i128) * (r2 as i128)
        + half;
    sat_signed(num >> shift, width)
}

/// Fixed-point AR(2) prediction rounding toward zero (prevents limit cycles during long nodata gaps).
#[inline]
pub fn predict_ar2_trunc(d1: i64, d2: i64, coefs: Ar2Coefs, shift: u32, width: u32) -> i64 {
    if d1 == 0 && d2 == 0 {
        return 0;
    }
    let d = 1i32 << shift;
    // Damp unit-root (c1 = D, c2 = 0) to (D - 1, 0) during nodata free-runs so latent state decays.
    let c1 = if coefs.c1 == d && coefs.c2 == 0 {
        d - 1
    } else {
        coefs.c1
    };
    let num = (c1 as i128) * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128);
    let div = 1i128 << shift;
    sat_signed(num / div, width)
}

/// Fixed-point 1-tap cross-slice prediction.
#[inline]
pub fn predict_gain(prev: i64, d0: i32, shift: u32, width: u32) -> i64 {
    let half = 1i128 << (shift - 1);
    let num = (d0 as i128) * (prev as i128) + half;
    sat_signed(num >> shift, width)
}

/// Shared deterministic state for Anchor + Delta + ARMA(2,2) (steady-state Kalman) along one fiber.
#[derive(Debug, Clone, Copy)]
pub struct DeltaAr2State {
    level: i64,
    pre_gap_level: i64,
    d1: i64,
    d2: i64,
    r1: i64,
    r2: i64,
    gap: u32,
    coefs: Ar2Coefs,
    ma: Ma2Coefs,
    shift: u32,
    width: u32,
    shadow: ShadowMode,
}

impl DeltaAr2State {
    #[inline]
    pub fn new(anchor: i64, coefs: Ar2Coefs, shift: u32, width: u32, shadow: ShadowMode) -> Self {
        Self::with_ma(anchor, coefs, Ma2Coefs::default(), shift, width, shadow)
    }

    #[inline]
    pub fn with_ma(
        anchor: i64,
        coefs: Ar2Coefs,
        ma: Ma2Coefs,
        shift: u32,
        width: u32,
        shadow: ShadowMode,
    ) -> Self {
        Self {
            level: anchor,
            pre_gap_level: anchor,
            d1: 0,
            d2: 0,
            r1: 0,
            r2: 0,
            gap: 0,
            coefs,
            ma,
            shift,
            width,
            shadow,
        }
    }

    #[inline]
    fn predict_next_delta(&self) -> i64 {
        if self.ma.is_zero() {
            predict_ar2(self.d1, self.d2, self.coefs, self.shift, self.width)
        } else {
            predict_arma22(
                self.d1,
                self.d2,
                self.r1,
                self.r2,
                self.coefs,
                self.ma,
                self.shift,
                self.width,
            )
        }
    }

    /// Encode one valid sample after the anchor, returning the wrapping residual.
    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> i64 {
        let pred_delta = self.predict_next_delta();
        let pred_level = wrap_add(self.level, pred_delta, self.width);
        let residual = wrap_sub(sample, pred_level, self.width);
        self.update_after_valid(sample, pred_delta, residual);
        residual
    }

    /// Decode one valid sample after the anchor from its wrapping residual.
    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> i64 {
        let pred_delta = self.predict_next_delta();
        let pred_level = wrap_add(self.level, pred_delta, self.width);
        let sample = wrap_add(pred_level, residual, self.width);
        self.update_after_valid(sample, pred_delta, residual);
        sample
    }

    #[inline]
    fn update_after_valid(&mut self, sample: i64, pred_delta: i64, residual: i64) {
        let (new_d1, new_r1) = if self.gap == 0 {
            (wrap_add(pred_delta, residual, self.width), residual)
        } else if !self.shadow.delta_free_runs()
            || (matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2)
        {
            (0, 0)
        } else {
            // Distribute accumulated innovation over (gap + 1) steps to avoid velocity shock.
            let step_corr = (residual as i128) / ((self.gap as i128) + 1);
            (sat_signed((pred_delta as i128) + step_corr, self.width), 0)
        };
        self.d2 = self.d1;
        self.d1 = new_d1;
        self.r2 = self.r1;
        self.r1 = new_r1;
        self.level = sample;
        self.pre_gap_level = sample;
        self.gap = 0;
    }

    /// Advance latent predictor state across a `nodata` sample.
    #[inline]
    pub fn on_nodata(&mut self) {
        if self.gap == 0 {
            self.pre_gap_level = self.level;
        }
        self.gap = self.gap.saturating_add(1);
        self.r2 = self.r1;
        self.r1 = 0;
        if !self.shadow.delta_free_runs() {
            self.d1 = 0;
            self.d2 = 0;
            self.r2 = 0;
        } else if matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2 {
            self.level = self.pre_gap_level;
            self.d1 = 0;
            self.d2 = 0;
            self.r2 = 0;
        } else {
            if self.d1 == 0 && self.d2 == 0 {
                return;
            }
            let pred_delta =
                predict_ar2_trunc(self.d1, self.d2, self.coefs, self.shift, self.width);
            self.level = sat_add(self.level, pred_delta, self.width);
            self.d2 = self.d1;
            self.d1 = pred_delta;
        }
    }
}

/// Shared deterministic state for pure ARMA(2,2) / AR(2) (no delta) along one fiber.
#[derive(Debug, Clone, Copy)]
pub struct Ar2State {
    x1: i64,
    x2: i64,
    r1: i64,
    r2: i64,
    gap: u32,
    coefs: Ar2Coefs,
    ma: Ma2Coefs,
    shift: u32,
    width: u32,
    shadow: ShadowMode,
}

impl Ar2State {
    #[inline]
    pub fn new(coefs: Ar2Coefs, shift: u32, width: u32, shadow: ShadowMode) -> Self {
        Self::with_ma(coefs, Ma2Coefs::default(), shift, width, shadow)
    }

    #[inline]
    pub fn with_ma(
        coefs: Ar2Coefs,
        ma: Ma2Coefs,
        shift: u32,
        width: u32,
        shadow: ShadowMode,
    ) -> Self {
        Self {
            x1: 0,
            x2: 0,
            r1: 0,
            r2: 0,
            gap: 0,
            coefs,
            ma,
            shift,
            width,
            shadow,
        }
    }

    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> i64 {
        let pred = if self.ma.is_zero() {
            predict_ar2(self.x1, self.x2, self.coefs, self.shift, self.width)
        } else {
            predict_arma22(
                self.x1,
                self.x2,
                self.r1,
                self.r2,
                self.coefs,
                self.ma,
                self.shift,
                self.width,
            )
        };
        let residual = wrap_sub(sample, pred, self.width);
        self.update_after_valid(sample, residual);
        residual
    }

    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> i64 {
        let pred = if self.ma.is_zero() {
            predict_ar2(self.x1, self.x2, self.coefs, self.shift, self.width)
        } else {
            predict_arma22(
                self.x1,
                self.x2,
                self.r1,
                self.r2,
                self.coefs,
                self.ma,
                self.shift,
                self.width,
            )
        };
        let sample = wrap_add(pred, residual, self.width);
        self.update_after_valid(sample, residual);
        sample
    }

    #[inline]
    fn update_after_valid(&mut self, sample: i64, residual: i64) {
        let adj_x1 = if self.gap == 0 {
            self.x1
        } else if self.shadow.residual_uses_kalman() {
            let d = 1i128 << self.shift;
            let c1 = self.coefs.c1 as i128;
            let c2 = self.coefs.c2 as i128;
            if self.gap == 1 {
                // 1-step gap Kalman back-smoothing: x1 <- x1 + (c1 * D / (D^2 + c1^2)) * v_t
                let denom = d * d + c1 * c1;
                let corr = ((residual as i128) * c1 * d) / denom;
                sat_signed((self.x1 as i128) + corr, self.width)
            } else {
                // Stationary lag-1 correlation rho1 = c1 / (D - c2) (D - c2 >= 1 by stability clamp).
                let denom = (d - c2).max(1);
                sat_signed(((sample as i128) * c1) / denom, self.width)
            }
        } else if self.shadow.residual_free_runs() {
            self.x1
        } else if matches!(self.shadow, ShadowMode::ResidualOnlyHoldReentry)
            && self.coefs.c1 > 0
            && self.coefs.c2 < 0
        {
            sample
        } else {
            0
        };
        self.x2 = adj_x1;
        self.x1 = sample;
        self.r2 = if self.gap == 0 { self.r1 } else { 0 };
        self.r1 = residual;
        self.gap = 0;
    }

    #[inline]
    pub fn on_nodata(&mut self) {
        self.gap = self.gap.saturating_add(1);
        self.r2 = self.r1;
        self.r1 = 0;
        if !self.shadow.residual_free_runs() {
            self.x1 = 0;
            self.x2 = 0;
            self.r2 = 0;
        } else if matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2 {
            self.x1 = 0;
            self.x2 = 0;
            self.r2 = 0;
        } else {
            if self.x1 == 0 && self.x2 == 0 {
                return;
            }
            let pred = predict_ar2_trunc(self.x1, self.x2, self.coefs, self.shift, self.width);
            self.x2 = self.x1;
            self.x1 = pred;
        }
    }
}
