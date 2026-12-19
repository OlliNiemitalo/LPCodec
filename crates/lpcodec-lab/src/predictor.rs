use crate::subexp::{wrap_add, wrap_sub};

/// How 1-lag predictor steps (fiber start and/or post-`nodata` re-entry) map 2-tap `(c1, c2)`
/// when only a single contiguous causal lag (`x1` or `d1`) is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StartupMode {
    /// `LPCodec1` behavior: plug `x2 = 0` / `d2 = 0` directly into 2-tap `predict_ar2` (gain `c1 / D`).
    #[default]
    RawC1,
    /// Exact division `round(D * c1 / (D - c2))` at fiber start only (`!seen_gap`).
    StepDownStart,
    /// Exact division `round(D * c1 / (D - c2))` at every 1-lag step (fiber start + post-gap).
    StepDownAll1Lag,
    /// Allow an explicit per-pass 1-lag coefficient `a1` (defaulting to `stepdown_ar2_to_ar1` when flag `0`).
    Explicit1Lag,
    /// Division-free 31-byte `[u8; 31]` 1D `c2`-reciprocal LUT (`(c1 * R31[c2+15] + 16) >> 5`, Q4).
    StepDownLut31B,
    /// Division-free 16-byte `[u8; 16]` 4-bit-`c2` reciprocal LUT (`(c1 * R16[(c2+15)>>1] + 16) >> 5`, Q4).
    StepDownLut16B,
    /// Division-free, table-free 8-byte `u64` register-packed 3-bit-`c2` reciprocal (`0x994d_3323_1c17_1411`).
    StepDownReg8B,
    /// Division-free AND multiply-free 128-byte sign-folded Q3 2D 4-bit nibble table (`|c1|>>1, (c2+15)>>1`).
    StepDown2dQ3_128B,
    /// Zero-table, zero-multiply, zero-divide DC-gain clamp `clamp(c1 + c2, -(D - 1), D - 1)`.
    StepDownDcClamp,
}

impl StartupMode {
    pub const fn to_id(self) -> u64 {
        match self {
            Self::RawC1 => 0,
            Self::StepDownStart => 1,
            Self::StepDownAll1Lag => 2,
            Self::Explicit1Lag => 3,
            Self::StepDownLut31B => 4,
            Self::StepDownLut16B => 5,
            Self::StepDownReg8B => 6,
            Self::StepDown2dQ3_128B => 7,
            Self::StepDownDcClamp => 8,
        }
    }

    pub const fn from_id(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::RawC1),
            1 => Some(Self::StepDownStart),
            2 => Some(Self::StepDownAll1Lag),
            3 => Some(Self::Explicit1Lag),
            4 => Some(Self::StepDownLut31B),
            5 => Some(Self::StepDownLut16B),
            6 => Some(Self::StepDownReg8B),
            7 => Some(Self::StepDown2dQ3_128B),
            8 => Some(Self::StepDownDcClamp),
            _ => None,
        }
    }

    #[inline]
    pub const fn applies_after_gap(self) -> bool {
        !matches!(self, Self::RawC1 | Self::StepDownStart)
    }
}

/// 31-byte `u8` 1D reciprocal LUT for `round(512 / (16 - c2))` (`c2 in -15..=15`; at `c2 = 15`, `c1 == 0`).
pub const STEPDOWN_RECIP_31B: [u8; 31] = [
    17, 17, 18, 18, 19, 20, 20, 21, 22, 23, 24, 26, 27, 28, 30, 32, 34, 37, 39, 43, 47, 51, 57, 64,
    73, 85, 102, 128, 171, 255, 0,
];

/// 16-byte `u8` coarse 4-bit-`c2` reciprocal LUT (`idx = (c2 + 15) >> 1`).
pub const STEPDOWN_RECIP_16B: [u8; 16] = [
    17, 18, 19, 21, 23, 25, 28, 31, 35, 41, 49, 58, 77, 113, 177, 0,
];

/// 8-byte single-register `u64` 3-bit-`c2` reciprocal constant (`idx = ((c2 + 16) >> 2).min(7)`).
pub const STEPDOWN_RECIP_REG8B: u64 = 0x994d_3323_1c17_1411;

/// 128-byte sign-folded 2D Q3 unsigned 4-bit nibble LUT (`row = (c2 + 15) >> 1`, `col = |c1| >> 1`),
/// requiring zero integer divisions AND zero integer multiplications!
pub const STEPDOWN_2D_Q3_128B: [u8; 128] = [
    0x11, 0x32, 0x64, 0x87, 0xa9, 0xcb, 0xed, 0xff, 0x11, 0x43, 0x65, 0x87, 0xa9, 0xdc, 0xfe, 0x0f,
    0x21, 0x43, 0x65, 0x98, 0xba, 0xec, 0xff, 0x00, 0x21, 0x43, 0x76, 0x98, 0xcb, 0xfd, 0x0f, 0x00,
    0x21, 0x53, 0x76, 0xa9, 0xdc, 0xff, 0x00, 0x00, 0x21, 0x54, 0x87, 0xba, 0xfd, 0x0f, 0x00, 0x00,
    0x21, 0x64, 0x97, 0xdb, 0xfe, 0x00, 0x00, 0x00, 0x21, 0x64, 0xa8, 0xec, 0x0f, 0x00, 0x00, 0x00,
    0x31, 0x75, 0xc9, 0xfe, 0x00, 0x00, 0x00, 0x00, 0x31, 0x86, 0xeb, 0x0f, 0x00, 0x00, 0x00, 0x00,
    0x42, 0xa7, 0xfd, 0x00, 0x00, 0x00, 0x00, 0x00, 0x52, 0xd9, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x62, 0xec, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa4, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Compute the 1-lag coefficient `a1` from `(c1, c2)` according to `mode` (`shift == 4` uses
/// exact division-free LUTs/constants for the LUT modes, falling back cleanly for non-Q4 shifts).
#[inline]
pub fn stepdown_ar2_for_mode(coefs: Ar2Coefs, shift: u32, mode: StartupMode) -> i32 {
    let d = 1i32 << shift;
    if coefs.c1 == d && coefs.c2 == 0 {
        return d;
    }
    if coefs.c1 == 0 {
        return 0;
    }
    if mode == StartupMode::StepDownDcClamp {
        return (coefs.c1 + coefs.c2).clamp(-(d - 1), d - 1);
    }
    if shift == 4 {
        let c1 = coefs.c1.clamp(-30, 30);
        let c2 = coefs.c2.clamp(-15, 15);
        match mode {
            StartupMode::StepDownLut31B => {
                let r = STEPDOWN_RECIP_31B[(c2 + 15) as usize] as i32;
                let q = if c1 >= 0 {
                    (c1 * r + 16) >> 5
                } else {
                    -(((-c1) * r + 16) >> 5)
                };
                return q.clamp(-15, 15);
            }
            StartupMode::StepDownLut16B => {
                let r = STEPDOWN_RECIP_16B[((c2 + 15) >> 1) as usize] as i32;
                let q = if c1 >= 0 {
                    (c1 * r + 16) >> 5
                } else {
                    -(((-c1) * r + 16) >> 5)
                };
                return q.clamp(-15, 15);
            }
            StartupMode::StepDownReg8B => {
                let idx = (((c2 + 16) >> 2).clamp(0, 7)) as u32;
                let r = ((STEPDOWN_RECIP_REG8B >> (idx * 8)) & 0xFF) as i32;
                let q = if c1 >= 0 {
                    (c1 * r + 16) >> 5
                } else {
                    -(((-c1) * r + 16) >> 5)
                };
                return q.clamp(-15, 15);
            }
            StartupMode::StepDown2dQ3_128B => {
                let row = ((c2 + 15) >> 1) as usize;
                let col = (c1.unsigned_abs() as usize >> 1).min(15);
                let byte = STEPDOWN_2D_Q3_128B[(row << 3) | (col >> 1)];
                let mag = ((byte >> ((col & 1) << 2)) & 0xF) as i32;
                return if c1 >= 0 { mag } else { -mag };
            }
            _ => {}
        }
    }
    stepdown_ar2_to_ar1(coefs, shift)
}

/// Exact spectral (Itakura-Saito & L2 log-magnitude) and Levinson-Durbin step-down from
/// 2-tap `coefs = (c1, c2)` (scaled by `D = 2^shift`) to 1-tap `a1` (scaled by `D`):
/// `a1 = round(D * c1 / (D - c2))` (preserving exact unit root `D` when `(c1, c2) == (D, 0)`).
#[inline]
pub fn stepdown_ar2_to_ar1(coefs: Ar2Coefs, shift: u32) -> i32 {
    let d = 1i32 << shift;
    if coefs.c1 == d && coefs.c2 == 0 {
        return d;
    }
    if coefs.c2 == 0 {
        return coefs.c1.clamp(-(d - 1), d - 1);
    }
    let den = (d - coefs.c2).max(1) as i64;
    let num = (d as i64) * (coefs.c1 as i64);
    let q = if num >= 0 {
        (num + (den >> 1)) / den
    } else {
        (num - (den >> 1)) / den
    };
    q.clamp(-((d - 1) as i64), (d - 1) as i64) as i32
}

/// Clamp an explicit 1-lag coefficient `a1` into `[-(D - 1), D]` (`D` allowed for exact 2nd difference).
#[inline]
pub fn sanitize_ar1_1lag(a1: i32, shift: u32) -> i32 {
    let d = 1i32 << shift;
    a1.clamp(-(d - 1), d)
}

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
#[inline(always)]
pub fn predict_ar2(d1: i64, d2: i64, coefs: Ar2Coefs, shift: u32, width: u32) -> i64 {
    if width + shift <= 28 {
        let half = 1i32 << (shift - 1);
        let num = coefs.c1 * (d1 as i32) + coefs.c2 * (d2 as i32) + half;
        let half_w = 1i32 << (width - 1);
        (num >> shift).clamp(-half_w, half_w - 1) as i64
    } else if width + shift <= 58 {
        let half = 1i64 << (shift - 1);
        let num = (coefs.c1 as i64) * d1 + (coefs.c2 as i64) * d2 + half;
        let half_w = 1i64 << (width - 1);
        (num >> shift).clamp(-half_w, half_w - 1)
    } else {
        let half = 1i128 << (shift - 1);
        let num = (coefs.c1 as i128) * (d1 as i128) + (coefs.c2 as i128) * (d2 as i128) + half;
        sat_signed(num >> shift, width)
    }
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
#[inline(always)]
pub fn predict_gain(prev: i64, d0: i32, shift: u32, width: u32) -> i64 {
    if width + shift <= 27 {
        let half = 1i32 << (shift - 1);
        let num = d0 * (prev as i32) + half;
        let half_w = 1i32 << (width - 1);
        (num >> shift).clamp(-half_w, half_w - 1) as i64
    } else if width + shift <= 57 {
        let half = 1i64 << (shift - 1);
        let num = (d0 as i64) * prev + half;
        let half_w = 1i64 << (width - 1);
        (num >> shift).clamp(-half_w, half_w - 1)
    } else {
        let half = 1i128 << (shift - 1);
        let num = (d0 as i128) * (prev as i128) + half;
        sat_signed(num >> shift, width)
    }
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
    delta_lags: u8,
    seen_gap: bool,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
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
        Self::with_startup(
            anchor,
            coefs,
            stepdown_ar2_to_ar1(coefs, shift),
            StartupMode::RawC1,
            ma,
            shift,
            width,
            shadow,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn with_startup(
        anchor: i64,
        coefs: Ar2Coefs,
        a1: i32,
        startup: StartupMode,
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
            delta_lags: 0,
            seen_gap: false,
            coefs,
            a1: sanitize_ar1_1lag(a1, shift),
            startup,
            ma,
            shift,
            width,
            shadow,
        }
    }

    #[inline]
    fn use_1lag_stepdown(&self) -> bool {
        self.delta_lags == 1
            && match self.startup {
                StartupMode::RawC1 => false,
                StartupMode::StepDownStart => !self.seen_gap,
                _ => true,
            }
    }

    #[inline]
    fn predict_next_delta(&self) -> i64 {
        if self.ma.is_zero() {
            if self.delta_lags == 0 {
                0
            } else if self.use_1lag_stepdown() {
                predict_gain(self.d1, self.a1, self.shift, self.width)
            } else {
                predict_ar2(self.d1, self.d2, self.coefs, self.shift, self.width)
            }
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
        let (new_d1, new_r1, next_lags) = if self.gap == 0 {
            (
                wrap_add(pred_delta, residual, self.width),
                residual,
                (self.delta_lags + 1).min(2),
            )
        } else if !self.shadow.delta_free_runs()
            || (matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2)
        {
            (0, 0, 0)
        } else {
            // Distribute accumulated innovation over (gap + 1) steps to avoid velocity shock.
            let step_corr = (residual as i128) / ((self.gap as i128) + 1);
            let next_l = if self.delta_lags == 0 { 1 } else { 2 };
            (sat_signed((pred_delta as i128) + step_corr, self.width), 0, next_l)
        };
        self.d2 = self.d1;
        self.d1 = new_d1;
        self.r2 = self.r1;
        self.r1 = new_r1;
        self.delta_lags = next_lags;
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
        self.seen_gap = true;
        self.r2 = self.r1;
        self.r1 = 0;
        if !self.shadow.delta_free_runs() {
            self.d1 = 0;
            self.d2 = 0;
            self.r2 = 0;
            self.delta_lags = 0;
        } else if matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2 {
            self.level = self.pre_gap_level;
            self.d1 = 0;
            self.d2 = 0;
            self.r2 = 0;
            self.delta_lags = 0;
        } else {
            if self.delta_lags > 0 {
                self.delta_lags = 2;
            }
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
    lags: u8,
    seen_gap: bool,
    coefs: Ar2Coefs,
    a1: i32,
    startup: StartupMode,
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
        Self::with_startup(
            coefs,
            stepdown_ar2_to_ar1(coefs, shift),
            StartupMode::RawC1,
            ma,
            shift,
            width,
            shadow,
        )
    }

    #[inline]
    pub fn with_startup(
        coefs: Ar2Coefs,
        a1: i32,
        startup: StartupMode,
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
            lags: 0,
            seen_gap: false,
            coefs,
            a1: sanitize_ar1_1lag(a1, shift),
            startup,
            ma,
            shift,
            width,
            shadow,
        }
    }

    #[inline]
    fn use_1lag_stepdown(&self) -> bool {
        self.lags == 1
            && match self.startup {
                StartupMode::RawC1 => false,
                StartupMode::StepDownStart => !self.seen_gap,
                _ => true,
            }
    }

    #[inline]
    fn predict_next(&self) -> i64 {
        if self.ma.is_zero() {
            if self.lags == 0 {
                0
            } else if self.use_1lag_stepdown() {
                predict_gain(self.x1, self.a1, self.shift, self.width)
            } else {
                predict_ar2(self.x1, self.x2, self.coefs, self.shift, self.width)
            }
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
        }
    }

    #[inline]
    pub fn encode_valid(&mut self, sample: i64) -> i64 {
        let pred = self.predict_next();
        let residual = wrap_sub(sample, pred, self.width);
        self.update_after_valid(sample, residual);
        residual
    }

    #[inline]
    pub fn decode_valid(&mut self, residual: i64) -> i64 {
        let pred = self.predict_next();
        let sample = wrap_add(pred, residual, self.width);
        self.update_after_valid(sample, residual);
        sample
    }

    #[inline]
    fn update_after_valid(&mut self, sample: i64, residual: i64) {
        let snapped_to_zero = matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2;
        let adj_x1 = if self.gap == 0 {
            self.x1
        } else if self.shadow.residual_uses_kalman() && !snapped_to_zero {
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
        } else if self.shadow.residual_uses_kalman()
            && snapped_to_zero
            && !self.startup.applies_after_gap()
        {
            let d = 1i128 << self.shift;
            let c1 = self.coefs.c1 as i128;
            let c2 = self.coefs.c2 as i128;
            let denom = (d - c2).max(1);
            sat_signed(((sample as i128) * c1) / denom, self.width)
        } else if self.shadow.residual_free_runs() && !snapped_to_zero {
            self.x1
        } else if matches!(self.shadow, ShadowMode::ResidualOnlyHoldReentry)
            && self.coefs.c1 > 0
            && self.coefs.c2 < 0
        {
            sample
        } else {
            0
        };
        let next_lags = if self.gap == 0 {
            (self.lags + 1).min(2)
        } else if (!self.shadow.residual_free_runs() || snapped_to_zero)
            && !(self.shadow.residual_uses_kalman()
                && snapped_to_zero
                && !self.startup.applies_after_gap())
            && !matches!(self.shadow, ShadowMode::ResidualOnlyHoldReentry)
        {
            1
        } else if self.lags == 0 {
            1
        } else {
            2
        };
        self.x2 = adj_x1;
        self.x1 = sample;
        self.lags = next_lags;
        self.r2 = if self.gap == 0 { self.r1 } else { 0 };
        self.r1 = residual;
        self.gap = 0;
    }

    #[inline]
    pub fn on_nodata(&mut self) {
        self.gap = self.gap.saturating_add(1);
        self.seen_gap = true;
        self.r2 = self.r1;
        self.r1 = 0;
        if !self.shadow.residual_free_runs() {
            self.x1 = 0;
            self.x2 = 0;
            self.r2 = 0;
            self.lags = 0;
        } else if matches!(self.shadow, ShadowMode::ShortGapKalman) && self.gap > 2 {
            self.x1 = 0;
            self.x2 = 0;
            self.r2 = 0;
            self.lags = 0;
        } else {
            if self.lags > 0 {
                self.lags = 2;
            }
            if self.x1 == 0 && self.x2 == 0 {
                return;
            }
            let pred = predict_ar2_trunc(self.x1, self.x2, self.coefs, self.shift, self.width);
            self.x2 = self.x1;
            self.x1 = pred;
        }
    }
}
