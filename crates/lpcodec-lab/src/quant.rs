use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, f64_to_raw_float_rne, int_signed_to_raw, raw_elem_cmp, raw_float_is_finite,
    raw_float_to_f64,
};
use crate::error::LpcodecError;

/// Optional user-specified physical or domain range constraint `[min, max]` enforced on every
/// valid finite reconstructed element in bounded-error lossy (including dithered) modes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ValidRange {
    /// No additional clamp beyond the native `dtype` representable range.
    #[default]
    None,
    /// Non-negative domain `x_hat >= 0` (`+0.0` on IEEE-754 floats so `-0.0` is never emitted).
    NonNegative,
    /// Strictly positive domain `x_hat > 0` (`>= +min_subnormal` on floats, `>= 1` on integers).
    StrictlyPositive,
    /// One-sided or two-sided real-valued bounds `[min, max]` (`min = Some(0.0)` normalizes to `+0.0`).
    Bounds {
        min: Option<f64>,
        max: Option<f64>,
    },
    /// Exact target-`dtype` raw bit bounds `(min_raw, max_raw)`.
    Raw {
        min_raw: Option<u64>,
        max_raw: Option<u64>,
    },
}

impl ValidRange {
    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }

    /// Lower-bounded range `[min, +∞)`.
    #[inline]
    pub const fn at_least(min: f64) -> Self {
        Self::Bounds {
            min: Some(min),
            max: None,
        }
    }

    /// Upper-bounded range `(-∞, max]`.
    #[inline]
    pub const fn at_most(max: f64) -> Self {
        Self::Bounds {
            min: None,
            max: Some(max),
        }
    }

    /// Closed bounded interval `[min, max]`.
    #[inline]
    pub const fn between(min: f64, max: f64) -> Self {
        Self::Bounds {
            min: Some(min),
            max: Some(max),
        }
    }

    /// Exact integer bounds `[min, max]` on an integer `dtype` (lossless on full 64-bit `i64`/`u64` bounds).
    pub fn int_bounds(
        min: Option<i128>,
        max: Option<i128>,
        dtype: Dtype,
    ) -> Result<Self, LpcodecError> {
        let dt = dtype.canonicalize()?;
        if dt.is_float() {
            return Err(LpcodecError::InvalidConfig(
                "ValidRange::int_bounds requires an integer dtype",
            ));
        }
        let w = dt.bit_width();
        let (dom_lo, dom_hi): (i128, i128) = if dt.is_unsigned_int() {
            (0, dt.width_mask() as i128)
        } else {
            let half = 1i128 << (w - 1);
            (-half, half - 1)
        };
        if let (Some(lo), Some(hi)) = (min, max)
            && lo > hi
        {
            return Err(LpcodecError::InvalidConfig("valid_range min > max"));
        }
        let min_raw = match min {
            None => None,
            Some(lo) => {
                if lo > dom_hi {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range min exceeds integer dtype maximum",
                    ));
                }
                let c = lo.max(dom_lo);
                Some(if dt.is_unsigned_int() {
                    c as u64
                } else {
                    int_signed_to_raw(dt, c as i64)
                })
            }
        };
        let max_raw = match max {
            None => None,
            Some(hi) => {
                if hi < dom_lo {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range max is below integer dtype minimum",
                    ));
                }
                let c = hi.min(dom_hi);
                Some(if dt.is_unsigned_int() {
                    c as u64
                } else {
                    int_signed_to_raw(dt, c as i64)
                })
            }
        };
        if let (Some(lo_r), Some(hi_r)) = (min_raw, max_raw)
            && raw_elem_cmp(dt, lo_r, hi_r).is_gt()
        {
            return Err(LpcodecError::InvalidConfig("valid_range min > max"));
        }
        Ok(Self::Raw { min_raw, max_raw })
    }

    /// Resolve user `ValidRange` into canonical, validated `dtype` raw bit bounds (`FPU`-free on decode).
    pub fn resolve(self, dtype: Dtype) -> Result<ResolvedValidRange, LpcodecError> {
        let dt = dtype.canonicalize()?;
        match self {
            Self::None => Ok(ResolvedValidRange::default()),
            Self::NonNegative => {
                if dt.is_unsigned_int() {
                    Ok(ResolvedValidRange::default())
                } else {
                    Ok(ResolvedValidRange {
                        min_raw: Some(0),
                        max_raw: None,
                    })
                }
            }
            Self::StrictlyPositive => {
                if dt == Dtype::I1 {
                    return Err(LpcodecError::InvalidConfig(
                        "int1 (-1..=0) cannot represent strictly positive values",
                    ));
                }
                Ok(ResolvedValidRange {
                    min_raw: Some(1),
                    max_raw: None,
                })
            }
            Self::Raw { min_raw, max_raw } => {
                let lo_norm = match min_raw {
                    None => None,
                    Some(r) => {
                        let rc = r & dt.width_mask();
                        if dt.is_float() && !raw_float_is_finite(dt, rc) {
                            return Err(LpcodecError::InvalidConfig(
                                "non-finite raw valid_range min",
                            ));
                        }
                        Some(rc)
                    }
                };
                let hi_norm = match max_raw {
                    None => None,
                    Some(r) => {
                        let rc = r & dt.width_mask();
                        if dt.is_float() && !raw_float_is_finite(dt, rc) {
                            return Err(LpcodecError::InvalidConfig(
                                "non-finite raw valid_range max",
                            ));
                        }
                        Some(rc)
                    }
                };
                if let (Some(lo), Some(hi)) = (lo_norm, hi_norm)
                    && raw_elem_cmp(dt, lo, hi).is_gt()
                {
                    return Err(LpcodecError::InvalidConfig("raw valid_range min > max"));
                }
                Ok(ResolvedValidRange {
                    min_raw: lo_norm,
                    max_raw: hi_norm,
                })
            }
            Self::Bounds { min, max } => {
                if let Some(lo) = min
                    && !lo.is_finite()
                {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range min must be finite",
                    ));
                }
                if let Some(hi) = max
                    && !hi.is_finite()
                {
                    return Err(LpcodecError::InvalidConfig(
                        "valid_range max must be finite",
                    ));
                }
                if let (Some(lo), Some(hi)) = (min, max)
                    && lo > hi
                {
                    return Err(LpcodecError::InvalidConfig("valid_range min > max"));
                }
                if min.is_none() && max.is_none() {
                    return Ok(ResolvedValidRange::default());
                }

                if dt.is_float() {
                    let min_raw = match min {
                        None => None,
                        Some(lo) => Some(float_bound_ceil_raw(dt, lo)?),
                    };
                    let max_raw = match max {
                        None => None,
                        Some(hi) => Some(float_bound_floor_raw(dt, hi)?),
                    };
                    if let (Some(lo_r), Some(hi_r)) = (min_raw, max_raw)
                        && raw_elem_cmp(dt, lo_r, hi_r).is_gt()
                    {
                        return Err(LpcodecError::InvalidConfig(
                            "no representable float value lies inside valid_range",
                        ));
                    }
                    Ok(ResolvedValidRange { min_raw, max_raw })
                } else {
                    let w = dt.bit_width();
                    let (dom_lo, dom_hi): (i128, i128) = if dt.is_unsigned_int() {
                        (0, dt.width_mask() as i128)
                    } else {
                        let half = 1i128 << (w - 1);
                        (-half, half - 1)
                    };
                    let min_i = match min {
                        None => None,
                        Some(lo) => {
                            let c = lo.ceil();
                            if c > dom_hi as f64 {
                                return Err(LpcodecError::InvalidConfig(
                                    "valid_range min exceeds integer dtype maximum",
                                ));
                            }
                            Some(if c <= dom_lo as f64 {
                                dom_lo
                            } else {
                                (c as i128).clamp(dom_lo, dom_hi)
                            })
                        }
                    };
                    let max_i = match max {
                        None => None,
                        Some(hi) => {
                            let f = hi.floor();
                            if f < dom_lo as f64 {
                                return Err(LpcodecError::InvalidConfig(
                                    "valid_range max is below integer dtype minimum",
                                ));
                            }
                            Some(if f >= dom_hi as f64 {
                                dom_hi
                            } else {
                                (f as i128).clamp(dom_lo, dom_hi)
                            })
                        }
                    };
                    if let (Some(lo_i), Some(hi_i)) = (min_i, max_i)
                        && lo_i > hi_i
                    {
                        return Err(LpcodecError::InvalidConfig(
                            "no integer lies inside valid_range",
                        ));
                    }
                    let to_raw = |v: i128| -> u64 {
                        if dt.is_unsigned_int() {
                            v as u64
                        } else {
                            int_signed_to_raw(dt, v as i64)
                        }
                    };
                    Ok(ResolvedValidRange {
                        min_raw: min_i.map(to_raw),
                        max_raw: max_i.map(to_raw),
                    })
                }
            }
        }
    }
}

#[inline]
fn max_finite_pos_float_raw(dtype: Dtype) -> u64 {
    let eb = dtype.exp_bits();
    let mb = dtype.mantissa_bits();
    (((1u64 << eb) - 2) << mb) | ((1u64 << mb) - 1)
}

#[inline]
fn next_up_finite_float_raw(dtype: Dtype, raw: u64) -> Option<u64> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_pos = max_finite_pos_float_raw(dtype);
    let rc = raw & dtype.width_mask();
    if rc == max_pos {
        return None;
    }
    if rc == sign_bit || rc == 0 {
        return Some(1);
    }
    if (rc & sign_bit) == 0 {
        Some(rc + 1)
    } else if rc == (sign_bit | 1) {
        Some(0)
    } else {
        Some(rc - 1)
    }
}

#[inline]
fn next_down_finite_float_raw(dtype: Dtype, raw: u64) -> Option<u64> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_neg = sign_bit | max_finite_pos_float_raw(dtype);
    let rc = raw & dtype.width_mask();
    if rc == max_neg {
        return None;
    }
    if rc == 0 || rc == sign_bit {
        return Some(sign_bit | 1);
    }
    if (rc & sign_bit) == 0 {
        if rc == 1 {
            Some(0)
        } else {
            Some(rc - 1)
        }
    } else {
        Some(rc + 1)
    }
}

fn float_bound_ceil_raw(dtype: Dtype, lo: f64) -> Result<u64, LpcodecError> {
    if lo == 0.0 {
        return Ok(0);
    }
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    let max_pos = max_finite_pos_float_raw(dtype);
    let max_val = raw_float_to_f64(dtype, max_pos);
    if lo > max_val {
        return Err(LpcodecError::InvalidConfig(
            "valid_range min exceeds float dtype MAX_FINITE",
        ));
    }
    if lo <= -max_val {
        return Ok(sign_bit | max_pos);
    }
    let mut r = f64_to_raw_float_rne(dtype, lo) & dtype.width_mask();
    if !raw_float_is_finite(dtype, r) {
        r = if lo > 0.0 {
            max_pos
        } else {
            sign_bit | max_pos
        };
    }
    if (r & (sign_bit - 1)) == 0 {
        r = 0;
    }
    if raw_float_to_f64(dtype, r) < lo {
        r = next_up_finite_float_raw(dtype, r).ok_or(LpcodecError::InvalidConfig(
            "valid_range min exceeds float dtype MAX_FINITE",
        ))?;
    }
    Ok(r)
}

fn float_bound_floor_raw(dtype: Dtype, hi: f64) -> Result<u64, LpcodecError> {
    let w = dtype.bit_width();
    let sign_bit = 1u64 << (w - 1);
    if hi == 0.0 {
        return Ok(if hi.is_sign_negative() { sign_bit } else { 0 });
    }
    let max_pos = max_finite_pos_float_raw(dtype);
    let max_val = raw_float_to_f64(dtype, max_pos);
    if hi < -max_val {
        return Err(LpcodecError::InvalidConfig(
            "valid_range max is below float dtype -MAX_FINITE",
        ));
    }
    if hi >= max_val {
        return Ok(max_pos);
    }
    let mut r = f64_to_raw_float_rne(dtype, hi) & dtype.width_mask();
    if !raw_float_is_finite(dtype, r) {
        r = if hi > 0.0 {
            max_pos
        } else {
            sign_bit | max_pos
        };
    }
    if (r & (sign_bit - 1)) == 0 && !hi.is_sign_negative() {
        r = 0;
    }
    if raw_float_to_f64(dtype, r) > hi {
        r = next_down_finite_float_raw(dtype, r).ok_or(LpcodecError::InvalidConfig(
            "valid_range max is below float dtype -MAX_FINITE",
        ))?;
    }
    Ok(r)
}

/// Canonical validated raw bit bounds `(min_raw, max_raw)` stored in `LPCodecD` lossy chunk headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResolvedValidRange {
    pub min_raw: Option<u64>,
    pub max_raw: Option<u64>,
}

impl ResolvedValidRange {
    #[inline]
    pub const fn is_none(self) -> bool {
        self.min_raw.is_none() && self.max_raw.is_none()
    }

    #[inline]
    pub const fn to_valid_range(self) -> ValidRange {
        if self.is_none() {
            ValidRange::None
        } else {
            ValidRange::Raw {
                min_raw: self.min_raw,
                max_raw: self.max_raw,
            }
        }
    }

    pub fn write(self, writer: &mut BitWriter, dtype: Dtype) {
        if self.is_none() {
            writer.write_bit(false);
            return;
        }
        writer.write_bit(true);
        let mask = (self.min_raw.is_some() as u64) | ((self.max_raw.is_some() as u64) << 1);
        writer.write_bits(mask, 2);
        let w = dtype.bit_width();
        if let Some(lo) = self.min_raw {
            writer.write_bits(lo & dtype.width_mask(), w);
        }
        if let Some(hi) = self.max_raw {
            writer.write_bits(hi & dtype.width_mask(), w);
        }
    }

    pub fn read(reader: &mut BitReader<'_>, dtype: Dtype) -> Result<Self, LpcodecError> {
        if !reader.read_bit()? {
            return Ok(Self::default());
        }
        let mask = reader.read_bits(2)?;
        if mask == 0 {
            return Err(LpcodecError::InvalidHeader("zero valid_range bounds mask"));
        }
        let w = dtype.bit_width();
        let min_raw = if (mask & 1) != 0 {
            let lo = reader.read_bits(w)? & dtype.width_mask();
            if dtype.is_float() && !raw_float_is_finite(dtype, lo) {
                return Err(LpcodecError::InvalidHeader("non-finite valid_range min"));
            }
            Some(lo)
        } else {
            None
        };
        let max_raw = if (mask & 2) != 0 {
            let hi = reader.read_bits(w)? & dtype.width_mask();
            if dtype.is_float() && !raw_float_is_finite(dtype, hi) {
                return Err(LpcodecError::InvalidHeader("non-finite valid_range max"));
            }
            Some(hi)
        } else {
            None
        };
        if let (Some(lo), Some(hi)) = (min_raw, max_raw)
            && raw_elem_cmp(dtype, lo, hi).is_gt()
        {
            return Err(LpcodecError::InvalidHeader("valid_range min > max"));
        }
        Ok(Self { min_raw, max_raw })
    }
}

/// Pure-integer `FPU`-free clamp of a valid finite `dtype` element `raw` into `range`.
/// Non-finite IEEE 754 values (`±Inf`, `NaN`) pass through unchanged.
#[inline]
pub fn clamp_raw_to_valid_range(dtype: Dtype, raw: u64, range: ResolvedValidRange) -> u64 {
    let mut cur = raw & dtype.width_mask();
    if range.is_none() || (dtype.is_float() && !raw_float_is_finite(dtype, cur)) {
        return cur;
    }
    if let Some(lo) = range.min_raw
        && raw_elem_cmp(dtype, cur, lo).is_lt()
    {
        cur = lo;
    }
    if let Some(hi) = range.max_raw
        && raw_elem_cmp(dtype, cur, hi).is_gt()
    {
        cur = hi;
    }
    cur
}

/// Check whether a valid finite input element `raw` lies inside `range` (treating IEEE-754 `-0.0`
/// as mathematically equal to `+0.0` when `0.0` lies in `range`).
#[inline]
pub fn input_elem_in_valid_range(dtype: Dtype, raw: u64, range: ResolvedValidRange) -> bool {
    if range.is_none() {
        return true;
    }
    let mut rc = raw & dtype.width_mask();
    if dtype.is_float() {
        if !raw_float_is_finite(dtype, rc) {
            return true;
        }
        // Treat `-0.0` input as equal to `0.0` when checking mathematical input validity against `lo == +0.0`.
        if canonicalize_float_zero_raw(dtype, rc) == 0 && range.min_raw == Some(0) {
            rc = 0;
        }
    }
    if let Some(lo) = range.min_raw
        && raw_elem_cmp(dtype, rc, lo).is_lt()
    {
        return false;
    }
    if let Some(hi) = range.max_raw
        && raw_elem_cmp(dtype, rc, hi).is_gt()
    {
        return false;
    }
    true
}

/// Policy when a valid finite data element has a non-finite (`NaN`/`±Inf`) or non-positive
/// (`<= 0.0`) entry in `max_error_map` or `noise_sigma_map`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InvalidMapEntryPolicy {
    /// Return `Err(LpcodecError::InvalidConfig(...))` so accidental unit/sign bugs fail fast.
    #[default]
    Error,
    /// Preserve valid finite pixels whose map entry is `NaN`, `±Inf`, or `<= 0.0` losslessly
    /// via `LPCodecD`'s decoupled finite-outlier passthrough (`pt_words`) without forcing the
    /// surrounding sub-chunk lossless.
    Lossless,
}

/// Pointwise accuracy specification for lossless and bounded-error lossy compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    /// Bit-for-bit lossless reconstruction (including `-0.0` and non-canonical `NaN` payloads).
    Lossless,
    /// Lossless on all non-zero values, canonicalizing `-0.0` to `+0.0` on float arrays.
    LosslessUnsignedZero,
    /// Pointwise absolute error bound `|x_hat - x| <= max_error` on every valid finite sample.
    Absolute { max_error: f64 },
    /// Pointwise relative error bound (`keepbits` IEEE 754 significand bits retained;
    /// `|x_hat - x| <= 2^{-(keepbits + 1)} * |x|` on normal floats), preserving `±0.0` signs.
    Relative { keepbits: u32 },
    /// Same as `Relative`, canonicalizing `-0.0` to `+0.0`.
    RelativeUnsignedZero { keepbits: u32 },
    /// Seam-free read-plus-shot-noise companded bound:
    /// `|x_hat - x| <= max(max_abs_error, 2^{-(keepbits + 1)} * |x|)` on every valid finite sample.
    AbsAndRel { max_abs_error: f64, keepbits: u32 },
}

impl Default for Tolerance {
    #[inline]
    fn default() -> Self {
        Self::Lossless
    }
}

impl Tolerance {
    #[inline]
    pub const fn is_lossless(self) -> bool {
        matches!(self, Self::Lossless | Self::LosslessUnsignedZero)
    }

    /// Calibrate an additive absolute error bound from standard error `sigma` and quantization
    /// step ratio `step_over_sigma = Δ / σ` (`max_error = 0.5 * step_over_sigma * sigma`).
    ///
    /// - `step_over_sigma = 0.5` -> `±0.25σ` error tolerance (`+1.04%` RMS noise inflation)
    /// - `step_over_sigma = 1.0` -> `±0.50σ` error tolerance (`+4.08%` RMS noise inflation)
    /// - `step_over_sigma = 2.0` -> `±1.00σ` error tolerance (`+15.47%` RMS noise inflation)
    #[inline]
    pub fn from_noise_sigma(sigma: f64, step_over_sigma: f64) -> Self {
        if !(sigma > 0.0) || !sigma.is_finite() || !(step_over_sigma > 0.0) || !step_over_sigma.is_finite() {
            return Self::Lossless;
        }
        Self::Absolute {
            max_error: 0.5 * step_over_sigma * sigma,
        }
    }

    /// Convert a physical error bound `phys_max_error` into raw stored units for CF `scale_factor`
    /// (`physical = stored * scale_factor + add_offset`).
    #[inline]
    pub fn from_cf_physical_error(phys_max_error: f64, scale_factor: f64) -> Self {
        let s = scale_factor.abs();
        if !(phys_max_error >= 0.0) || !phys_max_error.is_finite() || !(s > 0.0) || !s.is_finite() {
            return Self::Lossless;
        }
        Self::Absolute {
            max_error: phys_max_error / s,
        }
    }

    /// Convert a physical error bound for Zarr `scale_offset` (`physical = (stored - offset) * scale`).
    #[inline]
    pub fn from_scale_offset_error(phys_max_error: f64, scale: f64) -> Self {
        Self::from_cf_physical_error(phys_max_error, scale)
    }

    /// Construct the coarsest `Relative { keepbits }` guaranteeing `1 / (2^{keepbits + 1} + 1) <= max_rel_error`
    /// (exact IEEE-754 RNE bitround worst-case relative error bound, matching `crates/lpcodec/src/quant.rs`).
    pub fn relative_max_error(max_rel_error: f64) -> Self {
        if !(max_rel_error > 0.0) || !max_rel_error.is_finite() {
            return Self::Lossless;
        }
        if max_rel_error >= 1.0 / 3.0 {
            return Self::Relative { keepbits: 0 };
        }
        let mut kb = 0u32;
        while kb < 52 && 1.0 / (2.0_f64.powi((kb as i32) + 1) + 1.0) > max_rel_error {
            kb += 1;
        }
        Self::Relative { keepbits: kb }
    }

    /// Construct `Relative { keepbits }` from a symmetric decibel error bound `max_db_error > 0`
    /// (`10 * log10(1 + rel_err) <= max_db_error` and `-10 * log10(1 - rel_err) <= max_db_error`).
    pub fn relative_db(max_db_error: f64) -> Self {
        if !(max_db_error > 0.0) || !max_db_error.is_finite() {
            return Self::Lossless;
        }
        let r_pos = 10.0_f64.powf(max_db_error / 10.0) - 1.0;
        let r_neg = 1.0 - 10.0_f64.powf(-max_db_error / 10.0);
        Self::relative_max_error(r_pos.min(r_neg))
    }

    /// Construct a seam-free read-plus-shot-noise tolerance `max(0.5 * step_over_sigma * read_sigma, rel_err * |x|)`.
    pub fn shot_noise(read_sigma: f64, max_rel_error: f64, step_over_sigma: f64) -> Self {
        let abs_part = Self::from_noise_sigma(read_sigma, step_over_sigma);
        let rel_part = Self::relative_max_error(max_rel_error);
        match (abs_part, rel_part) {
            (Self::Absolute { max_error }, Self::Relative { keepbits }) => Self::AbsAndRel {
                max_abs_error: max_error,
                keepbits,
            },
            (Self::Absolute { max_error }, _) => Self::Absolute { max_error },
            (_, Self::Relative { keepbits }) => Self::Relative { keepbits },
            _ => Self::Lossless,
        }
    }

    /// Effective worst-case RNE relative error bound `1 / (2^{keepbits + 1} + 1)` for `Relative*` tolerances on `dtype`.
    pub fn effective_max_rel_error(&self, dtype: Dtype) -> Option<f64> {
        if !dtype.is_float() {
            return None;
        }
        let m = dtype.mantissa_bits();
        match *self {
            Self::Relative { keepbits } | Self::RelativeUnsignedZero { keepbits } => {
                if keepbits >= m {
                    Some(0.0)
                } else {
                    Some(1.0 / (2.0_f64.powi((keepbits as i32) + 1) + 1.0))
                }
            }
            _ => None,
        }
    }
}

/// Odd integer step `step = 2 * floor(max_error) + 1 >= 3` guaranteeing `step / 2 <= max_error`,
/// or `1` when `max_error < 1.0` (lossless on integer lattices).
#[inline]
pub fn int_odd_step_for_max_error(max_error: f64, dtype: Dtype) -> u64 {
    if dtype.is_float() || !max_error.is_finite() || max_error < 1.0 {
        return 1;
    }
    let wm = dtype.width_mask();
    let max_k = (wm - 1) / 2;
    let k = if max_error >= max_k as f64 {
        max_k
    } else {
        max_error.floor() as u64
    };
    if k == 0 {
        1
    } else {
        (2 * k + 1).min(wm)
    }
}

/// Canonicalize `-0.0` to `+0.0` for float raw bit patterns while leaving all non-zero/NaN bits intact.
#[inline]
pub const fn canonicalize_float_zero_raw(dtype: Dtype, raw: u64) -> u64 {
    if !dtype.is_float() {
        return raw;
    }
    let w = dtype.bit_width();
    let mag_mask = (1u64 << (w - 1)) - 1;
    if (raw & mag_mask) == 0 {
        0
    } else {
        raw & dtype.width_mask()
    }
}

/// Check whether a reconstructed float bit pattern `r_hat` satisfies `|x_hat - x| <= max_error`
/// against finite input `r_orig`.
#[inline]
pub fn float_abs_elem_within_bound(dtype: Dtype, r_orig: u64, r_hat: u64, max_error: f64) -> bool {
    if !raw_float_is_finite(dtype, r_orig) {
        return r_orig == r_hat;
    }
    if !raw_float_is_finite(dtype, r_hat) {
        return false;
    }
    let v0 = raw_float_to_f64(dtype, r_orig);
    let v1 = raw_float_to_f64(dtype, r_hat);
    (v1 - v0).abs() <= max_error
}
