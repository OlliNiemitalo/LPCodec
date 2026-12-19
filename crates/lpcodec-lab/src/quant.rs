use crate::dtype::{Dtype, raw_float_is_finite, raw_float_to_f64};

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
