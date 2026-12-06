//! Bit-exact, FPU-free floating-point mapping for `LPCodecD` (draft).
//!
//! Decoder (`float_inverse`) uses **zero hardware floating-point instructions**, relying solely
//! on pure integer `totalOrder` bijections, trailing-zero shifts, exponent squeezing, and
//! `soft_ieee_mul_i64` (exact integer IEEE 754 round-to-nearest-even) across `F16`, `BF16`,
//! `F32`, and `F64`.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits,
};
use crate::error::LpcodecError;
use crate::quant::{Tolerance, bitround_raw};
use crate::subexp::{wrap_add, wrap_sub};

/// Encoder-only helper converting raw IEEE float bits (`F16`/`BF16`/`F32`/`F64`) to `f64`.
/// Never called by the FPU-free core decoder.
#[inline]
fn raw_float_to_f64(dtype: Dtype, raw: u64) -> f64 {
    match dtype {
        Dtype::F16 => f16_bits_to_f64(raw as u16),
        Dtype::BF16 => bf16_bits_to_f64(raw as u16),
        Dtype::F32 => f32::from_bits(raw as u32) as f64,
        Dtype::F64 => f64::from_bits(raw),
        _ => 0.0,
    }
}

/// Exact 1-ULP spacing of `dtype` at positive finite magnitude `mag_f64`.
#[inline]
fn dtype_ulp_at(dtype: Dtype, mag_f64: f64) -> f64 {
    if !(mag_f64 > 0.0) || !mag_f64.is_finite() {
        return 0.0;
    }
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let bits = match dtype {
        Dtype::F16 => f64_to_f16_bits(mag_f64) as u64,
        Dtype::BF16 => f64_to_bf16_bits(mag_f64) as u64,
        Dtype::F32 => (mag_f64 as f32).to_bits() as u64,
        Dtype::F64 => mag_f64.to_bits(),
        _ => return 0.0,
    };
    let mag_bits = bits & ((1u64 << (dtype.bit_width() - 1)) - 1);
    let exp = (mag_bits >> m) & exp_mask;
    if exp >= exp_mask {
        return f64::INFINITY;
    }
    let next_bits = mag_bits + 1;
    (raw_float_to_f64(dtype, next_bits) - raw_float_to_f64(dtype, mag_bits)).abs()
}

/// Convert a positive finite target step `s` to the largest normal `dtype` bit pattern `<= s`.
fn float_scale_bits_le(dtype: Dtype, target: f64, ulp_margin: f64, max_two_err: f64) -> Option<u64> {
    if !(target > 0.0) || !target.is_finite() {
        return None;
    }
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let mut bits = match dtype {
        Dtype::F16 => f64_to_f16_bits(target) as u64,
        Dtype::BF16 => f64_to_bf16_bits(target) as u64,
        Dtype::F32 => (target as f32).to_bits() as u64,
        Dtype::F64 => target.to_bits(),
        _ => return None,
    };
    let sign = bits >> (w - 1);
    if sign != 0 {
        return None;
    }
    // Guarantee `scale + ulp_margin <= 2 * max_error` so adjacent `soft_ieee_mul_i64` outputs
    // never leave a 1-ULP midpoint crack exceeding `max_error`.
    while bits > 0 {
        let exp = (bits >> m) & exp_mask;
        if exp < exp_mask {
            let s = raw_float_to_f64(dtype, bits);
            if s <= target && s + ulp_margin <= max_two_err {
                break;
            }
        }
        bits -= 1;
    }
    let exp = (bits >> m) & exp_mask;
    if exp == 0 || exp >= exp_mask {
        return None;
    }
    Some(bits)
}

/// Quantize valid float elements using native `DecimalScale` (`soft_ieee_mul_i64(q, scale_bits)`)
/// guaranteeing `|x_hat - x| <= max_error` on every finite valid element and bit-exact on `±Inf`/unmasked `NaN`.
///
/// Accounts for `dtype` rounding ULP at `max_abs_x` so finite midpoints never fail `matched`,
/// returns `None` when `2 * max_error <= ulp(max_abs_x)` (finer than native representation),
/// and holds `last_q` on rare non-finite elements to avoid injecting spikes into LP.
fn quantize_float_absolute(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    max_error: f64,
    tz_eff_w: u32,
) -> Option<(u64, Vec<i64>, Vec<i64>, u32, bool)> {
    let w = dtype.bit_width();
    let mut max_abs_x = 0.0f64;
    let mut i = 0usize;
    while i < raw_vals.len() {
        if valid[i] {
            let x = raw_float_to_f64(dtype, raw_vals[i]);
            if x.is_finite() {
                let ax = x.abs();
                if ax > max_abs_x {
                    max_abs_x = ax;
                }
            }
        }
        i += 1;
    }

    let ulp_max = dtype_ulp_at(dtype, max_abs_x);
    let two_err = 2.0 * max_error;
    // Skip quantization if tolerance is finer than (or equal to) the native ULP at `max_abs_x`.
    if !ulp_max.is_finite() || two_err <= ulp_max {
        return None;
    }
    let target_scale = two_err - ulp_max;
    let scale_bits = float_scale_bits_le(dtype, target_scale, ulp_max, two_err)?;
    let scale = raw_float_to_f64(dtype, scale_bits);
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }

    let mut qvals = vec![0i64; raw_vals.len()];
    let mut ulp_errs = vec![0i64; raw_vals.len()];
    let mut all_ulp_zero = true;
    let mut max_abs_q = 0u64;
    let mut last_q = 0i64;

    let mut idx = 0usize;
    while idx < raw_vals.len() {
        if valid[idx] {
            let r = raw_vals[idx];
            let x = raw_float_to_f64(dtype, r);
            let mut matched = false;
            if x.is_finite() {
                let qf = (x / scale).round();
                if qf.is_finite() && qf.abs() <= (1u64 << 44) as f64 {
                    let q0 = qf as i64;
                    let cands = [q0, q0.saturating_sub(1), q0.saturating_add(1)];
                    let mut ci = 0;
                    while ci < 3 {
                        let qc = cands[ci];
                        let hat_bits = soft_ieee_mul_i64(qc, scale_bits, dtype);
                        let hat = raw_float_to_f64(dtype, hat_bits);
                        if hat.is_finite() && (hat - x).abs() <= max_error {
                            qvals[idx] = qc;
                            last_q = qc;
                            max_abs_q = max_abs_q.max(qc.unsigned_abs());
                            matched = true;
                            break;
                        }
                        ci += 1;
                    }
                }
            }
            if !matched {
                // Rare non-finite (`±Inf`/unmasked `NaN`) or extreme `|x / scale| > 2^44`:
                // hold `last_q` so LP does not see a spike to 0, and code exact ULP difference.
                let hat_bits = soft_ieee_mul_i64(last_q, scale_bits, dtype);
                let err = wrap_sub(total_order_encode(r, w), total_order_encode(hat_bits, w), w);
                qvals[idx] = last_q;
                ulp_errs[idx] = err;
                if err != 0 {
                    all_ulp_zero = false;
                }
            }
        }
        idx += 1;
    }

    // Tight signed width: `[-max_abs_q, max_abs_q]` fits in `65 - max_abs_q.leading_zeros()` bits.
    let q_width = if max_abs_q == 0 {
        2
    } else {
        (65 - max_abs_q.leading_zeros()).clamp(2, 64)
    };
    // Never widen beyond lossless `TotalOrderTzSqueeze` effective width (e.g. overly fine tolerance).
    let extra_ulp_budget = if all_ulp_zero { 0 } else { 2 };
    if q_width + extra_ulp_budget >= tz_eff_w {
        return None;
    }
    if all_ulp_zero {
        ulp_errs.clear();
    }
    Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero))
}

/// Pure-integer IEEE 754 `totalOrder` sign-magnitude -> signed two's-complement bijection.
#[inline]
pub fn total_order_encode(raw: u64, width: u32) -> i64 {
    let mag_mask = (1u64 << (width - 1)) - 1;
    let sign = (raw >> (width - 1)) & 1;
    let mag = raw & mag_mask;
    if sign == 0 {
        mag as i64
    } else {
        !(mag as i64)
    }
}

/// Inverse of `total_order_encode`.
#[inline]
pub fn total_order_decode(val: i64, width: u32) -> u64 {
    let mag_mask = (1u64 << (width - 1)) - 1;
    if val >= 0 {
        (val as u64) & mag_mask
    } else {
        (1u64 << (width - 1)) | ((!val) as u64 & mag_mask)
    }
}

/// Pure-integer (zero FPU) IEEE 754 round-to-nearest-even product `(q as f{32,64}) * scale`
/// where `scale_bits` is a positive normal finite IEEE 754 float of type `dtype`.
pub fn soft_ieee_mul_i64(q: i64, scale_bits: u64, dtype: Dtype) -> u64 {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let s_exp = ((scale_bits >> m) & exp_mask) as i32;
    let s_sign = (scale_bits >> (w - 1)) & 1;
    if q == 0 || s_exp <= 0 || s_exp >= exp_mask as i32 {
        return 0;
    }
    let out_sign = (if q < 0 { 1u64 } else { 0u64 }) ^ s_sign;
    let aq = q.unsigned_abs() as u128;
    let s_mant = scale_bits & ((1u64 << m) - 1);
    let m_s = ((1u64 << m) | s_mant) as u128;

    let prod = aq * m_s;
    let top = 127 - (prod.leading_zeros() as i32);
    let sh = (top - (m as i32)) as u32;
    let mut e_out = s_exp + (sh as i32);

    let mut mant_full: u64 = if sh == 0 {
        prod as u64
    } else {
        let q_part = prod >> sh;
        let rem = prod & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        let round_up = rem > half || (rem == half && (q_part & 1) == 1);
        (q_part + (round_up as u128)) as u64
    };

    if mant_full >= (1u64 << (m + 1)) {
        mant_full >>= 1;
        e_out += 1;
    }
    if e_out >= exp_mask as i32 {
        return (out_sign << (w - 1)) | (exp_mask << m);
    }
    (out_sign << (w - 1)) | ((e_out as u64) << m) | (mant_full & ((1u64 << m) - 1))
}

#[inline]
pub const fn canonical_nan_bits(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x7E00,
        Dtype::BF16 => 0x7FC0,
        Dtype::F32 => 0x7FC0_0000,
        Dtype::F64 => 0x7FF8_0000_0000_0000,
        _ => 0,
    }
}

#[inline]
const fn mantissa_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 10,
        Dtype::BF16 => 7,
        Dtype::F32 => 23,
        Dtype::F64 => 52,
        _ => 0,
    }
}

#[inline]
const fn exp_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 5,
        Dtype::BF16 => 8,
        Dtype::F32 => 8,
        Dtype::F64 => 11,
        _ => 0,
    }
}

#[inline]
const fn tz_header_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 4,  // 0..=10
        Dtype::BF16 => 3, // 0..=7
        Dtype::F32 => 5,  // 0..=23
        Dtype::F64 => 6,  // 0..=52
        _ => 0,
    }
}

/// Bit-exact `LPCodecD` sub-chunk float metadata (1-bit kind selector: `TotalOrderTzSqueeze` vs `DecimalScale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatTransformMeta {
    pub is_decimal_scale: bool,
    pub tz: u32,
    pub e_min: u32,
    pub eff_width: u32,
    pub all_nans_canonical: bool,
    pub scale_bits: u64,
    pub all_ulp_zero: bool,
}

impl FloatTransformMeta {
    pub fn write(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool) {
        writer.write_bit(self.is_decimal_scale);
        if self.is_decimal_scale {
            writer.write_bits(self.scale_bits, dtype.bit_width());
            writer.write_bits((self.eff_width - 1) as u64, 6);
            writer.write_bit(self.all_ulp_zero);
        } else {
            writer.write_bits(self.tz as u64, tz_header_bits(dtype));
            writer.write_bits(self.e_min as u64, exp_bits(dtype));
        }
        if has_nodata_nan {
            writer.write_bit(self.all_nans_canonical);
        }
    }

    pub fn read(
        reader: &mut BitReader<'_>,
        dtype: Dtype,
        has_nodata_nan: bool,
    ) -> Result<Self, LpcodecError> {
        let is_decimal_scale = reader.read_bit()?;
        let (tz, e_min, eff_width, scale_bits, all_ulp_zero) = if is_decimal_scale {
            let scale_bits = reader.read_bits(dtype.bit_width())?;
            let eff_width = (reader.read_bits(6)? as u32) + 1;
            if eff_width > 64 {
                return Err(LpcodecError::InvalidHeader("invalid decimal q width"));
            }
            let all_ulp_zero = reader.read_bit()?;
            (0, 0, eff_width, scale_bits, all_ulp_zero)
        } else {
            let tz = reader.read_bits(tz_header_bits(dtype))? as u32;
            if tz > mantissa_bits(dtype) {
                return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
            }
            let e_min = reader.read_bits(exp_bits(dtype))? as u32;
            (tz, e_min, dtype.bit_width() - tz, 0, true)
        };
        let all_nans_canonical = if has_nodata_nan {
            reader.read_bit()?
        } else {
            true
        };
        Ok(Self {
            is_decimal_scale,
            tz,
            e_min,
            eff_width,
            all_nans_canonical,
            scale_bits,
            all_ulp_zero,
        })
    }
}

/// Isolated encoder heuristic to detect decimal/linear float scales (`q * scale_bits`).
fn detect_decimal_scale(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    tz_eff_w: u32,
) -> Option<(u64, Vec<i64>, Vec<i64>, u32, bool)> {
    const CANDIDATES_F64: &[f64] = &[
        1e-4, 1e-3, 1e-2, 1e-1, 1e-5, 1e-6, 1e-7, 1e-8, 5e-4, 5e-3, 5e-2, 5e-1, 2e-4, 2e-3, 2e-2,
        2e-1, 2.5e-4, 2.5e-3, 2.5e-2, 2.5e-1, 1.0,
    ];
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;

    let mut n_valid = 0usize;
    let mut n_nonzero = 0usize;
    let mag_mask = (1u64 << (w - 1)) - 1;
    let mut i = 0;
    while i < raw_vals.len() {
        if valid[i] {
            n_valid += 1;
            if (raw_vals[i] & mag_mask) != 0 {
                n_nonzero += 1;
            }
        }
        i += 1;
    }
    if n_valid < 16 || n_nonzero < 4 {
        return None;
    }

    let step = (n_valid / 64).max(1);
    let mut probe_raw = Vec::with_capacity(64);
    let mut seen = 0usize;
    let mut i = 0;
    while i < raw_vals.len() {
        if valid[i] {
            if seen.is_multiple_of(step) && probe_raw.len() < 64 {
                probe_raw.push(raw_vals[i]);
            }
            seen += 1;
        }
        i += 1;
    }

    let mut best_cand: Option<(u64, u32, u32)> = None;
    let mut ci = 0;
    while ci < CANDIDATES_F64.len() {
        let c = CANDIDATES_F64[ci];
        ci += 1;
        let sbits = match dtype {
            Dtype::F32 => (c as f32).to_bits() as u64,
            Dtype::F64 => c.to_bits(),
            _ => continue,
        };
        let se = (sbits >> m) & exp_mask;
        if se == 0 || se >= exp_mask {
            continue;
        }
        let scale = match dtype {
            Dtype::F32 => f32::from_bits(sbits as u32) as f64,
            Dtype::F64 => f64::from_bits(sbits),
            _ => continue,
        };
        let mut exact_hits = 0u32;
        let mut near_hits = 0u32;
        let mut max_abs_q = 0u64;
        let mut pi = 0;
        while pi < probe_raw.len() {
            let r = probe_raw[pi];
            pi += 1;
            let x = match dtype {
                Dtype::F32 => f32::from_bits(r as u32) as f64,
                Dtype::F64 => f64::from_bits(r),
                _ => 0.0,
            };
            if !x.is_finite() {
                continue;
            }
            let qf = (x / scale).round();
            if !qf.is_finite() || qf.abs() > (1u64 << 40) as f64 {
                continue;
            }
            let q = qf as i64;
            let hat = soft_ieee_mul_i64(q, sbits, dtype);
            let err = wrap_sub(total_order_encode(r, w), total_order_encode(hat, w), w);
            if err == 0 {
                exact_hits += 1;
                near_hits += 1;
                max_abs_q = max_abs_q.max(q.unsigned_abs());
            } else if err.unsigned_abs() <= 1 {
                near_hits += 1;
                max_abs_q = max_abs_q.max(q.unsigned_abs());
            }
        }
        let q_bits = if max_abs_q == 0 {
            8
        } else {
            66 - max_abs_q.leading_zeros()
        };
        if (exact_hits as usize) * 10 >= probe_raw.len() * 9
            && (near_hits as usize) * 20 >= probe_raw.len() * 19
            && q_bits + 6 < tz_eff_w
            && best_cand
                .is_none_or(|(_, bh, bq)| exact_hits > bh || (exact_hits == bh && q_bits < bq))
        {
            best_cand = Some((sbits, exact_hits, q_bits));
        }
    }

    let (scale_bits, _, _) = best_cand?;
    let scale = match dtype {
        Dtype::F32 => f32::from_bits(scale_bits as u32) as f64,
        Dtype::F64 => f64::from_bits(scale_bits),
        _ => return None,
    };

    let mut qvals = vec![0i64; raw_vals.len()];
    let mut ulp_errs = vec![0i64; raw_vals.len()];
    let mut all_ulp_zero = true;
    let mut max_abs_q = 0u64;
    let mut ulp_bad = 0usize;

    let mut idx = 0;
    while idx < raw_vals.len() {
        if valid[idx] {
            let r = raw_vals[idx];
            let x = match dtype {
                Dtype::F32 => f32::from_bits(r as u32) as f64,
                Dtype::F64 => f64::from_bits(r),
                _ => 0.0,
            };
            let q = if x.is_finite() {
                let qf = (x / scale).round();
                if qf.is_finite() && qf.abs() <= (1u64 << 44) as f64 {
                    qf as i64
                } else {
                    0
                }
            } else {
                0
            };
            qvals[idx] = q;
            max_abs_q = max_abs_q.max(q.unsigned_abs());
            let hat = soft_ieee_mul_i64(q, scale_bits, dtype);
            let err = wrap_sub(total_order_encode(r, w), total_order_encode(hat, w), w);
            ulp_errs[idx] = err;
            if err != 0 {
                all_ulp_zero = false;
                if err.unsigned_abs() > 2 {
                    ulp_bad += 1;
                }
            }
        }
        idx += 1;
    }

    if ulp_bad * 20 > n_valid {
        return None;
    }
    let q_width = if max_abs_q == 0 {
        8
    } else {
        (65 - max_abs_q.leading_zeros()).clamp(2, 64)
    };
    let extra_ulp_budget = if all_ulp_zero { 0 } else { 4 };
    if q_width + extra_ulp_budget >= tz_eff_w {
        return None;
    }
    if all_ulp_zero {
        ulp_errs.clear();
    }
    Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero))
}

/// Bit-exact or tolerance-bounded forward float -> signed integer mapping for an `LPCodecD` sub-chunk.
pub fn float_forward(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
) -> (FloatTransformMeta, Vec<i64>, Vec<u64>, Vec<i64>) {
    float_forward_with_tolerance(
        raw_vals,
        valid,
        dtype,
        nodata,
        enable_decimal,
        Tolerance::Lossless,
    )
}

/// Forward float -> signed integer mapping supporting `Tolerance::Lossless`, `Absolute`, and `Relative`.
pub fn float_forward_with_tolerance(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
    tolerance: Tolerance,
) -> (FloatTransformMeta, Vec<i64>, Vec<u64>, Vec<i64>) {
    // For Relative tolerance, pre-round valid float mantissas so `tz` drops the zeroed bits cleanly.
    let rounded_storage: Vec<u64>;
    let src_vals: &[u64] = match tolerance {
        Tolerance::Relative { keepbits } => {
            rounded_storage = raw_vals
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    if valid[i] {
                        bitround_raw(dtype, r, keepbits)
                    } else {
                        r
                    }
                })
                .collect();
            &rounded_storage
        }
        _ => raw_vals,
    };

    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;
    let exp_mask = (1u64 << e_bits) - 1;
    let canonical = canonical_nan_bits(dtype);

    let mut all_nans_canonical = true;
    let mut nan_payloads = Vec::new();
    if matches!(nodata, NodataValue::FloatNaN) {
        let mut i = 0;
        while i < src_vals.len() {
            if !valid[i] && src_vals[i] != canonical {
                all_nans_canonical = false;
                break;
            }
            i += 1;
        }
        if !all_nans_canonical {
            let mut j = 0;
            while j < src_vals.len() {
                if !valid[j] {
                    nan_payloads.push(src_vals[j]);
                }
                j += 1;
            }
        }
    }

    let mut or_mag = 0u64;
    let mut min_nonzero_exp = u32::MAX;
    let mut has_subnormal = false;
    let mut i = 0;
    while i < src_vals.len() {
        if valid[i] {
            let mag = src_vals[i] & mag_mask;
            or_mag |= mag;
            if mag != 0 {
                let e = ((mag >> m) & exp_mask) as u32;
                if e == 0 {
                    has_subnormal = true;
                } else if e < min_nonzero_exp {
                    min_nonzero_exp = e;
                }
            }
        }
        i += 1;
    }

    let tz = if or_mag == 0 {
        m
    } else {
        or_mag.trailing_zeros().min(m)
    };
    let tz_eff_w = w - tz;

    // Native Absolute tolerance on floats -> routes directly through FPU-free `DecimalScale`,
    // choosing the narrower of tolerance quantization vs. exact lossless DecimalScale/TzSqueeze!
    if let Tolerance::Absolute { max_error } = tolerance
        && max_error > 0.0
        && max_error.is_finite()
    {
        let tol_dec = quantize_float_absolute(src_vals, valid, dtype, max_error, tz_eff_w);
        let exact_dec = if enable_decimal {
            detect_decimal_scale(src_vals, valid, dtype, tz_eff_w)
        } else {
            None
        };
        let chosen = match (tol_dec, exact_dec) {
            (Some(t), Some(e)) => {
                // If lossless DecimalScale is already at least as narrow (e.g. overly fine tolerance), prefer lossless!
                let t_w = t.3 + if t.4 { 0 } else { 2 };
                let e_w = e.3 + if e.4 { 0 } else { 2 };
                if e_w <= t_w { Some(e) } else { Some(t) }
            }
            (Some(t), None) => Some(t),
            (None, Some(e)) => Some(e),
            (None, None) => None,
        };
        if let Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero)) = chosen {
            let meta = FloatTransformMeta {
                is_decimal_scale: true,
                tz: 0,
                e_min: 0,
                eff_width: q_width,
                all_nans_canonical,
                scale_bits,
                all_ulp_zero,
            };
            return (meta, qvals, nan_payloads, ulp_errs);
        }
    }

    if matches!(tolerance, Tolerance::Lossless)
        && enable_decimal
        && let Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero)) =
            detect_decimal_scale(src_vals, valid, dtype, tz_eff_w)
    {
        let meta = FloatTransformMeta {
            is_decimal_scale: true,
            tz: 0,
            e_min: 0,
            eff_width: q_width,
            all_nans_canonical,
            scale_bits,
            all_ulp_zero,
        };
        return (meta, qvals, nan_payloads, ulp_errs);
    }

    let e_min = if has_subnormal || min_nonzero_exp == u32::MAX || min_nonzero_exp == 0 {
        0
    } else {
        min_nonzero_exp
    };
    let m_eff = m - tz;
    let offset_s = if e_min > 0 {
        (u64::from(e_min) << m_eff) - 1
    } else {
        0
    };

    let mut mapped = vec![0i64; src_vals.len()];
    let mut k = 0;
    while k < src_vals.len() {
        if valid[k] {
            let raw = src_vals[k];
            let sign = (raw >> (w - 1)) & 1;
            let mag_s = (raw & mag_mask) >> tz;
            let mag_sq = if mag_s == 0 { 0 } else { mag_s - offset_s };
            mapped[k] = if sign == 0 {
                mag_sq as i64
            } else {
                !(mag_sq as i64)
            };
        }
        k += 1;
    }

    let meta = FloatTransformMeta {
        is_decimal_scale: false,
        tz,
        e_min,
        eff_width: tz_eff_w,
        all_nans_canonical,
        scale_bits: 0,
        all_ulp_zero: true,
    };
    (meta, mapped, nan_payloads, Vec::new())
}

/// 100% FPU-free bit-exact inverse signed integer -> raw IEEE 754 bits mapping.
pub fn float_inverse(
    mapped: &[i64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: &[u64],
    ulp_errs: &[i64],
) -> Result<Vec<u64>, LpcodecError> {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let canonical = canonical_nan_bits(dtype);
    let nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical,
        NodataValue::None => 0,
    };

    let n = mapped.len();
    let mut out = vec![0u64; n];
    let mut nan_idx = 0usize;

    if meta.is_decimal_scale {
        let mut i = 0;
        while i < n {
            if !valid[i] {
                if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                    if nan_idx >= nan_payloads.len() {
                        return Err(LpcodecError::TruncatedInput);
                    }
                    out[i] = nan_payloads[nan_idx];
                    nan_idx += 1;
                } else {
                    out[i] = nodata_bits;
                }
            } else {
                let hat = soft_ieee_mul_i64(mapped[i], meta.scale_bits, dtype);
                if meta.all_ulp_zero {
                    out[i] = hat;
                } else {
                    if i >= ulp_errs.len() {
                        return Err(LpcodecError::TruncatedInput);
                    }
                    let ord = wrap_add(total_order_encode(hat, w), ulp_errs[i], w);
                    out[i] = total_order_decode(ord, w);
                }
            }
            i += 1;
        }
        return Ok(out);
    }

    let m_eff = m - meta.tz;
    let offset_s = if meta.e_min > 0 {
        (u64::from(meta.e_min) << m_eff) - 1
    } else {
        0
    };
    let mag_s_limit = 1u64 << (meta.eff_width - 1);

    let mut i = 0;
    while i < n {
        if !valid[i] {
            if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                if nan_idx >= nan_payloads.len() {
                    return Err(LpcodecError::TruncatedInput);
                }
                out[i] = nan_payloads[nan_idx];
                nan_idx += 1;
            } else {
                out[i] = nodata_bits;
            }
        } else {
            let val = mapped[i];
            let (sign, mag_sq) = if val >= 0 {
                (0u64, val as u64)
            } else {
                (1u64, (!val) as u64)
            };
            let mag_s = if mag_sq == 0 {
                0
            } else {
                mag_sq.wrapping_add(offset_s)
            };
            if mag_s >= mag_s_limit {
                return Err(LpcodecError::InvalidHeader(
                    "float magnitude overflow on decode",
                ));
            }
            let mag = mag_s << meta.tz;
            out[i] = (sign << (w - 1)) | mag;
        }
        i += 1;
    }

    Ok(out)
}
