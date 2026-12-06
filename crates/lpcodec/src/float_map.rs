//! Bit-exact, FPU-free floating-point mapping for `LPCodecD` (draft).
//!
//! Decoder (`float_inverse`) uses **zero hardware floating-point instructions**, relying solely
//! on pure integer `totalOrder` bijections, trailing-zero shifts, exponent squeezing, and
//! `soft_ieee_mul_i64` (exact integer IEEE 754 round-to-nearest-even) across `F16`, `BF16`,
//! `F32`, and `F64`.

use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{Dtype, NodataValue};
use crate::error::LpcodecError;
use crate::subexp::{wrap_add, wrap_sub};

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
        (66 - max_abs_q.leading_zeros()).clamp(8, 64)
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

/// Bit-exact forward float -> signed integer mapping for an `LPCodecD` sub-chunk.
pub fn float_forward(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    enable_decimal: bool,
) -> (FloatTransformMeta, Vec<i64>, Vec<u64>, Vec<i64>) {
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
        while i < raw_vals.len() {
            if !valid[i] && raw_vals[i] != canonical {
                all_nans_canonical = false;
                break;
            }
            i += 1;
        }
        if !all_nans_canonical {
            let mut j = 0;
            while j < raw_vals.len() {
                if !valid[j] {
                    nan_payloads.push(raw_vals[j]);
                }
                j += 1;
            }
        }
    }

    let mut or_mag = 0u64;
    let mut min_nonzero_exp = u32::MAX;
    let mut has_subnormal = false;
    let mut i = 0;
    while i < raw_vals.len() {
        if valid[i] {
            let mag = raw_vals[i] & mag_mask;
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

    if enable_decimal
        && let Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero)) =
            detect_decimal_scale(raw_vals, valid, dtype, tz_eff_w)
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

    let mut mapped = vec![0i64; raw_vals.len()];
    let mut k = 0;
    while k < raw_vals.len() {
        if valid[k] {
            let raw = raw_vals[k];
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
