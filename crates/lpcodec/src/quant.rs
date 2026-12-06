//! Optional outer bounded-error floating-point pre-/post-quantizers.
//!
//! Kept outside the verified bit-exact `LPCodecD` core so `encode_array` / `decode_array` remain
//! 100% FPU-free and bit-exact (`decode(encode(x)) == x`) on all inputs.

use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits,
    read_raw_element, write_raw_element,
};
use crate::error::LpcodecError;

/// Accuracy / bounded-error tolerance for `LPCodecD` encoding.
///
/// `Tolerance::Lossless` (the default) guarantees exact bit-for-bit identity (`decode(encode(x)) == x`).
/// `Absolute` and `Relative` enable noise-floor-calibrated bounded-error compression using `LPCodecD`'s
/// native FPU-free integer `int_step`, `DecimalScale`, and trailing-zero (`tz`) wire paths while
/// preserving `nodata`, `NaN` (including non-canonical payloads), and `±Inf` bit-exact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    /// 100% bit-exact lossless (`decode_array(encode_array(x)) == Ok(x)`).
    Lossless,
    /// Uniform absolute maximum error `|x_hat - x| <= max_error` in stored array units.
    /// Supported on all 12 dtypes (`I8..U64`, `F16`, `BF16`, `F32`, `F64`).
    Absolute { max_error: f64 },
    /// Multiplicative / constant-SNR relative bound on floating-point arrays (`F16`/`BF16`/`F32`/`F64`):
    /// rounds mantissas to `keepbits` bits so `|x_hat - x| <= 2^(-keepbits - 1) * |x|`.
    Relative { keepbits: u32 },
}

impl Default for Tolerance {
    #[inline]
    fn default() -> Self {
        Self::Lossless
    }
}

impl Tolerance {
    #[inline]
    pub const fn lossless() -> Self {
        Self::Lossless
    }

    #[inline]
    pub const fn absolute(max_error: f64) -> Self {
        Self::Absolute { max_error }
    }

    /// Derive an absolute tolerance from a known additive noise standard deviation `sigma`
    /// in stored array units using quantization step `Δ = step_over_sigma * sigma`
    /// (`max_error = 0.5 * Δ`). A conservative default is `step_over_sigma = 0.5`
    /// (adding `Δ^2 / 12 = σ^2 / 48`, i.e., ~1% to RMS noise).
    #[inline]
    pub fn from_noise_sigma(sigma: f64, step_over_sigma: f64) -> Self {
        Self::Absolute {
            max_error: 0.5 * step_over_sigma * sigma,
        }
    }

    /// Convert a physical-unit maximum error (e.g. `0.001` reflectance or `0.01 m` SSH)
    /// into stored array units using the CF `scale_factor` (`stored_err = phys_err / |scale_factor|`).
    #[inline]
    pub fn from_cf_physical_error(phys_max_error: f64, scale_factor: f64) -> Self {
        Self::Absolute {
            max_error: phys_max_error / scale_factor.abs(),
        }
    }

    #[inline]
    pub const fn relative_keepbits(keepbits: u32) -> Self {
        Self::Relative { keepbits }
    }

    /// Derive the minimum `keepbits` (`>= 0`) guaranteeing `|x_hat - x| / |x| <= max_rel_error`
    /// under IEEE 754 round-to-nearest-even, using the exact worst-case bound
    /// `eps_max(p) = 1 / (2^(p + 1) + 1)` (e.g. `33.3%` at `p = 0`, `20%` at `p = 1`, `11.1%` at `p = 2`).
    #[inline]
    pub fn relative_max_error(max_rel_error: f64) -> Self {
        if !(max_rel_error > 0.0) || !max_rel_error.is_finite() {
            return Self::Lossless;
        }
        if max_rel_error >= 1.0 / 3.0 {
            return Self::Relative { keepbits: 0 };
        }
        let kb = ((1.0 / max_rel_error - 1.0).log2() - 1.0).ceil().max(0.0) as u32;
        Self::Relative { keepbits: kb }
    }

    /// Derive `keepbits` guaranteeing `|10 * log10(x_hat / x)| <= max_db_error` (e.g., lidar/SAR).
    #[inline]
    pub fn relative_db(max_db_error: f64) -> Self {
        if !(max_db_error > 0.0) || !max_db_error.is_finite() {
            return Self::Lossless;
        }
        let rel_err = 10.0_f64.powf(max_db_error / 10.0) - 1.0;
        Self::relative_max_error(rel_err)
    }

    /// Largest odd integer quantization step `q_step >= 1` guaranteeing
    /// `|round_div(v, q_step) * q_step - v| <= floor(q_step / 2) <= max_error`.
    #[inline]
    pub fn int_step_for_max_error(max_error: f64, dtype: Dtype) -> u64 {
        if !(max_error >= 1.0) || !max_error.is_finite() {
            return 1;
        }
        let k = max_error.floor();
        let max_step: u64 = match dtype.bit_width() {
            8 => 255,
            16 => 65535,
            32 => u32::MAX as u64,
            _ => u64::MAX,
        };
        if k >= (max_step as f64) * 0.5 {
            max_step
        } else {
            ((k as u64).saturating_mul(2).saturating_add(1)).min(max_step)
        }
    }
}

/// Deterministic effective signed bit width `eff_width in 1..=W` for an integer dtype quantized
/// by `int_step >= 1`. Zero extra wire bits needed to transmit `eff_width`!
#[inline]
pub fn int_quant_eff_width(dtype: Dtype, int_step: u64) -> u32 {
    let w = dtype.bit_width();
    if int_step <= 1 {
        return w;
    }
    let step = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = if w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << w) - 1
        };
        let max_qu = (max_u + (step / 2)) / step;
        // Centered signed range is [-mid, max_qu - mid] with mid = max_qu / 2 -> needs max_qu + 1 values.
        let need = max_qu + 1;
        let bits = if need <= 1 {
            1
        } else {
            128 - (need - 1).leading_zeros()
        };
        bits.clamp(1, w)
    } else {
        let half: u128 = 1u128 << (w - 1);
        let max_abs_q = (half + (step / 2)) / step;
        // Signed range [-max_abs_q, max_abs_q] fits in `b` signed bits iff `max_abs_q < 2^(b-1)`
        // (and `-2^(b-1)` fits when `max_abs_q == 2^(b-1)` only if positive side <= 2^(b-1)-1).
        let pos_max = (half - 1 + (step / 2)) / step;
        let bits = if max_abs_q == 0 {
            1
        } else {
            let b_neg = 128 - (max_abs_q - 1).leading_zeros() + 1;
            let b_pos = if pos_max == 0 {
                1
            } else {
                128 - pos_max.leading_zeros() + 1
            };
            b_neg.max(b_pos)
        };
        bits.clamp(1, w)
    }
}

/// Pure-integer round-to-nearest-even division for `u128` (`step >= 1`).
#[inline]
fn round_div_u128(n: u128, step: u128) -> u128 {
    let q = n / step;
    let r = n % step;
    let twice_r = r.saturating_mul(2);
    if twice_r > step || (twice_r == step && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// Pure-integer forward quantization of one integer element into signed `eff_width`-bit space.
#[inline]
pub fn int_quant_forward(dtype: Dtype, raw: u64, int_step: u64) -> i64 {
    if int_step <= 1 {
        return crate::dtype::int_raw_to_signed(dtype, raw);
    }
    let w = dtype.bit_width();
    let step = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = if w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << w) - 1
        };
        let max_qu = (max_u + (step / 2)) / step;
        let mid = max_qu / 2;
        let qu = round_div_u128(raw as u128, step);
        (qu as i128 - mid as i128) as i64
    } else {
        let v = crate::dtype::int_raw_to_signed(dtype, raw) as i128;
        if v >= 0 {
            round_div_u128(v as u128, step) as i64
        } else {
            -(round_div_u128((-v) as u128, step) as i128) as i64
        }
    }
}

/// Pure-integer (zero FPU) inverse dequantization from signed `eff_width`-bit `q` back to raw LE bits.
#[inline]
pub fn int_quant_inverse(dtype: Dtype, q: i64, int_step: u64) -> u64 {
    if int_step <= 1 {
        return crate::dtype::int_signed_to_raw(dtype, q);
    }
    let w = dtype.bit_width();
    let step = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = if w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << w) - 1
        };
        let max_qu = (max_u + (step / 2)) / step;
        let mid = max_qu / 2;
        let qu = ((q as i128) + (mid as i128)).clamp(0, max_qu as i128) as u128;
        qu.saturating_mul(step).min(max_u) as u64
    } else {
        let min_s: i128 = -(1i128 << (w - 1));
        let max_s: i128 = (1i128 << (w - 1)) - 1;
        let v = (q as i128)
            .saturating_mul(int_step as i128)
            .clamp(min_s, max_s) as i64;
        crate::dtype::int_signed_to_raw(dtype, v)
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

/// Round one IEEE 754 float's mantissa to `keepbits` bits (round-to-nearest-even),
/// anchoring rounding to the leading 1-bit on subnormals so the relative error bound
/// `1 / (2^(keepbits + 1) + 1)` holds on subnormals as well as normals, clamping carries
/// near `MAX` to the maximum rounded finite value (never promoting finite -> Inf),
/// and preserving `NaN`, `±Inf`, and `±0.0` bit-for-bit.
#[inline]
pub fn bitround_raw(dtype: Dtype, raw: u64, keepbits: u32) -> u64 {
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    if keepbits >= m || !dtype.is_float() {
        return raw;
    }
    let exp_mask = (1u64 << e_bits) - 1;
    let mag_mask = (1u64 << (dtype.bit_width() - 1)) - 1;
    let exp = (raw >> m) & exp_mask;
    if exp == exp_mask || (raw & mag_mask) == 0 {
        return raw;
    }
    let drop = if exp == 0 {
        // Subnormal: anchor drop to leading 1-bit of mantissa so small subnormals never underflow to 0.
        let mant = raw & ((1u64 << m) - 1);
        let top = 63 - mant.leading_zeros();
        if top <= keepbits {
            return raw;
        }
        top - keepbits
    } else {
        m - keepbits
    };
    let half = 1u64 << (drop - 1);
    let mask = !((1u64 << drop) - 1);
    let lsb = (raw >> drop) & 1;
    let rounded = raw.wrapping_add(half - 1 + lsb) & mask;
    let rounded_exp = (rounded >> m) & exp_mask;
    if rounded_exp == exp_mask {
        let sign = raw & (1u64 << (dtype.bit_width() - 1));
        let max_mant = ((1u64 << m) - 1) & mask;
        return sign | ((exp_mask - 1) << m) | max_mant;
    }
    rounded
}

/// Pre-round a C-contiguous `f32`/`f64` byte buffer to `keepbits` mantissa bits for relative
/// bounded-error compression (`|x_hat - x| <= 2^(-keepbits-1) |x|`).
///
/// Feed the returned buffer directly into `encode_array`; `LPCodecD`'s trailing-zero stripping (`tz`)
/// automatically eliminates the zeroed mantissa bits with zero format overhead.
pub fn bitround_buffer(data: &[u8], dtype: Dtype, keepbits: u32) -> Result<Vec<u8>, LpcodecError> {
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig("bitround requires f32 or f64"));
    }
    let bw = dtype.byte_width();
    if !data.len().is_multiple_of(bw) {
        return Err(LpcodecError::ShapeMismatch {
            expected: (data.len() / bw) * bw,
            actual: data.len(),
        });
    }
    let n = data.len() / bw;
    let mut out = vec![0u8; data.len()];
    let mut i = 0usize;
    while i < n {
        let raw = read_raw_element(data, dtype, i);
        let r = bitround_raw(dtype, raw, keepbits);
        write_raw_element(&mut out, dtype, i, r);
        i += 1;
    }
    Ok(out)
}

/// Uniform absolute bounded-error quantization (`q = round(x / step)`) of a float buffer into
/// little-endian `i64` bytes (with `i64::MIN` sentinel for `nodata` / `NaN`).
pub fn uniform_quantize_to_i64(
    data: &[u8],
    dtype: Dtype,
    nodata: NodataValue,
    step: f64,
) -> Result<Vec<u8>, LpcodecError> {
    if !dtype.is_float() || !(step > 0.0) || !step.is_finite() {
        return Err(LpcodecError::InvalidConfig(
            "uniform_quantize requires f32/f64 and finite step > 0",
        ));
    }
    let bw = dtype.byte_width();
    if !data.len().is_multiple_of(bw) {
        return Err(LpcodecError::ShapeMismatch {
            expected: (data.len() / bw) * bw,
            actual: data.len(),
        });
    }
    let n = data.len() / bw;
    let mut out = vec![0u8; n * 8];
    let mut i = 0usize;
    while i < n {
        let raw = read_raw_element(data, dtype, i);
        let q: i64 = if nodata.is_nodata_raw(dtype, raw) {
            i64::MIN
        } else {
            let x = match dtype {
                Dtype::F16 => f16_bits_to_f64(raw as u16),
                Dtype::BF16 => bf16_bits_to_f64(raw as u16),
                Dtype::F32 => f32::from_bits(raw as u32) as f64,
                Dtype::F64 => f64::from_bits(raw),
                _ => 0.0,
            };
            if !x.is_finite() {
                return Err(LpcodecError::InvalidConfig(
                    "non-finite non-nodata float cannot be uniformly quantized",
                ));
            }
            let qf = (x / step).round();
            if !qf.is_finite() || qf <= (i64::MIN + 1) as f64 || qf >= i64::MAX as f64 {
                return Err(LpcodecError::InvalidConfig(
                    "quantized value exceeds i64 range",
                ));
            }
            qf as i64
        };
        out[i * 8..(i + 1) * 8].copy_from_slice(&q.to_le_bytes());
        i += 1;
    }
    Ok(out)
}

/// Inverse of `uniform_quantize_to_i64`: reconstruct little-endian `f32`/`f64` bytes from `i64`
/// quantized values (`i64::MIN` maps back to canonical `NaN` or `nodata_bits`).
pub fn uniform_dequantize_from_i64(
    q_bytes: &[u8],
    dtype: Dtype,
    nodata: NodataValue,
    step: f64,
) -> Result<Vec<u8>, LpcodecError> {
    if !dtype.is_float() || !(step > 0.0) || !step.is_finite() {
        return Err(LpcodecError::InvalidConfig(
            "uniform_dequantize requires f32/f64 and finite step > 0",
        ));
    }
    if !q_bytes.len().is_multiple_of(8) {
        return Err(LpcodecError::ShapeMismatch {
            expected: (q_bytes.len() / 8) * 8,
            actual: q_bytes.len(),
        });
    }
    let n = q_bytes.len() / 8;
    let bw = dtype.byte_width();
    let mut out = vec![0u8; n * bw];
    let nd_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => crate::float_map::canonical_nan_bits(dtype),
        NodataValue::None => 0,
    };
    let mut i = 0usize;
    while i < n {
        let q = i64::from_le_bytes(q_bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        let raw = if q == i64::MIN && !matches!(nodata, NodataValue::None) {
            nd_bits
        } else {
            let x = (q as f64) * step;
            match dtype {
                Dtype::F16 => f64_to_f16_bits(x) as u64,
                Dtype::BF16 => f64_to_bf16_bits(x) as u64,
                Dtype::F32 => (x as f32).to_bits() as u64,
                Dtype::F64 => x.to_bits(),
                _ => 0,
            }
        };
        write_raw_element(&mut out, dtype, i, raw);
        i += 1;
    }
    Ok(out)
}
