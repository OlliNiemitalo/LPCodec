//! Optional outer bounded-error floating-point pre-/post-quantizers.
//!
//! Kept outside the verified bit-exact `LPCodecD` core so `encode_array` / `decode_array` remain
//! 100% FPU-free and bit-exact (`decode(encode(x)) == x`) on all inputs.

use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits,
    read_raw_element, write_raw_element,
};
use crate::error::LpcodecError;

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
/// clamping carries near `MAX` to the maximum rounded finite value (never promoting finite -> Inf)
/// and preserving `NaN`, `±Inf`, and `±0.0` bit-for-bit.
#[inline]
pub fn bitround_raw(dtype: Dtype, raw: u64, keepbits: u32) -> u64 {
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    if keepbits >= m || !dtype.is_float() {
        return raw;
    }
    let exp_mask = (1u64 << e_bits) - 1;
    let exp = (raw >> m) & exp_mask;
    if exp == exp_mask || (raw & ((1u64 << (dtype.bit_width() - 1)) - 1)) == 0 {
        return raw;
    }
    let drop = m - keepbits;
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
