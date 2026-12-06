use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{Dtype, NodataValue};
use crate::error::LpcompError;

/// Floating-point encoding mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloatMode {
    /// Raw IEEE 754 `totalOrder` sign-magnitude -> two's complement bijection (bit-exact).
    TotalOrder,
    /// `TotalOrder` + strip common trailing zero mantissa bits `tz` (bit-exact).
    TotalOrderTz,
    /// `TotalOrder` + `tz` stripping + `E_min` dead-zone exponent squeeze (bit-exact).
    TotalOrderTzSqueeze,
    /// Relative bounded-error: round mantissa to `keepbits` significant bits (nearest-even),
    /// then encode bit-exactly with `TotalOrderTzSqueeze`.
    BitRound { keepbits: u32 },
    /// Uniform absolute bounded-error: quantize finite values to `round(x / step)` as integers
    /// (lossless up to +/- step/2). Falls back to `TotalOrderTzSqueeze` if values exceed range.
    UniformQuant { step: f64 },
}

impl FloatMode {
    pub const fn is_bit_exact(self) -> bool {
        matches!(
            self,
            Self::TotalOrder | Self::TotalOrderTz | Self::TotalOrderTzSqueeze
        )
    }
}

#[inline]
pub const fn canonical_nan_bits(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F32 => f32::NAN.to_bits() as u64,
        Dtype::F64 => f64::NAN.to_bits(),
        _ => 0,
    }
}

#[inline]
const fn mantissa_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F32 => 23,
        Dtype::F64 => 52,
        _ => 0,
    }
}

#[inline]
const fn exp_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F32 => 8,
        Dtype::F64 => 11,
        _ => 0,
    }
}

/// Round an IEEE 754 float's mantissa to `keepbits` bits (round-to-nearest-even),
/// preserving `NaN`, `±Inf`, and `±0.0` exactly.
#[inline]
pub fn bitround_raw(dtype: Dtype, raw: u64, keepbits: u32) -> u64 {
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    if keepbits >= m {
        return raw;
    }
    let exp_mask = (1u64 << e_bits) - 1;
    let exp = (raw >> m) & exp_mask;
    // Preserve NaN, Inf, and zero/subnormals cleanly.
    if exp == exp_mask || (raw & ((1u64 << (dtype.bit_width() - 1)) - 1)) == 0 {
        return raw;
    }
    let drop = m - keepbits;
    let half = 1u64 << (drop - 1);
    let mask = !((1u64 << drop) - 1);
    let lsb = (raw >> drop) & 1;
    // Round-to-nearest-even: add half - 1 + lsb, then clear dropped bits.
    let rounded = raw.wrapping_add(half - 1 + lsb) & mask;
    // Guard against rounding up into Inf/NaN? Rounding max finite to Inf is standard IEEE 754.
    rounded
}

/// Metadata stored in a sub-chunk header for bit-exact float mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatTransformMeta {
    /// Number of stripped trailing zero mantissa bits (`0..=M`).
    pub tz: u32,
    /// Minimum non-zero biased exponent squeezed out (`0` means no squeeze; `>= 1` squeezes `[0, e_min)`).
    pub e_min: u32,
    /// Effective bit width after `tz` stripping (`W - tz`).
    pub eff_width: u32,
    /// Whether all `NaN` nodata entries have canonical quiet-NaN bit patterns.
    pub all_nans_canonical: bool,
    /// Whether this sub-chunk uses uniform quantization (`UniformQuant`).
    pub quantized: bool,
    /// Quantization step bits (`f64::to_bits()`) when `quantized == true`.
    pub quant_step_bits: u64,
}

impl FloatTransformMeta {
    pub fn write(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool) {
        writer.write_bit(self.quantized);
        if self.quantized {
            writer.write_bits(self.quant_step_bits, 64);
            writer.write_bits((self.eff_width - 1) as u64, 6);
            if has_nodata_nan {
                writer.write_bit(self.all_nans_canonical);
            }
            return;
        }
        let tz_bits = if dtype == Dtype::F32 { 5 } else { 6 };
        let e_bits = exp_bits(dtype);
        writer.write_bits(self.tz as u64, tz_bits);
        writer.write_bits(self.e_min as u64, e_bits);
        if has_nodata_nan {
            writer.write_bit(self.all_nans_canonical);
        }
    }

    pub fn read(
        reader: &mut BitReader<'_>,
        dtype: Dtype,
        has_nodata_nan: bool,
    ) -> Result<Self, LpcompError> {
        let quantized = reader.read_bit()?;
        if quantized {
            let quant_step_bits = reader.read_bits(64)?;
            let eff_width = (reader.read_bits(6)? as u32) + 1;
            if eff_width > 64 {
                return Err(LpcompError::InvalidHeader("invalid quantized width"));
            }
            let all_nans_canonical = if has_nodata_nan {
                reader.read_bit()?
            } else {
                true
            };
            return Ok(Self {
                tz: 0,
                e_min: 0,
                eff_width,
                all_nans_canonical,
                quantized: true,
                quant_step_bits,
            });
        }
        let tz_bits = if dtype == Dtype::F32 { 5 } else { 6 };
        let e_bits = exp_bits(dtype);
        let tz = reader.read_bits(tz_bits)? as u32;
        if tz > mantissa_bits(dtype) {
            return Err(LpcompError::InvalidHeader("tz exceeds mantissa width"));
        }
        let e_min = reader.read_bits(e_bits)? as u32;
        let all_nans_canonical = if has_nodata_nan {
            reader.read_bit()?
        } else {
            true
        };
        Ok(Self {
            tz,
            e_min,
            eff_width: dtype.bit_width() - tz,
            all_nans_canonical,
            quantized: false,
            quant_step_bits: 0,
        })
    }
}

/// Forward float -> signed integer mapping for a sub-chunk.
///
/// Produces `(meta, mapped_signed_values, non_canonical_nan_bits)`.
/// Invalid positions in `mapped_signed_values` are filled with 0.
pub fn float_forward(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    mode: FloatMode,
) -> (FloatTransformMeta, Vec<i64>, Vec<u64>) {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;
    let exp_mask = (1u64 << e_bits) - 1;
    let canonical = canonical_nan_bits(dtype);

    // Check NaN canonicality when nodata == FloatNaN.
    let mut all_nans_canonical = true;
    let mut nan_payloads = Vec::new();
    if matches!(nodata, NodataValue::FloatNaN) {
        for (&raw, &is_v) in raw_vals.iter().zip(valid.iter()) {
            if !is_v && raw != canonical {
                all_nans_canonical = false;
                break;
            }
        }
        if !all_nans_canonical {
            for (&raw, &is_v) in raw_vals.iter().zip(valid.iter()) {
                if !is_v {
                    nan_payloads.push(raw);
                }
            }
        }
    }

    // Optional uniform quantization mode.
    if let FloatMode::UniformQuant { step } = mode
        && step > 0.0
        && step.is_finite()
    {
        let mut qvals = vec![0i64; raw_vals.len()];
        let mut ok = true;
        let mut max_abs: u64 = 0;
        for (i, (&raw, &is_v)) in raw_vals.iter().zip(valid.iter()).enumerate() {
            if !is_v {
                continue;
            }
            let x = match dtype {
                Dtype::F32 => f32::from_bits(raw as u32) as f64,
                Dtype::F64 => f64::from_bits(raw),
                _ => 0.0,
            };
            if !x.is_finite() {
                ok = false;
                break;
            }
            let qf = (x / step).round();
            if !qf.is_finite() || qf < -(1i64 << 60) as f64 || qf > (1i64 << 60) as f64 {
                ok = false;
                break;
            }
            let qi = qf as i64;
            qvals[i] = qi;
            max_abs = max_abs.max(qi.unsigned_abs());
        }
        if ok {
            // Minimum signed width that contains all quantized values with headroom.
            let eff_width = if max_abs == 0 {
                8
            } else {
                (65 - max_abs.leading_zeros()).clamp(8, 64)
            };
            let meta = FloatTransformMeta {
                tz: 0,
                e_min: 0,
                eff_width,
                all_nans_canonical,
                quantized: true,
                quant_step_bits: step.to_bits(),
            };
            return (meta, qvals, nan_payloads);
        }
    }

    // Determine effective raw bits (applying BitRound if requested).
    let keepbits = match mode {
        FloatMode::BitRound { keepbits } => Some(keepbits),
        _ => None,
    };
    let use_tz = !matches!(mode, FloatMode::TotalOrder);
    let use_squeeze = matches!(
        mode,
        FloatMode::TotalOrderTzSqueeze
            | FloatMode::BitRound { .. }
            | FloatMode::UniformQuant { .. }
    );

    let mut or_mag = 0u64;
    let mut min_nonzero_exp = u32::MAX;
    let mut has_subnormal = false;

    for (&raw0, &is_v) in raw_vals.iter().zip(valid.iter()) {
        if !is_v {
            continue;
        }
        let raw = match keepbits {
            Some(kb) => bitround_raw(dtype, raw0, kb),
            None => raw0,
        };
        let mag = raw & mag_mask;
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

    let tz = if !use_tz {
        0
    } else if or_mag == 0 {
        m
    } else {
        or_mag.trailing_zeros().min(m)
    };
    let e_min = if !use_squeeze || has_subnormal || min_nonzero_exp == u32::MAX || min_nonzero_exp == 0 {
        0
    } else {
        min_nonzero_exp
    };

    let eff_width = w - tz;
    let m_eff = m - tz;
    let offset_s = if e_min > 0 {
        (u64::from(e_min) << m_eff) - 1
    } else {
        0
    };

    let mut mapped = vec![0i64; raw_vals.len()];
    for (i, (&raw0, &is_v)) in raw_vals.iter().zip(valid.iter()).enumerate() {
        if !is_v {
            continue;
        }
        let raw = match keepbits {
            Some(kb) => bitround_raw(dtype, raw0, kb),
            None => raw0,
        };
        let sign = (raw >> (w - 1)) & 1;
        let mag_s = (raw & mag_mask) >> tz;
        let mag_sq = if mag_s == 0 {
            0
        } else {
            mag_s - offset_s
        };
        mapped[i] = if sign == 0 {
            mag_sq as i64
        } else {
            !(mag_sq as i64)
        };
    }

    let meta = FloatTransformMeta {
        tz,
        e_min,
        eff_width,
        all_nans_canonical,
        quantized: false,
        quant_step_bits: 0,
    };
    (meta, mapped, nan_payloads)
}

/// Inverse signed integer -> raw IEEE 754 bits mapping for a sub-chunk.
pub fn float_inverse(
    mapped: &[i64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: &[u64],
) -> Result<Vec<u64>, LpcompError> {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let canonical = canonical_nan_bits(dtype);
    let nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical,
        NodataValue::None => 0,
    };

    let mut out = vec![0u64; mapped.len()];
    let mut nan_idx = 0usize;

    if meta.quantized {
        let step = f64::from_bits(meta.quant_step_bits);
        for (i, (&val, &is_v)) in mapped.iter().zip(valid.iter()).enumerate() {
            if !is_v {
                out[i] = if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                    let b = *nan_payloads
                        .get(nan_idx)
                        .ok_or(LpcompError::TruncatedInput)?;
                    nan_idx += 1;
                    b
                } else {
                    nodata_bits
                };
            } else {
                let x = (val as f64) * step;
                out[i] = match dtype {
                    Dtype::F32 => (x as f32).to_bits() as u64,
                    Dtype::F64 => x.to_bits(),
                    _ => 0,
                };
            }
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

    for (i, (&val, &is_v)) in mapped.iter().zip(valid.iter()).enumerate() {
        if !is_v {
            out[i] = if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                let b = *nan_payloads
                    .get(nan_idx)
                    .ok_or(LpcompError::TruncatedInput)?;
                nan_idx += 1;
                b
            } else {
                nodata_bits
            };
            continue;
        }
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
            return Err(LpcompError::InvalidHeader("float magnitude overflow on decode"));
        }
        let mag = mag_s << meta.tz;
        out[i] = (sign << (w - 1)) | mag;
    }

    Ok(out)
}
