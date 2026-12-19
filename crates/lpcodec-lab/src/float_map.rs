use crate::bitstream::{BitReader, BitWriter};
use crate::dtype::{
    Dtype, NodataValue, f64_bits_to_raw_float_rne, f64_to_raw_float_rne, raw_float_is_finite,
    raw_float_to_f64,
};
use crate::error::LpcodecError;
use crate::subexp::{sign_extend, wrap_add, wrap_sub};

/// Floating-point encoding mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloatMode {
    /// Raw IEEE 754 `totalOrder` sign-magnitude -> two's complement bijection (bit-exact).
    TotalOrder,
    /// `TotalOrder` + strip common trailing zero mantissa bits `tz` (bit-exact).
    TotalOrderTz,
    /// `TotalOrder` + `tz` stripping + `E_min` dead-zone exponent squeeze (bit-exact).
    TotalOrderTzSqueeze,
    /// `TotalOrderTzSqueeze` plus automatic FPU-free bit-exact decimal/scale-factor decomposition
    /// (`q * scale_bits + ulp_err`, falling back seamlessly to `TotalOrderTzSqueeze`).
    TotalOrderDecimal,
    /// Bit-exact sign-bitplane split + median-centered `(W - 1 - tz)`-bit magnitude
    /// (with `DecimalScale` pre-check).
    SignSplitCenteredMag,
    /// Exact per-subchunk byte-minimum between `TotalOrderDecimal`/`TotalOrderTzSqueeze`
    /// and `SignSplitCenteredMag` (bit-exact).
    AdaptiveSignMag,
    /// Fast-gated per-subchunk adaptive selection: O(N) zero-crossing screen runs a single pass on
    /// single-sign and high-zero-crossing blocks, and evaluates both only on mixed blocks (bit-exact).
    AdaptiveSignMagFast,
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
            Self::TotalOrder
                | Self::TotalOrderTz
                | Self::TotalOrderTzSqueeze
                | Self::TotalOrderDecimal
                | Self::SignSplitCenteredMag
                | Self::AdaptiveSignMag
                | Self::AdaptiveSignMagFast
        )
    }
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
///
/// Matches hardware IEEE 754 multiplication bit-for-bit across all platforms.
pub fn soft_ieee_mul_i64(q: i64, scale_bits: u64, dtype: Dtype) -> u64 {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let s_exp = ((scale_bits >> m) & exp_mask) as i32;
    let s_sign = (scale_bits >> (w - 1)) & 1;
    if q == 0 {
        return 0; // +0.0
    }
    if s_exp <= 0 || s_exp >= exp_mask as i32 {
        return 0;
    }
    let out_sign = (if q < 0 { 1u64 } else { 0u64 }) ^ s_sign;
    let aq = q.unsigned_abs() as u128;
    let s_mant = scale_bits & ((1u64 << m) - 1);
    let m_s = ((1u64 << m) | s_mant) as u128;

    // Exact product significand: aq >= 1 and m_s >= 2^m => prod >= 2^m, top >= m.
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

/// Write non-canonical `NaN` bit patterns compactly: 1-bit `all_equal` flag emits a single
/// `width`-bit word when all `NaN`s in the sub-chunk share the same bit pattern (e.g. `0xffc00000`
/// negative quiet `NaN`s in x86/NumPy/ERA5 grids), falling back to raw words when mixed.
pub fn write_nan_payloads(writer: &mut BitWriter, nan_payloads: &[u64], width: u32) {
    if nan_payloads.is_empty() {
        return;
    }
    let first = nan_payloads[0];
    let all_eq = nan_payloads.iter().all(|&b| b == first);
    writer.write_bit(all_eq);
    if all_eq {
        writer.write_bits(first, width);
    } else {
        for &b in nan_payloads {
            writer.write_bits(b, width);
        }
    }
}

/// Inverse of `write_nan_payloads`.
pub fn read_nan_payloads(
    reader: &mut BitReader<'_>,
    n_nan: usize,
    width: u32,
) -> Result<Vec<u64>, LpcodecError> {
    if n_nan == 0 {
        return Ok(Vec::new());
    }
    let all_eq = reader.read_bit()?;
    if all_eq {
        let val = reader.read_bits(width)?;
        Ok(vec![val; n_nan])
    } else {
        let mut out = Vec::with_capacity(n_nan);
        for _ in 0..n_nan {
            out.push(reader.read_bits(width)?);
        }
        Ok(out)
    }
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
pub(crate) const fn mantissa_bits(dtype: Dtype) -> u32 {
    dtype.mantissa_bits()
}

#[inline]
pub(crate) const fn exp_bits(dtype: Dtype) -> u32 {
    dtype.exp_bits()
}

#[inline]
const fn tz_hdr_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 4,  // 0..=10
        Dtype::BF16 => 3, // 0..=7
        Dtype::F32 => 5,  // 0..=23
        Dtype::F64 => 6,  // 0..=52
        _ => 6,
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
    // Clamp finite overflow back to maximum rounded finite bit pattern (never promote finite -> Inf).
    let rounded_exp = (rounded >> m) & exp_mask;
    if rounded_exp == exp_mask {
        let sign = raw & (1u64 << (dtype.bit_width() - 1));
        let max_mant = ((1u64 << m) - 1) & mask;
        return sign | ((exp_mask - 1) << m) | max_mant;
    }
    rounded
}

/// Sub-chunk float encoding kind stored in header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatEncodingKind {
    /// Bit-exact `totalOrder` + `tz` stripping + `E_min` squeeze.
    TotalOrderTzSqueeze,
    /// Uniform absolute quantization (`q * step`).
    UniformQuant,
    /// Bit-exact FPU-free decimal/scale-factor decomposition (`soft_ieee_mul(q, scale_bits) + ulp_err`).
    DecimalScale,
    /// Bit-exact sign-bitplane split + median-centered `(W - 1 - tz)`-bit magnitude (`mag_s - mag_ref`).
    SignSplitCenteredMag,
}

/// Metadata stored in a sub-chunk header for float mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatTransformMeta {
    pub kind: FloatEncodingKind,
    /// Number of stripped trailing zero mantissa bits (`0..=M`).
    pub tz: u32,
    /// Minimum non-zero biased exponent squeezed out (`0` means no squeeze; `>= 1` squeezes `[0, e_min)`).
    pub e_min: u32,
    /// Effective bit width of the integer stream fed to LPCodec (`W - tz`, `W - 1 - tz`, or `q_width`).
    pub eff_width: u32,
    /// Whether all `NaN` nodata entries have canonical quiet-NaN bit patterns.
    pub all_nans_canonical: bool,
    /// Scale/reference bits (`f32`/`f64` raw bits for `DecimalScale`, `f64` bits for `UniformQuant`,
    /// or `mag_ref` in `0..2^eff_width` for `SignSplitCenteredMag`).
    pub scale_bits: u64,
    /// For `DecimalScale`: true when every valid element has `ulp_err == 0` (0 ULP stream bits).
    pub all_ulp_zero: bool,
}

impl FloatTransformMeta {
    pub fn write(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool) {
        match self.kind {
            FloatEncodingKind::TotalOrderTzSqueeze => {
                writer.write_bits(0, 2);
                let tz_bits = tz_hdr_bits(dtype);
                let e_bits = exp_bits(dtype);
                writer.write_bits(self.tz as u64, tz_bits);
                writer.write_bits(self.e_min as u64, e_bits);
            }
            FloatEncodingKind::UniformQuant => {
                writer.write_bits(1, 2);
                writer.write_bits(self.scale_bits, 64);
                writer.write_bits((self.eff_width - 1) as u64, 6);
            }
            FloatEncodingKind::DecimalScale => {
                writer.write_bits(2, 2);
                writer.write_bits(self.scale_bits, dtype.bit_width());
                writer.write_bits((self.eff_width - 1) as u64, 6);
                writer.write_bit(self.all_ulp_zero);
            }
            FloatEncodingKind::SignSplitCenteredMag => {
                writer.write_bits(3, 2);
                let tz_bits = tz_hdr_bits(dtype);
                writer.write_bits(self.tz as u64, tz_bits);
                writer.write_bits(self.scale_bits, self.eff_width);
            }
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
        let kind_id = reader.read_bits(2)?;
        let (kind, tz, e_min, eff_width, scale_bits, all_ulp_zero) = match kind_id {
            0 => {
                let tz_bits = tz_hdr_bits(dtype);
                let e_bits = exp_bits(dtype);
                let tz = reader.read_bits(tz_bits)? as u32;
                if tz > mantissa_bits(dtype) {
                    return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
                }
                let e_min = reader.read_bits(e_bits)? as u32;
                (
                    FloatEncodingKind::TotalOrderTzSqueeze,
                    tz,
                    e_min,
                    dtype.bit_width() - tz,
                    0,
                    true,
                )
            }
            1 => {
                let scale_bits = reader.read_bits(64)?;
                let eff_width = (reader.read_bits(6)? as u32) + 1;
                if eff_width > 64 {
                    return Err(LpcodecError::InvalidHeader("invalid quantized width"));
                }
                (
                    FloatEncodingKind::UniformQuant,
                    0,
                    0,
                    eff_width,
                    scale_bits,
                    true,
                )
            }
            2 => {
                let scale_bits = reader.read_bits(dtype.bit_width())?;
                let eff_width = (reader.read_bits(6)? as u64 + 1) as u32;
                if eff_width > 64 {
                    return Err(LpcodecError::InvalidHeader("invalid decimal q width"));
                }
                let all_ulp_zero = reader.read_bit()?;
                (
                    FloatEncodingKind::DecimalScale,
                    0,
                    0,
                    eff_width,
                    scale_bits,
                    all_ulp_zero,
                )
            }
            3 => {
                let tz_bits = tz_hdr_bits(dtype);
                let tz = reader.read_bits(tz_bits)? as u32;
                if tz > mantissa_bits(dtype) {
                    return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
                }
                let eff_width = dtype.bit_width() - 1 - tz;
                let mag_ref = reader.read_bits(eff_width)?;
                (
                    FloatEncodingKind::SignSplitCenteredMag,
                    tz,
                    0,
                    eff_width,
                    mag_ref,
                    true,
                )
            }
            _ => unreachable!(),
        };
        let all_nans_canonical = if has_nodata_nan {
            reader.read_bit()?
        } else {
            true
        };
        Ok(Self {
            kind,
            tz,
            e_min,
            eff_width,
            all_nans_canonical,
            scale_bits,
            all_ulp_zero,
        })
    }
}

/// Detect whether valid float values in a sub-chunk sit tightly on a decimal/linear lattice
/// `soft_ieee_mul_i64(q, scale_bits, dtype)` (100% bit-exact via optional ULP error residuals).
fn detect_decimal_scale(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
) -> Option<(u64, Vec<i64>, Vec<i64>, u32, bool)> {
    const CANDIDATES_F64: &[f64] = &[
        1e-4, 1e-3, 1e-2, 1e-1, 1e-5, 1e-6, 1e-7, 1e-8, 5e-4, 5e-3, 5e-2, 5e-1, 2e-4, 2e-3, 2e-2,
        2e-1, 2.5e-4, 2.5e-3, 2.5e-2, 2.5e-1, 1.0,
    ];
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;

    // Collect up to 64 evenly spaced valid finite non-zero samples for fast probing.
    let mut probe_raw = Vec::with_capacity(64);
    let mut n_valid = 0usize;
    let mut n_nonzero = 0usize;
    for (&r, &ok) in raw_vals.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        n_valid += 1;
        let mag = r & ((1u64 << (w - 1)) - 1);
        if mag != 0 {
            n_nonzero += 1;
        }
    }
    if n_valid < 16 || n_nonzero < 4 {
        return None;
    }
    let step = (n_valid / 64).max(1);
    let mut seen = 0usize;
    for (&r, &ok) in raw_vals.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        if seen % step == 0 && probe_raw.len() < 64 {
            probe_raw.push(r);
        }
        seen += 1;
    }

    // Also include smallest positive difference among adjacent probe values as a dynamic candidate.
    let mut cands: Vec<u64> = Vec::with_capacity(CANDIDATES_F64.len() + 2);
    for &c in CANDIDATES_F64 {
        let bits = f64_to_raw_float_rne(dtype, c);
        let se = (bits >> m) & exp_mask;
        if se > 0 && se < exp_mask {
            cands.push(bits);
        }
    }

    // Compute common trailing zeros `tz` so DecimalScale only activates if it beats `TotalOrderTz`.
    let mag_mask = (1u64 << (w - 1)) - 1;
    let mut or_mag = 0u64;
    for (&r, &ok) in raw_vals.iter().zip(valid.iter()) {
        if ok {
            or_mag |= r & mag_mask;
        }
    }
    let tz = if or_mag == 0 {
        m
    } else {
        or_mag.trailing_zeros().min(m)
    };
    let tz_eff_w = w - tz;

    let mut best_cand: Option<(u64, u32, u32)> = None; // (scale_bits, exact_hits, q_bits)
    for &sbits in &cands {
        let scale = raw_float_to_f64(dtype, sbits);
        if !(scale > 0.0) || !scale.is_finite() {
            continue;
        }
        let mut exact_hits = 0u32;
        let mut near_hits = 0u32;
        let mut max_abs_q = 0u64;
        for &r in &probe_raw {
            if !raw_float_is_finite(dtype, r) {
                continue;
            }
            let x = raw_float_to_f64(dtype, r);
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
        // Require >= 90% EXACT 0-ULP hits (prevents false triggers when scale <= float ULP)
        // AND meaningful bit-width reduction over `TotalOrderTz` (`w - tz`).
        if (exact_hits as usize) * 10 >= probe_raw.len() * 9
            && (near_hits as usize) * 20 >= probe_raw.len() * 19
            && q_bits + 6 < tz_eff_w
        {
            if best_cand.is_none_or(|(_, bh, bq)| exact_hits > bh || (exact_hits == bh && q_bits < bq))
            {
                best_cand = Some((sbits, exact_hits, q_bits));
            }
        }
    }

    let (scale_bits, _, _) = best_cand?;
    let scale = raw_float_to_f64(dtype, scale_bits);
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }

    let mut qvals = vec![0i64; raw_vals.len()];
    let mut ulp_errs = vec![0i64; raw_vals.len()];
    let mut all_ulp_zero = true;
    let mut max_abs_q = 0u64;
    let mut ulp_bad = 0usize;

    for (i, (&r, &ok)) in raw_vals.iter().zip(valid.iter()).enumerate() {
        if !ok {
            continue;
        }
        let x = raw_float_to_f64(dtype, r);
        let q = if raw_float_is_finite(dtype, r) && x.is_finite() {
            let qf = (x / scale).round();
            if qf.is_finite() && qf.abs() <= (1u64 << 44) as f64 {
                qf as i64
            } else {
                0
            }
        } else {
            0
        };
        qvals[i] = q;
        max_abs_q = max_abs_q.max(q.unsigned_abs());
        let hat = soft_ieee_mul_i64(q, scale_bits, dtype);
        let err = wrap_sub(total_order_encode(r, w), total_order_encode(hat, w), w);
        ulp_errs[i] = err;
        if err != 0 {
            all_ulp_zero = false;
            if err.unsigned_abs() > 2 {
                ulp_bad += 1;
            }
        }
    }

    // Abort decimal scale if too many full-block elements deviate significantly,
    // or if `q_width + ulp overhead` doesn't beat `TotalOrderTz`.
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

/// Fast O(N) zero-crossing screen used by `FloatMode::AdaptiveSignMagFast`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignMagGate {
    OnlyTotalOrder,
    OnlySignMag,
    TryBoth,
}

pub fn screen_sign_mag_gate(raw_vals: &[u64], valid: &[bool], dtype: Dtype) -> SignMagGate {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;
    let exp_mask = (1u64 << e_bits) - 1;

    let mut n_valid = 0usize;
    let mut n_neg = 0usize;
    let mut n_adj = 0usize;
    let mut n_flips = 0usize;
    let mut prev_sign: Option<u64> = None;
    let mut min_nz_exp = u32::MAX;
    let mut max_nz_exp = 0u32;

    for (&raw, &ok) in raw_vals.iter().zip(valid.iter()) {
        if !ok {
            prev_sign = None;
            continue;
        }
        n_valid += 1;
        let sign = (raw >> (w - 1)) & 1;
        if sign != 0 {
            n_neg += 1;
        }
        if let Some(ps) = prev_sign {
            n_adj += 1;
            if ps != sign {
                n_flips += 1;
            }
        }
        prev_sign = Some(sign);
        let mag = raw & mag_mask;
        if mag != 0 {
            let e = ((mag >> m) & exp_mask) as u32;
            if e > 0 {
                min_nz_exp = min_nz_exp.min(e);
                max_nz_exp = max_nz_exp.max(e);
            }
        }
    }

    if n_valid < 8 {
        return SignMagGate::OnlyTotalOrder;
    }
    let n_pos = n_valid - n_neg;
    if n_neg == 0 || n_pos == 0 {
        if min_nz_exp < u32::MAX && max_nz_exp.saturating_sub(min_nz_exp) >= 10 {
            return SignMagGate::TryBoth;
        }
        return SignMagGate::OnlyTotalOrder;
    }
    let min_side = n_neg.min(n_pos);
    // High zero-crossing rate (> 20% adjacent sign flips with >= 12.5% on each side, e.g. SAR & k-space):
    // `SignSplitCenteredMag` wins 100% of blocks -> skip `TotalOrder` trial completely.
    if min_side * 8 >= n_valid && n_adj >= 16 && n_flips * 5 > n_adj {
        return SignMagGate::OnlySignMag;
    }
    SignMagGate::TryBoth
}

/// Forward `SignSplitCenteredMag` mapping on valid elements of a sub-chunk.
///
/// Returns `(meta, mapped_signed_d_mag, valid_signs_in_order)`.
pub fn float_forward_sign_mag(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    all_nans_canonical: bool,
) -> (FloatTransformMeta, Vec<i64>, Vec<bool>) {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;

    let mut or_mag = 0u64;
    let mut n_valid = 0usize;
    for (&raw, &is_v) in raw_vals.iter().zip(valid.iter()) {
        if is_v {
            or_mag |= raw & mag_mask;
            n_valid += 1;
        }
    }
    let tz = if or_mag == 0 {
        m
    } else {
        or_mag.trailing_zeros().min(m)
    };
    let eff_width = w - 1 - tz;

    let mut mags_s = Vec::with_capacity(n_valid);
    let mut signs = Vec::with_capacity(n_valid);
    for (&raw, &is_v) in raw_vals.iter().zip(valid.iter()) {
        if is_v {
            signs.push(((raw >> (w - 1)) & 1) != 0);
            mags_s.push((raw & mag_mask) >> tz);
        }
    }

    let mag_ref = if mags_s.is_empty() {
        0u64
    } else {
        let mid = mags_s.len() / 2;
        let (_, &mut med, _) = mags_s.select_nth_unstable(mid);
        med
    };

    let mut mapped = vec![0i64; raw_vals.len()];
    for (i, (&raw, &is_v)) in raw_vals.iter().zip(valid.iter()).enumerate() {
        if is_v {
            let mag_s = (raw & mag_mask) >> tz;
            mapped[i] = sign_extend(mag_s.wrapping_sub(mag_ref), eff_width);
        }
    }

    let meta = FloatTransformMeta {
        kind: FloatEncodingKind::SignSplitCenteredMag,
        tz,
        e_min: 0,
        eff_width,
        all_nans_canonical,
        scale_bits: mag_ref,
        all_ulp_zero: true,
    };
    (meta, mapped, signs)
}

/// Forward float -> signed integer mapping for a sub-chunk.
///
/// Produces `(meta, mapped_signed_values, non_canonical_nan_bits, ulp_errors, valid_signs)`.
/// `ulp_errors` is non-empty only when `meta.kind == DecimalScale && !meta.all_ulp_zero`.
/// `valid_signs` is non-empty only when `meta.kind == SignSplitCenteredMag`.
/// Invalid positions in `mapped_signed_values` are filled with 0.
pub fn float_forward(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    mode: FloatMode,
) -> (FloatTransformMeta, Vec<i64>, Vec<u64>, Vec<i64>, Vec<bool>) {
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

    // Optional bit-exact FPU-free decimal-scale decomposition.
    if matches!(
        mode,
        FloatMode::TotalOrderDecimal
            | FloatMode::SignSplitCenteredMag
            | FloatMode::AdaptiveSignMag
            | FloatMode::AdaptiveSignMagFast
    ) && let Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero)) =
        detect_decimal_scale(raw_vals, valid, dtype)
    {
        let meta = FloatTransformMeta {
            kind: FloatEncodingKind::DecimalScale,
            tz: 0,
            e_min: 0,
            eff_width: q_width,
            all_nans_canonical,
            scale_bits,
            all_ulp_zero,
        };
        return (meta, qvals, nan_payloads, ulp_errs, Vec::new());
    }

    if matches!(mode, FloatMode::SignSplitCenteredMag)
        || (matches!(mode, FloatMode::AdaptiveSignMagFast)
            && screen_sign_mag_gate(raw_vals, valid, dtype) == SignMagGate::OnlySignMag)
    {
        let (meta, mapped, signs) =
            float_forward_sign_mag(raw_vals, valid, dtype, all_nans_canonical);
        return (meta, mapped, nan_payloads, Vec::new(), signs);
    }

    // Optional uniform quantization mode (100% FPU-free reconstruction via `soft_ieee_mul_i64` in F64 + RNE narrow).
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
            if !raw_float_is_finite(dtype, raw) {
                ok = false;
                break;
            }
            let x = raw_float_to_f64(dtype, raw);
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
            let eff_width = if max_abs == 0 {
                8
            } else {
                (65 - max_abs.leading_zeros()).clamp(8, 64)
            };
            let meta = FloatTransformMeta {
                kind: FloatEncodingKind::UniformQuant,
                tz: 0,
                e_min: 0,
                eff_width,
                all_nans_canonical,
                scale_bits: step.to_bits(),
                all_ulp_zero: true,
            };
            return (meta, qvals, nan_payloads, Vec::new(), Vec::new());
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
            | FloatMode::TotalOrderDecimal
            | FloatMode::AdaptiveSignMag
            | FloatMode::AdaptiveSignMagFast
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
        kind: FloatEncodingKind::TotalOrderTzSqueeze,
        tz,
        e_min,
        eff_width,
        all_nans_canonical,
        scale_bits: 0,
        all_ulp_zero: true,
    };
    (meta, mapped, nan_payloads, Vec::new(), Vec::new())
}

/// Inverse signed integer -> raw IEEE 754 bits mapping for a sub-chunk.
pub fn float_inverse(
    mapped: &[i64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: &[u64],
    ulp_errs: &[i64],
    signs: &[bool],
) -> Result<Vec<u64>, LpcodecError> {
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

    match meta.kind {
        FloatEncodingKind::DecimalScale => {
            for (i, (&q, &is_v)) in mapped.iter().zip(valid.iter()).enumerate() {
                if !is_v {
                    out[i] = if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical
                    {
                        let b = *nan_payloads
                            .get(nan_idx)
                            .ok_or(LpcodecError::TruncatedInput)?;
                        nan_idx += 1;
                        b
                    } else {
                        nodata_bits
                    };
                } else {
                    let hat = soft_ieee_mul_i64(q, meta.scale_bits, dtype);
                    out[i] = if meta.all_ulp_zero {
                        hat
                    } else {
                        let err = *ulp_errs.get(i).ok_or(LpcodecError::TruncatedInput)?;
                        let ord = wrap_add(total_order_encode(hat, w), err, w);
                        total_order_decode(ord, w)
                    };
                }
            }
            return Ok(out);
        }
        FloatEncodingKind::UniformQuant => {
            for (i, (&val, &is_v)) in mapped.iter().zip(valid.iter()).enumerate() {
                if !is_v {
                    out[i] = if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical
                    {
                        let b = *nan_payloads
                            .get(nan_idx)
                            .ok_or(LpcodecError::TruncatedInput)?;
                        nan_idx += 1;
                        b
                    } else {
                        nodata_bits
                    };
                } else {
                    // 100% integer-only IEEE 754 product `val * step` + RNE narrowing.
                    let dbits = soft_ieee_mul_i64(val, meta.scale_bits, Dtype::F64);
                    out[i] = f64_bits_to_raw_float_rne(dtype, dbits);
                }
            }
            return Ok(out);
        }
        FloatEncodingKind::SignSplitCenteredMag => {
            let w_mag = meta.eff_width;
            let mag_mask_s = if w_mag >= 64 {
                u64::MAX
            } else {
                (1u64 << w_mag) - 1
            };
            let mut sign_idx = 0usize;
            for (i, (&val, &is_v)) in mapped.iter().zip(valid.iter()).enumerate() {
                if !is_v {
                    out[i] = if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical
                    {
                        let b = *nan_payloads
                            .get(nan_idx)
                            .ok_or(LpcodecError::TruncatedInput)?;
                        nan_idx += 1;
                        b
                    } else {
                        nodata_bits
                    };
                } else {
                    let sign = *signs.get(sign_idx).ok_or(LpcodecError::TruncatedInput)? as u64;
                    sign_idx += 1;
                    let mag_s = (val as u64).wrapping_add(meta.scale_bits) & mag_mask_s;
                    out[i] = (sign << (w - 1)) | (mag_s << meta.tz);
                }
            }
            return Ok(out);
        }
        FloatEncodingKind::TotalOrderTzSqueeze => {}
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
                    .ok_or(LpcodecError::TruncatedInput)?;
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
            return Err(LpcodecError::InvalidHeader(
                "float magnitude overflow on decode",
            ));
        }
        let mag = mag_s << meta.tz;
        out[i] = (sign << (w - 1)) | mag;
    }

    Ok(out)
}
