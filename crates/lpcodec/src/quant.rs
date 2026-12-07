//! Optional outer bounded-error floating-point pre-/post-quantizers.
//!
//! Kept outside the verified bit-exact `LPCodecD` core so `encode_array` / `decode_array` remain
//! 100% FPU-free and bit-exact (`decode(encode(x)) == x`) on all inputs.

use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits,
    read_raw_element, write_raw_element,
};
use crate::error::LpcodecError;
use vstd::prelude::*;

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

verus! {

#[cfg_attr(verus_only, verifier::external_type_specification)]
#[allow(dead_code)]
pub struct ExTolerance(Tolerance);

#[inline]
fn u64_leading_zeros(n: u64) -> (lz: u32)
    ensures
        n == 0 ==> lz == 64,
        n > 0 ==> lz < 64,
{
    let lz = n.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u64_leading_zeros(n);
    }
    lz
}

#[inline]
fn dtype_max_u128(w: u32) -> (res: u128)
    requires
        w == 8 || w == 16 || w == 32 || w == 64,
    ensures
        1 <= res <= 0xFFFF_FFFF_FFFF_FFFFu128,
        w == 8 ==> res == 0xFFu128,
        w == 16 ==> res == 0xFFFFu128,
        w == 32 ==> res == 0xFFFF_FFFFu128,
        w == 64 ==> res == 0xFFFF_FFFF_FFFF_FFFFu128,
{
    if w == 8 {
        0xFFu128
    } else if w == 16 {
        0xFFFFu128
    } else if w == 32 {
        0xFFFF_FFFFu128
    } else {
        0xFFFF_FFFF_FFFF_FFFFu128
    }
}

#[inline]
fn dtype_half_u128(w: u32) -> (res: u128)
    requires
        w == 8 || w == 16 || w == 32 || w == 64,
    ensures
        0x80u128 <= res <= 0x8000_0000_0000_0000u128,
        w == 8 ==> res == 0x80u128,
        w == 16 ==> res == 0x8000u128,
        w == 32 ==> res == 0x8000_0000u128,
        w == 64 ==> res == 0x8000_0000_0000_0000u128,
{
    if w == 8 {
        0x80u128
    } else if w == 16 {
        0x8000u128
    } else if w == 32 {
        0x8000_0000u128
    } else {
        0x8000_0000_0000_0000u128
    }
}

pub open spec fn dtype_max_u128_spec(w: u32) -> u128 {
    if w == 8 {
        0xFFu128
    } else if w == 16 {
        0xFFFFu128
    } else if w == 32 {
        0xFFFF_FFFFu128
    } else {
        0xFFFF_FFFF_FFFF_FFFFu128
    }
}

pub open spec fn dtype_half_u128_spec(w: u32) -> u128 {
    if w == 8 {
        0x80u128
    } else if w == 16 {
        0x8000u128
    } else if w == 32 {
        0x8000_0000u128
    } else {
        0x8000_0000_0000_0000u128
    }
}

pub open spec fn int_quant_eff_width_spec(dtype: Dtype, int_step: u64) -> u32 {
    let w = dtype.bit_width_spec();
    if int_step <= 1 {
        w
    } else {
        let step: nat = int_step as nat;
        let bits: u32 = if dtype.is_unsigned_int_spec() {
            let max_u: nat = dtype_max_u128_spec(w) as nat;
            let max_qu: nat = (max_u + (step / 2)) / step;
            if max_qu == 0 {
                1u32
            } else {
                crate::subexp::unsigned_bit_depth_spec(max_qu as u64)
            }
        } else {
            let half: nat = dtype_half_u128_spec(w) as nat;
            let max_abs_q: nat = (half + (step / 2)) / step;
            let pos_max: nat = (((half - 1) as nat) + (step / 2)) / step;
            if max_abs_q == 0 {
                1u32
            } else {
                let b_neg: u32 = (crate::subexp::unsigned_bit_depth_spec((max_abs_q - 1) as u64) + 1) as u32;
                let b_pos: u32 = if pos_max == 0 {
                    1u32
                } else {
                    (crate::subexp::unsigned_bit_depth_spec(pos_max as u64) + 1) as u32
                };
                if b_neg >= b_pos { b_neg } else { b_pos }
            }
        };
        if bits < 1 {
            1
        } else if bits > w {
            w
        } else {
            bits
        }
    }
}

/// Deterministic effective signed bit width `eff_width in 1..=W` for an integer dtype quantized
/// by `int_step >= 1`. Zero extra wire bits needed to transmit `eff_width`!
#[inline]
pub fn int_quant_eff_width(dtype: Dtype, int_step: u64) -> (res: u32)
    requires
        !dtype.is_float_spec(),
    ensures
        res == int_quant_eff_width_spec(dtype, int_step),
        1 <= res <= dtype.bit_width_spec(),
        int_step <= 1 ==> res == dtype.bit_width_spec(),
{
    let w = dtype.bit_width();
    if int_step <= 1 {
        return w;
    }
    let step: u128 = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = dtype_max_u128(w);
        let max_qu: u128 = (max_u + (step / 2)) / step;
        proof {
            assert(max_qu <= max_u) by (nonlinear_arith)
                requires step >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                         max_qu == (max_u + (step / 2)) / (step as int);
        }
        let bits: u32 = if max_qu == 0 {
            1
        } else {
            crate::subexp::unsigned_bit_depth(max_qu as u64)
        };
        if bits < 1 {
            1
        } else if bits > w {
            w
        } else {
            bits
        }
    } else {
        let half: u128 = dtype_half_u128(w);
        let max_abs_q: u128 = (half + (step / 2)) / step;
        let pos_max: u128 = ((half - 1) + (step / 2)) / step;
        proof {
            assert(max_abs_q <= half && pos_max <= half - 1) by (nonlinear_arith)
                requires step >= 2, 0x80u128 <= half <= 0x8000_0000_0000_0000u128,
                         max_abs_q == (half + (step / 2)) / (step as int),
                         pos_max == ((half - 1) + (step / 2)) / (step as int);
        }
        let bits: u32 = if max_abs_q == 0 {
            1
        } else {
            let b_neg: u32 = crate::subexp::unsigned_bit_depth((max_abs_q - 1) as u64) + 1;
            let b_pos: u32 = if pos_max == 0 {
                1
            } else {
                crate::subexp::unsigned_bit_depth(pos_max as u64) + 1
            };
            if b_neg >= b_pos { b_neg } else { b_pos }
        };
        if bits < 1 {
            1
        } else if bits > w {
            w
        } else {
            bits
        }
    }
}

/// Pure-integer round-to-nearest-even division for `u128` (`step >= 1`).
#[inline]
fn round_div_u128(n: u128, step: u128) -> (res: u128)
    requires
        step >= 1,
        step <= 0xFFFF_FFFF_FFFF_FFFFu128,
        n <= 0x1_0000_0000_0000_0000u128,
    ensures
        res <= n,
{
    let q = n / step;
    let r = n % step;
    let twice_r = r * 2;
    if twice_r > step || (twice_r == step && (q & 1) == 1) {
        proof {
            assert(r < step);
            if step == 1 {
                assert(r == 0);
                assert(twice_r == 0);
            } else {
                assert(q * 2 <= q * step) by (nonlinear_arith)
                    requires step >= 2;
                assert(q * step + r == n) by (nonlinear_arith)
                    requires step >= 1, q == n / step, r == n % step;
                assert(q + 1 <= n) by (nonlinear_arith)
                    requires step >= 2, q * step + r == n, r * 2 >= step;
            }
        }
        q + 1
    } else {
        q
    }
}

/// Pure-integer forward quantization of one integer element into signed `eff_width`-bit space.
#[inline]
pub fn int_quant_forward(dtype: Dtype, raw: u64, int_step: u64) -> (res: i64)
    requires
        !dtype.is_float_spec(),
    ensures
        int_step <= 1 ==> res == crate::dtype::int_raw_to_signed_spec(dtype, raw),
{
    if int_step <= 1 {
        return crate::dtype::int_raw_to_signed(dtype, raw);
    }
    let w = dtype.bit_width();
    let step: u128 = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = dtype_max_u128(w);
        let max_qu: u128 = (max_u + (step / 2)) / step;
        let mid: u128 = max_qu / 2;
        let qu: u128 = round_div_u128(raw as u128, step);
        #[cfg_attr(verus_only, verifier::truncate)]
        let out = ((qu as i128) - (mid as i128)) as i64;
        out
    } else {
        let v: i128 = crate::dtype::int_raw_to_signed(dtype, raw) as i128;
        if v >= 0 {
            #[cfg_attr(verus_only, verifier::truncate)]
            let out = round_div_u128(v as u128, step) as i64;
            out
        } else {
            #[cfg_attr(verus_only, verifier::truncate)]
            let out = (-(round_div_u128((-v) as u128, step) as i128)) as i64;
            out
        }
    }
}

pub open spec fn int_quant_inverse_spec(dtype: Dtype, q: i64, int_step: u64) -> u64 {
    if int_step <= 1 {
        crate::dtype::int_signed_to_raw_spec(dtype, q)
    } else {
        let w = dtype.bit_width_spec();
        let step: nat = int_step as nat;
        if dtype.is_unsigned_int_spec() {
            let max_u: nat = dtype_max_u128_spec(w) as nat;
            let max_qu: nat = (max_u + (step / 2)) / step;
            let mid: nat = max_qu / 2;
            let sum: int = (q as int) + (mid as int);
            let qu: nat = if sum <= 0 {
                0nat
            } else if sum >= max_qu as int {
                max_qu
            } else {
                sum as nat
            };
            let prod: nat = qu * step;
            let clamped: nat = if prod > max_u { max_u } else { prod };
            clamped as u64
        } else {
            let half: int = dtype_half_u128_spec(w) as int;
            let min_s: int = -half;
            let max_s: int = half - 1;
            let prod: int = (q as int) * (int_step as int);
            let v: i64 = if prod < min_s {
                min_s as i64
            } else if prod > max_s {
                max_s as i64
            } else {
                prod as i64
            };
            crate::dtype::int_signed_to_raw_spec(dtype, v)
        }
    }
}

/// Pure-integer (zero FPU) inverse dequantization from signed `eff_width`-bit `q` back to raw LE bits.
///
/// Formally verified panic-free for ALL `q: i64`, `int_step: u64`, and exact lossless identity at `int_step <= 1`!
#[inline]
pub fn int_quant_inverse(dtype: Dtype, q: i64, int_step: u64) -> (res: u64)
    requires
        !dtype.is_float_spec(),
    ensures
        res == int_quant_inverse_spec(dtype, q, int_step),
        int_step <= 1 ==> res == crate::dtype::int_signed_to_raw_spec(dtype, q),
        (res & dtype.width_mask_spec()) == res,
{
    if int_step <= 1 {
        let res = crate::dtype::int_signed_to_raw(dtype, q);
        proof {
            let wm = dtype.width_mask_spec();
            let w = dtype.bit_width_spec();
            assert((res & wm) == res) by (bit_vector)
                requires (w == 8 && wm == 0xFFu64 && res <= 0xFFu64)
                      || (w == 16 && wm == 0xFFFFu64 && res <= 0xFFFFu64)
                      || (w == 32 && wm == 0xFFFF_FFFFu64 && res <= 0xFFFF_FFFFu64)
                      || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
        }
        return res;
    }
    let w = dtype.bit_width();
    let step: u128 = int_step as u128;
    if dtype.is_unsigned_int() {
        let max_u: u128 = dtype_max_u128(w);
        let max_qu: u128 = (max_u + (step / 2)) / step;
        let mid: u128 = max_qu / 2;
        proof {
            assert(max_qu <= max_u) by (nonlinear_arith)
                requires step >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                         max_qu == (max_u + (step / 2)) / (step as int);
        }
        let sum: i128 = (q as i128) + (mid as i128);
        let qu: u128 = if sum <= 0 {
            0u128
        } else if sum >= max_qu as i128 {
            max_qu
        } else {
            sum as u128
        };
        proof {
            assert(qu <= max_qu);
            assert(qu * step <= 0xFFFF_FFFF_FFFF_FFFFu128 * 0xFFFF_FFFF_FFFF_FFFFu128) by (nonlinear_arith)
                requires qu <= 0xFFFF_FFFF_FFFF_FFFFu128, step <= 0xFFFF_FFFF_FFFF_FFFFu128;
        }
        let prod = qu * step;
        let clamped = if prod > max_u { max_u } else { prod };
        let res = clamped as u64;
        proof {
            let wm = dtype.width_mask_spec();
            assert((res & wm) == res) by (bit_vector)
                requires (w == 8 && wm == 0xFFu64 && res <= 0xFFu64)
                      || (w == 16 && wm == 0xFFFFu64 && res <= 0xFFFFu64)
                      || (w == 32 && wm == 0xFFFF_FFFFu64 && res <= 0xFFFF_FFFFu64)
                      || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
        }
        res
    } else {
        let half: i128 = dtype_half_u128(w) as i128;
        let min_s: i128 = -half;
        let max_s: i128 = half - 1;
        let qi: i128 = q as i128;
        let si: i128 = int_step as i128;
        proof {
            assert(-0x8000_0000_0000_0000i128 <= qi && qi <= 0x7FFF_FFFF_FFFF_FFFFi128);
            assert(2i128 <= si && si <= 0xFFFF_FFFF_FFFF_FFFFi128);
            assert(-0x7FFF_FFFF_FFFF_FFFF_8000_0000_0000_0000i128 <= qi * si
                && qi * si <= 0x7FFF_FFFF_FFFF_FFFE_8000_0000_0000_0001i128) by (nonlinear_arith)
                requires -0x8000_0000_0000_0000i128 <= qi && qi <= 0x7FFF_FFFF_FFFF_FFFFi128,
                         2i128 <= si && si <= 0xFFFF_FFFF_FFFF_FFFFi128;
        }
        let prod = qi * si;
        let v: i64 = if prod < min_s {
            min_s as i64
        } else if prod > max_s {
            max_s as i64
        } else {
            prod as i64
        };
        let res = crate::dtype::int_signed_to_raw(dtype, v);
        proof {
            let wm = dtype.width_mask_spec();
            assert((res & wm) == res) by (bit_vector)
                requires (w == 8 && wm == 0xFFu64 && res <= 0xFFu64)
                      || (w == 16 && wm == 0xFFFFu64 && res <= 0xFFFFu64)
                      || (w == 32 && wm == 0xFFFF_FFFFu64 && res <= 0xFFFF_FFFFu64)
                      || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
        }
        res
    }
}

/// Lossless integer quantization identity proof (`int_step == 1`).
pub proof fn lemma_int_quant_lossless_roundtrip(dtype: Dtype, raw: u64)
    requires
        !dtype.is_float_spec(),
    ensures
        crate::dtype::int_signed_to_raw_spec(dtype, crate::dtype::int_raw_to_signed_spec(dtype, raw))
            == (raw & dtype.width_mask_spec()),
{
    crate::dtype::lemma_int_raw_signed_roundtrip(dtype, raw);
}

#[inline]
const fn mantissa_bits(dtype: Dtype) -> (m: u32)
    ensures
        dtype.is_float_spec() ==> (m == 7 || m == 10 || m == 23 || m == 52),
{
    match dtype {
        Dtype::F16 => 10,
        Dtype::BF16 => 7,
        Dtype::F32 => 23,
        Dtype::F64 => 52,
        _ => 0,
    }
}

#[inline]
const fn exp_bits(dtype: Dtype) -> (eb: u32)
    ensures
        dtype.is_float_spec() ==> (eb == 5 || eb == 8 || eb == 11),
{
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
///
/// Formally verified panic-free and overflow-free for ALL `raw: u64`, `keepbits: u32`, and dtypes!
#[inline]
pub fn bitround_raw(dtype: Dtype, raw: u64, keepbits: u32) -> u64 {
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    if keepbits >= m || !dtype.is_float() {
        return raw;
    }
    let w = dtype.bit_width();
    let exp_mask: u64 = if e_bits == 5 {
        0x1Fu64
    } else if e_bits == 8 {
        0xFFu64
    } else {
        0x7FFu64
    };
    let mag_mask: u64 = if w == 16 {
        0x7FFFu64
    } else if w == 32 {
        0x7FFF_FFFFu64
    } else {
        0x7FFF_FFFF_FFFF_FFFFu64
    };
    let mant_mask: u64 = if m == 7 {
        0x7Fu64
    } else if m == 10 {
        0x3FFu64
    } else if m == 23 {
        0x7F_FFFFu64
    } else {
        0x000F_FFFF_FFFF_FFFFu64
    };
    let exp: u64 = (raw >> m) & exp_mask;
    if exp == exp_mask || (raw & mag_mask) == 0 {
        return raw;
    }
    let drop: u32 = if exp == 0 {
        let mant: u64 = raw & mant_mask;
        if mant == 0 {
            return raw;
        }
        let top: u32 = 63 - u64_leading_zeros(mant);
        if top <= keepbits || top >= 64 {
            return raw;
        }
        top - keepbits
    } else {
        m - keepbits
    };
    let half: u64 = 1u64 << (drop - 1);
    let mask_low: u64 = (1u64 << drop).wrapping_sub(1);
    let mask: u64 = !mask_low;
    let lsb: u64 = (raw >> drop) & 1;
    let rounded: u64 = raw.wrapping_add(half.wrapping_sub(1).wrapping_add(lsb)) & mask;
    let rounded_exp: u64 = (rounded >> m) & exp_mask;
    if rounded_exp == exp_mask {
        let sign: u64 = raw & (1u64 << (w - 1));
        let max_mant: u64 = mant_mask & mask;
        return sign | ((exp_mask - 1) << m) | max_mant;
    }
    rounded
}

} // verus!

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
