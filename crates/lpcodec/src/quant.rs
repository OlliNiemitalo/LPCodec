//! Verified FPU-free integer (`int_step`) and floating-point (`bitround_raw`, dyadic `Absolute`)
//! accuracy bounds and quantizers for `LPCodecD`.

use crate::dtype::{Dtype, NodataValue, read_raw_element, write_raw_element};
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
    /// 100% bit-exact lossless (`decode_array(encode_array(x)) == Ok(x)`, including `-0.0` vs `+0.0`).
    Lossless,
    /// Value-exact lossless on all elements, canonicalizing non-nodata `-0.0` to `+0.0` on float dtypes.
    LosslessUnsignedZero,
    /// Uniform absolute maximum error `|x_hat - x| <= max_error` in stored array units.
    /// Supported on all 12 dtypes (`I8..U64`, `F16`, `BF16`, `F32`, `F64`).
    Absolute { max_error: f64 },
    /// Multiplicative / constant-SNR relative bound on floating-point arrays (`F16`/`BF16`/`F32`/`F64`):
    /// rounds mantissas to `keepbits` bits so `|x_hat - x| <= 2^(-keepbits - 1) * |x|` (`±0.0` sign preserved).
    Relative { keepbits: u32 },
    /// Multiplicative relative bound canonicalizing non-nodata `-0.0` to `+0.0`.
    RelativeUnsignedZero { keepbits: u32 },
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
    pub const fn lossless_unsigned_zero() -> Self {
        Self::LosslessUnsignedZero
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

    #[inline]
    pub const fn relative_keepbits_unsigned_zero(keepbits: u32) -> Self {
        Self::RelativeUnsignedZero { keepbits }
    }

    /// Derive the minimum `keepbits` (`0..=52`, or `Tolerance::Lossless` when stricter than
    /// `1 / (2^53 + 1)`) guaranteeing `|x_hat - x| / |x| <= max_rel_error` under IEEE 754
    /// round-to-nearest-even, using the exact worst-case bound `eps_max(p) = 1 / (2^(p + 1) + 1)`
    /// (e.g. `1/3` at `p = 0`, `1/5` at `p = 1`, `1/9` at `p = 2`).
    ///
    /// Uses exact dyadic `u128` comparison on `max_rel_error.to_bits()` (zero `log2` rounding
    /// inaccuracy), so thresholds just below `1 / (2^(p + 1) + 1)` (such as `0.19999999999999998`
    /// or `1.0_f64 / 3.0_f64`) strictly step up to `p + 1`.
    #[inline]
    pub fn relative_max_error(max_rel_error: f64) -> Self {
        if !(max_rel_error > 0.0) || !max_rel_error.is_finite() {
            return Self::Lossless;
        }
        // Exact mathematical value of positive finite `f64` is `sig * 2^(sh - 1074)`.
        let bits = max_rel_error.to_bits();
        let exp = ((bits >> 52) & 0x7FF) as u32;
        let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
        let (sig, sh): (u128, u32) = if exp == 0 {
            (mant as u128, 0)
        } else {
            (((1u64 << 52) | mant) as u128, exp - 1)
        };
        if sh >= 1074 {
            return Self::Relative { keepbits: 0 };
        }
        let need: u32 = 1074 - sh;
        if need >= 128 {
            return Self::Lossless;
        }
        let lhs: u128 = 1u128 << need;
        let mut p: u32 = 0;
        while p <= 52 {
            // Check exact rational `1 / (2^(p + 1) + 1) <= sig * 2^(sh - 1074)`
            // `<=> 2^need <= sig * (2^(p + 1) + 1)` (`sig < 2^53`, `2^(p+1)+1 <= 2^53+1`, fits `u128`).
            let denom: u128 = (1u128 << (p + 1)) + 1;
            if sig * denom >= lhs {
                return Self::Relative { keepbits: p };
            }
            p += 1;
        }
        Self::Lossless
    }

    /// Derive the minimum `keepbits` (`0..=52`, or `Tolerance::Lossless`) guaranteeing
    /// `|10 * log10(x_hat / x)| <= max_db_error` for BOTH upward and downward rounding
    /// (e.g., lidar/SAR).
    ///
    /// Because downward rounding (`1 - eps_max(p)`) produces a strictly larger dB magnitude than
    /// upward rounding (`1 + eps_max(p)`), the exact worst-case dB error at `keepbits = p` is
    /// `-10 * log10(1 - 1 / (2^(p + 1) + 1)) = 10 * log10(1 + 2^(-p - 1))`
    /// (`1.7609 dB` at `p = 0`, `0.9691 dB` at `p = 1`, `0.5115 dB` at `p = 2`, `0.2633 dB` at `p = 3`).
    #[inline]
    pub fn relative_db(max_db_error: f64) -> Self {
        if !(max_db_error > 0.0) || !max_db_error.is_finite() {
            return Self::Lossless;
        }
        let mut p: u32 = 0;
        while p <= 52 {
            // Exact `2^(-p - 1)` in IEEE-754 `f64` for `p in 0..=52`.
            let u = f64::from_bits(((1022 - p) as u64) << 52);
            let db_p = 10.0 * u.ln_1p() / std::f64::consts::LN_10;
            // Conservative 8-ULP upward margin absorbs any `libm` `ln_1p` / multiply / divide rounding.
            let mut db_upper = db_p;
            let mut step = 0;
            while step < 8 {
                db_upper = db_upper.next_up();
                step += 1;
            }
            if db_upper <= max_db_error {
                return Self::Relative { keepbits: p };
            }
            p += 1;
        }
        Self::Lossless
    }
}

verus! {

#[cfg_attr(verus_only, verifier::external_type_specification)]
#[allow(dead_code)]
pub struct ExTolerance(Tolerance);

/// Minimal 1-instruction bit-reinterpretation (`f64::to_bits`, zero FPU arithmetic) matching
/// `vstd::float::FloatBitsProperties::to_bits_spec`.
#[cfg_attr(verus_only, verifier::external_body)]
#[inline]
pub(crate) fn f64_to_bits_exec(x: f64) -> (bits: u64)
    ensures
        bits == vstd::float::FloatBitsProperties::to_bits_spec(&x),
{
    x.to_bits()
}

/// Pure-integer validity predicate for `Tolerance::Absolute { max_error }`:
/// `max_error` is finite (neither `NaN` nor `±Inf`) and `>= 0.0` (accepting `+0.0` and `-0.0`,
/// rejecting all negative non-zero `f64` values).
pub open spec fn abs_tol_is_valid_f64_spec(x: f64) -> bool {
    let abs_b = vstd::float::FloatBitsProperties::to_bits_abs_spec(&x);
    let neg = vstd::float::FloatBitsProperties::is_sign_negative_spec(&x);
    abs_b < 0x7ff0_0000_0000_0000u64 && (!neg || abs_b == 0u64)
}

/// Pure-integer validity predicate for an integer quantization step `int_step` on `dtype`:
/// `1 <= int_step <= dtype.width_mask_spec()`, and on unsigned integer dtypes with `int_step >= 2`,
/// `max_qu = floor((max_u + floor(int_step / 2)) / int_step)` is NOT a Mersenne number `2^b - 1`
/// (ensuring `qu - floor(max_qu / 2)` fits strictly inside `eff_width = ubd(max_qu)` signed bits
/// while preserving `LPCodecD`'s `floor(max_qu / 2)` wire centering).
#[verifier::opaque]
pub open spec fn int_step_valid_for_dtype_spec(dtype: Dtype, int_step: u64) -> bool {
    !dtype.is_float_spec()
        && 1u64 <= int_step
        && int_step <= dtype.width_mask_spec()
        && (if dtype.is_unsigned_int_spec() && int_step >= 2u64 {
            let max_u: nat = dtype_max_u128_spec(dtype.bit_width_spec()) as nat;
            let step: nat = int_step as nat;
            let max_qu: nat = (max_u + (step / 2)) / step;
            let q0: u64 = max_qu as u64;
            (add(q0, 1u64) & q0) != 0u64
        } else {
            true
        })
}

#[verifier::opaque]
pub open spec fn sanitize_unsigned_int_step_spec(dtype: Dtype, step0: u64) -> u64 {
    if !dtype.is_unsigned_int_spec() || step0 <= 1u64 {
        step0
    } else {
        let max_u: nat = dtype_max_u128_spec(dtype.bit_width_spec()) as nat;
        let s0: nat = step0 as nat;
        let max_qu0: nat = (max_u + (s0 / 2)) / s0;
        let q0: u64 = max_qu0 as u64;
        if (add(q0, 1u64) & q0) != 0u64 {
            step0
        } else {
            let mp1: nat = (q0 as nat) + 1;
            if mp1 > max_u {
                1u64
            } else {
                let denom: nat = (2 * mp1 - 1) as nat;
                let k0: u64 = step0 / 2;
                let k1_raw: u64 = (((max_u - mp1) as nat) / denom) as u64;
                let k1: u64 = if k1_raw > k0 { k0 } else { k1_raw };
                let step1: u64 = add(mul(k1, 2u64), 1u64);
                if step1 <= 1u64 {
                    1u64
                } else {
                    let s1: nat = step1 as nat;
                    let max_qu1: nat = (max_u + (s1 / 2)) / s1;
                    let q1: u64 = max_qu1 as u64;
                    if (add(q1, 1u64) & q1) != 0u64 {
                        step1
                    } else {
                        1u64
                    }
                }
            }
        }
    }
}

#[inline]
fn sanitize_unsigned_int_step(dtype: Dtype, step0: u64) -> (res: u64)
    requires
        !dtype.is_float_spec(),
        1u64 <= step0 && step0 <= dtype.width_mask_spec(),
    ensures
        res == sanitize_unsigned_int_step_spec(dtype, step0),
        int_step_valid_for_dtype_spec(dtype, res),
        (res / 2) <= (step0 / 2),
{
    proof {
        reveal(int_step_valid_for_dtype_spec);
        reveal(sanitize_unsigned_int_step_spec);
    }
    if !dtype.is_unsigned_int() || step0 <= 1 {
        return step0;
    }
    let w = dtype.bit_width();
    let max_u: u128 = dtype_max_u128(w);
    let max_step: u64 = dtype.width_mask();
    let s0: u128 = step0 as u128;
    let max_qu0: u128 = (max_u + (s0 / 2)) / s0;
    proof {
        assert(max_qu0 <= max_u / 2 + 1) by (nonlinear_arith)
            requires s0 >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                     max_qu0 == (max_u + (s0 / 2)) / (s0 as int);
        assert(max_qu0 <= 0x8000_0000_0000_0000u128);
    }
    let q0: u64 = max_qu0 as u64;
    let q0_p1: u64 = q0 + 1;
    proof {
        assert(q0 <= 0x8000_0000_0000_0000u64 ==> q0 + 1u64 == add(q0, 1u64)) by (bit_vector);
    }
    if (q0_p1 & q0) != 0 {
        return step0;
    }
    let mp1: u128 = (q0 as u128) + 1;
    if mp1 > max_u {
        return 1;
    }
    proof {
        assert(mp1 >= 1u128 && 2u128 * mp1 - 1u128 >= 1u128
            && 2u128 * mp1 - 1u128 <= 2u128 * max_u) by (nonlinear_arith)
            requires 1u128 <= mp1 && mp1 <= max_u, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128;
    }
    let denom: u128 = 2 * mp1 - 1;
    let k1_u128: u128 = (max_u - mp1) / denom;
    proof {
        assert(k1_u128 <= max_u) by (nonlinear_arith)
            requires denom >= 1, mp1 <= max_u, k1_u128 == (max_u - mp1) / (denom as int);
    }
    let k0: u64 = step0 / 2;
    let k1_raw: u64 = k1_u128 as u64;
    let k1: u64 = if k1_raw > k0 { k0 } else { k1_raw };
    proof {
        assert(k1 <= k0 && step0 <= max_step && k0 == step0 / 2u64
            && (max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64)
            ==> k1 <= 0x7FFF_FFFF_FFFF_FFFFu64
                && 2u64 * k1 + 1u64 == add(mul(k1, 2u64), 1u64)
                && 1u64 <= add(mul(k1, 2u64), 1u64)
                && add(mul(k1, 2u64), 1u64) <= max_step
                && add(mul(k1, 2u64), 1u64) / 2u64 == k1)
            by (bit_vector);
    }
    let step1: u64 = 2 * k1 + 1;
    if step1 <= 1 {
        return 1;
    }
    let s1: u128 = step1 as u128;
    let max_qu1: u128 = (max_u + (s1 / 2)) / s1;
    proof {
        assert(max_qu1 <= max_u / 2 + 1) by (nonlinear_arith)
            requires s1 >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                     max_qu1 == (max_u + (s1 / 2)) / (s1 as int);
        assert(max_qu1 <= 0x8000_0000_0000_0000u128);
    }
    let q1: u64 = max_qu1 as u64;
    let q1_p1: u64 = q1 + 1;
    proof {
        assert(q1 <= 0x8000_0000_0000_0000u64 ==> q1 + 1u64 == add(q1, 1u64)) by (bit_vector);
    }
    if (q1_p1 & q1) != 0 {
        step1
    } else {
        1
    }
}

/// Pure-integer specification computing the largest valid odd quantization step `q_step >= 1`
/// (capped at `dtype.width_mask_spec()`, and stepping past Mersenne `max_qu == 2^b - 1` on unsigned
/// dtypes so `LPCodecD`'s `floor(max_qu / 2)` wire centering never overflows `eff_width`) such that
/// `floor(q_step / 2) <= floor(val(clean_bits))` for a finite non-negative `f64` `clean_bits`.
#[verifier::opaque]
pub open spec fn int_step_from_f64_bits_spec(clean_bits: u64, dtype: Dtype) -> u64 {
    let exp: u64 = (clean_bits >> 52u32) & 0x7FFu64;
    let mant: u64 = clean_bits & 0x000F_FFFF_FFFF_FFFFu64;
    let max_step: u64 = dtype.width_mask_spec();
    let max_k: u64 = max_step >> 1u32;
    let step0: u64 = if exp < 1023u64 || exp >= 0x7FFu64 || (clean_bits >> 63u32) != 0u64 {
        1u64
    } else if exp >= 1086u64 {
        max_step
    } else {
        let e: u32 = sub(exp, 1023u64) as u32;
        let sig: u64 = 0x0010_0000_0000_0000u64 | mant;
        let k: u64 = if e <= 52u32 {
            sig >> sub(52u32, e)
        } else {
            sig << sub(e, 52u32)
        };
        let kc: u64 = if k > max_k { max_k } else { k };
        add(mul(kc, 2u64), 1u64)
    };
    sanitize_unsigned_int_step_spec(dtype, step0)
}

/// Verified FPU-free computation of `int_step_from_f64_bits_spec(clean_bits, dtype)`.
#[inline]
pub(crate) fn int_step_from_f64_bits(clean_bits: u64, dtype: Dtype) -> (step: u64)
    requires
        !dtype.is_float_spec(),
    ensures
        step == int_step_from_f64_bits_spec(clean_bits, dtype),
        int_step_valid_for_dtype_spec(dtype, step),
        1u64 <= step && step <= dtype.width_mask_spec(),
{
    proof {
        reveal(int_step_from_f64_bits_spec);
        reveal(int_step_valid_for_dtype_spec);
    }
    let exp: u64 = (clean_bits >> 52) & 0x7FFu64;
    let mant: u64 = clean_bits & 0x000F_FFFF_FFFF_FFFFu64;
    let max_step: u64 = dtype.width_mask();
    let max_k: u64 = max_step >> 1;
    let step0: u64 = if exp < 1023 || exp >= 0x7FF || (clean_bits >> 63) != 0 {
        proof {
            let wm = dtype.width_mask_spec();
            assert(1u64 <= wm) by (bit_vector)
                requires wm == 0xFFu64 || wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
        }
        1
    } else if exp >= 1086 {
        proof {
            let wm = dtype.width_mask_spec();
            assert(1u64 <= wm) by (bit_vector)
                requires wm == 0xFFu64 || wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
        }
        max_step
    } else {
        let e: u32 = (exp - 1023) as u32;
        let sig: u64 = 0x0010_0000_0000_0000u64 | mant;
        let k: u64 = if e <= 52 {
            sig >> (52 - e)
        } else {
            sig << (e - 52)
        };
        let kc: u64 = if k > max_k { max_k } else { k };
        proof {
            assert(kc <= max_k && max_k == (max_step >> 1u32)
                && (max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64)
                ==> kc <= 0x7FFF_FFFF_FFFF_FFFFu64
                    && 2u64 * kc + 1u64 == add(mul(kc, 2u64), 1u64)
                    && 1u64 <= add(mul(kc, 2u64), 1u64)
                    && add(mul(kc, 2u64), 1u64) <= max_step)
                by (bit_vector);
        }
        2 * kc + 1
    };
    sanitize_unsigned_int_step(dtype, step0)
}

impl Tolerance {
    /// Largest valid odd integer quantization step `q_step >= 1` (capped at `dtype.width_mask()`,
    /// and returns `1` for floating-point `dtype` or invalid `max_error`) guaranteeing
    /// `|round_div(v, q_step) * q_step - v| <= floor(q_step / 2) <= max_error`.
    #[inline]
    pub fn int_step_for_max_error(max_error: f64, dtype: Dtype) -> (step: u64)
        ensures
            1u64 <= step && step <= dtype.width_mask_spec(),
            !dtype.is_float_spec() ==> int_step_valid_for_dtype_spec(dtype, step),
            (!dtype.is_float_spec() && abs_tol_is_valid_f64_spec(max_error)) ==>
                step == int_step_from_f64_bits_spec(
                    vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error),
                    dtype,
                ),
            (dtype.is_float_spec() || !abs_tol_is_valid_f64_spec(max_error)) ==> step == 1u64,
    {
        if dtype.is_float() {
            proof {
                let wm = dtype.width_mask_spec();
                assert(1u64 <= wm) by (bit_vector)
                    requires wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
            }
            return 1;
        }
        let bits = f64_to_bits_exec(max_error);
        let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFFu64;
        let neg = (bits >> 63) != 0;
        proof {
            assert((bits & 0x7FFF_FFFF_FFFF_FFFFu64)
                == (if bits >= 0x8000_0000_0000_0000u64 { sub(bits, 0x8000_0000_0000_0000u64) } else { bits })
                && ((bits >> 63u32) != 0u64) == (bits >= 0x8000_0000_0000_0000u64))
                by (bit_vector);
        }
        if abs_b >= 0x7FF0_0000_0000_0000u64 || (neg && abs_b != 0) {
            proof {
                reveal(int_step_valid_for_dtype_spec);
                let wm = dtype.width_mask_spec();
                assert(1u64 <= wm) by (bit_vector)
                    requires wm == 0xFFu64 || wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
            }
            1
        } else {
            int_step_from_f64_bits(abs_b, dtype)
        }
    }
}

#[inline]
fn u64_leading_zeros(n: u64) -> (lz: u32)
    ensures
        n == 0 ==> lz == 64,
        n > 0 ==> (
            lz < 64
            && (1u64 << ((63 - lz) as u32)) <= n
            && (lz == 0 || n < (1u64 << ((64 - lz) as u32)))
            && (64 - lz) == crate::subexp::unsigned_bit_depth_spec(n)
        ),
{
    let lz = n.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u64_leading_zeros(n);
        if n > 0 {
            assert(lz < 64u32
                && ((n >> sub(63u64, lz as u64)) & 1u64) != 0u64
                && (n >> sub(64u64, lz as u64)) == 0u64
                ==> (1u64 << sub(63u32, lz)) <= n
                    && (lz == 0u32 || n < (1u64 << sub(64u32, lz))))
                by (bit_vector);
            let d = crate::subexp::unsigned_bit_depth_spec(n);
            crate::subexp::lemma_unsigned_bit_depth_bounds(n);
            vstd::arithmetic::power2::lemma2_to64();
            vstd::arithmetic::power2::lemma2_to64_rest();
            crate::bitstream::lemma_pow2_eq_u64_shift((63 - lz) as u32);
            if lz > 0 {
                crate::bitstream::lemma_pow2_eq_u64_shift((64 - lz) as u32);
            }
            let b: u32 = (64 - lz) as u32;
            assert(1 <= b && b <= 64);
            assert(vstd::arithmetic::power2::pow2((b - 1) as nat) <= n as nat);
            assert((n as nat) < vstd::arithmetic::power2::pow2(b as nat)) by {
                if lz == 0 {
                    assert(b == 64);
                    assert(vstd::arithmetic::power2::pow2(64) == 0x1_0000_0000_0000_0000nat);
                }
            };
            if d < b {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(d as nat, (b - 1) as nat);
                if d == b - 1 {
                    assert(false);
                }
                assert(false);
            }
            if b < d {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(b as nat, (d - 1) as nat);
                if b == d - 1 {
                    assert(false);
                }
                assert(false);
            }
            assert(b == d);
        }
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
pub(crate) fn int_quant_eff_width(dtype: Dtype, int_step: u64) -> (res: u32)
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

/// Pure-integer round-to-nearest-even division spec for `nat` (`step >= 1`).
pub open spec fn round_div_nat_spec(n: nat, step: nat) -> nat {
    let q = n / step;
    let r = n % step;
    if r * 2 > step || (r * 2 == step && (q % 2) == 1) {
        q + 1
    } else {
        q
    }
}

proof fn lemma_round_div_nat_error(n: nat, step: nat)
    requires
        step >= 1,
    ensures
        ({
            let q = round_div_nat_spec(n, step);
            let err: int = (q * step) as int - (n as int);
            -((step / 2) as int) <= err && err <= (step / 2) as int
                && q <= (n + step / 2) / step
        }),
{
    let q0 = n / step;
    let r = n % step;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, step as int);
    assert(n == q0 * step + r && r < step) by (nonlinear_arith)
        requires n as int == (step as int) * (q0 as int) + (r as int), step >= 1, r == n % step;
    let half = step / 2;
    assert(2 * half <= step && step <= 2 * half + 1) by (nonlinear_arith)
        requires step >= 1, half == step / 2;
    let q = round_div_nat_spec(n, step);
    if r * 2 > step || (r * 2 == step && (q0 % 2) == 1) {
        assert(q == q0 + 1);
        assert(r * 2 >= step);
        assert(r >= step - half) by (nonlinear_arith)
            requires r * 2 >= step, 2 * half <= step, step <= 2 * half + 1;
        assert(q * step - n == step - r) by (nonlinear_arith)
            requires q == q0 + 1, n == q0 * step + r;
        assert(step - r <= half) by (nonlinear_arith)
            requires r >= step - half;
        // Also q <= (n + half) / step because n + half >= q0 * step + (step - half) + half = (q0 + 1) * step!
        assert(n + half >= (q0 + 1) * step) by (nonlinear_arith)
            requires n == q0 * step + r, r >= step - half;
        assert((n + half) / step >= q0 + 1) by (nonlinear_arith)
            requires step >= 1, n + half >= (q0 + 1) * step;
    } else {
        assert(q == q0);
        assert(r * 2 <= step);
        assert(r <= half) by (nonlinear_arith)
            requires r * 2 <= step, 2 * half <= step, step <= 2 * half + 1;
        assert((n as int) - (q * step) as int == r as int) by (nonlinear_arith)
            requires q == q0, n == q0 * step + r;
        assert(n + half >= q0 * step) by (nonlinear_arith)
            requires n == q0 * step + r;
        assert((n + half) / step >= q0) by (nonlinear_arith)
            requires step >= 1, n + half >= q0 * step;
    }
}

/// Exact mathematical integer value of raw bits for an integer dtype (`!dtype.is_float_spec()`).
pub open spec fn int_raw_math_val_spec(dtype: Dtype, raw: u64) -> int {
    if dtype.is_unsigned_int_spec() {
        (raw & dtype.width_mask_spec()) as int
    } else {
        crate::dtype::int_raw_to_signed_spec(dtype, raw) as int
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
        res as nat == round_div_nat_spec(n as nat, step as nat),
{
    let q = n / step;
    let r = n % step;
    let twice_r = r * 2;
    proof {
        assert(((q & 1u128) == 1u128) <==> ((q as nat) % 2 == 1)) by (bit_vector);
    }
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

pub open spec fn int_quant_forward_spec(dtype: Dtype, raw: u64, int_step: u64) -> i64 {
    if int_step <= 1 {
        crate::dtype::int_raw_to_signed_spec(dtype, raw)
    } else {
        let w = dtype.bit_width_spec();
        let step: nat = int_step as nat;
        if dtype.is_unsigned_int_spec() {
            let max_u: nat = dtype_max_u128_spec(w) as nat;
            let max_qu: nat = (max_u + (step / 2)) / step;
            let mid: nat = max_qu / 2;
            let qu: nat = round_div_nat_spec(raw as nat, step);
            ((qu as int) - (mid as int)) as i64
        } else {
            let v: int = crate::dtype::int_raw_to_signed_spec(dtype, raw) as int;
            if v >= 0 {
                (round_div_nat_spec(v as nat, step) as int) as i64
            } else {
                (-(round_div_nat_spec((-v) as nat, step) as int)) as i64
            }
        }
    }
}

/// Pure-integer forward quantization of one integer element into signed `eff_width`-bit space.
#[inline]
pub(crate) fn int_quant_forward(dtype: Dtype, raw: u64, int_step: u64) -> (res: i64)
    requires
        !dtype.is_float_spec(),
    ensures
        res == int_quant_forward_spec(dtype, raw, int_step),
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
        proof {
            assert(max_qu <= max_u) by (nonlinear_arith)
                requires step >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                         max_qu == (max_u + (step / 2)) / (step as int);
        }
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
pub(crate) fn int_quant_inverse(dtype: Dtype, q: i64, int_step: u64) -> (res: u64)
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
        proof {
            assert(max_qu <= max_u) by (nonlinear_arith)
                requires step >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFu128,
                         max_qu == (max_u + (step / 2)) / (step as int);
        }
        let mid: u128 = max_qu / 2;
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

proof fn lemma_range_implies_in_signed_width(q: i64, width: u32)
    requires
        1 <= width <= 64,
        width < 64 ==> (-(vstd::arithmetic::power2::pow2((width - 1) as nat) as int) <= q as int
            && (q as int) < (vstd::arithmetic::power2::pow2((width - 1) as nat) as int)),
    ensures
        crate::subexp::in_signed_width(q, width),
{
    if width < 64 {
        vstd::arithmetic::power2::lemma2_to64();
        let shift: u32 = (64 - width) as u32;
        let lim: u64 = 1u64 << ((width - 1) as u32);
        crate::bitstream::lemma_pow2_eq_u64_shift((width - 1) as u32);
        let lim_i: i64 = lim as i64;
        assert(lim_i >= 1i64 && (lim_i as int) == (lim as int)) by (bit_vector)
            requires 1 <= width < 64, lim == (1u64 << ((width - 1) as u32)), lim_i == lim as i64;
        let neg_lim: i64 = (0 - lim_i) as i64;
        assert((((q as u64) << shift) as i64) >> shift == q) by (bit_vector)
            requires 1 <= width < 64, shift == 64u32 - width,
                     lim == (1u64 << ((width - 1) as u32)),
                     lim_i == lim as i64,
                     neg_lim == sub(0i64, lim_i),
                     neg_lim <= q && q < lim_i;
    } else {
        assert(((q as u64) as i64) == q) by (bit_vector);
        assert(crate::subexp::sign_extend_spec(q as u64, 64) == q);
    }
}

proof fn lemma_int_raw_math_val_signed_range(dtype: Dtype, raw: u64)
    requires
        !dtype.is_float_spec(),
        !dtype.is_unsigned_int_spec(),
    ensures
        -(dtype_half_u128_spec(dtype.bit_width_spec()) as int)
            <= crate::dtype::int_raw_to_signed_spec(dtype, raw) as int,
        (crate::dtype::int_raw_to_signed_spec(dtype, raw) as int)
            <= (dtype_half_u128_spec(dtype.bit_width_spec()) as int) - 1,
{
    match dtype {
        Dtype::I8 => {
            assert(-128i64 <= ((raw as u8) as i8 as i64) && ((raw as u8) as i8 as i64) <= 127i64) by (bit_vector);
        }
        Dtype::I16 => {
            assert(-32768i64 <= ((raw as u16) as i16 as i64) && ((raw as u16) as i16 as i64) <= 32767i64) by (bit_vector);
        }
        Dtype::I32 => {
            assert(-2147483648i64 <= ((raw as u32) as i32 as i64) && ((raw as u32) as i32 as i64) <= 2147483647i64) by (bit_vector);
        }
        Dtype::I64 => {}
        _ => {}
    }
}

proof fn lemma_int_signed_roundtrip_in_range(dtype: Dtype, v: i64)
    requires
        !dtype.is_float_spec(),
        !dtype.is_unsigned_int_spec(),
        -(dtype_half_u128_spec(dtype.bit_width_spec()) as int) <= v as int,
        (v as int) <= (dtype_half_u128_spec(dtype.bit_width_spec()) as int) - 1,
    ensures
        crate::dtype::int_raw_to_signed_spec(dtype, crate::dtype::int_signed_to_raw_spec(dtype, v)) == v,
{
    match dtype {
        Dtype::I8 => {
            assert((((v as i8) as u8 as u64) as u8) as i8 as i64 == v) by (bit_vector)
                requires -128i64 <= v && v <= 127i64;
        }
        Dtype::I16 => {
            assert((((v as i16) as u16 as u64) as u16) as i16 as i64 == v) by (bit_vector)
                requires -32768i64 <= v && v <= 32767i64;
        }
        Dtype::I32 => {
            assert((((v as i32) as u32 as u64) as u32) as i32 as i64 == v) by (bit_vector)
                requires -2147483648i64 <= v && v <= 2147483647i64;
        }
        Dtype::I64 => {
            assert((v as u64) as i64 == v) by (bit_vector);
        }
        _ => {}
    }
}

/// **THEOREM (Verified Integer `int_step` Quantization Accuracy & Width Fit)**:
/// For ALL 8 integer dtypes (`I8..U64`), ALL width-masked raw elements `raw`, and ALL valid steps
/// satisfying `int_step_valid_for_dtype_spec(dtype, int_step)`:
/// 1. `int_quant_forward(dtype, raw, int_step)` fits strictly in `in_signed_width(_, int_quant_eff_width(dtype, int_step))`
///    under `LPCodecD`'s `mid = floor(max_qu / 2)` wire centering (zero two's-complement wrap-around).
/// 2. `|val(int_quant_inverse(dtype, forward(raw), int_step)) - val(raw)| <= int_step / 2`.
/// 3. Exact preservation of `0 -> 0`.
pub proof fn lemma_int_quant_props(dtype: Dtype, raw: u64, int_step: u64)
    requires
        int_step_valid_for_dtype_spec(dtype, int_step),
        (raw & dtype.width_mask_spec()) == raw,
    ensures
        ({
            let eff_w = int_quant_eff_width_spec(dtype, int_step);
            let q = int_quant_forward_spec(dtype, raw, int_step);
            let r_hat = int_quant_inverse_spec(dtype, q, int_step);
            let v0 = int_raw_math_val_spec(dtype, raw);
            let v1 = int_raw_math_val_spec(dtype, r_hat);
            1 <= eff_w <= dtype.bit_width_spec()
            && crate::subexp::in_signed_width(q, eff_w)
            && (r_hat & dtype.width_mask_spec()) == r_hat
            && -((int_step / 2) as int) <= v1 - v0 && v1 - v0 <= ((int_step / 2) as int)
            && (raw == 0u64 ==> r_hat == 0u64)
        }),
{
    reveal(int_step_valid_for_dtype_spec);
    let w = dtype.bit_width_spec();
    let eff_w = int_quant_eff_width_spec(dtype, int_step);
    let q = int_quant_forward_spec(dtype, raw, int_step);
    let r_hat = int_quant_inverse_spec(dtype, q, int_step);
    if int_step <= 1 {
        crate::dtype::lemma_int_raw_signed_roundtrip(dtype, raw);
        assert(r_hat == raw);
        return;
    }
    let step: nat = int_step as nat;
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    if dtype.is_unsigned_int_spec() {
        let max_u: nat = dtype_max_u128_spec(w) as nat;
        let wm = dtype.width_mask_spec();
        assert(raw <= wm) by (bit_vector)
            requires (raw & wm) == raw;
        assert((raw as nat) <= max_u);
        let max_qu: nat = (max_u + (step / 2)) / step;
        let mid: nat = max_qu / 2;
        let qu: nat = round_div_nat_spec(raw as nat, step);
        lemma_round_div_nat_error(raw as nat, step);
        assert(qu <= max_qu) by (nonlinear_arith)
            requires qu <= ((raw as nat) + (step / 2)) / step,
                     (raw as nat) <= max_u,
                     max_qu == (max_u + (step / 2)) / step,
                     step >= 2;
        assert(max_qu <= max_u / 2 + 1) by (nonlinear_arith)
            requires step >= 2, max_u <= 0xFFFF_FFFF_FFFF_FFFFnat,
                     max_qu == (max_u + (step / 2)) / step;
        assert(max_qu < vstd::arithmetic::power2::pow2(w as nat)) by (nonlinear_arith)
            requires max_qu <= max_u / 2 + 1,
                     (w == 8 && max_u == 0xFFnat && vstd::arithmetic::power2::pow2(8) == 256)
                     || (w == 16 && max_u == 0xFFFFnat && vstd::arithmetic::power2::pow2(16) == 65536)
                     || (w == 32 && max_u == 0xFFFF_FFFFnat && vstd::arithmetic::power2::pow2(32) == 0x1_0000_0000nat)
                     || (w == 64 && max_u == 0xFFFF_FFFF_FFFF_FFFFnat && vstd::arithmetic::power2::pow2(64) == 0x1_0000_0000_0000_0000nat);
        if max_qu == 0 {
            assert(eff_w == 1u32);
            assert(mid == 0nat && qu == 0nat && q == 0i64);
            lemma_range_implies_in_signed_width(q, eff_w);
        } else {
            let q0: u64 = max_qu as u64;
            let d = crate::subexp::unsigned_bit_depth_spec(q0);
            crate::subexp::lemma_unsigned_bit_depth_bounds(q0);
            assert(1 <= d);
            assert(d <= w) by {
                if d > w {
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases(w as nat, (d - 1) as nat);
                    assert(false);
                }
            };
            assert(eff_w == d);
            assert(max_qu <= 0x8000_0000_0000_0000nat) by (nonlinear_arith)
                requires max_qu <= max_u / 2 + 1, max_u <= 0xFFFF_FFFF_FFFF_FFFFnat;
            assert(mid <= 0x4000_0000_0000_0000nat && (max_qu as int) - (mid as int) <= 0x4000_0000_0000_0001int) by (nonlinear_arith)
                requires max_qu <= 0x8000_0000_0000_0000nat, mid == max_qu / 2;
            assert(-(mid as int) <= (qu as int) - (mid as int)
                && (qu as int) - (mid as int) <= (max_qu as int) - (mid as int));
            assert((q as int) == (qu as int) - (mid as int));
            if d < 64 {
                vstd::arithmetic::power2::lemma_pow2_unfold(d as nat);
                crate::bitstream::lemma_pow2_eq_u64_shift(d);
                let half_p = vstd::arithmetic::power2::pow2((d - 1) as nat);
                let pd = vstd::arithmetic::power2::pow2(d as nat);
                assert(pd == (1u64 << d) as nat && pd == 2 * half_p);
                assert(q0 as nat == max_qu);
                // Because `(add(q0, 1) & q0) != 0`, `q0` cannot be `2^d - 1`:
                if max_qu + 1 == pd {
                    let sh_d: u64 = 1u64 << d;
                    assert(q0 == sub(sh_d, 1u64)) by {
                        assert(sh_d >= 1u64 && (sub(sh_d, 1u64) as nat) == (sh_d as nat) - 1) by (bit_vector)
                            requires 1 <= d < 64, sh_d == (1u64 << d);
                    };
                    assert((add(q0, 1u64) & q0) == 0u64) by (bit_vector)
                        requires 1 <= d < 64, q0 == sub(1u64 << d, 1u64);
                    assert(false);
                }
                assert(max_qu + 2 <= 2 * half_p) by (nonlinear_arith)
                    requires max_qu < pd, max_qu + 1 != pd, pd == 2 * half_p;
                assert(mid < half_p && (max_qu as int) - (mid as int) < half_p as int) by (nonlinear_arith)
                    requires max_qu + 2 <= 2 * half_p, mid == max_qu / 2;
                lemma_range_implies_in_signed_width(q, eff_w);
            } else {
                lemma_range_implies_in_signed_width(q, eff_w);
            }
        }
        assert((q as int) + (mid as int) == qu as int);
        let prod: nat = qu * step;
        let clamped: nat = if prod > max_u { max_u } else { prod };
        assert(r_hat == clamped as u64);
        assert((r_hat & wm) == r_hat) by (bit_vector)
            requires r_hat <= wm,
                     wm == 0xFFu64 || wm == 0xFFFFu64 || wm == 0xFFFF_FFFFu64 || wm == 0xFFFF_FFFF_FFFF_FFFFu64;
        assert(int_raw_math_val_spec(dtype, r_hat) == clamped as int);
        assert(int_raw_math_val_spec(dtype, raw) == raw as int);
        if raw == 0u64 {
            assert(0nat / step == 0nat && 0nat % step == 0nat) by (nonlinear_arith) requires step >= 2;
            assert(qu == 0nat && prod == 0nat && clamped == 0nat && r_hat == 0u64);
        }
    } else {
        let half: nat = dtype_half_u128_spec(w) as nat;
        let v: int = crate::dtype::int_raw_to_signed_spec(dtype, raw) as int;
        lemma_int_raw_math_val_signed_range(dtype, raw);
        let max_abs_q: nat = (half + (step / 2)) / step;
        let pos_max: nat = (((half - 1) as nat) + (step / 2)) / step;
        assert(max_abs_q <= half / 2 + 1 && pos_max <= half / 2 + 1) by (nonlinear_arith)
            requires step >= 2, half >= 0x80nat,
                     max_abs_q == (half + (step / 2)) / step,
                     pos_max == (((half - 1) as nat) + (step / 2)) / step;
        assert(pos_max <= max_abs_q) by (nonlinear_arith)
            requires step >= 2, half >= 0x80nat,
                     max_abs_q == (half + (step / 2)) / step,
                     pos_max == (((half - 1) as nat) + (step / 2)) / step;
        let abs_v: nat = if v >= 0 { v as nat } else { (-v) as nat };
        let aq: nat = round_div_nat_spec(abs_v, step);
        lemma_round_div_nat_error(abs_v, step);
        assert(aq <= max_abs_q) by (nonlinear_arith)
            requires aq <= (abs_v + step / 2) / step, abs_v <= half,
                     max_abs_q == (half + step / 2) / step, step >= 2;
        if v >= 0 {
            assert(aq <= pos_max) by (nonlinear_arith)
                requires aq <= (abs_v + step / 2) / step, abs_v <= half - 1,
                         pos_max == (((half - 1) as nat) + step / 2) / step, step >= 2;
        }
        assert(max_abs_q < 0x8000_0000_0000_0000nat) by (nonlinear_arith)
            requires max_abs_q <= half / 2 + 1, half <= 0x8000_0000_0000_0000nat;
        assert((q as int) == (if v >= 0 { aq as int } else { -(aq as int) }));

        // Prove `in_signed_width(q, eff_w)`:
        assert(half == vstd::arithmetic::power2::pow2((w - 1) as nat)) by {
            assert(w == 8 || w == 16 || w == 32 || w == 64);
        };
        if max_abs_q == 0 {
            assert(eff_w == 1u32 && aq == 0nat && q == 0i64);
            lemma_range_implies_in_signed_width(q, eff_w);
        } else {
            let b_neg = (crate::subexp::unsigned_bit_depth_spec((max_abs_q - 1) as u64) + 1) as u32;
            let b_pos = if pos_max == 0 {
                1u32
            } else {
                (crate::subexp::unsigned_bit_depth_spec(pos_max as u64) + 1) as u32
            };
            crate::subexp::lemma_unsigned_bit_depth_bounds((max_abs_q - 1) as u64);
            if pos_max > 0 {
                crate::subexp::lemma_unsigned_bit_depth_bounds(pos_max as u64);
            }
            assert(b_neg <= w) by {
                if b_neg > w {
                    let dn = crate::subexp::unsigned_bit_depth_spec((max_abs_q - 1) as u64);
                    assert(dn >= w);
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases((w - 1) as nat, (dn - 1) as nat);
                    assert(max_abs_q - 1 < half) by (nonlinear_arith)
                        requires max_abs_q <= half / 2 + 1, half >= 0x80nat;
                    assert(false);
                }
            };
            assert(b_pos <= w) by {
                if b_pos > w {
                    let dp = crate::subexp::unsigned_bit_depth_spec(pos_max as u64);
                    assert(dp >= w);
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases((w - 1) as nat, (dp - 1) as nat);
                    assert(pos_max < half) by (nonlinear_arith)
                        requires pos_max <= half / 2 + 1, half >= 0x80nat;
                    assert(false);
                }
            };
            let bits = if b_neg >= b_pos { b_neg } else { b_pos };
            assert(eff_w == bits);
            assert(1 <= eff_w <= w);
            if eff_w < 64 {
                if b_neg < eff_w {
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases((b_neg - 1) as nat, (eff_w - 1) as nat);
                }
                if b_pos < eff_w {
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases((b_pos - 1) as nat, (eff_w - 1) as nat);
                }
                let lim = vstd::arithmetic::power2::pow2((eff_w - 1) as nat);
                assert(max_abs_q <= lim);
                assert(pos_max < lim);
                lemma_range_implies_in_signed_width(q, eff_w);
            } else {
                lemma_range_implies_in_signed_width(q, eff_w);
            }
        }

        // Prove error bound `|v1 - v| <= step / 2` and `0 -> 0`:
        let prod: int = (q as int) * (step as int);
        let min_s: int = -(half as int);
        let max_s: int = (half as int) - 1;
        let clamped_v: int = if prod < min_s {
            min_s
        } else if prod > max_s {
            max_s
        } else {
            prod
        };
        assert(v < 0 ==> prod == -((aq * step) as int)) by (nonlinear_arith)
            requires v < 0 ==> (q as int == -(aq as int)), prod == (q as int) * (step as int);
        assert(-((step / 2) as int) <= prod - v && prod - v <= (step / 2) as int) by (nonlinear_arith)
            requires v >= 0 ==> (abs_v == v as nat && prod == (aq * step) as int),
                     v < 0 ==> (abs_v == (-v) as nat && prod == -((aq * step) as int)),
                     -((step / 2) as int) <= (aq * step) as int - (abs_v as int),
                     (aq * step) as int - (abs_v as int) <= (step / 2) as int;
        assert(-((step / 2) as int) <= clamped_v - v && clamped_v - v <= (step / 2) as int);
        lemma_int_signed_roundtrip_in_range(dtype, clamped_v as i64);
        assert(int_raw_math_val_spec(dtype, r_hat) == clamped_v);
        let wm = dtype.width_mask_spec();
        assert((r_hat & wm) == r_hat) by {
            crate::dtype::lemma_int_raw_signed_roundtrip(dtype, r_hat);
            let cv = clamped_v as i64;
            match dtype {
                Dtype::I8 => assert((((cv as i8) as u8 as u64) & 0xFFu64) == ((cv as i8) as u8 as u64)) by (bit_vector),
                Dtype::I16 => assert((((cv as i16) as u16 as u64) & 0xFFFFu64) == ((cv as i16) as u16 as u64)) by (bit_vector),
                Dtype::I32 => assert((((cv as i32) as u32 as u64) & 0xFFFF_FFFFu64) == ((cv as i32) as u32 as u64)) by (bit_vector),
                Dtype::I64 => assert((((cv as u64) & 0xFFFF_FFFF_FFFF_FFFFu64) == (cv as u64))) by (bit_vector),
                _ => {}
            }
        };
        if raw == 0u64 {
            assert(v == 0) by {
                match dtype {
                    Dtype::I8 => assert(((0u64 as u8) as i8 as i64) == 0i64) by (bit_vector),
                    Dtype::I16 => assert(((0u64 as u16) as i16 as i64) == 0i64) by (bit_vector),
                    Dtype::I32 => assert(((0u64 as u32) as i32 as i64) == 0i64) by (bit_vector),
                    Dtype::I64 => assert((0u64 as i64) == 0i64) by (bit_vector),
                    _ => {}
                }
            };
            assert(0nat / step == 0nat && 0nat % step == 0nat) by (nonlinear_arith) requires step >= 2;
            assert(aq == 0nat && q == 0i64 && prod == 0 && clamped_v == 0);
            assert(r_hat == 0u64) by {
                match dtype {
                    Dtype::I8 => assert(((0i64 as i8) as u8 as u64) == 0u64) by (bit_vector),
                    Dtype::I16 => assert(((0i64 as i16) as u16 as u64) == 0u64) by (bit_vector),
                    Dtype::I32 => assert(((0i64 as i32) as u32 as u64) == 0u64) by (bit_vector),
                    Dtype::I64 => assert((0i64 as u64) == 0u64) by (bit_vector),
                    _ => {}
                }
            };
        }
    }
}

#[inline]
const fn mantissa_bits(dtype: Dtype) -> (m: u32)
    ensures
        m == float_mant_bits_spec(dtype),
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
        dtype == Dtype::F16 ==> eb == 5,
        dtype == Dtype::BF16 ==> eb == 8,
        dtype == Dtype::F32 ==> eb == 8,
        dtype == Dtype::F64 ==> eb == 11,
        !dtype.is_float_spec() ==> eb == 0,
{
    match dtype {
        Dtype::F16 => 5,
        Dtype::BF16 => 8,
        Dtype::F32 => 8,
        Dtype::F64 => 11,
        _ => 0,
    }
}

pub open spec fn float_mant_bits_spec(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 10,
        Dtype::BF16 => 7,
        Dtype::F32 => 23,
        Dtype::F64 => 52,
        _ => 0,
    }
}

pub open spec fn float_exp_mask_spec(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 => 0xFFu64,
        Dtype::F32 => 0xFFu64,
        Dtype::F64 => 0x7FFu64,
        _ => 0u64,
    }
}

pub open spec fn float_mant_mask_spec(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x3FFu64,
        Dtype::BF16 => 0x7Fu64,
        Dtype::F32 => 0x7F_FFFFu64,
        Dtype::F64 => 0x000F_FFFF_FFFF_FFFFu64,
        _ => 0u64,
    }
}

pub open spec fn float_mag_mask_spec(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 | Dtype::BF16 => 0x7FFFu64,
        Dtype::F32 => 0x7FFF_FFFFu64,
        Dtype::F64 => 0x7FFF_FFFF_FFFF_FFFFu64,
        _ => 0u64,
    }
}

pub open spec fn float_sign_bit_spec(dtype: Dtype, raw: u64) -> bool {
    (raw & (1u64 << ((dtype.bit_width_spec() - 1) as u32))) != 0u64
}

pub open spec fn float_exp_spec(dtype: Dtype, raw: u64) -> u64 {
    (raw >> float_mant_bits_spec(dtype)) & float_exp_mask_spec(dtype)
}

pub open spec fn float_mant_spec(dtype: Dtype, raw: u64) -> u64 {
    raw & float_mant_mask_spec(dtype)
}

pub open spec fn float_is_finite_spec(dtype: Dtype, raw: u64) -> bool {
    float_exp_spec(dtype, raw) < float_exp_mask_spec(dtype)
}

pub open spec fn float_is_zero_spec(dtype: Dtype, raw: u64) -> bool {
    float_exp_spec(dtype, raw) == 0u64 && float_mant_spec(dtype, raw) == 0u64
}

/// Exact integer significand `sig` in `|x| = sig * 2^(float_ulp_exp_spec)` (subnormal ULP units).
pub open spec fn float_sig_spec(dtype: Dtype, raw: u64) -> nat {
    if float_exp_spec(dtype, raw) == 0u64 {
        float_mant_spec(dtype, raw) as nat
    } else {
        vstd::arithmetic::power2::pow2(float_mant_bits_spec(dtype) as nat)
            + (float_mant_spec(dtype, raw) as nat)
    }
}

/// Exact power-of-two exponent `e` in `|x| = sig * 2^e` (`e = 0` for subnormals & `exp == 1`).
pub open spec fn float_ulp_exp_spec(dtype: Dtype, raw: u64) -> nat {
    if float_exp_spec(dtype, raw) == 0u64 {
        0nat
    } else {
        (float_exp_spec(dtype, raw) - 1) as nat
    }
}

/// Pure mathematical specification of `bitround_raw(dtype, raw, keepbits)`.
pub open spec fn bitround_raw_spec(dtype: Dtype, raw: u64, keepbits: u32) -> u64 {
    let m = float_mant_bits_spec(dtype);
    let exp_mask = float_exp_mask_spec(dtype);
    let mag_mask = float_mag_mask_spec(dtype);
    let mant_mask = float_mant_mask_spec(dtype);
    let w = dtype.bit_width_spec();
    if keepbits >= m || !dtype.is_float_spec() {
        raw
    } else {
        let exp = (raw >> m) & exp_mask;
        if exp == exp_mask || (raw & mag_mask) == 0u64 {
            raw
        } else {
            let mant = raw & mant_mask;
            let drop: u32 = if exp == 0u64 {
                let d = crate::subexp::unsigned_bit_depth_spec(mant);
                if d <= keepbits + 1 {
                    0u32
                } else {
                    (d - 1 - keepbits) as u32
                }
            } else {
                (m - keepbits) as u32
            };
            if drop == 0u32 {
                raw
            } else {
                let half: u64 = 1u64 << ((drop - 1) as u32);
                let mask_low: u64 = sub(1u64 << drop, 1u64);
                let mask: u64 = !mask_low;
                let lsb: u64 = (raw >> drop) & 1u64;
                let rounded: u64 = add(raw, add(sub(half, 1u64), lsb)) & mask;
                let rounded_exp: u64 = (rounded >> m) & exp_mask;
                if rounded_exp == exp_mask {
                    let sign: u64 = raw & (1u64 << ((w - 1) as u32));
                    let max_mant: u64 = (mant_mask & mask) | half;
                    sign | (((exp_mask - 1) as u64) << m) | max_mant
                } else {
                    rounded
                }
            }
        }
    }
}

/// Exact, FPU-free scaled-integer relative error predicate for `bitround_raw`:
/// - Non-floats, `NaN`, `±Inf`, and `±0.0` are preserved bit-exact (`r_hat == raw`).
/// - Finite non-zero floats remain finite, non-zero, same sign, and satisfy the exact tight bound
///   `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` on BOTH normals and subnormals up to `MAX_FINITE`.
pub open spec fn bitround_rel_bound_ok(dtype: Dtype, raw: u64, r_hat: u64, keepbits: u32) -> bool {
    if !dtype.is_float_spec() || !float_is_finite_spec(dtype, raw) || float_is_zero_spec(dtype, raw) {
        r_hat == raw
    } else {
        let e0 = float_ulp_exp_spec(dtype, raw);
        let e1 = float_ulp_exp_spec(dtype, r_hat);
        let s0 = float_sig_spec(dtype, raw);
        let s1 = float_sig_spec(dtype, r_hat);
        (r_hat & dtype.width_mask_spec()) == r_hat
        && float_is_finite_spec(dtype, r_hat)
        && !float_is_zero_spec(dtype, r_hat)
        && float_sign_bit_spec(dtype, r_hat) == float_sign_bit_spec(dtype, raw)
        && (e1 == e0 || e1 == e0 + 1)
        && ({
            let v1: nat = if e1 == e0 { s1 } else { 2 * s1 };
            let diff: nat = if v1 >= s0 { (v1 - s0) as nat } else { (s0 - v1) as nat };
            diff * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= s0
        })
    }
}

/// Pure arithmetic core of the tight round-to-nearest-even relative bound:
/// if `v0 >= 2^keepbits * 2^drop`, `v1` is `v0` rounded to a multiple of `2^drop` (or clamped to
/// `v_hi - 2^(drop-1)` on `MAX_FINITE` overflow), then `|v1 - v0| * (2^(keepbits + 1) + 1) <= v0`.
proof fn lemma_rne_relative_bound_nat(v0: nat, v1: nat, keepbits: u32, drop: u32)
    requires
        1 <= drop <= 52,
        keepbits <= 52,
        ({
            let step = vstd::arithmetic::power2::pow2(drop as nat);
            let half = vstd::arithmetic::power2::pow2((drop - 1) as nat);
            let q = v0 / step;
            let r = v0 % step;
            v0 >= vstd::arithmetic::power2::pow2((keepbits + drop) as nat)
            && (
                (v1 == q * step && r <= half)
                || (v1 == (q + 1) * step && r >= half)
            )
        }),
    ensures
        ({
            let diff: nat = if v1 >= v0 { (v1 - v0) as nat } else { (v0 - v1) as nat };
            diff * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= v0
        }),
{
    let step = vstd::arithmetic::power2::pow2(drop as nat);
    let half = vstd::arithmetic::power2::pow2((drop - 1) as nat);
    let p_k1 = vstd::arithmetic::power2::pow2((keepbits + 1) as nat);
    let p_kd = vstd::arithmetic::power2::pow2((keepbits + drop) as nat);
    vstd::arithmetic::power2::lemma_pow2_pos(drop as nat);
    vstd::arithmetic::power2::lemma_pow2_unfold(drop as nat);
    vstd::arithmetic::power2::lemma_pow2_adds((keepbits + 1) as nat, (drop - 1) as nat);
    assert(step == 2 * half);
    assert(p_kd == p_k1 * half);
    let q = v0 / step;
    let r = v0 % step;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v0 as int, step as int);
    assert(v0 == q * step + r && r < step) by (nonlinear_arith)
        requires v0 as int == (step as int) * (q as int) + (r as int), step >= 1, r == v0 % step;
    // Key fact: q * step >= p_kd (since p_kd is a multiple of step and v0 >= p_kd)!
    vstd::arithmetic::power2::lemma_pow2_adds(keepbits as nat, drop as nat);
    let p_k = vstd::arithmetic::power2::pow2(keepbits as nat);
    assert(p_kd == p_k * step);
    assert(q >= p_k) by (nonlinear_arith)
        requires v0 == q * step + r, r < step, v0 >= p_k * step, step >= 1;
    assert(q * step >= p_kd) by (nonlinear_arith)
        requires q >= p_k, p_kd == p_k * step;
    if v1 == q * step && r <= half {
        assert(v0 >= v1 && v0 - v1 == r);
        assert(r * p_k1 <= half * p_k1) by (nonlinear_arith) requires r <= half;
        assert(r * (p_k1 + 1) == r * p_k1 + r) by (nonlinear_arith);
        assert(r * (p_k1 + 1) <= q * step + r) by (nonlinear_arith)
            requires r * p_k1 <= p_kd, p_kd == p_k1 * half, q * step >= p_kd, r * (p_k1 + 1) == r * p_k1 + r;
    } else {
        assert(v1 == (q + 1) * step && r >= half);
        let diff: nat = (step - r) as nat;
        assert(v1 >= v0 && v1 - v0 == diff) by (nonlinear_arith)
            requires v0 == q * step + r, v1 == (q + 1) * step, r < step, diff == (step - r) as nat;
        assert(diff <= half && diff <= r) by (nonlinear_arith)
            requires step == 2 * half, r >= half, r < step, diff == (step - r) as nat;
        assert(diff * p_k1 <= half * p_k1) by (nonlinear_arith) requires diff <= half;
        assert(diff * (p_k1 + 1) == diff * p_k1 + diff) by (nonlinear_arith);
        assert(diff * (p_k1 + 1) <= q * step + r) by (nonlinear_arith)
            requires diff * p_k1 <= p_kd, p_kd == p_k1 * half, q * step >= p_kd, diff <= r,
                     diff * (p_k1 + 1) == diff * p_k1 + diff;
    }
}

proof fn lemma_shift_left_mul_pow2(x: u64, shift: u32)
    requires
        shift < 64,
        (x as nat) * vstd::arithmetic::power2::pow2(shift as nat) < 0x1_0000_0000_0000_0000nat,
    ensures
        ((x << shift) as nat) == (x as nat) * vstd::arithmetic::power2::pow2(shift as nat),
    decreases shift,
{
    if shift == 0 {
        vstd::arithmetic::power2::lemma2_to64();
        assert((x << 0u32) == x) by (bit_vector);
        assert((x as nat) * 1nat == (x as nat)) by (nonlinear_arith);
    } else {
        vstd::arithmetic::power2::lemma_pow2_unfold(shift as nat);
        let p1 = vstd::arithmetic::power2::pow2((shift - 1) as nat);
        assert((x as nat) * p1 < 0x8000_0000_0000_0000nat) by (nonlinear_arith)
            requires (x as nat) * (2 * p1) < 0x1_0000_0000_0000_0000nat;
        lemma_shift_left_mul_pow2(x, (shift - 1) as u32);
        let prev: u64 = x << ((shift - 1) as u32);
        assert(prev < 0x8000_0000_0000_0000u64);
        assert((x << shift) == (prev << 1u32) && ((prev << 1u32) as nat) == 2 * (prev as nat)) by (bit_vector)
            requires 1 <= shift < 64, prev == (x << ((shift - 1) as u32)), prev < 0x8000_0000_0000_0000u64;
        assert(2 * ((x as nat) * p1) == (x as nat) * (2 * p1)) by (nonlinear_arith);
    }
}

proof fn lemma_bitround_bit_arithmetic(
    raw: u64,
    w: u32,
    m: u32,
    exp_mask: u64,
    mant_mask: u64,
    drop: u32,
)
    requires
        (w == 16 && m == 10 && exp_mask == 0x1Fu64 && mant_mask == 0x3FFu64)
        || (w == 16 && m == 7 && exp_mask == 0xFFu64 && mant_mask == 0x7Fu64)
        || (w == 32 && m == 23 && exp_mask == 0xFFu64 && mant_mask == 0x7F_FFFFu64)
        || (w == 64 && m == 52 && exp_mask == 0x7FFu64 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64),
        1 <= drop <= m,
        w < 64 ==> raw < (1u64 << w),
        ((raw >> m) & exp_mask) < exp_mask,
    ensures
        ({
            let sign_mask: u64 = 1u64 << ((w - 1) as u32);
            let sign: u64 = raw & sign_mask;
            let exp: u64 = (raw >> m) & exp_mask;
            let mant: u64 = raw & mant_mask;
            let half: u64 = 1u64 << ((drop - 1) as u32);
            let step: u64 = 1u64 << drop;
            let mask_low: u64 = sub(step, 1u64);
            let mask: u64 = !mask_low;
            let lsb: u64 = (raw >> drop) & 1u64;
            let rounded: u64 = add(raw, add(sub(half, 1u64), lsb)) & mask;
            let r_exp: u64 = (rounded >> m) & exp_mask;
            let r_mant: u64 = rounded & mant_mask;
            let rem: u64 = mant & mask_low;
            let base_mant: u64 = mant & mask;
            let carries_up: bool = (rem > half) || (rem == half && lsb == 1u64);
            // 1. No sign/top-bit corruption:
            (w < 64 ==> rounded < (1u64 << w))
            && (rounded & sign_mask) == sign
            // 2. Exact quotient/remainder relationship:
            && rem == mant % step
            && base_mant == (mant / step) * step
            && (mant as nat) == (base_mant as nat) + (rem as nat)
            && (rem as nat) < (step as nat)
            // 3. Exact rounded (exp, mant) decomposition:
            && (!carries_up ==> (r_exp == exp && r_mant == base_mant))
            && (carries_up ==> (
                ((base_mant as nat) + (step as nat) <= (mant_mask as nat)
                    ==> (r_exp == exp && (r_mant as nat) == (base_mant as nat) + (step as nat)))
                && ((base_mant as nat) + (step as nat) > (mant_mask as nat)
                    ==> (r_exp == exp + 1 && r_mant == 0u64 && (base_mant as nat) + (step as nat) == (mant_mask as nat) + 1))
            ))
            // 4. Exact MAX_FINITE clamp decomposition when `r_exp == exp_mask`:
            && (r_exp == exp_mask ==> (
                exp + 1 == exp_mask
                && carries_up
                && (base_mant as nat) + (step as nat) == (mant_mask as nat) + 1
                && ({
                    let max_mant: u64 = (mant_mask & mask) | half;
                    let clamped: u64 = sign | (((exp_mask - 1) as u64) << m) | max_mant;
                    (w < 64 ==> clamped < (1u64 << w))
                    && (clamped & sign_mask) == sign
                    && ((clamped >> m) & exp_mask) == exp
                    && (clamped & mant_mask) == max_mant
                    && (max_mant as nat) == (base_mant as nat) + (half as nat)
                    && (mant as nat) >= (max_mant as nat)
                    && (mant as nat) < (max_mant as nat) + (half as nat)
                })
            ))
        }),
{
    let sign_mask: u64 = 1u64 << ((w - 1) as u32);
    let sign: u64 = raw & sign_mask;
    let exp: u64 = (raw >> m) & exp_mask;
    let mant: u64 = raw & mant_mask;
    let half: u64 = 1u64 << ((drop - 1) as u32);
    let step: u64 = 1u64 << drop;
    let mask_low: u64 = sub(step, 1u64);
    let mask: u64 = !mask_low;
    let lsb: u64 = (raw >> drop) & 1u64;
    let rounded: u64 = add(raw, add(sub(half, 1u64), lsb)) & mask;
    let r_exp: u64 = (rounded >> m) & exp_mask;
    let r_mant: u64 = rounded & mant_mask;
    let rem: u64 = mant & mask_low;
    let base_mant: u64 = mant & mask;
    let qm: u64 = mant >> drop;
    let carries_up: bool = (rem > half) || (rem == half && lsb == 1u64);
    assert(
        (w < 64 ==> rounded < (1u64 << w))
        && (rounded & sign_mask) == sign
        && base_mant == (qm << drop)
        && qm <= (mant_mask >> drop)
        && add(base_mant, rem) == mant
        && rem < step
        && base_mant <= mant_mask
        && (!carries_up ==> (r_exp == exp && r_mant == base_mant))
        && (carries_up ==> (
            (add(base_mant, step) <= mant_mask ==> (r_exp == exp && r_mant == add(base_mant, step)))
            && (add(base_mant, step) > mant_mask ==> (r_exp == add(exp, 1u64) && r_mant == 0u64 && add(base_mant, step) == add(mant_mask, 1u64)))
        ))
        && (r_exp == exp_mask ==> (
            add(exp, 1u64) == exp_mask
            && carries_up
            && add(base_mant, step) == add(mant_mask, 1u64)
            && ({
                let max_mant: u64 = (mant_mask & mask) | half;
                let clamped: u64 = sign | (sub(exp_mask, 1u64) << m) | max_mant;
                (w < 64 ==> clamped < (1u64 << w))
                && (clamped & sign_mask) == sign
                && ((clamped >> m) & exp_mask) == exp
                && (clamped & mant_mask) == max_mant
                && max_mant == add(base_mant, half)
                && mant >= max_mant
                && mant < add(max_mant, half)
            })
        ))
    ) by (bit_vector)
        requires
            (w == 16 && m == 10 && exp_mask == 0x1Fu64 && mant_mask == 0x3FFu64)
            || (w == 16 && m == 7 && exp_mask == 0xFFu64 && mant_mask == 0x7Fu64)
            || (w == 32 && m == 23 && exp_mask == 0xFFu64 && mant_mask == 0x7F_FFFFu64)
            || (w == 64 && m == 52 && exp_mask == 0x7FFu64 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64),
            1 <= drop <= m,
            w < 64 ==> raw < (1u64 << w),
            ((raw >> m) & exp_mask) < exp_mask,
            sign_mask == (1u64 << ((w - 1) as u32)),
            sign == (raw & sign_mask),
            exp == ((raw >> m) & exp_mask),
            mant == (raw & mant_mask),
            half == (1u64 << ((drop - 1) as u32)),
            step == (1u64 << drop),
            mask_low == sub(step, 1u64),
            mask == !mask_low,
            lsb == ((raw >> drop) & 1u64),
            rounded == (add(raw, add(sub(half, 1u64), lsb)) & mask),
            r_exp == ((rounded >> m) & exp_mask),
            r_mant == (rounded & mant_mask),
            rem == (mant & mask_low),
            base_mant == (mant & mask),
            qm == (mant >> drop),
            carries_up == ((rem > half) || (rem == half && lsb == 1u64));
    // Prove `rem == mant % step` and `base_mant == (mant / step) * step` algebraically (no BV division!):
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    crate::bitstream::lemma_pow2_eq_u64_shift(drop);
    assert((qm as nat) * (step as nat) < 0x1_0000_0000_0000_0000nat) by {
        assert((qm as nat) <= (mant_mask >> drop) as nat);
        assert((mant_mask >> drop) < (1u64 << ((53u32 - drop) as u32))) by (bit_vector)
            requires 1 <= drop <= m,
                     (m == 7 && mant_mask == 0x7Fu64)
                     || (m == 10 && mant_mask == 0x3FFu64)
                     || (m == 23 && mant_mask == 0x7F_FFFFu64)
                     || (m == 52 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64);
        crate::bitstream::lemma_pow2_eq_u64_shift((53 - drop) as u32);
        vstd::arithmetic::power2::lemma_pow2_adds((53 - drop) as nat, drop as nat);
        assert((qm as nat) * vstd::arithmetic::power2::pow2(drop as nat)
            < vstd::arithmetic::power2::pow2((53 - drop) as nat) * vstd::arithmetic::power2::pow2(drop as nat))
            by (nonlinear_arith)
            requires (qm as nat) < vstd::arithmetic::power2::pow2((53 - drop) as nat),
                     vstd::arithmetic::power2::pow2(drop as nat) >= 1;
    };
    lemma_shift_left_mul_pow2(qm, drop);
    assert((base_mant as nat) == (qm as nat) * (step as nat));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        mant as int,
        step as int,
        qm as int,
        rem as int,
    );
    assert((mant / step) == qm && (mant % step) == rem);
}

/// Round one IEEE 754 float's mantissa to `keepbits` bits (round-to-nearest-even),
/// anchoring rounding to the leading 1-bit on subnormals so the exact relative error bound
/// `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` holds on subnormals as well as normals,
/// clamping carries near `MAX_FINITE` by retaining one extra bit (`(mant_mask & mask) | half`)
/// so the tight bound holds all the way to `MAX_FINITE` (never promoting finite -> Inf),
/// and preserving `NaN`, `±Inf`, and `±0.0` bit-for-bit.
///
/// Formally verified panic-free, overflow-free, FPU-free, and accurate for ALL `raw: u64`,
/// `keepbits: u32`, and all 4 floating-point dtypes (`F16`, `BF16`, `F32`, `F64`)!
proof fn lemma_wrapping_add_bv(x: u64, y: u64)
    ensures
        (if x + y >= 0x1_0000_0000_0000_0000 { (x + y - 0x1_0000_0000_0000_0000) as u64 } else { (x + y) as u64 }) == add(x, y),
{
    assert(
        (if x + y >= 0x1_0000_0000_0000_0000 { (x + y - 0x1_0000_0000_0000_0000) as u64 } else { (x + y) as u64 }) == add(x, y)
    ) by (bit_vector);
}

proof fn lemma_wrapping_sub_bv(x: u64, y: u64)
    ensures
        (if x >= y { (x - y) as u64 } else { (x - y + 0x1_0000_0000_0000_0000) as u64 }) == sub(x, y),
{
    assert(
        (if x >= y { (x - y) as u64 } else { (x - y + 0x1_0000_0000_0000_0000) as u64 }) == sub(x, y)
    ) by (bit_vector);
}

/// **THEOREM (Exact Scaled-Integer Relative Error Bound for `bitround_raw`)**:
/// For ALL 4 floating-point dtypes (`F16`, `BF16`, `F32`, `F64`), ALL width-masked raw bit patterns
/// `raw`, and ALL `keepbits`:
/// - `NaN`, `±Inf`, and `±0.0` are preserved bit-for-bit (`res == raw`).
/// - Every finite non-zero float (normal OR subnormal, up to `MAX_FINITE`) remains finite, non-zero,
///   same sign, and satisfies `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|`.
proof fn lemma_mant_mask_pow2(dtype: Dtype)
    requires
        dtype.is_float_spec(),
    ensures
        (float_mant_mask_spec(dtype) as nat) + 1 == vstd::arithmetic::power2::pow2(float_mant_bits_spec(dtype) as nat),
{
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
}

#[cfg_attr(verus_only, verifier::rlimit(40))]
pub proof fn lemma_bitround_rel_bound_ok(dtype: Dtype, raw: u64, keepbits: u32)
    requires
        (raw & dtype.width_mask_spec()) == raw,
    ensures
        bitround_rel_bound_ok(dtype, raw, bitround_raw_spec(dtype, raw, keepbits), keepbits),
{
    let res = bitround_raw_spec(dtype, raw, keepbits);
    let m = float_mant_bits_spec(dtype);
    let exp_mask = float_exp_mask_spec(dtype);
    let mag_mask = float_mag_mask_spec(dtype);
    let mant_mask = float_mant_mask_spec(dtype);
    let w = dtype.bit_width_spec();
    if !dtype.is_float_spec() || keepbits >= m {
        if dtype.is_float_spec() && float_is_finite_spec(dtype, raw) && !float_is_zero_spec(dtype, raw) {
            assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) == 0nat) by (nonlinear_arith);
        }
        return;
    }
    let exp = (raw >> m) & exp_mask;
    if exp == exp_mask || (raw & mag_mask) == 0u64 {
        if (raw & mag_mask) == 0u64 {
            assert(((raw >> m) & exp_mask) == 0u64 && (raw & mant_mask) == 0u64) by (bit_vector)
                requires (raw & mag_mask) == 0u64,
                         (w == 16 && m == 10 && exp_mask == 0x1Fu64 && mant_mask == 0x3FFu64 && mag_mask == 0x7FFFu64)
                         || (w == 16 && m == 7 && exp_mask == 0xFFu64 && mant_mask == 0x7Fu64 && mag_mask == 0x7FFFu64)
                         || (w == 32 && m == 23 && exp_mask == 0xFFu64 && mant_mask == 0x7F_FFFFu64 && mag_mask == 0x7FFF_FFFFu64)
                         || (w == 64 && m == 52 && exp_mask == 0x7FFu64 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64);
        }
        return;
    }
    let mant: u64 = raw & mant_mask;
    let drop: u32 = if exp == 0u64 {
        let d = crate::subexp::unsigned_bit_depth_spec(mant);
        if d <= keepbits + 1 { 0u32 } else { (d - 1 - keepbits) as u32 }
    } else {
        (m - keepbits) as u32
    };
    if drop == 0u32 {
        assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) == 0nat) by (nonlinear_arith);
        return;
    }
    let wm = dtype.width_mask_spec();
    assert(exp <= exp_mask) by (bit_vector) requires exp == ((raw >> m) & exp_mask);
    assert(w < 64 ==> raw < (1u64 << w)) by (bit_vector)
        requires (raw & wm) == raw,
                 (w == 16 && wm == 0xFFFFu64)
                 || (w == 32 && wm == 0xFFFF_FFFFu64)
                 || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
    assert(1 <= drop <= m) by {
        if exp == 0u64 {
            assert(mant > 0u64) by (bit_vector)
                requires ((raw >> m) & exp_mask) == 0u64,
                         (raw & mag_mask) != 0u64,
                         mant == (raw & mant_mask),
                         (w == 16 && m == 10 && exp_mask == 0x1Fu64 && mant_mask == 0x3FFu64 && mag_mask == 0x7FFFu64)
                         || (w == 16 && m == 7 && exp_mask == 0xFFu64 && mant_mask == 0x7Fu64 && mag_mask == 0x7FFFu64)
                         || (w == 32 && m == 23 && exp_mask == 0xFFu64 && mant_mask == 0x7F_FFFFu64 && mag_mask == 0x7FFF_FFFFu64)
                         || (w == 64 && m == 52 && exp_mask == 0x7FFu64 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64);
            let d = crate::subexp::unsigned_bit_depth_spec(mant);
            crate::subexp::lemma_unsigned_bit_depth_bounds(mant);
            lemma_mant_mask_pow2(dtype);
            assert(mant <= mant_mask) by (bit_vector) requires mant == (raw & mant_mask);
            assert((mant as nat) < vstd::arithmetic::power2::pow2(m as nat));
            if d > m {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(m as nat, (d - 1) as nat);
                assert(false);
            }
        }
    };
    lemma_bitround_bit_arithmetic(raw, w, m, exp_mask, mant_mask, drop);
    lemma_mant_mask_pow2(dtype);
    crate::bitstream::lemma_pow2_eq_u64_shift(drop);
    crate::bitstream::lemma_pow2_eq_u64_shift((drop - 1) as u32);
    let half: u64 = 1u64 << ((drop - 1) as u32);
    let step: u64 = 1u64 << drop;
    let mask_low: u64 = sub(step, 1u64);
    let mask: u64 = !mask_low;
    let lsb: u64 = (raw >> drop) & 1u64;
    let rounded: u64 = add(raw, add(sub(half, 1u64), lsb)) & mask;
    let rounded_exp: u64 = (rounded >> m) & exp_mask;
    let step_n = vstd::arithmetic::power2::pow2(drop as nat);
    let half_n = vstd::arithmetic::power2::pow2((drop - 1) as nat);
    let pm = vstd::arithmetic::power2::pow2(m as nat);
    assert(step as nat == step_n && half as nat == half_n);
    assert((mant_mask as nat) + 1 == pm);
    assert((res & wm) == res) by (bit_vector)
        requires w < 64 ==> res < (1u64 << w),
                 (w == 16 && wm == 0xFFFFu64)
                 || (w == 32 && wm == 0xFFFF_FFFFu64)
                 || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64);
    let s0 = float_sig_spec(dtype, raw);
    let s1 = float_sig_spec(dtype, res);
    let e0 = float_ulp_exp_spec(dtype, raw);
    let e1 = float_ulp_exp_spec(dtype, res);
    let v1: nat = if e1 == e0 { s1 } else { 2 * s1 };
    let rem = (mant & mask_low) as nat;
    let base_mant = (mant & mask) as nat;
    let carries_up = (rem > half_n) || (rem == half_n && lsb == 1u64);
    if rounded_exp == exp_mask {
        assert(exp >= 1 && e1 == e0);
        assert(s0 >= v1 && s0 - v1 < half_n);
        let diff: nat = (s0 - v1) as nat;
        let p_k1 = vstd::arithmetic::power2::pow2((keepbits + 1) as nat);
        vstd::arithmetic::power2::lemma_pow2_adds((keepbits + 1) as nat, (drop - 1) as nat);
        vstd::arithmetic::power2::lemma_pow2_unfold(m as nat);
        vstd::arithmetic::power2::lemma_pow2_unfold(drop as nat);
        if drop < m {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases((drop - 1) as nat, (m - 1) as nat);
        }
        assert(2 * half_n <= pm);
        assert(diff * (p_k1 + 1) <= half_n * (p_k1 + 1)) by (nonlinear_arith)
            requires diff <= half_n;
        assert(half_n * (p_k1 + 1) == pm + half_n) by (nonlinear_arith)
            requires p_k1 * half_n == pm;
        assert(pm + half_n <= 2 * pm - half_n) by (nonlinear_arith)
            requires 2 * half_n <= pm;
        assert(s0 >= 2 * pm - half_n) by (nonlinear_arith)
            requires s0 >= pm + base_mant + half_n, base_mant + 2 * half_n == pm;
    } else {
        assert(s0 >= vstd::arithmetic::power2::pow2((keepbits + drop) as nat)) by {
            if exp == 0u64 {
                let d = crate::subexp::unsigned_bit_depth_spec(mant);
                crate::subexp::lemma_unsigned_bit_depth_bounds(mant);
                assert(d - 1 == keepbits + drop);
            } else {
                assert(keepbits + drop == m);
            }
        };
        if exp == 0u64 {
            assert(e1 == 0 && e0 == 0);
            assert(v1 == (if carries_up { base_mant + step_n } else { base_mant }));
            assert(s0 / step_n == (mant / step) as nat && s0 % step_n == rem);
            assert(base_mant == (s0 / step_n) * step_n);
            assert(base_mant + step_n == (s0 / step_n + 1) * step_n) by (nonlinear_arith)
                requires base_mant == (s0 / step_n) * step_n;
            assert(v1 > 0) by {
                vstd::arithmetic::power2::lemma_pow2_pos(keepbits as nat);
                vstd::arithmetic::power2::lemma_pow2_pos(drop as nat);
                vstd::arithmetic::power2::lemma_pow2_adds(keepbits as nat, drop as nat);
                let pk = vstd::arithmetic::power2::pow2(keepbits as nat);
                assert(s0 >= pk * step_n);
                assert(s0 >= step_n) by (nonlinear_arith)
                    requires s0 >= pk * step_n, pk >= 1, step_n >= 1;
                assert(s0 / step_n >= 1) by (nonlinear_arith)
                    requires s0 >= step_n, step_n >= 1;
                assert(base_mant >= step_n) by (nonlinear_arith)
                    requires base_mant == (s0 / step_n) * step_n, s0 / step_n >= 1, step_n >= 1;
            };
            lemma_rne_relative_bound_nat(s0, v1, keepbits, drop);
        } else {
            vstd::arithmetic::power2::lemma_pow2_adds(keepbits as nat, drop as nat);
            let pk = vstd::arithmetic::power2::pow2(keepbits as nat);
            let qm = (mant / step) as nat;
            assert(s0 == (pk + qm) * step_n + rem) by (nonlinear_arith)
                requires s0 == pm + mant, pm == pk * step_n, mant == qm * step_n + rem;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                s0 as int, step_n as int, (pk + qm) as int, rem as int,
            );
            assert(s0 / step_n == pk + qm && s0 % step_n == rem);
            assert(pm + base_mant == (s0 / step_n) * step_n) by (nonlinear_arith)
                requires pm == pk * step_n, base_mant == qm * step_n, s0 / step_n == pk + qm;
            assert(pm + base_mant + step_n == (s0 / step_n + 1) * step_n) by (nonlinear_arith)
                requires pm + base_mant == (s0 / step_n) * step_n;
            if carries_up && base_mant + step_n > (mant_mask as nat) {
                assert(float_exp_spec(dtype, res) == exp + 1 && float_mant_spec(dtype, res) == 0);
                assert(e1 == e0 + 1 && s1 == pm && v1 == 2 * pm);
                assert(v1 == pm + base_mant + step_n);
            } else {
                assert(e1 == e0);
                assert(v1 == (if carries_up { pm + base_mant + step_n } else { pm + base_mant }));
            }
            lemma_rne_relative_bound_nat(s0, v1, keepbits, drop);
        }
    }
}

/// Round one IEEE 754 float's mantissa to `keepbits` bits (round-to-nearest-even),
/// anchoring rounding to the leading 1-bit on subnormals so the exact relative error bound
/// `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` holds on subnormals as well as normals,
/// clamping carries near `MAX_FINITE` by retaining one extra bit (`(mant_mask & mask) | half`)
/// so the tight bound holds all the way to `MAX_FINITE` (never promoting finite -> Inf),
/// and preserving `NaN`, `±Inf`, and `±0.0` bit-for-bit.
///
/// Formally verified panic-free, overflow-free, FPU-free, and accurate for ALL `raw: u64`,
/// `keepbits: u32`, and all 4 floating-point dtypes (`F16`, `BF16`, `F32`, `F64`)!
#[inline]
pub fn bitround_raw(dtype: Dtype, raw: u64, keepbits: u32) -> (res: u64)
    ensures
        res == bitround_raw_spec(dtype, raw, keepbits),
        (raw & dtype.width_mask_spec()) == raw ==> bitround_rel_bound_ok(dtype, raw, res, keepbits),
{
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    if keepbits >= m || !dtype.is_float() {
        proof {
            if (raw & dtype.width_mask_spec()) == raw {
                lemma_bitround_rel_bound_ok(dtype, raw, keepbits);
            }
        }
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
        proof {
            if (raw & dtype.width_mask_spec()) == raw {
                lemma_bitround_rel_bound_ok(dtype, raw, keepbits);
            }
        }
        return raw;
    }
    let drop: u32 = if exp == 0 {
        let mant: u64 = raw & mant_mask;
        if mant == 0 {
            proof {
                assert((raw & mag_mask) == 0u64) by (bit_vector)
                    requires ((raw >> m) & exp_mask) == 0u64,
                             (raw & mant_mask) == 0u64,
                             (w == 16 && m == 10 && exp_mask == 0x1Fu64 && mant_mask == 0x3FFu64 && mag_mask == 0x7FFFu64)
                             || (w == 16 && m == 7 && exp_mask == 0xFFu64 && mant_mask == 0x7Fu64 && mag_mask == 0x7FFFu64)
                             || (w == 32 && m == 23 && exp_mask == 0xFFu64 && mant_mask == 0x7F_FFFFu64 && mag_mask == 0x7FFF_FFFFu64)
                             || (w == 64 && m == 52 && exp_mask == 0x7FFu64 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64);
                if (raw & dtype.width_mask_spec()) == raw {
                    lemma_bitround_rel_bound_ok(dtype, raw, keepbits);
                }
            }
            return raw;
        }
        let top: u32 = 63 - u64_leading_zeros(mant);
        if top <= keepbits || top >= 64 {
            proof {
                if (raw & dtype.width_mask_spec()) == raw {
                    lemma_bitround_rel_bound_ok(dtype, raw, keepbits);
                }
            }
            return raw;
        }
        top - keepbits
    } else {
        m - keepbits
    };
    let half: u64 = 1u64 << (drop - 1);
    let step_u: u64 = 1u64 << drop;
    let mask_low: u64 = step_u.wrapping_sub(1);
    let mask: u64 = !mask_low;
    let lsb: u64 = (raw >> drop) & 1;
    let half_m1: u64 = half.wrapping_sub(1);
    let bias: u64 = half_m1.wrapping_add(lsb);
    let rounded: u64 = raw.wrapping_add(bias) & mask;
    let rounded_exp: u64 = (rounded >> m) & exp_mask;
    let res = if rounded_exp == exp_mask {
        let sign: u64 = raw & (1u64 << (w - 1));
        let max_mant: u64 = (mant_mask & mask) | half;
        sign | ((exp_mask - 1) << m) | max_mant
    } else {
        rounded
    };
    proof {
        lemma_wrapping_sub_bv(step_u, 1u64);
        lemma_wrapping_sub_bv(half, 1u64);
        lemma_wrapping_add_bv(half_m1, lsb);
        lemma_wrapping_add_bv(raw, bias);
        if (raw & dtype.width_mask_spec()) == raw {
            lemma_bitround_rel_bound_ok(dtype, raw, keepbits);
        }
    }
    res
}

/// Pre-round a C-contiguous `F16`/`BF16`/`F32`/`F64` byte buffer to `keepbits` mantissa bits for
/// relative bounded-error compression.
///
/// Formally verified (empty `requires`):
/// - Every finite non-zero element satisfies `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` (normals & subnormals).
/// - Every `±0.0`, `±Inf`, and `NaN` (including non-canonical payloads) is preserved bit-for-bit.
pub fn bitround_buffer(data: &[u8], dtype: Dtype, keepbits: u32) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                dtype.is_float_spec()
                && out@.len() == data@.len()
                && data@.len() % (dtype.byte_width_spec() as nat) == 0
                && ({
                    let bw = dtype.byte_width_spec() as int;
                    let n = data@.len() / (bw as nat);
                    forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw)]
                        0 <= i < n ==> (
                            crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw)
                                == bitround_raw_spec(dtype, crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw), keepbits)
                            && bitround_rel_bound_ok(
                                dtype,
                                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                                crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw),
                                keepbits,
                            )
                        )
                })
            }
            Err(_) => !dtype.is_float_spec() || data@.len() % (dtype.byte_width_spec() as nat) != 0,
        },
{
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig("bitround requires a floating-point dtype"));
    }
    let bw = dtype.byte_width();
    if data.len() % bw != 0 {
        let q_len = data.len() / bw;
        proof {
            assert(q_len * bw <= data@.len()) by (nonlinear_arith)
                requires bw >= 1, q_len == data@.len() / (bw as nat);
        }
        return Err(LpcodecError::ShapeMismatch {
            expected: q_len * bw,
            actual: data.len(),
        });
    }
    let n = data.len() / bw;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(data@.len() as int, bw as int);
        assert(data@.len() == (n as nat) * (bw as nat)) by (nonlinear_arith)
            requires data@.len() as int == (bw as int) * (n as int) + ((data@.len() % (bw as nat)) as int),
                     data@.len() % (bw as nat) == 0;
    }
    let mut out = crate::decoder::make_u8_zeros(data.len());
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            dtype.is_float_spec(),
            bw == dtype.byte_width_spec(),
            data@.len() == n * bw,
            out@.len() == data@.len(),
            forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i ==> (
                    crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))
                        == bitround_raw_spec(dtype, crate::dtype::le_bytes_to_u64_spec(data@, dtype, j * (bw as int)), keepbits)
                    && bitround_rel_bound_ok(
                        dtype,
                        crate::dtype::le_bytes_to_u64_spec(data@, dtype, j * (bw as int)),
                        crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int)),
                        keepbits,
                    )
                ),
        decreases n - i,
    {
        proof {
            assert((i as nat) * (bw as nat) + (bw as nat) <= (n as nat) * (bw as nat)) by (nonlinear_arith)
                requires i < n, bw >= 1;
        }
        let raw = read_raw_element(data, dtype, i);
        let r = bitround_raw(dtype, raw, keepbits);
        let ghost pre_out = out@;
        write_raw_element(&mut out, dtype, i, r);
        proof {
            assert((r & dtype.width_mask_spec()) == r);
            assert forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i implies
                    crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))
                        == crate::dtype::le_bytes_to_u64_spec(pre_out, dtype, j * (bw as int))
            by {
                assert(j * (bw as int) + (bw as int) <= (i as int) * (bw as int)) by (nonlinear_arith)
                    requires 0 <= j < i, bw >= 1;
                let off_j = j * (bw as int);
                assert forall|k: int| off_j <= k < off_j + (bw as int) implies out@[k] == pre_out[k] by {};
            };
        }
        i += 1;
    }
    Ok(out)
}

/// Exact dyadic decomposition `(is_neg, sig, exp_plus_1074)` of any finite `F16`/`BF16`/`F32`/`F64`
/// such that its exact real value is `(-1)^is_neg * sig * 2^(exp_plus_1074 - 1074)`.
/// Every finite IEEE 754 `F16`/`BF16`/`F32`/`F64` value has `exp_plus_1074 >= 0` and `sig < 2^53`.
pub open spec fn float_dyadic_shifted_spec(dtype: Dtype, raw: u64) -> (bool, nat, nat) {
    let neg = float_sign_bit_spec(dtype, raw);
    let exp = float_exp_spec(dtype, raw);
    let mant = float_mant_spec(dtype, raw);
    let m = float_mant_bits_spec(dtype);
    let base_shift: nat = match dtype {
        Dtype::F16 => 1050nat,  // 1074 - 24
        Dtype::BF16 => 941nat,  // 1074 - 133
        Dtype::F32 => 925nat,   // 1074 - 149
        Dtype::F64 => 0nat,     // 1074 - 1074
        _ => 0nat,
    };
    if exp == 0u64 {
        (neg, mant as nat, base_shift)
    } else {
        let sig: nat = vstd::arithmetic::power2::pow2(m as nat) + (mant as nat);
        (neg, sig, base_shift + ((exp - 1) as nat))
    }
}

/// Exact integer value in units of `2^(-1074)` (exact real value `= float_scaled_int_spec * 2^(-1074)`).
pub open spec fn float_scaled_int_spec(dtype: Dtype, raw: u64) -> int {
    let (neg, sig, sh) = float_dyadic_shifted_spec(dtype, raw);
    let mag: int = (sig * vstd::arithmetic::power2::pow2(sh)) as int;
    if neg { -mag } else { mag }
}

/// Exact real-number absolute error predicate `|x_hat - x| <= max_error` for float dtypes
/// (comparing exact dyadic rationals in units of `2^(-1074)`, zero FPU):
/// - Non-finite values (`NaN` / `±Inf`) must be bit-exact (`r_hat == raw`).
/// - Finite values must stay finite and satisfy `|val(r_hat) - val(raw)| <= val(max_err_f64_bits)`.
pub open spec fn float_abs_error_ok(
    dtype: Dtype,
    raw: u64,
    r_hat: u64,
    max_err_f64_bits: u64,
) -> bool {
    if !float_is_finite_spec(dtype, raw) {
        r_hat == raw
    } else {
        float_is_finite_spec(dtype, r_hat)
        && ({
            let v0 = float_scaled_int_spec(dtype, raw);
            let v1 = float_scaled_int_spec(dtype, r_hat);
            let verr = float_scaled_int_spec(Dtype::F64, max_err_f64_bits);
            -verr <= v1 - v0 && v1 - v0 <= verr
        })
    }
}

/// Helper: compare `a_sig * 2^a_sh <= b_sig * 2^b_sh` soundly in pure `u128` arithmetic
/// (returns `true` ONLY when the exact mathematical inequality holds).
fn dyadic_le_exec(a_sig: u128, a_sh: u32, b_sig: u128, b_sh: u32) -> (ok: bool)
    requires
        a_sig < 0x8_0000_0000_0000_0000_0000_0000_0000u128, // < 2^115
        b_sig < 0x20_0000_0000_0000u128,                   // < 2^53
        a_sh <= 3000,
        b_sh <= 3000,
    ensures
        ok ==> (a_sig as nat) * vstd::arithmetic::power2::pow2(a_sh as nat)
            <= (b_sig as nat) * vstd::arithmetic::power2::pow2(b_sh as nat),
{
    if a_sig == 0 {
        proof {
            assert(0nat * vstd::arithmetic::power2::pow2(a_sh as nat) == 0nat) by (nonlinear_arith);
        }
        return true;
    }
    if b_sig == 0 {
        return false;
    }
    if a_sh >= b_sh {
        let da: u32 = a_sh - b_sh;
        if da > 52 || a_sig >= 0x20_0000_0000_0000u128 {
            return false;
        }
        let shifted: u128 = a_sig << da;
        let ok = shifted <= b_sig;
        proof {
            if ok {
                lemma_pow2_128_vals();
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(53nat, (128 - da) as nat);
                let p_da = vstd::arithmetic::power2::pow2(da as nat);
                assert(shifted as nat == (a_sig as nat) * p_da) by {
                    lemma_u128_shift_left_mul_pow2(a_sig, da);
                };
                vstd::arithmetic::power2::lemma_pow2_adds(da as nat, b_sh as nat);
                let p_b = vstd::arithmetic::power2::pow2(b_sh as nat);
                assert((a_sig as nat) * (p_da * p_b) == ((a_sig as nat) * p_da) * p_b) by (nonlinear_arith);
                assert(((a_sig as nat) * p_da) * p_b <= (b_sig as nat) * p_b) by (nonlinear_arith)
                    requires (a_sig as nat) * p_da <= b_sig as nat;
            }
        }
        ok
    } else {
        let k: u32 = b_sh - a_sh;
        if k >= 115 {
            proof {
                vstd::arithmetic::power2::lemma2_to64();
                vstd::arithmetic::power2::lemma2_to64_rest();
                vstd::arithmetic::power2::lemma_pow2_adds(60nat, 55nat);
                assert(vstd::arithmetic::power2::pow2(115nat) == 0x8_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
                    requires vstd::arithmetic::power2::pow2(115nat) == vstd::arithmetic::power2::pow2(60nat) * vstd::arithmetic::power2::pow2(55nat),
                             vstd::arithmetic::power2::pow2(60nat) == 0x1000_0000_0000_0000nat,
                             vstd::arithmetic::power2::pow2(55nat) == 0x80_0000_0000_0000nat;
                if k > 115 {
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases(115nat, k as nat);
                }
                let p_k = vstd::arithmetic::power2::pow2(k as nat);
                let p_a = vstd::arithmetic::power2::pow2(a_sh as nat);
                vstd::arithmetic::power2::lemma_pow2_adds(k as nat, a_sh as nat);
                assert((a_sig as nat) <= (b_sig as nat) * p_k) by (nonlinear_arith)
                    requires (a_sig as nat) < p_k, b_sig >= 1;
                assert((a_sig as nat) * p_a <= ((b_sig as nat) * p_k) * p_a) by (nonlinear_arith)
                    requires (a_sig as nat) <= (b_sig as nat) * p_k;
                assert(((b_sig as nat) * p_k) * p_a == (b_sig as nat) * (p_k * p_a)) by (nonlinear_arith);
            }
            return true;
        }
        if k <= 74 {
            let shifted_b: u128 = b_sig << k;
            let ok = a_sig <= shifted_b;
            proof {
                if ok {
                    lemma_pow2_128_vals();
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases(53nat, (128 - k) as nat);
                    lemma_u128_shift_left_mul_pow2(b_sig, k);
                    let p_k = vstd::arithmetic::power2::pow2(k as nat);
                    let p_a = vstd::arithmetic::power2::pow2(a_sh as nat);
                    vstd::arithmetic::power2::lemma_pow2_adds(k as nat, a_sh as nat);
                    assert((a_sig as nat) * p_a <= ((b_sig as nat) * p_k) * p_a) by (nonlinear_arith)
                        requires (a_sig as nat) <= (b_sig as nat) * p_k;
                    assert(((b_sig as nat) * p_k) * p_a == (b_sig as nat) * (p_k * p_a)) by (nonlinear_arith);
                }
            }
            ok
        } else {
            // 75 <= k <= 114: split k = 74 + r (1 <= r <= 40).
            let r: u32 = k - 74;
            let b_hi: u128 = b_sig << 74;
            let a_hi: u128 = a_sig >> r;
            let p_r_u: u128 = 1u128 << r;
            proof {
                assert(p_r_u >= 1u128) by (bit_vector) requires 1 <= r <= 40, p_r_u == (1u128 << r);
            }
            let mask_r: u128 = p_r_u - 1;
            let a_lo: u128 = a_sig & mask_r;
            let ok = a_hi < b_hi || (a_hi == b_hi && a_lo == 0);
            proof {
                if ok {
                    lemma_pow2_128_vals();
                    vstd::arithmetic::power2::lemma_pow2_strictly_increases(53nat, 54nat);
                    lemma_u128_shift_left_mul_pow2(b_sig, 74);
                    let p_74 = vstd::arithmetic::power2::pow2(74nat);
                    let p_r = vstd::arithmetic::power2::pow2(r as nat);
                    let p_k = vstd::arithmetic::power2::pow2(k as nat);
                    let p_a = vstd::arithmetic::power2::pow2(a_sh as nat);
                    vstd::arithmetic::power2::lemma_pow2_adds(74nat, r as nat);
                    vstd::arithmetic::power2::lemma_pow2_adds(k as nat, a_sh as nat);
                    vstd::arithmetic::power2::lemma_pow2_pos(r as nat);
                    lemma_u128_split_low_bits(a_sig, r);
                    assert((a_sig as nat) == (a_hi as nat) * p_r + (a_lo as nat) && (a_lo as nat) < p_r);
                    assert((a_sig as nat) <= (b_hi as nat) * p_r) by (nonlinear_arith)
                        requires (a_sig as nat) == (a_hi as nat) * p_r + (a_lo as nat),
                                 (a_lo as nat) < p_r,
                                 (a_hi < b_hi) || (a_hi == b_hi && a_lo == 0);
                    assert((b_hi as nat) * p_r == (b_sig as nat) * p_k) by (nonlinear_arith)
                        requires (b_hi as nat) == (b_sig as nat) * p_74, p_k == p_74 * p_r;
                    assert((a_sig as nat) * p_a <= ((b_sig as nat) * p_k) * p_a) by (nonlinear_arith)
                        requires (a_sig as nat) <= (b_sig as nat) * p_k;
                    assert(((b_sig as nat) * p_k) * p_a == (b_sig as nat) * (p_k * p_a)) by (nonlinear_arith);
                }
            }
            ok
        }
    }
}

proof fn lemma_pow2_128_vals()
    ensures
        vstd::arithmetic::power2::pow2(53nat) == 0x20_0000_0000_0000nat,
        vstd::arithmetic::power2::pow2(60nat) == 0x1000_0000_0000_0000nat,
        vstd::arithmetic::power2::pow2(64nat) == 0x1_0000_0000_0000_0000nat,
        vstd::arithmetic::power2::pow2(113nat) == 0x2_0000_0000_0000_0000_0000_0000_0000nat,
        vstd::arithmetic::power2::pow2(115nat) == 0x8_0000_0000_0000_0000_0000_0000_0000nat,
        vstd::arithmetic::power2::pow2(128nat) == 0x1_0000_0000_0000_0000_0000_0000_0000_0000nat,
{
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    vstd::arithmetic::power2::lemma_pow2_adds(53nat, 60nat);
    vstd::arithmetic::power2::lemma_pow2_adds(60nat, 55nat);
    vstd::arithmetic::power2::lemma_pow2_adds(64nat, 64nat);
    assert(vstd::arithmetic::power2::pow2(113nat) == 0x2_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
        requires vstd::arithmetic::power2::pow2(113nat) == vstd::arithmetic::power2::pow2(53nat) * vstd::arithmetic::power2::pow2(60nat),
                 vstd::arithmetic::power2::pow2(53nat) == 0x20_0000_0000_0000nat,
                 vstd::arithmetic::power2::pow2(60nat) == 0x1000_0000_0000_0000nat;
    assert(vstd::arithmetic::power2::pow2(115nat) == 0x8_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
        requires vstd::arithmetic::power2::pow2(115nat) == vstd::arithmetic::power2::pow2(60nat) * vstd::arithmetic::power2::pow2(55nat),
                 vstd::arithmetic::power2::pow2(60nat) == 0x1000_0000_0000_0000nat,
                 vstd::arithmetic::power2::pow2(55nat) == 0x80_0000_0000_0000nat;
    assert(vstd::arithmetic::power2::pow2(128nat) == 0x1_0000_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
        requires vstd::arithmetic::power2::pow2(128nat) == vstd::arithmetic::power2::pow2(64nat) * vstd::arithmetic::power2::pow2(64nat),
                 vstd::arithmetic::power2::pow2(64nat) == 0x1_0000_0000_0000_0000nat;
}

proof fn lemma_u128_shift_left_mul_pow2(x: u128, shift: u32)
    requires
        shift < 128,
        (x as nat) < vstd::arithmetic::power2::pow2((128 - shift) as nat),
    ensures
        ((x << shift) as nat) == (x as nat) * vstd::arithmetic::power2::pow2(shift as nat),
    decreases shift,
{
    lemma_pow2_128_vals();
    vstd::arithmetic::power2::lemma_pow2_adds((128 - shift) as nat, shift as nat);
    vstd::arithmetic::power2::lemma_pow2_pos(shift as nat);
    assert((x as nat) * vstd::arithmetic::power2::pow2(shift as nat) < vstd::arithmetic::power2::pow2(128nat)) by (nonlinear_arith)
        requires (x as nat) < vstd::arithmetic::power2::pow2((128 - shift) as nat),
                 vstd::arithmetic::power2::pow2(128nat) == vstd::arithmetic::power2::pow2((128 - shift) as nat) * vstd::arithmetic::power2::pow2(shift as nat),
                 vstd::arithmetic::power2::pow2(shift as nat) >= 1;
    if shift == 0 {
        vstd::arithmetic::power2::lemma2_to64();
        assert((x << 0u32) == x) by (bit_vector);
        assert((x as nat) * 1nat == (x as nat)) by (nonlinear_arith);
    } else {
        vstd::arithmetic::power2::lemma_pow2_unfold(shift as nat);
        vstd::arithmetic::power2::lemma_pow2_strictly_increases((128 - shift) as nat, (128 - (shift - 1)) as nat);
        let p1 = vstd::arithmetic::power2::pow2((shift - 1) as nat);
        assert((x as nat) * p1 < 0x8000_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
            requires (x as nat) * (2 * p1) < 0x1_0000_0000_0000_0000_0000_0000_0000_0000nat;
        lemma_u128_shift_left_mul_pow2(x, (shift - 1) as u32);
        let prev: u128 = x << ((shift - 1) as u32);
        assert((prev as nat) == (x as nat) * p1);
        assert((x << shift) == (prev << 1u32) && (prev << 1u32) == add(prev, prev) && ((prev << 1u32) as int) == (prev as int) + (prev as int)) by (bit_vector)
            requires 1 <= shift < 128, prev == (x << ((shift - 1) as u32)),
                     prev < 0x8000_0000_0000_0000_0000_0000_0000_0000u128;
        assert(((x << shift) as nat) == 2 * (prev as nat));
        assert(2 * ((x as nat) * p1) == (x as nat) * (2 * p1)) by (nonlinear_arith);
        assert((x as nat) * (2 * p1) == (x as nat) * vstd::arithmetic::power2::pow2(shift as nat));
    }
}

proof fn lemma_u128_split_low_bits(x: u128, r: u32)
    requires
        1 <= r <= 60,
    ensures
        ({
            let mask_r: u128 = sub(1u128 << r, 1u128);
            let p_r = vstd::arithmetic::power2::pow2(r as nat);
            (x as nat) == ((x >> r) as nat) * p_r + ((x & mask_r) as nat)
            && ((x & mask_r) as nat) < p_r
        }),
{
    lemma_pow2_128_vals();
    vstd::arithmetic::power2::lemma2_to64();
    let mask_r: u128 = sub(1u128 << r, 1u128);
    let hi: u128 = x >> r;
    let lo: u128 = x & mask_r;
    let shifted: u128 = hi << r;
    assert(add(shifted, lo) == x && shifted <= x && lo < (1u128 << r) && hi < (1u128 << ((128u32 - r) as u32))) by (bit_vector)
        requires 1 <= r <= 60, mask_r == sub(1u128 << r, 1u128), hi == (x >> r), lo == (x & mask_r), shifted == (hi << r);
    vstd::arithmetic::power2::lemma_pow2_strictly_increases(0nat, (128 - r) as nat);
    assert(vstd::arithmetic::power2::pow2(0nat) == 1nat);
    lemma_u128_shift_left_mul_pow2(1u128, r);
    let p_r = vstd::arithmetic::power2::pow2(r as nat);
    assert(((1u128 << r) as nat) == p_r) by (nonlinear_arith)
        requires ((1u128 << r) as nat) == 1nat * p_r;
    vstd::arithmetic::power2::lemma_pow2_strictly_increases(0nat, r as nat);
    lemma_u128_shift_left_mul_pow2(1u128, (128 - r) as u32);
    assert(((1u128 << ((128u32 - r) as u32)) as nat) == vstd::arithmetic::power2::pow2((128 - r) as nat)) by (nonlinear_arith)
        requires ((1u128 << ((128u32 - r) as u32)) as nat) == 1nat * vstd::arithmetic::power2::pow2((128 - r) as nat);
    lemma_u128_shift_left_mul_pow2(hi, r);
    assert((shifted as nat) + (lo as nat) == x as nat) by (bit_vector)
        requires add(shifted, lo) == x, shifted <= x, lo < (1u128 << r), 1 <= r <= 60;
}

#[inline]
fn decode_float_dyadic_exec(dtype: Dtype, raw: u64) -> (res: (bool, u64, u32))
    requires
        dtype.is_float_spec(),
        float_is_finite_spec(dtype, raw),
    ensures
        ({
            let (neg, sig, sh) = float_dyadic_shifted_spec(dtype, raw);
            res.0 == neg && (res.1 as nat) == sig && (res.2 as nat) == sh
            && res.1 < 0x20_0000_0000_0000u64
            && res.2 <= 2100
        }),
{
    let m = mantissa_bits(dtype);
    let w = dtype.bit_width();
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let mant_mask: u64 = match dtype {
        Dtype::F16 => 0x3FFu64,
        Dtype::BF16 => 0x7Fu64,
        Dtype::F32 => 0x7F_FFFFu64,
        _ => 0x000F_FFFF_FFFF_FFFFu64,
    };
    let base_shift: u32 = match dtype {
        Dtype::F16 => 1050u32,
        Dtype::BF16 => 941u32,
        Dtype::F32 => 925u32,
        _ => 0u32,
    };
    let neg = (raw & (1u64 << (w - 1))) != 0;
    let exp = (raw >> m) & exp_mask;
    let mant = raw & mant_mask;
    proof {
        lemma_mant_mask_pow2(dtype);
        crate::bitstream::lemma_pow2_eq_u64_shift(m);
        assert(mant <= mant_mask) by (bit_vector) requires mant == (raw & mant_mask);
    }
    if exp == 0 {
        (neg, mant, base_shift)
    } else {
        let sig: u64 = (1u64 << m) + mant;
        let sh: u32 = base_shift + ((exp - 1) as u32);
        (neg, sig, sh)
    }
}

/// Pure-integer, FPU-free verifier of the exact real-number inequality `|val(r_hat) - val(raw)| <= val(max_err_f64_bits)`.
///
/// Formally proved sound: whenever this returns `true`, `float_abs_error_ok(dtype, raw, r_hat, max_err_f64_bits)` holds!
pub(crate) fn float_abs_error_check_exec(
    dtype: Dtype,
    raw: u64,
    r_hat: u64,
    max_err_f64_bits: u64,
) -> (ok: bool)
    requires
        dtype.is_float_spec(),
        float_is_finite_spec(Dtype::F64, max_err_f64_bits),
        !float_sign_bit_spec(Dtype::F64, max_err_f64_bits),
    ensures
        ok ==> float_abs_error_ok(dtype, raw, r_hat, max_err_f64_bits),
{
    let m = mantissa_bits(dtype);
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let exp_raw = (raw >> m) & exp_mask;
    let exp_hat = (r_hat >> m) & exp_mask;
    proof {
        assert(exp_raw <= exp_mask && exp_hat <= exp_mask) by (bit_vector)
            requires exp_raw == ((raw >> m) & exp_mask), exp_hat == ((r_hat >> m) & exp_mask);
    }
    if exp_raw == exp_mask {
        return r_hat == raw;
    }
    if exp_hat == exp_mask {
        return false;
    }
    if r_hat == raw {
        proof {
            let verr = float_scaled_int_spec(Dtype::F64, max_err_f64_bits);
            assert(verr >= 0);
        }
        return true;
    }
    let (neg_a, sig_a, sh_a) = decode_float_dyadic_exec(dtype, r_hat);
    let (neg_b, sig_b, sh_b) = decode_float_dyadic_exec(dtype, raw);
    let (_neg_e, sig_e, sh_e) = decode_float_dyadic_exec(Dtype::F64, max_err_f64_bits);
    let ghost v_a = float_scaled_int_spec(dtype, r_hat);
    let ghost v_b = float_scaled_int_spec(dtype, raw);
    let ghost v_e = float_scaled_int_spec(Dtype::F64, max_err_f64_bits);

    if sig_a == 0 {
        let ok = dyadic_le_exec(sig_b as u128, sh_b, sig_e as u128, sh_e);
        proof {
            if ok {
                assert(v_a == 0) by (nonlinear_arith)
                    requires v_a == (if neg_a { -((0nat * vstd::arithmetic::power2::pow2(sh_a as nat)) as int) } else { (0nat * vstd::arithmetic::power2::pow2(sh_a as nat)) as int });
            }
        }
        return ok;
    }
    if sig_b == 0 {
        let ok = dyadic_le_exec(sig_a as u128, sh_a, sig_e as u128, sh_e);
        proof {
            if ok {
                assert(v_b == 0) by (nonlinear_arith)
                    requires v_b == (if neg_b { -((0nat * vstd::arithmetic::power2::pow2(sh_b as nat)) as int) } else { (0nat * vstd::arithmetic::power2::pow2(sh_b as nat)) as int });
            }
        }
        return ok;
    }

    // Order by shift: `(neg_hi, sig_hi, sh_hi)` has `sh_hi >= sh_lo`.
    let (neg_hi, sig_hi, sh_hi, neg_lo, sig_lo, sh_lo) = if sh_a >= sh_b {
        (neg_a, sig_a, sh_a, neg_b, sig_b, sh_b)
    } else {
        (neg_b, sig_b, sh_b, neg_a, sig_a, sh_a)
    };
    let delta: u32 = sh_hi - sh_lo;
    if delta <= 60 {
        let hi_shifted: u128 = (sig_hi as u128) << delta;
        let lo_u: u128 = sig_lo as u128;
        proof {
            lemma_pow2_128_vals();
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(53nat, (128 - delta) as nat);
            lemma_u128_shift_left_mul_pow2(sig_hi as u128, delta);
            if delta < 60 {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(delta as nat, 60nat);
            }
            assert((sig_hi as nat) * vstd::arithmetic::power2::pow2(delta as nat)
                < 0x20_0000_0000_0000nat * 0x1000_0000_0000_0000nat) by (nonlinear_arith)
                requires (sig_hi as nat) < 0x20_0000_0000_0000nat,
                         vstd::arithmetic::power2::pow2(delta as nat) <= 0x1000_0000_0000_0000nat;
            assert(hi_shifted < 0x2_0000_0000_0000_0000_0000_0000_0000u128);
        }
        let d_sig: u128 = if neg_hi == neg_lo {
            if hi_shifted >= lo_u { hi_shifted - lo_u } else { lo_u - hi_shifted }
        } else {
            hi_shifted + lo_u
        };
        proof {
            assert(d_sig < 0x8_0000_0000_0000_0000_0000_0000_0000u128);
        }
        let ok = dyadic_le_exec(d_sig, sh_lo, sig_e as u128, sh_e);
        proof {
            if ok {
                vstd::arithmetic::power2::lemma_pow2_adds(delta as nat, sh_lo as nat);
                let p_d = vstd::arithmetic::power2::pow2(delta as nat);
                let p_lo = vstd::arithmetic::power2::pow2(sh_lo as nat);
                let m_hi: int = ((sig_hi as nat) * (p_d * p_lo)) as int;
                let m_lo: int = ((sig_lo as nat) * p_lo) as int;
                assert(m_hi == ((hi_shifted as nat) * p_lo) as int) by (nonlinear_arith)
                    requires (hi_shifted as nat) == (sig_hi as nat) * p_d, m_hi == ((sig_hi as nat) * (p_d * p_lo)) as int;
                let s_hi: int = if neg_hi { -m_hi } else { m_hi };
                let s_lo: int = if neg_lo { -m_lo } else { m_lo };
                assert((v_a - v_b == s_hi - s_lo) || (v_a - v_b == s_lo - s_hi));
                assert((d_sig as nat) * p_lo == (if s_hi >= s_lo { (s_hi - s_lo) as nat } else { (s_lo - s_hi) as nat })) by (nonlinear_arith)
                    requires m_hi == ((hi_shifted as nat) * p_lo) as int,
                             m_lo == ((lo_u as nat) * p_lo) as int,
                             s_hi == (if neg_hi { -m_hi } else { m_hi }),
                             s_lo == (if neg_lo { -m_lo } else { m_lo }),
                             d_sig == (if neg_hi == neg_lo { if hi_shifted >= lo_u { hi_shifted - lo_u } else { lo_u - hi_shifted } } else { hi_shifted + lo_u });
            }
        }
        ok
    } else {
        // delta > 60: |val_lo| < 2^53 * 2^(sh_hi - 60), so |val_hi - val_lo| <= ((sig_hi << 60) + (1 << 53)) * 2^(sh_hi - 60).
        let hi_60: u128 = (sig_hi as u128) << 60;
        proof {
            lemma_pow2_128_vals();
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(53nat, 68nat);
            lemma_u128_shift_left_mul_pow2(sig_hi as u128, 60);
            assert((hi_60 as nat) < 0x2_0000_0000_0000_0000_0000_0000_0000nat) by (nonlinear_arith)
                requires (sig_hi as nat) < 0x20_0000_0000_0000nat,
                         (hi_60 as nat) == (sig_hi as nat) * 0x1000_0000_0000_0000nat;
        }
        let bound_sig: u128 = hi_60 + 0x20_0000_0000_0000u128;
        let bound_sh: u32 = sh_hi - 60;
        let ok = dyadic_le_exec(bound_sig, bound_sh, sig_e as u128, sh_e);
        proof {
            if ok {
                vstd::arithmetic::power2::lemma_pow2_adds(60nat, bound_sh as nat);
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(sh_lo as nat, bound_sh as nat);
                let p_60 = vstd::arithmetic::power2::pow2(60nat);
                let p_bsh = vstd::arithmetic::power2::pow2(bound_sh as nat);
                let p_lo = vstd::arithmetic::power2::pow2(sh_lo as nat);
                assert((sig_lo as nat) * p_lo <= 0x20_0000_0000_0000nat * p_bsh) by (nonlinear_arith)
                    requires (sig_lo as nat) < 0x20_0000_0000_0000nat, p_lo < p_bsh;
                assert((bound_sig as nat) * p_bsh
                    == (sig_hi as nat) * (p_60 * p_bsh) + 0x20_0000_0000_0000nat * p_bsh) by (nonlinear_arith)
                    requires (bound_sig as nat) == (sig_hi as nat) * p_60 + 0x20_0000_0000_0000nat;
            }
        }
        ok
    }
}

/// Pure-integer spec canonicalizing `-0.0` to `+0.0` (`0u64`) on floating-point dtypes while
/// leaving all non-zero, `NaN`, `±Inf`, and integer bit patterns untouched.
pub open spec fn canonicalize_float_zero_raw_spec(dtype: Dtype, raw: u64) -> u64 {
    if dtype.is_float_spec() && float_is_zero_spec(dtype, raw) {
        0u64
    } else {
        raw & dtype.width_mask_spec()
    }
}

/// Verified FPU-free canonicalization of `-0.0` -> `+0.0` on one width-masked scalar word.
#[inline]
pub fn canonicalize_float_zero_raw(dtype: Dtype, raw: u64) -> (res: u64)
    ensures
        res == canonicalize_float_zero_raw_spec(dtype, raw),
        (res & dtype.width_mask_spec()) == res,
        dtype.is_float_spec() && float_is_finite_spec(dtype, raw) ==> (
            float_is_finite_spec(dtype, res)
            && float_scaled_int_spec(dtype, res) == float_scaled_int_spec(dtype, raw)
        ),
        dtype.is_float_spec() && !float_is_finite_spec(dtype, raw) ==> res == (raw & dtype.width_mask_spec()),
{
    let wm = dtype.width_mask();
    let r = raw & wm;
    if !dtype.is_float() {
        proof {
            assert(((raw & wm) & wm) == (raw & wm)) by (bit_vector);
        }
        return r;
    }
    let mag_mask: u64 = match dtype {
        Dtype::F16 | Dtype::BF16 => 0x7FFFu64,
        Dtype::F32 => 0x7FFF_FFFFu64,
        _ => 0x7FFF_FFFF_FFFF_FFFFu64,
    };
    if (r & mag_mask) == 0 {
        proof {
            let m = float_mant_bits_spec(dtype);
            let em = float_exp_mask_spec(dtype);
            let mm = float_mant_mask_spec(dtype);
            assert((((r & mag_mask) == 0u64) <==> ((((raw >> m) & em) == 0u64) && ((raw & mm) == 0u64)))
                && (0u64 & wm) == 0u64
                && ((0u64 >> m) & em) == 0u64
                && (0u64 & mm) == 0u64)
                by (bit_vector)
                requires r == (raw & wm),
                         (wm == 0xFFFFu64 && mag_mask == 0x7FFFu64 && m == 10u32 && em == 0x1Fu64 && mm == 0x3FFu64)
                         || (wm == 0xFFFFu64 && mag_mask == 0x7FFFu64 && m == 7u32 && em == 0xFFu64 && mm == 0x7Fu64)
                         || (wm == 0xFFFF_FFFFu64 && mag_mask == 0x7FFF_FFFFu64 && m == 23u32 && em == 0xFFu64 && mm == 0x7F_FFFFu64)
                         || (wm == 0xFFFF_FFFF_FFFF_FFFFu64 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64 && m == 52u32 && em == 0x7FFu64 && mm == 0x000F_FFFF_FFFF_FFFFu64);
            assert(float_exp_spec(dtype, raw) == 0u64 && float_mant_spec(dtype, raw) == 0u64);
            assert(float_exp_spec(dtype, 0u64) == 0u64 && float_mant_spec(dtype, 0u64) == 0u64);
            assert(float_exp_mask_spec(dtype) >= 1u64);
            let (_, s0, sh0) = float_dyadic_shifted_spec(dtype, raw);
            let (_, s1, sh1) = float_dyadic_shifted_spec(dtype, 0u64);
            assert(s0 == 0nat && s1 == 0nat);
            assert(0nat * vstd::arithmetic::power2::pow2(sh0) == 0nat) by (nonlinear_arith);
            assert(0nat * vstd::arithmetic::power2::pow2(sh1) == 0nat) by (nonlinear_arith);
        }
        0
    } else {
        proof {
            let m = float_mant_bits_spec(dtype);
            let em = float_exp_mask_spec(dtype);
            let mm = float_mant_mask_spec(dtype);
            let w = dtype.bit_width_spec();
            assert(((raw & wm) & wm) == (raw & wm)
                && (((r & mag_mask) != 0u64) <==> !((((raw >> m) & em) == 0u64) && ((raw & mm) == 0u64)))
                && (((r >> m) & em) == ((raw >> m) & em))
                && ((r & mm) == (raw & mm))
                && ((r & (1u64 << sub(w, 1u32))) == (raw & (1u64 << sub(w, 1u32)))))
                by (bit_vector)
                requires r == (raw & wm),
                         (w == 16u32 && wm == 0xFFFFu64 && mag_mask == 0x7FFFu64 && m == 10u32 && em == 0x1Fu64 && mm == 0x3FFu64)
                         || (w == 16u32 && wm == 0xFFFFu64 && mag_mask == 0x7FFFu64 && m == 7u32 && em == 0xFFu64 && mm == 0x7Fu64)
                         || (w == 32u32 && wm == 0xFFFF_FFFFu64 && mag_mask == 0x7FFF_FFFFu64 && m == 23u32 && em == 0xFFu64 && mm == 0x7F_FFFFu64)
                         || (w == 64u32 && wm == 0xFFFF_FFFF_FFFF_FFFFu64 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64 && m == 52u32 && em == 0x7FFu64 && mm == 0x000F_FFFF_FFFF_FFFFu64);
        }
        r
    }
}

/// Canonicalize non-nodata `-0.0` to `+0.0` across a C-contiguous byte buffer (no-op on integer dtypes).
pub fn canonicalize_float_zeros_buffer(
    data: &[u8],
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                out@.len() == data@.len()
                && data@.len() % (dtype.byte_width_spec() as nat) == 0
                && ({
                    let bw = dtype.byte_width_spec() as int;
                    let n = data@.len() / (bw as nat);
                    forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw)]
                        0 <= i < n ==> ({
                            let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw);
                            let r1 = crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw);
                            r1 == (if nodata.is_nodata_raw_spec(dtype, r0) {
                                r0
                            } else {
                                canonicalize_float_zero_raw_spec(dtype, r0)
                            })
                        })
                })
            }
            Err(_) => data@.len() % (dtype.byte_width_spec() as nat) != 0,
        },
{
    let bw = dtype.byte_width();
    if data.len() % bw != 0 {
        let q_len = data.len() / bw;
        proof {
            assert(q_len * bw <= data@.len()) by (nonlinear_arith)
                requires bw >= 1, q_len == data@.len() / (bw as nat);
        }
        return Err(LpcodecError::ShapeMismatch {
            expected: q_len * bw,
            actual: data.len(),
        });
    }
    let n = data.len() / bw;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(data@.len() as int, bw as int);
        assert(data@.len() == (n as nat) * (bw as nat)) by (nonlinear_arith)
            requires data@.len() as int == (bw as int) * (n as int) + ((data@.len() % (bw as nat)) as int),
                     data@.len() % (bw as nat) == 0;
    }
    let mut out = crate::decoder::make_u8_zeros(data.len());
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            bw == dtype.byte_width_spec(),
            data@.len() == n * bw,
            out@.len() == data@.len(),
            forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i ==> ({
                    let r0 = crate::dtype::le_bytes_to_u64_spec(data@, dtype, j * (bw as int));
                    let r1 = crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int));
                    r1 == (if nodata.is_nodata_raw_spec(dtype, r0) {
                        r0
                    } else {
                        canonicalize_float_zero_raw_spec(dtype, r0)
                    })
                }),
        decreases n - i,
    {
        proof {
            assert((i as nat) * (bw as nat) + (bw as nat) <= (n as nat) * (bw as nat)) by (nonlinear_arith)
                requires i < n, bw >= 1;
        }
        let raw = read_raw_element(data, dtype, i);
        let r = if nodata.is_nodata_raw(dtype, raw) {
            raw
        } else {
            canonicalize_float_zero_raw(dtype, raw)
        };
        let ghost pre_out = out@;
        write_raw_element(&mut out, dtype, i, r);
        proof {
            assert((r & dtype.width_mask_spec()) == r);
            assert forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i implies
                    crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))
                        == crate::dtype::le_bytes_to_u64_spec(pre_out, dtype, j * (bw as int))
            by {
                assert(j * (bw as int) + (bw as int) <= (i as int) * (bw as int)) by (nonlinear_arith)
                    requires 0 <= j < i, bw >= 1;
                let off_j = j * (bw as int);
                assert forall|k: int| off_j <= k < off_j + (bw as int) implies out@[k] == pre_out[k] by {};
            };
        }
        i += 1;
    }
    Ok(out)
}

/// Pure-integer runtime verifier for `int_abs_elem_ok`.
#[inline]
pub(crate) fn int_abs_elem_check_exec(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    recon: u64,
    int_step: u64,
) -> (ok: bool)
    requires
        !dtype.is_float_spec(),
        (raw & dtype.width_mask_spec()) == raw,
        (recon & dtype.width_mask_spec()) == recon,
        1u64 <= int_step,
    ensures
        ok ==> int_abs_elem_ok(dtype, nodata, raw, recon, int_step),
{
    if nodata.is_nodata_raw(dtype, raw) {
        return recon == raw;
    }
    if raw == 0 && recon != 0 {
        return false;
    }
    let half: i128 = (int_step / 2) as i128;
    let v0: i128 = if dtype.is_unsigned_int() {
        raw as i128
    } else {
        crate::dtype::int_raw_to_signed(dtype, raw) as i128
    };
    let v1: i128 = if dtype.is_unsigned_int() {
        recon as i128
    } else {
        crate::dtype::int_raw_to_signed(dtype, recon) as i128
    };
    proof {
        assert(-0x8000_0000_0000_0000i128 <= v0 && v0 <= 0xFFFF_FFFF_FFFF_FFFFi128);
        assert(-0x8000_0000_0000_0000i128 <= v1 && v1 <= 0xFFFF_FFFF_FFFF_FFFFi128);
        assert(-0x1_8000_0000_0000_0000i128 <= v1 - v0 && v1 - v0 <= 0x1_8000_0000_0000_0000i128)
            by (nonlinear_arith)
            requires -0x8000_0000_0000_0000i128 <= v0 && v0 <= 0xFFFF_FFFF_FFFF_FFFFi128,
                     -0x8000_0000_0000_0000i128 <= v1 && v1 <= 0xFFFF_FFFF_FFFF_FFFFi128;
    }
    let diff = v1 - v0;
    -half <= diff && diff <= half
}

/// Pure-integer runtime verifier for `bitround_rel_bound_ok`.
pub(crate) fn float_rel_bound_check_exec(
    dtype: Dtype,
    raw: u64,
    r_hat: u64,
    keepbits: u32,
) -> (ok: bool)
    requires
        dtype.is_float_spec(),
        (raw & dtype.width_mask_spec()) == raw,
        (r_hat & dtype.width_mask_spec()) == r_hat,
    ensures
        ok ==> bitround_rel_bound_ok(dtype, raw, r_hat, keepbits),
{
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let exp_mask: u64 = match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        _ => 0x7FFu64,
    };
    let mant_mask: u64 = match dtype {
        Dtype::F16 => 0x3FFu64,
        Dtype::BF16 => 0x7Fu64,
        Dtype::F32 => 0x7F_FFFFu64,
        _ => 0x000F_FFFF_FFFF_FFFFu64,
    };
    let exp0 = (raw >> m) & exp_mask;
    let mant0 = raw & mant_mask;
    if exp0 == exp_mask || (exp0 == 0 && mant0 == 0) || keepbits > 52 {
        let eq = r_hat == raw;
        proof {
            if eq && exp0 < exp_mask && !(exp0 == 0 && mant0 == 0) {
                let s0_n = float_sig_spec(dtype, raw);
                assert(0nat * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1nat) == 0nat)
                    by (nonlinear_arith);
                lemma_mant_mask_pow2(dtype);
                if exp0 == 0 {
                    assert(s0_n >= 1nat);
                } else {
                    vstd::arithmetic::power2::lemma_pow2_pos(m as nat);
                    assert(s0_n >= 1nat);
                }
            }
        }
        return eq;
    }
    let exp1 = (r_hat >> m) & exp_mask;
    let mant1 = r_hat & mant_mask;
    proof {
        lemma_mant_mask_pow2(dtype);
        crate::bitstream::lemma_pow2_eq_u64_shift(m);
        crate::bitstream::lemma_pow2_eq_u64_shift((keepbits + 1) as u32);
        assert(mant0 <= mant_mask && mant1 <= mant_mask && exp0 <= exp_mask && exp1 <= exp_mask)
            by (bit_vector)
            requires mant0 == (raw & mant_mask), mant1 == (r_hat & mant_mask),
                     exp0 == ((raw >> m) & exp_mask), exp1 == ((r_hat >> m) & exp_mask);
    }
    let sign0 = (raw & (1u64 << (w - 1))) != 0;
    let sign1 = (r_hat & (1u64 << (w - 1))) != 0;
    if exp1 == exp_mask || (exp1 == 0 && mant1 == 0) || sign0 != sign1 {
        return false;
    }
    let e0: u64 = if exp0 == 0 { 0 } else { exp0 - 1 };
    let e1: u64 = if exp1 == 0 { 0 } else { exp1 - 1 };
    if e0 >= 0x7FF || !(e1 == e0 || e1 == e0 + 1) {
        return false;
    }
    let s0: u64 = if exp0 == 0 { mant0 } else { (1u64 << m) + mant0 };
    let s1: u64 = if exp1 == 0 { mant1 } else { (1u64 << m) + mant1 };
    let v1: u64 = if e1 == e0 { s1 } else { 2 * s1 };
    let diff: u128 = if v1 >= s0 { (v1 - s0) as u128 } else { (s0 - v1) as u128 };
    let kp1: u32 = keepbits + 1;
    proof {
        assert(kp1 <= 53u32 ==> (1u128 << kp1) <= 0x20_0000_0000_0000u128) by (bit_vector);
    }
    let denom: u128 = (1u128 << kp1) + 1;
    proof {
        assert(s0 < 0x20_0000_0000_0000u64 && s1 < 0x20_0000_0000_0000u64);
        assert(diff <= 0x40_0000_0000_0000u128 && denom <= 0x20_0000_0000_0001u128);
        assert(diff * denom <= 0x8_0000_0000_0000_4000_0000_0000_0000u128) by (nonlinear_arith)
            requires diff <= 0x40_0000_0000_0000u128, denom <= 0x20_0000_0000_0001u128;
    }
    let ok = diff * denom <= (s0 as u128);
    proof {
        if ok {
            let p_kp1 = vstd::arithmetic::power2::pow2(kp1 as nat);
            assert((1u128 << kp1) == ((1u64 << kp1) as u128)) by (bit_vector)
                requires kp1 <= 53u32;
            assert(((1u128 << kp1) as nat) == p_kp1);
            assert((denom as nat) == p_kp1 + 1nat);
            assert(((diff * denom) as nat) == (diff as nat) * (denom as nat)) by (nonlinear_arith)
                requires diff <= 0x40_0000_0000_0000u128, denom <= 0x20_0000_0000_0001u128;
        }
    }
    ok
}

/// Per-element verified accuracy predicate for integer `Tolerance::Absolute` with step `int_step >= 1`.
pub open spec fn int_abs_elem_ok(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    recon: u64,
    int_step: u64,
) -> bool {
    (recon & dtype.width_mask_spec()) == recon
    && (nodata.is_nodata_raw_spec(dtype, raw) ==> recon == raw)
    && (!nodata.is_nodata_raw_spec(dtype, raw) ==> (
        -((int_step / 2) as int) <= int_raw_math_val_spec(dtype, recon) - int_raw_math_val_spec(dtype, raw)
        && int_raw_math_val_spec(dtype, recon) - int_raw_math_val_spec(dtype, raw) <= ((int_step / 2) as int)
        && (raw == 0u64 ==> recon == 0u64)
    ))
}

/// Per-element verified accuracy predicate for float `Tolerance::Absolute` with `max_err_f64_bits`.
pub open spec fn float_abs_elem_ok(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    recon: u64,
    max_err_f64_bits: u64,
) -> bool {
    (recon & dtype.width_mask_spec()) == recon
    && (nodata.is_nodata_raw_spec(dtype, raw) ==> recon == raw)
    && float_abs_error_ok(dtype, raw, recon, max_err_f64_bits)
}

/// Per-element verified accuracy predicate for float `Tolerance::Relative { keepbits }`.
pub open spec fn float_rel_elem_ok(
    dtype: Dtype,
    nodata: NodataValue,
    raw: u64,
    recon: u64,
    keepbits: u32,
) -> bool {
    (recon & dtype.width_mask_spec()) == recon
    && (nodata.is_nodata_raw_spec(dtype, raw) ==> recon == raw)
    && (!nodata.is_nodata_raw_spec(dtype, raw) ==> bitround_rel_bound_ok(dtype, raw, recon, keepbits))
}

/// Pre-round a floating-point byte buffer to `keepbits` mantissa bits while preserving `nodata` bit-exact.
pub(crate) fn bitround_buffer_with_nodata(
    data: &[u8],
    dtype: Dtype,
    nodata: NodataValue,
    keepbits: u32,
) -> (res: Result<Vec<u8>, LpcodecError>)
    ensures
        match res {
            Ok(out) => {
                dtype.is_float_spec()
                && out@.len() == data@.len()
                && data@.len() % (dtype.byte_width_spec() as nat) == 0
                && ({
                    let bw = dtype.byte_width_spec() as int;
                    let n = data@.len() / (bw as nat);
                    forall|i: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw)]
                        0 <= i < n ==> float_rel_elem_ok(
                            dtype,
                            nodata,
                            crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                            crate::dtype::le_bytes_to_u64_spec(out@, dtype, i * bw),
                            keepbits,
                        )
                })
            }
            Err(_) => !dtype.is_float_spec() || data@.len() % (dtype.byte_width_spec() as nat) != 0,
        },
{
    if !dtype.is_float() {
        return Err(LpcodecError::InvalidConfig("Tolerance::Relative requires a floating-point dtype"));
    }
    let bw = dtype.byte_width();
    if data.len() % bw != 0 {
        let q_len = data.len() / bw;
        proof {
            assert(q_len * bw <= data@.len()) by (nonlinear_arith)
                requires bw >= 1, q_len == data@.len() / (bw as nat);
        }
        return Err(LpcodecError::ShapeMismatch {
            expected: q_len * bw,
            actual: data.len(),
        });
    }
    let n = data.len() / bw;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(data@.len() as int, bw as int);
        assert(data@.len() == (n as nat) * (bw as nat)) by (nonlinear_arith)
            requires data@.len() as int == (bw as int) * (n as int) + ((data@.len() % (bw as nat)) as int),
                     data@.len() % (bw as nat) == 0;
    }
    let mut out = crate::decoder::make_u8_zeros(data.len());
    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            dtype.is_float_spec(),
            bw == dtype.byte_width_spec(),
            data@.len() == n * bw,
            out@.len() == data@.len(),
            forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i ==> float_rel_elem_ok(
                    dtype,
                    nodata,
                    crate::dtype::le_bytes_to_u64_spec(data@, dtype, j * (bw as int)),
                    crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int)),
                    keepbits,
                ),
        decreases n - i,
    {
        proof {
            assert((i as nat) * (bw as nat) + (bw as nat) <= (n as nat) * (bw as nat)) by (nonlinear_arith)
                requires i < n, bw >= 1;
        }
        let raw = read_raw_element(data, dtype, i);
        let r = if nodata.is_nodata_raw(dtype, raw) {
            raw
        } else {
            bitround_raw(dtype, raw, keepbits)
        };
        let ghost pre_out = out@;
        write_raw_element(&mut out, dtype, i, r);
        proof {
            assert((r & dtype.width_mask_spec()) == r);
            assert forall|j: int| #![trigger crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))]
                0 <= j < i implies
                    crate::dtype::le_bytes_to_u64_spec(out@, dtype, j * (bw as int))
                        == crate::dtype::le_bytes_to_u64_spec(pre_out, dtype, j * (bw as int))
            by {
                assert(j * (bw as int) + (bw as int) <= (i as int) * (bw as int)) by (nonlinear_arith)
                    requires 0 <= j < i, bw >= 1;
                let off_j = j * (bw as int);
                assert forall|k: int| off_j <= k < off_j + (bw as int) implies out@[k] == pre_out[k] by {};
            };
        }
        i += 1;
    }
    Ok(out)
}

proof fn lemma_sanitize_unsigned_int_step_props(dtype: Dtype, step0: u64)
    requires
        !dtype.is_float_spec(),
        1u64 <= step0 && step0 <= dtype.width_mask_spec(),
    ensures
        int_step_valid_for_dtype_spec(dtype, sanitize_unsigned_int_step_spec(dtype, step0)),
        1u64 <= sanitize_unsigned_int_step_spec(dtype, step0),
        sanitize_unsigned_int_step_spec(dtype, step0) <= dtype.width_mask_spec(),
        (sanitize_unsigned_int_step_spec(dtype, step0) / 2u64) <= (step0 / 2u64),
{
    reveal(int_step_valid_for_dtype_spec);
    reveal(sanitize_unsigned_int_step_spec);
    let w = dtype.bit_width_spec();
    let max_step: u64 = dtype.width_mask_spec();
    assert(1u64 <= max_step) by (bit_vector)
        requires max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64;
    if !dtype.is_unsigned_int_spec() || step0 <= 1u64 {
        return;
    }
    let max_u: nat = dtype_max_u128_spec(w) as nat;
    let s0: nat = step0 as nat;
    let max_qu0: nat = (max_u + (s0 / 2)) / s0;
    let q0: u64 = max_qu0 as u64;
    if (add(q0, 1u64) & q0) != 0u64 {
        return;
    }
    let mp1: nat = (q0 as nat) + 1;
    if mp1 > max_u {
        return;
    }
    let denom: nat = (2 * mp1 - 1) as nat;
    let k0: u64 = step0 / 2;
    let k1_raw: u64 = (((max_u - mp1) as nat) / denom) as u64;
    let k1: u64 = if k1_raw > k0 { k0 } else { k1_raw };
    assert(k1 <= k0 && step0 <= max_step && k0 == step0 / 2u64
        && (max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64)
        ==> 1u64 <= add(mul(k1, 2u64), 1u64)
            && add(mul(k1, 2u64), 1u64) <= max_step
            && add(mul(k1, 2u64), 1u64) / 2u64 == k1)
        by (bit_vector);
}

/// **THEOREM (Exact Real-Number Soundness of `int_step_from_f64_bits_spec`)**:
/// For every integer dtype and every finite non-negative IEEE-754 `f64` bit pattern `clean_bits`
/// (`clean_bits < 0x7ff0_0000_0000_0000`), `step = int_step_from_f64_bits_spec(clean_bits, dtype)`
/// satisfies `int_step_valid_for_dtype_spec(dtype, step)` AND in exact real numbers (scaled by `2^1074`):
/// `floor(step / 2) <= val(clean_bits)`.
pub proof fn lemma_int_step_from_f64_bits_sound(clean_bits: u64, dtype: Dtype)
    requires
        !dtype.is_float_spec(),
        clean_bits < 0x7ff0_0000_0000_0000u64,
    ensures
        int_step_valid_for_dtype_spec(dtype, int_step_from_f64_bits_spec(clean_bits, dtype)),
        1u64 <= int_step_from_f64_bits_spec(clean_bits, dtype),
        int_step_from_f64_bits_spec(clean_bits, dtype) <= dtype.width_mask_spec(),
        float_is_finite_spec(Dtype::F64, clean_bits),
        !float_sign_bit_spec(Dtype::F64, clean_bits),
        ((int_step_from_f64_bits_spec(clean_bits, dtype) / 2) as int)
            * (vstd::arithmetic::power2::pow2(1074nat) as int)
            <= float_scaled_int_spec(Dtype::F64, clean_bits),
{
    reveal(int_step_from_f64_bits_spec);
    let exp: u64 = (clean_bits >> 52u32) & 0x7FFu64;
    let mant: u64 = clean_bits & 0x000F_FFFF_FFFF_FFFFu64;
    let max_step: u64 = dtype.width_mask_spec();
    let max_k: u64 = max_step >> 1u32;
    let step = int_step_from_f64_bits_spec(clean_bits, dtype);
    assert(clean_bits < 0x7ff0_0000_0000_0000u64
        ==> (clean_bits >> 63u32) == 0u64
            && (clean_bits & (1u64 << 63u32)) == 0u64
            && ((clean_bits >> 52u32) & 0x7FFu64) < 0x7FFu64
            && (clean_bits & 0x000F_FFFF_FFFF_FFFFu64) < 0x0010_0000_0000_0000u64)
        by (bit_vector);
    assert(1u64 <= max_step && max_k <= 0x7FFF_FFFF_FFFF_FFFFu64 && max_step / 2u64 == max_k) by (bit_vector)
        requires max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64,
                 max_k == (max_step >> 1u32);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    let p1074 = vstd::arithmetic::power2::pow2(1074nat);
    if exp < 1023u64 {
        lemma_sanitize_unsigned_int_step_props(dtype, 1u64);
        assert((step / 2u64) <= 0u64);
        assert(0int * (p1074 as int) == 0int) by (nonlinear_arith);
        assert(float_scaled_int_spec(Dtype::F64, clean_bits) >= 0);
    } else if exp >= 1086u64 {
        lemma_sanitize_unsigned_int_step_props(dtype, max_step);
        assert((step / 2u64) <= max_k);
        let sh: nat = (exp - 1u64) as nat;
        assert(sh >= 1085nat);
        if sh > 1085nat {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases(1085nat, sh);
        }
        vstd::arithmetic::power2::lemma_pow2_adds(11nat, 1074nat);
        vstd::arithmetic::power2::lemma_pow2_adds(52nat, 11nat);
        let p_sh = vstd::arithmetic::power2::pow2(sh);
        let p52 = vstd::arithmetic::power2::pow2(52nat);
        let p11 = vstd::arithmetic::power2::pow2(11nat);
        let p63 = vstd::arithmetic::power2::pow2(63nat);
        assert(p63 == 0x8000_0000_0000_0000nat);
        assert((max_k as nat) < p63);
        let sig_n: nat = p52 + (mant as nat);
        assert(float_scaled_int_spec(Dtype::F64, clean_bits) == (sig_n * p_sh) as int);
        assert(((step / 2u64) as nat) * p1074 <= (max_k as nat) * p1074) by (nonlinear_arith)
            requires step / 2u64 <= max_k;
        assert((max_k as nat) * p1074 <= sig_n * p_sh) by (nonlinear_arith)
            requires (max_k as nat) < p63, p63 == p52 * p11, sig_n >= p52, p_sh >= p11 * p1074;
    } else {
        let e: u32 = sub(exp, 1023u64) as u32;
        assert((e as u64) == sub(exp, 1023u64) && add(e as u64, 1023u64) == exp && e <= 62u32) by (bit_vector)
            requires 1023u64 <= exp && exp < 1086u64, e == sub(exp, 1023u64) as u32;
        assert((e as u64) + 1023 <= 1085);
        assert(e as nat == (exp - 1023) as nat);
        let sig: u64 = 0x0010_0000_0000_0000u64 | mant;
        assert(mant < 0x0010_0000_0000_0000u64 && sig == (0x0010_0000_0000_0000u64 | mant)
            ==> sig == add(0x0010_0000_0000_0000u64, mant)
                && sig < 0x0020_0000_0000_0000u64)
            by (bit_vector);
        let p52 = vstd::arithmetic::power2::pow2(52nat);
        assert(p52 == 0x0010_0000_0000_0000nat);
        assert((sig as nat) == p52 + (mant as nat)) by {
            assert(add(0x0010_0000_0000_0000u64, mant) as u128
                == (0x0010_0000_0000_0000u64 as u128) + (mant as u128))
                by (bit_vector)
                requires mant < 0x0010_0000_0000_0000u64;
        };
        let sh: nat = (exp - 1) as nat;
        let p_sh = vstd::arithmetic::power2::pow2(sh);
        assert(float_scaled_int_spec(Dtype::F64, clean_bits) == ((sig as nat) * p_sh) as int);
        let k: u64 = if e <= 52u32 {
            sig >> sub(52u32, e)
        } else {
            sig << sub(e, 52u32)
        };
        let kc: u64 = if k > max_k { max_k } else { k };
        let step0: u64 = add(mul(kc, 2u64), 1u64);
        assert(kc <= max_k && max_k == (max_step >> 1u32)
            && (max_step == 0xFFu64 || max_step == 0xFFFFu64 || max_step == 0xFFFF_FFFFu64 || max_step == 0xFFFF_FFFF_FFFF_FFFFu64)
            ==> 1u64 <= step0
                && step0 <= max_step
                && step0 / 2u64 == kc)
            by (bit_vector)
            requires step0 == add(mul(kc, 2u64), 1u64);
        lemma_sanitize_unsigned_int_step_props(dtype, step0);
        assert(step / 2u64 <= kc && kc <= k);
        assert(((step / 2u64) as nat) * p1074 <= (kc as nat) * p1074) by (nonlinear_arith)
            requires step / 2u64 <= kc;
        if e <= 52u32 {
            let r: u32 = sub(52u32, e);
            assert(add(r, e) == 52u32 && r <= 52u32) by (bit_vector)
                requires e <= 52u32, r == sub(52u32, e);
            assert(add(r, e) as u64 == (r as u64) + (e as u64)) by (bit_vector)
                requires r <= 52u32, e <= 52u32;
            assert((r as nat) + (e as nat) == 52nat);
            assert((sig >> r) == (sig >> (r as u64))) by (bit_vector) requires r <= 52u32;
            vstd::bits::lemma_u64_shr_is_div(sig, r as u64);
            let p_r = vstd::arithmetic::power2::pow2(r as nat);
            vstd::arithmetic::power2::lemma_pow2_pos(r as nat);
            assert((k as nat) == (sig as nat) / p_r);
            assert((k as nat) * p_r <= (sig as nat)) by (nonlinear_arith)
                requires (k as nat) == (sig as nat) / p_r, p_r >= 1;
            assert((r as nat) + sh == 1074nat);
            vstd::arithmetic::power2::lemma_pow2_adds(r as nat, sh);
            assert((kc as nat) * p1074 <= (sig as nat) * p_sh) by (nonlinear_arith)
                requires kc <= k, (k as nat) * p_r <= (sig as nat), p1074 == p_r * p_sh;
        } else {
            let l: u32 = sub(e, 52u32);
            assert(add(l, 52u32) == e && 1u32 <= l && l <= 10u32) by (bit_vector)
                requires 52u32 < e && e <= 62u32, l == sub(e, 52u32);
            assert(add(l, 52u32) as u64 == (l as u64) + 52u64) by (bit_vector)
                requires l <= 10u32;
            assert((l as nat) + 52nat == (e as nat));
            let p_l = vstd::arithmetic::power2::pow2(l as nat);
            if l < 10u32 {
                vstd::arithmetic::power2::lemma_pow2_strictly_increases(l as nat, 10nat);
            }
            assert(vstd::arithmetic::power2::pow2(10nat) == 1024nat);
            assert((sig as nat) * p_l < 0x1_0000_0000_0000_0000nat) by (nonlinear_arith)
                requires (sig as nat) < 0x0020_0000_0000_0000nat, p_l <= 1024nat;
            lemma_shift_left_mul_pow2(sig, l);
            assert((k as nat) == (sig as nat) * p_l);
            assert((l as nat) + 1074nat == sh);
            vstd::arithmetic::power2::lemma_pow2_adds(l as nat, 1074nat);
            assert((kc as nat) * p1074 <= (sig as nat) * p_sh) by (nonlinear_arith)
                requires kc <= k, (k as nat) == (sig as nat) * p_l, p_sh == p_l * p1074;
        }
    }
}

} // verus!
