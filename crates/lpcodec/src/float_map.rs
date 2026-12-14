//! Bit-exact, FPU-free floating-point mapping for `LPCodec1`.
//!
//! Decoder (`float_inverse`) uses **zero hardware floating-point instructions**, relying solely
//! on pure integer `totalOrder` bijections, trailing-zero shifts, exponent squeezing, and
//! `soft_ieee_mul_i64` (exact integer IEEE 754 round-to-nearest-even) across `F16`, `BF16`,
//! `F32`, and `F64`.

use crate::bitstream::{BitReader, BitWriter};
#[cfg(verus_only)]
use crate::bitstream::{
    bits_of, bytes_bits, is_bits, lemma_bits_of, lemma_bytes_bits, lemma_pow2_eq_u64_shift,
    lemma_wbits_bits_of, lemma_wbits_bound, wbits,
};
use crate::dtype::{
    Dtype, NodataValue, bf16_bits_to_f64, f16_bits_to_f64, f64_to_bf16_bits, f64_to_f16_bits,
};
use crate::error::LpcodecError;
use crate::quant::{Tolerance, bitround_raw};
use crate::subexp::{wrap_add, wrap_sub};
#[cfg(verus_only)]
use crate::subexp::{
    in_signed_width, lemma_wrap_add_sub_inverse, sign_extend_spec, wrap_add_spec, wrap_sub_spec,
};
use vstd::prelude::*;

verus! {

/// Pure mathematical bit-depth of `n: u128` (`0` for `0`, else `1 + floor(log2(n))`).
pub open spec fn u128_bit_depth_spec(n: u128) -> u32
    decreases n,
{
    if n == 0 {
        0
    } else {
        (1 + u128_bit_depth_spec(n / 2)) as u32
    }
}

proof fn lemma_u128_bit_depth_bounds(n: u128)
    ensures
        u128_bit_depth_spec(n) <= 128,
        n == 0 <==> u128_bit_depth_spec(n) == 0,
        n > 0 ==> (
            (1u128 << ((u128_bit_depth_spec(n) - 1) as u128)) <= n
            && (u128_bit_depth_spec(n) == 128 || n < (1u128 << (u128_bit_depth_spec(n) as u128)))
        ),
    decreases n,
{
    if n > 0 {
        let half = n / 2;
        lemma_u128_bit_depth_bounds(half);
        let d_half = u128_bit_depth_spec(half);
        if half == 0 {
            assert(n == 1);
            assert(d_half == 0);
            assert((1u128 << 0u128) == 1u128 && (1u128 << 1u128) == 2u128) by (bit_vector);
        } else {
            assert(d_half <= 127) by {
                if d_half == 128 {
                    assert((1u128 << 127u128) == 0x8000_0000_0000_0000_0000_0000_0000_0000u128) by (bit_vector);
                    assert(half >= 0x8000_0000_0000_0000_0000_0000_0000_0000u128);
                    assert(false);
                }
            };
            let dh: u128 = d_half as u128;
            let dh_m1: u128 = (d_half - 1) as u128;
            assert(
                (1u128 << dh) == 2u128 * (1u128 << dh_m1)
                && (d_half == 127 || (1u128 << ((d_half + 1) as u128)) == 2u128 * (1u128 << dh))
            ) by (bit_vector)
                requires 1 <= d_half <= 127, dh == d_half as u128, dh_m1 == (d_half - 1) as u128;
        }
    }
}

#[inline]
fn u128_leading_zeros(n: u128) -> (lz: u32)
    ensures
        n == 0 ==> lz == 128,
        n > 0 ==> (
            lz < 128
            && (1u128 << ((127 - lz) as u128)) <= n
            && (lz == 0 || n < (1u128 << ((128 - lz) as u128)))
        ),
        forall|k: u32| #![auto] n > 0 && k < 128 && (n >= (1u128 << k)) ==> (127 - lz) >= k,
        forall|k: u32| #![auto] n > 0 && k < 128 && (n < (1u128 << k)) ==> (127 - lz) < k,
{
    let lz = n.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u128_leading_zeros(n);
        if n > 0 {
            assert(lz < 128u32
                && ((n >> sub(127u128, lz as u128)) & 1u128) != 0u128
                && (n >> sub(128u128, lz as u128)) == 0u128
                ==> (1u128 << sub(127u128, lz as u128)) <= n
                    && (lz == 0u32 || n < (1u128 << sub(128u128, lz as u128))))
                by (bit_vector);
            assert forall|k: u32| #![auto] k < 128 && (n >= (1u128 << k)) implies (127 - lz) >= k by {
                assert(lz < 128u32 && k < 128u32
                    && (lz == 0u32 || n < (1u128 << sub(128u128, lz as u128)))
                    && n >= (1u128 << k)
                    ==> sub(127u32, lz) >= k)
                    by (bit_vector);
            };
            assert forall|k: u32| #![auto] k < 128 && (n < (1u128 << k)) implies (127 - lz) < k by {
                assert(lz < 128u32 && k < 128u32
                    && (1u128 << sub(127u128, lz as u128)) <= n
                    && n < (1u128 << k)
                    ==> sub(127u32, lz) < k)
                    by (bit_vector);
            };
        }
    }
    lz
}

proof fn lemma_u128_lz_eq_bit_depth(n: u128, lz: u32)
    requires
        n > 0,
        lz < 128,
        (1u128 << ((127 - lz) as u128)) <= n,
        lz == 0 || n < (1u128 << ((128 - lz) as u128)),
    ensures
        (128 - lz) as u32 == u128_bit_depth_spec(n),
{
    lemma_u128_bit_depth_bounds(n);
    let d1: u32 = (128 - lz) as u32;
    let d2: u32 = u128_bit_depth_spec(n);
    assert(d1 == d2) by (bit_vector)
        requires
            1 <= d1 <= 128,
            1 <= d2 <= 128,
            (1u128 << ((d1 - 1) as u128)) <= n,
            d1 == 128 || n < (1u128 << (d1 as u128)),
            (1u128 << ((d2 - 1) as u128)) <= n,
            d2 == 128 || n < (1u128 << (d2 as u128));
}

pub open spec fn total_order_encode_spec(raw: u64, width: u32) -> i64 {
    let mag_mask: u64 = ((1u64 << ((width - 1) as u32)) - 1) as u64;
    let sign: u64 = (raw >> ((width - 1) as u32)) & 1u64;
    let mag: u64 = raw & mag_mask;
    if sign == 0 {
        mag as i64
    } else {
        !(mag as i64)
    }
}

pub open spec fn total_order_decode_spec(val: i64, width: u32) -> u64 {
    let mag_mask: u64 = ((1u64 << ((width - 1) as u32)) - 1) as u64;
    if val >= 0 {
        (val as u64) & mag_mask
    } else {
        (1u64 << ((width - 1) as u32)) | (((!val) as u64) & mag_mask)
    }
}

/// Exact bitvector bijection proof for IEEE 754 `totalOrder` sign-magnitude <-> two's-complement
/// across all float widths (`16`, `32`, `64` bits).
pub proof fn lemma_total_order_bijection(raw: u64, val: i64, width: u32)
    requires
        width == 16 || width == 32 || width == 64,
    ensures
        in_signed_width(total_order_encode_spec(raw, width), width),
        total_order_decode_spec(total_order_encode_spec(raw, width), width)
            == (if width == 64 { raw } else { raw & (((1u64 << width) - 1) as u64) }),
        in_signed_width(val, width) ==> total_order_encode_spec(total_order_decode_spec(val, width), width) == val,
{
    let w1: u32 = (width - 1) as u32;
    let mag_mask: u64 = ((1u64 << w1) - 1) as u64;
    if width == 64 {
        assert(
            ((if ((raw >> 63u32) & 1u64) == 0u64 { (raw & mag_mask) as i64 } else { !((raw & mag_mask) as i64) }) >= 0i64)
                == (((raw >> 63u32) & 1u64) == 0u64)
            && (if ((raw >> 63u32) & 1u64) == 0u64 {
                    (((raw & mag_mask) as i64) as u64) & mag_mask
                } else {
                    (1u64 << 63u32) | (((!(!((raw & mag_mask) as i64))) as u64) & mag_mask)
                }) == raw
        ) by (bit_vector)
            requires mag_mask == ((1u64 << 63u32) - 1) as u64;
        assert(
            (if val >= 0i64 {
                if ((((val as u64) & mag_mask) >> 63u32) & 1u64) == 0u64 {
                    (((val as u64) & mag_mask) & mag_mask) as i64
                } else {
                    !((((val as u64) & mag_mask) & mag_mask) as i64)
                }
            } else {
                let enc = (1u64 << 63u32) | (((!val) as u64) & mag_mask);
                if ((enc >> 63u32) & 1u64) == 0u64 { (enc & mag_mask) as i64 } else { !((enc & mag_mask) as i64) }
            }) == val
        ) by (bit_vector)
            requires mag_mask == ((1u64 << 63u32) - 1) as u64;
        assert(((total_order_encode_spec(raw, 64) as u64) as i64) == total_order_encode_spec(raw, 64)) by (bit_vector);
    } else {
        let shift: u32 = (64 - width) as u32;
        let full_mask: u64 = ((1u64 << width) - 1) as u64;
        assert(
            (if ((raw >> w1) & 1u64) == 0u64 {
                ((((((raw & mag_mask) as i64) as u64) << shift) as i64) >> shift) == ((raw & mag_mask) as i64)
                    && ((raw & mag_mask) as i64) >= 0i64
                    && ((((raw & mag_mask) as i64) as u64) & mag_mask) == (raw & full_mask)
            } else {
                (((((!((raw & mag_mask) as i64)) as u64) << shift) as i64) >> shift) == !((raw & mag_mask) as i64)
                    && (!((raw & mag_mask) as i64)) < 0i64
                    && ((1u64 << w1) | (((!(!((raw & mag_mask) as i64))) as u64) & mag_mask)) == (raw & full_mask)
            })
        ) by (bit_vector)
            requires (width == 16 || width == 32), w1 == (width - 1) as u32, shift == (64 - width) as u32,
                     mag_mask == ((1u64 << w1) - 1) as u64, full_mask == ((1u64 << width) - 1) as u64;
        assert(
            (((((val as u64) << shift) as i64) >> shift) == val)
            ==> (if val >= 0i64 {
                let enc = (val as u64) & mag_mask;
                ((enc >> w1) & 1u64) == 0u64 && ((enc & mag_mask) as i64) == val
            } else {
                let enc = (1u64 << w1) | (((!val) as u64) & mag_mask);
                ((enc >> w1) & 1u64) == 1u64 && (!((enc & mag_mask) as i64)) == val
            })
        ) by (bit_vector)
            requires (width == 16 || width == 32), w1 == (width - 1) as u32, shift == (64 - width) as u32,
                     mag_mask == ((1u64 << w1) - 1) as u64;
    }
}

/// Pure-integer IEEE 754 `totalOrder` sign-magnitude -> signed two's-complement bijection.
#[inline]
pub fn total_order_encode(raw: u64, width: u32) -> (res: i64)
    requires
        width == 16 || width == 32 || width == 64,
    ensures
        res == total_order_encode_spec(raw, width),
        in_signed_width(res, width),
{
    let w1: u32 = width - 1;
    let mag_mask: u64 = if width == 16 {
        0x7FFFu64
    } else if width == 32 {
        0x7FFF_FFFFu64
    } else {
        0x7FFF_FFFF_FFFF_FFFFu64
    };
    proof {
        assert(mag_mask == ((1u64 << w1) - 1) as u64) by (bit_vector)
            requires (width == 16 && w1 == 15 && mag_mask == 0x7FFFu64)
                  || (width == 32 && w1 == 31 && mag_mask == 0x7FFF_FFFFu64)
                  || (width == 64 && w1 == 63 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64);
    }
    let sign: u64 = (raw >> w1) & 1;
    let mag: u64 = raw & mag_mask;
    proof {
        assert(mag <= 0x7FFF_FFFF_FFFF_FFFFu64) by (bit_vector)
            requires mag == (raw & mag_mask), mag_mask <= 0x7FFF_FFFF_FFFF_FFFFu64;
    }
    let res = if sign == 0 {
        mag as i64
    } else {
        !(mag as i64)
    };
    proof {
        lemma_total_order_bijection(raw, res, width);
    }
    res
}

/// Inverse of `total_order_encode`.
#[inline]
pub fn total_order_decode(val: i64, width: u32) -> (res: u64)
    requires
        width == 16 || width == 32 || width == 64,
    ensures
        res == total_order_decode_spec(val, width),
{
    let w1: u32 = width - 1;
    let mag_mask: u64 = if width == 16 {
        0x7FFFu64
    } else if width == 32 {
        0x7FFF_FFFFu64
    } else {
        0x7FFF_FFFF_FFFF_FFFFu64
    };
    proof {
        assert(mag_mask == ((1u64 << w1) - 1) as u64) by (bit_vector)
            requires (width == 16 && w1 == 15 && mag_mask == 0x7FFFu64)
                  || (width == 32 && w1 == 31 && mag_mask == 0x7FFF_FFFFu64)
                  || (width == 64 && w1 == 63 && mag_mask == 0x7FFF_FFFF_FFFF_FFFFu64);
    }
    if val >= 0 {
        (val as u64) & mag_mask
    } else {
        #[cfg_attr(verus_only, verifier::truncate)]
        let inv = (!val) as u64;
        (1u64 << w1) | (inv & mag_mask)
    }
}

#[inline]
pub const fn canonical_nan_bits(dtype: Dtype) -> (res: u64)
    ensures
        res == canonical_nan_bits_spec(dtype),
        (res & dtype.width_mask_spec()) == res,
{
    let res = match dtype {
        Dtype::F16 => 0x7E00u64,
        Dtype::BF16 => 0x7FC0u64,
        Dtype::F32 => 0x7FC0_0000u64,
        Dtype::F64 => 0x7FF8_0000_0000_0000u64,
        _ => 0u64,
    };
    proof {
        let wm = dtype.width_mask_spec();
        assert((res & wm) == res) by (bit_vector)
            requires (res == 0x7E00u64 && wm == 0xFFFFu64)
                  || (res == 0x7FC0u64 && wm == 0xFFFFu64)
                  || (res == 0x7FC0_0000u64 && wm == 0xFFFF_FFFFu64)
                  || (res == 0x7FF8_0000_0000_0000u64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64)
                  || res == 0u64;
    }
    res
}

pub open spec fn mantissa_bits_spec(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 10,
        Dtype::BF16 => 7,
        Dtype::F32 => 23,
        Dtype::F64 => 52,
        _ => 0,
    }
}

pub open spec fn exp_bits_spec(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 5,
        Dtype::BF16 => 8,
        Dtype::F32 => 8,
        Dtype::F64 => 11,
        _ => 0,
    }
}

pub open spec fn tz_header_bits_spec(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 => 3,
        Dtype::F32 => 5,
        Dtype::F64 => 6,
        _ => 0,
    }
}

#[inline]
pub(crate) const fn mantissa_bits(dtype: Dtype) -> (m: u32)
    ensures
        m == mantissa_bits_spec(dtype),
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
pub(crate) const fn exp_bits(dtype: Dtype) -> (eb: u32)
    ensures
        eb == exp_bits_spec(dtype),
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

#[inline]
const fn tz_header_bits(dtype: Dtype) -> (tb: u32)
    ensures
        tb == tz_header_bits_spec(dtype),
        tb <= 6,
{
    match dtype {
        Dtype::F16 => 4,
        Dtype::BF16 => 3,
        Dtype::F32 => 5,
        Dtype::F64 => 6,
        _ => 0,
    }
}

/// Pure functional specification of `soft_ieee_mul_i64` (zero axioms, 100% constructive).
pub open spec fn soft_ieee_mul_i64_spec(q: i64, scale_bits: u64, dtype: Dtype) -> u64 {
    let w = dtype.bit_width_spec();
    let m = mantissa_bits_spec(dtype);
    let eb = exp_bits_spec(dtype);
    let exp_mask: u64 = ((1u64 << eb) - 1) as u64;
    let s_exp: i32 = (((scale_bits >> m) & exp_mask) as u64) as i32;
    let s_sign: u64 = (scale_bits >> ((w - 1) as u32)) & 1u64;
    if q == 0 || s_exp <= 0 || s_exp >= exp_mask as i32 {
        0u64
    } else {
        let out_sign: u64 = (if q < 0 { 1u64 } else { 0u64 }) ^ s_sign;
        let aq: u128 = if q == i64::MIN {
            0x8000_0000_0000_0000u128
        } else if q < 0 {
            (-q) as u128
        } else {
            q as u128
        };
        let mant_mask: u64 = ((1u64 << m) - 1) as u64;
        let s_mant: u64 = scale_bits & mant_mask;
        let m_s: u128 = ((1u64 << m) | s_mant) as u128;
        let prod: u128 = (aq * m_s) as u128;
        let top: u32 = (u128_bit_depth_spec(prod) - 1) as u32;
        let sh: u32 = (top - m) as u32;
        let e_out0: i32 = (s_exp + (sh as i32)) as i32;
        let mant_full0: u64 = if sh == 0 {
            prod as u64
        } else {
            let q_part: u128 = prod >> (sh as u128);
            let rem: u128 = prod & (((1u128 << (sh as u128)) - 1) as u128);
            let half: u128 = 1u128 << ((sh - 1) as u128);
            let round_up: bool = rem > half || (rem == half && (q_part & 1u128) == 1u128);
            (q_part + (if round_up { 1u128 } else { 0u128 })) as u64
        };
        let (mant_full, e_out) = if mant_full0 >= (1u64 << ((m + 1) as u32)) {
            (mant_full0 >> 1u32, (e_out0 + 1) as i32)
        } else {
            (mant_full0, e_out0)
        };
        if e_out >= exp_mask as i32 {
            (out_sign << ((w - 1) as u32)) | (exp_mask << m)
        } else {
            (out_sign << ((w - 1) as u32)) | ((e_out as u64) << m) | (mant_full & mant_mask)
        }
    }
}

/// Pure-integer (zero FPU) IEEE 754 round-to-nearest-even product `(q as f{16,bf16,32,64}) * scale`
/// where `scale_bits` is a positive normal finite IEEE 754 float of type `dtype`.
///
/// Formally verified panic-free, overflow-free, AND exact against `soft_ieee_mul_i64_spec`!
pub fn soft_ieee_mul_i64(q: i64, scale_bits: u64, dtype: Dtype) -> (res: u64)
    requires
        dtype.is_float_spec(),
    ensures
        res == soft_ieee_mul_i64_spec(q, scale_bits, dtype),
        (res & dtype.width_mask_spec()) == res,
{
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask: u64 = if eb == 5 {
        0x1Fu64
    } else if eb == 8 {
        0xFFu64
    } else {
        0x7FFu64
    };
    proof {
        assert(exp_mask == ((1u64 << eb) - 1) as u64) by (bit_vector)
            requires (eb == 5 && exp_mask == 0x1Fu64)
                  || (eb == 8 && exp_mask == 0xFFu64)
                  || (eb == 11 && exp_mask == 0x7FFu64);
    }
    let s_exp_u: u64 = (scale_bits >> m) & exp_mask;
    proof {
        assert(s_exp_u <= 0x7FFu64) by (bit_vector)
            requires s_exp_u == ((scale_bits >> m) & exp_mask), exp_mask <= 0x7FFu64;
    }
    let s_exp: i32 = s_exp_u as i32;
    let s_sign: u64 = (scale_bits >> (w - 1)) & 1;
    if q == 0 || s_exp <= 0 || s_exp >= exp_mask as i32 {
        proof {
            let wm = dtype.width_mask_spec();
            assert((0u64 & wm) == 0u64) by (bit_vector);
        }
        return 0;
    }
    let out_sign: u64 = (if q < 0 { 1u64 } else { 0u64 }) ^ s_sign;
    proof {
        assert(out_sign <= 1u64) by (bit_vector)
            requires s_sign == ((scale_bits >> ((w - 1) as u32)) & 1u64),
                     out_sign == ((if q < 0i64 { 1u64 } else { 0u64 }) ^ s_sign);
    }
    let aq: u128 = if q == i64::MIN {
        0x8000_0000_0000_0000u128
    } else if q < 0 {
        (-q) as u128
    } else {
        q as u128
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
    proof {
        assert(mant_mask == ((1u64 << m) - 1) as u64) by (bit_vector)
            requires (m == 7 && mant_mask == 0x7Fu64)
                  || (m == 10 && mant_mask == 0x3FFu64)
                  || (m == 23 && mant_mask == 0x7F_FFFFu64)
                  || (m == 52 && mant_mask == 0x000F_FFFF_FFFF_FFFFu64);
    }
    let s_mant: u64 = scale_bits & mant_mask;
    let m_s: u128 = ((1u64 << m) | s_mant) as u128;

    proof {
        assert(1u128 <= aq && aq <= 0x8000_0000_0000_0000u128);
        assert((1u128 << (m as u128)) <= m_s && m_s < (1u128 << ((m + 1) as u128))) by (bit_vector)
            requires (m == 7 || m == 10 || m == 23 || m == 52),
                     mant_mask == ((1u64 << m) - 1) as u64,
                     s_mant == (scale_bits & mant_mask),
                     m_s == (((1u64 << m) | s_mant) as u128);
        assert(m_s <= 0x001F_FFFF_FFFF_FFFFu128) by (bit_vector)
            requires (m == 7 || m == 10 || m == 23 || m == 52),
                     mant_mask == ((1u64 << m) - 1) as u64,
                     s_mant == (scale_bits & mant_mask),
                     m_s == (((1u64 << m) | s_mant) as u128);
        assert(aq * m_s <= 0x8000_0000_0000_0000u128 * 0x001F_FFFF_FFFF_FFFFu128) by (nonlinear_arith)
            requires aq <= 0x8000_0000_0000_0000u128, m_s <= 0x001F_FFFF_FFFF_FFFFu128;
    }

    let prod: u128 = aq * m_s;
    let lz = u128_leading_zeros(prod);
    proof {
        // prod >= 1 * 2^m => top = 127 - lz >= m.
        // prod <= 2^63 * (2^(m+1) - 1) < 2^(64 + m) => top <= 63 + m => sh = top - m <= 63.
        assert(prod >= (1u128 << (m as u128))) by (nonlinear_arith)
            requires aq >= 1, m_s >= (1u128 << (m as u128)), prod == aq * m_s;
        let bound_k: u32 = (64 + m) as u32;
        assert(bound_k < 128);
        assert((1u128 << (bound_k as u128)) == 0x8000_0000_0000_0000u128 * (1u128 << ((m + 1) as u128))) by (bit_vector)
            requires (m == 7 || m == 10 || m == 23 || m == 52), bound_k == (64 + m) as u32;
        assert(prod < (1u128 << (bound_k as u128))) by (nonlinear_arith)
            requires aq <= 0x8000_0000_0000_0000u128,
                     m_s < (1u128 << ((m + 1) as u128)),
                     prod == aq * m_s,
                     (1u128 << (bound_k as u128)) == 0x8000_0000_0000_0000u128 * (1u128 << ((m + 1) as u128));
        assert((1u128 << (m as u128)) >= 1u128) by (bit_vector)
            requires (m == 7 || m == 10 || m == 23 || m == 52);
        assert(prod > 0);
        assert((127 - lz) >= m);
        assert((127 - lz) < bound_k);
        lemma_u128_lz_eq_bit_depth(prod, lz);
    }
    let top: u32 = 127 - lz;
    let sh: u32 = top - m;
    let mut e_out: i32 = s_exp + (sh as i32);

    let mut mant_full: u64 = if sh == 0 {
        proof {
            assert(prod < (1u128 << ((m + 1) as u128))) by {
                assert((127 - lz) < (m + 1) as u32);
                // If prod >= 2^(m+1), then 127 - lz >= m + 1, contradiction!
            };
            assert(prod < 0x1_0000_0000_0000_0000u128) by (bit_vector)
                requires (m == 7 || m == 10 || m == 23 || m == 52), prod < (1u128 << ((m + 1) as u128));
        }
        prod as u64
    } else {
        let q_part: u128 = prod >> (sh as u128);
        proof {
            assert((1u128 << (sh as u128)) >= 1u128) by (bit_vector)
                requires 1 <= sh <= 63;
        }
        let rem: u128 = prod & ((1u128 << (sh as u128)) - 1);
        let half: u128 = 1u128 << ((sh - 1) as u128);
        let round_up: bool = rem > half || (rem == half && (q_part & 1) == 1);
        proof {
            let top1: u32 = (top + 1) as u32;
            assert(top1 < 128);
            // prod < 2^(top + 1) => q_part = prod >> sh < 2^(m + 1) <= 2^53.
            assert(prod < (1u128 << (top1 as u128))) by {
                // Contrapositive of u128_leading_zeros ensures!
            };
            assert(
                (prod < (1u128 << (top1 as u128)))
                ==> ((prod >> (sh as u128)) < (1u128 << ((m + 1) as u128)))
            ) by (bit_vector)
                requires (m == 7 || m == 10 || m == 23 || m == 52),
                         1 <= sh <= 63, top == (m + sh) as u32, top1 == (top + 1) as u32;
            assert(q_part + 1 <= (1u128 << ((m + 1) as u128)));
            assert((1u128 << ((m + 1) as u128)) <= 0x0020_0000_0000_0000u128) by (bit_vector)
                requires (m == 7 || m == 10 || m == 23 || m == 52);
        }
        (q_part + (if round_up { 1u128 } else { 0u128 })) as u64
    };

    if mant_full >= (1u64 << (m + 1)) {
        mant_full >>= 1;
        e_out += 1;
    }
    if e_out >= exp_mask as i32 {
        let inf = (out_sign << (w - 1)) | (exp_mask << m);
        proof {
            let wm = dtype.width_mask_spec();
            assert((inf & wm) == inf) by (bit_vector)
                requires (w == 16 && m == 10 && eb == 5 && wm == 0xFFFFu64)
                      || (w == 16 && m == 7 && eb == 8 && wm == 0xFFFFu64)
                      || (w == 32 && m == 23 && eb == 8 && wm == 0xFFFF_FFFFu64)
                      || (w == 64 && m == 52 && eb == 11 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
                         out_sign <= 1, exp_mask == ((1u64 << eb) - 1) as u64,
                         inf == ((out_sign << ((w - 1) as u32)) | (exp_mask << m));
        }
        return inf;
    }
    let out = (out_sign << (w - 1)) | ((e_out as u64) << m) | (mant_full & mant_mask);
    proof {
        let wm = dtype.width_mask_spec();
        let eu = e_out as u64;
        assert((out & wm) == out) by (bit_vector)
            requires (w == 16 && m == 10 && eb == 5 && wm == 0xFFFFu64)
                  || (w == 16 && m == 7 && eb == 8 && wm == 0xFFFFu64)
                  || (w == 32 && m == 23 && eb == 8 && wm == 0xFFFF_FFFFu64)
                  || (w == 64 && m == 52 && eb == 11 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
                     out_sign <= 1, exp_mask == ((1u64 << eb) - 1) as u64,
                     mant_mask == ((1u64 << m) - 1) as u64,
                     eu < exp_mask,
                     out == ((out_sign << ((w - 1) as u32)) | (eu << m) | (mant_full & mant_mask));
    }
    out
}

/// Bit-exact `LPCodec1` sub-chunk float metadata:
/// prefix-coded kind (`0` = `TotalOrderTzSqueeze`, `10` = `DecimalScale`, `11` = `SignSplitCenteredMag`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloatTransformMeta {
    pub is_decimal_scale: bool,
    pub is_sign_mag: bool,
    pub tz: u32,
    pub e_min: u32,
    pub eff_width: u32,
    pub all_nans_canonical: bool,
    pub scale_bits: u64,
    pub all_ulp_zero: bool,
}

impl FloatTransformMeta {
    pub open spec fn wf(self, dtype: Dtype) -> bool {
        dtype.is_float_spec()
            && 1 <= self.eff_width <= 64
            && !(self.is_decimal_scale && self.is_sign_mag)
            && if self.is_decimal_scale {
                self.tz == 0
                    && self.e_min == 0
                    && (self.scale_bits & dtype.width_mask_spec()) == self.scale_bits
            } else if self.is_sign_mag {
                self.tz <= mantissa_bits_spec(dtype)
                    && self.eff_width == (dtype.bit_width_spec() - 1 - self.tz) as u32
                    && self.e_min == 0
                    && self.scale_bits < (1u64 << self.eff_width)
                    && self.all_ulp_zero
            } else {
                self.tz <= mantissa_bits_spec(dtype)
                    && self.eff_width == (dtype.bit_width_spec() - self.tz) as u32
                    && (self.e_min as u64) < (1u64 << exp_bits_spec(dtype))
                    && self.scale_bits == 0
                    && self.all_ulp_zero
            }
    }

    pub open spec fn decode_spec(
        bb: Seq<nat>,
        pos: int,
        dtype: Dtype,
        has_nodata_nan: bool,
    ) -> Option<(Self, int)> {
        if pos < 0 || pos + 1 > bb.len() || !dtype.is_float_spec() {
            None
        } else if bb[pos] != 0 {
            if pos + 2 > bb.len() {
                None
            } else if bb[pos + 1] == 0 {
                // `10`: DecimalScale
                let w = dtype.bit_width_spec() as nat;
                let after_body = pos + 2 + w + 6 + 1;
                if after_body > bb.len() {
                    None
                } else {
                    let scale_bits = wbits(bb, pos + 2, w) as u64;
                    let eff_width = (wbits(bb, pos + 2 + w, 6) as u32 + 1) as u32;
                    let all_ulp_zero = bb[pos + 2 + w + 6] != 0;
                    if eff_width > 64 {
                        None
                    } else if has_nodata_nan {
                        if after_body + 1 > bb.len() {
                            None
                        } else {
                            Some((
                                Self {
                                    is_decimal_scale: true,
                                    is_sign_mag: false,
                                    tz: 0,
                                    e_min: 0,
                                    eff_width,
                                    all_nans_canonical: bb[after_body] != 0,
                                    scale_bits,
                                    all_ulp_zero,
                                },
                                after_body + 1,
                            ))
                        }
                    } else {
                        Some((
                            Self {
                                is_decimal_scale: true,
                                is_sign_mag: false,
                                tz: 0,
                                e_min: 0,
                                eff_width,
                                all_nans_canonical: true,
                                scale_bits,
                                all_ulp_zero,
                            },
                            after_body,
                        ))
                    }
                }
            } else {
                // `11`: SignSplitCenteredMag
                let tb = tz_header_bits_spec(dtype) as nat;
                if pos + 2 + tb > bb.len() {
                    None
                } else {
                    let tz = wbits(bb, pos + 2, tb) as u32;
                    if tz > mantissa_bits_spec(dtype) {
                        None
                    } else {
                        let eff_width = (dtype.bit_width_spec() - 1 - tz) as u32;
                        let after_body = pos + 2 + tb + (eff_width as nat);
                        if after_body > bb.len() {
                            None
                        } else {
                            let mag_ref = wbits(bb, pos + 2 + tb, eff_width as nat) as u64;
                            if has_nodata_nan {
                                if after_body + 1 > bb.len() {
                                    None
                                } else {
                                    Some((
                                        Self {
                                            is_decimal_scale: false,
                                            is_sign_mag: true,
                                            tz,
                                            e_min: 0,
                                            eff_width,
                                            all_nans_canonical: bb[after_body] != 0,
                                            scale_bits: mag_ref,
                                            all_ulp_zero: true,
                                        },
                                        after_body + 1,
                                    ))
                                }
                            } else {
                                Some((
                                    Self {
                                        is_decimal_scale: false,
                                        is_sign_mag: true,
                                        tz,
                                        e_min: 0,
                                        eff_width,
                                        all_nans_canonical: true,
                                        scale_bits: mag_ref,
                                        all_ulp_zero: true,
                                    },
                                    after_body,
                                ))
                            }
                        }
                    }
                }
            }
        } else {
            // `0`: TotalOrderTzSqueeze
            let tb = tz_header_bits_spec(dtype) as nat;
            let eb = exp_bits_spec(dtype) as nat;
            let after_body = pos + 1 + tb + eb;
            if after_body > bb.len() {
                None
            } else {
                let tz = wbits(bb, pos + 1, tb) as u32;
                if tz > mantissa_bits_spec(dtype) {
                    None
                } else {
                    let e_min = wbits(bb, pos + 1 + tb, eb) as u32;
                    let eff_width = (dtype.bit_width_spec() - tz) as u32;
                    if has_nodata_nan {
                        if after_body + 1 > bb.len() {
                            None
                        } else {
                            Some((
                                Self {
                                    is_decimal_scale: false,
                                    is_sign_mag: false,
                                    tz,
                                    e_min,
                                    eff_width,
                                    all_nans_canonical: bb[after_body] != 0,
                                    scale_bits: 0,
                                    all_ulp_zero: true,
                                },
                                after_body + 1,
                            ))
                        }
                    } else {
                        Some((
                            Self {
                                is_decimal_scale: false,
                                is_sign_mag: false,
                                tz,
                                e_min,
                                eff_width,
                                all_nans_canonical: true,
                                scale_bits: 0,
                                all_ulp_zero: true,
                            },
                            after_body,
                        ))
                    }
                }
            }
        }
    }

    #[cfg_attr(verus_only, verifier::rlimit(25))]
    fn write_decimal(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool)
        requires
            old(writer).wf(),
            self.wf(dtype),
            self.is_decimal_scale,
            !has_nodata_nan ==> self.all_nans_canonical,
        ensures
            final(writer).wf(),
            old(writer).bits().len() <= final(writer).bits().len(),
            final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
            forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb)
                && 0 <= p
                && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
                && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                    =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
                ==> Self::decode_spec(bb, p, dtype, has_nodata_nan)
                    == Some((*self, p + (final(writer).bits().len() - old(writer).bits().len()))),
    {
        let ghost w0 = writer.bits();
        let w = dtype.bit_width();
        writer.write_bit(true);
        writer.write_bit(false);
        writer.write_bits(self.scale_bits, w);
        writer.write_bits((self.eff_width - 1) as u64, 6);
        writer.write_bit(self.all_ulp_zero);
        if has_nodata_nan {
            writer.write_bit(self.all_nans_canonical);
        }
        let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
        proof {
            vstd::arithmetic::power2::lemma2_to64();
            lemma_bits_of(self.scale_bits as nat, w as nat);
            lemma_bits_of((self.eff_width - 1) as nat, 6);
            let sb = self.scale_bits;
            let wm = dtype.width_mask_spec();
            if w < 64 {
                lemma_pow2_eq_u64_shift(w);
                assert(sb < (1u64 << w)) by (bit_vector)
                    requires (w == 16 && wm == 0xFFFFu64 || w == 32 && wm == 0xFFFF_FFFFu64),
                             (sb & wm) == sb;
                assert((self.scale_bits as nat) < vstd::arithmetic::power2::pow2(w as nat));
            } else {
                assert((self.scale_bits as nat) < vstd::arithmetic::power2::pow2(64));
            }
            vstd::arithmetic::div_mod::lemma_small_mod(self.scale_bits as nat, vstd::arithmetic::power2::pow2(w as nat));
            vstd::arithmetic::div_mod::lemma_small_mod((self.eff_width - 1) as nat, vstd::arithmetic::power2::pow2(6));
            assert(cw[0] == 1nat);
            assert(cw[1] == 0nat);
            assert(cw.subrange(2, 2 + w as int) =~= bits_of(self.scale_bits as nat, w as nat));
            assert(cw.subrange(2 + w as int, 8 + w as int) =~= bits_of((self.eff_width - 1) as nat, 6));
            assert(cw[8 + w as int] == (if self.all_ulp_zero { 1nat } else { 0nat }));
            if has_nodata_nan {
                assert(cw[9 + w as int] == (if self.all_nans_canonical { 1nat } else { 0nat }));
            }
            assert forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
            implies Self::decode_spec(bb, p, dtype, has_nodata_nan) == Some((*self, p + cw.len())) by {
                assert(bb[p] == cw[0]);
                assert(bb[p + 1] == cw[1]);
                assert(bb.subrange(p + 2, p + 2 + w as int) =~= bits_of(self.scale_bits as nat, w as nat));
                lemma_wbits_bits_of(bb, p + 2, self.scale_bits, w as nat);
                assert(wbits(bb, p + 2, w as nat) == self.scale_bits as nat);
                assert(bb.subrange(p + 2 + w as int, p + 8 + w as int) =~= bits_of((self.eff_width - 1) as nat, 6));
                lemma_wbits_bits_of(bb, p + 2 + w as int, (self.eff_width - 1) as u64, 6);
                assert(wbits(bb, p + 2 + w as int, 6) == (self.eff_width - 1) as nat);
                assert(bb[p + 8 + w as int] == cw[8 + w as int]);
                if has_nodata_nan {
                    assert(bb[p + 9 + w as int] == cw[9 + w as int]);
                }
            };
        }
    }

    #[cfg_attr(verus_only, verifier::rlimit(80))]
    fn write_sign_mag(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool)
        requires
            old(writer).wf(),
            self.wf(dtype),
            self.is_sign_mag,
            !has_nodata_nan ==> self.all_nans_canonical,
        ensures
            final(writer).wf(),
            old(writer).bits().len() <= final(writer).bits().len(),
            final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
            forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb)
                && 0 <= p
                && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
                && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                    =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
                ==> Self::decode_spec(bb, p, dtype, has_nodata_nan)
                    == Some((*self, p + (final(writer).bits().len() - old(writer).bits().len()))),
    {
        let ghost w0 = writer.bits();
        let tb = tz_header_bits(dtype);
        let ew = self.eff_width;
        writer.write_bit(true);
        writer.write_bit(true);
        writer.write_bits(self.tz as u64, tb);
        writer.write_bits(self.scale_bits, ew);
        if has_nodata_nan {
            writer.write_bit(self.all_nans_canonical);
        }
        let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
        proof {
            vstd::arithmetic::power2::lemma2_to64();
            lemma_bits_of(self.tz as nat, tb as nat);
            lemma_bits_of(self.scale_bits as nat, ew as nat);
            lemma_pow2_eq_u64_shift(tb);
            lemma_pow2_eq_u64_shift(ew);
            let tz_v = self.tz;
            assert((tz_v as u64) < (1u64 << tb)) by (bit_vector)
                requires (tb == 4 && tz_v <= 10) || (tb == 3 && tz_v <= 7)
                      || (tb == 5 && tz_v <= 23) || (tb == 6 && tz_v <= 52);
            assert((self.tz as nat) < vstd::arithmetic::power2::pow2(tb as nat));
            assert((self.scale_bits as nat) < vstd::arithmetic::power2::pow2(ew as nat));
            vstd::arithmetic::div_mod::lemma_small_mod(self.tz as nat, vstd::arithmetic::power2::pow2(tb as nat));
            vstd::arithmetic::div_mod::lemma_small_mod(self.scale_bits as nat, vstd::arithmetic::power2::pow2(ew as nat));
            assert(cw[0] == 1nat);
            assert(cw[1] == 1nat);
            assert(cw.subrange(2, 2 + tb as int) =~= bits_of(self.tz as nat, tb as nat));
            assert(cw.subrange(2 + tb as int, 2 + tb as int + ew as int) =~= bits_of(self.scale_bits as nat, ew as nat));
            if has_nodata_nan {
                assert(cw[2 + tb as int + ew as int] == (if self.all_nans_canonical { 1nat } else { 0nat }));
            }
            assert forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
            implies Self::decode_spec(bb, p, dtype, has_nodata_nan) == Some((*self, p + cw.len())) by {
                assert(bb[p] == cw[0]);
                assert(bb[p + 1] == cw[1]);
                assert(bb.subrange(p + 2, p + 2 + tb as int) =~= bits_of(self.tz as nat, tb as nat));
                lemma_wbits_bits_of(bb, p + 2, self.tz as u64, tb as nat);
                assert(wbits(bb, p + 2, tb as nat) == self.tz as nat);
                assert(bb.subrange(p + 2 + tb as int, p + 2 + tb as int + ew as int) =~= bits_of(self.scale_bits as nat, ew as nat));
                lemma_wbits_bits_of(bb, p + 2 + tb as int, self.scale_bits, ew as nat);
                assert(wbits(bb, p + 2 + tb as int, ew as nat) == self.scale_bits as nat);
                if has_nodata_nan {
                    assert(bb[p + 2 + tb as int + ew as int] == cw[2 + tb as int + ew as int]);
                }
            };
        }
    }

    fn write_tz_squeeze(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool)
        requires
            old(writer).wf(),
            self.wf(dtype),
            !self.is_decimal_scale,
            !self.is_sign_mag,
            !has_nodata_nan ==> self.all_nans_canonical,
        ensures
            final(writer).wf(),
            old(writer).bits().len() <= final(writer).bits().len(),
            final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
            forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb)
                && 0 <= p
                && p + (final(writer).bits().len() - old(writer).bits().len()) <= bb.len()
                && bb.subrange(p, p + (final(writer).bits().len() - old(writer).bits().len()))
                    =~= final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int)
                ==> Self::decode_spec(bb, p, dtype, has_nodata_nan)
                    == Some((*self, p + (final(writer).bits().len() - old(writer).bits().len()))),
    {
        let ghost w0 = writer.bits();
        let tb = tz_header_bits(dtype);
        let eb = exp_bits(dtype);
        writer.write_bit(false);
        writer.write_bits(self.tz as u64, tb);
        writer.write_bits(self.e_min as u64, eb);
        if has_nodata_nan {
            writer.write_bit(self.all_nans_canonical);
        }
        let ghost cw = writer.bits().subrange(w0.len() as int, writer.bits().len() as int);
        proof {
            vstd::arithmetic::power2::lemma2_to64();
            lemma_bits_of(self.tz as nat, tb as nat);
            lemma_bits_of(self.e_min as nat, eb as nat);
            lemma_pow2_eq_u64_shift(tb);
            lemma_pow2_eq_u64_shift(eb);
            let tz_v = self.tz;
            assert((tz_v as u64) < (1u64 << tb)) by (bit_vector)
                requires (tb == 4 && tz_v <= 10) || (tb == 3 && tz_v <= 7)
                      || (tb == 5 && tz_v <= 23) || (tb == 6 && tz_v <= 52);
            assert((self.tz as nat) < vstd::arithmetic::power2::pow2(tb as nat));
            assert((self.e_min as nat) < vstd::arithmetic::power2::pow2(eb as nat));
            vstd::arithmetic::div_mod::lemma_small_mod(self.tz as nat, vstd::arithmetic::power2::pow2(tb as nat));
            vstd::arithmetic::div_mod::lemma_small_mod(self.e_min as nat, vstd::arithmetic::power2::pow2(eb as nat));
            assert(cw[0] == 0nat);
            assert(cw.subrange(1, 1 + tb as int) =~= bits_of(self.tz as nat, tb as nat));
            assert(cw.subrange(1 + tb as int, 1 + tb as int + eb as int) =~= bits_of(self.e_min as nat, eb as nat));
            if has_nodata_nan {
                assert(cw[1 + tb as int + eb as int] == (if self.all_nans_canonical { 1nat } else { 0nat }));
            }
            assert forall|bb: Seq<nat>, p: int|
                #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
                is_bits(bb) && 0 <= p && p + cw.len() <= bb.len() && bb.subrange(p, p + cw.len()) =~= cw
            implies Self::decode_spec(bb, p, dtype, has_nodata_nan) == Some((*self, p + cw.len())) by {
                assert(bb[p] == cw[0]);
                assert(bb.subrange(p + 1, p + 1 + tb as int) =~= bits_of(self.tz as nat, tb as nat));
                lemma_wbits_bits_of(bb, p + 1, self.tz as u64, tb as nat);
                assert(wbits(bb, p + 1, tb as nat) == self.tz as nat);
                assert(bb.subrange(p + 1 + tb as int, p + 1 + tb as int + eb as int) =~= bits_of(self.e_min as nat, eb as nat));
                lemma_wbits_bits_of(bb, p + 1 + tb as int, self.e_min as u64, eb as nat);
                assert(wbits(bb, p + 1 + tb as int, eb as nat) == self.e_min as nat);
                if has_nodata_nan {
                    assert(bb[p + 1 + tb as int + eb as int] == cw[1 + tb as int + eb as int]);
                }
            };
        }
    }

    #[verifier::opaque]
    pub open spec fn cw_ok(self, cw: Seq<nat>, dtype: Dtype, has_nodata_nan: bool) -> bool {
        forall|bb: Seq<nat>, p: int|
            #![trigger Self::decode_spec(bb, p, dtype, has_nodata_nan)]
            is_bits(bb)
            && 0 <= p
            && p + cw.len() <= bb.len()
            && bb.subrange(p, p + cw.len()) =~= cw
            ==> Self::decode_spec(bb, p, dtype, has_nodata_nan) == Some((self, p + cw.len()))
    }

    pub proof fn lemma_cw_decode(
        self,
        bb: Seq<nat>,
        p: int,
        cw: Seq<nat>,
        dtype: Dtype,
        has_nodata_nan: bool,
    )
        requires
            self.cw_ok(cw, dtype, has_nodata_nan),
            is_bits(bb),
            0 <= p,
            p + cw.len() <= bb.len(),
            bb.subrange(p, p + cw.len()) =~= cw,
        ensures
            Self::decode_spec(bb, p, dtype, has_nodata_nan) == Some((self, p + cw.len())),
    {
        reveal(FloatTransformMeta::cw_ok);
    }

    pub fn write(&self, writer: &mut BitWriter, dtype: Dtype, has_nodata_nan: bool)
        requires
            old(writer).wf(),
            self.wf(dtype),
            !has_nodata_nan ==> self.all_nans_canonical,
        ensures
            final(writer).wf(),
            old(writer).bits().len() <= final(writer).bits().len(),
            final(writer).bits().subrange(0, old(writer).bits().len() as int) =~= old(writer).bits(),
            self.cw_ok(
                final(writer).bits().subrange(old(writer).bits().len() as int, final(writer).bits().len() as int),
                dtype,
                has_nodata_nan,
            ),
    {
        if self.is_decimal_scale {
            self.write_decimal(writer, dtype, has_nodata_nan);
        } else if self.is_sign_mag {
            self.write_sign_mag(writer, dtype, has_nodata_nan);
        } else {
            self.write_tz_squeeze(writer, dtype, has_nodata_nan);
        }
        proof { reveal(FloatTransformMeta::cw_ok); }
    }

    pub fn read(
        reader: &mut BitReader<'_>,
        dtype: Dtype,
        has_nodata_nan: bool,
    ) -> (res: Result<Self, LpcodecError>)
        requires
            old(reader).wf(),
            dtype.is_float_spec(),
        ensures
            final(reader).wf(),
            final(reader).data_spec() == old(reader).data_spec(),
            match res {
                Ok(m) => {
                    m.wf(dtype)
                    && Self::decode_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, dtype, has_nodata_nan)
                        == Some((m, final(reader).pos() as int))
                }
                Err(_) => {
                    Self::decode_spec(bytes_bits(old(reader).data_spec()), old(reader).pos() as int, dtype, has_nodata_nan).is_none()
                }
            },
    {
        let ghost bb = bytes_bits(reader.data_spec());
        proof { lemma_bytes_bits(reader.data_spec()); }

        let prefix0 = reader.read_bit()?;
        let (is_decimal_scale, is_sign_mag, tz, e_min, eff_width, scale_bits, all_ulp_zero) = if prefix0 {
            let prefix1 = reader.read_bit()?;
            if !prefix1 {
                let w = dtype.bit_width();
                let ghost p_sb = reader.pos();
                let scale_bits = reader.read_bits(w)?;
                proof {
                    lemma_wbits_bound(bb, p_sb as int, w as nat);
                    let wm = dtype.width_mask_spec();
                    if w < 64 {
                        lemma_pow2_eq_u64_shift(w);
                        assert((scale_bits & wm) == scale_bits) by (bit_vector)
                            requires (w == 16 && wm == 0xFFFFu64 || w == 32 && wm == 0xFFFF_FFFFu64),
                                     scale_bits < (1u64 << w);
                    } else {
                        assert((scale_bits & wm) == scale_bits) by (bit_vector)
                            requires wm == 0xFFFF_FFFF_FFFF_FFFFu64;
                    }
                }
                let ghost p_ew = reader.pos();
                let ew_m1_u64 = reader.read_bits(6)?;
                proof {
                    lemma_wbits_bound(bb, p_ew as int, 6nat);
                    lemma_pow2_eq_u64_shift(6);
                    assert((1u64 << 6u32) == 64u64) by (bit_vector);
                }
                let ew_m1 = ew_m1_u64 as u32;
                let eff_width = ew_m1 + 1;
                if eff_width > 64 {
                    return Err(LpcodecError::InvalidHeader("invalid decimal q width"));
                }
                let all_ulp_zero = reader.read_bit()?;
                (true, false, 0u32, 0u32, eff_width, scale_bits, all_ulp_zero)
            } else {
                let tb = tz_header_bits(dtype);
                let ghost p_tz = reader.pos();
                let tz_u64 = reader.read_bits(tb)?;
                proof {
                    lemma_wbits_bound(bb, p_tz as int, tb as nat);
                    lemma_pow2_eq_u64_shift(tb);
                    assert((1u64 << tb) <= 64u64) by (bit_vector)
                        requires tb <= 6;
                }
                let tz = tz_u64 as u32;
                if tz > mantissa_bits(dtype) {
                    return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
                }
                let eff_width = dtype.bit_width() - 1 - tz;
                let ghost p_mr = reader.pos();
                let mag_ref = reader.read_bits(eff_width)?;
                proof {
                    lemma_wbits_bound(bb, p_mr as int, eff_width as nat);
                    lemma_pow2_eq_u64_shift(eff_width);
                }
                (false, true, tz, 0u32, eff_width, mag_ref, true)
            }
        } else {
            let tb = tz_header_bits(dtype);
            let ghost p_tz = reader.pos();
            let tz_u64 = reader.read_bits(tb)?;
            proof {
                lemma_wbits_bound(bb, p_tz as int, tb as nat);
                lemma_pow2_eq_u64_shift(tb);
                assert((1u64 << tb) <= 64u64) by (bit_vector)
                    requires tb <= 6;
            }
            let tz = tz_u64 as u32;
            if tz > mantissa_bits(dtype) {
                return Err(LpcodecError::InvalidHeader("tz exceeds mantissa width"));
            }
            let eb = exp_bits(dtype);
            let ghost p_em = reader.pos();
            let e_min_u64 = reader.read_bits(eb)?;
            proof {
                lemma_wbits_bound(bb, p_em as int, eb as nat);
                lemma_pow2_eq_u64_shift(eb);
                assert((1u64 << eb) <= 2048u64) by (bit_vector)
                    requires eb == 5 || eb == 8 || eb == 11;
            }
            let e_min = e_min_u64 as u32;
            (false, false, tz, e_min, dtype.bit_width() - tz, 0u64, true)
        };
        let all_nans_canonical = if has_nodata_nan {
            reader.read_bit()?
        } else {
            true
        };
        Ok(Self {
            is_decimal_scale,
            is_sign_mag,
            tz,
            e_min,
            eff_width,
            all_nans_canonical,
            scale_bits,
            all_ulp_zero,
        })
    }
}

/// Exact bitvector round-trip lemma for `TotalOrderTzSqueeze` forward -> inverse on one valid element.
pub proof fn lemma_tz_squeeze_elem_roundtrip(
    raw: u64,
    dtype: Dtype,
    tz: u32,
    e_min: u32,
)
    requires
        dtype.is_float_spec(),
        (raw & dtype.width_mask_spec()) == raw,
        tz <= mantissa_bits_spec(dtype),
        (e_min as u64) < (1u64 << exp_bits_spec(dtype)),
        ({
            let w = dtype.bit_width_spec();
            let m = mantissa_bits_spec(dtype);
            let mag_mask = ((1u64 << ((w - 1) as u32)) - 1) as u64;
            let mag = raw & mag_mask;
            let mag_s = mag >> tz;
            let m_eff = (m - tz) as u32;
            let offset_s: u64 = if e_min > 0 { (((e_min as u64) << m_eff) - 1) as u64 } else { 0u64 };
            (mag_s << tz) == mag && (mag_s == 0 || mag_s > offset_s)
        }),
    ensures
        ({
            let w = dtype.bit_width_spec();
            let m = mantissa_bits_spec(dtype);
            let eff_w = (w - tz) as u32;
            let mag_mask = ((1u64 << ((w - 1) as u32)) - 1) as u64;
            let sign = (raw >> ((w - 1) as u32)) & 1u64;
            let mag_s = (raw & mag_mask) >> tz;
            let m_eff = (m - tz) as u32;
            let offset_s: u64 = if e_min > 0 { (((e_min as u64) << m_eff) - 1) as u64 } else { 0u64 };
            let mag_sq: u64 = if mag_s == 0 { 0u64 } else { (mag_s - offset_s) as u64 };
            let mapped: i64 = if sign == 0 { mag_sq as i64 } else { !(mag_sq as i64) };
            let (dec_sign, dec_mag_sq): (u64, u64) = if mapped >= 0 { (0u64, mapped as u64) } else { (1u64, (!mapped) as u64) };
            let dec_mag_s: u64 = if dec_mag_sq == 0 { 0u64 } else { add(dec_mag_sq, offset_s) };
            let mag_s_limit: u64 = 1u64 << ((eff_w - 1) as u32);
            in_signed_width(mapped, eff_w)
                && dec_mag_s < mag_s_limit
                && (((dec_sign << ((w - 1) as u32)) | (dec_mag_s << tz)) == raw)
        }),
{
    let w = dtype.bit_width_spec();
    let m = mantissa_bits_spec(dtype);
    let eb = exp_bits_spec(dtype);
    let wm = dtype.width_mask_spec();
    let eff_w = (w - tz) as u32;
    let w1 = (w - 1) as u32;
    let ew1 = (eff_w - 1) as u32;
    let mag_mask = ((1u64 << w1) - 1) as u64;
    let sign = (raw >> w1) & 1u64;
    let mag = raw & mag_mask;
    let mag_s = mag >> tz;
    let m_eff = (m - tz) as u32;
    let offset_s: u64 = if e_min > 0 { (((e_min as u64) << m_eff) - 1) as u64 } else { 0u64 };
    let mag_sq: u64 = if mag_s == 0 { 0u64 } else { sub(mag_s, offset_s) };
    assert(mag_s > offset_s ==> sub(mag_s, offset_s) == (mag_s - offset_s) as u64) by (bit_vector);
    let mapped: i64 = if sign == 0 { mag_sq as i64 } else { !(mag_sq as i64) };
    let dec_sign: u64 = if mapped >= 0 { 0u64 } else { 1u64 };
    let dec_mag_sq: u64 = if mapped >= 0 { mapped as u64 } else { (!mapped) as u64 };
    let dec_mag_s: u64 = if dec_mag_sq == 0 { 0u64 } else { add(dec_mag_sq, offset_s) };
    let mag_s_limit: u64 = 1u64 << ew1;
    let sh: u32 = (64 - eff_w) as u32;

    assert(
        mag_s < mag_s_limit
        && mag_sq < mag_s_limit
        && dec_sign == sign
        && dec_mag_sq == mag_sq
        && dec_mag_s == mag_s
        && ((dec_sign << w1) | (dec_mag_s << tz)) == raw
        && (((mapped as u64) as i64) == mapped)
        && (eff_w == 64 || ((((mapped as u64) << sh) as i64) >> sh) == mapped)
    ) by (bit_vector)
        requires
            (w == 16 && m == 10 && eb == 5 && wm == 0xFFFFu64)
            || (w == 16 && m == 7 && eb == 8 && wm == 0xFFFFu64)
            || (w == 32 && m == 23 && eb == 8 && wm == 0xFFFF_FFFFu64)
            || (w == 64 && m == 52 && eb == 11 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
            (raw & wm) == raw,
            tz <= m,
            eff_w == (w - tz) as u32,
            w1 == (w - 1) as u32,
            ew1 == (eff_w - 1) as u32,
            sh == (64 - eff_w) as u32,
            mag_mask == ((1u64 << w1) - 1) as u64,
            sign == ((raw >> w1) & 1u64),
            mag == (raw & mag_mask),
            mag_s == (mag >> tz),
            (mag_s << tz) == mag,
            m_eff == (m - tz) as u32,
            (e_min as u64) < (1u64 << eb),
            offset_s == (if e_min > 0 { (((e_min as u64) << m_eff) - 1) as u64 } else { 0u64 }),
            (mag_s == 0 || mag_s > offset_s),
            mag_sq == (if mag_s == 0 { 0u64 } else { sub(mag_s, offset_s) }),
            mapped == (if sign == 0 { mag_sq as i64 } else { !(mag_sq as i64) }),
            dec_sign == (if mapped >= 0 { 0u64 } else { 1u64 }),
            dec_mag_sq == (if mapped >= 0 { mapped as u64 } else { (!mapped) as u64 }),
            dec_mag_s == (if dec_mag_sq == 0 { 0u64 } else { add(dec_mag_sq, offset_s) }),
            mag_s_limit == (1u64 << ew1);
}

/// Exact single-element round-trip lemma for `DecimalScale` forward -> inverse on one valid element.
pub proof fn lemma_decimal_scale_elem_roundtrip(
    raw: u64,
    q: i64,
    scale_bits: u64,
    dtype: Dtype,
)
    requires
        dtype.is_float_spec(),
        (raw & dtype.width_mask_spec()) == raw,
    ensures
        ({
            let w = dtype.bit_width_spec();
            let hat = soft_ieee_mul_i64_spec(q, scale_bits, dtype);
            let err = wrap_sub_spec(total_order_encode_spec(raw, w), total_order_encode_spec(hat, w), w);
            let ord = wrap_add_spec(total_order_encode_spec(hat, w), err, w);
            in_signed_width(err, w)
                && total_order_decode_spec(ord, w) == raw
                && (err == 0 ==> ((hat & dtype.width_mask_spec()) == hat ==> hat == raw))
        }),
{
    let w = dtype.bit_width_spec();
    let hat = soft_ieee_mul_i64_spec(q, scale_bits, dtype);
    let e_raw = total_order_encode_spec(raw, w);
    let e_hat = total_order_encode_spec(hat, w);
    lemma_total_order_bijection(raw, e_raw, w);
    lemma_total_order_bijection(hat, e_hat, w);
    lemma_wrap_add_sub_inverse(e_raw, e_hat, w);
    let err = wrap_sub_spec(e_raw, e_hat, w);
    let ord = wrap_add_spec(e_hat, err, w);
    assert(in_signed_width(err, w)) by {
        let diff = sub(e_raw as u64, e_hat as u64);
        if w == 64 {
            assert(((err as u64) as i64) == err) by (bit_vector);
        } else {
            let sh: u32 = (64 - w) as u32;
            assert(((((((diff << sh) as i64) >> sh) as u64) << sh) as i64) >> sh == (((diff << sh) as i64) >> sh)) by (bit_vector)
                requires (w == 16 || w == 32), sh == (64 - w) as u32;
        }
    };
    assert(ord == e_raw);
    assert(total_order_decode_spec(ord, w) == raw) by {
        let wm = dtype.width_mask_spec();
        if w == 64 {
            assert(total_order_decode_spec(e_raw, 64) == raw);
        } else {
            assert((raw & (((1u64 << w) - 1) as u64)) == raw) by (bit_vector)
                requires (w == 16 && wm == 0xFFFFu64 || w == 32 && wm == 0xFFFF_FFFFu64),
                         (raw & wm) == raw;
        }
    };
    if err == 0 {
        assert(wrap_add_spec(e_hat, 0, w) == e_hat) by {
            crate::subexp::lemma_wrap_add_sub_inverse(e_hat, 0, w);
            assert(add(e_hat as u64, 0u64) == e_hat as u64) by (bit_vector);
        };
        assert(e_hat == e_raw);
        if (hat & dtype.width_mask_spec()) == hat {
            let wm = dtype.width_mask_spec();
            if w < 64 {
                assert((hat & (((1u64 << w) - 1) as u64)) == hat) by (bit_vector)
                    requires (w == 16 && wm == 0xFFFFu64 || w == 32 && wm == 0xFFFF_FFFFu64),
                             (hat & wm) == hat;
            }
            assert(total_order_decode_spec(e_hat, w) == hat);
            assert(hat == raw);
        }
    }
}

/// Exact bitvector round-trip lemma for `SignSplitCenteredMag` forward -> inverse on one valid element.
pub proof fn lemma_sign_mag_elem_roundtrip(
    raw: u64,
    dtype: Dtype,
    tz: u32,
    mag_ref: u64,
)
    requires
        dtype.is_float_spec(),
        (raw & dtype.width_mask_spec()) == raw,
        tz <= mantissa_bits_spec(dtype),
        ({
            let w = dtype.bit_width_spec();
            let mag_mask = ((1u64 << ((w - 1) as u32)) - 1) as u64;
            let mag = raw & mag_mask;
            ((mag >> tz) << tz) == mag
        }),
        mag_ref < (1u64 << ((dtype.bit_width_spec() - 1 - tz) as u32)),
    ensures
        ({
            let w = dtype.bit_width_spec();
            let eff_w = (w - 1 - tz) as u32;
            let mag_mask = ((1u64 << ((w - 1) as u32)) - 1) as u64;
            let sign_b: bool = ((raw >> ((w - 1) as u32)) & 1u64) != 0u64;
            let mag_s: u64 = (raw & mag_mask) >> tz;
            let mapped: i64 = wrap_sub_spec(mag_s as i64, mag_ref as i64, eff_w);
            let dec_sign: u64 = if sign_b { 1u64 } else { 0u64 };
            let mag_mask_s: u64 = ((1u64 << eff_w) - 1) as u64;
            let dec_mag_s: u64 = (wrap_add_spec(mapped, mag_ref as i64, eff_w) as u64) & mag_mask_s;
            in_signed_width(mapped, eff_w)
                && (((dec_sign << ((w - 1) as u32)) | (dec_mag_s << tz)) == raw)
        }),
{
    let w = dtype.bit_width_spec();
    let m = mantissa_bits_spec(dtype);
    let wm = dtype.width_mask_spec();
    let w1: u32 = (w - 1) as u32;
    let eff_w: u32 = (w - 1 - tz) as u32;
    let sh: u32 = (64 - eff_w) as u32;
    let mag_mask: u64 = ((1u64 << w1) - 1) as u64;
    let sign_b: bool = ((raw >> w1) & 1u64) != 0u64;
    let mag: u64 = raw & mag_mask;
    let mag_s: u64 = mag >> tz;
    let mapped: i64 = wrap_sub_spec(mag_s as i64, mag_ref as i64, eff_w);
    let dec_sign: u64 = if sign_b { 1u64 } else { 0u64 };
    let mag_mask_s: u64 = ((1u64 << eff_w) - 1) as u64;
    let sum_ext: i64 = wrap_add_spec(mapped, mag_ref as i64, eff_w);
    let dec_mag_s: u64 = (sum_ext as u64) & mag_mask_s;

    assert(1u64 <= (1u64 << w1) && 1u64 <= (1u64 << eff_w)) by (bit_vector)
        requires
            (w == 16 && m == 10)
            || (w == 16 && m == 7)
            || (w == 32 && m == 23)
            || (w == 64 && m == 52),
            tz <= m,
            w1 == sub(w, 1u32),
            eff_w == sub(w1, tz);

    assert(mag_mask == sub(1u64 << w1, 1u64));
    assert(mag_mask_s == sub(1u64 << eff_w, 1u64));

    assert(1 <= eff_w && eff_w <= 63 && mag_s < (1u64 << eff_w)) by (bit_vector)
        requires
            (w == 16 && m == 10)
            || (w == 16 && m == 7)
            || (w == 32 && m == 23)
            || (w == 64 && m == 52),
            tz <= m,
            w1 == sub(w, 1u32),
            eff_w == sub(w1, tz),
            mag_mask == sub(1u64 << w1, 1u64),
            mag_s == ((raw & mag_mask) >> tz);

    assert((((mapped as u64) << sh) as i64) >> sh == mapped) by (bit_vector)
        requires
            1 <= eff_w && eff_w <= 63,
            sh == sub(64u32, eff_w),
            mapped == (((sub((mag_s as i64) as u64, (mag_ref as i64) as u64) << sh) as i64) >> sh);

    assert(dec_mag_s == mag_s) by (bit_vector)
        requires
            1 <= eff_w && eff_w <= 63,
            sh == sub(64u32, eff_w),
            mag_mask_s == sub(1u64 << eff_w, 1u64),
            mag_s < (1u64 << eff_w),
            mag_ref < (1u64 << eff_w),
            mapped == (((sub((mag_s as i64) as u64, (mag_ref as i64) as u64) << sh) as i64) >> sh),
            sum_ext == (((add(mapped as u64, (mag_ref as i64) as u64) << sh) as i64) >> sh),
            dec_mag_s == ((sum_ext as u64) & mag_mask_s);

    assert(((dec_sign << w1) | (mag_s << tz)) == raw) by (bit_vector)
        requires
            (w == 16 && wm == 0xFFFFu64)
            || (w == 32 && wm == 0xFFFF_FFFFu64)
            || (w == 64 && wm == 0xFFFF_FFFF_FFFF_FFFFu64),
            (raw & wm) == raw,
            w1 == sub(w, 1u32),
            mag_mask == sub(1u64 << w1, 1u64),
            sign_b == (((raw >> w1) & 1u64) != 0u64),
            dec_sign == (if sign_b { 1u64 } else { 0u64 }),
            mag == (raw & mag_mask),
            (mag_s << tz) == mag;
}

/// Pure spec: count invalid (`!valid[j]`) elements in `valid[0..i]`.
pub open spec fn count_invalid_before(valid: Seq<bool>, i: int) -> nat
    decreases i,
{
    if i <= 0 {
        0nat
    } else {
        count_invalid_before(valid, i - 1) + if !valid[i - 1] { 1nat } else { 0nat }
    }
}

/// Pure spec of `float_inverse` element at index `i` (returning `None` on overflow/truncated side stream).
pub open spec fn float_inverse_at_spec(
    mapped: Seq<i64>,
    valid: Seq<bool>,
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: Seq<u64>,
    ulp_errs: Seq<i64>,
    float_signs: Seq<bool>,
    i: int,
) -> Option<u64> {
    let w = dtype.bit_width_spec();
    let m = mantissa_bits_spec(dtype);
    let canonical = canonical_nan_bits_spec(dtype);
    let nodata_bits: u64 = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical,
        NodataValue::None => 0u64,
    };
    if !valid[i] {
        if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
            let ni = count_invalid_before(valid, i) as int;
            if ni < nan_payloads.len() {
                Some(nan_payloads[ni])
            } else {
                None
            }
        } else {
            Some(nodata_bits)
        }
    } else if meta.is_decimal_scale {
        let hat = soft_ieee_mul_i64_spec(mapped[i], meta.scale_bits, dtype);
        if meta.all_ulp_zero {
            Some(hat)
        } else if i < ulp_errs.len() {
            let ord = wrap_add_spec(total_order_encode_spec(hat, w), ulp_errs[i], w);
            Some(total_order_decode_spec(ord, w))
        } else {
            None
        }
    } else if meta.is_sign_mag {
        if i < float_signs.len() {
            let sign: u64 = if float_signs[i] { 1u64 } else { 0u64 };
            let mag_mask_s: u64 = ((1u64 << meta.eff_width) - 1) as u64;
            let mag_s: u64 =
                (wrap_add_spec(mapped[i], meta.scale_bits as i64, meta.eff_width) as u64) & mag_mask_s;
            Some((sign << ((w - 1) as u32)) | (mag_s << meta.tz))
        } else {
            None
        }
    } else {
        let m_eff = (m - meta.tz) as u32;
        let offset_s: u64 = if meta.e_min > 0 {
            (((meta.e_min as u64) << m_eff) - 1) as u64
        } else {
            0u64
        };
        let mag_s_limit: u64 = 1u64 << ((meta.eff_width - 1) as u32);
        let val = mapped[i];
        let sign: u64 = if val >= 0 { 0u64 } else { 1u64 };
        let mag_sq: u64 = if val >= 0 { val as u64 } else { (!val) as u64 };
        let mag_s: u64 = if mag_sq == 0 { 0u64 } else { add(mag_sq, offset_s) };
        if mag_s >= mag_s_limit {
            None
        } else {
            Some((sign << ((w - 1) as u32)) | (mag_s << meta.tz))
        }
    }
}

pub open spec fn canonical_nan_bits_spec(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x7E00u64,
        Dtype::BF16 => 0x7FC0u64,
        Dtype::F32 => 0x7FC0_0000u64,
        Dtype::F64 => 0x7FF8_0000_0000_0000u64,
        _ => 0u64,
    }
}

/// 100% FPU-free bit-exact inverse signed integer -> raw IEEE 754 bits mapping.
///
/// Formally verified panic-free, overflow-free, AND exact against `float_inverse_at_spec`!
#[allow(clippy::too_many_arguments)]
pub fn float_inverse(
    mapped: &[i64],
    valid: &[bool],
    dtype: Dtype,
    nodata: NodataValue,
    meta: FloatTransformMeta,
    nan_payloads: &[u64],
    ulp_errs: &[i64],
    float_signs: &[bool],
) -> (res: Result<Vec<u64>, LpcodecError>)
    requires
        dtype.is_float_spec(),
        meta.wf(dtype),
        valid@.len() == mapped@.len(),
    ensures
        match res {
            Ok(out) => {
                out@.len() == mapped@.len()
                && forall|i: int| #![trigger out@[i]] 0 <= i < mapped@.len() ==>
                    float_inverse_at_spec(
                        mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i,
                    ) == Some(out@[i])
            }
            Err(_) => {
                exists|i: int| 0 <= i < mapped@.len()
                    && float_inverse_at_spec(
                        mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i,
                    ).is_none()
            }
        },
{
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let canonical = canonical_nan_bits(dtype);
    let nodata_bits = match nodata {
        NodataValue::Bits(b) => b,
        NodataValue::FloatNaN => canonical,
        NodataValue::None => 0,
    };

    let n = mapped.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut nan_idx: usize = 0;

    if meta.is_decimal_scale {
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == mapped@.len(),
                valid@.len() == n,
                out@.len() == i,
                nan_idx <= nan_payloads@.len(),
                (matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical)
                    ==> nan_idx as nat == count_invalid_before(valid@, i as int),
                dtype.is_float_spec(),
                w == dtype.bit_width_spec(),
                meta.wf(dtype),
                meta.is_decimal_scale,
                canonical == canonical_nan_bits_spec(dtype),
                nodata_bits == match nodata {
                    NodataValue::Bits(b) => b,
                    NodataValue::FloatNaN => canonical_nan_bits_spec(dtype),
                    NodataValue::None => 0u64,
                },
                forall|j: int| #![trigger out@[j]] 0 <= j < i ==>
                    float_inverse_at_spec(
                        mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, j,
                    ) == Some(out@[j]),
            decreases n - i,
        {
            if !valid[i] {
                if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                    if nan_idx >= nan_payloads.len() {
                        proof {
                            assert(float_inverse_at_spec(
                                mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                            ).is_none());
                        }
                        return Err(LpcodecError::TruncatedInput);
                    }
                    out.push(nan_payloads[nan_idx]);
                    nan_idx += 1;
                } else {
                    out.push(nodata_bits);
                }
            } else {
                let hat = soft_ieee_mul_i64(mapped[i], meta.scale_bits, dtype);
                if meta.all_ulp_zero {
                    out.push(hat);
                } else {
                    if i >= ulp_errs.len() {
                        proof {
                            assert(float_inverse_at_spec(
                                mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                            ).is_none());
                        }
                        return Err(LpcodecError::TruncatedInput);
                    }
                    let ord = wrap_add(total_order_encode(hat, w), ulp_errs[i], w);
                    out.push(total_order_decode(ord, w));
                }
            }
            i += 1;
        }
        return Ok(out);
    }

    if meta.is_sign_mag {
        let ew = meta.eff_width;
        proof {
            let wm_chk = dtype.width_mask_spec();
            assert((1u64 << ew) >= 1u64) by (bit_vector)
                requires (w == 16 && wm_chk == 0xFFFFu64 || w == 32 && wm_chk == 0xFFFF_FFFFu64 || w == 64 && wm_chk == 0xFFFF_FFFF_FFFF_FFFFu64),
                         ew < w;
        }
        let mag_mask_s: u64 = (1u64 << ew) - 1;
        #[cfg_attr(verus_only, verifier::truncate)]
        let ref_i64: i64 = meta.scale_bits as i64;
        let mut i: usize = 0;
        while i < n
            invariant
                0 <= i <= n,
                n == mapped@.len(),
                valid@.len() == n,
                out@.len() == i,
                nan_idx <= nan_payloads@.len(),
                (matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical)
                    ==> nan_idx as nat == count_invalid_before(valid@, i as int),
                dtype.is_float_spec(),
                w == dtype.bit_width_spec(),
                meta.wf(dtype),
                meta.is_sign_mag,
                !meta.is_decimal_scale,
                ew == meta.eff_width,
                mag_mask_s == ((1u64 << meta.eff_width) - 1) as u64,
                ref_i64 == meta.scale_bits as i64,
                canonical == canonical_nan_bits_spec(dtype),
                nodata_bits == match nodata {
                    NodataValue::Bits(b) => b,
                    NodataValue::FloatNaN => canonical_nan_bits_spec(dtype),
                    NodataValue::None => 0u64,
                },
                forall|j: int| #![trigger out@[j]] 0 <= j < i ==>
                    float_inverse_at_spec(
                        mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, j,
                    ) == Some(out@[j]),
            decreases n - i,
        {
            if !valid[i] {
                if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                    if nan_idx >= nan_payloads.len() {
                        proof {
                            assert(float_inverse_at_spec(
                                mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                            ).is_none());
                        }
                        return Err(LpcodecError::TruncatedInput);
                    }
                    out.push(nan_payloads[nan_idx]);
                    nan_idx += 1;
                } else {
                    out.push(nodata_bits);
                }
            } else {
                if i >= float_signs.len() {
                    proof {
                        assert(float_inverse_at_spec(
                            mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                        ).is_none());
                    }
                    return Err(LpcodecError::TruncatedInput);
                }
                let sign: u64 = if float_signs[i] { 1u64 } else { 0u64 };
                let sum_i = wrap_add(mapped[i], ref_i64, ew);
                #[cfg_attr(verus_only, verifier::truncate)]
                let sum_u: u64 = sum_i as u64;
                let mag_s: u64 = sum_u & mag_mask_s;
                out.push((sign << (w - 1)) | (mag_s << meta.tz));
            }
            i += 1;
        }
        return Ok(out);
    }

    let m_eff: u32 = m - meta.tz;
    let offset_s: u64 = if meta.e_min > 0 {
        let em: u64 = meta.e_min as u64;
        let shifted = em << m_eff;
        proof {
            let eb = exp_bits_spec(dtype);
            assert(shifted >= 1u64) by (bit_vector)
                requires (eb == 5 || eb == 8 || eb == 11),
                         m_eff <= 52,
                         0 < em,
                         em < (1u64 << eb),
                         shifted == (em << m_eff);
        }
        shifted - 1
    } else {
        0
    };
    let mag_s_limit: u64 = 1u64 << (meta.eff_width - 1);

    let mut i: usize = 0;
    while i < n
        invariant
            0 <= i <= n,
            n == mapped@.len(),
            valid@.len() == n,
            out@.len() == i,
            nan_idx <= nan_payloads@.len(),
            (matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical)
                ==> nan_idx as nat == count_invalid_before(valid@, i as int),
            dtype.is_float_spec(),
            w == dtype.bit_width_spec(),
            meta.wf(dtype),
            !meta.is_decimal_scale,
            !meta.is_sign_mag,
            m == mantissa_bits_spec(dtype),
            m_eff == (m - meta.tz) as u32,
            offset_s == (if meta.e_min > 0 { (((meta.e_min as u64) << m_eff) - 1) as u64 } else { 0u64 }),
            mag_s_limit == (1u64 << ((meta.eff_width - 1) as u32)),
            canonical == canonical_nan_bits_spec(dtype),
            nodata_bits == match nodata {
                NodataValue::Bits(b) => b,
                NodataValue::FloatNaN => canonical_nan_bits_spec(dtype),
                NodataValue::None => 0u64,
            },
            forall|j: int| #![trigger out@[j]] 0 <= j < i ==>
                float_inverse_at_spec(
                    mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, j,
                ) == Some(out@[j]),
        decreases n - i,
    {
        if !valid[i] {
            if matches!(nodata, NodataValue::FloatNaN) && !meta.all_nans_canonical {
                if nan_idx >= nan_payloads.len() {
                    proof {
                        assert(float_inverse_at_spec(
                            mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                        ).is_none());
                    }
                    return Err(LpcodecError::TruncatedInput);
                }
                out.push(nan_payloads[nan_idx]);
                nan_idx += 1;
            } else {
                out.push(nodata_bits);
            }
        } else {
            let val = mapped[i];
            let (sign, mag_sq): (u64, u64) = if val >= 0 {
                (0u64, val as u64)
            } else {
                #[cfg_attr(verus_only, verifier::truncate)]
                let inv = (!val) as u64;
                (1u64, inv)
            };
            let mag_s = if mag_sq == 0 {
                0u64
            } else {
                mag_sq.wrapping_add(offset_s)
            };
            proof {
                if mag_sq != 0 {
                    assert(mag_s == add(mag_sq, offset_s)) by (bit_vector)
                        requires mag_s == (if mag_sq + offset_s >= 0x1_0000_0000_0000_0000 { (mag_sq + offset_s - 0x1_0000_0000_0000_0000) as u64 } else { (mag_sq + offset_s) as u64 });
                }
            }
            if mag_s >= mag_s_limit {
                proof {
                    assert(float_inverse_at_spec(
                        mapped@, valid@, dtype, nodata, meta, nan_payloads@, ulp_errs@, float_signs@, i as int,
                    ).is_none());
                }
                return Err(LpcodecError::InvalidHeader(
                    "float magnitude overflow on decode",
                ));
            }
            let mag = mag_s << meta.tz;
            out.push((sign << (w - 1)) | mag);
        }
        i += 1;
    }

    Ok(out)
}

} // verus!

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

/// Select data-independent `scale_bits` purely from `(dtype, max_error)` (`margin = max_two_err / 256`),
/// stepping down only when the bulk field itself (`> 50%` of finite samples) has `ulp(x) > margin`,
/// and sizing that bulk margin from the 90th-percentile finite `ulp(x) < 2 * max_error` rather than
/// `max_abs_x` so isolated coarse-ULP bright stars/outliers go to `0xA6` `pt_words` instead of
/// dropping or shrinking the whole sub-chunk!
fn select_float_abs_scale_bits(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    max_error: f64,
) -> Option<(u64, f64)> {
    let two_err = 2.0 * max_error;
    let min_ulp = dtype_ulp_at(dtype, 0.0);
    if !two_err.is_finite() || !min_ulp.is_finite() || two_err <= min_ulp {
        return None;
    }

    let indep_margin = (two_err * (1.0 / 256.0)).max(min_ulp);
    let indep_opt = float_scale_bits_le(dtype, two_err - indep_margin, indep_margin, two_err);

    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let mut exp_hist = [0usize; 2048];
    let mut n_finite = 0usize;
    let mut n_ditherable = 0usize;
    let mut n_exceed_indep = 0usize;
    let mut i = 0usize;
    while i < raw_vals.len() {
        if valid[i] {
            let r = raw_vals[i];
            let exp = ((r >> m) & exp_mask) as usize;
            if (exp as u64) < exp_mask {
                let ax = raw_float_to_f64(dtype, r).abs();
                n_finite += 1;
                let u = dtype_ulp_at(dtype, ax);
                if u > indep_margin {
                    n_exceed_indep += 1;
                }
                if u < two_err && exp < 2048 {
                    exp_hist[exp] += 1;
                    n_ditherable += 1;
                }
            }
        }
        i += 1;
    }

    if let Some(sb) = indep_opt
        && (n_finite == 0 || n_exceed_indep * 2 <= n_finite)
    {
        let sc = raw_float_to_f64(dtype, sb);
        if sc > 0.0 && sc.is_finite() {
            return Some((sb, sc));
        }
    }

    if n_ditherable == 0 {
        return None;
    }
    // 90th-percentile biased exponent among finite samples whose `ulp(x) < 2 * max_error`:
    let target_rank = ((n_ditherable as u128 * 9) / 10).max(1) as usize;
    let mut acc = 0usize;
    let mut chosen_exp = 0usize;
    let mut e = 0usize;
    while e < 2048 {
        acc += exp_hist[e];
        if exp_hist[e] > 0 {
            chosen_exp = e;
            if acc >= target_rank {
                break;
            }
        }
        e += 1;
    }
    let rep_raw = if chosen_exp == 0 {
        1u64
    } else {
        (chosen_exp as u64) << m
    };
    let ulp_p90 = dtype_ulp_at(dtype, raw_float_to_f64(dtype, rep_raw).abs());
    if !ulp_p90.is_finite() || two_err <= ulp_p90 {
        return None;
    }
    let sb = float_scale_bits_le(dtype, two_err - ulp_p90, ulp_p90, two_err)?;
    let sc = raw_float_to_f64(dtype, sb);
    if sc > 0.0 && sc.is_finite() {
        Some((sb, sc))
    } else {
        None
    }
}

/// Untrusted encoder hint computing `(scale_sub_bits, b_bits, q_id, q_cands)` for `Threefry-4x32-12`
/// subtractive dithering in unpermuted sub-chunk order (`raw_orig`).
/// Also checks whether lossless `DecimalScale` already represents the sub-chunk with `0` error at a
/// coarser grid than `2 * max_error` (avoiding injecting noise into already pre-quantized coarse grids).
pub(crate) fn compute_float_abs_dither_hint(
    raw_orig: &[u64],
    dtype: Dtype,
    nodata: NodataValue,
    max_error: f64,
    sc_key: [u32; 4],
) -> Option<(u64, u32, u8, Vec<i64>)> {
    if !(max_error > 0.0) || !max_error.is_finite() {
        return None;
    }
    let n = raw_orig.len();
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let mut valid = vec![false; n];
    let mut i = 0usize;
    while i < n {
        let r = raw_orig[i];
        let nonfinite_masked =
            matches!(nodata, NodataValue::FloatNaN) && ((r >> m) & exp_mask) == exp_mask;
        valid[i] = !nodata.is_nodata_raw(dtype, r) && !nonfinite_masked;
        i += 1;
    }
    // Only skip dithering when the input is genuinely pre-quantized on a coarse decimal sensor grid
    // (`>= 8` distinct values AND exact multiples of `exact_sc >= 2 * max_error`), NEVER on constant
    // or near-constant sky/ocean tiles (avoiding Trap 2 sub-chunk variance cliffs!).
    let mut distinct_probe = [0u64; 8];
    let mut n_distinct = 0usize;
    let mut di = 0usize;
    while di < n && n_distinct < 8 {
        if valid[di] {
            let rv = raw_orig[di];
            if !distinct_probe[..n_distinct].contains(&rv) {
                distinct_probe[n_distinct] = rv;
                n_distinct += 1;
            }
        }
        di += 1;
    }
    if n_distinct >= 8
        && let Some((exact_sb, _, _, _, true)) =
            detect_decimal_scale(raw_orig, &valid, dtype, dtype.bit_width())
    {
        let exact_sc = raw_float_to_f64(dtype, exact_sb);
        if exact_sc >= 2.0 * max_error {
            return None;
        }
    }

    let (scale_bits, scale) = select_float_abs_scale_bits(raw_orig, &valid, dtype, max_error)?;
    let m = mantissa_bits(dtype);
    let eb = exp_bits(dtype);
    let exp_mask = (1u64 << eb) - 1;
    let s_exp = ((scale_bits >> m) & exp_mask) as u32;
    if s_exp <= 2 || (s_exp as u64) >= exp_mask {
        return None;
    }
    let b_bits = 12u32.min((s_exp - 1).saturating_sub(1));
    if b_bits == 0 {
        return None;
    }
    let sub_shift = b_bits + 1;
    let scale_sub_bits = scale_bits - ((sub_shift as u64) << m);
    let denom = (1u64 << sub_shift) as f64;

    let mut q_cands = vec![0i64; n];
    let mut max_abs_q = 0u64;
    let mut idx = 0usize;
    while idx < n {
        if valid[idx] {
            let x = raw_float_to_f64(dtype, raw_orig[idx]);
            if x.is_finite() {
                let r64 = crate::dither::dither_u64_at(sc_key, idx);
                let u_odd = crate::dither::dither_dyadic_odd(r64, b_bits);
                let u_phys = (u_odd as f64 / denom) * scale;
                let qf = ((x + u_phys) / scale).round();
                if qf.is_finite() && qf.abs() <= (1u64 << 46) as f64 {
                    let q0 = qf as i64;
                    let mut chosen = q0;
                    for qc in [q0, q0.saturating_sub(1), q0.saturating_add(1)] {
                        let hb =
                            crate::dither::float_abs_dither_recon(dtype, qc, scale_sub_bits, b_bits, r64);
                        let hv = raw_float_to_f64(dtype, hb);
                        if hv.is_finite() && (hv - x).abs() <= max_error {
                            chosen = qc;
                            break;
                        }
                    }
                    q_cands[idx] = chosen;
                    max_abs_q = max_abs_q.max(chosen.unsigned_abs());
                }
            }
        }
        idx += 1;
    }

    let q_id: u8 = if max_abs_q <= 126 {
        0u8
    } else if max_abs_q <= 32766 {
        1u8
    } else if max_abs_q <= 0x7FFF_FFFE {
        2u8
    } else {
        3u8
    };
    let max_q_id: u8 = match dtype.byte_width() {
        2 => 1u8,
        4 => 2u8,
        _ => 3u8,
    };
    let q_id = q_id.min(max_q_id);
    Some((scale_sub_bits, b_bits, q_id, q_cands))
}

/// Quantize valid float elements using native `DecimalScale` (`soft_ieee_mul_i64(q, scale_bits)`)
/// guaranteeing `|x_hat - x| <= max_error` on every finite valid element and bit-exact on `±Inf`/unmasked `NaN`.
///
/// Uses data-independent `(dtype, max_error)` `scale_bits` (eliminating bright-star sub-chunk halos)
/// and holds `last_q` on rare non-finite or extreme-star elements (`ulp_errs`) so LP coasts smoothly.
fn quantize_float_absolute(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    max_error: f64,
    tz_eff_w: u32,
) -> Option<(u64, Vec<i64>, Vec<i64>, u32, bool)> {
    let w = dtype.bit_width();
    let (scale_bits, scale) = select_float_abs_scale_bits(raw_vals, valid, dtype, max_error)?;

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
                // Rare non-finite (`±Inf`/unmasked `NaN`) or extreme star (`ulp(x) > 2*max_error - scale`):
                // hold `last_q` so LP coasts with Δq = 0, and code exact ULP difference!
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

/// Bit-exact or tolerance-bounded forward float -> signed integer mapping for an `LPCodec1` sub-chunk.
pub(crate) fn float_forward(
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
pub(crate) fn float_forward_with_tolerance(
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
        Tolerance::RelativeUnsignedZero { keepbits } => {
            rounded_storage = raw_vals
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    if valid[i] {
                        crate::quant::canonicalize_float_zero_raw(
                            dtype,
                            bitround_raw(dtype, r, keepbits),
                        )
                    } else {
                        r
                    }
                })
                .collect();
            &rounded_storage
        }
        Tolerance::LosslessUnsignedZero => {
            rounded_storage = raw_vals
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    if valid[i] {
                        crate::quant::canonicalize_float_zero_raw(dtype, r)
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
                is_sign_mag: false,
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

    if matches!(tolerance, Tolerance::Lossless | Tolerance::LosslessUnsignedZero)
        && enable_decimal
        && let Some((scale_bits, qvals, ulp_errs, q_width, all_ulp_zero)) =
            detect_decimal_scale(src_vals, valid, dtype, tz_eff_w)
    {
        let meta = FloatTransformMeta {
            is_decimal_scale: true,
            is_sign_mag: false,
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
        is_sign_mag: false,
        tz,
        e_min,
        eff_width: tz_eff_w,
        all_nans_canonical,
        scale_bits: 0,
        all_ulp_zero: true,
    };
    (meta, mapped, nan_payloads, Vec::new())
}

/// Fast O(N) zero-crossing screen used by untrusted encoder hints (`AdaptiveSignMagFast`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SignMagGate {
    OnlyTotalOrder,
    OnlySignMag,
    TryBoth,
}

pub(crate) fn screen_sign_mag_gate(raw_vals: &[u64], valid: &[bool], dtype: Dtype) -> SignMagGate {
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

    let mut i = 0;
    while i < raw_vals.len() {
        if !valid[i] {
            prev_sign = None;
            i += 1;
            continue;
        }
        let raw = raw_vals[i];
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
        i += 1;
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
    if min_side * 8 >= n_valid && n_adj >= 16 && n_flips * 5 > n_adj {
        return SignMagGate::OnlySignMag;
    }
    SignMagGate::TryBoth
}

/// Single-pass metadata + gate probe for lossless float hints (computes `tz`, `e_min`,
/// `SignMagGate`, and optional `DecimalScale` without allocating discarded `mapped: Vec<i64>`).
pub(crate) fn probe_float_lossless_meta(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    enable_decimal: bool,
    need_gate: bool,
) -> (
    u32,
    u32,
    SignMagGate,
    Option<(u64, Vec<i64>, u32)>,
) {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let e_bits = exp_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;
    let exp_mask = (1u64 << e_bits) - 1;

    let mut or_mag = 0u64;
    let mut min_nz_exp = u32::MAX;
    let mut max_nz_exp = 0u32;
    let mut has_subnormal = false;
    let mut n_valid = 0usize;
    let mut n_neg = 0usize;
    let mut n_adj = 0usize;
    let mut n_flips = 0usize;
    let mut prev_sign: u64 = 2; // 2 = None

    let mut i = 0;
    while i < raw_vals.len() {
        if valid[i] {
            let raw = raw_vals[i];
            n_valid += 1;
            let mag = raw & mag_mask;
            or_mag |= mag;
            if mag != 0 {
                let e = ((mag >> m) & exp_mask) as u32;
                if e == 0 {
                    has_subnormal = true;
                } else {
                    if e < min_nz_exp {
                        min_nz_exp = e;
                    }
                    if e > max_nz_exp {
                        max_nz_exp = e;
                    }
                }
            }
            if need_gate {
                let sign = (raw >> (w - 1)) & 1;
                n_neg += sign as usize;
                if prev_sign != 2 {
                    n_adj += 1;
                    n_flips += (prev_sign != sign) as usize;
                }
                prev_sign = sign;
            }
        } else if need_gate {
            prev_sign = 2;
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
        && let Some((scale_bits, qvals, _ulp_errs, q_width, _all_ulp_zero)) =
            detect_decimal_scale(raw_vals, valid, dtype, tz_eff_w)
    {
        return (tz, 0, SignMagGate::OnlyTotalOrder, Some((scale_bits, qvals, q_width)));
    }

    let e_min = if has_subnormal || min_nz_exp == u32::MAX || min_nz_exp == 0 {
        0
    } else {
        min_nz_exp
    };

    let gate = if !need_gate || n_valid < 8 {
        SignMagGate::OnlyTotalOrder
    } else {
        let n_pos = n_valid - n_neg;
        if n_neg == 0 || n_pos == 0 {
            if min_nz_exp < u32::MAX && max_nz_exp.saturating_sub(min_nz_exp) >= 10 {
                SignMagGate::TryBoth
            } else {
                SignMagGate::OnlyTotalOrder
            }
        } else {
            let min_side = n_neg.min(n_pos);
            if min_side * 8 >= n_valid && n_adj >= 16 && n_flips * 5 > n_adj {
                SignMagGate::OnlySignMag
            } else {
                SignMagGate::TryBoth
            }
        }
    };

    (tz, e_min, gate, None)
}

/// Compute only the median shifted magnitude `mag_ref` for `SignSplitCenteredMag` given known `tz`.
pub(crate) fn compute_sign_mag_ref_only(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
    tz: u32,
) -> u64 {
    let w = dtype.bit_width();
    let mag_mask = (1u64 << (w - 1)) - 1;
    let mut mags_s = Vec::with_capacity(raw_vals.len());
    let mut j = 0;
    while j < raw_vals.len() {
        if valid[j] {
            mags_s.push((raw_vals[j] & mag_mask) >> tz);
        }
        j += 1;
    }
    if mags_s.is_empty() {
        0u64
    } else {
        let mid = mags_s.len() / 2;
        let (_, &mut med, _) = mags_s.select_nth_unstable(mid);
        med
    }
}

/// Compute untrusted `(tz, mag_ref)` hint and mapped values for `SignSplitCenteredMag` (encoder-only).
pub(crate) fn compute_sign_mag_hint_and_vals(
    raw_vals: &[u64],
    valid: &[bool],
    dtype: Dtype,
) -> (u32, u64, Vec<i64>, u32) {
    let w = dtype.bit_width();
    let m = mantissa_bits(dtype);
    let mag_mask = (1u64 << (w - 1)) - 1;

    let mut or_mag = 0u64;
    let mut n_valid = 0usize;
    let mut i = 0;
    while i < raw_vals.len() {
        if valid[i] {
            or_mag |= raw_vals[i] & mag_mask;
            n_valid += 1;
        }
        i += 1;
    }
    let tz = if or_mag == 0 {
        m
    } else {
        or_mag.trailing_zeros().min(m)
    };
    let eff_width = w - 1 - tz;

    let mut mags_s = Vec::with_capacity(n_valid);
    let mut j = 0;
    while j < raw_vals.len() {
        if valid[j] {
            mags_s.push((raw_vals[j] & mag_mask) >> tz);
        }
        j += 1;
    }
    let mag_ref = if mags_s.is_empty() {
        0u64
    } else {
        let mid = mags_s.len() / 2;
        let (_, &mut med, _) = mags_s.select_nth_unstable(mid);
        med
    };

    let mut mapped = vec![0i64; raw_vals.len()];
    let mut k = 0;
    while k < raw_vals.len() {
        if valid[k] {
            let mag_s = (raw_vals[k] & mag_mask) >> tz;
            mapped[k] = crate::subexp::sign_extend(mag_s.wrapping_sub(mag_ref), eff_width);
        }
        k += 1;
    }
    (tz, mag_ref, mapped, eff_width)
}
