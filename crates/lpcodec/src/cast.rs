//! Formally verified, 100% FPU-free reader-side `out_dtype` conversion and rounding (`LPCodec1`).
//!
//! Supports deterministic `NearestEven` (IEEE-754 `roundTiesToEven`), `Truncate` (`roundTowardZero`,
//! which never overflows finite values to `±Inf`), and unbiased `Stochastic` rounding keyed via
//! `Threefry-4x32-12(derive_subchunk_key(seed, tile_id), [blk_lo, blk_hi, 0, 0])`, plus optional
//! `saturate_overflow` (`±MAX_FINITE` instead of `±Inf` on finite overflow) and `nodata_to_nan`.

use crate::dither::{derive_subchunk_key, dither_u64_at, dither_u64_x16};
#[cfg(verus_only)]
use crate::dither::{
    DOMAIN_SUBCHUNK_SPLIT, dither_u64_at_spec, threefry4x32_12_spec,
};
use crate::dtype::{
    DecodeOutputSpec, Dtype, NodataValue, RoundingMode, int_raw_to_signed, int_signed_to_raw,
};
#[cfg(verus_only)]
use crate::dtype::{int_raw_to_signed_spec, int_signed_to_raw_spec};
use crate::error::LpcodecError;
use vstd::prelude::*;

verus! {

/// Non-recursive 6-step binary-search count-leading-zeros on `u64` (`0..=64`), enabling
/// closed-form Z3 bitvector proofs (`by (bit_vector)`) across subnormal float normalization
/// and integer-to-float packing while executing as a single `u64::leading_zeros` instruction.
pub closed spec fn clz64_spec(x: u64) -> u32 {
    if x == 0u64 {
        64u32
    } else {
        let n0: u32 = if (x >> 32u32) != 0u64 { 0u32 } else { 32u32 };
        let x0: u64 = if (x >> 32u32) != 0u64 { x >> 32u32 } else { x };
        let n1: u32 = if (x0 >> 16u32) != 0u64 { n0 } else { add(n0, 16u32) };
        let x1: u64 = if (x0 >> 16u32) != 0u64 { x0 >> 16u32 } else { x0 };
        let n2: u32 = if (x1 >> 8u32) != 0u64 { n1 } else { add(n1, 8u32) };
        let x2: u64 = if (x1 >> 8u32) != 0u64 { x1 >> 8u32 } else { x1 };
        let n3: u32 = if (x2 >> 4u32) != 0u64 { n2 } else { add(n2, 4u32) };
        let x3: u64 = if (x2 >> 4u32) != 0u64 { x2 >> 4u32 } else { x2 };
        let n4: u32 = if (x3 >> 2u32) != 0u64 { n3 } else { add(n3, 2u32) };
        let x4: u64 = if (x3 >> 2u32) != 0u64 { x3 >> 2u32 } else { x3 };
        if (x4 >> 1u32) != 0u64 { n4 } else { add(n4, 1u32) }
    }
}

#[inline]
fn clz64_exec(x: u64) -> (lz: u32)
    ensures
        lz == clz64_spec(x),
        x == 0u64 <==> lz == 64u32,
        x != 0u64 ==> lz <= 63u32 && (x >> sub(63u32, lz)) == 1u64,
{
    let lz = x.leading_zeros();
    proof {
        vstd::std_specs::bits::axiom_u64_leading_zeros(x);
        if x != 0u64 {
            if lz == 0u32 {
                assert(x != 0u64 && ((x >> 63u64) & 1u64) != 0u64
                    ==> (x >> 63u32) == 1u64 && clz64_spec(x) == 0u32)
                    by (bit_vector);
            } else {
                assert(x != 0u64
                    && 1u32 <= lz && lz <= 63u32
                    && ((x >> sub(63u64, lz as u64)) & 1u64) != 0u64
                    && (x >> sub(64u64, lz as u64)) == 0u64
                    ==> (x >> sub(63u32, lz)) == 1u64 && lz == clz64_spec(x))
                    by (bit_vector);
            }
        }
    }
    lz
}

/// Canonical quiet `NaN` bit pattern for floating-point `dtype` (`0` for integer dtypes).
pub open spec fn canonical_qnan_bits_spec(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x7E00u64,
        Dtype::BF16 => 0x7FC0u64,
        Dtype::F32 => 0x7FC0_0000u64,
        Dtype::F64 => 0x7FF8_0000_0000_0000u64,
        _ => 0u64,
    }
}

#[inline]
pub(crate) const fn canonical_qnan_bits(dtype: Dtype) -> (res: u64)
    ensures
        res == canonical_qnan_bits_spec(dtype),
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
        match dtype {
            Dtype::I8 | Dtype::U8 => assert((0u64 & 0xFFu64) == 0u64) by (bit_vector),
            Dtype::I16 | Dtype::U16 => assert((0u64 & 0xFFFFu64) == 0u64) by (bit_vector),
            Dtype::F16 => assert((0x7E00u64 & 0xFFFFu64) == 0x7E00u64) by (bit_vector),
            Dtype::BF16 => assert((0x7FC0u64 & 0xFFFFu64) == 0x7FC0u64) by (bit_vector),
            Dtype::I32 | Dtype::U32 => assert((0u64 & 0xFFFF_FFFFu64) == 0u64) by (bit_vector),
            Dtype::F32 => assert((0x7FC0_0000u64 & 0xFFFF_FFFFu64) == 0x7FC0_0000u64) by (bit_vector),
            Dtype::I64 | Dtype::U64 => assert((0u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector),
            Dtype::F64 => assert((0x7FF8_0000_0000_0000u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0x7FF8_0000_0000_0000u64) by (bit_vector),
        }
    }
    res
}

/// Pure IEEE-754 `is_nan` predicate over raw width-masked float bits.
pub open spec fn float_is_nan_spec(dtype: Dtype, raw: u64) -> bool {
    let r = raw & dtype.width_mask_spec();
    match dtype {
        Dtype::F16 => (r & 0x7C00u64) == 0x7C00u64 && (r & 0x03FFu64) != 0u64,
        Dtype::BF16 => (r & 0x7F80u64) == 0x7F80u64 && (r & 0x007Fu64) != 0u64,
        Dtype::F32 => (r & 0x7F80_0000u64) == 0x7F80_0000u64 && (r & 0x007F_FFFFu64) != 0u64,
        Dtype::F64 => {
            (r & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                && (r & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
        }
        _ => false,
    }
}

/// Pure IEEE-754 `is_infinite` predicate over raw width-masked float bits.
pub open spec fn float_is_inf_spec(dtype: Dtype, raw: u64) -> bool {
    let r = raw & dtype.width_mask_spec();
    match dtype {
        Dtype::F16 => (r & 0x7FFFu64) == 0x7C00u64,
        Dtype::BF16 => (r & 0x7FFFu64) == 0x7F80u64,
        Dtype::F32 => (r & 0x7FFF_FFFFu64) == 0x7F80_0000u64,
        Dtype::F64 => (r & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64,
        _ => false,
    }
}

/// Pure IEEE-754 `is_finite` predicate over raw width-masked float bits.
pub open spec fn float_is_finite_spec(dtype: Dtype, raw: u64) -> bool {
    let r = raw & dtype.width_mask_spec();
    match dtype {
        Dtype::F16 => (r & 0x7C00u64) != 0x7C00u64,
        Dtype::BF16 => (r & 0x7F80u64) != 0x7F80u64,
        Dtype::F32 => (r & 0x7F80_0000u64) != 0x7F80_0000u64,
        Dtype::F64 => (r & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64,
        _ => false,
    }
}

/// Pure IEEE-754 sign bit (`0` or `1`) of a float bit pattern.
pub open spec fn float_sign_bit_spec(dtype: Dtype, raw: u64) -> u64 {
    let r = raw & dtype.width_mask_spec();
    match dtype {
        Dtype::F16 | Dtype::BF16 => (r >> 15u32) & 1u64,
        Dtype::F32 => (r >> 31u32) & 1u64,
        Dtype::F64 => (r >> 63u32) & 1u64,
        _ => 0u64,
    }
}

/// Exact lossless widening of `F32` raw 32-bit pattern to `F64` raw bits
/// (preserving `±0.0`, `±Inf`, subnormals, normals, and mapping any `NaN` to canonical quiet `NaN`).
pub closed spec fn widen_f32_to_f64_bits_spec(r32: u64) -> u64 {
    let r = r32 & 0xFFFF_FFFFu64;
    let sign64 = ((r >> 31u32) & 1u64) << 63u32;
    let exp = (r >> 23u32) & 0xFFu64;
    let mant = r & 0x007F_FFFFu64;
    if exp == 0xFFu64 {
        if mant == 0u64 {
            sign64 | (0x7FFu64 << 52u32)
        } else {
            0x7FF8_0000_0000_0000u64
        }
    } else if exp == 0u64 {
        if mant == 0u64 {
            sign64
        } else {
            let lz = clz64_spec(mant);
            let b = sub(63u32, lz);
            let exp64 = add(b as u64, 874u64);
            let lsh = sub(52u32, b);
            let mant64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFFu64;
            sign64 | (exp64 << 52u32) | mant64
        }
    } else {
        let exp64 = add(exp, 896u64);
        let mant64 = mant << 29u32;
        sign64 | (exp64 << 52u32) | mant64
    }
}

#[inline]
fn widen_f32_to_f64_bits(r32: u64) -> (res: u64)
    ensures
        res == widen_f32_to_f64_bits_spec(r32),
{
    let r = r32 & 0xFFFF_FFFFu64;
    let sign64 = ((r >> 31) & 1) << 63;
    let exp = (r >> 23) & 0xFF;
    let mant = r & 0x007F_FFFF;
    if exp == 0xFF {
        if mant == 0 {
            sign64 | (0x7FFu64 << 52)
        } else {
            0x7FF8_0000_0000_0000u64
        }
    } else if exp == 0 {
        if mant == 0 {
            sign64
        } else {
            let lz = clz64_exec(mant);
            proof {
                assert(41u32 <= lz && lz <= 63u32
                    && sub(63u32, lz) <= 22u32
                    && 63u32 - lz == sub(63u32, lz)
                    && 52u32 - sub(63u32, lz) == sub(52u32, sub(63u32, lz))
                    && (sub(63u32, lz) as u64) + 874u64 == add(sub(63u32, lz) as u64, 874u64)
                    && add(sub(63u32, lz) as u64, 874u64) <= 896u64)
                    by (bit_vector)
                    requires
                        mant != 0u64,
                        mant == (r & 0x007F_FFFFu64),
                        lz <= 63u32,
                        (mant >> sub(63u32, lz)) == 1u64;
            }
            let b: u32 = 63 - lz;
            let exp64: u64 = (b as u64) + 874;
            let lsh: u32 = 52 - b;
            let mant64: u64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFFu64;
            sign64 | (exp64 << 52) | mant64
        }
    } else {
        proof {
            assert(exp + 896u64 == add(exp, 896u64) && exp + 896u64 <= 1150u64)
                by (bit_vector)
                requires exp == ((r >> 23u32) & 0xFFu64), exp != 0xFFu64;
        }
        let exp64: u64 = exp + 896;
        let mant64: u64 = mant << 29;
        sign64 | (exp64 << 52) | mant64
    }
}

/// Exact lossless widening of `F16` raw 16-bit pattern to `F64` raw bits.
pub closed spec fn widen_f16_to_f64_bits_spec(r16: u64) -> u64 {
    let r = r16 & 0xFFFFu64;
    let sign64 = ((r >> 15u32) & 1u64) << 63u32;
    let exp = (r >> 10u32) & 0x1Fu64;
    let mant = r & 0x03FFu64;
    if exp == 0x1Fu64 {
        if mant == 0u64 {
            sign64 | (0x7FFu64 << 52u32)
        } else {
            0x7FF8_0000_0000_0000u64
        }
    } else if exp == 0u64 {
        if mant == 0u64 {
            sign64
        } else {
            let lz = clz64_spec(mant);
            let b = sub(63u32, lz);
            let exp64 = add(b as u64, 999u64);
            let lsh = sub(52u32, b);
            let mant64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFFu64;
            sign64 | (exp64 << 52u32) | mant64
        }
    } else {
        let exp64 = add(exp, 1008u64);
        let mant64 = mant << 42u32;
        sign64 | (exp64 << 52u32) | mant64
    }
}

#[inline]
fn widen_f16_to_f64_bits(r16: u64) -> (res: u64)
    ensures
        res == widen_f16_to_f64_bits_spec(r16),
{
    let r = r16 & 0xFFFFu64;
    let sign64 = ((r >> 15) & 1) << 63;
    let exp = (r >> 10) & 0x1F;
    let mant = r & 0x03FF;
    if exp == 0x1F {
        if mant == 0 {
            sign64 | (0x7FFu64 << 52)
        } else {
            0x7FF8_0000_0000_0000u64
        }
    } else if exp == 0 {
        if mant == 0 {
            sign64
        } else {
            let lz = clz64_exec(mant);
            proof {
                assert(54u32 <= lz && lz <= 63u32
                    && sub(63u32, lz) <= 9u32
                    && 63u32 - lz == sub(63u32, lz)
                    && 52u32 - sub(63u32, lz) == sub(52u32, sub(63u32, lz))
                    && (sub(63u32, lz) as u64) + 999u64 == add(sub(63u32, lz) as u64, 999u64)
                    && add(sub(63u32, lz) as u64, 999u64) <= 1008u64)
                    by (bit_vector)
                    requires
                        mant != 0u64,
                        mant == (r & 0x03FFu64),
                        lz <= 63u32,
                        (mant >> sub(63u32, lz)) == 1u64;
            }
            let b: u32 = 63 - lz;
            let exp64: u64 = (b as u64) + 999;
            let lsh: u32 = 52 - b;
            let mant64: u64 = (mant << lsh) & 0x000F_FFFF_FFFF_FFFFu64;
            sign64 | (exp64 << 52) | mant64
        }
    } else {
        proof {
            assert(exp + 1008u64 == add(exp, 1008u64) && exp + 1008u64 <= 1038u64)
                by (bit_vector)
                requires exp == ((r >> 10u32) & 0x1Fu64), exp != 0x1Fu64;
        }
        let exp64: u64 = exp + 1008;
        let mant64: u64 = mant << 42;
        sign64 | (exp64 << 52) | mant64
    }
}

/// Exact lossless widening of any float dtype (`F16`, `BF16`, `F32`, `F64`) to `F64` raw bits
/// (canonicalizing any `NaN` to `0x7FF8_0000_0000_0000`).
pub closed spec fn widen_float_to_f64_bits_spec(src: Dtype, raw: u64) -> u64 {
    match src {
        Dtype::F16 => widen_f16_to_f64_bits_spec(raw),
        Dtype::BF16 => widen_f32_to_f64_bits_spec((raw & 0xFFFFu64) << 16u32),
        Dtype::F32 => widen_f32_to_f64_bits_spec(raw),
        Dtype::F64 => {
            if (raw & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
            {
                0x7FF8_0000_0000_0000u64
            } else {
                raw
            }
        }
        _ => 0u64,
    }
}

#[inline]
pub(crate) fn widen_float_to_f64_bits(src: Dtype, raw: u64) -> (res: u64)
    ensures
        res == widen_float_to_f64_bits_spec(src, raw),
{
    match src {
        Dtype::F16 => widen_f16_to_f64_bits(raw),
        Dtype::BF16 => widen_f32_to_f64_bits((raw & 0xFFFFu64) << 16),
        Dtype::F32 => widen_f32_to_f64_bits(raw),
        Dtype::F64 => {
            if (raw & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
            {
                0x7FF8_0000_0000_0000u64
            } else {
                raw
            }
        }
        _ => 0,
    }
}

/// Scalar bitvector tag for `RoundingMode` (`0` = `NearestEven`, `1` = `Truncate`, `2` = `Stochastic`)
/// so `by (bit_vector)` proofs never inspect ADT enum discriminants directly.
pub closed spec fn rounding_tag_spec(rounding: RoundingMode) -> u8 {
    match rounding {
        RoundingMode::NearestEven => 0u8,
        RoundingMode::Truncate => 1u8,
        RoundingMode::Stochastic { .. } => 2u8,
    }
}

pub closed spec fn round_carry_le63_bv_spec(
    shifted: u64,
    rem: u64,
    shift: u32,
    rtag: u8,
    rand_u64: u64,
) -> u64 {
    if rtag == 0u8 {
        let half: u64 = 1u64 << sub(shift, 1u32);
        if rem > half || (rem == half && (shifted & 1u64) == 1u64) {
            1u64
        } else {
            0u64
        }
    } else if rtag == 1u8 {
        0u64
    } else {
        let u_rand: u64 = rand_u64 >> sub(64u32, shift);
        if u_rand < rem { 1u64 } else { 0u64 }
    }
}

/// Pure single-step rounding carry (`0` or `1`) when dropping `shift` low bits (`1 <= shift <= 63`)
/// from an unsigned significand `val` (`shifted = val >> shift`, `rem = val & ((1 << shift) - 1)`).
pub closed spec fn round_carry_le63_spec(
    shifted: u64,
    rem: u64,
    shift: u32,
    rounding: RoundingMode,
    rand_u64: u64,
) -> u64 {
    round_carry_le63_bv_spec(shifted, rem, shift, rounding_tag_spec(rounding), rand_u64)
}

#[inline]
fn round_carry_le63(
    shifted: u64,
    rem: u64,
    shift: u32,
    rounding: RoundingMode,
    rand_u64: u64,
) -> (c: u64)
    requires
        1u32 <= shift <= 63u32,
    ensures
        c == round_carry_le63_spec(shifted, rem, shift, rounding, rand_u64),
        c <= 1u64,
{
    match rounding {
        RoundingMode::NearestEven => {
            let half: u64 = 1u64 << (shift - 1);
            if rem > half || (rem == half && (shifted & 1) == 1) {
                1
            } else {
                0
            }
        }
        RoundingMode::Truncate => 0,
        RoundingMode::Stochastic { .. } => {
            let u_rand: u64 = rand_u64 >> (64 - shift);
            if u_rand < rem { 1 } else { 0 }
        }
    }
}

/// Pure scalar-bitvector core of `f64_bits_to_float_cast_spec` for narrowing targets (`F16`/`BF16`/`F32`),
/// free of ADT enums and tuples so Z3 `by (bit_vector)` proves global properties directly.
pub closed spec fn f64_bits_to_narrow_bv_spec(
    bits: u64,
    w: u32,
    emax_raw: u64,
    mbits: u32,
    bias_u: u64,
    wm: u64,
    rtag: u8,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let sign_bit: u64 = (bits >> 63u32) & 1u64;
    let exp64: u64 = (bits >> 52u32) & 0x7FFu64;
    let mant64: u64 = bits & 0x000F_FFFF_FFFF_FFFFu64;
    let sign_out: u64 = sign_bit << sub(w, 1u32);
    let inf_mag: u64 = emax_raw << mbits;
    let max_fin_mag: u64 = sub(inf_mag, 1u64);
    let qnan_out: u64 = inf_mag | (1u64 << sub(mbits, 1u32));
    let clamp_fin: bool = saturate_overflow || (rtag == 1u8);
    let ovf_out: u64 = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });

    let raw_unmasked: u64 = if exp64 == 0x7FFu64 {
        if mant64 == 0u64 {
            sign_out | inf_mag
        } else {
            qnan_out
        }
    } else if exp64 == 0u64 {
        sign_out
    } else {
        let full_m: u64 = 0x0010_0000_0000_0000u64 | mant64;
        let exp_max_f64: u64 = add(1023u64, bias_u);
        let exp_min_norm_f64: u64 = sub(1024u64, bias_u);
        if exp64 > exp_max_f64 {
            ovf_out
        } else if exp64 >= exp_min_norm_f64 {
            let e_out: u64 = add(sub(exp64, 1023u64), bias_u);
            let shift: u32 = sub(52u32, mbits);
            let shifted: u64 = mant64 >> shift;
            let rem: u64 = mant64 & sub(1u64 << shift, 1u64);
            let round_up: u64 = round_carry_le63_bv_spec(shifted, rem, shift, rtag, rand_u64);
            let m_out: u64 = add(shifted, round_up);
            if m_out >= (1u64 << mbits) {
                let e_next: u64 = add(e_out, 1u64);
                if e_next >= emax_raw {
                    ovf_out
                } else {
                    sign_out | (e_next << mbits)
                }
            } else {
                sign_out | (e_out << mbits) | m_out
            }
        } else {
            let shift_u: u64 = add(sub(exp_min_norm_f64, exp64), sub(52u32, mbits) as u64);
            if shift_u <= 63u64 {
                let shift: u32 = shift_u as u32;
                let shifted: u64 = full_m >> shift;
                let rem: u64 = full_m & sub(1u64 << shift, 1u64);
                let round_up: u64 = round_carry_le63_bv_spec(shifted, rem, shift, rtag, rand_u64);
                let m_out: u64 = add(shifted, round_up);
                sign_out | m_out
            } else if shift_u == 64u64 {
                let round_up: u64 = if rtag == 2u8 && rand_u64 < full_m { 1u64 } else { 0u64 };
                sign_out | round_up
            } else if shift_u <= 116u64 {
                let rsh: u32 = sub(shift_u, 64u64) as u32;
                let thresh: u64 = full_m >> rsh;
                let round_up: u64 = if rtag == 2u8 && rand_u64 < thresh { 1u64 } else { 0u64 };
                sign_out | round_up
            } else {
                sign_out
            }
        }
    };
    raw_unmasked & wm
}

pub closed spec fn f64_bits_to_f64_canon_bv_spec(bits: u64) -> u64 {
    if (bits & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
        && (bits & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
    {
        0x7FF8_0000_0000_0000u64
    } else {
        bits
    }
}

/// Pure single-step conversion of `F64` raw bits `bits` into float `dst` (`F16`, `BF16`, `F32`, `F64`)
/// under `(rounding, rand_u64, saturate_overflow)`.
pub closed spec fn f64_bits_to_float_cast_spec(
    bits: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let rtag = rounding_tag_spec(rounding);
    match dst {
        Dtype::F64 => f64_bits_to_f64_canon_bv_spec(bits),
        Dtype::F16 => f64_bits_to_narrow_bv_spec(bits, 16u32, 0x1Fu64, 10u32, 15u64, 0xFFFFu64, rtag, rand_u64, saturate_overflow),
        Dtype::BF16 => f64_bits_to_narrow_bv_spec(bits, 16u32, 0xFFu64, 7u32, 127u64, 0xFFFFu64, rtag, rand_u64, saturate_overflow),
        _ => f64_bits_to_narrow_bv_spec(bits, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag, rand_u64, saturate_overflow),
    }
}

#[inline]
pub(crate) fn f64_bits_to_float_cast(
    bits: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> (res: u64)
    requires
        dst.is_float_spec(),
    ensures
        res == f64_bits_to_float_cast_spec(bits, dst, rounding, rand_u64, saturate_overflow),
        (res & dst.width_mask_spec()) == res,
{
    if matches!(dst, Dtype::F64) {
        let out = if (bits & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
            && (bits & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
        {
            0x7FF8_0000_0000_0000u64
        } else {
            bits
        };
        proof {
            assert((out & 0xFFFF_FFFF_FFFF_FFFFu64) == out) by (bit_vector);
        }
        return out;
    }
    let (w, emax_raw, mbits, bias_u): (u32, u64, u32, u64) = match dst {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        _ => (32, 0xFF, 23, 127),
    };
    let wm = dst.width_mask();
    let sign_bit: u64 = (bits >> 63) & 1;
    let exp64: u64 = (bits >> 52) & 0x7FF;
    let mant64: u64 = bits & 0x000F_FFFF_FFFF_FFFFu64;
    let sign_out: u64 = sign_bit << (w - 1);
    proof {
        assert(((emax_raw == 0x1Fu64 && mbits == 10u32)
            || (emax_raw == 0xFFu64 && mbits == 7u32)
            || (emax_raw == 0xFFu64 && mbits == 23u32))
            ==> (emax_raw << mbits) >= 0x7C00u64
                && sub(emax_raw << mbits, 1u64) == (emax_raw << mbits) - 1u64)
            by (bit_vector);
    }
    let inf_mag: u64 = emax_raw << mbits;
    let max_fin_mag: u64 = inf_mag - 1;
    let qnan_out: u64 = inf_mag | (1u64 << (mbits - 1));
    let clamp_fin: bool = saturate_overflow || matches!(rounding, RoundingMode::Truncate);
    let ovf_out: u64 = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });

    let raw_unmasked: u64 = if exp64 == 0x7FF {
        if mant64 == 0 {
            sign_out | inf_mag
        } else {
            qnan_out
        }
    } else if exp64 == 0 {
        sign_out
    } else {
        let full_m: u64 = 0x0010_0000_0000_0000u64 | mant64;
        let exp_max_f64: u64 = 1023 + bias_u;
        let exp_min_norm_f64: u64 = 1024 - bias_u;
        if exp64 > exp_max_f64 {
            ovf_out
        } else if exp64 >= exp_min_norm_f64 {
            proof {
                assert((bias_u == 15u64 || bias_u == 127u64)
                    && exp_min_norm_f64 == sub(1024u64, bias_u)
                    && exp_max_f64 == add(1023u64, bias_u)
                    && exp_min_norm_f64 <= exp64 && exp64 <= exp_max_f64
                    ==> add(sub(exp64, 1023u64), bias_u) <= 254u64
                        && (exp64 + bias_u - 1023u64) == add(sub(exp64, 1023u64), bias_u))
                    by (bit_vector);
            }
            let e_out: u64 = exp64 + bias_u - 1023;
            let shift: u32 = 52 - mbits;
            proof {
                assert((mbits == 7u32 || mbits == 10u32 || mbits == 23u32)
                    && shift == sub(52u32, mbits)
                    ==> 29u32 <= shift && shift <= 45u32 && (1u64 << shift) >= 1u64)
                    by (bit_vector);
            }
            let shifted: u64 = mant64 >> shift;
            let rem: u64 = mant64 & ((1u64 << shift) - 1);
            let round_up: u64 = round_carry_le63(shifted, rem, shift, rounding, rand_u64);
            proof {
                assert(29u32 <= shift && shift <= 45u32
                    && shifted == (mant64 >> shift)
                    && round_up <= 1u64
                    ==> shifted <= 0xFFFF_FFFF_FFFFu64 && add(shifted, round_up) == shifted + round_up)
                    by (bit_vector);
            }
            let m_out: u64 = shifted + round_up;
            if m_out >= (1u64 << mbits) {
                let e_next: u64 = e_out + 1;
                if e_next >= emax_raw {
                    ovf_out
                } else {
                    sign_out | (e_next << mbits)
                }
            } else {
                sign_out | (e_out << mbits) | m_out
            }
        } else {
            let sub_m: u32 = 52 - mbits;
            proof {
                assert((bias_u == 15u64 || bias_u == 127u64)
                    && (mbits == 7u32 || mbits == 10u32 || mbits == 23u32)
                    && exp_min_norm_f64 == sub(1024u64, bias_u)
                    && 1u64 <= exp64 && exp64 < exp_min_norm_f64
                    && sub_m == sub(52u32, mbits)
                    ==> 30u64 <= add(sub(exp_min_norm_f64, exp64), sub_m as u64)
                        && add(sub(exp_min_norm_f64, exp64), sub_m as u64) <= 1053u64
                        && (exp_min_norm_f64 - exp64) + (sub_m as u64) == add(sub(exp_min_norm_f64, exp64), sub_m as u64))
                    by (bit_vector);
            }
            let shift_u: u64 = (exp_min_norm_f64 - exp64) + (sub_m as u64);
            if shift_u <= 63 {
                #[cfg_attr(verus_only, verifier::truncate)]
                let shift: u32 = shift_u as u32;
                proof {
                    assert(30u64 <= shift_u && shift_u <= 63u64 && shift == (shift_u as u32)
                        ==> 30u32 <= shift && shift <= 63u32 && (1u64 << shift) >= 1u64)
                        by (bit_vector);
                }
                let shifted: u64 = full_m >> shift;
                let rem: u64 = full_m & ((1u64 << shift) - 1);
                let round_up: u64 = round_carry_le63(shifted, rem, shift, rounding, rand_u64);
                proof {
                    assert(30u32 <= shift && shift <= 63u32
                        && shifted == (full_m >> shift)
                        && round_up <= 1u64
                        ==> shifted <= 0xFFFF_FFFF_FFFFu64 && add(shifted, round_up) == shifted + round_up)
                        by (bit_vector);
                }
                let m_out: u64 = shifted + round_up;
                sign_out | m_out
            } else if shift_u == 64 {
                let round_up: u64 = match rounding {
                    RoundingMode::Stochastic { .. } => {
                        if rand_u64 < full_m { 1 } else { 0 }
                    }
                    _ => 0,
                };
                sign_out | round_up
            } else if shift_u <= 116 {
                #[cfg_attr(verus_only, verifier::truncate)]
                let rsh: u32 = (shift_u - 64) as u32;
                proof {
                    assert(65u64 <= shift_u && shift_u <= 116u64 && rsh == ((shift_u - 64u64) as u32)
                        ==> 1u32 <= rsh && rsh <= 52u32 && rsh == (sub(shift_u, 64u64) as u32))
                        by (bit_vector);
                }
                let thresh: u64 = full_m >> rsh;
                let round_up: u64 = match rounding {
                    RoundingMode::Stochastic { .. } => {
                        if rand_u64 < thresh { 1 } else { 0 }
                    }
                    _ => 0,
                };
                sign_out | round_up
            } else {
                sign_out
            }
        }
    };
    let res: u64 = raw_unmasked & wm;
    proof {
        assert(((raw_unmasked & wm) & wm) == (raw_unmasked & wm)) by (bit_vector);
    }
    res
}

/// Pure single-step `(sign_bit, mag)` integer-to-float conversion (`mag in 0..=u64::MAX`,
/// zero double-rounding even on 64-bit `I64`/`U64`).
pub closed spec fn sign_mag_to_float_cast_spec(
    sign_bit: u64,
    mag: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let wm = dst.width_mask_spec();
    if mag == 0u64 {
        0u64
    } else {
        let lz: u32 = clz64_spec(mag);
        let b: u32 = sub(63u32, lz);
        let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dst {
            Dtype::F16 => (16u32, 0x1Fu64, 10u32, 15u32),
            Dtype::BF16 => (16u32, 0xFFu64, 7u32, 127u32),
            Dtype::F32 => (32u32, 0xFFu64, 23u32, 127u32),
            _ => (64u32, 0x7FFu64, 52u32, 1023u32),
        };
        let sign_out: u64 = (sign_bit & 1u64) << sub(w, 1u32);
        let inf_mag: u64 = emax_raw << mbits;
        let max_fin_mag: u64 = sub(inf_mag, 1u64);
        let clamp_fin: bool = saturate_overflow || matches!(rounding, RoundingMode::Truncate);
        let ovf_out: u64 = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });
        if b > bias {
            ovf_out & wm
        } else {
            let exp_out: u64 = add(bias, b) as u64;
            let mbits_mask: u64 = sub(1u64 << mbits, 1u64);
            let raw_unmasked: u64 = if b <= mbits {
                let lsh: u32 = sub(mbits, b);
                let mant: u64 = (mag << lsh) & mbits_mask;
                sign_out | (exp_out << mbits) | mant
            } else {
                let rsh: u32 = sub(b, mbits);
                let shifted: u64 = mag >> rsh;
                let rem: u64 = mag & sub(1u64 << rsh, 1u64);
                let round_up: u64 = round_carry_le63_spec(shifted, rem, rsh, rounding, rand_u64);
                let m_full: u64 = add(shifted, round_up);
                if m_full >= (1u64 << add(mbits, 1u32)) {
                    let e_next: u64 = add(exp_out, 1u64);
                    if e_next >= emax_raw {
                        ovf_out
                    } else {
                        sign_out | (e_next << mbits)
                    }
                } else {
                    let mant: u64 = m_full & mbits_mask;
                    sign_out | (exp_out << mbits) | mant
                }
            };
            raw_unmasked & wm
        }
    }
}

#[inline]
fn sign_mag_to_float_cast(
    sign_bit: u64,
    mag: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> (res: u64)
    requires
        dst.is_float_spec(),
    ensures
        res == sign_mag_to_float_cast_spec(sign_bit, mag, dst, rounding, rand_u64, saturate_overflow),
        (res & dst.width_mask_spec()) == res,
{
    let wm = dst.width_mask();
    if mag == 0 {
        proof {
            assert((0u64 & wm) == 0u64) by (bit_vector);
        }
        return 0;
    }
    let lz: u32 = clz64_exec(mag);
    let b: u32 = 63 - lz;
    let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dst {
        Dtype::F16 => (16, 0x1F, 10, 15),
        Dtype::BF16 => (16, 0xFF, 7, 127),
        Dtype::F32 => (32, 0xFF, 23, 127),
        _ => (64, 0x7FF, 52, 1023),
    };
    proof {
        assert(((emax_raw == 0x1Fu64 && mbits == 10u32 && bias == 15u32)
            || (emax_raw == 0xFFu64 && mbits == 7u32 && bias == 127u32)
            || (emax_raw == 0xFFu64 && mbits == 23u32 && bias == 127u32)
            || (emax_raw == 0x7FFu64 && mbits == 52u32 && bias == 1023u32))
            ==> (emax_raw << mbits) >= 0x7C00u64
                && sub(emax_raw << mbits, 1u64) == (emax_raw << mbits) - 1u64
                && (1u64 << mbits) >= 128u64
                && (1u64 << add(mbits, 1u32)) >= 256u64)
            by (bit_vector);
    }
    let sign_out: u64 = (sign_bit & 1) << (w - 1);
    let inf_mag: u64 = emax_raw << mbits;
    let max_fin_mag: u64 = inf_mag - 1;
    let clamp_fin: bool = saturate_overflow || matches!(rounding, RoundingMode::Truncate);
    let ovf_out: u64 = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });
    if b > bias {
        let out = ovf_out & wm;
        proof {
            assert(((ovf_out & wm) & wm) == (ovf_out & wm)) by (bit_vector);
        }
        return out;
    }
    proof {
        assert(b <= 63u32 && bias <= 1023u32 ==> add(bias, b) == bias + b && bias + b <= 1086u32)
            by (bit_vector);
    }
    let exp_out: u64 = (bias + b) as u64;
    let mbits_mask: u64 = (1u64 << mbits) - 1;
    let raw_unmasked: u64 = if b <= mbits {
        let lsh: u32 = mbits - b;
        let mant: u64 = (mag << lsh) & mbits_mask;
        sign_out | (exp_out << mbits) | mant
    } else {
        let rsh: u32 = b - mbits;
        proof {
            assert((mbits == 7u32 || mbits == 10u32 || mbits == 23u32 || mbits == 52u32)
                && b <= 63u32 && b > mbits && rsh == sub(b, mbits)
                ==> 1u32 <= rsh && rsh <= 56u32 && (1u64 << rsh) >= 2u64)
                by (bit_vector);
        }
        let shifted: u64 = mag >> rsh;
        let rem: u64 = mag & ((1u64 << rsh) - 1);
        let round_up: u64 = round_carry_le63(shifted, rem, rsh, rounding, rand_u64);
        proof {
            assert(1u32 <= rsh && rsh <= 56u32
                && shifted == (mag >> rsh)
                && round_up <= 1u64
                ==> shifted <= 0x7FFF_FFFF_FFFF_FFFFu64 && add(shifted, round_up) == shifted + round_up)
                by (bit_vector);
            assert(exp_out <= 1086u64 ==> add(exp_out, 1u64) == exp_out + 1u64) by (bit_vector);
        }
        let m_full: u64 = shifted + round_up;
        if m_full >= (1u64 << (mbits + 1)) {
            let e_next: u64 = exp_out + 1;
            if e_next >= emax_raw {
                ovf_out
            } else {
                sign_out | (e_next << mbits)
            }
        } else {
            let mant: u64 = m_full & mbits_mask;
            sign_out | (exp_out << mbits) | mant
        }
    };
    let res: u64 = raw_unmasked & wm;
    proof {
        assert(((raw_unmasked & wm) & wm) == (raw_unmasked & wm)) by (bit_vector);
    }
    res
}

/// Pure integer-to-float conversion over raw integer `src` bits.
pub closed spec fn int_to_float_cast_spec(
    src: Dtype,
    raw: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> u64 {
    let r = raw & src.width_mask_spec();
    if src.is_unsigned_int_spec() {
        sign_mag_to_float_cast_spec(0u64, r, dst, rounding, rand_u64, saturate_overflow)
    } else {
        // Two's-complement signed integer (without XOR shift used by `int_raw_to_signed` on U*):
        let sval: i64 = int_raw_to_signed_spec(src, r);
        let sign_bit: u64 = if sval < 0i64 { 1u64 } else { 0u64 };
        let mag: u64 = if sval < 0i64 { sub(0u64, sval as u64) } else { sval as u64 };
        sign_mag_to_float_cast_spec(sign_bit, mag, dst, rounding, rand_u64, saturate_overflow)
    }
}

#[inline]
pub(crate) fn int_to_float_cast(
    src: Dtype,
    raw: u64,
    dst: Dtype,
    rounding: RoundingMode,
    rand_u64: u64,
    saturate_overflow: bool,
) -> (res: u64)
    requires
        !src.is_float_spec(),
        dst.is_float_spec(),
    ensures
        res == int_to_float_cast_spec(src, raw, dst, rounding, rand_u64, saturate_overflow),
        (res & dst.width_mask_spec()) == res,
{
    let r = raw & src.width_mask();
    if src.is_unsigned_int() {
        sign_mag_to_float_cast(0, r, dst, rounding, rand_u64, saturate_overflow)
    } else {
        let sval: i64 = int_raw_to_signed(src, r);
        let sign_bit: u64 = if sval < 0 { 1 } else { 0 };
        #[cfg_attr(verus_only, verifier::truncate)]
        let sval_u: u64 = sval as u64;
        let mag: u64 = if sval < 0 {
            let m = (0u64).wrapping_sub(sval_u);
            proof { assert((0u64).wrapping_sub(sval_u) == sub(0u64, sval_u)) by (bit_vector); }
            m
        } else {
            sval_u
        };
        sign_mag_to_float_cast(sign_bit, mag, dst, rounding, rand_u64, saturate_overflow)
    }
}

/// Pure saturating integer-to-integer conversion (lossless on all widening casts, saturating on narrowing).
pub closed spec fn int_to_int_cast_spec(src: Dtype, raw: u64, dst: Dtype) -> u64 {
    let r = raw & src.width_mask_spec();
    let dst_wm = dst.width_mask_spec();
    let dst_w = dst.bit_width_spec();
    if src == dst {
        r
    } else if src.is_unsigned_int_spec() {
        if dst.is_unsigned_int_spec() {
            if r > dst_wm { dst_wm } else { r }
        } else {
            let max_pos: u64 = sub(1u64 << sub(dst_w, 1u32), 1u64);
            if r > max_pos { max_pos } else { r }
        }
    } else {
        let sval: i64 = int_raw_to_signed_spec(src, r);
        if dst.is_unsigned_int_spec() {
            if sval <= 0i64 {
                0u64
            } else {
                let u: u64 = sval as u64;
                if u > dst_wm { dst_wm } else { u }
            }
        } else if dst_w == 64u32 {
            sval as u64
        } else {
            let lim: i64 = (1u64 << sub(dst_w, 1u32)) as i64;
            let lo: i64 = sub(0i64, lim);
            let hi: i64 = sub(lim, 1i64);
            let clamped: i64 = if sval < lo {
                lo
            } else if sval > hi {
                hi
            } else {
                sval
            };
            int_signed_to_raw_spec(dst, clamped) & dst_wm
        }
    }
}

#[inline]
pub(crate) fn int_to_int_cast(src: Dtype, raw: u64, dst: Dtype) -> (res: u64)
    requires
        !src.is_float_spec(),
        !dst.is_float_spec(),
    ensures
        res == int_to_int_cast_spec(src, raw, dst),
        (res & dst.width_mask_spec()) == res,
{
    let src_wm = src.width_mask();
    let r = raw & src_wm;
    let dst_wm = dst.width_mask();
    let dst_w = dst.bit_width();
    if src.eq_dtype(dst) {
        proof {
            assert(((raw & src_wm) & src_wm) == (raw & src_wm)) by (bit_vector);
        }
        return r;
    }
    if src.is_unsigned_int() {
        if dst.is_unsigned_int() {
            let out = if r > dst_wm { dst_wm } else { r };
            proof {
                assert(((dst_wm == 0xFFu64) || (dst_wm == 0xFFFFu64)
                    || (dst_wm == 0xFFFF_FFFFu64) || (dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    && out == (if r > dst_wm { dst_wm } else { r })
                    ==> (out & dst_wm) == out)
                    by (bit_vector);
            }
            out
        } else {
            proof {
                assert((dst_w == 8u32 || dst_w == 16u32 || dst_w == 32u32 || dst_w == 64u32)
                    ==> (1u64 << sub(dst_w, 1u32)) >= 128u64)
                    by (bit_vector);
            }
            let max_pos: u64 = (1u64 << (dst_w - 1)) - 1;
            let out = if r > max_pos { max_pos } else { r };
            proof {
                assert(((dst_w == 8u32 && dst_wm == 0xFFu64)
                    || (dst_w == 16u32 && dst_wm == 0xFFFFu64)
                    || (dst_w == 32u32 && dst_wm == 0xFFFF_FFFFu64)
                    || (dst_w == 64u32 && dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    && max_pos == sub(1u64 << sub(dst_w, 1u32), 1u64)
                    && out == (if r > max_pos { max_pos } else { r })
                    ==> (out & dst_wm) == out)
                    by (bit_vector);
            }
            out
        }
    } else {
        let sval: i64 = int_raw_to_signed(src, r);
        if dst.is_unsigned_int() {
            if sval <= 0 {
                proof { assert((0u64 & dst_wm) == 0u64) by (bit_vector); }
                0
            } else {
                #[cfg_attr(verus_only, verifier::truncate)]
                let u: u64 = sval as u64;
                let out = if u > dst_wm { dst_wm } else { u };
                proof {
                    assert(((dst_wm == 0xFFu64) || (dst_wm == 0xFFFFu64)
                        || (dst_wm == 0xFFFF_FFFFu64) || (dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                        && out == (if u > dst_wm { dst_wm } else { u })
                        ==> (out & dst_wm) == out)
                        by (bit_vector);
                }
                out
            }
        } else if dst_w == 64 {
            #[cfg_attr(verus_only, verifier::truncate)]
            let out: u64 = sval as u64;
            proof {
                assert(dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64 ==> (out & dst_wm) == out) by (bit_vector);
            }
            out
        } else {
            proof {
                assert((dst_w == 8u32 || dst_w == 16u32 || dst_w == 32u32)
                    ==> ((1u64 << sub(dst_w, 1u32)) as i64) >= 128i64
                        && ((1u64 << sub(dst_w, 1u32)) as i64) <= 0x8000_0000i64
                        && sub(0i64, ((1u64 << sub(dst_w, 1u32)) as i64)) == 0i64 - ((1u64 << sub(dst_w, 1u32)) as i64)
                        && sub(((1u64 << sub(dst_w, 1u32)) as i64), 1i64) == ((1u64 << sub(dst_w, 1u32)) as i64) - 1i64)
                    by (bit_vector);
            }
            let lim_u: u64 = 1u64 << (dst_w - 1);
            #[cfg_attr(verus_only, verifier::truncate)]
            let lim: i64 = lim_u as i64;
            let lo: i64 = 0i64 - lim;
            let hi: i64 = lim - 1;
            let clamped: i64 = if sval < lo {
                lo
            } else if sval > hi {
                hi
            } else {
                sval
            };
            let raw_s = int_signed_to_raw(dst, clamped);
            let out = raw_s & dst_wm;
            proof {
                assert(((raw_s & dst_wm) & dst_wm) == (raw_s & dst_wm)) by (bit_vector);
            }
            out
        }
    }
}

/// Complete, pure, FPU-free mathematical specification of single-element reader-side conversion.
#[verifier::opaque]
pub open spec fn spec_cast_elem(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
) -> u64 {
    let r = raw_bits & src_dtype.width_mask_spec();
    let dst_dtype = dst_spec.out_dtype;
    if dst_spec.nodata_to_nan && dst_dtype.is_float_spec() && nodata.is_nodata_raw_spec(src_dtype, r) {
        canonical_qnan_bits_spec(dst_dtype)
    } else if src_dtype == dst_dtype {
        r
    } else if src_dtype.is_float_spec() && dst_dtype.is_float_spec() {
        let f64_bits = widen_float_to_f64_bits_spec(src_dtype, r);
        f64_bits_to_float_cast_spec(
            f64_bits,
            dst_dtype,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else if !src_dtype.is_float_spec() && dst_dtype.is_float_spec() {
        int_to_float_cast_spec(
            src_dtype,
            r,
            dst_dtype,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else if !src_dtype.is_float_spec() && !dst_dtype.is_float_spec() {
        int_to_int_cast_spec(src_dtype, r, dst_dtype)
    } else {
        0u64
    }
}

#[inline]
pub(crate) fn cast_elem(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
) -> (res: u64)
    requires
        dst_spec.is_supported_from_spec(src_dtype),
    ensures
        res == spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64),
        (res & dst_spec.out_dtype.width_mask_spec()) == res,
{
    let src_wm = src_dtype.width_mask();
    let r = raw_bits & src_wm;
    let dst_dtype = dst_spec.out_dtype;
    proof { reveal(spec_cast_elem); }
    if dst_spec.nodata_to_nan && dst_dtype.is_float() && nodata.is_nodata_raw(src_dtype, r) {
        return canonical_qnan_bits(dst_dtype);
    }
    if src_dtype.eq_dtype(dst_dtype) {
        proof {
            assert(((raw_bits & src_wm) & src_wm) == (raw_bits & src_wm)) by (bit_vector);
        }
        return r;
    }
    if src_dtype.is_float() {
        let f64_bits = widen_float_to_f64_bits(src_dtype, r);
        f64_bits_to_float_cast(
            f64_bits,
            dst_dtype,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else if dst_dtype.is_float() {
        int_to_float_cast(
            src_dtype,
            r,
            dst_dtype,
            dst_spec.rounding,
            rand_u64,
            dst_spec.saturate_overflow,
        )
    } else {
        int_to_int_cast(src_dtype, r, dst_dtype)
    }
}

#[inline]
pub(crate) fn cast_elem_checked(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
) -> (res: Result<u64, LpcodecError>)
    ensures
        match res {
            Ok(v) => {
                dst_spec.is_supported_from_spec(src_dtype)
                && v == spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64)
                && (v & dst_spec.out_dtype.width_mask_spec()) == v
            }
            Err(_) => !dst_spec.is_supported_from_spec(src_dtype),
        },
{
    if !dst_spec.is_supported_from(src_dtype) {
        return Err(LpcodecError::UnsupportedDtype);
    }
    Ok(cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64))
}

// =========================================================================
// Deterministic Sub-Chunk Stochastic Rounding Keystream (`Threefry-4x32-12`)
// =========================================================================

#[verifier::opaque]
pub open spec fn stochastic_subchunk_key_spec(seed: [u32; 4], tile_id: u64) -> [u32; 4] {
    threefry4x32_12_spec(
        seed,
        [tile_id as u32, (tile_id >> 32u64) as u32, DOMAIN_SUBCHUNK_SPLIT, 0u32],
    )
}

/// Pure spec: 64-bit random draw for `(rounding, tile_id, local_idx)` (`0` when deterministic).
#[verifier::opaque]
pub open spec fn rounding_rand_u64_spec(
    rounding: RoundingMode,
    tile_id: u64,
    local_idx: nat,
) -> u64 {
    match rounding {
        RoundingMode::Stochastic { seed } => {
            dither_u64_at_spec(stochastic_subchunk_key_spec(seed, tile_id), local_idx)
        }
        _ => 0u64,
    }
}

#[inline]
pub(crate) fn rounding_rand_u64(
    rounding: RoundingMode,
    tile_id: u64,
    local_idx: usize,
) -> (res: u64)
    ensures
        res == rounding_rand_u64_spec(rounding, tile_id, local_idx as nat),
{
    proof {
        reveal(stochastic_subchunk_key_spec);
        reveal(rounding_rand_u64_spec);
    }
    match rounding {
        RoundingMode::Stochastic { seed } => {
            let sc_key = derive_subchunk_key(seed, tile_id);
            dither_u64_at(sc_key, local_idx)
        }
        _ => 0,
    }
}

/// Pure spec: elementwise conversion of a decoded tile's `raw: Seq<u64>` at `tile_id`.
#[verifier::opaque]
pub open spec fn spec_cast_tile_elems(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    tile_id: u64,
    raw: Seq<u64>,
) -> Seq<u64> {
    Seq::new(raw.len(), |k: int| {
        spec_cast_elem(
            src_dtype,
            dst_spec,
            nodata,
            raw[k],
            rounding_rand_u64_spec(dst_spec.rounding, tile_id, k as nat),
        )
    })
}

pub proof fn lemma_spec_cast_tile_elems_len(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    tile_id: u64,
    raw: Seq<u64>,
)
    ensures
        spec_cast_tile_elems(src_dtype, dst_spec, nodata, tile_id, raw).len() == raw.len(),
        forall|k: int| 0 <= k < raw.len() ==>
            #[trigger] spec_cast_tile_elems(src_dtype, dst_spec, nodata, tile_id, raw)[k]
                == spec_cast_elem(
                    src_dtype,
                    dst_spec,
                    nodata,
                    raw[k],
                    rounding_rand_u64_spec(dst_spec.rounding, tile_id, k as nat),
                ),
{
    reveal(spec_cast_tile_elems);
}

/// Convert `raw: &mut Vec<u64>` in place in L1 cache, using fast bitwise-mask loop when
/// `src_dtype == dst_spec.out_dtype && !dst_spec.nodata_to_nan` and 16-lane `dither_u64_x16`
/// batching when `RoundingMode::Stochastic` is active.
pub(crate) fn cast_tile_elems_in_place(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    tile_id: u64,
    raw: &mut Vec<u64>,
)
    requires
        dst_spec.is_supported_from_spec(src_dtype),
    ensures
        final(raw)@.len() == old(raw)@.len(),
        final(raw)@ =~= spec_cast_tile_elems(src_dtype, dst_spec, nodata, tile_id, old(raw)@),
        forall|k: int| 0 <= k < final(raw)@.len() ==> (#[trigger] final(raw)@[k] & dst_spec.out_dtype.width_mask_spec()) == final(raw)@[k],
{
    let ghost orig = raw@;
    let n = raw.len();
    if src_dtype.eq_dtype(dst_spec.out_dtype) && (!dst_spec.nodata_to_nan || !dst_spec.out_dtype.is_float()) {
        let wm = src_dtype.width_mask();
        let mut k: usize = 0;
        while k < n
            invariant
                0 <= k <= n,
                n == orig.len(),
                raw@.len() == n,
                src_dtype == dst_spec.out_dtype,
                !dst_spec.nodata_to_nan || !dst_spec.out_dtype.is_float_spec(),
                wm == src_dtype.width_mask_spec(),
                forall|i: int| 0 <= i < k ==> (
                    raw@[i] == spec_cast_elem(
                        src_dtype, dst_spec, nodata, orig[i],
                        rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                    )
                    && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                ),
                forall|i: int| k <= i < n ==> raw@[i] == orig[i],
            decreases n - k,
        {
            let v = raw[k];
            let mv = v & wm;
            let ghost pre = raw@;
            raw.set(k, mv);
            k += 1;
            proof {
                lemma_cast_elem_width_and_identity(
                    src_dtype, dst_spec, nodata, v,
                    rounding_rand_u64_spec(dst_spec.rounding, tile_id, (k - 1) as nat),
                );
                assert(((v & wm) & wm) == (v & wm)) by (bit_vector);
                assert forall|i: int| 0 <= i < k implies (
                    raw@[i] == spec_cast_elem(
                        src_dtype, dst_spec, nodata, orig[i],
                        rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                    )
                    && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                ) by {
                    if i < (k - 1) as int {
                        assert(raw@[i] == pre[i]);
                    }
                };
            }
        }
        proof { reveal(spec_cast_tile_elems); }
        return;
    }

    match dst_spec.rounding {
        RoundingMode::Stochastic { seed } => {
            let sc_key = derive_subchunk_key(seed, tile_id);
            proof { reveal(stochastic_subchunk_key_spec); }
            let n_blocks16 = n / 16;
            let n_vec = n_blocks16 * 16;
            let mut base: usize = 0;
            while base < n_vec
                invariant
                    0 <= base <= n_vec,
                    n_vec == (n / 16) * 16,
                    n_vec <= n,
                    base % 16 == 0,
                    n == orig.len(),
                    raw@.len() == n,
                    dst_spec.is_supported_from_spec(src_dtype),
                    dst_spec.rounding == (RoundingMode::Stochastic { seed }),
                    sc_key == stochastic_subchunk_key_spec(seed, tile_id),
                    forall|k: int| 0 <= k < base ==> (
                        raw@[k] == spec_cast_elem(
                            src_dtype, dst_spec, nodata, orig[k],
                            rounding_rand_u64_spec(dst_spec.rounding, tile_id, k as nat),
                        )
                        && (#[trigger] raw@[k] & dst_spec.out_dtype.width_mask_spec()) == raw@[k]
                    ),
                    forall|k: int| base <= k < n ==> raw@[k] == orig[k],
                decreases n_vec - base,
            {
                proof {
                    let b_u = base;
                    assert(b_u % 16usize == 0usize ==> (b_u & 15usize) == 0usize) by (bit_vector);
                    assert((base as nat) + 16 <= n as nat) by (nonlinear_arith)
                        requires base < n_vec, n_vec == (n / 16) * 16, base % 16 == 0;
                }
                let rands = dither_u64_x16(sc_key, base);
                let mut j: usize = 0;
                while j < 16
                    invariant
                        0 <= j <= 16,
                        base + 16 <= n,
                        n == orig.len(),
                        raw@.len() == n,
                        dst_spec.is_supported_from_spec(src_dtype),
                        dst_spec.rounding == (RoundingMode::Stochastic { seed }),
                        sc_key == stochastic_subchunk_key_spec(seed, tile_id),
                        forall|q: int| 0 <= q < 16 ==> #[trigger] rands@[q] == dither_u64_at_spec(sc_key, (base as nat) + (q as nat)),
                        forall|k: int| 0 <= k < base + j ==> (
                            raw@[k] == spec_cast_elem(
                                src_dtype, dst_spec, nodata, orig[k],
                                rounding_rand_u64_spec(dst_spec.rounding, tile_id, k as nat),
                            )
                            && (#[trigger] raw@[k] & dst_spec.out_dtype.width_mask_spec()) == raw@[k]
                        ),
                        forall|k: int| base + j <= k < n ==> raw@[k] == orig[k],
                    decreases 16 - j,
                {
                    let idx = base + j;
                    let v = raw[idx];
                    let cv = cast_elem(src_dtype, dst_spec, nodata, v, rands[j]);
                    let ghost pre = raw@;
                    raw.set(idx, cv);
                    j += 1;
                    proof {
                        reveal(rounding_rand_u64_spec);
                        assert forall|k: int| 0 <= k < base + j implies (
                            raw@[k] == spec_cast_elem(
                                src_dtype, dst_spec, nodata, orig[k],
                                rounding_rand_u64_spec(dst_spec.rounding, tile_id, k as nat),
                            )
                            && (#[trigger] raw@[k] & dst_spec.out_dtype.width_mask_spec()) == raw@[k]
                        ) by {
                            if k < idx as int {
                                assert(raw@[k] == pre[k]);
                            } else {
                                assert(k == idx as int);
                                let q = (idx - base) as int;
                                assert(rands@[q] == dither_u64_at_spec(sc_key, (base as nat) + (q as nat)));
                                assert((base as nat) + (q as nat) == idx as nat);
                            }
                        };
                    }
                }
                base += 16;
            }
            let mut k: usize = n_vec;
            while k < n
                invariant
                    n_vec <= k <= n,
                    n == orig.len(),
                    raw@.len() == n,
                    dst_spec.is_supported_from_spec(src_dtype),
                    dst_spec.rounding == (RoundingMode::Stochastic { seed }),
                    sc_key == stochastic_subchunk_key_spec(seed, tile_id),
                    forall|i: int| 0 <= i < k ==> (
                        raw@[i] == spec_cast_elem(
                            src_dtype, dst_spec, nodata, orig[i],
                            rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                        )
                        && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                    ),
                    forall|i: int| k <= i < n ==> raw@[i] == orig[i],
                decreases n - k,
            {
                let v = raw[k];
                let ru = dither_u64_at(sc_key, k);
                let cv = cast_elem(src_dtype, dst_spec, nodata, v, ru);
                let ghost pre = raw@;
                raw.set(k, cv);
                k += 1;
                proof {
                    reveal(rounding_rand_u64_spec);
                    assert forall|i: int| 0 <= i < k implies (
                        raw@[i] == spec_cast_elem(
                            src_dtype, dst_spec, nodata, orig[i],
                            rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                        )
                        && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                    ) by {
                        if i < (k - 1) as int {
                            assert(raw@[i] == pre[i]);
                        }
                    };
                }
            }
        }
        _ => {
            let mut k: usize = 0;
            while k < n
                invariant
                    0 <= k <= n,
                    n == orig.len(),
                    raw@.len() == n,
                    dst_spec.is_supported_from_spec(src_dtype),
                    !matches!(dst_spec.rounding, RoundingMode::Stochastic { .. }),
                    forall|i: int| 0 <= i < k ==> (
                        raw@[i] == spec_cast_elem(
                            src_dtype, dst_spec, nodata, orig[i],
                            rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                        )
                        && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                    ),
                    forall|i: int| k <= i < n ==> raw@[i] == orig[i],
                decreases n - k,
            {
                let v = raw[k];
                let cv = cast_elem(src_dtype, dst_spec, nodata, v, 0);
                let ghost pre = raw@;
                raw.set(k, cv);
                k += 1;
                proof {
                    reveal(rounding_rand_u64_spec);
                    assert forall|i: int| 0 <= i < k implies (
                        raw@[i] == spec_cast_elem(
                            src_dtype, dst_spec, nodata, orig[i],
                            rounding_rand_u64_spec(dst_spec.rounding, tile_id, i as nat),
                        )
                        && (#[trigger] raw@[i] & dst_spec.out_dtype.width_mask_spec()) == raw@[i]
                    ) by {
                        if i < (k - 1) as int {
                            assert(raw@[i] == pre[i]);
                        }
                    };
                }
            }
        }
    }
    proof { reveal(spec_cast_tile_elems); }
}

// =========================================================================
// Formal Verification Proofs for `spec_cast_elem`
// =========================================================================

proof fn lemma_mask_idempotent(x: u64, dt: Dtype)
    ensures
        ((x & dt.width_mask_spec()) & dt.width_mask_spec()) == (x & dt.width_mask_spec()),
        (0u64 & dt.width_mask_spec()) == 0u64,
{
    match dt {
        Dtype::I8 | Dtype::U8 => {
            assert(((x & 0xFFu64) & 0xFFu64) == (x & 0xFFu64) && (0u64 & 0xFFu64) == 0u64) by (bit_vector);
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            assert(((x & 0xFFFFu64) & 0xFFFFu64) == (x & 0xFFFFu64) && (0u64 & 0xFFFFu64) == 0u64) by (bit_vector);
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            assert(((x & 0xFFFF_FFFFu64) & 0xFFFF_FFFFu64) == (x & 0xFFFF_FFFFu64) && (0u64 & 0xFFFF_FFFFu64) == 0u64) by (bit_vector);
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            assert(((x & 0xFFFF_FFFF_FFFF_FFFFu64) & 0xFFFF_FFFF_FFFF_FFFFu64) == (x & 0xFFFF_FFFF_FFFF_FFFFu64)
                && (0u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector);
        }
    }
}

/// **THEOREM 1 (Width-Mask Safety & Identity Exactness)**:
/// 1. `spec_cast_elem` always fits inside `dst_spec.out_dtype.width_mask_spec()`.
/// 2. When `src_dtype == dst_spec.out_dtype && !dst_spec.nodata_to_nan`, `spec_cast_elem`
///    is an exact raw-bit passthrough `raw_bits & src_dtype.width_mask_spec()`.
pub proof fn lemma_cast_elem_width_and_identity(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
)
    ensures
        (spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64)
            & dst_spec.out_dtype.width_mask_spec())
            == spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64),
        (src_dtype == dst_spec.out_dtype
            && (!dst_spec.nodata_to_nan || !dst_spec.out_dtype.is_float_spec()))
            ==> spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64)
                == (raw_bits & src_dtype.width_mask_spec()),
{
    reveal(spec_cast_elem);
    let dst = dst_spec.out_dtype;
    let dst_wm: u64 = match dst {
        Dtype::I8 | Dtype::U8 => 0xFFu64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 0xFFFFu64,
        Dtype::I32 | Dtype::U32 | Dtype::F32 => 0xFFFF_FFFFu64,
        Dtype::I64 | Dtype::U64 | Dtype::F64 => 0xFFFF_FFFF_FFFF_FFFFu64,
    };
    assert(dst_wm == dst.width_mask_spec());
    lemma_mask_idempotent(raw_bits, src_dtype);
    lemma_mask_idempotent(0u64, dst);
    let out = spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64);
    let r = raw_bits & src_dtype.width_mask_spec();
    if dst_spec.nodata_to_nan && dst.is_float_spec() && nodata.is_nodata_raw_spec(src_dtype, r) {
        match dst {
            Dtype::F16 => assert((0x7E00u64 & 0xFFFFu64) == 0x7E00u64) by (bit_vector),
            Dtype::BF16 => assert((0x7FC0u64 & 0xFFFFu64) == 0x7FC0u64) by (bit_vector),
            Dtype::F32 => assert((0x7FC0_0000u64 & 0xFFFF_FFFFu64) == 0x7FC0_0000u64) by (bit_vector),
            Dtype::F64 => assert((0x7FF8_0000_0000_0000u64 & 0xFFFF_FFFF_FFFF_FFFFu64) == 0x7FF8_0000_0000_0000u64) by (bit_vector),
            _ => {}
        }
    } else if src_dtype == dst {
        lemma_mask_idempotent(raw_bits, dst);
    } else if src_dtype.is_float_spec() && dst.is_float_spec() {
        if matches!(dst, Dtype::F64) {
            assert((out & 0xFFFF_FFFF_FFFF_FFFFu64) == out) by (bit_vector);
        } else {
            let f64_b = widen_float_to_f64_bits_spec(src_dtype, r);
            let rtag = rounding_tag_spec(dst_spec.rounding);
            let sat = dst_spec.saturate_overflow;
            match dst {
                Dtype::F16 => {
                    assert((out & 0xFFFFu64) == out) by (bit_vector)
                        requires out == f64_bits_to_narrow_bv_spec(f64_b, 16u32, 0x1Fu64, 10u32, 15u64, 0xFFFFu64, rtag, rand_u64, sat);
                }
                Dtype::BF16 => {
                    assert((out & 0xFFFFu64) == out) by (bit_vector)
                        requires out == f64_bits_to_narrow_bv_spec(f64_b, 16u32, 0xFFu64, 7u32, 127u64, 0xFFFFu64, rtag, rand_u64, sat);
                }
                _ => {
                    assert((out & 0xFFFF_FFFFu64) == out) by (bit_vector)
                        requires out == f64_bits_to_narrow_bv_spec(f64_b, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag, rand_u64, sat);
                }
            }
        }
    } else if !src_dtype.is_float_spec() && dst.is_float_spec() {
        let (sign_bit, mag): (u64, u64) = if src_dtype.is_unsigned_int_spec() {
            (0u64, r)
        } else {
            let sval: i64 = int_raw_to_signed_spec(src_dtype, r);
            (if sval < 0i64 { 1u64 } else { 0u64 }, if sval < 0i64 { sub(0u64, sval as u64) } else { sval as u64 })
        };
        if mag != 0u64 {
            let lz: u32 = clz64_spec(mag);
            let b: u32 = sub(63u32, lz);
            let (w, emax_raw, mbits, bias): (u32, u64, u32, u32) = match dst {
                Dtype::F16 => (16u32, 0x1Fu64, 10u32, 15u32),
                Dtype::BF16 => (16u32, 0xFFu64, 7u32, 127u32),
                Dtype::F32 => (32u32, 0xFFu64, 23u32, 127u32),
                _ => (64u32, 0x7FFu64, 52u32, 1023u32),
            };
            let sign_out: u64 = (sign_bit & 1u64) << sub(w, 1u32);
            let inf_mag: u64 = emax_raw << mbits;
            let max_fin_mag: u64 = sub(inf_mag, 1u64);
            let clamp_fin: bool = dst_spec.saturate_overflow || matches!(dst_spec.rounding, RoundingMode::Truncate);
            let ovf_out: u64 = sign_out | (if clamp_fin { max_fin_mag } else { inf_mag });
            if b > bias {
                lemma_mask_idempotent(ovf_out, dst);
            } else {
                let exp_out: u64 = add(bias, b) as u64;
                let mbits_mask: u64 = sub(1u64 << mbits, 1u64);
                let raw_unmasked: u64 = if b <= mbits {
                    let lsh: u32 = sub(mbits, b);
                    let mant: u64 = (mag << lsh) & mbits_mask;
                    sign_out | (exp_out << mbits) | mant
                } else {
                    let rsh: u32 = sub(b, mbits);
                    let shifted: u64 = mag >> rsh;
                    let rem: u64 = mag & sub(1u64 << rsh, 1u64);
                    let round_up: u64 = round_carry_le63_spec(shifted, rem, rsh, dst_spec.rounding, rand_u64);
                    let m_full: u64 = add(shifted, round_up);
                    if m_full >= (1u64 << add(mbits, 1u32)) {
                        let e_next: u64 = add(exp_out, 1u64);
                        if e_next >= emax_raw {
                            ovf_out
                        } else {
                            sign_out | (e_next << mbits)
                        }
                    } else {
                        let mant: u64 = m_full & mbits_mask;
                        sign_out | (exp_out << mbits) | mant
                    }
                };
                lemma_mask_idempotent(raw_unmasked, dst);
            }
        }
    } else if !src_dtype.is_float_spec() && !dst.is_float_spec() {
        if src_dtype.is_unsigned_int_spec() {
            if dst.is_unsigned_int_spec() {
                assert(((dst_wm == 0xFFu64) || (dst_wm == 0xFFFFu64)
                    || (dst_wm == 0xFFFF_FFFFu64) || (dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    ==> ((if r > dst_wm { dst_wm } else { r }) & dst_wm) == (if r > dst_wm { dst_wm } else { r }))
                    by (bit_vector);
            } else {
                let dst_w: u32 = dst.bit_width_spec();
                assert(((dst_w == 8u32 && dst_wm == 0xFFu64)
                    || (dst_w == 16u32 && dst_wm == 0xFFFFu64)
                    || (dst_w == 32u32 && dst_wm == 0xFFFF_FFFFu64)
                    || (dst_w == 64u32 && dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    ==> ({
                        let mp = sub(1u64 << sub(dst_w, 1u32), 1u64);
                        ((if r > mp { mp } else { r }) & dst_wm) == (if r > mp { mp } else { r })
                    }))
                    by (bit_vector);
            }
        } else if dst.is_unsigned_int_spec() {
            let sval: i64 = int_raw_to_signed_spec(src_dtype, r);
            if sval > 0i64 {
                let u: u64 = sval as u64;
                assert(((dst_wm == 0xFFu64) || (dst_wm == 0xFFFFu64)
                    || (dst_wm == 0xFFFF_FFFFu64) || (dst_wm == 0xFFFF_FFFF_FFFF_FFFFu64))
                    ==> ((if u > dst_wm { dst_wm } else { u }) & dst_wm) == (if u > dst_wm { dst_wm } else { u }))
                    by (bit_vector);
            }
        } else if dst.bit_width_spec() == 64u32 {
            assert((out & 0xFFFF_FFFF_FFFF_FFFFu64) == out) by (bit_vector);
        } else {
            let sval: i64 = int_raw_to_signed_spec(src_dtype, r);
            let dst_w = dst.bit_width_spec();
            let lim: i64 = (1u64 << sub(dst_w, 1u32)) as i64;
            let lo: i64 = sub(0i64, lim);
            let hi: i64 = sub(lim, 1i64);
            let clamped: i64 = if sval < lo { lo } else if sval > hi { hi } else { sval };
            lemma_mask_idempotent(int_signed_to_raw_spec(dst, clamped), dst);
        }
    }
}

/// **THEOREM 2 (Special-Value & Finite-Overflow Saturation Invariants)**:
/// For any float `src_dtype` and float `dst_spec.out_dtype`:
/// 1. `NaN` always maps to `NaN` (`float_is_nan_spec(dst, out)`).
/// 2. When `!dst_spec.nodata_to_nan || !nodata.is_nodata_raw_spec(src_dtype, raw_bits & src_wm)`:
///    - `±Inf` maps to `±Inf` with exact sign preservation;
///    - When `dst_spec.saturate_overflow || matches!(dst_spec.rounding, RoundingMode::Truncate)`,
///      every finite input maps strictly to a finite output (`float_is_finite_spec(dst, out)` —
///      never `±Inf` and never `NaN`)!
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(30))]
pub proof fn lemma_cast_float_special_and_saturate(
    src_dtype: Dtype,
    dst_spec: DecodeOutputSpec,
    nodata: NodataValue,
    raw_bits: u64,
    rand_u64: u64,
)
    requires
        src_dtype.is_float_spec(),
        dst_spec.out_dtype.is_float_spec(),
    ensures
        ({
            let dst = dst_spec.out_dtype;
            let r = raw_bits & src_dtype.width_mask_spec();
            let out = spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64);
            (float_is_nan_spec(src_dtype, r) ==> float_is_nan_spec(dst, out))
            && ((!dst_spec.nodata_to_nan || !nodata.is_nodata_raw_spec(src_dtype, r)) ==> (
                (float_is_inf_spec(src_dtype, r) ==> (
                    float_is_inf_spec(dst, out)
                    && float_sign_bit_spec(dst, out) == float_sign_bit_spec(src_dtype, r)
                ))
                && ((float_is_finite_spec(src_dtype, r)
                    && (dst_spec.saturate_overflow || matches!(dst_spec.rounding, RoundingMode::Truncate)))
                    ==> float_is_finite_spec(dst, out))
            ))
        }),
{
    reveal(spec_cast_elem);
    let dst = dst_spec.out_dtype;
    lemma_mask_idempotent(raw_bits, src_dtype);
    lemma_cast_elem_width_and_identity(src_dtype, dst_spec, nodata, raw_bits, rand_u64);
    let r = raw_bits & src_dtype.width_mask_spec();
    let out = spec_cast_elem(src_dtype, dst_spec, nodata, raw_bits, rand_u64);
    assert((r & src_dtype.width_mask_spec()) == r);
    assert((out & dst.width_mask_spec()) == out);
    if dst_spec.nodata_to_nan && nodata.is_nodata_raw_spec(src_dtype, r) {
        match dst {
            Dtype::F16 => assert((0x7E00u64 & 0x7C00u64) == 0x7C00u64 && (0x7E00u64 & 0x03FFu64) != 0u64) by (bit_vector),
            Dtype::BF16 => assert((0x7FC0u64 & 0x7F80u64) == 0x7F80u64 && (0x7FC0u64 & 0x007Fu64) != 0u64) by (bit_vector),
            Dtype::F32 => assert((0x7FC0_0000u64 & 0x7F80_0000u64) == 0x7F80_0000u64 && (0x7FC0_0000u64 & 0x007F_FFFFu64) != 0u64) by (bit_vector),
            Dtype::F64 => assert((0x7FF8_0000_0000_0000u64 & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (0x7FF8_0000_0000_0000u64 & 0x000F_FFFF_FFFF_FFFFu64) != 0u64) by (bit_vector),
            _ => {}
        }
        return;
    }
    if src_dtype == dst {
        let sm: u64 = match src_dtype {
            Dtype::I8 | Dtype::U8 => 0xFFu64,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 0xFFFFu64,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 0xFFFF_FFFFu64,
            Dtype::I64 | Dtype::U64 | Dtype::F64 => 0xFFFF_FFFF_FFFF_FFFFu64,
        };
        assert(sm == src_dtype.width_mask_spec());
        assert(((raw_bits & sm) & sm) == (raw_bits & sm)) by (bit_vector);
        return;
    }
    // Step 1: `widen_float_to_f64_bits_spec` preserves NaN, ±Inf (with sign), and finiteness!
    let f64_b = widen_float_to_f64_bits_spec(src_dtype, r);
    match src_dtype {
        Dtype::F16 => {
            assert(
                (((r & 0x7C00u64) == 0x7C00u64 && (r & 0x03FFu64) != 0u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                && (((r & 0x7FFFu64) == 0x7C00u64)
                    ==> (f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                        && ((f64_b >> 63u32) & 1u64) == ((r >> 15u32) & 1u64))
                && (((r & 0x7C00u64) != 0x7C00u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
            ) by (bit_vector)
                requires r == (raw_bits & 0xFFFFu64), f64_b == widen_f16_to_f64_bits_spec(r);
        }
        Dtype::BF16 => {
            let r32 = (r & 0xFFFFu64) << 16u32;
            assert(
                (((r & 0x7F80u64) == 0x7F80u64 && (r & 0x007Fu64) != 0u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                && (((r & 0x7FFFu64) == 0x7F80u64)
                    ==> (f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                        && ((f64_b >> 63u32) & 1u64) == ((r >> 15u32) & 1u64))
                && (((r & 0x7F80u64) != 0x7F80u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
            ) by (bit_vector)
                requires r == (raw_bits & 0xFFFFu64), r32 == ((r & 0xFFFFu64) << 16u32), f64_b == widen_f32_to_f64_bits_spec(r32);
        }
        Dtype::F32 => {
            assert(
                (((r & 0x7F80_0000u64) == 0x7F80_0000u64 && (r & 0x007F_FFFFu64) != 0u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                && (((r & 0x7FFF_FFFFu64) == 0x7F80_0000u64)
                    ==> (f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                        && ((f64_b >> 63u32) & 1u64) == ((r >> 31u32) & 1u64))
                && (((r & 0x7F80_0000u64) != 0x7F80_0000u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
            ) by (bit_vector)
                requires r == (raw_bits & 0xFFFF_FFFFu64), f64_b == widen_f32_to_f64_bits_spec(r);
        }
        Dtype::F64 => {
            assert(f64_b == f64_bits_to_f64_canon_bv_spec(r));
            assert(
                (((r & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (r & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                && (((r & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64)
                    ==> (f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                        && ((f64_b >> 63u32) & 1u64) == ((r >> 63u32) & 1u64))
                && (((r & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
                    ==> (f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
            ) by (bit_vector)
                requires f64_b == f64_bits_to_f64_canon_bv_spec(r);
        }
        _ => {}
    }

    // Step 2: `f64_bits_to_float_cast_spec(f64_b, dst, ...)` preserves NaN, ±Inf, and saturated finiteness!
    let rtag: u8 = rounding_tag_spec(dst_spec.rounding);
    let sat: bool = dst_spec.saturate_overflow;
    let clamp_fin: bool = sat || (rtag == 1u8);
    assert(clamp_fin == (dst_spec.saturate_overflow || matches!(dst_spec.rounding, RoundingMode::Truncate)));
    match dst {
        Dtype::F64 => {
            assert(
                ((f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
                    ==> (out & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (out & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                && ((f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                    ==> (out & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                        && ((out >> 63u32) & 1u64) == ((f64_b >> 63u32) & 1u64))
                && ((f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64
                    ==> (out & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
            ) by (bit_vector)
                requires out == f64_bits_to_f64_canon_bv_spec(f64_b);
        }
        Dtype::F16 => {
            assert(
                ((f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
                    ==> (out & 0x7C00u64) == 0x7C00u64 && (out & 0x03FFu64) != 0u64)
                && ((f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                    ==> (out & 0x7FFFu64) == 0x7C00u64 && ((out >> 15u32) & 1u64) == ((f64_b >> 63u32) & 1u64))
                && (((f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64 && clamp_fin)
                    ==> (out & 0x7C00u64) != 0x7C00u64)
            ) by (bit_vector)
                requires
                    clamp_fin == (sat || (rtag == 1u8)),
                    out == f64_bits_to_narrow_bv_spec(f64_b, 16u32, 0x1Fu64, 10u32, 15u64, 0xFFFFu64, rtag, rand_u64, sat);
        }
        Dtype::BF16 => {
            assert(
                ((f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
                    ==> (out & 0x7F80u64) == 0x7F80u64 && (out & 0x007Fu64) != 0u64)
                && ((f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                    ==> (out & 0x7FFFu64) == 0x7F80u64 && ((out >> 15u32) & 1u64) == ((f64_b >> 63u32) & 1u64))
                && (((f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64 && clamp_fin)
                    ==> (out & 0x7F80u64) != 0x7F80u64)
            ) by (bit_vector)
                requires
                    clamp_fin == (sat || (rtag == 1u8)),
                    out == f64_bits_to_narrow_bv_spec(f64_b, 16u32, 0xFFu64, 7u32, 127u64, 0xFFFFu64, rtag, rand_u64, sat);
        }
        Dtype::F32 => {
            assert(
                ((f64_b & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64 && (f64_b & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
                    ==> (out & 0x7F80_0000u64) == 0x7F80_0000u64 && (out & 0x007F_FFFFu64) != 0u64)
                && ((f64_b & 0x7FFF_FFFF_FFFF_FFFFu64) == 0x7FF0_0000_0000_0000u64
                    ==> (out & 0x7FFF_FFFFu64) == 0x7F80_0000u64 && ((out >> 31u32) & 1u64) == ((f64_b >> 63u32) & 1u64))
                && (((f64_b & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64 && clamp_fin)
                    ==> (out & 0x7F80_0000u64) != 0x7F80_0000u64)
            ) by (bit_vector)
                requires
                    clamp_fin == (sat || (rtag == 1u8)),
                    out == f64_bits_to_narrow_bv_spec(f64_b, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag, rand_u64, sat);
        }
        _ => {}
    }
}

/// **THEOREM 3 (Exactness on Representable Values — Widening + Narrowing Round-Trip)**:
/// Widening `F16 -> F32/F64`, `BF16 -> F32/F64`, or `F32 -> F64` and narrowing back to the
/// original dtype under ANY `RoundingMode` (`NearestEven`, `Truncate`, OR `Stochastic` with
/// ANY `rand_u64: u64`!) and ANY `saturate_overflow: bool` recovers every non-`NaN` bit pattern
/// (`±0.0`, `±Inf`, all subnormals, and all normals) **100% bit-for-bit**, and maps any `NaN`
/// to canonical quiet `NaN` (`canonical_qnan_bits_spec(orig)`).
#[cfg_attr(verus_only, verifier::spinoff_prover)]
#[cfg_attr(verus_only, verifier::rlimit(40))]
pub proof fn lemma_widen_narrow_float_exact_roundtrip(
    orig_dtype: Dtype,
    wide_dtype: Dtype,
    widen_spec: DecodeOutputSpec,
    narrow_spec: DecodeOutputSpec,
    raw_bits: u64,
    rand_widen: u64,
    rand_narrow: u64,
)
    requires
        (orig_dtype == Dtype::F16 && (wide_dtype == Dtype::F32 || wide_dtype == Dtype::F64))
            || (orig_dtype == Dtype::BF16 && (wide_dtype == Dtype::F32 || wide_dtype == Dtype::F64))
            || (orig_dtype == Dtype::F32 && wide_dtype == Dtype::F64),
        widen_spec.out_dtype == wide_dtype,
        !widen_spec.nodata_to_nan,
        narrow_spec.out_dtype == orig_dtype,
        !narrow_spec.nodata_to_nan,
    ensures
        ({
            let r = raw_bits & orig_dtype.width_mask_spec();
            let wide_val = spec_cast_elem(orig_dtype, widen_spec, NodataValue::None, r, rand_widen);
            let back_val = spec_cast_elem(wide_dtype, narrow_spec, NodataValue::None, wide_val, rand_narrow);
            if float_is_nan_spec(orig_dtype, r) {
                back_val == canonical_qnan_bits_spec(orig_dtype)
            } else {
                back_val == r
            }
        }),
{
    reveal(spec_cast_elem);
    let r = raw_bits & orig_dtype.width_mask_spec();
    lemma_cast_elem_width_and_identity(orig_dtype, widen_spec, NodataValue::None, r, rand_widen);
    assert((r & orig_dtype.width_mask_spec()) == r) by {
        let om: u64 = match orig_dtype {
            Dtype::F16 | Dtype::BF16 => 0xFFFFu64,
            _ => 0xFFFF_FFFFu64,
        };
        assert(om == orig_dtype.width_mask_spec());
        assert(((raw_bits & om) & om) == (raw_bits & om)) by (bit_vector);
    };
    let rtag_w: u8 = rounding_tag_spec(widen_spec.rounding);
    let sat_w: bool = widen_spec.saturate_overflow;
    let rtag_n: u8 = rounding_tag_spec(narrow_spec.rounding);
    let sat_n: bool = narrow_spec.saturate_overflow;

    let f64_1 = widen_float_to_f64_bits_spec(orig_dtype, r);
    let wide_val = f64_bits_to_float_cast_spec(
        f64_1,
        wide_dtype,
        widen_spec.rounding,
        rand_widen,
        sat_w,
    );
    let f64_2 = widen_float_to_f64_bits_spec(wide_dtype, wide_val);
    let back_val = f64_bits_to_float_cast_spec(
        f64_2,
        orig_dtype,
        narrow_spec.rounding,
        rand_narrow,
        sat_n,
    );

    if wide_dtype == Dtype::F32 {
        // First prove `f64_2 == f64_1` (widening F16/BF16 -> F32 -> F64 is identical to F16/BF16 -> F64).
        if orig_dtype == Dtype::F16 {
            assert(f64_2 == f64_1) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_1 == widen_f16_to_f64_bits_spec(r),
                    wide_val == f64_bits_to_narrow_bv_spec(f64_1, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag_w, rand_widen, sat_w),
                    f64_2 == widen_f32_to_f64_bits_spec(wide_val);
        } else {
            assert(f64_2 == f64_1) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_1 == widen_f32_to_f64_bits_spec((r & 0xFFFFu64) << 16u32),
                    wide_val == f64_bits_to_narrow_bv_spec(f64_1, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag_w, rand_widen, sat_w),
                    f64_2 == widen_f32_to_f64_bits_spec(wide_val);
        }
    } else {
        if orig_dtype == Dtype::F16 {
            assert(f64_2 == f64_1) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_1 == widen_f16_to_f64_bits_spec(r),
                    wide_val == f64_bits_to_f64_canon_bv_spec(f64_1),
                    f64_2 == f64_bits_to_f64_canon_bv_spec(wide_val);
        } else if orig_dtype == Dtype::BF16 {
            assert(f64_2 == f64_1) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_1 == widen_f32_to_f64_bits_spec((r & 0xFFFFu64) << 16u32),
                    wide_val == f64_bits_to_f64_canon_bv_spec(f64_1),
                    f64_2 == f64_bits_to_f64_canon_bv_spec(wide_val);
        } else {
            assert(f64_2 == f64_1) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFF_FFFFu64),
                    f64_1 == widen_f32_to_f64_bits_spec(r),
                    wide_val == f64_bits_to_f64_canon_bv_spec(f64_1),
                    f64_2 == f64_bits_to_f64_canon_bv_spec(wide_val);
        }
    }

    match orig_dtype {
        Dtype::F16 => {
            assert(
                if (r & 0x7C00u64) == 0x7C00u64 && (r & 0x03FFu64) != 0u64 {
                    back_val == 0x7E00u64
                } else {
                    back_val == r
                }
            ) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_2 == widen_f16_to_f64_bits_spec(r),
                    back_val == f64_bits_to_narrow_bv_spec(f64_2, 16u32, 0x1Fu64, 10u32, 15u64, 0xFFFFu64, rtag_n, rand_narrow, sat_n);
        }
        Dtype::BF16 => {
            assert(
                if (r & 0x7F80u64) == 0x7F80u64 && (r & 0x007Fu64) != 0u64 {
                    back_val == 0x7FC0u64
                } else {
                    back_val == r
                }
            ) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFFu64),
                    f64_2 == widen_f32_to_f64_bits_spec((r & 0xFFFFu64) << 16u32),
                    back_val == f64_bits_to_narrow_bv_spec(f64_2, 16u32, 0xFFu64, 7u32, 127u64, 0xFFFFu64, rtag_n, rand_narrow, sat_n);
        }
        Dtype::F32 => {
            assert(
                if (r & 0x7F80_0000u64) == 0x7F80_0000u64 && (r & 0x007F_FFFFu64) != 0u64 {
                    back_val == 0x7FC0_0000u64
                } else {
                    back_val == r
                }
            ) by (bit_vector)
                requires
                    r == (raw_bits & 0xFFFF_FFFFu64),
                    f64_2 == widen_f32_to_f64_bits_spec(r),
                    back_val == f64_bits_to_narrow_bv_spec(f64_2, 32u32, 0xFFu64, 23u32, 127u64, 0xFFFF_FFFFu64, rtag_n, rand_narrow, sat_n);
        }
        _ => {}
    }
}

} // verus!
