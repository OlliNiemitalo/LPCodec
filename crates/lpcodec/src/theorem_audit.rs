//! Independent end-to-end Verus theorem sentinels (`theorem_audit.rs`).
//!
//! When held fixed alongside CI (`scripts/verify_verus_report.py`) and code review, this module
//! independently checks ten contract properties against ONLY the public entry points:
//! 1. `audit_e2e_lossless`: `encode_array(...).unwrap()` and `decode_array(...).unwrap()` both
//!    succeed across the independently specified input domain, satisfy the worst-case size bounds,
//!    and recover `data` bit-for-bit.
//! 2. `audit_e2e_relative`: `encode_array(...).unwrap()` and `decode_array(...).unwrap()` both
//!    succeed for all float dtypes and all `keepbits: u32`, preserving `nodata`/`NaN`/`±Inf`/`±0.0`
//!    bit-exact and satisfying the direct scaled-real relative inequality
//!    `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` without referencing `quant::float_rel_elem_ok`.
//! 3. `audit_e2e_int_absolute`: `encode_array(...).unwrap()` and `decode_array(...).unwrap()` both
//!    succeed for all integer dtypes and all finite `max_error >= 0.0` (including `-0.0`),
//!    preserving `nodata` and `0 -> 0` exact and satisfying `|v_hat - v| <= max_error`.
//! 4. `audit_e2e_float_absolute`: `encode_array(...).unwrap()` and `decode_array(...).unwrap()` both
//!    succeed for all float dtypes and all finite `max_error >= 0.0` (including `-0.0`),
//!    preserving `nodata`/`NaN`/`±Inf` bit-exact and satisfying `|x_hat - x| <= max_error`.
//! 5. `audit_corrupt_input_decoder_no_panic`: calls all six public decoder entry points
//!    (`decode_array`, `parse_chunk_directory`, `parse_chunk_directory_prefix`,
//!    `decode_one_subchunk`, `plan_partial_decode`, `gather_partial_decode`)
//!    with **zero `requires` preconditions** (`requires: true`), verifying total panic-freedom,
//!    overflow/bounds safety, loop termination, layout caps, and `spec_decode_array` equivalence
//!    for arbitrary / corrupt input bytes and parameters.
//! 6. `audit_e2e_partial_decode`: `parse_chunk_directory_prefix(...).unwrap()`,
//!    `plan_partial_decode(...).unwrap()`, byte-range slicing, and `gather_partial_decode(...).unwrap()`
//!    recover elements bit-for-bit identical to indexing `decode_array(...).unwrap()`.
//! 7. `audit_e2e_lossless_unsigned_zero`: `Tolerance::LosslessUnsignedZero` recovers `nodata` and
//!    all non-zero bit patterns (`NaN` payloads, `±Inf`, finite values) bit-exact while canonicalizing
//!    non-`nodata` `±0.0` to `+0.0` (`0u64`) and preserving exact mathematical values.
//! 8. `audit_e2e_relative_unsigned_zero`: `Tolerance::RelativeUnsignedZero { keepbits }` preserves
//!    `nodata`/`NaN`/`±Inf` bit-exact, canonicalizes non-`nodata` `±0.0` to `+0.0`, and satisfies
//!    `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` on all non-zero finite elements.
//! 9. `audit_e2e_relative_max_error_and_db`: composes `Tolerance::relative_max_error(max_rel_error)`
//!    and `Tolerance::relative_db(max_db_error)` end-to-end with `encode_array` + `decode_array`,
//!    proving `|x_hat - x| <= max_rel_error * |x|` in exact real arithmetic and tight 1-ULP ceiling
//!    selection on `max_db_error`.
//! 10. `audit_e2e_cf_physical_and_noise_sigma`: composes `Tolerance::from_cf_physical_error` and
//!     `Tolerance::from_noise_sigma` end-to-end with `encode_array` + `decode_array` across all 12
//!     integer and float dtypes, proving `|x_hat - x| * |scale_factor| <= phys_max_error` and
//!     `2 * |x_hat - x| <= sigma * step_over_sigma` in exact real arithmetic without rounding slack.
//!
//! All domain predicates, element unpackers, integer/IEEE-754 mathematical value interpretations,
//! and error inequalities in the sentinel `requires`/`ensures` clauses below are defined locally
//! in this file (`audit_*`) rather than importing `nd::valid_encode_input` or `quant::*_elem_ok`.

use crate::decoder::{
    BoxPartialDecodePlan, BoxTileOverlap, ChunkDirectory, DecodedArray, PartialDecodePlan,
    SubchunkTileMeta, decode_array, decode_array_as, decode_array_as_with_threads,
    decode_one_subchunk, gather_box_partial_decode, gather_box_partial_decode_as,
    gather_box_partial_decode_as_with_threads, gather_box_partial_decode_with_threads,
    gather_partial_decode, gather_partial_decode_as, gather_partial_decode_as_with_threads,
    gather_partial_decode_with_threads, parse_chunk_directory, parse_chunk_directory_prefix,
    plan_box_partial_decode, plan_partial_decode,
};
use crate::dither::DitherMode;
use crate::dtype::{DecodeOutputSpec, Dtype, NodataValue, RoundingMode, cast_raw_element};
use crate::error::LpcodecError;
use crate::nd::{
    Effort, EncodeConfig, EncodeStats, encode_array, encode_array_heteroscedastic,
    encode_array_noise_sigma_map, encode_array_noise_sigma_map_with_policy,
    reencode_preserving_dither,
};
use crate::order::{DimPlan, OrderStrategy};
use crate::quant::{InvalidMapEntryPolicy, Tolerance};
use vstd::prelude::*;

verus! {

// =========================================================================
// Independent local specification definitions (`audit_*`)
// =========================================================================

pub open spec fn audit_byte_width(dtype: Dtype) -> nat {
    match dtype {
        Dtype::I8 | Dtype::U8 => 1,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
        Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
        Dtype::I64 | Dtype::U64 | Dtype::F64 => 8,
    }
}

pub open spec fn audit_width_mask(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::I8 | Dtype::U8 => 0xFFu64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 0xFFFFu64,
        Dtype::I32 | Dtype::U32 | Dtype::F32 => 0xFFFF_FFFFu64,
        Dtype::I64 | Dtype::U64 | Dtype::F64 => 0xFFFF_FFFF_FFFF_FFFFu64,
    }
}

pub open spec fn audit_is_float(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64)
}

pub open spec fn audit_shape_prod(shape: Seq<usize>) -> nat
    decreases shape.len(),
{
    if shape.len() == 0 {
        1nat
    } else {
        audit_shape_prod(shape.drop_last()) * (shape.last() as nat)
    }
}

pub open spec fn audit_coord_to_flat(coord: Seq<usize>, shape: Seq<usize>) -> nat
    decreases shape.len(),
{
    if shape.len() == 0 {
        0nat
    } else {
        audit_coord_to_flat(coord.drop_last(), shape.drop_last()) * (shape.last() as nat)
            + (coord.last() as nat)
    }
}

pub open spec fn audit_usize_sum(xs: Seq<usize>) -> nat
    decreases xs.len(),
{
    if xs.len() == 0 {
        0nat
    } else {
        (xs[0] as nat) + audit_usize_sum(xs.subrange(1, xs.len() as int))
    }
}

pub open spec fn audit_dim_plan_valid(plan: DimPlan, ndim: nat) -> bool {
    let p = plan.perm_spec();
    let g = plan.groups_spec();
    p.len() == ndim
        && (forall|i: int| 0 <= i < p.len() ==> p[i] < ndim)
        && (forall|i: int, j: int| 0 <= i < p.len() && 0 <= j < p.len() && i != j ==> p[i] != p[j])
        && (ndim == 0 ==> g.len() == 0)
        && (forall|i: int| 0 <= i < g.len() ==> g[i] >= 1)
        && audit_usize_sum(g) == ndim
}

/// Independent characterization of the promised `encode_array` shape, byte-length, subchunk-shape,
/// and axis-plan domain (never referencing `nd::valid_encode_input` or `nd::valid_lossless_encode_input`).
pub open spec fn audit_encode_shape_domain(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
) -> bool {
    let ndim = shape.len();
    let num_elems = audit_shape_prod(shape);
    let bw = audit_byte_width(dtype);
    ndim <= 15
        && (forall|d: int| #![trigger shape[d]] 0 <= d < ndim ==> shape[d] <= u32::MAX as usize)
        && data.len() == num_elems * bw
        && data.len() <= (usize::MAX / 16) as nat
        && data.len() < u32::MAX as nat
        && 153 + 5 * num_elems + data.len() <= (usize::MAX / 8) as nat
        && match config.subchunk_shape {
            None => true,
            Some(sc) => sc@.len() == ndim
                && forall|d: int| #![trigger sc@[d]] 0 <= d < ndim ==> (
                    sc@[d] <= u32::MAX as usize
                    && (num_elems > 0 ==> sc@[d] >= 1)
                ),
        }
        && match config.order_strategy {
            OrderStrategy::Fixed(p) => audit_dim_plan_valid(p, ndim),
            OrderStrategy::GreedyCorr | OrderStrategy::GreedyForward | OrderStrategy::Exhaustive => true,
        }
}

pub open spec fn audit_f64_nonneg_finite(x: f64) -> bool {
    let abs_b = vstd::float::FloatBitsProperties::to_bits_abs_spec(&x);
    let neg = vstd::float::FloatBitsProperties::is_sign_negative_spec(&x);
    abs_b < 0x7ff0_0000_0000_0000u64 && (!neg || abs_b == 0u64)
}

pub open spec fn audit_le_elem_u64(bytes: Seq<u8>, dtype: Dtype, idx: int) -> u64 {
    let off = idx * (audit_byte_width(dtype) as int);
    match dtype {
        Dtype::I8 | Dtype::U8 => bytes[off] as u64,
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            (bytes[off] as u64) | ((bytes[off + 1] as u64) << 8u64)
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8u64)
                | ((bytes[off + 2] as u64) << 16u64)
                | ((bytes[off + 3] as u64) << 24u64)
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            (bytes[off] as u64)
                | ((bytes[off + 1] as u64) << 8u64)
                | ((bytes[off + 2] as u64) << 16u64)
                | ((bytes[off + 3] as u64) << 24u64)
                | ((bytes[off + 4] as u64) << 32u64)
                | ((bytes[off + 5] as u64) << 40u64)
                | ((bytes[off + 6] as u64) << 48u64)
                | ((bytes[off + 7] as u64) << 56u64)
        }
    }
}

pub open spec fn audit_is_nodata(dtype: Dtype, nodata: NodataValue, raw: u64) -> bool {
    match nodata {
        NodataValue::None => false,
        NodataValue::Bits(b) => (b & audit_width_mask(dtype)) == b && raw == b,
        NodataValue::FloatNaN => match dtype {
            Dtype::F16 => (raw & 0x7C00u64) == 0x7C00u64 && (raw & 0x03FFu64) != 0u64,
            Dtype::BF16 => (raw & 0x7F80u64) == 0x7F80u64 && (raw & 0x007Fu64) != 0u64,
            Dtype::F32 => (raw & 0x7F80_0000u64) == 0x7F80_0000u64 && (raw & 0x007F_FFFFu64) != 0u64,
            Dtype::F64 => {
                (raw & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                    && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64
            }
            _ => false,
        },
    }
}

pub open spec fn audit_int_val(dtype: Dtype, raw: u64) -> int {
    match dtype {
        Dtype::U8 => (raw & 0xFFu64) as int,
        Dtype::U16 => (raw & 0xFFFFu64) as int,
        Dtype::U32 => (raw & 0xFFFF_FFFFu64) as int,
        Dtype::U64 => raw as int,
        Dtype::I8 => {
            if (raw & 0x80u64) == 0u64 {
                (raw & 0x7Fu64) as int
            } else {
                ((raw & 0x7Fu64) as int) - 128
            }
        }
        Dtype::I16 => {
            if (raw & 0x8000u64) == 0u64 {
                (raw & 0x7FFFu64) as int
            } else {
                ((raw & 0x7FFFu64) as int) - 32768
            }
        }
        Dtype::I32 => {
            if (raw & 0x8000_0000u64) == 0u64 {
                (raw & 0x7FFF_FFFFu64) as int
            } else {
                ((raw & 0x7FFF_FFFFu64) as int) - 2147483648
            }
        }
        Dtype::I64 => {
            if (raw & 0x8000_0000_0000_0000u64) == 0u64 {
                (raw & 0x7FFF_FFFF_FFFF_FFFFu64) as int
            } else {
                ((raw & 0x7FFF_FFFF_FFFF_FFFFu64) as int) - 0x8000_0000_0000_0000int
            }
        }
        _ => 0,
    }
}

pub open spec fn audit_float_neg(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 | Dtype::BF16 => (raw & 0x8000u64) != 0u64,
        Dtype::F32 => (raw & 0x8000_0000u64) != 0u64,
        Dtype::F64 => (raw & 0x8000_0000_0000_0000u64) != 0u64,
        _ => false,
    }
}

pub open spec fn audit_float_is_finite(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 => ((raw >> 10u32) & 0x1Fu64) < 0x1Fu64,
        Dtype::BF16 => ((raw >> 7u32) & 0xFFu64) < 0xFFu64,
        Dtype::F32 => ((raw >> 23u32) & 0xFFu64) < 0xFFu64,
        Dtype::F64 => ((raw >> 52u32) & 0x7FFu64) < 0x7FFu64,
        _ => false,
    }
}

pub open spec fn audit_float_is_nan(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 => ((raw >> 10u32) & 0x1Fu64) == 0x1Fu64 && (raw & 0x03FFu64) != 0u64,
        Dtype::BF16 => ((raw >> 7u32) & 0xFFu64) == 0xFFu64 && (raw & 0x007Fu64) != 0u64,
        Dtype::F32 => ((raw >> 23u32) & 0xFFu64) == 0xFFu64 && (raw & 0x007F_FFFFu64) != 0u64,
        Dtype::F64 => ((raw >> 52u32) & 0x7FFu64) == 0x7FFu64 && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64,
        _ => false,
    }
}

proof fn lemma_audit_float_cast_specs_eq(dtype: Dtype, raw: u64)
    requires
        (raw & audit_width_mask(dtype)) == raw,
    ensures
        audit_float_is_finite(dtype, raw) == crate::cast::float_is_finite_spec(dtype, raw),
        audit_float_is_nan(dtype, raw) == crate::cast::float_is_nan_spec(dtype, raw),
{
    match dtype {
        Dtype::F16 => {
            assert(
                (((raw >> 10u32) & 0x1Fu64) < 0x1Fu64) == (((raw & 0xFFFFu64) & 0x7C00u64) != 0x7C00u64)
                && ((((raw >> 10u32) & 0x1Fu64) == 0x1Fu64 && (raw & 0x03FFu64) != 0u64)
                    == (((raw & 0xFFFFu64) & 0x7C00u64) == 0x7C00u64 && ((raw & 0xFFFFu64) & 0x03FFu64) != 0u64))
            ) by (bit_vector);
        }
        Dtype::BF16 => {
            assert(
                (((raw >> 7u32) & 0xFFu64) < 0xFFu64) == (((raw & 0xFFFFu64) & 0x7F80u64) != 0x7F80u64)
                && ((((raw >> 7u32) & 0xFFu64) == 0xFFu64 && (raw & 0x007Fu64) != 0u64)
                    == (((raw & 0xFFFFu64) & 0x7F80u64) == 0x7F80u64 && ((raw & 0xFFFFu64) & 0x007Fu64) != 0u64))
            ) by (bit_vector);
        }
        Dtype::F32 => {
            assert(
                (((raw >> 23u32) & 0xFFu64) < 0xFFu64) == (((raw & 0xFFFF_FFFFu64) & 0x7F80_0000u64) != 0x7F80_0000u64)
                && ((((raw >> 23u32) & 0xFFu64) == 0xFFu64 && (raw & 0x007F_FFFFu64) != 0u64)
                    == (((raw & 0xFFFF_FFFFu64) & 0x7F80_0000u64) == 0x7F80_0000u64 && ((raw & 0xFFFF_FFFFu64) & 0x007F_FFFFu64) != 0u64))
            ) by (bit_vector);
        }
        Dtype::F64 => {
            assert(
                (((raw >> 52u32) & 0x7FFu64) < 0x7FFu64) == (((raw & 0xFFFF_FFFF_FFFF_FFFFu64) & 0x7FF0_0000_0000_0000u64) != 0x7FF0_0000_0000_0000u64)
                && ((((raw >> 52u32) & 0x7FFu64) == 0x7FFu64 && (raw & 0x000F_FFFF_FFFF_FFFFu64) != 0u64)
                    == (((raw & 0xFFFF_FFFF_FFFF_FFFFu64) & 0x7FF0_0000_0000_0000u64) == 0x7FF0_0000_0000_0000u64
                        && ((raw & 0xFFFF_FFFF_FFFF_FFFFu64) & 0x000F_FFFF_FFFF_FFFFu64) != 0u64))
            ) by (bit_vector);
        }
        _ => {}
    }
}

pub open spec fn audit_float_is_zero(dtype: Dtype, raw: u64) -> bool {
    match dtype {
        Dtype::F16 | Dtype::BF16 => (raw & 0x7FFFu64) == 0u64,
        Dtype::F32 => (raw & 0x7FFF_FFFFu64) == 0u64,
        Dtype::F64 => (raw & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64,
        _ => false,
    }
}

/// Independent IEEE-754 exact real value scaled by `2^1074` across `F16`, `BF16`, `F32`, and `F64`.
pub open spec fn audit_float_val_1074(dtype: Dtype, raw: u64) -> int {
    let neg = audit_float_neg(dtype, raw);
    let (sig, sh): (nat, nat) = match dtype {
        Dtype::F16 => {
            let e = (raw >> 10u32) & 0x1Fu64;
            let m = (raw & 0x3FFu64) as nat;
            if e == 0u64 {
                (m, 1050nat)
            } else {
                (vstd::arithmetic::power2::pow2(10nat) + m, 1050nat + ((e - 1) as nat))
            }
        }
        Dtype::BF16 => {
            let e = (raw >> 7u32) & 0xFFu64;
            let m = (raw & 0x7Fu64) as nat;
            if e == 0u64 {
                (m, 941nat)
            } else {
                (vstd::arithmetic::power2::pow2(7nat) + m, 941nat + ((e - 1) as nat))
            }
        }
        Dtype::F32 => {
            let e = (raw >> 23u32) & 0xFFu64;
            let m = (raw & 0x7F_FFFFu64) as nat;
            if e == 0u64 {
                (m, 925nat)
            } else {
                (vstd::arithmetic::power2::pow2(23nat) + m, 925nat + ((e - 1) as nat))
            }
        }
        Dtype::F64 => {
            let e = (raw >> 52u32) & 0x7FFu64;
            let m = (raw & 0x000F_FFFF_FFFF_FFFFu64) as nat;
            if e == 0u64 {
                (m, 0nat)
            } else {
                (vstd::arithmetic::power2::pow2(52nat) + m, (e - 1) as nat)
            }
        }
        _ => (0nat, 0nat),
    };
    let mag: int = (sig * vstd::arithmetic::power2::pow2(sh)) as int;
    if neg { -mag } else { mag }
}

// =========================================================================
// Internal bridge lemmas (used only inside proof bodies, never in contracts)
// =========================================================================

proof fn lemma_audit_shape_prod_eq(shape: Seq<usize>, k: int)
    requires
        0 <= k <= shape.len(),
    ensures
        audit_shape_prod(shape.subrange(0, k)) == crate::dtype::shape_prod_spec(shape, k),
    decreases k,
{
    if k == 0 {
        assert(shape.subrange(0, 0).len() == 0);
    } else {
        let sub_k = shape.subrange(0, k);
        assert(sub_k.len() == k);
        assert(sub_k.drop_last() =~= shape.subrange(0, k - 1));
        assert(sub_k.last() == shape[k - 1]);
        lemma_audit_shape_prod_eq(shape, k - 1);
    }
}

proof fn lemma_audit_usize_sum_eq(groups: Seq<usize>, start: int)
    requires
        0 <= start <= groups.len(),
    ensures
        audit_usize_sum(groups.subrange(start, groups.len() as int))
            == crate::order::groups_sum(groups, start),
    decreases groups.len() - start,
{
    let sub = groups.subrange(start, groups.len() as int);
    if start == groups.len() {
        assert(sub.len() == 0);
    } else {
        assert(sub.len() == groups.len() - start);
        assert(sub[0] == groups[start]);
        assert(sub.subrange(1, sub.len() as int) =~= groups.subrange(start + 1, groups.len() as int));
        lemma_audit_usize_sum_eq(groups, start + 1);
    }
}

proof fn lemma_audit_domain_implies_valid_encode_input(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
)
    requires
        audit_encode_shape_domain(data, dtype, shape, config),
    ensures
        audit_byte_width(dtype) == dtype.byte_width_spec() as nat,
        audit_shape_prod(shape) == crate::dtype::shape_prod_spec(shape, shape.len() as int),
        crate::nd::valid_encode_input_shape_spec(data, dtype, shape, config),
{
    assert(shape.subrange(0, shape.len() as int) =~= shape);
    lemma_audit_shape_prod_eq(shape, shape.len() as int);
    if let OrderStrategy::Fixed(p) = config.order_strategy {
        let g = p.groups_spec();
        assert(g.subrange(0, g.len() as int) =~= g);
        lemma_audit_usize_sum_eq(g, 0);
    }
}

proof fn lemma_audit_int_val_eq(dtype: Dtype, raw: u64)
    requires
        !audit_is_float(dtype),
    ensures
        audit_int_val(dtype, raw) == crate::quant::int_raw_math_val_spec(dtype, raw),
{
    match dtype {
        Dtype::U8 | Dtype::U16 | Dtype::U32 => {
            assert(audit_int_val(dtype, raw) == crate::quant::int_raw_math_val_spec(dtype, raw));
        }
        Dtype::U64 => {
            assert((raw & 0xFFFF_FFFF_FFFF_FFFFu64) == raw) by (bit_vector);
            assert(audit_int_val(dtype, raw) == crate::quant::int_raw_math_val_spec(dtype, raw));
        }
        Dtype::I8 => {
            if (raw & 0x80u64) == 0u64 {
                assert((raw & 0x7Fu64) < 128u64
                    && ((raw as u8) as i8 as i64) == ((raw & 0x7Fu64) as i64))
                    by (bit_vector)
                    requires (raw & 0x80u64) == 0u64;
            } else {
                let mag: u64 = sub(128u64, raw & 0x7Fu64);
                assert((raw & 0x7Fu64) < 128u64 && 1u64 <= mag && mag <= 128u64
                    && ((raw & 0x7Fu64) as u128) + (mag as u128) == 128
                    && (((raw as u8) as i8 as i64) as i128) + (mag as i128) == 0)
                    by (bit_vector)
                    requires (raw & 0x80u64) != 0u64, mag == sub(128u64, raw & 0x7Fu64);
            }
        }
        Dtype::I16 => {
            if (raw & 0x8000u64) == 0u64 {
                assert((raw & 0x7FFFu64) < 32768u64
                    && ((raw as u16) as i16 as i64) == ((raw & 0x7FFFu64) as i64))
                    by (bit_vector)
                    requires (raw & 0x8000u64) == 0u64;
            } else {
                let mag: u64 = sub(32768u64, raw & 0x7FFFu64);
                assert((raw & 0x7FFFu64) < 32768u64 && 1u64 <= mag && mag <= 32768u64
                    && ((raw & 0x7FFFu64) as u128) + (mag as u128) == 32768
                    && (((raw as u16) as i16 as i64) as i128) + (mag as i128) == 0)
                    by (bit_vector)
                    requires (raw & 0x8000u64) != 0u64, mag == sub(32768u64, raw & 0x7FFFu64);
            }
        }
        Dtype::I32 => {
            if (raw & 0x8000_0000u64) == 0u64 {
                assert((raw & 0x7FFF_FFFFu64) < 0x8000_0000u64
                    && ((raw as u32) as i32 as i64) == ((raw & 0x7FFF_FFFFu64) as i64))
                    by (bit_vector)
                    requires (raw & 0x8000_0000u64) == 0u64;
            } else {
                let mag: u64 = sub(0x8000_0000u64, raw & 0x7FFF_FFFFu64);
                assert((raw & 0x7FFF_FFFFu64) < 0x8000_0000u64 && 1u64 <= mag && mag <= 0x8000_0000u64
                    && ((raw & 0x7FFF_FFFFu64) as u128) + (mag as u128) == 0x8000_0000
                    && (((raw as u32) as i32 as i64) as i128) + (mag as i128) == 0)
                    by (bit_vector)
                    requires (raw & 0x8000_0000u64) != 0u64, mag == sub(0x8000_0000u64, raw & 0x7FFF_FFFFu64);
            }
        }
        Dtype::I64 => {
            if (raw & 0x8000_0000_0000_0000u64) == 0u64 {
                assert((raw & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x8000_0000_0000_0000u64
                    && (raw as i64) == ((raw & 0x7FFF_FFFF_FFFF_FFFFu64) as i64))
                    by (bit_vector)
                    requires (raw & 0x8000_0000_0000_0000u64) == 0u64;
            } else {
                let mag: u64 = sub(0x8000_0000_0000_0000u64, raw & 0x7FFF_FFFF_FFFF_FFFFu64);
                assert((raw & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x8000_0000_0000_0000u64
                    && 1u64 <= mag && mag <= 0x8000_0000_0000_0000u64
                    && ((raw & 0x7FFF_FFFF_FFFF_FFFFu64) as u128) + (mag as u128) == 0x8000_0000_0000_0000
                    && ((raw as i64) as i128) + (mag as i128) == 0)
                    by (bit_vector)
                    requires (raw & 0x8000_0000_0000_0000u64) != 0u64,
                             mag == sub(0x8000_0000_0000_0000u64, raw & 0x7FFF_FFFF_FFFF_FFFFu64);
            }
        }
        _ => {}
    }
}

proof fn lemma_audit_le_elem_props(bytes: Seq<u8>, dtype: Dtype, idx: int)
    requires
        0 <= idx,
        (idx + 1) * (audit_byte_width(dtype) as int) <= bytes.len(),
    ensures
        audit_le_elem_u64(bytes, dtype, idx)
            == crate::dtype::le_bytes_to_u64_spec(bytes, dtype, idx * (dtype.byte_width_spec() as int)),
        (audit_le_elem_u64(bytes, dtype, idx) & audit_width_mask(dtype))
            == audit_le_elem_u64(bytes, dtype, idx),
{
    let off = idx * (audit_byte_width(dtype) as int);
    match dtype {
        Dtype::I8 | Dtype::U8 => {
            let b0 = bytes[off] as u64;
            assert((b0 & 0xFFu64) == b0) by (bit_vector) requires b0 <= 255u64;
        }
        Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => {
            let b0 = bytes[off] as u64;
            let b1 = bytes[off + 1] as u64;
            assert(((b0 | (b1 << 8u64)) & 0xFFFFu64) == (b0 | (b1 << 8u64))) by (bit_vector)
                requires b0 <= 255u64, b1 <= 255u64;
        }
        Dtype::I32 | Dtype::U32 | Dtype::F32 => {
            let b0 = bytes[off] as u64;
            let b1 = bytes[off + 1] as u64;
            let b2 = bytes[off + 2] as u64;
            let b3 = bytes[off + 3] as u64;
            let v = b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64);
            assert((v & 0xFFFF_FFFFu64) == v) by (bit_vector)
                requires b0 <= 255u64, b1 <= 255u64, b2 <= 255u64, b3 <= 255u64,
                         v == (b0 | (b1 << 8u64) | (b2 << 16u64) | (b3 << 24u64));
        }
        Dtype::I64 | Dtype::U64 | Dtype::F64 => {
            let v = audit_le_elem_u64(bytes, dtype, idx);
            assert((v & 0xFFFF_FFFF_FFFF_FFFFu64) == v) by (bit_vector);
        }
    }
}

proof fn lemma_audit_float_specs_eq(dtype: Dtype, raw: u64)
    requires
        audit_is_float(dtype),
    ensures
        audit_float_neg(dtype, raw) == crate::quant::float_sign_bit_spec(dtype, raw),
        audit_float_is_finite(dtype, raw) == crate::quant::float_is_finite_spec(dtype, raw),
        audit_float_is_zero(dtype, raw) == crate::quant::float_is_zero_spec(dtype, raw),
        audit_float_val_1074(dtype, raw) == crate::quant::float_scaled_int_spec(dtype, raw),
{
    match dtype {
        Dtype::F16 => {
            assert(
                (((raw & 0x7FFFu64) == 0u64)
                    <==> (((raw >> 10u32) & 0x1Fu64) == 0u64 && (raw & 0x3FFu64) == 0u64))
                && ((raw & 0x8000u64) == (raw & (1u64 << 15u32)))
            ) by (bit_vector);
        }
        Dtype::BF16 => {
            assert(
                (((raw & 0x7FFFu64) == 0u64)
                    <==> (((raw >> 7u32) & 0xFFu64) == 0u64 && (raw & 0x7Fu64) == 0u64))
                && ((raw & 0x8000u64) == (raw & (1u64 << 15u32)))
            ) by (bit_vector);
        }
        Dtype::F32 => {
            assert(
                (((raw & 0x7FFF_FFFFu64) == 0u64)
                    <==> (((raw >> 23u32) & 0xFFu64) == 0u64 && (raw & 0x7F_FFFFu64) == 0u64))
                && ((raw & 0x8000_0000u64) == (raw & (1u64 << 31u32)))
            ) by (bit_vector);
        }
        Dtype::F64 => {
            assert(
                (((raw & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64)
                    <==> (((raw >> 52u32) & 0x7FFu64) == 0u64 && (raw & 0x000F_FFFF_FFFF_FFFFu64) == 0u64))
                && ((raw & 0x8000_0000_0000_0000u64) == (raw & (1u64 << 63u32)))
            ) by (bit_vector);
        }
        _ => {}
    }
}

proof fn lemma_bitround_rel_implies_audit_1074(
    dtype: Dtype,
    r0: u64,
    r1: u64,
    keepbits: u32,
)
    requires
        audit_is_float(dtype),
        audit_float_is_finite(dtype, r0),
        !audit_float_is_zero(dtype, r0),
        crate::quant::bitround_rel_bound_ok(dtype, r0, r1, keepbits),
    ensures
        ({
            let x0 = audit_float_val_1074(dtype, r0);
            let x1 = audit_float_val_1074(dtype, r1);
            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
            audit_float_is_finite(dtype, r1)
            && !audit_float_is_zero(dtype, r1)
            && audit_float_neg(dtype, r1) == audit_float_neg(dtype, r0)
            && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
        }),
{
    lemma_audit_float_specs_eq(dtype, r0);
    lemma_audit_float_specs_eq(dtype, r1);
    let base_shift: nat = match dtype {
        Dtype::F16 => 1050nat,
        Dtype::BF16 => 941nat,
        Dtype::F32 => 925nat,
        Dtype::F64 => 0nat,
        _ => 0nat,
    };
    let e0 = crate::quant::float_ulp_exp_spec(dtype, r0);
    let e1 = crate::quant::float_ulp_exp_spec(dtype, r1);
    let s0 = crate::quant::float_sig_spec(dtype, r0);
    let s1 = crate::quant::float_sig_spec(dtype, r1);
    let sh0 = base_shift + e0;
    let sh1 = base_shift + e1;
    let sh_min: nat = if e0 == e1 + 1 { sh1 } else { sh0 };
    let p_min = vstd::arithmetic::power2::pow2(sh_min);
    vstd::arithmetic::power2::lemma_pow2_pos(sh_min);
    let x0 = audit_float_val_1074(dtype, r0);
    let x1 = audit_float_val_1074(dtype, r1);
    let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
    let abs_x1: nat = if x1 >= 0 { x1 as nat } else { (-x1) as nat };
    let v0: nat = if e0 == e1 + 1 { 2 * s0 } else { s0 };
    let v1: nat = if e1 == e0 + 1 { 2 * s1 } else { s1 };
    if e0 == e1 + 1 {
        assert(sh0 == sh_min + 1);
        vstd::arithmetic::power2::lemma_pow2_unfold(sh_min + 1);
        assert(vstd::arithmetic::power2::pow2(sh_min + 1) == 2 * p_min);
        assert(s0 * (2 * p_min) == (2 * s0) * p_min) by (nonlinear_arith);
        assert(abs_x0 == v0 * p_min);
        assert(abs_x1 == v1 * p_min);
    } else if e1 == e0 {
        assert(abs_x0 == v0 * p_min);
        assert(abs_x1 == v1 * p_min);
    } else {
        assert(e1 == e0 + 1);
        assert(sh1 == sh_min + 1);
        vstd::arithmetic::power2::lemma_pow2_unfold(sh_min + 1);
        assert(vstd::arithmetic::power2::pow2(sh_min + 1) == 2 * p_min);
        assert(s1 * (2 * p_min) == (2 * s1) * p_min) by (nonlinear_arith);
        assert(abs_x0 == v0 * p_min);
        assert(abs_x1 == v1 * p_min);
    }

    let neg = audit_float_neg(dtype, r0);
    assert(audit_float_neg(dtype, r1) == neg);
    if neg {
        assert(x0 == -(abs_x0 as int) && x1 == -(abs_x1 as int));
    } else {
        assert(x0 == (abs_x0 as int) && x1 == (abs_x1 as int));
    }
    let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
    let diff: nat = if v1 >= v0 { (v1 - v0) as nat } else { (v0 - v1) as nat };
    assert(abs_err == diff * p_min) by (nonlinear_arith)
        requires abs_x0 == v0 * p_min, abs_x1 == v1 * p_min,
                 (x0 == abs_x0 as int && x1 == abs_x1 as int)
                 || (x0 == -(abs_x0 as int) && x1 == -(abs_x1 as int)),
                 abs_err == (if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat }),
                 diff == (if v1 >= v0 { (v1 - v0) as nat } else { (v0 - v1) as nat });
    let denom: nat = vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1;
    assert(abs_err * denom <= abs_x0) by (nonlinear_arith)
        requires abs_err == diff * p_min, abs_x0 == v0 * p_min, diff * denom <= v0, p_min >= 1;
}


// =========================================================================
// Five public-API sentinels
// =========================================================================

/// 1. End-to-end total lossless round-trip + worst-case size sentinel:
/// both `encode_array(...).unwrap()` and `decode_array(...).unwrap()` MUST succeed on the
/// independently specified domain `audit_encode_shape_domain`!
pub(crate) fn audit_e2e_lossless(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_elements: usize,
) -> (res: (Vec<u8>, EncodeStats, DecodedArray))
    requires
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == Tolerance::Lossless,
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.0@.len() <= 153 + 5 * (res.1.num_subchunks as nat) + data@.len(),
        res.1.num_subchunks == 1 ==> res.0@.len() <= 154 + data@.len(),
        res.1.num_subchunks == 0 ==> res.0@.len() <= 153,
        res.2.dtype == dtype,
        res.2.shape@ == shape@,
        res.2.data@ == data@,
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    (enc, stats, dec)
}

/// 2. End-to-end total `Tolerance::Relative { keepbits }` sentinel:
/// proves the exact relative inequality `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|` directly
/// in `2^(-1074)` real-number units (`audit_float_val_1074`) without referencing `float_rel_elem_ok`!
pub(crate) fn audit_e2e_relative(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    keepbits: u32,
    max_elements: usize,
) -> (res: (Vec<u8>, DecodedArray))
    requires
        audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == (Tolerance::Relative { keepbits }),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.1.dtype == dtype,
        res.1.shape@ == shape@,
        res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    ((audit_is_nodata(dtype, config.nodata, r0)
                        || !audit_float_is_finite(dtype, r0)
                        || audit_float_is_zero(dtype, r0))
                        ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                        && !audit_float_is_zero(dtype, r0))
                        ==> ({
                            let x0 = audit_float_val_1074(dtype, r0);
                            let x1 = audit_float_val_1074(dtype, r1);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                            audit_float_is_finite(dtype, r1)
                            && !audit_float_is_zero(dtype, r1)
                            && audit_float_neg(dtype, r1) == audit_float_neg(dtype, r0)
                            && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
                        }))
                })
        }),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, _stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            ((audit_is_nodata(dtype, config.nodata, r0)
                || !audit_float_is_finite(dtype, r0)
                || audit_float_is_zero(dtype, r0))
                ==> r1 == r0)
            && ((!audit_is_nodata(dtype, config.nodata, r0)
                && audit_float_is_finite(dtype, r0)
                && !audit_float_is_zero(dtype, r0))
                ==> ({
                    let x0 = audit_float_val_1074(dtype, r0);
                    let x1 = audit_float_val_1074(dtype, r1);
                    let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                    let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                    audit_float_is_finite(dtype, r1)
                    && !audit_float_is_zero(dtype, r1)
                    && audit_float_neg(dtype, r1) == audit_float_neg(dtype, r0)
                    && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
                }))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            assert(crate::quant::float_rel_elem_ok(
                dtype,
                nd,
                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                crate::dtype::le_bytes_to_u64_spec(dec.data@, dtype, i * bw),
                keepbits,
            ));
            assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
            lemma_audit_float_specs_eq(dtype, r0);
            if !audit_is_nodata(dtype, config.nodata, r0)
                && audit_float_is_finite(dtype, r0)
                && !audit_float_is_zero(dtype, r0)
            {
                lemma_bitround_rel_implies_audit_1074(dtype, r0, r1, keepbits);
            }
        };
    }
    (enc, dec)
}

/// 3. End-to-end total integer `Tolerance::Absolute { max_error }` sentinel:
/// proves directly on `audit_int_val` and `audit_float_val_1074` that every non-nodata decoded
/// integer element is within `max_error` of the original input (`0 -> 0` exact).
pub(crate) fn audit_e2e_int_absolute(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_error: f64,
    max_elements: usize,
) -> (res: (Vec<u8>, DecodedArray))
    requires
        !audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == (Tolerance::Absolute { max_error }),
        audit_f64_nonneg_finite(max_error),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.1.dtype == dtype,
        res.1.shape@ == shape@,
        res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
            let scaled_tol = audit_float_val_1074(Dtype::F64, clean_bits);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                    (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                    && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                        -scaled_tol <= diff * p1074
                        && diff * p1074 <= scaled_tol
                        && (r0 == 0u64 ==> r1 == 0u64)
                    ))
                })
        }),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, _stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
        lemma_audit_float_specs_eq(Dtype::F64, clean_bits);
        let scaled_tol = audit_float_val_1074(Dtype::F64, clean_bits);
        let step = crate::quant::int_step_from_f64_bits_spec(clean_bits, dtype);
        let half_step: int = (step / 2) as int;
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
        assert forall|i: int| #![trigger audit_le_elem_u64(dec.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
            (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
            && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                -scaled_tol <= diff * p1074
                && diff * p1074 <= scaled_tol
                && (r0 == 0u64 ==> r1 == 0u64)
            ))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            lemma_audit_int_val_eq(dtype, r0);
            lemma_audit_int_val_eq(dtype, r1);
            assert(crate::quant::int_abs_elem_ok(
                dtype,
                nd,
                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                crate::dtype::le_bytes_to_u64_spec(dec.data@, dtype, i * bw),
                step,
            ));
            assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
            if !audit_is_nodata(dtype, config.nodata, r0) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                assert(-half_step <= diff && diff <= half_step);
                assert(-scaled_tol <= diff * p1074 && diff * p1074 <= scaled_tol) by (nonlinear_arith)
                    requires -half_step <= diff && diff <= half_step,
                             half_step * p1074 <= scaled_tol,
                             p1074 >= 1;
            }
        };
    }
    (enc, dec)
}

/// 4. End-to-end total floating-point `Tolerance::Absolute { max_error }` sentinel:
/// proves directly on `audit_float_val_1074` that every finite element is within `max_error` in
/// exact `2^(-1074)` units and every `nodata`/`NaN`/`±Inf` is bit-identical!
pub(crate) fn audit_e2e_float_absolute(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_error: f64,
    max_elements: usize,
) -> (res: (Vec<u8>, DecodedArray))
    requires
        audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == (Tolerance::Absolute { max_error }),
        audit_f64_nonneg_finite(max_error),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.1.dtype == dtype,
        res.1.shape@ == shape@,
        res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
            let scaled_tol = audit_float_val_1074(Dtype::F64, clean_bits);
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                    && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                    && (audit_float_is_finite(dtype, r0) ==> (
                        audit_float_is_finite(dtype, r1)
                        && -scaled_tol <= audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0)
                        && audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0) <= scaled_tol
                    ))
                })
        }),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, _stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        let clean_bits = vstd::float::FloatBitsProperties::to_bits_abs_spec(&max_error);
        lemma_audit_float_specs_eq(Dtype::F64, clean_bits);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            let scaled_tol = audit_float_val_1074(Dtype::F64, clean_bits);
            (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
            && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
            && (audit_float_is_finite(dtype, r0) ==> (
                audit_float_is_finite(dtype, r1)
                && -scaled_tol <= audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0)
                && audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0) <= scaled_tol
            ))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            assert(crate::quant::float_abs_elem_ok(
                dtype,
                nd,
                crate::dtype::le_bytes_to_u64_spec(data@, dtype, i * bw),
                crate::dtype::le_bytes_to_u64_spec(dec.data@, dtype, i * bw),
                clean_bits,
            ));
            assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
            lemma_audit_float_specs_eq(dtype, r0);
            lemma_audit_float_specs_eq(dtype, r1);
        };
    }
    (enc, dec)
}

/// 5. Unconstrained corrupt / arbitrary-input decoder safety & totality sentinel:
/// Calls ALL SEVEN public decoder entry points (`decode_array`, `decode_array_with_threads`,
/// `parse_chunk_directory`, `parse_chunk_directory_prefix`, `decode_one_subchunk`,
/// `plan_partial_decode`, and `gather_partial_decode`) with **ZERO `requires` preconditions**!
///
/// Because every decoder function in `crates/lpcodec/src/` sits inside `verus!` with zero
/// `assume`/`admit`/`unsafe`, zero decoder-logic `external_body` (only the pinned safe-Rust
/// `par::run` dispatcher with verified serial fallback on `None` plus postcondition-free
/// `effective_threads`), and verified `decreases` on every loop, Verus
/// deductively proves for EVERY possible byte slice `corrupt_bytes` of any length and EVERY
/// `(max_elements, clipped, plan, dtype, nodata)` argument tuple that execution terminates without
/// panicking, overflowing, dividing by zero, shifting out of range, or indexing out of bounds
/// (including `isize::MAX` layout guards on 0D scalar and ND partial-decode requests; subject only
/// to Rust's global allocator aborting on OS OOM within the `max_elements` / `isize::MAX` cap).
pub(crate) fn audit_corrupt_input_decoder_no_panic(
    corrupt_bytes: &[u8],
    max_elements: usize,
    clipped: &[usize],
    plan: &DimPlan,
    dtype: Dtype,
    nodata: NodataValue,
) -> (res: (
    Result<DecodedArray, LpcodecError>,
    Result<ChunkDirectory, LpcodecError>,
    Result<ChunkDirectory, LpcodecError>,
    Result<Vec<u64>, LpcodecError>,
    Option<Result<PartialDecodePlan, LpcodecError>>,
))
    ensures
        match res.0 {
            Ok(arr) => {
                arr.data@.len() <= max_elements * audit_byte_width(arr.dtype)
                && arr.data@.len() <= isize::MAX as usize
                && crate::decoder::spec_decode_array(corrupt_bytes@, max_elements)
                    == Some((arr.dtype, arr.shape@, arr.data@))
            }
            Err(_) => crate::decoder::spec_decode_array(corrupt_bytes@, max_elements).is_none(),
        },
        match res.1 {
            Ok(dir) => {
                dir.num_elems_spec() <= max_elements
                && dir.data_offset_spec() <= corrupt_bytes@.len()
            }
            Err(_) => true,
        },
        match res.2 {
            Ok(dir) => {
                dir.num_elems_spec() <= max_elements
                && dir.data_offset_spec() <= corrupt_bytes@.len()
            }
            Err(_) => true,
        },
        match res.3 {
            Ok(elems) => {
                audit_dim_plan_valid(*plan, clipped@.len())
                && elems@.len() == audit_shape_prod(clipped@)
                && elems@.len() <= (isize::MAX as usize) / 8
            }
            Err(_) => true,
        },
        match res.4 {
            Some(Ok(p)) => {
                p.num_reqs_spec() == max_elements
                && p.num_reqs_spec() <= (isize::MAX as usize) / 24
                && p.tile_ids_spec().len() <= (isize::MAX as usize) / 24
            }
            _ => true,
        },
{
    let out_spec_fuzz = DecodeOutputSpec::new(dtype)
        .with_rounding(RoundingMode::stochastic_u128(0x1234_5678_9ABC_DEF0u128))
        .with_saturate_overflow(true);
    let _r_cast = cast_raw_element(dtype, out_spec_fuzz, nodata, 0u64, 0u64);
    let r_arr = decode_array(corrupt_bytes, max_elements);
    let _r_arr_par = crate::decoder::decode_array_with_threads(corrupt_bytes, max_elements, 4);
    let _r_arr_as = decode_array_as(corrupt_bytes, max_elements, out_spec_fuzz);
    let _r_arr_as_par = decode_array_as_with_threads(corrupt_bytes, max_elements, 4, out_spec_fuzz);
    let r_dir = parse_chunk_directory(corrupt_bytes, max_elements);
    let r_pre = parse_chunk_directory_prefix(corrupt_bytes, max_elements);
    let r_sc = decode_one_subchunk(corrupt_bytes, clipped, plan, dtype, nodata);
    let r_plan = if let Ok(ref d) = r_pre {
        let _ = d.tile_meta(0);
        let _ = d.decode_tile_le(corrupt_bytes, 0);
        let _ = d.decode_tile_as_le(corrupt_bytes, 0, out_spec_fuzz);
        let pr = plan_partial_decode(d, max_elements, clipped);
        if let Ok(ref p) = pr {
            let _ = gather_partial_decode(d, p, &[]);
            let _ = gather_partial_decode_with_threads(d, p, &[], 2);
            let _ = gather_partial_decode_as(d, p, &[], out_spec_fuzz);
            let _ = gather_partial_decode_as_with_threads(d, p, &[], 2, out_spec_fuzz);
        }
        let bpr = plan_box_partial_decode(d, clipped, clipped);
        if let Ok(ref bp) = bpr {
            let _ = gather_box_partial_decode(d, bp, &[]);
            let _ = gather_box_partial_decode_with_threads(d, bp, &[], 2);
            let _ = gather_box_partial_decode_as(d, bp, &[], out_spec_fuzz);
            let _ = gather_box_partial_decode_as_with_threads(d, bp, &[], 2, out_spec_fuzz);
            let _ = bp.tile_overlap(d, 0);
            let _ = bp.tile_clipped_shapes();
            let _ = d.decode_box_slot_overlap_as_le(bp, 0, corrupt_bytes, out_spec_fuzz);
            let _ = bp.num_elems();
            let _ = bp.box_start();
            let _ = bp.box_shape();
            let _ = bp.tile_ids();
            let _ = bp.tile_byte_ranges();
        }
        Some(pr)
    } else {
        None
    };
    proof {
        if let Ok(_) = &r_sc {
            assert(clipped@.subrange(0, clipped@.len() as int) =~= clipped@);
            lemma_audit_shape_prod_eq(clipped@, clipped@.len() as int);
            let g = plan.groups_spec();
            assert(g.subrange(0, g.len() as int) =~= g);
            lemma_audit_usize_sum_eq(g, 0);
        }
    }
    (r_arr, r_dir, r_pre, r_sc, r_plan)
}

proof fn lemma_audit_coord_to_flat_eq(coord: Seq<usize>, shape: Seq<usize>)
    requires
        coord.len() == shape.len(),
    ensures
        audit_coord_to_flat(coord, shape) == crate::decoder::coord_to_flat_spec(coord, shape),
    decreases shape.len(),
{
    let n = shape.len();
    let cn = Seq::new(n, |d: int| coord[d] as nat);
    let strides = Seq::new(n, |d: int| crate::order::shape_suffix_prod(shape, d + 1));
    if n == 0 {
        assert(crate::order::dot_from(cn, strides, 0) == 0nat);
    } else {
        let p_coord = coord.drop_last();
        let p_shape = shape.drop_last();
        lemma_audit_coord_to_flat_eq(p_coord, p_shape);
        let p_cn = Seq::new((n - 1) as nat, |d: int| p_coord[d] as nat);
        let p_strides = Seq::new((n - 1) as nat, |d: int| crate::order::shape_suffix_prod(p_shape, d + 1));
        lemma_dot_from_append_last(p_cn, p_strides, p_shape, coord.last() as nat, shape.last() as nat, 0);
        assert(p_cn.push(coord.last() as nat) =~= cn);
        assert(strides =~= Seq::new(n, |d: int|
            if d < n - 1 { p_strides[d] * (shape.last() as nat) } else { 1nat }
        )) by {
            assert forall|d: int| 0 <= d < n implies
                strides[d] == (if d < n - 1 { p_strides[d] * (shape.last() as nat) } else { 1nat })
            by {
                if d < n - 1 {
                    lemma_suffix_prod_drop_last(shape, d + 1);
                } else {
                    assert(d + 1 == n);
                }
            };
        };
    }
}

proof fn lemma_suffix_prod_drop_last(shape: Seq<usize>, start: int)
    requires
        shape.len() >= 1,
        0 <= start < shape.len(),
    ensures
        crate::order::shape_suffix_prod(shape, start)
            == crate::order::shape_suffix_prod(shape.drop_last(), start) * (shape.last() as nat),
    decreases shape.len() - start,
{
    let n = shape.len();
    if start == n - 1 {
        assert(crate::order::shape_suffix_prod(shape.drop_last(), start) == 1nat);
        assert(crate::order::shape_suffix_prod(shape, n as int) == 1nat);
        let c = shape.last() as nat;
        assert(shape[start] as nat == c);
        assert(c * 1nat == 1nat * c) by (nonlinear_arith);
    } else {
        lemma_suffix_prod_drop_last(shape, start + 1);
        let a = shape[start] as nat;
        let b = crate::order::shape_suffix_prod(shape.drop_last(), start + 1);
        let c = shape.last() as nat;
        assert(shape.drop_last()[start] == shape[start]);
        assert(a * (b * c) == (a * b) * c) by (nonlinear_arith);
    }
}

proof fn lemma_dot_from_append_last(
    p_cn: Seq<nat>,
    p_strides: Seq<nat>,
    p_shape: Seq<usize>,
    last_c: nat,
    last_s: nat,
    start: int,
)
    requires
        p_cn.len() == p_strides.len(),
        p_strides.len() == p_shape.len(),
        0 <= start <= p_cn.len(),
    ensures
        crate::order::dot_from(
            p_cn.push(last_c),
            Seq::new((p_cn.len() + 1) as nat, |d: int|
                if d < p_cn.len() { p_strides[d] * last_s } else { 1nat }
            ),
            start,
        ) == crate::order::dot_from(p_cn, p_strides, start) * last_s + last_c,
    decreases p_cn.len() - start,
{
    let n = p_cn.len();
    let full_c = p_cn.push(last_c);
    let full_s = Seq::new((n + 1) as nat, |d: int|
        if d < n { p_strides[d] * last_s } else { 1nat }
    );
    if start == n {
        assert(crate::order::dot_from(p_cn, p_strides, n as int) == 0nat);
        assert(crate::order::dot_from(full_c, full_s, (n + 1) as int) == 0nat);
        assert(0nat * last_s == 0nat) by (nonlinear_arith);
        assert(full_c[n as int] == last_c && full_s[n as int] == 1nat);
        assert(last_c * 1nat == last_c) by (nonlinear_arith);
    } else {
        lemma_dot_from_append_last(p_cn, p_strides, p_shape, last_c, last_s, start + 1);
        let c0 = p_cn[start];
        let s0 = p_strides[start];
        let rest = crate::order::dot_from(p_cn, p_strides, start + 1);
        assert(c0 * (s0 * last_s) + (rest * last_s + last_c) == (c0 * s0 + rest) * last_s + last_c)
            by (nonlinear_arith);
    }
}

proof fn lemma_audit_partial_gather_bridge(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: PartialDecodePlan,
    num_reqs: usize,
    coords_flat: Seq<usize>,
    fetched_slice: Seq<&[u8]>,
    gather_res: Result<Vec<u8>, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        crate::decoder::parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        dir.wf_spec(),
        crate::decoder::spec_decode_array(encoded, max_elements) == Some((dtype, shape, full_bytes)),
        crate::decoder::partial_plan_matches_spec(plan, dir, num_reqs, coords_flat),
        num_reqs <= (isize::MAX as usize) / (dtype.byte_width_spec()),
        fetched_slice.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len() ==>
            fetched_slice[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                encoded,
                dir.to_spec(),
                plan.tile_ids_spec()[slot] as nat,
            ),
        match gather_res {
            Ok(out) => {
                let bw = dir.dtype_spec().byte_width_spec() as int;
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                out@.len() == plan.num_reqs_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_slice.len() == plan.tile_ids_spec().len()
                && (forall|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len() ==>
                    crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_some())
                && (forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() ==> ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    let loc = plan.req_local_flats_spec()[r] as int;
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    0 <= slot < fetched_slice.len()
                    && 0 <= loc < tile_raw.len()
                    && crate::dtype::le_bytes_to_u64_spec(out@, dir.dtype_spec(), r * bw)
                        == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
                }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                let bw = dir.dtype_spec().byte_width_spec();
                !dir.plan_spec().wf(dir.shape_spec().len())
                || plan.num_reqs_spec() > (isize::MAX as usize) / bw
                || fetched_slice.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || plan.req_tile_slots_spec().len() != plan.num_reqs_spec()
                || plan.req_local_flats_spec().len() != plan.num_reqs_spec()
                || (exists|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_slice[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none()))
                || (exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_slice.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ) {
                        Some(tr) => (plan.req_local_flats_spec()[r] as int) >= tr.len(),
                        None => true,
                    }
                }))
            }
        },
    ensures
        gather_res.is_ok(),
        ({
            let out = gather_res.unwrap()@;
            let ndim = shape.len() as int;
            out.len() == num_reqs * audit_byte_width(dtype)
            && coords_flat.len() == (num_reqs as nat) * shape.len()
            && (forall|r: int| #![trigger coords_flat.subrange(r * ndim, (r + 1) * ndim)]
                0 <= r < num_reqs ==> ({
                    let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
                    (forall|d: int| 0 <= d < ndim ==> coord_r[d] < shape[d])
                    && audit_coord_to_flat(coord_r, shape) < audit_shape_prod(shape)
                }))
            && (forall|r: int| #![trigger audit_le_elem_u64(out, dtype, r)]
                0 <= r < num_reqs ==> ({
                    let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
                    let g_r = audit_coord_to_flat(coord_r, shape);
                    audit_le_elem_u64(out, dtype, r)
                        == audit_le_elem_u64(full_bytes, dtype, g_r as int)
                }))
        }),
{
    let fetched_seqs = Seq::new(fetched_slice.len(), |slot: int| fetched_slice[slot]@);
    assert forall|slot: int| #![trigger fetched_seqs[slot]] 0 <= slot < fetched_seqs.len() implies (
        fetched_seqs[slot] == fetched_slice[slot]@
        && fetched_seqs[slot] =~= crate::decoder::dir_tile_slice_spec(
            encoded,
            dir.to_spec(),
            plan.tile_ids_spec()[slot] as nat,
        )
    ) by {
        let _ = fetched_slice[slot];
    };
    let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
    match gather_res {
        Ok(out_v) => {
            assert forall|slot: int| #![trigger fetched_seqs[slot]] 0 <= slot < fetched_seqs.len() implies
                crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_seqs[slot],
                    plan.tile_clipped_shapes_spec()[slot],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ).is_some()
            by {
                let _ = fetched_slice[slot];
            };
            assert forall|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() implies ({
                let slot = plan.req_tile_slots_spec()[r] as int;
                let loc = plan.req_local_flats_spec()[r] as int;
                let bw = dir.dtype_spec().byte_width_spec() as int;
                let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_seqs[slot],
                    plan.tile_clipped_shapes_spec()[slot],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ).unwrap();
                0 <= slot < fetched_seqs.len()
                && 0 <= loc < tile_raw.len()
                && crate::dtype::le_bytes_to_u64_spec(out_v@, dir.dtype_spec(), r * bw)
                    == (tile_raw[loc] & dir.dtype_spec().width_mask_spec())
            }) by {
                let slot = plan.req_tile_slots_spec()[r] as int;
                let _ = fetched_slice[slot];
            };
        }
        Err(_) => {
            if exists|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len()
                && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                    || crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            {
                let slot = choose|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len()
                    && (plan.tile_clipped_shapes_spec()[slot].len() != dir.shape_spec().len()
                        || crate::lp_decode::spec_decode_one_subchunk_seq(
                            fetched_slice[slot]@,
                            plan.tile_clipped_shapes_spec()[slot],
                            dir.plan_spec().perm_spec(),
                            dir.plan_spec().groups_spec(),
                            dir.dtype_spec(),
                            dir.nodata_spec(),
                            def_nd,
                        ).is_none());
                let _ = fetched_seqs[slot];
            } else if exists|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                let slot = plan.req_tile_slots_spec()[r] as int;
                slot >= fetched_slice.len()
                || match crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_slice[slot]@,
                    plan.tile_clipped_shapes_spec()[slot],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ) {
                    Some(tr) => (plan.req_local_flats_spec()[r] as int) >= tr.len(),
                    None => true,
                }
            }) {
                let r = choose|r: int| #![trigger plan.req_tile_slots_spec()[r]] 0 <= r < plan.num_reqs_spec() && ({
                    let slot = plan.req_tile_slots_spec()[r] as int;
                    slot >= fetched_slice.len()
                    || match crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ) {
                        Some(tr) => (plan.req_local_flats_spec()[r] as int) >= tr.len(),
                        None => true,
                    }
                });
                let slot = plan.req_tile_slots_spec()[r] as int;
                if 0 <= slot < fetched_slice.len() {
                    let _ = fetched_seqs[slot];
                }
            }
        }
    }
    crate::decoder::lemma_partial_decode_matches_full_decode(
        prefix,
        encoded,
        max_elements,
        dir,
        plan,
        num_reqs,
        coords_flat,
        fetched_seqs,
        gather_res,
        dtype,
        shape,
        full_bytes,
    );
    let out = gather_res.unwrap()@;
    let ndim = shape.len() as int;
    let bw = audit_byte_width(dtype) as int;
    reveal(crate::decoder::spec_decode_array);
    crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    assert(dtype == dir.dtype_spec());
    assert(shape =~= dir.shape_spec());
    assert(shape.subrange(0, ndim) =~= shape);
    lemma_audit_shape_prod_eq(shape, ndim);
    assert(dir.num_elems_spec() as nat == audit_shape_prod(shape));
    assert(full_bytes.len() == (audit_shape_prod(shape) as int) * bw);
    assert forall|r: int| #![trigger coords_flat.subrange(r * ndim, (r + 1) * ndim)]
        0 <= r < num_reqs
    implies ({
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        (forall|d: int| 0 <= d < ndim ==> coord_r[d] < shape[d])
        && audit_coord_to_flat(coord_r, shape) < audit_shape_prod(shape)
    }) by {
        let _ = plan.req_tile_slots_spec()[r];
        assert(0 <= r * ndim && (r + 1) * ndim <= (num_reqs as int) * ndim
            && (r + 1) * ndim - r * ndim == ndim) by (nonlinear_arith)
            requires 0 <= r < num_reqs, ndim >= 0;
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        lemma_audit_coord_to_flat_eq(coord_r, shape);
    };
    assert forall|r: int| #![trigger audit_le_elem_u64(out, dtype, r)]
        0 <= r < num_reqs
    implies ({
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        let g_r = audit_coord_to_flat(coord_r, shape);
        audit_le_elem_u64(out, dtype, r)
            == audit_le_elem_u64(full_bytes, dtype, g_r as int)
    }) by {
        let _ = plan.req_tile_slots_spec()[r];
        let _ = crate::dtype::le_bytes_to_u64_spec(out, dtype, r * bw);
        assert(0 <= r * ndim && (r + 1) * ndim <= (num_reqs as int) * ndim
            && (r + 1) * ndim - r * ndim == ndim) by (nonlinear_arith)
            requires 0 <= r < num_reqs, ndim >= 0;
        let coord_r = coords_flat.subrange(r * ndim, (r + 1) * ndim);
        lemma_audit_coord_to_flat_eq(coord_r, shape);
        let g_r = audit_coord_to_flat(coord_r, shape);
        assert((r + 1) * bw <= (num_reqs as int) * bw) by (nonlinear_arith)
            requires 0 <= r < num_reqs, bw >= 1;
        let ne = audit_shape_prod(shape) as int;
        assert(((g_r as int) + 1) * bw <= ne * bw) by (nonlinear_arith)
            requires 0 <= (g_r as int) < ne, bw >= 1;
        lemma_audit_le_elem_props(out, dtype, r);
        lemma_audit_le_elem_props(full_bytes, dtype, g_r as int);
        assert(crate::dtype::le_bytes_to_u64_spec(out, dtype, r * bw)
            == crate::dtype::le_bytes_to_u64_spec(full_bytes, dtype, (g_r as int) * bw));
    };
}

/// 6. End-to-end verified partial-decode sentinel:
/// Given any prefix of a valid encoded chunk (where `parse_chunk_directory_prefix` and `decode_array`
/// both succeed) and ANY in-bounds, layout-valid coordinate subset, `plan_partial_decode`, slicing
/// `encoded` strictly at `plan.tile_byte_ranges()`, and `gather_partial_decode` ALL succeed
/// unconditionally (`.unwrap()` with zero `Option` / `Err` escape hatches) and return strictly
/// deduplicated sorted tile IDs plus elements bit-for-bit identical to indexing `decode_array`!
pub(crate) fn audit_e2e_partial_decode(
    prefix: &[u8],
    encoded: &[u8],
    max_elements: usize,
    num_reqs: usize,
    coords_flat: &[usize],
) -> (res: (DecodedArray, PartialDecodePlan, Vec<u8>))
    requires
        prefix@.len() <= encoded@.len(),
        encoded@.subrange(0, prefix@.len() as int) =~= prefix@,
        crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).is_some(),
        crate::decoder::spec_decode_array(encoded@, max_elements).is_some(),
        num_reqs <= (isize::MAX as usize) / 24,
        ({
            let shape = crate::decoder::spec_decode_array(encoded@, max_elements).unwrap().1;
            let ndim = shape.len() as int;
            coords_flat@.len() == (num_reqs as nat) * shape.len()
            && (num_reqs > 0 ==> audit_shape_prod(shape) > 0)
            && (forall|r: int, d: int| #![trigger coords_flat@[r * ndim + d]]
                0 <= r < num_reqs && 0 <= d < ndim ==>
                    coords_flat@[r * ndim + d] < shape[d])
        }),
    ensures
        ({
            let (full, plan, out) = res;
            let ndim = full.shape@.len() as int;
            plan.num_reqs_spec() == num_reqs
            && out@.len() == num_reqs * audit_byte_width(full.dtype)
            && coords_flat@.len() == (num_reqs as nat) * full.shape@.len()
            && (forall|a: int, b: int| #![trigger plan.tile_ids_spec()[a], plan.tile_ids_spec()[b]]
                0 <= a < b < plan.tile_ids_spec().len() ==>
                    plan.tile_ids_spec()[a] < plan.tile_ids_spec()[b])
            && (forall|r: int| #![trigger coords_flat@.subrange(r * ndim, (r + 1) * ndim)]
                0 <= r < num_reqs ==> ({
                    let coord_r = coords_flat@.subrange(r * ndim, (r + 1) * ndim);
                    (forall|d: int| 0 <= d < ndim ==> coord_r[d] < full.shape@[d])
                    && audit_coord_to_flat(coord_r, full.shape@) < audit_shape_prod(full.shape@)
                }))
            && (forall|r: int| #![trigger audit_le_elem_u64(out@, full.dtype, r)]
                0 <= r < num_reqs ==> ({
                    let coord_r = coords_flat@.subrange(r * ndim, (r + 1) * ndim);
                    let g_r = audit_coord_to_flat(coord_r, full.shape@);
                    audit_le_elem_u64(out@, full.dtype, r)
                        == audit_le_elem_u64(full.data@, full.dtype, g_r as int)
                }))
        }),
{
    let full = decode_array(encoded, max_elements).unwrap();
    let dir = parse_chunk_directory_prefix(prefix, max_elements).unwrap();
    proof {
        reveal(crate::decoder::spec_decode_array);
        crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix@, encoded@, max_elements);
        assert(dir.shape_spec() =~= full.shape@);
        assert(full.shape@.subrange(0, full.shape@.len() as int) =~= full.shape@);
        lemma_audit_shape_prod_eq(full.shape@, full.shape@.len() as int);
        assert(dir.num_elems_spec() as nat == audit_shape_prod(full.shape@));
        assert(1 <= audit_byte_width(full.dtype) <= 8);
        assert((isize::MAX as usize) / 24 <= (isize::MAX as usize) / (audit_byte_width(full.dtype) as usize))
            by (nonlinear_arith)
            requires 1 <= audit_byte_width(full.dtype) <= 8;
    }
    let plan = plan_partial_decode(&dir, num_reqs, coords_flat).unwrap();
    let _total_b = plan.total_bytes();
    let ranges = plan.tile_byte_ranges();
    let n_tiles = ranges.len();
    let enc_len = encoded.len();
    let mut fetched: Vec<&[u8]> = Vec::with_capacity(n_tiles);
    let mut i: usize = 0;
    while i < n_tiles
        invariant
            0 <= i <= n_tiles,
            enc_len == encoded@.len(),
            n_tiles == plan.tile_byte_ranges_spec().len(),
            n_tiles == plan.tile_ids_spec().len(),
            ranges@ == plan.tile_byte_ranges_spec(),
            fetched@.len() == i,
            dir.to_spec() == crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).unwrap(),
            dir.wf_spec(),
            prefix@.len() <= encoded@.len(),
            encoded@.subrange(0, prefix@.len() as int) =~= prefix@,
            crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).is_some(),
            crate::decoder::parse_chunk_header_spec(encoded@, max_elements).is_some(),
            crate::decoder::partial_plan_matches_spec(plan, dir, num_reqs, coords_flat@),
            forall|slot: int| #![trigger fetched@[slot]] 0 <= slot < i ==>
                fetched@[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                    encoded@,
                    dir.to_spec(),
                    plan.tile_ids_spec()[slot] as nat,
                ),
        decreases n_tiles - i,
    {
        let br = ranges[i];
        let ghost tid = plan.tile_ids_spec()[i as int] as nat;
        proof {
            crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix@, encoded@, max_elements);
            let fdir = crate::decoder::parse_chunk_header_spec(encoded@, max_elements).unwrap();
            let pdir = dir.to_spec();
            assert(tid < fdir.sc_lens.len());
            assert(br == crate::decoder::dir_tile_byte_range_spec(pdir, tid));
            assert(crate::decoder::dir_tile_slice_spec(encoded@, pdir, tid)
                =~= crate::decoder::dir_tile_slice_spec(encoded@, fdir, tid));
            if br.1.is_none() {
                assert(br.0 as nat == fdir.data_offset as nat);
                assert(fdir.data_offset <= encoded@.len());
            } else {
                let off_n = (fdir.data_offset as nat) + crate::decoder::seq_usize_prefix_sum(fdir.sc_lens, tid as int);
                let len_n = fdir.sc_lens[tid as int] as nat;
                assert(off_n + len_n <= enc_len as nat) by {
                    crate::decoder::lemma_prefix_sum_elem_le_total(fdir.sc_lens, tid as int);
                    crate::decoder::lemma_full_dir_total_le_encoded(encoded@, max_elements);
                };
                assert(pdir.sc_lens.len() > 1);
                assert(pdir.sc_lens =~= fdir.sc_lens);
                assert(off_n <= usize::MAX as nat && len_n <= usize::MAX as nat);
                assert(off_n <= u64::MAX as nat && len_n <= u64::MAX as nat);
                assert(br.0 as nat == off_n && br.1.unwrap() as nat == len_n);
                assert((br.0 as usize as nat) == off_n && (br.1.unwrap() as usize as nat) == len_n);
            }
        }
        let off = br.0 as usize;
        let sl: &[u8] = match br.1 {
            Some(len_u64) => {
                let end = off + (len_u64 as usize);
                &encoded[off..end]
            }
            None => &encoded[off..],
        };
        let ghost pre_f = fetched@;
        fetched.push(sl);
        proof {
            assert forall|slot: int| #![trigger fetched@[slot]] 0 <= slot < (i + 1) implies
                fetched@[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                    encoded@,
                    dir.to_spec(),
                    plan.tile_ids_spec()[slot] as nat,
                )
            by {
                if slot < i as int {
                    let _ = pre_f[slot];
                    assert(fetched@[slot] == pre_f[slot]);
                }
            };
        }
        i += 1;
    }

    let fetched_slice = fetched.as_slice();
    let gather_res = gather_partial_decode(&dir, &plan, fetched_slice);
    proof {
        lemma_audit_partial_gather_bridge(
            prefix@,
            encoded@,
            max_elements,
            dir,
            plan,
            num_reqs,
            coords_flat@,
            fetched_slice@,
            gather_res,
            full.dtype,
            full.shape@,
            full.data@,
        );
    }
    let out = gather_res.unwrap();
    (full, plan, out)
}

pub open spec fn audit_f64_pos_finite(x: f64) -> bool {
    let abs_b = vstd::float::FloatBitsProperties::to_bits_abs_spec(&x);
    let neg = vstd::float::FloatBitsProperties::is_sign_negative_spec(&x);
    !neg && 0u64 < abs_b && abs_b < 0x7ff0_0000_0000_0000u64
}

pub open spec fn audit_f64_nonzero_finite(x: f64) -> bool {
    let abs_b = vstd::float::FloatBitsProperties::to_bits_abs_spec(&x);
    0u64 < abs_b && abs_b < 0x7ff0_0000_0000_0000u64
}

pub open spec fn audit_rel_db_ceil_bits(p: u32) -> u64 {
    match p {
        0 => 0x3FFC2CB2AE38E5FCu64,
        1 => 0x3FEF02DE46A7DA10u64,
        2 => 0x3FE05E6A25C635F3u64,
        3 => 0x3FD0D9BBBAE08FCAu64,
        4 => 0x3FC11B1A592EC2BBu64,
        5 => 0x3FB13CCA271E02AAu64,
        6 => 0x3FA14DE4C7553438u64,
        7 => 0x3F9156831CD1AD66u64,
        8 => 0x3F815AD6940B52F3u64,
        9 => 0x3F715D01642F915Cu64,
        10 => 0x3F615E171190E133u64,
        11 => 0x3F515EA1F99B043Du64,
        12 => 0x3F415EE771F72AADu64,
        13 => 0x3F315F0A2F3B19E8u64,
        14 => 0x3F215F1B8E228B60u64,
        15 => 0x3F115F243DA7A2EDu64,
        16 => 0x3F015F28956E8674u64,
        17 => 0x3EF15F2AC1530E29u64,
        18 => 0x3EE15F2BD745977Fu64,
        19 => 0x3ED15F2C623EED8Au64,
        20 => 0x3EC15F2CA7BB9CE7u64,
        21 => 0x3EB15F2CCA79F5ACu64,
        22 => 0x3EA15F2CDBD92253u64,
        23 => 0x3E915F2CE488B8B9u64,
        24 => 0x3E815F2CE8E083F0u64,
        25 => 0x3E715F2CEB0C698Cu64,
        26 => 0x3E615F2CEC225C5Bu64,
        27 => 0x3E515F2CECAD55C2u64,
        28 => 0x3E415F2CECF2D276u64,
        29 => 0x3E315F2CED1590D0u64,
        30 => 0x3E215F2CED26EFFCu64,
        31 => 0x3E115F2CED2F9F93u64,
        32 => 0x3E015F2CED33F75Eu64,
        33 => 0x3DF15F2CED362344u64,
        34 => 0x3DE15F2CED373937u64,
        35 => 0x3DD15F2CED37C430u64,
        36 => 0x3DC15F2CED3809ADu64,
        37 => 0x3DB15F2CED382C6Bu64,
        38 => 0x3DA15F2CED383DCAu64,
        39 => 0x3D915F2CED38467Au64,
        40 => 0x3D815F2CED384AD2u64,
        41 => 0x3D715F2CED384CFDu64,
        42 => 0x3D615F2CED384E13u64,
        43 => 0x3D515F2CED384E9Eu64,
        44 => 0x3D415F2CED384EE4u64,
        45 => 0x3D315F2CED384F07u64,
        46 => 0x3D215F2CED384F18u64,
        47 => 0x3D115F2CED384F21u64,
        48 => 0x3D015F2CED384F25u64,
        49 => 0x3CF15F2CED384F27u64,
        50 => 0x3CE15F2CED384F28u64,
        51 => 0x3CD15F2CED384F29u64,
        _ => 0x3CC15F2CED384F29u64,
    }
}

fn clone_config_with_tolerance(c: &EncodeConfig, tol: Tolerance) -> (res: EncodeConfig)
    ensures
        res.nodata == c.nodata,
        res.tolerance == tol,
        forall|data: Seq<u8>, dtype: Dtype, shape: Seq<usize>|
            #![trigger audit_encode_shape_domain(data, dtype, shape, res)]
            audit_encode_shape_domain(data, dtype, shape, *c)
                ==> audit_encode_shape_domain(data, dtype, shape, res),
{
    let sc_shape: Option<Vec<usize>> = match &c.subchunk_shape {
        None => None,
        Some(v) => {
            let n = v.len();
            let mut out: Vec<usize> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == v@.len(),
                    out@.len() == i,
                    forall|k: int| #![trigger out@[k]] 0 <= k < i ==> out@[k] == v@[k],
                decreases n - i,
            {
                out.push(v[i]);
                i += 1;
            }
            proof {
                assert(out@ =~= v@);
            }
            Some(out)
        }
    };
    let max_sc_shape: Option<Vec<usize>> = match &c.max_subchunk_shape {
        None => None,
        Some(v) => {
            let n = v.len();
            let mut out: Vec<usize> = Vec::with_capacity(n);
            let mut i: usize = 0;
            while i < n
                invariant
                    0 <= i <= n,
                    n == v@.len(),
                    out@.len() == i,
                    forall|k: int| #![trigger out@[k]] 0 <= k < i ==> out@[k] == v@[k],
                decreases n - i,
            {
                out.push(v[i]);
                i += 1;
            }
            proof {
                assert(out@ =~= v@);
            }
            Some(out)
        }
    };
    let order_strategy: OrderStrategy = match &c.order_strategy {
        OrderStrategy::Fixed(p) => OrderStrategy::Fixed(p.clone_verified()),
        OrderStrategy::GreedyCorr => OrderStrategy::GreedyCorr,
        OrderStrategy::GreedyForward => OrderStrategy::GreedyForward,
        OrderStrategy::Exhaustive => OrderStrategy::Exhaustive,
    };
    EncodeConfig {
        nodata: c.nodata,
        order_strategy,
        subchunk_shape: sc_shape,
        max_subchunk_shape: max_sc_shape,
        subchunk_target_elems: c.subchunk_target_elems,
        order_sample_subchunks: c.order_sample_subchunks,
        tolerance: tol,
        enable_decimal_float: c.enable_decimal_float,
        enable_sign_mag_float: c.enable_sign_mag_float,
        enable_corr_aware_subchunk: c.enable_corr_aware_subchunk,
        enable_rice: c.enable_rice,
        enable_slice_k: c.enable_slice_k,
        enable_sparse_bg: c.enable_sparse_bg,
        dither: c.dither,
        preserve_signed_zero: c.preserve_signed_zero,
        preserve_zero_in_lossy: c.preserve_zero_in_lossy,
        exact_special_bits: c.exact_special_bits,
        num_threads: c.num_threads,
    }
}

/// 7. End-to-end total `Tolerance::LosslessUnsignedZero` sentinel (`preserve_signed_zero = false`):
/// proves using only local `audit_*` predicates that `encode_array` and `decode_array` both succeed,
/// obey the worst-case size bounds, preserve `nodata` and all non-zero bit patterns (`NaN` payloads,
/// `±Inf`, finite values) bit-for-bit, and canonicalize non-`nodata` `±0.0` to exact `+0.0` (`0u64`).
pub(crate) fn audit_e2e_lossless_unsigned_zero(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_elements: usize,
) -> (res: (Vec<u8>, EncodeStats, DecodedArray))
    requires
        audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == Tolerance::LosslessUnsignedZero,
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.0@.len() <= 153 + 5 * (res.1.num_subchunks as nat) + data@.len(),
        res.1.num_subchunks == 1 ==> res.0@.len() <= 154 + data@.len(),
        res.1.num_subchunks == 0 ==> res.0@.len() <= 153,
        res.2.dtype == dtype,
        res.2.shape@ == shape@,
        res.2.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.2.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.2.data@, dtype, i);
                    (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, config.nodata, r0) && !audit_float_is_zero(dtype, r0))
                        ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_zero(dtype, r0))
                        ==> r1 == 0u64)
                    && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0))
                        ==> (
                            audit_float_is_finite(dtype, r1)
                            && audit_float_val_1074(dtype, r1) == audit_float_val_1074(dtype, r0)
                        ))
                })
        }),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
            && ((!audit_is_nodata(dtype, config.nodata, r0) && !audit_float_is_zero(dtype, r0))
                ==> r1 == r0)
            && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_zero(dtype, r0))
                ==> r1 == 0u64)
            && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0))
                ==> (
                    audit_float_is_finite(dtype, r1)
                    && audit_float_val_1074(dtype, r1) == audit_float_val_1074(dtype, r0)
                ))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec.data@, dtype, i * bw);
            assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
            lemma_audit_float_specs_eq(dtype, r0);
            lemma_audit_float_specs_eq(dtype, 0u64);
            if !audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_zero(dtype, r0) {
                assert(r1 == 0u64);
                match dtype {
                    Dtype::F16 => {
                        assert(((0u64 >> 10u32) & 0x1Fu64) == 0u64 && (0u64 & 0x3FFu64) == 0u64)
                            by (bit_vector);
                        assert(((r0 >> 10u32) & 0x1Fu64) == 0u64 && (r0 & 0x3FFu64) == 0u64)
                            by (bit_vector)
                            requires (r0 & 0x7FFFu64) == 0u64;
                    }
                    Dtype::BF16 => {
                        assert(((0u64 >> 7u32) & 0xFFu64) == 0u64 && (0u64 & 0x7Fu64) == 0u64)
                            by (bit_vector);
                        assert(((r0 >> 7u32) & 0xFFu64) == 0u64 && (r0 & 0x7Fu64) == 0u64)
                            by (bit_vector)
                            requires (r0 & 0x7FFFu64) == 0u64;
                    }
                    Dtype::F32 => {
                        assert(((0u64 >> 23u32) & 0xFFu64) == 0u64 && (0u64 & 0x7F_FFFFu64) == 0u64)
                            by (bit_vector);
                        assert(((r0 >> 23u32) & 0xFFu64) == 0u64 && (r0 & 0x7F_FFFFu64) == 0u64)
                            by (bit_vector)
                            requires (r0 & 0x7FFF_FFFFu64) == 0u64;
                    }
                    _ => {
                        assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64
                            && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64)
                            by (bit_vector);
                        assert(((r0 >> 52u32) & 0x7FFu64) == 0u64
                            && (r0 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64)
                            by (bit_vector)
                            requires (r0 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64;
                    }
                }
                assert(0nat * vstd::arithmetic::power2::pow2(1050nat) == 0nat
                    && 0nat * vstd::arithmetic::power2::pow2(941nat) == 0nat
                    && 0nat * vstd::arithmetic::power2::pow2(925nat) == 0nat
                    && 0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat)
                    by (nonlinear_arith);
                assert(audit_float_val_1074(dtype, r0) == 0 && audit_float_val_1074(dtype, 0u64) == 0);
            }
        };
    }
    (enc, stats, dec)
}

/// 8. End-to-end total `Tolerance::RelativeUnsignedZero { keepbits }` sentinel:
/// proves using only local `audit_*` predicates that `nodata`/`NaN`/`±Inf` are bit-exact,
/// non-`nodata` `±0.0` canonicalizes to `+0.0`, and every non-zero finite element satisfies
/// `|x_hat - x| * (2^(keepbits + 1) + 1) <= |x|`.
pub(crate) fn audit_e2e_relative_unsigned_zero(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    keepbits: u32,
    max_elements: usize,
) -> (res: (Vec<u8>, DecodedArray))
    requires
        audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == (Tolerance::RelativeUnsignedZero { keepbits }),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.1.dtype == dtype,
        res.1.shape@ == shape@,
        res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    ((audit_is_nodata(dtype, config.nodata, r0) || !audit_float_is_finite(dtype, r0))
                        ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_zero(dtype, r0))
                        ==> r1 == 0u64)
                    && ((!audit_is_nodata(dtype, config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                        && !audit_float_is_zero(dtype, r0))
                        ==> ({
                            let x0 = audit_float_val_1074(dtype, r0);
                            let x1 = audit_float_val_1074(dtype, r1);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                            audit_float_is_finite(dtype, r1)
                            && !audit_float_is_zero(dtype, r1)
                            && audit_float_neg(dtype, r1) == audit_float_neg(dtype, r0)
                            && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
                        }))
                })
        }),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, _stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
    }
    let dec = decode_array(enc.as_slice(), max_elements).unwrap();
    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            ((audit_is_nodata(dtype, config.nodata, r0) || !audit_float_is_finite(dtype, r0))
                ==> r1 == r0)
            && ((!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_zero(dtype, r0))
                ==> r1 == 0u64)
            && ((!audit_is_nodata(dtype, config.nodata, r0)
                && audit_float_is_finite(dtype, r0)
                && !audit_float_is_zero(dtype, r0))
                ==> ({
                    let x0 = audit_float_val_1074(dtype, r0);
                    let x1 = audit_float_val_1074(dtype, r1);
                    let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                    let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                    audit_float_is_finite(dtype, r1)
                    && !audit_float_is_zero(dtype, r1)
                    && audit_float_neg(dtype, r1) == audit_float_neg(dtype, r0)
                    && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
                }))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec.data@, dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec.data@, dtype, i * bw);
            assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
            lemma_audit_float_specs_eq(dtype, r0);
            lemma_audit_float_specs_eq(dtype, 0u64);
            match dtype {
                Dtype::F16 | Dtype::BF16 => {
                    assert(((0u64 & 0x7FFFu64) == 0u64) && ((0u64 >> 10u32) & 0x1Fu64) == 0u64
                        && ((0u64 >> 7u32) & 0xFFu64) == 0u64)
                        by (bit_vector);
                }
                Dtype::F32 => {
                    assert(((0u64 & 0x7FFF_FFFFu64) == 0u64)
                        && ((0u64 >> 23u32) & 0xFFu64) == 0u64)
                        by (bit_vector);
                }
                _ => {
                    assert(((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64)
                        && ((0u64 >> 52u32) & 0x7FFu64) == 0u64)
                        by (bit_vector);
                }
            }
            if !audit_is_nodata(dtype, config.nodata, r0)
                && audit_float_is_finite(dtype, r0)
                && !audit_float_is_zero(dtype, r0)
            {
                lemma_bitround_rel_implies_audit_1074(dtype, r0, r1, keepbits);
            }
        };
    }
    (enc, dec)
}

/// 9. End-to-end user-parameter relative tolerance sentinel (`Tolerance::relative_max_error` &
/// `Tolerance::relative_db`): proves directly in `audit_float_val_1074` real units that
/// `Tolerance::relative_max_error(max_rel_error)` guarantees `|x_hat - x| <= max_rel_error * |x|`
/// on every finite element, and `Tolerance::relative_db(max_db_error)` selects either lossless
/// coding or `keepbits <= 52` with `audit_rel_db_ceil_bits(keepbits) <= to_bits(max_db_error)`.
pub(crate) fn audit_e2e_relative_max_error_and_db(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    base_config: &EncodeConfig,
    max_rel_error: f64,
    max_db_error: f64,
    max_elements: usize,
) -> (res: (DecodedArray, DecodedArray))
    requires
        audit_is_float(dtype),
        audit_encode_shape_domain(data@, dtype, shape@, *base_config),
        audit_f64_pos_finite(max_rel_error),
        audit_f64_pos_finite(max_db_error),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.0.dtype == dtype && res.0.shape@ == shape@ && res.0.data@.len() == data@.len(),
        res.1.dtype == dtype && res.1.shape@ == shape@ && res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let rel_bits = vstd::float::FloatBitsProperties::to_bits_spec(&max_rel_error);
            let rel_1074 = audit_float_val_1074(Dtype::F64, rel_bits);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat);
            rel_1074 > 0
            && forall|i: int| #![trigger audit_le_elem_u64(res.0.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.0.data@, dtype, i);
                    ((audit_is_nodata(dtype, base_config.nodata, r0)
                        || !audit_float_is_finite(dtype, r0)
                        || audit_float_is_zero(dtype, r0))
                        ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, base_config.nodata, r0)
                        && audit_float_is_finite(dtype, r0))
                        ==> ({
                            let x0 = audit_float_val_1074(dtype, r0);
                            let x1 = audit_float_val_1074(dtype, r1);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                            audit_float_is_finite(dtype, r1)
                            && abs_err * p1074 <= abs_x0 * (rel_1074 as nat)
                        }))
                })
        }),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let db_bits = vstd::float::FloatBitsProperties::to_bits_spec(&max_db_error);
            res.1.data@ == data@
            || exists|p: u32| #![trigger audit_rel_db_ceil_bits(p)]
                p <= 52u32
                && audit_rel_db_ceil_bits(p) <= db_bits
                && audit_float_val_1074(Dtype::F64, audit_rel_db_ceil_bits(p))
                    <= audit_float_val_1074(Dtype::F64, db_bits)
                && (forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                    0 <= i < num_elems ==> ({
                        let r0 = audit_le_elem_u64(data@, dtype, i);
                        let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                        ((audit_is_nodata(dtype, base_config.nodata, r0)
                            || !audit_float_is_finite(dtype, r0)
                            || audit_float_is_zero(dtype, r0))
                            ==> r1 == r0)
                        && ((!audit_is_nodata(dtype, base_config.nodata, r0)
                            && audit_float_is_finite(dtype, r0)
                            && !audit_float_is_zero(dtype, r0))
                            ==> ({
                                let x0 = audit_float_val_1074(dtype, r0);
                                let x1 = audit_float_val_1074(dtype, r1);
                                let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                                let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                                audit_float_is_finite(dtype, r1)
                                && abs_err * (vstd::arithmetic::power2::pow2((p + 1) as nat) + 1) <= abs_x0
                            }))
                    }))
        }),
{
    let tol_rel = Tolerance::relative_max_error(max_rel_error);
    let cfg_rel = clone_config_with_tolerance(base_config, tol_rel);
    proof {
        let _ = audit_encode_shape_domain(data@, dtype, shape@, cfg_rel);
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, cfg_rel);
    }
    let (enc_rel, _) = encode_array(data, dtype, shape, &cfg_rel).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_rel@, num_elems, max_elements);
    }
    let dec_rel = decode_array(enc_rel.as_slice(), max_elements).unwrap();

    let tol_db = Tolerance::relative_db(max_db_error);
    let cfg_db = clone_config_with_tolerance(base_config, tol_db);
    proof {
        let _ = audit_encode_shape_domain(data@, dtype, shape@, cfg_db);
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, cfg_db);
    }
    let (enc_db, _) = encode_array(data, dtype, shape, &cfg_db).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_db@, num_elems, max_elements);
    }
    let dec_db = decode_array(enc_db.as_slice(), max_elements).unwrap();

    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = base_config.nodata.normalize_for_dtype_spec(dtype);
        let rel_bits = vstd::float::FloatBitsProperties::to_bits_spec(&max_rel_error);
        lemma_audit_float_specs_eq(Dtype::F64, rel_bits);
        assert(rel_bits < 0x7ff0_0000_0000_0000u64 && rel_bits > 0u64);
        crate::quant::lemma_f64_pos_bits_monotone(0u64, rel_bits);
        assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64
            && (0u64 & 0x8000_0000_0000_0000u64) == 0u64)
            by (bit_vector);
        assert(0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat) by (nonlinear_arith);
        lemma_audit_float_specs_eq(Dtype::F64, 0u64);
        let rel_1074 = audit_float_val_1074(Dtype::F64, rel_bits);
        assert(rel_1074 > 0);
        let p1074 = vstd::arithmetic::power2::pow2(1074nat);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_rel.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_rel.data@, dtype, i);
            ((audit_is_nodata(dtype, base_config.nodata, r0)
                || !audit_float_is_finite(dtype, r0)
                || audit_float_is_zero(dtype, r0))
                ==> r1 == r0)
            && ((!audit_is_nodata(dtype, base_config.nodata, r0)
                && audit_float_is_finite(dtype, r0))
                ==> ({
                    let x0 = audit_float_val_1074(dtype, r0);
                    let x1 = audit_float_val_1074(dtype, r1);
                    let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                    let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                    audit_float_is_finite(dtype, r1)
                    && abs_err * p1074 <= abs_x0 * (rel_1074 as nat)
                }))
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec_rel.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_rel.data@, dtype, i);
            match tol_rel {
                Tolerance::Lossless => {
                    assert(dec_rel.data@ == data@);
                    assert(r1 == r0);
                    if !audit_is_nodata(dtype, base_config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                    {
                        let x0 = audit_float_val_1074(dtype, r0);
                        let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                        assert(0nat * p1074 <= abs_x0 * (rel_1074 as nat)) by (nonlinear_arith)
                            requires rel_1074 > 0;
                    }
                }
                Tolerance::Relative { keepbits } => {
                    let _ = crate::dtype::le_bytes_to_u64_spec(dec_rel.data@, dtype, i * bw);
                    assert(nd.is_nodata_raw_spec(dtype, r0)
                        == audit_is_nodata(dtype, base_config.nodata, r0));
                    lemma_audit_float_specs_eq(dtype, r0);
                    if !audit_is_nodata(dtype, base_config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                    {
                        if audit_float_is_zero(dtype, r0) {
                            assert(r1 == r0);
                            let x0 = audit_float_val_1074(dtype, r0);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            assert(0nat * p1074 <= abs_x0 * (rel_1074 as nat)) by (nonlinear_arith)
                                requires rel_1074 > 0;
                        } else {
                            lemma_bitround_rel_implies_audit_1074(dtype, r0, r1, keepbits);
                            let x0 = audit_float_val_1074(dtype, r0);
                            let x1 = audit_float_val_1074(dtype, r1);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                            let denom: nat = vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1;
                            let r_nat: nat = rel_1074 as nat;
                            assert(abs_err * p1074 <= abs_x0 * r_nat) by (nonlinear_arith)
                                requires p1074 <= r_nat * denom,
                                         abs_err * denom <= abs_x0,
                                         r_nat >= 1, denom >= 1;
                        }
                    }
                }
                _ => {}
            }
        };

        let db_bits = vstd::float::FloatBitsProperties::to_bits_spec(&max_db_error);
        lemma_audit_float_specs_eq(Dtype::F64, db_bits);
        match tol_db {
            Tolerance::Lossless => {
                assert(dec_db.data@ == data@);
            }
            Tolerance::Relative { keepbits } => {
                reveal(crate::quant::rel_db_ceil_f64_bits_spec);
                assert(audit_rel_db_ceil_bits(keepbits) == crate::quant::rel_db_ceil_f64_bits_spec(keepbits));
                lemma_audit_float_specs_eq(Dtype::F64, audit_rel_db_ceil_bits(keepbits));
                assert forall|i: int| #![trigger audit_le_elem_u64(dec_db.data@, dtype, i)]
                    0 <= i < num_elems
                implies ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(dec_db.data@, dtype, i);
                    ((audit_is_nodata(dtype, base_config.nodata, r0)
                        || !audit_float_is_finite(dtype, r0)
                        || audit_float_is_zero(dtype, r0))
                        ==> r1 == r0)
                    && ((!audit_is_nodata(dtype, base_config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                        && !audit_float_is_zero(dtype, r0))
                        ==> ({
                            let x0 = audit_float_val_1074(dtype, r0);
                            let x1 = audit_float_val_1074(dtype, r1);
                            let abs_x0: nat = if x0 >= 0 { x0 as nat } else { (-x0) as nat };
                            let abs_err: nat = if x1 >= x0 { (x1 - x0) as nat } else { (x0 - x1) as nat };
                            audit_float_is_finite(dtype, r1)
                            && abs_err * (vstd::arithmetic::power2::pow2((keepbits + 1) as nat) + 1) <= abs_x0
                        }))
                }) by {
                    assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                        requires 0 <= i < num_elems, bw >= 1;
                    lemma_audit_le_elem_props(data@, dtype, i);
                    lemma_audit_le_elem_props(dec_db.data@, dtype, i);
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(dec_db.data@, dtype, i);
                    let _ = crate::dtype::le_bytes_to_u64_spec(dec_db.data@, dtype, i * bw);
                    assert(nd.is_nodata_raw_spec(dtype, r0)
                        == audit_is_nodata(dtype, base_config.nodata, r0));
                    lemma_audit_float_specs_eq(dtype, r0);
                    if !audit_is_nodata(dtype, base_config.nodata, r0)
                        && audit_float_is_finite(dtype, r0)
                        && !audit_float_is_zero(dtype, r0)
                    {
                        lemma_bitround_rel_implies_audit_1074(dtype, r0, r1, keepbits);
                    }
                };
                let _ = audit_rel_db_ceil_bits(keepbits);
            }
            _ => {}
        }
    }
    (dec_rel, dec_db)
}

/// 10. End-to-end user-parameter physical / noise-floor tolerance sentinel
/// (`Tolerance::from_cf_physical_error` & `Tolerance::from_noise_sigma` across ALL 12 dtypes):
/// proves in exact real arithmetic (`audit_int_val` and `audit_float_val_1074`) with ZERO rounding
/// slack that `|x_hat - x| * |scale_factor| <= phys_max_error` and
/// `2 * |x_hat - x| <= sigma * step_over_sigma`!
pub(crate) fn audit_e2e_cf_physical_and_noise_sigma(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    base_config: &EncodeConfig,
    phys_max_error: f64,
    scale_factor: f64,
    sigma: f64,
    step_over_sigma: f64,
    max_elements: usize,
) -> (res: (DecodedArray, DecodedArray))
    requires
        audit_encode_shape_domain(data@, dtype, shape@, *base_config),
        audit_f64_nonneg_finite(phys_max_error),
        audit_f64_nonzero_finite(scale_factor),
        audit_f64_nonneg_finite(sigma),
        audit_f64_nonneg_finite(step_over_sigma),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.0.dtype == dtype && res.0.shape@ == shape@ && res.0.data@.len() == data@.len(),
        res.1.dtype == dtype && res.1.shape@ == shape@ && res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let p_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&phys_max_error);
            let s_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&scale_factor);
            let phys_1074 = audit_float_val_1074(Dtype::F64, p_abs);
            let scale_1074 = audit_float_val_1074(Dtype::F64, s_abs);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.0.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.0.data@, dtype, i);
                    if !audit_is_float(dtype) {
                        let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                            abs_diff * scale_1074 <= phys_1074
                            && (r0 == 0u64 ==> r1 == 0u64)
                        ))
                    } else {
                        let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                        && (audit_float_is_finite(dtype, r0) ==> (
                            audit_float_is_finite(dtype, r1)
                            && abs_diff * scale_1074 <= phys_1074 * p1074
                        ))
                    }
                })
        }),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let sig_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&sigma);
            let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
            let sig_1074 = audit_float_val_1074(Dtype::F64, sig_abs);
            let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    if !audit_is_float(dtype) {
                        let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                            (2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074
                            && (r0 == 0u64 ==> r1 == 0u64)
                        ))
                    } else {
                        let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                        && (audit_float_is_finite(dtype, r0) ==> (
                            audit_float_is_finite(dtype, r1)
                            && 2 * abs_diff * p1074 <= sig_1074 * fac_1074
                        ))
                    }
                })
        }),
{
    let tol_cf = Tolerance::from_cf_physical_error(phys_max_error, scale_factor);
    let cfg_cf = clone_config_with_tolerance(base_config, tol_cf);
    proof {
        let _ = audit_encode_shape_domain(data@, dtype, shape@, cfg_cf);
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, cfg_cf);
    }
    let (enc_cf, _) = encode_array(data, dtype, shape, &cfg_cf).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_cf@, num_elems, max_elements);
    }
    let dec_cf = decode_array(enc_cf.as_slice(), max_elements).unwrap();

    let tol_ns = Tolerance::from_noise_sigma(sigma, step_over_sigma);
    let cfg_ns = clone_config_with_tolerance(base_config, tol_ns);
    proof {
        let _ = audit_encode_shape_domain(data@, dtype, shape@, cfg_ns);
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, cfg_ns);
    }
    let (enc_ns, _) = encode_array(data, dtype, shape, &cfg_ns).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_ns@, num_elems, max_elements);
    }
    let dec_ns = decode_array(enc_ns.as_slice(), max_elements).unwrap();

    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = base_config.nodata.normalize_for_dtype_spec(dtype);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;

        let p_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&phys_max_error);
        let s_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&scale_factor);
        lemma_audit_float_specs_eq(Dtype::F64, p_abs);
        lemma_audit_float_specs_eq(Dtype::F64, s_abs);
        let phys_1074 = audit_float_val_1074(Dtype::F64, p_abs);
        let scale_1074 = audit_float_val_1074(Dtype::F64, s_abs);
        assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64 && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64
            && (0u64 & 0x8000_0000_0000_0000u64) == 0u64)
            by (bit_vector);
        assert(0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat) by (nonlinear_arith);
        lemma_audit_float_specs_eq(Dtype::F64, 0u64);
        crate::quant::lemma_f64_pos_bits_monotone(0u64, s_abs);
        assert(scale_1074 > 0);
        let cf_err: f64 = match tol_cf {
            Tolerance::Absolute { max_error } => max_error,
            _ => phys_max_error,
        };
        let cf_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&cf_err);
        lemma_audit_float_specs_eq(Dtype::F64, cf_abs);
        let cf_1074 = audit_float_val_1074(Dtype::F64, cf_abs);
        assert(cf_1074 * scale_1074 <= phys_1074 * p1074);

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_cf.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_cf.data@, dtype, i);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                    abs_diff * scale_1074 <= phys_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && abs_diff * scale_1074 <= phys_1074 * p1074
                ))
            }
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec_cf.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_cf.data@, dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_cf.data@, dtype, i * bw);
            assert(nd.is_nodata_raw_spec(dtype, r0)
                == audit_is_nodata(dtype, base_config.nodata, r0));
            if !audit_is_float(dtype) {
                lemma_audit_int_val_eq(dtype, r0);
                lemma_audit_int_val_eq(dtype, r1);
                let step = crate::quant::int_step_from_f64_bits_spec(cf_abs, dtype);
                let half_step: int = (step / 2) as int;
                if !audit_is_nodata(dtype, base_config.nodata, r0) {
                    let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= half_step);
                    assert((abs_diff * scale_1074) * p1074 <= phys_1074 * p1074)
                        by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= half_step,
                                 half_step * p1074 <= cf_1074,
                                 cf_1074 * scale_1074 <= phys_1074 * p1074,
                                 scale_1074 > 0, p1074 >= 1;
                    assert(abs_diff * scale_1074 <= phys_1074) by (nonlinear_arith)
                        requires (abs_diff * scale_1074) * p1074 <= phys_1074 * p1074,
                                 p1074 >= 1;
                }
            } else {
                lemma_audit_float_specs_eq(dtype, r0);
                lemma_audit_float_specs_eq(dtype, r1);
                if audit_float_is_finite(dtype, r0) {
                    let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= cf_1074);
                    assert(abs_diff * scale_1074 <= phys_1074 * p1074) by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= cf_1074,
                                 cf_1074 * scale_1074 <= phys_1074 * p1074,
                                 scale_1074 > 0;
                }
            }
        };

        let sig_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&sigma);
        let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
        lemma_audit_float_specs_eq(Dtype::F64, sig_abs);
        lemma_audit_float_specs_eq(Dtype::F64, fac_abs);
        let sig_1074 = audit_float_val_1074(Dtype::F64, sig_abs);
        let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);
        let ns_err: f64 = match tol_ns {
            Tolerance::Absolute { max_error } => max_error,
            _ => sigma,
        };
        let ns_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&ns_err);
        lemma_audit_float_specs_eq(Dtype::F64, ns_abs);
        let ns_1074 = audit_float_val_1074(Dtype::F64, ns_abs);
        assert(2 * ns_1074 * p1074 <= sig_1074 * fac_1074);

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_ns.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_ns.data@, dtype, i);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                    (2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && 2 * abs_diff * p1074 <= sig_1074 * fac_1074
                ))
            }
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec_ns.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_ns.data@, dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_ns.data@, dtype, i * bw);
            assert(nd.is_nodata_raw_spec(dtype, r0)
                == audit_is_nodata(dtype, base_config.nodata, r0));
            if !audit_is_float(dtype) {
                lemma_audit_int_val_eq(dtype, r0);
                lemma_audit_int_val_eq(dtype, r1);
                let step = crate::quant::int_step_from_f64_bits_spec(ns_abs, dtype);
                let half_step: int = (step / 2) as int;
                if !audit_is_nodata(dtype, base_config.nodata, r0) {
                    let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= half_step);
                    assert((2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074)
                        by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= half_step,
                                 half_step * p1074 <= ns_1074,
                                 2 * ns_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            } else {
                lemma_audit_float_specs_eq(dtype, r0);
                lemma_audit_float_specs_eq(dtype, r1);
                if audit_float_is_finite(dtype, r0) {
                    let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= ns_1074);
                    assert(2 * abs_diff * p1074 <= sig_1074 * fac_1074) by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= ns_1074,
                                 2 * ns_1074 * p1074 <= sig_1074 * fac_1074,
                                 p1074 >= 1;
                }
            }
        };
    }
    (dec_cf, dec_ns)
}

/// 12. End-to-end Zarr `scale_offset` physical-error sentinel
/// (`Tolerance::from_scale_offset_error` across ALL 12 dtypes):
/// proves in exact real arithmetic (`audit_int_val` and `audit_float_val_1074`) with ZERO rounding
/// slack that `|x_hat - x| <= phys_max_error * |scale|` (i.e. `|x_hat - x| / |scale| <= phys_max_error`
/// under `out = (in - offset) * scale` and `in = out / scale + offset`).
pub(crate) fn audit_e2e_scale_offset(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    base_config: &EncodeConfig,
    phys_max_error: f64,
    scale: f64,
    max_elements: usize,
) -> (res: DecodedArray)
    requires
        audit_encode_shape_domain(data@, dtype, shape@, *base_config),
        audit_f64_nonneg_finite(phys_max_error),
        audit_f64_nonzero_finite(scale),
        audit_shape_prod(shape@) <= max_elements as nat,
    ensures
        res.dtype == dtype && res.shape@ == shape@ && res.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let p_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&phys_max_error);
            let s_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&scale);
            let phys_1074 = audit_float_val_1074(Dtype::F64, p_abs);
            let scale_1074 = audit_float_val_1074(Dtype::F64, s_abs);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.data@, dtype, i);
                    if !audit_is_float(dtype) {
                        let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                            (abs_diff * p1074) * p1074 <= phys_1074 * scale_1074
                            && (r0 == 0u64 ==> r1 == 0u64)
                        ))
                    } else {
                        let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                        && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                        && (audit_float_is_finite(dtype, r0) ==> (
                            audit_float_is_finite(dtype, r1)
                            && abs_diff * p1074 <= phys_1074 * scale_1074
                        ))
                    }
                })
        }),
{
    let tol_so = Tolerance::from_scale_offset_error(phys_max_error, scale);
    let cfg_so = clone_config_with_tolerance(base_config, tol_so);
    proof {
        let _ = audit_encode_shape_domain(data@, dtype, shape@, cfg_so);
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, cfg_so);
    }
    let (enc_so, _) = encode_array(data, dtype, shape, &cfg_so).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_so@, num_elems, max_elements);
    }
    let dec_so = decode_array(enc_so.as_slice(), max_elements).unwrap();

    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = base_config.nodata.normalize_for_dtype_spec(dtype);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;

        let p_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&phys_max_error);
        let s_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&scale);
        lemma_audit_float_specs_eq(Dtype::F64, p_abs);
        lemma_audit_float_specs_eq(Dtype::F64, s_abs);
        let phys_1074 = audit_float_val_1074(Dtype::F64, p_abs);
        let scale_1074 = audit_float_val_1074(Dtype::F64, s_abs);
        let so_err: f64 = match tol_so {
            Tolerance::Absolute { max_error } => max_error,
            _ => phys_max_error,
        };
        let so_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&so_err);
        lemma_audit_float_specs_eq(Dtype::F64, so_abs);
        let so_1074 = audit_float_val_1074(Dtype::F64, so_abs);
        assert(so_1074 * p1074 <= phys_1074 * scale_1074);

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_so.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_so.data@, dtype, i);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, base_config.nodata, r0) ==> (
                    (abs_diff * p1074) * p1074 <= phys_1074 * scale_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, base_config.nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && abs_diff * p1074 <= phys_1074 * scale_1074
                ))
            }
        }) by {
            assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith)
                requires 0 <= i < num_elems, bw >= 1;
            lemma_audit_le_elem_props(data@, dtype, i);
            lemma_audit_le_elem_props(dec_so.data@, dtype, i);
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_so.data@, dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_so.data@, dtype, i * bw);
            assert(nd.is_nodata_raw_spec(dtype, r0)
                == audit_is_nodata(dtype, base_config.nodata, r0));
            if !audit_is_float(dtype) {
                lemma_audit_int_val_eq(dtype, r0);
                lemma_audit_int_val_eq(dtype, r1);
                let step = crate::quant::int_step_from_f64_bits_spec(so_abs, dtype);
                let half_step: int = (step / 2) as int;
                if !audit_is_nodata(dtype, base_config.nodata, r0) {
                    let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= half_step);
                    assert((abs_diff * p1074) * p1074 <= phys_1074 * scale_1074)
                        by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= half_step,
                                 half_step * p1074 <= so_1074,
                                 so_1074 * p1074 <= phys_1074 * scale_1074,
                                 p1074 >= 1;
                }
            } else {
                lemma_audit_float_specs_eq(dtype, r0);
                lemma_audit_float_specs_eq(dtype, r1);
                if audit_float_is_finite(dtype, r0) {
                    let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                    let abs_diff: int = if diff >= 0 { diff } else { -diff };
                    assert(0 <= abs_diff && abs_diff <= so_1074);
                    assert(abs_diff * p1074 <= phys_1074 * scale_1074) by (nonlinear_arith)
                        requires 0 <= abs_diff && abs_diff <= so_1074,
                                 so_1074 * p1074 <= phys_1074 * scale_1074,
                                 p1074 >= 1;
                }
            }
        };
    }
    dec_so
}

pub open spec fn audit_flat_to_coord(q: nat, shape: Seq<usize>) -> Seq<usize>
    decreases shape.len(),
{
    if shape.len() == 0 {
        Seq::empty()
    } else {
        let last = shape.last() as nat;
        audit_flat_to_coord(q / last, shape.drop_last()).push((q % last) as usize)
    }
}

pub open spec fn audit_box_global_coord(
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    q: int,
) -> Seq<usize> {
    let bc = audit_flat_to_coord(q as nat, box_shape);
    Seq::new(box_shape.len(), |d: int| ((box_start[d] as nat) + (bc[d] as nat)) as usize)
}

proof fn lemma_audit_flat_to_coord_eq(q: nat, shape: Seq<usize>)
    requires
        forall|d: int| #![trigger shape[d]] 0 <= d < shape.len() ==> shape[d] >= 1,
    ensures
        audit_flat_to_coord(q, shape).len() == shape.len(),
        forall|d: int| #![trigger audit_flat_to_coord(q, shape)[d]] 0 <= d < shape.len() ==>
            audit_flat_to_coord(q, shape)[d] as nat == crate::order::coord_at(q, shape, d),
    decreases shape.len(),
{
    let n = shape.len();
    if n > 0 {
        let last = shape.last() as nat;
        let _ = shape[(n - 1) as int];
        assert(last >= 1);
        let pre = shape.drop_last();
        assert forall|d: int| #![trigger pre[d]] 0 <= d < pre.len() implies pre[d] >= 1 by {
            assert(pre[d] == shape[d]);
        };
        lemma_audit_flat_to_coord_eq(q / last, pre);
        let fc = audit_flat_to_coord(q, shape);
        assert(fc.len() == n);
        assert forall|d: int| #![trigger fc[d]] 0 <= d < n implies
            fc[d] as nat == crate::order::coord_at(q, shape, d)
        by {
            if d == (n - 1) as int {
                assert(crate::order::shape_suffix_prod(shape, n as int) == 1nat);
                assert(q / 1nat == q);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(q as int, last as int);
                assert(q % last < last);
                assert(fc[d] == ((q % last) as usize));
            } else {
                let pre_fc = audit_flat_to_coord(q / last, pre);
                assert(fc[d] == pre_fc[d]);
                lemma_suffix_prod_drop_last(shape, d + 1);
                crate::order::lemma_suffix_prod_pos(pre, d + 1);
                let s_pre = crate::order::shape_suffix_prod(pre, d + 1);
                vstd::arithmetic::div_mod::lemma_div_denominator(q as int, last as int, s_pre as int);
                assert((q / last) / s_pre == q / (last * s_pre));
                assert(last * s_pre == s_pre * last) by (nonlinear_arith);
                assert(pre[d] == shape[d]);
            }
        };
    }
}

proof fn lemma_audit_box_partial_gather_bridge(
    prefix: Seq<u8>,
    encoded: Seq<u8>,
    max_elements: usize,
    dir: ChunkDirectory,
    plan: BoxPartialDecodePlan,
    box_start: Seq<usize>,
    box_shape: Seq<usize>,
    fetched_slice: Seq<&[u8]>,
    gather_res: Result<Vec<u8>, LpcodecError>,
    dtype: Dtype,
    shape: Seq<usize>,
    full_bytes: Seq<u8>,
)
    requires
        prefix.len() <= encoded.len(),
        encoded.subrange(0, prefix.len() as int) =~= prefix,
        crate::decoder::parse_chunk_header_prefix_spec(prefix, max_elements) == Some(dir.to_spec()),
        dir.wf_spec(),
        crate::decoder::spec_decode_array(encoded, max_elements) == Some((dtype, shape, full_bytes)),
        crate::decoder::box_plan_matches_spec(plan, dir, box_start, box_shape),
        fetched_slice.len() == plan.tile_ids_spec().len(),
        forall|slot: int| #![trigger fetched_slice[slot]] 0 <= slot < fetched_slice.len() ==>
            fetched_slice[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                encoded,
                dir.to_spec(),
                plan.tile_ids_spec()[slot] as nat,
            ),
        match gather_res {
            Ok(out) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                crate::decoder::box_plan_geom_wf_spec(plan, dir)
                && out@.len() == plan.num_elems_spec() * dir.dtype_spec().byte_width_spec()
                && fetched_slice.len() == plan.tile_ids_spec().len()
                && plan.tile_clipped_shapes_spec().len() == plan.tile_ids_spec().len()
                && (forall|q: int|
                    #![trigger crate::decoder::elem_u64_at_spec(out@, dir.dtype_spec(), q)]
                    #![trigger crate::tile_proof::box_elem_slot_and_loc_spec(
                        dir.shape_spec(),
                        plan.box_start_spec(),
                        plan.box_shape_spec(),
                        plan.tc_lo_spec(),
                        plan.sub_grid_spec(),
                        dir.clamped_sc_spec(),
                        q,
                    )]
                    0 <= q < plan.num_elems_spec() ==> ({
                        let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                            dir.shape_spec(),
                            plan.box_start_spec(),
                            plan.box_shape_spec(),
                            plan.tc_lo_spec(),
                            plan.sub_grid_spec(),
                            dir.clamped_sc_spec(),
                            q,
                        );
                        (slot as int) < fetched_slice.len()
                        && ({
                            let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                                fetched_slice[slot as int]@,
                                plan.tile_clipped_shapes_spec()[slot as int],
                                dir.plan_spec().perm_spec(),
                                dir.plan_spec().groups_spec(),
                                dir.dtype_spec(),
                                dir.nodata_spec(),
                                def_nd,
                            ).unwrap();
                            (loc as int) < tile_raw.len()
                            && crate::decoder::elem_u64_at_spec(out@, dir.dtype_spec(), q)
                                == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                        })
                    }))
            }
            Err(_) => {
                let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
                !crate::decoder::box_plan_geom_wf_spec(plan, dir)
                || fetched_slice.len() != plan.tile_ids_spec().len()
                || plan.tile_clipped_shapes_spec().len() != plan.tile_ids_spec().len()
                || (exists|slot: int| #![trigger fetched_slice[slot]]
                    0 <= slot < fetched_slice.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none())
            }
        },
    ensures
        gather_res.is_ok(),
        ({
            let out = gather_res.unwrap()@;
            let num_box = audit_shape_prod(box_shape);
            plan.num_elems_spec() as nat == num_box
            && out.len() == num_box * audit_byte_width(dtype)
            && (forall|q: int|
                #![trigger audit_le_elem_u64(out, dtype, q)]
                #![trigger audit_box_global_coord(box_start, box_shape, q)]
                0 <= q < num_box ==> ({
                    let coord_q = audit_box_global_coord(box_start, box_shape, q);
                    let g_q = audit_coord_to_flat(coord_q, shape);
                    g_q < audit_shape_prod(shape)
                    && audit_le_elem_u64(out, dtype, q)
                        == audit_le_elem_u64(full_bytes, dtype, g_q as int)
                }))
        }),
{
    let fetched_seqs = Seq::new(fetched_slice.len(), |slot: int| fetched_slice[slot]@);
    assert forall|slot: int| #![trigger fetched_seqs[slot]] 0 <= slot < fetched_seqs.len() implies (
        fetched_seqs[slot] == fetched_slice[slot]@
        && fetched_seqs[slot] =~= crate::decoder::dir_tile_slice_spec(
            encoded,
            dir.to_spec(),
            plan.tile_ids_spec()[slot] as nat,
        )
    ) by {
        let _ = fetched_slice[slot];
    };
    let def_nd = crate::lp_encode::default_nodata_bits_spec(dir.dtype_spec(), dir.nodata_spec());
    match gather_res {
        Ok(out_v) => {
            assert forall|q: int|
                #![trigger crate::decoder::elem_u64_at_spec(out_v@, dir.dtype_spec(), q)]
                #![trigger crate::tile_proof::box_elem_slot_and_loc_spec(
                    dir.shape_spec(),
                    plan.box_start_spec(),
                    plan.box_shape_spec(),
                    plan.tc_lo_spec(),
                    plan.sub_grid_spec(),
                    dir.clamped_sc_spec(),
                    q,
                )]
                0 <= q < plan.num_elems_spec()
            implies ({
                let (slot, loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                    dir.shape_spec(),
                    plan.box_start_spec(),
                    plan.box_shape_spec(),
                    plan.tc_lo_spec(),
                    plan.sub_grid_spec(),
                    dir.clamped_sc_spec(),
                    q,
                );
                (slot as int) < fetched_seqs.len()
                && ({
                    let tile_raw = crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_seqs[slot as int],
                        plan.tile_clipped_shapes_spec()[slot as int],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).unwrap();
                    (loc as int) < tile_raw.len()
                    && crate::decoder::elem_u64_at_spec(out_v@, dir.dtype_spec(), q)
                        == (tile_raw[loc as int] & dir.dtype_spec().width_mask_spec())
                })
            }) by {
                let (slot, _loc) = crate::tile_proof::box_elem_slot_and_loc_spec(
                    dir.shape_spec(),
                    plan.box_start_spec(),
                    plan.box_shape_spec(),
                    plan.tc_lo_spec(),
                    plan.sub_grid_spec(),
                    dir.clamped_sc_spec(),
                    q,
                );
                let _ = fetched_slice[slot as int];
                let _ = fetched_seqs[slot as int];
            };
        }
        Err(_) => {
            if exists|slot: int| #![trigger fetched_slice[slot]]
                0 <= slot < fetched_slice.len()
                && slot < plan.tile_clipped_shapes_spec().len()
                && crate::lp_decode::spec_decode_one_subchunk_seq(
                    fetched_slice[slot]@,
                    plan.tile_clipped_shapes_spec()[slot],
                    dir.plan_spec().perm_spec(),
                    dir.plan_spec().groups_spec(),
                    dir.dtype_spec(),
                    dir.nodata_spec(),
                    def_nd,
                ).is_none()
            {
                let slot = choose|slot: int| #![trigger fetched_slice[slot]]
                    0 <= slot < fetched_slice.len()
                    && slot < plan.tile_clipped_shapes_spec().len()
                    && crate::lp_decode::spec_decode_one_subchunk_seq(
                        fetched_slice[slot]@,
                        plan.tile_clipped_shapes_spec()[slot],
                        dir.plan_spec().perm_spec(),
                        dir.plan_spec().groups_spec(),
                        dir.dtype_spec(),
                        dir.nodata_spec(),
                        def_nd,
                    ).is_none();
                let _ = fetched_seqs[slot];
            }
        }
    }
    crate::decoder::lemma_box_partial_decode_matches_full_decode(
        prefix,
        encoded,
        max_elements,
        dir,
        plan,
        box_start,
        box_shape,
        fetched_seqs,
        gather_res,
        dtype,
        shape,
        full_bytes,
    );
    let out = gather_res.unwrap()@;
    let ndim = shape.len() as int;
    let bw = audit_byte_width(dtype) as int;
    reveal(crate::decoder::spec_decode_array);
    crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix, encoded, max_elements);
    reveal(crate::decoder::box_plan_geom_wf_spec);
    assert(dtype == dir.dtype_spec());
    assert(shape =~= dir.shape_spec());
    assert(box_shape.len() == ndim);
    assert(shape.subrange(0, ndim) =~= shape);
    lemma_audit_shape_prod_eq(shape, ndim);
    assert(box_shape.subrange(0, ndim) =~= box_shape);
    lemma_audit_shape_prod_eq(box_shape, ndim);
    crate::order::lemma_shape_prod_eq_suffix_prod(box_shape);
    let num_box = audit_shape_prod(box_shape);
    assert(plan.num_elems_spec() as nat == num_box);
    assert(dir.num_elems_spec() as nat == audit_shape_prod(shape));
    assert(dtype.byte_width_spec() as nat == audit_byte_width(dtype));
    assert(out.len() == num_box * audit_byte_width(dtype));
    assert(full_bytes.len() == (audit_shape_prod(shape) as int) * bw);

    if num_box == 0 {
        return;
    }

    assert forall|d: int| #![trigger box_shape[d]] 0 <= d < ndim implies box_shape[d] >= 1 by {
        if ndim >= 1 {
            let _ = dir.shape_spec()[d];
            assert(shape[d] == dir.shape_spec()[d]);
        }
    };
    assert forall|q: int|
        #![trigger audit_le_elem_u64(out, dtype, q)]
        #![trigger audit_box_global_coord(box_start, box_shape, q)]
        0 <= q < num_box
    implies ({
        let coord_q = audit_box_global_coord(box_start, box_shape, q);
        let g_q = audit_coord_to_flat(coord_q, shape);
        g_q < audit_shape_prod(shape)
        && audit_le_elem_u64(out, dtype, q)
            == audit_le_elem_u64(full_bytes, dtype, g_q as int)
    }) by {
        let qn = q as nat;
        lemma_audit_flat_to_coord_eq(qn, box_shape);
        let coord_q = audit_box_global_coord(box_start, box_shape, q);
        let spec_cq = crate::tile_proof::box_global_coord_spec(box_start, box_shape, qn);
        assert forall|d: int| #![trigger shape[d]] 0 <= d < ndim implies (
            coord_q[d] == spec_cq[d]
            && shape[d] >= 1
            && coord_q[d] < shape[d]
        ) by {
            let _ = audit_flat_to_coord(qn, box_shape)[d];
            let _ = box_shape[d];
            crate::order::lemma_suffix_prod_pos(box_shape, d + 1);
            let bc = crate::order::coord_at(qn, box_shape, d);
            assert(bc < box_shape[d] as nat);
            let _ = box_start[d];
            assert((box_start[d] as nat) + bc < shape[d] as nat) by (nonlinear_arith)
                requires
                    bc < box_shape[d] as nat,
                    (box_start[d] as nat) + (box_shape[d] as nat) <= shape[d] as nat;
        };
        assert(coord_q =~= spec_cq);
        lemma_audit_coord_to_flat_eq(coord_q, shape);
        let cn = Seq::new(ndim as nat, |d: int| coord_q[d] as nat);
        assert forall|d: int| 0 <= d < ndim implies shape[d] >= 1 && cn[d] < shape[d] as nat by {
            let _ = shape[d];
        };
        crate::order::lemma_mixed_radix_decode(cn, shape, 0);
        crate::order::lemma_shape_prod_eq_suffix_prod(shape);
        let g_q = audit_coord_to_flat(coord_q, shape);
        assert(g_q < audit_shape_prod(shape));
        let _ = crate::decoder::elem_u64_at_spec(out, dtype, q);
        assert((q + 1) * bw <= (num_box as int) * bw) by (nonlinear_arith)
            requires 0 <= q < num_box as int, bw >= 1;
        let ne = audit_shape_prod(shape) as int;
        assert(((g_q as int) + 1) * bw <= ne * bw) by (nonlinear_arith)
            requires 0 <= (g_q as int) < ne, bw >= 1;
        lemma_audit_le_elem_props(out, dtype, q);
        lemma_audit_le_elem_props(full_bytes, dtype, g_q as int);
    };
}

/// 11. End-to-end verified axis-aligned box (`ArraySubset`) partial-decode sentinel:
/// Given any prefix of a valid encoded chunk and ANY in-bounds, layout-valid axis-aligned box
/// `[box_start[d] .. box_start[d] + box_shape[d])`, `plan_box_partial_decode`, slicing `encoded`
/// strictly at `plan.tile_byte_ranges()`, and `gather_box_partial_decode_with_threads` ALL succeed
/// unconditionally (`.unwrap()` with zero `Option` / `Err` escape hatches) and recover elements
/// bit-for-bit identical to indexing `decode_array` at `audit_box_global_coord`!
pub(crate) fn audit_e2e_box_partial_decode(
    prefix: &[u8],
    encoded: &[u8],
    max_elements: usize,
    box_start: &[usize],
    box_shape: &[usize],
    num_threads: usize,
) -> (res: (DecodedArray, BoxPartialDecodePlan, Vec<u8>))
    requires
        prefix@.len() <= encoded@.len(),
        encoded@.subrange(0, prefix@.len() as int) =~= prefix@,
        crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).is_some(),
        crate::decoder::spec_decode_array(encoded@, max_elements).is_some(),
        audit_shape_prod(box_shape@) <= ((isize::MAX as usize) / 24) as nat,
        ({
            let shape = crate::decoder::spec_decode_array(encoded@, max_elements).unwrap().1;
            box_start@.len() == shape.len()
            && box_shape@.len() == shape.len()
            && (audit_shape_prod(box_shape@) > 0 ==> audit_shape_prod(shape) > 0)
            && (forall|d: int| #![trigger box_start@[d]] 0 <= d < shape.len() ==>
                (box_start@[d] as nat) + (box_shape@[d] as nat) <= shape[d] as nat)
        }),
    ensures
        ({
            let (full, plan, out) = res;
            let num_box = audit_shape_prod(box_shape@);
            plan.num_elems_spec() as nat == num_box
            && out@.len() == num_box * audit_byte_width(full.dtype)
            && (forall|q: int|
                #![trigger audit_le_elem_u64(out@, full.dtype, q)]
                #![trigger audit_box_global_coord(box_start@, box_shape@, q)]
                0 <= q < num_box ==> ({
                    let coord_q = audit_box_global_coord(box_start@, box_shape@, q);
                    let g_q = audit_coord_to_flat(coord_q, full.shape@);
                    g_q < audit_shape_prod(full.shape@)
                    && audit_le_elem_u64(out@, full.dtype, q)
                        == audit_le_elem_u64(full.data@, full.dtype, g_q as int)
                }))
        }),
{
    let full = decode_array(encoded, max_elements).unwrap();
    let dir = parse_chunk_directory_prefix(prefix, max_elements).unwrap();
    proof {
        reveal(crate::decoder::spec_decode_array);
        reveal(crate::decoder::parse_chunk_header_spec);
        reveal(crate::decoder::parse_chunk_meta_spec);
        crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix@, encoded@, max_elements);
        let bb = crate::bitstream::bytes_bits(encoded@);
        crate::bitstream::lemma_bytes_bits(encoded@);
        crate::bitstream::lemma_wbits_bound(bb, 68, 4);
        vstd::arithmetic::power2::lemma2_to64();
        assert(dir.shape_spec() =~= full.shape@);
        assert(dir.shape_spec().len() <= 15);
        assert(full.shape@.subrange(0, full.shape@.len() as int) =~= full.shape@);
        lemma_audit_shape_prod_eq(full.shape@, full.shape@.len() as int);
        assert(box_shape@.subrange(0, box_shape@.len() as int) =~= box_shape@);
        lemma_audit_shape_prod_eq(box_shape@, box_shape@.len() as int);
        crate::order::lemma_shape_prod_eq_suffix_prod(box_shape@);
        assert(dir.num_elems_spec() as nat == audit_shape_prod(full.shape@));
        if dir.num_elems_spec() == 0 {
            assert(0nat * (dir.dtype_spec().byte_width_spec() as nat) == 0nat) by (nonlinear_arith);
        }
    }
    let plan = plan_box_partial_decode(&dir, box_start, box_shape).unwrap();
    let _total_b = plan.total_bytes();
    let ranges = plan.tile_byte_ranges();
    let n_tiles = ranges.len();
    let enc_len = encoded.len();
    let mut fetched: Vec<&[u8]> = Vec::with_capacity(n_tiles);
    let mut i: usize = 0;
    while i < n_tiles
        invariant
            0 <= i <= n_tiles,
            enc_len == encoded@.len(),
            n_tiles == plan.tile_byte_ranges_spec().len(),
            n_tiles == plan.tile_ids_spec().len(),
            ranges@ == plan.tile_byte_ranges_spec(),
            fetched@.len() == i,
            dir.to_spec() == crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).unwrap(),
            dir.wf_spec(),
            prefix@.len() <= encoded@.len(),
            encoded@.subrange(0, prefix@.len() as int) =~= prefix@,
            crate::decoder::parse_chunk_header_prefix_spec(prefix@, max_elements).is_some(),
            crate::decoder::parse_chunk_header_spec(encoded@, max_elements).is_some(),
            crate::decoder::box_plan_matches_spec(plan, dir, box_start@, box_shape@),
            forall|slot: int| #![trigger fetched@[slot]] 0 <= slot < i ==>
                fetched@[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                    encoded@,
                    dir.to_spec(),
                    plan.tile_ids_spec()[slot] as nat,
                ),
        decreases n_tiles - i,
    {
        let br = ranges[i];
        let ghost tid = plan.tile_ids_spec()[i as int] as nat;
        proof {
            crate::decoder::lemma_prefix_dir_agrees_with_full_chunk(prefix@, encoded@, max_elements);
            let fdir = crate::decoder::parse_chunk_header_spec(encoded@, max_elements).unwrap();
            let pdir = dir.to_spec();
            let _ = plan.tile_ids_spec()[i as int];
            assert(tid < fdir.sc_lens.len());
            assert(br == crate::decoder::dir_tile_byte_range_spec(pdir, tid));
            assert(crate::decoder::dir_tile_slice_spec(encoded@, pdir, tid)
                =~= crate::decoder::dir_tile_slice_spec(encoded@, fdir, tid));
            if br.1.is_none() {
                assert(br.0 as nat == fdir.data_offset as nat);
                assert(fdir.data_offset <= encoded@.len());
            } else {
                let off_n = (fdir.data_offset as nat) + crate::decoder::seq_usize_prefix_sum(fdir.sc_lens, tid as int);
                let len_n = fdir.sc_lens[tid as int] as nat;
                assert(off_n + len_n <= enc_len as nat) by {
                    crate::decoder::lemma_prefix_sum_elem_le_total(fdir.sc_lens, tid as int);
                    crate::decoder::lemma_full_dir_total_le_encoded(encoded@, max_elements);
                };
                assert(pdir.sc_lens.len() > 1);
                assert(pdir.sc_lens =~= fdir.sc_lens);
                assert(off_n <= usize::MAX as nat && len_n <= usize::MAX as nat);
                assert(off_n <= u64::MAX as nat && len_n <= u64::MAX as nat);
                assert(br.0 as nat == off_n && br.1.unwrap() as nat == len_n);
                assert((br.0 as usize as nat) == off_n && (br.1.unwrap() as usize as nat) == len_n);
            }
        }
        let off = br.0 as usize;
        let sl: &[u8] = match br.1 {
            Some(len_u64) => {
                let end = off + (len_u64 as usize);
                &encoded[off..end]
            }
            None => &encoded[off..],
        };
        let ghost pre_f = fetched@;
        fetched.push(sl);
        proof {
            assert forall|slot: int| #![trigger fetched@[slot]] 0 <= slot < (i + 1) implies
                fetched@[slot]@ =~= crate::decoder::dir_tile_slice_spec(
                    encoded@,
                    dir.to_spec(),
                    plan.tile_ids_spec()[slot] as nat,
                )
            by {
                if slot < i as int {
                    let _ = pre_f[slot];
                    assert(fetched@[slot] == pre_f[slot]);
                }
            };
        }
        i += 1;
    }

    let gather_res = gather_box_partial_decode_with_threads(&dir, &plan, fetched.as_slice(), num_threads);
    proof {
        lemma_audit_box_partial_gather_bridge(
            prefix@,
            encoded@,
            max_elements,
            dir,
            plan,
            box_start@,
            box_shape@,
            fetched@,
            gather_res,
            full.dtype,
            full.shape@,
            full.data@,
        );
    }
    let out = gather_res.unwrap();
    (full, plan, out)
}

pub open spec fn audit_f64_bits_nonneg_finite(bits: u64) -> bool {
    let abs_b = bits & 0x7FFF_FFFF_FFFF_FFFFu64;
    let neg = (bits >> 63u32) != 0u64;
    abs_b < 0x7ff0_0000_0000_0000u64 && (!neg || abs_b == 0u64)
}

pub open spec fn audit_elem_needs_tol(dtype: Dtype, nodata: NodataValue, raw: u64) -> bool {
    !audit_is_nodata(dtype, nodata, raw)
        && (!audit_is_float(dtype) || audit_float_is_finite(dtype, raw))
}

pub open spec fn audit_padded_shape(map_shape: Seq<usize>, ndim: nat) -> Seq<usize> {
    let pad: int = (ndim as int) - (map_shape.len() as int);
    Seq::new(ndim, |d: int| if d < pad { 1usize } else { map_shape[d - pad] })
}

pub open spec fn audit_broadcast_compatible(map_shape: Seq<usize>, shape: Seq<usize>) -> bool {
    let ps = audit_padded_shape(map_shape, shape.len());
    map_shape.len() <= shape.len()
        && forall|d: int| #![trigger ps[d]] 0 <= d < shape.len() ==> (ps[d] == shape[d] || ps[d] == 1usize)
}

pub open spec fn audit_broadcast_flat_idx(map_shape: Seq<usize>, shape: Seq<usize>, g: int) -> int {
    let ps = audit_padded_shape(map_shape, shape.len());
    let gc = audit_flat_to_coord(g as nat, shape);
    let bc = Seq::new(shape.len(), |d: int| if ps[d] == 1usize { 0usize } else { gc[d] });
    audit_coord_to_flat(bc, ps) as int
}

proof fn lemma_audit_broadcast_flat_idx_eq(map_shape: Seq<usize>, shape: Seq<usize>, g: int)
    requires
        audit_broadcast_compatible(map_shape, shape),
        audit_shape_prod(shape) > 0,
        0 <= g < audit_shape_prod(shape) as int,
    ensures
        audit_broadcast_flat_idx(map_shape, shape, g)
            == crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, g as nat) as int,
        0 <= audit_broadcast_flat_idx(map_shape, shape, g) < audit_shape_prod(map_shape) as int,
{
    let ndim = shape.len();
    assert(shape.subrange(0, ndim as int) =~= shape);
    lemma_audit_shape_prod_eq(shape, ndim as int);
    crate::decoder::lemma_shape_prod_nonzero_all_pos_pub(shape, ndim as int);
    assert(map_shape.subrange(0, map_shape.len() as int) =~= map_shape);
    lemma_audit_shape_prod_eq(map_shape, map_shape.len() as int);
    let ps = audit_padded_shape(map_shape, ndim);
    assert(ps =~= crate::tile_proof::padded_map_shape_spec(map_shape, ndim));
    assert(crate::tile_proof::broadcast_shape_compatible_spec(map_shape, shape));
    lemma_audit_flat_to_coord_eq(g as nat, shape);
    let gc = audit_flat_to_coord(g as nat, shape);
    let bc = Seq::new(ndim, |d: int| if ps[d] == 1usize { 0usize } else { gc[d] });
    let bc_nat = crate::tile_proof::broadcast_coord_spec(map_shape, shape, g as nat);
    assert forall|d: int| #![trigger bc[d]] 0 <= d < ndim implies bc[d] as nat == bc_nat[d] by {
        let _ = gc[d];
        let _ = ps[d];
    };
    lemma_audit_coord_to_flat_eq(bc, ps);
    let pstrides = Seq::new(ndim, |d: int| crate::order::shape_suffix_prod(ps, d + 1));
    assert(Seq::new(ndim, |d: int| bc[d] as nat) =~= bc_nat);
    assert(crate::decoder::coord_to_flat_spec(bc, ps) == crate::order::dot_from(bc_nat, pstrides, 0));
    crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(map_shape, shape, g as nat);
}

proof fn lemma_audit_hetero_map_valid_bridge(
    data: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    config: EncodeConfig,
    map_f64_le: Seq<u8>,
    map_shape: Seq<usize>,
)
    requires
        audit_encode_shape_domain(data, dtype, shape, config),
        audit_broadcast_compatible(map_shape, shape),
        audit_shape_prod(map_shape) <= ((isize::MAX as usize) / 8) as nat,
        map_f64_le.len() == audit_shape_prod(map_shape) * 8,
        forall|i: int| #![trigger audit_le_elem_u64(data, dtype, i)]
            0 <= i < audit_shape_prod(shape) as int ==> (
                audit_elem_needs_tol(dtype, config.nodata, audit_le_elem_u64(data, dtype, i))
                    ==> audit_f64_bits_nonneg_finite(
                        audit_le_elem_u64(
                            map_f64_le,
                            Dtype::F64,
                            audit_broadcast_flat_idx(map_shape, shape, i),
                        ),
                    )
            ),
    ensures
        crate::nd::valid_heteroscedastic_encode_input(data, dtype, shape, config, map_f64_le, map_shape),
        crate::dtype::shape_prod_spec(map_shape, map_shape.len() as int) <= ((isize::MAX as usize) / 8) as nat,
{
    lemma_audit_domain_implies_valid_encode_input(data, dtype, shape, config);
    let num_elems = audit_shape_prod(shape) as int;
    let map_elems = audit_shape_prod(map_shape) as int;
    assert(map_shape.subrange(0, map_shape.len() as int) =~= map_shape);
    lemma_audit_shape_prod_eq(map_shape, map_shape.len() as int);
    assert(audit_padded_shape(map_shape, shape.len())
        =~= crate::tile_proof::padded_map_shape_spec(map_shape, shape.len()));
    assert(usize::MAX >= 0xffff_ffffusize);
    assert((isize::MAX as usize) / 8 <= usize::MAX / 8);
    let bw = audit_byte_width(dtype) as int;
    let nd = config.nodata.normalize_for_dtype_spec(dtype);
    assert forall|g: int|
        #![trigger crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw)]
        0 <= g < num_elems
            && crate::quant::raw_elem_needs_abs_tol_spec(
                dtype,
                nd,
                crate::dtype::le_bytes_to_u64_spec(data, dtype, g * bw),
            )
    implies crate::quant::f64_bits_nonneg_finite_spec(
        crate::dtype::le_bytes_to_u64_spec(
            map_f64_le,
            Dtype::F64,
            (crate::tile_proof::broadcast_flat_idx_spec(map_shape, shape, g as nat) as int) * 8,
        ),
    ) by {
        lemma_audit_broadcast_flat_idx_eq(map_shape, shape, g);
        let bi = audit_broadcast_flat_idx(map_shape, shape, g);
        assert((g + 1) * bw <= num_elems * bw) by (nonlinear_arith) requires 0 <= g < num_elems, bw >= 1;
        assert((bi + 1) * 8 <= map_elems * 8) by (nonlinear_arith) requires 0 <= bi < map_elems;
        lemma_audit_le_elem_props(data, dtype, g);
        lemma_audit_le_elem_props(map_f64_le, Dtype::F64, bi);
        let r0 = audit_le_elem_u64(data, dtype, g);
        assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, config.nodata, r0));
        if audit_is_float(dtype) {
            lemma_audit_float_specs_eq(dtype, r0);
        }
    };
}

proof fn lemma_audit_hetero_dec_elem_bridge(
    data: Seq<u8>,
    dec_bytes: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    nodata: NodataValue,
    max_error_f64_le: Seq<u8>,
    error_shape: Seq<usize>,
    i: int,
)
    requires
        audit_shape_prod(shape) > 0,
        0 <= i < audit_shape_prod(shape) as int,
        data.len() == audit_shape_prod(shape) * audit_byte_width(dtype),
        dec_bytes.len() == data.len(),
        audit_broadcast_compatible(error_shape, shape),
        max_error_f64_le.len() == audit_shape_prod(error_shape) * 8,
        crate::quant::hetero_abs_elem_ok(
            dtype,
            nodata.normalize_for_dtype_spec(dtype),
            crate::dtype::le_bytes_to_u64_spec(data, dtype, i * (dtype.byte_width_spec() as int)),
            crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * (dtype.byte_width_spec() as int)),
            crate::dtype::le_bytes_to_u64_spec(
                max_error_f64_le,
                Dtype::F64,
                (crate::tile_proof::broadcast_flat_idx_spec(error_shape, shape, i as nat) as int) * 8,
            ),
        ),
    ensures
        ({
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            let r0 = audit_le_elem_u64(data, dtype, i);
            let r1 = audit_le_elem_u64(dec_bytes, dtype, i);
            let bi = audit_broadcast_flat_idx(error_shape, shape, i);
            let eb = audit_le_elem_u64(max_error_f64_le, Dtype::F64, bi);
            let err_1074 = audit_float_val_1074(Dtype::F64, eb & 0x7FFF_FFFF_FFFF_FFFFu64);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, nodata, r0) ==> (
                    abs_diff * p1074 <= err_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && abs_diff <= err_1074
                ))
            }
        }),
{
    let num_elems = audit_shape_prod(shape) as int;
    let err_elems = audit_shape_prod(error_shape) as int;
    let bw = audit_byte_width(dtype) as int;
    let nd = nodata.normalize_for_dtype_spec(dtype);
    vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
    let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
    lemma_audit_broadcast_flat_idx_eq(error_shape, shape, i);
    let bi = audit_broadcast_flat_idx(error_shape, shape, i);
    assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith) requires 0 <= i < num_elems, bw >= 1;
    assert((bi + 1) * 8 <= err_elems * 8) by (nonlinear_arith) requires 0 <= bi < err_elems;
    lemma_audit_le_elem_props(data, dtype, i);
    lemma_audit_le_elem_props(dec_bytes, dtype, i);
    lemma_audit_le_elem_props(max_error_f64_le, Dtype::F64, bi);
    let r0 = audit_le_elem_u64(data, dtype, i);
    let r1 = audit_le_elem_u64(dec_bytes, dtype, i);
    let eb = audit_le_elem_u64(max_error_f64_le, Dtype::F64, bi);
    let clean = eb & 0x7FFF_FFFF_FFFF_FFFFu64;
    assert((clean & 0xFFFF_FFFF_FFFF_FFFFu64) == clean) by (bit_vector);
    lemma_audit_float_specs_eq(Dtype::F64, clean);
    assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, nodata, r0));
    if !audit_is_float(dtype) {
        lemma_audit_int_val_eq(dtype, r0);
        lemma_audit_int_val_eq(dtype, r1);
        if !audit_is_nodata(dtype, nodata, r0) {
            let step = crate::quant::int_step_from_f64_bits_spec(clean, dtype);
            let half_step: int = (step / 2u64) as int;
            let err_1074 = audit_float_val_1074(Dtype::F64, clean);
            let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
            let abs_diff: int = if diff >= 0 { diff } else { -diff };
            assert(0 <= abs_diff && abs_diff <= half_step);
            assert(abs_diff * p1074 <= err_1074) by (nonlinear_arith)
                requires 0 <= abs_diff && abs_diff <= half_step,
                         half_step * p1074 <= err_1074,
                         p1074 >= 1;
        }
    } else {
        lemma_audit_float_specs_eq(dtype, r0);
        lemma_audit_float_specs_eq(dtype, r1);
    }
}

proof fn lemma_audit_sigma_dec_elem_bridge(
    data: Seq<u8>,
    dec_bytes: Seq<u8>,
    dtype: Dtype,
    shape: Seq<usize>,
    nodata: NodataValue,
    sigma_f64_le: Seq<u8>,
    sigma_shape: Seq<usize>,
    step_over_sigma: f64,
    i: int,
)
    requires
        audit_shape_prod(shape) > 0,
        0 <= i < audit_shape_prod(shape) as int,
        data.len() == audit_shape_prod(shape) * audit_byte_width(dtype),
        dec_bytes.len() == data.len(),
        audit_broadcast_compatible(sigma_shape, shape),
        sigma_f64_le.len() == audit_shape_prod(sigma_shape) * 8,
        audit_f64_nonneg_finite(step_over_sigma),
        ({
            let bw = dtype.byte_width_spec() as int;
            let nd = nodata.normalize_for_dtype_spec(dtype);
            let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            let r0 = crate::dtype::le_bytes_to_u64_spec(data, dtype, i * bw);
            let r1 = crate::dtype::le_bytes_to_u64_spec(dec_bytes, dtype, i * bw);
            let sb = crate::dtype::le_bytes_to_u64_spec(
                sigma_f64_le,
                Dtype::F64,
                (crate::tile_proof::broadcast_flat_idx_spec(sigma_shape, shape, i as nat) as int) * 8,
            );
            let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
            (r1 & dtype.width_mask_spec()) == r1
            && if dtype.is_float_spec() {
                ((nd.is_nodata_raw_spec(dtype, r0) || !crate::quant::float_is_finite_spec(dtype, r0)) ==> r1 == r0)
                && ((!nd.is_nodata_raw_spec(dtype, r0) && crate::quant::float_is_finite_spec(dtype, r0)) ==> ({
                    let diff = crate::quant::float_scaled_int_spec(dtype, r1)
                        - crate::quant::float_scaled_int_spec(dtype, r0);
                    crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && crate::quant::float_is_finite_spec(dtype, r1)
                    && -(sig_1074 * fac_1074) <= 2 * diff * p1074
                    && 2 * diff * p1074 <= sig_1074 * fac_1074
                }))
            } else {
                (nd.is_nodata_raw_spec(dtype, r0) ==> r1 == r0)
                && (!nd.is_nodata_raw_spec(dtype, r0) ==> ({
                    let diff = crate::quant::int_raw_math_val_spec(dtype, r1)
                        - crate::quant::int_raw_math_val_spec(dtype, r0);
                    crate::quant::f64_bits_nonneg_finite_spec(sb)
                    && (r0 == 0u64 ==> r1 == 0u64)
                    && -(sig_1074 * fac_1074) <= (2 * diff * p1074) * p1074
                    && (2 * diff * p1074) * p1074 <= sig_1074 * fac_1074
                }))
            }
        }),
    ensures
        ({
            let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
            let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            let r0 = audit_le_elem_u64(data, dtype, i);
            let r1 = audit_le_elem_u64(dec_bytes, dtype, i);
            let bi = audit_broadcast_flat_idx(sigma_shape, shape, i);
            let sb = audit_le_elem_u64(sigma_f64_le, Dtype::F64, bi);
            let sig_1074 = audit_float_val_1074(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, nodata, r0) ==> (
                    (2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && 2 * abs_diff * p1074 <= sig_1074 * fac_1074
                ))
            }
        }),
{
    let num_elems = audit_shape_prod(shape) as int;
    let sig_elems = audit_shape_prod(sigma_shape) as int;
    let bw = audit_byte_width(dtype) as int;
    let nd = nodata.normalize_for_dtype_spec(dtype);
    vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
    let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
    let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
    lemma_audit_float_specs_eq(Dtype::F64, fac_abs);
    let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);
    lemma_audit_broadcast_flat_idx_eq(sigma_shape, shape, i);
    let bi = audit_broadcast_flat_idx(sigma_shape, shape, i);
    assert((i + 1) * bw <= num_elems * bw) by (nonlinear_arith) requires 0 <= i < num_elems, bw >= 1;
    assert((bi + 1) * 8 <= sig_elems * 8) by (nonlinear_arith) requires 0 <= bi < sig_elems;
    lemma_audit_le_elem_props(data, dtype, i);
    lemma_audit_le_elem_props(dec_bytes, dtype, i);
    lemma_audit_le_elem_props(sigma_f64_le, Dtype::F64, bi);
    let r0 = audit_le_elem_u64(data, dtype, i);
    let r1 = audit_le_elem_u64(dec_bytes, dtype, i);
    let sb = audit_le_elem_u64(sigma_f64_le, Dtype::F64, bi);
    let clean = sb & 0x7FFF_FFFF_FFFF_FFFFu64;
    assert((clean & 0xFFFF_FFFF_FFFF_FFFFu64) == clean) by (bit_vector);
    lemma_audit_float_specs_eq(Dtype::F64, clean);
    assert(nd.is_nodata_raw_spec(dtype, r0) == audit_is_nodata(dtype, nodata, r0));
    if !audit_is_float(dtype) {
        lemma_audit_int_val_eq(dtype, r0);
        lemma_audit_int_val_eq(dtype, r1);
        if !audit_is_nodata(dtype, nodata, r0) {
            let sig_1074 = audit_float_val_1074(Dtype::F64, clean);
            let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
            let abs_diff: int = if diff >= 0 { diff } else { -diff };
            let bound = sig_1074 * fac_1074;
            assert(-bound <= (2 * diff * p1074) * p1074 && (2 * diff * p1074) * p1074 <= bound);
            assert((2 * abs_diff * p1074) * p1074 <= bound) by (nonlinear_arith)
                requires (abs_diff == diff || abs_diff == -diff),
                         -bound <= (2 * diff * p1074) * p1074,
                         (2 * diff * p1074) * p1074 <= bound;
        }
    } else {
        lemma_audit_float_specs_eq(dtype, r0);
        lemma_audit_float_specs_eq(dtype, r1);
        if !audit_is_nodata(dtype, nodata, r0) && audit_float_is_finite(dtype, r0) {
            let sig_1074 = audit_float_val_1074(Dtype::F64, clean);
            let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
            let abs_diff: int = if diff >= 0 { diff } else { -diff };
            let bound = sig_1074 * fac_1074;
            assert(-bound <= 2 * diff * p1074 && 2 * diff * p1074 <= bound);
            assert(2 * abs_diff * p1074 <= bound) by (nonlinear_arith)
                requires (abs_diff == diff || abs_diff == -diff),
                         -bound <= 2 * diff * p1074,
                         2 * diff * p1074 <= bound;
        }
    }
}

/// **SENTINEL 13 (`audit_e2e_heteroscedastic_and_sigma_map`)**:
/// End-to-end independent theorem verifying both NumPy-broadcastable [`encode_array_heteroscedastic`]
/// and [`encode_array_noise_sigma_map`] composed with [`decode_array`] across all 12 integer and
/// floating-point dtypes (including `NaN` uncertainty/error entries at masked `nodata` or
/// non-finite float positions, and arbitrary right-aligned stride-0 broadcast shapes).
pub(crate) fn audit_e2e_heteroscedastic_and_sigma_map(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    max_error_f64_le: &[u8],
    error_shape: &[usize],
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
    max_elements: usize,
) -> (res: (DecodedArray, DecodedArray))
    requires
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        audit_f64_nonneg_finite(step_over_sigma),
        audit_shape_prod(shape@) <= max_elements as nat,
        audit_broadcast_compatible(error_shape@, shape@),
        audit_broadcast_compatible(sigma_shape@, shape@),
        audit_shape_prod(error_shape@) <= ((isize::MAX as usize) / 8) as nat,
        audit_shape_prod(sigma_shape@) <= ((isize::MAX as usize) / 8) as nat,
        max_error_f64_le@.len() == audit_shape_prod(error_shape@) * 8,
        sigma_f64_le@.len() == audit_shape_prod(sigma_shape@) * 8,
        forall|i: int| #![trigger audit_le_elem_u64(data@, dtype, i)]
            0 <= i < audit_shape_prod(shape@) as int ==> (
                audit_elem_needs_tol(dtype, config.nodata, audit_le_elem_u64(data@, dtype, i))
                    ==> audit_f64_bits_nonneg_finite(
                        audit_le_elem_u64(
                            max_error_f64_le@,
                            Dtype::F64,
                            audit_broadcast_flat_idx(error_shape@, shape@, i),
                        ),
                    )
            ),
        forall|i: int| #![trigger audit_le_elem_u64(data@, dtype, i)]
            0 <= i < audit_shape_prod(shape@) as int ==> (
                audit_elem_needs_tol(dtype, config.nodata, audit_le_elem_u64(data@, dtype, i))
                    ==> audit_f64_bits_nonneg_finite(
                        audit_le_elem_u64(
                            sigma_f64_le@,
                            Dtype::F64,
                            audit_broadcast_flat_idx(sigma_shape@, shape@, i),
                        ),
                    )
            ),
    ensures
        res.0.dtype == dtype && res.0.shape@ == shape@ && res.0.data@.len() == data@.len(),
        res.1.dtype == dtype && res.1.shape@ == shape@ && res.1.data@.len() == data@.len(),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.0.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.0.data@, dtype, i);
                    let bi = audit_broadcast_flat_idx(error_shape@, shape@, i);
                    let eb = audit_le_elem_u64(max_error_f64_le@, Dtype::F64, bi);
                    let err_1074 = audit_float_val_1074(Dtype::F64, eb & 0x7FFF_FFFF_FFFF_FFFFu64);
                    if !audit_is_float(dtype) {
                        let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                            abs_diff * p1074 <= err_1074
                            && (r0 == 0u64 ==> r1 == 0u64)
                        ))
                    } else {
                        let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                        && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                            audit_float_is_finite(dtype, r1)
                            && abs_diff <= err_1074
                        ))
                    }
                })
        }),
        ({
            let num_elems = audit_shape_prod(shape@) as int;
            let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
            let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);
            let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, dtype, i);
                    let bi = audit_broadcast_flat_idx(sigma_shape@, shape@, i);
                    let sb = audit_le_elem_u64(sigma_f64_le@, Dtype::F64, bi);
                    let sig_1074 = audit_float_val_1074(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
                    if !audit_is_float(dtype) {
                        let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                            (2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074
                            && (r0 == 0u64 ==> r1 == 0u64)
                        ))
                    } else {
                        let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                        let abs_diff: int = if diff >= 0 { diff } else { -diff };
                        (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                        && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                        && (!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                            audit_float_is_finite(dtype, r1)
                            && 2 * abs_diff * p1074 <= sig_1074 * fac_1074
                        ))
                    }
                })
        }),
{
    proof {
        lemma_audit_hetero_map_valid_bridge(
            data@, dtype, shape@, *config, max_error_f64_le@, error_shape@,
        );
        lemma_audit_hetero_map_valid_bridge(
            data@, dtype, shape@, *config, sigma_f64_le@, sigma_shape@,
        );
    }

    let (enc_het, _) =
        encode_array_heteroscedastic(data, dtype, shape, config, max_error_f64_le, error_shape).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
        lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_het@, num_elems, max_elements);
    }
    let dec_het = decode_array(enc_het.as_slice(), max_elements).unwrap();

    let (enc_sig, _) = encode_array_noise_sigma_map(
        data, dtype, shape, config, sigma_f64_le, sigma_shape, step_over_sigma,
    ).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
        lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_sig@, num_elems, max_elements);
    }
    let dec_sig = decode_array(enc_sig.as_slice(), max_elements).unwrap();

    proof {
        let num_elems = audit_shape_prod(shape@) as int;
        let sig_elems = audit_shape_prod(sigma_shape@) as int;
        let bw = audit_byte_width(dtype) as int;
        let nd = config.nodata.normalize_for_dtype_spec(dtype);
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        let p1074: int = vstd::arithmetic::power2::pow2(1074nat) as int;
        let fac_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
        lemma_audit_float_specs_eq(Dtype::F64, fac_abs);
        let fac_1074 = audit_float_val_1074(Dtype::F64, fac_abs);

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_het.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_het.data@, dtype, i);
            let bi = audit_broadcast_flat_idx(error_shape@, shape@, i);
            let eb = audit_le_elem_u64(max_error_f64_le@, Dtype::F64, bi);
            let err_1074 = audit_float_val_1074(Dtype::F64, eb & 0x7FFF_FFFF_FFFF_FFFFu64);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                    abs_diff * p1074 <= err_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && abs_diff <= err_1074
                ))
            }
        }) by {
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_het.data@, dtype, i * bw);
            lemma_audit_hetero_dec_elem_bridge(
                data@, dec_het.data@, dtype, shape@, config.nodata, max_error_f64_le@, error_shape@, i,
            );
        };

        assert forall|i: int| #![trigger audit_le_elem_u64(dec_sig.data@, dtype, i)]
            0 <= i < num_elems
        implies ({
            let r0 = audit_le_elem_u64(data@, dtype, i);
            let r1 = audit_le_elem_u64(dec_sig.data@, dtype, i);
            let bi = audit_broadcast_flat_idx(sigma_shape@, shape@, i);
            let sb = audit_le_elem_u64(sigma_f64_le@, Dtype::F64, bi);
            let sig_1074 = audit_float_val_1074(Dtype::F64, sb & 0x7FFF_FFFF_FFFF_FFFFu64);
            if !audit_is_float(dtype) {
                let diff = audit_int_val(dtype, r1) - audit_int_val(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, config.nodata, r0) ==> (
                    (2 * abs_diff * p1074) * p1074 <= sig_1074 * fac_1074
                    && (r0 == 0u64 ==> r1 == 0u64)
                ))
            } else {
                let diff = audit_float_val_1074(dtype, r1) - audit_float_val_1074(dtype, r0);
                let abs_diff: int = if diff >= 0 { diff } else { -diff };
                (audit_is_nodata(dtype, config.nodata, r0) ==> r1 == r0)
                && (!audit_float_is_finite(dtype, r0) ==> r1 == r0)
                && (!audit_is_nodata(dtype, config.nodata, r0) && audit_float_is_finite(dtype, r0) ==> (
                    audit_float_is_finite(dtype, r1)
                    && 2 * abs_diff * p1074 <= sig_1074 * fac_1074
                ))
            }
        }) by {
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_sig.data@, dtype, i * bw);
            lemma_audit_sigma_dec_elem_bridge(
                data@,
                dec_sig.data@,
                dtype,
                shape@,
                config.nodata,
                sigma_f64_le@,
                sigma_shape@,
                step_over_sigma,
                i,
            );
        };
    }

    (dec_het, dec_sig)
}

/// 14. End-to-end zero-additional-error recompression sentinel (`reencode_preserving_dither`):
/// proves using ONLY public APIs (`decode_array`, `EncodeConfig::with_effort`, and
/// `reencode_preserving_dither`) with `.unwrap()` on EVERY call that:
/// 1. For ANY valid `LPCodec1` chunk (lossless, `0xA6` dithered, or heteroscedastic) with
///    `orig_bytes.len() < u32::MAX`, `reencode_preserving_dither` with `EncodeConfig::with_effort(effort)`
///    succeeds unconditionally (`unwrap()`) and `decode_array` (`unwrap()`) recovers the EXACT
///    original `(dtype, shape, data)` bit-for-bit (`re_dec.data@ == orig_dec.data@`, `0` additional error)!
/// 2. For ANY caller `EncodeConfig` (`any_cfg`, including explicit `Tolerance` or `LPCodec-Micro`
///    sub-chunk merging), whenever `reencode_preserving_dither` returns `Ok`, `decode_array` (`unwrap()`)
///    is guaranteed to succeed and recover `dec_any.data@ == orig_dec.data@` (`0` additional error)!
pub(crate) fn audit_e2e_reencode_zero_additional_error(
    encoded: &[u8],
    max_elements: usize,
    effort: Effort,
    any_cfg: &EncodeConfig,
) -> (res: (DecodedArray, Vec<u8>, EncodeStats, DecodedArray, Option<DecodedArray>))
    requires
        crate::decoder::spec_decode_array(encoded@, max_elements).is_some(),
        ({
            let (_dt, shape_seq, orig_bytes) =
                crate::decoder::spec_decode_array(encoded@, max_elements).unwrap();
            orig_bytes.len() <= (usize::MAX / 16) as nat
                && orig_bytes.len() < u32::MAX as nat
                && 153 + 5 * audit_shape_prod(shape_seq) + orig_bytes.len() <= (usize::MAX / 8) as nat
        }),
    ensures
        ({
            let (orig_dec, _reencoded, _re_stats, re_dec, opt_any_dec) = res;
            re_dec.dtype == orig_dec.dtype
            && re_dec.shape@ == orig_dec.shape@
            && re_dec.data@ == orig_dec.data@
            && (forall|i: int| #![trigger audit_le_elem_u64(re_dec.data@, orig_dec.dtype, i)]
                0 <= i < audit_shape_prod(orig_dec.shape@) as int ==>
                    audit_le_elem_u64(re_dec.data@, orig_dec.dtype, i)
                        == audit_le_elem_u64(orig_dec.data@, orig_dec.dtype, i))
            && match opt_any_dec {
                Some(dec_any) => {
                    dec_any.dtype == orig_dec.dtype
                    && dec_any.shape@ == orig_dec.shape@
                    && dec_any.data@ == orig_dec.data@
                }
                None => true,
            }
        }),
{
    let orig_dec = decode_array(encoded, max_elements).unwrap();
    let re_cfg = EncodeConfig::with_effort(effort);
    proof {
        crate::decoder::lemma_spec_decode_array_props(encoded@, max_elements);
        assert(orig_dec.shape@.subrange(0, orig_dec.shape@.len() as int) =~= orig_dec.shape@);
        lemma_audit_shape_prod_eq(orig_dec.shape@, orig_dec.shape@.len() as int);
    }
    let (reencoded, re_stats) = reencode_preserving_dither(encoded, max_elements, &re_cfg).unwrap();
    proof {
        crate::decoder::lemma_spec_decode_array_props(encoded@, max_elements);
        let ne_n = crate::dtype::shape_prod_spec(orig_dec.shape@, orig_dec.shape@.len() as int);
        assert(ne_n <= max_elements as nat);
    }
    let re_dec = decode_array(reencoded.as_slice(), max_elements).unwrap();

    let opt_any_dec: Option<DecodedArray> = match reencode_preserving_dither(encoded, max_elements, any_cfg) {
        Ok((re_any, _)) => {
            proof {
                crate::decoder::lemma_spec_decode_array_props(encoded@, max_elements);
                let ne_n = crate::dtype::shape_prod_spec(orig_dec.shape@, orig_dec.shape@.len() as int);
                assert(ne_n <= max_elements as nat);
            }
            let dec_any = decode_array(re_any.as_slice(), max_elements).unwrap();
            Some(dec_any)
        }
        Err(_) => None,
    };

    (orig_dec, reencoded, re_stats, re_dec, opt_any_dec)
}

/// 15. End-to-end reader-side `out_dtype` narrowing/widening & single-tile streaming sentinel:
/// proves using ONLY public APIs (`encode_array`, `decode_array_as`, `decode_array_as_with_threads`,
/// `parse_chunk_directory`, `ChunkDirectory::tile_meta`, `ChunkDirectory::decode_tile_le`,
/// `ChunkDirectory::decode_tile_as_le`, and `cast_raw_element`) with `.unwrap()` on EVERY call that:
/// 1. `decode_array_as` and `decode_array_as_with_threads(..., num_threads, out_spec)` both succeed
///    unconditionally and produce **100% byte-for-bit identical** output across all thread counts
///    (including `RoundingMode::Stochastic`)!
/// 2. When `src` and `dst` are float dtypes and `!out_spec.nodata_to_nan`:
///    - `NaN -> NaN` (`audit_float_is_nan`);
///    - `±Inf -> ±Inf`;
///    - Under `out_spec.saturate_overflow || matches!(out_spec.rounding, RoundingMode::Truncate)`,
///      every finite source element decodes to a strictly finite `out_dtype` element (`audit_float_is_finite`).
/// 3. For any non-empty chunk (`audit_shape_prod(shape@) > 0`), `parse_chunk_directory`,
///    `dir.tile_meta(0)`, `dir.decode_tile_le`, and `dir.decode_tile_as_le` all succeed unconditionally!
pub(crate) fn audit_e2e_decode_as_and_tile_decode(
    data: &[u8],
    dtype: Dtype,
    shape: &[usize],
    config: &EncodeConfig,
    out_spec: DecodeOutputSpec,
    max_elements: usize,
    num_threads: usize,
) -> (res: (DecodedArray, DecodedArray, Vec<u8>, Vec<u8>))
    requires
        audit_encode_shape_domain(data@, dtype, shape@, *config),
        config.tolerance == Tolerance::Lossless,
        !(audit_is_float(dtype) && !audit_is_float(out_spec.out_dtype)),
        audit_shape_prod(shape@) <= max_elements as nat,
        audit_shape_prod(shape@) * audit_byte_width(out_spec.out_dtype) <= isize::MAX as nat,
    ensures
        res.0.dtype == out_spec.out_dtype,
        res.0.shape@ == shape@,
        res.0.data@.len() == audit_shape_prod(shape@) * audit_byte_width(out_spec.out_dtype),
        res.1.dtype == res.0.dtype,
        res.1.shape@ == res.0.shape@,
        res.1.data@ == res.0.data@,
        (audit_is_float(dtype) && audit_is_float(out_spec.out_dtype) && !out_spec.nodata_to_nan) ==> ({
            let num_elems = audit_shape_prod(shape@) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.0.data@, out_spec.out_dtype, i)]
                0 <= i < num_elems ==> ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(res.0.data@, out_spec.out_dtype, i);
                    (audit_float_is_nan(dtype, r0) ==> audit_float_is_nan(out_spec.out_dtype, r1))
                    && ((audit_float_is_finite(dtype, r0)
                        && (out_spec.saturate_overflow || matches!(out_spec.rounding, RoundingMode::Truncate)))
                        ==> audit_float_is_finite(out_spec.out_dtype, r1))
                })
        }),
        audit_shape_prod(shape@) == 0 ==> (res.2@.len() == 0 && res.3@.len() == 0),
{
    proof {
        lemma_audit_domain_implies_valid_encode_input(data@, dtype, shape@, *config);
    }
    let (enc, _stats) = encode_array(data, dtype, shape, config).unwrap();
    proof {
        let bw_n = audit_byte_width(dtype);
        let ne_n = audit_shape_prod(shape@);
        assert(ne_n <= data@.len()) by (nonlinear_arith)
            requires data@.len() == ne_n * bw_n, bw_n >= 1;
        assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
        lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
        let num_elems = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc@, num_elems, max_elements);
        reveal(crate::decoder::spec_decode_array);
        reveal(crate::decode_as::spec_decode_array_as);
        let hdr = crate::decoder::parse_chunk_header_spec(enc@, max_elements).unwrap();
        if hdr.num_elems > 0 {
            crate::decoder::lemma_parsed_header_nonempty_props(enc@, max_elements, hdr);
        }
        assert(audit_byte_width(out_spec.out_dtype) == out_spec.out_dtype.byte_width_spec() as nat);
    }
    let dec_as = decode_array_as(enc.as_slice(), max_elements, out_spec).unwrap();
    let dec_as_par =
        decode_array_as_with_threads(enc.as_slice(), max_elements, num_threads, out_spec).unwrap();

    let dir = parse_chunk_directory(enc.as_slice(), max_elements).unwrap();
    let (tile0_le, tile0_as_le) = if dir.num_elems() > 0 {
        let meta0 = dir.tile_meta(0).unwrap();
        let off0 = meta0.byte_offset;
        let len0 = meta0.byte_len;
        proof {
            reveal(crate::decoder::spec_decode_array);
            let hdr = crate::decoder::parse_chunk_header_spec(enc@, max_elements).unwrap();
            assert(shape@ == hdr.shape);
            assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
            lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
            assert(audit_shape_prod(shape@) > 0nat);
            let def_nd = crate::lp_encode::default_nodata_bits_spec(hdr.dtype, hdr.nodata);
            let clamped_sc = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
            let grid = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
            let tile_raws = crate::decoder::decode_all_subchunks_spec(
                enc@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                Seq::empty(), 0,
            ).unwrap();
            crate::decoder::lemma_decode_all_subchunks_at(
                enc@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                Seq::empty(), 0, tile_raws, 0,
            );
            reveal(ChunkDirectory::sc_prefix_sums_wf_spec);
            assert(crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, 0) == 0nat);
            if hdr.sc_lens.len() == 1 && hdr.sc_lens[0] == 0 {
                assert(off0 == hdr.data_offset && len0 == 0);
            } else {
                let _ = dir.sc_prefix_sums_spec()[0];
                assert(off0 == hdr.data_offset && len0 == hdr.sc_lens[0]);
            }
            assert(off0 + len0 <= enc@.len());
            assert(enc@.subrange(off0 as int, (off0 + len0) as int)
                =~= enc@.subrange(hdr.data_offset as int, (hdr.data_offset + hdr.sc_lens[0]) as int));
        }
        let tslice = &enc.as_slice()[off0..off0 + len0];
        proof {
            assert(tslice@ =~= enc@.subrange(off0 as int, (off0 + len0) as int));
        }
        let t0 = dir.decode_tile_le(tslice, 0).unwrap();
        let t0_as = dir.decode_tile_as_le(tslice, 0, out_spec).unwrap();
        (t0, t0_as)
    } else {
        proof {
            reveal(crate::decoder::spec_decode_array);
            let hdr = crate::decoder::parse_chunk_header_spec(enc@, max_elements).unwrap();
            assert(shape@ == hdr.shape);
            assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
            lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
            assert(audit_shape_prod(shape@) == 0nat);
        }
        (Vec::new(), Vec::new())
    };

    proof {
        reveal(crate::decoder::spec_decode_array);
        reveal(crate::decode_as::spec_decode_array_as);
        reveal(crate::cast::spec_cast_tile_elems);
        let hdr = crate::decoder::parse_chunk_header_spec(enc@, max_elements).unwrap();
        assert(shape@ == hdr.shape && dtype == hdr.dtype);
        assert(shape@.subrange(0, shape@.len() as int) =~= shape@);
        lemma_audit_shape_prod_eq(shape@, shape@.len() as int);
        let num_elems_nat = audit_shape_prod(shape@);
        let out_dt = out_spec.out_dtype;
        let out_bw = audit_byte_width(out_dt) as int;
        let src_bw = audit_byte_width(dtype) as int;
        if num_elems_nat == 0 {
            assert(0nat * audit_byte_width(out_dt) == 0nat) by (nonlinear_arith);
        } else {
            let clamped_sc = crate::tile_proof::clamped_sc_spec(hdr.shape, hdr.sc_shape);
            let grid = crate::tile_proof::grid_dims_spec(hdr.shape, hdr.sc_shape);
            let def_nd = crate::lp_encode::default_nodata_bits_spec(hdr.dtype, hdr.nodata);
            let tile_raws = crate::decoder::decode_all_subchunks_spec(
                enc@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                Seq::empty(), 0,
            ).unwrap();
            let cast_tiles = Seq::new(tile_raws.len(), |si: int| {
                crate::cast::spec_cast_tile_elems(
                    hdr.dtype, out_spec, hdr.nodata, si as u64, tile_raws[si],
                )
            });
            let elems_cast = crate::decoder::global_elems_seq_spec(
                cast_tiles, hdr.shape, grid, clamped_sc, hdr.num_elems,
            );
            let elems_orig = crate::decoder::global_elems_seq_spec(
                tile_raws, hdr.shape, grid, clamped_sc, hdr.num_elems,
            );
            crate::tile_proof::lemma_u64_elems_to_le_bytes_len(elems_cast, out_dt);
            crate::decoder::lemma_parsed_header_nonempty_props(enc@, max_elements, hdr);
            crate::order::lemma_shape_prod_eq_suffix_prod(hdr.shape);
            crate::decoder::lemma_decode_all_subchunks_at(
                enc@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                Seq::empty(), 0, tile_raws, 0,
            );
            assert forall|d: int| #![trigger hdr.shape[d]] 0 <= d < hdr.shape.len() implies (
                hdr.shape[d] >= 1
                && 1 <= clamped_sc[d] <= hdr.shape[d]
                && grid[d] >= 1
                && grid[d] as nat == ((hdr.shape[d] - 1) as nat) / (clamped_sc[d] as nat) + 1
                && grid[d] as nat == crate::tile_proof::nat_div((hdr.shape[d] - 1) as nat, clamped_sc[d] as nat) + 1
                && ((grid[d] - 1) as nat) * (clamped_sc[d] as nat) < (hdr.shape[d] as nat)
            ) by {
                reveal(crate::tile_proof::nat_div);
                let _ = dir.shape_spec()[d];
                let fm1: nat = (hdr.shape[d] - 1) as nat;
                let sdn: nat = clamped_sc[d] as nat;
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(fm1 as int, sdn as int);
                let q: nat = fm1 / sdn;
                assert(q * sdn <= fm1 && fm1 < hdr.shape[d] as nat) by (nonlinear_arith)
                    requires
                        fm1 as int == (sdn as int) * (q as int) + ((fm1 % sdn) as int),
                        0 <= (fm1 % sdn) < sdn,
                        fm1 == (hdr.shape[d] - 1) as nat,
                        hdr.shape[d] >= 1,
                        sdn >= 1;
            };

            if audit_is_float(dtype) && audit_is_float(out_dt) && !out_spec.nodata_to_nan {
                let num_elems = num_elems_nat as int;
                assert forall|i: int| #![trigger audit_le_elem_u64(dec_as.data@, out_dt, i)]
                    0 <= i < num_elems
                implies ({
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(dec_as.data@, out_dt, i);
                    (audit_float_is_nan(dtype, r0) ==> audit_float_is_nan(out_dt, r1))
                    && ((audit_float_is_finite(dtype, r0)
                        && (out_spec.saturate_overflow || matches!(out_spec.rounding, RoundingMode::Truncate)))
                        ==> audit_float_is_finite(out_dt, r1))
                }) by {
                    assert((i + 1) * src_bw <= num_elems * src_bw) by (nonlinear_arith)
                        requires 0 <= i < num_elems, src_bw >= 1;
                    assert((i + 1) * out_bw <= num_elems * out_bw) by (nonlinear_arith)
                        requires 0 <= i < num_elems, out_bw >= 1;
                    lemma_audit_le_elem_props(data@, dtype, i);
                    lemma_audit_le_elem_props(dec_as.data@, out_dt, i);
                    let g = i as nat;
                    crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems_orig, dtype, g);
                    crate::tile_proof::lemma_u64_elems_to_le_bytes_at(elems_cast, out_dt, g);
                    crate::tile_proof::lemma_elem_tile_id_bound(hdr.shape, grid, clamped_sc, g);
                    let tid = crate::tile_proof::elem_tile_id_spec(hdr.shape, grid, clamped_sc, g);
                    let orig_c = crate::tile_proof::grid_tile_origin_spec(grid, clamped_sc, tid);
                    let clip_c = crate::tile_proof::grid_tile_clipped_spec(hdr.shape, grid, clamped_sc, tid);
                    let k = crate::tile_proof::tile_local_idx_spec(hdr.shape, orig_c, clip_c, g);
                    crate::tile_proof::lemma_elem_in_tile_iff_id_eq(hdr.shape, grid, clamped_sc, g, tid);
                    crate::tile_proof::lemma_tile_local_global_bijection(hdr.shape, orig_c, clip_c, g);
                    crate::decoder::lemma_decode_all_subchunks_at(
                        enc@, hdr.data_offset, hdr.sc_lens, hdr.shape, grid, clamped_sc,
                        hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd,
                        Seq::empty(), 0, tile_raws, tid as int,
                    );
                    let tr = tile_raws[tid as int];
                    crate::decoder::lemma_spec_decode_one_subchunk_len(
                        enc@.subrange(
                            ((hdr.data_offset as nat) + crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, tid as int)) as int,
                            ((hdr.data_offset as nat) + crate::decoder::seq_usize_prefix_sum(hdr.sc_lens, tid as int) + (hdr.sc_lens[tid as int] as nat)) as int,
                        ),
                        clip_c, hdr.perm, hdr.groups, hdr.dtype, hdr.nodata, def_nd, tr,
                    );
                    crate::order::lemma_shape_prod_eq_suffix_prod(clip_c);
                    assert((k as int) < tr.len());
                    reveal(crate::decoder::global_elem_from_tiles_spec);
                    let raw_t = tr[k as int];
                    let ru = crate::cast::rounding_rand_u64_spec(out_spec.rounding, tid as u64, k);
                    crate::cast::lemma_cast_elem_width_and_identity(
                        dtype, out_spec, hdr.nodata, raw_t, ru,
                    );
                    crate::cast::lemma_cast_float_special_and_saturate(
                        dtype, out_spec, hdr.nodata, raw_t, ru,
                    );
                    let r0 = audit_le_elem_u64(data@, dtype, i);
                    let r1 = audit_le_elem_u64(dec_as.data@, out_dt, i);
                    assert(r0 == (raw_t & dtype.width_mask_spec()));
                    assert(r1 == crate::cast::spec_cast_elem(dtype, out_spec, hdr.nodata, raw_t, ru));
                    lemma_audit_float_cast_specs_eq(dtype, r0);
                    lemma_audit_float_cast_specs_eq(out_dt, r1);
                };
            }
        }
    }

    (dec_as, dec_as_par, tile0_le, tile0_as_le)
}

pub open spec fn audit_float_mant_bits(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F16 => 10u32,
        Dtype::BF16 => 7u32,
        Dtype::F32 => 23u32,
        Dtype::F64 => 52u32,
        _ => 0u32,
    }
}

pub open spec fn audit_float_exp_mask(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::F16 => 0x1Fu64,
        Dtype::BF16 | Dtype::F32 => 0xFFu64,
        Dtype::F64 => 0x7FFu64,
        _ => 0u64,
    }
}

pub open spec fn audit_float_exp(dtype: Dtype, raw: u64) -> u64 {
    (raw >> audit_float_mant_bits(dtype)) & audit_float_exp_mask(dtype)
}

fn clone_config_dither(
    c: &EncodeConfig,
    tol: Tolerance,
    dither: DitherMode,
) -> (res: EncodeConfig)
    ensures
        res.nodata == c.nodata,
        res.tolerance == tol,
        res.dither == dither,
        res.preserve_signed_zero == c.preserve_signed_zero,
        res.exact_special_bits == c.exact_special_bits,
        forall|data: Seq<u8>, dtype: Dtype, shape: Seq<usize>|
            #![trigger audit_encode_shape_domain(data, dtype, shape, res)]
            audit_encode_shape_domain(data, dtype, shape, *c)
                ==> audit_encode_shape_domain(data, dtype, shape, res),
{
    let mut out = clone_config_with_tolerance(c, tol);
    let ghost pre = out;
    out.dither = dither;
    out.preserve_signed_zero = c.preserve_signed_zero;
    out.exact_special_bits = c.exact_special_bits;
    proof {
        assert forall|data: Seq<u8>, dtype: Dtype, shape: Seq<usize>|
            #![trigger audit_encode_shape_domain(data, dtype, shape, out)]
            audit_encode_shape_domain(data, dtype, shape, *c)
        implies audit_encode_shape_domain(data, dtype, shape, out) by {
            assert(audit_encode_shape_domain(data, dtype, shape, pre));
        };
    }
    out
}

/// 16. End-to-end no-silent-undithered-fallback & `InvalidMapEntryPolicy::Lossless` sentinel:
/// proves using ONLY public APIs (`encode_array`, `encode_array_noise_sigma_map_with_policy`,
/// and `decode_array`) with `.unwrap()` on EVERY call that:
/// 1. Under `Tolerance::Relative { keepbits }` + `DitherMode::SeededWithRelative(seed_key)`,
///    no sample ever falls back to undithered `bitround_raw` (`chunk_rel_dither_integrity_spec`),
///    and when `keepbits <= 50 && keepbits + 2 <= M`, `nodata in {None, FloatNaN}`, and
///    `exact_special_bits` is unset, EVERY normal sample in `2 <= exp <= exp_mask - 2` takes the
///    active `drop_dith = M - keepbits - 1` `Threefry-4x32-12` coset-dither branch (never falling
///    back to lossless or undithered rounding across octave boundaries)!
/// 2. Under `Tolerance::Absolute { max_error }` + `DitherMode::Seeded(seed_key)` across all 12
///    integer and float dtypes, no sample ever falls back to undithered lossy quantization
///    (`chunk_abs_dither_integrity_spec`).
/// 3. Under `encode_array_noise_sigma_map_with_policy(..., InvalidMapEntryPolicy::Lossless)`,
///    encoding and decoding succeed unconditionally even when `sigma_f64_le` contains `NaN`,
///    `±Inf`, or negative sentinels at valid pixels: invalid-sigma valid pixels reconstruct with
///    exact `0` error, valid non-negative finite-sigma pixels satisfy `2 * |x_hat - x| <= sigma * step_over_sigma`,
///    and dither coset integrity holds across the entire chunk!
pub(crate) fn audit_e2e_dither_no_undithered_fallback(
    f_data: &[u8],
    f_dtype: Dtype,
    f_shape: &[usize],
    f_cfg: &EncodeConfig,
    keepbits: u32,
    any_dtype: Dtype,
    any_data: &[u8],
    any_shape: &[usize],
    any_cfg: &EncodeConfig,
    max_error: f64,
    sigma_f64_le: &[u8],
    sigma_shape: &[usize],
    step_over_sigma: f64,
    seed_key: [u32; 4],
    max_elements: usize,
) -> (res: (EncodeStats, DecodedArray, EncodeStats, DecodedArray, EncodeStats, DecodedArray))
    requires
        audit_is_float(f_dtype),
        audit_encode_shape_domain(f_data@, f_dtype, f_shape@, *f_cfg),
        audit_shape_prod(f_shape@) <= max_elements as nat,
        audit_encode_shape_domain(any_data@, any_dtype, any_shape@, *any_cfg),
        audit_shape_prod(any_shape@) <= max_elements as nat,
        audit_f64_nonneg_finite(max_error),
        audit_f64_nonneg_finite(step_over_sigma),
        audit_broadcast_compatible(sigma_shape@, any_shape@),
        audit_shape_prod(sigma_shape@) <= ((isize::MAX as usize) / 8) as nat,
        sigma_f64_le@.len() == audit_shape_prod(sigma_shape@) * 8,
    ensures
        res.1.dtype == f_dtype && res.1.shape@ == f_shape@ && res.1.data@.len() == f_data@.len(),
        res.3.dtype == any_dtype && res.3.shape@ == any_shape@ && res.3.data@.len() == any_data@.len(),
        res.5.dtype == any_dtype && res.5.shape@ == any_shape@ && res.5.data@.len() == any_data@.len(),
        audit_shape_prod(f_shape@) > 0 ==> res.0.dither_chunk_key == Some(seed_key),
        audit_shape_prod(any_shape@) > 0 ==> res.2.dither_chunk_key == Some(seed_key),
        audit_shape_prod(any_shape@) > 0 ==> res.4.dither_chunk_key == Some(seed_key),
        crate::dither::chunk_rel_dither_integrity_spec(
            f_data@,
            res.1.data@,
            f_dtype,
            f_cfg.nodata.normalize_for_dtype_spec(f_dtype),
            f_shape@,
            res.0.subchunk_shape@,
            keepbits,
            true,
            f_cfg.exact_special_bits,
            DitherMode::SeededWithRelative(seed_key),
            res.0.dither_chunk_key,
        ),
        crate::dither::chunk_abs_dither_integrity_spec(
            any_data@,
            res.3.data@,
            any_dtype,
            any_shape@,
            res.2.subchunk_shape@,
            DitherMode::Seeded(seed_key),
            any_cfg.preserve_signed_zero,
            res.2.dither_chunk_key,
        ),
        crate::dither::chunk_abs_dither_integrity_spec(
            any_data@,
            res.5.data@,
            any_dtype,
            any_shape@,
            res.4.subchunk_shape@,
            DitherMode::Seeded(seed_key),
            any_cfg.preserve_signed_zero,
            res.4.dither_chunk_key,
        ),
        ({
            let num_f = audit_shape_prod(f_shape@) as int;
            let m = audit_float_mant_bits(f_dtype);
            let exp_mask = audit_float_exp_mask(f_dtype);
            let grid_f = crate::tile_proof::grid_dims_spec(f_shape@, res.0.subchunk_shape@);
            let csc_f = crate::tile_proof::clamped_sc_spec(f_shape@, res.0.subchunk_shape@);
            let nd_f = f_cfg.nodata.normalize_for_dtype_spec(f_dtype);
            forall|i: int| #![trigger audit_le_elem_u64(res.1.data@, f_dtype, i)]
                0 <= i < num_f ==> ({
                    let r0 = audit_le_elem_u64(f_data@, f_dtype, i);
                    let r1 = audit_le_elem_u64(res.1.data@, f_dtype, i);
                    let tid = crate::tile_proof::elem_tile_id_spec(f_shape@, grid_f, csc_f, i as nat);
                    let orig = crate::tile_proof::grid_tile_origin_spec(grid_f, csc_f, tid);
                    let clip = crate::tile_proof::grid_tile_clipped_spec(f_shape@, grid_f, csc_f, tid);
                    let loc = crate::tile_proof::tile_local_idx_spec(f_shape@, orig, clip, i as nat);
                    let sc_key = crate::dither::derive_subchunk_key_spec(seed_key, tid as u64);
                    let r64_i = crate::dither::dither_u64_at_spec(sc_key, loc);
                    ((keepbits <= 50u32
                        && add(keepbits, 2u32) <= m
                        && matches!(f_cfg.nodata, NodataValue::None | NodataValue::FloatNaN)
                        && f_cfg.exact_special_bits.is_none())
                        ==> (
                            // Proxy 2: Pure context-independent single-element realization (zero neighbor contagion!)
                            r1 == crate::dither::float_rel_dither_pure_elem_spec(
                                f_dtype, nd_f, r0, keepbits, true, r64_i,
                            )
                            && ((!audit_is_nodata(f_dtype, f_cfg.nodata, r0)
                                && 2u64 <= audit_float_exp(f_dtype, r0)
                                && add(audit_float_exp(f_dtype, r0), 1u64) < exp_mask)
                                ==> (
                                    // Strict active dither with `w_exp <= exp_mask - 2` (even at `exp == exp_mask - 2`!)
                                    crate::dither::float_rel_elem_dither_active_spec(
                                        f_dtype, nd_f, r1, keepbits, sc_key, loc,
                                    )
                                    // Proxy 1: Klein 4-group macro-phase orbit min-entropy (`H_inf >= 1 bit`, <= 2/4 multiplicity for ALL targets!)
                                    && forall|target: u64| #![trigger crate::dither::klein4_orbit_count_eq_spec(
                                        r1,
                                        crate::dither::float_rel_dither_pure_elem_spec(
                                            f_dtype, nd_f, r0, keepbits, true,
                                            r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32)),
                                        ),
                                        crate::dither::float_rel_dither_pure_elem_spec(
                                            f_dtype, nd_f, r0, keepbits, true,
                                            r64_i ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                                        ),
                                        crate::dither::float_rel_dither_pure_elem_spec(
                                            f_dtype, nd_f, r0, keepbits, true,
                                            r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32))
                                                ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                                        ),
                                        target,
                                    )] ({
                                        let dd = crate::dither::float_rel_drop_dith_spec(m, keepbits);
                                        let g1 = 1u64 << sub(dd, 1u32);
                                        let g2 = crate::dither::float_rel_klein_g2_spec(dd);
                                        let y1 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1);
                                        let y2 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g2);
                                        let y12 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1 ^ g2);
                                        crate::dither::klein4_orbit_count_eq_spec(r1, y1, y2, y12, target) <= 2nat
                                    })
                                ))
                        ))
                })
        }),
        // Proxy 3 (Antithetic `!r` zero-sum balance) & Proxy 4 (`Threefry-4x32-12` subchunk key injectivity):
        (forall|t1: u64, t2: u64|
            #![trigger crate::dither::derive_subchunk_key_spec(seed_key, t1), crate::dither::derive_subchunk_key_spec(seed_key, t2)]
            t1 != t2 ==> crate::dither::derive_subchunk_key_spec(seed_key, t1)
                != crate::dither::derive_subchunk_key_spec(seed_key, t2)),
        (forall|r64: u64, bb: u32|
            #![trigger crate::dither::dither_dyadic_odd_spec(r64, bb)]
            (1u32 <= bb && bb <= 12u32) ==>
                (crate::dither::dither_dyadic_odd_spec(r64, bb) as int)
                    + (crate::dither::dither_dyadic_odd_spec(!r64, bb) as int) == 0),
        ({
            let num_a = audit_shape_prod(any_shape@) as int;
            forall|i: int| #![trigger audit_le_elem_u64(res.5.data@, any_dtype, i)]
                0 <= i < num_a ==> ({
                    let r0 = audit_le_elem_u64(any_data@, any_dtype, i);
                    let r1 = audit_le_elem_u64(res.5.data@, any_dtype, i);
                    let bi = audit_broadcast_flat_idx(sigma_shape@, any_shape@, i);
                    let sb = audit_le_elem_u64(sigma_f64_le@, Dtype::F64, bi);
                    let sb_ok = (sb & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x7FF0_0000_0000_0000u64
                        && ((sb >> 63u32) == 0u64 || (sb & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64);
                    (!audit_is_nodata(any_dtype, any_cfg.nodata, r0) && !sb_ok) ==> (
                        if audit_is_float(any_dtype) {
                            !audit_float_is_finite(any_dtype, r0)
                            || (audit_float_is_finite(any_dtype, r1)
                                && audit_float_val_1074(any_dtype, r1) == audit_float_val_1074(any_dtype, r0))
                        } else {
                            audit_int_val(any_dtype, r1) == audit_int_val(any_dtype, r0)
                        }
                    )
                })
        }),
{
    let cfg_rel = clone_config_dither(
        f_cfg,
        Tolerance::Relative { keepbits },
        DitherMode::SeededWithRelative(seed_key),
    );
    proof {
        let _ = audit_encode_shape_domain(f_data@, f_dtype, f_shape@, cfg_rel);
        lemma_audit_domain_implies_valid_encode_input(f_data@, f_dtype, f_shape@, cfg_rel);
    }
    let (enc_rel, st_rel) = encode_array(f_data, f_dtype, f_shape, &cfg_rel).unwrap();
    proof {
        let bw_n = audit_byte_width(f_dtype);
        let ne_n = audit_shape_prod(f_shape@);
        assert(ne_n <= f_data@.len()) by (nonlinear_arith)
            requires f_data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_f = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_rel@, num_f, max_elements);
    }
    let dec_rel = decode_array(enc_rel.as_slice(), max_elements).unwrap();

    let cfg_abs = clone_config_dither(
        any_cfg,
        Tolerance::Absolute { max_error },
        DitherMode::Seeded(seed_key),
    );
    proof {
        let _ = audit_encode_shape_domain(any_data@, any_dtype, any_shape@, cfg_abs);
        lemma_audit_domain_implies_valid_encode_input(any_data@, any_dtype, any_shape@, cfg_abs);
    }
    let (enc_abs, st_abs) = encode_array(any_data, any_dtype, any_shape, &cfg_abs).unwrap();
    proof {
        let bw_n = audit_byte_width(any_dtype);
        let ne_n = audit_shape_prod(any_shape@);
        assert(ne_n <= any_data@.len()) by (nonlinear_arith)
            requires any_data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_a = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_abs@, num_a, max_elements);
    }
    let dec_abs = decode_array(enc_abs.as_slice(), max_elements).unwrap();

    proof {
        assert(audit_padded_shape(sigma_shape@, any_shape@.len())
            =~= crate::tile_proof::padded_map_shape_spec(sigma_shape@, any_shape@.len()));
        assert(crate::tile_proof::broadcast_shape_compatible_spec(sigma_shape@, any_shape@));
        assert(sigma_shape@.subrange(0, sigma_shape@.len() as int) =~= sigma_shape@);
        lemma_audit_shape_prod_eq(sigma_shape@, sigma_shape@.len() as int);
    }
    let (enc_sig, st_sig) = encode_array_noise_sigma_map_with_policy(
        any_data,
        any_dtype,
        any_shape,
        &cfg_abs,
        sigma_f64_le,
        sigma_shape,
        step_over_sigma,
        InvalidMapEntryPolicy::Lossless,
    )
    .unwrap();
    proof {
        let bw_n = audit_byte_width(any_dtype);
        let ne_n = audit_shape_prod(any_shape@);
        assert(ne_n <= any_data@.len()) by (nonlinear_arith)
            requires any_data@.len() == ne_n * bw_n, bw_n >= 1;
        let num_a = ne_n as usize;
        crate::decoder::lemma_spec_decode_array_max_elems_monotone(enc_sig@, num_a, max_elements);
    }
    let dec_sig = decode_array(enc_sig.as_slice(), max_elements).unwrap();

    proof {
        assert(f_shape@.subrange(0, f_shape@.len() as int) =~= f_shape@);
        lemma_audit_shape_prod_eq(f_shape@, f_shape@.len() as int);
        assert(any_shape@.subrange(0, any_shape@.len() as int) =~= any_shape@);
        lemma_audit_shape_prod_eq(any_shape@, any_shape@.len() as int);

        let num_f = audit_shape_prod(f_shape@) as int;
        let f_bw = audit_byte_width(f_dtype) as int;
        let nd_f = f_cfg.nodata.normalize_for_dtype_spec(f_dtype);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec_rel.data@, f_dtype, i)]
            0 <= i < num_f
        implies ({
            let m = audit_float_mant_bits(f_dtype);
            let exp_mask = audit_float_exp_mask(f_dtype);
            let grid_f = crate::tile_proof::grid_dims_spec(f_shape@, st_rel.subchunk_shape@);
            let csc_f = crate::tile_proof::clamped_sc_spec(f_shape@, st_rel.subchunk_shape@);
            let r0 = audit_le_elem_u64(f_data@, f_dtype, i);
            let r1 = audit_le_elem_u64(dec_rel.data@, f_dtype, i);
            let tid = crate::tile_proof::elem_tile_id_spec(f_shape@, grid_f, csc_f, i as nat);
            let orig = crate::tile_proof::grid_tile_origin_spec(grid_f, csc_f, tid);
            let clip = crate::tile_proof::grid_tile_clipped_spec(f_shape@, grid_f, csc_f, tid);
            let loc = crate::tile_proof::tile_local_idx_spec(f_shape@, orig, clip, i as nat);
            let sc_key = crate::dither::derive_subchunk_key_spec(seed_key, tid as u64);
            let r64_i = crate::dither::dither_u64_at_spec(sc_key, loc);
            ((keepbits <= 50u32
                && add(keepbits, 2u32) <= m
                && matches!(f_cfg.nodata, NodataValue::None | NodataValue::FloatNaN)
                && f_cfg.exact_special_bits.is_none())
                ==> (
                    r1 == crate::dither::float_rel_dither_pure_elem_spec(
                        f_dtype, nd_f, r0, keepbits, true, r64_i,
                    )
                    && ((!audit_is_nodata(f_dtype, f_cfg.nodata, r0)
                        && 2u64 <= audit_float_exp(f_dtype, r0)
                        && add(audit_float_exp(f_dtype, r0), 1u64) < exp_mask)
                        ==> (
                            crate::dither::float_rel_elem_dither_active_spec(
                                f_dtype, nd_f, r1, keepbits, sc_key, loc,
                            )
                            && forall|target: u64| #![trigger crate::dither::klein4_orbit_count_eq_spec(
                                r1,
                                crate::dither::float_rel_dither_pure_elem_spec(
                                    f_dtype, nd_f, r0, keepbits, true,
                                    r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32)),
                                ),
                                crate::dither::float_rel_dither_pure_elem_spec(
                                    f_dtype, nd_f, r0, keepbits, true,
                                    r64_i ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                                ),
                                crate::dither::float_rel_dither_pure_elem_spec(
                                    f_dtype, nd_f, r0, keepbits, true,
                                    r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32))
                                        ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                                ),
                                target,
                            )] ({
                                let dd = crate::dither::float_rel_drop_dith_spec(m, keepbits);
                                let g1 = 1u64 << sub(dd, 1u32);
                                let g2 = crate::dither::float_rel_klein_g2_spec(dd);
                                let y1 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1);
                                let y2 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g2);
                                let y12 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1 ^ g2);
                                crate::dither::klein4_orbit_count_eq_spec(r1, y1, y2, y12, target) <= 2nat
                            })
                        ))
                ))
        }) by {
            assert((i + 1) * f_bw <= num_f * f_bw) by (nonlinear_arith)
                requires 0 <= i < num_f, f_bw >= 1;
            lemma_audit_le_elem_props(f_data@, f_dtype, i);
            lemma_audit_le_elem_props(dec_rel.data@, f_dtype, i);
            lemma_audit_float_specs_eq(f_dtype, audit_le_elem_u64(f_data@, f_dtype, i));
            let r0 = audit_le_elem_u64(f_data@, f_dtype, i);
            let r1 = audit_le_elem_u64(dec_rel.data@, f_dtype, i);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_rel.data@, f_dtype, i * f_bw);
            assert(nd_f.is_nodata_raw_spec(f_dtype, r0) == audit_is_nodata(f_dtype, f_cfg.nodata, r0));
            if matches!(f_cfg.nodata, NodataValue::None | NodataValue::FloatNaN) {
                assert(matches!(nd_f, NodataValue::None | NodataValue::FloatNaN));
            }
            let grid_f = crate::tile_proof::grid_dims_spec(f_shape@, st_rel.subchunk_shape@);
            let csc_f = crate::tile_proof::clamped_sc_spec(f_shape@, st_rel.subchunk_shape@);
            let tid = crate::tile_proof::elem_tile_id_spec(f_shape@, grid_f, csc_f, i as nat);
            let orig = crate::tile_proof::grid_tile_origin_spec(grid_f, csc_f, tid);
            let clip = crate::tile_proof::grid_tile_clipped_spec(f_shape@, grid_f, csc_f, tid);
            let loc = crate::tile_proof::tile_local_idx_spec(f_shape@, orig, clip, i as nat);
            let sc_key = crate::dither::derive_subchunk_key_spec(seed_key, tid as u64);
            let r64_i = crate::dither::dither_u64_at_spec(sc_key, loc);
            let m = audit_float_mant_bits(f_dtype);
            let exp_mask = audit_float_exp_mask(f_dtype);
            if keepbits <= 50u32
                && add(keepbits, 2u32) <= m
                && matches!(f_cfg.nodata, NodataValue::None | NodataValue::FloatNaN)
                && f_cfg.exact_special_bits.is_none()
                && !audit_is_nodata(f_dtype, f_cfg.nodata, r0)
                && 2u64 <= audit_float_exp(f_dtype, r0)
                && add(audit_float_exp(f_dtype, r0), 1u64) < exp_mask
            {
                assert forall|target: u64| #![trigger crate::dither::klein4_orbit_count_eq_spec(
                    r1,
                    crate::dither::float_rel_dither_pure_elem_spec(
                        f_dtype, nd_f, r0, keepbits, true,
                        r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32)),
                    ),
                    crate::dither::float_rel_dither_pure_elem_spec(
                        f_dtype, nd_f, r0, keepbits, true,
                        r64_i ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                    ),
                    crate::dither::float_rel_dither_pure_elem_spec(
                        f_dtype, nd_f, r0, keepbits, true,
                        r64_i ^ (1u64 << sub(crate::dither::float_rel_drop_dith_spec(m, keepbits), 1u32))
                            ^ crate::dither::float_rel_klein_g2_spec(crate::dither::float_rel_drop_dith_spec(m, keepbits)),
                    ),
                    target,
                )] ({
                    let dd = crate::dither::float_rel_drop_dith_spec(m, keepbits);
                    let g1 = 1u64 << sub(dd, 1u32);
                    let g2 = crate::dither::float_rel_klein_g2_spec(dd);
                    let y1 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1);
                    let y2 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g2);
                    let y12 = crate::dither::float_rel_dither_pure_elem_spec(f_dtype, nd_f, r0, keepbits, true, r64_i ^ g1 ^ g2);
                    crate::dither::klein4_orbit_count_eq_spec(r1, y1, y2, y12, target) <= 2nat
                }) by {
                    crate::dither::lemma_float_rel_pure_elem_klein4_min_entropy(
                        f_dtype, nd_f, r0, keepbits, true, r64_i, target,
                    );
                };
            }
        };

        assert forall|t1: u64, t2: u64|
            #![trigger crate::dither::derive_subchunk_key_spec(seed_key, t1), crate::dither::derive_subchunk_key_spec(seed_key, t2)]
            t1 != t2
        implies crate::dither::derive_subchunk_key_spec(seed_key, t1)
            != crate::dither::derive_subchunk_key_spec(seed_key, t2)
        by {
            crate::dither::lemma_derive_subchunk_key_injective(seed_key, t1, t2);
        };

        assert forall|r64: u64, bb: u32|
            #![trigger crate::dither::dither_dyadic_odd_spec(r64, bb)]
            1u32 <= bb && bb <= 12u32
        implies (crate::dither::dither_dyadic_odd_spec(r64, bb) as int)
            + (crate::dither::dither_dyadic_odd_spec(!r64, bb) as int) == 0
        by {
            crate::dither::lemma_dither_antithetic_involution(r64, bb, 1u32);
        };

        let num_a = audit_shape_prod(any_shape@) as int;
        let a_bw = audit_byte_width(any_dtype) as int;
        let nd_a = any_cfg.nodata.normalize_for_dtype_spec(any_dtype);
        let f_abs = vstd::float::FloatBitsProperties::to_bits_abs_spec(&step_over_sigma);
        let p1074 = vstd::arithmetic::power2::pow2(1074nat) as int;
        vstd::arithmetic::power2::lemma_pow2_pos(1074nat);
        assert(((0u64 >> 52u32) & 0x7FFu64) == 0u64
            && (0u64 & 0x000F_FFFF_FFFF_FFFFu64) == 0u64
            && (0u64 & (1u64 << 63u32)) == 0u64)
            by (bit_vector);
        assert(0nat * vstd::arithmetic::power2::pow2(0nat) == 0nat) by (nonlinear_arith);
        assert(crate::quant::float_scaled_int_spec(Dtype::F64, 0u64) == 0);
        assert forall|i: int| #![trigger audit_le_elem_u64(dec_sig.data@, any_dtype, i)]
            0 <= i < num_a
        implies ({
            let r0 = audit_le_elem_u64(any_data@, any_dtype, i);
            let r1 = audit_le_elem_u64(dec_sig.data@, any_dtype, i);
            let bi = audit_broadcast_flat_idx(sigma_shape@, any_shape@, i);
            let sb = audit_le_elem_u64(sigma_f64_le@, Dtype::F64, bi);
            let sb_ok = (sb & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x7FF0_0000_0000_0000u64
                && ((sb >> 63u32) == 0u64 || (sb & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64);
            (!audit_is_nodata(any_dtype, any_cfg.nodata, r0) && !sb_ok) ==> (
                if audit_is_float(any_dtype) {
                    !audit_float_is_finite(any_dtype, r0)
                    || (audit_float_is_finite(any_dtype, r1)
                        && audit_float_val_1074(any_dtype, r1) == audit_float_val_1074(any_dtype, r0))
                } else {
                    audit_int_val(any_dtype, r1) == audit_int_val(any_dtype, r0)
                }
            )
        }) by {
            assert((i + 1) * a_bw <= num_a * a_bw) by (nonlinear_arith)
                requires 0 <= i < num_a, a_bw >= 1;
            lemma_audit_le_elem_props(any_data@, any_dtype, i);
            lemma_audit_le_elem_props(dec_sig.data@, any_dtype, i);
            lemma_audit_broadcast_flat_idx_eq(sigma_shape@, any_shape@, i);
            crate::tile_proof::lemma_broadcast_flat_idx_lt_prod(sigma_shape@, any_shape@, i as nat);
            let bi = audit_broadcast_flat_idx(sigma_shape@, any_shape@, i);
            assert((bi + 1) * 8 <= (audit_shape_prod(sigma_shape@) as int) * 8) by (nonlinear_arith)
                requires 0 <= bi < audit_shape_prod(sigma_shape@) as int;
            lemma_audit_le_elem_props(sigma_f64_le@, Dtype::F64, bi);
            let r0 = audit_le_elem_u64(any_data@, any_dtype, i);
            let r1 = audit_le_elem_u64(dec_sig.data@, any_dtype, i);
            let sb = audit_le_elem_u64(sigma_f64_le@, Dtype::F64, bi);
            let _ = crate::dtype::le_bytes_to_u64_spec(dec_sig.data@, any_dtype, i * a_bw);
            assert(nd_a.is_nodata_raw_spec(any_dtype, r0) == audit_is_nodata(any_dtype, any_cfg.nodata, r0));
            assert(crate::quant::f64_bits_nonneg_finite_spec(sb)
                == ((sb & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x7FF0_0000_0000_0000u64
                    && ((sb >> 63u32) == 0u64 || (sb & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64)))
                by (bit_vector);
            let sb_ok = (sb & 0x7FFF_FFFF_FFFF_FFFFu64) < 0x7FF0_0000_0000_0000u64
                && ((sb >> 63u32) == 0u64 || (sb & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64);
            if !audit_is_nodata(any_dtype, any_cfg.nodata, r0) && !sb_ok {
                let sb_eff = crate::quant::effective_hetero_err_bits_spec(sb, InvalidMapEntryPolicy::Lossless);
                assert(sb_eff == 0u64);
                assert((0u64 & 0x7FFF_FFFF_FFFF_FFFFu64) == 0u64) by (bit_vector);
                let sig_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, 0u64);
                let fac_1074 = crate::quant::float_scaled_int_spec(Dtype::F64, f_abs);
                assert(sig_1074 * fac_1074 == 0) by (nonlinear_arith)
                    requires sig_1074 == 0;
                if audit_is_float(any_dtype) {
                    lemma_audit_float_specs_eq(any_dtype, r0);
                    lemma_audit_float_specs_eq(any_dtype, r1);
                    if audit_float_is_finite(any_dtype, r0) {
                        let diff = crate::quant::float_scaled_int_spec(any_dtype, r1)
                            - crate::quant::float_scaled_int_spec(any_dtype, r0);
                        assert(diff == 0) by (nonlinear_arith)
                            requires 0 <= 2 * diff * p1074, 2 * diff * p1074 <= 0, p1074 >= 1;
                    }
                } else {
                    lemma_audit_int_val_eq(any_dtype, r0);
                    lemma_audit_int_val_eq(any_dtype, r1);
                    let diff = crate::quant::int_raw_math_val_spec(any_dtype, r1)
                        - crate::quant::int_raw_math_val_spec(any_dtype, r0);
                    assert(diff == 0) by (nonlinear_arith)
                        requires 0 <= (2 * diff * p1074) * p1074, (2 * diff * p1074) * p1074 <= 0, p1074 >= 1;
                }
            }
        };
    }

    (st_rel, dec_rel, st_abs, dec_abs, st_sig, dec_sig)
}

} // verus!
